package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
	"unicode/utf8"
)

const root = "runs/registry"

type Metric map[string]float64
type Plan struct {
	Preset                                     string
	Steps, Context, TrainMB, ServeMB, Interval int
}

func plan(name string) Plan {
	if name == "code" {
		return Plan{"code", 512, 256, 1024, 512, 32}
	}
	return Plan{"tiny", 200, 32, 64, 64, 10}
}

type Job struct {
	Plan
	ID, Digest, Status, Created, Error string
	Priority, Attempts                 int
	History                            []Metric
}
type GPU struct {
	Name                                 string
	Free, Used, Util, Temperature, Watts float64
	Available                            bool
}

var state = struct {
	sync.Mutex
	jobs    map[string]*Job
	gpu     GPU
	running *Job
	cancel  context.CancelFunc
	wake    chan struct{}
}{jobs: map[string]*Job{}, wake: make(chan struct{}, 1)}

func dir(j *Job) string { return filepath.Join(root, j.ID) }
func persist(path string, obj any) error {
	b, e := json.Marshal(obj)
	if e != nil {
		return e
	}
	if e = os.WriteFile(path+".tmp", b, 0600); e != nil {
		return e
	}
	return os.Rename(path+".tmp", path)
}
func save(j *Job) {
	if err := persist(dir(j)+"/job.json", j); err != nil {
		log.Fatal(err)
	}
}
func wake() {
	select {
	case state.wake <- struct{}{}:
	default:
	}
}
func child(ctx context.Context, args ...string) *exec.Cmd {
	c := exec.CommandContext(ctx, args[0], args[1:]...)
	c.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL}
	return c
}
func discover() GPU {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	b, e := child(ctx, "nvidia-smi", "-i", "0", "--query-gpu=name,memory.free,memory.used,utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader,nounits").Output()
	a := strings.Split(strings.TrimSpace(string(b)), ", ")
	if e != nil || len(a) != 6 {
		return GPU{}
	}
	v := make([]float64, 5)
	for i := range v {
		v[i], _ = strconv.ParseFloat(a[i+1], 64)
	}
	return GPU{a[0], v[0], v[1], v[2], v[3], v[4], true}
}
func monitor() {
	for {
		g := discover()
		state.Lock()
		state.gpu = g
		state.Unlock()
		wake()
		time.Sleep(3 * time.Second)
	}
}
func list() []*Job {
	var a = []*Job{}
	for _, j := range state.jobs {
		a = append(a, j)
	}
	sort.Slice(a, func(i, k int) bool { return a[i].Created > a[k].Created })
	return a
}
func next() *Job {
	var best *Job
	for _, j := range state.jobs {
		if j.Status == "queued" && (best == nil || j.Priority > best.Priority || j.Priority == best.Priority && j.Created < best.Created) {
			best = j
		}
	}
	return best
}
func resume() {
	files, _ := filepath.Glob(root + "/*/job.json")
	for _, path := range files {
		b, e := os.ReadFile(path)
		var j Job
		if e != nil || json.Unmarshal(b, &j) != nil || path != dir(&j)+"/job.json" {
			log.Fatal("invalid registry ", path)
		}
		j.Plan = plan(j.Preset)
		if j.Status == "running" {
			j.Status = "queued"
			save(&j)
		}
		state.jobs[j.ID] = &j
	}
}
func worker() {
	for range state.wake {
		state.Lock()
		j := next()
		if j == nil || !state.gpu.Available || state.gpu.Free < float64(j.TrainMB+576) {
			state.Unlock()
			continue
		}
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
		state.running = j
		state.cancel = cancel
		j.Attempts++
		j.Status = "running"
		save(j)
		state.Unlock()
		err := train(ctx, j)
		cancel()
		state.Lock()
		state.running = nil
		if j.Status == "running" {
			if err == nil {
				j.Status = "ready"
				j.Error = ""
			} else if j.Attempts < 3 {
				j.Status = "queued"
				j.Error = err.Error()
			} else {
				j.Status = "failed"
				j.Error = err.Error()
			}
		}
		save(j)
		state.Unlock()
		wake()
	}
}
func train(ctx context.Context, j *Job) error {
	path := dir(j)
	if _, e := os.Stat(path + "/manifest.json"); e != nil {
		c := child(ctx, "python3", "training/prepare.py", path+"/source", path, strconv.Itoa(j.Context))
		if out, err := c.CombinedOutput(); err != nil {
			return fmt.Errorf("validation: %s", out)
		}
	}
	c := child(ctx, "build/forge", "train", path, strconv.Itoa(j.Steps), strconv.Itoa(j.Interval))
	c.Env = append(os.Environ(), "FORGE_MB="+strconv.Itoa(j.TrainMB))
	out, e := c.StdoutPipe()
	if e != nil {
		return e
	}
	var stderr strings.Builder
	c.Stderr = &stderr
	if e = c.Start(); e != nil {
		return e
	}
	scanner := bufio.NewScanner(out)
	for scanner.Scan() {
		var m Metric
		if json.Unmarshal(scanner.Bytes(), &m) != nil || m["step"] <= 0 {
			_ = c.Process.Kill()
			_ = c.Wait()
			return errors.New("invalid trainer event")
		}
		state.Lock()
		for len(j.History) > 0 && j.History[len(j.History)-1]["step"] >= m["step"] {
			j.History = j.History[:len(j.History)-1]
		}
		j.History = append(j.History, m)
		save(j)
		state.Unlock()
	}
	if e = c.Wait(); e != nil {
		return fmt.Errorf("worker: %v %s", e, stderr.String())
	}
	if e = scanner.Err(); e != nil {
		return e
	}
	if len(j.History) == 0 || j.History[len(j.History)-1]["step"] != float64(j.Steps) {
		return errors.New("incomplete history")
	}
	return nil
}
func upload(w http.ResponseWriter, r *http.Request) {
	raw, e := io.ReadAll(http.MaxBytesReader(w, r.Body, 4<<20))
	if e != nil || len(raw) < 512 || !utf8.Valid(raw) || bytes.IndexByte(raw, 0) >= 0 {
		fail(w, 400, "expected 512 bytes to 4 MiB")
		return
	}
	preset := r.URL.Query().Get("preset")
	if preset != "" && preset != "tiny" && preset != "code" {
		fail(w, 400, "invalid model preset")
		return
	}
	if preset == "code" && len(raw) < 8192 {
		fail(w, 400, "code preset needs at least 8 KiB of text")
		return
	}
	priority, err := strconv.Atoi(r.URL.Query().Get("priority"))
	if err != nil && r.URL.Query().Has("priority") {
		fail(w, 400, "invalid priority")
		return
	}
	if priority < 0 || priority > 9 {
		fail(w, 400, "priority 0..9")
		return
	}
	state.Lock()
	defer state.Unlock()
	queued := 0
	for _, j := range state.jobs {
		if j.Status == "queued" {
			queued++
		}
	}
	if queued >= 16 {
		fail(w, 429, "training queue full")
		return
	}
	id := make([]byte, 8)
	if _, e = rand.Read(id); e != nil {
		fail(w, 500, "entropy")
		return
	}
	j := &Job{Plan: plan(preset), ID: hex.EncodeToString(id), Status: "queued", Created: time.Now().UTC().Format("2006-01-02T15:04:05.000000000Z"), Priority: priority, Digest: fmt.Sprintf("%x", sha256.Sum256(raw))}
	path := dir(j)
	config, e := os.ReadFile("models/" + j.Preset + ".config")
	if e != nil || os.Mkdir(path, 0700) != nil || os.WriteFile(path+"/config", config, 0600) != nil || os.WriteFile(path+"/source", raw, 0600) != nil {
		fail(w, 500, "storage")
		return
	}
	state.jobs[j.ID] = j
	save(j)
	if old := state.running; old != nil && old.Status == "running" && priority > old.Priority {
		old.Status = "queued"
		old.Attempts--
		save(old)
		state.cancel()
	}
	wake()
	respond(w, 202, j)
}
func cancelJob(w http.ResponseWriter, r *http.Request) {
	state.Lock()
	defer state.Unlock()
	j := state.jobs[r.PathValue("id")]
	if j == nil || (j.Status != "queued" && j.Status != "running") {
		fail(w, 409, "job not active")
		return
	}
	j.Status = "cancelled"
	if state.running == j {
		state.cancel()
	}
	save(j)
	respond(w, 200, j)
}
func gate(loss, base, ms, bytes float64) bool {
	for _, v := range []float64{loss, base, ms, bytes} {
		if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 {
			return false
		}
	}
	return loss <= 4.5 && loss <= base+.12 && ms <= 500 && bytes <= 64<<20
}
