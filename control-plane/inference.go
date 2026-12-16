package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"
)

type Version struct {
	Preset               string
	ID                   string
	Bits                 int
	Loss, ProbeMS, Bytes float64
}
type Release struct {
	Version
	Previous *Version
}

var release atomic.Pointer[Release]
var deployLock sync.Mutex
var slots = make(chan struct{}, 16)
var exclusive = make(chan struct{}, 1)

type Backend struct {
	decoderQueue
	prefixHits int64
	*exec.Cmd
	in     io.WriteCloser
	out    *bufio.Scanner
	merges [][2]int
	dict   []string
}

var active *Backend

func (b *Backend) close() {
	if b != nil {
		b.leases.Wait()
		if b.pending != nil {
			close(b.pending)
		}
		b.in.Close()
		b.Process.Kill()
		if b.done != nil {
			<-b.done
		}
		b.Wait()
	}
}
func (b *Backend) encode(text string) []int {
	var ids []int
	for _, c := range []byte(text) {
		ids = append(ids, int(c))
	}
	for i, p := range b.merges {
		out := ids[:0]
		for j := 0; j < len(ids); j++ {
			if ids[j] == p[0] && j+1 < len(ids) && ids[j+1] == p[1] {
				out = append(out, i+256)
				j++
			} else {
				out = append(out, ids[j])
			}
		}
		ids = out
	}
	return ids
}
func launch(v Version) (*Backend, error) {
	path := root + "/" + v.ID
	var m struct{ Merges [][2]int }
	data, e := os.ReadFile(path + "/manifest.json")
	if e != nil || json.Unmarshal(data, &m) != nil {
		return nil, errors.New("manifest")
	}
	b := &Backend{Cmd: child(context.Background(), "build/forge", "paged", path), merges: m.Merges}
	for i := 0; i < 256; i++ {
		b.dict = append(b.dict, string([]byte{byte(i)}))
	}
	for _, pair := range m.Merges {
		if pair[0] < 0 || pair[1] < 0 || pair[0] >= len(b.dict) || pair[1] >= len(b.dict) {
			return nil, errors.New("invalid merge")
		}
		b.dict = append(b.dict, b.dict[pair[0]]+b.dict[pair[1]])
	}
	b.Env = append(os.Environ(), "FORGE_BITS="+strconv.Itoa(v.Bits), "FORGE_MB="+strconv.Itoa(plan(v.Preset).ServeMB))
	b.Stderr = os.Stderr
	b.in, e = b.StdinPipe()
	if e != nil {
		return nil, e
	}
	out, e := b.StdoutPipe()
	if e != nil {
		return nil, e
	}
	b.out = bufio.NewScanner(out)
	if e = b.Start(); e != nil {
		return nil, e
	}
	timeout := time.AfterFunc(20*time.Second, func() { b.Process.Kill() })
	defer timeout.Stop()
	if !b.out.Scan() || b.out.Text() != "ready" {
		b.close()
		return nil, errors.New("CUDA model load failed")
	}
	b.pending = make(chan *work, 16)
	b.done = make(chan struct{})
	go b.schedule()
	return b, nil
}
func evaluate(v Version) (Version, *Backend, error) {
	state.Lock()
	j := state.jobs[v.ID]
	var baseline float64
	if j != nil && j.Status == "ready" && len(j.History) > 0 {
		v.Preset = j.Preset
		baseline = j.History[len(j.History)-1]["validation"]
	}
	free := state.gpu.Free
	state.Unlock()
	if baseline == 0 || free < float64(plan(v.Preset).ServeMB+320) {
		return v, nil, errors.New("model not ready or insufficient free GPU memory")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	c := child(ctx, "build/forge", "eval", root+"/"+v.ID)
	c.Env = append(os.Environ(), "FORGE_BITS="+strconv.Itoa(v.Bits), "FORGE_MB="+strconv.Itoa(plan(v.Preset).ServeMB))
	data, e := c.Output()
	if e != nil {
		return v, nil, errors.New("evaluation failed")
	}
	if _, e = fmt.Sscan(string(data), &v.Loss, &v.Bytes); e != nil {
		return v, nil, e
	}
	b, e := launch(v)
	if e != nil {
		return v, nil, e
	}
	start := time.Now()
	e = b.generate(ctx, b.encode("int "), 8, 1, 42, func(string) {})
	v.ProbeMS = float64(time.Since(start).Microseconds()) / 1000
	if e != nil || !gate(v.Loss, baseline, v.ProbeMS, v.Bytes) {
		b.close()
		return v, nil, fmt.Errorf("release rejected: loss %.3f, probe %.1f ms, %.0f bytes", v.Loss, v.ProbeMS, v.Bytes)
	}
	return v, b, nil
}
func switchTo(v Version) error {
	v, b, e := evaluate(v)
	if e != nil {
		return e
	}
	exclusive <- struct{}{}
	defer func() { <-exclusive }()
	discard("superseded")
	if e = activate(v, b); e != nil {
		b.close()
	}
	return e
}
func activate(v Version, b *Backend) error {
	r := &Release{Version: v}
	if prior := release.Load(); prior != nil {
		r.Previous = &prior.Version
	}
	if e := persist(root+"/release.json", r); e != nil {
		return e
	}
	evict(v.ID).close()
	active.close()
	active = b
	release.Store(r)
	return nil
}
func restore() {
	data, e := os.ReadFile(root + "/release.json")
	if os.IsNotExist(e) {
		return
	}
	var r Release
	if e != nil || json.Unmarshal(data, &r) != nil || state.jobs[r.ID] == nil {
		log.Fatal("invalid release")
	}
	active, e = launch(r.Version)
	if e != nil {
		log.Print("model unavailable: ", e)
	}
	release.Store(&r)
}
func deploy(w http.ResponseWriter, r *http.Request) {
	if !deployLock.TryLock() {
		fail(w, 409, "release in progress")
		return
	}
	defer deployLock.Unlock()
	bits, err := precision(r)
	if err != nil {
		fail(w, 400, err.Error())
		return
	}
	if e := switchTo(Version{ID: r.PathValue("id"), Bits: bits}); e != nil {
		fail(w, 422, e.Error())
		return
	}
	respond(w, 200, release.Load())
}
func rollback(w http.ResponseWriter, r *http.Request) {
	deployLock.Lock()
	defer deployLock.Unlock()
	v := release.Load()
	if v == nil || v.Previous == nil {
		fail(w, 409, "no previous release")
		return
	}
	if e := switchTo(*v.Previous); e != nil {
		fail(w, 422, e.Error())
		return
	}
	respond(w, 200, release.Load())
}

var stats struct {
	sync.Mutex
	requests, failed, tokens int
	elapsed, first           []float64
}

func record(start time.Time, first float64, n int, success bool) {
	stats.Lock()
	defer stats.Unlock()
	stats.requests++
	if !success {
		stats.failed++
	}
	stats.tokens += n
	stats.elapsed = append(stats.elapsed, time.Since(start).Seconds()*1000)
	stats.first = append(stats.first, first)
	if len(stats.elapsed) > 512 {
		stats.elapsed = stats.elapsed[1:]
		stats.first = stats.first[1:]
	}
}
func snapshot() Metric {
	stats.Lock()
	defer stats.Unlock()
	m := Metric{"requests_total": float64(stats.requests), "errors_total": float64(stats.failed), "tokens_total": float64(stats.tokens), "queue_depth": float64(batchStats.waiting.Load()), "batch_size": float64(batchStats.width.Load()), "batch_max": float64(batchStats.maxWidth.Load()), "kv_pages": float64(batchStats.used.Load()), "kv_capacity": float64(batchStats.capacity.Load()), "prefix_pages_total": float64(batchStats.hits.Load()), "decode_iterations_total": float64(batchStats.iterations.Load())}
	for key, values := range map[string][]float64{"latency": stats.elapsed, "ttft": stats.first} {
		if len(values) == 0 {
			continue
		}
		a := append([]float64{}, values...)
		sort.Float64s(a)
		for _, p := range []int{50, 95, 99} {
			m[fmt.Sprintf("%s_p%d_ms", key, p)] = a[(len(a)*p+99)/100-1]
		}
	}
	return m
}
func metrics(w http.ResponseWriter, r *http.Request) {
	m := snapshot()
	state.Lock()
	g := state.gpu
	if state.running != nil && len(state.running.History) > 0 {
		history := state.running.History
		for k, v := range history[len(history)-1] {
			m["training_"+k] = v
		}
	}
	state.Unlock()
	m["gpu_memory_used_mib"] = g.Used
	m["gpu_temperature_celsius"] = g.Temperature
	m["gpu_util_percent"] = g.Util
	m["gpu_power_watts"] = g.Watts
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	for k, v := range m {
		fmt.Fprintf(w, "forge_%s %g\n", k, v)
	}
}
func chat(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	first := 0.
	count := 0
	ok := false
	defer func() { record(start, first, count, ok) }()
	var q struct {
		Model    string
		Messages []struct{ Role, Content string }
		Stream   bool
		Max      int `json:"max_tokens"`
		K        int `json:"top_k"`
		Seed     int
		Priority int
	}
	if json.NewDecoder(http.MaxBytesReader(w, r.Body, 16384)).Decode(&q) != nil || len(q.Messages) == 0 {
		fail(w, 400, "messages required")
		return
	}
	if q.Max == 0 {
		q.Max = 12
	}
	if q.K == 0 {
		q.K = 1
	}
	if q.Priority < 0 || q.Priority > 9 || q.K < 1 || q.K > 64 || q.Max < 1 || q.Max > 32 || q.Seed < -2147483648 || q.Seed > 2147483647 {
		fail(w, 400, "sampling bounds")
		return
	}
	select {
	case slots <- struct{}{}:
		defer func() { <-slots }()
	default:
		fail(w, 429, "queue full")
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 30*time.Second)
	defer cancel()
	locked := true
	select {
	case exclusive <- struct{}{}:
		defer func() {
			if locked {
				<-exclusive
			}
		}()
	case <-ctx.Done():
		fail(w, 408, "expired")
		return
	}
	v := release.Load()
	selected := &active
	if v == nil {
		fail(w, 404, "model unavailable")
		return
	}
	if q.Model != "" && q.Model != "forge" && q.Model != v.ID {
		extra := catalog[q.Model]
		if extra == nil {
			fail(w, 404, "model unavailable")
			return
		}
		v = &Release{Version: extra.version}
		selected = &extra.decoder
	}
	if *selected != nil {
		select {
		case <-(*selected).done:
			(*selected).close()
			*selected = nil
		default:
		}
	}
	if *selected == nil {
		var e error
		*selected, e = launch(v.Version)
		if e != nil {
			fail(w, 503, e.Error())
			return
		}
	}
	backend := *selected
	var parts []string
	for _, m := range q.Messages {
		parts = append(parts, m.Content)
	}
	ids := backend.encode(strings.Join(parts, "\n"))
	if len(ids) == 0 || len(ids)+q.Max-1 > plan(v.Preset).Context {
		fail(w, 400, "prompt and output exceed model context")
		return
	}
	id := fmt.Sprintf("chatcmpl-%x", start.UnixNano())
	packet := func(choice map[string]any, typ string) map[string]any {
		return map[string]any{"id": id, "created": start.Unix(), "object": typ, "model": v.ID, "choices": []any{choice}}
	}
	send := func(delta map[string]any, finish any) {
		data, _ := json.Marshal(packet(map[string]any{"index": 0, "delta": delta, "finish_reason": finish}, "chat.completion.chunk"))
		fmt.Fprintf(w, "data: %s\n\n", data)
		http.NewResponseController(w).Flush()
	}
	if q.Stream {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		send(map[string]any{"role": "assistant"}, nil)
	}
	var answer, tail string
	var e error
	promptCount := len(ids)
	sampled := false
	if !q.Stream && (q.Model == "" || q.Model == "forge") {
		before := time.Since(start).Seconds() * 1000
		if text, n, model, ttft, yes := sample(ctx, strings.Join(parts, "\n"), q.Max, q.K, q.Seed); yes {
			answer = text
			promptCount = n
			v = &Release{Version: Version{ID: model}}
			first = before + ttft
			count = q.Max
			sampled = true
		}
	}
	if !sampled {
		if ctx.Err() != nil {
			fail(w, 408, "expired")
			return
		}
		backend.leases.Add(1)
		defer backend.leases.Done()
		<-exclusive
		locked = false
		e = backend.submit(ctx, ids, q.Max, q.K, q.Seed, q.Priority, func(text string) {
			count++
			if count == 1 {
				first = time.Since(start).Seconds() * 1000
			}
			tail += text
			var s strings.Builder
			for len(tail) > 0 && utf8.FullRuneInString(tail) {
				c, n := utf8.DecodeRuneInString(tail)
				s.WriteRune(c)
				tail = tail[n:]
			}
			answer += s.String()
			if q.Stream && s.Len() > 0 {
				send(map[string]any{"content": s.String()}, nil)
			}
		})
	}
	if e != nil {
		if !q.Stream {
			fail(w, 503, e.Error())
		}
		return
	}
	if tail != "" {
		answer += "�"
		if q.Stream {
			send(map[string]any{"content": "�"}, nil)
		}
	}
	ok = true
	if q.Stream {
		send(map[string]any{}, "length")
		fmt.Fprint(w, "data: [DONE]\n\n")
		return
	}
	res := packet(map[string]any{"index": 0, "message": map[string]any{"role": "assistant", "content": answer}, "finish_reason": "length"}, "chat.completion")
	res["usage"] = map[string]int{"prompt_tokens": promptCount, "completion_tokens": count, "total_tokens": promptCount + count}
	respond(w, 200, res)
}
