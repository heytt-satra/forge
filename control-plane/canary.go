package main

import (
	"context"
	"errors"
	"net/http"
	"sync/atomic"
	"time"
)

// All mutable rollout fields and both decoder pipes are owned by exclusive.
// HTTP status readers see only immutable snapshots.
type CanaryReport struct {
	Candidate    Version
	Seen, Passed int
	State        string
}
type rollout struct {
	CanaryReport
	backend *Backend
}

var experiment *rollout
var report atomic.Pointer[CanaryReport]

func (c *rollout) publish() {
	r := c.CanaryReport
	report.Store(&r)
}
func discard(reason string) {
	if experiment == nil {
		return
	}
	experiment.State = reason
	experiment.publish()
	experiment.backend.close()
	experiment = nil
}
func canary(w http.ResponseWriter, r *http.Request) {
	if !deployLock.TryLock() {
		fail(w, 409, "release in progress")
		return
	}
	defer deployLock.Unlock()
	if r.Method == "DELETE" {
		exclusive <- struct{}{}
		defer func() { <-exclusive }()
		discard("cancelled")
		respond(w, 200, report.Load())
		return
	}
	if release.Load() == nil {
		fail(w, 409, "deploy a stable model first")
		return
	}
	bits, err := precision(r)
	if err != nil {
		fail(w, 400, err.Error())
		return
	}
	v, b, err := evaluate(Version{ID: r.PathValue("id"), Bits: bits})
	if err != nil {
		fail(w, 422, err.Error())
		return
	}
	exclusive <- struct{}{}
	defer func() { <-exclusive }()
	if prior := release.Load(); experiment != nil || (prior.ID == v.ID && prior.Bits == v.Bits) {
		b.close()
		fail(w, 409, "duplicate candidate or rollout in progress")
		return
	}
	experiment = &rollout{CanaryReport: CanaryReport{Candidate: v, State: "sampling"}, backend: b}
	experiment.publish()
	respond(w, 202, report.Load())
}

// Buffer before responding. A slow or broken candidate must never produce a
// partial completion alongside the stable retry. SSE remains pinned to stable.
func sample(ctx context.Context, prompt string, n, k, seed int) (string, int, string, float64, bool) {
	c := experiment
	if c == nil {
		return "", 0, "", 0, false
	}
	ids := c.backend.encode(prompt)
	if len(ids) == 0 || len(ids)+n-1 > plan(c.Candidate.Preset).Context {
		return "", 0, "", 0, false
	}
	c.Seen++
	c.publish()
	if c.Seen%5 != 0 {
		return "", 0, "", 0, false
	}
	now := time.Now()
	trial, cancel := context.WithTimeout(ctx, 500*time.Millisecond)
	defer cancel()
	text := ""
	ttft := 0.
	err := c.backend.generate(trial, ids, n, k, seed, func(s string) {
		if ttft == 0 {
			ttft = time.Since(now).Seconds() * 1000
		}
		text += s
	})
	if err != nil || time.Since(now) > 500*time.Millisecond {
		discard("reverted")
		return "", 0, "", 0, false
	}
	c.Passed++
	if c.Passed == 8 {
		if err := activate(c.Candidate, c.backend); err != nil {
			discard("reverted")
			return "", 0, "", 0, false
		}
		c.State = "promoted"
		experiment = nil
	}
	c.publish()
	return text, len(ids), c.Candidate.ID, ttft, true
}
func precision(r *http.Request) (int, error) {
	switch r.URL.Query().Get("bits") {
	case "", "8":
		return 8, nil
	case "4":
		return 4, nil
	case "32":
		return 32, nil
	}
	return 0, errors.New("invalid precision")
}
