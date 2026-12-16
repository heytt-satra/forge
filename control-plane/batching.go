package main

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type work struct {
	ctx                          context.Context
	ids                          []int
	remaining, k, seed, priority int
	tokens                       chan int
}
type decoderQueue struct {
	pending chan *work
	done    chan struct{}
	leases  sync.WaitGroup
}

var batchStats struct {
	width, maxWidth, used, capacity, hits, iterations, waiting atomic.Int64
}

// The scheduler is the only goroutine touching decoder stdin/stdout.
// A bounded channel per client decouples the GPU from slow SSE consumers.
func (b *Backend) generate(ctx context.Context, ids []int, n, k, seed int, emit func(string)) error {
	return b.submit(ctx, ids, n, k, seed, 0, emit)
}
func (b *Backend) submit(ctx context.Context, ids []int, n, k, seed, priority int, emit func(string)) error {
	q := &work{ctx: ctx, ids: ids, remaining: n, k: k, seed: seed, priority: priority, tokens: make(chan int, n)}
	select {
	case b.pending <- q:
	case <-ctx.Done():
		return ctx.Err()
	case <-b.done:
		return errors.New("decoder stopped")
	}
	for i := 0; i < n; i++ {
		select {
		case token := <-q.tokens:
			emit(b.dict[token])
		case <-ctx.Done():
			return ctx.Err()
		case <-b.done:
			return errors.New("decoder stopped")
		}
	}
	return nil
}
func (b *Backend) tick(batch [8]*work, width int) error {
	var line strings.Builder
	fmt.Fprint(&line, width)
	for i, q := range batch {
		if q == nil {
			continue
		}
		fmt.Fprintf(&line, " %d %d", i, len(q.ids))
		if len(q.ids) > 0 {
			fmt.Fprintf(&line, " %d %d %d", q.k, q.seed, len(b.dict))
			for _, id := range q.ids {
				fmt.Fprintf(&line, " %d", id)
			}
			q.ids = nil
		}
	}
	watchdog := time.AfterFunc(20*time.Second, func() { b.Process.Kill() })
	defer watchdog.Stop()
	if _, e := fmt.Fprintln(b.in, line.String()); e != nil {
		return e
	}
	if !b.out.Scan() {
		return errors.New("lost decoder")
	}
	response := strings.NewReader(b.out.Text())
	var hits, used, capacity int64
	if _, e := fmt.Fscan(response, &hits, &used, &capacity); e != nil {
		return e
	}
	batchStats.used.Store(used)
	batchStats.capacity.Store(capacity)
	batchStats.hits.Add(hits - b.prefixHits)
	b.prefixHits = hits
	batchStats.iterations.Add(1)
	for _, q := range batch {
		if q == nil {
			continue
		}
		var id int
		if _, e := fmt.Fscan(response, &id); e != nil || id < 0 || id >= len(b.dict) {
			return errors.New("bad token")
		}
		q.tokens <- id
		q.remaining--
	}
	return nil
}
func (b *Backend) schedule() {
	defer close(b.done)
	var batch [8]*work
	waiting := []*work{}
	width := 0
	defer func() { batchStats.width.Add(-int64(width)); batchStats.waiting.Add(-int64(len(waiting))) }()
	for {
		if width == 0 && len(waiting) == 0 {
			q, open := <-b.pending
			if !open {
				return
			}
			waiting = append(waiting, q)
			batchStats.waiting.Add(1)
		}
		// Snapshot finite arrivals so a permanent producer cannot starve a tick.
		for n := len(b.pending); n > 0; n-- {
			q := <-b.pending
			waiting = append(waiting, q)
			batchStats.waiting.Add(1)
		}
		sort.SliceStable(waiting, func(i, j int) bool { return waiting[i].priority > waiting[j].priority })
		for i, q := range batch {
			if q != nil && (q.ctx.Err() != nil || q.remaining == 0) {
				batch[i] = nil
				width--
				batchStats.width.Add(-1)
			}
			for batch[i] == nil && len(waiting) > 0 {
				next := waiting[0]
				waiting = waiting[1:]
				batchStats.waiting.Add(-1)
				if next.ctx.Err() != nil {
					continue
				}
				batch[i] = next
				width++
				batchStats.width.Add(1)
			}
		}
		if width == 0 {
			continue
		}
		for high := batchStats.maxWidth.Load(); high < int64(width); high = batchStats.maxWidth.Load() {
			if batchStats.maxWidth.CompareAndSwap(high, int64(width)) {
				break
			}
		}
		if e := b.tick(batch, width); e != nil {
			return
		}
	}
}
