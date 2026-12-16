package main

import "net/http"

// Only the holder of exclusive can inspect or change the warm catalog.
// Each lease is acquired under that same lock before submitting work.
type resident struct {
	version Version
	decoder *Backend
}

var catalog = make(map[string]*resident)

func models(w http.ResponseWriter, r *http.Request) {
	exclusive <- struct{}{}
	data := []map[string]string{}
	add := func(id string) {
		data = append(data, map[string]string{"id": id, "object": "model", "owned_by": "forge"})
	}
	if v := release.Load(); v != nil {
		add(v.ID)
	}
	for id := range catalog {
		add(id)
	}
	<-exclusive
	respond(w, 200, map[string]any{"object": "list", "data": data})
}

func evict(id string) *Backend {
	if x := catalog[id]; x != nil {
		delete(catalog, id)
		return x.decoder
	}
	return nil
}

func residency(w http.ResponseWriter, r *http.Request) {
	if !deployLock.TryLock() {
		fail(w, 409, "deployment in progress")
		return
	}
	defer deployLock.Unlock()
	id := r.PathValue("id")
	exclusive <- struct{}{}
	if r.Method == "DELETE" {
		b := evict(id)
		<-exclusive
		if b == nil {
			fail(w, 404, "secondary model unavailable")
			return
		}
		b.close()
		respond(w, 200, map[string]string{"unloaded": id})
		return
	}
	primary := release.Load()
	unavailable := primary == nil || id == primary.ID || catalog[id] != nil || len(catalog) >= 2 || experiment != nil
	<-exclusive
	if unavailable {
		fail(w, 409, "requires stable release, unique ID, free slot and no pending rollout")
		return
	}
	bits, err := precision(r)
	if err != nil {
		fail(w, 400, err.Error())
		return
	}
	v, b, err := evaluate(Version{ID: id, Bits: bits})
	if err != nil {
		fail(w, 422, err.Error())
		return
	}
	exclusive <- struct{}{}
	catalog[id] = &resident{v, b}
	<-exclusive
	respond(w, 201, v)
}
