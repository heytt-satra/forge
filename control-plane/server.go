package main

import (
	"crypto/subtle"
	"encoding/json"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"strings"
	"syscall"
	"time"
)

func respond(w http.ResponseWriter, code int, x any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(x)
}
func fail(w http.ResponseWriter, code int, s string) {
	respond(w, code, map[string]any{"error": map[string]string{"message": s}})
}
func protect(next http.Handler, token string) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
		if r.URL.Path == "/healthz" {
			respond(w, 200, "ok")
			return
		}
		if r.URL.Path == "/readyz" {
			state.Lock()
			available := state.gpu.Available
			state.Unlock()
			if !available {
				fail(w, 503, "GPU discovery pending")
				return
			}
			respond(w, 200, "ready")
			return
		}
		host := strings.Split(r.Host, ":")[0]
		if token == "" && host != "127.0.0.1" && host != "localhost" {
			fail(w, 403, "loopback only")
			return
		}
		if o := r.Header.Get("Origin"); o != "" && o != "http://"+r.Host && o != "https://"+r.Host {
			fail(w, 403, "origin")
			return
		}
		if token != "" && (strings.HasPrefix(r.URL.Path, "/api/") || strings.HasPrefix(r.URL.Path, "/v1/") || r.URL.Path == "/metrics") && subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte("Bearer "+token)) != 1 {
			fail(w, 401, "bearer token required")
			return
		}
		next.ServeHTTP(w, r)
	})
}
func main() {
	addr := os.Getenv("FORGE_ADDR")
	if addr == "" {
		addr = "127.0.0.1:8787"
	}
	token := os.Getenv("FORGE_TOKEN")
	host, _, e := net.SplitHostPort(addr)
	if e != nil || host != "127.0.0.1" && len(token) < 24 {
		log.Fatal("external bind requires FORGE_TOKEN of at least 24 characters")
	}
	if e = os.MkdirAll(root, 0700); e != nil {
		log.Fatal(e)
	}
	lock, e := os.OpenFile(root+"/lock", os.O_CREATE|os.O_RDWR, 0600)
	if e != nil || syscall.Flock(int(lock.Fd()), syscall.LOCK_NB|syscall.LOCK_EX) != nil {
		log.Fatal("registry already locked")
	}
	defer lock.Close()
	resume()
	restore()
	go monitor()
	go worker()
	mux := http.NewServeMux()
	mux.HandleFunc("POST /api/jobs", upload)
	mux.HandleFunc("DELETE /api/jobs/{id}", cancelJob)
	mux.HandleFunc("GET /api/status", func(w http.ResponseWriter, r *http.Request) {
		state.Lock()
		defer state.Unlock()
		respond(w, 200, map[string]any{"jobs": list(), "gpu": state.gpu, "release": release.Load(), "canary": report.Load(), "metrics": snapshot()})
	})
	mux.HandleFunc("GET /api/sample", func(w http.ResponseWriter, r *http.Request) { http.ServeFile(w, r, "training/corpus.txt") })
	mux.HandleFunc("POST /api/deploy/{id}", deploy)
	mux.HandleFunc("POST /api/rollback", rollback)
	mux.HandleFunc("POST /api/canary/{id}", canary)
	mux.HandleFunc("DELETE /api/canary", canary)
	mux.HandleFunc("POST /v1/chat/completions", chat)
	mux.HandleFunc("GET /metrics", metrics)
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, r *http.Request) {
		data := []map[string]string{}
		if v := release.Load(); v != nil {
			data = append(data, map[string]string{"id": v.ID, "object": "model", "owned_by": "forge"})
		}
		respond(w, 200, map[string]any{"object": "list", "data": data})
	})
	mux.Handle("GET /", http.FileServer(http.Dir("dashboard/dist")))
	fmt.Println("Forge listening on " + addr)
	srv := &http.Server{Addr: addr, Handler: protect(mux, token), ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 30 * time.Second, WriteTimeout: 90 * time.Second, IdleTimeout: 60 * time.Second}
	log.Fatal(srv.ListenAndServe())
}
