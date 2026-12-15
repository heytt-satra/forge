package main

import (
	"math"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestGate(t *testing.T) {
	if !gate(3, 3, 10, 120000) {
		t.Fatal("healthy rejected")
	}
	for _, v := range [][4]float64{{3.2, 3, 1, 1024}, {5, 5, 1, 1024}, {2, 3, 501, 1024}, {2, 3, 1, 65 << 20}, {math.NaN(), 3, 1, 32}, {2, 3, 0, 32}} {
		if gate(v[0], v[1], v[2], v[3]) {
			t.Fatal("unsafe promotion", v)
		}
	}
}
func TestPriority(t *testing.T) {
	state.jobs = map[string]*Job{"a": {Status: "queued", Priority: 2, Created: "1"}, "b": {Status: "queued", Priority: 2, Created: "2"}, "c": {Status: "queued", Priority: 9, Created: "3"}}
	if next() != state.jobs["c"] {
		t.Fatal("priority")
	}
	state.jobs["c"].Status = "cancelled"
	if next() != state.jobs["a"] {
		t.Fatal("fifo")
	}
}
func TestAuth(t *testing.T) {
	h := protect(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(204) }), "secret")
	for _, test := range []struct {
		auth, origin string
		code         int
	}{{"", "", 401}, {"Bearer secret", "", 204}, {"Bearer secret", "https://other", 403}} {
		r := httptest.NewRequest("POST", "http://localhost/api/jobs", nil)
		r.Header.Set("Authorization", test.auth)
		r.Header.Set("Origin", test.origin)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != test.code {
			t.Fatal(w.Code)
		}
	}
}
