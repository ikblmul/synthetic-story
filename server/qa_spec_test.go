package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/ikblmul/synthetic-story/memory"
)

// QA tests written from specs/go-memory-agent.md, not from the code.

const qaExtractJSON = `{"entities":[{"name":"Alice","type":"person"},{"name":"Acme","type":"org"}],"facts":[{"subject":"Alice","predicate":"works_at","object":"Acme","importance":0.7}]}`

func qaLLMServer() *memory.FakeLLM {
	return &memory.FakeLLM{Handler: func(_ []memory.ChatMessage, opts memory.ChatOptions) (string, error) {
		switch opts.Purpose {
		case "extract":
			return qaExtractJSON, nil
		case "answer":
			return "qa answer", nil
		}
		return "{}", nil
	}}
}

func qaReq(h http.Handler, method, path string, hdr map[string]string, body string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(method, path, strings.NewReader(body))
	for k, v := range hdr {
		req.Header.Set(k, v)
	}
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

func qaErrCode(rec *httptest.ResponseRecorder) string {
	var b struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &b)
	return b.Error.Code
}

// Spec 14 status map, one case per row.
func TestQAErrorMapping(t *testing.T) {
	cases := []struct {
		name   string
		err    error
		status int
		code   string
	}{
		{"degraded", fmt.Errorf("%w: wal", memory.ErrDegraded), 503, "degraded"},
		{"llm", fmt.Errorf("wrap: %w", memory.ErrLLM), 502, "llm_error"},
		{"queue", fmt.Errorf("%w", memory.ErrQueueFull), 429, "queue_full"},
		{"notfound", fmt.Errorf("%w", memory.ErrNotFound), 404, "not_found"},
		{"running", fmt.Errorf("%w: consolidation already running", memory.ErrConflict), 409, "conflict"},
		{"invalid", fmt.Errorf("%w: text", memory.ErrInvalid), 400, "invalid_input"},
		{"internal", errors.New("disk on fire at /secret/path key=sk-123"), 500, "internal"},
	}
	for _, c := range cases {
		rec := httptest.NewRecorder()
		writeErr(rec, c.err)
		if rec.Code != c.status || qaErrCode(rec) != c.code {
			t.Errorf("%s: got %d %q, want %d %q", c.name, rec.Code, qaErrCode(rec), c.status, c.code)
		}
		if c.name == "internal" && (strings.Contains(rec.Body.String(), "sk-123") || strings.Contains(rec.Body.String(), "disk on fire")) {
			t.Errorf("internal error leaks details: %s", rec.Body.String())
		}
	}
}

// Spec 16 and 14: scope, text length, bad query values, unknown fields, two JSON objects.
func TestQAHTTPValidation(t *testing.T) {
	h, _ := newTestServer(t, qaLLMServer(), "", 1<<20)
	type want struct {
		name, method, path, body string
		status                   int
		code                     string
	}
	cases := []want{
		{"bad scope on ingest", "POST", "/v1/ingest", `{"scope":"bad scope!","text":"x"}`, 400, "invalid_input"},
		{"text 8001 runes", "POST", "/v1/ingest", `{"text":"` + strings.Repeat("a", 8001) + `"}`, 400, "invalid_input"},
		{"bad scope in query", "GET", "/v1/stats?scope=bad%21", "", 400, "invalid_input"},
		{"non-int limit", "GET", "/v1/entities?limit=abc", "", 400, "invalid_input"},
		{"bad scope on entity", "GET", "/v1/entities/ent_1?scope=bad%21", "", 400, "invalid_input"},
		{"negative top_facts", "POST", "/v1/ask", `{"question":"where","top_facts":-1}`, 400, "invalid_input"},
		{"unknown field", "POST", "/v1/ask", `{"question":"where","bogus":1}`, 400, "invalid_input"},
		{"two objects", "POST", "/v1/ingest", `{"text":"a"} {"text":"b"}`, 400, "invalid_input"},
		{"consolidate bad json", "POST", "/v1/consolidate", `{bad`, 400, "invalid_input"},
		{"unknown entity", "GET", "/v1/entities/ent_999", "", 404, "not_found"},
	}
	for _, c := range cases {
		rec := qaReq(h, c.method, c.path, nil, c.body)
		if rec.Code != c.status || qaErrCode(rec) != c.code {
			t.Errorf("%s: got %d %q, want %d %q (%s)", c.name, rec.Code, qaErrCode(rec), c.status, c.code, rec.Body.String())
		}
	}
	// Empty scope means "default": the ingest lands in default.
	if rec := qaReq(h, "POST", "/v1/ingest", nil, `{"scope":"","text":"Alice works at Acme"}`); rec.Code != 200 {
		t.Fatalf("ingest with empty scope: %d %s", rec.Code, rec.Body.String())
	}
	rec := qaReq(h, "GET", "/v1/stats?scope=default", nil, "")
	var st map[string]any
	_ = json.Unmarshal(rec.Body.Bytes(), &st)
	if st["episodes"] != float64(1) {
		t.Errorf("stats for default after empty-scope ingest: episodes=%v, want 1", st["episodes"])
	}
}

// Spec 14: body above the limit gives 413 too_large.
func TestQABodyTooLargeIs413(t *testing.T) {
	h, _ := newTestServer(t, qaLLMServer(), "", 256)
	rec := qaReq(h, "POST", "/v1/ingest", nil, `{"text":"`+strings.Repeat("a", 300)+`"}`)
	if rec.Code != 413 || qaErrCode(rec) != "too_large" {
		t.Errorf("got %d %q, want 413 too_large", rec.Code, qaErrCode(rec))
	}
}

// Spec 14 auth: scheme and token edge cases.
func TestQAAuthEdgeCases(t *testing.T) {
	h, _ := newTestServer(t, qaLLMServer(), "qa-tok", 1<<20)
	cases := []struct {
		name, auth string
		status     int
	}{
		{"no header", "", 401},
		{"basic scheme", "Basic qa-tok", 401},
		{"wrong token", "Bearer wrong", 401},
		{"empty bearer", "Bearer ", 401},
		{"token as prefix", "Bearer qa-tok-extra", 401},
		{"right token", "Bearer qa-tok", 200},
	}
	for _, c := range cases {
		hdr := map[string]string{}
		if c.auth != "" {
			hdr["Authorization"] = c.auth
		}
		if rec := qaReq(h, "GET", "/v1/stats", hdr, ""); rec.Code != c.status {
			t.Errorf("%s: got %d, want %d", c.name, rec.Code, c.status)
		}
	}
	if rec := qaReq(h, "GET", "/healthz", nil, ""); rec.Code != 200 {
		t.Errorf("healthz without token: %d, want 200", rec.Code)
	}
}
