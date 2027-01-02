package server

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/ikblmul/synthetic-story/memory"
)

const extractReply = `{"entities":[{"name":"Alice","type":"person"},{"name":"Acme","type":"org"}],` +
	`"facts":[{"subject":"Alice","predicate":"works_at","object":"Acme","importance":0.8}]}`

var fixedNow = time.Date(2026, 1, 5, 9, 0, 0, 0, time.UTC)

// scriptedLLM answers extraction with extractReply. answerErr, if set, is the error of the answer call.
func scriptedLLM(answerErr error) *memory.FakeLLM {
	return &memory.FakeLLM{Handler: func(_ []memory.ChatMessage, opts memory.ChatOptions) (string, error) {
		switch opts.Purpose {
		case "extract":
			return extractReply, nil
		case "answer":
			if answerErr != nil {
				return "", answerErr
			}
			return "The user works at Acme.", nil
		}
		return "{}", nil
	}}
}

// newTestServer opens an agent in a temp dir and returns its handler.
func newTestServer(t *testing.T, llm memory.LLM, token string, maxBody int64) (http.Handler, *memory.Agent) {
	t.Helper()
	cfg := memory.DefaultConfig()
	cfg.DataDir = t.TempDir()
	cfg.ConsolidateEvery = 0
	cfg.Now = func() time.Time { return fixedNow }
	a, err := memory.Open(cfg, llm, nil)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	t.Cleanup(func() { _ = a.Close() })
	return New(a, token, maxBody), a
}

type reply struct {
	code int
	body string
}

func do(t *testing.T, h http.Handler, method, path, token, body string) reply {
	t.Helper()
	req := httptest.NewRequest(method, path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return reply{code: rec.Code, body: rec.Body.String()}
}

func (r reply) obj(t *testing.T) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal([]byte(r.body), &m); err != nil {
		t.Fatalf("body is not a JSON object: %v: %s", err, r.body)
	}
	return m
}

func (r reply) wantCode(t *testing.T, code int) {
	t.Helper()
	if r.code != code {
		t.Fatalf("status = %d, want %d; body: %s", r.code, code, r.body)
	}
}

func (r reply) wantErrCode(t *testing.T, status int, code string) {
	t.Helper()
	r.wantCode(t, status)
	errObj, ok := r.obj(t)["error"].(map[string]any)
	if !ok || errObj["code"] != code {
		t.Fatalf("error code = %v, want %q; body: %s", errObj, code, r.body)
	}
}

func ingestAlice(t *testing.T, h http.Handler, token string) string {
	t.Helper()
	r := do(t, h, "POST", "/v1/ingest", token, `{"scope":"user-42","text":"I work at Acme now."}`)
	r.wantCode(t, http.StatusOK)
	return r.obj(t)["episode_id"].(string)
}

func TestIngestSyncAndAsync(t *testing.T) {
	h, _ := newTestServer(t, scriptedLLM(nil), "", 1<<20)
	r := do(t, h, "POST", "/v1/ingest", "", `{"scope":"user-42","text":"I work at Acme now."}`)
	r.wantCode(t, http.StatusOK)
	m := r.obj(t)
	if m["status"] != "done" || m["facts_added"] != float64(1) || m["episode_id"] == "" {
		t.Fatalf("sync result = %v", m)
	}
	r = do(t, h, "POST", "/v1/ingest", "", `{"scope":"user-42","text":"Bob likes tea.","mode":"async"}`)
	r.wantCode(t, http.StatusAccepted)
	if s := r.obj(t)["status"]; s != "pending" {
		t.Fatalf("async status = %v, want pending", s)
	}
}

func TestIngestErrors(t *testing.T) {
	h, _ := newTestServer(t, scriptedLLM(nil), "", 256)
	do(t, h, "POST", "/v1/ingest", "", `{"scope":"user-42"}`).wantErrCode(t, 400, "invalid_input")
	do(t, h, "POST", "/v1/ingest", "", `{"scope":"user-42","text":"x","bogus":1}`).wantErrCode(t, 400, "invalid_input")
	big := `{"scope":"user-42","text":"` + strings.Repeat("a", 300) + `"}`
	do(t, h, "POST", "/v1/ingest", "", big).wantErrCode(t, 413, "too_large")
}

func TestIngestLLMFailureIs502(t *testing.T) {
	llm := &memory.FakeLLM{Handler: func(_ []memory.ChatMessage, opts memory.ChatOptions) (string, error) {
		if opts.Purpose == "extract" {
			return "not json", nil
		}
		return "{}", nil
	}}
	h, _ := newTestServer(t, llm, "", 1<<20)
	do(t, h, "POST", "/v1/ingest", "", `{"scope":"user-42","text":"I work at Acme."}`).wantErrCode(t, 502, "llm_error")
}

func TestAskAndSearch(t *testing.T) {
	llm := scriptedLLM(nil)
	h, _ := newTestServer(t, llm, "", 1<<20)
	ingestAlice(t, h, "")

	r := do(t, h, "POST", "/v1/ask", "", `{"scope":"user-42","question":"Where does Alice work?"}`)
	r.wantCode(t, http.StatusOK)
	m := r.obj(t)
	for _, k := range []string{"answer", "facts", "episodes", "seeds", "context", "found"} {
		if _, ok := m[k]; !ok {
			t.Fatalf("ask response has no %q: %s", k, r.body)
		}
	}
	if m["found"] != true || m["answer"] != "The user works at Acme." {
		t.Fatalf("ask = %v", m)
	}
	before := llm.CallCount("answer")

	r = do(t, h, "POST", "/v1/search", "", `{"scope":"user-42","question":"Where does Alice work?"}`)
	r.wantCode(t, http.StatusOK)
	m = r.obj(t)
	if _, ok := m["answer"]; ok {
		t.Fatalf("search response has answer: %s", r.body)
	}
	if m["found"] != true {
		t.Fatalf("search found = %v", m["found"])
	}
	if llm.CallCount("answer") != before {
		t.Fatalf("search made an answer call")
	}
}

func TestAskLLMErrorIs502(t *testing.T) {
	h, _ := newTestServer(t, scriptedLLM(errors.New("upstream down")), "", 1<<20)
	ingestAlice(t, h, "")
	do(t, h, "POST", "/v1/ask", "", `{"scope":"user-42","question":"Where does Alice work?"}`).wantErrCode(t, 502, "llm_error")
}

func TestEntityRoutes(t *testing.T) {
	h, _ := newTestServer(t, scriptedLLM(nil), "", 1<<20)
	ingestAlice(t, h, "")

	r := do(t, h, "GET", "/v1/entities?scope=user-42&q=Alice", "", "")
	r.wantCode(t, http.StatusOK)
	list, _ := r.obj(t)["entities"].([]any)
	if len(list) == 0 {
		t.Fatalf("no entity found: %s", r.body)
	}
	id := list[0].(map[string]any)["id"].(string)

	r = do(t, h, "GET", "/v1/entities/"+id+"?scope=user-42", "", "")
	r.wantCode(t, http.StatusOK)
	if strings.Contains(r.body, `"vec"`) {
		t.Fatalf("entity JSON has vec: %s", r.body)
	}
	r = do(t, h, "GET", "/v1/entities/"+id+"/neighbors?scope=user-42&depth=1", "", "")
	r.wantCode(t, http.StatusOK)
	if strings.Contains(r.body, `"vec"`) {
		t.Fatalf("neighbors JSON has vec: %s", r.body)
	}
	do(t, h, "GET", "/v1/entities/ent_nope?scope=user-42", "", "").wantErrCode(t, 404, "not_found")
	do(t, h, "GET", "/v1/entities/ent_nope/neighbors?scope=user-42", "", "").wantErrCode(t, 404, "not_found")
}

func TestDeleteRoutes(t *testing.T) {
	h, _ := newTestServer(t, scriptedLLM(nil), "", 1<<20)
	epi := ingestAlice(t, h, "")

	r := do(t, h, "GET", "/v1/entities?scope=user-42&q=Alice", "", "")
	id := r.obj(t)["entities"].([]any)[0].(map[string]any)["id"].(string)
	r = do(t, h, "DELETE", "/v1/entities/"+id+"?scope=user-42", "", "")
	r.wantCode(t, http.StatusOK)
	if _, ok := r.obj(t)["entities_deleted"]; !ok {
		t.Fatalf("delete entity body: %s", r.body)
	}
	do(t, h, "GET", "/v1/entities/"+id+"?scope=user-42", "", "").wantErrCode(t, 404, "not_found")

	epi2 := ingestAlice(t, h, "")
	r = do(t, h, "DELETE", "/v1/episodes/"+epi2+"?scope=user-42", "", "")
	r.wantCode(t, http.StatusOK)
	if _, ok := r.obj(t)["episodes_deleted"]; !ok {
		t.Fatalf("delete episode body: %s", r.body)
	}
	do(t, h, "GET", "/v1/episodes/"+epi2+"?scope=user-42", "", "").wantErrCode(t, 404, "not_found")
	do(t, h, "GET", "/v1/episodes/"+epi+"?scope=user-42", "", "").wantErrCode(t, 404, "not_found") // purged with Alice

	r = do(t, h, "DELETE", "/v1/scopes/user-42", "", "")
	r.wantCode(t, http.StatusOK)
	if _, ok := r.obj(t)["edges_deleted"]; !ok {
		t.Fatalf("delete scope body: %s", r.body)
	}
	do(t, h, "GET", "/v1/episodes/"+epi+"?scope=user-42", "", "").wantErrCode(t, 404, "not_found")
}

func TestHealthzAndStats(t *testing.T) {
	h, _ := newTestServer(t, scriptedLLM(nil), "", 1<<20)
	r := do(t, h, "GET", "/healthz", "", "")
	r.wantCode(t, http.StatusOK)
	if strings.TrimSpace(r.body) != `{"status":"ok"}` {
		t.Fatalf("healthz body = %s", r.body)
	}
	ingestAlice(t, h, "")
	r = do(t, h, "GET", "/v1/stats?scope=user-42", "", "")
	r.wantCode(t, http.StatusOK)
	m := r.obj(t)
	if m["entities"] != float64(2) || m["episodes"] != float64(1) || m["edges_valid"] != float64(1) {
		t.Fatalf("stats = %v", m)
	}
}

func TestAuthToken(t *testing.T) {
	const token = "s3cret-test-token"
	h, _ := newTestServer(t, scriptedLLM(nil), token, 1<<20)

	do(t, h, "GET", "/healthz", "", "").wantCode(t, http.StatusOK)

	routes := []struct{ method, path, body string }{
		{"GET", "/v1/stats", ""},
		{"POST", "/v1/ingest", `{"text":"x"}`},
		{"POST", "/v1/ask", `{"question":"x"}`},
		{"POST", "/v1/search", `{"question":"x"}`},
		{"GET", "/v1/entities", ""},
		{"GET", "/v1/entities/ent_1", ""},
		{"GET", "/v1/episodes/epi_1", ""},
		{"DELETE", "/v1/scopes/default", ""},
		{"POST", "/v1/consolidate", ""},
	}
	for _, rt := range routes {
		do(t, h, rt.method, rt.path, "", rt.body).wantErrCode(t, 401, "unauthorized")
		do(t, h, rt.method, rt.path, "wrong", rt.body).wantErrCode(t, 401, "unauthorized")
	}
	do(t, h, "GET", "/v1/stats", token, "").wantCode(t, http.StatusOK)
	do(t, h, "POST", "/v1/ingest", token, `{"text":"Alice works at Acme."}`).wantCode(t, http.StatusOK)
}

func TestConsolidateRoute(t *testing.T) {
	h, _ := newTestServer(t, scriptedLLM(nil), "", 1<<20)
	r := do(t, h, "POST", "/v1/consolidate", "", "")
	r.wantCode(t, http.StatusOK)
	for _, k := range []string{"episodes_archived", "edges_invalidated_stale", "edges_pruned", "entities_pruned", "episodes_requeued"} {
		if _, ok := r.obj(t)[k]; !ok {
			t.Fatalf("consolidate has no %q: %s", k, r.body)
		}
	}
	do(t, h, "POST", "/v1/consolidate", "", "{}").wantCode(t, http.StatusOK)
	do(t, h, "POST", "/v1/consolidate", "", `{"x":1}`).wantErrCode(t, 400, "invalid_input")
}

func TestRestartKeepsFacts(t *testing.T) {
	cfg := memory.DefaultConfig()
	cfg.DataDir = t.TempDir()
	cfg.ConsolidateEvery = 0
	cfg.Now = func() time.Time { return fixedNow }

	a1, err := memory.Open(cfg, scriptedLLM(nil), nil)
	if err != nil {
		t.Fatalf("open 1: %v", err)
	}
	h1 := New(a1, "", cfg.MaxBodyBytes)
	ingestAlice(t, h1, "")
	before := do(t, h1, "POST", "/v1/search", "", `{"scope":"user-42","question":"Where does Alice work?"}`)
	before.wantCode(t, http.StatusOK)
	if err := a1.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}

	a2, err := memory.Open(cfg, scriptedLLM(nil), nil)
	if err != nil {
		t.Fatalf("open 2: %v", err)
	}
	defer a2.Close()
	h2 := New(a2, "", cfg.MaxBodyBytes)
	after := do(t, h2, "POST", "/v1/ask", "", `{"scope":"user-42","question":"Where does Alice work?"}`)
	after.wantCode(t, http.StatusOK)
	if texts(t, before) != texts(t, after) || texts(t, after) == "" {
		t.Fatalf("facts differ after restart:\nbefore: %s\nafter:  %s", texts(t, before), texts(t, after))
	}
	if after.obj(t)["answer"] != "The user works at Acme." {
		t.Fatalf("answer after restart = %v", after.obj(t)["answer"])
	}
}

// texts returns the fact texts of a response, joined.
func texts(t *testing.T, r reply) string {
	t.Helper()
	list, _ := r.obj(t)["facts"].([]any)
	var out []string
	for _, f := range list {
		out = append(out, f.(map[string]any)["text"].(string))
	}
	return strings.Join(out, " | ")
}

// AC-S20: after a write, /v1/stats has db_bytes above 0 and no wal_bytes or last_snapshot.
func TestStatsReportsDBBytesNotWAL(t *testing.T) {
	h, _ := newTestServer(t, scriptedLLM(nil), "", 1<<20)
	do(t, h, http.MethodPost, "/v1/ingest", "", `{"scope":"s","text":"Alice works at Acme.","mode":"sync"}`).wantCode(t, http.StatusOK)
	r := do(t, h, http.MethodGet, "/v1/stats?scope=s", "", "")
	r.wantCode(t, http.StatusOK)
	m := r.obj(t)
	if v, ok := m["db_bytes"].(float64); !ok || v <= 0 {
		t.Errorf("db_bytes = %v, want a number above 0", m["db_bytes"])
	}
	for _, k := range []string{"wal_bytes", "last_snapshot"} {
		if _, ok := m[k]; ok {
			t.Errorf("stats has %q, want it removed", k)
		}
	}
}

func TestKeyFactsRoute(t *testing.T) {
	h, _ := newTestServer(t, scriptedLLM(nil), "", 1<<20)
	if r := do(t, h, "GET", "/v1/facts/key?scope=u", "", ""); r.code != 200 || strings.TrimSpace(r.body) != `{"facts":[]}` {
		t.Fatalf("empty scope: %d %s", r.code, r.body)
	}
	if r := do(t, h, "POST", "/v1/ingest", "", `{"scope":"u","text":"Alice works at Acme"}`); r.code != 200 && r.code != 201 {
		t.Fatalf("ingest: %d %s", r.code, r.body)
	}
	if r := do(t, h, "GET", "/v1/facts/key?scope=u&limit=3", "", ""); r.code != 200 || !strings.Contains(r.body, "Alice works at Acme") {
		t.Errorf("key facts: %d %s", r.code, r.body)
	}
	if r := do(t, h, "GET", "/v1/facts/key?limit=-1", "", ""); r.code != 400 {
		t.Errorf("limit -1: %d %s", r.code, r.body)
	}
}
