package memory

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

// fastRetries makes the retry waits short for one test.
func fastRetries(t *testing.T) {
	t.Helper()
	old := retryWaits
	retryWaits = []time.Duration{time.Millisecond, time.Millisecond}
	t.Cleanup(func() { retryWaits = old })
}

func chatTestConfig(baseURL, key string) Config {
	cfg := DefaultConfig()
	cfg.LLMBaseURL = baseURL
	cfg.LLMAPIKey = key
	cfg.LLMModel = "test-model"
	cfg.LLMTimeout = 5 * time.Second
	return cfg
}

func TestOpenAIChatRequestShape(t *testing.T) {
	var mu sync.Mutex
	var path, auth string
	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		path = r.URL.Path
		auth = r.Header.Get("Authorization")
		body = map[string]any{}
		_ = json.NewDecoder(r.Body).Decode(&body)
		fmt.Fprint(w, `{"choices":[{"message":{"content":"hello"}}]}`)
	}))
	defer srv.Close()

	c := NewOpenAIClient(chatTestConfig(srv.URL+"/v1/", "k"))
	out, err := c.Chat(context.Background(), []ChatMessage{{Role: "user", Content: "hi"}},
		ChatOptions{Purpose: "extract", JSONMode: true})
	if err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	if out != "hello" {
		t.Errorf("content = %q, want hello", out)
	}
	if path != "/v1/chat/completions" {
		t.Errorf("path = %q", path)
	}
	if auth != "Bearer k" {
		t.Errorf("auth = %q", auth)
	}
	if body["model"] != "test-model" || body["temperature"] != float64(0) {
		t.Errorf("body model/temperature = %v / %v", body["model"], body["temperature"])
	}
	if _, ok := body["response_format"]; !ok {
		t.Error("response_format missing with JSONMode")
	}
	if msgs, ok := body["messages"].([]any); !ok || len(msgs) != 1 {
		t.Errorf("messages = %v", body["messages"])
	}
}

func TestOpenAIChatNoKeyNoJSONMode(t *testing.T) {
	var mu sync.Mutex
	var auth string
	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		auth = r.Header.Get("Authorization")
		body = map[string]any{}
		_ = json.NewDecoder(r.Body).Decode(&body)
		fmt.Fprint(w, `{"choices":[{"message":{"content":"x"}}]}`)
	}))
	defer srv.Close()

	c := NewOpenAIClient(chatTestConfig(srv.URL, ""))
	if _, err := c.Chat(context.Background(), []ChatMessage{{Role: "user", Content: "hi"}}, ChatOptions{Purpose: "answer"}); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	if auth != "" {
		t.Errorf("Authorization sent with empty key: %q", auth)
	}
	if _, ok := body["response_format"]; ok {
		t.Error("response_format sent without JSONMode")
	}
}

func TestOpenAIRetriesServerErrors(t *testing.T) {
	fastRetries(t)
	var mu sync.Mutex
	n := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		n++
		if n <= 2 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		fmt.Fprint(w, `{"choices":[{"message":{"content":"ok"}}]}`)
	}))
	defer srv.Close()

	out, err := NewOpenAIClient(chatTestConfig(srv.URL, "k")).Chat(context.Background(),
		[]ChatMessage{{Role: "user", Content: "hi"}}, ChatOptions{Purpose: "answer"})
	if err != nil {
		t.Fatalf("expected success on third try: %v", err)
	}
	mu.Lock()
	defer mu.Unlock()
	if out != "ok" || n != 3 {
		t.Errorf("out=%q tries=%d, want ok and 3", out, n)
	}
}

func TestOpenAINoRetryOn400(t *testing.T) {
	fastRetries(t)
	var mu sync.Mutex
	n := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		n++
		w.WriteHeader(http.StatusBadRequest)
		fmt.Fprint(w, "bad request")
	}))
	defer srv.Close()

	_, err := NewOpenAIClient(chatTestConfig(srv.URL, "k")).Chat(context.Background(),
		[]ChatMessage{{Role: "user", Content: "hi"}}, ChatOptions{Purpose: "answer"})
	if err == nil {
		t.Fatal("expected error")
	}
	mu.Lock()
	defer mu.Unlock()
	if n != 1 {
		t.Errorf("tries = %d, want 1", n)
	}
}

func TestOpenAIFinalErrorHasStatusNotKey(t *testing.T) {
	fastRetries(t)
	const secret = "secret-key-123"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		// The body echoes the key on purpose: the client must redact it.
		fmt.Fprintf(w, "boom, key was %s", secret)
	}))
	defer srv.Close()

	_, err := NewOpenAIClient(chatTestConfig(srv.URL, secret)).Chat(context.Background(),
		[]ChatMessage{{Role: "user", Content: "hi"}}, ChatOptions{Purpose: "answer"})
	if err == nil {
		t.Fatal("expected error")
	}
	if !strings.Contains(err.Error(), "500") {
		t.Errorf("error lacks status: %v", err)
	}
	if strings.Contains(err.Error(), secret) {
		t.Errorf("error holds the API key: %v", err)
	}
}

func TestOpenAIEmbedderOrdersByIndex(t *testing.T) {
	var mu sync.Mutex
	var path string
	var input []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		path = r.URL.Path
		var req struct {
			Input []string `json:"input"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		input = req.Input
		fmt.Fprint(w, `{"data":[{"index":1,"embedding":[0,1]},{"index":0,"embedding":[1,0]}]}`)
	}))
	defer srv.Close()

	cfg := chatTestConfig(srv.URL+"/v1", "")
	cfg.EmbedBaseURL = srv.URL + "/v1"
	cfg.EmbedModel = "emb"
	vecs, err := NewOpenAIEmbedder(cfg).Embed(context.Background(), []string{"a", "b"})
	if err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	if path != "/v1/embeddings" {
		t.Errorf("path = %q", path)
	}
	if len(input) != 2 || input[0] != "a" || input[1] != "b" {
		t.Errorf("input = %v", input)
	}
	if vecs[0][0] != 1 || vecs[1][1] != 1 {
		t.Errorf("vectors not in index order: %v", vecs)
	}
}
