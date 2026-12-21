package memory

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func waitStatus(t *testing.T, a *Agent, id, want string) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		ep, err := a.GetEpisode("", id)
		if err == nil && ep.Status == want {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("episode %s: status %q (err %v), want %q", id, ep.Status, err, want)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestAsyncIngestReturnsPendingThenDone(t *testing.T) {
	llm := &FakeLLM{Replies: map[string][]string{"extract": {aliceAcme}}}
	a := newTestAgent(t, t.TempDir(), llm, nil)
	res, err := a.Ingest(context.Background(), IngestRequest{Text: "Alice works at Acme", Mode: "async"})
	if err != nil {
		t.Fatal(err)
	}
	if res.Status != "pending" {
		t.Errorf("status = %q, want pending", res.Status)
	}
	waitStatus(t, a, res.EpisodeID, "done")
}

func TestAsyncQueueFullLeavesNoEpisode(t *testing.T) {
	release := make(chan struct{})
	llm := &FakeLLM{Handler: func([]ChatMessage, ChatOptions) (string, error) {
		<-release
		return "{}", nil
	}}
	cfg := testConfig(t.TempDir())
	cfg.AsyncWorkers = 1
	cfg.AsyncQueue = 1
	a, err := Open(cfg, llm, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = a.Close() })
	t.Cleanup(func() { close(release) }) // runs before Close, so workers can finish

	accepted, full := 0, false
	for i := 0; i < 5; i++ {
		_, err := a.Ingest(context.Background(), IngestRequest{Text: fmt.Sprintf("item %d", i), Mode: "async"})
		switch {
		case errors.Is(err, ErrQueueFull):
			full = true
		case err != nil:
			t.Fatal(err)
		default:
			accepted++
		}
	}
	if !full {
		t.Fatal("expected ErrQueueFull")
	}
	if n := episodeCount(a); n != accepted {
		t.Errorf("episodes = %d, want %d (rejected ingests leave none)", n, accepted)
	}
}

func TestRestartRequeuesPendingEpisode(t *testing.T) {
	dir := t.TempDir()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	llm1 := &FakeLLM{Handler: func([]ChatMessage, ChatOptions) (string, error) {
		cancel() // the caller goes away during the LLM call
		return "", errors.New("connection reset")
	}}
	a1 := newTestAgent(t, dir, llm1, nil)
	if _, err := a1.Ingest(ctx, IngestRequest{Text: "Alice works at Acme"}); !errors.Is(err, ErrLLM) {
		t.Fatalf("err = %v, want ErrLLM", err)
	}
	a1.mu.RLock()
	pending := a1.g.PendingEpisodes()
	a1.mu.RUnlock()
	if len(pending) != 1 {
		t.Fatalf("pending = %v, want one", pending)
	}
	if err := a1.Close(); err != nil {
		t.Fatal(err)
	}

	llm2 := &FakeLLM{Replies: map[string][]string{"extract": {aliceAcme}}}
	a2 := newTestAgent(t, dir, llm2, nil)
	waitStatus(t, a2, pending[0], "done")
}

func TestSyncLLMFailureMarksEpisodeFailed(t *testing.T) {
	llm := &FakeLLM{Replies: map[string][]string{"extract": {"not json at all"}}}
	a := newTestAgent(t, t.TempDir(), llm, nil)
	_, err := a.Ingest(context.Background(), IngestRequest{Text: "Alice works at Acme"})
	if !errors.Is(err, ErrLLM) {
		t.Fatalf("err = %v, want ErrLLM", err)
	}
	s := a.Stats("")
	if s.EpisodesByStatus["failed"] != 1 {
		t.Errorf("episodes by status = %v", s.EpisodesByStatus)
	}
	a.mu.RLock()
	defer a.mu.RUnlock()
	for _, ep := range a.g.episodes {
		if ep.Attempts != 1 || ep.Error == "" {
			t.Errorf("episode = %+v, want Attempts 1 and an error", ep)
		}
	}
}

// ingestScripted ingests text in scope with one scripted extract reply and returns the result.
func ingestScripted(t *testing.T, a *Agent, scope, text string) IngestResult {
	t.Helper()
	res, err := a.Ingest(context.Background(), IngestRequest{Scope: scope, Text: text})
	if err != nil {
		t.Fatal(err)
	}
	return res
}

// walAndSnapshotBytes returns the bytes of both disk files.
func walAndSnapshotBytes(t *testing.T, dir string) []byte {
	t.Helper()
	var all []byte
	for _, name := range []string{"wal.jsonl", "snapshot.json"} {
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil && !os.IsNotExist(err) {
			t.Fatal(err)
		}
		all = append(all, data...)
	}
	return all
}

func TestDeleteEntityPurgeRemovesAllTraces(t *testing.T) {
	dir := t.TempDir()
	alice := `{"entities":[{"name":"Alice","type":"person"},{"name":"Paris","type":"place"}],"facts":[{"subject":"Alice","predicate":"visited","object":"Paris","importance":0.5,"valid_from":"2026-01-01T00:00:00Z","negates":false}]}`
	bob := `{"entities":[{"name":"Bob","type":"person"},{"name":"Tea","type":"thing"}],"facts":[{"subject":"Bob","predicate":"likes","object":"Tea","importance":0.5,"valid_from":"2026-01-01T00:00:00Z","negates":false}]}`
	llm := &FakeLLM{Replies: map[string][]string{"extract": {alice, bob}}}
	a := newTestAgent(t, dir, llm, nil)
	res1, err := a.Ingest(context.Background(), IngestRequest{Text: "Alice visited Paris last spring."})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Ingest(context.Background(), IngestRequest{Text: "Bob likes tea."}); err != nil {
		t.Fatal(err)
	}
	aliceID := entityByNorm(a, "alice").ID

	del, err := a.DeleteEntity("", aliceID, true)
	if err != nil {
		t.Fatal(err)
	}
	if del.EntitiesDeleted != 2 || del.EpisodesDeleted != 1 || del.EdgesDeleted != 1 {
		t.Errorf("delete result = %+v, want 2 entities (Alice, orphan Paris), 1 episode, 1 edge", del)
	}
	if _, err := a.GetEntity("", aliceID); !errors.Is(err, ErrNotFound) {
		t.Errorf("GetEntity after delete: %v, want ErrNotFound", err)
	}
	if _, err := a.GetEpisode("", res1.EpisodeID); !errors.Is(err, ErrNotFound) {
		t.Errorf("GetEpisode after purge: %v, want ErrNotFound", err)
	}
	if n := len(allEdges(a)); n != 1 {
		t.Errorf("edges = %d, want 1 (Bob likes Tea)", n)
	}
	a.mu.RLock()
	for k := range a.g.byName {
		if strings.Contains(k, "alice") {
			t.Errorf("byName still has %q", k)
		}
	}
	for k := range a.g.entTokens {
		if strings.Contains(k, "alice") {
			t.Errorf("entTokens still has %q", k)
		}
	}
	for k := range a.g.epiTokens {
		if strings.Contains(k, "alice") || strings.Contains(k, "visited") {
			t.Errorf("epiTokens still has %q", k)
		}
	}
	a.mu.RUnlock()
	if bytes.Contains(walAndSnapshotBytes(t, dir), []byte("Alice")) {
		t.Error("disk files still hold the name Alice")
	}
}

func TestDeleteEntityWithoutPurgeKeepsEpisode(t *testing.T) {
	alice := `{"entities":[{"name":"Alice","type":"person"},{"name":"Paris","type":"place"}],"facts":[{"subject":"Alice","predicate":"visited","object":"Paris","importance":0.5,"valid_from":"2026-01-01T00:00:00Z","negates":false}]}`
	llm := &FakeLLM{Replies: map[string][]string{"extract": {alice}}}
	a := newTestAgent(t, t.TempDir(), llm, nil)
	res, err := a.Ingest(context.Background(), IngestRequest{Text: "Alice visited Paris last spring."})
	if err != nil {
		t.Fatal(err)
	}
	aliceID := entityByNorm(a, "alice").ID
	del, err := a.DeleteEntity("", aliceID, false)
	if err != nil {
		t.Fatal(err)
	}
	if del.EpisodesDeleted != 0 || del.EntitiesDeleted != 1 || del.EdgesDeleted != 1 {
		t.Errorf("delete result = %+v", del)
	}
	ep, err := a.GetEpisode("", res.EpisodeID)
	if err != nil {
		t.Fatalf("episode gone: %v", err)
	}
	for _, id := range ep.Entities {
		if id == aliceID {
			t.Error("episode still lists the deleted entity")
		}
	}
	if !strings.Contains(ep.Text, "Alice") {
		t.Error("episode text changed")
	}
}

func TestDeleteEpisodeKeepsSharedEdge(t *testing.T) {
	ep1 := `{"entities":[{"name":"Alice","type":"person"},{"name":"Bob","type":"person"},{"name":"Carol","type":"person"},{"name":"Tea","type":"thing"}],"facts":[{"subject":"Alice","predicate":"knows","object":"Bob","importance":0.5,"valid_from":"2026-01-01T00:00:00Z","negates":false},{"subject":"Carol","predicate":"likes","object":"Tea","importance":0.5,"valid_from":"2026-01-01T00:00:00Z","negates":false}]}`
	ep2 := `{"entities":[{"name":"Alice","type":"person"},{"name":"Bob","type":"person"}],"facts":[{"subject":"Alice","predicate":"knows","object":"Bob","importance":0.5,"valid_from":"2026-01-02T00:00:00Z","negates":false}]}`
	llm := &FakeLLM{Replies: map[string][]string{"extract": {ep1, ep2}}}
	a := newTestAgent(t, t.TempDir(), llm, nil)
	first, err := a.Ingest(context.Background(), IngestRequest{Text: "Alice knows Bob. Carol likes tea."})
	if err != nil {
		t.Fatal(err)
	}
	second, err := a.Ingest(context.Background(), IngestRequest{Text: "Alice still knows Bob."})
	if err != nil {
		t.Fatal(err)
	}
	del, err := a.DeleteEpisode("", first.EpisodeID)
	if err != nil {
		t.Fatal(err)
	}
	if del.EdgesDeleted != 1 || del.EpisodesDeleted != 1 {
		t.Errorf("delete result = %+v, want 1 edge (Carol likes Tea)", del)
	}
	eds := allEdges(a)
	if len(eds) != 1 || eds[0].Predicate != "knows" {
		t.Fatalf("edges = %+v, want the knows edge only", eds)
	}
	if len(eds[0].Sources) != 1 || eds[0].Sources[0] != second.EpisodeID {
		t.Errorf("sources = %v, want [%s]", eds[0].Sources, second.EpisodeID)
	}
}

func TestDeleteScopeLeavesOtherScopes(t *testing.T) {
	llm := &FakeLLM{Replies: map[string][]string{"extract": {aliceAcme, aliceAcme}}}
	a := newTestAgent(t, t.TempDir(), llm, nil)
	ingestScripted(t, a, "a", "Alice works at Acme")
	ingestScripted(t, a, "b", "Alice works at Acme")

	res, err := a.DeleteScope("a")
	if err != nil {
		t.Fatal(err)
	}
	if res.EntitiesDeleted != 2 || res.EpisodesDeleted != 1 || res.EdgesDeleted != 1 {
		t.Errorf("delete result = %+v", res)
	}
	if s := a.Stats("a"); s.Entities != 0 || s.Episodes != 0 {
		t.Errorf("scope a after delete: %+v", s)
	}
	if s := a.Stats("b"); s.Entities != 2 || s.EdgesValid != 1 {
		t.Errorf("scope b after delete: %+v", s)
	}
	if zero, err := a.DeleteScope("nope"); err != nil || zero != (DeleteResult{}) {
		t.Errorf("missing scope: %+v, %v", zero, err)
	}
}

func TestIngestValidation(t *testing.T) {
	a := newTestAgent(t, t.TempDir(), &FakeLLM{}, nil)
	cases := []IngestRequest{
		{Text: "   "},
		{Text: "ok", Role: "robot"},
		{Text: "ok", Mode: "later"},
		{Text: "ok", Scope: "bad scope!"},
	}
	for _, req := range cases {
		if _, err := a.Ingest(context.Background(), req); !errors.Is(err, ErrInvalid) {
			t.Errorf("Ingest(%+v) err = %v, want ErrInvalid", req, err)
		}
	}
}

func TestHealthyAndStats(t *testing.T) {
	llm := &FakeLLM{Replies: map[string][]string{"extract": {aliceAcme}}}
	a := newTestAgent(t, t.TempDir(), llm, &FakeEmbedder{})
	ingestScripted(t, a, "", "Alice works at Acme")
	if ok, _ := a.Healthy(); !ok {
		t.Error("Healthy = false")
	}
	s := a.Stats("")
	if s.Entities != 2 || s.Episodes != 1 || s.EdgesValid != 1 || !s.EmbeddingsOn || s.Degraded {
		t.Errorf("stats = %+v", s)
	}
	if s.EpisodesByStatus["done"] != 1 {
		t.Errorf("episodes by status = %v", s.EpisodesByStatus)
	}
}

func TestConcurrentIngestAndConsolidateProcessOnce(t *testing.T) {
	started := make(chan struct{}, 10)
	release := make(chan struct{})
	llm := &FakeLLM{Handler: func([]ChatMessage, ChatOptions) (string, error) {
		started <- struct{}{}
		<-release
		return aliceAcme, nil
	}}
	a := newTestAgent(t, t.TempDir(), llm, nil)
	done := make(chan error, 1)
	go func() {
		_, err := a.Ingest(context.Background(), IngestRequest{Text: "Alice works at Acme"})
		done <- err
	}()
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("Ingest did not reach the LLM call")
	}
	rep, err := a.Consolidate(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if rep.EpisodesRequeued != 0 {
		t.Errorf("requeued = %d, want 0 (the episode is in flight)", rep.EpisodesRequeued)
	}
	close(release)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	if n := llm.CallCount("extract"); n != 1 {
		t.Fatalf("extract calls = %d, want 1", n)
	}
}

func TestProcessSkipsEpisodeNotNeedingWork(t *testing.T) {
	llm := &FakeLLM{Replies: map[string][]string{"extract": {aliceAcme}}}
	a := newTestAgent(t, t.TempDir(), llm, nil)
	res := ingestScripted(t, a, "", "Alice works at Acme")
	if _, err := a.process(context.Background(), res.EpisodeID); !errors.Is(err, errSkipped) {
		t.Fatalf("process on a done episode: err = %v, want errSkipped", err)
	}
	if n := llm.CallCount("extract"); n != 1 {
		t.Fatalf("extract calls = %d, want 1", n)
	}
}
