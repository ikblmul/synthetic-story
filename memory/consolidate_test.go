package memory

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"
)

// openWith opens an agent in dir with cfg changed by mutate. It closes at the end of the test.
func openWith(t *testing.T, dir string, llm LLM, mutate func(*Config)) *Agent {
	t.Helper()
	cfg := testConfig(dir)
	mutate(&cfg)
	a, err := Open(cfg, llm, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = a.Close() })
	return a
}

func TestArchiveOldestDoneEpisodes(t *testing.T) {
	dir := t.TempDir()
	a := openWith(t, dir, &FakeLLM{}, func(c *Config) { c.MaxEpisodes = 2 })
	ann := putEntity(t, a, "", "Ann")
	ben := putEntity(t, a, "", "Ben")
	texts := []string{"alpha note one", "beta note two", "gamma note three", "delta note four"}
	var eps []string
	for i, txt := range texts {
		when := testNow.Add(time.Duration(i-4) * time.Hour)
		ep := putEpisode(t, a, "", txt, when, "done", ann, ben)
		putEdge(t, a, Edge{Subject: ann, Predicate: "knows", Object: ben, Importance: 0.5, Sources: []string{ep}})
		eps = append(eps, ep)
	}
	rep, err := a.Consolidate(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if rep.EpisodesArchived != 2 {
		t.Fatalf("archived = %d, want 2", rep.EpisodesArchived)
	}
	for i, id := range eps {
		ep, _ := a.GetEpisode("", id)
		if i < 2 && (ep.Text != "" || !ep.Archived) {
			t.Errorf("episode %d not archived: %+v", i, ep)
		}
		if i >= 2 && (ep.Text == "" || ep.Archived) {
			t.Errorf("episode %d wrongly archived", i)
		}
	}
	if n := len(allEdges(a)); n != 4 {
		t.Fatalf("edges = %d, want 4 (kept)", n)
	}
	res, _ := a.Search(context.Background(), SearchRequest{Question: "Ann", TopEpisodes: 20, Touch: boolPtr(false)})
	for _, e := range res.Episodes {
		if strings.Contains(e.Text, "alpha") || strings.Contains(e.Text, "beta") {
			t.Fatalf("archived text still shown: %q", e.Text)
		}
	}
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
	b := openWith(t, dir, &FakeLLM{}, func(c *Config) { c.MaxEpisodes = 2 })
	ep, _ := b.GetEpisode("", eps[0])
	if ep.Text != "" || !ep.Archived {
		t.Fatalf("archive not persisted: %+v", ep)
	}
}

func TestStaleEdgeBecomesInvalid(t *testing.T) {
	a := openWith(t, t.TempDir(), &FakeLLM{}, func(c *Config) { c.StaleDays = 1 })
	ann := putEntity(t, a, "", "Ann")
	ben := putEntity(t, a, "", "Ben")
	cal := putEntity(t, a, "", "Cal")
	ep := putEpisode(t, a, "", "x", testNow, "done", ann, ben, cal)
	old := testNow.Add(-48 * time.Hour)
	weak := putEdge(t, a, Edge{Subject: ann, Predicate: "knows", Object: ben, Importance: 0.1, CreatedAt: old, Sources: []string{ep}})
	strong := putEdge(t, a, Edge{Subject: ann, Predicate: "knows", Object: cal, Importance: 0.9, CreatedAt: old, Sources: []string{ep}})
	rep, err := a.Consolidate(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if rep.EdgesInvalidatedStale != 1 {
		t.Fatalf("stale = %d, want 1", rep.EdgesInvalidatedStale)
	}
	if e := edgeByID(a, weak); e.ValidTo == nil || e.InvalidReason != "stale" {
		t.Fatalf("weak edge: %+v", e)
	}
	if e := edgeByID(a, strong); e.ValidTo != nil {
		t.Fatalf("strong edge must stay valid: %+v", e)
	}
}

func TestHistoryTTLAndOrphansRemoved(t *testing.T) {
	a := openWith(t, t.TempDir(), &FakeLLM{}, func(c *Config) { c.HistoryTTLDays = 1 })
	ann := putEntity(t, a, "", "Ann")
	ben := putEntity(t, a, "", "Ben")
	lonely := putEntity(t, a, "", "Lonely")
	ep := putEpisode(t, a, "", "x", testNow, "done", ann, ben)
	gone := testNow.Add(-48 * time.Hour)
	putEdge(t, a, Edge{Subject: ann, Predicate: "knew", Object: ben, Sources: []string{ep}, ValidTo: &gone, InvalidReason: "superseded"})
	rep, err := a.Consolidate(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if rep.EdgesPruned != 1 {
		t.Fatalf("pruned = %d, want 1", rep.EdgesPruned)
	}
	if len(allEdges(a)) != 0 {
		t.Fatal("old invalid edge still present")
	}
	if rep.EntitiesPruned != 1 {
		t.Fatalf("entities pruned = %d, want 1 (Lonely)", rep.EntitiesPruned)
	}
	if _, err := a.GetEntity("", lonely); !errors.Is(err, ErrNotFound) {
		t.Fatalf("orphan still there: %v", err)
	}
}

func TestRequeueRetriesOnlyEligibleEpisodes(t *testing.T) {
	a := openWith(t, t.TempDir(), &FakeLLM{}, func(c *Config) { c.AsyncWorkers = 1 })
	ann := putEntity(t, a, "", "Ann")
	putEpisode(t, a, "", "pending one", testNow, "pending", ann)
	failedOnce := putEpisode(t, a, "", "failed once", testNow, "failed", ann)
	_ = failedOnce
	a.mu.Lock()
	ep := cloneEpisode(*a.g.episodes[failedOnce])
	ep.Attempts = 1
	_ = a.st.Commit([]Op{{T: OpEpisode, Episode: &ep}})
	a.mu.Unlock()
	spent := putEpisode(t, a, "", "failed three times", testNow, "failed", ann)
	a.mu.Lock()
	ep2 := cloneEpisode(*a.g.episodes[spent])
	ep2.Attempts = 3
	_ = a.st.Commit([]Op{{T: OpEpisode, Episode: &ep2}})
	a.mu.Unlock()

	rep, err := a.Consolidate(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if rep.EpisodesRequeued != 2 {
		t.Fatalf("requeued = %d, want 2 (pending and failed once)", rep.EpisodesRequeued)
	}
}

func TestConsolidateSecondRunRefused(t *testing.T) {
	a := openWith(t, t.TempDir(), &FakeLLM{}, func(c *Config) {})
	a.consolMu.Lock()
	defer a.consolMu.Unlock()
	_, err := a.Consolidate(context.Background())
	if !errors.Is(err, ErrInvalid) || !strings.Contains(err.Error(), "already running") {
		t.Fatalf("err = %v, want ErrInvalid already running", err)
	}
}

func TestConsolidationLoopStopsOnClose(t *testing.T) {
	a := openWith(t, t.TempDir(), &FakeLLM{}, func(c *Config) { c.ConsolidateEvery = 5 * time.Millisecond })
	time.Sleep(30 * time.Millisecond)
	done := make(chan error, 1)
	go func() { done <- a.Close() }()
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Close did not return; loop stuck")
	}
}
