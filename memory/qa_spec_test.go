package memory

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
)

// QA tests written from specs/go-memory-agent.md, not from the code.

var qaCtx = context.Background()

func qaExtract(subj, pred, obj string) string {
	b, _ := json.Marshal(map[string]any{
		"entities": []map[string]string{{"name": subj, "type": "person"}, {"name": obj, "type": "org"}},
		"facts":    []map[string]any{{"subject": subj, "predicate": pred, "object": obj, "importance": 0.7}},
	})
	return string(b)
}

func qaLLM(extract func(text string) string) *FakeLLM {
	return &FakeLLM{Handler: func(msgs []ChatMessage, opts ChatOptions) (string, error) {
		switch opts.Purpose {
		case "extract":
			var all strings.Builder
			for _, m := range msgs {
				all.WriteString(m.Content)
			}
			return extract(all.String()), nil
		case "answer":
			return "qa answer", nil
		}
		return "{}", nil
	}}
}

// AC-QA degraded write path (spec 8 rule 3, 14 status map, 17 AC47).
func TestQADegradedWriteFailsReadsWork(t *testing.T) {
	llm := qaLLM(func(string) string { return qaExtract("Alice", "works_at", "Acme") })
	a, err := Open(testConfig(t.TempDir()), llm, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Ingest(qaCtx, IngestRequest{Text: "Alice works at Acme"}); err != nil {
		t.Fatalf("first ingest: %v", err)
	}
	if err := a.st.db.Close(); err != nil { // simulate the disk failing under the database
		t.Fatal(err)
	}
	if _, err := a.Ingest(qaCtx, IngestRequest{Text: "Alice works at Acme too"}); err == nil {
		t.Fatal("write after WAL failure must return an error")
	}
	if ok, _ := a.Healthy(); ok {
		t.Fatal("Healthy must be false after WAL failure")
	}
	if _, err := a.Ingest(qaCtx, IngestRequest{Text: "third note"}); !errors.Is(err, ErrDegraded) {
		t.Fatalf("later write: want ErrDegraded, got %v", err)
	}
	if !a.Stats("").Degraded {
		t.Fatal("Stats.Degraded must be true")
	}
	res, err := a.Search(qaCtx, SearchRequest{Question: "Where does Alice work?"})
	if err != nil {
		t.Fatalf("read after degrade must work: %v", err)
	}
	if !res.Found {
		t.Fatal("read after degrade must still find Alice")
	}
}

// AC12: "Acme Inc" after "Acme" is a second entity when embeddings are off.
func TestQAAcmeIncIsSeparateEntityWithoutEmbeddings(t *testing.T) {
	llm := &FakeLLM{Replies: map[string][]string{"extract": {
		qaExtract("Alice", "works_at", "Acme"),
		qaExtract("Alice", "works_at", "Acme Inc"),
	}}}
	a, err := Open(testConfig(t.TempDir()), llm, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, txt := range []string{"Alice works at Acme", "Alice works at Acme Inc"} {
		if _, err := a.Ingest(qaCtx, IngestRequest{Text: txt}); err != nil {
			t.Fatal(err)
		}
	}
	if n := entitiesNamed(a, "acme"); n != 1 {
		t.Errorf("acme entities = %d, want 1", n)
	}
	if n := entitiesNamed(a, "acme inc"); n != 1 {
		t.Errorf("acme inc entities = %d, want 1", n)
	}
}

// Spec 14 / 17 AC-scope: scope isolation on every ID lookup and delete.
func TestQAScopeIsolationOnIDs(t *testing.T) {
	a, err := Open(testConfig(t.TempDir()), qaLLM(func(string) string { return qaExtract("Alice", "works_at", "Acme") }), nil)
	if err != nil {
		t.Fatal(err)
	}
	res, err := a.Ingest(qaCtx, IngestRequest{Scope: "a", Text: "Alice works at Acme"})
	if err != nil {
		t.Fatal(err)
	}
	ents, err := a.FindEntities("a", "Alice", 10)
	if err != nil || len(ents) == 0 {
		t.Fatalf("find Alice in scope a: %v %v", ents, err)
	}
	id := ents[0].ID
	if _, err := a.GetEntity("b", id); !errors.Is(err, ErrNotFound) {
		t.Errorf("GetEntity other scope: want ErrNotFound, got %v", err)
	}
	if _, err := a.GetEpisode("b", res.EpisodeID); !errors.Is(err, ErrNotFound) {
		t.Errorf("GetEpisode other scope: want ErrNotFound, got %v", err)
	}
	if _, err := a.Neighbors("b", id, 1, false); !errors.Is(err, ErrNotFound) {
		t.Errorf("Neighbors other scope: want ErrNotFound, got %v", err)
	}
	if _, err := a.DeleteEntity("b", id, true); err != nil && !errors.Is(err, ErrNotFound) {
		t.Errorf("DeleteEntity other scope: unexpected error %v", err)
	}
	if _, err := a.DeleteEpisode("b", res.EpisodeID); err != nil && !errors.Is(err, ErrNotFound) {
		t.Errorf("DeleteEpisode other scope: unexpected error %v", err)
	}
	if _, err := a.GetEntity("a", id); err != nil {
		t.Errorf("other-scope delete removed scope a data: %v", err)
	}
	if _, err := a.GetEpisode("a", res.EpisodeID); err != nil {
		t.Errorf("other-scope delete removed scope a episode: %v", err)
	}
	if r, err := a.Search(qaCtx, SearchRequest{Scope: "b", Question: "Where does Alice work?"}); err != nil || r.Found {
		t.Errorf("search in scope b found scope a data: found=%v err=%v", r.Found, err)
	}
}

// Spec 7 validation rules: each one returns ErrInvalid.
func TestQAInputValidation(t *testing.T) {
	a, err := Open(testConfig(t.TempDir()), qaLLM(func(string) string { return qaExtract("Alice", "works_at", "Acme") }), nil)
	if err != nil {
		t.Fatal(err)
	}
	meta21 := map[string]string{}
	for i := 0; i < 21; i++ {
		meta21[fmt.Sprintf("k%d", i)] = "v"
	}
	bad := map[string]IngestRequest{
		"blank text":               {Text: "   "},
		"bad mode":                 {Text: "x", Mode: "later"},
		"bad role":                 {Text: "x", Role: "bot"},
		"scope with space":         {Scope: "bad scope!", Text: "x"},
		"scope 65 chars":           {Scope: strings.Repeat("a", 65), Text: "x"},
		"text 8001 runes":          {Text: strings.Repeat("é", 8001)},
		"21 metadata keys":         {Text: "x", Metadata: meta21},
		"metadata value 257 runes": {Text: "x", Metadata: map[string]string{"k": strings.Repeat("v", 257)}},
	}
	for name, req := range bad {
		if _, err := a.Ingest(qaCtx, req); !errors.Is(err, ErrInvalid) {
			t.Errorf("%s: want ErrInvalid, got %v", name, err)
		}
	}
	if _, err := a.Ingest(qaCtx, IngestRequest{Scope: strings.Repeat("a", 64), Text: strings.Repeat("é", 8000)}); err != nil {
		t.Errorf("64-char scope and 8000-rune text must be accepted: %v", err)
	}
	searches := map[string]SearchRequest{
		"blank question":     {Question: "   "},
		"question 2001":      {Question: strings.Repeat("q", 2001)},
		"negative top_facts": {Question: "where", TopFacts: -1},
		"negative top_ep":    {Question: "where", TopEpisodes: -1},
		"negative max_hops":  {Question: "where", MaxHops: -1},
		"bad scope":          {Scope: "bad!", Question: "where"},
	}
	for name, req := range searches {
		if _, err := a.Search(qaCtx, req); !errors.Is(err, ErrInvalid) {
			t.Errorf("search %s: want ErrInvalid, got %v", name, err)
		}
	}
	if _, err := a.Search(qaCtx, SearchRequest{Question: "where does alice work", TopFacts: 1000, MaxHops: 99}); err != nil {
		t.Errorf("above-max values must be clamped, not rejected: %v", err)
	}
}

// Spec 8 rule 5 and 6 (SQLite): many commits, then close and reopen from goagent.db.
func TestQAManyBatchesSurviveReopen(t *testing.T) {
	dir := t.TempDir()
	cfg := testConfig(dir)
	var replies []string
	for i := 0; i < 5; i++ {
		replies = append(replies, qaExtract(fmt.Sprintf("Person%d", i), "works_at", "Acme"))
	}
	a1, err := Open(cfg, &FakeLLM{Replies: map[string][]string{"extract": replies}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 5; i++ {
		if _, err := a1.Ingest(qaCtx, IngestRequest{Text: fmt.Sprintf("note %d", i)}); err != nil {
			t.Fatal(err)
		}
	}
	if err := a1.Close(); err != nil { // EXCLUSIVE lock: a1 must release goagent.db before a2 opens it
		t.Fatal(err)
	}
	a2, err := Open(cfg, &FakeLLM{}, nil)
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	if n := episodeCount(a2); n != 5 {
		t.Errorf("episodes after reopen = %d, want 5", n)
	}
	if n := len(allEdges(a2)); n != 5 {
		t.Errorf("edges after reopen = %d, want 5", n)
	}
	if n := entitiesNamed(a2, "acme"); n != 1 {
		t.Errorf("acme after reopen = %d, want 1", n)
	}
	if n := entitiesNamed(a2, "person3"); n != 1 {
		t.Errorf("person3 after reopen = %d, want 1", n)
	}
}

// Spec 13: mixed concurrent ingest, search and stats under -race.
func TestQAConcurrentIngestSearchStats(t *testing.T) {
	a, err := Open(testConfig(t.TempDir()), qaLLM(func(string) string { return qaExtract("Person", "likes", "Tea") }), nil)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 20; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			if _, err := a.Ingest(qaCtx, IngestRequest{Text: fmt.Sprintf("note %d", i)}); err != nil {
				t.Errorf("ingest %d: %v", i, err)
			}
		}(i)
	}
	for i := 0; i < 10; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := a.Search(qaCtx, SearchRequest{Question: "What does Person like?"}); err != nil {
				t.Errorf("search: %v", err)
			}
			_ = a.Stats("")
		}()
	}
	wg.Wait()
	if n := episodeCount(a); n != 20 {
		t.Errorf("episodes = %d, want 20", n)
	}
	if n := entitiesNamed(a, "person"); n != 1 {
		t.Errorf("person entities = %d, want 1", n)
	}
	if n := len(allEdges(a)); n != 1 {
		t.Errorf("edges = %d, want 1 (reinforced)", n)
	}
}
