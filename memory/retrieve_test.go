package memory

import (
	"context"
	"errors"
	"math"
	"strings"
	"testing"
	"time"
)

// putEntity writes an entity straight into the store (test helper).
func putEntity(t *testing.T, a *Agent, scope, name string) string {
	t.Helper()
	scope = testScope(scope)
	a.mu.Lock()
	defer a.mu.Unlock()
	e := Entity{ID: a.g.NewID("ent"), Scope: scope, Name: name, NormName: Normalize(name), Type: "thing", CreatedAt: testNow, UpdatedAt: testNow}
	if err := a.st.Commit([]Op{{T: OpEntity, Entity: &e}}); err != nil {
		t.Fatal(err)
	}
	return e.ID
}

// putEpisode writes an episode straight into the store (test helper).
func putEpisode(t *testing.T, a *Agent, scope, text string, when time.Time, status string, entities ...string) string {
	t.Helper()
	scope = testScope(scope)
	a.mu.Lock()
	defer a.mu.Unlock()
	ep := Episode{ID: a.g.NewID("epi"), Scope: scope, Text: text, Role: "user", Time: when, Status: status,
		Entities: append([]string{}, entities...), CreatedAt: testNow}
	if err := a.st.Commit([]Op{{T: OpEpisode, Episode: &ep}}); err != nil {
		t.Fatal(err)
	}
	return ep.ID
}

// putEdge writes an edge straight into the store. Missing times default to testNow (test helper).
func putEdge(t *testing.T, a *Agent, e Edge) string {
	t.Helper()
	e.Scope = testScope(e.Scope)
	a.mu.Lock()
	defer a.mu.Unlock()
	e.ID = a.g.NewID("edg")
	if e.ValidFrom.IsZero() {
		e.ValidFrom = testNow
	}
	if e.CreatedAt.IsZero() {
		e.CreatedAt = testNow
	}
	if e.LastAccessed.IsZero() {
		e.LastAccessed = testNow
	}
	if err := a.st.Commit([]Op{{T: OpEdge, Edge: &e}}); err != nil {
		t.Fatal(err)
	}
	return e.ID
}

// testScope maps "" to the default scope, as the API does.
func testScope(s string) string {
	if s == "" {
		return DefaultScope
	}
	return s
}

func edgeByID(a *Agent, id string) Edge {
	for _, e := range allEdges(a) {
		if e.ID == id {
			return e
		}
	}
	return Edge{}
}

func seedWeight(res SearchResult, name string) (float64, bool) {
	for _, s := range res.Seeds {
		if s.Name == name {
			return s.Weight, true
		}
	}
	return 0, false
}

func TestSeedExactMultiWordAndPartial(t *testing.T) {
	a := newTestAgent(t, t.TempDir(), &FakeLLM{}, nil)
	putEntity(t, a, "", "Alice")
	putEntity(t, a, "", "New York")
	res, err := a.Search(context.Background(), SearchRequest{Question: "Where does Alice work?"})
	if err != nil {
		t.Fatal(err)
	}
	if w, ok := seedWeight(res, "Alice"); !ok || w != 1 || len(res.Seeds) != 1 {
		t.Fatalf("seeds = %+v, want Alice weight 1", res.Seeds)
	}
	res, _ = a.Search(context.Background(), SearchRequest{Question: "Who lives in New York?"})
	if w, ok := seedWeight(res, "New York"); !ok || w != 1 || len(res.Seeds) != 1 {
		t.Fatalf("seeds = %+v, want New York weight 1", res.Seeds)
	}
	putEntity(t, a, "", "Acme Labs")
	putEntity(t, a, "", "Bob")
	res, _ = a.Search(context.Background(), SearchRequest{Question: "Tell Bob about Acme"})
	bob, _ := seedWeight(res, "Bob")
	acme, ok := seedWeight(res, "Acme Labs")
	// Bob: 1. Acme Labs: 0.5 * 1 / 2 = 0.25. Normalised: 0.8 and 0.2.
	if !ok || math.Abs(acme-0.2) > 1e-9 || math.Abs(bob-0.8) > 1e-9 {
		t.Fatalf("seeds = %+v, want Bob 0.8 and Acme Labs 0.2", res.Seeds)
	}
}

func TestPPRSumsToOneAndIsStable(t *testing.T) {
	nodes := []string{"a", "b", "c", "d"}
	idx := map[string]int{"a": 0, "b": 1, "c": 2, "d": 3}
	edges := []*Edge{
		{ID: "e1", Subject: "a", Object: "b", Sources: []string{"x"}},
		{ID: "e2", Subject: "b", Object: "c", Sources: []string{"x", "y"}},
		{ID: "e3", Subject: "c", Object: "d"},
	}
	s := []float64{1, 0, 0, 0}
	p1 := personalizedPageRank(nodes, idx, s, edges)
	p2 := personalizedPageRank(nodes, idx, s, edges)
	var sum float64
	for i, v := range p1 {
		sum += v
		if v != p2[i] {
			t.Fatalf("run 2 differs at %d: %v vs %v", i, v, p2[i])
		}
	}
	if math.Abs(sum-1) > 1e-6 {
		t.Fatalf("sum = %v, want 1", sum)
	}
}

// chainAgent builds Ann-Ben, Ben-Cal, Cal-Dan, each with its own episode.
func chainAgent(t *testing.T) (*Agent, map[string]string) {
	a := newTestAgent(t, t.TempDir(), &FakeLLM{}, nil)
	ids := map[string]string{}
	for _, n := range []string{"Ann", "Ben", "Cal", "Dan"} {
		ids[n] = putEntity(t, a, "", n)
	}
	pairs := [][2]string{{"Ann", "Ben"}, {"Ben", "Cal"}, {"Cal", "Dan"}}
	for i, p := range pairs {
		ep := putEpisode(t, a, "", "note about "+p[0]+" and "+p[1], testNow, "done", ids[p[0]], ids[p[1]])
		putEdge(t, a, Edge{ID: "", Scope: "", Subject: ids[p[0]], Predicate: "knows", Object: ids[p[1]],
			Importance: 0.5, Sources: []string{ep}, ValidFrom: testNow.Add(time.Duration(i) * time.Hour)})
	}
	return a, ids
}

func factPairs(res SearchResult) map[string]FactView {
	m := map[string]FactView{}
	for _, f := range res.Facts {
		m[f.Subject+"-"+f.Object] = f
	}
	return m
}

func TestMaxHopsAndDecay(t *testing.T) {
	a, _ := chainAgent(t)
	res, err := a.Search(context.Background(), SearchRequest{Question: "What about Ann?", MaxHops: 2})
	if err != nil {
		t.Fatal(err)
	}
	m := factPairs(res)
	if _, ok := m["Ann-Ben"]; !ok {
		t.Fatal("missing Ann-Ben")
	}
	if _, ok := m["Ben-Cal"]; !ok {
		t.Fatal("missing Ben-Cal")
	}
	if _, ok := m["Cal-Dan"]; ok {
		t.Fatal("Cal-Dan must not appear with MaxHops 2")
	}
	// AC24: the edge nearer the seed ranks higher (spec 10.4: rel uses the min of the end masses).
	if !(m["Ann-Ben"].Score > m["Ben-Cal"].Score) {
		t.Fatalf("Ann-Ben scored %v, Ben-Cal %v, want Ann-Ben higher", m["Ann-Ben"].Score, m["Ben-Cal"].Score)
	}
	res, _ = a.Search(context.Background(), SearchRequest{Question: "What about Ann?", MaxHops: 3})
	if _, ok := factPairs(res)["Cal-Dan"]; !ok {
		t.Fatal("Cal-Dan must appear with MaxHops 3")
	}
}

// rankPair writes two facts with the same endpoints and returns their scores.
func rankPair(t *testing.T, mutA, mutB func(*Edge)) (float64, float64) {
	a := newTestAgent(t, t.TempDir(), &FakeLLM{}, nil)
	ann := putEntity(t, a, "", "Ann")
	ben := putEntity(t, a, "", "Ben")
	for i, mut := range []func(*Edge){mutA, mutB} {
		ep := putEpisode(t, a, "", "fact "+string(rune('a'+i)), testNow, "done", ann, ben)
		e := Edge{Scope: "", Subject: ann, Predicate: []string{"likes", "knows"}[i], Object: ben, Importance: 0.5, Sources: []string{ep}}
		mut(&e)
		putEdge(t, a, e)
	}
	res, err := a.Search(context.Background(), SearchRequest{Question: "Ann", Touch: boolPtr(false)})
	if err != nil {
		t.Fatal(err)
	}
	m := map[string]float64{}
	for _, f := range res.Facts {
		m[f.Predicate] = f.Score
	}
	return m["likes"], m["knows"]
}

func boolPtr(b bool) *bool { return &b }

func TestRankingImportanceAccessAge(t *testing.T) {
	noop := func(*Edge) {}
	t.Run("importance", func(t *testing.T) {
		hi, lo := rankPair(t, func(e *Edge) { e.Importance = 0.9 }, func(e *Edge) { e.Importance = 0.1 })
		if !(hi > lo) {
			t.Fatalf("higher importance scored %v, lower %v", hi, lo)
		}
	})
	t.Run("access", func(t *testing.T) {
		many, few := rankPair(t, func(e *Edge) { e.AccessCount = 10 }, noop)
		if !(many > few) {
			t.Fatalf("more accessed scored %v, less %v", many, few)
		}
	})
	t.Run("age", func(t *testing.T) {
		old := func(e *Edge) {
			e.ValidFrom = testNow.Add(-400 * 24 * time.Hour)
			e.LastAccessed = e.ValidFrom
		}
		oldScore, newScore := rankPair(t, old, noop)
		if !(newScore > oldScore) {
			t.Fatalf("newer scored %v, older %v", newScore, oldScore)
		}
	})
}

func TestInvalidEdgesAndScope(t *testing.T) {
	a := newTestAgent(t, t.TempDir(), &FakeLLM{}, nil)
	ann := putEntity(t, a, "a", "Ann")
	ben := putEntity(t, a, "a", "Ben")
	ep := putEpisode(t, a, "a", "Ann lived in Paris", testNow, "done", ann, ben)
	to := testNow.Add(-time.Hour)
	putEdge(t, a, Edge{Scope: "a", Subject: ann, Predicate: "lives_in", Object: ben, Importance: 0.5, Sources: []string{ep}, ValidTo: &to, InvalidReason: "superseded"})
	res, _ := a.Search(context.Background(), SearchRequest{Scope: "a", Question: "Ann"})
	if len(res.Facts) != 0 {
		t.Fatalf("invalid edge returned by default: %+v", res.Facts)
	}
	res, _ = a.Search(context.Background(), SearchRequest{Scope: "a", Question: "Ann", IncludeHistory: true})
	if len(res.Facts) != 1 || !strings.Contains(res.Facts[0].Text, "until") {
		t.Fatalf("history facts = %+v, want one with until", res.Facts)
	}
	res, _ = a.Search(context.Background(), SearchRequest{Scope: "b", Question: "Ann"})
	if res.Found {
		t.Fatal("scope b must not see scope a")
	}
	if _, err := a.GetEntity("b", ann); !errors.Is(err, ErrNotFound) {
		t.Fatalf("GetEntity in other scope: %v, want ErrNotFound", err)
	}
}

func TestEpisodeScoreFormula(t *testing.T) {
	a := newTestAgent(t, t.TempDir(), &FakeLLM{}, nil)
	ann := putEntity(t, a, "", "Ann")
	var others []string
	for _, n := range []string{"Ben", "Cal", "Dan"} {
		others = append(others, putEntity(t, a, "", n))
	}
	ep := putEpisode(t, a, "", "Ann knows three people", testNow, "done", append([]string{ann}, others...)...)
	for i, o := range others {
		imp := []float64{0.9, 0.8, 0.1}[i]
		putEdge(t, a, Edge{Subject: ann, Predicate: "knows", Object: o, Importance: imp, Sources: []string{ep}})
	}
	res, err := a.Search(context.Background(), SearchRequest{Question: "Ann", TopFacts: 2, Touch: boolPtr(false)})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Facts) != 2 || len(res.Episodes) != 1 {
		t.Fatalf("facts %d episodes %d, want 2 and 1", len(res.Facts), len(res.Episodes))
	}
	want := 2.0 / 3.0 * math.Log(3)
	if math.Abs(res.Episodes[0].Score-want) > 1e-9 {
		t.Fatalf("episode score = %v, want %v", res.Episodes[0].Score, want)
	}
}

func TestContextFormatAndCap(t *testing.T) {
	a := newTestAgent(t, t.TempDir(), &FakeLLM{}, nil)
	ann := putEntity(t, a, "", "Ann")
	ben := putEntity(t, a, "", "Ben")
	ep := putEpisode(t, a, "", "Ann said hi.\nNew line here.", testNow, "done", ann, ben)
	to := time.Date(2026, 2, 10, 0, 0, 0, 0, time.UTC)
	from := time.Date(2026, 1, 5, 0, 0, 0, 0, time.UTC)
	putEdge(t, a, Edge{Subject: ann, Predicate: "works_at", Object: ben, Importance: 0.5, Sources: []string{ep}, ValidFrom: from, ValidTo: &to, InvalidReason: "superseded"})
	res, _ := a.Search(context.Background(), SearchRequest{Question: "Ann", IncludeHistory: true, Touch: boolPtr(false)})
	want := "Facts:\n- Ann works at Ben (valid from 2026-01-05, until 2026-02-10)\nEpisodes:\n- [2026-03-01] Ann said hi. New line here."
	if res.Context != want {
		t.Fatalf("context =\n%q\nwant\n%q", res.Context, want)
	}

	// Cap: 25 episodes of 400 runes each, one fact each.
	big := strings.Repeat("x", 400)
	for i := 0; i < 25; i++ {
		p := putEntity(t, a, "", "Pal"+strings.Repeat("z", i))
		e := putEpisode(t, a, "", big, testNow.Add(time.Duration(i)*time.Minute), "done", ann, p)
		putEdge(t, a, Edge{Subject: ann, Predicate: "knows", Object: p, Importance: 0.5, Sources: []string{e}})
	}
	res, _ = a.Search(context.Background(), SearchRequest{Question: "Ann", TopFacts: 100, TopEpisodes: 20, Touch: boolPtr(false)})
	if n := len([]rune(res.Context)); n > 6000 || n < 5000 {
		t.Fatalf("context has %d runes, want 5000..6000", n)
	}
	for _, line := range strings.Split(res.Context, "\n") {
		if !(strings.HasPrefix(line, "- ") || line == "Facts:" || line == "Episodes:") {
			t.Fatalf("line not whole: %q", line)
		}
	}
}

func TestAskNoMemoryMakesNoCall(t *testing.T) {
	llm := &FakeLLM{}
	a := newTestAgent(t, t.TempDir(), llm, nil)
	putEntity(t, a, "", "Alice")
	res, err := a.Ask(context.Background(), AskRequest{Question: "What is the weather?"})
	if err != nil {
		t.Fatal(err)
	}
	if res.Found || res.Answer != "I don't have any memory about that." {
		t.Fatalf("got found=%v answer=%q", res.Found, res.Answer)
	}
	if n := llm.CallCount("answer"); n != 0 {
		t.Fatalf("answer calls = %d, want 0", n)
	}
}

func TestEpisodeFallbackSeeds(t *testing.T) {
	a := newTestAgent(t, t.TempDir(), &FakeLLM{}, nil)
	ann := putEntity(t, a, "", "Ann")
	putEpisode(t, a, "", "Trip to the harbour with Ann", testNow, "done", ann)
	res, _ := a.Search(context.Background(), SearchRequest{Question: "Tell me about the harbour trip", Touch: boolPtr(false)})
	if !res.Found || len(res.Seeds) != 1 || res.Seeds[0].Name != "Ann" {
		t.Fatalf("seeds = %+v found=%v, want Ann", res.Seeds, res.Found)
	}
}

func TestAskOneAnswerCallWithMemoryText(t *testing.T) {
	llm := &FakeLLM{}
	a := newTestAgent(t, t.TempDir(), llm, nil)
	ann := putEntity(t, a, "", "Ann")
	ben := putEntity(t, a, "", "Ben")
	ep := putEpisode(t, a, "", "Ann knows Ben.", testNow, "done", ann, ben)
	putEdge(t, a, Edge{Subject: ann, Predicate: "knows", Object: ben, Importance: 0.5, Sources: []string{ep}})
	res, err := a.Ask(context.Background(), AskRequest{Question: "Who does Ann know?", Touch: boolPtr(false)})
	if err != nil {
		t.Fatal(err)
	}
	if n := llm.CallCount("answer"); n != 1 {
		t.Fatalf("answer calls = %d, want 1", n)
	}
	calls := llm.Calls()
	last := calls[len(calls)-1]
	want := "Memory:\n" + res.Context + "\n\nQuestion: Who does Ann know?"
	if got := last.Msgs[len(last.Msgs)-1].Content; got != want {
		t.Fatalf("user message = %q, want %q", got, want)
	}
}

func TestTouchDefaultPersistsAndFalseDoesNot(t *testing.T) {
	dir := t.TempDir()
	a := newTestAgent(t, dir, &FakeLLM{}, nil)
	ann := putEntity(t, a, "", "Ann")
	ben := putEntity(t, a, "", "Ben")
	ep := putEpisode(t, a, "", "Ann knows Ben.", testNow, "done", ann, ben)
	old := testNow.Add(-time.Hour)
	id := putEdge(t, a, Edge{Subject: ann, Predicate: "knows", Object: ben, Importance: 0.5, Sources: []string{ep}, LastAccessed: old})

	if _, err := a.Search(context.Background(), SearchRequest{Question: "Ann", Touch: boolPtr(false)}); err != nil {
		t.Fatal(err)
	}
	if e := edgeByID(a, id); e.AccessCount != 0 || !e.LastAccessed.Equal(old) {
		t.Fatalf("touch false changed edge: %+v", e)
	}
	if _, err := a.Search(context.Background(), SearchRequest{Question: "Ann"}); err != nil {
		t.Fatal(err)
	}
	if e := edgeByID(a, id); e.AccessCount != 1 || !e.LastAccessed.Equal(testNow) {
		t.Fatalf("after default search: count %d last %v", e.AccessCount, e.LastAccessed)
	}
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
	b, err := Open(testConfig(dir), &FakeLLM{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	if e := edgeByID(b, id); e.AccessCount != 1 || !e.LastAccessed.Equal(testNow) {
		t.Fatalf("after reopen: count %d last %v", e.AccessCount, e.LastAccessed)
	}
}

func TestNeighborsDepthAndHistory(t *testing.T) {
	a := newTestAgent(t, t.TempDir(), &FakeLLM{}, nil)
	ann := putEntity(t, a, "", "Ann")
	ben := putEntity(t, a, "", "Ben")
	cal := putEntity(t, a, "", "Cal")
	dan := putEntity(t, a, "", "Dan")
	ep := putEpisode(t, a, "", "graph", testNow, "done", ann, ben, cal, dan)
	to := testNow
	putEdge(t, a, Edge{Subject: ann, Predicate: "knows", Object: ben, Sources: []string{ep}})
	putEdge(t, a, Edge{Subject: ben, Predicate: "knows", Object: cal, Sources: []string{ep}})
	putEdge(t, a, Edge{Subject: ann, Predicate: "knew", Object: dan, Sources: []string{ep}, ValidTo: &to, InvalidReason: "superseded"})
	n1, _ := a.Neighbors("", ann, 1, false)
	if len(n1.Edges) != 1 {
		t.Fatalf("depth 1: %d edges, want 1", len(n1.Edges))
	}
	n2, _ := a.Neighbors("", ann, 2, false)
	if len(n2.Edges) != 2 {
		t.Fatalf("depth 2: %d edges, want 2", len(n2.Edges))
	}
	nh, _ := a.Neighbors("", ann, 1, true)
	if len(nh.Edges) != 2 {
		t.Fatalf("depth 1 with history: %d edges, want 2", len(nh.Edges))
	}
}
