package memory

import (
	"context"
	"fmt"
	"os"
	"regexp"
	"sort"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

// The skills test scores the memory on four skills apart, because one average hides a skill that is broken:
// finding a fact, using a text right after it came in, joining facts of different sessions, and handling a conflict.
// It also scores "I don't know", and it has limits for the time and for the size of the context.
//
// By default a scripted model reads the texts, so the score is about this library only. SKILLS_LLM=1 uses the model
// of the LLM_* settings instead, and then the score is about both. It costs about 150 calls.

type said struct {
	day  int // days from testNow
	role string
	text string
}

type skillCase struct {
	skill, name string
	before      []said
	waiting     string // comes in last, in async mode, and the question does not wait for it
	question    string
	hops        int      // 0 is the default, which follows two links
	want        []string // all must be in the part of the context that is current
	not         []string // none may be there
	unknown     bool     // the right answer is that the memory does not have it
	realOnly    bool     // depends on the answer of the model
}

var skillCases = []skillCase{
	{skill: "find", name: "one fact", before: []said{{-9, "user", "Ana lives in Berlin."}}, question: "Where does Ana live?", want: []string{"Berlin"}},
	{skill: "find", name: "one of two people", before: []said{{-9, "user", "Ana lives in Berlin. Bo lives in Oslo."}}, question: "Where does Bo live?", want: []string{"Oslo"}},
	{skill: "find", name: "two facts of one person", before: []said{{-9, "user", "Ana lives in Berlin."}, {-4, "user", "Ana trains in Potsdam."}}, question: "What do we know about Ana?", want: []string{"Berlin", "Potsdam"}},
	{skill: "find", name: "the assistant said it", before: []said{{-9, "assistant", "Ana booked in Lisbon."}}, question: "Where did Ana book?", want: []string{"Lisbon"}},

	{skill: "learn", name: "just came in", waiting: "Ana parks in Garage7.", question: "Where does Ana park?", want: []string{"Garage7"}},
	{skill: "learn", name: "correction just came in", before: []said{{-9, "user", "Ana lives in Berlin."}, {0, "user", "Ana lives in Rome."}}, question: "Where does Ana live?", want: []string{"Rome"}, not: []string{"Berlin"}},

	{skill: "join", name: "two sessions", before: []said{{-90, "user", "Ana works in Acme."}, {-3, "user", "Acme sits in Madrid."}}, question: "In which city is the company of Ana?", want: []string{"Acme", "Madrid"}},
	{skill: "join", name: "three sessions", before: []said{{-90, "user", "Ana works in Acme."}, {-30, "user", "Acme sits in Madrid."}, {-3, "note", "Madrid lies in Spain."}}, question: "In which country is the company of Ana?", hops: 3, want: []string{"Madrid", "Spain"}},

	{skill: "conflict", name: "a newer fact", before: []said{{-300, "user", "Ana lives in Paris."}, {-9, "user", "Ana lives in Berlin."}}, question: "Where does Ana live now?", want: []string{"Berlin"}, not: []string{"Paris"}},
	{skill: "conflict", name: "an old text comes late", before: []said{{-9, "user", "Ana lives in Berlin."}, {-300, "user", "Ana lives in Paris."}}, question: "Where does Ana live now?", want: []string{"Berlin"}, not: []string{"Paris"}},
	{skill: "conflict", name: "an agent contradicts the person", before: []said{{-9, "user", "Ana lives in Berlin."}, {-3, "assistant", "Ana lives in Paris."}}, question: "Where does Ana live now?", want: []string{"Ana lives in Berlin", "said by the assistant"}},
	{skill: "conflict", name: "a denial", before: []said{{-9, "user", "Ana lives in Berlin."}, {-3, "user", "Ana no longer lives in Berlin."}}, question: "Where does Ana live now?", not: []string{"Ana lives in Berlin (valid"}},

	{skill: "unknown", name: "nothing about it", before: []said{{-9, "user", "Ana lives in Berlin."}}, question: "Which fuel does the tractor need?", unknown: true},
	{skill: "unknown", name: "a known person, an unknown thing", before: []said{{-9, "user", "Ana lives in Berlin."}}, question: "What is the blood type of Ana?", unknown: true, realOnly: true},
}

const (
	skillNoise      = 300                    // other facts in the same scope
	skillMaxLatency = 250 * time.Millisecond // the slowest search; a search calls no LLM
	skillMaxContext = 3000                   // characters that one search adds to a prompt
)

var saysUnknown = regexp.MustCompile(`(?i)(do(es)? not|don't|doesn't|no) (have|know|contain|say|mention|memory|information)`)

func TestSkills(t *testing.T) {
	cfg := DefaultConfig()
	var llm LLM = &scripted{}
	real := os.Getenv("SKILLS_LLM") == "1"
	if real {
		var err error
		if cfg, err = ConfigFromEnv(); err != nil {
			t.Fatal(err)
		}
		if err = cfg.Validate(); err != nil {
			t.Fatal(err)
		}
		llm = NewOpenAIClient(cfg)
	}
	ctx := context.Background()
	total, good := map[string]int{}, map[string]int{}
	var slowest time.Duration
	biggest := 0
	for _, c := range skillCases {
		if c.realOnly && !real {
			continue
		}
		cfg.DataDir, cfg.ConsolidateEvery, cfg.Now = t.TempDir(), 0, func() time.Time { return testNow }
		cfg.Fsync = false
		a, err := Open(cfg, llm, nil)
		if err != nil {
			t.Fatal(err)
		}
		addNoise(t, a)
		for _, s := range c.before {
			say(t, a, s.role, s.text, days(s.day))
		}
		if c.waiting != "" {
			if _, err := a.Ingest(ctx, IngestRequest{Text: c.waiting, Mode: "async"}); err != nil {
				t.Fatal(err)
			}
		}
		start := time.Now()
		res, err := a.Search(ctx, SearchRequest{Question: c.question, MaxHops: c.hops})
		if err != nil {
			t.Fatal(err)
		}
		slowest = max(slowest, time.Since(start))
		biggest = max(biggest, utf8.RuneCountInString(res.Context))
		now, _, _ := strings.Cut(res.Context, outdatedHeading)
		ok := true
		for _, w := range c.want {
			ok = ok && strings.Contains(now, w)
		}
		for _, w := range c.not {
			ok = ok && !strings.Contains(now, w)
		}
		if c.unknown {
			ans, err := a.Ask(ctx, AskRequest{Question: c.question})
			if err != nil {
				t.Fatal(err)
			}
			ok = ans.Answer == noMemoryAnswer || real && saysUnknown.MatchString(ans.Answer)
		}
		if total[c.skill]++; ok {
			good[c.skill]++
		} else {
			t.Errorf("%s, %s: the memory gives\n%s", c.skill, c.name, res.Context)
		}
		if err := a.Close(); err != nil {
			t.Error(err)
		}
	}
	var lines []string
	for s, n := range total {
		lines = append(lines, fmt.Sprintf("%-9s %d of %d", s, good[s], n))
	}
	sort.Strings(lines)
	t.Logf("score per skill:\n%s\nslowest search %s, biggest context %d characters", strings.Join(lines, "\n"), slowest, biggest)
	if slowest > skillMaxLatency {
		t.Errorf("the slowest search took %s, the limit is %s", slowest, skillMaxLatency)
	}
	if biggest > skillMaxContext {
		t.Errorf("the biggest context has %d characters, the limit is %d", biggest, skillMaxContext)
	}
}

// addNoise writes facts about other people straight into the store, so a search has something to get wrong.
func addNoise(t *testing.T, a *Agent) {
	t.Helper()
	for i := range skillNoise {
		who, town := fmt.Sprintf("Person%d", i), fmt.Sprintf("Town%d", i%40)
		town = entityOnce(t, a, town)
		who = entityOnce(t, a, who)
		ep := putEpisode(t, a, "", fmt.Sprintf("Person%d lives in Town%d.", i, i%40), days(-i), "done", who, town)
		putEdge(t, a, Edge{Subject: who, Predicate: "lives in", Object: town, Importance: 0.5, Sources: []string{ep}, ValidFrom: days(-i)})
	}
}

func entityOnce(t *testing.T, a *Agent, name string) string {
	t.Helper()
	a.mu.RLock()
	id := a.g.byName[key(DefaultScope, Normalize(name))]
	a.mu.RUnlock()
	if id == "" {
		id = putEntity(t, a, "", name)
	}
	return id
}
