package memory

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// scripted answers like a model that reads well: one lives_in fact for "<who> lives in <place>", and a conflict with
// every other place. Any text with "unreadable" makes it fail.
type scripted struct{ conflictDown, down bool }

func (s *scripted) Chat(_ context.Context, msgs []ChatMessage, o ChatOptions) (string, error) {
	user := msgs[len(msgs)-1].Content
	switch o.Purpose {
	case "conflict":
		if s.conflictDown {
			return "", errors.New("down")
		}
		var p conflictPayload
		if err := json.Unmarshal([]byte(user), &p); err != nil {
			return "", err
		}
		out := struct {
			Invalidate []string `json:"invalidate"`
		}{[]string{}}
		for _, old := range p.ExistingFacts {
			for _, n := range p.NewFacts {
				if old.Predicate == n.Predicate && old.Object != n.Object {
					out.Invalidate = append(out.Invalidate, old.ID)
				}
			}
		}
		raw, err := json.Marshal(out)
		return string(raw), err
	case "extract":
		if s.down {
			return "", errors.New("down")
		}
		text := user[strings.Index(user, textOpen)+len(textOpen) : strings.LastIndex(user, textClose)]
		var facts, ents []string
		for _, line := range strings.Split(text, ".") {
			no := strings.Contains(line, " no longer ")
			who, what, ok := strings.Cut(strings.Replace(strings.TrimSpace(line), " no longer", "", 1), " ")
			verb, place, ok2 := strings.Cut(what, " in ")
			if !ok || !ok2 {
				continue
			}
			ents = append(ents, `{"name":"`+who+`"}`, `{"name":"`+place+`"}`)
			neg := "false"
			if no {
				neg = "true"
			}
			facts = append(facts, `{"subject":"`+who+`","predicate":"`+verb+` in","object":"`+place+`","importance":0.5,"negates":`+neg+`}`)
		}
		return `{"entities":[` + strings.Join(ents, ",") + `],"facts":[` + strings.Join(facts, ",") + `]}`, nil
	}
	return "an answer", nil
}

func days(n int) time.Time { return testNow.AddDate(0, 0, n) }

func say(t *testing.T, a *Agent, role, text string, at time.Time) IngestResult {
	t.Helper()
	res, err := a.Ingest(context.Background(), IngestRequest{Role: role, Text: text, Timestamp: &at})
	if err != nil {
		t.Fatal(err)
	}
	return res
}

func look(t *testing.T, a *Agent, q string, history bool) SearchResult {
	t.Helper()
	res, err := a.Search(context.Background(), SearchRequest{Question: q, IncludeHistory: history})
	if err != nil {
		t.Fatal(err)
	}
	return res
}

// current gives the objects of the valid facts of a search, in order of time.
func current(t *testing.T, a *Agent, q string) string {
	t.Helper()
	var out []string
	for _, f := range look(t, a, q, false).Facts {
		if f.ValidTo == nil {
			out = append(out, f.Object)
		}
	}
	return strings.Join(out, ",")
}

func TestTheLastStatementWinsNotTheLastArrival(t *testing.T) {
	a := newTestAgent(t, t.TempDir(), &scripted{}, nil)
	say(t, a, "user", "Ana lives in Berlin", days(-10))
	say(t, a, "user", "Ana lives in Paris", days(-300)) // an old text that comes late
	if got := current(t, a, "where does Ana live"); got != "Berlin" {
		t.Fatalf("current = %q, want Berlin", got)
	}
	// The late fact is kept as history: it ended when the newer one began.
	for _, e := range allEdges(a) {
		if e.ValidTo != nil && (!e.ValidTo.Equal(days(-10)) || e.InvalidReason != "superseded" || e.InvalidatedBy == "") {
			t.Errorf("the late fact: %+v", e)
		}
	}
	say(t, a, "user", "Ana no longer lives in Berlin", days(-20)) // and a late denial
	if got := current(t, a, "where does Ana live"); got != "Berlin" {
		t.Errorf("after an old denial: %q, want Berlin", got)
	}
	say(t, a, "user", "Ana lives in Rome", days(-1))
	if got := current(t, a, "where does Ana live"); got != "Rome" {
		t.Errorf("after a newer text: %q, want Rome", got)
	}
}

func TestAFailedConflictCheckRunsAgain(t *testing.T) {
	dir := t.TempDir()
	llm := &scripted{conflictDown: true}
	a := newTestAgent(t, dir, llm, nil)
	say(t, a, "user", "Ana lives in Paris", days(-300))
	say(t, a, "user", "Ana lives in Berlin", days(-10))
	if err := a.Close(); err != nil { // the check is still due after a restart
		t.Fatal(err)
	}
	a = newTestAgent(t, dir, llm, nil)
	llm.conflictDown = false
	if _, err := a.Consolidate(context.Background()); err != nil {
		t.Fatal(err)
	}
	for end := time.Now().Add(5 * time.Second); current(t, a, "where does Ana live") != "Berlin"; time.Sleep(5 * time.Millisecond) {
		if time.Now().After(end) {
			t.Fatalf("current = %q, want Berlin", current(t, a, "where does Ana live"))
		}
	}
	rep, err := a.Consolidate(context.Background())
	if err != nil || rep.EpisodesRequeued != 0 {
		t.Errorf("the check runs once it worked: %+v %v", rep, err)
	}
}

func TestATextIsFoundBeforeTheModelReadIt(t *testing.T) {
	a := newTestAgent(t, t.TempDir(), &scripted{down: true}, nil)
	at := days(-1)
	if _, err := a.Ingest(context.Background(), IngestRequest{Text: "The deploy key rotates every Monday", Timestamp: &at}); err == nil {
		t.Fatal("the model is down, so the ingest must report it")
	}
	res := look(t, a, "when does the deploy key rotate", false)
	if !res.Found || !strings.Contains(res.Context, "every Monday") {
		t.Errorf("found=%v %q", res.Found, res.Context)
	}
	if res := look(t, a, "which deploy region is the cheapest one", false); res.Found {
		t.Errorf("one word in common is no match: %q", res.Context)
	}
}

func TestSecretsAreNotStored(t *testing.T) {
	dir := t.TempDir()
	a := newTestAgent(t, dir, &scripted{}, nil)
	// Put together here, so no scanner takes this file for a leak.
	secrets := []string{
		"sk-" + strings.Repeat("a1B2", 6), "ghp" + "_" + strings.Repeat("Zz09", 9), "AKIA" + strings.Repeat("Q7", 8),
		"xoxb-" + strings.Repeat("12345", 4), "hunter2024", "s3cretPass",
		"eyJhbGciOiJIUzI1NiJ9" + "." + "eyJzdWIiOiIxMjM0NTYifQ" + "." + "abcDEF123456abcDEF",
	}
	text := "Ana lives in Berlin. Keys " + strings.Join(secrets[:4], " and ") + ", password: " + secrets[4] +
		", db postgres://ana:" + secrets[5] + "@host/db, token " + secrets[6] +
		"\n-----BEGIN PRIVATE KEY-----\nMIIabc\n-----END PRIVATE KEY-----"
	secrets = append(secrets, "MIIabc")
	id := func() string {
		at := days(-1)
		res, err := a.Ingest(context.Background(), IngestRequest{Text: text, Timestamp: &at, Metadata: map[string]string{"note": secrets[0]}})
		if err != nil {
			t.Fatal(err)
		}
		return res.EpisodeID
	}()
	ep, err := a.GetEpisode("", id)
	if err != nil {
		t.Fatal(err)
	}
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
	onDisk := ""
	files, _ := filepath.Glob(filepath.Join(dir, "*"))
	for _, f := range files {
		raw, _ := os.ReadFile(f)
		onDisk += string(raw)
	}
	for _, s := range secrets {
		if strings.Contains(ep.Text, s) || strings.Contains(ep.Metadata["note"], s) || strings.Contains(onDisk, s) {
			t.Errorf("%q is stored", s)
		}
	}
	if !strings.Contains(ep.Text, "Ana lives in Berlin") || !strings.Contains(ep.Text, "postgres://ana:") {
		t.Errorf("more than the secrets is gone: %q", ep.Text)
	}
	for _, plain := range []string{
		"Ana goes skating and the token is refreshed daily", "The password is required", "task-based work on risk-management-strategies",
		"password: required", "See https://example.com/a:b@c",
	} {
		if got := hideSecrets(plain); got != plain {
			t.Errorf("%q became %q", plain, got)
		}
	}
}

func TestOutdatedMemoriesStandApart(t *testing.T) {
	a := newTestAgent(t, t.TempDir(), &scripted{}, nil)
	say(t, a, "user", "Ana lives in Paris. Ana works in Lyon", days(-300)) // half of it is still true
	say(t, a, "user", "Ana lives in Berlin", days(-10))
	res := look(t, a, "where does Ana live", false)
	now, old, ok := strings.Cut(res.Context, outdatedHeading)
	if !ok || !strings.Contains(now, "Ana lives in Berlin") || !strings.Contains(now, "Ana works in Lyon (") || strings.Contains(now, "Paris") || !strings.Contains(old, "Paris") {
		t.Errorf("without history:\n%s", res.Context)
	}
	res = look(t, a, "where does Ana live", true)
	now, old, _ = strings.Cut(res.Context, outdatedHeading)
	if strings.Contains(now, "Paris") || !strings.Contains(old, "until") {
		t.Errorf("with history:\n%s", res.Context)
	}
}

func TestAnAgentDoesNotEndWhatThePersonSaid(t *testing.T) {
	a := newTestAgent(t, t.TempDir(), &scripted{}, nil)
	say(t, a, "user", "Ana lives in Berlin", days(-10))
	say(t, a, "assistant", "Ana lives in Paris", days(-5))
	res := look(t, a, "where does Ana live", false)
	if !strings.Contains(res.Context, "Berlin (valid from 2026-02-19)") || !strings.Contains(res.Context, "Paris (valid from 2026-02-24, said by the assistant)") {
		t.Errorf("both must show, with who said it:\n%s", res.Context)
	}
	say(t, a, "assistant", "Ana no longer lives in Berlin", days(-4))
	if got := current(t, a, "where does Ana live"); !strings.Contains(got, "Berlin") {
		t.Errorf("an agent ended it: %q", got)
	}
	say(t, a, "assistant", "Ana lives in Oslo", days(-3)) // an agent may correct an agent
	if got := current(t, a, "where does Ana live"); strings.Contains(got, "Paris") || !strings.Contains(got, "Oslo") {
		t.Errorf("after the agent's correction: %q", got)
	}
	say(t, a, "user", "Ana lives in Rome", days(-2)) // and the person ends both
	if got := current(t, a, "where does Ana live"); got != "Rome" {
		t.Errorf("after the person's word: %q", got)
	}
}

func TestKeyFacts(t *testing.T) {
	a := newTestAgent(t, t.TempDir(), &scripted{}, nil)
	ana, bo, tea, tabs := putEntity(t, a, "", "Ana"), putEntity(t, a, "", "Bo"), putEntity(t, a, "", "tea"), putEntity(t, a, "", "tabs")
	said := putEpisode(t, a, "", "x", days(-1), "done")
	old := days(-1)
	putEdge(t, a, Edge{Subject: ana, Predicate: "drinks", Object: tea, Importance: 0.2, Sources: []string{said}})
	putEdge(t, a, Edge{Subject: ana, Predicate: "wants", Object: tabs, Importance: 0.9, Sources: []string{said}})
	putEdge(t, a, Edge{Subject: ana, Predicate: "left", Object: bo, Importance: 1, Sources: []string{said}, ValidTo: &old})
	got, err := a.KeyFacts("", 0)
	if err != nil || len(got) != 2 || got[0].Object != "tabs" || got[1].Object != "tea" {
		t.Fatalf("key facts: %+v %v", got, err)
	}
	if got, _ := a.KeyFacts("", 1); len(got) != 1 {
		t.Errorf("limit 1 gives %d", len(got))
	}
	if got, err := a.KeyFacts("other", 5); err != nil || len(got) != 0 {
		t.Errorf("another scope: %+v %v", got, err)
	}
	if _, err := a.KeyFacts("no spaces", 5); !errors.Is(err, ErrInvalid) {
		t.Errorf("bad scope: %v", err)
	}
}

func TestTheConflictCheckSeesWhenANewFactBegan(t *testing.T) {
	var got string
	llm := &FakeLLM{Handler: func(msgs []ChatMessage, o ChatOptions) (string, error) {
		if o.Purpose == "conflict" {
			got = msgs[1].Content
			return `{"invalidate":[]}`, nil
		}
		if strings.Contains(msgs[1].Content, "2020") {
			return `{"entities":[],"facts":[{"subject":"Ana","predicate":"lived in","object":"Paris","valid_from":"2020-05-01T00:00:00Z"}]}`, nil
		}
		return `{"entities":[],"facts":[{"subject":"Ana","predicate":"lives in","object":"Berlin"}]}`, nil
	}}
	a := newTestAgent(t, t.TempDir(), llm, nil)
	say(t, a, "user", "Ana lives in Berlin", days(-9))
	say(t, a, "user", "Ana lived in Paris in 2020", days(-1))
	var p conflictPayload
	if err := json.Unmarshal([]byte(got), &p); err != nil || len(p.NewFacts) != 1 || p.NewFacts[0].ValidFrom != "2020-05-01T00:00:00Z" {
		t.Errorf("new facts: %q %v", got, err)
	}
}
