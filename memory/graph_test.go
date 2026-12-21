package memory

import (
	"testing"
	"time"
)

var t0 = time.Date(2026, 12, 22, 10, 0, 0, 0, time.UTC)

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func ent(id, scope, name string, aliases ...string) Entity {
	return Entity{ID: id, Scope: scope, Name: name, NormName: Normalize(name), Type: "org", Aliases: aliases, CreatedAt: t0, UpdatedAt: t0}
}

func hasKey(ix index, k, v string) bool {
	_, ok := ix[k][v]
	return ok
}

// AC2
func TestApplyIndexesAndDeleteCleanup(t *testing.T) {
	g := NewGraph()
	acme := ent("ent_1", "default", "Acme, Inc.", "ACME Corp")
	alice := ent("ent_2", "default", "Alice")
	must(t, g.apply(Op{T: OpEntity, Entity: &acme}))
	must(t, g.apply(Op{T: OpEntity, Entity: &alice}))
	ep := Episode{ID: "epi_3", Scope: "default", Text: "Alice works at Acme Inc", Status: "done",
		Entities: []string{"ent_1", "ent_2"}, Time: t0, CreatedAt: t0}
	must(t, g.apply(Op{T: OpEpisode, Episode: &ep}))
	ed := Edge{ID: "edg_4", Scope: "default", Subject: "ent_2", Predicate: "works_at", Object: "ent_1",
		Importance: 0.5, ValidFrom: t0, Sources: []string{"epi_3"}, CreatedAt: t0, LastAccessed: t0}
	must(t, g.apply(Op{T: OpEdge, Edge: &ed}))

	if g.byName[key("default", "acme inc")] != "ent_1" || g.byName[key("default", "acme corp")] != "ent_1" {
		t.Fatalf("byName misses name or alias: %v", g.byName)
	}
	if g.byName[key("default", "alice")] != "ent_2" {
		t.Fatalf("byName misses Alice")
	}
	if !hasKey(g.entTokens, key("default", "acme"), "ent_1") || !hasKey(g.entTokens, key("default", "corp"), "ent_1") {
		t.Fatalf("entTokens misses Acme tokens: %v", g.entTokens)
	}
	if !hasKey(g.epiTokens, key("default", "works"), "epi_3") {
		t.Fatalf("epiTokens misses 'works'")
	}
	if _, ok := g.epiTokens[key("default", "at")]; ok {
		t.Fatalf("stopword 'at' indexed")
	}
	if !hasKey(g.out, "ent_2", "edg_4") || !hasKey(g.in, "ent_1", "edg_4") {
		t.Fatalf("adjacency missing")
	}
	if g.spo[key("default", "ent_2", "works_at", "ent_1")] != "edg_4" {
		t.Fatalf("spo missing")
	}
	if !hasKey(g.epiEdges, "epi_3", "edg_4") || !hasKey(g.entEpisodes, "ent_1", "epi_3") {
		t.Fatalf("epiEdges or entEpisodes missing")
	}

	must(t, g.apply(Op{T: OpDelEdge, ID: "edg_4"}))
	if len(g.out) != 0 || len(g.in) != 0 || len(g.spo) != 0 || len(g.epiEdges) != 0 {
		t.Fatalf("del_edge left index entries: out=%v in=%v spo=%v epiEdges=%v", g.out, g.in, g.spo, g.epiEdges)
	}
	must(t, g.apply(Op{T: OpDelEpisode, ID: "epi_3"}))
	if len(g.epiTokens) != 0 || len(g.entEpisodes) != 0 {
		t.Fatalf("del_episode left index entries")
	}
	must(t, g.apply(Op{T: OpDelEntity, ID: "ent_1"}))
	if _, ok := g.byName[key("default", "acme inc")]; ok {
		t.Fatalf("del_entity left byName")
	}
	if _, ok := g.byName[key("default", "acme corp")]; ok {
		t.Fatalf("del_entity left alias in byName")
	}
	if hasKey(g.entTokens, key("default", "acme"), "ent_1") {
		t.Fatalf("del_entity left entTokens")
	}
	must(t, g.apply(Op{T: OpDelScope, Scope: "default"}))
	if len(g.entities)+len(g.episodes)+len(g.edges)+len(g.byName)+len(g.entTokens)+len(g.epiTokens)+len(g.entEpisodes)+len(g.epiEdges)+len(g.spo) != 0 {
		t.Fatalf("del_scope left data")
	}
}

func TestApplyKeepsOtherScopesAndCopiesPayload(t *testing.T) {
	g := NewGraph()
	a := ent("ent_1", "a", "Alice")
	b := ent("ent_2", "b", "Alice")
	must(t, g.apply(Op{T: OpEntity, Entity: &a}))
	must(t, g.apply(Op{T: OpEntity, Entity: &b}))
	a.Name = "changed" // caller edits its own value
	if g.entities["ent_1"].Name != "Alice" {
		t.Fatalf("apply did not copy the payload")
	}
	must(t, g.apply(Op{T: OpDelScope, Scope: "a"}))
	if _, ok := g.entities["ent_2"]; !ok || g.byName[key("b", "alice")] != "ent_2" {
		t.Fatalf("del_scope a removed scope b")
	}
}

func TestTouchAndNextIDBump(t *testing.T) {
	g := NewGraph()
	ed := Edge{ID: "edg_7", Scope: "default", Subject: "ent_1", Predicate: "p", Object: "ent_2", ValidFrom: t0, Sources: []string{}, CreatedAt: t0, LastAccessed: t0}
	must(t, g.apply(Op{T: OpEdge, Edge: &ed}))
	if g.nextID != 7 {
		t.Fatalf("nextID = %d, want 7", g.nextID)
	}
	at := t0.Add(time.Hour)
	must(t, g.apply(Op{T: OpTouch, IDs: []string{"edg_7"}, At: &at}))
	if g.edges["edg_7"].AccessCount != 1 || !g.edges["edg_7"].LastAccessed.Equal(at) {
		t.Fatalf("touch did not apply")
	}
	if id := g.NewID("ent"); id != "ent_8" {
		t.Fatalf("NewID = %s, want ent_8", id)
	}
}
