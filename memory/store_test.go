package memory

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"testing"
	"time"
)

func testCfg(dir string) Config {
	c := DefaultConfig()
	c.DataDir = dir
	c.Fsync = false
	c.Now = func() time.Time { return t0 }
	return c
}

func mustOpen(t *testing.T, dir string) (*Store, *Graph) {
	t.Helper()
	s, g, err := OpenStore(testCfg(dir))
	if err != nil {
		t.Fatalf("OpenStore: %v", err)
	}
	t.Cleanup(func() { _ = s.Close() }) // no-op if the test already closed it
	return s, g
}

func sampleOps() []Op {
	alice := ent("ent_1", "default", "Alice")
	acme := ent("ent_2", "default", "Acme")
	ep := Episode{ID: "epi_3", Scope: "default", Text: "Alice works at Acme", Role: "user", Status: "done",
		Entities: []string{"ent_1", "ent_2"}, Time: t0, CreatedAt: t0, Metadata: map[string]string{"k": "v"}}
	ed := Edge{ID: "edg_4", Scope: "default", Subject: "ent_1", Predicate: "works_at", Object: "ent_2",
		Importance: 0.5, ValidFrom: t0, Sources: []string{"epi_3"}, CreatedAt: t0, LastAccessed: t0}
	return []Op{
		{T: OpEntity, Entity: &alice}, {T: OpEntity, Entity: &acme},
		{T: OpEpisode, Episode: &ep}, {T: OpEdge, Edge: &ed},
	}
}

func sortedEntities(g *Graph) []Entity {
	var out []Entity
	for _, e := range g.entities {
		out = append(out, *e)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

func sortedEpisodes(g *Graph) []Episode {
	var out []Episode
	for _, e := range g.episodes {
		out = append(out, *e)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

func sortedEdges(g *Graph) []Edge {
	var out []Edge
	for _, e := range g.edges {
		out = append(out, *e)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

func sameGraph(t *testing.T, want, got *Graph) {
	t.Helper()
	if !reflect.DeepEqual(sortedEntities(want), sortedEntities(got)) {
		t.Fatalf("entities differ:\nwant %+v\ngot  %+v", sortedEntities(want), sortedEntities(got))
	}
	if !reflect.DeepEqual(sortedEpisodes(want), sortedEpisodes(got)) {
		t.Fatalf("episodes differ:\nwant %+v\ngot  %+v", sortedEpisodes(want), sortedEpisodes(got))
	}
	if !reflect.DeepEqual(sortedEdges(want), sortedEdges(got)) {
		t.Fatalf("edges differ:\nwant %+v\ngot  %+v", sortedEdges(want), sortedEdges(got))
	}
}

func rowCount(t *testing.T, s *Store, table string) int {
	t.Helper()
	var n int
	if err := s.db.QueryRow("SELECT count(*) FROM " + table).Scan(&n); err != nil {
		t.Fatal(err)
	}
	return n
}

// AC-S1
func TestReopenEqualsGraphBeforeClose(t *testing.T) {
	dir := t.TempDir()
	s, g := mustOpen(t, dir)
	must(t, s.Commit(sampleOps()))
	must(t, s.Close())
	_, g2 := mustOpen(t, dir)
	sameGraph(t, g, g2)
}

// AC-S2
func TestDBHoldsRowsAndVersion(t *testing.T) {
	s, _ := mustOpen(t, t.TempDir())
	must(t, s.Commit(sampleOps()))
	if n := rowCount(t, s, "entities"); n != 2 {
		t.Errorf("entities = %d, want 2", n)
	}
	if n := rowCount(t, s, "episodes"); n != 1 {
		t.Errorf("episodes = %d, want 1", n)
	}
	if n := rowCount(t, s, "edges"); n != 1 {
		t.Errorf("edges = %d, want 1", n)
	}
	var ver int
	must(t, s.db.QueryRow("PRAGMA user_version").Scan(&ver))
	if ver != 1 {
		t.Errorf("user_version = %d, want 1", ver)
	}
	var mode string
	must(t, s.db.QueryRow("PRAGMA journal_mode").Scan(&mode))
	if mode != "wal" {
		t.Errorf("journal_mode = %q, want wal", mode)
	}
}

// AC-S3
func TestIDCounterAfterDeleteAndReopen(t *testing.T) {
	dir := t.TempDir()
	s, g := mustOpen(t, dir)
	var ops []Op
	for i := 0; i < 3; i++ {
		e := ent(g.NewID("ent"), "default", "Name"+strings.Repeat("x", i))
		ops = append(ops, Op{T: OpEntity, Entity: &e})
	}
	must(t, s.Commit(ops))
	must(t, s.Commit([]Op{{T: OpDelEntity, ID: "ent_3"}}))
	must(t, s.Close())
	_, g2 := mustOpen(t, dir)
	if id := g2.NewID("ent"); id != "ent_4" {
		t.Fatalf("next ID after reopen = %s, want ent_4", id)
	}
}

// AC-S5
func TestFailedBatchRollsBackAndDegrades(t *testing.T) {
	s, _ := mustOpen(t, t.TempDir())
	_, err := s.db.Exec(`CREATE TRIGGER fail_bad BEFORE INSERT ON episodes WHEN NEW.id = 'epi_bad' BEGIN SELECT RAISE(ABORT, 'boom'); END`)
	must(t, err)
	ops := sampleOps()
	bad := Episode{ID: "epi_bad", Scope: "default", Text: "x", Role: "user", Status: "done", Time: t0, CreatedAt: t0}
	ops = append(ops, Op{T: OpEpisode, Episode: &bad})
	if err := s.Commit(ops); !errors.Is(err, ErrDegraded) {
		t.Fatalf("Commit: %v, want ErrDegraded", err)
	}
	if !s.Degraded() {
		t.Fatal("store not degraded after failed transaction")
	}
	for _, tbl := range []string{"entities", "episodes", "edges"} {
		if n := rowCount(t, s, tbl); n != 0 {
			t.Errorf("%s = %d rows after rollback, want 0", tbl, n)
		}
	}
}

// AC-S18
func TestSynchronousFollowsFsync(t *testing.T) {
	for fsync, want := range map[bool]int{true: 2, false: 1} {
		c := testCfg(t.TempDir())
		c.Fsync = fsync
		s, _, err := OpenStore(c)
		must(t, err)
		var v int
		must(t, s.db.QueryRow("PRAGMA synchronous").Scan(&v))
		if v != want {
			t.Errorf("Fsync=%v: synchronous = %d, want %d", fsync, v, want)
		}
		must(t, s.Close())
	}
}

// AC-S21
func TestSecondCloseOKAndWriteAfterCloseFails(t *testing.T) {
	s, _ := mustOpen(t, t.TempDir())
	must(t, s.Close())
	if err := s.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	e := ent("ent_1", "default", "X")
	if err := s.Commit([]Op{{T: OpEntity, Entity: &e}}); err == nil {
		t.Fatal("write after Close must fail")
	}
}

func TestCheckpointEmptiesWAL(t *testing.T) {
	dir := t.TempDir()
	s, _ := mustOpen(t, dir)
	must(t, s.Commit(sampleOps()))
	must(t, s.Checkpoint())
	if fi, err := os.Stat(filepath.Join(dir, dbFileName+"-wal")); err == nil && fi.Size() != 0 {
		t.Fatalf("-wal size = %d after checkpoint, want 0", fi.Size())
	}
}

// AC-S17
func TestConsolidateArchivesAndSurvivesReopen(t *testing.T) {
	dir := t.TempDir()
	a := openWith(t, dir, &FakeLLM{}, func(c *Config) { c.MaxEpisodes = 2 })
	ann := putEntity(t, a, "", "Ann")
	for i := 0; i < 4; i++ {
		putEpisode(t, a, "", fmt.Sprintf("note %d", i), testNow.Add(time.Duration(i)*time.Minute), "done", ann)
	}
	rep, err := a.Consolidate(context.Background())
	must(t, err)
	if rep.EpisodesArchived != 2 {
		t.Fatalf("archived = %d, want 2", rep.EpisodesArchived)
	}
	if fi, err := os.Stat(filepath.Join(dir, dbFileName+"-wal")); err == nil && fi.Size() != 0 {
		t.Fatalf("-wal size = %d after consolidation, want 0", fi.Size())
	}
	must(t, a.Close())
	s, g, err := OpenStore(testCfg(dir))
	must(t, err)
	defer s.Close()
	n := 0
	for _, ep := range g.episodes {
		if ep.Archived {
			n++
		}
	}
	if n != 2 {
		t.Fatalf("archived after reopen = %d, want 2", n)
	}
}
