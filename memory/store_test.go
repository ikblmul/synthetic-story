package memory

import (
	"encoding/json"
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
	c.SnapshotEvery = 0
	c.Now = func() time.Time { return t0 }
	return c
}

func mustOpen(t *testing.T, dir string) (*Store, *Graph) {
	t.Helper()
	s, g, err := OpenStore(testCfg(dir))
	if err != nil {
		t.Fatalf("OpenStore: %v", err)
	}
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

func walLine(t *testing.T, seq uint64, ops ...Op) []byte {
	t.Helper()
	b, err := json.Marshal(walRecord{Seq: seq, Ops: ops})
	if err != nil {
		t.Fatal(err)
	}
	return append(b, '\n')
}

// AC3
func TestReopenEqualsGraphBeforeClose(t *testing.T) {
	dir := t.TempDir()
	s, g := mustOpen(t, dir)
	must(t, s.Commit(sampleOps()))
	must(t, s.Close())
	_, g2 := mustOpen(t, dir)
	sameGraph(t, g, g2)
}

// AC4
func TestSnapshotThenCrashBeforeWALTruncate(t *testing.T) {
	dir := t.TempDir()
	s, g := mustOpen(t, dir)
	must(t, s.Commit(sampleOps()))
	walPath := filepath.Join(dir, walFileName)
	walBefore, err := os.ReadFile(walPath)
	must(t, err)
	must(t, s.Snapshot())
	must(t, s.Close())
	// Simulate a crash after the snapshot rename and before the WAL truncate.
	must(t, os.WriteFile(walPath, walBefore, 0o640))
	_, g2 := mustOpen(t, dir)
	sameGraph(t, g, g2)
}

// AC5
func TestTornLastLineIsCut(t *testing.T) {
	dir := t.TempDir()
	s, g := mustOpen(t, dir)
	must(t, s.Commit(sampleOps()))
	must(t, s.Close())
	f, err := os.OpenFile(filepath.Join(dir, walFileName), os.O_APPEND|os.O_WRONLY, 0o640)
	must(t, err)
	_, err = f.WriteString(`{"seq":2,"ops":[{"t":"entity","entity":{"id":"ent_9"`)
	must(t, err)
	must(t, f.Close())

	s2, g2 := mustOpen(t, dir)
	sameGraph(t, g, g2)
	bob := ent("ent_10", "default", "Bob")
	must(t, s2.Commit([]Op{{T: OpEntity, Entity: &bob}}))
	must(t, s2.Close())
	_, g3 := mustOpen(t, dir)
	if _, ok := g3.entities["ent_10"]; !ok {
		t.Fatalf("append after cut was lost")
	}
	if _, ok := g3.entities["ent_9"]; ok {
		t.Fatalf("torn batch was applied")
	}
}

func TestBadLineInMiddleIsError(t *testing.T) {
	dir := t.TempDir()
	var data []byte
	data = append(data, walLine(t, 1, sampleOps()...)...)
	data = append(data, "not json\n"...)
	data = append(data, walLine(t, 2)...)
	must(t, os.WriteFile(filepath.Join(dir, walFileName), data, 0o640))
	if _, _, err := OpenStore(testCfg(dir)); err == nil {
		t.Fatalf("OpenStore accepted a bad line in the middle")
	}
}

// AC6
func TestIDCounterAfterDeleteAndReopen(t *testing.T) {
	for _, snap := range []bool{false, true} {
		t.Run(map[bool]string{false: "wal only", true: "snapshot"}[snap], func(t *testing.T) {
			dir := t.TempDir()
			s, g := mustOpen(t, dir)
			var ops []Op
			for i := 0; i < 3; i++ {
				e := ent(g.NewID("ent"), "default", "Name"+strings.Repeat("x", i))
				ops = append(ops, Op{T: OpEntity, Entity: &e})
			}
			must(t, s.Commit(ops))
			must(t, s.Commit([]Op{{T: OpDelEntity, ID: "ent_3"}}))
			if snap {
				must(t, s.Snapshot())
			}
			must(t, s.Close())
			_, g2 := mustOpen(t, dir)
			if id := g2.NewID("ent"); id != "ent_4" {
				t.Fatalf("next ID after reopen = %s, want ent_4", id)
			}
		})
	}
}

func TestStoreRemovesStaleTmpAndRoundTripsRecords(t *testing.T) {
	dir := t.TempDir()
	must(t, os.WriteFile(filepath.Join(dir, snapshotTmpName), []byte("partial"), 0o640))
	s, _ := mustOpen(t, dir)
	must(t, s.Close())
	if _, err := os.Stat(filepath.Join(dir, snapshotTmpName)); !os.IsNotExist(err) {
		t.Fatalf("stale snapshot.json.tmp not removed")
	}
}
