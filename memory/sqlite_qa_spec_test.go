package memory

import (
	"bytes"
	"database/sql"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

// QA tests written from specs/sqlite-store.md, not from the code.

// R11 / AC-S8: a foreign DB with tables and user_version 0 (rollback journal) is refused and left byte-equal.
func TestQAForeignDBIsRefusedUnchanged(t *testing.T) {
	cases := map[string]string{
		"version 0 with tables, rollback journal": "CREATE TABLE other (a INTEGER)",
		"version 2, rollback journal":             "PRAGMA user_version = 2",
	}
	for name, setup := range cases {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			path := filepath.Join(dir, dbFileName)
			db, err := sql.Open("sqlite", path)
			must(t, err)
			_, err = db.Exec(setup)
			must(t, err)
			if name == "version 2, rollback journal" {
				_, err = db.Exec("CREATE TABLE other (a INTEGER)")
				must(t, err)
			}
			must(t, db.Close())
			before, err := os.ReadFile(path)
			must(t, err)
			if _, _, err := OpenStore(testCfg(dir)); err == nil {
				t.Fatal("Open of foreign DB: want error")
			}
			after, err := os.ReadFile(path)
			must(t, err)
			if !bytes.Equal(before, after) {
				t.Fatalf("foreign DB changed by refused Open (%d -> %d bytes, header byte 18/19 = %d/%d)",
					len(before), len(after), after[18], after[19])
			}
		})
	}
}

// AC-S19: SNAPSHOT_EVERY is a warning, not an error.
func TestQASnapshotEveryWarnsOnly(t *testing.T) {
	t.Setenv("SNAPSHOT_EVERY", "5")
	var buf bytes.Buffer
	old := log.Writer()
	log.SetOutput(&buf)
	defer log.SetOutput(old)
	if _, err := ConfigFromEnv(); err != nil {
		t.Fatalf("ConfigFromEnv with SNAPSHOT_EVERY: %v", err)
	}
	if !strings.Contains(buf.String(), "SNAPSHOT_EVERY") {
		t.Fatalf("no warning naming SNAPSHOT_EVERY: %q", buf.String())
	}
}

// AC-S2: rows in goagent.db equal the graph (ID, name, norm name, type, predicate, endpoints, valid_to).
func TestQARowsEqualGraph(t *testing.T) {
	s, g := mustOpen(t, t.TempDir())
	must(t, s.Commit(sampleOps()))

	var want, got []string
	for _, e := range sortedEntities(g) {
		want = append(want, fmt.Sprintf("%s|%s|%s|%s", e.ID, e.Name, e.NormName, e.Type))
	}
	for _, e := range sortedEdges(g) {
		want = append(want, fmt.Sprintf("%s|%s|%s|%s|%v", e.ID, e.Subject, e.Predicate, e.Object, e.ValidTo == nil))
	}
	rows, err := s.db.Query(`SELECT id, name, norm_name, type FROM entities ORDER BY id`)
	must(t, err)
	for rows.Next() {
		var a, b, c, d string
		must(t, rows.Scan(&a, &b, &c, &d))
		got = append(got, fmt.Sprintf("%s|%s|%s|%s", a, b, c, d))
	}
	must(t, rows.Err())
	rows.Close()
	rows, err = s.db.Query(`SELECT id, subject, predicate, object, valid_to IS NULL FROM edges ORDER BY id`)
	must(t, err)
	for rows.Next() {
		var a, b, c, d string
		var nullValid bool
		must(t, rows.Scan(&a, &b, &c, &d, &nullValid))
		got = append(got, fmt.Sprintf("%s|%s|%s|%s|%v", a, b, c, d, nullValid))
	}
	must(t, rows.Err())
	rows.Close()
	if !reflect.DeepEqual(want, got) {
		t.Fatalf("rows differ from graph:\nwant %v\ngot  %v", want, got)
	}
}

// AC-S1: Vec, times, nil and non-nil ValidTo, touch and delete survive a reopen.
func TestQARoundTripVecTouchDeleteValidTo(t *testing.T) {
	dir := t.TempDir()
	s, g := mustOpen(t, dir)
	alice := ent("ent_1", "default", "Alice")
	alice.Vec = []float32{0.25, -1.5, 3}
	acme := ent("ent_2", "default", "Acme")
	gone := ent("ent_3", "default", "Gone")
	vt := t0.Add(time.Hour)
	ep := Episode{ID: "epi_4", Scope: "default", Text: "Alice works at Acme", Role: "user", Status: "done",
		Entities: []string{"ent_1", "ent_2"}, Time: t0, CreatedAt: t0, Metadata: map[string]string{"k": "v"}}
	live := Edge{ID: "edg_5", Scope: "default", Subject: "ent_1", Predicate: "works_at", Object: "ent_2",
		Importance: 0.7, ValidFrom: t0, Sources: []string{"epi_4"}, CreatedAt: t0, LastAccessed: t0}
	old := Edge{ID: "edg_6", Scope: "default", Subject: "ent_1", Predicate: "lives_in", Object: "ent_3",
		Importance: 0.4, ValidFrom: t0, ValidTo: &vt, InvalidReason: "stale", InvalidatedBy: "edg_5",
		Sources: []string{}, CreatedAt: t0, LastAccessed: t0, AccessCount: 2}
	must(t, s.Commit([]Op{
		{T: OpEntity, Entity: &alice}, {T: OpEntity, Entity: &acme}, {T: OpEntity, Entity: &gone},
		{T: OpEpisode, Episode: &ep}, {T: OpEdge, Edge: &live}, {T: OpEdge, Edge: &old},
	}))
	must(t, s.Commit([]Op{{T: OpTouch, IDs: []string{"edg_5"}, At: &t0}}))
	must(t, s.Commit([]Op{{T: OpDelEntity, ID: "ent_3"}}))
	must(t, s.Close())
	_, g2 := mustOpen(t, dir)
	sameGraph(t, g, g2)
	if e := g2.entities["ent_1"]; e == nil || !reflect.DeepEqual(e.Vec, []float32{0.25, -1.5, 3}) {
		t.Fatalf("Vec after reopen = %+v", e)
	}
	if e := g2.edges["edg_5"]; e == nil || e.ValidTo != nil || e.AccessCount != g.edges["edg_5"].AccessCount {
		t.Fatalf("live edge after reopen = %+v", e)
	}
	if e := g2.edges["edg_6"]; e == nil || e.ValidTo == nil || !e.ValidTo.Equal(vt) {
		t.Fatalf("invalid edge ValidTo after reopen = %+v", e)
	}
}
