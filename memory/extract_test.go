package memory

import (
	"fmt"
	"strings"
	"testing"
	"time"
)

var extractT0 = time.Date(2026, 2, 1, 9, 0, 0, 0, time.UTC)

func TestParseExtractionFencedWithProse(t *testing.T) {
	reply := "Here is the result:\n```json\n{\"entities\":[{\"name\":\"Alice\",\"type\":\"person\"}],\"facts\":[]}\n```\nHope that helps."
	ex, err := parseExtraction(reply, extractT0)
	if err != nil {
		t.Fatal(err)
	}
	if len(ex.Entities) != 1 || ex.Entities[0].Name != "Alice" {
		t.Errorf("entities = %+v", ex.Entities)
	}
}

func TestParseExtractionNotJSON(t *testing.T) {
	if _, err := parseExtraction("I cannot help with that.", extractT0); err == nil {
		t.Fatal("expected error for non-JSON reply")
	}
}

func TestParseExtractionCleans(t *testing.T) {
	reply := `{"entities":[{"name":"  Alice  ","type":"person"},{"name":"  ","type":"x"}],
	"facts":[
	 {"subject":"Alice","predicate":"","object":"Acme","importance":0.5},
	 {"subject":"Alice","predicate":"knows","object":"alice.","importance":0.5},
	 {"subject":"Alice","predicate":"works at","object":"Acme","importance":7,"valid_from":"not a date"},
	 {"subject":"Bob","predicate":"likes","object":"Tea","importance":"high"}
	]}`
	ex, err := parseExtraction(reply, extractT0)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, e := range ex.Entities {
		names = append(names, e.Name+":"+e.Type)
	}
	want := "Alice:person,Acme:unknown,Bob:unknown,Tea:unknown"
	if got := strings.Join(names, ","); got != want {
		t.Errorf("entities = %s, want %s", got, want)
	}
	if len(ex.Facts) != 2 {
		t.Fatalf("facts = %+v, want 2", ex.Facts)
	}
	f0 := ex.Facts[0]
	if f0.Predicate != "works_at" || f0.Importance != 1 || !f0.ValidFrom.Equal(extractT0) {
		t.Errorf("fact 0 = %+v", f0)
	}
	f1 := ex.Facts[1]
	if f1.Subject != "Bob" || f1.Importance != 0.5 {
		t.Errorf("fact 1 = %+v", f1)
	}
}

func TestParseExtractionCaps(t *testing.T) {
	var facts []string
	for i := 0; i < 60; i++ {
		facts = append(facts, fmt.Sprintf(`{"subject":"S%d","predicate":"p","object":"O%d"}`, i, i))
	}
	reply := `{"facts":[` + strings.Join(facts, ",") + `]}`
	ex, err := parseExtraction(reply, extractT0)
	if err != nil {
		t.Fatal(err)
	}
	if len(ex.Facts) != 50 {
		t.Errorf("facts = %d, want 50", len(ex.Facts))
	}
	if len(ex.Entities) > 100 {
		t.Errorf("entities = %d, want at most 100", len(ex.Entities))
	}
}

func TestParseConflict(t *testing.T) {
	ids, err := parseConflict(`{"invalidate":["edg_1"," "]}`)
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) != 1 || ids[0] != "edg_1" {
		t.Errorf("ids = %v", ids)
	}
	if _, err := parseConflict("nothing"); err == nil {
		t.Error("expected error")
	}
}
