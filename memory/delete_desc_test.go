package memory

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const descOne = `{"entities":[{"name":"Alice","type":"person","description":"Alice leads the QUASAR7 rollout"},{"name":"Acme","type":"organization","description":"Acme makes boats"}],"facts":[{"subject":"Alice","predicate":"works_at","object":"Acme","importance":0.7,"valid_from":"2026-01-05T00:00:00Z","negates":false}]}`

const descTwo = `{"entities":[{"name":"Alice","type":"person","description":"Alice likes cycling"}],"facts":[]}`

// Spec 12: a deleted episode's text must not survive in other entities' descriptions on disk.
func TestDeleteEpisodeRemovesItsDescriptionText(t *testing.T) {
	dir := t.TempDir()
	llm := &FakeLLM{Replies: map[string][]string{"extract": {descOne, descTwo}}}
	a := newTestAgent(t, dir, llm, nil)
	ctx := context.Background()
	first, err := a.Ingest(ctx, IngestRequest{Text: "Alice leads the QUASAR7 rollout at Acme"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Ingest(ctx, IngestRequest{Text: "Alice likes cycling"}); err != nil {
		t.Fatal(err)
	}
	if e := entityByNorm(a, "alice"); !strings.Contains(e.Description, "QUASAR7") {
		t.Fatalf("setup: Alice description = %q, want the QUASAR7 text", e.Description)
	}
	if _, err := a.DeleteEpisode("", first.EpisodeID); err != nil {
		t.Fatal(err)
	}
	if e := entityByNorm(a, "alice"); e.Description != "Alice likes cycling" {
		t.Errorf("Alice description = %q, want only the remaining episode's text", e.Description)
	}
	for _, name := range []string{dbFileName, dbFileName + "-wal"} {
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil && !os.IsNotExist(err) {
			t.Fatal(err)
		}
		if strings.Contains(string(data), "QUASAR7") {
			t.Errorf("%s still holds the deleted episode's description text", name)
		}
	}
}
