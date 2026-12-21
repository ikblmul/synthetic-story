package memory

import (
	"reflect"
	"testing"
)

// AC1
func TestNormalizeAndTokenize(t *testing.T) {
	if got := Normalize("  Acme, Inc. "); got != "acme inc" {
		t.Fatalf("Normalize = %q", got)
	}
	if got := Tokenize("The Café"); !reflect.DeepEqual(got, []string{"the", "café"}) {
		t.Fatalf("Tokenize = %q", got)
	}
	if got := TokenizeNoStop("The Café"); !reflect.DeepEqual(got, []string{"café"}) {
		t.Fatalf("TokenizeNoStop = %q", got)
	}
	if got := Tokenize("a b c"); len(got) != 0 {
		t.Fatalf("one-character tokens kept: %q", got)
	}
	if len(stopwords) < 40 {
		t.Fatalf("stopwords has %d entries, want at least 40", len(stopwords))
	}
}
