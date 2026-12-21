package memory

import (
	"strings"
	"testing"
)

func TestRedactSecrets(t *testing.T) {
	const key = "my-configured-key-123"
	cases := []struct {
		name, in, want string
	}{
		{"openai style", "bad key sk-abcdef1234567890XYZ here", "bad key [REDACTED] here"},
		{"github token", "token ghp_abcd1234efgh", "token [REDACTED]"},
		{"bearer", "auth: Bearer abc.def.ghi done", "auth: [REDACTED] done"},
		{"configured key", "key my-configured-key-123 echoed", "key [REDACTED] echoed"},
		{"plain text", "model not found", "model not found"},
	}
	for _, c := range cases {
		if got := redactSecrets(c.in, key); got != c.want {
			t.Errorf("%s: redactSecrets(%q) = %q, want %q", c.name, c.in, got, c.want)
		}
	}
}

func TestLogBodyLimits(t *testing.T) {
	long := strings.Repeat("a", 500)
	if got := logBody([]byte(long), ""); len(got) != 200 {
		t.Errorf("len = %d, want 200", len(got))
	}
	got := logBody([]byte("sk-abcdef1234567890XYZ and more"), "")
	if strings.Contains(got, "sk-abc") {
		t.Errorf("secret leaked: %q", got)
	}
}
