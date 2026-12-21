package memory

import (
	"regexp"
	"strings"
)

// secretPatterns match API keys and bearer tokens in upstream reply bodies.
var secretPatterns = []*regexp.Regexp{
	regexp.MustCompile(`(sk|pk|rk|ghp|gho|xox[abp])[-_A-Za-z0-9*]{4,}`),
	regexp.MustCompile(`Bearer \S+`),
}

// redactSecrets replaces secrets in text with [REDACTED]. key is the configured API key, or empty.
func redactSecrets(text, key string) string {
	if key != "" {
		text = strings.ReplaceAll(text, key, "[REDACTED]")
	}
	for _, re := range secretPatterns {
		text = re.ReplaceAllString(text, "[REDACTED]")
	}
	return text
}

// logBody returns the start of an upstream reply that is safe to log: redacted, at most 200 bytes.
// It redacts the whole reply before it cuts, so a secret is not cut in half.
func logBody(data []byte, key string) string {
	text := redactSecrets(string(data), key)
	if len(text) > 200 {
		text = text[:200]
	}
	return text
}
