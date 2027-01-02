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

// storedSecrets match credentials in the texts that people save. They are stricter than secretPatterns: a text about
// "skating" must stay as it is.
var storedSecrets = []*regexp.Regexp{
	regexp.MustCompile(`(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)`),
	regexp.MustCompile(`\b(?:sk|pk|rk)[-_][A-Za-z0-9_-]{16,}`),
	regexp.MustCompile(`\bgh[pousr]_[A-Za-z0-9]{20,}`),
	regexp.MustCompile(`\bgithub_pat_[A-Za-z0-9_]{20,}`),
	regexp.MustCompile(`\bxox[abprs]-[A-Za-z0-9-]{10,}`),
	regexp.MustCompile(`\b(?:AKIA|ASIA)[0-9A-Z]{16}\b`),
	regexp.MustCompile(`\bAIza[0-9A-Za-z_-]{30,}`),
	regexp.MustCompile(`\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}`),
}

// urlPassword matches the password in "scheme://name:password@host".
var urlPassword = regexp.MustCompile(`(\b[A-Za-z][A-Za-z0-9+.-]*://[^\s/:@]*:)[^\s/@]+@`)

// namedSecret matches "password: x", "api_key=x" and "the token is x".
var namedSecret = regexp.MustCompile(`(?i)((?:password|passwd|secret|token|api[ _-]?key)["']?\s*(?:[:=]|\bis\b)\s*["']?)([^\s"',;]{6,})`)

// hideSecrets replaces the credentials in a text with [REDACTED]. It knows common forms only.
func hideSecrets(text string) string {
	for _, re := range storedSecrets {
		text = re.ReplaceAllString(text, "[REDACTED]")
	}
	text = urlPassword.ReplaceAllString(text, "${1}[REDACTED]@")
	return namedSecret.ReplaceAllStringFunc(text, func(m string) string {
		g := namedSecret.FindStringSubmatch(m)
		if !strings.ContainsAny(g[2], "0123456789") { // "the password is required"
			return m
		}
		return g[1] + "[REDACTED]"
	})
}
