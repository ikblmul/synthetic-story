package memory

import (
	"errors"
	"strings"
	"testing"
	"time"
)

func lookupMap(m map[string]string) func(string) (string, bool) {
	return func(k string) (string, bool) {
		v, ok := m[k]
		return v, ok
	}
}

// AC50
func TestLLMModelUnsetFailsValidate(t *testing.T) {
	c, err := configFrom(lookupMap(map[string]string{}))
	if err != nil {
		t.Fatalf("configFrom: %v", err)
	}
	if c.LLMModel != "" {
		t.Fatalf("LLMModel = %q", c.LLMModel)
	}
	err = c.Validate()
	if !errors.Is(err, ErrInvalid) || !strings.Contains(err.Error(), "LLM_MODEL") {
		t.Fatalf("Validate = %v", err)
	}
}

func TestEnvValuesAndEmbedFallback(t *testing.T) {
	c, err := configFrom(lookupMap(map[string]string{
		"LLM_MODEL":            "gpt-x",
		"LLM_BASE_URL":         "http://llm.local/v1",
		"LLM_API_KEY":          "k",
		"LLM_TIMEOUT":          "5s",
		"ASYNC_WORKERS":        "4",
		"FSYNC":                "false",
		"HALF_LIFE_HOURS":      "24.5",
		"CONSOLIDATE_INTERVAL": "0",
	}))
	if err != nil {
		t.Fatalf("configFrom: %v", err)
	}
	if err := c.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
	if c.EmbedBaseURL != "http://llm.local/v1" || c.EmbedAPIKey != "k" {
		t.Fatalf("embed values do not follow LLM values: %q %q", c.EmbedBaseURL, c.EmbedAPIKey)
	}
	if c.LLMTimeout != 5*time.Second || c.AsyncWorkers != 4 || c.Fsync || c.HalfLifeHours != 24.5 || c.ConsolidateEvery != 0 {
		t.Fatalf("values not read: %+v", c)
	}
	if c.MaxTextChars != 8000 || c.MaxBodyBytes != 1<<20 {
		t.Fatalf("defaults changed")
	}
}

func TestMalformedNumberNamesVariable(t *testing.T) {
	for _, bad := range []string{"two", "", "1.5"} {
		_, err := configFrom(lookupMap(map[string]string{"ASYNC_WORKERS": bad}))
		if err == nil || !strings.Contains(err.Error(), "ASYNC_WORKERS") {
			t.Fatalf("value %q: error %v does not name ASYNC_WORKERS", bad, err)
		}
	}
}

// AC-S19: SNAPSHOT_EVERY is ignored with a warning, not an error.
func TestSnapshotEveryIsIgnored(t *testing.T) {
	if _, err := configFrom(lookupMap(map[string]string{"SNAPSHOT_EVERY": "5"})); err != nil {
		t.Fatalf("SNAPSHOT_EVERY must not be an error: %v", err)
	}
}
