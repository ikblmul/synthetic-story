package memory

import (
	"fmt"
	"log"
	"os"
	"strconv"
	"strings"
	"time"
)

// Config holds every setting. See the spec, section 4, for the env vars.
type Config struct {
	DataDir          string
	LLMBaseURL       string
	LLMAPIKey        string
	LLMModel         string
	LLMTimeout       time.Duration
	LLMJSONMode      bool
	RequireQuotes    bool // also drop a fact that comes with no quote
	EmbedModel       string
	EmbedBaseURL     string
	EmbedAPIKey      string
	MaxBodyBytes     int64
	MaxTextChars     int
	AsyncWorkers     int
	AsyncQueue       int
	Fsync            bool
	ConsolidateEvery time.Duration
	MaxEpisodes      int
	StaleDays        int
	HistoryTTLDays   int
	HalfLifeHours    float64
	Now              func() time.Time
}

// DefaultConfig returns the defaults from the spec, section 4.
func DefaultConfig() Config {
	return Config{
		DataDir:          "./data",
		LLMBaseURL:       "https://api.openai.com/v1",
		LLMTimeout:       60 * time.Second,
		EmbedBaseURL:     "https://api.openai.com/v1",
		MaxBodyBytes:     1 << 20,
		MaxTextChars:     8000,
		AsyncWorkers:     2,
		AsyncQueue:       256,
		Fsync:            true,
		ConsolidateEvery: 10 * time.Minute,
		MaxEpisodes:      10000,
		StaleDays:        0,
		HistoryTTLDays:   0,
		HalfLifeHours:    720,
		Now:              time.Now,
	}
}

// ConfigFromEnv reads the environment over DefaultConfig.
// It does not check required values; call Validate for that.
func ConfigFromEnv() (Config, error) {
	return configFrom(os.LookupEnv)
}

func configFrom(lookup func(string) (string, bool)) (Config, error) {
	c := DefaultConfig()
	r := &envReader{lookup: lookup}
	r.str("GOAGENT_DATA_DIR", &c.DataDir)
	r.str("LLM_BASE_URL", &c.LLMBaseURL)
	r.str("LLM_API_KEY", &c.LLMAPIKey)
	r.str("LLM_MODEL", &c.LLMModel)
	r.duration("LLM_TIMEOUT", &c.LLMTimeout)
	r.boolean("LLM_JSON_MODE", &c.LLMJSONMode)
	r.boolean("REQUIRE_QUOTES", &c.RequireQuotes)
	r.str("EMBED_MODEL", &c.EmbedModel)
	// Embedding URL and key follow the LLM values unless set.
	c.EmbedBaseURL = c.LLMBaseURL
	r.str("EMBED_BASE_URL", &c.EmbedBaseURL)
	c.EmbedAPIKey = c.LLMAPIKey
	r.str("EMBED_API_KEY", &c.EmbedAPIKey)
	r.int64("MAX_BODY_BYTES", &c.MaxBodyBytes)
	r.integer("MAX_TEXT_CHARS", &c.MaxTextChars)
	r.integer("ASYNC_WORKERS", &c.AsyncWorkers)
	r.integer("ASYNC_QUEUE", &c.AsyncQueue)
	if _, ok := lookup("SNAPSHOT_EVERY"); ok {
		log.Printf("memory: SNAPSHOT_EVERY is ignored: the store is SQLite now")
	}
	r.boolean("FSYNC", &c.Fsync)
	r.duration("CONSOLIDATE_INTERVAL", &c.ConsolidateEvery)
	r.integer("MAX_EPISODES", &c.MaxEpisodes)
	r.integer("STALE_DAYS", &c.StaleDays)
	r.integer("HISTORY_TTL_DAYS", &c.HistoryTTLDays)
	r.float("HALF_LIFE_HOURS", &c.HalfLifeHours)
	return c, r.err
}

// Validate checks values that the server cannot run without.
func (c Config) Validate() error {
	if strings.TrimSpace(c.LLMModel) == "" {
		return fmt.Errorf("%w: LLM_MODEL is required", ErrInvalid)
	}
	return nil
}

type envReader struct {
	lookup func(string) (string, bool)
	err    error // first error only
}

func (r *envReader) bad(name, v, want string) {
	if r.err == nil {
		r.err = fmt.Errorf("%s: invalid value %q, want %s", name, v, want)
	}
}

func (r *envReader) str(name string, dst *string) {
	if v, ok := r.lookup(name); ok {
		*dst = v
	}
}

func (r *envReader) integer(name string, dst *int) {
	v, ok := r.lookup(name)
	if !ok {
		return
	}
	n, err := strconv.Atoi(strings.TrimSpace(v))
	if err != nil {
		r.bad(name, v, "an integer")
		return
	}
	*dst = n
}

func (r *envReader) int64(name string, dst *int64) {
	v, ok := r.lookup(name)
	if !ok {
		return
	}
	n, err := strconv.ParseInt(strings.TrimSpace(v), 10, 64)
	if err != nil {
		r.bad(name, v, "an integer")
		return
	}
	*dst = n
}

func (r *envReader) float(name string, dst *float64) {
	v, ok := r.lookup(name)
	if !ok {
		return
	}
	f, err := strconv.ParseFloat(strings.TrimSpace(v), 64)
	if err != nil {
		r.bad(name, v, "a number")
		return
	}
	*dst = f
}

func (r *envReader) boolean(name string, dst *bool) {
	v, ok := r.lookup(name)
	if !ok {
		return
	}
	b, err := strconv.ParseBool(strings.TrimSpace(v))
	if err != nil {
		r.bad(name, v, "true or false")
		return
	}
	*dst = b
}

func (r *envReader) duration(name string, dst *time.Duration) {
	v, ok := r.lookup(name)
	if !ok {
		return
	}
	d, err := time.ParseDuration(strings.TrimSpace(v))
	if err != nil {
		r.bad(name, v, "a Go duration such as 60s")
		return
	}
	*dst = d
}
