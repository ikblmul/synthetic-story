// Package memory holds the graph memory model, text helpers, config and the SQLite store.
package memory

import (
	"errors"
	"regexp"
	"time"
)

// IngestRequest is the input of Agent.Ingest.
type IngestRequest struct {
	Scope     string            `json:"scope"`
	Text      string            `json:"text"`
	Role      string            `json:"role,omitempty"`
	Source    string            `json:"source,omitempty"`
	Metadata  map[string]string `json:"metadata,omitempty"`
	Timestamp *time.Time        `json:"timestamp,omitempty"`
	Mode      string            `json:"mode,omitempty"`
}

// IngestResult is the output of Agent.Ingest.
type IngestResult struct {
	EpisodeID        string `json:"episode_id"`
	Status           string `json:"status"`
	EntitiesCreated  int    `json:"entities_created"`
	EntitiesMatched  int    `json:"entities_matched"`
	FactsAdded       int    `json:"facts_added"`
	FactsReinforced  int    `json:"facts_reinforced"`
	FactsInvalidated int    `json:"facts_invalidated"`
	FactsRejected    int    `json:"facts_rejected"` // the text does not hold their quote
}

// DeleteResult counts what a delete removed.
type DeleteResult struct {
	EntitiesDeleted int `json:"entities_deleted"`
	EpisodesDeleted int `json:"episodes_deleted"`
	EdgesDeleted    int `json:"edges_deleted"`
}

// EntityView is an entity with edge and episode counts.
type EntityView struct {
	Entity
	ValidEdges   int `json:"valid_edges"`
	InvalidEdges int `json:"invalid_edges"`
	Episodes     int `json:"episodes"`
}

// NeighborView is the result of Agent.Neighbors.
type NeighborView struct {
	Center   EntityView `json:"center"`
	Entities []Entity   `json:"entities"`
	Edges    []Edge     `json:"edges"`
}

// Stats is the result of Agent.Stats.
type Stats struct {
	Scope            string         `json:"scope,omitempty"`
	Entities         int            `json:"entities"`
	Episodes         int            `json:"episodes"`
	EpisodesByStatus map[string]int `json:"episodes_by_status"`
	EdgesValid       int            `json:"edges_valid"`
	EdgesInvalid     int            `json:"edges_invalid"`
	Scopes           int            `json:"scopes"`
	QueueLength      int            `json:"queue_length"`
	DBBytes          int64          `json:"db_bytes"`
	EmbeddingsOn     bool           `json:"embeddings_on"`
	Degraded         bool           `json:"degraded"`
}

var (
	ErrNotFound  = errors.New("not found")
	ErrInvalid   = errors.New("invalid input")
	ErrQueueFull = errors.New("async queue full")
	ErrLLM       = errors.New("llm failure")
	ErrDegraded  = errors.New("storage degraded")
	ErrLocked    = errors.New("store locked by another process")
	ErrConflict  = errors.New("conflict")
)

// DefaultScope is used when a request has no scope.
const DefaultScope = "default"

var scopePattern = regexp.MustCompile(`^[A-Za-z0-9_.:-]{1,64}$`)

// ValidScope reports whether s matches the scope pattern.
func ValidScope(s string) bool { return scopePattern.MatchString(s) }

// Entity is a semantic node. Unique per (Scope, NormName).
type Entity struct {
	ID          string    `json:"id"`
	Scope       string    `json:"scope"`
	Name        string    `json:"name"`
	NormName    string    `json:"norm_name"`
	Type        string    `json:"type"`
	Aliases     []string  `json:"aliases,omitempty"`
	Description string    `json:"description,omitempty"`
	Vec         []float32 `json:"vec,omitempty"`
	CreatedAt   time.Time `json:"created_at"`
	UpdatedAt   time.Time `json:"updated_at"`
}

// Episode is an episodic node. It holds one ingested text.
type Episode struct {
	ID        string            `json:"id"`
	Scope     string            `json:"scope"`
	Text      string            `json:"text"`
	Role      string            `json:"role"`
	Source    string            `json:"source,omitempty"`
	Metadata  map[string]string `json:"metadata,omitempty"`
	Time      time.Time         `json:"time"`
	Status    string            `json:"status"`
	Error     string            `json:"error,omitempty"`
	Attempts  int               `json:"attempts"`
	Archived  bool              `json:"archived"`
	Entities  []string          `json:"entities"`
	Descs     map[string]string `json:"descs,omitempty"` // entity ID -> description this episode gave (spec 12)
	CreatedAt time.Time         `json:"created_at"`
}

// Edge is a relation between two entities (a triple with time and provenance).
type Edge struct {
	ID            string     `json:"id"`
	Scope         string     `json:"scope"`
	Subject       string     `json:"subject"`
	Predicate     string     `json:"predicate"`
	Object        string     `json:"object"`
	Importance    float64    `json:"importance"`
	ValidFrom     time.Time  `json:"valid_from"`
	ValidTo       *time.Time `json:"valid_to,omitempty"`
	InvalidReason string     `json:"invalid_reason,omitempty"`
	InvalidatedBy string     `json:"invalidated_by,omitempty"`
	Sources       []string   `json:"sources"`
	CreatedAt     time.Time  `json:"created_at"`
	LastAccessed  time.Time  `json:"last_accessed"`
	AccessCount   int        `json:"access_count"`
}

// Op types.
const (
	OpEntity     = "entity"
	OpEpisode    = "episode"
	OpEdge       = "edge"
	OpDelEntity  = "del_entity"
	OpDelEpisode = "del_episode"
	OpDelEdge    = "del_edge"
	OpTouch      = "touch"
	OpDelScope   = "del_scope"
)

// Op is one graph change. T selects which payload field is used.
type Op struct {
	T       string     `json:"t"`
	Entity  *Entity    `json:"entity,omitempty"`
	Episode *Episode   `json:"episode,omitempty"`
	Edge    *Edge      `json:"edge,omitempty"`
	ID      string     `json:"id,omitempty"`
	IDs     []string   `json:"ids,omitempty"`
	At      *time.Time `json:"at,omitempty"`
	Scope   string     `json:"scope,omitempty"`
}

// AskRequest is the input of Agent.Ask. Search takes the same fields.
type AskRequest struct {
	Scope          string `json:"scope"`
	Question       string `json:"question"`
	TopFacts       int    `json:"top_facts,omitempty"`
	TopEpisodes    int    `json:"top_episodes,omitempty"`
	MaxHops        int    `json:"max_hops,omitempty"`
	IncludeHistory bool   `json:"include_history,omitempty"`
	Touch          *bool  `json:"touch,omitempty"`
}

// SearchRequest is the input of Agent.Search.
type SearchRequest = AskRequest

// FactView is one fact in a search result.
type FactView struct {
	EdgeID    string     `json:"edge_id"`
	Subject   string     `json:"subject"`
	SubjectID string     `json:"subject_id"`
	Predicate string     `json:"predicate"`
	Object    string     `json:"object"`
	ObjectID  string     `json:"object_id"`
	ValidFrom time.Time  `json:"valid_from"`
	ValidTo   *time.Time `json:"valid_to,omitempty"`
	Sources   []string   `json:"sources"`
	SaidBy    string     `json:"said_by,omitempty"` // "assistant" when the person never said it
	Score     float64    `json:"score"`
	Text      string     `json:"text"`
}

// EpisodeView is one episode in a search result.
type EpisodeView struct {
	ID    string    `json:"id"`
	Text  string    `json:"text"`
	Time  time.Time `json:"time"`
	Score float64   `json:"score"`
	// Outdated means that a fact of this text was replaced or denied since.
	Outdated bool `json:"outdated,omitempty"`
}

// SeedView is one seed entity of a search.
type SeedView struct {
	EntityID string  `json:"entity_id"`
	Name     string  `json:"name"`
	Weight   float64 `json:"weight"`
}

// SearchResult is the output of Agent.Search.
type SearchResult struct {
	Found    bool          `json:"found"`
	Seeds    []SeedView    `json:"seeds"`
	Facts    []FactView    `json:"facts"`
	Episodes []EpisodeView `json:"episodes"`
	Context  string        `json:"context"`
}

// AskResult is the output of Agent.Ask.
type AskResult struct {
	Answer string `json:"answer"`
	SearchResult
}

// ConsolidateReport counts what one consolidation run changed.
type ConsolidateReport struct {
	EpisodesArchived      int `json:"episodes_archived"`
	EdgesInvalidatedStale int `json:"edges_invalidated_stale"`
	EdgesPruned           int `json:"edges_pruned"`
	EntitiesPruned        int `json:"entities_pruned"`
	EpisodesRequeued      int `json:"episodes_requeued"`
}
