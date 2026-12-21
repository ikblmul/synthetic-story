package memory

import "context"

// ChatMessage is one message of a chat call. Role is "system", "user" or "assistant".
type ChatMessage struct{ Role, Content string }

// ChatOptions controls one chat call.
type ChatOptions struct {
	Purpose   string // "extract", "conflict", "answer"; used by the fake LLM and logs
	JSONMode  bool   // true only for extract and conflict when Config.LLMJSONMode is true
	MaxTokens int    // 0 means do not send
}

// LLM runs a chat completion.
type LLM interface {
	Chat(ctx context.Context, msgs []ChatMessage, opts ChatOptions) (string, error)
}

// Embedder returns one vector per text, in the same order.
type Embedder interface {
	Embed(ctx context.Context, texts []string) ([][]float32, error)
}
