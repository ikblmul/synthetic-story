package memory

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"time"
)

// retryWaits are the waits before the 2nd and 3rd try.
var retryWaits = []time.Duration{500 * time.Millisecond, 1500 * time.Millisecond}

// OpenAIClient calls an OpenAI-compatible chat endpoint.
type OpenAIClient struct {
	base, key, model string
	hc               *http.Client
}

// NewOpenAIClient returns a chat client for cfg.
func NewOpenAIClient(cfg Config) *OpenAIClient {
	return &OpenAIClient{
		base:  strings.TrimRight(cfg.LLMBaseURL, "/"),
		key:   cfg.LLMAPIKey,
		model: cfg.LLMModel,
		hc:    &http.Client{Timeout: cfg.LLMTimeout},
	}
}

type chatWire struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type respFormat struct {
	Type string `json:"type"`
}

type chatRequest struct {
	Model          string      `json:"model"`
	Messages       []chatWire  `json:"messages"`
	Temperature    float64     `json:"temperature"`
	MaxTokens      int         `json:"max_tokens,omitempty"`
	ResponseFormat *respFormat `json:"response_format,omitempty"`
}

type chatResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
}

// Chat sends msgs and returns the content of the first choice.
func (c *OpenAIClient) Chat(ctx context.Context, msgs []ChatMessage, opts ChatOptions) (string, error) {
	req := chatRequest{Model: c.model, Temperature: 0}
	for _, m := range msgs {
		req.Messages = append(req.Messages, chatWire{Role: m.Role, Content: m.Content})
	}
	if opts.MaxTokens > 0 {
		req.MaxTokens = opts.MaxTokens
	}
	if opts.JSONMode {
		req.ResponseFormat = &respFormat{Type: "json_object"}
	}
	body, err := json.Marshal(req)
	if err != nil {
		return "", fmt.Errorf("encode chat request: %w", err)
	}
	var out chatResponse
	if err := post(ctx, c.hc, c.base+"/chat/completions", c.key, body, &out); err != nil {
		return "", err
	}
	if len(out.Choices) == 0 {
		return "", errors.New("llm reply has no choices")
	}
	return out.Choices[0].Message.Content, nil
}

// OpenAIEmbedder calls an OpenAI-compatible embeddings endpoint.
type OpenAIEmbedder struct {
	base, key, model string
	hc               *http.Client
}

// NewOpenAIEmbedder returns an embedding client for cfg.
func NewOpenAIEmbedder(cfg Config) *OpenAIEmbedder {
	return &OpenAIEmbedder{
		base:  strings.TrimRight(cfg.EmbedBaseURL, "/"),
		key:   cfg.EmbedAPIKey,
		model: cfg.EmbedModel,
		hc:    &http.Client{Timeout: cfg.LLMTimeout},
	}
}

// Embed returns one vector per text, ordered by the index field of the reply.
func (e *OpenAIEmbedder) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	body, err := json.Marshal(struct {
		Model string   `json:"model"`
		Input []string `json:"input"`
	}{e.model, texts})
	if err != nil {
		return nil, fmt.Errorf("encode embed request: %w", err)
	}
	var out struct {
		Data []struct {
			Index     int       `json:"index"`
			Embedding []float32 `json:"embedding"`
		} `json:"data"`
	}
	if err := post(ctx, e.hc, e.base+"/embeddings", e.key, body, &out); err != nil {
		return nil, err
	}
	if len(out.Data) != len(texts) {
		return nil, fmt.Errorf("embed reply has %d vectors, want %d", len(out.Data), len(texts))
	}
	res := make([][]float32, len(texts))
	for _, d := range out.Data {
		if d.Index < 0 || d.Index >= len(texts) || res[d.Index] != nil {
			return nil, fmt.Errorf("embed reply has a bad index %d", d.Index)
		}
		res[d.Index] = d.Embedding
	}
	return res, nil
}

// LLMStatusError is a non-2xx reply from the LLM endpoint. Error() has no body text: the body goes to the log.
type LLMStatusError struct {
	Code int
}

func (e *LLMStatusError) Error() string { return fmt.Sprintf("llm HTTP %d", e.Code) }

// post sends body and decodes the reply into out. It retries network errors, 429 and 5xx.
func post(ctx context.Context, hc *http.Client, url, key string, body []byte, out any) error {
	var lastErr error
	for attempt := 0; attempt <= len(retryWaits); attempt++ {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(retryWaits[attempt-1]):
			}
		}
		retry, err := postOnce(ctx, hc, url, key, body, out)
		if err == nil {
			return nil
		}
		if !retry || ctx.Err() != nil {
			return err
		}
		lastErr = err
	}
	return lastErr
}

// postOnce makes one request. The bool says whether the error may be retried.
func postOnce(ctx context.Context, hc *http.Client, url, key string, body []byte, out any) (bool, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return false, fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	resp, err := hc.Do(req)
	if err != nil {
		return true, fmt.Errorf("llm request failed: %w", err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 32<<20))
	if err != nil {
		return true, fmt.Errorf("read llm reply: %w", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		log.Printf("memory: llm HTTP %d: %s", resp.StatusCode, logBody(data, key))
		retry := resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode >= 500
		return retry, &LLMStatusError{Code: resp.StatusCode}
	}
	if err := json.Unmarshal(data, out); err != nil {
		return false, fmt.Errorf("decode llm reply: %w", err)
	}
	return false, nil
}
