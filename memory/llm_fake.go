package memory

import (
	"context"
	"errors"
	"hash/fnv"
	"math"
	"sync"
)

// FakeCall is one recorded call of FakeLLM.
type FakeCall struct {
	Msgs []ChatMessage
	Opts ChatOptions
}

// FakeLLM is a scripted LLM for tests. It is safe for concurrent use.
type FakeLLM struct {
	// Handler decides the reply. If nil, Replies is used.
	Handler func(msgs []ChatMessage, opts ChatOptions) (string, error)
	// Replies maps Purpose to a queue of replies. The front reply is taken first.
	Replies map[string][]string

	mu    sync.Mutex
	calls []FakeCall
}

// Chat records the call and returns the scripted reply.
func (f *FakeLLM) Chat(ctx context.Context, msgs []ChatMessage, opts ChatOptions) (string, error) {
	cp := make([]ChatMessage, len(msgs))
	copy(cp, msgs)
	f.mu.Lock()
	f.calls = append(f.calls, FakeCall{Msgs: cp, Opts: opts})
	handler := f.Handler
	var reply string
	var ok bool
	if handler == nil {
		reply, ok = f.pop(opts.Purpose)
	}
	f.mu.Unlock()
	if handler != nil {
		return handler(cp, opts)
	}
	if ok {
		return reply, nil
	}
	switch opts.Purpose {
	case "extract", "conflict":
		return "{}", nil
	case "answer":
		return "fake answer", nil
	}
	return "", nil
}

// pop takes the front reply for purpose. The caller holds mu.
func (f *FakeLLM) pop(purpose string) (string, bool) {
	q := f.Replies[purpose]
	if len(q) == 0 {
		return "", false
	}
	f.Replies[purpose] = q[1:]
	return q[0], true
}

// CallCount returns how many calls had this purpose.
func (f *FakeLLM) CallCount(purpose string) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	n := 0
	for _, c := range f.calls {
		if c.Opts.Purpose == purpose {
			n++
		}
	}
	return n
}

// Calls returns a copy of all recorded calls, in order.
func (f *FakeLLM) Calls() []FakeCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]FakeCall, len(f.calls))
	copy(out, f.calls)
	return out
}

// FakeEmbedder returns deterministic 64-dimension vectors. It is safe for concurrent use.
type FakeEmbedder struct{ Fail bool }

// Embed returns one vector per text, or an error if Fail is set.
func (f *FakeEmbedder) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	if f.Fail {
		return nil, errors.New("fake embedder failure")
	}
	out := make([][]float32, len(texts))
	for i, t := range texts {
		out[i] = fakeVector(t)
	}
	return out, nil
}

// fakeVector hashes each token into one of 64 bins and L2-normalises the counts.
func fakeVector(text string) []float32 {
	v := make([]float32, 64)
	for _, tok := range TokenizeNoStop(text) {
		h := fnv.New32a()
		_, _ = h.Write([]byte(tok))
		v[h.Sum32()%64]++
	}
	var n float64
	for _, x := range v {
		n += float64(x) * float64(x)
	}
	if n == 0 {
		return v
	}
	n = math.Sqrt(n)
	for i := range v {
		v[i] = float32(float64(v[i]) / n)
	}
	return v
}
