// Command goagentd runs the memory agent as an HTTP service.
package main

import (
	"context"
	"errors"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/ikblmul/synthetic-story/memory"
	"github.com/ikblmul/synthetic-story/server"
)

const shutdownWait = 15 * time.Second

func main() {
	os.Exit(run())
}

// run returns the exit code: 0 ok, 1 runtime failure, 2 bad configuration.
func run() int {
	cfg, err := memory.ConfigFromEnv()
	if err != nil {
		log.Printf("config: %v", err)
		return 2
	}
	if err := cfg.Validate(); err != nil {
		log.Printf("config: %v", err)
		return 2
	}
	token := os.Getenv("GOAGENT_AUTH_TOKEN")
	addr := os.Getenv("GOAGENT_ADDR")
	if addr == "" {
		addr = ":8080"
		if token == "" {
			// No token and no address: listen on loopback only.
			addr = "127.0.0.1:8080"
			log.Printf("goagentd: warning: GOAGENT_AUTH_TOKEN is empty and GOAGENT_ADDR is unset; listening on %s without auth", addr)
		}
	}

	// A nil Embedder turns embeddings off. Passing a typed nil would not.
	var emb memory.Embedder
	if cfg.EmbedModel != "" {
		emb = memory.NewOpenAIEmbedder(cfg)
	}
	agent, err := memory.Open(cfg, memory.NewOpenAIClient(cfg), emb)
	if errors.Is(err, memory.ErrLocked) {
		log.Printf("open memory: another process uses this data dir; stop it first: %v", err)
		return 1
	}
	if err != nil {
		log.Printf("open memory: %v", err)
		return 1
	}

	srv := &http.Server{
		Addr:              addr,
		Handler:           server.New(agent, token, cfg.MaxBodyBytes),
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       30 * time.Second,
		WriteTimeout:      180 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	serveErr := make(chan error, 1)
	go func() { serveErr <- srv.ListenAndServe() }()
	log.Printf("goagentd listening on %s", addr)

	code := 0
	select {
	case <-ctx.Done():
		log.Printf("goagentd: stop signal received")
	case err := <-serveErr:
		if !errors.Is(err, http.ErrServerClosed) {
			log.Printf("serve: %v", err)
			code = 1
		}
	}
	stop()

	sctx, cancel := context.WithTimeout(context.Background(), shutdownWait)
	defer cancel()
	if err := srv.Shutdown(sctx); err != nil {
		log.Printf("shutdown: %v", err)
	}
	if err := agent.Close(); err != nil {
		log.Printf("close memory: %v", err)
		if code == 0 {
			code = 1
		}
	}
	return code
}
