// Package server is the HTTP layer of the memory agent. It maps JSON requests to memory.Agent calls.
package server

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/ikblmul/synthetic-story/memory"
)

const healthPath = "/healthz"

type server struct {
	a       *memory.Agent
	token   string
	maxBody int64
}

// New returns the HTTP handler for the agent. authToken empty turns auth off.
// maxBodyBytes limits every request body. Overflow gives 413.
func New(a *memory.Agent, authToken string, maxBodyBytes int64) http.Handler {
	s := &server{a: a, token: authToken, maxBody: maxBodyBytes}
	mux := http.NewServeMux()
	mux.HandleFunc("GET "+healthPath, s.health)
	mux.HandleFunc("POST /v1/ingest", s.ingest)
	mux.HandleFunc("POST /v1/ask", s.ask)
	mux.HandleFunc("POST /v1/search", s.search)
	mux.HandleFunc("GET /v1/facts/key", s.keyFacts)
	mux.HandleFunc("GET /v1/entities", s.listEntities)
	mux.HandleFunc("GET /v1/entities/{id}", s.getEntity)
	mux.HandleFunc("GET /v1/entities/{id}/neighbors", s.neighbors)
	mux.HandleFunc("GET /v1/episodes/{id}", s.getEpisode)
	mux.HandleFunc("DELETE /v1/entities/{id}", s.deleteEntity)
	mux.HandleFunc("DELETE /v1/episodes/{id}", s.deleteEpisode)
	mux.HandleFunc("DELETE /v1/scopes/{scope}", s.deleteScope)
	mux.HandleFunc("POST /v1/consolidate", s.consolidate)
	mux.HandleFunc("GET /v1/stats", s.stats)
	return logRequests(s.requireToken(mux))
}

// requireToken checks the bearer token on every path except /healthz.
func (s *server) requireToken(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if s.token == "" || r.URL.Path == healthPath || s.tokenOK(r) {
			next.ServeHTTP(w, r)
			return
		}
		writeError(w, http.StatusUnauthorized, "unauthorized", "missing or wrong token")
	})
}

// tokenOK compares hashes of the tokens in constant time, so the length of the token does not leak.
func (s *server) tokenOK(r *http.Request) bool {
	scheme, tok, ok := strings.Cut(r.Header.Get("Authorization"), " ")
	if !ok || !strings.EqualFold(scheme, "Bearer") {
		return false
	}
	got := sha256.Sum256([]byte(tok))
	want := sha256.Sum256([]byte(s.token))
	return subtle.ConstantTimeCompare(got[:], want[:]) == 1
}

type statusWriter struct {
	http.ResponseWriter
	status int
}

func (w *statusWriter) WriteHeader(code int) {
	if w.status == 0 {
		w.status = code
	}
	w.ResponseWriter.WriteHeader(code)
}

func (w *statusWriter) Write(b []byte) (int, error) {
	if w.status == 0 {
		w.status = http.StatusOK
	}
	return w.ResponseWriter.Write(b)
}

// logRequests writes one line per request: method, path, status, duration. Bodies and tokens are not logged.
func logRequests(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		sw := &statusWriter{ResponseWriter: w}
		next.ServeHTTP(sw, r)
		log.Printf("%s %s %d %s", r.Method, r.URL.Path, sw.status, time.Since(start).Round(time.Microsecond))
	})
}

func (s *server) health(w http.ResponseWriter, r *http.Request) {
	if ok, detail := s.a.Healthy(); !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"status": "degraded", "detail": detail})
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (s *server) ingest(w http.ResponseWriter, r *http.Request) {
	var req memory.IngestRequest
	if err := s.decode(w, r, &req, false); err != nil {
		writeErr(w, err)
		return
	}
	res, err := s.a.Ingest(r.Context(), req)
	if err != nil {
		writeErr(w, err)
		return
	}
	status := http.StatusOK
	if req.Mode == "async" {
		status = http.StatusAccepted
	}
	writeJSON(w, status, res)
}

func (s *server) ask(w http.ResponseWriter, r *http.Request) {
	var req memory.AskRequest
	if err := s.decode(w, r, &req, false); err != nil {
		writeErr(w, err)
		return
	}
	res, err := s.a.Ask(r.Context(), req)
	if err != nil {
		writeErr(w, err)
		return
	}
	res.Seeds, res.Facts, res.Episodes = nonNilSeeds(res.Seeds), nonNilFacts(res.Facts), nonNilEpisodes(res.Episodes)
	writeJSON(w, http.StatusOK, res)
}

func (s *server) search(w http.ResponseWriter, r *http.Request) {
	var req memory.SearchRequest
	if err := s.decode(w, r, &req, false); err != nil {
		writeErr(w, err)
		return
	}
	res, err := s.a.Search(r.Context(), req)
	if err != nil {
		writeErr(w, err)
		return
	}
	res.Seeds, res.Facts, res.Episodes = nonNilSeeds(res.Seeds), nonNilFacts(res.Facts), nonNilEpisodes(res.Episodes)
	writeJSON(w, http.StatusOK, res)
}

func (s *server) keyFacts(w http.ResponseWriter, r *http.Request) {
	scope, err := scopeParam(r)
	if err != nil {
		writeErr(w, err)
		return
	}
	limit, err := intParam(r, "limit")
	if err != nil {
		writeErr(w, err)
		return
	}
	facts, err := s.a.KeyFacts(scope, limit)
	if err != nil {
		writeErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string][]memory.FactView{"facts": facts})
}

func (s *server) listEntities(w http.ResponseWriter, r *http.Request) {
	scope, err := scopeParam(r)
	if err != nil {
		writeErr(w, err)
		return
	}
	limit, err := intParam(r, "limit")
	if err != nil {
		writeErr(w, err)
		return
	}
	ents, err := s.a.FindEntities(scope, r.URL.Query().Get("q"), limit)
	if err != nil {
		writeErr(w, err)
		return
	}
	if ents == nil {
		ents = []memory.Entity{}
	}
	writeJSON(w, http.StatusOK, map[string][]memory.Entity{"entities": ents})
}

func (s *server) getEntity(w http.ResponseWriter, r *http.Request) {
	scope, err := scopeParam(r)
	if err != nil {
		writeErr(w, err)
		return
	}
	v, err := s.a.GetEntity(scope, r.PathValue("id"))
	if err != nil {
		writeErr(w, err)
		return
	}
	v.Entity.Vec = nil
	writeJSON(w, http.StatusOK, v)
}

func (s *server) neighbors(w http.ResponseWriter, r *http.Request) {
	scope, err := scopeParam(r)
	if err != nil {
		writeErr(w, err)
		return
	}
	depth, err := intParam(r, "depth")
	if err != nil {
		writeErr(w, err)
		return
	}
	hist, err := boolParam(r, "include_history", false)
	if err != nil {
		writeErr(w, err)
		return
	}
	nv, err := s.a.Neighbors(scope, r.PathValue("id"), depth, hist)
	if err != nil {
		writeErr(w, err)
		return
	}
	nv.Center.Entity.Vec = nil
	if nv.Entities == nil {
		nv.Entities = []memory.Entity{}
	}
	if nv.Edges == nil {
		nv.Edges = []memory.Edge{}
	}
	writeJSON(w, http.StatusOK, nv)
}

func (s *server) getEpisode(w http.ResponseWriter, r *http.Request) {
	scope, err := scopeParam(r)
	if err != nil {
		writeErr(w, err)
		return
	}
	ep, err := s.a.GetEpisode(scope, r.PathValue("id"))
	if err != nil {
		writeErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, ep)
}

func (s *server) deleteEntity(w http.ResponseWriter, r *http.Request) {
	scope, err := scopeParam(r)
	if err != nil {
		writeErr(w, err)
		return
	}
	purge, err := boolParam(r, "purge_episodes", true)
	if err != nil {
		writeErr(w, err)
		return
	}
	res, err := s.a.DeleteEntity(scope, r.PathValue("id"), purge)
	if err != nil {
		writeErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *server) deleteEpisode(w http.ResponseWriter, r *http.Request) {
	scope, err := scopeParam(r)
	if err != nil {
		writeErr(w, err)
		return
	}
	res, err := s.a.DeleteEpisode(scope, r.PathValue("id"))
	if err != nil {
		writeErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *server) deleteScope(w http.ResponseWriter, r *http.Request) {
	res, err := s.a.DeleteScope(r.PathValue("scope"))
	if err != nil {
		writeErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *server) consolidate(w http.ResponseWriter, r *http.Request) {
	var empty struct{}
	if err := s.decode(w, r, &empty, true); err != nil {
		writeErr(w, err)
		return
	}
	rep, err := s.a.Consolidate(r.Context())
	if err != nil {
		writeErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, rep)
}

func (s *server) stats(w http.ResponseWriter, r *http.Request) {
	scope, err := scopeParam(r)
	if err != nil {
		writeErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, s.a.Stats(scope))
}

// decode reads one JSON object from the body. Unknown fields are an error.
// With allowEmpty, an empty body is accepted.
func (s *server) decode(w http.ResponseWriter, r *http.Request, dst any, allowEmpty bool) error {
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, s.maxBody))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		if allowEmpty && errors.Is(err, io.EOF) {
			return nil
		}
		return bodyError(err, "invalid JSON body")
	}
	err := dec.Decode(&struct{}{})
	if err == io.EOF {
		return nil
	}
	if err == nil {
		return fmt.Errorf("%w: body must hold one JSON object", memory.ErrInvalid)
	}
	return bodyError(err, "invalid JSON body")
}

// bodyError keeps a too-large error as it is, so writeErr gives 413. Other errors are invalid input.
func bodyError(err error, msg string) error {
	var mbe *http.MaxBytesError
	if errors.As(err, &mbe) {
		return err
	}
	return fmt.Errorf("%w: %s: %v", memory.ErrInvalid, msg, err)
}

// scopeParam reads ?scope=. Empty means "default".
func scopeParam(r *http.Request) (string, error) {
	scope := r.URL.Query().Get("scope")
	if scope == "" {
		return memory.DefaultScope, nil
	}
	if !memory.ValidScope(scope) {
		return "", fmt.Errorf("%w: invalid scope", memory.ErrInvalid)
	}
	return scope, nil
}

// intParam reads an integer query value. A missing value gives 0.
func intParam(r *http.Request, name string) (int, error) {
	v := r.URL.Query().Get(name)
	if v == "" {
		return 0, nil
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return 0, fmt.Errorf("%w: %s must be an integer", memory.ErrInvalid, name)
	}
	return n, nil
}

// boolParam reads a boolean query value. A missing value gives def.
func boolParam(r *http.Request, name string, def bool) (bool, error) {
	v := r.URL.Query().Get(name)
	if v == "" {
		return def, nil
	}
	b, err := strconv.ParseBool(v)
	if err != nil {
		return false, fmt.Errorf("%w: %s must be true or false", memory.ErrInvalid, name)
	}
	return b, nil
}

func nonNilSeeds(s []memory.SeedView) []memory.SeedView {
	if s == nil {
		return []memory.SeedView{}
	}
	return s
}

func nonNilFacts(f []memory.FactView) []memory.FactView {
	if f == nil {
		return []memory.FactView{}
	}
	return f
}

func nonNilEpisodes(e []memory.EpisodeView) []memory.EpisodeView {
	if e == nil {
		return []memory.EpisodeView{}
	}
	return e
}

// writeErr maps an agent error to a status and an error body.
// Internal errors get a generic message. The details go to the log.
func writeErr(w http.ResponseWriter, err error) {
	var mbe *http.MaxBytesError
	switch {
	case errors.As(err, &mbe):
		writeError(w, http.StatusRequestEntityTooLarge, "too_large", "request body is too large")
	case errors.Is(err, memory.ErrConflict):
		writeError(w, http.StatusConflict, "conflict", "consolidation already running")
	case errors.Is(err, memory.ErrInvalid):
		writeError(w, http.StatusBadRequest, "invalid_input", err.Error())
	case errors.Is(err, memory.ErrNotFound):
		writeError(w, http.StatusNotFound, "not_found", err.Error())
	case errors.Is(err, memory.ErrQueueFull):
		writeError(w, http.StatusTooManyRequests, "queue_full", err.Error())
	case errors.Is(err, memory.ErrLLM):
		log.Printf("server: llm error: %v", err)
		writeError(w, http.StatusBadGateway, "llm_error", "language model call failed")
	case errors.Is(err, memory.ErrDegraded):
		log.Printf("server: storage degraded: %v", err)
		writeError(w, http.StatusServiceUnavailable, "degraded", "storage is degraded")
	default:
		log.Printf("server: internal error: %v", err)
		writeError(w, http.StatusInternalServerError, "internal", "internal error")
	}
}

type errorBody struct {
	Error struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

func writeError(w http.ResponseWriter, status int, code, msg string) {
	var b errorBody
	b.Error.Code = code
	b.Error.Message = msg
	writeJSON(w, status, b)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(v); err != nil {
		log.Printf("server: write response: %v", err)
	}
}
