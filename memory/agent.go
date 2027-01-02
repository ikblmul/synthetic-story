package memory

import (
	"context"
	"errors"
	"fmt"
	"log"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

const (
	maxMetaKeys     = 20
	maxMetaKeyRunes = 64
	maxMetaValRunes = 256
	closeWait       = 10 * time.Second
)

var validRoles = map[string]bool{"user": true, "assistant": true, "system": true, "note": true}

// Agent is the memory service. It is safe for concurrent use.
type Agent struct {
	cfg Config
	llm LLM
	emb Embedder
	now func() time.Time

	mu sync.RWMutex // guards g and st
	g  *Graph
	st *Store

	ctx    context.Context // cancelled by Close after the wait
	cancel context.CancelFunc

	qmu    sync.Mutex // guards queued and closed, and sends to queue
	queue  chan string
	queued map[string]struct{}
	closed bool
	wg     sync.WaitGroup

	consolMu sync.Mutex    // one consolidation run at a time
	loopStop chan struct{} // closed by Close to stop the consolidation loop
	loopWG   sync.WaitGroup

	inMu     sync.Mutex          // guards inFlight. Taken under mu, never the other way round.
	inFlight map[string]struct{} // episodes claimed by a sync Ingest or a worker
}

// Open recovers the graph from cfg.DataDir and starts the async workers.
// emb may be nil: embeddings are then off.
func Open(cfg Config, llm LLM, emb Embedder) (*Agent, error) {
	if cfg.Now == nil {
		cfg.Now = time.Now
	}
	if cfg.MaxTextChars <= 0 {
		cfg.MaxTextChars = DefaultConfig().MaxTextChars
	}
	st, g, err := OpenStore(cfg)
	if err != nil {
		return nil, err
	}
	pending := g.PendingEpisodes()
	workers := cfg.AsyncWorkers
	if workers < 1 {
		workers = 1
	}
	qsize := cfg.AsyncQueue
	if qsize < 0 {
		qsize = 0
	}
	ctx, cancel := context.WithCancel(context.Background())
	a := &Agent{
		cfg:      cfg,
		llm:      llm,
		emb:      emb,
		now:      cfg.Now,
		g:        g,
		st:       st,
		ctx:      ctx,
		cancel:   cancel,
		queue:    make(chan string, qsize),
		queued:   map[string]struct{}{},
		loopStop: make(chan struct{}),
		inFlight: map[string]struct{}{},
	}
	for i := 0; i < workers; i++ {
		a.wg.Add(1)
		go a.worker()
	}
	if cfg.ConsolidateEvery > 0 {
		a.loopWG.Add(1)
		go a.consolidationLoop(cfg.ConsolidateEvery)
	}
	// Episodes that do not fit the queue stay pending. Consolidation step 1 queues them later.
	for _, id := range pending {
		_, _ = a.enqueueIfRoom(id)
	}
	return a, nil
}

// Close stops the workers (waits up to 10 s), checkpoints the database and closes it.
// It is safe to call twice.
func (a *Agent) Close() error {
	a.qmu.Lock()
	if a.closed {
		a.qmu.Unlock()
		return nil
	}
	a.closed = true
	close(a.queue)
	close(a.loopStop)
	a.qmu.Unlock()
	a.loopWG.Wait()

	done := make(chan struct{})
	go func() {
		a.wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(closeWait):
		log.Printf("memory: workers still busy after %s, cancelling their LLM calls", closeWait)
		a.cancel()
		select {
		case <-done:
		case <-time.After(5 * time.Second):
		}
	}
	a.cancel()

	a.mu.Lock()
	defer a.mu.Unlock()
	return a.st.Close()
}

// normScope returns the default scope for "" and checks the pattern otherwise.
func normScope(s string) (string, error) {
	if s == "" {
		return DefaultScope, nil
	}
	if !ValidScope(s) {
		return "", fmt.Errorf("%w: invalid scope", ErrInvalid)
	}
	return s, nil
}

// Ingest stores the text as an episode and extracts facts from it.
// In sync mode it waits for extraction. In async mode it returns at once with status pending.
func (a *Agent) Ingest(ctx context.Context, req IngestRequest) (IngestResult, error) {
	scope, err := normScope(req.Scope)
	if err != nil {
		return IngestResult{}, err
	}
	text := strings.TrimSpace(req.Text)
	if text == "" {
		return IngestResult{}, fmt.Errorf("%w: text is required", ErrInvalid)
	}
	if utf8.RuneCountInString(text) > a.cfg.MaxTextChars {
		return IngestResult{}, fmt.Errorf("%w: text is longer than %d characters", ErrInvalid, a.cfg.MaxTextChars)
	}
	role := req.Role
	if role == "" {
		role = "user"
	}
	if !validRoles[role] {
		return IngestResult{}, fmt.Errorf("%w: unknown role %q", ErrInvalid, role)
	}
	switch req.Mode {
	case "", "sync", "async":
	default:
		return IngestResult{}, fmt.Errorf("%w: unknown mode %q", ErrInvalid, req.Mode)
	}
	meta, err := copyMetadata(req.Metadata)
	if err != nil {
		return IngestResult{}, err
	}
	when := a.now()
	if req.Timestamp != nil {
		when = *req.Timestamp
	}

	text = hideSecrets(text)
	for k, v := range meta {
		meta[k] = hideSecrets(v)
	}
	ep := Episode{
		Scope: scope, Text: text, Role: role, Source: hideSecrets(req.Source), Metadata: meta,
		Time: when, Status: "pending", CreatedAt: a.now(),
	}
	a.mu.Lock()
	if err := a.st.Writable(); err != nil {
		a.mu.Unlock()
		return IngestResult{}, err
	}
	ep.ID = a.g.NewID("epi")
	if err := a.st.Commit([]Op{{T: OpEpisode, Episode: &ep}}); err != nil {
		a.mu.Unlock()
		return IngestResult{}, err
	}
	if req.Mode != "async" {
		a.claim(ep.ID) // a new ID, so the claim always succeeds
	}
	a.mu.Unlock()

	if req.Mode == "async" {
		if err := a.tryEnqueue(ep.ID); err != nil {
			a.mu.Lock()
			if cerr := a.st.Commit([]Op{{T: OpDelEpisode, ID: ep.ID}}); cerr != nil {
				log.Printf("memory: remove episode %s after failed enqueue: %v", ep.ID, cerr)
			}
			a.mu.Unlock()
			return IngestResult{}, err
		}
		return IngestResult{EpisodeID: ep.ID, Status: "pending"}, nil
	}
	defer a.release(ep.ID)
	res, err := a.processClaimed(ctx, ep.ID)
	if errors.Is(err, errEpisodeGone) {
		return IngestResult{}, fmt.Errorf("%w: episode %s was deleted during ingest", ErrNotFound, ep.ID)
	}
	return res, err
}

func copyMetadata(m map[string]string) (map[string]string, error) {
	if len(m) == 0 {
		return nil, nil
	}
	if len(m) > maxMetaKeys {
		return nil, fmt.Errorf("%w: at most %d metadata keys", ErrInvalid, maxMetaKeys)
	}
	out := make(map[string]string, len(m))
	for k, v := range m {
		if utf8.RuneCountInString(k) > maxMetaKeyRunes {
			return nil, fmt.Errorf("%w: metadata key longer than %d characters", ErrInvalid, maxMetaKeyRunes)
		}
		if utf8.RuneCountInString(v) > maxMetaValRunes {
			return nil, fmt.Errorf("%w: metadata value longer than %d characters", ErrInvalid, maxMetaValRunes)
		}
		out[k] = v
	}
	return out, nil
}

// deleteEpisodeOps adds the ops that remove one episode and cut its sources from edges.
// Names of touched entities go into touched. The caller holds the write lock.
func (a *Agent) deleteEpisodeOps(b *writeBatch, epID string, res *DeleteResult, touched map[string]struct{}) error {
	stored, ok := a.g.episodes[epID]
	if !ok {
		return nil
	}
	listed := append([]string{}, stored.Entities...)
	edgeIDs := sortedKeys(a.g.epiEdges[epID])
	if err := b.add(Op{T: OpDelEpisode, ID: epID}); err != nil {
		return err
	}
	res.EpisodesDeleted++
	for _, eid := range listed {
		touched[eid] = struct{}{}
	}
	for eid := range stored.Descs {
		touched[eid] = struct{}{}
	}
	for _, eid := range edgeIDs {
		ed, ok := a.g.edges[eid]
		if !ok {
			continue
		}
		var left []string
		for _, s := range ed.Sources {
			if s != epID {
				left = append(left, s)
			}
		}
		if len(left) == 0 {
			if err := b.add(Op{T: OpDelEdge, ID: eid}); err != nil {
				return err
			}
			res.EdgesDeleted++
			touched[ed.Subject] = struct{}{}
			touched[ed.Object] = struct{}{}
			continue
		}
		e := cloneEdge(*ed)
		e.Sources = left
		if err := b.add(Op{T: OpEdge, Edge: &e}); err != nil {
			return err
		}
	}
	return nil
}

// orphanOps deletes touched entities that have no edges and are in no episode (spec 11 step 5).
// The caller holds the write lock.
func (a *Agent) orphanOps(b *writeBatch, touched map[string]struct{}, res *DeleteResult) error {
	for _, id := range sortedKeys(touched) {
		if _, ok := a.g.entities[id]; !ok {
			continue
		}
		if len(a.g.out[id]) > 0 || len(a.g.in[id]) > 0 || len(a.g.entEpisodes[id]) > 0 {
			continue
		}
		if err := b.add(Op{T: OpDelEntity, ID: id}); err != nil {
			return err
		}
		res.EntitiesDeleted++
	}
	return nil
}

// commitDelete appends the batch and checkpoints the WAL, so deleted data leaves goagent.db and goagent.db-wal.
// The caller holds the write lock.
func (a *Agent) commitDelete(b *writeBatch) error {
	if err := a.st.Append(b.ops); err != nil {
		return err
	}
	return a.st.Checkpoint()
}

// DeleteEntity removes an entity and every edge on it. With purgeEpisodes, it also removes
// the episodes that mention it. Otherwise those episodes keep their text.
func (a *Agent) DeleteEntity(scope, id string, purgeEpisodes bool) (DeleteResult, error) {
	scope, err := normScope(scope)
	if err != nil {
		return DeleteResult{}, err
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if err := a.st.Writable(); err != nil {
		return DeleteResult{}, err
	}
	e, ok := a.g.entities[id]
	if !ok || e.Scope != scope {
		return DeleteResult{}, fmt.Errorf("%w: entity %s", ErrNotFound, id)
	}
	b := &writeBatch{g: a.g, st: a.st}
	var res DeleteResult
	touched := map[string]struct{}{}

	epIDs := sortedKeys(a.g.entEpisodes[id])
	if purgeEpisodes {
		for _, epID := range epIDs {
			if err := a.deleteEpisodeOps(b, epID, &res, touched); err != nil {
				return DeleteResult{}, err
			}
		}
	} else {
		for _, epID := range epIDs {
			ep := cloneEpisode(*a.g.episodes[epID])
			ep.Entities = removeString(ep.Entities, id)
			if err := b.add(Op{T: OpEpisode, Episode: &ep}); err != nil {
				return DeleteResult{}, err
			}
		}
	}

	edgeIDs := unionKeys(a.g.out[id], a.g.in[id])
	for _, eid := range edgeIDs {
		ed, ok := a.g.edges[eid]
		if !ok {
			continue // already removed by an episode delete
		}
		touched[ed.Subject] = struct{}{}
		touched[ed.Object] = struct{}{}
		if err := b.add(Op{T: OpDelEdge, ID: eid}); err != nil {
			return DeleteResult{}, err
		}
		res.EdgesDeleted++
	}
	delete(touched, id)
	if err := b.add(Op{T: OpDelEntity, ID: id}); err != nil {
		return DeleteResult{}, err
	}
	res.EntitiesDeleted++
	if err := a.descOps(b, touched); err != nil {
		return DeleteResult{}, err
	}
	if err := a.orphanOps(b, touched, &res); err != nil {
		return DeleteResult{}, err
	}
	if err := a.commitDelete(b); err != nil {
		return DeleteResult{}, err
	}
	return res, nil
}

// DeleteEpisode removes an episode. Edges whose only source it was are removed too.
func (a *Agent) DeleteEpisode(scope, id string) (DeleteResult, error) {
	scope, err := normScope(scope)
	if err != nil {
		return DeleteResult{}, err
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if err := a.st.Writable(); err != nil {
		return DeleteResult{}, err
	}
	ep, ok := a.g.episodes[id]
	if !ok || ep.Scope != scope {
		return DeleteResult{}, fmt.Errorf("%w: episode %s", ErrNotFound, id)
	}
	b := &writeBatch{g: a.g, st: a.st}
	var res DeleteResult
	touched := map[string]struct{}{}
	if err := a.deleteEpisodeOps(b, id, &res, touched); err != nil {
		return DeleteResult{}, err
	}
	if err := a.descOps(b, touched); err != nil {
		return DeleteResult{}, err
	}
	if err := a.orphanOps(b, touched, &res); err != nil {
		return DeleteResult{}, err
	}
	if err := a.commitDelete(b); err != nil {
		return DeleteResult{}, err
	}
	return res, nil
}

// DeleteScope removes all data of a scope. A scope that does not exist gives zeros.
func (a *Agent) DeleteScope(scope string) (DeleteResult, error) {
	scope, err := normScope(scope)
	if err != nil {
		return DeleteResult{}, err
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if err := a.st.Writable(); err != nil {
		return DeleteResult{}, err
	}
	var res DeleteResult
	for _, e := range a.g.entities {
		if e.Scope == scope {
			res.EntitiesDeleted++
		}
	}
	for _, ep := range a.g.episodes {
		if ep.Scope == scope {
			res.EpisodesDeleted++
		}
	}
	for _, ed := range a.g.edges {
		if ed.Scope == scope {
			res.EdgesDeleted++
		}
	}
	b := &writeBatch{g: a.g, st: a.st}
	if err := b.add(Op{T: OpDelScope, Scope: scope}); err != nil {
		return DeleteResult{}, err
	}
	if err := a.commitDelete(b); err != nil {
		return DeleteResult{}, err
	}
	return res, nil
}

// publicEntity copies an entity without its vector, for return values.
func publicEntity(e Entity) Entity {
	c := cloneEntity(e)
	c.Vec = nil
	return c
}

// viewLocked builds the counts for an entity. The caller holds a read lock.
func (a *Agent) viewLocked(e *Entity) EntityView {
	v := EntityView{Entity: publicEntity(*e), Episodes: len(a.g.entEpisodes[e.ID])}
	for _, ix := range []index{a.g.out, a.g.in} {
		for eid := range ix[e.ID] {
			ed := a.g.edges[eid]
			if ed == nil {
				continue
			}
			if ed.ValidTo == nil {
				v.ValidEdges++
			} else {
				v.InvalidEdges++
			}
		}
	}
	return v
}

// FindEntities returns entities of the scope whose name or alias starts with q, or that share a token with q.
// limit defaults to 20 and is at most 200.
func (a *Agent) FindEntities(scope, q string, limit int) ([]Entity, error) {
	scope, err := normScope(scope)
	if err != nil {
		return nil, err
	}
	if limit <= 0 {
		limit = 20
	}
	if limit > 200 {
		limit = 200
	}
	nq := Normalize(q)
	a.mu.RLock()
	defer a.mu.RUnlock()
	matched := map[string]bool{} // ID -> exact name match
	for id, e := range a.g.entities {
		if e.Scope != scope {
			continue
		}
		if nq == "" || strings.HasPrefix(e.NormName, nq) || anyAliasPrefix(*e, nq) {
			matched[id] = e.NormName == nq
		}
	}
	if nq != "" {
		for _, t := range Tokenize(q) {
			for id := range a.g.entTokens[key(scope, t)] {
				if _, ok := matched[id]; !ok {
					matched[id] = false
				}
			}
		}
	}
	ids := make([]string, 0, len(matched))
	for id := range matched {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool {
		ei, ej := a.g.entities[ids[i]], a.g.entities[ids[j]]
		if matched[ids[i]] != matched[ids[j]] {
			return matched[ids[i]]
		}
		if ei.NormName != ej.NormName {
			return ei.NormName < ej.NormName
		}
		return ids[i] < ids[j]
	})
	if len(ids) > limit {
		ids = ids[:limit]
	}
	out := make([]Entity, 0, len(ids))
	for _, id := range ids {
		out = append(out, publicEntity(*a.g.entities[id]))
	}
	return out, nil
}

func anyAliasPrefix(e Entity, nq string) bool {
	for _, al := range e.Aliases {
		if strings.HasPrefix(Normalize(al), nq) {
			return true
		}
	}
	return false
}

// GetEntity returns an entity with its edge and episode counts.
func (a *Agent) GetEntity(scope, id string) (EntityView, error) {
	scope, err := normScope(scope)
	if err != nil {
		return EntityView{}, err
	}
	a.mu.RLock()
	defer a.mu.RUnlock()
	e, ok := a.g.entities[id]
	if !ok || e.Scope != scope {
		return EntityView{}, fmt.Errorf("%w: entity %s", ErrNotFound, id)
	}
	return a.viewLocked(e), nil
}

// GetEpisode returns a copy of an episode.
func (a *Agent) GetEpisode(scope, id string) (Episode, error) {
	scope, err := normScope(scope)
	if err != nil {
		return Episode{}, err
	}
	a.mu.RLock()
	defer a.mu.RUnlock()
	ep, ok := a.g.episodes[id]
	if !ok || ep.Scope != scope {
		return Episode{}, fmt.Errorf("%w: episode %s", ErrNotFound, id)
	}
	return cloneEpisode(*ep), nil
}

// Neighbors walks the graph from an entity, ignoring edge direction.
// depth defaults to 1 and is at most 3. At most 500 edges are returned.
func (a *Agent) Neighbors(scope, id string, depth int, includeHistory bool) (NeighborView, error) {
	scope, err := normScope(scope)
	if err != nil {
		return NeighborView{}, err
	}
	if depth < 0 {
		return NeighborView{}, fmt.Errorf("%w: depth must not be negative", ErrInvalid)
	}
	if depth == 0 {
		depth = 1
	}
	if depth > 3 {
		depth = 3
	}
	const maxEdges = 500
	a.mu.RLock()
	defer a.mu.RUnlock()
	center, ok := a.g.entities[id]
	if !ok || center.Scope != scope {
		return NeighborView{}, fmt.Errorf("%w: entity %s", ErrNotFound, id)
	}
	visited := map[string]bool{id: true}
	frontier := []string{id}
	edgeSet := map[string]bool{}
	full := false
	for d := 0; d < depth && len(frontier) > 0 && !full; d++ {
		var next []string
		for _, node := range frontier {
			for _, eid := range unionKeys(a.g.out[node], a.g.in[node]) {
				ed := a.g.edges[eid]
				if ed == nil || (ed.ValidTo != nil && !includeHistory) {
					continue
				}
				if !edgeSet[eid] {
					if len(edgeSet) >= maxEdges {
						full = true
						break
					}
					edgeSet[eid] = true
				}
				other := ed.Subject
				if other == node {
					other = ed.Object
				}
				if !visited[other] {
					visited[other] = true
					next = append(next, other)
				}
			}
			if full {
				break
			}
		}
		frontier = next
	}
	edges := make([]Edge, 0, len(edgeSet))
	endpoints := map[string]bool{}
	for _, eid := range sortedKeys(edgeSet) {
		ed := a.g.edges[eid]
		edges = append(edges, cloneEdge(*ed))
		endpoints[ed.Subject] = true
		endpoints[ed.Object] = true
	}
	delete(endpoints, id)
	ents := make([]Entity, 0, len(endpoints))
	for _, eid := range sortedKeys(endpoints) {
		if e, ok := a.g.entities[eid]; ok {
			ents = append(ents, publicEntity(*e))
		}
	}
	return NeighborView{Center: a.viewLocked(center), Entities: ents, Edges: edges}, nil
}

// Stats returns counts. An empty scope counts all scopes.
func (a *Agent) Stats(scope string) Stats {
	a.mu.RLock()
	defer a.mu.RUnlock()
	s := Stats{
		Scope:            scope,
		EpisodesByStatus: map[string]int{"pending": 0, "done": 0, "failed": 0},
	}
	in := func(sc string) bool { return scope == "" || sc == scope }
	scopes := map[string]bool{}
	for _, e := range a.g.entities {
		scopes[e.Scope] = true
		if in(e.Scope) {
			s.Entities++
		}
	}
	for _, ep := range a.g.episodes {
		scopes[ep.Scope] = true
		if in(ep.Scope) {
			s.Episodes++
			s.EpisodesByStatus[ep.Status]++
		}
	}
	for _, ed := range a.g.edges {
		scopes[ed.Scope] = true
		if !in(ed.Scope) {
			continue
		}
		if ed.ValidTo == nil {
			s.EdgesValid++
		} else {
			s.EdgesInvalid++
		}
	}
	s.Scopes = len(scopes)
	s.QueueLength = len(a.queue)
	s.DBBytes = a.st.DBBytes()
	s.EmbeddingsOn = a.emb != nil
	s.Degraded = a.st.Degraded()
	return s
}

// Healthy reports false when the storage is degraded.
func (a *Agent) Healthy() (bool, string) {
	a.mu.RLock()
	defer a.mu.RUnlock()
	if a.st.Degraded() {
		return false, "storage degraded"
	}
	return true, "ok"
}

func sortedKeys[V any](m map[string]V) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// unionKeys returns the sorted union of two edge-ID sets.
func unionKeys(a, b set) []string {
	u := make(map[string]struct{}, len(a)+len(b))
	for k := range a {
		u[k] = struct{}{}
	}
	for k := range b {
		u[k] = struct{}{}
	}
	return sortedKeys(u)
}

func removeString(list []string, s string) []string {
	out := list[:0:0]
	for _, v := range list {
		if v != s {
			out = append(out, v)
		}
	}
	return out
}

// Search finds the facts and episodes that match the question. It does not call the LLM.
func (a *Agent) Search(ctx context.Context, req SearchRequest) (SearchResult, error) {
	p, err := validateSearch(req)
	if err != nil {
		return SearchResult{}, err
	}
	return a.search(ctx, p)
}

// Ask runs Search and then one answer call. With no memory found it makes no LLM call.
func (a *Agent) Ask(ctx context.Context, req AskRequest) (AskResult, error) {
	p, err := validateSearch(req)
	if err != nil {
		return AskResult{}, err
	}
	sr, err := a.search(ctx, p)
	if err != nil {
		return AskResult{}, err
	}
	res := AskResult{SearchResult: sr}
	if !sr.Found {
		res.Answer = noMemoryAnswer
		return res, nil
	}
	msgs := []ChatMessage{
		{Role: "system", Content: answerSystemPrompt},
		{Role: "user", Content: "Memory:\n" + sr.Context + "\n\nQuestion: " + p.question},
	}
	reply, err := a.llm.Chat(ctx, msgs, ChatOptions{Purpose: "answer"})
	if err != nil {
		return AskResult{}, fmt.Errorf("%w: answer: %w", ErrLLM, err)
	}
	res.Answer = strings.TrimSpace(reply)
	return res, nil
}
