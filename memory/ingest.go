package memory

import (
	"context"
	"errors"
	"fmt"
	"log"
	"math"
	"sort"
	"strings"
	"time"
)

// mergeThreshold is the cosine similarity at which two entities are merged (spec 9.3).
const mergeThreshold = 0.92

// errEpisodeGone means the episode was deleted while a job was running. The job writes nothing.
var errEpisodeGone = errors.New("episode is gone")

// errSkipped means the job is not needed: the episode is done, or another job holds it.
var errSkipped = errors.New("episode needs no work")

// writeBatch applies ops to the graph as it builds them, then keeps them for one transaction.
type writeBatch struct {
	g   *Graph
	st  *Store // degraded when an op fails after earlier ops were applied
	ops []Op
}

func (b *writeBatch) add(op Op) error {
	if err := b.g.apply(op); err != nil {
		if len(b.ops) > 0 && b.st != nil {
			// Earlier ops are in the graph but not on disk. Stop writes so memory cannot drift.
			b.st.degraded = true
		}
		return err
	}
	b.ops = append(b.ops, op)
	return nil
}

// claim marks an episode as in flight. It reports false if it already is.
// inMu is never held while a.mu is taken, so a.mu may be held while calling claim.
func (a *Agent) claim(id string) bool {
	a.inMu.Lock()
	defer a.inMu.Unlock()
	if _, busy := a.inFlight[id]; busy {
		return false
	}
	a.inFlight[id] = struct{}{}
	return true
}

// release removes the in-flight mark of an episode.
func (a *Agent) release(id string) {
	a.inMu.Lock()
	defer a.inMu.Unlock()
	delete(a.inFlight, id)
}

// isInFlight reports whether an episode is claimed.
func (a *Agent) isInFlight(id string) bool {
	a.inMu.Lock()
	defer a.inMu.Unlock()
	_, ok := a.inFlight[id]
	return ok
}

// tryEnqueue puts an episode in the async queue without blocking. A full queue gives ErrQueueFull.
func (a *Agent) tryEnqueue(id string) error {
	a.qmu.Lock()
	defer a.qmu.Unlock()
	if a.closed {
		return errors.New("agent closed")
	}
	if _, dup := a.queued[id]; dup {
		return nil
	}
	a.queued[id] = struct{}{}
	select {
	case a.queue <- id:
		return nil
	default:
		delete(a.queued, id)
		return ErrQueueFull
	}
}

func (a *Agent) worker() {
	defer a.wg.Done()
	for id := range a.queue {
		if _, err := a.process(a.ctx, id); err != nil && !errors.Is(err, errEpisodeGone) && !errors.Is(err, errSkipped) {
			log.Printf("memory: async episode %s: %v", id, err)
		}
		a.qmu.Lock()
		delete(a.queued, id)
		a.qmu.Unlock()
	}
}

// process claims an episode and runs processClaimed. A claimed episode gives errSkipped.
func (a *Agent) process(ctx context.Context, epID string) (IngestResult, error) {
	if !a.claim(epID) {
		return IngestResult{}, errSkipped
	}
	defer a.release(epID)
	return a.processClaimed(ctx, epID)
}

// processClaimed runs extraction, resolution, conflict check, embedding and apply for one episode.
// The caller holds the claim. No lock is held during LLM or embedding calls.
// It does nothing if the episode is gone or does not need work (see needsWork).
func (a *Agent) processClaimed(ctx context.Context, epID string) (IngestResult, error) {
	a.mu.RLock()
	stored, ok := a.g.episodes[epID]
	need := ok && needsWork(stored)
	a.mu.RUnlock()
	if !ok {
		return IngestResult{}, errEpisodeGone
	}
	if !need {
		return IngestResult{}, errSkipped
	}
	ep, known, err := a.loadForExtract(epID)
	if err != nil {
		return IngestResult{}, err
	}
	reply, err := a.llm.Chat(ctx, buildExtractMessages(ep, known), ChatOptions{
		Purpose:  "extract",
		JSONMode: a.cfg.LLMJSONMode,
	})
	if err != nil {
		return IngestResult{}, a.failure(ctx, epID, "extract", err)
	}
	if !a.episodeExists(epID) {
		return IngestResult{}, errEpisodeGone
	}
	ex, err := parseExtraction(reply, ep, a.cfg.RequireQuotes)
	if err != nil {
		return IngestResult{}, a.failure(ctx, epID, "extract", err)
	}

	existing, candIDs, hasNew := a.conflictCandidates(ep.Scope, ex)
	var invalidate []string
	if len(existing) > 0 && hasNew {
		ids, err := a.detectConflicts(ctx, ex, existing)
		switch {
		case err == nil:
			invalidate = ids
		case ctx.Err() != nil:
			return IngestResult{}, fmt.Errorf("%w: conflict: %w", ErrLLM, ctx.Err())
		default:
			log.Printf("memory: conflict check for %s failed, skipped: %v", epID, err)
		}
		if !a.episodeExists(epID) {
			return IngestResult{}, errEpisodeGone
		}
	}

	vecs := a.embedNewNames(ctx, ep.Scope, ex)
	if err := ctx.Err(); err != nil {
		return IngestResult{}, fmt.Errorf("%w: apply: %w", ErrLLM, err)
	}
	res, err := a.applyExtraction(epID, ex, candIDs, invalidate, vecs)
	if err == nil {
		res.FactsRejected = ex.Rejected
	}
	return res, err
}

// failure marks the episode failed unless the context ended. Then the episode stays pending.
func (a *Agent) failure(ctx context.Context, epID, stage string, cause error) error {
	err := fmt.Errorf("%w: %s: %w", ErrLLM, stage, cause)
	if ctx.Err() != nil {
		return err
	}
	a.markFailed(epID, fmt.Errorf("%s: %s", stage, failureCode(cause)))
	return err
}

// failureCode is the short text kept in Episode.Error. Details go to the log only.
func failureCode(err error) string {
	var se *LLMStatusError
	if errors.As(err, &se) {
		return fmt.Sprintf("HTTP %d", se.Code)
	}
	return "error"
}

// markFailed sets the episode to failed, adds one attempt and commits.
func (a *Agent) markFailed(epID string, cause error) {
	msg := cutRunes(cause.Error(), 200)
	a.mu.Lock()
	defer a.mu.Unlock()
	stored, ok := a.g.episodes[epID]
	if !ok {
		return
	}
	if err := a.st.Writable(); err != nil {
		log.Printf("memory: cannot record failure of %s: %v", epID, err)
		return
	}
	ep := cloneEpisode(*stored)
	ep.Status = "failed"
	ep.Error = msg
	ep.Attempts++
	b := &writeBatch{g: a.g, st: a.st}
	if err := b.add(Op{T: OpEpisode, Episode: &ep}); err != nil {
		log.Printf("memory: record failure of %s: %v", epID, err)
		return
	}
	if err := a.st.Append(b.ops); err != nil {
		log.Printf("memory: record failure of %s: %v", epID, err)
	}
}

func (a *Agent) episodeExists(epID string) bool {
	a.mu.RLock()
	defer a.mu.RUnlock()
	_, ok := a.g.episodes[epID]
	return ok
}

// loadForExtract copies the episode and the known entities that the prompt lists.
func (a *Agent) loadForExtract(epID string) (Episode, []Entity, error) {
	a.mu.RLock()
	defer a.mu.RUnlock()
	stored, ok := a.g.episodes[epID]
	if !ok {
		return Episode{}, nil, errEpisodeGone
	}
	ep := cloneEpisode(*stored)
	return ep, a.knownEntitiesLocked(ep.Scope, ep.Text), nil
}

// knownEntitiesLocked returns up to 20 entities that share a token with text, best overlap first.
// The caller holds a read lock.
func (a *Agent) knownEntitiesLocked(scope, text string) []Entity {
	counts := map[string]int{}
	for _, t := range TokenizeNoStop(text) {
		for id := range a.g.entTokens[key(scope, t)] {
			counts[id]++
		}
	}
	ids := make([]string, 0, len(counts))
	for id := range counts {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool {
		if counts[ids[i]] != counts[ids[j]] {
			return counts[ids[i]] > counts[ids[j]]
		}
		return ids[i] < ids[j]
	})
	if len(ids) > 20 {
		ids = ids[:20]
	}
	out := make([]Entity, 0, len(ids))
	for _, id := range ids {
		if e, ok := a.g.entities[id]; ok {
			out = append(out, cloneEntity(*e))
		}
	}
	return out
}

// embedNewNames embeds the names of extracted entities that do not match by name.
// It returns nil on failure: the write goes on without vectors.
func (a *Agent) embedNewNames(ctx context.Context, scope string, ex Extraction) map[string][]float32 {
	if a.emb == nil || len(ex.Entities) == 0 {
		return nil
	}
	var norms, names []string
	a.mu.RLock()
	for _, e := range ex.Entities {
		n := Normalize(e.Name)
		if _, ok := a.g.byName[key(scope, n)]; ok {
			continue
		}
		norms = append(norms, n)
		names = append(names, e.Name)
	}
	a.mu.RUnlock()
	if len(names) == 0 {
		return nil
	}
	vecs, err := a.emb.Embed(ctx, names)
	if err != nil || len(vecs) != len(names) {
		log.Printf("memory: embed failed, continuing without vectors: %v", err)
		return nil
	}
	out := make(map[string][]float32, len(norms))
	for i, n := range norms {
		out[n] = vecs[i]
	}
	return out
}

// conflictCandidates returns the valid outgoing edges of the subjects of the new facts (spec 9.5).
// Edges that the new facts reinforce are left out. The bool says whether there is a new non-negating fact.
func (a *Agent) conflictCandidates(scope string, ex Extraction) ([]conflictOldFact, map[string]struct{}, bool) {
	a.mu.RLock()
	defer a.mu.RUnlock()
	hasNew := false
	newSPO := map[string]struct{}{}
	subjects := map[string]struct{}{}
	for _, f := range ex.Facts {
		if f.Negates {
			continue
		}
		hasNew = true
		sID := a.g.byName[key(scope, Normalize(f.Subject))]
		if sID == "" {
			continue
		}
		subjects[sID] = struct{}{}
		if oID := a.g.byName[key(scope, Normalize(f.Object))]; oID != "" {
			newSPO[key(scope, sID, f.Predicate, oID)] = struct{}{}
		}
	}
	if !hasNew {
		return nil, nil, false
	}
	sids := make([]string, 0, len(subjects))
	for id := range subjects {
		sids = append(sids, id)
	}
	sort.Strings(sids)
	var existing []conflictOldFact
	ids := map[string]struct{}{}
	for _, sID := range sids {
		var edges []*Edge
		for eid := range a.g.out[sID] {
			if ed := a.g.edges[eid]; ed != nil && ed.ValidTo == nil {
				edges = append(edges, ed)
			}
		}
		sort.Slice(edges, func(i, j int) bool {
			if !edges[i].ValidFrom.Equal(edges[j].ValidFrom) {
				return edges[i].ValidFrom.After(edges[j].ValidFrom)
			}
			return edges[i].ID < edges[j].ID
		})
		if len(edges) > 30 {
			edges = edges[:30]
		}
		for _, ed := range edges {
			if _, same := newSPO[key(scope, ed.Subject, ed.Predicate, ed.Object)]; same {
				continue
			}
			existing = append(existing, conflictOldFact{
				ID:        ed.ID,
				Subject:   a.nameLocked(ed.Subject),
				Predicate: ed.Predicate,
				Object:    a.nameLocked(ed.Object),
				ValidFrom: ed.ValidFrom.UTC().Format(time.RFC3339),
			})
			ids[ed.ID] = struct{}{}
		}
	}
	return existing, ids, true
}

func (a *Agent) nameLocked(id string) string {
	if e, ok := a.g.entities[id]; ok {
		return e.Name
	}
	return ""
}

// detectConflicts asks the LLM which existing facts the new facts supersede. No lock is held.
func (a *Agent) detectConflicts(ctx context.Context, ex Extraction, existing []conflictOldFact) ([]string, error) {
	var newFacts []conflictNewFact
	for _, f := range ex.Facts {
		if !f.Negates {
			newFacts = append(newFacts, conflictNewFact{Subject: f.Subject, Predicate: f.Predicate, Object: f.Object})
		}
	}
	msgs, err := buildConflictMessages(newFacts, existing)
	if err != nil {
		return nil, err
	}
	reply, err := a.llm.Chat(ctx, msgs, ChatOptions{Purpose: "conflict", JSONMode: a.cfg.LLMJSONMode})
	if err != nil {
		return nil, err
	}
	return parseConflict(reply)
}

// applyExtraction writes the result under the write lock. It checks the state again first (spec 13).
func (a *Agent) applyExtraction(epID string, ex Extraction, candIDs map[string]struct{}, invalidate []string, vecs map[string][]float32) (IngestResult, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if err := a.st.Writable(); err != nil {
		return IngestResult{}, err
	}
	g := a.g
	stored, ok := g.episodes[epID]
	if !ok {
		return IngestResult{}, errEpisodeGone
	}
	scope := stored.Scope
	now := a.now()
	b := &writeBatch{g: g, st: a.st}
	res := IngestResult{EpisodeID: epID, Status: "done"}

	var entList []string
	seen := map[string]bool{}
	addEp := func(id string) {
		if !seen[id] {
			seen[id] = true
			entList = append(entList, id)
		}
	}

	// Entities (spec 9.3).
	ids := map[string]string{} // normalised name -> entity ID
	for _, xe := range ex.Entities {
		norm := Normalize(xe.Name)
		id := g.byName[key(scope, norm)]
		if id == "" {
			if v := vecs[norm]; v != nil {
				id = a.nearestEntityLocked(scope, xe.Type, v)
			}
		}
		if id != "" {
			e := mergeEntity(g.entities[id], xe, norm, now)
			if err := b.add(Op{T: OpEntity, Entity: &e}); err != nil {
				return IngestResult{}, err
			}
			res.EntitiesMatched++
		} else {
			e := Entity{
				ID: g.NewID("ent"), Scope: scope, Name: xe.Name, NormName: norm,
				Type: xe.Type, Description: xe.Description,
				Vec: copyVec(vecs[norm]), CreatedAt: now, UpdatedAt: now,
			}
			if err := b.add(Op{T: OpEntity, Entity: &e}); err != nil {
				return IngestResult{}, err
			}
			res.EntitiesCreated++
			id = e.ID
		}
		ids[norm] = id
		addEp(id)
	}

	// Facts (spec 9.4).
	firstNew := map[string]string{}    // subject ID -> first edge created in this write
	earliest := map[string]time.Time{} // subject ID -> earliest valid_from of new non-negating facts
	for _, f := range ex.Facts {
		sID := ids[Normalize(f.Subject)]
		oID := ids[Normalize(f.Object)]
		if sID == "" || oID == "" {
			continue
		}
		spo := key(scope, sID, f.Predicate, oID)
		if f.Negates {
			eid, ok := g.spo[spo]
			if !ok {
				continue
			}
			e := cloneEdge(*g.edges[eid])
			t := f.ValidFrom
			e.ValidTo = &t
			e.InvalidReason = "negated"
			e.Sources = addSource(e.Sources, epID)
			if err := b.add(Op{T: OpEdge, Edge: &e}); err != nil {
				return IngestResult{}, err
			}
			res.FactsInvalidated++
			continue
		}
		if t, ok := earliest[sID]; !ok || f.ValidFrom.Before(t) {
			earliest[sID] = f.ValidFrom
		}
		if eid, ok := g.spo[spo]; ok {
			e := cloneEdge(*g.edges[eid])
			e.Sources = addSource(e.Sources, epID)
			if f.Importance > e.Importance {
				e.Importance = f.Importance
			}
			if err := b.add(Op{T: OpEdge, Edge: &e}); err != nil {
				return IngestResult{}, err
			}
			res.FactsReinforced++
			continue
		}
		e := Edge{
			ID: g.NewID("edg"), Scope: scope, Subject: sID, Predicate: f.Predicate, Object: oID,
			Importance: f.Importance, ValidFrom: f.ValidFrom, Sources: []string{epID},
			CreatedAt: now, LastAccessed: now,
		}
		if err := b.add(Op{T: OpEdge, Edge: &e}); err != nil {
			return IngestResult{}, err
		}
		res.FactsAdded++
		if _, ok := firstNew[sID]; !ok {
			firstNew[sID] = e.ID
		}
	}

	// Contradictions (spec 9.5 step 6). Only candidates still valid are changed.
	for _, id := range invalidate {
		if _, ok := candIDs[id]; !ok {
			continue
		}
		ed, ok := g.edges[id]
		if !ok || ed.ValidTo != nil {
			continue
		}
		to := ed.ValidFrom
		if t, ok := earliest[ed.Subject]; ok && t.After(to) {
			to = t
		}
		e := cloneEdge(*ed)
		e.ValidTo = &to
		e.InvalidReason = "superseded"
		e.InvalidatedBy = firstNew[ed.Subject]
		if err := b.add(Op{T: OpEdge, Edge: &e}); err != nil {
			return IngestResult{}, err
		}
		res.FactsInvalidated++
	}

	// Episode becomes done.
	epCopy := cloneEpisode(*stored)
	epCopy.Status = "done"
	epCopy.Error = ""
	epCopy.Entities = append([]string{}, entList...)
	epCopy.Descs = episodeDescs(ex, ids)
	if err := b.add(Op{T: OpEpisode, Episode: &epCopy}); err != nil {
		return IngestResult{}, err
	}
	if err := a.st.Append(b.ops); err != nil {
		return IngestResult{}, err
	}
	return res, nil
}

// nearestEntityLocked returns the entity of the scope with the highest similarity to v,
// if it is at least mergeThreshold. The caller holds the write lock.
func (a *Agent) nearestEntityLocked(scope, typ string, v []float32) string {
	ids := make([]string, 0, len(a.g.entities))
	for id, e := range a.g.entities {
		if e.Scope == scope && len(e.Vec) > 0 {
			ids = append(ids, id)
		}
	}
	sort.Strings(ids)
	best := ""
	bestSim := -1.0
	for _, id := range ids {
		e := a.g.entities[id]
		if !typesCompatible(typ, e.Type) {
			continue
		}
		if s := cosine(v, e.Vec); s > bestSim {
			bestSim = s
			best = id
		}
	}
	if bestSim >= mergeThreshold {
		return best
	}
	return ""
}

// mergeEntity returns the union update of an existing entity with an extracted one (spec 9.3).
func mergeEntity(old *Entity, xe ExtractedEntity, norm string, now time.Time) Entity {
	e := cloneEntity(*old)
	if Normalize(e.Name) != norm && !hasAliasNorm(e, norm) && len(e.Aliases) < 10 {
		e.Aliases = append(e.Aliases, xe.Name)
	}
	if (e.Type == "" || e.Type == "unknown") && xe.Type != "" {
		e.Type = xe.Type
	}
	e.Description = appendDescription(e.Description, xe.Description)
	e.UpdatedAt = now
	return e
}

// appendDescription adds d to cur with "; " unless d is empty or already in cur (spec 9.3).
func appendDescription(cur, d string) string {
	if d == "" || strings.Contains(cur, d) {
		return cur
	}
	if cur == "" {
		return cutRunes(d, maxDescRunes)
	}
	return cutRunes(cur+"; "+d, maxDescRunes)
}

func hasAliasNorm(e Entity, norm string) bool {
	for _, a := range e.Aliases {
		if Normalize(a) == norm {
			return true
		}
	}
	return false
}

func typesCompatible(a, b string) bool {
	return a == b || a == "unknown" || b == "unknown"
}

// cosine returns the cosine similarity, or 0 for vectors of different length or zero norm.
func cosine(a, b []float32) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

// addSource appends id to sources unless it is already there.
func addSource(sources []string, id string) []string {
	for _, s := range sources {
		if s == id {
			return sources
		}
	}
	return append(sources, id)
}

// episodeDescs records the description each extracted entity got from this episode.
func episodeDescs(ex Extraction, ids map[string]string) map[string]string {
	out := map[string]string{}
	for _, xe := range ex.Entities {
		if id := ids[Normalize(xe.Name)]; id != "" && xe.Description != "" {
			out[id] = xe.Description
		}
	}
	return out
}

// descOps sets each touched entity's description to the one its remaining episodes give (spec 12).
// The caller holds the write lock and has already applied the episode deletes to the graph.
func (a *Agent) descOps(b *writeBatch, touched map[string]struct{}) error {
	contrib := map[string][]*Episode{}
	for _, ep := range a.g.episodes {
		for id := range ep.Descs {
			if _, ok := touched[id]; ok {
				contrib[id] = append(contrib[id], ep)
			}
		}
	}
	for _, id := range sortedKeys(touched) {
		e, ok := a.g.entities[id]
		if !ok {
			continue
		}
		eps := contrib[id]
		sort.Slice(eps, func(i, j int) bool {
			if !eps[i].CreatedAt.Equal(eps[j].CreatedAt) {
				return eps[i].CreatedAt.Before(eps[j].CreatedAt)
			}
			return eps[i].ID < eps[j].ID
		})
		desc := ""
		for _, ep := range eps {
			desc = appendDescription(desc, ep.Descs[id])
		}
		if desc == e.Description {
			continue
		}
		ne := cloneEntity(*e)
		ne.Description = desc
		if err := b.add(Op{T: OpEntity, Entity: &ne}); err != nil {
			return err
		}
	}
	return nil
}

func copyVec(v []float32) []float32 {
	if v == nil {
		return nil
	}
	out := make([]float32, len(v))
	copy(out, v)
	return out
}
