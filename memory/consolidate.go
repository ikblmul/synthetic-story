package memory

import (
	"context"
	"errors"
	"fmt"
	"log"
	"sort"
	"time"
)

const (
	staleImportance     = 0.3
	maxRetryAttempts    = 3
	consolidateDayLimit = 24 * time.Hour
)

var errAgentClosed = errors.New("agent closed")

// consolidationLoop runs Consolidate every period until Close. Spec 11.
func (a *Agent) consolidationLoop(every time.Duration) {
	defer a.loopWG.Done()
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		select {
		case <-a.loopStop:
			return
		case <-t.C:
			if _, err := a.Consolidate(a.ctx); err != nil && !errors.Is(err, ErrInvalid) {
				log.Printf("memory: consolidation: %v", err)
			}
		}
	}
}

// Consolidate runs the six steps of spec 11. Only one run at a time; a second call gives ErrInvalid.
func (a *Agent) Consolidate(ctx context.Context) (ConsolidateReport, error) {
	if !a.consolMu.TryLock() {
		return ConsolidateReport{}, fmt.Errorf("%w: %w: consolidation already running", ErrConflict, ErrInvalid)
	}
	defer a.consolMu.Unlock()
	var rep ConsolidateReport
	steps := []func(*ConsolidateReport) error{
		a.requeueStep, a.archiveStep, a.staleStep, a.pruneHistoryStep, a.orphanStep, a.checkpointStep,
	}
	for _, step := range steps {
		if err := ctx.Err(); err != nil {
			return rep, fmt.Errorf("consolidate: %w", err)
		}
		if err := step(&rep); err != nil {
			return rep, fmt.Errorf("consolidate: %w", err)
		}
	}
	return rep, nil
}

// enqueueIfRoom puts an episode in the async queue without blocking. It reports false if
// the episode is already queued or the queue is full.
func (a *Agent) enqueueIfRoom(id string) (bool, error) {
	a.qmu.Lock()
	defer a.qmu.Unlock()
	if a.closed {
		return false, errAgentClosed
	}
	if _, dup := a.queued[id]; dup {
		return false, nil
	}
	select {
	case a.queue <- id:
		a.queued[id] = struct{}{}
		return true, nil
	default:
		return false, nil
	}
}

// needsWork reports whether an episode waits for extraction (pending, or failed with fewer than maxRetryAttempts
// attempts) or for its conflict check.
func needsWork(ep *Episode) bool {
	return ep.Status == "pending" || (ep.Status == "failed" && ep.Attempts < maxRetryAttempts) || checkDue(ep)
}

// requeueStep is step 1: pending episodes, failed ones with fewer than 3 attempts, and done ones whose conflict check
// failed go to the queue.
func (a *Agent) requeueStep(rep *ConsolidateReport) error {
	a.mu.RLock()
	defer a.mu.RUnlock()
	var ids []string
	for id, ep := range a.g.episodes {
		if needsWork(ep) && !a.isInFlight(id) {
			ids = append(ids, id)
		}
	}
	sort.Strings(ids)
	for _, id := range ids {
		ok, err := a.enqueueIfRoom(id)
		if err != nil {
			return err
		}
		if ok {
			rep.EpisodesRequeued++
		}
	}
	return nil
}

// archiveStep is step 2: when more episodes keep their text than MaxEpisodes, the oldest done ones lose it.
func (a *Agent) archiveStep(rep *ConsolidateReport) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if err := a.st.Writable(); err != nil {
		return err
	}
	limit := a.cfg.MaxEpisodes
	if limit <= 0 {
		return nil
	}
	var live []*Episode
	for _, ep := range a.g.episodes {
		if !ep.Archived {
			live = append(live, ep)
		}
	}
	excess := len(live) - limit
	if excess <= 0 {
		return nil
	}
	sort.Slice(live, func(i, j int) bool {
		if !live[i].Time.Equal(live[j].Time) {
			return live[i].Time.Before(live[j].Time)
		}
		return live[i].ID < live[j].ID
	})
	b := &writeBatch{g: a.g, st: a.st}
	for _, ep := range live {
		if excess == 0 {
			break
		}
		if ep.Status != "done" {
			continue
		}
		cp := cloneEpisode(*ep)
		cp.Text = ""
		cp.Archived = true
		if err := b.add(Op{T: OpEpisode, Episode: &cp}); err != nil {
			return err
		}
		excess--
		rep.EpisodesArchived++
	}
	return a.st.Append(b.ops)
}

// staleStep is step 3: unused, unimportant, old valid edges become invalid with reason "stale".
func (a *Agent) staleStep(rep *ConsolidateReport) error {
	if a.cfg.StaleDays <= 0 {
		return nil
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if err := a.st.Writable(); err != nil {
		return err
	}
	now := a.now()
	maxAge := time.Duration(a.cfg.StaleDays) * consolidateDayLimit
	b := &writeBatch{g: a.g, st: a.st}
	for _, id := range sortedKeys(a.g.edges) {
		ed := a.g.edges[id]
		if ed.ValidTo != nil || ed.AccessCount != 0 || ed.Importance >= staleImportance || now.Sub(ed.CreatedAt) <= maxAge {
			continue
		}
		e := cloneEdge(*ed)
		at := now
		e.ValidTo = &at
		e.InvalidReason = "stale"
		if err := b.add(Op{T: OpEdge, Edge: &e}); err != nil {
			return err
		}
		rep.EdgesInvalidatedStale++
	}
	return a.st.Append(b.ops)
}

// pruneHistoryStep is step 4: invalid edges older than HistoryTTLDays (by ValidTo) are deleted.
func (a *Agent) pruneHistoryStep(rep *ConsolidateReport) error {
	if a.cfg.HistoryTTLDays <= 0 {
		return nil
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if err := a.st.Writable(); err != nil {
		return err
	}
	now := a.now()
	ttl := time.Duration(a.cfg.HistoryTTLDays) * consolidateDayLimit
	b := &writeBatch{g: a.g, st: a.st}
	for _, id := range sortedKeys(a.g.edges) {
		ed := a.g.edges[id]
		if ed.ValidTo == nil || now.Sub(*ed.ValidTo) <= ttl {
			continue
		}
		if err := b.add(Op{T: OpDelEdge, ID: id}); err != nil {
			return err
		}
		rep.EdgesPruned++
	}
	return a.st.Append(b.ops)
}

// orphanStep is step 5: entities with no edges and in no episode are deleted.
func (a *Agent) orphanStep(rep *ConsolidateReport) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if err := a.st.Writable(); err != nil {
		return err
	}
	b := &writeBatch{g: a.g, st: a.st}
	for _, id := range sortedKeys(a.g.entities) {
		if len(a.g.out[id]) > 0 || len(a.g.in[id]) > 0 || len(a.g.entEpisodes[id]) > 0 {
			continue
		}
		if err := b.add(Op{T: OpDelEntity, ID: id}); err != nil {
			return err
		}
		rep.EntitiesPruned++
	}
	return a.st.Append(b.ops)
}

// checkpointStep is step 6: move the WAL into goagent.db so the run is on disk.
func (a *Agent) checkpointStep(rep *ConsolidateReport) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if err := a.st.Writable(); err != nil {
		return err
	}
	return a.st.Checkpoint()
}
