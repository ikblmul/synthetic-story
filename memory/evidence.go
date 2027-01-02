package memory

import (
	"context"
	"log"
	"sort"
	"strings"
	"time"
)

// conflictDue starts the Error of a done episode whose conflict check failed. Consolidation runs the check again.
const conflictDue = "conflict check: "

// maxConflictAttempts is how often a failed conflict check runs again. An LLM can be down for an hour or more.
const maxConflictAttempts = 20

func checkDue(ep *Episode) bool {
	return ep.Status == "done" && strings.HasPrefix(ep.Error, conflictDue) && ep.Attempts < maxConflictAttempts
}

// evidence is who said a fact, and when it was last said.
type evidence struct {
	said   time.Time
	person bool // false: only the assistant said it
}

func episodeEvidence(ep *Episode) evidence {
	return evidence{said: ep.Time, person: ep.Role != "assistant"}
}

// evidenceLocked reads the evidence of an edge from its episodes. An edge with no episode left counts as said by the
// person when it became valid. The caller holds the lock.
func (a *Agent) evidenceLocked(e *Edge) evidence {
	out := evidence{}
	found := false
	for _, id := range e.Sources {
		ep := a.g.episodes[id]
		if ep == nil {
			continue
		}
		ev := episodeEvidence(ep)
		// The last word of the person counts, and that of the assistant only when the person said nothing.
		if !found || ev.person && !out.person || ev.person == out.person && ev.said.After(out.said) {
			out = ev
		}
		found = true
	}
	if !found {
		return evidence{said: e.ValidFrom, person: true}
	}
	return out
}

// ends reports whether a statement may end a fact that contradicts it. The assistant can't end what the person said,
// and a statement can't end a fact that was said after it. When neither ends the other, both stay and both show.
func (by evidence) ends(old evidence) bool {
	return (by.person || !old.person) && !old.said.After(by.said)
}

// endFact ends an edge because of a fact that replaces it. by can be "". The caller holds the write lock.
func (a *Agent) endFact(b *writeBatch, id string, at time.Time, by string) error {
	e := cloneEdge(*a.g.edges[id])
	if at.Before(e.ValidFrom) {
		at = e.ValidFrom
	}
	e.ValidTo = &at
	e.InvalidReason = "superseded"
	e.InvalidatedBy = by
	return b.add(Op{T: OpEdge, Edge: &e})
}

// settle applies one conflict: fresh are the valid edges that the episode gave, and oldID is an edge that the LLM found
// in conflict with them. It ends the side with the weaker evidence, or none. It reports whether it ended a fact.
// The caller holds the write lock.
func (a *Agent) settle(b *writeBatch, ep *Episode, fresh []string, oldID string) (bool, error) {
	old := a.g.edges[oldID]
	if old == nil || old.ValidTo != nil {
		return false, nil
	}
	// The LLM names only the old fact. Its rival is the fresh fact with the same predicate, or the only one there is.
	var same, all []string
	var earliest time.Time
	for _, id := range fresh {
		e := a.g.edges[id]
		if e == nil || e.ValidTo != nil || e.Subject != old.Subject || id == oldID {
			continue
		}
		all = append(all, id)
		if e.Predicate == old.Predicate {
			same = append(same, id)
		}
		if earliest.IsZero() || e.ValidFrom.Before(earliest) {
			earliest = e.ValidFrom
		}
	}
	by, was := episodeEvidence(ep), a.evidenceLocked(old)
	if by.ends(was) {
		first := ""
		if len(all) > 0 {
			first = all[0]
		}
		return true, a.endFact(b, oldID, earliest, first)
	}
	rivals := same
	if len(rivals) == 0 && len(all) == 1 {
		rivals = all
	}
	ended := false
	for _, id := range rivals {
		if was.ends(a.evidenceLocked(a.g.edges[id])) {
			if err := a.endFact(b, id, old.ValidFrom, oldID); err != nil {
				return ended, err
			}
			ended = true
		}
	}
	return ended, nil
}

// recheck runs the conflict check of a done episode again. The caller holds the claim.
func (a *Agent) recheck(ctx context.Context, epID string) error {
	a.mu.RLock()
	stored, ok := a.g.episodes[epID]
	if !ok {
		a.mu.RUnlock()
		return errEpisodeGone
	}
	scope := stored.Scope
	var ex Extraction
	var fresh []string
	for id := range a.g.epiEdges[epID] {
		if e := a.g.edges[id]; e != nil && e.ValidTo == nil {
			fresh = append(fresh, id)
		}
	}
	sort.Strings(fresh)
	for _, id := range fresh {
		e := a.g.edges[id]
		ex.Facts = append(ex.Facts, ExtractedFact{Subject: a.nameLocked(e.Subject), Predicate: e.Predicate, Object: a.nameLocked(e.Object), ValidFrom: e.ValidFrom})
	}
	a.mu.RUnlock()

	existing, _, _ := a.conflictCandidates(scope, ex)
	var ids []string
	var failed error
	if len(existing) > 0 {
		if ids, failed = a.detectConflicts(ctx, ex, existing); failed != nil && ctx.Err() != nil {
			return ctx.Err() // it stays due
		}
	}
	given := map[string]bool{}
	for _, c := range existing {
		given[c.ID] = true
	}

	a.mu.Lock()
	defer a.mu.Unlock()
	if err := a.st.Writable(); err != nil {
		return err
	}
	if stored, ok = a.g.episodes[epID]; !ok {
		return errEpisodeGone
	}
	b := &writeBatch{g: a.g, st: a.st}
	ep := cloneEpisode(*stored)
	if failed != nil {
		log.Printf("memory: conflict check for %s failed again: %v", epID, failed)
		ep.Attempts++
	} else {
		ep.Error = ""
		for _, id := range ids {
			if given[id] {
				if _, err := a.settle(b, &ep, fresh, id); err != nil {
					return err
				}
			}
		}
	}
	if err := b.add(Op{T: OpEpisode, Episode: &ep}); err != nil {
		return err
	}
	return a.st.Append(b.ops)
}
