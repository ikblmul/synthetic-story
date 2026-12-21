package memory

import (
	"fmt"
	"sort"
	"strconv"
	"strings"
)

type set = map[string]struct{}
type index = map[string]set

// Graph is the in-memory state. It is not safe for concurrent use; the caller holds the lock.
type Graph struct {
	nextID      int64
	entities    map[string]*Entity
	episodes    map[string]*Episode
	edges       map[string]*Edge
	out         index             // entity ID -> edge IDs where it is subject
	in          index             // entity ID -> edge IDs where it is object
	byName      map[string]string // scope\x00normName or alias -> entity ID
	entTokens   index             // scope\x00token -> entity IDs
	epiTokens   index             // scope\x00token -> episode IDs
	entEpisodes index             // entity ID -> episode IDs
	epiEdges    index             // episode ID -> edge IDs that list it in Sources
	spo         map[string]string // scope\x00s\x00p\x00o -> valid edge ID
}

// NewGraph returns an empty graph.
func NewGraph() *Graph {
	return &Graph{
		entities:    map[string]*Entity{},
		episodes:    map[string]*Episode{},
		edges:       map[string]*Edge{},
		out:         index{},
		in:          index{},
		byName:      map[string]string{},
		entTokens:   index{},
		epiTokens:   index{},
		entEpisodes: index{},
		epiEdges:    index{},
		spo:         map[string]string{},
	}
}

// NewID returns the next ID for a kind: "ent", "epi" or "edg".
func (g *Graph) NewID(prefix string) string {
	g.nextID++
	return prefix + "_" + strconv.FormatInt(g.nextID, 10)
}

// bumpID raises the counter to the number in id when that number is higher.
func (g *Graph) bumpID(id string) {
	i := strings.LastIndexByte(id, '_')
	if i < 0 {
		return
	}
	n, err := strconv.ParseInt(id[i+1:], 10, 64)
	if err == nil && n > g.nextID {
		g.nextID = n
	}
}

func key(parts ...string) string { return strings.Join(parts, "\x00") }

func addTo(ix index, k, v string) {
	s := ix[k]
	if s == nil {
		s = set{}
		ix[k] = s
	}
	s[v] = struct{}{}
}

func delFrom(ix index, k, v string) {
	s, ok := ix[k]
	if !ok {
		return
	}
	delete(s, v)
	if len(s) == 0 {
		delete(ix, k)
	}
}

func (g *Graph) indexEntity(e *Entity, on bool) {
	nameKeys := []string{}
	toks := Tokenize(e.Name)
	if n := Normalize(e.Name); n != "" {
		nameKeys = append(nameKeys, key(e.Scope, n))
	}
	for _, a := range e.Aliases {
		if n := Normalize(a); n != "" {
			nameKeys = append(nameKeys, key(e.Scope, n))
		}
		toks = append(toks, Tokenize(a)...)
	}
	for _, k := range nameKeys {
		if on {
			if _, taken := g.byName[k]; !taken {
				g.byName[k] = e.ID
			}
		} else if g.byName[k] == e.ID {
			delete(g.byName, k)
		}
	}
	for _, t := range toks {
		if on {
			addTo(g.entTokens, key(e.Scope, t), e.ID)
		} else {
			delFrom(g.entTokens, key(e.Scope, t), e.ID)
		}
	}
}

func (g *Graph) indexEpisode(ep *Episode, on bool) {
	for _, t := range TokenizeNoStop(ep.Text) {
		if on {
			addTo(g.epiTokens, key(ep.Scope, t), ep.ID)
		} else {
			delFrom(g.epiTokens, key(ep.Scope, t), ep.ID)
		}
	}
	for _, eid := range ep.Entities {
		if on {
			addTo(g.entEpisodes, eid, ep.ID)
		} else {
			delFrom(g.entEpisodes, eid, ep.ID)
		}
	}
}

func (g *Graph) indexEdge(ed *Edge, on bool) {
	sk := key(ed.Scope, ed.Subject, ed.Predicate, ed.Object)
	for _, src := range ed.Sources {
		if on {
			addTo(g.epiEdges, src, ed.ID)
		} else {
			delFrom(g.epiEdges, src, ed.ID)
		}
	}
	if on {
		addTo(g.out, ed.Subject, ed.ID)
		addTo(g.in, ed.Object, ed.ID)
		if ed.ValidTo == nil {
			g.spo[sk] = ed.ID
		}
		return
	}
	delFrom(g.out, ed.Subject, ed.ID)
	delFrom(g.in, ed.Object, ed.ID)
	if g.spo[sk] == ed.ID {
		delete(g.spo, sk)
	}
}

func (g *Graph) removeEntity(id string) {
	e, ok := g.entities[id]
	if !ok {
		return
	}
	g.indexEntity(e, false)
	delete(g.entities, id)
	delete(g.entEpisodes, id)
	delete(g.out, id)
	delete(g.in, id)
}

func (g *Graph) removeEpisode(id string) {
	ep, ok := g.episodes[id]
	if !ok {
		return
	}
	g.indexEpisode(ep, false)
	delete(g.episodes, id)
	delete(g.epiEdges, id)
}

func (g *Graph) removeEdge(id string) {
	ed, ok := g.edges[id]
	if !ok {
		return
	}
	g.indexEdge(ed, false)
	delete(g.edges, id)
}

func (g *Graph) removeScope(scope string) {
	for id, e := range g.edges {
		if e.Scope == scope {
			g.removeEdge(id)
		}
	}
	for id, ep := range g.episodes {
		if ep.Scope == scope {
			g.removeEpisode(id)
		}
	}
	for id, e := range g.entities {
		if e.Scope == scope {
			g.removeEntity(id)
		}
	}
}

// apply is the only way to change the graph. Live writes and the store load both call it.
// It copies the payload, so the caller keeps its own values.
func (g *Graph) apply(op Op) error {
	switch op.T {
	case OpEntity:
		if op.Entity == nil || op.Entity.ID == "" {
			return fmt.Errorf("%w: entity op needs an entity with an ID", ErrInvalid)
		}
		e := cloneEntity(*op.Entity)
		if old, ok := g.entities[e.ID]; ok {
			g.indexEntity(old, false)
		}
		g.entities[e.ID] = &e
		g.indexEntity(&e, true)
		g.bumpID(e.ID)
	case OpEpisode:
		if op.Episode == nil || op.Episode.ID == "" {
			return fmt.Errorf("%w: episode op needs an episode with an ID", ErrInvalid)
		}
		ep := cloneEpisode(*op.Episode)
		if old, ok := g.episodes[ep.ID]; ok {
			g.indexEpisode(old, false)
		}
		g.episodes[ep.ID] = &ep
		g.indexEpisode(&ep, true)
		g.bumpID(ep.ID)
	case OpEdge:
		if op.Edge == nil || op.Edge.ID == "" {
			return fmt.Errorf("%w: edge op needs an edge with an ID", ErrInvalid)
		}
		ed := cloneEdge(*op.Edge)
		if old, ok := g.edges[ed.ID]; ok {
			g.indexEdge(old, false)
		}
		g.edges[ed.ID] = &ed
		g.indexEdge(&ed, true)
		g.bumpID(ed.ID)
	case OpDelEntity:
		g.removeEntity(op.ID)
	case OpDelEpisode:
		g.removeEpisode(op.ID)
	case OpDelEdge:
		g.removeEdge(op.ID)
	case OpTouch:
		if op.At == nil {
			return fmt.Errorf("%w: touch op needs a time", ErrInvalid)
		}
		for _, id := range op.IDs {
			if ed, ok := g.edges[id]; ok {
				ed.LastAccessed = *op.At
				ed.AccessCount++
			}
		}
	case OpDelScope:
		g.removeScope(op.Scope)
	default:
		return fmt.Errorf("%w: unknown op %q", ErrInvalid, op.T)
	}
	return nil
}

// PendingEpisodes returns the IDs of episodes with status pending, sorted.
func (g *Graph) PendingEpisodes() []string {
	var ids []string
	for id, ep := range g.episodes {
		if ep.Status == "pending" {
			ids = append(ids, id)
		}
	}
	sort.Strings(ids)
	return ids
}

func cloneStrings(s []string) []string {
	if s == nil {
		return nil
	}
	out := make([]string, len(s))
	copy(out, s)
	return out
}

func cloneEntity(e Entity) Entity {
	e.Aliases = cloneStrings(e.Aliases)
	if e.Vec != nil {
		v := make([]float32, len(e.Vec))
		copy(v, e.Vec)
		e.Vec = v
	}
	return e
}

func cloneEpisode(ep Episode) Episode {
	ep.Entities = cloneStrings(ep.Entities)
	if ep.Descs != nil {
		d := make(map[string]string, len(ep.Descs))
		for k, v := range ep.Descs {
			d[k] = v
		}
		ep.Descs = d
	}
	if ep.Metadata != nil {
		m := make(map[string]string, len(ep.Metadata))
		for k, v := range ep.Metadata {
			m[k] = v
		}
		ep.Metadata = m
	}
	return ep
}

func cloneEdge(ed Edge) Edge {
	ed.Sources = cloneStrings(ed.Sources)
	if ed.ValidTo != nil {
		t := *ed.ValidTo
		ed.ValidTo = &t
	}
	return ed
}
