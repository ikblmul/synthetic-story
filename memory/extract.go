package memory

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"
	"unicode/utf8"
)

const (
	maxExtractEntities = 100
	maxExtractFacts    = 50
	maxNameRunes       = 200
	maxPredicateRunes  = 64
	maxDescRunes       = 500
	defaultImportance  = 0.5
)

// ExtractedEntity is a cleaned entity from an extraction reply.
type ExtractedEntity struct {
	Name, Type, Description string
}

// ExtractedFact is a cleaned fact from an extraction reply.
type ExtractedFact struct {
	Subject, Predicate, Object string
	Importance                 float64
	ValidFrom                  time.Time
	Negates                    bool
}

// Extraction is the cleaned result of one extract call.
type Extraction struct {
	Entities []ExtractedEntity
	Facts    []ExtractedFact
	Rejected int // facts dropped because the text does not hold their quote
}

type rawFact struct {
	Subject    string          `json:"subject"`
	Predicate  string          `json:"predicate"`
	Object     string          `json:"object"`
	Importance json.RawMessage `json:"importance"`
	ValidFrom  json.RawMessage `json:"valid_from"`
	Negates    json.RawMessage `json:"negates"`
	Quote      json.RawMessage `json:"quote"`
}

type rawExtraction struct {
	Entities []struct {
		Name        string `json:"name"`
		Type        string `json:"type"`
		Description string `json:"description"`
	} `json:"entities"`
	Facts []rawFact `json:"facts"`
}

// jsonObject returns the text from the first '{' to the last '}'.
func jsonObject(reply string) (string, error) {
	i := strings.IndexByte(reply, '{')
	j := strings.LastIndexByte(reply, '}')
	if i < 0 || j < i {
		return "", errors.New("no JSON object in reply")
	}
	return reply[i : j+1], nil
}

// quoted reports whether text holds the quote of a fact. Case, punctuation and spacing do not count, but the words
// must be whole and in order. given is false when the reply has no usable quote.
func quoted(raw json.RawMessage, text string) (given, found bool) {
	var q string
	if json.Unmarshal(raw, &q) != nil {
		return false, false
	}
	if q = Normalize(q); q == "" {
		return false, false
	}
	return true, strings.Contains(" "+Normalize(text)+" ", " "+q+" ")
}

// parseExtraction parses and cleans an extract reply for ep. The time of ep is the fallback valid_from. A fact whose
// quote is not in the text of ep is dropped. With requireQuotes, so is a fact with no quote.
func parseExtraction(reply string, ep Episode, requireQuotes bool) (Extraction, error) {
	obj, err := jsonObject(reply)
	if err != nil {
		return Extraction{}, err
	}
	var raw rawExtraction
	if err := json.Unmarshal([]byte(obj), &raw); err != nil {
		return Extraction{}, fmt.Errorf("decode extraction: %w", err)
	}

	var facts []ExtractedFact
	rejected := 0
	for _, f := range raw.Facts {
		subj := cutRunes(strings.TrimSpace(f.Subject), maxNameRunes)
		obj := cutRunes(strings.TrimSpace(f.Object), maxNameRunes)
		pred := predicateName(f.Predicate)
		if subj == "" || obj == "" || pred == "" {
			continue
		}
		sn, on := Normalize(subj), Normalize(obj)
		if sn == "" || on == "" || sn == on {
			continue
		}
		if given, found := quoted(f.Quote, ep.Text); given && !found || !given && requireQuotes {
			rejected++
			continue
		}
		vf := ep.Time
		var s string
		if json.Unmarshal(f.ValidFrom, &s) == nil {
			if t, err := time.Parse(time.RFC3339, strings.TrimSpace(s)); err == nil {
				vf = t
			}
		}
		var negates bool
		_ = json.Unmarshal(f.Negates, &negates)
		facts = append(facts, ExtractedFact{
			Subject: subj, Predicate: pred, Object: obj,
			Importance: parseImportance(f.Importance),
			ValidFrom:  vf, Negates: negates,
		})
		if len(facts) == maxExtractFacts {
			break
		}
	}

	var ents []ExtractedEntity
	idx := map[string]int{} // normalised name -> position in ents
	addEnt := func(name, typ, desc string) {
		name = cutRunes(strings.TrimSpace(name), maxNameRunes)
		norm := Normalize(name)
		if norm == "" {
			return
		}
		if _, ok := idx[norm]; ok {
			return
		}
		typ = strings.TrimSpace(typ)
		if typ == "" {
			typ = "unknown"
		}
		idx[norm] = len(ents)
		ents = append(ents, ExtractedEntity{
			Name: name, Type: typ,
			Description: cutRunes(strings.TrimSpace(desc), maxDescRunes),
		})
	}
	for _, e := range raw.Entities {
		addEnt(e.Name, e.Type, e.Description)
	}
	for _, f := range facts {
		addEnt(f.Subject, "unknown", "")
		addEnt(f.Object, "unknown", "")
	}
	if len(ents) > maxExtractEntities {
		ents = ents[:maxExtractEntities]
		kept := facts[:0]
		for _, f := range facts {
			sp, sok := idx[Normalize(f.Subject)]
			op, ook := idx[Normalize(f.Object)]
			if sok && ook && sp < maxExtractEntities && op < maxExtractEntities {
				kept = append(kept, f)
			}
		}
		facts = kept
	}
	return Extraction{Entities: ents, Facts: facts, Rejected: rejected}, nil
}

// parseImportance clamps the value to 0..1. Missing or invalid means 0.5.
func parseImportance(raw json.RawMessage) float64 {
	if len(raw) == 0 || string(raw) == "null" {
		return defaultImportance
	}
	var f float64
	if err := json.Unmarshal(raw, &f); err != nil {
		return defaultImportance
	}
	if f < 0 {
		return 0
	}
	if f > 1 {
		return 1
	}
	return f
}

// predicateName normalises a predicate and joins its words with '_'. It is cut to 64 runes.
func predicateName(p string) string {
	return cutRunes(strings.Join(strings.Fields(Normalize(p)), "_"), maxPredicateRunes)
}

func cutRunes(s string, n int) string {
	if utf8.RuneCountInString(s) <= n {
		return s
	}
	return string([]rune(s)[:n])
}

// parseConflict returns the IDs named in an invalidate reply.
func parseConflict(reply string) ([]string, error) {
	obj, err := jsonObject(reply)
	if err != nil {
		return nil, err
	}
	var out struct {
		Invalidate []string `json:"invalidate"`
	}
	if err := json.Unmarshal([]byte(obj), &out); err != nil {
		return nil, fmt.Errorf("decode conflict reply: %w", err)
	}
	var ids []string
	for _, id := range out.Invalidate {
		if id = strings.TrimSpace(id); id != "" {
			ids = append(ids, id)
		}
	}
	return ids, nil
}
