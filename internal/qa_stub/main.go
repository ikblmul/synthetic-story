// Command qa_stub is a fake OpenAI-compatible server for end-to-end QA. It holds no secrets and makes no network calls.
package main

import (
	"encoding/json"
	"flag"
	"io"
	"log"
	"net/http"
	"regexp"
	"strings"
)

type msg struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatReq struct {
	Messages []msg `json:"messages"`
}

type conflictIn struct {
	NewFacts []struct {
		Subject   string `json:"subject"`
		Predicate string `json:"predicate"`
		Object    string `json:"object"`
	} `json:"new_facts"`
	Existing []struct {
		ID        string `json:"id"`
		Subject   string `json:"subject"`
		Predicate string `json:"predicate"`
		Object    string `json:"object"`
	} `json:"existing_facts"`
}

// Lines of the form "S | P | O" become facts.
var tripleRe = regexp.MustCompile(`(?m)^\s*([^|\n]+?)\s*\|\s*([^|\n]+?)\s*\|\s*([^|\n]+?)\s*$`)

func between(s, a, b string) string {
	i := strings.Index(s, a)
	j := strings.Index(s, b)
	if i < 0 || j < 0 || j < i {
		return s
	}
	return s[i+len(a) : j]
}

func reply(w http.ResponseWriter, content string) {
	w.Header().Set("Content-Type", "application/json")
	b, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"message": map[string]string{"role": "assistant", "content": content}}}})
	_, _ = w.Write(b)
}

func extract(text string) string {
	type ent struct {
		Name string `json:"name"`
		Type string `json:"type"`
	}
	type fact struct {
		Subject    string  `json:"subject"`
		Predicate  string  `json:"predicate"`
		Object     string  `json:"object"`
		Importance float64 `json:"importance"`
		ValidFrom  string  `json:"valid_from"`
		Negates    bool    `json:"negates"`
	}
	var ents []ent
	var facts []fact
	seen := map[string]bool{}
	for _, m := range tripleRe.FindAllStringSubmatch(text, -1) {
		for _, n := range []string{m[1], m[3]} {
			if !seen[n] {
				seen[n] = true
				ents = append(ents, ent{Name: n, Type: "unknown"})
			}
		}
		facts = append(facts, fact{Subject: m[1], Predicate: m[2], Object: m[3], Importance: 0.7})
	}
	b, _ := json.Marshal(map[string]any{"entities": ents, "facts": facts})
	return string(b)
}

func handle(w http.ResponseWriter, r *http.Request) {
	if !strings.HasSuffix(r.URL.Path, "/chat/completions") {
		http.NotFound(w, r)
		return
	}
	body, _ := io.ReadAll(r.Body)
	var req chatReq
	if err := json.Unmarshal(body, &req); err != nil || len(req.Messages) == 0 {
		http.Error(w, `{"error":"bad request"}`, http.StatusBadRequest)
		return
	}
	system, user := "", ""
	for _, m := range req.Messages {
		if m.Role == "system" {
			system += m.Content
		} else {
			user += m.Content + "\n"
		}
	}
	last := req.Messages[len(req.Messages)-1].Content
	switch {
	case strings.Contains(system, "extract durable facts"):
		text := between(user, "<<<TEXT", "TEXT>>>")
		if strings.Contains(text, "FAIL_LLM") {
			http.Error(w, `{"error":"forced failure"}`, http.StatusBadRequest)
			return
		}
		if strings.Contains(text, "NO_JSON") {
			reply(w, "sorry, I cannot help with that")
			return
		}
		reply(w, extract(text))
	case strings.Contains(system, "contradictions"):
		var in conflictIn
		ids := []string{}
		if err := json.Unmarshal([]byte(last), &in); err == nil {
			for _, nf := range in.NewFacts {
				for _, ex := range in.Existing {
					if strings.EqualFold(ex.Subject, nf.Subject) && ex.Predicate == nf.Predicate && !strings.EqualFold(ex.Object, nf.Object) {
						ids = append(ids, ex.ID)
					}
				}
			}
		}
		b, _ := json.Marshal(map[string][]string{"invalidate": ids})
		reply(w, string(b))
	case strings.Contains(system, "You answer questions"):
		reply(w, "stub answer")
	default:
		http.NotFound(w, r)
	}
}

func main() {
	addr := flag.String("addr", "127.0.0.1:18081", "listen address")
	flag.Parse()
	http.HandleFunc("/", handle)
	log.Printf("qa_stub listening on %s", *addr)
	log.Fatal(http.ListenAndServe(*addr, nil))
}
