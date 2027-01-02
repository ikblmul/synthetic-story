# synthetic-story

**A long-term memory service for LLM agents. It stores what users say as a temporal knowledge graph, in pure Go and one SQLite file.**

synthetic-story turns text into a graph of entities, facts and source episodes. It answers questions from that graph with any OpenAI-compatible LLM. You can run it as an HTTP server (`goagentd`) or import it as a Go package.

```
go install github.com/ikblmul/synthetic-story/cmd/goagentd@latest
```

## Contents

- [Why](#why)
- [Features](#features)
- [How it works](#how-it-works)
- [Quickstart](#quickstart)
- [HTTP API](#http-api)
- [Use it as a Go library](#use-it-as-a-go-library)
- [Configuration](#configuration)
- [Persistence and data safety](#persistence-and-data-safety)
- [Upgrading from v0.1.0](#upgrading-from-v010)
- [Research credits](#research-credits)
- [Testing](#testing)
- [Limitations](#limitations)
- [License](#license)

## Why

Most memory systems for agents need extra services: a vector database, a graph database, or both. synthetic-story needs none of them.

- **Few dependencies.** The module uses the Go standard library and one pure Go SQLite driver (`modernc.org/sqlite`). No cgo, no database server.
- **One file database.** The knowledge graph lives in memory. One SQLite file (`goagent.db`) on disk makes it durable.
- **Facts change over time.** When a new fact replaces an old one, the old fact gets an end date. It stays in the graph as history.
- **Raw text is kept.** Each fact links to the episode (the original text) that produced it.
- **Works offline in tests.** The package includes a fake LLM and a fake embedder, so the test suite needs no network.
- **Works with many LLM hosts.** The client speaks the OpenAI chat completions API. OpenAI, Ollama and OpenRouter are examples.

## Features

- Two memory types: episodes (raw text) and a semantic graph (entities and facts).
- An LLM extracts (subject, predicate, object) triples from each text.
- Quote check: the LLM quotes the words that state each fact. A fact whose quote is not in the text is dropped.
- Entity merge: the same name in the same scope becomes one entity. Optional embeddings also merge near-duplicate names.
- Temporal validity: every fact has `valid_from` and an optional `valid_to`.
- Contradiction handling: an LLM compares new facts to nearby old facts. Outdated facts get `valid_to` and the reason `superseded`.
- Negation: a fact can end an existing fact with the reason `negated`.
- Retrieval with Personalized PageRank (PPR) from the entities in the question.
- Ranking by relevance, importance, recency and access frequency.
- Optional embeddings for entity matching. Embeddings are off unless you set `EMBED_MODEL`.
- Sync and async ingest. Async ingest returns at once and a worker pool does the extraction.
- Scopes: one process can hold many users, sessions or agents. Scopes never see each other's data.
- Who said it: a text of the assistant cannot end a fact that the person said. When the two disagree, both show, with a mark on the one that only the assistant said.
- Order by time, not by arrival: an old text that comes in late does not replace a newer fact.
- Outdated memories stand apart: ended facts, and texts with such a fact, come under "May be outdated:" in the context.
- Key facts: one call gives the most important current facts of a scope, for a prompt that loads them on every turn.
- Secrets are masked before storage: common forms of API keys, tokens, private keys and passwords.
- Background consolidation: retry failed episodes and failed conflict checks, archive old episodes, mark stale facts, prune history, delete orphan entities.
- Forget endpoints for entity, episode and scope. Each delete checkpoints the database, so the data also leaves the database files.
- Optional shared bearer token for the HTTP API.
- Input limits against oversized or poisoned input. The extraction prompt tells the LLM to treat the text as data, not as instructions.

## How it works

### Pipeline

```
 text in                                                              question in
   |                                                                       |
   v                                                                       v
+--------+   +-----------+   +------------------+   +-------------------+  |
| ingest |-->|  episode  |-->|  LLM extraction  |-->|  entity/relation  |  |
| (HTTP  |   | (raw text |   | (JSON triples +  |   |  graph            |  |
|  or Go)|   |  stored   |   |  conflict check) |   |  (in memory)      |  |
+--------+   |  first)   |   +------------------+   +---------+---------+  |
             +-----------+                                    |            |
                   |                                          |            |
                   v                                          v            v
            +--------------+                        +-------------------------+
            |    SQLite    |<-----------------------|  PPR retrieval          |
            |  goagent.db  |      touch (access)    |  seeds -> subgraph ->   |
            +--------------+                        |  rank facts + episodes  |
                                                    +------------+------------+
                                                                 |
                                                                 v
                                                    +-------------------------+
                                                    |  context -> LLM -> answer|
                                                    +-------------------------+
```

### Memory types

```
+-------------------------------------------------------------------------+
|  scope "user-42"  (scopes are isolated from each other)                  |
|                                                                          |
|  EPISODIC memory                      SEMANTIC memory                    |
|  +--------------------------+         +-------------------------------+  |
|  | epi_1  "I moved to Paris |         |  (ent_2 user) --lives_in-->   |  |
|  |         last week."      |<--------|        (ent_5 Paris)          |  |
|  | epi_2  "I work at Acme." |  Sources|  valid_from 2026-01-05        |  |
|  +--------------------------+  (edge  |  valid_to   (empty = valid)   |  |
|     raw text, event time,      keeps  |                               |  |
|     status, provenance         the    |  (ent_2 user) --works_at-->   |  |
|                                episode|        (ent_3 Acme)           |  |
|                                IDs)   +-------------------------------+  |
|                                                                          |
|  TEMPORAL VALIDITY                                                       |
|  new fact "user lives_in Berlin"  ->  LLM conflict check                 |
|    old edge: valid_to set, reason "superseded"   (kept as history)       |
|    new edge: valid                                                       |
|                                                                          |
|  CONSOLIDATION (background, or POST /v1/consolidate)                     |
|    retry failed episodes -> archive oldest episode text (MAX_EPISODES)   |
|    -> mark stale facts -> prune old history -> delete orphan entities    |
|    -> checkpoint the database                                            |
+-------------------------------------------------------------------------+
```

### Write path

1. The server checks the request, replaces secrets in the text, `source` and `metadata` with `[REDACTED]`, and stores the text as an episode with the status `pending`. The text is durable before any LLM call, and a search can find it from then on.
2. An LLM call extracts entities and facts as JSON. The prompt lists up to 20 known entities of the scope, so the LLM reuses their names.
3. The agent looks up the quote of each fact in the text, without regard to case and punctuation. It drops a fact whose quote is not there. A fact with no quote stays, unless `REQUIRE_QUOTES` is `true`. The quote check finds invented facts. It does not find a wrong reading of a real sentence.
4. The agent merges each entity into the graph. It matches by normalized name or alias. With embeddings on, it also matches by cosine similarity of at least 0.92.
5. The agent adds each fact as an edge. A fact that already exists is reinforced: the new episode joins its `sources`.
6. A second LLM call, the conflict check, runs only when the subject already has other valid facts. The LLM returns the IDs of old facts that can no longer be true.
   The agent then decides which side ends. The later statement wins, by the time of the episodes and not by their arrival. A text with the role `assistant` does not end what a text with another role said. When neither side can end the other, both stay valid and both show.
7. The agent applies all changes in one SQLite transaction and sets the episode to `done`.

If the extraction fails, the episode gets the status `failed` and the call returns `llm_error`. The episode stays stored. Consolidation retries it, up to 3 attempts.
If the conflict call fails, the ingest still succeeds. The new facts are stored, and the `error` of the episode starts with `conflict check:`. Consolidation runs the check again, up to 20 times.

### Read path

1. **Seeds.** The agent matches the question to entities. It tries n-grams of 4 down to 1 words against entity names. A full name match has weight 1.0. A partial token match has weight at most 0.5. With embeddings on, entities with cosine similarity of at least 0.75 also join.
2. **Fallback.** If no entity matches, the agent looks for question words in episode texts. The entities of the best episodes become the seeds.
3. **Subgraph and PPR.** A breadth-first search from the seeds, up to `max_hops` (default 2, maximum 4) and at most 2000 nodes. Then Personalized PageRank (damping 0.85, at most 30 rounds) spreads the seed weight over the subgraph. Edges with more source episodes carry more weight.
4. **Rank facts.** Score = 0.6 × relevance (from PPR) + 0.2 × importance + 0.2 × strength. Strength mixes recency (half-life `HALF_LIFE_HOURS`) and access frequency.
5. **Rank episodes.** The episode score follows the AriGraph formula `n_i / max(N_i,1) × ln(max(N_i,1))`.
6. **Unread texts.** An episode that the LLM has not read yet, or could not read, has no facts. It joins the result when it holds at least half of the words of the question. Such episodes get at most half of the places of `top_episodes`.
7. **Context.** The agent builds a text block of at most 6000 characters: "Facts:", "Episodes:", and then "May be outdated:" with the ended facts and the episodes that have a replaced or denied fact (`outdated: true`).
8. **Answer.** `ask` sends the context and the question to the LLM in one call. If nothing is found, `ask` answers `I don't have any memory about that.` and makes no LLM call.

Invalid (ended) facts do not appear unless the request sets `include_history`. By default, retrieval also records the access on the returned facts (`touch`). You can switch this off with `"touch": false`.

## Quickstart

You need Go 1.22 or later.

```sh
go install github.com/ikblmul/synthetic-story/cmd/goagentd@latest
```

`LLM_MODEL` is required. The server exits with code 2 if it is empty or if a numeric variable is malformed.

### OpenAI

```sh
export LLM_BASE_URL=https://api.openai.com/v1
export LLM_API_KEY=sk-...
export LLM_MODEL=<model-name>
goagentd
```

### Ollama (local)

Ollama exposes an OpenAI-compatible API. A local server does not need a key.

```sh
export LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL=<model-you-pulled>
goagentd
```

### OpenRouter

```sh
export LLM_BASE_URL=https://openrouter.ai/api/v1
export LLM_API_KEY=sk-or-...
export LLM_MODEL=<provider>/<model-name>
goagentd
```

### Optional settings

```sh
export GOAGENT_DATA_DIR=./data          # where goagent.db lives
export GOAGENT_AUTH_TOKEN=change-me     # require "Authorization: Bearer change-me"
export GOAGENT_ADDR=127.0.0.1:8080      # listen address
export LLM_JSON_MODE=true               # send response_format json_object on extract and conflict calls
export EMBED_MODEL=<embedding-model>    # turn embeddings on
```

If `GOAGENT_ADDR` is unset and `GOAGENT_AUTH_TOKEN` is empty, the server listens on `127.0.0.1:8080` and does not check a token. If `GOAGENT_ADDR` is unset and `GOAGENT_AUTH_TOKEN` is set, the server listens on `:8080` (all interfaces). If you set `GOAGENT_ADDR` to another address, also set `GOAGENT_AUTH_TOKEN`. The server has no TLS. Put a reverse proxy in front of it for TLS.

Check that the server runs:

```sh
curl http://127.0.0.1:8080/healthz
# {"status":"ok"}
```

## HTTP API

All bodies are JSON. The server rejects unknown JSON fields with 400. If you set `GOAGENT_AUTH_TOKEN`, add `-H "Authorization: Bearer $GOAGENT_AUTH_TOKEN"` to every call except `/healthz`.

For GET and DELETE routes, the scope comes from the query string `?scope=`. The default scope is `default`. A scope matches `^[A-Za-z0-9_.:-]{1,64}$`.

### Ingest text: `POST /v1/ingest`

```sh
curl -X POST http://127.0.0.1:8080/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"scope":"user-42","text":"I moved to Paris last week. I work at Acme now.","role":"user","source":"chat-7","timestamp":"2026-01-05T09:00:00Z","mode":"sync"}'
```

Example response (sync, 200). The counts depend on what the LLM extracts:

```json
{"episode_id":"epi_1","status":"done","entities_created":3,"entities_matched":0,"facts_added":2,"facts_reinforced":0,"facts_invalidated":1,"facts_rejected":0}
```

With `"mode":"async"`, the server answers 202 at once: `{"episode_id":"epi_1","status":"pending"}`. A worker does the extraction. Poll `GET /v1/episodes/{id}` to see the status.

Fields: `text` is required (1 to 8000 characters by default). `role` is `user` (default), `assistant`, `system` or `note`. `timestamp` is the event time and defaults to now. `metadata` holds at most 20 keys.

### Ask a question: `POST /v1/ask`

```sh
curl -X POST http://127.0.0.1:8080/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"scope":"user-42","question":"Where does the user work?","top_facts":10,"include_history":false}'
```

Example response (values are illustrative):

```json
{"answer":"The user works at Acme.","found":true,
 "seeds":[{"entity_id":"ent_2","name":"user","weight":1.0}],
 "facts":[{"edge_id":"edg_5","subject":"user","subject_id":"ent_2","predicate":"works_at","object":"Acme","object_id":"ent_3",
           "valid_from":"2026-01-05T09:00:00Z","sources":["epi_1"],"score":0.91,
           "text":"user works at Acme (valid from 2026-01-05)"}],
 "episodes":[{"id":"epi_1","text":"I moved to Paris last week. I work at Acme now.","time":"2026-01-05T09:00:00Z","score":0.0}],
 "context":"Facts:\n- user works at Acme (valid from 2026-01-05)\nEpisodes:\n- [2026-01-05] I moved to Paris last week. I work at Acme now."}
```

Request fields: `question` (required, at most 2000 characters), `top_facts` (default 20, maximum 100), `top_episodes` (default 3, maximum 20), `max_hops` (default 2, maximum 4), `include_history`, `touch`.

### Search without an answer: `POST /v1/search`

The request and response are the same as `ask`, but there is no `answer` and no LLM call.

```sh
curl -X POST http://127.0.0.1:8080/v1/search \
  -H "Content-Type: application/json" \
  -d '{"scope":"user-42","question":"Acme","top_facts":5}'
```

### Key facts: `GET /v1/facts/key`

The most important current facts of a scope, without a question and without an LLM call. Put them in the prompt of every turn, and use `search` for the rest.

```sh
curl "http://127.0.0.1:8080/v1/facts/key?scope=user-42&limit=10"
```

The response is `{"facts":[...]}`, with facts in the same form as `ask`. `limit` is 10 by default and at most 50. What the person said comes first, then the order is importance, number of sources and date.

### Browse the graph

```sh
# Find entities by name prefix, alias or token (limit: default 20, maximum 200)
curl "http://127.0.0.1:8080/v1/entities?scope=user-42&q=acme&limit=10"

# One entity, with counts of valid edges, invalid edges and episodes
curl "http://127.0.0.1:8080/v1/entities/ent_3?scope=user-42"

# Neighbors (depth default 1, maximum 3; at most 500 edges)
curl "http://127.0.0.1:8080/v1/entities/ent_3/neighbors?scope=user-42&depth=2&include_history=true"

# One episode (raw text, status, entities)
curl "http://127.0.0.1:8080/v1/episodes/epi_1?scope=user-42"
```

Entity responses never contain the embedding vector.

### Forget: `DELETE`

```sh
# Delete an entity and its edges. purge_episodes defaults to true.
curl -X DELETE "http://127.0.0.1:8080/v1/entities/ent_3?scope=user-42&purge_episodes=true"

# Delete one episode. Facts whose only source was this episode go too.
curl -X DELETE "http://127.0.0.1:8080/v1/episodes/epi_1?scope=user-42"

# Delete a whole scope
curl -X DELETE "http://127.0.0.1:8080/v1/scopes/user-42"
```

All three return counts:

```json
{"entities_deleted":2,"episodes_deleted":1,"edges_deleted":3}
```

With `purge_episodes=false`, the episodes keep their text and only lose the link to the entity. A scope that does not exist returns zeros, not an error.

### Consolidate now: `POST /v1/consolidate`

```sh
curl -X POST http://127.0.0.1:8080/v1/consolidate
```

The response is the report of the run:

```json
{"episodes_archived":0,"edges_invalidated_stale":0,"edges_pruned":0,"entities_pruned":0,"episodes_requeued":0}
```

If a run is already active, the server answers 409 with the code `conflict`.

### Stats and health

```sh
curl "http://127.0.0.1:8080/v1/stats?scope=user-42"
curl http://127.0.0.1:8080/healthz
```

`/v1/stats` returns counts of entities, episodes (by status), valid and invalid edges, scopes, queue length, `db_bytes` (size of `goagent.db` plus `goagent.db-wal`), `embeddings_on` and `degraded`. An empty `scope` counts all scopes.
`/healthz` needs no token. It returns 200 `{"status":"ok"}`, or 503 `{"status":"degraded","detail":"..."}`.

### Errors

Every error has this shape: `{"error":{"code":"<code>","message":"<text>"}}`.

| Status | Code | Cause |
|---|---|---|
| 400 | `invalid_input` | Bad field, empty text, text over the limit, unknown JSON field. |
| 401 | `unauthorized` | Missing or wrong bearer token. |
| 404 | `not_found` | Unknown ID, or the ID belongs to another scope. |
| 409 | `conflict` | A consolidation run is already active. |
| 413 | `too_large` | The HTTP body is larger than `MAX_BODY_BYTES`. |
| 429 | `queue_full` | The async queue is full. The episode is not stored. |
| 502 | `llm_error` | The LLM call failed or returned unusable output. |
| 503 | `degraded` | A database write failed earlier. Writes stop. Reads still work. |
| 500 | `internal` | Other error. Details go to the server log. |

## Use it as a Go library

```sh
go get github.com/ikblmul/synthetic-story
```

The example below runs offline. `FakeLLM` returns scripted replies, so you can try the whole flow without an API key. The fake extract reply is the JSON that a real LLM would return.

```go
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	"github.com/ikblmul/synthetic-story/memory"
)

func main() {
	dir, _ := os.MkdirTemp("", "memory")
	defer os.RemoveAll(dir)

	cfg := memory.DefaultConfig()
	cfg.DataDir = dir

	// Scripted replies, one queue per purpose: "extract", "conflict", "answer".
	llm := &memory.FakeLLM{Replies: map[string][]string{
		"extract": {`{"entities":[{"name":"Alice","type":"person"},{"name":"Acme","type":"org"}],
"facts":[{"subject":"Alice","predicate":"works_at","object":"Acme","importance":0.7}]}`},
		"answer": {"Alice works at Acme."},
	}}

	// The third argument is an Embedder. nil turns embeddings off.
	agent, err := memory.Open(cfg, llm, nil)
	if err != nil {
		log.Fatal(err)
	}
	defer agent.Close()

	ctx := context.Background()

	res, err := agent.Ingest(ctx, memory.IngestRequest{Scope: "demo", Text: "Alice works at Acme."})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("%+v\n", res)

	ans, err := agent.Ask(ctx, memory.AskRequest{Scope: "demo", Question: "Where does Alice work?"})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(ans.Answer)
	for _, f := range ans.Facts {
		fmt.Println(f.Text) // for example: Alice works at Acme (valid from 2026-12-21)
	}
}
```

To use a real LLM, replace the fake with the OpenAI-compatible client:

```go
cfg, err := memory.ConfigFromEnv() // reads the variables in the table below
if err != nil { log.Fatal(err) }
if err := cfg.Validate(); err != nil { log.Fatal(err) } // LLM_MODEL is required

var emb memory.Embedder // leave nil to keep embeddings off
if cfg.EmbedModel != "" {
	emb = memory.NewOpenAIEmbedder(cfg)
}
agent, err := memory.Open(cfg, memory.NewOpenAIClient(cfg), emb)
```

You can also write your own `LLM` (one method, `Chat`) or `Embedder` (one method, `Embed`).

### Main methods

| Method | Purpose |
|---|---|
| `Open(cfg, llm, emb) (*Agent, error)` | Recover from disk and start the workers. |
| `(*Agent).Close() error` | Stop the workers (wait up to 10 s), checkpoint the database, close it. Safe to call twice. |
| `Ingest(ctx, IngestRequest) (IngestResult, error)` | Store text and extract facts. |
| `Ask(ctx, AskRequest) (AskResult, error)` | Search, then answer with one LLM call. |
| `Search(ctx, SearchRequest) (SearchResult, error)` | Search without an LLM call. |
| `KeyFacts(scope, limit)` | The most important current facts, without a question and without an LLM call. |
| `FindEntities(scope, q, limit)` | Find entities by name or token. |
| `GetEntity(scope, id)` / `GetEpisode(scope, id)` | Read one object. |
| `Neighbors(scope, id, depth, includeHistory)` | Walk the graph around an entity. |
| `DeleteEntity(scope, id, purgeEpisodes)` / `DeleteEpisode(scope, id)` / `DeleteScope(scope)` | Forget. |
| `Consolidate(ctx) (ConsolidateReport, error)` | Run the consolidation job now. |
| `Stats(scope)` / `Healthy()` | Counts and health. |

Errors you can test with `errors.Is`: `ErrNotFound`, `ErrInvalid`, `ErrQueueFull`, `ErrLLM`, `ErrDegraded`.

`Config.Now` is a clock function. Tests can set it to control time.

The HTTP server is the package `github.com/ikblmul/synthetic-story/server`. Its `New(agent, authToken, maxBodyBytes)` returns an `http.Handler`.

## Configuration

Set these environment variables for `goagentd`. The `memory` package reads them with `ConfigFromEnv()`. A malformed numeric value stops the server with exit code 2 and an error that names the variable.

| Variable | Default | Meaning |
|---|---|---|
| `GOAGENT_ADDR` | `127.0.0.1:8080`, or `:8080` if `GOAGENT_AUTH_TOKEN` is set | Listen address (server only). |
| `GOAGENT_AUTH_TOKEN` | empty | If set, every route except `GET /healthz` needs `Authorization: Bearer <token>` (server only). |
| `GOAGENT_DATA_DIR` | `./data` | Directory for `goagent.db`. Created if missing. Only one process may use it at a time. |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Base URL. The client adds `/chat/completions`. |
| `LLM_API_KEY` | empty | Sent as `Authorization: Bearer`. No header if empty. |
| `LLM_MODEL` | none | **Required.** Model name. |
| `LLM_TIMEOUT` | `60s` | Timeout of each LLM request (Go duration). |
| `LLM_JSON_MODE` | `false` | If `true`, send `response_format: {"type":"json_object"}` on extract and conflict calls. |
| `REQUIRE_QUOTES` | `false` | Drop a fact that the LLM gives no quote for. Recommended for a small model. |
| `EMBED_MODEL` | empty | Embedding model. If empty, embeddings are off. |
| `EMBED_BASE_URL` | value of `LLM_BASE_URL` | Base URL. The client adds `/embeddings`. |
| `EMBED_API_KEY` | value of `LLM_API_KEY` | Key for embeddings. |
| `MAX_BODY_BYTES` | `1048576` | Largest HTTP body. A larger body gets 413. |
| `MAX_TEXT_CHARS` | `8000` | Largest ingest `text`, in characters. |
| `ASYNC_WORKERS` | `2` | Workers for `mode: async`. |
| `ASYNC_QUEUE` | `256` | Async queue size. A full queue gives 429. |
| `FSYNC` | `true` | `true` sets SQLite `synchronous=FULL`. `false` sets `NORMAL`: a power loss may drop the last transactions, but the database is not corrupted. |
| `CONSOLIDATE_INTERVAL` | `10m` | Period of the background job. `0` turns it off. |
| `MAX_EPISODES` | `10000` | Number of episodes that keep their text. |
| `STALE_DAYS` | `0` | Turns on the stale rule when above 0. See below. |
| `HISTORY_TTL_DAYS` | `0` | Delete ended facts older than this many days. `0` keeps them forever. |
| `HALF_LIFE_HOURS` | `720` | Recency half-life of a fact (30 days). |

The stale rule: a valid fact that was never accessed, has importance below 0.3 and is older than `STALE_DAYS` days gets an end date with the reason `stale`.

The LLM client retries up to 2 times (3 tries) on a network error, HTTP 429 and HTTP 5xx. It waits 500 ms, then 1500 ms. It does not retry other 4xx errors. Error text never contains the API key.

## Persistence and data safety

The agent keeps the graph in memory. One SQLite database, `GOAGENT_DATA_DIR/goagent.db`, makes it durable. SQLite also writes `goagent.db-wal` next to it. With `locking_mode=EXCLUSIVE` it does not create `goagent.db-shm` (checked: only goagent.db and goagent.db-wal exist while open, both 0640). The agent does not use its own log or snapshot files.

What the agent does to protect data:

- **Raw text first.** An episode is written to the database before any LLM call. If the process stops during extraction, recovery puts the `pending` episode back in the queue.
- **One transaction per batch.** Each batch of changes is one SQLite transaction. A batch is saved in full or not at all.
- **Fsync by default.** `FSYNC=true` sets `synchronous=FULL`. `FSYNC=false` sets `NORMAL`. A power loss may drop the last transactions. The database is not corrupted.
- **Crash recovery.** On start, the agent runs `PRAGMA quick_check` and loads all rows. Every transaction that returned before a crash is kept, also after `kill -9`.
- **Bad files are refused.** A file that is not SQLite, or is corrupt, makes `Open` fail. The agent does not replace it and does not change it.
- **One process per data directory.** The agent holds an exclusive lock on `goagent.db` until it closes. A second process, or a second open in the same process, fails with `ErrLocked`. `Close` or a crash releases the lock.
- **Degraded mode.** If a write fails, its transaction is rolled back. The agent stops all writes and returns 503 `degraded`. Reads still work. `/healthz` returns 503. Changes that were not saved stay in memory until restart.
- **Checkpoints** run on `Close`, after every delete and after every consolidation. A checkpoint moves the WAL into `goagent.db` and empties `goagent.db-wal`.
- **Forget.** A delete removes the data from every index and from the database. With `secure_delete` on, SQLite overwrites deleted content. The agent does not erase disk blocks beyond that.
- **Scopes.** Facts in one scope never appear in another scope.
- **Input limits.** See `MAX_BODY_BYTES`, `MAX_TEXT_CHARS`, and the limits on metadata, names and extraction output. The extraction prompt marks the user text as data.

Stop the server with SIGINT or SIGTERM. It finishes in-flight requests (up to 15 seconds), then closes the agent, which checkpoints the database.

The project has no PII detection. The privacy controls are the masking of common secret forms, scopes, the forget endpoints and the input limits. The LLM host you choose receives the text you ingest and the questions you ask.

## Upgrading from v0.1.0

v0.2.0 replaces the file store (`wal.jsonl` and `snapshot.json`) with SQLite. v0.2.0 does not read v0.1.0 data.

Breaking changes:

- **No migration.** Old data is not read and not moved. If `wal.jsonl` or `snapshot.json` exist in `GOAGENT_DATA_DIR`, the agent logs one warning that names them and ignores them. It never changes or deletes them.
- **Old files stay until you delete them.** Delete `wal.jsonl` and `snapshot.json` yourself, when they hold data you want to forget.
- **`SNAPSHOT_EVERY` is removed.** If it is set, the agent logs a warning. It is not an error.
- **`/v1/stats`:** `wal_bytes` is replaced by `db_bytes` (size of `goagent.db` plus `goagent.db-wal`). `last_snapshot` is removed.
- **The database is locked while the agent runs.** Stop the agent before you open `goagent.db` with the `sqlite3` CLI.

## Research credits

The design combines ideas from published work. The values of the parameters (damping 0.85, score weights 0.6 / 0.2 / 0.2, thresholds 0.92 and 0.75, half-life 30 days) are design choices of this project. The papers do not give them.

| Idea | Source |
|---|---|
| Episodic and semantic nodes, triples extracted by an LLM, episode links for provenance, removal of outdated edges when new facts arrive, the episode score formula | AriGraph, Anokhin et al., https://arxiv.org/abs/2407.04363 |
| Personalized PageRank from the entities in the query | HippoRAG, Gutiérrez et al., https://arxiv.org/abs/2405.14831 |
| Validity windows on facts, and an LLM that compares new facts to old ones and sets an invalid time on the old fact | Zep / Graphiti, Rasmussen et al., https://arxiv.org/abs/2501.13956 |
| The qualifiers time added, last accessed and number of recalls | Kim et al., https://arxiv.org/abs/2408.05861 |
| Entity deduplication and incremental union updates | LightRAG, Guo et al., https://arxiv.org/abs/2410.05779 |
| A bounded episodic buffer with scheduled consolidation and pruning | CraniMem, Mody et al., https://arxiv.org/abs/2603.15642 |
| Keep ended facts as history instead of deleting them | RoMem, Li et al., https://arxiv.org/abs/2604.11544 |
| Deletion must reach the graph storage and the files | Uproot, Al Farisi and Tan, https://arxiv.org/abs/2612.21492 |
| Graph poisoning is a risk, so extraction output is data | GraphRAG under Fire, Liang et al., https://arxiv.org/abs/2501.14050 |
| Separate scores for retrieval, learning, multi-hop reasoning and conflicts | MemoryAgentBench, Hu et al., https://arxiv.org/abs/2507.05257 |
| Scoped memory per user, session and agent | Mem0, https://github.com/mem0ai/mem0 |

Not built: community summaries (GraphRAG), A-MEM note linking, procedural memory and reflection.

## Testing

All tests run offline. They use `FakeLLM`, `FakeEmbedder` and `httptest` servers on localhost.

```sh
go test -race ./...
go vet ./...
```

The tests cover crash without `Close`, the lock (in one process and across processes), corrupt and legacy files, recovery, entity merge, contradiction handling, PPR ranking, consolidation, forget (including a scan of `goagent.db` and `goagent.db-wal` for deleted names), concurrent ingest of the same entity, and the HTTP routes.

`TestSkills` scores five things apart, because one average hides a part that is broken: finding a fact, using a text right after it came in, joining facts of different sessions, handling a conflict, and "I don't know". It also has limits for the time of a search and the size of the context.

```sh
go test ./memory -run TestSkills -v
```

By default a scripted model reads the texts, so the score is about this library only, and the set is small. It is a regression check, not a benchmark. Set `SKILLS_LLM=1` and the `LLM_*` variables to run it with a real model.

The repository includes no benchmark results. No number in this README comes from a benchmark of synthetic-story.

## Limitations

- **One process per data directory.** The agent locks `goagent.db` while it runs. A second process does not start (`ErrLocked`). The `sqlite3` CLI cannot read the database while the agent runs.
- **Untested tuning values.** The weights, thresholds, half-life and limits are starting points. No test or benchmark shows they are best. Tune them on your own data.
- **Quality depends on your LLM.** Extraction and conflict checks are LLM calls. A weak model gives weak facts. An episode with unusable output becomes `failed` and the ingest returns 502.
- **A failed conflict check delays the end of a fact.** Until consolidation runs the check again, the old and the new fact both show as valid.
- **Long chains.** A search follows two links by default. A question that joins three or more facts needs a higher `max_hops` (at most 4).
- **Masking knows common forms only.** A secret in an unknown form is stored. Texts from before this version are not masked.
- **Duplicate entities.** Without embeddings, "Acme" and "Acme Inc" stay two entities. No job merges duplicates later.
- **Memory size.** The whole graph lives in RAM. The embedding search is a scan over entities of the scope. Embedding vectors are stored in `goagent.db` as BLOBs.
- **No PII policy.** See [Persistence and data safety](#persistence-and-data-safety).
- **No secure erase.** Forget removes data from memory, `goagent.db` and `goagent.db-wal`. SQLite overwrites deleted content (`secure_delete=ON`). The file system and the disk may still keep old blocks.
- **No streaming, no TLS, no user accounts, no web UI.** The API has one optional shared bearer token.
- **Time handling.** The agent accepts any timestamp, including far in the future or past.

## License

MIT. See the `LICENSE` file.
