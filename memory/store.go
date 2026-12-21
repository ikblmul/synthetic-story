package memory

import (
	"database/sql"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log"
	"math"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	_ "modernc.org/sqlite" // the only import of the driver (spec 3.10)
)

const (
	dbFileName     = "goagent.db"
	schemaVersion  = 1
	legacyWALName  = "wal.jsonl"
	legacySnapName = "snapshot.json"
)

var schemaSQL = []string{
	`CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)`,
	`CREATE TABLE entities (
		id TEXT PRIMARY KEY, scope TEXT NOT NULL, name TEXT NOT NULL, norm_name TEXT NOT NULL,
		type TEXT NOT NULL, aliases TEXT NOT NULL, description TEXT NOT NULL, vec BLOB,
		created_at TEXT NOT NULL, updated_at TEXT NOT NULL)`,
	`CREATE INDEX entities_scope_norm ON entities (scope, norm_name)`,
	`CREATE TABLE episodes (
		id TEXT PRIMARY KEY, scope TEXT NOT NULL, text TEXT NOT NULL, role TEXT NOT NULL,
		source TEXT NOT NULL, metadata TEXT NOT NULL, time TEXT NOT NULL, status TEXT NOT NULL,
		error TEXT NOT NULL, attempts INTEGER NOT NULL, archived INTEGER NOT NULL,
		entities TEXT NOT NULL, descs TEXT NOT NULL, created_at TEXT NOT NULL)`,
	`CREATE INDEX episodes_scope ON episodes (scope)`,
	`CREATE INDEX episodes_status ON episodes (status)`,
	`CREATE TABLE edges (
		id TEXT PRIMARY KEY, scope TEXT NOT NULL, subject TEXT NOT NULL, predicate TEXT NOT NULL,
		object TEXT NOT NULL, importance REAL NOT NULL, valid_from TEXT NOT NULL, valid_to TEXT,
		invalid_reason TEXT NOT NULL, invalidated_by TEXT NOT NULL, sources TEXT NOT NULL,
		created_at TEXT NOT NULL, last_accessed TEXT NOT NULL, access_count INTEGER NOT NULL)`,
	`CREATE INDEX edges_scope ON edges (scope)`,
	`CREATE INDEX edges_subject ON edges (subject)`,
	`CREATE INDEX edges_object ON edges (object)`,
}

// Store keeps one Graph durable in one SQLite database (goagent.db).
// It holds no lock of its own: the caller must hold the graph write lock around
// Commit, Append, Checkpoint and Close.
type Store struct {
	path     string
	db       *sql.DB
	g        *Graph
	fsync    bool
	degraded bool
	closed   bool
}

// OpenStore opens or creates cfg.DataDir/goagent.db, checks it and loads the graph.
// A second open of the same dir returns an error that wraps ErrLocked.
func OpenStore(cfg Config) (*Store, *Graph, error) {
	if err := os.MkdirAll(cfg.DataDir, 0o750); err != nil {
		return nil, nil, fmt.Errorf("create data dir: %w", err)
	}
	warnLegacyFiles(cfg.DataDir)
	s := &Store{path: filepath.Join(cfg.DataDir, dbFileName), g: NewGraph(), fsync: cfg.Fsync}
	if err := s.open(); err != nil {
		return nil, nil, err
	}
	return s, s.g, nil
}

// warnLegacyFiles logs one warning if files of the v0.1.0 store exist. They are never read or changed.
func warnLegacyFiles(dir string) {
	var found []string
	for _, name := range []string{legacyWALName, legacySnapName} {
		if _, err := os.Stat(filepath.Join(dir, name)); err == nil {
			found = append(found, name)
		}
	}
	if len(found) > 0 {
		log.Printf("memory: ignoring old files %s in %s: v0.2.0 reads %s only; old data is not migrated",
			strings.Join(found, ", "), dir, dbFileName)
	}
}

func (s *Store) open() error {
	if strings.ContainsAny(s.path, "?#%") {
		return fmt.Errorf("open %s: path must not contain ?, # or %%", s.path)
	}
	if err := s.createFile(); err != nil {
		return err
	}
	sync := "NORMAL"
	if s.fsync {
		sync = "FULL"
	}
	// The DSN pragmas run on every new connection. journal_mode is not among them:
	// setWAL sets it only after the file checks, so a refused foreign file is not changed.
	// locking_mode=EXCLUSIVE: the file lock is taken by the first read and kept until Close.
	pragmas := url.Values{"_pragma": {
		"busy_timeout(5000)",
		"locking_mode(EXCLUSIVE)",
		"synchronous(" + sync + ")",
		"secure_delete(ON)",
	}}
	db, err := sql.Open("sqlite", s.path+"?"+pragmas.Encode())
	if err != nil {
		return fmt.Errorf("open %s: %w", s.path, err)
	}
	// One connection: the agent's lock is the only writer, and EXCLUSIVE locking keeps the file to us.
	db.SetMaxOpenConns(1)
	db.SetMaxIdleConns(1)
	db.SetConnMaxIdleTime(0)
	db.SetConnMaxLifetime(0)
	s.db = db
	if err := s.setup(); err != nil {
		_ = db.Close()
		s.db = nil
		return err
	}
	return nil
}

// createFile creates the database file with mode 0o640 if it does not exist yet. An existing file is not touched.
// SQLite then keeps that mode for goagent.db-wal.
func (s *Store) createFile() error {
	if _, err := os.Stat(s.path); err == nil {
		return nil
	} else if !errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("stat %s: %w", s.path, err)
	}
	f, err := os.OpenFile(s.path, os.O_RDWR|os.O_CREATE|os.O_EXCL, 0o640)
	if err != nil {
		if errors.Is(err, fs.ErrExist) {
			return nil
		}
		return fmt.Errorf("create %s: %w", s.path, err)
	}
	if err := f.Close(); err != nil {
		return fmt.Errorf("create %s: %w", s.path, err)
	}
	// The umask may have removed bits from 0o640.
	if err := os.Chmod(s.path, 0o640); err != nil {
		return fmt.Errorf("chmod %s: %w", s.path, err)
	}
	return nil
}

// openErr maps a SQLite busy or locked error to ErrLocked.
func (s *Store) openErr(err error) error {
	var coder interface{ Code() int }
	if errors.As(err, &coder) {
		if c := coder.Code() & 0xff; c == 5 || c == 6 { // SQLITE_BUSY, SQLITE_LOCKED
			return fmt.Errorf("%w: %s is used by another goagent process", ErrLocked, s.path)
		}
	}
	return fmt.Errorf("open %s: %w", s.path, err)
}

func (s *Store) setup() error {
	// Read-only checks first. The file is not written before they pass.
	if err := s.quickCheck(); err != nil {
		return err
	}
	var ver int
	if err := s.db.QueryRow("PRAGMA user_version").Scan(&ver); err != nil {
		return s.openErr(err)
	}
	var tables int
	if err := s.db.QueryRow(`SELECT count(*) FROM sqlite_master WHERE type = 'table'`).Scan(&tables); err != nil {
		return s.openErr(err)
	}
	switch {
	case ver == 0 && tables == 0:
		if err := s.setWAL(); err != nil {
			return err
		}
		return s.createSchema()
	case ver == schemaVersion:
		if err := s.setWAL(); err != nil {
			return err
		}
		return s.load()
	case ver == 0:
		return fmt.Errorf("%s has tables but user_version 0: not a goagent database; file left unchanged", s.path)
	default:
		return fmt.Errorf("%s: user_version %d is not supported (want %d); file left unchanged", s.path, ver, schemaVersion)
	}
}

// setWAL switches the database to WAL and fails unless SQLite reports "wal".
// It is called only for a new database or one with user_version == schemaVersion.
func (s *Store) setWAL() error {
	var mode string
	if err := s.db.QueryRow("PRAGMA journal_mode=WAL").Scan(&mode); err != nil {
		return s.openErr(err)
	}
	if mode != "wal" {
		return fmt.Errorf("%s: journal_mode is %q, want wal", s.path, mode)
	}
	return nil
}

func (s *Store) quickCheck() error {
	rows, err := s.db.Query("PRAGMA quick_check")
	if err != nil {
		return s.openErr(err)
	}
	var out []string
	for rows.Next() {
		var r string
		if err := rows.Scan(&r); err != nil {
			rows.Close()
			return s.openErr(err)
		}
		out = append(out, r)
	}
	err = rows.Err()
	rows.Close()
	if err != nil {
		return s.openErr(err)
	}
	if len(out) != 1 || out[0] != "ok" {
		return fmt.Errorf("%s: database is corrupt: %s; file left unchanged", s.path, strings.Join(out, "; "))
	}
	return nil
}

func (s *Store) createSchema() error {
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	for _, q := range schemaSQL {
		if _, err := tx.Exec(q); err != nil {
			_ = tx.Rollback()
			return fmt.Errorf("create schema: %w", err)
		}
	}
	if _, err := tx.Exec(fmt.Sprintf("PRAGMA user_version = %d", schemaVersion)); err != nil {
		_ = tx.Rollback()
		return fmt.Errorf("set user_version: %w", err)
	}
	return tx.Commit()
}

// load reads every row in one read transaction and applies it to the graph.
func (s *Store) load() error {
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	if err := loadEntities(tx, s.g); err != nil {
		return fmt.Errorf("load entities: %w", err)
	}
	if err := loadEpisodes(tx, s.g); err != nil {
		return fmt.Errorf("load episodes: %w", err)
	}
	if err := loadEdges(tx, s.g); err != nil {
		return fmt.Errorf("load edges: %w", err)
	}
	var next string
	err = tx.QueryRow(`SELECT value FROM meta WHERE key = 'next_id'`).Scan(&next)
	switch {
	case errors.Is(err, sql.ErrNoRows):
	case err != nil:
		return fmt.Errorf("read next_id: %w", err)
	default:
		n, perr := strconv.ParseInt(next, 10, 64)
		if perr != nil {
			return fmt.Errorf("meta next_id %q: %w", next, perr)
		}
		if n > s.g.nextID {
			s.g.nextID = n
		}
	}
	return nil
}

func loadEntities(tx *sql.Tx, g *Graph) error {
	rows, err := tx.Query(`SELECT id, scope, name, norm_name, type, aliases, description, vec, created_at, updated_at FROM entities ORDER BY id`)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var e Entity
		var aliases string
		var vec []byte
		var created, updated string
		if err := rows.Scan(&e.ID, &e.Scope, &e.Name, &e.NormName, &e.Type, &aliases, &e.Description, &vec, &created, &updated); err != nil {
			return err
		}
		if err := json.Unmarshal([]byte(aliases), &e.Aliases); err != nil {
			return fmt.Errorf("entity %s aliases: %w", e.ID, err)
		}
		e.Vec = decVec(vec)
		if e.CreatedAt, err = parseTime(created); err != nil {
			return err
		}
		if e.UpdatedAt, err = parseTime(updated); err != nil {
			return err
		}
		if err := g.apply(Op{T: OpEntity, Entity: &e}); err != nil {
			return err
		}
	}
	return rows.Err()
}

func loadEpisodes(tx *sql.Tx, g *Graph) error {
	rows, err := tx.Query(`SELECT id, scope, text, role, source, metadata, time, status, error, attempts, archived, entities, descs, created_at FROM episodes ORDER BY id`)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var ep Episode
		var meta, ents, descs, tm, created string
		var archived int
		if err := rows.Scan(&ep.ID, &ep.Scope, &ep.Text, &ep.Role, &ep.Source, &meta, &tm, &ep.Status, &ep.Error,
			&ep.Attempts, &archived, &ents, &descs, &created); err != nil {
			return err
		}
		if err := json.Unmarshal([]byte(meta), &ep.Metadata); err != nil {
			return fmt.Errorf("episode %s metadata: %w", ep.ID, err)
		}
		if err := json.Unmarshal([]byte(ents), &ep.Entities); err != nil {
			return fmt.Errorf("episode %s entities: %w", ep.ID, err)
		}
		if err := json.Unmarshal([]byte(descs), &ep.Descs); err != nil {
			return fmt.Errorf("episode %s descs: %w", ep.ID, err)
		}
		ep.Archived = archived != 0
		if ep.Time, err = parseTime(tm); err != nil {
			return err
		}
		if ep.CreatedAt, err = parseTime(created); err != nil {
			return err
		}
		if err := g.apply(Op{T: OpEpisode, Episode: &ep}); err != nil {
			return err
		}
	}
	return rows.Err()
}

func loadEdges(tx *sql.Tx, g *Graph) error {
	rows, err := tx.Query(`SELECT id, scope, subject, predicate, object, importance, valid_from, valid_to, invalid_reason, invalidated_by, sources, created_at, last_accessed, access_count FROM edges ORDER BY id`)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var ed Edge
		var validFrom, createdAt, lastAccessed string
		var validTo sql.NullString
		var sources string
		if err := rows.Scan(&ed.ID, &ed.Scope, &ed.Subject, &ed.Predicate, &ed.Object, &ed.Importance, &validFrom,
			&validTo, &ed.InvalidReason, &ed.InvalidatedBy, &sources, &createdAt, &lastAccessed, &ed.AccessCount); err != nil {
			return err
		}
		if err := json.Unmarshal([]byte(sources), &ed.Sources); err != nil {
			return fmt.Errorf("edge %s sources: %w", ed.ID, err)
		}
		if ed.ValidFrom, err = parseTime(validFrom); err != nil {
			return err
		}
		if validTo.Valid {
			t, err := parseTime(validTo.String)
			if err != nil {
				return err
			}
			ed.ValidTo = &t
		}
		if ed.CreatedAt, err = parseTime(createdAt); err != nil {
			return err
		}
		if ed.LastAccessed, err = parseTime(lastAccessed); err != nil {
			return err
		}
		if err := g.apply(Op{T: OpEdge, Edge: &ed}); err != nil {
			return err
		}
	}
	return rows.Err()
}

// Writable returns nil if a write may be committed, else ErrDegraded or a closed-store error.
func (s *Store) Writable() error {
	if s.degraded {
		return ErrDegraded
	}
	if s.closed {
		return errors.New("store closed")
	}
	return nil
}

// Commit applies ops to the graph, then writes them in one transaction.
// The caller holds the write lock.
func (s *Store) Commit(ops []Op) error {
	if err := s.Writable(); err != nil {
		return err
	}
	if len(ops) == 0 {
		return nil
	}
	for i, op := range ops {
		if err := s.g.apply(op); err != nil {
			if i > 0 {
				// Earlier ops are in the graph but not on disk. Stop writes so memory cannot drift.
				s.degraded = true
			}
			return err
		}
	}
	return s.Append(ops)
}

// Append writes ops and meta.next_id in one transaction. The ops must already be applied to the graph.
// The caller holds the write lock. If the transaction fails, it is rolled back and the store is degraded.
func (s *Store) Append(ops []Op) error {
	if err := s.Writable(); err != nil {
		return err
	}
	if len(ops) == 0 {
		return nil
	}
	if err := s.write(ops); err != nil {
		s.degraded = true
		return fmt.Errorf("%w: sqlite write: %w", ErrDegraded, err)
	}
	return nil
}

func (s *Store) write(ops []Op) error {
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	for _, op := range ops {
		if err := execOp(tx, s.g, op); err != nil {
			_ = tx.Rollback()
			return err
		}
	}
	if _, err := tx.Exec(`INSERT OR REPLACE INTO meta (key, value) VALUES ('next_id', ?)`, strconv.FormatInt(s.g.nextID, 10)); err != nil {
		_ = tx.Rollback()
		return err
	}
	return tx.Commit()
}

// execOp turns one op into SQL. The graph already holds the op's result, which touch reads.
func execOp(tx *sql.Tx, g *Graph, op Op) error {
	switch op.T {
	case OpEntity:
		if op.Entity == nil {
			return fmt.Errorf("%w: entity op without entity", ErrInvalid)
		}
		e := op.Entity
		aliases, err := encJSON(e.Aliases)
		if err != nil {
			return err
		}
		_, err = tx.Exec(`INSERT OR REPLACE INTO entities (id, scope, name, norm_name, type, aliases, description, vec, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			e.ID, e.Scope, e.Name, e.NormName, e.Type, aliases, e.Description, encVec(e.Vec), fmtTime(e.CreatedAt), fmtTime(e.UpdatedAt))
		return err
	case OpEpisode:
		if op.Episode == nil {
			return fmt.Errorf("%w: episode op without episode", ErrInvalid)
		}
		ep := op.Episode
		meta, err := encJSON(ep.Metadata)
		if err != nil {
			return err
		}
		ents, err := encJSON(ep.Entities)
		if err != nil {
			return err
		}
		descs, err := encJSON(ep.Descs)
		if err != nil {
			return err
		}
		_, err = tx.Exec(`INSERT OR REPLACE INTO episodes (id, scope, text, role, source, metadata, time, status, error, attempts, archived, entities, descs, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			ep.ID, ep.Scope, ep.Text, ep.Role, ep.Source, meta, fmtTime(ep.Time), ep.Status, ep.Error, ep.Attempts,
			boolInt(ep.Archived), ents, descs, fmtTime(ep.CreatedAt))
		return err
	case OpEdge:
		if op.Edge == nil {
			return fmt.Errorf("%w: edge op without edge", ErrInvalid)
		}
		ed := op.Edge
		src, err := encJSON(ed.Sources)
		if err != nil {
			return err
		}
		_, err = tx.Exec(`INSERT OR REPLACE INTO edges (id, scope, subject, predicate, object, importance, valid_from, valid_to, invalid_reason, invalidated_by, sources, created_at, last_accessed, access_count) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			ed.ID, ed.Scope, ed.Subject, ed.Predicate, ed.Object, ed.Importance, fmtTime(ed.ValidFrom), nullTime(ed.ValidTo),
			ed.InvalidReason, ed.InvalidatedBy, src, fmtTime(ed.CreatedAt), fmtTime(ed.LastAccessed), ed.AccessCount)
		return err
	case OpDelEntity:
		_, err := tx.Exec(`DELETE FROM entities WHERE id = ?`, op.ID)
		return err
	case OpDelEpisode:
		_, err := tx.Exec(`DELETE FROM episodes WHERE id = ?`, op.ID)
		return err
	case OpDelEdge:
		_, err := tx.Exec(`DELETE FROM edges WHERE id = ?`, op.ID)
		return err
	case OpTouch:
		for _, id := range op.IDs {
			if ed, ok := g.edges[id]; ok {
				if _, err := tx.Exec(`UPDATE edges SET last_accessed = ?, access_count = ? WHERE id = ?`,
					fmtTime(ed.LastAccessed), ed.AccessCount, id); err != nil {
					return err
				}
			}
		}
		return nil
	case OpDelScope:
		for _, tbl := range []string{"edges", "episodes", "entities"} {
			if _, err := tx.Exec("DELETE FROM "+tbl+" WHERE scope = ?", op.Scope); err != nil {
				return err
			}
		}
		return nil
	}
	return fmt.Errorf("%w: unknown op %q", ErrInvalid, op.T)
}

// Checkpoint moves the WAL into the database file and truncates the -wal file to 0 bytes.
// The caller holds the write lock.
func (s *Store) Checkpoint() error {
	if s.closed {
		return errors.New("store closed")
	}
	return s.checkpoint()
}

func (s *Store) checkpoint() error {
	var busy, logFrames, done int
	if err := s.db.QueryRow("PRAGMA wal_checkpoint(TRUNCATE)").Scan(&busy, &logFrames, &done); err != nil {
		return fmt.Errorf("checkpoint: %w", err)
	}
	if busy != 0 {
		return fmt.Errorf("checkpoint: busy, %d frames not written", logFrames-done)
	}
	return nil
}

// Close checkpoints, closes the database and releases the file lock. Safe to call twice.
// A degraded store skips the checkpoint and returns an error that wraps ErrDegraded.
func (s *Store) Close() error {
	if s.closed {
		return nil
	}
	var err error
	if s.degraded {
		err = fmt.Errorf("%w: closed without checkpoint", ErrDegraded)
	} else {
		err = s.checkpoint()
	}
	s.closed = true
	if cerr := s.db.Close(); err == nil {
		err = cerr
	}
	return err
}

// DBBytes returns the size of goagent.db plus goagent.db-wal.
func (s *Store) DBBytes() int64 {
	var n int64
	for _, p := range []string{s.path, s.path + "-wal"} {
		if fi, err := os.Stat(p); err == nil {
			n += fi.Size()
		}
	}
	return n
}

// Degraded reports whether a write failed earlier.
func (s *Store) Degraded() bool { return s.degraded }

func encJSON(v any) (string, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return "", fmt.Errorf("encode json: %w", err)
	}
	return string(b), nil
}

// encVec stores a vector as float32 little-endian. No vector is NULL.
func encVec(v []float32) []byte {
	if len(v) == 0 {
		return nil
	}
	b := make([]byte, 4*len(v))
	for i, f := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(f))
	}
	return b
}

func decVec(b []byte) []float32 {
	if len(b) < 4 {
		return nil
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

func fmtTime(t time.Time) string { return t.UTC().Format(time.RFC3339Nano) }

func nullTime(t *time.Time) any {
	if t == nil {
		return nil
	}
	return fmtTime(*t)
}

func parseTime(s string) (time.Time, error) {
	t, err := time.Parse(time.RFC3339Nano, s)
	if err != nil {
		return time.Time{}, fmt.Errorf("bad time %q: %w", s, err)
	}
	return t, nil
}

func boolInt(b bool) int {
	if b {
		return 1
	}
	return 0
}
