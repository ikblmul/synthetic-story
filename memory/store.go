package memory

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"sort"
	"time"
)

const (
	walFileName     = "wal.jsonl"
	snapshotName    = "snapshot.json"
	snapshotTmpName = "snapshot.json.tmp"
	snapshotVersion = 1
	maxWALLine      = 64 << 20
)

type walRecord struct {
	Seq uint64 `json:"seq"`
	Ops []Op   `json:"ops"`
}

type snapshotFile struct {
	Version  int       `json:"version"`
	Seq      uint64    `json:"seq"`
	NextID   int64     `json:"next_id"`
	SavedAt  time.Time `json:"saved_at"`
	Entities []Entity  `json:"entities"`
	Episodes []Episode `json:"episodes"`
	Edges    []Edge    `json:"edges"`
}

// Store writes the WAL and snapshots for one Graph.
// It holds no lock: the caller must hold the graph write lock around Commit, Snapshot and Close.
type Store struct {
	dir           string
	g             *Graph
	now           func() time.Time
	fsync         bool
	snapshotEvery int
	wal           *os.File
	seq           uint64
	batches       int // WAL lines since the last snapshot
	walBytes      int64
	lastSnapshot  time.Time
	degraded      bool
}

// OpenStore loads the snapshot and replays the WAL from cfg.DataDir.
// It returns the store and the recovered graph.
func OpenStore(cfg Config) (*Store, *Graph, error) {
	now := cfg.Now
	if now == nil {
		now = time.Now
	}
	if err := os.MkdirAll(cfg.DataDir, 0o750); err != nil {
		return nil, nil, fmt.Errorf("create data dir: %w", err)
	}
	s := &Store{
		dir:           cfg.DataDir,
		g:             NewGraph(),
		now:           now,
		fsync:         cfg.Fsync,
		snapshotEvery: cfg.SnapshotEvery,
	}
	if err := s.loadSnapshot(); err != nil {
		return nil, nil, err
	}
	if err := s.replayWAL(); err != nil {
		return nil, nil, err
	}
	f, err := os.OpenFile(s.path(walFileName), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o640)
	if err != nil {
		return nil, nil, fmt.Errorf("open wal: %w", err)
	}
	s.wal = f
	return s, s.g, nil
}

func (s *Store) path(name string) string { return filepath.Join(s.dir, name) }

func (s *Store) loadSnapshot() error {
	err := os.Remove(s.path(snapshotTmpName))
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("remove stale snapshot tmp: %w", err)
	}
	data, err := os.ReadFile(s.path(snapshotName))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("read snapshot: %w", err)
	}
	var sf snapshotFile
	if err := json.Unmarshal(data, &sf); err != nil {
		return fmt.Errorf("parse snapshot: %w", err)
	}
	if sf.Version != snapshotVersion {
		return fmt.Errorf("snapshot version %d not supported", sf.Version)
	}
	for i := range sf.Entities {
		if err := s.g.apply(Op{T: OpEntity, Entity: &sf.Entities[i]}); err != nil {
			return fmt.Errorf("load snapshot entity: %w", err)
		}
	}
	for i := range sf.Episodes {
		if err := s.g.apply(Op{T: OpEpisode, Episode: &sf.Episodes[i]}); err != nil {
			return fmt.Errorf("load snapshot episode: %w", err)
		}
	}
	for i := range sf.Edges {
		if err := s.g.apply(Op{T: OpEdge, Edge: &sf.Edges[i]}); err != nil {
			return fmt.Errorf("load snapshot edge: %w", err)
		}
	}
	if sf.NextID > s.g.nextID {
		s.g.nextID = sf.NextID
	}
	s.seq = sf.Seq
	s.lastSnapshot = sf.SavedAt
	return nil
}

// replayWAL applies WAL lines newer than the snapshot. A torn last line is cut off.
func (s *Store) replayWAL() error {
	path := s.path(walFileName)
	f, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("open wal: %w", err)
	}
	defer f.Close()
	r := bufio.NewReader(f)
	var off int64
	for {
		start := off
		line, err := r.ReadBytes('\n') // no size limit, unlike bufio.Scanner
		if len(line) == 0 && errors.Is(err, io.EOF) {
			break
		}
		if err != nil && !errors.Is(err, io.EOF) {
			return fmt.Errorf("read wal: %w", err)
		}
		off += int64(len(line))
		if len(line) > maxWALLine {
			return fmt.Errorf("wal line at byte %d is larger than 64 MiB", start)
		}
		incomplete := errors.Is(err, io.EOF) // no newline: torn write
		var rec walRecord
		perr := json.Unmarshal(line, &rec)
		if incomplete || perr != nil {
			if _, peekErr := r.Peek(1); incomplete || errors.Is(peekErr, io.EOF) {
				log.Printf("memory: wal: cutting incomplete or bad last line at byte %d", start)
				if err := os.Truncate(path, start); err != nil {
					return fmt.Errorf("cut wal: %w", err)
				}
				off = start
				break
			}
			return fmt.Errorf("wal: bad line at byte %d: %v", start, perr)
		}
		if rec.Seq <= s.seq {
			continue // already in the snapshot
		}
		for _, op := range rec.Ops {
			if err := s.g.apply(op); err != nil {
				return fmt.Errorf("wal seq %d: %w", rec.Seq, err)
			}
		}
		s.seq = rec.Seq
		s.batches++
	}
	s.walBytes = off
	return nil
}

// Writable returns nil if a write may be committed, else ErrDegraded or a closed-store error.
func (s *Store) Writable() error {
	if s.degraded {
		return ErrDegraded
	}
	if s.wal == nil {
		return errors.New("store closed")
	}
	return nil
}

// Commit applies ops to the graph, then appends them as one WAL line.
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

// Append writes ops as one WAL line. The ops must already be applied to the graph.
// The caller holds the write lock. If the append fails, the store is degraded.
func (s *Store) Append(ops []Op) error {
	if err := s.Writable(); err != nil {
		return err
	}
	if len(ops) == 0 {
		return nil
	}
	line, err := json.Marshal(walRecord{Seq: s.seq + 1, Ops: ops})
	if err != nil {
		return fmt.Errorf("encode wal line: %w", err)
	}
	line = append(line, '\n')
	if _, err := s.wal.Write(line); err != nil {
		s.degraded = true
		return fmt.Errorf("%w: wal append: %w", ErrDegraded, err)
	}
	if s.fsync {
		if err := s.wal.Sync(); err != nil {
			s.degraded = true
			return fmt.Errorf("%w: wal sync: %w", ErrDegraded, err)
		}
	}
	s.seq++
	s.batches++
	s.walBytes += int64(len(line))
	// The line is durable, so a failed snapshot does not fail the write.
	// batches stays high, so the next write tries the snapshot again.
	if s.snapshotEvery > 0 && s.batches >= s.snapshotEvery {
		if err := s.Snapshot(); err != nil {
			log.Printf("memory: auto snapshot failed, will retry: %v", err)
		}
	}
	return nil
}

// Snapshot writes snapshot.json atomically, then truncates the WAL.
func (s *Store) Snapshot() error {
	if s.wal == nil {
		return errors.New("store closed")
	}
	sf := snapshotFile{
		Version: snapshotVersion,
		Seq:     s.seq,
		NextID:  s.g.nextID,
		SavedAt: s.now().UTC(),
	}
	for _, e := range s.g.entities {
		sf.Entities = append(sf.Entities, *e)
	}
	for _, ep := range s.g.episodes {
		sf.Episodes = append(sf.Episodes, *ep)
	}
	for _, ed := range s.g.edges {
		sf.Edges = append(sf.Edges, *ed)
	}
	sort.Slice(sf.Entities, func(i, j int) bool { return sf.Entities[i].ID < sf.Entities[j].ID })
	sort.Slice(sf.Episodes, func(i, j int) bool { return sf.Episodes[i].ID < sf.Episodes[j].ID })
	sort.Slice(sf.Edges, func(i, j int) bool { return sf.Edges[i].ID < sf.Edges[j].ID })
	data, err := json.Marshal(sf)
	if err != nil {
		return fmt.Errorf("encode snapshot: %w", err)
	}
	tmp := s.path(snapshotTmpName)
	if err := writeSynced(tmp, data); err != nil {
		return err
	}
	if err := os.Rename(tmp, s.path(snapshotName)); err != nil {
		return fmt.Errorf("rename snapshot: %w", err)
	}
	if err := syncDir(s.dir); err != nil {
		return err
	}
	if err := s.wal.Close(); err != nil {
		s.degraded = true
		return fmt.Errorf("close wal: %w", err)
	}
	wal, err := os.OpenFile(s.path(walFileName), os.O_CREATE|os.O_TRUNC|os.O_WRONLY|os.O_APPEND, 0o640)
	if err != nil {
		s.wal = nil
		s.degraded = true
		return fmt.Errorf("truncate wal: %w", err)
	}
	s.wal = wal
	s.batches = 0
	s.walBytes = 0
	s.lastSnapshot = sf.SavedAt
	return nil
}

// Close writes a snapshot and closes the WAL file. Safe to call twice.
func (s *Store) Close() error {
	if s.wal == nil {
		if s.degraded {
			return ErrDegraded
		}
		return nil
	}
	var err error
	if s.degraded {
		// A failed WAL means memory may not match disk. Do not write a snapshot from it.
		err = fmt.Errorf("%w: closed without snapshot", ErrDegraded)
	} else {
		err = s.Snapshot()
	}
	if cerr := s.wal.Close(); err == nil {
		err = cerr
	}
	s.wal = nil
	return err
}

// Seq returns the last committed WAL sequence number.
func (s *Store) Seq() uint64 { return s.seq }

// WALBytes returns the size of the WAL since the last snapshot.
func (s *Store) WALBytes() int64 { return s.walBytes }

// LastSnapshot returns the time of the last snapshot, or the zero time.
func (s *Store) LastSnapshot() time.Time { return s.lastSnapshot }

// Degraded reports whether a WAL write failed earlier.
func (s *Store) Degraded() bool { return s.degraded }

// syncDir fsyncs a directory, so a rename inside it is durable.
func syncDir(dir string) error {
	f, err := os.Open(dir)
	if err != nil {
		return fmt.Errorf("open data dir: %w", err)
	}
	if err := f.Sync(); err != nil {
		f.Close()
		return fmt.Errorf("sync data dir: %w", err)
	}
	return f.Close()
}

func writeSynced(path string, data []byte) error {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o640)
	if err != nil {
		return fmt.Errorf("create %s: %w", filepath.Base(path), err)
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		return fmt.Errorf("write %s: %w", filepath.Base(path), err)
	}
	if err := f.Sync(); err != nil {
		f.Close()
		return fmt.Errorf("sync %s: %w", filepath.Base(path), err)
	}
	return f.Close()
}
