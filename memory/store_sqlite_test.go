package memory

import (
	"bytes"
	"context"
	"database/sql"
	"errors"
	"fmt"
	"io/fs"
	"log"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

const (
	envCrashDir = "GOAGENT_SQLITE_CRASH_DIR" // set only in the child process of the crash test
	envLockDir  = "GOAGENT_SQLITE_LOCK_DIR"  // set only in the child process of the lock test
	modulePath  = "github.com/ikblmul/synthetic-story"
)

// sqliteLLM extracts "Alice" and "Acme" from every text and finds no conflicts.
func sqliteLLM() *FakeLLM {
	return &FakeLLM{Handler: func(_ []ChatMessage, opts ChatOptions) (string, error) {
		switch opts.Purpose {
		case "extract":
			return `{"entities":[{"name":"Alice","type":"person"},{"name":"Acme","type":"org"}],` +
				`"facts":[{"subject":"Alice","predicate":"works_at","object":"Acme","importance":0.7}]}`, nil
		case "answer":
			return "Alice works at Acme.", nil
		}
		return "{}", nil
	}}
}

// AC-S4 child. Writes objects, prints "committed" after each write returns, then exits without Close.
func TestSQLiteCrashChild(t *testing.T) {
	dir := os.Getenv(envCrashDir)
	if dir == "" {
		t.Skip("child process helper for AC-S4")
	}
	cfg := testCfg(dir)
	cfg.Fsync = true
	s, g, err := OpenStore(cfg)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	for i := 0; i < 200; i++ {
		e := ent(g.NewID("ent"), "default", fmt.Sprintf("Name%d", i))
		if err := s.Commit([]Op{{T: OpEntity, Entity: &e}}); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		fmt.Println("committed")
	}
	os.Exit(0) // no Close: this is the crash
}

// AC-S4: every object whose write returned is found after the process dies without Close.
func TestCrashWithoutCloseKeepsCommittedObjects(t *testing.T) {
	dir := t.TempDir()
	cmd := exec.Command(os.Args[0], "-test.run=^TestSQLiteCrashChild$")
	cmd.Env = append(os.Environ(), envCrashDir+"="+dir)
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("child: %v", err)
	}
	n := strings.Count(string(out), "committed\n")
	if n != 200 {
		t.Fatalf("child committed %d objects, want 200", n)
	}
	_, g := mustOpen(t, dir)
	if got := len(g.entities); got != n {
		t.Fatalf("entities after crash = %d, want %d", got, n)
	}
}

// AC-S6: a file of random bytes is refused and not changed.
func TestRandomBytesFileIsRefused(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, dbFileName)
	buf := make([]byte, 64<<10)
	_, _ = rand.New(rand.NewSource(1)).Read(buf)
	must(t, os.WriteFile(path, buf, 0o640))
	if _, _, err := OpenStore(testCfg(dir)); err == nil {
		t.Fatal("Open of random bytes: want error")
	}
	got, err := os.ReadFile(path)
	must(t, err)
	if !bytes.Equal(got, buf) {
		t.Fatal("random-bytes file changed by Open")
	}
}

// AC-S7: a flipped table page is refused, and the file is not replaced by a new DB.
func TestCorruptTablePageIsRefusedAndNotReplaced(t *testing.T) {
	dir := t.TempDir()
	s, _ := mustOpen(t, dir)
	must(t, s.Commit(sampleOps()))
	var root, pageSize int
	must(t, s.db.QueryRow(`SELECT rootpage FROM sqlite_master WHERE type = 'table' AND name = 'entities'`).Scan(&root))
	must(t, s.db.QueryRow("PRAGMA page_size").Scan(&pageSize))
	must(t, s.Close())

	path := filepath.Join(dir, dbFileName)
	raw, err := os.ReadFile(path)
	must(t, err)
	off := (root - 1) * pageSize
	for i := 0; i < 8; i++ { // page type and first cell offsets: not valid b-tree data
		raw[off+i] ^= 0xff
	}
	must(t, os.WriteFile(path, raw, 0o640))

	if _, _, err := OpenStore(testCfg(dir)); err == nil {
		t.Fatal("Open of corrupt table page: want error")
	}
	got, err := os.ReadFile(path)
	must(t, err)
	if !bytes.Equal(got, raw) {
		t.Fatal("corrupt DB file replaced or changed by Open")
	}
}

// AC-S8: user_version 2, or 0 with tables, is refused with an error that names the version.
func TestUnknownUserVersionIsRefused(t *testing.T) {
	cases := []struct {
		name  string
		setup []string
		want  string
	}{
		{"version 2", []string{"PRAGMA user_version = 2"}, "user_version 2"},
		{"version 0 with tables", []string{"CREATE TABLE other (a INTEGER)"}, "user_version 0"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			dir := t.TempDir()
			db, err := sql.Open("sqlite", filepath.Join(dir, dbFileName))
			must(t, err)
			_, err = db.Exec("PRAGMA journal_mode=WAL")
			must(t, err)
			for _, q := range c.setup {
				_, err := db.Exec(q)
				must(t, err)
			}
			must(t, db.Close())
			_, _, err = OpenStore(testCfg(dir))
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("Open error = %v, want one that contains %q", err, c.want)
			}
		})
	}
}

// AC-S10: a second open of the same dir in this process gets ErrLocked; the first store keeps working.
func TestSecondOpenInProcessIsLocked(t *testing.T) {
	dir := t.TempDir()
	s1, _ := mustOpen(t, dir)
	_, _, err := OpenStore(testCfg(dir))
	if !errors.Is(err, ErrLocked) {
		t.Fatalf("second OpenStore error = %v, want ErrLocked", err)
	}
	if !strings.Contains(err.Error(), filepath.Join(dir, dbFileName)) {
		t.Fatalf("ErrLocked message %q does not name the DB path", err)
	}
	must(t, s1.Commit(sampleOps()))
	must(t, s1.Close())
	s2, _, err := OpenStore(testCfg(dir))
	must(t, err)
	must(t, s2.Close())
}

// AC-S10 child. Exits 3 if the open gets ErrLocked.
func TestSQLiteLockChild(t *testing.T) {
	dir := os.Getenv(envLockDir)
	if dir == "" {
		t.Skip("child process helper for AC-S10")
	}
	_, _, err := OpenStore(testCfg(dir))
	switch {
	case errors.Is(err, ErrLocked):
		os.Exit(3)
	case err != nil:
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	os.Exit(0)
}

// AC-S10: a second process gets ErrLocked (exit 3) while the first holds the dir, and succeeds after Close.
func TestSecondProcessIsLocked(t *testing.T) {
	dir := t.TempDir()
	s, _ := mustOpen(t, dir)
	run := func() error {
		cmd := exec.Command(os.Args[0], "-test.run=^TestSQLiteLockChild$")
		cmd.Env = append(os.Environ(), envLockDir+"="+dir)
		return cmd.Run()
	}
	var ee *exec.ExitError
	if err := run(); !errors.As(err, &ee) || ee.ExitCode() != 3 {
		t.Fatalf("child while locked: %v, want exit 3", err)
	}
	must(t, s.Close())
	if err := run(); err != nil {
		t.Fatalf("child after Close: %v, want exit 0", err)
	}
}

// AC-S11: concurrent Ingest and Search under -race. Counts before Close equal counts after reopen.
func TestConcurrentIngestAndSearchCountsSurviveReopen(t *testing.T) {
	dir := t.TempDir()
	a := openWith(t, dir, sqliteLLM(), func(*Config) {})
	ctx := context.Background()
	var wg sync.WaitGroup
	errs := make(chan error, 70)
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			_, err := a.Ingest(ctx, IngestRequest{Scope: "conc", Mode: "sync",
				Text: fmt.Sprintf("Alice works at Acme, round %d.", i)})
			if err != nil {
				errs <- err
			}
		}(i)
	}
	for i := 0; i < 20; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := a.Search(ctx, SearchRequest{Scope: "conc", Question: "Where does Alice work?"}); err != nil {
				errs <- err
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	before := a.Stats("")
	must(t, a.Close())

	b := openWith(t, dir, sqliteLLM(), func(*Config) {})
	after := b.Stats("")
	if before.Entities != after.Entities || before.Episodes != after.Episodes ||
		before.EdgesValid != after.EdgesValid || before.EdgesInvalid != after.EdgesInvalid ||
		before.Scopes != after.Scopes || before.Entities != 2 || before.Episodes != 50 {
		t.Fatalf("counts before close %+v, after reopen %+v", before, after)
	}
}

// AC-S9: after the purge delete, neither goagent.db nor goagent.db-wal holds the name, before or after Close.
func TestPurgeLeavesNoNameInDBFiles(t *testing.T) {
	dir := t.TempDir()
	a := openWith(t, dir, sqliteLLM(), func(*Config) {})
	ctx := context.Background()
	_, err := a.Ingest(ctx, IngestRequest{Scope: "default", Text: "Alice works at Acme."})
	must(t, err)
	alice := entityByNorm(a, "alice")
	if _, err := a.DeleteEntity("default", alice.ID, true); err != nil {
		t.Fatal(err)
	}
	check := func(when string) {
		t.Helper()
		for _, name := range []string{dbFileName, dbFileName + "-wal"} {
			b, err := os.ReadFile(filepath.Join(dir, name))
			if errors.Is(err, fs.ErrNotExist) {
				continue
			}
			must(t, err)
			if bytes.Contains(b, []byte("Alice")) {
				t.Fatalf("%s holds \"Alice\" %s", name, when)
			}
		}
	}
	check("after purge delete")
	must(t, a.Close())
	check("after Close")
}

// AC-S13: old v0.1.0 files are ignored with one warning and left byte-equal.
func TestLegacyFilesIgnoredWithOneWarning(t *testing.T) {
	dir := t.TempDir()
	files := map[string][]byte{
		"wal.jsonl":     []byte("{\"seq\":1,\"ops\":[{\"t\":\"entity\"}]}\n"),
		"snapshot.json": []byte(`{"version":1,"seq":1,"next_id":5}`),
	}
	for name, b := range files {
		must(t, os.WriteFile(filepath.Join(dir, name), b, 0o640))
	}
	var logs bytes.Buffer
	old := log.Writer()
	log.SetOutput(&logs)
	defer log.SetOutput(old)

	a := openWith(t, dir, &FakeLLM{}, func(*Config) {})
	if s := a.Stats(""); s.Entities != 0 || s.Episodes != 0 || s.EdgesValid != 0 {
		t.Fatalf("agent is not empty: %+v", s)
	}
	must(t, a.Close())

	warn := logs.String()
	if n := strings.Count(warn, "ignoring old files"); n != 1 {
		t.Fatalf("warnings = %d, want 1: %q", n, warn)
	}
	if !strings.Contains(warn, "wal.jsonl") || !strings.Contains(warn, "snapshot.json") {
		t.Fatalf("warning does not name both files: %q", warn)
	}
	for name, want := range files {
		got, err := os.ReadFile(filepath.Join(dir, name))
		must(t, err)
		if !bytes.Equal(got, want) {
			t.Fatalf("%s changed", name)
		}
	}
}

// goModRequires returns the require lines of ../go.mod: the direct ones, and all of them.
func goModRequires(t *testing.T) (direct []string, all map[string]bool) {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("..", "go.mod"))
	must(t, err)
	all = map[string]bool{}
	inBlock := false
	for _, line := range strings.Split(string(b), "\n") {
		l := strings.TrimSpace(line)
		var spec string
		switch {
		case l == "require (":
			inBlock = true
			continue
		case inBlock && l == ")":
			inBlock = false
			continue
		case inBlock:
			spec = l
		case strings.HasPrefix(l, "require "):
			spec = strings.TrimPrefix(l, "require ")
		default:
			continue
		}
		f := strings.Fields(spec)
		if len(f) < 2 {
			continue
		}
		all[f[0]] = true
		if !strings.Contains(spec, "// indirect") {
			direct = append(direct, f[0])
		}
	}
	return direct, all
}

// AC-S14: one direct require (the driver), go.sum present, and every module in the build is the
// main module or listed in go.mod.
func TestOneDirectDependencyAndNoOtherModules(t *testing.T) {
	direct, all := goModRequires(t)
	if len(direct) != 1 || direct[0] != "modernc.org/sqlite" {
		t.Fatalf("direct requires = %v, want [modernc.org/sqlite]", direct)
	}
	if _, err := os.Stat(filepath.Join("..", "go.sum")); err != nil {
		t.Fatalf("go.sum: %v", err)
	}
	cmd := exec.Command("go", "list", "-deps", "-f", "{{with .Module}}{{.Path}}{{end}}", "./...")
	cmd.Dir = ".."
	cmd.Env = append(os.Environ(), "CGO_ENABLED=0")
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("go list -deps: %v", err)
	}
	for _, m := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		if m == "" || m == modulePath {
			continue
		}
		if !all[m] {
			t.Errorf("module %s is in the build but not in go.mod", m)
		}
	}
}

// AC-S15: only memory/store.go names the driver, and only memory/store.go names the old files.
func TestDriverAndLegacyNamesOnlyInStore(t *testing.T) {
	err := filepath.WalkDir("..", func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if d.Name() == ".git" {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
			return nil
		}
		rel, err := filepath.Rel("..", path)
		if err != nil {
			return err
		}
		b, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		if rel == filepath.Join("memory", "store.go") {
			return nil
		}
		for _, bad := range []string{"modernc.org/sqlite", "snapshot.json", "wal.jsonl"} {
			if bytes.Contains(b, []byte(bad)) {
				t.Errorf("%s contains %q; only memory/store.go may", rel, bad)
			}
		}
		return nil
	})
	must(t, err)
}

// R1: goagent.db and goagent.db-wal are created with mode 0o640.
func TestDBFilesCreatedWith0640(t *testing.T) {
	dir := t.TempDir()
	s, _ := mustOpen(t, dir)
	must(t, s.Commit(sampleOps()))
	for _, name := range []string{dbFileName, dbFileName + "-wal"} {
		fi, err := os.Stat(filepath.Join(dir, name))
		must(t, err)
		if got := fi.Mode().Perm(); got != 0o640 {
			t.Errorf("%s mode = %o, want 640", name, got)
		}
	}
	must(t, s.Close())
}
