package agent

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"sync"

	"github.com/hoxiai/hoxi-agent/subproc"
)

const (
	rgPrefilterThreshold = 64
	maxRGStdoutBytes     = 4 << 20
	grepWorkerChunkSize  = 32
)

var (
	rgPathOnce     sync.Once
	rgPathCached   string
	rgBinaryLookup = func() string {
		rgPathOnce.Do(func() {
			if p, err := exec.LookPath("rg"); err == nil {
				rgPathCached = p
			}
		})
		return rgPathCached
	}
)

var rgSkippedDirGlobs = []string{
	"!.git/**", "!node_modules/**", "!dist/**", "!build/**", "!.hoxi/**", "!.opencode/**",
	"!target/**", "!.dart_tool/**", "!.next/**", "!.nuxt/**", "!.svelte-kit/**", "!.turbo/**",
	"!coverage/**", "!vendor/**", "!.venv/**", "!venv/**", "!__pycache__/**",
	"!.pytest_cache/**", "!.mypy_cache/**", "!.gradle/**", "!Pods/**",
}

type grepCandidate struct {
	displayPath string
	openPath    string
	info        os.FileInfo
	isSymlink   bool
}

type rgPrefilterResult struct {
	matched map[string]bool
	ok      bool
}

// startRGPrefilter launches ripgrep in --files-with-matches mode to rapidly
// prune non-matching files on medium/large directories. The caller always
// intersects results with the security-vetted WalkDir candidate list so path
// boundaries, sensitive-file guards, gitignore semantics, and skippedFiles
// accounting remain exact.
func startRGPrefilter(
	ctx context.Context,
	realRoot string,
	pattern string,
	caseInsensitive, multiline, fixedStrings bool,
	maxFileSize int64,
) <-chan rgPrefilterResult {
	ch := make(chan rgPrefilterResult, 1)
	rgBin := rgBinaryLookup()
	if rgBin == "" || pattern == "" {
		ch <- rgPrefilterResult{}
		return ch
	}
	go func() {
		matched, ok := runRGPrefilter(ctx, rgBin, realRoot, pattern, caseInsensitive, multiline, fixedStrings, maxFileSize)
		ch <- rgPrefilterResult{matched: matched, ok: ok}
	}()
	return ch
}

func runRGPrefilter(
	ctx context.Context,
	rgBin, realRoot, pattern string,
	caseInsensitive, multiline, fixedStrings bool,
	maxFileSize int64,
) (map[string]bool, bool) {
	args := []string{
		"--files-with-matches",
		"--null",
		"--no-config",
		"--no-follow",
		"--no-require-git",
		"--no-ignore-parent",
		"--no-ignore-global",
		"--no-ignore-dot",
		"--hidden",
		"--crlf",
		fmt.Sprintf("--max-filesize=%d", maxFileSize),
	}
	for _, g := range rgSkippedDirGlobs {
		args = append(args, "-g", g)
	}
	if caseInsensitive {
		args = append(args, "-i")
	}
	if fixedStrings {
		args = append(args, "-F")
	}
	if multiline {
		args = append(args, "-U", "--multiline-dotall")
	}
	args = append(args, "--", pattern, realRoot)

	cmd := subproc.CommandContext(ctx, rgBin, args...)
	var stdout bytes.Buffer
	cmd.Stdout = &limitedBufferWriter{buf: &stdout, max: maxRGStdoutBytes}
	cmd.Stderr = io.Discard

	err := cmd.Run()
	if err != nil {
		var exitErr *exec.ExitError
		if !errors.As(err, &exitErr) || exitErr.ExitCode() != 1 {
			// Exit code 1 means "no matches found" (valid). Exit code 2 or any
			// spawn/context error falls back to the Go worker pool.
			return nil, false
		}
	}
	if stdout.Len() >= maxRGStdoutBytes {
		return nil, false
	}

	raw := stdout.Bytes()
	matched := make(map[string]bool)
	for len(raw) > 0 {
		entry, rest, found := bytes.Cut(raw, []byte{0})
		if len(entry) > 0 {
			p := filepath.Clean(string(entry))
			matched[p] = true
		}
		if !found {
			break
		}
		raw = rest
	}
	return matched, true
}

type limitedBufferWriter struct {
	buf *bytes.Buffer
	max int
}

func (w *limitedBufferWriter) Write(p []byte) (int, error) {
	rem := w.max - w.buf.Len()
	if rem > 0 {
		if len(p) <= rem {
			_, _ = w.buf.Write(p)
		} else {
			_, _ = w.buf.Write(p[:rem])
		}
	}
	return len(p), nil
}

type grepFileEval struct {
	rel         string
	matched     bool
	count       int
	contentRows []grepContentHit
	rawLines    [][]byte
	err         error
}

type grepContentHit struct {
	lineIdx   int // 0-based start line index in rawLines
	endLine   int // 0-based inclusive end line index (equals lineIdx for single-line matches)
	colStart  int // byte offset within start line
	colEnd    int // byte end offset within start line
	multiText string
}

func grepWorkerCount(n int) int {
	w := runtime.GOMAXPROCS(0)
	if w < 2 {
		w = 2
	}
	if w > 8 {
		w = 8
	}
	if n < w {
		w = n
	}
	if w < 1 {
		w = 1
	}
	return w
}

func evalGrepCandidatesParallel(
	ctx context.Context,
	worktreeDir string,
	candidates []grepCandidate,
	re *regexp.Regexp,
	mode string,
	ctxLines int,
	multiline bool,
	maxFileSize int64,
) []grepFileEval {
	results := make([]grepFileEval, len(candidates))
	if len(candidates) == 0 {
		return results
	}
	workers := grepWorkerCount(len(candidates))
	if workers == 1 || len(candidates) < 4 {
		for i, c := range candidates {
			results[i] = evalSingleGrepCandidate(ctx, worktreeDir, c, re, mode, ctxLines, multiline, maxFileSize)
		}
		return results
	}
	jobs := make(chan int, len(candidates))
	for i := range candidates {
		jobs <- i
	}
	close(jobs)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for idx := range jobs {
				if ctx.Err() != nil {
					results[idx] = grepFileEval{err: ctx.Err()}
					continue
				}
				results[idx] = evalSingleGrepCandidate(ctx, worktreeDir, candidates[idx], re, mode, ctxLines, multiline, maxFileSize)
			}
		}()
	}
	wg.Wait()
	return results
}

func evalSingleGrepCandidate(
	ctx context.Context,
	worktreeDir string,
	c grepCandidate,
	re *regexp.Regexp,
	mode string,
	ctxLines int,
	multiline bool,
	maxFileSize int64,
) grepFileEval {
	rel, err := filepath.Rel(worktreeDir, c.displayPath)
	if err != nil || strings.HasPrefix(rel, "..") {
		rel = c.displayPath
	}
	rel = filepath.ToSlash(rel)

	data, err := readValidatedGrepBytes(c.openPath, c.info, maxFileSize)
	if err != nil {
		return grepFileEval{rel: rel, err: err}
	}
	if len(data) == 0 {
		return grepFileEval{rel: rel}
	}
	if multiline {
		return evalMultilineGrepData(ctx, rel, data, re, mode, ctxLines)
	}
	return evalLineGrepData(ctx, rel, data, re, mode, ctxLines)
}

func evalLineGrepData(ctx context.Context, rel string, data []byte, re *regexp.Regexp, mode string, ctxLines int) grepFileEval {
	ev := grepFileEval{rel: rel}
	switch mode {
	case grepModeFilesWithMatches:
		for len(data) > 0 {
			if err := ctx.Err(); err != nil {
				ev.err = err
				return ev
			}
			line, rest, _ := bytes.Cut(data, []byte{'\n'})
			if re.FindIndex(bytes.TrimSuffix(line, []byte{'\r'})) != nil {
				ev.matched = true
				return ev
			}
			data = rest
		}
		return ev
	case grepModeCount:
		for len(data) > 0 {
			if err := ctx.Err(); err != nil {
				ev.err = err
				return ev
			}
			line, rest, _ := bytes.Cut(data, []byte{'\n'})
			if re.FindIndex(bytes.TrimSuffix(line, []byte{'\r'})) != nil {
				ev.count++
			}
			data = rest
		}
		ev.matched = ev.count > 0
		return ev
	default: // grepModeContent
		rawLines := splitNormalizedGrepLines(data)
		var hits []grepContentHit
		for i, line := range rawLines {
			if err := ctx.Err(); err != nil {
				ev.err = err
				return ev
			}
			if loc := re.FindIndex(line); loc != nil {
				hits = append(hits, grepContentHit{
					lineIdx:  i,
					endLine:  i,
					colStart: loc[0],
					colEnd:   loc[1],
				})
			}
		}
		if len(hits) == 0 {
			return ev
		}
		ev.matched = true
		ev.contentRows = hits
		ev.rawLines = rawLines
		return ev
	}
}

func evalMultilineGrepData(ctx context.Context, rel string, data []byte, re *regexp.Regexp, mode string, ctxLines int) grepFileEval {
	ev := grepFileEval{rel: rel}
	if err := ctx.Err(); err != nil {
		ev.err = err
		return ev
	}
	normalized := bytes.ReplaceAll(data, []byte("\r\n"), []byte("\n"))
	switch mode {
	case grepModeFilesWithMatches:
		ev.matched = re.FindIndex(normalized) != nil
		return ev
	case grepModeCount:
		locs := re.FindAllIndex(normalized, -1)
		ev.count = len(locs)
		ev.matched = ev.count > 0
		return ev
	default: // grepModeContent
		locs := re.FindAllIndex(normalized, -1)
		if len(locs) == 0 {
			return ev
		}
		rawLines := splitNormalizedGrepLines(normalized)
		lineStarts := computeLineStarts(normalized)
		hits := make([]grepContentHit, 0, len(locs))
		for _, loc := range locs {
			if err := ctx.Err(); err != nil {
				ev.err = err
				return ev
			}
			startIdx := lineIndexForByteOffset(lineStarts, loc[0])
			endOffset := loc[1]
			if endOffset > loc[0] {
				endOffset--
			}
			endIdx := lineIndexForByteOffset(lineStarts, endOffset)
			if endIdx < startIdx {
				endIdx = startIdx
			}
			if endIdx >= len(rawLines) {
				endIdx = len(rawLines) - 1
			}
			if startIdx >= len(rawLines) {
				continue
			}
			colStart := loc[0] - lineStarts[startIdx]
			if colStart < 0 {
				colStart = 0
			}
			colEnd := colStart
			if startIdx == endIdx {
				colEnd = loc[1] - lineStarts[startIdx]
				if colEnd > len(rawLines[startIdx]) {
					colEnd = len(rawLines[startIdx])
				}
			} else {
				colEnd = len(rawLines[startIdx])
			}
			hits = append(hits, grepContentHit{
				lineIdx:  startIdx,
				endLine:  endIdx,
				colStart: colStart,
				colEnd:   colEnd,
			})
		}
		if len(hits) == 0 {
			return ev
		}
		ev.matched = true
		ev.contentRows = hits
		ev.rawLines = rawLines
		return ev
	}
}

func splitNormalizedGrepLines(data []byte) [][]byte {
	rawLines := bytes.Split(data, []byte{'\n'})
	if len(rawLines) > 0 && len(rawLines[len(rawLines)-1]) == 0 {
		rawLines = rawLines[:len(rawLines)-1]
	}
	for i := range rawLines {
		rawLines[i] = bytes.TrimSuffix(rawLines[i], []byte{'\r'})
	}
	return rawLines
}

func computeLineStarts(data []byte) []int {
	starts := []int{0}
	for i, b := range data {
		if b == '\n' && i+1 < len(data) {
			starts = append(starts, i+1)
		}
	}
	return starts
}

func lineIndexForByteOffset(starts []int, offset int) int {
	lo, hi := 0, len(starts)-1
	for lo < hi {
		mid := (lo + hi + 1) / 2
		if starts[mid] <= offset {
			lo = mid
		} else {
			hi = mid - 1
		}
	}
	return lo
}

func emitGrepFileEval(
	ev grepFileEval,
	mode string,
	ctxLines, offset, maxFileHits, maxContentHits, outputBudget int,
	seen, shown *int,
	hasMore *bool,
	out *strings.Builder,
) {
	if !ev.matched {
		return
	}
	switch mode {
	case grepModeFilesWithMatches:
		if *seen < offset {
			*seen++
			return
		}
		row := ev.rel + "\n"
		if *shown == maxFileHits || (*shown > 0 && out.Len()+len(row) > outputBudget) {
			*hasMore = true
			return
		}
		out.WriteString(row)
		*shown++
	case grepModeCount:
		if *seen < offset {
			*seen++
			return
		}
		row := fmt.Sprintf("%s:%d\n", ev.rel, ev.count)
		if *shown == maxFileHits || (*shown > 0 && out.Len()+len(row) > outputBudget) {
			*hasMore = true
			return
		}
		out.WriteString(row)
		*shown++
	default: // grepModeContent
		if ctxLines == 0 {
			for _, m := range ev.contentRows {
				if *seen < offset {
					*seen++
					continue
				}
				var chunk strings.Builder
				if m.endLine > m.lineIdx {
					maxSpan := min(m.endLine, m.lineIdx+7)
					for ln := m.lineIdx; ln <= maxSpan; ln++ {
						if ln == m.lineIdx {
							fmt.Fprintf(&chunk, "%s:%d: %s\n", ev.rel, ln+1, formatGrepMatchSnippet(ev.rawLines[ln], m.colStart, m.colEnd, maxGrepSnippetBytes))
						} else {
							fmt.Fprintf(&chunk, "%s:%d: %s\n", ev.rel, ln+1, formatGrepMatchSnippet(ev.rawLines[ln], 0, 0, maxGrepSnippetBytes))
						}
					}
					if m.endLine > maxSpan {
						fmt.Fprintf(&chunk, "%s:%d: ... (+%d more matched lines)\n", ev.rel, maxSpan+2, m.endLine-maxSpan)
					}
				} else {
					fmt.Fprintf(&chunk, "%s:%d: %s\n", ev.rel, m.lineIdx+1, formatGrepMatchSnippet(ev.rawLines[m.lineIdx], m.colStart, m.colEnd, maxGrepSnippetBytes))
				}
				row := chunk.String()
				if *shown == maxContentHits || (*shown > 0 && out.Len()+len(row) > outputBudget) {
					*hasMore = true
					return
				}
				out.WriteString(row)
				*shown++
			}
			return
		}

		lastEmittedLine := -1
		for mPos, m := range ev.contentRows {
			if *seen < offset {
				*seen++
				continue
			}
			winStart := max(0, m.lineIdx-ctxLines)
			winEnd := min(len(ev.rawLines)-1, m.endLine+ctxLines)
			if mPos > 0 {
				winStart = max(winStart, ev.contentRows[mPos-1].endLine+1)
			}
			if mPos+1 < len(ev.contentRows) {
				winEnd = min(winEnd, ev.contentRows[mPos+1].lineIdx-1)
			}

			var chunk strings.Builder
			if lastEmittedLine >= 0 && winStart > lastEmittedLine+1 {
				chunk.WriteString("--\n")
			}
			from := winStart
			if lastEmittedLine >= from {
				from = lastEmittedLine + 1
			}
			for ln := from; ln <= winEnd; ln++ {
				if ln >= m.lineIdx && ln <= m.endLine {
					if ln == m.lineIdx {
						fmt.Fprintf(&chunk, "%s:%d: %s\n", ev.rel, ln+1, formatGrepMatchSnippet(ev.rawLines[ln], m.colStart, m.colEnd, maxGrepSnippetBytes))
					} else {
						fmt.Fprintf(&chunk, "%s:%d: %s\n", ev.rel, ln+1, formatGrepMatchSnippet(ev.rawLines[ln], 0, 0, maxGrepSnippetBytes))
					}
				} else {
					fmt.Fprintf(&chunk, "%s-%d- %s\n", ev.rel, ln+1, formatGrepMatchSnippet(ev.rawLines[ln], 0, 0, maxGrepSnippetBytes))
				}
			}
			row := chunk.String()
			if *shown == maxContentHits || (*shown > 0 && out.Len()+len(row) > outputBudget) {
				*hasMore = true
				return
			}
			out.WriteString(row)
			lastEmittedLine = winEnd
			*shown++
		}
	}
}
