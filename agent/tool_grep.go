package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

const (
	grepModeContent          = "content"
	grepModeFilesWithMatches = "files_with_matches"
	grepModeCount            = "count"
)

type grepTool struct{}

func (t *grepTool) Name() string { return "grep" }
func (t *grepTool) Description() string {
	return "Search file contents in the workspace using a regular expression or literal string. Prefer mode='files_with_matches' or 'count' for broad discovery before requesting matching content lines."
}
func (t *grepTool) IsReadOnly() bool { return true }
func (t *grepTool) Parameters() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"pattern":         map[string]any{"type": "string", "description": "Regex or text pattern to search for"},
			"path":            map[string]any{"type": "string", "description": "Optional file or directory to search (pass an explicit folder path when searching an additional workspace folder)"},
			"include":         map[string]any{"type": "string", "description": "Optional filename glob filter relative to path (e.g. *.go)"},
			"mode":            map[string]any{"type": "string", "enum": []string{grepModeContent, grepModeFilesWithMatches, grepModeCount}, "description": "Output mode: 'content' (default matching lines), 'files_with_matches' (file paths only), or 'count' (match counts per file)"},
			"contextLines":    map[string]any{"type": "integer", "minimum": 0, "maximum": 10, "description": "Lines of surrounding context before and after each match in 'content' mode (0-10)"},
			"caseInsensitive": map[string]any{"type": "boolean", "description": "Case-insensitive matching"},
			"multiline":       map[string]any{"type": "boolean", "description": "Cross-line regex matching"},
			"fixedStrings":    map[string]any{"type": "boolean", "description": "Literal string match"},
			"offset":          map[string]any{"type": "integer", "minimum": 0, "description": "Skip this many matches (lines in 'content' mode, files in 'files_with_matches'/'count' mode) in stable path/line order; use returned nextOffset to continue"},
		},
		"required": []string{"pattern"},
	}
}

func compileGrepRegex(pattern string, caseInsensitive, multiline, fixedStrings bool) (*regexp.Regexp, bool) {
	prefix := ""
	if caseInsensitive {
		prefix += "(?i)"
	}
	if multiline {
		prefix += "(?sm)"
	}
	if fixedStrings {
		return regexp.MustCompile(prefix + regexp.QuoteMeta(pattern)), true
	}
	re, err := regexp.Compile(prefix + pattern)
	if err != nil {
		return regexp.MustCompile(prefix + regexp.QuoteMeta(pattern)), true
	}
	return re, false
}

func (t *grepTool) Execute(ctx context.Context, tc ToolContext, input json.RawMessage) (ToolOutput, error) {
	var args struct {
		Pattern         string `json:"pattern"`
		Path            string `json:"path"`
		Include         string `json:"include"`
		Mode            string `json:"mode"`
		ContextLines    int    `json:"contextLines"`
		CaseInsensitive bool   `json:"caseInsensitive"`
		Multiline       bool   `json:"multiline"`
		FixedStrings    bool   `json:"fixedStrings"`
		Literal         bool   `json:"literal"`
		Offset          int    `json:"offset"`
	}
	if err := json.Unmarshal(input, &args); err != nil {
		return ToolOutput{Title: "grep", IsError: true}, err
	}
	if args.Offset < 0 {
		return ToolOutput{IsError: true}, fmt.Errorf("offset must be nonnegative")
	}
	mode := strings.ToLower(strings.TrimSpace(args.Mode))
	if mode == "" {
		mode = grepModeContent
	}
	switch mode {
	case grepModeContent, grepModeFilesWithMatches, grepModeCount:
	default:
		return ToolOutput{Title: "grep", IsError: true}, fmt.Errorf("unsupported grep mode %q (expected content, files_with_matches, or count)", args.Mode)
	}
	ctxLines := args.ContextLines
	if ctxLines < 0 {
		ctxLines = 0
	} else if ctxLines > 10 {
		ctxLines = 10
	}

	fixedStrings := args.FixedStrings || args.Literal
	re, usedLiteral := compileGrepRegex(args.Pattern, args.CaseInsensitive, args.Multiline, fixedStrings)
	root := tc.WorktreeDir
	if strings.TrimSpace(args.Path) != "" {
		resolved, err := resolveWorkspacePath(tc.WorktreeDir, args.Path, false)
		if err != nil {
			return ToolOutput{Title: args.Pattern, IsError: true}, err
		}
		root = resolved
	}
	realRoot, err := filepath.EvalSymlinks(root)
	if err != nil {
		return ToolOutput{Title: args.Pattern, IsError: true}, err
	}
	rootInfo, err := os.Stat(realRoot)
	if err != nil {
		return ToolOutput{Title: args.Pattern, IsError: true}, err
	}
	if !tc.PermissionVetted {
		if !isRealPathWithin(tc.WorktreeDir, realRoot) {
			return ToolOutput{Title: args.Pattern, IsError: true}, fmt.Errorf("grep path %q resolves outside workspace", args.Path)
		}
		if !rootInfo.IsDir() && (isSensitiveAgentPath(root) || isSensitiveAgentPath(realRoot)) {
			return ToolOutput{Title: args.Pattern, IsError: true}, fmt.Errorf("searching sensitive credential or key file %q is blocked", filepath.Base(realRoot))
		}
	}

	skipped := 0
	const (
		maxGrepFileSize = 2 << 20
		maxContentHits  = 150
		maxFileHits     = 200
		outputBudget    = maxToolOutputBytes - 512
	)
	// WalkDir visits filenames lexically. Keep this order when resuming a page.
	var out strings.Builder
	seen, shown := 0, 0
	hasMore := false

	processCandidates := func(candidates []grepCandidate) error {
		for start := 0; start < len(candidates) && !hasMore; start += grepWorkerChunkSize {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			end := min(len(candidates), start+grepWorkerChunkSize)
			evals := evalGrepCandidatesParallel(ctx, tc.WorktreeDir, candidates[start:end], re, mode, ctxLines, args.Multiline, maxGrepFileSize)
			for _, ev := range evals {
				if ev.err != nil {
					if ctx.Err() != nil {
						return ctx.Err()
					}
					skipped++
					continue
				}
				emitGrepFileEval(ev, mode, ctxLines, args.Offset, maxFileHits, maxContentHits, outputBudget, &seen, &shown, &hasMore, &out)
				if hasMore {
					return fs.SkipAll
				}
			}
		}
		return nil
	}

	if !rootInfo.IsDir() {
		if rootInfo.Size() > maxGrepFileSize {
			skipped++
		} else if rootInfo.Mode().IsRegular() {
			if args.Include == "" || matchGlob(args.Include, filepath.Base(root)) {
				err = processCandidates([]grepCandidate{{displayPath: root, openPath: realRoot, info: rootInfo}})
			}
		}
	} else {
		ignorer := newWorkspaceIgnorer(tc.WorktreeDir, root)
		cleanRealRoot := filepath.Clean(realRoot)
		cleanRoot := filepath.Clean(root)
		var candidates []grepCandidate
		var rgCh <-chan rgPrefilterResult
		rgCtx, rgCancel := context.WithCancel(ctx)
		defer rgCancel()

		err = filepath.WalkDir(root, func(p string, d fs.DirEntry, walkErr error) error {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			if walkErr != nil {
				skipped++
				return nil
			}
			if d.IsDir() {
				if p != root {
					if shouldSkipSearchDir(d.Name()) {
						return filepath.SkipDir
					}
					if ignorer != nil && ignorer.IsIgnored(p, true) && !ignorer.CanReincludeUnderDir(p) {
						return filepath.SkipDir
					}
				}
				ignorer.EnterDir(p)
				return nil
			}
			if isSensitiveAgentPathLexical(p) {
				return nil
			}
			if ignorer != nil && ignorer.IsIgnored(p, false) {
				return nil
			}
			if args.Include != "" {
				relInc, relErr := filepath.Rel(root, p)
				relIncSlash := d.Name()
				if relErr == nil && relInc != "." {
					relIncSlash = filepath.ToSlash(relInc)
				}
				if !matchGlob(args.Include, relIncSlash) {
					return nil
				}
			}
			isSym := d.Type()&fs.ModeSymlink != 0
			var openPath string
			var info os.FileInfo
			if isSym {
				realFile, rErr := filepath.EvalSymlinks(p)
				if rErr != nil {
					skipped++
					return nil
				}
				if !isLexicalPathWithin(realRoot, realFile) || hasSkippedSearchSegment(realRoot, realFile) {
					return nil
				}
				if isSensitiveAgentPathLexical(realFile) {
					return nil
				}
				realSt, sErr := os.Stat(realFile)
				if sErr != nil || realSt.Size() > maxGrepFileSize {
					skipped++
					return nil
				}
				if !realSt.Mode().IsRegular() {
					return nil
				}
				openPath = filepath.Clean(realFile)
				info = realSt
			} else {
				if !d.Type().IsRegular() {
					return nil
				}
				st, sErr := d.Info()
				if sErr != nil || st.Size() > maxGrepFileSize {
					skipped++
					return nil
				}
				if cleanRealRoot != cleanRoot {
					if relP, rErr := filepath.Rel(cleanRoot, p); rErr == nil {
						openPath = filepath.Clean(filepath.Join(cleanRealRoot, relP))
					} else {
						openPath = filepath.Clean(p)
					}
				} else {
					openPath = filepath.Clean(p)
				}
				if isSensitiveAgentPathLexical(openPath) {
					return nil
				}
				info = st
			}
			candidates = append(candidates, grepCandidate{
				displayPath: p,
				openPath:    openPath,
				info:        info,
				isSymlink:   isSym,
			})
			if len(candidates) == rgPrefilterThreshold+1 && rgCh == nil {
				rgCh = startRGPrefilter(rgCtx, cleanRealRoot, args.Pattern, args.CaseInsensitive, args.Multiline, usedLiteral, maxGrepFileSize)
			}
			return nil
		})
		if err == nil {
			if rgCh != nil {
				select {
				case rgRes := <-rgCh:
					if rgRes.ok {
						filtered := make([]grepCandidate, 0, len(rgRes.matched)+4)
						for _, c := range candidates {
							if c.isSymlink || rgRes.matched[c.openPath] {
								filtered = append(filtered, c)
							}
						}
						candidates = filtered
					}
				case <-ctx.Done():
					err = ctx.Err()
				}
			}
			if err == nil {
				err = processCandidates(candidates)
			}
		}
	}

	if err != nil && err != fs.SkipAll {
		return ToolOutput{IsError: true}, err
	}
	meta := map[string]any{}
	if shown == 0 {
		if args.Offset > 0 {
			out.WriteString("(no more matches at this offset)")
		} else if skipped > 0 {
			out.WriteString("(no matches in scanned files)")
		} else {
			out.WriteString("(no matches found)")
		}
	}
	if hasMore {
		next := args.Offset + shown
		meta["nextOffset"] = next
		fmt.Fprintf(&out, "\n(truncated; repeat grep with the same options and offset=%d)", next)
	}
	if skipped > 0 {
		meta["skippedFiles"] = skipped
		fmt.Fprintf(&out, "\n(incomplete scan: %d oversized, unreadable or changed entries skipped)", skipped)
	}
	return ToolOutput{Title: args.Pattern, Output: out.String(), Metadata: meta}, nil
}

func readValidatedGrepBytes(path string, expected fs.FileInfo, maxBytes int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !st.Mode().IsRegular() || !os.SameFile(st, expected) || st.Size() > maxBytes {
		return nil, fmt.Errorf("file changed before scan")
	}
	data, err := io.ReadAll(io.LimitReader(f, maxBytes+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > maxBytes {
		return nil, fmt.Errorf("file grew during scan")
	}
	if bytes.IndexByte(data, 0) >= 0 {
		return nil, nil
	}
	return data, nil
}
