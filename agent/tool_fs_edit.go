package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

type writeTool struct{}

func (t *writeTool) Name() string        { return "write" }
func (t *writeTool) IsReadOnly() bool    { return false }
func (t *writeTool) Description() string { return "Create or overwrite a file inside the workspace." }
func (t *writeTool) Parameters() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"filePath": map[string]any{"type": "string", "description": "Workspace path to write"},
			"content":  map[string]any{"type": "string", "description": "Full file content"},
		},
		"required": []string{"filePath", "content"},
	}
}

func (t *writeTool) Execute(ctx context.Context, tc ToolContext, input json.RawMessage) (ToolOutput, error) {
	var args struct {
		FilePath string  `json:"filePath"`
		Path     string  `json:"path"`
		Content  *string `json:"content"`
	}
	if err := json.Unmarshal(input, &args); err != nil {
		return ToolOutput{Title: "write", IsError: true}, err
	}
	p := strings.TrimSpace(args.FilePath)
	if p == "" {
		p = strings.TrimSpace(args.Path)
	}
	if args.Content == nil {
		return ToolOutput{Title: p, IsError: true}, fmt.Errorf("content is required (pass empty string \"\" explicitly to create an empty file)")
	}
	contentStr := *args.Content
	target, err := resolveWorkspacePath(tc.WorktreeDir, p, !tc.PermissionVetted)
	if err != nil {
		return ToolOutput{Title: p, IsError: true}, err
	}
	if !tc.PermissionVetted && isSensitiveAgentPath(target) {
		return ToolOutput{Title: p, IsError: true}, fmt.Errorf("writing sensitive credential or key file %q is blocked", filepath.Base(target))
	}
	release, peerModified, err := coordinateFileMutation(ctx, tc, []string{target}, map[string]string{target: p})
	if err != nil {
		return ToolOutput{Title: p, IsError: true}, err
	}
	defer release()
	if err := tc.FileRevisions.CheckWrite(target, p); err != nil {
		return ToolOutput{Title: p, IsError: true}, err
	}
	prevBytes, prevErr := os.ReadFile(target)
	if peerModified(target) && prevErr == nil && len(prevBytes) > 0 {
		if err := checkEditWithPeerGuard(tc.FileRevisions, target, p, prevBytes, true); err != nil {
			return ToolOutput{Title: p, IsError: true}, err
		}
	}
	var beforeText string
	if prevErr == nil {
		beforeText = string(prevBytes)
	}
	if err := checkEditOmissionPlaceholders(p, beforeText, contentStr); err != nil {
		return ToolOutput{Title: p, IsError: true}, err
	}
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		return ToolOutput{Title: p, IsError: true}, err
	}
	contentBytes := []byte(contentStr)
	if err := writeAtomicFile(target, contentBytes); err != nil {
		return ToolOutput{Title: p, IsError: true}, err
	}
	tc.FileRevisions.RecordBytes(target, contentBytes)
	recordCompletedFileEdit(tc, target)
	release()
	out := fmt.Sprintf("wrote %d bytes to %s", len(contentStr), p)
	if tc.Diagnostics != nil {
		if diag := strings.TrimSpace(tc.Diagnostics(ctx, tc.WorktreeDir, target)); diag != "" {
			out += "\n\nDiagnostics:\n" + diag
		}
	}
	out = appendSubdirectoryRules(tc, target, out)
	return ToolOutput{
		Title:    p,
		Output:   out,
		Metadata: buildSingleFileDiffMeta(tc.WorktreeDir, target, beforeText, contentStr),
	}, nil
}

type editTool struct{}

func (t *editTool) Name() string { return "edit" }
func (t *editTool) Description() string {
	return "Replace a target text block in an existing workspace file with progressive whitespace/indent matching."
}
func (t *editTool) IsReadOnly() bool { return false }
func (t *editTool) Parameters() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"filePath":   map[string]any{"type": "string", "description": "Workspace file path"},
			"oldString":  map[string]any{"type": "string", "description": "Exact or near-exact text block to replace"},
			"newString":  map[string]any{"type": "string", "description": "Replacement text block"},
			"replaceAll": map[string]any{"type": "boolean", "description": "Replace all occurrences"},
		},
		"required": []string{"filePath", "oldString", "newString"},
	}
}

func (t *editTool) Execute(ctx context.Context, tc ToolContext, input json.RawMessage) (ToolOutput, error) {
	var args struct {
		FilePath   string `json:"filePath"`
		Path       string `json:"path"`
		OldString  string `json:"oldString"`
		NewString  string `json:"newString"`
		ReplaceAll bool   `json:"replaceAll"`
	}
	if err := json.Unmarshal(input, &args); err != nil {
		return ToolOutput{Title: "edit", IsError: true}, err
	}
	p := strings.TrimSpace(args.FilePath)
	if p == "" {
		p = strings.TrimSpace(args.Path)
	}
	target, err := resolveWorkspacePath(tc.WorktreeDir, p, !tc.PermissionVetted)
	if err != nil {
		return ToolOutput{Title: p, IsError: true}, err
	}
	if !tc.PermissionVetted && isSensitiveAgentPath(target) {
		return ToolOutput{Title: p, IsError: true}, fmt.Errorf("editing sensitive credential or key file %q is blocked", filepath.Base(target))
	}
	release, peerModified, err := coordinateFileMutation(ctx, tc, []string{target}, map[string]string{target: p})
	if err != nil {
		return ToolOutput{Title: p, IsError: true}, err
	}
	defer release()
	raw, err := os.ReadFile(target)
	if err != nil {
		return ToolOutput{Title: p, IsError: true}, err
	}
	if err := checkEditWithPeerGuard(tc.FileRevisions, target, p, raw, peerModified(target)); err != nil {
		return ToolOutput{Title: p, IsError: true}, err
	}
	useCRLF := strings.Contains(string(raw), "\r\n")
	src := strings.ReplaceAll(string(raw), "\r\n", "\n")
	oldStr := strings.ReplaceAll(args.OldString, "\r\n", "\n")
	newStr := strings.ReplaceAll(args.NewString, "\r\n", "\n")

	if oldStr == "" {
		return ToolOutput{Title: p, IsError: true}, fmt.Errorf("oldString cannot be empty")
	}
	if err := checkEditOmissionPlaceholders(p, oldStr, newStr); err != nil {
		return ToolOutput{Title: p, IsError: true}, err
	}
	updated, startLine, err := applyProgressiveEdit(src, oldStr, newStr, args.ReplaceAll)
	if err != nil {
		return ToolOutput{Title: p, IsError: true}, err
	}
	if useCRLF {
		updated = strings.ReplaceAll(updated, "\n", "\r\n")
	}
	updatedBytes := []byte(updated)
	if err := writeAtomicFile(target, updatedBytes); err != nil {
		return ToolOutput{Title: p, IsError: true}, err
	}
	tc.FileRevisions.RecordTargetedEdit(target, raw, updatedBytes)
	recordCompletedFileEdit(tc, target)
	release()
	snippet := numberedExcerpt(strings.ReplaceAll(updated, "\r\n", "\n"), startLine, 12)
	out := fmt.Sprintf("edited %s around line %d:\n%s", p, startLine, snippet)
	if tc.Diagnostics != nil {
		if diag := strings.TrimSpace(tc.Diagnostics(ctx, tc.WorktreeDir, target)); diag != "" {
			out += "\n\nDiagnostics:\n" + diag
		}
	}
	out = appendSubdirectoryRules(tc, target, out)
	return ToolOutput{
		Title:    p,
		Output:   out,
		Metadata: buildSingleFileDiffMeta(tc.WorktreeDir, target, string(raw), updated),
	}, nil
}

func applyProgressiveEdit(src, oldStr, newStr string, replaceAll bool) (string, int, error) {
	if count := strings.Count(src, oldStr); count > 0 {
		if count > 1 && !replaceAll {
			return "", 0, fmt.Errorf("oldString matched %d locations; include more surrounding lines or set replaceAll=true", count)
		}
		idx := strings.Index(src, oldStr)
		startLine := 1 + strings.Count(src[:idx], "\n")
		if replaceAll {
			return strings.ReplaceAll(src, oldStr, newStr), startLine, nil
		}
		return src[:idx] + newStr + src[idx+len(oldStr):], startLine, nil
	}

	srcLines := strings.Split(src, "\n")
	oldLines := strings.Split(oldStr, "\n")
	newLines := strings.Split(newStr, "\n")

	type matchSpan struct {
		start int
		end   int
	}
	findMatches := func(norm func(string) string) []matchSpan {
		var spans []matchSpan
		if len(oldLines) == 0 || len(oldLines) > len(srcLines) {
			return nil
		}
		for i := 0; i <= len(srcLines)-len(oldLines); i++ {
			ok := true
			for j := range oldLines {
				if norm(srcLines[i+j]) != norm(oldLines[j]) {
					ok = false
					break
				}
			}
			if ok {
				spans = append(spans, matchSpan{start: i, end: i + len(oldLines)})
			}
		}
		return spans
	}

	trimmedMatch := false
	spans := findMatches(func(s string) string { return strings.TrimRight(s, " \t") })
	if len(spans) == 0 {
		spans = findMatches(strings.TrimSpace)
		trimmedMatch = len(spans) > 0
	}
	if len(spans) == 0 {
		spans = findMatches(normalizePatchUnicodePunct)
		trimmedMatch = len(spans) > 0
	}
	if len(spans) == 0 {
		hint := editMismatchHint(srcLines, oldLines)
		return "", 0, fmt.Errorf("oldString not found in file; read the target lines first to confirm exact content%s", hint)
	}
	if len(spans) > 1 && !replaceAll {
		var lineNums []string
		for _, sp := range spans {
			lineNums = append(lineNums, fmt.Sprintf("%d", sp.start+1))
		}
		return "", 0, fmt.Errorf("oldString matched %d locations (lines %s); provide more context", len(spans), strings.Join(lineNums, ", "))
	}

	var out []string
	cursor := 0
	for _, sp := range spans {
		out = append(out, srcLines[cursor:sp.start]...)
		repl := newLines
		if trimmedMatch {
			repl = rebaseMatchedIndentation(srcLines[sp.start:sp.end], oldLines, newLines)
		}
		out = append(out, repl...)
		cursor = sp.end
		if !replaceAll {
			break
		}
	}
	out = append(out, srcLines[cursor:]...)
	return strings.Join(out, "\n"), spans[0].start + 1, nil
}

func leadingHorizWS(s string) string {
	i := 0
	for i < len(s) && (s[i] == ' ' || s[i] == '\t') {
		i++
	}
	return s[:i]
}

func commonLeadingIndent(lines []string) (string, bool) {
	hasNonEmpty := false
	prefix := ""
	for _, line := range lines {
		if strings.TrimSpace(line) == "" {
			continue
		}
		ws := leadingHorizWS(line)
		if !hasNonEmpty {
			prefix = ws
			hasNonEmpty = true
			continue
		}
		limit := min(len(prefix), len(ws))
		k := 0
		for k < limit && prefix[k] == ws[k] {
			k++
		}
		prefix = prefix[:k]
	}
	return prefix, hasNonEmpty
}

func allNonEmptyHavePrefix(lines []string, prefix string) bool {
	if prefix == "" {
		return true
	}
	for _, line := range lines {
		if strings.TrimSpace(line) == "" {
			continue
		}
		if !strings.HasPrefix(line, prefix) {
			return false
		}
	}
	return true
}

func rebaseMatchedIndentation(srcSpan, oldLines, newLines []string) []string {
	srcIndent, okSrc := commonLeadingIndent(srcSpan)
	oldIndent, okOld := commonLeadingIndent(oldLines)
	if !okSrc || !okOld || srcIndent == oldIndent {
		return newLines
	}
	if !allNonEmptyHavePrefix(newLines, oldIndent) {
		return newLines
	}
	if oldIndent == "" && srcIndent != "" && allNonEmptyHavePrefix(newLines, srcIndent) {
		return newLines
	}
	trimLen := len(oldIndent)
	rebased := make([]string, len(newLines))
	for i, line := range newLines {
		if strings.TrimSpace(line) == "" {
			rebased[i] = line
		} else {
			rebased[i] = srcIndent + line[trimLen:]
		}
	}
	return rebased
}

func numberedExcerpt(src string, centerLine, radius int) string {
	lines := strings.Split(src, "\n")
	start := max(1, centerLine-2)
	end := min(len(lines), centerLine+radius)
	var b strings.Builder
	for i := start; i <= end; i++ {
		fmt.Fprintf(&b, "%d: %s\n", i, lines[i-1])
	}
	return b.String()
}

func writeAtomicFile(target string, data []byte) error {
	return writeAtomicFileMode(target, data, 0)
}

func writeAtomicFileMode(target string, data []byte, explicitMode os.FileMode) error {
	// If target is an existing in-workspace symlink (already vetted by
	// resolveWorkspacePath), write atomically to its resolved real target so
	// os.Rename updates the target file instead of replacing the symlink with
	// a detached copy.
	if lst, lErr := os.Lstat(target); lErr == nil && lst.Mode()&os.ModeSymlink != 0 {
		if real, rErr := filepath.EvalSymlinks(target); rErr == nil && real != "" {
			target = real
		}
	}
	mode := explicitMode.Perm()
	if mode == 0 {
		if st, err := os.Stat(target); err == nil && st.Mode().IsRegular() {
			mode = st.Mode().Perm()
		} else {
			mode = 0o644
		}
	}
	dir := filepath.Dir(target)
	tmp, err := os.CreateTemp(dir, ".hoxi-edit-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpName)
		}
	}()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	chmodErr := tmp.Chmod(mode)
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if chmodErr != nil {
		if err := os.Chmod(tmpName, mode); err != nil {
			return err
		}
	}
	if err := os.Rename(tmpName, target); err != nil {
		return err
	}
	cleanup = false
	return nil
}

type multiEditTool struct{}

func (t *multiEditTool) Name() string { return "multiedit" }
func (t *multiEditTool) Description() string {
	return "Apply multiple ordered edits to a single file atomically in one pass, running post-edit diagnostics once."
}
func (t *multiEditTool) IsReadOnly() bool { return false }
func (t *multiEditTool) Parameters() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"filePath": map[string]any{"type": "string", "description": "Workspace file path"},
			"edits": map[string]any{
				"type":        "array",
				"description": "Ordered list of text replacements applied sequentially to the file",
				"items": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"oldString":  map[string]any{"type": "string", "description": "Target text block to replace"},
						"newString":  map[string]any{"type": "string", "description": "Replacement text block"},
						"replaceAll": map[string]any{"type": "boolean", "description": "Replace all occurrences"},
					},
					"required": []string{"oldString", "newString"},
				},
			},
		},
		"required": []string{"filePath", "edits"},
	}
}

func (t *multiEditTool) Execute(ctx context.Context, tc ToolContext, input json.RawMessage) (ToolOutput, error) {
	var args struct {
		FilePath string `json:"filePath"`
		Path     string `json:"path"`
		Edits    []struct {
			OldString  string `json:"oldString"`
			NewString  string `json:"newString"`
			ReplaceAll bool   `json:"replaceAll"`
		} `json:"edits"`
	}
	if err := json.Unmarshal(input, &args); err != nil {
		return ToolOutput{Title: "multiedit", IsError: true}, err
	}
	p := strings.TrimSpace(args.FilePath)
	if p == "" {
		p = strings.TrimSpace(args.Path)
	}
	if len(args.Edits) == 0 {
		return ToolOutput{Title: p, IsError: true}, fmt.Errorf("edits array cannot be empty")
	}
	target, err := resolveWorkspacePath(tc.WorktreeDir, p, !tc.PermissionVetted)
	if err != nil {
		return ToolOutput{Title: p, IsError: true}, err
	}
	if !tc.PermissionVetted && isSensitiveAgentPath(target) {
		return ToolOutput{Title: p, IsError: true}, fmt.Errorf("editing sensitive credential or key file %q is blocked", filepath.Base(target))
	}
	release, peerModified, err := coordinateFileMutation(ctx, tc, []string{target}, map[string]string{target: p})
	if err != nil {
		return ToolOutput{Title: p, IsError: true}, err
	}
	defer release()
	raw, err := os.ReadFile(target)
	if err != nil {
		return ToolOutput{Title: p, IsError: true}, err
	}
	if err := checkEditWithPeerGuard(tc.FileRevisions, target, p, raw, peerModified(target)); err != nil {
		return ToolOutput{Title: p, IsError: true}, err
	}
	useCRLF := strings.Contains(string(raw), "\r\n")
	cur := strings.ReplaceAll(string(raw), "\r\n", "\n")

	firstLine := 1
	for idx, ed := range args.Edits {
		oldStr := strings.ReplaceAll(ed.OldString, "\r\n", "\n")
		newStr := strings.ReplaceAll(ed.NewString, "\r\n", "\n")
		if oldStr == "" {
			return ToolOutput{Title: p, IsError: true}, fmt.Errorf("edit #%d: oldString cannot be empty", idx+1)
		}
		if err := checkEditOmissionPlaceholders(p, oldStr, newStr); err != nil {
			return ToolOutput{Title: p, IsError: true}, fmt.Errorf("edit #%d failed (file left unchanged): %w", idx+1, err)
		}
		next, line, applyErr := applyProgressiveEdit(cur, oldStr, newStr, ed.ReplaceAll)
		if applyErr != nil {
			return ToolOutput{Title: p, IsError: true}, fmt.Errorf("edit #%d failed (file left unchanged): %w", idx+1, applyErr)
		}
		if idx == 0 {
			firstLine = line
		}
		cur = next
	}

	finalText := cur
	if useCRLF {
		finalText = strings.ReplaceAll(finalText, "\n", "\r\n")
	}
	finalBytes := []byte(finalText)
	if err := writeAtomicFile(target, finalBytes); err != nil {
		return ToolOutput{Title: p, IsError: true}, err
	}
	tc.FileRevisions.RecordTargetedEdit(target, raw, finalBytes)
	recordCompletedFileEdit(tc, target)
	release()
	snippet := numberedExcerpt(cur, firstLine, 10)
	out := fmt.Sprintf("applied %d edits atomically to %s (first change at line %d):\n%s", len(args.Edits), p, firstLine, snippet)
	if tc.Diagnostics != nil {
		if diag := strings.TrimSpace(tc.Diagnostics(ctx, tc.WorktreeDir, target)); diag != "" {
			out += "\n\nDiagnostics:\n" + diag
		}
	}
	out = appendSubdirectoryRules(tc, target, out)
	return ToolOutput{
		Title:    p,
		Output:   out,
		Metadata: buildSingleFileDiffMeta(tc.WorktreeDir, target, string(raw), finalText),
	}, nil
}

const maxInlineDiffMetadataBytes = 128 * 1024

func workspaceRelativeSlash(worktreeDir, targetAbs string) string {
	cleanTarget := filepath.Clean(strings.TrimSpace(targetAbs))
	if cleanRoot := filepath.Clean(strings.TrimSpace(worktreeDir)); cleanRoot != "" {
		if rel, err := filepath.Rel(cleanRoot, cleanTarget); err == nil && rel != "." && rel != ".." && !strings.HasPrefix(filepath.ToSlash(rel), "../") {
			return filepath.ToSlash(rel)
		}
	}
	return filepath.ToSlash(cleanTarget)
}

func buildSingleFileDiffMeta(worktreeDir, targetAbs, before, after string) map[string]any {
	rel := workspaceRelativeSlash(worktreeDir, targetAbs)
	fd := map[string]any{
		"file":     rel,
		"filePath": targetAbs,
	}
	if adds, dels, ok := countTextDiffLines(before, after); ok {
		fd["additions"] = adds
		fd["deletions"] = dels
	}
	if len(before)+len(after) <= maxInlineDiffMetadataBytes {
		fd["before"] = before
		fd["after"] = after
	}
	return map[string]any{
		"filepath": targetAbs,
		"filediff": fd,
	}
}

// editMismatchHint locates the closest region in srcLines when edit/multiedit
// fails to match oldLines, saving a wasted read round-trip.
func editMismatchHint(srcLines, oldLines []string) string {
	if len(srcLines) == 0 || len(oldLines) == 0 {
		return ""
	}
	const (
		maxScanLines   = 8000
		maxQueryLines  = 12
		maxHintLines   = 10
		maxHintBytes   = 900
		maxPreviewCols = 140
	)
	type queryLine struct {
		offset int
		norm   string
	}
	var queries []queryLine
	for i, l := range oldLines {
		n := normalizePatchUnicodePunct(l)
		if n == "" || len(n) < 3 {
			continue
		}
		queries = append(queries, queryLine{offset: i, norm: n})
		if len(queries) >= maxQueryLines {
			break
		}
	}
	if len(queries) == 0 {
		return ""
	}

	limit := min(len(srcLines), maxScanLines)
	normSrc := make([]string, limit)
	for i := 0; i < limit; i++ {
		normSrc[i] = normalizePatchUnicodePunct(srcLines[i])
	}

	// Score candidate window starts aligned to each query line.
	scores := make(map[int]int)
	for _, q := range queries {
		for i := 0; i < limit; i++ {
			cand := normSrc[i]
			if cand == "" {
				continue
			}
			pts := 0
			if cand == q.norm {
				pts = 3
			} else if len(q.norm) >= 8 && len(cand) >= 8 && (strings.Contains(cand, q.norm) || strings.Contains(q.norm, cand)) {
				pts = 1
			}
			if pts == 0 {
				continue
			}
			winStart := max(0, i-q.offset)
			scores[winStart] += pts
		}
	}

	bestStart := -1
	bestScore := 0
	for start, score := range scores {
		if score > bestScore || (score == bestScore && (bestStart < 0 || start < bestStart)) {
			bestScore = score
			bestStart = start
		}
	}
	if bestStart < 0 || bestScore < 2 {
		return ""
	}

	span := min(max(len(oldLines)+2, 5), maxHintLines)
	from := max(0, bestStart-1)
	to := min(len(srcLines), from+span)
	var b strings.Builder
	fmt.Fprintf(&b, "\nClosest region in file (lines %d-%d):\n", from+1, to)
	for i := from; i < to; i++ {
		line := srcLines[i]
		if len(line) > maxPreviewCols {
			trimmed, _ := truncateUTF8Safe(line, maxPreviewCols)
			line = trimmed + "…"
		}
		entry := fmt.Sprintf("%d: %s\n", i+1, line)
		if b.Len()+len(entry) > maxHintBytes {
			break
		}
		b.WriteString(entry)
	}
	return b.String()
}
