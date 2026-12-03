package agent

import (
	"fmt"
	"regexp"
	"strings"
)

var unifiedEnvelopeHeaderRe = regexp.MustCompile(`^-\d+(?:,\d+)? \+\d+(?:,\d+)? @@(?:\s+(.*))?$`)

func parseEnvelopeHunkHeader(rawLine string) (anchor string, hasAnchor bool, isHeader bool) {
	trimmed := strings.TrimRight(rawLine, " \t\r")
	if trimmed == "@@" {
		return "", false, true
	}
	var rest string
	switch {
	case strings.HasPrefix(trimmed, "@@ "):
		rest = trimmed[3:]
	case strings.HasPrefix(trimmed, "@@-"):
		rest = trimmed[2:]
	default:
		return "", false, false
	}
	if m := unifiedEnvelopeHeaderRe.FindStringSubmatch(strings.TrimLeft(rest, " \t")); m != nil {
		ctx := strings.TrimRight(m[1], "\r\n")
		if strings.TrimSpace(ctx) == "" {
			return "", false, true
		}
		return ctx, true, true
	}
	return rest, true, true
}

func foldContextSeekHunks(hunks []envelopeHunk) []envelopeHunk {
	if len(hunks) < 2 {
		return hunks
	}
	out := make([]envelopeHunk, 0, len(hunks))
	var pendingAnchors []string
	var pendingRaw []envelopeHunk
	for _, h := range hunks {
		if isPureContextSeekHunk(h) {
			pendingRaw = append(pendingRaw, h)
			pendingAnchors = append(pendingAnchors, h.anchors...)
			for _, l := range h.lines {
				if strings.TrimSpace(l.text) != "" {
					pendingAnchors = append(pendingAnchors, l.text)
				}
			}
			continue
		}
		if len(pendingAnchors) > 0 {
			combined := make([]string, 0, len(pendingAnchors)+len(h.anchors))
			combined = append(combined, pendingAnchors...)
			combined = append(combined, h.anchors...)
			h.anchors = combined
			pendingAnchors = nil
			pendingRaw = nil
		}
		out = append(out, h)
	}
	// Preserve any trailing pure-context hunks untouched so invalid trailing
	// context lines are still verified against the file.
	if len(pendingRaw) > 0 {
		out = append(out, pendingRaw...)
	}
	return out
}

func isPureContextSeekHunk(h envelopeHunk) bool {
	if h.eof || len(h.lines) == 0 {
		return false
	}
	hasNonBlank := false
	for _, l := range h.lines {
		if l.prefix != ' ' {
			return false
		}
		if strings.TrimSpace(l.text) != "" {
			hasNonBlank = true
		}
	}
	return hasNonBlank
}

func applyPatchHunks(src string, hunks []envelopeHunk) (string, error) {
	hunks = foldContextSeekHunks(hunks)
	lines := strings.Split(strings.TrimSuffix(src, "\n"), "\n")
	if src == "" {
		lines = nil
	}
	var out []string
	cursor := 0
	for n, h := range hunks {
		var old []string
		for _, line := range h.lines {
			if line.prefix != '+' {
				old = append(old, line.text)
			}
		}
		pos, err := resolveEnvelopeHunkPos(lines, h, cursor, old, n+1)
		if err != nil {
			return "", err
		}
		out = append(out, lines[cursor:pos]...)
		cursor = pos
		var rebasedNew []string
		if len(old) > 0 && !linesMatchAt(lines, old, pos, envelopeNormalizers[0]) && !linesMatchAt(lines, old, pos, envelopeNormalizers[1]) {
			var newBlock []string
			hasAdded := false
			for _, line := range h.lines {
				if line.prefix == ' ' || line.prefix == '+' {
					newBlock = append(newBlock, line.text)
					if line.prefix == '+' {
						hasAdded = true
					}
				}
			}
			if hasAdded {
				rebasedNew = rebaseMatchedIndentation(lines[pos:pos+len(old)], old, newBlock)
			}
		}
		newIdx := 0
		for _, line := range h.lines {
			switch line.prefix {
			case ' ':
				out = append(out, lines[cursor])
				cursor++
				newIdx++
			case '-':
				cursor++
			case '+':
				if newIdx < len(rebasedNew) {
					out = append(out, rebasedNew[newIdx])
				} else {
					out = append(out, line.text)
				}
				newIdx++
			}
		}
	}
	out = append(out, lines[cursor:]...)
	result := strings.Join(out, "\n")
	if len(out) > 0 && strings.HasSuffix(src, "\n") {
		result += "\n"
	}
	return result, nil
}

var patchUnicodePunctReplacer = strings.NewReplacer(
	"\u2018", "'", "\u2019", "'", "\u201a", "'", "\u201b", "'",
	"\u201c", "\"", "\u201d", "\"", "\u201e", "\"", "\u201f", "\"",
	"\u2010", "-", "\u2011", "-", "\u2012", "-", "\u2013", "-", "\u2014", "-", "\u2015", "-", "\u2212", "-",
	"\u00a0", " ", "\u2002", " ", "\u2003", " ", "\u2009", " ", "\u202f", " ", "\u3000", " ",
)

func normalizePatchUnicodePunct(s string) string {
	return strings.TrimSpace(patchUnicodePunctReplacer.Replace(s))
}

var envelopeNormalizers = []func(string) string{
	func(s string) string { return s },
	func(s string) string { return strings.TrimRight(s, " \t") },
	strings.TrimSpace,
	normalizePatchUnicodePunct,
}

func linesMatchAt(lines, pattern []string, pos int, normalize func(string) string) bool {
	if pos < 0 || pos+len(pattern) > len(lines) {
		return false
	}
	for j, s := range pattern {
		if normalize(lines[pos+j]) != normalize(s) {
			return false
		}
	}
	return true
}

func indentWidth(line string) int {
	w := 0
	for _, r := range line {
		switch r {
		case ' ':
			w++
		case '\t':
			w += 4
		default:
			return w
		}
	}
	return w
}

func isBlockOpenerLine(trimmed string) bool {
	if trimmed == "" {
		return false
	}
	last := trimmed[len(trimmed)-1]
	return last == '{' || last == '(' || last == '[' || last == ':'
}

func isBlockCloserLine(trimmed string) bool {
	if trimmed == "" {
		return false
	}
	switch trimmed[0] {
	case '}', ')', ']':
		return true
	}
	for _, kw := range []string{"fi", "done", "end", "esac"} {
		if trimmed == kw || strings.HasPrefix(trimmed, kw+" ") || strings.HasPrefix(trimmed, kw+";") {
			return true
		}
	}
	return false
}

func isBlockContinuationLine(trimmed string) bool {
	if !isBlockOpenerLine(trimmed) {
		return false
	}
	if isBlockCloserLine(trimmed) {
		return true
	}
	for _, kw := range []string{"else", "elif", "catch", "finally", "except"} {
		if trimmed == kw+":" || strings.HasPrefix(trimmed, kw+" ") || strings.HasPrefix(trimmed, kw+"{") || strings.HasPrefix(trimmed, kw+"(") {
			return true
		}
	}
	return false
}

// anchorBlockEnd returns the exclusive end line index of the indentation-scoped
// block starting at lines[ap]. When lines[ap] opens a block (or has indented
// body lines), the scope ends right after its matching closing line or right
// before the next sibling at <= baseIndent. When lines[ap] is a plain statement
// inside an enclosing indented block, the scope extends until the enclosing
// block dedents (< baseIndent).
func anchorBlockEnd(lines []string, ap int) int {
	if ap < 0 || ap >= len(lines) {
		return len(lines)
	}
	baseIndent := indentWidth(lines[ap])
	opensBlock := isBlockOpenerLine(strings.TrimSpace(lines[ap]))
	sawIndented := false
	plainStatement := false
	for i := ap + 1; i < len(lines); i++ {
		trimmed := strings.TrimSpace(lines[i])
		if trimmed == "" {
			continue
		}
		ind := indentWidth(lines[i])
		if ind > baseIndent {
			if !plainStatement {
				sawIndented = true
			}
			continue
		}
		if ind < baseIndent {
			return i
		}
		// ind == baseIndent
		if plainStatement {
			continue
		}
		if isBlockContinuationLine(trimmed) {
			sawIndented = true
			continue
		}
		if isBlockCloserLine(trimmed) && (sawIndented || opensBlock) {
			return i + 1
		}
		if sawIndented {
			return i
		}
		// Plain sibling line at the same indent before any indented body:
		// lines[ap] is a statement inside an enclosing block, not a block header,
		// so keep scanning until the enclosing block dedents (< baseIndent).
		if !opensBlock {
			plainStatement = true
			continue
		}
		return i
	}
	return len(lines)
}

func formatAmbiguousMatchErr(matches []int) error {
	const maxShown = 6
	shown := matches
	suffix := ""
	if len(shown) > maxShown {
		shown = shown[:maxShown]
		suffix = ", ..."
	}
	parts := make([]string, len(shown))
	for i, idx := range shown {
		parts[i] = fmt.Sprintf("L%d", idx+1)
	}
	return fmt.Errorf("ambiguous match (%d locations: %s%s); add surrounding context lines or a '@@ <unique anchor>' header", len(matches), strings.Join(parts, ", "), suffix)
}

func findAnchorPositions(lines []string, anchor string, start int, preferImmediate bool) []int {
	return findAnchorPositionsRange(lines, anchor, start, len(lines), preferImmediate)
}

func findAnchorPositionsRange(lines []string, anchor string, start, end int, preferImmediate bool) []int {
	if end > len(lines) {
		end = len(lines)
	}
	if start < 0 {
		start = 0
	}
	if start >= end {
		return nil
	}
	for _, normalize := range envelopeNormalizers {
		target := normalize(anchor)
		var hits []int
		for i := start; i < end; i++ {
			if normalize(lines[i]) == target {
				if preferImmediate && i == start {
					return []int{i}
				}
				hits = append(hits, i)
			}
		}
		if len(hits) > 0 {
			return hits
		}
	}
	// Conservative prefix fallback for truncated function/type signature anchors
	// (e.g. "@@ export async function connectProviderWithKey(") while keeping
	// short or nonexistent anchors strictly rejected.
	const minPrefixAnchorLen = 12
	trimmedTarget := strings.TrimSpace(anchor)
	if len(trimmedTarget) >= minPrefixAnchorLen {
		var hits []int
		for i := start; i < end; i++ {
			if strings.HasPrefix(strings.TrimSpace(lines[i]), trimmedTarget) {
				if preferImmediate && i == start {
					return []int{i}
				}
				hits = append(hits, i)
			}
		}
		if len(hits) > 0 {
			return hits
		}
	}
	return nil
}

func findAnchorChainPositions(lines, anchors []string, cursor int) ([]int, string) {
	candidates := []int{cursor - 1}
	for idx, anchor := range anchors {
		preferImmediate := idx > 0
		seen := make(map[int]bool)
		var next []int
		for _, prev := range candidates {
			var hits []int
			if idx > 0 && prev >= 0 {
				if blockEnd := anchorBlockEnd(lines, prev); blockEnd < len(lines) {
					hits = findAnchorPositionsRange(lines, anchor, prev+1, blockEnd, preferImmediate)
				}
			}
			if len(hits) == 0 {
				hits = findAnchorPositionsRange(lines, anchor, prev+1, len(lines), preferImmediate)
			}
			for _, hit := range hits {
				if !seen[hit] {
					seen[hit] = true
					next = append(next, hit)
				}
			}
		}
		if len(next) == 0 {
			return nil, anchor
		}
		candidates = next
	}
	return candidates, ""
}

func resolveEnvelopeHunkPos(lines []string, h envelopeHunk, cursor int, old []string, hunkNum int) (int, error) {
	if len(h.anchors) == 0 {
		if len(old) == 0 {
			return len(lines), nil
		}
		matched, err := matchEnvelopeLines(lines, old, cursor, h.eof, false)
		if err != nil {
			return -1, fmt.Errorf("hunk %d (%q): %w%s", hunkNum, old[0], err, hunkMismatchHint(lines, old, cursor, -1))
		}
		return matched, nil
	}

	anchorPositions, missingAnchor := findAnchorChainPositions(lines, h.anchors, cursor)
	if len(anchorPositions) == 0 {
		if len(old) > 0 {
			// When an @@ context header is stale or abbreviated, allow a strictly
			// unique match of the hunk body in lines[cursor:] without weakening
			// ambiguity or ordering checks.
			if matched, fbErr := matchEnvelopeLines(lines, old, cursor, h.eof, false); fbErr == nil {
				return matched, nil
			} else if strings.Contains(fbErr.Error(), "ambiguous") {
				return -1, fmt.Errorf("hunk %d anchor %q did not match and hunk body (%q): %w", hunkNum, missingAnchor, old[0], fbErr)
			}
		}
		return -1, fmt.Errorf("hunk %d anchor %q: did not match file contents%s", hunkNum, missingAnchor, hunkMismatchHint(lines, old, cursor, -1))
	}
	if len(old) == 0 {
		if len(anchorPositions) > 1 {
			return -1, fmt.Errorf("hunk %d anchor %q: %w", hunkNum, h.anchors[len(h.anchors)-1], formatAmbiguousMatchErr(anchorPositions))
		}
		if h.eof {
			return len(lines), nil
		}
		return anchorPositions[0] + 1, nil
	}

	if len(anchorPositions) == 1 {
		ap := anchorPositions[0]
		if !h.eof {
			if blockEnd := anchorBlockEnd(lines, ap); blockEnd < len(lines) {
				matched, scopedErr := matchEnvelopeLinesRange(lines, old, ap+1, blockEnd, false, true)
				if scopedErr == nil {
					return matched, nil
				}
				if strings.Contains(scopedErr.Error(), "ambiguous") {
					return -1, fmt.Errorf("hunk %d (%q): %w", hunkNum, old[0], scopedErr)
				}
			}
		}
		matched, err := matchEnvelopeLines(lines, old, ap+1, h.eof, true)
		if err == nil {
			return matched, nil
		}
		if strings.Contains(err.Error(), "did not match") {
			// If the model repeated or modified the anchor line itself as the first line
			// of the hunk body, accept an unambiguous match starting right at the anchor.
			if !h.eof && ap >= cursor {
				for _, normalize := range envelopeNormalizers {
					if linesMatchAt(lines, old, ap, normalize) {
						return ap, nil
					}
				}
			}
			// If old starts slightly before the matched anchor (still >= cursor) or
			// spans across a shifted anchor line, fall back only when old uniquely
			// matches in lines[cursor:] (preferring exact before trimmed-whitespace).
			if fbMatched, fbErr := matchEnvelopeLines(lines, old, cursor, h.eof, false); fbErr == nil {
				return fbMatched, nil
			} else if strings.Contains(fbErr.Error(), "ambiguous") {
				return -1, fmt.Errorf("hunk %d (%q): %w", hunkNum, old[0], fbErr)
			}
		}
		return -1, fmt.Errorf("hunk %d (%q): %w%s", hunkNum, old[0], err, hunkMismatchHint(lines, old, cursor, ap))
	}

	// Multiple lines matched the anchor: disambiguate using the hunk body within
	// each candidate anchor's window so an ambiguous @@ hint never rejects a
	// uniquely matching hunk (while still rejecting genuinely ambiguous hunks).
	for _, normalize := range envelopeNormalizers {
		seen := make(map[int]bool)
		var matched []int
		for k, ap := range anchorPositions {
			winEnd := len(lines)
			if k+1 < len(anchorPositions) {
				winEnd = anchorPositions[k+1]
			}
			last := min(winEnd, len(lines)) - len(old)
			if last < ap {
				continue
			}
			start := ap
			if h.eof {
				eofPos := len(lines) - len(old)
				if eofPos < ap || eofPos > last {
					continue
				}
				start = eofPos
				last = eofPos
			}
			for i := start; i <= last; i++ {
				if linesMatchAt(lines, old, i, normalize) && !seen[i] {
					seen[i] = true
					matched = append(matched, i)
				}
			}
		}
		if len(matched) == 1 {
			return matched[0], nil
		}
		if len(matched) > 1 {
			return -1, fmt.Errorf("hunk %d (%q): %w", hunkNum, old[0], formatAmbiguousMatchErr(matched))
		}
	}
	if fbMatched, fbErr := matchEnvelopeLines(lines, old, cursor, h.eof, false); fbErr == nil {
		return fbMatched, nil
	} else if strings.Contains(fbErr.Error(), "ambiguous") {
		return -1, fmt.Errorf("hunk %d (%q): %w", hunkNum, old[0], fbErr)
	}
	return -1, fmt.Errorf("hunk %d (%q): did not match file contents%s", hunkNum, old[0], hunkMismatchHint(lines, old, cursor, -1))
}

func hunkMismatchHint(lines, old []string, cursor, anchorPos int) string {
	if cursor > 0 && len(old) > 0 {
		if earlier, err := matchEnvelopeLinesRange(lines, old, 0, cursor, false, false); err == nil {
			return fmt.Sprintf(" (matched earlier at line %d before previous hunk end at line %d; order hunks top-to-bottom)", earlier+1, cursor)
		}
	}
	if anchorPos >= 0 && anchorPos < len(lines) {
		start := max(0, anchorPos-1)
		end := min(len(lines), anchorPos+8)
		var b strings.Builder
		b.WriteString("\nActual lines near anchor:\n")
		for i := start; i < end; i++ {
			fmt.Fprintf(&b, "%d: %s\n", i+1, lines[i])
		}
		return b.String()
	}
	return ""
}

// Prefer exact evidence. A weaker whitespace match must also be unique.
func matchEnvelopeLines(lines, pattern []string, start int, eof, anchored bool) (int, error) {
	return matchEnvelopeLinesRange(lines, pattern, start, len(lines), eof, anchored)
}

func matchEnvelopeLinesRange(lines, pattern []string, start, end int, eof, anchored bool) (int, error) {
	if end > len(lines) {
		end = len(lines)
	}
	last := end - len(pattern)
	if eof && last >= start {
		start = last
	}
	for _, normalize := range envelopeNormalizers {
		var matches []int
		for i := start; i <= last; i++ {
			if linesMatchAt(lines, pattern, i, normalize) {
				if anchored && i == start {
					return i, nil
				}
				matches = append(matches, i)
			}
		}
		if len(matches) == 1 {
			return matches[0], nil
		}
		if len(matches) > 1 {
			return -1, formatAmbiguousMatchErr(matches)
		}
	}
	return -1, fmt.Errorf("did not match file contents")
}
