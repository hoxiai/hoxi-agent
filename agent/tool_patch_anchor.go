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

func applyPatchHunks(src string, hunks []envelopeHunk) (string, error) {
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
		for _, line := range h.lines {
			switch line.prefix {
			case ' ':
				out = append(out, lines[cursor])
				cursor++
			case '-':
				cursor++
			case '+':
				out = append(out, line.text)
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

var envelopeNormalizers = []func(string) string{
	func(s string) string { return s },
	func(s string) string { return strings.TrimRight(s, " \t") },
	strings.TrimSpace,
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

func findAnchorPositions(lines []string, anchor string, start int, preferImmediate bool) []int {
	for _, normalize := range envelopeNormalizers {
		target := normalize(anchor)
		var hits []int
		for i := start; i < len(lines); i++ {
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
		for i := start; i < len(lines); i++ {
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
			for _, hit := range findAnchorPositions(lines, anchor, prev+1, preferImmediate) {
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
			return -1, fmt.Errorf("hunk %d (%q): %w", hunkNum, old[0], err)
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
		return -1, fmt.Errorf("hunk %d anchor %q: did not match file contents", hunkNum, missingAnchor)
	}
	if len(old) == 0 {
		if len(anchorPositions) > 1 {
			return -1, fmt.Errorf("hunk %d anchor %q: ambiguous match; add context lines", hunkNum, h.anchors[len(h.anchors)-1])
		}
		if h.eof {
			return len(lines), nil
		}
		return anchorPositions[0] + 1, nil
	}

	if len(anchorPositions) == 1 {
		ap := anchorPositions[0]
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
		return -1, fmt.Errorf("hunk %d (%q): %w", hunkNum, old[0], err)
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
					if len(matched) > 1 {
						return -1, fmt.Errorf("hunk %d (%q): ambiguous match; add context lines", hunkNum, old[0])
					}
				}
			}
		}
		if len(matched) == 1 {
			return matched[0], nil
		}
	}
	if fbMatched, fbErr := matchEnvelopeLines(lines, old, cursor, h.eof, false); fbErr == nil {
		return fbMatched, nil
	} else if strings.Contains(fbErr.Error(), "ambiguous") {
		return -1, fmt.Errorf("hunk %d (%q): %w", hunkNum, old[0], fbErr)
	}
	return -1, fmt.Errorf("hunk %d (%q): did not match file contents", hunkNum, old[0])
}

// Prefer exact evidence. A weaker whitespace match must also be unique.
func matchEnvelopeLines(lines, pattern []string, start int, eof, anchored bool) (int, error) {
	last := len(lines) - len(pattern)
	if eof && last >= start {
		start = last
	}
	for _, normalize := range envelopeNormalizers {
		found := -1
		for i := start; i <= last; i++ {
			if linesMatchAt(lines, pattern, i, normalize) {
				if anchored && i == start {
					return i, nil
				}
				if found >= 0 {
					return -1, fmt.Errorf("ambiguous match; add context lines")
				}
				found = i
			}
		}
		if found >= 0 {
			return found, nil
		}
	}
	return -1, fmt.Errorf("did not match file contents")
}
