package agent

import "strings"

// countTextDiffLines counts insertions and deletions in a shortest line edit
// script. It reports counts as unavailable if finding that script would take
// too long in the tool completion path.
func countTextDiffLines(before, after string) (additions, deletions int, ok bool) {
	if before == after {
		return 0, 0, true
	}
	a, b := splitDiffLines(before), splitDiffLines(after)
	for len(a) > 0 && len(b) > 0 && a[0] == b[0] {
		a, b = a[1:], b[1:]
	}
	for len(a) > 0 && len(b) > 0 && a[len(a)-1] == b[len(b)-1] {
		a, b = a[:len(a)-1], b[:len(b)-1]
	}
	if len(a) == 0 || len(b) == 0 {
		return len(b), len(a), true
	}

	// Lines absent on the opposite side cannot be matched. Removing them
	// from the search makes even a complete rewrite with new text linear.
	const both = 3
	presence := make(map[string]uint8)
	for _, line := range a {
		presence[line] = 1
	}
	for _, line := range b {
		presence[line] |= 2
	}
	shared := func(lines []string) []string {
		out := lines[:0]
		for _, line := range lines {
			if presence[line] == both {
				out = append(out, line)
			}
		}
		return out
	}
	oldLen, newLen := len(a), len(b)
	a, b = shared(a), shared(b)
	distance, ok := lineEditDistance(a, b)
	if !ok {
		return 0, 0, false
	}
	matched := (len(a) + len(b) - distance) / 2
	return newLen - matched, oldLen - matched, true
}

// Keep each line's terminator as part of its identity, including the case
// where the final line has no newline. A trailing newline is not an extra row.
func splitDiffLines(text string) []string {
	if text == "" {
		return nil
	}
	lines := strings.SplitAfter(text, "\n")
	if lines[len(lines)-1] == "" {
		return lines[:len(lines)-1]
	}
	return lines
}

func lineEditDistance(a, b []string) (int, bool) {
	if len(a) == 0 || len(b) == 0 {
		return len(a) + len(b), true
	}
	// Myers' search stores only the furthest reached position per diagonal.
	// Bound both the search frontier and the number of line comparisons.
	const maxDistance = 2048
	remainingComparisons := 4_000_000
	limit := min(maxDistance, len(a)+len(b))
	offset := limit + 1
	frontier := make([]int, 2*limit+3)
	for d := 0; d <= limit; d++ {
		for k := -d; k <= d; k += 2 {
			i := offset + k
			x := frontier[i-1] + 1
			if k == -d || (k != d && frontier[i-1] < frontier[i+1]) {
				x = frontier[i+1]
			}
			y := x - k
			for x < len(a) && y < len(b) {
				if remainingComparisons == 0 {
					return 0, false
				}
				remainingComparisons--
				if a[x] != b[y] {
					break
				}
				x++
				y++
			}
			if x >= len(a) && y >= len(b) {
				return d, true
			}
			frontier[i] = x
		}
	}
	return 0, false
}
