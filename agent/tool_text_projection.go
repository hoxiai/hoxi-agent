package agent

import (
	"encoding/json"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// Only project the copy sent to the model. The UI, revision checks, replay
// store and rule tracker must continue to see the original tool results.
func compactRepeatedToolText(call ContentBlock, text string) (string, bool) {
	switch call.Name {
	case "read":
		if strings.Contains(text, "\n\n<subdirectory_instructions ") {
			return projectSelfReadRule(extractReadInputPath(call.Input), text)
		}
	case "grep":
		if len(text) >= minUnchangedReadDedupBytes {
			var args struct{ Mode string }
			if json.Unmarshal(call.Input, &args) == nil && (args.Mode == "" || args.Mode == grepModeContent) {
				return groupGrepPaths(text)
			}
		}
	}
	return text, false
}

// When the file being read is itself a rule, the numbered read and the
// automatic injection may contain the exact same document. Keep one numbered
// copy inside its original instruction tags, in rule precedence order. Require
// a complete match, not a filename alone: paged, changed or truncated reads
// still need the independently loaded instructions.
func projectSelfReadRule(path, text string) (string, bool) {
	path = filepath.ToSlash(filepath.Clean(path))
	if name := filepath.Base(path); name != "AGENTS.md" && name != "CLAUDE.md" {
		return text, false
	}
	const open = "<subdirectory_instructions file="
	const close = "\n</subdirectory_instructions>"
	start := strings.Index(text, "\n\n"+open)
	if start < 0 || !strings.HasPrefix(text, "1: ") {
		return text, false
	}
	numbered, rules := text[:start], text[start+2:]
	var plain strings.Builder
	lineNo := 1
	for line := range strings.Lines(numbered) {
		// The registry trims trailing spaces before appending rule blocks.
		if line == strconv.Itoa(lineNo)+":" {
			break // final empty line (no LF, so necessarily the last line)
		}
		num, content, ok := strings.Cut(line, ": ")
		if !ok || num != strconv.Itoa(lineNo) || strings.Contains(content, "bytes omitted on line") {
			return text, false
		}
		plain.WriteString(content)
		lineNo++
	}
	for pos := 0; pos < len(rules); {
		header, rest, ok := strings.Cut(rules[pos:], "\n")
		if !ok || !strings.HasPrefix(header, open) || !strings.HasSuffix(header, ">") {
			break
		}
		label, err := strconv.Unquote(header[len(open) : len(header)-1])
		body, tail, ok := strings.Cut(rest, close)
		if err != nil || !ok || (tail != "" && !strings.HasPrefix(tail, "\n\n")) {
			break
		}
		if (path == label || (filepath.IsAbs(path) && strings.HasSuffix(path, "/"+label))) &&
			strings.TrimSpace(plain.String()) == strings.ReplaceAll(body, "\r\n", "\n") {
			return rules[:pos] + header + "\n" + numbered + close + tail, true
		}
		pos = len(rules) - len(tail) + 2
	}
	return text, false
}

var grepRowSeparator = regexp.MustCompile(`:[0-9]+: |-[0-9]+- `)

// Native grep prints path:line: match and path-line- context. Factor only
// consecutive, unambiguous path prefixes; never trim, elide or reorder a hit.
// Separators, paging notices and incomplete-scan warnings end a group.
func grepRowPath(line string) string {
	prefix, rest, ok := strings.Cut(line, " ")
	if !ok || len(prefix) < 4 {
		return ""
	}
	sep := prefix[len(prefix)-1]
	if sep != ':' && sep != '-' {
		return ""
	}
	i := strings.LastIndexByte(prefix[:len(prefix)-1], sep)
	if i <= 0 || i >= len(prefix)-2 || strings.ContainsAny(prefix[:i], ":\t\r\n") {
		return ""
	}
	// A legal filename such as "lib-12- notes.go" contains a false
	// delimiter. If the row can be parsed two ways, keep the whole path.
	if (strings.Contains(rest, ": ") || strings.Contains(rest, "- ")) && grepRowSeparator.MatchString(rest) {
		return ""
	}
	for _, c := range prefix[i+1 : len(prefix)-1] {
		if c < '0' || c > '9' {
			return ""
		}
	}
	return prefix[:i]
}

func groupGrepPaths(text string) (string, bool) {
	var out strings.Builder
	var path string
	start, pos, count, copied := 0, 0, 0, 0
	flush := func() {
		if count >= 3 && (count-1)*len(path) >= 48 {
			out.WriteString(text[copied:start])
			out.WriteString("# " + path + "\n")
			for line := range strings.Lines(text[start:pos]) {
				out.WriteString(line[len(path)+1:])
			}
			copied = pos
		}
	}
	for line := range strings.Lines(text) {
		p := grepRowPath(line)
		if p != path {
			flush()
			start, path, count = pos, p, 0
		}
		pos += len(line)
		count++
	}
	flush()
	if copied == 0 {
		return text, false
	}
	out.WriteString(text[copied:])
	return out.String(), true
}
