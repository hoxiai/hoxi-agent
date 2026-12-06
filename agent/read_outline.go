package agent

import (
	"fmt"
	"path/filepath"
	"regexp"
	"strings"
)

const (
	defaultReadLineLimit   = 220
	maxOutlineScanLines    = 4000
	maxOutlineEntries      = 24
	maxOutlineLineChars    = 96
	maxOutlineSectionBytes = 1500
)

var (
	goOutlineRe     = regexp.MustCompile(`^(?:func\s+(?:\([^)]*\)\s*)?[A-Za-z_]\w*|type\s+[A-Za-z_]\w*\s+(?:struct|interface|func|\w))`)
	tsJSOutlineRe   = regexp.MustCompile(`^(?:export\s+(?:default\s+)?)?(?:(?:async\s+)?function\s+[A-Za-z_$][\w$]*|(?:abstract\s+)?class\s+[A-Za-z_$][\w$]*|interface\s+[A-Za-z_$][\w$]*|type\s+[A-Za-z_$][\w$]*\s*=|enum\s+[A-Za-z_$][\w$]*|const\s+[A-Za-z_$][\w$]*\s*=\s*(?:async\s*)?(?:\(|[A-Za-z_$][\w$]*\s*=>))`)
	tsJSMethodRe    = regexp.MustCompile(`^(?:(?:(?:public|private|protected|static|readonly|override|abstract|async|get|set)\s+)+([A-Za-z_$][\w$]*)\s*(?:<[^>{}()]*>)?\s*\(|([A-Za-z_$][\w$]*)\s*(?:<[^>{}()]*>)?\s*\([^)]*\)\s*(?::\s*[^={;]+)?\s*\{)`)
	pyOutlineRe     = regexp.MustCompile(`^(?:(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(|class\s+[A-Za-z_]\w*)`)
	rustOutlineRe   = regexp.MustCompile(`^(?:pub(?:\([^)]*\))?\s+)?(?:(?:async|unsafe|const)\s+)?(?:fn\s+[A-Za-z_]\w*|struct\s+[A-Za-z_]\w*|enum\s+[A-Za-z_]\w*|trait\s+[A-Za-z_]\w*|impl(?:<[^>]*>)?\s+\S+)`)
	rustMethodRe    = regexp.MustCompile(`^(?:pub(?:\([^)]*\))?\s+)?(?:(?:async|unsafe|const)\s+)?fn\s+[A-Za-z_]\w*`)
	dartOutlineRe   = regexp.MustCompile(`^(?:abstract\s+)?(?:class|mixin|extension|enum)\s+[A-Za-z_]\w*`)
	dartMethodRe    = regexp.MustCompile(`^(?:(?:static|external|factory)\s+)*(?:(?:Future|Stream|List|Map|Set|Iterable)(?:<[^>]+>)?\??|void|bool|int|double|num|String|Widget|dynamic|[A-Z][A-Za-z0-9_]*(?:<[^>]+>)?\??)\s+([A-Za-z_]\w*)\s*\(`)
	cLikeOutlineRe  = regexp.MustCompile(`^(?:(?:public|private|protected|internal|sealed|abstract|final|static|override|virtual|async|synchronized|suspend)\s+)*(?:class|interface|struct|enum|record|protocol|actor|func|fun)\s+[A-Za-z_]\w*`)
	cLikeMethodRe   = regexp.MustCompile(`^(?:(?:public|private|protected|internal|static|final|abstract|override|virtual|async|synchronized|suspend)\s+)+(?:[A-Za-z_][\w<>,.\[\]?]*\s+)?([A-Za-z_]\w*)\s*\(`)
	rubyPHPOutlineR = regexp.MustCompile(`^(?:(?:public|private|protected|static|abstract|final)\s+)*(?:class|module|interface|trait|function|def)\s+[A-Za-z_]\w*`)
)

var outlineControlKeywords = map[string]bool{
	"if": true, "for": true, "while": true, "switch": true, "catch": true,
	"return": true, "else": true, "try": true, "finally": true, "with": true,
	"do": true, "new": true, "throw": true, "typeof": true, "delete": true,
	"await": true, "case": true, "default": true, "super": true,
}

type outlineSpec struct {
	topRe         *regexp.Regexp
	methodRe      *regexp.Regexp
	allowIndented bool
}

func outlineSpecForPath(filePath string) (outlineSpec, bool) {
	switch strings.ToLower(filepath.Ext(strings.TrimSpace(filePath))) {
	case ".go":
		return outlineSpec{topRe: goOutlineRe}, true
	case ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs":
		return outlineSpec{topRe: tsJSOutlineRe, methodRe: tsJSMethodRe, allowIndented: true}, true
	case ".py":
		return outlineSpec{topRe: pyOutlineRe, methodRe: pyOutlineRe, allowIndented: true}, true
	case ".rs":
		return outlineSpec{topRe: rustOutlineRe, methodRe: rustMethodRe, allowIndented: true}, true
	case ".dart":
		return outlineSpec{topRe: dartOutlineRe, methodRe: dartMethodRe, allowIndented: true}, true
	case ".java", ".kt", ".swift", ".cs":
		return outlineSpec{topRe: cLikeOutlineRe, methodRe: cLikeMethodRe, allowIndented: true}, true
	case ".rb", ".php":
		return outlineSpec{topRe: rubyPHPOutlineR, methodRe: rubyPHPOutlineR, allowIndented: true}, true
	default:
		return outlineSpec{}, false
	}
}

// leadingIndentColumns returns effective indent width (1 tab = 4 columns) so
// class/impl member declarations (<=4 columns) are included while deeply nested
// local closures/lambdas are skipped.
func leadingIndentColumns(raw string) int {
	cols := 0
	for i := 0; i < len(raw); i++ {
		switch raw[i] {
		case ' ':
			cols++
		case '\t':
			cols += 4
		default:
			return cols
		}
	}
	return cols
}

// extractRemainingFileOutline builds a compact symbol-to-line index for the
// unread tail of a truncated source file so the model can jump directly to a
// target function/type with read(offset=...) instead of paging blindly.
func extractRemainingFileOutline(filePath string, allLines []string, afterLine int) string {
	if afterLine < 0 || afterLine >= len(allLines) {
		return ""
	}
	spec, ok := outlineSpecForPath(filePath)
	if !ok {
		return ""
	}
	scanEnd := min(len(allLines), afterLine+maxOutlineScanLines)
	type symHit struct {
		line     int
		indented bool
		sig      string
	}
	var hits []symHit
	totalMatches := 0
	for i := afterLine; i < scanEnd; i++ {
		raw := allLines[i]
		if len(raw) == 0 {
			continue
		}
		indent := leadingIndentColumns(raw)
		if !spec.allowIndented {
			if indent > 2 {
				continue
			}
		} else if indent > 4 {
			// Skip deeply nested local functions/closures inside method bodies.
			continue
		}
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" || strings.HasPrefix(trimmed, "//") || strings.HasPrefix(trimmed, "#") || strings.HasPrefix(trimmed, "*") || strings.HasPrefix(trimmed, "@") {
			continue
		}
		matched := false
		isMethod := false
		if indent <= 2 && spec.topRe.MatchString(trimmed) {
			matched = true
		} else if spec.allowIndented && indent > 0 && spec.methodRe != nil {
			if sub := spec.methodRe.FindStringSubmatch(trimmed); sub != nil {
				name := ""
				for _, group := range sub[1:] {
					if group != "" {
						name = group
						break
					}
				}
				if name == "" || !outlineControlKeywords[name] {
					matched = true
					isMethod = true
				}
			}
		}
		if !matched {
			continue
		}
		totalMatches++
		if len(hits) >= maxOutlineEntries {
			continue
		}
		sig := trimmed
		if idx := strings.Index(sig, " {"); idx > 0 {
			sig = strings.TrimSpace(sig[:idx])
		}
		if runes := []rune(sig); len(runes) > maxOutlineLineChars {
			sig = string(runes[:maxOutlineLineChars-1]) + "…"
		}
		hits = append(hits, symHit{line: i + 1, indented: isMethod, sig: sig})
	}
	if len(hits) == 0 {
		return ""
	}
	var b strings.Builder
	fmt.Fprintf(&b, "\nRemaining symbols (lines %d-%d):", afterLine+1, len(allLines))
	shown := 0
	for _, h := range hits {
		prefix := "  "
		if h.indented {
			prefix = "    "
		}
		entry := fmt.Sprintf("\n%sL%d: %s", prefix, h.line, h.sig)
		if b.Len()+len(entry) > maxOutlineSectionBytes {
			break
		}
		b.WriteString(entry)
		shown++
	}
	if rem := totalMatches - shown; rem > 0 {
		fmt.Fprintf(&b, "\n  ... (+%d more symbols)", rem)
	}
	return b.String()
}
