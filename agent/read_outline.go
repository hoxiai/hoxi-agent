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
	pyOutlineRe     = regexp.MustCompile(`^(?:(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(|class\s+[A-Za-z_]\w*)`)
	rustOutlineRe   = regexp.MustCompile(`^(?:pub(?:\([^)]*\))?\s+)?(?:(?:async|unsafe|const)\s+)?(?:fn\s+[A-Za-z_]\w*|struct\s+[A-Za-z_]\w*|enum\s+[A-Za-z_]\w*|trait\s+[A-Za-z_]\w*|impl(?:<[^>]*>)?\s+\S+)`)
	dartOutlineRe   = regexp.MustCompile(`^(?:abstract\s+)?(?:class|mixin|extension|enum)\s+[A-Za-z_]\w*`)
	cLikeOutlineRe  = regexp.MustCompile(`^(?:public|private|protected|internal|sealed|abstract|final|static)?\s*(?:class|interface|struct|enum|record|protocol|actor|func)\s+[A-Za-z_]\w*`)
	rubyPHPOutlineR = regexp.MustCompile(`^(?:(?:public|private|protected|static|abstract|final)\s+)*(?:class|module|interface|trait|function|def)\s+[A-Za-z_]\w*`)
)

func outlinePatternForPath(filePath string) (*regexp.Regexp, bool) {
	switch strings.ToLower(filepath.Ext(strings.TrimSpace(filePath))) {
	case ".go":
		return goOutlineRe, true
	case ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs":
		return tsJSOutlineRe, true
	case ".py":
		return pyOutlineRe, true
	case ".rs":
		return rustOutlineRe, true
	case ".dart":
		return dartOutlineRe, true
	case ".java", ".kt", ".swift", ".cs":
		return cLikeOutlineRe, true
	case ".rb", ".php":
		return rubyPHPOutlineR, true
	default:
		return nil, false
	}
}

// extractRemainingFileOutline builds a compact symbol-to-line index for the
// unread tail of a truncated source file so the model can jump directly to a
// target function/type with read(offset=...) instead of paging blindly.
func extractRemainingFileOutline(filePath string, allLines []string, afterLine int) string {
	if afterLine < 0 || afterLine >= len(allLines) {
		return ""
	}
	re, ok := outlinePatternForPath(filePath)
	if !ok {
		return ""
	}
	scanEnd := min(len(allLines), afterLine+maxOutlineScanLines)
	type symHit struct {
		line int
		sig  string
	}
	var hits []symHit
	totalMatches := 0
	for i := afterLine; i < scanEnd; i++ {
		raw := allLines[i]
		// Only inspect top-level or lightly indented (<=2 spaces) declarations to
		// keep the outline architectural rather than listing local closures.
		if len(raw) == 0 || strings.HasPrefix(raw, "\t") || strings.HasPrefix(raw, "   ") {
			continue
		}
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" || strings.HasPrefix(trimmed, "//") || strings.HasPrefix(trimmed, "#") || strings.HasPrefix(trimmed, "*") {
			continue
		}
		if !re.MatchString(trimmed) {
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
		hits = append(hits, symHit{line: i + 1, sig: sig})
	}
	if len(hits) == 0 {
		return ""
	}
	var b strings.Builder
	fmt.Fprintf(&b, "\nRemaining symbols (lines %d-%d):", afterLine+1, len(allLines))
	shown := 0
	for _, h := range hits {
		entry := fmt.Sprintf("\n  L%d: %s", h.line, h.sig)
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
