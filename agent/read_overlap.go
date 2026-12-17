package agent

import (
	"fmt"
	"strconv"
	"strings"
)

const readOverlapPrefix = "[Repeated lines "

// For an anchored estimate or a read's recency window, only the uninterrupted
// run of read batches touching the start of the window can affect the result.
// A non-read step or a user turn breaks the dependency; no session cache needed.
func projectReadTail(msgs []Message, start int) []Message {
	for i := max(1, start); i < len(msgs); i++ {
		if msgs[i].Role != RoleUser || !hasToolResultBlocks(msgs[i]) || !hasReadSourceCall(msgs[i-1]) {
			continue
		}
		from := min(start, i-1)
		if i-1 <= start {
			for from >= 2 && msgs[from-1].Role == RoleUser && hasToolResultBlocks(msgs[from-1]) && hasReadSourceCall(msgs[from-2]) {
				from -= 2
			}
		}
		return projectReadOverlaps(msgs[from:])[start-from:]
	}
	return msgs[start:]
}

func hasReadSourceCall(msg Message) bool {
	if msg.Role == RoleAssistant {
		for _, b := range msg.Content {
			if b.Type == ContentToolUse && (b.Name == "read" || isCodeIndexLineSourceTool(b.Name, b.Input)) {
				return true
			}
		}
	}
	return false
}

// Project only onto model-visible context. Stored messages, revision tracking
// and tool events keep the originals, so pruning a source restores the next
// read automatically. Never look ahead: a new step must not change the prefix.
func projectReadOverlaps(msgs []Message) []Message {
	var out []Message
	var previous map[string]string
	lastBatch := -1
	for i := 1; i < len(msgs); i++ {
		if msgs[i].Role != RoleUser || msgs[i-1].Role != RoleAssistant {
			continue
		}
		if lastBatch != i-2 {
			previous = nil
		}
		var sources map[string]string
		var rewritten []ContentBlock
		j := 0
		for _, call := range msgs[i-1].Content {
			if call.Type != ContentToolUse {
				continue
			}
			if j == len(msgs[i].Content) {
				sources = nil
				break
			}
			idx := j
			j++
			path, text := overlapSource(call, msgs[i].Content[idx])
			if path == "" {
				// Do not refer back across a mutation, error or unknown tool.
				previous, sources = nil, nil
				continue
			}
			if call.Name == "read" {
				prior, sameBatch := sources[path]
				if !sameBatch {
					prior = previous[path]
				}
				if compact, ok := foldReadOverlap(prior, text, sameBatch); ok {
					if rewritten == nil {
						rewritten = append([]ContentBlock(nil), msgs[i].Content...)
					}
					rewritten[idx].Text = compact
					// Neither a sibling nor the next step may reuse this
					// source again: an explicit re-read must be delivered.
					delete(sources, path)
					delete(previous, path)
					continue
				}
			}
			if sources == nil {
				sources = make(map[string]string)
			}
			sources[path] = text
		}
		if rewritten != nil {
			if out == nil {
				out = append([]Message(nil), msgs...)
			}
			out[i].Content = rewritten
		}
		previous, lastBatch = sources, i
		if j != len(msgs[i].Content) {
			previous = nil // extra content, e.g. a user steering message
		}
	}
	if out == nil {
		return msgs
	}
	return out
}

func overlapSource(call, result ContentBlock) (string, string) {
	text := result.Text
	if result.Type != ContentToolResult || result.IsError || call.ID == "" || result.ToolUseID != call.ID ||
		len(text) < minUnchangedReadDedupBytes || (call.Name != "read" && !isCodeIndexLineSourceTool(call.Name, call.Input)) {
		return "", ""
	}
	if strings.Contains(text, "bytes truncated") || strings.Contains(text, "bytes omitted on line") {
		return "", ""
	}
	path := extractReadInputPath(call.Input)
	if call.Name != "read" {
		header, body, ok := strings.Cut(text, "\n")
		if !ok || strings.Contains(header, "[truncated]") {
			return "", ""
		}
		if path != "" {
			if !strings.HasPrefix(header, "# "+path+":") {
				return "", ""
			}
		} else {
			path = parseCodeIndexHeaderPath(header)
		}
		text = body
	}
	if path == "" || text == "" || text[0] < '1' || text[0] > '9' {
		return "", ""
	}
	return path, text
}

func parseCodeIndexHeaderPath(header string) string {
	if !strings.HasPrefix(header, "# ") {
		return ""
	}
	rest := strings.TrimSpace(strings.TrimPrefix(header, "# "))
	for i := 0; i < len(rest)-1; i++ {
		if rest[i] == ':' && rest[i+1] >= '0' && rest[i+1] <= '9' {
			return strings.TrimSpace(rest[:i])
		}
	}
	return ""
}

// Compare the entire numbered overlap, not just its initial unchanged lines.
// Leave three lines at the join and preserve all following source, pagination,
// outlines, warnings and directory instructions verbatim.
func foldReadOverlap(prior, text string, sameBatch bool) (string, bool) {
	if prior == "" {
		return "", false
	}
	first, _, ok := strings.Cut(text, ": ")
	start, err := strconv.Atoi(first)
	if !ok || err != nil || start < 1 {
		return "", false
	}
	const keep = 3
	var ends [keep + 1]int
	pos, count := 0, 0
	for line := range strings.Lines(prior) {
		num, _, ok := strings.Cut(line, ": ")
		n, err := strconv.Atoi(num)
		if !ok || err != nil {
			break
		}
		if n < start && count == 0 {
			continue
		}
		part := strings.TrimSuffix(line, "\n")
		end := pos + len(part)
		if n != start+count || end >= len(text) || text[end] != '\n' || text[pos:end] != part {
			return "", false
		}
		pos = end + 1
		count++
		ends[count%len(ends)] = pos
	}
	// Don't fold an explicit re-read in a later step.
	if count <= keep || (!sameBatch && !strings.HasPrefix(text[pos:], strconv.Itoa(start+count)+": ")) {
		return "", false
	}
	cut := ends[(count-keep)%len(ends)]
	if cut < minUnchangedReadDedupBytes {
		return "", false
	}
	return fmt.Sprintf("%s%d-%d: see preceding result for this file.]\n", readOverlapPrefix, start, start+count-keep-1) + text[cut:], true
}
