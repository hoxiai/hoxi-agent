package agent

import (
	"fmt"
	"strings"
)

// isRecoverableThinkingSignatureError reports whether err is an upstream 400 /
// invalid_request_error rejecting replayed thinking blocks or signatures (e.g.
// across heterogeneous local reverse-proxy channels or chat-completions relays
// that drop signatures while forcing Claude thinking upstream).
func isRecoverableThinkingSignatureError(err error) bool {
	if err == nil || isContextOverflowError(err) {
		return false
	}
	lower := strings.ToLower(err.Error())
	if strings.Contains(lower, "thoughtsignature") || strings.Contains(lower, "thought_signature") ||
		strings.Contains(lower, "encrypted_content") {
		return true
	}
	if !strings.Contains(lower, "thinking") && !strings.Contains(lower, "redacted_thinking") {
		return false
	}
	return strings.Contains(lower, "signature") ||
		strings.Contains(lower, "must start with a thinking block") ||
		strings.Contains(lower, "expected `thinking`") ||
		strings.Contains(lower, "expected 'thinking'") ||
		strings.Contains(lower, "cannot be modified")
}

func tailToolExchangeHasSignedThinking(msgs []Message) bool {
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role != RoleAssistant {
			continue
		}
		hasToolUse := false
		hasSignedThink := false
		for _, b := range msgs[i].Content {
			if b.Type == ContentToolUse {
				hasToolUse = true
			}
			if b.Type == ContentThinking && (b.Signature != "" || b.Data != "") {
				hasSignedThink = true
			}
		}
		if !hasToolUse {
			return true
		}
		return hasSignedThink
	}
	return true
}

// stripThinkingBlocksOnly removes rejected reasoning/thinking blocks while
// keeping structured tool_use/tool_result exchanges intact. Used for stateless
// protocols such as OpenAI Responses where a rejected encrypted_content item
// does not require folding tool exchanges into user prose.
func stripThinkingBlocksOnly(msgs []Message) ([]Message, bool) {
	changed := false
	out := make([]Message, 0, len(msgs))
	for _, m := range msgs {
		var kept []ContentBlock
		msgChanged := false
		for _, b := range m.Content {
			if b.Type == ContentThinking {
				changed = true
				msgChanged = true
				continue
			}
			kept = append(kept, b)
		}
		if !msgChanged {
			out = append(out, m)
			continue
		}
		if len(kept) == 0 {
			if m.Role == RoleAssistant {
				kept = []ContentBlock{{Type: ContentText, Text: "[reasoning omitted]"}}
			} else {
				continue
			}
		}
		out = append(out, Message{Role: m.Role, Content: kept})
	}
	return out, changed
}

// recoverMessagesFromThinkingSignatureError strips invalidated thinking blocks
// and folds unsigned [assistant(tool_use) -> user(tool_result)] exchanges into
// structured <completed_tool_steps> user context so forced-thinking proxy models
// (e.g. `-high` presets on Vertex/Antigravity relays) never see an unsigned
// assistant tool_use message while retaining 100% of executed tool outputs.
func recoverMessagesFromThinkingSignatureError(msgs []Message) ([]Message, bool) {
	changed := false
	cleaned := make([]Message, 0, len(msgs))
	for _, m := range msgs {
		var kept []ContentBlock
		for _, b := range m.Content {
			if b.Type == ContentThinking {
				changed = true
				continue
			}
			if b.Type == ContentToolUse && b.Signature != "" {
				b.Signature = ""
				changed = true
			}
			kept = append(kept, b)
		}
		if len(kept) == 0 {
			changed = true
			continue
		}
		if len(cleaned) > 0 && cleaned[len(cleaned)-1].Role == m.Role {
			cleaned[len(cleaned)-1].Content = append(cleaned[len(cleaned)-1].Content, kept...)
			changed = true
			continue
		}
		cleaned = append(cleaned, Message{Role: m.Role, Content: kept})
	}

	out := make([]Message, 0, len(cleaned))
	appendBlocks := func(role Role, blocks []ContentBlock) {
		if len(blocks) == 0 {
			return
		}
		if len(out) > 0 && out[len(out)-1].Role == role {
			out[len(out)-1].Content = append(out[len(out)-1].Content, blocks...)
			return
		}
		copied := make([]ContentBlock, len(blocks))
		copy(copied, blocks)
		out = append(out, Message{Role: role, Content: copied})
	}

	for i := 0; i < len(cleaned); {
		m := cleaned[i]
		if m.Role == RoleAssistant {
			var notes []string
			var uses []ContentBlock
			for _, b := range m.Content {
				switch b.Type {
				case ContentText:
					if strings.TrimSpace(b.Text) != "" {
						notes = append(notes, strings.TrimSpace(b.Text))
					}
				case ContentToolUse:
					uses = append(uses, b)
				}
			}
			if len(uses) > 0 {
				changed = true
				resultsByID := make(map[string]string, len(uses))
				var extraUserBlocks []ContentBlock
				if i+1 < len(cleaned) && cleaned[i+1].Role == RoleUser {
					for _, ub := range cleaned[i+1].Content {
						if ub.Type == ContentToolResult {
							resultsByID[ub.ToolUseID] = ub.Text
						} else {
							extraUserBlocks = append(extraUserBlocks, ub)
						}
					}
					i += 2
				} else {
					i++
				}

				var sb strings.Builder
				sb.WriteString("<completed_tool_steps>\n")
				if len(notes) > 0 {
					sb.WriteString("Assistant note: ")
					sb.WriteString(strings.Join(notes, "\n"))
					sb.WriteByte('\n')
				}
				for _, u := range uses {
					inStr := strings.TrimSpace(string(u.Input))
					if inStr == "" {
						inStr = "{}"
					}
					sb.WriteString(fmt.Sprintf("[Tool `%s` input: %s]\nResult:\n%s\n\n", u.Name, inStr, resultsByID[u.ID]))
				}
				sb.WriteString("</completed_tool_steps>\n[System notice: upstream rejected replayed thinking signatures for the prior tool step. All tool outputs above have already been executed in this workspace — continue directly from these results without re-running completed commands.]")

				folded := make([]ContentBlock, 0, 1+len(extraUserBlocks))
				folded = append(folded, ContentBlock{Type: ContentText, Text: sb.String()})
				folded = append(folded, extraUserBlocks...)
				appendBlocks(RoleUser, folded)
				continue
			}
		}
		appendBlocks(m.Role, m.Content)
		i++
	}
	return out, changed
}

// messagesRequireThinkingDisabled reports whether msgs still has an assistant
// message after the latest plain user prompt where Anthropic would reject
// `thinking` enabled without a signed thinking block.
func messagesRequireThinkingDisabled(msgs []Message) bool {
	if len(msgs) == 0 {
		return false
	}
	lastPlainUser := -1
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role != RoleUser {
			continue
		}
		hasToolResult := false
		for _, b := range msgs[i].Content {
			if b.Type == ContentToolResult {
				hasToolResult = true
				break
			}
		}
		if !hasToolResult {
			lastPlainUser = i
			break
		}
	}
	if lastPlainUser < 0 {
		return true
	}
	return lastPlainUser < len(msgs)-1
}
