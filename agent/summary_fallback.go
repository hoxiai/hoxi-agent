package agent

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/hoxiai/hoxi-agent/llm"
)

func (cp *compactionCheckpointInfo) report(step, depth int, proactive bool, emit func(EngineEvent)) {
	if depth != 0 || cp == nil || cp.Summary == "" {
		return
	}
	meta := map[string]any{"scope": cp.Scope, "keepFromStep": cp.KeepFromStep, "providerID": cp.ProviderID, "modelID": cp.ModelID}
	if proactive {
		meta["proactive"] = true
	}
	emit(EngineEvent{Kind: EngineContextCompacted, Step: step, Text: cp.Summary, Metadata: meta})
}

// An explicit small_model may name a provider. Automatic economy selection stays
// within the resolved main provider, including when the turn used an auto pool.
func (e *Engine) overflowSummaryModel(provider, model string) (string, string) {
	var configured string
	if source, ok := e.stream.(llm.CompactionModelSource); ok {
		configured = source.ConfiguredCompactionModel()
	}
	p, m := llm.SplitModelRef(configured)
	if p == "" {
		p = provider
	}
	if m == "" || strings.EqualFold(m, "economy") {
		resolver, ok := e.stream.(llm.SubagentEconomyResolver)
		if !ok {
			return provider, model
		}
		m, ok = resolver.ResolveEconomyModel(p, model)
		if !ok {
			return provider, model
		}
	}
	if t := e.stream.ResolveStreamTarget(p, m); m != "" && t.HasEndpoint && t.ProviderID == p && t.ModelID == m {
		return p, m
	}
	return provider, model
}

// Project only superseded source reads, successful long writes and passing
// verification logs. Preserve unique source, user text and failed-call evidence.
func prepareSummaryMessages(msgs []Message, worktree string) []Message {
	exchanges, index := indexPruneToolExchanges(msgs, len(msgs), newPrunePathNormalizer(worktree))
	type position struct{ i, j int }
	lastComputer := position{-1, -1}
	{
		tmpUses := map[string]string{}
		for i, m := range msgs {
			for j, b := range m.Content {
				if m.Role == RoleAssistant && b.Type == ContentToolUse && b.ID != "" {
					call, _ := resolveHostProxy(ToolCall{Name: b.Name, Input: b.Input})
					tmpUses[b.ID] = strings.ToLower(strings.TrimSpace(call.Name))
				} else if m.Role == RoleUser && b.Type == ContentToolResult && !b.IsError {
					if tmpUses[b.ToolUseID] == "hoxi_computer" {
						lastComputer = position{i, j}
					}
				}
			}
		}
	}
	uses := map[string]position{}
	out := append([]Message(nil), msgs...)
	changed := make([]bool, len(msgs))
	set := func(pos position, block ContentBlock) {
		if !changed[pos.i] {
			out[pos.i].Content = append([]ContentBlock(nil), msgs[pos.i].Content...)
			changed[pos.i] = true
		}
		out[pos.i].Content[pos.j] = block
	}
	for i, m := range msgs {
		for j, b := range m.Content {
			if m.Role == RoleAssistant && b.Type == ContentToolUse && b.ID != "" {
				uses[b.ID] = position{i, j}
				continue
			}
			if m.Role != RoleUser || b.Type != ContentToolResult {
				continue
			}
			pos, ok := uses[b.ToolUseID]
			delete(uses, b.ToolUseID)
			if !ok || b.IsError {
				continue
			}
			call := msgs[pos.i].Content[pos.j]
			resolvedCall, isProxy := resolveHostProxy(ToolCall{Name: call.Name, Input: call.Input})
			if strings.EqualFold(strings.TrimSpace(resolvedCall.Name), "hoxi_computer") {
				if (position{i, j}) != lastComputer && len(b.Text) > 4096 {
					if compact, ok := summarizeComputerToolOutput(b.Text); ok {
						b.Text = compact
						set(position{i, j}, b)
					}
				}
				continue
			}
			if isProxy {
				continue
			}
			toolName := strings.ToLower(strings.TrimSpace(call.Name))
			switch toolName {
			case "write", "apply_patch", "edit", "multiedit":
				if len(call.Input) > 4096 {
					if input, ok := compactSummaryToolUseInput(toolName, call.Input, 768); ok {
						call.Input = input
						set(pos, call)
					}
				}
			case "read", "bash":
				body, rules := splitEmbeddedRuleBlocks(b.Text)
				if len(body) < compactStaleReadMinLen {
					continue
				}
				if toolName == "read" {
					idx := index[[2]int{i, j}]
					if classifyReadBefore(exchanges, idx, len(msgs)) == readNotSuperseded {
						continue
					}
					body = fmt.Sprintf("[superseded read of %s, %d bytes]", exchanges[idx].readSpan.displayPath, len(body))
				} else {
					var args struct{ Command string }
					if json.Unmarshal(call.Input, &args) != nil || !verificationRe.MatchString(args.Command) || passingCheckFailureRe.MatchString(body) {
						continue
					}
					log, handle := splitBashForegroundLogHandle(body)
					body = summarizePrunedToolOutputForCall(log, "bash", false, false)
					if handle != "" {
						body += "\n" + handle
					}
				}
				b.Text = attachPreservedRules(body, rules)
				set(position{i, j}, b)
			}
		}
	}
	return out
}

func compactSummaryToolUseInput(toolName string, raw json.RawMessage, previewBytes int) (json.RawMessage, bool) {
	lower := strings.ToLower(strings.TrimSpace(toolName))
	if lower != "edit" && lower != "multiedit" {
		return compactOldToolUseInput(toolName, raw, previewBytes)
	}
	if len(raw) == 0 || strings.Contains(string(raw), `"_prunedInput"`) {
		return nil, false
	}
	var obj map[string]any
	if err := json.Unmarshal(raw, &obj); err != nil || len(obj) == 0 {
		return nil, false
	}
	summary := map[string]any{
		"_prunedInput": fmt.Sprintf("[tool input pruned: %d chars]", len(raw)),
	}
	for _, key := range []string{"filePath", "path"} {
		if s, ok := obj[key].(string); ok && strings.TrimSpace(s) != "" {
			summary[key] = s
		}
	}
	if lower == "edit" {
		if previewBytes > 0 {
			for _, key := range []string{"newString", "new_string", "oldString", "old_string"} {
				if value, ok := obj[key].(string); ok && value != "" {
					summary["preview"] = truncateToolOutput(value, previewBytes)
					break
				}
			}
		}
	} else if edits, ok := obj["edits"].([]any); ok && len(edits) > 0 {
		summary["editCount"] = len(edits)
		if previewBytes > 0 {
			var preview strings.Builder
			for _, rawEdit := range edits {
				ed, ok := rawEdit.(map[string]any)
				if !ok {
					continue
				}
				var snippet string
				for _, key := range []string{"newString", "new_string", "oldString", "old_string"} {
					if value, ok := ed[key].(string); ok && value != "" {
						snippet = value
						break
					}
				}
				if snippet == "" {
					continue
				}
				if preview.Len() > 0 {
					preview.WriteString("\n---\n")
				}
				preview.WriteString(snippet)
				if preview.Len() >= previewBytes {
					break
				}
			}
			if preview.Len() > 0 {
				summary["preview"] = truncateToolOutput(preview.String(), previewBytes)
			}
		}
	}
	marshaled, err := json.Marshal(summary)
	if err != nil || len(marshaled) >= len(raw)/2 {
		return nil, false
	}
	return json.RawMessage(marshaled), true
}
