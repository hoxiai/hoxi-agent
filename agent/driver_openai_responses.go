package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"github.com/hoxiai/hoxi-agent/llm"
)

func (d *openaiDriver) buildResponsesRequest(req ModelRequest) (llm.StreamHTTPRequest, error) {
	codexBackend := isCodexBackendTarget(req.Target)
	freeformPatchHistory := supportsFreeformApplyPatch(req.Target)
	useFreeformPatchTool := freeformPatchHistory && toolSpecsContain(req.Tools, "apply_patch")
	videos := req.videos.forTarget(req.Target)
	hardened := videos.withRefs(hardenMessagesForRequest(req.Messages, false))
	inputItems := make([]map[string]any, 0, len(hardened))
	customCallIDs := make(map[string]bool)
	for _, m := range hardened {
		if m.Role == RoleSystem {
			continue
		}
		if output := videos.replayStep(m); output != nil {
			inputItems = append(inputItems, output...)
			continue
		}
		hasUserMedia := false
		if m.Role == RoleUser {
			for _, b := range m.Content {
				if (b.Type == ContentMedia && b.Data != "" && b.MimeType != "") || videos.hasRef(b.ID) {
					hasUserMedia = true
					break
				}
			}
		}
		var userMulti []map[string]any
		for _, b := range m.Content {
			if m.Role == RoleUser && b.Type == ContentText && videos.hasRef(b.ID) {
				userMulti = append(userMulti, map[string]any{"type": "input_video_reference", "execution": "client", "video_id": b.ID})
				continue
			}
			if item := videos.replay(b); item != nil {
				inputItems = append(inputItems, item)
				continue
			}
			switch b.Type {
			case ContentThinking:
				if b.Signature != "" {
					summary := make([]map[string]any, 0, 1)
					if strings.TrimSpace(b.Text) != "" {
						summary = append(summary, map[string]any{"type": "summary_text", "text": b.Text})
					}
					item := map[string]any{
						"type":              "reasoning",
						"encrypted_content": b.Signature,
						"summary":           summary,
					}
					inputItems = append(inputItems, item)
				}
			case ContentText:
				if strings.TrimSpace(b.Text) != "" {
					phase := strings.TrimSpace(b.Phase)
					if hasUserMedia {
						userMulti = append(userMulti, map[string]any{"type": "input_text", "text": b.Text})
					} else if codexBackend {
						msg := llm.BuildCodexTextMessage(string(m.Role), b.Text)
						if m.Role == RoleAssistant && phase != "" {
							msg["phase"] = phase
						}
						inputItems = append(inputItems, msg)
					} else if m.Role == RoleAssistant && phase != "" {
						inputItems = append(inputItems, map[string]any{
							"type":  "message",
							"role":  "assistant",
							"phase": phase,
							"content": []map[string]any{{
								"type": "output_text",
								"text": b.Text,
							}},
						})
					} else {
						inputItems = append(inputItems, map[string]any{"role": string(m.Role), "content": b.Text})
					}
				}
			case ContentMedia:
				if b.Data == "" || b.MimeType == "" {
					continue
				}
				if m.Role != RoleUser {
					summary := assistantMediaSummaryText(b)
					if codexBackend {
						inputItems = append(inputItems, llm.BuildCodexTextMessage(string(m.Role), summary))
					} else {
						inputItems = append(inputItems, map[string]any{"role": string(m.Role), "content": summary})
					}
					continue
				}
				dataURI := "data:" + b.MimeType + ";base64," + b.Data
				if strings.EqualFold(b.MimeType, "application/pdf") {
					fname := b.Filename
					if fname == "" {
						fname = "document.pdf"
					}
					userMulti = append(userMulti, map[string]any{
						"type": "input_file", "filename": fname, "file_data": dataURI,
					})
				} else if strings.HasPrefix(strings.ToLower(b.MimeType), "image/") {
					userMulti = append(userMulti, map[string]any{
						"type": "input_image", "image_url": dataURI,
					})
				} else {
					userMulti = append(userMulti, map[string]any{"type": "input_text", "text": unsupportedMediaText(b, d.Protocol())})
				}
			case ContentToolUse:
				if freeformPatchHistory && b.Name == "apply_patch" {
					customCallIDs[b.ID] = true
					inputItems = append(inputItems, map[string]any{
						"type": "custom_tool_call", "call_id": b.ID, "name": b.Name, "input": extractFreeformApplyPatchInput(b.Input),
					})
					continue
				}
				args := strings.TrimSpace(string(b.Input))
				if args == "" {
					args = "{}"
				}
				inputItems = append(inputItems, map[string]any{
					"type": "function_call", "call_id": b.ID, "name": b.Name, "arguments": args,
				})
			case ContentToolResult:
				if customCallIDs[b.ToolUseID] {
					inputItems = append(inputItems, map[string]any{
						"type": "custom_tool_call_output", "call_id": b.ToolUseID, "output": b.Text,
					})
					continue
				}
				inputItems = append(inputItems, map[string]any{
					"type": "function_call_output", "call_id": b.ToolUseID, "output": b.Text,
				})
			}
		}
		if len(userMulti) > 0 {
			msgItem := map[string]any{"role": "user", "content": userMulti}
			if codexBackend {
				msgItem["type"] = "message"
			}
			inputItems = append(inputItems, msgItem)
		}
	}
	payload := map[string]any{
		"model": req.Target.ModelID, "input": inputItems, "stream": true, "store": false,
	}
	if req.Target.PromptCacheRetention == "24h" && supportsResponsesExtendedRetention(req.Target) {
		payload["prompt_cache_retention"] = "24h"
	}
	cacheKey := effectiveModelCacheKey(req)
	if cacheKey != "" {
		payload["prompt_cache_key"] = cacheKey
	}
	if fullSystem := appendSystemPromptSuffix(req.System, req.SystemSuffix); strings.TrimSpace(fullSystem) != "" {
		payload["instructions"] = fullSystem
	}
	if req.MaxTokens > 0 && !codexBackend {
		payload["max_output_tokens"] = req.MaxTokens
	}
	if eff, reasoningDisabled := resolveOpenAIReasoningEffort(req); eff != "" {
		rMap := map[string]string{"effort": eff}
		if codexBackend {
			rMap["summary"] = "auto"
		}
		payload["reasoning"] = rMap
		payload["include"] = []string{"reasoning.encrypted_content"}
	} else if codexBackend && !reasoningDisabled && isOpenAIResponsesReasoningModel(req.Target.ModelID) {
		payload["reasoning"] = map[string]string{"summary": "auto"}
		payload["include"] = []string{"reasoning.encrypted_content"}
	} else if isOpenAIResponsesReasoningModel(req.Target.ModelID) {
		payload["include"] = []string{"reasoning.encrypted_content"}
	}
	if len(req.Tools) > 0 {
		tools := make([]map[string]any, 0, len(req.Tools))
		for _, t := range req.Tools {
			if useFreeformPatchTool && t.Name == "apply_patch" {
				tools = append(tools, map[string]any{
					"type":        "custom",
					"name":        t.Name,
					"description": freeformApplyPatchDescription(t.Description),
				})
				continue
			}
			// Responses API defaults function tool `strict` to true, which forces
			// optional parameters to be emitted as zero values or rejected on
			// non-strict tool schemas (bash, read, grep, mcp_call_tool, etc.).
			tools = append(tools, map[string]any{
				"type":        "function",
				"name":        t.Name,
				"description": t.Description,
				"parameters":  t.Parameters,
				"strict":      false,
			})
		}
		payload["tools"] = tools
		payload["parallel_tool_calls"] = true
	}
	if videos != nil {
		tools, _ := payload["tools"].([]map[string]any)
		payload["tools"] = append(tools, map[string]any{"type": "video_read", "execution": "client"})
		payload["parallel_tool_calls"] = false
		payload["include"] = []string{"reasoning.encrypted_content"}
	}
	if req.DisableTools && payload["tools"] != nil {
		payload["tool_choice"] = "none"
	}
	if codexBackend {
		llm.NormalizeCodexResponsesMap(payload)
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		return llm.StreamHTTPRequest{}, err
	}
	return llm.StreamHTTPRequest{Target: req.Target, Body: raw, SessionID: cacheKey}, nil
}

func parseOpenAIResponsesSSE(ctx context.Context, body io.Reader, emit func(StreamEvent)) error {
	type respCall struct {
		callID string
		name   string
		args   strings.Builder
	}
	calls := make(map[string]*respCall)
	customCalls := make(map[string]*respCall)
	var videoReply videoResponse
	emittedCalls := make(map[string]bool)
	emittedReasoningSig := make(map[string]bool)
	reasoningBlockByItem := make(map[string]int)
	reasoningHasSummary := make(map[string]bool)
	streamedTextByItem := make(map[string]*strings.Builder)
	itemPhase := make(map[string]string)
	textBlockByItem := make(map[string]int)
	var totalStreamedText strings.Builder
	var sawDeltaWithoutItemID bool
	var anyReasoningDeltaStreamed bool
	var terminal bool
	var incomplete bool
	finishReason := "stop"
	reasoningBlockIdx := 0
	reasoningActive := false
	activeReasoningItemID := ""
	pendingReasoningItemID := ""
	hasReasoningDelta := false
	needReasoningBreak := false
	lastSummaryIdx := -1
	textBlockIdx := 0
	activeTextItemID := ""
	pendingTextItemID := ""
	activeTextBlockIdx := 0
	ensureReasoningBlockForItem := func(itemID string) int {
		if itemID == "" && pendingReasoningItemID != "" {
			itemID = pendingReasoningItemID
		}
		if itemID != "" {
			if idx := reasoningBlockByItem[itemID]; idx > 0 {
				return idx
			}
		}
		if !reasoningActive {
			reasoningBlockIdx++
			reasoningActive = true
			activeReasoningItemID = itemID
			hasReasoningDelta = false
			needReasoningBreak = false
			lastSummaryIdx = -1
		}
		if itemID != "" {
			reasoningBlockByItem[itemID] = reasoningBlockIdx
			activeReasoningItemID = itemID
		}
		return reasoningBlockIdx
	}
	sealReasoningBlock := func() {
		if !reasoningActive {
			return
		}
		emit(StreamEvent{Kind: EventThinkingEnd, BlockIndex: reasoningBlockIdx})
		reasoningActive = false
		activeReasoningItemID = ""
		pendingReasoningItemID = ""
		hasReasoningDelta = false
		needReasoningBreak = false
		lastSummaryIdx = -1
	}
	sealActiveTextBlock := func() {
		pendingTextItemID = ""
		if activeTextBlockIdx == 0 {
			return
		}
		emit(StreamEvent{Kind: EventTextEnd, BlockIndex: activeTextBlockIdx, Phase: itemPhase[activeTextItemID]})
		activeTextBlockIdx = 0
		activeTextItemID = ""
	}
	ensureTextBlock := func(itemID, phase string) int {
		phase = strings.TrimSpace(phase)
		if itemID != "" {
			if phase != "" {
				itemPhase[itemID] = phase
			}
			if idx := textBlockByItem[itemID]; idx > 0 {
				activeTextItemID = itemID
				activeTextBlockIdx = idx
				return idx
			}
			if activeTextBlockIdx > 0 && activeTextItemID != itemID {
				sealActiveTextBlock()
			}
			textBlockIdx++
			textBlockByItem[itemID] = textBlockIdx
			activeTextItemID = itemID
			activeTextBlockIdx = textBlockIdx
			return textBlockIdx
		}
		if activeTextBlockIdx == 0 {
			textBlockIdx++
			activeTextBlockIdx = textBlockIdx
			activeTextItemID = ""
		}
		return activeTextBlockIdx
	}
	sealTextBlockForItem := func(itemID, phase string) {
		phase = strings.TrimSpace(phase)
		if itemID != "" && itemID == pendingTextItemID {
			pendingTextItemID = ""
		}
		if itemID != "" && phase != "" {
			itemPhase[itemID] = phase
		}
		idx := activeTextBlockIdx
		if itemID != "" {
			idx = textBlockByItem[itemID]
			if idx == 0 && activeTextBlockIdx > 0 && activeTextItemID == "" {
				idx = activeTextBlockIdx
				textBlockByItem[itemID] = idx
			}
			if phase == "" {
				phase = itemPhase[itemID]
			}
		}
		if idx > 0 {
			emit(StreamEvent{Kind: EventTextEnd, BlockIndex: idx, Phase: phase})
		}
		if idx > 0 && idx == activeTextBlockIdx {
			activeTextBlockIdx = 0
			activeTextItemID = ""
		}
	}

	emitFunctionCallItem := func(item map[string]any, allowIncomplete bool) error {
		itemID, _ := item["id"].(string)
		callID, _ := item["call_id"].(string)
		name, _ := item["name"].(string)
		argsStr, _ := item["arguments"].(string)
		itemIncomplete := allowIncomplete || item["status"] == "incomplete"
		if c := calls[itemID]; c != nil {
			if argsStr == "" {
				argsStr = c.args.String()
			}
			if callID == "" {
				callID = c.callID
			}
			if name == "" {
				name = c.name
			}
			delete(calls, itemID)
		}
		if callID == "" || name == "" {
			if itemIncomplete {
				emit(StreamEvent{Kind: EventTruncatedTool})
				return nil
			}
			return fmt.Errorf("incomplete responses tool call identity: %w", ErrIncompleteStream)
		}
		if emittedCalls[callID] {
			return nil
		}
		cleanedArgs, keep, vErr := validateCompletedToolJSON(argsStr, itemIncomplete)
		if vErr != nil {
			return vErr
		}
		if !keep {
			emit(StreamEvent{Kind: EventTruncatedTool})
			return nil
		}
		sealActiveTextBlock()
		sealReasoningBlock()
		emittedCalls[callID] = true
		emit(StreamEvent{
			Kind:     EventToolCallReady,
			ToolCall: &ToolCall{ID: callID, Name: name, Input: cleanedArgs},
		})
		return nil
	}

	emitCustomToolCallItem := func(item map[string]any, allowIncomplete bool) error {
		itemID, _ := item["id"].(string)
		callID, _ := item["call_id"].(string)
		name, _ := item["name"].(string)
		inputStr, _ := item["input"].(string)
		itemIncomplete := allowIncomplete || item["status"] == "incomplete"
		if c := customCalls[itemID]; c != nil {
			if inputStr == "" {
				inputStr = c.args.String()
			}
			if callID == "" {
				callID = c.callID
			}
			if name == "" {
				name = c.name
			}
			delete(customCalls, itemID)
		}
		if callID == "" || name == "" {
			if itemIncomplete {
				emit(StreamEvent{Kind: EventTruncatedTool})
				return nil
			}
			return fmt.Errorf("incomplete responses custom tool call identity: %w", ErrIncompleteStream)
		}
		if emittedCalls[callID] {
			return nil
		}
		status, _ := item["status"].(string)
		if status == "incomplete" || (allowIncomplete && status != "completed") {
			emit(StreamEvent{Kind: EventTruncatedTool})
			return nil
		}
		wrapped, wErr := wrapCustomToolCallInput(name, inputStr)
		if wErr != nil {
			return wErr
		}
		sealActiveTextBlock()
		sealReasoningBlock()
		emittedCalls[callID] = true
		emit(StreamEvent{
			Kind:     EventToolCallReady,
			ToolCall: &ToolCall{ID: callID, Name: name, Input: wrapped},
		})
		return nil
	}

	err := readSSEFramesUntil(ctx, body, &terminal, func(frame sseRawFrame) error {
		data := strings.TrimSpace(frame.Data)
		if data == "" || data == "[DONE]" {
			return nil
		}
		var raw map[string]any
		if json.Unmarshal([]byte(data), &raw) != nil {
			return nil
		}
		eventType := frame.Event
		if t, _ := raw["type"].(string); t != "" {
			eventType = t
		}
		if terminal && eventType != "error" && eventType != "response.failed" {
			return nil
		}
		switch eventType {
		case "error", "response.failed":
			return openAIStreamEventError("openai responses stream error: " + data)
		case "response.output_text.delta":
			if d, _ := raw["delta"].(string); d != "" {
				sealReasoningBlock()
				itemID, _ := raw["item_id"].(string)
				if itemID == "" && pendingTextItemID != "" {
					itemID = pendingTextItemID
				}
				if itemID != "" {
					sb := streamedTextByItem[itemID]
					if sb == nil {
						sb = &strings.Builder{}
						streamedTextByItem[itemID] = sb
					}
					sb.WriteString(d)
				} else {
					sawDeltaWithoutItemID = true
				}
				blkIdx := ensureTextBlock(itemID, itemPhase[itemID])
				totalStreamedText.WriteString(d)
				emit(StreamEvent{Kind: EventTextDelta, BlockIndex: blkIdx, Delta: d, Phase: itemPhase[itemID]})
			}
		case "response.reasoning_summary_part.added":
			sealActiveTextBlock()
			itemID, _ := raw["item_id"].(string)
			ensureReasoningBlockForItem(itemID)
			if hasReasoningDelta {
				needReasoningBreak = true
			}
			if _, ok := raw["summary_index"]; ok {
				lastSummaryIdx = intFromAny(raw["summary_index"])
			}
		case "response.reasoning_summary_text.delta", "response.reasoning_text.delta":
			if d, _ := raw["delta"].(string); d != "" {
				sealActiveTextBlock()
				itemID, _ := raw["item_id"].(string)
				rIdx := ensureReasoningBlockForItem(itemID)
				if eventType == "response.reasoning_summary_text.delta" {
					if _, ok := raw["summary_index"]; ok {
						idx := intFromAny(raw["summary_index"])
						if hasReasoningDelta && lastSummaryIdx >= 0 && idx != lastSummaryIdx {
							needReasoningBreak = true
						}
						lastSummaryIdx = idx
					}
				}
				if needReasoningBreak {
					emit(StreamEvent{Kind: EventThinkingDelta, BlockIndex: rIdx, Delta: "\n\n"})
					needReasoningBreak = false
				}
				hasReasoningDelta = true
				anyReasoningDeltaStreamed = true
				if activeReasoningItemID != "" {
					reasoningHasSummary[activeReasoningItemID] = true
				}
				emit(StreamEvent{Kind: EventThinkingDelta, BlockIndex: rIdx, Delta: d})
			}
		case "response.output_item.added":
			if item, ok := raw["item"].(map[string]any); ok {
				switch item["type"] {
				case "message":
					sealReasoningBlock()
					itemID, _ := item["id"].(string)
					if phase, _ := item["phase"].(string); strings.TrimSpace(phase) != "" && itemID != "" {
						itemPhase[itemID] = strings.TrimSpace(phase)
					}
					if activeTextBlockIdx > 0 && itemID != "" && activeTextItemID != itemID {
						sealActiveTextBlock()
					}
					if itemID != "" {
						pendingTextItemID = itemID
					}
				case "reasoning":
					sealActiveTextBlock()
					sealReasoningBlock()
					itemID, _ := item["id"].(string)
					pendingReasoningItemID = itemID
					ensureReasoningBlockForItem(itemID)
				case "function_call":
					sealActiveTextBlock()
					sealReasoningBlock()
					itemID, _ := item["id"].(string)
					callID, _ := item["call_id"].(string)
					name, _ := item["name"].(string)
					if itemID != "" {
						calls[itemID] = &respCall{callID: callID, name: name}
					}
				case "custom_tool_call":
					sealActiveTextBlock()
					sealReasoningBlock()
					itemID, _ := item["id"].(string)
					callID, _ := item["call_id"].(string)
					name, _ := item["name"].(string)
					if itemID != "" {
						customCalls[itemID] = &respCall{callID: callID, name: name}
					}
				}
			}
		case "response.function_call_arguments.delta":
			itemID, _ := raw["item_id"].(string)
			if c := calls[itemID]; c != nil {
				if d, _ := raw["delta"].(string); d != "" {
					c.args.WriteString(d)
				}
			}
		case "response.custom_tool_call_input.delta":
			itemID, _ := raw["item_id"].(string)
			if c := customCalls[itemID]; c != nil {
				if d, _ := raw["delta"].(string); d != "" {
					c.args.WriteString(d)
				}
			}
		case "response.output_item.done":
			item, ok := raw["item"].(map[string]any)
			if !ok {
				return nil
			}
			switch item["type"] {
			case "message":
				itemID, _ := item["id"].(string)
				phase, _ := item["phase"].(string)
				sealTextBlockForItem(itemID, phase)
			case "reasoning":
				itemID, _ := item["id"].(string)
				if enc, _ := item["encrypted_content"].(string); enc != "" {
					rIdx := ensureReasoningBlockForItem(itemID)
					emittedReasoningSig[enc] = true
					emit(StreamEvent{Kind: EventSignatureDelta, BlockIndex: rIdx, Delta: enc})
				}
				sealReasoningBlock()
			case "function_call":
				return emitFunctionCallItem(item, false)
			case "custom_tool_call":
				return emitCustomToolCallItem(item, false)
			case "video_metadata_call", "video_read_call":
				sealActiveTextBlock()
				sealReasoningBlock()
				return videoReply.emitCall(item, emittedCalls, emit)
			}
		case "response.completed", "response.incomplete":
			terminal = true
			if eventType == "response.incomplete" {
				incomplete = true
				finishReason = "incomplete"
			}
			if respObj, ok := raw["response"].(map[string]any); ok {
				if incomplete {
					if details, ok := respObj["incomplete_details"].(map[string]any); ok {
						switch details["reason"] {
						case "max_output_tokens":
							finishReason = "length"
						case "content_filter":
							finishReason = "content_filter"
						}
					}
				}
				// Backfill any output items omitted from incremental delta/output_item.done
				// events by compatible gateways, deduplicated against already-streamed items.
				if output, ok := respObj["output"].([]any); ok {
					videoReply.output = output
					matchedAnyStreamedItem := false
					for _, rawItem := range output {
						item, _ := rawItem.(map[string]any)
						if item == nil {
							continue
						}
						switch item["type"] {
						case "video_metadata_call", "video_read_call":
							if incomplete {
								return fmt.Errorf("incomplete client video response")
							}
							if err := videoReply.emitCall(item, emittedCalls, emit); err != nil {
								return err
							}
						case "function_call":
							if err := emitFunctionCallItem(item, incomplete); err != nil {
								return err
							}
						case "custom_tool_call":
							if err := emitCustomToolCallItem(item, incomplete); err != nil {
								return err
							}
						case "reasoning":
							itemID, _ := item["id"].(string)
							enc, _ := item["encrypted_content"].(string)
							if enc != "" && !emittedReasoningSig[enc] {
								existingIdx := 0
								skipSummary := false
								if itemID != "" && reasoningBlockByItem[itemID] > 0 {
									existingIdx = reasoningBlockByItem[itemID]
									skipSummary = reasoningHasSummary[itemID]
								} else if reasoningBlockIdx == 1 && len(reasoningBlockByItem) == 0 && len(emittedReasoningSig) == 0 && anyReasoningDeltaStreamed {
									existingIdx = 1
									skipSummary = true
									if itemID != "" {
										reasoningBlockByItem[itemID] = 1
									}
								}
								if existingIdx > 0 {
									if !skipSummary {
										if joined := extractResponsesReasoningSummary(item); joined != "" {
											emit(StreamEvent{Kind: EventThinkingDelta, BlockIndex: existingIdx, Delta: joined})
										}
									}
									emittedReasoningSig[enc] = true
									emit(StreamEvent{Kind: EventSignatureDelta, BlockIndex: existingIdx, Delta: enc})
								} else {
									sealActiveTextBlock()
									sealReasoningBlock()
									rIdx := ensureReasoningBlockForItem(itemID)
									if joined := extractResponsesReasoningSummary(item); joined != "" {
										emit(StreamEvent{Kind: EventThinkingDelta, BlockIndex: rIdx, Delta: joined})
									}
									emittedReasoningSig[enc] = true
									emit(StreamEvent{Kind: EventSignatureDelta, BlockIndex: rIdx, Delta: enc})
									sealReasoningBlock()
								}
							}
						case "message":
							itemID, _ := item["id"].(string)
							phase, _ := item["phase"].(string)
							phase = strings.TrimSpace(phase)
							if itemID != "" && phase != "" {
								itemPhase[itemID] = phase
							} else if itemID != "" && phase == "" {
								phase = itemPhase[itemID]
							}
							var fullText strings.Builder
							if content, ok := item["content"].([]any); ok {
								for _, rawBlk := range content {
									blk, _ := rawBlk.(map[string]any)
									if blk != nil && blk["type"] == "output_text" {
										if txt, _ := blk["text"].(string); txt != "" {
											fullText.WriteString(txt)
										}
									}
								}
							}
							completed := fullText.String()
							if completed == "" {
								continue
							}
							var streamedSoFar string
							if itemID != "" {
								if sb := streamedTextByItem[itemID]; sb != nil {
									streamedSoFar = sb.String()
									matchedAnyStreamedItem = true
								} else if sawDeltaWithoutItemID || len(streamedTextByItem) == 0 {
									streamedSoFar = totalStreamedText.String()
								} else if totalStreamedText.Len() > 0 && !matchedAnyStreamedItem && strings.HasPrefix(completed, totalStreamedText.String()) {
									streamedSoFar = totalStreamedText.String()
									matchedAnyStreamedItem = true
								}
							} else {
								streamedSoFar = totalStreamedText.String()
							}
							if strings.HasPrefix(completed, streamedSoFar) {
								if rem := strings.TrimPrefix(completed, streamedSoFar); rem != "" {
									sealReasoningBlock()
									blkIdx := ensureTextBlock(itemID, phase)
									if itemID != "" {
										sb := streamedTextByItem[itemID]
										if sb == nil {
											sb = &strings.Builder{}
											streamedTextByItem[itemID] = sb
										}
										sb.WriteString(rem)
									}
									totalStreamedText.WriteString(rem)
									emit(StreamEvent{Kind: EventTextDelta, BlockIndex: blkIdx, Delta: rem, Phase: phase})
								}
							}
							if phase != "" {
								if itemID != "" && textBlockByItem[itemID] > 0 {
									sealTextBlockForItem(itemID, phase)
								} else if textBlockIdx > 0 && (itemID == "" || sawDeltaWithoutItemID) {
									emit(StreamEvent{Kind: EventTextEnd, BlockIndex: textBlockIdx, Phase: phase})
								}
							}
						}
					}
				}
				if u, ok := respObj["usage"].(map[string]any); ok {
					tu := &TokenUsage{
						Input:  intFromAny(u["input_tokens"]),
						Output: intFromAny(u["output_tokens"]),
					}
					if inDet, ok := u["input_tokens_details"].(map[string]any); ok {
						tu.CacheRead = intFromAny(inDet["cached_tokens"])
						if cw := intFromAny(inDet["cache_write_tokens"]); cw > 0 {
							tu.CacheWrite = cw
						} else if cw := intFromAny(inDet["cache_creation_input_tokens"]); cw > 0 {
							tu.CacheWrite = cw
						}
					}
					if outDet, ok := u["output_tokens_details"].(map[string]any); ok {
						tu.Reasoning = intFromAny(outDet["reasoning_tokens"])
					}
					normalizeInclusiveUsage(tu)
					if details, ok := u["input_tokens_details"].(map[string]any); ok {
						recordCacheCoverageFromMap(tu, details, "cached_tokens", "cache_write_tokens", "cache_creation_input_tokens")
					}
					emit(StreamEvent{Kind: EventUsage, Usage: tu})
				}
			}
		}
		return nil
	})
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if err != nil {
		// Once an explicit terminal event (response.completed / response.incomplete)
		// has already delivered final output and usage, a subsequent transport reset
		// before clean EOF must not discard or re-run the completed step.
		if !terminal || !isPostTerminalDisconnectError(err) {
			return err
		}
	}
	if !terminal {
		return ErrIncompleteStream
	}
	// Any buffered function_call or custom_tool_call that never reached output_item.done without length truncation is corrupt.
	if len(calls) > 0 || len(customCalls) > 0 {
		if !incomplete {
			return fmt.Errorf("unfinished responses tool call stream: %w", ErrIncompleteStream)
		}
		emit(StreamEvent{Kind: EventTruncatedTool})
	}
	emit(StreamEvent{Kind: EventFinish, Finish: finishReason})
	return nil
}
