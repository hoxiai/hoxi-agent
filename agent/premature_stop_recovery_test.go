package agent

import (
	"context"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hoxiai/hoxi-agent/llm"
)

func TestPrematureToolFreeStopRecovery_ShopArkExactRepro(t *testing.T) {
	ws := t.TempDir()
	if err := os.WriteFile(filepath.Join(ws, "status.txt"), []byte("clean\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	client := &captureResponsesClient{
		target: llm.StreamTarget{
			ProviderID:   "ainode-pro",
			ModelID:      "gpt-6.2-sol",
			BaseURL:      "https://api.ainode.run/v1",
			Protocol:     llm.ProtocolOpenAIResponses,
			HasEndpoint:  true,
			ContextLimit: 1_050_000,
			OutputLimit:  128_000,
		},
		responses: []func(int) (*http.Response, error){
			func(int) (*http.Response, error) {
				// Exact reproduction of upstream New API returning reasoning + unphased
				// 2-sentence Chinese preamble + response.completed with no tools and no usage.
				return okSSEResponse(strings.Join([]string{
					`data: {"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs_1"}}`,
					`data: {"type":"response.reasoning_summary_text.delta","item_id":"rs_1","summary_index":0,"delta":"**Checking release defaults**"}`,
					`data: {"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_1","encrypted_content":"gAAAAABtest"}}`,
					`data: {"type":"response.output_item.added","output_index":1,"item":{"type":"message","id":"msg_1"}}`,
					`data: {"type":"response.output_text.delta","item_id":"msg_1","delta":"我先复核本次改动和所有独立仓的未提交内容，再按 Shopark 发版流程核对版本、Tag 和部署目标。容器要等源码提交并通过 Tag 校验后才会构建。"}`,
					`data: {"type":"response.output_item.done","output_index":1,"item":{"type":"message","id":"msg_1"}}`,
					`data: {"type":"response.completed","response":{"id":"resp_1","status":"completed"}}`,
				}, "\n\n") + "\n\n")
			},
			func(int) (*http.Response, error) {
				return okSSEResponse(strings.Join([]string{
					`data: {"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"read","arguments":"{\"filePath\":\"status.txt\"}"}}`,
					`data: {"type":"response.completed","response":{"id":"resp_2","status":"completed","usage":{"input_tokens":500,"output_tokens":30}}}`,
				}, "\n\n") + "\n\n")
			},
			func(int) (*http.Response, error) {
				return okSSEResponse(strings.Join([]string{
					`data: {"type":"response.output_text.delta","item_id":"msg_2","delta":"复核完成，状态正常。"}`,
					`data: {"type":"response.completed","response":{"id":"resp_3","status":"completed","usage":{"input_tokens":540,"output_tokens":20}}}`,
				}, "\n\n") + "\n\n")
			},
		},
	}

	var diags []DiagnosticEntry
	eng := NewDefaultEngine(client)
	eng.onDiagnostic = func(entry DiagnosticEntry) {
		diags = append(diags, entry)
	}

	var completedTools int
	var finish string
	var text strings.Builder
	err := eng.RunTurn(context.Background(), TurnRequest{
		SessionID:   "ses_shopark_repro",
		WorktreeDir: ws,
		Mode:        "build",
		ProviderID:  "ainode-pro",
		ModelID:     "gpt-6.2-sol",
		Effort:      "xhigh",
		UserPrompt:  "复核，提交所有代码，然后打包上线、容器等",
		Sink: EventSinkFunc(func(evt EngineEvent) {
			switch evt.Kind {
			case EngineToolCompleted:
				completedTools++
			case EngineTextDelta:
				text.WriteString(evt.Text)
			case EngineTurnFinish:
				finish = evt.Finish
			}
		}),
	})
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if len(client.bodies) != 3 {
		t.Fatalf("expected 3 requests (preamble -> recovered tool -> final), got %d", len(client.bodies))
	}
	if completedTools != 1 || finish != "stop" {
		t.Fatalf("expected 1 completed tool and finish=stop, got tools=%d finish=%q", completedTools, finish)
	}
	if !strings.Contains(text.String(), "复核完成，状态正常。") {
		t.Fatalf("expected final answer text, got %q", text.String())
	}
	if len(diags) != 1 || !strings.Contains(diags[0].Message, prematureStopReasonTransitionalPreamble) {
		t.Fatalf("expected transitional_preamble diagnostic, got %+v", diags)
	}
}

func TestPrematureToolFreeStopRecovery_CommentaryOnlyAndBound(t *testing.T) {
	t.Run("explicit commentary phase recovers once and continues", func(t *testing.T) {
		client := &captureResponsesClient{
			target: llm.StreamTarget{
				ProviderID: "openai", ModelID: "gpt-6.2-sol", BaseURL: "https://api.openai.com/v1",
				Protocol: llm.ProtocolOpenAIResponses, HasEndpoint: true,
			},
			responses: []func(int) (*http.Response, error){
				func(int) (*http.Response, error) {
					return okSSEResponse(strings.Join([]string{
						`data: {"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"m1","phase":"commentary"}}`,
						`data: {"type":"response.output_text.delta","item_id":"m1","delta":"Inspecting the repository layout."}`,
						`data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"m1","phase":"commentary"}}`,
						`data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":100,"output_tokens":10}}}`,
					}, "\n\n") + "\n\n")
				},
				func(int) (*http.Response, error) {
					return okSSEResponse(strings.Join([]string{
						`data: {"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"m2","phase":"final_answer"}}`,
						`data: {"type":"response.output_text.delta","item_id":"m2","delta":"All checks are green."}`,
						`data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"m2","phase":"final_answer"}}`,
						`data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":130,"output_tokens":10}}}`,
					}, "\n\n") + "\n\n")
				},
			},
		}
		var diags []DiagnosticEntry
		eng := NewDefaultEngine(client)
		eng.onDiagnostic = func(e DiagnosticEntry) { diags = append(diags, e) }
		if err := eng.RunTurn(context.Background(), TurnRequest{
			SessionID: "ses_commentary_stop", WorktreeDir: t.TempDir(), Mode: "build",
			ProviderID: "openai", ModelID: "gpt-6.2-sol", UserPrompt: "Audit repo",
		}); err != nil {
			t.Fatalf("RunTurn failed: %v", err)
		}
		if len(client.bodies) != 2 {
			t.Fatalf("expected 2 requests, got %d", len(client.bodies))
		}
		if len(diags) != 1 || !strings.Contains(diags[0].Message, prematureStopReasonCommentaryOnly) {
			t.Fatalf("expected commentary_only diagnostic, got %+v", diags)
		}
	})

	t.Run("bounded to one recovery even if second reply is still commentary", func(t *testing.T) {
		commentarySSE := strings.Join([]string{
			`data: {"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"m1","phase":"commentary"}}`,
			`data: {"type":"response.output_text.delta","item_id":"m1","delta":"Checking now."}`,
			`data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"m1","phase":"commentary"}}`,
			`data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":100,"output_tokens":5}}}`,
		}, "\n\n") + "\n\n"
		client := &captureResponsesClient{
			target: llm.StreamTarget{
				ProviderID: "openai", ModelID: "gpt-6.2-sol", BaseURL: "https://api.openai.com/v1",
				Protocol: llm.ProtocolOpenAIResponses, HasEndpoint: true,
			},
			responses: []func(int) (*http.Response, error){
				func(int) (*http.Response, error) { return okSSEResponse(commentarySSE) },
				func(int) (*http.Response, error) { return okSSEResponse(commentarySSE) },
			},
		}
		var finish string
		if err := NewDefaultEngine(client).RunTurn(context.Background(), TurnRequest{
			SessionID: "ses_commentary_bound", WorktreeDir: t.TempDir(), Mode: "build",
			ProviderID: "openai", ModelID: "gpt-6.2-sol", UserPrompt: "Audit repo",
			Sink: EventSinkFunc(func(evt EngineEvent) {
				if evt.Kind == EngineTurnFinish {
					finish = evt.Finish
				}
			}),
		}); err != nil {
			t.Fatalf("RunTurn failed: %v", err)
		}
		if len(client.bodies) != 2 || finish != "stop" {
			t.Fatalf("expected bounded 2 requests and finish=stop, got %d finish=%q", len(client.bodies), finish)
		}
	})

	t.Run("explicit final_answer phase never triggers recovery", func(t *testing.T) {
		client := &captureResponsesClient{
			target: llm.StreamTarget{
				ProviderID: "openai", ModelID: "gpt-6.2-sol", BaseURL: "https://api.openai.com/v1",
				Protocol: llm.ProtocolOpenAIResponses, HasEndpoint: true,
			},
			responses: []func(int) (*http.Response, error){
				func(int) (*http.Response, error) {
					return okSSEResponse(strings.Join([]string{
						`data: {"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"m1","phase":"final_answer"}}`,
						`data: {"type":"response.output_text.delta","item_id":"m1","delta":"我先给你总结一下现状。"}`,
						`data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"m1","phase":"final_answer"}}`,
						`data: {"type":"response.completed","response":{"status":"completed"}}`,
					}, "\n\n") + "\n\n")
				},
			},
		}
		if err := NewDefaultEngine(client).RunTurn(context.Background(), TurnRequest{
			SessionID: "ses_final_phase", WorktreeDir: t.TempDir(), Mode: "build",
			ProviderID: "openai", ModelID: "gpt-6.2-sol", UserPrompt: "Summarize",
		}); err != nil {
			t.Fatalf("RunTurn failed: %v", err)
		}
		if len(client.bodies) != 1 {
			t.Fatalf("expected 1 request for explicit final_answer, got %d", len(client.bodies))
		}
	})
}

func TestPrematureToolFreeStopRecovery_MissingUsageRequiresObservedBaseline(t *testing.T) {
	ws := t.TempDir()
	if err := os.WriteFile(filepath.Join(ws, "a.txt"), []byte("ok\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	t.Run("recovers when prior turn observed usage and Responses step drops usage", func(t *testing.T) {
		client := &captureResponsesClient{
			target: llm.StreamTarget{
				ProviderID: "ainode-pro", ModelID: "gpt-6.2-sol", BaseURL: "https://api.ainode.run/v1",
				Protocol: llm.ProtocolOpenAIResponses, HasEndpoint: true,
			},
			responses: []func(int) (*http.Response, error){
				// Turn 1 establishes usage telemetry baseline in turnContextMap.
				func(int) (*http.Response, error) {
					return okSSEResponse(strings.Join([]string{
						`data: {"type":"response.output_text.delta","item_id":"m0","delta":"已修好。"}`,
						`data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":400,"output_tokens":10}}}`,
					}, "\n\n") + "\n\n")
				},
				// Turn 2 step 1 drops usage and stops with a brief unphased non-prefix note.
				func(int) (*http.Response, error) {
					return okSSEResponse(strings.Join([]string{
						`data: {"type":"response.output_text.delta","item_id":"m1","delta":"Checking repository git status and release tags."}`,
						`data: {"type":"response.completed","response":{"status":"completed"}}`,
					}, "\n\n") + "\n\n")
				},
				// Turn 2 step 2 recovers and runs tool.
				func(int) (*http.Response, error) {
					return okSSEResponse(strings.Join([]string{
						`data: {"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"read","arguments":"{\"filePath\":\"a.txt\"}"}}`,
						`data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":460,"output_tokens":20}}}`,
					}, "\n\n") + "\n\n")
				},
				func(int) (*http.Response, error) {
					return okSSEResponse(strings.Join([]string{
						`data: {"type":"response.output_text.delta","item_id":"m2","delta":"已复核完毕。"}`,
						`data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":500,"output_tokens":10}}}`,
					}, "\n\n") + "\n\n")
				},
			},
		}
		var diags []DiagnosticEntry
		eng := NewDefaultEngine(client)
		eng.onDiagnostic = func(e DiagnosticEntry) { diags = append(diags, e) }

		if err := eng.RunTurn(context.Background(), TurnRequest{
			SessionID: "ses_missing_usage", WorktreeDir: ws, Mode: "build",
			ProviderID: "ainode-pro", ModelID: "gpt-6.2-sol", UserPrompt: "Fix bug",
		}); err != nil {
			t.Fatalf("turn 1 failed: %v", err)
		}
		if err := eng.RunTurn(context.Background(), TurnRequest{
			SessionID: "ses_missing_usage", WorktreeDir: ws, Mode: "build",
			ProviderID: "ainode-pro", ModelID: "gpt-6.2-sol", UserPrompt: "Review and release",
		}); err != nil {
			t.Fatalf("turn 2 failed: %v", err)
		}
		if len(client.bodies) != 4 {
			t.Fatalf("expected 4 total requests across both turns, got %d", len(client.bodies))
		}
		if len(diags) != 1 || !strings.Contains(diags[0].Message, prematureStopReasonMissingUsageStop) {
			t.Fatalf("expected missing_usage_stop diagnostic, got %+v", diags)
		}
	})

	t.Run("usage-less proxy without baseline does not spuriously retry non-preamble text", func(t *testing.T) {
		client := &captureResponsesClient{
			target: llm.StreamTarget{
				ProviderID: "custom-relay", ModelID: "gpt-6.2-sol", BaseURL: "https://relay.example.com/v1",
				Protocol: llm.ProtocolOpenAIResponses, HasEndpoint: true,
			},
			responses: []func(int) (*http.Response, error){
				func(int) (*http.Response, error) {
					return okSSEResponse(strings.Join([]string{
						`data: {"type":"response.output_text.delta","item_id":"m1","delta":"Everything looks consistent."}`,
						`data: {"type":"response.completed","response":{"status":"completed"}}`,
					}, "\n\n") + "\n\n")
				},
			},
		}
		if err := NewDefaultEngine(client).RunTurn(context.Background(), TurnRequest{
			SessionID: "ses_no_baseline", WorktreeDir: ws, Mode: "build",
			ProviderID: "custom-relay", ModelID: "gpt-6.2-sol", UserPrompt: "Check",
		}); err != nil {
			t.Fatalf("RunTurn failed: %v", err)
		}
		if len(client.bodies) != 1 {
			t.Fatalf("expected 1 request for usage-less relay, got %d", len(client.bodies))
		}
	})

	t.Run("completion claim or ask mode does not retry on missing usage", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			mode string
			text string
		}{
			{name: "zh completion", mode: "build", text: "已修好，测试已通过。"},
			{name: "en completion", mode: "build", text: "Done, all checks passed."},
			{name: "question", mode: "build", text: "需要先提交还是先部署？"},
			{name: "ask mode", mode: "ask", text: "该配置项默认开启。"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				tracker := newContextTokenTracker()
				tracker.hasObservation = true
				res := stepStreamResult{
					asstBlocks: []ContentBlock{{Type: ContentText, Text: tc.text}},
					stepFinish: "stop",
				}
				target := llm.StreamTarget{Protocol: llm.ProtocolOpenAIResponses}
				specs := []ToolSpec{{Name: "read"}}
				if got := classifyPrematureToolFreeStop(res, target, tc.mode, specs, tracker, 1, 16, 0); got != "" {
					t.Fatalf("expected no recovery for %s (%q), got %q", tc.name, tc.text, got)
				}
			})
		}
	})
}

func TestIsNativeTransitionalActionPreamble_Guards(t *testing.T) {
	shouldMatch := []string{
		"我先复核本次改动和所有独立仓的未提交内容，再按 Shopark 发版流程核对版本、Tag 和部署目标。容器要等源码提交并通过 Tag 校验后才会构建。",
		"Let me inspect internal/gateway/tunnel.go next.",
		"I'll first check the git status across submodules. Containers stay untouched until tags pass.",
		"现在验证 Go 单测和前端构建。",
		"好的，接下来我查看日志并定位原因。",
	}
	for _, s := range shouldMatch {
		if !isNativeTransitionalActionPreamble(s) {
			t.Fatalf("expected transitional preamble match for %q", s)
		}
	}

	shouldNotMatch := []string{
		"已修好。部署后普通店铺可以卸载未启用主题。",
		"我赞成。现在的方案更统一。\n\n我会去掉渐变，只保留两层机架轮廓。",
		"我先确认一下：你需要同时部署官网和容器吗？",
		"我先确认一下：**需要先提交再部署吗？**",
		"我先说明一下背景。\n   \n我会保留原方案。",
		"接下来我建议采用方案 B：\n- 方案 A 改动面大\n- 方案 B 风险低",
		"我先给结论，问题已修复。\n```go\nreturn nil\n```",
		"我先确认下结论。已完成全部修复。",
		"Let me know if you want me to proceed with deployment?",
		"Let me know if you want me to proceed with deployment.",
		"好的，接下来有需要让我知道。",
		"[[goal:achieved]] All release checks passed.",
	}
	for _, s := range shouldNotMatch {
		if isNativeTransitionalActionPreamble(s) {
			t.Fatalf("expected NO transitional preamble match for %q", s)
		}
	}
}
