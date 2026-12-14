# hoxi-agent

Reusable in-process Go Agent Engine extracted from [Hoxi](https://github.com/hoxiai/hoxi) for desktop, server control panels (such as **GoPanel**), CLI tools, and automation workers.

Zero heavy third-party dependencies — only Go standard library plus `golang.org/x/sys` and `golang.org/x/text`.

## Packages

| Package | Purpose |
| :--- | :--- |
| `agent` | Multi-step agentic loop (`Engine.RunTurn`), 4 streaming protocol drivers (Anthropic Messages, OpenAI Chat, OpenAI Responses, Google Gemini), parallel read-only tool execution, steering, retry/loop/omission guards, context compaction & summarization, subtasks, MCP (stdio & Streamable HTTP), and modular tool registrars. |
| `llm` | Provider-agnostic streaming contracts (`StreamClient`, `StreamTarget`, `StreamHTTPRequest`, `TokenUsage`), error classification (`ClassifyError`, `FaultKind`), retry/reset parsers, reasoning effort clamping, and agent spec/policy evaluators. |
| `transport` | Lightweight `llm.StreamClient` implementation backed by explicit `net/http` transports with stall detection, HTTP/1.1 fallback, `Retry-After` parsing, and sanitized `StreamHTTPError`. |
| `subproc` | Cross-platform subprocess creation (`Command`, `CommandContext`), Windows console hiding, process-group tying, and UTF-8/GBK output decoding. |
| `hoxiconfig` | Optional JSONC `hoxi.json` project config loader, schema validation, and non-mutating overlay merge. |

## Quickstart (GoPanel / Custom Server Host)

```go
package main

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/hoxiai/hoxi-agent/agent"
	"github.com/hoxiai/hoxi-agent/llm"
	"github.com/hoxiai/hoxi-agent/transport"
)

type DockerPSTool struct{}

func (DockerPSTool) Name() string        { return "docker_ps" }
func (DockerPSTool) Description() string { return "List running containers on this host." }
func (DockerPSTool) IsReadOnly() bool    { return true }
func (DockerPSTool) Parameters() map[string]any {
	return map[string]any{"type": "object", "properties": map[string]any{}}
}
func (DockerPSTool) Execute(ctx context.Context, tc agent.ToolContext, input json.RawMessage) (agent.ToolOutput, error) {
	return agent.ToolOutput{Title: "docker ps", Output: "nginx:alpine (Up 2h)"}, nil
}

func main() {
	stream := transport.NewClient(
		transport.WithProvider(transport.ProviderConfig{
			ID:       "ainode",
			Protocol: llm.ProtocolOpenAI,
			BaseURL:  "https://api.ainode.run/v1",
			APIKey:   "sk-...",
		}),
	)

	reg := agent.NewEmptyRegistry()
	agent.RegisterReadOnlyFileTools(reg) // optional: read, glob, grep
	reg.Register(DockerPSTool{})

	eng := agent.NewCustomEngine(
		stream,
		reg,
		agent.WithCustomSystemPrompt(),
		agent.WithDisableProjectConfig(),
	)

	_ = eng.RunTurn(context.Background(), agent.TurnRequest{
		SessionID:  "ops_1",
		ProviderID: "ainode",
		ModelID:    "claude-sonnet-4-6",
		System:     "You are a Linux server operations assistant.",
		UserPrompt: "Check running containers.",
		PermissionHook: func(ctx context.Context, req agent.PermissionRequest) error {
			// Enforce host approval / RBAC / audit logging here.
			return nil
		},
		Sink: agent.EventSinkFunc(func(evt agent.EngineEvent) {
			if evt.Kind == agent.EngineTextDelta {
				fmt.Print(evt.Text)
			}
		}),
	})
}
```

## Full Coding Preset (Hoxi Compatibility)

Hoxi Desktop uses `agent.NewDefaultEngine(stream)` (pre-wired with the full tool registry, `hoxi.json` project config overlay, rules loading, and host-tool hooks) alongside `agent.SetDiagnosticRecorder(...)`, `agent.SetEngineAuthPathFunc(...)`, and `llm.SetGlobalHomeDirFunc(...)`.

Use `TurnRequest.SetAllowedHostTools` before `RunTurn` to restrict the preset's optional desktop tools to capabilities actually installed on the host:

```go
if err := turn.SetAllowedHostTools([]string{"hoxi_browser", "hoxi_computer"}); err != nil {
    return err
}
return engine.RunTurn(ctx, turn)
```

The optional names are `hoxi_browser`, `hoxi_computer`, `hoxi_data`, `hoxi_image`, `hoxi_music`, `hoxi_schedule`, `hoxi_sound`, `hoxi_speech`, `hoxi_tools` and `hoxi_video`. `turn.SupportsHostTool(name)` checks SDK vocabulary only. Omitting the setter preserves the existing preset; calling it with `nil` or an empty slice disables them all. Unknown names return an error and disable the optional tools. The restriction does not grant permissions or register missing implementations. It applies to eager schemas, on-demand discovery, direct and proxied execution, and child turns. A project cannot expand it. Keep `PermissionHook` and live availability checks in `HostInvoke` for revocations during a turn. For a minimal registry without the coding preset, use `NewCustomEngine` instead.

For non-coding workflows, `turn.SetWorkflowGuidance(text)` supplies trusted host instructions instead of coding tips and omits `hoxi_code_index` from the advertised catalog for the turn and its subtasks. Read-only subtasks still get read-only guidance. Pass an empty string to restore the default. This is a presentation choice, not authorization: keep tool restrictions and permission checks in place. No application-specific prompt tags are needed.

## Optional client-side video understanding

For the official OpenAI Responses API and `gpt-6.3-astra`, check `target.SupportsClientVideoRead()` and pass trusted clips as `agent.ContentClientVideo` blocks in `TurnRequest.UserBlocks` (`Data` is standard base64, not a URL; set `MimeType` and `Filename`). This is analysis, not video generation. It requires local `ffmpeg` and `ffprobe` with `fd:` support on `PATH`.

Require explicit consent in `PermissionHook` for every `video_read` request, including metadata. Do not use an unconditional allow hook. Original files stay local, but approved metadata, frames and audio go to OpenAI and may be resent and billed during the turn. Custom `StreamClient` implementations must pin the destination and reject redirects. Decoder limits are not an OS sandbox.

Each turn accepts up to 8 clips (20 MiB total), 12 reads and 16 MiB of encoded results before replay. Each read is limited to 30 seconds, 32 frames and 20 seconds of decoding time. Reattach clips for new reads in subsequent turns.
