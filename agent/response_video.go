package agent

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/hoxiai/hoxi-agent/llm"
)

const (
	maxVideoSourceBytes = 20 << 20
	maxVideoResultBytes = 16 << 20
	maxVideoCalls       = 12
)

// The turn owns both the immutable sources and the wire-only results. Neither
// belongs in tool logs, canonical history, subagent prompts or a session cache.
type videoTurn struct {
	provider string
	refs     []string // attachment order, also used to restore compacted references
	clips    map[string]string
	labels   map[string]string
	calls    map[string]*videoCall
	source   int
	used     int
}

// Also scrub a just-drained steer on early return, before the next step can
// register it. Never hand raw media to an SDK history persistence callback.
func withoutClientVideos(msgs []Message) []Message {
	var drop videoTurn
	drop.prepare(msgs, llm.StreamTarget{}, 1)
	return msgs
}

func (v *videoTurn) prepare(msgs []Message, target llm.StreamTarget, depth int) {
	for i, m := range msgs {
		var copyBlocks []ContentBlock
		for j, b := range m.Content {
			if b.Type != ContentClientVideo {
				continue
			}
			if copyBlocks == nil {
				copyBlocks = append([]ContentBlock(nil), m.Content...)
				msgs[i].Content = copyBlocks
			}
			copyBlocks[j] = ContentBlock{Type: ContentText, Text: "[Video unavailable for this request]"}
			if depth != 0 || m.Role != RoleUser || blocksHaveToolResult(m.Content) || !target.SupportsClientVideoRead() ||
				!strings.HasPrefix(b.MimeType, "video/") || b.Data == "" || len(b.Data) > (maxVideoSourceBytes+2)/3*4-v.source || len(v.clips) >= 8 {
				continue
			}
			if v.clips == nil {
				v.provider, v.clips, v.calls = target.ProviderID, make(map[string]string), make(map[string]*videoCall)
				v.labels = make(map[string]string)
			}
			if v.provider != target.ProviderID {
				continue
			}
			var key [12]byte
			rand.Read(key[:])
			id := "clip_" + hex.EncodeToString(key[:])
			v.refs = append(v.refs, id)
			v.labels[id] = fmt.Sprintf("#%d %s", len(v.clips)+1, filepath.Base(strings.ReplaceAll(b.Filename, `\`, "/")))
			v.clips[id] = b.Data
			v.source += len(b.Data)
			copyBlocks[j] = ContentBlock{Type: ContentText, ID: id, Text: "[Local video attachment]"}
		}
	}
}

func (v *videoTurn) forTarget(t llm.StreamTarget) *videoTurn {
	if v != nil && len(v.clips) > 0 && t.ProviderID == v.provider && t.SupportsClientVideoRead() {
		return v
	}
	return nil
}

func (v *videoTurn) hasRef(id string) bool {
	return v != nil && id != "" && v.clips[id] != ""
}

// Compaction may keep only the last call/result pair. Restore missing references
// ahead of that pair on the approved wire only, never in the checkpoint itself.
func (v *videoTurn) withRefs(msgs []Message) []Message {
	if v == nil {
		return msgs
	}
	seen := make(map[string]bool, len(v.refs))
	for _, m := range msgs {
		if m.Role == RoleUser {
			for _, b := range m.Content {
				if b.Type == ContentText && v.hasRef(b.ID) {
					seen[b.ID] = true
				}
			}
		}
	}
	var missing []ContentBlock
	for _, id := range v.refs {
		if !seen[id] {
			missing = append(missing, ContentBlock{Type: ContentText, ID: id})
		}
	}
	if len(missing) == 0 {
		return msgs
	}
	return append([]Message{{Role: RoleUser, Content: missing}}, msgs...)
}

// The terminal Responses event holds the original reasoning/message items and
// order, even if the call was already emitted from output_item.done.
type videoResponse struct{ output []any }

type videoCall struct {
	reply  *videoResponse
	item   map[string]any
	video  string
	turn   *videoTurn
	result json.RawMessage
}

// A normal function_call named video_read cannot mint this private marker.
func (r *videoResponse) emitCall(item map[string]any, emitted map[string]bool, emit func(StreamEvent)) error {
	callID, _ := item["call_id"].(string)
	id, _ := item["video_id"].(string)
	read := item["type"] == "video_read_call"
	if strings.TrimSpace(callID) == "" || len(callID) > 128 || id == "" || len(id) > 128 || item["file_id"] != nil ||
		(item["execution"] != "client" && !(read && item["execution"] == nil)) || ((read || item["status"] != nil) && item["status"] != "completed") {
		return errors.New("invalid or incomplete client video call")
	}
	if emitted[callID] {
		return nil
	}
	item["execution"] = "client"
	// Expose only the bounds and destination for approval. Replay the native
	// item including its id, frame options and compression, not a function call.
	args := map[string]any{"action": item["type"], "videoID": id, "destination": "https://api.openai.com/v1/responses"}
	for _, name := range []string{"start_seconds", "end_seconds", "modalities", "frames"} {
		if val := item[name]; val != nil {
			args[name] = val
		}
	}
	input, err := json.Marshal(args)
	if err != nil || len(input) > 4096 {
		return errors.New("invalid video read options")
	}
	emitted[callID] = true
	emit(StreamEvent{Kind: EventToolCallReady, ToolCall: &ToolCall{
		ID: callID, Name: "video_read", Input: input, video: &videoCall{reply: r, item: item, video: id},
	}})
	return nil
}

func (v *videoTurn) bind(calls []ToolCall, target llm.StreamTarget, finish string) error {
	for _, c := range calls {
		if c.video == nil {
			continue
		}
		if finish != "stop" {
			return errors.New("incomplete client video response")
		}
		if !v.forTarget(target).hasRef(c.video.video) || c.ID != c.video.item["call_id"] || v.calls[c.ID] != nil {
			return errors.New("unrecognized or repeated client video reference")
		}
		if len(v.calls) >= maxVideoCalls {
			return errors.New("video read limit reached; ask about a shorter interval")
		}
		c.video.turn = v
		v.calls[c.ID] = c.video
	}
	return nil
}

// Replay complete video steps, including reasoning IDs, summaries and phases.
// Fall back to canonical projection for mixed/edited exchanges. Never replay a
// stripped signature or replace an approved call with different terminal args.
func (v *videoTurn) replayStep(m Message) []map[string]any {
	if v == nil || m.Role != RoleAssistant {
		return nil
	}
	var calls []*videoCall
	var signatures []string
	for _, b := range m.Content {
		switch b.Type {
		case ContentToolUse:
			c := v.calls[b.ID]
			if c == nil || c.reply == nil {
				return nil
			}
			calls = append(calls, c)
		case ContentThinking:
			if b.Signature != "" {
				signatures = append(signatures, b.Signature)
			}
		}
	}
	if len(calls) == 0 {
		return nil
	}
	var items []map[string]any
	for _, raw := range calls[0].reply.output {
		item, _ := raw.(map[string]any)
		switch item["type"] {
		case "reasoning":
			if sig, _ := item["encrypted_content"].(string); sig != "" {
				if len(signatures) == 0 || signatures[0] != sig {
					return nil
				}
				signatures = signatures[1:]
			}
		case "message":
		case "video_metadata_call", "video_read_call":
			if len(calls) == 0 || item["call_id"] != calls[0].item["call_id"] {
				return nil
			}
			item, calls = calls[0].item, calls[1:]
		default:
			return nil
		}
		items = append(items, item)
	}
	if len(calls) != 0 || len(signatures) != 0 {
		return nil
	}
	return items
}

func (v *videoTurn) replay(b ContentBlock) map[string]any {
	if v == nil {
		return nil
	}
	if b.Type == ContentToolUse && v.calls[b.ID] != nil {
		return v.calls[b.ID].item
	}
	c := v.calls[b.ToolUseID]
	if b.Type != ContentToolResult || c == nil {
		return nil
	}
	out := map[string]any{"execution": "client", "call_id": b.ToolUseID, "output": "Video unavailable or permission denied."}
	if c.item["type"] == "video_metadata_call" {
		out["type"] = "video_metadata_call_output"
	} else {
		out["type"], out["status"] = "video_read_call_output", "completed"
	}
	if len(c.result) != 0 {
		out["output"] = c.result
	}
	return out
}

func (c *videoCall) execute(ctx context.Context, tc ToolContext, call ToolCall, approve PermissionHook) (ToolOutput, error) {
	out := ToolOutput{Title: "OpenAI · video_read"}
	if c.turn == nil || approve == nil {
		return out, errors.New("video read requires approval")
	}
	for _, bin := range []string{"ffmpeg", "ffprobe"} {
		if path, err := exec.LookPath(bin); err != nil || !filepath.IsAbs(path) {
			c.result = json.RawMessage(`"Local FFmpeg or ffprobe missing; ask the user to install both before retrying."`)
			return out, errors.New("local video reads require FFmpeg and ffprobe with fd: support")
		}
	}
	var args map[string]any
	if json.Unmarshal(call.Input, &args) != nil || args == nil {
		return out, errors.New("invalid video read options")
	}
	args["clip"] = c.turn.labels[c.video]
	args["description"] = "Read the requested local video data with FFmpeg and send it to OpenAI. It will be replayed on subsequent requests in this turn."
	localInput, _ := json.Marshal(args)
	if err := approve(ctx, PermissionRequest{SessionID: tc.SessionID, CallID: call.ID, ToolName: call.Name, Input: localInput, IsRead: true, ForceAsk: true}); err != nil {
		return out, errors.New("video read was not approved")
	}
	if ctx.Err() != nil {
		return out, ctx.Err()
	}
	// Decode exactly the parameters shown for approval, not any additional
	// top-level fields (including case variants) in the wire item.
	args["type"] = args["action"]
	result, summary, err := readLocalVideo(ctx, c.turn.clips[c.video], args)
	if ctx.Err() != nil {
		return out, ctx.Err()
	}
	if err != nil {
		// Decoder errors are deliberately sanitized at the source. Never send
		// stderr, filesystem paths, or the approval reply back to the model.
		c.result, _ = json.Marshal(err.Error())
		return out, err
	}
	if len(result) > maxVideoResultBytes-c.turn.used {
		c.result = json.RawMessage(`"Video data budget exhausted. Ask for a narrower interval."`)
		return out, fmt.Errorf("video data exceeds %d MiB per turn", maxVideoResultBytes>>20)
	}
	c.turn.used += len(result)
	c.result = result
	out.Output = summary
	return out, nil
}
