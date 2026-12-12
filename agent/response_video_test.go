package agent

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"image/jpeg"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
	"github.com/hoxiai/hoxi-agent/subproc"
)

func localClip(t *testing.T) string {
	t.Helper()
	for _, name := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(name); err != nil {
			t.Skip("local FFmpeg integration requires " + name)
		}
	}
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	path := filepath.Join(t.TempDir(), "private-test.mp4")
	cmd := subproc.CommandContext(ctx, "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x120:duration=3:rate=10", "-f", "lavfi", "-i", "sine=duration=3:frequency=500", "-c:v", "mpeg4", "-c:a", "aac", path)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("test clip: %s %v", out, err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return base64.StdEncoding.EncodeToString(data)
}

func TestLocalVideoDecode(t *testing.T) {
	data := localClip(t)
	item := map[string]any{"type": "video_metadata_call"}
	meta, _, err := readLocalVideo(t.Context(), data, item)
	if err != nil || !strings.Contains(string(meta), `"source_fps":10,"has_audio":true`) {
		t.Fatalf("metadata: %s %v", meta, err)
	}
	item = map[string]any{"type": "video_read_call", "start_seconds": 0.5, "end_seconds": 2.5, "modalities": []string{"frames", "audio"},
		"frames": map[string]any{"fps": 2, "crop": map[string]int{"x": 10, "y": 10, "width": 120, "height": 100}, "size": map[string]int{"width": 60, "height": 50}}}
	result, _, err := readLocalVideo(t.Context(), data, item)
	if err != nil {
		t.Fatal(err)
	}
	var decoded struct {
		Frames []struct {
			Seconds float64 `json:"timestamp_seconds"`
			URL     string  `json:"image_url"`
		} `json:"frames"`
		Audio struct {
			Start float64 `json:"start_seconds"`
			URL   string  `json:"audio_url"`
		} `json:"audio"`
	}
	if json.Unmarshal(result, &decoded) != nil || len(decoded.Frames) != 4 {
		t.Fatal("bad frame count")
	}
	for i, frame := range decoded.Frames {
		b, err := base64.StdEncoding.DecodeString(strings.TrimPrefix(frame.URL, "data:image/jpeg;base64,"))
		img, imgErr := jpeg.Decode(bytes.NewReader(b))
		if err != nil || imgErr != nil || img.Bounds().Dx() != 60 || img.Bounds().Dy() != 50 || frame.Seconds != 0.5+float64(i)/2 {
			t.Fatalf("frame %d: %v %v", i, err, imgErr)
		}
	}
	wav, err := base64.StdEncoding.DecodeString(strings.TrimPrefix(decoded.Audio.URL, "data:audio/wav;base64,"))
	if err != nil || decoded.Audio.Start != 0.5 || len(wav) != 64044 || string(wav[:4]) != "RIFF" || binary.LittleEndian.Uint32(wav[40:]) != 64000 {
		t.Fatalf("WAV bytes=%d, err=%v", len(wav), err)
	}
	for _, f := range []map[string]any{{"fps": 25}, {"fps": 2, "crop": map[string]int{"x": 160, "y": 10, "width": 1, "height": 2}}, {"fps": 1, "size": map[string]int{"width": 90000, "height": 5}}} {
		item["frames"] = f
		if _, _, err := readLocalVideo(t.Context(), data, item); err == nil {
			t.Fatalf("accepted unsafe frame options: %v", f)
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, _, err := readLocalVideo(ctx, data, item); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

type clipStream struct {
	t          *testing.T
	step       int
	deny       bool
	finalize   bool
	compact    bool
	summarized bool
	ref        string
}

func (s *clipStream) ConfiguredCompactionModel() string { return "other/summary" }

func (s *clipStream) ResolveStreamTarget(pid, mid string) llm.StreamTarget {
	if pid == "other" {
		return llm.StreamTarget{ProviderID: pid, ModelID: mid, BaseURL: "https://summary.example.com/v1", Protocol: llm.ProtocolOpenAI, HasEndpoint: true}
	}
	return llm.StreamTarget{ProviderID: pid, ModelID: mid, BaseURL: "https://api.openai.com/v1", Protocol: llm.ProtocolOpenAIResponses, HasEndpoint: true, ContextLimit: 1050000, OutputLimit: 128000}
}

func (s *clipStream) OpenStream(_ context.Context, r llm.StreamHTTPRequest) (*http.Response, error) {
	if r.Target.ProviderID == "other" {
		if !s.compact || s.summarized || !bytes.Contains(r.Body, []byte("Video metadata read.")) {
			s.t.Fatal("unexpected compaction request")
		}
		for _, secret := range []string{"source_fps", "duration_seconds", "has_audio", "private-test", "data:image/", "data:audio/", "data:video/"} {
			if bytes.Contains(r.Body, []byte(secret)) {
				s.t.Fatal("video payload reached summary provider: " + secret)
			}
		}
		s.summarized = true
		return summaryLimitResponse("Continue the analysis", "stop", 5)
	}
	if s.compact && s.step == 2 && !s.summarized {
		return nil, &llm.StreamHTTPError{StatusCode: 400, Message: "context_length_exceeded"}
	}
	s.step++
	var req struct {
		Input    []map[string]any `json:"input"`
		Tools    []map[string]any `json:"tools"`
		Store    bool
		Parallel bool `json:"parallel_tool_calls"`
	}
	if err := json.Unmarshal(r.Body, &req); err != nil {
		s.t.Fatal(err)
	}
	if !bytes.Contains(r.Body, []byte(`"type":"video_read"`)) || req.Store || req.Parallel || bytes.Contains(r.Body, []byte("private-test")) || bytes.Contains(r.Body, []byte("data:video/")) {
		s.t.Fatal("wrong tool or video leaked")
	}
	if s.finalize && s.step == 3 && !bytes.Contains(r.Body, []byte(`"tool_choice":"none"`)) {
		s.t.Fatal("finalizer must not solicit new reads")
	}
	var id string
	for _, m := range req.Input {
		blocks, _ := m["content"].([]any)
		for _, b := range blocks {
			p, _ := b.(map[string]any)
			if p["type"] == "input_video_reference" && p["execution"] == "client" {
				id, _ = p["video_id"].(string)
			}
		}
	}
	if !strings.HasPrefix(id, "clip_") || (s.ref != "" && id != s.ref) || bytes.Count(r.Body, []byte(`"type":"input_video_reference"`)) != 1 {
		s.t.Fatal("missing, duplicate or replaced video reference")
	}
	s.ref = id
	var sse string
	switch s.step {
	case 1:
		call := fmt.Sprintf(`{"type":"video_metadata_call","execution":"client","id":"m1","call_id":"meta","video_id":%q}`, id)
		sse = `data: {"type":"response.output_item.done","item":` + call + "}\n\n" + `data: {"type":"response.completed","response":{"output":[` + call + `]}}`
	case 2:
		last := req.Input[len(req.Input)-1]
		if last["type"] != "video_metadata_call_output" || last["call_id"] != "meta" || last["status"] != nil {
			s.t.Fatal(last["type"])
		}
		if s.deny {
			if _, ok := last["output"].(string); !ok || bytes.Contains(r.Body, []byte("secret denial")) {
				s.t.Fatal("denial not sanitized")
			}
			break
		}
		if !bytes.Contains(r.Body, []byte(`"width":160`)) {
			s.t.Fatalf("expected metadata, got %v", last["output"])
		}
		call := fmt.Sprintf(`{"type":"video_read_call","status":"completed","id":"r2","call_id":"read","video_id":%q,"start_seconds":0,"end_seconds":1,"modalities":["frames"],"frames":{"fps":2},"compression":0.05}`, id)
		sse = `data: {"type":"response.output_item.done","item":` + call + "}\n\n" + `data: {"type":"response.completed","response":{"output":[{"type":"reasoning","id":"r1","summary":[],"encrypted_content":"enc1"},` + call + `]}}`
	case 3:
		n := len(req.Input)
		if s.finalize && n > 0 && req.Input[n-1]["role"] == "user" {
			n-- // final step appends a no-tools instruction after the results
		}
		if n < 4 || req.Input[n-3]["id"] != "r1" || req.Input[n-3]["summary"] == nil || req.Input[n-2]["id"] != "r2" || req.Input[n-1]["call_id"] != "read" {
			s.t.Fatalf("lost original Responses items or replay order (compacted=%t, finalizer=%t, items=%d)", s.summarized, s.finalize, n)
		}
		if s.summarized == bytes.Contains(r.Body, []byte(`"type":"video_metadata_call_output"`)) {
			s.t.Fatal("incorrect replay of compacted metadata")
		}
		for _, want := range []string{`"type":"video_read_call_output"`, `"compression":0.05`, `"encrypted_content":"enc1"`, "data:image/jpeg;base64,"} {
			if !bytes.Contains(r.Body, []byte(want)) {
				s.t.Fatal("missing replay: " + want)
			}
		}
	default:
		s.t.Fatal("unexpected additional request")
	}
	if sse == "" {
		sse = `data: {"type":"response.completed","response":{"output":[{"type":"message","id":"end","content":[{"type":"output_text","text":"finished"}]}]}}`
	}
	return &http.Response{StatusCode: 200, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(sse + "\n\n"))}, nil
}

func TestClientVideoTurn(t *testing.T) {
	data := localClip(t)
	for _, steps := range []int{5, 4, 3, 2} {
		deny := steps == 4
		s := &clipStream{t: t, deny: deny, finalize: steps == 2, compact: steps == 3}
		e := NewDefaultEngine(s)
		asks := 0
		inspect := func(obj any) {
			wire, err := json.Marshal(obj)
			if err != nil || bytes.Contains(wire, []byte(data)) || bytes.Contains(wire, []byte("data:image/")) || bytes.Contains(wire, []byte("source_fps")) {
				t.Error("media leaked to history or tool event")
			}
		}
		err := e.RunTurn(t.Context(), TurnRequest{Mode: "build", ProviderID: "official", ModelID: "gpt-6.3-astra", WorktreeDir: t.TempDir(), DisableProjectConfig: true, RawSystemPrompt: true, MaxSteps: steps,
			UserBlocks: []ContentBlock{{Type: ContentText, Text: "describe"}, {Type: ContentClientVideo, Filename: "private-test.mp4", MimeType: "video/mp4", Data: data}},
			Sink:       EventSinkFunc(func(evt EngineEvent) { inspect(evt) }), OnFinalMessages: func(msgs []Message) { inspect(msgs) },
			PermissionHook: func(_ context.Context, p PermissionRequest) error {
				asks++
				if !p.ForceAsk || !p.IsRead || p.ToolName != "video_read" || !bytes.Contains(p.Input, []byte("api.openai.com")) || !bytes.Contains(p.Input, []byte("private-test.mp4")) {
					t.Fatal("missing approval details")
				}
				if deny {
					return errors.New("secret denial")
				}
				return nil
			},
		})
		if err != nil || s.compact != s.summarized || asks != s.step-1 || (deny && asks != 1) || (!deny && asks != 2) {
			t.Fatalf("steps=%d approvals=%d err=%v", s.step, asks, err)
		}
	}
}

func TestVideoReadGate(t *testing.T) {
	target := (&clipStream{}).ResolveStreamTarget("openai", "gpt-6.3-astra")
	for _, base := range []string{"https://api.openai.com.example/v1", "https://chatgpt.com/backend-api/codex", "http://api.openai.com/v1", "https://api.openai.com/proxy/v1"} {
		bad := target
		bad.BaseURL = base
		if bad.SupportsClientVideoRead() {
			t.Fatal(base)
		}
	}
	for _, change := range []map[string]any{{"execution": "server"}, {"status": "incomplete"}, {"file_id": "file"}, {"call_id": ""}} {
		item := map[string]any{"type": "video_read_call", "video_id": "v", "call_id": "c", "status": "completed"}
		for k, v := range change {
			item[k] = v
		}
		var reply videoResponse
		if err := reply.emitCall(item, map[string]bool{}, func(StreamEvent) { t.Fatal("unexpected video call") }); err == nil {
			t.Fatal(change)
		}
	}
	var videos videoTurn
	if err := videos.bind([]ToolCall{{ID: "c", video: &videoCall{video: "/private/clip.mp4"}}}, target, "stop"); err == nil {
		t.Fatal("accepted unknown video id")
	}
}

func TestClientVideoReplayScope(t *testing.T) {
	target := (&clipStream{}).ResolveStreamTarget("openai", "gpt-6.3-astra")
	var videos videoTurn
	msgs := []Message{{Role: RoleUser, Content: []ContentBlock{{Type: ContentClientVideo, MimeType: "video/mp4", Data: "Y2xpcA=="}}}}
	videos.prepare(msgs, target, 0)
	if len(videos.refs) != 1 {
		t.Fatal("missing scoped reference")
	}
	id := videos.refs[0]
	item := map[string]any{"type": "video_metadata_call", "call_id": "c", "execution": "client", "video_id": id}
	call := ToolCall{ID: "c", Name: "video_read", video: &videoCall{video: id, item: item, result: json.RawMessage(`{"source_fps":25}`)}}
	if err := videos.bind([]ToolCall{call}, target, "stop"); err != nil {
		t.Fatal(err)
	}
	// Simulate a checkpoint that retained the tool exchange but not the user clip.
	tail := []Message{
		{Role: RoleAssistant, Content: []ContentBlock{{Type: ContentToolUse, Name: "video_read", ID: "c"}}},
		{Role: RoleUser, Content: []ContentBlock{{Type: ContentToolResult, ToolUseID: "c", Text: "Video metadata read."}}},
	}
	other := target
	other.ProviderID = "other"
	for _, dst := range []llm.StreamTarget{target, other} {
		req, err := (&openaiDriver{responsesAPI: true}).BuildRequest(ModelRequest{Target: dst, Messages: tail, videos: &videos})
		if err != nil {
			t.Fatal(err)
		}
		for _, fragment := range []string{id, "input_video_reference", "video_metadata_call_output", "source_fps"} {
			if bytes.Contains(req.Body, []byte(fragment)) != (dst.ProviderID == target.ProviderID) {
				t.Fatalf("wrong replay scope for %s: %s", dst.ProviderID, fragment)
			}
		}
	}
}

func TestClientVideoEarlyCancel(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	const data = "Y2xpcA=="
	e := NewDefaultEngine(&clipStream{t: t})
	err := e.RunTurn(ctx, TurnRequest{ProviderID: "openai", ModelID: "gpt-6.3-astra", WorktreeDir: t.TempDir(), DisableProjectConfig: true,
		UserBlocks: []ContentBlock{{Type: ContentClientVideo, Data: data, MimeType: "video/mp4"}},
		OnFinalMessages: func(msgs []Message) {
			if raw, _ := json.Marshal(msgs); bytes.Contains(raw, []byte(data)) {
				t.Fatal("raw video in canceled history")
			}
		},
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
