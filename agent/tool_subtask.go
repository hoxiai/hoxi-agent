package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
)

type subtaskTool struct{}

// Approve the resolved destination once, before the first child request. The
// model and even the role in the original arguments can be wrong on resume.
func approveSubtask(ctx context.Context, parent TurnRequest, req SubtaskRequest, res SubtaskResult, ask bool) error {
	args := map[string]any{
		"subagent_type": res.SubagentType,
		"description":   req.Description,
		"prompt":        req.Prompt,
		"model":         res.ProviderID + "/" + res.ModelID,
	}
	if req.ResumeID != "" {
		args["resume"] = req.ResumeID
	}
	if req.Fresh {
		args["fresh"] = true
	}
	raw, err := json.Marshal(args)
	if err != nil {
		return err
	}
	return parent.PermissionHook(ctx, PermissionRequest{
		SessionID: parent.SessionID, CallID: req.ParentCallID, ToolName: "task",
		Input: raw, IsRead: !ask, ForceAsk: ask,
	})
}

func (t *subtaskTool) Name() string     { return "task" }
func (t *subtaskTool) IsReadOnly() bool { return true }
func (t *subtaskTool) Description() string {
	return "Delegate broad read-only research ('explore'/'scout'), cold-eyed diff review ('review'), or a self-contained subtask ('executor'/'general'/custom) to an isolated in-process subagent. Prefer direct edits in the main turn for sequential or shared-context work; do NOT chain many fresh write subagents—pass resume='<subagent_id>' to continue a prior thread. Read-only subagents run concurrently; write-capable ones run serially and return a factual <subtask_receipt>."
}
func (t *subtaskTool) Parameters() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"subagent_type": map[string]any{
				"type":        "string",
				"description": "Profile: 'executor', 'explore' (default), 'scout', 'review', 'general', or custom subagent ID",
			},
			"description": map[string]any{
				"type":        "string",
				"description": "Short 3-6 word label",
			},
			"prompt": map[string]any{
				"type":        "string",
				"description": "Self-contained instructions and target paths/symbols",
			},
			"model": map[string]any{
				"type":        "string",
				"description": "Omit by default. Optional model hint for unbound roles only ('providerID/modelID', 'modelID', or 'economy'/'fast'); cannot override a configured role or executor model.",
			},
			"resume": map[string]any{
				"type":        "string",
				"description": "Optional subagent_id from an earlier task result to resume",
			},
			"fresh": map[string]any{
				"type":        "boolean",
				"description": "Set true to start a fresh executor thread",
			},
		},
		"required": []string{"description", "prompt"},
	}
}

func (t *subtaskTool) Execute(ctx context.Context, tc ToolContext, input json.RawMessage) (ToolOutput, error) {
	var args struct {
		SubagentType string `json:"subagent_type"`
		Agent        string `json:"agent"`
		Description  string `json:"description"`
		Prompt       string `json:"prompt"`
		Model        string `json:"model"`
		Resume       string `json:"resume"`
		Fresh        bool   `json:"fresh"`
	}
	if err := json.Unmarshal(input, &args); err != nil {
		return ToolOutput{Title: "task", IsError: true}, err
	}
	subType := strings.TrimSpace(args.SubagentType)
	if subType == "" {
		subType = strings.TrimSpace(args.Agent)
	}
	if subType == "" && !tc.OrchestratorOnly {
		subType = "explore"
	}
	desc := strings.TrimSpace(args.Description)
	prompt := strings.TrimSpace(args.Prompt)
	if prompt == "" {
		return ToolOutput{Title: "task", IsError: true}, fmt.Errorf("prompt is required")
	}
	if desc == "" {
		label := subType
		if label == "" {
			label = "executor"
		}
		desc = label + " subtask"
	}
	if tc.SubtaskDepth > 0 || tc.RunSubtask == nil {
		return ToolOutput{Title: desc, IsError: true}, fmt.Errorf("nested subagent tasks are disabled")
	}
	res, err := tc.RunSubtask(ctx, SubtaskRequest{
		ParentCallID: tc.CallID,
		SubagentType: subType,
		Description:  desc,
		Prompt:       prompt,
		Model:        strings.TrimSpace(args.Model),
		ResumeID:     strings.TrimSpace(args.Resume),
		Fresh:        args.Fresh,
	})
	resolvedType := strings.TrimSpace(res.SubagentType)
	if resolvedType == "" {
		resolvedType = subType
	}
	meta := map[string]any{
		"subagent":          true,
		"subagent_type":     resolvedType,
		"description":       desc,
		"readOnly":          res.ReadOnly,
		"mutated":           res.Mutated,
		"completedMutation": res.CompletedMutation,
	}
	if res.SubtaskID != "" {
		meta["subtaskID"] = res.SubtaskID
	}
	if res.ProviderID != "" {
		meta["providerID"] = res.ProviderID
	}
	if res.ModelID != "" {
		meta["modelID"] = res.ModelID
	}
	if res.ProviderID != "" && res.ModelID != "" {
		meta["model"] = res.ProviderID + "/" + res.ModelID
	}
	if res.Routing != "" {
		meta["routing"] = res.Routing
	}
	if err != nil {
		return ToolOutput{Title: desc, Output: res.Summary, Metadata: meta, IsError: true}, err
	}
	outText := res.Summary
	if res.SubtaskID != "" {
		outText = strings.TrimRight(outText, "\n") + "\n\n[subagent_id: " + res.SubtaskID + "]"
	}
	return ToolOutput{
		Title:    desc,
		Output:   outText,
		Metadata: meta,
	}, nil
}
