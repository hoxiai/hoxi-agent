package agent

import (
	"strings"
	"testing"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

func TestCacheDropSectionAttributionAcrossTurns(t *testing.T) {
	const prefix = "base\n\n"
	const rule = "<project_instructions file=\"private-path\" scope=\"project\">\nprivate-rule\n</project_instructions>"
	const ancestor = "<project_instructions file=\"private-path\" scope=\"ancestor\">\nprivate-rule\n</project_instructions>"
	const memory = "<project_memory>\nprivate-memory\n</project_memory>"
	const skills = "<available_skills>\nprivate-skills\n</available_skills>"
	const names = nativeOnDemandSkillsCue + " private-ondemand"
	const environment = "<environment>\nprivate-dir\n</environment>"
	now := time.Now()
	for _, tc := range []struct{ name, before, after, want string }{
		{"generic", "one", "two", "system_changed"},
		{"ancestor", ancestor, strings.Replace(ancestor, "private-rule", "new", 1), "system_changed+system_ancestor_rules"},
		{"first of multiple", rule + "\n\n" + rule, rule, "system_changed+system_rules"},
		{"nested example", rule, strings.Replace(rule, "private-rule", memory, 1), "system_changed+system_rules"},
		{"environment", environment, "", "system_changed+system_environment"},
		{"plan", "", planModeConsentGuidance, "system_changed+system_plan"},
		{"catalog", skills + "\n" + names, skills, "system_changed+system_skills"},
		{"multiple", memory + "\n\n" + skills, "", "system_changed+system_memory+system_skills"},
		{"missing close", "", "<project_memory>\nprivate-incomplete", "system_changed"},
		{"unchanged", rule + "\n" + memory, rule + "\n" + memory, "local_prefix_unchanged"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			target := llm.StreamTarget{Protocol: llm.ProtocolOpenAIResponses, ModelID: "gpt-5.4"}
			warm := TokenUsage{Input: 500, CacheRead: 9000, ReportedCacheInput: 9500}
			prev := newContextTokenTracker()
			prev.nowFn = func() time.Time { return now }
			for range 2 {
				if drop := prev.ObservePrefixCacheStability("s", target, "key", prefix+tc.before, nil, nil, warm); drop != nil {
					t.Fatal("stable cache unexpectedly reported a drop")
				}
				prev.ObserveStep(nil, prefix+tc.before, nil, warm)
			}
			snap, ok := prev.Snapshot()
			if !ok {
				t.Fatal("missing snapshot")
			}
			next := newContextTokenTracker()
			next.SeedFromPriorTurn(snap, now, "key", prefix+tc.after, nil, nil)
			var diagnostic string
			next.onDiagnostic = func(entry DiagnosticEntry) { diagnostic = entry.Message }
			drop := next.ObservePrefixCacheStability("s", target, "key", prefix+tc.after, nil, nil, TokenUsage{Input: 9500, ReportedCacheInput: 9500})
			if drop == nil || drop.Cause != tc.want || !strings.Contains(diagnostic, tc.want) || strings.Contains(diagnostic, "private-") {
				t.Fatalf("unexpected cache diagnostic: %+v %q", drop, diagnostic)
			}
		})
	}
}
