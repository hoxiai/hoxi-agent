package agent

import (
	"fmt"
	"strings"
	"sync"
)

const (
	defaultMaxFreshWriteSubtasks  = 5
	defaultSoftFreshWriteSubtasks = 3
	maxConfigFreshWriteSubtasks   = 50
)

// writeSubtaskRelayGuard bounds how many fresh (non-resumed) write-capable
// subagents a parent turn can chain without user steering. Read-only subagents,
// resumed subagents, and Orchestrator executor runs are exempt.
type writeSubtaskRelayGuard struct {
	mu           sync.Mutex
	maxFresh     int
	softWarn     int
	completed    int
	inFlight     int
	resumableIDs []string
}

func newWriteSubtaskRelayGuard(cfgDoc map[string]any) *writeSubtaskRelayGuard {
	maxFresh := defaultMaxFreshWriteSubtasks
	if cfgDoc != nil {
		for _, k := range []string{"maxFreshWriteSubtasks", "max_fresh_write_subtasks"} {
			if n := configPositiveInt(cfgDoc[k]); n > 0 {
				if n > maxConfigFreshWriteSubtasks {
					n = maxConfigFreshWriteSubtasks
				}
				maxFresh = n
				break
			}
		}
	}
	softWarn := defaultSoftFreshWriteSubtasks
	if maxFresh <= 1 {
		softWarn = 0
	} else if softWarn >= maxFresh {
		softWarn = maxFresh - 1
	}
	return &writeSubtaskRelayGuard{
		maxFresh: maxFresh,
		softWarn: softWarn,
	}
}

// Reset clears the turn's counter after explicit user steering input.
func (g *writeSubtaskRelayGuard) Reset() {
	if g == nil {
		return
	}
	g.mu.Lock()
	g.completed = 0
	g.mu.Unlock()
}

// Reserve attempts to reserve one fresh write-capable subagent slot.
// Callers must pair a nil error with Finish(committed, subtaskID).
func (g *writeSubtaskRelayGuard) Reserve(subType string) error {
	if g == nil || g.maxFresh <= 0 {
		return nil
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.completed+g.inFlight >= g.maxFresh {
		hint := ""
		if len(g.resumableIDs) > 0 {
			hint = fmt.Sprintf(" (available: %s)", strings.Join(g.resumableIDs, ", "))
		}
		return fmt.Errorf(
			"fresh write-capable subagent limit reached (%d/%d in this turn): do not chain another cold-start %q subagent. Either pass resume=\"<subagent_id>\" to continue an existing thread%s, complete remaining edits directly in the main turn, or pause and report the current diff scope to the user",
			g.completed+g.inFlight, g.maxFresh, subType, hint,
		)
	}
	g.inFlight++
	return nil
}

// Finish releases a reserved slot. When committed is true (the subtask completed
// or mutated workspace state), it advances the counter and returns an optional
// convergence notice once the soft threshold is reached.
func (g *writeSubtaskRelayGuard) Finish(committed bool, subtaskID string) string {
	if g == nil {
		return ""
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.inFlight > 0 {
		g.inFlight--
	}
	if !committed {
		return ""
	}
	g.completed++
	if id := strings.TrimSpace(subtaskID); id != "" {
		g.recordResumableLocked(id)
	}
	if g.maxFresh > 0 && g.completed >= g.maxFresh {
		return fmt.Sprintf(
			"[Subtask budget notice: %d/%d fresh write-capable subagents used in this turn (limit reached). For any further edits in this turn, pass resume=\"<subagent_id>\" or finish directly in the main turn.]",
			g.completed, g.maxFresh,
		)
	}
	if g.softWarn > 0 && g.completed >= g.softWarn {
		return fmt.Sprintf(
			"[Subtask budget notice: %d/%d fresh write-capable subagents used in this turn. Prefer resuming an existing subagent_id or finishing directly in the main turn instead of chaining more cold-start write subagents.]",
			g.completed, g.maxFresh,
		)
	}
	return ""
}

// RecordResumable remembers a saved write-capable subagent ID on resumed runs
// so a later limit error can quote the newest reusable threads.
func (g *writeSubtaskRelayGuard) RecordResumable(subtaskID string) {
	if g == nil {
		return
	}
	id := strings.TrimSpace(subtaskID)
	if id == "" {
		return
	}
	g.mu.Lock()
	g.recordResumableLocked(id)
	g.mu.Unlock()
}

func (g *writeSubtaskRelayGuard) recordResumableLocked(id string) {
	for i, existing := range g.resumableIDs {
		if existing == id {
			g.resumableIDs = append(g.resumableIDs[:i], g.resumableIDs[i+1:]...)
			break
		}
	}
	if len(g.resumableIDs) >= 4 {
		g.resumableIDs = append(g.resumableIDs[1:], id)
	} else {
		g.resumableIDs = append(g.resumableIDs, id)
	}
}
