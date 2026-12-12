package agent

import (
	"context"
	"crypto/sha256"
	"errors"
	"strings"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

// These limits apply only to automatic checkpoints, never to a user-requested
// Summarize. Count actual opens (including protocol/model fallbacks), not steps.
// Time spent doing normal agent work does not consume the compaction budget.
const (
	maxAutoSummaryTime   = 90 * time.Second
	maxAutoSummaryCalls  = 10
	maxAutoSummaryOutput = 32768 // includes reasoning, not just visible text
)

var errCompactionBudget = errors.New("automatic compaction budget exhausted")

// A RunTurn owns this state. Proactive and reactive attempts run serially,
// including retries after an overflow detected while parsing a stream.
type turnCompaction struct {
	engine   *Engine
	worktree string
	session  string
	cacheKey string
	steer    SteerSource
	emit     func(EngineEvent)
	step     int
	calls    int
	output   int
	spent    time.Duration
	resume   *summaryResume
}

func (a *turnCompaction) remainingOutput() int {
	return maxAutoSummaryOutput - a.output
}

// An opened stream may end without a usage receipt. Charge the requested
// allowance against the local retry budget in that case, never to user billing.
// Endpoints without an output-cap parameter can only be bounded by time and
// request count while streaming; never assume a missing receipt means zero.
func (a *turnCompaction) reserveOutput(target llm.StreamTarget, limit int) func() {
	if a == nil {
		return func() {}
	}
	if isCodexBackendTarget(target) || limit <= 0 {
		limit = a.remainingOutput()
	}
	before := a.output
	return func() {
		if a.output == before {
			a.output += limit
		}
	}
}

func (a *turnCompaction) exhausted() bool {
	return a.calls >= maxAutoSummaryCalls || a.remainingOutput() <= 0 || a.spent >= maxAutoSummaryTime
}

func (a *turnCompaction) beforeRequest(ctx context.Context) error {
	if err := ctx.Err(); err != nil || a == nil {
		return err
	}
	if a.exhausted() {
		return errCompactionBudget
	}
	if hasPendingSteer(a.steer) {
		return context.Canceled
	}
	a.calls++
	a.progress(a.calls)
	return ctx.Err()
}

func (a *turnCompaction) progress(request int) {
	if a.emit != nil {
		a.emit(EngineEvent{Kind: EngineCompactionProgress, Step: a.step, Metadata: map[string]any{"request": request}})
	}
}

// Only complete, independent summaries and deterministic split decisions are
// reusable after Stop. Never retain the transcript, partial responses or usage.
// One writer owns a slot until release. Deletion/eviction detaches that slot;
// an in-flight completion cannot reinsert it into the engine.
const (
	maxResumeSessions = 8
	maxResumeBytes    = 256 << 10
	maxResumeSegments = 256
	resumeTTL         = 10 * time.Minute
)

type summarySegmentKey struct {
	provider, model string
	protocol        llm.StreamProtocol
	endpoint, chunk [32]byte
	pass, offset    int
}

type summaryResume struct {
	session, worktree, cacheKey string
	active                      bool
	updated                     time.Time
	bytes                       int
	segments                    map[summarySegmentKey]string // empty value = bisect on replay
}

func (a *turnCompaction) acquireResume() {
	if a.session == "" {
		return
	}
	e := a.engine
	now := e.now()
	e.turnContextMu.Lock()
	defer e.turnContextMu.Unlock()
	slot := -1
	for i, r := range e.summaryResumes {
		if r != nil && !r.active && now.Sub(r.updated) >= resumeTTL {
			e.summaryResumes[i] = nil
			r = nil
		}
		if r == nil {
			slot = i
		} else if r.session == a.session {
			if r.active {
				return // concurrent runs may not share a mutable segment map
			}
			if r.worktree == a.worktree && r.cacheKey == a.cacheKey {
				a.resume, r.active = r, true
				return
			}
			slot = i
			break
		} else if !r.active && (slot < 0 || (e.summaryResumes[slot] != nil && r.updated.Before(e.summaryResumes[slot].updated))) {
			slot = i
		}
	}
	if slot < 0 {
		return
	}
	a.resume = &summaryResume{session: a.session, worktree: a.worktree, cacheKey: a.cacheKey, active: true, updated: now, segments: make(map[summarySegmentKey]string)}
	e.summaryResumes[slot] = a.resume
}

func (a *turnCompaction) releaseResume(success bool) {
	if a.resume == nil {
		return
	}
	e := a.engine
	now := e.now()
	e.turnContextMu.Lock()
	defer e.turnContextMu.Unlock()
	for i, r := range e.summaryResumes {
		if r == a.resume {
			if success || len(r.segments) == 0 {
				e.summaryResumes[i] = nil
			} else {
				r.updated, r.active = now, false
			}
			break
		}
	}
	a.resume = nil
}

func (a *turnCompaction) lookup(t llm.StreamTarget, pass, offset int, chunk string) (summarySegmentKey, string, bool) {
	if a == nil || a.resume == nil {
		return summarySegmentKey{}, "", false
	}
	k := summarySegmentKey{
		provider: t.ProviderID, model: t.ModelID, protocol: t.Protocol,
		endpoint: sha256.Sum256([]byte(t.BaseURL)), chunk: sha256.Sum256([]byte(chunk)), pass: pass, offset: offset,
	}
	s, ok := a.resume.segments[k]
	return k, s, ok && s == ""
}

func (a *turnCompaction) remember(key summarySegmentKey, summary string) {
	if a == nil || a.resume == nil {
		return
	}
	r := a.resume
	if len(r.segments) < maxResumeSegments && r.bytes+len(summary) <= maxResumeBytes {
		r.segments[key] = strings.Clone(summary)
		r.bytes += len(summary)
	}
}
