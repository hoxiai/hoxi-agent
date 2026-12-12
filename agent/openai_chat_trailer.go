package agent

import (
	"context"
	"errors"
	"io"
	"net/http"
	"time"

	"github.com/hoxiai/hoxi-agent/llm"
)

// Chat can send usage separately after finish_reason. Give that trailer a
// short grace period, independent of keepalives. Cancel only the HTTP attempt,
// never the step (a user Stop must still win over a completed model choice).
const chatTrailerGrace = 3 * time.Second

var errChatTrailerExpired = errors.New("optional chat usage trailer expired")

type chatTrailerBody struct {
	io.ReadCloser
	ctx    context.Context
	cancel context.CancelCauseFunc
}

func (b *chatTrailerBody) endChatTrailerWait() { b.cancel(errChatTrailerExpired) }

func (b *chatTrailerBody) Read(p []byte) (int, error) {
	if context.Cause(b.ctx) == errChatTrailerExpired {
		return 0, io.EOF
	}
	n, err := b.ReadCloser.Read(p)
	if err != nil && context.Cause(b.ctx) == errChatTrailerExpired {
		return n, io.EOF
	}
	return n, err
}

func (b *chatTrailerBody) Close() error {
	b.cancel(nil)
	return b.ReadCloser.Close()
}

func (e *Engine) openChatStream(ctx context.Context, req llm.StreamHTTPRequest) (*http.Response, error) {
	attempt, cancel := context.WithCancelCause(ctx)
	resp, err := e.stream.OpenStream(attempt, req)
	if err != nil || resp == nil || resp.Body == nil {
		cancel(nil)
		return resp, err
	}
	resp.Body = &chatTrailerBody{resp.Body, attempt, cancel}
	return resp, nil
}
