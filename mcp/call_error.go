// Copyright 2025 The Go MCP SDK Authors. All rights reserved.
// Use of this source code is governed by an MIT-style
// license that can be found in the LICENSE file.

package mcp

import (
	"errors"

	"github.com/modelcontextprotocol/go-sdk/internal/jsonrpc2"
	"github.com/modelcontextprotocol/go-sdk/jsonrpc"
)

// ErrRequestNotDelivered marks a call failure for which the SDK has positive
// proof that the request was not delivered to a session and therefore was not
// processed. A call carrying this marker is safe to resend (against the same
// session only if it is still open; session-level rejections usually require a
// new session).
var ErrRequestNotDelivered = errors.New("request was not delivered")

// ErrSessionClosing is returned when a session has entered its closing state
// and rejects a new request before dispatching it. The rejected request was not
// processed.
var ErrSessionClosing = errors.New("session is closing")

// CallError is returned by a session call (for example
// [ClientSession.CallTool]) when the request does not complete with a result.
//
// It correlates the failure with the JSON-RPC request ID and reports what the
// SDK knows about delivery. A caller implementing retries must only resend a
// request when [CallError.Delivered] is false: a true value means the request
// was sent and may have been processed even though no result was observed, so
// retrying can duplicate side effects such as a non-idempotent write.
type CallError struct {
	// RequestID is the JSON-RPC identifier of the failed call.
	RequestID jsonrpc.ID

	// Method is the MCP method of the failed call, for example "tools/call".
	Method string

	// Delivered is false only when the SDK can prove the request was not
	// delivered to or processed by the peer (a local rejection before the
	// request was written, or an explicit pre-dispatch rejection by a
	// closing/missing session). When true, the request was sent and its outcome
	// is either known (an error response arrived) or unknown (the stream or
	// connection was lost before the result); in both cases a retry may repeat
	// side effects.
	Delivered bool

	// Err is the underlying failure. It is returned by [CallError.Unwrap].
	Err error
}

// Error returns the underlying error's message, so existing error string
// handling is unchanged.
func (e *CallError) Error() string {
	if e.Err == nil {
		return "mcp call failed"
	}
	return e.Err.Error()
}

// Unwrap returns the underlying failure.
func (e *CallError) Unwrap() error { return e.Err }

// AsCallError returns the [CallError] wrapped by err, if any.
func AsCallError(err error) (*CallError, bool) {
	var callErr *CallError
	if errors.As(err, &callErr) {
		return callErr, true
	}
	return nil, false
}

// RetryableCall reports whether the failed call is safe to resend: err is or
// wraps a [CallError] classified as not delivered. Errors that do not carry a
// delivery classification are treated as not retryable, because their
// delivery outcome is unknown.
func RetryableCall(err error) bool {
	callErr, ok := AsCallError(err)
	return ok && !callErr.Delivered
}

// classifyCallDelivery computes the [CallError.Delivered] flag for a call
// outcome.
//
// It returns false only for cases with positive proof of non-delivery:
//   - an error chain wrapping [ErrRequestNotDelivered], which covers local
//     pre-send failures and explicit pre-dispatch rejections;
//   - a jsonrpc2 call that was refused while the connection was closing and
//     was never written to the transport ([jsonrpc2.AsyncCall.Delivered] is
//     false and the failure is [jsonrpc2.ErrConnClosing]).
//
// Every other outcome is conservatively classified as delivered, including
// transport failures after the request may have been written and streams that
// ended without a response.
func classifyCallDelivery(call *jsonrpc2.AsyncCall, err error) bool {
	if errors.Is(err, ErrRequestNotDelivered) {
		return false
	}
	if !call.Delivered() && errors.Is(err, jsonrpc2.ErrConnClosing) {
		return false
	}
	return true
}
