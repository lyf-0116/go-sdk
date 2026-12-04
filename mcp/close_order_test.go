// Copyright 2025 The Go MCP SDK Authors. All rights reserved.
// Use of this source code is governed by an MIT-style
// license that can be found in the LICENSE file.

package mcp

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// closeOrderGateTool is a tool whose handlers block on release until the test
// settles them. executions counts how many times the (non-idempotent) write
// side effect ran; started/returned synchronize the test with handler
// lifecycle.
type closeOrderGateTool struct {
	executions atomic.Int32
	started    chan struct{}
	release    chan struct{}
	returned   chan int
}

func newCloseOrderGateTool(n int) *closeOrderGateTool {
	return &closeOrderGateTool{
		started:  make(chan struct{}, n),
		release:  make(chan struct{}),
		returned: make(chan int, n),
	}
}

func (g *closeOrderGateTool) handle(ctx context.Context, _ *CallToolRequest, _ map[string]any) (*CallToolResult, map[string]int, error) {
	id := int(g.executions.Add(1))
	g.started <- struct{}{}
	select {
	case <-g.release:
	case <-ctx.Done():
		g.returned <- id
		return nil, nil, ctx.Err()
	}
	g.returned <- id
	return &CallToolResult{
		Content: []Content{&TextContent{Text: fmt.Sprintf("write-%d-done", id)}},
	}, map[string]int{"id": id}, nil
}

func connectCloseOrderClient(t *testing.T, endpoint string) *ClientSession {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	t.Cleanup(cancel)
	client := NewClient(testImpl, nil)
	cs, err := client.Connect(ctx, &StreamableClientTransport{
		Endpoint:             endpoint,
		DisableStandaloneSSE: true,
	}, &ClientSessionOptions{ProtocolVersion: protocolVersion20251125})
	if err != nil {
		t.Fatalf("connect: %v", err)
	}
	t.Cleanup(func() { _ = cs.Close() })
	return cs
}

type closeOrderDeleteResult struct {
	status int
	err    error
}

func sendCloseOrderDELETE(url, sessionID string) <-chan closeOrderDeleteResult {
	ch := make(chan closeOrderDeleteResult, 1)
	go func() {
		req, err := http.NewRequestWithContext(context.Background(), http.MethodDelete, url, nil)
		if err != nil {
			ch <- closeOrderDeleteResult{err: err}
			return
		}
		req.Header.Set(sessionIDHeader, sessionID)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			ch <- closeOrderDeleteResult{err: err}
			return
		}
		defer resp.Body.Close()
		_, _ = io.Copy(io.Discard, resp.Body)
		ch <- closeOrderDeleteResult{status: resp.StatusCode}
	}()
	return ch
}

func closeOrderSessionInfo(t *testing.T, h *StreamableHTTPHandler, sessionID string) *sessionInfo {
	t.Helper()
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.sessions[sessionID]
}

func waitCloseOrderStarted(t *testing.T, started <-chan struct{}, n int) {
	t.Helper()
	for range n {
		select {
		case <-started:
		case <-time.After(5 * time.Second):
			t.Fatal("timed out waiting for in-flight tool to start")
		}
	}
}

// TestStreamableDELETEOrdersAfterInFlightCalls verifies the server-side
// ordering fix: the DELETE handler enters the closing state, drains the
// already-dispatched calls to completion, and only then answers 204. While
// the calls are blocked the DELETE must remain pending.
func TestStreamableDELETEOrdersAfterInFlightCalls(t *testing.T) {
	const n = 3
	gate := newCloseOrderGateTool(n)
	server := NewServer(testImpl, nil)
	AddTool(server, &Tool{Name: "write", Description: "gated non-idempotent write"}, gate.handle)
	handler := NewStreamableHTTPHandler(func(*http.Request) *Server { return server }, nil)
	httpServer := httptest.NewServer(mustNotPanic(t, handler))
	defer httpServer.Close()

	cs := connectCloseOrderClient(t, httpServer.URL)
	sessionID := cs.ID()
	if sessionID == "" {
		t.Fatal("client session has no ID")
	}

	type outcome struct {
		id  int
		err error
	}
	outcomes := make(chan outcome, n)
	var wg sync.WaitGroup
	for i := range n {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			_, err := cs.CallTool(context.Background(), &CallToolParams{
				Name:      "write",
				Arguments: map[string]any{"i": i},
			})
			outcomes <- outcome{id: i + 1, err: err}
		}(i)
	}
	waitCloseOrderStarted(t, gate.started, n)

	deleteCh := sendCloseOrderDELETE(httpServer.URL, sessionID)
	info := closeOrderSessionInfo(t, handler, sessionID)
	waitUntil(t, 2*time.Second, "DELETE to mark the session closing", info.isClosing)

	select {
	case res := <-deleteCh:
		t.Fatalf("DELETE answered before in-flight calls settled: %+v", res)
	case <-time.After(250 * time.Millisecond):
	}

	close(gate.release)

	select {
	case res := <-deleteCh:
		if res.err != nil || res.status != http.StatusNoContent {
			t.Fatalf("DELETE result = %+v, want HTTP 204", res)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("DELETE did not return after in-flight calls settled")
	}

	wg.Wait()
	close(outcomes)
	for out := range outcomes {
		if out.err != nil {
			t.Errorf("call %d failed after DELETE drain: %v", out.id, out.err)
		}
	}
	if got := gate.executions.Load(); got != n {
		t.Errorf("tool executions = %d, want %d (each delivered call runs once)", got, n)
	}
}

// TestStreamableClosingRejectsNewCallAsNotDelivered verifies that a POST
// arriving after DELETE has entered the closing state gets a distinguishable
// rejection carrying the not-delivered classification, and that the rejected
// tool never runs.
func TestStreamableClosingRejectsNewCallAsNotDelivered(t *testing.T) {
	gate := newCloseOrderGateTool(1)
	server := NewServer(testImpl, nil)
	AddTool(server, &Tool{Name: "write", Description: "gated write"}, gate.handle)
	mustNotRun := make(chan struct{}, 1)
	AddTool(server, &Tool{Name: "never", Description: "must never be invoked while closing"},
		func(context.Context, *CallToolRequest, map[string]any) (*CallToolResult, map[string]any, error) {
			select {
			case mustNotRun <- struct{}{}:
			default:
			}
			return &CallToolResult{Content: []Content{&TextContent{Text: "ran"}}}, map[string]any{}, nil
		})
	handler := NewStreamableHTTPHandler(func(*http.Request) *Server { return server }, nil)
	httpServer := httptest.NewServer(mustNotPanic(t, handler))
	defer httpServer.Close()

	cs := connectCloseOrderClient(t, httpServer.URL)
	sessionID := cs.ID()

	originalErr := make(chan error, 1)
	go func() {
		_, err := cs.CallTool(context.Background(), &CallToolParams{Name: "write"})
		originalErr <- err
	}()
	waitCloseOrderStarted(t, gate.started, 1)

	deleteCh := sendCloseOrderDELETE(httpServer.URL, sessionID)
	info := closeOrderSessionInfo(t, handler, sessionID)
	waitUntil(t, 2*time.Second, "DELETE to mark the session closing", info.isClosing)

	callCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	_, err := cs.CallTool(callCtx, &CallToolParams{Name: "never"})
	if err == nil {
		t.Fatal("new call during closing: expected an error, got nil")
	}
	var callErr *CallError
	if !errors.As(err, &callErr) {
		t.Fatalf("error type %T does not wrap *CallError: %v", err, err)
	}
	if callErr.Delivered {
		t.Errorf("CallError.Delivered = true, want false for a closing rejection")
	}
	if !RetryableCall(err) {
		t.Errorf("RetryableCall(%v) = false, want true for a confirmed-not-delivered call", err)
	}
	if !errors.Is(err, ErrSessionClosing) {
		t.Errorf("error %v does not wrap ErrSessionClosing", err)
	}
	if !errors.Is(err, ErrRequestNotDelivered) {
		t.Errorf("error %v does not wrap ErrRequestNotDelivered", err)
	}
	if callErr.Method != "tools/call" {
		t.Errorf("CallError.Method = %q, want %q", callErr.Method, "tools/call")
	}
	if !callErr.RequestID.IsValid() {
		t.Errorf("CallError.RequestID is invalid: %v", callErr.RequestID.Raw())
	}

	select {
	case <-mustNotRun:
		t.Fatal("the closing-rejected tool was executed on the server")
	case <-time.After(100 * time.Millisecond):
	}

	close(gate.release)
	select {
	case res := <-deleteCh:
		if res.err != nil || res.status != http.StatusNoContent {
			t.Fatalf("DELETE result = %+v, want 204", res)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("DELETE did not return")
	}
	select {
	case err := <-originalErr:
		if err != nil {
			t.Errorf("in-flight write failed after drain: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("in-flight write call did not return")
	}
}

// TestCallErrorForTerminatedStreamReportsDelivered covers the exact symptom in
// the report: the server accepts the POST and opens an SSE stream but closes
// it without the call result. The client synthesizes "request terminated
// without response"; that call must be classified as delivered (the request
// reached the session) so a retry cannot blindly duplicate a write.
func TestCallErrorForTerminatedStreamReportsDelivered(t *testing.T) {
	backend := NewServer(testImpl, nil)
	AddTool(backend, &Tool{Name: "drop", Description: "never served by the wrapper"},
		func(context.Context, *CallToolRequest, map[string]any) (*CallToolResult, map[string]any, error) {
			t.Error("drop tool handler must not run; the wrapper terminates the stream")
			return nil, nil, nil
		})
	backendHandler := NewStreamableHTTPHandler(func(*http.Request) *Server { return backend }, nil)
	wrapped := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			body, readErr := io.ReadAll(r.Body)
			_ = r.Body.Close()
			if readErr == nil && bytes.Contains(body, []byte(`"name":"drop"`)) {
				w.Header().Set("Content-Type", "text/event-stream")
				w.Header().Set("Cache-Control", "no-cache")
				w.WriteHeader(http.StatusOK)
				if flusher, ok := w.(http.Flusher); ok {
					flusher.Flush()
				}
				// Returning without events or a response closes the stream.
				return
			}
			r.Body = io.NopCloser(bytes.NewReader(body))
		}
		backendHandler.ServeHTTP(w, r)
	})
	httpServer := httptest.NewServer(mustNotPanic(t, wrapped))
	defer httpServer.Close()

	cs := connectCloseOrderClient(t, httpServer.URL)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	_, err := cs.CallTool(ctx, &CallToolParams{Name: "drop"})
	if err == nil {
		t.Fatal("CallTool on an abruptly terminated stream: expected error, got nil")
	}
	var callErr *CallError
	if !errors.As(err, &callErr) {
		t.Fatalf("error type %T does not wrap *CallError: %v", err, err)
	}
	if !callErr.Delivered {
		t.Errorf("CallError.Delivered = false, want true for a stream accepted after dispatch")
	}
	if RetryableCall(err) {
		t.Errorf("RetryableCall(%v) = true, want false for an ambiguous delivered call", err)
	}
	if !strings.Contains(err.Error(), "request terminated without response") {
		t.Errorf("error = %v, want it to contain %q", err, "request terminated without response")
	}
	if !callErr.RequestID.IsValid() {
		t.Errorf("CallError.RequestID is invalid: %v", callErr.RequestID.Raw())
	}
}

// TestStreamableClientCloseWaitsForInFlightCalls verifies the client-side
// ordering: Close does not send the session DELETE until the calls it still
// tracks have settled; with live caller contexts the concurrent calls receive
// their results and the write runs exactly once.
func TestStreamableClientCloseWaitsForInFlightCalls(t *testing.T) {
	const n = 2
	gate := newCloseOrderGateTool(n)
	server := NewServer(testImpl, nil)
	AddTool(server, &Tool{Name: "write", Description: "gated write"}, gate.handle)
	handler := NewStreamableHTTPHandler(func(*http.Request) *Server { return server }, nil)
	httpServer := httptest.NewServer(mustNotPanic(t, handler))
	defer httpServer.Close()

	client := NewClient(testImpl, nil)
	connectCtx, connectCancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer connectCancel()
	cs, err := client.Connect(connectCtx, &StreamableClientTransport{
		Endpoint:             httpServer.URL,
		DisableStandaloneSSE: true,
	}, &ClientSessionOptions{ProtocolVersion: protocolVersion20251125})
	if err != nil {
		t.Fatalf("connect: %v", err)
	}

	errs := make(chan error, n)
	for range n {
		go func() {
			_, callErr := cs.CallTool(context.Background(), &CallToolParams{Name: "write"})
			errs <- callErr
		}()
	}
	waitCloseOrderStarted(t, gate.started, n)

	closeDone := make(chan error, 1)
	go func() { closeDone <- cs.Close() }()
	select {
	case closeErr := <-closeDone:
		t.Fatalf("Close returned while calls were in flight: %v", closeErr)
	case <-time.After(250 * time.Millisecond):
	}

	close(gate.release)
	select {
	case closeErr := <-closeDone:
		if closeErr != nil {
			t.Errorf("Close: %v", closeErr)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Close did not return after calls settled")
	}
	for range n {
		select {
		case callErr := <-errs:
			if callErr != nil {
				t.Errorf("in-flight call returned error: %v", callErr)
			}
		case <-time.After(10 * time.Second):
			t.Fatal("in-flight call did not return")
		}
	}
	if got := gate.executions.Load(); got != n {
		t.Errorf("tool executions = %d, want %d", got, n)
	}
}

// TestInMemoryByteStreamCloseDrain applies the same closing/drain contract to
// the newline-delimited byte stream used by the stdio and IO transports
// (ioConn): Close waits for in-flight calls with live contexts to settle, and
// the shared CallError classification is available on failures.
func TestInMemoryByteStreamCloseDrain(t *testing.T) {
	const n = 2
	gate := newCloseOrderGateTool(n)
	server := NewServer(testImpl, nil)
	AddTool(server, &Tool{Name: "write", Description: "gated write"}, gate.handle)
	serverTransport, clientTransport := NewInMemoryTransports()

	serverCtx, serverCancel := context.WithCancel(context.Background())
	defer serverCancel()
	serverSession, err := server.Connect(serverCtx, serverTransport, nil)
	if err != nil {
		t.Fatalf("server connect: %v", err)
	}
	defer serverSession.Close()

	client := NewClient(testImpl, nil)
	cs, err := client.Connect(context.Background(), clientTransport,
		&ClientSessionOptions{ProtocolVersion: protocolVersion20251125})
	if err != nil {
		t.Fatalf("client connect: %v", err)
	}

	errs := make(chan error, n)
	for range n {
		go func() {
			_, callErr := cs.CallTool(context.Background(), &CallToolParams{Name: "write"})
			errs <- callErr
		}()
	}
	waitCloseOrderStarted(t, gate.started, n)

	closeDone := make(chan error, 1)
	go func() { closeDone <- cs.Close() }()
	select {
	case closeErr := <-closeDone:
		t.Fatalf("Close returned while calls were in flight: %v", closeErr)
	case <-time.After(250 * time.Millisecond):
	}

	close(gate.release)
	select {
	case closeErr := <-closeDone:
		if closeErr != nil {
			t.Errorf("Close: %v", closeErr)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Close did not return after calls settled")
	}
	for range n {
		select {
		case callErr := <-errs:
			if callErr != nil {
				t.Errorf("in-flight call returned error: %v", callErr)
			}
		case <-time.After(10 * time.Second):
			t.Fatal("in-flight call did not return")
		}
	}
	if got := gate.executions.Load(); got != n {
		t.Errorf("tool executions = %d, want %d", got, n)
	}
}

// TestStreamableCloseAfterCallerCancellation mirrors the reported incident:
// several writes are in flight, the caller's context is cancelled (the agent
// turn is aborted), and the session is closed immediately afterwards. The
// SDK must not deadlock, every delivered call must have run exactly once, and
// each returned error must carry its request ID with the conservative
// delivered classification so an application retry can decide safely.
func TestStreamableCloseAfterCallerCancellationClassifies(t *testing.T) {
	const n = 3
	gate := newCloseOrderGateTool(n)
	server := NewServer(testImpl, nil)
	AddTool(server, &Tool{Name: "write", Description: "gated non-idempotent write"}, gate.handle)
	handler := NewStreamableHTTPHandler(func(*http.Request) *Server { return server }, nil)
	httpServer := httptest.NewServer(mustNotPanic(t, handler))
	defer httpServer.Close()

	cs := connectCloseOrderClient(t, httpServer.URL)
	callCtx, cancelCalls := context.WithCancel(context.Background())
	defer cancelCalls()

	type result struct {
		id  int
		err error
	}
	results := make(chan result, n)
	for i := range n {
		go func(i int) {
			_, err := cs.CallTool(callCtx, &CallToolParams{Name: "write"})
			results <- result{id: i + 1, err: err}
		}(i)
	}
	waitCloseOrderStarted(t, gate.started, n)

	cancelCalls()

	for range n {
		select {
		case r := <-results:
			if r.err == nil {
				t.Errorf("call %d: expected cancellation error, got nil", r.id)
				continue
			}
			var callErr *CallError
			if !errors.As(r.err, &callErr) {
				t.Errorf("call %d error %T does not wrap *CallError: %v", r.id, r.err, r.err)
				continue
			}
			if !callErr.RequestID.IsValid() {
				t.Errorf("call %d CallError has invalid request ID", r.id)
			}
			if !callErr.Delivered {
				t.Errorf("call %d: cancelled-after-send call must be conservatively classified delivered", r.id)
			}
		case <-time.After(10 * time.Second):
			t.Fatal("cancelled call did not return")
		}
	}

	// Release the server-side gate so any handler that did not observe the
	// peer cancellation (the cancel notification is best-effort and races
	// Close) still settles; this also keeps the httptest server cleanup
	// from waiting on a blocked DELETE drain.
	close(gate.release)

	closeDone := make(chan error, 1)
	go func() { closeDone <- cs.Close() }()
	select {
	case err := <-closeDone:
		if err != nil {
			t.Errorf("Close after cancellation: %v", err)
		}
	case <-time.After(15 * time.Second):
		t.Fatal("Close deadlocked after caller cancellation")
	}

	if got := gate.executions.Load(); got != n {
		t.Errorf("tool executions = %d, want %d (each delivered call runs once; SDK does not retry)", got, n)
	}
}

// TestClientCallAfterCloseIsRejectedNotDelivered verifies the client-side
// closing state: once Close has started/finished, new calls fail fast with a
// *CallError carrying the request ID and Delivered=false, so a retry layer
// knows the request never reached the session.
func TestClientCallAfterCloseIsRejectedNotDelivered(t *testing.T) {
	server := NewServer(testImpl, nil)
	AddTool(server, &Tool{Name: "greet"}, func(context.Context, *CallToolRequest, map[string]any) (*CallToolResult, map[string]any, error) {
		return &CallToolResult{Content: []Content{&TextContent{Text: "hi"}}}, map[string]any{}, nil
	})
	serverTransport, clientTransport := NewInMemoryTransports()
	serverCtx, serverCancel := context.WithCancel(context.Background())
	defer serverCancel()
	serverSession, err := server.Connect(serverCtx, serverTransport, nil)
	if err != nil {
		t.Fatalf("server connect: %v", err)
	}
	defer serverSession.Close()

	cs, err := NewClient(testImpl, nil).Connect(context.Background(), clientTransport,
		&ClientSessionOptions{ProtocolVersion: protocolVersion20251125})
	if err != nil {
		t.Fatalf("client connect: %v", err)
	}
	if err := cs.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	callCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_, err = cs.CallTool(callCtx, &CallToolParams{Name: "greet"})
	if err == nil {
		t.Fatal("CallTool after Close: expected error, got nil")
	}
	var callErr *CallError
	if !errors.As(err, &callErr) {
		t.Fatalf("error %T does not wrap *CallError: %v", err, err)
	}
	if callErr.Delivered {
		t.Errorf("CallError.Delivered = true, want false for a call rejected after Close")
	}
	if !RetryableCall(err) {
		t.Errorf("RetryableCall(%v) = false, want true", err)
	}
	if !callErr.RequestID.IsValid() {
		t.Errorf("CallError.RequestID invalid: %v", callErr.RequestID.Raw())
	}
	if !errors.Is(err, ErrConnectionClosed) {
		t.Errorf("error %v does not wrap ErrConnectionClosed", err)
	}
}
