// Copyright 2025 The Go MCP SDK Authors. All rights reserved.
// Use of this source code is governed by an MIT-style
// license that can be found in the LICENSE file.

package mcp_test

import (
	"context"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

func init() {
	// Registered with the fork-exec harness in cmd_test.go: the test binary
	// re-executes itself with _MCP_RUN_AS_SERVER=closeOrderDrain.
	serverFuncs["closeOrderDrain"] = runCloseOrderDrainStdioServer
}

// runCloseOrderDrainStdioServer is a stdio MCP server whose "write" tool
// signals that it is in flight by creating the started file, then blocks until
// the release file appears. This lets the test deterministically hold an
// in-flight write across a client Close.
func runCloseOrderDrainStdioServer() {
	gatePath := os.Getenv("CLOSE_ORDER_GATE")
	startedPath := os.Getenv("CLOSE_ORDER_STARTED")
	server := mcp.NewServer(testImpl, nil)
	mcp.AddTool(server, &mcp.Tool{Name: "write", Description: "gated non-idempotent write"},
		func(ctx context.Context, _ *mcp.CallToolRequest, _ struct{}) (*mcp.CallToolResult, map[string]any, error) {
			if startedPath != "" {
				_ = os.WriteFile(startedPath, []byte("1"), 0o644)
			}
			deadline := time.Now().Add(25 * time.Second)
			for time.Now().Before(deadline) {
				if _, err := os.Stat(gatePath); err == nil {
					return &mcp.CallToolResult{
						Content: []mcp.Content{&mcp.TextContent{Text: "written once"}},
					}, map[string]any{"ok": true}, nil
				}
				select {
				case <-ctx.Done():
					return nil, nil, ctx.Err()
				case <-time.After(20 * time.Millisecond):
				}
			}
			return nil, nil, context.DeadlineExceeded
		})
	if err := server.Run(context.Background(), &mcp.StdioTransport{}); err != nil {
		log.Fatal(err)
	}
}

func waitCloseOrderFile(t *testing.T, path string, timeout time.Duration) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(path); err == nil {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for file %s", path)
}

// TestStdioCloseDrainsInFlightWrite verifies that the stdio (newline-delimited
// JSON over subprocess pipes) path applies the same close ordering as the
// streamable HTTP path: Close waits for the already-sent write to settle and
// its result to be delivered before tearing down the process transport, and
// the write side effect runs exactly once.
func TestStdioCloseDrainsInFlightWrite(t *testing.T) {
	requireExec(t)

	dir := t.TempDir()
	gatePath := filepath.Join(dir, "release")
	startedPath := filepath.Join(dir, "started")

	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(exe)
	cmd.Env = append(os.Environ(),
		runAsServer+"=closeOrderDrain",
		"CLOSE_ORDER_GATE="+gatePath,
		"CLOSE_ORDER_STARTED="+startedPath,
	)

	client := mcp.NewClient(testImpl, nil)
	connectCtx, connectCancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer connectCancel()
	cs, err := client.Connect(connectCtx, &mcp.CommandTransport{
		Command:           cmd,
		TerminateDuration: 10 * time.Second,
	}, &mcp.ClientSessionOptions{ProtocolVersion: "2025-11-25"})
	if err != nil {
		t.Fatalf("connect: %v", err)
	}

	callErr := make(chan error, 1)
	go func() {
		_, callErrResult := cs.CallTool(context.Background(), &mcp.CallToolParams{Name: "write"})
		callErr <- callErrResult
	}()

	waitCloseOrderFile(t, startedPath, 10*time.Second)

	closeDone := make(chan error, 1)
	go func() { closeDone <- cs.Close() }()
	select {
	case closeErr := <-closeDone:
		t.Fatalf("Close returned while the stdio write was in flight: %v", closeErr)
	case <-time.After(300 * time.Millisecond):
	}

	if err := os.WriteFile(gatePath, []byte("go"), 0o644); err != nil {
		t.Fatal(err)
	}

	select {
	case closeErr := <-closeDone:
		if closeErr != nil {
			t.Errorf("Close: %v", closeErr)
		}
	case <-time.After(15 * time.Second):
		t.Fatal("Close did not return after the gated write settled")
	}

	select {
	case callErrResult := <-callErr:
		if callErrResult != nil {
			t.Errorf("in-flight stdio write returned error: %v", callErrResult)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("in-flight stdio write did not return")
	}

	if cmd.Process != nil {
		waitErr := make(chan error, 1)
		go func() {
			_, waitErrResult := cmd.Process.Wait()
			waitErr <- waitErrResult
		}()
		select {
		case <-waitErr:
		case <-time.After(5 * time.Second):
			_ = cmd.Process.Kill()
			t.Fatal("stdio server process did not exit after Close")
		}
	}
}
