// Copyright 2025 The Go MCP SDK Authors. All rights reserved.
// Use of this source code is governed by the license
// that can be found in the LICENSE file.

package mcp

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/modelcontextprotocol/go-sdk/internal/jsonrpc2"
	"github.com/modelcontextprotocol/go-sdk/jsonrpc"
)

func genTestTool(name, headerName string) *Tool {
	schema := map[string]any{"type": "object", "properties": map[string]any{
		"region": map[string]any{"type": "string"},
	}}
	if headerName != "" {
		schema["properties"].(map[string]any)["region"].(map[string]any)["x-mcp-header"] = headerName
	}
	return &Tool{Name: name, InputSchema: schema}
}

// TestServerPaginateRenameAcrossCursor reproduces the rename-cross-cursor
// case: the last tool of page one is renamed to a name that sorts past the
// cursor anchor. The old cursor carries the pre-rename generation and must be
// rejected with CodeCursorGenerationStale (not Invalid Params); a fresh
// traversal from the first page returns the renamed set exactly once.
func TestServerPaginateRenameAcrossCursor(t *testing.T) {
	fs := newFeatureSet(func(item *testItem) string { return item.Name })
	fs.add(
		&testItem{Name: "alpha"},
		&testItem{Name: "echo"},
		&testItem{Name: "mike"},
		&testItem{Name: "zulu"},
	)
	const pageSize = 2
	setItems := func(res *testListResult, items []*testItem) { res.Items = items }

	page1, err := paginateList(fs, pageSize, &testListParams{}, &testListResult{}, setItems)
	if err != nil {
		t.Fatalf("first page: %v", err)
	}
	gotPage1 := namesOfTestItems(page1.Items)
	if diff := cmp.Diff([]string{"alpha", "echo"}, gotPage1); diff != "" {
		t.Fatalf("page 1 mismatch (-want +got):\n%s", diff)
	}
	if page1.NextCursor == "" {
		t.Fatal("page 1 has no next cursor")
	}
	firstGen := fs.Generation()
	token, err := decodeCursor(page1.NextCursor)
	if err != nil {
		t.Fatalf("decode page-1 cursor: %v", err)
	}
	if token.LastUID != "echo" {
		t.Errorf("cursor LastUID = %q, want %q", token.LastUID, "echo")
	}
	if token.Generation != firstGen {
		t.Errorf("cursor generation = %d, want %d", token.Generation, firstGen)
	}

	// Rename the cursor anchor itself across the cursor boundary: "echo"
	// becomes "echo2", which sorts after "echo" and before "mike".
	if !fs.remove("echo") {
		t.Fatal("remove echo: not present")
	}
	fs.add(&testItem{Name: "echo2"})
	if fs.Generation() <= firstGen {
		t.Fatalf("generation after rename = %d, want > %d", fs.Generation(), firstGen)
	}

	_, err = paginateList(fs, pageSize, &testListParams{Cursor: page1.NextCursor}, &testListResult{}, setItems)
	if err == nil {
		t.Fatal("page 2 with an old-generation cursor succeeded, want stale-cursor error")
	}
	if !IsStaleCursorError(err) {
		t.Fatalf("error %v is not a stale-cursor error", err)
	}
	var wireErr *jsonrpc2.WireError
	if !errors.As(err, &wireErr) {
		t.Fatalf("error %T is not a *jsonrpc2.WireError", err)
	}
	if wireErr.Code != CodeCursorGenerationStale {
		t.Errorf("error code = %d, want %d", wireErr.Code, CodeCursorGenerationStale)
	}
	if wireErr.Code == jsonrpc.CodeInvalidParams {
		t.Errorf("old-generation cursor returned Invalid Params (%d), want the recognizable stale code", jsonrpc.CodeInvalidParams)
	}

	var got []string
	cursor := ""
	for {
		page, err := paginateList(fs, pageSize, &testListParams{Cursor: cursor}, &testListResult{}, setItems)
		if err != nil {
			t.Fatalf("fresh traversal at cursor %q: %v", cursor, err)
		}
		got = append(got, namesOfTestItems(page.Items)...)
		cursor = page.NextCursor
		if cursor == "" {
			break
		}
	}
	want := []string{"alpha", "echo2", "mike", "zulu"}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Fatalf("fresh traversal mismatch (-want +got):\n%s", diff)
	}
	if len(got) != len(want) {
		t.Fatalf("traversal returned %d items, want %d (duplicates or missing)", len(got), len(want))
	}
}

func namesOfTestItems(items []*testItem) []string {
	names := make([]string, 0, len(items))
	for _, item := range items {
		names = append(names, item.Name)
	}
	return names
}

// TestMethodCacheGenerationGate verifies that a response tagged with the
// generation captured at send time is rejected after the cache generation
// advanced, while a write carrying the current generation is stored.
func TestMethodCacheGenerationGate(t *testing.T) {
	var mc methodCache[*ListToolsResult]
	first := &ListToolsResult{Tools: []*Tool{genTestTool("a", "")}}
	late := &ListToolsResult{Tools: []*Tool{genTestTool("stale-page", "")}}
	fresh := &ListToolsResult{Tools: []*Tool{genTestTool("fresh-page", "")}}

	gen := mc.Generation()
	if gen != 0 {
		t.Fatalf("initial generation = %d, want 0", gen)
	}
	if !mc.putIfGeneration("", first, gen) {
		t.Fatal("putIfGeneration with the current generation rejected the write")
	}
	if _, ok := mc.cachedValues[""]; !ok {
		t.Fatal("current-generation entry was not stored")
	}

	next := mc.InvalidateAndAdvance()
	if next != gen+1 {
		t.Fatalf("generation after advance = %d, want %d", next, gen+1)
	}
	if len(mc.cachedValues) != 0 {
		t.Fatalf("advance did not clear entries: %v", cachedKeys(&mc))
	}

	if mc.putIfGeneration("late", late, gen) {
		t.Fatal("a response recorded before the generation advance was written")
	}
	if _, ok := mc.cachedValues["late"]; ok {
		t.Fatal("stale-generation entry survived in the cache")
	}

	current := mc.Generation()
	if !mc.putIfGeneration("fresh", fresh, current) {
		t.Fatal("putIfGeneration with the advanced generation rejected the write")
	}
	if _, ok := mc.cachedValues["fresh"]; !ok {
		t.Fatal("current-generation entry was not stored")
	}
}

// TestLookupToolUsesLatestReceivedAt verifies that lookupTool returns the
// newest definition for a name across cached pages (map iteration order must
// not decide), and that expired pages remain queryable as definitions while
// no longer being served as cache hits.
func TestLookupToolUsesLatestReceivedAt(t *testing.T) {
	t.Run("newest receivedAt wins", func(t *testing.T) {
		cs := &ClientSession{}
		oldTool := genTestTool("widget", "Old-Region")
		newTool := genTestTool("widget", "New-Region")
		cs.toolsCache.put("page-old", &ListToolsResult{Cacheable: Cacheable{TTLMs: 60_000}, Tools: []*Tool{oldTool}})
		cs.toolsCache.put("page-new", &ListToolsResult{Cacheable: Cacheable{TTLMs: 60_000}, Tools: []*Tool{newTool}})

		cs.toolsCache.mu.Lock()
		cs.toolsCache.cachedValues["page-old"].receivedAt = time.Now().Add(-time.Hour)
		cs.toolsCache.cachedValues["page-new"].receivedAt = time.Now()
		cs.toolsCache.mu.Unlock()

		got := cs.lookupTool("widget")
		if got != newTool {
			t.Fatalf("lookupTool returned %p, want the newest definition %p", got, newTool)
		}
		if paths := paramHeaderPaths(got); paths["new-region"] == nil {
			t.Errorf("newest definition annotations = %v, want the New-Region binding", paths)
		}
	})

	t.Run("expired entry stays definition-only", func(t *testing.T) {
		cs := &ClientSession{}
		tool := genTestTool("widget", "Region")
		cs.toolsCache.put("", &ListToolsResult{Cacheable: Cacheable{TTLMs: 1}, Tools: []*Tool{tool}})
		cs.toolsCache.mu.Lock()
		cs.toolsCache.cachedValues[""].receivedAt = time.Now().Add(-time.Hour)
		cs.toolsCache.mu.Unlock()

		if _, ok := cachedListResult(&cs.toolsCache, &ListToolsParams{}); ok {
			t.Error("expired page was served as a cache hit")
		}
		if _, ok := cs.toolsCache.cachedValues[""]; !ok {
			t.Error("expired entry was deleted instead of retained as a definition")
		}
		if got := cs.lookupTool("widget"); got != tool {
			t.Fatalf("lookupTool after expiry = %v, want the retained definition", got)
		}
	})
}

// TestClientToolsRenameAcrossCursorEndToEnd drives a real in-memory session
// through a page-one/rename/page-two sequence with a small server page size.
// The wire-visible stale-cursor error must be recognizable, and rebuilding
// the manifest must converge on the renamed tool set without the old name.
func TestClientToolsRenameAcrossCursorEndToEnd(t *testing.T) {
	ctx := t.Context()
	server := NewServer(testImpl, &ServerOptions{PageSize: 2})
	for _, name := range []string{"alpha", "echo", "mike", "zulu"} {
		server.AddTool(genTestTool(name, ""), nopHandler)
	}

	serverTransport, clientTransport := NewInMemoryTransports()
	serverSession, err := server.Connect(ctx, serverTransport, nil)
	if err != nil {
		t.Fatalf("server connect: %v", err)
	}
	defer serverSession.Close()

	clientSession, err := NewClient(testImpl, nil).Connect(ctx, clientTransport, nil)
	if err != nil {
		t.Fatalf("client connect: %v", err)
	}
	defer clientSession.Close()

	page1, err := clientSession.ListTools(ctx, &ListToolsParams{})
	if err != nil {
		t.Fatalf("first ListTools: %v", err)
	}
	if len(page1.Tools) != 2 || page1.Tools[1].Name != "echo" {
		t.Fatalf("page 1 tools = %v, want [alpha echo]", toolNames(page1.Tools))
	}
	oldCursor := page1.NextCursor
	if oldCursor == "" {
		t.Fatal("page 1 missing next cursor")
	}
	genAtPageOne := server.tools.Generation()
	if token, err := decodeCursor(oldCursor); err != nil || token.Generation != genAtPageOne {
		t.Fatalf("page-1 cursor token = %+v, err=%v; want generation %d", token, err, genAtPageOne)
	}

	server.RemoveTools("echo")
	server.AddTool(genTestTool("echo2", ""), nopHandler)

	_, err = clientSession.ListTools(ctx, &ListToolsParams{Cursor: oldCursor})
	if !IsStaleCursorError(err) {
		t.Fatalf("old-cursor ListTools error = %v, want a stale-cursor error", err)
	}
	var wireErr *jsonrpc2.WireError
	if !errors.As(err, &wireErr) || wireErr.Code != CodeCursorGenerationStale {
		t.Fatalf("stale error = %v, want code %d", err, CodeCursorGenerationStale)
	}

	var names []string
	for tool, err := range clientSession.Tools(ctx, nil) {
		if err != nil {
			t.Fatalf("rebuild Tools: %v", err)
		}
		names = append(names, tool.Name)
	}
	wantNames := []string{"alpha", "echo2", "mike", "zulu"}
	if diff := cmp.Diff(wantNames, names); diff != "" {
		t.Fatalf("rebuilt manifest mismatch (-want +got):\n%s", diff)
	}
	if got := clientSession.lookupTool("echo2"); got == nil {
		t.Error("lookupTool(echo2) = nil, want the renamed definition")
	}
	if got := clientSession.lookupTool("echo"); got != nil {
		t.Errorf("lookupTool(echo) = %+v, want the old definition discarded", got)
	}
}

// TestToolListChangedAdvancesToolsGeneration verifies that a delivered
// tools/list_changed notification advances the client cache generation and
// clears the snapshot, so a page arriving late under the old generation is
// refused by the generation gate.
func TestToolListChangedAdvancesToolsGeneration(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()

	ack := make(chan struct{}, 1)
	changed := make(chan struct{}, 16)
	client := NewClient(testImpl, &ClientOptions{
		ToolListChangedHandler: func(context.Context, *ToolListChangedRequest) {
			select {
			case changed <- struct{}{}:
			default:
			}
		},
	})
	client.AddReceivingMiddleware(func(next MethodHandler) MethodHandler {
		return func(ctx context.Context, method string, req Request) (Result, error) {
			if method == notificationSubscriptionsAck {
				select {
				case ack <- struct{}{}:
				default:
				}
			}
			return next(ctx, method, req)
		}
	})

	server := NewServer(testImpl, nil)
	server.AddTool(genTestTool("t0", "Region"), nopHandler)
	serverTransport, clientTransport := NewInMemoryTransports()
	serverSession, err := server.Connect(ctx, serverTransport, nil)
	if err != nil {
		t.Fatalf("server connect: %v", err)
	}
	defer serverSession.Close()

	cs, err := client.Connect(ctx, clientTransport, &ClientSessionOptions{ProtocolVersion: protocolVersion20260728})
	if err != nil {
		t.Fatalf("client connect: %v", err)
	}
	defer cs.Close()

	select {
	case <-ack:
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for subscriptions/listen acknowledgment")
	}

	if _, err := cs.ListTools(ctx, &ListToolsParams{}); err != nil {
		t.Fatalf("initial ListTools: %v", err)
	}
	before := cs.toolsCache.Generation()
	if len(cs.toolsCache.cachedValues) == 0 {
		t.Fatal("expected the initial page to be cached")
	}

	server.AddTool(genTestTool("t1", "Zone"), nopHandler)
	select {
	case <-changed:
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for tools/list_changed notification")
	}

	if got := cs.toolsCache.Generation(); got != before+1 {
		t.Errorf("cache generation after notification = %d, want %d", got, before+1)
	}
	if keys := cachedKeys(&cs.toolsCache); len(keys) != 0 {
		t.Errorf("cache still holds keys %v after list_changed", keys)
	}

	// A late page written against the pre-notification generation is dropped.
	if cs.toolsCache.putIfGeneration("late-page", &ListToolsResult{Tools: []*Tool{genTestTool("t0", "Old")}}, before) {
		t.Error("late page with the old generation was written after notification")
	}
	if _, ok := cs.toolsCache.cachedValues["late-page"]; ok {
		t.Error("late page survived the generation advance")
	}

	// A fresh page under the new generation is stored and lookup picks it.
	current := cs.toolsCache.Generation()
	fresh := &ListToolsResult{Tools: []*Tool{genTestTool("t1", "Zone")}}
	if !cs.toolsCache.putIfGeneration("", fresh, current) {
		t.Error("fresh page under the current generation was rejected")
	}
	if got := cs.lookupTool("t1"); got == nil || paramHeaderPaths(got)["zone"] == nil {
		t.Errorf("lookupTool(t1) = %+v, want the new annotation", got)
	}
}

// TestPaginateRestartsOnStaleCursor verifies that the client pagination loop
// recognizes the stale-cursor code and restarts from the first page instead
// of failing the iteration.
func TestPaginateRestartsOnStaleCursor(t *testing.T) {
	ctx := context.Background()
	phase := 0
	list := func(_ context.Context, params *testListParams) (*testListResult, error) {
		switch params.Cursor {
		case "old":
			return nil, &jsonrpc2.WireError{Code: CodeCursorGenerationStale, Message: "stale"}
		case "fresh":
			return &testListResult{Items: []*testItem{{Name: "b2"}}, NextCursor: ""}, nil
		default:
			phase++
			if phase == 1 {
				return &testListResult{Items: []*testItem{{Name: "a"}}, NextCursor: "old"}, nil
			}
			return &testListResult{Items: []*testItem{{Name: "a2"}}, NextCursor: "fresh"}, nil
		}
	}

	var got []string
	for item, err := range paginate(ctx, &testListParams{}, list, func(res *testListResult) []*testItem {
		return res.Items
	}) {
		if err != nil {
			t.Fatalf("paginate error: %v", err)
		}
		got = append(got, item.Name)
	}
	want := []string{"a", "a2", "b2"}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Fatalf("paginate items mismatch (-want +got):\n%s", diff)
	}
	if phase != 2 {
		t.Errorf("first-page fetches = %d, want 2 (one restart)", phase)
	}
}

func toolNames(tools []*Tool) []string {
	names := make([]string, 0, len(tools))
	for _, tool := range tools {
		names = append(names, tool.Name)
	}
	return names
}
