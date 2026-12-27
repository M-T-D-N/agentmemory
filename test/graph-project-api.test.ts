import { afterEach, expect, it, vi } from "vitest";
import { registerMeshFunction } from "../src/functions/mesh.js";
import { registerCascadeFunction } from "../src/functions/cascade.js";
import { registerRememberFunction } from "../src/functions/remember.js";
import { registerRelationsFunction } from "../src/functions/relations.js";
import { getGraphIndexMigrationStatus } from "../src/state/graph-index-migration.js";
import { prepareGraphGeneration } from "../src/state/graph-generation.js";
import { initializeGraphIndex } from "../src/state/graph-retrieval-index.js";
import { persistGraphDelta, registerGraphFunction } from "../src/functions/graph.js";
import { registerExportImportFunction } from "../src/functions/export-import.js";
import { registerApiTriggers } from "../src/triggers/api.js";
import { registerMcpEndpoints } from "../src/mcp/server.js";
import { createGraphIndexState } from "./helpers/graph-index-state.js";
import { persistGraphRecords } from "../src/state/graph-ingestion.js";
import { projectGraph, requiresGraphSyncV2 } from "../src/state/graph-project.js";
import { KV } from "../src/state/schema.js";
import type { ExportData, GraphEdge, GraphNode } from "../src/types.js";

afterEach(() => { vi.unstubAllEnvs(); });
const node = (project?: string): GraphNode => ({
  id: "same", project, name: project ?? "original", type: "file", properties: {},
  createdAt: "2026-01-01", sourceObservationIds: [],
});

function fixture(secret?: string) {
  const { kv, intercept } = createGraphIndexState();
  const handlers = new Map<string, (input: unknown) => Promise<unknown>>();
  const call = (id: string, payload: unknown) => handlers.get(id)!(payload);
  const sdk = {
    registerFunction(id: string | { id: string }, handler: (input: unknown) => Promise<unknown>) {
      handlers.set(typeof id === "string" ? id : id.id, handler);
    },
    registerTrigger() {}, on() {}, trigger: vi.fn(async () => ({})),
  };
  registerApiTriggers(sdk as never, kv, secret);
  registerCascadeFunction(sdk as never, kv);
  registerMeshFunction(sdk as never, kv, secret);
  registerMcpEndpoints(sdk as never, kv);
  registerExportImportFunction(sdk as never, kv);
  return { kv, call, intercept, trigger: sdk.trigger, sdk };
}

it.each(["graph-snapshot-rebuild", "graph-import-graphify"])("R26 validates %s project before dispatch", async route => {
  const { call, trigger } = fixture();
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const send = (project: unknown) => call("api::" + route, { headers: {}, query_params: { project }, body: { project } });
  for (const project of [undefined, " p", ["p"], 1, ""]) {
    expect.soft(await send(project)).toMatchObject({ status_code: 400 });
  }
  expect(trigger).not.toHaveBeenCalled();
  expect(await send("p")).toMatchObject({ status_code: 200 });
  expect(trigger).toHaveBeenCalledWith(expect.objectContaining({ payload: { project: "p" } }));
});

it.each(["current", "untagged"])("R26 scopes %s memory candidates before the graph node detail limit", async indexMode => {
  const { kv, call } = fixture();
  const { getSearchIndex } = await import("../src/functions/search.js");
  const { memoryToObservation } = await import("../src/state/memory-utils.js");
  const index = getSearchIndex();
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const name = "ScopedWidget";
  await persistGraphRecords(kv, [{ ...node("p"), name }], []);
  index.clear();
  try {
    for (let i = 0; i < 27; i++) {
      const id = "m" + i;
      const project = i === 26 ? "p" : "q";
      const memory = { id, project, isLatest: true, concepts: [name], files: [], createdAt: "2026-01-01",
        title: name, type: "fact" as const, sessionIds: [], strength: 1, version: 1, updatedAt: "2026-01-01", content: i === 26 ? "one" : name.repeat(2) + " " + name };
      await kv.set(KV.memories, id, memory);
      index.add(memoryToObservation(memory), "memory",
        indexMode === "current" ? project : undefined);
    }
    expect(index.search(name, 25, "memory").map(m => m.obsId)).not.toContain("m26");
    expect(await call("api::graph-node", { headers: {}, query_params: { id: "same", project: "p" } }))
      .toMatchObject({ status_code: 200, body: { provenance: { memories: [{ id: "m26", project: "p" }] } } });
  } finally { index.clear(); }
});

it("keeps verified node details when optional memory lookups exhaust the byte budget", async () => {
  const { kv, call } = fixture();
  const { getSearchIndex } = await import("../src/functions/search.js");
  const { memoryToObservation } = await import("../src/state/memory-utils.js");
  const index = getSearchIndex();
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const name = "LookupBudgetWidget";
  await persistGraphRecords(kv, [{ ...node("p"), name }], []);
  index.clear();
  try {
    for (let i = 0; i < 40; i++) {
      const memory = { id: "legacy" + i, project: "q", isLatest: true, concepts: [name], files: [],
        createdAt: "2026-01-01", title: name, type: "fact" as const, sessionIds: [], strength: 1, version: 1, updatedAt: "2026-01-01", content: "text" };
      await kv.set(KV.memories, memory.id, { ...memory, content: "x".repeat(60 * 1024) });
      index.add(memoryToObservation(memory), "memory");
    }
    expect(await call("api::graph-node", { headers: {}, query_params: { id: "same", project: "p" } }))
      .toMatchObject({ status_code: 200, body: { node: { name }, provenance: { truncated: true, memories: [] } } });
  } finally { index.clear(); }
});

it("archives global and scoped rows with equal ids and restores them separately", async () => {
  const source = fixture();
  await persistGraphRecords(source.kv, [node()], []);
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  await persistGraphRecords(source.kv, [node("a"), node("b")], []);
  const exportData = await source.call("mem::export", {}) as ExportData;
  expect(exportData.graphNodes).toHaveLength(3);
  const dest = fixture();
  expect(await dest.call("mem::import", { exportData, strategy: "merge" })).toMatchObject({ success: true });
  for (const project of ["a", "b"]) {
    expect(await (await projectGraph(dest.kv, project)).get(KV.graphNodes, "same")).toMatchObject({ name: project });
  }
  expect(await dest.kv.get(KV.graphNodes, "same")).toMatchObject({ name: "original" });
});

it.each(["global", "project"])("rejects incompatible %s imports before writing sessions", async scope => {
  const { kv, call } = fixture();
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", scope);
  const exportData = await call("mem::export", {}) as ExportData;
  exportData.sessions.push({ id: "new", project: "p", cwd: "/", startedAt: "2026-01-01", status: "completed", observationCount: 0 });
  exportData.graphNodes = scope === "global" ? [node("a"), node("b")] : [node()];
  const result = await call("mem::import", { exportData, strategy: "merge" });
  expect(await kv.get(KV.sessions, "new")).toBeNull();
  expect(result).toMatchObject({ success: false, error: expect.stringMatching(/project/i) });
});

it("reads only the requested graph partition in node details", async () => {
  const { kv, call } = fixture();
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  await persistGraphRecords(kv, [node("a"), node("b")], []);
  const detail = (query_params: object) => call("api::graph-node", { headers: {}, query_params });
  expect(await detail({ id: "same", project: "a" })).toMatchObject({ status_code: 200, body: { node: { name: "a" } } });
  expect(await detail({ id: "same" })).toMatchObject({ status_code: 400 });
});

it.each([["graph-query", { sourceKind: "bogus" }], ["graph-compact", { project: 2 }], ["graph-compact", { project: " " }]] as const)(
  "validates REST %s %j before dispatch", async (route, body) => {
    const { call, trigger } = fixture();
    expect(await call("api::" + route, { headers: {}, body })).toMatchObject({ status_code: 400 });
    expect(trigger).not.toHaveBeenCalled();
  },
);

it("does not dispatch unsupported MCP graph source kinds", async () => {
  const { call, trigger } = fixture();
  const result = await call("mcp::tools::call", {
    headers: {}, body: { name: "memory_graph_query", arguments: { sourceKind: "bad" } },
  });
  expect(trigger).not.toHaveBeenCalled();
  expect(result).toMatchObject({ body: { isError: true } });
});


it("expands only selected rows in a partitioned export", async () => {
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "all");
  const { kv, call, intercept } = fixture();
  await persistGraphRecords(kv, ["a", "b"].map(p => ({ ...node(p), sourceObservationIds: ["x"] })), []);
  let reads = 0;
  intercept(async (fn, data) => { if (fn === "state::get" && data.scope.startsWith(KV.graphSources)) reads++; });
  await call("mem::export", { collectionLimit: 1, collections: ["graphNodes"] });
  expect(reads).toBe(1);
});

it("checks migration readiness in the active partition", async () => {
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const { kv } = fixture();
  await persistGraphRecords(kv, [node("p")], []);
  expect((await getGraphIndexMigrationStatus(await projectGraph(kv, "p"))).ready).toBe(true);
});

it("accepts an empty delta for a project", async () => {
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  expect(await persistGraphDelta(fixture().kv, [], [])).toEqual({ newNodeCount: 0, newEdgeCount: 0 });
});

it.each(["global", "project"])("cascades to a paged source owner in %s mode", async scope => {
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", scope);
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "all");
  const { kv, call } = fixture();
  await initializeGraphIndex(kv, { status: "ready" });
  await kv.set(KV.memories, "old", { id: "old", project: "p", sourceObservationIds: ["x"] });
  await persistGraphRecords(kv, [{ ...node("p"), sourceObservationIds: ["x"] }], []);
  await call("mem::cascade-update", { supersededMemoryId: "old" });
  expect(await (await projectGraph(kv, "p")).get(KV.graphNodes, "same")).toMatchObject({ stale: true });
});

it.each(["global", "project"])("serves self-contained %s mesh pull pages even for repeated ids", async scope => {
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", scope);
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "all");
  const { kv, call } = fixture("mesh-test-secret");
  const projects = scope === "project" ? ["a", "b"] : ["a"];
  await persistGraphRecords(kv, projects.map(p => ({ ...node(p), sourceObservationIds: [p] })), []);
  const seen: string[] = [];
  let cursor: string | undefined;
  do {
    const result = await call("api::mesh-export", {
      headers: { authorization: "Bearer mesh-test-secret" }, query_params: { limit: "1", cursor, graphProtocol: "project-v1" },
    }) as { body: { graphNodes: GraphNode[]; nextCursor?: string } };
    for (const row of result.body.graphNodes) {
      expect(row.sourceRef).toBeUndefined();
      expect(row.sourceObservationIds).toEqual([row.project]);
      seen.push(row.project!);
    }
    cursor = result.body.nextCursor;
  } while (cursor && seen.length <= 2);
  expect(seen.sort()).toEqual(projects);
});

it("reports a rejected cursor through MCP", async () => {
  const { call, trigger } = fixture();
  trigger.mockRejectedValueOnce(Error("Stale or invalid graph source cursor"));
  const result = await call("mcp::tools::call", {
    headers: {}, body: { name: "memory_graph_query", arguments: { sourceKind: "node", sourceId: "n", sourceCursor: "bad" } },
  });
  expect(JSON.stringify(result)).toContain("invalid graph source cursor");
});

it("rejects a non-string cursor on both transports", async () => {
  const { call, trigger } = fixture();
  const args = { sourceKind: "node", sourceId: "n", sourceCursor: 123 };
  expect(await call("api::graph-query", { headers: {}, body: args })).toMatchObject({ status_code: 400 });
  expect(await call("mcp::tools::call", {
    headers: {}, body: { name: "memory_graph_query", arguments: args },
  })).toMatchObject({ body: { isError: true } });
  expect(trigger).not.toHaveBeenCalled();
});

it("discovers superseded observations beyond the projection", async () => {
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "all");
  const { kv, call } = fixture();
  await initializeGraphIndex(kv, { status: "ready" });
  await kv.set(KV.memories, "old", { id: "old", sourceObservationIds: ["128"] });
  await persistGraphRecords(kv, [{ ...node(), sourceObservationIds: Array.from({ length: 129 }, (_, i) => String(i)) }], []);
  expect(await call("mem::cascade-update", { supersededMemoryId: "old" })).toMatchObject({ flagged: { nodes: 1 } });
  expect(await kv.get(KV.graphNodes, "same")).toMatchObject({ stale: true });
});

it("does not replay a deferred cascade in a replacement namespace", async () => {
  const { kv, call } = fixture();
  const run = () => call("mem::cascade-update", { supersededMemoryId: "old" });
  await kv.set(KV.memories, "old", { id: "old", project: "p", sourceObservationIds: ["before"] });
  expect(await run()).toMatchObject({ graphDeferred: true });
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  await kv.set(KV.memories, "old", { id: "old", project: "p", sourceObservationIds: ["new"] });
  await persistGraphRecords(kv, [{ ...node("p"), sourceObservationIds: ["new"] }], []);
  expect(await call("mem::cascade-update", { supersededMemoryId: "old", replay: true })).toMatchObject({ graphDeferred: true });
  expect(await (await projectGraph(kv, "p")).get(KV.graphNodes, "same")).not.toMatchObject({ stale: true });
  expect(await run()).toMatchObject({ graphDeferred: false, flagged: { nodes: 1 } });
});

it("rejects a mesh scope mismatch before accepting unrelated rows", async () => {
  const { kv, call } = fixture();
  const payload = { graphScope: "project", graphNodes: [node("a")], actions: [{ id: "action", updatedAt: "2026-01-01" }] };
  await expect(call("mem::mesh-receive", payload)).rejects.toThrow(/project/i);
  expect(await kv.get(KV.actions, "action")).toBeNull();
});

it("does not expand unchanged sources or excluded graph scopes on mesh pull", async () => {
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "all");
  const { kv, call, intercept } = fixture("mesh-test-secret");
  await persistGraphRecords(kv, [{ ...node(), sourceObservationIds: ["x"] }], []);
  let reads = 0;
  intercept(async (fn, p) => { if (fn === "state::get" && p.scope === KV.graphSources) reads++; });
  for (const query_params of [{ since: "2026-02-01" }, { collections: "memories" }]) {
    await call("api::mesh-export", { headers: { authorization: "Bearer mesh-test-secret" }, query_params });
    expect(reads).toBe(0);
  }
});

it.each([1, 2])("F7 defers %i failed checkpoint reads without losing the retry", async failures => {
  const { kv, call, intercept } = fixture();
  await kv.set(KV.memories, "old", { id: "old", sourceObservationIds: ["x"] });
  intercept(async (fn, p) => {
    if (fn === "state::get" && p.scope === KV.graphControl && String(p.key).startsWith("cascade:") && failures-- > 0) {
      throw Error("temporary read failure");
    }
  });
  expect(await call("mem::cascade-update", { supersededMemoryId: "old" })).toMatchObject({
    graphDeferred: true, retryable: true, progressSaved: true,
  });
  expect((await kv.listKeys(KV.graphControl)).some(k => k.startsWith("cascade:"))).toBe(true);
});

it("retains partial coverage for oversized inline owners after adopting full provenance", async () => {
  const { kv, call } = fixture();
  await initializeGraphIndex(kv, { status: "ready" });
  const ids = Array.from({ length: 32 }, (_, i) => String(i).padStart(1024, "x"));
  await persistGraphRecords(kv, [{ ...node(), sourceObservationIds: ids }], []);
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "all");
  await persistGraphRecords(kv, [{ ...node(), id: "other", sourceObservationIds: ["y"] }], []);
  await kv.set(KV.memories, "old", { id: "old", sourceObservationIds: ids.slice(-1) });
  expect(await call("mem::cascade-update", { supersededMemoryId: "old" })).toMatchObject({ graphDeferred: true });
});

it("resumes full posting discovery across stale writes without rescanning the first owner", async () => {
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "all");
  const { kv, call, intercept } = fixture();
  await initializeGraphIndex(kv, { status: "ready" });
  await kv.set(KV.memories, "old", { id: "old", sourceObservationIds: ["x"] });
  await persistGraphRecords(kv, Array.from({ length: 129 }, (_, i) =>
    ({ ...node(), id: String(i), sourceObservationIds: ["x"] })), []);
  const reads = new Map<string, number>();
  intercept(async (fn, p) => {
    if (fn === "state::get" && p.scope === KV.graphNodes) reads.set(String(p.key), (reads.get(String(p.key)) ?? 0) + 1);
  });
  expect(await call("mem::cascade-update", { supersededMemoryId: "old" })).toMatchObject({ flagged: { nodes: 129 } });
  expect(reads.get("0")).toBe(reads.get("128"));
});

it("accepts unrelated changes in an empty scoped graph delta", async () => {
  const { kv, call } = fixture();
  await call("mem::mesh-receive", { graphScope: "project", graphNodes: [], graphEdges: [],
    actions: [{ id: "a", updatedAt: "2026-01-01" }] });
  expect(await kv.get(KV.actions, "a")).toMatchObject({ id: "a" });
});

it("negotiates scoped mesh pulls and includes older endpoints only when nodes are shared", async () => {
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const { kv, call } = fixture("peer");
  await persistGraphRecords(kv, [node("p"), { ...node("p"), id: "b" }, node("q")], [{
    id: "edge", project: "p", sourceNodeId: "same", targetNodeId: "b", weight: 1,
    type: "uses", sourceObservationIds: [], createdAt: "2026-03-01",
  }]);
  const pull = (params: Record<string, string>) => call("api::mesh-export", {
    headers: { authorization: "Bearer peer" }, query_params: { since: "2026-02-01", ...params },
  }) as Promise<{ status_code: number; body: { graphNodes: GraphNode[]; graphEdges: unknown[] } }>;
  expect(await pull({ capabilities: "1" })).toMatchObject({ status_code: 200, body: { graphProtocol: "project-v1" } });
  expect((await pull({})).status_code).toBe(409);
  const { body } = await pull({ graphProtocol: "project-v1" });
  expect(body.graphNodes.map(n => n.project)).toEqual(["p", "p"]);
  expect(body.graphEdges).toHaveLength(1);
  expect((await pull({ graphProtocol: "project-v1", collections: "graph:edges" })).body.graphNodes).toEqual([]);
});

it.each(["finite end", "revision", "revision since checkpoint", "new"])(
  "R16-F02 negotiates bounded open-edge push and pull for %s", async kind => {
    vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "global");
    vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "bounded");
    const { kv, call } = fixture("peer");
    const revision = kind.startsWith("revision");
    const since = kind === "revision since checkpoint" ? "2026-03-01" : undefined;
    const row = { id: "e", type: "uses" as const, sourceNodeId: "same", targetNodeId: "b", weight: 1, isLatest: true,
      createdAt: "2026-01-01", sourceObservationIds: ["original"],
      tvalidEnd: kind === "finite end" ? "2026-03-10" : undefined };
    await persistGraphDelta(kv, [], [row]);
    if (revision) await persistGraphDelta(kv, [], [{ ...row, sourceObservationIds: ["fresh"] }]);
    const pull = (graphSync?: string) => call("api::mesh-export", {
      headers: { authorization: "Bearer peer" }, query_params: { collections: "graph:edges", since, graphSync },
    });
    const legacy = kind === "new";
    expect.soft(await pull()).toMatchObject({ status_code: legacy ? 200 : 409 });
    const exported = await pull("v2") as { status_code: number; body: { graphEdges: GraphEdge[] } };
    expect(exported.status_code).toBe(200);
    const [edge] = exported.body.graphEdges;
    expect(edge.validityBound).toBeUndefined();
    expect(edge.evidenceUpdatedAt).toBeUndefined();
    expect(edge.sourceObservationIds).toEqual(revision ? ["original", "fresh"] : ["original"]);
    if (revision) expect(Date.parse(edge.updatedAt!)).toBeGreaterThan(Date.parse(edge.createdAt));
    await kv.set(KV.mesh, "peer", { id: "peer", url: "https://8.8.8.8", sharedScopes: ["graph:edges"], lastSyncAt: since });
    const request = vi.fn(async (url: string) => Response.json(url.includes("capabilities") ? {} : { accepted: 1 }));
    vi.stubGlobal("fetch", request);
    try {
      const push = () => call("mem::mesh-sync", { peerId: "peer", direction: "push" });
      const result = await push();
      expect(request).toHaveBeenCalledTimes(1);
      if (!legacy) {
        expect.soft(result).toMatchObject({ results: [{ errors: [expect.stringMatching(/upgrade.*v2/i)] }] });
        expect.soft(request.mock.calls[0][0]).toContain("capabilities=1&limit=1");
        expect.soft((await kv.get<{ lastSyncAt?: string }>(KV.mesh, "peer"))?.lastSyncAt).toBe(since);
        request.mockResolvedValueOnce(Response.json({ graphSync: "v2" }));
        expect(await push()).toMatchObject({ results: [{ errors: [], pushed: 1 }] });
      } else expect(result).toMatchObject({ results: [{ errors: [], pushed: 1 }] });
      expect(request).toHaveBeenLastCalledWith(expect.stringContaining("mesh/receive"), expect.objectContaining({ method: "POST" }));
      expect((await kv.get<{ lastSyncAt?: string }>(KV.mesh, "peer"))?.lastSyncAt).not.toBe(since);
    } finally { vi.unstubAllGlobals(); }
  },
);

it("R16-F02 requires v2 for dependencies created at or before the checkpoint", () => {
  const row = { id: "e", type: "uses" as const, sourceNodeId: "same", targetNodeId: "b", weight: 1,
    createdAt: "2026-01-01", sourceObservationIds: [] };
  const created = Date.parse(row.createdAt);
  expect(requiresGraphSyncV2([], [row], created - 1)).toBe(false);
  expect(requiresGraphSyncV2([], [row], created)).toBe(true);
  expect(requiresGraphSyncV2([], [row], created + 1)).toBe(true);
});

it.each(["closed", "closedAt", "bound", "legacy", "edgeEvidence", "nodeEvidence"])(
  "R15-F03 blocks legacy global bounded exports and pushes for %s", async kind => {
    const { kv, call } = fixture("peer");
    const stamp = "2026-03-01";
    const row = { id: "e", type: "uses" as const, sourceNodeId: "same", targetNodeId: "b", weight: 1,
      createdAt: stamp, sourceObservationIds: [], isLatest: kind !== "closed" && kind !== "legacy",
      closedAt: kind === "closedAt" ? stamp : undefined,
      validityBound: kind === "bound" ? stamp : undefined,
      legacyClosureOrder: kind === "legacy" ? { createdAt: stamp } : undefined,
      evidenceUpdatedAt: kind === "edgeEvidence" ? stamp : undefined };
    await persistGraphRecords(kv, [{ ...node(), evidenceUpdatedAt: kind === "nodeEvidence" ? stamp : undefined }], [row]);
    const pull = (query_params: object) => call("api::mesh-export", { headers: { authorization: "Bearer peer" }, query_params });
    for (const params of [{}, { limit: "1" }]) expect.soft(await pull(params)).toMatchObject({ status_code: 409 });
    expect(await pull({ graphSync: "v2" })).toMatchObject({ status_code: 200 });
    expect(await pull({ collections: "memories" })).toMatchObject({ status_code: 200 });
    const lastSyncAt = "2025-12-01";
    await kv.set(KV.mesh, "peer", { id: "peer", url: "https://8.8.8.8", sharedScopes: ["graph:nodes", "graph:edges"], lastSyncAt });
    const request = vi.fn(async () => Response.json({ graphProtocol: "global", provenance: "bounded" }));
    vi.stubGlobal("fetch", request);
    try {
      expect.soft(await call("mem::mesh-sync", { peerId: "peer", direction: "push" })).toMatchObject({
        results: [{ errors: [expect.stringMatching(/upgrade.*v2/i)] }],
      });
      expect(request).toHaveBeenCalledTimes(1);
      expect.soft(request).toHaveBeenCalledWith(expect.stringContaining("capabilities=1&limit=1"), expect.not.objectContaining({ method: "POST" }));
      expect(await kv.get(KV.mesh, "peer")).toMatchObject({ lastSyncAt });
    } finally { vi.unstubAllGlobals(); }
  },
);

it.each(["push", "pull"])("R26 backfills omitted graph scopes on %s without rewinding memories", async direction => {
  const local = fixture("peer"), remote = fixture("peer");
  const [source, target] = direction === "push" ? [local, remote] : [remote, local];
  const edge = { id: "e", type: "uses" as const, sourceNodeId: "same", targetNodeId: "b", weight: 1,
    createdAt: "2026-02-01", updatedAt: "2026-03-01", sourceObservationIds: [] };
  await persistGraphRecords(target.kv, [], [edge]);
  await persistGraphRecords(source.kv, [], [{ ...edge, isLatest: false, closedAt: "2026-03-05", supersededBy: "next" }]);
  await source.kv.set(KV.memories, "early", { id: "early", title: "remember", content: "example",
    files: [], concepts: [], createdAt: "2026-03-04", updatedAt: "2026-03-05" });
  const lastSyncAt = "2026-03-03";
  await local.kv.set(KV.mesh, "peer", { id: "peer", url: "https://8.8.8.8", sharedScopes: ["memories", "graph:edges"], lastSyncAt });
  vi.stubGlobal("fetch", async (url: string, init: RequestInit) => {
    if (init.method === "POST") return Response.json(await remote.call("mem::mesh-receive", JSON.parse(String(init.body))));
    const query_params = Object.fromEntries(new URL(url).searchParams);
    const result = await remote.call("api::mesh-export", { headers: { authorization: "Bearer peer" }, query_params }) as { body: object; status_code: number };
    return Response.json(result.body, { status: result.status_code });
  });
  const sync = (scopes?: string[]) => local.call("mem::mesh-sync", { peerId: "peer", direction, scopes });
  try {
    expect(await sync(["memories"])).toMatchObject({ results: [{ errors: [] }] });
    expect(await target.kv.get(KV.memories, "early")).not.toBeNull();
    expect(await local.kv.get(KV.mesh, "peer")).not.toMatchObject({ lastSyncAt });
    await target.kv.delete(KV.memories, "early");
    expect(await sync(["graph:nodes"])).toMatchObject({ results: [{ errors: [] }] });
    expect(await sync()).toMatchObject({ results: [{ errors: [] }] });
    expect(await target.kv.get(KV.graphEdges, "e")).toMatchObject({ isLatest: false, supersededBy: "next" });
    expect(await target.kv.get(KV.memories, "early")).toBeNull();
  } finally {
    vi.unstubAllGlobals();
    (await import("../src/functions/search.js")).getSearchIndex().remove("early");
  }
});

it.each([["node","push"],["node","pull"],["edge","push"],["edge","pull"]])(
  "negotiates citation revisions independently of graphSync v2 for %s corrections (%s)", async (kind,direction) => {
  const { digest } = await import("../src/state/graph-provenance.js");
  const source = fixture("peer"), target = fixture("peer");
  const before = { sourceObservationIds: ["removed","kept"], updatedAt:"2026-02-01" };
  const correction = { sourceObservationIds:["kept"], sourceRevisions:{[digest("removed")]:1}, evidenceUpdatedAt:"2026-03-06" };
  const edge = { id:"e", type:"uses" as const, sourceNodeId:"same", targetNodeId:"b", weight:1, createdAt:"2026-01-01" };
  for (const {kv} of [source,target]) {
    const revision = kv === source.kv ? correction : {};
    await persistGraphRecords(kv, kind === "node" ? [{...node(),...before,...revision}] : [],
      kind === "edge" ? [{...edge,...before,...revision}] : []);
  }
  const lastSyncAt = "2026-03-01T00:00:00Z";
  const headers = { authorization:"Bearer peer" };
  const params = { graphSync:"v2", since:lastSyncAt, collections:"graph:"+kind+"s" };
  const exported = (query_params: object) => source.call("api::mesh-export",{headers,query_params});
  expect.soft(await exported(params)).toMatchObject({status_code:409});
  expect.soft(await exported({...params,limit:"1"})).toMatchObject({status_code:409});
  expect(await exported({collections:"memories"})).toMatchObject({status_code:200});
  const peer = {id:"peer",url:"https://8.8.8.8",sharedScopes:[params.collections],lastSyncAt};
  await source.kv.set(KV.mesh,"peer",peer);
  const legacy = vi.fn(async () => Response.json({ graphSync:"v2", provenance:"bounded", accepted:0 }));
  vi.stubGlobal("fetch",legacy);
  try {
    const pushed = await source.call("mem::mesh-sync",{peerId:"peer",direction:"push"});
    expect.soft(pushed).toMatchObject({results:[{errors:[expect.stringMatching(/upgrade.*revision/i)]}]});
    expect.soft(legacy).toHaveBeenCalledTimes(1);
    expect.soft(await source.kv.get(KV.mesh,"peer")).toMatchObject({lastSyncAt});
    expect(await exported({capabilities:"1"})).toMatchObject({body:{graphSourceRevisions:"v1"}});
    await target.kv.set(KV.mesh,"peer",peer);
    const readTarget = () => target.kv.get(kind==="node" ? KV.graphNodes : KV.graphEdges, kind==="node" ? "same" : "e");
    expect(await readTarget()).toMatchObject(before);
    const [local,remote] = direction==="pull" ? [target,source] : [source,target];
    vi.stubGlobal("fetch",async (url:string,init:RequestInit)=>{
      if (init.method==="POST") return Response.json(await remote.call("mem::mesh-receive", JSON.parse(String(init.body))));
      const query_params = Object.fromEntries(new URL(url).searchParams);
      const r = await remote.call("api::mesh-export",{headers,query_params}) as {body:object;status_code:number};
      return Response.json(r.body,{status:r.status_code});
    });
    expect(await local.call("mem::mesh-sync",{peerId:"peer",direction})).toMatchObject({results:[{errors:[]}]});
    expect(await readTarget()).toMatchObject({sourceObservationIds:["kept"],sourceRevisions:correction.sourceRevisions});
    expect(await local.kv.get(KV.mesh,"peer")).not.toMatchObject({lastSyncAt});
  } finally { vi.unstubAllGlobals(); }
});

it.each(["push", "pull"])("R15-F03 negotiates v2 global bounded %s between current peers", async direction => {
  const local = fixture("peer"), remote = fixture("peer");
  const [source, target] = direction === "push" ? [local, remote] : [remote, local];
  const row = { id: "e", type: "uses" as const, sourceNodeId: "same", targetNodeId: "b", weight: 1,
    createdAt: "2026-02-01", updatedAt: "2026-03-01", sourceObservationIds: [] };
  await persistGraphRecords(target.kv, [], [row]);
  await persistGraphRecords(source.kv, [], [{ ...row, isLatest: false, closedAt: "2026-03-05", supersededBy: "e2" }]);
  const lastSyncAt = "2026-03-03";
  await local.kv.set(KV.mesh, "peer", { id: "peer", url: "https://8.8.8.8", sharedScopes: ["graph:edges"], lastSyncAt });
  const request = vi.fn(async (url: string, init: RequestInit) => {
    if (init.method === "POST") return Response.json(await remote.call("mem::mesh-receive", JSON.parse(String(init.body))));
    const query_params = Object.fromEntries(new URL(url).searchParams);
    const result = await remote.call("api::mesh-export", { headers: { authorization: "Bearer peer" }, query_params }) as { body: object; status_code: number };
    return Response.json(result.body, { status: result.status_code });
  });
  vi.stubGlobal("fetch", request);
  try {
    expect(await local.call("mem::mesh-sync", { peerId: "peer", direction })).toMatchObject({ results: [{ errors: [] }] });
    expect(request.mock.calls[0][0]).toContain(direction === "push" ? "capabilities=1" : "graphSync=v2");
    expect(await target.kv.get(KV.graphEdges, "e")).toMatchObject({ isLatest: false, supersededBy: "e2" });
    expect(await local.kv.get(KV.mesh, "peer")).not.toMatchObject({ lastSyncAt });
  } finally { vi.unstubAllGlobals(); }
});

it("never posts scoped rows or advances sync when a legacy receiver lacks project support", async () => {
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const { kv, call } = fixture("peer");
  await persistGraphRecords(kv, [node("p")], []);
  await kv.set(KV.mesh, "peer", { id: "peer", url: "https://8.8.8.8", sharedScopes: ["graph:nodes"] });
  const request = vi.fn(async () => Response.json({ accepted: 1 }));
  vi.stubGlobal("fetch", request);
  try {
    expect(await call("mem::mesh-sync", { peerId: "peer", direction: "push" })).toMatchObject({
      results: [{ errors: [expect.stringMatching(/project/i)] }],
    });
    expect(request).toHaveBeenCalledTimes(1);
    expect(request).toHaveBeenCalledWith(expect.stringContaining("capabilities"), expect.not.objectContaining({ method: "POST" }));
    expect(await kv.get(KV.mesh, "peer")).not.toHaveProperty("lastSyncAt");
    request.mockResolvedValueOnce(Response.json({ graphProtocol: "project-v1" }));
    expect(await call("mem::mesh-sync", { peerId: "peer", direction: "push" })).toMatchObject({
      results: [{ errors: [], pushed: 1 }],
    });
    expect(request).toHaveBeenLastCalledWith(expect.stringContaining("mesh/receive"), expect.objectContaining({ method: "POST" }));
  } finally { vi.unstubAllGlobals(); }
});

it("binds an HTTP project cascade to the superseded revision read by the operator", async () => {
  const { kv, call, trigger } = fixture();
  const run = (body: object) => call("api::cascade-update", { headers: {}, body: { supersededMemoryId: "m", ...body } });
  expect(await run({})).toMatchObject({ status_code: 200 }); // existing global clients
  trigger.mockClear();
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const memory = { id: "m", project: "p", createdAt: "2026-01-01", updatedAt: "2026-01-02", version: 1,
    isLatest: false, sourceObservationIds: ["a"] };
  await kv.set(KV.memories, "m", memory);
  for (const bad of [undefined, "", 7, ["x"], "z".repeat(64)]) {
    expect(await run({ expectedRevision: bad })).toMatchObject({ status_code: 400 });
  }
  expect(trigger).not.toHaveBeenCalled();
  const detail = await call("api::memory-by-id", { headers: {}, path_params: { id: "m" } }) as { body: { cascadeRevision: string } };
  const expectedRevision = detail.body.cascadeRevision;
  expect(expectedRevision).toMatch(/^[a-f0-9]{64}$/);
  await kv.set(KV.memories, "m", { ...memory, project: "q" });
  expect(await run({ expectedRevision, replay: true })).toMatchObject({ status_code: 200 });
  const payload = { supersededMemoryId: "m", expectedRevision };
  expect(trigger).toHaveBeenCalledWith({ function_id: "mem::cascade-update", payload });
  expect(await call("mem::cascade-update", payload)).toMatchObject({ skipped: true, retryable: false });
  await kv.set(KV.memories, "m", memory);
  await persistGraphRecords(kv, [{ ...node("p"), sourceObservationIds: ["a"] }], []);
  expect(await call("mem::cascade-update", payload)).toMatchObject({ flagged: { nodes: 1 } });
});

it("does not flag live evidence if the memory changes while discovering cascade targets", async () => {
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const { kv, call, intercept } = fixture();
  const old = { id: "m", project: "p", createdAt: "2026-01-01", updatedAt: "2026-03-01", version: 1,
    isLatest: false, sourceObservationIds: ["x"] };
  const { cascadeRevision } = await import("../src/state/memory-utils.js");
  await kv.set(KV.memories, old.id, old);
  await persistGraphRecords(kv, [{ ...node("p"), sourceObservationIds: ["x"] }], []);
  let changed = false;
  intercept(async (fn, p) => {
    if (!changed && fn === "state::get" && p.scope === KV.graphControl && p.key.startsWith("cascade:")) {
      changed = true;
      await kv.set(KV.memories, old.id, { ...old, version: 2, isLatest: true });
    }
  });
  const result = await call("mem::cascade-update", { supersededMemoryId: old.id, expectedRevision: cascadeRevision(old) });
  expect(changed).toBe(true);
  expect((await (await projectGraph(kv, "p")).get<GraphNode>(KV.graphNodes, "same"))?.stale).not.toBe(true);
  expect(result).toMatchObject({ retryable: false });
});

it.each(["global", "project"])("restarts only the same superseded revision at offset zero after %s replacement", async scope => {
  const { kv, call, intercept } = fixture();
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", scope);
  const old = { id: "m", project: "p", createdAt: "2026-01-01", updatedAt: "2026-01-02", version: 1,
    isLatest: false, sourceObservationIds: ["first", "second"] };
  await kv.set(KV.memories, "m", old);
  const run = (replay: boolean) => call("mem::cascade-update", { supersededMemoryId: "m", replay });
  expect(await run(false)).toMatchObject({ graphDeferred: true, progressSaved: true });
  const key = (await kv.listKeys(KV.graphControl)).find(k => k.startsWith("cascade:"))!;
  const cp = (await kv.get<import("../src/types.js").GraphCascadeProgress>(KV.graphControl, key))!;
  await kv.set(KV.graphControl, key, { ...cp, offset: 1 });
  await persistGraphRecords(kv, [{ ...node("p"), sourceObservationIds: ["first"] }], [], {
    replace: true, ...(scope === "project" ? { graphScope: "project" } : {}),
  });
  const partition = await projectGraph(kv, "p");
  for (const replacement of [{ ...old, version: 2 }, { ...old, isLatest: true }, { ...old, project: "q" }]) {
    await kv.set(KV.memories, "m", replacement);
    expect(await run(true)).toMatchObject({ retryable: false, graphDeferred: true });
    expect((await partition.get<GraphNode>(KV.graphNodes, "same"))?.stale).not.toBe(true);
  }
  await kv.set(KV.memories, "m", old);
  let fail = true;
  intercept(async (fn, p) => {
    if (fail && fn === "state::get" && p.scope === KV.graphControl && p.key === key) {
      fail = false;
      throw Error("busy");
    }
  });
  expect(await run(true)).toMatchObject({ retryable: true, graphDeferred: true, progressSaved: true });
  expect(await run(true)).toMatchObject({ graphDeferred: false, flagged: { nodes: 1 } });
  expect(await kv.get(KV.graphControl, key)).toBeNull();
  expect(await run(true)).toMatchObject({ retryable: false });
});

it("R26 admits a fresh invalidation even when replacement wins the initial checkpoint read", async () => {
  const { kv, call, intercept } = fixture();
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const memory = { id: "m", project: "p", createdAt: "2026-01-01", updatedAt: "2026-01-02", version: 1, isLatest: false, sourceObservationIds: ["obs"] };
  const row = { ...node("p"), sourceObservationIds: ["obs"] };
  const { cascadeRevision } = await import("../src/state/memory-utils.js");
  await kv.set(KV.memories, "m", memory);
  const staged = await prepareGraphGeneration(kv, fresh =>
    persistGraphRecords(fresh, [row], [], { graphScope: "project" }));
  let published = false;
  intercept(async (fn, p) => {
    if (!published && fn === "state::get" && p.scope === KV.graphControl && p.key.startsWith("cascade:")) {
      published = true;
      await staged.publish();
    }
  });
  try {
    await call("mem::cascade-update", { supersededMemoryId: "m", expectedRevision: cascadeRevision(memory) });
    expect(published).toBe(true);
    const active = await projectGraph(kv, "p");
    expect(await active.get(KV.graphNodes, row.id)).toMatchObject({ stale: true });
    expect((await kv.listKeys(KV.graphControl)).filter(k => k.startsWith("cascade:"))).toEqual([]);
  } finally { intercept(); await staged.discard(); }
});

it.each([1, 66])("R26 retains the first invalidation on replacement after a batch of %i sources", async count => {
  const { kv, call, intercept } = fixture();
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const obs = Array.from({ length: count }, (_, i) => "obs-" + i);
  const memory = { id: "m", project: "p", createdAt: "2026-01-01", updatedAt: "2026-01-02", version: 1, isLatest: false, sourceObservationIds: obs };
  const row = { ...node("p"), sourceObservationIds: [obs[0]] };
  const { cascadeRevision } = await import("../src/state/memory-utils.js");
  await kv.set(KV.memories, "m", memory);
  await persistGraphRecords(kv, [row], []);
  const staged = await prepareGraphGeneration(kv, fresh =>
    persistGraphRecords(fresh, [row], [], { graphScope: "project" }));
  let published = false;
  intercept(async (fn, p) => {
    if (!published && fn === "state::set" && p.scope.startsWith(KV.graphNodes) && p.key === row.id) {
      published = true;
      await staged.publish();
    }
  });
  try {
    const result = await call("mem::cascade-update", { supersededMemoryId: "m", expectedRevision: cascadeRevision(memory) });
    expect(published).toBe(true);
    expect.soft(result).toMatchObject({ graphDeferred: true, retryable: true, progressSaved: false });
    const keys = (await kv.listKeys(KV.graphControl)).filter(k => k.startsWith("cascade:"));
    expect(keys).toHaveLength(1);
    expect(await kv.get(KV.graphControl, keys[0])).toMatchObject({ offset: 0, expectedRevision: cascadeRevision(memory) });
    const active = await projectGraph(kv, "p");
    expect(await active.get(KV.graphNodes, row.id)).not.toMatchObject({ stale: true });
    expect(await call("mem::cascade-update", { supersededMemoryId: "m", replay: true }))
      .toMatchObject({ graphDeferred: false, flagged: { nodes: 1 } });
    expect(await active.get(KV.graphNodes, row.id)).toMatchObject({ stale: true });
    expect(await kv.get(KV.graphControl, keys[0])).toBeNull();
  } finally { intercept(); await staged.discard(); }
});

it.each(["list", "delete"])("R26 retries a failed staging cleanup (%s) without permitting publication", async fault => {
  const { kv, intercept } = fixture();
  const staged = await prepareGraphGeneration(kv, async fresh => {
    await fresh.set(KV.graphNodes, "same", node());
    return fresh;
  });
  let failed = false;
  intercept(async (fn, p) => {
    if (!failed && p.scope?.startsWith(KV.graphNodes) && (fault === "list" ? fn.includes("list") : fn === "state::delete")) {
      failed = true;
      throw Error("cleanup unavailable");
    }
  });
  await expect(staged.discard()).rejects.toThrow("cleanup unavailable");
  intercept();
  expect(await staged.publish()).toBe(false);
  await staged.discard();
  expect(await staged.result.listKeys(KV.graphNodes)).toEqual([]);
  expect(await kv.get(KV.graphControl, "generation")).toBeNull();
});

it.each(["publish", "discard"])("retains deferred invalidation during project staging until %s", async finish => {
  const { kv, call } = fixture();
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const run = (replay = true) => call("mem::cascade-update", { supersededMemoryId: "m", replay });
  const memory = { id: "m", project: "p", version: 1, isLatest: false, sourceObservationIds: ["obs"] };
  const row = { ...node("p"), sourceObservationIds: ["obs"] };
  await kv.set(KV.memories, "m", memory);
  expect(await run(false)).toMatchObject({ graphDeferred: true, progressSaved: true });
  await persistGraphRecords(kv, [row], []);
  const live = await projectGraph(kv, "p");
  const staged = await prepareGraphGeneration(kv, fresh =>
    persistGraphRecords(fresh, [row], [], { graphScope: "project" }));
  try {
    expect(await run()).toMatchObject({ flagged: { nodes: 1 }, graphDeferred: true, progressSaved: true });
    expect(await live.get(KV.graphNodes, row.id)).toMatchObject({ stale: true });
    if (finish === "publish") expect(await staged.publish()).toBe(true);
  } finally {
    await staged.discard();
  }
  const current = await projectGraph(kv, "p");
  if (finish === "publish") expect(await current.get(KV.graphNodes, row.id)).not.toMatchObject({ stale: true });
  expect(await run()).toMatchObject({ graphDeferred: false, flagged: { nodes: finish === "publish" ? 1 : 0 } });
  expect(await current.get(KV.graphNodes, row.id)).toMatchObject({ stale: true });
  expect((await kv.listKeys(KV.graphControl)).filter(key => key.startsWith("cascade:"))).toEqual([]);
});

it.each([0, 2])("expires a pre-reset global cascade even after %i graph replacements", async replacements => {
  const { kv, call, sdk } = fixture();
  registerGraphFunction(sdk as never, kv, { name: "noop" } as never);
  const run = (replay: boolean) => call("mem::cascade-update", { supersededMemoryId: "m", replay });
  await kv.set(KV.memories, "m", { id: "m", version: 1, isLatest: false, sourceObservationIds: ["obs"] });
  expect(await run(false)).toMatchObject({ graphDeferred: true, progressSaved: true });
  expect(await call("mem::graph-reset", {})).toMatchObject({ success: true });
  const row = { ...node(), sourceObservationIds: ["obs"] };
  await persistGraphRecords(kv, [row], []);
  for (let i = 0; i < replacements; i++) await persistGraphRecords(kv, [row], [], { replace: true });
  expect(await run(true)).toMatchObject({ retryable: false, graphDeferred: true });
  expect(await kv.get(KV.graphNodes, row.id)).not.toMatchObject({ stale: true });
  expect(await run(false)).toMatchObject({ flagged: { nodes: 1 } });
});

it.each(["global", "project"])("keeps post-reset %s work across consecutive replacements", async scope => {
  const { kv, call, sdk, intercept } = fixture();
  registerGraphFunction(sdk as never, kv, { name: "noop" } as never);
  expect(await call("mem::graph-reset", {})).toMatchObject({ success: true });
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", scope);
  const row = { ...node("p"), sourceObservationIds: ["obs"] };
  await kv.set(KV.memories, "m", { id: "m", project: "p", version: 1, isLatest: false, sourceObservationIds: ["obs"] });
  await persistGraphRecords(kv, [row], []);
  intercept(async (fn, p) => {
    if (fn === "state::get" && p.scope.startsWith(KV.graphRetrievalControl + ":generation:")) throw Error("offline");
  });
  expect(await call("mem::cascade-update", { supersededMemoryId: "m" })).toMatchObject({
    graphDeferred: true, progressSaved: true,
  });
  intercept();
  const previous = await kv.get<string>(KV.graphControl, "generation");
  const progress = (await kv.listKeys(KV.graphControl)).find(k => k.startsWith("cascade:"))!;
  const saved = await kv.get(KV.graphControl, progress);
  for (let i = 0; i < 2; i++) await persistGraphRecords(kv, [row], [], {
    replace: true, ...(scope === "project" ? { graphScope: "project" } : {}),
  });
  intercept(async (fn, p) => {
    if (fn === "state::get" && p.scope === KV.graphControl && p.key === "cascade-reset:" + previous) {
      throw Error("original reset marker offline");
    }
  });
  expect(await call("mem::cascade-update", { supersededMemoryId: "m", replay: true }))
    .toMatchObject({ success: false, retryable: true, graphDeferred: true, progressSaved: true });
  expect(await kv.get(KV.graphControl, progress)).toEqual(saved);
  intercept();
  expect(await call("mem::cascade-update", { supersededMemoryId: "m", replay: true }))
    .toMatchObject({ flagged: { nodes: 1 }, graphDeferred: false });
});

it.each(["project", "global"])("does not lose automatic %s invalidations when reset metadata is offline", async scope => {
  const { kv, call, sdk, intercept } = fixture();
  registerGraphFunction(sdk as never, kv, { name: "noop" } as never);
  expect(await call("mem::graph-reset", {})).toMatchObject({ success: true });
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", scope);
  const row = { ...node("p"), sourceObservationIds: ["obs"] };
  await persistGraphRecords(kv, [row], []);
  const memory = { id: "m", project: "p", createdAt: "2026-01-01", updatedAt: "2026-02-01",
    version: 1, isLatest: false, sourceObservationIds: ["obs"] };
  await kv.set(KV.memories, "m", memory);
  const { cascadeRevision } = await import("../src/state/memory-utils.js");
  const request = { supersededMemoryId: "m", expectedRevision: cascadeRevision(memory) };
  let indexOffline = true;
  intercept(async (fn, p) => {
    if (fn !== "state::get") return;
    if (p.scope === KV.graphControl && p.key.startsWith("cascade-reset:")) throw Error("control offline");
    if (indexOffline && p.scope.startsWith(KV.graphRetrievalControl + ":generation:")) throw Error("index offline");
  });
  // Automatic callers do not receive a retry response. Recovery must find the obligation.
  await call("mem::cascade-update", request);
  const key = (await kv.listKeys(KV.graphControl)).find(k => k.startsWith("cascade:"));
  expect(key).toBeDefined();
  expect(await kv.get(KV.graphControl, key!)).toMatchObject({ ...request, offset: 0 });
  indexOffline = false;
  await call("mem::cascade-update", { supersededMemoryId: "m", replay: true });
  expect(await (await projectGraph(kv, "p")).get(KV.graphNodes, row.id)).toMatchObject({ stale: true });
  expect(await kv.get(KV.graphControl, key!)).toBeNull();
});

it("preserves the checkpoint on reset-control read failures and discards unpublished reset markers", async () => {
  const { kv, call, sdk, intercept } = fixture();
  registerGraphFunction(sdk as never, kv, { name: "noop" } as never);
  await kv.set(KV.memories, "m", { id: "m", version: 1, isLatest: false, sourceObservationIds: ["obs"] });
  const run = (replay: boolean) => call("mem::cascade-update", { supersededMemoryId: "m", replay });
  expect(await run(false)).toMatchObject({ graphDeferred: true });
  const key = (await kv.listKeys(KV.graphControl)).find(k => k.startsWith("cascade:"))!;
  const cp = await kv.get(KV.graphControl, key);
  expect(await call("mem::graph-reset", {})).toMatchObject({ success: true });
  const before = (await kv.listKeys(KV.graphControl)).sort();
  await expect(prepareGraphGeneration(kv, async () => { throw Error("abort stage"); })).rejects.toThrow("abort stage");
  expect((await kv.listKeys(KV.graphControl)).sort()).toEqual(before);
  intercept(async (fn, p) => {
    if (fn === "state::get" && p.scope === KV.graphControl && p.key.startsWith("cascade-reset:")) throw Error("offline");
  });
  expect(await run(true)).toMatchObject({ success: false, retryable: true, graphDeferred: true });
  intercept();
  expect(await kv.get(KV.graphControl, key)).toEqual(cp);
  expect(await run(true)).toMatchObject({ retryable: false });
  expect(await run(false)).toMatchObject({ graphDeferred: false });
});

it.each(["once","offline","after-purge","existing"])("recovers a queued cascade with an unreadable project marker (%s)",async phase=>{
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE","project");
  const {kv,sdk,intercept,call}=fixture();
  registerGraphFunction(sdk as never,kv,{name:"noop"} as never);
  const {cascadeRevision}=await import("../src/state/memory-utils.js");
  const {createHash}=await import("node:crypto");
  const memory={id:"m",project:"p",version:1,isLatest:false,sourceObservationIds:["obs"],createdAt:"2026-01-01",updatedAt:"2026-01-01"};
  const key="cascade:"+createHash("sha256").update("m").digest("hex");
  const request={supersededMemoryId:"m",expectedRevision:cascadeRevision(memory),expectedProjectEpoch:"initial"};
  await kv.set(KV.memories,"m",memory);
  if (phase==="after-purge") {
    const purge={operation:"purge-project",project:"p"};
    const {fingerprint}=await call("mem::graph-edit",purge) as {fingerprint:string};
    expect(await call("mem::graph-edit",{...purge,fingerprint,dryRun:false,requestId:"drop"})).toMatchObject({success:true});
  }
  const newer={schema:1,offset:42,sourceFingerprint:"other"};
  if (phase==="existing") await kv.set(KV.graphControl,key,newer);
  await persistGraphRecords(kv,[{...node("p"),sourceObservationIds:["obs"]}],[]);
  intercept(async(fn,p)=>{
    if (fn==="state::get" && p.scope===KV.graphControl && p.key.startsWith("cascade-project:")) {
      if (phase==="once") intercept();
      throw Error("marker offline");
    }
  });
  const first=await call("mem::cascade-update",request);
  intercept();
  const live=await projectGraph(kv,"p");
  if (phase==="once") {
    expect(first).toMatchObject({flagged:{nodes:1}});
    return;
  }
  expect(first).toMatchObject({success:false,graphDeferred:true,retryable:true});
  expect(await live.get(KV.graphNodes,"same")).not.toMatchObject({stale:true});
  if (phase==="existing") {
    expect(await kv.get(KV.graphControl,key)).toEqual(newer);
    return;
  }
  expect(await kv.get(KV.graphControl,key)).toMatchObject({projectEpoch:"initial",offset:0});
  const replay=await call("mem::cascade-update",{supersededMemoryId:"m",replay:true});
  if (phase==="after-purge") {
    expect(replay).toMatchObject({retryable:false});
    expect(await live.get(KV.graphNodes,"same")).not.toMatchObject({stale:true});
  } else expect(replay).toMatchObject({flagged:{nodes:1}});
});

it.each([
  {operation:"remember", phase:"retry"},
  {operation:"remember", phase:"queued"}, {operation:"evolve", phase:"queued"},
  {operation:"evolve", phase:"checkpoint"}, {operation:"remember", phase:"interrupted"},
])("fences the first $operation cascade across a project purge ($phase)", async ({operation, phase}) => {
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const { kv, sdk, call, intercept } = fixture();
  const { getSearchIndex } = await import("../src/functions/search.js");
  const { createHash } = await import("node:crypto");
  const queued: object[] = [];
  const producer = { ...sdk, trigger: async ({function_id, payload}: {function_id: string; payload: object}) => {
    if (function_id === "mem::cascade-update") queued.push(payload);
  }};
  registerRememberFunction(producer as never, kv);
  registerRelationsFunction(producer as never, kv);
  registerGraphFunction(sdk as never, kv, {name:"noop"} as never);
  const content = "the deploy pipeline uses blue green rollout with health gates";
  const index = getSearchIndex();
  index.clear();
  try {
    const drop = async (requestId:string) => {
      const request = { operation:"purge-project", project:"p" };
      const {fingerprint} = await call("mem::graph-edit", request) as {fingerprint:string};
      return call("mem::graph-edit", {...request, fingerprint, dryRun:false, requestId});
    };
    if (phase === "interrupted") expect(await drop("first")).toMatchObject({success:true});
    const { memory } = await call("mem::remember", { content, project:"p", sourceObservationIds:["x"] }) as {memory:{id:string}};
    await call("mem::" + operation, operation === "remember"
      ? {content:content + " always", project:"p"} : {memoryId:memory.id, newContent:"updated process"});
    expect(queued).toHaveLength(1);
    const rows = [{ ...node("p"), sourceObservationIds: ["x"] }];
    if (phase === "interrupted") {
      await persistGraphRecords(kv, rows, [], {replace:true, graphScope:"project"});
      intercept(async (fn, p) => {
        if (fn === "state::set" && p.key.startsWith("epoch:")) throw Error("interrupted");
      });
      await expect(drop("drop")).rejects.toThrow("interrupted");
      intercept();
      expect(await call("mem::cascade-update", queued[0])).toMatchObject({flagged:{nodes:1}});
      return;
    }
    const key = "cascade:" + createHash("sha256").update(memory.id).digest("hex");
    const newer = {schema:1, offset:42, sourceFingerprint:"other"};
    const rebuild = async () => {
      expect(await drop("drop")).toMatchObject({success:true});
      await persistGraphRecords(kv, rows, []);
      await kv.set(KV.graphControl, key, newer);
    };
    if (phase === "queued") await rebuild();
    else if (phase === "retry") intercept(async (fn,p) => {
      if (fn !== "state::get" || p.scope !== KV.graphControl || !p.key.startsWith("cascade-project:")) return;
      intercept();
      await rebuild();
      throw Error("transient");
    });
    else intercept(async (fn, p) => {
      if (fn !== "state::get" || p.scope !== KV.graphControl || p.key !== key) return;
      intercept();
      await rebuild();
    });
    expect.soft(await call("mem::cascade-update", queued[0])).toMatchObject({retryable:false});
    const live = await projectGraph(kv,"p");
    expect.soft(await live.get(KV.graphNodes, "same")).not.toMatchObject({stale:true});
    expect(await kv.get(KV.graphControl, key)).toEqual(newer);
  } finally { index.clear(); }
});

it.each(["p", "q", "interrupted"])("retains a cascade checkpoint across two replacements unless its project was purged (%s)", async target => {
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const { kv, sdk, call, intercept } = fixture();
  registerGraphFunction(sdk as never, kv, {name:"noop"} as never);
  await kv.set(KV.memories, "m", {id:"m", project:"p", isLatest:false, version:1, sourceObservationIds:["x"]});
  const run = (replay:boolean) => call("mem::cascade-update", { supersededMemoryId:"m", replay });
  expect(await run(false)).toMatchObject({graphDeferred:true, progressSaved:true});
  const key = (await kv.listKeys(KV.graphControl)).find(key => key.startsWith("cascade:"))!;
  const saved = await kv.get(KV.graphControl, key);
  const replace = () => persistGraphRecords(kv, [{...node("p"), sourceObservationIds:["x"]}], [],
    {replace:true, graphScope:"project"});
  await replace();
  const request = {operation:"purge-project", project:target === "q" ? "q" : "p"};
  const {fingerprint} = await call("mem::graph-edit", request) as {fingerprint:string};
  const drop = () => call("mem::graph-edit", {...request, fingerprint, dryRun:false, requestId:"drop"});
  if (target === "interrupted") {
    intercept(async (fn, p) => {
      if (fn === "state::set" && p.key.startsWith("epoch:")) throw Error("interrupted");
    });
    await expect(drop()).rejects.toThrow("interrupted");
    intercept();
  } else expect(await drop()).toMatchObject({success:true});
  await replace();
  const live = await projectGraph(kv, "p");
  if (target === "p") {
    expect.soft(await run(true)).toMatchObject({retryable:false});
    expect.soft(await live.get(KV.graphNodes, "same")).not.toMatchObject({stale:true});
    expect(await kv.get(KV.graphControl, key)).toEqual(saved);
  } else {
    expect(await run(true)).toMatchObject({flagged:{nodes:1}});
    expect(await kv.get(KV.graphControl, key)).toBeNull();
  }
});

it("R17 C7 skips delayed invalidation when the superseded revision has been replaced", async () => {
  const { kv, call } = fixture();
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const old = { id: "m", project: "p", createdAt: "2026-01-01", updatedAt: "2026-03-01", version: 2, isLatest: false, sourceObservationIds: ["x"] };
  const { cascadeRevision } = await import("../src/state/memory-utils.js");
  const expectedRevision = cascadeRevision(old);
  for (const replacement of [{ ...old, project: "q", isLatest: true }, { ...old, updatedAt: "2026-03-02" }]) {
    await kv.set(KV.memories, "m", replacement);
    await persistGraphRecords(kv, [{ ...node(replacement.project), sourceObservationIds: ["x"] }], []);
    const result = await call("mem::cascade-update", { supersededMemoryId: "m", expectedRevision });
    expect(result).toMatchObject({ skipped: true, retryable: false });
    const part = await projectGraph(kv, replacement.project);
    expect(await part.get(KV.graphNodes, "same")).not.toMatchObject({ stale: true });
  }
});

it("R1 never cascades unscoped memories into dormant global rows", async () => {
  const { kv, call } = fixture();
  await initializeGraphIndex(kv, { status: "ready" });
  await persistGraphRecords(kv, [{ ...node(), sourceObservationIds: ["x"] }], []);
  await kv.set(KV.memories, "old", { id: "old", sourceObservationIds: ["x"] });
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  await call("mem::cascade-update", { supersededMemoryId: "old" });
  expect(await kv.get(KV.graphNodes, "same")).not.toMatchObject({ stale: true });
});

it.each(["query", "compact", "stats"])("R1 rejects missing project before %s dispatch", async route => {
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const { call, trigger } = fixture();
  expect(await call("api::graph-" + route, { headers: {}, body: {}, query_params: {} })).toMatchObject({ status_code: 400 });
  expect(trigger).not.toHaveBeenCalled();
});

it("R1 surfaces invalid posting cursors via MCP", async () => {
  const { call, trigger } = fixture();
  trigger.mockRejectedValueOnce(Error("Invalid or expired graph posting cursor"));
  const result = await call("mcp::tools::call", { headers: {}, body: {
    name: "memory_graph_query", arguments: { sourceKind: "observation", sourceId: "x", sourceCursor: "bad" },
  } });
  expect(JSON.stringify(result)).toContain("posting cursor");
});

it("R1 presents source results with continuation in the graph panel", async () => {
  const { connections } = await import("../src/mcp/app/connections.js");
  const page = connections.memory_graph_query({ sourceIds: ["x"], sourceOwners: [{ kind: "node", id: "n" }], sourceCursor: "abc" }, {});
  expect(page.entries).toHaveLength(2);
  expect(page.notice).toContain("abc");
});

it.each(["invalid", "oversized", "protected"])("R1 rejects %s provenance before importing sessions", async variant => {
  const { kv, call } = fixture();
  const exportData = await call("mem::export", {}) as ExportData;
  exportData.sessions.push({ id: "new", project: "p", cwd: "/", startedAt: "2026-01-01", status: "completed", observationCount: 0 });
  exportData.graphNodes = [node()];
  if (variant === "protected") {
    vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "all");
    await persistGraphRecords(kv, [{ ...node(), sourceObservationIds: ["x"] }], []);
    vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "bounded");
  } else if (variant === "invalid") {
    vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "all");
    Object.assign(exportData.graphNodes[0]!, { sourceObservationIds: "obs_1" });
  } else {
    const source = fixture();
    vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "all");
    await persistGraphRecords(source.kv, [{ ...node(), sourceObservationIds: Array.from({ length: 33 }, (_, i) => String(i)) }], []);
    const backup = await source.call("mem::export", {}) as ExportData;
    expect(backup.graphProvenance).toBe("all");
    Object.assign(exportData, backup, { sessions: exportData.sessions });
    vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "bounded");
  }
  const result = await call("mem::import", { exportData, strategy: "merge" });
  expect(await kv.get(KV.sessions, "new")).toBeNull();
  expect(result).toMatchObject({ success: false });
});

it("R1 refuses project edges whose incoming endpoint cannot pass LWW", async () => {
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const { call } = fixture();
  await expect(call("mem::mesh-receive", { graphScope: "project", graphNodes: [{ ...node("p"), createdAt: "bad" }],
    graphEdges: [{ id: "e", project: "p", type: "uses", sourceNodeId: "same", targetNodeId: "same", createdAt: "2026-01-02" }],
  })).rejects.toThrow(/endpoint|timestamp/i);
});

it("R1 exports a restorable edge page with its older sibling endpoint", async () => {
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const { kv, call } = fixture();
  await persistGraphRecords(kv, [node("p"), { ...node("p"), id: "b" }], [{
    id: "edge", project: "p", sourceNodeId: "same", targetNodeId: "b", weight: 1,
    type: "uses", sourceObservationIds: [], createdAt: "2026-03-01",
  }]);
  const exportData = await call("mem::export", { collectionLimit: 1 }) as ExportData;
  expect(await fixture().call("mem::import", { exportData, strategy: "merge" })).toMatchObject({ success: true });
});

it("R1 requires a full-history peer before exporting long global evidence", async () => {
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "all");
  const { kv, call } = fixture("peer");
  await persistGraphRecords(kv, [{ ...node(), sourceObservationIds: Array.from({ length: 33 }, (_, i) => String(i)) }], []);
  const pull = (query_params: object) => call("api::mesh-export", { headers: { authorization: "Bearer peer" }, query_params });
  expect(await pull({})).toMatchObject({ status_code: 409 });
  const result = await pull({ provenance: "all" }) as { body: unknown };
  expect(result).toMatchObject({ status_code: 200, body: { graphProvenance: "all" } });
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "bounded");
  await expect(fixture().call("mem::mesh-receive", result.body)).rejects.toThrow(/provenance/i);
});

it.each(["global", "project"])("R2 skips protected %s duplicates while importing a new bounded row", async scope => {
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", scope);
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "all");
  const { kv, call } = fixture();
  const project = scope === "project" ? "p" : undefined;
  const ids = Array.from({ length: 129 }, (_, i) => String(i));
  await persistGraphRecords(kv, [{ ...node(project), sourceObservationIds: ids }], []);
  const part = await projectGraph(kv, project);
  const original = await part.get(KV.graphNodes, "same");
  const exportData = await call("mem::export", {}) as ExportData;
  exportData.graphNodes!.push({ ...node(project), id: "fresh", name: "fresh" });
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "bounded");
  expect(await call("mem::import", { exportData, strategy: "skip" })).toMatchObject({ success: true });
  expect(await part.get(KV.graphNodes, "same")).toEqual(original);
  expect(await part.get(KV.graphNodes, "fresh")).toMatchObject({ name: "fresh" });
  exportData.graphNodes!.push({ ...node(project), id: "long", sourceObservationIds: ids });
  expect(await call("mem::import", { exportData, strategy: "skip" })).toMatchObject({ success: false });
  expect(await part.get(KV.graphNodes, "long")).toBeNull();
});

it("R2 accepts an inline duplicate on skip without overwriting its full history", async () => {
  const { kv, call } = fixture();
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "all");
  await persistGraphRecords(kv, [{ ...node(), sourceObservationIds: ["old"] }], []);
  const original = await kv.get(KV.graphNodes, "same");
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "bounded");
  const exportData = await call("mem::export", {}) as ExportData;
  exportData.graphNodes = [node(), { ...node(), id: "fresh", name: "fresh" }];
  expect(await call("mem::import", { exportData, strategy: "skip" })).toMatchObject({ success: true });
  expect(await kv.get(KV.graphNodes, "same")).toEqual(original);
  expect(await kv.get(KV.graphNodes, "fresh")).toMatchObject({ name: "fresh" });
});

it.each(["owner", "reference", "source"].flatMap(variant =>
  ["node", "edge"].flatMap(kind => ["check", "import", "receive", "pull"].map(route => ({ variant, kind, route })))
))("F3 refuses malformed $kind $variant before $route writes", async ({ variant, kind, route }) => {
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "all");
  const { createImporter } = await import("../src/functions/export-import.js");
  const { kv, call } = fixture("peer");
  const exportData = await call("mem::export", {}) as ExportData;
  exportData.sessions.push({ id: "new", project: "p", cwd: "/", startedAt: "2026-01-01", status: "completed", observationCount: 0 });
  const invalid = variant === "owner" ? { id: "한".repeat(342) } :
    variant === "reference" ? { sourceRef: {} } : { sourceObservationIds: ["x".repeat(65536)] };
  if (kind === "node") exportData.graphNodes = [Object.assign(node(), invalid)];
  else exportData.graphEdges = [Object.assign({ id: "e", type: "uses" as const, sourceNodeId: "a", targetNodeId: "b",
    weight: 1, createdAt: "2026-01-01", sourceObservationIds: [] }, invalid)];
  const payload = { ...exportData, actions: [{ id: "a", updatedAt: "2026-01-01" }], memories: [{ id: "m", updatedAt: "2026-01-01", content: "hi" }] };
  if (route === "check" || route === "import") {
    const result = route === "check" ? await createImporter(kv, { checkOnly: true })({ exportData, strategy: "merge" })
      : await call("mem::import", { exportData, strategy: "merge" });
    expect.soft(result, kind + route).toMatchObject({ success: false });
  } else if (route === "receive") {
    await expect(call("mem::mesh-receive", payload)).rejects.toThrow(/owner|source|oversize/i);
  } else {
    await kv.set(KV.mesh, "peer", { id: "peer", url: "https://8.8.8.8", sharedScopes: ["graph:nodes", "graph:edges", "actions", "memories"] });
    vi.stubGlobal("fetch", async () => Response.json(payload));
    try {
      expect(await call("mem::mesh-sync", { peerId: "peer", direction: "pull" })).toMatchObject({
        results: [{ errors: [expect.stringMatching(/owner|source|oversize/i)] }],
      });
      expect(await kv.get(KV.mesh, "peer")).not.toHaveProperty("lastSyncAt");
    } finally { vi.unstubAllGlobals(); }
  }
  for (const scope of [KV.sessions, KV.memories, KV.actions]) expect.soft(await kv.listKeys(scope), kind + route).toEqual([]);
});

it("F5 presents a retry-only evidence response and forwards sourceKind", async () => {
  const { connections } = await import("../src/mcp/app/connections.js");
  const page = connections.memory_graph_query({ partial: true, sourceCursor: "again" }, {});
  expect.soft(page.notice).toContain("Incomplete source lookup");
  expect.soft(page.notice).toContain("again");
  const { readFileSync } = await import("node:fs");
  expect(readFileSync("src/mcp/app/explorer.ts", "utf8")).toMatch(/const keys = \[[^\]]*"sourceKind"/);
});

it.each(["normal", "replay", "matching", "unreadable"])("FIX-4 recovers the correct checkpoint for %s", async scenario => {
  const { createHash } = await import("node:crypto");
  const hash = (text: string) => createHash("sha256").update(text).digest("hex");
  const { kv, call, intercept } = fixture();
  await initializeGraphIndex(kv, { status: "ready" });
  const key = "cascade:" + hash("m");
  const ids = ["first", "second"];
  await kv.set(KV.memories, "m", { id: "m", sourceObservationIds: ids });
  await persistGraphRecords(kv, [{ ...node(), sourceObservationIds: ["first"] }], []);
  const current = { schema: 1, generation: null, sourceFingerprint: hash(JSON.stringify(ids)), supersededMemoryId: "m" };
  const saved = { ...current, offset: 1, generation: scenario === "matching" ? null : "retired" };
  await kv.set(KV.graphControl, key, saved);
  let failures = scenario === "unreadable" ? 2 : 1;
  intercept(async (fn, p) => {
    if (fn === "state::get" && p.scope === KV.graphControl && p.key === key && failures-- > 0) throw Error("busy");
  });
  const invoke = (replay: boolean) => call("mem::cascade-update", { supersededMemoryId: "m", replay });
  expect.soft(await invoke(scenario === "replay")).toMatchObject({ graphDeferred: true, progressSaved: ["normal", "matching"].includes(scenario) });
  if (scenario === "normal") {
    expect.soft(await kv.get(KV.graphControl, key)).toMatchObject({ ...current, offset: 0 });
    expect(await invoke(true)).toMatchObject({ graphDeferred: false, flagged: { nodes: 1 } });
  } else expect(await kv.get(KV.graphControl, key)).toEqual(saved);
});

it.each(["global", "project"].flatMap(scope => [false, true].map(fits => ({ scope, fits }))))
("FIX-5 sizes $scope source pages for the replacement generation, fits=$fits", async ({ scope, fits }) => {
  const { createImporter } = await import("../src/functions/export-import.js");
  const { kv, call } = fixture();
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE", "all");
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", scope);
  const scoped = scope === "project";
  const data = await call("mem::export", {}) as ExportData;
  const target = scoped ? KV.graphSources + ":generation:project-" + "0".repeat(64) + "-" : KV.graphSources + ":generation:";
  const emptySize = Buffer.byteLength(JSON.stringify({ scope: target + "0".repeat(36),
    key: "0".repeat(64) + ":leaf:" + "0".repeat(64), value: { ids: [""], next: "" } }));
  const sourceId = "x".repeat(65536 - emptySize + (fits ? 0 : 1));
  data.sessions.push({ id: "session", project: "p", cwd: "/", startedAt: "2026-01-01", status: "completed", observationCount: 0 });
  data.graphNodes = [{ ...node(scoped ? "p" : undefined), sourceObservationIds: [sourceId] }];
  if (scoped) data.graphScope = "project";
  const payload = { exportData: data, strategy: "replace" as const };
  // Project replacement is reserved for the snapshot importer.
  const result = await (scoped ? createImporter(kv, {})(payload) : call("mem::import", payload))
    .catch(error => ({ success: false, error: error.message }));
  if (fits) {
    expect(result).toMatchObject({ success: true });
    const dest = await projectGraph(kv, scoped ? "p" : undefined);
    expect(await dest.get(KV.graphNodes, "same")).toMatchObject({ sourceRef: { total: 1 } });
  } else {
    expect(result).toMatchObject({ success: false, error: expect.stringMatching(/oversize_id/) });
    expect(await kv.listKeys(KV.sessions)).toEqual([]);
    expect(await kv.listKeys(KV.memories)).toEqual([]);
  }
});

it("FIX-7 requires a project declaration only for non-empty graph deltas", async () => {
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const { kv, call } = fixture();
  const actions = [{ id: "a", updatedAt: "2026-01-01" }];
  await expect(call("mem::mesh-receive", { graphNodes: [node("p")], actions })).rejects.toThrow(/graphScope/);
  expect(await kv.get(KV.actions, "a")).toBeNull();
  expect((await kv.listKeys(KV.graphControl)).some(key => key.startsWith("partition:"))).toBe(false);
  expect(await call("mem::mesh-receive", { graphNodes: [], graphEdges: [], actions })).toMatchObject({ success: true, accepted: 1 });
  expect(await kv.get(KV.actions, "a")).toMatchObject(actions[0]!);
});

it.each(["missing", "expired", "unavailable"])("R5-2 reports replay recovery for a %s checkpoint", async scenario => {
  const { kv, call, intercept } = fixture();
  await kv.set(KV.memories, "m", { id: "m", sourceObservationIds: ["obs"] });
  let reads = 0;
  intercept(async (fn, p) => {
    if (fn !== "state::get" || p.scope !== KV.graphControl || !p.key.startsWith("cascade:")) return;
    if (++reads === 1) {
      if (scenario === "expired") await kv.set(KV.graphControl, p.key, { schema: 1, generation: "old" });
      throw Error("initial read interrupted");
    }
    if (scenario === "unavailable") throw Error("still unavailable");
  });
  const result = await call("mem::cascade-update", { supersededMemoryId: "m", replay: true });
  expect(result).toMatchObject({ success: false, graphDeferred: true, progressSaved: false,
    retryable: scenario === "unavailable", graphReason: expect.stringMatching(scenario === "unavailable" ? /unavailable/i : /expired/i) });
});

it.each(["deferred", "completed", "empty", "recovery"])("R5-2 keeps the successor checkpoint after a late %s cascade", async scenario => {
  const { kv, call, intercept } = fixture();
  if (scenario === "completed") await initializeGraphIndex(kv, { status: "ready" });
  await kv.set(KV.memories, "m", { id: "m", sourceObservationIds: scenario === "empty" ? [] : ["obs"] });
  const generation = "11111111-1111-1111-1111-111111111111";
  const successor = { schema: 1, generation, sourceFingerprint: "new", offset: 42 };
  let key = "";
  intercept(async (fn, p) => {
    if (key || fn !== "state::get" || p.scope !== KV.graphControl || !p.key.startsWith("cascade:")) return;
    key = p.key;
    await kv.set(KV.graphControl, "generation", generation);
    await kv.set(KV.graphControl, key, successor);
    if (scenario === "recovery") throw Error("interrupted");
  });
  const result = await call("mem::cascade-update", { supersededMemoryId: "m" });
  expect(await kv.get(KV.graphControl, key)).toEqual(successor);
  if (scenario === "deferred" || scenario === "recovery") expect(result).toMatchObject({ graphDeferred: true, progressSaved: false });
});

it("R18 CR1 defers partition lookup faults against the pinned project generation", async () => {
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE", "project");
  const { kv, call, intercept } = fixture();
  await kv.set(KV.memories, "m", { id: "m", project: "p", sourceObservationIds: ["x"] });
  await persistGraphRecords(kv, [{ ...node("p"), sourceObservationIds: ["x"] }], []);
  intercept(async (fn, p) => {
    if (fn === "state::get" && p.scope.startsWith(KV.graphRetrievalControl + ":generation:project-")) throw Error("offline");
  });
  expect(await call("mem::cascade-update", { supersededMemoryId: "m" }))
    .toMatchObject({ graphDeferred: true, progressSaved: true, retryable: true });
  const key = (await kv.listKeys(KV.graphControl)).find(k => k.startsWith("cascade:"))!;
  expect(await kv.get(KV.graphControl, key)).toMatchObject({ generation: expect.stringMatching(/^project-/) });
  intercept();
  expect(await call("mem::cascade-update", { supersededMemoryId: "m", replay: true }))
    .toMatchObject({ flagged: { nodes: 1 } });
});

it.each(["write", "delete"])("R18 CR2 stale cascade cannot %s over a replacement checkpoint", async action => {
  const { kv, call, intercept } = fixture();
  const old = { id: "m", createdAt: "2026-01-01", updatedAt: "2026-01-02", version: 1, isLatest: false, sourceObservationIds: action === "write" ? ["x"] : [] };
  await kv.set(KV.memories, "m", old);
  const replacement = { ...old, version: 2 };
  const { cascadeRevision } = await import("../src/state/memory-utils.js");
  const progress = { schema: 1, expectedRevision: cascadeRevision(replacement), offset: 7, generation: null };
  let key = "";
  intercept(async (fn, p) => {
    if (!key && fn === "state::get" && p.scope === KV.graphControl && p.key.startsWith("cascade:")) {
      key = p.key;
      await kv.set(KV.memories, "m", replacement);
      await kv.set(KV.graphControl, key, progress);
    }
  });
  await call("mem::cascade-update", { supersededMemoryId: "m" });
  expect(key).toBeTruthy();
  expect(await kv.get(KV.graphControl, key)).toEqual(progress);
});

it("R18 D3 projects the earlier UTC end for traversal, as-of and differential queries", async () => {
  const { kv } = fixture();
  const { registerTemporalGraphFunctions } = await import("../src/functions/temporal-graph.js");
  const { createGraphIndexReader } = await import("../src/state/graph-retrieval-index.js");
  const handlers = new Map<string, (data: unknown) => Promise<unknown>>();
  registerTemporalGraphFunctions({ registerFunction: (id: string, fn: (data: unknown) => Promise<unknown>) => handlers.set(id, fn) } as never, kv, {} as never);
  await initializeGraphIndex(kv, { status: "ready" });
  const end = "2026-03-11T01:00:00+09:00";
  const row: GraphEdge = { id: "ab", type: "uses", weight: 1, sourceNodeId: "same", targetNodeId: "b",
    sourceObservationIds: [], createdAt: "2026-01-01", tvalidEnd: end };
  await persistGraphRecords(kv, [node(), { ...node(), id: "b", name: "other" }], [row]);
  await persistGraphRecords(kv, [], [{ ...row, updatedAt: "2026-03-02", tvalidEnd: "2026-03-10T22:00:00Z" }], { mode: "lww" });
  expect.soft(await (await createGraphIndexReader(kv))!.getEdge("ab")).toMatchObject({ tvalidEnd: end });
  const data = { entityName: "original" };
  expect.soft(await handlers.get("mem::temporal-query")!({ ...data, asOf: "2026-03-10T17:00:00Z" })).toMatchObject({ currentEdges: [] });
  expect(await handlers.get("mem::differential-state")!(data)).toMatchObject({ changes: [{ validTo: end }] });
});
