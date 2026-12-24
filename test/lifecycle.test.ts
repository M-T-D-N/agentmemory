import { afterEach, expect, it, vi } from "vitest";
import { mockKV, mockSdk } from "./helpers/mocks.js";
import { KV } from "../src/state/schema.js";
import { registerRememberFunction } from "../src/functions/remember.js";
import { registerObserveFunction } from "../src/functions/observe.js";
import { registerCaptureFunctions } from "../src/functions/capture.js";
import { getSearchIndex } from "../src/functions/search.js";
import { captureEventScope } from "../src/capture/event-record.js";
import { createImporter } from "../src/functions/export-import.js";
import { VERSION } from "../src/version.js";

afterEach(() => {
  vi.unstubAllEnvs();
  getSearchIndex().clear();
});
function setup() {
  vi.stubEnv("AGENTMEMORY_REPLAY_GUARD", "true");
  vi.stubEnv("AGENTMEMORY_CODEX_TURNS", "true");
  const sdk = mockSdk({ looseTrigger: true });
  const kv = mockKV();
  const set = kv.set.bind(kv);
  vi.spyOn(kv, "set").mockImplementation(set);
  const del = kv.delete.bind(kv);
  vi.spyOn(kv, "delete").mockImplementation(del);
  registerRememberFunction(sdk as never, kv as never);
  registerObserveFunction(sdk as never, kv as never, undefined, 5000);
  registerCaptureFunctions(sdk as never, kv as never, { durableAfterMs: 0 });
  const call = (name: string, args: object) => sdk.trigger("mem::" + name, args) as Promise<any>;
  const post = () =>
    call("capture", {
      payload: {
        sessionId: "s",
        project: "p",
        hookType: "prompt_submit",
        timestamp: new Date().toISOString(),
        data: { turn_id: "a", prompt: "lifecyclefixture" },
      },
    });
  return { kv, sdk, call, post };
}
const scope = KV.observations("s");
const session = { id: "s", project: "p", status: "active", observationCount: 1 };
const count = (kv: ReturnType<typeof mockKV>) =>
  vi.mocked(kv.set).mock.calls.length + vi.mocked(kv.delete).mock.calls.length;

it.each(["skip", "merge", "replace"])(
  "rejects %s before unrelated writes after receipt expiry with guard disabled",
  async (strategy) => {
    const { kv, call, post } = setup();
    const { observationId } = await post();
    const row = await kv.get<any>(scope, observationId);
    await kv.set(KV.sessions, "s", session);
    const data = { sessionId: "s", observationIds: [observationId] };
    expect(await call("forget", data)).toMatchObject({ deleted: 1 });
    await kv.delete(captureEventScope(row.captureKey), row.captureKey);
    vi.stubEnv("AGENTMEMORY_REPLAY_GUARD", "false");
    const n = count(kv);
    expect(await post()).toMatchObject({ status: "rejected", retryable: false });
    const result = await createImporter(kv as never)({
      strategy: strategy as "merge",
      exportData: {
        version: VERSION,
        sessions: [session],
        observations: { s: [row] },
        summaries: [],
        memories: [],
      } as never,
    });
    expect(result).toMatchObject({ success: false, error: "replay_blocked" });
    expect(count(kv)).toBe(n);
    expect(await kv.get(scope, observationId)).toBeNull();
  },
);

it("binds the complete plan, including later rows, without writes", async () => {
  const { kv, call } = setup();
  await kv.set(KV.sessions, "s", session);
  const n = count(kv);
  const plan = await call("forget-plan", { sessionId: "s" });
  expect(plan).toMatchObject({ success: true, counts: { sessions: 1, observations: 0 } });
  expect(count(kv)).toBe(n);
  await kv.set(scope, "o", { id: "o", sessionId: "s" });
  expect(await call("forget", { sessionId: "s", fingerprint: plan.fingerprint })).toMatchObject({
    success: false,
  });
  expect(count(kv)).toBe(n + 1);
});

it("resumes a lost delete acknowledgement and cleans the access record once", async () => {
  const { kv, call } = setup();
  await kv.set(KV.memories, "m", { id: "m", project: "p", content: "private fixture" });
  await kv.set(KV.accessLog, "m", { memoryId: "m" });
  const { fingerprint } = await call("forget-plan", { memoryId: "m" });
  const args = { memoryId: "m", fingerprint, requestId: "operation" };
  const del = vi.mocked(kv.delete).getMockImplementation()!.bind(kv);
  vi.mocked(kv.delete).mockImplementationOnce(async (s: string, k: string) => {
    await del(s, k);
    throw Error("lost");
  });
  await call("forget", args).catch(() => {});
  expect(await call("forget", args)).toMatchObject({ success: true, deleted: 1 });
  expect(await kv.get(KV.accessLog, "m")).toBeNull();
  const n = count(kv);
  expect(await call("forget", args)).toMatchObject({ success: true, deleted: 1 });
  expect(count(kv)).toBe(n);
  expect(JSON.stringify([...kv.store.values()].flatMap((m) => [...m.values()]))).not.toContain(
    "private fixture",
  );
});

it.each(["session", "observation"])(
  "hides %s, survives interruption and restores once",
  async (entityType) => {
    const { kv, call, post } = setup();
    const { observationId } = await post();
    await kv.set(KV.sessions, "s", session);
    const args = {
      entityType,
      project: "p",
      id: entityType === "session" ? "s" : observationId,
      sessionId: "s",
      action: "archive",
      requestId: "a",
    };
    const del = vi.mocked(kv.delete).getMockImplementation()!.bind(kv);
    vi.mocked(kv.delete).mockImplementationOnce(async (s: string, k: string) => {
      await del(s, k);
      throw Error("crash");
    });
    await call("archive", args).catch(() => {});
    const result = await call("archive", args);
    expect(result.success).toBe(true);
    expect(await kv.get(scope, observationId)).toBeNull();
    expect(getSearchIndex().has(observationId)).toBe(false);
    expect(await post()).toMatchObject({ status: "rejected" });
    const restore = { ...args, action: "restore", requestId: "b", fingerprint: result.fingerprint };
    expect(await call("archive", { ...restore, project: "other" })).toMatchObject({ success: false });
    expect(await call("archive", restore)).toMatchObject({ success: true });
    expect(getSearchIndex().has(observationId)).toBe(true);
    const n = count(kv);
    expect(await call("archive", restore)).toMatchObject({ success: true });
    expect(count(kv)).toBe(n);
    expect(await call("archive", { ...restore, requestId: "c" })).toMatchObject({ success: false });
  },
);

it.each(["memory", "node", "edge"])(
  "preserves immutable %s and refuses a replacement",
  async (entityType) => {
    const { kv, call } = setup();
    const scope =
      entityType === "memory" ? KV.memories : entityType === "node" ? KV.graphNodes : KV.graphEdges;
    const row = {
      id: "m",
      name: "file",
      type: "file",
      content: "body",
      sourceObservationIds: [],
      project: "p",
      sourceNodeId: "x",
      targetNodeId: "y",
    };
    await kv.set(scope, "m", row);
    const args = { entityType, id: "m", project: "p", action: "archive", requestId: "a" };
    const result = await call("archive", args);
    expect(result.success).toBe(true);
    expect(await kv.get(scope, "m")).toBeNull();
    const restore = { ...args, action: "restore", requestId: "b", fingerprint: result.fingerprint };
    await kv.set(scope, "m", { ...row, content: "different" });
    expect(await call("archive", restore)).toMatchObject({ success: false });
    await kv.delete(scope, "m");
    expect(await call("archive", restore)).toMatchObject({ success: true });
    expect(await kv.get(scope, "m")).toEqual(row);
  },
);

it("limits repair to an attested empty address and refuses an explicit deletion", async () => {
  const { kv, call, post } = setup();
  const { observationId } = await post();
  await kv.set(KV.sessions, "s", session);
  const original = await kv.get<any>(scope, observationId);
  const input = {
    project: "p",
    sessionId: "s",
    observationIds: [observationId],
    repairEmpty: true,
    replacement: original,
  };
  const apply = async () =>
    call("forget", { ...input, fingerprint: (await call("forget-plan", input)).fingerprint });
  expect(await apply()).toMatchObject({ success: false });
  const empty = { ...original, title: "", narrative: "", facts: [], source: undefined };
  await kv.set(scope, observationId, empty);
  expect(await apply()).toMatchObject({ success: true, repaired: 1, deleted: 0 });
  await call("forget", { sessionId: "s", observationIds: [observationId] });
  await kv.set(scope, observationId, empty);
  expect(await apply()).toMatchObject({ success: false });
});

it("uses the same validation for HTTP and MCP and preserves their error channels", async () => {
  const { registerApiTriggers } = await import("../src/triggers/api.js");
  const { registerMcpEndpoints } = await import("../src/mcp/server.js");
  const kv = mockKV(),
    sdk = mockSdk({ looseTrigger: true });
  registerRememberFunction(sdk as never, kv as never);
  registerApiTriggers(sdk as never, kv as never);
  registerMcpEndpoints(sdk as never, kv as never);
  const list = (await sdk.trigger("mcp::tools::list", { headers: {} })) as any;
  for (const [name, route, args] of [
    ["memory_archive", "archive", { action: "drop", entityType: "memory", id: "m" }],
    ["memory_forget_plan", "forget-plan", { sessionId: "s", observationIds: [] }],
    ["memory_forget", "forget", { memoryId: "m", requestId: "r", fingerprint: "wrong", repairEmpty: true }],
  ] as const) {
    expect(list.body.tools.some((x: any) => x.name === name)).toBe(true);
    const mcp = (await sdk.trigger("mcp::tools::call", {
      headers: {},
      body: { name, arguments: args },
    })) as any;
    expect(mcp.body.isError).toBe(true);
    const http = (await sdk.trigger("api::" + route, { headers: {}, body: args })) as any;
    expect(http.status_code).toBe(409);
    expect(http.body).toMatchObject({ success: false });
  }
});

it("removes archived rows from timeline, keyword and vector queries and reindexes verified pages", async () => {
  const { registerTimelineFunction } = await import("../src/functions/timeline.js");
  const { registerSearchFunction, setVectorIndex, setEmbeddingProvider } = await import(
    "../src/functions/search.js"
  );
  const { VectorIndex } = await import("../src/state/vector-index.js");
  const { kv, sdk, call, post } = setup();
  registerTimelineFunction(sdk as never, kv as never);
  registerSearchFunction(sdk as never, kv as never);
  vi.stubEnv("AGENTMEMORY_RETAIN_TURN_TEXT", "true");
  const { observationId: id } = await post();
  await kv.set(KV.sessions, "s", session);
  const { timestamp: ts, turnText } = (await kv.get<import("../src/types.js").CompressedObservation>(scope, id))!;
  const vectors = new VectorIndex();
  vectors.add(id, "s", new Float32Array([0, 1]));
  setVectorIndex(vectors);
  setEmbeddingProvider({
    name: "test",
    dimensions: 2,
    embed: async () => new Float32Array([0, 1]),
    embedBatch: async (texts) => texts.map(() => new Float32Array([0, 1])),
  });
  try {
    const check = async (visible: boolean) => {
      expect(JSON.stringify(await call("timeline", { anchor: ts })).includes(id)).toBe(visible);
      expect(JSON.stringify(await call("search", { query: "lifecyclefixture" })).includes(id)).toBe(
        visible,
      );
      expect(vectors.has(id)).toBe(visible);
    };
    await check(true);
    const args = {
      action: "archive",
      entityType: "observation",
      sessionId: "s",
      id,
      project: "p",
      requestId: "ar",
    };
    const { fingerprint } = await call("archive", args);
    expect(fingerprint).toBeTruthy();
    await check(false);
    const restore = { ...args, action: "restore", fingerprint, requestId: "re" };
    const pages = KV.turnText("s", id),
      pageKey = turnText?.gen ? turnText.gen + ":0" : "0",
      page = await kv.get(pages, pageKey);
    expect(page).toBeTruthy();
    await kv.delete(pages, pageKey);
    expect(await call("archive", restore)).toMatchObject({ success: false });
    await kv.set(pages, pageKey, page);
    expect(await call("archive", restore)).toMatchObject({ success: true });
    await check(true);
  } finally {
    setVectorIndex(null);
    setEmbeddingProvider(null);
  }
});

it("does not retry a queued capture for a forgotten session", async () => {
  const { kv, call, post } = setup();
  await kv.set(KV.sessions, "s", session);
  const set = vi.mocked(kv.set).getMockImplementation()!;
  vi.mocked(kv.set).mockImplementation(async (s, k, v) => {
    if (s === scope) throw Error("interrupted");
    return set(s, k, v);
  });
  expect(await post()).toMatchObject({ state: "retrying" });
  vi.mocked(kv.set).mockImplementation(set);
  expect(await call("forget", { sessionId: "s" })).toMatchObject({ success: true });
  expect(await call("capture-retry", { all: true })).toMatchObject({ recovered: 0 });
  expect(await kv.list(scope)).toHaveLength(0);
});

it.each(["node", "edge"])(
  "unpublishes the indexed %s and preserves unrelated graph records",
  async (entityType) => {
    const { createGraphIndexState } = await import("./helpers/graph-index-state.js");
    const { initializeGraphIndex } = await import("../src/state/graph-retrieval-index.js");
    const { persistGraphRecords } = await import("../src/state/graph-ingestion.js");
    const { queryGraphIndex } = await import("../src/functions/graph-index-query.js");
    const { kv } = createGraphIndexState();
    await initializeGraphIndex(kv, { status: "ready" });
    const sdk = mockSdk({ looseTrigger: true });
    registerRememberFunction(sdk as never, kv);
    const createdAt = "2026-10-14T00:00:00.000Z";
    const nodes = ["alpha", "beta", "delta"].map((id) => ({
      id,
      name: id,
      type: "concept" as const,
      properties: {},
      sourceObservationIds: ["obs_one"],
      createdAt,
    }));
    const edges = ["alpha", "delta"].map((id) => ({
      id: "edge_" + id,
      sourceNodeId: id,
      targetNodeId: "beta",
      type: "uses" as const,
      weight: 1,
      createdAt,
      sourceObservationIds: ["obs_one"],
    }));
    await persistGraphRecords(kv, nodes, edges);
    const visible = async (expected: boolean) => {
      const result = await queryGraphIndex(kv, { limit: 20 });
      const nodeIds = result.nodes.map((n) => n.id);
      expect(nodeIds.includes("alpha")).toBe(entityType === "edge" || expected);
      expect(nodeIds).toContain("delta");
      expect(result.edges.some((e) => e.id === "edge_alpha")).toBe(expected);
      expect(result.edges.some((e) => e.id === "edge_delta")).toBe(true);
      const snap = await kv.get<any>(KV.graphSnapshot, "current");
      expect(snap.stats.totalEdges).toBe(expected ? 2 : 1);
      expect(await kv.get(KV.graphNodeDegree, "beta")).toBe(expected ? 2 : 1);
      expect(await kv.get(KV.graphEdgeKey, "alpha|beta|uses")).toBe(expected ? "edge_alpha" : null);
    };
    await visible(true);
    const args = {
      entityType,
      id: entityType === "node" ? "alpha" : "edge_alpha",
      action: "archive",
      project: "global",
      requestId: "hide",
    };
    const result = (await sdk.trigger("mem::archive", args)) as any;
    expect(result).toMatchObject({ success: true });
    await visible(false);
    expect(
      await sdk.trigger("mem::archive", {
        ...args,
        action: "restore",
        requestId: "show",
        fingerprint: result.fingerprint,
      }),
    ).toMatchObject({ success: true });
    await visible(true);
  },
);

it("resumes a failed access cleanup and refuses to erase a replacement", async () => {
  const { kv, call } = setup();
  const input = { memoryId: "m", requestId: "remove-memory" };
  await kv.set(KV.memories, "m", { id: "m", project: "p", content: "old" });
  await kv.set(KV.accessLog, "m", { memoryId: "m", count: 1 });
  const del = vi.mocked(kv.delete).getMockImplementation()!;
  vi.mocked(kv.delete).mockImplementation(async (s, k) => {
    if (s === KV.accessLog) throw Error("offline");
    await del(s, k);
  });
  expect(await call("forget", input)).toMatchObject({ success: false });
  vi.mocked(kv.delete).mockImplementation(del);
  await kv.set(KV.memories, "m", { id: "m", project: "q", content: "new" });
  expect(await call("forget", input)).toMatchObject({ success: false });
  expect(await kv.get(KV.memories, "m")).toMatchObject({ content: "new" });
  await kv.delete(KV.memories, "m");
  expect(await call("forget", input)).toMatchObject({ success: true, deleted: 1 });
  expect(await kv.get(KV.accessLog, "m")).toBeNull();
});

it("filters HTTP listings, single-record lookups and export while archived", async () => {
  const { registerApiTriggers } = await import("../src/triggers/api.js");
  const { registerExportImportFunction } = await import("../src/functions/export-import.js");
  const { kv, sdk, call, post } = setup();
  registerApiTriggers(sdk as never, kv as never);
  registerExportImportFunction(sdk as never, kv as never);
  const { observationId: id } = await post();
  const now = new Date().toISOString();
  await kv.set(KV.sessions, "s", { ...session, startedAt: now });
  const memory = {
    id: "m",
    title: "fixture",
    content: "memoryfixture",
    project: "p",
    type: "fact",
    version: 1,
    strength: 1,
    createdAt: now,
    updatedAt: now,
    sessionIds: [],
    files: [],
    concepts: [],
  };
  await kv.set(KV.memories, "m", memory);
  const check = async (visible: boolean) => {
    for (const [route, term] of [
      ["observations", id],
      ["sessions", '"id":"s"'],
      ["memories", "memoryfixture"],
    ]) {
      const r = (await sdk.trigger("api::" + route, {
        headers: {},
        query_params: route === "observations" ? { sessionId: "s" } : {},
      })) as any;
      expect(r.status_code).toBe(200);
      expect(JSON.stringify(r.body).includes(term), route).toBe(visible);
    }
    const single = (await sdk.trigger("api::memory-by-id", {
      headers: {},
      path_params: { id: "m" },
    })) as any;
    expect(single.status_code).toBe(visible ? 200 : 404);
    const backup = JSON.stringify(await call("export", {}));
    expect(backup.includes(id)).toBe(visible);
    expect(backup.includes("memoryfixture")).toBe(visible);
  };
  const a = { entityType: "session", id: "s", action: "archive", requestId: "aa", project: "p" };
  const b = { ...a, entityType: "memory", id: "m", requestId: "bb" };
  await check(true);
  const first = await call("archive", a),
    second = await call("archive", b);
  await check(false);
  expect(
    await call("archive", { ...a, action: "restore", requestId: "c", fingerprint: first.fingerprint }),
  ).toMatchObject({ success: true });
  expect(
    await call("archive", { ...b, action: "restore", requestId: "d", fingerprint: second.fingerprint }),
  ).toMatchObject({ success: true });
  await check(true);
});

it("does not release the same shared image twice after an acknowledged write is lost", async () => {
  const { kv, call } = setup();
  const image = "shared-fixture.png";
  await kv.set(KV.imageRefs, image, 3);
  await kv.set(KV.memories, "m", { id: "m", project: "p", imageRef: image });
  const set = vi.mocked(kv.set).getMockImplementation()!;
  vi.mocked(kv.set).mockImplementation(async (s, k, v) => {
    await set(s, k, v);
    if (s === KV.imageRefs) throw Error("lost after commit");
  });
  const request = { memoryId: "m", requestId: "forget-with-image" };
  expect(await call("forget", request)).toMatchObject({ success: false });
  vi.mocked(kv.set).mockImplementation(set);
  expect(await call("forget", request)).toMatchObject({ success: true, deleted: 1 });
  expect(await kv.get(KV.imageRefs, image)).toBe(2);
});

it("refuses a partial graph inventory before moving a node", async () => {
  const { createGraphIndexState } = await import("./helpers/graph-index-state.js");
  const { initializeGraphIndex, GraphIndexReader } = await import("../src/state/graph-retrieval-index.js");
  const { persistGraphRecords } = await import("../src/state/graph-ingestion.js");
  const { kv } = createGraphIndexState();
  await initializeGraphIndex(kv, { status: "ready" });
  const sdk = mockSdk({ looseTrigger: true });
  registerRememberFunction(sdk as never, kv);
  const row = {
    id: "n",
    type: "concept" as const,
    name: "term",
    properties: {},
    sourceObservationIds: [],
    createdAt: new Date().toISOString(),
  };
  await persistGraphRecords(kv, [row], []);
  const posting = vi.spyOn(GraphIndexReader.prototype, "posting").mockImplementationOnce(async function (
    this: InstanceType<typeof GraphIndexReader>,
  ) {
    this.exhausted = true;
    return { ids: [], cursor: null, total: 0 };
  });
  try {
    expect(
      await sdk.trigger("mem::archive", {
        entityType: "node",
        id: "n",
        action: "archive",
        project: "global",
        requestId: "n",
      }),
    ).toMatchObject({ success: false });
    expect(await kv.get(KV.graphNodes, "n")).toMatchObject({ id: "n" });
    expect(await kv.get(KV.lifecycle, "active")).toBeNull();
  } finally {
    posting.mockRestore();
  }
});

it("requires the original location and an undeleted completion before repairing a blank row", async () => {
  const { kv, call, post } = setup();
  const { observationId } = await post();
  await kv.set(KV.sessions, "s", session);
  const replacement = await kv.get<any>(scope, observationId);
  const key = replacement.captureKey;
  const receipt = await kv.get<any>(captureEventScope(key), key);
  const { indexObservationSession } = await import("../src/state/obs-index.js");
  const input = {
    sessionId: "s",
    project: "p",
    observationIds: [observationId],
    repairEmpty: true,
    replacement,
  };
  const apply = async () =>
    call("forget", { ...input, fingerprint: (await call("forget-plan", input)).fingerprint });
  await kv.set(scope, observationId, {
    ...replacement,
    title: "",
    narrative: "",
    facts: [],
    source: undefined,
  });
  await kv.set(captureEventScope(key), key, { ...receipt, state: "deleted" });
  expect(await apply()).toMatchObject({ success: false });
  await kv.set(captureEventScope(key), key, receipt);
  await indexObservationSession(kv as never, observationId, "other");
  const n = count(kv);
  expect(await apply()).toMatchObject({ success: false });
  expect(count(kv)).toBe(n);
});
