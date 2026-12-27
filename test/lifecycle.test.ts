import { afterEach, expect, it, vi } from "vitest";
import { join } from "node:path";
import { IMAGES_DIR } from "../src/utils/image-store.js";
import { mockKV, mockSdk } from "./helpers/mocks.js";
import { KV } from "../src/state/schema.js";
import { registerRememberFunction } from "../src/functions/remember.js";
import { registerObserveFunction } from "../src/functions/observe.js";
import { registerCaptureFunctions } from "../src/functions/capture.js";
import { getSearchIndex, rebuildKeywordIndex } from "../src/functions/search.js";
import { registerDiagnosticsFunction } from "../src/functions/diagnostics.js";
import { inferMemoryProjects } from "../src/functions/migrate.js";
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
    if (entityType === "edge") {
      for (const id of ["x", "y"]) await kv.set(KV.graphNodes, id, { id, project: "p" });
    }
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
  for (const name of ["memory_forget", "memory_forget_plan", "memory_archive"]) {
    for (const args of [null, false, 42, "x", []]) {
      expect(await sdk.trigger("mcp::tools::call", {
        headers: {}, body: { name, arguments: args },
      })).toMatchObject({ status_code: 400 });
    }
  }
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
    expect(http.status_code).toBe(route === "forget" ? 409 : 400);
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
      expect(JSON.stringify(await call("search", { query: "lifecyclefixture" })).includes(id)).toBe(visible);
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
  expect(await kv.list(KV.captureInbox)).toHaveLength(0);
  expect(await kv.list(KV.captureCodexInbox)).toHaveLength(0);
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

it("remembers a named empty forget across creation and rejects a changed selector", async () => {
  const {kv,call}=setup();
  const request={memoryId:"m",project:"p",requestId:"none"};
  const first=await call("forget",request);
  expect(first).toMatchObject({success:true,deleted:0,notFound:["m"]});
  await kv.set(KV.memories,"m",{id:"m",project:"p",content:"new"});
  expect(await call("forget",request)).toEqual(first);
  expect(await kv.get(KV.memories,"m")).toBeTruthy();
  expect(await call("forget",{...request,memoryId:"other"})).toMatchObject({success:false,error:"request_conflict"});
});

it("distinguishes a new unguarded deletion of an identical restored memory", async () => {
  const {kv,call}=setup();
  vi.stubEnv("AGENTMEMORY_REPLAY_GUARD","false");
  const image="restored-fixture.png";
  for(let i=0;i<2;i++){
    await kv.set(KV.imageRefs,image,2);
    await kv.set(KV.memories,"m",{id:"m",project:"p",imageRef:image});
    expect(await call("forget",{memoryId:"m",project:"p"})).toMatchObject({success:true,deleted:1});
    expect(await kv.get(KV.imageRefs,image)).toBe(1);
  }
  expect(new Set(audits(kv).filter(row=>row.functionId==="mem::forget").map(row=>row.id)).size).toBe(2);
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

async function graphFixture() {
  const { createGraphIndexState } = await import("./helpers/graph-index-state.js");
  const { initializeGraphIndex, createGraphIndexReader } = await import(
    "../src/state/graph-retrieval-index.js"
  );
  const { persistGraphRecords } = await import("../src/state/graph-ingestion.js");
  const { kv } = createGraphIndexState();
  await initializeGraphIndex(kv, { status: "ready" });
  const sdk = mockSdk({ looseTrigger: true });
  registerRememberFunction(sdk as never, kv);
  const createdAt = "2026-10-15T00:00:00.000Z";
  const node = (id: string) => ({
    id,
    name: id,
    properties: {},
    type: "concept" as const,
    sourceObservationIds: ["obs_a"],
    createdAt,
  });
  const edge = {
    id: "e",
    sourceNodeId: "a",
    targetNodeId: "b",
    type: "uses" as const,
    weight: 1,
    createdAt,
    sourceObservationIds: ["obs_a"],
  };
  await persistGraphRecords(kv, ["a", "b"].map(node), [edge]);
  const move = async (id: string, fingerprint?: string) =>
    sdk.trigger("mem::archive", {
      id,
      project: "global",
      entityType: id === "e" || id === "parallel" ? "edge" : "node",
      requestId: (fingerprint ? "show" : "hide") + id,
      action: fingerprint ? "restore" : "archive",
      fingerprint,
    }) as Promise<any>;
  return {
    kv,
    move,
    reader: async () => (await createGraphIndexReader(kv))!,
    add: () =>
      persistGraphRecords(kv, [node("c")], [{ ...edge, id: "cc", sourceNodeId: "c", targetNodeId: "c" }]),
  };
}
it.each([
  ["a", "b"],
  ["b", "a"],
])("R1-1 restores neighbours in order %s %s without dangling postings", async (first, last) => {
  const { kv, move, reader } = await graphFixture();
  const a = await move("a");
  expect(a.success).toBe(true);
  let r = await reader();
  expect(await r.getNode("a")).toBeNull();
  expect((await r.posting("adjacency", "b")).ids).toEqual([]);
  expect(await r.getEdge("e")).toBeNull();
  const b = await move("b");
  expect(b.success).toBe(true);
  const f: any = { a: a.fingerprint, b: b.fingerprint };
  expect(await move(first, f[first])).toMatchObject({ success: true });
  expect(await kv.get(KV.graphEdges, "e")).toBeNull();
  expect(await move(last, f[last])).toMatchObject({ success: true });
  r = await reader();
  expect((await r.posting("adjacency", "b")).ids).toEqual(["e"]);
  expect(await r.getEdge("e")).toBeTruthy();
  expect(await kv.get(KV.graphNodeDegree, "b")).toBe(1);
  expect(await r.finish()).toBe(true);
});
it.each(["a", "e"])("R1-2 recomputes aggregates after other graph writes %s", async (id) => {
  const { kv, move, add } = await graphFixture();
  const a = await move(id);
  await add();
  expect(await move(id, a.fingerprint)).toMatchObject({ success: true });
  expect((await kv.get<any>(KV.graphSnapshot, "current")).stats).toMatchObject({
    totalNodes: 3,
    totalEdges: 2,
  });
});
it("R1-2 restores two independent observations after fresh session activity", async () => {
  const { kv, call } = setup();
  await kv.set(KV.sessions, "s", { ...session, observationCount: 2 });
  for (const id of ["a", "b"])
    await kv.set(scope, id, {
      id,
      sessionId: "s",
      title: id,
      narrative: "x",
      facts: [],
      files: [],
      concepts: [],
    });
  const move = (id: string, fingerprint?: string) =>
    call("archive", {
      project: "p",
      id,
      entityType: "observation",
      sessionId: "s",
      action: fingerprint ? "restore" : "archive",
      requestId: id + (fingerprint ? "r" : "a"),
      fingerprint,
    });
  const a = await move("a"),
    b = await move("b");
  await kv.set(scope, "c", { id: "c", sessionId: "s" });
  await kv.set(KV.sessions, "s", { ...session, title: "new", updatedAt: "new" });
  expect(await move("a", a.fingerprint)).toMatchObject({ success: true });
  expect(await move("b", b.fingerprint)).toMatchObject({ success: true });
  expect(await kv.get(KV.sessions, "s")).toMatchObject({ title: "new", observationCount: 3 });
});
const audits = (kv: ReturnType<typeof mockKV>) =>
  [...kv.store]
    .filter(([k]) => k.startsWith(KV.auditMonth("2026-01").slice(0, -7)))
    .flatMap(([, v]) => [...v.values()] as any[])
    .filter((x) => x?.functionId);
it.each(["memory", "observation"])("R1-3 hides facets and journals %s once", async (entityType) => {
  const { kv, call } = setup();
  await kv.set(KV.sessions, "s", session);
  await kv.set(entityType === "memory" ? KV.memories : scope, "x", {
    id: "x",
    sessionId: "s",
    project: "p",
    title: "x",
    narrative: "sample",
    content: "word",
    facts: [],
    concepts: [],
    files: [],
  });
  await kv.set(KV.facets, "f", { id: "f", targetType: entityType, targetId: "x" });
  const other = { id: "g", targetType: entityType === "memory" ? "observation" : "memory", targetId: "x" };
  await kv.set(KV.facets, "g", other);
  const data = {
    id: "x",
    project: "p",
    entityType,
    sessionId: entityType === "memory" ? undefined : "s",
    action: "archive",
    requestId: "hide",
  };
  const a = await call("archive", data);
  expect(a.success).toBe(true);
  expect(await kv.get(KV.facets, "f")).toBeNull();
  expect(await kv.get(KV.facets, "g")).toEqual(other);
  await call("archive", data);
  const restore = { ...data, action: "restore", requestId: "show", fingerprint: a.fingerprint };
  expect(await call("archive", restore)).toMatchObject({ success: true });
  await call("archive", restore);
  expect(await kv.get(KV.facets, "f")).toBeTruthy();
  expect(audits(kv).filter((x) => x.functionId === "mem::archive")).toHaveLength(2);
});
it("R1-4 matches legacy event and turn without a captureKey and separates projects", async () => {
  const { kv, call, post } = setup();
  const { allowsArchive } = await import("../src/functions/lifecycle.js");
  const { codexEvent } = await import("../src/capture/event-id.js");
  const t = codexEvent("p", "s", "prompt_submit", { turn_id: "a", prompt: "text" })!;
  await kv.set(KV.sessions, "s", session);
  await kv.set(scope, "legacy", { id: "legacy", sessionId: "s", codexTurn: t.turn });
  expect(await call("forget", { sessionId: "s", observationIds: ["legacy"] })).toMatchObject({
    deleted: 1,
  });
  const ok = (project: string, row: object) =>
    allowsArchive(
      kv as never,
      { sessions: [{ ...session, project }], observations: { s: [{ ...row, sessionId: "s" }] } } as never,
    );
  expect(await ok("q", { id: "legacy" })).toBe(true);
  expect(await ok("p", { id: "diff", eventId: t.eventId })).toBe(false);
  expect(await ok("p", { id: "diff", codexTurn: t.turn })).toBe(false);
  expect(await post()).toMatchObject({ status: "rejected" });
});
it("R1-5 releases distinct image addresses and retries a lost audit reply once", async () => {
  const { kv, call } = setup();
  await kv.set(KV.sessions, "s", session);
  await kv.set(scope, "x", { id: "x", sessionId: "s", imageRef: "one", imageData: "two" });
  for (const k of ["one", "two"]) await kv.set(KV.imageRefs, k, 3);
  const input = { requestId: "x", sessionId: "s", observationIds: ["x"] };
  const set = vi.mocked(kv.set).getMockImplementation()!;
  vi.mocked(kv.set).mockImplementation(async (s, k, v) => {
    await set(s, k, v);
    if ((v as any)?.functionId === "mem::forget") throw Error("lost");
  });
  expect(await call("forget", input)).toMatchObject({ success: false });
  vi.mocked(kv.set).mockImplementation(set);
  expect(await call("forget", input)).toMatchObject({ success: true });
  expect(audits(kv)).toHaveLength(1);
  for (const k of ["one", "two"]) expect(await kv.get(KV.imageRefs, k)).toBe(2);
});
it("R1-6 scrubs the repair and resumes after a lost write response", async () => {
  const { kv, call, post } = setup();
  const { observationId: id } = await post();
  await kv.set(KV.sessions, "s", session);
  const original = await kv.get<any>(scope, id);
  await kv.set(scope, id, { ...original, title: "", narrative: "", facts: [], source: undefined });
  const data = {
    sessionId: "s",
    project: "p",
    observationIds: [id],
    repairEmpty: true,
    replacement: {
      ...original,
      title: "ok <private>hidden</private>",
      narrative: "yes <private>hidden</private>",
    },
  };
  const req = { ...data, requestId: "fix", fingerprint: (await call("forget-plan", data)).fingerprint };
  const set = vi.mocked(kv.set).getMockImplementation()!;
  vi.mocked(kv.set).mockImplementation(async (s, k, v) => {
    await set(s, k, v);
    if (s === scope) throw Error("lost");
  });
  await call("forget", req).catch(() => {});
  vi.mocked(kv.set).mockImplementation(set);
  expect(JSON.stringify(await kv.get(scope, id))).not.toContain("hidden");
  expect(await call("forget", req)).toMatchObject({ success: true, repaired: 1 });
  const n = count(kv);
  expect(await call("forget", req)).toMatchObject({ success: true });
  expect(count(kv)).toBe(n);
  expect(audits(kv).filter((x) => x.operation === "repair")).toHaveLength(1);
});
it("R1-7 validates owner and rejects unknown properties even without replay protection", async () => {
  const { kv, call, sdk } = setup();
  vi.stubEnv("AGENTMEMORY_REPLAY_GUARD", "false");
  const { registerApiTriggers } = await import("../src/triggers/api.js");
  registerApiTriggers(sdk as never, kv as never);
  await kv.set(KV.sessions, "s", session);
  const rest = async (route: string, body?: unknown) =>
    ((await sdk.trigger("api::" + route, { headers: {}, body })) as any).status_code;
  expect(await rest("forget", { sessionId: "s", project: "q" })).toBe(409);
  expect(await rest("forget")).toBe(400);
  expect(await rest("forget-plan", { sessionId: "s", extra: true })).toBe(400);
  expect(await call("forget", { sessionId: "s", unexpected: true })).toMatchObject({ success: false });
  expect(await kv.get(KV.sessions, "s")).toEqual(session);
});
it("R1-8 acquires remember before access under contention", async () => {
  const { withKeyedLock } = await import("../src/state/keyed-mutex.js");
  const { kv, call } = setup();
  await kv.set(KV.memories, "m", { id: "m", project: "p", content: "hi" });
  let release!: () => void;
  const pending = new Promise<void>((r) => (release = r));
  const lock = withKeyedLock("mem:remember", () => pending);
  const move = call("archive", {
    project: "p",
    entityType: "memory",
    action: "archive",
    id: "m",
    requestId: "start",
  });
  let acquired = false;
  await new Promise((r) => setTimeout(r, 10));
  const access = withKeyedLock("mem:access:m", async () => {
    acquired = true;
  });
  await new Promise((r) => setTimeout(r, 10));
  const ordered = acquired;
  release();
  await Promise.all([lock, access, move]);
  expect(ordered).toBe(true);
});

it("R1-1 resumes an interrupted graph mutation through the snapshot journal", async () => {
  const { kv, move, reader } = await graphFixture();
  const remove = kv.delete.bind(kv);
  const spy = vi.spyOn(kv, "delete").mockImplementation(async (s, k) => {
    await remove(s, k);
    if (s === KV.graphEdges) throw Error("acknowledgement lost");
  });
  expect(await move("a")).toMatchObject({ success: false });
  spy.mockRestore();
  const a = await move("a");
  expect(a.success).toBe(true);
  expect((await (await reader()).posting("adjacency", "b")).ids).toEqual([]);
  expect(await move("a", a.fingerprint)).toMatchObject({ success: true });
  expect(await kv.get(KV.graphNodeDegree, "b")).toBe(1);
});

it.each(["archive", "forget"])("R1-A blocks unscoped %s in old backups", async (action) => {
  const { kv, call } = setup();
  const row = { id: "m", content: "original", isLatest: true };
  await kv.set(KV.memories, "m", row);
  const result =
    action === "archive"
      ? await call("archive", { entityType: "memory", action, project: "global", id: "m", requestId: "hide" })
      : await call("forget", { project: "global", memoryId: "m" });
  expect(result.success).toBe(true);
  const n = count(kv);
  for (const strategy of ["skip", "merge", "replace"] as const) {
    expect(
      await createImporter(kv as never)({
        strategy,
        exportData: {
          version: VERSION,
          sessions: [],
          observations: {},
          memories: [row],
          summaries: [],
        } as never,
      }),
    ).toMatchObject({ success: false, error: "replay_blocked" });
  }
  expect(count(kv)).toBe(n);
});
it("R1-B transfers shared edges even without a snapshot", async () => {
  const { kv, move, reader } = await graphFixture();
  const a = await move("a"),
    b = await move("b");
  await kv.delete(KV.graphSnapshot, "current");
  expect(await move("a", a.fingerprint)).toMatchObject({ success: true });
  expect(await kv.get(KV.graphEdges, "e")).toBeNull();
  expect(await move("b", b.fingerprint)).toMatchObject({ success: true });
  const r = await reader();
  expect((await r.posting("adjacency", "a")).ids).toEqual(["e"]);
  expect(await kv.get(KV.graphNodeDegree, "a")).toBe(1);
  expect(await r.finish()).toBe(true);
});
it.each([1, 2])("R5 compacts an oversized journal with %s large nodes without losing rows or stranding the transition", async count => {
  const { kv, move } = await graphFixture();
  const { assertGraphWritable } = await import("../src/state/graph-generation.js");
  const snapshot = (await kv.get<import("../src/types.js").GraphSnapshot>(KV.graphSnapshot, "current"))!;
  const nodes = snapshot.topNodes.map((n, i) => i < count ? { ...n, properties: { details: "가".repeat(1500000) } } : n);
  for (const n of nodes) await kv.set(KV.graphNodes, n.id, n);
  await kv.set(KV.graphSnapshot, "current", { ...snapshot, topNodes: nodes });
  const original = kv.set.bind(kv);
  const sizes: number[] = [];
  vi.spyOn(kv, "set").mockImplementation(async (s, k, v) => {
    if (s === KV.graphSnapshot) sizes.push(Buffer.byteLength(JSON.stringify(v)));
    await original(s, k, v);
  });
  const hidden = await move("e");
  expect(hidden).toMatchObject({ success: true });
  await assertGraphWritable(kv);
  expect(await kv.get(KV.graphSnapshot, "current")).toMatchObject({ stats: { totalEdges: 0 } });
  if (count === 2) expect(await kv.get(KV.graphSnapshot, "current")).toMatchObject({ sampleIncomplete: true });
  expect(await move("e", hidden.fingerprint)).toMatchObject({ success: true });
  expect(await kv.get(KV.graphSnapshot, "current")).toMatchObject({ stats: { totalEdges: 1 } });
  for (const n of nodes) expect(await kv.get(KV.graphNodes, n.id)).toEqual(n);
  expect(Math.max(...sizes)).toBeLessThanOrEqual(8388608);
  await assertGraphWritable(kv);
});

it("R5 plans derived writes before acquiring an archive hold", async () => {
  const { kv, move } = await graphFixture();
  const key = JSON.stringify(["adjacency", "a"]);
  await kv.set(KV.graphMembership, key, { ids: ["e", "x".repeat(8388608)] });
  expect(await move("e")).toMatchObject({ success: false, error: expect.stringContaining("8 MiB") });
  expect(await kv.get(KV.graphEdges, "e")).toBeTruthy();
  expect(await kv.listKeys(KV.lifecycle)).toEqual([]);
  expect(await kv.listKeys(KV.archiveRows)).toEqual([]);
});

it("R5 refuses an unjournalable history row before acquiring any archive holds", async () => {
  const { kv, move } = await graphFixture();
  const edge = (await kv.get<import("../src/types.js").GraphEdge>(KV.graphEdges, "e"))!;
  await kv.set(KV.graphEdgeHistory, "e", { ...edge, note: "가".repeat(2800000) });
  expect(await move("e")).toMatchObject({ success: false, error: expect.stringContaining("8 MiB") });
  expect(await kv.get(KV.graphEdges, "e")).toEqual(edge);
  expect(await kv.listKeys(KV.lifecycle)).toEqual([]);
  expect(await kv.listKeys(KV.archiveRows)).toEqual([]);
});

it("R1-B bounds hub and large history journals by count and encoded size", async () => {
  const { kv } = await graphFixture();
  const { persistGraphRecords } = await import("../src/state/graph-ingestion.js");
  const edge = await kv.get<any>(KV.graphEdges, "e");
  const sizes: number[] = [];
  const set = kv.set.bind(kv);
  vi.spyOn(kv, "set").mockImplementation(async (s, k, v: any) => {
    if (s === KV.graphSnapshot && v.pendingMutation) {
      const writes = v.pendingMutation.writes;
      sizes.push(writes.filter((w: any) => [KV.graphEdges, KV.graphEdgeHistory].includes(w.scope)).length);
      expect(Buffer.byteLength(JSON.stringify(v))).toBeLessThanOrEqual(8388608);
    }
    await set(s, k, v);
  });
  const edges = Array.from({ length: 101 }, (_, i) => ({ ...edge, id: "hub" + i }));
  await persistGraphRecords(kv, [], edges, { archive: { remove: false, history: [] } });
  expect(Math.max(...sizes)).toBeLessThanOrEqual(50);
  const history = edges
    .slice(0, 10)
    .map((row) => ({
      key: row.id,
      scope: KV.graphEdgeHistory,
      value: { ...row, note: "가".repeat(300000) },
    }));
  await persistGraphRecords(kv, [], [edge], { archive: { remove: false, history } });
  expect(await kv.get(KV.graphEdgeHistory, "hub9")).toBeTruthy();
}, 30000);

import { readFileSync } from "node:fs";
import { address, allowsArchive, digest } from "../src/functions/lifecycle.js";
import { registerConsolidateFunction } from "../src/functions/consolidate.js";
import type { Memory } from "../src/types.js";
import { registerApiTriggers } from "../src/triggers/api.js";
import { registerVisionSearchFunctions } from "../src/functions/vision-search.js";
import { registerGovernanceFunction } from "../src/functions/governance.js";
import { registerRelationsFunction } from "../src/functions/relations.js";
import { recordAccess } from "../src/functions/access-tracker.js";
import { registerEvictFunction } from "../src/functions/evict.js";
import { recordAudit, addAuditListener } from "../src/functions/audit.js";
import { incrementImageRef, decrementImageRef } from "../src/functions/image-refs.js";

function archiveFixture() {
  const tools = setup();
  const move = (entityType: string, id: string, fingerprint?: string) =>
    tools.call("archive", { entityType, id, project: "p", requestId: (fingerprint ? "show" : "hide") + id,
      ...(entityType === "observation" ? { sessionId: "s" } : {}),
      ...(fingerprint ? { action: "restore", fingerprint } : { action: "archive" }) });
  return { ...tools, move };
}

it.each(["observation","session"])("keeps retained pages through a legacy missing-ID deletion during %s archive", async kind => {
  const { kv, move, post, call } = archiveFixture();
  vi.stubEnv("AGENTMEMORY_REPLAY_GUARD","false");
  vi.stubEnv("AGENTMEMORY_RETAIN_TURN_TEXT","true");
  const { observationId: id } = await post();
  await kv.set(KV.sessions,"s",session);
  const target = kind === "session" ? "s" : id;
  const saved = await move(kind,target);
  expect(saved.success).toBe(true);
  const keys = await kv.listKeys(KV.turnText("s",id));
  expect(keys.length).toBeGreaterThan(0);
  await call("forget",{sessionId:"s",observationIds:[id]});
  expect(await kv.listKeys(KV.turnText("s",id))).toEqual(keys);
  const {drainDeletedTurnPages} = await import("../src/capture/event-record.js");
  await kv.set(KV.turnPageCleanup,"s:"+id,{sessionId:"s",obsId:id});
  await drainDeletedTurnPages(kv as never);
  expect(await kv.listKeys(KV.turnText("s",id))).toEqual(keys);
  expect(await move(kind,target,saved.fingerprint)).toMatchObject({success:true});
  expect(await kv.listKeys(KV.archiveRows)).toHaveLength(0);
  await drainDeletedTurnPages(kv as never);
  expect(await kv.listKeys(KV.turnText("s",id))).toEqual(keys);
  expect(await kv.listKeys(KV.turnPageCleanup)).toHaveLength(0);
});

it.each(["true","false"])("never restores forgotten prompt metadata (guard %s)", async guard => {
  const { kv, move, call } = archiveFixture();
  vi.stubEnv("AGENTMEMORY_REPLAY_GUARD",guard);
  await kv.set(KV.sessions,"s",{...session,observationCount:2,title:"forgotten",firstPrompt:"forgotten",summary:"forgotten"});
  await kv.set(KV.summaries,"s",{sessionId:"s",project:"p",title:"forgotten"});
  for (const id of ["a","b"]) await kv.set(scope,id,{id,sessionId:"s",title:id==="b"?"forgotten":"safe"});
  const hidden = await move("observation","a");
  expect(await call("forget",{sessionId:"s",observationIds:["b"]})).toMatchObject({success:true,deleted:1});
  expect(await move("observation","a",hidden.fingerprint)).toMatchObject({success:true});
  expect(JSON.stringify(await kv.get(KV.sessions,"s"))).not.toContain('"forgotten"');
  expect(await kv.get(KV.summaries,"s")).toBeNull();
});

it("imports independent summaries with their project and honors a held session", async () => {
  const { kv, move } = archiveFixture();
  const { allowsArchive } = await import("../src/functions/lifecycle.js");
  await kv.set(KV.sessions,"s",session);
  expect(await move("session","s")).toMatchObject({success:true});
  const check = (sessionId:string,project:string) => allowsArchive(kv as never, {summaries:[{
    sessionId, project, createdAt:"2026-01-01", title:"summary", narrative:"text", keyDecisions:[],
    filesModified:[], concepts:[], observationCount:1,
  }]});
  expect(await check("unrelated","p")).toBe(true);
  expect(await check("s","p")).toBe(false);
  await kv.set(KV.sessions,"live",{...session,id:"live"});
  expect(await check("live","different")).toBe(false);
});

it("defers deletion of restored turn pages until interrupted marker cleanup completes", async () => {
  const {kv,move,call,post} = archiveFixture();
  const { turnVault, drainDeletedTurnPages } = await import("../src/capture/event-record.js");
  vi.stubEnv("AGENTMEMORY_RETAIN_TURN_TEXT","true");
  vi.stubEnv("AGENTMEMORY_REPLAY_GUARD","false");
  const {observationId:id} = await post();
  await kv.set(KV.sessions,"s",session);
  const first = await move("observation",id);
  const marker = turnVault("s",id);
  const del = vi.mocked(kv.delete).getMockImplementation()!;
  vi.mocked(kv.delete).mockImplementation(async (s,k) => {
    if (s === KV.archiveRows && k === marker) throw Error("cleanup interrupted");
    return del(s,k);
  });
  expect(await move("observation",id,first.fingerprint)).toMatchObject({success:false});
  vi.mocked(kv.delete).mockImplementation(del);
  expect(await call("forget",{sessionId:"s",observationIds:[id]})).toMatchObject({success:true,deleted:1});
  await drainDeletedTurnPages(kv as never);
  expect(await kv.get(KV.turnPageCleanup,"s:"+id)).toBeTruthy();
  expect((await kv.listKeys(KV.turnText("s",id))).length).toBeGreaterThan(0);
  expect(await move("observation",id,first.fingerprint)).toMatchObject({success:true,replayed:true});
  await drainDeletedTurnPages(kv as never);
  expect(await kv.listKeys(KV.turnText("s",id))).toEqual([]);
  expect(await kv.listKeys(KV.turnPageCleanup)).toEqual([]);
});

it("keeps the next archive's retained-turn marker when replaying interrupted cleanup", async () => {
  const {kv,move,call,post} = archiveFixture();
  const { turnVault, drainDeletedTurnPages } = await import("../src/capture/event-record.js");
  vi.stubEnv("AGENTMEMORY_RETAIN_TURN_TEXT","true");
  const {observationId:id} = await post();
  await kv.set(KV.sessions,"s",session);
  const first = await move("observation",id);
  const marker = turnVault("s",id);
  const del = vi.mocked(kv.delete).getMockImplementation()!;
  vi.mocked(kv.delete).mockImplementation(async (s,k) => {
    if (s === KV.archiveRows && k === marker) throw Error("cleanup interrupted");
    return del(s,k);
  });
  expect(await move("observation",id,first.fingerprint)).toMatchObject({success:false});
  vi.mocked(kv.delete).mockImplementation(del);
  const next = await call("archive",{action:"archive",entityType:"session",id:"s",project:"p",requestId:"second"});
  expect(next.success).toBe(true);
  const owner = await kv.get(KV.archiveRows,marker);
  expect(owner).toBeTruthy();
  expect(await move("observation",id,first.fingerprint)).toMatchObject({success:true,replayed:true});
  expect(await kv.get(KV.archiveRows,marker)).toBe(owner);
  await kv.set(KV.turnPageCleanup,"s:"+id,{sessionId:"s",obsId:id});
  await drainDeletedTurnPages(kv as never);
  expect(await move("session","s",next.fingerprint)).toMatchObject({success:true});
});

it("accepts a legacy summary label alongside its archived session but checks both holds", async () => {
  const {kv,move} = archiveFixture();
  const {allowsArchive} = await import("../src/functions/lifecycle.js");
  await kv.set(KV.sessions,"s",session);
  expect(await move("session","s")).toMatchObject({success:true});
  const check = (sessionId:string,project:string,label:string) => allowsArchive(kv as never,{
    sessions:[{...session,id:sessionId,project} as import("../src/types.js").Session],
    summaries:[{sessionId,project:label,createdAt:"2026-01-01",title:"old",narrative:"text",
      keyDecisions:[],filesModified:[],concepts:[],observationCount:1}]});
  expect(await check("other","p","legacy")).toBe(true);
  expect(await check("s","p","legacy")).toBe(false);
  expect(await check("s","legacy","p")).toBe(false);
});

it.each(["observation","memory","session"])("blocks a facet-only backup page while its %s is archived", async kind => {
  const {kv,move} = archiveFixture();
  await kv.set(KV.sessions,"s",session);
  await kv.set(kind === "memory" ? KV.memories : scope,"a",{id:"a",sessionId:"s",project:"p",title:"held",
    content:"held",narrative:"held",facts:[],concepts:[],files:[]});
  const facet = {id:"f",targetId:"a",targetType:kind === "memory" ? kind : "observation"};
  await kv.set(KV.facets,"f",facet);
  const target = kind === "session" ? "s" : "a";
  const hidden = await move(kind,target);
  expect(hidden.success).toBe(true);
  const page = (id:string,targetId:string) => createImporter(kv as never)({
    strategy:"skip",exportData:{version:VERSION,sessions:[{...session,id:"other"}],summaries:[],
      observations:{},memories:[],facets:[{...facet,id,targetId}]} as never,
  });
  expect(await page("f","a")).toMatchObject({success:false,error:"replay_blocked"});
  expect(await page("f","other")).toMatchObject({success:false,error:"replay_blocked"});
  expect(await page("new","a")).toMatchObject({success:false,error:"replay_blocked"});
  expect(await kv.get(KV.sessions,"other")).toBeNull();
  expect(await page("new","other")).toMatchObject({success:true});
  expect(await move(kind,target,hidden.fingerprint)).toMatchObject({success:true});
  expect(await kv.get(KV.facets,"f")).toEqual(facet);
});

it("rechecks a reserved skip header after waiting for the session lock", async () => {
  const {kv,move} = archiveFixture();
  const {withKeyedLock} = await import("../src/state/keyed-mutex.js");
  await kv.set(KV.sessions,"s",session);
  await kv.set(scope,"a",{id:"a",sessionId:"s",title:"held"});
  expect(await move("observation","a")).toMatchObject({success:true});
  let pending!: ReturnType<ReturnType<typeof createImporter>>;
  await withKeyedLock("obs:s", async () => {
    pending = createImporter(kv as never)({strategy:"skip",exportData:{version:VERSION,
      sessions:[session,{...session,id:"other"}],summaries:[],memories:[],
      observations:{s:[{id:"fresh",sessionId:"s",title:"fresh"}]}} as never});
    await new Promise<void>(resolve => setImmediate(resolve));
    await kv.delete(KV.sessions,"s");
  });
  expect(await pending).toMatchObject({success:false,error:"replay_blocked"});
  expect(await kv.get(scope,"fresh")).toBeNull();
  expect(await kv.get(KV.sessions,"other")).toBeNull();
});

it("skips a reserved live header without blocking unrelated imports or filling missing slots", async () => {
  const {kv,move} = archiveFixture();
  await kv.set(KV.sessions,"s",{...session,title:"original"});
  await kv.set(scope,"a",{id:"a",sessionId:"s",title:"held"});
  expect(await move("observation","a")).toMatchObject({success:true});
  const live = await kv.get(KV.sessions,"s");
  const run = (extra: object = {}) => createImporter(kv as never)({
    strategy:"skip", exportData:{version:VERSION,sessions:[{...session,title:"incoming"},{...session,id:"other"}],
      observations:{},memories:[],summaries:[],...extra} as never,
  });
  expect(await run({summaries:[{sessionId:"s",project:"p"}]})).toMatchObject({success:false,error:"replay_blocked"});
  expect(await run({observations:{s:[{id:"a",sessionId:"s"}]}})).toMatchObject({success:false,error:"replay_blocked"});
  expect(await kv.get(KV.sessions,"other")).toBeNull();
  expect(await run()).toMatchObject({success:true});
  expect(await kv.get(KV.sessions,"s")).toEqual(live);
  expect(await kv.get(KV.sessions,"other")).toMatchObject({id:"other"});
  await kv.delete(KV.sessions,"s");
  expect(await run()).toMatchObject({success:false,error:"replay_blocked"});
});

it("rejects imports into an archived observation's reserved summary slot", async () => {
  const {kv,move} = archiveFixture();
  await kv.set(KV.sessions,"s",session);
  await kv.set(scope,"a",{id:"a",sessionId:"s",title:"held"});
  await kv.set(KV.summaries,"s",{sessionId:"s",project:"p",title:"original"});
  const hidden = await move("observation","a");
  expect(hidden.success).toBe(true);
  for (const label of ["legacy","p"]) {
    const summary = {sessionId:"s",project:label,createdAt:"2025-01-01",title:"earlier",narrative:"text",
      keyDecisions:[],filesModified:[],concepts:[],observationCount:1};
    expect(await allowsArchive(kv as never,{sessions:[session as import("../src/types.js").Session],
      summaries:[summary]})).toBe(false);
    expect(await allowsArchive(kv as never,{summaries:[summary]})).toBe(false);
  }
  expect(await move("observation","a",hidden.fingerprint)).toMatchObject({success:true});
  expect(await kv.get(KV.summaries,"s")).toMatchObject({title:"original"});
});

it.each([["one","two"],["two","one"],["one","one"],["two","two"]])(
  "preserves same-name canonical nodes (hide %s first, restore %s first)", async (hide,show) => {
    const {kv,move}=await graphFixture();
    const {persistGraphRecords}=await import("../src/state/graph-ingestion.js");
    const n=(await kv.get<import("../src/types.js").GraphNode>(KV.graphNodes,"a"))!;
    const key="concept|common";
    await persistGraphRecords(kv,["one","two"].map(id=>({...n,id,name:"common"})),[]);
    const other=(id:string)=>id==="one"?"two":"one";
    const fingerprints=new Map<string,string>();
    for (const id of [hide,other(hide)]) {
      const result=await move(id);
      expect(result.success).toBe(true);
      fingerprints.set(id,result.fingerprint);
    }
    for (const id of [show,other(show)]) expect(await move(id,fingerprints.get(id))).toMatchObject({success:true});
    expect(await kv.get(KV.graphNameIndex,key)).toBe("two");
    expect(await kv.get(KV.graphMembership,JSON.stringify([KV.graphNameIndex,key]))).toEqual({ids:["one","two"]});
  },
);

it("retains the canonical name after rebuilding only its direct index", async()=>{
  const {kv,move}=await graphFixture();
  const {persistGraphRecords}=await import("../src/state/graph-ingestion.js");
  const a=(await kv.get<import("../src/types.js").GraphNode>(KV.graphNodes,"a"))!;
  await persistGraphRecords(kv,[{...a,id:"middle"},{...a,id:"tail"}],[]);
  await kv.set(KV.graphNameIndex,"concept|a","middle");
  const hidden=await move("a");
  expect(hidden.success).toBe(true);
  expect(await kv.get(KV.graphNameIndex,"concept|a")).toBe("middle");
  expect((await move("a",hidden.fingerprint)).success).toBe(true);
  expect(await kv.get(KV.graphNameIndex,"concept|a")).toBe("middle");
});

it("never replaces a new name owner when restoring a noncanonical node",async()=>{
  const {kv,move}=await graphFixture();
  const {persistGraphRecords}=await import("../src/state/graph-ingestion.js");
  const a=(await kv.get<import("../src/types.js").GraphNode>(KV.graphNodes,"a"))!;
  await persistGraphRecords(kv,[{...a,id:"peer"}],[]);
  const hidden=await move("a");
  expect((await move("a",hidden.fingerprint)).success).toBe(true);
  expect(await kv.get(KV.graphNameIndex,"concept|a")).toBe("peer");
  const next=await move("peer");
  await persistGraphRecords(kv,[{...a,id:"new"}],[]);
  expect(await move("peer",next.fingerprint)).toMatchObject({success:false,error:"archive_conflict"});
  expect(await kv.get(KV.graphNameIndex,"concept|a")).toBe("new");
  expect(await kv.get(KV.graphNodes,"peer")).toBeNull();
});

it.each([true,false])("retains parallel membership and extraction owner on restore (canonical=%s)",async canonical => {
  const {kv,move} = await graphFixture();
  const {persistGraphRecords} = await import("../src/state/graph-ingestion.js");
  const edge = (await kv.get<import("../src/types.js").GraphEdge>(KV.graphEdges,"e"))!;
  await persistGraphRecords(kv,[],[{...edge,id:"second"},{...edge,id:"third"}]);
  if (canonical) await persistGraphRecords(kv,[],[{...edge,weight:2}]);
  const key = "a|b|uses";
  const members = JSON.stringify([KV.graphEdgeKey,key]);
  const before = await kv.get(KV.graphMembership,members);
  const owner = await kv.get(KV.graphEdgeKey,key);
  expect(owner).toBe(canonical ? "e" : "third");
  const hidden = await move("e");
  expect(await move("e",hidden.fingerprint)).toMatchObject({success:true});
  expect(await kv.get(KV.graphEdgeKey,key)).toBe(owner);
  expect(await kv.get(KV.graphMembership,members)).toEqual(before);
});

it.each(["e","parallel"])("restores both separately hidden original edges (%s hidden first)",async first=>{
  const {kv,move} = await graphFixture();
  const {persistGraphRecords} = await import("../src/state/graph-ingestion.js");
  const edge = await kv.get<import("../src/types.js").GraphEdge>(KV.graphEdges,"e");
  await persistGraphRecords(kv,[],[{...edge!,id:"parallel"}]);
  const second = first === "e" ? "parallel" : "e";
  const one = await move(first);
  const two = await move(second);
  expect([one.success,two.success]).toEqual([true,true]);
  expect(await move(first,one.fingerprint)).toMatchObject({success:true});
  expect(await move(second,two.fingerprint)).toMatchObject({success:true});
  expect(await kv.get(KV.graphEdgeKey,"a|b|uses")).toBe("parallel");
  expect(await kv.get(KV.graphMembership,JSON.stringify([KV.graphEdgeKey,"a|b|uses"]))).toMatchObject({ids:["e","parallel"]});
});

it("restores a parallel relationship that shared its key before archival", async () => {
  const {kv,move} = await graphFixture();
  const {persistGraphRecords} = await import("../src/state/graph-ingestion.js");
  const edge = await kv.get<import("../src/types.js").GraphEdge>(KV.graphEdges,"e");
  await persistGraphRecords(kv,[],[{...edge!,id:"parallel"}]);
  const hidden = await move("e");
  expect(hidden.success).toBe(true);
  expect(await move("e",hidden.fingerprint)).toMatchObject({success:true});
  for (const id of ["e","parallel"]) expect(await kv.get(KV.graphEdges,id)).toMatchObject({id});
});

it("rejects an archived relationship when a reimport owns its canonical key", async () => {
  const { kv, move } = await graphFixture();
  const { persistGraphRecords } = await import("../src/state/graph-ingestion.js");
  const edge = await kv.get<import("../src/types.js").GraphEdge>(KV.graphEdges,"e");
  const hidden = await move("e");
  expect(hidden.success).toBe(true);
  await persistGraphRecords(kv,[],[{...edge!,id:"replacement"}]);
  expect(await move("e",hidden.fingerprint)).toMatchObject({success:false});
  expect(await kv.get(KV.graphEdges,"e")).toBeNull();
  expect(await kv.get(KV.graphEdgeKey,"a|b|uses")).toBe("replacement");
});

it.each(["archive", "forget-plan", "forget"])("PR4-FIX-1 rejects unknown %s fields before dispatch", async route => {
  const { sdk, kv } = setup();
  registerApiTriggers(sdk as never, kv as never);
  const dispatch = vi.fn(async () => ({ success: true }));
  sdk.registerFunction("mem::" + route, dispatch);
  for (const body of [{sessionId: "s", extra: 1}, [], Object.create({sessionId: "s"})]) {
    expect(await sdk.trigger("api::" + route, { headers: {}, body })).toMatchObject({status_code:400});
  }
  expect(dispatch).not.toHaveBeenCalled();
});

it("PR4-FIX-1 emits closed schemas with required selectors", () => {
  const paths = JSON.parse(readFileSync("website/public/openapi.json","utf8")).paths;
  for (const route of ["archive","forget-plan","forget"]) {
    const { schema } = paths["/agentmemory/"+route].post.requestBody.content["application/json"];
    expect(schema.additionalProperties).toBe(false);
    if (route === "archive") {
      expect(schema.required).toEqual(expect.arrayContaining(["action","entityType","id","project","requestId"]));
      expect(schema.properties.action.enum).toEqual(["archive","restore"]);
    } else expect(schema.anyOf).toEqual(expect.arrayContaining([{required:["sessionId"]},{required:["memoryId"]}]));
  }
});

it.each(["moving", "restoring"])("holds graph replacement during an interrupted %s transition", async phase => {
  const { kv, move } = await graphFixture();
  const { replaceGraphGeneration, resetGraphGeneration, getGraphGeneration } = await import("../src/state/graph-generation.js");
  const show = phase === "restoring" ? (await move("a")).fingerprint : undefined;
  await kv.set(KV.sessions, "s", session);
  const before = await getGraphGeneration(kv);
  const original = kv.set.bind(kv);
  const fault = vi.spyOn(kv, "set").mockImplementation(async (scope, key, value) => {
    await original(scope, key, value);
    if (scope === KV.lifecycle && (value as { phase?: string })?.phase === phase) throw Error("power loss");
  });
  expect(await move("a", show)).toMatchObject({ success: false, error: "power loss" });
  fault.mockRestore();
  const replace = () => createImporter(kv)({
    exportData: { version: VERSION, exportedAt: new Date().toISOString(), sessions: [], memories: [], observations: {}, summaries: [] },
    strategy: "replace",
  });
  expect(await replace()).toMatchObject({ success: false, error: "archive_in_progress" });
  expect(await kv.get(KV.sessions, "s")).toMatchObject({ id: "s" });
  await expect(replaceGraphGeneration(kv, async () => {})).rejects.toThrow("archive_in_progress");
  await expect(resetGraphGeneration(kv, {})).rejects.toThrow("archive_in_progress");
  expect(await getGraphGeneration(kv)).toBe(before);
  expect(await move("a", show)).toMatchObject({ success: true });
  expect(await replace()).toMatchObject({ success: true });
  expect(await getGraphGeneration(kv)).not.toBe(before);
});

it.each(["delta", "records", "cascade", "archive"])("R4 prevents %s from stranding an interrupted graph archive", async writer => {
  const { kv, move } = await graphFixture();
  const { persistGraphDelta } = await import("../src/functions/graph.js");
  const { persistGraphRecords } = await import("../src/state/graph-ingestion.js");
  const { mutateIndexedGraphRecord } = await import("../src/state/graph-retrieval-index.js");
  const { resetGraphGeneration } = await import("../src/state/graph-generation.js");
  const node = (await kv.get<import("../src/types.js").GraphNode>(KV.graphNodes, "a"))!;
  const update = { ...node, sourceObservationIds: ["obs_fresh"] };
  const original = kv.set.bind(kv);
  const fault = vi.spyOn(kv, "set").mockImplementation(async (scope, key, value) => {
    await original(scope, key, value);
    if (scope === KV.lifecycle && (value as { phase?: string })?.phase === "moving") throw Error("power loss");
  });
  expect(await move("a")).toMatchObject({ success: false, error: "power loss" });
  fault.mockRestore();
  if (writer === "archive") {
    expect(await move("e")).toMatchObject({ success: false, error: "archive_in_progress" });
  } else {
    const write = writer === "delta" ? persistGraphDelta(kv, [update], [])
      : writer === "records" ? persistGraphRecords(kv, [update], [])
      : mutateIndexedGraphRecord(kv, "node", "a", () => update);
    await expect(write).rejects.toThrow("archive_in_progress");
  }
  expect(await kv.get(KV.graphNodes, "a")).toEqual(node);
  const hidden = await move("a");
  expect(hidden).toMatchObject({ success: true });
  expect(await move("a", hidden.fingerprint)).toMatchObject({ success: true });
  await persistGraphDelta(kv, [update], []);
  expect((await kv.get<import("../src/types.js").GraphNode>(KV.graphNodes, "a"))?.sourceObservationIds).toContain("obs_fresh");
  await resetGraphGeneration(kv, {});
});

it.each(["e", "a"])("R4 hides and restores %s in an edge-only or partial import", async id => {
  const { kv, move } = await graphFixture();
  const { persistGraphRecords } = await import("../src/state/graph-ingestion.js");
  const a = (await kv.get<import("../src/types.js").GraphNode>(KV.graphNodes, "a"))!;
  const e = (await kv.get<import("../src/types.js").GraphEdge>(KV.graphEdges, "e"))!;
  await persistGraphRecords(kv, id === "a" ? [a] : [], [e], { replace: true });
  const active = await (await import("../src/state/graph-generation.js")).pinGraphState(kv);
  const hidden = await move(id);
  expect(hidden).toMatchObject({ success: true });
  expect(await active.get(KV.graphEdges, "e")).toBeNull();
  expect(await move(id, hidden.fingerprint)).toMatchObject({ success: true });
  expect(await active.get(KV.graphEdges, "e")).toEqual(e);
  expect(await active.get(KV.graphNodes, "b")).toBeNull();
});

it("R4 does not bind an archived partial edge to a newly claimed endpoint", async () => {
  const { kv, move } = await graphFixture();
  const b = (await kv.get<import("../src/types.js").GraphNode>(KV.graphNodes, "b"))!;
  await kv.delete(KV.graphNodes, "b");
  const hidden = await move("e");
  expect(hidden).toMatchObject({ success: true });
  await kv.set(KV.graphNodes, "b", { ...b, name: "another node" });
  expect(await move("e", hidden.fingerprint)).toMatchObject({ success: false, error: "archive_conflict" });
  expect(await kv.get(KV.graphEdges, "e")).toBeNull();
});

it.each(["name", "type", "project", "createdAt", "deferred"])("binds an archived relationship to its original endpoint (%s)", async field => {
  const { kv, move } = await graphFixture();
  const { replaceGraphGeneration, pinGraphState } = await import("../src/state/graph-generation.js");
  const { persistGraphRecords } = await import("../src/state/graph-ingestion.js");
  const { a, b } = { a: await move("a"), b: field === "deferred" ? await move("b") : undefined };
  if (b) expect(await move("a", a.fingerprint)).toMatchObject({ success: true });
  const id = b ? "a" : "b";
  const other = (await kv.get<import("../src/types.js").GraphNode>(KV.graphNodes, id))!;
  const changed = field === "type" ? { type: "file" as const }
    : field === "project" ? { properties: { project: "elsewhere" } }
    : field === "createdAt" ? { createdAt: "2026-12-10T01:00:00.000Z" }
    : { name: "not-the-original" };
  await replaceGraphGeneration(kv, fresh => persistGraphRecords(fresh, [{ ...other, ...changed }], []));
  const active = await pinGraphState(kv);
  const restore = () => move(b ? "b" : "a", (b ?? a).fingerprint);
  expect(await restore()).toMatchObject({ success: false, error: "archive_conflict" });
  expect(await active.get(KV.graphEdges, "e")).toBeNull();
  expect(await active.get(KV.graphNodes, id)).toMatchObject(changed);
  await replaceGraphGeneration(kv, fresh => persistGraphRecords(fresh, [{ ...other, updatedAt: "2026-12-20T00:00:00Z" }], []));
  expect(await restore()).toMatchObject({ success: true });
  expect(await (await pinGraphState(kv)).get(KV.graphEdges, "e")).toMatchObject({ sourceNodeId: "a", targetNodeId: "b" });
});

it("PR4-FIX-2 restores shared edges after a graph replacement", async () => {
  const { kv, move } = await graphFixture();
  const { replaceGraphGeneration, pinGraphState } = await import("../src/state/graph-generation.js");
  const a = await move("a"), b = await move("b");
  await replaceGraphGeneration(kv,async () => {});
  expect(await move("a",a.fingerprint)).toMatchObject({success:true});
  const active = await pinGraphState(kv);
  expect(await active.get(KV.graphEdges,"e")).toBeNull();
  expect(await move("b",b.fingerprint)).toMatchObject({success:true});
  expect(await active.get(KV.graphEdges,"e")).toMatchObject({sourceNodeId:"a",targetNodeId:"b"});
});

it("PR4-FIX-3 refuses session starts during holds and after guarded deletion",async () => {
  const { kv,sdk,move,call }=archiveFixture();
  registerApiTriggers(sdk as never,kv as never);
  sdk.registerFunction("mem::context",async()=>({context:""}));
  const start=()=>sdk.trigger("api::session::start",{headers:{},body:{sessionId:"s",project:"p",cwd:"/test"}});
  await kv.set(KV.sessions,"s",session);
  const { fingerprint }=await move("session","s");
  expect(await start()).toMatchObject({status_code:409,body:{error:"archived_source",retryable:true}});
  expect(await kv.get(KV.sessions,"s")).toBeNull();
  expect(await move("session","s",fingerprint)).toMatchObject({success:true});
  await call("forget",{sessionId:"s",requestId:"forget"});
  expect(await start()).toMatchObject({status_code:409,body:{error:"replay_blocked",retryable:false}});
});

it.each(["receipt", "fence"])("R3 keeps queued captures until a durable deletion fence (%s)", async failure => {
  const { kv, call, post } = setup();
  await kv.set(KV.sessions, "s", session);
  const set = vi.mocked(kv.set).getMockImplementation()!;
  vi.mocked(kv.set).mockImplementation(async (s, k, v) => {
    if (s === scope) throw Error("capturing offline");
    return set(s, k, v);
  });
  expect(await post()).toMatchObject({ state: "retrying" });
  const pending = await kv.listKeys(KV.captureCodexInbox);
  expect(pending).toHaveLength(1);
  vi.mocked(kv.set).mockImplementation(async (s, k, v) => {
    if (failure === "fence" ? s === KV.captureSessionForgotten : s === KV.lifecycle && k.startsWith("forget:"))
      throw Error("write interrupted");
    return set(s, k, v);
  });
  const data = { sessionId: "s", requestId: "retry-queued" };
  expect(await call("forget", data)).toMatchObject({ success: false });
  expect(await kv.get(KV.captureSessionForgotten, "s")).toBeNull();
  expect(await kv.get(KV.sessions, "s")).toBeTruthy();
  expect(await kv.listKeys(KV.captureCodexInbox)).toEqual(pending);
  vi.mocked(kv.set).mockImplementation(set);
  expect(await call("forget", data)).toMatchObject({ success: true });
  expect(await kv.listKeys(KV.captureCodexInbox)).toHaveLength(0);
});

it("R3 resumes an unguarded deletion after removing the session header", async () => {
  const { kv, call, move } = archiveFixture();
  await kv.set(KV.sessions, "s", { ...session, title: "private title" });
  await kv.set(scope, "a", { id: "a", sessionId: "s", title: "private capture" });
  expect(await move("observation", "a")).toMatchObject({ success: true });
  vi.stubEnv("AGENTMEMORY_REPLAY_GUARD", "false");
  const vault = address("p", "metadata", "s");
  const del = vi.mocked(kv.delete).getMockImplementation()!;
  vi.mocked(kv.delete).mockImplementation(async (s, k) => {
    if (s === KV.archiveRows && k === vault) throw Error("cleanup interrupted");
    return del(s, k);
  });
  expect(await call("forget", { sessionId: "s" })).toMatchObject({ success: false });
  expect(await kv.get(KV.sessions, "s")).toBeNull();
  expect(await kv.get(KV.archiveRows, vault)).toBeTruthy();
  vi.mocked(kv.delete).mockImplementation(del);
  expect(await call("forget", { sessionId: "s" })).toMatchObject({ success: true });
  expect(await kv.listKeys(KV.archiveRows)).toHaveLength(0);
});

it.each(["before", "after"])("recovers a moving header after interruption %s the first vault write", async phase => {
  const {kv,move}=archiveFixture();
  await kv.set(KV.sessions,"s",{...session,title:"original",firstPrompt:"original",firstPromptAt:"2026-01-01"});
  await kv.set(scope,"a",{id:"a",sessionId:"s"});
  const set=vi.mocked(kv.set).getMockImplementation()!;
  vi.mocked(kv.set).mockImplementation(async(s,k,v)=>{
    if(s!==KV.archiveRows) return set(s,k,v);
    if(phase==="after") await set(s,k,v);
    throw Error("vault unavailable");
  });
  expect(await move("observation","a")).toMatchObject({success:false});
  vi.mocked(kv.set).mockImplementation(set);
  await kv.set(scope,"b",{id:"b",sessionId:"s"});
  await kv.set(KV.sessions,"s",{...session,title:"renamed",firstPrompt:"later prompt",firstPromptAt:"2026-01-02",observationCount:2});
  const hidden=await move("observation","a");
  expect(hidden).toMatchObject({success:true});
  expect(await kv.get(KV.lifecycle,address("p","observation","a","s"))).not.toHaveProperty("pendingHeader");
  expect(await kv.get(scope,"b")).toBeTruthy();
  expect(await move("observation","a",hidden.fingerprint)).toMatchObject({success:true});
  expect(await kv.get(KV.sessions,"s")).toMatchObject({title:"renamed",firstPrompt:"original",observationCount:2});
});

it.each(["restore", "reuse", "inferred-copy", "global-copy-heal", "global-copy-rebuild",
  "corrupt", "foreign-agent", "foreign-project"])(
  "consolidation retains only a verified hidden legacy version link (%s)", async kind => {
    const { kv, sdk, call, move } = archiveFixture();
    registerRelationsFunction(sdk as never, kv as never);
    registerConsolidateFunction(sdk as never, kv as never, {
      compress: async () => "<memory><type>fact</type><title>Shared</title><content>Combined</content></memory>",
    } as never);
    const at = "2026-03-01T00:00:00Z";
    const base = { project: "p", type: "fact" as const, title: "Shared", content: "Original", version: 1,
      sessionIds: [], files: [], strength: 7, concepts: [], createdAt: at, updatedAt: at, isLatest: false };
    const project = kind === "foreign-project" ? "q" : "p";
    await kv.set(KV.sessions, "s", { ...session, project, startedAt: at, observationCount: 3 });
    for (const id of ["a", "b", "c"]) {
      await kv.set(KV.observations("s"), id, { id, sessionId: "s", title: id, type: "decision",
        narrative: id, timestamp: at, concepts: ["auth"], importance: 8, facts: [], files: [] });
    }
    const { linkScope } = await import("../src/state/memory-utils.js");
    const globalCopy = kind.startsWith("global-copy-");
    const old = { ...base, id: "old", ...(kind === "foreign-agent" && { agentId: "other" }),
      ...(globalCopy && { project: undefined }),
      ...(kind === "inferred-copy" && { linkScope: linkScope({ ...base, id: "old", project: undefined }) }) };
    await kv.set(KV.memories, "old", old);
    await kv.set(KV.memories, "head", { ...base, project, id: "head", isLatest: true, content: "Second",
      version: 2, parentId: "old", supersedes: ["old"] });
    const moveOld = (fingerprint?: string) => globalCopy
      ? call("archive", { entityType: "memory", id: "old", project: "global",
        requestId: fingerprint ? "showOld" : "hideOld", action: fingerprint ? "restore" : "archive", fingerprint })
      : move("memory", "old", fingerprint);
    const hidden = await moveOld();
    expect(hidden.success).toBe(true);
    if (globalCopy) {
      await kv.set(KV.memories, "old", { ...old, project: "q", isLatest: true, linkScope: linkScope(old) });
    }
    if (kind === "reuse") await kv.set(KV.memories, "old", { ...base, id: "old", project: "q", content: "Different" });
    if (kind === "inferred-copy") await kv.set(KV.memories, "old", { ...old, project: "q" });
    if (kind === "corrupt") {
      const vault = digest([address("p", "memory", "old"), hidden.fingerprint, KV.memories, "old"]);
      expect(await kv.get(KV.archiveRows, vault)).toBeTruthy();
      await kv.set(KV.archiveRows, vault, { ...base, id: "old", content: "Changed" });
    }
    expect(await call("consolidate", { project, minObservations: 1 })).toMatchObject({ consolidated: 1 });
    const latest = (await kv.list<Memory>(KV.memories)).find(m => m.isLatest && m.project === project)!;
    const history = async () => (await call("get-related", { memoryId: latest.id, maxHops: 1 }))
      .results.map((hit: {memory: Memory}) => hit.memory.id).sort();
    expect.soft(await history()).toEqual(["head"]);
    if (globalCopy) {
      if (kind === "global-copy-heal") {
        registerDiagnosticsFunction(sdk as never, kv as never);
        await call("heal", { categories: ["memories"] });
      } else {
        await rebuildKeywordIndex(kv as never);
        const { withKeyedLock } = await import("../src/state/keyed-mutex.js");
        await withKeyedLock("mem:remember", async () => {});
      }
      expect(await kv.get(KV.memories, "old")).toMatchObject({ project: "q", isLatest: true });
    }
    if (kind === "corrupt" || kind.startsWith("foreign")) {
      expect(latest.supersedes).not.toContain("old");
      return;
    }
    if (globalCopy || kind === "reuse" || kind === "inferred-copy") await kv.delete(KV.memories, "old");
    expect(await moveOld(hidden.fingerprint)).toMatchObject({ success: true });
    expect(await history()).toEqual(["head", "old"]);
    await kv.set(KV.memories, "old", { ...base, id: "old", content: "Reuse after restoration" });
    expect(await history()).toEqual(["head"]);
  },
);

it("allows edits, relations and access on a live ID reused in another project without losing the original hold", async () => {
  const { kv, sdk, call, move } = archiveFixture();
  registerRelationsFunction(sdk as never, kv as never);
  await kv.set(KV.memories, "m", { id: "m", project: "p", content: "archived" });
  const hidden = await move("memory", "m");
  expect(hidden.success).toBe(true);
  const now = new Date().toISOString();
  const other = { project: "q", type: "fact", title: "live", content: "other", relatedIds: [],
    version: 1, strength: 1, createdAt: now, updatedAt: now, sessionIds: [], files: [], concepts: [] };
  for (const id of ["m", "base"]) await kv.set(KV.memories, id, { ...other, id });
  await recordAccess(kv as never, "m", 42);
  expect.soft(await kv.get(KV.accessLog, "m")).toMatchObject({ count: 1 });
  expect.soft(await call("relate", {sourceId:"base",targetId:"m",type:"related"})).toMatchObject({success:true});
  expect.soft((await call("get-related", { memoryId: "base" })).results).toHaveLength(1);
  const evolved = await call("evolve", { memoryId: "m", newContent: "edited" });
  expect(evolved.success).toBe(true);
  for (const [memoryId, target] of [["m",evolved.memory.id],[evolved.memory.id,"m"]]) {
    expect.soft((await call("get-related",{memoryId})).results).toEqual(
      expect.arrayContaining([expect.objectContaining({memory:expect.objectContaining({id:target})})]),
    );
  }
  expect((await move("memory", "m", hidden.fingerprint)).success).toBe(false);
  expect(await kv.get(KV.lifecycle, address("p", "memory", "m"))).toMatchObject({fingerprint:hidden.fingerprint});
});

async function reusedMemoryFixture() {
  const { kv, sdk, call, move } = archiveFixture();
  registerRelationsFunction(sdk as never, kv as never);
  registerDiagnosticsFunction(sdk as never, kv as never);
  const stamp = "2026-01-01T00:00:00.000Z";
  const fields = { type: "fact", title: "Shared title", content: "archived", isLatest: true,
    version: 1, strength: 1, createdAt: stamp, updatedAt: stamp, sessionIds: [], files: [], concepts: [] };
  await kv.set(KV.memories, "m", { ...fields, id: "m", project: "p" });
  await kv.set(KV.memories, "base", { ...fields, id: "base", project: "p" });
  // A pre-upgrade relation has no endpoint owner tags.
  await kv.set(KV.relations, "legacy", {sourceId:"base",targetId:"m",confidence:0.99,type:"related"});
  const hidden = await move("memory", "m");
  expect(hidden.success).toBe(true);
  const replace = async (project: string | undefined) =>
    kv.set(KV.memories, "m", { ...fields, id:"m", project, content:"replacement" });
  await replace("q");
  const restore = async () => {
    await kv.delete(KV.memories, "m");
    expect((await move("memory","m",hidden.fingerprint)).success).toBe(true);
  };
  return {kv, call, replace, restore};
}

it.each(["q", undefined])("keeps restored memories current after a replacement edit in %s", async project => {
  const {kv,call,replace,restore} = await reusedMemoryFixture();
  await replace(project);
  const next = await call("evolve",{memoryId:"m",newContent:"a separate memory"});
  expect(next.success).toBe(true);
  await restore();
  const report = await call("diagnose", {categories:["memories"]});
  expect.soft(report.checks).not.toContainEqual(expect.objectContaining({name:"memory-stale-latest:m"}));
  await rebuildKeywordIndex(kv as never);
  const {withKeyedLock} = await import("../src/state/keyed-mutex.js");
  await withKeyedLock("mem:remember", async () => {});
  expect.soft(getSearchIndex().has("m")).toBe(true);
  expect.soft(await kv.get(KV.memories,"m")).toMatchObject({project:"p",isLatest:true});
  await call("heal", {categories:["memories"]});
  expect.soft(await kv.get(KV.memories,"m")).toMatchObject({project:"p",isLatest:true});
  for (const memoryId of ["m",next.memory.id]) {
    const stale = memoryId === "m" ? next.memory.id : "m";
    expect.soft((await call("get-related",{memoryId})).results)
      .not.toContainEqual(expect.objectContaining({memory: expect.objectContaining({id: stale})}));
  }
});

it("scores only the current relation between reused endpoints in either direction", async () => {
  const {call,restore} = await reusedMemoryFixture();
  expect((await call("relate",{sourceId:"m",targetId:"base",type:"related",confidence:0.1})).success).toBe(true);
  for (const memoryId of ["base","m"]) {
    expect.soft((await call("get-related",{memoryId,minConfidence:0.8})).results).toEqual([]);
    expect.soft((await call("get-related",{memoryId})).results).toMatchObject([{confidence:0.1}]);
  }
  await restore();
  expect((await call("get-related",{memoryId:"base"})).results).toMatchObject([{confidence:0.99}]);
});

it.each(["prior","next"])("traverses pre-upgrade scoped adoption with an unscoped %s", async side => {
  const {kv,sdk,call} = archiveFixture();
  registerRelationsFunction(sdk as never,kv as never);
  const common = {type:"fact",title:"Adopted",content:"source",concepts:[],files:[],sessionIds:[],
    createdAt:"2026-01-01T00:00:00Z",updatedAt:"2026-01-02T00:00:00Z",strength:2};
  await kv.set(KV.memories,"m",{...common,id:"m",version:1,isLatest:false,project:side==="prior"?undefined:"p"});
  await kv.set(KV.memories,"n",{...common,id:"n",version:2,isLatest:true,parentId:"m",supersedes:["m"],
    project:side==="next"?undefined:"p"});
  const read=await call("get-related",{memoryId:"n",maxHops:1});
  expect(read.results).toContainEqual(expect.objectContaining({memory:expect.objectContaining({id:"m"})}));
});

it.each([undefined, "p"].flatMap(project => ["same", "different owner", "reused id", "different agent"]
  .map(scenario => ({ project, scenario }))))(
  "links a skipped version only to the original copy ($project, $scenario)", async ({ project, scenario }) => {
    const source = archiveFixture(), target = archiveFixture();
    for (const f of [source, target]) registerRelationsFunction(f.sdk as never, f.kv as never);
    const time = "2026-01-01T00:00:00Z";
    const original = {id:"m", project, title:"Original", content:"first version", type:"fact", version:1,
      createdAt:time, updatedAt:time, sessionIds:[], concepts:[], files:[], strength:2, isLatest:true};
    await source.kv.set(KV.memories, "m", {...original});
    const next = await source.call("evolve", {memoryId:"m", newContent:"second version"});
    expect(next.success).toBe(true);
    const retained = {...original, updatedAt:"2026-01-02T00:00:00Z",
      ...(scenario === "different owner" && {project:"q"}),
      ...(scenario === "reused id" && {content:"new occupant"}),
      ...(scenario === "different agent" && {agentId:"unrelated"})};
    await target.kv.set(KV.memories, "m", retained);
    const result = await createImporter(target.kv as never)({strategy:"skip", exportData:{
      version:VERSION, sessions:[], summaries:[], observations:{},
      memories:await source.kv.list(KV.memories),
    } as never});
    expect(result).toMatchObject({success:true});
    expect(await target.kv.get(KV.memories, "m")).toEqual(retained);
    const related = await target.call("get-related", {memoryId:next.memory.id, maxHops:1});
    expect.soft(related.results.map((hit:{memory:{id:string}}) => hit.memory.id)).toEqual(scenario === "same" ? ["m"] : []);
    await rebuildKeywordIndex(target.kv as never);
    const {withKeyedLock} = await import("../src/state/keyed-mutex.js");
    await withKeyedLock("mem:remember", async () => {});
    expect(await target.kv.get(KV.memories, "m")).toMatchObject({isLatest:scenario !== "same"});
  },
);

it("keeps scoped links across edits but not a same-project ID replacement on merge", async () => {
  const {kv, sdk, call} = archiveFixture();
  registerRelationsFunction(sdk as never, kv as never);
  const stamp = "2026-01-01T00:00:00Z";
  const original = {id:"m", project:"p", title:"Original", content:"first", type:"fact", version:1,
    createdAt:stamp, updatedAt:stamp, sessionIds:[], concepts:[], files:[], strength:2, isLatest:true};
  await kv.set(KV.memories, "m", original);
  await kv.set(KV.memories, "b", {...original, id:"b"});
  expect(await call("relate", {sourceId:"m", targetId:"b", type:"related"})).toMatchObject({success:true});
  const next = await call("evolve", {memoryId:"m", newContent:"second"});
  const linked = async (memoryId:string, other:string) =>
    (await call("get-related", {memoryId,maxHops:1})).results.some((hit:{memory:{id:string}}) => hit.memory.id === other);
  const merge = (content:string) => createImporter(kv as never)({strategy:"merge", exportData:{
    version:VERSION, sessions:[], summaries:[], observations:{}, memories:[{...original,content}],
  } as never});
  for (const content of ["first", "replacement"]) {
    expect(await merge(content)).toMatchObject({success:true});
    for (const id of ["b", next.memory.id]) {
      expect.soft(await linked(id, "m")).toBe(content === "first");
      expect.soft(await linked("m", id)).toBe(content === "first");
    }
    expect(await linked(next.memory.id, "b")).toBe(true);
    await rebuildKeywordIndex(kv as never);
    const {withKeyedLock} = await import("../src/state/keyed-mutex.js");
    await withKeyedLock("mem:remember", async () => {});
    expect.soft(await kv.get(KV.memories, "m")).toMatchObject({isLatest:content !== "first"});
  }
});

it.each(["p", "global", undefined])("reads and repairs legacy project-name tags for %s after links become version-specific", async project => {
  const {kv, sdk, call} = archiveFixture();
  registerRelationsFunction(sdk as never, kv as never);
  const stamp = "2026-01-01T00:00:00Z";
  const row = {project:"p", title:"Existing", content:"first", type:"fact", version:1,
    createdAt:stamp, updatedAt:stamp, sessionIds:[], concepts:[], files:[], strength:2, isLatest:true};
  await kv.set(KV.memories, "m", {...row, project, id:"m"});
  await kv.set(KV.memories, "n", {...row, id:"n", version:2, content:"second",
    parentId:"m", supersedes:["m"], supersededProjects:{m:project ?? "global"}});
  expect((await call("get-related", {memoryId:"n",maxHops:1})).results).toMatchObject([{memory:{id:"m"}}]);
  await rebuildKeywordIndex(kv as never);
  const {withKeyedLock} = await import("../src/state/keyed-mutex.js");
  await withKeyedLock("mem:remember", async () => {});
  expect(await kv.get(KV.memories, "m")).toMatchObject({isLatest:false});
});

it.each(["heal","rebuild"])("keeps a legacy global tag from demoting a reused unscoped ID via %s",async repair=>{
  const {kv,sdk,call,move}=archiveFixture();
  registerRelationsFunction(sdk as never,kv as never);
  registerDiagnosticsFunction(sdk as never,kv as never);
  const stamp="2026-01-01T00:00:00Z";
  const row={title:"Prior",type:"fact",version:1,createdAt:stamp,updatedAt:stamp,
    sessionIds:[],concepts:[],files:[],strength:2,isLatest:true};
  await kv.set(KV.memories,"m",{...row,id:"m",project:"p",content:"inferred first",isLatest:false});
  await kv.set(KV.memories,"n",{...row,id:"n",project:"p",content:"next",version:2,parentId:"m",
    supersedes:["m"],supersededProjects:{m:"global"}});
  expect((await move("memory","m")).success).toBe(true);
  await kv.set(KV.memories,"m",{...row,id:"m",content:"independent"});
  if (repair==="heal") await call("heal",{categories:["memories"]});
  else {
    await rebuildKeywordIndex(kv as never);
    const {withKeyedLock}=await import("../src/state/keyed-mutex.js");
    await withKeyedLock("mem:remember",async()=>{});
  }
  expect(await kv.get(KV.memories,"m")).toMatchObject({isLatest:true,content:"independent"});
  expect((await call("get-related",{memoryId:"n",maxHops:1})).results).toEqual([]);
  // A skip import may retain the unbound copy and add its real successor.
  // The historical occupant's tag must not hide that second, valid path.
  const {linkScope}=await import("../src/state/memory-utils.js");
  const current=await kv.get<import("../src/types.js").Memory>(KV.memories,"m");
  await kv.set(KV.memories,"z",{...row,id:"z",content:"independent next",version:2,parentId:"m",
    supersedes:["m"],supersededProjects:{m:linkScope(current!)}});
  if (repair==="heal") await call("heal",{categories:["memories"]});
  else {
    await rebuildKeywordIndex(kv as never);
    const {withKeyedLock}=await import("../src/state/keyed-mutex.js");
    await withKeyedLock("mem:remember",async()=>{});
  }
  expect(await kv.get(KV.memories,"m")).toMatchObject({isLatest:false,content:"independent"});
});

it.each(["heal", "rebuild"])("keeps an inferred version link distinct from an unrelated archive during %s", async repair => {
  const { kv, sdk, call, move } = archiveFixture();
  registerRelationsFunction(sdk as never, kv as never);
  registerDiagnosticsFunction(sdk as never, kv as never);
  const { linkScope } = await import("../src/state/memory-utils.js");
  const stamp = "2026-03-01T00:00:00Z";
  const original = { id: "m", title: "Prior", type: "fact" as const, content: "Separate", version: 1,
    createdAt: stamp, updatedAt: stamp, sessionIds: [], concepts: [], files: [], strength: 2, isLatest: true };
  await kv.set(KV.memories, "m", { ...original, project: "p", content: "Archived owner" });
  expect((await move("memory", "m")).success).toBe(true);
  const binding = linkScope(original);
  await kv.set(KV.memories, "m", { ...original, project: "q", linkScope: binding });
  await kv.set(KV.memories, "n", { ...original, id: "n", content: "Next", project: "q", version: 2,
    parentId: "m", supersedes: ["m"], supersededProjects: { m: binding } });
  if (repair === "heal") await call("heal", { categories: ["memories"] });
  else {
    await rebuildKeywordIndex(kv as never);
    const { withKeyedLock } = await import("../src/state/keyed-mutex.js");
    await withKeyedLock("mem:remember", async () => {});
  }
  expect.soft(await kv.get(KV.memories, "m")).toMatchObject({ project: "q", isLatest: false });
  expect((await call("get-related", { memoryId: "n", maxHops: 1 })).results)
    .toContainEqual(expect.objectContaining({ memory: expect.objectContaining({ id: "m", project: "q" }) }));
});

it("does not traverse a legacy adoption through a different archived owner", async () => {
  const {kv,sdk,call,move} = archiveFixture();
  registerRelationsFunction(sdk as never,kv as never);
  const prior = {id:"m",project:"p",content:"predecessor",isLatest:false};
  await kv.set(KV.memories,"m",prior);
  await kv.set(KV.memories,"n",{id:"n",isLatest:true,parentId:"m",supersedes:["m"]});
  const read = async () => (await call("get-related",{memoryId:"n",maxHops:1})).results;
  expect(await read()).toHaveLength(1);
  expect((await move("memory","m")).success).toBe(true);
  await kv.set(KV.memories,"m",{...prior,project:"q",content:"unrelated"});
  expect(await read()).toEqual([]);
});

it("preserves existing global link tags through a new relation and project inference", async () => {
  const {kv,sdk,call} = archiveFixture();
  registerRelationsFunction(sdk as never,kv as never);
  const common = {type:"fact",title:"Memory",content:"old",concepts:[],files:[],sessionIds:[]};
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  await kv.set(KV.memories,"m",{...common,id:"m",sessionIds:["s"],isLatest:false});
  await kv.set(KV.memories,"n",{...common,id:"n",project:"p",isLatest:true,parentId:"m",
    supersedes:["m"],supersededProjects:{m:"global"}});
  await kv.set(KV.memories,"b",{...common,id:"b",project:"q"});
  await kv.set(KV.memories,"c",{...common,id:"c",project:"q"});
  await kv.set(KV.relations,"old",{sourceId:"m",targetId:"b",sourceProject:"global",
    targetProject:"q",confidence:0.9,type:"related"});
  const check = async () => {
    for (const id of ["n","b"]) {
      const response=await call("get-related",{memoryId:id,maxHops:1});
      expect.soft(response.results).toContainEqual(expect.objectContaining({memory:expect.objectContaining({id:"m"})}));
    }
  };
  await check();
  expect((await call("relate",{sourceId:"m",targetId:"c",type:"related",confidence:0.3})).success).toBe(true);
  await check();
  await inferMemoryProjects(kv as never);
  await check();
});

it.each([undefined,"global"])("keeps inferred relationships without donating them to a reused %s ID", async project => {
  const {kv,sdk,call,move} = archiveFixture();
  registerRelationsFunction(sdk as never,kv as never);
  const stamp="2026-01-01T00:00:00Z";
  const common={title:"Inference",content:"start",isLatest:true,type:"fact",strength:2,version:1,
    concepts:[],files:[],createdAt:stamp,updatedAt:stamp,sessionIds:[]};
  await kv.set(KV.sessions,"assigned",{id:"assigned",project:"p"});
  await kv.set(KV.memories,"m",{...common,id:"m",sessionIds:["assigned"]});
  await kv.set(KV.memories,"b",{...common,id:"b",project:"q"});
  const link=async(confidence:number) => call("relate",{sourceId:"m",targetId:"b",type:"related",confidence});
  const score=async(id:string,other:string)=> (await call("get-related",{memoryId:id,maxHops:1}))
    .results.find((r:{memory:{id:string}})=>r.memory.id===other)?.confidence;
  expect((await link(0.99)).success).toBe(true);
  const evolved=await call("evolve",{memoryId:"b",newContent:"next"});
  await inferMemoryProjects(kv as never);
  expect(await kv.get(KV.memories,"m")).toMatchObject({project:"p"});
  expect.soft(await score("m","b")).toBe(0.99);
  expect.soft(await score("b","m")).toBe(0.99);
  expect.soft(await score(evolved.memory.id,"m")).toBeDefined();
  const hidden=await move("memory","m");
  expect(hidden.success).toBe(true);
  await kv.set(KV.memories,"m",{...common,id:"m",content:"independent",project});
  expect.soft(await score("b","m")).toBeUndefined();
  expect.soft(await score(evolved.memory.id,"m")).toBeUndefined();
  await link(0.1);
  expect.soft(await score("b","m")).toBe(0.1);
  expect.soft(await score("m","b")).toBe(0.1);
  // Remove both replacement-owned slots. A live access log would
  // intentionally block restore of the archived owner's log.
  const {withKeyedLock} = await import("../src/state/keyed-mutex.js");
  await withKeyedLock("mem:access:m", async () => {
    await kv.delete(KV.accessLog,"m");
  });
  await kv.delete(KV.memories,"m");
  expect((await move("memory","m",hidden.fingerprint)).success).toBe(true);
  expect.soft(await score("b","m")).toBe(0.99);
  expect.soft(await score(evolved.memory.id,"m")).toBeDefined();
});

it.each([
  ["heal", "before"], ["heal", "after"], ["rebuild", "before"], ["rebuild", "after"],
])("does not demote a replacement during %s with inference %s evolution", async (repair, timing) => {
  const {kv,sdk,call,move} = archiveFixture();
  registerRelationsFunction(sdk as never,kv as never);
  registerDiagnosticsFunction(sdk as never,kv as never);
  const stamp="2026-01-01T00:00:00Z";
  const base={id:"m",title:"Inference",content:"start",isLatest:true,type:"fact",strength:2,version:1,
    concepts:[],files:[],createdAt:stamp,updatedAt:stamp,sessionIds:["assigned"]};
  await kv.set(KV.sessions,"assigned",{id:"assigned",project:"p"});
  await kv.set(KV.memories,"m",base);
  if (timing === "before") await inferMemoryProjects(kv as never);
  const next = await call("evolve",{memoryId:"m",newContent:"next"});
  if (timing === "after") await inferMemoryProjects(kv as never);
  expect(next.success).toBe(true);
  expect((await call("get-related",{memoryId:next.memory.id,maxHops:1})).results)
    .toContainEqual(expect.objectContaining({memory:expect.objectContaining({id:"m",project:"p"})}));
  expect((await move("memory","m")).success).toBe(true);
  await kv.set(KV.memories,"m",{...base,content:"replacement",sessionIds:[]});
  if (repair==="heal") await call("heal",{categories:["memories"]});
  else {
    await rebuildKeywordIndex(kv as never);
    const {withKeyedLock} = await import("../src/state/keyed-mutex.js");
    await withKeyedLock("mem:remember", async () => {});
  }
  expect(await kv.get(KV.memories,"m")).toMatchObject({content:"replacement",isLatest:true});
  expect((await call("get-related",{memoryId:next.memory.id,maxHops:1})).results).toEqual([]);
});

it("keeps a pre-upgrade unscoped link inherited from a previous version within one hop", async () => {
  const {kv,sdk,call} = archiveFixture();
  registerRelationsFunction(sdk as never,kv as never);
  const stamp = "2026-01-01T00:00:00.000Z";
  const fields = {type:"fact",title:"Legacy",content:"original",isLatest:true,
    version:1,strength:1,createdAt:stamp,updatedAt:stamp,sessionIds:[],files:[],concepts:[]};
  await kv.set(KV.memories,"b",{...fields,id:"b",project:"q",relatedIds:["m"]});
  await kv.set(KV.memories,"m",{...fields,id:"m",relatedIds:["b"]});
  await kv.set(KV.relations,"legacy",{sourceId:"m",targetId:"b",confidence:0.7,type:"related"});
  const evolved = await call("evolve",{memoryId:"b",newContent:"next"});
  const read = await call("get-related",{memoryId:evolved.memory.id,maxHops:1});
  expect(read.results).toContainEqual(expect.objectContaining({memory:expect.objectContaining({id:"m"})}));
});

it("does not reattach a replacement's inherited relatedIds to a restored row", async () => {
  const {kv,call,restore} = await reusedMemoryFixture();
  const other = await kv.get<object>(KV.memories,"m");
  await kv.set(KV.memories,"b",{...other,id:"b"});
  await call("relate",{sourceId:"m",targetId:"b",type:"related",confidence:0.1});
  const evolved = await call("evolve",{memoryId:"b",newContent:"v2"});
  const read = () => call("get-related",{memoryId:evolved.memory.id,maxHops:1});
  expect.soft((await read()).results).toContainEqual(expect.objectContaining({memory:expect.objectContaining({id:"m",project:"q"})}));
  await restore();
  expect.soft((await read()).results).not.toContainEqual(expect.objectContaining({memory:expect.objectContaining({id:"m"})}));
});

it("finds a reused ancestor named in supersedes within one hop", async () => {
  const {call} = await reusedMemoryFixture();
  const first = await call("evolve",{memoryId:"m",newContent:"v2"});
  const next = await call("evolve",{memoryId:first.memory.id,newContent:"v3"});
  expect(next.memory.supersedes).toEqual([first.memory.id,"m"]);
  expect((await call("get-related",{memoryId:next.memory.id,maxHops:1})).results).toContainEqual(
    expect.objectContaining({memory: expect.objectContaining({id:"m",project:"q"}),hop:1}),
  );
});

it("does not follow stale project links to a reused memory ID", async () => {
  const {kv, sdk, call, move}=archiveFixture();
  registerRelationsFunction(sdk as never,kv as never);
  await kv.set(KV.memories,"base",{id:"base",project:"p",relatedIds:["m"]});
  await kv.set(KV.memories,"m",{id:"m",project:"p",content:"archived"});
  await kv.set(KV.relations,"r",{sourceId:"base",targetId:"m",confidence:1,type:"related"});
  expect((await move("memory","m")).success).toBe(true);
  await kv.set(KV.memories,"m",{id:"m",project:"q",content:"independent"});
  for (const memoryId of ["base","m"]) expect.soft((await call("get-related",{memoryId})).results).toEqual([]);
});

it("keeps access fenced across projects when moving a memory failed between row and log deletion", async () => {
  const {kv,move}=archiveFixture();
  await kv.set(KV.memories,"m",{id:"m",project:"p"});
  const log={memoryId:"m",count:3,recent:[17],lastAt:"2026-01-01T00:00:00Z"};
  await kv.set(KV.accessLog,"m",log);
  const del=vi.mocked(kv.delete).getMockImplementation()!;
  vi.mocked(kv.delete).mockImplementation(async(s,k)=>{
    if(s===KV.accessLog) throw Error("log locked");
    return del(s,k);
  });
  expect((await move("memory","m")).success).toBe(false);
  vi.mocked(kv.delete).mockImplementation(del);
  expect(await kv.get(KV.memories,"m")).toBeNull();
  const reused={id:"m",project:"q"};
  expect.soft(await allowsArchive(kv as never,{memories:[reused as never]})).toBe(false);
  await kv.set(KV.memories,"m",reused);
  await recordAccess(kv as never,"m",45);
  expect(await kv.get(KV.accessLog,"m")).toEqual(log);
});

it.each([KV.memories, KV.accessLog])("fences access through an interrupted %s restore",async failScope=>{
  const {kv,sdk,call,move}=archiveFixture();
  registerRelationsFunction(sdk as never,kv as never);
  await kv.set(KV.memories,"base",{id:"base",project:"p",relatedIds:["m"]});
  await kv.set(KV.memories,"m",{id:"m",project:"p",content:"visible only after commit"});
  const log={memoryId:"m",count:3,recent:[17],lastAt:"2026-01-01T00:00:00Z"};
  await kv.set(KV.accessLog,"m",log);
  const {fingerprint}=await move("memory","m");
  await recordAccess(kv as never,"m");
  expect(await kv.get(KV.accessLog,"m")).toBeNull();
  const set=vi.mocked(kv.set).getMockImplementation()!;
  vi.mocked(kv.set).mockImplementation(async(s,k,v)=>{
    const result=await set(s,k,v);
    if(s===failScope && k==="m") throw Error("reply lost");
    return result;
  });
  expect(await move("memory","m",fingerprint)).toMatchObject({success:false});
  vi.mocked(kv.set).mockImplementation(set);
  expect((await call("get-related",{memoryId:"base"})).results).toEqual([]);
  expect(await call("relate",{sourceId:"base",targetId:"m",type:"related"})).toMatchObject({success:false});
  await recordAccess(kv as never,"m");
  expect(await kv.get(KV.accessLog,"m")).toEqual(failScope===KV.accessLog?log:null);
  expect(await move("memory","m",fingerprint)).toMatchObject({success:true});
  expect(await kv.get(KV.accessLog,"m")).toEqual(log);
  await recordAccess(kv as never,"m");
  expect(await kv.get(KV.accessLog,"m")).toMatchObject({count:4});
});

it.each([false,true])("keeps the original first prompt and agent title (lost mask reply %s)",async lost=>{
  const {kv,move}=archiveFixture();
  const before="2026-01-01T00:00:00Z", later="2026-01-02T00:00:00Z";
  const original={...session,title:"agent chosen",agentTitleAt:before,firstPrompt:"original request",firstPromptAt:before};
  await kv.set(KV.sessions,"s",original);
  await kv.set(scope,"a",{id:"a",sessionId:"s"});
  const set=vi.mocked(kv.set).getMockImplementation()!;
  if (lost) vi.mocked(kv.set).mockImplementation(async(s,k,v)=>{
    const result=await set(s,k,v);
    if(s===KV.sessions) throw Error("mask reply lost");
    return result;
  });
  const first=await move("observation","a");
  expect(first.success).toBe(!lost);
  vi.mocked(kv.set).mockImplementation(set);
  const masked=await kv.get<typeof original>(KV.sessions,"s");
  expect(masked?.firstPrompt).toBeUndefined();
  const {takeFromPrompt}=await import("../src/functions/session-title.js");
  await kv.set(KV.sessions,"s",{...masked,...takeFromPrompt(masked!,"Implement the new search page for users",later)});
  const archived=lost ? await move("observation","a") : first;
  expect(archived).toMatchObject({success:true});
  expect(await move("observation","a",archived.fingerprint)).toMatchObject({success:true});
  expect(await kv.get(KV.sessions,"s")).toMatchObject({
    title:"agent chosen",agentTitleAt:before,firstPrompt:"original request",firstPromptAt:before,observationCount:1,
  });
});

it("R3 masks only private fields when retrying an interrupted observation archive", async () => {
  const { kv, move } = archiveFixture();
  const header = { ...session, title: "private", commitShas: ["before"] };
  await kv.set(KV.sessions, "s", header);
  await kv.set(scope, "a", { id: "a", sessionId: "s" });
  const set = vi.mocked(kv.set).getMockImplementation()!;
  vi.mocked(kv.set).mockImplementation(async (s, k, v) => {
    if (s === KV.sessions) throw Error("header interrupted");
    return set(s, k, v);
  });
  expect(await move("observation", "a")).toMatchObject({ success: false });
  vi.mocked(kv.set).mockImplementation(set);
  const updated = { ...header, commitShas: ["before", "after"],
    title: "resumed", firstPrompt: "resumed prompt", summary: "current summary" };
  await kv.set(KV.sessions, "s", updated);
  const archived = await move("observation", "a");
  expect(archived).toMatchObject({ success: true });
  expect(await kv.get(KV.sessions, "s")).toMatchObject({ commitShas: updated.commitShas, observationCount: 0 });
  expect(await kv.get(KV.sessions, "s")).not.toHaveProperty("title");
  expect(await move("observation", "a", archived.fingerprint)).toMatchObject({ success: true });
  expect(await kv.get(KV.sessions, "s")).toMatchObject(updated);
});

it("keeps Codex bootable when capture refills a session during an observation hold", async () => {
  vi.stubEnv("MAX_OBS_PER_SESSION","5000");
  const { checkTurnCapacity } = await import("../src/functions/observe.js");
  const {kv,move}=archiveFixture();
  await kv.set(KV.sessions,"s",session);
  await kv.set(scope,"a",{id:"a",sessionId:"s",title:"hidden"});
  const hidden=await move("observation","a");
  expect(hidden.success).toBe(true);
  for (let i=0;i<5000;i++) await kv.set(scope,String(i),{id:String(i),sessionId:"s"});
  const before=count(kv);
  expect(await move("observation","a",hidden.fingerprint)).toMatchObject({success:false,error:"session_capacity"});
  expect(count(kv)).toBe(before);
  await kv.delete(scope,"0");
  expect(await move("observation","a",hidden.fingerprint)).toMatchObject({success:true});
  await checkTurnCapacity({listKeys:kv.listKeys,count:async key=>(await kv.listKeys(key)).length},5000);
  expect(await kv.get(KV.sessions,"s")).toMatchObject({observationCount:5000});
});

it("keeps a held observation's session through stale cleanup", async () => {
  const {kv,sdk,call,move} = archiveFixture();
  registerEvictFunction(sdk as never,kv as never);
  await kv.set(KV.sessions,"s",{...session,status:"completed",startedAt:"2020-01-01T00:00:00Z"});
  await kv.set(scope,"a",{id:"a",sessionId:"s",title:"private"});
  const hidden = await move("observation","a");
  expect(hidden.success).toBe(true);
  expect(await call("evict",{dryRun:true})).toMatchObject({staleSessions:0});
  expect(await call("evict",{})).toMatchObject({staleSessions:0});
  expect(await move("observation","a",hidden.fingerprint)).toMatchObject({success:true});
});

it.each(["single","bulk"])("guards %s governance memory deletion against backup replay", async mode => {
  const {kv,sdk,call} = archiveFixture();
  registerGovernanceFunction(sdk as never,kv as never);
  const memory = {id:"m",project:"p",content:"old"};
  await kv.set(KV.memories,"m",memory);
  const result = mode === "single" ? await call("governance-delete",{memoryIds:["m"]})
    : await call("governance-bulk",{project:"p"});
  expect(result).toMatchObject({success:true,deleted:1});
  expect(await kv.get(KV.lifecycle,address("p","memory","m"))).toMatchObject({op:expect.stringMatching(/^forget:/)});
  expect(await allowsArchive(kv as never,{memories:[memory as never]})).toBe(false);
});

it("keeps the masked first prompt when renamed after the last hold",async()=>{
  const {kv,move}=archiveFixture();
  await kv.set(KV.sessions,"s",{...session,observationCount:1,firstPrompt:"original",firstPromptAt:"start"});
  await kv.set(scope,"a",{id:"a",sessionId:"s",title:"a"});
  const hidden=await move("observation","a");
  await kv.set(KV.sessions,"s",{...await kv.get<typeof session>(KV.sessions,"s"),title:"new",agentTitleAt:"later"});
  expect(await move("observation","a",hidden.fingerprint)).toMatchObject({success:true});
  expect(await kv.get(KV.sessions,"s")).toMatchObject({title:"new",agentTitleAt:"later",firstPrompt:"original",firstPromptAt:"start"});
});

it.each(["a","b"])("keeps newer metadata across overlapping holds (%s first)",async first=>{
  const {kv,move}=archiveFixture();
  await kv.set(KV.sessions,"s",{...session,observationCount:2,title:"old",titleAt:"before",
    firstPrompt:"original request", firstPromptAt:"start"});
  for (const id of ["a","b"]) await kv.set(scope,id,{id,sessionId:"s",title:id});
  const a=await move("observation","a");
  await kv.set(KV.sessions,"s",{...await kv.get<typeof session>(KV.sessions,"s"),title:"new",agentTitleAt:"later"});
  await kv.set(KV.summaries,"s",{sessionId:"s",text:"new"});
  const b=await move("observation","b");
  for (const id of first === "a" ? ["a","b"] : ["b","a"]) {
    expect(await move("observation",id,(id === "a" ? a : b).fingerprint)).toMatchObject({success:true});
    if (id === first) expect(await kv.get(KV.summaries,"s")).toBeNull();
  }
  expect(await kv.get(KV.sessions,"s")).toMatchObject({title:"new",agentTitleAt:"later",
    firstPrompt:"original request",firstPromptAt:"start"});
  expect((await kv.get<{titleAt?:string}>(KV.sessions,"s"))?.titleAt).toBeUndefined();
  expect(await kv.get(KV.summaries,"s")).toMatchObject({text:"new"});
});

it.each(["a","b"])("PR4-FIX-4 restores session metadata only after both observations (%s first)",async first=>{
  const {kv,move}=archiveFixture();
  const header={...session,observationCount:2,title:"title",firstPrompt:"prompt",summary:"memo"};
  await kv.set(KV.sessions,"s",header);
  await kv.set(KV.summaries,"s",{sessionId:"s",text:"memo"});
  const keys = new Map<string,string>();
  for (const id of ["a","b"]) await kv.set(scope,id,{id,sessionId:"s",title:id});
  for (const id of ["a","b"]) keys.set(id,(await move("observation",id)).fingerprint);
  expect(await move("observation",first,keys.get(first))).toMatchObject({success:true});
  expect(await kv.get(KV.summaries,"s")).toBeNull();
  const last=first==="a"?"b":"a";
  expect(await move("observation",last,keys.get(last))).toMatchObject({success:true});
  expect(await kv.get(KV.sessions,"s")).toMatchObject(header);
  expect(await kv.get(KV.summaries,"s")).toMatchObject({text:"memo"});
  expect(await kv.listKeys(KV.archiveRows)).toHaveLength(0);
});

it.each(["a", "b"])("R4 retries a lost summary acknowledgement after restoring %s first", async first => {
  const { kv, move } = archiveFixture();
  const header = { ...session, title: "original", observationCount: 2, summary: "overview" };
  await kv.set(KV.sessions, "s", header);
  await kv.set(KV.summaries, "s", { sessionId: "s", text: "overview" });
  for (const id of ["a", "b"]) await kv.set(scope, id, { id, sessionId: "s" });
  const keys = new Map<string, string>();
  for (const id of ["a", "b"]) keys.set(id, (await move("observation", id)).fingerprint);
  expect(await move("observation", first, keys.get(first))).toMatchObject({ success: true });
  expect(await kv.get(KV.summaries, "s")).toBeNull();
  const last = first === "a" ? "b" : "a";
  const set = vi.mocked(kv.set).getMockImplementation()!;
  vi.mocked(kv.set).mockImplementation(async (s, k, v) => {
    await set(s, k, v);
    if (s === KV.summaries) throw Error("lost reply");
  });
  expect(await move("observation", last, keys.get(last))).toMatchObject({ success: false, error: "lost reply" });
  vi.mocked(kv.set).mockImplementation(set);
  expect(await move("observation", last, keys.get(last))).toMatchObject({ success: true });
  expect(await kv.get(KV.sessions, "s")).toMatchObject(header);
  expect(await kv.get(KV.summaries, "s")).toMatchObject({ text: "overview" });
  expect(await kv.listKeys(KV.archiveRows)).toEqual([]);
});

function visionFixture() {
  const f = archiveFixture();
  const ref = join(IMAGES_DIR, "lifecycle-fixture.png");
  const embed = async () => new Float32Array([1]);
  registerVisionSearchFunctions(f.sdk as never, f.kv as never, { embed, embedImage: embed } as never);
  const search = async () => (await f.call("vision-search", { queryText: "test" })).results;
  return { ...f, ref, search };
}

it("keeps unindexed observation-only owners in other sessions when a shared capture is archived", async () => {
  const { kv, move, ref, call, search } = visionFixture();
  await kv.set(KV.sessions,"s",session);
  await kv.set(scope,"a",{id:"a",sessionId:"s",imageRef:ref});
  await kv.set(KV.observations("other"),"b",{id:"b",sessionId:"other",imageRef:ref});
  await kv.set(KV.observations("other"),"stale",{id:"stale",sessionId:"other",imageRef:ref+".different"});
  const listGroups = vi.fn(async () => [scope, KV.observations("other"), KV.memories]);
  Object.assign(kv, { listGroups });
  await kv.set(KV.imageRefs,ref,2);
  for (const observationId of ["a","b","stale"]) await call("vision-embed",{imageRef:ref,observationId});
  const hidden = await move("observation","a");
  expect(hidden.success).toBe(true);
  expect(await search()).toEqual([expect.objectContaining({sessionId:"other",observationId:"b"})]);
  expect((await move("observation","a",hidden.fingerprint)).success).toBe(true);
  expect(await search()).toEqual([expect.objectContaining({observationId:"b"})]);
});

it.each(["ab","ba","mixed","mixed-held"])("preserves backup rank across observation-only snapshot claims in order %s", async order => {
  const { mkdir, mkdtemp, writeFile, unlink, rmdir } = await import("node:fs/promises");
  const { restoreImageRef } = await import("../src/functions/image-refs.js");
  const { indexObservationSession } = await import("../src/state/obs-index.js");
  const { kv, search } = visionFixture();
  await mkdir(IMAGES_DIR, { recursive: true });
  const dir = await mkdtemp(join(IMAGES_DIR, "legacy-claim-"));
  const ref = join(dir, "image.png");
  await writeFile(ref, "fixture");
  try {
    const vector = { imageRef: ref, vector: [1], owners: [{observationId:"a"},{observationId:"b"}] };
    const { moveImageOwner } = await import("../src/functions/image-refs.js");
    const held = { sessionId:"s-c",observationId:"c" };
    if (order.startsWith("mixed")) await kv.set(KV.imageEmbeddings, ref, { ...vector, owners: [
      ...(order === "mixed-held" ? [held] : []),
      {observationId:"b"}, {sessionId:"s-a",observationId:"a"}, {sessionId:"s-b",observationId:"b"},
    ]});
    if (order === "mixed-held") {
      for (const id of ["a","b"]) {
        const sessionId = "s-" + id;
        await kv.set(KV.observations(sessionId),id,{id,sessionId,imageRef:ref});
        await indexObservationSession(kv as never,id,sessionId);
      }
      await moveImageOwner(kv as never,ref,"s-c","c","hidden",false);
    }
    for (const observationId of order.startsWith("mixed") ? "ab" : order) {
      const sessionId = "s-" + observationId;
      await restoreImageRef(kv as never, ref, { count: true, owner: {sessionId, observationId}, vector });
      await kv.set(KV.observations(sessionId),observationId,{id:observationId,sessionId,imageRef:ref});
      await indexObservationSession(kv as never,observationId,sessionId);
    }
    expect(await search()).toEqual([expect.objectContaining({sessionId:"s-b",observationId:"b"})]);
    expect(await kv.get(KV.imageEmbeddings,ref)).toMatchObject({owners:[
      {sessionId:"s-a",observationId:"a"},{sessionId:"s-b",observationId:"b"},
    ]});
    if (order === "mixed-held") {
      await kv.set(KV.observations("s-c"),"c",{id:"c",sessionId:"s-c",imageRef:ref});
      await moveImageOwner(kv as never,ref,"s-c","c","hidden",true);
      expect(await search()).toEqual([expect.objectContaining({observationId:"b"})]);
      expect(await kv.get(KV.imageEmbeddings,ref)).toMatchObject({owners:[held,
        {sessionId:"s-a",observationId:"a"},{sessionId:"s-b",observationId:"b"},
      ]});
    }
  } finally {
    await unlink(ref);
    await rmdir(dir);
  }
});

it.each(["alias", "stale explicit", "standalone"])("does not expose the last archived capture through a %s", async mode=>{
  const {kv,move,ref,search,call}=visionFixture();
  await kv.set(KV.sessions,"s",session);
  await kv.set(scope,"a",{id:"a",sessionId:"s",imageRef:ref});
  await kv.set(KV.imageRefs,ref,1);
  await call("vision-embed",{imageRef:ref,sessionId:"s",observationId:"a"});
  if(mode==="stale explicit"){
    const other=KV.observations("alias");
    await kv.set(other,"x",{id:"x",sessionId:"alias",imageRef:ref});
    await call("vision-embed",{imageRef:ref,sessionId:"alias",observationId:"x"});
    await kv.delete(other,"x");
  } else await call("vision-embed",{imageRef:ref,...(mode==="alias" && {sessionId:"alias"})});
  const {fingerprint}=await move("observation","a");
  expect(fingerprint).toBeTruthy();
  expect(await search()).toEqual([]);
  expect((await call("vision-search",{queryText:"test",sessionId:"alias"})).results).toEqual([]);
  await call("vision-embed",{imageRef:ref});
  expect(await search()).toEqual([]);
  expect((await move("observation","a",fingerprint)).success).toBe(true);
  expect(await search()).toEqual([expect.objectContaining({observationId:"a"})]);
});

it.each([true,false])("resolves an indexed observation-only owner while hiding its sibling (lookup failure %s)",async fail=>{
  const {kv,move,ref,call,search}=visionFixture();
  const {indexObservationSession,shardFor}=await import("../src/state/obs-index.js");
  await kv.set(KV.sessions,"s",{...session,observationCount:2});
  for (const id of ["a","b"]) {
    await kv.set(scope,id,{id,sessionId:"s",imageRef:ref});
    await indexObservationSession(kv as never,id,"s");
  }
  await kv.set(KV.imageRefs,ref,2);
  await call("vision-embed",{imageRef:ref,observationId:"b"});
  expect(await search()).toEqual([expect.objectContaining({observationId:"b"})]);
  if (fail) {
    const get=kv.get.bind(kv);
    const spy=vi.spyOn(kv,"get").mockImplementation(async(s,k)=>{
      if(s===KV.obsSessionIndex(shardFor("b")) && k==="b") throw Error("unavailable");
      return get(s,k);
    });
    expect((await move("observation","a")).success).toBe(false);
    spy.mockRestore();
  }
  const hidden=await move("observation","a");
  expect(hidden.success).toBe(true);
  expect(await search()).toEqual([expect.objectContaining({sessionId:"s",observationId:"b"})]);
  expect((await move("observation","a",hidden.fingerprint)).success).toBe(true);
  expect(await search()).toEqual([expect.objectContaining({observationId:"b"})]);
});

it.each(["ab","ba"].flatMap(hide=>["ab","ba"].flatMap(restore=>["b","a","ab"].map(legacy=>({hide,restore,legacy})))))(
  "keeps observation-only image ranks across overlapping holds ($hide / $restore / $legacy)",async ({hide,restore,legacy})=>{
    const {kv,move,ref,call,search}=visionFixture();
    const {indexObservationSession}=await import("../src/state/obs-index.js");
    await kv.set(KV.sessions,"s",{...session,observationCount:2});
    await kv.set(KV.imageRefs,ref,2);
    for(const id of ["b","a"]){
      await kv.set(scope,id,{id,sessionId:"s",imageRef:ref});
      await indexObservationSession(kv as never,id,"s");
      await call("vision-embed",{imageRef:ref,observationId:id,...(!legacy.includes(id) && {sessionId:"s"})});
    }
    const keys=new Map<string,string>();
    for(const id of hide){
      const hidden=await move("observation",id);
      expect(hidden.success).toBe(true);
      keys.set(id,hidden.fingerprint);
    }
    expect(await search()).toEqual([]);
    for(const id of restore) expect((await move("observation",id,keys.get(id))).success).toBe(true);
    expect(await search()).toEqual([expect.objectContaining({observationId:"a"})]);
    expect(await kv.get(KV.imageEmbeddings,ref)).toMatchObject({
      owners:[{sessionId:"s",observationId:"b"},{sessionId:"s",observationId:"a"}],
    });
  },
);

it("preserves the order of re-embedded live owners when restoring a capture", async()=>{
  const {kv,move,ref,search,call}=visionFixture();
  await kv.set(KV.sessions,"s",{...session,observationCount:3});
  await kv.set(KV.imageRefs,ref,3);
  for(const id of ["a","b","c"]){
    await kv.set(scope,id,{id,sessionId:"s",imageRef:ref});
    await call("vision-embed",{imageRef:ref,sessionId:"s",observationId:id});
  }
  const {fingerprint}=await move("observation","a");
  await call("vision-embed",{imageRef:ref,sessionId:"s",observationId:"b"});
  expect(await search()).toEqual([expect.objectContaining({observationId:"b"})]);
  expect((await move("observation","a",fingerprint)).success).toBe(true);
  expect(await kv.get(KV.imageEmbeddings,ref)).toMatchObject({owners:["a","c","b"].map(observationId=>({sessionId:"s",observationId}))});
});

it.each([true, false])("keeps the legacy slot during overlapping archives (visible neighbour %s)", async visible => {
  const { moveImageOwner } = await import("../src/functions/image-refs.js");
  const { kv, ref, search } = visionFixture();
  const older = { sessionId: "s", observationId: "a" };
  const newer = { sessionId: "other", observationId: "b" };
  const hidden = { sessionId: "third", observationId: "c" };
  await kv.set(KV.observations("other"), "b", { id: "b", sessionId: "other", imageRef: ref, timestamp: "2026-01-02" });
  const neighbours = visible ? [newer] : [];
  await kv.set(scope, "a", { id: "a", sessionId: "s", imageRef: ref, timestamp: "2026-01-01" });
  await kv.set(KV.imageEmbeddings, ref, { imageRef: ref, vector: [1], owners: [{ sessionId: "s" }, ...neighbours, hidden] });
  await moveImageOwner(kv as never, ref, "third", "c", "vc", false, "2026-01-03");
  await moveImageOwner(kv as never, ref, "s", "a", "va", false, "2026-01-01");
  await moveImageOwner(kv as never, ref, "s", "a", "va", true);
  expect(await search()).toEqual([expect.objectContaining(visible ? newer : older)]);
  await moveImageOwner(kv as never, ref, "third", "c", "vc", true);
  expect(await kv.get(KV.imageEmbeddings, ref)).toMatchObject({ owners: [older, ...neighbours, hidden] });
});

it.each([
  { first: true, source: "live" }, { first: false, source: "live" },
  { first: true, source: "snapshot" }, { first: false, source: "snapshot" },
  { first: true, source: "shared" }, { first: false, source: "shared" },
  { first: true, source: "legacy-cap" }, { first: false, source: "legacy-cap" },
])("keeps snapshot owners behind held screenshots ($source, restore snapshot first: $first)", async ({ first, source }) => {
  const { mkdir, mkdtemp, writeFile, unlink, rmdir } = await import("node:fs/promises");
  const { moveImageOwner, restoreImageRef } = await import("../src/functions/image-refs.js");
  const { kv, search } = visionFixture();
  const recent = { sessionId: "other", observationId: "b" };
  const older = { sessionId: "s", observationId: "a" };
  await mkdir(IMAGES_DIR, { recursive: true });
  const dir = await mkdtemp(join(IMAGES_DIR, "snapshot-owner-"));
  const ref = join(dir, "image.png");
  await writeFile(ref, "fixture");
  try {
    if (source === "live") await kv.set(KV.imageEmbeddings, ref, { imageRef: ref, vector: [1], owners: [recent] });
    await kv.set(scope,"a",{id:"a",sessionId:"s",imageRef:ref});
    await kv.set(KV.observations("other"),"b",{id:"b",sessionId:"other",imageRef:ref});
    await moveImageOwner(kv as never, ref, "other", "b", "vb", false, "2026-01-02");
    const vector = { imageRef: ref, vector: [1], owners: source === "legacy-cap"
      ? Array.from({ length: 500 }, (_, i) => ({ observationId: "unknown-" + i }))
      : source === "shared" ? [older, recent] : [older] };
    await restoreImageRef(kv as never, ref, { count: true, owner: older, vector });
    expect(await search()).toEqual([expect.objectContaining(older)]);
    await restoreImageRef(kv as never, ref, { count: false, owner: older, vector });
    expect(await search()).toEqual([expect.objectContaining(older)]);
    await moveImageOwner(kv as never, ref, "s", "a", "va", false, "2026-01-01");
    expect(await search()).toEqual([]);
    const restoreOld = () => moveImageOwner(kv as never, ref, "s", "a", "va", true);
    if (first) await restoreOld();
    await moveImageOwner(kv as never, ref, "other", "b", "vb", true);
    if (!first) await restoreOld();
    expect(await search()).toEqual([expect.objectContaining(recent)]);
    expect(await kv.get(KV.imageEmbeddings, ref)).toMatchObject({ owners: [older, recent] });
  } finally {
    await unlink(ref);
    await rmdir(dir);
  }
});

it.each([
  { live: true, restoreFirst: true }, { live: true, restoreFirst: false },
  { live: false, restoreFirst: true }, { live: false, restoreFirst: false },
])("uses hidden snapshot neighbours as rank anchors (live $live, restore first $restoreFirst)", async ({ live, restoreFirst }) => {
  const { mkdir, mkdtemp, writeFile, unlink, rmdir } = await import("node:fs/promises");
  const { moveImageOwner, restoreImageRef } = await import("../src/functions/image-refs.js");
  const { kv, search } = visionFixture();
  await mkdir(IMAGES_DIR, { recursive: true });
  const dir = await mkdtemp(join(IMAGES_DIR, "snapshot-rank-"));
  const ref = join(dir, "image.png");
  const held = { sessionId: "first", observationId: "a" };
  const later = { sessionId: "second", observationId: "b" };
  const older = { sessionId: "previous", observationId: "z" };
  const vector = { imageRef: ref, vector: [1], owners: [older, held, later] };
  const move = (owner: typeof held, restore: boolean) =>
    moveImageOwner(kv as never, ref, owner.sessionId, owner.observationId, owner.observationId, restore);
  await writeFile(ref, "fixture");
  try {
    if (live) await kv.set(KV.imageEmbeddings, ref, { ...vector, owners: [older, held] });
    for (const {sessionId,observationId:id} of [older,held,later]) {
      await kv.set(KV.observations(sessionId),id,{id,sessionId,imageRef:ref});
    }
    await move(held, false);
    await restoreImageRef(kv as never, ref, { count: true, owner: later, vector });
    expect(await kv.get(KV.imageEmbeddings, ref)).toMatchObject({ owners: [older, later] });
    await restoreImageRef(kv as never, ref, { count: false, owner: older, vector });
    expect(await search()).toEqual([expect.objectContaining(later)]);
    await move(later, false);
    expect(await search()).toEqual([expect.objectContaining(older)]);
    await move(restoreFirst ? held : later, true);
    await move(restoreFirst ? later : held, true);
    expect(await search()).toEqual([expect.objectContaining(later)]);
    expect(await kv.get(KV.imageEmbeddings, ref)).toMatchObject({ owners: [older, held, later] });
  } finally {
    await unlink(ref);
    await rmdir(dir);
  }
});

it.each([true, false])("keeps fresh explicit owners after legacy expansion (restore legacy first: %s)", async first => {
  const { moveImageOwner, withImageOwner } = await import("../src/functions/image-refs.js");
  const { kv, ref, search } = visionFixture();
  const hidden = { sessionId: "other", observationId: "b" };
  const fresh = { sessionId: "s", observationId: "new" };
  const legacy = { sessionId: "s" };
  const image = { imageRef: ref, vector: [1] };
  await kv.set(KV.imageEmbeddings, ref, { ...image, owners: [legacy, hidden] });
  await moveImageOwner(kv as never, ref, "other", "b", "vb", false, "2026-01-02");
  await kv.set(scope, "new", { sessionId: "s", id: "new", imageRef: ref, timestamp: "2026-01-03" });
  await kv.set(KV.imageEmbeddings, ref, { ...image, owners: withImageOwner([legacy], fresh) });
  await moveImageOwner(kv as never, ref, "s", "a", "va", false, "2026-01-01");
  const restoreLegacy = () => moveImageOwner(kv as never, ref, "s", "a", "va", true);
  if (first) await restoreLegacy();
  await moveImageOwner(kv as never, ref, "other", "b", "vb", true);
  expect(await search()).toEqual([expect.objectContaining(fresh)]);
  if (!first) await restoreLegacy();
  expect(await kv.get(KV.imageEmbeddings, ref)).toMatchObject({
    owners: [{ sessionId: "s", observationId: "a" }, hidden, fresh],
  });
});

it("keeps an expanded capture after a visible owner with an earlier timestamp", async () => {
  const { moveImageOwner } = await import("../src/functions/image-refs.js");
  const { kv, ref, search } = visionFixture();
  const visible = { sessionId: "other", observationId: "b" };
  const hidden = { sessionId: "third", observationId: "c" };
  await kv.set(KV.observations("other"), "b", { id: "b", sessionId: "other", imageRef: ref, timestamp: "2026-01-01" });
  await kv.set(scope, "a", { id: "a", sessionId: "s", imageRef: ref, timestamp: "2026-01-02" });
  await kv.set(KV.imageEmbeddings, ref, { imageRef: ref, vector: [1], owners: [{ sessionId: "s" }, visible, hidden] });
  await moveImageOwner(kv as never, ref, "third", "c", "vc", false, "2026-01-03");
  await moveImageOwner(kv as never, ref, "s", "a", "va", false, "2026-01-02");
  await moveImageOwner(kv as never, ref, "s", "a", "va", true);
  expect(await search()).toEqual([expect.objectContaining({ sessionId: "s", observationId: "a" })]);
});

it("migrates a sessionless rank while a newer image owner is hidden", async () => {
  const { moveImageOwner } = await import("../src/functions/image-refs.js");
  const { kv, ref, search } = visionFixture();
  const newest = { sessionId: "other", observationId: "z" };
  await kv.set(scope, "b", { id: "b", sessionId: "s", imageRef: ref, timestamp: "2026-01-02" });
  await kv.set(KV.observations("other"),"z",{id:"z",sessionId:"other",imageRef:ref});
  await kv.set(KV.imageEmbeddings, ref, { imageRef: ref, vector: [1],
    owners: [{ sessionId: "s" }, { observationId: "b" }, newest] });
  await moveImageOwner(kv as never, ref, "other", "z", "v1", false, "2026-01-03");
  await moveImageOwner(kv as never, ref, "s", "a", "v2", false, "2026-01-01");
  await moveImageOwner(kv as never, ref, "other", "z", "v1", true);
  expect(await search()).toEqual([expect.objectContaining(newest)]);
});

it("breaks image timestamp ties using the deduplicated legacy slot", async () => {
  const { moveImageOwner } = await import("../src/functions/image-refs.js");
  const { kv, ref, search } = visionFixture();
  const older = { sessionId: "other", observationId: "b" };
  const newest = { sessionId: "other", observationId: "z" };
  await kv.set(scope, "c", { id: "c", sessionId: "s", imageRef: ref });
  for(const id of ["b","z"]) await kv.set(KV.observations("other"),id,{id,sessionId:"other",imageRef:ref});
  await kv.set(KV.imageEmbeddings, ref, { imageRef: ref, vector: [1],
    owners: [older, older, { sessionId: "s" }, newest] });
  await moveImageOwner(kv as never, ref, "s", "a", "v", false);
  expect(await search()).toEqual([expect.objectContaining(newest)]);
});

it.each(["a", "b", "both"])("R3 preserves capture order after restoring %s on a shared image", async target => {
  const { kv, move, ref, search } = visionFixture();
  await kv.set(KV.sessions, "s", { ...session, observationCount: 2 });
  for (const id of ["a", "b"]) await kv.set(scope, id, { id, sessionId: "s", imageRef: ref });
  const owners = ["a", "b"].map(observationId => ({ sessionId: "s", observationId }));
  await kv.set(KV.imageEmbeddings, ref, { imageRef: ref, vector: [1], owners });
  const ids = target === "both" ? ["b", "a"] : [target];
  const keys = new Map<string, string>();
  for (const id of ids) keys.set(id, (await move("observation", id)).fingerprint);
  for (const id of ids) expect(await move("observation", id, keys.get(id))).toMatchObject({ success: true });
  expect(await search()).toEqual([expect.objectContaining({ observationId: "b" })]);
  expect(await kv.listKeys(KV.archiveRows)).toHaveLength(0);
});

it("R4 does not rank an unlisted old capture above a newer indexed capture on restore", async () => {
  const { kv, move, ref, search } = visionFixture();
  await kv.set(KV.sessions, "s", { ...session, observationCount: 2 });
  for (const id of ["a", "b"]) await kv.set(scope, id, { id, sessionId: "s", imageRef: ref });
  await kv.set(KV.imageEmbeddings, ref, { imageRef: ref, vector: [1], sessionId: "s", observationId: "b" });
  const hidden = await move("observation", "a");
  expect(await move("observation", "a", hidden.fingerprint)).toMatchObject({ success: true });
  expect(await search()).toEqual([expect.objectContaining({ observationId: "b" })]);
});

it.each(["explicit", "observation only", "session only", "both spellings"])("R6 preserves session identity and image order (%s)", async mode => {
  const { kv, move, ref, search, call } = visionFixture();
  await kv.set(KV.sessions, "s", { ...session, observationCount: 2 });
  await kv.set(KV.sessions, "other", { ...session, id: "other" });
  for (const [sessionId, id, day] of [["s", "a", "01"], ["other", "b", "02"], ["s", "c", "03"]]) {
    await kv.set(KV.observations(sessionId), id, { id, timestamp: "2026-12-" + day + "T00:00:00Z", sessionId, imageRef: ref });
  }
  const older = { sessionId: "other", observationId: "b" };
  const newest = { sessionId: "s", observationId: "c" };
  const tail = mode === "session only" ? [] : mode === "observation only" ? [{ observationId: "c" }]
    : mode === "both spellings" ? [newest, { observationId: "c" }] : [newest];
  const scoped = async () => (await call("vision-search", { sessionId: "s", queryText: "test" })).results;
  await kv.set(KV.imageEmbeddings, ref, { imageRef: ref, vector: [1], owners: [{ sessionId: "s" }, older, ...tail] });
  const hidden = await move("observation", "a");
  expect(hidden).toMatchObject({ success: true });
  expect(await scoped()).toEqual([expect.objectContaining(newest)]);
  expect(await search()).toEqual([expect.objectContaining(newest)]);
  expect(await kv.get(KV.imageEmbeddings, ref)).toMatchObject({ owners: [older, newest] });
  expect(await move("observation", "a", hidden.fingerprint)).toMatchObject({ success: true });
  expect(await scoped()).toEqual([expect.objectContaining(newest)]);
  expect(await search()).toEqual([expect.objectContaining(newest)]);
});

it.each(["a", "b"])("R4 preserves a shared legacy vector and its newest capture when archiving %s", async id => {
  const { kv, move, ref, search } = visionFixture();
  await kv.set(KV.sessions, "s", { ...session, observationCount: 2 });
  for (const [key, day] of [["b", "02"], ["a", "01"]]) {
    await kv.set(scope, key, { id: key, timestamp: "2026-12-" + day + "T00:00:00Z", sessionId: "s", imageRef: ref });
  }
  await kv.set(KV.imageEmbeddings, ref, { imageRef: ref, vector: [1], sessionId: "s" });
  const hidden = await move("observation", id);
  expect(hidden).toMatchObject({ success: true });
  expect(await search()).toEqual([expect.objectContaining({ sessionId: "s", observationId: id === "a" ? "b" : "a" })]);
  expect(await move("observation", id, hidden.fingerprint)).toMatchObject({ success: true });
  expect(await search()).toEqual([expect.objectContaining({ sessionId: "s", observationId: "b" })]);
  expect(await kv.listKeys(KV.archiveRows)).toEqual([]);
});

it.each(["session", "observation"])("R3 keeps delayed %s embeddings private until restore", async kind => {
  const { kv, move, ref, call, search } = visionFixture();
  await kv.set(KV.sessions, "s", session);
  await kv.set(scope, "a", { id: "a", sessionId: "s", imageRef: ref });
  await kv.set(KV.imageRefs, ref, 1);
  const { fingerprint } = await move("observation", "a");
  expect(await call("vision-embed", { imageRef: ref, sessionId: "s",
    ...(kind === "observation" && { observationId: "a" }) })).toMatchObject({ success: true });
  expect(await search()).toEqual([]);
  expect(await move("observation", "a", fingerprint)).toMatchObject({ success: true });
  expect(await search()).toEqual([expect.objectContaining({ sessionId: "s", observationId: "a" })]);
  expect(await kv.listKeys(KV.archiveRows)).toHaveLength(0);
});

it.each(["session","observation"])("PR4-FIX-5 hides only archived %s owners from vision search",async kind=>{
  const {kv,sdk,move,call}=archiveFixture();
  const embed=async()=>new Float32Array([1]);
  registerVisionSearchFunctions(sdk as never,kv as never,{embed,embedImage:embed} as never);
  await kv.set(KV.sessions,"s",session);
  await kv.set(scope,"a",{id:"a",sessionId:"s",imageRef:"x",imageData:"y"});
  const a={sessionId:"s",observationId:"a"},b={sessionId:"other",observationId:"b"};
  await kv.set(KV.observations("other"),"b",{id:"b",sessionId:"other",imageRef:"x"});
  for(const ref of ["x","y"]) await kv.set(KV.imageEmbeddings,ref,{imageRef:ref,vector:[1],owners:ref==="x"?[b,a]:[a]});
  const search=async(sessionId?:string)=>(await call("vision-search",{queryText:"x",sessionId})).results;
  const id=kind==="session"?"s":"a";
  const {fingerprint}=await move(kind,id);
  expect(await search()).toEqual([expect.objectContaining(b)]);
  expect(await search("s")).toEqual([]);
  expect(await move(kind,id,fingerprint)).toMatchObject({success:true});
  expect(await search("s")).toHaveLength(2);
});

it.each([true,false])("PR4-FIX-6 fences queued captures without replay guard (header %s)",async live=>{
  const {kv,post,call}=setup();
  vi.stubEnv("AGENTMEMORY_REPLAY_GUARD","false");
  if(live) await kv.set(KV.sessions,"s",session);
  const set=vi.mocked(kv.set).getMockImplementation()!;
  vi.mocked(kv.set).mockImplementation(async(s,k,v)=>{if(s===scope)throw Error("offline");return set(s,k,v)});
  expect(await post()).toMatchObject({state:"retrying"});
  vi.mocked(kv.set).mockImplementation(set);
  expect(await call("forget",{sessionId:"s",requestId:"req-1"})).toMatchObject({success:true});
  expect(await kv.get(KV.captureSessionForgotten,"s")).toBeTruthy();
  expect(await kv.listKeys(KV.captureCodexInbox)).toHaveLength(0);
  await call("capture-retry",{all:true});
  expect(await kv.get(KV.sessions,"s")).toBeNull();
  expect(await kv.listKeys(scope)).toHaveLength(0);
});

it("PR4-FIX-7 forget includes separately archived observations and cleans vault, holds and pages",async()=>{
  const {kv,move,post,call}=archiveFixture();
  vi.stubEnv("AGENTMEMORY_RETAIN_TURN_TEXT","true");
  const {observationId:id}=await post();
  await kv.set(KV.sessions,"s",{...session,observationCount:2,title:"title"});
  await kv.set(scope,"b",{id:"b",sessionId:"s"});
  const row=await kv.get<Record<string,unknown>>(scope,id);
  await kv.set(scope,id,{...row,imageRef:"image"});
  await kv.set(KV.imageRefs,"image",2);
  expect(await move("observation",id)).toMatchObject({success:true});
  const plan=await call("forget-plan",{sessionId:"s"});
  expect(plan.counts.observations).toBe(2);
  expect(await call("forget",{sessionId:"s",fingerprint:plan.fingerprint,requestId:"req"})).toMatchObject({success:true});
  expect(await kv.get(KV.sessions,"s")).toBeNull();
  expect(await kv.listKeys(scope)).toHaveLength(0);
  expect(await kv.listKeys(KV.archiveRows)).toHaveLength(0);
  expect(await kv.listKeys(KV.turnText("s",id))).toHaveLength(0);
  expect(await kv.get(KV.imageRefs,"image")).toBe(1);
  expect(await kv.get(KV.lifecycle,address("p","observation",id,"s"))).toMatchObject({op:expect.stringMatching(/^forget:/)});
});

it.each([1,2])("PR4-FIX-8 protects a successor after a lost release acknowledgement (count %i)",async n=>{
  const {kv,sdk}=setup();
  await kv.set(KV.imageRefs,"x",n);
  const set=vi.mocked(kv.set).getMockImplementation()!;
  let fail=true;
  vi.mocked(kv.set).mockImplementation(async(s,k,v)=>{
    if(fail && s===KV.lifecycle && k==="release:r2" && (v as {done?:boolean}).done){fail=false;throw Error("lost ack")}
    return set(s,k,v);
  });
  const release=()=>decrementImageRef(kv as never,sdk as never,"x","a","release:r2");
  await expect(release()).rejects.toThrow("lost ack");
  await incrementImageRef(kv as never,"x");
  await kv.set(KV.imageEmbeddings,"x",{owners:[{observationId:"new"}]});
  await release();
  expect(await kv.get(KV.imageRefs,"x")).toBe(n);
  expect(await kv.get(KV.imageEmbeddings,"x")).toBeTruthy();
});

it("PR4-FIX-9 distinguishes a temporary capture hold from an exclusion",async()=>{
  const {kv,move,post,call}=archiveFixture();
  await kv.set(KV.sessions,"s",session);
  const {fingerprint}=await move("session","s");
  expect(await post()).toMatchObject({status:"rejected",error:"archived_source",retryable:true});
  expect(await move("session","s",fingerprint)).toMatchObject({success:true});
  await call("forget",{sessionId:"s"});
  expect(await post()).toMatchObject({status:"rejected",error:"replay_blocked",retryable:false});
});

it("PR4-FIX-9 rechecks a duplicate after the optimistic lookup",async()=>{
  const {kv,post}=setup();
  expect(await post()).toMatchObject({state:"completed"});
  await kv.set(KV.lifecycle,"active",true);
  const get=kv.get.bind(kv);
  vi.spyOn(kv,"get").mockImplementation(async (s,k)=>{
    const value=await get(s,k);
    if(s===scope) await kv.set(KV.lifecycle,address("p","session","s"),{op:"archive:busy"});
    return value;
  });
  expect(await post()).toMatchObject({status:"rejected",error:"archived_source",retryable:true});
});

it("PR4-FIX-9 pauses observe without consuming attempts or dead-lettering",async()=>{
  const {kv,sdk,post,call}=setup();
  const observe=sdk.fns.get("mem::observe")!;
  sdk.registerFunction("mem::observe",async payload=>{
    await kv.set(KV.lifecycle,"active",true);
    await kv.set(KV.lifecycle,address("p","session","s"),{op:"archive:busy"});
    return observe(payload);
  });
  expect(await post()).toMatchObject({state:"retrying",attempts:0,error:"archived_source"});
  await kv.delete(KV.lifecycle,address("p","session","s"));
  sdk.registerFunction("mem::observe",observe);
  expect(await call("capture-retry",{all:true})).toMatchObject({recovered:1});
});

it("PR4-FIX-10 blocks edge-only backups at the incident edge's own project",async()=>{
  const {kv}=await graphFixture();
  const node=await kv.get<Record<string,unknown>>(KV.graphNodes,"a");
  await kv.set(KV.graphNodes,"a",{...node,properties:{project:"p"}});
  const edge=await kv.get(KV.graphEdges,"e");
  const sdk=mockSdk({looseTrigger:true});
  registerRememberFunction(sdk as never,kv);
  expect(await sdk.trigger("mem::archive",{entityType:"node",project:"p",id:"a",action:"archive",requestId:"a"})).toMatchObject({success:true});
  expect(await allowsArchive(kv,{graphEdges:[edge as never]})).toBe(false);
});

it("R3 deduplicates audit notifications across pinned views of the same archive retry", async () => {
  const { kv, move } = archiveFixture();
  await kv.set(KV.sessions, "s", session);
  await kv.set(scope, "a", { id: "a", sessionId: "s" });
  const set = vi.mocked(kv.set).getMockImplementation()!;
  vi.mocked(kv.set).mockImplementation(async (s, k, v) => {
    if (s === KV.lifecycle && (v as { phase?: string })?.phase === "hidden") throw Error("finish interrupted");
    return set(s, k, v);
  });
  const notify = vi.fn(), unsubscribe = addAuditListener(notify);
  try {
    expect(await move("observation", "a")).toMatchObject({ success: false });
    expect(notify).toHaveBeenCalledOnce();
    vi.mocked(kv.set).mockImplementation(set);
    expect(await move("observation", "a")).toMatchObject({ success: true });
    expect(notify).toHaveBeenCalledOnce();
    const other = archiveFixture();
    await other.kv.set(KV.sessions, "s", session);
    await other.kv.set(scope, "a", { id: "a", sessionId: "s" });
    expect(await other.move("observation", "a")).toMatchObject({ success: true });
    expect(notify).toHaveBeenCalledTimes(2);
  } finally { unsubscribe(); }
});

it.each([false,true])("resumes a partially deleted governance batch without reclassifying completed rows (reverse %s)", async reverse => {
  const {kv,sdk,call,post}=setup();
  const {observationId:a}=await post();
  const {observationId:b}=await call("capture",{payload:{sessionId:"s",project:"p",
    hookType:"prompt_submit",timestamp:new Date().toISOString(),data:{turn_id:"b",prompt:"another"}}});
  registerGovernanceFunction(sdk as never,kv as never);
  const del=vi.mocked(kv.delete).getMockImplementation()!;
  vi.mocked(kv.delete).mockImplementation(async (s,k)=>{
    if(s===scope && k===b) throw Error("unavailable");
    return del(s,k);
  });
  expect(await call("governance-delete",{memoryIds:[a,b]})).toMatchObject({success:false});
  expect(await kv.get(scope,a)).toBeNull();
  expect(await kv.get(scope,b)).toBeTruthy();
  vi.mocked(kv.delete).mockImplementation(del);
  await kv.set(KV.memories,a,{id:a,project:"p",content:"new"});
  expect(await call("governance-delete",{memoryIds:reverse?[b,a]:[a,b]}))
    .toMatchObject({success:true,observationsDeleted:2,failed:0});
  expect(await kv.get(scope,b)).toBeNull();
  expect(await kv.get(KV.memories,a)).toBeTruthy();
});

it.each(["memory", "observation"])("pins a %s before a governance child has started", async kind => {
  const {kv,sdk,call,post}=setup();
  const id = kind === "memory" ? "b" : (await post()).observationId;
  const bucket = kind === "memory" ? KV.memories : scope;
  if (kind === "memory") await kv.set(bucket,id,{id,project:"p",content:"before"});
  await kv.set(KV.memories,"a",{id:"a",project:"p",content:"a"});
  registerGovernanceFunction(sdk as never,kv as never);
  const forget = sdk.fns.get("mem::forget")!;
  sdk.fns.set("mem::forget", async input => {
    if ((input as {memoryId?:string}).memoryId === "a") return forget(input);
    throw Error("dispatch interrupted");
  });
  const remove = () => call("governance-delete",{memoryIds:["a",id]});
  expect(await remove()).toMatchObject({success:false});
  expect(await kv.get(KV.memories,"a")).toBeNull();
  sdk.fns.set("mem::forget",forget);
  const replacement = kind === "memory" ? {id,project:"other",content:"after"} : {id,sessionId:"s",title:"after"};
  await kv.set(bucket,id,replacement);
  expect(await remove()).toMatchObject({success:false});
  expect(await kv.get(bucket,id)).toEqual(replacement);
});

it.each([false,true])("keeps the original governance receipt on an empty child response (new prompt %s)", async later => {
  const {kv,sdk,call,post}=setup();
  await kv.set(KV.sessions,"s",session);
  const {observationId:id}=await post();
  registerGovernanceFunction(sdk as never,kv as never);
  const forget = sdk.fns.get("mem::forget")!;
  sdk.fns.set("mem::forget",async () => undefined);
  const remove=()=>call("governance-delete",{memoryIds:[id]});
  expect(await remove()).toMatchObject({success:false,observationsDeleted:0,failed:1});
  expect(await kv.get(scope,id)).toBeTruthy();
  if (later) {
    await kv.set(KV.sessions,"s",{...await kv.get<object>(KV.sessions,"s"),title:"a later prompt",observationCount:2});
    await kv.set(scope,"unrelated",{id:"unrelated",sessionId:"s",title:"unrelated"});
  }
  sdk.fns.set("mem::forget", forget);
  expect(await remove()).toMatchObject({success:true,observationsDeleted:1});
  if (later) expect(await kv.get(scope,"unrelated")).toBeTruthy();
});

it("R3 reports successful and failed legacy forget IDs separately in governance", async () => {
  const { kv, sdk, call, post } = setup();
  const { observationId: a } = await post();
  const { observationId: b } = await call("capture", { payload: { sessionId: "s", project: "p",
    hookType: "prompt_submit", timestamp: new Date().toISOString(), data: { turn_id: "b", prompt: "another" } } });
  expect(b).toBeTruthy();
  vi.stubEnv("AGENTMEMORY_REPLAY_GUARD", "false");
  registerGovernanceFunction(sdk as never, kv as never);
  const del = vi.mocked(kv.delete).getMockImplementation()!;
  vi.mocked(kv.delete).mockImplementation(async (s, k) => {
    if (s === scope && k === b) throw Error("unavailable");
    return del(s, k);
  });
  const result = await call("governance-delete", { memoryIds: [a, b] });
  expect(await kv.get(scope, a)).toBeNull();
  expect(await kv.get(scope, b)).toBeTruthy();
  expect(result).toMatchObject({ success: false, observationsDeleted: 1, failed: 1, failures: [{ id: b }] });
});

it("PR4-FIX-11 notifies recovered audit entries exactly once",async()=>{
  const {kv}=setup();
  const set=vi.mocked(kv.set).getMockImplementation()!;
  let fail=true;
  vi.mocked(kv.set).mockImplementation(async(s,k,v)=>{
    if(fail && s===KV.auditMonths){fail=false;throw Error("lost index")}
    return set(s,k,v);
  });
  const listener=vi.fn(), unsubscribe=addAuditListener(listener);
  const record=()=>recordAudit(kv as never,"forget","test",["o"],{},undefined,undefined,{id:"aud_r2",timestamp:"2026-12-25T00:00:00Z"});
  try {
    await expect(record()).rejects.toThrow("lost index");
    expect(listener).not.toHaveBeenCalled();
    await record();await record();
    expect(listener).toHaveBeenCalledTimes(1);
  } finally {unsubscribe()}
});

it("PR4-FIX-12 governance does not claim a guarded pre-delete failure",async()=>{
  const {kv,sdk,call,post}=setup();
  const {observationId:id}=await post();
  registerGovernanceFunction(sdk as never,kv as never);
  const set=vi.mocked(kv.set).getMockImplementation()!;
  vi.mocked(kv.set).mockImplementation(async(s,k,v)=>{
    if(s===KV.lifecycle)throw Error("storage failure");
    return set(s,k,v);
  });
  expect(await call("governance-delete",{memoryIds:[id]})).toMatchObject({success:false,observationsDeleted:0,failed:1});
  expect(await kv.get(scope,id)).toBeTruthy();
});

it("PR4-FIX-12 batches facet deletion for observations",async()=>{
  const {kv,call}=setup();
  await kv.set(KV.sessions,"s",{...session,observationCount:2});
  for(const id of ["a","b"])await kv.set(scope,id,{id,sessionId:"s"});
  const reads=vi.spyOn(kv,"list");
  expect(await call("forget",{sessionId:"s",observationIds:["a","b"]})).toMatchObject({success:true});
  expect(reads.mock.calls.filter(([s])=>s===KV.facets)).toHaveLength(1);
});

it("PR4-FIX-8 propagates unlink failures other than missing files",async()=>{
  const {mkdir,mkdtemp,rmdir}=await import("node:fs/promises");
  const {IMAGES_DIR,deleteImage}=await import("../src/utils/image-store.js");
  const {join}=await import("node:path");
  await mkdir(IMAGES_DIR,{recursive:true});
  const dir=await mkdtemp(join(IMAGES_DIR,"release-fixture-"));
  try { await expect(deleteImage(dir)).rejects.toThrow() }
  finally { await rmdir(dir) }
});
