import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SearchIndex } from "../src/state/search-index.js";
import { VectorIndex } from "../src/state/vector-index.js";
import { KV } from "../src/state/schema.js";
import { mockKV } from "./helpers/mocks.js";
import { writeTurnText } from "../src/functions/observation-source.js";
import { createImporter } from "../src/functions/export-import.js";
import { VERSION } from "../src/version.js";
import {
  backfillVectorBacklog, getPendingVectorBackfillCount, getSearchIndex,
  getKeywordRetryStatus, indexRecords, rebuildKeywordIndex, setEmbeddingProvider, setIndexPersistence,
  setPendingVectorBackfillCount, setVectorIndex, vectorIndexAddBatchGuarded,
  vectorIndexAddGuarded, vectorIndexRemove,
} from "../src/functions/search.js";
import type { VectorBackfillJob } from "../src/functions/search.js";
import type { CompressedObservation } from "../src/types.js";

vi.mock("../src/logger.js", () => ({ logger: { info: vi.fn(), warn: vi.fn(), error: vi.fn() } }));

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
const oldVector = () => new Float32Array([1, 0]);
const newVector = (): Float32Array => new Float32Array([0, 1]);
const observation = (id: string, text = id): CompressedObservation => ({
  id, sessionId: "session", type: "discovery", title: text, narrative: text,
  timestamp: "2026-10-12T12:00:00.000Z", facts: [], concepts: [], files: [], importance: 5,
});
const context = (id: string) => ({ kind: "observation" as const, logId: id });
const job = (id: string): VectorBackfillJob => ({ id, sessionId: "session", text: id, context: context(id) });
const provider = () => ({
  name: "test", dimensions: 2,
  embed: vi.fn(async (_text: string) => newVector()),
  embedBatch: vi.fn(async (texts: string[]) => texts.map(() => newVector())),
});

let vectors: VectorIndex;
let embedding: ReturnType<typeof provider>;
beforeEach(() => {
  getSearchIndex().clear();
  vectors = new VectorIndex();
  embedding = provider();
  setVectorIndex(vectors);
  setEmbeddingProvider(embedding);
  setIndexPersistence(null);
  setPendingVectorBackfillCount(0);
});
afterEach(() => {
  vi.unstubAllEnvs();
  getSearchIndex().clear();
  setVectorIndex(null);
  setEmbeddingProvider(null);
  setIndexPersistence(null);
  setPendingVectorBackfillCount(0);
});

describe("search indexing async write ownership", () => {
  it.each(["after write", "during page read"])("a newer observation wins over an import %s", async phase => {
    const kv = mockKV();
    const a = observation("a"), b = observation("b", "importedquartz");
    const scope = KV.observations("session");
    await writeTurnText(mockKV() as never, a, "pagedquartz");
    const reader = kv.get, set = kv.set;
    const compressed = observation("b", "currentquartz");
    let written = false;
    const update = async () => {
      await set(scope, "b", compressed);
      getSearchIndex().add(compressed);
      vectors.add("b", "session", oldVector());
    };
    kv.set = async (s, key, value) => {
      const result = await set(s, key, value);
      if (s === scope && key === "b") written = true;
      if (written && s === KV.summaries && phase === "after write") await update();
      return result;
    };
    kv.get = async <T>(s: string, key: string) => {
      if (written && s === KV.turnText("session", "a") && phase === "during page read") await update();
      return reader<T>(s, key);
    };
    const result = await createImporter(kv as never)({ strategy: "merge", exportData: {
      version: VERSION, exportedAt: a.timestamp, memories: [], sessions: [], summaries: [{ sessionId: "session" } as never],
      observations: { session: [a, b] }, turnTextData: { session: { a: "pagedquartz" } },
    }});
    expect(result).toMatchObject({ success: true });
    expect(await reader(scope, "b")).toEqual(compressed);
    expect(getSearchIndex().search("currentquartz").map(hit => hit.obsId)).toContain("b");
    expect([...vectors.get("b")!.embedding]).toEqual([1, 0]);
    expect(getSearchIndex().search("pagedquartz").map(hit => hit.obsId)).toContain("a");
  });

  it("saves the imported vector before restart even if owner reads are offline after publication", async () => {
    const kv = mockKV();
    const a = observation("a", "importedquartz");
    const scope = KV.observations("session");
    await writeTurnText(mockKV() as never, a, "bodyquartz");
    vectors.add("a", "session", oldVector());
    let saved = [1, 0];
    setIndexPersistence({ scheduleSave: vi.fn(), save: async () => {
      saved = [...(vectors.get("a")?.embedding ?? [])];
    } });
    const reader = kv.get, set = kv.set;
    let written = false;
    kv.set = async (s, key, value) => {
      const result = await set(s, key, value);
      if (s === scope) written = true;
      return result;
    };
    kv.get = async <T>(s: string, key: string) => {
      if (written && s === scope) throw Error("confirmation offline");
      return reader<T>(s, key);
    };
    expect(await createImporter(kv as never)({ strategy: "merge", exportData: {
      version: VERSION, exportedAt: a.timestamp, memories: [], sessions: [], summaries: [],
      observations: { session: [a] }, turnTextData: { session: { a: "bodyquartz" } },
    }})).toMatchObject({ success: true });
    expect(saved).toEqual([0, 1]);
    expect([...vectors.get("a")!.embedding]).toEqual(saved);
  });

  it("preserves a newer vector published between retained keywords and vector dispatch", async () => {
    const kv = mockKV();
    const row = observation("a", "importedquartz");
    await writeTurnText(kv as never, row, "firstbody");
    await kv.set(KV.observations("session"), row.id, row);
    const idx = getSearchIndex();
    const publish = idx.add.bind(idx);
    const hooked = vi.spyOn(idx, "add").mockImplementationOnce((...args) => {
      publish(...args);
      queueMicrotask(() => {
        publish(observation("a", "laterquartz"));
        vectors.add("a", "session", oldVector());
      });
    });
    try {
      await indexRecords([row], [], kv as never);
      expect(idx.search("laterquartz").map(hit => hit.obsId)).toContain("a");
      expect([...vectors.get("a")!.embedding]).toEqual([1, 0]);
    } finally { hooked.mockRestore(); }
  });

  it("delayed retained repair cannot undo a newer ordinary successor", async () => {
    vi.useFakeTimers();
    try {
      const kv = mockKV();
      const a = observation("a"), b = observation("b");
      const scope = KV.observations("session");
      for (const row of [a, b]) {
        await writeTurnText(kv as never, row, row.title);
        await kv.set(scope, row.id, row);
      }
      await rebuildKeywordIndex(kv as never);
      const reader = kv.get;
      let offline = true;
      kv.get = async <T>(s: string, key: string) => {
        if (s === scope && offline) throw Error("temporary");
        if (!offline && s === KV.turnText("session", "a")) {
          const live = observation("b", "currentquartz");
          await kv.set(scope, "b", live);
          getSearchIndex().add(live);
          vectors.add("b", "session", oldVector());
        }
        return reader<T>(s, key);
      };
      await indexRecords([a, b], [], kv as never);
      await kv.set(scope, "b", observation("b", "retiredquartz"));
      offline = false;
      await vi.advanceTimersByTimeAsync(30_001);
      expect(getKeywordRetryStatus().failedSessions).toBe(0);
      expect(getSearchIndex().search("currentquartz").map(hit => hit.obsId)).toContain("b");
      expect([...vectors.get("b")!.embedding]).toEqual([1, 0]);
    } finally { vi.useRealTimers(); }
  });

  it.each([1, 2])("isolates %i failed retained owner reads and repairs both indexes", async faults => {
    vi.useFakeTimers();
    try {
      const kv = mockKV();
      const row = observation("recoverable");
      await writeTurnText(kv as never, row, "restoredquartz");
      const scope = KV.observations(row.sessionId);
      await kv.set(scope, row.id, row);
      const get = kv.get;
      kv.get = async <T>(s: string, k: string) => {
        if (s === scope && k === row.id && faults-- > 0) throw new Error("temporary owner read failure");
        return get<T>(s, k);
      };
      const immediate = faults === 1;
      if (!immediate) await indexRecords([observation(row.id, "stalequartz")], []);
      const count = await indexRecords([observation("first"), row, observation("last")], [], kv as never);
      expect(count).toBe(immediate ? 3 : 2);
      for (const id of ["first", "last"]) {
        expect(getSearchIndex().has(id)).toBe(true);
        expect(vectors.has(id)).toBe(true);
      }
      if (!immediate) {
        expect(getKeywordRetryStatus().failedSessions).toBe(1);
        await vi.advanceTimersByTimeAsync(30_001);
      }
      expect(getKeywordRetryStatus().failedSessions).toBe(0);
      expect(getSearchIndex().search("stalequartz")).toHaveLength(0);
      expect(getSearchIndex().search("restoredquartz").map(hit => hit.obsId)).toContain(row.id);
      if (!immediate) expect(embedding.embed).toHaveBeenCalledTimes(1);
      expect(vectors.has(row.id)).toBe(true);
    } finally {
      vi.useRealTimers();
    }
  });

  it("keeps newer keywords/vectors and deletion while accepting unaffected rows from the same old batch", async () => {
    const entered = deferred<void>();
    const pending = deferred<Float32Array[]>();
    embedding.embedBatch.mockImplementationOnce(async () => { entered.resolve(); return pending.promise; });
    const old = indexRecords([
      observation("same", "antiquarium"), observation("unaffected", "moonstone"), observation("deleted", "obsoletezebra"),
    ], []);
    expect(getSearchIndex().has("unaffected")).toBe(true);
    await entered.promise;
    await indexRecords([observation("same", "xylophone")], []);
    getSearchIndex().remove("deleted");
    vectorIndexRemove("deleted");
    pending.resolve([oldVector(), oldVector(), oldVector()]);
    await old;
    expect([...vectors.get("same")!.embedding]).toEqual([0, 1]);
    expect([...vectors.get("unaffected")!.embedding]).toEqual([1, 0]);
    expect(vectors.has("deleted")).toBe(false);
    expect(getSearchIndex().has("deleted")).toBe(false);
    expect(getSearchIndex().search("xylophone").map((r) => r.obsId)).toEqual(["same"]);
    expect(getSearchIndex().search("antiquarium")).toEqual([]);
  });

  it("captures queued record revisions before an earlier vector batch awaits", async () => {
    vi.stubEnv("REBUILD_EMBED_BATCH_SIZE", "1");
    const entered = deferred<void>();
    const pending = deferred<Float32Array[]>();
    embedding.embedBatch.mockImplementationOnce(async () => { entered.resolve(); return pending.promise; });
    const indexing = indexRecords([observation("first"), observation("queued", "antiquarium")], []);
    await entered.promise;
    getSearchIndex().add(observation("queued", "xylophone"));
    vectors.add("queued", "session", newVector());
    pending.resolve([oldVector()]);
    await indexing;
    expect(embedding.embedBatch).toHaveBeenCalledTimes(1);
    expect([...vectors.get("queued")!.embedding]).toEqual([0, 1]);
    expect(getSearchIndex().search("antiquarium")).toEqual([]);
  });

  it("does not cancel an absent-ID vector write when another ID is removed", async () => {
    const pending = deferred<Float32Array>();
    embedding.embed.mockReturnValueOnce(pending.promise);
    const adding = vectorIndexAddGuarded("absent", "session", "new text", context("absent"));
    getSearchIndex().remove("unrelated");
    vectorIndexRemove("also-unrelated");
    pending.resolve(oldVector());
    expect(await adding).toBe(true);
    expect([...vectors.get("absent")!.embedding]).toEqual([1, 0]);
  });

  it("rejects an absent-ID completion after delete/add/delete returns the ID to absence", async () => {
    const pending = deferred<Float32Array>();
    embedding.embed.mockReturnValueOnce(pending.promise);
    const adding = vectorIndexAddGuarded("absent", "session", "old text", context("absent"));
    getSearchIndex().remove("absent");
    getSearchIndex().add(observation("absent", "new text"));
    getSearchIndex().remove("absent");
    pending.resolve(oldVector());
    expect(await adding).toBe(false);
    expect(vectors.has("absent")).toBe(false);
    expect(await vectorIndexAddGuarded("absent", "session", "deliberate new add", context("absent"))).toBe(true);
  });

  it.each(["clear", "restore", "provider", "vector"] as const)("rejects batch completion after %s replacement", async (change) => {
    getSearchIndex().add(observation("doc"));
    const pending = deferred<Float32Array[]>();
    embedding.embedBatch.mockReturnValueOnce(pending.promise);
    const adding = vectorIndexAddBatchGuarded([job("doc")]);
    let replacement: VectorIndex | undefined;
    if (change === "clear") getSearchIndex().clear();
    if (change === "restore") {
      const restored = new SearchIndex(); restored.add(observation("doc"));
      getSearchIndex().restoreFrom(restored);
    }
    if (change === "provider") setEmbeddingProvider(provider());
    if (change === "vector") { replacement = new VectorIndex(); setVectorIndex(replacement); }
    pending.resolve([oldVector()]);
    expect(await adding).toEqual({ ok: 0, fail: 0, skipped: 1 });
    expect(vectors.has("doc")).toBe(false);
    expect(replacement?.has("doc") ?? false).toBe(false);
  });

  it("skips outdated jobs returned by keyword rebuild without submitting them to the provider", async () => {
    const rows = [observation("changed"), observation("deleted")];
    const kv = {
      list: async (scope: string) => scope === KV.sessions ? [{ id: "session" }]
        : scope === KV.observations("session") ? rows : [],
    };
    const rebuilt = await rebuildKeywordIndex(kv as never, "2020-01-01T00:00:00.000Z");
    expect(rebuilt.vectorJobs).toHaveLength(2);
    getSearchIndex().add(observation("changed", "newer"));
    getSearchIndex().remove("deleted");
    const result = await backfillVectorBacklog(rebuilt.vectorJobs, { pauseMs: 0 });
    expect(result).toEqual({ added: 0, failed: 0, remaining: 1, complete: false });
    expect(getPendingVectorBackfillCount()).toBe(1);
    expect(embedding.embedBatch).not.toHaveBeenCalled();
  });

  it("retains edited rows without replacement vectors when a superseded in-flight provider rejects", async () => {
    getSearchIndex().add(observation("a")); getSearchIndex().add(observation("b"));
    const pending = deferred<Float32Array[]>();
    const entered = deferred<void>();
    embedding.embedBatch.mockImplementationOnce(async () => { entered.resolve(); return pending.promise; });
    const jobs = [job("a"), job("b")].map((j) => ({ ...j, revision: getSearchIndex().watchRevision(j.id) }));
    const backlog = backfillVectorBacklog(jobs, { pauseMs: 0 });
    await entered.promise;
    getSearchIndex().remove("a"); getSearchIndex().add(observation("b", "newer"));
    pending.reject(new Error("provider offline"));
    expect(await backlog).toEqual({ added: 0, failed: 0, remaining: 1, complete: false });
    expect(getPendingVectorBackfillCount()).toBe(1);
    expect(vectors.size).toBe(0);
    jobs.forEach((j) => j.revision.release());
  });

  it("keeps only current failed jobs pending when an in-flight batch is partly superseded", async () => {
    getSearchIndex().add(observation("a")); getSearchIndex().add(observation("b"));
    const pending = deferred<Float32Array[]>();
    const entered = deferred<void>();
    embedding.embedBatch.mockImplementationOnce(async () => { entered.resolve(); return pending.promise; });
    const jobs = [job("a"), job("b")].map((j) => ({ ...j, revision: getSearchIndex().watchRevision(j.id) }));
    const backlog = backfillVectorBacklog(jobs, { pauseMs: 0 });
    await entered.promise;
    getSearchIndex().remove("a");
    pending.reject(new Error("provider offline"));
    expect(await backlog).toEqual({ added: 0, failed: 1, remaining: 1, complete: false });
    expect(getPendingVectorBackfillCount()).toBe(1);
    expect(await backfillVectorBacklog(jobs, { pauseMs: 0 })).toEqual({ added: 1, failed: 0, remaining: 0, complete: true });
    expect(vectors.has("a")).toBe(false); expect(vectors.has("b")).toBe(true);
    jobs.forEach((j) => j.revision.release());
  });

  it("allows a custom commit callback to reject ownership lost during its own await", async () => {
    getSearchIndex().add(observation("doc"));
    const entered = deferred<void>();
    const resume = deferred<void>();
    const adding = vectorIndexAddGuarded("doc", "session", "old", context("doc"), async (value, isCurrent) => {
      entered.resolve(); await resume.promise;
      if (!isCurrent()) return false;
      vectors.add("doc", "session", value); return true;
    });
    await entered.promise;
    getSearchIndex().add(observation("doc", "newer"));
    vectors.add("doc", "session", oldVector());
    resume.resolve();
    expect(await adding).toBe(false);
    expect([...vectors.get("doc")!.embedding]).toEqual([1, 0]);
  });

  it.each(["provider", "callback"] as const)("can retry an absent ID after %s failure", async (failure) => {
    if (failure === "provider") embedding.embed.mockRejectedValueOnce(new Error("provider offline"));
    const failed = await vectorIndexAddGuarded("absent", "session", "text", context("absent"), failure === "callback"
      ? async () => { throw new Error("callback failed"); } : undefined);
    expect(failed).toBe(false);
    expect(vectors.has("absent")).toBe(false);
    expect(await vectorIndexAddGuarded("absent", "session", "retry", context("absent"))).toBe(true);
    expect([...vectors.get("absent")!.embedding]).toEqual([0, 1]);
  });
});
