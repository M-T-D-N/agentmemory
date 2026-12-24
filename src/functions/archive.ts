import type { IIIClient } from "iii-sdk";
import type {
  ArchiveManifest,
  CompressedObservation,
  GraphEdge,
  GraphNode,
  GraphSnapshot,
  Memory,
  Session,
} from "../types.js";
import type { StateKV } from "../state/kv.js";
import { KV } from "../state/schema.js";
import { withKeyedLock, withKeyedLocks } from "../state/keyed-mutex.js";
import { getGraphGeneration, pinGraphState } from "../state/graph-generation.js";
import { createGraphIndexReader } from "../state/graph-retrieval-index.js";
import { addSessionToProjectIndex, removeSessionFromProjectIndex } from "../state/session-index.js";
import { indexObservationSession, shardFor, unindexObservationSession } from "../state/obs-index.js";
import { address, digest, lifecycle } from "./lifecycle.js";
import { flushIndexSave, getSearchIndex, indexRecords, vectorIndexRemove } from "./search.js";
import { readTurnText } from "./observation-source.js";

interface Input {
  entityType: "session" | "memory" | "observation" | "node" | "edge";
  id: string;
  project: string;
  sessionId?: string;
  action: "archive" | "restore";
  requestId: string;
  fingerprint?: string;
}
type Row = ArchiveManifest["rows"][number];
type Owner = { project?: string; properties?: { project?: string } };

const valid = (s: unknown): s is string => typeof s === "string" && !!s && s.trim() === s;
const conflict = (): never => {
  throw Error("archive_conflict");
};

function checkOwner(row: Owner, project: string) {
  if ((row.project ?? row.properties?.project ?? "global") !== project) conflict();
}

async function resolveRows(kv: StateKV, d: Input, sid: string) {
  const rows: Row[] = [];
  const add = async (scope: string, id: string, required = false, mask?: unknown) => {
    const value = await kv.get(scope, id);
    if (value === null) {
      if (required) conflict();
      return;
    }
    rows.push({ scope, id, hash: digest(value), mask });
  };
  const bucket = KV.observations(sid);
  if (sid) {
    const owner = await kv.get<Session>(KV.sessions, sid);
    if (!owner || owner.id !== sid || owner.project !== d.project) return conflict();
    if (d.entityType === "session") {
      for (const id of (await kv.listKeys(bucket)).sort()) await add(bucket, id, true);
      await add(KV.summaryRepairs, sid);
      await add(KV.graphCoverage, sid);
    } else {
      await add(bucket, d.id, true);
    }
    await add(KV.summaries, sid);
    // A generated title or summary may quote the hidden observation.
    const mask =
      d.entityType === "observation"
        ? {
            ...owner,
            fallbackTitle: undefined,
            firstPrompt: undefined,
            firstPromptAt: undefined,
            title: undefined,
            titleAt: undefined,
            agentTitleAt: undefined,
            summary: undefined,
            observationCount: Math.max(0, owner.observationCount - 1),
          }
        : undefined;
    await add(KV.sessions, sid, true, mask);
  } else if (d.entityType === "memory") {
    const memory = await kv.get<Memory>(KV.memories, d.id);
    if (!memory || memory.id !== d.id) return conflict();
    checkOwner(memory, d.project);
    await add(KV.memories, d.id, true);
    await add(KV.accessLog, d.id);
  } else {
    const node = d.entityType === "node";
    const edges: GraphEdge[] = [];
    if (node) {
      const value = await kv.get<GraphNode>(KV.graphNodes, d.id);
      if (!value || value.id !== d.id) return conflict();
      checkOwner(value as Owner, d.project);
      await add(KV.graphNodes, d.id, true);
      const reader = await createGraphIndexReader(kv);
      if (reader) {
        let cursor: string | null = null;
        do {
          const page = await reader.posting("adjacency", d.id, { cursor, limit: 128 });
          if (reader.exhausted) return conflict();
          for (const id of page.ids) {
            const edge = await kv.get<GraphEdge>(KV.graphEdges, id);
            if (!edge) return conflict();
            edges.push(edge);
          }
          cursor = page.cursor;
        } while (cursor);
        cursor = null;
        do {
          const history = await reader.posting("history", d.id, { cursor, limit: 128 });
          if (reader.exhausted) return conflict();
          for (const id of history.ids)
            if (!edges.some((edge) => edge.id === id)) await add(KV.graphEdgeHistory, id, true);
          cursor = history.cursor;
        } while (cursor);
        if (!(await reader.finish())) return conflict();
      } else if (
        typeof kv.listPage === "function"
          ? (await kv.listPage(KV.graphEdges, { limit: 1 })).total
          : (await kv.listKeys(KV.graphEdges)).length
      ) {
        throw Error("ready_graph_index_required");
      }
    } else {
      const value = await kv.get<GraphEdge>(KV.graphEdges, d.id);
      if (!value || value.id !== d.id) return conflict();
      checkOwner(value as Owner, d.project);
      edges.push(value);
    }
    // The point indexes, degree counters and bounded snapshot are read independently.
    // Save their exact versions too, so a later change can never be undone by restore.
    const removed = new Set(edges.map((e) => e.id));
    const degrees = new Map<string, number>();
    const sn = await kv.get<GraphSnapshot>(KV.graphSnapshot, "current");
    const dropMember = async (scope: string, key: string, ids: Set<string>) => {
      const memberKey = JSON.stringify([scope, key]);
      const membership = await kv.get<{ ids: string[] }>(KV.graphMembership, memberKey);
      const rest = membership?.ids.filter((id) => !ids.has(id)) ?? [];
      if (membership)
        await add(KV.graphMembership, memberKey, true, rest.length ? { ids: rest } : undefined);
      if (scope !== "adjacency") {
        const current = await kv.get<string>(scope, key);
        if (current && ids.has(current)) await add(scope, key, true, rest.at(-1));
      }
    };
    if (node) {
      const n = await kv.get<GraphNode>(KV.graphNodes, d.id);
      if (!n) return conflict();
      await dropMember(KV.graphNameIndex, n.type + "|" + n.name, new Set([d.id]));
      await add(KV.graphNodeDegree, d.id);
    }
    const edgeKeys = new Set<string>();
    const endpoints = new Set<string>();
    for (const edge of edges) {
      await add(KV.graphEdges, edge.id, true);
      await add(KV.graphEdgeHistory, edge.id);
      edgeKeys.add([edge.sourceNodeId, edge.targetNodeId, edge.type].join("|"));
      for (const endpoint of [edge.sourceNodeId, edge.targetNodeId]) {
        endpoints.add(endpoint);
        if (
          (node && endpoint === d.id) ||
          (sn?.selfLinksExcluded && edge.sourceNodeId === edge.targetNodeId)
        )
          continue;
        degrees.set(endpoint, (degrees.get(endpoint) ?? 0) + 1);
      }
    }
    for (const key of edgeKeys) await dropMember(KV.graphEdgeKey, key, removed);
    for (const endpoint of endpoints) await dropMember("adjacency", endpoint, removed);
    for (const [key, delta] of degrees) {
      const degree = await kv.get<number>(KV.graphNodeDegree, key);
      if (degree !== null) await add(KV.graphNodeDegree, key, true, Math.max(0, degree - delta));
    }
    const snap = sn;
    if (snap) {
      if (snap.pendingMutation || snap.dirty) return conflict();
      const mask = structuredClone(snap);
      const ids = new Set(edges.map((e) => e.id));
      mask.topEdges = mask.topEdges.filter((e) => !ids.has(e.id));
      for (const [key, delta] of degrees)
        if (Object.hasOwn(mask.topDegrees, key)) {
          mask.topDegrees[key] = Math.max(0, mask.topDegrees[key]! - delta);
        }
      mask.stats.totalEdges -= edges.length;
      for (const edge of edges)
        mask.stats.edgesByType[edge.type] = Math.max(0, (mask.stats.edgesByType[edge.type] ?? 0) - 1);
      if (node) {
        mask.topNodes = mask.topNodes.filter((n) => n.id !== d.id);
        delete mask.topDegrees[d.id];
        mask.stats.totalNodes--;
        const n = await kv.get<GraphNode>(KV.graphNodes, d.id);
        if (n) mask.stats.nodesByType[n.type] = Math.max(0, (mask.stats.nodesByType[n.type] ?? 0) - 1);
      }
      await add(KV.graphSnapshot, "current", true, mask);
    }
  }
  return rows;
}

async function transition(kv: StateKV, d: Input, sid: string) {
  const restoring = d.action === "restore";
  const id = address(d.entityType, d.id, d.entityType === "observation" ? sid : "");
  const input = digest(d);
  const op = "archive:" + digest(d.requestId);
  const done = await kv.get<{
    input: string;
    fingerprint: string;
    cleanup?: { id: string; rows: string[] };
  }>(KV.lifecycle, op);
  if (done) {
    if (done.input !== input) return conflict();
    if (done.cleanup)
      await finishRestore(kv, op, input, done.fingerprint, done.cleanup.id, done.cleanup.rows);
    return { success: true, fingerprint: done.fingerprint, replayed: true };
  }
  const generation = !sid && d.entityType !== "memory" ? await getGraphGeneration(kv) : null;
  let state = await kv.get<ArchiveManifest>(KV.lifecycle, id);
  if (!state) {
    if (restoring || (sid && (await kv.get(KV.lifecycle, address("session", sid))))) return conflict();
    const rows = await resolveRows(kv, d, sid);
    const fingerprint = digest([d.project, id, generation, rows, op]);
    state = { op, project: d.project, generation, rows, fingerprint, input, phase: "moving" };
  }
  const { rows, fingerprint } = state;
  if (
    !rows ||
    generation !== state.generation ||
    state.project !== d.project ||
    digest([d.project, id, generation, rows, state.op]) !== fingerprint ||
    (restoring ? d.fingerprint !== fingerprint || state.phase === "moving" : state.phase === "restoring") ||
    (state.phase !== "hidden" && state.input !== input)
  )
    return conflict();
  if (!restoring && state.phase === "hidden") {
    if (state.input !== input) return conflict();
    await kv.set(KV.lifecycle, op, { input, fingerprint });
    return { success: true, fingerprint, replayed: true };
  }
  const vault = (row: Row) => digest([id, fingerprint, row.scope, row.id]);
  const bucket = KV.observations(sid);
  const indexes = new Set<string>();
  if (sid && d.entityType === "observation" && (await kv.get(KV.lifecycle, address("session", sid))))
    return conflict();
  if (sid && d.entityType === "session") {
    const expected = new Set(rows.filter((row) => row.scope === bucket).map((row) => row.id));
    if ((await kv.listKeys(bucket)).some((key) => !expected.has(key))) return conflict();
  }
  const items: Array<{ row: Row; value: unknown }> = [];
  // Preflight every destination before writing any. A resume accepts just its own exact copies.
  for (const row of rows) {
    const live = await kv.get(row.scope, row.id);
    const saved = await kv.get(KV.archiveRows, vault(row));
    const original = digest(live) === row.hash;
    const hidden = digest(live) === digest(row.mask ?? null);
    if (restoring && state.phase === "hidden" ? !hidden : !original && !hidden) return conflict();
    if (((restoring || !original) && saved === null) || (saved !== null && digest(saved) !== row.hash))
      return conflict();
    const value = saved ?? live;
    if (row.scope === bucket) {
      const obs = value as CompressedObservation;
      if (obs.sessionId !== sid || obs.id !== row.id) return conflict();
      const location = await kv.get<string>(KV.obsSessionIndex(shardFor(obs.id)), obs.id);
      if (location && location !== sid) return conflict();
      if (obs.turnText) await readTurnText(kv, obs);
      if (obs.captureKey) indexes.add(address("event", obs.captureKey, sid));
    }
    if (row.scope === KV.graphEdges) indexes.add(address("edge", row.id));
    items.push({ row, value });
  }
  indexes.delete(id);
  for (const key of indexes) {
    const held = await kv.get<{ parent: string }>(KV.lifecycle, key);
    if (held && held.parent !== id) return conflict();
  }
  await kv.set(KV.lifecycle, "active", true);
  await kv.set(KV.lifecycle, id, { ...state, input, phase: restoring ? "restoring" : "moving" });
  for (const key of indexes) await kv.set(KV.lifecycle, key, { parent: id });
  if (!restoring) {
    for (const { row, value } of items) {
      await kv.set(KV.archiveRows, vault(row), value);
      if (digest(await kv.get(KV.archiveRows, vault(row))) !== row.hash) return conflict();
    }
  }
  for (const { row, value } of items) {
    const current = await kv.get(row.scope, row.id);
    if (restoring) {
      if (digest(current) !== row.hash) {
        if (digest(current) !== digest(row.mask ?? null)) return conflict();
        await kv.set(row.scope, row.id, value);
      }
    } else if (digest(current) === row.hash) {
      if (row.mask !== undefined) await kv.set(row.scope, row.id, row.mask);
      else await kv.delete(row.scope, row.id);
    } else if (digest(current) !== digest(row.mask ?? null)) return conflict();
    if (row.scope === KV.memories || row.scope === bucket) {
      getSearchIndex().remove(row.id);
      vectorIndexRemove(row.id);
      if (row.scope === bucket) {
        if (restoring) await indexObservationSession(kv, row.id, sid);
        else await unindexObservationSession(kv, row.id);
      }
    }
    if (row.scope === KV.sessions && !row.mask) {
      if (restoring) await addSessionToProjectIndex(kv, d.project, value as Session);
      else await removeSessionFromProjectIndex(kv, d.project, sid);
    }
  }
  if (restoring)
    await indexRecords(
      items.filter((x) => x.row.scope === bucket).map((x) => x.value as CompressedObservation),
      items.filter((x) => x.row.scope === KV.memories).map((x) => x.value as Memory),
      kv,
    );
  await flushIndexSave();
  if (restoring) {
    for (const key of indexes) await kv.delete(KV.lifecycle, key);
    await kv.set(KV.lifecycle, op, { input, fingerprint, cleanup: { id, rows: rows.map(vault) } });
    await finishRestore(kv, op, input, fingerprint, id, rows.map(vault));
  } else {
    await kv.set(KV.lifecycle, id, { ...state, phase: "hidden" });
    await kv.set(KV.lifecycle, op, { input, fingerprint });
  }
  return { success: true, fingerprint };
}

async function finishRestore(
  kv: StateKV,
  op: string,
  input: string,
  fingerprint: string,
  id: string,
  keys: string[],
) {
  const held = await kv.get<ArchiveManifest>(KV.lifecycle, id);
  if (held?.input === input) await kv.delete(KV.lifecycle, id);
  for (const key of keys) await kv.delete(KV.archiveRows, key);
  await kv.set(KV.lifecycle, op, { input, fingerprint });
}

export function registerArchive(sdk: IIIClient, state: StateKV) {
  sdk.registerFunction("mem::archive", async (d: Input) => {
    if (
      !d ||
      !["session", "observation", "memory", "node", "edge"].includes(d.entityType) ||
      !["archive", "restore"].includes(d.action) ||
      !valid(d.id) ||
      !valid(d.project) ||
      !valid(d.requestId) ||
      (d.entityType === "observation" && !valid(d.sessionId)) ||
      (d.entityType === "session" && d.sessionId !== undefined && d.sessionId !== d.id)
    ) {
      return { success: false, error: "invalid_archive_request" };
    }
    const sid = d.entityType === "session" ? d.id : d.entityType === "observation" ? d.sessionId! : "";
    const locks = sid
      ? ["obs:" + sid]
      : d.entityType === "memory"
        ? ["mem:remember", "mem:access:" + d.id]
        : ["graph:persist"];
    try {
      return await lifecycle(() =>
        withKeyedLock("lifecycle:project:" + d.project, () =>
          withKeyedLocks(locks, async () => transition(await pinGraphState(state), d, sid)),
        ),
      );
    } catch (err) {
      return { success: false, error: err instanceof Error ? err.message : "archive_failed" };
    }
  });
}
