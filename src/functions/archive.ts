import type { IIIClient } from "iii-sdk";
import type {
  ArchiveManifest,
  CompressedObservation,
  GraphEdge,
  GraphNode,
  Facet,
  Memory,
  Session,
} from "../types.js";
import type { StateKV } from "../state/kv.js";
import { KV } from "../state/schema.js";
import { codexTurnsEnabled, MAX_IMPORT_OBS_PER_SESSION } from "../config.js";
import { withKeyedLock } from "../state/keyed-mutex.js";
import { nextFirstPrompt, titleFromPrompt } from "./session-title.js";
import { assertGraphWritable, getGraphGeneration, GRAPH_TRANSITION, pinGraphState } from "../state/graph-generation.js";
import { createGraphIndexReader } from "../state/graph-retrieval-index.js";
import { addSessionToProjectIndex, removeSessionFromProjectIndex } from "../state/session-index.js";
import { indexObservationSession, shardFor, unindexObservationSession } from "../state/obs-index.js";
import { recordAudit } from "./audit.js";
import { checkArchiveRow, persistGraphRecords } from "../state/graph-ingestion.js";
import { address, digest, lifecycle, lifecycleLocks, eventAddresses, graphOwnerProject,
  sessionVault, imageVault, type ObservationVault } from "./lifecycle.js";
import { accessHold, accessVault } from "./access-tracker.js";
import { turnVault } from "../capture/event-record.js";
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
type CleanupKey = string | { key: string; owner: string };
type Owner = { project?: string; properties?: { project?: string } };

const valid = (s: unknown): s is string => typeof s === "string" && !!s && s.trim() === s;
const conflict = (): never => {
  throw Error("archive_conflict");
};

function checkOwner(row: Owner, project: string) {
  if (graphOwnerProject(row) !== project) conflict();
}

function endpointIdentity(node: GraphNode) {
  const project = graphOwnerProject(node);
  return { id: node.id, project, identity: digest([node.id, project, node.type, node.name, node.createdAt]) };
}

const edgeIdentity = (edge: GraphEdge) =>
  digest([edge.id, graphOwnerProject(edge), edge.sourceNodeId, edge.targetNodeId, edge.type, edge.createdAt]);

// If two peers are hidden separately, only the first still sees both
// members in the live index. Carry its reciprocal proof into the second
// manifest so either restore order works. Never admit a new key collision.
async function hiddenPeers(kv: StateKV) {
  const peers = new Map<string, Array<{ row: Row; vault: string }>>();
  if (!await kv.get(KV.lifecycle, "active")) return peers;
  for (const key of await kv.listKeys(KV.lifecycle)) {
    if (!/^[a-f0-9]{64}$/.test(key)) continue;
    const m = await kv.get<Manifest>(KV.lifecycle,key);
    if (m?.phase !== "hidden") continue;
    const record = (row: Row, vault: string) => {
      for (const peer of row.parallelNodes ?? row.parallelEdges ?? []) {
        const list = peers.get(peer) ?? [];
        list.push({ row, vault });
        peers.set(peer,list);
      }
    };
    for (const row of m.rows) if (row.scope === KV.graphEdges || row.scope === KV.graphNodes)
      record(row,digest([key,m.fingerprint,row.scope,row.id]));
    for (const {row,vault} of m.deferred ?? []) if (row.scope === KV.graphEdges) record(row,vault);
  }
  return peers;
}

async function parallelNodes(kv: StateKV, node: GraphNode) {
  const key = `${node.type}|${node.name}`;
  const canonical = await kv.get<string>(KV.graphNameIndex, key);
  const members = await kv.get<{ ids: string[] }>(KV.graphMembership, JSON.stringify([KV.graphNameIndex, key]));
  const ids = new Set(members?.ids ?? []);
  if (canonical) {
    ids.delete(canonical);
    ids.add(canonical);
  }
  const ordered = [...ids];
  const followers = ordered.slice(ordered.indexOf(node.id) + 1);
  ids.delete(node.id);
  const identities: string[] = [];
  for (const id of ids) {
    const other = await kv.get<GraphNode>(KV.graphNodes, id);
    if (!other || other.id !== id || other.name !== node.name || other.type !== node.type) return conflict();
    identities.push(endpointIdentity(other).identity);
  }
  return { identities, followers };
}

async function parallelEdges(kv: StateKV, edge: GraphEdge) {
  const keys = [`${edge.sourceNodeId}|${edge.targetNodeId}|${edge.type}`];
  if (edge.type === "related_to") keys.push(`${edge.targetNodeId}|${edge.sourceNodeId}|${edge.type}`);
  const ids = new Set<string>();
  let followers: string[] = [];
  for (const key of keys) {
    const canonical = await kv.get<string>(KV.graphEdgeKey, key);
    const members = await kv.get<{ ids: string[] }>(KV.graphMembership, JSON.stringify([KV.graphEdgeKey, key]));
    const ordered = new Set(members?.ids ?? []);
    if (canonical) {
      ordered.delete(canonical);
      ordered.add(canonical);
    }
    if (key === keys[0]) {
      const direct = [...ordered];
      followers = direct.slice(direct.indexOf(edge.id) + 1);
    }
    for (const id of ordered) ids.add(id);
  }
  ids.delete(edge.id);
  const identities: string[] = [];
  for (const id of ids) {
    const other = await kv.get<GraphEdge>(KV.graphEdges, id);
    if (!other || other.id !== id) return conflict();
    identities.push(edgeIdentity(other));
  }
  return { identities: identities.sort(), followers };
}

async function resolveRows(kv: StateKV, d: Input, sid: string) {
  const rows: Row[] = [];
  const endpoints = new Map<string, ReturnType<typeof endpointIdentity>>();
  let hidden: Awaited<ReturnType<typeof hiddenPeers>> | undefined;
  const add = async (scope: string, id: string, required = false, mask?: unknown) => {
    const value = await kv.get(scope, id);
    if (value === null) {
      if (required) conflict();
      return;
    }
    const row: Row = { scope, id, hash: digest(value), mask };
    if (scope === KV.graphNodes && !(value as GraphNode).stale) {
      const node = value as GraphNode;
      const peers = await parallelNodes(kv, node);
      hidden ??= await hiddenPeers(kv);
      for (const {row: peer, vault} of hidden.get(endpointIdentity(node).identity) ?? []) {
        const other = await kv.get<GraphNode>(KV.archiveRows, vault);
        if (!other || digest(other) !== peer.hash) return conflict();
        peers.identities.push(endpointIdentity(other).identity);
        if (!peer.nodeFollowers?.includes(id)) peers.followers.push(other.id);
      }
      if (peers.identities.length) row.parallelNodes = peers.identities.sort();
      if (peers.followers.length) row.nodeFollowers = peers.followers;
    }
    if (scope === KV.graphEdges || scope === KV.graphEdgeHistory) {
      const edge = value as GraphEdge;
      if (scope === KV.graphEdges && !edge.stale && edge.isLatest !== false) {
        const peers = await parallelEdges(kv, edge);
        hidden ??= await hiddenPeers(kv);
        for (const {row: peer, vault} of hidden.get(edgeIdentity(edge)) ?? []) {
          const other = await kv.get<GraphEdge>(KV.archiveRows,vault);
          if (!other || digest(other) !== peer.hash) return conflict();
          peers.identities.push(edgeIdentity(other));
          if (edge.sourceNodeId === other.sourceNodeId && edge.targetNodeId === other.targetNodeId &&
              !peer.edgeFollowers?.includes(edge.id)) peers.followers.push(other.id);
        }
        peers.identities.sort();
        if (peers.identities.length) row.parallelEdges = peers.identities;
        if (peers.followers.length) row.edgeFollowers = peers.followers;
      }
      row.endpoints = [];
      for (const end of new Set([edge.sourceNodeId, edge.targetNodeId])) {
        if (!end) continue;
        let identity = endpoints.get(end);
        if (!identity) {
          const node = await kv.get<GraphNode>(KV.graphNodes, end);
          if (!node) {
            const project = graphOwnerProject(edge);
            if (await kv.get(KV.lifecycle, address(project, "node", end))) return conflict();
            row.endpoints.push({ id: end, project, identity: null });
            continue;
          }
          if (node.id !== end) return conflict();
          identity = endpointIdentity(node);
          endpoints.set(end, identity);
        }
        row.endpoints.push(identity);
      }
    }
    rows.push(row);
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
    if ((memory.project || "global") !== d.project) return conflict();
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
    for (const edge of edges) {
      await add(KV.graphEdges, edge.id, true);
      if (!rows.some((r) => r.scope === KV.graphEdgeHistory && r.id === edge.id))
        await add(KV.graphEdgeHistory, edge.id);
    }
  }
  const targets = new Set(
    rows.filter((r) => r.scope === bucket || r.scope === KV.memories).map((r) => r.id),
  );
  if (targets.size)
    for (const facet of await kv.list<Facet>(KV.facets)) {
      if (
        targets.has(facet.targetId) &&
        facet.targetType === (d.entityType === "memory" ? "memory" : "observation")
      )
        await add(KV.facets, facet.id, true);
    }
  return rows;
}

type Deferred = { row: Row; vault: string; parent: string };
type Manifest = ArchiveManifest & { deferred?: Deferred[]; at: string; restoringGeneration?: string | null; pendingHeader?: Session };
const maskedFields = ["fallbackTitle", "firstPrompt", "firstPromptAt", "title", "titleAt", "agentTitleAt", "summary"] as const;
const metadata = (header: Session) => Object.fromEntries(maskedFields.map(key => [key, header[key]]));
// Renames replace a title and its timestamps, not the masked first prompt.
// Keep each value paired with its own timestamps and the original forget fence.
function mergeMaskedHeader(saved: Session, visible: Session): Session {
  // A prompt recorded while the original is masked appears to be first.
  // Reapply prompt ordering against the saved session. Explicit names and
  // session starts have no prompt timestamps and still override old values.
  const takeTitle = visible.title !== undefined && (!visible.titleAt ||
    titleFromPrompt(saved, visible.title, visible.titleAt));
  const takePrompt = visible.firstPrompt !== undefined && (!visible.firstPromptAt ||
    nextFirstPrompt(saved, visible.firstPrompt, visible.firstPromptAt));
  return {
    ...saved,
    ...(takeTitle && {
      title: visible.title, titleAt: visible.titleAt, agentTitleAt: visible.agentTitleAt,
    }),
    ...(takePrompt && {
      firstPrompt: visible.firstPrompt, firstPromptAt: visible.firstPromptAt,
    }),
    fallbackTitle: visible.fallbackTitle ?? saved.fallbackTitle,
    summary: visible.summary ?? saved.summary,
  };
}
async function transition(root: StateKV, d: Input, sid: string) {
  const kv = await pinGraphState(root);
  const restoring = d.action === "restore";
  const id = address(d.project, d.entityType, d.id, d.entityType === "observation" ? sid : "");
  const input = digest(d);
  const op = "archive:" + digest(d.requestId);
  const done = await kv.get<{
    input: string;
    fingerprint: string;
    cleanup?: { id: string; rows: CleanupKey[] };
  }>(KV.lifecycle, op);
  if (done) {
    if (done.input !== input) return conflict();
    if (done.cleanup)
      await finishRestore(kv, op, input, done.fingerprint, done.cleanup.id, done.cleanup.rows);
    return { success: true, fingerprint: done.fingerprint, replayed: true };
  }
  const generation = !sid && d.entityType !== "memory" ? await getGraphGeneration(kv) : null;
  const graph = d.entityType === "edge" || d.entityType === "node";
  if (graph) await assertGraphWritable(kv, id);
  let state = await kv.get<Manifest>(KV.lifecycle, id);
  if (!state) {
    // The vault itself still has a single slot per ID across projects.
    if (d.entityType === "memory" && await accessHold(kv, d.id)) return conflict();
    if (restoring || (sid && (await kv.get(KV.lifecycle, address(d.project, "session", sid)))))
      return conflict();
    const rows = await resolveRows(kv, d, sid);
    const fingerprint = digest([d.project, id, generation, rows, op]);
    state = {
      op,
      at: new Date().toISOString(),
      project: d.project,
      generation,
      rows,
      fingerprint,
      input,
      phase: "moving",
    };
  }
  const { rows: owned, fingerprint } = state;
  const rows = [...owned, ...(state.deferred ?? []).map((x) => x.row)];
  const at = restoring && state.phase === "hidden" ? new Date().toISOString() : state.at;
  if (
    !owned ||
    (state.phase !== "hidden" && generation !== (state.restoringGeneration === undefined ? state.generation : state.restoringGeneration)) ||
    state.project !== d.project ||
    digest([d.project, id, state.generation, owned, state.op]) !== fingerprint ||
    (restoring ? d.fingerprint !== fingerprint || state.phase === "moving" : state.phase === "restoring") ||
    (state.phase !== "hidden" && state.input !== input)
  )
    return conflict();
  if (!restoring && state.phase === "hidden") {
    if (state.input !== input) return conflict();
    await kv.set(KV.lifecycle, op, { input, fingerprint });
    return { success: true, fingerprint, replayed: true };
  }
  const vault = (row: Row) =>
    state.deferred?.find((x) => x.row === row)?.vault ?? digest([id, fingerprint, row.scope, row.id]);
  const bucket = KV.observations(sid);
  const indexes = new Set<string>();
  if (
    sid &&
    d.entityType === "observation" &&
    (await kv.get(KV.lifecycle, address(d.project, "session", sid)))
  )
    return conflict();
  if (sid && (d.entityType === "session" || (restoring && codexTurnsEnabled()))) {
    const expected = new Set(rows.filter((row) => row.scope === bucket).map((row) => row.id));
    const live = await kv.listKeys(bucket);
    if (d.entityType === "session" && live.some(key => !expected.has(key))) return conflict();
    // Capture can fill a vacated slot. Count the union under obs:<sid>
    // before publishing a restore, including retries after a lost reply.
    if (restoring && codexTurnsEnabled() && new Set([...live, ...expected]).size > MAX_IMPORT_OBS_PER_SESSION)
      return { success: false, error: "session_capacity" };
  }
  if (graph) await kv.get(KV.graphSnapshot, "current"); // Recover interrupted journal before preflight.
  const header = rows.find((r) => r.scope === KV.sessions);
  const unchanged = !!header && digest(await kv.get(KV.sessions, sid)) === digest(header.mask ?? null);
  const sharedKey = sessionVault(d.project, sid);
  const shared = d.entityType === "observation" ? await kv.get<ObservationVault>(KV.archiveRows, sharedKey) : null;
  const last = shared?.holders.length === 1 && shared.holders[0] === id;
  const edgeKeys = new Map<Row,string>();
  const items: Array<{ row: Row; value: unknown }> = [];
  // Preflight every destination before writing any. A resume accepts just its own exact copies.
  for (const row of rows) {
    const live = await kv.get(row.scope, row.id);
    const saved = await kv.get(KV.archiveRows, vault(row));
    if (d.entityType === "observation" && row.scope === KV.sessions) {
      const owner = live as Session,
        initial = row.mask as Session;
      if (
        !owner ||
        owner.project !== d.project ||
        owner.id !== sid ||
        (owner.firstStartedAt ?? owner.startedAt) !== (initial.firstStartedAt ?? initial.startedAt) ||
        owner.agentId !== initial.agentId
      )
        return conflict();
      // A prompt can change the visible header after moving is durable
      // but before either the shared or the row-specific copy is written.
      const original = saved ?? (!restoring && [state.pendingHeader, shared?.header, owner]
        .find(value => value && digest(value) === row.hash));
      if (!original || digest(original) !== row.hash) return conflict();
      items.push({ row, value: original });
      continue;
    }
    if (d.entityType === "observation" && row.scope === KV.summaries && restoring && (shared || !unchanged || live))
      continue;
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
      for (const key of eventAddresses(d.project, sid, obs)) indexes.add(key);
    }
    if (row.scope === KV.graphEdges) {
      const key = address(graphOwnerProject(value), "edge", row.id);
      indexes.add(key);
      edgeKeys.set(row, key);
    }
    items.push({ row, value });
  }
  indexes.delete(id);
  for (const key of indexes) {
    const held = await kv.get<{ parent: string }>(KV.lifecycle, key);
    if (
      held &&
      held.parent !== id &&
      !state.deferred?.some((x) => x.parent === held.parent && edgeKeys.get(x.row) === key)
    )
      return conflict();
  }
  // A shared edge remains in its vault until the last endpoint is visible.
  const transfers = new Map<string, Manifest>();
  const deferred = new Set<Row>();
  if (graph && restoring) {
    for (const item of items) {
      if (item.row.scope === KV.graphNodes && !(item.value as GraphNode).stale) {
        const original = new Set(item.row.parallelNodes);
        const peers = await parallelNodes(kv, item.value as GraphNode);
        if (peers.identities.some(peer => !original.has(peer))) return conflict();
      }
      if (item.row.scope !== KV.graphEdges && item.row.scope !== KV.graphEdgeHistory) continue;
      const edge = item.value as GraphEdge;
      if (item.row.scope === KV.graphEdges && !edge.stale && edge.isLatest !== false) {
        const original = new Set(item.row.parallelEdges);
        if ((await parallelEdges(kv, edge)).identities.some(peer => !original.has(peer))) return conflict();
      }
      for (const end of [edge.sourceNodeId, edge.targetNodeId]) {
        if (!end) continue;
        const expected = item.row.endpoints?.find(node => node.id === end);
        if (!expected && (item.row.endpoints || generation !== state.generation)) return conflict();
        if (expected?.identity === null) {
          if (await kv.get(KV.graphNodes, end) || await kv.get(KV.lifecycle, address(expected.project, "node", end)))
            return conflict();
          continue;
        }
        const matches = (node: GraphNode | null) => node?.id === end &&
          (!expected || endpointIdentity(node).identity === expected.identity);
        if (d.entityType === "node" && end === d.id) {
          if (!matches(items.find(x => x.row.scope === KV.graphNodes)?.value as GraphNode)) return conflict();
          continue;
        }
        const nodeKey = address(expected?.project ?? d.project, "node", end);
        const other = transfers.get(nodeKey) ?? (await kv.get<Manifest>(KV.lifecycle, nodeKey));
        if (!other) {
          if (!matches(await kv.get<GraphNode>(KV.graphNodes, end))) return conflict();
          continue;
        }
        if (other.phase !== "hidden") return conflict();
        const owner = other.rows.find(row => row.scope === KV.graphNodes && row.id === end);
        if (!owner) return conflict();
        const saved = await kv.get<GraphNode>(KV.archiveRows, digest([nodeKey, other.fingerprint, owner.scope, end]));
        if (!matches(saved) || digest(saved) !== owner.hash) return conflict();
        const list = other.deferred ?? [];
        const prior = list.find((x) => x.vault === vault(item.row));
        const parent = state.deferred?.find((x) => x.row === item.row)?.parent ?? id;
        if (!prior)
          transfers.set(nodeKey, {
            ...other,
            deferred: [...list, { row: item.row, vault: vault(item.row), parent }],
          });
        deferred.add(item.row);
        if (item.row.scope === KV.graphEdges) indexes.delete(edgeKeys.get(item.row)!);
        break;
      }
    }
  }
  const applyGraph = async (checkOnly: boolean) => {
    const active = items.filter(x => !deferred.has(x.row));
    await persistGraphRecords(
      kv,
      active.filter(x => x.row.scope === KV.graphNodes).map(x => x.value as GraphNode),
      active.filter(x => x.row.scope === KV.graphEdges).map(x => x.value as GraphEdge),
      {
        archive: {
          checkOnly, remove: !restoring,
          nodeFollowers: new Map(active.filter(x => x.row.scope === KV.graphNodes && x.row.nodeFollowers)
            .map(x => [x.row.id, x.row.nodeFollowers!])),
          edgeFollowers: new Map(active.filter(x => x.row.scope === KV.graphEdges && x.row.edgeFollowers)
            .map(x => [x.row.id, x.row.edgeFollowers!])),
          history: active
            .filter(x => x.row.scope === KV.graphEdgeHistory)
            .map(({ row, value }) => ({ scope: row.scope, key: row.id, value: restoring ? value : null })),
        },
      },
    );
  };
  if (graph) {
    if (!restoring) for (const { row, value } of items) checkArchiveRow(row.scope, row.id, value);
    await applyGraph(true);
  }
  await kv.set(KV.lifecycle, "active", true);
  if (graph) await kv.set(KV.lifecycle, GRAPH_TRANSITION, id);
  const access = d.entityType === "memory" ? { key: accessVault(d.id), owner: id + ":" + fingerprint } : null;
  if (access) await kv.set(KV.archiveRows, access.key, access.owner);
  const pendingHeader = !restoring && d.entityType === "observation"
    ? items.find(item => item.row.scope === KV.sessions)!.value as Session : undefined;
  await kv.set(KV.lifecycle, id, { ...state, at, input, ...(pendingHeader && { pendingHeader }),
    phase: restoring ? "restoring" : "moving",
    ...(restoring ? { restoringGeneration: generation } : {}) });
  if (d.entityType === "observation" && !restoring && !shared?.holders.includes(id)) {
    // A later archive can mask a new title or summary written while the
    // first observation was hidden. Keep the most recent visible version
    // of each, without clearing a forget invalidation or losing holders.
    const header = pendingHeader!;
    const current = await kv.get<Session>(KV.sessions, sid);
    const initial = shared ? mergeMaskedHeader(shared.header, header) : header;
    const original = {
      ...shared,
      header: current && !shared?.metadataInvalidated && current.forgottenAt === initial.forgottenAt
        ? mergeMaskedHeader(initial, current) : initial,
      summary: items.find(item => item.row.scope === KV.summaries)?.value ?? shared?.summary ?? null,
      holders: shared?.holders ?? [],
    };
    await kv.set(KV.archiveRows, sharedKey, { ...original, holders: [...original.holders, id] });
  }
  for (const [key, next] of transfers) await kv.set(KV.lifecycle, key, next);
  if (!restoring) for (const key of indexes) await kv.set(KV.lifecycle, key, { parent: id });
  if (!restoring) {
    for (const { row, value } of items) {
      await kv.set(KV.archiveRows, vault(row), value);
      if (digest(await kv.get(KV.archiveRows, vault(row))) !== row.hash) return conflict();
      if (row.scope === bucket && (value as CompressedObservation).turnText) {
        await kv.set(KV.archiveRows, turnVault(sid, row.id), vault(row));
      }
    }
  }
  if (graph) await applyGraph(false);
  const ownerKeys: CleanupKey[] = [];
  for (const { row, value } of items) {
    if (graph) continue;
    if (row.scope === KV.sessions && d.entityType === "observation") {
      const current = await kv.get<Session>(KV.sessions, sid);
      if (!current) return conflict();
      const count = (await kv.listKeys(bucket)).length;
      let next = current;
      if (!restoring) {
        // A resumed session may have new visible metadata after an interrupted
        // mask. Keep the immutable row copy and refresh only the shared header.
        if (shared?.holders.includes(id) && !shared.metadataInvalidated &&
            current.forgottenAt === shared.header.forgottenAt && digest(metadata(current)) !== digest({})) {
          await kv.set(KV.archiveRows, sharedKey, { ...shared, header: mergeMaskedHeader(shared.header, current) });
        }
        next = { ...current };
        for (const field of maskedFields) delete next[field];
      } else if (shared) {
        const summary = await kv.get(KV.summaries, sid);
        if (last && !shared.metadataInvalidated && current.forgottenAt === shared.header.forgottenAt) {
          if (digest(metadata(current)) === digest({}) && (!summary || digest(summary) === digest(shared.summary))) {
            if (!summary && shared.summary) await kv.set(KV.summaries, sid, shared.summary);
            next = { ...current, ...metadata(shared.header) };
          } else if (current.firstPromptAt || current.titleAt) {
            // A prompt can also arrive after a successful mask. Resolve just
            // the prompt-derived fields, leaving newer summaries untouched.
            const { firstPrompt, firstPromptAt, title, titleAt, agentTitleAt } = mergeMaskedHeader(shared.header, current);
            next = { ...current, firstPrompt, firstPromptAt, title, titleAt, agentTitleAt };
          } else if (current.agentTitleAt && current.firstPrompt === undefined && shared.header.firstPrompt !== undefined) {
            // A rename after the last hold also leaves the first prompt masked.
            const { firstPrompt, firstPromptAt } = shared.header;
            next = { ...current, firstPrompt, firstPromptAt };
          }
        }
      } else if (unchanged) next = value as Session;
      await kv.set(KV.sessions, sid, { ...next, observationCount: count });
      continue;
    }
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
        if (restoring && (value as CompressedObservation).turnText)
          ownerKeys.push({ key: turnVault(sid, row.id), owner: vault(row) });
        const { imageRefsOf, moveImageOwner } = await import("./image-refs.js");
        for (const ref of imageRefsOf(value as CompressedObservation)) {
          const key = imageVault(vault(row), ref);
          await moveImageOwner(kv, ref, sid, row.id, key, restoring, (value as CompressedObservation).timestamp);
          ownerKeys.push(key);
        }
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
  // Audit subscriptions are per store. Pinned graph views change on retry.
  await recordAudit(
    root,
    d.action,
    "mem::archive",
    [d.id],
    { project: d.project, entityType: d.entityType, operationId: op },
    undefined,
    undefined,
    { id: "aud_" + digest(op), timestamp: at },
  );
  const cleanup: CleanupKey[] = rows.filter((row) => !deferred.has(row)).map(vault);
  if (restoring) {
    cleanup.push(...ownerKeys);
    if (access) cleanup.push(access);
    if (shared) {
      const holders = shared.holders.filter(key => key !== id);
      if (holders.length) await kv.set(KV.archiveRows, sharedKey, { ...shared, holders });
      else await kv.delete(KV.archiveRows, sharedKey);
    }
    for (const key of indexes) await kv.delete(KV.lifecycle, key);
    await kv.set(KV.lifecycle, op, { input, fingerprint, cleanup: { id, rows: cleanup } });
    await finishRestore(kv, op, input, fingerprint, id, cleanup);
  } else {
    const { pendingHeader: _pending, ...hidden } = state;
    await kv.set(KV.lifecycle, id, { ...hidden, phase: "hidden" });
    await kv.set(KV.lifecycle, op, { input, fingerprint });
  }
  if (graph) await kv.delete(KV.lifecycle, GRAPH_TRANSITION);
  return { success: true, fingerprint };
}

async function finishRestore(
  kv: StateKV,
  op: string,
  input: string,
  fingerprint: string,
  id: string,
  keys: CleanupKey[],
) {
  const held = await kv.get<ArchiveManifest>(KV.lifecycle, id);
  if (held?.input === input) await kv.delete(KV.lifecycle, id);
  for (const entry of keys) {
    // A later archive can own the same turn after a cleanup interruption.
    if (typeof entry === "string") await kv.delete(KV.archiveRows, entry);
    else if (await kv.get(KV.archiveRows, entry.key) === entry.owner) await kv.delete(KV.archiveRows, entry.key);
  }
  await kv.set(KV.lifecycle, op, { input, fingerprint });
}

export function registerArchive(sdk: IIIClient, state: StateKV) {
  sdk.registerFunction("mem::archive", async (d: Input) => {
    if (
      !d ||
      Object.keys(d).some(
        (k) =>
          !["id", "project", "action", "entityType", "sessionId", "requestId", "fingerprint"].includes(k),
      ) ||
      (d.fingerprint !== undefined && !valid(d.fingerprint)) ||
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
    try {
      return await lifecycle(() =>
        withKeyedLock("lifecycle:project:" + d.project, () =>
          lifecycleLocks(
            sid ? [sid] : [],
            d.entityType === "memory" ? d.id : undefined,
            !sid && d.entityType !== "memory",
            () => transition(state, d, sid),
          ),
        ),
      );
    } catch (err) {
      return { success: false, error: err instanceof Error ? err.message : "archive_failed" };
    }
  });
}
