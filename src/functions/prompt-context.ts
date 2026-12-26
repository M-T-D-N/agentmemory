import type { CompressedObservation, Memory, SearchResult, Session } from "../types.js";
import type { StateKV } from "../state/kv.js";
import { captureKey } from "../capture/event-id.js";
import { KV } from "../state/schema.js";
import { address, blocked, digest } from "./lifecycle.js";
import { readTurnText } from "./observation-source.js";
import { stripPrivateData } from "./privacy.js";

export interface PromptIdentity {
  sessionId: string;
  turnId: string;
  eventId?: string;
}
export function validPromptIdentity(raw: unknown): raw is PromptIdentity {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return false;
  const x = raw as PromptIdentity;
  return (
    Object.keys(raw).every(k => ["sessionId", "turnId", "eventId"].includes(k)) &&
    (x.eventId === undefined || (typeof x.eventId === "string" && x.eventId.length > 0 && x.eventId.length <= 128)) &&
    [x.sessionId, x.turnId].every((s) => typeof s === "string" && s.trim().length > 0 && s.length <= 512) &&
    x.sessionId !== "unknown"
  );
}

// Scope reuse to one worker and store. Retain digests only, never deleted text.
type Reuse = { turns: Set<string>; versions: Map<string, string> };
const caches = new WeakMap<StateKV, Map<string, Reuse>>();
export async function promptContext(
  kv: StateKV,
  hits: SearchResult[],
  project: string,
  identity: PromptIdentity,
  agentId?: string,
  requireFull = false,
) {
  if (!validPromptIdentity(identity)) throw Error("Invalid prompt identity");
  const key = digest([project, identity.sessionId, agentId]);
  let store = caches.get(kv);
  if (!store) caches.set(kv, (store = new Map()));
  let cache = store.get(key);
  if (!cache) {
    cache = { turns: new Set(), versions: new Map() };
    store.set(key, cache);
    if (store.size > 256) store.delete(store.keys().next().value!);
  }
  const empty = { results: [], context: "" };
  if (cache.turns.has(identity.turnId)) return empty;
  const lines: string[] = [];
  const updates = new Map<string, string | null>();
  for (const {
    observation: { id },
    sessionId: sid,
    layer,
  } of hits) {
    if (lines.length === 5) break;
    let content: string, version: string;
    const ref = digest([layer, sid, id]);
    if (updates.has(ref)) continue;
    updates.set(ref, null);
    if (layer === "memory") {
      const row = await kv.get<Memory>(KV.memories, id);
      if (
        !row ||
        row.id !== id ||
        row.project !== project ||
        row.isLatest === false ||
        (agentId && row.agentId !== agentId) ||
        (await kv.get(KV.lifecycle, address(project, "memory", id)))
      )
        continue;
      version = digest(row);
      content = row.content;
    } else if (layer === "observation") {
      const owner = await kv.get<Session>(KV.sessions, sid);
      if (owner?.id !== sid || owner.project !== project) continue;
      const row = await kv.get<CompressedObservation>(KV.observations(sid), id);
      if (
        !row ||
        row.id !== id ||
        row.sessionId !== sid ||
        (agentId && row.agentId !== agentId) ||
        (sid === identity.sessionId && (row.codexTurn?.turnId === identity.turnId ||
          ("eventId" in row && (row.eventId === identity.turnId || (identity.eventId && row.eventId === identity.eventId))) ||
          row.captureKey === captureKey(project, sid, identity.eventId ?? identity.turnId))) ||
        (await blocked(kv, project, sid, id, row))
      )
        continue;
      version = digest([owner.firstStartedAt ?? owner.startedAt, row]);
      content = row.turnText
        ? await readTurnText(kv, row)
        : row.source?.userPrompt || row.source?.assistantResponse || row.narrative || row.title;
    } else continue;
    updates.set(ref, version);
    if (cache.versions.get(ref) === version) continue;
    const text = stripPrivateData(content).trim().slice(0, 1200);
    if (text) lines.push(text);
  }
  if (cache.turns.has(identity.turnId)) return empty;
  if (requireFull && lines.length < 5) return null;
  for (const [ref, version] of updates) {
    cache.versions.delete(ref);
    if (version !== null) cache.versions.set(ref, version);
    if (cache.versions.size > 1024) cache.versions.delete(cache.versions.keys().next().value!);
  }
  if (!lines.length) return empty;
  cache.turns.add(identity.turnId);
  if (cache.turns.size > 1024) cache.turns.delete(cache.turns.values().next().value!);
  return { results: [], context: lines.join("\n\n") };
}
