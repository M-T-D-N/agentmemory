import type { CompressedObservation, Memory, SearchResult, Session } from "../types.js";
import type { StateKV } from "../state/kv.js";
import { captureKey } from "../capture/event-id.js";
import { KV } from "../state/schema.js";
import { randomUUID } from "node:crypto";
import { address, blocked, digest, lifecycle } from "./lifecycle.js";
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

// Commit HTTP delivery only after the hook confirms it wrote the context.
// Pending receipts contain no text or raw record identifiers.
type Reuse = { turns: Set<string>; versions: Map<string, { version: string; sequence: number }>; sequence: number };
type Delivery = { cache: Reuse; sequence: number; turn: string; versions: Map<string,string>; expires: number };
type Pending = Delivery & { ready: Promise<void>; release: () => void };
const caches = new WeakMap<StateKV, Map<string, Reuse>>();
const receipts = new WeakMap<StateKV, Map<string, Pending>>();

function commitDelivery({cache, sequence, turn, versions}: Delivery) {
  if (cache.turns.has(turn)) return false;
  for (const [key, version] of versions) {
    if ((cache.versions.get(key)?.sequence ?? 0) > sequence) continue;
    cache.versions.delete(key);
    cache.versions.set(key, { version, sequence });
    if (cache.versions.size > 1024) cache.versions.delete(cache.versions.keys().next().value!);
  }
  cache.turns.add(turn);
  if (cache.turns.size > 1024) cache.turns.delete(cache.turns.values().next().value!);
  return true;
}

export function acknowledgePrompt(kv: StateKV, token: string) {
  const pending = receipts.get(kv);
  const entry = pending?.get(token);
  if (!entry) return false;
  pending!.delete(token);
  entry.release();
  return entry.expires > Date.now() && commitDelivery(entry);
}

export async function promptContext(
  kv: StateKV,
  hits: SearchResult[],
  project: string,
  identity: PromptIdentity,
  agentId?: string,
  requireFull = false,
  deferDelivery = false,
) {
  if (!validPromptIdentity(identity)) throw Error("Invalid prompt identity");
  const key = digest([project, identity.sessionId, agentId]);
  const turn = digest(identity.turnId);
  let store = caches.get(kv);
  if (!store) caches.set(kv, (store = new Map()));
  const cache: Reuse = store.get(key) ?? { turns: new Set(), versions: new Map(), sequence: 0 };
  store.set(key, cache);
  if (store.size > 256) store.delete(store.keys().next().value!);
  const empty = { results: [], context: "" };
  if (cache.turns.has(turn)) return empty;

  async function eligible({observation:{id},sessionId:sid,layer}: SearchResult) {
    if (layer === "memory") {
      const row = await kv.get<Memory>(KV.memories, id);
      if (!row || row.id !== id || row.project !== project || row.isLatest === false ||
          (agentId && row.agentId !== agentId) || await kv.get(KV.lifecycle, address(project, "memory", id))) return;
      return { version: digest(row), content: () => row.content };
    }
    if (layer !== "observation") return;
    const owner = await kv.get<Session>(KV.sessions, sid);
    if (owner?.id !== sid || owner.project !== project) return;
    const row = await kv.get<CompressedObservation>(KV.observations(sid), id);
    if (!row || row.id !== id || row.sessionId !== sid || (agentId && row.agentId !== agentId) ||
        (sid === identity.sessionId && (row.codexTurn?.turnId === identity.turnId ||
          ("eventId" in row && (row.eventId === identity.turnId || (identity.eventId && row.eventId === identity.eventId))) ||
          row.captureKey === captureKey(project, sid, identity.eventId ?? identity.turnId))) ||
        await blocked(kv, project, sid, id, row)) return;
    return {
      version: digest([owner.firstStartedAt ?? owner.startedAt, row]),
      content: () => row.turnText ? readTurnText(kv, row)
        : row.source?.userPrompt || row.source?.assistantResponse || row.narrative || row.title,
    };
  }

  const seen = new Set<string>();
  const selected: Array<{hit:SearchResult; ref:string; version:string; text:string}> = [];
  for (const hit of hits) {
    if (selected.length === 5) break;
    const ref = digest([hit.layer, hit.sessionId, hit.observation.id]);
    if (seen.has(ref)) continue;
    seen.add(ref);
    const current = await eligible(hit);
    if (!current || cache.versions.get(ref)?.version === current.version) continue;
    const text = stripPrivateData(await current.content()).trim().slice(0, 1200);
    if (text) selected.push({hit, ref, version:current.version, text});
  }
  if (requireFull && selected.length < 5) return null;
  // The potentially slow page reads run outside the lifecycle lock. Recheck
  // up to five owners, versions and exclusion decisions just before handoff.
  const handoff = (allowWait: boolean) => lifecycle(async () => {
    if (allowWait) {
      for (const prior of receipts.get(kv)?.values() ?? []) {
        if (prior.cache === cache && (prior.turn === turn ||
          selected.some(item => prior.versions.get(item.ref) === item.version))) {
          return { wait: prior.ready };
        }
      }
    }
    const live = [];
    for (const item of selected) {
      if ((await eligible(item.hit))?.version === item.version) live.push(item);
    }
    if (cache.turns.has(turn)) return empty;
    const fresh = live.filter(item => cache.versions.get(item.ref)?.version !== item.version);
    if (requireFull && fresh.length < 5) return null;
    if (!fresh.length) return empty;
    const entry: Delivery = {cache, sequence:++cache.sequence, turn,
      versions:new Map(fresh.map(item => [item.ref,item.version])), expires:Date.now()+5000};
    const result = { results: [], context: fresh.map(item => item.text).join("\n\n") };
    if (!deferDelivery) {
      commitDelivery(entry);
      return result;
    }
    let pending = receipts.get(kv);
    if (!pending) receipts.set(kv, pending = new Map());
    const deliveryId = randomUUID();
    // Wait briefly outside the lifecycle lock for overlapping HTTP requests.
    // A lost acknowledgement must never consume the next turn's context.
    let release!: () => void;
    const ready = new Promise<void>(resolve => { release = resolve; });
    setTimeout(release, 150).unref();
    pending.set(deliveryId, { ...entry, ready, release });
    if (pending.size > 256) pending.delete(pending.keys().next().value!);
    return { ...result, deliveryId };
  });
  const first = await handoff(true);
  if (!first || !("wait" in first)) return first;
  await first.wait;
  const retry = await handoff(false);
  return retry && "wait" in retry ? empty : retry;
}
