import { AsyncLocalStorage } from "node:async_hooks";
import { logger } from "../logger.js";
import { KV } from "../state/schema.js";
import type { StateKV } from "../state/kv.js";
import type { CompressedObservation } from "../types.js";
import { afterKeyedLock, withKeyedLock, withReentrantKeyedLock } from "../state/keyed-mutex.js";

// Scope a historical write to its event inside the in-process exclusion guard.
// No serialized API flag can recreate the authorization after an interruption.
type CheckPreview = (preview: string) => boolean;
type MaskPositions = () => string | undefined;
type RecoveryScope = { key?: string; check?: CheckPreview; positions?: MaskPositions };
const recovery = new AsyncLocalStorage<RecoveryScope>();
export const guardedRecovery = {
  getStore: () => recovery.getStore()?.key,
  matchesPreview(key: string, preview: string) {
    const active = recovery.getStore();
    return active?.key === key && active.check?.(preview) === true;
  },
  maskPositions(key: string) {
    const active = recovery.getStore();
    return active?.key === key ? active.positions?.() : undefined;
  },
  async run<T>(key: string, work: () => Promise<T>, check?: CheckPreview, positions?: MaskPositions) {
    const scope: RecoveryScope = { key, check, positions };
    try { return await recovery.run(scope, work); }
    finally {
      // Detached work must not retain the import or its authorization.
      scope.key = scope.check = scope.positions = undefined;
    }
  },
};

export const EVENT_SHARD_CHARS = 2;
export const EVENT_SHARDS = 16 ** EVENT_SHARD_CHARS;

export interface CompletedEvent {
  key: string;
  eventId: string;
  sessionId: string;
  project: string;
  observationId: string;
  acceptedAt: string;
  completedAt: string;
  attempts: number;
  state?: "deleted";
  deletedAt?: string;
}

export function captureEventShard(key: string): string {
  return key.slice(4, 4 + EVENT_SHARD_CHARS);
}

export function captureEventScope(key: string): string {
  return KV.captureEvents(captureEventShard(key));
}

export function isCaptureKey(value: unknown): value is string {
  return typeof value === "string" && /^cap_[0-9a-f]{40}$/.test(value);
}

export async function clearTurnPages(
  kv: StateKV, sessionId: string, id: string, remove: (key: string) => boolean = () => true,
) {
  const scope = KV.turnText(sessionId, id);
  for (const page of await kv.listKeys(scope)) {
    if (remove(page)) await kv.delete(scope, page);
  }
}

export async function deferTurnPageCleanup(
  kv: StateKV, sessionId: string, obsId: string, publication?: { staged: string; previous?: string }, required = false,
) {
  const key = KV.turnText(sessionId, obsId);
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const pending = await kv.get<CleanupEntry>(KV.turnPageCleanup, key);
      if (pending && !publication) return;
      // Either the new generation or a previous uncertain write can still be live.
      const reindex = publication ? [publication.staged] : [];
      const previous = publication?.previous;
      if (previous && pending?.reindex?.includes(previous)) reindex.push(previous);
      await kv.set(KV.turnPageCleanup, key, {
        sessionId, obsId, failedAt: new Date().toISOString(), ...(reindex.length ? { reindex } : {}),
      });
      return;
    } catch (error) {
      if (attempt && required) throw error;
      if (attempt) logger.warn("Could not record deferred turn page cleanup", { sessionId, obsId });
    }
  }
}

export async function markCaptureEventDeleted(
  kv: StateKV,
  observation: { id: string; sessionId?: string; captureKey?: unknown; turnText?: unknown } | null | undefined,
): Promise<void> {
  const key = observation?.captureKey;
  if (!observation) return;
  // Deletion can commit without a reply. Register the cleanup before either
  // tombstone or owner deletion. A failed delete keeps its live pages on replay.
  if (observation.turnText) {
    if (!observation.sessionId) throw Error("Missing retained observation session");
    await deferTurnPageCleanup(kv, observation.sessionId, observation.id, undefined, true);
  }
  if (!isCaptureKey(key)) return;
  const scope = captureEventScope(key);
  const existing = await kv.get<CompletedEvent>(scope, key);
  if (existing?.state === "deleted") return;
  const now = new Date().toISOString();
  const marker: CompletedEvent = {
    key,
    eventId: existing?.eventId ?? "",
    sessionId: existing?.sessionId ?? observation.sessionId ?? "",
    project: existing?.project ?? "",
    observationId: existing?.observationId || observation.id,
    acceptedAt: existing?.acceptedAt ?? now,
    completedAt: existing?.completedAt ?? now,
    attempts: existing?.attempts ?? 0,
    state: "deleted",
    deletedAt: now,
  };
  await kv.set(scope, key, marker);
}

type CleanupEntry = { sessionId: string; obsId: string; failedAt: string; reindex?: string[] };
type RepairIndex = (kv: StateKV, row: CompressedObservation) => Promise<(() => Promise<boolean>) | undefined>;

// Before scoped keys, a colon in either field could alias another marker.
async function legacyMarker(kv: StateKV, sessionId: string, obsId: string) {
  const key = sessionId + ":" + obsId;
  const entry = await kv.get<CleanupEntry>(KV.turnPageCleanup, key);
  return entry?.sessionId === sessionId && entry.obsId === obsId ? key : undefined;
}

export async function clearDeletedTurnPages(
  kv: StateKV, sessionId: string, id: string, manifest?: unknown, options?: { rethrow?: boolean; missingOwner?: boolean },
) {
  let key = KV.turnText(sessionId, id);
  try {
    if (!manifest && !id.startsWith("obs_turn_")) {
      if (!options?.missingOwner) return;
      const pending = await kv.get<CleanupEntry>(KV.turnPageCleanup, key);
      if (!pending) {
        const legacy = await legacyMarker(kv, sessionId, id);
        if (!legacy) return;
        key = legacy;
      } else if (pending.sessionId !== sessionId || pending.obsId !== id) return;
    }
    await clearTurnPages(kv, sessionId, id);
    await kv.delete(KV.turnPageCleanup, key).catch(() => {});
  } catch (error) {
    await deferTurnPageCleanup(kv, sessionId, id);
    if (options?.rethrow) throw error;
    logger.warn("Could not clear retained pages after deletion", { sessionId, id });
  }
}

// The caller holds the observation lock. Re-read the marker after taking
// it so an old cleanup pass cannot clear a newer generation's recovery work.
export async function reconcileTurnPages(kv: StateKV, session: string, obsId: string, repair?: RepairIndex, outer = `obs:${session}`) {
  let key = KV.turnText(session, obsId);
  const pending = await kv.get<CleanupEntry>(KV.turnPageCleanup, key);
  if (!pending) {
    const legacy = await legacyMarker(kv, session, obsId);
    if (!legacy) return;
    key = legacy;
  } else if (pending.sessionId !== session || pending.obsId !== obsId) return;
  const live = await kv.get<CompressedObservation>(KV.observations(session), obsId);
  if (live === null || (live && live.turnText === undefined)) {
    await clearTurnPages(kv, session, obsId);
  } else if (!live?.turnText || typeof live.turnText !== "object") {
    throw new Error("Cannot determine retained page ownership");
  } else if (live.turnText.gen !== undefined) {
    const gen = live.turnText.gen;
    if (typeof gen !== "string" || !/^[0-9a-f]{1,32}$/i.test(gen)) throw new Error("Invalid turn text generation");
    if (pending?.reindex?.includes(gen)) {
      if (live.id !== obsId || live.sessionId !== session) throw new Error("Mismatched retained turn identity");
      if (!repair) return;
      const embed = await repair(kv, live);
      if (embed) {
        // Keep the durable marker until the replacement is published. The
        // session may have been restored or forgotten while embedding.
        const publish = async () => {
          if (!await embed()) return;
          await withReentrantKeyedLock(`obs:${session}`, async () => {
            const marker = await kv.get<CleanupEntry>(KV.turnPageCleanup, key);
            if (marker?.sessionId !== session || marker.obsId !== obsId || marker.failedAt !== pending.failedAt || !marker.reindex?.includes(gen)) return;
            const owner = await kv.get<CompressedObservation>(KV.observations(session), obsId);
            if (owner?.turnText?.gen !== gen || owner.id !== obsId || owner.sessionId !== session) return;
            await clearTurnPages(kv, session, obsId, page => !page.startsWith(gen + ":"));
            await kv.delete(KV.turnPageCleanup, key);
          });
        };
        const retryable = () => publish().catch(() => {
          logger.warn("Deferred retained vector cleanup", { session, obsId });
        });
        if (!afterKeyedLock(outer, retryable)) await retryable();
        return;
      }
    }
    await clearTurnPages(kv, session, obsId, page => !page.startsWith(gen + ":"));
  } else {
    // Legacy live rows still own their unprefixed numeric pages.
    await clearTurnPages(kv, session, obsId, page => /^[0-9a-f]{1,32}:\d+$/i.test(page));
  }
  await kv.delete(KV.turnPageCleanup, key);
}

// A caller filtering by session already holds its observation lock.
export async function drainDeletedTurnPages(kv: StateKV, sessionId?: string, repair?: RepairIndex) {
  const failures: Array<{ sessionId: string; obsId: string; error: unknown }> = [];
  for (const entry of await kv.list<CleanupEntry>(KV.turnPageCleanup)) {
    if (sessionId !== undefined && entry.sessionId !== sessionId) continue;
    const { sessionId: session, obsId } = entry;
    const drain = () => reconcileTurnPages(kv, session, obsId, repair);
    try {
      if (sessionId !== undefined) await drain();
      else await withKeyedLock(`obs:${session}`, drain);
    } catch (error) {
      failures.push({ sessionId: session, obsId, error });
    }
  }
  return failures;
}

export const inboxScopes = [KV.captureInbox, KV.captureCodexInbox, KV.captureRecoveryInbox] as const;
type QueuedCapture = {
  key: string; sessionId: string; observationId: string; acceptedAt: string; eventSource: "client" | "server";
};
export type ForgetFence = { sessionId: string; forgottenAtMs: number; forgottenAt: string };

export async function wasForgotten(kv: StateKV, sessionId: string, acceptedAt: string) {
  const fence = await kv.get<ForgetFence>(KV.captureSessionForgotten, sessionId);
  return !!fence && Date.parse(acceptedAt) <= fence.forgottenAtMs;
}

// The capture lock must be taken first. Never enter this path under an observation lock.
export async function cancelCapture(kv: StateKV, rec: QueuedCapture, remove: () => Promise<void>) {
  await withKeyedLock(`obs:${rec.sessionId}`, async () => {
    if (rec.eventSource === "client") {
      await markCaptureEventDeleted(kv, { id: rec.observationId, sessionId: rec.sessionId, captureKey: rec.key });
    }
    await remove();
    if (!await kv.get(KV.observations(rec.sessionId), rec.observationId)) {
      await clearDeletedTurnPages(kv, rec.sessionId, rec.observationId);
    }
  });
}

export async function cancelForgottenCaptures(kv: StateKV, sessionId: string, through: number) {
  const matches = (row: QueuedCapture | null) => row?.sessionId === sessionId && Date.parse(row.acceptedAt) <= through;
  for (const scope of inboxScopes) {
    for (const key of await kv.listKeys(scope)) {
      if (!matches(await kv.get<QueuedCapture>(scope, key))) continue;
      await withKeyedLock(`capture:${key}`, async () => {
        const rec = await kv.get<QueuedCapture>(scope, key);
        if (rec && matches(rec)) await cancelCapture(kv, rec, async () => { await kv.delete(scope, key); });
      });
    }
  }
}
