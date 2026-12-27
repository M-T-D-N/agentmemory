import { KV } from "../state/schema.js";
import type { StateKV } from "../state/kv.js";
import { withKeyedLock } from "../state/keyed-mutex.js";
import { createHash } from "node:crypto";
import type { ArchiveManifest, Memory } from "../types.js";
import { logger } from "../logger.js";
import { matchesPredecessor } from "../state/memory-utils.js";

const RECENT_CAP = 20;

// Access logs are keyed by ID even when their memory is absent. Link a hold
// to the exact manifest so a lost write or delayed cleanup cannot block reuse.
export const accessVault = (id: string) => "access:" + createHash("sha256").update(id).digest("hex");
export async function accessHold(kv: StateKV, id: string) {
  const hold = await kv.get<string>(KV.archiveRows, accessVault(id));
  if (!hold) return null;
  const [parent, fingerprint] = hold.split(":");
  const manifest = fingerprint ? await kv.get<ArchiveManifest>(KV.lifecycle, parent) : null;
  return manifest?.fingerprint === fingerprint ? manifest : null;
}

export function blocksAccess(hold: ArchiveManifest | null, live?: Memory | null) {
  return !!hold && (hold.phase !== "hidden" || !live || (live.project || "global") === hold.project);
}

// A pre-binding "global" tag can refer to a memory that was subsequently
// assigned to a project and archived. Never repair that link onto a new
// unscoped row occupying the same ID.
export async function livePredecessor(kv: StateKV, prior: Memory, next: Memory) {
  return matchesPredecessor(prior, next) &&
    (next.supersededProjects?.[prior.id] !== "global" || !(await accessHold(kv, prior.id)));
}

export async function memoryHeld(kv: StateKV, id: string, memory?: Memory) {
  const hold = await accessHold(kv, id);
  if (!hold) return false;
  // Keep the gap during a move fenced, but don't hide a different project's
  // import that reused the same identifier in the live collection.
  const live = memory ?? await kv.get<Memory>(KV.memories, id);
  return blocksAccess(hold, live);
}

export interface AccessLog {
  memoryId: string;
  count: number;
  lastAt: string;
  recent: number[];
}

export function emptyAccessLog(memoryId: string): AccessLog {
  return { memoryId, count: 0, lastAt: "", recent: [] };
}

export function normalizeAccessLog(raw: unknown): AccessLog {
  const r = (raw ?? {}) as Partial<AccessLog>;
  const rawCount =
    typeof r.count === "number" && Number.isFinite(r.count) ? r.count : 0;
  const count = Math.max(0, Math.floor(rawCount));
  const rawRecent = Array.isArray(r.recent)
    ? r.recent.filter(
        (x): x is number => typeof x === "number" && Number.isFinite(x),
      )
    : [];
  const recent =
    rawRecent.length > RECENT_CAP ? rawRecent.slice(-RECENT_CAP) : rawRecent;
  return {
    memoryId: typeof r.memoryId === "string" ? r.memoryId : "",
    count: Math.max(count, recent.length),
    lastAt: typeof r.lastAt === "string" ? r.lastAt : "",
    recent,
  };
}

export async function getAccessLog(
  kv: StateKV,
  memoryId: string,
): Promise<AccessLog> {
  try {
    const raw = await kv.get<AccessLog>(KV.accessLog, memoryId);
    if (!raw) return emptyAccessLog(memoryId);
    const normalized = normalizeAccessLog(raw);
    if (!normalized.memoryId) normalized.memoryId = memoryId;
    return normalized;
  } catch {
    return emptyAccessLog(memoryId);
  }
}

export async function recordAccess(
  kv: StateKV,
  memoryId: string,
  timestampMs?: number,
): Promise<void> {
  if (!memoryId) return;
  const ts = timestampMs ?? Date.now();
  try {
    await withKeyedLock(`mem:access:${memoryId}`, async () => {
      if (await memoryHeld(kv, memoryId)) return;
      const existing = await getAccessLog(kv, memoryId);
      existing.count += 1;
      existing.lastAt = new Date(ts).toISOString();
      existing.recent.push(ts);
      if (existing.recent.length > RECENT_CAP) {
        existing.recent = existing.recent.slice(-RECENT_CAP);
      }
      await kv.set(KV.accessLog, memoryId, existing);
    });
  } catch (err) {
    try {
      logger.warn("recordAccess failed", {
        memoryId,
        error: err instanceof Error ? err.message : String(err),
      });
    } catch {}
  }
}

export async function recordAccessBatch(
  kv: StateKV,
  memoryIds: string[],
  timestampMs?: number,
): Promise<void> {
  if (!memoryIds || memoryIds.length === 0) return;
  const ts = timestampMs ?? Date.now();
  const unique = Array.from(new Set(memoryIds.filter(Boolean)));
  await Promise.allSettled(unique.map((id) => recordAccess(kv, id, ts)));
}

export async function deleteAccessLog(
  kv: StateKV,
  memoryId: string,
): Promise<void> {
  if (!memoryId) return;
  try {
    await withKeyedLock(`mem:access:${memoryId}`, async () => {
      await kv.delete(KV.accessLog, memoryId);
    });
  } catch {}
}

