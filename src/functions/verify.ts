import { captureEventScope, isCaptureKey, type CompletedEvent } from "../capture/event-record.js";
import { lookupObservationSession } from "../state/obs-index.js";
import { deletionActive } from "../state/graph-edit-barrier.js";
import { withKeyedLock, withKeyedLocks } from "../state/keyed-mutex.js";
import type { ObservationRef } from "../types.js";
import type { IIIClient } from "iii-sdk";
import type { StateKV } from "../state/kv.js";
import { KV } from "../state/schema.js";
import type {
  Memory,
  CompressedObservation,
  Session,
} from "../types.js";

export function registerVerifyFunction(sdk: IIIClient, kv: StateKV): void {
  sdk.registerFunction("mem::verify", 
    async (data: { id: string }) => {
      if (!data.id || typeof data.id !== "string") {
        return { success: false, error: "id is required" };
      }

      const memory = await kv.get<Memory>(KV.memories, data.id);
      if (memory) {
        const observationIds = memory.sourceObservationIds || [];
        const observations: Array<{
          observation: CompressedObservation;
          session?: Session;
        }> = [];

        for (const obsId of observationIds) {
          const ref = memory.observationRefs?.find(item => item.observationId === obsId);
          const obs = memory.observationRefs
            ? ref && await verifiedObservation(kv, memory.project, ref)
            : await findObservation(kv, obsId, memory.sessionIds);
          if (obs) {
            const session = await kv.get<Session>(KV.sessions, obs.sessionId);
            observations.push({ observation: obs, session: session || undefined });
          }
        }

        return {
          success: true,
          type: "memory",
          memory: {
            id: memory.id,
            title: memory.title,
            type: memory.type,
            version: memory.version,
            strength: memory.strength,
            isLatest: memory.isLatest,
            createdAt: memory.createdAt,
            updatedAt: memory.updatedAt,
            supersedes: memory.supersedes,
            parentId: memory.parentId,
          },
          citations: observations.map((o) => ({
            observationId: o.observation.id,
            title: o.observation.title,
            type: o.observation.type,
            confidence: o.observation.confidence,
            timestamp: o.observation.timestamp,
            sessionId: o.observation.sessionId,
            sessionProject: o.session?.project,
            sessionStatus: o.session?.status,
          })),
          citationCount: observations.length,
        };
      }

      const obs = await findObservation(kv, data.id);
      if (obs) {
        const session = await kv.get<Session>(KV.sessions, obs.sessionId);
        return {
          success: true,
          type: "observation",
          observation: {
            id: obs.id,
            title: obs.title,
            type: obs.type,
            confidence: obs.confidence,
            importance: obs.importance,
            timestamp: obs.timestamp,
            sessionId: obs.sessionId,
          },
          session: session
            ? {
                id: session.id,
                project: session.project,
                status: session.status,
                startedAt: session.startedAt,
              }
            : null,
          citationCount: 0,
          citations: [],
        };
      }

      return { success: false, error: "not found" };
    },
  );
}

export interface SourceOptions {
  project?: string;
  verifySources?: boolean;
  observationRefs?: ObservationRef[];
  sourceObservationIds?: string[];
}

function clean(value: unknown): value is string {
  return typeof value === "string" && value.length > 0 && value.trim() === value;
}

export function validAddress(value: unknown): value is ObservationRef {
  if (!value || typeof value !== "object") return false;
  const ref = value as ObservationRef;
  return clean(ref.sessionId) && clean(ref.observationId) &&
    Object.keys(value).every(key => key === "sessionId" || key === "observationId");
}

// A capture tombstone can be durable even when removal of its row failed.
export async function verifiedObservation(kv: StateKV, project: string | undefined, ref: ObservationRef) {
  if (!clean(project) || !validAddress(ref)) return null;
  const session = await kv.get<Session>(KV.sessions, ref.sessionId);
  if (!session || session.id !== ref.sessionId || session.project !== project) return null;
  const obs = await findObservation(kv, ref.observationId, [ref.sessionId], true);
  if (!obs || obs.id !== ref.observationId || obs.sessionId !== ref.sessionId) return null;
  if (isCaptureKey(obs.captureKey)) {
    const receipt = await kv.get<CompletedEvent>(captureEventScope(obs.captureKey), obs.captureKey);
    if (receipt?.state === "deleted" || (receipt && (receipt.observationId !== obs.id ||
        receipt.sessionId !== session.id || receipt.project !== project))) return null;
  }
  return obs;
}

export function verifiedWrite<T extends SourceOptions, R>(
  kv: StateKV, write: (data: T) => Promise<R>, publicationLock?: "mem:remember",
) {
  return async (data: T) => {
    const error = { success: false, error: "Invalid or unavailable observation sources" };
    if (data.verifySources !== undefined && typeof data.verifySources !== "boolean") return error;
    if (!data.verifySources && data.observationRefs === undefined) return write(data);
    if (!clean(data.project) || deletionActive(kv)) return error;
    const ids = data.sourceObservationIds;
    if (ids !== undefined && (!Array.isArray(ids) || !ids.length || ids.length > 50 || !ids.every(clean))) return error;
    let refs = data.observationRefs;
    if (refs === undefined && ids) {
      refs = [];
      for (const observationId of ids) {
        const sessionId = await lookupObservationSession(kv, observationId);
        if (!sessionId) return error;
        refs.push({sessionId, observationId});
      }
    }
    if (!Array.isArray(refs) || !refs.length || refs.length > 50 || !refs.every(validAddress)) return error;
    const checked = refs;
    const sourceObservationIds = checked.map(ref => ref.observationId);
    if (new Set(sourceObservationIds).size !== checked.length ||
        (ids && (ids.length !== checked.length || !ids.every((id, i) => id === sourceObservationIds[i])))) return error;
    // Match consolidation's order. Never wait for the memory writer while holding a session.
    const keys = checked.map(ref => "obs:" + ref.sessionId);
    if (publicationLock) keys.push(publicationLock);
    return withKeyedLock("graph:manual", () => withKeyedLocks(keys, async () => {
      for (const ref of checked) {
        if (!await verifiedObservation(kv, data.project, ref)) return error;
      }
      if (deletionActive(kv)) return error;
      return write({ ...data, observationRefs: checked, sourceObservationIds });
    }));
  };
}

async function findObservation(
  kv: StateKV,
  obsId: string,
  hintSessionIds?: string[],
  exact = false,
): Promise<CompressedObservation | null> {
  if (hintSessionIds) {
    for (const sid of hintSessionIds) {
      const obs = await kv.get<CompressedObservation>(KV.observations(sid), obsId);
      if (obs) return obs;
    }
  }
  if (exact) return null;
  const sessions = await kv.list<Session>(KV.sessions);
  for (const session of sessions) {
    if (hintSessionIds?.includes(session.id)) continue;
    const obs = await kv.get<CompressedObservation>(
      KV.observations(session.id),
      obsId,
    );
    if (obs) return obs;
  }
  return null;
}
