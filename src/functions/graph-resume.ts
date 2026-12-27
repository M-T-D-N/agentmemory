import { createHash } from "node:crypto";
import { generateId, KV } from "../state/schema.js";
import type { Session } from "../types.js";
import type { StateKV } from "../state/kv.js";
import { getGraphGeneration, pinGraphState } from "../state/graph-generation.js";
import { withKeyedLock } from "../state/keyed-mutex.js";
import { logger } from "../logger.js";
import { isGraphExtractionEnabled, isGraphYieldEnabled } from "../config.js";
import type { GraphExtractResult } from "./graph.js";

type Entry = {
  sessionId: string;
  batchSize: number;
  owner?: string;
  // A recovered intent cannot run until its separate durable copy is gone.
  recovering?: true;
  notBefore?: number;
  cooling?: true;
  // A new stop or explicit resume can wake a deferred provider early.
  autoRetryAt?: number;
};
type Slice = (kv: StateKV, entry: Entry, single: boolean, deadline?: number) => Promise<GraphExtractResult>;
type Flight = {
  key: string;
  id?: string;
  deadline?: number;
  promise: Promise<GraphExtractResult>;
  granted?: string;
  owner?: string;
  recheck?: boolean;
};
const RETRY_MS = 5000;
export const GRAPH_BATCH_GRACE_MS = 60_000;
const recoveryKey = (key: string) => "admissions:" + key;
const queueKey = async (kv: StateKV) => "yield:" + ((await getGraphGeneration(kv)) ?? "legacy");

// Both operations run under obs:<session>. Do not take graph:yield here:
// an active grant can itself be waiting on the observation lock.
export async function ensureGraphOwner(kv: StateKV, session: Session) {
  if (session.graphInstanceId) return session.graphInstanceId;
  const value = generateId("grant");
  await kv.update(KV.sessions, session.id, [{ type: "set", path: "graphInstanceId", value }]);
  return value;
}

// Capture the instance under the initiator's observation lock, before the
// detached stop can race a forget followed by reuse of the same session ID.
export function graphStopIdentity(session: Session, hasWork = true) {
  // Publish the owner together with the terminal status. A separate identity
  // write must never become a prerequisite for finalization or summarization.
  // Turning off yield stops allocation, not ownership of existing work.
  const graphInstanceId = session.graphInstanceId ||
    (hasWork && isGraphExtractionEnabled() && isGraphYieldEnabled() ? generateId("grant") : undefined);
  return {
    identity: graphInstanceId ? { graphInstanceId } : {},
    updates: graphInstanceId && !session.graphInstanceId
      ? [{ type: "set" as const, path: "graphInstanceId", value: graphInstanceId }] : [],
  };
}

export async function graphGrantPending(kv: StateKV, session: Session) {
  if (!session.graphInstanceId) return false;
  const key = await queueKey(kv);
  const matches = (entry: Entry) => entry.sessionId === session.id && entry.owner === session.graphInstanceId;
  return !!((await kv.get<Entry[]>(KV.graphControl, key))?.some(matches) ||
    (await kv.get<Entry[]>(KV.graphControl, recoveryKey(key)))?.some(matches));
}
export const recoveryReceiptKey = (id: string) => "evict:" + createHash("sha256").update(id).digest("hex");

// A recovery can publish a summary and then fail before its durable grant.
// Protect those inputs too, without treating preparation as queue admission.
export async function graphInputsHeld(kv: StateKV, session: Session) {
  if (!session.graphInstanceId) return false;
  if (await graphGrantPending(kv, session)) return true;
  const receipt = await kv.get<{owner?: string; admitted: boolean}>(KV.graphControl, recoveryReceiptKey(session.id));
  return receipt?.admitted === false && receipt.owner === session.graphInstanceId;
}
const empty = (): GraphExtractResult => ({
  success: true,
  nodesAdded: 0,
  edgesAdded: 0,
  batches: 0,
  failedBatches: 0,
  remaining: 0,
  llm: false,
});

// The durable grant records intent before any provider call. Coverage records completed batches.
export function graphResumeQueue(state: StateKV, enabled: boolean, run: Slice,
  identify?: (sessionId: string, expected?: string) => Promise<string | null>) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  let wakeAt = 0;
  let stopped = false;
  const flights = new Set<Flight>();

  let stopRequested = false;
  let wakeRecovery = true; // The startup wake must also check persisted stop intent.
  function schedule(ms: number, fromStop = false) {
    if (!enabled || stopped) return;
    stopRequested ||= fromStop;
    if (timer && wakeAt <= Date.now() + ms) return;
    clearTimeout(timer);
    wakeAt = Date.now() + ms;
    timer = setTimeout(() => {
      timer = undefined;
      const automatic = !stopRequested;
      stopRequested = false;
      void dispatch(undefined, undefined, { automatic }).catch(() => {
        logger.warn("Graph resume unavailable. Retrying the stored queue.");
        schedule(RETRY_MS);
      }).finally(() => {
        // A wake that joined a long-running grant never read the side queue.
        if (wakeRecovery) schedule(RETRY_MS, true);
      });
    }, ms);
    timer.unref();
  }

  // A failed write leaves the durable head eligible. Keep the full rotation
  // until it can be saved, and fence failed grants even after their time elapses.
  const pending = new Map<string, { queue: Entry[]; blocked: Set<string> }>();
  // A failed completion read cannot safely overwrite concurrent admissions.
  // Apply its cooldown to the next successful read under the admission lock.
  const unread = new Map<string, Entry>();
  const interrupted = new Map<string, Map<string, Entry>>();

  // Called under graph:admission. Ownership is verified on recovery, before
  // promoting the intent to a grant. A delayed stop must never overwrite an
  // intent belonging to a different instance of the same session.
  async function retainStop(kv: StateKV, key: string, entry: Entry) {
    const identity = (e: Entry) => JSON.stringify([e.sessionId, e.owner]);
    const retry = interrupted.get(key) ?? new Map<string, Entry>();
    retry.set(identity(entry), entry);
    interrupted.set(key, retry);
    wakeRecovery = true;
    schedule(RETRY_MS, true);
    const saved = await kv.get<Entry[]>(KV.graphControl, recoveryKey(key)) ?? [];
    await kv.set(KV.graphControl, recoveryKey(key), [
      ...saved.filter(e => !retry.has(identity(e))), ...retry.values(),
    ]);
    interrupted.delete(key);
    return { ...empty(), queued: true };
  }

  async function checkpoint(kv: StateKV, key: string, queue: Entry[], failed?: string) {
    try {
      if (queue.length) await kv.set(KV.graphControl, key, queue);
      else await kv.delete(KV.graphControl, key);
      pending.delete(key);
    } catch (error) {
      const blocked = pending.get(key)?.blocked ?? new Set<string>();
      if (failed) blocked.add(failed);
      pending.set(key, { queue: queue.slice(), blocked });
      schedule(nextDelay(queue, blocked));
      throw error;
    }
  }

  async function pinQueue() {
    const kv = await pinGraphState(state);
    const key = await queueKey(kv);
    return { kv, key };
  }

  async function raceDeadline<T>(work: Promise<T>, deadline?: number): Promise<T | undefined> {
    if (deadline === undefined) return work;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const limit = new Promise<undefined>(resolve => {
      timer = setTimeout(() => resolve(undefined), Math.max(0, deadline - Date.now()));
    });
    try {
      // The race keeps a rejection handler on the read even after expiry.
      return await Promise.race([work, limit]);
    } finally {
      clearTimeout(timer);
    }
  }

  async function dispatch(
    request?: Entry, initial?: (kv: StateKV, entry: Entry) => Promise<GraphExtractResult>,
    { deadline, enqueue, automatic }: { deadline?: number; enqueue?: boolean; automatic?: boolean } = {},
  ): Promise<GraphExtractResult> {
    const expired = () => deadline !== undefined && Date.now() >= deadline;
    const timedOut = () => ({ ...empty(), queued: true });
    if (expired()) return timedOut();
    const lookupOwner = (entry: Entry) => {
      const read = () => identify!(entry.sessionId, entry.owner);
      return raceDeadline(enqueue ? read().catch(read) : read(), deadline);
    };
    if (request && identify) {
      let owner;
      try { owner = await lookupOwner(request); }
      catch (error) {
        if (!enqueue || !request.owner) throw error;
        const stop = request;
        return withKeyedLock("graph:admission", async () => {
          const {kv, key} = await pinQueue();
          return retainStop(kv, key, stop);
        });
      }
      if (owner === undefined || expired()) return timedOut();
      if (owner === null || (request.owner && request.owner !== owner)) return empty();
      request = { ...request, owner };
    }
    const pinned = await raceDeadline(pinQueue(), deadline);
    if (!pinned || expired()) return timedOut();
    const id = request?.sessionId;
    const concurrent = [...flights].filter(f => f.key === pinned.key);
    const sameOwner = (f: Flight) => !id || f.owner === request?.owner;
    const running = concurrent.find(f => f.granted && (!id || f.granted === id) && sameOwner(f));
    if (running && request) running.recheck = true;
    if (running && enqueue) return { ...empty(), queued: true };
    // A pending build can time out without acquiring the lock. A session
    // stop must not inherit that timeout and silently lose its request.
    const active = running ?? concurrent.find(f => f.id === id && sameOwner(f) && f.deadline === undefined);

    let cancelled = false;
    let timeout: ReturnType<typeof setTimeout> | undefined;
    const wait = (promise: Promise<GraphExtractResult>) => {
      if (deadline === undefined) return promise;
      const limit = new Promise<GraphExtractResult>(resolve => {
        timeout = setTimeout(() => {
          cancelled = true;
          resolve(timedOut());
        }, Math.max(0, deadline - Date.now()));
      });
      return Promise.race([promise, limit]).finally(() => clearTimeout(timeout));
    };
    if (active && !enqueue) return wait(active.promise);

    // Provider grants are serialized separately from short queue mutations.
    const reserve = async (kv: StateKV, key: string, grant?: Flight): Promise<
      GraphExtractResult | { entry: Entry; single: boolean }
    > => {
      if (cancelled || expired()) return timedOut();
      if (request?.owner && identify) {
        let live;
        try { live = await lookupOwner(request); }
        catch (error) {
          if (!enqueue) throw error;
          return retainStop(kv, key, request);
        }
        if (live === undefined || expired()) return timedOut();
        if (live !== request.owner) return empty();
      }
      const unsaved = pending.get(key);
      if (unsaved) {
        try { await checkpoint(kv, key, unsaved.queue); }
        catch { /* Healthy sessions can still run against the local queue. */ }
      }
      // A detached stop may already have published its summary. Retry a
      // transient admission read under the lock, never assume an empty queue.
      const read = () => kv.get<Entry[]>(KV.graphControl, key);
      let queue: Entry[];
      try {
        queue = (unsaved?.queue ?? await (enqueue ? read().catch(read) : read()) ?? []).slice();
      } catch (error) {
        if (!enqueue || !request) throw error;
        // Never overwrite an unreadable queue. Persist stop intent separately
        // and retain it locally until the store is writable again.
        return retainStop(kv, key, request);
      }
      // Reconcile on the independent recovery wake. A failing recovery read
      // or checkpoint must not block an unrelated new stop's durable admission.
      if (!request) {
        try {
          const saved = await kv.get<Entry[]>(KV.graphControl, recoveryKey(key));
          const retry = interrupted.get(key);
          if (saved?.length || retry) {
            const merged = queue.slice();
            for (const entry of [...(saved ?? []), ...(retry?.values() ?? [])]) {
              if (identify && await identify(entry.sessionId, entry.owner) !== entry.owner) continue;
              const index = merged.findIndex(e => e.sessionId === entry.sessionId);
              if (index < 0) merged.push({ ...entry, recovering: true });
              else if (merged[index].owner !== entry.owner) merged[index] = { ...entry, recovering: true };
              else merged[index] = { ...merged[index], recovering: true };
            }
            // Publish only on success. The recovery ledger already owns
            // failures, so don't replace healthy waiters with uncommitted work.
            if (merged.length) await kv.set(KV.graphControl, key, merged);
            queue = merged;
            pending.delete(key);
            if (saved?.length) await kv.delete(KV.graphControl, recoveryKey(key));
            interrupted.delete(key);
          }
          // If a delete acknowledgement was lost, the next read also
          // confirms the handoff. Preserve the original per-owner cooldown.
          if (queue.some(entry => entry.recovering)) {
            const ready = queue.map(({ recovering: _, ...entry }) => entry);
            await kv.set(KV.graphControl, key, ready);
            queue = ready;
          }
          wakeRecovery = false;
        } catch {
          wakeRecovery = true;
          schedule(RETRY_MS);
        }
      }
      const failure = unread.get(key);
      if (failure) {
        const pos = queue.findIndex(item => item.sessionId === failure.sessionId && item.owner === failure.owner);
        unread.delete(key);
        if (pos >= 0) {
          queue.splice(pos, 1);
          queue.push(failure);
          try { await checkpoint(kv, key, queue, failure.sessionId); }
          catch { /* The failed owner is fenced by pending until persistence recovers. */ }
        }
      }
      const blocked = pending.get(key)?.blocked;
      if (expired()) return timedOut();
      const now = Date.now();
      let waiting = request && queue.find(item => item.sessionId === id);
      if (waiting && waiting.owner !== request?.owner) {
        queue.splice(queue.indexOf(waiting), 1);
        waiting = undefined;
      }
      // Observation cooldown excludes only the failed observations. A named
      // wake can discover new ones, but must respect failed-grant backoff.
      const refresh = waiting?.cooling && !waiting.recovering && !blocked?.has(waiting.sessionId);
      if (refresh && waiting) {
        waiting = { sessionId: waiting.sessionId, owner: waiting.owner, batchSize: waiting.batchSize };
        queue[queue.findIndex(item => item.sessionId === id)] = waiting;
      }
      const index = queue.findIndex(item => !item.recovering && !blocked?.has(item.sessionId) && (item.notBefore ?? 0) <= now &&
        (!automatic || (item.autoRetryAt ?? 0) <= now));
      const head = queue[index];
      if (request && (!waiting || refresh || (enqueue && pending.has(key)))) {
        const admission = waiting ? queue : [...queue, request];
        // A local-only owner is invisible to eviction. Fence just this
        // admission until a checkpoint succeeds, not the durable waiters.
        try { await checkpoint(kv, key, admission, request.sessionId); }
        catch { await checkpoint(kv, key, admission, request.sessionId); }
      }
      if (request && (enqueue || (head && head.sessionId !== id))) {
        schedule(enqueue && (!head || head.sessionId === id) ? 0 : 10, !!enqueue);
        return { ...empty(), queued: true };
      }
      if (!head && (!request || waiting)) {
        if (!queue.length) return empty();
        schedule(nextDelay(queue, blocked));
        return { ...empty(), queued: true, retryAt: waiting?.notBefore };
      }
      const entry = head ?? request!;
      if (expired()) {
        schedule(10);
        return timedOut();
      }
      if (!grant) throw Error("Missing graph grant");
      grant.granted = entry.sessionId;
      grant.owner = entry.owner;
      return { entry, single: !!head };
    };
    if (enqueue && request) {
      return withKeyedLock("graph:admission", async () => {
        const { kv, key } = await pinQueue();
        const activeGrant = [...flights].find(f => f.key === key && f.granted === id && sameOwner(f));
        if (activeGrant) {
          activeGrant.recheck = true;
          return { ...empty(), queued: true };
        }
        const admission = await reserve(kv, key);
        if ("entry" in admission) throw Error("Unexpected graph grant during admission");
        return admission;
      });
    }

    const flight: Flight = {
      id, key: pinned.key, deadline, owner: request?.owner,
      promise: wait(withKeyedLock("graph:yield", async () => {
        if (cancelled || expired()) return timedOut();
        // Reset publishes independently of graph:yield. Only the generation
        // at grant time may receive this session's queued work and coverage.
        const current = await raceDeadline(pinQueue(), deadline);
        if (!current || cancelled || expired()) return timedOut();
        const { kv, key } = current;
        flight.key = key;
        const matches = (f: Flight) => f !== flight && f.key === key && f.granted &&
          (!id || f.granted === id) && sameOwner(f);
        const shared = [...flights].find(matches);
        if (shared) {
          if (request) shared.recheck = true;
          return shared.promise;
        }
        // Simultaneous named and timer wakes can share a completed grant,
        // but only if it ran against this same generation.
        const completed = concurrent.find(matches);
        if (completed && !enqueue) return completed.promise;

        const reservation = await withKeyedLock("graph:admission", () => reserve(kv, key, flight));
        clearTimeout(timeout);
        if (!("entry" in reservation)) return reservation;
        const { entry, single } = reservation;
        let result: GraphExtractResult;
        try {
          result = !single && initial ? await initial(kv, entry) : await run(kv, entry, single, deadline);
        } catch (error) {
          result = { ...empty(), success: false, failedBatches: 1,
            error: error instanceof Error ? error.message : String(error) };
        }
        const completion = withKeyedLock("graph:admission", async () => {
          flights.delete(flight);
          // A stop can enqueue while the provider runs. Rotate only this
          // instance, retaining all later admissions and any replacement owner.
          const failed = !result.success || result.failedBatches > 0;
          const durable = pending.get(key)?.queue ?? await kv.get<Entry[]>(KV.graphControl, key).catch(error => {
            if (failed) unread.set(key, { sessionId: entry.sessionId, batchSize: entry.batchSize,
              ...(entry.owner && { owner: entry.owner }), notBefore: Date.now() + RETRY_MS });
            schedule(RETRY_MS);
            throw error;
          });
          const queue = (durable ?? []).slice();
          const index = queue.findIndex(item => item.sessionId === entry.sessionId && item.owner === entry.owner);
          if (index < 0) {
            // A timer for a replacement owner may have joined the old flight.
            if (queue.length) schedule(nextDelay(queue));
            return result;
          }
          queue.splice(index, 1);
          const stalled = result.batches === 0 && result.remaining > 0;
          const retry = failed || flight.recheck || result.deferred || result.retryAt || (single && result.remaining > 0);
          if (retry) {
            const next: Entry = { sessionId: entry.sessionId, batchSize: entry.batchSize,
              ...(entry.owner && { owner: entry.owner }) };
            if (failed || (stalled && !result.deferred)) next.notBefore = Date.now() + RETRY_MS;
            else if (result.deferred) next.autoRetryAt = Date.now() + RETRY_MS;
            else if (!flight.recheck && !result.remaining && result.retryAt) {
              next.notBefore = result.retryAt;
              next.cooling = true;
              result.queued = true;
            }
            queue.push(next);
          }
          await checkpoint(kv, key, queue, failed ? entry.sessionId : undefined);
          // A drained generation must not cancel a newer generation's wake.
          if (queue.length) schedule(nextDelay(queue));
          return flight.recheck ? { ...result, queued: true, recheck: true } : result;
        });
        // Let the serialized checkpoint finish, even if the build caller
        // has spent its last batch of grace waiting for storage.
        return await raceDeadline(completion, deadline === undefined ? undefined : deadline + GRAPH_BATCH_GRACE_MS)
          ?? { ...result, queued: true, recheck: true };
      })).finally(() => flights.delete(flight)),
    };
    flights.add(flight);
    return flight.promise;
  }

  function nextDelay(queue: Entry[], blocked?: Set<string>) {
    const earliest = queue.reduce((min, row) => row.recovering || blocked?.has(row.sessionId) ? min
      : Math.min(min, Math.max(row.notBefore ?? 0, row.autoRetryAt ?? 0)), Infinity);
    return earliest === Infinity ? RETRY_MS : Math.max(10, earliest - Date.now());
  }

  schedule(RETRY_MS);
  return {
    dispatch,
    stop() {
      stopped = true;
      clearTimeout(timer);
    },
  };
}
