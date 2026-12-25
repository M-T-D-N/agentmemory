import { KV } from "../state/schema.js";
import type { StateKV } from "../state/kv.js";
import { getGraphGeneration, pinGraphState } from "../state/graph-generation.js";
import { withKeyedLock } from "../state/keyed-mutex.js";
import { logger } from "../logger.js";
import type { GraphExtractResult } from "./graph.js";

type Entry = { sessionId: string; batchSize: number; notBefore?: number };
type Slice = (kv: StateKV, entry: Entry, single: boolean) => Promise<GraphExtractResult>;
type Flight = { promise: Promise<GraphExtractResult>; granted?: string };
const RETRY_MS = 5000;
const empty = (): GraphExtractResult => ({
  success: true,
  nodesAdded: 0,
  edgesAdded: 0,
  batches: 0,
  failedBatches: 0,
  remaining: 0,
  llm: false,
});

// Coverage is the checkpoint. The queue only needs the session address,
// batch size and the earliest time a failed request may run again.
export function graphResumeQueue(state: StateKV, enabled: boolean, run: Slice) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  let wakeAt = 0;
  let stopped = false;
  const flights = new Map<string | undefined, Flight>();

  function schedule(ms: number) {
    if (!enabled || stopped || (timer && wakeAt <= Date.now() + ms)) return;
    clearTimeout(timer);
    wakeAt = Date.now() + ms;
    timer = setTimeout(() => {
      timer = undefined;
      void dispatch().catch(() => {
        logger.warn("Graph resume unavailable. Retrying the stored queue.");
        schedule(RETRY_MS);
      });
    }, ms);
    timer.unref();
  }

  function dispatch(request?: Entry, initial?: (kv: StateKV) => Promise<GraphExtractResult>) {
    const id = request?.sessionId;
    const active = flights.get(id);
    if (active) return active.promise;
    // The head is known only after reading durable state. Remember overlapping
    // calls until their actual grant is known, including a timer racing a stop.
    const concurrent = id ? [flights.get(undefined)] : [...flights.values()];
    const flight: Flight = {
      promise: withKeyedLock("graph:yield", async () => {
        const shared = concurrent.find((f) => f?.granted && (!id || f.granted === id));
        if (shared) return shared.promise;

        const kv = await pinGraphState(state);
        const key = "yield:" + ((await getGraphGeneration(kv)) ?? "legacy");
        const queue = ((await kv.get<Entry[]>(KV.graphControl, key)) ?? []).slice();
        const now = Date.now();
        const index = queue.findIndex((item) => (item.notBefore ?? 0) <= now);
        const head = queue[index];
        const waiting = request && queue.find((item) => item.sessionId === id);
        if (request && head && head.sessionId !== id) {
          if (!waiting) {
            queue.push(request);
            await kv.set(KV.graphControl, key, queue);
          }
          schedule(10);
          return { ...empty(), queued: true };
        }
        if (!head && (!request || waiting)) {
          if (!queue.length) return empty();
          schedule(nextDelay(queue));
          return { ...empty(), queued: true, retryAt: waiting?.notBefore };
        }
        const entry = head ?? request!;
        flight.granted = entry.sessionId;
        const result = !head && initial ? await initial(kv) : await run(kv, entry, !!head);
        if (head) queue.splice(index, 1);
        const failed = !result.success || result.failedBatches > 0;
        const stalled = result.batches === 0 && result.remaining > 0;
        if (result.deferred || (head && (failed || result.remaining > 0 || result.retryAt))) {
          const next: Entry = { sessionId: entry.sessionId, batchSize: entry.batchSize };
          if (failed || (stalled && !result.deferred)) next.notBefore = Date.now() + RETRY_MS;
          else if (!result.remaining && result.retryAt) next.notBefore = result.retryAt;
          queue.push(next);
        }
        if (head || result.deferred) {
          if (queue.length) {
            await kv.set(KV.graphControl, key, queue);
            schedule(result.deferred ? RETRY_MS : nextDelay(queue));
          } else {
            await kv.delete(KV.graphControl, key);
            clearTimeout(timer);
            timer = undefined;
          }
        }
        return result;
      }).finally(() => flights.delete(id)),
    };
    flights.set(id, flight);
    return flight.promise;
  }

  function nextDelay(queue: Entry[]) {
    const earliest = queue.reduce((min, row) => Math.min(min, row.notBefore ?? 0), Infinity);
    return Math.max(10, earliest - Date.now());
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
