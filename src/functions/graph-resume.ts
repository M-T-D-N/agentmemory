import { KV } from "../state/schema.js";
import type { StateKV } from "../state/kv.js";
import { getGraphGeneration, pinGraphState } from "../state/graph-generation.js";
import { withKeyedLock } from "../state/keyed-mutex.js";
import { logger } from "../logger.js";
import type { GraphExtractResult } from "./graph.js";

type Entry = { sessionId: string; batchSize: number };
type Slice = (kv: StateKV, entry: Entry, single: boolean) => Promise<GraphExtractResult>;
const empty = (): GraphExtractResult => ({
  success: true,
  nodesAdded: 0,
  edgesAdded: 0,
  batches: 0,
  failedBatches: 0,
  remaining: 0,
  llm: false,
});

// The durable FIFO holds session addresses, never prompts. Coverage is the
// checkpoint. A crash after publishing coverage but before moving the head
// therefore re-reads only unfinished observations.
export function graphResumeQueue(state: StateKV, enabled: boolean, run: Slice) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  let stopped = false;
  const flights = new Map<string | undefined, Promise<GraphExtractResult>>();

  function schedule(ms: number) {
    if (!enabled || stopped) return;
    clearTimeout(timer);
    timer = setTimeout(() => {
      void dispatch().catch(() => {
        logger.warn("Graph resume unavailable. Retrying the stored queue.");
        schedule(5000);
      });
    }, ms);
    timer.unref();
  }

  function dispatch(request?: Entry, initial?: (kv: StateKV) => Promise<GraphExtractResult>) {
    const id = request?.sessionId;
    const active = flights.get(id);
    if (active) return active;
    const task = withKeyedLock("graph:yield", async () => {
      const kv = await pinGraphState(state);
      const key = "yield:" + ((await getGraphGeneration(kv)) ?? "legacy");
      const queue = ((await kv.get<Entry[]>(KV.graphControl, key)) ?? []).slice();
      const head = queue[0];
      if (!head && !request) return empty();
      if (head && request && head.sessionId !== request.sessionId) {
        if (!queue.some((item) => item.sessionId === request.sessionId)) {
          queue.push(request);
          await kv.set(KV.graphControl, key, queue);
        }
        // New arrivals cannot postpone an existing wake-up.
        if (!timer) schedule(5000);
        return { ...empty(), queued: true };
      }
      const entry = head ?? request!;
      const result = !head && initial ? await initial(kv) : await run(kv, entry, !!head);
      if (head) {
        // Repeated refusals can be session-specific. Grant the next waiter a
        // turn even when this session was asked to yield again.
        queue.shift();
        if (result.deferred || (result.remaining > 0 && result.batches > 0)) queue.push(head);
      }
      if (!head && result.deferred) queue.push(entry);
      if (head || result.deferred) {
        if (queue.length) {
          await kv.set(KV.graphControl, key, queue);
          schedule(result.deferred ? 5000 : 10);
        } else {
          await kv.delete(KV.graphControl, key);
          clearTimeout(timer);
          timer = undefined;
        }
      }
      return result;
    }).finally(() => flights.delete(id));
    flights.set(id, task);
    return task;
  }

  // Inspect persisted work once on startup. Empty queues do not poll.
  schedule(5000);
  return {
    dispatch,
    stop() {
      stopped = true;
      clearTimeout(timer);
    },
  };
}
