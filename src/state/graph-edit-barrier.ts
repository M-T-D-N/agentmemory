import type { StateKV } from "./kv.js";
import { withKeyedLock } from "./keyed-mutex.js";

const deleting = new WeakMap<StateKV, number>();
export const deletionActive = (kv: StateKV) => !!deleting.get(kv);

// Signal before waiting for observation locks, even if several forgets queue.
export function guardForget<T, R>(kv: StateKV, forget: (data:T)=>Promise<R>) {
  return async (data:T) => {
    deleting.set(kv, (deleting.get(kv) ?? 0) + 1);
    try {
      return await withKeyedLock("graph:manual", () => forget(data));
    } finally {
      deleting.set(kv, deleting.get(kv)! - 1);
    }
  };
}
