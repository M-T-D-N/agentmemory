import { KV } from "../state/schema.js";
import type { StateKV } from "../state/kv.js";
import type { CompressedObservation, Memory, Session } from "../types.js";
import { address, blocked } from "./lifecycle.js";

// A lifecycle decision may already be durable while the row and index await cleanup.
export async function recallVisibility(kv: Pick<StateKV, "get">) {
  if (!(await kv.get(KV.lifecycle, "active"))) return;
  return async (row: CompressedObservation | Memory, sid: string, layer?: string) => {
    if (layer === "memory" || "content" in row) {
      const memory = "content" in row ? row : await kv.get<Memory>(KV.memories, row.id);
      return !!memory && !(await kv.get(KV.lifecycle, address(memory.project || "global", "memory", row.id)));
    }
    const owner = await kv.get<Session>(KV.sessions, sid);
    return !!owner && !(await blocked(kv, owner.project, sid, row.id, row));
  };
}
