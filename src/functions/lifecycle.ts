import { createHash } from "node:crypto";
import { captureKey } from "../capture/event-id.js";
import type { StateKV } from "../state/kv.js";
import { KV } from "../state/schema.js";
import { withReentrantKeyedLock } from "../state/keyed-mutex.js";
import type { ExportData } from "../types.js";

export function digest(value: unknown): string {
  return createHash("sha256")
    .update(
      JSON.stringify(value, (_key, v) =>
        v && typeof v === "object" && !Array.isArray(v)
          ? Object.fromEntries(
              Object.keys(v)
                .sort()
                .map((k) => [k, v[k]]),
            )
          : v,
      ),
    )
    .digest("hex");
}

export const address = (kind: string, id: string, session = "") => digest([kind, session, id]);

// Serialize lifecycle decisions with imports and restores. A restore can re-enter via createImporter.
export const lifecycle = <T>(run: () => Promise<T>) => withReentrantKeyedLock("lifecycle:publish", run);

export async function blocked(kv: StateKV, session: string, id?: string, key?: string) {
  if (!(await kv.get(KV.lifecycle, "active"))) return false;
  if (await kv.get(KV.lifecycle, address("session", session))) return true;
  if (id && (await kv.get(KV.lifecycle, address("observation", id, session)))) return true;
  if (key && (await kv.get(KV.lifecycle, address("event", key, session)))) return true;
  return false;
}

export async function allowsArchive(kv: StateKV, data: Partial<ExportData>) {
  if (!(await kv.get(KV.lifecycle, "active"))) return true;
  for (const s of data.sessions ?? []) if (await blocked(kv, s.id)) return false;
  for (const [sid, rows] of Object.entries(data.observations ?? {})) {
    if (await blocked(kv, sid)) return false;
    for (const row of rows) if (await blocked(kv, sid, row.id, row.captureKey)) return false;
  }
  for (const summary of data.summaries ?? []) if (await blocked(kv, summary.sessionId)) return false;
  for (const [kind, rows] of [
    ["memory", data.memories],
    ["node", data.graphNodes],
    ["edge", data.graphEdges],
  ] as const) {
    for (const row of rows ?? []) if (await kv.get(KV.lifecycle, address(kind, row.id))) return false;
  }
  return true;
}

export function exclusionGuard(kv: StateKV) {
  return async (event: { project: string; session: string; eventId: string }, apply: () => Promise<void>) =>
    lifecycle(async () => {
      const key = captureKey(event.project, event.session, event.eventId);
      if (await blocked(kv, event.session, "obs_turn_" + key.slice(4), key)) return "excluded" as const;
      await apply();
      return "allowed" as const;
    });
}
