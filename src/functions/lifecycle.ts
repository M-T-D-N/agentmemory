import { createHash } from "node:crypto";
import { captureKey, codexTurnEventId } from "../capture/event-id.js";
import type { StateKV } from "../state/kv.js";
import { KV } from "../state/schema.js";
import { withKeyedLock, withReentrantKeyedLock } from "../state/keyed-mutex.js";
import type { ArchiveManifest, ExportData, Memory, Session } from "../types.js";
import { accessHold } from "./access-tracker.js";
import { matchesPredecessor, unscopedDigest } from "../state/memory-utils.js";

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

export const address = (project: string, kind: string, id: string, session = "") =>
  digest([project, kind, session, id]);

// Resolve an untagged version link under mem:remember. A hidden version can
// outlive a different occupant of the same ID. Only trust its sealed copy,
// and never expose its contents to the consolidation prompt or to readers.
export async function legacyVersion(kv: StateKV, id: string, live?: Memory) {
  const hold = await accessHold(kv, id);
  if (!hold) return live;
  return archivedVersion(kv, id, hold);
}

async function archivedVersion(kv: StateKV, id: string, hold: ArchiveManifest) {
  if (hold.phase !== "hidden" || !Array.isArray(hold.rows)) return;
  const key = address(hold.project, "memory", id);
  if (digest([hold.project, key, hold.generation, hold.rows, hold.op]) !== hold.fingerprint) return;
  const row = hold.rows.find(r => r.scope === KV.memories && r.id === id);
  if (!row) return;
  const vault = digest([key, hold.fingerprint, row.scope, id]);
  const saved = await kv.get<Memory>(KV.archiveRows, vault);
  if (saved?.id === id && (saved.project || "global") === hold.project && digest(saved) === row.hash) return saved;
}

// A pre-inference digest may refer to the archived owner or a separately
// imported live chain. Exclude only an actual collision or an unverified
// alias. The old literal "global" has no identity to check.
export async function heldLinkTags(kv: StateKV, live: Memory, hold: ArchiveManifest) {
  const tags = new Set(["global"]);
  const alias = unscopedDigest(live);
  if (alias) {
    const saved = await archivedVersion(kv, live.id, hold);
    if (!saved || unscopedDigest(saved) === alias) tags.add(alias);
  }
  return tags;
}

export async function livePredecessor(kv: StateKV, prior: Memory, next: Memory) {
  if (!matchesPredecessor(prior, next)) return false;
  const tag = next.supersededProjects?.[prior.id];
  if (!tag || (tag !== "global" && tag !== unscopedDigest(prior))) return true;
  const hold = await accessHold(kv, prior.id);
  return !hold || !(await heldLinkTags(kv, prior, hold)).has(tag);
}

export const lifecycle = <T>(run: () => Promise<T>) => withReentrantKeyedLock("lifecycle:publish", run);

// Caller holds the project lock. Do not lexically sort unrelated lock classes.
export function lifecycleLocks<T>(
  sessions: string[],
  memory: string | undefined,
  graph: boolean,
  run: () => Promise<T>,
) {
  const keys = [...new Set(sessions)].sort().map((s) => "obs:" + s);
  if (memory) keys.push("mem:remember", "mem:access:" + memory);
  if (graph) keys.push("graph:persist");
  const acquire = (i: number): Promise<T> =>
    i === keys.length ? run() : withKeyedLock(keys[i]!, () => acquire(i + 1));
  return acquire(0);
}
type Evidence = {
  captureKey?: string;
  eventId?: string;
  codexTurn?: { turnId: string; role: string; event: string };
};
export function eventAddresses(project: string, session: string, row: Evidence) {
  const keys = new Set<string>();
  if (row.captureKey) keys.add(row.captureKey);
  if (row.eventId) keys.add(captureKey(project, session, row.eventId));
  if (row.codexTurn)
    keys.add(captureKey(project, session, codexTurnEventId(project, session, row.codexTurn)));
  return [...keys].map((key) => address(project, "event", key, session));
}

export async function blocked(
  kv: StateKV,
  project: string,
  session: string,
  id?: string,
  row: Evidence = {},
) {
  if (!(await kv.get(KV.lifecycle, "active"))) return false;
  const keys = [address(project, "session", session), ...eventAddresses(project, session, row)];
  if (id) keys.push(address(project, "observation", id, session));
  let held = false;
  for (const key of keys) {
    const decision = await kv.get<{ generation?: string; op?: string }>(KV.lifecycle, key);
    if (decision?.op?.startsWith("forget:")) return "excluded";
    if (decision) held = true;
  }
  return held ? "held" : false;
}
export function graphOwnerProject(row: unknown): string {
  const owner = row as { project?: string; properties?: { project?: string } };
  return owner.project ?? owner.properties?.project ?? "global";
}

export interface ObservationVault {
  header: Session;
  summary: unknown;
  holders: string[];
  metadataInvalidated?: boolean;
}

export const sessionVault = (project: string, sid: string) => address(project, "metadata", sid);
export const imageVault = (vault: string, image: string) => digest(["owner", vault, image]);

export async function allowsArchive(kv: StateKV, data: Partial<ExportData>, skipHeaders?: Set<string>, snapshotReplace = false) {
  if (!(await kv.get(KV.lifecycle, "active"))) return true;
  // While moving or restoring, even a different project must not claim
  // the live ID between publishing the memory and its ID-keyed access log.
  const ids = new Set((data.memories ?? []).map(m => m.id));
  for (const log of data.accessLogs ?? []) ids.add(log.memoryId);
  for (const id of ids) {
    const hold = await accessHold(kv, id);
    if (hold && hold.phase !== "hidden") return false;
  }
  if (data.facets?.length) {
    // Collection pages may carry tags without their target rows. A manifest
    // reserves both the exact restore slots and the hidden target identities.
    const slots = new Set(data.facets.map(f => f.id));
    const targets = new Set(data.facets.map(f => f.targetType + ":" + f.targetId));
    for (const key of await kv.listKeys(KV.lifecycle)) {
      if (!/^[a-f0-9]{64}$/.test(key)) continue;
      const manifest = await kv.get<Partial<ArchiveManifest>>(KV.lifecycle, key);
      for (const row of manifest?.rows ?? []) {
        if (row.scope === KV.facets && slots.has(row.id)) return false;
        if (row.scope === KV.memories && targets.has("memory:" + row.id)) return false;
        if (row.scope.startsWith(KV.observations("")) && targets.has("observation:" + row.id)) return false;
      }
    }
  }
  const owners = new Map<string, string>();
  // The header and summary share the same reservation while a partial
  // archive is hidden. Neither slot may be filled by a backup in the meantime.
  const reserved = async (sid: string, project: string) => {
    const live = await kv.get<{ project: string }>(KV.sessions, sid);
    for (const p of new Set([project, live?.project])) {
      if (p !== undefined && await kv.get(KV.archiveRows, sessionVault(p, sid))) return true;
    }
    return false;
  };
  for (const s of data.sessions ?? []) {
    if (await blocked(kv, s.project ?? "", s.id)) return false;
    if (await reserved(s.id, s.project ?? "")) {
      // Only the surviving header is a no-op. Keep checking every incoming
      // observation and summary against its own reservation below.
      const live = await kv.get<Session>(KV.sessions, s.id);
      if (!live || live.project !== s.project) return false;
      // An undo snapshot contains the visible (masked) header. Only its
      // derived count may differ after replacing the visible observations.
      if (skipHeaders) skipHeaders.add(s.id);
      else if (!snapshotReplace ||
          digest({ ...live, observationCount: 0 }) !== digest({ ...s, observationCount: 0 })) return false;
    }
    owners.set(s.id, s.project ?? "");
  }
  const owner = async (sid: string) =>
    owners.get(sid) ?? (await kv.get<{ project: string }>(KV.sessions, sid))?.project;
  for (const [sid, rows] of Object.entries(data.observations ?? {})) {
    const project = await owner(sid);
    for (const row of rows) {
      const p = (row as { project?: string }).project ?? project;
      if (
        p === undefined ||
        (project !== undefined && p !== project) ||
        (await blocked(kv, p, sid, row.id, row))
      )
        return false;
    }
  }
  for (const summary of data.summaries ?? []) {
    const project = await owner(summary.sessionId);
    const p = summary.project ?? project;
    if (typeof p !== "string" || await blocked(kv, p, summary.sessionId) || await reserved(summary.sessionId, p)) return false;
    // Migrations preserve historical labels. A bundled header establishes
    // ownership and was checked above. Standalone imports still need a match.
    if (project !== undefined && p !== project && !owners.has(summary.sessionId)) return false;
  }
  for (const [kind, rows] of [
    ["memory", data.memories],
    ["node", data.graphNodes],
    ["edge", data.graphEdges],
  ] as const) {
    for (const row of rows ?? []) {
      const v = row as { project?: string; properties?: { project?: string } };
      const p = kind === "memory" ? v.project || "global" : graphOwnerProject(row);
      // Earlier unscoped forget operations used an empty partition.
      if (kind === "memory" && p === "global" && await kv.get(KV.lifecycle, address("", kind, row.id))) return false;
      if (await kv.get(KV.lifecycle, address(p, kind, row.id))) return false;
    }
  }
  return true;
}
export function exclusionGuard(kv: StateKV) {
  return async (event: { project: string; session: string; eventId: string }, apply: () => Promise<void>) =>
    lifecycle(async () => {
      const key = captureKey(event.project, event.session, event.eventId);
      const decision = await blocked(kv, event.project, event.session, "obs_turn_" + key.slice(4), {
        captureKey: key,
      });
      if (decision === "held") throw Error("archived_source");
      if (decision === "excluded") return "excluded" as const;
      await apply();
      return "allowed" as const;
    });
}
