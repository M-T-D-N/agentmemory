import { type IIIClient } from "iii-sdk";
import { randomUUID } from "node:crypto";
import { getEnvVar } from "../config.js";
import {
  cancelForgottenCaptures,
  captureEventScope,
  clearTurnPages,
  isCaptureKey,
  markCaptureEventDeleted,
  turnVault,
  type CompletedEvent,
} from "../capture/event-record.js";
import { KV } from "../state/schema.js";
import type { StateKV } from "../state/kv.js";
import type { Session, CompressedObservation, Memory, ArchiveManifest } from "../types.js";
import { withKeyedLock } from "../state/keyed-mutex.js";
import { removeSessionFromProjectIndex } from "../state/session-index.js";
import { indexObservationSession, shardFor, unindexObservationSession } from "../state/obs-index.js";
import { scrubRecord } from "./privacy.js";
import { recordAudit } from "./audit.js";
import { deleteFacetsForTargets } from "./facets.js";
import { forgetInSession } from "./session-title.js";
import { getSearchIndex, vectorIndexRemove, flushIndexSave, indexRecords } from "./search.js";
import { address, blocked, digest, lifecycle, lifecycleLocks, eventAddresses, sessionVault, imageVault, type ObservationVault } from "./lifecycle.js";

export interface ForgetInput {
  sessionId?: string;
  memoryId?: string;
  observationIds?: string[];
  project?: string;
  fingerprint?: string;
  requestId?: string;
  dryRun?: boolean;
  repairEmpty?: boolean;
  replacement?: CompressedObservation;
}

const valid = (s: unknown): s is string => typeof s === "string" && !!s.trim() && s === s.trim();
const reject = (error: string) => ({ success: false, error });
const mode = () => getEnvVar("AGENTMEMORY_REPLAY_GUARD") === "true";
type Target = {
  kind: "memory" | "session" | "observation" | "summary";
  id: string;
  hash: string;
  key?: string;
  images?: string[];
  events?: string[];
  archive?: { id: string; manifestHash: string; keys: string[]; evidence: string };
};
type Plan = {
  project: string;
  session: string;
  fingerprint: string;
  targets: Target[];
  missing: string[];
  whole: boolean;
  metadataHash?: string;
};

// A prompt without cwd may have a durable receipt but no implicit session header.
async function ownerProject(kv: StateKV, session: string, ids?: string[]) {
  if (!session) return;
  const owner = await kv.get<Session>(KV.sessions, session);
  if (owner) return owner.project;
  const scope = KV.observations(session);
  const candidates = ids ?? (typeof kv.listKeys === "function" ? await kv.listKeys(scope) : []);
  let project: string | undefined;
  for (const id of candidates) {
    const row = await kv.get<CompressedObservation>(scope, id);
    if (!isCaptureKey(row?.captureKey)) continue;
    const rec = await kv.get<CompletedEvent>(captureEventScope(row.captureKey), row.captureKey);
    if (!rec || rec.key !== row.captureKey || rec.observationId !== id || rec.sessionId !== session)
      continue;
    if (project !== undefined && project !== rec.project) throw Error("owner_conflict");
    project = rec.project;
  }
  return project;
}

async function preview(kv: StateKV, input: ForgetInput): Promise<Plan> {
  const { sessionId: session = "", observationIds: ids, memoryId } = input;
  const whole = !!session && !ids && !memoryId;
  const owner = session ? await kv.get<Session>(KV.sessions, session) : null;
  const memory = memoryId ? await kv.get<Memory>(KV.memories, memoryId) : null;
  const project =
    owner?.project ?? (await ownerProject(kv, session, ids)) ?? (memory ? memory.project || "global" : input.project ?? "");
  if (
    (input.project && input.project !== project) ||
    (memory && (memory.project || "global") !== project)
  ) {
    throw Error("owner_conflict");
  }
  const targets: Target[] = [];
  const missing: string[] = [];
  if (memoryId) {
    if (memory)
      targets.push({
        kind: "memory",
        id: memoryId,
        hash: digest(memory),
        images: memory.imageRef ? [memory.imageRef] : [],
      });
    else missing.push(memoryId);
  }
  const bucket = KV.observations(session);
  const requested = whole
    ? typeof kv.listKeys === "function"
      ? await kv.listKeys(bucket)
      : (await kv.list<CompressedObservation>(bucket)).map((r) => r.id)
    : (ids ?? []);
  for (const id of [...new Set(requested)].sort()) {
    const row = await kv.get<CompressedObservation>(bucket, id);
    if (!row) {
      missing.push(id);
      continue;
    }
    if (row.id !== id || (row.sessionId && row.sessionId !== session)) throw Error("address_conflict");
    targets.push({
      kind: "observation",
      id,
      hash: digest(row),
      key: row.captureKey,
      images: [...new Set([row.imageData, row.imageRef].filter((x): x is string => !!x))],
      events: eventAddresses(project, session, row),
    });
  }
  let metadataHash: string | undefined;
  if (whole) {
    const metadata = await kv.get<ObservationVault>(KV.archiveRows, sessionVault(project, session));
    if (metadata) {
      if (metadata.header.project !== project || metadata.header.id !== session) throw Error("owner_conflict");
      metadataHash = digest(metadata);
      for (const holder of [...metadata.holders].sort()) {
        const manifest = await kv.get<ArchiveManifest>(KV.lifecycle, holder);
        const row = manifest?.rows.find(r => r.scope === bucket);
        if (!manifest || !row || manifest.phase !== "hidden" || manifest.project !== project ||
            holder !== address(project, "observation", row.id, session) ||
            digest([project,holder,manifest.generation,manifest.rows,manifest.op]) !== manifest.fingerprint ||
            targets.some(t => t.kind === "observation" && t.id === row.id)) throw Error("archive_conflict");
        const vault = (r: typeof row) => digest([holder,manifest.fingerprint,r.scope,r.id]);
        const obs = await kv.get<CompressedObservation>(KV.archiveRows, vault(row));
        if (!obs || obs.sessionId !== session || obs.id !== row.id || digest(obs) !== row.hash)
          throw Error("archive_conflict");
        const images = [...new Set([obs.imageData, obs.imageRef].filter((x): x is string => !!x))];
        const keys = manifest.rows.map(vault);
        if (obs.turnText) keys.push(turnVault(session, row.id));
        const hashes: string[] = [];
        for (const key of keys) hashes.push(digest(await kv.get(KV.archiveRows, key)));
        for (const image of images) {
          const key = imageVault(vault(row), image);
          keys.push(key);
          hashes.push(digest(await kv.get(KV.archiveRows, key)));
        }
        const pages = KV.turnText(session, row.id);
        for (const page of (await kv.listKeys(pages)).sort())
          hashes.push(digest([page,await kv.get(pages,page)]));
        targets.push({kind:"observation",id:row.id,hash:row.hash,key:obs.captureKey,images,
          events:eventAddresses(project,session,obs),
          archive:{id:holder,manifestHash:digest(manifest),keys,evidence:digest(hashes)}});
      }
    }
    const summary = await kv.get(KV.summaries, session);
    if (summary) targets.push({ kind: "summary", id: session, hash: digest(summary) });
    if (owner) targets.push({ kind: "session", id: session, hash: digest(owner) });
    else missing.push(session);
  }
  const fingerprint = digest([
    project,
    session,
    // An unrelated prompt may rename the session or increment its count
    // while a partial deletion is waiting for dispatch. Pin its identity
    // and the selected rows. Whole-session plans still bind the entire header.
    ids && owner && !input.repairEmpty
      ? [owner.id, owner.project, owner.agentId, owner.firstStartedAt ?? owner.startedAt]
      : owner,
    whole,
    targets,
    metadataHash,
    missing,
    input.repairEmpty ?? false,
    input.replacement ?? null,
  ]);
  return { project, session, whole, targets, missing, fingerprint, metadataHash };
}

async function repair(
  kv: StateKV,
  data: ForgetInput,
  plan: Plan,
  op: string,
  request: string,
  pending?: Receipt,
) {
  const { session, project, targets } = plan;
  const t = targets[0],
    next = data.replacement;
  if (
    !data.project ||
    !data.fingerprint ||
    !next ||
    targets.length !== 1 ||
    t?.kind !== "observation" ||
    plan.missing.length ||
    !isCaptureKey(t.key) ||
    next.captureKey !== t.key ||
    next.sessionId !== session ||
    next.id !== t.id ||
    !next.narrative?.trim() ||
    !next.title?.trim() ||
    next.turnText ||
    (await blocked(kv, project, session, t.id, next))
  )
    return reject("repair_refused");
  const row = await kv.get<CompressedObservation>(KV.observations(session), t.id);
  const owner = await kv.get<Session>(KV.sessions, session);
  const location = await kv.get<string>(KV.obsSessionIndex(shardFor(t.id)), t.id);
  if (location && location !== session) return reject("owner_conflict");
  const receipt = await kv.get<CompletedEvent>(captureEventScope(t.key), t.key);
  if (
    !row ||
    (digest(row) !== pending?.repairedHash &&
      (digest(row) !== t.hash ||
        row.title?.trim() ||
        row.narrative?.trim() ||
        row.facts?.length ||
        row.subtitle?.trim() ||
        row.imageData ||
        row.imageRef ||
        row.source ||
        row.turnText)) ||
    (await blocked(kv, project, session, t.id, row)) ||
    owner?.project !== project ||
    owner.id !== session ||
    row.sessionId !== session ||
    !receipt ||
    receipt.state !== undefined ||
    receipt.deletedAt !== undefined ||
    receipt.project !== project ||
    receipt.sessionId !== session ||
    receipt.observationId !== t.id ||
    receipt.key !== t.key
  )
    return reject("repair_refused");
  const clean = scrubRecord({ title: next.title, narrative: next.narrative });
  if (!clean.title.trim() || !clean.narrative.trim()) return reject("repair_refused");
  const repaired = { ...row, ...clean };
  const journal: Receipt = pending ?? {
    plan,
    input: request,
    guard: mode(),
    repairedHash: digest(repaired),
    at: new Date().toISOString(),
  };
  if (journal.repairedHash !== digest(repaired)) return reject("version_conflict");
  if (!pending) await kv.set(KV.lifecycle, op, journal);
  if (digest(row) !== journal.repairedHash) await kv.set(KV.observations(session), t.id, repaired);
  await indexObservationSession(kv, t.id, session);
  await indexRecords([repaired], [], kv);
  await flushIndexSave();
  await recordAudit(kv, "repair", "mem::forget", [t.id], { operationId: op }, undefined, undefined, {
    id: "aud_" + digest(op),
    timestamp: journal.at,
  });
  journal.result = { success: true, repaired: 1, deleted: 0 };
  await kv.set(KV.lifecycle, op, journal);
  return journal.result;
}

interface Receipt {
  // The address locates a retry. A fresh anonymous operation can reuse that
  // address after an identical memory has been restored.
  attempt?: string;
  through?: number;
  guard: boolean;
  at: string;
  repairedHash?: string;
  input: string;
  plan: Plan;
  result?:
    | { success: true; repaired: 1; deleted: 0 }
    | { success: true; deleted: number; notFound: string[]; failed: number; cleanupFailed: number };
}

// Resume by address, never by re-reading the original request body from the journal.
async function commitForget(
  kv: StateKV, sdk: IIIClient, op: string, receipt: Receipt, onFence: (through: number) => void,
) {
  const { project, session, targets, whole, fingerprint, missing } = receipt.plan;
  const operationId = receipt.attempt ?? op;
  const bucket = KV.observations(session);
  const scope = (kind: Target["kind"]) =>
    kind === "memory"
      ? KV.memories
      : kind === "session"
        ? KV.sessions
        : kind === "summary"
          ? KV.summaries
          : bucket;
  const archived = new Set<string>();
  if (whole) {
    const metadata = await kv.get(KV.archiveRows, sessionVault(project, session));
    if (metadata && digest(metadata) !== receipt.plan.metadataHash) return reject("version_conflict");
  }
  for (const t of targets) {
    if (t.archive) {
      const manifest = await kv.get<{ op: string }>(KV.lifecycle, t.archive.id);
      if (manifest && manifest.op !== op && digest(manifest) !== t.archive.manifestHash)
        return reject("version_conflict");
      archived.add(t.archive.id);
    }
    const row = await kv.get(scope(t.kind), t.id);
    if (t.archive && row) return reject("version_conflict");
    if (row && digest(row) !== t.hash) return reject("version_conflict");
  }
  const currentOwner = session ? await kv.get<Session>(KV.sessions, session) : null;
  if (currentOwner && currentOwner.project !== project) return reject("owner_conflict");
  if (whole && typeof kv.listKeys === "function") {
    const planned = new Set(targets.filter((t) => t.kind === "observation").map((t) => t.id));
    if ((await kv.listKeys(bucket)).some((id) => !planned.has(id))) return reject("version_conflict");
  }
  const markers = new Set<string>();
  if (whole && targets.length && receipt.guard) markers.add(address(project, "session", session));
  for (const t of targets) {
    if (!receipt.guard) continue;
    if (t.kind === "observation") {
      markers.add(address(project, t.kind, t.id, session));
      for (const key of t.events ?? []) markers.add(key);
    } else if (t.kind === "memory") markers.add(address(project, t.kind, t.id));
  }
  for (const k of markers) {
    const old = await kv.get<{ op: string; parent?: string }>(KV.lifecycle, k);
    if (old && old.op !== op && !archived.has(k) && !(old.parent && archived.has(old.parent)))
      return reject("decision_conflict");
  }
  await kv.set(KV.lifecycle, "active", true);
  if (whole && receipt.through === undefined) {
    const prior = await kv.get<{forgottenAtMs:number}>(KV.captureSessionForgotten, session);
    receipt.through = Math.max(Date.now(), (prior?.forgottenAtMs ?? 0) + 1);
  }
  await kv.set(KV.lifecycle, op, receipt);
  if (whole && receipt.through !== undefined) {
    const prior = await kv.get<{forgottenAtMs:number}>(KV.captureSessionForgotten, session);
    if (!prior || prior.forgottenAtMs < receipt.through) {
      try {
        await kv.set(KV.captureSessionForgotten, session, {
          sessionId: session, forgottenAtMs: receipt.through, forgottenAt: new Date(receipt.through).toISOString(),
        });
      } catch (err) {
        // A lost acknowledgement may still leave the deletion fence in force.
        const stored = await kv.get<{ forgottenAtMs: number }>(KV.captureSessionForgotten, session);
        if (!stored || !(stored.forgottenAtMs >= receipt.through)) throw err;
      }
    }
    onFence(receipt.through);
  }
  const decision = { project, session, op, generation: fingerprint };
  for (const k of markers) await kv.set(KV.lifecycle, k, decision);
  const { decrementImageRef, forgetImageHold } = await import("./image-refs.js");
  if (!whole && targets.some(t => t.kind === "observation")) {
    const key = sessionVault(project, session);
    const held = await kv.get<ObservationVault>(KV.archiveRows, key);
    if (held && !held.metadataInvalidated) {
      await kv.set(KV.archiveRows, key, { ...held, metadataInvalidated: true });
    }
  }
  for (const t of targets) {
    if (t.kind === "observation") {
      if (!whole) await (await forgetInSession(kv, session, t.id)).remove();
      await markCaptureEventDeleted(kv, { id: t.id, sessionId: session, captureKey: t.key });
    }
    if (t.archive) {
      for (const key of t.archive.keys) await kv.delete(KV.archiveRows, key);
      if (!receipt.guard) {
        for (const key of t.events ?? []) {
          if ((await kv.get<{parent?:string}>(KV.lifecycle,key))?.parent === t.archive.id)
            await kv.delete(KV.lifecycle,key);
        }
        await kv.delete(KV.lifecycle, t.archive.id);
      }
    } else await kv.delete(scope(t.kind), t.id);
    if (t.kind === "observation") await clearTurnPages(kv, session, t.id);
    if (t.kind === "session") {
      await kv.delete(KV.summaryRepairs, session);
      await kv.delete(KV.graphCoverage, session);
      await removeSessionFromProjectIndex(kv, project, session);
    }
    if (t.kind === "memory" || t.kind === "observation") {
      getSearchIndex().remove(t.id);
      vectorIndexRemove(t.id);
      if (t.kind === "memory") await kv.delete(KV.accessLog, t.id);
      else await unindexObservationSession(kv, t.id);
      for (const image of t.images ?? []) {
        await decrementImageRef(
          kv,
          sdk,
          image,
          t.id,
          "release:" + digest([operationId, fingerprint, t.kind, t.id, image]),
        );
        if (t.archive) await forgetImageHold(kv, image, session, t.id);
      }
    }
  }
  if (whole && receipt.plan.metadataHash) await kv.delete(KV.archiveRows, sessionVault(project, session));
  for (const kind of ["memory","observation"] as const) {
    const ids = targets.filter(t => t.kind === kind).map(t => t.id);
    if (ids.length) await deleteFacetsForTargets(kv, ids, {
      targetTypes: kind === "memory" ? ["memory"] : ["memory", "observation"],
    });
  }
  await flushIndexSave();
  if (targets.length)
    await recordAudit(
      kv,
      "forget",
      "mem::forget",
      targets.map((t) => t.id),
      { operationId },
      undefined,
      undefined,
      { id: "aud_" + digest([operationId, fingerprint]), timestamp: receipt.at },
    );
  receipt.result = {
    success: true,
    deleted: targets.length,
    failed: 0,
    cleanupFailed: 0,
    notFound: missing,
  };
  await kv.set(KV.lifecycle, op, receipt);
  return receipt.result;
}

export function guardedForget(
  sdk: IIIClient,
  kv: StateKV,
  data: ForgetInput,
  legacy: (input: ForgetInput) => Promise<unknown>,
) {
  return lifecycle(async () => {
    try {
      if (
        !data ||
        Object.keys(data).some(
          (k) =>
            ![
              "project",
              "sessionId",
              "observationIds",
              "memoryId",
              "repairEmpty",
              "replacement",
              "dryRun",
              "requestId",
              "fingerprint",
            ].includes(k),
        ) ||
        (!data.sessionId && !data.memoryId) ||
        (data.replacement !== undefined && data.repairEmpty !== true) ||
        [data.sessionId, data.memoryId, data.project, data.requestId, data.fingerprint].some(
          (x) => x !== undefined && !valid(x),
        ) ||
        [data.repairEmpty, data.dryRun].some((x) => x !== undefined && typeof x !== "boolean") ||
        (data.observationIds !== undefined &&
          (!data.sessionId ||
            !Array.isArray(data.observationIds) ||
            !data.observationIds.length ||
            !data.observationIds.every(valid)))
      )
        return reject("invalid_selector");
      const session = data.sessionId ?? "";
      const owner = session ? await kv.get<Session>(KV.sessions, session) : null;
      const request = digest(data);
      const op = "forget:" + digest(data.requestId ?? request);
      // The header and archive decision may already be gone after an
      // interrupted delete. Recover the operation before choosing a path.
      const pending = !data.dryRun ? await kv.get<Receipt>(KV.lifecycle, op) : null;
      const hasArchives = owner && !data.memoryId &&
        await kv.get(KV.archiveRows, sessionVault(owner.project, session));
      if (
        !hasArchives && (!pending || pending.result) &&
        data.project === undefined &&
        !mode() &&
        !data.dryRun &&
        !data.fingerprint &&
        !data.repairEmpty &&
        !data.requestId
      )
        return legacy(data);
      let through: number | undefined;
      const commit = (receipt: Receipt) => commitForget(kv, sdk, op, receipt, value => { through = value; });
      const memory = data.memoryId ? await kv.get<Memory>(KV.memories, data.memoryId) : null;
      try {
        return await withKeyedLock(
          "lifecycle:project:" +
            (owner?.project ??
              (pending && !pending.result ? pending.plan.project : undefined) ??
              (await ownerProject(kv, session, data.observationIds)) ??
              (memory ? memory.project || "global" : data.project ?? "")),
          () =>
            lifecycleLocks(session ? [session] : [], data.memoryId, false, async () => {
              const receipt = pending;
              if (!data.dryRun && receipt && (data.requestId || !receipt.result)) {
                if (request !== receipt.input) return reject("request_conflict");
                if (receipt.result) {
                  through = receipt.through;
                  return receipt.result;
                }
                if (receipt.repairedHash) return repair(kv, data, receipt.plan, op, request, receipt);
                return commit(receipt);
              }
              const plan = await preview(kv, data);
              if (!plan.whole && !plan.targets.length && !data.dryRun && !data.fingerprint && !data.repairEmpty) {
                const result = { success: true as const, deleted: 0, notFound: plan.missing, failed: 0, cleanupFailed: 0 };
                if (data.requestId) await kv.set<Receipt>(KV.lifecycle, op, {
                  input: request, plan, guard: mode(), at: new Date().toISOString(), result,
                });
                return result;
              }
              const count = (kind: Target["kind"]) => plan.targets.filter((t) => t.kind === kind).length;
              if (data.dryRun)
                return {
                  success: true,
                  fingerprint: plan.fingerprint,
                  counts: {
                    memories: count("memory"),
                    sessions: count("session"),
                    observations: count("observation"),
                    summaries: count("summary"),
                  },
                  deleted: plan.targets.length,
                  notFound: plan.missing,
                };
              if (data.fingerprint !== undefined && data.fingerprint !== plan.fingerprint)
                return reject("stale_plan");
              if (data.repairEmpty) return repair(kv, data, plan, op, request);
              return commit({
                ...(!data.requestId && { attempt: randomUUID() }),
                input: request,
                plan,
                guard: mode(),
                at: new Date().toISOString(),
              });
            }),
        );
      } finally {
        // A capture takes its own lock before obs. Cancel only after releasing obs.
        if (through !== undefined) await cancelForgottenCaptures(kv, session, through);
      }
    } catch (err) {
      return reject(err instanceof Error ? err.message : "forget_failed");
    }
  });
}
