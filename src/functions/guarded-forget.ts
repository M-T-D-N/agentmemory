import { type IIIClient } from "iii-sdk";
import { getEnvVar } from "../config.js";
import {
  captureEventScope,
  clearTurnPages,
  isCaptureKey,
  markCaptureEventDeleted,
  type CompletedEvent,
} from "../capture/event-record.js";
import { KV } from "../state/schema.js";
import type { StateKV } from "../state/kv.js";
import type { Session, CompressedObservation, Memory } from "../types.js";
import { withKeyedLock } from "../state/keyed-mutex.js";
import { removeSessionFromProjectIndex } from "../state/session-index.js";
import { indexObservationSession, shardFor, unindexObservationSession } from "../state/obs-index.js";
import { scrubRecord } from "./privacy.js";
import { recordAudit } from "./audit.js";
import { deleteFacetsForTargets } from "./facets.js";
import { forgetInSession } from "./session-title.js";
import { getSearchIndex, vectorIndexRemove, flushIndexSave, indexRecords } from "./search.js";
import { address, blocked, digest, lifecycle, lifecycleLocks, eventAddresses } from "./lifecycle.js";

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
};
type Plan = {
  project: string;
  session: string;
  fingerprint: string;
  targets: Target[];
  missing: string[];
  whole: boolean;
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
  if (whole) {
    const summary = await kv.get(KV.summaries, session);
    if (summary) targets.push({ kind: "summary", id: session, hash: digest(summary) });
    if (owner) targets.push({ kind: "session", id: session, hash: digest(owner) });
    else missing.push(session);
  }
  const fingerprint = digest([
    project,
    session,
    owner,
    whole,
    targets,
    missing,
    input.repairEmpty ?? false,
    input.replacement ?? null,
  ]);
  return { project, session, whole, targets, missing, fingerprint };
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
async function commitForget(kv: StateKV, sdk: IIIClient, op: string, receipt: Receipt) {
  const { project, session, targets, whole, fingerprint, missing } = receipt.plan;
  const bucket = KV.observations(session);
  const scope = (kind: Target["kind"]) =>
    kind === "memory"
      ? KV.memories
      : kind === "session"
        ? KV.sessions
        : kind === "summary"
          ? KV.summaries
          : bucket;
  for (const t of targets) {
    const row = await kv.get(scope(t.kind), t.id);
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
    const old = await kv.get<{ op: string }>(KV.lifecycle, k);
    if (old && old.op !== op) return reject("decision_conflict");
  }
  await kv.set(KV.lifecycle, "active", true);
  await kv.set(KV.lifecycle, op, receipt);
  const decision = { project, session, op, generation: fingerprint };
  for (const k of markers) await kv.set(KV.lifecycle, k, decision);
  const { decrementImageRef } = await import("./image-refs.js");
  for (const t of targets) {
    if (t.kind === "observation") {
      if (!whole) await (await forgetInSession(kv, session, t.id)).remove();
      await markCaptureEventDeleted(kv, { id: t.id, sessionId: session, captureKey: t.key });
      await clearTurnPages(kv, session, t.id);
    }
    await kv.delete(scope(t.kind), t.id);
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
      await deleteFacetsForTargets(kv, [t.id], {
        targetTypes: t.kind === "memory" ? ["memory"] : ["memory", "observation"],
      });
      for (const image of t.images ?? [])
        await decrementImageRef(
          kv,
          sdk,
          image,
          t.id,
          "release:" + digest([op, fingerprint, t.kind, t.id, image]),
        );
    }
  }
  await flushIndexSave();
  if (targets.length)
    await recordAudit(
      kv,
      "forget",
      "mem::forget",
      targets.map((t) => t.id),
      { operationId: op },
      undefined,
      undefined,
      { id: "aud_" + digest([op, fingerprint]), timestamp: receipt.at },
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
      if (
        data.project === undefined &&
        !mode() &&
        !data.dryRun &&
        !data.fingerprint &&
        !data.repairEmpty &&
        !data.requestId
      )
        return legacy(data);
      const session = data.sessionId ?? "";
      const owner = session ? await kv.get<Session>(KV.sessions, session) : null;
      const memory = data.memoryId ? await kv.get<Memory>(KV.memories, data.memoryId) : null;
      return await withKeyedLock(
        "lifecycle:project:" +
          (owner?.project ??
            (await ownerProject(kv, session, data.observationIds)) ??
            (memory ? memory.project || "global" : data.project ?? "")),
        () =>
          lifecycleLocks(session ? [session] : [], data.memoryId, false, async () => {
            const request = digest(data);
            const op = "forget:" + digest(data.requestId ?? request);
            const receipt = await kv.get<Receipt>(KV.lifecycle, op);
            if (!data.dryRun && receipt && (data.requestId || !receipt.result)) {
              if (request !== receipt.input) return reject("request_conflict");
              if (receipt.result) return receipt.result;
              if (receipt.repairedHash) return repair(kv, data, receipt.plan, op, request, receipt);
              return commitForget(kv, sdk, op, receipt);
            }
            const plan = await preview(kv, data);
            if (!plan.targets.length && !data.dryRun && !data.fingerprint && !data.repairEmpty) {
              return { success: true, deleted: 0, notFound: plan.missing, failed: 0, cleanupFailed: 0 };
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
            return commitForget(kv, sdk, op, {
              input: request,
              plan,
              guard: mode(),
              at: new Date().toISOString(),
            });
          }),
      );
    } catch (err) {
      return reject(err instanceof Error ? err.message : "forget_failed");
    }
  });
}
