import type { IIIClient } from "iii-sdk";
import { createHash } from "node:crypto";
import { ensureGraphOwner, graphGrantPending, graphInputsHeld, recoveryReceiptKey } from "./graph-resume.js";
import { hasModelCoverage } from "./graph-extraction.js";
import { summaryCovers, summaryObservations } from "./summary-state.js";
import { getGraphGeneration, pinGraphState } from "../state/graph-generation.js";
import { markCaptureEventDeleted } from "../capture/event-record.js";
import type {
  Session,
  GraphCoverage,
  CompressedObservation,
  RawObservation,
  SessionSummary,
  Memory,
} from "../types.js";
import { KV } from "../state/schema.js";
import { StateKV, collectAll } from "../state/kv.js";
import { withKeyedLock, withKeyedLocks } from "../state/keyed-mutex.js";
import { deleteMemoryUnderLock } from "../state/memory-utils.js";
import { removeSessionFromProjectIndex } from "../state/session-index.js";
import { unindexObservationSession } from "../state/obs-index.js";
import { isConsolidationEnabled, isGraphExtractionEnabled, isGraphYieldEnabled } from "../config.js";
import { recordAudit } from "./audit.js";
import { deleteAccessLog } from "./access-tracker.js";
import { deleteFacetsForTargets } from "./facets.js";
import { getSearchIndex, vectorIndexRemove, flushIndexSave } from "./search.js";
import { logger } from "../logger.js";

interface EvictionConfig {
  staleSessionDays: number;
  lowImportanceMaxDays: number;
  lowImportanceThreshold: number;
  maxObservationsPerProject: number;
}

const MS_PER_DAY = 24 * 60 * 60 * 1000;

const DEFAULTS: EvictionConfig = {
  staleSessionDays: 30,
  lowImportanceMaxDays: 90,
  lowImportanceThreshold: 3,
  maxObservationsPerProject: 10_000,
};

interface EvictionStats {
  staleSessions: number;
  lowImportanceObs: number;
  capEvictions: number;
  expiredMemories: number;
  nonLatestMemories: number;
  dryRun: boolean;
}

type RecoveryReceipt = { revision: string; admitted: boolean; generation?: string | null; owner?: string; graphOnly?: boolean };

// Retiring a grant can remove the last session listing its observations.
// Record only identities and hashes, never the content of a retired row.
type RetentionReceipt = {
  id: string; project: string; owner: string; generation: string | null;
  rows: [string, string][];
};
const retentionPrefix = "evict-cleanup:";
const retentionKey = (id: string) => retentionPrefix + createHash("sha256").update(id).digest("hex");

function isValidRecoveryResult(result: unknown): boolean {
  if (!result || typeof result !== "object") return false;
  if (!("success" in result)) return true;
  return (result as { success?: unknown }).success !== false;
}

function isCompressedObservation(
  observation: CompressedObservation | RawObservation,
): observation is CompressedObservation {
  return (
    "title" in observation &&
    typeof observation.title === "string" &&
    observation.title.length > 0
  );
}

// Recovery can assign a title and admit the first graph grant. Check a
// previously established graph identity separately from session activity.
function sessionRevision({
  title: _title, titleAt: _titleAt, agentTitleAt: _agentTitleAt, fallbackTitle: _fallbackTitle,
  graphInstanceId: _instance, ...rest
}: Session): string {
  return JSON.stringify(rest);
}

async function recoverStaleSession(
  sdk: IIIClient,
  sessionId: string,
  graphInstanceId?: string,
  skipGraph = false,
  requireGrant = false,
): Promise<boolean | "graphOnly"> {
  try {
    const result = await sdk.trigger({
      function_id: "event::session::stopped",
      // Suppress the per-session consolidation fan-out: eviction runs a
      // single corpus-wide consolidation pass after all recoveries instead.
      payload: { sessionId, skipConsolidation: true, ...(graphInstanceId && { graphInstanceId }),
        ...(skipGraph && { skipGraph }), ...(requireGrant && { requireGrant }) },
    });
    if (graphInstanceId && (result as { error?: string } | null)?.error === "no_provider") return "graphOnly";
    if (!isValidRecoveryResult(result)) {
      logger.warn("Stale session recovery failed", {
        sessionId,
        result,
      });
      return false;
    }
    return true;
  } catch (err) {
    logger.warn("Stale session recovery failed", {
      sessionId,
      error: err instanceof Error ? err.message : String(err),
    });
    return false;
  }
}

async function runRecoveredSessionConsolidation(sdk: IIIClient): Promise<void> {
  // Same gate as the session-stop path: keyless installs must not fire
  // no-op LLM consolidation from an eviction sweep either.
  if (!isConsolidationEnabled()) return;
  try {
    await sdk.trigger({
      function_id: "mem::consolidate-pipeline",
      payload: { tier: "all", force: true },
    });
    // One crystallization pass for the batch (the per-session fan-out was
    // suppressed with skipConsolidation), keeping recovered sessions
    // consistent with normally-stopped ones without the N-fold amplification.
    await sdk.trigger({
      function_id: "mem::auto-crystallize",
      payload: { olderThanDays: 0 },
    });
  } catch (err) {
    logger.warn("Recovered session consolidation failed", {
      error: err instanceof Error ? err.message : String(err),
    });
  }
}

export function registerEvictFunction(sdk: IIIClient, kv: StateKV, graphProvider?: { name: string }): void {
  const extractionEnabled = isGraphExtractionEnabled() && !graphProvider?.name.includes("noop");
  const cooperative = extractionEnabled && isGraphYieldEnabled();
  sdk.registerFunction("mem::evict", 
    async (data: { dryRun?: boolean }): Promise<EvictionStats> => {
      const dryRun = data?.dryRun ?? false;
      const { releaseImageRef } = await import("./image-refs.js");
      let indexCleaned = false;
      // A failed stop may have written the summary but not yet queued a
      // grant. Keep its inputs intact for the receipt's next admission.
      const protectedSessions = new Set<string>();
      const retired = new Map<string, RetentionReceipt>();
      // Paused recovery may contribute to a cap only while the *counted*
      // sessions are still the drained inputs, regardless of which row ranks first.
      const paused = new Map<string, {
        owner: string; generation: string | null; revision: string; rows: Map<string, string>; expired?: true;
      }>();
      const version = (row: unknown) => createHash("sha256").update(JSON.stringify(row)).digest("hex");
      const retentionRows = async (id: string) => {
        const read = () => kv.list<CompressedObservation | RawObservation>(KV.observations(id));
        try { return await read(); }
        catch (error) {
          // Retry one transient scan failure without trusting cached rows.
          if (!paused.get(id)?.expired) throw error;
          return read();
        }
      };
      // Match reservation order. No provider or summary call under these locks.
      const withDeletionLock = <T>(id: string, remove: () => Promise<T>) =>
        withKeyedLock("graph:admission", () => withKeyedLock(`obs:${id}`, remove));
      const withVerifiedInputs = <T>(ids: string[], selected: string[], run: () => Promise<T>) =>
        withKeyedLock("graph:admission", () => withKeyedLocks(
          [...ids, ...selected].map(id => `obs:${id}`), () => withKeyedLock("graph:persist", async () => {
            try {
              const generation = await getGraphGeneration(kv);
              for (const id of ids) {
                const proof = paused.get(id);
                const owner = await kv.get<Session>(KV.sessions, id);
                if (!proof) {
                  // Admission may have happened while collecting a different
                  // session. Revalidate contributors, not just the victims.
                  if (!owner || await graphInputsHeld(kv, owner)) return null;
                  continue;
                }
                // Expiring the session retires its owner, not the generation
                // check on the observations still contributing to this sweep.
                if (proof.generation !== generation) return null;
                // Expiry in this sweep retired the grant and removed the owner.
                // Still verify every input and reject a reused session ID.
                if (proof.expired) {
                  if (owner !== null || (await kv.get<RetentionReceipt>(KV.graphControl, retentionKey(id)))?.owner !== proof.owner) return null;
                } else if (!owner || owner.graphInstanceId !== proof.owner ||
                    sessionRevision(owner) !== proof.revision || await graphGrantPending(kv, owner)) return null;
                const rows = await retentionRows(id);
                if (rows.length !== proof.rows.size || rows.some(row => proof.rows.get(row.id) !== version(row))) return null;
              }
            } catch (error) {
              logger.warn("Paused retention check failed", { error: String(error) });
              return null;
            }
            return run();
          }),
        ));
      const removeLocked = async (
        sessionId: string,
        selected: CompressedObservation,
        eligible: (current: CompressedObservation) => boolean,
      ) => {
        const current = await kv.get<CompressedObservation>(KV.observations(sessionId), selected.id);
        if (!current) return undefined;
        if (!eligible(current)) return null;
        if (cooperative || tracked.has(sessionId)) {
          const session = await kv.get<Session>(KV.sessions, sessionId);
          if (session && await graphInputsHeld(kv, session)) {
            protectedSessions.add(sessionId);
            return null;
          }
        }
        await markCaptureEventDeleted(kv, current);
        try {
          await kv.delete(KV.observations(sessionId), selected.id);
        } catch (error) {
          // A lost acknowledgement must not spend this cap slot twice.
          if (await kv.get(KV.observations(sessionId), selected.id) !== null) throw error;
        }
        getSearchIndex().remove(selected.id);
        vectorIndexRemove(selected.id);
        indexCleaned = true;
        paused.get(sessionId)?.rows.delete(selected.id);
        return current;
      };

      const configOverride = await kv
        .get<Partial<EvictionConfig>>(KV.config, "eviction")
        .catch(() => null);
      const cfg = { ...DEFAULTS, ...configOverride };

      const now = Date.now();
      const stats: EvictionStats = {
        staleSessions: 0,
        lowImportanceObs: 0,
        capEvictions: 0,
        expiredMemories: 0,
        nonLatestMemories: 0,
        dryRun,
      };

      let recoveredStaleSessions = 0;
      const sessions = await kv.list<Session>(KV.sessions).catch(() => []);
      const retention: (Session | Pick<Session,"id" | "project">)[] = [...sessions];
      const liveIds = new Set(sessions.map(s => s.id));
      const keys = await kv.listKeys?.(KV.graphControl).catch(() => []) ?? [];
      for (const key of keys) {
        if (!key.startsWith(retentionPrefix)) continue;
        const pending = await kv.get<RetentionReceipt>(KV.graphControl, key).catch(() => null);
        if (!pending?.id || key !== retentionKey(pending.id) || liveIds.has(pending.id)) continue;
        retired.set(pending.id, pending);
        paused.set(pending.id, {owner: pending.owner, generation: pending.generation, revision: "",
          expired: true, rows: new Map(pending.rows)});
        retention.push({id: pending.id, project: pending.project});
      }
      const tracked = new Set(sessions.filter(s => s.graphInstanceId).map(s => s.id));
      const summaries = await kv
        .list<SessionSummary>(KV.summaries)
        .catch(() => []);
      const summaryBySession = new Map(summaries.map((s) => [s.sessionId, s]));

      for (const session of sessions) {
        if (!session.startedAt) continue;
        const age = now - new Date(session.startedAt).getTime();
        const staleDays = cfg.staleSessionDays * MS_PER_DAY;
        if (age > staleDays) {
          const summary = summaryBySession.get(session.id);
          const summarized = !!summary;
          const key = recoveryReceiptKey(session.id);
          // A successful stop may publish its summary well before extraction
          // finishes. Only a receipt for this exact recovery can resume deletion.
          let receipt: RecoveryReceipt | null = null;
          let generation: string | null | undefined;
          if (session.graphInstanceId) {
            try {
              generation = await getGraphGeneration(kv);
              receipt = await kv.get<RecoveryReceipt>(KV.graphControl, key);
              if (receipt?.owner && receipt.owner !== session.graphInstanceId) receipt = null;
              // Only the exact drained revision can expire without a model.
              // A reset invalidates the admission even if no grant is queued.
              if (!extractionEnabled && receipt && (!receipt.admitted || receipt.generation !== generation)) {
                protectedSessions.add(session.id);
                continue;
              }
              if (receipt && receipt.generation !== generation) {
                receipt = cooperative ? { ...receipt, admitted: false } : null;
              }
              // A normal stop can have a pending grant and an old timestamp.
              // Without a recovery receipt it still uses live grant accounting.
              if (summarized && !receipt) continue;
              if ((dryRun || !cooperative) && await graphGrantPending(kv, session)) {
                protectedSessions.add(session.id);
                continue;
              }
              // A matching admitted recovery with no grant left can finish
              // retention even when the worker restarted without a model.
            } catch (error) {
              protectedSessions.add(session.id);
              logger.warn("Stale recovery read failed", { sessionId: session.id, error: String(error) });
              continue;
            }
          }
          const durable = cooperative || !!receipt;
          const requireGrant = !!receipt && !receipt.admitted;
          if (summarized && !receipt) continue;
          if (dryRun && !durable) {
            stats.staleSessions++;
          } else {
            const observations = await kv
              .list<CompressedObservation | RawObservation>(
                KV.observations(session.id),
              )
              .catch((err) => {
                logger.warn("Stale session observation scan failed", {
                  sessionId: session.id,
                  error: err instanceof Error ? err.message : String(err),
                });
                return null;
              });
            if (!observations) {
              if (durable) protectedSessions.add(session.id);
              continue;
            }

            const revision = sessionRevision(session);
            let instance = session.graphInstanceId;
            const observationsRevision = JSON.stringify(observations);
            const fingerprint = () => createHash("sha256").update(JSON.stringify([instance, revision]))
              .update(observationsRevision).digest("hex");
            // A graph-only receipt never certifies the summary. An empty
            // session needs neither graph input nor a replacement summary.
            const emptyRecovery = observations.length === 0 && !!receipt?.graphOnly;
            const changed = !emptyRecovery && !!receipt && receipt.revision !== fingerprint();
            if (!extractionEnabled && receipt?.graphOnly && receipt.admitted && !emptyRecovery &&
                session.graphInstanceId && generation !== undefined) {
              // Include the initial exact receipt as well as subsequent partial sweeps.
              paused.set(session.id, {owner: session.graphInstanceId, generation, revision,
                rows: new Map(observations.map(row => [row.id, version(row)]))});
            }
            if (receipt && changed) {
              if (!extractionEnabled) {
                // A previous cap or age sweep can shrink a drained batch.
                // Coverage only permits ordinary pruning, never session expiry.
                const coverage = receipt.graphOnly
                  ? await kv.get<GraphCoverage>(KV.graphCoverage, session.id).catch(() => null)
                  : null;
                if (!paused.has(session.id) || coverage?.sessionId !== session.id || !observations.every(row =>
                  isCompressedObservation(row) && hasModelCoverage(coverage, row))) protectedSessions.add(session.id);
                continue;
              }
              if (summarized && receipt.admitted && !receipt.graphOnly) continue;
              // A changed input invalidates the old deletion authority. Retry
              // unfinished admission against the new revision under protection.
              if (!receipt.admitted) protectedSessions.add(session.id);
              receipt = null;
            }
            let recovered = false;
            let graphOnly = false;
            const hasCompressedObservations = observations.some(
              isCompressedObservation,
            );
            if (dryRun) {
              // A drained, admitted recovery needs no further extraction.
              // Preview its observation deletions just like the real sweep.
              if (hasCompressedObservations && !((summarized || receipt?.graphOnly) && receipt?.admitted)) {
                protectedSessions.add(session.id);
                // A reset invalidates admission even if the summary still
                // covers every row. A live sweep must requeue before deletion.
                continue;
              }
              if (changed) continue;
              // Summarize accepts a covering fingerprint even with no provider.
              // Check that same read-only path without invoking the provider.
              if (receipt?.graphOnly && !emptyRecovery && (!summary || !hasCompressedObservations ||
                  !summaryCovers(session, summaryObservations(observations.filter(isCompressedObservation)), summary))) continue;
              if (hasCompressedObservations || observations.length === 0) stats.staleSessions++;
              continue;
            }
            if (hasCompressedObservations) {
              if (durable) protectedSessions.add(session.id);
              if (summarized && receipt?.admitted && !receipt.graphOnly) {
                recovered = true;
              } else {
                if (durable) {
                  // Prepare before summarizing. A failed admission can then be
                  // retried even after a restart with a now-current summary.
                  const prepared = await withKeyedLock(`obs:${session.id}`, async () => {
                    const live = await kv.get<Session>(KV.sessions, session.id);
                    if (!live || sessionRevision(live) !== revision || live.graphInstanceId !== instance) return false;
                    instance = await ensureGraphOwner(kv, live);
                    generation = await getGraphGeneration(kv);
                    if (receipt && receipt.generation !== generation) {
                      if (!extractionEnabled) return false;
                      receipt = null;
                    }
                    if (!receipt?.graphOnly || !receipt.admitted) {
                      await kv.set(KV.graphControl, key, { revision: fingerprint(), admitted: false, owner: instance, generation });
                    }
                    return true;
                  }).catch(error => {
                    logger.warn("Stale recovery preparation failed", { sessionId: session.id, error: String(error) });
                    return false;
                  });
                  if (!prepared) continue;
                }
                const outcome = await recoverStaleSession(sdk, session.id, durable ? instance : undefined,
                  receipt?.admitted && receipt.graphOnly, requireGrant);
                if (!outcome) continue;
                graphOnly = outcome === "graphOnly";
                recovered = outcome === true;
                if (recovered) recoveredStaleSessions++;
              }
            } else if (observations.length > 0) {
              logger.warn("Stale session has no compressed observations", {
                sessionId: session.id,
              });
              continue;
            }

            try {
              const removed = await withDeletionLock(session.id, async () => {
                const current = await kv.get<Session>(KV.sessions, session.id);
                if (!current || sessionRevision(current) !== revision) return false;
                if (instance !== current.graphInstanceId && (!recovered || instance !== undefined)) return false;
                const currentObservations = await kv.list(KV.observations(session.id));
                if (JSON.stringify(currentObservations) !== observationsRevision) return false;
                const remove = async () => {
                  const graph = cooperative || current.graphInstanceId ? await pinGraphState(kv) : kv;
                  if (durable && (recovered || graphOnly) && generation !== await getGraphGeneration(kv)) return false;
                  const pending = await graphGrantPending(graph, current);
                  if (pending || graphOnly || changed) {
                    if (durable && (recovered || graphOnly) && (!summarized || !receipt?.admitted || !!receipt.graphOnly !== graphOnly)) {
                      await kv.set(KV.graphControl, key, { revision: fingerprint(), admitted: true, generation,
                        owner: instance, ...(graphOnly && { graphOnly }) });
                    }
                    // Keep an unsummarized session for a future provider, but
                    // allow normal retention after its graph work has drained.
                    if (graphOnly && !pending) protectedSessions.delete(session.id);
                    return false;
                  }
                  // An owner can outlive a previous worker's yield setting.
                  const cleanup: RetentionReceipt | undefined = current.graphInstanceId &&
                    generation !== undefined && observations.length ? {
                      id: session.id, project: session.project || "unknown", owner: current.graphInstanceId,
                      generation, rows: observations.map(row => [row.id, version(row)]),
                    } : undefined;
                  if (cleanup) await kv.set(KV.graphControl, retentionKey(session.id), cleanup);
                  await kv.delete(KV.summaryRepairs, session.id);
                  await graph.delete(KV.graphCoverage, session.id);
                  try {
                    await kv.delete(KV.sessions, session.id);
                  } catch (error) {
                    if (await kv.get(KV.sessions, session.id) !== null) throw error;
                  }
                  if (cleanup) {
                    retired.set(session.id, cleanup);
                    paused.set(session.id, {owner: cleanup.owner, generation: cleanup.generation, revision,
                      expired: true, rows: new Map(cleanup.rows)});
                  }
                  if (durable && (recovered || receipt)) await kv.delete(KV.graphControl, key).catch(() => {});
                  return true;
                };
                return cooperative || current.graphInstanceId ? withKeyedLock("graph:persist", remove) : remove();
              });
              if (!removed) continue;
              protectedSessions.delete(session.id);
              stats.staleSessions++;
            } catch (err) {
              logger.warn("Eviction delete failed", {
                resource: "session",
                id: session.id,
                error: err instanceof Error ? err.message : String(err),
              });
              continue;
            }
            for (const o of observations) {
              await unindexObservationSession(kv, o.id).catch(() => {});
            }
            await removeSessionFromProjectIndex(
              kv,
              session.project,
              session.id,
            ).catch(() => {});
            await recordAudit(kv, "delete", "mem::evict", [session.id], {
              resource: "session",
              reason: recovered
                ? "stale_session_recovered_then_evicted"
                : "stale_session_without_summary",
              dryRun,
            });
          }
        }
      }

      if (!dryRun && recoveredStaleSessions > 0) {
        await runRecoveredSessionConsolidation(sdk);
      }

      // Use the same observation locks for both retention policies. With a
      // paused contributor the batch has one snapshot, including in previews.
      const pruneRows = async (
        rows: CompressedObservation[], counted: string[], limit: number,
        kind: "lowImportanceObs" | "capEvictions",
        eligible: (current: CompressedObservation, selected: CompressedObservation) => boolean,
      ) => {
        const cap = kind === "capEvictions";
        const discarded = new Set<string>();
        const deferred: CompressedObservation[] = [];
        const finish = async (row: CompressedObservation) => {
          await unindexObservationSession(kv, row.id).catch(() => {});
          if (row.imageData) await releaseImageRef(kv, sdk, row.id, row.imageData);
          if (row.imageRef && row.imageRef !== row.imageData) await releaseImageRef(kv, sdk, row.id, row.imageRef);
          await recordAudit(kv, "delete", "mem::evict", [row.id], {
            resource: "observation", sessionId: row.sessionId, dryRun,
            reason: cap ? "project_observation_cap" : "low_importance_old_observation",
          });
        };
        // A grant can arrive after ranking. Do not spend a protected slot
        // on a higher-ranked observation from another session.
        const shortlist = rows.slice(0, limit);
        const run = async () => {
          let remaining = limit;
          for (const row of shortlist) {
            if (remaining <= 0) break;
            if (protectedSessions.has(row.sessionId)) continue;
            if (dryRun) {
              discarded.add(row.id);
              stats[kind]++;
              remaining--;
              continue;
            }
            const remove = () => removeLocked(row.sessionId, row, current => eligible(current, row));
            let removed: CompressedObservation | null | undefined;
            try {
              removed = counted.length ? await remove() : await withDeletionLock(row.sessionId, remove);
            } catch (error) {
              logger.warn("Eviction delete failed", { resource: "observation", sessionId: row.sessionId,
                id: row.id, error: String(error) });
              for (const id of counted) protectedSessions.add(id);
              if (cap) break;
              continue;
            }
            if (removed === null) {
              // Do not evict a higher-ranked row after the order changed.
              for (const id of counted) protectedSessions.add(id);
              if (cap) break;
              continue;
            }
            discarded.add(row.id);
            remaining--; // Already absent also satisfies the cap.
            if (!removed) continue;
            stats[kind]++;
            if (counted.length) deferred.push(removed);
            else await finish(removed);
          }
        };
        if (shortlist.length && counted.length) {
          const checked = await withVerifiedInputs(counted, shortlist.map(row => row.sessionId), run);
          if (checked === null) for (const id of counted) protectedSessions.add(id);
          // Preserve cleanup for every confirmed removal if one audit fails.
          const failures: unknown[] = [];
          for (const row of deferred) {
            try { await finish(row); } catch (error) { failures.push(error); }
          }
          if (failures.length) throw failures[0];
        } else await run();
        return discarded;
      };

      const projectObs = new Map<string, CompressedObservation[]>();
      const retentionGeneration = retired.size ? await getGraphGeneration(kv).catch(() => undefined) : undefined;
      const oldAndLow = (o: CompressedObservation) => Boolean(o.title && o.timestamp) &&
        now - new Date(o.timestamp).getTime() > cfg.lowImportanceMaxDays * MS_PER_DAY &&
        (o.importance ?? 5) < cfg.lowImportanceThreshold;
      for (const session of retention) {
        // Exclude all outstanding grants from both the count and the victim
        // list, including ordinary stops and stale receipts after new activity.
        if (protectedSessions.has(session.id)) continue;
        const proof = paused.get(session.id);
        if (proof?.expired && proof.generation !== retentionGeneration) {
          // A reset permanently retires this proof. A failed read must keep
          // the receipt for retry. Neither can contribute to a live cap.
          if (retentionGeneration === undefined) protectedSessions.add(session.id);
          continue;
        }
        if (!retired.has(session.id) && "graphInstanceId" in session && await graphInputsHeld(kv, session).catch(() => true)) continue;
        const obs = await retentionRows(session.id).catch(() => null);
        if (!obs) {
          protectedSessions.add(session.id);
          continue;
        }
        if (proof?.expired && !liveIds.has(session.id)) {
          // A prior sweep may have committed some removals before failing.
          // Only a subset of the exact original inputs can resume cleanup.
          if (obs.some(row => proof.rows.get(row.id) !== version(row))) {
            protectedSessions.add(session.id);
            continue;
          }
          proof.rows = new Map(obs.map(row => [row.id, version(row)]));
        }
        const compressed = obs.filter((o): o is CompressedObservation =>
          isCompressedObservation(o) && o.sessionId === session.id);
        const low = compressed.filter(oldAndLow);
        const discarded = await pruneRows(low, paused.has(session.id) ? [session.id] : [], low.length,
          "lowImportanceObs", oldAndLow);
        if (protectedSessions.has(session.id)) continue;
        const project = session.project || "unknown";
        const existing = projectObs.get(project) || [];
        existing.push(...compressed.filter(o => !discarded.has(o.id)));
        projectObs.set(project, existing);
      }

      for (const [, obs] of projectObs) {
        if (obs.length > cfg.maxObservationsPerProject) {
          const sorted = obs.sort(
            (a, b) => (a.importance ?? 5) - (b.importance ?? 5),
          );
          const counted = [...new Set(obs.map(row => row.sessionId).filter(id => cooperative || tracked.has(id) || paused.has(id)))];
          await pruneRows(sorted, counted, obs.length - cfg.maxObservationsPerProject,
            "capEvictions", (current, selected) => JSON.stringify(current) === JSON.stringify(selected));
        }
      }

      if (!dryRun) for (const [id, receipt] of retired) {
        if (protectedSessions.has(id)) continue;
        await withDeletionLock(id, async () => {
          if (await kv.get(KV.sessions, id) !== null) return;
          const key = retentionKey(id);
          const current = await kv.get<RetentionReceipt>(KV.graphControl, key);
          if (current?.owner === receipt.owner && current.generation === receipt.generation)
            await kv.delete(KV.graphControl, key);
        }).catch(error => logger.warn("Observation cleanup acknowledgement failed", {id, error: String(error)}));
      }

      const memories = await collectAll<Memory>(kv, KV.memories).catch(() => []);
      const evictedMemIds = new Set<string>();
      const deletedMemIds = new Set<string>();
      try {
        for (const mem of memories) {
          if (mem.forgetAfter) {
            const expiry = new Date(mem.forgetAfter).getTime();
            if (now > expiry) {
              if (dryRun) {
                stats.expiredMemories++;
                evictedMemIds.add(mem.id);
              } else {
                let deleted: Memory | null;
                try {
                  deleted = await deleteMemoryUnderLock<Memory>(kv, KV.memories, mem.id);
                  if (!deleted) continue;
                  deletedMemIds.add(mem.id);
                  stats.expiredMemories++;
                  evictedMemIds.add(mem.id);
                } catch (err) {
                  logger.warn("Eviction delete failed", {
                    resource: "memory",
                    id: mem.id,
                    reason: "expired_memory",
                    error: err instanceof Error ? err.message : String(err),
                  });
                  continue;
                }
                getSearchIndex().remove(mem.id);
                vectorIndexRemove(mem.id);
                indexCleaned = true;
                if (deleted.imageRef) await releaseImageRef(kv, sdk, mem.id, deleted.imageRef);
                await recordAudit(kv, "delete", "mem::evict", [mem.id], {
                  resource: "memory",
                  reason: "expired_memory",
                  dryRun,
                });
                await deleteAccessLog(kv, mem.id);
              }
            }
          }

          if (
            !evictedMemIds.has(mem.id) &&
            mem.isLatest === false &&
            mem.createdAt
          ) {
            const age = now - new Date(mem.createdAt).getTime();
            if (age > cfg.lowImportanceMaxDays * MS_PER_DAY) {
              if (dryRun) {
                stats.nonLatestMemories++;
              } else {
                let deleted: Memory | null;
                try {
                  deleted = await deleteMemoryUnderLock<Memory>(kv, KV.memories, mem.id);
                  if (!deleted) continue;
                  deletedMemIds.add(mem.id);
                  stats.nonLatestMemories++;
                } catch (err) {
                  logger.warn("Eviction delete failed", {
                    resource: "memory",
                    id: mem.id,
                    reason: "old_non_latest_memory",
                    error: err instanceof Error ? err.message : String(err),
                  });
                  continue;
                }
                getSearchIndex().remove(mem.id);
                vectorIndexRemove(mem.id);
                indexCleaned = true;
                if (deleted.imageRef) await releaseImageRef(kv, sdk, mem.id, deleted.imageRef);
                await recordAudit(kv, "delete", "mem::evict", [mem.id], {
                  resource: "memory",
                  reason: "old_non_latest_memory",
                  dryRun,
                });
                await deleteAccessLog(kv, mem.id);
              }
            }
          }
        }
      } finally {
        await deleteFacetsForTargets(kv, deletedMemIds);
        if (indexCleaned) await flushIndexSave();
      }

      logger.info("Eviction complete", { stats });
      return stats;
    },
  );
}
