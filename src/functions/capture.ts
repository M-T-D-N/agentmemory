import { randomBytes } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { IIIClient } from "iii-sdk";
import type { CompressedObservation, HookPayload, Session } from "../types.js";
import { KV, generateId } from "../state/schema.js";
import type { StateKV } from "../state/kv.js";
import { withKeyedLock, withKeyedLocks } from "../state/keyed-mutex.js";
import { codexTurnsEnabled, getEnvVar, getStateBackend } from "../config.js";
import { logger } from "../logger.js";
import { captureKey, codexHost, codexEvent, isValidEventId, legacyPromptEventId } from "../capture/event-id.js";
import {
  guardedRecovery, cancelCapture, drainDeletedTurnPages, inboxScopes, wasForgotten, type ForgetFence,
  EVENT_SHARD_CHARS,
  EVENT_SHARDS,
  captureEventScope as eventScope,
  type CompletedEvent,
} from "../capture/event-record.js";
import { CaptureVectors } from "../capture/vector-receipts.js";
import { getEmbeddingProvider, getVectorIndex, repairRetainedIndex } from "./search.js";
import { readTurnText, sourcePromptCut, TURN_TEXT_LIMIT, validTurnText } from "./observation-source.js";
import { restoreIndexEntries } from "./observe.js";
import { SESSION_OWNER_ERROR, sessionOwnerConflict } from "./session-owner.js";
import { claimBackfillPrompt, isBackfillPrompt, prunePromptLedgers, sameSubmittedPrompt } from "../capture/prompt-ledger.js";
import { scrubImportText, scrubRecord, stripPrivateData } from "./privacy.js";
import { runtimeConfigPath } from "../cli/engine-launch.js";
import { captureDurableAfterMs, engineStateConfigPaths } from "../cli/engine-config.js";
import {
  drainSpool,
  endpointSpoolDir,
  reconcileSent,
  spoolDir,
  spoolHasRecords,
  spoolReadDirs,
  spoolPolicy,
  spoolSummary,
  type DrainResult,
  type Delivery,
  type SentMark,
  type SpoolRecord,
  type SpoolSummary,
} from "../capture/spool.js";

export type InboxState = "pending" | "retrying" | "dead";

export interface InboxRecord {
  recovery?: true;
  codexTurn?: true;
  payloadBytes?: number;
  capacityBlocked?: boolean;
  capacityOwner?: string;
  key: string;
  eventId: string;
  eventSource: "client" | "server";
  sessionId: string;
  project: string;
  hookType: string;
  observationId: string;
  status: InboxState;
  attempts: number;
  acceptedAt: string;
  updatedAt: string;
  nextAttemptAt?: string;
  deadAt?: string;
  lastError?: string;
  payload: HookPayload;
}

export type { CompletedEvent } from "../capture/event-record.js";
export { captureEventShard } from "../capture/event-record.js";

export type CaptureResult =
  | { status: "accepted"; state: "completed"; eventId: string; observationId: string; attempts: number }
  | { status: "accepted"; state: "retrying"; eventId: string; observationId: string; attempts: number; nextAttemptAt: string; error: string }
  | { status: "duplicate"; state: "completed" | InboxState; eventId: string; observationId?: string; deduplicated: true }
  | { status: "rejected"; eventId: string; error: string; retryable: boolean; observationId?: string; code?: "session_conflict" };

export interface CapturePolicy {
  maxAttempts: number;
  retryIntervalMs: number;
  dedupRetentionHours: number;
  inboxMax: number;
  inboxMaxBytes: number;
  deadMax: number;
  eventsMax: number;
}

export interface CaptureStatus {
  policy: CapturePolicy;
  durability?: SentMark;
  inbox: {
    pending: number;
    retrying: number;
    dead: number;
    oldestAcceptedAt: string | null;
    nextAttemptAt: string | null;
    lastError: string | null;
  } | null;
  sinceStart: {
    accepted: number;
    completed: number;
    duplicates: number;
    retried: number;
    recovered: number;
    deadLettered: number;
    rejected: number;
    pruned: number;
  };
  lastSweepAt: string | null;
  lastPruneAt: string | null;
  lastBootDrain: (DrainResult & { at: string }) | null;
  spool: SpoolSummary[];
}

const MAX_BACKOFF_MS = 15 * 60_000;
const ERROR_MAX_CHARS = 500;

function positiveInt(key: string, fallback: number): number {
  const raw = getEnvVar(key);
  if (!raw || !/^\d+$/.test(raw.trim())) return fallback;
  const n = parseInt(raw.trim(), 10);
  return n > 0 ? n : fallback;
}

export function capturePolicy(): CapturePolicy {
  return {
    maxAttempts: positiveInt("AGENTMEMORY_CAPTURE_MAX_ATTEMPTS", 5),
    retryIntervalMs: positiveInt("AGENTMEMORY_CAPTURE_RETRY_INTERVAL_MS", 10_000),
    dedupRetentionHours: positiveInt("AGENTMEMORY_CAPTURE_DEDUP_HOURS", 168),
    inboxMax: positiveInt("AGENTMEMORY_CAPTURE_INBOX_MAX", 10_000),
    inboxMaxBytes: positiveInt("AGENTMEMORY_CAPTURE_INBOX_MAX_BYTES", 256 * 1024 * 1024),
    deadMax: positiveInt("AGENTMEMORY_CAPTURE_DEAD_MAX", 1000),
    eventsMax: positiveInt("AGENTMEMORY_CAPTURE_EVENTS_MAX", 100_000),
  };
}

export { captureKey };

const MIN_ID_TIME = Date.UTC(2020, 0, 1);
const MAX_ID_TIME = Date.UTC(2100, 0, 1);

export function observationIdFor(key: string, timestamp: string | undefined, acceptedAt: number): string {
  const at = typeof timestamp === "string" ? Date.parse(timestamp) : NaN;
  const stamp = Number.isFinite(at) && at >= MIN_ID_TIME && at < MAX_ID_TIME ? at : acceptedAt;
  return `obs_${stamp.toString(36)}_${key.slice(4, 16)}`;
}

function backoffMs(attempts: number, policy: CapturePolicy): number {
  return Math.min(policy.retryIntervalMs * 2 ** Math.max(0, attempts - 1), MAX_BACKOFF_MS);
}

function errorText(err: unknown): string {
  return (err instanceof Error ? err.message : String(err)).slice(0, ERROR_MAX_CHARS);
}

function serverSpoolTargets(restPort: number) {
  // The managed HTTP worker binds IPv4. Never claim an alias, IPv6 or proxy's endpoint queue.
  const url = `http://127.0.0.1:${restPort}`;
  const dirs = new Set<string>([spoolDir()]);
  try {
    const { AGENTMEMORY_DATA_DIR: _workerDataDir, AGENTMEMORY_CAPTURE_SPOOL_DIR: _spoolDir, ...hookEnv } = process.env;
    for (const dir of spoolReadDirs(hookEnv)) dirs.add(dir);
  } catch {}
  const legacySpool = process.env["AGENTMEMORY_LEGACY_CAPTURE_SPOOL_DIR__"]?.trim();
  if (legacySpool) dirs.add(resolve(legacySpool));
  const shared = [...dirs].map(dir => ({ url, dir }));
  const scoped = [...dirs].map(root => ({ url, dir: endpointSpoolDir(url, root) }));
  return () => [...shared, ...scoped.filter(({ dir }) => existsSync(dir))];
}

export function serverDurableAfterMs(): number {
  let backend: "file" | "redis" = "file";
  try {
    backend = getStateBackend();
  } catch {}
  const configTexts: string[] = [];
  const dataDir = getEnvVar("AGENTMEMORY_DATA_DIR");
  if (dataDir) {
    for (const path of engineStateConfigPaths(dataDir, runtimeConfigPath(dataDir))) {
      try {
        configTexts.push(readFileSync(path, "utf-8"));
      } catch {}
    }
  }
  return captureDurableAfterMs(backend, configTexts);
}

let activeController: CaptureController | null = null;

export function getCaptureController(): CaptureController | null {
  return activeController;
}

export interface CaptureController {
  sweep(): Promise<{ processed: number; recovered: number; deadLettered: number }>;
  prune(): Promise<number>;
  drainLocalSpool(): Promise<DrainResult[]>;
  status(): Promise<CaptureStatus>;
  durability(): SentMark;
  start(): void;
  stop(): void;
}

export function registerCaptureFunctions(
  sdk: IIIClient,
  kv: StateKV,
  options: { restPort?: number; durableAfterMs?: number; secret?: string } = {},
): CaptureController {
  const policy = capturePolicy();
  const mark: SentMark = {
    bootId: randomBytes(12).toString("hex"),
    durableAfterMs: options.durableAfterMs ?? serverDurableAfterMs(),
  };
  const dir = process.env.AGENTMEMORY_DATA_DIR;
  const vectors = dir && options.secret ? getVectorIndex() : null;
  if (dir && options.secret) {
    const provider = vectors && kv.backend === "file" && spoolPolicy().enabled ? getEmbeddingProvider() : null;
    const receipts = CaptureVectors.open(dir, options.secret, provider, mark.durableAfterMs);
    if (vectors) vectors.captureVectors = receipts;
  }
  const counters: CaptureStatus["sinceStart"] = {
    accepted: 0,
    completed: 0,
    duplicates: 0,
    retried: 0,
    recovered: 0,
    deadLettered: 0,
    rejected: 0,
    pruned: 0,
  };
  let lastSweepAt: string | null = null;
  let lastPruneAt: string | null = null;
  let lastBootDrain: CaptureStatus["lastBootDrain"] = null;
  let sweeping: Promise<{ processed: number; recovered: number; deadLettered: number }> | null = null;
  const timers: Array<ReturnType<typeof setInterval>> = [];
  const spoolTargets = options.restPort ? serverSpoolTargets(options.restPort) : () => [];

  type InboxKey = Pick<InboxRecord, "key" | "recovery" | "codexTurn">;
  const inboxByteSizes = new Map<string, number>();
  const inboxScope = (rec: InboxKey) => rec.recovery ? KV.captureRecoveryInbox
    : rec.codexTurn ? KV.captureCodexInbox : KV.captureInbox;
  const queuedRecord = async (key: string) =>
    await kv.get<InboxRecord>(KV.captureRecoveryInbox, key) ??
    await kv.get<InboxRecord>(KV.captureCodexInbox, key) ??
    await kv.get<InboxRecord>(KV.captureInbox, key);

  const payloadSize = (rec: InboxRecord) => rec.payloadBytes ?? Buffer.byteLength(JSON.stringify(rec.payload ?? {}));

  async function saveInbox(rec: InboxRecord) {
    const scope = inboxScope(rec);
    rec.payloadBytes = payloadSize(rec);
    await kv.set(scope, rec.key, rec);
    inboxByteSizes.set(scope + ":" + rec.key, rec.payloadBytes);
  }

  // Each transport response carries at most one capture. Never accumulate bodies in a sweep.
  async function inboxHeaders(previews = false) {
    const headers: Array<Omit<InboxRecord, "payload"> & { preview?: string }> = [];
    for (const scope of inboxScopes) {
      for (const key of await kv.listKeys(scope)) {
        const record = await kv.get<InboxRecord>(scope, key);
        if (!record) continue;
        const { payload, ...header } = record;
        if (previews) headers.push({ ...header, preview: previewPayload(payload) });
        else headers.push(header);
      }
    }
    return headers;
  }

  async function inboxFull(sessionId: string, incomingBytes: number) {
    // Reconcile keys too: a forget may remove a record outside this controller.
    const present = new Set<string>();
    let bytes = incomingBytes;
    for (const scope of inboxScopes) {
      for (const key of await kv.listKeys(scope)) {
        const id = scope + ":" + key;
        let size = inboxByteSizes.get(id);
        if (size === undefined) {
          const rec = await kv.get<InboxRecord>(scope, key);
          if (!rec) continue;
          size = payloadSize(rec);
          inboxByteSizes.set(id, size);
        }
        present.add(id);
        bytes += size;
      }
    }
    for (const id of inboxByteSizes.keys()) if (!present.has(id)) inboxByteSizes.delete(id);
    if (bytes > policy.inboxMaxBytes) return true;
    if (present.size < policy.inboxMax) return false;
    const rows = await inboxHeaders();
    // A session waiting for room has its own bounded backlog.
    const blocked = rows.filter(row => row.capacityBlocked && row.status === "retrying");
    return rows.length - blocked.length >= policy.inboxMax ||
      blocked.filter(row => row.sessionId === sessionId).length >= policy.inboxMax;
  }

  async function removeInbox(rec: InboxKey): Promise<void> {
    const scope = inboxScope(rec);
    await kv.delete(scope, rec.key);
    inboxByteSizes.delete(scope + ":" + rec.key);
  }

  async function cancelIfForgotten(rec: InboxRecord) {
    if (!await wasForgotten(kv, rec.sessionId, rec.acceptedAt)) return false;
    await cancelCapture(kv, rec, () => removeInbox(rec));
    return true;
  }

  function rejectConflict(eventId: string): CaptureResult {
    counters.rejected++;
    return { status: "rejected", eventId, code: "session_conflict", error: SESSION_OWNER_ERROR, retryable: false };
  }

  async function complete(rec: InboxRecord, observationId: string): Promise<void> {
    const done: CompletedEvent = {
      key: rec.key,
      eventId: rec.eventId,
      sessionId: rec.sessionId,
      project: rec.project,
      observationId,
      acceptedAt: rec.acceptedAt,
      completedAt: new Date().toISOString(),
      attempts: rec.attempts,
    };
    if (rec.eventSource === "client") {
      await withKeyedLock(`obs:${rec.sessionId}`, async () => {
        if (!await wasForgotten(kv, rec.sessionId, rec.acceptedAt)) await kv.set(eventScope(rec.key), rec.key, done);
      });
    }
    await removeInbox(rec);
    counters.completed++;
  }

  async function storedObservation(done: CompletedEvent): Promise<CompressedObservation | null | undefined> {
    if (!done.observationId) return undefined;
    try {
      return (await kv.get<CompressedObservation>(KV.observations(done.sessionId), done.observationId)) ?? null;
    } catch {
      return undefined;
    }
  }

  // Accept a new recovery guard for an old inbox key only when the stored
  // payload independently yields both addresses.
  function queuedPriorPrompt(rec: InboxRecord, key: string | undefined) {
    const { payload, sessionId, project } = rec;
    if (!key || !payload?.codexTurn || payload.hookType !== "prompt_submit" ||
        payload.sessionId !== sessionId || payload.project !== project || !payload.data ||
        typeof payload.data !== "object") return false;
    const binding = codexEvent(project, sessionId, payload.hookType, payload.data as Record<string, unknown>);
    return !!binding?.legacyEventId && binding.legacyEventId === rec.eventId &&
      binding.turn.turnId === payload.codexTurn.turnId && captureKey(project, sessionId, rec.eventId) === rec.key &&
      rec.observationId === "obs_turn_" + rec.key.slice(4) && captureKey(project, sessionId, binding.eventId) === key;
  }

  const ambiguousPrompt = new Error("Cannot verify clipped legacy prompt");

  // Match every possible split at a visible qualifier separator. The
  // 64-character limit applies to the qualifier alone. API_KEY and
  // API-KEY contain a second separator that belongs to the field name.
  function clippedCredential(cut: string, kind: string | undefined) {
    // The legacy worker already scrubbed this value before truncating it.
    // Only a prefix of the mask itself can match, never a visible label.
    if (kind === "s") return false;
    if (/^(?:Bearer|Basic)\s+\S*$/i.test(cut)) return kind !== "q";
    const label = /^([\w-]+)(?:[ \t]*[:=])?$/.exec(cut)?.[1]?.toLowerCase();
    if (!label) return false;
    const names = ["password", "passwd", "apikey", "api_key", "api-key", "token",
      "secret", "credential", "authorization", "bearer", "basic"];
    // A bare field can only explain a bare prefix. Never split a stored
    // qualifier like APP_API_KEY when this mask came from "password".
    if (kind === "b") return names.some(name => name.startsWith(label));
    if (kind === "q" ? /^[\w-]{1,64}$/.test(cut) : names.some(name => name.startsWith(label))) return true;
    for (let i = 1; i <= 64 && i < label.length; i++) {
      if (label[i] !== "_" && label[i] !== "-") continue;
      const tail = label.slice(i + 1);
      if (names.some(name => name.startsWith(tail))) return true;
    }
    return false;
  }

  // In a pre-scrubbed hook replay, an old cut can end within the field
  // name or retain punctuation that a stricter scrub now hides. Compare
  // the rest of the visible text, even across several adjacent fields.
  function maskedPrefix(preview: string, prompt: string, maskKinds: unknown) {
    const mask = "[REDACTED_SECRET]";
    let i = 0, j = 0, ordinal = 0;
    while (i < preview.length) {
      if (prompt.startsWith(mask, j)) {
        const kind = typeof maskKinds === "string" && maskKinds.length <= 4096 ? maskKinds[ordinal] : undefined;
        // A literal placeholder cannot absorb a qualifier, a clipped field
        // name or trailing punctuation. Older senders can lack hints.
        if (kind === "?") {
          if (!preview.startsWith(mask, i)) return mask.startsWith(preview.slice(i));
          ordinal++;
          i += mask.length;
          j += mask.length;
          continue;
        }
        if (!preview.startsWith(mask, i)) {
          const cut = preview.slice(i);
          // The old scrubber could leave APP_ before a masked TOKEN value.
          // Align the masks, then continue comparing the visible suffix.
          if (kind !== "s" && kind !== "b") {
            const qualifier = /^[\w-]{1,64}[_-](?=\[)/.exec(cut)?.[0];
            if (qualifier) {
              i += qualifier.length;
              continue;
            }
          }
          return mask.startsWith(cut) || clippedCredential(cut, kind);
        }
        ordinal++;
        i += mask.length;
        j += mask.length;
        if (j === prompt.length || /[\s,;]/.test(prompt[j])) {
          while (i < preview.length && !/[\s,;]/.test(preview[i])) i++;
        }
      } else if (preview[i++] !== prompt[j++]) return false;
    }
    return true;
  }

  // A historical prefix can disprove a replay, never prove one. Check
  // the live prefix first because clipping can split a masked field.
  function matchesPreview(input: string, preview: string, maskKinds: unknown) {
    if (stripPrivateData(input).startsWith(preview)) return true;
    const prefix = scrubImportText(preview).trim().normalize("NFD");
    const prompt = scrubImportText(input).trim().normalize("NFD");
    if (prompt.startsWith(prefix)) return true;
    if (input.includes("[REDACTED_SECRET]") && maskedPrefix(prefix, prompt, maskKinds)) return true;
    // Canonical ordering may insert later marks before the last visible
    // mark. Those already visible must still occur in the same order.
    const marks = /(?<!\p{M})\p{M}+$/u.exec(prefix);
    if (!marks || !prompt.startsWith(prefix.slice(0, marks.index))) return false;
    let offset = 0;
    for (const mark of prompt.slice(marks.index)) {
      if (!/\p{M}/u.test(mark)) break;
      if (marks[0].startsWith(mark, offset)) offset += mark.length;
      if (offset === marks[0].length) return true;
    }
    return false;
  }

  // Before follow-ups, one key identified every user message in the turn.
  // An expired receipt must not cause a second observation on replay.
  async function priorTurnPrompt(
    project: string, sessionId: string, prior: string, key: string, input: unknown, maskKinds?: unknown,
  ) {
    if (typeof input !== "string") return;
    const id = "obs_turn_" + prior.slice(4);
    const row = await kv.get<CompressedObservation>(KV.observations(sessionId), id);
    if (!row?.codexTurn || row.id !== id || row.sessionId !== sessionId ||
        row.captureKey !== prior || row.codexTurn.role !== "user") return;
    const turn_id = row.codexTurn.turnId;
    const bind = (prompt: string) => codexEvent(project, sessionId, "prompt_submit", { turn_id, prompt });
    const binding = bind(input);
    if (!binding?.legacyEventId || captureKey(project, sessionId, binding.legacyEventId) !== prior ||
        captureKey(project, sessionId, binding.eventId) !== key) return;
    const source = row.source;
    const preview = source?.userPrompt;
    const alias = row.codexTurn.promptEventId;
    const recorded = typeof alias === "string" && /^evc_[a-f0-9]{32}$/.test(alias) ? alias : undefined;
    if (row.turnText) {
      try {
        return bind(await readTurnText(kv, row))?.eventId === binding.eventId ? row : undefined;
      } catch (error) {
        // The page checksum covers raw bytes. Equivalent CRLF/NFC replays
        // still require repair before the original can be acknowledged.
        if (validTurnText(row, stripPrivateData(input)) || recorded === binding.eventId) throw error;
        if (recorded) return;
        if (preview && validTurnText(row, preview)) {
          if (bind(preview)?.eventId === binding.eventId) throw error;
          return;
        }
      }
    } else {
      if (preview && !source.truncated) return bind(preview)?.eventId === binding.eventId ? row : undefined;
      if (recorded) return recorded === binding.eventId ? row : undefined;
    }
    // Pre-upgrade previews may rule out a match. Neither their byte count
    // nor a whitespace-folded ledger proves that the unseen suffix matches.
    // Only retained previews splice their tail onto the first 2000 code
    // units. The split can drop a dangling surrogate at the join.
    const visible = row.turnText ? preview?.slice(0, 1999) : preview;
    if (visible && !guardedRecovery.matchesPreview(key, visible) &&
        !matchesPreview(input, visible, maskKinds ?? guardedRecovery.maskPositions(key))) {
      // A session budget can cut the source before a custom key's
      // separator. A longer matching excerpt can rule out a safe insert,
      // but never authorizes acknowledging an unseen suffix.
      if (!row.narrative?.startsWith(visible) || bind(row.narrative)?.eventId !== binding.eventId) return;
    }
    throw ambiguousPrompt;
  }

  async function legacyPromptCapture(payload: HookPayload, key: string) {
    if (payload.hookType !== "prompt_submit" || !isBackfillPrompt(payload.data)) return null;
    const { prompt, prompt_id: promptId, prompt_truncated: truncated } = payload.data as Record<string, unknown>;
    if (typeof prompt !== "string" || typeof promptId !== "string" || !promptId.trim()) return null;
    const scrubbed = (scrubRecord({ prompt }) as { prompt?: unknown }).prompt;
    if (typeof scrubbed !== "string") return null;
    const legacyKey = captureKey(payload.project, payload.sessionId, legacyPromptEventId(payload.sessionId, promptId));
    const done = await kv.get<CompletedEvent>(eventScope(legacyKey), legacyKey);
    let observationId = done?.observationId ?? observationIdFor(legacyKey, payload.timestamp, 0);
    if (done?.state !== "deleted") {
      const stored = await kv.get<CompressedObservation>(KV.observations(payload.sessionId), observationId);
      const source = stored?.source;
      if (typeof source?.userPrompt !== "string") return null;
      if (!sameSubmittedPrompt(scrubbed, source.userPrompt, { backfill: truncated === true, stored: sourcePromptCut(source) })) return null;
      observationId = stored!.id;
    }
    const ref = observationIdFor(key, payload.timestamp, 0);
    return { observationId, claim: () => claimBackfillPrompt(kv, payload.sessionId, scrubbed, ref) };
  }

  async function attempt(rec: InboxRecord, fresh = false): Promise<CaptureResult> {
    const gone = { status: "duplicate", state: "completed", eventId: rec.eventId, deduplicated: true } as const;
    if (await cancelIfForgotten(rec)) return gone;
    rec.attempts++;
    type ObserveResult = { observationId?: string; deduplicated?: boolean; success?: boolean; error?: string; code?: string; capacityOwner?: string };
    let result = null as ObserveResult | null;
    let failure: string | null = null;
    try {
      result = (await sdk.trigger({
        function_id: "mem::observe",
        payload: {
          ...rec.payload,
          ...(rec.eventSource === "client" ? { eventId: rec.eventId, captureKey: rec.key } : {}),
          observationId: rec.observationId,
          captureAcceptedAt: rec.acceptedAt,
          captureCapacityOwner: rec.codexTurn && rec.capacityBlocked ? rec.capacityOwner ?? null : undefined,
        },
      })) as ObserveResult | null;
    } catch (err) {
      failure = errorText(err);
    }
    if (result?.code === "session_forgotten" && await cancelIfForgotten(rec)) return gone;
    if (result?.code === "session_retired" && rec.codexTurn && rec.capacityBlocked) {
      await cancelCapture(kv, rec, () => removeInbox(rec));
      return gone;
    }
    // A refused new event must leave its ID available to the owner. Retain older retries as dead letters.
    if (fresh && result?.code === "session_conflict") {
      await removeInbox(rec);
      counters.accepted--;
      return rejectConflict(rec.eventId);
    }
    const now = new Date();
    if (!failure && result && typeof result.observationId === "string") {
      if (rec.attempts > 1) counters.recovered++;
      await complete(rec, result.observationId);
      return { status: "accepted", state: "completed", eventId: rec.eventId, observationId: result.observationId, attempts: rec.attempts };
    }
    if (!failure && result?.deduplicated) {
      await complete(rec, "");
      counters.duplicates++;
      return { status: "duplicate", state: "completed", eventId: rec.eventId, deduplicated: true };
    }
    const permanent = !failure;
    const message = failure ?? (result && typeof result.error === "string" ? result.error : "mem::observe returned no observation");
    if (result?.code !== "session_capacity" && (permanent || rec.attempts >= policy.maxAttempts)) {
      const dead: InboxRecord = { ...rec, status: "dead", updatedAt: now.toISOString(), deadAt: now.toISOString(), lastError: message };
      delete dead.nextAttemptAt;
      await saveInbox(dead);
      counters.deadLettered++;
      logger.warn("capture moved to dead letters", { eventId: rec.eventId, attempts: rec.attempts, error: message });
      return { status: "rejected", eventId: rec.eventId, error: message, retryable: false, observationId: rec.observationId };
    }
    const nextAttemptAt = new Date(now.getTime() + backoffMs(rec.attempts, policy)).toISOString();
    const retrying: InboxRecord = {
      ...rec, capacityBlocked: rec.capacityBlocked || result?.code === "session_capacity",
      capacityOwner: rec.capacityOwner ?? result?.capacityOwner,
      status: "retrying", updatedAt: now.toISOString(), nextAttemptAt, lastError: message,
    };
    await saveInbox(retrying);
    counters.retried++;
    logger.warn("capture processing failed, will retry", { eventId: rec.eventId, attempts: rec.attempts, nextAttemptAt, error: message });
    return { status: "accepted", state: "retrying", eventId: rec.eventId, observationId: rec.observationId, attempts: rec.attempts, nextAttemptAt, error: message };
  }

  async function capture(input: { payload: HookPayload; eventId?: string; recovery?: boolean }): Promise<CaptureResult> {
    const { codexTurn: _untrusted, ...payload } = input.payload;
    const enabled = codexTurnsEnabled();
    const turn = enabled && payload.data && typeof payload.data === "object"
      ? codexEvent(payload.project, payload.sessionId, payload.hookType, payload.data as Record<string, unknown>)
      : undefined;
    if (!turn && enabled && (payload.hookType === "prompt_submit" || payload.hookType === "stop")
      && payload.data && typeof payload.data === "object" && codexHost(payload.data as Record<string, unknown>)) {
      return { status: "rejected", eventId: input.eventId ?? "", error: "Not a final Codex event", retryable: false };
    }
    const clientEventId = turn?.eventId ?? (isValidEventId(input.eventId) ? input.eventId : undefined);
    const eventId = clientEventId ?? generateId("evs");
    if (turn && getEnvVar("AGENTMEMORY_RETAIN_TURN_TEXT") === "true") {
      const data = payload.data as Record<string, unknown>;
      const value = turn.turn.role === "user" ? data.prompt ?? data.userPrompt : data.last_assistant_message;
      if (typeof value === "string" && (Buffer.byteLength(value) > TURN_TEXT_LIMIT ||
          Buffer.byteLength(JSON.stringify(payload)) > 24 * 1024 * 1024)) {
        return { status: "rejected", eventId, error: "turn_text_too_large", retryable: false };
      }
    }
    const key = captureKey(payload.project, payload.sessionId, eventId);
    // Called only by duplicate() under the observation lock. Forget may
    // have committed its marker or deleted the row since the initial read.
    async function repairIndex(id: string, expectedKey: string) {
      const live = await kv.get<CompressedObservation>(KV.observations(payload.sessionId), id);
      if (!live || live.id !== id || live.sessionId !== payload.sessionId ||
          (live.captureKey !== expectedKey && (live.captureKey !== undefined || id.startsWith("obs_turn_")))) return;
      const receipt = await kv.get<CompletedEvent>(eventScope(expectedKey), expectedKey);
      if (receipt && (receipt.state === "deleted" || receipt.observationId !== id)) return;
      await restoreIndexEntries(live, kv);
    }
    if (input.recovery && (!turn || guardedRecovery.getStore() !== key)) {
      return { status: "rejected", eventId, error: "Missing exclusion guard", retryable: false };
    }
    function duplicate(state: "completed" | InboxState, observationId: string, restore?: () => Promise<unknown>): Promise<CaptureResult> {
      return withKeyedLock(`obs:${payload.sessionId}`, async () => {
        if (getEnvVar("AGENTMEMORY_AGENT_SCOPE") === "isolated") {
          const owner = await kv.get<Session>(KV.sessions, payload.sessionId);
          if (sessionOwnerConflict(owner, payload.project ?? "", payload.agentId)) return rejectConflict(eventId);
        }
        await restore?.();
        counters.duplicates++;
        return { status: "duplicate", state, eventId, observationId, deduplicated: true };
      });
    }
    const prior = turn?.legacyEventId && captureKey(payload.project, payload.sessionId, turn.legacyEventId);
    const locks = [`capture:${key}`];
    if (prior) locks.push(`capture:${prior}`);
    return withKeyedLocks(locks, async () => {
      let storedObservationId: string | undefined;
      if (clientEventId) {
        const done = await kv.get<CompletedEvent>(eventScope(key), key);
        if (done?.state === "deleted") return duplicate("completed", done.observationId);
        if (done) {
          const stored = await storedObservation(done);
          if (stored?.turnText) {
            try { await readTurnText(kv, stored); }
            catch { return { status: "rejected", eventId, error: "Incomplete turn text", retryable: true }; }
          }
          if (stored === undefined && done.observationId.startsWith("obs_turn_")) {
            return { status: "rejected", eventId, error: "Cannot verify Codex observation", retryable: true };
          }
          if (stored !== null) {
            return duplicate("completed", done.observationId, stored ? () => repairIndex(stored.id, key).catch(() => {}) : undefined);
          }
          storedObservationId = done.observationId;
          logger.warn("capture event was marked stored but its observation is missing, storing it again", {
            eventId,
            observationId: done.observationId,
          });
        }
      }
      const queued = await queuedRecord(key);
      if (queued) return duplicate(queued.status, queued.observationId);
      if (prior) {
        // A pre-follow-up deletion covered the whole prompt slot.
        const marker = await kv.get<CompletedEvent>(eventScope(prior), prior);
        if (marker?.state === "deleted") return duplicate("completed", marker.observationId);
        const pending = await queuedRecord(prior);
        if (pending && queuedPriorPrompt(pending, key)) return duplicate(pending.status, pending.observationId);
        const data = payload.data as Record<string, unknown>;
        const stored = await priorTurnPrompt(payload.project, payload.sessionId, prior, key, data.prompt ?? data.userPrompt, data.maskKinds)
          .catch(error => error === ambiguousPrompt ? ambiguousPrompt : null);
        if (stored instanceof Error) return { status: "rejected", eventId, error: stored.message, retryable: true };
        if (stored === null) return { status: "rejected", eventId, error: "Incomplete turn text", retryable: true };
        if (stored) return duplicate("completed", stored.id, () => repairIndex(stored.id, prior).catch(() => {}));
      }
      if (!turn && clientEventId && !storedObservationId) {
        const legacy = await legacyPromptCapture(payload, key);
        if (legacy) return duplicate("completed", legacy.observationId, legacy.claim);
      }
      const fence = await kv.get<ForgetFence>(KV.captureSessionForgotten, payload.sessionId);
      const acceptedAt = Math.max(Date.now(), (fence?.forgottenAtMs ?? 0) + 1);
      const { eventId: _ignoredEventId, observationId: _ignoredObservationId, captureKey: _ignoredCaptureKey, ...cleanPayload } = payload;
      if (prior) {
        const { maskKinds: _previewHint, qualifiedMasks: _legacyHint, ...data } = payload.data as Record<string, unknown>;
        cleanPayload.data = data;
      }
      const rec: InboxRecord = {
        ...(input.recovery ? { recovery: true } : {}),
        ...(turn ? { codexTurn: true } : {}),
        key,
        eventId,
        eventSource: clientEventId ? "client" : "server",
        sessionId: payload.sessionId,
        project: payload.project,
        hookType: payload.hookType,
        observationId: storedObservationId ?? (turn ? "obs_turn_" + key.slice(4) : observationIdFor(key, payload.timestamp, acceptedAt)),
        status: "pending",
        attempts: 0,
        acceptedAt: new Date(acceptedAt).toISOString(),
        updatedAt: new Date(acceptedAt).toISOString(),
        payload: { ...cleanPayload, ...(turn ? { codexTurn: turn.turn } : {}), data: scrubRecord(cleanPayload.data) },
      };
      rec.payloadBytes = payloadSize(rec);
      const admitted = await withKeyedLock("capture:admission", async () => {
        if (await inboxFull(rec.sessionId, rec.payloadBytes!)) return false;
        await saveInbox(rec);
        return true;
      });
      if (!admitted) {
        counters.rejected++;
        return { status: "rejected", eventId, error: "capture inbox is full (event or byte limit)", retryable: true };
      }
      counters.accepted++;
      return attempt(rec, true);
    });
  }

  async function retryOne(key: string, force: boolean): Promise<"recovered" | "dead" | "waiting" | "gone"> {
    return withKeyedLock(`capture:${key}`, async () => {
      const rec = await queuedRecord(key);
      if (!rec || await cancelIfForgotten(rec)) return "gone";
      if (rec.recovery && guardedRecovery.getStore() !== key && !queuedPriorPrompt(rec, guardedRecovery.getStore())) return "waiting";
      if (rec.payload?.codexTurn && !codexTurnsEnabled()) return "waiting";
      if (rec.status === "dead" && !force) return "waiting";
      if (!force && rec.status === "retrying" && rec.nextAttemptAt && Date.parse(rec.nextAttemptAt) > Date.now()) return "waiting";
      if (rec.eventSource === "client" && (await kv.get<CompletedEvent>(eventScope(key), key))?.state === "deleted") {
        await removeInbox(rec);
        counters.duplicates++;
        return "gone";
      }
      if (force) rec.attempts = 0;
      const outcome = await attempt({ ...rec });
      if (outcome.status === "accepted" && outcome.state === "completed") return "recovered";
      if (outcome.status === "duplicate" && outcome.state === "completed") return "gone";
      if (outcome.status === "rejected") return "dead";
      return "waiting";
    });
  }

  async function runSweep(): Promise<{ processed: number; recovered: number; deadLettered: number }> {
    const records = await inboxHeaders();
    let processed = 0;
    let recovered = 0;
    let deadLettered = 0;
    const now = Date.now();
    const due = records
      .filter((r) => r && !r.recovery && r.status !== "dead")
      .filter((r) => r.status === "pending" || !r.nextAttemptAt || Date.parse(r.nextAttemptAt) <= now)
      .sort((a, b) => a.acceptedAt.localeCompare(b.acceptedAt));
    for (const rec of due) {
      const outcome = await retryOne(rec.key, false).catch(() => "waiting" as const);
      if (outcome === "gone") continue;
      processed++;
      if (outcome === "recovered") recovered++;
      if (outcome === "dead") deadLettered++;
    }
    lastSweepAt = new Date().toISOString();
    return { processed, recovered, deadLettered };
  }

  function sweep() {
    if (!sweeping) {
      sweeping = runSweep().finally(() => {
        sweeping = null;
      });
    }
    return sweeping;
  }

  async function prune(): Promise<number> {
    const cutoff = Date.now() - policy.dedupRetentionHours * 3600_000;
    const perShard = Math.max(1, Math.ceil(policy.eventsMax / EVENT_SHARDS));
    let removed = 0;
    for (let i = 0; i < EVENT_SHARDS; i++) {
      const scope = KV.captureEvents(i.toString(16).padStart(EVENT_SHARD_CHARS, "0"));
      const events = await kv.list<CompletedEvent>(scope).catch(() => [] as CompletedEvent[]);
      if (events.length === 0) continue;
      const sorted = events.filter(Boolean).sort((a, b) => b.completedAt.localeCompare(a.completedAt));
      for (let j = 0; j < sorted.length; j++) {
        const ev = sorted[j]!;
        if (j >= perShard || Date.parse(ev.deletedAt ?? ev.completedAt) < cutoff) {
          await kv.delete(scope, ev.key).catch(() => {});
          removed++;
        }
      }
    }
    await drainDeletedTurnPages(kv, undefined, repairRetainedIndex).catch(() => []);
    const inbox = await inboxHeaders();
    const pending = new Set(inbox.map(row => row.sessionId));
    for (const fence of await kv.list<ForgetFence>(KV.captureSessionForgotten)) {
      if (fence.forgottenAtMs >= cutoff || pending.has(fence.sessionId)) continue;
      await withKeyedLock(`obs:${fence.sessionId}`, async () => {
        const current = await kv.get<ForgetFence>(KV.captureSessionForgotten, fence.sessionId);
        if (current?.forgottenAtMs === fence.forgottenAtMs) await kv.delete(KV.captureSessionForgotten, fence.sessionId);
      });
    }
    const dead = inbox.filter((r) => r && r.status === "dead").sort((a, b) => (b.deadAt ?? "").localeCompare(a.deadAt ?? ""));
    for (let j = 0; j < dead.length; j++) {
      const rec = dead[j]!;
      if (j >= policy.deadMax || Date.parse(rec.deadAt ?? rec.updatedAt) < cutoff) {
        await removeInbox(rec).catch(() => {});
        removed++;
      }
    }
    removed += await prunePromptLedgers(kv, cutoff, policy.eventsMax);
    counters.pruned += removed;
    lastPruneAt = new Date().toISOString();
    return removed;
  }

  async function spoolSender(record: SpoolRecord): Promise<Delivery | "retry" | "rejected"> {
    const payload = spoolPayload(record.body);
    if (!payload) return "rejected";
    const outcome = await capture({ payload, eventId: record.eventId });
    if (outcome.status === "rejected") return outcome.retryable ? "retry" : "rejected";
    return { outcome: outcome.status === "duplicate" ? "duplicate" : "delivered", mark };
  }

  async function settleRetained(): Promise<number> {
    let requeued = 0;
    for (const { url, dir } of spoolTargets()) {
      const settled = reconcileSent(url, mark.bootId, { dir });
      if (settled.requeued > 0 || spoolHasRecords(url, dir)) {
        await drainSpool(url, spoolSender, { dir });
        requeued += settled.requeued;
      }
    }
    return requeued;
  }

  async function drainLocalSpool(): Promise<DrainResult[]> {
    const results: DrainResult[] = [];
    for (const { url, dir } of spoolTargets()) {
      reconcileSent(url, mark.bootId, { dir });
      results.push(await drainSpool(url, spoolSender, { dir }));
    }
    const total = results.reduce<DrainResult>(
      (acc, r) => ({
        claimed: acc.claimed + r.claimed,
        delivered: acc.delivered + r.delivered,
        duplicates: acc.duplicates + r.duplicates,
        rejected: acc.rejected + r.rejected,
        expired: acc.expired + r.expired,
        corrupt: acc.corrupt + r.corrupt,
        unreadable: acc.unreadable + r.unreadable,
        remaining: acc.remaining + r.remaining,
        ...(r.error || acc.error ? { error: r.error ?? acc.error } : {}),
      }),
      { claimed: 0, delivered: 0, duplicates: 0, rejected: 0, expired: 0, corrupt: 0, unreadable: 0, remaining: 0 },
    );
    lastBootDrain = { ...total, at: new Date().toISOString() };
    return results;
  }

  async function status(): Promise<CaptureStatus> {
    let inbox: CaptureStatus["inbox"] = null;
    try {
      const records = await inboxHeaders();
      const live = records.filter((r) => r.status !== "dead");
      const next = live
        .map((r) => r.nextAttemptAt)
        .filter((v): v is string => typeof v === "string")
        .sort()[0];
      const lastFailed = records
        .filter((r) => r.lastError)
        .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt))[0];
      inbox = {
        pending: records.filter((r) => r.status === "pending").length,
        retrying: records.filter((r) => r.status === "retrying").length,
        dead: records.filter((r) => r.status === "dead").length,
        oldestAcceptedAt: live.map((r) => r.acceptedAt).sort()[0] ?? null,
        nextAttemptAt: next ?? null,
        lastError: lastFailed?.lastError ?? null,
      };
    } catch {}
    const seen = new Set<string>();
    const spool: SpoolSummary[] = [];
    for (const { url, dir } of spoolTargets()) {
      const summary = spoolSummary(url, { dir });
      if (seen.has(summary.path)) continue;
      seen.add(summary.path);
      spool.push(summary);
    }
    return { policy, durability: { ...mark }, inbox, sinceStart: { ...counters }, lastSweepAt, lastPruneAt, lastBootDrain, spool };
  }

  sdk.registerFunction("mem::capture", async (input: { payload: HookPayload; eventId?: string }) => capture(input));

  sdk.registerFunction("mem::capture-retry", async (input: { eventId?: string; key?: string; all?: boolean } = {}) => {
    const records = input.key
      ? [await queuedRecord(input.key)].filter((r): r is InboxRecord => !!r)
      : await inboxHeaders();
    const targets = records.filter((r) => {
      if (input.key) return r.key === input.key;
      if (input.eventId) return r.eventId === input.eventId;
      return input.all === true;
    });
    const outcomes = { recovered: 0, dead: 0, waiting: 0 };
    for (const rec of targets) {
      const outcome = await retryOne(rec.key, true);
      if (outcome === "recovered") outcomes.recovered++;
      else if (outcome === "dead") outcomes.dead++;
      else if (outcome === "waiting") outcomes.waiting++;
    }
    return { matched: targets.length, ...outcomes };
  });

  sdk.registerFunction("mem::capture-list", async (input: { status?: InboxState; limit?: number } = {}) => {
    const limit = Math.min(Math.max(1, Number(input.limit) || 50), 500);
    const records = (await inboxHeaders(true))
      .filter((r) => r && (!input.status || r.status === input.status))
      .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
    return {
      total: records.length,
      items: records.slice(0, limit),
    };
  });

  sdk.registerFunction("mem::capture-drain", async (input?: {
    key?: string; discard?: boolean; discardLegacyKey?: string;
    priorPrompt?: { project: string; sessionId: string; key: string; prompt: string };
  }) => {
    // A scoped drain must never replay an unrelated local spool during reconciliation.
    if (input?.key !== undefined) {
      const key = input.key;
      if (!/^cap_[0-9a-f]{40}$/.test(key)) throw new Error("Invalid capture key");
      if (guardedRecovery.getStore() !== key) throw new Error("Missing exclusion guard");
      if (input.discard === true) {
        const prior = input.discardLegacyKey;
        const keys = prior && /^cap_[0-9a-f]{40}$/.test(prior) ? [key, prior] : [key];
        return withKeyedLocks(keys.map(id => `capture:${id}`), async () => {
          for (const id of keys) {
            const rec = await kv.get<InboxRecord>(KV.captureRecoveryInbox, id);
            if (rec?.recovery && rec.key === id && (id === key || queuedPriorPrompt(rec, key))) await removeInbox(rec);
          }
          return { discarded: true };
        });
      }
      if (input.priorPrompt) {
        const { project, sessionId, key: prior, prompt } = input.priorPrompt;
        return withKeyedLock(`obs:${sessionId}`, async () => {
          if ((await kv.get<CompletedEvent>(eventScope(prior), prior))?.state === "deleted") return {};
          const live = await priorTurnPrompt(project, sessionId, prior, key, prompt);
          return live ? { observationId: live.id } : {};
        });
      }
      await retryOne(key, false);
      const done = await kv.get<CompletedEvent>(eventScope(key), key);
      if (!done || done.state === "deleted") return {};
      const stored = await storedObservation(done);
      if (!stored || stored.captureKey !== key || !stored.codexTurn) return {};
      if (stored.turnText) await readTurnText(kv, stored);
      return { observationId: stored.id };
    }
    const results = await drainLocalSpool();
    return { results };
  });

  const controller: CaptureController = {
    sweep,
    prune,
    drainLocalSpool,
    status,
    durability: () => ({ ...mark }),
    start() {
      if (timers.length) return;
      const sweepTimer = setInterval(() => {
        void sweep().catch(() => {});
        void settleRetained().catch(() => {});
      }, policy.retryIntervalMs);
      sweepTimer.unref();
      const pruneTimer = setInterval(() => {
        void prune().catch(() => {});
      }, 60 * 60 * 1000);
      pruneTimer.unref();
      timers.push(sweepTimer, pruneTimer);
    },
    stop() {
      for (const t of timers.splice(0)) clearInterval(t);
      vectors?.captureVectors?.close();
    },
  };
  activeController = controller;
  return controller;
}

function spoolPayload(body: Record<string, unknown>): HookPayload | null {
  const str = (v: unknown) => (typeof v === "string" && v.trim() ? v : undefined);
  const hookType = str(body["hookType"]);
  const sessionId = str(body["sessionId"]);
  const project = str(body["project"]);
  const cwd = str(body["cwd"]);
  const timestamp = str(body["timestamp"]);
  if (!hookType || !sessionId || !project || !cwd || !timestamp) return null;
  const agentId = str(body["agentId"])?.trim().slice(0, 128);
  return {
    hookType: hookType as HookPayload["hookType"], sessionId, project, cwd, timestamp, data: body["data"],
    ...(agentId ? { agentId } : {}),
  };
}

function previewPayload(payload: HookPayload | undefined): string {
  if (!payload) return "";
  const d = payload.data && typeof payload.data === "object" ? (payload.data as Record<string, unknown>) : {};
  const label = typeof d["tool_name"] === "string" ? d["tool_name"] : payload.hookType;
  let text = "";
  try {
    text = JSON.stringify(d["tool_input"] ?? d["prompt"] ?? payload.data ?? "");
  } catch {}
  return `${label}: ${text}`.slice(0, 160);
}
