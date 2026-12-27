import { existsSync } from "node:fs";
import { TriggerAction, type IIIClient } from "iii-sdk";
import { KV } from "../state/schema.js";
import { shardFor } from "../state/obs-index.js";
import { StateKV } from "../state/kv.js";
import type { CompressedObservation } from "../types.js";
import { deleteImage, isManagedImagePath, saveImageToDisk, touchImage } from "../utils/image-store.js";
import { withKeyedLock } from "../state/keyed-mutex.js";
import { digest } from "./lifecycle.js";
import { logger } from "../logger.js";

export interface ImageOwner {
  sessionId?: string;
  observationId?: string;
}

export interface StoredEmbedding extends ImageOwner {
  imageRef: string;
  vector: number[];
  modelName: string;
  dimensions: number;
  updatedAt: string;
  owners?: ImageOwner[];
  standalone?: true;
}

// Every capture of the same picture shares one file and one vector.
const MAX_IMAGE_OWNERS = 500;

/** The captures that use an image, newest last. A row from an older version names only one. */
export function imageOwners({ owners, sessionId, observationId }: StoredEmbedding): ImageOwner[] {
  return owners ?? (sessionId || observationId ? [{ sessionId, observationId }] : []);
}

export function withImageOwner(owners: ImageOwner[], { sessionId, observationId }: ImageOwner): ImageOwner[] {
  if (!sessionId && !observationId) return owners;
  const others = owners.filter((owner) => owner.sessionId !== sessionId || owner.observationId !== observationId);
  return [...others, { sessionId, observationId }].slice(-MAX_IMAGE_OWNERS);
}

/** The images that a record counts for, and that deleting it releases. */
export function imageRefsOf(record: { imageData?: string; imageRef?: string } | null | undefined): Set<string> {
  return new Set([record?.imageData, record?.imageRef].filter((ref): ref is string => typeof ref === "string" && ref.length > 0));
}

interface PendingRelease {
  releaseKey: string;
  ownerId: string;
  remaining: number;
}

const pendingKey = (path: string) => "image-pending:" + digest(path);

type ReleaseMode = "claim" | ((deletedBytes: number) => void);

export function imageRemovalReporter(sdk: IIIClient) {
  return (deletedBytes: number) => {
    sdk.trigger({
      function_id: "mem::disk-size-delta",
      payload: { deltaBytes: -deletedBytes },
      action: TriggerAction.Void(),
    });
  };
}

// Writers serialize on imgRef. Until the release is acknowledged, no later
// writer can change the count, so replay can assign the same absolute value.
async function applyRelease(kv: StateKV, filePath: string, pending: PendingRelease, mode: ReleaseMode) {
  const { remaining, ownerId, releaseKey } = pending;
  if (!remaining) {
    // An unjournaled unlink error must leave an orphan eligible for quota cleanup.
    await kv.delete(KV.imageRefs, filePath);
    await kv.delete(KV.imageEmbeddings, filePath);
    if (mode !== "claim") {
      const { deletedBytes } = await deleteImage(filePath);
      if (deletedBytes > 0) mode(deletedBytes);
    }
  } else {
    const row = await kv.get<StoredEmbedding>(KV.imageEmbeddings, filePath);
    if (row) {
      const owners = imageOwners(row);
      const left = owners.filter(owner => owner.observationId !== ownerId);
      if (left.length !== owners.length) await kv.set(KV.imageEmbeddings, filePath, { ...row, owners: left });
    }
    await kv.set(KV.imageRefs, filePath, remaining);
  }
  if (releaseKey) {
    await kv.set(KV.lifecycle, releaseKey, { done: true });
    await kv.delete(KV.lifecycle, pendingKey(filePath));
  }
}

async function reconcileRelease(kv: StateKV, filePath: string, mode: ReleaseMode) {
  const pending = await kv.get<PendingRelease>(KV.lifecycle, pendingKey(filePath));
  if (!pending) return;
  if ((await kv.get<{done?:boolean}>(KV.lifecycle, pending.releaseKey))?.done) {
    await kv.delete(KV.lifecycle, pendingKey(filePath));
    return;
  }
  await applyRelease(kv, filePath, pending, mode);
}

// Only a writer with the image lock can reconcile a pending release.
export async function getImageRefCount(kv: StateKV, filePath: string, mode?: ReleaseMode): Promise<number> {
  if (mode) await reconcileRelease(kv, filePath, mode);
  const count = await kv.get<number>(KV.imageRefs, filePath);
  return count ? Number(count) : 0;
}

async function addImageRef(kv: StateKV, filePath: string): Promise<void> {
  const current = await getImageRefCount(kv, filePath, "claim");
  await kv.set(KV.imageRefs, filePath, current + 1);
  await touchImage(filePath);
}

export async function incrementImageRef(kv: StateKV, filePath: string): Promise<void> {
  return withKeyedLock(`imgRef:${filePath}`, () => addImageRef(kv, filePath));
}

export function saveAndReferenceImage(kv: StateKV, data: string) {
  return saveImageToDisk(data, path => addImageRef(kv, path));
}

/**
 * Makes the image of a restored record usable again. Counts the record if `count`
 * is set, even without the file, because a later capture can write the same file
 * again. Puts a saved vector back if the image has a file and no vector, and names
 * the record's capture in it. The quota cleanup deletes files under the same lock, so
 * a file seen here stays.
 */
export async function restoreImageRef(
  kv: StateKV,
  filePath: string,
  { count, vector, owner }: { count: boolean; vector?: unknown; owner: ImageOwner },
): Promise<void> {
  if (!isManagedImagePath(filePath)) return;
  return withKeyedLock(`imgRef:${filePath}`, async () => {
    if (count) await addImageRef(kv, filePath);
    else await reconcileRelease(kv, filePath, "claim");
    if (!existsSync(filePath)) return;
    const live = await kv.get<StoredEmbedding>(KV.imageEmbeddings, filePath);
    const row = live ?? vector as StoredEmbedding | undefined;
    if (!row) return;
    const holds = await kv.get<ImageHolds>(KV.archiveRows, holdKey(filePath));
    // Filter a backup before applying the cap. A hidden capture or an
    // unverified alias must not displace the capture being restored.
    const hidden = new Set(holds?.hidden);
    const visible = (o: ImageOwner) => !!o.sessionId && !!o.observationId && !hidden.has(ownerKey(o));
    const prior = imageOwners(row);
    const source = !live ? await confirmedOwners(kv, filePath, prior, holds) : prior;
    const candidates = new Map<string, ImageOwner>();
    if ((!holds || visible(owner)) && (owner.sessionId || owner.observationId)) candidates.set(ownerKey(owner), owner);
    for (const capture of source) {
      if (!capture.sessionId && !capture.observationId) continue;
      const key = ownerKey(capture);
      candidates.delete(key);
      candidates.set(key, capture);
    }
    const order = snapshotOrder(holds?.order ?? [], live ? prior : [], candidates, vector as StoredEmbedding | undefined);
    const owners = order.flatMap(key => candidates.has(key) ? [candidates.get(key)!] : []).slice(-MAX_IMAGE_OWNERS);
    if (holds) {
      // Publish the ranks first so a subsequent archive sees the same order.
      const retained = new Set([...holds.hidden, ...owners.map(ownerKey)]);
      const next = order.filter(key => retained.has(key));
      if (next.length !== holds.order.length || next.some((key, i) => key !== holds.order[i])) {
        await kv.set(KV.archiveRows, holdKey(filePath), { ...holds, order: next });
      }
    }
    if (!live) {
      const { observationId: _id, sessionId: _sid, ...embedding } = row;
      await kv.set(KV.imageEmbeddings, filePath, { ...embedding, owners });
    } else {
      await kv.set(KV.imageEmbeddings, filePath, { ...row, owners });
    }
  });
}

// A vector can be published while its capture is hidden. Track holds
// separately from the vector, including order across overlapping archives.
type ImageHolds = { hidden: string[]; order: string[] };
const holdKey = (path: string) => "image-holds:" + digest(path);
const ownerKey = (owner: ImageOwner) => digest([owner.sessionId, owner.observationId]);

// Keep the live timeline fixed. Even a hidden owner in the original snapshot
// anchors later captures, but it must not reappear in the visible owner list.
function snapshotOrder(saved: string[], live: ImageOwner[], candidates: Map<string, ImageOwner>, vector?: StoredEmbedding) {
  // Confirmation adds a session to an observation-only owner. Move the
  // original rank to its verified identity, never to an ambiguous alias.
  const aliases = new Map<string, string | null>();
  for (const [key, owner] of candidates) {
    if (!owner.sessionId || !owner.observationId) continue;
    const alias = ownerKey({ observationId: owner.observationId });
    aliases.set(alias, aliases.has(alias) ? null : key);
  }
  for (const [alias, key] of aliases) if (key) candidates.delete(alias);
  const canonical = (key: string) => aliases.get(key) ?? key;
  const lastRanks = (keys: string[]) => [...new Set(keys.map(canonical).reverse())].reverse();
  const known = [...new Set([...lastRanks(saved), ...lastRanks(live.map(ownerKey))])];
  const ranks = new Map(known.map((key, i) => [key, i]));
  const missing = new Set([...candidates.keys()].filter(key => !ranks.has(key)));
  if (!missing.size) return known;
  const slots = Array.from({ length: known.length + 1 }, () => [] as string[]);
  const backup = vector ? imageOwners(vector) : [];
  let slot = 0;
  if (Array.isArray(backup)) {
    for (const key of lastRanks(backup.filter(Boolean).map(ownerKey))) {
      const rank = ranks.get(key);
      if (rank !== undefined) slot = Math.max(slot, rank + 1);
      else if (missing.delete(key)) slots[slot].push(key);
    }
  }
  // With no shared neighbour, a snapshot claim predates live captures.
  return [...missing, ...slots.flatMap((group, i) => i < known.length ? [...group, known[i]] : group)];
}

export async function hasImageHolds(kv: StateKV, path: string) {
  return !!await kv.get(KV.archiveRows, holdKey(path));
}

// A snapshot or a session alias is not proof that a particular capture is
// still visible. Rebuild aliases from the live bucket and check the path too.
async function confirmedOwners(kv: StateKV, path: string, owners: ImageOwner[], holds: ImageHolds | null) {
  const hidden = new Set(holds?.hidden);
  const result = new Map<string, ImageOwner>();
  const sessions = new Map<string, string>();
  const missing = new Set<string>();
  for (const { sessionId, observationId } of owners) {
    if (sessionId || !observationId || sessions.has(observationId) || missing.has(observationId)) continue;
    const indexed = await kv.get<string>(KV.obsSessionIndex(shardFor(observationId)), observationId);
    if (indexed) sessions.set(observationId, indexed);
    else missing.add(observationId);
  }
  // Older snapshots and partially indexed captures can lack both a session
  // header and an index entry. Scan the buckets once, not once per alias.
  if (missing.size) {
    const prefix = KV.observations("");
    const groups = kv.listGroups ? await kv.listGroups() : (await kv.listKeys(KV.sessions)).map(KV.observations);
    for (const scope of groups) {
      if (!scope.startsWith(prefix)) continue;
      for (const id of await kv.listKeys(scope)) {
        if (missing.delete(id)) sessions.set(id, scope.slice(prefix.length));
      }
      if (!missing.size) break;
    }
  }
  for (const { sessionId: recorded, observationId } of owners) {
    const sessionId = recorded ?? (observationId && sessions.get(observationId));
    if (!sessionId) continue;
    const scope = KV.observations(sessionId);
    for (const id of observationId ? [observationId] : await kv.listKeys(scope)) {
      const owner = { sessionId, observationId: id };
      const key = ownerKey(owner);
      if (hidden.has(key)) continue;
      const row = await kv.get<CompressedObservation>(scope, id);
      if (row?.id !== id || row.sessionId !== sessionId || !imageRefsOf(row).has(path)) continue;
      result.delete(key);
      result.set(key, owner);
    }
  }
  return [...result.values()].slice(-MAX_IMAGE_OWNERS);
}

export async function visibleEmbedding(kv: StateKV, path: string, row: StoredEmbedding, snapshot = false) {
  const holds = await kv.get<ImageHolds>(KV.archiveRows, holdKey(path));
  if (!holds && !snapshot) return row;
  if (row.imageRef !== path) throw Error("Snapshot image path mismatch");
  const { sessionId: _sid, observationId: _id, standalone, ...vector } = row;
  const owners = await confirmedOwners(kv, path, imageOwners(row), holds);
  return { ...vector, owners, ...(!holds && standalone === true && { standalone: true as const }) };
}

async function removeHold(kv: StateKV, path: string, token: string, holds: ImageHolds | null) {
  if (!holds?.hidden.includes(token)) return;
  const hidden = holds.hidden.filter(key => key !== token);
  if (hidden.length) await kv.set(KV.archiveRows, holdKey(path), { ...holds, hidden });
  else await kv.delete(KV.archiveRows, holdKey(path));
}

export function forgetImageHold(kv: StateKV, path: string, sessionId: string, observationId: string) {
  return withKeyedLock("imgRef:" + path, async () => {
    const held = await kv.get<ImageHolds>(KV.archiveRows, holdKey(path));
    await removeHold(kv, path, ownerKey({ sessionId, observationId }), held);
  });
}

// Old vectors can represent every capture in one session with a single owner.
// The archived row has already moved out of the live bucket. Include it in the
// original order, but only publish its still-visible siblings.
async function expandSessionOwner(
  kv: StateKV, path: string, sessionId: string, id: string, timestamp: string | undefined, owners: ImageOwner[],
  aliases: Map<string, string>, implicit: Set<string>,
): Promise<ImageOwner[]> {
  const instant = (date?: string) => {
    const ms = Date.parse(date ?? "");
    return Number.isFinite(ms) ? ms : -Infinity;
  };
  const captures = [{ observationId: id, at: instant(timestamp) }];
  const bucket = KV.observations(sessionId);
  for (const key of await kv.listKeys(bucket)) {
    if (key === id) continue;
    const row = await kv.get<CompressedObservation>(bucket, key);
    if (row?.sessionId === sessionId && row.id === key && imageRefsOf(row).has(path))
      captures.push({ observationId: key, at: instant(row.timestamp) });
  }
  const byId = new Map(captures.map(c => [c.observationId, c.at]));
  const explicit = new Map<string, ImageOwner>();
  const isLegacy = (o: ImageOwner) => !o.observationId && o.sessionId === sessionId;
  // Observation-only entries acquire their verified session in place. Keep
  // the last explicit rank if both spellings occur in a mixed-version row.
  const ranks = new Map<string, number>();
  for (const [rank, original] of owners.entries()) {
    if (isLegacy(original)) continue;
    const owner = !original.sessionId && original.observationId && byId.has(original.observationId)
      ? { ...original, sessionId } : original;
    const key = ownerKey(owner);
    if (owner !== original) aliases.set(ownerKey(original), key);
    ranks.set(key, rank);
    explicit.delete(key);
    explicit.set(key, owner);
  }
  const missing = captures.filter(c => !explicit.has(ownerKey({ sessionId, observationId: c.observationId })));
  if (!missing.length) return [...explicit.values()];
  for (const { observationId } of missing) implicit.add(ownerKey({ sessionId, observationId }));
  // Keep explicit ranks stable. Insert implicit captures by timestamp, using
  // the old session slot when either timestamp is missing or they tie.
  const legacyRank = owners.findIndex(isLegacy);
  const slot = [...ranks.values()].filter(rank => rank < legacyRank).length;
  const result: ImageOwner[] = [];
  missing.sort((a, b) => a.at - b.at);
  let cursor = 0;
  let position = 0;
  for (const owner of explicit.values()) {
    let other = -Infinity;
    if (cursor < missing.length && owner.observationId && owner.sessionId) {
      if (owner.sessionId === sessionId) other = byId.get(owner.observationId) ?? -Infinity;
      else {
        const row = await kv.get<CompressedObservation>(KV.observations(owner.sessionId), owner.observationId);
        if (row && row.sessionId === owner.sessionId && row.id === owner.observationId && imageRefsOf(row).has(path))
          other = instant(row.timestamp);
      }
    }
    while (cursor < missing.length) {
      const { observationId, at } = missing[cursor];
      const comparable = Number.isFinite(at) && Number.isFinite(other) && at !== other;
      if (comparable ? at > other : position < slot) break;
      result.push({ sessionId, observationId });
      cursor++;
    }
    result.push(owner);
    position++;
  }
  for (; cursor < missing.length; cursor++) result.push({ sessionId, observationId: missing[cursor].observationId });
  return result;
}

export async function moveImageOwner(
  kv: StateKV, filePath: string, session: string, id: string, vault: string, restoring: boolean, timestamp?: string,
) {
  await withKeyedLock("imgRef:" + filePath, async () => {
    await reconcileRelease(kv, filePath, "claim");
    const row = await kv.get<StoredEmbedding>(KV.imageEmbeddings, filePath);
    const saved = await kv.get<ImageOwner>(KV.archiveRows, vault);
    let owners = row ? imageOwners(row) : [];
    const capture = { sessionId: session, observationId: id };
    const token = ownerKey(capture);
    const holds = await kv.get<ImageHolds>(KV.archiveRows, holdKey(filePath));
    if (restoring) {
      if (row && !owners.some(o => ownerKey(o) === token)) {
        // New captures are newer than anything present at archive time.
        const order = new Map(holds?.order.map((key, i) => [key, i]));
        const rank = (o: ImageOwner) => order.get(ownerKey(o)) ?? Infinity;
        // Re-embedding a live capture changes its rank while this one is
        // hidden. Insert at the first surviving follower without sorting it.
        const next = [...owners];
        const successor = next.findIndex(owner => rank(owner) > rank(capture));
        next.splice(successor < 0 ? next.length : successor, 0, capture);
        if (next.length > MAX_IMAGE_OWNERS) next.splice(0, next.length - MAX_IMAGE_OWNERS);
        await kv.set(KV.imageEmbeddings, filePath, { ...row, owners: next });
      }
      await removeHold(kv, filePath, token, holds);
      return;
    }
    const legacy = (o: ImageOwner) => !o.observationId && o.sessionId === session;
    const aliases = new Map<string, string>();
    const implicit = new Set<string>();
    if (owners.some(legacy)) {
      owners = await expandSessionOwner(kv, filePath, session, id, timestamp, owners, aliases, implicit);
    }
    const matches = (o: ImageOwner) => o.observationId === id && (!o.sessionId || o.sessionId === session);
    // An earlier hold can have recorded this capture in observation-only
    // form even when there was no session alias to expand this time.
    if (owners.some(o => !o.sessionId && o.observationId === id)) aliases.set(ownerKey({ observationId: id }), token);
    if (!holds?.hidden.includes(token)) {
      const hidden = [...(holds?.hidden ?? []), token];
      const current = owners.map(o => matches(o) ? token : ownerKey(o));
      const used = new Set([...hidden, ...current]);
      // A capture missing from a bounded list may have aged out. Restoring it
      // must not move it ahead of the most recently indexed owner.
      // Canonicalization changes the key, not the capture's saved position.
      // Collapse mixed spellings at their last explicit rank.
      const savedOrder = (holds?.order ?? []).map(key => aliases.get(key) ?? key);
      const legacyKey = ownerKey({ sessionId: session });
      const known = [...new Set(savedOrder.reverse().filter(key => used.has(key) || key === legacyKey))].reverse();
      const slot = known.indexOf(legacyKey);
      const ranks = new Map(known.map((key, i) => [key, i]));
      // Keep hidden owners at their saved positions. Expanded captures take
      // their old session slot, clamped between the visible neighbours that
      // were ordered by timestamp. Later additions stay at the end.
      const slots = Array.from({ length: known.length + 1 }, () => [] as string[]);
      let left = 0;
      const positions = current.map(key => {
        const rank = ranks.get(key);
        if (rank !== undefined) {
          left = rank + 1;
          return rank;
        }
        // Only implicit captures inherit the legacy slot. An explicit owner
        // added since the first hold is newer even within the same session.
        return slot >= 0 && implicit.has(key) ? Math.max(slot, left) : known.length;
      });
      let right = known.length;
      for (let i = current.length - 1; i >= 0; i--) {
        right = Math.min(positions[i], right);
        if (!ranks.has(current[i])) slots[right].push(current[i]);
      }
      const merged = slots.flatMap((keys, i) => {
        const anchor = known[i];
        keys.reverse();
        if (anchor && anchor !== legacyKey) keys.push(anchor);
        return keys;
      });
      const order = [...new Set(merged)];
      if (!order.includes(token)) order.unshift(token);
      await kv.set(KV.archiveRows, holdKey(filePath), { hidden, order });
    }
    if (!row) return;
    if (!saved && owners.some(matches)) await kv.set(KV.archiveRows, vault, capture);
    const { observationId: _id, sessionId: _sid, ...vector } = row;
    // Keep the original slots for verified legacy aliases. A later archive
    // needs them to place implicit captures relative to the other owners.
    const remaining = owners.filter(o => !matches(o));
    const visible = await confirmedOwners(kv, filePath, remaining, holds);
    const kept = remaining.filter(owner => visible.some(capture =>
      (!owner.sessionId || owner.sessionId === capture.sessionId) &&
      (!owner.observationId || owner.observationId === capture.observationId) &&
      (owner.sessionId || owner.observationId))).slice(-MAX_IMAGE_OWNERS);
    await kv.set(KV.imageEmbeddings, filePath, { ...vector, owners: kept });
  });
}

export async function decrementImageRef(
  kv: StateKV, sdk: IIIClient, filePath: string, ownerId: string, releaseKey?: string,
): Promise<void> {
  return withKeyedLock(`imgRef:${filePath}`, async () => {
    const report = imageRemovalReporter(sdk);
    const current = await getImageRefCount(kv, filePath, report);
    if (releaseKey) {
      const progress = await kv.get<{ done?: boolean }>(KV.lifecycle, releaseKey);
      if (progress?.done) return;
      if (progress) throw Error("image_ref_conflict");
    }
    const pending = { releaseKey: releaseKey ?? "", ownerId, remaining: Math.max(0, current - 1) };
    if (releaseKey) await kv.set(KV.lifecycle, pendingKey(filePath), pending);
    await applyRelease(kv, filePath, pending, report);
  });
}

export async function releaseImageRef(kv: StateKV, sdk: IIIClient, ownerId: string, filePath: string): Promise<void> {
  try {
    await decrementImageRef(kv, sdk, filePath, ownerId);
  } catch (err) {
    logger.warn("Image reference release failed after delete", {
      ownerId,
      imageRef: filePath,
      error: err instanceof Error ? err.message : String(err),
    });
  }
}
