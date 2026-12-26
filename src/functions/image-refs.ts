import { existsSync } from "node:fs";
import { TriggerAction, type IIIClient } from "iii-sdk";
import { KV } from "../state/schema.js";
import { StateKV } from "../state/kv.js";
import { deleteImage, isManagedImagePath, touchImage } from "../utils/image-store.js";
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

// Writers serialize on imgRef. Until the release is acknowledged, no later
// writer can change the count, so replay can assign the same absolute value.
async function applyRelease(kv: StateKV, filePath: string, pending: PendingRelease, acquiring = false) {
  const { remaining, ownerId, releaseKey } = pending;
  let deletedBytes = 0;
  if (!remaining) {
    await kv.delete(KV.imageEmbeddings, filePath);
    // A capture writes the content-addressed file before acquiring its reference.
    if (!acquiring) ({ deletedBytes } = await deleteImage(filePath));
    await kv.delete(KV.imageRefs, filePath);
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
  return deletedBytes;
}

async function reconcileRelease(kv: StateKV, filePath: string, acquiring = false) {
  const pending = await kv.get<PendingRelease>(KV.lifecycle, pendingKey(filePath));
  if (!pending) return;
  if ((await kv.get<{done?:boolean}>(KV.lifecycle, pending.releaseKey))?.done) {
    await kv.delete(KV.lifecycle, pendingKey(filePath));
    return;
  }
  await applyRelease(kv, filePath, pending, acquiring);
}

// Snapshot count writers call this under the same image lock.
export async function getImageRefCount(kv: StateKV, filePath: string, acquiring = false): Promise<number> {
  await reconcileRelease(kv, filePath, acquiring);
  const count = await kv.get<number>(KV.imageRefs, filePath);
  return count ? Number(count) : 0;
}

async function addImageRef(kv: StateKV, filePath: string): Promise<void> {
  const current = await getImageRefCount(kv, filePath, true);
  await kv.set(KV.imageRefs, filePath, current + 1);
  await touchImage(filePath);
}

export async function incrementImageRef(kv: StateKV, filePath: string): Promise<void> {
  return withKeyedLock(`imgRef:${filePath}`, () => addImageRef(kv, filePath));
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
    else await reconcileRelease(kv, filePath);
    if (!existsSync(filePath)) return;
    const row = await kv.get<StoredEmbedding>(KV.imageEmbeddings, filePath) ?? vector as StoredEmbedding | undefined;
    // The restored capture is older than those that the row names already.
    if (row) await kv.set(KV.imageEmbeddings, filePath, { ...row, owners: imageOwners(row).reduce(withImageOwner, withImageOwner([], owner)) });
  });
}

export async function moveImageOwner(
  kv: StateKV, filePath: string, session: string, id: string, vault: string, restoring: boolean,
) {
  await withKeyedLock("imgRef:" + filePath, async () => {
    await reconcileRelease(kv, filePath);
    const row = await kv.get<StoredEmbedding>(KV.imageEmbeddings, filePath);
    const saved = await kv.get<ImageOwner>(KV.archiveRows, vault);
    if (!row) return;
    const owners = imageOwners(row);
    if (restoring) {
      if (saved) await kv.set(KV.imageEmbeddings, filePath, { ...row, owners: withImageOwner(owners, saved) });
      return;
    }
    const owner = owners.find(o => o.observationId === id && (!o.sessionId || o.sessionId === session));
    if (!owner) return;
    if (!saved) await kv.set(KV.archiveRows, vault, owner);
    const { observationId: _id, sessionId: _sid, ...vector } = row;
    await kv.set(KV.imageEmbeddings, filePath, { ...vector, owners: owners.filter(o => o !== owner) });
  });
}

export async function decrementImageRef(
  kv: StateKV, sdk: IIIClient, filePath: string, ownerId: string, releaseKey?: string,
): Promise<void> {
  return withKeyedLock(`imgRef:${filePath}`, async () => {
    const current = await getImageRefCount(kv, filePath);
    if (releaseKey) {
      const progress = await kv.get<{ done?: boolean }>(KV.lifecycle, releaseKey);
      if (progress?.done) return;
      if (progress) throw Error("image_ref_conflict");
    }
    const pending = { releaseKey: releaseKey ?? "", ownerId, remaining: Math.max(0, current - 1) };
    if (releaseKey) await kv.set(KV.lifecycle, pendingKey(filePath), pending);
    const deletedBytes = await applyRelease(kv, filePath, pending);
    if (deletedBytes > 0) {
      sdk.trigger({
        function_id: "mem::disk-size-delta",
        payload: { deltaBytes: -deletedBytes },
        action: TriggerAction.Void(),
      });
    }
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
