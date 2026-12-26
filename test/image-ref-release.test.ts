import { describe, it, expect, vi, beforeEach, afterAll, afterEach } from "vitest";
import { existsSync, rmSync, utimesSync } from "node:fs";
import { createHash } from "node:crypto";
import { join } from "node:path";
import { mockKV, mockSdk } from "./helpers/mocks.js";
import * as images from "../src/utils/image-store.js";
import { registerObserveFunction } from "../src/functions/observe.js";
import { registerImageQuotaCleanup } from "../src/functions/image-quota-cleanup.js";
import { digest } from "../src/functions/lifecycle.js";

const home = await vi.hoisted(async () => {
  const fs = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const dir = fs.mkdtempSync(join(tmpdir(), "am-ref-release-"));
  process.env.HOME = process.env.USERPROFILE = dir;
  return dir;
});
afterAll(() => rmSync(home, { recursive: true, force: true }));
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
});

const { warn } = vi.hoisted(() => ({ warn: vi.fn() }));
vi.mock("../src/logger.js", () => ({
  logger: { info: vi.fn(), warn, error: vi.fn() },
}));

import { decrementImageRef, releaseImageRef } from "../src/functions/image-refs.js";
import { KV } from "../src/state/schema.js";

function kvWithFailingWrite(count: number) {
  return {
    get: async (scope: string) => (scope === KV.imageRefs ? count : null),
    set: async () => {
      throw new Error("image ref write failed");
    },
    delete: async () => {},
    list: async () => [],
  };
}

describe("releaseImageRef", () => {
  it.each([false, true])("recovers a failed last unlink with a keyed release of %s", async keyed => {
    const kv = mockKV(), sdk = { trigger: vi.fn() };
    const { filePath, bytesWritten } = await images.saveImageToDisk(Buffer.from("retry-" + keyed).toString("base64"));
    await kv.set(KV.imageRefs, filePath, 1);
    const release = () => decrementImageRef(kv as never, sdk as never, filePath, "previous", keyed ? "release" : undefined);
    vi.spyOn(images, "deleteImage").mockRejectedValueOnce(Error("busy"));
    await expect(release()).rejects.toThrow("busy");
    expect(existsSync(filePath)).toBe(true);
    if (!keyed) {
      expect(await kv.get(KV.imageRefs, filePath)).toBeNull();
      return;
    }
    await release();
    await release();
    expect(existsSync(filePath)).toBe(false);
    expect(sdk.trigger).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({
      function_id: "mem::disk-size-delta", payload: { deltaBytes: -bytesWritten },
    }));
  });

  it("skips a busy quota candidate and accounts for the next deletion", async () => {
    const kv = mockKV(), sdk = mockSdk({ looseTrigger: true });
    registerImageQuotaCleanup(sdk as never, kv as never);
    const busy = await images.saveImageToDisk("YmFk");
    const next = await images.saveImageToDisk("Z29vZA==");
    const then = Date.now() / 1000 - 120;
    utimesSync(busy.filePath, then, then);
    utimesSync(next.filePath, then + 1, then + 1);
    vi.stubEnv("AGENTMEMORY_IMAGE_STORE_MAX_BYTES", "1");
    vi.spyOn(images, "deleteImage").mockRejectedValueOnce(Error("busy"));
    expect(await sdk.trigger("mem::image-quota-cleanup", {})).toMatchObject({
      success: true, evicted: 1, freedBytes: next.bytesWritten,
    });
    expect(existsSync(busy.filePath)).toBe(true);
    expect(existsSync(next.filePath)).toBe(false);
  });

  it("claims the capture before a pending release can take its new image", async () => {
    const kv = mockKV(), sdk = mockSdk({ looseTrigger: true });
    registerObserveFunction(sdk as never, kv as never);
    const data = Buffer.from("saved again").toString("base64");
    const file = join(images.IMAGES_DIR, createHash("sha256").update(data).digest("hex") + ".png");
    await kv.set(KV.imageRefs, file, 1);
    await kv.set(KV.lifecycle, "image-pending:" + digest(file),
      { ownerId: "old", releaseKey: "release", remaining: 0 });
    const save = images.saveImageToDisk;
    vi.spyOn(images, "saveImageToDisk").mockImplementation(async (...args) => {
      const result = await save(...args);
      await decrementImageRef(kv as never, sdk as never, file, "old", "release");
      return result;
    });
    await sdk.trigger("mem::observe", {
      sessionId: "capture", hookType: "post_tool_use", timestamp: new Date().toISOString(),
      data: { tool_name: "screenshot", tool_output: { image_data: "data:image/png;base64," + data } },
    });
    expect(await kv.get(KV.lifecycle, "release")).toEqual({ done: true });
    expect(await kv.get(KV.imageRefs, file)).toBe(1);
    expect(existsSync(file)).toBe(true);
  });

  beforeEach(() => warn.mockClear());

  it("logs a failed image ref write and does not throw", async () => {
    const sdk = { trigger: vi.fn() };
    await expect(releaseImageRef(kvWithFailingWrite(2) as never, sdk as never, "mem_1", "/tmp/img-a.png")).resolves.toBeUndefined();
    expect(warn).toHaveBeenCalledWith("Image reference release failed after delete", {
      ownerId: "mem_1",
      imageRef: "/tmp/img-a.png",
      error: "image ref write failed",
    });
  });

  it("decrements the count when the write succeeds", async () => {
    const writes: Array<[string, string, unknown]> = [];
    const kv = {
      get: async () => 3,
      set: async (scope: string, key: string, value: unknown) => {
        writes.push([scope, key, value]);
        return value;
      },
      delete: async () => {},
      list: async () => [],
    };
    await releaseImageRef(kv as never, { trigger: vi.fn() } as never, "mem_2", "/tmp/img-b.png");
    expect(writes).toEqual([[KV.imageRefs, "/tmp/img-b.png", 2]]);
    expect(warn).not.toHaveBeenCalled();
  });
});
