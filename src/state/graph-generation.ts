import { AsyncLocalStorage } from "node:async_hooks";
import { randomUUID } from "node:crypto";
import type { StateKV } from "./kv.js";
import { KV } from "./schema.js";
import { afterKeyedLock } from "./keyed-mutex.js";
import { initializeGraphIndex } from "./graph-retrieval-index.js";
import { withoutGraphRecovery } from "./graph-consistency.js";

const CONTROL_SCOPE = KV.graphControl;
const CONTROL_KEY = "generation";
const GRAPH_SCOPES = new Set<string>([
  KV.graphSources, KV.graphNodes, KV.graphEdges, KV.graphEdgeHistory, KV.graphSnapshot,
  KV.graphNameIndex, KV.graphEdgeKey, KV.graphNodeDegree, KV.graphMembership, KV.graphCoverage,
  KV.graphRetrievalControl, KV.graphRetrievalData, KV.graphIndexMigration, KV.graphIndexManifest,
]);
const DATA_SHARD_SUFFIX = /^:shard:[0-9a-f]{2}$/;
const isGraphScope = (scope: string): boolean => GRAPH_SCOPES.has(scope) ||
  (scope.startsWith(KV.graphRetrievalData) && DATA_SHARD_SUFFIX.test(scope.slice(KV.graphRetrievalData.length)));
const pinned = new AsyncLocalStorage<{ kv: StateKV; generation: string | null }>();
const views = new WeakMap<StateKV, { target: StateKV; id: string | null }>();
// Staging releases graph:persist while the importer restores memory owners.
// A completion on the outgoing graph cannot retire a shared checkpoint yet.
const replacements = new WeakMap<StateKV, Set<string>>();
export function graphReplacementPending(kv: StateKV): boolean {
  return !!replacements.get(views.get(kv)?.target ?? kv)?.size;
}

// Reset starts a new invalidation boundary. An ordinary replacement inherits
// that boundary with the graph, independently of the archived rows.
const resetKey = (root: string) => "cascade-reset:" + root;
export async function cascadeReset(root: StateKV): Promise<string | undefined> {
  const generationId = await getGraphGeneration(root);
  if (generationId === null) return undefined;
  const reset = await root.get<string>(CONTROL_SCOPE, resetKey(generationId));
  if (reset == null) return undefined;
  if (typeof reset !== "string" || !reset) throw new Error("Invalid cascade reset boundary");
  return reset;
}
// Nested project partitions and retrieval indexes create their own views.
// Track only the namespaces of this unpublished replacement, not its rows.
const staging = new AsyncLocalStorage<{
  target: StateKV; root: string; scopes: Set<string>; controlKeys: Set<string>;
}>();
type GraphChange = "reset" | "snapshot" | "nodes" | "edges";
let onGraphChange: ((kind: GraphChange) => Promise<void>) | null = null;

export function setGraphGenerationListener(listener: typeof onGraphChange): void {
  onGraphChange = listener;
}

// The engine's legacy scope subscriptions cannot follow a rotated namespace.
export async function notifyGraphGenerationChange(kv: StateKV, scope: string, key: string): Promise<void> {
  if (!onGraphChange) return;
  const kind: GraphChange | undefined = scope === CONTROL_SCOPE && (key === CONTROL_KEY || key.startsWith("epoch:project-")) ? "reset"
    : scope.startsWith(`${KV.graphSnapshot}:generation:`) ? "snapshot"
    : scope.startsWith(`${KV.graphNodes}:generation:`) ? "nodes"
    : scope.startsWith(`${KV.graphEdges}:generation:`) ? "edges" : undefined;
  if (!kind) return;
  if (afterKeyedLock("graph:persist", () => notifyGraphGenerationChange(kv, scope, key), scope)) return;
  if (kind !== "reset" && afterKeyedLock(`graph:retrieval:${scope.slice(scope.lastIndexOf(":generation:") + 12)}`,
    () => notifyGraphGenerationChange(kv, scope, key), scope)) return;
  if (afterKeyedLock("graph:viewer-events", () => notifyGraphGenerationChange(kv, scope, key), scope)) return;
  try {
    const raw = await kv.get<unknown>(CONTROL_SCOPE, CONTROL_KEY);
    const current = decodeGraphRoot(raw);
    // The compatibility fence precedes the commit. Only the subsequent
    // epoch switch should invalidate viewers, including on a failed purge.
    if (scope === CONTROL_SCOPE && key === CONTROL_KEY && typeof raw === "string" && raw.startsWith("epoch-v1:")) return;
    if (kind !== "reset" && !await publishedGeneration(kv, scope.slice(scope.lastIndexOf(":generation:") + 12), current)) return;
    await pinned.exit(() => onGraphChange!(kind));
  } catch {
    // Viewer delivery must not turn a committed state write into a failed mutation.
  }
}

export async function isLegacyGraphState(kv: StateKV): Promise<boolean> {
  return await generation(kv) === null;
}

export async function getGraphGeneration(kv: StateKV): Promise<string | null> {
  const view = views.get(kv);
  if (view) return view.id;
  const context = pinned.getStore();
  return context?.kv === kv ? context.generation : generation(kv);
}

export function generationMatches(pinned: string | null, root: string | null): boolean {
  return pinned?.startsWith("project-") ? pinned.endsWith("-" + (root ?? "legacy")) : pinned === root;
}

// A project purge switches only its epoch. Comparing the root alone would
// reject the new partition while still accepting readers of the retired one.
export async function publishedGeneration(kv: StateKV, pinned: string | null, root: string | null): Promise<boolean> {
  if (!pinned?.startsWith("project-")) return pinned === root;
  const base = pinned.split(".")[0];
  if (!generationMatches(base, root)) return false;
  const epoch = await kv.get<string>(KV.graphControl, "epoch:" + base);
  return pinned === (epoch == null ? base : base + "." + epoch);
}

export function pinGraphStateGeneration(kv: StateKV, id: string | null): StateKV {
  return graphView(views.get(kv)?.target ?? kv, id);
}

// Earlier readers validate the root as a bare UUID and ignore epoch keys.
// Once a partition rotates, make those readers fail closed on restart.
export function decodeGraphRoot(value: unknown): string | null {
  if (value === null || value === undefined) return null;
  const fence = typeof value === "string" && /^epoch-v1:([^:]+):[a-f0-9]{64}$/.exec(value);
  if (fence) {
    if (fence[1] === "legacy") return null;
    value = fence[1];
  }
  if (typeof value !== "string" || !/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/.test(value)) {
    throw new Error("Invalid graph generation");
  }
  return value;
}

export async function generation(kv: StateKV): Promise<string | null> {
  return decodeGraphRoot(await kv.get<unknown>(CONTROL_SCOPE, CONTROL_KEY));
}

export async function fenceProjectEpoch(kv: StateKV, root: string, epoch: string) {
  if (((await generation(kv)) ?? "legacy") !== root) throw Error("Project generation changed before purge");
  await kv.set(CONTROL_SCOPE, CONTROL_KEY, "epoch-v1:" + root + ":" + epoch);
}

function physicalScope(scope: string, id: string | null): string {
  return id !== null && isGraphScope(scope) ? `${scope}:generation:${id}` : scope;
}

/** Used by StateKV so every graph consumer respects reset, including fallback reads. */
export async function resolveGraphScope(kv: StateKV, scope: string): Promise<string> {
  if (!isGraphScope(scope)) return scope;
  const context = pinned.getStore();
  const id = context?.kv === kv ? context.generation : await generation(kv);
  return physicalScope(scope, id);
}

/** Pin an operation before any awaits: late writes remain in its original generation. */
export async function pinGraphState(kv: StateKV): Promise<StateKV> {
  if (views.has(kv)) return kv;
  const id = await generation(kv);
  return graphView(kv, id);
}

function graphView(kv: StateKV, id: string | null): StateKV {
  const methods = new Set(["get", "set", "update", "delete", "list", "listKeys", "getMany", "iterate", "listPage"]);
  const view = new Proxy(kv, {
    get(target, property, receiver) {
      const value = Reflect.get(target, property, receiver);
      if (typeof property !== "string" || typeof value !== "function" || !methods.has(property)) return value;
      const ctx = { kv: target, generation: id };
      if (property === "iterate") {
        return (scope: string, ...args: unknown[]) => {
          const inner = pinned.run(ctx, () =>
            (value as (s: string, ...a: unknown[]) => AsyncGenerator<unknown[]>).call(target, physicalScope(scope, id), ...args),
          );
          return {
            [Symbol.asyncIterator]() { return this; },
            next: (...a: unknown[]) => pinned.run(ctx, () => inner.next(...(a as []))),
            return: (v?: unknown) => pinned.run(ctx, () => inner.return!(v)),
            throw: (e?: unknown) => pinned.run(ctx, () => inner.throw!(e)),
          };
        };
      }
      return (scope: string, ...args: unknown[]) => {
        const physical = physicalScope(scope, id);
        if (property === "set" || property === "update") {
          const stage = staging.getStore();
          if (stage?.target === target && generationMatches(id, stage.root)) {
            if (physical !== scope) stage.scopes.add(physical);
            const key = args[0];
            if (scope === CONTROL_SCOPE && typeof key === "string" && key.startsWith("partition:" + stage.root + ":")) {
              stage.controlKeys.add(key);
            }
          }
        }
        return pinned.run(ctx, () => value.call(target, physical, ...args));
      };
    },
  });
  views.set(view, { target: kv, id });
  return view;
}

/** Initialize first, publish last; failures cannot expose a half-reset graph. */
export async function resetGraphGeneration(kv: StateKV, snapshot: unknown): Promise<void> {
  const id = randomUUID();
  await kv.set(physicalScope(KV.graphSnapshot, id), "current", snapshot);
  await initializeGraphIndex(graphView(kv, id), { status: "ready" });
  await kv.set(CONTROL_SCOPE, resetKey(id), id);
  await kv.set(CONTROL_SCOPE, CONTROL_KEY, id);
}

/** Build an isolated replacement without holding the graph lock across owner writes. */
export async function prepareGraphGeneration<T>(kv: StateKV, initialize: (fresh: StateKV) => Promise<T>) {
  const pinnedState = await pinGraphState(kv);
  const { target, id: previous } = views.get(pinnedState)!;
  const previousPointer = await target.get<unknown>(CONTROL_SCOPE, CONTROL_KEY) ?? null;
  const id = randomUUID();
  const fresh = graphView(target, id);
  const stage = { target, root: id, scopes: new Set<string>(), controlKeys: new Set<string>() };
  const pending = replacements.get(target) ?? new Set<string>();
  replacements.set(target, pending);
  pending.add(id);
  let finished = false;
  let discarding = false;
  async function discard() {
    pending.delete(id);
    if (finished) return;
    // A partial cleanup is retryable, but this generation can never be published.
    discarding = true;
    // Drop retrieval controls first so deleting canonical rows cannot
    // regenerate posting lists in the generation being discarded.
    const control = (scope: string) => Number(scope.startsWith(KV.graphRetrievalControl + ":generation:"));
    await withoutGraphRecovery(async () => {
      for (const scope of [...stage.scopes].sort((a, b) => control(b) - control(a))) {
        for (const key of await target.listKeys(scope)) await target.delete(scope, key);
      }
      for (const key of stage.controlKeys) await target.delete(CONTROL_SCOPE, key);
    });
    finished = true;
  }
  const result = await staging.run(stage, async () => {
    try {
      const reset = await cascadeReset(pinnedState);
      if (reset) {
        stage.controlKeys.add(resetKey(id));
        await fresh.set(CONTROL_SCOPE, resetKey(id), reset);
      }
      await initializeGraphIndex(fresh, { status: "ready" });
      return await initialize(fresh);
    } catch (error) {
      await discard();
      throw error;
    }
  });
  // A project purge revises the control pointer without changing the UUID.
  const current = async () => decodeGraphRoot(previousPointer) === previous &&
    (await target.get<unknown>(CONTROL_SCOPE, CONTROL_KEY) ?? null) === previousPointer;
  return {
    result, current, discard,
    async publish() {
      // A delayed import cannot replace a reset that happened after it was pinned.
      if (!await current() || finished || discarding) return false;
      // A lost acknowledgement may mean the pointer is already live.
      finished = true;
      try {
        await target.set(CONTROL_SCOPE, CONTROL_KEY, id);
      } finally {
        pending.delete(id);
      }
      return true;
    },
  };
}

export async function replaceGraphGeneration<T>(kv: StateKV, initialize: (fresh: StateKV) => Promise<T>): Promise<T> {
  const staged = await prepareGraphGeneration(kv, initialize);
  try {
    await staged.publish();
    return staged.result;
  } finally {
    await staged.discard();
  }
}
