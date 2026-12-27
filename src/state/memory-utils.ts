import type { CompressedObservation, Lesson, Memory } from "../types.js";
import type { StateKV } from "./kv.js";
import { fingerprintId, KV } from "./schema.js";
import { withReentrantKeyedLock } from "./keyed-mutex.js";

const MAX_DATE_MS = 8.64e15;

export function deleteMemoryUnderLock<T = Memory>(
  kv: StateKV,
  scope: string,
  id: string,
): Promise<T | null> {
  return withReentrantKeyedLock("mem:remember", async () => {
    const current = await kv.get<T>(scope, id);
    if (!current) return null;
    await kv.delete(scope, id);
    return current;
  });
}

export function supersededAt(previous: string | undefined, now: string): string {
  const prior = previous ? Date.parse(previous) : Number.NaN;
  const current = Date.parse(now);
  if (Number.isNaN(prior) || current > prior) return now;
  return new Date(Math.min(prior + 1, MAX_DATE_MS)).toISOString();
}

export async function writeSuccessor(
  kv: StateKV,
  successor: Memory,
  previous: Memory,
  now: string,
): Promise<void> {
  await kv.set(KV.memories, successor.id, successor);
  try {
    await kv.set(KV.memories, previous.id, {
      ...previous,
      isLatest: false,
      updatedAt: supersededAt(previous.updatedAt, now),
    });
  } catch (error) {
    const restored = await kv.set(KV.memories, previous.id, previous).then(
      () => true,
      () => false,
    );
    if (restored) await kv.delete(KV.memories, successor.id).catch(() => {});
    throw error;
  }
}

// An ID can be reused by another project while its original row is archived.
// Inferring a version chain from stored IDs requires the same owner, even
// though an explicit remember call can adopt a legacy unscoped memory.
export function sameMemoryOwner(a: Memory, b: Memory): boolean {
  return (a.project || "global") === (b.project || "global") &&
    (a.agentId || undefined) === (b.agentId || undefined);
}

export function linkScope(memory: Memory): string {
  // Two copies of an unscoped version can be assigned to different
  // projects. Bind new references to the owner known at publication.
  if (memory.linkScope) return memory.project && memory.project !== "global"
    ? fingerprintId("link", JSON.stringify([memory.linkScope, memory.project]))
    : memory.linkScope;
  // A skip import can retain an independent copy made before the first
  // link. Identify that version without mutable fields such as isLatest,
  // updatedAt, imported origin, access counts or cached relationships.
  return fingerprintId("link", JSON.stringify([
    memory.id, memory.createdAt, memory.version, memory.parentId, memory.agentId,
    memory.type, memory.content, memory.sessionIds ?? [],
    ...(memory.project && memory.project !== "global" ? [memory.project] : []),
  ]));
}

// Inferred copies can still recognize a digest written before assignment.
// Keep it separate from the binding of the current project.
export function unscopedDigest(memory: Memory): string | undefined {
  return memory.linkScope ?? (memory.project && memory.project !== "global" ? undefined : linkScope(memory));
}

export function matchesLinkScope(memory: Memory, tag?: string): boolean {
  // Older scoped links contain only the project name. An inferred project
  // must not adopt those links from an unrelated occupant of the same ID.
  // Links written before project inference still use the original digest.
  return tag === linkScope(memory) || (!!memory.linkScope && tag === memory.linkScope) ||
    (!memory.linkScope && tag === (memory.project || "global"));
}

// The global namespace isn't a permanent owner. A later project inference
// can move this row while a different import reuses its ID in global scope.
// Bind before publishing the first reference, under mem:remember.
export async function bindMemoryLinks<T extends Memory>(kv: StateKV, row: T): Promise<T> {
  if (row.linkScope || (row.project && row.project !== "global")) return row;
  const bound = { ...row, linkScope: linkScope(row) };
  await kv.set(KV.memories, row.id, bound);
  return bound;
}

export function matchesPredecessor(prior: Memory, next: Memory): boolean {
  if (!next.supersededProjects || !Object.hasOwn(next.supersededProjects, prior.id))
    return sameMemoryOwner(prior, next);
  return matchesLinkScope(prior, next.supersededProjects[prior.id]) &&
    (prior.agentId || undefined) === (next.agentId || undefined);
}

export function predecessorProjects(prior: Memory, inherit = true): Pick<Memory, "supersededProjects"> {
  const entries: Array<[string, string]> = [[prior.id, linkScope(prior)]];
  if (inherit) {
    for (const id of prior.supersedes ?? []) {
      // A legacy ancestor need not belong to its descendant's project.
      if (prior.supersededProjects && Object.hasOwn(prior.supersededProjects, id))
        entries.push([id, prior.supersededProjects[id]]);
    }
  }
  return { supersededProjects: Object.fromEntries(entries) };
}

export function interruptedVersionPaths(memories: Memory[], held?: ReadonlyMap<string, ReadonlySet<string>>): Memory[][] {
  const byId = new Map(memories.map(memory => [memory.id, memory]));
  const successors = new Map<string, Memory[]>();
  for (const memory of memories) {
    for (const id of Array.isArray(memory.supersedes) ? memory.supersedes : []) {
      const prior = byId.get(id);
      const tag = memory.supersededProjects?.[id];
      if (tag && held?.get(id)?.has(tag)) continue;
      if (!prior || !matchesPredecessor(prior, memory)) continue;
      const list = successors.get(id);
      if (list) list.push(memory);
      else successors.set(id, [memory]);
    }
  }
  const newestCurrent = (id: string, seen: Set<string>): Memory[] | undefined => {
    for (const next of successors.get(id) ?? []) {
      if (seen.has(next.id)) continue;
      seen.add(next.id);
      const deeper = newestCurrent(next.id, seen);
      if (deeper) {
        deeper.push(next);
        return deeper;
      }
      if (next.isLatest !== false) return [next];
    }
    return undefined;
  };
  const supersedesItself = (start: string): boolean => {
    const seen = new Set<string>();
    const queue = [start];
    while (queue.length > 0) {
      for (const next of successors.get(queue.pop()!) ?? []) {
        if (next.id === start) return true;
        if (seen.has(next.id)) continue;
        seen.add(next.id);
        queue.push(next.id);
      }
    }
    return false;
  };
  const paths: Memory[][] = [];
  for (const memory of memories) {
    if (memory.isLatest === false || supersedesItself(memory.id)) continue;
    const path = newestCurrent(memory.id, new Set([memory.id]));
    if (path) paths.push([memory, ...path.reverse()]);
  }
  return paths;
}

export function supersededButLatest(memories: Memory[]): Array<{ id: string; successorId: string }> {
  return interruptedVersionPaths(memories).map(path => ({id: path[0].id, successorId: path.at(-1)!.id}));
}

export function sharesMemoryScope(
  a: Pick<Memory, "project" | "agentId">,
  b: Pick<Memory, "project" | "agentId">,
): boolean {
  if ((a.agentId || undefined) !== (b.agentId || undefined)) return false;
  return !(a.project && b.project && a.project !== b.project);
}

// Wraps a Memory record in the CompressedObservation shape that
// SearchIndex / VectorIndex / enrichment paths consume. Memories share
// the same searchable fields as observations (title + content +
// ("memory" or memory.sessionIds[0]) is what enrich-side fallbacks key
// off of when looking up the source record in KV.memories.
export function memoryToObservation(memory: Memory): CompressedObservation {
  return {
    id: memory.id,
    sessionId: memory.sessionIds?.[0] ?? "memory",
    timestamp: memory.createdAt,
    type: "decision",
    memoryType: memory.type,
    title: memory.title,
    facts: [memory.content],
    narrative: memory.content,
    concepts: memory.concepts,
    files: memory.files,
    importance: memory.strength,
    // Carry the owning agent through so agent-scoped search filters see
    // memories, not just raw observations. Dropping it made every memory
    // invisible to any agentId-scoped query.
    ...(memory.agentId ? { agentId: memory.agentId } : {}),
  };
}

// Same adapter for lessons, kept beside memoryToObservation so a new
// CompressedObservation field has one obvious place to be threaded
// through both record kinds.
export function lessonToObservation(l: Lesson): CompressedObservation {
  return {
    id: l.id,
    sessionId: "lesson",
    timestamp: l.createdAt,
    type: "decision",
    title: l.content.slice(0, 120),
    facts: [l.content],
    narrative: l.context || "",
    concepts: l.tags,
    files: [],
    importance: l.confidence,
  };
}

export function observationEmbedText(
  record: Pick<CompressedObservation, "title" | "narrative" | "concepts">,
): string {
  return [record.title, ...(record.concepts || []), record.narrative || ""]
    .filter((part) => part && part.trim())
    .join(" ")
    .trim();
}
