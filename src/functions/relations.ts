import { TriggerAction, type IIIClient } from "iii-sdk";
import type { Memory, MemoryRelation } from "../types.js";
import { bindMemoryLinks, linkScope, matchesLinkScope, memoryToObservation, observationEmbedText, predecessorProjects, sameMemoryOwner, sharesMemoryScope, writeSuccessor } from "../state/memory-utils.js";
import { heldLinkTags } from "./lifecycle.js";
import { memoryTitleFromContent } from "./remember.js";
import {
  getSearchIndex,
  scheduleIndexSave,
  vectorIndexAddGuarded,
  vectorIndexRemove,
} from "./search.js";
import { KV, generateId } from "../state/schema.js";
import { StateKV, collectAll } from "../state/kv.js";
import { withKeyedLock } from "../state/keyed-mutex.js";
import { safeAudit } from "./audit.js";
import { accessHold, blocksAccess, recordAccessBatch } from "./access-tracker.js";
import { logger } from "../logger.js";

const MEMORY_TYPES = new Set([
  "pattern",
  "preference",
  "architecture",
  "bug",
  "workflow",
  "fact",
]);

function computeConfidence(
  source: Memory,
  target: Memory,
  relationType: MemoryRelation["type"],
): number {
  let score = 0.5;

  const sharedSessions = source.sessionIds.filter((sid) =>
    target.sessionIds.includes(sid),
  );
  score += Math.min(sharedSessions.length * 0.1, 0.3);

  const now = Date.now();
  const sourceAge = now - new Date(source.updatedAt).getTime();
  const targetAge = now - new Date(target.updatedAt).getTime();
  const sevenDays = 7 * 24 * 60 * 60 * 1000;
  const ninetyDays = 90 * 24 * 60 * 60 * 1000;
  if (sourceAge < sevenDays && targetAge < sevenDays) {
    score += 0.1;
  } else if (sourceAge > ninetyDays && targetAge > ninetyDays) {
    score -= 0.1;
  }

  if (relationType === "supersedes") score += 0.1;
  if (relationType === "contradicts") score -= 0.05;

  return Math.max(0, Math.min(1, score));
}

type LiveEndpoint = { row: Memory; held?: ReadonlySet<string> };

async function forWrite(kv: StateKV, id: string) {
  const row = await kv.get<Memory>(KV.memories, id);
  if (!row) return null;
  const hold = await accessHold(kv, id);
  return blocksAccess(hold, row) ? null : row;
}

function ownsLink({row, held}: LiveEndpoint, tag?: string): boolean {
  // Before link bindings, unscoped relationships were tagged "global".
  // That alias can only be trusted while the original ID is unambiguous.
  if (tag && held?.has(tag)) return false;
  if (tag === "global") return !!row.linkScope || !row.project || row.project === "global";
  return matchesLinkScope(row, tag);
}

function ownsVersion(prior: LiveEndpoint, next: LiveEndpoint): boolean {
  const a = prior.row, b = next.row;
  if (b.parentId !== a.id && !b.supersedes?.includes(a.id)) return false;
  if (b.supersededProjects && Object.hasOwn(b.supersededProjects, a.id))
    return ownsLink(prior, b.supersededProjects[a.id]) && (a.agentId || undefined) === (b.agentId || undefined);
  if (prior.held || next.held) return false;
  // Older workers could adopt a scoped row from an unscoped request and
  // vice versa. Follow completed adoptions for reads only, never for repair.
  return sameMemoryOwner(a, b) || (a.isLatest === false && b.parentId === a.id &&
    b.supersedes?.includes(a.id) === true && sharesMemoryScope(a, b));
}

function ownedRelation(r: MemoryRelation, a: LiveEndpoint, b: LiveEndpoint): boolean {
  const [source, target] = r.sourceId === a.row.id ? [a,b] : [b,a];
  if (r.sourceId !== source.row.id || r.targetId !== target.row.id) return false;
  // Legacy links belong to the archived owner, not its temporary replacement.
  if (r.sourceProject === undefined && r.targetProject === undefined) return !a.held && !b.held;
  return ownsLink(source, r.sourceProject) && ownsLink(target, r.targetProject);
}

export function registerRelationsFunction(sdk: IIIClient, kv: StateKV): void {
  sdk.registerFunction("mem::relate", 
    async (data: {
      sourceId: string;
      targetId: string;
      type: MemoryRelation["type"];
      confidence?: number;
    }) => {
      // Shares the lock with remember/evolve: relate rewrites whole memory
      // records, so any other writer of the same memory must be excluded.
      return withKeyedLock("mem:remember", async () => {
        let source = await forWrite(kv, data.sourceId);
        let target = data.sourceId === data.targetId ? source : await forWrite(kv, data.targetId);
        if (!source || !target) {
          return {
            success: false,
            error: "source or target memory not found",
          };
        }

        source = await bindMemoryLinks(kv, source);
        target = source.id === target.id ? source : await bindMemoryLinks(kv, target);
        const confidence =
          data.confidence !== undefined
            ? Math.max(0, Math.min(1, data.confidence))
            : computeConfidence(source, target, data.type);

        const relation: MemoryRelation = {
          type: data.type,
          sourceId: data.sourceId,
          targetId: data.targetId,
          sourceProject: linkScope(source),
          targetProject: linkScope(target),
          createdAt: new Date().toISOString(),
          confidence,
        };

        const relationId = generateId("rel");
        await kv.set(KV.relations, relationId, relation);

        const cacheLink = async (row: Memory, other: Memory) => {
          const project = linkScope(other);
          row.relatedIds ??= [];
          if (!row.relatedIds.includes(other.id)) row.relatedIds.push(other.id);
          else if (row.relatedProjects?.[other.id] === project) return false;
          row.relatedProjects = { ...row.relatedProjects, [other.id]: project };
          await kv.set(KV.memories, row.id, row);
          return true;
        };
        const sourceUpdated = await cacheLink(source, target);
        const targetUpdated = await cacheLink(target, source);

        await safeAudit(kv, "relation_create", "mem::relate", [relationId], {
          type: data.type,
          sourceId: data.sourceId,
          targetId: data.targetId,
          confidence,
        });
        if (sourceUpdated) {
          await safeAudit(
            kv,
            "relation_update",
            "mem::relate",
            [data.sourceId],
            { relationId, updatedRelatedId: data.targetId },
          );
        }
        if (targetUpdated) {
          await safeAudit(
            kv,
            "relation_update",
            "mem::relate",
            [data.targetId],
            { relationId, updatedRelatedId: data.sourceId },
          );
        }

        logger.info("Memory relation created", {
          relationId,
          type: data.type,
          source: data.sourceId,
          target: data.targetId,
        });
        return { success: true, relationId, relation };
      });
    },
  );

  sdk.registerFunction("mem::evolve", 
    async (data: {
      memoryId: string;
      newContent: string;
      newTitle?: string;
      newType?: string;
    }) => {
      if (
        !data?.memoryId ||
        typeof data.newContent !== "string" ||
        !data.newContent.trim()
      ) {
        return { success: false, error: "memoryId and newContent are required" };
      }
      if (data.newType !== undefined && !MEMORY_TYPES.has(data.newType)) {
        return { success: false, error: `invalid type: ${data.newType}` };
      }
      return withKeyedLock("mem:remember", async () => {
        let existing = await forWrite(kv, data.memoryId);
        if (!existing) {
          return { success: false, error: "memory not found", code: "not_found" };
        }
        if (existing.isLatest === false) {
          return {
            success: false,
            error: "memory is not the latest version; edit the latest version instead",
            code: "not_latest",
          };
        }
        const newType = (data.newType ?? existing.type) as Memory["type"];
        if (
          data.newContent === existing.content &&
          newType === existing.type &&
          (!data.newTitle || data.newTitle === existing.title)
        ) {
          return { success: false, error: "nothing changed", code: "unchanged" };
        }

        existing = await bindMemoryLinks(kv, existing);
        const titleWasDerived =
          existing.title === memoryTitleFromContent(existing.content);
        const now = new Date().toISOString();
        const evolved: Memory = {
          ...existing,
          id: generateId("mem"),
          createdAt: now,
          updatedAt: now,
          type: newType,
          title:
            data.newTitle ||
            (titleWasDerived ? memoryTitleFromContent(data.newContent) : existing.title),
          content: data.newContent,
          version: (existing.version || 1) + 1,
          parentId: existing.id,
          supersedes: [existing.id, ...(existing.supersedes || [])],
          ...predecessorProjects(existing),
          isLatest: true,
        };
        delete evolved.linkScope;
        if (!evolved.project || evolved.project === "global") evolved.linkScope = linkScope(evolved);

        await writeSuccessor(kv, evolved, existing, now);
        try {
          getSearchIndex().remove(existing.id);
        } catch {}
        vectorIndexRemove(existing.id);
        await safeAudit(kv, "evolve", "mem::evolve", [existing.id], {
          operation: "evolve",
          action: "mark_non_latest",
          newId: evolved.id,
        });

        try {
          getSearchIndex().add(memoryToObservation(evolved), "memory", evolved.project);
          scheduleIndexSave();
        } catch (err) {
          logger.warn("Failed to index evolved memory into BM25", {
            memId: evolved.id,
            error: err instanceof Error ? err.message : String(err),
          });
        }
        await vectorIndexAddGuarded(
          evolved.id,
          evolved.sessionIds?.[0] ?? "memory",
          observationEmbedText({
            title: evolved.title,
            narrative: evolved.content,
            concepts: evolved.concepts,
          }),
          { kind: "memory", logId: evolved.id },
        );
        await safeAudit(kv, "evolve", "mem::evolve", [evolved.id], {
          operation: "evolve",
          oldId: existing.id,
          newId: evolved.id,
          version: evolved.version,
        });

        const relation: MemoryRelation = {
          type: "supersedes",
          sourceId: evolved.id,
          targetId: existing.id,
          sourceProject: linkScope(evolved),
          targetProject: linkScope(existing),
          createdAt: now,
          confidence: 1.0,
        };
        const relationId = generateId("rel");
        await kv.set(KV.relations, relationId, relation);
        await safeAudit(kv, "evolve", "mem::evolve", [relationId], {
          operation: "supersedes",
          oldId: existing.id,
          newId: evolved.id,
        });

        logger.info("Memory evolved", {
          oldId: existing.id,
          newId: evolved.id,
          version: evolved.version,
        });
        await sdk
          .trigger({
            function_id: "mem::cascade-update",
            payload: { supersededMemoryId: existing.id },
            action: TriggerAction.Void(),
          })
          .catch(() => {});
        return { success: true, memory: evolved, previousId: existing.id };
      });
    },
  );

  sdk.registerFunction("mem::get-related", 
    async (data: {
      memoryId: string;
      maxHops?: number;
      minConfidence?: number;
    }) => {
      const maxHops = Math.min(data.maxHops ?? 2, 5);
      const MAX_VISITED = 500;
      const rawMinConf = Number(data.minConfidence);
      const minConfidence = Number.isFinite(rawMinConf)
        ? Math.max(0, Math.min(1, rawMinConf))
        : 0;

      const allRelations = await collectAll<MemoryRelation>(kv, KV.relations)
        .catch(() => []);

      const visited = new Set<string>();
      const result: Array<{
        memory: Memory;
        hop: number;
        confidence: number;
      }> = [];
      const directLinks = (m: Memory) => [...(m.relatedIds ?? []), ...(m.supersedes ?? []), ...(m.parentId ? [m.parentId] : [])];
      const live = new Map<string, LiveEndpoint>();
      const queue: Array<{ id: string; hop: number; from?: LiveEndpoint }> = [
        { id: data.memoryId, hop: 0 },
      ];

      while (queue.length > 0 && visited.size < MAX_VISITED) {
        const current = queue.shift()!;
        if (visited.has(current.id) || current.hop > maxHops) continue;
        const memory = await kv.get<Memory>(KV.memories, current.id);
        const hold = memory ? await accessHold(kv, current.id) : null;
        if (!memory || blocksAccess(hold, memory)) { visited.add(current.id); continue; }
        const endpoint = {row: memory, held: hold ? await heldLinkTags(kv, memory, hold) : undefined};
        const adjacent = allRelations.filter(r => r.sourceId === current.id || r.targetId === current.id);
        if (current.from) {
          const from = current.from;
          const prior = from.row;
          const pair = adjacent.filter(r => r.sourceId === prior.id || r.targetId === prior.id);
          const declared = ownsVersion(endpoint, from);
          // Legacy relatedIds still work on ordinary rows. An explicit
          // owner mismatch cannot be bypassed via the cached ID list.
          const cachedProject = prior.relatedProjects?.[current.id];
          // Before owner tags, evolve copied relatedIds without copying the
          // relation row. The reverse link still points to the older version.
          const legacyLink = () => !hold && !from.held && (
            (memory.project || "global") === (prior.project || "global") ||
            memory.relatedIds?.some(id => id === prior.id || prior.supersedes?.includes(id))
          );
          const cached = !pair.length && prior.relatedIds?.includes(current.id) &&
            (cachedProject !== undefined ? ownsLink(endpoint, cachedProject) : legacyLink());
          if (!declared && !cached && !pair.some(r => ownedRelation(r, from, endpoint))) continue;
        }
        visited.add(current.id);
        live.set(current.id, endpoint);

        if (current.hop > 0) {
          const matchingRelations = adjacent.filter(r => {
            const other = live.get(r.sourceId === current.id ? r.targetId : r.sourceId);
            return other && ownedRelation(r, endpoint, other);
          });
          const confidence =
            matchingRelations.length > 0
              ? Math.max(...matchingRelations.map((r) => r.confidence ?? 0.5))
              : 0.5;
          if (confidence >= minConfidence) {
            result.push({ memory, hop: current.hop, confidence });
          }
        }

        const kvLinked = adjacent
          .map((r) => (r.sourceId === current.id ? r.targetId : r.sourceId));

        const allLinks = [
          ...new Set([...directLinks(memory), ...kvLinked]),
        ];

        for (const nextId of allLinks) {
          if (!visited.has(nextId)) {
            queue.push({ id: nextId, hop: current.hop + 1, from: endpoint });
          }
        }
      }

      result.sort((a, b) => b.confidence - a.confidence);

      void recordAccessBatch(
        kv,
        result.map((r) => r.memory.id),
      );

      logger.info("Related memories retrieved", {
        memoryId: data.memoryId,
        found: result.length,
      });
      return { results: result };
    },
  );
}
