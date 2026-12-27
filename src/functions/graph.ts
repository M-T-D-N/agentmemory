import { getGraphIndexStatus } from "../state/graph-retrieval-index.js";
import { persistGraphRecords, resolveGraphName } from "../state/graph-ingestion.js";
import { backfillPromotedEdges, queryGraphIndex, type IndexedGraphQuery } from "./graph-index-query.js";
import { isLegacyGraphState, pinGraphState, resetGraphGeneration } from "../state/graph-generation.js";
import type { IIIClient } from "iii-sdk";
import type {
  GraphCoverage,
  GraphNode,
  GraphEdge,
  GraphQueryResult,
  GraphSnapshot,
  CompressedObservation,
  MemoryProvider,
  Session,
} from "../types.js";
import { lookupObservationSession } from "../state/obs-index.js";
import { KV, generateId } from "../state/schema.js";
import type { StateKV } from "../state/kv.js";
import { collectAll } from "../state/kv.js";
import { withKeyedLock } from "../state/keyed-mutex.js";
import { GRAPH_EXTRACTION_SYSTEM } from "../prompts/graph-extraction.js";
import { answerBlocks, answerText, blankComments, decodeXmlText, escapeXml } from "../prompts/xml.js";
import { withinDeadline, withLlmDeadline } from "../providers/_fetch.js";
import {
  batchForGraphPrompt,
  graphInputText,
  batchWithoutPrompt,
  graphWork,
  markGraphCoverage,
  textFingerprint,
  withCleanFields,
  type GraphPassOutcome,
} from "./graph-extraction.js";
import { isGraphExtractionEnabled } from "../config.js";
import { recordAudit, safeAudit } from "./audit.js";
import { logger } from "../logger.js";
import { scrubRecord } from "./privacy.js";
const DEFAULT_GRAPH_QUERY_LIMIT = 500;

const SNAPSHOT_TOP_NODES = DEFAULT_GRAPH_QUERY_LIMIT;
const SNAPSHOT_KEY = "current";

// This deadline applies only to explicitly requested snapshot rebuilds. It leaves
// room for the writes that follow inside the 180 s invocation timeout.
const LIVE_ENUMERATION_BUDGET_MS = 60_000;

export const GRAPH_BUILD_BUDGET_MS = 90_000;
// A batch started within the budget may run this long past it.
const GRAPH_BATCH_GRACE_MS = 60_000;

function withTimeout<T>(p: Promise<T>, ms: number, label: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const t = setTimeout(
      () => reject(new Error(`${label}: exceeded ${ms}ms budget`)),
      ms,
    );
    p.then(
      (v) => {
        clearTimeout(t);
        resolve(v);
      },
      (err) => {
        clearTimeout(t);
        reject(err);
      },
    );
  });
}

function emptySnapshot(): GraphSnapshot {
  return {
    version: 1,
    topNodes: [],
    topEdges: [],
    topDegrees: {},
    selfLinksExcluded: true,
    stats: {
      totalNodes: 0,
      totalEdges: 0,
      nodesByType: {},
      edgesByType: {},
    },
    updatedAt: new Date(0).toISOString(),
    dirty: true,
  };
}

async function readSnapshot(kv: StateKV): Promise<GraphSnapshot | null> {
  try {
    const snap = await kv.get<GraphSnapshot>(KV.graphSnapshot, SNAPSHOT_KEY);
    if (snap && typeof snap === "object" && snap.version === 1) {
      return snap;
    }
    return null;
  } catch (err) {
    logger.warn("Graph snapshot read failed", {
      error: err instanceof Error ? err.message : String(err),
    });
    return null;
  }
}

async function readSnapshotStrict(kv: StateKV): Promise<GraphSnapshot | null> {
  let raw: unknown;
  try {
    raw = await kv.get<unknown>(KV.graphSnapshot, SNAPSHOT_KEY);
  } catch (err) {
    logger.warn("Graph snapshot read failed, retrying once", {
      error: err instanceof Error ? err.message : String(err),
    });
    raw = await kv.get<unknown>(KV.graphSnapshot, SNAPSHOT_KEY);
  }
  if (raw === null || raw === undefined) return null;
  if (typeof raw === "object" && (raw as { version?: unknown }).version === 1) {
    return raw as GraphSnapshot;
  }
  throw new Error(
    `Graph snapshot has unknown schema version: ${JSON.stringify(
      (raw as { version?: unknown }).version,
    )}`,
  );
}

// Links from a node to itself are never shown, so they do not help a node into the
// top list.
function degreesOf(liveEdges: GraphEdge[]): Map<string, number> {
  const degree = new Map<string, number>();
  for (const e of liveEdges) {
    if (e.sourceNodeId === e.targetNodeId) continue;
    degree.set(e.sourceNodeId, (degree.get(e.sourceNodeId) ?? 0) + 1);
    degree.set(e.targetNodeId, (degree.get(e.targetNodeId) ?? 0) + 1);
  }
  return degree;
}

function buildSnapshotFromArrays(
  nodes: GraphNode[],
  edges: GraphEdge[],
): GraphSnapshot {
  const liveNodes = nodes.filter((n) => !n.stale);
  const liveEdges = edges.filter((e) => !e.stale && e.isLatest !== false);
  // topDegrees keeps the per-top-node values for a synchronous re-sort after
  // incremental edge writes.
  const degree = degreesOf(liveEdges);
  const ranked = [...liveNodes]
    .sort((a, b) => (degree.get(b.id) ?? 0) - (degree.get(a.id) ?? 0))
    .slice(0, SNAPSHOT_TOP_NODES);
  const rankedIds = new Set(ranked.map((n) => n.id));
  const topEdges = liveEdges.filter(
    (e) => rankedIds.has(e.sourceNodeId) && rankedIds.has(e.targetNodeId),
  );
  const topDegrees: Record<string, number> = {};
  for (const n of ranked) {
    topDegrees[n.id] = degree.get(n.id) ?? 0;
  }
  const nodesByType: Record<string, number> = {};
  for (const n of liveNodes) {
    nodesByType[n.type] = (nodesByType[n.type] || 0) + 1;
  }
  const edgesByType: Record<string, number> = {};
  for (const e of liveEdges) {
    edgesByType[e.type] = (edgesByType[e.type] || 0) + 1;
  }
  return {
    version: 1,
    topNodes: ranked,
    topEdges,
    topDegrees,
    selfLinksExcluded: true,
    stats: {
      totalNodes: liveNodes.length,
      totalEdges: liveEdges.length,
      nodesByType,
      edgesByType,
    },
    updatedAt: new Date().toISOString(),
    dirty: false,
  };
}

const REBUILD_SAFE_NODE_CEILING = 25000;

function nameIndexKey(type: string, name: string): string {
  return `${type}|${name}`;
}

function edgeIndexKey(
  sourceNodeId: string,
  targetNodeId: string,
  type: string,
): string {
  return `${sourceNodeId}|${targetNodeId}|${type}`;
}

// Mutates `snap` to apply a +1 (or -1) degree delta for nodeId,
// maintaining the top-N ranking. Returns the new degree. Reads /
// writes the per-node degree counter via targeted kv.get/set so we
// never enumerate. Top-N membership flips when:
//   - node's new degree > current min in topNodes AND it's not in
//     topNodes (promote, evict tail if topNodes is full)
//   - node IS in topNodes and its position needs resorting (re-sort
//     topNodes in place)
async function applyDegreeDelta(
  kv: StateKV,
  snap: GraphSnapshot,
  nodeId: string,
  delta: number,
): Promise<number> {
  const prev = (await kv.get<number>(KV.graphNodeDegree, nodeId)) ?? 0;
  const next = Math.max(0, prev + delta);
  await kv.set(KV.graphNodeDegree, nodeId, next);

  const inTop = snap.topNodes.findIndex((n) => n.id === nodeId);
  if (inTop !== -1) {
    // Cache the new degree in topDegrees so the comparator runs
    // synchronously over numbers, not async kv.get calls. Re-sort
    // descending by degree.
    snap.topDegrees[nodeId] = next;
    snap.topNodes.sort(
      (a, b) =>
        (snap.topDegrees[b.id] ?? 0) - (snap.topDegrees[a.id] ?? 0),
    );
    return next;
  }

  if (snap.topNodes.length < SNAPSHOT_TOP_NODES) {
    // Capacity available — fetch + promote.
    const node = await kv.get<GraphNode>(KV.graphNodes, nodeId);
    if (node && !node.stale) {
      snap.topNodes.push(node);
      snap.topDegrees[node.id] = next;
      snap.topNodes.sort(
        (a, b) =>
          (snap.topDegrees[b.id] ?? 0) - (snap.topDegrees[a.id] ?? 0),
      );
    }
    return next;
  }

  // topNodes is full; the cutoff is the tail's cached degree.
  const tailEntry = snap.topNodes[snap.topNodes.length - 1];
  if (!tailEntry) return next;
  const tailDegree = snap.topDegrees[tailEntry.id] ?? 0;
  if (next > tailDegree) {
    const node = await kv.get<GraphNode>(KV.graphNodes, nodeId);
    if (node && !node.stale) {
      const evicted = snap.topNodes.pop();
      if (evicted) delete snap.topDegrees[evicted.id];
      snap.topNodes.push(node);
      snap.topDegrees[node.id] = next;
      snap.topNodes.sort(
        (a, b) =>
          (snap.topDegrees[b.id] ?? 0) - (snap.topDegrees[a.id] ?? 0),
      );
    }
  }
  return next;
}

export const MAX_GRAPH_SOURCE_OBSERVATIONS = 32;

export function boundSources(existing: string[], incoming: string[]): string[] {
  const merged = new Set(existing);
  for (const id of incoming) {
    merged.delete(id);
    merged.add(id);
  }
  return [...merged].slice(-MAX_GRAPH_SOURCE_OBSERVATIONS);
}

export function boundRecordSources<R extends object>(record: R): R {
  const sources = (record as { sourceObservationIds?: unknown } | null)?.sourceObservationIds;
  if (!Array.isArray(sources) || sources.length <= MAX_GRAPH_SOURCE_OBSERVATIONS) return record;
  return { ...record, sourceObservationIds: boundSources([], sources as string[]) };
}

// Old exact-name merges could overwrite the source label. Treat remaining
// importer fields as a reason to keep the original identity on legacy rows.
function protectImportedSpelling(node: GraphNode): boolean {
  if (node.graphOrigin) return node.graphOrigin === "graphify";
  const p = node.properties;
  return p?.source === "graphify" || typeof p?.sourceFile === "string" ||
    typeof p?.fileType === "string" || p?.community !== undefined;
}

function mergeNode(
  existing: GraphNode,
  incoming: GraphNode,
  capturedAt: string,
): GraphNode {
  return {
    ...existing,
    sourceObservationIds: boundSources(
      existing.sourceObservationIds ?? [],
      incoming.sourceObservationIds ?? [],
    ),
    properties: { ...existing.properties, ...incoming.properties },
    updatedAt: capturedAt,
  };
}

function mergeEdge(existing: GraphEdge, incoming: GraphEdge): GraphEdge {
  return {
    ...existing,
    sourceObservationIds: boundSources(
      existing.sourceObservationIds ?? [],
      incoming.sourceObservationIds ?? [],
    ),
  };
}

function parseAttrs(raw: string, original?: { name?: string }): Record<string, string> | null {
  const attrs: Record<string, string> = {};
  const attrRegex = /([A-Za-z_][\w:-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')/g;
  let offset = 0;
  for (const match of raw.matchAll(attrRegex)) {
    const [, key, doubleQuoted, singleQuoted] = match;
    if (match.index === offset || raw.slice(offset, match.index).trim() || Object.hasOwn(attrs, key)) return null;
    if (original && key === "name") original.name = (doubleQuoted ?? singleQuoted).trim();
    attrs[key] = decodeXmlText(doubleQuoted ?? singleQuoted);
    offset = match.index + match[0].length;
  }
  return raw.slice(offset).trim() ? null : attrs;
}

const graphNodeTypes = new Set<GraphNode["type"]>([
  "file", "function", "concept", "error", "decision", "pattern", "library",
  "person", "project", "preference", "location", "organization", "event",
]);

const graphEdgeTypes = new Set<GraphEdge["type"]>([
  "uses", "imports", "modifies", "causes", "fixes", "depends_on", "related_to",
  "works_at", "prefers", "blocked_by", "caused_by", "optimizes_for", "rejected",
  "avoids", "located_in", "succeeded_by",
]);

// Sources persist without a session address. A missing or repeated ID cannot identify an input.
function repeatedIds(observations: readonly CompressedObservation[]): Set<string> {
  const seen = new Set<string>();
  const repeated = new Set<string>();
  for (const { id } of observations) {
    if (!id || typeof id !== "string" || seen.has(id)) repeated.add(id);
    seen.add(id);
  }
  return repeated;
}

// Every graph write costs a round trip per posting it touches, so a repeated
// mention that changes nothing, not even the order that trimming relies on, is
// left alone.
function addsNothing(
  existing: { sourceObservationIds?: string[]; properties?: Record<string, unknown> },
  incoming: { sourceObservationIds?: string[]; properties?: Record<string, unknown> },
): boolean {
  const sources = existing.sourceObservationIds ?? [];
  const merged = boundSources(sources, incoming.sourceObservationIds ?? []);
  return merged.length === sources.length && merged.every((id, index) => id === sources[index]) &&
    Object.entries(incoming.properties ?? {}).every(([key, value]) => existing.properties?.[key] === value);
}

// Only a single encoded spelling may lend citations. Multiple encoded
// variants still allow independent historical proof unless a raw claim competes.
type LegacySpellings = Map<string, { spelling: string; sources: Set<string> } | "raw" | "variants" | "mixed">;

function parseGraphXml(
  response: string,
  observationIds: string[],
  heuristicNodes: readonly GraphNode[] = [],
  aliases: readonly GraphNode[] = [],
): {
  nodes: GraphNode[];
  edges: GraphEdge[];
  malformed: boolean;
  legacyNames: LegacySpellings;
  hasDeclaration: boolean;
} {
  const xml = answerText(response, "entities", "relationships");
  const nodes: GraphNode[] = [];
  const edges: GraphEdge[] = [];
  const now = new Date().toISOString();
  const idByRef = new Map(observationIds.map((id, index) => [String(index + 1), id]));
  let malformed = false;

  const citedSources = (attrs: Record<string, string>): string[] => {
    // Stored IDs may contain CSV delimiters or whitespace. Only split the batch-local references.
    if (attrs.source_observation_ids !== undefined) return [];
    // Legacy single-observation responses have only one possible input source.
    const citation = attrs.source_refs ?? (observationIds.length === 1 ? "1" : "");

    const ids = new Set<string>();
    for (const ref of citation.split(",")) {
      const id = idByRef.get(ref.trim());
      if (typeof id !== "string" || id.length === 0) return [];
      ids.add(id);
    }
    return [...ids];
  };

  const observed = [...heuristicNodes, ...aliases];
  const legacyNames: LegacySpellings = new Map();
  const declarations: GraphNode[] = [];
  const uncitedTypes = new Map<string, Set<string>>();
  const invalidCitations = new Set<string>();
  const addEntity = (rawAttrs: string, propsBlock = ""): void => {
    const original: { name?: string } = {};
    const attrs = parseAttrs(rawAttrs, original);
    const type = attrs?.type as GraphNode["type"] | undefined;
    const name = attrs?.name?.trim();
    if (!attrs || !name) {
      malformed = true;
      return;
    }
    const sourceObservationIds = citedSources(attrs);
    if (!sourceObservationIds.length && (attrs.source_refs !== undefined || attrs.source_observation_ids !== undefined)) {
      invalidCitations.add(name);
      malformed = true;
      return;
    }
    if (!type) {
      malformed = true;
      return;
    }
    if (!graphNodeTypes.has(type) || !sourceObservationIds.length) {
      const types = uncitedTypes.get(name) ?? new Set<string>();
      uncitedTypes.set(name, types.add(type));
      // An uncited declaration can be a type hint for an independently observed endpoint.
      if (!graphNodeTypes.has(type) ||
          !observed.some(node => node.name === name && node.type === type)) malformed = true;
      return;
    }
    // File observations use literal paths. Even a shared observation
    // cannot establish that an independently stored path was encoded.
    const key = nameIndexKey(type, name);
    const known = legacyNames.get(key);
    if (type === "file" || !original.name || original.name === name) {
      // A raw declaration of the decoded name is a competing spelling,
      // regardless of which one was encountered first.
      legacyNames.set(key, known === undefined || known === "raw" ? "raw" : "mixed");
    } else if (known === "raw" || known === "mixed") {
      legacyNames.set(key, "mixed");
    } else {
      // Only citations for this encoded spelling can identify its old row.
      // Different encodings of the same name make that repair ambiguous.
      const spelling = scrubRecord(original.name);
      if (known === undefined) legacyNames.set(key, { spelling, sources: new Set(sourceObservationIds) });
      else if (known !== "variants" && known.spelling === spelling) {
        for (const id of sourceObservationIds) known.sources.add(id);
      } else legacyNames.set(key, "variants");
    }
    const properties: Record<string, string> = {};
    for (const match of propsBlock.matchAll(/<property\b([^<>]*)>([^<]*)<\/property\s*>/g)) {
      const key = parseAttrs(match[1])?.key;
      if (key) properties[key] = decodeXmlText(match[2]);
    }
    const declaration: GraphNode = { id: generateId("gn"), type, name, graphOrigin: "model",
      properties, sourceObservationIds, createdAt: now };
    declarations.push(declaration);
    nodes.push(declaration);
  };

  // Stop at the next tag even if the current one has no closing bracket.
  const entityBody = /((?:[^<]|<(?!\/?(?:entity|relationship)\b))*)<\/entity\s*>/y;
  for (const match of xml.matchAll(/<entity\b([^<>]*?)(\/?>|(?=<|$))/g)) {
    if (match[2] === "/>") {
      addEntity(match[1]);
      continue;
    }
    entityBody.lastIndex = match.index + match[0].length;
    const body = match[2] && entityBody.exec(xml);
    if (body) addEntity(match[1], body[1]);
    else if (match[1].trim()) malformed = true;
  }

  type Candidate = { node: GraphNode; sources: Set<string> };
  const candidates = new Map<string, Map<string, Candidate>>();
  const canonical = new Map(heuristicNodes.map(node => [node.id, node]));
  const addCandidate = (spelling: string, node: GraphNode, id: string) => {
    const byId = candidates.get(spelling) ?? new Map<string, Candidate>();
    const candidate = byId.get(node.id) ?? { node, sources: new Set<string>() };
    candidate.sources.add(id);
    byId.set(node.id, candidate);
    candidates.set(spelling, byId);
  };
  const localOwners = new Map<string, Map<string, GraphNode>>();
  for (const entry of observed) {
    const key = nameIndexKey(entry.type, entry.name);
    // An exact spelling in another observation cannot take over this alias.
    const owner = canonical.get(entry.id) ?? entry;
    const owners = localOwners.get(key) ?? new Map<string, GraphNode>();
    localOwners.set(key, owners);
    for (const id of entry.sourceObservationIds) {
      addCandidate(entry.name, owner, id);
      owners.set(id, owner);
    }
  }

  // A model declaration can cite several observations whose aliases
  // resolve differently. Never publish a local alias as a global spelling.
  const declaredOwners = new Map(heuristicNodes.map(node => [nameIndexKey(node.type, node.name), node]));
  const resolved: GraphNode[] = [];
  for (const node of nodes) {
    const key = nameIndexKey(node.type, node.name);
    const groups = new Map<string, GraphNode>();
    for (const id of node.sourceObservationIds) {
      const owner = localOwners.get(key)?.get(id) ?? declaredOwners.get(key) ?? node;
      if (owner === node) declaredOwners.set(key, node);
      const group = groups.get(owner.id) ?? { ...node, id: owner.id, name: owner.name, sourceObservationIds: [] };
      group.sourceObservationIds.push(id);
      groups.set(owner.id, group);
      addCandidate(node.name, owner, id);
    }
    resolved.push(...groups.values());
  }

  const relationshipEnd = /\s*<\/relationship\s*>/y;
  for (const match of xml.matchAll(/<relationship\b([^<>]*?)(\/?>|(?=<|$))/g)) {
    if (match[2] !== "/>") {
      relationshipEnd.lastIndex = match.index + match[0].length;
      if (!match[2] || !relationshipEnd.test(xml)) {
        if (match[1].trim()) malformed = true;
        continue;
      }
    }
    const attrs = parseAttrs(match[1]);
    const type = attrs?.type as GraphEdge["type"] | undefined;
    const sourceName = attrs?.source?.trim();
    const targetName = attrs?.target?.trim();
    const sourceObservationIds = attrs ? citedSources(attrs) : [];
    if (!attrs || !type || !graphEdgeTypes.has(type) || !sourceName || !targetName || !sourceObservationIds.length) {
      malformed = true;
      continue;
    }
    const parsedWeight = parseFloat(attrs["weight"] ?? "");
    const weight = Number.isFinite(parsedWeight) ? parsedWeight : 0.5;

    const endpoints = (name: string): Candidate[] => {
      const declared = declarations.filter(node => node.name === name);
      const cited = declared.filter(node => node.sourceObservationIds.some(id => sourceObservationIds.includes(id)));
      const hints = uncitedTypes.get(name);
      const types = cited.length
        ? new Set([...cited.map(node => node.type), ...(hints ?? [])])
        : hints ?? new Set(declared.map(node => node.type));
      if (!cited.length && (types.size > 1 || (!declared.length && invalidCitations.has(name)))) return [];
      return [...(candidates.get(name)?.values() ?? [])].filter(({ node }) => !types.size || types.has(node.type));
    };
    const targets = endpoints(targetName);
    let pair: { source: GraphNode; target: GraphNode; shared: string[] } | undefined;
    let ambiguous = false;
    let distinctEndpoints = false;
    for (const from of endpoints(sourceName)) {
      for (const to of targets) {
        if (from.node.id !== to.node.id) distinctEndpoints = true;
        const shared = sourceObservationIds.filter(id => from.sources.has(id) && to.sources.has(id));
        if (!shared.length) continue;
        if (pair) {
          // Multiple aliases can each refer back to themselves. No possible
          // edge is lost in that case, so a model retry would be pointless.
          if (pair.source.id === pair.target.id && from.node.id === to.node.id) continue;
          ambiguous = true;
          break;
        }
        pair = { source: from.node, target: to.node, shared };
      }
      if (ambiguous) break;
    }
    // Disjoint evidence for distinct owners drops a proposed relationship.
    // Unresolved names and self-links alone still need no model retry.
    if (ambiguous || (!pair && distinctEndpoints)) {
      malformed = true;
      continue;
    }
    if (!pair || pair.source.id === pair.target.id) continue;
    const { source: sourceNode, target: targetNode, shared } = pair;
    edges.push({
      id: generateId("ge"),
      type,
      sourceNodeId: sourceNode.id,
      targetNodeId: targetNode.id,
      weight: Math.max(0, Math.min(1, weight)),
      sourceObservationIds: shared,
      createdAt: now,
    });
  }

  // Only a literal claim on the exact old spelling can veto its repair.
  // Several distinct literals can decode to the same destination.
  for (const entry of [...observed, ...nodes]) {
    const decoded = decodeXmlText(entry.name);
    if (decoded === entry.name) continue;
    const key = nameIndexKey(entry.type, decoded);
    const candidate = legacyNames.get(key);
    if (typeof candidate === "object" && candidate.spelling === scrubRecord(entry.name)) legacyNames.delete(key);
  }
  return { nodes: resolved, edges, malformed, legacyNames, hasDeclaration: declarations.length > 0 };
}

const HEURISTIC_EDGE_WEIGHT = 0.4;
const MAX_HEURISTIC_EDGES_PER_OBS = 12;

export function extractGraphHeuristics(
  observations: CompressedObservation[],
): { nodes: GraphNode[]; edges: GraphEdge[]; conceptAliases: GraphNode[] } {
  const conceptAliases: GraphNode[] = [];
  const repeated = repeatedIds(observations);
  const now = new Date().toISOString();
  const nodes: GraphNode[] = [];
  const nodeByKey = new Map<string, GraphNode>();
  const edges: GraphEdge[] = [];
  const edgeByPair = new Map<string, GraphEdge>();

  const nodeFor = (
    type: GraphNode["type"],
    name: string,
    obsId: string,
  ): GraphNode | null => {
    const trimmed = name.trim();
    if (!trimmed) return null;
    const key = nameIndexKey(type, trimmed);
    let node = nodeByKey.get(key);
    if (!node) {
      node = {
        id: generateId("gn"),
        type,
        name: trimmed,
        properties: {},
        sourceObservationIds: [obsId],
        createdAt: now,
      };
      nodeByKey.set(key, node);
      nodes.push(node);
    } else if (!node.sourceObservationIds.includes(obsId)) {
      node.sourceObservationIds.push(obsId);
    }
    return node;
  };

  for (const obs of observations) {
    if (!obs.id || repeated.has(obs.id)) continue;
    let budget = MAX_HEURISTIC_EDGES_PER_OBS;
    const link = (a: GraphNode | null, b: GraphNode | null): void => {
      if (!a || !b || a.id === b.id) return;
      const pair = a.id < b.id ? `${a.id}|${b.id}` : `${b.id}|${a.id}`;
      const existing = edgeByPair.get(pair);
      if (existing) {
        if (!existing.sourceObservationIds.includes(obs.id)) {
          existing.sourceObservationIds.push(obs.id);
        }
        return;
      }
      if (budget <= 0) return;
      budget -= 1;
      const edge: GraphEdge = {
        id: generateId("ge"),
        type: "related_to",
        sourceNodeId: a.id,
        targetNodeId: b.id,
        weight: HEURISTIC_EDGE_WEIGHT,
        sourceObservationIds: [obs.id],
        createdAt: now,
      };
      edgeByPair.set(pair, edge);
      edges.push(edge);
    };

    const fileNodes = (obs.files ?? []).map((f) =>
      nodeFor("file", f, obs.id),
    );
    // Fold aliases only inside one observation. Never transfer evidence between spellings.
    const aliases = new Map<string, GraphNode | null>();
    const conceptNodes = (obs.concepts ?? []).map((concept) => {
      const key = concept.trim().toLowerCase();
      if (!aliases.has(key)) aliases.set(key, nodeFor("concept", concept, obs.id));
      const node = aliases.get(key)!;
      // The alias is evidence for this row only, never another persisted node.
      if (node && node.name !== concept.trim()) {
        conceptAliases.push({ ...node, name: concept.trim(), sourceObservationIds: [obs.id] });
      }
      return node;
    });

    for (const concept of conceptNodes) {
      for (const file of fileNodes) link(concept, file);
    }
    for (let i = 0; i + 1 < conceptNodes.length; i++) {
      link(conceptNodes[i], conceptNodes[i + 1]);
    }
    for (let i = 0; i + 1 < fileNodes.length; i++) {
      link(fileNodes[i], fileNodes[i + 1]);
    }
  }

  return { nodes, edges, conceptAliases };
}

// Older model replies stored XML entities verbatim. Do not reinterpret literal
// paths, Graphify symbols, or spellings that no longer have verifiable evidence.
async function confirmsModelSpelling(kv: StateKV, prior: GraphNode, name: string) {
  let confirmed = false;
  const sources = prior.sourceObservationIds;
  if (!Array.isArray(sources) || sources.length > MAX_GRAPH_SOURCE_OBSERVATIONS) return false;
  for (const id of sources) {
    const session = await lookupObservationSession(kv, id);
    if (!session) return false;
    const row = await kv.get<CompressedObservation>(KV.observations(session), id);
    if (!row || row.id !== id || row.sessionId !== session) return false;
    const clean = withCleanFields(row);
    const text = [clean.title, clean.narrative, ...clean.concepts, ...clean.files];
    if (text.some(value => value.includes(prior.name))) return false;
    if (!text.some(value => value.includes(name))) continue;
    const entry = (await kv.get<GraphCoverage>(KV.graphCoverage, session))?.observations?.[id];
    if (!entry?.llm || entry.text !== textFingerprint(clean)) return false;
    confirmed = true;
  }
  return confirmed;
}

async function reconcileModelSpellings(kv: StateKV, nodes: GraphNode[], legacyNames?: LegacySpellings, resetAt?: string) {
  const functions = new Set(nodes.filter(n => n.type === "function").map(n => n.name));
  let renamed = 0;
  for (const name of functions) {
    if (legacyNames?.get(nameIndexKey("function", name)) === "mixed") continue;
    const encoded = escapeXml(name);
    if (encoded === name || await resolveGraphName(kv, "function", name, resetAt)) continue;
    // XML attributes may leave the quote that is not the delimiter unescaped.
    // Only verified model spellings compete for the original identity.
    const spellings = new Set([encoded, encoded.replaceAll("&apos;", "'"), encoded.replaceAll("&quot;", '"')]);
    spellings.delete(name);
    const candidates: GraphNode[] = [];
    for (const spelling of spellings) {
      if (functions.has(spelling)) continue;
      const prior = await resolveGraphName(kv, "function", spelling, resetAt);
      if (prior && !prior.literalName && !protectImportedSpelling(prior) &&
          await confirmsModelSpelling(kv, prior, name)) candidates.push(prior);
    }
    const prior = candidates[0];
    if (candidates.length !== 1 || !prior) continue;
    // Each rename gets a single-overview journal and an incremental Mesh revision.
    // A crash before the next merge must not make a literal entity decodable again.
    const renamedNode = { ...prior, name, updatedAt: new Date().toISOString() };
    if (decodeXmlText(name) !== name) renamedNode.literalName = true;
    await persistGraphRecords(kv, [renamedNode], []);
    renamed++;
  }
  return renamed;
}

export async function persistGraphDelta(
  kv: StateKV,
  rawNodes: GraphNode[],
  rawEdges: GraphEdge[],
  options: { fromModel?: boolean } = {},
): Promise<{ newNodeCount: number; newEdgeCount: number }> {
  return persistExtractedGraph(kv, rawNodes, rawEdges, undefined, [], options);
}

async function persistExtractedGraph(
  kv: StateKV,
  rawNodes: GraphNode[],
  rawEdges: GraphEdge[],
  legacyNames?: LegacySpellings,
  observations: readonly CompressedObservation[] = [],
  options: { fromModel?: boolean } = {},
): Promise<{ newNodeCount: number; newEdgeCount: number }> {
  kv = await pinGraphState(kv);
  const nodes = rawNodes.map((node) => scrubRecord(node));
  const edges = rawEdges.map((edge) => scrubRecord(edge));
  return withKeyedLock("graph:persist", async () => {
    let snap = (await readSnapshotStrict(kv)) ?? emptySnapshot();
    const legacyResetAt = await isLegacyGraphState(kv) ? snap.resetAt : undefined;
    if (options.fromModel && await reconcileModelSpellings(kv, nodes, legacyNames, legacyResetAt)) {
      snap = (await readSnapshotStrict(kv)) ?? emptySnapshot();
    }
    const capturedAt = new Date().toISOString();
    let newNodeCount = 0;
    let newEdgeCount = 0;
    // Merge-only batches mutate cached topNodes/topEdges entries without
    // changing the counts; track that separately so the snapshot still persists.
    let snapMutated = false;
    const newEdgesForTopCheck: GraphEdge[] = [];
    const known = new Set(snap.topNodes.map(n => n.id));
    // When a freshly-minted node merges into an existing row via the name
    // index, edges in the same batch still reference the fresh id. Remap edge
    // endpoints to the persisted ids so edges never dangle and re-runs hit the
    // same edge-index key instead of duplicating.
    const idRemap = new Map<string, string>();

    // A caller can provide observations inline. Only a stored observation
    // with the same graph input may authorize changing an existing identity.
    const verified = new Map<string, boolean>();
    async function sharesStoredSource(candidate: GraphNode, sources: Set<string>) {
      for (const row of observations) {
        if (!sources.has(row.id) || !candidate.sourceObservationIds?.includes(row.id) ||
            typeof row.sessionId !== "string" || !row.sessionId) continue;
        if (!verified.has(row.id)) {
          const saved = await kv.get<CompressedObservation>(KV.observations(row.sessionId), row.id);
          verified.set(row.id, !!saved && saved.id === row.id && saved.sessionId === row.sessionId &&
            graphInputText(withCleanFields(saved)) === graphInputText(row));
        }
        if (verified.get(row.id)) return true;
      }
      return false;
    }

    for (const node of nodes) {
      const indexKey = nameIndexKey(node.type, node.name);
      let existing = await resolveGraphName(kv, node.type, node.name, legacyResetAt);
      const claim = legacyNames?.get(indexKey);
      const legacy = typeof claim === "object" ? claim : undefined;
      const original = legacy?.spelling;
      const legacyKey = original && nameIndexKey(node.type, original);
      // Only repair a spelling seen in this XML response, with shared
      // evidence and no literal spelling in the batch. Never decode a
      // stored name a second time or conflate unrelated literal filenames.
      let repair: string | undefined;
      if (legacy && legacyKey && legacyKey !== indexKey) {
        const candidate = await resolveGraphName(kv, node.type, legacy.spelling, legacyResetAt, node.name);
        if (candidate && (!existing || existing.id === candidate.id) &&
            (candidate.name === node.name || (!candidate.literalName && !protectImportedSpelling(candidate))) &&
            await sharesStoredSource(candidate, legacy.sources)) {
          existing = candidate;
          repair = legacyKey;
        }
      }

      if (existing) {
        idRemap.set(node.id, existing.id);
        // An exact match can contribute unverified source IDs. Protect the
        // spelling in the same write so those IDs cannot authorize a rename.
        const literal = node.literalName || decodeXmlText(node.name) !== node.name;
        // Ambiguous legacy metadata can veto a rename without establishing
        // ownership. Only the import path or its old marker pins the label.
        const imported = node.graphOrigin === "graphify" || existing.graphOrigin === "graphify" ||
          (!existing.graphOrigin && existing.properties?.source === "graphify");
        const incoming = imported && node.properties?.source !== undefined
          ? { ...node, properties: { ...node.properties, source: "graphify" } } : node;
        const origin = imported ? "graphify" : existing.graphOrigin ??
          (protectImportedSpelling(existing) ? undefined : incoming.graphOrigin);
        if (!repair && (!literal || existing.literalName) && origin === existing.graphOrigin && addsNothing(existing, incoming)) continue;
        const merged = mergeNode(existing, incoming, capturedAt);
        if (origin) merged.graphOrigin = origin;
        if (literal) merged.literalName = true;
        if (repair) {
          // The ingestion journal covers the row, both name memberships
          // and the overview. Include earlier writes from this extraction
          // before ingestion takes its own snapshot under graph:persist.
          if (newNodeCount || snapMutated) {
            snap.updatedAt = capturedAt;
            await kv.set(KV.graphSnapshot, SNAPSHOT_KEY, snap);
          }
          await persistGraphRecords(kv, [{ ...merged, name: node.name }], []);
          // Older workers could leave an extra key after writing the row.
          if (existing.name === node.name && await kv.get(KV.graphNameIndex, repair) === existing.id) {
            await kv.delete(KV.graphNameIndex, repair);
          }
          snap = (await readSnapshotStrict(kv)) ?? emptySnapshot();
          continue;
        }
        await kv.set(KV.graphNodes, existing.id, merged);
        // Update topNodes entry if present so a stale clone isn't
        // returned from the snapshot fast path.
        const topIdx = snap.topNodes.findIndex((n) => n.id === existing!.id);
        if (topIdx !== -1) {
          snap.topNodes[topIdx] = merged;
          snapMutated = true;
        }
      } else {
        node.sourceObservationIds = boundSources([], node.sourceObservationIds ?? []);
        await kv.set(KV.graphNodes, node.id, node);
        await kv.set(KV.graphNameIndex, indexKey, node.id);
        await kv.set(KV.graphNodeDegree, node.id, 0);
        snap.stats.totalNodes += 1;
        snap.stats.nodesByType[node.type] =
          (snap.stats.nodesByType[node.type] ?? 0) + 1;
        newNodeCount += 1;
        known.add(node.id);
        if (snap.topNodes.length < SNAPSHOT_TOP_NODES) {
          // Degree 0 still beats an empty slot — sit at the tail
          // until edges arrive and promote.
          snap.topNodes.push(node);
          snap.topDegrees[node.id] = 0;
        }
      }
    }

    for (const rawEdge of edges) {
      const edge: GraphEdge = {
        ...rawEdge,
        sourceNodeId: idRemap.get(rawEdge.sourceNodeId) ?? rawEdge.sourceNodeId,
        targetNodeId: idRemap.get(rawEdge.targetNodeId) ?? rawEdge.targetNodeId,
      };
      const eKey = edgeIndexKey(edge.sourceNodeId, edge.targetNodeId, edge.type);
      // "related_to" has no direction: a batch that names the pair in the other
      // order means the same link.
      const existingId = await kv.get<string>(KV.graphEdgeKey, eKey) ??
        (edge.type === "related_to"
          ? await kv.get<string>(KV.graphEdgeKey, edgeIndexKey(edge.targetNodeId, edge.sourceNodeId, edge.type))
          : null);

      let existing: GraphEdge | null = null;
      if (existingId) {
        existing = await kv.get<GraphEdge>(KV.graphEdges, existingId);
        if (
          existing &&
          legacyResetAt &&
          typeof existing.createdAt === "string" &&
          existing.createdAt < legacyResetAt
        ) {
          existing = null;
        }
      }

      if (existing) {
        if (addsNothing(existing, edge)) continue;
        const merged = mergeEdge(existing, edge);
        await kv.set(KV.graphEdges, existing.id, merged);
        // Replace cached topEdges entry too if present.
        const topIdx = snap.topEdges.findIndex((e) => e.id === existing!.id);
        if (topIdx !== -1) {
          snap.topEdges[topIdx] = merged;
          snapMutated = true;
        }
      } else {
        edge.sourceObservationIds = boundSources([], edge.sourceObservationIds ?? []);
        await kv.set(KV.graphEdges, edge.id, edge);
        await kv.set(KV.graphEdgeKey, eKey, edge.id);
        snap.stats.totalEdges += 1;
        snap.stats.edgesByType[edge.type] =
          (snap.stats.edgesByType[edge.type] ?? 0) + 1;
        newEdgeCount += 1;
        if (!snap.selfLinksExcluded || edge.sourceNodeId !== edge.targetNodeId) {
          await applyDegreeDelta(kv, snap, edge.sourceNodeId, +1);
          await applyDegreeDelta(kv, snap, edge.targetNodeId, +1);
        }
        newEdgesForTopCheck.push(edge);
      }
    }

    if (newEdgesForTopCheck.length) {
      const ids = new Set(snap.topNodes.map(n => n.id));
      const topEdges = new Map<string, GraphEdge>();
      for (const edge of [...snap.topEdges, ...newEdgesForTopCheck]) {
        if (ids.has(edge.sourceNodeId) && ids.has(edge.targetNodeId)) topEdges.set(edge.id, edge);
      }
      // Existing nodes entering the ranking can have links predating this batch.
      const promoted = [...ids].filter(id => !known.has(id));
      if (promoted.length && !await backfillPromotedEdges(kv, ids, promoted, topEdges).catch(() => false)) {
        snap.sampleIncomplete = true;
      }
      snap.topEdges = [...topEdges.values()];
    }

    if (newNodeCount > 0 || newEdgeCount > 0 || snapMutated) {
      snap.updatedAt = capturedAt;
      snap.dirty = false;
      await kv.set(KV.graphSnapshot, SNAPSHOT_KEY, snap);
    }

    return { newNodeCount, newEdgeCount };
  });
}

export interface GraphCompactResult {
  nodesScanned: number;
  nodesTrimmed: number;
  edgesScanned: number;
  edgesTrimmed: number;
  historyScanned: number;
  historyTrimmed: number;
  idsRemoved: number;
  snapshotTrimmed: boolean;
  total?: number;
  nextOffset: number | null;
}

export type GraphCompactScope = "nodes" | "edges" | "history" | "snapshot";

export interface GraphCompactOptions {
  scope?: GraphCompactScope;
  offset?: number;
  limit?: number;
  dryRun?: boolean;
}

export const COMPACT_SCOPES: readonly GraphCompactScope[] = ["nodes", "edges", "history", "snapshot"];

export async function compactGraphProvenance(
  kv: StateKV,
  opts: GraphCompactOptions = {},
): Promise<GraphCompactResult> {
  kv = await pinGraphState(kv);
  const { scope } = opts;
  if (scope !== undefined && !COMPACT_SCOPES.includes(scope)) {
    throw new Error(`unknown compact scope: ${String(scope)}`);
  }
  const offset = opts.offset ?? 0;
  const dryRun = opts.dryRun === true;
  const limit = opts.limit ?? Number.POSITIVE_INFINITY;
  if (!Number.isInteger(offset) || offset < 0) {
    throw new Error(`compact offset must be a non-negative integer: ${String(opts.offset)}`);
  }
  if (!(limit === Number.POSITIVE_INFINITY || (Number.isInteger(limit) && limit > 0))) {
    throw new Error(`compact limit must be a positive integer: ${String(opts.limit)}`);
  }

  const result: GraphCompactResult = {
    nodesScanned: 0,
    nodesTrimmed: 0,
    edgesScanned: 0,
    edgesTrimmed: 0,
    historyScanned: 0,
    historyTrimmed: 0,
    idsRemoved: 0,
    snapshotTrimmed: false,
    nextOffset: null,
  };

  const trimScope = async <R extends { sourceObservationIds: string[] }>(
    listIds: () => Promise<unknown[]>,
    recordScope: string,
  ): Promise<{ scanned: number; trimmed: number }> => {
    const allIds = [...new Set(await listIds())]
      .filter((id): id is string => typeof id === "string")
      .sort();
    const end = Math.min(allIds.length, offset + limit);
    result.total = allIds.length;
    result.nextOffset = end < allIds.length ? end : null;
    let scanned = 0;
    let trimmed = 0;
    for (const id of allIds.slice(offset, end)) {
      await withKeyedLock("graph:persist", async () => {
        const record = await kv.get<R>(recordScope, id);
        if (!record) return;
        scanned += 1;
        const sources = record.sourceObservationIds ?? [];
        if (sources.length <= MAX_GRAPH_SOURCE_OBSERVATIONS) return;
        const bounded = boundSources([], sources);
        result.idsRemoved += sources.length - bounded.length;
        if (!dryRun) await kv.set(recordScope, id, { ...record, sourceObservationIds: bounded });
        trimmed += 1;
      });
    }
    return { scanned, trimmed };
  };

  const trimSnapshot = () =>
    withKeyedLock("graph:persist", async () => {
      const snap = await readSnapshot(kv);
      if (!snap) return;
      const trimList = <R extends { sourceObservationIds: string[] }>(list: R[]) =>
        list.map((r) => {
          const sources = r.sourceObservationIds ?? [];
          if (sources.length <= MAX_GRAPH_SOURCE_OBSERVATIONS) return r;
          result.snapshotTrimmed = true;
          return { ...r, sourceObservationIds: boundSources([], sources) };
        });
      const topNodes = trimList(snap.topNodes);
      const topEdges = trimList(snap.topEdges);
      if (result.snapshotTrimmed && !dryRun) {
        await kv.set(KV.graphSnapshot, SNAPSHOT_KEY, { ...snap, topNodes, topEdges });
      }
    });

  if (scope === undefined || scope === "nodes") {
    const n = await trimScope<GraphNode>(() => kv.list<string>(KV.graphNameIndex), KV.graphNodes);
    result.nodesScanned = n.scanned;
    result.nodesTrimmed = n.trimmed;
  }
  if (scope === undefined || scope === "edges") {
    const e = await trimScope<GraphEdge>(() => kv.list<string>(KV.graphEdgeKey), KV.graphEdges);
    result.edgesScanned = e.scanned;
    result.edgesTrimmed = e.trimmed;
  }
  if (scope === undefined || scope === "history") {
    const h = await trimScope<GraphEdge>(
      async () => (await collectAll<GraphEdge>(kv, KV.graphEdgeHistory)).map((r) => r?.id),
      KV.graphEdgeHistory,
    );
    result.historyScanned = h.scanned;
    result.historyTrimmed = h.trimmed;
  }
  if (scope === undefined || scope === "snapshot") {
    await trimSnapshot();
  }
  if (scope === undefined) {
    delete result.total;
    result.nextOffset = null;
  }
  return result;
}

interface GraphExtractOptions {
  batchSize?: number;
  // After this time only the first batch starts, and not even that one when the
  // caller has made progress elsewhere (`mayStopFirst`).
  deadline?: number;
  mayStopFirst?: boolean;
  // How many of the observations, from the first, were never tried. All when absent.
  fresh?: number;
}

interface GraphBatchResult {
  nodes: number;
  edges: number;
  newNodes: number;
  newEdges: number;
  outcome: GraphPassOutcome;
  partialModel?: boolean;
  llmError?: string;
}

export interface GraphExtractResult {
  success: boolean;
  error?: string;
  nodesAdded: number;
  edgesAdded: number;
  // A failed batch can still contribute individually validated model records.
  llm: boolean;
  llmFailed?: string;
  partialModelBatches?: number;
  batches: number;
  failedBatches: number;
  remaining: number;
}

export interface GraphBuildResult {
  success: boolean;
  busy?: boolean;
  error?: string;
  sessions?: number;
  batches?: number;
  nodes?: number;
  edges?: number;
  failedBatches?: number;
  partialModelBatches?: number;
  // Sessions that this build did not finish, including the busy ones.
  remainingSessions?: number;
  // Sessions skipped because their own extraction was already running.
  busySessions?: number;
  // True when the budget ended first. Pass `cursor`, when there is one, to go on
  // from there instead of reading the finished sessions again.
  truncated?: boolean;
  cursor?: string;
  llm?: boolean;
  llmFailed?: string;
}

export function registerGraphFunction(
  sdk: IIIClient,
  state: StateKV,
  provider: MemoryProvider,
): void {
  const kv = state;
  const llmPassEnabled = () =>
    isGraphExtractionEnabled() && !provider.name.includes("noop");

  async function llmPass(
    prompt: string,
    obsIds: string[],
    heuristicNodes: readonly GraphNode[],
    aliases: readonly GraphNode[],
    hardDeadline?: number,
  ) {
    const call = () => provider.compress(GRAPH_EXTRACTION_SYSTEM, prompt);
    const response = blankComments(hardDeadline === undefined
      ? await call()
      : await withinDeadline(withLlmDeadline(hardDeadline, call), hardDeadline));
    // An empty block is an answer. A refusal, or a block cut off before its first
    // whole entity, is not. A valid declaration can reuse an observed alias.
    const parsed = parseGraphXml(response, obsIds, heuristicNodes, aliases);
    const blocks = answerBlocks(response, "entities", "relationships");
    const last = blocks.filter(({ name }) => name === "entities").at(-1);
    const answered = last
      ? last.complete || parseGraphXml(last.content, obsIds).hasDeclaration
      : blocks.length === 0 && parsed.hasDeclaration;
    if (!answered) throw new Error("The response has no <entities> block");
    return parsed;
  }

  async function extractBatch(
    kv: StateKV,
    batch: CompressedObservation[],
    prompt: string | undefined,
    repeated: Set<string>,
    hardDeadline?: number,
  ): Promise<GraphBatchResult> {
    const obsIds = batch.map((o) => o.id);
    const observations = repeated.size ? batch.filter((row) => !repeated.has(row.id)) : batch;
    let nodes: GraphNode[] = [];
    let edges: GraphEdge[] = [];
    let conceptAliases: GraphNode[] = [];
    let legacyNames: LegacySpellings | undefined;
    try {
      ({ nodes, edges, conceptAliases } = extractGraphHeuristics(observations));
    } catch (err) {
      logger.warn("heuristic graph extraction failed", {
        error: err instanceof Error ? err.message : String(err),
      });
    }

    let outcome: GraphPassOutcome = "heuristic";
    let llmError: string | undefined;
    let partialModel = false;
    if (prompt !== undefined && !observations.length) {
      return { nodes: 0, edges: 0, newNodes: 0, newEdges: 0, outcome: "failed", llmError: "No unambiguous observation IDs" };
    }
    if (prompt !== undefined) {
      try {
        // Keep the numbered positions, even for IDs repeated across batch boundaries.
        const refs = obsIds.map(id => repeated.has(id) ? "" : id);
        const parsed = await llmPass(prompt, refs, nodes, conceptAliases, hardDeadline);
        legacyNames = parsed.legacyNames;
        nodes = nodes.concat(parsed.nodes);
        edges = edges.concat(parsed.edges);
        outcome = parsed.malformed ? "failed" : "llm";
        partialModel = parsed.malformed && (parsed.nodes.length > 0 || parsed.edges.length > 0);
        if (parsed.malformed) llmError = "Invalid graph record or source reference";
      } catch (err) {
        llmError = (err instanceof Error ? err.message : String(err)) || "LLM graph extraction failed";
        // An open breaker refused the call before the provider saw this batch.
        outcome = llmError === "circuit_breaker_open" ? "unavailable" : "failed";
        logger.error("LLM graph extraction failed", { error: llmError, observations: obsIds.length });
      }
    }

    const counts = { nodes: nodes.length, edges: edges.length };
    if (counts.nodes === 0 && counts.edges === 0) return { ...counts, newNodes: 0, newEdges: 0, outcome, llmError };
    // These names are already decoded or came directly from observations.
    // Remember the distinction only where another decode could change one.
    for (const node of nodes) if (decodeXmlText(node.name) !== node.name) node.literalName = true;
    const { newNodeCount, newEdgeCount } = await persistExtractedGraph(kv, nodes, edges, legacyNames, observations, { fromModel: prompt !== undefined });
    await recordAudit(kv, "observe", "mem::graph-extract", obsIds, {
      nodesExtracted: counts.nodes,
      edgesExtracted: counts.edges,
    });
    return { ...counts, newNodes: newNodeCount, newEdges: newEdgeCount, outcome, llmError, partialModel };
  }

  // Each batch is stored before the next one starts, so a run that stops early
  // keeps what it has.
  async function extractAll(
    kv: StateKV,
    observations: CompressedObservation[],
    options: GraphExtractOptions,
    onStored?: (batch: CompressedObservation[], outcome: GraphPassOutcome) => Promise<void>,
  ): Promise<GraphExtractResult> {
    const llmEnabled = llmPassEnabled();
    const repeated = repeatedIds(observations);
    const batches = llmEnabled
      ? batchForGraphPrompt(observations, options.batchSize, repeated)
      : batchWithoutPrompt(observations, options.batchSize);
    const { deadline, mayStopFirst = false } = options;
    // A first batch that has to run gets the full grace even when reading the
    // session used up the budget.
    const hardDeadline = deadline === undefined ? undefined : Math.max(deadline, Date.now()) + GRAPH_BATCH_GRACE_MS;
    const total = { nodes: 0, edges: 0, newNodes: 0, newEdges: 0 };
    let done = 0;
    let handled = 0;
    let failedBatches = 0;
    let partialModelBatches = 0;
    let llmFailed: string | undefined;
    let error: string | undefined;
    let refused = false;
    for (const batch of batches) {
      if ((done > 0 || mayStopFirst) && deadline !== undefined && Date.now() >= deadline) break;
      try {
        const result = await extractBatch(kv, batch.observations, batch.prompt, repeated, hardDeadline);
        for (const key of ["nodes", "edges", "newNodes", "newEdges"] as const) total[key] += result[key];
        if (result.llmError) {
          failedBatches++;
          if (result.partialModel) partialModelBatches++;
          llmFailed ??= result.llmError;
        }
        refused ||= result.outcome === "unavailable";
        await onStored?.(batch.observations, result.outcome);
      } catch (err) {
        error = err instanceof Error ? err.message : String(err);
        logger.error("Graph extraction failed", { error });
        break;
      }
      done++;
      handled += batch.observations.length;
    }
    if (error === undefined && llmFailed && total.nodes === 0 && total.edges === 0) error = llmFailed;
    const summary = {
      nodesAdded: total.nodes,
      edgesAdded: total.edges,
      llm: llmEnabled && !llmFailed,
      ...(llmFailed ? { llmFailed } : {}),
      batches: done,
      failedBatches,
      ...(partialModelBatches ? { partialModelBatches } : {}),
      // While the breaker refuses calls, asking again for tried observations would only
      // hold up the sessions that follow.
      remaining: Math.max(0, (refused ? options.fresh ?? observations.length : observations.length) - handled),
    };
    logger.info("Graph extraction complete", { ...summary, newNodes: total.newNodes, newEdges: total.newEdges });
    return error === undefined ? { success: true, ...summary } : { success: false, error, ...summary };
  }

  const extracting = new Set<string>();

  function extractSession(sessionId: string, options: GraphExtractOptions): Promise<GraphExtractResult> {
    return withKeyedLock(`graph:extract:${sessionId}`, async () => {
      extracting.add(sessionId);
      try {
        const kv = await pinGraphState(state);
        const { known, pending, fresh } = await graphWork(kv, sessionId, llmPassEnabled());
        if (pending.length === 0) {
          return { success: true, nodesAdded: 0, edgesAdded: 0, llm: llmPassEnabled(), batches: 0, failedBatches: 0, remaining: 0 };
        }
        return await extractAll(kv, pending, { ...options, fresh }, (batch, outcome) =>
          markGraphCoverage(kv, sessionId, known, batch, outcome),
        );
      } finally {
        extracting.delete(sessionId);
      }
    });
  }

  sdk.registerFunction("mem::graph-extract",
    async (data: { observations?: CompressedObservation[]; sessionId?: string }) => {
      if (Array.isArray(data?.observations) && data.observations.length > 0) {
        return extractAll(await pinGraphState(state), data.observations.map(withCleanFields), {});
      }
      if (typeof data?.sessionId === "string" && data.sessionId) return extractSession(data.sessionId, {});
      return { success: false, error: "No observations provided" };
    },
  );

  let building = false;
  // Runs until its budget ends and then reports what is left. Sessions are
  // visited in ID order and every call finishes a session or a batch, so a caller
  // that passes the cursor back always reaches the end.
  sdk.registerFunction("mem::graph-build",
    async (data?: { batchSize?: number; budgetMs?: number; cursor?: string }): Promise<GraphBuildResult> => {
      if (building) {
        return { success: false, busy: true, error: "A graph build is already running. Retry when it has finished." };
      }
      building = true;
      try {
        const budgetMs = Math.min(GRAPH_BUILD_BUDGET_MS, data?.budgetMs ?? GRAPH_BUILD_BUDGET_MS);
        const deadline = Date.now() + budgetMs;
        const sessions = (await state.list<Session>(KV.sessions))
          .map((session) => session?.id)
          .filter((id) => typeof id === "string" && id.length > 0)
          .sort();
        const after = data?.cursor;
        const first = after === undefined ? 0 : sessions.filter((id) => id <= after).length;
        let next = first;
        const total = { batches: 0, nodes: 0, edges: 0, failedBatches: 0, busySessions: 0 };
        let partialModelBatches = 0;
        let llmFailed: string | undefined;
        let error: string | undefined;
        for (; next < sessions.length; next++) {
          if (Date.now() >= deadline && next > first) break;
          const sessionId = sessions[next]!;
          if (extracting.has(sessionId)) {
            total.busySessions++;
            continue;
          }
          const result = await extractSession(sessionId, {
            batchSize: data?.batchSize, deadline, mayStopFirst: next > first,
          });
          total.batches += result.batches;
          total.nodes += result.nodesAdded;
          total.edges += result.edgesAdded;
          total.failedBatches += result.failedBatches;
          partialModelBatches += result.partialModelBatches ?? 0;
          llmFailed ??= result.llmFailed;
          // Anything but a provider failure means that the store is in trouble.
          if (!result.success && result.error !== result.llmFailed) error = result.error;
          if (error !== undefined || result.remaining > 0) break;
        }
        const truncated = next < sessions.length;
        const summary = {
          sessions: sessions.length,
          ...total,
          ...(partialModelBatches ? { partialModelBatches } : {}),
          remainingSessions: sessions.length - next + total.busySessions,
          truncated,
          ...(truncated && next > 0 ? { cursor: sessions[next - 1] } : {}),
          llm: llmPassEnabled() && !llmFailed,
          ...(llmFailed ? { llmFailed } : {}),
        };
        return error === undefined ? { success: true, ...summary } : { success: false, error, ...summary };
      } finally {
        building = false;
      }
    },
  );

  sdk.registerFunction("mem::graph-query",
    async (data: IndexedGraphQuery): Promise<GraphQueryResult> => {
      return queryGraphIndex(state, data);
    },
  );

  sdk.registerFunction("mem::graph-stats", async () => {
    const kv = await pinGraphState(state);
    const index = await getGraphIndexStatus(kv);
    if (!index || index.status !== "ready" || index.pending || index.batchPending) {
      return {
        totalNodes: null, totalEdges: null, nodesByType: {}, edgesByType: {},
        fromSnapshot: false, fromIndex: false, available: false, coverage: "unknown",
        warning: "Graph index counts are unavailable. Run agentmemory graph-index status; legacy stores require an explicit migration.",
      };
    }
    return {
      totalNodes: index.nodes, totalEdges: index.edges,
      nodesByType: index.nodesByType, edgesByType: index.edgesByType,
      fromSnapshot: false, fromIndex: true, available: true,
      coverage: index.incompleteRecords ? "partial" : "complete",
      updatedAt: index.updatedAt,
      ...(index.incompleteRecords || index.otherTypes ? {
        warning: "Counts describe indexed live records; oversized projections may be incomplete and unrecognized types are grouped under other.",
      } : {}),
    };
  });

  sdk.registerFunction(
    "mem::graph-snapshot-rebuild",
    async (data?: { force?: boolean }) => {
      const kv = await pinGraphState(state);
      const started = Date.now();
      const forceRebuild = data?.force === true;
      try {
        const existing = await readSnapshot(kv);
        if (!existing && !forceRebuild) {
          logger.warn("Graph snapshot rebuild refused: no prior snapshot", {
            hint: "legacy corpus or empty store",
          });
          return {
            success: false,
            legacyCorpus: true,
            error:
              "No prior snapshot found. Rebuild would call kv.list on " +
              "KV.graphNodes/Edges, which heartbeat-crashes the worker " +
              "on corpora past the iii state response budget (~25K nodes). " +
              "Either (a) call POST /agentmemory/graph/reset to drop into " +
              "incremental-only mode and rebuild from new extracts, or " +
              "(b) re-send with `force: true` if you're certain the " +
              "corpus is small.",
          };
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        logger.warn("Graph snapshot pre-flight read failed", { error: msg });
        // Fall through; the user passed force=true or the snapshot
        // read itself failed (separate problem).
      }

      try {
        const outcome = await withKeyedLock("graph:persist", async () => {
          // Counting keys first keeps an oversized corpus from being read at all.
          if (typeof kv.listKeys === "function") {
            const nodeCount = (await kv.listKeys(KV.graphNodes).catch(() => [])).length;
            if (nodeCount > REBUILD_SAFE_NODE_CEILING) return { tooLargeNodeCount: nodeCount };
          }
          const [nodes, edges] = await withTimeout(
            Promise.all([
              collectAll<GraphNode>(kv, KV.graphNodes),
              collectAll<GraphEdge>(kv, KV.graphEdges),
            ]),
            LIVE_ENUMERATION_BUDGET_MS,
            "graph-snapshot-rebuild enumeration",
          );

          if (nodes.length > REBUILD_SAFE_NODE_CEILING) {
            return { tooLargeNodeCount: nodes.length };
          }

          const liveNodes = nodes.filter((n) => !n.stale);
          const liveEdges = edges.filter((e) => !e.stale && e.isLatest !== false);
          const degree = degreesOf(liveEdges);
          const BATCH_SIZE = 100;
          for (let i = 0; i < liveNodes.length; i += BATCH_SIZE) {
            const batch = liveNodes.slice(i, i + BATCH_SIZE);
            await Promise.all(
              batch.flatMap((n) => [
                kv.set(KV.graphNameIndex, nameIndexKey(n.type, n.name), n.id),
                kv.set(KV.graphNodeDegree, n.id, degree.get(n.id) ?? 0),
              ]),
            );
          }
          for (let i = 0; i < liveEdges.length; i += BATCH_SIZE) {
            const batch = liveEdges.slice(i, i + BATCH_SIZE);
            await Promise.all(
              batch.map((e) =>
                kv.set(
                  KV.graphEdgeKey,
                  edgeIndexKey(e.sourceNodeId, e.targetNodeId, e.type),
                  e.id,
                ),
              ),
            );
          }

          const rebuilt = buildSnapshotFromArrays(nodes, edges);
          await kv.set(KV.graphSnapshot, SNAPSHOT_KEY, rebuilt);
          return { snap: rebuilt };
        });

      if ("tooLargeNodeCount" in outcome) {
        const totalNodes = outcome.tooLargeNodeCount;
        logger.warn("Graph snapshot rebuild aborted: corpus too large", {
          totalNodes,
          ceiling: REBUILD_SAFE_NODE_CEILING,
        });
        return {
          success: false,
          tooLarge: true,
          totalNodes,
          ceiling: REBUILD_SAFE_NODE_CEILING,
          error:
            `Corpus has ${totalNodes} graph nodes; safe-rebuild ceiling ` +
            `is ${REBUILD_SAFE_NODE_CEILING}. Run POST /agentmemory/graph/reset ` +
            `to wipe and let future extracts rebuild incrementally.`,
        };
      }

      const { snap } = outcome;
      const tookMs = Date.now() - started;
      logger.info("Graph snapshot rebuilt", {
        totalNodes: snap.stats.totalNodes,
        totalEdges: snap.stats.totalEdges,
        topNodes: snap.topNodes.length,
        topEdges: snap.topEdges.length,
        tookMs,
      });
      return {
        success: true,
        ...snap.stats,
        topNodes: snap.topNodes.length,
        topEdges: snap.topEdges.length,
        updatedAt: snap.updatedAt,
        tookMs,
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      logger.error("Graph snapshot rebuild failed", { error: msg });
      return { success: false, error: msg };
    }
  });

  sdk.registerFunction("mem::graph-compact", async (data?: GraphCompactOptions) => {
    const kv = await pinGraphState(state);
    const started = Date.now();
    try {
      const result = await compactGraphProvenance(kv, data ?? {});
      const tookMs = Date.now() - started;
      logger.info("Graph provenance compacted", { ...result, tookMs });
      if (result.idsRemoved > 0) {
        await safeAudit(kv, "graph_compact", "mem::graph-compact", [], {
          scope: data?.scope ?? "all",
          offset: data?.offset,
          limit: data?.limit,
          nodesTrimmed: result.nodesTrimmed,
          edgesTrimmed: result.edgesTrimmed,
          historyTrimmed: result.historyTrimmed,
          idsRemoved: result.idsRemoved,
          snapshotTrimmed: result.snapshotTrimmed,
        });
      }
      return { success: true, ...result, tookMs };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      logger.error("Graph provenance compaction failed", { error: msg });
      return { success: false, error: msg };
    }
  });

  sdk.registerFunction("mem::graph-reset", async () => {
    const started = Date.now();
    // Publish a fresh namespace without enumerating or deleting the old graph.
    const resetSnapshot: GraphSnapshot = {
      ...emptySnapshot(),
      resetAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      dirty: false,
    };
    await withKeyedLock("graph:persist", () =>
      resetGraphGeneration(kv, resetSnapshot),
    );
    const counts: Record<string, number> = {
      [KV.graphSnapshot]: 1,
    };
    const tookMs = Date.now() - started;
    logger.info("Graph state reset", { counts, tookMs });
    return {
      success: true,
      cleared: counts,
      resetMode: "generation",
      physicalStorageRetained: true,
      message: "The active graph is empty. Previous graph storage is retained; this operation does not reclaim disk space.",
      tookMs,
    };
  });
}
