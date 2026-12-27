import type { CompressedObservation, GraphNode, GraphEdge, Memory } from "../types.js";
import { matchesSearchLayer, type SearchLayer, type SearchLayerResolver, type SearchResultLayer } from "../state/search-layer.js";
import { KV } from "../state/schema.js";
import type { StateKV } from "../state/kv.js";
import { lookupObservationSession } from "../state/obs-index.js";
import { memoryToObservation } from "../state/memory-utils.js";
import { createGraphIndexReader, getGraphIndexStatus, normalizeGraphIndexText, type GraphIndexReader } from "../state/graph-retrieval-index.js";

import { recallVisibility } from "./recall-visibility.js";
import { address } from "./lifecycle.js";
import { matchesRecall, type RecallOptions } from "../state/recall-filter.js";

export interface GraphRetrievalResult {
  obsId: string;
  sessionId: string;
  score: number;
  graphContext: string;
  pathLength: number;
}

export type GraphObservationAuthorization = (
  record: CompressedObservation | Memory,
  sessionId: string,
  read: GraphIndexReader["read"],
) => boolean | Promise<boolean>;

type EvidenceCheck = (...args: [...Parameters<GraphObservationAuthorization>, final?: true]) => boolean | Promise<boolean>;

export type GraphQueryDiagnostic = { status: string; truncated: boolean; reason?: string };

type Evidence = { observation: CompressedObservation; layer: SearchResultLayer };
type Path = Array<{ node: GraphNode; edge?: GraphEdge }>;
const MAX_START_NODES = 25;
const MAX_CANDIDATES = 128;
const MAX_STATES = 512;
const MAX_EDGES = 1024;
const MAX_EVIDENCE = 256;
const MAX_OPERATIONS = 32;
const MAX_RESULTS = 32;
const FINAL_EVIDENCE_READS = 64;
// Room to screen and then freshly reauthorize a first lifecycle-visible hit.
const FIRST_EVIDENCE_READS = 16;
const DISCOVERY_PAGE_SIZE = 8;

function compareText(a: string, b: string): number { return a === b ? 0 : a < b ? -1 : 1; }
function nodeNames(node: GraphNode): string[] {
  return [node.name, ...(node.aliases ?? [])].map(normalizeGraphIndexText).filter(Boolean);
}

export class GraphRetrieval {
  constructor(
    private kv: StateKV,
    private resolveLayer?: SearchLayerResolver,
    private sessionOf?: (id: string) => string | undefined,
  ) {}

  createQuery(authorize?: GraphObservationAuthorization, options?: RecallOptions): GraphQuery {
    let checkHolds = false;
    const allowed: EvidenceCheck = async (row, sid, read, final) => {
      if (!matchesRecall(row, options)) return false;
      // Reject out-of-scope citations before spending the lifecycle reads.
      // Both gates run again on freshly loaded results in finish().
      // Project and lifecycle checks can read the same owner and active flag.
      // Share only within this decision, never between rows or with finish().
      const reads = new Map<string, Promise<unknown>>();
      const once = <T>(scope: string, key: string): Promise<T | null> => {
        if (scope !== KV.sessions && scope !== KV.lifecycle) return read<T>(scope, key);
        const address = JSON.stringify([scope, key]);
        if (!reads.has(address)) reads.set(address, read<T>(scope, key));
        return reads.get(address)! as Promise<T | null>;
      };
      if (authorize && !await authorize(row, sid, once)) return false;
      // Once lifecycle is active, a fresh hold can reject a candidate
      // immediately. Never cache a negative hold or an authorization.
      if (!final && checkHolds && !("content" in row)) {
        const owner = await once<{project:string}>(KV.sessions, sid);
        if (owner && (await once(KV.lifecycle, address(owner.project, "observation", row.id, sid)) ||
            await once(KV.lifecycle, address(owner.project, "session", sid)))) return false;
      }
      const visible = await recallVisibility({ get: once });
      if (!visible) return true;
      checkHolds = true;
      return visible(row, sid);
    };
    return new GraphQuery(this.kv, this.resolveLayer, this.sessionOf, allowed);
  }

  searchByEntities(...args: Parameters<GraphQuery["searchByEntities"]>): Promise<GraphRetrievalResult[]> {
    return this.createQuery().searchByEntities(...args);
  }
  expandFromChunks(...args: Parameters<GraphQuery["expandFromChunks"]>): Promise<GraphRetrievalResult[]> {
    return this.createQuery().expandFromChunks(...args);
  }
  temporalQuery(...args: Parameters<GraphQuery["temporalQuery"]>): ReturnType<GraphQuery["temporalQuery"]> {
    return this.createQuery().temporalQuery(...args);
  }
}

export class GraphQuery {
  private controller = new AbortController();
  private reader?: Promise<GraphIndexReader | null>;
  private evidence = new Map<string, Promise<Evidence | null>>();
  private operations = new Map<string, Promise<GraphRetrievalResult[]>>();
  private states = 0;
  private edges = 0;
  private examinedEvidence = 0;
  private diagnostic: GraphQueryDiagnostic = { status: "idle", truncated: false };

  constructor(
    private kv: StateKV,
    private resolveLayer?: SearchLayerResolver,
    private sessionOf?: (id: string) => string | undefined,
    private authorize?: EvidenceCheck,
  ) {}

  cancel(): void { this.controller.abort(); this.diagnostic = { ...this.diagnostic, status: "cancelled", truncated: true }; }
  diagnostics(): GraphQueryDiagnostic { return { ...this.diagnostic }; }

  private async load(): Promise<GraphIndexReader | null> {
    this.reader ??= createGraphIndexReader(this.kv, { signal: this.controller.signal }).then(async (reader) => {
      this.controller.signal.throwIfAborted();
      if (!reader) {
        const status = await getGraphIndexStatus(this.kv);
        this.diagnostic = { status: status?.pending || status?.batchPending ? "dirty" : status?.status ?? "needs-migration", truncated: false, reason: "Graph index is unavailable; run graph-index status for recovery instructions." };
      } else {
        this.diagnostic.status = "ready";
        this.diagnostic.truncated ||= reader.status.incompleteRecords > 0;
      }
      return reader;
    });
    this.controller.signal.throwIfAborted();
    return this.reader;
  }

  private truncated(): void { this.diagnostic.truncated = true; }

  private async finish(reader: GraphIndexReader, results: GraphRetrievalResult[], maxResults: number): Promise<GraphRetrievalResult[]> {
    this.controller.signal.throwIfAborted();
    if (reader.exhausted) this.truncated();
    const current: GraphRetrievalResult[] = [];
    const read = reader.read.bind(reader) as GraphIndexReader["read"];
    for (const result of results) {
      if (current.length >= Math.min(maxResults, MAX_RESULTS) || reader.exhausted) break;
      const prior = await this.evidence.get(result.obsId);
      if (!prior) continue;
      const record = prior.layer === "memory"
        ? await read<Memory>(KV.memories, result.obsId)
        : await read<CompressedObservation>(KV.observations(result.sessionId), result.obsId);
      if (!record || record.id !== result.obsId || ("isLatest" in record && record.isLatest === false)) continue;
      if (!("content" in record) && record.sessionId !== result.sessionId) continue;
      if (this.authorize && !await this.authorize(record, result.sessionId, read, true)) continue;
      if (reader.exhausted) break;
      current.push({ ...result, graphContext: `[graph evidence] ${record.title.slice(0, 512)}` });
    }
    if (reader.exhausted || results.length > MAX_RESULTS) this.truncated();
    if (!await reader.finish()) {
      this.diagnostic = { status: "changed", truncated: true, reason: "Graph changed during retrieval; graph enrichment was skipped." };
      return [];
    }
    return current;
  }

  private async source(
    reader: GraphIndexReader, id: string, reserve = FINAL_EVIDENCE_READS,
    onProbe?: (sessionId: string | undefined) => void,
  ): Promise<Evidence | null> {
    let pending = this.evidence.get(id);
    if (pending) return pending;
    // A lifecycle check may read the owner, session, event and observation
    // decisions. Leave room to reauthorize already collected candidates.
    if (reader.remainingReads <= reserve) { this.truncated(); return null; }
    if (++this.examinedEvidence > MAX_EVIDENCE) { this.truncated(); return null; }
    pending = (async () => {
      const read = reader.read.bind(reader) as GraphIndexReader["read"];
      let sessionId = this.sessionOf?.(id);
      onProbe?.(sessionId);
      const layer = this.resolveLayer?.(id, sessionId ?? "");
      if (layer === "lesson" || layer === "insight") return null;
      if (layer !== "memory") {
        sessionId ??= await lookupObservationSession({ get: read } as StateKV, id) ?? undefined;
        if (sessionId) {
          const obs = await read<CompressedObservation>(KV.observations(sessionId), id);
          if (obs?.id === id && obs.sessionId === sessionId) {
            if (this.authorize && !await this.authorize(obs, sessionId, read)) return null;
            return { observation: obs, layer: "observation" as const };
          }
          if (layer === "observation") return null;
        }
      }
      const memory = await read<Memory>(KV.memories, id);
      if (!memory || memory.id !== id || memory.isLatest === false) return null;
      const observation = memoryToObservation(memory);
      if (this.authorize && !await this.authorize(memory, observation.sessionId, read)) return null;
      return { observation, layer: "memory" as const };
    })().catch(() => null);
    this.evidence.set(id, pending);
    return pending;
  }

  private async backed(reader: GraphIndexReader, row: GraphNode | GraphEdge): Promise<boolean> {
    if ("indexIncomplete" in row && row.indexIncomplete) this.truncated();
    for (const id of row.sourceObservationIds ?? []) {
      if (await this.source(reader, id)) return true;
      if (reader.exhausted || this.controller.signal.aborted) return false;
    }
    return false;
  }

  private async append(
    reader: GraphIndexReader, node: GraphNode, results: Map<string, GraphRetrievalResult>, excluded: Set<string>,
    score: number, pathLength: number, layer: SearchLayer,
  ): Promise<void> {
    for (const id of node.sourceObservationIds ?? []) {
      if (excluded.has(id)) continue;
      const kept = results.get(id);
      if (kept && kept.score >= score) continue;
      const evidence = await this.source(reader, id);
      if (!evidence || !matchesSearchLayer(id, evidence.observation.sessionId, layer, evidence.layer)) continue;
      results.delete(id);
      results.set(id, { obsId: id, sessionId: evidence.observation.sessionId, score, pathLength,
        graphContext: `[graph evidence] ${evidence.observation.title.slice(0, 512)}` });
    }
  }

  private run(key: string, work: () => Promise<GraphRetrievalResult[]>): Promise<GraphRetrievalResult[]> {
    if (this.controller.signal.aborted) return Promise.reject(this.controller.signal.reason);
    const existing = this.operations.get(key);
    if (existing) return existing;
    if (this.operations.size >= MAX_OPERATIONS) { this.truncated(); return Promise.resolve([]); }
    const pending = work().catch((error) => {
      if (!this.controller.signal.aborted) this.diagnostic = { status: "unavailable", truncated: true, reason: "Graph index could not be read; graph enrichment was skipped." };
      throw error;
    });
    this.operations.set(key, pending);
    return pending;
  }

  async searchByEntities(entityNames: string[], maxDepth = 2, maxResults = 20, targetLayer: SearchLayer = "all"): Promise<GraphRetrievalResult[]> {
    if (entityNames.length > MAX_START_NODES || entityNames.some((name) => name.length > 512)) this.truncated();
    const names = [...new Set(entityNames.slice(0, MAX_START_NODES).map((name) => normalizeGraphIndexText(name.slice(0, 512).trim())).filter(Boolean))];
    if (!names.length || maxResults <= 0) return [];
    return this.run(JSON.stringify(["entities", names, maxDepth, maxResults, targetLayer]), async () => {
      const reader = await this.load();
      if (!reader) return [];
      const exactNames = new Set(names);
      const exact = new Set<string>();
      const candidates = new Map<string, GraphNode>();
      const nodes: GraphNode[] = [];
      // There is no result set to revalidate until the first hit. If any
      // other operation uses this reader it can already have candidates.
      const reserve = () => nodes.length || this.operations.size > 1 ? FINAL_EVIDENCE_READS : FIRST_EVIDENCE_READS;
      const discoveryReads = () => reader.remainingReads - reserve();
      // An exact name is a ranking preference, not proof of project ownership.
      for (const name of names) {
        const linkedBudget = discoveryReads() - 2;
        if (linkedBudget <= 0) { this.truncated(); break; }
        const page = await reader.posting("name", name, { limit: MAX_START_NODES, maxLinkedEntries: linkedBudget });
        if (page.cursor) this.truncated();
        for (const id of page.ids) {
          if (exact.has(id)) continue;
          if (discoveryReads() <= 0) { this.truncated(); break; }
          const node = await reader.getNode(id);
          if (node && !node.stale && nodeNames(node).some(value => exactNames.has(value))) {
            exact.add(id);
            candidates.set(id, node);
          }
        }
      }
      const rank = (a: GraphNode, b: GraphNode) =>
        compareText(normalizeGraphIndexText(a.name), normalizeGraphIndexText(b.name)) || compareText(a.id, b.id);
      const exactQueue = [...candidates.values()].sort(rank);
      const partialQueue: GraphNode[] = [];
      const order = (a: GraphNode, b: GraphNode) => Number(exact.has(b.id)) - Number(exact.has(a.id)) || rank(a, b);
      const selected: GraphNode[] = [];
      const competitive = (node: GraphNode) => nodes.length < MAX_START_NODES || order(node, nodes[nodes.length - 1]) < 0;
      const offsets = new Map<string, number>();
      // Probe a single citation per turn. Check both the oldest and newest
      // citations early without changing their display order in append().
      const probeOrder = new Map<string, string[]>();
      const orderCitations = (ids: string[]) => {
        if (ids.length < 2) return ids;
        const seen = new Set<string>();
        const first: string[] = [], citations: string[] = [];
        for (let i = 0; i < ids.length; i++) {
          const id = ids[i % 2 ? ids.length - 1 - (i >> 1) : i >> 1];
          citations.push(id);
          let sid: string | undefined;
          try { sid = this.sessionOf?.(id); } catch { /* The hint is optional. */ }
          if (!sid || !seen.has(sid)) first.push(id);
          if (sid) seen.add(sid);
        }
        // Session diversity helps with project filters, but authors and
        // lifecycle holds can differ within a session. Keep both orders moving.
        const order = new Set<string>();
        for (const [i, id] of citations.entries()) {
          if (i < first.length) order.add(first[i]);
          order.add(id);
        }
        return [...order];
      };
      const exactOwners = new Set<string>();
      let exactChecks = 0, ownerChecks = 0;
      const noteExactProbe = (sid: string | undefined) => {
        exactChecks++;
        if (!sid || !exactOwners.has(sid)) ownerChecks++;
        if (sid) exactOwners.add(sid);
      };
      const probe = async (queue: GraphNode[]) => {
        const node = queue.shift();
        if (!node) return;
        if (queue === selected ? !nodes.includes(node) : !competitive(node)) { this.truncated(); return; }
        if ("indexIncomplete" in node && node.indexIncomplete) this.truncated();
        let ids = probeOrder.get(node.id);
        if (!ids) {
          ids = orderCitations(node.sourceObservationIds ?? []);
          probeOrder.set(node.id, ids);
        }
        const offset = offsets.get(node.id) ?? 0;
        if (offset >= ids.length) return;
        const backed = await this.source(reader, ids[offset], reserve(), queue === exactQueue ? noteExactProbe : undefined);
        if (backed && queue !== selected) {
          nodes.push(node);
          nodes.sort(order);
          if (nodes.length > MAX_START_NODES) { nodes.pop(); this.truncated(); }
        }
        if (offset + 1 < ids.length) {
          offsets.set(node.id, offset + 1);
          (backed ? selected : queue).push(node);
        }
        return !!backed;
      };
      // The 128-entry limit belongs to a posting, not to the union of
      // unrelated terms. Rotate pages under the shared reader budget so a
      // rejected alias cannot consume another term's last candidate.
      type Scan = { kind: "character" | "name"; key: string; remaining: number; cursor?: string };
      const terms = names.map(name => [...name]);
      const first = new Set(terms.map(chars => chars[0]));
      const scans: Scan[] = [...first].map(key => ({ kind: "character", key, remaining: MAX_CANDIDATES }));
      const examined = new Set<string>();
      // A shorter alias may omit the first character. Its name posting is
      // selective even on dense graphs. Keep the cursor for subsequent pages.
      const tried = new Set(names);
      let fallback = terms.some(chars => chars.length > 16);
      shorter: for (let omitted = 1; omitted < 16; omitted++) {
        for (let start = 0; start <= omitted; start++) {
          for (const chars of terms) {
            if (omitted >= chars.length) continue;
            const key = chars.slice(start, chars.length - omitted + start).join("");
            if (tried.has(key) || !key.trim()) continue;
            if (tried.size - names.length >= MAX_START_NODES) { fallback = true; break shorter; }
            tried.add(key);
            scans.push({ kind: "name", key, remaining: MAX_CANDIDATES });
          }
        }
      }
      if (fallback) {
        this.truncated();
        // If direct alias probes were capped, every remaining character
        // can still be the start of a shorter name. Alternate ends across
        // terms, stopping once even a single read per scan fills the budget.
        const later = new Set(first);
        const width = Math.max(...terms.map(chars => chars.length));
        for (let i = 1; i < width && scans.length < discoveryReads(); i++) {
          for (const chars of terms) {
            if (i >= chars.length) continue;
            const key = i % 2 ? chars.at(-(i + 1) / 2)! : chars[i / 2];
            if (!key.trim() || later.has(key)) continue;
            later.add(key);
            scans.push({ kind: "character", key, remaining: MAX_CANDIDATES });
            if (scans.length >= discoveryReads()) break;
          }
        }
      }
      // Share reads between exact checks, posting scans and partial checks.
      // When a page yields many names but their citations are rejected, let
      // exact checks keep pace with the cost of scanning and screening those
      // matches. Unrelated postings must not delay a late partial hit.
      const initialReads = reader.remainingReads;
      let exactReads = 0;
      const partialSources = new Set<string>();
      let rejectedReads = 0;
      while (discoveryReads() > 0 && !reader.exhausted) {
        if (nodes.length === MAX_START_NODES && exact.has(nodes[nodes.length - 1].id) && !exactQueue.some(competitive)) {
          this.truncated(); break;
        }
        // Keep discovering partials until ranking. Posting order need not
        // match the rank of the best MAX_START_NODES visible candidates.
        const otherReads = initialReads - reader.remainingReads - exactReads;
        // Repeated aliases cost posting reads but do not represent new
        // evidence. Only fresh probes contribute to the cost of rejection.
        const matchingReads = examined.size ? otherReads * partialSources.size / examined.size : 0;
        // Only probes already made can influence scheduling. New or
        // unknown sessions warrant independent checks. Bound either queue
        // to two reads per competing read while both have work.
        const ownerReads = exactChecks ? 2 * otherReads * ownerChecks / exactChecks : 0;
        const exactShare = Math.min(2 * otherReads, Math.max(otherReads / 2, ownerReads, matchingReads + rejectedReads));
        if (exactQueue.length && ((!scans.length && !partialQueue.length && !selected.length) ||
            exactReads <= exactShare)) {
          const before = reader.remainingReads;
          await probe(exactQueue);
          exactReads += before - reader.remainingReads;
          continue;
        }
        if (partialQueue.length) {
          const before = reader.remainingReads;
          if (await probe(partialQueue) === false) rejectedReads += before - reader.remainingReads;
        }
        // Leave selected nodes a fair turn to contribute additional citations.
        if (selected.length && discoveryReads() > 0) await probe(selected);
        if (discoveryReads() <= 0) break;
        if (!scans.length) {
          if (!exactQueue.length && !partialQueue.length) break;
          continue;
        }
        const scan = scans.shift()!;
        const sample = scan.kind === "character" && !first.has(scan.key) && !scan.cursor;
        const limit = Math.min(scan.remaining, sample ? 1 : DISCOVERY_PAGE_SIZE, Math.floor((discoveryReads() - 1) / 2));
        if (limit <= 0) { this.truncated(); break; }
        const page = await reader.posting(scan.kind, scan.key, { limit, cursor: scan.cursor });
        const pending = partialQueue.length;
        scan.remaining -= page.ids.length;
        if (page.cursor && page.ids.length && scan.remaining > 0) scans.push({ ...scan, cursor: page.cursor });
        else if (page.cursor) this.truncated();
        for (const id of page.ids) {
          if (candidates.has(id) || examined.has(id)) continue;
          examined.add(id);
          const node = await reader.getNode(id);
          if (node && !node.stale && nodeNames(node).some(value => names.some(term =>
            value.includes(term) || term.includes(value)))) {
            candidates.set(id, node);
            partialQueue.push(node);
            if (node.sourceObservationIds?.length) partialSources.add(node.sourceObservationIds[0]);
          }
        }
        // New pages arrive in posting order, not result order. Within each
        // citation round try the best unverified names first, even on late pages.
        if (partialQueue.length !== pending) {
          partialQueue.sort((a, b) => (offsets.get(a.id) ?? 0) - (offsets.get(b.id) ?? 0) || rank(a, b));
        }
      }
      if (exactQueue.length || partialQueue.length || scans.length) this.truncated();
      const results = new Map<string, GraphRetrievalResult>();
      const excluded = new Set<string>();
      for (const node of nodes) await this.append(reader, node, results, excluded, 1, 0, targetLayer);
      for (const id of results.keys()) excluded.add(id);
      for (const node of nodes) {
        for (const path of await this.traverse(reader, node, maxDepth)) {
          const weights = path.slice(1).map((step) => step.edge!.weight);
          const score = weights.reduce((sum, weight) => sum + weight, 0) / weights.length / path.length;
          await this.append(reader, path[path.length - 1].node, results, excluded, score, path.length, targetLayer);
        }
      }
      const ranked = [...results.values()].sort((a, b) => b.score - a.score);
      return this.finish(reader, ranked, maxResults);
    });
  }

  async expandFromChunks(obsIds: string[], maxDepth = 1, maxResults = 10, targetLayer: SearchLayer = "all"): Promise<GraphRetrievalResult[]> {
    if (!obsIds.length || maxResults <= 0) return [];
    const ids = [...new Set(obsIds.slice(0, MAX_START_NODES))];
    return this.run(JSON.stringify(["chunks", ids, maxDepth, maxResults, targetLayer]), async () => {
      const reader = await this.load();
      if (!reader) return [];
      const nodes = new Map<string, GraphNode>();
      for (const id of ids) {
        if (reader.remainingReads <= FINAL_EVIDENCE_READS + 1) { this.truncated(); break; }
        if (!await this.source(reader, id)) continue;
        const page = await reader.posting("observation", id, { limit: MAX_START_NODES, maxLinkedEntries: reader.remainingReads - FINAL_EVIDENCE_READS - 1 });
        if (page.cursor) this.truncated();
        for (const nodeId of page.ids) {
          if (reader.remainingReads <= FINAL_EVIDENCE_READS) { this.truncated(); break; }
          const node = await reader.getNode(nodeId);
          if (node && !node.stale && await this.backed(reader, node)) nodes.set(nodeId, node);
          if (nodes.size >= MAX_START_NODES) { this.truncated(); break; }
        }
        if (nodes.size >= MAX_START_NODES) break;
      }
      const results = new Map<string, GraphRetrievalResult>();
      const excluded = new Set(ids);
      for (const node of [...nodes.values()].sort((a, b) => compareText(a.id, b.id))) {
        for (const path of await this.traverse(reader, node, maxDepth)) {
          await this.append(reader, path[path.length - 1].node, results, excluded, 0.5 / (path.length + 1), path.length, targetLayer);
        }
      }
      const ranked = [...results.values()].sort((a, b) => b.score - a.score);
      return this.finish(reader, ranked, maxResults);
    });
  }

  async temporalQuery(entityName: string, asOf?: string): Promise<{ entity: GraphNode | null; currentState: GraphEdge[]; history: GraphEdge[] }> {
    const empty = { entity: null, currentState: [], history: [] };
    const reader = await this.load();
    if (!reader) return empty;
    const page = await reader.posting("name", normalizeGraphIndexText(entityName), { limit: MAX_START_NODES });
    let entity: GraphNode | null = null;
    for (const id of page.ids) {
      const node = await reader.getNode(id);
      if (node && !node.stale) { entity = node; break; }
    }
    if (!entity) return empty;
    const adjacent = await reader.posting("adjacency", entity.id, { limit: MAX_CANDIDATES });
    const historyPage = await reader.posting("history", entity.id, { limit: MAX_CANDIDATES });
    if (adjacent.cursor || historyPage.cursor) this.truncated();
    const edges = new Map<string, GraphEdge>();
    const keepEdge = async (edge: GraphEdge | null) => {
      if (!edge || edge.stale || (edge.sourceNodeId !== entity!.id && edge.targetNodeId !== entity!.id)) return;
      const neighbor = await reader.getNode(edge.sourceNodeId === entity!.id ? edge.targetNodeId : edge.sourceNodeId);
      if (neighbor && !neighbor.stale && !edges.has(edge.id)) edges.set(edge.id, edge);
    };
    for (const id of adjacent.ids) await keepEdge(await reader.getEdge(id));
    for (const id of historyPage.ids) await keepEdge(await reader.getHistoryEdge(id));
    const at = asOf === undefined ? undefined : Date.parse(asOf);
    if (at !== undefined && !Number.isFinite(at)) return empty;
    const valid = [...edges.values()].filter((edge) => at === undefined ||
      (Date.parse(edge.tcommit || edge.createdAt) <= at && (!edge.tvalid || Date.parse(edge.tvalid) <= at) && (!edge.tvalidEnd || Date.parse(edge.tvalidEnd) >= at)));
    const latest = new Map<string, GraphEdge>();
    for (const edge of valid) {
      if (at === undefined && edge.isLatest === false) continue;
      const key = `${edge.sourceNodeId}|${edge.targetNodeId}|${edge.type}`;
      const prior = latest.get(key);
      if (!prior || Date.parse(edge.tcommit || edge.createdAt) > Date.parse(prior.tcommit || prior.createdAt)) latest.set(key, edge);
    }
    if (!await reader.finish()) return empty;
    const currentState = [...latest.values()];
    return { entity, currentState, history: at === undefined ? valid.filter((edge) => !currentState.includes(edge)) : valid };
  }

  private async traverse(reader: GraphIndexReader, start: GraphNode, maxDepth: number): Promise<Path[]> {
    const depthLimit = Math.max(0, Math.min(8, Math.floor(maxDepth)));
    if (!depthLimit || this.states >= MAX_STATES) return [];
    const stateKey = (id: string, depth: number) => JSON.stringify([id, depth]);
    const initial = stateKey(start.id, 0);
    const distance = new Map<string, number>([[initial, 0]]);
    const paths = new Map<string, Path>([[initial, [{ node: start }]]]);
    const best = new Map<string, { cost: number; path: Path }>();
    const heap = new MinHeap<{ id: string; depth: number; cost: number }>((a, b) => a.cost - b.cost || a.depth - b.depth || compareText(a.id, b.id));
    heap.push({ id: start.id, depth: 0, cost: 0 });
    this.states++;
    while (heap.size() && this.edges < MAX_EDGES && !reader.exhausted && reader.remainingReads > FINAL_EVIDENCE_READS + 1) {
      this.controller.signal.throwIfAborted();
      const current = heap.pop()!;
      const key = stateKey(current.id, current.depth);
      if (current.cost > (distance.get(key) ?? Infinity) || current.depth >= depthLimit) continue;
      const page = await reader.posting("adjacency", current.id, { limit: MAX_CANDIDATES, maxLinkedEntries: reader.remainingReads - FINAL_EVIDENCE_READS - 1 });
      if (page.cursor) this.truncated();
      const adjacent: GraphEdge[] = [];
      for (const id of page.ids) {
        if (reader.remainingReads <= FINAL_EVIDENCE_READS) { this.truncated(); break; }
        if (++this.edges > MAX_EDGES) { this.truncated(); break; }
        const edge = await reader.getEdge(id);
        if (edge && !edge.stale && edge.isLatest !== false && Number.isFinite(edge.weight)) adjacent.push(edge);
      }
      adjacent.sort((a, b) => b.weight - a.weight || compareText(a.id, b.id));
      for (const edge of adjacent) {
        if (reader.remainingReads <= FINAL_EVIDENCE_READS) { this.truncated(); break; }
        if (edge.sourceNodeId !== current.id && edge.targetNodeId !== current.id) continue;
        const id = edge.sourceNodeId === current.id ? edge.targetNodeId : edge.sourceNodeId;
        const path = paths.get(key)!;
        if (path.some((step) => step.node.id === id)) continue;
        const node = await reader.getNode(id);
        if (!node || node.stale || !await this.backed(reader, edge) || !await this.backed(reader, node)) continue;
        const cost = current.cost + 1 / Math.max(edge.weight, 0.01);
        const nextKey = stateKey(id, current.depth + 1);
        if (cost >= (distance.get(nextKey) ?? Infinity)) continue;
        if (!distance.has(nextKey) && ++this.states > MAX_STATES) { this.truncated(); continue; }
        const nextPath = [...path, { node, edge }];
        distance.set(nextKey, cost);
        paths.set(nextKey, nextPath);
        if (cost < (best.get(id)?.cost ?? Infinity)) best.set(id, { cost, path: nextPath });
        heap.push({ id, depth: current.depth + 1, cost });
      }
    }
    if (reader.exhausted || heap.size()) this.truncated();
    return [...best.values()].map((entry) => entry.path);
  }
}

class MinHeap<T> {
  private heap: T[] = [];

  constructor(private compare: (a: T, b: T) => number) {}

  size(): number {
    return this.heap.length;
  }

  push(value: T): void {
    this.heap.push(value);
    this.bubbleUp(this.heap.length - 1);
  }

  pop(): T | undefined {
    if (this.heap.length === 0) return undefined;
    const top = this.heap[0];
    const last = this.heap.pop()!;
    if (this.heap.length > 0) {
      this.heap[0] = last;
      this.sinkDown(0);
    }
    return top;
  }

  private bubbleUp(i: number): void {
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (this.compare(this.heap[i], this.heap[parent]) < 0) {
        [this.heap[i], this.heap[parent]] = [this.heap[parent], this.heap[i]];
        i = parent;
      } else break;
    }
  }

  private sinkDown(i: number): void {
    const n = this.heap.length;
    while (true) {
      const left = 2 * i + 1;
      const right = 2 * i + 2;
      let smallest = i;
      if (left < n && this.compare(this.heap[left], this.heap[smallest]) < 0) {
        smallest = left;
      }
      if (right < n && this.compare(this.heap[right], this.heap[smallest]) < 0) {
        smallest = right;
      }
      if (smallest === i) break;
      [this.heap[i], this.heap[smallest]] = [this.heap[smallest], this.heap[i]];
      i = smallest;
    }
  }
}
