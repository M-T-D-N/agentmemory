import type { GraphEdge, GraphNode, GraphSnapshot, ObservationRef } from "../types.js";
import type { StateKV } from "../state/kv.js";
import { KV } from "../state/schema.js";
import { withKeyedLock, withKeyedLocks } from "../state/keyed-mutex.js";
import { deletionActive } from "../state/graph-edit-barrier.js";
import { getGraphGeneration } from "../state/graph-generation.js";
import { recordAudit } from "./audit.js";
import { getGraphIndexStatus } from "../state/graph-retrieval-index.js";
import { graphEditReceipt, projectGraph, projectKey, projectScoped, purgeProject } from "../state/graph-project.js";
import { allSources, digest, expandSources, mergeAdditions, protectedSources } from "../state/graph-provenance.js";
import { verifiedObservation, validAddress } from "./verify.js";
import { scrubRecord } from "./privacy.js";
import type { persistGraphDelta } from "./graph.js";

export interface GraphEdit {
  operation: "upsert" | "reconcile-source" | "purge-project";
  project: string;
  requestId?: string;
  fingerprint?: string;
  dryRun?: boolean;
  observationRefs?: ObservationRef[];
  nodes?: Pick<GraphNode, "id" | "type" | "name">[];
  edges?: Pick<GraphEdge, "id" | "type" | "sourceNodeId" | "targetNodeId">[];
  targetKind?: "node" | "edge";
  targetId?: string;
  from?: ObservationRef;
  to?: ObservationRef;
}

const nodeTypes = new Set(["file","function","concept","error","decision","pattern","library",
  "person","project","preference","location","organization","event"]);
const edgeTypes = new Set(["uses","imports","modifies","causes","fixes","depends_on","related_to",
  "works_at","prefers","blocked_by","caused_by","optimizes_for","rejected","avoids","located_in","succeeded_by"]);
const clean = (s: unknown): s is string => typeof s === "string" && !!s && s.trim() === s && s.length <= 1024;
const id = (s: unknown): s is string => clean(s) && Buffer.byteLength(s) <= 1024 &&
  !s.includes("|") && !Object.hasOwn(Object.prototype,s);
const only = (obj: object, fields: string[]) => !!obj && Object.keys(obj).every(k=>fields.includes(k));
const invalid = { success:false, error:"Invalid graph edit or unavailable source" };
const conflict = { success:false, error:"Graph edit conflict. Preview again." };

function references(data: GraphEdit): ObservationRef[] | null {
  const {operation, observationRefs, from, to, nodes=[], edges=[]} = data;
  const fields = ["project","operation","requestId","fingerprint","dryRun"];
  if (operation === "purge-project") return projectScoped() && only(data,fields) ? [] : null;
  if (operation === "reconcile-source") {
    if (!only(data,[...fields,"targetId","targetKind","from","to"]) || !id(data.targetId) ||
        (data.targetKind !== "node" && data.targetKind !== "edge")) return null;
    return validAddress(from) && validAddress(to) && from.observationId !== to.observationId ? [from,to] : null;
  }
  if (operation !== "upsert" || !only(data,[...fields,"nodes","edges","observationRefs"]) ||
      !Array.isArray(nodes) || !Array.isArray(edges) || !Array.isArray(observationRefs) ||
      !observationRefs.length || observationRefs.length > 50 || !observationRefs.every(validAddress) ||
      new Set(observationRefs.map(r=>r.observationId)).size !== observationRefs.length ||
      !nodes.length && !edges.length || nodes.length + edges.length > 50) return null;
  if (!nodes.every(n=>only(n,["id","type","name"]) && id(n.id) && clean(n.name) && nodeTypes.has(n.type)) ||
      !edges.every(e=>only(e,["id","type","sourceNodeId","targetNodeId"]) && id(e.id) && edgeTypes.has(e.type) &&
        id(e.sourceNodeId) && id(e.targetNodeId) && e.sourceNodeId !== e.targetNodeId)) return null;
  return observationRefs;
}

type Row = GraphNode | GraphEdge;
function identity(row: Row) {
  if ("name" in row) return digest([row.type,row.name]);
  const ends = [row.sourceNodeId,row.targetNodeId];
  return digest([row.type,...(row.type === "related_to" ? ends.sort() : ends)]);
}

// A project snapshot also covers edges created between preview and commit.
// Paged rows contain the chain digest, so unrelated pages need no expansion.
async function plan(kv: StateKV, data: GraphEdit, refs: ObservationRef[]) {
  const { project, operation } = data;
  const evidence = [];
  for (const ref of operation === "reconcile-source" ? refs.slice(1) : refs) {
    const obs = await verifiedObservation(kv, project, ref);
    if (!obs) return null;
    evidence.push(digest(obs));
  }
  if (!allSources() && await protectedSources(kv)) return null;
  const snapshot = await kv.get<GraphSnapshot>(KV.graphSnapshot, "current");
  const index = await getGraphIndexStatus(kv);
  const state: unknown[] = [await getGraphGeneration(kv),allSources(),evidence,
    index?.buildId,index?.revision,snapshot?.updatedAt,snapshot?.stats];
  const read = async <T>(scope: string, key: string) => {
    const value = await kv.get<T>(scope,key);
    state.push([scope,key,digest(value ?? null)]);
    return value;
  };
  const nodes: GraphNode[] = [], edges: GraphEdge[] = [];
  const createdAt = new Date().toISOString();
  function markEvidenceChange(row: Row) {
    // A citation-only edit must never win a peer's metadata comparison.
    row.evidenceUpdatedAt = createdAt;
  }
  function reviseSource(row: Row, id: string, action: "remove" | "replace" | "restore") {
    const key = digest(id);
    const revision = row.sourceRevisions?.[key] ?? 0;
    // Presence marks a replacement for bounded retention. Start at zero:
    // only an observed removal can be explicitly reversed at revision two.
    if (action === "replace" && row.sourceRevisions?.[key] === undefined) {
      row.sourceRevisions = { ...row.sourceRevisions, [key]: 0 };
      return;
    }
    if ((revision % 2 === 1) === (action === "remove")) return;
    if (!Number.isSafeInteger(revision + 1)) throw Error("Source revision limit reached");
    row.sourceRevisions = { ...row.sourceRevisions, [key]: revision + 1 };
  }
  if (operation === "reconcile-source") {
    const target = await read<Row>(data.targetKind === "node" ? KV.graphNodes : KV.graphEdges,data.targetId!);
    if (target?.id !== data.targetId || target?.sourceRef && !allSources()) return null;
    if (!target || target.project!==project || target.stale || ("isLatest" in target && target.isLatest===false)) return null;
    const row = await expandSources(kv,target);
    const ids = row.sourceObservationIds;
    if (!ids.includes(refs[0].observationId) || ids.includes(refs[1].observationId)) return null;
    row.sourceObservationIds = ids.map(v=>v===refs[0].observationId ? refs[1].observationId : v);
    reviseSource(row, refs[0].observationId, "remove");
    reviseSource(row, refs[1].observationId, "replace");
    markEvidenceChange(row);
    if ("name" in row) nodes.push(row);
    else edges.push(row);
  } else if (operation === "upsert") {
    const ids = refs.map(ref=>ref.observationId);
    const endpoints = new Set<string>();
    const seen = new Set<string>(), names = new Set<string>();
    const prefix = projectKey(project);
    const incoming: Row[] = [
      ...(data.nodes ?? []).map(n=>({...n,project,properties:{},createdAt,sourceObservationIds:ids})),
      ...(data.edges ?? []).map(e=>({...e,project,weight:1,createdAt,sourceObservationIds:ids})),
    ];
    for (const row of incoming) {
      const key = identity(row);
      if (seen.has(row.id) || names.has(key)) return null;
      seen.add(row.id);
      names.add(key);
      const node = "name" in row;
      const old = await read<Row>(node ? KV.graphNodes : KV.graphEdges,row.id);
      if (old?.sourceRef && !allSources() || await read(node ? KV.graphEdges : KV.graphNodes,row.id)) return null;
      const keys = node ? [row.type+"|"+row.name] : [row.sourceNodeId+"|"+row.targetNodeId+"|"+row.type];
      if (!node && row.type==="related_to") keys.push(row.targetNodeId+"|"+row.sourceNodeId+"|"+row.type);
      for (const k of keys) {
        const scope = node ? KV.graphNameIndex : KV.graphEdgeKey;
        const owner = await read<string>(scope,prefix+k);
        const members = await read<{ids:string[]}>(KV.graphMembership, JSON.stringify([scope,prefix+k]));
        if ((owner && owner!==row.id) || members?.ids.some(other=>other!==row.id)) return null;
      }
      if (old && (old.project!==project || old.stale || old.id!==row.id || identity(old)!==key ||
          ("isLatest" in old && old.isLatest===false))) return null;
      const next = old ? await expandSources(kv,old) : row;
      if (old) {
        const added = ids.filter(id => !next.sourceObservationIds.includes(id));
        if (added.length) {
          // A remote clock can be ahead. A manual re-add must outrank the
          // last observed receipt for this citation, even in the same ms.
          const sourceAdditions: Record<string, number> = {};
          for (const id of added) {
            const key = digest(id);
            const last = Math.max(next.sourceAdditions?.[key] ?? -1, next.retiredSourceAdditions?.[key] ?? -1);
            if (last >= Number.MAX_SAFE_INTEGER) return null;
            sourceAdditions[key] = Math.max(Date.parse(createdAt), last + 1);
          }
          markEvidenceChange(next);
          const receipts = mergeAdditions(next, { sourceAdditions },
            allSources() ? undefined : [...next.sourceObservationIds, ...added]);
          next.sourceAdditions = receipts.sourceAdditions;
          if (receipts.retiredSourceAdditions) next.retiredSourceAdditions = receipts.retiredSourceAdditions;
          else delete next.retiredSourceAdditions;
        }
      }
      if (next.sourceRevisions) for (const id of ids) reviseSource(next, id, "restore");
      next.sourceObservationIds = [...new Set([...next.sourceObservationIds,...ids])];
      // A manual addition must never silently evict another source.
      if (!allSources() && next.sourceObservationIds.length > 32) return null;
      if ("name" in next) {
        endpoints.add(next.id);
        nodes.push(next);
      } else {
        for (const endpoint of [next.sourceNodeId,next.targetNodeId]) {
          if (endpoints.has(endpoint)) continue;
          const current = await read<GraphNode>(KV.graphNodes,endpoint);
          if (!current || current.id !== endpoint || current.stale || current.project !== project) return null;
          endpoints.add(endpoint);
        }
        edges.push(next);
      }
    }
  }
  if (digest(scrubRecord([nodes,edges]))!==digest([nodes,edges])) return null;
  return {nodes, edges, state};
}

export async function editGraph(state: StateKV, data: GraphEdit, persist: typeof persistGraphDelta) {
  if (!data || !clean(data.project) || (data.dryRun !== undefined && typeof data.dryRun !== "boolean")) return invalid;
  const refs = references(data);
  if (!refs || deletionActive(state)) return invalid;
  const { requestId, fingerprint, dryRun = true, ...change } = data;
  if (!dryRun && (!clean(requestId) || !clean(fingerprint))) return invalid;
  const intent = digest(JSON.stringify(change, (_, value) =>
    value && typeof value === "object" && !Array.isArray(value)
      ? Object.fromEntries(Object.entries(value).sort(([a],[b]) => a < b ? -1 : a > b ? 1 : 0))
      : value));
  const hash = digest([intent,fingerprint]);
  const receipt = {key:"edit:"+digest([data.project,requestId]), input:hash+"."+new Date().toISOString()};
  return withKeyedLock("graph:manual", () => withKeyedLocks(refs.map(r=>"obs:"+r.sessionId), () =>
    withKeyedLock("graph:persist", async () => {
      if (deletionActive(state)) return conflict;
      const kv = await projectGraph(state,data.project);
      const done = {success:true, dryRun:false, requestId, fingerprint, operation:data.operation,
        ...(data.operation==="purge-project" && {physicalStorageRetained:true})};
      // Keep the original month and a deterministic audit ID across lost replies.
      const finish = async (prior: string) => {
        if (!prior.startsWith(hash+".")) return conflict;
        const targets = data.operation==="upsert" ? [...(data.nodes??[]),...(data.edges??[])].map(r=>r.id)
          : [data.targetId ?? data.project];
        await recordAudit(state,"graph_edit","mem::graph-edit",targets,
          {project:data.project,operation:data.operation,requestId,fingerprint},undefined,undefined,
          {id:"aud_"+digest([receipt.key,hash]),timestamp:prior.slice(hash.length+1)});
        return done;
      };
      if (!dryRun) {
        const prior = await graphEditReceipt(kv,receipt.key);
        if (prior != null) return finish(prior);
      }
      const pending = await plan(kv, data, refs);
      if (!pending) return invalid;
      const expected = digest([intent,pending.state]);
      if (dryRun) return {success:true,dryRun:true,operation:data.operation,fingerprint:expected};
      if (expected!==fingerprint || deletionActive(state)) return conflict;
      try {
        if (data.operation==="purge-project") await purgeProject(state,data.project,receipt);
        else await persist(kv,pending.nodes,pending.edges,{edit:receipt});
      } catch (error) {
        const live = await projectGraph(state,data.project);
        if (await live.get(KV.graphMembership,receipt.key)===receipt.input) await finish(receipt.input);
        throw error;
      }
      return finish(receipt.input);
    })));
}
