import { afterEach, expect, it, vi } from "vitest";
import { createGraphIndexState } from "./helpers/graph-index-state.js";
import { boundSources, persistGraphDelta, registerGraphFunction } from "../src/functions/graph.js";
import { registerRememberFunction } from "../src/functions/remember.js";
import { meshGraphDelta, projectGraph } from "../src/state/graph-project.js";
import { digest, expandSources, mergeAdditions } from "../src/state/graph-provenance.js";
import { persistGraphRecords } from "../src/state/graph-ingestion.js";
import { KV } from "../src/state/schema.js";
import type { GraphNode, GraphEdge } from "../src/types.js";

afterEach(() => vi.unstubAllEnvs());
const ref = (observationId: string, sessionId = "A") => ({sessionId, observationId});
const nodes = [{id:"n",type:"file",name:"src/index.ts"},{id:"m",type:"concept",name:"jwt"}];
const edges = [{id:"e",type:"uses",sourceNodeId:"m",targetNodeId:"n"}];
const put = (project="A") => ({operation:"upsert",project,nodes,edges,
  observationRefs:["1","2","3"].map(id=>ref(id,project))});
const fix = {operation:"reconcile-source", project:"A",targetKind:"node", targetId:"n",from:ref("2"),to:ref("4")};
const purge = {operation:"purge-project",project:"A"};

async function fixture(scope="project", provenance="all") {
  vi.stubEnv("AGENTMEMORY_GRAPH_SCOPE",scope);
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVENANCE",provenance);
  const f = createGraphIndexState();
  const {kv,calls} = f;
  const handlers = new Map<string, (data:unknown)=>Promise<any>>();
  const sdk = { registerFunction:(name:string,fn:(data:unknown)=>Promise<any>)=>handlers.set(name,fn) };
  const compress = vi.fn();
  registerGraphFunction(sdk as never,kv,{name:"fixture",compress} as never);
  registerRememberFunction(sdk as never,kv);
  for (const id of ["A","B"]) {
    await kv.set(KV.sessions,id,{id,project:id});
    for (const key of ["1","2","3","4"]) await kv.set(KV.observations(id),key,{id:key,sessionId:id,title:id+key});
  }
  const edit = (data:unknown)=>handlers.get("mem::graph-edit")!(data);
  const prepare = async(data:object,requestId="change")=>{
    const preview = await edit(data);
    expect(preview).toMatchObject({success:true,dryRun:true,fingerprint:expect.any(String)});
    return {...data,requestId,fingerprint:preview.fingerprint,dryRun:false};
  };
  const apply = async(data:object,id:string)=>{
    const req = await prepare(data,id);
    expect(await edit(req)).toMatchObject({success:true,dryRun:false});
    return req;
  };
  const writes = ()=>calls.filter(c=>["state::set","state::delete","state::update"].includes(c.id));
  const read = async(project="A")=>{
    const part = await projectGraph(kv,project);
    const node = await part.get<GraphNode>(KV.graphNodes,"n");
    const edge = await part.get<GraphEdge>(KV.graphEdges,"e");
    return {node:node && await expandSources(part,node),edge:edge && await expandSources(part,edge)};
  };
  calls.length=0;
  return {...f,edit,apply,prepare,writes,read,compress,handlers};
}

it.each(["bounded","all"])("validates graph IDs in bytes before preview in %s", async mode => {
  const f = await fixture("project",mode);
  const id = "한".repeat(342);
  for (const request of [
    {...put(),nodes:[{...nodes[0],id}],edges:[]},
    {...put(),edges:[{...edges[0],id}]},
  ]) expect(await f.edit(request)).toMatchObject({success:false});
  expect(f.writes()).toHaveLength(0);
  await f.prepare({...put(),nodes:[{...nodes[0],id:"한".repeat(341)+"a"}],edges:[]});
});

it.each(["bounded","all"])("preserves peer node metadata on citation-only mesh edits in %s", async mode => {
  const a = await fixture("project",mode);
  const b = await fixture("project",mode);
  vi.useFakeTimers({toFake:["Date"]});
  try {
    const start = Date.parse("2026-04-01T00:00:00Z");
    vi.setSystemTime(start);
    await a.apply({...put(),observationRefs:[ref("2")]},"initial");
    const sync = (rows:GraphNode[]) => persistGraphRecords(b.kv,rows,[],{mode:"lww",graphScope:"project"});
    const initial = (await meshGraphDelta(a.kv,0,true,false)).graphNodes;
    await sync(initial.map(row=>({...row,properties:{local:1},updatedAt:new Date(start+1000).toISOString()})));
    vi.setSystemTime(start+2000);
    await a.apply(put(),"add-citations");
    await sync((await meshGraphDelta(a.kv,start+1500,true,false)).graphNodes);
    const added = (await b.read()).node;
    expect(added?.properties).toEqual({local:1});
    expect(added?.sourceObservationIds).toContain("3");
    vi.setSystemTime(start+3000);
    await a.apply(fix,"fix-citation");
    const delta = (await meshGraphDelta(a.kv,start+1500,true,false)).graphNodes;
    await sync(delta);
    const {node} = await b.read();
    expect(node?.sourceObservationIds).toContain("4");
    expect(node?.sourceObservationIds).not.toContain("2");
    expect(node?.properties).toEqual({local:1});
    expect(await sync(delta)).toMatchObject({nodesWritten:0});
  } finally { vi.useRealTimers(); }
});

it.each(["bounded", "all"])("includes existing graph rows in mesh after manual evidence changes in %s", async mode => {
  const { apply, kv } = await fixture("project", mode);
  vi.useFakeTimers({ toFake: ["Date"] });
  try {
    const start = Date.parse("2026-03-05T00:00:00Z");
    vi.setSystemTime(start);
    await apply({ ...put(), observationRefs: [ref("1")] }, "first");
    vi.setSystemTime(start + 2000);
    await apply(put(), "more");
    const delta = await meshGraphDelta(kv, start + 1000, true, true);
    expect(delta.graphEdges.map(row => row.id)).toContain("e");
    expect((await meshGraphDelta(kv, start + 1000, true, false)).graphNodes.map(row => row.id)).toContain("n");
    vi.setSystemTime(start + 4000);
    await apply(fix, "correct");
    const corrected = await meshGraphDelta(kv, start + 3000, true, false);
    expect(corrected.graphNodes.find(row => row.id === "n")?.sourceObservationIds).toContain("4");
  } finally {
    vi.useRealTimers();
  }
});

it.each(["bounded","all"])("does not reverse an unseen peer retraction with a first replacement in %s", async mode => {
  const a = await fixture("project",mode);
  const b = await fixture("project",mode);
  await a.apply(put(),"seed-a");
  await b.apply({...put(),observationRefs:[ref("1"),ref("3")]},"seed-b");
  for (const target of [fix,{...fix,targetKind:"edge",targetId:"e"}]) {
    await a.apply(target,"remove-"+target.targetId);
    await b.apply({...target,from:ref("1"),to:ref("2")},"replace-"+target.targetId);
  }
  const delta = (peer: typeof a) => meshGraphDelta(peer.kv,0,true,true);
  const first = await delta(a), second = await delta(b);
  const sync = (peer: typeof a,batch: typeof first) =>
    persistGraphRecords(peer.kv,batch.graphNodes,batch.graphEdges,{mode:"lww",graphScope:"project"});
  await sync(a,second);
  await sync(b,first);
  for (const peer of [a,b]) {
    const {node,edge} = await peer.read();
    for (const row of [node,edge]) {
      expect(row?.sourceObservationIds).not.toContain("2");
      expect(row?.sourceObservationIds).toContain("4");
    }
  }
  await a.apply({...fix,from:ref("4"),to:ref("2")},"reverse-after-sync");
  await sync(b,await delta(a));
  await sync(b,first);
  expect((await b.read()).node?.sourceObservationIds).toContain("2");
});

it.each(["equal","older"])("relays retirement-only changes before a stale Mesh batch (%s)",async age=>{
  const peer = await fixture("project","bounded");
  await peer.apply(put(),"seed");
  const batch = await meshGraphDelta(peer.kv,0,true,true);
  const rows = [...batch.graphNodes,...batch.graphEdges];
  const sync = () => persistGraphRecords(peer.kv,batch.graphNodes,batch.graphEdges,
    {mode:"lww",graphScope:"project"});
  const local = Array.from({length:32},(_,i)=>"ordinary-"+i);
  for (const row of rows) {
    row.sourceObservationIds = local;
    row.sourceAdditions = { [digest(local[31])]: 120 };
    row.updatedAt = "2099-01-01";
  }
  await sync();
  for (const row of rows) {
    if(age==="older") row.updatedAt = "2024-02-01";
    row.retiredSourceAdditions = { [digest("gone")]: 300 };
  }
  await sync();
  const relay = await meshGraphDelta(peer.kv,0,true,true);
  for(const row of [...relay.graphNodes,...relay.graphEdges]){
    expect(row.retiredSourceAdditions?.[digest("gone")]).toBe(300);
    expect(row.sourceAdditions?.[digest("gone")]).toBeUndefined();
    expect(row.evidenceUpdatedAt).toBeTruthy();
  }
  expect(await sync()).toMatchObject({nodesWritten:0,edgesWritten:0});
  for(const row of rows){
    delete row.retiredSourceAdditions;
    row.sourceAdditions = { [digest("gone")]: 299 };
    row.sourceObservationIds = ["gone"];
  }
  expect(await sync()).toMatchObject({nodesWritten:0,edgesWritten:0});
  const after = await peer.read();
  for(const row of [after.edge,after.node]) expect(row?.sourceObservationIds).toEqual(local);
});

it("accepts new manual receipts on legacy rows without an ID list",async ()=>{
  const peer = await fixture();
  await peer.apply(put(),"seed");
  const {node} = await peer.read();
  const legacy = { ...node!, sourceAdditions: {} };
  Reflect.deleteProperty(legacy,"sourceObservationIds");
  const sourceAdditions = { [digest("fresh")]:300 };
  expect(mergeAdditions(legacy,{sourceAdditions},["fresh"]).sourceAdditions).toEqual(sourceAdditions);
});

it.each(["together","retire-first","add-first"])("relays live manual receipts from all to bounded (%s)",async order=>{
  const relay = await fixture("project","all");
  await relay.apply(put(),"seed");
  const batch = await meshGraphDelta(relay.kv,0,true,true);
  const rows = [...batch.graphNodes,...batch.graphEdges];
  const sync = () => persistGraphRecords(relay.kv,batch.graphNodes,batch.graphEdges,
    {mode:"lww",graphScope:"project"});
  for (const row of rows) {
    row.sourceObservationIds = ["manual"];
    row.sourceAdditions = { [digest("manual")]:200 };
    row.updatedAt = "2098-01-01";
  }
  await sync();
  for (const step of order==="together" ? ["both"] : order==="retire-first" ? ["retire","add"] : ["add","retire"]) {
    for (const row of rows) {
      row.updatedAt = "2025-01-01";
      row.sourceObservationIds = step==="retire" ? [] : ["fresh"];
      row.sourceAdditions = step==="retire" ? {} : { [digest("fresh")]:300 };
      row.retiredSourceAdditions = step==="add" ? undefined : { [digest("manual")]:200 };
    }
    await sync();
  }
  const delta = await meshGraphDelta(relay.kv,0,true,true);
  const peer = await fixture("project","bounded");
  const ordinary = Array.from({length:32},(_,i)=>"ordinary-"+i);
  const seed = structuredClone(delta);
  for (const row of [...seed.graphNodes,...seed.graphEdges]) {
    row.sourceObservationIds = ordinary;
    row.updatedAt = "2099-01-01";
    delete row.sourceAdditions;
    delete row.retiredSourceAdditions;
  }
  const receive = (data: typeof delta) => persistGraphRecords(peer.kv,data.graphNodes,data.graphEdges,
    {mode:"lww",graphScope:"project"});
  await receive(seed);
  await receive(delta);
  const {node,edge} = await peer.read();
  for (const row of [node!,edge!]) {
    expect(row.sourceObservationIds).toEqual(expect.arrayContaining(["manual","fresh"]));
    expect(row.sourceObservationIds).toHaveLength(32);
  }
  expect(await receive(delta)).toMatchObject({nodesWritten:0,edgesWritten:0});
});

it.each([200,201])("keeps a locally live manual citation through remote retirement at %i",async at=>{
  const peer = await fixture("project","bounded");
  await peer.apply(put(),"seed");
  const batch = await meshGraphDelta(peer.kv,0,true,true);
  const rows = [...batch.graphNodes,...batch.graphEdges];
  const sync = () => persistGraphRecords(peer.kv,batch.graphNodes,batch.graphEdges,
    {mode:"lww",graphScope:"project"});
  for (const row of rows) {
    row.sourceObservationIds = ["manual",...Array.from({length:31},(_,i)=>"ordinary-"+i)];
    row.sourceAdditions = { [digest("manual")]:200 };
    row.updatedAt = "2099-01-01";
  }
  await sync();
  for (const row of rows) {
    row.updatedAt = "2025-01-01";
    row.sourceObservationIds = ["fresh"];
    row.sourceAdditions = { [digest("fresh")]:300 };
    row.retiredSourceAdditions = { [digest("manual")]:at };
  }
  await sync();
  const {node,edge}=await peer.read();
  for (const row of [node!,edge!]) {
    expect(row.sourceObservationIds).toEqual(expect.arrayContaining(["manual","fresh"]));
    expect(row.sourceObservationIds).toHaveLength(32);
    expect(row.sourceAdditions?.[digest("manual")]).toBe(at);
    expect(row.retiredSourceAdditions?.[digest("manual")]).toBeUndefined();
  }
  expect(await sync()).toMatchObject({nodesWritten:0,edgesWritten:0});
});

it.each(["ordinary","replayed","newer"])("protects a manual Mesh citation from rotated sources (%s)",async kind=>{
  const peer = await fixture("project","bounded");
  await peer.apply(put(),"seed");
  const batch = await meshGraphDelta(peer.kv,0,true,true);
  const sync = () => persistGraphRecords(peer.kv,batch.graphNodes,batch.graphEdges,
    {mode:"lww",graphScope:"project"});
  const active = Array.from({length:kind==="newer" ? 30 : 31},(_,i)=>"active-"+i);
  const recent = Object.fromEntries([...active,"rotated"].map(id=>[digest(id),200]));
  for (const row of [...batch.graphNodes,...batch.graphEdges]) {
    row.sourceObservationIds = [...active,...(kind==="newer" ? ["ordinary-1"] : []),"ordinary-2"];
    row.sourceAdditions = recent;
    row.updatedAt = "2099-01-01";
  }
  await sync();
  for (const row of [...batch.graphNodes,...batch.graphEdges]) {
    row.sourceObservationIds = ["rotated","fresh"];
    row.sourceAdditions = { [digest("fresh")]:100 };
    if (kind!=="ordinary") row.sourceAdditions[digest("rotated")] = kind==="newer" ? 201 : 200;
    row.updatedAt = "2025-01-01";
  }
  await sync();
  const {node,edge}=await peer.read();
  for (const row of [node!,edge!]) {
    expect(row.sourceObservationIds).toEqual(expect.arrayContaining([...active,"fresh"]));
    expect(row.sourceObservationIds.includes("rotated")).toBe(kind==="newer");
    expect(row.sourceObservationIds).toHaveLength(32);
    expect(row.sourceAdditions?.[digest("fresh")]).toBe(100);
    if (kind!=="newer") expect(row.retiredSourceAdditions?.[digest("rotated")]).toBe(200);
    expect(Object.keys(row.sourceAdditions!)).toHaveLength(32);
  }
  expect(await sync()).toMatchObject({nodesWritten:0,edgesWritten:0});
});

it.each(["delayed","identical"])("preserves manual slots after 33 retirements on %s Mesh replay",async variant=>{
  const source=await fixture("project","bounded"), receiver=await fixture("project","bounded");
  await source.apply(put(),"original");
  const batch=await meshGraphDelta(source.kv,0,true,true);
  const rows=[...batch.graphNodes,...batch.graphEdges];
  const sync=()=>persistGraphRecords(receiver.kv,batch.graphNodes,batch.graphEdges,{mode:"lww",graphScope:"project"});
  const slots=Array.from({length:32},(_,i)=>"live-"+i);
  const replayed=digest("replayed");
  const clock=variant==="delayed"?33:1;
  const active=Object.fromEntries(slots.map((id,i)=>[digest(id),i?200:variant==="delayed"?1:0]));
  const retired={ [replayed]:clock, [digest("newer")]:clock+4,
    ...Object.fromEntries(Array.from({length:30},(_,i)=>[digest("older-"+i),clock+9])) };
  for (const row of rows) {
    row.updatedAt="2099-01-01";
    row.sourceObservationIds=slots;
    row.sourceAdditions=active;
    row.retiredSourceAdditions=retired;
  }
  await sync();
  for (const row of rows) {
    row.updatedAt="2025-01-01";
    row.sourceObservationIds=variant==="delayed"?[]:["replayed"];
    row.sourceAdditions=variant==="delayed"?{}:{[replayed]:clock};
    row.retiredSourceAdditions={ [digest("another")]:100 };
  }
  await sync();
  if (variant==="delayed") for (const row of rows) {
    row.sourceObservationIds=["replayed"];
    row.sourceAdditions={[replayed]:clock};
    delete row.retiredSourceAdditions;
  }
  expect.soft(await sync()).toMatchObject({nodesWritten:0,edgesWritten:0});
  const {node,edge}=await receiver.read();
  for (const row of [node!,edge!]) {
    expect(row.sourceAdditions).toEqual(active);
    expect(row.sourceObservationIds).toEqual(slots);
    expect(row.retiredSourceAdditions).toEqual({...retired,[digest("another")]:100});
  }
  const relay=await meshGraphDelta(receiver.kv,0,true,true);
  await expect(persistGraphRecords(receiver.kv,relay.graphNodes,relay.graphEdges,
    {mode:"lww",graphScope:"project"})).resolves.toMatchObject({nodesWritten:0,edgesWritten:0});
});

it("rejects an exhausted citation clock before making any changes",async()=>{
  const peer = await fixture("project","bounded");
  await peer.apply({...put(),observationRefs:[ref("2")]},"original");
  const batch = await meshGraphDelta(peer.kv,0,true,true);
  for (const row of batch.graphEdges) {
    row.sourceAdditions = {};
    row.retiredSourceAdditions = { [digest("1")]: Number.MAX_SAFE_INTEGER };
  }
  await persistGraphRecords(peer.kv,batch.graphNodes,batch.graphEdges,{mode:"lww",graphScope:"project"});
  const before = peer.writes().length;
  expect(await peer.edit(put())).toMatchObject({success:false});
  expect(peer.writes()).toHaveLength(before);
});

it.each(["equal","newer","rotated","ahead"])("admits additions once into a full bounded %s peer without pinning them",async age=>{
  const a = await fixture("project","bounded");
  const b = await fixture("project","bounded");
  await a.apply({...put(),observationRefs:[ref("2")]},"original");
  const seed = await meshGraphDelta(a.kv,0,true,true);
  const sync = (batch:typeof seed) => persistGraphRecords(b.kv,batch.graphNodes,batch.graphEdges,
    {mode:"lww",graphScope:"project"});
  if (age==="ahead") {
    for (const row of [...seed.graphNodes,...seed.graphEdges]) {
      row.sourceAdditions = {};
      row.retiredSourceAdditions = { [digest("1")]: Date.parse("2099-01-01") };
    }
    await persistGraphRecords(a.kv,seed.graphNodes,seed.graphEdges,{mode:"lww",graphScope:"project"});
  }
  for (const row of [...seed.graphNodes,...seed.graphEdges]) {
    row.sourceObservationIds = Array.from({length:32},(_,i)=>"local-"+i);
    if (age==="rotated") {
      row.sourceAdditions = Object.fromEntries(row.sourceObservationIds.map(id =>
        [digest("gone-"+id), Date.parse("2099-01-01")]));
    }
    if (age==="newer") row.updatedAt = "2099-01-01";
  }
  await sync(seed);
  await a.apply(put(),"add");
  const delta = await meshGraphDelta(a.kv,0,true,true);
  await sync(delta);
  const {node,edge}=await b.read();
  for (const row of [node!,edge!]) {
    expect(row.sourceObservationIds).toHaveLength(32);
    expect(row.sourceObservationIds).toEqual(expect.arrayContaining(["1","3","local-2","local-31"]));
    expect(Object.keys(row.sourceAdditions!)).toEqual(expect.arrayContaining([digest("1"),digest("3")]));
    expect(Object.keys(row.sourceAdditions!).length).toBeLessThanOrEqual(32);
    expect(row.sourceObservationIds).not.toContain("2");
    if (age==="newer") expect(row.updatedAt).toBe("2099-01-01");
    if (age==="ahead") expect(row.sourceAdditions![digest("1")]).toBe(Date.parse("2099-01-01")+1);
    const fresh = Array.from({length:32},(_,i)=>"fresh-"+i);
    expect(boundSources(row.sourceObservationIds,fresh,row.sourceRevisions)).toEqual(fresh);
  }
  expect(await sync(delta)).toMatchObject({nodesWritten:0,edgesWritten:0});
  const fresh = Array.from({length:32},(_,i)=>"fresh-"+i);
  for (const row of [...seed.graphNodes,...seed.graphEdges]) row.sourceObservationIds = fresh;
  await persistGraphDelta(b.kv,seed.graphNodes,seed.graphEdges);
  expect(await sync(delta)).toMatchObject({nodesWritten:0,edgesWritten:0});
  const rotated = await b.read();
  expect(rotated.node?.sourceObservationIds).toEqual(fresh);
  expect(rotated.edge?.sourceObservationIds).toEqual(fresh);
});

it("keeps room for extracted citations after a bulk addition and replacement",async () => {
  const f = await fixture("project","bounded");
  await f.apply({...put(),observationRefs:[ref("2")]},"start");
  const extra = Array.from({length:31},(_,i)=>ref("added-"+i));
  for (const {observationId:id} of extra) await f.kv.set(KV.observations("A"),id,{id,sessionId:"A",title:id});
  await f.apply({...put(),observationRefs:extra},"bulk");
  await f.apply(fix,"correct");
  const {node} = await f.read();
  expect(node?.sourceObservationIds).toHaveLength(32);
  const next = boundSources(node!.sourceObservationIds,["extracted"],node!.sourceRevisions);
  expect(next).toHaveLength(32);
  expect(next).toEqual(expect.arrayContaining(["4","extracted"]));
  expect(next).not.toContain("2");
});

it.each(["equal", "newer"])("retains the replacement citation on a full bounded %s receiver", async age => {
  const a = await fixture("project","bounded");
  const b = await fixture("project","bounded");
  await a.apply(put(),"seed");
  const stale = await meshGraphDelta(a.kv,0,true,true);
  await a.apply(fix,"correct-node");
  await a.apply({...fix,targetKind:"edge",targetId:"e"},"correct-edge");
  const delta = await meshGraphDelta(a.kv,0,true,true);
  for (const row of [...stale.graphNodes, ...stale.graphEdges]) {
    const peer = [...delta.graphNodes,...delta.graphEdges].find(other => other.id === row.id)!;
    row.updatedAt = age === "newer" ? "2099-01-01" : peer.updatedAt ?? peer.createdAt;
    row.sourceObservationIds = ["2",...Array.from({length:31},(_,i) => "peer-" + i)];
  }
  const sync = (batch: typeof stale) => persistGraphRecords(b.kv,batch.graphNodes,batch.graphEdges,
    {mode:"lww",graphScope:"project"});
  await sync(stale);
  await sync(delta);
  const {node,edge} = await b.read();
  for (const row of [node,edge]) {
    expect(row?.sourceObservationIds).toHaveLength(32);
    expect(row?.sourceObservationIds).not.toContain("2");
    expect(row?.sourceObservationIds).toEqual(expect.arrayContaining(["4","peer-0","peer-30"]));
    const next = boundSources(row!.sourceObservationIds,Array.from({length:32},(_,i) => "fresh-"+i),row!.sourceRevisions);
    expect(next).toContain("4");
    expect(next).toHaveLength(32);
  }
  expect(await sync(delta)).toMatchObject({nodesWritten:0, edgesWritten:0});
});

it.each(["all", "bounded"])("keeps corrected sources across stale peers and explicit reversals in %s", async mode => {
  const a = await fixture("project", mode);
  const b = await fixture("project", mode);
  const sync = async (peer: typeof a, delta: Awaited<ReturnType<typeof meshGraphDelta>>) =>
    persistGraphRecords(peer.kv, delta.graphNodes, delta.graphEdges, { mode: "lww", graphScope: "project" });
  await a.apply(put(), "seed");
  const stale = await meshGraphDelta(a.kv, 0, true, true);
  await sync(b, stale);
  const edgeFix = { ...fix, targetKind: "edge", targetId: "e" };
  await a.apply(fix, "node-fix");
  await a.apply(edgeFix, "edge-fix");
  const corrected = await meshGraphDelta(a.kv, 0, true, true);
  await sync(b, corrected);
  expect(await sync(b, corrected)).toMatchObject({ nodesWritten: 0, edgesWritten: 0 });
  await sync(a, await meshGraphDelta(b.kv, 0, true, true));
  for (const row of [...stale.graphNodes, ...stale.graphEdges]) {
    row.updatedAt = "2099-01-01";
    row.sourceObservationIds.push("peer-only");
  }
  await sync(b, stale);
  for (const peer of [a, b]) {
    const { node, edge } = await peer.read();
    for (const row of [node, edge]) {
      expect(row?.sourceObservationIds).not.toContain("2");
      expect(row?.sourceObservationIds).toContain("4");
      if (peer === b) expect(row?.sourceObservationIds).toContain("peer-only");
    }
  }
  await a.apply({ ...fix, from: fix.to, to: fix.from }, "undo-node");
  await a.apply({ ...edgeFix, from: fix.to, to: fix.from }, "undo-edge");
  await sync(b, await meshGraphDelta(a.kv, 0, true, true));
  await sync(b, corrected);
  const { node, edge } = await b.read();
  for (const row of [node, edge]) {
    expect(row?.sourceObservationIds).not.toContain("4");
    expect(row?.sourceObservationIds).toEqual(expect.arrayContaining(["2", "peer-only"]));
  }
});

it.each(["all","bounded"])("keeps a Mesh correction through local re-extraction in %s", async mode => {
  const a = await fixture("project", mode);
  const b = await fixture("project", mode);
  await a.apply(put(), "seed");
  const stale = await meshGraphDelta(a.kv, 0, true, true);
  const sync = async (from: typeof a, to: typeof a) => {
    const delta = await meshGraphDelta(from.kv, 0, true, true);
    await persistGraphRecords(to.kv, delta.graphNodes, delta.graphEdges, {mode:"lww",graphScope:"project"});
  };
  await sync(a,b);
  await a.apply(fix, "correct-node");
  await a.apply({...fix, targetKind:"edge", targetId:"e"}, "correct-edge");
  await sync(a,b);
  for (const row of [...stale.graphNodes, ...stale.graphEdges]) row.sourceObservationIds = ["2","fresh"];
  await persistGraphDelta(b.kv, stale.graphNodes, stale.graphEdges);
  await sync(b,a);
  await sync(a,b);
  for (const peer of [a,b]) {
    const {node,edge} = await peer.read();
    for (const row of [node,edge]) {
      expect(row?.sourceObservationIds).not.toContain("2");
      expect(row?.sourceObservationIds).toEqual(expect.arrayContaining(["4","fresh"]));
    }
  }
});

it("rejects malformed source revision records before updating a peer", async () => {
  const { kv, apply, read } = await fixture();
  await apply(put(), "seed");
  const before = await read();
  const delta = await meshGraphDelta(kv, 0, true, true);
  delta.graphEdges[0].sourceRevisions = { ["a".repeat(64)]: -1 };
  await expect(persistGraphRecords(kv, delta.graphNodes, delta.graphEdges,
    { mode: "lww", graphScope: "project" })).rejects.toThrow();
  delete delta.graphEdges[0].sourceRevisions;
  delta.graphEdges[0].retiredSourceAdditions = { ["b".repeat(64)]: -1 };
  await expect(persistGraphRecords(kv, delta.graphNodes, delta.graphEdges,
    { mode: "lww", graphScope: "project" })).rejects.toThrow();
  delete delta.graphEdges[0].retiredSourceAdditions;
  delta.graphEdges[0].sourceAdditions = { [digest("1")]: 100 };
  delta.graphEdges[0].retiredSourceAdditions = { [digest("1")]: 200 };
  await expect(persistGraphRecords(kv, delta.graphNodes, delta.graphEdges,
    { mode: "lww", graphScope: "project" })).rejects.toThrow();
  delete delta.graphEdges[0].retiredSourceAdditions;
  delta.graphEdges[0].sourceAdditions = Object.fromEntries(Array.from({length:33},(_,i)=>[digest(i),1]));
  await expect(persistGraphRecords(kv, delta.graphNodes, delta.graphEdges,
    { mode: "lww", graphScope: "project" })).rejects.toThrow();
  delta.graphEdges[0].sourceAdditions = { ["b".repeat(64)]: -1 };
  await expect(persistGraphRecords(kv, delta.graphNodes, delta.graphEdges,
    { mode: "lww", graphScope: "project" })).rejects.toThrow();
  expect(await read()).toEqual(before);
});

it.each(["bounded","all"])("isolates edit, correction and project purge in %s",async mode=>{
  const {apply,edit,read,store,compress,writes,calls} = await fixture("project",mode);
  expect(await edit(put())).toMatchObject({success:true,dryRun:true});
  expect(writes()).toEqual([]);
  await apply(put("B"),"put");
  const before = structuredClone([...store].filter(([k])=>k.includes(":generation:")));
  await apply(put(),"put");
  const original = await read();
  const req = await apply(fix,"fix");
  expect((await read()).node?.sourceObservationIds).toEqual(["1","4","3"]);
  expect((await read()).edge).toEqual(original.edge);
  calls.length=0;
  expect(await edit(req)).toMatchObject({success:true});
  expect(await edit({...req,to:ref("1")})).toMatchObject({success:false});
  expect(writes()).toHaveLength(0);
  await apply({...fix,targetKind:"edge",targetId:"e"},"edge");
  expect((await read()).edge?.sourceObservationIds).toEqual(["1","4","3"]);
  const drop = await apply(purge,"drop");
  calls.length=0;
  expect(await edit(drop)).toMatchObject({success:true});
  expect(writes()).toEqual([]);
  expect(await read()).toEqual({node:null,edge:null});
  await apply(put(),"next");
  expect((await read()).node?.project).toBe("A");
  for(const [key,value] of before) expect(store.get(key)).toEqual(value);
  expect((await read("B")).node?.sourceObservationIds).toEqual(["1","2","3"]);
  expect(compress).not.toHaveBeenCalled();
});

it.each(["missing","deleted","wrong project","foreign node","foreign endpoint","bad flag","global purge","no preview"])(
  "rejects %s without writes",async kind=>{
    const {calls,kv,edit,writes,apply}=await fixture(kind==="global purge"?"global":"project");
    let data:any = put();
    if(kind==="missing") data.observationRefs=[ref("missing")];
    if(kind==="deleted") await kv.delete(KV.observations("A"),"1");
    if(kind==="wrong project") data.observationRefs=[ref("1","B")];
    if(kind==="foreign node") data.nodes=[{...nodes[0],project:"B"}];
    if(kind==="foreign endpoint"){await apply(put("B"),"seed");data.nodes=[nodes[1]];}
    if(kind==="bad flag") data.dryRun="false";
    if(kind==="global purge") data=purge;
    if(kind==="no preview") data.dryRun=false;
    calls.length=0;
    expect(await edit(data)).toMatchObject({success:false});
    expect(writes()).toEqual([]);
  });

it.each(["new","changed","deleted source","changed source"])("invalidates preview after %s",async kind=>{
  const {calls,apply,prepare,edit,kv,writes}=await fixture();
  await apply(put(),"seed");
  const req=await prepare(fix);
  if(kind==="new") await apply({...put(),edges:[{...edges[0],id:"f",type:"imports"}]},"add");
  if(kind==="changed") await apply({...fix,targetKind:"edge",targetId:"e"},"change");
  if(kind==="deleted source") await kv.delete(KV.observations("A"),"4");
  if(kind==="changed source") await kv.set(KV.observations("A"),"4",{id:"4",sessionId:"A",title:"changed"});
  calls.length=0;
  expect(await edit(req)).toMatchObject({success:false});
  expect(writes()).toEqual([]);
});

it.each(["mid-journal","lost reply"])("recovers %s and never repeats a completed request",async point=>{
  const {prepare,edit,kv,calls,writes,intercept,read,store,compress}=await fixture();
  const req=await prepare(put());
  let armed=false, failed=false;
  intercept(async(id,p)=>{
    if(id!=="state::set") return;
    if(p.value?.pendingMutation) armed=true;
    else if(armed && !failed && (point==="mid-journal"?p.scope.startsWith(KV.graphNodes):p.scope.startsWith(KV.graphSnapshot))){
      failed=true;
      if(point==="lost reply") store.get(p.scope)!.set(p.key,p.value);
      throw Error("interrupted");
    }
  });
  await expect(edit(req)).rejects.toThrow("interrupted");
  intercept();
  calls.length=0;
  expect(await edit(req)).toMatchObject({success:true});
  if(point==="lost reply") expect(writes()).toEqual([]);
  expect((await read()).edge?.sourceObservationIds).toEqual(["1","2","3"]);
  calls.length=0;
  expect(await edit(req)).toMatchObject({success:true});
  expect(writes()).toEqual([]);
  expect(compress).not.toHaveBeenCalled();
  expect(await (await projectGraph(kv,"A")).get(KV.graphSnapshot,"current")).toMatchObject({dirty:false,stats:{totalNodes:2,totalEdges:1}});
});

it("refuses edits while a selective forget is in flight",async()=>{
  const {handlers,edit,intercept,prepare,writes,calls}=await fixture();
  const req=await prepare(put());
  let release!:()=>void;
  const gate=new Promise<void>(r=>release=r);
  let enter!:()=>void;
  const entered=new Promise<void>(r=>enter=r);
  intercept(async(id,p)=>{if(id==="state::get"&&p.scope===KV.observations("A")){enter();await gate;}});
  const pending=handlers.get("mem::forget")!({sessionId:"A",observationIds:["1"]});
  await entered;
  calls.length=0;
  try {
    expect(await edit(req)).toMatchObject({success:false});
    expect(writes()).toEqual([]);
  } finally { release();await pending; }
});

it("retains source ownership across correction and hides old postings",async()=>{
  const {apply,handlers}=await fixture();
  await apply(put(),"seed");
  await apply(fix,"fix");
  const owners=async (sourceId:string)=>(await handlers.get("mem::graph-query")!({
    project:"A",sourceKind:"observation",sourceId
  })).sourceOwners;
  expect(await owners("4")).toEqual([{kind:"node",id:"n"}]);
  expect(await owners("2")).toEqual(expect.arrayContaining([{kind:"node",id:"m"},{kind:"edge",id:"e"}]));
  expect(await owners("2")).toHaveLength(2);
});

it("rejects an existing foreign identity in global scope",async()=>{
  const {apply,edit,writes,calls}=await fixture("global","bounded");
  await apply(put("B"),"seed");
  calls.length=0;
  expect(await edit(put())).toMatchObject({success:false});
  expect(await edit(fix)).toMatchObject({success:false});
  expect(writes()).toEqual([]);
});

it.each([null, "5bf13992-e958-47d3-8a4f-71998cb42035"])("fences readers that cannot honor a project epoch under %s", async root => {
  const { getGraphGeneration, setGraphGenerationListener } = await import("../src/state/graph-generation.js");
  const { kv, apply, read, store } = await fixture();
  if (root) await kv.set(KV.graphControl, "generation", root);
  await apply(put(), "seed");
  await apply(put("B"), "sibling");
  const visible: string[] = [];
  setGraphGenerationListener(async kind => { if (kind === "reset") visible.push((await read()).node?.id ?? "empty"); });
  try {
    await apply(purge, "purge");
    const restarted = createGraphIndexState(store).kv;
    const pointer = await restarted.get<string>(KV.graphControl, "generation");
    // The merge-base daemon accepts only a missing root or a bare UUID.
    expect.soft(pointer != null && !/^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/.test(pointer)).toBe(true);
    expect.soft(visible).toEqual(["empty"]);
    expect(await getGraphGeneration(restarted)).toBe(root);
    expect(await (await projectGraph(restarted,"A")).get(KV.graphNodes,"n")).toBeNull();
    expect(await (await projectGraph(restarted,"B")).get(KV.graphNodes,"n")).toMatchObject({project:"B"});
    await apply(put(), "next");
    expect((await read()).node?.id).toBe("n");
  } finally { setGraphGenerationListener(null); }
});

it("notifies after a committed epoch write loses its acknowledgement and never on replay", async () => {
  const { setGraphGenerationListener } = await import("../src/state/graph-generation.js");
  const { apply, edit, prepare, read, intercept, store } = await fixture();
  await apply(put(),"seed");
  const req = await prepare(purge,"drop");
  const changes: string[] = [];
  setGraphGenerationListener(async kind => { changes.push(kind); });
  try {
    intercept(async(id,p) => {
      if(id==="state::set" && p.key.startsWith("epoch:")) {
        store.get(p.scope)!.set(p.key,p.value);
        throw Error("lost epoch acknowledgement");
      }
    });
    await expect(edit(req)).rejects.toThrow("lost epoch acknowledgement");
    intercept();
    expect((await read()).node).toBeNull();
    expect(changes).toEqual(["reset"]);
    expect(await edit(req)).toMatchObject({success:true});
    expect(changes).toEqual(["reset"]);
  } finally { setGraphGenerationListener(null); }
});

it("refuses stale replacement publication after any project epoch rotates", async () => {
  const { prepareGraphGeneration } = await import("../src/state/graph-generation.js");
  const { kv, apply, read } = await fixture();
  for (const round of [1,2]) {
    await apply(put(),"seed-"+round);
    const staged = await prepareGraphGeneration(kv, () => Promise.resolve());
    try {
      await apply(purge,"purge-"+round);
      expect.soft(await staged.current()).toBe(false);
      expect(await staged.publish()).toBe(false);
      expect((await read()).node).toBeNull();
    } finally { await staged.discard(); }
  }
});

it("keeps the project reachable when the compatibility marker cannot be written", async () => {
  const { apply, edit, prepare, read, intercept } = await fixture();
  await apply(put(),"seed");
  const req = await prepare(purge,"purge");
  intercept(async (id,p) => {
    if (id==="state::set" && p.scope===KV.graphControl && p.key==="generation") throw Error("guard unavailable");
  });
  await expect(edit(req)).rejects.toThrow("guard unavailable");
  intercept();
  expect((await read()).node?.id).toBe("n");
  expect(await edit(req)).toMatchObject({success:true});
});

it("keeps the live project on interrupted purge and invalidates earlier previews",async()=>{
  const {apply,edit,prepare,intercept,read}=await fixture();
  await apply(put(),"seed");
  const old=await prepare(fix);
  const req=await prepare(purge,"purge");
  intercept(async(id,p)=>{if(id==="state::set" && p.key.startsWith("epoch:")) throw Error("interrupted");});
  await expect(edit(req)).rejects.toThrow("interrupted");
  intercept();
  expect((await read()).node?.id).toBe("n");
  expect(await edit(req)).toMatchObject({success:true,physicalStorageRetained:true});
  await apply(put(),"seed-again");
  expect(await edit(old)).toMatchObject({success:false});
});

it("applies only one concurrent retry even with reordered arguments",async()=>{
  const {prepare,edit,writes,calls}=await fixture();
  const req=await prepare(put());
  const reordered=Object.fromEntries(Object.entries(req).reverse());
  calls.length=0;
  for(const result of await Promise.all([edit(req),edit(reordered)])) expect(result.success).toBe(true);
  expect(writes().filter(w=>w.key?.startsWith("edit:"))).toHaveLength(1);
});

import {createGraphIndexReader} from "../src/state/graph-retrieval-index.js";

it("rejects a reader pinned before purge even though the root is unchanged",async()=>{
  const {kv,apply}=await fixture();
  await apply(put(),"one");
  const reader=await createGraphIndexReader(await projectGraph(kv,"A"));
  expect(await reader!.finish()).toBe(true);
  await apply(purge,"drop");
  expect(await reader!.finish()).toBe(false);
});
it("reports the live project index after a purge and rejects the previous view", async () => {
  const { getGraphIndexMigrationStatus } = await import("../src/state/graph-index-migration.js");
  const { kv, apply } = await fixture();
  await apply(put(), "one");
  const prior = await projectGraph(kv, "A");
  await apply(purge, "drop");
  await apply(put(), "two");
  const live = await projectGraph(kv, "A");
  expect.soft(await getGraphIndexMigrationStatus(prior)).toMatchObject({ ready: false });
  expect(await getGraphIndexMigrationStatus(live)).toMatchObject({ ready: true });
});
it("allows new readers and queries after project rotation",async()=>{
  const {kv,apply,handlers}=await fixture();
  await apply(put(),"one");
  await apply(purge,"drop");
  await apply(put(),"two");
  const reader=await createGraphIndexReader(await projectGraph(kv,"A"));
  expect(await reader!.finish()).toBe(true);
  const result=await handlers.get("mem::graph-query")!({project:"A",query:"jwt"});
  expect(result.nodes.map((n:GraphNode)=>n.id)).toContain("m");
});
it("plans and applies all operations using point reads only",async()=>{
  const {apply,calls}=await fixture();
  await apply(put(),"one");
  await apply(fix,"two");
  await apply(purge,"three");
  expect(calls.filter(c=>c.id.startsWith("state::list") &&
    [KV.graphNodes,KV.graphEdges].some(s=>c.scope?.startsWith(s)))).toEqual([]);
});
it.each(["removed","foreign"])("repairs a %s source without weakening replacement checks",async scenario=>{
  const {kv,apply,read,edit,writes,calls}=await fixture();
  await apply(put(),"seed");
  await kv.delete(KV.observations("A"),"2");
  const change={...fix,from:ref("2",scenario==="removed"?"A":"B")};
  calls.length=0;
  expect(await edit({...change,to:ref("4","B")})).toMatchObject({success:false});
  expect(await edit({...change,from:ref("5")})).toMatchObject({success:false});
  expect(writes()).toEqual([]);
  await apply(change,"fix");
  expect((await read()).node?.sourceObservationIds).toEqual(["1","4","3"]);
});
it("audits each committed change once and skips previews, conflicts and replies",async()=>{
  const {apply,store,prepare,edit,writes,calls}=await fixture();
  for(const [data,targets] of [[put(),["n","m","e"]],[fix,["n"]],[purge,["A"]]] as const){
    const req=await prepare(data,data.operation);
    expect(await edit({...req,fingerprint:"wrong"})).toMatchObject({success:false});
    expect(writes()).toEqual([]);
    await apply(data,data.operation);
    const audit=[...store].filter(([s])=>s.startsWith("mem:audit:")).flatMap(([,m])=>[...m.values()] as any[])
      .filter(a=>a.functionId==="mem::graph-edit" && a.details.requestId===data.operation);
    expect(audit).toHaveLength(1);
    expect(audit[0]).toMatchObject({targetIds:targets,details:{operation:data.operation,project:"A",fingerprint:req.fingerprint}});
    calls.length=0;
    expect(await edit(req)).toMatchObject({success:true});
    expect(writes()).toEqual([]);
  }
});


it.each([false,true])("recovers the original edit and audit after two project purges (interrupted %s)", async interrupted => {
  const { apply, edit, prepare, read, store, calls, writes, intercept } = await fixture();
  const req = await prepare(put(),"original");
  vi.useFakeTimers({toFake:["Date"]});
  try {
    vi.setSystemTime(new Date("2026-01-31T23:59:50Z"));
    if (interrupted) {
      intercept(async (id,p) => {
        if (id==="state::set" && p.value?.functionId==="mem::graph-edit") throw Error("audit unavailable");
      });
      await expect(edit(req)).rejects.toThrow("audit unavailable");
      intercept();
    } else expect(await edit(req)).toMatchObject({success:true});
    vi.setSystemTime(new Date("2026-02-01T00:00:01Z"));
    const first = await apply(purge,"first");
    await apply(put(),"new");
    await apply(purge,"second");
    calls.length=0;
    expect(await edit({...req,fingerprint:"wrong"})).toMatchObject({success:false});
    expect(await edit(req)).toMatchObject({success:true});
    expect(writes().every(w=>w.scope.startsWith("mem:audit:"))).toBe(true);
    const audit = [...store].filter(([s])=>s.startsWith("mem:audit:"))
      .flatMap(([,m])=>[...m.values()] as {functionId:string;details?:{requestId?:string};timestamp:string}[])
      .filter(a=>a.functionId==="mem::graph-edit" && a.details?.requestId==="original");
    expect(audit).toHaveLength(1);
    expect(audit[0].timestamp).toMatch(/^2026-01-/);
    calls.length=0;
    expect(await edit(req)).toMatchObject({success:true});
    expect(await edit(first)).toMatchObject({success:true});
    expect((await read()).node).toBeNull();
    expect(writes()).toEqual([]);
  } finally { vi.useRealTimers(); }
});

it("delivers the graph edit audit once after a lost acknowledgement", async()=>{
  const { addAuditListener } = await import("../src/functions/audit.js");
  const {prepare,edit,intercept,calls,writes,store}=await fixture();
  const req=await prepare(put());
  const received=vi.fn();
  const unsubscribe=addAuditListener(received);
  try {
    intercept(async (id,p)=>{
      if (id==="state::set" && p.value?.functionId==="mem::graph-edit") {
        store.set(p.scope,new Map([[p.key,structuredClone(p.value)]]));
        throw Error("reply lost");
      }
    });
    await expect(edit(req)).rejects.toThrow("reply lost");
    expect(received).toHaveBeenCalledTimes(1);
    intercept();
    calls.length=0;
    expect(await edit(req)).toMatchObject({success:true});
    expect(writes()).toEqual([]);
    expect(received).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({operation:"graph_edit"}));
  } finally { unsubscribe(); }
});

it("repairs an interrupted audit without committing the graph twice", async()=>{
  const {prepare,edit,intercept,calls,writes}=await fixture();
  const req=await prepare(put());
  intercept(async (id,p)=>{
    if (id==="state::set" && p.value?.functionId==="mem::graph-edit") throw Error("audit unavailable");
  });
  await expect(edit(req)).rejects.toThrow("audit unavailable");
  intercept();
  calls.length=0;
  expect(await edit(req)).toMatchObject({success:true});
  expect(writes().every(w=>w.scope.startsWith("mem:audit:"))).toBe(true);
  expect(writes().filter(w=>w.key?.startsWith("aud_"))).toHaveLength(1);
  calls.length=0;
  expect(await edit(req)).toMatchObject({success:true});
  expect(writes()).toEqual([]);
});
