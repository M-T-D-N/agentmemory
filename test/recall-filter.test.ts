import { afterEach, expect, it, vi } from "vitest";
import { mockSdk, mockKV, currentAuditScope } from "./helpers/mocks.js";
import { parseJsonlText } from "../src/replay/jsonl-parser.js";
import { buildSyntheticCompression } from "../src/functions/compress-synthetic.js";
import { registerLessonsFunctions } from "../src/functions/lessons.js";
import { origin, matchesRecall } from "../src/state/recall-filter.js";
import { KV } from "../src/state/schema.js";
import { indexObservationSession } from "../src/state/obs-index.js";
import { registerSearchFunction, getSearchIndex, setHybridRanker } from "../src/functions/search.js";
import { registerSmartSearchFunction } from "../src/functions/smart-search.js";
import { registerTimelineFunction } from "../src/functions/timeline.js";
import { HybridSearch } from "../src/state/hybrid-search.js";
import { GraphRetrieval } from "../src/functions/graph-retrieval.js";
import { VectorIndex } from "../src/state/vector-index.js";
import * as access from "../src/functions/access-tracker.js";
import { writeTurnText } from "../src/functions/observation-source.js";
import { createGraphIndexState } from "./helpers/graph-index-state.js";
import { initializeGraphIndex } from "../src/state/graph-retrieval-index.js";
import { registerApiTriggers } from "../src/triggers/api.js";
import { registerMcpEndpoints } from "../src/mcp/server.js";
import { address } from "../src/functions/lifecycle.js";

const idx = getSearchIndex();
const query = "midpointfixture";
const stamp = "2026-12-01T00:00:00Z";
const user = { author: "user", sourceKind: "question", trackAccess: false };
function row(id: string, role = "assistant", sessionId = "s"): any {
  return {
    id,
    type: "conversation",
    timestamp: stamp,
    title: role === "user" ? "short" : query,
    narrative: role === "user" ? query : query.repeat(4),
    sessionId,
    importance: 1,
    concepts: [],
    facts: [],
    files: [],
    ...(role ? { codexTurn: { turnId: id, role, event: role === "user" ? "prompt_submit" : "stop" } } : {}),
  };
}
afterEach(() => {
  setHybridRanker(null);
  idx.clear();
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
});
function setup() {
  const kv = mockKV(),
    sdk = mockSdk({ looseTrigger: true });
  const hybrid = new HybridSearch(idx, null, null, kv as never, 1, 0, 0);
  registerSearchFunction(sdk as never, kv as never);
  registerSmartSearchFunction(sdk as never, kv as never, hybrid.search.bind(hybrid));
  registerTimelineFunction(sdk as never, kv as never);
  const call = (id: string, data: object) => sdk.trigger("mem::" + id, data) as Promise<any>;
  return { kv, sdk, call };
}
it.each(["same", "later"])("excludes tool narration from answers when a tool appears in the %s record", mode => {
  const text = { type: "text", text: "Checking" };
  const tool = { type: "tool_use", id: "ref", name: "Read", input: {} };
  const records = [...(mode === "same" ? [[text, tool]] : [[text], [tool]]), [{ ...text, text: "Done" }]];
  const input = records.map(content => JSON.stringify({ type: "assistant", sessionId: "s",
    message: { role: "assistant", content } })).join("\n");
  const stops = parseJsonlText(input).observations.filter(o => o.hookType === "stop");
  expect(stops.map(o => origin(buildSyntheticCompression(o)))).toEqual(["derived", "answer"]);
  const narration = buildSyntheticCompression(stops[0]);
  expect(matchesRecall(narration, { author: "assistant" })).toBe(true);
  expect(matchesRecall(narration, { author: "unknown" })).toBe(false);
  expect(matchesRecall(narration, { sourceKind: "answer" })).toBe(false);
  idx.add(narration);
  expect(idx.search("Checking", 5, "all", idx.scopeFilter(undefined, undefined, { author: "assistant" })).map(hit => hit.obsId)).toContain(narration.id);
});

it.each([true, false])("groups consecutive assistant fragments before a tool boundary (%s)", usesTool => {
  const content = ["left", "right"].map(text => [{ type: "text", text }]);
  const messages: unknown[] = [...content];
  if (usesTool) messages.push([{ type: "tool_use", id: "ref", name: "Read", input: {} }]);
  const input = messages.map(content => JSON.stringify({ type: "assistant", sessionId: "s",
    message: { role: "assistant", content } })).join("\n");
  const stops = parseJsonlText(input).observations.filter(o => o.hookType === "stop");
  expect(stops.map(o => matchesRecall(buildSyntheticCompression(o), { sourceKind: "answer" })))
    .toEqual([!usesTool, !usesTool]);
});

it("does not audit lesson queries inside read-only smart search", async () => {
  const { sdk, kv, call } = setup();
  registerLessonsFunctions(sdk as never, kv as never);
  const audits = async () => (await kv.list<{ operation: string }>(currentAuditScope())).filter(r => r.operation === "lesson_recall");
  await call("smart-search", { query, trackAccess: false });
  expect(await audits()).toHaveLength(0);
  await call("smart-search", { query });
  expect(await audits()).toHaveLength(1);
});

const corpus = () => [
  ...Array.from({ length: 100 }, (_, i) => row("obs_" + i)),
  row("obs_unknown", ""),
  row("obs_user", "user"),
];
it.each(["keyword", "hybrid", "vector", "graph"])("selects the question before topK in %s", async (mode) => {
  const { kv } = createGraphIndexState();
  const vectors = new VectorIndex();
  const all = corpus();
  for (const r of all) {
    await kv.set(KV.observations("s"), r.id, r);
    if (mode !== "vector") idx.add(r);
    vectors.add(r.id, "s", new Float32Array([1, r.id === "obs_user" ? 0.1 : 0]));
  }
  const accepts = idx.scopeFilter(undefined, undefined, user as any);
  if (mode === "keyword") {
    expect(idx.search(query, 1, "all", accepts).map((x) => x.obsId)).toEqual(["obs_user"]);
    expect(idx.search(query, 200, "all", accepts)).toHaveLength(1);
  } else if (mode === "graph") {
    await initializeGraphIndex(kv, { status: "ready" });
    await kv.set(KV.graphNodes, "n", {
      id: "n",
      name: "fixture",
      type: "concept",
      properties: {},
      createdAt: stamp,
      sourceObservationIds: all.map((r) => r.id),
    });
    const graph = new GraphRetrieval(
      kv,
      () => "observation",
      () => "s",
    );
    const results = await graph.createQuery(undefined, user as any).searchByEntities(["fixture"], 1, 1);
    expect(results.map((r) => r.obsId)).toEqual(["obs_user"]);
  } else {
    const hybrid = new HybridSearch(
      idx,
      vectors,
      { embed: async () => new Float32Array([1, 0]) } as never,
      kv,
      0.4,
      0.6,
      0,
    );
    const hits = await hybrid.search(query, 1, "all", undefined, { ...user, accepts } as any);
    expect(hits.map((h) => h.observation.id)).toEqual(["obs_user"]);
  }
});
it.each(["search", "timeline", "smart-search"])(
  "never schedules access for %s read-only calls",
  async (name) => {
    const { kv, call } = setup(),
      r = row("obs_user", "user");
    await kv.set(KV.sessions, "s", { id: "s", project: "p" });
    await kv.set(KV.observations("s"), r.id, r);
    idx.add(r);
    const log = { memoryId: r.id, count: 9, lastAt: stamp, recent: [1, 2] };
    await kv.set(KV.accessLog, r.id, structuredClone(log));
    const writes = vi.spyOn(kv, "set");
    const spy = vi.spyOn(access, "recordAccessBatch");
    const args = { query, anchor: stamp, includeLessons: false };
    const reply = await call(name, { ...args, ...user });
    expect(reply.results ?? reply.entries).toHaveLength(1);
    expect(spy).not.toHaveBeenCalled();
    await new Promise((r) => setImmediate(r));
    expect(await kv.get(KV.accessLog, r.id)).toEqual(log);
    expect(writes.mock.calls.filter(([scope]) => scope === KV.accessLog)).toHaveLength(0);
    await call(name, args);
    expect(spy).toHaveBeenCalledTimes(1);
  },
);
it("separates matching middle passages of retained questions and final answers", async () => {
  const { kv, call } = setup();
  for (const role of ["assistant", "user"]) {
    const r = row("obs_" + role, role);
    r.title = r.narrative = "preview";
    const text = await writeTurnText(
      kv as never,
      r,
      "문".repeat(15000) + " " + query + " " + "끝".repeat(15000),
    );
    await kv.set(KV.observations("s"), r.id, r);
    idx.add(r, "observation", undefined, text);
  }
  for (const [sourceKind, author] of [
    ["question", "user"],
    ["answer", "assistant"],
  ]) {
    const result = await call("smart-search", {
      query,
      sourceKind,
      author,
      trackAccess: false,
      includeLessons: false,
    });
    expect(result.results.map((x: any) => x.obsId)).toEqual(["obs_" + author]);
  }
});
it.each([
  ["search", "memory_recall"],
  ["smart-search", "memory_smart_search"],
  ["timeline", "memory_timeline"],
])("validates and forwards options on %s", async (route, name) => {
  const { kv, sdk } = setup();
  registerApiTriggers(sdk as never, kv as never);
  registerMcpEndpoints(sdk as never, kv as never);
  const handler = vi.fn(async () => ({ entries: [], results: [] }));
  sdk.registerFunction("mem::" + route, handler);
  const request = async (extra: object) => {
    const args = { query, anchor: stamp, ...extra };
    return [
      await sdk.trigger("api::" + route, { headers: {}, body: args }),
      await sdk.trigger("mcp::tools::call", { headers: {}, body: { name, arguments: args } }),
    ] as any;
  };
  for (const invalid of [
    { trackAccess: "false" },
    { trackAccess: null },
    { author: "self" },
    { sourceKind: "prompt" },
  ]) {
    const [http, mcp] = await request(invalid);
    expect(http.status_code).toBe(400);
    expect(mcp.body.isError).toBe(true);
  }
  expect(handler).not.toHaveBeenCalled();
  await request(user);
  expect(handler).toHaveBeenCalledTimes(2);
  for (const args of handler.mock.calls) expect((args as any)[0]).toMatchObject(user);
});

it("revalidates project, exclusions, live versions and turn identity before injection", async () => {
  const { call, kv } = setup();
  const r = row("obs_answer"),
    other = row("obs_other", "assistant", "b");
  for (const [project, rec] of [
    ["p", r],
    ["b", other],
  ] as const) {
    await kv.set(KV.sessions, rec.sessionId, { id: rec.sessionId, project });
    await kv.set(KV.observations(rec.sessionId), rec.id, {
      ...rec,
      narrative: project === "p" ? "first version" : "foreign",
    });
    idx.add(rec);
  }
  const ask = (turnId: string) =>
    call("search", {
      query,
      project: "p",
      trackAccess: false,
      promptRecall: { sessionId: "thread", turnId },
    });
  const outputs = await Promise.all([ask("t"), ask("t")]);
  expect(outputs.filter((x) => x.context)).toHaveLength(1);
  expect(outputs.find((x) => x.context).context).toContain("first version");
  expect(outputs.find((x) => x.context).context).not.toContain("foreign");
  expect((await ask("unchanged")).context).toBe("");
  const scope = KV.observations("s");
  await kv.set(scope, r.id, { ...r, narrative: "second version" });
  expect((await ask("t2")).context).toContain("second version");
  await kv.set(KV.lifecycle, "active", true);
  const key = address("p", "observation", r.id, "s");
  await kv.set(KV.lifecycle, key, { phase: "hidden" });
  expect((await ask("t3")).context).toBe("");
  await kv.set(KV.lifecycle, key, { op: "forget:job" });
  expect((await ask("t4")).context).toBe("");
  await kv.delete(KV.lifecycle, key);
  await kv.delete(scope, r.id);
  expect((await ask("t5")).context).toBe("");
  await kv.set(scope, r.id, { ...r, narrative: "latest" });
  const get = kv.get.bind(kv);
  const spy = vi.spyOn(kv, "get").mockImplementation(async (s, k) => {
    if (s === KV.lifecycle) throw Error("offline");
    return get(s, k) as any;
  });
  await expect(ask("retry")).rejects.toThrow("offline");
  spy.mockRestore();
  expect((await ask("retry")).context).toContain("latest");
});

it("hydrates legacy keyword origins before hybrid ranking", async () => {
  const { kv, call } = setup();
  for (const r of corpus()) {
    await kv.set(KV.observations("s"), r.id, r);
    idx.add(r);
  }
  const old = JSON.parse(idx.serialize());
  for (const [, entry] of old.entries) delete entry.origin;
  idx.restoreFrom(
    (await import("../src/state/search-index.js")).SearchIndex.deserialize(JSON.stringify(old)),
  );
  await kv.delete(KV.observations("s"), "obs_0");
  const reply = await call("smart-search", { query, limit: 1, ...user });
  expect(reply.results.map((x: any) => x.obsId)).toEqual(["obs_user"]);
  expect(idx.scopeFilter(undefined, undefined, user as any)!("obs_0")).toBe(false);
});
it("blocks interrupted archive rows before search, expansion and timeline delivery", async () => {
  const { kv, call } = setup(),
    r = row("obs_user", "user");
  await kv.set(KV.sessions, "s", { id: "s", project: "p" });
  await kv.set(KV.observations("s"), r.id, r);
  idx.add(r);
  await kv.set(KV.lifecycle, "active", true);
  await kv.set(KV.lifecycle, address("p", "observation", r.id, "s"), { phase: "moving" });
  const args = { query, project: "p", anchor: stamp, ...user };
  expect((await call("search", args)).results).toEqual([]);
  expect((await call("smart-search", { ...args, expandIds: [r.id] })).results).toEqual([]);
  expect((await call("timeline", args)).entries).toEqual([]);
});
it("treats memory as derived and never assumes an unknown author is a user", async () => {
  const { call, kv } = setup(),
    r = row("obs_unknown", "");
  await kv.set(KV.observations("s"), r.id, r);
  idx.add(r);
  const args = { query, includeLessons: false, trackAccess: false };
  expect((await call("smart-search", { ...args, author: "user" })).results).toHaveLength(0);
  expect(
    (await call("smart-search", { ...args, sourceKind: "derived", author: "unknown" })).results,
  ).toHaveLength(1);
});

it.each([false, true])("retries failed prompt lookups with fresh text (hybrid=%s)", async (hybrid) => {
  const { call, kv } = setup();
  if (hybrid) {
    const ranker = new HybridSearch(idx, null, null, kv as never, 1, 0, 0);
    setHybridRanker(ranker.search.bind(ranker));
  }
  const r = row("obs_offline");
  const scope = KV.observations("s");
  await kv.set(KV.sessions, "s", { id: "s", project: "p" });
  await kv.set(scope, r.id, r);
  idx.add(r);
  const read = kv.get.bind(kv);
  const fault = vi.spyOn(kv, "get").mockImplementation(async (s, k) => {
    if (s === scope) throw Error("source unavailable");
    return read(s, k) as any;
  });
  const ask = () =>
    call("search", {
      query,
      project: "p",
      trackAccess: false,
      promptRecall: { sessionId: "thread", turnId: "read-fault" },
    });
  await expect(ask()).rejects.toThrow("source unavailable");
  fault.mockRestore();
  await kv.set(scope, r.id, { ...r, narrative: "recovered text" });
  expect((await ask()).context).toBe("recovered text");
});

it("hides interrupted archives by default across ordinary recall", async () => {
  const { kv, call } = setup(), r = row("obs_visible");
  await kv.set(KV.sessions, "s", { id: "s", project: "p" });
  await kv.set(KV.observations("s"), r.id, r);
  idx.add(r);
  await kv.set(KV.lifecycle, "active", true);
  await kv.set(KV.lifecycle, address("p", "observation", r.id, "s"), { phase: "moving" });
  const args = { query, project: "p", anchor: stamp };
  expect.soft((await call("search", args)).results).toEqual([]);
  expect.soft((await call("smart-search", { ...args, expandIds: [r.id] })).results).toEqual([]);
  expect.soft((await call("timeline", args)).entries).toEqual([]);
});
it.each(["a","z","exact","active"])("finds an in-project partial match despite rejected source lists (rank %s)", async prefix => {
  const {kv} = createGraphIndexState();
  await initializeGraphIndex(kv, {status:"ready"});
  if (prefix==="active") await kv.set(KV.lifecycle,"active",true);
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  await kv.set(KV.sessions,"other",{id:"other",project:"outside"});
  await kv.set(KV.observations("s"),"obs_ok",row("obs_ok","user"));
  const node = {type:"concept",createdAt:stamp,properties:{}};
  await kv.set(KV.graphNodes,"good",{...node,id:"good",name:"dense-"+prefix,sourceObservationIds:["obs_ok"]});
  for(let i=0;i<10;i++) {
    const id="outside"+i;
    const ids=Array.from({length:32},(_,j)=>"obs_"+i+"_"+j);
    for(const obs of ids) await kv.set(KV.observations("other"),obs,row(obs,"user","other"));
    await kv.set(KV.graphNodes,id,{...node,id,name:prefix==="exact"||prefix==="active"?"dense":"dense-m"+i,sourceObservationIds:ids});
  }
  const q = new GraphRetrieval(kv,()=>"observation",id=>id==="obs_ok"?"s":"other")
    .createQuery(async (_row,sid,read) => (await read<{project:string}>(KV.sessions,sid))?.project==="p");
  expect((await q.searchByEntities(["dense"],1,5)).map(hit=>hit.obsId)).toEqual(["obs_ok"]);
});

it.each(["exact","partial","late exact","wide exact","later term","wide partial","ranked partial","ranked held","reversed held",
  "short term","dense short term","shared character","same initial","last slot","inner citation","selected citations","underfilled citations","last partial"])("preserves %s hits across a full candidate group",async match=>{
  const {kv,calls} = createGraphIndexState();
  await initializeGraphIndex(kv,{status:"ready"});
  await kv.set(KV.lifecycle,"active",true);
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  for(const id of ["obs_ok","obs_shared"]) await kv.set(KV.observations("s"),id,row(id,"user"));
  const add = (id:string,name:string,ids:string[])=>kv.set(KV.graphNodes,id,{
    id,name,type:"concept",createdAt:stamp,properties:{},sourceObservationIds:ids,
  });
  const held = async(id:string,count:number)=>{
    const ids=Array.from({length:count},(_,i)=>"obs_"+id+"_"+i);
    for(const obs of ids) {
      await kv.set(KV.observations("s"),obs,row(obs,"user"));
      await kv.set(KV.lifecycle,address("p","observation",obs,"s"),{op:"archive"});
    }
    return ids;
  };
  if(match==="shared character" || match==="same initial"){
    await add("short",match==="shared character"?"ad":"de",["obs_ok"]);
    for(let i=0;i<128;i++) await add("noise"+i,"dull"+i,["obs_shared"]);
  } else if(match==="last slot"){
    await add("tail","dense-z",["obs_shared","obs_ok"]);
    for(let i=0;i<40;i++) await add("no"+i,"dense-a"+i,await held("h"+i,2));
    for(let i=0;i<24;i++) await add("exact"+i,"dense",["obs_shared"]);
  } else if(match.endsWith("short term")){
    await add("short","yz",["obs_ok"]);
    if(match==="dense short term") for(let i=0;i<17;i++) await add("later"+i,"yzy-"+i,["obs_shared"]);
    for(let i=0;i<128;i++) await add("noise"+i,"dull"+i,["obs_shared"]);
  } else if(match==="inner citation"){
    const ids=await held("hidden",31);
    ids.splice(16,0,"obs_ok");
    await add("exact","dense",ids);
    for(let i=0;i<128;i++) await add("noise"+i,"edens-"+i,["obs_shared"]);
  } else if(match.endsWith(" citations")){
    for(let i=0;i<75;i++) await add("noise"+i,"dense-z"+i,await held("no"+i,1));
    const count=match==="selected citations"?25:24;
    for(let i=0;i<count;i++) await add("high"+i,"dense-a"+i,i?["obs_shared"]:["obs_shared","obs_ok"]);
  } else if(match==="last partial"){
    await add("good","dense-hit",["obs_ok"]);
    for(let i=0;i<100;i++) await add("noise"+i,"edens-"+i,["obs_shared"]);
    for(let i=0;i<16;i++) await add("held"+i,"dense-z"+i,await held("blocked"+i,1));
    for(let i=0;i<11;i++) await add("exact"+i,"dense",await held(String(i),32));
  } else if(match==="ranked held" || match==="reversed held"){
    if(match==="ranked held") await add("good","dense-a",["obs_ok"]);
    for(let i=0;i<52;i++) await add("p"+i,"dense-z"+i,await held(String(i),1));
    if(match==="reversed held") await add("good","dense-a",["obs_ok"]);
  } else if(match==="ranked partial"){
    await add("good","dense-a",["obs_ok"]);
    for(let i=0;i<25;i++) await add("p"+i,"dense-z"+i,["obs_shared"]);
  } else if(match==="later term"){
    for(let i=0;i<6;i++) await add("a"+i,"dense",await held(String(i),32));
    await add("later","xyz-hit",["obs_ok"]);
  } else if(match==="wide partial"){
    await add("good","dense-hit",["obs_ok"]);
    for(let i=0;i<115;i++) await add("noise"+i,(i<107?"edens-":"dense-")+i,await held("near"+i,1));
    for(let i=0;i<6;i++) await add("a"+i,"dense",await held(String(i),32));
  } else if(match==="wide exact"){
    await add("good","dense",[...await held("h",31),"obs_ok"]);
    for(let i=0;i<127;i++) await add("noise"+i,"edens-"+i,["obs_shared"]);
  } else if(match==="late exact"){
    await add("good","dense",[...await held("h",31),"obs_ok"]);
    for(let i=0;i<100;i++) await add("noise"+i,"edens-"+i,["obs_shared"]);
  } else if(match==="exact"){
    for(let i=0;i<23;i++) await add("a"+i,"dense",["obs_shared"]);
    await add("b","dense",await held("b",20));
    await add("c","dense",[...await held("c",19),"obs_ok"]);
    for(let i=0;i<3;i++) await add("p"+i,"dense-"+i,["obs_shared"]);
  } else {
    await add("good","dense-hit",["obs_ok"]);
    for(let i=0;i<80;i++) await add("unrelated"+i,"edens-"+i,["obs_shared"]);
    for(let i=0;i<2;i++) await add("exact"+i,"dense",await held(String(i),32));
  }
  const query = new GraphRetrieval(kv,()=>"observation",()=>"s")
    .createQuery(async (_row,sid,read) => (await read<{project:string}>(KV.sessions,sid))?.project==="p");
  const before = calls.length;
  const names = match==="shared character" ? ["dense","xad"] : match.endsWith("term") ? ["dense","xyz"] : ["dense"];
  expect((await query.searchByEntities(names,1,5)).map(hit=>hit.obsId)).toContain("obs_ok");
  expect(calls.length-before).toBeLessThanOrEqual(514);
});

it.each(["foreign alias","later alias page","reverse terms","long suffix"])(
  "keeps distinct graph postings reachable with a dense first term (%s)",async shape=>{
    const {kv,calls}=createGraphIndexState();
    await initializeGraphIndex(kv,{status:"ready"});
    await kv.set(KV.lifecycle,"active",true);
    for(const id of ["s","other"]){
      await kv.set(KV.sessions,id,{id,project:id==="s"?"p":"elsewhere"});
      await kv.set(KV.observations(id),id,{...row(id,"user"),sessionId:id});
    }
    const add=(id:string,name:string,sessionId="other")=>kv.set(KV.graphNodes,id,{
      id,name,type:"concept",createdAt:stamp,properties:{},sourceObservationIds:[sessionId],
    });
    const term=shape==="long suffix"?"xxxxxxxxxxxxxxxxxyz":"xyz";
    const primary=shape==="foreign alias";
    await add("found",primary?"dense-hit":"yz","s");
    if (primary) await add("foreign","e");
    else if(shape==="long suffix") for(let i=0;i<10;i++) await add("later"+i,"yzy-"+i);
    else {
      for(let i=0;i<9;i++) await add("alias"+i,"yz");
      for(let i=0;i<17;i++) await add("later"+i,"yzy-"+i);
    }
    for(let i=0;i<(primary?127:128);i++) await add("noise"+i,"dull"+i);
    const query=new GraphRetrieval(kv,()=>"observation",id=>id)
      .createQuery(async (_row,sid,read)=>(await read<{project:string}>(KV.sessions,sid))?.project==="p");
    const before=calls.length;
    const names=primary?["dense"]:shape==="reverse terms"?[term,"dense"]:["dense",term];
    expect((await query.searchByEntities(names,1,5)).map(r=>r.obsId)).toEqual(["s"]);
    expect(calls.length-before).toBeLessThanOrEqual(514);
  },
);

it.each([["abcdefghijklmnopqrstuvwxyz","jk"],["x".repeat(50)+"ѱ"+"z".repeat(60),"ѱ"]])(
  "does not skip interior aliases of long terms (%s)",async (name,alias)=>{
    const {kv,calls}=createGraphIndexState();
    await initializeGraphIndex(kv,{status:"ready"});
    await kv.set(KV.observations("s"),"obs_ok",row("obs_ok"));
    await kv.set(KV.graphNodes,"inner",{
      id:"inner",name:alias,type:"concept",createdAt:stamp,properties:{},sourceObservationIds:["obs_ok"],
    });
    const query=new GraphRetrieval(kv,()=>"observation",()=>"s").createQuery();
    const before=calls.length;
    expect((await query.searchByEntities([name],1,5)).map(r=>r.obsId)).toEqual(["obs_ok"]);
    expect(calls.length-before).toBeLessThanOrEqual(514);
  },
);

it.each(["exact","partial","held"])("does not starve %s citations behind rejected graph results",async match=>{
  const {kv,calls} = createGraphIndexState();
  await initializeGraphIndex(kv,{status:"ready"});
  await kv.set(KV.lifecycle,"active",true);
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  await kv.set(KV.sessions,"other",{id:"other",project:"outside"});
  await kv.set(KV.observations("s"),"obs_ok",row("obs_ok","user"));
  const add = async (id:string,name:string,count:number,hit=false)=>{
    const ids=Array.from({length:count},(_,i)=>"obs_"+id+"_"+i);
    const sid = match==="held" ? "s" : "other";
    for(const obs of ids) {
      await kv.set(KV.observations(sid),obs,row(obs,"user",sid));
      if(match==="held") await kv.set(KV.lifecycle,address("p","observation",obs,sid),{op:"archive"});
    }
    if(hit) ids.push("obs_ok");
    await kv.set(KV.graphNodes,id,{id,name,type:"concept",createdAt:stamp,properties:{},sourceObservationIds:ids});
  };
  if(match==="held"){
    await add("a","dense",12);
    await add("b","dense",31,true);
    for(let i=0;i<16;i++) await add("partial"+i,"dense-"+i,1);
  } else if(match==="exact"){
    await add("a","dense",17);
    await add("b","dense",31,true);
    for(let i=0;i<8;i++) await add("partial"+i,"dense-"+i,1);
  } else {
    await add("good","dense-hit",1,true);
    for(let i=0;i<10;i++) await add("exact"+i,"dense",32);
  }
  const query = new GraphRetrieval(kv,()=>"observation",id=>id==="obs_ok"||match==="held"?"s":"other")
    .createQuery(async (_row,sid,read) => (await read<{project:string}>(KV.sessions,sid))?.project==="p");
  const before = calls.length;
  expect((await query.searchByEntities(["dense"],1,5)).map(hit=>hit.obsId)).toEqual(["obs_ok"]);
  expect(calls.length-before).toBeLessThanOrEqual(514);
});

it.each([2,32])("checks exact citation %i before dense partial matches consume all reads", async position => {
  const {kv} = createGraphIndexState();
  await initializeGraphIndex(kv, {status:"ready"});
  await kv.set(KV.lifecycle,"active",true);
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  await kv.set(KV.sessions,"other",{id:"other",project:"outside"});
  await kv.set(KV.observations("s"),"obs_ok",row("obs_ok","user"));
  const node = {type:"concept",createdAt:stamp,properties:{}};
  for(let i=0;i<=100;i++) {
    const id="dense"+(i?"-"+i:""), obs="obs_other"+i;
    await kv.set(KV.observations("other"),obs,row(obs,"user","other"));
    const ids = Array.from({length:position-1},(_,j)=>"obs_other"+j);
    await kv.set(KV.graphNodes,id,{...node,id,name:id,sourceObservationIds:i?[obs]:[...ids,"obs_ok"]});
  }
  const q = new GraphRetrieval(kv,()=>"observation",id=>id==="obs_ok"?"s":"other")
    .createQuery(async (_row,sid,read) => {
      await read(KV.lifecycle,"owner");
      await read(KV.lifecycle,"session");
      await read(KV.lifecycle,"event");
      return (await read<{project:string}>(KV.sessions,sid))?.project==="p";
    });
  expect((await q.searchByEntities(["dense"],1,5)).map(hit=>hit.obsId)).toEqual(["obs_ok"]);
}, 20000);

it.each([16,18,19,22,23])("keeps a late partial reachable with two exact names and %i hidden citations each", async count => {
  const {kv,calls} = createGraphIndexState();
  await initializeGraphIndex(kv,{status:"ready"});
  await kv.set(KV.lifecycle,"active",true);
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  await kv.set(KV.observations("s"),"obs_ok",row("obs_ok","user"));
  const add = (id:string,name:string,sourceObservationIds:string[]) =>
    kv.set(KV.graphNodes,id,{id,name,type:"concept",createdAt:stamp,properties:{},sourceObservationIds});
  await add("good","dense-hit",["obs_ok"]);
  for(let i=0;i<125;i++) await add("noise"+i,"edens-"+i,["obs_shared"]);
  for (const id of ["a","b"]) {
    const ids=Array.from({length:count},(_,i)=>"obs_"+id+"_"+i);
    for(const obs of ids) {
      await kv.set(KV.observations("s"),obs,row(obs,"user"));
      await kv.set(KV.lifecycle,address("p","observation",obs,"s"),{op:"archive"});
    }
    await add(id,"dense",ids);
  }
  const q = new GraphRetrieval(kv,()=>"observation",()=>"s")
    .createQuery(async (_row,sid,read) => (await read<{project:string}>(KV.sessions,sid))?.project==="p");
  const before=calls.length;
  expect((await q.searchByEntities(["dense"],1,5)).map(hit=>hit.obsId)).toEqual(["obs_ok"]);
  expect(calls.length-before).toBeLessThanOrEqual(514);
}, 20000);

it("keeps probing selected nodes after the final character posting", async () => {
  const {kv,calls} = createGraphIndexState();
  await initializeGraphIndex(kv,{status:"ready"});
  await kv.set(KV.lifecycle,"active",true);
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  for (const id of ["a","b","c","d","e"]) {
    const ids=id==="a"?["obs_ok1","obs_ok2","obs_held"]:Array.from({length:32},(_,i)=>"obs_"+id+"_"+i);
    for(const obs of ids) {
      await kv.set(KV.observations("s"),obs,row(obs,"user"));
      if(!obs.startsWith("obs_ok")) await kv.set(KV.lifecycle,address("p","observation",obs,"s"),{op:"archive"});
    }
    await kv.set(KV.graphNodes,id,{id,name:"q",type:"concept",createdAt:stamp,properties:{},sourceObservationIds:ids});
  }
  const query = new GraphRetrieval(kv,()=>"observation",()=>"s").createQuery();
  const before=calls.length;
  expect((await query.searchByEntities(["q"],1,5)).map(hit=>hit.obsId).sort()).toEqual(["obs_ok1","obs_ok2"]);
  expect(calls.length-before).toBeLessThanOrEqual(514);
});

it.each(["outside", "archived", "session", "split", "extra", "larger"])("checks every exact citation position before dense partial postings can exhaust discovery (%s)", async kind => {
  const { kv, calls } = createGraphIndexState();
  await initializeGraphIndex(kv,{status:"ready"});
  await kv.set(KV.lifecycle,"active",true);
  const size = kind==="extra" ? 33 : kind==="larger" ? 40 : 32;
  const ids = Array.from({length:size}, (_,i) => "obs_exact_" + i);
  const bySession = kind!=="outside" && kind!=="archived";
  const node = { type:"concept", createdAt:stamp, properties:{} };
  for (const id of ids) {
    await kv.set(KV.sessions,id,{id,project:kind!=="outside"?"p":id});
    if (bySession) await kv.set(KV.lifecycle,address("p","session",id),{op:"archive"});
    await kv.set(KV.observations(id),id,row(id,"user",id));
    if (kind==="archived") await kv.set(KV.lifecycle,address("p","observation",id,id),{op:"archive"});
  }
  await kv.set(KV.sessions,"s",{id:"s",project:"outside"});
  if (kind==="split" || size>32) {
    await kv.set(KV.graphNodes,"a",{...node,id:"a",name:"dense",sourceObservationIds:ids.slice(0,16)});
    await kv.set(KV.graphNodes,"b",{...node,id:"b",name:"dense",sourceObservationIds:ids.slice(16)});
  } else await kv.set(KV.graphNodes,"exact",{...node,id:"exact",name:"dense",sourceObservationIds:ids});
  for (let i=0; i<128; i++) {
    const id = "partial-" + i, obsId = "obs_" + id;
    await kv.set(KV.observations("s"),obsId,row(obsId,"user"));
    await kv.set(KV.graphNodes,id,{...node,id,name:"dense-"+i,sourceObservationIds:[obsId]});
    const other = "noise-" + i;
    await kv.set(KV.graphNodes,other,{...node,id:other,name:other,sourceObservationIds:[obsId]});
  }
  const graph = new GraphRetrieval(kv,()=>"observation",id=>ids.includes(id)?id:"s");
  for (const allowed of ids) {
    const hold = bySession ? address("p","session",allowed) : address("p","observation",allowed,allowed);
    if (kind!=="outside") await kv.delete(KV.lifecycle,hold);
    const query = graph.createQuery(async (_candidate,sid,read) =>
      (await read<{project:string}>(KV.sessions,sid))?.project === (kind!=="outside"?"p":allowed));
    const before = calls.length;
    const hits = await query.searchByEntities(["dense","noise"],1,5);
    expect.soft(hits.map(hit=>hit.obsId),allowed).toEqual([allowed]);
    expect(calls.length-before).toBeLessThanOrEqual(514);
    if (kind!=="outside") await kv.set(KV.lifecycle,hold,{op:"archive"});
  }
}, 20000);

it.each([
  { groups: 3, shared: false, names: ["dense"] },
  { groups: 4, shared: false, names: ["dense"] },
  { groups: 4, shared: true, names: ["noise", "dense"] },
  { groups: 4, shared: false, names: ["dense", "noise"] },
  { groups: 4, shared: false, names: ["dense"], distinct: true },
  { groups: 3, shared: true, names: ["dense"], distinct: true },
  { groups: 4, shared: true, names: ["dense"], distinct: true },
  { groups: 4, shared: true, names: ["noise","dense"], distinct: true },
])("finds the last authorized exact citation among rejected partials ($groups, $shared, $names, $distinct)", async ({groups, shared, names, distinct}) => {
  const { kv, calls } = createGraphIndexState();
  await initializeGraphIndex(kv, { status: "ready" });
  await kv.set(KV.lifecycle, "active", true);
  for (const sid of ["s", "outside"]) await kv.set(KV.sessions, sid, { id: sid, project: sid });
  const add = (id: string, name: string, sourceObservationIds: string[]) =>
    kv.set(KV.graphNodes, id, { id, name, type: "concept", properties: {}, createdAt: stamp, sourceObservationIds });
  const owner = (id: string) => id === "obs_ok" ? "s" : distinct && !id.startsWith("obs_partial") && id !== "obs_shared" ? id : "outside";
  for (const id of ["a", "b", "c", "d"].slice(0, groups)) {
    const ids = Array.from({ length: 32 }, (_, i) => "obs_" + id + "_" + i);
    // The middle citation on the final node is last in the two-ended rotation.
    if (id === (groups === 4 ? "d" : "c")) ids[16] = "obs_ok";
    for (const obs of ids) {
      if (distinct && obs !== "obs_ok") await kv.set(KV.sessions,obs,{id:obs,project:"outside"});
      await kv.set(KV.observations(owner(obs)), obs, row(obs, "user", owner(obs)));
    }
    await add(id, "dense", ids);
  }
  for (let i = 0; i < 128; i++) {
    const obs = shared ? "obs_shared" : "obs_partial_" + i;
    if (!shared || !i) await kv.set(KV.observations("outside"), obs, row(obs, "user", "outside"));
    for (const term of names) await add(term + i, term + "-" + i, [obs]);
  }
  const query = new GraphRetrieval(kv, () => "observation", owner).createQuery(
    async (_row, sid, read) => (await read<{ project: string }>(KV.sessions, sid))?.project === "s",
  );
  const before = calls.length;
  expect((await query.searchByEntities(names, 1, 5)).map(hit => hit.obsId)).toEqual(["obs_ok"]);
  expect(calls.length - before).toBeLessThanOrEqual(514);
}, 20000);

it.each(["none", "partial"])("reaches unhinted exact citations despite rejected partials (owner hints: %s)", async hints => {
  const { kv, calls } = createGraphIndexState();
  await initializeGraphIndex(kv, { status: "ready" });
  await kv.set(KV.lifecycle, "active", true);
  for (const sid of ["home", "outside"]) await kv.set(KV.sessions, sid, { id: sid, project: sid });
  const owner = (id: string) => id === "obs_ok" ? "home" : "outside";
  const seed = async (id: string) => {
    await kv.set(KV.observations(owner(id)), id, row(id, "user", owner(id)));
    await indexObservationSession(kv, id, owner(id));
  };
  const add = (id: string, name: string, sourceObservationIds: string[]) =>
    kv.set(KV.graphNodes, id, { id, name, type: "concept", properties: {}, createdAt: stamp, sourceObservationIds });
  for (const id of ["a", "b", "c"]) {
    const ids = Array.from({ length: 32 }, (_, i) => "obs_" + id + "_" + i);
    if (id === "c") ids[16] = "obs_ok";
    for (const obs of ids) await seed(obs);
    await add(id, "dense", ids);
  }
  await seed("obs_shared");
  for (let i = 0; i < 128; i++) {
    await add("partial" + i, "dense-" + i, ["obs_shared"]);
    await add("alias" + i, "noise-" + i, ["obs_shared"]);
  }
  const query = new GraphRetrieval(kv, () => "observation", id =>
    hints === "partial" && id.startsWith("obs_a_") ? owner(id) : undefined).createQuery(
    async (_row, sid, read) => (await read<{ project: string }>(KV.sessions, sid))?.project === "home",
  );
  const before = calls.length;
  expect((await query.searchByEntities(["dense", "noise"], 1, 5)).map(hit => hit.obsId)).toEqual(["obs_ok"]);
  expect(calls.length - before).toBeLessThanOrEqual(514);
});

it.each([1, 31])("keeps a matching author in the same session at exact citation %i", async position => {
  const { kv, calls } = createGraphIndexState();
  await initializeGraphIndex(kv, { status: "ready" });
  await kv.set(KV.lifecycle, "active", true);
  await kv.set(KV.sessions, "home", { id: "home", project: "home" });
  const owner = (id: string) => id.startsWith("home_") ? "home" : id;
  for (let i = 0; i < 12; i++) {
    const ids = Array.from({ length: 32 }, (_, j) => "obs_" + i + "_" + j);
    if (i === 11) {
      ids[0] = "home_excluded";
      ids[position] = "home_ok";
    }
    for (const id of ids) {
      if (owner(id) !== "home") await kv.set(KV.sessions, id, { id, project: "outside" });
      await kv.set(KV.observations(owner(id)), id, row(id, id === "home_excluded" ? "assistant" : "user", owner(id)));
    }
    await kv.set(KV.graphNodes, String(i), { id: String(i), name: "dense", type: "concept", properties: {},
      createdAt: stamp, sourceObservationIds: ids });
  }
  const query = new GraphRetrieval(kv, () => "observation", owner).createQuery(
    async (_row, sid, read) => (await read<{ project: string }>(KV.sessions, sid))?.project === "home",
    { author: "user" },
  );
  const before = calls.length;
  expect((await query.searchByEntities(["dense"], 1, 5)).map(hit => hit.obsId)).toEqual(["home_ok"]);
  expect(calls.length - before).toBeLessThanOrEqual(514);
});

it("keeps a failed session hint isolated to its own graph citation", async () => {
  const {kv} = createGraphIndexState();
  await initializeGraphIndex(kv,{status:"ready"});
  await kv.set(KV.observations("s"),"obs_ok",row("obs_ok","user"));
  await kv.set(KV.graphNodes,"a",{id:"a",name:"dense",type:"concept",createdAt:stamp,
    properties:{},sourceObservationIds:["obs_broken","obs_ok"]});
  const query = new GraphRetrieval(kv,()=>"observation", id=>{
    if (id==="obs_broken") throw Error("owner unavailable");
    return "s";
  }).createQuery();
  expect((await query.searchByEntities(["dense"],1,5)).map(hit=>hit.obsId)).toEqual(["obs_ok"]);
});

it.each([
  ...[0, 57, 115].flatMap(position => [true, false].map(distinct => ({ position, distinct, groups: 4, terms: ["dense"], mixed: false }))),
  { position: 0, distinct: false, groups: 6, terms: ["dense"], mixed: false },
  ...[false, true].map(mixed => ({ position: 0, distinct: false, groups: 6, terms: ["d", "n"], mixed })),
])(
  "charges a shared rejected citation once while searching for partial hit $position (distinct $distinct, $groups groups, $terms, mixed $mixed)", async ({position,distinct,groups,terms,mixed}) => {
  const {kv,calls} = createGraphIndexState();
  await initializeGraphIndex(kv,{status:"ready"});
  await kv.set(KV.lifecycle,"active",true);
  const add = async (id:string,name:string,ids:string[]) =>
    kv.set(KV.graphNodes,id,{id,name,type:"concept",properties:{},createdAt:stamp,sourceObservationIds:ids});
  for (const sid of ["s","outside"]) await kv.set(KV.sessions,sid,{id:sid,project:sid});
  const owner = (id:string) => id==="obs_ok" ? "s" : distinct && id!=="obs_shared" ? id : "outside";
  const hint = (id: string) => mixed && id.startsWith("obs_a_") ? undefined : owner(id);
  const seed = async (obs:string) => {
    if (!hint(obs)) await indexObservationSession(kv, obs, owner(obs));
    if (owner(obs)===obs) await kv.set(KV.sessions,obs,{id:obs,project:"outside"});
    await kv.set(KV.observations(owner(obs)), obs, row(obs,"user",owner(obs)));
  };
  await seed("obs_ok");
  await seed("obs_shared");
  for (let i = 0; i < (terms.length === 1 ? 116 : 90); i++) {
    for (const term of terms) {
      const hit = term === terms[0] && i === position;
      await add("partial-" + term + i, term + (hit ? "-hit" : "-z" + i), [hit ? "obs_ok" : "obs_shared"]);
    }
  }
  for(const id of ["a","b","c","d","e","f"].slice(0,groups)) {
    const ids=Array.from({length:32},(_,i)=>"obs_"+id+"_"+i);
    for (const obs of ids) await seed(obs);
    await add(id,terms[0],ids);
  }
  const query = new GraphRetrieval(kv,()=>"observation",hint).createQuery(
    async (_row,sid,read)=>(await read<{project:string}>(KV.sessions,sid))?.project==="s");
  const before=calls.length;
  expect((await query.searchByEntities(terms,1,5)).map(hit=>hit.obsId)).toEqual(["obs_ok"]);
  expect(calls.length-before).toBeLessThanOrEqual(514);
});

it.each([0, 16, 32, 60, 96, 108])("keeps partial recall independent of insertion order (position %i)", async position => {
  const {kv,calls}=createGraphIndexState();
  await initializeGraphIndex(kv,{status:"ready"});
  await kv.set(KV.lifecycle,"active",true);
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  await kv.set(KV.observations("s"),"obs_ok",row("obs_ok","user"));
  const add=(id:string,name:string,sourceObservationIds:string[])=>
    kv.set(KV.graphNodes,id,{id,name,type:"concept",createdAt:stamp,properties:{},sourceObservationIds});
  const held=async(id:string,count:number)=>{
    const ids=Array.from({length:count},(_,i)=>"obs_"+id+"_"+i);
    for(const obs of ids) {
      await kv.set(KV.observations("s"),obs,row(obs,"user"));
      await kv.set(KV.lifecycle,address("p","observation",obs,"s"),{op:"archive"});
    }
    return ids;
  };
  for(let i=0;i<109;i++){
    if(i===position) await add("good","dense-hit",["obs_ok"]);
    else await add("noise"+i,"edens-"+i,["obs_shared"]);
  }
  for(let i=0;i<16;i++) await add("h"+i,"dense-z"+i,await held("h"+i,1));
  for(const id of ["a","b","c"]) await add(id,"dense",await held(id,32));
  const query=new GraphRetrieval(kv,()=>"observation",()=>"s")
    .createQuery(async(_row,sid,read)=>(await read<{project:string}>(KV.sessions,sid))?.project==="p");
  const before=calls.length;
  expect((await query.searchByEntities(["dense"],1,5)).map(hit=>hit.obsId)).toContain("obs_ok");
  expect(calls.length-before).toBeLessThanOrEqual(514);
});

it("authorizes partial hits before dense character postings exhaust discovery", async () => {
  const {kv, calls} = createGraphIndexState();
  await initializeGraphIndex(kv, {status:"ready"});
  await kv.set(KV.lifecycle, "active", true);
  await kv.set(KV.sessions, "s", {id:"s", project:"p"});
  const needle = "abcdefghijklmnop";
  const obs = row("obs_partial", "user");
  await kv.set(KV.observations("s"), obs.id, obs);
  for (let i=0; i<160; i++) {
    const id = "node"+i;
    await kv.set(KV.graphNodes,id,{id,name:needle+i,type:"concept",createdAt:stamp,properties:{},sourceObservationIds:[obs.id]});
  }
  const query = new GraphRetrieval(kv,()=>"observation",()=>"s").createQuery();
  const before = calls.length;
  const hits = await query.searchByEntities([needle],1,5);
  expect(hits.map(hit => hit.obsId)).toEqual([obs.id]);
  expect(query.diagnostics().truncated).toBe(true);
  expect(calls.length - before).toBeLessThanOrEqual(514);
}, 20000);

it("reserves final checks on a node with many lifecycle-visible sources", async () => {
  const {kv} = createGraphIndexState();
  await initializeGraphIndex(kv,{status:"ready"});
  await kv.set(KV.lifecycle,"active",true);
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  const ids=Array.from({length:100},(_,i)=>"obs_"+i);
  for(const id of ids) await kv.set(KV.observations("s"),id,row(id,"user"));
  await kv.set(KV.graphNodes,"n",{id:"n",name:"fixture",type:"concept",createdAt:stamp,properties:{},sourceObservationIds:ids});
  const q=new GraphRetrieval(kv,()=>"observation",()=>"s").createQuery();
  expect(await q.searchByEntities(["fixture"],1,5)).toHaveLength(5);
  expect(q.diagnostics().truncated).toBe(true);
});

it.each([1,2,4,8])("keeps an in-scope partial behind %i archived partials and two exact names", async hidden => {
  const {kv,calls} = createGraphIndexState();
  await initializeGraphIndex(kv,{status:"ready"});
  await kv.set(KV.lifecycle,"active",true);
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  await kv.set(KV.observations("s"),"obs_ok",row("obs_ok","user"));
  const add = (id:string,name:string,sourceObservationIds:string[]) =>
    kv.set(KV.graphNodes,id,{id,name,type:"concept",createdAt:stamp,properties:{},sourceObservationIds});
  const held = async (key:string,count:number) => {
    const ids=Array.from({length:count},(_,i)=>"obs_"+key+"_"+i);
    for (const obs of ids) {
      await kv.set(KV.observations("s"),obs,row(obs,"user"));
      await kv.set(KV.lifecycle,address("p","observation",obs,"s"),{op:"archive"});
    }
    return ids;
  };
  await add("good","dense-hit",["obs_ok"]);
  for(let i=0;i<125-hidden;i++) await add("noise"+i,"edens-"+i,["obs_shared"]);
  for(let i=0;i<hidden;i++) await add("hidden"+i,"dense-hidden"+i,await held("partial"+i,1));
  for(const id of ["a","b"]) await add(id,"dense",await held(id,16));
  const q = new GraphRetrieval(kv,()=>"observation",()=>"s")
    .createQuery(async (_row,sid,read) => (await read<{project:string}>(KV.sessions,sid))?.project==="p");
  const before=calls.length;
  expect((await q.searchByEntities(["dense"],1,5)).map(hit=>hit.obsId)).toEqual(["obs_ok"]);
  expect(calls.length-before).toBeLessThanOrEqual(514);
});

it("widens smart search when lifecycle hides the first hundred candidates",async()=>{
  const {kv,call}=setup();
  await kv.set(KV.lifecycle,"active",true);
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  for(let i=0;i<=100;i++) {
    const hit=row("obs_"+i,i===100?"user":"assistant");
    idx.add(hit);
    await kv.set(KV.observations("s"),hit.id,hit);
    if (i<100) await kv.set(KV.lifecycle,address("p","observation",hit.id,"s"),{phase:"moving"});
  }
  const result=await call("smart-search",{query,limit:1,trackAccess:false,includeLessons:false});
  expect(result.results[0]?.obsId).toBe("obs_100");
});

it.each([false,true])("rechecks visible vector-only hits during wider retry (failure=%s)",async fail=>{
  const {kv,sdk,call}=setup();
  await kv.set(KV.lifecycle,"active",true);
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  const hits=["obs_a","obs_b"].map(id=>({observation:row(id),sessionId:"s",score:1}));
  for(const h of hits) await kv.set(KV.observations("s"),h.observation.id,h.observation);
  registerSmartSearchFunction(sdk as never,kv as never,async(_q,limit,_target,_auth,req)=>{
    if(req) req.candidateCount=101;
    if(limit===100) return hits.slice(0,1) as never;
    await kv.set(KV.lifecycle,address("p","observation","obs_a","s"),{phase:"moving"});
    if(fail) throw Error("retry unavailable");
    return hits as never;
  });
  const result=await call("smart-search",{query,limit:2,trackAccess:false,includeLessons:false});
  expect(result.results.map((r:{obsId:string})=>r.obsId)).toEqual(fail?[]:["obs_b"]);
});

it("keeps healthy timeline matches if retained pages have disappeared",async()=>{
  const {kv,call}=setup(), ok=row("obs_ok","user"),broken=row("obs_broken","user");
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  await writeTurnText(kv as never,broken,"private");
  await kv.set(KV.observations("s"),broken.id,{...broken,title:"x",narrative:"short",turnText:{...broken.turnText,gen:"gone"}});
  await kv.set(KV.observations("s"),ok.id,ok);
  const timeline=await call("timeline",{anchor:query,before:0,after:0,...user});
  expect(timeline.entries[timeline.anchorIndex].observation.id).toBe(ok.id);
});

it("isolates a missing vector owner unless reads must be strict",async()=>{
  const {kv}=setup(),v=new VectorIndex(),ok=row("obs_ok","user");
  await kv.set(KV.observations("s"),ok.id,ok);
  idx.add(ok);
  v.add("obs_lost","s",new Float32Array([1,0]));
  const get=kv.get.bind(kv);
  const faulty={...kv,get:(scope:string,id:string)=>id==="obs_lost"?Promise.reject(Error("owner down")):get(scope,id)};
  const h=new HybridSearch(idx,v,{embed:async()=>new Float32Array([1,0])} as never,faulty as never,1,1,0);
  const search=(strictReads:boolean)=>h.search(query,1,"all",undefined,{author:"user",strictReads});
  expect((await search(false))[0]?.observation.id).toBe(ok.id);
  await expect(search(true)).rejects.toThrow("owner down");
});

it("rechecks earlier snippets after a later candidate retires them",async()=>{
  const {promptContext}=await import("../src/functions/prompt-context.js");
  const {kv}=setup();
  const hits=["gone","live"].map(id=>({observation:{...row(id),narrative:id},sessionId:"s",layer:"observation"}));
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  for(const h of hits) await kv.set(KV.observations("s"),h.observation.id,h.observation);
  const guarded={...kv,get:async(scope:string,id:string)=>{
    if (id==="live") {
      await kv.set(KV.lifecycle,"active",true);
      await kv.set(KV.lifecycle,address("p","observation","gone","s"),{phase:"moving"});
    }
    return kv.get(scope,id);
  }};
  expect((await promptContext(guarded as never,hits as never,"p",{sessionId:"s",turnId:"t"}))?.context).toBe("live");
});

it("keeps disjoint acknowledgments and deduplicates overlapping turns",async()=>{
  const {promptContext,acknowledgePrompt}=await import("../src/functions/prompt-context.js");
  const {kv}=setup();
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  const ask=async(id:string,turnId:string)=>{
    const observation={...row(id),narrative:id};
    await kv.set(KV.observations("s"),id,observation);
    const hit={observation,sessionId:"s",layer:"observation"};
    return promptContext(kv as never,[hit] as never,"p",{sessionId:"s",turnId},undefined,false,true);
  };
  const [a,b]=await Promise.all([ask("one","a"),ask("two","b")]);
  const next=ask("one","c");
  await new Promise(resolve=>setTimeout(resolve,20));
  for(const result of [b,a]) {
    if(!result || !("deliveryId" in result)) throw Error("missing receipt");
    expect(acknowledgePrompt(kv as never,String(result.deliveryId))).toBe(true);
  }
  expect((await next)?.context).toBe("");
});

it("credits only acknowledged prompt responses and skips rereading delivered pages",async()=>{
  const {kv,sdk}=setup(),r=row("obs_long","user");
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  await writeTurnText(kv as never,r,"long retained answer");
  await kv.set(KV.observations("s"),r.id,r);
  idx.add(r);
  registerApiTriggers(sdk as never,kv as never);
  const post=async(body:object)=>(await sdk.trigger("api::search",{body,headers:{}}) as {body:Record<string,unknown>}).body;
  const ask=(turnId:string)=>post({query,trackAccess:false,project:"p",promptRecall:{sessionId:"s",turnId}});
  expect(await post({recallCapabilities:true})).toMatchObject({recallContract:1});
  expect((await ask("lost")).context).toBe("long retained answer");
  const delivered=await ask("received");
  expect(delivered.context).toBe("long retained answer");
  expect(delivered.deliveryId).toBeTypeOf("string");
  expect(await post({ackPrompt:delivered.deliveryId})).toMatchObject({acknowledged:true});
  const spy=vi.spyOn(kv,"get");
  expect((await ask("later")).context).toBe("");
  expect(spy.mock.calls.filter(([scope])=>scope===KV.turnText("s",r.id))).toHaveLength(0);
});

it("sees a session archive published at the start of final graph authorization", async () => {
  const {kv} = createGraphIndexState();
  await initializeGraphIndex(kv,{status:"ready"});
  await kv.set(KV.lifecycle,"active",true);
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  await kv.set(KV.observations("s"),"obs_one",row("obs_one","user"));
  await kv.set(KV.graphNodes,"n",{id:"n",name:"fixture",type:"concept",createdAt:stamp,properties:{},sourceObservationIds:["obs_one"]});
  let checks=0;
  const get=kv.get.bind(kv);
  const spy=vi.spyOn(kv,"get").mockImplementation(async (scope,key) => {
    if(scope===KV.lifecycle && key==="active" && ++checks===2)
      await kv.set(KV.lifecycle,address("p","session","s"),{op:"archive"});
    return get(scope,key);
  });
  try {
    const query = new GraphRetrieval(kv,()=>"observation",()=>"s").createQuery();
    expect(await query.searchByEntities(["fixture"],1,1)).toEqual([]);
    expect(checks).toBe(2);
  } finally { spy.mockRestore(); }
});

it("keeps looking when final graph authorization changes", async () => {
  const { kv } = createGraphIndexState();
  await initializeGraphIndex(kv, {status:"ready"});
  const ids = ["obs_first", "obs_second"];
  for (const id of ids) await kv.set(KV.observations("s"), id, row(id,"user"));
  await kv.set(KV.graphNodes, "n", {id:"n", name:"fixture", type:"concept", createdAt:stamp,
    properties:{}, sourceObservationIds:ids});
  const graph = new GraphRetrieval(kv, () => "observation", () => "s");
  let checks = 0;
  const hits = await graph.createQuery(async r => r.id !== ids[0] || ++checks === 1, user as any)
    .searchByEntities(["fixture"],1,1);
  expect(hits.map(h=>h.obsId)).toEqual(["obs_second"]);
});
it("uses the synthetic memory owner for vector hits even with an attached session", async () => {
  const { kv } = setup(), v = new VectorIndex();
  const mem = {id:"mem_item", content:query, title:"derived", sessionId:"attached", createdAt:stamp,
    tags:[], type:"fact", isLatest:true};
  await kv.set(KV.memories,mem.id,mem);
  v.add(mem.id,"memory",new Float32Array([1,0]));
  const h = new HybridSearch(idx,v,{embed: async()=>new Float32Array([1,0])} as never,kv as never,0,1,0);
  expect((await h.search(query,1,"all",undefined,{sourceKind:"derived"})).map(r=>r.observation.id)).toEqual([mem.id]);
});
it("retires missing legacy origins after one lookup", async () => {
  const { kv } = setup();
  idx.add(row("obs_missing"));
  const old = JSON.parse(idx.serialize());
  for (const [,entry] of old.entries) delete entry.origin;
  idx.restoreFrom((await import("../src/state/search-index.js")).SearchIndex.deserialize(JSON.stringify(old)));
  const reads = vi.spyOn(kv,"get");
  await idx.prepareOrigins(kv as never,user as any);
  await idx.prepareOrigins(kv as never,user as any);
  expect(reads.mock.calls.filter(([,k])=>k==="obs_missing")).toHaveLength(1);
});
it("retains verified versions across topics and fills past cached prompt hits", async () => {
  const { promptContext } = await import("../src/functions/prompt-context.js");
  const { kv } = setup();
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  const hits = Array.from({length:7},(_,i)=>({observation:{...row("obs_"+i),narrative:"text"+i},sessionId:"s",layer:"observation"}));
  for(const h of hits) await kv.set(KV.observations("s"),h.observation.id,h.observation);
  const ask = async (turnId:string, list:typeof hits) => {
    const result = await promptContext(kv as never,list as never,"p",{sessionId:"s",turnId});
    if (!result) throw Error("missing prompt context for " + turnId);
    return result.context;
  };
  expect(await ask("a",hits.slice(0,5))).toContain("text4");
  expect.soft(await ask("b",hits)).toBe("text5\n\ntext6");
  await ask("c",hits.slice(6));
  expect.soft(await ask("d",hits.slice(0,1))).toBe("");
  await kv.set(KV.observations("s"),"obs_0",{...hits[0].observation,eventId:"self"});
  expect.soft(await ask("self",hits.slice(0,1))).toBe("");
  expect((await promptContext(kv as never,hits.slice(0,1) as never,"p",
    {sessionId:"s",turnId:"legacy",eventId:"self"}))?.context).toBe("");
});
it("fills prompt context beyond the requested five cached results via mem::search", async () => {
  const {kv,call}=setup();
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  for(let i=0;i<6;i++){
    const r={...row("obs_"+i),narrative:"body"+i};
    await kv.set(KV.observations("s"),r.id,r); idx.add(r);
  }
  const ask = (turnId:string) => call("search",{query,project:"p",limit:5,trackAccess:false,promptRecall:{sessionId:"s",turnId}});
  const first=(await ask("one")).context.split("\n\n");
  expect(first).toHaveLength(5);
  expect(new Set([...first,(await ask("two")).context].filter(Boolean)).size).toBe(6);
});
it("uses retained middle text as a timeline anchor", async () => {
  const {kv,call}=setup(), r=row("obs_long","user");
  await kv.set(KV.sessions,"s",{id:"s",project:"p"});
  r.narrative="short";
  await writeTurnText(kv as never,r,"한".repeat(20000)+query+"끝".repeat(20000));
  await kv.set(KV.observations("s"),r.id,r);
  expect((await call("timeline",{anchor:query,...user})).entries).toHaveLength(1);
});
it("rejects malformed MCP arguments before dispatch", async () => {
  const {kv,sdk}=setup();
  registerMcpEndpoints(sdk as never,kv as never);
  for(const args of [null, [], 2, "invalid", false]){
    const result:any=await sdk.trigger("mcp::tools::call",{headers:{},body:{name:"memory_recall",arguments:args}});
    expect(result.body.isError).toBe(true);
    expect(result.body.content[0].text).toMatch(/object/);
  }
});
