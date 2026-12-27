import { graphResumeQueue, graphStopIdentity } from "../src/functions/graph-resume.js";
import { withKeyedLock, isKeyedLockHeld } from "../src/state/keyed-mutex.js";
import { OpenRouterProvider } from "../src/providers/openrouter.js";
import { fetchWithTimeout, llmCallerDeadline } from "../src/providers/_fetch.js";
import { pinGraphState } from "../src/state/graph-generation.js";
import { foregroundDeferred, withGraphYield } from "../src/providers/graph-yield.js";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { createGraphIndexState } from "./helpers/graph-index-state.js";
import { KV, type SingleFrameScope } from "../src/state/schema.js";
import { initializeGraphIndex } from "../src/state/graph-retrieval-index.js";
import { registerGraphFunction } from "../src/functions/graph.js";
import { registerEvictFunction } from "../src/functions/evict.js";
import { registerSummarizeFunction } from "../src/functions/summarize.js";
import { summaryFingerprint, summaryObservations } from "../src/functions/summary-state.js";
import type { Session, CompressedObservation } from "../src/types.js";
import { registerEventTriggers } from "../src/triggers/events.js";
import { graphWork, GRAPH_LLM_RETRY_MS } from "../src/functions/graph-extraction.js";
import * as providers from "../src/providers/index.js";
import { ResilientProvider } from "../src/providers/resilient.js";
import { FallbackChainProvider } from "../src/providers/fallback-chain.js";
import type { MemoryProvider, GraphCoverage } from "../src/types.js";

const answer = "<entities></entities>";
const deferred = { code: "foreground_deferred" };
const provider = (compress = vi.fn().mockResolvedValue(answer)) => ({
  name: "test",
  compress,
  summarize: vi.fn(),
});
const stops: Array<() => void> = [];
beforeEach(() => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "Date"] });
  vi.stubEnv("GRAPH_EXTRACTION_ENABLED", "true");
  vi.stubEnv("GRAPH_EXTRACTION_BATCH_SIZE", "1");
  vi.stubEnv("AGENTMEMORY_GRAPH_YIELD", "true");
});
afterEach(() => {
  stops.splice(0).forEach((fn) => fn());
  vi.useRealTimers();
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});
async function setup(model: MemoryProvider, store?: ReturnType<typeof createGraphIndexState>) {
  const state = store ?? createGraphIndexState();
  const { kv } = state;
  if (!store) await initializeGraphIndex(kv, { status: "ready" });
  const handlers = new Map<string, (x: any) => Promise<any>>();
  const sdk = {
    registerFunction: (id: string, fn: any) => handlers.set(id, fn),
    registerTrigger: () => {},
    trigger: async ({ function_id: id, payload }: any) => handlers.get(id)?.(payload),
  };
  const stop: unknown = registerGraphFunction(sdk as never, kv, model);
  if (typeof stop === "function") stops.push(stop as () => void);
  const add = async (sid: string, ...ids: string[]) => {
    if (!await kv.get(KV.sessions, sid)) await kv.set(KV.sessions, sid, { id: sid, project: "p" });
    for (const id of ids)
      await kv.set(KV.observations(sid), id, {
        id,
        sessionId: sid,
        title: "record" + id,
        type: "note",
        timestamp: new Date().toISOString(),
        narrative: "text",
        facts: [],
        files: [],
        concepts: [],
        importance: 3,
      });
  };
  const call = (data: object) => handlers.get("mem::graph-extract")!(data);
  const run = (sessionId: string) => call({ sessionId });
  const resume = () => call({ resume: true });
  const coverage = (id: string) => kv.get<GraphCoverage>(KV.graphCoverage, id);
  const grant = async (sid: string) => {
    const owner = `fixture-${sid}`;
    await kv.update(KV.sessions, sid, [{ type: "set", path: "graphInstanceId", value: owner }]);
    return { ...waiting(sid), owner };
  };
  return { state, kv, add, run, resume, coverage, handlers, sdk, grant };
}
const select = (base: MemoryProvider, factory: any) =>
  "createGraphProvider" in providers ? (providers.createGraphProvider as any)(base, factory) : base;

it("PR6-FIX-2 reports the missing general key even with a dedicated graph provider", async () => {
  vi.resetModules();
  vi.stubEnv("AGENTMEMORY_LLM_PROVIDER", "openai");
  vi.stubEnv("OPENAI_API_KEY", "");
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVIDER", "anthropic");
  vi.stubEnv("ANTHROPIC_API_KEY", "local-fixture-test-only-123456789");
  const { graphProviderConfig, loadConfig } = await import("../src/config.js");
  const notice = vi.spyOn(process.stderr, "write").mockImplementation(() => true);
  try {
    expect(graphProviderConfig()?.provider).toBe("anthropic");
    loadConfig();
    const message = notice.mock.calls.map(([text]) => text).join("");
    expect(message).toContain("OPENAI_API_KEY");
    expect(message).toContain("dedicated provider");
    expect(message).not.toMatch(/No general LLM selected|Running zero-LLM/);
  } finally {
    notice.mockRestore();
  }
});

function gate() {
  let release!: () => void;
  const ready = new Promise<void>(resolve => { release = resolve; });
  return { ready, release };
}

it.each(["reset", "new observation"])("PR6-FIX-3 extracts a second stop after %s during a grant", async change => {
  const entered = gate(), finish = gate();
  const fn = vi.fn().mockImplementationOnce(async () => {
    entered.release();
    await finish.ready;
    return answer;
  }).mockResolvedValue(answer);
  const f = await setup(provider(fn));
  await f.add("s", "a");
  const first = f.run("s");
  await entered.ready;
  if (change === "reset") await f.handlers.get("mem::graph-reset")!({});
  else await f.add("s", "b");
  const second = f.run("s");
  await vi.advanceTimersByTimeAsync(0);
  finish.release();
  await Promise.all([first, second]);
  await vi.advanceTimersByTimeAsync(10);
  expect(fn).toHaveBeenCalledTimes(2);
  expect((await f.coverage("s"))?.observations[change === "reset" ? "a" : "b"]?.llm).toBe(true);
});

const waiting = (sessionId: string) => ({ sessionId, batchSize: 1 });
const completed = { success: true, nodesAdded: 0, edgesAdded: 0, llm: true, batches: 1, failedBatches: 0, remaining: 0 };
const queueKey = "yield:legacy";

it("returns on deadline while waiting for graph admission without a late grant", async () => {
  const { kv } = createGraphIndexState();
  const run = vi.fn().mockResolvedValue(completed);
  const q = graphResumeQueue(kv, true, run);
  stops.push(q.stop);
  const finish = gate();
  const held = withKeyedLock("graph:admission", async () => finish.ready);
  let settled = false;
  const attempt = q.dispatch(waiting("a"), undefined, { deadline: Date.now() + 50 })
    .then(result => { settled = true; return result; });
  await vi.advanceTimersByTimeAsync(60);
  const onTime = settled;
  finish.release();
  await held;
  await vi.advanceTimersByTimeAsync(0);
  expect(await attempt).toMatchObject({queued:true});
  expect(run).not.toHaveBeenCalled();
  expect(onTime).toBe(true);
  expect(await kv.get(KV.graphControl, queueKey)).toBeNull();
});

it.each(["read", "write"])("bounds completion %s while finishing reconciliation in the background",async stage=>{
  const {kv,intercept}=createGraphIndexState();
  const delayed=gate();
  let completing=false, settled=false;
  const run=vi.fn(async()=>{completing=true; return completed;});
  const q=graphResumeQueue(kv,true,run);
  stops.push(q.stop);
  intercept(async(fn,p)=>{
    if(completing && p.key===queueKey && fn===(stage==="read"?"state::get":"state::delete")) await delayed.ready;
  });
  const attempt=q.dispatch(waiting("a"),undefined,{deadline:Date.now()+50})
    .then(result=>{settled=true;return result;});
  await vi.advanceTimersByTimeAsync(60051);
  const returned=settled;
  delayed.release();
  await vi.advanceTimersByTimeAsync(10);
  expect(returned).toBe(true);
  expect(await attempt).toMatchObject({queued:true,recheck:true,batches:1});
  expect(await kv.get(KV.graphControl,queueKey)).toBeNull();
  expect(run).toHaveBeenCalledOnce();
});

it("keeps failed grant backoff across a completion read outage", async () => {
  const { kv } = createGraphIndexState();
  const get = kv.get.bind(kv);
  let fail = false;
  kv.get = async <T>(scope: string, key: string) => {
    if (fail && key === queueKey) { fail = false; throw Error("completion read"); }
    return get<T>(scope, key);
  };
  const run = vi.fn().mockImplementationOnce(async () => {
    fail = true;
    return { ...completed, failedBatches: 1 };
  }).mockResolvedValue(completed);
  const q = graphResumeQueue(kv, true, run);
  stops.push(q.stop);
  await expect(q.dispatch(waiting("a"))).rejects.toThrow("completion read");
  expect(await q.dispatch(waiting("a"))).toMatchObject({queued:true});
  expect(run).toHaveBeenCalledOnce();
  await q.dispatch(waiting("b"));
  expect(run).toHaveBeenCalledTimes(2);
  expect(await get(KV.graphControl, queueKey)).toMatchObject([{sessionId:"a", notBefore: Date.now()+5000}]);
  vi.setSystemTime(Date.now()+5001);
  await q.dispatch(waiting("a"));
  expect(run).toHaveBeenCalledTimes(3);
});

it("PR6-R3-1 pins a waiting stop to the active generation when its grant starts", async () => {
  const entered = gate(), finish = gate();
  const fn = vi.fn().mockImplementationOnce(async () => {
    entered.release();
    await finish.ready;
    return answer;
  }).mockResolvedValue(answer);
  const f = await setup(provider(fn));
  const retired = await pinGraphState(f.kv);
  await f.add("a", "one");
  await f.add("b", "two");
  const first = f.run("a");
  await entered.ready;
  const second = f.run("b");
  await vi.advanceTimersByTimeAsync(0);
  try {
    expect(fn).toHaveBeenCalledOnce();
    await f.handlers.get("mem::graph-reset")!({});
  } finally {
    finish.release();
  }
  await Promise.all([first, second]);
  expect((await f.coverage("b"))?.observations.two?.llm).toBe(true);
  expect(await retired.get(KV.graphCoverage, "b")).toBeNull();
});

it.each([1, 2])("PR6-R3-2 times out generation read %i and ignores its late rejection", async stalledRead => {
  const { kv, intercept } = createGraphIndexState();
  const finish = gate();
  let reads = 0;
  intercept(async (op, p) => {
    if (op === "state::get" && p.scope === KV.graphControl && p.key === "generation" && ++reads === stalledRead) {
      await finish.ready;
      throw Error("late generation read");
    }
  });
  const run = vi.fn().mockResolvedValue(completed);
  const q = graphResumeQueue(kv, true, run);
  stops.push(q.stop);
  let settled = false;
  const attempt = q.dispatch(waiting("s"), undefined, { deadline: Date.now() + 50 })
    .then(result => { settled = true; return result; }, () => undefined);
  await vi.advanceTimersByTimeAsync(51);
  const onTime = settled;
  finish.release();
  await vi.advanceTimersByTimeAsync(0);
  expect(onTime).toBe(true);
  expect(await attempt).toMatchObject({ queued: true });
  expect(run).not.toHaveBeenCalled();
  await q.dispatch(waiting("s"));
  expect(run).toHaveBeenCalledOnce();
});

it("PR6-R3-3 reports a recheck to the joining stop and the build without draining it inline", async () => {
  const entered = gate(), finish = gate();
  const fn = vi.fn().mockImplementationOnce(async () => {
    entered.release();
    await finish.ready;
    return answer;
  }).mockResolvedValue(answer);
  const f = await setup(provider(fn));
  await f.add("s", "first");
  const build = f.handlers.get("mem::graph-build")!({});
  await entered.ready;
  await f.add("s", "second");
  const stop = f.run("s");
  await vi.advanceTimersByTimeAsync(0);
  finish.release();
  const [result, joined] = await Promise.all([build, stop]);
  expect.soft(joined.queued).toBe(true);
  expect(result).toMatchObject({ batches: 1, queued: true, truncated: true, remainingSessions: 1, llm: false });
  expect(result.cursor).toBeUndefined();
  expect(fn).toHaveBeenCalledOnce();
  await vi.advanceTimersByTimeAsync(10);
  expect((await f.coverage("s"))?.observations.second?.llm).toBe(true);
});

it("persists ordinary initial failures before another direct request can retry", async () => {
  const { kv } = createGraphIndexState();
  const run = vi.fn(async () => completed);
  const q = graphResumeQueue(kv, true, run);
  stops.push(q.stop);
  const initial = vi.fn(async () => ({ ...completed, success: false, failedBatches: 1 }));
  await q.dispatch(waiting("a"), initial);
  await q.dispatch(waiting("a"), initial);
  expect(initial).toHaveBeenCalledOnce();
  expect(await kv.get(KV.graphControl, queueKey)).toEqual([{ ...waiting("a"), notBefore: Date.now() + 5000 }]);
  await vi.advanceTimersByTimeAsync(5000);
  expect(run).toHaveBeenCalledOnce();
});

it.each([true, false])("admits another stop durably while a grant is running (retry %s)", async retry => {
  const { kv } = createGraphIndexState();
  const entered = gate(), finish = gate();
  const run = vi.fn(async () => {
    entered.release();
    await finish.ready;
    return { ...completed, deferred: retry };
  });
  const q = graphResumeQueue(kv, true, run);
  stops.push(q.stop);
  const active = q.dispatch(waiting("a"));
  await entered.ready;
  let admitted = false;
  const stop = q.dispatch(waiting("b"), undefined, { enqueue: true }).then(() => { admitted = true; });
  await vi.advanceTimersByTimeAsync(0);
  const during = await kv.get(KV.graphControl, queueKey);
  const early = admitted;
  finish.release();
  await Promise.all([active, stop]);
  expect(early).toBe(true);
  expect(during).toEqual([waiting("a"), waiting("b")]);
  expect(await kv.get(KV.graphControl, queueKey)).toEqual(retry
    ? [waiting("b"), { ...waiting("a"), autoRetryAt: Date.now() + 5000 }]
    : [waiting("b")]);
  expect(run).toHaveBeenCalledOnce();
});

it.each(["initial", "queued"])("PR6-FIX-4 rotates a read failure (%s) behind healthy work", async kind => {
  const { kv } = createGraphIndexState();
  const run = vi.fn(async (_state, entry) => {
    if (entry.sessionId === "a") throw Error("unavailable coverage");
    return completed;
  });
  const q = graphResumeQueue(kv, true, run);
  stops.push(q.stop);
  if (kind === "queued") {
    await kv.set(KV.graphControl, queueKey, [waiting("a"), waiting("b")]);
    await q.dispatch().catch(() => undefined);
  } else {
    await q.dispatch(waiting("a"), async () => { throw Error("unavailable coverage"); }).catch(() => undefined);
  }
  const queue = await kv.get(KV.graphControl, queueKey);
  const delayed = { ...waiting("a"), notBefore: Date.now() + 5000 };
  expect(queue).toEqual(kind === "queued" ? [waiting("b"), delayed] : [delayed]);
  await q.dispatch(waiting("b"));
  expect(run.mock.calls.at(-1)?.[1].sessionId).toBe("b");
});

it("requires a durable grant even on a timer retry after rejected admission", async () => {
  const { kv, intercept } = createGraphIndexState();
  let offline = true;
  intercept(async (fn, p) => {
    if (offline && fn === "state::set" && p.key === queueKey) throw Error("offline");
  });
  const run = vi.fn(async () => {
    expect(await kv.get(KV.graphControl, queueKey)).toMatchObject([{sessionId:"a"}]);
    return completed;
  });
  const q = graphResumeQueue(kv, true, run);
  stops.push(q.stop);
  await expect(q.dispatch(waiting("a"), undefined, {enqueue:true})).rejects.toThrow("offline");
  await expect(q.dispatch(waiting("a"), undefined, {enqueue:true})).rejects.toThrow("offline");
  await vi.advanceTimersByTimeAsync(6000);
  expect(run).not.toHaveBeenCalled();
  offline = false;
  await vi.advanceTimersByTimeAsync(5000);
  expect(run).toHaveBeenCalledOnce();
  expect(await kv.get(KV.graphControl, queueKey)).toBeNull();
});

it.each(["get","delete"])("drains healthy stops while recovery %s fails without repeating grants",async op=>{
  const {kv,intercept}=createGraphIndexState();
  await kv.set(KV.graphControl,"admissions:"+queueKey,[waiting("recover")]);
  let offline=true;
  intercept(async(fn,p)=>{
    if(offline && fn==="state::"+op && p.key==="admissions:"+queueKey) throw Error("recovery offline");
  });
  const run=vi.fn(async(_kv:unknown,entry:{sessionId:string})=>({...completed,session:entry.sessionId}));
  const q=graphResumeQueue(kv,true,run);
  stops.push(q.stop);
  await q.dispatch(waiting("healthy"),undefined,{enqueue:true});
  await vi.advanceTimersByTimeAsync(11000);
  expect(run.mock.calls.map(c=>c[1].sessionId)).toEqual(["healthy"]);
  offline=false;
  await vi.advanceTimersByTimeAsync(6000);
  expect(run.mock.calls.map(c=>c[1].sessionId)).toEqual(["healthy","recover"]);
});

it("rearms an interrupted admission if a long grant consumed its timer", async()=>{
  const {kv,intercept}=createGraphIndexState();
  const delayed=gate();
  let offline=false;
  intercept(async(fn,p)=>{
    if (offline && p.key===queueKey && fn==="state::get") throw Error("outage");
  });
  const run=vi.fn(async(_kv:unknown,entry:{sessionId:string})=>{
    if (entry.sessionId==="a") await delayed.ready;
    return completed;
  });
  const q=graphResumeQueue(kv,true,run);
  stops.push(q.stop);
  const first=q.dispatch(waiting("a"));
  await vi.advanceTimersByTimeAsync(1);
  offline=true;
  await q.dispatch(waiting("b"),undefined,{enqueue:true});
  await vi.advanceTimersByTimeAsync(6000);
  offline=false;
  delayed.release();
  await first;
  await vi.advanceTimersByTimeAsync(6000);
  expect(run.mock.calls.map(c=>c[1].sessionId)).toEqual(["a","b"]);
});

it.each([1, 2])("retries stop ownership read %i without losing the grant on restart", async pass => {
  const f = await setup(provider());
  await f.add("s", "a");
  const {owner} = await f.grant("s");
  registerEventTriggers(f.sdk as never, f.kv);
  f.handlers.set("mem::summarize", async () => ({success:true}));
  const extract = f.handlers.get("mem::graph-extract")!;
  const get = f.kv.get.bind(f.kv);
  let inside = false, reads = 0;
  f.handlers.set("mem::graph-extract", async data => {
    inside = true;
    try { return await extract(data); } finally { inside = false; }
  });
  f.kv.get = async <T>(scope:string,id:string) => {
    if (inside && scope === KV.sessions && id === "s" && ++reads === pass) throw Error("owner unavailable");
    return get<T>(scope,id);
  };
  await f.handlers.get("event::session::stopped")!({sessionId:"s",graphInstanceId:owner,skipConsolidation:true});
  expect(reads).toBeGreaterThan(pass);
  stops.pop()!();
  const fn = vi.fn().mockResolvedValue(answer);
  const resumed = await setup(provider(fn),f.state);
  await vi.advanceTimersByTimeAsync(6000);
  expect((await resumed.coverage("s"))?.observations.a?.llm).toBe(true);
  expect(fn).toHaveBeenCalledTimes(1);
});

it.each([1, 2])("persists owner-bound stops across a continuing read outage at check %i", async pass => {
  const f = await setup(provider());
  await f.add("s","a");
  const current = await f.grant("s");
  const get = f.kv.get.bind(f.kv);
  let reads=0;
  f.kv.get = async <T>(scope:string,id:string) => {
    if (scope === KV.sessions && id === "s" && ++reads >= pass) throw Error("offline");
    return get<T>(scope,id);
  };
  const extract = f.handlers.get("mem::graph-extract")!;
  for (const owner of [current.owner, "retired"]) {
    expect(await extract({sessionId:"s",graphInstanceId:owner,enqueue:true})).toMatchObject({queued:true});
  }
  const pending = await get(KV.graphControl,"admissions:"+queueKey);
  expect(pending).toEqual(expect.arrayContaining([expect.objectContaining({owner:current.owner})]));
  stops.pop()!();
  f.kv.get = get;
  const fn = vi.fn().mockResolvedValue(answer);
  const resumed = await setup(provider(fn), f.state);
  await vi.advanceTimersByTimeAsync(6000);
  expect((await resumed.coverage("s"))?.observations.a?.llm).toBe(true);
  expect(fn).toHaveBeenCalledTimes(1);
  expect(await get(KV.graphControl,"admissions:"+queueKey)).toBeNull();
});

it("rejects a persisted stop if the owner was replaced during the read outage", async () => {
  const f = await setup(provider());
  await f.add("s","a");
  const prior = await f.grant("s");
  const get = f.kv.get.bind(f.kv);
  f.kv.get = async <T>(scope:string,id:string) => {
    if (scope === KV.sessions) throw Error("owner unavailable");
    return get<T>(scope,id);
  };
  expect(await f.handlers.get("mem::graph-extract")!({
    sessionId:"s",graphInstanceId:prior.owner,enqueue:true,
  })).toMatchObject({queued:true});
  stops.pop()!();
  f.kv.get = get;
  await f.kv.set(KV.sessions,"s",{id:"s",project:"p",graphInstanceId:"replacement"});
  const fn = vi.fn().mockResolvedValue(answer);
  const resumed = await setup(provider(fn), f.state);
  await vi.advanceTimersByTimeAsync(6000);
  expect(fn).not.toHaveBeenCalled();
  expect(await resumed.coverage("s")).toBeNull();
  expect(await get(KV.graphControl,"admissions:"+queueKey)).toBeNull();
});

it("recovers a stop across restart after both admission reads fail without losing queued peers",async()=>{
  const f=await setup(provider());
  await f.add("s","a");
  await f.add("t","b");
  const existing=await f.grant("t");
  await f.kv.set(KV.graphControl,queueKey,[existing]);
  registerEventTriggers(f.sdk as never,f.kv);
  f.handlers.set("mem::summarize",async()=>({success:true}));
  const read=f.kv.get.bind(f.kv);
  let failures=2;
  f.kv.get=async<T>(scope:string,key:string)=>{
    if(key===queueKey && failures>0){failures--;throw Error("read outage");}
    return read<T>(scope,key);
  };
  await f.handlers.get("event::session::stopped")!({sessionId:"s",skipConsolidation:true});
  expect(await read(KV.graphControl,queueKey)).toEqual([existing]);
  stops.pop()!();
  const restarted=await setup(provider(),f.state);
  await vi.advanceTimersByTimeAsync(6000);
  expect((await restarted.coverage("s"))?.observations.a?.llm).toBe(true);
  expect((await restarted.coverage("t"))?.observations.b?.llm).toBe(true);
});

it("retries a transient first admission read before acknowledging a stopped event", async () => {
  const f = await setup(provider());
  await f.add("s", "a");
  registerEventTriggers(f.sdk as never, f.kv);
  f.handlers.set("mem::summarize", async () => ({success:true}));
  const read = f.kv.get.bind(f.kv);
  let fail = true;
  f.kv.get = async <T>(scope: string, key: string) => {
    if (fail && key === queueKey) { fail = false; throw Error("first queue read"); }
    return read<T>(scope,key);
  };
  await f.handlers.get("event::session::stopped")!({sessionId:"s",skipConsolidation:true});
  expect(fail).toBe(false);
  expect(await read(KV.graphControl,queueKey)).toMatchObject([{sessionId:"s"}]);
  stops.pop()!();
  const restarted = await setup(provider(), f.state);
  await vi.advanceTimersByTimeAsync(6000);
  expect((await restarted.coverage("s"))?.observations.a?.llm).toBe(true);
});

it("keeps inherited observation cooldowns on the first cooperative build", async () => {
  vi.stubEnv("AGENTMEMORY_GRAPH_YIELD","false");
  const first = await setup(provider(vi.fn().mockRejectedValue(Error("offline"))));
  await first.add("s","old");
  for (let i=0;i<3;i++) await first.run("s");
  expect((await first.coverage("s"))?.observations.old?.failures).toBe(3);
  stops.pop()!();
  vi.stubEnv("AGENTMEMORY_GRAPH_YIELD","true");
  const f = await setup(provider(),first.state);
  expect(await f.handlers.get("mem::graph-build")!({})).toMatchObject({queued:true,remainingSessions:1});
  expect(await f.kv.get(KV.graphControl, queueKey)).toMatchObject([{sessionId:"s",cooling:true}]);
  await vi.advanceTimersByTimeAsync(GRAPH_LLM_RETRY_MS);
  expect((await f.coverage("s"))?.observations.old?.llm).toBe(true);
});

it("names the graph selector and the missing provider key", () => {
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVIDER","openai");
  vi.stubEnv("OPENAI_API_KEY","");
  expect(() => select(provider(),vi.fn())).toThrow(/AGENTMEMORY_GRAPH_PROVIDER=openai.*OPENAI_API_KEY/);
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVIDER"," OpenAI ");
  expect(() => select(provider(),vi.fn())).toThrow(/AGENTMEMORY_GRAPH_PROVIDER=openai.*OPENAI_API_KEY/);
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVIDER","agent-sdk");
  vi.stubEnv("AGENTMEMORY_ALLOW_AGENT_SDK","false");
  expect(() => select(provider(),vi.fn())).toThrow(/AGENTMEMORY_GRAPH_PROVIDER=agent-sdk.*AGENTMEMORY_ALLOW_AGENT_SDK/);
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVIDER","unknown-fixture");
  expect(() => select(provider(),vi.fn())).not.toThrow(/unknown-fixture/);
});

it.each(["input","reset","during preparation"])("holds invalidated graph-only receipts without a model (%s)",async reason=>{
  const f=await recoveryFixture();
  f.handlers.set("mem::summarize",async()=>({success:false,error:"no_provider"}));
  await f.evict();
  for(let i=0;i<4;i++) await f.resume();
  stops.pop()!();
  const model={...provider(),name:"noop"};
  const worker=await setup(model,f.state);
  registerEventTriggers(worker.sdk as never,f.kv);
  registerEvictFunction(worker.sdk as never,f.kv,model);
  worker.handlers.set("mem::summarize",f.summarize);
  const reset=()=>worker.handlers.get("mem::graph-reset")!({});
  if(reason==="input") await f.add(f.id,"new");
  if(reason==="reset") await reset();
  if(reason==="during preparation"){
    const list=f.kv.list.bind(f.kv);
    let resetOnce=true;
    f.kv.list=async<T = unknown>(scope: SingleFrameScope)=>{
      if(resetOnce && scope===KV.observations(f.id)){
        resetOnce=false;
        await reset();
      }
      return list<T>(scope);
    };
  }
  await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:1});
  const evict=worker.handlers.get("mem::evict")!;
  for(let i=0;i<2;i++) expect(await evict({})).toMatchObject({staleSessions:0,capEvictions:0});
  expect(await f.live()).not.toBeNull();
  expect(f.summarize).not.toHaveBeenCalled();
});

it("expires admitted drained recoveries after restarting without a model",async()=>{
  const f=await recoveryFixture();
  expect(await f.evict()).toMatchObject({staleSessions:0});
  for(let i=0;i<4;i++) await f.resume();
  stops.pop()!();
  const model={...provider(),name:"noop"};
  const worker=await setup(model,f.state);
  registerEvictFunction(worker.sdk as never,f.kv,model);
  const evict=worker.handlers.get("mem::evict")!;
  expect(await evict({dryRun:true})).toMatchObject({staleSessions:1});
  expect(await evict({})).toMatchObject({staleSessions:1});
  expect(await f.live()).toBeNull();
});

it.each(["queued","unadmitted","queued keyless","unadmitted keyless"])("does not displace other rows for paused %s extraction", async mode => {
  const f = await recoveryFixture();
  if (mode.startsWith("unadmitted")) f.handlers.set("mem::graph-extract",async () => { throw Error("offline"); });
  await f.evict();
  stops.pop()!();
  const keyless=mode.endsWith("keyless");
  vi.stubEnv("GRAPH_EXTRACTION_ENABLED",String(keyless));
  const worker=await setup({...provider(),name:"noop"},f.state);
  registerEvictFunction(worker.sdk as never,f.kv,{name:keyless?"noop":"test"});
  await f.add("other","c","d");
  await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:1});
  const evict = worker.handlers.get("mem::evict")!;
  for (const dryRun of [true,false]) expect(await evict({dryRun})).toMatchObject({capEvictions:1});
  expect(await f.kv.list(KV.observations("other"))).toHaveLength(1);
  expect(await f.kv.list(KV.observations(f.id))).toHaveLength(2);
});

it("PR6-FIX-5 retains the failed cooldown and retries the checkpoint before another grant", async () => {
  const { kv, intercept } = createGraphIndexState();
  await kv.set(KV.graphControl, queueKey, [waiting("a"), waiting("b")]);
  let offline = true;
  const events: string[] = [];
  intercept(async (fn, p) => {
    if (fn === "state::set" && p.key === queueKey) {
      if (offline) throw Error("checkpoint unavailable");
      events.push("saved");
    }
  });
  const run = vi.fn(async (_state, entry) => {
    events.push(entry.sessionId);
    return entry.sessionId === "a" ? { ...completed, success: false, failedBatches: 1 } : completed;
  });
  const q = graphResumeQueue(kv, true, run);
  stops.push(q.stop);
  const wake = () => q.dispatch().catch(() => undefined);
  await wake();
  await wake();
  expect(events).toEqual(["a", "b"]);
  await q.dispatch(waiting("a")).catch(() => undefined);
  vi.setSystemTime(Date.now() + 5001);
  await wake();
  expect(events).toEqual(["a", "b"]);
  offline = false;
  await wake();
  expect(events.slice(2, 4)).toEqual(["saved", "a"]);
});

it.each(["same", "different"])("PR6-FIX-6 forwards the build deadline to the queued head (%s session)", async order => {
  const deadlines: Array<number | undefined> = [];
  const f = await setup(provider(vi.fn(async () => {
    deadlines.push(llmCallerDeadline());
    return answer;
  })));
  if (order === "different") await f.add("a", "first");
  await f.add("s", "one", "two");
  await f.kv.set(KV.graphControl, queueKey, [await f.grant("s")]);
  const checkpoints: unknown[] = [];
  f.state.intercept(async (fn, p) => {
    if (fn === "state::set" && p.key === queueKey) checkpoints.push(p.value);
  });
  const now = Date.now();
  await f.handlers.get("mem::graph-build")!({ budgetMs: 50 });
  expect(deadlines[0]).toBe(now + 50 + 60_000);
  expect(checkpoints.length).toBeGreaterThan(0);
  expect(JSON.stringify(checkpoints)).not.toContain("deadline");
});

it("PR6-FIX-6 stops a hung queued batch at the build deadline plus one batch of grace", async () => {
  const finish = gate();
  const f = await setup(provider(vi.fn(async () => { await finish.ready; return answer; })));
  await f.add("s", "one");
  await f.kv.set(KV.graphControl, queueKey, [await f.grant("s")]);
  let settled = false;
  const build = f.handlers.get("mem::graph-build")!({ budgetMs: 50 }).then(result => {
    settled = true;
    return result;
  });
  await vi.advanceTimersByTimeAsync(60_051);
  const onTime = settled;
  finish.release();
  const result = await build;
  expect(onTime).toBe(true);
  expect(result.failedBatches).toBe(1);
});

it("PR6-FIX-6 expires a build waiting for the yield lock without a late callback", async () => {
  const entered = gate(), finish = gate();
  const fn = vi.fn().mockImplementationOnce(async () => {
    entered.release();
    await finish.ready;
    return answer;
  }).mockResolvedValue(answer);
  const f = await setup(provider(fn));
  await f.add("z", "active");
  await f.add("a", "waiting");
  const active = f.run("z");
  await entered.ready;
  let settled = false;
  const build = f.handlers.get("mem::graph-build")!({ budgetMs: 50 }).then(result => {
    settled = true;
    return result;
  });
  await vi.advanceTimersByTimeAsync(51);
  const onTime = settled;
  finish.release();
  const [result] = await Promise.all([build, active]);
  await vi.advanceTimersByTimeAsync(20);
  expect(onTime).toBe(true);
  expect(result).toMatchObject({ truncated: true, queued: true });
  expect(result.cursor).toBeUndefined();
  expect(fn).toHaveBeenCalledOnce();
});

it("does not report a completed build when the graph resets during extraction", async () => {
  const entered = gate(), finish = gate();
  const f = await setup(provider(vi.fn(async () => {
    entered.release();
    await finish.ready;
    return answer;
  })));
  await f.add("a", "first");
  const build = f.handlers.get("mem::graph-build")!({});
  await entered.ready;
  try {
    await f.handlers.get("mem::graph-reset")!({});
  } finally {
    finish.release();
  }
  expect(await build).toMatchObject({ success: false, reset: true });
});

it.each(["continued", "boundary", "reset", "stalled"])("verifies a slow batch within its original grace window (%s)", async phase => {
  const boundary = phase === "boundary";
  const slow = vi.fn().mockResolvedValue(answer).mockImplementationOnce(async () => {
    await new Promise(resolve => setTimeout(resolve, boundary ? 49 : 70));
    return answer;
  });
  if (boundary) slow.mockRejectedValueOnce(deferred);
  const f = await setup(provider(slow));
  await f.add("a", "first");
  await f.add("b", "second");
  const get = f.kv.get.bind(f.kv);
  const delayed = gate();
  let verifying = false;
  f.kv.get = async <T=unknown>(scope: string, key: string) => {
    if (scope === KV.graphControl && key === "generation" && slow.mock.calls.length === (boundary ? 2 : 1) &&
        !isKeyedLockHeld("graph:yield") && !verifying) {
      verifying = true;
      await delayed.ready;
    }
    return get<T>(scope, key);
  };
  let settled = false;
  const build = f.handlers.get("mem::graph-build")!;
  const pending = build({ budgetMs: 50 }).finally(() => { settled = true; });
  await vi.advanceTimersByTimeAsync(boundary ? 52 : 80);
  expect(verifying).toBe(true);
  if (phase === "reset") await f.handlers.get("mem::graph-reset")!({});
  if (phase === "stalled") {
    await vi.advanceTimersByTimeAsync(60_051 - 80);
    expect(settled).toBe(true);
  }
  delayed.release();
  const result = await pending;
  if (phase === "reset") expect(result).toMatchObject({ success: false, reset: true });
  else if (phase === "stalled") expect(result).toMatchObject({ success: false });
  else {
    expect(result).toMatchObject({ success: true, batches: 1, cursor: "a", truncated: true, remainingSessions: 1 });
    expect(await build({ cursor: result.cursor, cursorGeneration: result.cursorGeneration }))
      .toMatchObject({ success: true, batches: 1, truncated: false });
    expect(slow).toHaveBeenCalledTimes(boundary ? 3 : 2);
  }
});

it.each(["initial", "sessions", "final", "expired final"])("bounds the %s build read and releases the busy flag", async phase => {
  const f = await setup(provider());
  const gateRead = gate();
  let seen = 0;
  const get = f.kv.get.bind(f.kv);
  const list = f.kv.list.bind(f.kv);
  const stall = async (): Promise<never> => {
    await gateRead.ready;
    throw Error("late storage error");
  };
  f.kv.get = async <T=unknown>(scope:string, key:string) => {
    if (scope === KV.graphControl && key === "generation" &&
        ++seen === (phase === "initial" ? 1 : phase.endsWith("final") ? 2 : 0)) return stall();
    return get<T>(scope,key);
  };
  f.kv.list = async <T=unknown>(scope: SingleFrameScope) => {
    if (scope === KV.sessions && phase === "sessions") return stall();
    if (scope === KV.sessions && phase === "expired final") vi.setSystemTime(Date.now()+51);
    return list<T>(scope);
  };
  const build = f.handlers.get("mem::graph-build")!;
  let settled = false;
  const first = build({budgetMs:50}).then(result => { settled = true; return result; }, () => undefined);
  await vi.advanceTimersByTimeAsync(51);
  f.kv.get = get;
  f.kv.list = list;
  const onTime = settled;
  const second = await build({});
  gateRead.release();
  await vi.advanceTimersByTimeAsync(0);
  expect.soft(onTime).toBe(true);
  expect.soft(await first).toMatchObject({success:false});
  expect.soft(second).toMatchObject({success:true});
});

it("restarts a paused build from the first session after a reset in another viewer", async () => {
  const f = await setup(provider());
  await f.add("a", "first");
  await f.add("b", "second");
  await f.kv.set(KV.graphControl, queueKey, [{ ...await f.grant("b"), notBefore: Date.now() + 5000 }]);
  const build = f.handlers.get("mem::graph-build")!;
  const paused = await build({});
  expect(paused).toMatchObject({ queued: true, cursor: "a" });
  await f.handlers.get("mem::graph-reset")!({});
  expect(await f.coverage("a")).toBeNull();
  const resumed = await build({ cursor: paused.cursor, cursorGeneration: paused.cursorGeneration });
  expect(resumed).toMatchObject({ success: true, truncated: false, restarted: true });
  expect(resumed.cursorGeneration).toBeTruthy();
  expect(resumed.cursorGeneration).not.toBe(paused.cursorGeneration);
  expect(resumed.cursor).toBeUndefined();
  expect((await build({cursor:"a"})).restarted).toBeUndefined();
  expect((await f.coverage("a"))?.observations.first?.llm).toBe(true);
  expect((await f.coverage("b"))?.observations.second?.llm).toBe(true);
});

it("PR6-FIX-7 reports cooling sessions and resumes before the first skipped session", async () => {
  const f = await setup(provider());
  await f.add("a", "first");
  await f.add("b", "cooling");
  await f.add("c", "healthy");
  await f.kv.set(KV.graphControl, queueKey, [{ ...await f.grant("b"), notBefore: Date.now() + 5000 }]);
  const build = f.handlers.get("mem::graph-build")!;
  const result = await build({});
  expect((await f.coverage("c"))?.observations.healthy?.llm).toBe(true);
  expect(result).toMatchObject({ queued: true, truncated: true, remainingSessions: 1, llm: false, cursor: "a" });
  vi.setSystemTime(Date.now() + 5000);
  expect(await build({ cursor: result.cursor })).toMatchObject({ truncated: false, remainingSessions: 0 });
  expect((await f.coverage("b"))?.observations.cooling?.llm).toBe(true);
});

it("isolates the explicit graph provider from the general model", async () => {
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVIDER", "openai");
  vi.stubEnv("OPENAI_API_KEY", "local-fixture-test-only-123456789");
  const base = provider(),
    graph = provider(),
    factory = vi.fn(() => graph);
  const f = await setup(select(base, factory));
  await f.add("s", "a");
  await f.run("s");
  expect(graph.compress).toHaveBeenCalledOnce();
  expect(factory).toHaveBeenCalledWith(expect.objectContaining({ provider: "openai" }));
  expect(base.compress).not.toHaveBeenCalled();
  expect(base.summarize).not.toHaveBeenCalled();
  expect(graph.summarize).not.toHaveBeenCalled();
});
it("fails closed for invalid routes and initialization failures", () => {
  const base = provider(),
    factory = vi.fn(() => {
      throw Error("cannot initialize");
    });
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVIDER", "invalid");
  expect(() => select(base, factory)).toThrow(/GRAPH_PROVIDER/);
  expect(factory).not.toHaveBeenCalled();
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVIDER", "openai");
  vi.stubEnv("OPENAI_API_KEY", "local-fixture-test-only-123456789");
  expect(() => select(base, factory)).toThrow(/cannot initialize/);
  expect(base.compress).not.toHaveBeenCalled();
});
it("retains the default route and ordinary errors when disabled", async () => {
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVIDER", "");
  vi.stubEnv("AGENTMEMORY_GRAPH_YIELD", "false");
  const base = provider(vi.fn().mockRejectedValue(deferred));
  expect(select(base, vi.fn())).toBe(base);
  const f = await setup(base);
  await f.add("s", "a");
  expect((await f.run("s")).failedBatches).toBe(1);
  expect((await f.coverage("s"))?.observations.a?.failures).toBe(1);
});
it.each(["throw", "result"])("does not commit or charge a deferred request (%s)", async (mode) => {
  const fn = vi.fn();
  if (mode === "throw") fn.mockRejectedValue(deferred);
  else fn.mockResolvedValue(deferred);
  const f = await setup(provider(fn));
  await f.add("s", "a");
  expect(await f.run("s")).toMatchObject({
    deferred: true,
    failedBatches: 0,
    batches: 0,
    remaining: 1,
    llm: false,
  });
  expect(await f.coverage("s")).toBeNull();
});
it("preserves prior failures and timestamps exactly", async () => {
  const fn = vi.fn().mockRejectedValueOnce(Error("network")).mockRejectedValue(deferred);
  const f = await setup(provider(fn));
  await f.add("s", "a");
  await f.run("s");
  const prior = structuredClone(await f.coverage("s"));
  vi.setSystemTime(Date.now() + GRAPH_LLM_RETRY_MS + 1);
  const second = await f.run("s");
  expect(fn).toHaveBeenCalledTimes(2);
  expect(second.deferred).toBe(true);
  expect(second.failedBatches).toBe(0);
  expect(second.llmFailed).toBeUndefined();
  expect(await f.coverage("s")).toEqual(prior);
});
it("commits the first batch once and resumes the next after worker restart", async () => {
  const fn = vi.fn().mockResolvedValueOnce(answer).mockRejectedValueOnce(deferred).mockResolvedValue(answer);
  const f = await setup(provider(fn));
  await f.add("s", "a", "b");
  expect(await f.run("s")).toMatchObject({ batches: 1, deferred: true, remaining: 1, failedBatches: 0 });
  expect(Object.keys((await f.coverage("s"))!.observations)).toEqual(["a"]);
  stops.pop()?.();
  const next = await setup(provider(fn), f.state);
  await vi.advanceTimersByTimeAsync(5100);
  expect((await next.coverage("s"))?.observations.b?.llm).toBe(true);
  expect(fn.mock.calls.filter(([, v]) => v.includes("recorda"))).toHaveLength(1);
  expect(fn.mock.calls.filter(([, v]) => v.includes("recordb"))).toHaveLength(2);
});
it("resumes in arrival order, one batch per grant, coalescing simultaneous wakes", async () => {
  const fn = vi.fn().mockRejectedValueOnce(deferred).mockResolvedValue(answer);
  const f = await setup(provider(fn));
  for (const s of ["z", "a", "m"]) {
    await f.add(s, s + "1", s + "2");
    await f.run(s);
    vi.setSystemTime(Date.now() + 100);
  }
  expect(fn).toHaveBeenCalledTimes(1);
  await Promise.all([f.resume(), f.resume(), f.resume()]);
  expect(fn).toHaveBeenCalledTimes(2);
  for (let i = 0; i < 5; i++) await f.resume();
  expect(fn.mock.calls.slice(1).map(([, v]) => v.match(/record([zam]\d)/)?.[1])).toEqual([
    "z1",
    "a1",
    "m1",
    "z2",
    "a2",
    "m2",
  ]);
  await f.resume();
  expect(fn).toHaveBeenCalledTimes(7);
});
it("keeps a deferred build cursor before the interrupted session", async () => {
  const f = await setup(provider(vi.fn().mockRejectedValue(deferred)));
  await f.add("z", "one");
  const result = await f.handlers.get("mem::graph-build")!({});
  expect(result).toMatchObject({ deferred: true, failedBatches: 0, truncated: true, remainingSessions: 1 });
  expect(result.cursor).toBeUndefined();
});
it.each(["transport", "xml", "unknown"])("backs off real %s errors for an hour", async (kind) => {
  const fn = vi.fn();
  if (kind === "xml") fn.mockResolvedValue("refusal");
  else fn.mockRejectedValue(kind === "transport" ? Error("foreground_deferred") : { code: "other" });
  const f = await setup(provider(fn));
  await f.add("s", "a");
  for (let n = 1; n <= 3; n++) {
    if (n > 1) {
      expect(await f.run("s")).toMatchObject({ queued: true, retryAt: Date.now() + 5000 });
      expect(fn).toHaveBeenCalledTimes(n - 1);
      vi.setSystemTime(Date.now() + 5000);
    }
    expect((await f.run("s")).failedBatches).toBe(1);
    expect((await f.coverage("s"))?.observations.a?.failures).toBe(n);
  }
  vi.setSystemTime(Date.now() + GRAPH_LLM_RETRY_MS - 1);
  expect((await graphWork(f.kv, "s", true)).pending).toHaveLength(0);
  vi.setSystemTime(Date.now() + 1);
  expect((await graphWork(f.kv, "s", true)).pending).toHaveLength(1);
});
it("does not fall through a chain or charge its circuit breaker on yield", async () => {
  const first = provider(vi.fn().mockRejectedValue(deferred)),
    second = provider();
  const model = new ResilientProvider(new FallbackChainProvider([first, second]));
  const f = await setup(model);
  await f.add("s", "a");
  await f.run("s");
  for (let i = 0; i < 6; i++) await f.resume();
  expect(second.compress).not.toHaveBeenCalled();
  expect(first.compress).toHaveBeenCalledTimes(7);
  expect(await f.coverage("s")).toBeNull();
});
it("recognizes a structured HTTP refusal before retrying the transport", async () => {
  vi.stubEnv("OPENAI_API_KEY", "local-fixture-test-only-123456789");
  const transport = vi.fn(async () => Response.json({ error: deferred }, { status: 409 }));
  vi.stubGlobal("fetch", transport);
  const f = await setup(providers.createProvider({ provider: "openai", model: "fake", maxTokens: 100 }));
  await f.add("s", "a");
  expect((await f.run("s")).deferred).toBe(true);
  expect(transport).toHaveBeenCalledOnce();
});
async function recoveryFixture() {
  const compress = vi.fn().mockRejectedValueOnce(deferred).mockResolvedValue(answer);
  const f = await setup(provider(compress));
  const id = "stale";
  await f.kv.set(KV.sessions, id, { id, project: "p", startedAt: "2020-01-01T00:00:00Z" });
  await f.add(id, "a", "b");
  registerEventTriggers(f.sdk as never, f.kv);
  registerEvictFunction(f.sdk as never, f.kv);
  const summarize = vi.fn(async () => {
    await f.kv.set(KV.summaries, id, { sessionId: id, summary: "kept" });
    return { success: true };
  });
  f.handlers.set("mem::summarize", summarize);
  const evict = () => f.handlers.get("mem::evict")!({});
  const live = () => f.kv.get(KV.sessions, id);
  return { ...f, id, evict, live, summarize, compress };
}

it("binds the stop job to the same identity as the terminal update", async () => {
  const f = await recoveryFixture();
  const extract = vi.fn();
  f.handlers.set("mem::graph-extract", extract);
  const live = await f.kv.get<import("../src/types.js").Session>(KV.sessions,f.id);
  const {identity,updates} = graphStopIdentity(live!);
  await f.kv.update(KV.sessions,f.id,[...updates,{type:"set",path:"status",value:"completed"}]);
  await f.handlers.get("event::session::stopped")!({sessionId:f.id, ...identity});
  expect(f.summarize).toHaveBeenCalledOnce();
  const owner = (await f.kv.get<{graphInstanceId:string}>(KV.sessions, f.id))?.graphInstanceId;
  expect(owner).toBeTruthy();
  expect(extract).toHaveBeenCalledWith({sessionId:f.id, graphInstanceId:owner, enqueue:true});
});

it("still reflects after a transient post-summary ownership read failure", async () => {
  const f = await recoveryFixture();
  vi.stubEnv("AGENTMEMORY_REFLECT", "true");
  const {owner} = await f.grant(f.id);
  const reflect = vi.fn();
  f.handlers.set("mem::slot-reflect", reflect);
  f.handlers.set("mem::summarize", async () => {
    await f.summarize();
    vi.spyOn(f.kv, "get").mockRejectedValueOnce(Error("temporary read failure"));
    return {success:true};
  });
  await f.handlers.get("event::session::stopped")!({sessionId:f.id,graphInstanceId:owner});
  expect(reflect).toHaveBeenCalledOnce();
  expect(await f.kv.get(KV.graphControl, queueKey)).toMatchObject([{owner}]);
});

it.each(["pending", "not admitted"])("drains inherited recovery with yield off (%s)", async state => {
  const f = await recoveryFixture();
  if (state === "not admitted") f.handlers.set("mem::graph-extract", async () => { throw Error("offline"); });
  await f.evict();
  stops.pop()!();
  vi.stubEnv("AGENTMEMORY_GRAPH_YIELD","false");
  const restarted = await setup(provider(), f.state);
  registerEventTriggers(restarted.sdk as never, f.kv);
  registerEvictFunction(restarted.sdk as never, f.kv);
  restarted.handlers.set("mem::summarize", async () => ({success:true,unchanged:true}));
  const evict = () => restarted.handlers.get("mem::evict")!({});
  expect(await evict()).toMatchObject({ staleSessions:0 });
  await vi.advanceTimersByTimeAsync(6000);
  expect((await f.coverage(f.id))?.observations).toMatchObject({a:{llm:true}, b:{llm:true}});
  expect(await evict()).toMatchObject({ staleSessions:1 });
});

it("keeps owner-checked heuristic extraction available on a keyless stop", async () => {
  const primary = {...provider(),name:"noop"};
  const f = await setup(primary);
  await f.add("live","a");
  const {owner} = await f.grant("live");
  const stop = (graphInstanceId:string) => f.handlers.get("mem::graph-extract")!({
    sessionId:"live", graphInstanceId, enqueue:true,
  });
  expect(await stop("replaced")).toMatchObject({batches:0});
  expect(await f.coverage("live")).toBeNull();
  expect(await stop(owner)).toMatchObject({llm:false,batches:1});
  expect(primary.compress).not.toHaveBeenCalled();
});

it("sweeps an existing graph owner after yield is disabled even with a current summary", async () => {
  const { registerSessionSweepFunction } = await import("../src/functions/session-sweep.js");
  vi.stubEnv("AGENTMEMORY_GRAPH_YIELD","false");
  const f = await setup(provider());
  await f.kv.set(KV.sessions,"s",{id:"s",project:"p",status:"active",observationCount:1,
    startedAt:"2020-01-01T00:00:00Z",graphInstanceId:"prior-owner"});
  await f.add("s","first");
  registerSessionSweepFunction(f.sdk as never,f.kv);
  registerEventTriggers(f.sdk as never,f.kv);
  f.handlers.set("mem::summarize",async () => ({success:true,unchanged:true}));
  const stopped = vi.fn(f.handlers.get("event::session::stopped")!);
  f.handlers.set("event::session::stopped",stopped);
  expect(await f.handlers.get("mem::session-sweep")!({})).toMatchObject({abandoned:1});
  await stopped.mock.results[0]?.value;
  expect(stopped).toHaveBeenCalledWith(expect.objectContaining({graphInstanceId:"prior-owner"}));
  await vi.advanceTimersByTimeAsync(100);
  expect((await f.coverage("s"))?.observations.first?.llm).toBe(true);
});

it("retains an unadmitted model recovery across a keyless restart with yielding off", async () => {
  const f = await recoveryFixture();
  f.handlers.set("mem::graph-extract", async () => { throw Error("admission unavailable"); });
  await f.evict();
  stops.pop()!();
  vi.stubEnv("AGENTMEMORY_GRAPH_YIELD","false");
  const restart = async (model:MemoryProvider) => {
    const worker = await setup(model, f.state);
    registerEventTriggers(worker.sdk as never, f.kv);
    registerEvictFunction(worker.sdk as never, f.kv);
    worker.handlers.set("mem::summarize",async () => ({success:true,unchanged:true}));
    return () => worker.handlers.get("mem::evict")!({});
  };
  await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:1});
  const keyless = await restart({...provider(),name:"noop"});
  expect(await keyless()).toMatchObject({staleSessions:0,capEvictions:0});
  expect(await f.live()).not.toBeNull();
  expect(await f.kv.list(KV.observations(f.id))).toHaveLength(2);
  stops.pop()!();
  const restored = await restart(provider());
  expect(await restored()).toMatchObject({staleSessions:0});
  await vi.advanceTimersByTimeAsync(6000);
  expect((await f.coverage(f.id))?.observations).toMatchObject({a:{llm:true}, b:{llm:true}});
  expect(await restored()).toMatchObject({staleSessions:1});
});

it("holds admission through observation deletion under the project cap", async () => {
  const f = await setup(provider());
  registerEvictFunction(f.sdk as never,f.kv);
  await f.add("live","a","b");
  await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:1});
  const remove = f.kv.delete.bind(f.kv);
  let locked = false;
  f.kv.delete = async (scope, key) => {
    if (scope === KV.observations("live")) locked = isKeyedLockHeld("graph:admission") && isKeyedLockHeld("obs:live");
    return remove(scope,key);
  };
  expect(await f.handlers.get("mem::evict")!({})).toMatchObject({capEvictions:1});
  expect(locked).toBe(true);
});

it("holds the generation publication lock through recovered session deletion", async () => {
  const f = await recoveryFixture();
  await f.evict();
  for (let i=0;i<4;i++) await f.resume();
  const remove = f.kv.delete.bind(f.kv);
  let locked = false;
  f.kv.delete = async (scope, key) => {
    if (scope === KV.sessions) locked = isKeyedLockHeld("graph:persist") && isKeyedLockHeld("graph:admission");
    return remove(scope,key);
  };
  expect(await f.evict()).toMatchObject({staleSessions:1});
  expect(locked).toBe(true);
});

it("keeps changed inputs after failed recovery admission", async () => {
  const f = await recoveryFixture();
  f.handlers.set("mem::graph-extract", async () => { throw Error("admission failed"); });
  await f.evict();
  await f.add(f.id, "c");
  await f.kv.set(KV.config, "eviction", {maxObservationsPerProject:1});
  expect(await f.evict()).toMatchObject({staleSessions:0,capEvictions:0});
  expect(await f.kv.list(KV.observations(f.id))).toHaveLength(3);
});

it("protects an outstanding grant when cooperative mode is disabled", async () => {
  const f = await recoveryFixture();
  await f.evict();
  vi.stubEnv("AGENTMEMORY_GRAPH_YIELD","false");
  registerEvictFunction(f.sdk as never,f.kv);
  await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:1});
  expect(await f.evict()).toMatchObject({capEvictions:0});
  expect(await f.kv.list(KV.observations(f.id))).toHaveLength(2);
});

it.each(["pruned","edited","new"])("rechecks model coverage before continuing graph-only retention (%s)",async kind=>{
  const f=await recoveryFixture();
  f.handlers.set("mem::summarize",async()=>({success:false,error:"no_provider"}));
  await f.evict();
  for(let i=0;i<4;i++) await f.resume();
  stops.pop()!();
  const model={...provider(),name:"noop"};
  const worker=await setup(model,f.state);
  registerEventTriggers(worker.sdk as never,f.kv);
  registerEvictFunction(worker.sdk as never,f.kv,model);
  worker.handlers.set("mem::summarize",async()=>({success:false,error:"no_provider"}));
  const evict=worker.handlers.get("mem::evict")!;
  await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:1});
  expect(await evict({})).toMatchObject({staleSessions:0,capEvictions:1});
  const scope=KV.observations(f.id);
  const [remaining]=await f.kv.list<{id:string}>(scope);
  if(kind==="edited") await f.kv.set(scope,remaining.id,{...remaining,title:"changed"});
  if(kind==="new") await f.add(f.id,"new");
  await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:0});
  for(const dryRun of [true,false]) expect(await evict({dryRun})).toMatchObject({
    staleSessions:0,capEvictions:kind==="pruned"?1:0,
  });
  expect(await f.kv.list(scope)).toHaveLength(kind==="pruned"?0:kind==="edited"?1:2);
});

async function pausedFixture(){
  const f=await recoveryFixture();
  f.handlers.set("mem::summarize",async()=>({success:false,error:"no_provider"}));
  await f.evict();
  for(let i=0;i<4;i++) await f.resume();
  stops.pop()!();
  const model={...provider(),name:"noop"};
  const worker=await setup(model,f.state);
  registerEventTriggers(worker.sdk as never,f.kv);
  registerEvictFunction(worker.sdk as never,f.kv,model);
  worker.handlers.set("mem::summarize",async()=>({success:false,error:"no_provider"}));
  const evict=worker.handlers.get("mem::evict")!;
  return {f, worker, evict};
}

it.each(["offline", "partial", "reused", "reset"])("retries expired graph cleanup after restart (%s)", async reason => {
  const {f,worker,evict}=await pausedFixture();
  const scope=KV.observations(f.id);
  const owner=await f.kv.get<Session>(KV.sessions,f.id);
  const rows=summaryObservations(await f.kv.list<CompressedObservation>(scope));
  const model={...provider(),name:"noop"};
  registerSummarizeFunction(worker.sdk as never,f.kv,model);
  await f.kv.set(KV.summaries,f.id,{sessionId:f.id,observationCount:rows.length,
    coveredFingerprint:summaryFingerprint(owner!,rows)});
  await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:0});
  const list=f.kv.list.bind(f.kv), del=f.kv.delete.bind(f.kv);
  let expired=false;
  f.kv.delete=async(s,k)=>{
    if (reason==="partial" && s===scope && k==="b") throw Error("write failed");
    const result=await del(s,k);
    if (s===KV.sessions && k===f.id) expired=true;
    return result;
  };
  f.kv.list=async<T=unknown>(key: SingleFrameScope)=>{
    if (expired && key===scope && reason!=="partial") throw Error("offline");
    return list<T>(key);
  };
  expect(await evict({})).toMatchObject({staleSessions:1,capEvictions:reason==="partial"?1:0});
  f.kv.list=list;
  f.kv.delete=del;
  expect(await f.live()).toBeNull();
  if (reason==="reused") await f.kv.set(KV.sessions,f.id,{...owner,graphInstanceId:"replacement",project:"other"});
  if (reason==="reset") await worker.handlers.get("mem::graph-reset")!({});
  const next=await setup(model,f.state);
  registerEvictFunction(next.sdk as never,f.kv,model);
  const resume=next.handlers.get("mem::evict")!;
  if (reason === "reset") {
    await f.kv.set(KV.config, "eviction", { maxObservationsPerProject: 1 });
    await f.add("live", "low");
    await f.add("other", "high");
    await f.kv.update(KV.observations("other"), "high", [{ type: "set", path: "importance", value: 7 }]);
    const markers = async () => (await f.kv.listKeys(KV.graphControl)).filter(key => key.startsWith("evict-cleanup:"));
    expect(await markers()).toHaveLength(1);
    expect.soft(await resume({ dryRun: true })).toMatchObject({ capEvictions: 1 });
    expect(await markers()).toHaveLength(1);
    expect.soft(await resume({})).toMatchObject({ capEvictions: 1 });
    expect.soft(await f.kv.list(KV.observations("live"))).toHaveLength(0);
    expect(await f.kv.list(KV.observations("other"))).toHaveLength(1);
    expect.soft(await markers()).toHaveLength(0);
    expect(await f.kv.list(scope)).toHaveLength(2);
    expect(await resume({})).toMatchObject({ capEvictions: 0 });
    return;
  }
  const recover=reason==="partial"?1:reason==="offline"?2:0;
  if (reason!=="reused") {
    for(const dryRun of [true,false]) expect(await resume({dryRun})).toMatchObject({capEvictions:recover,staleSessions:0});
    expect(await resume({})).toMatchObject({capEvictions:0,staleSessions:0});
    expect(await f.kv.list(scope)).toHaveLength(0);
  } else {
    await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:3});
    await f.add("other","c","d");
    expect(await resume({})).toMatchObject({capEvictions:0});
    expect(await f.kv.list(scope)).toHaveLength(2);
  }
});

it.each(["age", "cap", "mixed", "reused", "edit", "lost ack", "refused", "lost scan", "lost check"])(
  "checks the drained inputs after a paused session expires (%s)", async reason => {
    const {f,worker,evict}=await pausedFixture();
    const scope=KV.observations(f.id);
    const owner=await f.kv.get<Session>(KV.sessions,f.id);
    const rows=summaryObservations(await f.kv.list<CompressedObservation>(scope));
    registerSummarizeFunction(worker.sdk as never,f.kv,{...provider(),name:"noop"});
    await f.kv.set(KV.summaries,f.id,{sessionId:f.id,observationCount:rows.length,
      coveredFingerprint:summaryFingerprint(owner!,rows)});
    const byAge=reason==="age" || reason==="mixed";
    if(reason==="mixed") await f.add("other","c");
    const age=byAge ? {lowImportanceMaxDays:-1,lowImportanceThreshold:4} : {};
    await f.kv.set(KV.config,"eviction",{...age,maxObservationsPerProject:0});
    const expected={staleSessions:1,lowImportanceObs:byAge?2:0,capEvictions:byAge?0:2};
    if(reason==="mixed"){
      const other=KV.observations("other");
      await f.kv.set(other,"c",{...await f.kv.get<object>(other,"c"),importance:5});
      expected.capEvictions=1;
    }
    expect(await evict({dryRun:true})).toMatchObject(expected);
    let expired=false;
    let reads=0;
    const list=f.kv.list.bind(f.kv);
    f.kv.list=async<T=unknown>(key: SingleFrameScope)=>{
      if(expired && key===scope){
        reads++;
        if((reason==="lost scan" && reads===1) || (reason==="lost check" && reads===2)) throw Error("offline");
      }
      return list<T>(key);
    };
    const del=f.kv.delete.bind(f.kv);
    f.kv.delete=async(s,k)=>{
      if (s!==KV.sessions || k!==f.id) return del(s,k);
      if(reason==="refused") throw Error("session delete refused");
      const result=await del(s,k);
      expired=true;
      if(reason==="lost ack") throw Error("response dropped");
      if(reason==="reused") await f.kv.set(s,k,{...owner,graphInstanceId:"replacement"});
      if(reason==="edit") await f.kv.set(scope,"a",{...await f.kv.get<object>(scope,"a"),title:"new"});
      return result;
    };
    const changed=reason==="reused" || reason==="edit" || reason==="refused";
    expect(await evict({})).toMatchObject(changed
      ? {capEvictions:0,lowImportanceObs:0} : expected);
    expect(await f.kv.list(scope)).toHaveLength(changed?2:0);
    if (reason==="reused" || reason==="refused") expect(await f.live()).not.toBeNull();
    else expect(await f.live()).toBeNull();
  },
);

it.each(["age","cap-other-first","cap-expired-first"])(
  "rejects a retired graph proof after the owner expires (%s)", async phase => {
    const {f,worker,evict}=await pausedFixture();
    const scope=KV.observations(f.id), other=KV.observations("other");
    const session=await f.kv.get<Session>(KV.sessions,f.id);
    const rows=summaryObservations(await f.kv.list<CompressedObservation>(scope));
    registerSummarizeFunction(worker.sdk as never,f.kv,{...provider(),name:"noop"});
    await f.kv.set(KV.summaries,f.id,{sessionId:f.id,observationCount:rows.length,
      coveredFingerprint:summaryFingerprint(session!,rows)});
    await f.add("other","c");
    await f.kv.set(other,"c",{...await f.kv.get<object>(other,"c"),importance:phase==="cap-other-first"?1:5});
    await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:2,
      ...(phase==="age" && {lowImportanceMaxDays:-1,lowImportanceThreshold:4})});
    expect(await evict({dryRun:true})).toMatchObject({staleSessions:1,
      lowImportanceObs:phase==="age"?2:0,capEvictions:phase==="age"?0:1});
    const list=f.kv.list.bind(f.kv);
    let reset=false;
    f.kv.list=async<T=unknown>(key: SingleFrameScope)=>{
      if(!reset && key===(phase==="age"?scope:other) && !isKeyedLockHeld("graph:persist") && !await f.live()){
        reset=true;
        await worker.handlers.get("mem::graph-reset")!({});
      }
      return list<T>(key);
    };
    const stats=await evict({});
    expect(reset).toBe(true);
    expect(stats).toMatchObject({staleSessions:1,lowImportanceObs:0,capEvictions:0});
    expect(await list(scope)).toHaveLength(2);
    expect(await list(other)).toHaveLength(1);
  },
);

it.each([true,false])("checks the paused age batch just once (dry %s)",async dryRun=>{
  const {f,evict}=await pausedFixture();
  await f.kv.set(KV.config,"eviction",{lowImportanceMaxDays:-1,lowImportanceThreshold:4});
  const list=f.kv.list.bind(f.kv);
  let reads=0;
  f.kv.list=async<T=unknown>(scope: SingleFrameScope)=>{
    if(scope===KV.observations(f.id) && isKeyedLockHeld("graph:persist")) reads++;
    return list<T>(scope);
  };
  expect(await evict({dryRun})).toMatchObject({lowImportanceObs:2});
  expect(reads).toBe(1);
});

it.each([true,false])("isolates a failed paused cap check (dry %s)",async dryRun=>{
  const {f,evict}=await pausedFixture();
  await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:1});
  await f.kv.set(KV.sessions,"ok",{id:"ok",project:"different"});
  await f.add("ok","x","y");
  const list=f.kv.list.bind(f.kv);
  f.kv.list=async<T=unknown>(scope: SingleFrameScope)=>{
    if(scope===KV.observations(f.id) && isKeyedLockHeld("graph:persist")) throw Error("paused read");
    return list<T>(scope);
  };
  expect(await evict({dryRun})).toMatchObject({capEvictions:1});
  expect(await list(KV.observations(f.id))).toHaveLength(2);
  expect(await list(KV.observations("ok"))).toHaveLength(dryRun?2:1);
});

it("finishes the remaining paused cleanup when one cap audit fails",async()=>{
  const {f,evict}=await pausedFixture();
  await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:0});
  const set=f.kv.set.bind(f.kv);
  let writes=0;
  f.kv.set=async (s,k,v)=>{
    if(s===KV.auditMonth(new Date().toISOString().slice(0,7)) && ++writes===1) throw Error("audit interrupted");
    return set(s,k,v);
  };
  await expect(evict({})).rejects.toThrow("audit interrupted");
  expect(writes).toBe(2);
});

it.each([true,false].flatMap(pruned => [true,false].flatMap(dryRun =>
  [1,5].flatMap(importance => ["reset","edit","owner"].map(change => ({pruned,dryRun,importance,change})))
)))("does not charge protected rows to another session after a late $change (importance $importance, pruned $pruned, dry $dryRun)",async ({pruned,dryRun,importance,change})=>{
  const {f,worker,evict}=await pausedFixture();
  const cap=pruned?1:2;
  await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:cap});
  if(pruned) expect(await evict({})).toMatchObject({capEvictions:1});
  await f.add("other","c");
  const other=KV.observations("other");
  await f.kv.set(other,"c",{...await f.kv.get<object>(other,"c"),importance});
  const list=f.kv.list.bind(f.kv);
  let reset=true;
  f.kv.list=async<T = unknown>(scope: SingleFrameScope)=>{
    if(reset && scope===other){
      reset=false;
      const scope=KV.observations(f.id);
      if(change==="reset") await worker.handlers.get("mem::graph-reset")!({});
      if(change==="owner") await f.kv.set(KV.sessions,f.id,{...await f.kv.get<object>(KV.sessions,f.id),graphInstanceId:"new"});
      if(change==="edit"){
        const [row]=await list<{id:string}>(scope);
        await f.kv.set(scope,row.id,{...row,title:"changed after count"});
      }
    }
    return list<T>(scope);
  };
  expect(await evict({dryRun})).toMatchObject({capEvictions:0});
  expect(reset).toBe(false);
  expect(await list(other)).toHaveLength(1);
  expect(await list(KV.observations(f.id))).toHaveLength(cap);
});

it("releases graph-only recovery inputs to normal caps when the queue drains", async () => {
  const f = await recoveryFixture();
  f.handlers.set("mem::summarize",async () => ({success:false,error:"no_provider"}));
  await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:1});
  expect(await f.evict()).toMatchObject({capEvictions:0});
  for (let i=0;i<4;i++) await f.resume();
  expect(await f.evict()).toMatchObject({staleSessions:0,capEvictions:1});
  expect(await f.live()).not.toBeNull();
});

it("never accepts an old summary as proof for a graph-only readmission", async () => {
  const f = await recoveryFixture();
  const admit = f.handlers.get("mem::graph-extract")!;
  f.handlers.set("mem::graph-extract", async () => { throw Error("admission failed"); });
  await f.evict();
  await f.add(f.id, "new");
  f.handlers.set("mem::graph-extract", admit);
  f.handlers.set("mem::summarize",async () => ({success:false,error:"no_provider"}));
  await f.evict();
  for (let i = 0; i < 5; i++) await f.resume();
  expect(await f.handlers.get("mem::evict")!({dryRun:true})).toMatchObject({staleSessions:0});
  expect(await f.evict()).toMatchObject({staleSessions:0});
  expect(await f.live()).not.toBeNull();
  f.handlers.set("mem::summarize",f.summarize);
  expect(await f.evict()).toMatchObject({staleSessions:1});
});

it("retires protection from discarded generations when yield is disabled", async () => {
  const f = await recoveryFixture();
  await f.evict();
  await f.handlers.get("mem::graph-reset")!({});
  vi.stubEnv("AGENTMEMORY_GRAPH_YIELD","false");
  registerEvictFunction(f.sdk as never,f.kv);
  await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:1});
  expect(await f.evict()).toMatchObject({capEvictions:1});
});

it.each([false, true])("checks summary coverage and admission before previewing graph-only eviction (reset=%s)", async reset => {
  const f = await recoveryFixture();
  f.handlers.set("mem::summarize",async () => ({success:false,error:"no_provider"}));
  await f.evict();
  for (let i=0;i<4;i++) await f.resume();
  const session = await f.kv.get<Session>(KV.sessions, f.id);
  const rows = summaryObservations(await f.kv.list<CompressedObservation>(KV.observations(f.id)));
  const llm = provider();
  registerSummarizeFunction(f.sdk as never, f.kv, llm);
  const preview = () => f.handlers.get("mem::evict")!({dryRun:true});
  for (const count of [1,2]) {
    await f.kv.set(KV.summaries, f.id, { sessionId:f.id, observationCount:count,
      coveredFingerprint:summaryFingerprint(session!,rows.slice(0,count)) });
    expect(await preview()).toMatchObject({staleSessions:Number(count === 2)});
    expect(await f.live()).toEqual(session);
  }
  if (reset) {
    await f.handlers.get("mem::graph-reset")!({});
    expect(await preview()).toMatchObject({staleSessions:0});
    expect(await f.evict()).toMatchObject({staleSessions:0});
    expect(await f.live()).not.toBeNull();
    for (let i=0;i<4;i++) await f.resume();
    expect(await preview()).toMatchObject({staleSessions:1});
  }
  expect(await f.evict()).toMatchObject({staleSessions:1});
  expect(await f.live()).toBeNull();
  expect(llm.summarize).not.toHaveBeenCalled();
});

it("expires a drained graph-only session after its last input is removed", async () => {
  const f = await recoveryFixture();
  f.handlers.set("mem::summarize",async () => ({success:false,error:"no_provider"}));
  await f.evict();
  for (let i=0;i<4;i++) await f.resume();
  for (const id of ["a","b"]) await f.kv.delete(KV.observations(f.id),id);
  expect(await f.handlers.get("mem::evict")!({dryRun:true})).toMatchObject({staleSessions:1});
  expect(await f.evict()).toMatchObject({staleSessions:1});
  expect(await f.live()).toBeNull();
});

it("readmits deferred stale work after reset instead of deleting its inputs", async () => {
  const f = await recoveryFixture();
  await f.evict();
  await f.resume();
  await f.handlers.get("mem::graph-reset")!({});
  expect(await f.handlers.get("mem::evict")!({ dryRun: true })).toMatchObject({ staleSessions: 0 });
  expect(await f.evict()).toMatchObject({ staleSessions: 0 });
  expect(await f.live()).not.toBeNull();
  expect(await f.kv.list(KV.observations(f.id))).toHaveLength(2);
  await f.resume();
  await f.resume();
  expect((await f.coverage(f.id))?.observations.b?.llm).toBe(true);
  expect(await f.evict()).toMatchObject({ staleSessions: 1 });
});

it.each(["handoff", "admission"])("rejects a stale session stop after reuse during %s", async phase => {
  const f = await recoveryFixture();
  const hook = phase === "handoff" ? "event::session::stopped" : "mem::graph-extract";
  const work = f.handlers.get(hook)!;
  f.handlers.set(hook, async data => {
    f.handlers.set(hook, work);
    await f.kv.set(KV.sessions, f.id, { id: f.id, project: "p" });
    await f.add(f.id, "replacement");
    return work(data);
  });
  await f.evict();
  await f.resume();
  expect(f.compress).not.toHaveBeenCalled();
  expect(await f.kv.get(KV.graphControl, queueKey)).toBeNull();
  if (phase === "handoff") expect(f.summarize).not.toHaveBeenCalled();
});

it("holds stale recovery through deferral, restart and every queued graph batch", async () => {
  const f = await recoveryFixture();
  expect(await f.evict()).toMatchObject({ staleSessions: 0 });
  expect(await f.live()).not.toBeNull();
  expect(await f.kv.get(KV.summaries, f.id)).toMatchObject({ summary: "kept" });
  await f.resume();
  expect(await f.evict()).toMatchObject({ staleSessions: 0 });
  stops.pop()!();
  const restarted = await setup(provider(f.compress), f.state);
  registerEvictFunction(restarted.sdk as never, f.kv);
  const evict = () => restarted.handlers.get("mem::evict")!({});
  await vi.advanceTimersByTimeAsync(5_000);
  expect(await evict()).toMatchObject({ staleSessions: 0 });
  await restarted.resume();
  expect((await restarted.coverage(f.id))?.observations).toMatchObject({ a: { llm: true }, b: { llm: true } });
  expect(await evict()).toMatchObject({ staleSessions: 1 });
  expect(await f.live()).toBeNull();
  expect(f.summarize).toHaveBeenCalledOnce();
});

it.each(["new observation", "new session", "activity"])("rechecks stale recovery after %s while waiting for graph work", async change => {
  const f = await recoveryFixture();
  expect(await f.evict()).toMatchObject({ staleSessions: 0 });
  if (change === "new observation") await f.add(f.id, "c");
  else await f.kv.update(KV.sessions, f.id, [
    { type: "set", path: change === "new session" ? "graphInstanceId" : "updatedAt", value: "new" },
  ]);
  for (let i = 0; i < 5; i++) await f.resume();
  expect(await f.evict()).toMatchObject({ staleSessions: 0 });
  expect(await f.live()).not.toBeNull();
});

it("retries failed admission after a summary without losing the recovered graph inputs", async () => {
  const f = await recoveryFixture();
  const admit = f.handlers.get("mem::graph-extract")!;
  f.handlers.set("mem::graph-extract", async () => { throw Error("admission failed"); });
  expect(await f.evict()).toMatchObject({ staleSessions: 0 });
  f.handlers.set("mem::graph-extract", admit);
  expect(await f.evict()).toMatchObject({ staleSessions: 0 });
  expect(await f.kv.get(KV.graphControl, "yield:legacy")).toMatchObject([{ sessionId: f.id }]);
  for (let i = 0; i < 4; i++) await f.resume();
  expect(await f.evict()).toMatchObject({ staleSessions: 1 });
  expect(await f.live()).toBeNull();
});

it.each(["low", "cap"])("R7 keeps recovery inputs after failed admission under %s pressure", async reason => {
  const f = await recoveryFixture();
  if (reason === "cap") await f.kv.set(KV.config, "eviction", { maxObservationsPerProject: 1 });
  else await f.kv.update(KV.observations(f.id), "a", [
    { type: "set", path: "importance", value: 1 },
    { type: "set", path: "timestamp", value: "2020-01-01T00:00:00Z" },
  ]);
  const admit = f.handlers.get("mem::graph-extract")!;
  f.handlers.set("mem::graph-extract", async () => { throw Error("no queue"); });
  expect(await f.evict()).toMatchObject({ staleSessions: 0, capEvictions: 0, lowImportanceObs: 0 });
  expect(await f.kv.list(KV.observations(f.id))).toHaveLength(2);
  expect(await f.kv.get(KV.summaries, f.id)).not.toBeNull();
  expect(await f.handlers.get("mem::evict")!({ dryRun: true })).toMatchObject({ capEvictions: 0, lowImportanceObs: 0 });
  f.handlers.set("mem::graph-extract", admit);
  expect(await f.evict()).toMatchObject({ staleSessions: 0 });
  expect(await f.kv.get(KV.graphControl, "yield:legacy")).toMatchObject([{ sessionId: f.id }]);
  for (let i = 0; i < 4; i++) await f.resume();
  expect(await f.evict()).toMatchObject({ staleSessions: 1 });
});

it.each(["queued", "admission failed"])("R7 keeps deferred recovery from displacing higher-ranked rows (%s)", async mode => {
  const f = await recoveryFixture();
  if (mode !== "queued") f.handlers.set("mem::graph-extract", async () => { throw Error("no queue"); });
  await f.add("other", "c", "d");
  await f.kv.update(KV.observations("other"), "c", [{ type: "set", path: "importance", value: 4 }]);
  await f.kv.update(KV.observations("other"), "d", [{ type: "set", path: "importance", value: 5 }]);
  await f.kv.set(KV.config, "eviction", { maxObservationsPerProject: 3 });
  const evict = f.handlers.get("mem::evict")!;
  for (const dryRun of [true, false, true]) {
    expect(await evict({dryRun})).toMatchObject({ staleSessions:0, capEvictions:0 });
    expect(await f.kv.list(KV.observations("other"))).toMatchObject([{id:"c"},{id:"d"}]);
  }
  // Live rows still obey their own project budget.
  await f.kv.set(KV.config, "eviction", { maxObservationsPerProject: 1 });
  expect(await f.evict()).toMatchObject({ staleSessions: 0, capEvictions: 1 });
  expect(await f.kv.list(KV.observations(f.id))).toHaveLength(2);
  expect(await f.kv.list(KV.observations("other"))).toMatchObject([{ id: "d" }]);
});

it("restores ranking at the project cap as soon as stale recovery drains", async () => {
  const f = await recoveryFixture();
  await f.add("other","high");
  await f.kv.update(KV.observations("other"),"high",[{type:"set",path:"importance",value:5}]);
  await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:2});
  expect(await f.evict()).toMatchObject({capEvictions:0});
  await f.resume();
  expect(await f.evict()).toMatchObject({capEvictions:0});
  for (let i=0;i<4;i++) await f.resume();
  expect(await f.evict()).toMatchObject({staleSessions:1,capEvictions:1});
  expect(await f.kv.list(KV.observations("other"))).toMatchObject([{id:"high"}]);
  expect(await f.kv.list(KV.observations(f.id))).toHaveLength(1);
});

it("R7 counts ordinary deletions only once before enforcing the cap", async () => {
  const f = await recoveryFixture();
  await f.add("other", "c", "d");
  await f.kv.update(KV.observations("other"), "c", [
    { type: "set", path: "importance", value: 1 },
    { type: "set", path: "timestamp", value: "2020-01-01T00:00:00Z" },
  ]);
  await f.kv.set(KV.config, "eviction", { maxObservationsPerProject: 3 });
  expect(await f.handlers.get("mem::evict")!({ dryRun: true })).toMatchObject({ lowImportanceObs: 1, capEvictions: 0 });
  expect(await f.evict()).toMatchObject({ lowImportanceObs: 1, capEvictions: 0 });
  expect(await f.kv.list(KV.observations("other"))).toMatchObject([{ id: "d" }]);
});

it("keeps cap cleanup discoverable for a drained owner after disabling graph yield",async()=>{
  vi.stubEnv("AGENTMEMORY_GRAPH_YIELD","false");
  const f=await recoveryFixture();
  await f.grant(f.id);
  f.handlers.set("mem::graph-extract",async()=>({success:true}));
  await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:1});
  const evict=f.handlers.get("mem::evict")!;
  for(const dryRun of [true,false]) expect(await evict({dryRun})).toMatchObject({staleSessions:1,capEvictions:1});
  expect(await f.live()).toBeNull();
  expect(await f.kv.list(KV.observations(f.id))).toHaveLength(1);
  expect((await f.kv.listKeys(KV.graphControl)).filter(key=>key.startsWith("evict-cleanup:"))).toEqual([]);
});

it("holds session inputs even if graph admission failed before the queue write",async()=>{
  const f=await recoveryFixture();
  const { registerObserveFunction }=await import("../src/functions/observe.js");
  registerObserveFunction(f.sdk as never,f.kv,undefined,2);
  f.handlers.set("mem::graph-extract",async()=>{throw Error("no queue");});
  await f.evict();
  const observe=f.handlers.get("mem::observe")!;
  const event={sessionId:f.id,project:"p",timestamp:new Date().toISOString(),
    hookType:"post_tool_use",data:{tool_name:"Bash",tool_input:{command:"later"}}};
  expect(await observe(event)).toMatchObject({success:false,code:"graph_pending"});
  expect(await f.kv.list(KV.observations(f.id))).toMatchObject([{id:"a"},{id:"b"}]);
  await f.kv.update(KV.sessions,f.id,[{type:"set",path:"graphInstanceId",value:"new"}]);
  expect((await observe(event)).observationId).toBeDefined();
});

it.each([true,false])("rechecks non-victim grants after reading cap contributors (dry %s)",async dryRun=>{
  const f=await setup(provider());
  registerEvictFunction(f.sdk as never,f.kv);
  await f.add("other","c");
  await f.add("late","d");
  await f.kv.update(KV.observations("late"),"d",[{type:"set",path:"importance",value:5}]);
  await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:1});
  const list=f.kv.list.bind(f.kv);
  let added=false;
  f.kv.list=async<T=unknown>(key: SingleFrameScope)=>{
    const rows=await list<T>(key);
    if(key===KV.observations("late")&&!added){
      added=true;
      await f.kv.set(KV.graphControl,"yield:legacy",[await f.grant("late")]);
    }
    return rows;
  };
  const evict=f.handlers.get("mem::evict")!;
  expect(await evict({dryRun})).toMatchObject({capEvictions:0});
  expect(added).toBe(true);
  expect(await f.kv.list(KV.observations("other"))).toMatchObject([{id:"c"}]);
});

it("excludes changed recovery inputs while a summarized grant is pending",async()=>{
  const f=await recoveryFixture();
  await f.evict();
  expect(await f.kv.get(KV.graphControl,"yield:legacy")).toMatchObject([{sessionId:f.id}]);
  await f.add(f.id,"captured");
  await f.add("other","high");
  await f.kv.update(KV.observations("other"),"high",[{type:"set",path:"importance",value:5}]);
  await f.kv.set(KV.config,"eviction",{maxObservationsPerProject:3});
  const evict=f.handlers.get("mem::evict")!;
  for(const dryRun of [true,false]) expect(await evict({dryRun})).toMatchObject({capEvictions:0});
  expect(await f.kv.list(KV.observations("other"))).toMatchObject([{id:"high"}]);
});

it.each([false,true])("excludes ordinary live grants equally in preview and execution (aged with summary %s)", async aged => {
  const f = await setup(provider());
  registerEvictFunction(f.sdk as never, f.kv);
  if (aged) {
    await f.kv.set(KV.sessions, "live", { id:"live", project:"p", startedAt:"2020-01-01T00:00:00Z" });
    await f.kv.set(KV.summaries, "live", { sessionId:"live", summary:"ordinary stop" });
  }
  await f.add("live", "a", "b");
  await f.add("other", "c", "d");
  await f.kv.set(KV.graphControl, "yield:legacy", [await f.grant("live")]);
  for(const id of ["c","d"]) await f.kv.update(KV.observations("other"),id,[{type:"set",path:"importance",value:id==="c"?4:5}]);
  const evict = f.handlers.get("mem::evict")!;
  await f.kv.set(KV.config, "eviction", { maxObservationsPerProject: 3 });
  for(const dryRun of [true,false]) expect(await evict({dryRun})).toMatchObject({capEvictions:0});
  await f.kv.set(KV.config, "eviction", { maxObservationsPerProject: 1 });
  for(const dryRun of [true,false]) expect(await evict({dryRun})).toMatchObject({capEvictions:1});
  expect(await f.kv.list(KV.observations("live"))).toHaveLength(2);
  await f.kv.delete(KV.graphControl,"yield:legacy");
  expect(await evict({})).toMatchObject({capEvictions:2});
  expect(await f.kv.list(KV.observations("other"))).toMatchObject([{id:"d"}]);
});

it("R7 does not delete an extra record after a lost cap deletion acknowledgement", async () => {
  const f = await setup(provider());
  registerEvictFunction(f.sdk as never, f.kv);
  await f.add("live", "a", "b", "c");
  await f.kv.set(KV.config, "eviction", { maxObservationsPerProject: 2 });
  const del = f.kv.delete.bind(f.kv);
  vi.spyOn(f.kv, "delete").mockImplementation(async (scope, key) => {
    const value = await del(scope, key);
    if (scope === KV.observations("live") && key === "a") throw Error("lost reply");
    return value;
  });
  await f.handlers.get("mem::evict")!({});
  expect(await f.kv.list(KV.observations("live"))).toHaveLength(2);
});

it("R8 never substitutes a higher priority victim for a concurrently edited row", async () => {
  const f = await setup(provider());
  registerEvictFunction(f.sdk as never, f.kv);
  await f.add("live", "a", "b");
  const scope = KV.observations("live");
  await f.kv.update(scope, "b", [{ type: "set", path: "importance", value: 8 }]);
  await f.kv.set(KV.config, "eviction", { maxObservationsPerProject: 1 });
  let edited = false;
  f.state.intercept(async (fn, p) => {
    if (!edited && fn === "state::get" && p.scope === scope && p.key === "a") {
      edited = true;
      await f.kv.update(scope, "a", [{ type: "set", path: "title", value: "compressed" }]);
    }
  });
  const evict = f.handlers.get("mem::evict")!;
  expect(await evict({})).toMatchObject({ capEvictions: 0 });
  expect(edited).toBe(true);
  expect(await f.kv.get(scope, "a")).toMatchObject({ title: "compressed" });
  expect(await f.kv.get(scope, "b")).toMatchObject({ importance: 8 });
  expect(await evict({})).toMatchObject({ capEvictions: 1 });
  expect(await f.kv.list(scope)).toMatchObject([{ id: "b" }]);
});

it.each(["low", "cap"])("R8 preview matches the %s sweep after graph recovery drains", async reason => {
  const f = await recoveryFixture();
  if (reason === "cap") await f.kv.set(KV.config, "eviction", { maxObservationsPerProject: 1 });
  else await f.kv.update(KV.observations(f.id), "a", [
    { type: "set", path: "importance", value: 1 },
    { type: "set", path: "timestamp", value: "2020-01-01T00:00:00Z" },
  ]);
  expect(await f.evict()).toMatchObject({ staleSessions: 0 });
  const preview = () => f.handlers.get("mem::evict")!({ dryRun: true });
  expect(await preview()).toMatchObject({ staleSessions: 0, lowImportanceObs: 0, capEvictions: 0 });
  for (let i = 0; i < 4; i++) await f.resume();
  const expected = { staleSessions: 1, lowImportanceObs: Number(reason === "low"), capEvictions: Number(reason === "cap") };
  expect(await preview()).toMatchObject(expected);
  expect(await f.kv.list(KV.observations(f.id))).toHaveLength(2);
  expect(await f.evict()).toMatchObject(expected);
  expect(await f.kv.list(KV.observations(f.id))).toHaveLength(1);
});

it("protects queued recovery inputs from ordinary observation eviction", async () => {
  const f = await recoveryFixture();
  await f.kv.update(KV.observations(f.id), "a", [
    { type: "set", path: "importance", value: 1 },
    { type: "set", path: "timestamp", value: "2020-01-01T00:00:00Z" },
  ]);
  await f.kv.set(KV.config, "eviction", { maxObservationsPerProject: 1 });
  expect(await f.evict()).toMatchObject({ staleSessions: 0, lowImportanceObs: 0, capEvictions: 0 });
  expect(await f.kv.list(KV.observations(f.id))).toHaveLength(2);
});

it.each(["read", "prepare"])("isolates a recovery receipt %s failure to its session", async fail => {
  const f = await recoveryFixture();
  await f.grant(f.id);
  await f.kv.set(KV.sessions, "idle", { id: "idle", project: "p", startedAt: "2020-01-01T00:00:00Z" });
  const get = f.kv.get.bind(f.kv), set = f.kv.set.bind(f.kv);
  if (fail === "read") {
    vi.spyOn(f.kv, "get").mockImplementation(async (...args) => {
      if (args[0] === KV.graphControl && args[1].startsWith("evict:")) throw Error("receipt unavailable");
      return get(...args);
    });
  } else {
    vi.spyOn(f.kv, "set").mockImplementation(async (...args) => {
      if (args[0] === KV.graphControl && args[1].startsWith("evict:")) throw Error("receipt unavailable");
      return set(...args);
    });
  }
  expect(await f.evict()).toMatchObject({ staleSessions: 1 });
  expect(await f.live()).not.toBeNull();
  expect(await f.kv.get(KV.sessions, "idle")).toBeNull();
});

it("wakes deferred work even when a repeated session stop has an unchanged summary", async () => {
  const fn = vi.fn().mockRejectedValueOnce(deferred).mockResolvedValue(answer);
  const f = await setup(provider(fn));
  await f.add("s", "a");
  await f.run("s");
  registerEventTriggers(f.sdk as never, f.kv);
  f.handlers.set("mem::summarize", async () => ({ unchanged: true }));
  await f.handlers.get("event::session::stopped")!({ sessionId: "s" });
  await vi.advanceTimersByTimeAsync(0);
  expect(fn).toHaveBeenCalledTimes(2);
});

it("rotates a waiting session if a second refusal applies only to its request", async () => {
  const fn = vi
    .fn()
    .mockRejectedValueOnce(deferred)
    .mockRejectedValueOnce(deferred)
    .mockResolvedValue(answer);
  const f = await setup(provider(fn));
  for (const s of ["a", "b"]) {
    await f.add(s, s);
    await f.run(s);
  }
  await f.resume();
  await f.resume();
  expect((await f.coverage("b"))?.observations.b?.llm).toBe(true);
  expect(await f.coverage("a")).toBeNull();
});
it("leaves non-graph fallback enabled on a shared provider", async () => {
  const first = provider(vi.fn().mockRejectedValue(deferred)),
    second = provider();
  const model = new ResilientProvider(new FallbackChainProvider([first, second]));
  const f = await setup(model);
  await f.add("s", "a");
  await f.run("s");
  expect(await model.compress("not graph", "text")).toBe(answer);
  expect(second.compress).toHaveBeenCalledTimes(1);
});
it("resumes a durable queue after a failed checkpoint without republishing coverage", async () => {
  const fn = vi.fn().mockRejectedValueOnce(deferred).mockResolvedValue(answer);
  const f = await setup(provider(fn));
  await f.add("s", "a");
  await f.run("s");
  const remove = f.kv.delete.bind(f.kv);
  const error = vi.spyOn(f.kv, "delete").mockImplementation(async (s, k) => {
    if (s === KV.graphControl && k.startsWith("yield:")) throw Error("lost checkpoint");
    return remove(s, k);
  });
  await expect(f.resume()).rejects.toThrow("lost checkpoint");
  error.mockRestore();
  await f.resume();
  expect(fn).toHaveBeenCalledTimes(2);
});

it("paces real failures and lets a healthy waiter proceed first", async () => {
  const fn = vi
    .fn()
    .mockRejectedValueOnce(deferred)
    .mockRejectedValueOnce(Error("network"))
    .mockResolvedValue(answer);
  const f = await setup(provider(fn));
  await f.add("s", "a", "b");
  await f.run("s");
  await f.resume();
  await vi.advanceTimersByTimeAsync(100);
  expect(fn).toHaveBeenCalledTimes(2);
  expect((await f.coverage("s"))?.observations.a?.failures).toBe(1);
  await f.add("next", "c");
  await f.run("next");
  await vi.advanceTimersByTimeAsync(10);
  expect((await f.coverage("next"))?.observations.c?.llm).toBe(true);
  expect(fn).toHaveBeenCalledTimes(3);
  await vi.advanceTimersByTimeAsync(5100);
  expect((await f.coverage("s"))?.observations.a?.llm).toBe(true);
});

it("keeps zero-progress storage failures across restart without spinning", async () => {
  const { kv } = createGraphIndexState();
  const ok = {
    success: true,
    batches: 0,
    failedBatches: 0,
    remaining: 1,
    llm: false,
    nodesAdded: 0,
    edgesAdded: 0,
  };
  const run = vi
    .fn()
    .mockResolvedValueOnce({ ...ok, deferred: true })
    .mockResolvedValueOnce({ ...ok, success: false, error: "temporary" })
    .mockResolvedValue({ ...ok, remaining: 0 });
  const q = graphResumeQueue(kv, true, run);
  await q.dispatch({ sessionId: "s", batchSize: 1 });
  await q.dispatch();
  q.stop();
  const restarted = graphResumeQueue(kv, true, run);
  stops.push(restarted.stop);
  await vi.advanceTimersByTimeAsync(200);
  expect(run).toHaveBeenCalledTimes(2);
  await vi.advanceTimersByTimeAsync(5000);
  expect(run).toHaveBeenCalledTimes(3);
});

it("keeps a refused last batch until the circuit opens for requests again", async () => {
  const fn = vi
    .fn()
    .mockRejectedValueOnce(deferred)
    .mockRejectedValueOnce(Error("circuit_breaker_open"))
    .mockResolvedValue(answer);
  const f = await setup(provider(fn));
  await f.add("s", "a");
  await f.run("s");
  await f.resume();
  await vi.advanceTimersByTimeAsync(5100);
  expect((await f.coverage("s"))?.observations.a?.llm).toBe(true);
});

it.each([true, false])(
  "shares the head grant between named and generic wakes (named first %s)",
  async (named) => {
    const fn = vi.fn().mockRejectedValueOnce(deferred).mockResolvedValue(answer);
    const f = await setup(provider(fn));
    await f.add("s", "a", "b");
    await f.run("s");
    const direct = () => f.run("s");
    const pair = named ? [direct(), f.resume()] : [f.resume(), direct()];
    const [one, two] = await Promise.all(pair);
    expect(fn).toHaveBeenCalledTimes(2);
    expect(two).toEqual(one);
    expect((await f.coverage("s"))?.observations.b).toBeUndefined();
  },
);

it("build makes progress when the oldest waiter sorts after its first session", async () => {
  const fn = vi.fn().mockRejectedValueOnce(deferred).mockResolvedValue(answer);
  const f = await setup(provider(fn));
  await f.add("z", "z1", "z2");
  await f.add("a", "a1");
  await f.run("z");
  const build = f.handlers.get("mem::graph-build")!;
  const first = await build({});
  expect(first.batches).toBeGreaterThan(0);
  expect(fn.mock.calls[1]?.[1]).toContain("recordz1");
  if (first.truncated) await build({ cursor: first.cursor });
  expect((await f.coverage("z"))?.observations.z2?.llm).toBe(true);
  expect((await f.coverage("a"))?.observations.a1?.llm).toBe(true);
  expect(fn).toHaveBeenCalledTimes(4);
});

it.each([{ cause: deferred }, { body: { error: deferred } }])(
  "recognizes a wrapped provider refusal %j",
  async (error) => {
    const f = await setup(provider(vi.fn().mockRejectedValue(error)));
    await f.add("s", "a");
    expect(await f.run("s")).toMatchObject({ deferred: true, failedBatches: 0 });
    expect(await f.coverage("s")).toBeNull();
  },
);
it("bounds traversal and ignores cycles, text and arbitrary model output", () => {
  const cycle: any = { body: { error: deferred } };
  cycle.cause = cycle;
  expect(foregroundDeferred(cycle)).toBe(true);
  delete cycle.body;
  expect(foregroundDeferred(cycle)).toBe(false);
  let deep: unknown = deferred;
  for (let i = 0; i < 20; i++) deep = { cause: deep };
  expect(foregroundDeferred(deep)).toBe(false);
  expect(foregroundDeferred({ message: deferred.code, content: deferred })).toBe(false);
});
it("propagates OpenRouter deferral after a truncated first response", async () => {
  const fetch = vi.fn().mockResolvedValueOnce(Response.json({
    choices:[{finish_reason:"length",message:{content:"<entities>"}}],
  })).mockResolvedValueOnce(Response.json({error:deferred},{status:409}));
  vi.stubGlobal("fetch",fetch);
  const f = await setup(new OpenRouterProvider("fixture","fake",512,"https://openrouter.ai/api/v1"));
  await f.add("s","a");
  expect(await f.run("s")).toMatchObject({deferred:true,failedBatches:0});
  expect(fetch).toHaveBeenCalledTimes(2);
  expect(await f.coverage("s")).toBeNull();
});

it.each(["slow","deferred","slow end","abort"])("preserves graph transport retries under a %s 503 body",async kind=>{
  const abort = new AbortController();
  const cancel = vi.fn();
  let stream!: ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({start(controller){stream=controller},cancel});
  const response = new Response(body,{status:503,headers:{"Content-Type":"application/json","Retry-After":"0"}});
  const fetch = vi.fn().mockResolvedValueOnce(response).mockResolvedValueOnce(new Response("ok"));
  vi.stubGlobal("fetch",fetch);
  let done = false;
  const result = withGraphYield(() => fetchWithTimeout("https://fixture.invalid",{signal:abort.signal},250))
    .then(r=>r.status, err=>err.code ?? err.message).finally(()=>{done=true});
  await vi.advanceTimersByTimeAsync(1);
  if (kind === "abort") abort.abort(Error("caller stopped"));
  if (kind === "deferred" || kind==="slow end") {
    stream.enqueue(new TextEncoder().encode(JSON.stringify({error:deferred})));
    if (kind==="deferred") stream.close();
  }
  await vi.advanceTimersByTimeAsync(199);
  const onTime=done;
  if (!done) {
    try { stream.close(); } catch { /* cancellation already disposed the read */ }
    await vi.advanceTimersByTimeAsync(100);
  }
  expect.soft(onTime).toBe(true);
  expect.soft(await result).toBe(kind==="slow" ? 200 : kind==="abort" ? "caller stopped" : "foreground_deferred");
  expect.soft(fetch).toHaveBeenCalledTimes(kind==="slow"?2:1);
  if (kind!=="deferred") expect(cancel).toHaveBeenCalledOnce();
});

it("recognizes mixed-case JSON on HTTP errors", async () => {
  vi.stubEnv("OPENAI_API_KEY", "local-fixture-test-only-123456789");
  vi.stubGlobal(
    "fetch",
    vi.fn(async () =>
      Response.json(
        { error: deferred },
        {
          status: 409,
          headers: { "content-type": "APPLICATION/JSON; charset=UTF-8" },
        },
      ),
    ),
  );
  const f = await setup(providers.createProvider({ provider: "openai", model: "fake", maxTokens: 100 }));
  await f.add("s", "a");
  expect((await f.run("s")).deferred).toBe(true);
});

it.each(["openai", "agent-sdk"])(
  "graph route leaves the primary %s notice available exactly once",
  async (route) => {
    vi.resetModules();
    vi.stubEnv("AGENTMEMORY_GRAPH_PROVIDER", route);
    vi.stubEnv("AGENTMEMORY_LLM_PROVIDER", route);
    vi.stubEnv("AGENTMEMORY_ALLOW_AGENT_SDK", "true");
    vi.stubEnv("AGENTMEMORY_SUPPRESS_COST_WARNING", "0");
    vi.stubEnv("OPENAI_MODEL", "gpt-4o");
    vi.stubEnv("OPENAI_API_KEY", "local-fixture-test-only-123456789");
    const { graphProviderConfig, loadConfig } = await import("../src/config.js");
    const notice = vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    try {
      expect(graphProviderConfig()?.provider).toBe(route);
      expect(notice).not.toHaveBeenCalled();
      loadConfig();
      loadConfig();
      expect(
        notice.mock.calls.filter(([line]) => /premium tier|agent-sdk fallback/.test(String(line))),
      ).toHaveLength(1);
    } finally {
      notice.mockRestore();
    }
  },
);

it("does not initialize or call a dedicated provider with extraction off", async () => {
  vi.stubEnv("GRAPH_EXTRACTION_ENABLED", "false");
  vi.stubEnv("AGENTMEMORY_GRAPH_PROVIDER", "openai");
  vi.stubEnv("OPENAI_API_KEY", "local-fixture-test-only-123456789");
  const base = provider(),
    make = vi.fn(() => provider());
  const f = await setup(select(base, make));
  await f.add("s", "a");
  await f.run("s");
  expect(make).not.toHaveBeenCalled();
  expect(base.compress).not.toHaveBeenCalled();
});

it.each(["reuse", "reset"])("keeps the replacement grant awake across %s during provider work", async change => {
  const entered = gate(), finish = gate();
  const fn = vi.fn().mockImplementationOnce(async () => {
    entered.release();
    await finish.ready;
    return answer;
  }).mockResolvedValue(answer);
  const f = await setup(provider(fn));
  await f.add("s", "prior");
  const running = f.run("s");
  await entered.ready;
  try {
    if (change === "reset") await f.handlers.get("mem::graph-reset")!({});
    else await f.kv.delete(KV.sessions, "s");
    await f.kv.delete(KV.observations("s"), "prior");
    await f.add("s", "replacement");
    await f.handlers.get("mem::graph-extract")!({ sessionId: "s", enqueue: true });
    // Reuse fires the new timer while the retired owner is running.
    // Reset lets the old completion run first, before the timer fires.
    if (change === "reuse") await vi.advanceTimersByTimeAsync(0);
  } finally {
    finish.release();
  }
  await running;
  await vi.advanceTimersByTimeAsync(20);
  expect((await f.coverage("s"))?.observations.replacement?.llm).toBe(true);
  expect(fn).toHaveBeenCalledTimes(2);
});

it("paces automatic retries separately for two foreground deferrals", async () => {
  const { kv } = createGraphIndexState();
  const calls: string[] = [];
  const run = vi.fn(async (_state, entry) => {
    calls.push(entry.sessionId);
    return { ...completed, batches: 0, remaining: 1, deferred: true };
  });
  const q = graphResumeQueue(kv, true, run);
  stops.push(q.stop);
  await kv.set(KV.graphControl, queueKey, [waiting("a"), waiting("b")]);
  await q.dispatch();
  await vi.advanceTimersByTimeAsync(4999);
  expect(calls).toEqual(["a", "b"]);
  await vi.advanceTimersByTimeAsync(11);
  expect(calls).toEqual(["a", "b", "a", "b"]);
});

it("a different session stopping wakes the oldest waiter within 10ms", async () => {
  const fn = vi.fn().mockRejectedValueOnce(deferred).mockResolvedValue(answer);
  const f = await setup(provider(fn));
  await f.add("S1", "a");
  await f.add("S2", "b");
  await f.run("S1");
  registerEventTriggers(f.sdk as never, f.kv);
  f.handlers.set("mem::summarize", async () => ({ unchanged: false }));
  await f.handlers.get("event::session::stopped")!({ sessionId: "S2", skipConsolidation: true });
  await vi.advanceTimersByTimeAsync(10);
  expect(fn.mock.calls[1]?.[1]).toContain("recorda");
  await vi.advanceTimersByTimeAsync(10);
  expect((await f.coverage("S2"))?.observations.b?.llm).toBe(true);
});

it("holds the third failure for one hour and lets a build visit fresh sessions", async () => {
  const fn = vi
    .fn()
    .mockRejectedValueOnce(deferred)
    .mockRejectedValueOnce(Error("network"))
    .mockRejectedValueOnce(Error("network"))
    .mockRejectedValueOnce(Error("network"))
    .mockResolvedValue(answer);
  const f = await setup(provider(fn));
  await f.add("a", "first");
  await f.run("a");
  await f.resume();
  await vi.advanceTimersByTimeAsync(10000);
  expect((await f.coverage("a"))?.observations.first?.failures).toBe(3);
  await vi.advanceTimersByTimeAsync(5000);
  await f.add("b", "second");
  await f.handlers.get("mem::graph-build")!({});
  expect((await f.coverage("b"))?.observations.second?.llm).toBe(true);
  await vi.advanceTimersByTimeAsync(GRAPH_LLM_RETRY_MS - 5001);
  expect(fn).toHaveBeenCalledTimes(5);
  await vi.advanceTimersByTimeAsync(1);
  expect((await f.coverage("a"))?.observations.first?.llm).toBe(true);
});

it("reports a coverage error even when a stop requested another turn", async () => {
  const entered = gate(), finish = gate();
  const f = await setup(provider(vi.fn(async () => {
    entered.release();
    await finish.ready;
    return answer;
  })));
  await f.add("s", "a");
  f.state.intercept(async (fn, p) => {
    if (fn === "state::set" && p.scope === KV.graphCoverage) throw Error("coverage unavailable");
  });
  const build = f.handlers.get("mem::graph-build")!({});
  await entered.ready;
  const stop = f.run("s");
  try {
    await vi.advanceTimersByTimeAsync(0);
  } finally {
    finish.release();
  }
  const [result] = await Promise.all([build, stop]);
  expect(result).toMatchObject({ success: false, error: "coverage unavailable", queued: true, truncated: true });
});

it.each([answer, '<entities><entity name="Retired" type="concept"/></entities>'])(
  "discards an in-flight answer after the session ID is reused (%s)", async response => {
    const entered = gate(), finish = gate();
    const fn = vi.fn().mockImplementationOnce(async () => {
      entered.release();
      await finish.ready;
      return response;
    }).mockResolvedValue(answer);
    const f = await setup(provider(fn));
    await f.add("s", "prior", "unused");
    const running = f.run("s");
    await entered.ready;
    try {
      await f.kv.delete(KV.sessions, "s");
      for (const id of ["prior", "unused"]) await f.kv.delete(KV.observations("s"), id);
      await f.add("s", "live");
    } finally {
      finish.release();
    }
    expect(await running).toMatchObject({ success: true, nodesAdded: 0, remaining: 0 });
    expect(await f.coverage("s")).toBeNull();
    expect(await f.kv.listKeys(KV.graphNodes)).toEqual([]);
    expect(fn).toHaveBeenCalledOnce();
    await f.run("s");
    expect((await f.coverage("s"))?.observations.live?.llm).toBe(true);
  },
);

it.each(["timer", "explicit"])("binds a stored grant to the original session after ID reuse (%s)", async wake => {
  const fn = vi.fn().mockRejectedValueOnce(deferred).mockResolvedValue(answer);
  const f = await setup(provider(fn));
  await f.add("s", "before");
  await f.run("s");
  stops.pop()!();
  await f.kv.delete(KV.observations("s"), "before");
  await f.kv.delete(KV.graphCoverage, "s");
  await f.kv.delete(KV.sessions, "s");
  const restarted = await setup(provider(fn), f.state);
  await restarted.add("s", "after");
  if (wake === "timer") {
    await vi.advanceTimersByTimeAsync(5000);
    expect(fn).toHaveBeenCalledOnce();
    expect(await restarted.coverage("s")).toBeNull();
  }
  await restarted.run("s");
  expect(fn).toHaveBeenCalledTimes(2);
  expect(fn.mock.calls[1]?.[1]).toContain("recordafter");
  expect((await restarted.coverage("s"))?.observations.after?.llm).toBe(true);
});

it.each(["stop", "build"])("extracts fresh work while one observation is cooling (%s)", async wake => {
  const fn = vi.fn().mockRejectedValueOnce(deferred)
    .mockRejectedValueOnce(Error("retry")).mockRejectedValueOnce(Error("retry"))
    .mockRejectedValueOnce(Error("retry")).mockResolvedValue(answer);
  const f = await setup(provider(fn));
  await f.add("s", "old");
  await f.run("s");
  await f.resume();
  await vi.advanceTimersByTimeAsync(15000);
  await f.add("s", "fresh");
  const outcome = wake === "stop" ? await f.run("s") : await f.handlers.get("mem::graph-build")!({});
  expect(outcome).toMatchObject({queued:true, batches:1});
  if (wake === "build") {
    expect(outcome).toMatchObject({remainingSessions:1,truncated:true,llm:false});
    expect(outcome.cursor).toBeUndefined();
  }
  expect((await f.coverage("s"))?.observations.fresh?.llm).toBe(true);
  expect(fn.mock.calls[4]?.[1]).not.toContain("recordold");
  await vi.advanceTimersByTimeAsync(GRAPH_LLM_RETRY_MS - 5001);
  expect(fn).toHaveBeenCalledTimes(5);
  await vi.advanceTimersByTimeAsync(1);
  expect((await f.coverage("s"))?.observations.old?.llm).toBe(true);
});

it("persists the first grant before provider deferral even if its rotation fails", async () => {
  const fn = vi.fn().mockRejectedValueOnce(deferred).mockResolvedValue(answer);
  const f = await setup(provider(fn));
  await f.add("s", "a");
  f.state.intercept(async (id, p) => {
    if (id === "state::set" && p.key === queueKey && fn.mock.calls.length) throw Error("lost rotation");
  });
  await expect(f.run("s")).rejects.toThrow("lost rotation");
  stops.pop()!();
  f.state.intercept();
  const restarted = await setup(provider(fn), f.state);
  await vi.advanceTimersByTimeAsync(5000);
  expect((await restarted.coverage("s"))?.observations.a?.llm).toBe(true);
});

it.each([true, false])("acknowledges a stop only after durable admission (unchanged %s)", async unchanged => {
  const fn = vi.fn().mockRejectedValueOnce(deferred).mockResolvedValue(answer);
  const f = await setup(provider(fn));
  await f.add("s", "a");
  registerEventTriggers(f.sdk as never, f.kv);
  f.handlers.set("mem::summarize", async () => ({ unchanged }));
  let attempts = 0;
  f.state.intercept(async (id, p) => {
    if (id === "state::set" && p.key === queueKey && !attempts++) throw Error("admission interrupted");
  });
  await f.handlers.get("event::session::stopped")!({ sessionId: "s", skipConsolidation: true });
  expect(await f.kv.get(KV.graphControl, queueKey)).toMatchObject([{ sessionId: "s" }]);
  expect(fn).not.toHaveBeenCalled();
  stops.pop()!();
  f.state.intercept();
  const restarted = await setup(provider(fn), f.state);
  await vi.advanceTimersByTimeAsync(10000);
  expect((await restarted.coverage("s"))?.observations.a?.llm).toBe(true);
});

it("keeps a build cursor before a different waiter that yields again", async () => {
  const f = await setup(provider(vi.fn().mockRejectedValue(deferred)));
  await f.add("z", "last");
  await f.add("a", "first");
  await f.run("z");
  expect(await f.handlers.get("mem::graph-build")!({})).toMatchObject({
    deferred: true,
    batches: 0,
    truncated: true,
    remainingSessions: 2,
  });
  expect(await f.coverage("z")).toBeNull();
  expect(await f.coverage("a")).toBeNull();
});
