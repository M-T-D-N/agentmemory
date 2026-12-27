import { expect, it } from "vitest";
import { createGraphIndexState } from "./helpers/graph-index-state.js";
import { registerRememberFunction } from "../src/functions/remember.js";
import { registerLessonsFunctions } from "../src/functions/lessons.js";
import { registerVerifyFunction } from "../src/functions/verify.js";
import { captureEventScope } from "../src/capture/event-record.js";
import { indexObservationSession } from "../src/state/obs-index.js";
import { KV } from "../src/state/schema.js";

const address = { sessionId: "s", observationId: "o" };
const input = { project: "A", content: "keep this evidence", verifySources: true, observationRefs: [address] };
const key = "cap_" + "1".repeat(40);
async function fixture() {
  const { kv, calls, store } = createGraphIndexState();
  const handlers = new Map<string, (payload: unknown) => Promise<any>>();
  const sdk = { registerFunction: (id: string, fn: (payload: unknown) => Promise<any>) => handlers.set(id, fn) };
  registerRememberFunction(sdk as never, kv);
  registerLessonsFunctions(sdk as never, kv);
  registerVerifyFunction(sdk as never, kv);
  for (const [id, project] of [["s", "A"], ["other", "B"]]) {
    await kv.set(KV.sessions, id, { id, project });
    await kv.set(KV.observations(id), "o", { id: "o", sessionId: id, title: project, captureKey: id === "s" ? key : undefined });
  }
  const call = (name: string, data: unknown) => handlers.get("mem::" + name)!(data);
  return { kv, store, calls, call };
}

for (const name of ["remember", "lesson-save"]) {
  it.each(["absent", "other", "deleted", "marker", "mismatch", "empty", "malformed"])(
    "rejects %s evidence before any write in " + name, async scenario => {
      const { kv, store, calls, call } = await fixture();
      const ref = { ...address };
      if (scenario === "absent") ref.observationId = "missing";
      if (scenario === "other") ref.sessionId = "other";
      if (scenario === "deleted") store.get(KV.observations("s"))!.delete("o");
      if (scenario === "marker") await kv.set(captureEventScope(key), key, { state: "deleted" });
      if (scenario === "mismatch") await kv.set(KV.observations("s"), "o", { id: "o", sessionId: "other" });
      if (scenario === "malformed") ref.sessionId = " s ";
      calls.length = 0;
      expect(await call(name, { ...input, observationRefs: scenario === "empty" ? [] : [ref] })).toMatchObject({success:false});
      expect(calls.filter(c => ["state::set","state::delete","state::update"].includes(c.id))).toEqual([]);
    });
}

it("binds verification to the saved address even if the same id exists elsewhere", async () => {
  const { call, store } = await fixture();
  const { memory } = await call("remember", input);
  expect(memory.observationRefs).toEqual([address]);
  expect(memory.sourceObservationIds).toEqual(["o"]);
  expect((await call("verify", { id: memory.id })).citations).toHaveLength(1);
  store.get(KV.observations("s"))!.delete("o");
  expect((await call("verify", { id: memory.id })).citations).toEqual([]);
});

it("accepts indexed ids only when the resolved project and explicit addresses agree", async () => {
  const { kv, call } = await fixture();
  const ids = { ...input, observationRefs: undefined, sourceObservationIds: ["o"] };
  await indexObservationSession(kv, "o", "other");
  expect((await call("remember", ids)).success).toBe(false);
  await indexObservationSession(kv, "o", "s");
  expect((await call("remember", { ...input, sourceObservationIds:["wrong"] })).success).toBe(false);
  expect((await call("remember", ids)).memory.observationRefs).toEqual([address]);
});

it("keeps legacy lesson ids opaque and stores verified addresses on resave", async () => {
  const { call } = await fixture();
  const args = { content: "a lesson", project: "A", sourceIds: ["mem_any","session-any"] };
  expect((await call("lesson-save", args)).lesson.sourceIds).toEqual(args.sourceIds);
  const result = await call("lesson-save", { ...input, ...args });
  expect(result.lesson.sourceIds).toEqual(args.sourceIds);
  expect(result.lesson.observationRefs).toEqual([address]);
  expect((await call("lesson-save", { ...input, ...args })).action).toBe("unchanged");
});

it("takes the consolidation publication lock before reading a locked session", async () => {
  const { isKeyedLockHeld } = await import("../src/state/keyed-mutex.js");
  const { kv, call } = await fixture();
  const read = kv.get.bind(kv);
  const ownership: boolean[] = [];
  kv.get = async <T>(scope: string, key: string) => {
    if (scope === KV.sessions && key === "s" && isKeyedLockHeld("obs:s")) {
      ownership.push(isKeyedLockHeld("mem:remember"));
    }
    return read<T>(scope, key);
  };
  expect(await call("remember", input)).toMatchObject({ success: true });
  expect(ownership).toContain(true);
  expect(ownership).not.toContain(false);
});

it.each([true, false])("updates verification without strengthening the same source IDs (deleted: %s)", async deleted => {
  const { call, kv } = await fixture();
  const args = { content: input.content, project: input.project, sourceIds: ["o"] };
  const { lesson } = await call("lesson-save", args);
  if (deleted) await call("lesson-delete", { lessonId: lesson.id });
  const result = await call("lesson-save", { ...args, ...input });
  if (deleted) {
    expect(result).toMatchObject({ action: "unchanged", deleted: true });
    expect(await kv.get(KV.lessons, lesson.id)).toMatchObject({ deleted: true });
  } else {
    expect(result).toMatchObject({ action: "updated", lesson: {
      observationRefs: [address], confidence: lesson.confidence, reinforcements: 0,
    } });
    expect(await kv.get(KV.lessons, lesson.id)).toMatchObject({ observationRefs: [address] });
    expect((await call("lesson-save", { ...args, ...input })).action).toBe("unchanged");
  }
});

it.each([false,true])("recognizes new verified evidence despite an existing label (deleted: %s)",async deleted=>{
  const {call,kv}=await fixture();
  const args = {...input,sourceIds:["known"]};
  const {lesson}=await call("lesson-save",args);
  if (deleted) await call("lesson-delete",{lessonId:lesson.id});
  await kv.set(KV.observations("s"),"new",{id:"new",sessionId:"s",title:"new"});
  const next = {...args,observationRefs:[{sessionId:"s",observationId:"new"}]};
  const result=await call("lesson-save",next);
  expect(result.action).toBe(deleted ? "created" : "strengthened");
  expect(result.lesson.observationRefs).toContainEqual(next.observationRefs[0]);
  expect((await call("lesson-save",next)).action).toBe("unchanged");
});

it.each(["external observation","x".repeat(201)])("accepts a verified imported ID but rejects it as an explicit label (%s)",async observationId=>{
  const {kv,call}=await fixture();
  await kv.set(KV.observations("s"),observationId,{id:observationId,sessionId:"s",title:"imported"});
  const request={...input,observationRefs:[{sessionId:"s",observationId}]};
  expect(await call("lesson-save",{...request,sourceIds:[observationId]})).toMatchObject({success:false});
  expect(await call("lesson-save",request)).toMatchObject({success:true,lesson:{sourceIds:[observationId]}});
  expect(await call("lesson-save",request)).toMatchObject({action:"unchanged"});
});

it("distinguishes an auto-derived observation ID from a later explicit session link",async()=>{
  const {kv,call}=await fixture();
  await kv.set(KV.observations("s"),"ses_A",{id:"ses_A",sessionId:"s",title:"imported"});
  const request={...input,observationRefs:[{sessionId:"s",observationId:"ses_A"}]};
  const first=await call("lesson-save",request);
  expect(first.lesson).toMatchObject({sourceIds:["ses_A"],derivedObservationIds:["ses_A"]});
  const linked=await call("lesson-save",{...request,sourceIds:["ses_A"]});
  expect(linked.lesson.derivedObservationIds ?? []).toEqual([]);
  expect((await call("lesson-save",request)).action).toBe("unchanged");
});

it("links observation-only lessons at creation and on additional evidence", async () => {
  const {call,kv}=await fixture();
  const {lesson}=await call("lesson-save",input);
  expect(lesson.sourceIds).toEqual(["o"]);
  await kv.set(KV.observations("s"),"new",{id:"new",sessionId:"s",title:"new"});
  const next = {...input,observationRefs:[{sessionId:"s",observationId:"new"}]};
  expect(await call("lesson-save",next)).toMatchObject({action:"strengthened",lesson:{sourceIds:["o","new"]}});
  expect((await call("lesson-save",next)).action).toBe("unchanged");
});

it("links a previously verified observation on a sourced resave without crediting it again", async () => {
  const { call, kv } = await fixture();
  const { lesson } = await call("lesson-save", input);
  // Legacy verified saves had no visible source labels.
  await kv.set(KV.lessons,lesson.id,{...lesson,sourceIds:[]});
  const request = { ...input, sourceIds: [address.observationId] };
  expect(await call("lesson-save", request)).toMatchObject({action:"updated"});
  expect(await kv.get(KV.lessons,lesson.id)).toMatchObject({
    sourceIds: ["o"], observationRefs: [address], reinforcements: 0, confidence: lesson.confidence,
  });
  expect(await call("lesson-save", request)).toMatchObject({action:"unchanged"});
});

it.each([true, false])("recognizes a verified retry after its label ages out (deleted: %s)", async deleted => {
  const { call, kv } = await fixture();
  const request = { ...input, sourceIds: [address.observationId] };
  const { lesson } = await call("lesson-save", request);
  const { lesson: filled } = await call("lesson-save", {
    content: input.content, project: input.project, sourceIds: Array.from({length: 50}, (_, i) => "label-" + i),
  });
  expect(filled.sourceIds).not.toContain(address.observationId);
  expect(filled.observationRefs).toEqual([address]);
  if (deleted) await call("lesson-delete", { lessonId: lesson.id });
  const before = await kv.get(KV.lessons, lesson.id);
  if (deleted) {
    expect(await call("lesson-save", request)).toMatchObject({action:"unchanged"});
    expect(await kv.get(KV.lessons, lesson.id)).toEqual(before);
  } else {
    expect(await call("lesson-save", request)).toMatchObject({action:"updated"});
    expect(await kv.get(KV.lessons, lesson.id)).toMatchObject({
      sourceIds: [...filled.sourceIds.slice(1), "o"], confidence: filled.confidence,
      reinforcements: filled.reinforcements, observationRefs: [address],
    });
    expect(await call("lesson-save", request)).toMatchObject({action:"unchanged"});
  }
});

it("does not strengthen or revive a lesson on an observation-only retry", async () => {
  const { call } = await fixture();
  const { lesson } = await call("lesson-save", input);
  const retry = await call("lesson-save", input);
  expect(retry.action).toBe("unchanged");
  await call("lesson-delete", { lessonId: lesson.id });
  expect(await call("lesson-save", input)).toMatchObject({ action: "unchanged", deleted: true });
});

it("keeps unverified memory ids opt-in compatible", async () => {
  const { call } = await fixture();
  expect((await call("remember", {content:"legacy",sourceObservationIds:["opaque"]})).memory.sourceObservationIds).toEqual(["opaque"]);
});

import { registerMcpEndpoints } from "../src/mcp/server.js";
import { guardForget } from "../src/state/graph-edit-barrier.js";

it.each(["remember","lesson-save"])("refuses verified %s during an active deletion",async name=>{
  const {kv,calls,call}=await fixture();
  let release!:()=>void;
  const gate=new Promise<void>(r=>release=r);
  const pending=guardForget(kv,async()=>gate)(null);
  calls.length=0;
  try{
    expect(await call(name,input)).toMatchObject({success:false});
    expect(calls.some(c=>c.id==="state::set")).toBe(false);
  }finally{release();await pending;}
});
it.each(["memory_save","memory_lesson_save"])("signals an unavailable citation in MCP %s",async name=>{
  const {kv,call}=await fixture();
  const map=new Map();
  registerMcpEndpoints({registerFunction:(n:string,f:unknown)=>map.set(n,f),registerTrigger(){},
    trigger:({function_id,payload}:any)=>call(function_id.slice(5),payload)} as never,kv);
  const r=await map.get("mcp::tools::call")({headers:{},body:{name,arguments:{...input,project:"other-project"}}});
  expect(JSON.parse(r.body.content[0].text)).toMatchObject({success:false});
  expect(r.body.isError).toBe(true);
});
