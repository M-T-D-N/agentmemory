import { it, expect } from "vitest";
import { createServer } from "node:http";
import { spawn } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { once } from "node:events";

it("requires both flags and never retries an empty or failed lookup globally", async () => {
  const home = await mkdtemp(join(tmpdir(), "recall-filter-"));
  const requests: any[] = [];
  let payload: object = {turn_id:"t"}, followed = 0;
  let status = 503,
    context = "";
  let contract = false;
  const receipts:string[]=[];
  const server = createServer(async (req, res) => {
    let data = "";
    for await (const chunk of req) data += chunk;
    if (req.url === "/agentmemory/search") {
      const body=JSON.parse(data);
      if (body.recallCapabilities) {
        res.end(JSON.stringify(contract ? {recallContract:1} : {}));
        return;
      }
      if (body.ackPrompt) {
        receipts.push(body.ackPrompt);
        res.end(JSON.stringify({acknowledged:true}));
        return;
      }
      requests.push(JSON.parse(data));
      if (status===307) { res.writeHead(307,{Location:"/redirect"}); res.end(); return; }
      res.writeHead(status, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ context, deliveryId: "receipt" }));
      return;
    }
    if(req.url==="/redirect") followed++;
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ success: true, status: "completed" }));
  });
  try {
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    const url = "http://127.0.0.1:" + (server.address() as any).port;
    async function run(inject: boolean, recall: boolean) {
      const child = spawn(process.execPath, ["plugin/scripts/prompt-submit.mjs"], {
        env: {
          ...process.env,
          HOME: home,
          AGENTMEMORY_HOME: home,
          AGENTMEMORY_CREDENTIAL_MODE: "explicit",
          AGENTMEMORY_SECRET: "",
          AGENTMEMORY_URL: url,
          AGENTMEMORY_INJECT_CONTEXT: String(inject),
          AGENTMEMORY_PROMPT_RECALL: String(recall),
          AGENTMEMORY_PROJECT_NAME: "p",
          AGENTMEMORY_CODEX_TURNS: "true",
        },
        windowsHide: true,
      });
      let out = "",
        err = "";
      child.stdout.on("data", (v) => (out += v));
      child.stderr.on("data", (v) => (err += v));
      child.stdin.end(
        JSON.stringify({
          session_id: "s",
          ...payload,
          prompt: "midpointfixture",
          hook_event_name: "UserPromptSubmit",
        }),
      );
      expect((await once(child, "close"))[0]).toBe(0);
      return { out, err };
    }
    for (const [a, b] of [
      [false, false],
      [true, false],
      [false, true],
    ])
      expect((await run(a, b)).out).toBe("");
    expect(requests).toHaveLength(0);
    expect((await run(true,true)).err).toContain("recall unavailable");
    expect(requests).toHaveLength(0);
    contract=true;
    expect((await run(true, true)).err).toContain("recall unavailable");
    status = 200;
    const empty = await run(true, true);
    expect(empty.out).toBe("");
    expect(empty.err).not.toContain("unavailable");
    context = "latest original";
    expect(JSON.parse((await run(true, true)).out).hookSpecificOutput.additionalContext).toContain(context);
    expect(receipts).toEqual(["receipt"]);
    expect(requests).toHaveLength(3);
    for (const r of requests)
      expect(r).toMatchObject({
        project: "p",
        trackAccess: false,
        promptRecall: { sessionId: "s", turnId: "t" },
      });
    payload={client:"codex", eventId:"x"};
    expect((await run(true,true)).out).toBe("");
    expect(requests).toHaveLength(3);
    payload={eventId:"legacy-id"};
    expect.soft((await run(true,true)).out).toContain(context);
    expect.soft(requests.at(3)?.promptRecall.turnId).toMatch(/^ev/);
    payload={turn_id:"t2"}; status=307;
    expect((await run(true,true)).err).toContain("unavailable");
    expect(followed).toBe(0);
  } finally {
    server.close();
    await rm(home, { force: true, recursive: true });
  }
}, 30000);
