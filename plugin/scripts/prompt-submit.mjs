#!/usr/bin/env node
import { readFileSync, realpathSync } from "node:fs";
import { createHash } from "node:crypto";
import { homedir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { execSync } from "node:child_process";
import { captureObservation, isDrainChild, runDrainChild, withEventId } from "./_capture.mjs";
//#region src/secret-store.ts
function unquote(value) {
	const quote = value[0];
	if ((quote === "\"" || quote === "'") && value.length > 1) {
		const close = value.indexOf(quote, 1);
		if (close !== -1) return value.slice(1, close);
	}
	const hash = value.indexOf(" #");
	return hash === -1 ? value : value.slice(0, hash).trim();
}
function readEnvFile(path = process.env["AGENTMEMORY_ENV_FILE"]) {
	try {
		const content = readFileSync(path || join(homedir(), ".agentmemory", ".env"), "utf-8");
		return typeof content === "string" ? content : "";
	} catch {
		return "";
	}
}
function readEnvFileValue(name, content = readEnvFile()) {
	let found = "";
	for (const line of content.split("\n")) {
		const trimmed = line.trim();
		if (trimmed.startsWith("#")) continue;
		const eq = trimmed.indexOf("=");
		if (eq === -1) continue;
		if (trimmed.slice(0, eq).replace(/^export\s+/, "").trim() !== name) continue;
		found = unquote(trimmed.slice(eq + 1).trim());
	}
	return found;
}
//#endregion
//#region src/hooks/_endpoint.ts
function codexHookEnabled(name) {
	return (process.env[name] ?? readEnvFileValue(name)) === "true";
}
//#endregion
//#region src/functions/privacy.ts
const PRIVATE_TAG_TOKEN_RE = /<private(?=\s|>)|<\/private\s*>/gi;
function redactPrivateBlocks(input) {
	const tokens = new RegExp(PRIVATE_TAG_TOKEN_RE.source, PRIVATE_TAG_TOKEN_RE.flags);
	let out = "";
	let cursor = 0;
	let depth = 0;
	for (let match = tokens.exec(input); match; match = tokens.exec(input)) {
		const closing = match[0].startsWith("</");
		if (!closing) {
			const end = input.indexOf(">", tokens.lastIndex);
			if (end === -1) break;
			tokens.lastIndex = end + 1;
		}
		if (depth === 0) {
			if (closing) continue;
			out += input.slice(cursor, match.index);
			depth = 1;
		} else if (closing) {
			depth -= 1;
			if (depth === 0) {
				out += "[REDACTED]";
				cursor = match.index + match[0].length;
			}
		} else depth += 1;
	}
	if (depth > 0) return `${out}[REDACTED]`;
	return out + input.slice(cursor);
}
const JSON_CREDENTIAL_RE = /("(?:api[_-]?key|(?:access|refresh|auth)[_-]?token|client[_-]?secret|private[_-]?key|secret|token|password|credential|auth(?:orization)?)"\s*:\s*")(?:[^"\\]|\\.)*"/gi;
const SECRET_PATTERN_SOURCES = [
	/(?:api[_-]?key|secret|token|password|credential|auth)[\s]*[=:]\s*["']?[A-Za-z0-9_\-/.+]{20,}["']?/gi,
	/Bearer\s+[A-Za-z0-9._\-+/=]{20,}/gi,
	/(?<![\p{L}\p{N}\p{M}_])sk-proj-[A-Za-z0-9\-_]{20,}/gu,
	/(?<![\p{L}\p{N}\p{M}_])(?:sk|pk|rk|ak)-[A-Za-z0-9][A-Za-z0-9\-_]{19,}/gu,
	/(?<![\p{L}\p{N}\p{M}_])sk-ant-[A-Za-z0-9\-_]{20,}/gu,
	/gh[pus]_[A-Za-z0-9]{36,}/g,
	/github_pat_[A-Za-z0-9_]{22,}/g,
	/xoxb-[A-Za-z0-9\-]+/g,
	/AKIA[0-9A-Z]{16}/g,
	/AIza[A-Za-z0-9\-_]{35}/g,
	/eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}/g,
	/npm_[A-Za-z0-9]{36}/g,
	/glpat-[A-Za-z0-9\-_]{20,}/g,
	/dop_v1_[A-Za-z0-9]{64}/g
];
const PRIVATE_KEY_BLOCK_RE = /-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----|$)/g;
const URL_CREDENTIALS_RE = /(?<=\b[a-z][a-z0-9+.-]*:\/\/)[^\s/?#@:"'<>]*:[^\s/?#@"'<>]+@/gi;
function stripImportData(input) {
	return redactSecrets(redactPrivateBlocks(input), true);
}
function normalizeImportText(text) {
	return text.replace(/\r\n?/g, "\n").replace(/[\x00-\x08\x0b-\x1f\x7f-\x9f]/g, "").normalize("NFC");
}
function scrubImportText(text) {
	return stripImportData(normalizeImportText(text));
}
function scrubHookPrompt(text) {
	const tagged = redactSecrets(redactPrivateBlocks(normalizeImportText(text)), true, true);
	if (!tagged.includes("[REDACTED_SECRET")) return { prompt: tagged };
	let maskKinds = "";
	for (const marker of tagged.matchAll(/\[REDACTED_SECRET(?:\0([qbs]))?\]/g)) {
		if (maskKinds.length === 4096) break;
		maskKinds += marker[1] ?? "?";
	}
	return maskKinds ? {
		prompt: tagged.replace(/\0[qbs]/g, ""),
		maskKinds
	} : { prompt: tagged };
}
function redactSecrets(input, importing, classify = false) {
	let text = input;
	for (let pass = 0; pass < 4; pass++) {
		const clean = redactPass(text, importing, classify);
		if (clean === text) return clean;
		text = clean;
	}
	return "[REDACTED_SECRET]";
}
function redactPass(input, importing, classify) {
	const standard = classify ? "[REDACTED_SECRET\0s]" : "[REDACTED_SECRET]";
	let result = input.replace(new RegExp(PRIVATE_KEY_BLOCK_RE.source, PRIVATE_KEY_BLOCK_RE.flags), standard);
	result = result.replace(new RegExp(URL_CREDENTIALS_RE.source, URL_CREDENTIALS_RE.flags), standard + "@");
	result = result.replace(JSON_CREDENTIAL_RE, "$1" + standard + "\"");
	if (importing) result = result.replace(/\b([\w-]{1,64}[_-])?(?:password|passwd|api[_-]?key|token|secret|credential|auth(?:orization)?)[ \t]*[:=][ \t]*(?:"(?:[^"\\]|\\.)*(?:"|$)|'(?:[^'\\]|\\.)*(?:'|$)|(?:Bearer|Basic)\s+[^\s,;]+|[^\s,;]+)/gi, (_match, qualifier) => classify ? qualifier ? "[REDACTED_SECRET\0q]" : "[REDACTED_SECRET\0b]" : "[REDACTED_SECRET]").replace(/\b(?:Bearer|Basic)\s+[a-z0-9._~+\/=-]{8,}/gi, classify ? "[REDACTED_SECRET\0b]" : "[REDACTED_SECRET]");
	for (const source of SECRET_PATTERN_SOURCES) {
		const pattern = new RegExp(source.source, source.flags);
		result = result.replace(pattern, standard);
	}
	return result;
}
//#endregion
//#region src/capture/event-id.ts
const PROMPT_ID_FIELDS = ["prompt_id", "promptId"];
[
	"event_id",
	"eventId",
	"tool_use_id",
	"toolUseId",
	"tool_call_id",
	"toolCallId",
	"call_id",
	"callId",
	...PROMPT_ID_FIELDS,
	"message_id",
	"messageId"
].filter((field) => !PROMPT_ID_FIELDS.includes(field));
function hostScalar(host, fields) {
	for (const field of fields) {
		const v = host[field];
		if (typeof v === "string" && v.trim()) return v.trim();
		if (typeof v === "number" && Number.isFinite(v)) return String(v);
	}
}
function digest(parts) {
	return createHash("sha256").update(parts.join("\0")).digest("hex").slice(0, 32);
}
function internalCodexHost(host) {
	return Boolean(host.entrypoint === "sdk-ts" || host.internal || host.is_internal || host.subagent || host.is_subagent || host.parent_thread_id || host.parentThreadId || host.source === "subagent" || typeof host.source === "object" && host.source && "subagent" in host.source);
}
function codexHost(host) {
	return internalCodexHost(host) || host.source === "codex" || host.client === "codex" || [
		"turn_id",
		"turnId",
		"thread_id",
		"threadId",
		"phase"
	].some((key) => key in host);
}
function legacyTurnPromptId(project, sessionId, turnId) {
	return "evc_" + digest([JSON.stringify([
		project,
		sessionId,
		turnId,
		"user",
		"prompt_submit"
	])]);
}
/** Multiple user messages can share a turn. The final answer still has a single address. */
function codexEvent(project, sessionId, event, host) {
	const turnId = hostScalar(host, ["turn_id", "turnId"]);
	if (!turnId || !project || !sessionId || sessionId === "unknown" || internalCodexHost(host) || host.cancelled || host.canceled || host.aborted || host.interrupted || host.status && ![
		"completed",
		"final",
		"success"
	].includes(String(host.status)) || host.phase && !["final_answer", "final"].includes(String(host.phase))) return;
	if (event !== "prompt_submit" && event !== "stop") return;
	const content = event === "stop" ? host.last_assistant_message : host.prompt ?? host.userPrompt;
	if (typeof content !== "string" || !content.trim()) return;
	const role = event === "stop" ? "assistant" : "user";
	const identity = [
		project,
		sessionId,
		turnId,
		role,
		event
	];
	const legacyEventId = role === "user" ? legacyTurnPromptId(project, sessionId, turnId) : void 0;
	if (role === "user") identity.push(digest([scrubImportText(content).trim()]));
	return {
		eventId: "evc_" + digest([JSON.stringify(identity)]),
		legacyEventId,
		turn: {
			turnId,
			role,
			event
		}
	};
}
//#endregion
//#region src/hooks/_project.ts
function resolveProject(cwd, gitEnv) {
	const explicit = process.env["AGENTMEMORY_PROJECT_NAME"];
	if (explicit && explicit.trim()) return explicit.trim();
	const dir = cwd && cwd.trim() ? cwd : process.cwd();
	const startDir = sessionStartDir();
	return repositoryName(dir, gitEnv) ?? (startDir && repositoryName(startDir, gitEnv)) ?? basename(startDir ?? dir);
}
function sessionStartDir() {
	return [process.env["DEVIN_PROJECT_DIR"], process.env["CLAUDE_PROJECT_DIR"]].find((dir) => dir?.trim());
}
function repositoryName(dir, env) {
	try {
		const [top, gitDir, commonDir] = execSync("git rev-parse --show-toplevel --git-dir --git-common-dir", {
			cwd: dir,
			env,
			stdio: [
				"ignore",
				"pipe",
				"ignore"
			],
			timeout: 500
		}).toString().trim().split(/\r?\n/);
		if (top) return basename(repositoryRoot(dir, top, gitDir, commonDir));
	} catch {}
}
function repositoryRoot(dir, top, gitDir, commonDir) {
	if (!gitDir || !commonDir) return top;
	const physical = realpathSync(dir);
	const common = resolve(physical, commonDir);
	if (resolve(physical, gitDir) === common || basename(common) !== ".git") return top;
	return dirname(common);
}
function hookCwd(data) {
	if (!data || typeof data !== "object") return void 0;
	if (typeof data.cwd === "string" && data.cwd.trim()) return data.cwd;
	const roots = data.workspace_roots;
	if (Array.isArray(roots)) {
		for (const root of roots) if (typeof root === "string" && root.trim()) return root;
	}
	return sessionStartDir();
}
//#endregion
//#region src/hooks/prompt-submit.ts
function isSdkChildContext(payload) {
	if (process.env["AGENTMEMORY_SDK_CHILD"] === "1") return true;
	if (!payload || typeof payload !== "object") return false;
	return payload.entrypoint === "sdk-ts";
}
const OBSERVE_TIMEOUT_MS = 3e3;
const EXIT_CAP_MS = 3500;
async function main() {
	if (isDrainChild()) return runDrainChild();
	process.stdin.setEncoding("utf8");
	let input = "";
	for await (const chunk of process.stdin) input += chunk;
	let data;
	try {
		data = JSON.parse(input);
	} catch {
		return;
	}
	if (!data || typeof data !== "object") return;
	if (isSdkChildContext(data)) return;
	const enabled = codexHookEnabled("AGENTMEMORY_CODEX_TURNS");
	const sessionId = data.session_id || data.sessionId || data.conversation_id || enabled && data.thread_id || "unknown";
	const cwd = hookCwd(data) || process.cwd();
	const project = resolveProject(cwd);
	const bound = enabled ? codexEvent(project, sessionId, "prompt_submit", data) : void 0;
	if (enabled && codexHost(data) && !bound) return;
	const prompt = data.prompt ?? data.userPrompt;
	const body = {
		hookType: "prompt_submit",
		sessionId,
		project,
		cwd,
		timestamp: (/* @__PURE__ */ new Date()).toISOString(),
		data: bound && typeof prompt === "string" ? {
			turn_id: bound.turn.turnId,
			...scrubHookPrompt(prompt)
		} : { prompt }
	};
	captureObservation(bound ? {
		...body,
		eventId: bound.eventId
	} : withEventId(body, data), OBSERVE_TIMEOUT_MS);
	setTimeout(() => process.exit(0), EXIT_CAP_MS).unref();
}
main().catch(() => process.exit(0));
//#endregion
export {};

//# sourceMappingURL=prompt-submit.mjs.map