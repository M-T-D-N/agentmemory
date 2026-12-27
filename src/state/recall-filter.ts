import type { CompressedObservation, Memory } from "../types.js";

export const sourceKinds = ["all", "question", "answer", "derived"] as const;
export const authors = ["any", "user", "assistant", "unknown"] as const;
export interface RecallOptions {
  trackAccess?: boolean;
  sourceKind?: (typeof sourceKinds)[number];
  author?: (typeof authors)[number];
}
export function recallError(value: unknown) {
  if (!value || typeof value !== "object" || Array.isArray(value)) return "Recall arguments must be an object";
  const { trackAccess, sourceKind, author } = (value ?? {}) as RecallOptions;
  if (trackAccess !== undefined && typeof trackAccess !== "boolean") return "trackAccess must be boolean";
  if (sourceKind !== undefined && !sourceKinds.includes(sourceKind)) return "Invalid sourceKind";
  if (author !== undefined && !authors.includes(author)) return "Invalid author";
}
export function recallOptions(value: unknown): RecallOptions {
  const error = recallError(value);
  if (error) throw new Error(error);
  const { trackAccess, sourceKind, author } = (value ?? {}) as RecallOptions;
  return {
    ...(trackAccess !== undefined ? { trackAccess } : {}),
    ...(sourceKind !== undefined ? { sourceKind } : {}),
    ...(author !== undefined ? { author } : {}),
  };
}
export function restricted(o?: RecallOptions) {
  return !!((o?.sourceKind && o.sourceKind !== "all") || (o?.author && o.author !== "any"));
}
export function needsRecallContract(tool: unknown, args: unknown) {
  if (tool !== "memory_recall" && tool !== "memory_smart_search" && tool !== "memory_timeline") return false;
  const options = recallOptions(args ?? {});
  return options.trackAccess === false || restricted(options);
}
type SourceKind = "question" | "answer" | "derived";
export type Origin = SourceKind | "narration";
export function indexedOrigin(row: CompressedObservation | Memory): Origin {
  if ("content" in row) return "derived";
  const turn = row.codexTurn;
  if (turn) {
    if (turn.role === "user" && turn.event === "prompt_submit") return "question";
    if (turn.role === "assistant" && turn.event === "stop") return "answer";
    return "derived";
  }
  const source = row.source;
  if (source?.hookType === "prompt_submit" && source.userPrompt && !source.assistantResponse)
    return "question";
  if (source?.hookType === "stop" && source.assistantResponse && !source.userPrompt) {
    // Older JSONL imports used stop for both tool narration and final text.
    if (source.assistantPhase === "intermediate") return "narration";
    if (row.origin?.channel === "import" && row.origin.detail === "jsonl" && source.assistantPhase !== "final")
      return "derived";
    return "answer";
  }
  return "derived";
}
function sourceKind(kind: Origin): SourceKind {
  return kind === "narration" ? "derived" : kind;
}
export function origin(row: CompressedObservation | Memory): SourceKind {
  return sourceKind(indexedOrigin(row));
}
export function acceptsOrigin(kind: Origin, o?: RecallOptions) {
  const author = kind === "question" ? "user" : kind === "answer" || kind === "narration" ? "assistant" : "unknown";
  return (
    (!o?.sourceKind || o.sourceKind === "all" || sourceKind(kind) === o.sourceKind) &&
    (!o?.author || o.author === "any" || o.author === author)
  );
}
export const matchesRecall = (row: CompressedObservation | Memory, o?: RecallOptions) =>
  !restricted(o) || acceptsOrigin(indexedOrigin(row), o);
