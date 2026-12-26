const keys = ["project","operation","requestId","fingerprint","dryRun","observationRefs",
  "nodes","edges","targetKind","targetId","from","to"];

// Keep both transports on the same allowlist. Do not coerce a malformed dryRun.
export function graphEditPayload(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  const entries = Object.entries(value);
  if (entries.some(([key]) => !keys.includes(key))) return {};
  return Object.fromEntries(entries);
}
