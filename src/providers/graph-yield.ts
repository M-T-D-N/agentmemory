import { AsyncLocalStorage } from "node:async_hooks";

// Shared providers also serve non-graph requests. Keep the opt-in on this call.
const cooperative = new AsyncLocalStorage<boolean>();
export function withGraphYield<T>(call: () => Promise<T>): Promise<T> {
  return cooperative.run(true, call);
}
export function foregroundDeferred(value: unknown): boolean {
  if (!value || typeof value !== "object") return false;
  const detail = "error" in value ? value.error : null;
  return (
    ("code" in value && value.code === "foreground_deferred") ||
    !!(detail && typeof detail === "object" && "code" in detail && detail.code === "foreground_deferred")
  );
}
export function yielded(value: unknown): boolean {
  return !!cooperative.getStore() && foregroundDeferred(value);
}

// Check the provider's structured error before transport retry or conversion
// to text. A model message mentioning the code is ordinary model output.
export async function checkGraphResponse(response: Response): Promise<Response> {
  if (!cooperative.getStore() || response.ok || !response.headers.get("content-type")?.includes("json"))
    return response;
  const value: unknown = await response
    .clone()
    .json()
    .catch(() => null);
  if (foregroundDeferred(value)) {
    void response.body?.cancel().catch(() => {});
    throw Object.assign(new Error("Graph extraction deferred"), { code: "foreground_deferred" });
  }
  return response;
}
