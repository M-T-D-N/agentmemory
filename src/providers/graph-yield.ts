import { AsyncLocalStorage } from "node:async_hooks";

// Shared providers also serve non-graph requests. Keep the opt-in on this call.
const cooperative = new AsyncLocalStorage<boolean>();
export function withGraphYield<T>(call: () => Promise<T>): Promise<T> {
  return cooperative.run(true, call);
}
export function foregroundDeferred(value: unknown): boolean {
  const seen = new Set<object>();
  function visit(item: unknown, depth: number): boolean {
    if (!item || typeof item !== "object" || depth > 6 || seen.has(item)) return false;
    seen.add(item);
    return (
      ("code" in item && item.code === "foreground_deferred") ||
      ("error" in item && visit(item.error, depth + 1)) ||
      ("cause" in item && visit(item.cause, depth + 1)) ||
      ("body" in item && visit(item.body, depth + 1))
    );
  }
  return visit(value, 0);
}

export function yielded(value: unknown): boolean {
  return !!cooperative.getStore() && foregroundDeferred(value);
}

// Check the provider's structured error before transport retry or conversion
// to text. A model message mentioning the code is ordinary model output.
export async function checkGraphResponse(response: Response): Promise<Response> {
  if (
    !cooperative.getStore() ||
    response.ok ||
    !response.headers.get("content-type")?.toLowerCase().includes("json")
  )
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
