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
export async function checkGraphResponse(
  response: Response, retry?: { ms: number; signal: AbortSignal },
): Promise<Response> {
  if (
    !cooperative.getStore() ||
    response.ok ||
    !response.headers.get("content-type")?.toLowerCase().includes("json")
  )
    return response;
  const value: unknown = retry && response.body
    ? await inspectDiscardedBody(response.body, retry.ms, retry.signal)
    : await response.clone().json().catch(() => null);
  if (foregroundDeferred(value)) {
    void response.body?.cancel().catch(() => {});
    throw Object.assign(new Error("Graph extraction deferred"), { code: "foreground_deferred" });
  }
  return response;
}

// Only discarded responses are consumed in place. A tee would leave the
// second branch buffering and can delay cancellation until both readers stop.
async function inspectDiscardedBody(body: ReadableStream<Uint8Array>, ms: number, signal: AbortSignal) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let stopped = false;
  const stop = () => {
    stopped = true;
    void reader.cancel().catch(() => {});
  };
  const timer = setTimeout(stop, ms);
  signal.addEventListener("abort", stop, { once: true });
  try {
    if (signal.aborted) stop();
    const until = Date.now() + ms;
    let text = "";
    while (!stopped) {
      const { done, value } = await reader.read();
      if (done) break;
      text += decoder.decode(value, { stream: true });
      if (Date.now() >= until) stop();
    }
    // A server may send the complete error but keep the connection open.
    // Recognize a complete JSON document even if the inspection timer won.
    return JSON.parse(text + decoder.decode()) as unknown;
  } catch {
    // Malformed errors do not identify a provider deferral.
    return null;
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", stop);
    reader.releaseLock();
    signal.throwIfAborted();
  }
}
