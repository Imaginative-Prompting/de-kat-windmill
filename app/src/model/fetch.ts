// Fetching the model's files over a slow or flaky link (a phone on a slow link): retries with backoff, progress in
// bytes, and failures that say what failed and why (the URL, the HTTP status or network error, the attempt), never a
// bare "Load failed" (Safari's whole message for a dropped connection).

export class LoadError extends Error {
  readonly url: string;
  readonly attempt: number;
  readonly tries: number;
  readonly status: number | null;
  constructor(url: string, attempt: number, tries: number, status: number | null, why: string) {
    super(`Couldn't load ${url}: ${why} (attempt ${attempt} of ${tries})`);
    this.name = "LoadError";
    this.url = url;
    this.attempt = attempt;
    this.tries = tries;
    this.status = status;
  }
}

export interface FetchProgress {
  url: string;
  loaded: number;
  /** Total bytes if the server said (and the body isn't re-encoded on the way), else null. */
  total: number | null;
  attempt: number;
  tries: number;
}

export interface FetchOptions {
  tries?: number;
  /** Delay before the 2nd, 3rd… attempt, ms. */
  backoffMs?: number[];
  onProgress?: (p: FetchProgress) => void;
  /** Called when an attempt fails and another follows. */
  onRetry?: (err: LoadError) => void;
  cache?: RequestCache;
}

/** The whole body as bytes, retried on network errors, HTTP errors and bodies cut short. */
export async function fetchBytes(url: string, opts: FetchOptions = {}): Promise<ArrayBuffer> {
  const tries = opts.tries ?? 3;
  const backoff = opts.backoffMs ?? [800, 2400];
  let last: LoadError | null = null;
  for (let attempt = 1; attempt <= tries; attempt++) {
    if (attempt > 1) await new Promise((r) => setTimeout(r, backoff[Math.min(attempt - 2, backoff.length - 1)]));
    try {
      return await once(url, attempt, tries, opts);
    } catch (e) {
      last = e instanceof LoadError ? e : new LoadError(url, attempt, tries, null, describe(e));
      if (attempt < tries) opts.onRetry?.(last);
    }
  }
  throw last!;
}

// A production build preloads one content-addressed copy of the small JSON files. Dev,
// older exports, and individual files absent from the bundle use their ordinary URLs.
type MetadataScript = HTMLScriptElement & { start?: () => Promise<Record<string, unknown> | null>; metadata?: Promise<Record<string, unknown> | null> };

export async function bundledJson<T>(url: string): Promise<T | undefined> {
  if (typeof document === "undefined") return;
  const script = document.querySelector<MetadataScript>("script[data-mill-metadata]");
  const bundled = await (script?.metadata ?? script?.start?.())?.catch(() => null);
  const name = url.replace(/^\.?\//, "");
  return bundled && Object.hasOwn(bundled, name) ? structuredClone(bundled[name]) as T : undefined;
}

export async function fetchJson<T>(url: string, opts: FetchOptions = {}): Promise<T> {
  const bundled = await bundledJson<T>(url);
  if (bundled !== undefined) return bundled;
  const bytes = await fetchBytes(url, opts);
  try {
    return JSON.parse(new TextDecoder().decode(bytes)) as T;
  } catch (e) {
    throw new LoadError(url, 1, 1, null, `not valid JSON (${describe(e)})`);
  }
}

async function once(url: string, attempt: number, tries: number, opts: FetchOptions): Promise<ArrayBuffer> {
  let res: Response;
  try {
    res = await fetch(url, { cache: opts.cache ?? "no-cache" });
  } catch (e) {
    throw new LoadError(url, attempt, tries, null, `network error: ${describe(e)}`);
  }
  if (!res.ok) throw new LoadError(url, attempt, tries, res.status, `HTTP ${res.status}${res.statusText ? ` ${res.statusText}` : ""}`);
  const length = Number(res.headers.get("content-length"));
  // A gzipped response's content-length is the compressed size; the stream gives the decompressed bytes.
  const encoded = (res.headers.get("content-encoding") ?? "identity") !== "identity";
  const total = Number.isFinite(length) && length > 0 && !encoded ? length : null;
  const report = (loaded: number) => opts.onProgress?.({ url, loaded, total, attempt, tries });
  if (!res.body) {
    const buf = await res.arrayBuffer().catch((e) => { throw new LoadError(url, attempt, tries, res.status, `body: ${describe(e)}`); });
    report(buf.byteLength);
    return buf;
  }
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  report(0);
  for (;;) {
    let step: ReadableStreamReadResult<Uint8Array>;
    try {
      step = await reader.read();
    } catch (e) {
      throw new LoadError(url, attempt, tries, res.status, `connection dropped after ${mb(loaded)}${total ? ` of ${mb(total)}` : ""}: ${describe(e)}`);
    }
    if (step.done) break;
    chunks.push(step.value);
    loaded += step.value.byteLength;
    report(loaded);
  }
  if (total !== null && loaded !== total) throw new LoadError(url, attempt, tries, res.status, `body cut short: ${mb(loaded)} of ${mb(total)}`);
  const out = new Uint8Array(loaded);
  let at = 0;
  for (const c of chunks) { out.set(c, at); at += c.byteLength; }
  return out.buffer;
}

function describe(e: unknown): string {
  if (e instanceof Error) return `${e.name === "TypeError" ? "" : `${e.name}: `}${e.message || "no message"}`;
  return String(e);
}

export function mb(bytes: number): string {
  return bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} kB`;
}
