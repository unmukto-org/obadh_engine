// Downloading, verifying and caching model files (docs/design/web-1.0.md, 2.4).
import { abortError, DownloadError, IntegrityError } from '../errors.js';
import { hex, type FileName, type Manifest, type ManifestFile } from './manifest.js';

export interface Progress {
  file: FileName;
  /** Decoded bytes received so far. */
  loaded: number;
  /** The file's size from the manifest. */
  total: number;
}

export interface LoadOptions {
  /** The `fetch` to download with: the global one by default. */
  fetch?: typeof fetch;
  signal?: AbortSignal;
  onProgress?: (progress: Progress) => void;
  /** The model cache from `openModelCache()`, or `null` to download every time. */
  cache?: Cache | null;
  /** Further attempts after a network failure or a 408, 425, 429 or 5xx answer. Default 3. */
  retries?: number;
}

const CACHE_NAME = 'obadh-models';
// Cache entries are keyed by content, under a host that never resolves.
const KEY_PREFIX = 'https://obadh.invalid/sha256/';
const SETS_KEY = 'https://obadh.invalid/sets';

/** The library's model cache, or `null` where the Cache API is missing or refused. */
export async function openModelCache(): Promise<Cache | null> {
  if (typeof caches === 'undefined') return null;
  try {
    return await caches.open(CACHE_NAME);
  } catch {
    return null;
  }
}

/** The SHA-256 of `bytes` as hex. Needs a secure context (https or localhost). */
export async function sha256(bytes: Uint8Array): Promise<string> {
  if (!globalThis.crypto?.subtle) {
    throw new Error('verifying model files needs a secure context (https or localhost): crypto.subtle is missing');
  }
  return hex(await crypto.subtle.digest('SHA-256', bytes as Uint8Array<ArrayBuffer>));
}

/**
 * One verified file: from the cache when it holds it with the right hash, otherwise downloaded,
 * verified and then cached. Throws `DownloadError`, `IntegrityError` or the signal's reason.
 */
export async function loadFile(file: ManifestFile, options: LoadOptions = {}): Promise<Uint8Array> {
  const cache = options.cache ?? null;
  const key = KEY_PREFIX + file.sha256;
  if (cache) {
    const hit = await cache.match(key).catch(() => undefined);
    if (hit) {
      const bytes = new Uint8Array(await hit.arrayBuffer());
      if (bytes.length === file.size && (await sha256(bytes)) === file.sha256) {
        options.onProgress?.({ file: file.name, loaded: file.size, total: file.size });
        return bytes;
      }
      await cache.delete(key).catch(() => false);
    }
  }
  const bytes = await download(file, options);
  const actual = await sha256(bytes);
  if (actual !== file.sha256) throw new IntegrityError(file.name, file.sha256, actual);
  if (cache) {
    // A full quota leaves the file uncached: it downloads again next time.
    await cache
      .put(key, new Response(bytes as Uint8Array<ArrayBuffer>, { headers: { 'content-type': 'application/octet-stream' } }))
      .catch(() => undefined);
  }
  return bytes;
}

/**
 * Removes cached files that neither this set nor the one before it names, so a tab still on the
 * previous release keeps working.
 */
export async function pruneModelCache(cache: Cache, manifest: Manifest): Promise<void> {
  const current = manifest.files.map((f) => f.sha256).sort();
  const stored = (await cache
    .match(SETS_KEY)
    .then((r) => r?.json())
    .catch(() => null)) as { current?: unknown; previous?: unknown } | null | undefined;
  const list = (v: unknown) => (Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : []);
  const was = list(stored?.current);
  const sets =
    was.length === 0 || was.join() === current.join()
      ? { current, previous: list(stored?.previous) }
      : { current, previous: was };
  await cache.put(SETS_KEY, new Response(JSON.stringify(sets), { headers: { 'content-type': 'application/json' } }));
  const keep = new Set([...sets.current, ...sets.previous]);
  for (const request of await cache.keys()) {
    const sha = request.url.startsWith(KEY_PREFIX) ? request.url.slice(KEY_PREFIX.length) : null;
    if (sha !== null && !keep.has(sha)) await cache.delete(request);
  }
}

async function download(file: ManifestFile, options: LoadOptions): Promise<Uint8Array> {
  const retries = options.retries ?? 3;
  for (let attempt = 0; ; attempt++) {
    try {
      return await downloadOnce(file, options);
    } catch (e) {
      if (options.signal?.aborted) throw options.signal.reason ?? abortError('the download was aborted');
      if (!(e instanceof DownloadError) || !retryable(e) || attempt >= retries) throw e;
    }
    await sleep(500 * 3 ** attempt * (0.75 + Math.random() / 2), options.signal);
  }
}

function retryable(e: DownloadError): boolean {
  const s = e.httpStatus;
  return s === null || s === 408 || s === 425 || s === 429 || s >= 500;
}

async function downloadOnce(file: ManifestFile, options: LoadOptions): Promise<Uint8Array> {
  const fetcher = options.fetch ?? globalThis.fetch.bind(globalThis);
  let response: Response;
  try {
    response = await fetcher(file.url, {
      credentials: 'omit',
      ...(options.signal ? { signal: options.signal } : {}),
    });
  } catch (e) {
    throw new DownloadError(file.name, null, `${file.name}: the request to ${file.url} failed. Check the connection.`, e);
  }
  if (!response.ok) {
    throw new DownloadError(file.name, response.status, `${file.name}: ${file.url} answered ${response.status}.`);
  }
  const out = new Uint8Array(file.size);
  let loaded = 0;
  const take = (chunk: Uint8Array) => {
    if (loaded + chunk.length > file.size) {
      throw new DownloadError(
        file.name,
        response.status,
        `${file.name}: the host sent more than the manifest's ${file.size} bytes, so the download was stopped.`,
      );
    }
    out.set(chunk, loaded);
    loaded += chunk.length;
    options.onProgress?.({ file: file.name, loaded, total: file.size });
  };
  if (response.body) {
    const reader = response.body.getReader();
    try {
      for (;;) {
        let next: ReadableStreamReadResult<Uint8Array>;
        try {
          next = await reader.read();
        } catch (e) {
          throw new DownloadError(file.name, null, `${file.name}: the connection dropped at ${loaded} of ${file.size} bytes.`, e);
        }
        if (next.done) break;
        take(next.value);
      }
    } catch (e) {
      await reader.cancel().catch(() => undefined);
      throw e;
    }
  } else {
    take(new Uint8Array(await response.arrayBuffer()));
  }
  if (loaded !== file.size) {
    throw new DownloadError(file.name, null, `${file.name}: the download ended at ${loaded} of ${file.size} bytes.`);
  }
  return out;
}

function sleep(ms: number, signal: AbortSignal | undefined): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason);
    const t = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(t);
      reject(signal?.reason);
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}
