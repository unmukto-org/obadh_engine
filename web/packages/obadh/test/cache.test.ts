import { describe, expect, it } from 'vitest';
import { loadFile, pruneModelCache } from '../src/models/download.js';
import type { Manifest } from '../src/models/manifest.js';
import { bundle, manifestOf, serve, sha } from './support.js';

/** The Cache API's methods the library uses, in memory. */
class MemoryCache {
  readonly entries = new Map<string, Uint8Array>();
  async match(key: RequestInfo | URL) {
    const b = this.entries.get(String(key instanceof Request ? key.url : key));
    return b ? new Response(b.slice()) : undefined;
  }
  async put(key: RequestInfo | URL, response: Response) {
    this.entries.set(String(key instanceof Request ? key.url : key), new Uint8Array(await response.arrayBuffer()));
  }
  async delete(key: RequestInfo | URL) {
    return this.entries.delete(String(key instanceof Request ? key.url : key));
  }
  async keys() {
    return [...this.entries.keys()].map((k) => new Request(k));
  }
}

const shaKeys = (cache: MemoryCache) =>
  [...cache.entries.keys()].filter((k) => k.includes('/sha256/')).map((k) => k.slice(-64)).sort();

describe('the model cache', () => {
  it('serves a verified file from the cache and downloads a tampered one again', async () => {
    const files = bundle();
    const file = manifestOf(files).files.find((f) => f.name === 'bn.fst')!;
    const served = serve(files);
    const cache = new MemoryCache() as unknown as Cache;
    const first = await loadFile(file, { cache, fetch: served.fetch });
    const second = await loadFile(file, { cache, fetch: served.fetch });
    expect(second).toEqual(first);
    expect(served.requests).toEqual(['bn.fst']);

    const memory = cache as unknown as MemoryCache;
    const key = [...memory.entries.keys()][0]!;
    memory.entries.get(key)![0]! ^= 1;
    expect(await loadFile(file, { cache, fetch: served.fetch })).toEqual(first);
    expect(served.requests).toEqual(['bn.fst', 'bn.fst']);
    expect(sha(memory.entries.get(key)!)).toBe(file.sha256);
  });

  it('never caches bytes that fail verification', async () => {
    const files = bundle();
    const file = { ...manifestOf(files).files.find((f) => f.name === 'bn.fst')!, sha256: 'f'.repeat(64) };
    const cache = new MemoryCache();
    await expect(loadFile(file, { cache: cache as unknown as Cache, fetch: serve(files).fetch })).rejects.toMatchObject({
      name: 'IntegrityError',
    });
    expect(cache.entries.size).toBe(0);
  });

  it('keeps the current and the previous set, and nothing older', async () => {
    const memory = new MemoryCache();
    const cache = memory as unknown as Cache;
    const set = (...shas: string[]): Manifest => ({
      files: shas.map((s, i) => ({ name: (['bn.fst', 'translit.bin'] as const)[i]!, url: 'https://x/', size: 1, sha256: s, tier: 1 })),
    });
    const put = (s: string) => memory.entries.set(`https://obadh.invalid/sha256/${s}`, new Uint8Array([1]));
    const [a, b, c, d] = ['a', 'b', 'c', 'd'].map((x) => x.repeat(64)) as [string, string, string, string];
    [a, b].forEach(put);
    await pruneModelCache(cache, set(a, b));
    expect(shaKeys(memory)).toEqual([a, b]);
    put(c);
    await pruneModelCache(cache, set(a, c));
    expect(shaKeys(memory)).toEqual([a, b, c]);
    put(d);
    await pruneModelCache(cache, set(d, c));
    expect(shaKeys(memory)).toEqual([a, c, d]);
  });
});
