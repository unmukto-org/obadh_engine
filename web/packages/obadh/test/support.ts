import { createHash } from 'node:crypto';
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { start, type Manifest, type StartOptions } from '../src/index.js';
import type { FileName } from '../src/models/manifest.js';
import { fixtureDir } from './setup.js';

const pkg = join(import.meta.dirname, '..');
export const wasmBytes = readFileSync(join(pkg, 'wasm', 'obadh_bg.wasm'));

const TIER: Record<FileName, 1 | 2> = {
  'bn.fst': 1,
  'en_bn_loanwords.fst': 1,
  'translit.bin': 1,
  'obadh-lm.obnlm': 2,
  'ranker.obrank': 2,
  'bn_emoji.bin': 1,
};

/** The test bundle's files by name. */
export function bundle(): Map<FileName, Uint8Array> {
  const files = new Map<FileName, Uint8Array>();
  for (const name of readdirSync(fixtureDir)) files.set(name as FileName, new Uint8Array(readFileSync(join(fixtureDir, name))));
  return files;
}

export const sha = (b: Uint8Array) => createHash('sha256').update(b).digest('hex');

/** A manifest for `files`, served at https://models.test/<name>. */
export function manifestOf(files: Map<FileName, Uint8Array>): Manifest {
  return {
    files: [...files].map(([name, b]) => ({ name, url: `https://models.test/${name}`, size: b.length, sha256: sha(b), tier: TIER[name] })),
  };
}

export interface Served {
  fetch: typeof fetch;
  /** Requests made, by file name. */
  requests: string[];
}

/**
 * A `fetch` serving `files` at https://models.test/<name>, in chunks. `answer` may replace the
 * response for one request (a status, or other bytes).
 */
export function serve(
  files: Map<FileName, Uint8Array>,
  answer?: (name: string, attempt: number) => Response | Uint8Array | null,
): Served {
  const requests: string[] = [];
  const fetcher = async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input instanceof Request ? input.url : input);
    const name = url.replace('https://models.test/', '');
    requests.push(name);
    init?.signal?.throwIfAborted();
    const attempt = requests.filter((r) => r === name).length;
    const custom = answer?.(name, attempt) ?? null;
    if (custom instanceof Response) return custom;
    const bytes = custom ?? files.get(name as FileName);
    if (!bytes) return new Response(null, { status: 404 });
    const body = new ReadableStream<Uint8Array>({
      start(c) {
        for (let i = 0; i < bytes.length; i += 65536) c.enqueue(bytes.slice(i, i + 65536));
        c.close();
      },
    });
    return new Response(body, { status: 200 });
  };
  return { fetch: fetcher as typeof fetch, requests };
}

/** A started client on this thread with the test bundle, unless `options` say otherwise. */
export function startTest(options: StartOptions = {}) {
  const files = bundle();
  return start({
    worker: false,
    wasmBytes,
    personal: null,
    cache: false,
    models: manifestOf(files),
    fetch: serve(files).fetch,
    ...options,
  });
}
