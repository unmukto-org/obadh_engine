// The `obadh-engine` entry: start the engine and use it (docs/design/web-1.0.md, section 2).
import {
  initSync,
  smiley as wasmSmiley,
  statusNames,
  transliterate as wasmTransliterate,
  transliterateKeys,
  type Correction,
  type Smiley,
  type NextWord,
  type Parts,
  type Ranking,
  type WordEmoji,
  type WordScore,
} from '../wasm/obadh.js';
import { DEFAULT_MANIFEST } from './generated/manifest.js';
import { WASM_INTEGRITY } from './generated/wasm.js';
import type { Activation } from './core.js';
import { abortError, fromWire, ObadhError, StorageError, toWire, WorkerError } from './errors.js';
import { disposedError, LocalHost, WorkerHost, type Host } from './host.js';
import { loadFile, openModelCache, pruneModelCache, type Progress } from './models/download.js';
import { checkManifest, PART_OF, withBaseUrl, type FileName, type Manifest, type ManifestFile } from './models/manifest.js';
import type { Request } from './protocol.js';
import { indexedDbStorage, type PersonalStorage, type Saved } from './store.js';

export { DownloadError, IntegrityError, ObadhError, StorageError, WorkerError } from './errors.js';
export { indexedDbStorage, memoryStorage, type PersonalStorage, type Saved } from './store.js';
export type { FileName, Manifest, ManifestFile } from './models/manifest.js';
export type { Progress } from './models/download.js';
export type {
  Correction,
  GeneratorOffer,
  NextWord,
  PartStatus,
  Parts,
  RankedItem,
  Ranking,
  Smiley,
  StatusName,
  WordEmoji,
  WordScore,
} from '../wasm/obadh.js';

export interface StartOptions {
  /**
   * The model set: `'default'` (the release's pinned set), the default set served from another
   * place (`{ baseUrl }`), a manifest of the app's own, or `false` for the preview alone.
   */
  models?: 'default' | { baseUrl: string | URL } | Manifest | false;
  /**
   * Run the engine in a dedicated module worker (the default), on this thread (`false`), or in a
   * worker started from a `blob:` module that imports the worker file (`'blob'`), for pages that
   * load the library from another origin; that needs `worker-src blob:`.
   */
  worker?: boolean | 'blob';
  /** Where the personal store is kept: IndexedDB (the default), a storage of the app's own, or `null` for nowhere. */
  personal?: 'indexeddb' | PersonalStorage | null;
  /** Aborts the model downloads. */
  signal?: AbortSignal;
  /** Where the wasm is, for bundlers that do not resolve `new URL(..., import.meta.url)`. */
  wasmUrl?: string | URL;
  /** The wasm's bytes, instead of fetching it. */
  wasmBytes?: BufferSource;
  /** Where the worker file is, for bundlers that do not resolve `new URL(..., import.meta.url)`. */
  workerUrl?: string | URL;
  /** The `fetch` for the wasm and the model files. */
  fetch?: typeof fetch;
  /** Keep verified model files in the Cache API (the default). */
  cache?: boolean;
  /**
   * When tier 2 (obadh-lm and the ranker, the large download) loads: `'auto'` loads it at once
   * unless the browser asks to save data; `'later'` waits for `loadFullModel()`.
   */
  fullModel?: 'auto' | 'later';
  /**
   * Load the word emoji file (`bn_emoji.bin`) with tier 1, for `wordEmoji()` and the typing layer's
   * emoji offers. Off by default: a set's word emoji file is left out unless asked for.
   */
  wordEmoji?: boolean;
}

/** Where the engine runs: a worker given the compiled module, a worker that compiled it itself, or this thread. */
export type Mode = 'worker' | 'worker-compiled' | 'main-thread';

/** The model tier in use: 0 the preview alone, 1 the generator's files, 2 with obadh-lm and the ranker. */
export type Tier = 0 | 1 | 2;

/** The parts of the model in use, the lexicon included. */
export type ActiveParts = Parts & { lexicon: 'Ok' };

export interface PartsEvent {
  tier: 1 | 2;
  /** The tier is in use. */
  activated: boolean;
  /** Why it is not, when it is not. */
  error: Error | null;
}

export interface PersonalEvent {
  /** The store was cleared, here or in another tab. */
  cleared?: boolean;
  /** The store could not be saved. */
  storageError?: Error;
}

/** How the saved store was read at start. */
export interface PersonalLoad {
  /** A saved store was imported. */
  restored: boolean;
  /** The saved store did not import (its status name) and was kept apart; the store started empty. */
  keptAside: string | null;
  /** The saved store could not be read. */
  storageError: Error | null;
  /** Learning is saved between visits. */
  saving: boolean;
}

/** An answer, with the model generation it came from and the caller's input revision. */
export interface Answer {
  generation: number;
  revision: number | undefined;
}
export type RankAnswer = Ranking & Answer;
export type SuggestAnswer = { words: NextWord[] } & Answer;
export type ScoreAnswer = { scores: WordScore[] } & Answer;

/** What a committed word teaches the personal store. */
export type LearnEvent = 'typed' | 'autoKept' | 'tapped' | 'keptLiteral' | 'undo';
const EVENT_CODES: Record<LearnEvent, number> = { typed: 0, autoKept: 1, tapped: 2, keptLiteral: 3, undo: 4 };

const now = () => Math.floor(Date.now() / 1000);
const SAVE_DELAY_MS = 1000;
const WORKER_START_MS = 15000;

/**
 * Starts Obadh. Resolves when the preview is ready; the models load after, a tier at a time (see
 * `ready()` and the `parts` event).
 */
export async function start(options: StartOptions = {}): Promise<Obadh> {
  if (typeof WebAssembly === 'undefined') throw new Error('Obadh needs WebAssembly, which this browser does not have');
  const manifest = resolveManifest(options.models, options.wordEmoji === true);
  const bytes = options.wasmBytes ? copyBytes(options.wasmBytes) : await fetchWasm(options);
  const module = await WebAssembly.compile(bytes);
  initSync({ module });
  const { host, mode } = await startHost(options, module, bytes);
  const storage =
    options.personal === null ? null : options.personal === undefined || options.personal === 'indexeddb'
      ? tryIndexedDb()
      : options.personal;
  const obadh = new Obadh(host, mode, storage, manifest, options);
  return obadh;
}

/** A started engine. Events: `parts` (`CustomEvent<PartsEvent>`), `progress` (`CustomEvent<Progress>`),
 * `personal` (`CustomEvent<PersonalEvent>`), and `failure` (`CustomEvent<Error>`) when the engine stops. */
export class Obadh extends EventTarget {
  readonly mode: Mode;
  /** The model tier in use. */
  tier: Tier = 0;
  /** The parts of the model in use; `null` before tier 1. */
  parts: ActiveParts | null = null;
  /** Identity of the model set in use: equal fingerprints mean the same files with the same outcomes. */
  fingerprint: bigint | null = null;
  readonly personal: ObadhPersonal;

  /** @internal */ readonly host: Host;
  private readonly storage: PersonalStorage | null;
  private readonly tiers: [Deferred, Deferred];
  private readonly downloads = new AbortController();
  private fullModel: Deferred | null = null;
  private nextSession = 1;
  private stopped: Error | null = null;
  private cleanup: (() => void)[] = [];

  /** @internal */
  constructor(host: Host, mode: Mode, storage: PersonalStorage | null, manifest: Manifest | null, options: StartOptions) {
    super();
    this.host = host;
    this.mode = mode;
    this.storage = storage;
    this.tiers = [deferred(), deferred()];
    host.onFailure = (error) => this.fail(error);
    if (options.signal) {
      const signal = options.signal;
      const abort = () => this.downloads.abort(signal.reason);
      if (signal.aborted) abort();
      else signal.addEventListener('abort', abort, { once: true });
    }
    this.personal = new ObadhPersonal(this, storage);
    if (manifest) {
      void this.loadTiers(manifest, options);
    } else {
      const none = new Error('started without models');
      this.tiers.forEach((t) => t.reject(none));
    }
  }

  /** The Bangla preview of raw keys, synchronously: exactly the literal `rank` returns. */
  preview(keys: string): string {
    return engineCall(() => transliterateKeys(keys));
  }

  /**
   * Whether a whole token, as typed, is a smiley (its emoji, or `null`) and whether a longer
   * smiley starts with it, synchronously. With `banglaDigits`, a Bangla digit matches the ASCII
   * digit in its place (`<৩` is ❤️).
   */
  smiley(keys: string, options: { banglaDigits?: boolean } = {}): Smiley {
    return engineCall(() => wasmSmiley(keys, options.banglaDigits ? 1 : 0));
  }

  /** Roman text transliterated to Bangla; characters without a mapping are kept. */
  transliterate(text: string): string {
    return engineCall(() => wasmTransliterate(text));
  }

  /** Resolves when `tier` is in use; rejects when it failed to load. */
  ready(tier: 1 | 2): Promise<void> {
    return this.tierOf(tier).promise;
  }

  private tierOf(tier: 1 | 2): Deferred {
    return tier === 1 ? this.tiers[0] : this.tiers[1];
  }

  /** Starts loading tier 2 when it waits for the app (`fullModel: 'later'`, or the browser saves data). */
  loadFullModel(): void {
    this.fullModel?.resolve();
  }

  /** A typing session: its queries coalesce, and each answer says which model and revision it is for. */
  session(): ObadhSession {
    return new ObadhSession(this, this.nextSession++);
  }

  /** The generator's corrections for raw keys in its own order, at most `limit` (1 to 8). */
  async detailed(keys: string, limit = 8): Promise<Correction[]> {
    return (await this.call({ op: 'detailed', keys, limit })).value as Correction[];
  }

  /** Other spellings of a committed word, from the lexicon. */
  async alternatives(word: string, limit = 8): Promise<string[]> {
    return (await this.call({ op: 'alternatives', word, limit })).value as string[];
  }

  /**
   * The emoji for the words that end `text`, the text before the caret or its last words: of the
   * last three words the longest phrase with emoji wins, so `'আজ শুভ জন্মদিন'` answers for শুভ
   * জন্মদিন before জন্মদিন. White space joins the words of a phrase; a line break, punctuation, a
   * symbol or a word that is not Bangla ends it. `text` ends where a word ends, and may be of any
   * length: the engine reads its last 4,096 UTF-8 bytes, never a word that window cuts. `words` is
   * how many words the match covers (0 when nothing matched or the word emoji file is not loaded,
   * `wordEmoji` in the start options); `emoji` is best first, at most three.
   */
  async wordEmoji(text: string): Promise<WordEmoji> {
    return (await this.call({ op: 'wordEmoji', text })).value as WordEmoji;
  }

  /** A word's lexicon frequency; `0n` when it is not a lexicon word. */
  async frequency(word: string): Promise<bigint> {
    return (await this.call({ op: 'frequency', word })).value as bigint;
  }

  /** Saves the personal store, stops the downloads and the engine. Outstanding calls reject. */
  async dispose(): Promise<void> {
    if (this.stopped) return;
    await this.personal.flush().catch(() => undefined);
    this.stop(disposedError());
  }

  /** @internal */
  call(request: Request, transfer?: Transferable[]) {
    if (this.stopped) return Promise.reject(this.stopped);
    return this.host.call(request, transfer);
  }

  /** @internal */
  listen(target: EventTarget, type: string, listener: () => void): void {
    target.addEventListener(type, listener);
    this.cleanup.push(() => target.removeEventListener(type, listener));
  }

  /** @internal */
  onStop(f: () => void): void {
    this.cleanup.push(f);
  }

  private stop(reason: Error): void {
    this.stopped = reason;
    this.downloads.abort(reason);
    this.fullModel?.reject(reason);
    this.tiers.forEach((t) => t.reject(reason));
    this.host.dispose(reason);
    this.cleanup.forEach((f) => f());
    this.cleanup = [];
  }

  private fail(error: Error): void {
    if (this.stopped) return;
    this.stop(error);
    this.dispatchEvent(new CustomEvent('failure', { detail: error }));
  }

  private async loadTiers(manifest: Manifest, options: StartOptions): Promise<void> {
    const cache = options.cache === false ? null : await openModelCache();
    const first = manifest.files.filter((f) => f.tier === 1);
    const second = manifest.files.filter((f) => f.tier === 2);
    const load = (files: ManifestFile[]) => this.loadFiles(files, cache, options);

    try {
      await this.activate(1, await load(first), first, second.length > 0);
    } catch (error) {
      this.tierFailed(1, error);
      // A cancel stops both tiers for the same reason; a failure in tier 1 is tier 2's cause.
      const cancelled = this.downloads.signal.aborted && this.downloads.signal.reason === error;
      this.tierFailed(2, cancelled ? error : new Error('tier 2 needs tier 1, which did not load', { cause: error }));
      return;
    }
    if (second.length === 0) {
      this.tierFailed(2, new Error('the model set has no tier 2 files'));
    } else {
      try {
        if (options.fullModel === 'later' || saveData()) {
          this.fullModel = deferred();
          await this.fullModel.promise;
        }
        await this.activate(2, await load(second), [...first, ...second], false);
      } catch (error) {
        this.tierFailed(2, error);
        await this.call({ op: 'drop' }).catch(() => undefined);
      }
    }
    if (cache && !this.stopped) await pruneModelCache(cache, manifest).catch(() => undefined);
  }

  /** A tier's files. The first file that fails stops the others: no progress follows a failure. */
  private async loadFiles(files: ManifestFile[], cache: Cache | null, options: StartOptions) {
    const tier = new AbortController();
    const stop = () => tier.abort(this.downloads.signal.reason);
    if (this.downloads.signal.aborted) stop();
    else this.downloads.signal.addEventListener('abort', stop, { once: true });
    let failed = false;
    try {
      const loaded = await Promise.all(
        files.map((file) =>
          loadFile(file, {
            cache,
            signal: tier.signal,
            onProgress: (p: Progress) => {
              if (!failed) this.dispatchEvent(new CustomEvent('progress', { detail: p }));
            },
            ...(options.fetch ? { fetch: options.fetch } : {}),
          }).then(
            (bytes) => [file.name, bytes] as const,
            (error: unknown) => {
              failed = true;
              tier.abort(error);
              throw error;
            },
          ),
        ),
      );
      return Object.fromEntries(loaded) as Partial<Record<FileName, Uint8Array>>;
    } finally {
      this.downloads.signal.removeEventListener('abort', stop);
    }
  }

  private async activate(tier: 1 | 2, files: Partial<Record<FileName, Uint8Array>>, expected: ManifestFile[], keep: boolean) {
    const transfer = Object.values(files).map((b) => b.buffer);
    const expect = expected.map((f) => f.name).filter((n) => n !== 'bn.fst');
    const request: Request = { op: 'activate', generation: tier, files, expect, keep };
    const { value } = await this.call(request, this.mode === 'main-thread' ? [] : transfer);
    const a = value as Activation;
    if (!a.activated) throw partError(a.parts, expect);
    this.tier = tier;
    this.parts = { lexicon: 'Ok', ...a.parts };
    this.fingerprint = a.fingerprint;
    this.tierOf(tier).resolve();
    this.dispatchEvent(new CustomEvent<PartsEvent>('parts', { detail: { tier, activated: true, error: null } }));
  }

  private tierFailed(tier: 1 | 2, error: unknown): void {
    const e = error instanceof Error || error instanceof DOMException ? error : new Error(String(error));
    this.tierOf(tier).reject(e);
    if (!this.stopped) this.dispatchEvent(new CustomEvent<PartsEvent>('parts', { detail: { tier, activated: false, error: e } }));
  }
}

/** One typing session (one text field). Its queries coalesce: a new one supersedes a queued one. */
export class ObadhSession {
  private inflight = false;
  private queued: { request: Request; resolve: (v: unknown) => void; reject: (e: unknown) => void } | null = null;
  private closed = false;

  /** @internal */
  constructor(
    private readonly client: Obadh,
    private readonly id: number,
  ) {}

  /** Ranks the candidates for the word being typed. `gate` (1 to 8) adds the generator's original list for the auto-insert gate. */
  async rank(q: { committed: string; keys: string; gate?: number; revision?: number }): Promise<RankAnswer> {
    const r: Request = { op: 'rank', session: this.id, committed: q.committed, keys: q.keys, gate: q.gate ?? 0 };
    const { value, generation } = await this.query(r);
    return { ...(value as Ranking), generation, revision: q.revision };
  }

  /** Next words after the committed text, best first, at most `limit` (default 3, at most 8). */
  async suggest(q: { committed: string; limit?: number; revision?: number }): Promise<SuggestAnswer> {
    const r: Request = { op: 'suggest', session: this.id, committed: q.committed, limit: q.limit ?? 3, now: now() };
    const { value, generation } = await this.query(r);
    return { words: value as NextWord[], generation, revision: q.revision };
  }

  /** obadh-lm's log-probability of each word as the next word. Rejects with `NoModel` before tier 2. */
  async score(q: { committed: string; words: string[]; revision?: number }): Promise<ScoreAnswer> {
    const r: Request = { op: 'score', session: this.id, committed: q.committed, words: q.words };
    const { value, generation } = await this.query(r);
    return { scores: value as WordScore[], generation, revision: q.revision };
  }

  /** Ends the session; a queued query rejects. */
  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.queued?.reject(abortError('the session was closed'));
    this.queued = null;
    void this.client.call({ op: 'close', session: this.id }).catch(() => undefined);
  }

  private query(request: Request): Promise<{ value: unknown; generation: number }> {
    if (this.closed) return Promise.reject(abortError('the session is closed'));
    return new Promise((resolve, reject) => {
      const entry = { request, resolve: resolve as (v: unknown) => void, reject };
      if (!this.inflight) return this.send(entry);
      this.queued?.reject(abortError('a newer query superseded this one'));
      this.queued = entry;
    });
  }

  private send(entry: NonNullable<ObadhSession['queued']>): void {
    this.inflight = true;
    this.client
      .call(entry.request)
      .then(entry.resolve, entry.reject)
      .finally(() => {
        this.inflight = false;
        const next = this.queued;
        this.queued = null;
        if (next) this.send(next);
      });
  }
}

/** The personal store: learning, undo, export, import and forget. Saved after learning and when the page is hidden. */
export class ObadhPersonal {
  private marker = 0n;
  private epoch = 0;
  private dirty = false;
  private canSave: boolean;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private saving: Promise<void> = Promise.resolve();
  private readonly loading: Promise<PersonalLoad>;

  /** @internal */
  constructor(
    private readonly client: Obadh,
    private readonly storage: PersonalStorage | null,
  ) {
    this.canSave = storage !== null;
    this.loading = this.load();
    if (storage?.subscribe) client.onStop(storage.subscribe((m) => void this.cleared(m)));
    if (typeof document !== 'undefined') {
      const hidden = () => {
        if (document.visibilityState === 'hidden') void this.flush();
      };
      client.listen(document, 'visibilitychange', hidden);
      client.listen(globalThis, 'pagehide', () => void this.flush());
    }
  }

  /** Resolves when the saved store has been read and applied, with how that went. */
  loaded(): Promise<PersonalLoad> {
    return this.loading;
  }

  /** Learns one committed word after `committed`. Resolves the receipt for `unlearn`, or `0n` when nothing was learned. */
  async learn(q: { committed: string; word: string; event: LearnEvent }): Promise<bigint> {
    const event = EVENT_CODES[q.event];
    if (event === undefined) throw new TypeError(`unknown learn event ${JSON.stringify(q.event)}`);
    const receipt = (await this.mutate({ op: 'learn', committed: q.committed, word: q.word, event, now: now() }, true)) as bigint;
    return receipt;
  }

  /** Undoes what one learned event still contributes; `false` when the receipt no longer applies. */
  async unlearn(receipt: bigint): Promise<boolean> {
    return (await this.mutate({ op: 'unlearn', receipt }, true)) as boolean;
  }

  /** Whether `word` has earned protection from automatic replacement. */
  async isProtected(word: string): Promise<boolean> {
    await this.loading;
    return (await this.client.call({ op: 'isProtected', word, now: now() })).value as boolean;
  }

  /** The store as bytes, for the user to keep. */
  async export(): Promise<Uint8Array> {
    await this.loading;
    return (await this.client.call({ op: 'export' })).value as Uint8Array;
  }

  /**
   * Replaces the store with bytes from `export()`; rejects (store unchanged) when they do not parse.
   * A snapshot from before the last `forget()` imports as an empty store: the forget stands.
   */
  async import(bytes: Uint8Array): Promise<void> {
    await this.mutate({ op: 'import', bytes: bytes.slice(), marker: this.marker, now: now() }, false);
  }

  /** Forgets everything: clears the store here and in every tab, deletes the saved bytes, and drops learning not yet applied. */
  async forget(): Promise<void> {
    this.epoch++;
    await this.loading;
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    this.dirty = false;
    const marker = this.storage ? await this.storage.clear() : this.marker + 1n;
    await this.cleared(marker);
  }

  /** Saves now if anything changed since the last save. */
  flush(): Promise<void> {
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    this.saving = this.saving.then(() => this.save()).catch(() => undefined);
    return this.saving;
  }

  private async mutate(request: Request, learning: boolean): Promise<unknown> {
    const epoch = this.epoch;
    await this.loading;
    if (learning && epoch !== this.epoch) throw abortError('the store was cleared before this was learned');
    const { value } = await this.client.call(request);
    this.dirty = true;
    if (this.canSave && !this.timer) this.timer = setTimeout(() => void this.flush(), SAVE_DELAY_MS);
    return value;
  }

  private async save(): Promise<void> {
    if (!this.dirty || !this.storage || !this.canSave) return;
    this.dirty = false;
    const marker = this.marker;
    try {
      const bytes = (await this.client.call({ op: 'export' })).value as Uint8Array;
      if (!(await this.storage.save(bytes, marker))) {
        // Another tab cleared the store after this snapshot: take its marker instead.
        await this.cleared((await this.storage.load()).marker);
      }
    } catch (error) {
      this.dirty = true;
      this.report({ storageError: error instanceof Error ? error : new StorageError(String(error)) });
    }
  }

  private async cleared(marker: bigint): Promise<void> {
    if (marker <= this.marker) return;
    this.marker = marker;
    this.epoch++;
    this.dirty = false;
    await this.client.call({ op: 'clear', marker });
    this.report({ cleared: true });
  }

  private async load(): Promise<PersonalLoad> {
    const outcome: PersonalLoad = { restored: false, keptAside: null, storageError: null, saving: false };
    if (!this.storage) return outcome;
    let saved: Saved;
    try {
      saved = await this.storage.load();
    } catch (error) {
      // Saving over a store that could not be read could lose it: keep nothing this visit.
      this.canSave = false;
      outcome.storageError = error instanceof Error ? error : new StorageError(String(error));
      return outcome;
    }
    this.marker = saved.marker;
    if (saved.bytes) {
      try {
        await this.client.call({ op: 'import', bytes: saved.bytes, marker: saved.marker, now: now() });
        outcome.restored = true;
      } catch (error) {
        if (!(error instanceof ObadhError)) throw error;
        // Corrupt, newer, too large, or newer than the marker: kept apart, never overwritten.
        outcome.keptAside = error.name;
        if (this.storage.keepAside) await this.storage.keepAside(saved.bytes).catch(() => (this.canSave = false));
        else this.canSave = false;
      }
    }
    if (!outcome.restored && saved.marker > 0n) await this.client.call({ op: 'clear', marker: saved.marker });
    outcome.saving = this.canSave;
    return outcome;
  }

  private report(detail: PersonalEvent): void {
    this.client.dispatchEvent(new CustomEvent<PersonalEvent>('personal', { detail }));
  }
}

interface Deferred {
  promise: Promise<void>;
  resolve: () => void;
  reject: (e: unknown) => void;
}

function deferred(): Deferred {
  let resolve!: () => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<void>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  promise.catch(() => undefined);
  return { promise, resolve, reject };
}

function engineCall<T>(f: () => T): T {
  try {
    return f();
  } catch (e) {
    throw fromWire(toWire(e));
  }
}

function partError(parts: Parts, expect: FileName[]): Error {
  for (const name of expect) {
    if (name === 'bn.fst') continue;
    const status = parts[PART_OF[name] as keyof Parts];
    if (status !== 'Ok') return new ObadhError(status, statusNames().indexOf(status), `${name} did not load: ${status}`);
  }
  return new Error('the model did not load');
}

function resolveManifest(models: StartOptions['models'], wordEmoji: boolean): Manifest | null {
  const set = chooseManifest(models);
  if (!set || wordEmoji) return set;
  return { files: set.files.filter((f) => f.name !== 'bn_emoji.bin') };
}

function chooseManifest(models: StartOptions['models']): Manifest | null {
  if (models === false) return null;
  const fallback = () => {
    if (!DEFAULT_MANIFEST) {
      throw new Error('this build of obadh has no published default model set: pass `models` as a manifest');
    }
    return DEFAULT_MANIFEST;
  };
  if (models === undefined || models === 'default') return fallback();
  if ('baseUrl' in models) return withBaseUrl(fallback(), models.baseUrl);
  checkManifest(models);
  return models;
}

function saveData(): boolean {
  const c = (globalThis.navigator as { connection?: { saveData?: boolean } } | undefined)?.connection;
  return c?.saveData === true;
}

function tryIndexedDb(): PersonalStorage | null {
  try {
    return indexedDbStorage();
  } catch {
    return null;
  }
}

function copyBytes(source: BufferSource): ArrayBuffer {
  const view = ArrayBuffer.isView(source)
    ? new Uint8Array(source.buffer, source.byteOffset, source.byteLength)
    : new Uint8Array(source);
  return view.slice().buffer;
}

async function fetchWasm(options: StartOptions): Promise<ArrayBuffer> {
  const url = options.wasmUrl ?? new URL('../wasm/obadh_bg.wasm', import.meta.url);
  const fetcher = options.fetch ?? globalThis.fetch.bind(globalThis);
  const response = await fetcher(url, WASM_INTEGRITY ? { integrity: WASM_INTEGRITY } : {});
  if (!response.ok) throw new Error(`the Obadh wasm could not be loaded from ${String(url)}: ${response.status}`);
  return response.arrayBuffer();
}

async function startHost(options: StartOptions, module: WebAssembly.Module, bytes: ArrayBuffer): Promise<{ host: Host; mode: Mode }> {
  if (options.worker === false || typeof Worker === 'undefined') return { host: new LocalHost(), mode: 'main-thread' };
  // The compiled module first; if it cannot be posted, a new worker compiles the verified bytes.
  for (const [wasm, mode] of [
    [module, 'worker'],
    [bytes, 'worker-compiled'],
  ] as const) {
    let host: WorkerHost | null = null;
    try {
      host = new WorkerHost(makeWorker(options));
      await withTimeout(host.init(wasm), WORKER_START_MS);
      return { host, mode };
    } catch {
      host?.dispose(new WorkerError('the worker did not start'));
    }
  }
  return { host: new LocalHost(), mode: 'main-thread' };
}

/**
 * The worker file beside this module. Blob mode is for the library loaded unbundled from another
 * origin, so its URL is built from a variable: a literal `new URL('./worker.js', import.meta.url)`
 * there would make bundlers emit the worker a second time, as a raw asset.
 */
const WORKER_FILE = './worker.js';

function makeWorker(options: StartOptions): Worker {
  if (options.worker === 'blob') {
    const target = options.workerUrl ? new URL(options.workerUrl, globalThis.location?.href) : new URL(WORKER_FILE, import.meta.url);
    const blob = new Blob([`import ${JSON.stringify(target.href)};`], { type: 'text/javascript' });
    return new Worker(URL.createObjectURL(blob), { type: 'module' });
  }
  if (options.workerUrl) return new Worker(options.workerUrl, { type: 'module' });
  return new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
}

function withTimeout<T>(p: Promise<T>, ms: number): Promise<T> {
  return new Promise((resolve, reject) => {
    const t = setTimeout(() => reject(new WorkerError(`the worker did not answer in ${ms} ms`)), ms);
    p.then(
      (v) => (clearTimeout(t), resolve(v)),
      (e) => (clearTimeout(t), reject(e)),
    );
  });
}
