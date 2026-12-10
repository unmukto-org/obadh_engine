// Where the personal store is kept between visits (docs/design/web-1.0.md, 2.5). The clear marker
// is the app's record of its last clear: a save carries the marker of the snapshot it saves and is
// refused when a clear happened after it, so a forgotten store never comes back.
import { StorageError } from './errors.js';

export interface Saved {
  /** The store's bytes from `export()`, or `null` when nothing is saved. */
  bytes: Uint8Array | null;
  /** The last clear marker, `0n` before any clear. */
  marker: bigint;
}

/**
 * Storage for the personal store. `save` must compare and save as one step: refuse (resolve
 * `false`) when the stored marker is above `marker`. A storage that only one client ever writes
 * can compare without a lock.
 */
export interface PersonalStorage {
  load(): Promise<Saved>;
  save(bytes: Uint8Array, marker: bigint): Promise<boolean>;
  /** Raises the marker, deletes the saved bytes and any copy kept aside; resolves the new marker. */
  clear(): Promise<bigint>;
  /** Keeps bytes that could not be imported (a corrupt or newer store) apart from the store. */
  keepAside?(bytes: Uint8Array): Promise<void>;
  /** Calls `onClear` when another client clears the store; returns the unsubscribe function. */
  subscribe?(onClear: (marker: bigint) => void): () => void;
}

/** A store kept in memory only, for tests and for pages that keep nothing between visits. */
export function memoryStorage(): PersonalStorage {
  let saved: Saved = { bytes: null, marker: 0n };
  return {
    load: async () => ({ bytes: saved.bytes && saved.bytes.slice(), marker: saved.marker }),
    save: async (bytes, marker) => {
      if (saved.marker > marker) return false;
      saved = { bytes: bytes.slice(), marker: saved.marker };
      return true;
    },
    clear: async () => {
      saved = { bytes: null, marker: saved.marker + 1n };
      return saved.marker;
    },
  };
}

const DB = 'obadh';
const STORE = 'personal';
const LOCK = 'obadh-personal';
const CHANNEL = 'obadh-personal';

/**
 * The store in IndexedDB, shared by every tab of the origin: writes are serialized with a Web Lock
 * and each one checks the marker inside its transaction; a clear tells the other tabs on a
 * `BroadcastChannel`.
 */
export function indexedDbStorage(): PersonalStorage {
  if (typeof indexedDB === 'undefined') throw new StorageError('IndexedDB is not available here');
  let db: Promise<IDBDatabase> | null = null;
  const open = () =>
    (db ??= new Promise<IDBDatabase>((resolve, reject) => {
      const r = indexedDB.open(DB, 1);
      r.onupgradeneeded = () => r.result.createObjectStore(STORE);
      r.onsuccess = () => resolve(r.result);
      r.onerror = () => reject(new StorageError('the personal store could not be opened', r.error));
      r.onblocked = () => reject(new StorageError('the personal store is blocked by another tab'));
    }).catch((e) => {
      db = null;
      throw e;
    }));

  // One transaction; `body` issues its requests synchronously from callbacks so it stays active.
  const transact = <T>(mode: IDBTransactionMode, body: (s: IDBObjectStore, done: (v: T) => void) => void) =>
    open().then(
      (d) =>
        new Promise<T>((resolve, reject) => {
          const tx = d.transaction(STORE, mode);
          let value: T;
          body(tx.objectStore(STORE), (v) => (value = v));
          tx.oncomplete = () => resolve(value);
          tx.onabort = tx.onerror = () => reject(new StorageError('a personal store transaction failed', tx.error));
        }),
    );

  const locked = <T>(f: () => Promise<T>): Promise<T> =>
    typeof navigator !== 'undefined' && navigator.locks ? navigator.locks.request(LOCK, f) : f();

  const marker = (v: unknown) => (typeof v === 'string' && /^\d+$/.test(v) ? BigInt(v) : 0n);

  return {
    load: () =>
      transact<Saved>('readonly', (s, done) => {
        const m = s.get('marker');
        const b = s.get('bytes');
        b.onsuccess = () => done({ bytes: b.result instanceof Uint8Array ? b.result : null, marker: marker(m.result) });
      }),
    save: (bytes, snapshot) =>
      locked(() =>
        transact<boolean>('readwrite', (s, done) => {
          const m = s.get('marker');
          m.onsuccess = () => {
            if (marker(m.result) > snapshot) return done(false);
            s.put(bytes, 'bytes');
            done(true);
          };
        }),
      ),
    clear: () =>
      locked(async () => {
        const next = await transact<bigint>('readwrite', (s, done) => {
          const m = s.get('marker');
          m.onsuccess = () => {
            const value = marker(m.result) + 1n;
            s.put(value.toString(), 'marker');
            s.delete('bytes');
            s.delete(IDBKeyRange.bound('aside:', 'aside:￿'));
            done(value);
          };
        });
        if (typeof BroadcastChannel !== 'undefined') {
          const c = new BroadcastChannel(CHANNEL);
          c.postMessage({ clear: next.toString() });
          c.close();
        }
        return next;
      }),
    keepAside: (bytes) =>
      locked(() =>
        transact<void>('readwrite', (s, done) => {
          s.put(bytes, `aside:${Date.now()}`);
          done();
        }),
      ),
    subscribe: (onClear) => {
      if (typeof BroadcastChannel === 'undefined') return () => undefined;
      const c = new BroadcastChannel(CHANNEL);
      c.onmessage = (e: MessageEvent<{ clear?: unknown }>) => {
        const m = marker(e.data?.clear);
        if (m > 0n) onClear(m);
      };
      return () => c.close();
    },
  };
}
