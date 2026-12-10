import { describe, expect, it } from 'vitest';
import { memoryStorage, type PersonalEvent, type PersonalStorage, type Saved } from '../src/index.js';
import { startTest } from './support.js';

/** A storage that records what it was asked, over a memory store. */
function recorded(inner: PersonalStorage = memoryStorage()) {
  const saves: { marker: bigint; ok: boolean }[] = [];
  const aside: Uint8Array[] = [];
  const storage: PersonalStorage = {
    load: () => inner.load(),
    save: async (bytes, marker) => {
      const ok = await inner.save(bytes, marker);
      saves.push({ marker, ok });
      return ok;
    },
    clear: () => inner.clear(),
    keepAside: async (bytes) => void aside.push(bytes),
  };
  return { storage, saves, aside };
}

const events = (target: EventTarget) => {
  const seen: PersonalEvent[] = [];
  target.addEventListener('personal', (e) => seen.push((e as CustomEvent<PersonalEvent>).detail));
  return seen;
};

describe('the personal store', () => {
  it('restores a saved store whose clears the marker records', async () => {
    const shared = memoryStorage();
    const a = await startTest({ personal: shared });
    await a.personal.forget();
    await a.personal.learn({ committed: '', word: 'আমি', event: 'typed' });
    const bytes = await a.personal.export();
    await a.dispose();
    const b = await startTest({ personal: shared });
    expect((await b.personal.loaded()).restored).toBe(true);
    expect(await b.personal.export()).toEqual(bytes);
    await b.dispose();
  });

  it('keeps aside a saved store newer than its marker', async () => {
    const shared = memoryStorage();
    const a = await startTest({ personal: shared });
    await a.personal.forget();
    await a.personal.learn({ committed: '', word: 'আমি', event: 'typed' });
    const bytes = await a.personal.export();
    await a.dispose();
    const lost = memoryStorage();
    await lost.save(bytes, 0n);
    const b = await startTest({ personal: recorded(lost).storage });
    expect((await b.personal.loaded()).keptAside).toBe('PersonalStoreBeforeClear');
    await b.dispose();
  });

  it('learns, undoes once, and keeps what it learned across a restart', async () => {
    const { storage, saves } = recorded();
    const obadh = await startTest({ personal: storage });
    await obadh.ready(2);
    const receipt = await obadh.personal.learn({ committed: 'আমি ', word: 'ভালো', event: 'typed' });
    expect(receipt).toBeGreaterThan(0n);
    const second = await obadh.personal.learn({ committed: 'আমি ', word: 'ভালো', event: 'typed' });
    expect(await obadh.personal.unlearn(second)).toBe(true);
    expect(await obadh.personal.unlearn(second)).toBe(false);
    const bytes = await obadh.personal.export();
    await obadh.dispose();
    expect(saves.at(-1)).toEqual({ marker: 0n, ok: true });

    const again = await startTest({ personal: storage });
    expect(await again.personal.export()).toEqual(bytes);
    await again.dispose();
  });

  it('saves after a pause without waiting for dispose', async () => {
    const { storage, saves } = recorded();
    const obadh = await startTest({ personal: storage });
    await obadh.personal.learn({ committed: '', word: 'আমি', event: 'typed' });
    expect(saves).toHaveLength(0);
    await new Promise((r) => setTimeout(r, 1300));
    expect(saves).toEqual([{ marker: 0n, ok: true }]);
    await obadh.dispose();
    expect(saves).toHaveLength(1);
  });

  it('forgets: raises the marker, deletes the bytes, and drops learning not yet applied', async () => {
    const { storage } = recorded();
    const obadh = await startTest({ personal: storage });
    const seen = events(obadh);
    const empty = await obadh.personal.export();
    // Issued before the store has loaded, then dropped by forget.
    const early = obadh.personal.learn({ committed: '', word: 'আমি', event: 'typed' });
    const forgetting = obadh.personal.forget();
    await expect(early).rejects.toMatchObject({ name: 'AbortError' });
    await forgetting;
    expect(seen).toContainEqual({ cleared: true });
    const saved: Saved = await storage.load();
    expect(saved).toEqual({ bytes: null, marker: 1n });
    expect((await obadh.personal.export()).length).toBe(empty.length);
    await obadh.dispose();
  });

  it('never brings back a store another client cleared', async () => {
    const shared = memoryStorage();
    const a = await startTest({ personal: shared });
    const b = await startTest({ personal: shared });
    const seen = events(a);
    await a.personal.learn({ committed: '', word: 'আমি', event: 'typed' });
    await b.personal.forget();
    // A's snapshot is from before the clear: refused, and A clears itself.
    await a.personal.flush();
    expect(await shared.load()).toEqual({ bytes: null, marker: 1n });
    expect(seen).toContainEqual({ cleared: true });
    await a.personal.learn({ committed: '', word: 'তুমি', event: 'typed' });
    await a.personal.flush();
    const saved = await shared.load();
    expect([saved.marker, saved.bytes !== null]).toEqual([1n, true]);
    await a.dispose();
    await b.dispose();
  });

  it('keeps a corrupt store aside and starts empty', async () => {
    const inner = memoryStorage();
    await inner.save(new Uint8Array([1, 2, 3, 4]), 0n);
    const { storage, aside } = recorded(inner);
    const obadh = await startTest({ personal: storage });
    expect(await obadh.personal.loaded()).toEqual({
      restored: false,
      keptAside: 'PersonalStoreCorrupt',
      storageError: null,
      saving: true,
    });
    expect(aside).toEqual([new Uint8Array([1, 2, 3, 4])]);
    await obadh.dispose();
  });

  it('does not save over a store it could not read', async () => {
    const inner = memoryStorage();
    let saved = 0;
    const storage: PersonalStorage = {
      load: () => Promise.reject(new Error('disk on fire')),
      save: async (bytes, marker) => (saved++, inner.save(bytes, marker)),
      clear: () => inner.clear(),
    };
    const obadh = await startTest({ personal: storage });
    const load = await obadh.personal.loaded();
    expect([load.saving, load.storageError?.message]).toEqual([false, 'disk on fire']);
    await obadh.personal.learn({ committed: '', word: 'আমি', event: 'typed' });
    await obadh.dispose();
    expect(saved).toBe(0);
  });

  it('imports an exported store, and a snapshot from before a forget as an empty store', async () => {
    const obadh = await startTest({ personal: memoryStorage() });
    await obadh.personal.learn({ committed: '', word: 'আমি', event: 'typed' });
    const before = await obadh.personal.export();
    await obadh.personal.forget();
    const empty = await obadh.personal.export();
    await obadh.personal.import(before);
    // Empty at the marker (a store's bytes also carry a time, so compare what it holds).
    const imported = await obadh.personal.export();
    expect([imported.length, before.length > empty.length]).toEqual([empty.length, true]);
    await expect(obadh.personal.import(new Uint8Array(3))).rejects.toMatchObject({ name: 'PersonalStoreCorrupt' });
    const other = await startTest({ personal: null });
    await other.personal.learn({ committed: '', word: 'তুমি', event: 'typed' });
    await other.personal.forget();
    const after = await other.personal.export();
    await obadh.personal.import(after);
    expect(await obadh.personal.export()).toEqual(after);
    await obadh.dispose();
    await other.dispose();
  });
});
