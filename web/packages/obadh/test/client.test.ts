import { describe, expect, it } from 'vitest';
import { DownloadError, IntegrityError, ObadhError, type PartsEvent, type Progress } from '../src/index.js';
import { bundle, manifestOf, serve, startTest } from './support.js';

describe('start and tiers', () => {
  it('previews before any model and activates both tiers in order', async () => {
    const tiers: PartsEvent[] = [];
    const obadh = await startTest();
    obadh.addEventListener('parts', (e) => tiers.push((e as CustomEvent<PartsEvent>).detail));
    expect(obadh.mode).toBe('main-thread');
    expect(obadh.preview('ami')).toBe('আমি');
    await obadh.ready(2);
    expect(tiers.map((t) => [t.tier, t.activated])).toEqual([
      [1, true],
      [2, true],
    ]);
    expect(obadh.tier).toBe(2);
    expect(obadh.parts).toEqual({
      lexicon: 'Ok',
      loanwords: 'Ok',
      transliteration: 'NotSupplied',
      languageModel: 'Ok',
      ranker: 'Ok',
      wordEmoji: 'NotSupplied',
    });
    expect(typeof obadh.fingerprint).toBe('bigint');
    await obadh.dispose();
  });

  it('answers smileys before any model', async () => {
    const obadh = await startTest({ models: false });
    expect(obadh.smiley(':)')).toEqual({ emoji: '😃', longer: false });
    expect(obadh.smiley(':')).toEqual({ emoji: null, longer: true });
    expect(obadh.smiley('<৩')).toEqual({ emoji: null, longer: false });
    expect(obadh.smiley('<৩', { banglaDigits: true })).toEqual({ emoji: '❤️', longer: false });
    expect(obadh.smiley('bangla')).toEqual({ emoji: null, longer: false });
    await obadh.dispose();
  });

  it('loads the word emoji file only when asked', async () => {
    const files = bundle();
    const without = serve(files);
    const plain = await startTest({ fetch: without.fetch });
    await plain.ready(1);
    expect(without.requests).not.toContain('bn_emoji.bin');
    expect(plain.parts?.wordEmoji).toBe('NotSupplied');
    expect(await plain.wordEmoji('আমি')).toEqual({ words: 0, emoji: [] });
    await plain.dispose();

    const asked = serve(files);
    const obadh = await startTest({ fetch: asked.fetch, wordEmoji: true });
    await obadh.ready(1);
    expect(asked.requests).toContain('bn_emoji.bin');
    expect(obadh.parts?.wordEmoji).toBe('Ok');
    expect(await obadh.wordEmoji(' আমি ')).toEqual({ words: 1, emoji: ['🙋', '🙋‍♂️', '🙋‍♀️'] });
    expect(await obadh.wordEmoji('আজ শুভ জন্মদিন')).toEqual({ words: 2, emoji: ['🎂', '🎉'] });
    expect(await obadh.wordEmoji('জন্মদিন। শুভ')).toEqual({ words: 1, emoji: ['✨'] });
    expect(await obadh.wordEmoji('xyz')).toEqual({ words: 0, emoji: [] });
    // Text of any length: the end is read, and a word the 4,096-byte window cuts is not.
    expect(await obadh.wordEmoji(`${'a'.repeat(5000)} শুভ কামনা`)).toEqual({ words: 2, emoji: ['🍀'] });
    // The window starts exactly at শুভ (25 bytes of শুভ কামনা, then spaces to 4,096): inside a
    // longer word it is not read, after a space it is.
    const tail = `শুভ কামনা${' '.repeat(4096 - 25)}`;
    expect(await obadh.wordEmoji(`${'ক'.repeat(100)}${tail}`)).toEqual({ words: 0, emoji: [] });
    expect(await obadh.wordEmoji(`${'ক'.repeat(100)} ${tail}`)).toEqual({ words: 2, emoji: ['🍀'] });
    await obadh.dispose();
  });

  it('answers with the literal alone before tier 1', async () => {
    const obadh = await startTest({ models: false });
    const s = obadh.session();
    const r = await s.rank({ committed: '', keys: 'ami', revision: 7 });
    expect(r.items.map((i) => [i.text, i.literal])).toEqual([['আমি', true]]);
    expect([r.noModel, r.generation, r.revision]).toEqual([true, 0, 7]);
    expect((await s.suggest({ committed: 'আমি ' })).words).toEqual([]);
    await expect(s.score({ committed: '', words: ['আমি'] })).rejects.toMatchObject({ name: 'NoModel' });
    await expect(obadh.ready(1)).rejects.toThrow('started without models');
    await obadh.dispose();
  });

  it('keeps the preview equal to the ranked literal', async () => {
    const obadh = await startTest();
    await obadh.ready(2);
    const s = obadh.session();
    for (const keys of ['ami', 'bhalo', 'kemon', 'achho', 'bangla', 'ttt', 'ki']) {
      const r = await s.rank({ committed: '', keys });
      expect(r.items.filter((i) => i.literal).map((i) => i.text)).toEqual([obadh.preview(keys)]);
      expect(r.generation).toBe(2);
    }
    await obadh.dispose();
  });

  it('waits for loadFullModel when told to', async () => {
    const obadh = await startTest({ fullModel: 'later' });
    await obadh.ready(1);
    let second = false;
    void obadh.ready(2).then(() => (second = true));
    await new Promise((r) => setTimeout(r, 50));
    expect([obadh.tier, second]).toEqual([1, false]);
    obadh.loadFullModel();
    await obadh.ready(2);
    expect(obadh.tier).toBe(2);
    await obadh.dispose();
  });

  it('reports progress against the manifest sizes', async () => {
    const files = bundle();
    const seen = new Map<string, Progress>();
    const obadh = await startTest({ wordEmoji: true });
    obadh.addEventListener('progress', (e) => {
      const p = (e as CustomEvent<Progress>).detail;
      seen.set(p.file, p);
    });
    await obadh.ready(2);
    for (const [name, b] of files) expect(seen.get(name)).toEqual({ file: name, loaded: b.length, total: b.length });
    await obadh.dispose();
  });
});

describe('downloads', () => {
  it('refuses a file whose hash differs, and keeps tier 1 off', async () => {
    const files = bundle();
    const manifest = manifestOf(files);
    const lexicon = manifest.files.find((f) => f.name === 'bn.fst')!;
    lexicon.sha256 = '0'.repeat(64);
    const obadh = await startTest({ models: manifest });
    const error = await obadh.ready(1).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(IntegrityError);
    expect(error).toMatchObject({ file: 'bn.fst', expected: '0'.repeat(64) });
    const tier2 = await obadh.ready(2).catch((e: unknown) => e);
    expect(tier2).toBeInstanceOf(Error);
    expect((tier2 as Error).cause).toBe(error);
    expect(obadh.tier).toBe(0);
    await obadh.dispose();
  });

  it('stops the rest of a tier when one file fails, with no progress after the failure', async () => {
    const files = bundle();
    const served = serve(files, (name) => (name === 'bn.fst' ? new Response(null, { status: 404 }) : null));
    let aborted = false;
    const fetcher = async (input: RequestInfo | URL, init?: RequestInit) => {
      if (!String(input).endsWith('/en_bn_loanwords.fst')) return served.fetch(input, init);
      init?.signal?.addEventListener('abort', () => (aborted = true));
      const bytes = files.get('en_bn_loanwords.fst')!;
      let at = 0;
      const body = new ReadableStream<Uint8Array>({
        async pull(c) {
          await new Promise((r) => setTimeout(r, 2));
          if (at >= bytes.length) return c.close();
          c.enqueue(bytes.slice(at, at + 4));
          at += 4;
        },
      });
      return new Response(body, { status: 200 });
    };
    const events: string[] = [];
    const obadh = await startTest({ fetch: fetcher as typeof fetch });
    obadh.addEventListener('progress', (e) => events.push(`progress ${(e as CustomEvent<Progress>).detail.file}`));
    obadh.addEventListener('parts', (e) => events.push(`parts ${(e as CustomEvent<PartsEvent>).detail.tier}`));
    const error = await obadh.ready(1).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(DownloadError);
    expect(error).toMatchObject({ file: 'bn.fst', httpStatus: 404 });
    const tier2 = await obadh.ready(2).catch((e: unknown) => e);
    expect((tier2 as Error).cause).toBe(error);
    await new Promise((r) => setTimeout(r, 50));
    expect(aborted).toBe(true);
    expect(events.slice(events.indexOf('parts 1'))).toEqual(['parts 1', 'parts 2']);
    await obadh.dispose();
  });

  it('stops a download that passes its declared size', async () => {
    const files = bundle();
    const bigger = new Uint8Array(files.get('bn.fst')!.length + 1);
    const served = serve(files, (name) => (name === 'bn.fst' ? bigger : null));
    const obadh = await startTest({ fetch: served.fetch });
    const error = await obadh.ready(1).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(DownloadError);
    expect(String((error as Error).message)).toContain('more than the manifest');
    expect(served.requests.filter((r) => r === 'bn.fst')).toHaveLength(1);
    await obadh.dispose();
  });

  it('retries a server error and a dropped connection, not a 404', async () => {
    const files = bundle();
    const served = serve(files, (name, attempt) => {
      if (name === 'bn.fst' && attempt === 1) return new Response(null, { status: 503 });
      if (name === 'bn.fst' && attempt === 2) return files.get('bn.fst')!.slice(0, 100);
      return null;
    });
    const obadh = await startTest({ fetch: served.fetch });
    await obadh.ready(1);
    expect(served.requests.filter((r) => r === 'bn.fst')).toHaveLength(3);
    await obadh.dispose();

    const missing = serve(files, (name) => (name === 'en_bn_loanwords.fst' ? new Response(null, { status: 404 }) : null));
    const again = await startTest({ fetch: missing.fetch });
    await expect(again.ready(1)).rejects.toMatchObject({ name: 'DownloadError', httpStatus: 404 });
    expect(missing.requests.filter((r) => r === 'en_bn_loanwords.fst')).toHaveLength(1);
    await again.dispose();
  });

  it('stops on the caller signal', async () => {
    const controller = new AbortController();
    const reason = new Error('stop');
    controller.abort(reason);
    const obadh = await startTest({ signal: controller.signal });
    await expect(obadh.ready(1)).rejects.toBe(reason);
    expect(obadh.preview('ami')).toBe('আমি');
    await obadh.dispose();
  });

  it('keeps tier 1 when tier 2 does not load', async () => {
    const files = bundle();
    files.set('obadh-lm.obnlm', new TextEncoder().encode('not a language model'));
    const obadh = await startTest({ models: manifestOf(files), fetch: serve(files).fetch });
    await obadh.ready(1);
    const error = await obadh.ready(2).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ObadhError);
    expect(error).toMatchObject({ name: 'InvalidArtifact' });
    expect(obadh.tier).toBe(1);
    expect(obadh.parts?.languageModel).toBe('NotSupplied');
    const r = await obadh.session().rank({ committed: '', keys: 'ami' });
    expect(r.generation).toBe(1);
    await obadh.dispose();
  });
});

describe('sessions', () => {
  it('lets a new query supersede a queued one', async () => {
    const obadh = await startTest();
    await obadh.ready(2);
    const s = obadh.session();
    const a = s.rank({ committed: '', keys: 'a', revision: 1 });
    const b = s.rank({ committed: '', keys: 'am', revision: 2 });
    const c = s.rank({ committed: '', keys: 'ami', revision: 3 });
    await expect(a).resolves.toMatchObject({ revision: 1 });
    await expect(b).rejects.toMatchObject({ name: 'AbortError' });
    await expect(c).resolves.toMatchObject({ revision: 3 });
    // Another session's queries are its own.
    const other = obadh.session();
    const [x, y] = await Promise.all([s.suggest({ committed: 'আমি ' }), other.suggest({ committed: 'আমি ' })]);
    expect(x.words).toEqual(y.words);
    await obadh.dispose();
  });

  it('gives the gate list in gate mode', async () => {
    const obadh = await startTest();
    await obadh.ready(2);
    const r = await obadh.session().rank({ committed: '', keys: 'ami', gate: 3 });
    expect(Array.isArray(r.gate)).toBe(true);
    expect(r.gate!.length).toBeLessThanOrEqual(3);
    expect(await obadh.detailed('ami', 3)).toEqual(r.gate);
    await obadh.dispose();
  });

  it('rejects everything after dispose', async () => {
    const obadh = await startTest();
    await obadh.ready(1);
    const s = obadh.session();
    await obadh.dispose();
    await expect(s.rank({ committed: '', keys: 'ami' })).rejects.toMatchObject({ name: 'AbortError' });
    await expect(obadh.personal.learn({ committed: '', word: 'আমি', event: 'typed' })).rejects.toMatchObject({
      name: 'AbortError',
    });
  });

  it('passes engine refusals through as ObadhError', async () => {
    const obadh = await startTest();
    await obadh.ready(2);
    const words = Array.from({ length: 65 }, () => 'আমি');
    const error = await obadh.session().score({ committed: '', words }).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ObadhError);
    expect(error).toMatchObject({ name: 'InputTooLong', status: 5 });
    expect(() => obadh.preview('\ud800')).toThrow(ObadhError);
    await obadh.dispose();
  });
});
