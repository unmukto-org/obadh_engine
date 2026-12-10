import { expect, test, type Page } from '@playwright/test';

declare global {
  interface Window {
    obadh: import('../src/index.js').Obadh;
    lib: typeof import('../src/index.js');
    events: unknown[];
  }
}

/** Starts the library on `page` with the test bundle; resolves the mode. */
async function startOn(page: Page, options: Record<string, unknown> = {}): Promise<string> {
  await page.goto('/');
  return page.evaluate(async ([options, client]) => {
    window.lib = await import('/dist/index.js' as string);
    const models = await (await fetch(`/models/manifest.json?client=${client}`)).json();
    window.events = [];
    window.obadh = await window.lib.start({ models, ...options });
    for (const type of ['parts', 'personal', 'failure']) {
      window.obadh.addEventListener(type, (e) => window.events.push({ type, detail: String(JSON.stringify((e as CustomEvent).detail)) }));
    }
    return window.obadh.mode;
  }, [options, client()] as const);
}

/** This test's id for the server's request log. */
const client = () => test.info().testId;
const requests = async (page: Page) => (await page.request.get(`/__requests?client=${client()}`)).json() as Promise<string[]>;
const reset = (page: Page) => page.request.get(`/__reset?client=${client()}`);

test.beforeEach(async ({ page }) => {
  await reset(page);
});

test('runs the engine in a worker with both tiers', async ({ page }) => {
  expect(await startOn(page)).toBe('worker');
  const result = await page.evaluate(async () => {
    const o = window.obadh;
    const preview = o.preview('ami');
    const smiley = o.smiley('<৩', { banglaDigits: true }).emoji;
    await o.ready(2);
    const s = o.session();
    const ranked = await s.rank({ committed: '', keys: 'ami', revision: 1 });
    const next = await s.suggest({ committed: 'আমি ' });
    return {
      preview,
      smiley,
      literal: ranked.items.find((i) => i.literal)?.text,
      generation: ranked.generation,
      parts: o.parts,
      fingerprint: typeof o.fingerprint,
      words: next.words.length,
    };
  });
  expect(result).toEqual({
    preview: 'আমি',
    smiley: '❤️',
    literal: 'আমি',
    generation: 2,
    parts: {
      lexicon: 'Ok',
      loanwords: 'Ok',
      transliteration: 'NotSupplied',
      languageModel: 'Ok',
      ranker: 'Ok',
      wordEmoji: 'NotSupplied',
    },
    fingerprint: 'bigint',
    words: 3,
  });
});

test('starts the second time from the cache, without the network', async ({ playwright, browserName }, info) => {
  // A persistent profile: an ephemeral WebKit session does not keep Cache Storage across navigations.
  const context = await playwright[browserName].launchPersistentContext(info.outputPath('profile'), { baseURL: 'http://127.0.0.1:4173' });
  const page = context.pages()[0] ?? (await context.newPage());
  await startOn(page);
  await page.evaluate(() => window.obadh.ready(2));
  expect((await requests(page)).sort()).toEqual(['bn.fst', 'en_bn_loanwords.fst', 'obadh-lm.obnlm', 'ranker.obrank']);
  await reset(page);
  await startOn(page);
  await page.evaluate(() => window.obadh.ready(2));
  expect(await requests(page)).toEqual([]);
  await context.close();
});

test('keeps learning across a reload, in IndexedDB', async ({ page }) => {
  await startOn(page);
  const bytes = await page.evaluate(async () => {
    await window.obadh.personal.learn({ committed: 'আমি ', word: 'ভালো', event: 'typed' });
    await window.obadh.personal.flush();
    return Array.from(await window.obadh.personal.export());
  });
  await startOn(page);
  const after = await page.evaluate(async () => ({
    load: await window.obadh.personal.loaded(),
    bytes: Array.from(await window.obadh.personal.export()),
  }));
  expect(after.load).toEqual({ restored: true, keptAside: null, storageError: null, saving: true });
  expect(after.bytes.length).toBe(bytes.length);
});

test('a forget in one tab clears every tab and is never undone by a later save', async ({ context }) => {
  const a = await context.newPage();
  const b = await context.newPage();
  await startOn(a);
  await startOn(b);
  const learned = await a.evaluate(async () => {
    await window.obadh.personal.learn({ committed: '', word: 'আমি', event: 'typed' });
    return (await window.obadh.personal.export()).length;
  });
  const empty = await b.evaluate(async () => {
    await window.obadh.personal.forget();
    return (await window.obadh.personal.export()).length;
  });
  expect(learned).toBeGreaterThan(empty);
  await expect.poll(() => a.evaluate(() => window.events.filter((e) => (e as { type: string }).type === 'personal').length)).toBe(1);
  // A's debounced save, from before the clear, must not bring the word back.
  await a.evaluate(() => window.obadh.personal.flush());
  const c = await context.newPage();
  await startOn(c);
  const store = await c.evaluate(async () => (await window.obadh.personal.export()).length);
  expect(store).toBe(empty);
});

test('starts the worker from a blob module', async ({ page }) => {
  expect(await startOn(page, { worker: 'blob' })).toBe('worker');
  const result = await page.evaluate(async () => {
    await window.obadh.ready(1);
    const r = await window.obadh.session().rank({ committed: '', keys: 'bhalo' });
    return [r.items.find((i) => i.literal)?.text, window.obadh.preview('bhalo'), r.generation];
  });
  expect(result).toEqual(['ভাল', 'ভাল', 1]);
});

test('refuses a tampered wasm', async ({ page }) => {
  await page.goto('/');
  const error = await page.evaluate(async () => {
    const lib = await import('/dist/index.js' as string);
    const tampered: typeof fetch = async (input, init) => {
      const r = await fetch(input, init?.integrity ? {} : init);
      const b = new Uint8Array(await r.arrayBuffer());
      b[b.length - 1]! ^= 1;
      return init?.integrity ? fetch(URL.createObjectURL(new Blob([b])), { integrity: init.integrity }) : new Response(b);
    };
    return lib.start({ models: false, fetch: tampered }).then(
      () => 'started',
      (e: Error) => e.name,
    );
  });
  expect(error).toBe('TypeError');
});
