import { expect, test, type Page } from '@playwright/test';

declare global {
  interface Window {
    obadh: import('../src/index.js').Obadh;
    field: import('../src/input/index.js').ObadhField;
    attachTo: (selector: string, options?: Record<string, unknown>) => void;
    seen: string[];
  }
}

/**
 * Starts the library with the test bundle (both tiers loaded) and `start` options, puts `html` in
 * the page and attaches to its first field with `options`. In the test bundle, `ani` types আনি, a
 * rare word the gate replaces with আমি, and `server` is an exact loanword (সার্ভার); its word
 * emoji file has আমি 🙋, শুভ ✨ and শুভ কামনা 🍀.
 */
async function setup(
  page: Page,
  options: Record<string, unknown> = {},
  html = '<textarea id="field"></textarea>',
  start: Record<string, unknown> = {},
) {
  await page.goto('/');
  await page.evaluate(
    async ([options, html, client, start]) => {
      const lib = await import('/dist/index.js' as string);
      const input = await import('/dist/input/index.js' as string);
      input.defineObadhBar();
      document.body.innerHTML = `${html}<obadh-bar id="bar"></obadh-bar>`;
      const models = await (await fetch(`/models/manifest.json?client=${client}`)).json();
      window.obadh = await lib.start({ models, personal: null, ...start });
      await window.obadh.ready(2);
      window.seen = [];
      window.attachTo = (selector, extra = {}) => {
        const el = document.querySelector(selector) as HTMLTextAreaElement;
        el.addEventListener('input', () => window.seen.push(el.value));
        window.field = input.attach(el, window.obadh, { bar: document.getElementById('bar'), ...options, ...extra });
      };
      window.attachTo('#field');
    },
    [options, html, test.info().testId, start] as const,
  );
  await page.focus('#field');
}

const value = (page: Page) => page.$eval('#field', (el) => (el as HTMLTextAreaElement).value);
const preview = (page: Page, keys: string) => page.evaluate((k) => window.obadh.preview(k), keys);
const options = (page: Page) => page.$$eval('#bar [role=option]', (els) => els.map((e) => e.textContent));
/** Waits until the engine's answer for the open word is in. */
const answered = (page: Page) =>
  expect.poll(() => page.evaluate(() => window.field.open?.protection != null)).toBe(true);

test('types each word as its literal and commits it at a space', async ({ page }) => {
  await setup(page);
  await page.keyboard.type('ami');
  expect(await value(page)).toBe(await preview(page, 'ami'));
  await answered(page);
  const offered = await options(page);
  expect(offered[0]).toBe('আমি');
  expect(offered.length).toBeGreaterThan(1);
  await page.keyboard.type(' bhalo');
  expect(await value(page)).toBe(`আমি ${await preview(page, 'bhalo')}`);
  // A controlled field sees every edit through `input`.
  expect(await page.evaluate(() => window.seen.at(-1))).toBe(await value(page));
});

test('offers corrections without replacing by default', async ({ page }) => {
  await setup(page);
  await page.keyboard.type('ani');
  await answered(page);
  expect(await options(page)).toContain('আমি');
  await page.keyboard.type(' ');
  expect(await value(page)).toBe('আনি ');
});

test('replaces through the gate when asked, and a backspace undoes it', async ({ page }) => {
  await setup(page, { autoReplace: true });
  await page.keyboard.type('ani');
  await answered(page);
  expect(await page.evaluate(() => window.field.open?.replacement)).toBe('আমি');
  await page.keyboard.type(' ');
  expect(await value(page)).toBe('আমি ');
  await page.keyboard.press('Backspace');
  expect(await value(page)).toBe('আনি');
  // The undo protects the restored word, so it is never replaced again.
  await expect.poll(() => page.evaluate(() => window.obadh.personal.isProtected('আনি'))).toBe(true);
  await page.keyboard.type(' ani');
  await answered(page);
  expect(await page.evaluate(() => window.field.open?.replacement)).toBe(null);
});

test('commits an exact loanword when replacing', async ({ page }) => {
  await setup(page, { autoReplace: true });
  await page.keyboard.type('server');
  await answered(page);
  expect(await options(page)).toEqual(expect.arrayContaining(['সার্ভার']));
  expect(await page.$eval('#bar [data-quoted]', (e) => e.textContent)).toBe(`“${await preview(page, 'server')}”`);
  await page.keyboard.type(' ');
  expect(await value(page)).toBe('সার্ভার ');
});

test('a commit before the answer keeps the literal', async ({ page }) => {
  await setup(page, { autoReplace: true });
  // One insertion: no answer can arrive between its keys.
  await page.keyboard.insertText('ani ');
  expect(await value(page)).toBe('আনি ');
});

test('shows the keys under the word and reports them with the commit', async ({ page }) => {
  await setup(page, { showKeys: true });
  await page.evaluate(() => window.field.addEventListener('commit', (e) => window.seen.push(JSON.stringify((e as CustomEvent).detail))));
  await page.keyboard.type('ami');
  expect(await page.$eval('#bar [data-kind=literal] [data-part=detail]', (e) => e.textContent)).toBe('ami');
  await page.keyboard.type(' ');
  expect(await page.evaluate(() => window.seen.at(-1))).toBe(JSON.stringify({ word: 'আমি', by: 'literal', keys: 'ami' }));
});

test('backspace in the open word deletes a key', async ({ page }) => {
  await setup(page);
  await page.keyboard.type('amii');
  await page.keyboard.press('Backspace');
  expect(await value(page)).toBe('আমি');
  expect(await page.evaluate(() => window.field.open?.keys)).toBe('ami');
});

test('down enters the list on the first correction; Enter takes the entry', async ({ page }) => {
  await setup(page);
  await page.keyboard.type('ami');
  await answered(page);
  const offered = await options(page);
  const kinds = await page.$$eval('#bar [role=option]', (els) => els.map((el) => el.getAttribute('data-kind')));
  const first = Math.max(0, kinds.findIndex((k) => k !== 'literal'));
  await page.keyboard.press('ArrowDown');
  const active = await page.$eval('#field', (el) => el.getAttribute('aria-activedescendant'));
  expect(await page.evaluate((id) => document.getElementById(id!)?.textContent, active)).toBe(offered[first]);
  await page.keyboard.press('Enter');
  expect(await value(page)).toBe(`${offered[first]} `);
  expect(await page.evaluate(() => document.activeElement?.id)).toBe('field');
});

test('down enters the list, left and right move along it, up leaves it', async ({ page }) => {
  await setup(page);
  await page.keyboard.type('ami');
  await answered(page);
  const activeText = () =>
    page.$eval('#field', (el) => {
      const id = el.getAttribute('aria-activedescendant');
      return id ? document.getElementById(id)?.textContent ?? null : null;
    });
  const caret = () => page.$eval('#field', (el) => (el as HTMLTextAreaElement).selectionStart);
  // Outside the list the arrows move the caret.
  await page.keyboard.press('ArrowLeft');
  expect(await activeText()).toBe(null);
  expect(await caret()).toBeLessThan(3);
  await page.keyboard.press('End');
  await page.keyboard.type('i');
  await answered(page);
  const offered = await options(page);
  const kinds = await page.$$eval('#bar [role=option]', (els) => els.map((el) => el.getAttribute('data-kind')));
  const first = Math.max(0, kinds.findIndex((k) => k !== 'literal'));
  await page.keyboard.press('ArrowDown');
  expect(await activeText()).toBe(offered[first]);
  await page.keyboard.press('ArrowDown');
  expect(await activeText()).toBe(offered[first]);
  await page.keyboard.press('ArrowRight');
  expect(await activeText()).toBe(offered[Math.min(first + 1, offered.length - 1)]);
  for (let i = 0; i < offered.length; i++) await page.keyboard.press('ArrowLeft');
  expect(await activeText()).toBe(offered[0]);
  for (let i = 0; i < offered.length + 1; i++) await page.keyboard.press('ArrowRight');
  expect(await activeText()).toBe(offered[offered.length - 1]);
  const at = await caret();
  await page.keyboard.press('ArrowUp');
  expect(await activeText()).toBe(null);
  expect(await caret()).toBe(at);
});

test('the space bar takes the highlighted entry, and the word as typed otherwise', async ({ page }) => {
  await setup(page);
  await page.keyboard.type('ami');
  await answered(page);
  const offered = await options(page);
  const kinds = await page.$$eval('#bar [role=option]', (els) => els.map((el) => el.getAttribute('data-kind')));
  const first = Math.max(0, kinds.findIndex((k) => k !== 'literal'));
  await page.keyboard.press('ArrowDown');
  await page.keyboard.press(' ');
  expect(await value(page)).toBe(`${offered[first]} `);
  await page.keyboard.type('ami ');
  expect(await value(page)).toBe(`${offered[first]} আমি `);
});

test('digits type (as Bangla digits) unless the list is active, and Escape closes it', async ({ page }) => {
  await setup(page);
  await page.keyboard.type('ami');
  await answered(page);
  const offered = await options(page);
  await page.keyboard.press('ArrowDown');
  await page.keyboard.press('2');
  expect(await value(page)).toBe(`${offered[1]} `);
  await page.keyboard.type('ami');
  await answered(page);
  await page.keyboard.press('ArrowDown');
  await page.keyboard.press('Escape');
  expect(await page.$eval('#field', (el) => el.hasAttribute('aria-activedescendant'))).toBe(false);
  await page.keyboard.press('Enter');
  await page.keyboard.type('1');
  expect(await value(page)).toBe(`${offered[1]} আমি\n১`);
  await expect.poll(() => options(page)).toEqual(['১', '1']);
});

test('a tap takes the entry and keeps the focus', async ({ page }) => {
  await setup(page);
  await page.keyboard.type('ani');
  await answered(page);
  await page.click('#bar [role=option]:text-is("আমি")');
  expect(await value(page)).toBe('আমি ');
  expect(await page.evaluate(() => document.activeElement?.id)).toBe('field');
});

test('smart punctuation and the double space', async ({ page }) => {
  await setup(page);
  await page.keyboard.type('ami  "ami" --');
  expect(await value(page)).toBe('আমি। \u201cআমি\u201d \u2014');
});

test('Return in a single-line field commits before the form submits', async ({ page }) => {
  await setup(page, { autoReplace: true }, '<form><input id="field"></form>');
  await page.evaluate(() =>
    document.querySelector('form')!.addEventListener('submit', (e) => {
      e.preventDefault();
      window.seen.push(`submitted ${(document.getElementById('field') as HTMLInputElement).value}`);
    }),
  );
  await page.keyboard.type('server');
  await answered(page);
  await page.keyboard.press('Enter');
  expect(await page.evaluate(() => window.seen.at(-1))).toBe('submitted সার্ভার');
  expect(await page.$eval('#field', (el) => [el.getAttribute('role'), el.getAttribute('aria-controls')])).toEqual(['combobox', 'bar']);
});

test('an outside change ends the open word', async ({ page }) => {
  await setup(page);
  await page.keyboard.type('ami');
  await page.$eval('#field', (el) => {
    const t = el as HTMLTextAreaElement;
    t.value = 'ভালো ';
    t.setSelectionRange(5, 5);
  });
  await page.keyboard.type('ami');
  expect(await value(page)).toBe('ভালো আমি');
  expect(await page.evaluate(() => window.field.open?.keys)).toBe('ami');
});

test('a word a keyboard inserts whole is typed key by key', async ({ page }) => {
  await setup(page);
  await page.keyboard.insertText('ami');
  expect(await value(page)).toBe('আমি');
  expect(await page.evaluate(() => window.field.open?.keys)).toBe('ami');
});

test("the browser's undo and redo step through what was typed", async ({ page }) => {
  await setup(page);
  await page.keyboard.type('ami bhalo');
  const typed = await value(page);
  await page.keyboard.press('ControlOrMeta+z');
  const undone = await value(page);
  expect(undone).not.toBe(typed);
  // Undo returns to a state the field had while typing, never to a mix of states.
  expect(['', ...(await page.evaluate(() => window.seen))]).toContain(undone);
  await page.keyboard.press(process.platform === 'darwin' ? 'Meta+Shift+z' : 'Control+y');
  expect(await value(page)).toBe(typed);
  // Typing goes on from the field as it is.
  await page.keyboard.type(' ache');
  expect(await value(page)).toBe(`${typed} ${await preview(page, 'ache')}`);
});

test('leaves fields that do not take Bangla alone', async ({ page }) => {
  await setup(page, {}, '<input id="field" type="email">');
  await page.keyboard.type('ami@example.org');
  expect(await value(page)).toBe('ami@example.org');
  expect(await page.$eval('#field', (el) => el.getAttributeNames().sort())).toEqual(['id', 'type']);
});

test('detach restores the field', async ({ page }) => {
  await setup(page, {}, '<textarea id="field" spellcheck="true"></textarea>');
  const during = await page.$eval('#field', (el) => [el.getAttribute('spellcheck'), el.getAttribute('autocapitalize')]);
  expect(during).toEqual(['false', 'off']);
  await page.evaluate(() => window.field.detach());
  expect(await page.$eval('#field', (el) => el.getAttributeNames().sort())).toEqual(['id', 'spellcheck']);
  expect(await page.$eval('#field', (el) => el.getAttribute('spellcheck'))).toBe('true');
  await page.keyboard.type('ami');
  expect(await value(page)).toBe('ami');
});

test("a phone keyboard's composed word becomes keys when it ends", async ({ page, browserName }) => {
  test.skip(browserName !== 'chromium', 'the composition is driven through the Chrome DevTools Protocol');
  await setup(page);
  const cdp = await page.context().newCDPSession(page);
  for (const text of ['a', 'am', 'ami']) {
    await cdp.send('Input.imeSetComposition', { text, selectionStart: text.length, selectionEnd: text.length });
  }
  expect(await value(page)).toBe('ami');
  await cdp.send('Input.insertText', { text: 'ami' });
  await expect.poll(() => value(page)).toBe('আমি');
  expect(await page.evaluate(() => window.field.open?.keys)).toBe('ami');
  await page.keyboard.type(' ');
  expect(await value(page)).toBe('আমি ');
});

test('an emoji takes the word it was offered for, and follows a phrase', async ({ page }) => {
  await setup(page, {}, undefined, { wordEmoji: true });
  await page.keyboard.type('ami');
  await expect.poll(() => options(page)).toContain('🙋');
  await page.locator('#bar [role=option]', { hasText: '🙋' }).first().click();
  expect(await value(page)).toBe('🙋');
  await page.keyboard.type(' shubho kamona');
  await expect.poll(() => options(page)).toContain('🍀');
  await page.locator('#bar [role=option]', { hasText: '🍀' }).click();
  expect(await value(page)).toBe('🙋 শুভ কামনা 🍀');
  await expect(page.locator('#field')).toBeFocused();
});

test("after the space the word's emoji stay until the next letter", async ({ page }) => {
  await setup(page, {}, undefined, { wordEmoji: true });
  await page.keyboard.type('ami ');
  await expect.poll(() => options(page)).toContain('🙋');
  await page.keyboard.type('k');
  await expect.poll(() => options(page)).not.toContain('🙋');
  await page.keyboard.press('Backspace');
  await page.keyboard.type('shubho ');
  await expect.poll(() => options(page)).toContain('✨');
  await page.locator('#bar [role=option]', { hasText: '✨' }).click();
  expect(await value(page)).toBe('আমি শুভ ✨');
});

test('a phrase after a long text and an attached comma', async ({ page }) => {
  await setup(page, {}, undefined, { wordEmoji: true });
  await page.$eval('#field', (el) => {
    const t = el as HTMLTextAreaElement;
    t.value = `${'ক'.repeat(1500)},`;
    t.setSelectionRange(t.value.length, t.value.length);
  });
  await page.keyboard.type('shubho kamona');
  await expect.poll(() => options(page)).toContain('🍀');
});

test('no word emoji without the word emoji file', async ({ page }) => {
  await setup(page);
  await page.keyboard.type('ami');
  await answered(page);
  expect(await options(page)).not.toContain('🙋');
});
