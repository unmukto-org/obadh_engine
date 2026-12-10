import { expect, test } from '@playwright/test';

test.beforeEach(async ({ page }) => {
  await page.goto('/');
  await page.evaluate(async () => {
    const { defineObadhBar } = await import('/dist/input/index.js' as string);
    defineObadhBar();
    document.body.innerHTML = '<textarea id="field"></textarea><obadh-bar id="bar"></obadh-bar>';
  });
});

test('shows its items as options the field can point at', async ({ page }) => {
  const state = await page.evaluate(() => {
    const bar = document.getElementById('bar') as HTMLElement & { items: unknown; move(n: number): void; activeId: string };
    bar.items = [
      { text: 'আমি', kind: 'literal' },
      { text: 'আমী', kind: 'correction' },
    ];
    bar.move(1);
    const active = bar.activeId;
    return {
      role: bar.getAttribute('role'),
      options: [...bar.querySelectorAll('[role=option]')].map((o) => [o.textContent, o.getAttribute('data-kind'), o.getAttribute('aria-selected')]),
      // The id resolves from the document, so the field's aria-activedescendant reaches it.
      reachable: document.getElementById(active)?.textContent,
      hidden: bar.hidden,
    };
  });
  expect(state).toEqual({
    role: 'listbox',
    options: [
      ['আমি', 'literal', 'true'],
      ['আমী', 'correction', 'false'],
    ],
    reachable: 'আমি',
    hidden: false,
  });
});

test('wraps the active entry and hides when empty', async ({ page }) => {
  const actives = await page.evaluate(() => {
    const bar = document.getElementById('bar') as HTMLElement & { items: unknown; move(n: number): void; active: number };
    bar.items = [
      { text: 'a', kind: 'next' },
      { text: 'b', kind: 'next' },
      { text: 'c', kind: 'next' },
    ];
    const seen: number[] = [];
    for (const step of [-1, 1, 1, -1, -1, -1]) {
      bar.move(step);
      seen.push(bar.active);
    }
    bar.items = [];
    return { seen, hidden: bar.hidden, active: bar.active };
  });
  expect(actives).toEqual({ seen: [2, 0, 1, 0, 2, 1], hidden: true, active: -1 });
});

test('reports a pointer choice without taking focus from the field', async ({ page }) => {
  await page.evaluate(() => {
    const bar = document.getElementById('bar') as HTMLElement & { items: unknown };
    bar.items = [
      { text: 'ভাল', kind: 'literal' },
      { text: 'ভালো', kind: 'correction' },
    ];
    (window as unknown as { chosen: unknown[] }).chosen = [];
    bar.addEventListener('choose', (e) => (window as unknown as { chosen: unknown[] }).chosen.push((e as CustomEvent).detail));
    document.getElementById('field')!.focus();
  });
  await page.getByRole('option', { name: 'ভালো' }).click();
  const result = await page.evaluate(() => ({
    chosen: (window as unknown as { chosen: unknown[] }).chosen,
    focused: document.activeElement?.id,
  }));
  expect(result).toEqual({ chosen: [{ index: 1, item: { text: 'ভালো', kind: 'correction' } }], focused: 'field' });
});

test('takes its look from custom properties and plain selectors', async ({ page }) => {
  const colors = await page.evaluate(() => {
    const style = document.createElement('style');
    style.textContent = 'obadh-bar { --obadh-bar-item-color: rgb(0, 128, 128); } obadh-bar [data-kind=literal] { font-weight: 700; }';
    document.head.append(style);
    const bar = document.getElementById('bar') as HTMLElement & { items: unknown };
    bar.items = [{ text: 'আমি', kind: 'literal' }];
    const option = bar.querySelector('[role=option]')!;
    const computed = getComputedStyle(option);
    return [computed.color, computed.fontWeight];
  });
  expect(colors).toEqual(['rgb(0, 128, 128)', '700']);
});
