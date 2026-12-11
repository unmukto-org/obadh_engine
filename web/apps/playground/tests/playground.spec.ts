import { expect, test, type Page } from '@playwright/test';

const field = (page: Page) => page.locator('textarea.pg-field');
const options = (page: Page) => page.locator('obadh-bar [role=option]');

/** Opens the page with both model tiers ready and the caret in the text; collects page errors. */
async function open(page: Page): Promise<string[]> {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  // WebKit on Linux reports a viewport key it does not know (interactive-widget) as an error.
  page.on('console', (m) => m.type() === 'error' && !/^Viewport argument key/.test(m.text()) && errors.push(m.text()));
  await page.goto('/');
  await expect(page.locator('[data-island]')).toHaveAttribute('data-tiers', /1:ready.*2:ready/);
  await field(page).click();
  return errors;
}

/** Types key by key, as a person does; the input layer reads each key. */
async function type(page: Page, text: string): Promise<void> {
  for (const ch of text) await page.keyboard.type(ch, { delay: 15 });
}

test('types Bangla from Roman letters and commits on space, without page errors', async ({ page }) => {
  const errors = await open(page);
  await type(page, 'ami');
  await expect(options(page).first()).toBeVisible();
  await page.keyboard.press(' ');
  await expect(field(page)).toHaveValue('আমি ');
  expect(errors).toEqual([]);
});

test('the built page carries its content security policy', async ({ page }) => {
  await page.goto('/');
  const policy = await page.locator('meta[http-equiv="content-security-policy"]').getAttribute('content');
  expect(policy).toContain("script-src 'self' 'wasm-unsafe-eval'");
  expect(policy).toContain('connect-src');
});

test('down enters the candidate window, Enter writes the highlighted entry', async ({ page }) => {
  await open(page);
  await type(page, 'ami');
  await expect(options(page).first()).toBeVisible();
  await page.keyboard.press('ArrowDown');
  const picked = await page.locator('obadh-bar [role=option][aria-selected=true]').textContent();
  expect(picked).toBeTruthy();
  await page.keyboard.press('ArrowUp');
  await expect(page.locator('obadh-bar [role=option][aria-selected=true]')).toHaveCount(0);
  await page.keyboard.press('ArrowDown');
  await page.keyboard.press('Enter');
  await expect(field(page)).toHaveValue(`${picked} `);
});

test('Tab writes the top correction and never leaves the text', async ({ page }) => {
  await open(page);
  await type(page, 'ami');
  await expect(options(page).first()).toBeVisible();
  const correction = await page.locator('obadh-bar [role=option][data-kind=correction]').first().textContent({ timeout: 2000 }).catch(() => null);
  await page.keyboard.press('Tab');
  await expect(field(page)).toBeFocused();
  await expect(field(page)).toHaveValue(correction ? `${correction} ` : 'আমি');
});

test('a next word shows at the caret and Tab writes it', async ({ page }) => {
  await open(page);
  await type(page, 'ami ');
  const ghost = page.locator('.ed-ghost__word');
  await expect(ghost).toBeVisible();
  const word = (await ghost.textContent())!.trim();
  await page.keyboard.press('Tab');
  await expect(field(page)).toHaveValue(`আমি ${word} `);
});

test('. types the dari with the dot in the bar, and Tab still writes the next word', async ({ page }) => {
  await open(page);
  await type(page, 'ami.');
  await expect(field(page)).toHaveValue('আমি।');
  await expect(options(page).first()).toHaveText('.');
  const ghost = page.locator('.ed-ghost__word');
  await expect(ghost).toBeVisible();
  const word = (await ghost.textContent())!.trim();
  await page.keyboard.press('Tab');
  await expect(field(page)).toHaveValue(`আমি। ${word} `);
  await field(page).fill('');
  await type(page, 'ami.');
  await options(page).first().click();
  await expect(field(page)).toHaveValue('আমি.');
  await expect(field(page)).toBeFocused();
});

test('the ghost stays beside a word\'s emoji', async ({ page }) => {
  await open(page);
  // শুভ has emoji in the release map and in the test bundle.
  await type(page, 'shubho ');
  await expect(page.locator('obadh-bar [role=option][data-kind=emoji]').first()).toBeVisible();
  const ghost = page.locator('.ed-ghost__word');
  await expect(ghost).toBeVisible();
  const word = (await ghost.textContent())!.trim();
  await page.keyboard.press('Tab');
  await expect(field(page)).toHaveValue(`শুভ ${word} `);
});

test('after a space the arrows work the bar, the ghost follows them, and Escape puts the bar away', async ({ page }) => {
  await open(page);
  await type(page, 'ami ');
  await expect(page.locator('.ed-ghost__word')).toBeVisible();
  const second = (await options(page).nth(1).textContent())!;
  await page.keyboard.press('ArrowDown');
  await expect(page.locator('obadh-bar [role=option][aria-selected=true]')).toHaveCount(1);
  await page.keyboard.press('ArrowRight');
  await expect(page.locator('.ed-ghost__word')).toHaveText(second);
  await page.keyboard.press('Enter');
  await expect(field(page)).toHaveValue(`আমি ${second} `);
  await expect(page.locator('obadh-bar [role=option][data-kind=next]').first()).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(options(page)).toHaveCount(0);
  const end = (await field(page).inputValue()).length;
  await page.keyboard.press('ArrowLeft');
  expect(await field(page).evaluate((el: HTMLTextAreaElement) => el.selectionStart)).toBe(end - 1);
});

test('Ctrl+. switches between Bangla and English', async ({ page }) => {
  await open(page);
  await page.keyboard.press('Control+.');
  await type(page, 'ami ');
  await expect(field(page)).toHaveValue('ami ');
  await page.keyboard.press('Control+.');
  await type(page, 'ami ');
  await expect(field(page)).toHaveValue('ami আমি ');
});

test('the text is still there after a reload', async ({ page }) => {
  await open(page);
  await type(page, 'ami ');
  await page.waitForTimeout(500);
  await page.reload();
  await expect(field(page)).toHaveValue('আমি ');
});

test('the inspector opens with Ctrl+I, keeps its tab in the address and closes with Escape', async ({ page }) => {
  await open(page);
  await type(page, 'ami');
  await page.keyboard.press('Control+i');
  const inspector = page.locator('#ed-inspector');
  await expect(inspector.getByRole('tab').first()).toBeVisible();
  await inspector.getByRole('tab').nth(1).click();
  await expect(page).toHaveURL(/#inspect=1&tab=next/);
  await page.reload();
  await expect(inspector.getByRole('tab').nth(1)).toHaveAttribute('aria-selected', 'true');
  await inspector.getByRole('tab').nth(1).focus();
  await page.keyboard.press('Escape');
  await expect(page).not.toHaveURL(/inspect=1/);
});

test('the raw answers are shown as a tree', async ({ page }) => {
  await open(page);
  await type(page, 'ami');
  await page.keyboard.press('Control+i');
  const inspector = page.locator('#ed-inspector');
  await inspector.getByRole('tab').last().click();
  await expect(inspector).toContainText('items');
});
