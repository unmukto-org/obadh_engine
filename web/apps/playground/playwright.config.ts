import { defineConfig, devices } from '@playwright/test';

/**
 * The playground end to end, on its production build in Chromium, Firefox and WebKit. The model
 * files come from OBADH_MODELS or the checkout's models/ (scripts/models.mjs); the tests read the
 * page's structure, not particular words, so the test bundle
 * (`cargo run --example fixture_bundle -- <dir>`) serves as well as the real set.
 */
export default defineConfig({
  testDir: 'tests',
  timeout: 60_000,
  expect: { timeout: 20_000 },
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? 'github' : 'list',
  use: { baseURL: 'http://127.0.0.1:4322' },
  projects: [
    { name: 'chromium', use: { ...devices['Desktop Chrome'] } },
    { name: 'firefox', use: { ...devices['Desktop Firefox'] } },
    { name: 'webkit', use: { ...devices['Desktop Safari'] } },
  ],
  webServer: {
    command: 'vite build && vite preview',
    url: 'http://127.0.0.1:4322',
    env: { VITE_OBADH_MODELS: '/models/manifest.json' },
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
  },
});
