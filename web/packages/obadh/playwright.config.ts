import { defineConfig, devices } from '@playwright/test';

export default defineConfig({
  testDir: 'browser',
  timeout: 60000,
  use: { baseURL: 'http://127.0.0.1:4173' },
  webServer: { command: 'node browser/server.mjs', url: 'http://127.0.0.1:4173/browser/page.html', reuseExistingServer: false },
  projects: [
    { name: 'chromium', use: { ...devices['Desktop Chrome'] } },
    { name: 'firefox', use: { ...devices['Desktop Firefox'] } },
    { name: 'webkit', use: { ...devices['Desktop Safari'] } },
  ],
});
