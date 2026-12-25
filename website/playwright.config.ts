import {defineConfig, devices} from '@playwright/test';

export default defineConfig({
  testDir: './tests/browser',
  fullyParallel: true,
  reporter: process.env.CI ? [['list'], ['html', {open: 'never'}]] : 'list',
  use: {
    ...devices['Desktop Chrome'],
    // Locally, use the installed Chrome: PLAYWRIGHT_CHANNEL=chrome npm run test:browser
    channel: process.env.PLAYWRIGHT_CHANNEL,
    baseURL: 'http://127.0.0.1:4173/Hyperplane/',
  },
  webServer: {
    command: 'npm run serve -- --host 127.0.0.1 --port 4173 --no-open',
    url: 'http://127.0.0.1:4173/Hyperplane/',
    reuseExistingServer: !process.env.CI,
  },
});
