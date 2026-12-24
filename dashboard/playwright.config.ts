import { defineConfig } from "@playwright/test";

const url = "http://localhost:4173/semantic-diversity-metrics/";
export default defineConfig({
  testDir: "e2e",
  fullyParallel: true,
  forbidOnly: Boolean(process.env.CI),
  retries: 0,
  reporter: process.env.CI ? "github" : "list",
  // PW_CHANNEL=chrome runs against an installed Chrome instead of downloading Chromium.
  use: { baseURL: url, viewport: { width: 1360, height: 850 }, colorScheme: "light", ...(process.env.PW_CHANNEL ? { channel: process.env.PW_CHANNEL } : {}) },
  // CI has already built the site in an earlier step.
  webServer: { command: `${process.env.CI ? "" : "npm run build && "}npm run preview -- --port 4173 --strictPort`, url, reuseExistingServer: !process.env.CI, timeout: 120_000 },
});
