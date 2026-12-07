import { defineConfig, devices } from "@playwright/test";

// Self-contained: generates a small synthetic dataset, trains a model, and serves the API
// (port 8001) and the Vite dev server (port 5174) against it. Run from web/: `pnpm e2e`.
const E2E = "../data/e2e";
const api = [
  `rm -rf ${E2E}`,
  `uv run t2p synth --subjects 6 --days 14 --photos 3 --out ${E2E}/synthetic`,
  `uv run t2p train --data ${E2E}/synthetic --models ${E2E}/models`,
  `T2P_DATA_DIR=${E2E}/synthetic T2P_MODELS_DIR=${E2E}/models T2P_DB=${E2E}/app.sqlite ` +
    `T2P_PHOTOS_DIR=${E2E}/photos uv run t2p serve --port 8001`,
].join(" && ");

export default defineConfig({
  testDir: "./e2e",
  timeout: 60_000,
  retries: 0,
  reporter: [["list"]],
  use: { baseURL: "http://127.0.0.1:5174", trace: "off" },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: [
    { command: `cd .. && ${api.replaceAll("../", "")}`, url: "http://127.0.0.1:8001/api/health", timeout: 120_000, reuseExistingServer: false },
    {
      command: "pnpm exec vite --port 5174 --strictPort --bypass-lock",
      url: "http://127.0.0.1:5174",
      env: { T2P_API_URL: "http://127.0.0.1:8001" },
      reuseExistingServer: false,
    },
  ],
});
