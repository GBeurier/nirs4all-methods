/** Replay all freshly staged Core WASM cases via the actual documentation controls. */
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

const flags = ["preview", "core-sdk", "methods-sdk", "yaml", "ui", "playwright", "chrome"];
const { values } = parseArgs({ options: Object.fromEntries(flags.map(flag => [flag, { type: "string" }])) });
assert.ok(flags.every(flag => values[flag]), `Expected ${flags.map(flag => "--" + flag).join(", ")}`);
const { chromium } = await import(pathToFileURL(resolve(values.playwright)));
const here = dirname(fileURLToPath(import.meta.url));
const preview = resolve(values.preview);
const core = dirname(dirname(resolve(values["core-sdk"])));
const methods = dirname(resolve(values["methods-sdk"]));
const yaml = resolve(values.yaml);
const files = new Map([
  ["/pipeline-replay.mjs", resolve(here, "../../docs/_static/pipeline-replay.mjs")],
  ["/ui.js", resolve(values.ui)],
  ["/qualification/sdk_pipeline_prediction.mjs", join(here, "sdk_pipeline_prediction.mjs")],
  ["/qualification/pipeline_archive_evidence.mjs", join(here, "pipeline_archive_evidence.mjs")],
  ["/qualification/named_fit_inputs.mjs", join(here, "named_fit_inputs.mjs")],
]);
const roots = [
  ["/qualification/runtime/core/", core],
  ["/qualification/runtime/methods/", methods],
  ["/qualification/runtime/yaml/", yaml],
  ["/qualification/", preview],
];
const types = { js: "text/javascript", mjs: "text/javascript", json: "application/json", wasm: "application/wasm" };
const server = createServer(async (request, response) => {
  const { pathname } = new URL(request.url, "http://localhost");
  if (pathname === "/") {
    response.setHeader("Content-Type", "text/html");
    response.end(`<!doctype html>
      <main id="pipeline-replay" data-root="/qualification/">
        <h1 id="pipeline-method"></h1><p id="pipeline-status" role="status"></p><div id="pipeline-controls"></div>
      </main>
      <script type="importmap">{"imports":{"yaml":"/qualification/runtime/yaml/index.js"}}</script>
      <script src="/ui.js"></script><script type="module" src="/pipeline-replay.mjs"></script>`);
    return;
  }
  try {
    let path = files.get(pathname);
    if (!path) {
      const [prefix, directory] = roots.find(([prefix]) => pathname.startsWith(prefix));
      path = resolve(directory, pathname.slice(prefix.length));
      assert.ok(!relative(directory, path).startsWith(".."));
    }
    const data = await readFile(path);
    response.setHeader("Content-Type", types[path.split(".").at(-1)] ?? "application/octet-stream");
    response.end(data);
  } catch {
    response.writeHead(404).end();
  }
});
await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
const url = new URL(`http://127.0.0.1:${server.address().port}/`);
const browser = await chromium.launch({ executablePath: values.chrome, args: ["--no-sandbox"] });
try {
  const errors = [];
  const page = await browser.newPage();
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", request => {
    if (new URL(request.url()).origin !== url.origin) errors.push(`External request ${request.url()}`);
  });
  const catalog = JSON.parse(await readFile(join(preview, "index.json"), "utf8"));
  const receipts = [];
  for (const [method, entry] of Object.entries(catalog)) {
    for (const scenario of entry.cases.filter(item => item.language === "JavaScript" && item.id.startsWith("wasm-core-"))) {
      url.search = new URLSearchParams({ method, scenario: scenario.id });
      await page.goto(url.href);
      const transform = scenario.kind === "spectra";
      const button = page.getByRole("button", { name: transform ? "Run archived transform" : "Run in WebAssembly", exact: true });
      await button.click();
      if (transform) {
        const status = page.locator("#pipeline-status");
        await status.getByText(/^Replayed .*Both comparisons pass\.$/).waitFor();
        const outcome = await status.innerText();
        assert.match(outcome, /maximum \|Δ\| 0\.0e\+0 vs saved WASM run/);
        receipts.push({ method, scenario: scenario.id, operation: "transform", outcome });
      } else {
        await page.getByText("Replayed predictions", { exact: true }).waitFor();
        const comparisons = page.getByText(/^Max \|Δ\| vs (Saved WASM run|Independent reference)$/);
        assert.equal(await comparisons.count(), 2);
        for (const row of await comparisons.all()) {
          assert.match(await row.locator("..").innerText(), /within tolerance/i);
        }
        const archived = page.getByText("Max |Δ| vs Saved WASM run", { exact: true }).locator("..").locator("dd");
        assert.match(await archived.innerText(), /^0(?:\.0+)?\s+within tolerance/i);
        receipts.push({ method, scenario: scenario.id, operation: "predict", maximumSavedDifference: 0, status: "pass" });
      }
    }
  }
  assert.ok(receipts.length > 0, "No Core WASM SDK replay was exercised");
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ browser: browser.version(), receipts }, null, 2));
} finally {
  await browser.close();
  await new Promise(resolve => server.close(resolve));
}
