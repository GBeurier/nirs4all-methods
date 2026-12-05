/**
 * Replay the WASM cases of a multi-runtime staged preview through the real documentation host in Chromium.
 *
 * Each case is opened in a fresh browser context. The check asserts that the page loads Core and Methods from the
 * runtime the case names (`runtimes/<id>/`, else the packaged default `runtime/`) and from no other, that a named
 * fit-input archive replays through the staged `named_fit_inputs.mjs` (and is verified with an explained refusal
 * when that module is not packaged), that a local dataset is admitted only with the names and identities of the
 * archived named inputs, and that the host refuses a registry that does not describe the saved run, an unsafe
 * runtime id and a runtime that is not packaged.
 *
 *   node check_wasm_replay_runtimes_browser.mjs --preview DIR --ui ui.iife.js --playwright playwright/index.mjs
 *        --chrome /path/to/chrome [--only SCENARIO]... [--receipt out.json]
 */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

const { values } = parseArgs({ options: {
  ...Object.fromEntries(["preview", "ui", "playwright", "chrome", "receipt"].map(flag => [flag, { type: "string" }])),
  only: { type: "string", multiple: true },
} });
assert.ok(["preview", "ui", "playwright", "chrome"].every(flag => values[flag]),
  "Expected --preview, --ui, --playwright and --chrome");
const { chromium } = await import(pathToFileURL(resolve(values.playwright)));
const here = dirname(fileURLToPath(import.meta.url));
const preview = resolve(values.preview);
const files = new Map([
  ["/pipeline-replay.mjs", resolve(here, "../../docs/_static/pipeline-replay.mjs")],
  ["/ui.js", resolve(values.ui)],
  ["/qualification/sdk_pipeline_prediction.mjs", join(here, "sdk_pipeline_prediction.mjs")],
  ["/qualification/pipeline_archive_evidence.mjs", join(here, "pipeline_archive_evidence.mjs")],
  ["/qualification/named_fit_inputs.mjs", join(here, "named_fit_inputs.mjs")],
]);
const types = { js: "text/javascript", mjs: "text/javascript", json: "application/json", wasm: "application/wasm" };
const server = createServer(async (request, response) => {
  const { pathname } = new URL(request.url, "http://localhost");
  if (pathname === "/") {
    // The structure of docs/_templates/pipeline_replay.html, without the site chrome.
    response.setHeader("Content-Type", "text/html; charset=utf-8");
    response.end(`<!doctype html>
      <main id="pipeline-replay" data-root="/qualification/">
        <h1><p id="pipeline-method"></p></h1>
        <script type="importmap">{"imports":{"yaml":"/qualification/runtime/yaml/index.js"}}</script>
        <script src="/ui.js"></script><script type="module" src="/pipeline-replay.mjs"></script>
        <div id="pipeline-browser"></div><div id="pipeline-run-overview"></div><div id="pipeline-comparisons"></div>
        <p id="pipeline-recorded-comparator" hidden></p><p id="pipeline-status" role="status"></p>
        <div id="pipeline-controls"></div>
      </main>`);
    return;
  }
  try {
    let path = files.get(pathname);
    if (!path) {
      assert.ok(pathname.startsWith("/qualification/"));
      path = resolve(preview, pathname.slice("/qualification/".length));
      assert.ok(!relative(preview, path).startsWith(".."));
    }
    const data = await readFile(path);
    response.setHeader("Content-Type", types[path.split(".").at(-1)] ?? "application/octet-stream");
    response.end(data);
  } catch {
    response.writeHead(404).end();
  }
});
await new Promise(resolveListening => server.listen(0, "127.0.0.1", resolveListening));
const origin = `http://127.0.0.1:${server.address().port}`;
const catalog = JSON.parse(await readFile(join(preview, "index.json"), "utf8"));
// A preview that packages only runtime/ keeps the original contract: no registry, and the page never asks for runtimes/.
const registry = await readFile(join(preview, "runtimes/index.json"), "utf8").then(JSON.parse, () => undefined);
const runtimeDirs = ["/qualification/runtime/", ...Object.keys(registry?.runtimes ?? {}).map(id => `/qualification/runtimes/${id}/`)];
const replays = Object.entries(catalog).flatMap(([method, entry]) => entry.cases
  .filter(item => (item.wasmReplay || item.language === "JavaScript") && (!values.only || values.only.includes(item.id)))
  .map(item => ({ method, item })));
assert.ok(replays.length > 0, "The preview has no WASM case");

const browser = await chromium.launch({ executablePath: values.chrome, args: ["--no-sandbox"] });

async function open(method, scenario, { route } = {}) {
  const context = await browser.newContext();
  const page = await context.newPage();
  const errors = [];
  const requests = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", request => {
    const url = new URL(request.url());
    if (url.origin !== origin) errors.push(`External request ${request.url()}`);
    requests.push(url.pathname);
  });
  if (route) await route(page);
  await page.goto(`${origin}/?${new URLSearchParams({ method, scenario })}`);
  return { context, page, errors, requests };
}

// Wait for a locator and, on failure, say what the page showed instead.
async function waitFor(page, locator, what) {
  try {
    await locator.first().waitFor({ timeout: 90000 });
  } catch (error) {
    const shown = selector => page.locator(selector).innerText().catch(() => "").then(text => text.replace(/\s+/g, " ").slice(0, 700));
    throw new Error(`${what}: ${error.message.split("\n")[0]} Status line: ${await shown("#pipeline-status")} Controls: ${await shown("#pipeline-controls")}`);
  }
}

const NAMED_MODULE = "/qualification/named_fit_inputs.mjs";
const names = {
  "run-prediction": "Run in WebAssembly",
  "run-transform": "Run archived transform",
};
const runtimeAssets = requests => ({
  core: requests.filter(path => path.endsWith("/core/src/index.js")),
  methods: requests.filter(path => path.endsWith("/methods/index.js")),
});

async function replayCase({ method, item }) {
  const id = item.wasmRuntime;
  const base = id ? `/qualification/runtimes/${id}/` : "/qualification/runtime/";
  const { context, page, errors, requests } = await open(method, item.id);
  try {
    const transform = item.kind === "spectra";
    // The control is rendered disabled while the page loads and when it cannot replay: wait for it to be usable.
    const button = page.getByRole("button", { name: transform ? names["run-transform"] : names["run-prediction"], exact: true })
      .and(page.locator(":enabled"));
    const blocked = page.getByText(/named fit inputs, which this page cannot replay/);
    // The page replays only runs paired with a measured run of the scientific reference and says so for the others.
    const unpaired = page.locator("#pipeline-recorded-comparator:visible");
    await waitFor(page, button.or(blocked).or(unpaired), "the replay control or its explanation");
    if (await unpaired.count() > 0) {
      const outcome = (await unpaired.innerText()).trim();
      assert.match(outcome, /no paired measurement against the scientific reference/);
      assert.equal(await button.count(), 0, "An unpaired run must not be replayed under another run's controls");
      return { method, scenario: item.id, kind: item.kind ?? "prediction", wasmRuntime: id ?? null, runtime: base,
        replay: "not offered: no paired scientific-reference run", namedInputs: false, outcome };
    }
    assert.equal(await blocked.count(), 0, `${method}/${item.id} was refused: ${await blocked.first().innerText().catch(() => "")}`);
    let outcome;
    if (transform) {
      await button.click();
      const status = page.locator("#pipeline-status");
      await waitFor(page, status.getByText(/^Replayed .*(Both comparisons pass|The replay matches the saved run)\.$/), "the archived transform replay");
      outcome = await status.innerText();
      assert.match(outcome, /maximum \|Δ\| 0\.0e\+0 vs saved WASM run/);
    } else {
      await button.click();
      await waitFor(page, page.getByText("Replayed predictions", { exact: true }), "the prediction replay");
      const comparisons = page.getByText(/^Max \|Δ\| vs /);
      assert.equal(await comparisons.count(), 2);
      for (const row of await comparisons.all()) assert.match(await row.locator("..").innerText(), /within tolerance/i);
      const saved = page.getByText("Max |Δ| vs Saved WASM run", { exact: true }).locator("..").locator("dd");
      assert.match(await saved.innerText(), /^0(?:\.0+)?\s+within tolerance/i);
      outcome = (await page.getByText(/held-out predictions · n4m/).first().innerText()).trim();
      if (id) assert.match(outcome, new RegExp(`runtime ${id.replaceAll(".", "\\.")}`));
    }
    const loaded = runtimeAssets(requests);
    const expectedCore = `${base}core/src/index.js`;
    assert.ok(loaded.core.includes(expectedCore), `${method}/${item.id} did not load ${expectedCore}: ${loaded.core}`);
    assert.deepEqual(loaded.core.filter(path => path !== expectedCore), [], "Core was loaded from another runtime");
    assert.deepEqual(requests.filter(path => path.startsWith("/qualification/runtime") && !path.startsWith(base)
      && path !== "/qualification/runtimes/index.json" && !path.startsWith("/qualification/runtime/yaml/")), [],
    "An asset of another runtime was requested");
    assert.ok(loaded.methods.every(path => path === `${base}methods/index.js`) && loaded.methods.length > 0,
      `Methods was not loaded from ${base}: ${loaded.methods}`);
    assert.deepEqual(errors, []);
    // Only a named fit-input archive needs the named module; an ordinary or typed case must not fetch it.
    return { method, scenario: item.id, kind: item.kind ?? "prediction", wasmRuntime: id ?? null, runtime: base,
      replay: "replayed", namedInputs: requests.includes(NAMED_MODULE), loaded, outcome };
  } finally {
    await context.close();
  }
}

async function refusal(label, method, item, route, expected, { replay = true } = {}) {
  const { context, page } = await open(method, item.id, { route });
  try {
    const transform = item.kind === "spectra";
    const button = page.getByRole("button", { name: transform ? names["run-transform"] : names["run-prediction"], exact: true })
      .and(page.locator(":enabled"));
    const text = page.getByText(expected);
    await waitFor(page, button.or(text), `${label}: the replay control or the refusal`);
    if (await text.count() === 0 && replay) {
      await button.click();
      await waitFor(page, text, `${label}: the refusal after replay`);
    }
    assert.ok(await text.count() > 0, `${label}: expected the refusal ${expected}`);
    return { label, method, scenario: item.id, refusal: (await text.first().innerText()).trim() };
  } finally {
    await context.close();
  }
}

// A local dataset stands in for the archived rows only with the names and identities that the archived named inputs
// are bound to. Each entry changes one fact of the archived input template and names the refusal the page owes.
const dropColumn = data => { for (const partition of ["fit", "evaluate"]) data[partition].x = data[partition].x.map(row => row.slice(0, -1)); };
const BLOCKS = ["block sizes no longer partition the columns", dropColumn, /do not partition/];
const OVERRIDES = {
  "models.regularized.weighted_pls": ["sample weights name rows that are no longer the calibration rows",
    data => { data.fit.sample_ids[0] = "intruder"; }, /belong to the archived calibration rows/],
  "models.multiblock.mb_pls": BLOCKS,
  "models.multiblock.mb_pls_standardized_simpls": BLOCKS,
  "models.multiblock.rosa": BLOCKS,
  "models.sparse.group_sparse_pls": ["feature groups no longer cover the columns", dropColumn, /feature_groups must be/],
  "models.transfer.di_pls": ["the target-domain sidecar is missing", data => { delete data.target_domain; }, /calibration sidecar/],
};

async function override({ method, item }) {
  const [fact, mutate, expected] = OVERRIDES[method];
  const { context, page, errors } = await open(method, item.id);
  try {
    const run = page.getByRole("button", { name: names["run-prediction"], exact: true }).and(page.locator(":enabled"));
    await waitFor(page, run, "the replay control");
    const [download] = await Promise.all([page.waitForEvent("download"),
      page.getByRole("button", { name: "Download input template", exact: true }).click()]);
    const template = JSON.parse(await readFile(await download.path(), "utf8"));
    const upload = data => page.locator('input[type="file"]').setInputFiles(
      { name: "local.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(data)) });
    // The refused dataset is not kept: the next run still replays the archived rows.
    const refused = structuredClone(template);
    mutate(refused);
    await upload(refused);
    await waitFor(page, page.getByText(/Cannot read the local dataset/), `${fact}: the refusal`);
    const refusal = (await page.getByText(/Cannot read the local dataset/).first().innerText()).trim();
    assert.match(refusal, expected, `${method}: ${fact}`);
    assert.equal(await page.getByText(/^Local data · /).count(), 0, "A refused dataset was kept as the local data");
    // A dataset with the same names and identities and different held-out spectra is admitted and replayed.
    const admitted = structuredClone(template);
    admitted.evaluate.x[0] = admitted.evaluate.x[0].map(value => Math.fround(value * 1.25));
    await upload(admitted);
    await waitFor(page, page.getByText("Ready to fit and predict with local data."), "the admitted local dataset");
    await run.click();
    await waitFor(page, page.getByText("Local dataset predictions", { exact: true }), "the local dataset replay");
    const source = await page.locator(".n4-replay-source").allInnerTexts();
    assert.deepEqual(source, ["Local data · local.json"], `${method}: the admitted local data is not shown as the source`);
    const outcome = (await page.getByText(/held-out predictions · n4m/).first().innerText()).trim();
    assert.deepEqual(errors, []);
    return { method, scenario: item.id, refused: fact, refusal, admitted: "same names and identities, held-out spectra changed", outcome };
  } finally {
    await context.close();
  }
}

try {
  const receipts = [];
  for (const replay of replays) receipts.push(await replayCase(replay));
  const replayed = new Set(receipts.filter(receipt => receipt.replay === "replayed").map(receipt => receipt.scenario));
  const sample = replays.find(({ item }) => item.wasmRuntime && replayed.has(item.id));
  assert.ok(sample || !registry, "No case names a packaged runtime that the page replays");
  const json = body => ({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  const refusals = !sample ? [] : [
    await refusal("registry digest does not describe the saved run", sample.method, sample.item, async page => {
      const registry = JSON.parse(await readFile(join(preview, "runtimes/index.json"), "utf8"));
      registry.runtimes[sample.item.wasmRuntime].assets.coreSdkModuleSha256 = "0".repeat(64);
      await page.route("**/qualification/runtimes/index.json", route => route.fulfill(json(registry)));
    }, /not measured on the runtime packaged for this scenario/),
    await refusal("unsafe runtime id", sample.method, sample.item, async page => {
      const index = structuredClone(catalog);
      index[sample.method].cases.find(item => item.id === sample.item.id).wasmRuntime = "../escape";
      await page.route("**/qualification/index.json", route => route.fulfill(json(index)));
    }, /Invalid WASM replay runtime id/),
    await refusal("runtime that is not packaged", sample.method, sample.item, async page => {
      const index = structuredClone(catalog);
      index[sample.method].cases.find(item => item.id === sample.item.id).wasmRuntime = "ghost";
      await page.route("**/qualification/index.json", route => route.fulfill(json(index)));
    }, /Cannot load comparison runs|Cannot load archived spectra|Replay failed/),
  ];
  // One local-dataset check per named method, and the explained refusals of a page that cannot trust the named module.
  const named = receipts.filter(receipt => receipt.namedInputs);
  const overrides = [];
  for (const { method, item } of replays.filter(replay => named.some(receipt => receipt.scenario === replay.item.id))) {
    if (OVERRIDES[method] && !overrides.some(done => done.method === method)) overrides.push(await override({ method, item }));
  }
  const namedSample = replays.find(({ item }) => named.some(receipt => receipt.scenario === item.id));
  if (namedSample) {
    const module = await readFile(join(here, "named_fit_inputs.mjs"), "utf8");
    const digest = 'await crypto.subtle.digest("SHA-256", data)';
    assert.ok(module.includes(digest), "named_fit_inputs.mjs no longer hashes through Web Crypto");
    refusals.push(
      await refusal("named module not packaged", namedSample.method, namedSample.item,
        page => page.route("**" + NAMED_MODULE, route => route.fulfill({ status: 404 })),
        /does not package the named fit-input operations/),
      await refusal("operands do not reproduce the saved run's fingerprints", namedSample.method, namedSample.item,
        page => page.route("**" + NAMED_MODULE, route => route.fulfill({ status: 200, contentType: "text/javascript",
          body: module.replace(digest, 'await crypto.subtle.digest("SHA-256", new Uint8Array(8))') })),
        /do not reproduce the fit-input fingerprints of the saved run/),
    );
  }
  const result = {
    browser: browser.version(), origin: "http://127.0.0.1:<ephemeral>", runtimeDirectories: runtimeDirs,
    ui: { sha256: createHash("sha256").update(await readFile(resolve(values.ui))).digest("hex") },
    receipts, overrides, refusals,
  };
  if (values.receipt) await writeFile(values.receipt, JSON.stringify(result, null, 2) + "\n");
  console.log(JSON.stringify(result, null, 2));
} finally {
  await browser.close();
  await new Promise(resolveClosed => server.close(resolveClosed));
}
