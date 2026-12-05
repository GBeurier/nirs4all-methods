/**
 * Open the matched classification cases of a staged preview whose receipt declares R and GNU Octave results sealed by
 * DAG-ML (wire dag-ml.host-classification-qualification, owner dag-ml) through the real documentation host in Chromium.
 *
 * One representative case is opened in a fresh browser context. The result page must list each declared host archive as
 * a verified operand beside the primary pair (its measured difference equals the receipt's, its typed result shows for
 * the selected held-out sample, and it claims no fitted-state replay), and the run overview must read the same archives
 * under the declared wire and show their runtime, recipe and typed-result summary. Refusals are then forced through the
 * page's own requests: a receipt that names the Methods wire, an unknown wire or two wires for one archive, another
 * runtime (the other host's real one), another recorded digest, another primary archive or measured difference, an
 * archive whose bytes changed, another host's real archive served for the declared path, and the real archive of another
 * dataset. Every refusal must be that operand's own row (and its own run overview diagnostic) while the primary pair, the
 * archive links and the other host stay verified and readable.
 *
 *   node check_classifier_host_archives_browser.mjs --preview DIR --ui ui.iife.js --playwright playwright/index.mjs
 *        --chrome /path/to/chrome [--page pipeline-replay.mjs] [--method ID] [--scenario ID] [--all] [--receipt out.json]
 *
 * Without --method/--scenario the first matched classification case with an R and a GNU Octave host is used; --all
 * also opens every other such case (verification only, no forced refusal).
 */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

const { values } = parseArgs({ options: {
  ...Object.fromEntries(["preview", "ui", "playwright", "chrome", "receipt", "page", "method", "scenario"].map(flag => [flag, { type: "string" }])),
  all: { type: "boolean" },
} });
assert.ok(["preview", "ui", "playwright", "chrome"].every(flag => values[flag]),
  "Expected --preview, --ui, --playwright and --chrome");
const { chromium } = await import(pathToFileURL(resolve(values.playwright)));
const here = dirname(fileURLToPath(import.meta.url));
const preview = resolve(values.preview);
const files = new Map([
  ["/pipeline-replay.mjs", resolve(values.page ?? join(here, "../../docs/_static/pipeline-replay.mjs"))],
  ["/ui.js", resolve(values.ui)],
  ["/qualification/sdk_pipeline_prediction.mjs", join(here, "sdk_pipeline_prediction.mjs")],
  ["/qualification/pipeline_archive_evidence.mjs", join(here, "pipeline_archive_evidence.mjs")],
]);
const types = { js: "text/javascript", mjs: "text/javascript", json: "application/json", wasm: "application/wasm" };
const server = createServer(async (request, response) => {
  const { pathname } = new URL(request.url, "http://localhost");
  if (pathname === "/") {
    // The structure of docs/_templates/pipeline_replay.html, without the site chrome.
    response.setHeader("Content-Type", "text/html; charset=utf-8");
    response.end(`<!doctype html><meta charset="utf-8">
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
const json = body => ({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
const octet = body => ({ status: 200, contentType: "application/octet-stream", body });
const readJson = async path => JSON.parse(await readFile(join(preview, path), "utf8"));

// What each matched classification case declares: the receipt's runs sealed under another wire, from the preview on disk.
const cases = [];
for (const [method, entry] of Object.entries(catalog)) {
  for (const item of entry.cases) {
    if (item.kind !== "classification" || !item.matchedReceipt) continue;
    const receipt = await readJson(item.matchedReceipt);
    const base = resolve(preview, dirname(item.matchedReceipt), "..");
    const hosted = receipt.hosts.flatMap(record => record.runs.filter(run => run.wire !== undefined).map(run => {
      const path = relative(preview, resolve(base, run.archive));
      const index = item.variantArchives.findIndex(archive => archive.path === path);
      assert.ok(index >= 0, `${method}/${item.id}: the receipt run ${run.id} is not a listed archive`);
      const scenario = entry.scenarios.find(candidate => candidate.id === item.id);
      return { run, record, path, label: item.variantArchives[index].label, implementation: scenario.variants[index].name,
        comparison: record.comparisons.find(comparison => comparison.left === run.id), host: record.replay.host };
    }));
    if (hosted.length === 0) continue;
    assert.deepEqual(hosted.map(({ host }) => host).sort(), ["octave", "r"], `${method}/${item.id}: one R and one GNU Octave host`);
    cases.push({ method, item, hosted, primary: entry.scenarios.find(candidate => candidate.id === item.id).native.name });
  }
}
assert.ok(cases.length > 0, "The preview has no matched classification case with a host archive sealed under another wire");
const subject = values.method || values.scenario
  ? cases.find(({ method, item }) => method === values.method && item.id === values.scenario)
  : cases[0];
assert.ok(subject, "The requested case declares no R and GNU Octave host archive");

const browser = await chromium.launch({ executablePath: values.chrome, args: ["--no-sandbox"] });

async function open({ method, item }, { route } = {}) {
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
  page.on("response", response => {
    if (response.status() >= 400 && !response.url().endsWith("/favicon.ico")) errors.push(`HTTP ${response.status()} ${response.url()}`);
  });
  if (route) await route(page);
  await page.goto(`${origin}/?${new URLSearchParams({ method, scenario: item.id })}`);
  return { context, page, errors, requests };
}

const shown = (page, selector) => page.locator(selector).first().innerText().catch(() => "").then(text => text.replace(/\s+/g, " ").slice(0, 900));

// Wait for a locator and, on failure, say what the page showed instead.
async function waitFor(page, locator, what) {
  try {
    await locator.first().waitFor({ timeout: 90000 });
  } catch (error) {
    throw new Error(`${what}: ${error.message.split("\n")[0]} Status line: ${await shown(page, "#pipeline-status")} Operands: ${await shown(page, "table:has(caption)")}`);
  }
}

const hostTable = page => page.getByRole("table", { name: "Host archive operands" });
const hostRow = (page, label) => hostTable(page).getByRole("row").filter({ has: page.getByRole("cell", { name: label, exact: true }) });

// The primary pair loaded: the status line states the measured class differences (never a load refusal).
async function loaded(page, what) {
  await waitFor(page, page.locator("#pipeline-status").getByText(/held-out samples and \d+ different predicted class labels/), `${what}: the primary pair`);
  return (await page.locator("#pipeline-status").innerText()).trim();
}

// Every declared operand leaves verification by a verdict, never silently.
async function settled(page, count, what) {
  await waitFor(page, hostTable(page).getByRole("row").nth(count), `${what}: ${count} operand rows`);
  assert.equal(await hostTable(page).getByRole("row").count(), count + 1, `${what}: operand rows`);
}

async function inspectRun(page, name, scenario, metric = "Maximum per-class output difference") {
  await page.getByLabel("Difference metric").selectOption({ label: metric });
  // The chart legend can overlap a point once the details pane is open, so the point is activated on the element itself.
  await page.getByRole("button", { name: new RegExp(`^Inspect ${name.replace(/[()·]/g, "\\$&")}, ${scenario}`) }).first().dispatchEvent("click");
  const overview = page.locator("#pipeline-run-overview");
  await waitFor(page, overview.getByText(/Pipeline parameters|Cannot read this pipeline run\./), `the run overview of ${name}`);
  return (await overview.innerText()).replace(/\s+/g, " ");
}

const numericMaximum = comparison => Math.max(...comparison.fields.filter(field => "maximum_absolute_difference" in field)
  .map(field => field.maximum_absolute_difference));

async function checkCase({ method, item, hosted }, { overview = true } = {}) {
  const { context, page, errors, requests } = await open({ method, item });
  try {
    const status = await loaded(page, `${method}/${item.id}`);
    await settled(page, hosted.length, `${method}/${item.id}`);
    const samples = page.getByLabel("Held-out sample");
    const receipt = { method, scenario: item.id, status, operands: [] };
    for (const { run, path, label, comparison, implementation, host } of hosted) {
      const row = hostRow(page, label);
      const cells = await row.getByRole("cell").allInnerTexts();
      assert.equal(cells[1], "Verified", `${label}: ${cells.join(" | ")}`);
      assert.equal(cells[2], numericMaximum(comparison).toExponential(1), `${label}: the measured difference is the receipt's`);
      assert.match(cells[3], /^\S+ · \S+/, `${label}: the typed result of the selected sample`);
      assert.match(cells[4], /through DAG-ML \(dag-ml-cli [\d.]+\)/, `${label}: ${cells[4]}`);
      assert.match(cells[4], /against the primary Python SDK archive/, label);
      assert.match(cells[4], /results-only DAG-ML archive: its fitted state is not replayed here and the browser runs no R or Octave/, label);
      assert.doesNotMatch(cells[4], /replayed in the browser|reproduced/, `${label}: no replay claim`);
      assert.ok(requests.includes(`/qualification/${path}`), `${label}: the archive was read`);
      // Another held-out sample is another typed result.
      await samples.selectOption({ index: 1 });
      const after = (await row.getByRole("cell").allInnerTexts())[3];
      assert.ok(after !== cells[3] && after.startsWith((await samples.locator("option:checked").innerText()).split(" · ")[0]),
        `${label}: the typed result follows the selected sample (${cells[3]} → ${after})`);
      await samples.selectOption({ index: 0 });
      receipt.operands.push({ label, host, wire: run.wire, maxAbsoluteDifference: cells[2], selectedSample: cells[3], nextSample: after });
      if (overview) {
        // The run overview reads the same archive under the wire its receipt declares; nothing is replayed.
        const details = await inspectRun(page, implementation, item.id);
        assert.doesNotMatch(details, /Cannot read this pipeline run/, `${label}: ${details.slice(0, 300)}`);
        assert.match(details, /dag-ml-cli [\d.]+ · .* results-only DAG-ML archive/, `${label}: the overview names the DAG-ML host`);
        assert.match(details, new RegExp(`${run.runtime.dag_cli_version.replace(/[.\-]/g, "\\$&")}`), label);
        assert.match(details, /Pipeline parameters.*"host": "(?:r|octave)"/, `${label}: the archived recipe`);
        receipt.operands.at(-1).overview = "read";
      }
    }
    assert.deepEqual(errors, []);
    return receipt;
  } finally {
    await context.close();
  }
}

// A refusal is that operand's own row and its own overview diagnostic; the primary pair, its links and the peer stay.
async function refusal(label, { method, item, hosted, primary }, route, expected, victim, { rows: count = hosted.length, overview = expected } = {}) {
  const { context, page, errors } = await open({ method, item }, { route });
  try {
    const status = await loaded(page, label);
    await settled(page, count, label);
    const rows = (await hostTable(page).getByRole("row").allInnerTexts()).slice(1).map(text => text.replace(/\s+/g, " "));
    const own = rows.find(text => text.startsWith(`${victim.label} `));
    assert.match(own, /Refused/, `${label}: ${rows.join(" || ")}`);
    assert.match(own, expected, `${label}: expected ${expected} in ${own}`);
    const peers = hosted.filter(candidate => candidate !== victim).map(candidate => rows.find(text => text.startsWith(`${candidate.label} `)));
    assert.ok(peers.length > 0 && peers.every(text => /Verified/.test(text) && !/Refused/.test(text)), `${label}: the peer stays verified: ${peers.join(" || ")}`);
    assert.ok(!/Cannot load/.test(status), `${label}: the primary pair must stay loaded: ${status}`);
    assert.ok(await page.getByRole("link", { name: /archive/i }).count() >= 2, `${label}: the archive links stay`);
    const diagnostic = await inspectRun(page, victim.implementation, item.id);
    assert.match(diagnostic, /Cannot read this pipeline run\./, `${label}: the run overview of the refused archive`);
    assert.match(diagnostic, overview, `${label}: the run overview diagnostic`);
    const peer = await inspectRun(page, hosted.find(candidate => candidate !== victim).implementation, item.id);
    assert.match(peer, /Pipeline parameters/, `${label}: the peer run stays readable`);
    const sibling = await inspectRun(page, primary, item.id, "Different predicted class labels");
    assert.match(sibling, /Pipeline parameters/, `${label}: the primary run stays readable`);
    assert.deepEqual(errors.filter(error => !/^HTTP 404 /.test(error)), []);
    return { label, method, scenario: item.id, operands: rows, overview: diagnostic.match(/Cannot read this pipeline run\.[^.]*\./)?.[0] };
  } finally {
    await context.close();
  }
}

try {
  const [first, second] = subject.hosted;
  const { method, item } = subject;
  const receiptPath = `/qualification/${item.matchedReceipt}`;
  // The matched receipt as the stage wrote it, edited for one forced refusal.
  const rewrite = (edit, victim = first) => async page => {
    const receipt = await readJson(item.matchedReceipt);
    edit(receipt.hosts.find(record => record.runs.some(run => run.id === victim.run.id)), receipt);
    await page.route(`**${receiptPath}`, route => route.fulfill(json(receipt)));
  };
  const run = (receipt, victim = first) => receipt.hosts.flatMap(record => record.runs).find(candidate => candidate.id === victim.run.id);
  const serve = (target, bytes) => async page => page.route(`**/qualification/${target.path}`, route => route.fulfill(octet(bytes)));
  const sealed = await readFile(join(preview, first.path));
  const flipped = Buffer.from(sealed);
  flipped[Math.floor(flipped.length / 2)] ^= 0x01;
  const otherCase = cases.find(candidate => candidate !== subject && candidate.method === method)
    ?? cases.find(candidate => candidate !== subject);

  const results = [await checkCase(subject)];
  if (values.all) for (const entry of cases.filter(candidate => candidate !== subject)) results.push(await checkCase(entry, { overview: false }));

  const refusals = [
    // The page's own reading of the receipt: the declared wire, not the Methods wire, opens the archive.
    await refusal("receipt names the Methods wire for an archive sealed under another", subject,
      rewrite((_, receipt) => { delete run(receipt).wire; }), /Unsupported archived record/, first),
    await refusal("receipt names an unknown wire", subject,
      rewrite((_, receipt) => { run(receipt).wire = "nirs4all-x.other-qualification"; }), /Unknown archive wire nirs4all-x\.other-qualification/, first),
    await refusal("an archive declared under two wires", subject, rewrite((record, receipt) => {
      receipt.hosts.push({ id: record.id, comparisons: [], runs: [{ ...structuredClone(run(receipt)), id: `${first.run.id}-again`, wire: "nirs4all-x.other-qualification" }] });
    }), /more than one wire/, first, { rows: subject.hosted.length + 1 }),
    // Another host's recorded runtime for this run (each host in turn): the archive records its own.
    await refusal("receipt states the other host's runtime (Octave run)", subject,
      rewrite((_, receipt) => { run(receipt).runtime = structuredClone(second.run.runtime); }),
      /another runtime than its host receipt states \(/, first),
    await refusal("receipt states the other host's runtime (R run)", subject,
      rewrite((_, receipt) => { run(receipt, second).runtime = structuredClone(first.run.runtime); }, second),
      /another runtime than its host receipt states \(/, second),
    await refusal("receipt states another SDK commit and Methods build", subject, rewrite((_, receipt) => {
      run(receipt).runtime.dag_source_commit = "0".repeat(40);
      run(receipt).runtime.native_library_sha256 = "f".repeat(64);
    }), /another runtime than its host receipt states \((?:dag_source_commit, native_library_sha256|native_library_sha256, dag_source_commit)\)/, first),
    await refusal("receipt omits a runtime field the archive records", subject,
      rewrite((_, receipt) => { delete run(receipt).runtime.dag_cli_sha256; }), /another runtime than its host receipt states \(dag_cli_sha256\)/, first),
    await refusal("receipt records another digest for the host archive", subject,
      rewrite(record => { record.replay.archive_sha256 = "0".repeat(64); }), /another digest for the archive/, first),
    await refusal("receipt compares another primary archive", subject,
      rewrite(record => { record.comparisons.find(comparison => comparison.left === first.run.id).right_archive_sha256 = "0".repeat(64); }),
      /different primary archive/, first),
    await refusal("receipt records a difference the archive does not measure", subject, rewrite(record => {
      const numeric = record.comparisons.find(comparison => comparison.left === first.run.id).fields.find(field => "maximum_absolute_difference" in field);
      numeric.maximum_absolute_difference = 0.125;
    }), /disagrees with the host receipt/, first),
    await refusal("archive bytes changed", subject, serve(first, flipped), /n4a integrity refusal/, first),
    // Real archives of the same file name: another host's result for this case, and this host's result for another dataset.
    await refusal("another host's real archive served for the declared path (Octave path)", subject, serve(first, await readFile(join(preview, second.path))),
      /another runtime than its host receipt states \(/, first),
    await refusal("another host's real archive served for the declared path (R path)", subject, serve(second, await readFile(join(preview, first.path))),
      /another runtime than its host receipt states \(/, second),
  ];
  if (otherCase) {
    const counterpart = otherCase.hosted.find(candidate => candidate.host === first.host);
    refusals.push(await refusal("the real archive of another dataset served for the declared path", subject,
      serve(first, await readFile(join(preview, counterpart.path))), /another method, scenario, role or mode than its host receipt states/, first,
      { overview: /belongs to another method or dataset/ }));
  }
  const result = {
    browser: browser.version(), origin: "http://127.0.0.1:<ephemeral>",
    page: { sha256: createHash("sha256").update(await readFile(files.get("/pipeline-replay.mjs"))).digest("hex") },
    ui: { sha256: createHash("sha256").update(await readFile(resolve(values.ui))).digest("hex") },
    subject: { method, scenario: item.id, hosts: subject.hosted.map(({ label, host, path }) => ({ label, host, path })) },
    cases: results, refusals,
  };
  if (values.receipt) await writeFile(values.receipt, JSON.stringify(result, null, 2) + "\n");
  console.log(JSON.stringify(result, null, 2));
} finally {
  await browser.close();
  await new Promise(resolveClosed => server.close(resolveClosed));
}
