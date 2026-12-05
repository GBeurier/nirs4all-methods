/**
 * Open the cases of a staged preview that carry host archives sealed by another SDK (the R SDK's sample-augmentation
 * results, owner nirs4all-r) through the real documentation host in Chromium, beside the cases that carry none.
 *
 * Each case is opened in a fresh browser context. A case whose host receipt declares an archive under another wire must
 * show that archive as a verified operand (its measured difference equals the receipt's), offer its run in the run
 * overview, and never run R. A case without such an archive must show no operand table. Refusals are then forced through
 * the page's own requests: a receipt that names the wrong or an unknown wire, an archive whose bytes changed, a recorded
 * difference or primary digest that is false, a runtime (seed, SDK revision, Methods build) or archive digest the receipt
 * states differently from the archive, an archive the case does not list, and (with --forged) resealed forgeries of
 * owner, schema version, member paths, content or recorded runtime. Every refusal must be shown as that operand's own
 * diagnostic while the primary and reference rows and the other operands stay verified; a receipt that states the same
 * runtime in another key order, or the archive's own digest, must still verify.
 *
 *   node check_host_archives_browser.mjs --preview DIR --ui ui.iife.js --playwright playwright/index.mjs
 *        --chrome /path/to/chrome [--css browser.css] [--page pipeline-replay.mjs] [--forged DIR] [--receipt out.json]
 *
 * --forged names a directory holding forged.json, a list of
 * { name, method, scenario, archive, file, expect }: the archive path as listed by the case, the forged .n4a beside the
 * manifest to serve in its place, and a pattern its operand diagnostic must match.
 */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

const { values } = parseArgs({ options: Object.fromEntries(["preview", "ui", "css", "playwright", "chrome", "receipt", "page", "forged"]
  .map(flag => [flag, { type: "string" }])) });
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
if (values.css) files.set("/ui.css", resolve(values.css));
const types = { js: "text/javascript", mjs: "text/javascript", css: "text/css", json: "application/json", wasm: "application/wasm" };
const server = createServer(async (request, response) => {
  const { pathname } = new URL(request.url, "http://localhost");
  if (pathname === "/") {
    // The structure of docs/_templates/pipeline_replay.html, without the site chrome.
    response.setHeader("Content-Type", "text/html");
    response.end(`<!doctype html>
      ${values.css ? '<link rel="stylesheet" href="/ui.css">' : ""}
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
const readJson = async path => JSON.parse(await readFile(join(preview, path), "utf8"));

// What each case declares: the host receipt's runs sealed under another wire, from the preview on disk.
const cases = [];
for (const [method, entry] of Object.entries(catalog)) {
  for (const item of entry.cases) {
    const receipt = item.spectralHostReceipt ? await readJson(item.spectralHostReceipt) : [];
    const records = receipt.map(pair => pair[1]).filter(value => value?.id === (item.archiveScenario ?? item.id));
    const scenario = entry.scenarios.find(candidate => candidate.id === item.id);
    const hosted = records.flatMap(record => record.runs.filter(run => run.wire !== undefined).map(run => {
      const path = relative(preview, resolve(preview, dirname(item.spectralHostReceipt), run.archive));
      const index = item.variantArchives.findIndex(archive => archive.path === path);
      assert.ok(index >= 0, `${method}/${item.id}: the receipt run ${run.id} is not a listed archive`);
      return { run, path, label: item.variantArchives[index].label, implementation: scenario.variants[index].name,
        comparison: record.comparisons.find(comparison => comparison.right === run.id) };
    }));
    cases.push({ method, item, hosted, primary: scenario.native.name });
  }
}
const hostedCases = cases.filter(({ hosted }) => hosted.length > 0);
assert.ok(hostedCases.length > 0, "The preview has no case with a host archive sealed under another wire");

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
  page.on("response", response => {
    if (response.status() >= 400 && !response.url().endsWith("/favicon.ico")) errors.push(`HTTP ${response.status()} ${response.url()}`);
  });
  if (route) await route(page);
  await page.goto(`${origin}/?${new URLSearchParams({ method, scenario })}`);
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

// The primary pair loaded: the status line states the measured difference (never a load refusal).
async function loaded(page, what) {
  await waitFor(page, page.locator("#pipeline-status").getByText(/maximum \|Δ\| .* (?:within|outside) |Scientific caveat/), `${what}: the primary comparison`);
  return (await page.locator("#pipeline-status").innerText()).trim();
}

const operandTable = page => page.getByRole("table", { name: "Host archive operands" });
const operandRow = (page, label) => operandTable(page).getByRole("row").filter({ has: page.getByRole("cell", { name: label, exact: true }) });

// The table lists the primary and reference archives first, then one row per host operand; each leaves
// verification only by a verdict, never silently.
async function settled(page, operandCount, what) {
  const rows = operandCount + 2;
  await waitFor(page, operandTable(page).getByRole("row").nth(rows), `${what}: ${rows} archive rows`);
  assert.equal(await operandTable(page).getByRole("row").count(), rows + 1, `${what}: archive rows`);
}

async function inspectRun(page, name, scenario) {
  await page.getByRole("button", { name: new RegExp(`^Inspect ${name.replace(/[()]/g, "\\$&")}, ${scenario}`) }).first().click();
  const overview = page.locator("#pipeline-run-overview");
  const outcome = overview.getByText(/Pipeline parameters|Cannot read this pipeline run\./);
  await waitFor(page, outcome, `the run overview of ${name}`);
  return (await overview.innerText()).replace(/\s+/g, " ");
}

async function checkCase({ method, item, hosted }) {
  const { context, page, errors, requests } = await open(method, item.id);
  try {
    const status = await loaded(page, `${method}/${item.id}`);
    const receipt = { method, scenario: item.id, status, operands: [] };
    if (hosted.length === 0) {
      assert.equal(await operandTable(page).count(), 0, `${method}/${item.id}: a case without host archive must show no operand table`);
      if (item.wasmReplay || item.language === "JavaScript") {
        // A supported WASM recipe keeps its replay control; check_wasm_replay_runtimes_browser.mjs runs it exactly.
        const replay = page.getByRole("button", { name: "Run archived transform", exact: true }).and(page.locator(":enabled"));
        await waitFor(page, replay, `${method}/${item.id}: the WASM replay control`);
        receipt.replay = "offered";
      }
    } else {
      await settled(page, hosted.length, `${method}/${item.id}`);
      const samples = page.locator("#pipeline-controls select").nth(1);
      // The primary and reference archives are verified operands too, each on the selected generated row.
      const selectedId = (await samples.locator("option:checked").innerText()).split(" from ")[0];
      for (const position of [1, 2]) {
        const cells = await operandTable(page).getByRole("row").nth(position).getByRole("cell").allInnerTexts();
        assert.ok(cells[1].startsWith("Verified"), `archive row ${position}: ${cells.join(" | ")}`);
        assert.equal(cells[3], selectedId, `archive row ${position}: the selected generated row`);
        receipt.pair = [...(receipt.pair ?? []), cells.slice(0, 3)];
      }
      for (const { run, path, label, comparison, implementation } of hosted) {
        const row = operandRow(page, label);
        const cells = await row.getByRole("cell").allInnerTexts();
        assert.equal(cells[1], "Verified", `${label}: ${cells.join(" | ")}`);
        assert.equal(cells[2], comparison.max_abs_error.toExponential(1), `${label}: the measured difference is the receipt's`);
        assert.ok(cells[3].length > 0, `${label}: the row of the selected sample`);
        assert.match(cells[4], item.partition === "generated_calibration_mixture"
          ? /generated rows matched to the .* route by parent IDs, mixing weights, targets/
          : /generated rows matched to the .* route by origin row/);
        assert.ok(requests.includes(`/qualification/${path}`), `${label}: the archive was read`);
        // Another sample is another SDK-local identity, found through its origin row.
        await samples.evaluate(select => { select.selectedIndex = 1; select.dispatchEvent(new Event("change")); });
        const after = (await row.getByRole("cell").allInnerTexts())[3];
        assert.ok(after.length > 0 && after !== cells[3], `${label}: the operand row follows the selected sample`);
        await samples.evaluate(select => { select.selectedIndex = 0; select.dispatchEvent(new Event("change")); });
        // The run overview reads the same archive under the wire its receipt declares; nothing is run.
        const details = await inspectRun(page, implementation, item.id);
        assert.doesNotMatch(details, /Cannot read this pipeline run/, `${label}: ${details.slice(0, 300)}`);
        const runtimeLabel = run.runtime.sdk ?? `dag-ml-cli ${run.runtime.dag_ml_version}`;
        assert.ok(details.includes(runtimeLabel), `${label}: the overview names the runtime ${runtimeLabel}`);
        receipt.operands.push({ label, wire: run.wire, maxAbsoluteDifference: cells[2], selectedRow: cells[3], nextRow: after, overview: "read" });
      }
    }
    assert.deepEqual(errors, []);
    return receipt;
  } finally {
    await context.close();
  }
}

// A refusal is that operand's own row; the primary pair, its links and the peers stay.
async function refusal(label, { method, item, hosted, primary }, route, expected, overviewProbe) {
  const { context, page, errors } = await open(method, item.id, { route });
  try {
    const status = await loaded(page, label);
    await waitFor(page, operandTable(page).getByRole("row").filter({ hasText: expected }), `${label}: the operand diagnostic`);
    const rows = (await operandTable(page).getByRole("row").allInnerTexts()).slice(1).map(text => text.replace(/\s+/g, " "));
    const refused = rows.filter(text => /Refused/.test(text));
    assert.ok(refused.length > 0 && refused.some(text => expected.test(text)), `${label}: expected ${expected} in ${rows.join(" || ")}`);
    assert.ok(!/Cannot load/.test(status), `${label}: the primary pair must stay loaded: ${status}`);
    assert.ok(rows.slice(0, 2).every(text => /Verified/.test(text)), `${label}: the primary and reference rows stay verified: ${rows.slice(0, 2).join(" || ")}`);
    assert.ok(await page.getByRole("link", { name: /archive/i }).count() >= 2, `${label}: the archive links stay`);
    let overview;
    if (overviewProbe) {
      overview = await inspectRun(page, overviewProbe.implementation, item.id);
      assert.match(overview, overviewProbe.expect, `${label}: the run overview`);
      const peer = await inspectRun(page, primary, item.id);
      assert.match(peer, /Pipeline parameters/, `${label}: a valid peer run stays readable`);
    }
    assert.deepEqual(errors.filter(error => !/^HTTP 404 /.test(error)), []);
    return { label, method, scenario: item.id, operands: rows, ...(overview && { overview: overview.slice(0, 400) }) };
  } finally {
    await context.close();
  }
}

// A receipt variation that must not refuse the operand: its row is verified, beside the primary and reference rows.
async function accepted(label, { method, item, hosted }, route) {
  const { context, page, errors } = await open(method, item.id, { route });
  try {
    await loaded(page, label);
    await settled(page, hosted.length, label);
    const rows = (await operandTable(page).getByRole("row").allInnerTexts()).slice(1).map(text => text.replace(/\s+/g, " "));
    assert.ok(rows.every(text => /Verified/.test(text) && !/Refused/.test(text)), `${label}: expected every row verified: ${rows.join(" || ")}`);
    assert.deepEqual(errors, []);
    return { label, operands: rows };
  } finally {
    await context.close();
  }
}

const sample = hostedCases[0];
const [target] = sample.hosted;
const receiptPath = `/qualification/${sample.item.spectralHostReceipt}`;
const rewriteReceipt = edit => async page => {
  const receipt = await readJson(sample.item.spectralHostReceipt);
  const record = receipt.map(pair => pair[1]).find(value => value.id === (sample.item.archiveScenario ?? sample.item.id)
    && value.runs.some(run => run.id === target.run.id));
  edit(record, record.runs.find(run => run.id === target.run.id), record.comparisons.find(comparison => comparison.right === target.run.id));
  await page.route(`**${receiptPath}`, route => route.fulfill(json(receipt)));
};
const archiveUrl = `**/qualification/${target.path}`;
const serve = (bytes) => async page => page.route(archiveUrl, route => route.fulfill({ status: 200, contentType: "application/octet-stream", body: bytes }));

try {
  const receipts = [];
  for (const entry of cases) receipts.push(await checkCase(entry));
  const bytes = await readFile(join(preview, target.path));
  const flipped = Buffer.from(bytes);
  const memberOffset = flipped.indexOf(Buffer.from('"values"'));
  assert.ok(memberOffset >= 0, "The stored archive includes a scientific JSON member");
  flipped[memberOffset + 1] ^= 0x01;
  const wrong = { implementation: target.implementation, expect: /Cannot read this pipeline run\./ };
  // Reading a sealed archive in the run overview grants nothing: the receipt's runtime refusal does not unread it.
  const readable = { implementation: target.implementation, expect: /Pipeline parameters/ };
  const sealedDigest = createHash("sha256").update(bytes).digest("hex");
  const withPeer = edit => async page => {
    const peer = `${target.path.replace(/\.n4a$/, "")}-peer.n4a`;
    const index = structuredClone(catalog);
    const { cases: listed, scenarios } = index[sample.method];
    const subject = listed.find(item => item.id === sample.item.id);
    subject.variantArchives.push({ label: `${target.label} (peer)`, path: peer });
    const variants = scenarios.find(item => item.id === sample.item.id).variants;
    variants.push(structuredClone(variants[subject.variantArchives.findIndex(item => item.path === target.path)]));
    await page.route("**/qualification/index.json", route => route.fulfill(json(index)));
    await rewriteReceipt((record, run, comparison) => {
      const copy = structuredClone(run);
      Object.assign(copy, { id: `${run.id}-peer`, archive: `${dirname(run.archive)}/${peer.split("/").at(-1)}` });
      edit(copy);
      record.runs.push(copy);
      record.comparisons.push({ ...comparison, right: copy.id });
    })(page);
    await page.route(`**/qualification/${peer}`, route => route.fulfill({ status: 200, contentType: "application/octet-stream", body: bytes }));
  };
  const runtimeField = Object.hasOwn(target.run.runtime, "seed") ? "seed" : "sdk_version";
  assert.ok(Object.hasOwn(target.run.runtime, runtimeField), "The host archive states its seed or SDK version");
  const runtimeRefusal = new RegExp(`another runtime than its host receipt states \\(${runtimeField}\\)`);
  const changeRuntime = run => { run.runtime[runtimeField] = `${run.runtime[runtimeField]}-changed`; };
  const refusals = [
    await refusal("receipt names the Methods wire for an archive sealed under another", sample, rewriteReceipt((_, run) => { delete run.wire; }),
      /Unsupported archived record/, wrong),
    await refusal("receipt names an unknown wire", sample, rewriteReceipt((_, run) => { run.wire = "nirs4all-x.other-qualification"; }),
      /Unknown archive wire nirs4all-x\.other-qualification/, wrong),
    await refusal("archive bytes changed", sample, serve(flipped), /n4a integrity refusal/),
    await refusal("receipt records a difference the archive does not measure", sample,
      rewriteReceipt((_, __, comparison) => { comparison.max_abs_error = 0.125; }), /disagrees with the host receipt/),
    await refusal("receipt compares another primary archive", sample,
      rewriteReceipt((_, __, comparison) => { comparison.left_archive_sha256 = "0".repeat(64); }), /different primary archive/),
    await refusal("receipt names an archive the case does not list", sample,
      rewriteReceipt((_, run) => { run.archive = `../${sample.item.reference.split("/").at(-1)}`; }), /does not list/),
    await refusal("receipt declares an archive that is the primary Methods archive under the other wire", sample,
      serve(await readFile(join(preview, sample.item.native))), /Unsupported archived record/),
    // The same sealed archive listed a second time with one declaration changed: its row is refused, its peer's is not.
    await refusal("a refused operand does not hide its valid peer", sample, withPeer(peer => { peer.wire = "nirs4all-x.other-qualification"; }),
      /Unknown archive wire/),
    await refusal(`a peer whose receipt states another ${runtimeField} is refused beside its valid peer`, sample,
      withPeer(changeRuntime), runtimeRefusal),
    await refusal(`receipt states another ${runtimeField}`, sample, rewriteReceipt((_, run) => changeRuntime(run)),
      runtimeRefusal, readable),
    await refusal("receipt states another SDK revision and Methods build", sample, rewriteReceipt((_, run) => {
      run.runtime.sdk_git_commit = "0".repeat(40);
      run.runtime.native_library_sha256 = "f".repeat(64);
    }), /another runtime than its host receipt states \((?:sdk_git_commit, native_library_sha256|native_library_sha256, sdk_git_commit)\)/, readable),
    await refusal("receipt states a runtime field the archive does not record", sample,
      rewriteReceipt((_, run) => { run.runtime.provenance = "unrecorded"; }), /another runtime than its host receipt states \(provenance\)/),
    await refusal("receipt omits a runtime field the archive records", sample,
      rewriteReceipt((_, run) => { delete run.runtime[runtimeField]; }), runtimeRefusal),
    await refusal("receipt states no runtime", sample, rewriteReceipt((_, run) => { delete run.runtime; }),
      /another runtime than its host receipt states\./),
    await refusal("receipt states another digest for the host archive", sample,
      rewriteReceipt((_, __, comparison) => { comparison.right_archive_sha256 = "0".repeat(64); }), /another digest for the archive/),
    // One archive declared under two wires has no single wire to be read under: neither declaration is trusted.
    await refusal("an archive declared under two wires", sample, rewriteReceipt((record, run, comparison) => {
      record.runs.push({ ...run, id: `${run.id}-again`, wire: "nirs4all-x.other-qualification" });
      record.comparisons.push({ ...comparison, right: `${run.id}-again` });
    }), /more than one wire/),
  ];
  // Beside the refused peer, the operand of the same archive stays verified (its own row, not the primary's).
  for (const text of ["a refused operand", "a peer whose receipt"]) {
    const peers = refusals.find(({ label }) => label.startsWith(text)).operands;
    const own = peers.find(row => row.startsWith(`${target.label} `) && !row.startsWith(`${target.label} (peer)`));
    const peer = peers.find(row => row.startsWith(`${target.label} (peer)`));
    assert.ok(/Verified/.test(own) && /Refused/.test(peer), `The refused operand and its valid peer must both be shown: ${JSON.stringify(peers)}`);
  }
  const accepts = [
    await accepted("receipt states its runtime in another key order", sample,
      rewriteReceipt((_, run) => { run.runtime = Object.fromEntries(Object.entries(run.runtime).reverse()); })),
    await accepted("receipt states the digest of the host archive", sample,
      rewriteReceipt((_, __, comparison) => { comparison.right_archive_sha256 = sealedDigest; })),
  ];
  const forged = [];
  const failures = [];
  if (values.forged) {
    const manifest = JSON.parse(await readFile(join(values.forged, "forged.json"), "utf8"));
    for (const probe of manifest) {
      const subject = cases.find(({ method, item }) => method === probe.method && item.id === probe.scenario);
      assert.ok(subject, `${probe.name}: no such case`);
      const [declared] = subject.hosted;
      const body = await readFile(join(values.forged, probe.file));
      try {
        forged.push(await refusal(`forged: ${probe.name}`, subject, async page => {
          await page.route(`**/qualification/${probe.archive}`, route => route.fulfill({ status: 200, contentType: "application/octet-stream", body }));
        }, new RegExp(probe.expect), { implementation: declared.implementation, expect: new RegExp(probe.expectOverview ?? probe.expect) }));
      } catch (error) {
        failures.push(error.message.split("\n")[0]);
      }
    }
    assert.deepEqual(failures, [], "Forged archives were not refused as expected");
  }
  const result = {
    browser: browser.version(), origin: "http://127.0.0.1:<ephemeral>",
    page: { sha256: createHash("sha256").update(await readFile(files.get("/pipeline-replay.mjs"))).digest("hex") },
    ui: { sha256: createHash("sha256").update(await readFile(resolve(values.ui))).digest("hex") },
    cases: receipts, refusals, accepted: accepts, forged,
  };
  if (values.receipt) await writeFile(values.receipt, JSON.stringify(result, null, 2) + "\n");
  console.log(JSON.stringify(result, null, 2));
} finally {
  await browser.close();
  await new Promise(resolveClosed => server.close(resolveClosed));
}
