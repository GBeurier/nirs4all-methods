// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Grouped Core JS/WASM host driver for model-free Methods procedures on raw input.
//
// One fresh Node process runs every case of one execution profile through the public Core SDK functions
// `runProcedureCharts`, `replayProcedureCharts`, `sealProcedureChartResults` and `reproduceProcedureChartResults`
// (DAG-ML WASM plan, initial full refit, fit-free package and results-only record; the DAG-ML chart host
// `dag-ml-wasm/n4m-procedure-chart`; Methods WASM). The driver computes no number: every output is the Methods
// WASM result, and a refusal of any owner is reported with the owner's own words, never as a measurement.
//
//   node core_wasm_procedure_charts.mjs --request REQ.json --out RES.json
//
// Request (`n4m.core-wasm-procedure-charts-request.v1`), mode `run` or `replay`:
//   runtime: { core_wasm_dir, core_revision?, expect: { <module name>: sha256, methods_revision?, node_version?, ... } }
//            Relative paths of the request (core_wasm_dir, seal_dir, x.f64le_file, sealed_chart) are relative to the request file.
//            `core_wasm_dir` is the consolidated Core `bindings/wasm` tree (src/, native/, node_modules/dag-ml-wasm,
//            node_modules/@nirs4all/methods). Every module in MODULES must have an `expect` digest; any mismatch refuses
//            the whole run before a case is read.
//   seal_dir: directory of the sealed results-only charts (mode `run`).
//   cases[]:  { id, method, params, sample_ids, x: { shape, f64le_file, sha256 }, dsl_text, envelope_text | envelope,
//               dataset_identity, python_reference?, sealed_chart? (replay), sealed_chart_sha256? (replay) }
//             `dsl_text` and `envelope_text` are the exact JSON texts of the Python DAG-ML reference: a JavaScript
//             object re-serializes the doubles 0.0 and 1.0 as integers, which DAG-ML types as another recipe.
//             `dataset_identity` is the `sha256.raw.v1` owner identity of the archived dataset artifact.
// Result (`n4m.core-wasm-procedure-charts-result.v1`): see `caseResult`. Negative zero is written as `-0.0`.
// Exit status: 0 the run completed (cases may be refused), 2 invalid request, 3 runtime refused, 4 driver failure.
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

export const REQUEST_SCHEMA = 'n4m.core-wasm-procedure-charts-request.v1';
export const RESULT_SCHEMA = 'n4m.core-wasm-procedure-charts-result.v1';
// Every module a run loads, relative to `core_wasm_dir`. The names are the keys of `runtime.expect`.
export const MODULES = Object.freeze({
  core_index: 'src/index.js',
  core_n4a: 'src/n4a.js',
  core_archive_v2: 'src/archive-v2.js',
  core_procedure_charts: 'src/procedure-charts.js',
  core_native_wasm: 'native/nirs4all_core_wasm_native_bg.wasm',
  dag_ml_wasm_js: 'node_modules/dag-ml-wasm/dag_ml_wasm.js',
  dag_ml_wasm: 'node_modules/dag-ml-wasm/dag_ml_wasm_bg.wasm',
  dag_chart_host: 'node_modules/dag-ml-wasm/n4m_procedure_chart.mjs',
  dag_procedure_results: 'node_modules/dag-ml-wasm/procedure_results.mjs',
  methods_dist_index: 'node_modules/@nirs4all/methods/dist/index.js',
  methods_wasm: 'node_modules/@nirs4all/methods/dist/n4m.wasm',
});
const WASM_CONTROLLER = 'controller:methods.wasm.diagnostic-chart';
const NEGATIVE_ZERO = '__n4m_negative_zero__';
const NON_FINITE = { nan: NaN, inf: Infinity, '-inf': -Infinity };

class RequestError extends Error {}
class RuntimeRefused extends Error {}

const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
const isObject = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
const isHex = (value) => typeof value === 'string' && /^[0-9a-f]{64}$/.test(value);
const requireRequest = (ok, message) => { if (!ok) throw new RequestError(message); };

// JSON text that keeps negative zero (`-0.0`), which `JSON.stringify` drops and Python reads back as `-0.0`.
export function stringify(value, space) {
  const text = JSON.stringify(value, (_key, item) => (Object.is(item, -0) ? NEGATIVE_ZERO : item), space);
  return text.replaceAll(`"${NEGATIVE_ZERO}"`, '-0.0');
}

// Structural equality of two JSON wire values, distinguishing -0 from 0 and treating NaN as equal to itself.
export function sameWire(left, right) {
  if (typeof left === 'number' && typeof right === 'number') return Object.is(left, right);
  if (Array.isArray(left) && Array.isArray(right)) {
    return left.length === right.length && left.every((item, index) => sameWire(item, right[index]));
  }
  if (isObject(left) && isObject(right)) {
    const keys = Object.keys(left);
    return keys.length === Object.keys(right).length && keys.every((key) => key in right && sameWire(left[key], right[key]));
  }
  return left === right;
}

// Relative paths of a request are relative to the request file, so a request moves with its evidence directory.
export function resolvePaths(request, base) {
  const at = (path) => resolve(base, path);
  request.runtime.core_wasm_dir = at(request.runtime.core_wasm_dir);
  if (typeof request.seal_dir === 'string') request.seal_dir = at(request.seal_dir);
  for (const item of request.cases) {
    item.x.f64le_file = at(item.x.f64le_file);
    if (typeof item.sealed_chart === 'string') item.sealed_chart = at(item.sealed_chart);
  }
  return request;
}

// ---- request validation (no module is loaded before this passes) --------------------------------
export function validateRequest(request) {
  requireRequest(isObject(request) && request.schema === REQUEST_SCHEMA, `the request schema must be ${REQUEST_SCHEMA}`);
  requireRequest(['run', 'replay'].includes(request.mode), 'mode must be "run" or "replay"');
  const { runtime } = request;
  requireRequest(isObject(runtime) && typeof runtime.core_wasm_dir === 'string' && runtime.core_wasm_dir.length > 0,
    'runtime.core_wasm_dir is required');
  requireRequest(isObject(runtime.expect), 'runtime.expect is required');
  for (const name of Object.keys(MODULES)) {
    requireRequest(isHex(runtime.expect[name]), `runtime.expect.${name} must be the sha256 of ${MODULES[name]}`);
  }
  requireRequest(Array.isArray(request.cases) && request.cases.length > 0, 'cases must be a non-empty array');
  if (request.mode === 'run') requireRequest(typeof request.seal_dir === 'string' && request.seal_dir.length > 0, 'seal_dir is required in run mode');
  const seen = new Set();
  for (const item of request.cases) {
    requireRequest(isObject(item) && typeof item.id === 'string' && item.id.length > 0 && !seen.has(item.id),
      'every case needs a unique id');
    seen.add(item.id);
    const where = `case ${item.id}`;
    requireRequest(typeof item.method === 'string' && /^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$/.test(item.method), `${where}: method`);
    requireRequest(isObject(item.params), `${where}: params must be an object`);
    requireRequest(Array.isArray(item.sample_ids) && item.sample_ids.length > 0 && item.sample_ids.every((id) => typeof id === 'string')
      && new Set(item.sample_ids).size === item.sample_ids.length, `${where}: sample_ids must be unique strings`);
    const x = item.x;
    requireRequest(isObject(x) && Array.isArray(x.shape) && x.shape.length === 2 && x.shape.every(Number.isSafeInteger)
      && x.shape[0] === item.sample_ids.length && x.shape[1] > 0 && typeof x.f64le_file === 'string' && isHex(x.sha256),
    `${where}: x must be { shape: [rows, cols], f64le_file, sha256 } with one row per sample ID`);
    requireRequest(typeof item.dsl_text === 'string' && item.dsl_text.length > 0, `${where}: dsl_text must be the exact DSL text`);
    requireRequest(typeof item.envelope_text === 'string' || isObject(item.envelope), `${where}: envelope_text (or envelope) is required`);
    const identity = item.dataset_identity;
    requireRequest(isObject(identity) && identity.fingerprint_profile === 'sha256.raw.v1' && isHex(identity.fingerprint),
      `${where}: dataset_identity must be the sha256.raw.v1 owner identity of the archived dataset`);
    if (request.mode === 'replay') {
      requireRequest(typeof item.sealed_chart === 'string' && item.sealed_chart.length > 0, `${where}: sealed_chart is required in replay mode`);
    }
  }
  return request;
}

// ---- runtime pin ---------------------------------------------------------------------------------
function pinRuntime(runtimeRequest) {
  const base = resolve(runtimeRequest.core_wasm_dir);
  const modules = {};
  const mismatches = [];
  for (const [name, relative] of Object.entries(MODULES)) {
    const path = join(base, relative);
    let digest;
    try { digest = sha256(readFileSync(path)); } catch (error) { throw new RuntimeRefused(`module ${name} (${path}) is unreadable: ${error.message}`); }
    modules[name] = { path, sha256: digest };
    if (digest !== runtimeRequest.expect[name]) mismatches.push(`${name}: ${digest} is not the expected ${runtimeRequest.expect[name]}`);
  }
  if (mismatches.length > 0) throw new RuntimeRefused(`the loaded modules differ from the evidence: ${mismatches.join('; ')}`);
  const expectedNode = runtimeRequest.expect.node_version;
  if (expectedNode !== undefined && expectedNode !== process.version) {
    throw new RuntimeRefused(`Node ${process.version} is not the expected ${expectedNode}`);
  }
  return { base, modules };
}

async function loadSdk(pin) {
  const load = (relative) => import(pathToFileURL(join(pin.base, relative)).href);
  const [core, n4a, index, chart] = await Promise.all([load(MODULES.core_procedure_charts), load(MODULES.core_n4a),
    load(MODULES.core_index), load(MODULES.dag_chart_host)]);
  const [dag, methods] = await Promise.all([index.load_dag_ml_wasm(), index.load_methods_wasm()]);
  return { core, n4a, index, chart, dag, methods };
}

// ---- one case ------------------------------------------------------------------------------------
const readBytes = (item, path) => {
  try { return readFileSync(path); } catch (error) { throw new RequestError(`${item.id}: ${path} is unreadable: ${error.message}`); }
};

function readInput(item) {
  const [rows, cols] = item.x.shape;
  const bytes = readBytes(item, item.x.f64le_file);
  if (bytes.length !== rows * cols * 8) throw new RequestError(`${item.id}: ${item.x.f64le_file} holds ${bytes.length} bytes, not ${rows}x${cols} binary64`);
  if (sha256(bytes) !== item.x.sha256) throw new RequestError(`${item.id}: ${item.x.f64le_file} differs from its declared sha256`);
  const X = new Float64Array(rows * cols);
  new Uint8Array(X.buffer).set(bytes);
  return { sampleIds: [...item.sample_ids], X, cols };
}

// The exact reference DSL text with only the controller id replaced by the Methods WASM chart host.
function wasmRecipe(item) {
  const dsl = JSON.parse(item.dsl_text);
  const controllers = new Set(dsl.steps.map((step) => step.metadata?.controller_id));
  if (controllers.size !== 1) throw new RequestError(`${item.id}: the reference DSL must name one chart controller`);
  const [python] = controllers;
  const parts = item.dsl_text.split(JSON.stringify(python));
  if (parts.length < 2) throw new RequestError(`${item.id}: the reference DSL text does not carry its controller id literally`);
  const text = parts.join(JSON.stringify(WASM_CONTROLLER));
  const wasm = JSON.parse(text);
  if (!wasm.steps.every((step) => step.metadata.controller_id === WASM_CONTROLLER)) throw new RequestError(`${item.id}: controller replacement failed`);
  const [declaration] = wasm.steps[0].terminal_procedures ?? [];
  if (!declaration || declaration.operator !== `n4m:${item.method}` || !sameWire(declaration.params, item.params)) {
    throw new RequestError(`${item.id}: the reference DSL does not declare n4m:${item.method} with the archived parameters`);
  }
  return text;
}

const envelopeText = (item) => item.envelope_text ?? JSON.stringify(item.envelope);
const identityFingerprints = (record) => record.input_data_identities.map((identity) => identity.identity_fingerprint);

// Typed outputs of the direct Methods WASM call (no DAG-ML), in the wire form of the record.
function directOutputs(sdk, admitted, item, matrix) {
  const outputs = sdk.chart.runN4mProcedure(sdk.methods, admitted, { operator: `n4m:${item.method}`, params: item.params }, matrix);
  return JSON.parse(sdk.chart.n4mProcedureOutputsJson(outputs));
}

function procedureChecks(sdk, admitted, item, source, run) {
  const { record, package: pkg } = run;
  const [result] = record.procedure_results;
  const checks = {
    fit_free: run.calls.length === 1 && run.calls[0].phase === 'REFIT' && pkg.outputs.length === 0 && pkg.artifacts.length === 0
      && Object.keys(pkg.raw_artifact_payloads).length === 0 && pkg.data_identities.length === 0,
    direct_methods_wasm_equal: sameWire(result.outputs,
      directOutputs(sdk, admitted, item, { data: source.X, rows: source.sampleIds.length, cols: source.cols })),
    python_reference_outputs_equal: null,
    python_result_fingerprint_equal: null,
    python_input_identities_equal: null,
    predict_replay_in_cohort_order_equal_direct: null,
  };
  const reference = item.python_reference;
  if (reference) {
    checks.python_reference_outputs_equal = sameWire(result.outputs, reference.outputs);
    checks.python_result_fingerprint_equal = result.result_fingerprint === reference.result_fingerprint;
    checks.python_input_identities_equal = sameWire(identityFingerprints(record), reference.input_data_identity_fingerprints);
  }
  return checks;
}

async function predictReplay(sdk, admitted, item, source, run) {
  const envelope = JSON.parse(envelopeText(item));
  const cohort = { role: 'inference', relations: envelope.coordinator_relations, target_names: ['y'],
    data_content_fingerprint: envelope.data_content_fingerprint, target_content_fingerprint: null };
  const replay = await sdk.core.replayProcedureCharts(run.packageJson, cohort, source, { runId: `run:${run.record.package_id}.predict` });
  const [replayed] = replay.replayOutcome.procedure_results;
  const position = new Map(source.sampleIds.map((id, index) => [id, index]));
  const rows = new Float64Array(replayed.sample_ids.length * source.cols);
  replayed.sample_ids.forEach((id, row) => rows.set(source.X.subarray(position.get(id) * source.cols, (position.get(id) + 1) * source.cols), row * source.cols));
  const direct = directOutputs(sdk, admitted, item, { data: rows, rows: replayed.sample_ids.length, cols: source.cols });
  return replay.calls.length === 1 && replay.calls[0].phase === 'PREDICT' && replayed.phase === 'PREDICT'
    && sameWire([...replayed.sample_ids].sort(), [...source.sampleIds].sort()) && sameWire(replayed.outputs, direct);
}

function caseResult(item, run, extra) {
  const [result] = run.record.procedure_results;
  return {
    id: item.id, method: item.method, status: 'measured', refusal: null, refusal_source: null,
    outputs: result.outputs, result_fingerprint: result.result_fingerprint,
    record_fingerprint: run.record.record_fingerprint, package_fingerprint: run.package.package_fingerprint,
    input_data_identity_fingerprints: identityFingerprints(run.record), sample_ids: result.sample_ids,
    controller_version: run.runtime.controller_version, ...extra,
  };
}

// The Python DAG-ML record names another controller (hence another package and record fingerprint by design): only the
// result fingerprint, which covers the typed outputs alone, is a cross-host identity. The record fingerprint is reported.
function referenceReport(item, run) {
  const reference = item.python_reference;
  return {
    python_reference_present: Boolean(reference), python_reference_refusal: reference ? null : (item.python_refusal ?? null),
    python_record_fingerprint: reference?.record_fingerprint ?? null,
    python_record_fingerprint_equal: reference ? reference.record_fingerprint === run.record.record_fingerprint : null,
  };
}

const refused = (item, error, source) => ({
  id: item.id, method: item.method, status: 'refused', refusal: String(error?.message ?? error).slice(0, 4000),
  refusal_source: source, outputs: null, result_fingerprint: null, record_fingerprint: null, package_fingerprint: null,
  input_data_identity_fingerprints: null, checks: null, sealed_chart: null, elapsed_ms: null,
});

async function runCase(sdk, admitted, item, sealDir) {
  let source, dslText;
  try {
    source = readInput(item);
    dslText = wasmRecipe(item);
  } catch (error) {
    if (error instanceof RequestError) return refused(item, error, 'input_contract');
    throw error;
  }
  const scope = item.id.replace(/[^A-Za-z0-9._-]/g, '_');
  const started = performance.now();
  let run;
  try {
    run = await sdk.core.runProcedureCharts({ dsl: dslText, trainingEnvelope: envelopeText(item), trainingSampleIds: source.sampleIds,
      packageId: item.package_id ?? `package:qualification.wasm.${scope}` }, source);
  } catch (error) {
    return refused(item, error, 'owner');
  }
  const elapsed = performance.now() - started;
  const checks = procedureChecks(sdk, admitted, item, source, run);
  try {
    checks.predict_replay_in_cohort_order_equal_direct = await predictReplay(sdk, admitted, item, source, run);
  } catch (error) {
    return refused(item, `PREDICT replay refused: ${error?.message ?? error}`, 'owner');
  }
  let sealed;
  try {
    const { archiveBytes } = await sdk.core.sealProcedureChartResults(run, { inputs: [{ id: 'dataset', identity: item.dataset_identity }] });
    const opened = await sdk.core.openProcedureChartResults(archiveBytes);
    checks.sealed_record_equals_run_record = opened.recordJson === run.recordJson;
    const path = join(sealDir, `${scope}.n4a`);
    writeFileSync(path, archiveBytes);
    sealed = { path, sha256: sha256(archiveBytes), bytes: archiveBytes.byteLength };
  } catch (error) {
    return refused(item, `sealing refused: ${error?.message ?? error}`, 'owner');
  }
  return caseResult(item, run, { checks, reference: referenceReport(item, run), sealed_chart: sealed, elapsed_ms: elapsed });
}

async function replayCase(sdk, item) {
  let source;
  try { source = readInput(item); } catch (error) {
    if (error instanceof RequestError) return refused(item, error, 'input_contract');
    throw error;
  }
  let bytes;
  try { bytes = new Uint8Array(readBytes(item, item.sealed_chart)); } catch (error) { return refused(item, error, 'input_contract'); }
  const digest = sha256(bytes);
  if (item.sealed_chart_sha256 !== undefined && item.sealed_chart_sha256 !== digest) {
    return refused(item, `${item.sealed_chart} is not the sealed chart of the evidence (sha256 ${digest})`, 'input_contract');
  }
  const started = performance.now();
  try {
    const { archived, fresh } = await sdk.core.reproduceProcedureChartResults(bytes, source);
    const elapsed = performance.now() - started;
    const stored = JSON.parse(archived.recordJson);
    const [storedResult] = stored.procedure_results;
    const [freshResult] = fresh.record.procedure_results;
    const referenced = archived.inputs.some((input) => input.identity.fingerprint === item.dataset_identity.fingerprint);
    // Core re-fits under `<package_id>.reproduction`: the package and record fingerprints differ from the archived ones by
    // design, the result fingerprint (typed outputs) is what a cold re-fit must reproduce.
    const replay = {
      validated_as_reproduction: true, archived_result_fingerprint: storedResult.result_fingerprint,
      fresh_result_fingerprint: freshResult.result_fingerprint, archived_record_fingerprint: stored.record_fingerprint,
      fresh_record_fingerprint: fresh.record.record_fingerprint, archived_package_id: stored.package_id,
      fresh_package_id: fresh.record.package_id, archived_inputs_reference_the_dataset_identity: referenced,
    };
    const reference = item.python_reference;
    return caseResult(item, fresh, {
      checks: { fit_free: fresh.calls.length === 1 && fresh.package.outputs.length === 0 && fresh.package.artifacts.length === 0,
        reproduces_archived_result: freshResult.result_fingerprint === storedResult.result_fingerprint
          && sameWire(freshResult.outputs, storedResult.outputs) && referenced,
        python_reference_outputs_equal: reference ? sameWire(freshResult.outputs, reference.outputs) : null,
        python_result_fingerprint_equal: reference ? freshResult.result_fingerprint === reference.result_fingerprint : null },
      reference: referenceReport(item, fresh),
      sealed_chart: { path: item.sealed_chart, sha256: digest, bytes: bytes.byteLength }, replay, elapsed_ms: elapsed });
  } catch (error) {
    return refused(item, error, 'owner');
  }
}

// ---- main ----------------------------------------------------------------------------------------
async function execute(request) {
  const pin = pinRuntime(request.runtime);
  const sdk = await loadSdk(pin);
  const identity = sdk.chart.n4mWasmRuntimeIdentity(sdk.methods, pin.modules.methods_wasm.sha256);
  for (const key of ['methods_revision', 'controller_version']) {
    const wanted = request.runtime.expect[key];
    const actual = key === 'methods_revision' ? identity.revision : identity.controller_version;
    if (wanted !== undefined && wanted !== actual) throw new RuntimeRefused(`the loaded Methods runtime ${key} is ${actual}, not ${wanted}`);
  }
  const admitted = JSON.parse(sdk.dag.n4m_terminal_procedure_refs_json(JSON.stringify(sdk.methods.manifest())));
  if (request.mode === 'run') mkdirSync(request.seal_dir, { recursive: true });
  const cases = [];
  for (const item of request.cases) {
    cases.push(request.mode === 'run' ? await runCase(sdk, admitted, item, request.seal_dir) : await replayCase(sdk, item));
  }
  return {
    schema: RESULT_SCHEMA, mode: request.mode, runtime: {
      node_version: process.version, platform: `${process.platform}-${process.arch}`, core_wasm_dir: pin.base,
      core_revision: request.runtime.core_revision ?? null, modules: pin.modules, methods: identity,
      controller_version: identity.controller_version, admitted_procedures: admitted,
    }, cases,
    summary: { cases: cases.length, measured: cases.filter((c) => c.status === 'measured').length,
      refused: cases.filter((c) => c.status === 'refused').length },
  };
}

function parseArguments(argv) {
  const found = {};
  for (let index = 0; index < argv.length; index += 2) {
    const flag = argv[index];
    if (!['--request', '--out'].includes(flag) || argv[index + 1] === undefined) throw new RequestError(`usage: --request REQ.json --out RES.json (got ${flag})`);
    found[flag.slice(2)] = argv[index + 1];
  }
  if (!found.request || !found.out) throw new RequestError('usage: --request REQ.json --out RES.json');
  return found;
}

async function main() {
  let args;
  let request;
  try {
    args = parseArguments(process.argv.slice(2));
    request = resolvePaths(validateRequest(JSON.parse(readFileSync(args.request, 'utf8'))), dirname(resolve(args.request)));
  } catch (error) {
    process.stderr.write(`invalid request: ${error.message}\n`);
    return 2;
  }
  try {
    writeFileSync(args.out, `${stringify(await execute(request), 1)}\n`);
    return 0;
  } catch (error) {
    if (error instanceof RuntimeRefused || error instanceof RequestError) {
      writeFileSync(args.out, `${stringify({ schema: RESULT_SCHEMA, mode: request.mode, refused_run: error.message, cases: [] }, 1)}\n`);
      process.stderr.write(`${error instanceof RuntimeRefused ? 'runtime refused' : 'invalid request'}: ${error.message}\n`);
      return error instanceof RuntimeRefused ? 3 : 2;
    }
    process.stderr.write(`driver failure: ${error?.stack ?? error}\n`);
    return 4;
  }
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  process.exitCode = await main();
}
