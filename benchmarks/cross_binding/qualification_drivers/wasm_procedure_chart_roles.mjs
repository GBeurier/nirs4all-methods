#!/usr/bin/env node
/** WASM host driver for chart procedures with input roles (`y`, row-paired `labels`/`groups`).
 *
 * A scientific qualification driver, not a published command. One Node process runs every
 * case of one request through the staged dag-ml-wasm package and the Methods JS/WASM runtime:
 * compiled recipe, signed role manifest, explicit REFIT plan, initial full refit with the
 * role inputs (`execute_initial_full_refit_with_procedure_references_json`), fit-free
 * package and results-only record. The driver computes no number and converts no value:
 * binary64 rows/targets and int64 operands are read from exact little-endian files bound by
 * SHA-256; int64 operands reach Methods as BigInt64Array.
 *
 * Usage: node benchmarks/cross_binding/qualification_drivers/wasm_procedure_chart_roles.mjs <staged dag-ml-wasm package> <Methods JS dist>
 *          --request REQ.json --out RES.json
 *
 * Request (`dag-ml.wasm-procedure-chart-roles-request.v1`):
 * - `runtime`: `{ expect: { wasm_sha256, git_revision? } }`, checked against the loaded runtime.
 * - `cases[]`: `{ id, dsl_text, envelope_text, training_sample_ids, package_id,
 *   procedure_references_text, x: { sample_ids, cols, f64le_file, sha256 },
 *   axis?: { f64le_file, sha256 }, targets?: { sample_ids, cols, f64le_file, sha256 },
 *   references?: { <port>: { sample_ids, cols, f64le_file, sha256 } },
 *   reference_procedures?: string[],
 *   paired: { <port>: { sample_ids, i64le_file, sha256 } }, reproduce?: { record_text, package_text } }`.
 *   With `reproduce`, the fresh record must validate (DAG-ML) as an exact reproduction of the
 *   stored record against its package, else the case is refused.
 *
 * Relative paths are relative to the request file. Result schema
 * `dag-ml.wasm-procedure-chart-roles-result.v1`. Exit status: 0 the run completed (cases may
 * be refused), 2 invalid request, 3 runtime refused.
 */
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const REQUEST_SCHEMA = 'dag-ml.wasm-procedure-chart-roles-request.v1';
const RESULT_SCHEMA = 'dag-ml.wasm-procedure-chart-roles-result.v1';
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const fail = (code, message) => { console.error(message); process.exit(code); };
const owner = call => { try { return call(); } catch (error) { throw typeof error === 'string' ? new Error(error) : error; } };
const message = error => {
  if (error instanceof Error) return error.message;
  if (typeof error === 'string') return error;
  return JSON.stringify(error);
};

const [packageArg, distArg] = process.argv.slice(2);
const option = name => { const at = process.argv.indexOf(name); return at > 0 ? process.argv[at + 1] : undefined; };
const requestPath = option('--request');
const outPath = option('--out');
if (!packageArg || !distArg || !requestPath || !outPath) {
  fail(2, 'usage: run_wasm_procedure_chart_roles.mjs <dag-ml-wasm package> <Methods JS dist> --request REQ --out RES');
}
let request;
try {
  request = JSON.parse(fs.readFileSync(requestPath, 'utf8'));
} catch (error) {
  fail(2, `invalid request: ${message(error)}`);
}
if (request?.schema !== REQUEST_SCHEMA) fail(2, `request schema must be ${REQUEST_SCHEMA}`);
const base = path.dirname(path.resolve(requestPath));

const packageDir = path.resolve(packageArg);
const methodsDist = path.resolve(distArg);
const methods = await import(pathToFileURL(path.join(methodsDist, 'index.js')).href);
await methods.loadModule();
const wasmBytes = fs.readFileSync(path.join(methodsDist, 'n4m.wasm'));
const wasmSha256 = sha256(wasmBytes);
const pkg = JSON.parse(fs.readFileSync(path.join(packageDir, 'package.json'), 'utf8'));
const dagMl = pkg.type === 'module'
  ? await import(pathToFileURL(path.join(packageDir, 'dag_ml_wasm.js')).href)
  : createRequire(import.meta.url)(path.join(packageDir, 'dag_ml_wasm.js'));
if (pkg.type === 'module') dagMl.initSync({ module: fs.readFileSync(path.join(packageDir, 'dag_ml_wasm_bg.wasm')) });
const chart = await import(pathToFileURL(path.join(packageDir, 'n4m_procedure_chart.mjs')).href);

const expect = request.runtime?.expect ?? {};
let identity;
try {
  identity = chart.n4mWasmRuntimeIdentity(methods, wasmSha256);
} catch (error) {
  fail(3, `runtime refused: ${message(error)}`);
}
if (expect.wasm_sha256 !== wasmSha256) fail(3, `runtime refused: n4m.wasm sha256 ${wasmSha256} is not the expected one`);
if (expect.git_revision !== undefined && expect.git_revision !== methods.gitRevision()) {
  fail(3, `runtime refused: Methods revision ${methods.gitRevision()} is not ${expect.git_revision}`);
}
const dagWasm = fs.readFileSync(path.join(packageDir, 'dag_ml_wasm_bg.wasm'));
const runtime = {
  methods: identity, methods_version: methods.version(), methods_git_revision: methods.gitRevision(),
  wasm_sha256: wasmSha256, dag_ml_wasm: { version: pkg.version, wasm_sha256: sha256(dagWasm) },
  controller_id: chart.N4M_PROCEDURE_CHART_CONTROLLER_ID, node: process.version,
};

function ids(value, key) {
  const list = value?.[key];
  if (!Array.isArray(list) || !list.every(id => typeof id === 'string')) throw new Error(`\`${key}\` must be a list of sample IDs`);
  return list;
}

/** The exact bytes of a little-endian sidecar of `count` 8-byte values. */
function sidecar(value, fileKey, count) {
  const file = path.join(base, String(value?.[fileKey]));
  const bytes = fs.readFileSync(file);
  if (bytes.length !== count * 8 || sha256(bytes) !== value.sha256) throw new Error(`${file}: size or SHA-256 mismatch`);
  return bytes;
}

function f64Values(value, count) {
  const bytes = sidecar(value, 'f64le_file', count);
  const data = new Float64Array(count);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < data.length; i += 1) data[i] = view.getFloat64(i * 8, true);
  return data;
}

function f64Rows(value) {
  const sampleIds = ids(value, 'sample_ids');
  const cols = value.cols;
  if (!Number.isSafeInteger(cols) || cols <= 0) throw new Error('`cols` must be a positive integer');
  const data = f64Values(value, sampleIds.length * cols);
  return { sampleIds, matrix: { data, rows: sampleIds.length, cols } };
}

function i64Values(value) {
  const sampleIds = ids(value, 'sample_ids');
  const bytes = sidecar(value, 'i64le_file', sampleIds.length);
  const values = new BigInt64Array(sampleIds.length);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < values.length; i += 1) values[i] = view.getBigInt64(i * 8, true);
  return { sampleIds, values };
}

function runCase(item) {
  const x = f64Rows(item.x);
  const axis = item.axis === undefined ? undefined : f64Values(item.axis, x.matrix.cols);
  const targets = item.targets ? f64Rows(item.targets) : undefined;
  const references = Object.fromEntries(Object.entries(item.references ?? {}).map(([port, value]) => [port, f64Rows(value)]));
  const paired = Object.fromEntries(Object.entries(item.paired ?? {}).map(([port, value]) => [port, i64Values(value)]));
  const host = new chart.N4mWasmProcedureChartController({
    methods, wasmSha256, source: { sourceId: 'x', ...x, axis }, digest: sha256, targets, paired, references,
    referenceProcedures: item.reference_procedures,
  });
  const dsl = JSON.parse(item.dsl_text);
  const chartStep = dsl.steps.find(step => step.kind === 'chart');
  const artifact = JSON.parse(owner(() => dagMl.compile_pipeline_dsl_artifact_json(item.dsl_text)));
  const node = artifact.graph.nodes.find(candidate => candidate.id === chartStep.id);
  if (!node) throw new Error(`the compiled recipe has no chart node ${chartStep.id}`);
  const manifestsJson = JSON.stringify([host.manifest(dagMl, node.ports.inputs)]);
  const trainingIds = ids(item, 'training_sample_ids');
  const planJson = owner(() => dagMl.build_explicit_phase_plan_json(item.dsl_text, item.envelope_text, manifestsJson,
    'REFIT', JSON.stringify(trainingIds)));
  const plan = JSON.parse(planJson);
  const outcome = JSON.parse(owner(() => dagMl.execute_initial_full_refit_with_procedure_references_json(
    planJson, manifestsJson, item.envelope_text, JSON.stringify(trainingIds), item.procedure_references_text,
    item.package_id, `run:${dsl.id}:REFIT:in-process`, String(plan.campaign.root_seed), host.callback)));
  const out = {
    record_json: outcome.procedure_record_json, package_json: outcome.initial_full_refit_package_json,
    controller_manifests_json: manifestsJson, calls: host.calls,
  };
  if (item.reproduce) {
    owner(() => dagMl.validate_initial_full_refit_procedure_record_json(item.reproduce.record_text,
      item.reproduce.package_text, out.record_json));
    out.reproduced = true;
  }
  return out;
}

const cases = {};
for (const item of request.cases ?? []) {
  try {
    cases[item.id] = runCase(item);
  } catch (error) {
    cases[item.id] = { refused: message(error) };
  }
}
fs.writeFileSync(outPath, JSON.stringify({ schema: RESULT_SCHEMA, runtime, cases }, null, 2));
