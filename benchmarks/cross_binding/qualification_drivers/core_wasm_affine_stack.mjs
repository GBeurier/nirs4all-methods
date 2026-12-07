// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Run affine stack compression and held-out prediction in a Core WASM pipeline.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync, mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const [coreRoot, methodsDist, chartPath, cohort, mode] = process.argv.slice(2);
assert.ok(coreRoot && methodsDist && chartPath && cohort && ['run', 'replay', 'direct'].includes(mode),
  'Usage: node core_wasm_affine_stack.mjs CORE_ROOT METHODS_DIST DAG_CHART WORKLOAD run|replay|direct');

const core = await import(pathToFileURL(join(coreRoot, 'src/index.js')));
const methods = await import(pathToFileURL(join(methodsDist, 'index.js')));
const chart = await import(pathToFileURL(chartPath));
await methods.loadModule();

const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const moduleIdentity = createHash('sha256');
for (const path of [new URL(import.meta.url), chartPath,
  ...readdirSync(methodsDist).sort().filter(name => name.endsWith('.js')).map(name => join(methodsDist, name))]) {
  moduleIdentity.update(sha256(readFileSync(path)));
}
const hostModuleSha256 = moduleIdentity.digest('hex');
const methodsWasmSha256 = sha256(readFileSync(join(methodsDist, 'n4m.wasm')));
const controllerId = 'controller:methods.wasm.affine-stack';
const operator = 'n4m:qualification.affine_stack_predict';
const field = (name, { data, rows, cols }) => ({
  name, kind: 'double_matrix', rows, cols,
  values: Array.from({ length: rows }, (_, row) => Array.from(data.subarray(row * cols, (row + 1) * cols))),
});

function predict(params, query) {
  const { base_coefficients: base, meta_weights, source_training_samples, ...compression } = params;
  const procedure = new methods.LinearStackCompress({ ...compression, meta_weights: meta_weights.flat() });
  const { coefficients, intercept } = procedure.run({ data: Float64Array.from(base.flat()),
    rows: base.length, cols: base[0].length });
  const context = methods.Context.create();
  let model;
  try {
    model = methods.NativeModel.fromLinearPredictor(context, coefficients, intercept.data, source_training_samples);
    return [field('prediction', model.predict(query)), field('coefficients', coefficients), field('intercept', intercept)];
  } finally {
    model?.destroy();
    context.destroy();
  }
}

const hostProcedures = { sha256: hostModuleSha256, run: { [operator]: predict } };
const chartAdapter = { N4mWasmProcedureChartController: class extends chart.N4mWasmProcedureChartController {
  constructor(options) { super({ ...options, controllerId, hostProcedures }); }
} };
const options = { chartAdapter, methods, methodsWasmSha256 };
const jobs = JSON.parse(readFileSync(join(cohort, 'workload.json')));
const results = [];
const archives = join(cohort, 'wasm');
if (mode !== 'direct') mkdirSync(archives, { recursive: true });
for (const job of jobs) {
  assert.equal(methods.gitRevision(), job.revision);
  assert.equal(methods.version(), job.version);
  assert.equal(methodsWasmSha256, job.methodsWasmSha256);
  const bytes = readFileSync(join(cohort, job.input));
  assert.equal(sha256(bytes), job.query.fingerprint);
  assert.equal(bytes.byteLength, job.ids.length * job.width * 8);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const X = Float64Array.from({ length: bytes.byteLength / 8 }, (_, i) => view.getFloat64(i * 8, true));
  if (mode === 'direct') {
    const [terminal] = JSON.parse(job.dsl).steps[0].terminal_procedures;
    assert.equal(terminal.operator, operator);
    results.push({ id: job.id, outputs: predict(terminal.params, { data: X, rows: job.ids.length, cols: job.width }),
      input_sha256: job.query.fingerprint, methodsWasmSha256, node: process.version });
    continue;
  }
  const source = { X, cols: job.width, sampleIds: job.ids };
  const path = join(archives, job.id + '.n4a');
  let fresh;
  if (mode === 'run') {
    fresh = await core.runProcedureCharts({ dsl: job.dsl, trainingEnvelope: job.envelope,
      trainingSampleIds: job.ids, packageId: 'package:n4m.affine-stack.' + job.id }, source, options);
    assert.deepEqual(JSON.parse(fresh.packageJson).artifacts, []);
    const sealed = await core.sealProcedureChartResults(fresh, { inputs: [
      { id: 'dataset', identity: job.dataset }, { id: 'procedure-x', identity: job.query },
    ] }, options);
    writeFileSync(path, sealed.archiveBytes);
  } else {
    ({ fresh } = await core.reproduceProcedureChartResults(readFileSync(path), source, options));
  }
  const record = JSON.parse(fresh.recordJson);
  const [output] = record.procedure_results;
  assert.equal(output.operator, operator);
  assert.deepEqual(output.sample_ids, job.ids);
  assert.deepEqual(record.input_data_identities.map(x => x.data_content_fingerprint), [job.dataset.fingerprint]);
  results.push({ id: job.id, outputs: output.outputs, controllerVersion: fresh.runtime.controller_version,
    hostModuleSha256, methodsWasmSha256, archiveSha256: sha256(readFileSync(path)) });
  console.log(job.id + ': ' + mode + ' passed');
}
writeFileSync(join(cohort, 'wasm-' + mode + '.json'), JSON.stringify(results, null, 2));
