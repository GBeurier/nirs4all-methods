// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Calibration retention through the Core WASM SDK: one case JSON written by
// run_retention_hosts.py is fitted with N4mRolePipeline.fitSpectra on the fit
// partition, and the result is Core's typed calibration-keep-mask (the
// Methods ABI 2.27 fit keep mask of that fit, mapped to the fit sample IDs).
//
// usage: node wasm_host.mjs CASE_JSON CORE_INDEX_JS METHODS_INDEX_JS
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const [casePath, coreIndex, methodsIndex] = process.argv.slice(2);
const raw = readFileSync(casePath);
const testCase = JSON.parse(raw);
const { N4mRolePipeline } = await import(pathToFileURL(coreIndex).href);
const methods = await import(pathToFileURL(methodsIndex).href);
await methods.loadModule();

const fit = testCase.fit;
const width = fit.x[0].length;
// JSON has no NaN: null is a missing value. Filters take no axis fit input,
// so the column index is the axis, in the unit "index".
const spectra = {
  sampleIds: fit.sample_ids,
  X: fit.x.map((row) => row.map((v) => (v === null ? Number.NaN : v))),
  axis: Array.from({ length: width }, (_, i) => i),
  axisUnit: 'index',
  y: fit.y.map((row) => row[0]),
};
if (fit.y.some((row) => row.length !== 1)) throw new Error('one target per row is expected');
const recipePath = `${casePath}.pipeline.json`;
writeFileSync(recipePath, JSON.stringify({ pipeline: testCase.steps }));
const recipe = readFileSync(recipePath);
const started = performance.now();
const fitted = await N4mRolePipeline.fitSpectra(JSON.parse(recipe), spectra, { methods });
try {
  const result = fitted.calibrationRetention();
  const elapsed_ms = performance.now() - started;
  const wasm = readFileSync(new URL('./n4m.wasm', pathToFileURL(methodsIndex)));
  process.stdout.write(`${JSON.stringify({
    output: {
      name: result.name, input_partition: result.inputPartition,
      sample_ids: result.sampleIds, values: result.values, retained_ids: result.retainedIds,
    },
    case_sha256: createHash('sha256').update(raw).digest('hex'),
    api: 'nirs4all-core WASM N4mRolePipeline.fitSpectra/calibrationRetention',
    runtime: {
      node: process.version,
      methods_version: methods.version(), methods_revision: methods.gitRevision(),
      methods_abi: methods.abiVersion(),
      methods_wasm_sha256: createHash('sha256').update(wasm).digest('hex'),
      elapsed_ms, sdk_recipe_sha256: createHash('sha256').update(recipe).digest('hex'),
    },
  })}\n`);
} finally {
  fitted.dispose();
}
