// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Calibration retention through the JavaScript SDK on WebAssembly: one case JSON written
// by run_retention_hosts.py runs in run() on the fit partition. The result is the keep
// mask that the fitted filter reports for its rows, by sample ID.
//
// usage: node wasm_host.mjs CASE_JSON CORE_INDEX_JS METHODS_INDEX_JS
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const [casePath, coreIndex, methodsIndex] = process.argv.slice(2);
const raw = readFileSync(casePath);
const testCase = JSON.parse(raw);
const core = await import(pathToFileURL(coreIndex).href);
const methods = await import(pathToFileURL(methodsIndex).href);
await methods.loadModule();

const fit = testCase.fit;
if (fit.y.some((row) => row.length !== 1)) throw new Error('one target per row is expected');
const recipePath = `${casePath}.pipeline.json`;
const [step] = testCase.steps;
writeFileSync(recipePath, JSON.stringify({
  steps: [{ method_id: step.class.replace(/^n4m:/, ''), role: 'sample_filter', params: step.params }], candidates: [{}],
}));
const recipe = readFileSync(recipePath);
const started = performance.now();
core.use_wasm({ methods });
// JSON has no NaN: null is a missing value.
const model = await core.run(JSON.parse(recipe), await core.dataset(fit.x, fit.y.map((row) => row[0]), { sample_ids: fit.sample_ids }));
const { mask } = model.blocks.at(-1);
const kept = new Map(mask.sample_ids.map((id, i) => [id, mask.keep[i]]));
const keep = fit.sample_ids.map((id) => kept.get(id));
const elapsed_ms = performance.now() - started;
const wasm = readFileSync(new URL('./n4m.wasm', pathToFileURL(methodsIndex)));
process.stdout.write(`${JSON.stringify({
  output: {
    name: 'calibration-keep-mask', input_partition: 'fit',
    sample_ids: fit.sample_ids, values: keep, retained_ids: fit.sample_ids.filter((id) => kept.get(id)),
  },
  case_sha256: createHash('sha256').update(raw).digest('hex'),
  api: 'nirs4all JavaScript SDK run',
  runtime: {
    node: process.version,
    methods_version: methods.version(), methods_revision: methods.gitRevision(),
    methods_abi: methods.abiVersion(),
    methods_wasm_sha256: createHash('sha256').update(wasm).digest('hex'),
    elapsed_ms, sdk_recipe_sha256: createHash('sha256').update(recipe).digest('hex'),
  },
})}\n`);
