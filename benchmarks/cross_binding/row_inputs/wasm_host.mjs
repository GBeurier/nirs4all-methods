// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Row inputs and component scores through the JavaScript SDK on WebAssembly: one case
// JSON written by run_row_input_hosts.py is fitted in run() on the fit partition (EPO
// reads the measured D of those rows by sample ID; its fitted projection needs no D for
// new rows), then transform() gives the evaluate rows as they enter the terminal model:
// spectra, or the component scores of an encoder.
//
// usage: node wasm_host.mjs CASE_JSON CORE_INDEX_JS METHODS_INDEX_JS
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { fitRecipe, transformedRows } from '../sdk_pipeline_prediction.mjs';

const [casePath, coreIndex, methodsIndex] = process.argv.slice(2);
const raw = readFileSync(casePath);
const testCase = JSON.parse(raw);
const core = await import(pathToFileURL(coreIndex).href);
const methods = await import(pathToFileURL(methodsIndex).href);
await methods.loadModule();

const { fit, evaluate, steps } = testCase;
const measured = testCase.external_parameter?.fit;
if (measured) steps[0].fit_inputs = { external_parameter: { metadata: 'external_d' } };
const operands = measured && { metadata: {
  external_d: Object.fromEntries(measured.sample_ids.map((id, i) => [id, measured.values[i]])),
} };
const columns = { wavelengths: fit.axis, unit: fit.axis_unit };
const fitted = await fitRecipe(core, methods, steps, fit.x, fit.y.map((row) => row[0]), fit.sample_ids, { ...columns, operands });
const { values, sources: [source] } = await transformedRows(core, fitted, evaluate.x, evaluate.sample_ids, columns);
const output = { name: testCase.output, sample_ids: evaluate.sample_ids, values };
if (testCase.output === 'component_scores') {
  Object.assign(output, { axis: values[0].map((_, i) => i + 1), axis_unit: 'component', axis_provenance: 'One-based component index' });
} else {
  Object.assign(output, { axis: source.coordinates, axis_unit: source.unit });
}
const wasm = readFileSync(new URL('./n4m.wasm', pathToFileURL(methodsIndex)));
process.stdout.write(`${JSON.stringify({
  output,
  case_sha256: createHash('sha256').update(raw).digest('hex'),
  api: 'nirs4all JavaScript SDK run/transform',
  runtime: {
    node: process.version,
    methods_version: methods.version(), methods_revision: methods.gitRevision(),
    methods_abi: methods.abiVersion(),
    methods_wasm_sha256: createHash('sha256').update(wasm).digest('hex'),
  },
})}\n`);
