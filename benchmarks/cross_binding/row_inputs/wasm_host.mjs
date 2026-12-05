// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Row inputs and component scores through the Core WASM SDK: one case JSON
// written by run_row_input_hosts.py is fitted with N4mRolePipeline.fitSpectra
// on the fit partition (EPO receives its measured D as rowInputs.externalParameter,
// keyed by sample ID), then the evaluate partition is transformed:
// transformSpectra (spectra) or componentScores (component_scores).
//
// usage: node wasm_host.mjs CASE_JSON CORE_INDEX_JS METHODS_INDEX_JS
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const [casePath, coreIndex, methodsIndex] = process.argv.slice(2);
const raw = readFileSync(casePath);
const testCase = JSON.parse(raw);
const { N4mRolePipeline } = await import(pathToFileURL(coreIndex).href);
const methods = await import(pathToFileURL(methodsIndex).href);
await methods.loadModule();

const d = testCase.external_parameter;
function spectra(part) {
  const rows = testCase[part];
  const out = { sampleIds: rows.sample_ids, X: rows.x, axis: rows.axis, axisUnit: rows.axis_unit };
  if (d) out.rowInputs = { externalParameter: { sampleIds: d[part].sample_ids, values: d[part].values } };
  return out;
}
const fit = { ...spectra('fit'), y: testCase.fit.y.map((row) => row[0]) };
const fitted = await N4mRolePipeline.fitSpectra(
  { pipeline: testCase.steps }, fit, { methods, output: testCase.output });
try {
  const evaluate = spectra('evaluate');
  let output;
  if (testCase.output === 'component_scores') {
    const scores = fitted.componentScores(evaluate);
    output = { name: scores.name, sample_ids: scores.sampleIds, values: rows(scores.values, scores.cols),
               axis: Array.from(scores.axis), axis_unit: scores.axisUnit, axis_provenance: scores.axisProvenance };
  } else {
    const t = fitted.transformSpectra(evaluate);
    output = { name: 'spectra', sample_ids: t.sampleIds, values: rows(t.X, t.cols),
               axis: Array.from(t.axis), axis_unit: t.axisUnit };
  }
  const wasm = readFileSync(new URL('./n4m.wasm', pathToFileURL(methodsIndex)));
  process.stdout.write(`${JSON.stringify({
    output,
    case_sha256: createHash('sha256').update(raw).digest('hex'),
    api: 'nirs4all-core WASM N4mRolePipeline.fitSpectra(rowInputs)/'
      + (testCase.output === 'component_scores' ? 'componentScores' : 'transformSpectra(rowInputs)'),
    runtime: {
      node: process.version,
      methods_version: methods.version(), methods_revision: methods.gitRevision(),
      methods_abi: methods.abiVersion(),
      methods_wasm_sha256: createHash('sha256').update(wasm).digest('hex'),
    },
  })}\n`);
} finally {
  fitted.dispose();
}

function rows(values, cols) {
  const out = [];
  for (let i = 0; i < values.length; i += cols) out.push(Array.from(values.subarray(i, i + cols)));
  return out;
}
