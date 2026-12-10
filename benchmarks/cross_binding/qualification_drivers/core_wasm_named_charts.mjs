// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const [coreRoot, requestPath, responsePath] = process.argv.slice(2);
const core = await import(pathToFileURL(join(coreRoot, 'src/index.js')));
const methods = await core.loadMethodsWasm();
const digest = value => createHash('sha256').update(value).digest('hex');
const requests = JSON.parse(readFileSync(requestPath));
const wasmSha256 = digest(readFileSync(join(coreRoot, 'node_modules/@nirs4all/methods/dist/n4m.wasm')));
if (requests.runtime.expect.library_sha256 !== wasmSha256) {
  throw new Error('The Methods WASM binary differs from the requested runtime');
}

function bytes(item, file, size) {
  const contents = readFileSync(item[file]);
  if (contents.length !== size * 8 || digest(contents) !== item.sha256) {
    throw new Error('Chart source bytes differ from the declared fixture');
  }
  return contents;
}

function float64(item, count) {
  const contents = bytes(item, 'f64le_file', count);
  return Float64Array.from({ length: count }, (_, i) => contents.readDoubleLE(i * 8));
}

function rows(item) {
  const { sample_ids: sampleIds, cols } = item;
  const data = float64(item, sampleIds.length * cols);
  return { sampleIds, matrix: { data, rows: sampleIds.length, cols } };
}

const cases = {};
for (const item of requests.cases) {
  let started;
  try {
    const raw = rows(item.x);
    const paired = Object.fromEntries(Object.entries(item.paired).map(([port, values]) => {
      const sampleIds = values.sample_ids;
      const binary = bytes(values, 'i64le_file', sampleIds.length);
      return [port, { sampleIds, values: BigInt64Array.from(sampleIds, (_, i) => binary.readBigInt64LE(i * 8)) }];
    }));
    const references = Object.fromEntries(
      Object.entries(item.references ?? {}).map(([port, source]) => [port, rows(source)]));
    const source = {
      sampleIds: raw.sampleIds, X: raw.matrix.data, cols: raw.matrix.cols,
      axis: item.axis === undefined ? undefined : float64(item.axis, raw.matrix.cols),
      roles: { paired, references, referenceProcedures: item.reference_procedures,
        targets: item.targets === undefined ? undefined : rows(item.targets) },
    };
    const recipe = {
      dsl: item.dsl_text, trainingEnvelope: item.envelope_text,
      trainingSampleIds: item.training_sample_ids, packageId: item.package_id,
      procedureReferences: item.procedure_references_text,
    };
    started = performance.now();
    const run = await core.runProcedureCharts(recipe, source, { methods, methodsWasmSha256: wasmSha256 });
    const elapsed_ms = performance.now() - started;
    cases[item.id] = {
      record_json: run.recordJson, package_json: run.packageJson,
      recipe_sha256: digest(run.dslJson), calls: run.calls, elapsed_ms,
    };
  } catch (error) {
    cases[item.id] = {
      refused: error.message,
      ...(started === undefined ? {} : {
        elapsed_ms: performance.now() - started, recipe_sha256: digest(item.dsl_text),
      }),
    };
  }
}
writeFileSync(responsePath, JSON.stringify({
  runtime: { library_sha256: wasmSha256, revision: methods.gitRevision() }, cases,
}));
