// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const [mode, request, response, methodsRoot, sdkEntry] = process.argv.slice(2);
const digest = value => createHash('sha256').update(value).digest('hex');
const methods = await import(pathToFileURL(join(methodsRoot, 'index.js')));
await methods.loadModule();
const core = mode === 'sdk' ? await import(pathToFileURL(sdkEntry)) : null;

function matrix({ path, rows, cols, sha256 }) {
  const bytes = readFileSync(path);
  if (bytes.length !== rows * cols * 8 || digest(bytes) !== sha256) {
    throw new Error('Named fit operand differs from the fixture');
  }
  const data = Float64Array.from({ length: rows * cols }, (_, i) => bytes.readDoubleLE(i * 8));
  return { data, rows, cols };
}

const rows = [];
for (const job of JSON.parse(readFileSync(request))) {
  let pipeline;
  try {
    const x = matrix(job.x);
    const y = matrix(job.y);
    const query = matrix(job.query);
    const named = job.named;
    const fitInputs = {};
    if (named.sample_weight) fitInputs.sampleWeight = matrix(named.sample_weight).data;
    if (named.X_target) fitInputs.XTarget = matrix(named.X_target);
    const started = performance.now();
    let output, recipeSha;
    if (core) {
      const source = readFileSync(job.recipe);
      pipeline = await core.N4mRolePipeline.fit(JSON.parse(source), {
        X: x.data, rows: x.rows, cols: x.cols, y, fitInputs,
      }, { methods });
      output = pipeline.predict({ X: query.data, rows: query.rows, cols: query.cols });
      recipeSha = digest(source);
    } else {
      pipeline = methods.RolePipeline.fromSteps([[job.method, job.params]]);
      pipeline.fit(x, y, fitInputs);
      output = pipeline.predict(query);
    }
    const elapsed = performance.now() - started;
    const values = Array.from({ length: output.rows }, (_, i) =>
      Array.from(output.data.slice(i * output.cols, (i + 1) * output.cols)));
    rows.push({
      id: job.id, status: 'ok', fit_ids: job.fit_ids, query_ids: job.query_ids,
      values, elapsed_ms: elapsed, recipe_sha256: recipeSha,
    });
  } catch (error) {
    rows.push({ id: job.id, status: 'error', reason: String(error.message) });
  } finally {
    pipeline?.dispose();
  }
}
writeFileSync(response, JSON.stringify({
  rows, wasm_sha256: digest(readFileSync(join(methodsRoot, 'n4m.wasm'))),
}));
