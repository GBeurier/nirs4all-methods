// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Core JS/WASM SDK fold routes: a declared Methods splitter in a pipeline that `run` of the JavaScript SDK trains.
//
// Usage: node core_wasm_folds.mjs REQUEST.json OUT.json
//
// One fresh process runs every request case on the pinned Core and Methods modules and reports the folds of the run.
// It compares nothing with an owner run: the Python runner does that with the cohort's own comparators
// (`fold_comparison`, `leakage_audit`). Profile "cv" ranks its candidates on the folds. Profile "holdout" has one
// fold and one candidate. Both refit on all the rows, and the exported model must predict as the live one.
// A case that Core refuses is reported as `refused` with its own words. Nothing falls back to another route.
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { pathToFileURL } from 'node:url';

const [requestPath, outPath] = process.argv.slice(2);
if (!outPath) { console.error('usage: node core_wasm_folds.mjs REQUEST.json OUT.json'); process.exit(2); }
const request = JSON.parse(readFileSync(requestPath, 'utf8'));
if (request.schema !== 'n4m.core-wasm-folds-request.v1') throw new Error(`Unsupported request schema ${request.schema}`);
const { runtime: paths, pipelines, seed } = request;
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const fileSha = path => sha(readFileSync(path));
const [core, methods] = await Promise.all(
  [paths.core, join(paths.methods_dist, 'index.js')].map(path => import(pathToFileURL(path).href)));
await methods.loadModule();
core.use_wasm({ methods });

const coreRoot = join(dirname(paths.core), '..');
const identity = {
  // The same keys the sealed Core WASM replays record.
  coreSdkModuleSha256: fileSha(paths.core),
  coreWasmModuleSha256: fileSha(join(coreRoot, 'native', 'nirs4all_core_wasm_native.js')),
  coreWasmSha256: fileSha(join(coreRoot, 'native', 'nirs4all_core_wasm_native_bg.wasm')),
  methodsModuleSha256: fileSha(join(paths.methods_dist, 'index.js')),
  methodsWasmSha256: fileSha(join(paths.methods_dist, 'n4m.wasm')),
  methods_version: methods.version(),
  abi_version: methods.abiVersion(),
  node: process.version,
  sdk_version: JSON.parse(readFileSync(join(coreRoot, 'package.json'), 'utf8')).version,
};

async function measure(fit, recipe) {
  const targets = fit.y.map(value => (Array.isArray(value) && value.length === 1 ? value[0] : value));
  const data = await core.dataset(fit.x, targets, {
    sample_ids: fit.sample_ids, ...(fit.groups && { groups: fit.groups.map(String) }),
  });
  const started = performance.now();
  const model = await core.run(recipe, data, { random_state: seed });
  const elapsed_ms = performance.now() - started;
  const { fold_set: foldSet, variants } = model.outcome.effective_plan;
  const query = { X: fit.x.slice(0, 3), sample_ids: ['new:0', 'new:1', 'new:2'] };
  const live = await core.predict(model, query);
  const replayed = await core.predict(await core.load_model(await core.export(model)), query);
  if (JSON.stringify(replayed.y_pred) !== JSON.stringify(live.y_pred)) throw new Error('The exported model predicts other values');
  const rows = await core.results(model, 'query');
  return {
    folds: foldSet.folds.map(fold => ({ train: fold.train_sample_ids, test: fold.validation_sample_ids })),
    elapsed_ms,
    observations: {
      split_kind: 'native', fold_set_id: foldSet.id, partition_mode: foldSet.partition_mode ?? 'partition',
      variants: variants.length,
      replay_shape: Array.isArray(replayed.y_pred[0]) ? [replayed.y_pred.length, replayed.y_pred[0].length] : [replayed.y_pred.length],
    },
    held_out: { selection_metric: 'rmse', reports: rows.map(row => ({
      variant_id: row.variant_id, partition: row.partition, fold_id: row.fold_id, rmse: row.scores[row.partition].rmse })) },
  };
}

const results = [];
for (const item of request.cases) {
  const entry = { id: item.id, profile: item.profile };
  try {
    const { method_id, params } = item.splitter;
    const recipeText = JSON.stringify({ pipeline: [{ split: { class: `n4m:${method_id}`, params } }, ...pipelines[item.profile]] });
    writeFileSync(join(dirname(requestPath), `fold-${sha(item.id).slice(0, 12)}.pipeline.json`), recipeText);
    const result = await measure(item.dataset.fit, JSON.parse(recipeText));
    Object.assign(entry, { status: 'ok', sdk_execution: {
      entry_point: 'nirs4all.run', recipe_format: 'json', recipe: recipeText, recipe_sha256: sha(recipeText),
    } }, result);
  } catch (error) { Object.assign(entry, { status: 'refused', reason: String(error?.message ?? error) }); }
  results.push(entry);
  console.log(item.id, item.profile, entry.status, entry.reason ?? '');
}
writeFileSync(outPath, JSON.stringify({ schema: 'n4m.core-wasm-folds-result.v1', runtime: identity, cases: results }));
