// Core JS/WASM SDK fold routes: a declared Methods splitter run through Core's own pipeline entry points.
//
// Usage: node core_wasm_folds.mjs REQUEST.json OUT.json
//
// One fresh process runs every request case on the pinned Core, DAG-ML, IO and Methods modules and reports the
// folds the execution itself signed. It compares nothing with an owner run: the Python runner does that with the
// cohort's own comparators (`fold_comparison`, `leakage_audit`).
//   profile "cv"       runBrowserPipeline({pipeline, splitter}): Methods computes the folds, DAG-ML signs them as a
//                      precomputed FoldSet and runs CV, out-of-fold selection and refit; the exported package is
//                      reloaded and replayed (PREDICT, no FIT).
//   profile "holdout"  runBrowserHoldout({pipeline, splitter}): a one-fold split cannot rank candidates, so DAG-ML's
//                      explicit single resampled holdout bank scores ONE fixed candidate on the held-out rows, then
//                      refits on the training rows only; the package is replayed on the held-out rows and must
//                      reproduce the bank's predictions bit for bit (no held-out row reached a FIT).
// A case DAG-ML or Core refuses is reported as `refused` with the owner's words. Nothing falls back to another route.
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
const load = path => import(pathToFileURL(path).href);
const [core, methods, io, dagMl, estimatorAdapter, pipelineStepsAdapter] = await Promise.all(
  [paths.core, join(paths.methods_dist, 'index.js'), paths.io, paths.dag, paths.estimator_adapter, paths.pipeline_steps_adapter].map(load));
await dagMl.default({ module_or_path: readFileSync(join(dirname(paths.dag), 'dag_ml_wasm_bg.wasm')) });
await methods.loadModule();

const coreRoot = join(dirname(paths.core), '..');
const identity = {
  // The same keys the sealed Core WASM replays record, plus the DAG-ML and IO modules this route also loads.
  coreSdkModuleSha256: fileSha(paths.core),
  coreWasmModuleSha256: fileSha(join(coreRoot, 'native', 'nirs4all_core_wasm_native.js')),
  coreWasmSha256: fileSha(join(coreRoot, 'native', 'nirs4all_core_wasm_native_bg.wasm')),
  methodsModuleSha256: fileSha(join(paths.methods_dist, 'index.js')),
  methodsWasmSha256: fileSha(join(paths.methods_dist, 'n4m.wasm')),
  dagWasmSha256: fileSha(join(dirname(paths.dag), 'dag_ml_wasm_bg.wasm')),
  dagControllerSha256: fileSha(paths.pipeline_steps_adapter),
  dagEstimatorControllerSha256: fileSha(paths.estimator_adapter),
  ioModuleSha256: fileSha(paths.io),
  dag_ml_version: dagMl.dag_ml_version(),
  methods_version: methods.version(),
  abi_version: methods.abiVersion(),
  node: process.version,
  sdk_version: JSON.parse(readFileSync(join(coreRoot, 'package.json'), 'utf8')).version,
};

const bits = value => { const view = new DataView(new ArrayBuffer(8)); view.setFloat64(0, value); return view.getBigUint64(0).toString(16); };
const sameIds = (a, b) => a.length === b.length && a.every((id, i) => id === b[i]);
const sameBits = (a, b) => a.length === b.length && a.every((row, i) => row.length === b[i].length && row.every((value, j) => bits(value) === bits(b[i][j])));
// DAG-ML identifiers are at most 128 bytes and embed the run ID: a short, stable tag of the case ID keeps them deterministic.
const tag = id => sha(id).slice(0, 12);
const asRows = values => values.map(value => Array.isArray(value) ? value : [value]);

function dataset(fit, Y, names, partitions) {
  return io.Dataset.fromSources({ spectra: fit.x }, { sampleIds: fit.sample_ids, y: Y, targetNames: names,
    ...(fit.groups && { groups: fit.groups.map(String) }), ...(partitions && { partitions }) });
}

async function runCv(fit, Y, names, recipe) {
  const options = { methods, io, dagMl, estimatorAdapter, ...recipe };
  const started = performance.now();
  const model = await core.runBrowserPipeline(dataset(fit, Y, names).toJSON(), options);
  const elapsed_ms = performance.now() - started;
  const foldSet = model.outcome.effective_plan.fold_set;
  const restored = await core.loadBrowserPipeline(model.export(), options);
  const inference = io.Dataset.fromSources({ spectra: fit.x.slice(0, 3) }, { sampleIds: ['new:0', 'new:1', 'new:2'], targetNames: names,
    partitions: ['predict', 'predict', 'predict'] });
  const replay = await restored.predict(inference.toJSON(), options);
  const reports = model.compare().filter(row => row.metrics?.rmse !== undefined).map(row => ({
    variant_id: row.variant_id, partition: row.partition, fold_id: row.fold_id ?? null, level: row.level ?? null, is_winner: row.isWinner, rmse: row.metrics.rmse }));
  return {
    folds: foldSet.folds.map(fold => ({ train: fold.train_sample_ids, test: fold.validation_sample_ids })),
    elapsed_ms,
    observations: {
      profile: 'cv_refit_replay', split_kind: restored.splitter ? 'precomputed' : 'native', fold_set_id: foldSet.id,
      partition_mode: foldSet.partition_mode ?? 'partition', signed_sample_ids_in_input_order: sameIds(foldSet.sample_ids, fit.sample_ids),
      sample_groups_signed: Object.keys(foldSet.sample_groups ?? {}).length, signed_splitter: restored.splitter,
      refit_artifacts: model.outcome.execution_bundle.refit_artifacts.length, variants: model.outcome.effective_plan.variants.length,
      replay_phase_predict_only: replay.lineage.every(row => row.phase === 'PREDICT'),
      replay_shape: [replay.outputs[0].predictions[0].values.length, replay.outputs[0].predictions[0].values[0].length],
    },
    held_out: { selection_metric: 'rmse', reports },
  };
}

async function runHoldout(item, fit, Y, names, recipe) {
  const options = { methods, io, dagMl, estimatorAdapter, pipelineStepsAdapter, ...recipe };
  const started = performance.now();
  const model = await core.runBrowserHoldout(dataset(fit, Y, names).toJSON(), options);
  const elapsed_ms = performance.now() - started;
  const bank = model.bank, variant = bank.variants[0], winner = bank.selected, foldSet = model.foldSet;
  const train = winner.training_sample_ids, test = winner.validation_sample_ids;
  const pkg = JSON.parse(model.packageJson), row = Object.fromEntries(fit.sample_ids.map((id, i) => [id, i]));
  const inference = io.Dataset.fromSources({ spectra: test.map(id => fit.x[row[id]]) }, { sampleIds: test, targetNames: names, partitions: test.map(() => 'predict') });
  const replay = await model.predict(inference.toJSON(), { ...options, runId: `run:cwf:hp:${tag(item.id)}` });
  const replayed = replay.replay_outcome.outputs[0].prediction;
  const prediction = variant.validation_predictions, truth = variant.validation_targets;
  const byId = (block, id) => block.values[block.sample_ids.indexOf(id)];
  const trainSet = new Set(train);
  // The targets the bank scored against must be the dataset's own targets of the held-out rows.
  const truthIds = truth.unit_ids.map(unit => { if (unit.level !== 'sample') throw new Error('non-sample target unit'); return unit.id; });
  const truthExact = sameIds([...truthIds].sort(), [...test].sort()) && truthIds.every((id, i) =>
    asRows([truth.values[i]])[0].every((value, j) => bits(value) === bits(Y[row[id]][j])));
  // RMSE per target column, recomputed from the dataset in DAG's prediction order; the pooled value is the native mean.
  const perColumn = names.map((_, j) => Math.sqrt(prediction.sample_ids.reduce((acc, id, i) => acc + (prediction.values[i][j] - Y[row[id]][j]) ** 2, 0) / prediction.sample_ids.length));
  const recomputed = names.length === 1 ? perColumn[0] : perColumn.reduce((a, b) => a + b, 0) / perColumn.length;
  const reports = names.length === 1 ? [variant.report] : variant.target_reports;
  const perTargetExact = reports.length === names.length && reports.every((report, j) =>
    JSON.stringify(report.target_names) === JSON.stringify([names[j]]) && report.target_width === 1 && bits(report.metrics.rmse) === bits(perColumn[j]));
  return {
    folds: [{ train, test }],
    elapsed_ms,
    observations: {
      profile: 'holdout_refit_replay', split_kind: 'precomputed', fold_set_id: foldSet.id, partition_mode: foldSet.partition_mode ?? 'partition',
      bank_status: bank.status, bank_profile: bank.profile, candidates: bank.variants.length, decision: bank.decision,
      report_profile: model.config.report_profile, target_names: model.config.target_names, scalar_report_present: variant.report !== null && variant.report !== undefined,
      fold_set_matches_bank: sameIds(foldSet.folds[0].train_sample_ids, train) && sameIds(foldSet.folds[0].validation_sample_ids, test),
      bank_validation_ids_in_fold_order: sameIds(prediction.sample_ids, test), prediction_target_names: prediction.target_names,
      validation_targets_equal_dataset: truthExact, rmse_native_bits_equal_recomputed: bits(variant.selection_report.metrics.rmse) === bits(recomputed),
      per_target_reports_exact: perTargetExact,
      refit_training_ids_equal_fold_train: sameIds(pkg.training_sample_ids, train),
      refit_contains_held_out_rows: pkg.training_sample_ids.some(id => !trainSet.has(id)) || test.some(id => pkg.training_sample_ids.includes(id)),
      replay_phase_predict_only: replay.node_results.every(result => result.lineage.phase === 'PREDICT'),
      replay_equals_bank_validation_bitwise: JSON.stringify(replayed.target_names) === JSON.stringify(names)
        && sameIds([...replayed.sample_ids].sort(), [...prediction.sample_ids].sort())
        && test.every(id => byId(replayed, id).every((value, j) => bits(value) === bits(byId(prediction, id)[j]))),
      package_id: pkg.package_id,
    },
    held_out: {
      selection_metric: 'rmse', rmse_native: variant.selection_report.metrics.rmse, rmse_recomputed_from_dataset_targets: recomputed,
      target_names: names, rmse_per_target_recomputed: perColumn,
      target_reports: reports.map(report => ({ target_names: report.target_names, metric_profile: report.metric_profile, rmse: report.metrics.rmse })),
      predictions: { sample_ids: prediction.sample_ids, target_names: prediction.target_names, values: asRows(prediction.values) },
    },
  };
}

const results = [];
for (const item of request.cases) {
  const fit = item.dataset.fit, Y = asRows(fit.y), names = Y[0].map((_, j) => `target_${j}`);
  const entry = { id: item.id, profile: item.profile };
  try {
    if (item.profile !== 'cv' && item.profile !== 'holdout') throw new Error(`Unknown profile ${item.profile}`);
    const cv = item.profile === 'cv';
    const recipePath = join(dirname(requestPath), `fold-${tag(item.id)}.pipeline.json`);
    writeFileSync(recipePath, JSON.stringify({
      pipeline: pipelines[item.profile], splitter: item.splitter, seed,
      runId: `run:cwf:${cv ? 'cv' : 'ho'}:${tag(item.id)}`,
    }));
    const recipeText = readFileSync(recipePath, 'utf8');
    const recipe = JSON.parse(recipeText);
    const result = await (cv ? runCv(fit, Y, names, recipe) : runHoldout(item, fit, Y, names, recipe));
    Object.assign(entry, { status: 'ok', sdk_execution: {
      entry_point: cv ? 'nirs4all.runBrowserPipeline' : 'nirs4all.runBrowserHoldout',
      recipe_format: 'json', recipe: recipeText, recipe_sha256: sha(recipeText),
    }}, result);
  } catch (error) { Object.assign(entry, { status: 'refused', reason: String(error?.message ?? error) }); }
  results.push(entry);
  console.log(item.id, item.profile, entry.status, entry.reason ?? '');
}
writeFileSync(outPath, JSON.stringify({ schema: 'n4m.core-wasm-folds-result.v1', runtime: identity, cases: results }));
