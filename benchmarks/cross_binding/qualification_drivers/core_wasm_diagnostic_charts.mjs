// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Run specialized Methods diagnostics through the Core SDK, then reproduce sealed charts in a new process.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const [coreRoot, cohort, mode, chartPath] = process.argv.slice(2);
if (!coreRoot || !cohort || !chartPath || !['run', 'replay', 'direct'].includes(mode)) {
  throw new Error('Usage: node core_wasm_diagnostic_charts.mjs CORE_ROOT EVIDENCE_DIR run|replay|direct DAG_CHART');
}
const chart = await import(pathToFileURL(chartPath));
const methodsDist = join(coreRoot, 'node_modules/@nirs4all/methods/dist');
const core = mode === 'direct' ? null : await import(pathToFileURL(join(coreRoot, 'src/index.js')));
const methods = core ? await core.load_methods_wasm() : await import(pathToFileURL(join(methodsDist, 'index.js')));
if (!core) await methods.loadModule();
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const jobs = JSON.parse(readFileSync(join(cohort, 'initial-workload.json')));
const attestation = createHash('sha256').update(readFileSync(fileURLToPath(import.meta.url))).update(readFileSync(chartPath));
if (jobs.some(job => job.method === 'diagnostics.explain.model_agnostic')) {
  for (const file of ['explain.js', 'estimatorRoles.js', 'estimatorRolesGenerated.js']) {
    attestation.update(readFileSync(join(methodsDist, file)));
  }
}
if (jobs.some(job => ['model_selection.fanova', 'model_selection.mixed_effects'].includes(job.method))) {
  attestation.update(readFileSync(join(methodsDist, 'componentAnalysis.js')));
}
const digest = attestation.digest('hex');
const f64 = values => Float64Array.from(values, value => value === null ? NaN : Number(value));
const matrix = (data, cols) => ({ data, rows: data.length / cols, cols });
const ints = (name, values) => ({ name, kind: 'int64_vector', values: Array.from(values, n => BigInt(n)) });
const field = (name, { data, rows, cols }) => ({
  name, kind: 'double_matrix', rows, cols,
  values: Array.from({ length: rows }, (_, row) => Array.from(data.slice(row * cols, (row + 1) * cols))),
});
const vector = (name, values) => field(name, matrix(values, values.length));
const scalar = (name, value) => ({ name, kind: 'scalar', value });

function multiblock(p, x) {
  const Model = methods.methodClass(p.entry);
  const { entry, operation, blocks, fit_x, fit_y, target_cols, ...parameters } = p;
  const model = new Model(parameters);
  try {
    model.fit(fit_x ? matrix(f64(fit_x), x.cols) : x,
      fit_y ? matrix(f64(fit_y), target_cols) : undefined, { blocks });
    switch (operation) {
      case 'block_reconstruction_0': return [field('block_reconstruction', model.fitResult().block_reconstruction_0)];
      case 'calibration_fitted': return [field('calibration_fitted_values', model.fitResult().predictions)];
      case 'heldout_predict': return [field('heldout_response_values', model.predict(x))];
      default: throw new Error(`Unknown multiblock observation ${operation}`);
    }
  } finally {
    model.dispose();
  }
}

function affine(params, query) {
  const { entry, base_coefficients: base, meta_weights, source_training_samples, ...compression } = params;
  const procedure = new methods.LinearStackCompress({ ...compression, meta_weights: meta_weights.flat() });
  const { coefficients, intercept } = procedure.run(matrix(f64(base.flat()), base[0].length));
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

const operations = {
  fanova: (p, x) => {
    const r = methods.fanova(x, matrix(f64(p.fit_y), 1), Uint32Array.from(p.types), matrix(f64(p.domain), 2), {
      seed: p.seed, n_trees: p.num_trees, min_samples_leaf: p.min_samples_leaf, max_depth: p.max_depth,
      X_valid: matrix(f64(p.validation_x), x.cols), y_valid: matrix(f64(p.validation_y), 1),
    });
    assert.equal(r.state, 'ready', r.reason);
    return [vector('main_fractions', r.feature_importance.map(effect => effect.fraction)),
      vector('pair_fractions', r.interactions.map(effect => effect.fraction)),
      ints('informative_trees', [r.diagnostics.informative_trees]), scalar('total_variance', r.diagnostics.mean_tree_variance),
      scalar('remaining_fraction', r.diagnostics.remainder_fraction), scalar('validation_rmse', r.diagnostics.validation_rmse)];
  },
  mixed: (p, x) => {
    const groups = matrix(BigInt64Array.from(p.group_matrix, BigInt), p.group_cols);
    const r = methods.mixedEffects(x, matrix(f64(p.fit_y), 1), groups, {
      reml: Boolean(p.reml), max_evaluations: p.max_evaluations, tolerance: p.tolerance,
    });
    assert.equal(r.state, 'ready', r.reason);
    return [vector('beta', r.beta), vector('variances', r.variances), field('covariance', matrix(r.covariance.flat(), x.cols)),
      vector('standard_errors', r.standard_errors), scalar('log_likelihood', r.diagnostics.log_likelihood)];
  },
  'models.multiblock.on_pls': multiblock,
  'models.multiblock.so_pls': multiblock,
  'aom_pop.linear_stack_compress': affine,
  'models.heads.pls_cox': (p, x) => {
    const model = new methods.PLSCox({ n_components: p.n_components, max_iter: p.max_iter, tol: p.tol });
    try {
      model.fit(matrix(f64(p.fit_x), x.cols), matrix(f64(p.fit_y), 2));
      return [vector('linear_risk', model.predict(x).data)];
    } finally {
      model.dispose();
    }
  },
  pca_resolved: (p, x) => {
    const r = methods.preflightPca(x, p.components);
    return [field('scores', r.scores), field('loadings', r.loadings), vector('eigenvalues', r.eigenvalues),
      vector('moments', r.fullMoments), { name: 'resolution', kind: 'scalar', value: r.resolution },
      ints('unresolved', r.unresolved)];
  },
  repeatability: (p, x) => {
    const r = methods.preflightRepeatability(x, p.groups, Uint8Array.from(p.valid));
    return [vector('sd', r.pooledSd), vector('icc', r.icc), ints('counts', r.nCompleteGroups),
      ints('band_status', r.bandStatus)];
  },
  summary: (p, x) => [vector('summary', methods.preflightSummary(x.data, Uint8Array.from(p.valid)))],
  neighbors_and_contrast: (p, x) => {
    const r = methods.preflightNearestNeighbors(x, x, p.neighbors, p.groups, p.groups);
    const c = methods.preflightLocalContrast(f64(p.targets), r.indices, p.neighbors, Boolean(p.categorical), p.groups);
    return [ints('indices', r.indices), field('distances', matrix(r.distances, p.neighbors)),
      vector('contrast', [c.contrast, c.fractionRowsWithNeighbors, c.observedSameClassFraction, c.expectedSameClassFraction])];
  },
  noise_proxy: (p, x) => {
    const r = methods.preflightNoiseProxy(x, p.width, p.degree, Uint8Array.from(p.valid));
    return [vector('noise', r.bandNoise), ints('counts', r.bandCounts), vector('pooled', [r.pooled, r.gain])];
  },
  grouped_snv: (p, x) => {
    const r = methods.preflightSnv(x, p.groups, p.n_groups);
    return [field('normalized', r.matrix), vector('rounding', r.errorBounds)];
  },
  tolerance_pairs: (p, x) => {
    const r = methods.preflightPairsWithinTolerance(x, p.tolerance, x.rows * p.r_groups.length,
      matrix(f64(p.reference), p.reference_cols), p.q_groups, p.r_groups);
    return [ints('indices', r.pairs), vector('distances', r.distances), ints('counts', [r.totalPairs, r.candidatePairs]),
      ints('query_flags', r.queryFlags), ints('reference_flags', r.referenceFlags)];
  },
  factor_association: (p, x) => {
    const r = methods.preflightFactorAssociation(p.groups, x.data, Boolean(p.categorical), p.permutations, p.seed);
    return [vector('statistics', [r.effectSize, r.statistic, r.df1, r.df2, r.nLevels, r.nTargetValues,
      r.log10DistinctPermutations, r.pValue]), ints('counts', [r.nAtLeastObserved, r.nPermutationsExecuted])];
  },
  tree_shap: (p, x) => {
    const r = methods.treeShap({ X: x, trees: {
      treeOffsets: p.offsets, feature: p.feature, threshold: f64(p.threshold), left: p.left, right: p.right,
      cover: f64(p.cover), value: f64(p.value), nOutputs: 1, baseOffset: Float64Array.of(p.base), treeScale: p.scale,
    } });
    return [field('attributions', matrix(r.attributions, x.cols)), vector('expected', r.expected),
      vector('predictions', r.predictions)];
  },
  'diagnostics.explain.linear_shap': (p, x) => {
    const coefficients = matrix(f64(p.target), p.coefficient_cols);
    const background = matrix(f64(p.target_domain), x.cols);
    const reference = new Float64Array(x.cols);
    for (let row = 0; row < background.rows; row++) {
      for (let col = 0; col < x.cols; col++) reference[col] += background.data[row * x.cols + col];
    }
    for (let col = 0; col < x.cols; col++) reference[col] /= background.rows;
    const grouping = p.feature_group.length
      ? { featureGroup: Int32Array.from(p.feature_group), nGroups: p.n_groups }
      : undefined;
    const r = methods.linearShap({ X: x, coefficients, reference, intercept: f64(p.intercept), grouping });
    return [field('attributions', matrix(r.attributions, r.nGroups * r.nOutputs)),
      field('expected', matrix(r.expected, r.nOutputs)), field('predictions', matrix(r.predictions, r.nOutputs))];
  },
  'diagnostics.explain.model_agnostic': (p, x) => {
    const ridge = p.model === 'ridge' ? new methods.Ridge({
      alpha: p.ridge_alpha, center_x: p.ridge_center_x, center_y: p.ridge_center_y, scale_x: p.ridge_scale_x,
    }) : null;
    const predict = (rows, nRows, cols) => {
      if (ridge) return ridge.predict({ data: rows, rows: nRows, cols }).data;
      const prediction = new Float64Array(nRows);
      for (let row = 0; row < nRows; row++) {
        const offset = row * cols;
        const [a, b, c, d, e] = rows.subarray(offset, offset + cols);
        prediction[row] = a * b + (p.model === 'three-feature' ? 2 * c : Math.sin(c) * d + e * e);
      }
      return prediction;
    };
    try {
      assert.ok(ridge || p.model === 'three-feature' || p.model === 'nonlinear');
      if (ridge) ridge.fit(matrix(f64(p.train_x), x.cols), f64(p.train_y));
      const r = methods.explainModelSync({ X: x, background: matrix(f64(p.background), x.cols),
        nOutputs: 1, predictBatch: predict, options: {
          method: p.method, nPermutations: p.n_permutations, seed: p.seed,
        } });
      const outputs = [field('attributions', matrix(r.attributions, x.cols)),
        vector('expected', r.expected), vector('predictions', r.predictions)];
      if (p.model === 'nonlinear' && p.method === 'permutation_shap') {
        outputs.push(field('attribution_standard_error', matrix(r.stdError, x.cols)));
      }
      return outputs;
    } finally {
      ridge?.dispose();
    }
  },
};
const run = (params, X) => {
  const operation = Object.hasOwn(operations, params.entry) && operations[params.entry];
  assert.equal(typeof operation, 'function');
  return operation(params, X);
};
const hostProcedures = { sha256: digest, run: {
  'n4m:diagnostics.preflight_qualification': run, 'n4m:diagnostics.explain.tree_shap': run,
  'n4m:diagnostics.explain.linear_shap': run,
  'n4m:diagnostics.explain.model_agnostic': run,
  'n4m:qualification.pls_cox_linear_risk': run,
  'n4m:qualification.on_pls_observation': run,
  'n4m:qualification.so_pls_observation': run,
  'n4m:qualification.affine_stack_predict': run,
  'n4m:model_selection.fanova': run,
  'n4m:model_selection.mixed_effects': run,
} };
const chartAdapter = { N4mWasmProcedureChartController: class extends chart.N4mWasmProcedureChartController {
  constructor(options) { super({ ...options, hostProcedures }); }
} };
const wasm = join(methodsDist, 'n4m.wasm');
const opts = { chartAdapter, methods, methodsWasmSha256: sha(readFileSync(wasm)) };
const results = [];
const timings = [];
const archives = join(cohort, 'initial-archives');
if (mode !== 'direct') mkdirSync(archives, { recursive: true });
for (const job of jobs) {
  try {
    const bytes = readFileSync(join(cohort, job.input));
    assert.equal(sha(bytes), job.sha);
    const data = new Float64Array(bytes.length / 8);
    new Uint8Array(data.buffer).set(bytes);
    const params = JSON.parse(job.dsl).steps[0].terminal_procedures[0].params;
    if (mode === 'direct') {
      const started = performance.now();
      const outputs = JSON.parse(chart.n4mProcedureOutputsJson(run(params, matrix(data, job.width))));
      timings.push({ method: job.method, id: job.id, elapsed_ms: performance.now() - started });
      results.push({ method: job.method, id: job.id, outputs, input_sha256: job.sha,
        wasm_sha256: opts.methodsWasmSha256, node: process.version });
      continue;
    }
    const source = { X: data, cols: job.width, sampleIds: job.ids };
    const archive = join(archives, job.id + '.n4a');
    let fresh;
    if (mode === 'run') {
      const started = performance.now();
      fresh = await core.runProcedureCharts({ dsl: job.dsl, trainingEnvelope: job.envelope,
        trainingSampleIds: job.ids, packageId: 'package:n4m.initial.' + job.id }, source, opts);
      timings.push({ method: job.method, id: job.id, elapsed_ms: performance.now() - started });
      assert.equal(JSON.parse(fresh.packageJson).artifacts.length, 0);
      const sealed = await core.sealProcedureChartResults(fresh, { inputs: [
        { id: 'dataset', identity: job.dataset },
        { id: 'procedure-x', identity: { owner: 'nirs4all-methods',
          schema: 'nirs4all-methods.pipeline-qualification.f64le', schema_version: 1,
          fingerprint_profile: 'sha256.raw.v1', fingerprint: sha(bytes) } },
      ] }, opts);
      writeFileSync(archive, sealed.archiveBytes);
    } else {
      ({ fresh } = await core.reproduceProcedureChartResults(readFileSync(archive), source, opts));
    }
    const record = JSON.parse(fresh.recordJson);
    const [measurement] = record.procedure_results;
    assert.deepEqual(measurement.sample_ids, job.ids);
    assert.deepEqual(record.input_data_identities.map(x => x.data_content_fingerprint), [job.dataset.fingerprint]);
    const direct = chart.n4mProcedureOutputsJson(run(params, matrix(data, job.width)));
    assert.deepEqual(measurement.outputs, JSON.parse(direct));
    results.push({ method: job.method, id: job.id, outputs: measurement.outputs, archive_sha256: sha(readFileSync(archive)),
      controller_version: fresh.runtime.controller_version });
    console.log(job.id + ': pass');
  } catch (error) {
    results.push({ method: job.method, id: job.id, error: String(error?.stack ?? error) });
    console.error(job.id + ': ' + (error?.message ?? error));
  }
}
writeFileSync(join(cohort, 'initial-' + mode + '.json'), JSON.stringify(results, null, 2));
if (mode !== 'replay') writeFileSync(join(cohort, 'initial-' + mode + '-timing.json'), JSON.stringify(timings));
process.exitCode = results.some(x => x.error) ? 1 : 0;
