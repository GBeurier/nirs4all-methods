// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
/** Execute an archived Methods stack schedule through the DAG-ML WASM SDK. */

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";

import { join } from "node:path";
import { pathToFileURL } from "node:url";

const [dagPackage, methodsPackage, workload, corePath, mode] = process.argv.slice(2);
const moduleAt = (folder, name) => pathToFileURL(join(folder, name)).href;
const methods = await import(moduleAt(methodsPackage, "index.js"));
await methods.loadModule();

const dag = await import(moduleAt(dagPackage, "dag_ml_wasm.js"));
if (dag.initSync) dag.initSync({module: await readFile(join(dagPackage, 'dag_ml_wasm_bg.wasm'))});
const core = await import(pathToFileURL(corePath).href);

const { N4mWasmRegressionController, prepareLinearRidgeCandidates, refitMethodsNestedStack } =
  await import(moduleAt(dagPackage, "n4m_controller.mjs"));
const digest = bytes => createHash("sha256").update(bytes).digest("hex");

const { dataset, campaigns } = JSON.parse(await readFile(workload, "utf8"));
const features = new Map();
for (const part of [dataset.fit, dataset.evaluate]) {
  for (const [index, id] of part.sample_ids.entries()) features.set(id, part.x[index]);
}
const targets = new Map(dataset.fit.sample_ids.map((id, index) => {
  const y = dataset.fit.y[index];
  return [id, Array.isArray(y) ? y : [y]];
}));

function dense(rows) {
  assert.ok(rows.length && rows.every(row => row?.length === rows[0]?.length));
  return { data: Float64Array.from(rows.flat()), rows: rows.length, cols: rows[0].length };
}

function resolveRows(source, sampleIds) {
  return { sampleIds, matrix: dense(sampleIds.map(id => source.get(id))) };
}

function rows(matrix) {
  return Array.from({ length: matrix.rows }, (_, index) =>
    Array.from(matrix.data.subarray(index * matrix.cols, (index + 1) * matrix.cols)));
}

function invokeWithBoundedLineage(controller) {
  return (...args) => {
    const result = controller.callback(...args);
    const outcome = JSON.parse(result);
    const lineage = outcome.lineage;
    // The pinned DAG controller renders compound execution IDs verbatim. Keep
    // the same execution and identity components while respecting its wire limit.
    if (!lineage || Buffer.byteLength(lineage.record_id) <= 128) return result;
    lineage.record_id = `lineage:methods-wasm:${digest(Buffer.from(lineage.record_id))}`;
    return JSON.stringify(outcome);
  };
}

function selectMetaSteps(plan, calibration, outerFolds) {
  const steps = plan.meta_steps.map(step => ({ class: `n4m:${step.method_id}`, params: { ...step.params } }));
  if (!plan.meta_search) return steps;
  const request = structuredClone(plan.meta_search);
  const [node] = request.graph.nodes;
  delete node.params.method_id;
  request.candidates = prepareLinearRidgeCandidates(methods, dense(calibration.values));
  const calibrationRows = new Map(calibration.sample_ids.map((id, index) => [id, calibration.values[index]]));
  const controller = new N4mWasmRegressionController({
    methods,
    digest,
    operators: { [node.id]: node.operator },
    targetNames: plan.response_names,
    resolveFeatures: ({ view }) => resolveRows(calibrationRows, view.sample_ids),
    resolveTargets: ({ sampleIds }) => resolveRows(targets, sampleIds),
  });
  try {
    const selection = JSON.parse(dag.select_parameters_for_full_fit_json(JSON.stringify(request),
      JSON.stringify(outerFolds), JSON.stringify([controller.manifest(dag)]), JSON.stringify(plan.envelope),
      invokeWithBoundedLineage(controller), undefined));
    const { params } = request.candidates.find(candidate => candidate.candidate_id === selection.decision.selected_candidate_id);
    steps[0].params = { ...steps[0].params, ...params };
    return steps;
  } finally { controller.close(); }
}

async function execute(plan) {
  const request = structuredClone(plan.request);
  const names = plan.response_names;
  const operators = {};
  for (const spec of request.branches) {
    const node = spec.graph.nodes[0];
    assert.equal(node.params.stack_data_sha256, plan.dataset_sha256);
    delete node.params.stack_data_sha256;
    delete node.params.method_id;
    operators[node.id] = node.operator;
  }
  const controller = new N4mWasmRegressionController({
    methods, digest, operators, targetNames: names,
    resolveFeatures: ({ view }) => resolveRows(features, view.sample_ids),
    resolveTargets: ({ sampleIds }) => resolveRows(targets, sampleIds),
  });
  const manifests = [controller.manifest(dag)];
  const invoke = invokeWithBoundedLineage(controller);
  const refit = selection => {
    const calibration = selection.calibration.features;
    assert.deepEqual(calibration.sample_ids, request.outer_folds.sample_ids);
    const metaSteps = selectMetaSteps(plan, calibration, request.outer_folds);
    const fitted = refitMethodsNestedStack({
      methods,
      request,
      selection,
      responseNames: names,
      resolveTrainingFeatures: ({ sampleIds }) => resolveRows(features, sampleIds),
      metaSteps,
    });
    try {
      return {
        sample_ids: plan.prediction_sample_ids,
        values: rows(fitted.predict(plan.prediction_sample_ids, ({ sampleIds }) => resolveRows(features, sampleIds))),
        calibration: calibration.values,
        ...(plan.meta_search ? { meta_alpha: metaSteps[0].params.alpha } : {}),
      };
    } finally { fitted.close(); }
  };
  const recipe = JSON.stringify({...plan, request});
  const started = performance.now();
  let output;
  if (mode === "sdk") {
    output = await core.runNestedStackPipeline(recipe, () => ({
      manifests, invoke, refit, close: () => controller.close(),
    }), { dagMl: dag });
  } else {
    try {
      const runtime = [JSON.stringify(manifests), JSON.stringify(plan.envelope), invoke, undefined];
      const selection = JSON.parse(names.length === 1
        ? dag.execute_nested_stack_selection_json(JSON.stringify(request), ...runtime)
        : dag.execute_nested_response_stack_selection_json(JSON.stringify(request), JSON.stringify(names), ...runtime));
      output = refit(selection);
    } finally { controller.close(); }
  }
  return {...output, elapsed_ms: performance.now() - started, recipe_sha256: digest(recipe)};
}


const observations = [];
for (const plan of campaigns) observations.push(await execute(plan));
process.stdout.write(JSON.stringify({
  revision: methods.gitRevision(),
  methods_version: methods.version(),
  sdk_version: dag.dag_ml_version(),
  observations,
  entry_point: mode === "sdk" ? "nirs4all.runNestedStackPipeline" : "Node / n4m WASM",
}));
