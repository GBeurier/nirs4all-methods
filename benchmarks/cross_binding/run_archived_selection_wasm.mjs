/**
 * Fit archived selector role recipes with the Core SDK on Methods WASM.
 *
 * Usage: node run_archived_selection_wasm.mjs --core-sdk CORE --methods-sdk METHODS --plan PLAN.json
 * PLAN lists {id, dataset, recipe, fold_ids, record_refusal}: DATASET is the archived dataset member and
 * RECIPE holds {pipeline: [selector, terminal learner]}. With `fold_ids` the archived calibration fold vector
 * is the `fold_ids` fit input of the selector. The selected columns are read from the N4ME selector state of the
 * exported model; the held-out spectra come from `transform` and the terminal predictions from `predict`. The
 * exported `.n4a` file must reproduce spectra and predictions exactly.
 */
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { nodePipelineSDK } from "./node_pipeline_sdk.mjs";
import { SDK_RUN, fitRecipe, fittedSteps, transformedRows } from "./sdk_pipeline_prediction.mjs";

const { values } = parseArgs({
  options: { "core-sdk": { type: "string" }, "methods-sdk": { type: "string" }, plan: { type: "string" } },
});
if (!values["core-sdk"] || !values["methods-sdk"] || !values.plan) {
  throw new Error("Provide --core-sdk, --methods-sdk and --plan.");
}
const { core, methods, runtime } = await nodePipelineSDK(resolve(values["core-sdk"]), resolve(values["methods-sdk"]));
const sha256 = bytes => createHash("sha256").update(bytes).digest("hex");
const rawF64 = list => sha256(Buffer.from(Float64Array.from(list).buffer));
const flatten = rows => rows.flatMap(row => (Array.isArray(row) ? row : [row]));
const decimal = value => (Object.is(value, -0) ? "-0" : String(value));

function selectedOrder({ n4me, methodId }) {
  const selector = methods.NativeEstimator.fromN4me(n4me);
  try {
    return { order: Array.from(selector.selectedIndexArray(), Number), stateSha256: sha256(n4me), methodId };
  } finally {
    selector.dispose();
  }
}

async function measure(item) {
  const dataset = JSON.parse(await readFile(item.dataset, "utf8"));
  const recipeBytes = await readFile(item.recipe);
  const recipe = JSON.parse(recipeBytes);
  const { fit, evaluate } = dataset;
  const cols = fit.x[0].length;
  const names = fit.axis.map(String);
  const y = flatten(fit.y);
  const fitInputs = item.fold_ids ? { foldIds: fit.fold_ids.map(Number) } : undefined;
  const options = { feature_names: names, ...(fitInputs && { operands: { metadata: {
    fold_ids: Object.fromEntries(fit.sample_ids.map((id, row) => [id, fitInputs.foldIds[row]])) } } }) };
  const pipeline = recipe.pipeline.map((step, index) => (index || !fitInputs ? step
    : { ...step, fit_inputs: { fold_ids: { metadata: "fold_ids" } } }));
  const ids = evaluate.sample_ids;
  const held = { X: evaluate.x, sample_ids: ids, feature_names: names };
  const started = performance.now();
  const fitted = await fitRecipe(core, methods, pipeline, fit.x, y, fit.sample_ids, options);
  const steps = await fittedSteps(core, fitted);
  const selection = selectedOrder(steps[0]);
  const { values: projected } = await transformedRows(core, fitted, evaluate.x, ids, { feature_names: names });
  const { y_pred: predicted } = await core.predict(fitted, held);
  const elapsedMs = performance.now() - started;
  const archive = await core.export(fitted);
  const [again] = await core.transform(archive, held);
  const { y_pred: predictedAgain } = await core.predict(archive, held);
  const exact = JSON.stringify(again.values) === JSON.stringify(projected)
    && JSON.stringify(predictedAgain) === JSON.stringify(predicted);
  const selected = selection.order.length;
  if (projected.some(row => row.length !== selected) || predicted.length !== ids.length || !predicted.every(Number.isFinite)) {
    throw new Error("The fitted model returned unexpected held-out shapes.");
  }
  const roles = steps.map((step, index) => ({ method_id: step.methodId, role: index ? "regressor" : "selector",
    n_features_in: index ? selected : cols, n_features_out: index ? 1 : selected }));
  return {
    id: item.id,
    elapsed_ms: elapsedMs,
    recipe_sha256: sha256(recipeBytes),
    effective_input_raw_f64le_sha256: {
      x_train: rawF64(fit.x.flat()), y_train: rawF64(y), x_eval: rawF64(evaluate.x.flat()),
      ...(fitInputs && { fold_ids: rawF64(fitInputs.foldIds) }),
    },
    effective_input_shapes: {
      x_train: [fit.x.length, cols], y_train: [y.length, 1], x_eval: [ids.length, cols],
      ...(fitInputs && { fold_ids: [fitInputs.foldIds.length] }),
    },
    fit_inputs_passed: fitInputs ? ["fold_ids"] : [],
    steps: roles,
    selection_order: selection.order, selector_state_sha256: selection.stateSha256, selector_method_id: selection.methodId,
    fitted_envelope_sha256: sha256(archive), fitted_state_replay_exact: exact,
    terminal_prediction_raw_f64le_sha256: sha256(Buffer.from(Float64Array.from(predicted).buffer)),
    sample_ids: ids, shape: [projected.length, selected],
    values: projected.flat().map(decimal), prediction: predicted.map(decimal),
  };
}

const plan = JSON.parse(await readFile(values.plan, "utf8"));
const results = [];
for (const item of plan) {
  try {
    results.push(await measure(item));
  } catch (error) {
    if (!item.record_refusal) throw error;
    results.push({ id: item.id, refusal: String(error?.message ?? error) });
  }
}
console.log(JSON.stringify({ runtime: { ...runtime, ...SDK_RUN }, results }));
