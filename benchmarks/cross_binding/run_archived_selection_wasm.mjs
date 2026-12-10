/**
 * Fit archived selector role recipes with the Core SDK on Methods WASM.
 *
 * Usage: node run_archived_selection_wasm.mjs --core-sdk CORE --methods-sdk METHODS --plan PLAN.json
 * PLAN lists {id, dataset, recipe, fold_ids, record_refusal}: DATASET is the archived dataset member and
 * RECIPE holds {pipeline: [selector, terminal learner]}. With `fold_ids` the archived calibration fold vector
 * is the `foldIds` fit input of Core's N4mRolePipeline.fit (dataset.fitInputs). The selected columns are read
 * from the exported N4ME selector state; the held-out spectra come from the fitted pipeline's transform and the
 * terminal predictions from its predict. The v8 envelope is rebuilt with N4mRolePipeline.fromJSON and must
 * reproduce states, selection, spectra and predictions exactly.
 */
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { nodePipelineSDK } from "./node_pipeline_sdk.mjs";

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

function selectedOrder(pipeline) {
  const [state] = pipeline.exportStates();
  const selector = methods.NativeEstimator.fromN4me(state.n4me);
  try {
    return { order: Array.from(selector.selectedIndexArray(), Number), stateSha256: sha256(state.n4me), methodId: state.methodId };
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
  const training = { X: fit.x, rows: fit.x.length, cols, featureNames: names, y, ...(fitInputs && { fitInputs }) };
  const held = { X: evaluate.x, rows: evaluate.x.length, cols, featureNames: names };
  const started = performance.now();
  const fitted = await core.N4mRolePipeline.fit({ pipeline: recipe.pipeline }, training, { methods });
  let restored;
  try {
    const roles = fitted.pipeline.stepsInfo();
    const selection = selectedOrder(fitted.pipeline);
    const flat = Float64Array.from(evaluate.x.flat());
    const project = pipeline => pipeline.transform({ data: flat, rows: held.rows, cols }, names);
    const projected = project(fitted.pipeline);
    const predicted = fitted.predict(held);
    const elapsedMs = performance.now() - started;
    const envelope = JSON.stringify(fitted);
    restored = await core.N4mRolePipeline.fromJSON(envelope, { methods });
    const replay = selectedOrder(restored.pipeline);
    const again = project(restored.pipeline);
    const predictedAgain = restored.predict(held);
    const exact = replay.stateSha256 === selection.stateSha256 && replay.order.join() === selection.order.join()
      && Buffer.from(again.data.buffer, again.data.byteOffset, again.data.byteLength)
        .equals(Buffer.from(projected.data.buffer, projected.data.byteOffset, projected.data.byteLength))
      && predictedAgain.data.join() === predicted.data.join();
    if (projected.rows !== held.rows || projected.cols !== selection.order.length
        || predicted.rows !== held.rows || predicted.cols !== 1) {
      throw new Error("The fitted pipeline returned unexpected held-out shapes.");
    }
    return {
      id: item.id,
      elapsed_ms: elapsedMs,
      recipe_sha256: sha256(recipeBytes),
      effective_input_raw_f64le_sha256: {
        x_train: rawF64(fit.x.flat()), y_train: rawF64(y), x_eval: rawF64(evaluate.x.flat()),
        ...(fitInputs && { fold_ids: rawF64(fitInputs.foldIds) }),
      },
      effective_input_shapes: {
        x_train: [fit.x.length, cols], y_train: [y.length, 1], x_eval: [held.rows, cols],
        ...(fitInputs && { fold_ids: [fitInputs.foldIds.length] }),
      },
      fit_inputs_passed: fitInputs ? ["foldIds"] : [],
      steps: roles.map(step => ({ method_id: step.methodId, role: step.role, n_features_in: step.nFeaturesIn, n_features_out: step.nFeaturesOut })),
      selection_order: selection.order, selector_state_sha256: selection.stateSha256, selector_method_id: selection.methodId,
      fitted_envelope_sha256: sha256(envelope), fitted_state_replay_exact: exact,
      terminal_prediction_raw_f64le_sha256: sha256(Buffer.from(Float64Array.from(predicted.data).buffer)),
      sample_ids: evaluate.sample_ids, shape: [projected.rows, projected.cols],
      values: Array.from(projected.data, decimal), prediction: Array.from(predicted.data, decimal),
    };
  } finally {
    restored?.dispose();
    fitted.dispose();
  }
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
console.log(JSON.stringify({ runtime: { ...runtime, sdk: "nirs4all Core", entrypoint: "N4mRolePipeline.fit" }, results }));
