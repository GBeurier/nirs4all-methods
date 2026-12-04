/**
 * Fit one matched n4m selector -> PLS role recipe with the Core SDK on Methods WASM.
 *
 * Usage: node run_selection_pipeline_qualification.mjs --core-sdk CORE --methods-sdk METHODS
 *          --case CASE.json
 * CASE holds {scenario, recipe, dataset}. The output reports the fitted selection
 * order from the exported N4ME selector state, the held-out projection computed by
 * the fitted pipeline and the held-out predictions.
 */
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { nodePipelineSDK } from "./node_pipeline_sdk.mjs";

const { values } = parseArgs({
  options: { "core-sdk": { type: "string" }, "methods-sdk": { type: "string" }, case: { type: "string" } },
});
if (!values["core-sdk"] || !values["methods-sdk"] || !values.case) {
  throw new Error("Provide --core-sdk, --methods-sdk and --case.");
}
const { core, methods, runtime } = await nodePipelineSDK(
  resolve(values["core-sdk"]), resolve(values["methods-sdk"]),
);
const { scenario, recipe, dataset } = JSON.parse(await readFile(values.case, "utf8"));
const [model] = recipe.pipeline;
if (recipe.language !== "JavaScript" || recipe.pipeline.length !== 1 || model.class !== "N4mRolePipeline"
    || model.steps.length !== 2 || !model.steps[0].class.startsWith("n4m:selection.")
    || model.steps[1].class !== "n4m:models.pls.pls_regression") {
  throw new Error("Expected one N4mRolePipeline node with an n4m selector and n4m PLS.");
}
const matrix = ({ x, feature_names: featureNames }) => ({
  X: x, rows: x.length, cols: featureNames.length, featureNames,
});
const fit = matrix(dataset.fit);
const evaluation = matrix(dataset.evaluate);
const fitted = await core.N4mRolePipeline.fit({ pipeline: model.steps }, { ...fit, y: dataset.fit.y }, { methods });
try {
  const roles = fitted.pipeline.stepsInfo().map(step => step.role);
  if (roles.join() !== "selector,regressor") throw new Error(`Unexpected step roles ${roles}`);
  const [state] = fitted.pipeline.exportStates();
  const selector = methods.NativeEstimator.fromN4me(state.n4me);
  let order;
  try {
    // The state keeps the native rank or pick order; transform is ascending.
    order = Array.from(selector.selectedIndexArray(), Number);
  } finally {
    selector.dispose();
  }
  const columns = [...order].sort((a, b) => a - b);
  const projected = fitted.pipeline.transform({
    data: Float64Array.from(evaluation.X.flat()), rows: evaluation.rows, cols: evaluation.cols,
  }, evaluation.featureNames);
  const predicted = fitted.predict(evaluation);
  if (projected.rows !== evaluation.rows || projected.cols !== columns.length
      || predicted.rows !== evaluation.rows || predicted.cols !== 1) {
    throw new Error("The fitted pipeline returned unexpected held-out shapes.");
  }
  const ids = dataset.evaluate.sample_ids;
  const features = dataset.fit.feature_names;
  const mask = features.map((_, index) => (columns.includes(index) ? 1 : 0));
  const rows = Array.from({ length: projected.rows }, (_, row) => (
    Array.from(projected.data.slice(row * projected.cols, (row + 1) * projected.cols))
  ));
  console.log(JSON.stringify({
    scenario,
    runtime: { ...runtime, sdk: "nirs4all Core", entrypoint: "N4mRolePipeline.fit" },
    outputs: [
      {
        name: "selected-spectra", sample_ids: ids, values: rows, selected_columns: columns,
        selected_feature_names: columns.map(index => features[index]), selection_mask: mask,
        selection_order: order,
        selector_state_sha256: createHash("sha256").update(state.n4me).digest("hex"),
      },
      { name: "prediction", sample_ids: ids, values: Array.from(predicted.data) },
    ],
  }));
} finally {
  fitted.dispose();
}
