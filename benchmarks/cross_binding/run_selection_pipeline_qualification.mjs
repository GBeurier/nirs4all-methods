/**
 * Fit one matched n4m selector -> PLS recipe with the JavaScript SDK on Methods WASM.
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
import { SDK_RUN, fitRecipe, fittedSteps, transformedRows } from "./sdk_pipeline_prediction.mjs";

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
const { pipeline } = recipe;
if (recipe.language !== "JavaScript" || pipeline.length !== 2 || !pipeline[0].class.startsWith("n4m:selection.")
    || pipeline[1].class !== "n4m:models.pls.pls_regression") {
  throw new Error("Expected an n4m selector and n4m PLS.");
}
const { fit, evaluate: { x: X, sample_ids: ids } } = dataset;
const featureNames = fit.feature_names;
const fitted = await fitRecipe(core, methods, pipeline, fit.x, fit.y, fit.sample_ids, { feature_names: featureNames });
const steps = await fittedSteps(core, fitted);
if (steps.map(step => `n4m:${step.methodId}`).join() !== pipeline.map(step => step.class).join()) {
  throw new Error("Unexpected fitted steps");
}
const selector = methods.NativeEstimator.fromN4me(steps[0].n4me);
let order;
try {
  // The state keeps the native rank or pick order; transform is ascending.
  order = Array.from(selector.selectedIndexArray(), Number);
} finally {
  selector.dispose();
}
const columns = [...order].sort((a, b) => a - b);
const { values: projected } = await transformedRows(core, fitted, X, ids, { feature_names: featureNames });
const { y_pred: predicted } = await core.predict(fitted, { X, sample_ids: ids, feature_names: featureNames });
if (projected.some(row => row.length !== columns.length) || predicted.length !== ids.length || !predicted.every(Number.isFinite)) {
  throw new Error("The fitted model returned unexpected held-out shapes.");
}
console.log(JSON.stringify({
  scenario,
  runtime: { ...runtime, ...SDK_RUN },
  outputs: [
    {
      name: "selected-spectra", sample_ids: ids, values: projected, selected_columns: columns,
      selected_feature_names: columns.map(index => featureNames[index]),
      selection_mask: featureNames.map((_, index) => (columns.includes(index) ? 1 : 0)),
      selection_order: order,
      selector_state_sha256: createHash("sha256").update(steps[0].n4me).digest("hex"),
    },
    { name: "prediction", sample_ids: ids, values: predicted },
  ],
}));
