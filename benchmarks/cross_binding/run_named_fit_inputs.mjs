/** Execute one archived named-fit-input regression through `run` of the JavaScript SDK (stdout: JSON). */
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { namedInputPredictions } from "./named_fit_inputs.mjs";
import { nodePipelineSDK } from "./node_pipeline_sdk.mjs";
import { SDK_RUN } from "./sdk_pipeline_prediction.mjs";

const { values } = parseArgs({
  options: {
    "core-sdk": { type: "string" },
    "methods-sdk": { type: "string" },
    plan: { type: "string" },
    dataset: { type: "string" },
    method: { type: "string" },
    scenario: { type: "string" },
  },
});
const required = ["core-sdk", "methods-sdk", "plan", "dataset", "method", "scenario"];
if (required.some(key => !values[key]?.trim())) throw new Error(`Provide --${required.join(", --")}.`);

const { core, methods, runtime } = await nodePipelineSDK(resolve(values["core-sdk"]), resolve(values["methods-sdk"]));
const recipes = JSON.parse(await readFile(values.plan, "utf8"));
const inputs = JSON.parse(await readFile(values.dataset, "utf8"));
if (recipes.length !== 1) throw new Error("The plan must contain one alternative.");
const [{ id, role, recipe }] = recipes;
const { values: predictions, planned, steps } = await namedInputPredictions(core, methods, recipe, inputs);
if (planned.methodId !== values.method || steps.length !== 1 || steps[0] !== values.method) {
  throw new Error("The fitted Core pipeline is not the one Methods step of the requested method.");
}
console.log(JSON.stringify({
  method_id: values.method,
  cases: [{
    id: values.scenario,
    inputs,
    runs: [{
      id, role, mode: "in-n4a", recipe,
      runtime: {
        ...SDK_RUN, fit_inputs_route: "fit_inputs and operands", ...runtime,
        effective_input_raw_f64le_sha256: planned.hashes.effective,
        fit_input_raw_f64le_sha256: planned.hashes.fitInputs,
        missing_values: planned.missingValues,
      },
      outputs: [{ name: "prediction", sample_ids: inputs.evaluate.sample_ids, values: predictions }],
    }],
  }],
}, null, 2));
