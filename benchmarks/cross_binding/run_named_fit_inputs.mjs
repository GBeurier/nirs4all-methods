/** Execute one archived named-fit-input regression through Core N4mRolePipeline.fit (stdout: JSON). */
import { readFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";
import { namedInputPredictions } from "./named_fit_inputs.mjs";

const { values } = parseArgs({
  options: {
    harness: { type: "string" },
    "core-sdk": { type: "string" },
    "methods-sdk": { type: "string" },
    plan: { type: "string" },
    dataset: { type: "string" },
    method: { type: "string" },
    scenario: { type: "string" },
  },
});
const required = ["harness", "core-sdk", "methods-sdk", "plan", "dataset", "method", "scenario"];
if (required.some(key => !values[key]?.trim())) throw new Error(`Provide --${required.join(", --")}.`);

const { nodePipelineSDK } = await import(pathToFileURL(join(resolve(values.harness), "node_pipeline_sdk.mjs")));
const { core, methods, runtime } = await nodePipelineSDK(resolve(values["core-sdk"]), resolve(values["methods-sdk"]));
const recipes = JSON.parse(await readFile(values.plan, "utf8"));
const inputs = JSON.parse(await readFile(values.dataset, "utf8"));
if (recipes.length !== 1) throw new Error("The plan must contain one alternative.");
const [{ id, role, recipe }] = recipes;
const { values: predictions, planned, steps } = await namedInputPredictions(core.N4mRolePipeline, methods, recipe, inputs);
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
        sdk: "N4mRolePipeline", entrypoint: "N4mRolePipeline.fit", fit_inputs_route: "dataset.fitInputs", ...runtime,
        effective_input_raw_f64le_sha256: planned.hashes.effective,
        fit_input_raw_f64le_sha256: planned.hashes.fitInputs,
        missing_values: planned.missingValues,
      },
      outputs: [{ name: "prediction", sample_ids: inputs.evaluate.sample_ids, values: predictions }],
    }],
  }],
}, null, 2));
