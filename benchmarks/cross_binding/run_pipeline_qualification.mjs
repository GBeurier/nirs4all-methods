/** Execute a planned JavaScript SDK qualification case from materialized inputs. */
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { nodePipelineSDK } from "./node_pipeline_sdk.mjs";
import { sdkPredictions } from "./sdk_pipeline_prediction.mjs";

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
if (required.some(key => !values[key]?.trim())) {
  throw new Error("Provide --core-sdk, --methods-sdk, --plan, --dataset, --method and --scenario.");
}

const { core, methods, runtime } = await nodePipelineSDK(
  resolve(values["core-sdk"]), resolve(values["methods-sdk"]),
);
const recipes = JSON.parse(await readFile(values.plan, "utf8"));
const inputs = JSON.parse(await readFile(values.dataset, "utf8"));
if (recipes.length === 0 || new Set(recipes.map(route => route.id)).size !== recipes.length) {
  throw new Error("The plan must contain distinct alternatives.");
}
const runs = [];
for (const { id, role, recipe } of recipes) {
  const predictions = await sdkPredictions(core.N4mRolePipeline, methods, recipe, inputs);
  runs.push({
    id, role, mode: "in-n4a", recipe, runtime: { sdk: "N4mRolePipeline", ...runtime },
    outputs: [{ name: "prediction", sample_ids: inputs.evaluate.sample_ids, values: predictions }],
  });
}
console.log(JSON.stringify({
  method_id: values.method,
  cases: [{ id: values.scenario, inputs, runs }],
}, null, 2));
