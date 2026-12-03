/** Execute a planned JavaScript SDK qualification case from materialized inputs. */
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";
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

const corePath = resolve(values["core-sdk"]);
const methodsPath = resolve(values["methods-sdk"]);
const { N4mRolePipeline } = await import(pathToFileURL(corePath));
const methods = await import(pathToFileURL(methodsPath));
const recipes = JSON.parse(await readFile(values.plan, "utf8"));
const inputs = JSON.parse(await readFile(values.dataset, "utf8"));
if (recipes.length === 0 || new Set(recipes.map(route => route.id)).size !== recipes.length) {
  throw new Error("The plan must contain distinct alternatives.");
}
const runtime = {
  sdk: "N4mRolePipeline",
  node: process.version,
  coreSdkModuleSha256: createHash("sha256").update(await readFile(corePath)).digest("hex"),
};
const runs = [];
for (const { id, role, recipe } of recipes) {
  const predictions = await sdkPredictions(N4mRolePipeline, methods, recipe, inputs);
  runs.push({
    id, role, mode: "in-n4a", recipe, runtime: { ...runtime, n4m: methods.version() },
    outputs: [{ name: "prediction", sample_ids: inputs.evaluate.sample_ids, values: predictions }],
  });
}
console.log(JSON.stringify({
  method_id: values.method,
  cases: [{ id: values.scenario, inputs, runs }],
}, null, 2));
