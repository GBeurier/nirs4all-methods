/** Execute a planned JavaScript SDK qualification case from materialized inputs. */
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { nodePipelineSDK } from "./node_pipeline_sdk.mjs";
import {
  CLASS_CODE_PROFILE, isNamedAxisProfile, isPositionalProfile, sdkClassifications, sdkInputPartitions,
  sdkNamedAxisSpectra, sdkPositionalOutput, sdkPredictions, sdkSpectra,
} from "./sdk_pipeline_prediction.mjs";

function hashBinary64(values) {
  const data = Buffer.alloc(values.length * 8);
  values.forEach((value, index) => data.writeDoubleLE(value, index * 8));
  return createHash("sha256").update(data).digest("hex");
}

const { values } = parseArgs({
  options: {
    "core-sdk": { type: "string" },
    "methods-sdk": { type: "string" },
    plan: { type: "string" },
    dataset: { type: "string" },
    method: { type: "string" },
    scenario: { type: "string" },
    operation: { type: "string", default: "predict" },
  },
});
const required = ["core-sdk", "methods-sdk", "plan", "dataset", "method", "scenario"];
if (required.some(key => !values[key]?.trim())) {
  throw new Error("Provide --core-sdk, --methods-sdk, --plan, --dataset, --method and --scenario.");
}

const { core, methods, runtime } = await nodePipelineSDK(
  resolve(values["core-sdk"]), resolve(values["methods-sdk"]),
);
const planText = await readFile(values.plan, "utf8");
const recipes = JSON.parse(planText);
const inputs = JSON.parse(await readFile(values.dataset, "utf8"));
if (recipes.length === 0 || new Set(recipes.map(route => route.id)).size !== recipes.length) {
  throw new Error("The plan must contain distinct alternatives.");
}
if (!["predict", "transform", "classify"].includes(values.operation)) {
  throw new Error("Provide an operation of predict, transform or classify.");
}
const transform = values.operation === "transform";
const runs = [];
for (const { id, role, recipe, calibrationFolds = [] } of recipes) {
  if (values.operation === "classify") {
    const { fit, evaluate } = inputs;
    const subset = indices => Object.fromEntries(Object.entries(fit).map(([field, rows]) =>
      [field, indices.map(index => rows[index])],
    ));
    const started = performance.now();
    for (const {train, test} of calibrationFolds) {
      const rows = [...train, ...test];
      if (!train.length || !test.length || rows.length !== fit.x.length || new Set(rows).size !== rows.length ||
          rows.some(index => !Number.isSafeInteger(index) || index < 0 || index >= fit.x.length)) {
        throw new Error("Each calibration fold must partition the calibration rows exactly once.");
      }
      await sdkClassifications(core.N4mRolePipeline, methods, recipe,
        { classes: inputs.classes, fit: subset(train), evaluate: subset(test) });
    }
    const outputs = await sdkClassifications(core.N4mRolePipeline, methods, recipe, inputs);
    const elapsed_ms = performance.now() - started;
    runs.push({
      id, role, mode: "in-n4a", recipe, runtime: { sdk: "N4mRolePipeline", entrypoint: "N4mRolePipeline.fit", ...runtime,
        elapsed_ms, recipe_sha256: createHash("sha256").update(planText).digest("hex"),
        effective_input_raw_f64le_sha256: {
          x_train: hashBinary64(fit.x.flat()), y_train: hashBinary64(fit.y), x_eval: hashBinary64(evaluate.x.flat()),
        },
      },
      outputs,
    });
    continue;
  }
  if (recipe.inputProfile === CLASS_CODE_PROFILE) throw new Error("Class-code recipes use the classify operation.");
  if (isNamedAxisProfile(recipe.inputProfile)) {
    if (!transform) throw new Error("Named-axis recipes use the transform operation.");
    const { fit, evaluate } = inputs;
    const started = performance.now();
    const output = await sdkNamedAxisSpectra(core.N4mRolePipeline, methods, recipe, inputs);
    const elapsed_ms = performance.now() - started;
    const { axis_steps: axisSteps, ...record } = output;
    runs.push({
      id, role, mode: "in-n4a", recipe, runtime: {
        sdk: "N4mRolePipeline", entrypoint: "N4mRolePipeline.fitSpectra/transformSpectra", ...runtime, axis_steps: axisSteps,
        elapsed_ms,
        effective_input_raw_f64le_sha256: {
          x_train: hashBinary64(fit.x.flat()), y_train: hashBinary64((fit.y ?? fit.x.map((_, row) => [row])).flat().map(Math.fround)),
          x_eval: hashBinary64(evaluate.x.flat()), axis: hashBinary64(fit.axis),
        },
      },
      outputs: [record],
    });
    continue;
  }
  const { fit, evaluate, fitInputs } = sdkInputPartitions(recipe, inputs);
  const positional = isPositionalProfile(recipe.inputProfile);
  if (positional && !transform) throw new Error("Positional recipes use the transform operation.");
  const started = performance.now();
  const result = await (transform ? (positional ? sdkPositionalOutput : sdkSpectra) : sdkPredictions)(
    core.N4mRolePipeline, methods, recipe, inputs);
  const elapsed_ms = performance.now() - started;
  const { ownerOutputWidth, ...labelled } = positional ? result : {};
  const output = positional ? labelled
    : { name: transform ? "spectra" : "prediction", sample_ids: inputs.evaluate.sample_ids, values: result };
  if (transform && !positional) {
    Object.assign(output, {
      axis: inputs.evaluate.axis, axis_unit: inputs.evaluate.axis_unit,
      shape: [result.length, result[0].length],
    });
  }
  const effective = recipe.inputProfile !== undefined ? {
    x_train: hashBinary64(fit.x.flat()), y_train: hashBinary64(fit.y.flat()), x_eval: hashBinary64(evaluate.x.flat()),
    ...(fitInputs?.XTarget && { x_target: hashBinary64(fitInputs.XTarget.data) }),
  } : undefined;
  runs.push({
    id, role, mode: "in-n4a", recipe, runtime: { sdk: "N4mRolePipeline", entrypoint: "N4mRolePipeline.fit", ...runtime, elapsed_ms,
      ...(effective && { effective_input_raw_f64le_sha256: effective }),
      ...(positional && { owner_output_width: ownerOutputWidth }),
    },
    outputs: [output],
  });
}
console.log(JSON.stringify({
  method_id: values.method,
  cases: [{ id: values.scenario, inputs, runs }],
}, null, 2));
