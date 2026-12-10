// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { nodePipelineSDK } from "../node_pipeline_sdk.mjs";

const [, , corePath, methodsPath, planPath] = process.argv;
const { core, methods, runtime } = await nodePipelineSDK(corePath, methodsPath);
const results = [];

for (const item of JSON.parse(await readFile(planPath))) {
  try {
    const [data, recipeBytes] = await Promise.all([readFile(item.dataset), readFile(item.recipe)]);
    const { fit } = JSON.parse(data);
    const recipe = JSON.parse(recipeBytes);
    const started = performance.now();
    const model = await core.N4mRolePipeline.fitSpectra(recipe, {
      sampleIds: fit.sample_ids, X: fit.x, axis: fit.axis, axisUnit: fit.axis_unit, y: fit.y,
    }, { methods });
    try {
      const augmented = model.augmentedTraining();
      const elapsed_ms = performance.now() - started;
      const [lineage] = augmented.lineage;
      const rows = fit.sample_ids.length;
      if (augmented.rows !== 2 * rows || lineage.originIds.length !== rows ||
          lineage.originIds.some((id, i) => id !== fit.sample_ids[i])) {
        throw new Error("The SDK did not return one generated row for each declared training parent.");
      }
      const values = Array.from({ length: rows }, (_, i) =>
        Array.from(augmented.X.subarray((rows + i) * augmented.cols, (rows + i + 1) * augmented.cols)));
      results.push({ id: item.id, status: "ok", elapsed_ms, values, lineage, y: Array.from(augmented.y).slice(rows),
        axis: Array.from(augmented.axis), axis_unit: augmented.axisUnit,
        recipe_sha256: createHash("sha256").update(recipeBytes).digest("hex") });
    } finally {
      model.dispose();
    }
  } catch (error) {
    results.push({ id: item.id, status: "error", reason: String(error.message ?? error) });
  }
}
console.log(JSON.stringify({ runtime, results }));
