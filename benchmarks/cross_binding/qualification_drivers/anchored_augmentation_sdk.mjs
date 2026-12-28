// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { nodePipelineSDK } from "../node_pipeline_sdk.mjs";

const [, , corePath, methodsPath, planPath] = process.argv;
const { core, methods, runtime } = await nodePipelineSDK(corePath, methodsPath);
core.use_wasm({ methods });
const results = [];

for (const item of JSON.parse(await readFile(planPath))) {
  try {
    const [data, recipeBytes] = await Promise.all([readFile(item.dataset), readFile(item.recipe)]);
    const { fit } = JSON.parse(data);
    const recipe = JSON.parse(recipeBytes);
    const started = performance.now();
    const rows = await core.dataset(fit.x, fit.y, { sample_ids: fit.sample_ids, wavelengths: fit.axis, unit: fit.axis_unit });
    const model = await core.run(recipe, rows);
    const elapsed_ms = performance.now() - started;
    // The block of a recipe without a model: the original rows, then one generated row for each of them.
    const block = model.blocks.at(-1), ids = fit.sample_ids, size = ids.length;
    if (block.values.length !== 2 * size || block.parents.length !== size || block.parents.some((id, i) => id !== ids[i])) {
      throw new Error("The SDK did not return one generated row for each declared training parent.");
    }
    const lineage = {
      originIds: block.parents, sampleIds: ids.map(id => `${id}::augmentation:1`),
      ...(block.mixing && { parentIds: block.mixing.map(({ partner }, i) => [ids[i], partner]),
        primaryWeights: block.mixing.map(({ primary_weight: weight }) => weight) }),
    };
    results.push({ id: item.id, status: "ok", elapsed_ms, values: block.values.slice(size), lineage,
      y: block.targets?.slice(size) ?? fit.y, axis: fit.axis, axis_unit: fit.axis_unit,
      recipe_sha256: createHash("sha256").update(recipeBytes).digest("hex") });
  } catch (error) {
    results.push({ id: item.id, status: "error", reason: String(error.message ?? error) });
  }
}
console.log(JSON.stringify({ runtime, results }));
