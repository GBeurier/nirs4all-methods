// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
import { readFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [, , ioPath, request, out] = process.argv;
const { Dataset } = await import(pathToFileURL(resolve(ioPath)));
const jobs = JSON.parse(await readFile(request));
const asFloat32 = rows => rows.map(row => row.map(Math.fround));

for (const [i, job] of jobs.entries()) {
  const { method, params, fit, evaluate, folds } = job;
  const targetNames = fit.y[0].map((_, column) => `response:${column}`);
  const calibration = Dataset.fromSources({ spectra: asFloat32(fit.x) }, {
    sampleIds: fit.sample_ids, y: asFloat32(fit.y), targetNames, foldIds: folds,
  });
  const heldout = Dataset.fromSources({ spectra: asFloat32(evaluate.x) }, {
    sampleIds: evaluate.sample_ids, targetNames, partitions: evaluate.sample_ids.map(() => "predict"),
  });
  const { blocks, feature_groups, ...nativeParams } = params;
  if (blocks || feature_groups) {
    nativeParams.fit_inputs_v1 = {
      ...(blocks ? { blocks } : {}),
      ...(feature_groups ? { feature_groups } : {}),
    };
  }
  const recipe = { steps: [{ method_id: method, role: "regressor", params: nativeParams }], candidates: [{}] };
  const base = join(out, String(i).padStart(3, "0"));
  await Promise.all([
    writeFile(`${base}-train.json`, JSON.stringify(calibration.toJSON())),
    writeFile(`${base}-test.json`, JSON.stringify(heldout.toJSON())),
    writeFile(`${base}-recipe.json`, JSON.stringify(recipe)),
  ]);
}
await writeFile(join(out, "cases.json"), JSON.stringify(jobs.map(({ id, method }) => ({ id, method }))));
