/**
 * Refit a sealed named-fit-input WASM archive in a fresh Core process from its recipe and dataset
 * members only, and compare the held-out predictions (output: the harness replay receipt shape).
 */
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
    archive: { type: "string" },
    tolerance: { type: "string" },
  },
});
const tolerance = Number(values.tolerance);
if (!values.harness || !values["core-sdk"] || !values["methods-sdk"] || !values.archive
    || !values.tolerance?.trim() || !Number.isFinite(tolerance) || tolerance < 0) {
  throw new Error("Provide --harness, --core-sdk, --methods-sdk, --archive and a finite nonnegative --tolerance.");
}
const harness = resolve(values.harness);
const { nodePipelineSDK } = await import(pathToFileURL(join(harness, "node_pipeline_sdk.mjs")));
const { compare, readEvidence } = await import(pathToFileURL(join(harness, "pipeline_archive_evidence.mjs")));
const { core, methods, runtime } = await nodePipelineSDK(resolve(values["core-sdk"]), resolve(values["methods-sdk"]));
const archived = await readEvidence(core.openN4aContainer, await readFile(values.archive));
const { values: predictions, planned } = await namedInputPredictions(core.N4mRolePipeline, methods, archived.recipe, archived.dataset);
const sealed = archived.run.runtime;
const sameInputs = JSON.stringify(planned.hashes.effective) === JSON.stringify(sealed.effective_input_raw_f64le_sha256)
  && JSON.stringify(planned.hashes.fitInputs) === JSON.stringify(sealed.fit_input_raw_f64le_sha256);
const check = compare(archived.dataset.evaluate.sample_ids, predictions, archived, tolerance);
console.log(JSON.stringify({
  mode: "in-n4a",
  operation: "refit and predict",
  method: archived.run.method,
  scenario: archived.run.scenario,
  sourceArchiveSha256: archived.sha256,
  datasetSha256: archived.datasetSha256,
  runtime,
  fitRows: archived.dataset.fit.x.length,
  sampleIds: archived.dataset.evaluate.sample_ids,
  predictions,
  replayedInputs: { ...planned.hashes, sameAsSealed: sameInputs },
  tolerance,
  comparisons: [{ archiveSha256: archived.sha256, role: archived.run.role, ...check }],
}, null, 2));
process.exitCode = Number(!check.passed || !sameInputs);
