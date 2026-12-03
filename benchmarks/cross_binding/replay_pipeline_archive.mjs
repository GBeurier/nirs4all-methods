/** Refit an archived JavaScript SDK recipe and compare held-out predictions. */
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { nodePipelineSDK } from "./node_pipeline_sdk.mjs";
import { sdkPredictions } from "./sdk_pipeline_prediction.mjs";
import { compare, readEvidence, verifyReference } from "./pipeline_archive_evidence.mjs";

const { values } = parseArgs({
  options: {
    "core-sdk": { type: "string" },
    "methods-sdk": { type: "string" },
    archive: { type: "string" },
    reference: { type: "string", multiple: true, default: [] },
    tolerance: { type: "string" },
  },
});

const tolerance = Number(values.tolerance);
if (!values["core-sdk"] || !values["methods-sdk"] || !values.archive
    || values.tolerance == null || !values.tolerance.trim()
    || !Number.isFinite(tolerance) || tolerance < 0) {
  throw new Error("Provide --core-sdk, --methods-sdk, --archive and a finite nonnegative --tolerance.");
}

const { core, methods, runtime } = await nodePipelineSDK(
  resolve(values["core-sdk"]), resolve(values["methods-sdk"]),
);
const loadEvidence = async path => readEvidence(core.openN4aContainer, await readFile(path));
const archived = await loadEvidence(values.archive);
const references = await Promise.all(values.reference.map(loadEvidence));
for (const reference of references) verifyReference(archived, reference);
const { fit, evaluate } = archived.dataset;
const predictions = await sdkPredictions(core.N4mRolePipeline, methods, archived.recipe, archived.dataset);
const comparisons = [archived, ...references].map(evidence => ({
  archiveSha256: evidence.sha256,
  role: evidence.run.role,
  ...compare(evaluate.sample_ids, predictions, evidence, tolerance),
}));
console.log(JSON.stringify({
  mode: "in-n4a",
  operation: "refit and predict",
  method: archived.run.method,
  scenario: archived.run.scenario,
  sourceArchiveSha256: archived.sha256,
  datasetSha256: archived.datasetSha256,
  runtime,
  fitRows: fit.x.length,
  sampleIds: evaluate.sample_ids,
  predictions,
  tolerance,
  comparisons,
}, null, 2));
process.exitCode = Number(comparisons.some(comparison => !comparison.passed));
