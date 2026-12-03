/** Refit an archived JavaScript SDK recipe and compare held-out predictions. */
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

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

const { openN4aContainer, N4mRolePipeline } = await import(pathToFileURL(resolve(values["core-sdk"])));
const methods = await import(pathToFileURL(resolve(values["methods-sdk"])));
const owner = "nirs4all-methods";

function requireEvidence(condition, message) {
  if (!condition) throw new Error(message);
}

function sha256(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

async function readEvidence(path) {
  const bytes = await readFile(path);
  const container = await openN4aContainer(bytes);
  try {
    const { manifest } = container.view().readability;
    const records = {};
    let datasetSha256;
    const expected = new Set(["dataset", "recipe", "run", "result"]);
    requireEvidence(manifest.artifacts.length === expected.size, "Unexpected archive member inventory.");
    for (const artifact of manifest.artifacts) {
      requireEvidence(expected.delete(artifact.kind) && artifact.owner === owner
        && artifact.content_type.id === `${owner}.pipeline-qualification.${artifact.kind}`
        && artifact.content_type.version === 1 && artifact.storage.kind === "embedded",
      `Unsupported archived record ${artifact.id}.`);
      const member = await container.readMember(artifact.storage.root_member);
      const memberSha256 = sha256(member);
      requireEvidence(artifact.identity.fingerprint_profile === "sha256.raw.v1"
        && artifact.identity.fingerprint === memberSha256,
      `Content fingerprint differs for ${artifact.id}.`);
      records[artifact.kind] = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(member));
      if (artifact.kind === "dataset") datasetSha256 = memberSha256;
    }
    requireEvidence(records.run.mode === "in-n4a", "Expected an SDK pipeline execution receipt.");
    return { ...records, datasetSha256, sha256: sha256(bytes) };
  } finally {
    container.close();
  }
}

function matrix(partition) {
  const { x, sample_ids: ids, feature_names: featureNames } = partition;
  requireEvidence(x.length === ids.length && new Set(ids).size === ids.length
    && featureNames.length > 0 && x.every(row => row.length === featureNames.length
      && row.every(Number.isFinite)),
  "Archived input rows, feature names or sample IDs are invalid.");
  return { X: x, rows: x.length, cols: featureNames.length, featureNames };
}

function compare(ids, values, evidence) {
  const outputs = evidence.result.outputs;
  requireEvidence(outputs.length === 1 && outputs[0].name === "prediction",
    "The replay profile requires one prediction output.");
  const output = outputs[0];
  const byId = new Map(output.sample_ids.map((id, i) => [id, output.values[i]]));
  requireEvidence(byId.size === ids.length && byId.size === output.sample_ids.length
    && output.values.length === output.sample_ids.length,
  "Stored prediction identities do not match the held-out input.");
  let maxAbsoluteDifference = 0;
  ids.forEach((id, index) => {
    const value = byId.get(id);
    requireEvidence(Number.isFinite(value) && Number.isFinite(values[index]),
      `Missing or invalid prediction for ${id}.`);
    maxAbsoluteDifference = Math.max(maxAbsoluteDifference, Math.abs(values[index] - value));
  });
  return { maxAbsoluteDifference, passed: maxAbsoluteDifference <= tolerance };
}

const archived = await readEvidence(values.archive);
const references = await Promise.all(values.reference.map(readEvidence));
for (const reference of references) {
  requireEvidence(reference.datasetSha256 === archived.datasetSha256,
    "The compared archive does not contain the exact same input data.");
}
const { language, ...recipe } = archived.recipe;
requireEvidence(language === "JavaScript",
  "This replay executes JavaScript SDK recipes. Import or convert other languages explicitly.");
const { fit, evaluate } = archived.dataset;
const fitInput = matrix(fit);
const evaluation = matrix(evaluate);
const fittedIds = new Set(fit.sample_ids);
requireEvidence(evaluate.sample_ids.every(id => !fittedIds.has(id)),
  "Held-out sample IDs overlap the fit partition.");
requireEvidence(fit.y.length === fitInput.rows && fit.y.every(Number.isFinite),
  "Expected one finite training target per fit sample.");

const pipeline = await N4mRolePipeline.fit({ ...recipe }, { ...fitInput, y: fit.y }, { methods });
try {
  const prediction = pipeline.predict(evaluation);
  requireEvidence(prediction.rows === evaluation.rows && prediction.cols === 1,
    "The replay profile requires one prediction per held-out sample.");
  const comparisons = [archived, ...references].map(evidence => ({
    archiveSha256: evidence.sha256,
    role: evidence.run.role,
    ...compare(evaluate.sample_ids, prediction.data, evidence),
  }));
  console.log(JSON.stringify({
    mode: "in-n4a",
    operation: "refit and predict",
    method: archived.run.method,
    scenario: archived.run.scenario,
    sourceArchiveSha256: archived.sha256,
    datasetSha256: archived.datasetSha256,
    runtime: { node: process.version, n4m: methods.version() },
    fitRows: fitInput.rows,
    sampleIds: evaluate.sample_ids,
    predictions: Array.from(prediction.data),
    tolerance,
    comparisons,
  }, null, 2));
  process.exitCode = Number(comparisons.some(comparison => !comparison.passed));
} finally {
  pipeline.dispose();
}
