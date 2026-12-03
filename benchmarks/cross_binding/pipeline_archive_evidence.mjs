/** Read a Methods qualification receipt through Core and compare it by sample ID. */
const owner = "nirs4all-methods";

export function requireEvidence(condition, message) {
  if (!condition) throw new Error(message);
}

async function sha256(bytes) {
  return Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),
    byte => byte.toString(16).padStart(2, "0")).join("");
}

export async function readEvidence(openN4aContainer, bytes) {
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
      const memberSha256 = await sha256(member);
      requireEvidence(artifact.identity.fingerprint_profile === "sha256.raw.v1"
        && artifact.identity.fingerprint === memberSha256,
      `Content fingerprint differs for ${artifact.id}.`);
      records[artifact.kind] = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(member));
      if (artifact.kind === "dataset") datasetSha256 = memberSha256;
    }
    requireEvidence(records.run.mode === "in-n4a", "Expected an SDK pipeline execution receipt.");
    return { ...records, datasetSha256, sha256: await sha256(bytes) };
  } finally {
    container.close();
  }
}

export function predictionValues(ids, evidence) {
  const outputs = evidence.result.outputs;
  requireEvidence(outputs.length === 1 && outputs[0].name === "prediction",
    "The replay profile requires one prediction output.");
  const output = outputs[0];
  const byId = new Map(output.sample_ids.map((id, i) => [id, output.values[i]]));
  requireEvidence(byId.size === ids.length && byId.size === output.sample_ids.length
    && output.values.length === output.sample_ids.length,
  "Stored prediction identities do not match the held-out input.");
  return ids.map(id => {
    const value = byId.get(id);
    requireEvidence(Number.isFinite(value), `Missing or invalid prediction for ${id}.`);
    return value;
  });
}

export function compare(ids, values, evidence, tolerance) {
  const expected = predictionValues(ids, evidence);
  let maxAbsoluteDifference = 0;
  expected.forEach((value, index) => {
    requireEvidence(Number.isFinite(values[index]), `Missing or invalid prediction for ${ids[index]}.`);
    maxAbsoluteDifference = Math.max(maxAbsoluteDifference, Math.abs(values[index] - value));
  });
  return { maxAbsoluteDifference, passed: maxAbsoluteDifference <= tolerance };
}

export function verifyReference(archived, reference) {
  requireEvidence(reference.run.method === archived.run.method && reference.run.scenario === archived.run.scenario
    && reference.run.role === "reference", "Expected a reference archive for the same method and scenario.");
  requireEvidence(reference.datasetSha256 === archived.datasetSha256,
    "The compared archive does not contain the exact same input data.");
}
