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

export function foldComparison(binding, reference) {
  verifyReference(binding, reference);
  const ids = binding.dataset.fit.sample_ids;
  const left = binding.result.outputs;
  const right = reference.result.outputs;
  requireEvidence(ids.length > 0 && new Set(ids).size === ids.length
    && left.length > 0 && left.length === right.length, "Invalid archived fold counts.");
  const folds = left.map((output, i) => {
    const ranks = record => {
      const byId = new Map(record.sample_ids.map((id, row) => [id, record.values[row]]));
      requireEvidence(record.name === `fold-${i}` && record.input_partition === "fit"
        && byId.size === ids.length && byId.size === record.sample_ids.length
        && record.values.length === ids.length && ids.every(id => byId.has(id))
        && record.values.every(rank => Number.isSafeInteger(rank) && rank !== 0),
      "Invalid archived fold membership.");
      for (const sign of [-1, 1]) {
        const scope = record.values.filter(rank => Math.sign(rank) === sign)
          .map(Math.abs).sort((a, b) => a - b);
        requireEvidence(scope.length > 0 && scope.every((rank, index) => rank === index + 1),
          "Invalid archived order within fold.");
      }
      return byId;
    };
    const native = ranks(output);
    const independent = ranks(right[i]);
    return ids.map(id => ({ id, native: native.get(id), reference: independent.get(id) }));
  });
  const samples = folds.flat();
  return {
    folds,
    membershipDifferences: samples.filter(row => Math.sign(row.native) !== Math.sign(row.reference)).length,
    orderDifferences: samples.filter(row => row.native !== row.reference).length,
  };
}
