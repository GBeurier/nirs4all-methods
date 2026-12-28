/** Read a Methods qualification receipt through Core and compare it by sample ID. */
// A qualification wire is the content-type family an owner seals its records under.
// The reader defaults to the Methods wire and accepts a host wire only when requested.
export const METHODS_WIRE = "nirs4all-methods.pipeline-qualification";
export const R_AUGMENTATION_WIRE = "nirs4all-r.sample-augmentation-qualification";
export const WASM_AUGMENTATION_WIRE = "nirs4all.wasm-sample-augmentation-qualification";
export const DAG_CLASSIFICATION_WIRE = "dag-ml.host-classification-qualification";
export const RUST_AUGMENTATION_WIRE = "nirs4all-core.rust-sample-augmentation-qualification";
export const OCTAVE_AUGMENTATION_WIRE = "dag-ml.octave-sample-augmentation-qualification";
export const CORE_MIXTURE_WIRE = "nirs4all-core.sample-mixture-qualification";
export const R_MIXTURE_WIRE = "nirs4all-r.supervised-mixture-qualification";
export const OCTAVE_MIXTURE_WIRE = "dag-ml.octave-supervised-mixture-qualification";
export const R_EXTERNAL_TRANSFORM_WIRE = "nirs4all-r.external-transform-qualification";
export const CORE_FOLD_WIRE = "nirs4all-core.sdk-fold-qualification";
export const DAG_FOLD_WIRE = "dag-ml.host-fold-qualification";
const WIRE_OWNERS = {
  [METHODS_WIRE]: "nirs4all-methods",
  [R_AUGMENTATION_WIRE]: "nirs4all-r",
  [WASM_AUGMENTATION_WIRE]: "nirs4all",
  [DAG_CLASSIFICATION_WIRE]: "dag-ml",
  [RUST_AUGMENTATION_WIRE]: "nirs4all-core",
  [OCTAVE_AUGMENTATION_WIRE]: "dag-ml",
  [CORE_MIXTURE_WIRE]: "nirs4all-core",
  [R_MIXTURE_WIRE]: "nirs4all-r",
  [OCTAVE_MIXTURE_WIRE]: "dag-ml",
  [R_EXTERNAL_TRANSFORM_WIRE]: "nirs4all-r",
  [CORE_FOLD_WIRE]: "nirs4all-core",
  [DAG_FOLD_WIRE]: "dag-ml",
};

export function requireEvidence(condition, message) {
  if (!condition) throw new Error(message);
}

async function sha256(bytes) {
  return Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),
    byte => byte.toString(16).padStart(2, "0")).join("");
}

export async function readEvidence(open_n4a_container, bytes, wire = METHODS_WIRE) {
  const owner = WIRE_OWNERS[wire];
  requireEvidence(owner !== undefined, `Unknown archive wire ${wire}.`);
  const container = await open_n4a_container(bytes);
  try {
    const { manifest } = container.view().readability;
    const records = {};
    const members = {};
    let datasetSha256;
    const expected = new Set(["dataset", "recipe", "run", "result"]);
    requireEvidence(manifest.artifacts.length === expected.size, "Unexpected archive member inventory.");
    for (const artifact of manifest.artifacts) {
      requireEvidence(expected.delete(artifact.kind) && artifact.owner === owner
        && artifact.content_type.id === `${wire}.${artifact.kind}`
        && artifact.content_type.version === 1 && artifact.storage.kind === "embedded",
      `Unsupported archived record ${artifact.id}.`);
      // A foreign wire also names its owner and schema in the record identity; the Methods wire keeps its own rules.
      requireEvidence(wire === METHODS_WIRE || (artifact.identity.owner === owner
        && artifact.identity.schema === artifact.content_type.id && artifact.identity.schema_version === 1
        && artifact.storage.member_paths.length === 1 && artifact.storage.member_paths[0] === artifact.storage.root_member),
      `Record identity differs from the ${wire} wire for ${artifact.id}.`);
      const member = await container.read_member(artifact.storage.root_member);
      const memberSha256 = await sha256(member);
      requireEvidence(artifact.identity.fingerprint_profile === "sha256.raw.v1"
        && artifact.identity.fingerprint === memberSha256,
      `Content fingerprint differs for ${artifact.id}.`);
      records[artifact.kind] = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(member));
      members[artifact.kind] = memberSha256;
      if (artifact.kind === "dataset") datasetSha256 = memberSha256;
    }
    requireEvidence(records.run.mode === "in-n4a", "Expected an SDK pipeline execution receipt.");
    return { ...records, datasetSha256, memberSha256: members, wire, sha256: await sha256(bytes) };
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
    requireEvidence(Number.isFinite(value) || (
      Array.isArray(value) && value.length > 0 && value.every(Number.isFinite)
    ), `Missing or invalid prediction for ${id}.`);
    return value;
  });
}

export function compare(ids, values, evidence, tolerance) {
  const expected = predictionValues(ids, evidence);
  let maxAbsoluteDifference = 0;
  requireEvidence(values.length === expected.length, "Observed prediction row count differs.");
  expected.forEach((value, index) => {
    const expectedRow = Array.isArray(value) ? value : [value];
    const observedRow = Array.isArray(values[index]) ? values[index] : [values[index]];
    requireEvidence(observedRow.length === expectedRow.length && observedRow.every(Number.isFinite),
      `Missing or inconsistent prediction columns for ${ids[index]}.`);
    expectedRow.forEach((target, column) => {
      maxAbsoluteDifference = Math.max(maxAbsoluteDifference, Math.abs(observedRow[column] - target));
    });
  });
  return { maxAbsoluteDifference, passed: maxAbsoluteDifference <= tolerance };
}

export function compareClassOutputs(outputs, evidence, tolerance) {
  // Labels must agree exactly; per-class fields are compared field by field.
  const stored = evidence.result.outputs;
  requireEvidence(outputs.length === stored.length && outputs.every((output, i) => {
    const expected = stored[i];
    return output.name === expected.name && output.values.length === expected.values.length
      && ["sample_ids", "classes"].every(key => output[key].length === expected[key].length
        && output[key].every((value, j) => value === expected[key][j]));
  }), "Stored classifier fields, sample IDs or class order differ.");
  let maxAbsoluteDifference = 0;
  let differentLabels = 0;
  outputs.forEach((output, i) => {
    output.values.forEach((value, row) => {
      const expected = stored[i].values[row];
      if (output.name === "prediction_labels") {
        differentLabels += Number(value !== expected);
        return;
      }
      requireEvidence(value.length === expected.length && value.every(Number.isFinite), "Invalid per-class row.");
      value.forEach((entry, column) => {
        maxAbsoluteDifference = Math.max(maxAbsoluteDifference, Math.abs(entry - expected[column]));
      });
    });
  });
  return { maxAbsoluteDifference, differentLabels, passed: differentLabels === 0 && maxAbsoluteDifference <= tolerance };
}

// Methods whose owner draws every row's second parent from one full permutation of the batch, so
// a row may be mixed with itself. Keep equal to FULL_PERMUTATION_MIXTURES in pipeline_qualification.py.
export const FULL_PERMUTATION_MIXTURES = new Set(["augmentation.mixup.mixup"]);
const MIXTURE_VALUE_TOLERANCE = 5e-7;

/** Verify one archived mixed-calibration output against the calibration rows it was mixed from. */
export function verifyMixedCalibration(output, dataset, method) {
  const permutation = FULL_PERMUTATION_MIXTURES.has(method);
  const inputs = dataset.fit;
  const ids = output.sample_ids;
  const fitIds = inputs.sample_ids;
  const fitIndices = new Map(fitIds.map((id, i) => [id, i]));
  requireEvidence(output.partition === "generated_calibration_mixture"
    && ids.length === fitIds.length && output.parent_ids.length === ids.length
    && new Set(output.parent_ids.map(pair => pair[0])).size === ids.length
    && output.parent_weights.length === ids.length && output.y.length === ids.length
    && output.y.every(Number.isFinite)
    && ids.every(id => !fitIndices.has(id) && !dataset.evaluate.sample_ids.includes(id)),
  "Invalid generated mixture partition or parent identities.");
  output.parent_ids.forEach(([first, second], i) => {
    const a = fitIndices.get(first), b = fitIndices.get(second);
    const [wa, wb] = output.parent_weights[i];
    requireEvidence(output.parent_ids[i].length === 2
      && output.parent_weights[i].length === 2 && (permutation || first !== second)
      && a !== undefined && b !== undefined && wa > 0 && wb > 0
      && Math.abs(wa + wb - 1) <= 1e-14
      && Math.abs(output.y[i] - (wa * inputs.y[a] + wb * inputs.y[b])) <= MIXTURE_VALUE_TOLERANCE
      && output.values[i].every((value, j) =>
        Math.abs(value - (wa * inputs.x[a][j] + wb * inputs.x[b][j])) <= MIXTURE_VALUE_TOLERANCE),
    "Mixed spectra or target values disagree with the recorded calibration parents.");
  });
  // Every second parent is a calibration row here, so distinct ones are each calibration row once.
  requireEvidence(!permutation || new Set(output.parent_ids.map(pair => pair[1])).size === ids.length,
    "The second parents of a mixture drawn from a full permutation must be each calibration row exactly once.");
}

export function compareSpectra(partition, values, evidence, tolerance, relativeTolerance = 0) {
  const [output] = evidence.result.outputs;
  const { axis, axis_unit: axisUnit, sample_ids: ids } = partition;
  // A dataset partition has no name and is compared with spectra; a host observation of a positional output names its kind.
  requireEvidence(evidence.result.outputs.length === 1 && output.name === (partition.name ?? "spectra")
    && output.axis_unit === axisUnit && output.axis.length === axis.length
    && output.axis.every((coordinate, i) => coordinate === axis[i])
    && output.sample_ids.length === ids.length && output.sample_ids.every((id, i) => id === ids[i])
    && output.values.length === ids.length && values.length === ids.length,
  "Stored spectra axes or sample identities differ.");
  let maxAbsoluteDifference = 0;
  let passed = true;
  output.values.forEach((row, i) => {
    requireEvidence(row.length === axis.length && values[i].length === axis.length,
      "Stored spectra width differs.");
    row.forEach((value, j) => {
      requireEvidence(Number.isFinite(value) && Number.isFinite(values[i][j]), "Nonfinite spectral value.");
      const difference = Math.abs(values[i][j] - value);
      maxAbsoluteDifference = Math.max(maxAbsoluteDifference, difference);
      passed &&= difference <= tolerance + relativeTolerance * Math.abs(value);
    });
  });
  return { maxAbsoluteDifference, passed };
}

export function verifyReference(archived, reference, scenario = archived.run.scenario) {
  // A matched case seals its live reference under its own named scenario; the dataset must still match.
  requireEvidence(reference.run.method === archived.run.method && reference.run.scenario === scenario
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

export function selectionComparison(binding, reference) {
  verifyReference(binding, reference);
  const { fit } = binding.dataset;
  const { axis, axis_unit: unit, feature_names: names, sample_ids: ids, x } = binding.dataset.evaluate;
  // Spectral selections address columns by axis coordinate. Matched cohorts store feature names
  // on both partitions instead, with the ordered mask and held-out predictions of each route.
  const byName = axis === undefined;
  const coordinates = byName ? names : axis;
  requireEvidence(Array.isArray(coordinates) && coordinates.length > 0
    && (byName
      ? names.every(name => typeof name === "string") && new Set(names).size === names.length
        && fit.feature_names.length === names.length && fit.feature_names.every((name, i) => name === names[i])
      : axis.every(Number.isFinite))
    && ids.length > 0 && new Set(ids).size === ids.length && x.length === ids.length,
  "Invalid archived selection inputs.");
  const output = record => {
    const outputs = record.result.outputs;
    const result = outputs.find(item => item.name === "selected-spectra");
    const prediction = byName ? outputs.find(item => item.name === "prediction") : undefined;
    const columns = result?.selected_columns ?? [];
    const order = result?.selection_order ?? [];
    requireEvidence(result && outputs.length === (byName ? 2 : 1)
      && result.sample_ids.length === ids.length && result.sample_ids.every((id, i) => id === ids[i])
      && columns.length > 0 && columns.every((col, i) => Number.isSafeInteger(col) && col >= 0
        && col < coordinates.length && (i === 0 || col > columns[i - 1]))
      && (byName
        ? columns.every((col, i) => result.selected_feature_names[i] === names[col])
          && result.selected_feature_names.length === columns.length
          && result.selection_mask.length === names.length
          && result.selection_mask.every((flag, col) => flag === (columns.includes(col) ? 1 : 0))
          && order.length === columns.length && [...order].sort((a, b) => a - b).every((col, i) => col === columns[i])
          && prediction.sample_ids.length === ids.length && prediction.sample_ids.every((id, i) => id === ids[i])
          && prediction.values.length === ids.length && prediction.values.every(Number.isFinite)
        : columns.length === result.selected_axis.length && result.selected_axis_unit === unit
          && columns.every((col, i) => axis[col] === result.selected_axis[i]))
      && result.values.length === ids.length
      && result.values.every((row, i) => row.length === columns.length
        && row.every((value, j) => Number.isFinite(value) && value === x[i][columns[j]])),
    "Invalid archived held-out selection output.");
    return { result, prediction, order, positions: new Map(columns.map((col, i) => [col, i])) };
  };
  const native = output(binding);
  const independent = output(reference);
  const membershipDifferences = coordinates.filter((_, col) =>
    native.positions.has(col) !== independent.positions.has(col)).length;
  return {
    ids, unit: byName ? undefined : unit, byName, membershipDifferences,
    ...(byName && {
      orderEqual: native.order.length === independent.order.length
        && native.order.every((col, i) => col === independent.order[i]),
      predictionDifference: Math.max(...native.prediction.values.map((value, i) =>
        Math.abs(value - independent.prediction.values[i]))),
    }),
    observations: ids.map((_, sample) => coordinates.map((coordinate, col) => ({
      coordinate,
      native: native.result.values[sample][native.positions.get(col)],
      reference: independent.result.values[sample][independent.positions.get(col)],
    }))),
  };
}

export function retentionComparison(binding, reference) {
  verifyReference(binding, reference);
  const ids = binding.dataset.fit.sample_ids;
  requireEvidence(ids.length > 0 && new Set(ids).size === ids.length, "Invalid archived calibration IDs.");
  const mask = record => {
    const [result] = record.result.outputs;
    requireEvidence(record.result.outputs.length === 1 && result.name === "calibration-keep-mask"
      && result.input_partition === "fit" && result.sample_ids.length === ids.length
      && result.sample_ids.every((id, i) => id === ids[i])
      && result.values.length === ids.length && result.values.every(value => typeof value === "boolean"),
    "Invalid archived calibration keep mask.");
    const retained = ids.filter((_, i) => result.values[i]);
    requireEvidence(retained.length === result.retained_ids.length
      && retained.every((id, i) => id === result.retained_ids[i]), "Invalid archived retained IDs.");
    return result.values;
  };
  const native = mask(binding);
  const independent = mask(reference);
  return {
    rows: ids.map((id, i) => ({ id, native: native[i], reference: independent[i] })),
    membershipDifferences: ids.filter((_, i) => native[i] !== independent[i]).length,
  };
}

export function classificationComparison(binding, reference, referenceScenario) {
  // A separately sealed reference returns only its declared field, while the binding may return every
  // manifest-exposed per-class field. Fields are then selected by name; otherwise they must be identical.
  verifyReference(binding, reference, referenceScenario);
  const { classes, evaluate } = binding.dataset;
  const ids = evaluate.sample_ids;
  requireEvidence(classes.length > 0 && new Set(classes).size === classes.length
    && ids.length > 0 && new Set(ids).size === ids.length && evaluate.y.length === ids.length
    && evaluate.y.every(code => Number.isSafeInteger(code) && code >= 0 && code < classes.length),
  "Invalid archived classifier class or evaluation identities.");
  const output = record => {
    const [labels, ...fields] = record.result.outputs;
    const names = fields.map(row => row.name);
    requireEvidence(labels?.name === "prediction_labels" && new Set(names).size === names.length
      && labels.values.every(value => classes.includes(value)), "Invalid archived predicted classes.");
    for (const row of record.result.outputs) {
      requireEvidence(row.sample_ids.length === ids.length && row.sample_ids.every((id, i) => id === ids[i])
        && row.classes.length === classes.length && row.classes.every((value, i) => value === classes[i])
        && row.values.length === ids.length, "Archived classification outputs have different sample IDs or class order.");
    }
    for (const numeric of fields) {
      requireEvidence(["decision_scores", "prediction_probabilities"].includes(numeric.name)
        && numeric.values.every(values => values.length === classes.length && values.every(Number.isFinite)),
      "Invalid archived per-class output.");
      if (numeric.name === "prediction_probabilities") {
        requireEvidence(numeric.values.every(values => values.every(value => value >= 0 && value <= 1)
          && Math.abs(values.reduce((sum, value) => sum + value, 0) - 1) <= 1e-12),
        "Invalid archived class probability normalization.");
      }
    }
    return { labels, fields };
  };
  const separate = referenceScenario !== undefined && referenceScenario !== binding.run.scenario;
  const independent = output(reference);
  const native = output(binding);
  const nativeFields = new Map(native.fields.map(row => [row.name, row]));
  requireEvidence((separate || nativeFields.size === independent.fields.length)
    && independent.fields.every(row => nativeFields.has(row.name)), "The compared classifier result fields differ.");
  const pairs = independent.fields.map(row => ({
    field: row.name,
    label: row.name === "decision_scores" ? "Decision score" : "Probability",
    native: nativeFields.get(row.name).values,
    reference: row.values,
    maximumAbsoluteDifference: 0,
  }));
  const observations = ids.map((_, sample) => {
    const rows = [{
      id: "Predicted class", native: native.labels.values[sample], reference: independent.labels.values[sample],
    }];
    for (const pair of pairs) {
      classes.forEach((name, column) => {
        const a = pair.native[sample][column];
        const b = pair.reference[sample][column];
        pair.maximumAbsoluteDifference = Math.max(pair.maximumAbsoluteDifference, Math.abs(a - b));
        rows.push({ id: `${pair.label} · ${name}`, native: a, reference: b });
      });
    }
    return rows;
  });
  return {
    observations, ids,
    expected: evaluate.y.map(code => classes[code]),
    membershipDifferences: ids.filter((_, i) => native.labels.values[i] !== independent.labels.values[i]).length,
    numericFields: pairs.map(({ field, maximumAbsoluteDifference }) => ({ field, maximumAbsoluteDifference })),
  };
}
