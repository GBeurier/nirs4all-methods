/** Shared Core SDK operations for held-out predictions and same-axis transformations. */

function matrix(partition) {
  const { x, sample_ids: ids, feature_names: featureNames } = partition;
  if (!ids.length || x.length !== ids.length || new Set(ids).size !== ids.length
      || featureNames.length === 0 || !x.every(row => row.length === featureNames.length
        && row.every(Number.isFinite))) {
    throw new Error("Input rows, feature names or sample IDs are invalid.");
  }
  return { X: x, rows: x.length, cols: featureNames.length, featureNames };
}

// Spectra stored in binary32 by a Python SDK transform run. The fit gets the
// targets of that run: the archived responses as the SDK holds them (binary32),
// or the row-ordinal bookkeeping target it uses when the dataset has none.
export const ARCHIVED_SPECTRA_PROFILE = "archived-python-sdk-spectra-v1";
export const PAIRED_SPECTRA_PROFILE = "archived-python-sdk-paired-spectra-v1";
// Archived outputs that state no axis: the held-out rows of a width-changing transform, or component scores,
// numbered from one in the owner's output order. Units as the Python SDK states them
// (spectral_replay_evidence.POSITIONAL_OUTPUT_UNITS).
export const POSITIONAL_PROFILE = "archived-python-sdk-positional-v1";
export const NATIVE_BINARY64_PROFILE = "native-binary64-spectra-v1";
export const NATIVE_BINARY64_POSITIONAL_PROFILE = "native-binary64-positional-v1";
export const NATIVE_BINARY64_NAMED_AXIS_PROFILE = "native-binary64-named-axis-v1";
export const isPositionalProfile = profile => [POSITIONAL_PROFILE, NATIVE_BINARY64_POSITIONAL_PROFILE].includes(profile);
export const isNamedAxisProfile = profile => [NAMED_AXIS_PROFILE, NATIVE_BINARY64_NAMED_AXIS_PROFILE].includes(profile);
export const POSITIONAL_OUTPUT_UNITS = {
  component_scores: "component index",
  wavelet_coefficients: "coefficient index",
  wavelet_features: "feature index",
  filter_bank_features: "feature index",
  positional_features: "feature index",
  ordinal_bin_indices: "feature index",
};

function pairedTarget(fit, evaluate, domain) {
  if (!domain || ![domain.source_sample_ids, domain.sample_ids, domain.x, domain.axis].every(Array.isArray)) {
    throw new Error("The paired transform requires archived target-domain spectra and sample IDs.");
  }
  const { source_sample_ids: ids, sample_ids: targetIds, x, axis, axis_unit: unit } = domain;
  const rows = new Map(ids.map((id, row) => [id, row]));
  const cols = fit.x[0].length;
  if (rows.size !== ids.length || new Set(targetIds).size !== ids.length || targetIds.length !== ids.length
      || ids.length !== fit.sample_ids.length || ids.length !== x.length
      || fit.sample_ids.some(id => !rows.has(id))
      || axis.length !== cols || unit !== fit.axis_unit || unit !== evaluate.axis_unit
      || axis.some((value, col) => value !== fit.axis[col] || value !== evaluate.axis[col])
      || !x.every(row => row.length === cols && row.every(value => Number.isFinite(value) && Math.fround(value) === value))) {
    throw new Error("Expected paired binary32 spectra on the archived axes and one target row per calibration ID.");
  }
  const data = Float64Array.from(fit.sample_ids.flatMap(id => x[rows.get(id)]));
  return { XTarget: { data, rows: ids.length, cols } };
}

export function sdkInputPartitions(recipe, dataset) {
  if (recipe.inputProfile === undefined) return dataset;
  const paired = recipe.inputProfile === PAIRED_SPECTRA_PROFILE;
  const archived = recipe.inputProfile === ARCHIVED_SPECTRA_PROFILE || recipe.inputProfile === POSITIONAL_PROFILE || paired;
  const native = [NATIVE_BINARY64_PROFILE, NATIVE_BINARY64_POSITIONAL_PROFILE].includes(recipe.inputProfile);
  if (!archived && !native && recipe.inputProfile !== "matched-float32-storage-v1") throw new Error("Unsupported SDK input profile.");
  const { fit, evaluate } = dataset;
  const materialize = (partition) => {
    if (native) {
      if (partition.x_dtype !== "float64" || !partition.x.every(row => row.every(Number.isFinite))) {
        throw new Error("Expected finite native binary64 spectra.");
      }
    } else if (partition.x_dtype !== "float32" || !partition.x.every(row => row.every(value => Math.fround(value) === value))) {
      throw new Error("Expected archived spectra already stored in binary32.");
    }
    return { ...partition, feature_names: partition.feature_names ?? (partition.x[0] ?? []).map((_, index) => `column-${index}`) };
  };
  if (native) {
    if (fit.y !== undefined) throw new Error("The native transform profile has no measured target.");
    return { fit: { ...materialize(fit), y: fit.x.map((_, row) => [row]) }, evaluate: materialize(evaluate) };
  }
  if (archived) {
    const y = fit.y === undefined ? fit.x.map((_, row) => [row])
      : fit.y.map(value => (Array.isArray(value) ? value : [value]).map(Math.fround));
    if (y.length !== fit.x.length || !y.every(row => row.length === y[0].length && row.every(Number.isFinite))) {
      throw new Error("Expected one finite archived target row per calibration spectrum.");
    }
    return { fit: { ...materialize(fit), y }, evaluate: materialize(evaluate),
      ...(paired && { fitInputs: pairedTarget(fit, evaluate, dataset.target_domain) }) };
  }
  const targets = fit.y[0]?.length;
  if (!targets || !fit.y.every(row => Array.isArray(row) && row.length === targets
      && row.every(value => Number.isFinite(value) && Number.isFinite(Math.fround(value))))) {
    throw new Error("Expected equally wide finite binary32 target rows.");
  }
  return {
    fit: { ...materialize(fit), y: fit.y.map(row => row.map(Math.fround)) },
    evaluate: materialize(evaluate),
  };
}

function recipeConfig(recipe) {
  const { language, inputProfile, outputKind, ...config } = recipe;
  if (language !== "JavaScript") {
    throw new Error("This SDK route executes JavaScript recipes. Convert other languages explicitly.");
  }
  if (Object.keys(config).length !== 1 || !Array.isArray(config.pipeline) || !config.pipeline.length
      || config.pipeline.some(step => !step || typeof step !== "object" || typeof step.class !== "string"
        || Object.keys(step).some(key => key !== "class" && key !== "params"))) {
    throw new Error("Expected a sequential JavaScript qualification recipe with class and params steps.");
  }
  if ((outputKind !== undefined) !== isPositionalProfile(inputProfile)) {
    throw new Error("A positional recipe names its output kind, and no other recipe does.");
  }
  return { inputProfile, config };
}

async function fittedEvaluation(N4mRolePipeline, methods, recipe, dataset) {
  const { inputProfile, config } = recipeConfig(recipe);
  const { fit, evaluate, fitInputs } = sdkInputPartitions({ inputProfile }, dataset);
  const fitInput = matrix(fit);
  const evaluation = matrix(evaluate);
  if (fitInput.cols !== evaluation.cols || fitInput.featureNames.some((name, i) => name !== evaluation.featureNames[i])) {
    throw new Error("Fit and evaluation features must have the same order and names.");
  }
  const fitIds = new Set(fit.sample_ids);
  if (evaluate.sample_ids.some(id => fitIds.has(id))) {
    throw new Error("Held-out sample IDs overlap the fit partition.");
  }
  const targets = inputProfile ? fit.y[0].length : 1;
  if (fit.y.length !== fitInput.rows || (!inputProfile && !fit.y.every(Number.isFinite))) {
    throw new Error("Training targets do not match the qualification profile.");
  }

  const pipeline = await N4mRolePipeline.fit(config, { ...fitInput, y: fit.y, fitInputs }, { methods });
  return { pipeline, evaluation, targets };
}

export async function sdkPredictions(N4mRolePipeline, methods, recipe, dataset) {
  const { pipeline, evaluation, targets } = await fittedEvaluation(N4mRolePipeline, methods, recipe, dataset);
  try {
    const output = pipeline.predict(evaluation);
    if (output.rows !== evaluation.rows || output.cols !== targets || !output.data.every(Number.isFinite)) {
      throw new Error("Prediction rows and columns do not match the qualification profile.");
    }
    if (targets === 1) return Array.from(output.data);
    return Array.from({ length: output.rows }, (_, row) => (
      Array.from(output.data.slice(row * targets, (row + 1) * targets))
    ));
  } finally {
    pipeline.dispose();
  }
}

function preservesAomAxis(step, fit, evaluate) {
  const { op_kinds, param_offsets, op_params, gating_mode } = step.params ?? {};
  // Identity and the zero-padded centered first difference share each input position.
  return step.class === "n4m:aom_pop.aom_preprocessing"
    && JSON.stringify(op_kinds) === "[0,15]" && JSON.stringify(param_offsets) === "[0,0,1]"
    && JSON.stringify(op_params) === "[1]" && ["hard", "soft"].includes(gating_mode)
    && fit.axis_unit === evaluate.axis_unit && fit.axis.length === evaluate.axis.length
    && fit.axis.length === fit.x[0].length
    && fit.axis.every((value, col) => Number.isFinite(value) && value === evaluate.axis[col]);
}

export async function sdkSpectra(N4mRolePipeline, methods, recipe, dataset) {
  const { pipeline, evaluation } = await fittedEvaluation(N4mRolePipeline, methods, recipe, dataset);
  try {
    const { X, rows, cols, featureNames } = evaluation;
    const steps = pipeline.pipeline.stepsInfo();
    const prefix = steps.slice(0, -1);
    const qualifiedAxis = prefix.length === 1 && (recipe.inputProfile === PAIRED_SPECTRA_PROFILE
      || (recipe.inputProfile === ARCHIVED_SPECTRA_PROFILE
        && preservesAomAxis(recipe.pipeline[0], dataset.fit, dataset.evaluate)));
    if (!prefix.length || prefix.some(step => step.role !== "transformer" || (!qualifiedAxis && !step.columnAligned))) {
      throw new Error("The same-axis profile requires a column-aligned preprocessing prefix.");
    }
    const output = pipeline.pipeline.transform({ data: Float64Array.from(X.flat()), rows, cols }, featureNames);
    if (output.rows !== rows || output.cols !== cols || !output.data.every(Number.isFinite)) {
      throw new Error("The transform must retain the held-out row and feature axes.");
    }
    return Array.from({ length: rows }, (_, i) => Array.from(output.data.slice(i * cols, (i + 1) * cols)));
  } finally {
    pipeline.dispose();
  }
}

/**
 * Returns the held-out positional output of a one-transformer recipe, with the width its owner states.
 *
 * The owner's own pipeline transform is the result; nothing is labelled from the evaluation axis. The output
 * carries the archived kind and the one-based output order, and no axis claim.
 */
export async function sdkPositionalOutput(N4mRolePipeline, methods, recipe, dataset) {
  const kind = recipe.outputKind;
  if (!isPositionalProfile(recipe.inputProfile) || !Object.hasOwn(POSITIONAL_OUTPUT_UNITS, kind)) {
    throw new Error("Expected a positional recipe naming one of the SDK's positional output kinds.");
  }
  const { pipeline, evaluation } = await fittedEvaluation(N4mRolePipeline, methods, recipe, dataset);
  try {
    const { X, rows, cols, featureNames } = evaluation;
    const steps = pipeline.pipeline.stepsInfo();
    if (steps.length !== 2 || steps[0].role !== "transformer" || steps[1].role !== "regressor") {
      throw new Error("The positional profile requires one transformer before the terminal learner.");
    }
    const width = steps[0].nFeaturesOut;
    const output = pipeline.pipeline.transform({ data: Float64Array.from(X.flat()), rows, cols }, featureNames);
    if (output.rows !== rows || output.cols !== width || !output.data.every(Number.isFinite)) {
      throw new Error("The transform must give one finite row per held-out sample and the width its owner states.");
    }
    return {
      name: kind, sample_ids: dataset.evaluate.sample_ids, axis: Array.from({ length: width }, (_, i) => i + 1),
      axis_unit: POSITIONAL_OUTPUT_UNITS[kind], axis_provenance: "One-based output order", shape: [rows, width],
      values: Array.from({ length: rows }, (_, i) => Array.from(output.data.slice(i * width, (i + 1) * width))),
      ownerOutputWidth: width,
    };
  } finally {
    pipeline.dispose();
  }
}

// Methods that declare the `axis` fit input, fitted on archived spectra with their declared axis and
// unit. Core's typed fitSpectra/transformSpectra state the output axis and unit from the fitted
// Methods state; nothing is labelled from the held-out partition.
export const NAMED_AXIS_PROFILE = "archived-python-sdk-named-axis-spectra-v1";

/** Returns the held-out spectra output record, with the owner's output axis and unit. */
export async function sdkNamedAxisSpectra(N4mRolePipeline, methods, recipe, dataset) {
  const { inputProfile, config } = recipeConfig(recipe);
  const { fit, evaluate } = dataset;
  const unit = fit?.axis_unit;
  const binary32 = ({ x, x_dtype: dtype }) => [undefined, "float32"].includes(dtype)
    && x.every(row => row.every(value => Math.fround(value) === value));
  const native = inputProfile === NATIVE_BINARY64_NAMED_AXIS_PROFILE;
  const accepts = native
    ? ({ x, x_dtype: dtype }) => dtype === "float64" && x.every(row => row.every(Number.isFinite))
    : binary32;
  if (!isNamedAxisProfile(inputProfile) || typeof N4mRolePipeline.fitSpectra !== "function"
      || Object.keys(dataset).length !== 2 || typeof unit !== "string" || !unit || evaluate.axis_unit !== unit
      || fit.axis.length !== evaluate.axis.length || fit.axis.some((value, i) => value !== evaluate.axis[i])
      || (native && fit.y !== undefined) || !accepts(fit) || !accepts(evaluate)
      || evaluate.sample_ids.some(id => fit.sample_ids.includes(id))) {
    throw new Error("Expected a named-axis recipe and one declared axis and unit with spectra in the profile's stated precision.");
  }
  const typed = ({ sample_ids: sampleIds, x: X }) => ({ sampleIds, X, axis: fit.axis, axisUnit: unit });
  const y = fit.y === undefined ? fit.x.map((_, row) => [row])
    : fit.y.map(value => (Array.isArray(value) ? value : [value]).map(Math.fround));
  const pipeline = await N4mRolePipeline.fitSpectra(config, { ...typed(fit), y }, { methods });
  try {
    const out = pipeline.transformSpectra(typed(evaluate));
    if (!out.X.every(Number.isFinite)) throw new Error("The transformed spectra must be finite.");
    return {
      name: "spectra", sample_ids: out.sampleIds, axis: Array.from(out.axis), axis_unit: out.axisUnit,
      axis_provenance: "Methods fitted state (typed Core transformSpectra)", shape: [out.rows, out.cols],
      values: Array.from({ length: out.rows }, (_, i) => Array.from(out.X.slice(i * out.cols, (i + 1) * out.cols))),
      axis_steps: out.axisSteps,
    };
  } finally {
    pipeline.dispose();
  }
}

// Per-class outputs of a final classifier, in output order after the labels,
// with the Methods manifest capability that exposes each one.
const CLASS_FIELDS = [
  ["decision_scores", "decision_function", "decisionFunction"],
  ["prediction_probabilities", "predict_proba", "predictProba"],
];
export const CLASS_CODE_PROFILE = "matched-float32-class-codes-v1";

/**
 * Fit a one-classifier recipe on archived class codes and return the held-out
 * labels and every per-class output that the method's manifest entry exposes.
 */
export async function sdkClassifications(N4mRolePipeline, methods, recipe, dataset) {
  const { language, inputProfile, ...config } = recipe;
  if (language !== "JavaScript" || inputProfile !== CLASS_CODE_PROFILE || Object.keys(config).length !== 1
      || !Array.isArray(config.pipeline) || config.pipeline.length !== 1
      || Object.keys(config.pipeline[0]).some(key => key !== "class" && key !== "params")) {
    throw new Error("Expected a one-classifier JavaScript class-code recipe.");
  }
  const methodId = config.pipeline[0].class.replace(/^n4m:/, "");
  const entry = methods.manifest().methods.find(item => item.method_id === methodId);
  if (!entry?.roles.includes("classifier") || !entry.capabilities.includes("predict_labels")) {
    throw new Error(`${methodId} is not a label-predicting classifier in the Methods manifest.`);
  }
  const { classes, fit, evaluate } = dataset;
  const codes = classes.map((_, code) => code);
  const partition = ({ x, sample_ids: ids, y }) => {
    if (!x.every(row => row.every(value => Number.isFinite(value) && Math.fround(value) === value))
        || y.length !== ids.length || !y.every(code => Number.isSafeInteger(code) && code >= 0 && code < classes.length)) {
      throw new Error("Expected binary32 spectra and archived class codes.");
    }
    return { ...matrix({ x, sample_ids: ids, feature_names: (x[0] ?? []).map((_, i) => `column-${i}`) }), y };
  };
  const fitInput = partition(fit);
  const evaluation = partition(evaluate);
  if (new Set(classes).size !== classes.length || codes.some(code => !fit.y.includes(code))
      || fitInput.cols !== evaluation.cols || evaluate.sample_ids.some(id => fit.sample_ids.includes(id))) {
    throw new Error("Invalid class order, fit coverage, feature width or held-out identities.");
  }
  const pipeline = await N4mRolePipeline.fit(config, { ...fitInput, y: fit.y }, { methods });
  try {
    const fitted = pipeline.pipeline.classes();
    if (fitted.length !== codes.length || fitted.some((code, i) => code !== codes[i])
        || pipeline.pipeline.labelNames() !== undefined) {
      throw new Error("The fitted classifier does not keep the archived class-code order.");
    }
    const { labels, rows } = pipeline.predict(evaluation);
    if (rows !== evaluation.rows || labels.length !== rows || !labels.every(code => codes.includes(code))) {
      throw new Error("Invalid predicted class codes.");
    }
    const ids = evaluate.sample_ids;
    const outputs = [{ name: "prediction_labels", sample_ids: ids, classes, values: labels.map(code => classes[code]) }];
    const X = { data: Float64Array.from(evaluation.X.flat()), rows, cols: evaluation.cols };
    for (const [name, capability, operation] of CLASS_FIELDS) {
      if (!entry.capabilities.includes(capability)) continue;
      const out = pipeline.pipeline[operation](X, evaluation.featureNames);
      if (out.rows !== rows || out.cols !== classes.length || !out.data.every(Number.isFinite)) {
        throw new Error(`Invalid ${name} shape.`);
      }
      const values = Array.from({ length: rows }, (_, i) => Array.from(out.data.slice(i * out.cols, (i + 1) * out.cols)));
      outputs.push({ name, sample_ids: ids, classes, values });
    }
    return outputs;
  } finally {
    pipeline.dispose();
  }
}
