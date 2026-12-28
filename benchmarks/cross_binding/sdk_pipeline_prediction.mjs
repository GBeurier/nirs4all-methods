/** Shared calls of the JavaScript SDK (Core and Methods on WebAssembly) for held-out predictions and transformations. */

export const SDK_RUN = { sdk: "nirs4all JavaScript", entrypoint: "run" };

/**
 * Train a recipe on all the rows of `X`. The final model is the measurement. A run also needs one fold, which holds
 * out the first row. The other options are those of `dataset`.
 */
export async function fitRecipe(core, methods, pipeline, X, y, sampleIds, options) {
  if (typeof core.use_wasm !== "function") throw new Error("This Core package is earlier than 0.11. Measure the archive again on a present one.");
  core.use_wasm({ methods });
  await methods.loadModule?.();
  const retains = step => methods.manifest().methods.find(({ method_id: id }) => step.class === `n4m:${id}`)
    ?.capabilities.includes("retains_training_rows");
  const steps = pipeline.map(step => (retains(step)
    ? { ...step, params: { ...step.params, allow_training_rows_in_artifact: true } } : step));
  const folds = [{ fold_id: "fold0", train_sample_ids: sampleIds.slice(1), validation_sample_ids: sampleIds.slice(0, 1) }];
  return core.run({ pipeline: steps }, await core.dataset(X, y, { sample_ids: sampleIds, folds, ...options }));
}

/** The table of the held-out rows as the terminal model reads them: `values`, and the columns in `sources`. */
export async function transformedRows(core, model, X, sampleIds, options) {
  const [table] = await core.transform(model, { X, sample_ids: sampleIds, ...options });
  if (table.values.length !== sampleIds.length || table.sample_ids.some((id, row) => id !== sampleIds[row])
      || !table.values.every(row => row.every(Number.isFinite))) {
    throw new Error("The transform must give one finite row for each held-out sample.");
  }
  return table;
}

/** The fitted Methods steps of a model, in the order of the recipe: the node, the method and the N4ME bytes. */
export async function fittedSteps(core, model) {
  const container = await core.open_n4a_container(await core.export(model));
  try {
    const members = container.view().readability.manifest.members.map(({ path }) => path);
    const bundle = JSON.parse(new TextDecoder().decode(container.member("dagml/model.json"))).execution_bundle;
    return bundle.refit_artifacts.map(({ node_id: node, artifact }) => {
      const { method_id: methodId, artifact_sha256: sha256 } = artifact.native_estimator_descriptor;
      return { node, methodId, n4me: container.member(members.find(path => path.endsWith(`/${sha256}.bin`))) };
    }).sort((a, b) => Number(a.node.split(".").at(-1)) - Number(b.node.split(".").at(-1)));
  } finally {
    container.close();
  }
}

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
  return { XTarget: fit.sample_ids.map(id => x[rows.get(id)]) };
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

/** The step inputs and the dataset operands for a target domain whose row i is paired with calibration row i. */
function pairedDomain(fit, featureNames, { XTarget }) {
  return { step: { fit_inputs: { target_domain: "reference" } }, operands: { domains: { reference: {
    mode: "paired", feature_ids: featureNames, rows: Object.fromEntries(fit.sample_ids.map((id, row) => [id, XTarget[row]])),
  } } } };
}

async function fittedEvaluation(core, methods, recipe, dataset) {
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
  const { featureNames } = fitInput;
  const { step, operands } = fitInputs ? pairedDomain(fit, featureNames, fitInputs) : {};
  const pipeline = config.pipeline.map((one, index) => (index ? one : { ...one, ...step }));
  const model = await fitRecipe(core, methods, pipeline, fit.x, fit.y, fit.sample_ids, { feature_names: featureNames, operands });
  return { model, evaluation: { ...evaluation, sampleIds: evaluate.sample_ids }, targets };
}

export async function sdkPredictions(core, methods, recipe, dataset) {
  const { model, evaluation: { X, sampleIds, featureNames }, targets } = await fittedEvaluation(core, methods, recipe, dataset);
  const { y_pred: values } = await core.predict(model, { X, sample_ids: sampleIds, feature_names: featureNames });
  if (values.length !== sampleIds.length || !values.every(row => (targets === 1 ? Number.isFinite(row)
    : row.length === targets && row.every(Number.isFinite)))) {
    throw new Error("Prediction rows and columns do not match the qualification profile.");
  }
  return values;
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

export async function sdkSpectra(core, methods, recipe, dataset) {
  const { model, evaluation: { X, cols, sampleIds, featureNames } } = await fittedEvaluation(core, methods, recipe, dataset);
  const prefix = recipe.pipeline.slice(0, -1).map(step => methods.manifest().methods
    .find(({ method_id: id }) => step.class === `n4m:${id}`));
  const qualifiedAxis = prefix.length === 1 && (recipe.inputProfile === PAIRED_SPECTRA_PROFILE
    || (recipe.inputProfile === ARCHIVED_SPECTRA_PROFILE
      && preservesAomAxis(recipe.pipeline[0], dataset.fit, dataset.evaluate)));
  if (!prefix.length || prefix.some(method => !method.roles.includes("transformer")
      || (!qualifiedAxis && !method.capabilities.includes("column_aligned")))) {
    throw new Error("The same-axis profile requires a column-aligned preprocessing prefix.");
  }
  const { values } = await transformedRows(core, model, X, sampleIds, { feature_names: featureNames });
  if (values.some(row => row.length !== cols)) throw new Error("The transform must retain the held-out feature axis.");
  return values;
}

/**
 * Returns the held-out positional output of a one-transformer recipe, with the width that Core states.
 *
 * The rows as the terminal model reads them are the result; nothing is labelled from the evaluation axis. The output
 * carries the archived kind and the one-based output order, and no axis claim.
 */
export async function sdkPositionalOutput(core, methods, recipe, dataset) {
  const kind = recipe.outputKind;
  if (!isPositionalProfile(recipe.inputProfile) || !Object.hasOwn(POSITIONAL_OUTPUT_UNITS, kind)) {
    throw new Error("Expected a positional recipe naming one of the SDK's positional output kinds.");
  }
  if (recipe.pipeline?.length !== 2) throw new Error("The positional profile requires one transformer before the terminal learner.");
  const { model, evaluation: { X, sampleIds, featureNames } } = await fittedEvaluation(core, methods, recipe, dataset);
  const { values, sources: [{ columns: width }] } = await transformedRows(core, model, X, sampleIds, { feature_names: featureNames });
  if (values.some(row => row.length !== width)) throw new Error("The transform must give rows of the width that Core states.");
  return {
    name: kind, sample_ids: sampleIds, axis: Array.from({ length: width }, (_, i) => i + 1),
    axis_unit: POSITIONAL_OUTPUT_UNITS[kind], axis_provenance: "One-based output order", shape: [values.length, width],
    values, ownerOutputWidth: width,
  };
}

// Methods that declare the `axis` fit input, fitted on archived spectra with their declared axis and
// unit. Core states the output axis and unit with the transformed rows; nothing is labelled from the
// held-out partition.
export const NAMED_AXIS_PROFILE = "archived-python-sdk-named-axis-spectra-v1";

/** Returns the held-out spectra output record, with the owner's output axis and unit. */
export async function sdkNamedAxisSpectra(core, methods, recipe, dataset) {
  const { inputProfile, config } = recipeConfig(recipe);
  const { fit, evaluate } = dataset;
  const unit = fit?.axis_unit;
  const binary32 = ({ x, x_dtype: dtype }) => [undefined, "float32"].includes(dtype)
    && x.every(row => row.every(value => Math.fround(value) === value));
  const native = inputProfile === NATIVE_BINARY64_NAMED_AXIS_PROFILE;
  const accepts = native
    ? ({ x, x_dtype: dtype }) => dtype === "float64" && x.every(row => row.every(Number.isFinite))
    : binary32;
  if (!isNamedAxisProfile(inputProfile) || Object.keys(dataset).length !== 2 || typeof unit !== "string" || !unit || evaluate.axis_unit !== unit
      || fit.axis.length !== evaluate.axis.length || fit.axis.some((value, i) => value !== evaluate.axis[i])
      || (native && fit.y !== undefined) || !accepts(fit) || !accepts(evaluate)
      || evaluate.sample_ids.some(id => fit.sample_ids.includes(id))) {
    throw new Error("Expected a named-axis recipe and one declared axis and unit with spectra in the profile's stated precision.");
  }
  const y = fit.y === undefined ? fit.x.map((_, row) => [row])
    : fit.y.map(value => (Array.isArray(value) ? value : [value]).map(Math.fround));
  const columns = { wavelengths: fit.axis, unit };
  const model = await fitRecipe(core, methods, config.pipeline, fit.x, y, fit.sample_ids, columns);
  const { values, sources: [source] } = await transformedRows(core, model, evaluate.x, evaluate.sample_ids, columns);
  if (source.coordinates?.length !== values[0].length) throw new Error("Core states no output axis for this transform.");
  return {
    name: "spectra", sample_ids: evaluate.sample_ids, axis: source.coordinates, axis_unit: source.unit,
    axis_provenance: "Output axis of the fitted steps (Core transform)", shape: [values.length, source.columns], values,
  };
}

// Per-class outputs of a final classifier, in output order after the labels,
// with the Methods manifest capability that exposes each one.
const CLASS_FIELDS = [
  ["decision_scores", "decision_function"],
  ["prediction_probabilities", "predict_proba"],
];
export const CLASS_CODE_PROFILE = "matched-float32-class-codes-v1";

/**
 * Fit a one-classifier recipe on archived class codes and return the held-out
 * labels and every per-class output that the method's manifest entry exposes.
 */
export async function sdkClassifications(core, methods, recipe, dataset) {
  const { language, inputProfile, ...config } = recipe;
  if (language !== "JavaScript" || inputProfile !== CLASS_CODE_PROFILE || Object.keys(config).length !== 1
      || !Array.isArray(config.pipeline) || config.pipeline.length !== 1
      || Object.keys(config.pipeline[0]).some(key => key !== "class" && key !== "params")) {
    throw new Error("Expected a one-classifier JavaScript class-code recipe.");
  }
  const methodId = config.pipeline[0].class.replace(/^n4m:/, "");
  await methods.loadModule?.();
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
  const { featureNames, X, rows, cols } = evaluation;
  const model = await fitRecipe(core, methods, config.pipeline, fit.x, fit.y, fit.sample_ids, { feature_names: featureNames, task_type: "classification" });
  const ids = evaluate.sample_ids;
  const predicted = await core.predict(model, { X, sample_ids: ids, feature_names: featureNames });
  const labels = predicted.y_pred.map(Number);
  if (labels.length !== rows || !labels.every(code => codes.includes(code))) throw new Error("Invalid predicted class codes.");
  const outputs = [{ name: "prediction_labels", sample_ids: ids, classes, values: labels.map(code => classes[code]) }];
  for (const [name, capability] of CLASS_FIELDS) {
    if (!entry.capabilities.includes(capability)) continue;
    let values;
    if (capability === "predict_proba") {
      if (predicted.class_names.some((code, i) => Number(code) !== codes[i])) throw new Error("The probabilities do not keep the archived class-code order.");
      values = predicted.y_proba;
    } else {
      // A run gives labels and probabilities. The decision scores come from the fitted state of its model.
      const [state] = await fittedSteps(core, model);
      const classifier = methods.NativeEstimator.fromN4me(state.n4me);
      try {
        const { data } = classifier.decisionFunction({ data: Float64Array.from(X.flat()), rows, cols });
        values = Array.from({ length: rows }, (_, i) => Array.from(data.slice(i * codes.length, (i + 1) * codes.length)));
      } finally {
        classifier.dispose();
      }
    }
    if (values.length !== rows || !values.every(row => row.length === codes.length && row.every(Number.isFinite))) throw new Error(`Invalid ${name} shape.`);
    outputs.push({ name, sample_ids: ids, classes, values });
  }
  return outputs;
}
