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

export function sdkInputPartitions(recipe, dataset) {
  if (recipe.inputProfile === undefined) return dataset;
  if (recipe.inputProfile !== "matched-float32-storage-v1") throw new Error("Unsupported SDK input profile.");
  const { fit, evaluate } = dataset;
  const materialize = (partition) => {
    if (partition.x_dtype !== "float32" || !partition.x.every(row => row.every(value => Math.fround(value) === value))) {
      throw new Error("Expected archived spectra already stored in binary32.");
    }
    return { ...partition, feature_names: partition.feature_names ?? (partition.x[0] ?? []).map((_, index) => `column-${index}`) };
  };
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

async function fittedEvaluation(N4mRolePipeline, methods, recipe, dataset) {
  const { language, inputProfile, ...config } = recipe;
  if (language !== "JavaScript") {
    throw new Error("This SDK route executes JavaScript recipes. Convert other languages explicitly.");
  }
  if (Object.keys(config).length !== 1 || !Array.isArray(config.pipeline) || !config.pipeline.length
      || config.pipeline.some(step => !step || typeof step !== "object" || typeof step.class !== "string"
        || Object.keys(step).some(key => key !== "class" && key !== "params"))) {
    throw new Error("Expected a sequential JavaScript qualification recipe with class and params steps.");
  }
  const { fit, evaluate } = sdkInputPartitions({ inputProfile }, dataset);
  const fitInput = matrix(fit);
  const evaluation = matrix(evaluate);
  if (fitInput.cols !== evaluation.cols || fitInput.featureNames.some((name, i) => name !== evaluation.featureNames[i])) {
    throw new Error("Fit and evaluation features must have the same order and names.");
  }
  const fitIds = new Set(fit.sample_ids);
  if (evaluate.sample_ids.some(id => fitIds.has(id))) {
    throw new Error("Held-out sample IDs overlap the fit partition.");
  }
  const targets = inputProfile === "matched-float32-storage-v1" ? fit.y[0].length : 1;
  if (fit.y.length !== fitInput.rows || (!inputProfile && !fit.y.every(Number.isFinite))) {
    throw new Error("Training targets do not match the qualification profile.");
  }

  const pipeline = await N4mRolePipeline.fit(config, { ...fitInput, y: fit.y }, { methods });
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


export async function sdkSpectra(N4mRolePipeline, methods, recipe, dataset) {
  const { pipeline, evaluation } = await fittedEvaluation(N4mRolePipeline, methods, recipe, dataset);
  try {
    const { X, rows, cols, featureNames } = evaluation;
    const steps = pipeline.pipeline.stepsInfo();
    const prefix = steps.slice(0, -1);
    if (!prefix.length || prefix.some(step => step.role !== "transformer" || !step.columnAligned)) {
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
