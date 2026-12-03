/** Shared SDK operation for held-out single-target qualification. */

function matrix(partition) {
  const { x, sample_ids: ids, feature_names: featureNames } = partition;
  if (x.length !== ids.length || new Set(ids).size !== ids.length
      || featureNames.length === 0 || !x.every(row => row.length === featureNames.length
        && row.every(Number.isFinite))) {
    throw new Error("Input rows, feature names or sample IDs are invalid.");
  }
  return { X: x, rows: x.length, cols: featureNames.length, featureNames };
}

export async function sdkPredictions(N4mRolePipeline, methods, recipe, { fit, evaluate }) {
  const { language, ...config } = recipe;
  if (language !== "JavaScript") {
    throw new Error("This SDK route executes JavaScript recipes. Convert other languages explicitly.");
  }
  const fitInput = matrix(fit);
  const evaluation = matrix(evaluate);
  const fitIds = new Set(fit.sample_ids);
  if (evaluate.sample_ids.some(id => fitIds.has(id))) {
    throw new Error("Held-out sample IDs overlap the fit partition.");
  }
  if (fit.y.length !== fitInput.rows || !fit.y.every(Number.isFinite)) {
    throw new Error("Expected one finite training target per fit sample.");
  }

  const pipeline = await N4mRolePipeline.fit(config, { ...fitInput, y: fit.y }, { methods });
  try {
    const output = pipeline.predict(evaluation);
    if (output.rows !== evaluation.rows || output.cols !== 1 || !output.data.every(Number.isFinite)) {
      throw new Error("The qualification profile requires one finite prediction per held-out sample.");
    }
    return Array.from(output.data);
  } finally {
    pipeline.dispose();
  }
}
