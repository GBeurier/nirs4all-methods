/** Shared SDK operation for held-out single-target qualification. */
import { createHash } from "node:crypto";
import { readFile, realpath } from "node:fs/promises";
import { dirname, join } from "node:path";
import { pathToFileURL } from "node:url";

export async function nodePipelineSDK(corePath, methodsPath) {
  const methodsEntry = await realpath(methodsPath);
  const hash = async path => createHash("sha256").update(await readFile(path)).digest("hex");
  const [core, methods, coreSdkModuleSha256, methodsModuleSha256, methodsWasmSha256] = await Promise.all([
    import(pathToFileURL(corePath)), import(pathToFileURL(methodsEntry)), hash(corePath),
    hash(methodsEntry), hash(join(dirname(methodsEntry), "n4m.wasm")),
  ]);
  await methods.loadModule();
  return { core, methods, runtime: {
    node: process.version, n4m: methods.version(), coreSdkModuleSha256,
    methodsModuleSha256, methodsWasmSha256,
  } };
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

export async function sdkPredictions(N4mRolePipeline, methods, recipe, { fit, evaluate }) {
  const { language, ...config } = recipe;
  if (language !== "JavaScript") {
    throw new Error("This SDK route executes JavaScript recipes. Convert other languages explicitly.");
  }
  if (Object.keys(config).length !== 1 || !Array.isArray(config.pipeline) || !config.pipeline.length
      || config.pipeline.some(step => !step || typeof step !== "object" || typeof step.class !== "string"
        || Object.keys(step).some(key => key !== "class" && key !== "params"))) {
    throw new Error("Expected a sequential JavaScript qualification recipe with class and params steps.");
  }
  const fitInput = matrix(fit);
  const evaluation = matrix(evaluate);
  if (fitInput.cols !== evaluation.cols || fitInput.featureNames.some((name, i) => name !== evaluation.featureNames[i])) {
    throw new Error("Fit and evaluation features must have the same order and names.");
  }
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
