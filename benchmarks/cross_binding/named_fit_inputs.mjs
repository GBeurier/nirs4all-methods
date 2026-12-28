/**
 * Materialize an archived Python SDK regression with named Methods fit inputs for `run` of the JavaScript SDK
 * (`fit_inputs` of the step, `operands` of the dataset).
 *
 * The recipe is one Methods role step plus the archived effective fit operands:
 *   fit_inputs.blocks          block sizes from the archived learner params   -> fitInputs.blocks
 *   fit_inputs.feature_groups  column groups from the archived learner params -> fitInputs.featureGroups
 *   fit_inputs.sample_weight   the weights the archived final estimator received
 *                              (verified Python SDK refit replay)              -> fitInputs.sampleWeight
 *   fit_inputs.X_target        "target_domain": the archived calibration sidecar rows
 *                              (dataset.target_domain.x)                       -> fitInputs.XTarget
 *   na_policy "ignore"         archived JSON null spectra become binary64 NaN
 * Nothing is inferred: every value is read from the sealed recipe or dataset, checked, and hashed.
 *
 * This module has no Node-only dependency: the Node replay tools and the documentation page
 * (staged next to sdk_pipeline_prediction.mjs) run the same validation and materialization, and
 * fingerprint the operands with Web Crypto.
 */

import { fitRecipe, fittedSteps } from "./sdk_pipeline_prediction.mjs";

export const NAMED_FIT_INPUT_PROFILE = "archived-python-sdk-named-fit-inputs-v1";

// Archived Python fit-input name -> [Core/Methods JS fitInputs key, Methods manifest input].
export const FIT_INPUT_NAMES = {
  blocks: ["blocks", "blocks"],
  feature_groups: ["featureGroups", "feature_groups"],
  sample_weight: ["sampleWeight", "sample_weight"],
  X_target: ["XTarget", "target_domain"],
};

/** SHA-256 of the values as little-endian binary64, whatever the platform byte order. */
export async function hashBinary64(values) {
  const data = new DataView(new ArrayBuffer(values.length * 8));
  values.forEach((value, index) => data.setFloat64(index * 8, value, true));
  const digest = await crypto.subtle.digest("SHA-256", data);
  return Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, "0")).join("");
}

/** Fingerprint the operands that `materialize` returns, in the order the sealed run records them. */
export async function fingerprint({ effective, fitInputs }) {
  const digests = async group => Object.fromEntries(
    await Promise.all(Object.entries(group).map(async ([name, values]) => [name, await hashBinary64(values)])));
  return { effective: await digests(effective), fitInputs: await digests(fitInputs) };
}

/** True when the fingerprints equal those that a sealed run recorded (`run.runtime`). */
export function sameSealedInputs(hashes, runtime) {
  return JSON.stringify(hashes.effective) === JSON.stringify(runtime?.effective_input_raw_f64le_sha256)
    && JSON.stringify(hashes.fitInputs) === JSON.stringify(runtime?.fit_input_raw_f64le_sha256);
}

function fail(message) {
  throw new Error(`Named fit inputs: ${message}`);
}

function uniqueIds(ids, label) {
  if (!Array.isArray(ids) || !ids.length || !ids.every(id => typeof id === "string" && id)
      || new Set(ids).size !== ids.length) {
    fail(`${label} sample IDs must be distinct non-empty strings.`);
  }
  return new Set(ids);
}

// Archived binary32 spectra as row-major binary64. JSON null is a missing value only under
// na_policy "ignore"; it becomes NaN (never Number(null) === 0).
function binary32Matrix(rows, cols, allowMissing, label) {
  if (!Array.isArray(rows) || !rows.length) fail(`${label} has no rows.`);
  const data = new Float64Array(rows.length * cols);
  let missing = 0;
  rows.forEach((row, r) => {
    if (!Array.isArray(row) || row.length !== cols) fail(`${label} row ${r} does not have ${cols} values.`);
    row.forEach((value, c) => {
      if (value === null && allowMissing) {
        data[r * cols + c] = Number.NaN;
        missing += 1;
      } else if (typeof value === "number" && Number.isFinite(value) && Math.fround(value) === value) {
        data[r * cols + c] = value;
      } else {
        fail(`${label}[${r}][${c}] is not a finite binary32 value${allowMissing ? " or null" : ""}.`);
      }
    });
  });
  return { data, rows: rows.length, cols, missing };
}

function safeIntegers(values, label, length) {
  if (!Array.isArray(values) || (length !== undefined && values.length !== length)
      || !values.every(Number.isSafeInteger)) {
    fail(`${label} must be ${length ?? "an array of"} safe integers.`);
  }
  return values.slice();
}

/** Split a sealed recipe into its Core role config and named-input declarations. */
export function namedRecipe(recipe) {
  const { language, inputProfile, pipeline, fit_inputs: named = {}, na_policy: naPolicy, ...rest } = recipe ?? {};
  if (language !== "JavaScript" || inputProfile !== NAMED_FIT_INPUT_PROFILE || Object.keys(rest).length
      || !Array.isArray(pipeline) || pipeline.length !== 1
      || typeof pipeline[0]?.class !== "string" || !pipeline[0].class.startsWith("n4m:")
      || Object.keys(pipeline[0]).some(key => key !== "class" && key !== "params")
      || !named || typeof named !== "object" || Array.isArray(named)
      || (naPolicy !== undefined && naPolicy !== "ignore")) {
    fail("expected a one-step JavaScript recipe of the named-fit-input profile.");
  }
  const unknown = Object.keys(named).filter(name => !(name in FIT_INPUT_NAMES));
  if (unknown.length) fail(`unknown fit inputs ${JSON.stringify(unknown)}.`);
  return { config: { pipeline }, named, allowMissing: naPolicy === "ignore", methodId: pipeline[0].class.slice(4) };
}

/**
 * Check the named inputs against the executing Methods manifest: every supplied input must be
 * consumed by the method, and every input it requires (besides y) must be supplied.
 */
export function checkManifest(entry, named) {
  if (!entry?.roles?.includes("regressor") || !entry.capabilities?.includes("predict")) {
    fail(`${entry?.method_id} is not a predicting regressor in the Methods manifest.`);
  }
  const supplied = new Set(Object.keys(named).map(name => FIT_INPUT_NAMES[name][1]));
  for (const input of supplied) {
    if (!["required", "optional"].includes(entry.inputs?.[input])) {
      fail(`${entry.method_id} does not consume the ${input} fit input.`);
    }
  }
  const missing = Object.entries(entry.inputs ?? {})
    .filter(([name, level]) => name !== "y" && level === "required" && !supplied.has(name)).map(([name]) => name);
  if (missing.length) fail(`${entry.method_id} requires the ${missing.join(", ")} fit input.`);
}

/** Materialize the fit and held-out operands of a named-input recipe from its archived dataset. */
export function materialize(recipe, dataset, manifestEntry) {
  const { config, named, allowMissing, methodId } = namedRecipe(recipe);
  if (manifestEntry) checkManifest(manifestEntry, named);
  const { fit, evaluate } = dataset ?? {};
  if (fit?.x_dtype !== "float32" || evaluate?.x_dtype !== "float32") fail("expected archived binary32 spectra.");
  const fitIds = uniqueIds(fit.sample_ids, "Fit");
  const heldOut = uniqueIds(evaluate.sample_ids, "Held-out");
  if ([...heldOut].some(id => fitIds.has(id))) fail("held-out sample IDs overlap the fit partition.");
  const cols = fit.x?.[0]?.length;
  if (!Number.isSafeInteger(cols) || cols < 1) fail("fit spectra have no columns.");
  const X = binary32Matrix(fit.x, cols, allowMissing, "fit.x");
  const evaluation = binary32Matrix(evaluate.x, cols, allowMissing, "evaluate.x");
  if (X.rows !== fit.sample_ids.length || evaluation.rows !== evaluate.sample_ids.length) {
    fail("spectra rows do not match their sample IDs.");
  }
  if (allowMissing && X.missing + evaluation.missing === 0) fail('na_policy "ignore" without archived missing values.');
  // The Python SDK holds numeric targets in binary32.
  const targets = fit.y?.[0]?.length;
  if (!Array.isArray(fit.y) || fit.y.length !== X.rows || !Number.isSafeInteger(targets) || targets < 1
      || !fit.y.every(row => Array.isArray(row) && row.length === targets
        && row.every(value => typeof value === "number" && Number.isFinite(Math.fround(value))))) {
    fail("expected equally wide finite binary32 target rows.");
  }
  const y = fit.y.map(row => row.map(Math.fround));
  const fitInputs = {};
  const operands = {};
  for (const [name, value] of Object.entries(named)) {
    const [key] = FIT_INPUT_NAMES[name];
    if (name === "blocks") {
      const sizes = safeIntegers(value, "blocks");
      if (!sizes.length || sizes.some(size => size < 1) || sizes.reduce((a, b) => a + b, 0) !== cols) {
        fail(`block sizes ${JSON.stringify(sizes)} do not partition ${cols} columns.`);
      }
      fitInputs[key] = sizes;
      operands[name] = sizes;
    } else if (name === "feature_groups") {
      const groups = safeIntegers(value, "feature_groups", cols);
      if (groups.some(group => group < 0)) fail("feature groups must be nonnegative.");
      fitInputs[key] = groups;
      operands[name] = groups;
    } else if (name === "sample_weight") {
      if (!Array.isArray(value) || value.length !== X.rows
          || !value.every(weight => typeof weight === "number" && Number.isFinite(weight) && weight >= 0)
          || !value.some(weight => weight > 0)) {
        fail("sample_weight must hold one finite nonnegative weight per fit row.");
      }
      fitInputs[key] = Float64Array.from(value);
      operands[name] = value;
    } else {
      const domain = dataset.target_domain;
      if (value !== "target_domain" || !domain || Object.keys(domain).some(k => !["sample_ids", "x"].includes(k))) {
        fail('X_target must name the archived "target_domain" calibration sidecar.');
      }
      const domainIds = uniqueIds(domain.sample_ids, "Target-domain");
      if ([...domainIds].some(id => fitIds.has(id) || heldOut.has(id))) fail("target-domain IDs overlap the partitions.");
      const target = binary32Matrix(domain.x, cols, false, "target_domain.x");
      if (target.rows !== domain.sample_ids.length) fail("target-domain rows do not match their sample IDs.");
      fitInputs[key] = { data: target.data, rows: target.rows, cols };
      operands[name] = target.data;
    }
  }
  if (dataset.target_domain !== undefined && !("X_target" in named)) fail("the dataset carries an unused target domain.");
  const featureNames = Array.from({ length: cols }, (_, i) => `column-${i}`);
  return {
    methodId, config,
    fit: { X: X.data, rows: X.rows, cols, featureNames, y, fitInputs },
    evaluation: { X: evaluation.data, rows: evaluation.rows, cols, featureNames },
    targets,
    // The raw binary64 operands the sealed run fingerprints; `fingerprint` hashes them.
    operands: { effective: { x_train: X.data, y_train: y.flat(), x_eval: evaluation.data }, fitInputs: operands },
    missingValues: { fit: X.missing, evaluate: evaluation.missing },
  };
}

/**
 * Admit a local dataset in place of the archived one. It must materialize under the same recipe, so
 * it carries the names the recipe's fit inputs need (a target-domain sidecar for `X_target`, block
 * sizes or feature groups that fit its columns) with distinct sample identities. Sample weights are
 * attached to the archived calibration rows, so a recipe with weights admits only those rows, in
 * their archived order: new weights are never inferred for other samples.
 */
export function checkLocalDataset(recipe, archived, local, manifestEntry) {
  const planned = materialize(recipe, local, manifestEntry);
  if ("sample_weight" in namedRecipe(recipe).named
      && JSON.stringify(local.fit.sample_ids) !== JSON.stringify(archived?.fit?.sample_ids)) {
    fail("the archived sample weights belong to the archived calibration rows; the local fit sample IDs must be those IDs in that order.");
  }
  return planned;
}

/** The fit inputs of the step in the recipe language, and the operands of the dataset that they name. */
function stepInputs({ fitInputs, featureNames }, sampleIds) {
  const { blocks, featureGroups, sampleWeight, XTarget } = fitInputs;
  const byName = (names, values) => Object.fromEntries(names.map((name, i) => [name, values[i]]));
  const step = {
    ...(blocks && { blocks }),
    ...(featureGroups && { feature_groups: { features: byName(featureNames, featureGroups) } }),
    ...(sampleWeight && { sample_weight: { metadata: "sample_weight" } }),
    ...(XTarget && { target_domain: "reference" }),
  };
  const operands = {
    ...(sampleWeight && { metadata: { sample_weight: byName(sampleIds, sampleWeight) } }),
    ...(XTarget && { domains: { reference: { mode: "independent", feature_ids: featureNames, rows: Object.fromEntries(
      Array.from({ length: XTarget.rows }, (_, i) => [`target:${i + 1}`, Array.from(XTarget.data.slice(i * XTarget.cols, (i + 1) * XTarget.cols))])) } } }),
  };
  return { step: Object.keys(step).length ? { fit_inputs: step } : {}, operands: Object.keys(operands).length ? operands : undefined };
}

/** Train with the SDK and predict the ordered held-out rows. */
export async function namedInputPredictions(core, methods, recipe, dataset) {
  // The manifest that checks the named inputs needs the loaded module.
  if (typeof methods.loadModule === "function") await methods.loadModule();
  const entry = methods.manifest().methods.find(item => item.method_id === namedRecipe(recipe).methodId);
  const materialized = materialize(recipe, dataset, entry);
  const planned = { ...materialized, hashes: await fingerprint(materialized.operands) };
  const { config: { pipeline: [learner] }, fit, evaluation, targets } = planned;
  const { featureNames } = fit;
  const rows = ({ X: data, rows: count, cols }) => ({ data, rows: count, cols });
  const { step, operands } = stepInputs(fit, dataset.fit.sample_ids);
  const model = await fitRecipe(core, methods, [{ ...learner, ...step }], rows(fit), fit.y, dataset.fit.sample_ids, { feature_names: featureNames, operands });
  const { y_pred: values } = await core.predict(model, { X: rows(evaluation), sample_ids: dataset.evaluate.sample_ids, feature_names: featureNames });
  if (values.length !== evaluation.rows || !values.every(row => (targets === 1 ? Number.isFinite(row)
    : row.length === targets && row.every(Number.isFinite)))) {
    throw new Error("Prediction rows and columns do not match the archived held-out partition.");
  }
  return { values, planned, steps: (await fittedSteps(core, model)).map(({ methodId }) => methodId) };
}
