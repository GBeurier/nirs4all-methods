import { archiveTransport } from "./archive-transport.mjs";

const host = document.querySelector("#pipeline-replay");
const root = new URL(host.dataset.root, document.baseURI);
const target = document.querySelector("#pipeline-controls");
const feedback = document.querySelector("#pipeline-status");
const query = new URLSearchParams(location.search);
const method = query.get("method");
const initialScenario = query.get("scenario");

const { archiveHref, fetchFile, enableDownloads } = archiveTransport(
  root, host.dataset.archiveEncoding, host.dataset.receiptEncoding
);
enableDownloads(host, message => { feedback.textContent = message; });

// A case replays on the runtime that measured its WASM archive: the packaged default (runtime/) unless it names
// a registered one (wasmRuntime, packaged at runtimes/<id>/ and listed in runtimes/index.json).
const RUNTIME_ID = /^[a-z0-9][a-z0-9._-]{0,63}$/;
const RUNTIME_DIGESTS = ["coreSdkModuleSha256", "coreWasmModuleSha256", "coreWasmSha256", "methodsModuleSha256", "methodsWasmSha256"];
let runtimeRegistry;

function runtimeUrl(id, path) {
  if (id !== undefined && !(typeof id === "string" && RUNTIME_ID.test(id))) throw new Error("Invalid WASM replay runtime id.");
  return new URL(`${id === undefined ? "runtime" : `runtimes/${id}`}/${path}`, root);
}
const loadCore = id => import(runtimeUrl(id, "core/src/index.js"));
const loadMethods = id => import(runtimeUrl(id, "methods/index.js"));

// The packaged runtime must be the build the saved run recorded, not merely a directory with the right name.
async function requireMeasuredRuntime(id, record, evidence) {
  if (id === undefined) return;
  runtimeRegistry ??= fetchFile("runtimes/index.json").then(response => response.json())
    .catch(error => { runtimeRegistry = undefined; throw error; });
  const { runtimes } = await runtimeRegistry;
  const registered = runtimes && Object.hasOwn(runtimes, id) ? runtimes[id].assets : undefined;
  evidence.requireEvidence(registered && RUNTIME_DIGESTS.every(key => registered[key] === record.run.runtime?.[key]),
    "The saved WASM run was not measured on the runtime packaged for this scenario.");
}

// The route fits role pipelines from X and y. A named fit-input archive also needs archived operands (blocks,
// feature groups, sample weights, a target domain). They are materialized, checked and fingerprinted by
// named_fit_inputs.mjs, the module the Node replay runs, staged next to the other qualification modules.
// The archive is replayed only when that module is packaged, its recipe passes the same checks and its operands
// reproduce the fingerprints that the saved run recorded; otherwise the archived predictions are only verified.
const NAMED_FIT_INPUT_PROFILE = "archived-python-sdk-named-fit-inputs-v1";
const namedInputs = () => import(new URL("named_fit_inputs.mjs", root));
async function replayBlocker(replay) {
  if (replay.recipe.inputProfile !== NAMED_FIT_INPUT_PROFILE) return undefined;
  const refusal = reason => `The archived predictions are verified. This run refits with named fit inputs, which this page cannot replay: ${reason} Use the Node named fit-input replay.`;
  let named;
  try {
    named = await namedInputs();
  } catch {
    return refusal("this preview does not package the named fit-input operations.");
  }
  try {
    const hashes = await named.fingerprint(named.materialize(replay.recipe, replay.dataset).operands);
    if (!named.sameSealedInputs(hashes, replay.run.runtime)) {
      return refusal("its archived operands do not reproduce the fit-input fingerprints of the saved run.");
    }
  } catch (error) {
    return refusal(error.message);
  }
  return undefined;
}

// Fit with the named inputs and predict the held-out rows. The archived dataset must hand Core exactly the
// operands that the saved run fingerprinted; a local dataset differs by design and was admitted on its names.
async function namedPredictions(N4mRolePipeline, methods, replay, dataset, local, evidence) {
  const named = await namedInputs();
  const { values, planned } = await named.namedInputPredictions(N4mRolePipeline, methods, replay.recipe, dataset);
  evidence.requireEvidence(local || named.sameSealedInputs(planned.hashes, replay.run.runtime),
    "The named fit inputs differ from those that the saved run fingerprinted.");
  return values;
}

function observedValues(partition) {
  if (partition.y === undefined) return undefined;
  if (!Array.isArray(partition.y) || partition.y.length !== partition.sample_ids.length || !partition.y.every(Number.isFinite)) {
    throw new Error("Expected one finite observed value per evaluation sample.");
  }
  return partition.y;
}

function firstResponse(values) {
  if (!Array.isArray(values?.[0])) return values;
  const width = values[0].length;
  if (!width || !values.every(row => Array.isArray(row) && row.length === width && row.every(Number.isFinite))) {
    throw new Error("Expected a complete matrix of finite archived responses.");
  }
  return values.map(row => row[0]);
}

function archivedPrediction(evidence, stack = false) {
  const outputs = evidence.result.outputs;
  const [output] = stack ? outputs.filter(block => block.name === "heldout_prediction") : outputs;
  if ((!stack && outputs.length !== 1) || output?.name !== (stack ? "heldout_prediction" : "prediction")) {
    throw new Error("Expected one archived prediction block.");
  }
  return { ...evidence, result: { outputs: [{ ...output, name: "prediction" }] } };
}

function recordedComparatorLabel(entry, run) {
  const scenario = entry.scenarios?.find(item => item.id === run.id);
  if (run.standaloneControl) return "Standalone control";
  if (scenario?.canonicalReferenceOperand === "reference") {
    return entry.canonicalReference?.kind === "native" ? "n4m C++ reference" : "Scientific reference";
  }
  return "Recorded comparator";
}

// A host receipt states, for every host archive, the wire its owner sealed it under (the Methods wire when none is
// named) and the comparison made against the primary archive. Two receipts carry it: spectral-hosts.json beside a
// spectral case, and the matched-receipt.json of a classification case (R and GNU Octave through DAG-ML). A host
// archive is opened only under the wire its receipt declares: never by trying wires until one opens, because
// readability is not eligibility. These archives are results only; the page verifies and compares them and never runs
// R or Octave.
const hostReceipts = new Map();

// The runs a case's host receipt declares, by archive path (relative to the qualification root) and by run id. Each
// run keeps the receipt record it belongs to (its comparisons and, for a classification host, its recorded replay).
// A matched receipt holds one record per host and names archives relative to the method folder, not its own folder.
function hostRecord(item) {
  const matched = !item.spectralHostReceipt && item.kind === "classification" ? item.matchedReceipt : undefined;
  const path = item.spectralHostReceipt ?? matched;
  const none = { byPath: new Map(), byId: new Map(), comparisons: [] };
  if (!path) return Promise.resolve(none);
  if (!hostReceipts.has(path)) {
    hostReceipts.set(path, fetchFile(path).then(response => response.json()).catch(error => {
      hostReceipts.delete(path);
      throw new Error(`The host receipt ${path} cannot be read. ${error.message}`);
    }));
  }
  return hostReceipts.get(path).then(receipt => {
    const records = matched ? (Array.isArray(receipt?.hosts) ? receipt.hosts : [])
      : (Array.isArray(receipt) ? receipt : []).map(entry => entry?.[1])
        .filter(value => value?.id === (item.archiveScenario ?? item.id));
    if (!records.length) return none;
    const base = matched ? new URL("../", new URL(path, root)) : new URL(path, root);
    const runs = records.flatMap(record => (record.runs ?? []).map(run => {
      const archive = new URL(run.archive, base);
      if (!archive.href.startsWith(root.href)) throw new Error("Invalid qualification asset path.");
      return { run, path: archive.href.slice(root.href.length), record };
    }));
    return { byPath: Map.groupBy(runs, item => item.path), byId: new Map(runs.map(item => [item.run.id, item])),
      comparisons: records.flatMap(record => record.comparisons ?? []) };
  });
}

// Open one archive of a case under the wire its host receipt declares for it. An archive the receipt declares twice
// under different wires is refused: there is no single wire to read it under.
async function readCaseArchive(evidence, openN4aContainer, item, path) {
  let wire = evidence.METHODS_WIRE;
  if (path !== item.native && path !== item.reference) {
    const declared = new Set(((await hostRecord(item)).byPath.get(path) ?? []).map(({ run }) => run.wire ?? evidence.METHODS_WIRE));
    if (declared.size > 1) throw new Error(`The host receipt declares ${path} under more than one wire.`);
    wire = [...declared][0] ?? wire;
  }
  return evidence.readEvidence(openN4aContainer, await (await fetchFile(path)).arrayBuffer(), wire);
}

// Generated calibration rows of an SDK that names its own rows: the lineage rule compares them to the primary archive's
// by origin row, never by the SDK-local generated ID. Only the documented storage normalization is applied: binary32
// rounding, and only when the receipt states it.
const LINEAGE_COMPARISON = "sdk_generated_rows_vs_portable";

// Structural equality of two parsed JSON values: objects by their keys, whatever their order; arrays by position.
function sameJson(left, right) {
  if (left === null || right === null || typeof left !== "object" || typeof right !== "object") return left === right;
  const keys = Object.keys(left);
  return Array.isArray(left) === Array.isArray(right) && keys.length === Object.keys(right).length
    && keys.every(key => Object.hasOwn(right, key) && sameJson(left[key], right[key]));
}

// The archive is the measured host operand only if it records the runtime its verified host receipt states (SDK
// revision, Methods build, seed, provenance): a resealed archive of the same method and dataset is another run, even
// when its rounded result still agrees. The names of the differing fields are shown, never their values.
function requireStatedRuntime(evidence, operand, run) {
  const recorded = operand.run.runtime;
  const stated = run.runtime;
  const isRecord = value => value !== null && typeof value === "object" && !Array.isArray(value);
  evidence.requireEvidence(isRecord(recorded) && isRecord(stated) && sameJson(recorded, stated),
    `The archive records another runtime than its host receipt states${isRecord(recorded) && isRecord(stated)
      ? ` (${[...new Set([...Object.keys(recorded), ...Object.keys(stated)])]
        .filter(key => !sameJson(recorded[key], stated[key])).join(", ")})` : ""}.`);
}

function lineageOperand(evidence, primary, operand, run, comparison) {
  const need = evidence.requireEvidence;
  need(operand.run.method === primary.run.method && operand.run.scenario === primary.run.scenario
    && operand.run.role === run.role && operand.run.mode === run.mode,
  "The archive is another method, scenario or role than its host receipt states.");
  requireStatedRuntime(evidence, operand, run);
  need(operand.datasetSha256 === primary.datasetSha256, "The archive does not contain the exact same input data.");
  need(comparison.left_archive_sha256 === primary.sha256,
    "The host receipt compares the archive with a different primary archive.");
  // A receipt that also states the digest of the host archive (right_archive_sha256) must state the opened one; the
  // R sample-augmentation receipts do not state it, and none is required.
  need(comparison.right_archive_sha256 === undefined || comparison.right_archive_sha256 === operand.sha256,
    "The host receipt states another digest for the archive.");
  need(comparison.metric === "elementwise_allclose" && Number.isFinite(comparison.atol) && Number.isFinite(comparison.rtol)
    && typeof comparison.right_rounded_to_binary32 === "boolean", "The host receipt states an unsupported comparison rule.");
  const { fit, evaluate } = primary.dataset;
  const rows = fit.sample_ids.length;
  const [left] = primary.result.outputs;
  const mixture = left.partition === "generated_calibration_mixture";
  const [generated, ...extraGenerated] = operand.result.outputs.filter(output => output.partition === left.partition);
  const heldout = operand.result.outputs.filter(output => output.partition !== left.partition);
  need(generated !== undefined && extraGenerated.length === 0 && heldout.length <= 1
    && (!mixture || heldout.length === 1)
    && heldout.every(output => ["evaluate", "held_out"].includes(output.partition)
      && sameJson(output.sample_ids, evaluate.sample_ids) && output.values.length === evaluate.sample_ids.length),
  "The host archive has unexpected generated or held-out output roles.");
  const right = mixture && generated.parent_weights === undefined
    ? { ...generated, parent_weights: generated.primary_weights?.map(weight => [weight, 1 - weight]) }
    : generated;
  const own = new Set([...fit.sample_ids, ...evaluate.sample_ids]);
  need(right.name === "spectra"
    && right.axis_unit === fit.axis_unit && right.axis.length === fit.axis.length
    && right.axis.every((value, i) => value === fit.axis[i])
    && right.sample_ids.length === rows && new Set(right.sample_ids).size === rows
    && right.sample_ids.every(id => !own.has(id))
    && right.values.length === rows && right.values.every(row => row.length === fit.axis.length && row.every(Number.isFinite)),
  "The generated rows have a different axis, unit or sample identity.");
  let matchedRows;
  if (mixture) {
    need(Array.isArray(right.parent_ids) && Array.isArray(right.parent_weights) && Array.isArray(right.y)
      && sameJson(right.parent_ids, left.parent_ids) && sameJson(right.parent_weights, left.parent_weights)
      && sameJson(right.y, left.y), "The generated mixture has different parents, weights or targets.");
    evidence.verifyMixedCalibration(right, primary.dataset, primary.run.method);
    matchedRows = left.parent_ids.map((_, i) => i);
  } else {
    need(right.origin_ids.length === rows && right.origin_ids.every((id, i) => id === fit.sample_ids[i])
      && right.origin_sample_indices.length === rows && right.origin_sample_indices.every((index, i) => index === i)
      && right.y.length === rows && right.y.every((value, i) => value === fit.y[i]),
    "The generated rows do not keep the calibration origins or inherited targets.");
    const byOrigin = new Map(right.origin_ids.map((id, i) => [id, i]));
    matchedRows = left.origin_ids.map(id => byOrigin.get(id));
  }
  const store = comparison.right_rounded_to_binary32 ? Math.fround : value => value;
  let maxAbsoluteDifference = 0;
  let passed = true;
  left.values.forEach((row, i) => {
    const matched = right.values[matchedRows[i]];
    need(matched !== undefined, "A primary generated row has no matching row in this archive.");
    row.forEach((value, j) => {
      const other = store(matched[j]);
      maxAbsoluteDifference = Math.max(maxAbsoluteDifference, Math.abs(value - other));
      passed &&= Math.abs(value - other) <= comparison.atol + comparison.rtol * Math.abs(other);
    });
  });
  need(maxAbsoluteDifference === comparison.max_abs_error && (comparison.status === "pass") === passed,
    "The measured difference disagrees with the host receipt.");
  return { maxAbsoluteDifference, passed, rows, normalized: comparison.right_rounded_to_binary32,
    rowAt: index => right.sample_ids[matchedRows[index]] };
}

// What a verified classification host archive states about its typed result, and the limit of that claim.
function classificationHostSummary({ fields, tolerance, passed }) {
  const parts = fields.map(field => field.different_labels !== undefined
    ? `${field.different_labels} different predicted labels`
    : `${field.field.replaceAll("_", " ")} max |Δ| ${field.maximum_absolute_difference.toExponential(1)}`);
  return `${parts.join(", ")} against the primary Python SDK archive (rule ${tolerance.toExponential(0)}${passed ? "" : ", outside the rule"})`
    + " · results-only DAG-ML archive: its fitted state is not replayed here and the browser runs no R or Octave";
}

// The one run of the case's host receipt that declares this archive, with the record it belongs to.
async function declaredHostRun(evidence, item, path) {
  const [declared, ...more] = (await hostRecord(item)).byPath.get(path) ?? [];
  evidence.requireEvidence(declared !== undefined && more.length === 0,
    "The host receipt does not declare this archive exactly once.");
  return declared;
}

// A classification host archive (R or GNU Octave through DAG-ML, sealed under the owner's wire) is the measured result of
// its receipt run only if it records what the receipt states: its method, the scenario, role and mode of the receipt
// record, its runtime, the exact input data of the primary archive, and the digest the recorded replay names. Its typed
// result is then compared with the primary archive's field by field (labels exactly, per-class fields under the
// receipt's tolerance, as the stage compared them) and must reproduce the recorded comparison. The archive is a result:
// the page replays nothing, and the replay the lane recorded for it is not re-run.
function classificationHostOperand(evidence, primary, operand, { run, record }) {
  const need = evidence.requireEvidence;
  const [comparison, ...more] = (record.comparisons ?? []).filter(item => item.left === run.id);
  need(comparison !== undefined && more.length === 0, "The host receipt states no single comparison for the archive.");
  need(operand.run.method === primary.run.method && operand.run.scenario === record.id
    && operand.run.role === run.role && operand.run.mode === run.mode,
  "The archive is another method, scenario, role or mode than its host receipt states.");
  requireStatedRuntime(evidence, operand, run);
  need(operand.datasetSha256 === primary.datasetSha256 && comparison.dataset_sha256 === primary.datasetSha256
    && operand.recipe.source_case?.dataset_sha256 === operand.datasetSha256,
  "The archive does not contain the exact same input data.");
  need(comparison.right_archive_sha256 === primary.sha256,
    "The host receipt compares the archive with a different primary archive.");
  need(record.replay?.archive_sha256 === operand.sha256, "The host receipt records another digest for the archive.");
  const tolerance = comparison.tolerance;
  need(Number.isFinite(tolerance) && tolerance >= 0, "The host receipt states an unsupported comparison rule.");
  const archived = operand.result.outputs;
  need(archived.length === primary.result.outputs.length && new Set(archived.map(output => output.name)).size === archived.length,
    "The archive stores other fields than the primary archive.");
  const fields = primary.result.outputs.map(expected => {
    const output = archived.find(candidate => candidate.name === expected.name);
    const same = key => output?.[key]?.length === expected[key].length && expected[key].every((value, i) => output[key][i] === value);
    need(same("sample_ids") && same("classes") && output.values.length === expected.values.length,
      `The ${expected.name} field has other sample IDs, class order or rows than the primary archive.`);
    if (expected.name === "prediction_labels") {
      const different = expected.values.filter((label, i) => label !== output.values[i]).length;
      return { field: expected.name, different_labels: different, passed: different === 0 };
    }
    let maximum = 0;
    let passed = true;
    expected.values.forEach((row, i) => {
      need(Array.isArray(row) && row.length === expected.classes.length && output.values[i].length === row.length
        && row.every(Number.isFinite) && output.values[i].every(Number.isFinite), `Invalid ${expected.name} row.`);
      row.forEach((value, j) => {
        const difference = Math.abs(output.values[i][j] - value);
        maximum = Math.max(maximum, difference);
        passed &&= difference <= tolerance + tolerance * Math.abs(value);
      });
    });
    return { field: expected.name, maximum_absolute_difference: maximum, atol: tolerance, rtol: tolerance, passed };
  });
  need(sameJson(fields, comparison.fields) && comparison.status === (fields.every(field => field.passed) ? "pass" : "fail"),
    "The measured difference disagrees with the host receipt.");
  const numeric = fields.filter(field => field.maximum_absolute_difference !== undefined);
  const labelsOutput = archived.find(output => output.name === "prediction_labels");
  return { fields, tolerance, passed: comparison.status === "pass",
    differentLabels: fields.find(field => field.different_labels !== undefined)?.different_labels ?? 0,
    maxAbsoluteDifference: numeric.length ? Math.max(...numeric.map(field => field.maximum_absolute_difference)) : undefined,
    // The archived typed result of one held-out sample (the label and every per-class field, in the archived class order).
    resultAt: index => [`${labelsOutput.sample_ids[index]} · ${labelsOutput.values[index]}`,
      ...archived.filter(output => output !== labelsOutput).map(output =>
        `${output.name.replaceAll("_", " ")} ${output.classes.map((name, j) => `${name} ${output.values[index][j].toPrecision(4)}`).join(", ")}`)
    ].join(" · ") };
}

function diagnostics(label, executionLabel, partition, predictions, references, comparisons) {
  const actual = observedValues(partition);
  const observations = partition.sample_ids.map((id, index) => ({
    id, observed: actual?.[index], prediction: predictions[index], reference: references?.[index],
    residual: actual && actual[index] - predictions[index],
    referenceResidual: actual && references && actual[index] - references[index],
    residualDifference: actual && references && references[index] - predictions[index],
  }));
  const rmse = values => values && actual && Math.sqrt(actual.reduce((sum, y, i) => sum + (y - values[i]) ** 2 / actual.length, 0));
  const score = rmse(predictions);
  const referenceScore = rmse(references);
  return { label, executionLabel, observations, rmse: score, referenceRmse: referenceScore, comparisons,
    rmseDifference: score === undefined || referenceScore === undefined ? undefined : score - referenceScore };
}

async function start(entry) {
  const defaultRun = entry.cases.find(item => item.wasmReplay || item.language === "JavaScript") ?? entry.cases[0];
  let selected = entry.cases.find(item => item.id === initialScenario)?.id ?? defaultRun.id;
  let status = "Loading archived pipeline runs…";
  let busy = true;
  let archive, local, result, ui;
  const scenarios = entry.cases.map(({ id, label }) => ({ id, label }));
  const sdk = scenario => Promise.all([
    loadCore(scenario.wasmRuntime), loadMethods(scenario.wasmRuntime),
    import(new URL("sdk_pipeline_prediction.mjs", root)), import(new URL("pipeline_archive_evidence.mjs", root)),
  ]);
  const render = () => {
    const scenario = entry.cases.find(item => item.id === selected);
    const canRun = archive?.replay.recipe.language === "JavaScript" && !archive.blocker;
    const bindingLabel = { Python: "Python SDK archive", R: "R SDK archive" }[scenario.language] ?? "WASM archive";
    const props = { scenarios, selected, status, busy, canRun, result, sourceName: local?.name,
      archives: [[bindingLabel, scenario.native], [`${recordedComparatorLabel(entry, scenario)} archive`, scenario.reference],
        ...(scenario.variantArchives ?? []).map(({ label, path }) => [label, path]),
        ...(scenario.libraryArchives ?? []).map(({ label, path }) => [label, path]),
      ].map(([label, path]) => ({ label, href: archiveHref(path) })),
      onSelect: load, onRun: run, onDataset: setDataset, onDownloadDataset: downloadDataset };
    if (ui) ui.update(props);
    else ui = window.Nirs4allUIBrowser.mountPipelineReplay(target, props);
  };

  async function load(id) {
    selected = id;
    busy = true;
    archive = local = result = undefined;
    status = "Loading archived pipeline runs…";
    render();
    try {
      const scenario = entry.cases.find(item => item.id === id);
      const [{ openN4aContainer }, , , evidence] = await sdk(scenario);
      const [saved, reference] = await Promise.all([scenario.native, scenario.reference].map(async path =>
        evidence.readEvidence(openN4aContainer, await (await fetchFile(path)).arrayBuffer())));
      evidence.requireEvidence(saved.run.method === method && saved.run.scenario === (scenario.archiveScenario ?? id),
        "The stored run does not belong to this method and dataset.");
      evidence.verifyReference(saved, reference);
      const replay = scenario.wasmReplay
        ? await evidence.readEvidence(openN4aContainer, await (await fetchFile(scenario.wasmReplay)).arrayBuffer())
        : saved;
      // A replay belongs to the recorded run by its scenario or by the digest of the exact archive it refit
      // (a named fit-input run records `input_archive_sha256`), and always by the same dataset.
      evidence.requireEvidence(replay === saved || (replay.recipe.language === "JavaScript"
        && replay.run.role === "binding" && replay.run.method === saved.run.method
        && (replay.run.scenario === saved.run.scenario || replay.run.runtime?.input_archive_sha256 === saved.sha256)
        && replay.datasetSha256 === saved.datasetSha256),
      "The WASM binding archive does not match the recorded method, scenario and inputs.");
      await requireMeasuredRuntime(scenario.wasmRuntime, replay, evidence);
      const stack = scenario.kind === "stack";
      if (stack) evidence.requireEvidence(saved.sha256 === scenario.archiveSha256.native
        && reference.sha256 === scenario.archiveSha256.reference, "Stack archive fingerprint differs from the verified comparison.");
      const stored = saved.dataset.evaluate;
      const partition = { ...stored, y: firstResponse(stored.y) };
      evidence.predictionValues(partition.sample_ids, archivedPrediction(saved, stack));
      const referenceValues = evidence.predictionValues(
        partition.sample_ids, archivedPrediction(reference, stack),
      );
      archive = { saved, reference, replay, referenceValues, scenario, blocker: await replayBlocker(replay) };
      status = replay.recipe.language === "JavaScript" ? archive.blocker ?? "Ready to replay the saved WASM pipeline."
        : `Results verified. Use the ${saved.recipe.language} SDK to rerun this pipeline.`;
    } catch (error) {
      status = `Cannot load comparison runs. ${error.message}`;
    } finally {
      busy = false;
      render();
    }
  }

  async function setDataset(file) {
    busy = true;
    status = "Reading local dataset…";
    render();
    try {
      const dataset = JSON.parse(await file.text());
      if (!dataset?.fit || !dataset?.evaluate || !Array.isArray(dataset.evaluate.sample_ids)) {
        throw new Error("Use the input template with fit and evaluate partitions.");
      }
      observedValues({ ...dataset.evaluate, y: firstResponse(dataset.evaluate.y) });
      // Named fit inputs are bound to archived names, columns and rows: the local data must carry the same.
      if (archive.replay.recipe.inputProfile === NAMED_FIT_INPUT_PROFILE) {
        (await namedInputs()).checkLocalDataset(archive.replay.recipe, archive.replay.dataset, dataset);
      }
      local = { dataset, name: file.name };
      result = undefined;
      status = "Ready to fit and predict with local data.";
    } catch (error) {
      status = `Cannot read the local dataset. ${error.message}`;
    } finally {
      busy = false;
      render();
    }
  }

  function downloadDataset() {
    const url = URL.createObjectURL(new Blob([JSON.stringify(archive.saved.dataset, null, 2)], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = `${selected}-inputs.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function run() {
    if (!archive || archive.blocker) return;
    busy = true;
    status = "Executing the saved pipeline…";
    render();
    try {
      const { reference, replay, referenceValues, scenario } = archive;
      const [{ N4mRolePipeline }, methods, { sdkPredictions }, evidence] = await sdk(scenario);
      const dataset = local?.dataset ?? replay.dataset;
      const partition = { ...dataset.evaluate, y: firstResponse(dataset.evaluate.y) };
      const predictions = replay.recipe.inputProfile === NAMED_FIT_INPUT_PROFILE
        ? await namedPredictions(N4mRolePipeline, methods, replay, dataset, Boolean(local), evidence)
        : await sdkPredictions(N4mRolePipeline, methods, replay.recipe, dataset);
      const comparisons = local ? undefined : [["Saved WASM run", replay], [recordedComparatorLabel(entry, scenario), archivedPrediction(reference, scenario.kind === "stack")]].map(([label, record]) => {
        const check = evidence.compare(partition.sample_ids, predictions, record, scenario.tolerance);
        return { label: `Max |Δ| vs ${label}`, difference: check.maxAbsoluteDifference, passed: check.passed };
      });
      const width = Array.isArray(predictions[0]) ? predictions[0].length : 1;
      const title = local ? "Local dataset predictions" : "Replayed predictions";
      result = diagnostics(width > 1 ? `${title} · response 1 of ${width}` : title, "WASM",
        partition, firstResponse(predictions), local ? undefined : firstResponse(referenceValues), comparisons);
      status = `${partition.sample_ids.length} held-out predictions · n4m ${methods.version()}${scenario.wasmRuntime ? ` · runtime ${scenario.wasmRuntime}` : ""}${local ? "" : ` · tolerance ${scenario.tolerance}`}.`;
    } catch (error) {
      status = `Replay failed. ${error.message}`;
    } finally {
      busy = false;
      render();
    }
  }

  feedback.hidden = true;
  await load(selected);
}

async function startSpectra(entry) {
  const controls = document.createElement("div");
  controls.className = "spectral-replay-controls";
  const plotHost = document.createElement("div");
  const links = document.createElement("div");
  links.className = "spectral-replay-controls";
  // Host archives sealed by another SDK (the R SDK's results) are verified and compared one by one beside the primary
  // pair, so one refused operand never hides the others.
  const operands = document.createElement("table");
  operands.className = "docutils align-default";
  operands.hidden = true;
  operands.createCaption().textContent = "Host archive operands";
  const operandHead = operands.createTHead().insertRow();
  for (const title of ["Operand", "Verdict", "Max |Δ|", "Row of the selected sample", "Lineage and diagnostic"]) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = title;
    operandHead.append(cell);
  }
  const operandBody = operands.createTBody();
  target.append(controls, plotHost, links, operands);
  function select(labelText) {
    const group = document.createElement("div");
    group.className = "spectral-replay-field";
    const label = document.createElement("label");
    label.textContent = labelText;
    const control = document.createElement("select");
    control.id = `replay-${labelText.toLowerCase().replaceAll(" ", "-")}`;
    label.htmlFor = control.id;
    group.append(label, control);
    controls.append(group);
    return control;
  }
  const scenarioSelect = select("Scenario");
  const replay = document.createElement("button");
  replay.type = "button";
  replay.textContent = "Run archived transform";
  replay.hidden = true;
  feedback.setAttribute("role", "status");
  controls.append(replay);
  const mixture = entry.cases.every(item => item.partition === "generated_calibration_mixture");
  const generated = mixture || entry.cases.every(item => item.partition === "generated_calibration");
  const observations = entry.cases.every(item => item.inputPartition);
  const sampleSelect = select(mixture ? "Generated row and calibration parents" :
    generated ? "Generated row and calibration origin" : observations ? "Sample" : "Held-out sample");
  scenarioSelect.replaceChildren(...entry.cases.map(item => new Option(item.label, item.id)));
  if (entry.cases.some(item => item.id === initialScenario)) scenarioSelect.value = initialScenario;
  const evidence = await import(new URL("pipeline_archive_evidence.mjs", root));
  let plot, loadRequest = 0, operandRows = [];

  const operandLine = (...cells) => {
    const line = document.createElement("tr");
    for (const text of cells) line.insertCell().textContent = text;
    return line;
  };

  // Verify each host operand the receipt compares by lineage; a refusal is that operand's own row. When there are any,
  // the table also lists the primary and reference archives of the pair above, so every verified operand is in one place.
  async function showHostOperands(current, binding, routeLabel, request, pair) {
    const finish = rows => {
      if (request !== loadRequest) return;
      operands.hidden = rows.length === 0;
      operandBody.replaceChildren(...rows.map(item => item.line));
      operandRows = rows;
      selectOperandRow();
    };
    let host;
    try {
      host = await hostRecord(current);
    } catch (error) {
      finish([{ line: operandLine("Host receipt", "Refused", "", "", error.message) }]);
      return;
    }
    const lineage = host.comparisons.filter(item => item.comparison_kind === LINEAGE_COMPARISON);
    if (!lineage.length) return;
    operandHead.cells[2].textContent = `Max |Δ| vs ${routeLabel} route`;
    const { openN4aContainer } = await loadCore(current.wasmRuntime);
    const rows = pair.map(({ label, verdict, difference, ids, detail }) => ({ rowAt: index => ids[index],
      line: operandLine(label, verdict, difference === undefined ? "—" : difference.toExponential(1), "", detail) }));
    for (const comparison of lineage) {
      const declared = host.byId.get(comparison.right);
      const label = (current.variantArchives ?? []).find(item => item.path === declared?.path)?.label ?? comparison.right;
      try {
        evidence.requireEvidence(declared !== undefined, "The host receipt compares an archive it does not declare.");
        evidence.requireEvidence(current.variantArchives?.some(item => item.path === declared.path),
          "The host receipt names an archive this case does not list.");
        const operand = await readCaseArchive(evidence, openN4aContainer, current, declared.path);
        const checked = lineageOperand(evidence, binding, operand, declared.run, comparison);
        const rule = `|Δ| ≤ ${comparison.atol.toExponential(1)} + ${comparison.rtol.toExponential(1)}·|value|`;
        const storage = checked.normalized ? "; stored float64 rounded to binary32" : "";
        const lineageFields = mixture ? "parent IDs, mixing weights, targets, axis and unit" :
          "origin row, inherited target, axis and unit";
        const sdk = operand.run.runtime?.sdk_version ?? operand.run.runtime?.dag_ml_version;
        const runtimeLabel = [operand.recipe.language, "SDK", sdk].filter(Boolean).join(" ");
        rows.push({ rowAt: checked.rowAt, line: operandLine(label,
          checked.passed ? "Verified" : "Verified, outside the rule", checked.maxAbsoluteDifference.toExponential(1), "",
          `${runtimeLabel} result. ${checked.rows} generated rows matched to the ${routeLabel} route by ${lineageFields} `
          + `(SDK-local row IDs${storage}). Rule ${rule}.`) });
      } catch (error) {
        const file = declared?.path.split("/").at(-1);
        rows.push({ line: operandLine(label, "Refused", "", "",
          `${file ? `${file} · ` : ""}${declared?.run.wire ?? evidence.METHODS_WIRE} wire: ${error.message}`) });
      }
    }
    finish(rows);
  }

  // The row of each verified operand for the selected sample (an SDK's own row ID, found through the origin row).
  function selectOperandRow() {
    const index = sampleSelect.selectedIndex;
    for (const item of operandRows) {
      if (item.rowAt && index >= 0) item.line.cells[3].textContent = item.rowAt(index);
    }
  }

  async function load() {
    const request = ++loadRequest;
    sampleSelect.disabled = true;
    replay.hidden = true;
    replay.onclick = null;
    operands.hidden = true;
    operandBody.replaceChildren();
    operandRows = [];
    links.replaceChildren();
    if (plot) plot.unmount();
    plot = undefined;
    plotHost.replaceChildren();
    feedback.textContent = "Verifying archived spectra…";
    try {
      const current = entry.cases[scenarioSelect.selectedIndex];
      const core = await loadCore(current.wasmRuntime);
      const paths = [current.native, current.reference];
      const [binding, reference] = await Promise.all(paths.map(async path =>
        evidence.readEvidence(core.openN4aContainer, await (await fetchFile(path)).arrayBuffer())));
      if (request !== loadRequest) return;
      evidence.verifyReference(binding, reference);
      evidence.requireEvidence(binding.run.method === method && binding.run.scenario === (current.archiveScenario ?? current.id)
        && binding.run.role === "binding", "The archive does not belong to this method and dataset.");
      const [bindingOutput] = binding.result.outputs;
      const outputKind = current.outputKind ?? "spectra";
      const scalar = bindingOutput.axis.length === 1;
      const featureLabel = {
        component_scores: "component scores",
        wavelet_coefficients: "wavelet coefficients",
        wavelet_features: "wavelet features",
        filter_bank_features: "filter-bank features",
        positional_features: "positional features",
        ordinal_bin_indices: "ordinal bin indices",
        block_reconstruction: "reconstructed block channels",
        calibration_fitted_values: scalar ? "fitted response" : "fitted responses",
        heldout_response_values: scalar ? "predicted response" : "predicted responses",
        oof_base_predictions: "base-model OOF predictions",
      }[outputKind];
      const partition = current.inputPartition ?? "evaluate";
      evidence.requireEvidence(["fit", "evaluate"].includes(partition), "Unsupported observation partition.");
      const rowScope = partition === "fit" ? "Calibration" : "Held-out";
      const ids = generated ? bindingOutput.sample_ids : binding.dataset[partition].sample_ids;
      const fitIds = binding.dataset.fit.sample_ids;
      evidence.requireEvidence(ids.length > 0 && new Set(ids).size === ids.length, "Invalid spectral row identities.");
      const spectra = [binding, reference].map(record => {
        const [output] = record.result.outputs;
        evidence.requireEvidence(record.result.outputs.length === 1 && output.name === outputKind
          && (output.input_partition ?? "evaluate") === partition
          && output.axis.length > 0 && output.axis.every(Number.isFinite)
          && output.sample_ids.length === ids.length && output.sample_ids.every((id, i) => id === ids[i])
          && output.values.length === ids.length && output.values.every(row =>
            row.length === output.axis.length && row.every(Number.isFinite)), "Invalid archived spectral output.");
        if (mixture) {
          evidence.verifyMixedCalibration(output, binding.dataset, method);
          output.parent_ids.forEach(([first, second], i) => {
            evidence.requireEvidence(first === bindingOutput.parent_ids[i][0] && second === bindingOutput.parent_ids[i][1],
              "Mixed spectra or target values disagree with the recorded calibration parents.");
          });
        } else if (generated) {
          evidence.requireEvidence(output.partition === "generated_calibration"
            && output.origin_ids.length === fitIds.length && output.origin_ids.length === ids.length
            && new Set(output.origin_ids).size === fitIds.length
            && output.origin_sample_indices.length === ids.length
            && output.y.length === ids.length && output.y.every(Number.isFinite)
            && output.origin_ids.every((id, i) => id === bindingOutput.origin_ids[i]
              && id === fitIds[output.origin_sample_indices[i]]
              && output.y[i] === binding.dataset.fit.y[output.origin_sample_indices[i]]),
            "Invalid generated calibration row origins or inherited targets.");
        }
        return output;
      });
      const [left, right] = spectra;
      evidence.requireEvidence(left.axis_unit === right.axis_unit && left.axis.length === right.axis.length
        && left.axis.every((value, i) => value === right.axis[i]), "The archived output axes differ.");
      const relative = current.relativeTolerance ?? 0;
      let difference = 0;
      let within = true;
      left.values.forEach((row, i) => row.forEach((value, j) => {
        const delta = Math.abs(value - right.values[i][j]);
        difference = Math.max(difference, delta);
        within &&= delta <= current.tolerance + relative * Math.abs(right.values[i][j]);
      }));
      evidence.requireEvidence(difference === current.comparison.value,
        "The measured spectral difference disagrees with the catalog.");
      const wasm = current.language === "JavaScript" && binding.recipe.language === "JavaScript";
      const replayPath = current.wasmReplay ?? (wasm ? current.native : undefined);
      const routeLabel = wasm ? "Core WASM SDK" : `${binding.recipe.language} SDK`;
      const referenceLabel = recordedComparatorLabel(entry, current);
      const archiveLabel = [`n4m ${routeLabel} archive`, `${referenceLabel} archive`];
      const archiveLinks = [
        ...paths.map((path, i) => ({ path, label: archiveLabel[i] })),
        ...(current.scientificControl ? [{ path: current.scientificControl.archive, label: "Scientific control archive" }] : []),
        ...(current.libraryArchives ?? []),
        ...(current.variantArchives ?? []),
      ];
      links.replaceChildren(...archiveLinks.map(({ path, label }) => {
        const link = document.createElement("a");
        link.textContent = label;
        link.href = archiveHref(path);
        return link;
      }));
      const originLabel = index => mixture ? left.parent_ids[index].join(" + ") : left.origin_ids[index];
      sampleSelect.replaceChildren(...ids.map((id, index) =>
        new Option(generated ? `${id} from ${originLabel(index)}` : id, index)));
      sampleSelect.disabled = false;
      sampleSelect.onchange = () => {
        const row = sampleSelect.selectedIndex;
        selectOperandRow();
        const title = mixture ? `Mixed row ${ids[row]} · target ${left.y[row].toPrecision(5)}` :
          generated ? `Generated row ${ids[row]} from ${originLabel(row)}` :
            `${rowScope} ${featureLabel ?? "spectra"}`;
        if (scalar) {
          const table = document.createElement("table");
          table.createCaption().textContent = `${title} · ${ids[row]}`;
          const headings = table.createTHead().insertRow();
          const values = table.createTBody().insertRow();
          for (const [label, value] of [
            [referenceLabel, right.values[row][0]],
            [`n4m · ${routeLabel}`, left.values[row][0]],
            ["Absolute difference", Math.abs(left.values[row][0] - right.values[row][0])],
          ]) {
            const heading = document.createElement("th");
            heading.scope = "col";
            heading.textContent = label;
            headings.append(heading);
            values.insertCell().textContent = value.toPrecision(8);
          }
          plotHost.replaceChildren(table);
          return;
        }
        const props = { title, axis: left.axis, axisUnit: left.axis_unit,
          yLabel: "Transformed value", locale: "en", series: [
            { id: "reference", label: referenceLabel, color: "#6454a1", values: right.values[row] },
            { id: "binding", label: `n4m · ${routeLabel}`, color: "#087b70", values: left.values[row] },
          ] };
        if (plot) plot.update(props);
        else plot = window.Nirs4allUIBrowser.mountSpectraExplorer(plotHost, props);
      };
      sampleSelect.onchange();
      const pair = [
        { label: archiveLabel[0], verdict: "Verified", ids, detail: mixture
          ? "Primary archive. Both parents, their weights, mixed targets, axis and unit match the calibration data."
          : "Primary archive. Origins, inherited targets, axis and unit match the calibration data." },
        { label: archiveLabel[1], verdict: within ? "Verified" : "Verified, outside tolerance", difference, ids,
          detail: `Compared with the primary archive row by row; ${relative ? `|Δ| ≤ ${current.tolerance.toExponential(1)} + ${relative.toExponential(1)}·|reference|` : `tolerance ${current.tolerance.toExponential(1)}`}.` },
      ];
      showHostOperands(current, binding, routeLabel, request, pair).catch(error => {
        if (request !== loadRequest) return;
        operands.hidden = false;
        operandBody.replaceChildren(operandLine("Host archives", "Refused", "", "", error.message));
      });
      const cohort = generated ? "generated calibration spectra" : "held-out spectra";
      const shape = featureLabel ? `${ids.length} ${rowScope.toLowerCase()} samples · ${left.axis.length} ${featureLabel}` :
        `${ids.length} ${cohort} · ${left.axis.length} bands`;
      const observed = `${shape} · maximum |Δ| ${difference.toExponential(1)}`;
      if (current.exploratory) {
        const note = entry.scenarios.find(scenario => scenario.id === current.id)?.basisNote;
        feedback.textContent = `Scientific caveat · ${observed}. ${note ?? "The comparison uses different settings."}`;
      } else {
        const rule = relative ? `elementwise rule |Δ| ≤ ${current.tolerance.toExponential(1)} + ${relative.toExponential(1)}·|reference|`
          : `tolerance ${current.tolerance.toExponential(1)}`;
        feedback.textContent = `${observed} · ${within ? "within" : "outside"} ${rule}.`;
        if (!replayPath) feedback.textContent += ` Re-run this recipe through the ${routeLabel}.`;
      }
      if (replayPath) {
        replay.hidden = false;
        replay.disabled = false;
        replay.onclick = async () => {
          replay.disabled = true;
          feedback.textContent = "Executing the archived transform…";
          try {
            const [methods, sdk, replayBinding] = await Promise.all([
              loadMethods(current.wasmRuntime),
              import(new URL("sdk_pipeline_prediction.mjs", root)),
              replayPath === current.native ? binding :
                fetchFile(replayPath).then(response => response.arrayBuffer())
                  .then(bytes => evidence.readEvidence(core.openN4aContainer, bytes)),
            ]);
            evidence.verifyReference(replayBinding, reference);
            evidence.requireEvidence(replayBinding.recipe.language === "JavaScript"
              && replayBinding.run.role === "binding", "Expected a stored Core WASM binding run.");
            await requireMeasuredRuntime(current.wasmRuntime, replayBinding, evidence);
            const profile = replayBinding.recipe.inputProfile;
            if (sdk.POSITIONAL_PROFILE && profile === sdk.POSITIONAL_PROFILE) {
              const output = await sdk.sdkPositionalOutput(core.N4mRolePipeline, methods, replayBinding.recipe, replayBinding.dataset);
              const saved = evidence.compareSpectra(output, output.values, replayBinding, 0);
              if (request === loadRequest) {
                feedback.textContent = `Replayed ${ids.length} held-out samples · ${output.ownerOutputWidth} ${featureLabel} per sample · maximum |Δ| ${saved.maxAbsoluteDifference.toExponential(1)} vs saved WASM run. ${saved.passed ? "The replay matches the saved run." : "The replay differs from the saved run."}`;
              }
              return;
            }
            // A named-axis refit states its own output axis and unit through Core's typed spectra: the stored
            // spectra are compared with them, as the Node replay does.
            const typed = profile === sdk.NAMED_AXIS_PROFILE
              ? await sdk.sdkNamedAxisSpectra(core.N4mRolePipeline, methods, replayBinding.recipe, replayBinding.dataset) : undefined;
            const values = typed?.values
              ?? await sdk.sdkSpectra(core.N4mRolePipeline, methods, replayBinding.recipe, replayBinding.dataset);
            const evaluation = typed ?? replayBinding.dataset.evaluate;
            const saved = evidence.compareSpectra(evaluation, values, replayBinding, 0);
            const compareAtStoragePrecision = current.cppReference && current.spectralHostReceipt
              && current.wasmReplay === replayPath && profile === sdk.ARCHIVED_SPECTRA_PROFILE
              && replayBinding.run.runtime.engine === "core-wasm-sdk"
              && replayBinding.run.runtime.source_archive_sha256 === current.cppReference.sourceArchiveSha256;
            if (typed) {
              // The reference archive stores its axis rounded, so the exact axis rule of compareSpectra cannot judge it
              // against Core's binary64 typed axis: the replay is held to the saved run, and the archived comparison
              // above already pairs the recorded binding with the reference.
              if (request === loadRequest) {
                feedback.textContent = `Replayed ${ids.length} held-out spectra on the typed ${typed.axis_unit} axis · maximum |Δ| ${saved.maxAbsoluteDifference.toExponential(1)} vs saved WASM run. ${saved.passed ? "The replay matches the saved run." : "The replay differs from the saved run."}`;
              }
              return;
            }
            const referenceValues = compareAtStoragePrecision ? values.map(row => row.map(Math.fround)) : values;
            const independent = evidence.compareSpectra(evaluation, referenceValues, reference, current.tolerance, relative);
            if (request === loadRequest) {
              const precision = compareAtStoragePrecision ? " at archived binary32 precision" : "";
              feedback.textContent = `Replayed ${ids.length} held-out spectra · maximum |Δ| ${saved.maxAbsoluteDifference.toExponential(1)} vs saved WASM run · ${independent.maxAbsoluteDifference.toExponential(1)} vs ${referenceLabel.toLowerCase()}${precision}. ${saved.passed && independent.passed ? "Both comparisons pass." : "A comparison is outside tolerance."}`;
            }
          } catch (error) {
            if (request === loadRequest) feedback.textContent = `Replay failed. ${error.message}`;
          } finally {
            if (request === loadRequest) replay.disabled = false;
          }
        };
      }
    } catch (error) {
      if (request === loadRequest) feedback.textContent = `Cannot load archived spectra. ${error.message}`;
    }
  }
  scenarioSelect.addEventListener("change", load);
  await load();
}

async function startDiagnosticTable(entry) {
  const controls = document.createElement("div");
  controls.className = "spectral-replay-controls";
  const label = document.createElement("label");
  label.htmlFor = "diagnostic-scenario";
  label.textContent = "Scenario";
  const select = document.createElement("select");
  select.id = label.htmlFor;
  select.replaceChildren(...entry.cases.map(item => new Option(item.label, item.id)));
  if (entry.cases.some(item => item.id === initialScenario)) select.value = initialScenario;
  controls.append(label, select);
  const links = document.createElement("div");
  links.className = "spectral-replay-controls";
  const table = document.createElement("table");
  table.className = "docutils align-default";
  const head = table.createTHead().insertRow();
  for (const title of ["Field", "Measured difference", "Tolerance (abs / rel)", "Verdict"]) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = title;
    head.append(cell);
  }
  const body = table.createTBody();
  const command = document.createElement("code");
  const riskDetails = document.createElement("details");
  const riskSummary = document.createElement("summary");
  riskSummary.textContent = "Held-out linear risk scores";
  const riskTable = document.createElement("table");
  riskTable.className = "docutils align-default";
  const riskHead = riskTable.createTHead().insertRow();
  for (const title of ["Sample ID", "Methods risk", "Reference risk"]) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = title;
    riskHead.append(cell);
  }
  const riskBody = riskTable.createTBody();
  riskDetails.append(riskSummary, riskTable);
  riskDetails.hidden = true;
  target.append(controls, links, table, riskDetails, command);
  const [core, evidence] = await Promise.all([
    import(new URL("runtime/core/src/index.js", root)),
    import(new URL("pipeline_archive_evidence.mjs", root)),
  ]);
  let loadRequest = 0;
  async function load() {
    const request = ++loadRequest;
    links.replaceChildren();
    table.hidden = riskDetails.hidden = command.hidden = true;
    feedback.textContent = "Verifying archived diagnostic runs…";
    try {
      const current = entry.cases.find(item => item.id === select.value);
      const routes = ["native", "reference"];
      const [binding, reference] = await Promise.all(routes.map(async role =>
        evidence.readEvidence(core.openN4aContainer, await (await fetchFile(current[role])).arrayBuffer())));
      if (request !== loadRequest) return;
      evidence.verifyReference(binding, reference);
      evidence.requireEvidence(binding.run.method === method && binding.run.scenario === current.id
        && binding.run.role === "binding" && binding.recipe.profile === "python-sdk-diagnostics-v1"
        && reference.recipe.profile === binding.recipe.profile
        && binding.sha256 === current.archiveSha256.native && reference.sha256 === current.archiveSha256.reference,
      "The archived diagnostics differ from the verified comparison.");
      const rows = current.diagnosticFields.map(field => {
        const row = document.createElement("tr");
        const tolerance = field.standard_error_multiplier === undefined
          ? `${field.atol.toPrecision(3)} / ${field.rtol.toPrecision(3)}`
          : `${field.standard_error_multiplier} × standard error + ${field.atol.toPrecision(3)}`;
        for (const value of [field.field.replaceAll("_", " "), (field.measured_difference ?? field.max_absolute_error).toPrecision(4),
          tolerance, field.status === "pass" ? "Pass" : "Divergence"]) {
          row.insertCell().textContent = value;
        }
        return row;
      });
      body.replaceChildren(...rows);
      if (method === "models.heads.pls_cox") {
        const ids = binding.dataset.evaluate.sample_ids;
        const outcomes = [binding, reference].map(run => run.result.outputs[0]);
        for (const output of outcomes) {
          evidence.requireEvidence(output.fields.linear_risk.values.length === ids.length
            && output.field_sample_ids.linear_risk.every((id, i) => id === ids[i]),
          "Linear risk outputs do not match the held-out sample IDs.");
        }
        riskBody.replaceChildren(...ids.map((id, i) => {
          const row = document.createElement("tr");
          for (const value of [id, ...outcomes.map(output => output.fields.linear_risk.values[i].toPrecision(8))]) {
            row.insertCell().textContent = value;
          }
          return row;
        }));
        riskDetails.hidden = false;
      }
      const archiveLinks = [
        { label: "Methods Python SDK archive", path: current.native },
        { label: `${recordedComparatorLabel(entry, current)} archive`, path: current.reference },
        ...(current.variantArchives ?? []).flatMap(({ label, path, sourcePath }) => [
          { label: `${label} comparison`, path },
          ...(sourcePath ? [{ label: `${label} original run`, path: sourcePath }] : []),
        ]),
      ];
      links.replaceChildren(...archiveLinks.map(({ label, path }) => {
        const link = document.createElement("a");
        link.textContent = label;
        link.href = archiveHref(path);
        return link;
      }));
      const difference = current.diagnosticFields.filter(field => field.status !== "pass").length;
      feedback.textContent = `${rows.length} verified field comparisons. ${difference} outside tolerance. Replay locally with the Python SDK qualification controller.`;
      command.textContent = "python -m benchmarks.cross_binding.run_diagnostic_qualification --core-sdk /path/to/core/src/index.js --replay python-binding.n4a --replay python-reference.n4a";
      table.hidden = command.hidden = false;
    } catch (error) {
      if (request === loadRequest) feedback.textContent = `Cannot load archived diagnostics. ${error.message}`;
    }
  }
  select.addEventListener("change", load);
  await load();
}

async function startResultTable(entry, kind) {
  const selections = kind === "selection";
  const retention = kind === "retention";
  const classification = kind === "classification";
  const selector = (labelText, values) => {
    const group = document.createElement("div");
    group.className = "spectral-replay-field";
    const label = document.createElement("label");
    label.textContent = labelText;
    const input = document.createElement("select");
    input.id = `result-replay-${labelText.toLowerCase().replaceAll(" ", "-")}`;
    label.htmlFor = input.id;
    input.replaceChildren(...values.map(({ label, id }) => new Option(label, id)));
    group.append(label, input);
    return { group, input };
  };
  const scenarios = selector("Scenario", entry.cases);
  const observations = selector(selections || classification ? "Held-out sample" : "Fold", []);
  const controls = document.createElement("div");
  controls.className = "spectral-replay-controls";
  controls.append(scenarios.group);
  if (!retention) controls.append(observations.group);
  const links = document.createElement("div");
  links.className = "spectral-replay-controls";
  const table = document.createElement("table");
  table.className = "docutils align-default";
  table.hidden = true;
  const head = table.createTHead().insertRow();
  const columns = selections
    ? ["Spectral coordinate", "n4m Python SDK value", "Reference value"]
    : retention || classification ? [classification ? "Output field" : "Sample ID", "n4m Python SDK", "Reference"]
    : ["Sample ID", "n4m Python SDK role and rank", "Reference role and rank"];
  for (const title of columns) {
    const heading = document.createElement("th");
    heading.scope = "col";
    heading.textContent = title;
    head.append(heading);
  }
  const body = table.createTBody();
  // Host archives sealed under another wire (R and GNU Octave through DAG-ML) are verified one by one beside the primary
  // pair, so a refused operand never hides the pair or its peers.
  const hostTable = document.createElement("table");
  hostTable.className = "docutils align-default";
  hostTable.hidden = true;
  hostTable.createCaption().textContent = "Host archive operands";
  const hostHead = hostTable.createTHead().insertRow();
  for (const title of ["Operand", "Verdict", "Max |Δ|", "Selected held-out sample", "Result and diagnostic"]) {
    const heading = document.createElement("th");
    heading.scope = "col";
    heading.textContent = title;
    hostHead.append(heading);
  }
  const hostBody = hostTable.createTBody();
  target.append(controls, links, table, ...(classification ? [hostTable] : []));
  if (entry.cases.some(item => item.id === initialScenario)) scenarios.input.value = initialScenario;
  const [core, evidence] = await Promise.all([
    import(new URL("runtime/core/src/index.js", root)),
    import(new URL("pipeline_archive_evidence.mjs", root)),
  ]);
  let loadRequest = 0;
  let rows = [];
  let hostRows = [];
  // The archived typed result of each verified host operand for the selected held-out sample.
  function renderHostSamples() {
    const index = Math.max(observations.input.selectedIndex, 0);
    for (const item of hostRows) if (item.at) item.line.cells[3].textContent = item.at(index);
  }
  async function showHosts(current, binding, request) {
    const operandLine = (...cells) => {
      const line = document.createElement("tr");
      for (const text of cells) line.insertCell().textContent = text;
      return line;
    };
    const finish = lines => {
      if (request !== loadRequest) return;
      hostRows = lines;
      hostBody.replaceChildren(...lines.map(item => item.line));
      hostTable.hidden = lines.length === 0;
      renderHostSamples();
    };
    let host;
    try {
      host = await hostRecord(current);
    } catch (error) {
      finish([{ line: operandLine("Host receipt", "Refused", "", "", error.message) }]);
      return;
    }
    const lines = [];
    // A DAG-ML host run names its wire and carries the replay its lane recorded; a run that drops the wire stays listed
    // (and is refused) rather than silently disappearing. Runs sealed by Methods (Rust, WASM, CPU builds) are not hosts here.
    for (const declared of [...host.byPath.values()].flat().filter(({ run, record }) => run.wire !== undefined || record.replay !== undefined)) {
      const label = (current.variantArchives ?? []).find(item => item.path === declared.path)?.label ?? declared.run.id;
      try {
        evidence.requireEvidence(current.variantArchives?.some(item => item.path === declared.path),
          "The host receipt names an archive this case does not list.");
        const operand = await readCaseArchive(evidence, core.openN4aContainer, current, declared.path);
        const checked = classificationHostOperand(evidence, binding, operand, declared);
        lines.push({ at: checked.resultAt, line: operandLine(label,
          checked.passed ? "Verified" : "Verified, outside the rule",
          checked.maxAbsoluteDifference === undefined ? "—" : checked.maxAbsoluteDifference.toExponential(1), "",
          `${operand.recipe.language} through DAG-ML (${operand.run.runtime.dag_cli_version ?? "version unrecorded"}): `
          + classificationHostSummary(checked)) });
      } catch (error) {
        lines.push({ line: operandLine(label, "Refused", "", "",
          `${declared.path.split("/").at(-1)} · ${declared.run.wire ?? evidence.METHODS_WIRE} wire: ${error.message}`) });
      }
    }
    finish(lines);
  }
  function renderObservation() {
    const format = selections
      ? value => value === undefined ? "Excluded" : String(value)
      : retention ? kept => kept ? "Retained" : "Excluded"
        : classification ? value => String(value)
        : rank => `${rank > 0 ? "Train" : "Validation"} ${Math.abs(rank)}`;
    const fragment = document.createDocumentFragment();
    for (const item of rows[retention ? 0 : observations.input.selectedIndex]) {
      const row = document.createElement("tr");
      for (const value of [selections ? item.coordinate : item.id, format(item.native), format(item.reference)]) {
        row.insertCell().textContent = value;
      }
      fragment.append(row);
    }
    body.replaceChildren(fragment);
    table.hidden = false;
    renderHostSamples();
  }
  async function load() {
    const request = ++loadRequest;
    observations.input.disabled = true;
    table.hidden = true;
    hostTable.hidden = true;
    hostRows = [];
    hostBody.replaceChildren();
    links.replaceChildren();
    const resultLabel = {
      selection: "selections", retention: "calibration masks", classification: "classification", folds: "fold assignments",
    }[kind];
    feedback.textContent = `Verifying archived ${resultLabel}…`;
    try {
      const current = entry.cases[scenarios.input.selectedIndex];
      // A matched selection cohort runs the Methods recipe through the R SDK, with no Python SDK profile.
      const matched = selections && Boolean(current.matchedReceipt);
      const primaryLabel = matched ? "n4m R SDK" : "n4m Python SDK";
      const paths = [current.native, current.reference];
      const [binding, reference] = await Promise.all(paths.map(async path =>
        evidence.readEvidence(core.openN4aContainer, await (await fetchFile(path)).arrayBuffer())));
      if (request !== loadRequest) return;
      const profile = {
        selection: ["python-sdk-supervised-selection-v1", "python-sdk-column-filter-v1"],
        retention: ["python-sdk-calibration-exclusion-v1"],
        classification: ["python-sdk-classification-v1"],
        folds: ["sdk-fold-membership-v1"],
      }[kind];
      evidence.requireEvidence(binding.run.method === method
        && binding.run.scenario === (current.archiveScenario ?? current.id)
        && (matched
          ? binding.run.role === "methods" && binding.recipe.language === "R" && binding.recipe.profile === undefined
          : binding.run.role === "binding" && profile.includes(binding.recipe.profile))
        && reference.recipe.profile === binding.recipe.profile, "The archive does not belong to this scenario.");
      if (classification) {
        await showHosts(current, binding, request);
        if (request !== loadRequest) return;
      }
      const compare = {
        selection: evidence.selectionComparison, retention: evidence.retentionComparison,
        classification: evidence.classificationComparison, folds: evidence.foldComparison,
      }[kind];
      const outcome = compare(binding, reference, current.referenceScenario);
      evidence.requireEvidence(outcome.membershipDifferences === current.comparison.value
        && (kind !== "folds" || outcome.orderDifferences === current.orderDifferences)
        && (!matched || (outcome.byName && outcome.orderEqual === current.selectionOrderEqual
          && outcome.predictionDifference === current.predictionDifference)),
      "Measured differences disagree with the catalog.");
      if (selections) {
        rows = outcome.observations;
        head.cells[0].textContent = outcome.byName ? "Feature" : `Spectral coordinate (${outcome.unit})`;
        head.cells[1].textContent = `${primaryLabel} value`;
        observations.input.replaceChildren(...outcome.ids.map((id, i) => new Option(id, i)));
      } else if (classification) {
        rows = outcome.observations;
        const recorded = new Map(current.classOutputs.slice(1).map(row => [row.field, row.maximum_absolute_difference]));
        evidence.requireEvidence(outcome.numericFields.length === recorded.size
          && outcome.numericFields.every(row => row.maximumAbsoluteDifference === recorded.get(row.field)),
        "Measured class output differences disagree with the catalog.");
        observations.input.replaceChildren(...outcome.ids.map((id, index) =>
          new Option(`${id} · observed ${outcome.expected[index]}`, index)));
      } else if (retention) {
        rows = [outcome.rows];
      } else {
        rows = outcome.folds;
        observations.input.replaceChildren(...rows.map((_, i) => new Option(`Fold ${i + 1}`, i)));
      }
      observations.input.disabled = false;
      renderObservation();
      const archiveLabel = [`${primaryLabel} archive`, `${recordedComparatorLabel(entry, current)} archive`];
      const archiveLinks = [
        ...paths.map((path, i) => ({ path, label: archiveLabel[i] })),
        ...(current.libraryArchives ?? []),
        ...(current.variantArchives ?? []),
      ];
      links.replaceChildren(...archiveLinks.map(({ path, label }) => {
        const link = document.createElement("a");
        link.textContent = label;
        link.href = archiveHref(path);
        return link;
      }));
      if (matched) {
        feedback.textContent = `${rows.length} held-out samples, ${outcome.membershipDifferences} different selected columns, ${outcome.orderEqual ? "the same" : "a different"} selection order and a maximum held-out prediction difference of ${outcome.predictionDifference.toExponential(2)}.`;
      } else if (selections) {
        feedback.textContent = `${rows.length} held-out samples and ${outcome.membershipDifferences} different selected columns. Re-run these recipes through the Python SDK.`;
      } else if (classification) {
        const numeric = outcome.numericFields.map(row =>
          ` Maximum absolute ${row.field.replaceAll("_", " ")} difference ${row.maximumAbsoluteDifference.toExponential(2)}.`).join("");
        feedback.textContent = `${rows.length} held-out samples and ${outcome.membershipDifferences} different predicted class labels.${numeric}`;
      } else if (retention) {
        feedback.textContent = `${rows[0].length} calibration samples and ${outcome.membershipDifferences} different retained sample assignments. Re-run these recipes through the Python SDK.`;
      } else {
        const scope = current.exploratory ? "Scientific caveat. This exploratory comparison uses scikit-learn’s default averaged inverted CDF quantiles and Methods’ linear percentiles. " : "";
        feedback.textContent = `${scope}${rows.length} fold(s), ${rows[0].length} samples per fold. ${outcome.membershipDifferences} membership differences and ${outcome.orderDifferences} signed-rank differences. Re-run these recipes through the Python SDK.`;
      }
    } catch (error) {
      if (request === loadRequest) feedback.textContent = `Cannot load archived ${resultLabel}. ${error.message}`;
    }
  }
  scenarios.input.addEventListener("change", load);
  observations.input.addEventListener("change", renderObservation);
  await load();
}

function browseMethods(catalog) {
  const browser = document.querySelector("#pipeline-browser");
  if (!browser) return;
  const entries = catalog.filter(entry => entry.scenarios.length || entry.pipelineScenarios?.length);
  const select = document.createElement("select");
  select.setAttribute("aria-label", "Method");
  const label = document.createElement("label");
  label.append("Method ", select);
  select.replaceChildren(new Option("Select a method", ""),
    ...entries.map(entry => new Option(`${entry.name} · ${entry.id}`, entry.id)));
  select.value = method ?? "";
  select.addEventListener("change", () => {
    const params = new URLSearchParams(location.search);
    if (select.value) params.set("method", select.value);
    else params.delete("method");
    params.delete("scenario");
    location.search = params.toString();
  });
  browser.replaceChildren(label);
}

function showRunOverview(entry, scenarios) {
  const overview = document.querySelector("#pipeline-run-overview");
  const ui = window.Nirs4allUIBrowser;
  if (!overview || !ui.mountPipelineRunOverview || !entry?.scenarios?.length) return;
  const runs = ui.projectPipelineRuns(entry.cases, scenarios ?? entry.scenarios, entry.category, entry.canonicalReference);
  if (!runs.length) return;
  const cases = new Map(entry.cases.map(item => [item.id, item]));
  let selected, details, status, request = 0;
  const props = () => ({ runs, selected, details, status, onSelect: inspect });
  const mounted = ui.mountPipelineRunOverview(overview, props());

  async function inspect(run) {
    const active = ++request;
    selected = run.archive;
    details = undefined;
    status = "Loading the archived recipe…";
    mounted.update(props());
    try {
      const [{ openN4aContainer }, evidence] = await Promise.all([
        loadCore(cases.get(run.scenario)?.wasmRuntime),
        import(new URL("pipeline_archive_evidence.mjs", root)),
      ]);
      const item = cases.get(run.scenario);
      const baselinePath = item.native;
      const read = path => readCaseArchive(evidence, openN4aContainer, item, path);
      const current = await read(run.archive);
      const baseline = baselinePath === run.archive ? current : await read(baselinePath);
      evidence.requireEvidence(current.run.method === method && baseline.run.method === method
        && current.datasetSha256 === baseline.datasetSha256, "The selected archive belongs to another method or dataset.");
      // An archive sealed under the DAG-ML classification wire is shown only as the host result its receipt describes.
      const classified = current.wire === evidence.DAG_CLASSIFICATION_WIRE
        ? classificationHostOperand(evidence, baseline, current, await declaredHostRun(evidence, item, run.archive))
        : undefined;
      if (active !== request) return;
      const hostRuntime = current.run.runtime;
      const sourcePath = item.variantArchives?.find(({ path }) => path === run.archive)?.sourcePath;
      let originalHref;
      if (sourcePath && hostRuntime.paired_chart?.sha256) {
        const source = new URL(sourcePath, root);
        evidence.requireEvidence(source.href.startsWith(root.href), "Invalid original run archive path.");
        originalHref = archiveHref(sourcePath);
      }
      const scope = hostRuntime.comparison_scope ?? hostRuntime.scope;
      const language = hostRuntime.implementation_language && hostRuntime.implementation_language !== current.recipe.language
        ? `${hostRuntime.implementation_language} · ${current.recipe.language} pipeline host` : current.recipe.language;
      const dagVersion = hostRuntime.dag_ml_version ?? hostRuntime.dag_cli_version;
      details = { archive: run.archive, href: archiveHref(run.archive), originalHref,
        runtime: [language, hostRuntime.sdk, hostRuntime.sdk_version, hostRuntime.entrypoint,
          dagVersion && `dag-ml-cli ${dagVersion}`, scope, classified && classificationHostSummary(classified)]
          .filter(Boolean).join(" · "),
        recipe: current.recipe };
      status = undefined;
    } catch (error) {
      if (active === request) status = `Cannot read this pipeline run. ${error.message}`;
    }
    if (active === request) mounted.update(props());
  }
}

function showValidationNotes(entry) {
  const panel = document.querySelector("#pipeline-validation-notes");
  const referenceScope = entry.referenceExplanation ?? entry.sdkRecipe?.summary;
  if (referenceScope) {
    const explanation = document.createElement("p");
    explanation.textContent = referenceScope;
    panel.append(explanation);
    panel.hidden = false;
  }
  for (const [mode, validation] of [["CLI", entry.validation], ["n4a", entry.pipelineValidation]]) {
    if (!["partial", "failed"].includes(validation?.status) || !validation.reason) continue;
    const note = document.createElement("p");
    note.className = "is-validation-warning";
    const label = document.createElement("strong");
    label.textContent = `${mode} · ${validation.status === "partial" ? "Partially validated" : "Failed validation"}`;
    note.append(label, " — ", validation.reason);
    panel.append(note);
    panel.hidden = false;
  }
}

async function comparisonMethods() {
  const url = new URL("../comparison-predict.json", root);
  const prediction = await fetch(url);
  const response = prediction.status === 404 ? await fetch(new URL("../comparison-catalog.json", root)) : prediction;
  if (!response.ok) throw new Error(`The comparison index returned HTTP ${response.status}.`);
  return (await response.json()).methods;
}

try {
  const methods = await comparisonMethods();
  if (!method) browseMethods(methods);
  const evidence = methods.find(entry => entry.id === method);
  if (evidence) {
    document.title = `${evidence.name} · Comparison results · nirs4all Methods`;
    document.querySelector("#pipeline-method").textContent = evidence.name;
    if (evidence.documentation) {
      const documentation = document.createElement("a");
      documentation.href = evidence.documentation;
      documentation.textContent = "Method documentation";
      document.querySelector("#pipeline-method-doc").append(documentation);
    }
    showValidationNotes(evidence);
    window.Nirs4allUIBrowser.mountComparisonSummary(document.querySelector("#pipeline-comparisons"), {
      method: evidence, initialScenario,
    });
    if (host.dataset.pipelineAvailable === "true") {
      const catalog = await (await fetchFile("index.json")).json();
      const entry = Object.hasOwn(catalog, method) && catalog[method];
      showRunOverview(entry, evidence.pipelineScenarios);
      if (entry?.cases.length) {
        const replay = document.querySelector("#pipeline-replay-controls");
        replay.hidden = false;
        replay.addEventListener("toggle", () => {
          if (replay.open) void openReplay(entry).catch(error => {
            feedback.hidden = false;
            feedback.textContent = `Cannot load this pipeline. ${error.message}`;
          });
        }, { once: true });
        if (query.has("replay")) replay.open = true;
      }
    }
  } else {
    document.querySelector("#pipeline-page-status").textContent = method
      ? "No recorded comparison is available for this method." : "Choose a method to see its CLI and n4a results.";
  }
} catch (error) {
  document.querySelector("#pipeline-page-status").textContent = `Cannot load comparison results. ${error.message}`;
}

async function openReplay(entry) {
  // The run overview keeps every archive inspectable. Paired plots require
  // a measured run of the method's scientific reference on the same input.
  const comparable = entry?.canonicalReference
    ? new Set(entry.scenarios.filter(scenario => scenario.canonicalReferenceOperand === "reference"
        && !scenario.reference?.standaloneControl).map(scenario => scenario.id))
    : undefined;
  const replayCases = comparable ? entry.cases.filter(run => comparable.has(run.id)) : entry?.cases ?? [];
  if (entry?.canonicalReference && initialScenario && !comparable.has(initialScenario)) {
    const message = document.querySelector("#pipeline-recorded-comparator");
    message.hidden = false;
    message.textContent = "The selected run has no paired measurement against the scientific reference. Inspect its archive in the run overview.";
  }
  const replayEntry = entry && { ...entry, cases: replayCases };
  const fixedSpectra = replayCases.filter(item => item.kind === "spectra");
  const stacks = replayCases.filter(item => item.kind === "stack");
  if (fixedSpectra.length && stacks.length) {
    const showStack = !fixedSpectra.some(item => item.id === initialScenario);
    const modes = document.createElement("nav");
    modes.className = "spectral-replay-controls";
    modes.setAttribute("aria-label", "Stack comparison profiles");
    for (const [label, cases, active] of [
      ["Default stack predictions", stacks, showStack],
      ["Fixed recipe outputs", fixedSpectra, !showStack],
    ]) {
      const link = document.createElement("a");
      const params = new URLSearchParams({ method, scenario: cases[0].id, replay: "1" });
      link.href = `?${params}`;
      link.textContent = label;
      if (active) link.setAttribute("aria-current", "page");
      modes.append(link);
    }
    target.before(modes);
    if (showStack) await start({ ...replayEntry, cases: stacks });
    else await startSpectra({ ...replayEntry, cases: fixedSpectra });
  }
  else if (replayCases[0]?.kind === "spectra") await startSpectra(replayEntry);
  else if (replayCases[0]?.kind === "diagnostics") await startDiagnosticTable(replayEntry);
  else if (["folds", "selection", "retention", "classification"].includes(replayCases[0]?.kind)) {
    await startResultTable(replayEntry, replayCases[0].kind);
  }
  else if (replayCases.length) await start(replayEntry);
  else feedback.textContent = "No paired n4a run against the scientific reference is available.";
}
