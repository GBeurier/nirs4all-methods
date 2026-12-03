const host = document.querySelector("#pipeline-replay");
const root = new URL(host.dataset.root, document.baseURI);
const target = document.querySelector("#pipeline-controls");
const feedback = document.querySelector("#pipeline-status");
const method = new URLSearchParams(location.search).get("method");

async function fetchFile(path) {
  const url = new URL(path, root);
  if (!url.href.startsWith(root.href)) throw new Error("Invalid qualification asset path.");
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Qualification asset returned HTTP ${response.status}.`);
  return response;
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

function firstArchivedResponse(evidence) {
  const [output] = evidence.result.outputs;
  if (evidence.result.outputs.length !== 1 || output.name !== "prediction") {
    throw new Error("Expected one archived prediction block.");
  }
  return { ...evidence, result: { outputs: [{ ...output, values: firstResponse(output.values) }] } };
}

function diagnostics(label, partition, predictions, references, comparisons) {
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
  return { label, observations, rmse: score, referenceRmse: referenceScore, comparisons,
    rmseDifference: score === undefined || referenceScore === undefined ? undefined : score - referenceScore };
}

async function start(entry) {
  let selected = entry.cases[0].id;
  let status = "Loading archived pipeline runs…";
  let busy = true;
  let archive, local, result, ui;
  const scenarios = entry.cases.map(({ id, label }) => ({ id, label }));
  let runtime;
  const sdk = () => runtime ??= Promise.all([
    import(new URL("runtime/core/src/index.js", root)), import(new URL("runtime/methods/index.js", root)),
    import(new URL("sdk_pipeline_prediction.mjs", root)), import(new URL("pipeline_archive_evidence.mjs", root)),
  ]);
  const render = () => {
    const scenario = entry.cases.find(item => item.id === selected);
    const canRun = archive?.saved.recipe.language === "JavaScript";
    const bindingLabel = scenario.language === "Python" ? "Python SDK archive" : "WASM archive";
    const props = { scenarios, selected, status, busy, canRun, result, sourceName: local?.name,
      archives: [[bindingLabel, scenario.native], ["Reference archive", scenario.reference]].map(([label, path]) => ({ label, href: new URL(path, root).href })),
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
      const [{ openN4aContainer }, , , evidence] = await sdk();
      const scenario = entry.cases.find(item => item.id === id);
      const [saved, reference] = await Promise.all([scenario.native, scenario.reference].map(async path =>
        evidence.readEvidence(openN4aContainer, await (await fetchFile(path)).arrayBuffer())));
      evidence.requireEvidence(saved.run.method === method && saved.run.scenario === id,
        "The stored run does not belong to this method and dataset.");
      evidence.verifyReference(saved, reference);
      const python = saved.recipe.language === "Python";
      const stored = saved.dataset.evaluate;
      const partition = python ? { ...stored, y: firstResponse(stored.y) } : stored;
      const values = evidence.predictionValues(partition.sample_ids, python ? firstArchivedResponse(saved) : saved);
      const referenceValues = evidence.predictionValues(partition.sample_ids, python ? firstArchivedResponse(reference) : reference);
      archive = { saved, reference, referenceValues, scenario };
      const check = python ? undefined : evidence.compare(partition.sample_ids, values, reference, scenario.tolerance);
      const comparisons = check ? [{
        label: "Max |Δ prediction| vs reference", difference: check.maxAbsoluteDifference, passed: check.passed,
      }] : [{
        label: "Relative RMSE across all responses",
        difference: scenario.comparison.value,
        passed: scenario.comparison.status === "pass",
      }];
      const width = Array.isArray(stored.y?.[0]) ? stored.y[0].length : 1;
      const label = width > 1 ? `Archived predictions · response 1 of ${width}` : "Archived predictions";
      result = diagnostics(label, partition, values, referenceValues, comparisons);
      status = python ? "Archived Python SDK predictions verified. Use the Python SDK command to replay these recipes."
        : "Ready to replay the saved pipeline.";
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
      observedValues(dataset.evaluate);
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
    busy = true;
    status = "Executing the saved pipeline…";
    render();
    try {
      const [{ N4mRolePipeline }, methods, { sdkPredictions }, evidence] = await sdk();
      const { saved, reference, referenceValues, scenario } = archive;
      const dataset = local?.dataset ?? saved.dataset;
      const partition = dataset.evaluate;
      const predictions = await sdkPredictions(N4mRolePipeline, methods, saved.recipe, dataset);
      const comparisons = local ? undefined : [["Saved WASM run", saved], ["Independent reference", reference]].map(([label, record]) => {
        const check = evidence.compare(partition.sample_ids, predictions, record, scenario.tolerance);
        return { label: `Max |Δ| vs ${label}`, difference: check.maxAbsoluteDifference, passed: check.passed };
      });
      result = diagnostics(local ? "Local dataset predictions" : "Replayed predictions", partition, predictions,
        local ? undefined : referenceValues, comparisons);
      status = `${partition.sample_ids.length} held-out predictions · n4m ${methods.version()}${local ? "" : ` · tolerance ${scenario.tolerance}`}.`;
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

try {
  const catalog = await (await fetchFile("index.json")).json();
  const entry = Object.hasOwn(catalog, method) && catalog[method];
  document.querySelector("#pipeline-method").textContent = entry?.name ?? method ?? "";
  if (entry?.cases?.length) await start(entry);
  else feedback.textContent = "No executable SDK comparison is available for this method.";
} catch (error) {
  feedback.hidden = false;
  feedback.textContent = `Cannot load comparison runs. ${error.message}`;
}
