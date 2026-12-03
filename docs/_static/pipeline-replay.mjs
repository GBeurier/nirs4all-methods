const host = document.querySelector("#pipeline-replay");
const root = new URL(host.dataset.root, document.baseURI);
const controls = document.querySelector("#pipeline-controls");
const select = document.querySelector("#pipeline-scenario");
const button = document.querySelector("#pipeline-run");
const status = document.querySelector("#pipeline-status");
const results = document.querySelector("#pipeline-results");
const archives = document.querySelector("#pipeline-archives");
const method = new URLSearchParams(location.search).get("method");

async function fetchFile(path) {
  const url = new URL(path, root);
  if (!url.href.startsWith(root.href)) throw new Error("Invalid qualification asset path.");
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Qualification asset returned HTTP ${response.status}.`);
  return response;
}

try {
  const catalog = await (await fetchFile("index.json")).json();
  const entry = Object.hasOwn(catalog, method) && catalog[method];
  document.querySelector("#pipeline-method").textContent = entry?.name ?? method ?? "";
  if (!entry?.cases?.length) {
    status.textContent = "No executable SDK comparison is available for this method.";
  } else {
    for (const [index, scenario] of entry.cases.entries()) select.add(new Option(scenario.label, index));
    function showArchives() {
      const { native, reference } = entry.cases[Number(select.value)];
      archives.replaceChildren();
      for (const [label, path] of [["WASM archive", native], ["Reference archive", reference]]) {
        const anchor = document.createElement("a");
        anchor.href = new URL(path, root);
        anchor.textContent = label;
        anchor.download = "";
        archives.append(anchor, " ");
      }
      results.replaceChildren();
      status.textContent = "Ready to replay.";
    }
    controls.hidden = false;
    select.addEventListener("change", showArchives);
    showArchives();
    button.addEventListener("click", async () => {
      button.disabled = select.disabled = true;
      results.replaceChildren();
      status.textContent = "Executing the saved pipeline…";
      try {
        const [{ openN4aContainer, N4mRolePipeline }, methods, { sdkPredictions }, evidence] = await Promise.all([
          import(new URL("runtime/core/src/index.js", root)), import(new URL("runtime/methods/index.js", root)),
          import(new URL("sdk_pipeline_prediction.mjs", root)), import(new URL("pipeline_archive_evidence.mjs", root)),
        ]);
        const scenario = entry.cases[Number(select.value)];
        const [saved, reference] = await Promise.all([scenario.native, scenario.reference].map(async path =>
          evidence.readEvidence(openN4aContainer, await (await fetchFile(path)).arrayBuffer())));
        evidence.requireEvidence(saved.run.method === method && saved.run.scenario === scenario.id,
          "The stored run does not belong to this method and scenario.");
        evidence.verifyReference(saved, reference);
        const predictions = await sdkPredictions(N4mRolePipeline, methods, saved.recipe, saved.dataset);
        const ids = saved.dataset.evaluate.sample_ids;
        for (const [label, archived] of [["Saved WASM run", saved], ["Independent reference", reference]]) {
          const outcome = evidence.compare(ids, predictions, archived, scenario.tolerance);
          const li = document.createElement("li");
          li.textContent = `${label} · Δ ${outcome.maxAbsoluteDifference.toExponential(2)} · ${outcome.passed ? "within tolerance" : "outside tolerance"}`;
          results.append(li);
        }
        status.textContent = `${ids.length} held-out predictions · n4m ${methods.version()} · tolerance ${scenario.tolerance}.`;
      } catch (error) {
        status.textContent = `Replay failed. ${error.message}`;
      } finally {
        button.disabled = select.disabled = false;
      }
    });
  }
} catch (error) {
  status.textContent = `Cannot load comparison runs. ${error.message}`;
}
