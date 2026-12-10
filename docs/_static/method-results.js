(async () => {
    const root = document.querySelector("#method-results");
    const status = root.querySelector("#method-result-status");
    const content = root.querySelector("#method-result-content");
    const fixture = root.querySelector("#method-result-fixture");
    const method = new URL(location.href).searchParams.get("method");
    const format = (value) => value == null ? "—" : String(value);
    const name = (run) => run.build ? `${run.implementation} · ${run.build}` : run.implementation;
    const charts = new Map();
    try {
        if (!method || !/^[a-z0-9_.-]+$/i.test(method)) throw new Error("Choose a method from the catalog.");
        const response = await fetch(root.dataset.root + encodeURIComponent(method) + ".json");
        if (!response.ok) throw new Error("No current campaign record was found for this method.");
        const data = await response.json();
        root.querySelector("h1").textContent = data.method.name;
        document.title = `${data.method.name} · Method run details`;
        root.querySelector("#method-result-reference").textContent = data.method.reference?.join(" · ") ||
            data.method.original_reason || "External reference comparison pending";
        const doc = root.querySelector("#method-result-doc");
        doc.href = data.method.documentation;
        doc.hidden = false;
        for (const value of [...new Set([...data.rows, ...data.unpaired].map(row => row.fixture))].sort()) fixture.add(new Option(value, value));
        const gaps = root.querySelector("#method-result-gaps");
        gaps.hidden = !data.gaps.length;
        for (const gap of data.gaps) {
            const item = document.createElement("li");
            item.textContent = [gap.fixture, gap.profile, gap.reason].filter(Boolean).join(" · ");
            gaps.querySelector("ul").append(item);
        }
        function render() {
            const rows = data.rows.filter(row => !fixture.value || row.fixture === fixture.value);
            const unpaired = data.unpaired.filter(run => !fixture.value || run.fixture === fixture.value);
            status.textContent = `${rows.length} matched C++ comparisons${unpaired.length ? ` · ${unpaired.length} other executed runs` : ""}`;
            for (const section of content.querySelectorAll("[data-mode]")) {
                const mode = section.dataset.mode;
                const selected = rows.filter(row => row.mode === mode);
                const fragments = document.createDocumentFragment();
                const points = [];
                for (const [index, row] of selected.entries()) {
                    const element = document.createElement("tr");
                    const identifier = `${mode}-${index}`;
                    element.id = identifier;
                    const heading = document.createElement("th");
                    heading.scope = "row";
                    heading.textContent = row.fixture;
                    const digest = document.createElement("small");
                    digest.textContent = row.fixture_sha256;
                    heading.append(digest);
                    element.append(heading);
                    const provenance = [row.left.timing_scope, row.right.timing_scope, row.hardware, row.left.entry_point,
                        row.left.recipe_sha256 && `Recipe SHA-256 ${row.left.recipe_sha256}`,
                        row.right.recipe_sha256 && `Comparator recipe SHA-256 ${row.right.recipe_sha256}`,
                        row.left.output_sha256 && `Output SHA-256 ${row.left.output_sha256}`,
                        row.right.output_sha256 && `Comparator output SHA-256 ${row.right.output_sha256}`, row.reason];
                    for (const value of [name(row.left), name(row.right), row.delta == null ? "—" : `${format(row.delta)} · ${row.metric}`,
                        format(row.atol), format(row.left.elapsed_ms), format(row.right.elapsed_ms), row.verdict, provenance.filter(Boolean).join(" · ")]) {
                        element.insertCell().textContent = value;
                    }
                    fragments.append(element);
                    points.push({ archive: identifier, scenario: row.fixture, dataset: row.fixture, implementation: name(row.left),
                        role: row.relation, language: row.left.language, version: row.left.version, comparison: name(row.right),
                        metric: row.metric, difference: row.delta ?? undefined, milliseconds: row.left.elapsed_ms,
                        timingScope: row.left.timing_scope, hardware: row.hardware, outcome: row.status });
                }
                for (const run of unpaired.filter(run => run.mode === mode)) {
                    const element = document.createElement("tr");
                    const heading = document.createElement("th");
                    heading.scope = "row";
                    heading.textContent = run.fixture;
                    element.append(heading);
                    const provenance = [run.timing_scope, run.hardware, run.entry_point,
                        run.recipe_sha256 && `Recipe SHA-256 ${run.recipe_sha256}`, `Output SHA-256 ${run.output_sha256}`];
                    for (const value of [name(run), "—", "—", "—", format(run.elapsed_ms), "—", "Executed", provenance.filter(Boolean).join(" · ")]) {
                        element.insertCell().textContent = value;
                    }
                    fragments.append(element);
                }
                section.querySelector("tbody").replaceChildren(fragments);
                const view = section.querySelector(".method-result-chart");
                charts.get(mode)?.unmount();
                if (points.length) charts.set(mode, Nirs4allUIBrowser.mountPipelineRunOverview(view, {
                    runs: points, mode: mode === "cli" ? "CLI" : "n4a pipeline", onSelect: run => {
                        document.getElementById(run.archive)?.scrollIntoView({ block: "nearest" });
                    },
                }));
                section.hidden = !points.length && !unpaired.some(run => run.mode === mode);
            }
        }
        fixture.addEventListener("change", render);
        content.hidden = false;
        render();
        if (!data.rows.length && !data.unpaired.length) status.textContent = "Matched C++ runs are pending for this method.";
    } catch (error) {
        status.textContent = error.message;
    }
})();
