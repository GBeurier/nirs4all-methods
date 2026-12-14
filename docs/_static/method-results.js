/* Method run details: every measured implementation against the portable C++ anchor of its mode and fixture.
 * The page displays speed ratios from dedicated timing receipts. */
(async () => {
    const root = document.querySelector("#method-results");
    const status = root.querySelector("#method-result-status");
    const content = root.querySelector("#method-result-content");
    const fixturesGroup = root.querySelector("#method-result-fixture");
    const verdictGroup = root.querySelector("#method-result-verdict");
    const typeGroup = root.querySelector("#method-result-types");
    const routeGroup = root.querySelector("#method-result-routes");
    const buildGroup = root.querySelector("#method-result-builds");
    const baselineGroup = root.querySelector("#method-result-baseline");
    const modeGroup = root.querySelector("#method-result-mode");
    const metricGroup = root.querySelector("#method-result-metric");
    const runSection = root.querySelector("#method-result-runs");
    const selectionBar = root.querySelector("#method-result-selection");
    const assets = root.dataset.assets;
    const query = new URL(location.href).searchParams;
    const fromCatalogue = query.get("view") === "catalogue" && root.dataset.catalogueRoot;
    const embedded = query.get("embedded") === "1" && window.parent !== window;
    document.body.classList.toggle("n4c-embedded-results", Boolean(embedded));
    const method = query.get("method");
    const MODES = { cli: "CLI", sdk: "n4a" };
    let chart;
    let fixture;
    // Display names for fixtures (fixture-labels.js). Identifiers, digests and filter values stay as recorded.
    const digests = new Map();
    const fixtureName = value => window.n4cFixtures ? window.n4cFixtures.nameOf(value, digests.get(value)) : value;
    const fixtureTitle = value => window.n4cFixtures ? window.n4cFixtures.inline(value, digests.get(value)) : `<b>${escape(value)}</b>`;
    const fixtureChip = value => window.n4cFixtures ? window.n4cFixtures.capsule(value, digests.get(value)) : filterButton(value, escape(value));

    const ROUTES = {
        python: ["Python", "python"], r: ["R", "r"], js_wasm: ["JavaScript / WASM", "wasm"],
        octave: ["GNU Octave", "octave"], rust_linked: ["Rust, linked", "rust"], rust_dynamic: ["Rust, dynamic loading", "rust"],
    };
    const ROUTE_ORDER = Object.keys(ROUTES);
    const LANGUAGE_ROUTE = { python: "python", r: "r", "gnu octave": "octave", javascript: "js_wasm", rust: "rust_linked" };
    const LANGUAGE_ICON = {
        python: "python", r: "r", "gnu octave": "octave", octave: "octave", javascript: "javascript",
        "c++": "cplusplus", rust: "rust", matlab: "matlab",
    };
    const BUILDS = {
        "dev-release": "Portable", "blas-on": "BLAS", "omp-on": "OpenMP", "blas-omp": "BLAS + OpenMP", "cuda-on": "CUDA",
        "analysis-all": "Analysis build", "emscripten-analysis": "Emscripten analysis build",
    };
    const PORTABLE = new Set(["dev-release", "analysis-all", "emscripten-analysis", undefined, null]);
    const GROUP_ORDER = ["portable", "blas-on", "omp-on", "blas-omp", "cuda-on"];
    const BUILD_CHIPS = { portable: "Portable", "blas-on": "BLAS", "omp-on": "OpenMP", "blas-omp": "BLAS + OpenMP", "cuda-on": "CUDA build" };
    const CUDA_NOTE = "CUDA build. GPU execution requires a dispatch trace.";
    const CLOCKS = {
        "cli-warm": ["CLI warm-call pair", "Dedicated paired measurement of warm direct calls of the reference and portable C++."],
        "sdk-pipeline": ["n4a pipeline, end to end", "Both implementations timed inside the same SDK pipeline."],
        "sdk-operator": ["n4a method", "Time spent in the tested method inside the same SDK pipeline."],
    };
    const TYPES = {
        anchor: "n4m anchor", reference: "Primary reference", secondary: "Secondary reference", unqualified: "Unqualified reference",
        binding: "n4m binding", variant: "Native build", control: "Control",
    };
    const TYPE_ORDER = { anchor: 0, reference: 1, secondary: 2, unqualified: 2, control: 3, variant: 4, binding: 5 };
    const SECONDARY_STATUS = {
        equivalent: "Equivalent", "equivalent-on-domain": "Equivalent on a declared domain",
        "known-divergence": "Known divergence", unqualified: "Unqualified",
    };
    const EQUIVALENCE = { within: "Within the equivalence budget", outside: "Outside the equivalence budget" };
    const VERDICTS = { "pass-documented": ["✓", "Pass with witnessed discrepancy"], "insufficient-evidence": ["–", "Insufficient evidence"], pass: ["✓", "Pass"], warning: ["!", "Warning"], fail: ["×", "Fail"], gap: ["–", "Coverage gap"], "pending-requalification": ["", "Pending requalification"] };
    const HOURGLASS = '<svg class="n4c-hourglass" width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 1.5h9M3.5 14.5h9M4.5 1.5c0 3.5 3.5 4.5 3.5 6.5S4.5 11 4.5 14.5M11.5 1.5c0 3.5-3.5 4.5-3.5 6.5s3.5 3 3.5 6.5"/></svg>';

    const escape = value => String(value ?? "").replace(/[&<>"']/g, character => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    })[character]);
    const scientific = value => value.toExponential(2).replace(/\.?0+e/, "e").replace("e+", "e");
    function number(value) {
        if (value == null) return "—";
        if (value === 0) return "0";
        const magnitude = Math.abs(value);
        if (magnitude < 1e-3 || magnitude >= 1e5) return scientific(value);
        return String(Number(value.toPrecision(3)));
    }
    const timeFormat = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 3 });
    const milliseconds = value => value == null ? "—" : `${timeFormat.format(value)} ms`;
    const ratioFormat = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 3, useGrouping: false });
    const multiplier = value => `${ratioFormat.format(value)}×`;
    const icon = (lang, label) => lang
        ? `<img class="n4mc-lang" src="${assets}method-languages/${escape(lang)}.svg" alt="${escape(label)}" width="15" height="15">` : "";
    const logo = () => `<img class="n4c-logo" src="${assets}brand/methods-icon.svg" alt="n4m" width="15" height="15">`;
    const badge = key => {
        const [mark, label] = VERDICTS[key];
        return `<span class="n4c-badge is-${escape(key)}"><span aria-hidden="true">${mark}</span> ${label}</span>`;
    };
    const filterButton = (value, label, style = "n4c-chip") =>
        `<button type="button" class="${style}" data-value="${escape(value)}" aria-pressed="false">${label}</button>`;
    /* Show/hide chips with an "only" shortcut. Entries: [value, label HTML, class, tooltip id, plain name]. */
    function toggleChips(group, title, entries) {
        group.innerHTML = `<span class="n4c-filter-label" aria-hidden="true">${escape(title)}</span>`
            + entries.map(([value, label, style, tipId, name]) => `<span class="n4c-toggle">`
                + `<button type="button" class="${style}" data-value="${escape(value)}" aria-pressed="true"`
                + `${tipId ? ` data-tip aria-describedby="${tipId}"` : ""}>${label} <span class="n4mc-cat-count" data-count></span></button>`
                + `<button type="button" class="n4c-only" data-only="${escape(value)}" aria-label="Show only ${escape(name || value)}">only</button></span>`).join("")
            + '<button type="button" class="n4c-chip n4c-show-all" data-all hidden>Show all</button>';
        return window.n4cToggleFilter(group);
    }
    let tipCount = 0;
    function tip(text) {
        const id = `n4c-tip-${++tipCount}`;
        return { id, span: `<span hidden id="${id}">${escape(text)}</span>` };
    }

    try {
        if (!method || !/^[a-z0-9_.-]+$/i.test(method)) throw new Error("Choose a method from the catalog.");
        const evidenceRoot = fromCatalogue || root.dataset.root;
        const evidence = `${evidenceRoot}${encodeURIComponent(method)}.json?v=${root.dataset.revision}`;
        const response = await fetch(evidence);
        if (!response.ok) throw new Error("No current campaign record was found for this method.");
        const data = await response.json();
        const card = data.method;
        if (data.hosts || card.timing_review === "sampled" || fromCatalogue) {
            const download = root.querySelector("#method-result-timing-download");
            download.href = evidence;
            download.hidden = false;
        }
        window.n4cFixtures?.register(data.fixture_labels);
        const labels = data.labels || {};
        renderHeader(card, data.rows.some(row => row.initial));

        const rows = data.rows.map((row, index) => describe(row, index, labels));
        const anchorLabel = data.hosts ? "n4m in each mode" : "Portable C++";
        const unpaired = data.unpaired.map((run, index) => describeRun(run, index, labels));
        const sdkTimings = data.sdk_timing_pairs || [];
        const cliTimings = data.cli_timing_pairs || [];
        const timingPairs = [
            ...cliTimings.map(pair => ({ ...pair, mode: "cli" })),
            ...sdkTimings.map(pair => ({ ...pair, mode: "sdk" })),
        ];
        timingPairs.forEach((pair, index) => { pair.id = `timing-${pair.mode}-${index}`; });
        const pairsByReference = new Map();
        for (const pair of timingPairs) {
            const key = JSON.stringify([pair.mode, pair.fixture, pair.fixture_sha256, pair.reference]);
            if (!pairsByReference.has(key)) pairsByReference.set(key, []);
            pairsByReference.get(key).push(pair);
        }
        for (const row of rows) {
            if (row.implementation.role !== "reference") continue;
            row.pairs = pairsByReference.get(JSON.stringify([row.mode, row.fixture, row.fixture_sha256, row.implementation.id]))?.filter(pair => !pair.reference_id || pair.reference_id === row.implementation.reference_id) || [];
            row.hasTimingPair = row.pairs.length > 0;
        }
        if (data.hosts) renderHosts(data.hosts, data.comparators);
        renderSummary(card, rows, unpaired);
        renderSettings(card, rows, unpaired, labels);
        renderAgreement(card, data.reference_agreement || {});
        renderGaps([...data.gaps, ...(data.timing_gaps || [])]);
        const inapplicable = new Map();
        for (const matrix of data.host_matrix || []) {
            for (const [cell, reason] of Object.entries(matrix.not_applicable)) {
                if (!inapplicable.has(reason)) inapplicable.set(reason, new Set());
                inapplicable.get(reason).add(cell);
            }
        }
        const declarations = root.querySelector("#method-result-host-not-applicable");
        declarations.hidden = !inapplicable.size;
        declarations.querySelector("ul").replaceChildren(...Array.from(inapplicable, ([reason, cells]) => {
            const item = document.createElement("li");
            item.textContent = reason + " " + [...cells].sort().join(", ");
            return item;
        }));


        const runs = [...rows, ...unpaired];
        for (const item of runs) digests.set(item.fixture, item.fixture_sha256);
        const byId = new Map(runs.map(item => [item.id, item]));
        const fixtures = [...new Set(runs.map(item => item.fixture))].sort();
        fixturesGroup.innerHTML = filterButton("", "All fixtures") + fixtures.map(fixtureChip).join("");
        const fixturePanel = fixturesGroup.closest("details");
        const fixtureSummary = fixturePanel.querySelector("summary");
        fixturePanel.hidden = fixtures.length < 2;
        fixture = window.n4cButtonFilter(fixturesGroup);
        const modes = Object.entries(MODES).filter(([key]) => runs.some(item => item.mode === key));
        modeGroup.innerHTML = filterButton("", "Both modes") +
            modes.map(([key, label]) => filterButton(key, label)).join("");
        modeGroup.hidden = modes.length < 2;
        const mode = window.n4cButtonFilter(modeGroup);
        const metrics = [...new Set(rows.map(row => row.metric).filter(Boolean))].sort();
        metricGroup.innerHTML = filterButton("", "All metrics") +
            metrics.map(metric => filterButton(metric, escape(metric))).join("");
        metricGroup.hidden = metrics.length < 2;
        const metric = window.n4cButtonFilter(metricGroup);
        const presentTypes = [...new Set(runs.map(item => item.type))].sort((a, b) => TYPE_ORDER[a] - TYPE_ORDER[b]);
        const types = toggleChips(typeGroup, "Implementations",
            presentTypes.map(type => [type, escape(TYPES[type]), `n4c-type-chip is-${type}`, "", TYPES[type]]));
        const presentRoutes = [...new Set(runs.map(item => item.route).filter(Boolean))]
            .sort((a, b) => (ROUTE_ORDER.indexOf(a) + 1 || 99) - (ROUTE_ORDER.indexOf(b) + 1 || 99) || a.localeCompare(b));
        const routes = toggleChips(routeGroup, "Bindings", presentRoutes.map(route => {
            const [name, lang] = ROUTES[route] || [route];
            return [route, `${icon(lang, "")}${escape(name)}`, "n4c-type-chip is-binding", "", name];
        }));
        routeGroup.hidden = presentRoutes.length < 2;
        const presentBuilds = GROUP_ORDER.filter(key => runs.some(item => item.buildKey === key));
        // A binding group counts builds unless two of its rows share a build (another entry point).
        const routeUnits = new Map(presentRoutes.map(route => {
            const members = new Map();
            for (const item of rows) if (item.route === route) members.set(JSON.stringify([item.buildKey, item.label.detail || ""]), item.buildKey);
            return [route, new Set(members.values()).size === members.size ? "builds" : "variants"];
        }));
        const builds = toggleChips(buildGroup, "n4m builds", presentBuilds.map(key =>
            [key, escape(BUILD_CHIPS[key]), "n4c-type-chip is-variant", key === "cuda-on" ? "tip-cuda-build" : "", BUILD_CHIPS[key]]));
        buildGroup.hidden = presentBuilds.length < 2;
        const verdictButtons = [filterButton("", "All verdicts")];
        for (const key of Object.keys(VERDICTS)) {
            const count = rows.filter(row => row.status === key).length;
            if (count) verdictButtons.push(filterButton(key, `${badge(key)} <strong>${count}</strong>`));
        }
        verdictGroup.innerHTML = verdictButtons.join("");
        const verdict = window.n4cButtonFilter(verdictGroup);
        const referenceRows = rows.filter(row => row.type === "reference");
        const referenceFixtures = new Set(referenceRows.map(row => row.fixture)).size;
        const baselines = new Map();
        for (const row of rows) {
            if (row.type !== "secondary" || row.anchor.role !== "native" || !Number.isFinite(row.delta)) continue;
            const key = `secondary:${row.implementation.reference_id}`;
            if (!baselines.has(key)) baselines.set(key, { name: row.label.name, rows: [] });
            baselines.get(key).rows.push(row);
        }
        baselineGroup.innerHTML = '<span class="n4c-filter-label" aria-hidden="true">Chart baseline</span>'
            + filterButton("", `${anchorLabel} <span class="n4mc-cat-count">every comparison</span>`)
            + (referenceRows.length ? filterButton("reference", `Primary reference <span class="n4mc-cat-count">${referenceFixtures} of ${fixtures.length} fixture${fixtures.length === 1 ? "" : "s"}</span>`) : "")
            + [...baselines].map(([key, entry]) => filterButton(key, escape(entry.name))).join("");
        baselineGroup.hidden = !referenceRows.length && !baselines.size;
        const baseline = window.n4cButtonFilter(baselineGroup);
        fixture.value = query.get("fixture") || "";
        verdict.value = query.get("verdict") || "";
        types.value = query.get("type") || "";
        routes.value = query.get("route") || "";
        builds.value = query.get("build") || "";
        mode.value = modes.some(([key]) => key === query.get("mode")) ? query.get("mode") : "";
        metric.value = query.get("metric") || "";
        baseline.value = query.get("baseline") || "";
        let picked = new Set((query.get("run") || "").split(",").filter(Boolean));
        let chartProps;
        const advancedChart = Boolean(window.Nirs4allUIBrowser?.mountMethodRunChart);

        function remember() {
            const url = new URL(location.href);
            const state = { fixture, type: types, route: routes, build: builds, verdict, mode, metric, baseline };
            for (const [key, filter] of Object.entries(state)) {
                if (filter.value) url.searchParams.set(key, filter.value);
                else url.searchParams.delete(key);
            }
            if (picked.size && picked.size <= 20) url.searchParams.set("run", [...picked].join(","));
            else url.searchParams.delete("run");
            if (url.href !== location.href) history.replaceState(null, "", url);
        }
        /* One predicate for the table, the chart and the chip counts. `except` ignores one chip group. */
        function passes(item, except) {
            if (fixture.value && item.fixture !== fixture.value) return false;
            if (mode.value && item.mode !== mode.value) return false;
            if (except !== "type" && !types.has(item.type)) return false;
            if (except !== "route" && item.route && !routes.has(item.route)) return false;
            if (except !== "build" && item.buildKey && !builds.has(item.buildKey)) return false;
            if (item.unpaired) return !verdict.value && !metric.value;
            return (!verdict.value || item.status === verdict.value) && (!metric.value || item.metric === metric.value);
        }
        function countChips() {
            for (const [group, name, key] of [[typeGroup, "type", "type"], [routeGroup, "route", "route"], [buildGroup, "build", "buildKey"]]) {
                const counts = new Map();
                for (const item of runs) if (passes(item, name)) counts.set(item[key], (counts.get(item[key]) || 0) + 1);
                for (const button of group.querySelectorAll("button[data-value]")) {
                    const count = counts.get(button.dataset.value) || 0;
                    button.querySelector("[data-count]").textContent = count.toLocaleString("en-US");
                    button.classList.toggle("is-empty", !count);
                }
            }
        }
        function render() {
            fixtureSummary.textContent = fixture.value ? `Fixture · ${fixtureName(fixture.value)}` : `All fixtures (${fixtures.length})`;
            renderFixtureSettings(data.fixture_settings || {});
            const selected = rows.filter(row => passes(row));
            const others = unpaired.filter(item => passes(item));
            const scope = row => (!fixture.value || row.fixture === fixture.value) && (!mode.value || row.mode === mode.value)
                && (!verdict.value || row.status === verdict.value) && (!metric.value || row.metric === metric.value);
            const pairs = data.hosts
                ? [...new Map(selected.flatMap(row => row.pairs || []).map(pair => [pair.id, pair])).values()]
                : baseline.value === "reference" || types.has("reference")
                ? [...new Map(referenceRows.filter(scope).flatMap(row => row.pairs).map(pair => [pair.id, pair])).values()] : [];
            const alternate = baselines.get(baseline.value);
            const plot = baseline.value === "reference" ? referenceChart(selected, pairs, scope)
                : alternate ? referenceChart(selected, [], scope, alternate) : anchorChart(selected, others, pairs);
            const parts = [`${selected.length} of ${rows.length} comparisons`];
            if (unpaired.length) parts.push(`${others.length} of ${unpaired.length} other executed runs`);
            if (plot.covered) parts.push(`${plot.covered.size} linked to the selected baseline`);
            status.textContent = parts.join(" · ");
            renderRuns(selected, others, plot.covered);
            renderTimingPairs(pairs);
            if (data.reference_pairs?.length) {
                const panel = root.querySelector("#reference-pairs");
                const matches = data.reference_pairs.filter(row =>
                    (!fixture.value || row.fixture === fixture.value) && (!mode.value || row.mode === mode.value));
                panel.hidden = !matches.length;
                panel.querySelector("tbody").innerHTML = matches.map(row =>
                    `<tr><th scope="row">${fixtureTitle(row.fixture)}</th><td>${escape(row.left.implementation)}</td>`
                    + `<td>${escape(row.right.implementation)}</td><td>${escape(row.metric)}</td>`
                    + `<td>${number(row.delta)}</td><td>${escape(row.reason || EQUIVALENCE[row.equivalence] || "Not scored")}</td></tr>`
                ).join("");
            }
            renderChart(plot);
            countChips();
            picked = new Set([...picked].filter(id => document.getElementById(id)));
            applySelection();
            remember();
        }
        for (const group of [fixturesGroup, verdictGroup, typeGroup, routeGroup, buildGroup, modeGroup, metricGroup, baselineGroup]) {
            group.addEventListener("change", render);
        }
        content.addEventListener("click", event => {
            if (event.target.closest('a[href="#method-result-timings"]')) {
                root.querySelector("#method-result-timings").open = true;
            }
            const row = event.target.closest(".n4c-compare tr.n4c-row[id], #method-result-timings tbody[id]");
            if (row && !event.target.closest("a, button")) select([row.id], false);
        });
        content.addEventListener("keydown", event => {
            const line = event.key === "Enter" && event.target.closest(".n4c-compare .n4c-impl-line");
            if (line) select([line.closest("tr").id], false);
        });
        selectionBar.addEventListener("click", event => {
            const action = event.target.closest("button[data-action]")?.dataset.action;
            if (action === "clear") select([], false);
            if (action === "show") reveal(true);
        });
        content.hidden = false;
        render();
        if (!rows.length && !unpaired.length) status.textContent = "Matched C++ runs are pending for this method.";
        if (fromCatalogue || data.hosts) root.querySelector("#method-result-comparison-table").open = true;
        if (embedded && data.hosts) {
            fixturePanel.open = false;
            const controls = root.querySelector(".n4c-detail-filters");
            content.prepend(controls);
            controls.after(runSection);
        }
        if (location.hash === "#reference-pairs") {
            const panel = root.querySelector("#reference-pairs");
            panel.open = true;
            panel.scrollIntoView({ block: "start" });
        } else if (mode.value && !embedded) runSection.scrollIntoView({ block: "start" });

        function select(ids, fromChart) {
            picked = new Set(ids);
            applySelection();
            if (chart && chartProps) chart.update({ ...chartProps, selected: advancedChart ? [...picked] : [...picked][0] });
            if (fromChart) reveal(false);
            remember();
        }
        function applySelection() {
            for (const element of content.querySelectorAll(".is-selected")) element.classList.remove("is-selected");
            const found = [...picked].map(id => document.getElementById(id)).filter(Boolean);
            for (const element of found) element.classList.add("is-selected");
            const message = selectionBar.querySelector("[role=status]");
            const actions = selectionBar.querySelector(".n4c-selection-actions");
            actions.hidden = !found.length;
            if (!found.length) {
                message.textContent = "";
                return;
            }
            const first = byId.get(found[0].id);
            const timing = timingPairs.find(pair => pair.id === found[0].id);
            const what = first ? [first.label.name, first.label.build && (BUILDS[first.label.build] || first.label.build), MODES[first.mode], fixtureName(first.fixture)]
                : [timing && `${MODES[timing.mode]} paired reference timing`, timing && fixtureName(timing.fixture)];
            message.textContent = `Selected ${found.length === 1 ? "" : `${found.length} runs, first `}${what.filter(Boolean).join(" · ")}.`;
        }
        function reveal(focus) {
            const first = [...picked].map(id => document.getElementById(id)).find(Boolean);
            if (!first) return;
            const timings = first.closest("#method-result-timings");
            if (timings) timings.open = true;
            const tablePanel = first.closest("#method-result-comparison-table");
            if (tablePanel) tablePanel.open = true;
            const scroller = first.closest(".n4c-table-scroll");
            if (focus) {
                first.scrollIntoView({ block: "center" });
                (first.querySelector(".n4c-impl-line") || first).focus({ preventScroll: true });
            } else if (scroller) {
                const offset = first.getBoundingClientRect().top - scroller.getBoundingClientRect().top;
                scroller.scrollTop += offset - scroller.clientHeight / 3;
            }
        }
        function renderChart(props) {
            const view = runSection.querySelector(".method-result-chart");
            const summary = runSection.querySelector("#chart-clock-note");
            summary.hidden = !data.hosts || !props.marks.some(mark => mark.panel === "time");
            summary.textContent = baseline.value
                ? "Time change compares n4m with the selected reference."
                : "Time change compares each reference with n4m. Positive values mean the reference took longer.";
            if (props.marks.length && advancedChart) {
                chartProps = {
                    ...props.chart,
                    marks: props.chart.marks.map(mark => ({ ...mark, fixtureLabel: fixtureName(mark.fixture) })),
                    onSelect: ids => select(ids, true),
                };
                const next = { ...chartProps, selected: [...picked] };
                if (chart) chart.update(next);
                else chart = Nirs4allUIBrowser.mountMethodRunChart(view, next);
            } else if (props.marks.length && window.Nirs4allUIBrowser?.mountPipelineRunOverview) {
                const series = new Map(props.chart.series.map(item => [item.id, item]));
                const runs = props.marks.map(mark => {
                    const item = series.get(mark.series);
                    return {
                        archive: mark.id, scenario: mark.fixture, dataset: fixtureName(mark.fixture),
                        implementation: [MODES[mark.mode], item.label, mark.clock && CLOCKS[mark.clock][0]].filter(Boolean).join(" · "),
                        implementationId: mark.clock ? `${item.id}:${mark.clock}` : item.id,
                        role: item.role, comparison: props.chart.baselineLabel,
                        ...(mark.panel === "time" ? { timeChange: (mark.value - 1) * 100 }
                            : { difference: mark.value, metric: props.chart.differenceLabel, outcome: mark.outcome }),
                    };
                });
                chartProps = { runs, mode: "campaign", chartOnly: true, onSelect: run => select([run.archive], true) };
                const next = { ...chartProps, selected: [...picked][0] };
                if (chart) chart.update(next);
                else chart = Nirs4allUIBrowser.mountPipelineRunOverview(view, next);
            } else if (chart) {
                chart.unmount();
                chart = undefined;
                chartProps = undefined;
            }
            view.hidden = !chart;
            selectionBar.hidden = !chart;
        }

        /* Chart rows: one per implementation, shared by its CLI and n4a runs. Builds of one binding form a group. */
        function chartSeries(item) {
            const { label, type } = item;
            const iconSrc = label.icon ? `${assets}method-languages/${label.icon}.svg` : undefined;
            const base = { role: type, roleLabel: TYPES[type], ...(iconSrc && { iconSrc }) };
            if (type === "anchor") return { ...base, id: "anchor", label: "Portable n4m C++" };
            if (type === "variant") {
                return { ...base, id: `variant:${item.buildKey}`, label: "n4m C++", detail: BUILD_CHIPS[item.buildKey],
                    group: { id: "variant", label: "n4m C++ builds", unit: "builds", ...(iconSrc && { iconSrc }) },
                    ...(item.buildKey === "cuda-on" && { note: CUDA_NOTE }) };
            }
            if (type === "binding") {
                return { ...base, id: JSON.stringify([type, item.route, item.buildKey, label.detail || ""]), label: label.name,
                    detail: BUILD_CHIPS[item.buildKey] || item.buildKey,
                    ...(label.detail && { subtitle: label.detail }),
                    group: { id: `route:${item.route}`, label: label.name, unit: routeUnits.get(item.route), ...(iconSrc && { iconSrc }) },
                    ...(item.buildKey === "cuda-on" && { note: CUDA_NOTE }) };
            }
            return { ...base, id: `${type}:${label.name}`, label: label.name };
        }
        function seriesOrder(a, b) {
            return TYPE_ORDER[a.item.type] - TYPE_ORDER[b.item.type] || a.item.label.order - b.item.label.order
                || GROUP_ORDER.indexOf(a.item.buildKey) - GROUP_ORDER.indexOf(b.item.buildKey)
                || a.series.label.localeCompare(b.series.label);
        }
        function collectSeries(items, first) {
            const found = new Map();
            for (const item of items) {
                const series = chartSeries(item);
                if (!found.has(series.id)) found.set(series.id, { series, item });
            }
            return [...first, ...[...found.values()].sort(seriesOrder).map(entry => entry.series)];
        }
        function chartModes(items) {
            return Object.entries(MODES).filter(([key]) => items.some(item => item.mode === key)).map(([id, label]) => ({ id, label }));
        }
        function commonMetric(items) {
            if (metric.value) return metric.value;
            const counts = new Map();
            for (const item of items) if (item.metric) counts.set(item.metric, (counts.get(item.metric) || 0) + 1);
            return [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))[0]?.[0];
        }
        function metricNote(items, shown) {
            const others = new Set(items.map(item => item.metric).filter(value => value && value !== shown));
            return others.size ? ` ${others.size} other metric${others.size === 1 ? " is" : "s are"} listed in the table. Use the metric filter to chart one.` : "";
        }
        function cudaNote(series) {
            return series.some(item => item.note === CUDA_NOTE) ? [CUDA_NOTE] : [];
        }
        function anchorChart(selected, others, pairs) {
            const items = selected.filter(row => row.type !== "anchor");
            const shownMetric = commonMetric(items.filter(row => Number.isFinite(row.delta))) || commonMetric(items);
            const marks = [];
            for (const row of items) {
                if (row.metric !== shownMetric || !Number.isFinite(row.delta)) continue;
                marks.push({ id: row.id, series: chartSeries(row).id, mode: row.mode, fixture: row.fixture, panel: "difference",
                    value: row.delta, outcome: VERDICTS[row.status] ? row.status : "measured" });
            }
            const timed = new Set();
            let runsTimed = 0;
            for (const row of items) {
                const series = chartSeries(row).id;
                const key = JSON.stringify([series, row.mode, row.fixture, row.fixture_sha256]);
                if (timed.has(key)) continue;
                timed.add(key);
                const sdkPair = row.pairs?.find(candidate => candidate.reference_id);
                if (sdkPair) {
                    for (const [clock, reading] of [["sdk-operator", sdkPair.operator], ["sdk-pipeline", sdkPair]]) {
                        marks.push({ id: sdkPair.id, series, mode: row.mode, fixture: row.fixture, panel: "time",
                            value: reading.ratio, clock, detail: `${reading.scope} · reference ${milliseconds(reading.reference_ms)} · n4m ${milliseconds(reading.binding_ms)}` });
                    }
                    runsTimed++;
                    continue;
                }
                const pair = row.pairs?.find(candidate => candidate.mode === "cli");
                if (pair && !pair.reference_limit) {
                    marks.push({ id: pair.id, series, mode: row.mode, fixture: row.fixture, panel: "time", value: pair.ratio,
                        clock: "cli-warm", detail: `${pair.reference_route || "Reference"} ${milliseconds(pair.reference_ms)} · C++ ${milliseconds(pair.native_ms)}` });
                } else continue;
                runsTimed++;
            }
            const series = collectSeries(items, [{ id: "anchor", label: anchorLabel, iconSrc: `${assets}method-languages/cplusplus.svg`,
                role: "anchor", roleLabel: TYPES.anchor, baseline: true }]);
            const differences = marks.filter(mark => mark.panel === "difference").length;
            const context = data.hosts ? [
                `${differences} differences against n4m on the same fixture.${metricNote(items, shownMetric)}`,
                `${runsTimed} paired runs. Ratios divide reference time by n4m time. SDK clocks include adapter overhead.`,
                ...cudaNote(series),
            ] : [
                `Difference: ${differences} comparison${differences === 1 ? "" : "s"} recorded against the portable C++ anchor of the same mode and fixture.${metricNote(items, shownMetric)}`,
                `Time: ${runsTimed} of ${timed.size} runs have a paired clock against portable C++.`
                    + (items.some(row => row.mode === "sdk") ? " n4a runs are timed inside SDK pipelines without a paired C++ clock." : "")
                    + (pairs.some(pair => pair.mode === "sdk") ? " n4a reference timings are paired with an n4m binding: choose the canonical reference baseline to chart them." : ""),
                ...cudaNote(series),
            ];
            if (others.length) context.push(`${others.length} executed run${others.length === 1 ? " has" : "s have"} no recorded comparison and appear${others.length === 1 ? "s" : ""} in the table only.`);
            return { marks, chart: { series, modes: chartModes(items), marks, baselineLabel: anchorLabel, differenceLabel: shownMetric,
                clocks: clocks(data.hosts ? ["cli-warm", "sdk-operator", "sdk-pipeline"] : ["cli-warm"]), context } };
        }
        function referenceChart(selected, pairs, scope, alternate) {
            const references = (alternate?.rows || referenceRows).filter(scope);
            const shownMetric = commonMetric(references);
            const names = [...new Set(references.map(row => row.label.name))];
            const baselineLabel = alternate?.name || "the canonical reference";
            const baselineSeries = { id: "reference-baseline", label: names.join(" / ") || "Primary reference", role: "reference",
                roleLabel: TYPES.reference, baseline: true, ...(references[0]?.label.icon && { iconSrc: `${assets}method-languages/${references[0].label.icon}.svg` }) };
            const anchorSeries = { id: "anchor", label: anchorLabel, iconSrc: `${assets}method-languages/cplusplus.svg`,
                role: "anchor", roleLabel: TYPES.anchor };
            const marks = [];
            const covered = new Set();
            const owners = [];
            for (const row of references) {
                if (row.metric !== shownMetric || !Number.isFinite(row.delta)) continue;
                covered.add(row.id);
                marks.push({ id: row.id, series: "anchor", mode: row.mode, fixture: row.fixture, panel: "difference", value: row.delta,
                    outcome: VERDICTS[row.status] ? row.status : "measured" });
            }
            for (const pair of pairs) {
                const hasRatio = Number.isFinite(pair.ratio) && !pair.reference_limit;
                if (!hasRatio && !pair.operator) continue;
                const samples = pair.samples > 1 ? ` · median of ${pair.samples}` : "";
                if (pair.mode === "cli") {
                    marks.push({ id: pair.id, series: "anchor", mode: "cli", fixture: pair.fixture, panel: "time", value: 1 / pair.ratio,
                        clock: "cli-warm", detail: `C++ ${milliseconds(pair.native_ms)} · ${pair.reference_route || "reference"} ${milliseconds(pair.reference_ms)}${samples}` });
                    continue;
                }
                if (pair.reference_id) {
                    if (!references.some(row => row.pairs?.includes(pair))) continue;
                    for (const [clock, reading] of [["sdk-operator", pair.operator], ["sdk-pipeline", pair]]) {
                        marks.push({ id: pair.id, series: "anchor", mode: "sdk", fixture: pair.fixture, panel: "time",
                            value: 1 / reading.ratio, clock, detail: `${reading.scope} · n4m ${milliseconds(reading.binding_ms)} · reference ${milliseconds(reading.reference_ms)}` });
                    }
                    continue;
                }
                const binding = rows.find(row => row.mode === "sdk" && row.implementation.id === pair.binding
                    && row.fixture === pair.fixture && row.fixture_sha256 === pair.fixture_sha256);
                if (!binding || !types.has(binding.type) || (binding.route && !routes.has(binding.route))
                    || (binding.buildKey && !builds.has(binding.buildKey))) continue;
                const series = chartSeries(binding);
                owners.push(binding);
                for (const other of rows) {
                    if (other.mode === "sdk" && other.implementation.id === pair.binding && other.fixture === pair.fixture) covered.add(other.id);
                }
                if (hasRatio) {
                    marks.push({ id: pair.id, series: series.id, mode: "sdk", fixture: pair.fixture, panel: "time", value: 1 / pair.ratio,
                        clock: "sdk-pipeline", detail: `n4m ${milliseconds(pair.binding_ms)} · reference ${milliseconds(pair.reference_ms)}${samples}` });
                }
                if (pair.operator) {
                    marks.push({ id: pair.id, series: series.id, mode: "sdk", fixture: pair.fixture, panel: "time", value: 1 / pair.operator.ratio,
                        clock: "sdk-operator", detail: `n4m ${milliseconds(pair.operator.binding_ms)} · reference ${milliseconds(pair.operator.reference_ms)} · median of ${pair.operator.samples}` });
                }
            }
            const series = collectSeries(owners, [baselineSeries, anchorSeries]);
            const fixturesWith = mark => new Set(marks.filter(mark).map(item => item.fixture)).size;
            const coverage = [
                `${fixturesWith(item => item.panel === "difference")} fixture${fixturesWith(item => item.panel === "difference") === 1 ? "" : "s"} with a portable C++ difference`,
                fixturesWith(item => item.clock === "cli-warm") && `${fixturesWith(item => item.clock === "cli-warm")} with a CLI warm-call pair`,
                fixturesWith(item => item.clock === "sdk-pipeline") && `${fixturesWith(item => item.clock === "sdk-pipeline")} with n4a pipeline timings`,
                fixturesWith(item => item.clock === "sdk-operator") && `${fixturesWith(item => item.clock === "sdk-operator")} with n4a method timings`,
            ].filter(Boolean);
            const others = new Set(selected.filter(row => row.type !== "reference").map(row => chartSeries(row).id));
            for (const item of series) others.delete(item.id);
            const context = [
                `Measured comparisons with ${baselineLabel} · ${coverage.join(", ")}.${metricNote(references, shownMetric)}`,
                ...(others.size ? [`${others.size} other implementation${others.size === 1 ? " has" : "s have"} comparisons with portable C++. Those rows are dimmed in the table.`] : []),
                ...(pairs.length ? ["Time is n4m time divided by reference time for the same pair. Below 1×, n4m took less time."] : []),
            ];
            return { marks, covered, chart: { series, modes: chartModes(marks), marks, baselineLabel,
                differenceLabel: shownMetric, clocks: clocks(["cli-warm", "sdk-pipeline", "sdk-operator"]), context } };
        }
        function clocks(ids) {
            return ids.map(id => ({ id, label: CLOCKS[id][0], description: CLOCKS[id][1] }));
        }
    } catch (error) {
        status.textContent = error.message;
    }

    /* The primary reference is listed right of portable C++; every other implementation left of it. */
    function describe(row, index, labels) {
        if (row.delta == null && row.validation?.relative_metric === "mismatch fraction") {
            row = { ...row, delta: row.validation.relative_error };
        }
        const primary = row.relation === "primary";
        const implementation = primary ? row.right : row.left;
        const anchor = primary ? row.left : row.right;
        const type = primary ? "reference" : row.relation;
        const build = implementation.build;
        const group = type === "variant" ? build : type === "binding" && !PORTABLE.has(build) ? build : "portable";
        return {
            ...row, index, type, group, implementation, anchor, id: `${row.mode}-row-${index}`, ...facets(implementation, type),
            label: implementationLabel(implementation, type, labels),
        };
    }
    /* Filter keys: the binding route and the n4m build. Other implementations carry neither. */
    function facets(run, type) {
        return {
            ...(type === "binding" && { route: routeOf(run) || "other" }),
            ...((type === "binding" || type === "variant") && { buildKey: PORTABLE.has(run.build) ? "portable" : run.build }),
        };
    }
    function describeRun(run, index, labels) {
        const type = run.role === "native" ? "anchor" : run.role === "variant" ? "variant" : run.role === "binding" ? "binding"
            : run.role === "reference" ? (run.reference_role === "primary" ? "reference" : run.reference_role || "unqualified") : "control";
        return {
            fixture: run.fixture, fixture_sha256: run.fixture_sha256, mode: run.mode,
            type, index, implementation: run, hardware: run.hardware, id: `${run.mode}-run-${index}`, ...facets(run, type),
            group: type === "variant" || (type === "binding" && !PORTABLE.has(run.build)) ? run.build : "portable",
            label: implementationLabel(run, type, labels), unpaired: true,
        };
    }
    /* A recorded clock is shown next to the baseline only when both cover the same work. */
    function sameClock(row) {
        return Boolean(row.implementation.timing_scope) && row.implementation.timing_scope === row.anchor?.timing_scope;
    }
    function routeOf(run) {
        return run.binding_route?.replaceAll("-", "_") || LANGUAGE_ROUTE[(run.language || "").toLowerCase()];
    }
    function implementationLabel(run, type, labels) {
        const language = run.language || "";
        const known = labels[`${language}\u0000${run.implementation}`];
        if (type === "anchor" && run.mode === "sdk" && run.id.startsWith("sdk-") && run.language !== "C++") {
            return { name: run.implementation, icon: LANGUAGE_ICON[language.toLowerCase()], n4m: true, order: 0 };
        }
        if (type === "anchor") return { name: "Portable n4m C++", icon: "cplusplus", n4m: true, order: 0 };
        if (type === "variant") return { name: "n4m C++", icon: "cplusplus", n4m: true, build: run.build, order: 0 };
        if (type === "binding") {
            const route = routeOf(run);
            const [name, lang] = ROUTES[route] || [language, LANGUAGE_ICON[language.toLowerCase()]];
            const detail = /^n4m · /.test(run.implementation) || run.implementation === "Methods Python binding" ? "" : run.implementation;
            return {
                name, detail, icon: lang, n4m: true, order: 1 + Math.max(0, ROUTE_ORDER.indexOf(route)),
                build: PORTABLE.has(run.build) ? undefined : run.build,
            };
        }
        const lang = (known && known.icon) || LANGUAGE_ICON[language.split(" · ")[0].toLowerCase()];
        const name = known ? [known.library, known.callable || known.description].filter(Boolean).join(" · ") : run.implementation;
        return { name: name || run.implementation, icon: lang, order: 0 };
    }
    function provenance(run, extra = []) {
        return [...new Set([
            `${run.language} · ${run.implementation}`,
            run.version && `version ${run.version}`,
            run.build && `build ${BUILDS[run.build] || run.build}`,
            run.entry_point && `entry point ${run.entry_point}`,
            run.timing_scope && `timing boundary: ${run.timing_scope}`,
            run.hardware,
            ...extra,
        ].filter(Boolean))].join(" · ");
    }
    function implementationCell(item, span, extra) {
        const { label, type } = item;
        const description = tip(provenance(item.implementation, [item.hardware, ...(extra || [])]));
        const build = label.build ? `<span class="n4c-build">${escape(BUILDS[label.build] || label.build)}</span>` : "";
        const language = item.implementation.language || "";
        const recipe = item.mode === "sdk" ? item.implementation.recipe_download : null;
        const format = recipe?.match(/^_static\/(?:[\w-]+\/)*[\w.-]+\.(json|ya?ml)$/i)?.[1];
        const recipeLink = format
            ? `<a class="n4c-recipe-download" href="${escape(recipe)}" download>Download ${format.toLowerCase() === "json" ? "JSON" : "YAML"}</a>`
            : "";
        return `<th scope="row"${span > 1 ? ` rowspan="${span}"` : ""} class="n4c-impl is-${type}${label.build ? " has-build" : ""}">`
            + `<span class="n4c-impl-line" tabindex="0" data-tip aria-describedby="${description.id}">`
            + `${label.n4m ? logo() : ""}${icon(label.icon, language)}<span class="n4c-impl-name">${escape(label.name)}</span>${build}</span>`
            + (label.detail ? `<small class="n4c-impl-detail">${escape(label.detail)}</small>` : "")
            + `<span class="n4c-type is-${type}">${escape(TYPES[type])}</span>${recipeLink}${description.span}</th>`;
    }
    function ratioCell(item, span) {
        const attributes = span > 1 ? ` rowspan="${span}"` : "";
        if (item.hasTimingPair) {
            return `<td class="n4c-num n4c-ratio"${attributes}><a href="#method-result-timings">Paired timing</a></td>`;
        }
        return `<td class="n4c-num n4c-ratio is-unpaired"${attributes}>—<span class="n4c-sr"> No matched timing</span></td>`;
    }
    function verdictCell(row) {
        const explanation = row.explanation || row.reason;
        const reason = explanation ? `<small class="n4c-reason">${escape(explanation)}</small>` : "";
        const register = (row.reference_discrepancy_ids || []).map(id =>
            '<a href="divergence-register.html#' + encodeURIComponent(id) + '">Documented reference discrepancy, witnessed</a>'
        ).concat((row.unwitnessed_discrepancy_ids || []).map(id =>
            '<a href="divergence-register.html#' + encodeURIComponent(id) + '">Documented mechanism, no witness</a>'
        )).join(" · ");
        const mark = row.status === "pending-requalification" || row.validation?.rule === "output-contract" ? badge(row.status)
            : ["secondary", "unqualified"].includes(row.relation)
            ? `<span class="n4c-executed">No verdict · ${escape(EQUIVALENCE[row.equivalence] || "Measured")}</span>`
            : row.status === "measured" ? '<span class="n4c-executed">Outside parity scope</span>' : badge(row.status);
        return `<td class="n4c-verdict">${mark}${reason}${register ? '<small class="n4c-reason">' + register + '</small>' : ""}</td>`;
    }
    function renderRuns(selected, others, covered) {
        const table = runSection.querySelector(".n4c-compare");
        const columns = 6;
        for (const body of [...table.tBodies]) body.remove();
        const byFixture = new Map();
        for (const item of [...selected, ...others]) {
            const key = JSON.stringify([item.fixture, item.mode, item.fixture_sha256, item.mode === "sdk" ? item.anchor?.id : null]);
            if (!byFixture.has(key)) byFixture.set(key, []);
            byFixture.get(key).push(item);
        }
        let fixtureIndex = 0;
        const groupsByFixture = [...byFixture.values()].sort(([a], [b]) =>
            a.fixture.localeCompare(b.fixture) || a.mode.localeCompare(b.mode));
        for (const items of groupsByFixture) {
            fixtureIndex++;
            const { fixture: name, mode } = items[0];
            const body = document.createElement("tbody");
            body.dataset.fixture = name;
            body.dataset.mode = mode;
            const anchors = new Map();
            for (const item of items) if (item.anchor) anchors.set(item.anchor.id, item.anchor);
            for (const item of items) if (item.unpaired && item.type === "anchor") anchors.set(item.implementation.id, item.implementation);
            const counts = {};
            for (const item of items) if (VERDICTS[item.status]) counts[item.status] = (counts[item.status] || 0) + 1;
            const hardware = items.find(item => item.hardware)?.hardware;
            let html = `<tr class="n4c-fixture-row"><th colspan="${columns}" scope="rowgroup"><span class="n4c-run-mode is-${mode}">${MODES[mode]}</span> ${fixtureTitle(name)}`
                + (hardware ? `<span class="n4c-fixture-meta">${escape(hardware)}</span>` : "")
                + `<span class="n4c-fixture-counts">${Object.entries(counts).map(([key, count]) => `<span class="n4c-mini is-${key}"><span aria-hidden="true">${VERDICTS[key][0]}</span> ${count} ${escape(VERDICTS[key][1].toLowerCase())}</span>`).join("")}</span></th></tr>`;
            for (const anchor of anchors.values()) {
                const id = `${mode}-anchor-${fixtureIndex}-${anchor.id}`;
                const label = { label: implementationLabel(anchor, "anchor", {}), type: "anchor", mode, implementation: { ...anchor, hardware } };
                html += `<tr class="n4c-row is-anchor" id="${escape(id)}">${implementationCell(label, 1, ["the baseline for this mode and fixture"])}`
                    + `<td class="n4c-anchor-note" colspan="${columns - 4}">Baseline for this mode and fixture</td>`
                    + `<td class="n4c-num n4c-ms"><b>${milliseconds(anchor.elapsed_ms)}</b></td><td class="n4c-num n4c-ratio is-baseline">baseline</td>`
                    + `<td class="n4c-verdict"><span class="n4c-executed">Executed</span></td></tr>`;
            }
            const groups = new Map();
            for (const item of items) {
                if (item.unpaired && item.type === "anchor") continue;
                if (!groups.has(item.group)) groups.set(item.group, []);
                groups.get(item.group).push(item);
            }
            const ordered = [...groups.entries()].sort(([a], [b]) => (GROUP_ORDER.indexOf(a) + 1 || 99) - (GROUP_ORDER.indexOf(b) + 1 || 99) || a.localeCompare(b));
            for (const [group, members] of ordered) {
                if (group !== "portable") {
                    html += `<tr class="n4c-build-row"><th colspan="${columns}" scope="rowgroup"><span class="n4c-build">${escape(BUILDS[group] || group)}</span> build · compared with the portable C++ anchor</th></tr>`;
                }
                const implementations = new Map();
                for (const item of members) {
                    const key = `${item.implementation.reference_id || ""}\u0000${item.implementation.id}\u0000${item.unpaired ? "run" : "row"}`;
                    if (!implementations.has(key)) implementations.set(key, []);
                    implementations.get(key).push(item);
                }
                const sorted = [...implementations.values()].sort((a, b) =>
                    TYPE_ORDER[a[0].type] - TYPE_ORDER[b[0].type] || a[0].label.order - b[0].label.order
                    || a[0].label.name.localeCompare(b[0].label.name));
                for (const metrics of sorted) {
                    const first = metrics[0];
                    const id = `${mode}-${first.unpaired ? "run" : "row"}-${first.index}`;
                    if (first.unpaired) {
                        html += `<tr class="n4c-row is-${first.type}" id="${id}">${implementationCell(first, 1)}`
                            + `<td class="n4c-anchor-note" colspan="${columns - 4}">No comparison recorded for this run</td>`
                            + `<td class="n4c-num n4c-ms">${milliseconds(first.implementation.elapsed_ms)}</td><td class="n4c-num n4c-ratio is-unpaired">—</td>`
                            + `<td class="n4c-verdict"><span class="n4c-executed">Executed</span></td></tr>`;
                        continue;
                    }
                    metrics.forEach((row, position) => {
                        const outside = covered && !covered.has(row.id) ? " is-off-baseline" : "";
                        html += `<tr class="n4c-row is-${row.type}${position ? " is-continued" : ""}${outside}" id="${row.id}">`;
                        if (!position) html += implementationCell(row, metrics.length);
                        const check = row.validation;
                        const scaled = row.status === "pass" && check?.qualifier === "conditioning-limited"
                            && Number.isFinite(check.max_abs_diff) && Number.isFinite(check.tol_cond);
                        html += differenceCell(row, scaled) + validationCell(row);
                        if (!position) {
                            html += `<td class="n4c-num n4c-ms"${metrics.length > 1 ? ` rowspan="${metrics.length}"` : ""}>${sameClock(row) ? milliseconds(row.implementation.elapsed_ms) : `<span title="${escape(`Not comparable with the baseline clock: ${row.implementation.timing_scope || "unknown boundary"}`)}">—</span>`}</td>`
                                + ratioCell(row, metrics.length);
                        }
                        html += `${verdictCell(row)}</tr>`;
                    });
                }
            }
            body.innerHTML = html;
            table.append(body);
        }
        runSection.hidden = !byFixture.size && root.querySelector("#sdk-coverage").hidden;
    }

    function renderHeader(card, rechecked) {
        root.querySelector("#method-result-title").textContent = card.name;
        root.querySelector("#method-result-crumb").textContent = card.name;
        document.title = `${card.name} · Method run details · nirs4all Methods`;
        const family = root.querySelector("#method-result-family");
        family.textContent = card.family_label || card.family;
        family.href = `${root.dataset.catalog}?family=${encodeURIComponent(card.family)}`;
        root.querySelector("#method-result-badge").innerHTML = badge(card.status);
        if (card.identity) {
            const identity = root.querySelector("#method-result-identity");
            const packageLabel = card.identity.package ? `<span class="n4c-pkg">${escape(card.identity.package)}</span>` : "";
            identity.innerHTML = `${logo()}<span class="n4c-ident-text">${packageLabel}<b>${escape(card.identity.name)}</b></span>`;
            identity.hidden = false;
        }
        const reference = root.querySelector("#method-result-reference");
        const ref = card.reference_display;
        if (ref) {
            const description = tip(`${card.archived_reference ? "Archived reference" : card.original ? "Secondary control" : "Primary reference, which gives the verdict"}: ${ref.full}`);
            const library = [ref.icon ? null : ref.language, ref.library].filter(Boolean).join(" · ");
            reference.innerHTML = `<span class="n4c-vs">vs</span>${icon(ref.icon, ref.language)}<span class="n4c-ident-text">`
                + (library ? `<span class="n4c-pkg">${escape(library)}</span>` : "")
                + (ref.callable ? `<b>${escape(ref.callable)}</b>` : `<span class="n4c-desc">${escape(ref.description)}</span>`)
                + `</span>${description.span}`;
            reference.tabIndex = 0;
            reference.dataset.tip = "";
            reference.setAttribute("aria-describedby", description.id);
        } else {
            reference.classList.replace("is-ref", "is-original");
            reference.innerHTML = `<span class="n4c-vs">vs</span><span class="n4c-desc">${card.original
                ? "Original n4m method, no published reference" : "Primary reference comparison pending"}</span>`;
        }
        if (card.verdict_summary || card.notes?.length || card.study || rechecked) {
            const notes = root.querySelector("#method-result-notes");
            notes.textContent = card.verdict_summary || card.notes?.join(" ") || "";
            if (card.study) {
                const link = document.createElement("a");
                link.textContent = card.study.label;
                link.href = card.study.url;
                notes.append(" ", link);
            }
            if (rechecked) notes.append(" Timing values come from the separate performance runs.");
            notes.hidden = false;
        }
        const doc = root.querySelector("#method-result-doc");
        doc.href = card.documentation;
        doc.hidden = false;
        const matrix = root.querySelector("#method-result-matrix");
        matrix.href = `${root.dataset.matrix}#${encodeURIComponent(card.id)}`;
        matrix.hidden = false;
    }
    function renderHosts(hosts, comparators) {
        const panel = root.querySelector("#sdk-coverage");
        const peak = Math.max(...hosts.flatMap(host => [host.cli_ns, host.n4a_ns]));
        const elapsed = value => value == null ? "—"
            : `<span class="sdk-duration" style="--width:${100 * value / peak}%">${milliseconds(value / 1e6)}</span>`;
        const cells = hosts.map(host => {
            const check = host.cross_runtime;
            const native = host.matches_native ? "Exact" : check
                ? `Δ ${number(check.max_abs_diff)} · ${number(check.max_ratio)} of budget` : "Different digest";
            return `<tr><th scope="row">${escape(host.sdk)}</th><td>${escape(host.operation)}<small>${escape(host.role)}</small></td>`
                + `<td>${elapsed(host.cli_ns)}</td><td>${elapsed(host.n4a_ns)}</td><td>${escape(host.parity)}</td><td>${native}</td></tr>`;
        });
        const references = comparators.map(ref => {
            const mode = ref.sdk === "cli-only" ? "CLI-only" : ref.sdk_scored ? ref.sdk : "Unavailable";
            return `<tr><th scope="row">${escape(ref.reference_id)}</th><td>${escape(ref.role)}</td>`
                + `<td>${escape(mode)}</td><td>${ref.cli_scored}</td><td>${ref.sdk_scored}</td></tr>`;
        });
        panel.innerHTML = '<h2>Direct and in-n4a checks</h2><p>One catalogue run per role and SDK. Bars share a linear scale. The final column compares direct outputs with Rust/Core.</p>'
            + '<div class="n4-validation-scroll" tabindex="0"><table class="campaign-detail-table"><thead><tr><th>SDK</th><th>Operation</th><th>Direct</th><th>n4a</th><th>Parity</th><th>vs Rust</th></tr></thead>'
            + `<tbody>${cells.join("")}</tbody></table></div>`
            + (references.length ? '<div class="n4-validation-scroll" tabindex="0"><table class="campaign-detail-table"><thead><tr><th>Reference</th><th>Role</th><th>SDK</th><th>CLI scored</th><th>n4a scored</th></tr></thead>'
                + `<tbody>${references.join("")}</tbody></table></div>` : '<p>Original (no external reference). See the method page for scientific controls.</p>');
        panel.hidden = false;
    }

    function renderSummary(card, rows, unpaired) {
        const scores = root.querySelector("#method-result-scores");
        scores.innerHTML = [["cli", "CLI"], ["sdk", "n4a"]].map(([key, label]) => {
            const score = card.scores[key];
            if (key === "sdk" && card.sdk_name) label += " · " + card.sdk_name;
            const modeIcon = key === "cli"
                ? '<svg class="n4c-mode-icon" width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="1" y="2" width="14" height="12" rx="2"/><path d="m4 6 2.5 2L4 10M8.5 10.5H12"/></svg>'
                : `<img class="n4c-mode-icon" src="${assets}brand/nirs4all-icon.svg" alt="" width="13" height="13">`;
            const empty = score.delta_display == null && !score.speed_display ? " is-empty" : "";
            const operator = key === "sdk" && score.operator_speed_display;
            const pipelineClocks = score.timed + (score.reference_calls_only || 0);
            const timingRatio = operator || score.speed_display || score.timing_note
                || (score.reference_calls_only ? "Reference call timings" : "—");
            const timingLabel = operator
                ? (score.operator_timed < pipelineClocks ? ` · ${score.operator_timed}/${pipelineClocks} pairs` : "")
                : key === "sdk" && score.speed_display ? " pipeline" : "";
            if (score.pending) {
                return `<div class="n4c-mode is-empty"><span class="n4c-mode-label">${modeIcon}${label}</span>`
                    + `<span class="n4c-mode-none">${escape(score.pending)}</span><small class="n4c-mode-metric">No verdict for this mode</small></div>`;
            }
            return `<div class="n4c-mode${empty}">`
                + `<span class="n4c-mode-label">${modeIcon}${label}</span>`
                + (card.original && !card.reference_display ? '<span class="n4c-mode-none">No published reference</span>'
                    : `<span class="n4c-delta"><span aria-hidden="true">Δ</span><span class="n4c-sr">Mean delta</span> <b>${escape(score.relative_display ?? score.delta_display ?? "—")}</b></span>`
                    + `<span class="n4c-time">${HOURGLASS}<span class="n4c-sr">Time ratio</span> ${escape(timingRatio + timingLabel)}</span>`)
                + (operator && score.speed_display ? `<small class="n4c-mode-metric">${escape(score.speed_display)} pipeline</small>` : "")
                + (operator && !score.speed_display && score.reference_calls_only ? '<small class="n4c-mode-metric">Absolute pipeline times</small>' : "")
                + (!fromCatalogue && card.timing_review === "historical" && score.count ? '<small class="n4c-mode-metric">Timing review pending</small>' : "")
                + (score.timing_reference ? `<small class="n4c-mode-metric">Timed against ${escape(score.timing_reference)}</small>` : "")
                + (score.metric ? `<small class="n4c-mode-metric">${escape(score.relative_metric ?? score.metric)} · ${score.count} fixture${score.count === 1 ? "" : "s"}</small>` : "")
                + (score.relative_excluded ? `<small class="n4c-mode-metric">${score.relative_excluded} near-zero reference${score.relative_excluded === 1 ? "" : "s"}${score.relative_display ? " excluded" : ""}</small>` : "")
                + "</div>";
        }).join("");
        const fixtures = new Set([...rows, ...unpaired].map(item => item.fixture)).size;
        const implementations = new Set(rows.map(row => `${row.type}:${row.implementation.implementation}:${row.implementation.build || ""}:${routeOf(row.implementation) || ""}`)).size;
        const counts = {};
        for (const row of rows) if (row.type !== "secondary") counts[row.status] = (counts[row.status] || 0) + 1;
        const secondaryRows = rows.filter(row => row.type === "secondary").length;
        const facts = [
            ["Fixtures", fixtures],
            ["Comparisons", rows.length.toLocaleString("en-US")],
            ["Implementations compared", implementations],
            ...Object.entries(counts).map(([key, count]) => [
                VERDICTS[key]?.[1] || "Outside parity scope", count.toLocaleString("en-US"),
            ]),
        ];
        if (secondaryRows) facts.push(["Secondary reference comparisons, no verdict", secondaryRows.toLocaleString("en-US")]);
        if (unpaired.length) facts.push(["Other executed runs", unpaired.length]);
        root.querySelector("#method-result-facts").innerHTML = facts
            .map(([term, value]) => `<div><dt>${escape(term)}</dt><dd>${escape(value)}</dd></div>`).join("");
    }
    function renderSettings(card, rows, unpaired, labels) {
        const distinct = values => [...new Set(values.filter(Boolean))].sort();
        const references = rows.filter(row => row.type === "reference").map(row => row.implementation);
        const secondaries = card.references?.secondaries || [];
        const bindings = rows.filter(row => row.type === "binding").map(row => row.implementation);
        const builds = distinct(rows.filter(row => row.type === "variant").map(row => BUILDS[row.implementation.build] || row.implementation.build));
        const anchors = rows.map(row => row.anchor);
        const entries = [];
        if (card.signature) entries.push(["n4m method, catalog defaults", `<code>${escape(card.signature)}</code>`]);
        if (card.reference_display) {
            const basis = card.references?.primary?.basis_label;
            entries.push([card.original ? "Secondary control (no verdict)" : "Primary reference (verdict)", escape(card.reference_display.full) + (basis ? `<br><small>${escape(basis)}</small>` : "")]);
        }
        if (card.original) entries.push(["Original method", escape(card.original_reason || "No independent external implementation is recorded.")]);
        const referenceEntries = distinct(references.map(run => run.entry_point));
        if (referenceEntries.length) entries.push(["Reference n4a entry points", referenceEntries.map(value => `<code>${escape(value)}</code>`).join("<br>")]);
        const anchorVersions = distinct(anchors.map(run => run.version));
        if (anchorVersions.length) entries.push(["Portable C++ version", escape(anchorVersions.join(", "))]);
        if (secondaries.length) {
            entries.push(["Secondary references (no verdict)", secondaries.map(item => [
                escape(item.display.full), escape(SECONDARY_STATUS[item.status] || item.status),
                item.domain && `Domain: ${escape(item.domain)}`, item.divergence && escape(item.divergence),
                !item.executed && "Not executed in this campaign",
            ].filter(Boolean).join(" · ")).join("<br>")]);
        }
        const routes = distinct(bindings.map(run => {
            const [name] = ROUTES[routeOf(run)] || [run.language];
            return [name, run.version && `version ${run.version}`].filter(Boolean).join(" · ");
        }));
        if (routes.length) entries.push(["n4m bindings", routes.map(escape).join("<br>")]);
        if (builds.length) entries.push(["Native build variants", escape(builds.join(", "))]);
        const scopes = distinct([...rows.map(row => row.implementation.timing_scope), ...anchors.map(run => run.timing_scope)]);
        if (scopes.length) entries.push(["Timing boundaries", scopes.map(escape).join("<br>")]);
        const hardware = distinct([...rows, ...unpaired].map(item => item.hardware));
        if (hardware.length) entries.push(["Hardware", escape(hardware.join(", "))]);
        root.querySelector("#method-result-settings").innerHTML = entries
            .map(([term, value]) => `<div><dt>${escape(term)}</dt><dd>${value}</dd></div>`).join("");
    }
    /* Mean differences of each reference from portable C++, and between references, per mode. */
    function renderAgreement(card, agreement) {
        const section = root.querySelector("#method-result-agreement");
        if (!section) return;
        const modes = Object.entries(agreement).filter(([, value]) => value.cells.length && value.nodes.length > 2);
        section.hidden = !modes.length;
        if (!modes.length) return;
        const name = node => node.role === "native" ? node.name
            : `${node.role === "primary" ? "Primary" : node.role === "secondary" ? "Secondary" : "Unqualified"} · ${node.name}`;
        section.querySelector("div").innerHTML = modes.map(([mode, value]) => {
            const nodes = new Map(value.nodes.map(node => [node.id, node]));
            const body = value.cells.map(cell => {
                const state = cell.availability === "not-applicable" ? "Not applicable"
                    : cell.availability === "unmeasured" ? "Not measured in this campaign"
                    : cell.within + cell.outside ? `${cell.within} within, ${cell.outside} outside` : "Not scored";
                return `<tr><th scope="row">${escape(name(nodes.get(cell.left)))}</th><td>${escape(name(nodes.get(cell.right)))}</td>`
                    + `<td class="n4c-num">${escape(cell.mean_delta_display ?? "—")}<small>${escape(cell.metric ?? "")}</small></td>`
                    + `<td>${escape(state)}</td><td class="n4c-num">${cell.fixtures}</td></tr>`;
            }).join("");
            return `<h3>${escape(MODES[mode] || mode)}</h3><table class="campaign-detail-table"><thead><tr><th scope="col">Implementation</th>`
                + `<th scope="col">Compared with</th><th scope="col">Mean Δ</th><th scope="col">Equivalence budget</th><th scope="col">Fixtures</th></tr></thead><tbody>${body}</tbody></table>`;
        }).join("");
    }
    function renderGaps(gaps) {
        const element = root.querySelector("#method-result-gaps");
        element.hidden = !gaps.length;
        element.querySelector("summary").textContent = `Open fixture checks (${gaps.length})`;
        element.querySelector("ul").replaceChildren(...gaps.map(gap => {
            const item = document.createElement("li");
            item.textContent = [gap.fixture && fixtureName(gap.fixture), gap.profile, gap.reason].filter(Boolean).join(" · ");
            return item;
        }));
    }
    function renderFixtureSettings(settings) {
        const container = root.querySelector("#method-fixture-settings");
        if (container.dataset.fixture === fixture.value) return;
        const names = fixture.value ? [fixture.value] : Object.keys(settings).sort();
        const rows = names.filter(name => settings[name]).map(name => {
            const { native, references } = settings[name];
            const entries = [];
            if (native) entries.push(["Portable C++", native]);
            for (const reference of references) entries.push([reference.implementation, reference.parameters]);
            const groups = entries.map(([label, parameters]) => {
                const values = Object.entries(parameters).map(([key, value]) =>
                    `<div><dt><code>${escape(key)}</code></dt><dd><code>${escape(JSON.stringify(value))}</code></dd></div>`
                ).join("");
                return `<section><h4>${escape(label)}</h4><dl>${values}</dl></section>`;
            }).join("");
            return `<details${names.length === 1 ? " open" : ""}><summary>${escape(fixtureName(name))} <code class="n4c-fx-raw">${escape(name)}</code></summary>${groups}</details>`;
        }).join("");
        container.innerHTML = `<h3>Declared fixture parameters</h3>${rows || "<p>No parameter values recorded for this selection.</p>"}`;
        container.dataset.fixture = fixture.value;
    }
    function differenceCell(row, scaled) {
        const check = row.validation;
        if (scaled) {
            return `<td class="n4c-num n4c-delta">difference <b>${scientific(check.max_abs_diff)}</b> · conditioning tolerance <b>${scientific(check.tol_cond)}</b><small>Maximum absolute difference</small></td>`;
        }
        const relative = Number.isFinite(check?.max_rel_diff)
            ? `<small>${scientific(check.max_rel_diff)} maximum relative difference</small>`
            : Number.isFinite(check?.relative_error)
            ? `<small>${scientific(check.relative_error)} ${escape(check.relative_metric)}</small>`
            : check?.relative_unavailable ? `<small>${escape(check.relative_unavailable)}</small>` : "";
        const absolute = check?.max_abs_diff ?? row.delta;
        return `<td class="n4c-num n4c-delta"><b>${Number.isFinite(absolute) ? scientific(absolute) : "—"}</b><small>${escape(row.metric)}</small>${relative}</td>`;
    }
    function validationCell(row) {
        const check = row.validation;
        if (check && Object.hasOwn(check, "tol_cond")) {
            const strict = check.within_budget ? "Within standard budget" : "Outside standard budget";
            const ratio = Number.isFinite(check.ratio ?? check.score) ? ` (${number(check.ratio ?? check.score)}×)` : "";
            const tolerance = Number.isFinite(check.tol_cond) ? scientific(check.tol_cond) : "unavailable";
            return `<td class="n4c-num">${strict}${ratio}<small>Conditioning tolerance ${tolerance}</small></td>`;
        }
        if (!check) return `<td class="n4c-num">${row.atol == null ? "—" : number(row.atol)}</td>`;
        if (check.rule === "measurement-only") return '<td class="n4c-num">—</td>';
        const rule = check.rule === "absolute-relative"
            ? `atol ${number(check.atol)} · rtol ${number(check.rtol)}`
            : { exact: "Exact", bitwise: "Bitwise", "output-contract": "Output contract", declared: "Declared rule" }[check.rule] || check.rule;
        const score = check.score == null ? "—" : number(check.score);
        return `<td class="n4c-num" title="${escape(rule)}"><b>${score}</b><small>${escape(rule)}</small></td>`;
    }
    function renderTimingPairs(pairs) {
        const table = root.querySelector("#method-result-timings");
        const matching = [...pairs].sort((a, b) => a.fixture.localeCompare(b.fixture) || a.mode.localeCompare(b.mode));
        table.hidden = matching.length === 0;
        const element = table.querySelector("table");
        for (const body of [...element.tBodies]) body.remove();
        element.insertAdjacentHTML("beforeend", matching.map(pair => {
            const mode = `<td><span class="n4c-run-mode is-${pair.mode}">${MODES[pair.mode]}</span></td>`;
            const fixtureCell = `<th scope="row">${fixtureTitle(pair.fixture)}</th>`;
            const clockCell = (value, spread, route) => `<td>${milliseconds(value)}${Number.isFinite(spread)
                ? `<small>MAD ${milliseconds(spread)}</small>` : ""}${route ? `<small>${escape(route)}</small>` : ""}</td>`;
            const method = pair.operator || pair.absolute_operator;
            const operator = method
                ? `<tr>${fixtureCell}${mode}<td>${escape(method.scope || "Method")}<small>${method.samples > 1 ? `Median of ${method.samples} runs` : "One paired run"}</small>`
                    + (method.shared_ms != null ? `<small>Surrounding SDK work averaged ${milliseconds(method.shared_ms)} per arm</small>` : "")
                    + (method.reference_forced_gc_ms != null
                        ? `<small>Reference forced garbage collection ${milliseconds(method.reference_forced_gc_ms)}</small>` : "")
                    + `</td>`
                    + clockCell(method.reference_ms, method.spread_ms?.reference)
                    + clockCell(method.binding_ms, method.spread_ms?.binding)
                    + `<td>${Number.isFinite(method.ratio) ? multiplier(method.ratio) : "—"}</td></tr>`
                : "";
            const scope = pair.scope || [pair.language, pair.entry_point, "end to end"].filter(Boolean).join(" · ");
            return `<tbody id="${pair.id}" tabindex="-1">${operator}<tr>${fixtureCell}${mode}`
                + `<td>${escape(scope)}<small>${pair.samples > 1 ? `Median of ${pair.samples} runs` : "One paired run"}</small>`
                + (pair.calls_per_sample ? `<small>${pair.calls_per_sample} calls per sample</small>` : "")
                + (pair.runtime?.nirs4all ? `<small>Python SDK ${escape(pair.runtime.nirs4all)}</small>` : "")
                + (pair.reference_stock_call ? `<small>Stock reference call including forced collection ${milliseconds(pair.reference_stock_call.median_ms)}</small>` : "")
                + (pair.reference_route ? `<small>Timed against ${escape(pair.reference_route)}</small>` : "")
                + (pair.timing_reference
                    ? `<small>${escape(pair.timing_reference.public_call_route)} took ${milliseconds(pair.timing_reference.public_call_ms)}`
                        + (pair.timing_reference.max_relative_error
                            ? ` · timed baseline within ${scientific(pair.timing_reference.max_relative_error)} of its output`
                            : " · timed baseline reproduces its output") + `</small>`
                    : "")
                + (pair.reference_limit ? `<small>${escape(pair.reference_limit)}</small>` : "")
                + (pair.operator_exclusion ? `<small>Method timing unavailable. ${escape(pair.operator_exclusion)}</small>` : "") + `</td>`
                + clockCell(pair.reference_ms, pair.spread_ms?.reference)
                + clockCell(pair.native_ms ?? pair.binding_ms, pair.spread_ms?.native ?? pair.spread_ms?.binding, pair.native_route)
                + `<td>${Number.isFinite(pair.ratio) && !pair.reference_limit ? multiplier(pair.ratio) : "—"}</td></tr></tbody>`;
        }).join(""));
    }
})();
