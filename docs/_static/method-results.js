/* Method run details: every measured implementation against the standard C++ build of its mode and fixture. */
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
    // Keep a single page scrollbar as filters, build groups and details change.
    const host = embedded && window.frameElement;
    if (host) {
        new ResizeObserver(([entry]) => {
            host.style.height = Math.ceil(entry.contentRect.height) + "px";
        }).observe(document.body);
    }
    const method = query.get("method");
    // Native library: n4m's compiled core compared directly with the package's output.
    // In-language: n4m runs in the package's own language, in the same environment as the reference.
    // The reference itself is called directly or inside the pipeline: `executed_in` of each run tells which.
    const MODES = { cli: "Native library", sdk: "In the reference's language" };
    const PLACES = { direct: "Called directly", sdk: "In a nirs4all pipeline" };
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
        "dev-release": "Standard", "blas-on": "BLAS", "omp-on": "OpenMP", "blas-omp": "BLAS + OpenMP", "cuda-on": "CUDA",
        "analysis-all": "Analysis build", "emscripten-analysis": "Emscripten analysis build",
    };
    const PORTABLE = new Set(["dev-release", "analysis-all", "emscripten-analysis", undefined, null]);
    const GROUP_ORDER = ["portable", "blas-on", "omp-on", "blas-omp", "cuda-on"];
    const BUILD_CHIPS = { portable: "Standard build", "blas-on": "BLAS build", "omp-on": "OpenMP build", "blas-omp": "BLAS + OpenMP build", "cuda-on": "CUDA build" };
    const CUDA_NOTE = "CUDA build. GPU execution requires a dispatch trace.";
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
    const VERDICTS = { unmeasured: ["·", "Not measured"], "insufficient-evidence": ["–", "Insufficient evidence"], pass: ["✓", "Pass"], deviates: ["⚑", "Pass · reference variant"], faulty: ["⚑", "Pass · faulty reference"], original: ["○", "Original"], warning: ["!", "Warning"], fail: ["×", "Fail"], gap: ["–", "Coverage gap"], "pending-requalification": ["", "Pending requalification"] };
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
        window.n4cFixtures?.register(data.fixture_labels);
        const labels = data.labels || {};
        renderHeader(card);

        const rows = data.rows.map((row, index) => describe(row, index, labels));
        const anchorLabel = data.hosts ? "n4m in each mode" : "Standard C++ build";
        const unpaired = data.unpaired.map((run, index) => describeRun(run, index, labels));
        if (data.hosts) renderHosts(data.hosts, data.comparators, data.hosted || []);
        renderSummary(card, rows, unpaired);
        renderSettings(card, rows, unpaired, labels);
        renderAgreement(card, data.reference_agreement || {});
        renderGaps(data.gaps);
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
            const alternate = baselines.get(baseline.value);
            const plot = baseline.value === "reference" ? referenceChart(scope)
                : alternate ? referenceChart(scope, alternate) : anchorChart(selected, others);
            const parts = [rows.length ? `${selected.length} of ${rows.length} comparisons`
                : "No paired measurements to plot. See the table for individual runs."];
            if (unpaired.length) {
                const label = rows.length ? "other executed runs" : unpaired.length === 1 ? "run" : "runs";
                parts.push(`${others.length} of ${unpaired.length} ${label}`);
            }
            if (plot.covered) parts.push(`${plot.covered.size} linked to the selected baseline`);
            status.textContent = parts.join(" · ");
            renderRuns(selected, others, plot.covered);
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
            const row = event.target.closest(".n4c-compare tr.n4c-row[id]");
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
            if (chart && chartProps) chart.update({ ...chartProps, selected: [...picked] });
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
            const what = first ? [first.label.name, first.label.build && (BUILDS[first.label.build] || first.label.build), MODES[first.mode], fixtureName(first.fixture)] : [];
            message.textContent = `Selected ${found.length === 1 ? "" : `${found.length} runs, first `}${what.filter(Boolean).join(" · ")}.`;
        }
        function reveal(focus) {
            const first = [...picked].map(id => document.getElementById(id)).find(Boolean);
            if (!first) return;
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
            if (props.marks.length) {
                chartProps = {
                    ...props.chart,
                    marks: props.chart.marks.map(mark => ({ ...mark, fixtureLabel: fixtureName(mark.fixture) })),
                    onSelect: ids => select(ids, true),
                };
                const next = { ...chartProps, selected: [...picked] };
                if (chart) chart.update(next);
                else chart = Nirs4allUIBrowser.mountMethodRunChart(view, next);
            } else if (chart) {
                chart.unmount();
                chart = undefined;
                chartProps = undefined;
            }
            view.hidden = !chart;
            selectionBar.hidden = !chart;
        }

        /* Chart rows: one per implementation, shared by its native-library and in-language runs. Builds of one binding form a group. */
        function chartSeries(item) {
            const { label, type } = item;
            const iconSrc = label.icon ? `${assets}method-languages/${label.icon}.svg` : undefined;
            const base = { role: type, roleLabel: TYPES[type], ...(iconSrc && { iconSrc }) };
            if (type === "anchor") return { ...base, id: "anchor", label: "n4m C++, standard build" };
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
            const lanes = { cli: "Native", sdk: "SDK" };
            return Object.entries(lanes).filter(([key]) => items.some(item => item.mode === key))
                .map(([id, label]) => ({ id, label }));
        }
        function chartVerdict(row) {
            // Use the table's verdict policy and retain the reference flag on the point.
            if (["secondary", "unqualified"].includes(row.relation) && row.validation?.rule !== "output-contract") {
                return { outcome: "measured", detail: EQUIVALENCE[row.equivalence] || "No verdict" };
            }
            if (row.status === "deviates" || row.status === "faulty") {
                return { outcome: "pass", detail: VERDICTS[row.status][1] };
            }
            if (["pass", "warning", "fail"].includes(row.status)) return { outcome: row.status };
            return { outcome: "measured", detail: VERDICTS[row.status]?.[1] };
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
        function anchorChart(selected, others) {
            const items = selected.filter(row => row.type !== "anchor");
            const shownMetric = commonMetric(items.filter(row => Number.isFinite(row.delta))) || commonMetric(items);
            const marks = [];
            for (const row of items) {
                if (row.metric !== shownMetric || !Number.isFinite(row.delta)) continue;
                marks.push({ id: row.id, series: chartSeries(row).id, mode: row.mode, fixture: row.fixture, panel: "difference",
                    value: row.delta, ...chartVerdict(row) });
            }
            const series = collectSeries(items, [{ id: "anchor", label: anchorLabel, iconSrc: `${assets}method-languages/cplusplus.svg`,
                role: "anchor", roleLabel: TYPES.anchor, baseline: true }]);
            const differences = marks.length;
            const modes = chartModes(items);
            const context = [
                `${differences} difference${differences === 1 ? "" : "s"} recorded against ${data.hosts ? "n4m" : "the standard C++ build"} on the same fixture.${metricNote(items, shownMetric)}`,
                ...(modes.length > 1 ? ["Native compares the compiled library. SDK compares calls in the reference’s language."] : []),
                ...cudaNote(series),
            ];
            if (others.length) context.push(`${others.length} executed run${others.length === 1 ? " has" : "s have"} no recorded comparison and appear${others.length === 1 ? "s" : ""} in the table only.`);
            return { marks, chart: { series, modes, marks, baselineLabel: anchorLabel, differenceLabel: shownMetric,
                clocks: [], context } };
        }
        function referenceChart(scope, alternate) {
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
            for (const row of references) {
                if (row.metric !== shownMetric || !Number.isFinite(row.delta)) continue;
                covered.add(row.id);
                marks.push({ id: row.id, series: "anchor", mode: row.mode, fixture: row.fixture, panel: "difference", value: row.delta,
                    ...chartVerdict(row) });
            }
            const series = [baselineSeries, anchorSeries];
            const fixtureCount = new Set(marks.map(item => item.fixture)).size;
            const context = [
                `Measured comparisons with ${baselineLabel} on ${fixtureCount} fixture${fixtureCount === 1 ? "" : "s"}. Other implementations are compared with the standard C++ build and are dimmed in the table.${metricNote(references, shownMetric)}`,
            ];
            return { marks, covered, chart: { series, modes: chartModes(marks), marks, baselineLabel,
                differenceLabel: shownMetric, clocks: [], context } };
        }
    } catch (error) {
        status.textContent = error.message;
    }

    /* The primary reference is listed right of the standard C++ build; every other implementation left of it. */
    function describe(row, index, labels) {
        if (row.delta == null && row.validation?.relative_metric === "mismatch fraction") {
            row = { ...row, delta: row.validation.relative_error };
        }
        // Reference rows carry the site status of their difference (docs/_extras/method_status.py).
        if (row.display_status) row = { ...row, status: row.display_status };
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
    function routeOf(run) {
        return run.binding_route?.replaceAll("-", "_") || LANGUAGE_ROUTE[(run.language || "").toLowerCase()];
    }
    function implementationLabel(run, type, labels) {
        const language = run.language || "";
        const known = labels[`${language}\u0000${run.implementation}`];
        if (type === "anchor" && run.mode === "sdk" && run.id.startsWith("sdk-") && run.language !== "C++") {
            return { name: run.implementation, icon: LANGUAGE_ICON[language.toLowerCase()], n4m: true, order: 0 };
        }
        if (type === "anchor") return { name: "n4m C++, standard build", icon: "cplusplus", n4m: true, order: 0 };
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
    /* The native library runs always call the function. Language runs of older campaigns did not record the place. */
    function placeOf(run) {
        return PLACES[run.executed_in] || (run.mode === "cli" ? PLACES.direct : "Not recorded");
    }
    function placeCell(run, span = 1) {
        return `<td class="n4c-place"${span > 1 ? ` rowspan="${span}"` : ""}>${escape(placeOf(run))}</td>`;
    }
    function provenance(run, extra = []) {
        return [...new Set([
            `${run.language} · ${run.implementation}`,
            run.version && `version ${run.version}`,
            run.build && `build ${BUILDS[run.build] || run.build}`,
            run.entry_point && `entry point ${run.entry_point}`,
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
    function verdictCell(row) {
        const explanation = row.explanation || row.reason;
        const reason = explanation ? `<small class="n4c-reason">${escape(explanation)}</small>` : "";
        const register = (row.reference_discrepancy_ids || []).map(id =>
            '<a href="divergence-register.html#' + encodeURIComponent(id) + '">Reference differs for a documented reason</a>'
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
        const columns = 5;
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
                    + placeCell(anchor)
                    + `<td class="n4c-anchor-note" colspan="${columns - 3}">Baseline for this mode and fixture</td>`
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
                    html += `<tr class="n4c-build-row"><th colspan="${columns}" scope="rowgroup"><span class="n4c-build">${escape(BUILDS[group] || group)}</span> build · compared with the standard C++ build</th></tr>`;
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
                            + placeCell(first.implementation)
                            + `<td class="n4c-anchor-note" colspan="${columns - 3}">No comparison recorded for this run</td>`
                            + `<td class="n4c-verdict"><span class="n4c-executed">Executed</span></td></tr>`;
                        continue;
                    }
                    metrics.forEach((row, position) => {
                        const outside = covered && !covered.has(row.id) ? " is-off-baseline" : "";
                        html += `<tr class="n4c-row is-${row.type}${position ? " is-continued" : ""}${outside}" id="${row.id}">`;
                        if (!position) html += implementationCell(row, metrics.length) + placeCell(row.implementation, metrics.length);
                        const check = row.validation;
                        const scaled = row.status === "pass" && check?.qualifier === "conditioning-limited"
                            && Number.isFinite(check.max_abs_diff) && Number.isFinite(check.tol_cond);
                        html += differenceCell(row, scaled) + validationCell(row);
                        html += `${verdictCell(row)}</tr>`;
                    });
                }
            }
            body.innerHTML = html;
            table.append(body);
        }
        runSection.hidden = !byFixture.size && root.querySelector("#sdk-coverage").hidden;
    }

    function renderHeader(card) {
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
            const description = tip(`${card.archived_reference ? "Archived reference" : "Main reference"}: ${ref.full}`);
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
        // The status note explains every status other than a plain Pass.
        const summary = card.status_label ? card.status_note : card.verdict_summary;
        if (summary || card.notes?.length || card.study) {
            const notes = root.querySelector("#method-result-notes");
            notes.textContent = summary || card.notes?.join(" ") || "";
            if (card.study) {
                const link = document.createElement("a");
                link.textContent = card.study.label;
                link.href = card.study.url;
                notes.append(" ", link);
            }
            notes.hidden = false;
        }
        const doc = root.querySelector("#method-result-doc");
        doc.href = card.documentation;
        doc.hidden = false;
        const matrix = root.querySelector("#method-result-matrix");
        matrix.href = `${root.dataset.matrix}#${encodeURIComponent(card.id)}`;
        matrix.hidden = false;
    }
    function renderHosts(hosts, comparators, hosted) {
        const panel = root.querySelector("#sdk-coverage");
        const cells = hosts.map(host => {
            const check = host.cross_runtime;
            const native = host.matches_native ? "Exact" : check
                ? `Δ ${number(check.max_abs_diff)} · ${number(check.max_ratio)} of budget` : "Different digest";
            return `<tr><th scope="row">${escape(host.sdk)}</th><td>${escape(host.operation)}<small>${escape(host.role)}</small></td>`
                + `<td>${escape(host.parity)}</td><td>${native}</td></tr>`;
        });
        const references = comparators.map(ref => {
            const mode = ref.sdk === "cli-only" ? "Native library only" : ref.sdk_scored ? ref.sdk : "Unavailable";
            return `<tr><th scope="row">${escape(ref.reference_id)}</th><td>${escape(ref.role)}</td>`
                + `<td>${escape(mode)}</td><td>${ref.cli_scored}</td><td>${ref.sdk_scored}</td></tr>`;
        });
        panel.innerHTML = '<h2>Native library and in-language checks</h2><p>One run per role and language. The final column compares each language with the Rust result.</p>'
            + '<div class="n4-validation-scroll" tabindex="0"><table class="campaign-detail-table"><thead><tr><th>Language</th><th>Operation</th><th>Agreement</th><th>vs Rust</th></tr></thead>'
            + `<tbody>${cells.join("")}</tbody></table></div>`
            + (references.length ? '<div class="n4-validation-scroll" tabindex="0"><table class="campaign-detail-table"><thead><tr><th>Reference</th><th>Role</th><th>Language</th><th>Native library comparisons</th><th>In-language comparisons</th></tr></thead>'
                + `<tbody>${references.join("")}</tbody></table></div>` : '<p>Original (no external reference). See the method page for scientific controls.</p>')
            + (hosted.length ? '<h3>References inside a nirs4all pipeline</h3><p>n4m and the reference each run in a pipeline of the SDK and by a direct call, on the same data. The first two results compare the pipeline with the direct call.</p>'
                + '<div class="n4-validation-scroll" tabindex="0"><table class="campaign-detail-table"><thead><tr><th>Reference</th><th>SDK</th><th>Reference: pipeline and direct call</th><th>n4m: pipeline and direct call</th><th>n4m and reference in the pipeline</th></tr></thead>'
                + `<tbody>${hosted.map(row => `<tr><th scope="row">${escape(row.reference_id)}</th><td>${escape(row.sdk)}</td><td>${escape(row.reference)}</td>`
                    + `<td>${escape(row.n4m)}</td><td>${escape(row.agreement)}<small>${escape(row.detail)}</small></td></tr>`).join("")}</tbody></table></div>` : "");
        panel.hidden = false;
    }

    function renderSummary(card, rows, unpaired) {
        const scores = root.querySelector("#method-result-scores");
        scores.innerHTML = Object.entries(MODES).map(([key, label]) => {
            const score = card.scores[key];
            if (key === "sdk" && card.sdk_name) label = `In ${card.sdk_name}`;
            const modeIcon = key === "cli"
                ? '<svg class="n4c-mode-icon" width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="1" y="2" width="14" height="12" rx="2"/><path d="m4 6 2.5 2L4 10M8.5 10.5H12"/></svg>'
                : `<img class="n4c-mode-icon" src="${assets}brand/nirs4all-icon.svg" alt="" width="13" height="13">`;
            // Owner maxima, split into agreement and flagged deviations (method_status.mode_breakdown).
            const largest = card.largest?.[key];
            const empty = score.delta_display == null && !largest ? " is-empty" : "";
            if (score.pending) {
                return `<div class="n4c-mode is-empty"><span class="n4c-mode-label">${modeIcon}${label}</span>`
                    + `<span class="n4c-mode-none">${escape(score.pending)}</span><small class="n4c-mode-metric">No verdict for this mode</small></div>`;
            }
            return `<div class="n4c-mode${empty}">`
                + `<span class="n4c-mode-label">${modeIcon}${label}</span>`
                + (!card.reference_display ? '<span class="n4c-mode-none">No published reference</span>'
                    : largest?.flags ? (largest.agreement_display
                            ? `<span class="n4c-delta"><span aria-hidden="true">Δ</span><span class="n4c-sr">Largest difference with the agreeing references</span> <b>${escape(largest.agreement_display)}</b></span>`
                            : '<span class="n4c-delta is-none">No agreeing reference</span>')
                        + `<small class="n4c-mode-metric">${largest.comparisons} comparison${largest.comparisons === 1 ? "" : "s"}</small>`
                        // A flagged reference's deviation is the package's own, never an n4m error.
                        + largest.flags.map(flag => `<small class="n4c-flag is-${escape(flag.state)}"><span aria-hidden="true">⚑</span> `
                            + `${escape(flag.name)} ${flag.state === "warning" ? "differs" : "deviates"} by ${escape(flag.display)}`
                            + `${flag.after_preset ? `; ${escape(flag.after_preset)} with the preset` : ""} (${escape(flag.label)})</small>`).join("")
                    : largest ? `<span class="n4c-delta"><span aria-hidden="true">Δ</span><span class="n4c-sr">Largest difference</span> <b>${escape(largest.display)}</b></span>`
                        + `<small class="n4c-mode-metric">largest of ${largest.comparisons} comparison${largest.comparisons === 1 ? "" : "s"}</small>`
                    : `<span class="n4c-delta"><span aria-hidden="true">Δ</span><span class="n4c-sr">Mean delta</span> <b>${escape(score.relative_display ?? score.delta_display ?? "—")}</b></span>`
                        + (score.metric ? `<small class="n4c-mode-metric">${escape(score.relative_metric ?? score.metric)} · ${score.count} fixture${score.count === 1 ? "" : "s"}</small>` : ""))
                + "</div>";
        }).join("");
        root.querySelector("#method-result-subset").hidden = !(card.reference_display && card.largest?.sdk);
        const place = root.querySelector("#method-result-place");
        place.textContent = card.reference_place || "";
        place.hidden = !card.reference_place;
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
            entries.push([card.original ? "Secondary control" : "Main reference", escape(card.reference_display.full) + (basis ? `<br><small>${escape(basis)}</small>` : "")]);
        }
        if (card.original) entries.push(["Original method", escape(card.original_reason || "No independent external implementation is recorded.")]);
        const referenceEntries = distinct(references.map(run => run.entry_point));
        if (referenceEntries.length) entries.push(["Reference functions called in their own language", referenceEntries.map(value => `<code>${escape(value)}</code>`).join("<br>")]);
        const anchorVersions = distinct(anchors.map(run => run.version));
        if (anchorVersions.length) entries.push(["Standard C++ build version", escape(anchorVersions.join(", "))]);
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
        const hardware = distinct([...rows, ...unpaired].map(item => item.hardware));
        if (hardware.length) entries.push(["Hardware", escape(hardware.join(", "))]);
        root.querySelector("#method-result-settings").innerHTML = entries
            .map(([term, value]) => `<div><dt>${escape(term)}</dt><dd>${value}</dd></div>`).join("");
    }
    /* Mean differences of each reference from the standard C++ build, and between references, per mode. */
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
            if (native) entries.push(["Standard C++ build", native]);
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
})();
