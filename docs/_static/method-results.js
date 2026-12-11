/* Method run details: every measured implementation against the portable C++ anchor of its mode and fixture.
 * The page only arranges recorded values; the time ratio is the quotient of the two recorded elapsed times. */
(async () => {
    const root = document.querySelector("#method-results");
    const status = root.querySelector("#method-result-status");
    const content = root.querySelector("#method-result-content");
    const fixturesGroup = root.querySelector("#method-result-fixture");
    const verdictGroup = root.querySelector("#method-result-verdict");
    const typeGroup = root.querySelector("#method-result-types");
    const modeGroup = root.querySelector("#method-result-mode");
    const metricGroup = root.querySelector("#method-result-metric");
    const runSection = root.querySelector("#method-result-runs");
    const assets = root.dataset.assets;
    const query = new URL(location.href).searchParams;
    const method = query.get("method");
    const MODES = { cli: "CLI", sdk: "n4a" };
    let chart;
    let fixture;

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
    const TYPES = {
        anchor: "Portable C++ anchor", reference: "Canonical reference", third_party: "Third party",
        binding: "n4m binding", variant: "Native build", control: "Control",
    };
    const TYPE_ORDER = { anchor: 0, reference: 1, third_party: 2, control: 3, variant: 4, binding: 5 };
    const VERDICTS = { pass: ["✓", "Pass"], warning: ["!", "Warning"], fail: ["×", "Fail"], measured: ["◇", "Outside parity scope"] };
    const BADGES = { pass: ["✓", "Pass"], warning: ["!", "Warning"], fail: ["×", "Fail"], partial: ["◐", "Coverage incomplete"], pending: ["–", "Comparison pending"] };
    const HOURGLASS = '<svg class="n4c-hourglass" width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 1.5h9M3.5 14.5h9M4.5 1.5c0 3.5 3.5 4.5 3.5 6.5S4.5 11 4.5 14.5M11.5 1.5c0 3.5-3.5 4.5-3.5 6.5s3.5 3 3.5 6.5"/></svg>';

    const escape = value => String(value ?? "").replace(/[&<>"']/g, character => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    })[character]);
    function number(value) {
        if (value == null) return "—";
        if (value === 0) return "0";
        const magnitude = Math.abs(value);
        if (magnitude < 1e-3 || magnitude >= 1e5) return value.toExponential(2).replace(/\.?0+e/, "e").replace("e+", "e");
        return String(Number(value.toPrecision(3)));
    }
    const timeFormat = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 3 });
    const milliseconds = value => value == null ? "—" : `${timeFormat.format(value)} ms`;
    const ratioFormat = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 3, useGrouping: false });
    const multiplier = value => `${ratioFormat.format(value)}×`;
    const icon = (lang, label) => lang
        ? `<img class="n4mc-lang" src="${assets}method-languages/${escape(lang)}.svg" alt="${escape(label)}" width="15" height="15">` : "";
    const logo = () => `<img class="n4c-logo" src="${assets}brand/methods-icon.svg" alt="n4m" width="15" height="15">`;
    const badge = (key, table = BADGES) => {
        const [mark, label] = table[key] || ["·", key];
        return `<span class="n4c-badge is-${escape(key)}"><span aria-hidden="true">${mark}</span> ${escape(label)}</span>`;
    };
    const filterButton = (value, label, style = "n4c-chip") =>
        `<button type="button" class="${style}" data-value="${escape(value)}" aria-pressed="false">${label}</button>`;
    let tipCount = 0;
    function tip(text) {
        const id = `n4c-tip-${++tipCount}`;
        return { id, span: `<span hidden id="${id}">${escape(text)}</span>` };
    }

    try {
        if (!method || !/^[a-z0-9_.-]+$/i.test(method)) throw new Error("Choose a method from the catalog.");
        const response = await fetch(`${root.dataset.root}${encodeURIComponent(method)}.json?v=${root.dataset.revision}`);
        if (!response.ok) throw new Error("No current campaign record was found for this method.");
        const data = await response.json();
        const card = data.method;
        const labels = data.labels || {};
        renderHeader(card);

        const rows = data.rows.map((row, index) => describe(row, index, labels));
        const unpaired = data.unpaired.map((run, index) => describeRun(run, index, labels));
        const sdkTimings = data.sdk_timing_pairs || [];
        const cliTimings = data.cli_timing_pairs || [];
        const timingPairs = [
            ...cliTimings.map(pair => ({ ...pair, mode: "cli" })),
            ...sdkTimings.map(pair => ({ ...pair, mode: "sdk" })),
        ];
        const pairedRuns = new Set(timingPairs.map(pair =>
            JSON.stringify([pair.mode, pair.fixture, pair.fixture_sha256, pair.reference])));
        for (const row of rows) {
            if (row.type !== "reference") continue;
            row.hasTimingPair = pairedRuns.has(JSON.stringify([row.mode, row.fixture, row.fixture_sha256, row.implementation.id]));
        }
        renderSummary(card, rows, unpaired);
        renderSettings(card, rows, unpaired, labels);
        renderGaps(data.gaps);

        const runs = [...rows, ...unpaired];
        const fixtures = [...new Set(runs.map(item => item.fixture))].sort();
        fixturesGroup.innerHTML = filterButton("", "All fixtures") +
            fixtures.map(value => filterButton(value, escape(value))).join("");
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
        const present = [...new Set(runs.map(item => item.type))]
            .sort((a, b) => TYPE_ORDER[a] - TYPE_ORDER[b]);
        typeGroup.innerHTML = [["", "All implementations", rows.length + unpaired.length],
            ...present.map(type => [type, TYPES[type], runs.filter(item => item.type === type).length])]
            .map(([type, label, count]) => filterButton(type,
                `${escape(label)} <span class="n4mc-cat-count">${count}</span>`,
                `n4c-type-chip${type ? ` is-${type}` : ""}`)).join("");
        const types = window.n4cButtonFilter(typeGroup);
        const verdictButtons = [filterButton("", "All verdicts")];
        for (const key of Object.keys(VERDICTS)) {
            const count = rows.filter(row => row.status === key).length;
            if (count) verdictButtons.push(filterButton(key, `${badge(key, VERDICTS)} <strong>${count}</strong>`));
        }
        verdictGroup.innerHTML = verdictButtons.join("");
        const verdict = window.n4cButtonFilter(verdictGroup);
        fixture.value = query.get("fixture") || "";
        verdict.value = query.get("verdict") || "";
        types.value = query.get("type") || "";
        mode.value = query.get("mode") || "";
        metric.value = query.get("metric") || "";

        function remember() {
            const url = new URL(location.href);
            for (const [key, filter] of Object.entries({ fixture, type: types, verdict, mode, metric })) {
                if (filter.value) url.searchParams.set(key, filter.value);
                else url.searchParams.delete(key);
            }
            if (url.href !== location.href) history.replaceState(null, "", url);
        }
        function render() {
            fixtureSummary.textContent = fixture.value ? `Fixture · ${fixture.value}` : `All fixtures (${fixtures.length})`;
            renderFixtureSettings(data.fixture_settings || {});
            const keep = item => (!fixture.value || item.fixture === fixture.value)
                && (!types.value || item.type === types.value) && (!mode.value || item.mode === mode.value);
            const selected = rows.filter(row => keep(row) && (!verdict.value || row.status === verdict.value)
                && (!metric.value || row.metric === metric.value));
            const others = verdict.value || metric.value ? [] : unpaired.filter(keep);
            const parts = [`${selected.length} of ${rows.length} comparisons`];
            if (unpaired.length) parts.push(`${others.length} of ${unpaired.length} other executed runs`);
            status.textContent = parts.join(" · ");
            renderRuns(selected, others);
            renderTimingPairs(timingPairs, selected);
            remember();
        }
        for (const group of [fixturesGroup, verdictGroup, typeGroup, modeGroup, metricGroup]) group.addEventListener("change", render);
        content.addEventListener("click", event => {
            if (event.target.closest('a[href="#method-result-timings"]')) {
                root.querySelector("#method-result-timings").open = true;
            }
        });
        content.hidden = false;
        render();
        if (!rows.length && !unpaired.length) status.textContent = "Matched C++ runs are pending for this method.";
        if (mode.value) runSection.scrollIntoView({ block: "start" });
    } catch (error) {
        status.textContent = error.message;
    }

    function describe(row, index, labels) {
        const reference = row.relation === "reference";
        const implementation = reference ? row.right : row.left;
        const anchor = reference ? row.left : row.right;
        const type = row.relation === "reference" ? "reference" : row.relation;
        const build = implementation.build;
        const group = type === "variant" ? build : type === "binding" && !PORTABLE.has(build) ? build : "portable";
        const paired = row.mode === "cli" && row.timing_paired !== false && implementation.elapsed_ms > 0 && anchor.elapsed_ms > 0;
        return {
            ...row, index, type, group, implementation, anchor,
            ratio: paired ? implementation.elapsed_ms / anchor.elapsed_ms : null,
            label: implementationLabel(implementation, type, labels),
        };
    }
    function describeRun(run, index, labels) {
        const type = run.role === "native" ? "anchor" : run.role === "variant" ? "variant" : run.role === "binding" ? "binding"
            : run.role === "reference" ? "reference" : run.role === "third_party" ? "third_party" : "control";
        return {
            fixture: run.fixture, fixture_sha256: run.fixture_sha256, mode: run.mode,
            type, index, implementation: run, hardware: run.hardware,
            group: type === "variant" || (type === "binding" && !PORTABLE.has(run.build)) ? run.build : "portable",
            label: implementationLabel(run, type, labels), unpaired: true,
        };
    }
    function routeOf(run) {
        return run.binding_route || LANGUAGE_ROUTE[(run.language || "").toLowerCase()];
    }
    function implementationLabel(run, type, labels) {
        const language = run.language || "";
        const known = labels[`${language}\u0000${run.implementation}`];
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
        return `<th scope="row"${span > 1 ? ` rowspan="${span}"` : ""} class="n4c-impl is-${type}${label.build ? " has-build" : ""}">`
            + `<span class="n4c-impl-line" tabindex="0" data-tip aria-describedby="${description.id}">`
            + `${label.n4m ? logo() : ""}${icon(label.icon, language)}<span class="n4c-impl-name">${escape(label.name)}</span>${build}</span>`
            + (label.detail ? `<small class="n4c-impl-detail">${escape(label.detail)}</small>` : "")
            + `<span class="n4c-type is-${type}">${escape(TYPES[type])}</span>${description.span}</th>`;
    }
    function ratioCell(item, span) {
        const attributes = span > 1 ? ` rowspan="${span}"` : "";
        if (item.hasTimingPair) {
            return `<td class="n4c-num n4c-ratio"${attributes}><a href="#method-result-timings">Paired timing</a></td>`;
        }
        if (item.ratio == null) {
            const note = item.mode === "sdk" ? "no paired timing for this comparison" : "different timing boundaries";
            return `<td class="n4c-num n4c-ratio is-unpaired"${attributes}>—<span class="n4c-sr"> ${note}</span></td>`;
        }
        return `<td class="n4c-num n4c-ratio"${attributes}>${HOURGLASS}<span class="n4c-sr">time relative to portable C++ </span>${multiplier(item.ratio)}</td>`;
    }
    function verdictCell(row) {
        const explanation = row.explanation || row.reason;
        const reason = explanation ? `<small class="n4c-reason">${escape(explanation)}</small>` : "";
        return `<td class="n4c-verdict">${badge(row.status, VERDICTS)}${reason}</td>`;
    }
    function renderRuns(selected, others) {
        const table = runSection.querySelector(".n4c-compare");
        for (const body of [...table.tBodies]) body.remove();
        const byFixture = new Map();
        for (const item of [...selected, ...others]) {
            const key = JSON.stringify([item.fixture, item.mode, item.fixture_sha256]);
            if (!byFixture.has(key)) byFixture.set(key, []);
            byFixture.get(key).push(item);
        }
        const points = [];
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
            for (const item of items) if (!item.unpaired) counts[item.status] = (counts[item.status] || 0) + 1;
            const hardware = items.find(item => item.hardware)?.hardware;
            let html = `<tr class="n4c-fixture-row"><th colspan="6" scope="rowgroup"><span class="n4c-run-mode is-${mode}">${MODES[mode]}</span> <b>${escape(name)}</b>`
                + (hardware ? `<span class="n4c-fixture-meta">${escape(hardware)}</span>` : "")
                + `<span class="n4c-fixture-counts">${Object.entries(counts).map(([key, count]) => `<span class="n4c-mini is-${key}"><span aria-hidden="true">${VERDICTS[key]?.[0] || ""}</span> ${count} ${escape((VERDICTS[key]?.[1] || key).toLowerCase())}</span>`).join("")}</span></th></tr>`;
            for (const anchor of anchors.values()) {
                const id = `${mode}-anchor-${fixtureIndex}-${anchor.id}`;
                const label = { label: implementationLabel(anchor, "anchor", {}), type: "anchor", implementation: { ...anchor, hardware } };
                html += `<tr class="n4c-row is-anchor" id="${escape(id)}">${implementationCell(label, 1, ["the baseline for this mode and fixture"])}`
                    + `<td class="n4c-anchor-note" colspan="2">Baseline for this mode and fixture</td>`
                    + `<td class="n4c-num n4c-ms"><b>${milliseconds(anchor.elapsed_ms)}</b></td><td class="n4c-num n4c-ratio is-baseline">baseline</td>`
                    + `<td class="n4c-verdict"><span class="n4c-executed">Executed</span></td></tr>`;
                points.push(plotPoint({ ...label, fixture: name, mode, hardware }, id));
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
                    html += `<tr class="n4c-build-row"><th colspan="6" scope="rowgroup"><span class="n4c-build">${escape(BUILDS[group] || group)}</span> build · compared with the portable C++ anchor</th></tr>`;
                }
                const implementations = new Map();
                for (const item of members) {
                    const key = `${item.implementation.id}\u0000${item.unpaired ? "run" : "row"}`;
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
                            + `<td class="n4c-anchor-note" colspan="2">No comparison recorded for this run</td>`
                            + `<td class="n4c-num n4c-ms">${milliseconds(first.implementation.elapsed_ms)}</td><td class="n4c-num n4c-ratio is-unpaired">—</td>`
                            + `<td class="n4c-verdict"><span class="n4c-executed">Executed</span></td></tr>`;
                        points.push(plotPoint(first, id));
                        continue;
                    }
                    metrics.forEach((row, position) => {
                        const rowId = `${mode}-row-${row.index}`;
                        html += `<tr class="n4c-row is-${row.type}${position ? " is-continued" : ""}" id="${rowId}">`;
                        if (!position) html += implementationCell(row, metrics.length);
                        html += `<td class="n4c-num n4c-delta"><b>${number(row.delta)}</b><small>${escape(row.metric)}</small></td>`
                            + validationCell(row);
                        if (!position) {
                            html += `<td class="n4c-num n4c-ms"${metrics.length > 1 ? ` rowspan="${metrics.length}"` : ""}>${milliseconds(row.implementation.elapsed_ms)}</td>`
                                + ratioCell(row, metrics.length);
                        }
                        html += `${verdictCell(row)}</tr>`;
                        points.push(plotPoint(row, rowId, id));
                    });
                }
            }
            body.innerHTML = html;
            table.append(body);
        }
        const view = runSection.querySelector(".method-result-chart");
        if (points.some(point => point.metric || point.milliseconds != null) && window.Nirs4allUIBrowser) {
            points.sort((a, b) => TYPE_ORDER[a.role] - TYPE_ORDER[b.role]
                || a.implementationName.localeCompare(b.implementationName) || a.mode.localeCompare(b.mode));
            const props = {
                runs: points, mode: "campaign", onSelect: run => {
                    const target = document.getElementById(run.archive);
                    target?.scrollIntoView({ block: "nearest" });
                    document.getElementById(run.implementationRow)?.querySelector(".n4c-impl-line")
                        ?.focus({ preventScroll: true });
                },
            };
            if (chart) chart.update(props);
            else chart = Nirs4allUIBrowser.mountPipelineRunOverview(view, props);
        } else if (chart) {
            chart.unmount();
            chart = undefined;
        }
        view.hidden = !chart;
        runSection.hidden = !byFixture.size;
    }

    function plotPoint(item, archive, implementationRow = archive) {
        const run = item.implementation;
        const build = item.label.build && (BUILDS[item.label.build] || item.label.build);
        const implementationName = [item.label.name, build].filter(Boolean).join(" · ");
        return {
            archive, implementationRow, scenario: item.fixture, dataset: item.fixture, mode: item.mode,
            implementationName, implementation: `${MODES[item.mode]} · ${implementationName}`,
            implementationId: `${item.mode}:${item.type}:${run.id}`, role: item.type,
            language: run.language, version: run.version,
            comparison: item.anchor ? `Portable n4m C++ · ${MODES[item.mode]}` : undefined,
            metric: item.metric, difference: item.delta ?? undefined,
            milliseconds: run.elapsed_ms ?? undefined, timingScope: run.timing_scope,
            hardware: item.hardware, outcome: item.status,
        };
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
            const description = tip(`Canonical reference: ${ref.full}`);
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
                ? "Original n4m method, no external reference" : "External reference comparison pending"}</span>`;
        }
        if (card.notes?.length) {
            const notes = root.querySelector("#method-result-notes");
            notes.textContent = card.notes.join(" ");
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
    function renderSummary(card, rows, unpaired) {
        const scores = root.querySelector("#method-result-scores");
        scores.innerHTML = [["cli", "CLI"], ["sdk", "n4a"]].map(([key, label]) => {
            const score = card.scores[key];
            const lines = [`${label}: ${key === "cli" ? "standalone runs." : "runs inside a nirs4all pipeline."}`];
            if (score.delta_display != null) {
                lines.push(`Δ ${score.delta_display}: arithmetic mean ${score.metric} between portable C++ and the canonical reference, over ${score.delta_samples} comparison${score.delta_samples === 1 ? "" : "s"} on ${score.count} fixture${score.count === 1 ? "" : "s"}.`);
            } else {
                lines.push(card.original ? "No delta: an original method has no external reference."
                    : score.count ? "No mean delta: the reference comparisons have no common primary metric." : "No reference comparison in this mode.");
            }
            for (const field of score.delta_by_metric || []) {
                lines.push(`${field.metric} · mean ${field.delta} over ${field.samples} comparison${field.samples === 1 ? "" : "s"}.`);
            }
            if (score.worst_budget != null) {
                lines.push(`Largest error-to-budget score ${score.worst_budget}. A score above 1 exceeds the numerical budget.`);
            }
            const timedImplementation = key === "sdk" ? "the n4m binding time in the same SDK" : "portable C++ time";
            lines.push(score.speed_display
                ? `${key === "sdk" ? "End-to-end pipeline" : "Time"} ${score.speed_display}: reference time divided by ${timedImplementation}, geometric mean of ${score.timed} paired run${score.timed === 1 ? "" : "s"}. Above 1×, n4m took less time.`
                : card.original ? "No time ratio without a reference." : "No paired reference timing.");
            if (score.operator_speed_display) {
                lines.push(`Operator calls ${score.operator_speed_display}: measured within those same SDK runs, excluding SDK orchestration. The surrounding pipeline work averaged about ${score.shared_sdk_ms} ms per arm on a typical pair.`);
            } else if (key === "sdk" && score.speed_display) {
                lines.push("The paired operator measurement is unavailable across these fixtures.");
            }
            const description = tip(lines.join(" "));
            const modeIcon = key === "cli"
                ? '<svg class="n4c-mode-icon" width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="1" y="2" width="14" height="12" rx="2"/><path d="m4 6 2.5 2L4 10M8.5 10.5H12"/></svg>'
                : `<img class="n4c-mode-icon" src="${assets}brand/nirs4all-icon.svg" alt="" width="13" height="13">`;
            const empty = score.delta_display == null && !score.speed_display ? " is-empty" : "";
            const timingRatio = (key === "sdk" ? score.operator_speed_display : score.speed_display) || "—";
            const timingLabel = key === "sdk" && score.speed_display ? " operator" : "";
            return `<div class="n4c-mode${empty}" tabindex="0" data-tip aria-describedby="${description.id}">`
                + `<span class="n4c-mode-label">${modeIcon}${label}</span>`
                + (card.original ? '<span class="n4c-mode-none">No external reference</span>'
                    : `<span class="n4c-delta"><span aria-hidden="true">Δ</span><span class="n4c-sr">Mean delta</span> <b>${escape(score.delta_display ?? "—")}</b></span>`
                    + `<span class="n4c-time">${HOURGLASS}<span class="n4c-sr">Time ratio</span> ${escape(timingRatio + timingLabel)}</span>`)
                + (key === "sdk" && score.speed_display ? `<small class="n4c-mode-metric">${escape(score.speed_display)} pipeline</small>` : "")
                + (score.metric ? `<small class="n4c-mode-metric">${escape(score.metric)} · ${score.count} fixture${score.count === 1 ? "" : "s"}</small>` : "")
                + `</div>${description.span}`;
        }).join("");
        const fixtures = new Set([...rows, ...unpaired].map(item => item.fixture)).size;
        const implementations = new Set(rows.map(row => `${row.type}:${row.implementation.implementation}:${row.implementation.build || ""}:${routeOf(row.implementation) || ""}`)).size;
        const counts = {};
        for (const row of rows) counts[row.status] = (counts[row.status] || 0) + 1;
        const facts = [
            ["Fixtures", fixtures],
            ["Comparisons", rows.length.toLocaleString("en-US")],
            ["Implementations compared", implementations],
            ...Object.entries(counts).map(([key, count]) => [VERDICTS[key]?.[1] || key, count.toLocaleString("en-US")]),
        ];
        if (unpaired.length) facts.push(["Other executed runs", unpaired.length]);
        root.querySelector("#method-result-facts").innerHTML = facts
            .map(([term, value]) => `<div><dt>${escape(term)}</dt><dd>${escape(value)}</dd></div>`).join("");
    }
    function renderSettings(card, rows, unpaired, labels) {
        const distinct = values => [...new Set(values.filter(Boolean))].sort();
        const references = rows.filter(row => row.type === "reference").map(row => row.implementation);
        const thirdParty = rows.filter(row => row.type === "third_party").map(row => row.implementation);
        const bindings = rows.filter(row => row.type === "binding").map(row => row.implementation);
        const builds = distinct(rows.filter(row => row.type === "variant").map(row => BUILDS[row.implementation.build] || row.implementation.build));
        const anchors = rows.map(row => row.anchor);
        const entries = [];
        if (card.signature) entries.push(["n4m method, catalog defaults", `<code>${escape(card.signature)}</code>`]);
        if (card.reference_display) entries.push(["Canonical reference", escape(card.reference_display.full)]);
        else if (card.original) entries.push(["Original method", escape(card.original_reason || "No independent external implementation is recorded.")]);
        const referenceEntries = distinct(references.map(run => run.entry_point));
        if (referenceEntries.length) entries.push(["Reference n4a entry points", referenceEntries.map(value => `<code>${escape(value)}</code>`).join("<br>")]);
        const anchorVersions = distinct(anchors.map(run => run.version));
        if (anchorVersions.length) entries.push(["Portable C++ version", escape(anchorVersions.join(", "))]);
        if (thirdParty.length) {
            entries.push(["Third-party packages", distinct(thirdParty.map(run => [`${run.language} · ${run.implementation}`, run.version && `version ${run.version}`].filter(Boolean).join(" · ")))
                .map(escape).join("<br>")]);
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
    function renderGaps(gaps) {
        const element = root.querySelector("#method-result-gaps");
        element.hidden = !gaps.length;
        element.querySelector("summary").textContent = `Open fixture checks (${gaps.length})`;
        element.querySelector("ul").replaceChildren(...gaps.map(gap => {
            const item = document.createElement("li");
            item.textContent = [gap.fixture, gap.profile, gap.reason].filter(Boolean).join(" · ");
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
            return `<details${names.length === 1 ? " open" : ""}><summary>${escape(name)}</summary>${groups}</details>`;
        }).join("");
        container.innerHTML = `<h3>Declared fixture parameters</h3>${rows || "<p>No parameter values recorded for this selection.</p>"}`;
        container.dataset.fixture = fixture.value;
    }
    function validationCell(row) {
        const check = row.validation;
        if (!check) return `<td class="n4c-num">${row.atol == null ? "—" : number(row.atol)}</td>`;
        if (check.rule === "measurement-only") return '<td class="n4c-num">—</td>';
        const rule = check.rule === "absolute-relative"
            ? `atol ${number(check.atol)} · rtol ${number(check.rtol)}`
            : { exact: "Exact", bitwise: "Bitwise", "output-contract": "Output contract", declared: "Declared rule" }[check.rule];
        const score = check.score == null ? "—" : number(check.score);
        return `<td class="n4c-num" title="${escape(rule)}"><b>${score}</b><small>${escape(rule)}</small></td>`;
    }
    function renderTimingPairs(pairs, selected) {
        const table = root.querySelector("#method-result-timings");
        const references = selected.filter(row => row.type === "reference");
        const matching = pairs.filter(pair => references.some(row => row.mode === pair.mode
            && row.fixture === pair.fixture && row.fixture_sha256 === pair.fixture_sha256
            && row.implementation.id === pair.reference));
        matching.sort((a, b) => a.fixture.localeCompare(b.fixture) || a.mode.localeCompare(b.mode));
        table.hidden = matching.length === 0;
        table.querySelector("tbody").innerHTML = matching.map(pair => {
            const mode = `<td><span class="n4c-run-mode is-${pair.mode}">${MODES[pair.mode]}</span></td>`;
            const fixtureCell = `<th scope="row">${escape(pair.fixture)}</th>`;
            const operator = pair.operator
                ? `<tr>${fixtureCell}${mode}<td>Operator calls<small>Median of ${pair.operator.samples} runs</small></td>`
                    + `<td>${milliseconds(pair.operator.reference_ms)}</td><td>${milliseconds(pair.operator.binding_ms)}</td>`
                    + `<td>${multiplier(pair.operator.ratio)}</td></tr>`
                : "";
            const scope = pair.scope || [pair.language, pair.entry_point, "end to end"].filter(Boolean).join(" · ");
            return operator + `<tr>${fixtureCell}${mode}`
                + `<td>${escape(scope)}<small>${pair.samples > 1 ? `Median of ${pair.samples} runs` : "One paired run"}</small></td>`
                + `<td>${milliseconds(pair.reference_ms)}</td><td>${milliseconds(pair.native_ms ?? pair.binding_ms)}${pair.native_route ? `<small>${escape(pair.native_route)}</small>` : ""}</td>`
                + `<td>${multiplier(pair.ratio)}</td></tr>`;
        }).join("");
    }
})();
