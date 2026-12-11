/* Method run details: every measured implementation against the portable C++ anchor of its mode and fixture.
 * The page only arranges recorded values; the time ratio is the quotient of the two recorded elapsed times. */
(async () => {
    const root = document.querySelector("#method-results");
    const status = root.querySelector("#method-result-status");
    const content = root.querySelector("#method-result-content");
    const fixturesGroup = root.querySelector("#method-result-fixture");
    const verdictGroup = root.querySelector("#method-result-verdict");
    const typeGroup = root.querySelector("#method-result-types");
    const assets = root.dataset.assets;
    const query = new URL(location.href).searchParams;
    const method = query.get("method");
    const charts = new Map();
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
    const milliseconds = value => value == null ? "—" : `${Number(value.toPrecision(3)).toLocaleString("en-US")} ms`;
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
        const pairedCLI = new Set(cliTimings.map(pair => `${pair.fixture_sha256}/${pair.fixture}/${pair.reference}`));
        for (const row of rows) {
            if (row.mode === "cli" && row.type === "reference"
                && pairedCLI.has(`${row.fixture_sha256}/${row.fixture}/${row.implementation.id}`)) {
                row.pairedCLI = true;
            }
        }
        renderSummary(card, rows, unpaired);
        renderSettings(card, rows, unpaired, labels);
        renderGaps(data.gaps);

        const fixtures = [...new Set([...rows, ...unpaired].map(item => item.fixture))].sort();
        fixturesGroup.innerHTML = filterButton("", "All fixtures") +
            fixtures.map(value => filterButton(value, escape(value))).join("");
        const fixturePanel = fixturesGroup.closest("details");
        const fixtureSummary = fixturePanel.querySelector("summary");
        fixturePanel.hidden = fixtures.length < 2;
        fixture = window.n4cButtonFilter(fixturesGroup);
        const present = [...new Set([...rows, ...unpaired].map(item => item.type))]
            .sort((a, b) => TYPE_ORDER[a] - TYPE_ORDER[b]);
        typeGroup.innerHTML = [["", "All implementations", rows.length + unpaired.length],
            ...present.map(type => [type, TYPES[type], [...rows, ...unpaired].filter(item => item.type === type).length])]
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

        function remember() {
            const url = new URL(location.href);
            for (const [key, value] of [["fixture", fixture.value], ["type", types.value], ["verdict", verdict.value]]) {
                if (value) url.searchParams.set(key, value);
                else url.searchParams.delete(key);
            }
            if (url.href !== location.href) history.replaceState(null, "", url);
        }
        function render() {
            fixtureSummary.textContent = fixture.value ? `Fixture · ${fixture.value}` : `All fixtures (${fixtures.length})`;
            renderFixtureSettings(data.fixture_settings || {});
            renderTimingPairs("cli", cliTimings);
            renderTimingPairs("sdk", sdkTimings);
            const keep = item => (!fixture.value || item.fixture === fixture.value) && (!types.value || item.type === types.value);
            const selected = rows.filter(row => keep(row) && (!verdict.value || row.status === verdict.value));
            const others = verdict.value ? [] : unpaired.filter(keep);
            const parts = [`${selected.length} comparison${selected.length === 1 ? "" : "s"} with portable C++`];
            if (others.length) parts.push(`${others.length} other executed run${others.length === 1 ? "" : "s"}`);
            status.textContent = parts.join(" · ");
            for (const section of content.querySelectorAll("[data-mode]")) renderMode(section, selected, others);
            remember();
        }
        for (const group of [fixturesGroup, verdictGroup, typeGroup]) group.addEventListener("change", render);
        content.addEventListener("click", event => {
            if (event.target.closest('a[href="#method-result-cli-timings"]')) {
                root.querySelector("#method-result-cli-timings").open = true;
            }
        });
        content.hidden = false;
        render();
        if (!rows.length && !unpaired.length) status.textContent = "Matched C++ runs are pending for this method.";
        const mode = query.get("mode");
        if (mode === "cli" || mode === "sdk") content.querySelector(`[data-mode="${mode}"]`)?.scrollIntoView({ block: "start" });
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
            fixture: run.fixture, mode: run.mode, type, index, implementation: run, hardware: run.hardware,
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
        if (item.pairedCLI) {
            return `<td class="n4c-num n4c-ratio"${attributes}><a href="#method-result-cli-timings">Paired CLI timings</a></td>`;
        }
        if (item.ratio == null) {
            const note = item.mode === "sdk" ? "see same-SDK timings" : "different timing boundaries";
            return `<td class="n4c-num n4c-ratio is-unpaired"${attributes}>—<span class="n4c-sr"> ${note}</span></td>`;
        }
        return `<td class="n4c-num n4c-ratio"${attributes}>${HOURGLASS}<span class="n4c-sr">time relative to portable C++ </span>${multiplier(item.ratio)}</td>`;
    }
    function verdictCell(row) {
        const explanation = row.explanation || row.reason;
        const reason = explanation ? `<small class="n4c-reason">${escape(explanation)}</small>` : "";
        return `<td class="n4c-verdict">${badge(row.status, VERDICTS)}${reason}</td>`;
    }
    function renderMode(section, selected, others) {
        const mode = section.dataset.mode;
        const scoped = selected.filter(row => row.mode === mode);
        const extra = others.filter(run => run.mode === mode);
        const table = section.querySelector("table");
        for (const body of [...table.tBodies]) body.remove();
        const byFixture = new Map();
        for (const item of [...scoped, ...extra]) {
            if (!byFixture.has(item.fixture)) byFixture.set(item.fixture, []);
            byFixture.get(item.fixture).push(item);
        }
        const points = [];
        let fixtureIndex = 0;
        for (const [name, items] of [...byFixture.entries()].sort(([a], [b]) => a.localeCompare(b))) {
            fixtureIndex++;
            const body = document.createElement("tbody");
            body.dataset.fixture = name;
            const anchors = new Map();
            for (const item of items) if (item.anchor) anchors.set(item.anchor.id, item.anchor);
            for (const item of items) if (item.unpaired && item.type === "anchor") anchors.set(item.implementation.id, item.implementation);
            const counts = {};
            for (const item of items) if (!item.unpaired) counts[item.status] = (counts[item.status] || 0) + 1;
            const hardware = items.find(item => item.hardware)?.hardware;
            let html = `<tr class="n4c-fixture-row"><th colspan="6" scope="rowgroup"><span class="n4c-fixture-label">Fixture</span> <b>${escape(name)}</b>`
                + (hardware ? `<span class="n4c-fixture-meta">${escape(hardware)}</span>` : "")
                + `<span class="n4c-fixture-counts">${Object.entries(counts).map(([key, count]) => `<span class="n4c-mini is-${key}"><span aria-hidden="true">${VERDICTS[key]?.[0] || ""}</span> ${count} ${escape((VERDICTS[key]?.[1] || key).toLowerCase())}</span>`).join("")}</span></th></tr>`;
            for (const anchor of anchors.values()) {
                const id = `${mode}-anchor-${fixtureIndex}-${escape(anchor.id)}`;
                const label = { label: implementationLabel(anchor, "anchor", {}), type: "anchor", implementation: { ...anchor, hardware } };
                html += `<tr class="n4c-row is-anchor" id="${id}">${implementationCell(label, 1, ["the baseline of every comparison in this fixture"])}`
                    + `<td class="n4c-anchor-note" colspan="2">Baseline of every comparison below</td>`
                    + `<td class="n4c-num n4c-ms"><b>${milliseconds(anchor.elapsed_ms)}</b></td><td class="n4c-num n4c-ratio is-baseline">baseline</td>`
                    + `<td class="n4c-verdict"><span class="n4c-executed">Executed</span></td></tr>`;
                points.push({
                    archive: id, scenario: name, dataset: name, implementation: "Portable n4m C++ (anchor)", implementationId: `anchor:${anchor.id}`,
                    role: "native", language: "C++", version: anchor.version, milliseconds: anchor.elapsed_ms,
                    timingScope: anchor.timing_scope, hardware,
                });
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
                        continue;
                    }
                    metrics.forEach((row, position) => {
                        html += `<tr class="n4c-row is-${row.type}${position ? " is-continued" : ""}"${position ? "" : ` id="${id}"`}>`;
                        if (!position) html += implementationCell(row, metrics.length);
                        html += `<td class="n4c-num n4c-delta"><b>${number(row.delta)}</b><small>${escape(row.metric)}</small></td>`
                            + validationCell(row);
                        if (!position) {
                            html += `<td class="n4c-num n4c-ms"${metrics.length > 1 ? ` rowspan="${metrics.length}"` : ""}>${milliseconds(row.implementation.elapsed_ms)}</td>`
                                + ratioCell(row, metrics.length);
                        }
                        html += `${verdictCell(row)}</tr>`;
                        points.push({
                            archive: id, scenario: name, dataset: name,
                            implementation: [row.label.name, row.label.build && (BUILDS[row.label.build] || row.label.build)].filter(Boolean).join(" · "),
                            implementationId: `${row.type}:${row.implementation.id}`, role: row.type,
                            language: row.implementation.language, version: row.implementation.version,
                            comparison: "Portable n4m C++", metric: row.metric, difference: row.delta ?? undefined,
                            milliseconds: row.implementation.elapsed_ms, timingScope: row.implementation.timing_scope,
                            hardware: row.hardware, outcome: row.status,
                        });
                    });
                }
            }
            body.innerHTML = html;
            table.append(body);
        }
        const view = section.querySelector(".method-result-chart");
        charts.get(mode)?.unmount();
        charts.delete(mode);
        if (points.some(point => point.metric) && window.Nirs4allUIBrowser) {
            charts.set(mode, Nirs4allUIBrowser.mountPipelineRunOverview(view, {
                runs: points, mode: mode === "cli" ? "CLI" : "n4a pipeline", onSelect: run => {
                    const target = document.getElementById(run.archive);
                    target?.scrollIntoView({ block: "nearest" });
                    target?.querySelector(".n4c-impl-line")?.focus({ preventScroll: true });
                },
            }));
        }
        view.hidden = !charts.has(mode);
        section.hidden = !byFixture.size;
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
                ? `Time ${score.speed_display}: reference time divided by ${timedImplementation}, geometric mean of ${score.timed} paired run${score.timed === 1 ? "" : "s"}. Above 1×, n4m took less time.`
                : card.original ? "No time ratio without a reference." : "No paired reference timing.");
            const description = tip(lines.join(" "));
            const modeIcon = key === "cli"
                ? '<svg class="n4c-mode-icon" width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="1" y="2" width="14" height="12" rx="2"/><path d="m4 6 2.5 2L4 10M8.5 10.5H12"/></svg>'
                : `<img class="n4c-mode-icon" src="${assets}brand/nirs4all-icon.svg" alt="" width="13" height="13">`;
            const empty = score.delta_display == null && !score.speed_display ? " is-empty" : "";
            return `<div class="n4c-mode${empty}" tabindex="0" data-tip aria-describedby="${description.id}">`
                + `<span class="n4c-mode-label">${modeIcon}${label}</span>`
                + (card.original ? '<span class="n4c-mode-none">No external reference</span>'
                    : `<span class="n4c-delta"><span aria-hidden="true">Δ</span><span class="n4c-sr">Mean delta</span> <b>${escape(score.delta_display ?? "—")}</b></span>`
                    + `<span class="n4c-time">${HOURGLASS}<span class="n4c-sr">Time ratio</span> ${escape(score.speed_display || "—")}</span>`)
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
    function renderTimingPairs(mode, pairs) {
        const table = root.querySelector(`#method-result-${mode}-timings`);
        const matching = pairs.filter(pair => !fixture.value || pair.fixture === fixture.value);
        table.hidden = matching.length === 0;
        table.querySelector("tbody").innerHTML = matching.map(pair =>
            `<tr><th scope="row">${escape(pair.fixture)}</th><td>${escape(pair.scope || pair.language)}<small>${pair.samples > 1 ? `Median of ${pair.samples} runs` : "One paired run"}</small></td>`
            + `<td>${milliseconds(pair.reference_ms)}</td><td>${milliseconds(pair.native_ms ?? pair.binding_ms)}${pair.native_route ? `<small>${escape(pair.native_route)}</small>` : ""}</td>`
            + `<td>${multiplier(pair.ratio)}</td></tr>`
        ).join("");
    }
})();
