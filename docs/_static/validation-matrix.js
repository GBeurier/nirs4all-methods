(() => {
    const table = document.querySelector(".n4-validation-matrix");
    if (!table) return;
    const query = document.querySelector("#validation-search");
    const category = document.querySelector("#validation-category");
    const status = document.querySelector("#validation-status");
    const counter = document.querySelector("#validation-count");
    const groups = Array.from(table.tBodies, body => ({ body, rows: Array.from(body.querySelectorAll("tr[data-status]")) }));
    function filter() {
        const terms = query.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
        let count = 0;
        for (const { body, rows } of groups) {
            let shown = 0;
            const group = !category.value || category.value === body.dataset.category;
            for (const row of rows) {
                const verdicts = [row.dataset.status, row.dataset.sdkStatus];
                row.hidden = !group || (status.value && !verdicts.includes(status.value))
                    || !terms.every(term => row.dataset.search.toLowerCase().includes(term));
                if (!row.hidden) shown++;
            }
            body.hidden = shown === 0;
            count += shown;
        }
        counter.textContent = `${count} ${count === 1 ? "method" : "methods"}`;
    }
    query.addEventListener("input", filter);
    category.addEventListener("change", filter);
    status.addEventListener("change", filter);

    const tooltip = document.querySelector("#validation-tooltip");
    if (tooltip) {
        const methods = new Map();
        let active;
        let dismiss;
        const hide = () => {
            active?.removeAttribute("aria-describedby");
            active = undefined;
            tooltip.hidden = true;
        };
        function position(cell) {
            const bounds = cell.getBoundingClientRect();
            const margin = 8;
            tooltip.style.left = `${Math.max(margin, Math.min(bounds.left, innerWidth - tooltip.offsetWidth - margin))}px`;
            const below = bounds.bottom + margin;
            const top = below + tooltip.offsetHeight < innerHeight ? below : bounds.top - tooltip.offsetHeight - margin;
            tooltip.style.top = `${Math.max(margin, top)}px`;
        }
        async function show(cell) {
            clearTimeout(dismiss);
            if (active === cell) return;
            hide();
            active = cell;
            const method = cell.closest("tr").dataset.method;
            const [mode, ...column] = cell.dataset.measurement.split("/");
            if (!methods.has(method)) {
                const url = `${table.dataset.measurementRoot}/${encodeURIComponent(method)}.json`;
                methods.set(method, fetch(url).then(response => {
                    if (!response.ok) throw new Error(`HTTP ${response.status}`);
                    return response.json();
                }).catch(error => {
                    methods.delete(method);
                    throw error;
                }));
            }
            let description;
            try {
                const data = await methods.get(method);
                description = data.method.matrix[mode]?.[column.join("/")]?.description;
            } catch {
                description = "Open the method details to load the measurements.";
            }
            if (active !== cell || !description) return;
            tooltip.textContent = `${cell.getAttribute("aria-label")}\n${description}`;
            tooltip.hidden = false;
            cell.setAttribute("aria-describedby", tooltip.id);
            position(cell);
        }
        const scheduleHide = () => { dismiss = setTimeout(hide, 180); };
        table.addEventListener("pointerover", event => {
            const cell = event.target.closest("[data-measurement]");
            if (cell) show(cell);
        });
        table.addEventListener("pointerout", event => {
            const cell = event.target.closest("[data-measurement]");
            if (cell && !cell.contains(event.relatedTarget)) scheduleHide();
        });
        tooltip.addEventListener("pointerenter", () => clearTimeout(dismiss));
        tooltip.addEventListener("pointerleave", scheduleHide);
        table.closest(".n4-validation-scroll").addEventListener("scroll", () => {
            if (!active) return;
            if (!active.matches(":hover")) hide();
            else if (!tooltip.hidden) position(active);
        }, { passive: true });
        window.addEventListener("resize", hide);
    }

    const dialog = document.querySelector("#campaign-measurements");
    if (!dialog) return;
    const title = dialog.querySelector("#campaign-method");
    const fixture = dialog.querySelector("#campaign-fixture");
    const variant = dialog.querySelector("#campaign-variant");
    const mode = dialog.querySelector("#campaign-mode");
    const detailCount = dialog.querySelector("#campaign-count");
    const detailBody = dialog.querySelector("tbody");
    let measurements = [];
    let request;

    function setOptions(select, values) {
        select.length = 1;
        for (const value of [...new Set(values)].sort()) select.add(new Option(value, value));
        select.value = "";
    }

    function renderMeasurements() {
        const content = document.createDocumentFragment();
        for (const row of measurements) {
            const leftMode = row.left.split("-", 1)[0];
            const rightMode = row.right.split("-", 1)[0];
            const comparisonMode = leftMode === rightMode ? leftMode : "cross";
            if ((fixture.value && fixture.value !== row.scenario)
                || (variant.value && variant.value !== row.lane)
                || (mode.value && mode.value !== comparisonMode)) continue;
            const tr = document.createElement("tr");
            const name = document.createElement("th");
            name.scope = "row";
            name.textContent = row.scenario;
            const digest = document.createElement("small");
            digest.textContent = row.fixture_sha256;
            name.append(digest);
            tr.append(name);
            const verdict = row.scenario_status === "warning" && row.verdict === "fail"
                ? "Warning (outside tolerance)" : row.verdict;
            const tolerance = [row.atol && `abs ${row.atol}`, row.rtol && `rel ${row.rtol}`].filter(Boolean).join(" · ");
            for (const value of [row.lane, `${row.left} ↔ ${row.right}`, [row.field, row.metric].filter(Boolean).join(" · "),
                row.delta, tolerance, row.left_ms, row.right_ms, verdict,
                [row.timing_scope, row.reference_kind, row.notes].filter(Boolean).join(" · ")]) {
                tr.insertCell().textContent = value || "–";
            }
            content.append(tr);
        }
        const count = content.childElementCount;
        detailBody.replaceChildren(content);
        detailCount.textContent = `${count} ${count === 1 ? "measurement" : "measurements"}`;
    }

    for (const select of [fixture, variant, mode]) select.addEventListener("change", renderMeasurements);
    table.addEventListener("click", async event => {
        const button = event.target.closest("button[data-measurements]");
        if (!button) return;
        title.textContent = button.dataset.method;
        measurements = [];
        detailBody.replaceChildren();
        detailCount.textContent = "Loading measurements…";
        setOptions(fixture, []);
        setOptions(variant, []);
        mode.value = "";
        dialog.showModal();
        request = new AbortController();
        const { signal } = request;
        try {
            const response = await fetch(button.dataset.measurements, { signal });
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const rows = await response.json();
            if (signal.aborted) return;
            measurements = rows;
            setOptions(fixture, rows.map(row => row.scenario));
            setOptions(variant, rows.map(row => row.lane));
            renderMeasurements();
        } catch (error) {
            if (!signal.aborted) detailCount.textContent = "Measurements could not be loaded. Download the CSV in the campaign report.";
        }
    });
    dialog.addEventListener("close", () => request?.abort());
})();
