(() => {
    const table = document.querySelector(".n4-validation-matrix");
    if (!table) return;
    const panel = document.getElementById("validation-filters");
    const counter = document.querySelector("#validation-count");
    // `reveal` clears the filters that hide a targeted row; `columnsChanged` follows column visibility.
    let reveal;
    const columnsChanged = new EventTarget();
    if (panel) {
        const groups = Array.from(table.querySelectorAll("tbody[data-category]"), body => ({
            body,
            rows: Array.from(body.querySelectorAll("tr[data-method]")),
        }));
        const rows = groups.flatMap(group => group.rows);
        const flat = table.querySelector("tbody[data-flat]");
        const leading = table.tHead.rows[0].querySelectorAll("th[rowspan]").length;
        const headers = Array.from(table.tHead.rows[1].cells);
        const spans = Array.from(table.tHead.rows[0].querySelectorAll("th[data-group]"));
        let backend = "";
        function showColumns() {
            const value = view.filters.backend?.value || "";
            if (value === backend) return;
            backend = value;
            const hidden = headers.map(cell => Boolean(value) && !cell.dataset.backends.split(" ").includes(value));
            headers.forEach((cell, index) => { cell.hidden = hidden[index]; });
            for (const span of spans) {
                const shown = headers.filter((cell, index) => cell.dataset.group === span.dataset.group && !hidden[index]).length;
                span.hidden = shown === 0;
                span.colSpan = Math.max(shown, 1);
            }
            for (const row of rows) {
                for (let index = 0; index < headers.length; index++) row.cells[leading + index].hidden = hidden[index];
            }
            const width = leading + hidden.filter(value => !value).length;
            for (const header of table.querySelectorAll(".n4-validation-group th")) header.colSpan = width;
            columnsChanged.dispatchEvent(new Event("change"));
        }
        function render() {
            let count = 0;
            const grouped = view.grouped;
            for (const { body, rows: members } of groups) {
                let shown = 0;
                for (const row of members) {
                    row.hidden = !view.matches(row);
                    if (!row.hidden) shown++;
                }
                if (grouped) body.append(...[...members].sort(view.compare));
                body.hidden = !grouped || shown === 0;
                count += shown;
            }
            flat.hidden = grouped || count === 0;
            if (!grouped) flat.append(...[...rows].sort(view.compare));
            counter.textContent = `${count} ${count === 1 ? "method" : "methods"}`;
            showColumns();
            table.dispatchEvent(new Event("filtered"));
        }
        const view = window.n4cCampaignFilters(panel, render);
        reveal = () => view.clear();
        render();
    } else {
        legacyFilters();
    }
    // A link such as validation.html#method.id selects that method's row.
    function target() {
        const id = decodeURIComponent(location.hash.slice(1));
        const row = id && Array.from(table.querySelectorAll("tr[data-method]")).find(tr => tr.dataset.method === id);
        if (!row) return;
        if (row.hidden || row.closest("tbody").hidden) reveal?.();
        row.scrollIntoView({ block: "center" });
        row.querySelector("th a")?.focus({ preventScroll: true });
    }
    addEventListener("hashchange", target);
    target();

    // Select-based filters of the inventory pages without a reference campaign.
    function legacyFilters() {
        const query = document.querySelector("#validation-search");
        const categoryGroup = document.querySelector("#validation-category");
        const statusGroup = document.querySelector("#validation-status");
        const counter = document.querySelector("#validation-count");
        const columnsGroup = document.querySelector("#validation-columns");
        const control = group => group?.matches("select") ? group : group && window.n4cButtonFilter(group);
        const category = control(categoryGroup);
        const status = control(statusGroup);
        const columns = control(columnsGroup);
        const groups = Array.from(table.tBodies, body => ({ body, rows: Array.from(body.querySelectorAll("tr[data-status]")) }));
        function showColumns() {
            if (!columns) return;
            const span = table.querySelectorAll("thead tr:last-child th").length;
            let shown = 0;
            for (const cell of table.querySelectorAll("[data-group]")) {
                cell.hidden = Boolean(columns.value) && cell.dataset.group !== columns.value;
                if (!cell.hidden && cell.closest("thead tr:last-child")) shown++;
            }
            for (const header of table.querySelectorAll(".n4-validation-group th")) {
                header.colSpan = table.tHead.rows[0].querySelectorAll('th[rowspan]').length + (columns.value ? shown : span);
            }
        }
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
            table.dispatchEvent(new Event("filtered"));
        }
        query.addEventListener("input", filter);
        categoryGroup.addEventListener("change", filter);
        statusGroup.addEventListener("change", filter);
        columnsGroup?.addEventListener("change", showColumns);
        reveal = () => {
            query.value = "";
            category.value = "";
            status.value = "";
            filter();
        };
    }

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
        function plain(cell, text) {
            hide();
            active = cell;
            const title = document.createElement("strong");
            title.textContent = cell.getAttribute("aria-label");
            const note = document.createElement("span");
            note.textContent = text;
            tooltip.replaceChildren(title, note);
            tooltip.hidden = false;
            cell.setAttribute("aria-describedby", tooltip.id);
            position(cell);
        }
        async function show(cell) {
            clearTimeout(dismiss);
            if (active === cell) return;
            if (!cell.dataset.measurement) {
                plain(cell, cell.dataset.note || "No comparison is recorded for this column in this mode.");
                return;
            }
            hide();
            active = cell;
            const method = cell.closest("tr").dataset.method;
            const [mode, ...column] = cell.dataset.measurement.split("/");
            if (!methods.has(method)) {
                const url = `${table.dataset.measurementRoot}/${encodeURIComponent(method)}.json?v=${table.dataset.revision}`;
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
            const [summary, ...lines] = description.split("\n");
            const title = document.createElement("strong");
            title.textContent = cell.getAttribute("aria-label");
            const note = document.createElement("span");
            note.textContent = summary;
            const list = document.createElement("ul");
            for (const line of lines) {
                const item = document.createElement("li");
                item.textContent = line;
                list.append(item);
            }
            tooltip.replaceChildren(title, note, ...(lines.length ? [list] : []));
            tooltip.hidden = false;
            cell.setAttribute("aria-describedby", tooltip.id);
            position(cell);
        }
        const scheduleHide = () => { dismiss = setTimeout(hide, 180); };
        const cellSelector = table.classList.contains("n4c-matrix") ? ".n4-validation-led" : "[data-measurement]";
        table.addEventListener("pointerover", event => {
            const cell = event.target.closest(cellSelector);
            if (cell) show(cell);
        });
        table.addEventListener("pointerout", event => {
            const cell = event.target.closest(cellSelector);
            if (cell && !cell.contains(event.relatedTarget)) scheduleHide();
        });
        table.addEventListener("focusin", event => {
            const cell = event.target.closest(cellSelector);
            if (cell) show(cell);
        });
        table.addEventListener("focusout", event => {
            if (event.target === active) hide();
        });
        document.addEventListener("keydown", event => {
            if (event.key === "Escape" && !tooltip.hidden) hide();
        });
        tooltip.addEventListener("pointerenter", () => clearTimeout(dismiss));
        tooltip.addEventListener("pointerleave", scheduleHide);
        table.closest(".n4-validation-scroll").addEventListener("scroll", () => {
            if (!active) return;
            if (!active.matches(":hover") && document.activeElement !== active) hide();
            else if (!tooltip.hidden) position(active);
        }, { passive: true });
        window.addEventListener("resize", hide);
    }

    // Arrow keys move between visible marks; one mark at a time is in the tab order.
    if (table.classList.contains("n4c-matrix")) {
        const marks = row => Array.from(row.querySelectorAll(".n4-validation-led")).filter(mark => !mark.closest("[hidden]"));
        const visibleRows = () => Array.from(table.querySelectorAll("tbody tr[data-method]")).filter(row => !row.hidden && !row.closest("[hidden]"));
        let current = table.querySelector("tbody tr[data-method] .n4-validation-led");
        if (current) current.tabIndex = 0;
        function move(next) {
            if (!next) return;
            if (current) current.tabIndex = -1;
            current = next;
            current.tabIndex = 0;
            current.focus();
            current.scrollIntoView({ block: "nearest", inline: "nearest" });
        }
        table.addEventListener("focusin", event => {
            const mark = event.target.closest(".n4-validation-led");
            if (mark && mark !== current) {
                if (current) current.tabIndex = -1;
                current = mark;
                current.tabIndex = 0;
            }
        });
        const resetRoving = () => {
            if (current && !current.closest("[hidden]")) return;
            const first = visibleRows()[0];
            const next = first && marks(first)[0];
            if (current) current.tabIndex = -1;
            current = next;
            if (current) current.tabIndex = 0;
        };
        table.addEventListener("filtered", resetRoving);
        columnsChanged.addEventListener("change", resetRoving);
        table.addEventListener("click", event => {
            const mark = event.target.closest(".n4-validation-led");
            if (mark) mark.focus();
        });
        table.addEventListener("keydown", event => {
            const mark = event.target.closest(".n4-validation-led");
            if (!mark) return;
            const row = mark.closest("tr");
            const rowMarks = marks(row);
            const index = rowMarks.indexOf(mark);
            const rows = visibleRows();
            const rowIndex = rows.indexOf(row);
            const vertical = offset => {
                const target = rows[Math.max(0, Math.min(rows.length - 1, rowIndex + offset))];
                return target && marks(target)[Math.min(index, marks(target).length - 1)];
            };
            const moves = {
                ArrowRight: () => rowMarks[index + 1],
                ArrowLeft: () => rowMarks[index - 1],
                ArrowDown: () => vertical(1),
                ArrowUp: () => vertical(-1),
                PageDown: () => vertical(10),
                PageUp: () => vertical(-10),
                Home: () => rowMarks[0],
                End: () => rowMarks.at(-1),
            };
            if (moves[event.key]) {
                event.preventDefault();
                move(moves[event.key]());
            } else if (event.key === "Enter") {
                event.preventDefault();
                const link = row.querySelector("[data-runs]") || row.querySelector("th a");
                const url = new URL(link.href);
                const [mode] = (mark.dataset.measurement || "").split("/");
                if (mode) url.searchParams.set("mode", mode);
                location.href = url.href;
            }
        });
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
