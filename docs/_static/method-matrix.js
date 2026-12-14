/* Filter, sort and group the validation matrix; column titles sort the rows. */
(() => {
    const table = document.getElementById("method-matrix");
    const panel = document.getElementById("validation-filters");
    if (!table || !panel) return;
    const counter = document.getElementById("validation-count");
    const empty = document.getElementById("matrix-empty");
    const flat = table.querySelector("tbody[data-flat]");
    const groups = [...table.querySelectorAll("tbody[data-category]")].map(body => ({
        body,
        heading: body.querySelector("tr.n4m-family"),
        count: body.querySelector("[data-family-count]"),
        rows: [...body.querySelectorAll("tr[data-method]")],
    }));
    const rows = groups.flatMap(group => group.rows);
    const sort = panel.querySelector("[data-sort]");
    const headers = [...table.tHead.querySelectorAll("button[data-sort-key]")];

    function render() {
        const grouped = view.grouped;
        let shown = 0;
        for (const group of groups) {
            let visible = 0;
            for (const row of group.rows) {
                row.hidden = !view.matches(row);
                if (!row.hidden) visible++;
            }
            if (grouped) group.body.append(...[...group.rows].sort(view.compare));
            group.body.hidden = !grouped || visible === 0;
            group.count.textContent = visible === group.rows.length
                ? `${visible} ${visible === 1 ? "method" : "methods"}`
                : `${visible} of ${group.rows.length} methods`;
            shown += visible;
        }
        flat.hidden = grouped;
        if (!grouped) flat.append(...[...rows].sort(view.compare));
        counter.textContent = shown ? `${shown} of ${rows.length} methods` : "No methods match the current filters";
        empty.hidden = shown > 0;
        for (const button of headers) {
            const active = button.dataset.sortKey === sort.value;
            const descending = panel.querySelector('[data-direction] button[data-value="desc"]')
                .getAttribute("aria-pressed") === "true";
            const cell = button.closest("th");
            if (active) cell.setAttribute("aria-sort", descending ? "descending" : "ascending");
            else cell.removeAttribute("aria-sort");
        }
    }
    const view = window.n4cCampaignFilters(panel, render);

    // A column title sorts by its column; a second click reverses the order.
    table.tHead.addEventListener("click", event => {
        const button = event.target.closest("button[data-sort-key]");
        if (!button) return;
        if (sort.value === button.dataset.sortKey) {
            const current = panel.querySelector('[data-direction] button[aria-pressed="false"]');
            current.click();
            return;
        }
        sort.value = button.dataset.sortKey;
        sort.dispatchEvent(new Event("change"));
    });
    empty.querySelector("[data-reset]").addEventListener("click", () => {
        view.clear();
        view.search.focus();
    });
    render();
    const target = location.hash ? document.getElementById(decodeURIComponent(location.hash.slice(1))) : null;
    if (target?.matches("tr[data-method]")) {
        target.classList.add("is-target");
        target.scrollIntoView({ block: "center" });
    }
})();
