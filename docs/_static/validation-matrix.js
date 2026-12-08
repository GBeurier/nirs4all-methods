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
})();
