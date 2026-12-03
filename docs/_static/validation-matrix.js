(() => {
    const table = document.querySelector(".n4-validation-matrix");
    if (!table) return;
    const query = document.querySelector("#validation-search");
    const category = document.querySelector("#validation-category");
    const status = document.querySelector("#validation-status");
    const counter = document.querySelector("#validation-count");
    const buttons = Array.from(document.querySelectorAll(".n4-validation-modes button"));
    const scoped = Array.from(document.querySelectorAll("[data-evidence-mode]"));
    const groupHeadings = table.querySelectorAll("[data-native-span]");
    const groups = Array.from(table.tBodies, body => ({ body, rows: Array.from(body.querySelectorAll("tr[data-status]")) }));
    let mode = "native";
    function filter() {
        const terms = query.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
        let count = 0;
        for (const { body, rows } of groups) {
            let shown = 0;
            const group = !category.value || category.value === body.dataset.category;
            for (const row of rows) {
                const verdict = mode === "n4a" ? row.dataset.sdkStatus : row.dataset.status;
                row.hidden = !group || (status.value && status.value !== verdict)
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
    for (const button of buttons) button.addEventListener("click", () => {
        mode = button.dataset.mode;
        for (const control of buttons) control.setAttribute("aria-pressed", String(control === button));
        for (const element of scoped) element.hidden = element.dataset.evidenceMode !== mode;
        for (const heading of groupHeadings) heading.colSpan = Number(mode === "n4a" ? heading.dataset.n4aSpan : heading.dataset.nativeSpan);
        filter();
    });
})();
