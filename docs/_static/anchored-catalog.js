/* Filter, sort and group the reference campaign catalog. The URL keeps the current view. */
(() => {
    const root = document.getElementById("method-comparison");
    if (!root) return;
    const search = document.getElementById("anchored-catalog-search");
    const verdictGroup = document.getElementById("catalog-verdict");
    const referenceGroup = document.getElementById("catalog-reference");
    const verdict = window.n4cButtonFilter(verdictGroup);
    const reference = window.n4cButtonFilter(referenceGroup);
    const sort = document.getElementById("catalog-sort");
    const reset = document.getElementById("catalog-reset");
    const counter = document.getElementById("anchored-catalog-count");
    const empty = document.getElementById("catalog-empty");
    const chips = [...document.querySelectorAll(".n4c-families [data-family]")];
    const sections = [...root.querySelectorAll("section[data-family]")].map(section => ({
        section,
        list: section.querySelector(".n4c-cards"),
        count: section.querySelector(".n4c-family-count"),
        cards: [...section.querySelectorAll("article[data-algo]")],
    }));
    const total = sections.reduce((sum, entry) => sum + entry.cards.length, 0);
    const order = { fail: 0, warning: 1, partial: 2, pending: 3, pass: 4 };
    let family = "";

    const params = () => new URLSearchParams(location.search);
    function restore() {
        const query = params();
        search.value = query.get("q") || query.get("search") || "";
        verdict.value = query.get("verdict") || "";
        reference.value = query.get("reference") || "";
        sort.value = query.get("sort") || "name";
        if (!sort.value) sort.value = "name";
        family = chips.some(chip => chip.dataset.family === query.get("family")) ? query.get("family") : "";
    }
    function remember() {
        const url = new URL(location.href);
        for (const [key, value] of [["q", search.value.trim()], ["family", family], ["verdict", verdict.value],
            ["reference", reference.value], ["sort", sort.value === "name" ? "" : sort.value]]) {
            if (value) url.searchParams.set(key, value);
            else url.searchParams.delete(key);
        }
        url.searchParams.delete("search");
        if (url.href !== location.href) history.replaceState(null, "", url);
    }
    function compare(a, b) {
        const key = sort.value;
        if (key === "verdict") {
            const difference = order[a.dataset.validation] - order[b.dataset.validation];
            if (difference) return difference;
        } else if (key === "speed-cli" || key === "speed-sdk") {
            const field = key === "speed-cli" ? "speedCli" : "speedSdk";
            const left = parseFloat(a.dataset[field]);
            const right = parseFloat(b.dataset[field]);
            const difference = (Number.isNaN(right) ? -Infinity : right) - (Number.isNaN(left) ? -Infinity : left);
            if (difference) return difference;
        }
        return a.dataset.name.localeCompare(b.dataset.name) || a.dataset.algo.localeCompare(b.dataset.algo);
    }
    function render() {
        const terms = search.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
        let shown = 0;
        for (const entry of sections) {
            let visible = 0;
            const inFamily = !family || entry.section.dataset.family === family;
            for (const card of entry.cards) {
                card.hidden = !inFamily
                    || (verdict.value && card.dataset.validation !== verdict.value)
                    || (reference.value && card.dataset.reference !== reference.value)
                    || !terms.every(term => card.dataset.search.includes(term));
                if (!card.hidden) visible++;
            }
            entry.list.append(...[...entry.cards].sort(compare));
            entry.section.hidden = visible === 0;
            entry.count.textContent = visible === entry.cards.length
                ? `${visible} ${visible === 1 ? "method" : "methods"}`
                : `${visible} of ${entry.cards.length} methods`;
            shown += visible;
        }
        for (const chip of chips) chip.setAttribute("aria-pressed", String(chip.dataset.family === family));
        counter.textContent = shown ? `${shown} of ${total} methods` : "No methods match the current filters";
        empty.hidden = shown > 0;
        reset.hidden = !(search.value || family || verdict.value || reference.value || sort.value !== "name");
        remember();
    }
    function clear() {
        search.value = "";
        verdict.value = "";
        reference.value = "";
        sort.value = "name";
        family = "";
        render();
    }
    search.addEventListener("input", render);
    root.addEventListener("click", event => {
        const trigger = event.target.closest("button[data-verdict-dialog]");
        if (trigger) document.getElementById(trigger.dataset.verdictDialog).showModal();
    });
    for (const control of [verdictGroup, referenceGroup, sort]) control.addEventListener("change", render);
    for (const chip of chips) {
        chip.addEventListener("click", () => {
            family = family === chip.dataset.family ? "" : chip.dataset.family;
            render();
        });
    }
    reset.addEventListener("click", () => {
        clear();
        search.focus();
    });
    empty.querySelector("[data-reset]").addEventListener("click", () => {
        clear();
        search.focus();
    });
    document.addEventListener("keydown", event => {
        const typing = event.target.closest?.("input, select, textarea, [contenteditable='true']");
        if (event.key === "/" && !typing) {
            event.preventDefault();
            search.focus();
        } else if (event.key === "Escape" && event.target === search && search.value) {
            search.value = "";
            render();
        }
    });
    restore();
    render();
    // An old catalog link with ?method= lands on the card of that method.
    const method = params().get("method");
    const card = method && root.querySelector(`article[data-algo="${CSS.escape(method)}"]`);
    if (card) {
        card.classList.add("is-target");
        card.scrollIntoView({ block: "center" });
        card.querySelector(".method-link")?.focus({ preventScroll: true });
    }
})();
