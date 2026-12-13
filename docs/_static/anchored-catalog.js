/* Filter, sort and group the reference campaign catalog. The URL keeps the current view. */
(() => {
    const root = document.getElementById("method-comparison");
    if (!root) return;
    const search = document.getElementById("anchored-catalog-search");
    const verdictGroup = document.getElementById("catalog-verdict");
    const referenceGroup = document.getElementById("catalog-reference");
    const filter = control => control.matches("select") ? control : window.n4cButtonFilter(control);
    const verdict = filter(verdictGroup);
    const reference = filter(referenceGroup);
    const sort = document.getElementById("catalog-sort");
    const direction = document.getElementById("catalog-sort-direction");
    const grouping = document.getElementById("catalog-group");
    const flat = document.getElementById("catalog-flat");
    const reset = document.getElementById("catalog-reset");
    const counter = document.getElementById("anchored-catalog-count");
    const empty = document.getElementById("catalog-empty");
    const results = document.getElementById("catalog-results");
    const chips = [...document.querySelectorAll(".n4c-families [data-family]")];
    const sections = [...root.querySelectorAll("section[data-family]")].map(section => ({
        section,
        list: section.querySelector(".n4c-cards"),
        count: section.querySelector(".n4c-family-count"),
        cards: [...section.querySelectorAll("article[data-algo]")],
    }));
    const cards = sections.flatMap(entry => entry.cards);
    const total = cards.length;
    const sortFields = { "speed-cli": "speedCli", "speed-sdk": "speedSdk", "diff-cli": "diffCli", "diff-sdk": "diffSdk" };
    const verdictOrder = { fail: 0, warning: 1, gap: 2, "pending-requalification": 2,
        "insufficient-evidence": 2, "pass-documented": 3, pass: 4 };
    const defaultDescending = () => Boolean(results && sort.value.startsWith("speed-"));
    let family = "";
    let descending = false;
    let grouped = true;

    const params = () => new URLSearchParams(location.search);
    function restore() {
        const query = params();
        search.value = query.get("q") || query.get("search") || "";
        verdict.value = query.get("verdict") || "";
        reference.value = query.get("reference") || "";
        if (!verdict.value) verdict.value = "";
        if (!reference.value) reference.value = "";
        sort.value = query.get("sort") || "name";
        if (!sort.value) sort.value = "name";
        descending = direction ? query.get("direction") === "desc" : defaultDescending();
        grouped = !grouping || query.get("group") !== "flat";
        family = chips.some(chip => chip.dataset.family === query.get("family")) ? query.get("family") : "";
    }
    function remember() {
        const url = new URL(location.href);
        for (const [key, value] of [["q", search.value.trim()], ["family", family], ["verdict", verdict.value],
            ["reference", reference.value], ["sort", sort.value === "name" ? "" : sort.value],
            ["direction", direction && descending ? "desc" : ""],
            ["group", grouped ? "" : "flat"]]) {
            if (value) url.searchParams.set(key, value);
            else url.searchParams.delete(key);
        }
        url.searchParams.delete("search");
        if (url.href !== location.href) history.replaceState(null, "", url);
    }
    function compare(a, b) {
        const byName = a.dataset.name.localeCompare(b.dataset.name) || a.dataset.algo.localeCompare(b.dataset.algo);
        const sign = descending ? -1 : 1;
        if (sort.value === "verdict") {
            return sign * (verdictOrder[a.dataset.validation] - verdictOrder[b.dataset.validation]) || byName;
        }
        const field = sortFields[sort.value];
        if (!field) return sign * byName;
        const left = parseFloat(a.dataset[field]);
        const right = parseFloat(b.dataset[field]);
        const hasLeft = Number.isFinite(left);
        const hasRight = Number.isFinite(right);
        if (hasLeft !== hasRight) return hasLeft ? -1 : 1;
        if (hasLeft && sort.value === "speed-sdk" && a.dataset.sdkClock !== b.dataset.sdkClock) {
            return a.dataset.sdkClock === "operator" ? -1 : 1;
        }
        return hasLeft && left !== right ? sign * (left - right) : byName;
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
            if (grouped) entry.list.append(...[...entry.cards].sort(compare));
            entry.section.hidden = !grouped || visible === 0;
            entry.count.textContent = visible === entry.cards.length
                ? `${visible} ${visible === 1 ? "method" : "methods"}`
                : `${visible} of ${entry.cards.length} methods`;
            shown += visible;
        }
        if (flat) flat.hidden = grouped;
        if (!grouped) flat.append(...[...cards].sort(compare));
        if (direction) {
            direction.setAttribute("aria-pressed", String(descending));
            direction.title = descending ? "Descending order" : "Ascending order";
        }
        grouping?.setAttribute("aria-pressed", String(grouped));
        for (const chip of chips) chip.setAttribute("aria-pressed", String(chip.dataset.family === family));
        counter.textContent = shown ? `${shown} of ${total} methods` : "No methods match the current filters";
        empty.hidden = shown > 0;
        reset.hidden = !(search.value || family || verdict.value || reference.value || sort.value !== "name" || descending || !grouped);
        remember();
    }
    function clear() {
        search.value = "";
        verdict.value = "";
        reference.value = "";
        sort.value = "name";
        descending = false;
        grouped = true;
        family = "";
        render();
    }
    search.addEventListener("input", render);
    root.addEventListener("click", event => {
        const trigger = event.target.closest("button[data-verdict-dialog]");
        if (trigger) document.getElementById(trigger.dataset.verdictDialog).showModal();
    });
    for (const control of [verdictGroup, referenceGroup]) control.addEventListener("change", render);
    sort.addEventListener("change", () => {
        if (results) descending = defaultDescending();
        render();
    });
    direction?.addEventListener("click", () => { descending = !descending; render(); });
    grouping?.addEventListener("click", () => { grouped = !grouped; render(); });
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
    if (results) {
        const frame = results.querySelector("iframe");
        root.addEventListener("click", event => {
            const score = event.target.closest("a[data-catalog-score]");
            if (!score || event.defaultPrevented || event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
            event.preventDefault();
            const url = new URL(score.href);
            url.searchParams.set("embedded", "1");
            results.querySelector("h2").textContent = score.getAttribute("aria-label");
            frame.src = url;
            results.showModal();
        });
        frame.addEventListener("load", () => {
            frame.contentDocument?.addEventListener("keydown", event => {
                if (event.key === "Escape" && !event.defaultPrevented && results.open) results.close();
            });
        });
        results.addEventListener("close", () => frame.removeAttribute("src"));
    }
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
