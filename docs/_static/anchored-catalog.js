/* Filter, sort and group the reference campaign catalog. The URL keeps the current view. */
(() => {
    const root = document.getElementById("method-comparison");
    const panel = document.getElementById("catalog-filters");
    if (!root || !panel) return;
    const flat = document.getElementById("catalog-flat");
    const counter = document.getElementById("anchored-catalog-count");
    const empty = document.getElementById("catalog-empty");
    const results = document.getElementById("catalog-results");
    const sections = [...root.querySelectorAll("section[data-family]")].map(section => ({
        section,
        list: section.querySelector(".n4c-cards"),
        count: section.querySelector(".n4c-family-count"),
        cards: [...section.querySelectorAll("article[data-algo]")],
    }));
    const cards = sections.flatMap(entry => entry.cards);
    const total = cards.length;

    function render() {
        const grouped = view.grouped;
        let shown = 0;
        for (const entry of sections) {
            let visible = 0;
            for (const card of entry.cards) {
                card.hidden = !view.matches(card);
                if (!card.hidden) visible++;
            }
            if (grouped) entry.list.append(...[...entry.cards].sort(view.compare));
            entry.section.hidden = !grouped || visible === 0;
            entry.count.textContent = visible === entry.cards.length
                ? `${visible} ${visible === 1 ? "method" : "methods"}`
                : `${visible} of ${entry.cards.length} methods`;
            shown += visible;
        }
        flat.hidden = grouped;
        if (!grouped) flat.append(...[...cards].sort(view.compare));
        counter.textContent = shown ? `${shown} of ${total} methods` : "No methods match the current filters";
        empty.hidden = shown > 0;
    }
    const view = window.n4cCampaignFilters(panel, render);

    root.addEventListener("click", event => {
        const trigger = event.target.closest("button[data-verdict-dialog]");
        if (trigger) document.getElementById(trigger.dataset.verdictDialog).showModal();
    });
    empty.querySelector("[data-reset]").addEventListener("click", () => {
        view.clear();
        view.search.focus();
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
    render();
    // An old catalog link with ?method= lands on the card of that method.
    const method = new URLSearchParams(location.search).get("method");
    const card = method && root.querySelector(`article[data-algo="${CSS.escape(method)}"]`);
    if (card) {
        card.classList.add("is-target");
        card.scrollIntoView({ block: "center" });
        card.querySelector(".method-link")?.focus({ preventScroll: true });
    }
})();
