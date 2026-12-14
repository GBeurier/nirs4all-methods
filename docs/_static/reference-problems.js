/* Reference problems page: shared campaign filters over reference rows, card sorting and detail dialogs. */
(() => {
    const panel = document.querySelector("#problems-filters");
    if (!panel || !window.n4cCampaignFilters) return;
    const sections = [...document.querySelectorAll("[data-rp-list]")].map(list => ({
        list,
        cards: [...list.querySelectorAll(":scope > [data-rp-card]")],
        count: list.closest("section").querySelector("[data-rp-count]"),
        problems: list.closest("section").dataset.rpKind === "problems",
        empty: list.closest("section").querySelector("[data-rp-empty]"),
    }));
    const status = document.querySelector("#problems-count");
    // The status line counts scientific problems; documented package choices are not problems.
    const total = document.querySelectorAll('[data-rp-kind="problems"] [data-rp-ref]').length;
    let view;

    function render() {
        let shown = 0;
        for (const section of sections) {
            let visible = 0;
            for (const card of section.cards) {
                let rows = 0;
                for (const row of card.querySelectorAll("[data-rp-ref]")) {
                    row.hidden = !view.matches(row);
                    if (!row.hidden) rows++;
                }
                card.hidden = !rows;
                visible += rows;
            }
            section.list.append(...[...section.cards].sort(view.compare));
            section.count.textContent = `${visible} ${visible === 1 ? "reference" : "references"}`;
            section.empty.hidden = Boolean(visible);
            if (section.problems) shown += visible;
        }
        status.textContent = `${shown} of ${total} references with problems`;
    }

    function openTarget() {
        const id = decodeURIComponent(location.hash.slice(1));
        const target = id && document.getElementById(id);
        if (!target) return;
        if (target.closest("[hidden]")) view.clear();
        const dialog = target.closest("dialog");
        if (dialog) {
            if (!dialog.open) dialog.showModal();
            target.scrollIntoView({ block: "start" });
            return;
        }
        target.scrollIntoView({ block: "start" });
        if (target.matches("[data-rp-card]")) {
            for (const card of document.querySelectorAll("[data-rp-card].is-target")) card.classList.remove("is-target");
            target.classList.add("is-target");
        }
    }

    view = window.n4cCampaignFilters(panel, render);
    render();
    document.addEventListener("click", event => {
        const button = event.target.closest("[data-rp-dialog]");
        if (button) document.getElementById(button.dataset.rpDialog)?.showModal();
    });
    window.addEventListener("hashchange", openTarget);
    openTarget();
})();
