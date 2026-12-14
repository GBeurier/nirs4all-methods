/* A single active button per filter group. The empty value restores all results. */
window.n4cButtonFilter = group => {
    const buttons = [...group.querySelectorAll("button[data-value]")];
    let active = "";
    const control = {
        get value() { return active; },
        set value(value) {
            active = buttons.some(button => button.dataset.value === value) ? value : "";
            for (const button of buttons) {
                button.setAttribute("aria-pressed", String(button.dataset.value === active));
            }
        },
    };
    group.addEventListener("click", event => {
        const button = event.target.closest("button[data-value]");
        if (!button || !buttons.includes(button)) return;
        const value = button.dataset.value === active ? "" : button.dataset.value;
        if (value === active) return;
        control.value = value;
        group.dispatchEvent(new Event("change"));
    });
    control.value = "";
    return control;
};

/* Independent show/hide buttons. `value` lists the shown values, or is empty when all are shown.
 * A button[data-only] shows its value alone and button[data-all] shows every value again.
 * Hiding the last shown value shows them all, so a group never empties the results by itself. */
window.n4cToggleFilter = group => {
    const buttons = [...group.querySelectorAll("button[data-value]")];
    const values = buttons.map(button => button.dataset.value);
    const reset = group.querySelector("button[data-all]");
    let shown = new Set(values);
    function sync() {
        for (const button of buttons) button.setAttribute("aria-pressed", String(shown.has(button.dataset.value)));
        if (reset) reset.hidden = shown.size === values.length;
    }
    const control = {
        get value() { return shown.size === values.length ? "" : values.filter(value => shown.has(value)).join(","); },
        set value(text) {
            const wanted = String(text || "").split(",").filter(value => values.includes(value));
            shown = new Set(wanted.length ? wanted : values);
            sync();
        },
        has: value => shown.has(value),
    };
    group.addEventListener("click", event => {
        const button = event.target.closest("button");
        if (!button || !group.contains(button)) return;
        if (button === reset) shown = new Set(values);
        else if (button.dataset.only !== undefined) shown = new Set([button.dataset.only]);
        else if (buttons.includes(button)) {
            const value = button.dataset.value;
            if (!shown.has(value)) shown.add(value);
            else if (shown.size > 1) shown.delete(value);
            else shown = new Set(values);
        } else return;
        sync();
        group.dispatchEvent(new Event("change"));
    });
    sync();
    return control;
};

/* Shared hover and focus tooltip for the campaign pages.
 * A trigger carries data-tip and aria-describedby pointing to hidden text, so assistive
 * technology reads the same description without the visual tooltip. */
(() => {
    const tip = document.getElementById("n4c-tip");
    if (!tip) return;
    let active;
    let dismiss;
    function text(trigger) {
        return (trigger.getAttribute("aria-describedby") || "").split(/\s+/)
            .map(id => document.getElementById(id))
            .filter(node => node && node !== tip)
            .map(node => node.textContent.replace(/\s+/g, " ").trim())
            .filter(Boolean).join(" ");
    }
    function place(trigger) {
        const bounds = trigger.getBoundingClientRect();
        const margin = 8;
        tip.style.left = `${Math.max(margin, Math.min(bounds.left, innerWidth - tip.offsetWidth - margin))}px`;
        const below = bounds.bottom + 6;
        const top = below + tip.offsetHeight < innerHeight - margin ? below : bounds.top - tip.offsetHeight - 6;
        tip.style.top = `${Math.max(margin, top)}px`;
    }
    function show(trigger) {
        clearTimeout(dismiss);
        if (active === trigger) return;
        const content = text(trigger);
        if (!content) return;
        active = trigger;
        tip.textContent = content;
        tip.hidden = false;
        place(trigger);
    }
    function hide() {
        clearTimeout(dismiss);
        active = undefined;
        tip.hidden = true;
    }
    const later = () => {
        clearTimeout(dismiss);
        dismiss = setTimeout(hide, 160);
    };
    document.addEventListener("pointerover", event => {
        const trigger = event.target.closest?.("[data-tip]");
        if (trigger) show(trigger);
        else if (active && !tip.contains(event.target)) later();
    });
    document.addEventListener("focusin", event => {
        const trigger = event.target.closest?.("[data-tip]");
        if (trigger) show(trigger);
        else hide();
    });
    document.addEventListener("focusout", event => {
        if (event.target === active) hide();
    });
    document.addEventListener("keydown", event => {
        if (event.key === "Escape" && !tip.hidden) hide();
    });
    tip.addEventListener("pointerenter", () => clearTimeout(dismiss));
    tip.addEventListener("pointerleave", later);
    addEventListener("scroll", () => active && place(active), { passive: true, capture: true });
    addEventListener("resize", hide);
})();

/* Shared search, chip filters, sort and URL state of the catalogue and the matrix.
 * The panel holds the controls; `update` runs after each change. Items carry the
 * data-name, data-family, data-verdict, data-reference, data-speed-* and data-diff-*
 * keys, and data-search for the free-text search. */
window.n4cCampaignFilters = (panel, update) => {
    const search = panel.querySelector('input[type="search"]');
    const sort = panel.querySelector("[data-sort]");
    const directions = [...panel.querySelectorAll("[data-direction] button[data-value]")];
    const grouping = panel.querySelector("[data-grouping]");
    const reset = panel.querySelector("[data-reset]");
    const groups = [...panel.querySelectorAll("[data-filter]")];
    const filters = Object.fromEntries(groups.map(group => [group.dataset.filter, window.n4cButtonFilter(group)]));
    const itemFilters = groups.filter(group => group.dataset.filterScope !== "columns").map(group => group.dataset.filter);
    const numeric = { "speed-cli": "speedCli", "speed-sdk": "speedSdk", "diff-cli": "diffCli", "diff-sdk": "diffSdk" };
    const verdictOrder = { fail: 0, warning: 1, gap: 2, "pending-requalification": 2,
        "insufficient-evidence": 2, "pass-documented": 3, pass: 4 };
    // Time ratios read best from the largest; every other order starts ascending.
    const option = () => sort.selectedOptions[0]?.dataset || {};
    const defaultDescending = () => sort.value.startsWith("speed-") || option().descending === "true";
    let descending = false;
    let grouped = true;

    function changed() {
        return Boolean(search.value || Object.values(filters).some(filter => filter.value)
            || sort.value !== "name" || descending !== defaultDescending() || !grouped);
    }
    function sync() {
        for (const button of directions) {
            button.setAttribute("aria-pressed", String((button.dataset.value === "desc") === descending));
        }
        grouping?.setAttribute("aria-pressed", String(grouped));
        reset.hidden = !changed();
    }
    function remember() {
        const url = new URL(location.href);
        const entries = [["q", search.value.trim()],
            ...Object.entries(filters).map(([key, filter]) => [key, filter.value]),
            ["sort", sort.value === "name" ? "" : sort.value],
            ["direction", descending === defaultDescending() ? "" : descending ? "desc" : "asc"],
            ["group", grouped ? "" : "flat"]];
        for (const [key, value] of entries) {
            if (value) url.searchParams.set(key, value);
            else url.searchParams.delete(key);
        }
        url.searchParams.delete("search");
        if (url.href !== location.href) history.replaceState(null, "", url);
    }
    function apply() {
        sync();
        remember();
        update();
    }
    function restore() {
        const query = new URLSearchParams(location.search);
        search.value = query.get("q") || query.get("search") || "";
        for (const [key, filter] of Object.entries(filters)) filter.value = query.get(key) || "";
        sort.value = query.get("sort") || "name";
        if (!sort.value) sort.value = "name";
        const direction = query.get("direction");
        descending = direction ? direction === "desc" : defaultDescending();
        grouped = query.get("group") !== "flat";
    }
    const view = {
        filters,
        search,
        get grouped() { return grouped; },
        matches(item) {
            const terms = search.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
            // An item may carry several space-separated values, such as two reference languages.
            return itemFilters.every(key => !filters[key].value
                    || (item.dataset[key] || "").split(" ").includes(filters[key].value))
                && terms.every(term => item.dataset.search.includes(term));
        },
        compare(a, b) {
            const byName = a.dataset.name.localeCompare(b.dataset.name) || a.id.localeCompare(b.id);
            const sign = descending ? -1 : 1;
            if (sort.value === "verdict") {
                return sign * (verdictOrder[a.dataset.verdict] - verdictOrder[b.dataset.verdict]) || byName;
            }
            const field = numeric[sort.value] || option().field;
            if (!field) return sign * byName;
            const left = parseFloat(a.dataset[field]);
            const right = parseFloat(b.dataset[field]);
            const hasLeft = Number.isFinite(left);
            const hasRight = Number.isFinite(right);
            // Methods without a value stay last in both directions.
            if (hasLeft !== hasRight) return hasLeft ? -1 : 1;
            if (hasLeft && sort.value === "speed-sdk" && a.dataset.sdkClock !== b.dataset.sdkClock) {
                return a.dataset.sdkClock === "operator" ? -1 : 1;
            }
            return hasLeft && left !== right ? sign * (left - right) : byName;
        },
        clear() {
            search.value = "";
            for (const filter of Object.values(filters)) filter.value = "";
            sort.value = "name";
            descending = false;
            grouped = true;
            apply();
        },
        refresh: apply,
    };
    search.addEventListener("input", apply);
    for (const group of groups) group.addEventListener("change", apply);
    sort.addEventListener("change", () => {
        descending = defaultDescending();
        apply();
    });
    for (const button of directions) {
        button.addEventListener("click", () => {
            descending = button.dataset.value === "desc";
            apply();
        });
    }
    grouping?.addEventListener("click", () => {
        grouped = !grouped;
        apply();
    });
    reset.addEventListener("click", () => {
        view.clear();
        search.focus();
    });
    document.addEventListener("keydown", event => {
        const typing = event.target.closest?.("input, select, textarea, [contenteditable='true']");
        if (event.key === "/" && !typing) {
            event.preventDefault();
            search.focus();
        } else if (event.key === "Escape" && event.target === search && search.value) {
            search.value = "";
            apply();
        }
    });
    restore();
    sync();
    return view;
};
