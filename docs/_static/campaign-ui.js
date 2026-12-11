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
