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
