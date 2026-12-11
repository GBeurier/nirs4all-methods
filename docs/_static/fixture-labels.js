/* Fixture names and the fixture popover for the run-details page.
 *
 * Display names come from the exported fixture labels, keyed by the exact fixture identifier and checked against
 * the fixture digest. Identifiers, digests, filter values, links and downloads are never rewritten: a missing or
 * mismatched label falls back to the recorded identifier.
 *
 * Interaction: a capsule opens a compact popover after a hover or keyboard-focus delay, so passing the pointer
 * over a long list opens nothing. The "i" button next to a capsule pins the popover (click, tap, Enter or Space);
 * the capsule itself keeps its filter behaviour. A pinned popover is not modal: Escape, the close button or a
 * click elsewhere dismisses it, and the click still reaches its target. */
(() => {
    const DELAYS = { hover: 600, focus: 700, leave: 180 };
    const registry = new Map();
    const key = (id, sha) => `${id}\u0000${sha || ""}`;
    const escape = value => String(value ?? "").replace(/[&<>"']/g, character => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    })[character]);
    const OPERATIONS = {
        spectra: "Spectral transform", prediction: "Model prediction", classification: "Classification",
        stack: "Stacked prediction", multiblock: "Multiblock model", selection: "Variable selection",
        retention: "Row retention", folds: "Fold generation", diagnostics: "Diagnostic", mixture: "Training mixture",
    };

    /** Register the labels of one method: { [scenario]: entry } with entry.sha256. */
    function register(labels) {
        for (const [id, entry] of Object.entries(labels || {})) registry.set(key(id, entry.sha256), { id, ...entry });
    }
    /** The label entry of a fixture, only when the digest matches (or none is given). */
    function entryOf(id, sha) {
        const entry = registry.get(key(id, sha));
        if (entry) return entry;
        if (sha) return undefined;
        for (const candidate of registry.values()) if (candidate.id === id) return candidate;
        return undefined;
    }
    const nameOf = (id, sha) => entryOf(id, sha)?.name || id;

    function trigger(id, sha, attributes = "") {
        return `data-fixture-id="${escape(id)}" data-fixture-sha="${escape(sha || "")}"${attributes}`;
    }
    /** The information button that pins the popover; omitted when no label is recorded. */
    function infoButton(id, sha) {
        if (!entryOf(id, sha)) return "";
        const name = nameOf(id, sha);
        return `<button type="button" class="n4c-fx-info" ${trigger(id, sha)} aria-expanded="false" `
            + `aria-haspopup="dialog" aria-label="Fixture details: ${escape(name)}"><span aria-hidden="true">i</span></button>`;
    }
    /** A filter capsule: the button keeps the raw identifier as its value; the name is only its label. */
    function capsule(id, sha, extraClass = "n4c-chip") {
        const entry = entryOf(id, sha);
        const label = `<span class="n4c-fx-name">${escape(entry?.name || id)}</span>`;
        return `<span class="n4c-fx-item"><button type="button" class="${extraClass}${entry ? " n4c-fx-capsule" : ""}" data-value="${escape(id)}" `
            + `aria-pressed="false" ${entry ? trigger(id, sha) : ""}>${label}</button>${infoButton(id, sha)}</span>`;
    }
    /** An inline name with its information button, for table headings. */
    function inline(id, sha, tag = "b") {
        const entry = entryOf(id, sha);
        return `<span class="n4c-fx-inline"><${tag} class="n4c-fx-title" title="${escape(id)}" ${entry ? trigger(id, sha) : ""}>`
            + `${escape(entry?.name || id)}</${tag}>${infoButton(id, sha)}</span>`;
    }

    // ----- popover -------------------------------------------------------------------------------------------
    let pop;
    let active;
    let pinned = false;
    let openTimer;
    let closeTimer;
    let sequence = 0;
    function element() {
        if (pop) return pop;
        pop = document.createElement("div");
        pop.className = "n4c-fx-pop";
        pop.id = "n4c-fx-pop";
        pop.hidden = true;
        pop.tabIndex = -1;
        document.body.append(pop);
        pop.addEventListener("pointerenter", () => clearTimeout(closeTimer));
        pop.addEventListener("pointerleave", () => { if (!pinned) scheduleClose(); });
        pop.addEventListener("click", event => {
            const copy = event.target.closest("[data-copy]");
            if (copy) copyText(copy);
            if (event.target.closest("[data-close]")) close(true);
        });
        return pop;
    }
    function list(rows, className) {
        return `<dl class="${className}">${rows.map(([term, value]) => `<div><dt>${escape(term)}</dt><dd>${escape(value)}</dd></div>`).join("")}</dl>`;
    }
    function content(entry, id, sha) {
        const operation = OPERATIONS[entry.operation] || "";
        const parts = [`<header><strong>${escape(entry.name)}</strong>${operation ? `<span class="n4c-fx-op">${escape(operation)}</span>` : ""}`
            + `${pinned ? '<button type="button" class="n4c-fx-close" data-close aria-label="Close fixture details">×</button>' : ""}</header>`];
        const data = [];
        if (entry.shape?.length) data.push(list(entry.shape, "n4c-fx-shape"));
        if (entry.data?.length) data.push(`<ul>${entry.data.map(item => `<li>${escape(item)}</li>`).join("")}</ul>`);
        if (data.length) parts.push(`<section><h4>Data</h4>${data.join("")}</section>`);
        if (entry.params?.length) {
            const more = entry.more_params ? `<p class="n4c-fx-more">${entry.more_params} more in “Declared fixture parameters”.</p>` : "";
            parts.push(`<section><h4>Parameters</h4>${list(entry.params, "n4c-fx-params")}${more}</section>`);
        }
        if (entry.purpose?.length) {
            parts.push(`<section><h4>Purpose</h4><ul>${entry.purpose.map(item => `<li>${escape(item)}</li>`).join("")}</ul></section>`);
        }
        parts.push(`<footer><div><span>ID</span><code>${escape(id)}</code><button type="button" data-copy="${escape(id)}">Copy</button></div>`
            + `<div><span>Digest</span><code title="${escape(sha)}">${escape((sha || "").slice(0, 12))}…</code>`
            + `<button type="button" data-copy="${escape(sha)}">Copy</button></div><span class="n4c-sr" role="status" aria-live="polite" data-status></span></footer>`);
        return parts.join("");
    }
    function place(anchor) {
        const node = element();
        if (matchMedia("(max-width: 600px)").matches) {
            node.style.left = node.style.top = "";
            return;
        }
        const bounds = anchor.getBoundingClientRect();
        const margin = 8;
        node.style.left = `${Math.max(margin, Math.min(bounds.left, innerWidth - node.offsetWidth - margin))}px`;
        const below = bounds.bottom + 6;
        const top = below + node.offsetHeight < innerHeight - margin ? below : bounds.top - node.offsetHeight - 6;
        node.style.top = `${Math.max(margin, top)}px`;
    }
    function open(anchor, pin) {
        const id = anchor.dataset.fixtureId;
        const sha = anchor.dataset.fixtureSha;
        const entry = entryOf(id, sha);
        if (!entry) return;
        clearTimeout(openTimer);
        clearTimeout(closeTimer);
        if (active && active !== anchor) release(active);
        const node = element();
        pinned = pin;
        active = anchor;
        node.innerHTML = content(entry, id, sha);
        node.setAttribute("role", pin ? "dialog" : "tooltip");
        node.setAttribute("aria-label", pin ? `Fixture details: ${entry.name}` : "");
        if (!pin) node.removeAttribute("aria-label");
        node.hidden = false;
        node.classList.toggle("is-pinned", pin);
        anchor.setAttribute("aria-describedby", node.id);
        if (anchor.classList.contains("n4c-fx-info")) anchor.setAttribute("aria-expanded", "true");
        place(anchor);
    }
    function release(anchor) {
        anchor.removeAttribute("aria-describedby");
        if (anchor.classList.contains("n4c-fx-info")) anchor.setAttribute("aria-expanded", "false");
    }
    function close(restoreFocus) {
        clearTimeout(openTimer);
        clearTimeout(closeTimer);
        if (!pop || pop.hidden) return;
        const anchor = active;
        pop.hidden = true;
        pinned = false;
        active = undefined;
        if (anchor) {
            release(anchor);
            if (restoreFocus && anchor.isConnected) anchor.focus({ preventScroll: true });
        }
    }
    function scheduleClose() {
        clearTimeout(closeTimer);
        closeTimer = setTimeout(() => close(false), DELAYS.leave);
    }
    function scheduleOpen(anchor, delay) {
        clearTimeout(openTimer);
        const ticket = ++sequence;
        openTimer = setTimeout(() => { if (ticket === sequence) open(anchor, false); }, delay);
    }
    async function copyText(button) {
        const value = button.dataset.copy;
        let done = false;
        try {
            await navigator.clipboard.writeText(value);
            done = true;
        } catch {
            const area = document.createElement("textarea");
            area.value = value;
            area.style.position = "fixed";
            area.style.opacity = "0";
            document.body.append(area);
            area.select();
            try { done = document.execCommand("copy"); } catch { done = false; }
            area.remove();
        }
        const status = pop.querySelector("[data-status]");
        if (status) status.textContent = done ? "Copied" : "Copy is not available in this browser";
        button.textContent = done ? "Copied" : "Copy";
        setTimeout(() => { if (button.isConnected) button.textContent = "Copy"; }, 1400);
    }

    const triggerOf = target => target.closest?.("[data-fixture-id]");
    document.addEventListener("pointerover", event => {
        if (event.pointerType === "touch") return;
        const anchor = triggerOf(event.target);
        if (!anchor || !entryOf(anchor.dataset.fixtureId, anchor.dataset.fixtureSha)) return;
        clearTimeout(closeTimer);
        if (pinned || active === anchor) return;
        scheduleOpen(anchor, DELAYS.hover);
    });
    document.addEventListener("pointerout", event => {
        if (event.pointerType === "touch") return;
        const anchor = triggerOf(event.target);
        if (!anchor || anchor.contains(event.relatedTarget)) return;
        sequence++;
        clearTimeout(openTimer);
        if (!pinned && active === anchor) scheduleClose();
    });
    document.addEventListener("focusin", event => {
        const anchor = triggerOf(event.target);
        // Pointer-initiated focus (a click on a filter) must not open a tooltip; keyboard focus may.
        if (!anchor || pinned || !anchor.matches(":focus-visible")) return;
        scheduleOpen(anchor, DELAYS.focus);
    });
    document.addEventListener("focusout", event => {
        const anchor = triggerOf(event.target);
        if (!anchor) return;
        sequence++;
        clearTimeout(openTimer);
        if (!pinned && active === anchor) scheduleClose();
    });
    document.addEventListener("click", event => {
        const info = event.target.closest?.(".n4c-fx-info");
        if (info) {
            event.preventDefault();
            if (pinned && active === info) close(false);
            else open(info, true);
            return;
        }
        // A click on a capsule or anywhere else dismisses a pinned popover and keeps its normal action.
        if (pinned && pop && !pop.contains(event.target)) close(false);
    });
    document.addEventListener("keydown", event => {
        if (event.key === "Escape" && pop && !pop.hidden) close(true);
    });
    addEventListener("scroll", event => {
        if (!active || !pop || pop.hidden || pop.contains(event.target)) return;
        if (pinned) place(active);
        else close(false);
    }, { passive: true, capture: true });
    addEventListener("resize", () => { if (active && pinned) place(active); else close(false); });

    window.n4cFixtures = { register, entryOf, nameOf, capsule, inline, infoButton, delays: DELAYS, close: () => close(false) };
})();
