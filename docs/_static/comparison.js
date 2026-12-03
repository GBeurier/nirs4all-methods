/* Sphinx owns artifact loading, URL state and navigation. The shared UI renders the evidence. */
(async function () {
    const host = document.getElementById("method-comparison");
    const status = document.getElementById("comparison-status");
    const select = document.getElementById("comparison-set");
    const link = document.getElementById("comparison-download");
    let evidence, loadedSet,
        view,
        request = 0;
    function urlParams(url) {
        return url.protocol === "file:" && url.hash ? new URLSearchParams(url.hash.slice(1)) : url.searchParams;
    }
    function selection() {
        const params = urlParams(new URL(location.href));
        const oldLink = location.hash.startsWith("#m/")
            ? location.hash.slice(3)
            : location.hash.slice(1);
        return {
            method: params.get("method") || evidence?.aliases?.[oldLink] || "",
            scenario: params.get("scenario") || "",
            metric: ["delta", "time", "score"].includes(params.get("metric"))
                ? params.get("metric")
                : "delta",
        };
    }
    function change(params, push = false) {
        const url = new URL(location.href);
        const search = urlParams(url);
        for (const [k, v] of Object.entries(params)) {
            if (v) search.set(k, v);
            else search.delete(k);
        }
        if (url.protocol === "file:") {
            url.hash = search.toString();
            url.search = "";
        }
        if (url.href !== location.href) history[push ? "pushState" : "replaceState"](null, "", url);
    }
    function onSelect(next) {
        change(next, Boolean(next.method) && next.method !== selection().method);
        view.update({ methods: evidence.methods, selection: next, onSelect });
    }
    async function load() {
        const id = ++request;
        const set = select.value;
        status.hidden = false;
        status.textContent = "Loading comparison records…";
        if (view) {
            view.unmount();
            view = undefined;
        }
        try {
            let next = window.N4M_PREVIEW_DATA?.[set];
            if (!next) {
                const response = await fetch(host.dataset.root + "comparison-" + set + ".json");
                if (!response.ok)
                    throw new Error(`Evidence request returned HTTP ${response.status}`);
                next = await response.json();
            }
            if (id !== request) return;
            evidence = next;
            loadedSet = set;
            view = Nirs4allUIBrowser.mountMethodComparison(host, {
                methods: evidence.methods,
                selection: selection(),
                initialQuery: urlParams(new URL(location.href)).get("search") || "",
                onSelect,
            });
            document.getElementById("comparison-caption").textContent = evidence.caption;
            link.closest("details").hidden = !evidence.source;
            if (link.href.startsWith("blob:")) URL.revokeObjectURL(link.href);
            if (evidence.source) {
                link.href = window.N4M_PREVIEW_RAW
                    ? URL.createObjectURL(
                          new Blob([JSON.stringify(window.N4M_PREVIEW_RAW[set])], {
                              type: "application/json",
                          }),
                      )
                    : host.dataset.root + evidence.source;
                link.download = evidence.source;
            } else {
                link.removeAttribute("href");
                link.removeAttribute("download");
            }
            const companions = document.getElementById("comparison-companions");
            for (const previous of companions.querySelectorAll("a")) {
                if (previous.href.startsWith("blob:")) URL.revokeObjectURL(previous.href);
            }
            companions.replaceChildren();
            for (const source of evidence.sources || []) {
                const a = document.createElement("a");
                a.textContent = source.name + " ↓";
                a.download = source.path;
                a.href = window.N4M_PREVIEW_RAW
                    ? URL.createObjectURL(
                          new Blob([JSON.stringify(window.N4M_PREVIEW_RAW[source.path])], {
                              type: "application/json",
                          }),
                      )
                    : host.dataset.root + source.path;
                companions.append(a);
            }
            status.hidden = true;
        } catch (error) {
            if (id !== request) return;
            status.textContent = `Cannot open comparison data. ${error.message}`;
            status.setAttribute("role", "alert");
        }
    }
    function fromUrl() {
        const set = urlParams(new URL(location.href)).get("evidence");
        select.value = Array.from(select.options).some((o) => o.value === set)
            ? set
            : select.options[0].value;
        if (view && loadedSet === select.value) {
            view.update({ methods: evidence.methods, selection: selection(), onSelect });
        } else {
            load();
        }
    }
    select.addEventListener("change", () => {
        change({ evidence: select.value, scenario: "" }, true);
        load();
    });
    window.addEventListener("popstate", fromUrl);
    fromUrl();
})();
