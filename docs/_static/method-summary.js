(async () => {
    const tables = Array.from(document.querySelectorAll("[data-comparison-summary]"));
    if (!tables.length) return;
    const root = new URL("../_static/", document.baseURI);
    try {
        if (!window.Nirs4allUIBrowser) {
            await new Promise((resolve, reject) => {
                const script = document.createElement("script");
                script.src = new URL("comparison-ui/nirs4all-ui-browser.iife.js", root);
                script.onload = resolve;
                script.onerror = reject;
                document.head.append(script);
            });
        }
        for (const table of tables) {
            const method = JSON.parse(table.querySelector('script[type="application/json"]').textContent);
            window.Nirs4allUIBrowser.mountComparisonSummary(table, { method });
        }
    } catch (error) {
        // The build provides the same unfiltered table as a static fallback.
        console.warn("Could not load comparison filters", error);
    }
})();
