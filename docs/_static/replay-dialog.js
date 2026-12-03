(() => {
    document.addEventListener("click", event => {
        if (event.defaultPrevented || event.button || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey
            || location.protocol === "file:") return;
        const link = event.target.closest?.("a[href]");
        if (!link) return;
        const url = new URL(link.href);
        if (url.origin !== location.origin || !url.pathname.endsWith("/pipeline-replay.html")) return;
        event.preventDefault();
        url.searchParams.set("embed", "1");
        const dialog = document.createElement("dialog");
        dialog.className = "n4-replay-dialog";
        dialog.setAttribute("aria-label", "n4a replay");
        const header = document.createElement("header");
        const title = document.createElement("h2");
        title.textContent = "n4a replay";
        const close = document.createElement("button");
        close.type = "button";
        close.setAttribute("aria-label", "Close replay");
        close.textContent = "×";
        close.addEventListener("click", () => dialog.close());
        header.append(title, close);
        const frame = document.createElement("iframe");
        frame.title = "Pipeline replay playground";
        frame.src = url;
        frame.addEventListener("load", () => frame.contentDocument?.addEventListener("keydown", key => {
            if (key.key === "Escape" && !key.defaultPrevented) dialog.close();
        }));
        dialog.addEventListener("close", () => {
            dialog.remove();
            link.focus();
        }, { once: true });
        dialog.append(header, frame);
        document.body.append(dialog);
        dialog.showModal();
        close.focus();
    });
})();
