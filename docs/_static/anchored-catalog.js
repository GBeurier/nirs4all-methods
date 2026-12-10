(() => {
    const filter = document.querySelector("#anchored-catalog-search");
    const status = document.querySelector("#anchored-catalog-count");
    const cards = [...document.querySelectorAll("#method-comparison [data-algo]")];
    filter.addEventListener("input", () => {
        const terms = filter.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
        let count = 0;
        for (const card of cards) {
            const text = `${card.dataset.algo} ${card.textContent}`.toLowerCase();
            card.hidden = !terms.every(term => text.includes(term));
            if (!card.hidden) count += 1;
        }
        status.textContent = `${count} ${count === 1 ? "method" : "methods"}`;
    });
})();
