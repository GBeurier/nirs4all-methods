(() => {
    const legacy = document.querySelector('[data-legacy-comparison]');
    const query = new URLSearchParams(location.search);
    if (legacy && (query.has('method') || query.has('evidence'))) {
        location.replace(legacy.dataset.legacyComparison + location.search + location.hash);
        return;
    }

    const catalogue = document.querySelector('#catalogue-search');
    if (catalogue) {
        const groups = [...document.querySelectorAll('.catalogue-group')];
        const count = document.querySelector('#catalogue-count');
        function filterMethods() {
            const terms = catalogue.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
            let matches = 0;
            for (const group of groups) {
                let size = 0;
                for (const subgroup of group.querySelectorAll('[data-method-subgroup]')) {
                    let visible = 0;
                    for (const card of subgroup.querySelectorAll('[data-method-card]')) {
                        card.hidden = !terms.every(term => card.textContent.toLowerCase().includes(term));
                        if (!card.hidden) visible++;
                    }
                    subgroup.hidden = !visible;
                    size += visible;
                }
                group.hidden = !size;
                const link = document.querySelector(`.catalogue-jump a[href="#${group.id}"]`);
                link.hidden = !size;
                link.querySelector('small').textContent = size;
                matches += size;
            }
            count.textContent = `${matches} ${matches === 1 ? 'method' : 'methods'}`;
        }
        catalogue.addEventListener('input', filterMethods);
        filterMethods();
    }

    const register = document.querySelector('#register-search');
    if (register) {
        const onlyUnannounced = document.querySelector('#register-unannounced');
        const count = document.querySelector('#register-count');
        const groups = [...document.querySelectorAll('[data-register-group]')];
        function filterEntries() {
            const terms = register.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
            let matches = 0;
            for (const group of groups) {
                let size = 0;
                const method = `${group.id} ${group.querySelector('h2').textContent}`;
                for (const entry of group.querySelectorAll('[data-register-entry]')) {
                    const search = `${method} ${entry.textContent}`.toLowerCase();
                    const selected = !onlyUnannounced.checked || entry.dataset.announced === 'false';
                    entry.hidden = !selected || !terms.every(term => search.includes(term));
                    if (!entry.hidden) size++;
                }
                group.hidden = !size;
                document.querySelector(`.register-jump a[href="#${group.id}"]`).hidden = !size;
                matches += size;
            }
            count.textContent = `${matches} ${matches === 1 ? 'entry' : 'entries'}`;
        }
        function openLinkedEntry() {
            const entry = document.getElementById(location.hash.slice(1));
            if (!(entry instanceof HTMLDetailsElement)) return;
            if (entry.hidden) {
                register.value = '';
                onlyUnannounced.checked = false;
                filterEntries();
            }
            entry.open = true;
            entry.scrollIntoView({ block: 'start' });
        }
        register.addEventListener('input', filterEntries);
        onlyUnannounced.addEventListener('change', filterEntries);
        window.addEventListener('hashchange', openLinkedEntry);
        openLinkedEntry();
    }

    const canvas = document.querySelector('#hero-spectrum');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const left = 73, right = 970, top = 23, bottom = 432;
    const x = t => left + t * (right - left);
    const y = t => bottom - t * (bottom - top);
    ctx.strokeStyle = '#e2e8f0';
    ctx.fillStyle = '#475569';
    ctx.lineWidth = 2;
    ctx.font = '23px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    for (let tick = 0; tick <= 4; tick++) {
        const at = x(tick / 4);
        ctx.beginPath();
        ctx.moveTo(at, top);
        ctx.lineTo(at, bottom);
        ctx.stroke();
        ctx.fillText(String(900 + tick * 400), at, bottom + 36);
    }
    for (let tick = 0; tick < 5; tick++) {
        const at = y(tick / 5);
        ctx.beginPath();
        ctx.moveTo(left, at);
        ctx.lineTo(right, at);
        ctx.stroke();
    }
    ctx.save();
    ctx.translate(27, (top + bottom) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('Absorbance (a.u.)', 0, 0);
    ctx.restore();
    const peak = (t, center, width) => Math.exp(-(((t - center) / width) ** 2));
    const colors = ['#0f766e', '#0d9488', '#0999ab', '#4f46e5', '#16a189', '#5179bd'];
    colors.forEach((color, band) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = band === 0 ? 4 : 2.8;
        ctx.globalAlpha = band === 0 ? 1 : .65;
        ctx.beginPath();
        for (let i = 0; i <= 420; i++) {
            const t = i / 420;
            const value = .11 + band * .046 + .084 * t + .12 * peak(t, .21, .075)
                + (.17 + band * .008) * peak(t, .351, .039) + .11 * peak(t, .443, .061)
                + (.31 + band * .012) * peak(t, .654 + band * .001, .055)
                + .10 * peak(t, .79, .04) + .18 * peak(t, .91, .062)
                + .008 * Math.sin(t * (36 + band) + band);
            if (i === 0) ctx.moveTo(x(t), y(value));
            else ctx.lineTo(x(t), y(value));
        }
        ctx.stroke();
    });
})();
