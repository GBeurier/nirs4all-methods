// All examples remain readable when scripting or local storage is unavailable.
(() => {
  const frame = document.querySelector(".method-examples");
  if (!frame) return;
  const list = frame.querySelector('[role="tablist"]');
  const tabs = Array.from(list.querySelectorAll('[role="tab"]'));
  const panels = tabs.map(tab => document.getElementById(tab.getAttribute("aria-controls")));
  const preference = "methods.exampleLanguage";

  function select(index, remember = false) {
    tabs.forEach((tab, i) => {
      tab.setAttribute("aria-selected", String(i === index));
      tab.tabIndex = i === index ? 0 : -1;
      panels[i].hidden = i !== index;
    });
    if (remember) {
      tabs[index].focus();
      try { localStorage.setItem(preference, tabs[index].id); } catch {}
    }
  }

  function showLinkedExample() {
    const index = panels.findIndex(panel => "#" + panel.id === location.hash);
    if (index < 0) return false;
    select(index);
    frame.scrollIntoView({block: "start"});
    return true;
  }

  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => select(i, true));
    tab.addEventListener("keydown", event => {
      const keys = {ArrowLeft: (i + tabs.length - 1) % tabs.length,
                    ArrowRight: (i + 1) % tabs.length, Home: 0, End: tabs.length - 1};
      if (!Object.hasOwn(keys, event.key)) return;
      event.preventDefault();
      select(keys[event.key], true);
    });
  });
  list.hidden = false;
  window.addEventListener("hashchange", showLinkedExample);
  if (!showLinkedExample()) {
    let saved;
    try { saved = localStorage.getItem(preference); } catch {}
    select(Math.max(0, tabs.findIndex(tab => tab.id === saved)));
  }

  for (const panel of panels) {
    const copy = panel.querySelector(".copy-example");
    const code = panel.querySelector("code");
    copy.hidden = false;
    copy.setAttribute("aria-live", "polite");
    let timer;
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(code.textContent);
        copy.textContent = "Copied";
      } catch {
        window.getSelection().selectAllChildren(code);
        copy.textContent = "Selected for copying";
      }
      clearTimeout(timer);
      timer = setTimeout(() => { copy.textContent = "Copy code"; }, 2500);
    });
  }
})();
