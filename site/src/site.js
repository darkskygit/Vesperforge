// The page's behavior: the theme switch, the benchmark tabs, copying commands, and the section the
// bar marks as current. Nothing here animates the first paint: transitions are gated on data-ready,
// set one frame after load.

const root = document.documentElement;
const KEY = "vesperforge-theme";
const lightQuery = matchMedia("(prefers-color-scheme: light)");

/* ---------------------------------------------------------------- theme */

function applyTheme(choice) {
  const light = choice === "light" || (choice === "system" && lightQuery.matches);
  root.dataset.theme = light ? "light" : "dark";
  root.dataset.themeChoice = choice;
  document.querySelector('meta[name="theme-color"]')?.setAttribute("content", light ? "#f9fafb" : "#0b0c0e");
  for (const b of document.querySelectorAll("[data-theme-choice]")) {
    if (b === root) continue;
    b.setAttribute("aria-checked", String(b.dataset.themeChoice === choice));
    b.tabIndex = b.dataset.themeChoice === choice ? 0 : -1;
  }
}

applyTheme(root.dataset.themeChoice || "dark");

for (const group of document.querySelectorAll('[role="radiogroup"]')) {
  const radios = [...group.querySelectorAll('[role="radio"]')];
  const choose = (b) => {
    const choice = b.dataset.themeChoice;
    try {
      localStorage.setItem(KEY, choice);
    } catch {}
    applyTheme(choice);
  };
  group.addEventListener("click", (e) => {
    const b = e.target.closest('[role="radio"]');
    if (b) choose(b);
  });
  group.addEventListener("keydown", (e) => {
    const i = radios.indexOf(document.activeElement);
    if (i < 0) return;
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const next = radios[(i + step + radios.length) % radios.length];
    choose(next);
    next.focus();
  });
}

lightQuery.addEventListener("change", () => {
  if (root.dataset.themeChoice === "system") applyTheme("system");
});

/* ---------------------------------------------------------------- tabs */

for (const box of document.querySelectorAll("[data-tabs]")) {
  const tabs = [...box.querySelectorAll('[role="tab"]')];
  const select = (tab, focus) => {
    for (const t of tabs) {
      const on = t === tab;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
    }
    if (focus) tab.focus();
    tab.scrollIntoView({ block: "nearest", inline: "nearest" });
  };
  box.addEventListener("click", (e) => {
    const t = e.target.closest('[role="tab"]');
    if (t) select(t, false);
  });
  box.addEventListener("keydown", (e) => {
    const i = tabs.indexOf(document.activeElement);
    if (i < 0) return;
    const to = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    select(tabs[(to + tabs.length) % tabs.length], true);
  });
}

/* ---------------------------------------------------------------- copy */

for (const btn of document.querySelectorAll("[data-copy]")) {
  let timer;
  btn.addEventListener("click", async () => {
    const code = document.getElementById(btn.dataset.copy);
    try {
      await navigator.clipboard.writeText(code.textContent);
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const sel = getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      return;
    }
    btn.dataset.copied = "true";
    clearTimeout(timer);
    timer = setTimeout(() => delete btn.dataset.copied, 1600);
  });
}

/* ---------------------------------------------------------------- current section */

const links = new Map([...document.querySelectorAll("[data-nav]")].map((a) => [a.dataset.nav, a]));
if (links.size && "IntersectionObserver" in window) {
  const seen = new Map();
  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) seen.set(e.target.id, e.isIntersecting);
      const current = [...links.keys()].find((id) => seen.get(id));
      for (const [id, a] of links) {
        if (id === current) a.dataset.active = "true";
        else delete a.dataset.active;
      }
    },
    { rootMargin: "-45% 0px -50% 0px" },
  );
  for (const id of links.keys()) {
    const el = document.getElementById(id);
    if (el) io.observe(el);
  }
}

/* ---------------------------------------------------------------- after the first paint */

requestAnimationFrame(() => requestAnimationFrame(() => (root.dataset.ready = "")));
