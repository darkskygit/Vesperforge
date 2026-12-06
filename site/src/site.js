// The page's behavior: the theme switch, the hardware switcher, the benchmark tabs and context
// charts, copying commands, and the section the bar marks as current. Nothing here animates the
// first paint: transitions are gated on data-ready, set one frame after load.

import { machines } from "./data/benchmarks.js";
import { defaultAt, readout, stopAt } from "./scaling.js";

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

for (const group of document.querySelectorAll('[role="radiogroup"].theme-switch')) {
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
  const tabs = [...box.querySelectorAll(':scope > .tabs > [role="tab"]')];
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
    if (t && tabs.includes(t)) select(t, false);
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

/* ---------------------------------------------------------------- radio groups */

/**
 * A radio group with a roving tab stop: click or arrow keys pick, `pick(button)` is told. Returns
 * a setter that checks a button without telling (to follow a pick made elsewhere).
 */
function radios(group, pick) {
  const all = [...group.querySelectorAll('[role="radio"]')];
  const check = (b) => {
    for (const r of all) {
      r.setAttribute("aria-checked", String(r === b));
      r.tabIndex = r === b ? 0 : -1;
    }
  };
  group.addEventListener("click", (e) => {
    const b = e.target.closest('[role="radio"]');
    if (!b) return;
    check(b);
    pick(b);
  });
  group.addEventListener("keydown", (e) => {
    const i = all.indexOf(document.activeElement);
    if (i < 0) return;
    const to = { ArrowRight: i + 1, ArrowDown: i + 1, ArrowLeft: i - 1, ArrowUp: i - 1, Home: 0, End: all.length - 1 }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    const b = all[(to + all.length) % all.length];
    check(b);
    b.focus();
    pick(b);
  });
  return (i) => check(all[i]);
}

/* ---------------------------------------------------------------- hardware switcher */

for (const sw of document.querySelectorAll("[data-hw-switch]")) {
  const host = sw.closest(".bench");
  if (!host) continue;
  const panels = [...host.querySelectorAll(":scope > [data-hw-panel]")];
  radios(sw, (b) => {
    const want = b.dataset.hw;
    for (const p of panels) p.hidden = p.dataset.hwPanel !== want;
  });
}

/* ---------------------------------------------------------------- context charts */

// Every chart of a panel follows one metric and one stop. A pointer over a plot shows the stop under
// it until it leaves; a click, a tap or the stop buttons choose one.
for (const box of document.querySelectorAll(".scale[data-model]")) {
  const hw = machines.find((h) => h.id === box.dataset.hw) ?? machines[0];
  const model = hw.models.find((m) => m.id === box.dataset.model);
  if (!model?.scaling) continue;
  const n = model.scaling.stops.length;
  const outs = [...box.querySelectorAll("[data-readout]")];
  const marks = [...box.querySelectorAll(".scale-cursor, .scale-ring, .scale-x .tick")];
  let metric = box.dataset.show;
  let chosen = defaultAt(model.scaling);
  let shown = chosen;

  const show = (i, force) => {
    if (i === shown && !force) return;
    shown = i;
    box.dataset.show = metric;
    for (const el of marks) el.classList.toggle("is-at", Number(el.dataset.i) === i);
    for (const o of outs) o.innerHTML = readout(model, o.dataset.readout, metric, i, hw);
  };

  radios(box.querySelector("[data-scale-metric]"), (b) => {
    metric = b.dataset.metric;
    show(shown, true);
  });
  const checkStop = radios(box.querySelector("[data-scale-stop]"), (b) => {
    chosen = Number(b.dataset.i);
    show(chosen);
  });

  for (const canvas of box.querySelectorAll("[data-scrub]")) {
    const under = (e) => {
      const r = canvas.getBoundingClientRect();
      return stopAt((e.clientX - r.left) / r.width, n);
    };
    canvas.addEventListener("pointermove", (e) => {
      if (e.pointerType === "mouse") show(under(e));
    });
    canvas.addEventListener("pointerleave", () => show(chosen));
    canvas.addEventListener("click", (e) => {
      chosen = under(e);
      checkStop(chosen);
      show(chosen);
    });
  }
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
