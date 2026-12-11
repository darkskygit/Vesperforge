import { useEffect, useLayoutEffect, useState } from "react";
import { ChoiceButton } from "./ChoiceButton.jsx";

const KEY = "vesperforge-theme";
const SYSTEM = "(prefers-color-scheme: light)";
const CHOICES = ["dark", "light", "system"];
const TITLES = ["Dark", "Light", "System"];
const ICONS = [
  <path key="moon" d="M20.985 12.486a9 9 0 1 1-9.473-9.472c.405-.022.617.46.402.803a6 6 0 0 0 8.268 8.268c.344-.215.825-.004.803.401" />,
  <g key="sun"><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" /></g>,
  <g key="screen"><rect width="20" height="14" x="2" y="3" rx="2" /><path d="M8 21h8M12 17v4" /></g>,
];

function applyTheme(choice, systemLight) {
  const light = choice === "light" || (choice === "system" && systemLight);
  const root = document.documentElement;
  root.dataset.theme = light ? "light" : "dark";
  root.dataset.themeChoice = choice;
  document.querySelector('meta[name="theme-color"]').content = light ? "#f9fafb" : "#0b0c0e";
}

export function useTheme() {
  const [choice, setChoice] = useState("dark");

  useLayoutEffect(() => {
    const saved = document.documentElement.dataset.themeChoice ?? "dark";
    applyTheme(saved, matchMedia(SYSTEM).matches);
    setChoice(saved);
  }, []);

  useEffect(() => {
    const query = matchMedia(SYSTEM);
    const update = () => {
      if (document.documentElement.dataset.themeChoice === "system") applyTheme("system", query.matches);
    };
    query.addEventListener("change", update);
    let second;
    const first = requestAnimationFrame(() => {
      second = requestAnimationFrame(() => { document.documentElement.dataset.ready = ""; });
    });
    return () => {
      query.removeEventListener("change", update);
      cancelAnimationFrame(first);
      cancelAnimationFrame(second);
    };
  }, []);

  function select(index) {
    const next = CHOICES[index];
    try {
      localStorage.setItem(KEY, next);
    } catch {}
    applyTheme(next, matchMedia(SYSTEM).matches);
    setChoice(next);
  }

  return { selected: CHOICES.indexOf(choice), select };
}

export function ThemeSwitch({ theme, location }) {
  return (
    <div role="radiogroup" aria-label="Theme" className={`theme-switch theme-switch-${location}`}>
      {CHOICES.map((choice, index) => (
        <ChoiceButton key={choice} index={index} count={CHOICES.length} selected={theme.selected} onSelect={theme.select}
          aria-label={`${TITLES[index]} theme`} title={TITLES[index]} data-theme-choice={choice} homeEnd={false}>
          <svg viewBox="0 0 24 24" className="icon" aria-hidden="true">{ICONS[index]}</svg>
        </ChoiceButton>
      ))}
    </div>
  );
}
