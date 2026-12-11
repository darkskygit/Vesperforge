import { BrandMark } from "./Brand.jsx";
import { ThemeSwitch } from "./ThemeSwitch.jsx";

export function Footer({ theme }) {
  return (
    <footer className="footer">
      <div className="wrap footer-in">
        <span className="footer-brand">
          <BrandMark small />
          <span>Vesperforge</span>
          <span className="footer-license">AGPL-3.0-only</span>
        </span>
        <div className="footer-end">
          <nav aria-label="Footer" className="footer-nav">
            <a href="https://github.com/darkskygit/Vesperforge">GitHub</a>
            <a href="https://github.com/darkskygit/Vesperforge/blob/main/docs/benchmarks.md">Benchmarks</a>
            <a href="https://github.com/darkskygit/Vesperforge/tree/main/docs">Docs</a>
            <a href="https://github.com/darkskygit/Vesperforge/blob/main/THIRD_PARTY.md">Credits</a>
            <a href="https://github.com/darkskygit/Vesperforge/blob/main/LICENSE">License</a>
          </nav>
          <ThemeSwitch theme={theme} location="foot" />
        </div>
      </div>
    </footer>
  );
}
