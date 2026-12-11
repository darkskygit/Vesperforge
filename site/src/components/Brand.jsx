import { markPath } from "../brand.js";

export function BrandMark({ small = false }) {
  return <svg viewBox="0 0 32 32" className={small ? "brand-mark brand-mark-sm" : "brand-mark"} aria-hidden="true"><path d={markPath()} /></svg>;
}

export function BrandLink() {
  return (
    <a href="/" className="brand" aria-label="Vesperforge, home">
      <BrandMark />
      <span className="brand-name">Vesperforge</span>
    </a>
  );
}
