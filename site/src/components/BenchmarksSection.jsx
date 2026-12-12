import { Benchmarks, BenchNote } from "./Benchmarks.jsx";
import { FullTable } from "./FullTable.jsx";

export function BenchmarksSection() {
  return (
    <section id="benchmarks" className="section">
      <div className="wrap section-in">
        <div className="section-head">
          <div className="section-title">
            <p className="eyebrow"><span className="eyebrow-num">01</span>Benchmarks</p>
            <h2 className="headline">Measured on the same Mac.</h2>
          </div>
          <p className="lead section-lead">Text runs use several prompt sets. See the model notes for prompt methods and sources.</p>
        </div>

        <Benchmarks />
        <div className="fine bench-note"><BenchNote /></div>

        <details className="all-results">
          <summary>
            <span>All measurements, text and image</span>
            <svg viewBox="0 0 24 24" className="icon summary-icon" aria-hidden="true"><path d="m6 9 6 6 6-6" /></svg>
          </summary>
          <FullTable />
        </details>
      </div>
    </section>
  );
}
