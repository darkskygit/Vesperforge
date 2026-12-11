import { HeroReadout, ModelStrip } from "./Highlights.jsx";

export function Hero() {
  return (
    <>
      <section className="section hero">
        <div className="hero-field" aria-hidden="true"></div>
        <div className="wrap hero-in">
          <div className="hero-copy">
            <p className="eyebrow">Native inference for Apple silicon</p>
            <h1 className="display">
              <span className="display-strong">Frontier models at full speed,</span>
              <span className="display-soft">on the Mac on your desk.</span>
            </h1>
            <p className="lead hero-lead">Vesperforge runs million-token language models, image generation and upscaling natively, in Rust and Metal. One brew install, no Python, and an OpenAI-compatible server for your tools.</p>
            <div className="actions">
              <a href="#quickstart" className="btn btn-primary">
                Get started
                <svg viewBox="0 0 24 24" className="icon" aria-hidden="true"><path d="M5 12h14M12 5l7 7-7 7" /></svg>
              </a>
              <a href="https://github.com/darkskygit/Vesperforge" className="btn btn-quiet">View the source</a>
            </div>
            <ul className="facts" aria-label="At a glance">
              <li>AGPL-3.0-only</li>
              <li>macOS 26.2+ on Apple silicon</li>
              <li>OpenAI-compatible API</li>
            </ul>
          </div>
          <aside className="readout" aria-label="Lead measurement">
            <HeroReadout />
          </aside>
        </div>
      </section>
      <section className="section strip" aria-label="Runs these models">
        <div className="wrap strip-in">
          <span className="eyebrow strip-label">Runs</span>
          <ModelStrip />
        </div>
      </section>
    </>
  );
}
