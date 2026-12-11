export function WhySection() {
  return (
    <section id="why" className="section">
      <div className="wrap section-in">
        <div className="section-head">
          <div className="section-title">
            <p className="eyebrow"><span className="eyebrow-num">02</span>Why Vesperforge</p>
            <h2 className="headline">Native binary. No Python.</h2>
          </div>
          <p className="lead section-lead">One brew install puts native Apple silicon binaries on your PATH. No interpreter, no Conda environment and no wheels to match to your macOS version.</p>
        </div>

        <div className="why-grid">
          <div className="panel serve">
            <div className="serve-head">
              <span className="mono-label">vesperforge-serve</span>
              <h3 className="title">A production server that speaks the OpenAI API.</h3>
              <p className="body">Point your SDK, agent or editor at it. Streams, tools and structured output work as they do in the cloud, on your machine.</p>
            </div>
            <dl className="spec-list">
              <div className="spec-row"><dt>Responses API</dt><dd><code className="inline">POST /v1/responses</code></dd></div>
              <div className="spec-row"><dt>Chat Completions</dt><dd><code className="inline">POST /v1/chat/completions</code></dd></div>
              <div className="spec-row"><dt>Live streaming</dt><dd>HTTP with SSE, or WebSocket</dd></div>
              <div className="spec-row"><dt>Structured output</dt><dd>Constrained to your JSON Schema</dd></div>
              <div className="spec-row"><dt>Tool calls</dt><dd>Parallel, streamed as they form</dd></div>
              <div className="spec-row"><dt>Context cache</dt><dd>Multi-turn, kept on disk</dd></div>
              <div className="spec-row"><dt>Images</dt><dd>Generate and upscale, same server</dd></div>
            </dl>
          </div>

          <ul className="points">
            <li className="point">
              <h3 className="title">Nothing to install around it</h3>
              <p className="body">No Python, no virtual environments, no dependency drift. Self-contained native binaries with bundled Metal libraries are the whole runtime.</p>
            </li>
            <li className="point">
              <h3 className="title">Verified precision</h3>
              <p className="body">Bit-exact fused kernels by default, with a small set of verified fast paths documented in the benchmark guide. Pass <code className="inline">--precision exact</code> to lock canonical reference arithmetic everywhere.</p>
            </li>
            <li className="point">
              <h3 className="title">Open source</h3>
              <p className="body">Licensed AGPL-3.0-only. Read it, change it and run it on your own hardware.</p>
              <a href="https://github.com/darkskygit/Vesperforge" className="text-link">darkskygit/Vesperforge</a>
            </li>
          </ul>
        </div>
      </div>
    </section>
  );
}
