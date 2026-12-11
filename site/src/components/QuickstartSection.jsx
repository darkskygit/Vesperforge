import quickstartCommands from "../data/quickstart.json" with { type: "json" };
import { CodeBlock } from "./CodeBlock.jsx";

export function QuickstartSection() {
  return (
    <section id="quickstart" className="section">
      <div className="wrap section-in">
        <div className="section-head">
          <div className="section-title">
            <p className="eyebrow"><span className="eyebrow-num">05</span>Quickstart</p>
            <h2 className="headline">Install with Homebrew. Run from the shell or over HTTP.</h2>
          </div>
          <p className="lead section-lead">Homebrew installs prebuilt native binaries for Apple silicon (macOS 26.2+). No Rust toolchain, no compiling, nothing else to set up.</p>
        </div>

        <ol className="steps">
          <li className="step">
            <div className="step-text">
              <span className="step-num">01</span>
              <h3 className="title">Install</h3>
              <p className="body">Puts <code className="inline">vesperforge</code>, <code className="inline">vesperforge-image</code>, <code className="inline">vesperforge-upscale</code> and <code className="inline">vesperforge-serve</code> on your PATH.</p>
            </div>
            <CodeBlock id="cmd-install" label="Copy the install commands" gutter={"$\n$"} command={quickstartCommands["cmd-install"]} />
          </li>
          <li className="step">
            <div className="step-text">
              <span className="step-num">02</span>
              <h3 className="title">Ask a model</h3>
              <p className="body">Point <code className="inline">--model</code> at a checkpoint folder or a <code className="inline">.gguf</code> file. Add <code className="inline">--image</code> with SafeTensors checkpoints to attach pictures.</p>
            </div>
            <CodeBlock id="cmd-run" label="Copy the run command" gutter={"$\n"} command={quickstartCommands["cmd-prompt"]} />
          </li>
          <li className="step">
            <div className="step-text">
              <span className="step-num">03</span>
              <h3 className="title">Start the server</h3>
              <p className="body">Listens on <code className="inline">127.0.0.1:8080</code> with the models set in its config. The example config sizes lanes for Qwen4-35B-A3B. See the <a href="https://github.com/darkskygit/Vesperforge/blob/main/docs/operations.md" className="text-link">operations guide</a>.</p>
            </div>
            <CodeBlock id="cmd-serve" label="Copy the server command" gutter={"$\n\n$"} command={quickstartCommands["cmd-serve"]} />
          </li>
          <li className="step">
            <div className="step-text">
              <span className="step-num">04</span>
              <h3 className="title">Call it</h3>
              <p className="body">Or use any OpenAI client with its base URL set to <code className="inline">http://127.0.0.1:8080/v1</code>.</p>
            </div>
            <CodeBlock id="cmd-call" label="Copy the request" gutter={"$\n\n"} command={quickstartCommands["cmd-image"]} />
          </li>
        </ol>

        <div className="closing">
          <p className="closing-text">Read the source, file an issue, or send a change.</p>
          <div className="actions">
            <a href="https://github.com/darkskygit/Vesperforge" className="btn btn-primary">
              Open on GitHub
              <svg viewBox="0 0 24 24" className="icon" aria-hidden="true"><path d="M7 17 17 7M7 7h10v10" /></svg>
            </a>
            <a href="https://github.com/darkskygit/Vesperforge/tree/main/docs" className="btn btn-quiet">Read the docs</a>
          </div>
        </div>
      </div>
    </section>
  );
}
