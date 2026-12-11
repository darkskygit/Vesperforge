import { useEffect, useRef, useState } from "react";

export function CodeBlock({ id, label, gutter, command }) {
  const [copied, setCopied] = useState(false);
  const code = useRef(null);
  const timer = useRef();
  useEffect(() => () => clearTimeout(timer.current), []);

  async function copy() {
    try {
      await navigator.clipboard.writeText(command);
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code.current);
      const selection = getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      return;
    }
    setCopied(true);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setCopied(false), 1600);
  }

  return (
    <div className="code">
      <div className="code-bar">
        <span className="code-label">Terminal</span>
        <button type="button" className="copy" data-copy={id} data-copied={copied ? "true" : undefined} aria-label={label} onClick={copy}>
          <svg viewBox="0 0 24 24" className="icon copy-icon" aria-hidden="true"><rect width="13" height="13" x="9" y="9" rx="2" /><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" /></svg>
          <svg viewBox="0 0 24 24" className="icon done-icon" aria-hidden="true"><path d="M20 6 9 17l-5-5" /></svg>
          <span className="copy-label">Copy</span><span className="done-label">Copied</span>
        </button>
      </div>
      <div className="code-scroll"><pre className="code-gutter" aria-hidden="true">{gutter}</pre><pre className="code-pre"><code id={id} ref={code}>{command}</code></pre></div>
    </div>
  );
}
