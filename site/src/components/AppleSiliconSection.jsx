import { MemoryMap } from "./Highlights.jsx";

export function AppleSiliconSection() {
  return (
    <section id="apple-silicon" className="section">
      <div className="wrap section-in">
        <div className="section-head">
          <div className="section-title">
            <p className="eyebrow"><span className="eyebrow-num">03</span>Built for Apple silicon</p>
            <h2 className="headline">Made for unified memory.</h2>
          </div>
          <p className="lead section-lead">On Apple silicon the GPU works in the same memory as the CPU. Vesperforge is built around it: one copy of the weights serves every session, and a million-token context fits on a desk instead of a rack of GPUs.</p>
        </div>

        <dl className="stats">
          <div className="stat"><dt className="stat-label">Context per session</dt><dd className="stat-num">1M<span className="stat-unit">tokens</span></dd><dd className="stat-body">The full window the model was trained for, not a trimmed one.</dd></div>
          <div className="stat"><dt className="stat-label">Sessions at once</dt><dd className="stat-num">4</dd><dd className="stat-body">Tested at four concurrent 1M sessions sharing one copy of the weights, each with its own context.</dd></div>
          <div className="stat"><dt className="stat-label">Unified memory</dt><dd className="stat-num">64<span className="stat-range">to</span>512<span className="stat-unit">GB</span></dd><dd className="stat-body">From a MacBook Pro to a Mac Studio. Quiet, on your desk.</dd></div>
        </dl>

        <figure className="panel memory-map">
          <figcaption className="map-head">
            <h3 className="title">Four 1M-token sessions, one Mac</h3>
            <p className="body">Peak memory of each runtime, drawn against the machine's 256 GB.</p>
          </figcaption>
          <MemoryMap />
        </figure>

        <ul className="reasons" aria-label="Why Vesperforge stays fast at full context">
          <li className="reason">
            <h3 className="title">Shared weights, batched speculative verify</h3>
            <p className="body">Active sessions read each weight once per step and verify two-token speculative drafts together in one pass, instead of queuing requests or turning off speculative decoding under load.</p>
          </li>
          <li className="reason">
            <h3 className="title">Zero-mirror 1M attention</h3>
            <p className="body">Fused Metal kernels score sparse attention directly on BF16 blocks and keep linear-attention state in GPU registers, cutting the extra index copies that push other servers past the 218 GiB guard on a 256 GB Mac.</p>
          </li>
          <li className="reason">
            <h3 className="title">Interleaved ragged prefill</h3>
            <p className="body">Prompts of different lengths pack without padding and interleave chunk by chunk with active generation in the continuous-batch server, so a million-token prompt never stalls running streams.</p>
          </li>
        </ul>
      </div>
    </section>
  );
}
