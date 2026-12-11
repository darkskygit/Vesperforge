import { ModelList } from "./Highlights.jsx";

export function ModelsSection() {
  return (
    <section id="models" className="section">
      <div className="wrap section-in">
        <div className="section-head">
          <div className="section-title">
            <p className="eyebrow"><span className="eyebrow-num">04</span>Models</p>
            <h2 className="headline">Open models, ready to run.</h2>
          </div>
          <p className="lead section-lead">Language models load SafeTensors and GGUF checkpoints directly. Image models load official SafeTensors checkpoints (with LoRA where supported), and upscalers load standard Real-ESRGAN and Real-CUGAN weights.</p>
        </div>
        <div className="models">
          <ModelList />
        </div>
        <p className="fine models-note">Fused Metal kernels accelerate common 4-bit to 8-bit layouts automatically, and other supported layouts fall back to Apple MLX operators. Use <code className="inline">--quant-cache</code> to reuse converted shards across runs. Some official upstream snapshots require specific tensor layouts or key formats. See the <a href="https://github.com/darkskygit/Vesperforge#supported-models" className="text-link">repository README</a> for format rules and exceptions.</p>
      </div>
    </section>
  );
}
