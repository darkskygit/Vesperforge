use std::{
    ffi::OsString,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::Mutex,
    time::{SystemTime, UNIX_EPOCH},
};

use serde_json::{Value, json};
use vesperforge::moss::{
    DEFAULT_MOSS_MAX_BLOCKS, DenoiseOptions, DenoisePrecision, DenoiseRoute, ImagePlan, MossConditioning,
    MossModel, MossRun, MossRunRequest, MossSampler, sgm_uniform_sigmas,
};
use vesperforge::moss_lora::{MossLoraLayer, SafetensorsDType};
use vesperforge::precision::ImagePrecision;

// Tests in this file set process environment variables, so they run one at a time.
static ENV_LOCK: Mutex<()> = Mutex::new(());

struct TempDirGuard {
    dir: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("vf_{prefix}_{pid}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

struct EnvGuard {
    saved: Vec<(&'static str, Option<OsString>)>,
}

impl EnvGuard {
    fn set(vars: &[(&'static str, Option<&str>)]) -> Self {
        let mut saved = Vec::with_capacity(vars.len());
        for &(k, v) in vars {
            saved.push((k, std::env::var_os(k)));
            unsafe {
                match v {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
        }
        Self { saved }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (k, orig) in self.saved.drain(..).rev() {
            unsafe {
                match orig {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
        }
    }
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

fn make_bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

fn make_f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

struct TensorSpec<'a> {
    name: &'a str,
    dtype: &'a str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn write_safetensors(path: &Path, tensors: Vec<TensorSpec<'_>>) {
    let mut header_map = serde_json::Map::new();
    let mut offset = 0usize;
    let mut body = Vec::new();
    for t in tensors {
        let end = offset + t.bytes.len();
        header_map.insert(
            t.name.to_string(),
            json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [offset, end],
            }),
        );
        body.extend_from_slice(&t.bytes);
        offset = end;
    }
    let mut header_bytes = serde_json::to_vec(&Value::Object(header_map)).unwrap();
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(path)
        .unwrap();
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(&header_bytes).unwrap();
    file.write_all(&body).unwrap();
    file.sync_all().unwrap();
}

fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn build_synthetic_checkpoint(
    dit_path: &Path,
    vae_path: &Path,
    num_layers: usize,
    hidden: usize,
    head_dim: usize,
    ffn: usize,
    text_in: usize,
    latent_ch: usize,
    unit_o_weight: bool,
    vae_out_bias: [f32; 3],
) {
    let mut dit_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut seed = 2000u64;
    let mut add_bf16 = |name: String, shape: Vec<usize>, scale: f32| {
        seed += 1;
        let len: usize = shape.iter().product();
        let vals = deterministic_vec(len, seed, scale);
        dit_tensors.push((name, shape, make_bf16_bytes(&vals)));
    };
    for l in 0..num_layers {
        add_bf16(format!("layers.{l}.proj.qkv.weight"), vec![3 * hidden, hidden], 0.03);
        add_bf16(format!("layers.{l}.proj.o.weight"), vec![hidden, hidden], 0.03);
        add_bf16(format!("layers.{l}.proj.ffn_up_gate.weight"), vec![2 * ffn, hidden], 0.03);
        add_bf16(format!("layers.{l}.proj.ffn_down.weight"), vec![hidden, ffn], 0.03);
        add_bf16(format!("layers.{l}.norm1.weight"), vec![hidden], 1.0);
        add_bf16(format!("layers.{l}.norm2.weight"), vec![hidden], 1.0);
        add_bf16(format!("layers.{l}.q_norm.weight"), vec![head_dim], 1.0);
        add_bf16(format!("layers.{l}.k_norm.weight"), vec![head_dim], 1.0);
    }
    add_bf16("text_embedder.proj.weight".into(), vec![hidden, text_in], 0.03);
    add_bf16("text_embedder.proj.bias".into(), vec![hidden], 0.01);
    add_bf16("time_embedding.0.weight".into(), vec![hidden, 256], 0.03);
    add_bf16("time_embedding.0.bias".into(), vec![hidden], 0.01);
    add_bf16("time_embedding.2.weight".into(), vec![hidden, hidden], 0.03);
    add_bf16("time_embedding.2.bias".into(), vec![hidden], 0.01);
    add_bf16("shared_block_modulation.weight".into(), vec![6 * hidden, hidden], 0.02);
    add_bf16("shared_block_modulation.bias".into(), vec![6 * hidden], 0.01);
    add_bf16("video_embedder.weight".into(), vec![hidden, latent_ch], 0.03);
    add_bf16("video_embedder.bias".into(), vec![hidden], 0.01);
    add_bf16("video_head_modulation.weight".into(), vec![2 * hidden, hidden], 0.02);
    add_bf16("video_head_modulation.bias".into(), vec![2 * hidden], 0.01);
    add_bf16("final_norm_video.weight".into(), vec![hidden], 1.0);
    add_bf16("final_linear_video.weight".into(), vec![latent_ch, hidden], 0.03);
    if unit_o_weight {
        let (_, _, bytes) = dit_tensors
            .iter_mut()
            .find(|(name, _, _)| name == "layers.0.proj.o.weight")
            .unwrap();
        bytes[..2].copy_from_slice(&f32_to_bf16_bits(1.0).to_le_bytes());
    }

    let specs = dit_tensors
        .iter()
        .map(|(n, s, b)| {
            let (dtype, bytes) = if n == "layers.0.q_norm.weight" {
                let f32_bytes = b.chunks_exact(2)
                    .flat_map(|bits| (u32::from(u16::from_le_bytes([bits[0], bits[1]])) << 16).to_le_bytes())
                    .collect();
                ("F32", f32_bytes)
            } else {
                ("BF16", b.clone())
            };
            TensorSpec { name: n.as_str(), dtype, shape: s.clone(), bytes }
        })
        .collect();
    write_safetensors(dit_path, specs);

    let mut vae_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let push_vae = |out: &mut Vec<(String, Vec<usize>, Vec<u8>)>, n: String, s: Vec<usize>, v: Vec<f32>| {
        out.push((n, s, make_f32_bytes(&v)));
    };
    let push_res = |out: &mut Vec<(String, Vec<usize>, Vec<u8>)>, p: String| {
        push_vae(out, format!("{p}.norm1.weight"), vec![32], vec![1.0; 32]);
        push_vae(out, format!("{p}.norm1.bias"), vec![32], vec![0.0; 32]);
        push_vae(out, format!("{p}.conv1.weight"), vec![32, 32, 3, 3], deterministic_vec(32 * 32 * 9, 6001, 0.04));
        push_vae(out, format!("{p}.conv1.bias"), vec![32], vec![0.0; 32]);
        push_vae(out, format!("{p}.norm2.weight"), vec![32], vec![1.0; 32]);
        push_vae(out, format!("{p}.norm2.bias"), vec![32], vec![0.0; 32]);
        push_vae(out, format!("{p}.conv2.weight"), vec![32, 32, 3, 3], deterministic_vec(32 * 32 * 9, 6002, 0.04));
        push_vae(out, format!("{p}.conv2.bias"), vec![32], vec![0.0; 32]);
    };
    push_vae(&mut vae_tensors, "bn.running_mean".into(), vec![128], vec![0.0; 128]);
    push_vae(&mut vae_tensors, "bn.running_var".into(), vec![128], vec![1.0; 128]);
    push_vae(&mut vae_tensors, "decoder.post_quant_conv.weight".into(), vec![32, 32, 1, 1], deterministic_vec(1024, 6003, 0.05));
    push_vae(&mut vae_tensors, "decoder.post_quant_conv.bias".into(), vec![32], vec![0.0; 32]);
    push_vae(&mut vae_tensors, "decoder.conv_in.weight".into(), vec![32, 32, 3, 3], deterministic_vec(9216, 6004, 0.05));
    push_vae(&mut vae_tensors, "decoder.conv_in.bias".into(), vec![32], vec![0.0; 32]);
    push_res(&mut vae_tensors, "decoder.mid.block_1".into());
    push_vae(&mut vae_tensors, "decoder.mid.attn_1.norm.weight".into(), vec![32], vec![1.0; 32]);
    push_vae(&mut vae_tensors, "decoder.mid.attn_1.norm.bias".into(), vec![32], vec![0.0; 32]);
    for p in ["q", "k", "v", "proj_out"] {
        push_vae(&mut vae_tensors, format!("decoder.mid.attn_1.{p}.weight"), vec![32, 32, 1, 1], deterministic_vec(1024, 6010, 0.05));
        push_vae(&mut vae_tensors, format!("decoder.mid.attn_1.{p}.bias"), vec![32], vec![0.0; 32]);
    }
    push_res(&mut vae_tensors, "decoder.mid.block_2".into());
    for level in 0..=3 {
        for block in 0..3 {
            push_res(&mut vae_tensors, format!("decoder.up.{level}.block.{block}"));
        }
        if level != 0 {
            push_vae(&mut vae_tensors, format!("decoder.up.{level}.upsample.conv.weight"), vec![32, 32, 3, 3], deterministic_vec(9216, 6020 + level as u64, 0.04));
            push_vae(&mut vae_tensors, format!("decoder.up.{level}.upsample.conv.bias"), vec![32], vec![0.0; 32]);
        }
    }
    push_vae(&mut vae_tensors, "decoder.norm_out.weight".into(), vec![32], vec![1.0; 32]);
    push_vae(&mut vae_tensors, "decoder.norm_out.bias".into(), vec![32], vec![0.0; 32]);
    push_vae(&mut vae_tensors, "decoder.conv_out.weight".into(), vec![3, 32, 3, 3], deterministic_vec(3 * 32 * 9, 6099, 0.05));
    push_vae(&mut vae_tensors, "decoder.conv_out.bias".into(), vec![3], vae_out_bias.to_vec());

    let vae_specs = vae_tensors
        .iter()
        .map(|(n, s, b)| TensorSpec {
            name: n.as_str(),
            dtype: "F32",
            shape: s.clone(),
            bytes: b.clone(),
        })
        .collect();
    write_safetensors(vae_path, vae_specs);
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x as f64) - (y as f64);
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    num.sqrt() / den.sqrt().max(1e-30)
}

#[test]
fn fp16_nax_ablations_exact_invariance_and_lora_stress() {
    let _serial = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDirGuard::new("moss_fp16_e2e");
    let dit_path = tmp.path("dit.safetensors");
    let vae_path = tmp.path("vae.safetensors");

    // 128x128 latent -> 8x8 = 64 pixels (+4 text = 68 rows, exercises >= 4096-elem NAX path).
    let hidden = 256usize;
    let head_dim = 128usize;
    let ffn = 512usize;
    let text_in = 256usize;
    let latent_ch = 128usize;
    let num_layers = 6usize;

    build_synthetic_checkpoint(
        &dit_path, &vae_path, num_layers, hidden, head_dim, ffn, text_in, latent_ch, false, [0.0; 3],
    );

    // High-weight dynamic range LoRA: layer 0 o_proj gets a normal-range delta,
    // layer 1 qkv gets an extreme 1e8 single-row spike (> FP16 normal span) to verify OOB fallback.
    let lora_normal_path = tmp.path("lora_normal.safetensors");
    write_safetensors(
        &lora_normal_path,
        vec![
            TensorSpec {
                name: "layers.0.proj.o.lora_A.weight",
                dtype: "F32",
                shape: vec![4, hidden],
                bytes: make_f32_bytes(&deterministic_vec(4 * hidden, 81, 0.25)),
            },
            TensorSpec {
                name: "layers.0.proj.o.lora_B.weight",
                dtype: "F32",
                shape: vec![hidden, 4],
                bytes: make_f32_bytes(&deterministic_vec(hidden * 4, 82, 0.25)),
            },
        ],
    );

    let lora_oob_path = tmp.path("lora_oob.safetensors");
    let mut oob_diff = vec![0.0f32; 3 * hidden * hidden];
    for c in 0..hidden {
        oob_diff[c] = 1.0e8f32;
    }
    write_safetensors(
        &lora_oob_path,
        vec![TensorSpec {
            name: "layers.1.proj.qkv.diff",
            dtype: "F32",
            shape: vec![3 * hidden, hidden],
            bytes: make_f32_bytes(&oob_diff),
        }],
    );

    let pos_cond = deterministic_vec(4 * text_in, 701, 0.25);
    let neg_cond = deterministic_vec(4 * text_in, 702, 0.25);
    let cond = MossConditioning::from_synthetic_f32(
        &pos_cond,
        4,
        text_in as i32,
        Some((&neg_cond, 4, text_in as i32)),
    )
    .unwrap();
    let sigmas = [1.0f32, 0.72, 0.31, 0.0];
    let lora_normal = [MossLoraLayer {
        path: lora_normal_path.to_string_lossy().into_owned(),
        scale: 1.0,
    }];
    let lora_oob = [MossLoraLayer {
        path: lora_oob_path.to_string_lossy().into_owned(),
        scale: 1.0,
    }];

    let run_with_conditioning = |condition: &MossConditioning,
                    route: DenoiseRoute,
                    precision: DenoisePrecision,
                    loras: &[MossLoraLayer],
                    max_blocks: usize,
                    out_png: &Path| {
        let opts = DenoiseOptions {
            route,
            precision,
            ..Default::default()
        };
        let mut model = MossModel::open(&dit_path, Some(&vae_path), opts).unwrap();
        let req = MossRunRequest {
            sigmas: Some(&sigmas),
            sampler: MossSampler::Euler,
            precision,
            seed: 42,
            width: 128,
            height: 128,
            guidance: 3.0,
            skip_unconditional: (precision == DenoisePrecision::Fast).then_some(1),
            noise: None,
            dump: None,
            loras,
        };
        let (frame, receipt) = {
            let mut run = model.start_run(&req, condition).unwrap();
            loop {
                let p = run.advance(max_blocks).unwrap();
                if p.done {
                    assert!(p.vae_decoded);
                    break;
                }
            }
            let frame = run.take_image_frame().unwrap();
            let receipt = run.write_outputs(out_png, None).unwrap();
            (frame, receipt)
        };
        (frame, receipt, model)
    };

    let run_case = |route, precision, loras: &[MossLoraLayer], max_blocks, out_png: &Path| {
        run_with_conditioning(&cond, route, precision, loras, max_blocks, out_png)
    };

    // 1. Clean baseline (exact, no env vars).
    let (base_exact, base_rcpt, _) = {
        let _env = EnvGuard::set(&[
            ("VESPERFORGE_MOSS_FP16_PROJ", None),
            ("VESPERFORGE_MOSS_FP16_SDPA", None),
            ("VESPERFORGE_MOSS_FP16_TILE", None),
            ("VESPERFORGE_MOSS_NAX_F32_OUT", None),
        ]);
        run_case(DenoiseRoute::Paired, DenoisePrecision::Exact, &[], usize::MAX, &tmp.path("base.png"))
    };
    assert_eq!(base_rcpt.precision_used, DenoisePrecision::Exact);
    assert_eq!(base_rcpt.fp16_proj_steps, 0);
    assert_eq!(base_rcpt.fp16_sdpa_steps, 0);

    // 2. Auto uses native BF16 by default. Disabling it matches Exact bitwise.
    let (auto_default, auto_rcpt, auto_model) = {
        let _env = EnvGuard::set(&[
            ("VESPERFORGE_MOSS_BF16_FUSED", None),
            ("VESPERFORGE_MOSS_FP16_PROJ", None),
            ("VESPERFORGE_MOSS_FP16_SDPA", None),
            ("VESPERFORGE_MOSS_FP16_TILE", None),
            ("VESPERFORGE_MOSS_NAX_F32_OUT", None),
        ]);
        run_case(DenoiseRoute::Paired, DenoisePrecision::Auto, &[], usize::MAX, &tmp.path("auto_def.png"))
    };
    assert_eq!(auto_rcpt.precision_used, DenoisePrecision::Auto);
    assert_eq!(auto_rcpt.bf16_steps, 3);
    assert_eq!(auto_rcpt.fp16_proj_steps, 0);
    assert_eq!(auto_rcpt.fp16_sdpa_steps, 0);
    assert_eq!(
        auto_model.weight_dtype("layers.0.proj.qkv.weight").unwrap(),
        SafetensorsDType::BF16
    );
    drop(auto_model);
    assert_eq!(auto_rcpt.nonfinite_fallbacks, 0);
    assert!(rel_l2(&auto_default.rgb_f32, &base_exact.rgb_f32) < 5e-3);

    let (auto_off, auto_off_rcpt, _) = {
        let _env = EnvGuard::set(&[
            ("VESPERFORGE_MOSS_BF16_FUSED", Some("0")),
            ("VESPERFORGE_MOSS_FP16_PROJ", None),
            ("VESPERFORGE_MOSS_FP16_SDPA", None),
            ("VESPERFORGE_MOSS_NAX_F32_OUT", None),
        ]);
        run_case(DenoiseRoute::Paired, DenoisePrecision::Auto, &[], usize::MAX, &tmp.path("auto_off.png"))
    };
    assert_eq!(auto_off_rcpt.precision_used, DenoisePrecision::Exact);
    assert_eq!(auto_off_rcpt.bf16_steps, 0);
    assert_eq!(auto_off_rcpt.fp16_proj_steps, 0);
    assert_eq!(auto_off_rcpt.fp16_sdpa_steps, 0);
    assert_eq!(
        auto_off.rgb_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        base_exact.rgb_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    {
        let _env = EnvGuard::set(&[
            ("VESPERFORGE_MOSS_BF16_FUSED", None),
            ("VESPERFORGE_MOSS_BF16_TRUNK", Some("1")),
            ("VESPERFORGE_MOSS_FP16_PROJ", None),
            ("VESPERFORGE_MOSS_FP16_SDPA", None),
            ("VESPERFORGE_MOSS_NAX_F32_OUT", None),
        ]);
        let bf16_cond = MossConditioning::from_synthetic_bf16(
            &pos_cond, 4, text_in as i32, Some((&neg_cond, 4, text_in as i32)),
        ).unwrap();
        let (_, fast_rcpt, fast_model) = run_with_conditioning(
            &bf16_cond,
            DenoiseRoute::PairedPrecast,
            DenoisePrecision::Fast,
            &lora_normal,
            DEFAULT_MOSS_MAX_BLOCKS,
            &tmp.path("fast_bf16.png"),
        );
        assert_eq!(fast_rcpt.precision_used, DenoisePrecision::Fast);
        assert_eq!(fast_rcpt.bf16_steps, 3);
        assert_eq!(
            fast_model.weight_dtype("layers.0.proj.o.weight").unwrap(),
            SafetensorsDType::BF16
        );
    }

    // 3. Exact mode ignores FP16/NAX env vars (paired, chunked, and with LoRA hot-swap).
    let (exact_env_chunked, exact_env_rcpt, _) = {
        let _env = EnvGuard::set(&[
            ("VESPERFORGE_MOSS_BF16_FUSED", Some("1")),
            ("VESPERFORGE_MOSS_FP16_PROJ", Some("1")),
            ("VESPERFORGE_MOSS_FP16_SDPA", Some("1")),
            ("VESPERFORGE_MOSS_FP16_TILE", Some("64x128_8sg")),
            ("VESPERFORGE_MOSS_NAX_F32_OUT", Some("1")),
        ]);
        run_case(DenoiseRoute::Paired, DenoisePrecision::Exact, &[], DEFAULT_MOSS_MAX_BLOCKS, &tmp.path("exact_env.png"))
    };
    assert_eq!(exact_env_rcpt.precision_used, DenoisePrecision::Exact);
    assert_eq!(exact_env_rcpt.fp16_proj_steps, 0);
    assert_eq!(exact_env_rcpt.fp16_sdpa_steps, 0);
    assert_eq!(exact_env_rcpt.fp16_proj_calls, 0);
    assert_eq!(exact_env_rcpt.fp16_sdpa_calls, 0);
    assert_eq!(
        exact_env_chunked.rgb_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        base_exact.rgb_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "exact mode must stay 100% bitwise identical regardless of FP16 env vars and chunking"
    );

    // 4. Independent ablation: FP16_PROJ=1 only (activates on NAX-capable M5 GPUs, falls back to exact elsewhere).
    let (proj_only, proj_rcpt, _) = {
        let _env = EnvGuard::set(&[
            ("VESPERFORGE_MOSS_FP16_PROJ", Some("1")),
            ("VESPERFORGE_MOSS_FP16_SDPA", Some("0")),
        ]);
        run_case(DenoiseRoute::PairedPrecast, DenoisePrecision::Auto, &[], usize::MAX, &tmp.path("proj_only.png"))
    };
    let has_nax_proj = proj_rcpt.fp16_proj_steps > 0;
    if has_nax_proj {
        assert_eq!(proj_rcpt.precision_used, DenoisePrecision::Auto);
        assert_eq!(proj_rcpt.fp16_proj_steps, 3);
        assert!(proj_rcpt.fp16_proj_calls > 0);
        assert_eq!(proj_rcpt.fp16_sdpa_steps, 0);
        assert_eq!(proj_rcpt.fp16_sdpa_calls, 0);
        assert_eq!(proj_rcpt.nonfinite_fallbacks, 0);
        assert!(rel_l2(&proj_only.rgb_f32, &base_exact.rgb_f32) < 5e-3);
    } else {
        assert_eq!(proj_rcpt.precision_used, DenoisePrecision::Exact);
        assert_eq!(proj_rcpt.fp16_proj_calls, 0);
        assert_eq!(proj_rcpt.fp16_sdpa_steps, 0);
        assert_eq!(proj_rcpt.nonfinite_fallbacks, 0);
        assert!(rel_l2(&proj_only.rgb_f32, &base_exact.rgb_f32) < 1e-6);
    }

    // 5. Independent ablation: FP16_SDPA=1 only.
    let (sdpa_only, sdpa_rcpt, _) = {
        let _env = EnvGuard::set(&[
            ("VESPERFORGE_MOSS_FP16_PROJ", Some("0")),
            ("VESPERFORGE_MOSS_FP16_SDPA", Some("1")),
        ]);
        run_case(DenoiseRoute::Paired, DenoisePrecision::Auto, &[], usize::MAX, &tmp.path("sdpa_only.png"))
    };
    assert_eq!(sdpa_rcpt.precision_used, DenoisePrecision::Auto);
    assert_eq!(sdpa_rcpt.fp16_proj_steps, 0);
    assert_eq!(sdpa_rcpt.fp16_proj_calls, 0);
    assert_eq!(sdpa_rcpt.fp16_sdpa_steps, 3);
    assert!(sdpa_rcpt.fp16_sdpa_calls > 0);
    assert_eq!(sdpa_rcpt.nonfinite_fallbacks, 0);
    assert!(rel_l2(&sdpa_only.rgb_f32, &base_exact.rgb_f32) < 5e-3);

    // 6. Combined FP16_PROJ=1 + FP16_SDPA=1 + chunked advance(6) + LoRA FP32 merge + OOB LoRA hot-swap.
    {
        let _env = EnvGuard::set(&[
            ("VESPERFORGE_MOSS_FP16_PROJ", Some("1")),
            ("VESPERFORGE_MOSS_FP16_SDPA", Some("1")),
        ]);
        let (chunked_fp16, chunk_rcpt, mut model) = run_case(
            DenoiseRoute::Paired,
            DenoisePrecision::Auto,
            &lora_normal,
            DEFAULT_MOSS_MAX_BLOCKS,
            &tmp.path("fp16_lora.png"),
        );
        // Off the precast route the merged LoRA block weight rounds to BF16, as it does under exact. FP16
        // projections then keep only its prescaled FP16 copy.
        assert_eq!(
            model.weight_dtype("layers.0.proj.o.weight").unwrap(),
            if has_nax_proj {
                SafetensorsDType::F16
            } else {
                SafetensorsDType::BF16
            }
        );
        if has_nax_proj {
            assert_eq!(chunk_rcpt.fp16_proj_steps, 3);
            assert!(chunk_rcpt.fp16_proj_calls > 0);
        } else {
            assert_eq!(chunk_rcpt.fp16_proj_steps, 0);
            assert_eq!(chunk_rcpt.fp16_proj_calls, 0);
        }
        assert_eq!(chunk_rcpt.fp16_sdpa_steps, 3);
        assert!(chunk_rcpt.fp16_sdpa_calls > 0);

        // Full advance(usize::MAX) must be bitwise identical to chunked advance(6).
        let req_normal = MossRunRequest {
            sigmas: Some(&sigmas),
            sampler: MossSampler::Euler,
            precision: DenoisePrecision::Auto,
            seed: 42,
            width: 128,
            height: 128,
            guidance: 3.0,
            skip_unconditional: None,
            noise: None,
            dump: None,
            loras: &lora_normal,
        };
        let full_fp16 = {
            let mut full_run = model.start_run(&req_normal, &cond).unwrap();
            assert!(full_run.advance(usize::MAX).unwrap().done);
            full_run.take_image_frame().unwrap()
        };
        assert_eq!(
            chunked_fp16.rgb_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            full_fp16.rgb_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "chunked advance(6) must match advance(usize::MAX) under FP16"
        );

        // Hot-swap to extreme OOB dynamic-range LoRA -> triggers GPU operator fallback without clamping.
        let req_oob = MossRunRequest {
            sigmas: Some(&sigmas),
            sampler: MossSampler::Euler,
            precision: DenoisePrecision::Auto,
            seed: 42,
            width: 128,
            height: 128,
            guidance: 3.0,
            skip_unconditional: None,
            noise: None,
            dump: None,
            loras: &lora_oob,
        };
        let mut oob_run = model.start_run(&req_oob, &cond).unwrap();
        assert!(oob_run.advance(usize::MAX).unwrap().done);
        let oob_frame = oob_run.take_image_frame().unwrap();
        let oob_rcpt = oob_run.write_outputs(&tmp.path("fp16_oob.png"), None).unwrap();
        assert!(oob_frame.rgb_f32.iter().all(|v| v.is_finite()));
        if has_nax_proj {
            assert!(oob_rcpt.fp16_proj_fallbacks > 0, "expected OOB LoRA projection fallback");
        }
    }
}

fn safetensors_tensor_bytes(path: &Path, name: &str) -> Vec<u8> {
    let data = fs::read(path).unwrap();
    let header_len = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&data[8..8 + header_len]).unwrap();
    let offsets = header[name]["data_offsets"].as_array().unwrap();
    let start = 8 + header_len + offsets[0].as_u64().unwrap() as usize;
    let end = 8 + header_len + offsets[1].as_u64().unwrap() as usize;
    data[start..end].to_vec()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

// An FP16 run that replays on the stock path, or that runs FP32 edge steps, must read the same fused LoRA
// weights as an exact run on the same route. The VAE bias drives the final image to +inf and -inf, which must
// trigger the replay before the clip to [0, 1] hides it. Finite saturated pixels must clip without a replay.
#[test]
fn fp16_replay_and_edge_steps_match_exact_lora_fusion() {
    let _serial = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDirGuard::new("moss_fp16_replay");
    let hidden = 256usize;
    let text_in = 256usize;
    let checkpoints = [
        ("overflow", [f32::INFINITY, 0.0, f32::NEG_INFINITY]),
        ("nan_overflow", [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]),
        ("saturated", [2.0, 0.0, -1.4]),
    ];
    for (label, bias) in checkpoints {
        build_synthetic_checkpoint(
            &tmp.path(&format!("dit_{label}.safetensors")),
            &tmp.path(&format!("vae_{label}.safetensors")),
            4,
            hidden,
            128,
            512,
            text_in,
            128,
            true,
            bias,
        );
    }

    // The fused value 1 + 1/1024 is exact in FP32 and rounds to 1 in BF16.
    let mut diff = deterministic_vec(hidden * hidden, 91, 1.0e-3);
    diff[0] = 1.0 / 1024.0;
    let lora_path = tmp.path("lora_unit.safetensors");
    write_safetensors(
        &lora_path,
        vec![TensorSpec {
            name: "layers.0.proj.o.diff",
            dtype: "F32",
            shape: vec![hidden, hidden],
            bytes: make_f32_bytes(&diff),
        }],
    );
    let loras = [MossLoraLayer {
        path: lora_path.to_string_lossy().into_owned(),
        scale: 1.0,
    }];
    let pos_cond = deterministic_vec(4 * text_in, 711, 0.25);
    let neg_cond = deterministic_vec(4 * text_in, 712, 0.25);
    let cond = MossConditioning::from_synthetic_f32(
        &pos_cond,
        4,
        text_in as i32,
        Some((&neg_cond, 4, text_in as i32)),
    )
    .unwrap();
    let sigmas = [1.0f32, 0.72, 0.31, 0.0];
    let fp16_env = [
        ("VESPERFORGE_MOSS_FP16_PROJ", Some("1")),
        ("VESPERFORGE_MOSS_FP16_SDPA", Some("1")),
        ("VESPERFORGE_MOSS_NAX_F32_OUT", None),
    ];

    struct Case {
        label: &'static str,
        route: DenoiseRoute,
        precision: DenoisePrecision,
        fp32_edge_steps: usize,
        dump: PathBuf,
    }
    let run = |checkpoint: &str, case: &Case| {
        let _env = EnvGuard::set(&fp16_env);
        let opts = DenoiseOptions {
            route: case.route,
            precision: case.precision,
            fp32_edge_steps: case.fp32_edge_steps,
            ..Default::default()
        };
        let vae = tmp.path(&format!("vae_{checkpoint}.safetensors"));
        let mut model =
            MossModel::open(&tmp.path(&format!("dit_{checkpoint}.safetensors")), Some(&vae), opts).unwrap();
        let req = MossRunRequest {
            sigmas: Some(&sigmas),
            sampler: MossSampler::Euler,
            precision: case.precision,
            seed: 42,
            width: 128,
            height: 128,
            guidance: 3.0,
            skip_unconditional: None,
            noise: None,
            dump: Some(case.dump.as_path()),
            loras: &loras,
        };
        // FP16 projections keep only FP16 block weights, so they reject FP32 edge steps.
        let mut job = match model.start_run(&req, &cond) {
            Ok(job) => job,
            Err(e)
                if case.fp32_edge_steps > 0
                    && e.to_string().contains("cannot run FP32 edge steps") =>
            {
                return None;
            }
            Err(e) => panic!("{}: {e}", case.label),
        };
        while !job.advance(DEFAULT_MOSS_MAX_BLOCKS).unwrap().done {}
        let frame = job.take_image_frame().unwrap();
        let receipt = job
            .write_outputs(&tmp.path(&format!("{}_{checkpoint}.png", case.label)), Some(case.dump.as_path()))
            .unwrap();
        drop(job);
        // A run that replayed leaves the exact weights resident. A clean FP16 run leaves the FP16 copies.
        let dtype = model.weight_dtype("layers.0.proj.o.weight").unwrap();
        let fused = model
            .read_weight_f32("layers.0.proj.o.weight")
            .ok()
            .map(|(_, v)| v);
        Some((frame, receipt, dtype, fused))
    };

    for (route_name, route) in [("sequential", DenoiseRoute::Sequential), ("paired", DenoiseRoute::Paired)] {
        let case = |label: &'static str, precision, fp32_edge_steps| Case {
            label,
            route,
            precision,
            fp32_edge_steps,
            dump: tmp.path(&format!("{label}_{route_name}.safetensors")),
        };
        for nf_ckpt in ["overflow", "nan_overflow"] {
            let exact = Case {
                label: if nf_ckpt == "overflow" { "exact" } else { "exact_nan" },
                route,
                precision: DenoisePrecision::Exact,
                fp32_edge_steps: 0,
                dump: tmp.path(&format!("exact_{nf_ckpt}_{route_name}.safetensors")),
            };
            let (exact_frame, exact_rcpt, exact_dtype, exact_fused) = run(nf_ckpt, &exact).unwrap();
            let exact_fused = exact_fused.unwrap();
            assert_eq!(exact_rcpt.precision_used, DenoisePrecision::Exact);
            assert_eq!(exact_rcpt.nonfinite_fallbacks, 0);
            assert_eq!(exact_dtype, SafetensorsDType::BF16);
            assert_eq!(exact_fused[0].to_bits(), 1.0f32.to_bits(), "{route_name}");

            for fp16 in [
                Case {
                    label: "fp16",
                    route,
                    precision: DenoisePrecision::Auto,
                    fp32_edge_steps: 0,
                    dump: tmp.path(&format!("fp16_{nf_ckpt}_{route_name}.safetensors")),
                },
                Case {
                    label: "fp16_edge",
                    route,
                    precision: DenoisePrecision::Auto,
                    fp32_edge_steps: 1,
                    dump: tmp.path(&format!("fp16_edge_{nf_ckpt}_{route_name}.safetensors")),
                },
            ] {
                let what = format!("{route_name} {nf_ckpt} {}", fp16.label);
                let Some((frame, rcpt, dtype, fused)) = run(nf_ckpt, &fp16) else {
                    continue;
                };
                let fused = fused.unwrap();
                assert_eq!(rcpt.nonfinite_fallbacks, 1, "{what}: nonfinite pixels must trigger the stock replay");
                assert_eq!(rcpt.precision_used, DenoisePrecision::Exact, "{what}");
                assert_eq!(dtype, exact_dtype, "{what}");
                assert_eq!(bits(&fused), bits(&exact_fused), "{what}: fused LoRA weight");
                assert_eq!(
                    safetensors_tensor_bytes(&fp16.dump, "latent"),
                    safetensors_tensor_bytes(&exact.dump, "latent"),
                    "{what}: final latent"
                );
                assert_eq!(bits(&frame.rgb_f32), bits(&exact_frame.rgb_f32), "{what}: pixels");
                assert_eq!(frame.rgb_u8, exact_frame.rgb_u8, "{what}: PNG pixels");
            }
        }

        let (frame, rcpt, _, _) = run("saturated", &case("saturated", DenoisePrecision::Auto, 0)).unwrap();
        assert_eq!(rcpt.nonfinite_fallbacks, 0, "{route_name}: finite saturated pixels must not replay");
        assert_eq!(rcpt.precision_used, DenoisePrecision::Auto);
        assert!(rcpt.fp16_sdpa_steps > 0);
        let red = frame.rgb_f32.iter().step_by(3);
        let blue = frame.rgb_f32.iter().skip(2).step_by(3);
        assert!(red.clone().all(|v| *v <= 1.0) && red.clone().any(|v| *v == 1.0), "{route_name}");
        assert!(blue.clone().all(|v| *v >= 0.0) && blue.clone().any(|v| *v == 0.0), "{route_name}");
    }

    // The precast route keeps its FP32 fused block weight under both plans.
    for precision in [DenoisePrecision::Exact, DenoisePrecision::Auto] {
        let _env = EnvGuard::set(&fp16_env);
        let opts = DenoiseOptions {
            route: DenoiseRoute::PairedPrecast,
            precision,
            ..Default::default()
        };
        let vae = tmp.path("vae_overflow.safetensors");
        let mut model = MossModel::open(&tmp.path("dit_overflow.safetensors"), Some(&vae), opts).unwrap();
        drop(model.set_loras(&loras).unwrap());
        // FP16 projections prescale the fused FP32 weight and keep only that copy.
        if model.weight_dtype("layers.0.proj.o.weight").unwrap() == SafetensorsDType::F16 {
            assert_eq!(precision, DenoisePrecision::Auto);
            assert!(model.read_weight_f32("layers.0.proj.o.weight").is_err());
            continue;
        }
        assert_eq!(model.weight_dtype("layers.0.proj.o.weight").unwrap(), SafetensorsDType::F32);
        let (_, fused) = model.read_weight_f32("layers.0.proj.o.weight").unwrap();
        assert_eq!(fused[0].to_bits(), (1.0f32 + 1.0 / 1024.0).to_bits(), "{precision:?}");
    }
}

// A resident BF16 run replays after its checkpoint is truncated. A single image run reloads
// Exact weights after releasing the DiT for VAE decode.
#[test]
fn resident_and_single_image_replay_match_exact() {
    let _serial = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDirGuard::new("moss_fp16_single");
    let hidden = 256usize;
    let text_in = 256usize;
    let dit = tmp.path("dit.safetensors");
    let vae = tmp.path("vae.safetensors");
    build_synthetic_checkpoint(
        &dit,
        &vae,
        4,
        hidden,
        128,
        512,
        text_in,
        128,
        false,
        [f32::INFINITY, 0.0, 0.0],
    );
    let lora_path = tmp.path("lora.safetensors");
    write_safetensors(
        &lora_path,
        vec![
            TensorSpec {
                name: "layers.0.proj.qkv.lora_A.weight",
                dtype: "F32",
                shape: vec![4, hidden],
                bytes: make_f32_bytes(&deterministic_vec(4 * hidden, 91, 0.25)),
            },
            TensorSpec {
                name: "layers.0.proj.qkv.lora_B.weight",
                dtype: "F32",
                shape: vec![3 * hidden, 4],
                bytes: make_f32_bytes(&deterministic_vec(3 * hidden * 4, 92, 0.25)),
            },
        ],
    );
    let lora = [MossLoraLayer {
        path: lora_path.to_string_lossy().into_owned(),
        scale: 1.0,
    }];
    let pos_cond = deterministic_vec(4 * text_in, 721, 0.25);
    let neg_cond = deterministic_vec(4 * text_in, 722, 0.25);
    let cond = MossConditioning::from_synthetic_f32(
        &pos_cond,
        4,
        text_in as i32,
        Some((&neg_cond, 4, text_in as i32)),
    )
    .unwrap();
    let sigmas = [1.0f32, 0.72, 0.31, 0.0];

    for loras in [&[][..], &lora[..]] {
        for (sampler, sampler_name) in
            [(MossSampler::Euler, "euler"), (MossSampler::UniPc, "unipc")]
        {
            let what = format!("{sampler_name} lora={}", !loras.is_empty());
            let render = |precision: DenoisePrecision, single: bool, bf16: bool, label: &str| {
                let fp16 = (!bf16).then_some("1");
                let _env = EnvGuard::set(&[
                    ("VESPERFORGE_MOSS_BF16_FUSED", None),
                    ("VESPERFORGE_MOSS_FP16_PROJ", fp16),
                    ("VESPERFORGE_MOSS_FP16_SDPA", fp16),
                    ("VESPERFORGE_MOSS_NAX_F32_OUT", None),
                ]);
                let opts = DenoiseOptions {
                    route: DenoiseRoute::Paired,
                    precision,
                    ..Default::default()
                };
                let truncate_checkpoint = bf16 && !single;
                let run_dit = if truncate_checkpoint {
                    let resident = tmp.path("resident_dit.safetensors");
                    fs::copy(&dit, &resident).unwrap();
                    resident
                } else {
                    dit.clone()
                };
                let mut model = MossModel::open(&run_dit, Some(&vae), opts).unwrap();
                let dump = tmp.path(&format!("{label}.safetensors"));
                let req = MossRunRequest {
                    sigmas: Some(&sigmas),
                    sampler,
                    precision,
                    seed: 42,
                    width: 128,
                    height: 128,
                    guidance: 3.0,
                    skip_unconditional: None,
                    noise: None,
                    dump: Some(dump.as_path()),
                    loras,
                };
                let mut job = if single {
                    model.start_single_run(&req, &cond).unwrap()
                } else {
                    model.start_run(&req, &cond).unwrap()
                };
                if truncate_checkpoint {
                    OpenOptions::new().write(true).open(&run_dit).unwrap().set_len(0).unwrap();
                }
                while !job.advance(DEFAULT_MOSS_MAX_BLOCKS).unwrap().done {}
                let frame = job.take_image_frame().unwrap();
                let receipt = job
                    .write_outputs(&tmp.path(&format!("{label}.png")), Some(dump.as_path()))
                    .unwrap();
                (frame, receipt, safetensors_tensor_bytes(&dump, "latent"))
            };
            let (exact_frame, exact_rcpt, exact_latent) = render(
                DenoisePrecision::Exact,
                false,
                false,
                &format!("exact_{sampler_name}"),
            );
            assert_eq!(exact_rcpt.nonfinite_fallbacks, 0, "{what}");
            for (single, bf16, replay) in [
                (false, true, "resident_bf16"),
                (true, true, "single_bf16"),
                (true, false, "single_fp16"),
            ] {
                let what = format!("{what} {replay}");
                let (frame, rcpt, latent) = render(
                    DenoisePrecision::Auto,
                    single,
                    bf16,
                    &format!("{replay}_{sampler_name}"),
                );
                assert_eq!(
                    rcpt.nonfinite_fallbacks, 1,
                    "{what}: nonfinite pixels must trigger the stock replay"
                );
                assert_eq!(rcpt.precision_used, DenoisePrecision::Exact, "{what}");
                assert_eq!(rcpt.bf16_steps, 0, "{what}: replay receipt must be Exact");
                assert_eq!(latent, exact_latent, "{what}: final latent");
                assert_eq!(bits(&frame.rgb_f32), bits(&exact_frame.rgb_f32), "{what}: pixels");
            }
        }
    }
}

fn plan_request<'a>(sigmas: &'a [f32], plan: ImagePlan, loras: &'a [MossLoraLayer]) -> MossRunRequest<'a> {
    MossRunRequest {
        sigmas: Some(sigmas),
        sampler: plan.sampler,
        precision: plan.route,
        seed: 42,
        width: 128,
        height: 128,
        guidance: 3.0,
        skip_unconditional: None,
        noise: None,
        dump: None,
        loras,
    }
}

// One resident model serves every image precision in turn. Each run matches the same request on a new model, so the
// schedule, the sampler history, the numeric route and the restored weights of one request never reach the next.
// The BF16 conditioning is what the text encoder of a BF16 checkpoint returns.
#[test]
fn resident_model_isolates_the_plan_of_each_request() {
    let _serial = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDirGuard::new("moss_image_plan");
    let (hidden, text_in) = (256usize, 256usize);
    let dit = tmp.path("dit.safetensors");
    let vae = tmp.path("vae.safetensors");
    build_synthetic_checkpoint(&dit, &vae, 2, hidden, 128, 512, text_in, 128, false, [0.0; 3]);
    let lora_path = tmp.path("lora.safetensors");
    write_safetensors(
        &lora_path,
        vec![TensorSpec {
            name: "layers.0.proj.o.diff",
            dtype: "F32",
            shape: vec![hidden, hidden],
            bytes: make_f32_bytes(&deterministic_vec(hidden * hidden, 93, 1.0e-2)),
        }],
    );
    let lora = [MossLoraLayer { path: lora_path.to_string_lossy().into_owned(), scale: 1.0 }];
    let pos_cond = deterministic_vec(4 * text_in, 731, 0.25);
    let neg_cond = deterministic_vec(4 * text_in, 732, 0.25);
    let cond = MossConditioning::from_synthetic_bf16(
        &pos_cond,
        4,
        text_in as i32,
        Some((&neg_cond, 4, text_in as i32)),
    )
    .unwrap();

    let open_file = |path: &Path, route, precision| {
        let options = DenoiseOptions { route, precision, ..Default::default() };
        MossModel::open(path, Some(&vae), options).unwrap()
    };
    let open = |route, precision| open_file(&dit, route, precision);
    let finish = |mut run: MossRun<'_>, plan: ImagePlan| {
        while !run.advance(DEFAULT_MOSS_MAX_BLOCKS).unwrap().done {}
        let frame = run.take_image_frame().unwrap();
        let receipt = run.write_outputs(&tmp.path("plan.png"), None).unwrap();
        assert_eq!((receipt.full_steps, receipt.cached_steps), (plan.steps, 0), "{plan:?}");
        assert_eq!(receipt.nonfinite_fallbacks, 0, "{plan:?}");
        (bits(&frame.rgb_f32), receipt.precision_used)
    };
    let render = |model: &mut MossModel, plan: ImagePlan, loras: &[MossLoraLayer]| {
        let sigmas = sgm_uniform_sigmas(plan.steps, 5.0);
        finish(model.start_run(&plan_request(&sigmas, plan, loras), &cond).unwrap(), plan)
    };
    let block_dtypes = |model: &MossModel| {
        ["qkv", "o", "ffn_up_gate", "ffn_down"]
            .map(|part| model.weight_dtype(&format!("layers.0.proj.{part}.weight")).unwrap())
    };
    let exact_plan = ImagePlan::new(ImagePrecision::Exact);
    let auto_plan = ImagePlan::new(ImagePrecision::Auto);

    // The encoder returns BF16, and an exact run embeds it in FP32. The same values as FP32 give the same pixels.
    let widen = |values: &[f32]| -> Vec<f32> {
        values.iter().map(|v| f32::from_bits(u32::from(f32_to_bf16_bits(*v)) << 16)).collect()
    };
    let (pos_f32, neg_f32) = (widen(&pos_cond), widen(&neg_cond));
    let cond_f32 =
        MossConditioning::from_synthetic_f32(&pos_f32, 4, text_in as i32, Some((&neg_f32, 4, text_in as i32)))
            .unwrap();
    let sigmas = sgm_uniform_sigmas(exact_plan.steps, 5.0);
    for precision in [DenoisePrecision::Exact, DenoisePrecision::Auto] {
        let mut model = open(DenoiseRoute::Paired, precision);
        let run = model.start_run(&plan_request(&sigmas, exact_plan, &[]), &cond_f32).unwrap();
        let embedded_f32 = finish(run, exact_plan);
        let embedded_bf16 = render(&mut model, exact_plan, &[]);
        assert!(embedded_f32 == embedded_bf16, "exact embeds the conditioning in FP32, opened with {precision:?}");
    }

    let mut exact_images = Vec::new();
    for (route_name, route) in [("paired", DenoiseRoute::Paired), ("precast", DenoiseRoute::PairedPrecast)] {
        let exact = render(&mut open(route, DenoisePrecision::Exact), exact_plan, &[]);
        for (fp16, keep_o) in [(None, None), (Some("1"), None), (Some("1"), Some("1"))] {
            let what = format!("{route_name} fp16={fp16:?} keep_o={keep_o:?}");
            let _env = EnvGuard::set(&[
                ("VESPERFORGE_MOSS_BF16_FUSED", None),
                ("VESPERFORGE_MOSS_FP16_PROJ", fp16),
                ("VESPERFORGE_MOSS_FP16_SDPA", fp16),
                ("VESPERFORGE_MOSS_FP16_KEEP_O_FP32", keep_o),
                ("VESPERFORGE_MOSS_NAX_F32_OUT", None),
            ]);
            let mut resident = open(route, DenoisePrecision::Auto);
            let opened_dtypes = block_dtypes(&resident);
            let auto = render(&mut open(route, DenoisePrecision::Auto), auto_plan, &[]);
            for precision in [
                ImagePrecision::VeryFast,
                ImagePrecision::Auto,
                ImagePrecision::Exact,
                ImagePrecision::Fast,
                ImagePrecision::Auto,
            ] {
                let plan = ImagePlan::new(precision);
                let shared = render(&mut resident, plan, &[]);
                assert_eq!(shared.1, plan.route, "{what} {precision}");
                let fresh = match precision {
                    ImagePrecision::Exact => exact.clone(),
                    ImagePrecision::Auto => auto.clone(),
                    _ => render(&mut open(route, plan.route), plan, &[]),
                };
                assert!(shared == fresh, "{what} {precision}: pixels");
                if precision == ImagePrecision::Exact {
                    let expected = opened_dtypes.map(|dtype| match dtype {
                        SafetensorsDType::F16 => SafetensorsDType::BF16,
                        other => other,
                    });
                    assert_eq!(block_dtypes(&resident), expected, "{what}: restored weights");
                } else {
                    assert_eq!(block_dtypes(&resident), opened_dtypes, "{what} {precision}: resident weights");
                }
            }
        }
        exact_images.push(exact.0);
    }
    assert!(exact_images[0] == exact_images[1], "exact pixels depend on the route");

    let _env = EnvGuard::set(&[
        ("VESPERFORGE_MOSS_BF16_FUSED", None),
        ("VESPERFORGE_MOSS_FP16_PROJ", None),
        ("VESPERFORGE_MOSS_FP16_SDPA", None),
        ("VESPERFORGE_MOSS_FP16_KEEP_O_FP32", None),
        ("VESPERFORGE_MOSS_NAX_F32_OUT", None),
    ]);

    // Adapters fuse at the precision the model was opened with, also for an exact request.
    let mut auto_model = open(DenoiseRoute::PairedPrecast, DenoisePrecision::Auto);
    let fused_bf16 = render(&mut auto_model, exact_plan, &lora);
    assert_eq!(fused_bf16.1, DenoisePrecision::Exact);
    assert_eq!(auto_model.weight_dtype("layers.0.proj.o.weight").unwrap(), SafetensorsDType::BF16);
    let paired = render(&mut open(DenoiseRoute::Paired, DenoisePrecision::Exact), exact_plan, &lora);
    assert!(fused_bf16 == paired, "an exact request reads the BF16 fusion");
    let mut exact_model = open(DenoiseRoute::PairedPrecast, DenoisePrecision::Exact);
    let fused_f32 = render(&mut exact_model, exact_plan, &lora);
    assert_eq!(exact_model.weight_dtype("layers.0.proj.o.weight").unwrap(), SafetensorsDType::F32);
    assert!(fused_f32 != fused_bf16, "a model opened with Exact fuses in FP32");

    // A model opened with the exact route keeps it for every schedule.
    for precision in ImagePrecision::ALL {
        let plan = ImagePlan::new(precision);
        let (pixels, used) = render(&mut exact_model, plan, &[]);
        assert_eq!(used, DenoisePrecision::Exact, "{precision}");
        if plan.steps == exact_plan.steps {
            assert!(pixels == exact_images[0], "{precision}: exact pixels");
        }
    }

    // A single image run releases its weights before the decode and still matches both ways to run exact.
    for precision in [DenoisePrecision::Auto, DenoisePrecision::Exact] {
        let mut model = open(DenoiseRoute::PairedPrecast, precision);
        let run = model.start_single_run(&plan_request(&sigmas, exact_plan, &[]), &cond).unwrap();
        assert!(finish(run, exact_plan).0 == exact_images[0], "single image opened with {precision:?}");
    }

    // A restore that fails halfway leaves the resident weights usable for the next request.
    let _fp16 = EnvGuard::set(&[("VESPERFORGE_MOSS_FP16_PROJ", Some("1"))]);
    let copy = tmp.path("truncated.safetensors");
    fs::copy(&dit, &copy).unwrap();
    let mut resident = open_file(&copy, DenoiseRoute::PairedPrecast, DenoisePrecision::Auto);
    let opened_dtypes = block_dtypes(&resident);
    let before = render(&mut resident, auto_plan, &[]);
    let len = fs::metadata(&copy).unwrap().len();
    OpenOptions::new().write(true).open(&copy).unwrap().set_len(len / 2).unwrap();
    if opened_dtypes[0] == SafetensorsDType::F16 {
        assert!(resident.start_run(&plan_request(&sigmas, exact_plan, &[]), &cond).is_err());
    }
    assert!(render(&mut resident, auto_plan, &[]) == before, "auto after a failed restore");
    assert_eq!(block_dtypes(&resident), opened_dtypes);
}
