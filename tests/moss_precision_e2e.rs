use std::{
    cell::RefCell,
    ffi::OsString,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    rc::Rc,
    sync::Mutex,
    time::{SystemTime, UNIX_EPOCH},
};

use serde_json::{Value, json};
use vesperforge::moss::{
    DEFAULT_MOSS_MAX_BLOCKS, DenoiseOptions, DenoisePrecision, DenoiseRoute, ImagePlan, MossConditioning,
    MossModel, MossRun, MossRunRequest, MossSampler,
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
fn bf16_auto_exact_invariance_and_chunked_parity() {
    let _serial = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDirGuard::new("moss_precision_e2e");
    let dit_path = tmp.path("dit.safetensors");
    let vae_path = tmp.path("vae.safetensors");

    let hidden = 256usize;
    let head_dim = 128usize;
    let ffn = 512usize;
    let text_in = 256usize;
    let latent_ch = 128usize;
    let num_layers = 6usize;

    build_synthetic_checkpoint(
        &dit_path, &vae_path, num_layers, hidden, head_dim, ffn, text_in, latent_ch, false, [0.0; 3],
    );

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
    let (base_exact, base_rcpt, _) =
        run_case(DenoiseRoute::Paired, DenoisePrecision::Exact, &[], usize::MAX, &tmp.path("base.png"));
    assert_eq!(base_rcpt.precision_used, DenoisePrecision::Exact);

    // 2. Auto uses online int8_convrot on NAX GPUs (or native BF16 elsewhere). Disabling it matches Exact bitwise.
    let (auto_default, auto_rcpt, auto_model) = {
        let _env = EnvGuard::set(&[("VESPERFORGE_MOSS_BF16_FUSED", None), ("VESPERFORGE_MOSS_W8A8", None)]);
        run_case(DenoiseRoute::Paired, DenoisePrecision::Auto, &[], usize::MAX, &tmp.path("auto_def.png"))
    };
    assert_eq!(auto_rcpt.precision_used, DenoisePrecision::Auto);
    assert_eq!(auto_rcpt.bf16_steps, 3);
    let auto_block_dtype = auto_model.weight_dtype("layers.0.proj.qkv.weight").unwrap();
    assert!(
        matches!(auto_block_dtype, SafetensorsDType::I8 | SafetensorsDType::BF16),
        "expected I8 (NAX online convrot) or BF16 block weight, got {auto_block_dtype:?}"
    );
    drop(auto_model);
    assert_eq!(auto_rcpt.nonfinite_fallbacks, 0);
    let auto_tol = if auto_block_dtype == SafetensorsDType::I8 { 5e-2 } else { 5e-3 };
    assert!(
        rel_l2(&auto_default.rgb_f32, &base_exact.rgb_f32) < auto_tol,
        "auto rel_l2={} exceeded {auto_tol}",
        rel_l2(&auto_default.rgb_f32, &base_exact.rgb_f32)
    );

    // VESPERFORGE_MOSS_W8A8=0 falls back to native BF16 block weights.
    {
        let _env = EnvGuard::set(&[("VESPERFORGE_MOSS_BF16_FUSED", None), ("VESPERFORGE_MOSS_W8A8", Some("0"))]);
        let (auto_bf16, bf16_rcpt, bf16_model) =
            run_case(DenoiseRoute::Paired, DenoisePrecision::Auto, &[], usize::MAX, &tmp.path("auto_bf16.png"));
        assert_eq!(bf16_rcpt.precision_used, DenoisePrecision::Auto);
        assert_eq!(bf16_rcpt.bf16_steps, 3);
        assert_eq!(bf16_model.weight_dtype("layers.0.proj.qkv.weight").unwrap(), SafetensorsDType::BF16);
        assert!(rel_l2(&auto_bf16.rgb_f32, &base_exact.rgb_f32) < 5e-3);
    }

    let (auto_off, auto_off_rcpt, _) = {
        let _env = EnvGuard::set(&[("VESPERFORGE_MOSS_BF16_FUSED", Some("0"))]);
        run_case(DenoiseRoute::Paired, DenoisePrecision::Auto, &[], usize::MAX, &tmp.path("auto_off.png"))
    };
    assert_eq!(auto_off_rcpt.precision_used, DenoisePrecision::Exact);
    assert_eq!(auto_off_rcpt.bf16_steps, 0);
    assert_eq!(
        auto_off.rgb_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        base_exact.rgb_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    {
        let _env = EnvGuard::set(&[("VESPERFORGE_MOSS_BF16_FUSED", None), ("VESPERFORGE_MOSS_W8A8", None)]);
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
            auto_block_dtype
        );
    }

    // 3. Exact mode ignores mixed-precision env vars (paired and chunked).
    let (exact_env_chunked, exact_env_rcpt, _) = {
        let _env = EnvGuard::set(&[("VESPERFORGE_MOSS_BF16_FUSED", Some("1"))]);
        run_case(DenoiseRoute::Paired, DenoisePrecision::Exact, &[], DEFAULT_MOSS_MAX_BLOCKS, &tmp.path("exact_env.png"))
    };
    assert_eq!(exact_env_rcpt.precision_used, DenoisePrecision::Exact);
    assert_eq!(exact_env_rcpt.bf16_steps, 0);
    assert_eq!(
        exact_env_chunked.rgb_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        base_exact.rgb_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "exact mode must stay 100% bitwise identical regardless of mixed env vars and chunking"
    );

    // 4. Auto with LoRA: chunked advance(6) matches full advance(usize::MAX) bitwise.
    {
        let _env = EnvGuard::set(&[("VESPERFORGE_MOSS_BF16_FUSED", None), ("VESPERFORGE_MOSS_W8A8", None)]);
        let (chunked_bf16, chunk_rcpt, mut model) = run_case(
            DenoiseRoute::Paired,
            DenoisePrecision::Auto,
            &lora_normal,
            DEFAULT_MOSS_MAX_BLOCKS,
            &tmp.path("bf16_lora.png"),
        );
        assert_eq!(
            model.weight_dtype("layers.0.proj.o.weight").unwrap(),
            auto_block_dtype
        );
        assert_eq!(chunk_rcpt.bf16_steps, 3);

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
        let full_bf16 = {
            let mut full_run = model.start_run(&req_normal, &cond).unwrap();
            assert!(full_run.advance(usize::MAX).unwrap().done);
            full_run.take_image_frame().unwrap()
        };
        assert_eq!(
            chunked_bf16.rgb_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            full_bf16.rgb_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "chunked advance(6) must match advance(usize::MAX) under auto BF16"
        );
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

// A BF16 auto run that replays on the stock path must read the same fused LoRA weights as an exact run on the
// same route. The VAE bias drives the final image to +inf and -inf, which must trigger the replay before the clip
// to [0, 1] hides it. Finite saturated pixels must clip without a replay.
#[test]
fn bf16_replay_matches_exact_lora_fusion() {
    let _serial = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDirGuard::new("moss_bf16_replay");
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
    let clean_env = [
        ("VESPERFORGE_MOSS_BF16_FUSED", None),
    ];

    struct Case {
        label: &'static str,
        route: DenoiseRoute,
        precision: DenoisePrecision,
        dump: PathBuf,
    }
    let run = |checkpoint: &str, case: &Case| {
        let _env = EnvGuard::set(&clean_env);
        let opts = DenoiseOptions {
            route: case.route,
            precision: case.precision,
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
        let mut job = model.start_run(&req, &cond).unwrap();
        while !job.advance(DEFAULT_MOSS_MAX_BLOCKS).unwrap().done {}
        let frame = job.take_image_frame().unwrap();
        let receipt = job
            .write_outputs(&tmp.path(&format!("{}_{checkpoint}.png", case.label)), Some(case.dump.as_path()))
            .unwrap();
        drop(job);
        let dtype = model.weight_dtype("layers.0.proj.o.weight").unwrap();
        let (_, fused) = model.read_weight_f32("layers.0.proj.o.weight").unwrap();
        (frame, receipt, dtype, fused)
    };

    for (route_name, route) in [("sequential", DenoiseRoute::Sequential), ("paired", DenoiseRoute::Paired)] {
        let case = |label: &'static str, precision| Case {
            label,
            route,
            precision,
            dump: tmp.path(&format!("{label}_{route_name}.safetensors")),
        };
        for nf_ckpt in ["overflow", "nan_overflow"] {
            let exact = Case {
                label: if nf_ckpt == "overflow" { "exact" } else { "exact_nan" },
                route,
                precision: DenoisePrecision::Exact,
                dump: tmp.path(&format!("exact_{nf_ckpt}_{route_name}.safetensors")),
            };
            let (exact_frame, exact_rcpt, exact_dtype, exact_fused) = run(nf_ckpt, &exact);
            assert_eq!(exact_rcpt.precision_used, DenoisePrecision::Exact);
            assert_eq!(exact_rcpt.nonfinite_fallbacks, 0);
            assert_eq!(exact_dtype, SafetensorsDType::BF16);
            assert_eq!(exact_fused[0].to_bits(), 1.0f32.to_bits(), "{route_name}");

            let auto_case = Case {
                label: "auto",
                route,
                precision: DenoisePrecision::Auto,
                dump: tmp.path(&format!("auto_{nf_ckpt}_{route_name}.safetensors")),
            };
            let what = format!("{route_name} {nf_ckpt} {}", auto_case.label);
            let (frame, rcpt, dtype, fused) = run(nf_ckpt, &auto_case);
            assert_eq!(rcpt.nonfinite_fallbacks, 1, "{what}: nonfinite pixels must trigger the stock replay");
            assert_eq!(rcpt.precision_used, DenoisePrecision::Exact, "{what}");
            assert_eq!(dtype, exact_dtype, "{what}");
            assert_eq!(bits(&fused), bits(&exact_fused), "{what}: fused LoRA weight");
            assert_eq!(
                safetensors_tensor_bytes(&auto_case.dump, "latent"),
                safetensors_tensor_bytes(&exact.dump, "latent"),
                "{what}: final latent"
            );
            assert_eq!(bits(&frame.rgb_f32), bits(&exact_frame.rgb_f32), "{what}: pixels");
            assert_eq!(frame.rgb_u8, exact_frame.rgb_u8, "{what}: PNG pixels");
        }

        let (frame, rcpt, _, _) = run("saturated", &case("saturated", DenoisePrecision::Auto));
        assert_eq!(rcpt.nonfinite_fallbacks, 0, "{route_name}: finite saturated pixels must not replay");
        assert_eq!(rcpt.precision_used, DenoisePrecision::Auto);
        assert!(rcpt.bf16_steps > 0);
        let red = frame.rgb_f32.iter().step_by(3);
        let blue = frame.rgb_f32.iter().skip(2).step_by(3);
        assert!(red.clone().all(|v| *v <= 1.0) && red.clone().any(|v| *v == 1.0), "{route_name}");
        assert!(blue.clone().all(|v| *v >= 0.0) && blue.clone().any(|v| *v == 0.0), "{route_name}");
    }

    // The precast route keeps its FP32 fused block weight under Exact.
    {
        let _env = EnvGuard::set(&clean_env);
        let opts = DenoiseOptions {
            route: DenoiseRoute::PairedPrecast,
            precision: DenoisePrecision::Exact,
            ..Default::default()
        };
        let vae = tmp.path("vae_overflow.safetensors");
        let mut model = MossModel::open(&tmp.path("dit_overflow.safetensors"), Some(&vae), opts).unwrap();
        drop(model.set_loras(&loras).unwrap());
        assert_eq!(model.weight_dtype("layers.0.proj.o.weight").unwrap(), SafetensorsDType::F32);
        let (_, fused) = model.read_weight_f32("layers.0.proj.o.weight").unwrap();
        assert_eq!(fused[0].to_bits(), (1.0f32 + 1.0 / 1024.0).to_bits());
    }
}

// A resident BF16 run replays after its checkpoint is truncated. A single image run reloads
// Exact weights after releasing the DiT for VAE decode.
#[test]
fn resident_and_single_image_replay_match_exact() {
    let _serial = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDirGuard::new("moss_bf16_single");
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
            let render = |precision: DenoisePrecision,
                          single: bool,
                          w8a8_env: Option<&str>,
                          truncate_checkpoint: bool,
                          label: &str| {
                let _env = EnvGuard::set(&[
                    ("VESPERFORGE_MOSS_BF16_FUSED", None),
                    ("VESPERFORGE_MOSS_W8A8", w8a8_env),
                ]);
                let opts = DenoiseOptions {
                    route: DenoiseRoute::Paired,
                    precision,
                    ..Default::default()
                };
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
                None,
                false,
                &format!("exact_{sampler_name}"),
            );
            assert_eq!(exact_rcpt.nonfinite_fallbacks, 0, "{what}");
            for (single, w8a8_env, truncate, replay) in [
                (false, Some("0"), true, "resident_bf16"),
                (false, None, false, "resident_online_w8a8"),
                (true, None, false, "single_auto"),
            ] {
                let what = format!("{what} {replay}");
                let (frame, rcpt, latent) = render(
                    DenoisePrecision::Auto,
                    single,
                    w8a8_env,
                    truncate,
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
        let sigmas = plan.sigmas(5.0);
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
    let sigmas = exact_plan.sigmas(5.0);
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
        let _env = EnvGuard::set(&[("VESPERFORGE_MOSS_BF16_FUSED", None)]);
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
            assert_eq!(shared.1, plan.route, "{route_name} {precision}");
            let fresh = match precision {
                ImagePrecision::Exact => exact.clone(),
                ImagePrecision::Auto => auto.clone(),
                _ => render(&mut open(route, plan.route), plan, &[]),
            };
            assert!(shared == fresh, "{route_name} {precision}: pixels");
            let expected_dtypes = if precision == ImagePrecision::Exact
                && opened_dtypes[0] == SafetensorsDType::I8
            {
                [SafetensorsDType::BF16; 4]
            } else {
                opened_dtypes
            };
            assert_eq!(block_dtypes(&resident), expected_dtypes, "{route_name} {precision}: resident weights");
        }
        exact_images.push(exact.0);
    }
    assert!(exact_images[0] == exact_images[1], "exact pixels depend on the route");

    let _env = EnvGuard::set(&[("VESPERFORGE_MOSS_BF16_FUSED", None)]);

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
}

// Interleaved OwnedMossRuns on the same resident model must keep immutable per-run weight snapshots:
// pausing an auto (online int8_convrot) run mid-step while an exact run restores BF16 weights must
// keep both runs bit-exact against standalone models.
#[test]
fn interleaved_owned_runs_isolate_online_convrot_and_exact_snapshots() {
    let _serial = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("VESPERFORGE_MOSS_BF16_FUSED", None), ("VESPERFORGE_MOSS_W8A8", None)]);
    let tmp = TempDirGuard::new("moss_interleaved_snapshots");
    let (hidden, text_in) = (256usize, 256usize);
    let dit = tmp.path("dit.safetensors");
    let vae = tmp.path("vae.safetensors");
    build_synthetic_checkpoint(&dit, &vae, 4, hidden, 128, 512, text_in, 128, false, [0.0; 3]);

    let pos_cond = deterministic_vec(4 * text_in, 811, 0.25);
    let neg_cond = deterministic_vec(4 * text_in, 812, 0.25);
    let cond = MossConditioning::from_synthetic_bf16(
        &pos_cond,
        4,
        text_in as i32,
        Some((&neg_cond, 4, text_in as i32)),
    )
    .unwrap();
    let sigmas = [1.0f32, 0.65, 0.30, 0.0];
    let make_req = |precision| MossRunRequest {
        sigmas: Some(&sigmas),
        sampler: MossSampler::Euler,
        precision,
        seed: 42,
        width: 128,
        height: 128,
        guidance: 3.0,
        skip_unconditional: None,
        noise: None,
        dump: None,
        loras: &[],
    };

    // Standalone references for auto and exact.
    let standalone = |precision| {
        let opts = DenoiseOptions { route: DenoiseRoute::Paired, precision, ..Default::default() };
        let mut model = MossModel::open(&dit, Some(&vae), opts).unwrap();
        let req = make_req(precision);
        let mut run = model.start_run(&req, &cond).unwrap();
        while !run.advance(2).unwrap().done {}
        bits(&run.take_rgb_f32().unwrap().2)
    };
    let ref_auto = standalone(DenoisePrecision::Auto);
    let ref_exact = standalone(DenoisePrecision::Exact);

    let opts = DenoiseOptions {
        route: DenoiseRoute::Paired,
        precision: DenoisePrecision::Auto,
        ..Default::default()
    };
    let resident = Rc::new(RefCell::new(MossModel::open(&dit, Some(&vae), opts).unwrap()));
    let auto_req = make_req(DenoisePrecision::Auto);
    let exact_req = make_req(DenoisePrecision::Exact);

    // Start run A (auto / online int8_convrot) and pause halfway through step 0.
    let mut run_a = MossModel::start_owned_run(Rc::clone(&resident), &auto_req, &cond).unwrap();
    let prog_a0 = run_a.advance(2).unwrap();
    assert!(!prog_a0.done, "run A must pause mid-step");

    // Start run B (exact) on the same resident model, restoring BF16 weights and pausing mid-step.
    let mut run_b = MossModel::start_owned_run(Rc::clone(&resident), &exact_req, &cond).unwrap();
    let prog_b0 = run_b.advance(2).unwrap();
    assert!(!prog_b0.done, "run B must pause mid-step");

    // Reverse interleaving: while run B (exact) is still active and paused, start run C (auto).
    // C must receive its own online int8_convrot snapshot without mutating the BF16 model weights B reads.
    let mut run_c = MossModel::start_owned_run(Rc::clone(&resident), &auto_req, &cond).unwrap();
    let prog_c0 = run_c.advance(2).unwrap();
    assert!(!prog_c0.done, "run C must pause mid-step");

    // Finish B, C and A; each must match its standalone reference bit-for-bit.
    while !run_b.advance(2).unwrap().done {}
    let pixels_b = bits(&run_b.take_rgb_f32().unwrap().2);
    drop(run_b);
    assert_eq!(pixels_b, ref_exact, "interleaved exact run B must match standalone exact bit-for-bit");

    while !run_c.advance(2).unwrap().done {}
    let pixels_c = bits(&run_c.take_rgb_f32().unwrap().2);
    drop(run_c);
    assert_eq!(pixels_c, ref_auto, "reverse-interleaved auto run C must match standalone auto bit-for-bit");

    // Resume run A to completion: it must still read its immutable int8_convrot snapshot.
    while !run_a.advance(2).unwrap().done {}
    let pixels_a = bits(&run_a.take_rgb_f32().unwrap().2);
    drop(run_a);
    assert_eq!(pixels_a, ref_auto, "resumed auto run A must match standalone auto bit-for-bit");

    // After B drops, a subsequent auto run D re-quantizes the resident model and matches standalone auto.
    let mut run_d = MossModel::start_owned_run(Rc::clone(&resident), &auto_req, &cond).unwrap();
    while !run_d.advance(2).unwrap().done {}
    let pixels_d = bits(&run_d.take_rgb_f32().unwrap().2);
    assert_eq!(pixels_d, ref_auto, "subsequent auto run D must match standalone auto bit-for-bit");
}

// A failed multi-target LoRA swap (target 1 succeeds, target 2 produces a non-finite scale during
// online int8_convrot quantization) must abort its staged transaction in O(1) without rereading
// the previous LoRA file, leaving no partial target-1 contamination on a subsequent no-LoRA run.
#[test]
fn failed_multi_target_lora_rolls_back_online_convrot_weights() {
    let _serial = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("VESPERFORGE_MOSS_BF16_FUSED", None), ("VESPERFORGE_MOSS_W8A8", None)]);
    let tmp = TempDirGuard::new("moss_lora_rollback");
    let (hidden, text_in) = (256usize, 256usize);
    let dit = tmp.path("dit.safetensors");
    let vae = tmp.path("vae.safetensors");
    build_synthetic_checkpoint(&dit, &vae, 2, hidden, 128, 512, text_in, 128, false, [0.0; 3]);

    // Previous LoRA modifies only layer 1, then gets deleted from disk before the bad swap.
    let prev_lora_path = tmp.path("prev_layer1.safetensors");
    write_safetensors(
        &prev_lora_path,
        vec![TensorSpec {
            name: "layers.1.proj.o.diff",
            dtype: "F32",
            shape: vec![hidden, hidden],
            bytes: make_f32_bytes(&deterministic_vec(hidden * hidden, 820, 0.10)),
        }],
    );
    let prev_lora = [MossLoraLayer {
        path: prev_lora_path.to_string_lossy().into_owned(),
        scale: 1.0,
    }];

    let mut bad_diff = deterministic_vec(hidden * hidden, 822, 0.05);
    bad_diff[0] = f32::NAN;
    let bad_lora_path = tmp.path("bad_multi_target.safetensors");
    write_safetensors(
        &bad_lora_path,
        vec![
            TensorSpec {
                name: "layers.0.proj.o.diff",
                dtype: "F32",
                shape: vec![hidden, hidden],
                bytes: make_f32_bytes(&deterministic_vec(hidden * hidden, 821, 0.25)),
            },
            TensorSpec {
                name: "layers.1.proj.o.diff",
                dtype: "F32",
                shape: vec![hidden, hidden],
                bytes: make_f32_bytes(&bad_diff),
            },
        ],
    );
    let bad_lora = [MossLoraLayer {
        path: bad_lora_path.to_string_lossy().into_owned(),
        scale: 1.0,
    }];

    let pos_cond = deterministic_vec(4 * text_in, 823, 0.25);
    let neg_cond = deterministic_vec(4 * text_in, 824, 0.25);
    let cond = MossConditioning::from_synthetic_bf16(
        &pos_cond,
        4,
        text_in as i32,
        Some((&neg_cond, 4, text_in as i32)),
    )
    .unwrap();
    let sigmas = [1.0f32, 0.65, 0.30, 0.0];
    let clean_req = MossRunRequest {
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
        loras: &[],
    };

    let opts = DenoiseOptions {
        route: DenoiseRoute::Paired,
        precision: DenoisePrecision::Auto,
        ..Default::default()
    };
    let mut model = MossModel::open(&dit, Some(&vae), opts).unwrap();
    // Only NAX GPUs quantize block weights online to I8 and reject non-finite scales at LoRA swap time.
    if model.weight_dtype("layers.0.proj.o.weight").unwrap() != SafetensorsDType::I8 {
        return;
    }

    let run_clean = |m: &mut MossModel| {
        let mut r = m.start_run(&clean_req, &cond).unwrap();
        while !r.advance(DEFAULT_MOSS_MAX_BLOCKS).unwrap().done {}
        bits(&r.take_rgb_f32().unwrap().2)
    };
    let baseline = run_clean(&mut model);

    // Load previous layer-1 LoRA, release its lease, and delete the file from disk.
    {
        let _prev_lease = model.set_loras(&prev_lora).unwrap();
    }
    fs::remove_file(&prev_lora_path).unwrap();

    // Attempt to swap to the failing two-target LoRA; abort must discard staged weights without rereading prev_lora.
    let err = match model.set_loras(&bad_lora) {
        Ok(_) => panic!("non-finite second LoRA target must fail online convrot quantization"),
        Err(err) => err,
    };
    assert!(
        err.to_string().contains("Non-finite scale"),
        "unexpected error: {err}"
    );

    // Switch back to no-LoRA auto: layer 0 was never in prev_lora's touched set, so any leakage would fail here.
    let after_failed_swap = run_clean(&mut model);
    assert_eq!(
        after_failed_swap, baseline,
        "no-LoRA run after failed multi-target LoRA swap must match clean baseline bit-for-bit"
    );
}

#[test]
fn moss_open_lazy_fd_streaming_zero_ulp_toctou_and_lora_roundtrip() {
    let _serial = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDirGuard::new("moss_lazy_fd_stream");
    let (num_layers, hidden, text_in) = (4usize, 256usize, 64usize);
    let dit = tmp.path("dit.safetensors");
    let vae = tmp.path("vae.safetensors");
    build_synthetic_checkpoint(&dit, &vae, num_layers, hidden, 128, 256, text_in, 128, false, [0.0; 3]);

    let pos_cond = deterministic_vec(4 * text_in, 901, 0.25);
    let neg_cond = deterministic_vec(4 * text_in, 902, 0.25);
    let cond = MossConditioning::from_synthetic_f32(
        &pos_cond,
        4,
        text_in as i32,
        Some((&neg_cond, 4, text_in as i32)),
    )
    .unwrap();
    let sigmas = [1.0f32, 0.5, 0.0];
    let opts = DenoiseOptions {
        route: DenoiseRoute::Paired,
        precision: DenoisePrecision::Exact,
        ..Default::default()
    };

    let run_clean = |m: &mut MossModel| {
        let req = MossRunRequest {
            sigmas: Some(&sigmas),
            sampler: MossSampler::Euler,
            precision: DenoisePrecision::Exact,
            seed: 99,
            width: 32,
            height: 32,
            guidance: 3.0,
            skip_unconditional: None,
            noise: None,
            dump: None,
            loras: &[],
        };
        let mut r = m.start_run(&req, &cond).unwrap();
        while !r.advance(2).unwrap().done {}
        bits(&r.take_rgb_f32().unwrap().2)
    };

    // 1) Full-resident baseline.
    let baseline = {
        let _env = EnvGuard::set(&[("VESPERFORGE_MOSS_RESIDENT_LAYERS", Some("4"))]);
        let mut full = MossModel::open(&dit, Some(&vae), opts).unwrap();
        assert_eq!(full.resident_dit_layers(), num_layers);
        run_clean(&mut full)
    };

    // 2) Streamed r=0 via lazy FD: open, then unlink/replace path on disk (TOCTOU test).
    let mut streamed = {
        let _env = EnvGuard::set(&[("VESPERFORGE_MOSS_RESIDENT_LAYERS", Some("0"))]);
        MossModel::open(&dit, Some(&vae), opts).unwrap()
    };
    assert_eq!(streamed.resident_dit_layers(), 0);
    assert_eq!(
        streamed.weight_dtype("layers.2.proj.o.weight").unwrap(),
        SafetensorsDType::BF16
    );
    let (_, orig_o) = streamed.read_weight_f32("layers.2.proj.o.weight").unwrap();

    // Unlink and overwrite the path on disk with garbage; the pinned FD must keep serving the original inode.
    fs::remove_file(&dit).unwrap();
    fs::write(&dit, b"corrupted replacement bytes").unwrap();

    let streamed_out = run_clean(&mut streamed);
    assert_eq!(
        streamed_out, baseline,
        "lazy-fd r=0 streamed output after path replacement must match full-resident at 0-ULP"
    );

    // 3) LoRA round-trip (None -> LoRA -> None) on streamed model.
    let lora_path = tmp.path("stream_lora.safetensors");
    write_safetensors(
        &lora_path,
        vec![TensorSpec {
            name: "layers.2.proj.o.diff",
            dtype: "F32",
            shape: vec![hidden, hidden],
            bytes: make_f32_bytes(&deterministic_vec(hidden * hidden, 905, 0.05)),
        }],
    );
    let lora = [MossLoraLayer {
        path: lora_path.to_string_lossy().into_owned(),
        scale: 1.0,
    }];
    let lora_out = {
        let _env = EnvGuard::set(&[("VESPERFORGE_MOSS_RESIDENT_LAYERS", Some("0"))]);
        let req = MossRunRequest {
            sigmas: Some(&sigmas),
            sampler: MossSampler::Euler,
            precision: DenoisePrecision::Exact,
            seed: 99,
            width: 32,
            height: 32,
            guidance: 3.0,
            skip_unconditional: None,
            noise: None,
            dump: None,
            loras: &lora,
        };
        let mut r = streamed.start_run(&req, &cond).unwrap();
        while !r.advance(2).unwrap().done {}
        bits(&r.take_rgb_f32().unwrap().2)
    };
    assert_ne!(lora_out, baseline, "LoRA must change denoised output");

    let restored_out = {
        let _env = EnvGuard::set(&[("VESPERFORGE_MOSS_RESIDENT_LAYERS", Some("0"))]);
        run_clean(&mut streamed)
    };
    assert_eq!(
        restored_out, baseline,
        "LoRA -> None round-trip on streamed model must restore 0-ULP baseline"
    );
    let (_, restored_o) = streamed.read_weight_f32("layers.2.proj.o.weight").unwrap();
    assert_eq!(bits(&restored_o), bits(&orig_o));

    // 4) Deterministic (NAX-independent) full exact restore with a single-layer LoRA:
    //    (a) success path preserves r=0 streaming on untouched layers and matches full-resident at 0-ULP;
    //    (b) mid-restore adapter factor read failure rolls back atomically, keeping the active LoRA
    //        variant's weights, streaming state, and output intact (never degrading to bare weights).
    let dit_lora_restore = tmp.path("dit_lora_restore.safetensors");
    build_synthetic_checkpoint(
        &dit_lora_restore,
        &vae,
        num_layers,
        hidden,
        128,
        256,
        text_in,
        128,
        false,
        [0.0; 3],
    );
    let exact_lora_req = MossRunRequest {
        sigmas: Some(&sigmas),
        sampler: MossSampler::Euler,
        precision: DenoisePrecision::Exact,
        seed: 99,
        width: 32,
        height: 32,
        guidance: 3.0,
        skip_unconditional: None,
        noise: None,
        dump: None,
        loras: &lora,
    };
    let full_lora_ref = {
        let _env = EnvGuard::set(&[
            ("VESPERFORGE_MOSS_W8A8", Some("0")),
            ("VESPERFORGE_MOSS_RESIDENT_LAYERS", Some("4")),
        ]);
        let mut full = MossModel::open(&dit_lora_restore, Some(&vae), opts).unwrap();
        let mut r = full.start_run(&exact_lora_req, &cond).unwrap();
        while !r.advance(2).unwrap().done {}
        bits(&r.take_rgb_f32().unwrap().2)
    };
    assert_eq!(lora_out, full_lora_ref, "streamed r=0 LoRA output must match full-resident LoRA");

    let mut restored_model = {
        let _env = EnvGuard::set(&[
            ("VESPERFORGE_MOSS_W8A8", Some("0")),
            ("VESPERFORGE_MOSS_RESIDENT_LAYERS", Some("0")),
        ]);
        MossModel::open(&dit_lora_restore, Some(&vae), opts).unwrap()
    };
    {
        let _env = EnvGuard::set(&[
            ("VESPERFORGE_MOSS_W8A8", Some("0")),
            ("VESPERFORGE_MOSS_RESIDENT_LAYERS", Some("0")),
        ]);
        let _lease = restored_model.set_loras(&lora).unwrap();
    }
    assert_eq!(restored_model.resident_dit_layers(), 0);
    let (_, lora_weight_before) = restored_model
        .read_weight_f32("layers.2.proj.o.weight")
        .unwrap();

    // (a) Deterministic full exact restore with active single-layer LoRA.
    {
        let _env = EnvGuard::set(&[
            ("VESPERFORGE_MOSS_W8A8", Some("0")),
            ("VESPERFORGE_MOSS_RESIDENT_LAYERS", Some("0")),
        ]);
        restored_model.restore_exact_weights().unwrap();
    }
    assert_eq!(
        restored_model.resident_dit_layers(),
        0,
        "full exact restore with single-layer LoRA must preserve r=0 streaming on untouched layers"
    );
    let (_, lora_weight_after_ok) = restored_model
        .read_weight_f32("layers.2.proj.o.weight")
        .unwrap();
    assert_eq!(bits(&lora_weight_after_ok), bits(&lora_weight_before));
    let restored_lora_out = {
        let _env = EnvGuard::set(&[
            ("VESPERFORGE_MOSS_W8A8", Some("0")),
            ("VESPERFORGE_MOSS_RESIDENT_LAYERS", Some("0")),
        ]);
        let mut r = restored_model.start_run(&exact_lora_req, &cond).unwrap();
        while !r.advance(2).unwrap().done {}
        bits(&r.take_rgb_f32().unwrap().2)
    };
    assert_eq!(
        restored_lora_out, full_lora_ref,
        "full exact restore with single-layer LoRA must match full-resident Exact + LoRA at 0-ULP"
    );

    // (b) Inject mid-restore adapter factor read failure: replace lora_path with a valid safetensors
    // file missing `layers.2.proj.o.diff` so `open_lora_sources` and `begin_exact_restore_lazy_fd`
    // both succeed and `load_dit_tensor` fails mid-transaction.
    let saved_lora_bytes = fs::read(&lora_path).unwrap();
    write_safetensors(
        &lora_path,
        vec![TensorSpec {
            name: "unrelated.tensor",
            dtype: "F32",
            shape: vec![1],
            bytes: make_f32_bytes(&[1.0]),
        }],
    );
    {
        let _env = EnvGuard::set(&[
            ("VESPERFORGE_MOSS_W8A8", Some("0")),
            ("VESPERFORGE_MOSS_RESIDENT_LAYERS", Some("0")),
        ]);
        let err = restored_model
            .restore_exact_weights()
            .expect_err("mid-restore missing LoRA factor must fail");
        assert!(
            !err.to_string().is_empty(),
            "mid-restore failure must return an informative error"
        );
    }
    assert_eq!(
        restored_model.resident_dit_layers(),
        0,
        "failed mid-restore must preserve r=0 streaming state"
    );
    let (_, lora_weight_after_fail) = restored_model
        .read_weight_f32("layers.2.proj.o.weight")
        .unwrap();
    assert_eq!(
        bits(&lora_weight_after_fail),
        bits(&lora_weight_before),
        "failed mid-restore must keep original LoRA-fused weight instead of bare pristine weight"
    );
    // Restore file bytes so `set_loras` hashes the same VariantKey (lease Hit without reloading);
    // if the failed restore had leaked bare weights, this run would produce `baseline` instead of `full_lora_ref`.
    fs::write(&lora_path, &saved_lora_bytes).unwrap();
    let after_fail_out = {
        let _env = EnvGuard::set(&[
            ("VESPERFORGE_MOSS_W8A8", Some("0")),
            ("VESPERFORGE_MOSS_RESIDENT_LAYERS", Some("0")),
        ]);
        let mut r = restored_model.start_run(&exact_lora_req, &cond).unwrap();
        while !r.advance(2).unwrap().done {}
        bits(&r.take_rgb_f32().unwrap().2)
    };
    assert_eq!(
        after_fail_out, full_lora_ref,
        "output after failed mid-restore must still match active LoRA variant (not bare weights)"
    );
}

#[test]
fn moss_paired_precast_exact_restore_with_resident_layer_lora() {
    let _serial = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDirGuard::new("moss_precast_resident_lora");
    let (num_layers, hidden, text_in) = (4usize, 256usize, 64usize);
    let dit = tmp.path("dit.safetensors");
    let vae = tmp.path("vae.safetensors");
    build_synthetic_checkpoint(
        &dit,
        &vae,
        num_layers,
        hidden,
        128,
        256,
        text_in,
        128,
        false,
        [0.0; 3],
    );

    let lora_path = tmp.path("resident_layer0_lora.safetensors");
    write_safetensors(
        &lora_path,
        vec![TensorSpec {
            name: "layers.0.proj.o.diff",
            dtype: "F32",
            shape: vec![hidden, hidden],
            bytes: make_f32_bytes(&deterministic_vec(hidden * hidden, 941, 0.05)),
        }],
    );
    let lora = [MossLoraLayer {
        path: lora_path.to_string_lossy().into_owned(),
        scale: 1.0,
    }];

    let pos_cond = deterministic_vec(4 * text_in, 942, 0.25);
    let neg_cond = deterministic_vec(4 * text_in, 943, 0.25);
    let cond = MossConditioning::from_synthetic_f32(
        &pos_cond,
        4,
        text_in as i32,
        Some((&neg_cond, 4, text_in as i32)),
    )
    .unwrap();
    let sigmas = [1.0f32, 0.5, 0.0];
    let opts = DenoiseOptions {
        route: DenoiseRoute::PairedPrecast,
        precision: DenoisePrecision::Exact,
        ..Default::default()
    };
    let req = MossRunRequest {
        sigmas: Some(&sigmas),
        sampler: MossSampler::Euler,
        precision: DenoisePrecision::Exact,
        seed: 77,
        width: 32,
        height: 32,
        guidance: 3.0,
        skip_unconditional: None,
        noise: None,
        dump: None,
        loras: &lora,
    };

    let _env = EnvGuard::set(&[
        ("VESPERFORGE_MOSS_W8A8", Some("0")),
        ("VESPERFORGE_MOSS_RESIDENT_LAYERS", Some("1")),
    ]);
    let mut model = MossModel::open(&dit, Some(&vae), opts).unwrap();
    assert_eq!(model.resident_dit_layers(), 1);
    assert!(model.precast_f32());

    {
        let _lease = model.set_loras(&lora).unwrap();
    }
    assert_eq!(model.resident_dit_layers(), 1);
    assert_eq!(
        model.weight_dtype("layers.0.proj.o.weight").unwrap(),
        SafetensorsDType::F32
    );
    let (_, before_w) = model.read_weight_f32("layers.0.proj.o.weight").unwrap();
    let before_out = {
        let mut r = model.start_run(&req, &cond).unwrap();
        while !r.advance(2).unwrap().done {}
        bits(&r.take_rgb_f32().unwrap().2)
    };

    // Full exact restore with active LoRA on resident layer 0 must succeed and preserve
    // the fused FP32 weight and streaming split bit-for-bit.
    model.restore_exact_weights().unwrap();
    assert_eq!(model.resident_dit_layers(), 1);
    assert_eq!(
        model.weight_dtype("layers.0.proj.o.weight").unwrap(),
        SafetensorsDType::F32
    );
    let (_, after_w) = model.read_weight_f32("layers.0.proj.o.weight").unwrap();
    assert_eq!(
        bits(&after_w),
        bits(&before_w),
        "restored resident FP32 LoRA weight must match pre-restore weight at 0-ULP"
    );
    let after_out = {
        let mut r = model.start_run(&req, &cond).unwrap();
        while !r.advance(2).unwrap().done {}
        bits(&r.take_rgb_f32().unwrap().2)
    };
    assert_eq!(
        after_out, before_out,
        "denoised output after PairedPrecast exact restore with resident-layer LoRA must match at 0-ULP"
    );
}
