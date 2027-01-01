use std::{collections::BTreeMap, fs, path::Path, process::Command};

use serde_json::{Value, json};
use vesperforge::{
    nemochonk_loader::{
        DENSE_FFN_QSCALE_SUFFIXES, DENSE_FFN_SUBLAYER_SUFFIXES, DSA_QSCALE_SUFFIXES,
        DSA_SUBLAYER_SUFFIXES, FoldedBlock, GDP_SUBLAYER_SUFFIXES, MOE_CORE_SUFFIXES,
        NemoChonkParams, REQUIRED_TRUNK_TOP_LEVEL_KEYS, RoutedExpertStorage,
        SHARED_EXPERT_QSCALE_SUFFIXES, dequant_fp8_e4m3, f32_to_bf16_rne, validate_weight_map,
    },
    quant_config::{OqhConfig, QuantSpec, Quantization, TrellisCode},
};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 16) as u32
    }

    fn next_unit_f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32 / (1u32 << 24) as f32).clamp(1e-6, 1.0 - 1e-6)
    }

    fn next_gaussian(&mut self) -> f32 {
        let u1 = self.next_unit_f32();
        let u2 = self.next_unit_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

fn write_safetensors(path: &Path, tensors: &[(String, &str, Vec<usize>, Vec<u8>)]) {
    let mut header_map = serde_json::Map::new();
    header_map.insert("__metadata__".into(), json!({"format": "pt"}));
    let mut offset = 0usize;
    for (name, dtype, shape, data) in tensors {
        header_map.insert(
            name.clone(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + data.len()],
            }),
        );
        offset += data.len();
    }
    let mut header_json = serde_json::to_vec(&Value::Object(header_map)).unwrap();
    header_json.resize(header_json.len().next_multiple_of(8), b' ');
    let mut out = Vec::with_capacity(8 + header_json.len() + offset);
    out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_json);
    for (_, _, _, data) in tensors {
        out.extend_from_slice(data);
    }
    fs::write(path, out).unwrap();
}

fn bf16_bytes(rng: &mut Rng, count: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(count * 2);
    for _ in 0..count {
        let bits = f32_to_bf16_rne(rng.next_gaussian() * 0.25);
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    bytes
}

fn prescaled_fp8_pair(rng: &mut Rng, rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let blocks = cols / 32;
    let mut w_bytes = Vec::with_capacity(rows * cols * 2);
    let mut s_bytes = Vec::with_capacity(rows * blocks * 4);
    for _ in 0..rows {
        for _ in 0..blocks {
            let qscale = 2.0f32.powi(-((rng.next_u32() % 6) as i32 + 8));
            s_bytes.extend_from_slice(&qscale.to_le_bytes());
            for _ in 0..32 {
                let raw = rng.next_u32();
                let code = if (raw & 1) != 0 { 0x80u8 } else { 0x00u8 } | (((raw >> 1) % 0x7eu32) as u8);
                let bf16 = f32_to_bf16_rne(dequant_fp8_e4m3(code) * qscale);
                w_bytes.extend_from_slice(&bf16.to_le_bytes());
            }
        }
    }
    (w_bytes, s_bytes)
}

fn quantize_e2m1_nibble(v: f32) -> u8 {
    let sign = if v.is_sign_negative() { 8u8 } else { 0u8 };
    let mag = v.abs();
    const MAGS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mut best = 0u8;
    let mut best_d = f32::INFINITY;
    for (idx, &m) in MAGS.iter().enumerate() {
        let d = (mag - m).abs();
        if d < best_d {
            best_d = d;
            best = idx as u8;
        }
    }
    sign | best
}

fn mxfp4_expert(rng: &mut Rng, rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let blocks = cols / 32;
    let mut w_bytes = Vec::with_capacity(rows * (cols / 2));
    let mut s_bytes = Vec::with_capacity(rows * blocks);
    for _ in 0..rows {
        for _ in 0..blocks {
            let mut vals = [0.0f32; 32];
            let mut max_abs = 0.0f32;
            for v in &mut vals {
                *v = rng.next_gaussian() * 0.25;
                max_abs = max_abs.max(v.abs());
            }
            let raw_exp = if max_abs > 0.0 {
                (max_abs / 6.0).log2().ceil() as i32
            } else {
                -8
            };
            let ue8m0 = (raw_exp + 127).clamp(1, 254) as u8;
            let scale = f32::from_bits((ue8m0 as u32) << 23);
            s_bytes.push(ue8m0);
            for j in 0..16 {
                let lo = quantize_e2m1_nibble(vals[2 * j] / scale);
                let hi = quantize_e2m1_nibble(vals[2 * j + 1] / scale);
                w_bytes.push(lo | (hi << 4));
            }
        }
    }
    (w_bytes, s_bytes)
}

fn build_synthetic_checkpoint(root: &Path) -> NemoChonkParams {
    let params_json = json!({
        "dim": 256,
        "n_layers": 8,
        "head_dim": 64,
        "hidden_dim": 256,
        "n_heads": 4,
        "n_kv_heads": 2,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 256,
        "tied_embeddings": false,
        "max_position_embeddings": 1048576,
        "nope": "true",
        "hybrid_layer_pattern": "M-M*EMEM",
        "layer_naming_convention": "v2",
        "ffn_type": "clamped_relu_squared",
        "squared_relu_tanh_clamp_scale": 10.0,
        "unemb_logits_in_fp32": true,
        "dsa": {
            "topk": 64,
            "n_heads": 4,
            "head_dim": 64,
            "rope_head_dim": 32,
            "match_nope": true,
            "ssmax_scaling": true,
            "norm_eps": 1e-5,
            "sharing": "off,off,off,full,off,off,off,off",
            "fp8_indexer": true,
            "fp8_kv_cache": true
        },
        "gdp": {
            "n_qk_heads": 4,
            "n_v_heads": 4,
            "qk_head_dim": 64,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "sigmoid",
            "decay": { "activation": "softplus", "lower_bound": null },
            "num_householder": 2
        },
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 2.5,
            "expert_hidden_dim": 256,
            "num_shared_experts": 1,
            "expert_latent_dim": 256,
            "expert_latent_rms_norm": true,
            "shortcut_moe_pos1": true,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "after_bias",
            "use_load_balancing_bias": true,
            "router_bias_space": "score"
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": true,
                "write_init_scale": 0.1,
                "retention": { "init": 0.9, "max_forget": 0.999 }
            }
        },
        "quantization": {
            "qscheme_act": "block",
            "qformat_weight": "fp8_e4m3",
            "qdynamic_act": true,
            "qscheme_weight": "block",
            "use_ue8m0_for_qscales": true,
            "block_size_out": 1,
            "block_size_in": 32,
            "quantize_kv_a": false,
            "qformat_act": "fp8_e4m3",
            "quantize_attn_projections": true,
            "quantize_indexer_q_projection": true
        }
    })
    .to_string();

    fs::write(root.join("params.json"), &params_json).unwrap();
    fs::write(root.join("tekken.json"), r#"{"config":{"vocab_size":256}}"#).unwrap();
    let params = NemoChonkParams::from_json_str(&params_json).unwrap();
    let blocks = params.fold_blocks().unwrap();
    let mut rng = Rng::new(0x9876_5432_10fe_dcba);
    let mut tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();

    for key in REQUIRED_TRUNK_TOP_LEVEL_KEYS {
        let shape = if key.contains("read_logit") || key == "norm.weight" {
            vec![256]
        } else {
            vec![256, 256]
        };
        let count: usize = shape.iter().product();
        tensors.push((key.to_owned(), "BF16", shape, bf16_bytes(&mut rng, count)));
    }

    let push_qscales = |out: &mut Vec<(String, &str, Vec<usize>, Vec<u8>)>,
                        layer: usize,
                        qscales: &[&str],
                        rng: &mut Rng| {
        for &qs in qscales {
            let stem = qs.strip_suffix(".qscale_weight").unwrap();
            let (wb, sb) = prescaled_fp8_pair(rng, 64, 256);
            out.push((format!("layers.{layer}.{stem}.weight"), "BF16", vec![64, 256], wb));
            out.push((format!("layers.{layer}.{qs}"), "F32", vec![64, 8], sb));
        }
    };
    let push_regular = |out: &mut Vec<(String, &str, Vec<usize>, Vec<u8>)>,
                        layer: usize,
                        suffixes: &[&str],
                        qscales: &[&str],
                        rng: &mut Rng| {
        let skip: Vec<String> = qscales
            .iter()
            .map(|q| format!("{}.weight", q.strip_suffix(".qscale_weight").unwrap()))
            .collect();
        for &s in suffixes {
            if skip.iter().any(|w| w == s) {
                continue;
            }
            let shape = if s.ends_with(".weight") { vec![64, 256] } else { vec![64] };
            let count: usize = shape.iter().product();
            out.push((format!("layers.{layer}.{s}"), "BF16", shape, bf16_bytes(rng, count)));
        }
    };

    for block in blocks {
        match block {
            FoldedBlock::GdpDense { gdp_sublayer, ffn_sublayer } => {
                push_regular(&mut tensors, gdp_sublayer, &GDP_SUBLAYER_SUFFIXES, &[], &mut rng);
                push_regular(
                    &mut tensors,
                    ffn_sublayer,
                    &DENSE_FFN_SUBLAYER_SUFFIXES,
                    &DENSE_FFN_QSCALE_SUFFIXES,
                    &mut rng,
                );
                push_qscales(&mut tensors, ffn_sublayer, &DENSE_FFN_QSCALE_SUFFIXES, &mut rng);
            }
            FoldedBlock::GdpOnly { gdp_sublayer } => {
                push_regular(&mut tensors, gdp_sublayer, &GDP_SUBLAYER_SUFFIXES, &[], &mut rng);
            }
            FoldedBlock::DsaMoe { sublayer, .. } => {
                push_regular(
                    &mut tensors,
                    sublayer,
                    &DSA_SUBLAYER_SUFFIXES,
                    &DSA_QSCALE_SUFFIXES,
                    &mut rng,
                );
                push_qscales(&mut tensors, sublayer, &DSA_QSCALE_SUFFIXES, &mut rng);
                push_regular(
                    &mut tensors,
                    sublayer,
                    &MOE_CORE_SUFFIXES,
                    &SHARED_EXPERT_QSCALE_SUFFIXES,
                    &mut rng,
                );
                push_qscales(&mut tensors, sublayer, &SHARED_EXPERT_QSCALE_SUFFIXES, &mut rng);
                for e in 0..params.moe.num_experts {
                    for role in ["w1", "w2"] {
                        let (wb, sb) = mxfp4_expert(&mut rng, 256, 256);
                        tensors.push((format!("layers.{sublayer}.experts.{e}.{role}.weight"), "U8", vec![256, 128], wb));
                        tensors.push((format!("layers.{sublayer}.experts.{e}.{role}.weight_scale"), "U8", vec![256, 8], sb));
                    }
                }
            }
            FoldedBlock::GdpMoe { sublayer, .. } => {
                push_regular(&mut tensors, sublayer, &GDP_SUBLAYER_SUFFIXES, &[], &mut rng);
                push_regular(
                    &mut tensors,
                    sublayer,
                    &MOE_CORE_SUFFIXES,
                    &SHARED_EXPERT_QSCALE_SUFFIXES,
                    &mut rng,
                );
                push_qscales(&mut tensors, sublayer, &SHARED_EXPERT_QSCALE_SUFFIXES, &mut rng);
                for e in 0..params.moe.num_experts {
                    for role in ["w1", "w2"] {
                        let (wb, sb) = mxfp4_expert(&mut rng, 256, 256);
                        tensors.push((format!("layers.{sublayer}.experts.{e}.{role}.weight"), "U8", vec![256, 128], wb));
                        tensors.push((format!("layers.{sublayer}.experts.{e}.{role}.weight_scale"), "U8", vec![256, 8], sb));
                    }
                }
            }
        }
    }

    tensors.push((
        "vision_encoder.blocks.0.weight".into(),
        "BF16",
        vec![16, 16],
        bf16_bytes(&mut rng, 256),
    ));

    let shard = "consolidated-00001-of-00001.safetensors";
    write_safetensors(&root.join(shard), &tensors);
    let mut weight_map = BTreeMap::new();
    let mut total_size = 0usize;
    for (name, _, _, data) in &tensors {
        weight_map.insert(name.clone(), shard.to_owned());
        total_size += data.len();
    }
    fs::write(
        root.join("consolidated.safetensors.index.json"),
        serde_json::to_vec_pretty(&json!({
            "metadata": { "total_size": total_size },
            "weight_map": weight_map,
        }))
        .unwrap(),
    )
    .unwrap();
    params
}

#[test]
fn cli_nemochonk_quantize_oq3h_and_oq3e() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    build_synthetic_checkpoint(&src);

    let oq3h_out = dir.path().join("oq3h");
    let status = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
        .args(["quantize", "--model"])
        .arg(&src)
        .arg("--out")
        .arg(&oq3h_out)
        .args(["--recipe", "oq3h", "--verify"])
        .output()
        .unwrap();
    assert!(
        status.status.success(),
        "oq3h CLI failed: {}",
        String::from_utf8_lossy(&status.stderr)
    );
    assert_eq!(
        fs::read(oq3h_out.join("tekken.json")).unwrap(),
        fs::read(src.join("tekken.json")).unwrap()
    );
    let oq3h_params = NemoChonkParams::from_file(&oq3h_out.join("params.json")).unwrap();
    let oq3h_index: Value =
        serde_json::from_slice(&fs::read(oq3h_out.join("model.safetensors.index.json")).unwrap()).unwrap();
    let oq3h_map: BTreeMap<String, String> =
        serde_json::from_value(oq3h_index["weight_map"].clone()).unwrap();
    let oq3h_plan = validate_weight_map(&oq3h_params, &oq3h_map).unwrap();
    assert_eq!(oq3h_plan.skipped_key_count, 0);
    assert!(oq3h_plan.expert_banks.iter().all(|b| b.storage == RoutedExpertStorage::OqhTrellis));
    let oq3h_cfg: Value =
        serde_json::from_slice(&fs::read(oq3h_out.join("config.json")).unwrap()).unwrap();
    let oq3h_quant = Quantization::from_config(&oq3h_cfg).unwrap();
    match oq3h_quant.oqh {
        Some(OqhConfig::V2 { tensors }) => {
            assert_eq!(tensors.get("layers.3.experts.w1"), Some(&TrellisCode::T3));
            assert_eq!(tensors.get("layers.5.experts.w2"), Some(&TrellisCode::T3));
        }
        other => panic!("expected OqhConfig::V2, got {other:?}"),
    }

    let oq3e_out = dir.path().join("oq3e");
    let status = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
        .args(["quantize", "--model"])
        .arg(&src)
        .arg("--out")
        .arg(&oq3e_out)
        .args(["--recipe", "oq3e", "--group-size", "128", "--verify"])
        .output()
        .unwrap();
    assert!(
        status.status.success(),
        "oq3e CLI failed: {}",
        String::from_utf8_lossy(&status.stderr)
    );
    assert_eq!(
        fs::read(oq3e_out.join("tekken.json")).unwrap(),
        fs::read(src.join("tekken.json")).unwrap()
    );
    let oq3e_params = NemoChonkParams::from_file(&oq3e_out.join("params.json")).unwrap();
    let oq3e_index: Value =
        serde_json::from_slice(&fs::read(oq3e_out.join("model.safetensors.index.json")).unwrap()).unwrap();
    let oq3e_map: BTreeMap<String, String> =
        serde_json::from_value(oq3e_index["weight_map"].clone()).unwrap();
    let oq3e_plan = validate_weight_map(&oq3e_params, &oq3e_map).unwrap();
    assert_eq!(oq3e_plan.skipped_key_count, 0);
    assert!(oq3e_plan.expert_banks.iter().all(|b| b.storage == RoutedExpertStorage::OqhAffine));
    let oq3e_cfg: Value =
        serde_json::from_slice(&fs::read(oq3e_out.join("config.json")).unwrap()).unwrap();
    let oq3e_quant = Quantization::from_config(&oq3e_cfg).unwrap();
    assert_eq!(
        oq3e_quant.resolve("layers.3.experts.w1"),
        Some(QuantSpec::affine(128, 3))
    );
    assert_eq!(
        oq3e_quant.resolve("layers.5.experts.w2"),
        Some(QuantSpec::affine(128, 3))
    );

    let dry_out = dir.path().join("dry");
    let dry = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
        .args(["quantize", "--model"])
        .arg(&src)
        .arg("--out")
        .arg(&dry_out)
        .args(["--recipe", "oq3h", "--dry-run"])
        .output()
        .unwrap();
    assert!(
        dry.status.success(),
        "dry-run CLI failed: {}",
        String::from_utf8_lossy(&dry.stderr)
    );
    assert!(!dry_out.exists());
}
