use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use serde_json::{Value, json};
use vesperforge::{
    moss_lora::sha256_bytes,
    nemochonk_loader::{
        DENSE_FFN_QSCALE_SUFFIXES, DENSE_FFN_SUBLAYER_SUFFIXES, DSA_QSCALE_SUFFIXES,
        DSA_SUBLAYER_SUFFIXES, FoldedBlock, GDP_SUBLAYER_SUFFIXES, MOE_CORE_SUFFIXES,
        NemoChonkParams, REQUIRED_TRUNK_TOP_LEVEL_KEYS, RoutedExpertStorage,
        SHARED_EXPERT_QSCALE_SUFFIXES, bf16_to_f32, dequant_fp8_e4m3, f32_to_bf16_rne,
        ue8m0_to_f32, validate_weight_map,
    },
    quant_config::{Mode, OqhConfig, QuantSpec, Quantization, TrellisCode},
    quantize::{
        self, Command, Options, Point, Recipe, Source, Stop, Target,
        nemochonk::{
            E2M1_LUT, MAX_TRELLIS_BEAM, check_rel_l2_bound, decode_e8m0, decode_fp4_e2m1,
            dequant_affine_3bit_matrix, dequant_mxfp4_matrix, dequant_t3_matrix,
            deterministic_isign, deterministic_osign, encode_t3_matrix, pack_affine_3bit_codes,
            project_t3_reference, quantize_affine_3bit_matrix, read_t3_tile, repack_t3,
            unpack_affine_3bit_codes, unpack_t3,
        },
    },
};

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "vf_quantize_nemochonk_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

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
        let u = (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32;
        u.clamp(1e-6, 1.0 - 1e-6)
    }

    fn next_gaussian(&mut self) -> f32 {
        let u1 = self.next_unit_f32();
        let u2 = self.next_unit_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

fn xorshift32(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

fn write_safetensors_file(path: &Path, tensors: &[(String, &str, Vec<usize>, Vec<u8>)]) {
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

fn make_bf16_tensor(rng: &mut Rng, count: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(count * 2);
    for _ in 0..count {
        let bits = f32_to_bf16_rne(rng.next_gaussian() * 0.25);
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    bytes
}

fn make_prescaled_bf16_and_qscale(rng: &mut Rng, rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let blocks = cols / 32;
    let mut w_bytes = Vec::with_capacity(rows * cols * 2);
    let mut s_bytes = Vec::with_capacity(rows * blocks * 4);
    for _ in 0..rows {
        for _ in 0..blocks {
            let exp_shift = -((rng.next_u32() % 6) as i32 + 8);
            let qscale = 2.0f32.powi(exp_shift);
            s_bytes.extend_from_slice(&qscale.to_le_bytes());
            for _ in 0..32 {
                let raw = rng.next_u32();
                let sign = if (raw & 1) != 0 { 0x80u8 } else { 0x00u8 };
                let mag = ((raw >> 1) % 0x7eu32) as u8;
                let code = sign | mag;
                let real_val = dequant_fp8_e4m3(code) * qscale;
                let bf16 = f32_to_bf16_rne(real_val);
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

fn make_mxfp4_expert(rng: &mut Rng, rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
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
            let scale = decode_e8m0(ue8m0);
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

fn synthetic_params_json() -> String {
    json!({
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
        "custom_extra_field": "preserve_me",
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
            "decay": {
                "activation": "softplus",
                "lower_bound": null
            },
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
                "retention": {
                    "init": 0.9,
                    "max_forget": 0.999
                }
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
        },
        "converted": {
            "PackMxfp4RoutedExperts": true
        },
        "mtp": {
            "depth": 3,
            "n_layers": 1,
            "target_activation_layers": "-1",
            "is_moe": true
        },
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13
        }
    })
    .to_string()
}

fn build_synthetic_nemochonk_checkpoint(root: &Path) -> NemoChonkParams {
    let params_text = synthetic_params_json();
    fs::write(root.join("params.json"), &params_text).unwrap();
    fs::write(root.join("tekken.json"), r#"{"config":{"vocab_size":256}}"#).unwrap();

    let params = NemoChonkParams::from_json_str(&params_text).unwrap();
    let blocks = params.fold_blocks().unwrap();
    let mut rng = Rng::new(0x5eed_cafe_1234_5678);

    let mut shard1: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut shard2: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();

    for key in REQUIRED_TRUNK_TOP_LEVEL_KEYS {
        let shape = if key.contains("read_logit") || key == "norm.weight" {
            vec![256]
        } else {
            vec![256, 256]
        };
        let count: usize = shape.iter().product();
        shard1.push((key.to_owned(), "BF16", shape, make_bf16_tensor(&mut rng, count)));
    }

    let add_qscale_group = |target: &mut Vec<(String, &str, Vec<usize>, Vec<u8>)>,
                            layer: usize,
                            suffixes: &[&str],
                            rng: &mut Rng| {
        for &q_suffix in suffixes {
            let stem = q_suffix.strip_suffix(".qscale_weight").unwrap();
            let (w_bytes, s_bytes) = make_prescaled_bf16_and_qscale(rng, 64, 256);
            target.push((
                format!("layers.{layer}.{stem}.weight"),
                "BF16",
                vec![64, 256],
                w_bytes,
            ));
            target.push((
                format!("layers.{layer}.{q_suffix}"),
                "F32",
                vec![64, 8],
                s_bytes,
            ));
        }
    };

    let push_regular = |target: &mut Vec<(String, &str, Vec<usize>, Vec<u8>)>,
                            layer: usize,
                            suffixes: &[&str],
                            skip_qscale: &[&str],
                            rng: &mut Rng| {
        let skip_weights: Vec<String> = skip_qscale
            .iter()
            .map(|q| format!("{}.weight", q.strip_suffix(".qscale_weight").unwrap()))
            .collect();
        for &suffix in suffixes {
            if skip_weights.iter().any(|w| w == suffix) {
                continue;
            }
            let shape = if suffix.ends_with(".weight") {
                vec![64, 256]
            } else {
                vec![64]
            };
            let count: usize = shape.iter().product();
            target.push((
                format!("layers.{layer}.{suffix}"),
                "BF16",
                shape,
                make_bf16_tensor(rng, count),
            ));
        }
    };

    for (b_idx, block) in blocks.iter().enumerate() {
        let target = if b_idx < 2 { &mut shard1 } else { &mut shard2 };
        match *block {
            FoldedBlock::GdpDense { gdp_sublayer, ffn_sublayer } => {
                push_regular(target, gdp_sublayer, &GDP_SUBLAYER_SUFFIXES, &[], &mut rng);
                push_regular(
                    target,
                    ffn_sublayer,
                    &DENSE_FFN_SUBLAYER_SUFFIXES,
                    &DENSE_FFN_QSCALE_SUFFIXES,
                    &mut rng,
                );
                add_qscale_group(target, ffn_sublayer, &DENSE_FFN_QSCALE_SUFFIXES, &mut rng);
            }
            FoldedBlock::GdpOnly { gdp_sublayer } => {
                push_regular(target, gdp_sublayer, &GDP_SUBLAYER_SUFFIXES, &[], &mut rng);
            }
            FoldedBlock::DsaMoe { sublayer, .. } => {
                push_regular(
                    target,
                    sublayer,
                    &DSA_SUBLAYER_SUFFIXES,
                    &DSA_QSCALE_SUFFIXES,
                    &mut rng,
                );
                add_qscale_group(target, sublayer, &DSA_QSCALE_SUFFIXES, &mut rng);
                push_regular(
                    target,
                    sublayer,
                    &MOE_CORE_SUFFIXES,
                    &SHARED_EXPERT_QSCALE_SUFFIXES,
                    &mut rng,
                );
                add_qscale_group(target, sublayer, &SHARED_EXPERT_QSCALE_SUFFIXES, &mut rng);
                for e in 0..params.moe.num_experts {
                    for role in ["w1", "w2"] {
                        let (wb, sb) = make_mxfp4_expert(&mut rng, 256, 256);
                        target.push((
                            format!("layers.{sublayer}.experts.{e}.{role}.weight"),
                            "U8",
                            vec![256, 128],
                            wb,
                        ));
                        target.push((
                            format!("layers.{sublayer}.experts.{e}.{role}.weight_scale"),
                            "U8",
                            vec![256, 8],
                            sb,
                        ));
                    }
                }
            }
            FoldedBlock::GdpMoe { sublayer, .. } => {
                push_regular(target, sublayer, &GDP_SUBLAYER_SUFFIXES, &[], &mut rng);
                push_regular(
                    target,
                    sublayer,
                    &MOE_CORE_SUFFIXES,
                    &SHARED_EXPERT_QSCALE_SUFFIXES,
                    &mut rng,
                );
                add_qscale_group(target, sublayer, &SHARED_EXPERT_QSCALE_SUFFIXES, &mut rng);
                for e in 0..params.moe.num_experts {
                    for role in ["w1", "w2"] {
                        let (wb, sb) = make_mxfp4_expert(&mut rng, 256, 256);
                        target.push((
                            format!("layers.{sublayer}.experts.{e}.{role}.weight"),
                            "U8",
                            vec![256, 128],
                            wb,
                        ));
                        target.push((
                            format!("layers.{sublayer}.experts.{e}.{role}.weight_scale"),
                            "U8",
                            vec![256, 8],
                            sb,
                        ));
                    }
                }
            }
        }
    }

    // Interference non-trunk keys that must be omitted by default.
    shard2.push((
        "vision_encoder.transformer.layers.0.weight".into(),
        "BF16",
        vec![16, 16],
        make_bf16_tensor(&mut rng, 256),
    ));
    shard2.push((
        "mtp_layers.0.norm.weight".into(),
        "BF16",
        vec![16],
        make_bf16_tensor(&mut rng, 16),
    ));

    let s1_name = "consolidated-00001-of-00002.safetensors";
    let s2_name = "consolidated-00002-of-00002.safetensors";
    write_safetensors_file(&root.join(s1_name), &shard1);
    write_safetensors_file(&root.join(s2_name), &shard2);

    let mut weight_map = BTreeMap::new();
    let mut total_size = 0usize;
    for (name, _, _, data) in &shard1 {
        weight_map.insert(name.clone(), s1_name.to_owned());
        total_size += data.len();
    }
    for (name, _, _, data) in &shard2 {
        weight_map.insert(name.clone(), s2_name.to_owned());
        total_size += data.len();
    }
    let index = json!({
        "metadata": { "total_size": total_size },
        "weight_map": weight_map,
    });
    fs::write(
        root.join("consolidated.safetensors.index.json"),
        serde_json::to_vec_pretty(&index).unwrap(),
    )
    .unwrap();
    params
}

fn read_indexed_tensor(root: &Path, index_name: &str, key: &str) -> (String, Vec<usize>, Vec<u8>) {
    let index: Value = serde_json::from_slice(&fs::read(root.join(index_name)).unwrap()).unwrap();
    let shard = index["weight_map"][key]
        .as_str()
        .unwrap_or_else(|| panic!("{key} missing in {index_name}"));
    let raw = fs::read(root.join(shard)).unwrap();
    let hlen = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&raw[8..8 + hlen]).unwrap();
    let entry = &header[key];
    let offsets = entry["data_offsets"].as_array().unwrap();
    let start = offsets[0].as_u64().unwrap() as usize;
    let end = offsets[1].as_u64().unwrap() as usize;
    (
        entry["dtype"].as_str().unwrap().to_owned(),
        entry["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect(),
        raw[8 + hlen + start..8 + hlen + end].to_vec(),
    )
}

fn rel_l2(reference: &[f32], actual: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&r, &a) in reference.iter().zip(actual.iter()) {
        let d = (a - r) as f64;
        num += d * d;
        den += (r as f64) * (r as f64);
    }
    (num / den).sqrt()
}

fn dsv41_qdot_b3_reference(words: &[u32], x: &[f32], scale: f32, bias: f32) -> f32 {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let mut sum = 0.0f32;
    let mut accum = 0.0f32;
    for (g, wb) in bytes.chunks_exact(3).enumerate() {
        let xv = &x[g * 8..(g + 1) * 8];
        for &v in xv {
            sum += v;
        }
        let xt = [
            xv[0],
            xv[1] / 8.0,
            xv[2] / 64.0,
            xv[3] / 2.0,
            xv[4] / 16.0,
            xv[5] / 128.0,
            xv[6] / 4.0,
            xv[7] / 32.0,
        ];
        accum += ((wb[0] & 7) as f32) * xt[0];
        accum += ((wb[0] & 56) as f32) * xt[1];
        accum += ((wb[0] & 0xc0) as f32) * xt[2];
        accum += ((wb[1] & 0x01) as f32) * (xt[2] * 256.0);
        accum += ((((wb[1] >> 1) & 7) as f32) * 2.0) * xt[3];
        accum += ((((wb[1] >> 1) & 56) as f32) * 2.0) * xt[4];
        accum += ((wb[1] & 0x80) as f32) * xt[5];
        accum += ((wb[2] & 0x03) as f32) * (xt[5] * 256.0);
        accum += ((((wb[2] >> 2) & 7) as f32) * 4.0) * xt[6];
        accum += ((((wb[2] >> 2) & 56) as f32) * 4.0) * xt[7];
    }
    scale * accum + sum * bias
}

#[test]
fn t3_tile_checksum_matches_reference() {
    let mut seed = 0x1234_5678u32;
    let mut tile = [0u32; 24];
    for w in &mut tile {
        *w = xorshift32(&mut seed);
    }
    let packed = repack_t3(16, 16, &tile).unwrap();
    let q = unpack_t3(16, 16, &packed).unwrap();
    let mut checksum = 0u32;
    for (i, &v) in q.iter().enumerate() {
        checksum = checksum.wrapping_add(((i + 1) as u32).wrapping_mul(v as u32));
    }
    assert_eq!(checksum, 0x0040_ff36);

    // Multi-tile roundtrip across widths crossing the 32-tile block boundary.
    for k in [256usize, 768, 1280] {
        let n = 128usize;
        let mut source = vec![0u32; (n / 16) * (k / 16) * 24];
        for w in &mut source {
            *w = xorshift32(&mut seed);
        }
        let packed = repack_t3(n, k, &source).unwrap();
        let decoded = unpack_t3(n, k, &packed).unwrap();
        for rt in 0..(n / 16) {
            for ct in 0..(k / 16) {
                let got_tile = read_t3_tile(&packed, k, rt, ct);
                let start = (rt * (k / 16) + ct) * 24;
                assert_eq!(got_tile.as_slice(), &source[start..start + 24]);
                let single = unpack_t3(16, 16, &repack_t3(16, 16, &got_tile).unwrap()).unwrap();
                for r in 0..16 {
                    let row_start = (16 * rt + r) * k + 16 * ct;
                    assert_eq!(&single[16 * r..16 * (r + 1)], &decoded[row_start..row_start + 16]);
                }
            }
        }
    }
}

#[test]
fn mxfp4_e2m1_e8m0_roundtrip() {
    let expected_e2m1: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    for code in 0..16u8 {
        assert_eq!(decode_fp4_e2m1(code).to_bits(), expected_e2m1[code as usize].to_bits());
        assert_eq!(E2M1_LUT[code as usize].to_bits(), expected_e2m1[code as usize].to_bits());
    }

    assert_eq!(decode_e8m0(0x00).to_bits(), 0x0040_0000);
    assert_eq!(decode_e8m0(0x7f), 1.0);
    assert_eq!(decode_e8m0(0x80), 2.0);
    assert_eq!(decode_e8m0(0x7e), 0.5);
    assert!(decode_e8m0(0xff).is_nan());

    // Build 2 rows x 64 cols spanning all 16 E2M1 nibbles and distinct UE8M0 scales.
    let mut weights = Vec::with_capacity(64);
    for byte_idx in 0..64u8 {
        let lo = (2 * byte_idx) & 0x0f;
        let hi = (2 * byte_idx + 1) & 0x0f;
        weights.push(lo | (hi << 4));
    }
    let scales = vec![0x7fu8, 0x80, 0x7e, 0x00];
    let deq = dequant_mxfp4_matrix(&weights, &scales, 2, 64).unwrap();
    assert_eq!(deq.len(), 128);
    for r in 0..2 {
        for c in 0..64 {
            let nibble = (c as u8) & 0x0f;
            let s = decode_e8m0(scales[r * 2 + c / 32]);
            let want = expected_e2m1[nibble as usize] * s;
            assert_eq!(deq[r * 64 + c].to_bits(), want.to_bits());
        }
    }
}

#[test]
fn affine_3bit_pack_unpack_matches_kernel() {
    let mut rng = Rng::new(0x1357_9bdf_2468_ace0);
    let codes: Vec<u8> = (0..128).map(|_| (rng.next_u32() & 7) as u8).collect();
    let packed = pack_affine_3bit_codes(&codes).unwrap();
    assert_eq!(packed.len(), 12);
    let unpacked = unpack_affine_3bit_codes(&packed, 128).unwrap();
    assert_eq!(unpacked, codes);

    // Compare packed bit dot product against the exact kernel formula.
    let x: Vec<f32> = (0..128).map(|_| rng.next_gaussian()).collect();
    let scale = 0.375f32;
    let bias = -1.25f32;
    let kernel_dot = dsv41_qdot_b3_reference(&packed, &x, scale, bias);
    let direct_dot: f32 = codes
        .iter()
        .zip(x.iter())
        .map(|(&q, &xi)| (scale * (q as f32) + bias) * xi)
        .sum();
    assert!((kernel_dot - direct_dot).abs() < 1e-4, "kernel {kernel_dot} vs direct {direct_dot}");

    // Gaussian baseline error bounds at group_size 128 and 64.
    let rows = 128usize;
    let cols = 256usize;
    let matrix: Vec<f32> = (0..rows * cols).map(|_| rng.next_gaussian()).collect();
    for (gs, bound) in [(128usize, 0.22f64), (64usize, 0.19f64)] {
        let (w, s, b) = quantize_affine_3bit_matrix(&matrix, rows, cols, gs).unwrap();
        let recon = dequant_affine_3bit_matrix(&w, &s, &b, rows, cols, gs).unwrap();
        let err = rel_l2(&matrix, &recon);
        assert!(err <= bound, "affine g={gs} rel_L2 {err:.4} exceeded {bound}");
    }
}

#[test]
fn nemochonk_quantize_oq3h_e2e_loader_compat() {
    let dir = ScratchDir::new("oq3h");
    let src = dir.path().join("src");
    let out = dir.path().join("out");
    let cache = dir.path().join("cache");
    fs::create_dir_all(&src).unwrap();
    let src_params = build_synthetic_nemochonk_checkpoint(&src);

    let mut opts = Options::new(Source::Model(src.clone()), Target::Out(out.clone()));
    opts.calibration.recipe = Recipe::Oq3h;
    opts.calibration.verify = true;
    opts.digest_cache = Some(cache);

    let mut log = Vec::new();
    let report = quantize::run(&opts, &mut log)
        .unwrap_or_else(|err| panic!("{err}\n{}", String::from_utf8_lossy(&log)));
    assert_eq!(report.target, fs::canonicalize(&out).unwrap());
    assert!(report.steps_run >= 5);
    assert_eq!(fs::read(out.join("tekken.json")).unwrap(), fs::read(src.join("tekken.json")).unwrap());

    // params.json keeps unknown fields and passes loader validation.
    let raw_params: Value = serde_json::from_slice(&fs::read(out.join("params.json")).unwrap()).unwrap();
    assert_eq!(raw_params["custom_extra_field"], json!("preserve_me"));
    let parsed_params = NemoChonkParams::from_file(&out.join("params.json")).unwrap();
    assert_eq!(parsed_params, src_params);

    // config.json parses as omlx_oqh V2 T3 for every MoE layer.
    let config: Value = serde_json::from_slice(&fs::read(out.join("config.json")).unwrap()).unwrap();
    assert_eq!(config["model_type"], json!("nemochonk"));
    let quant = Quantization::from_config(&config).unwrap();
    let Some(OqhConfig::V2 { tensors }) = &quant.oqh else {
        panic!("expected OqhConfig::V2, got {:?}", quant.oqh);
    };
    assert_eq!(tensors.len(), 4);
    for layer in [3usize, 5] {
        assert_eq!(tensors.get(&format!("layers.{layer}.experts.w1")), Some(&TrellisCode::T3));
        assert_eq!(tensors.get(&format!("layers.{layer}.experts.w2")), Some(&TrellisCode::T3));
    }

    // model.safetensors.index.json passes validate_weight_map with OqhTrellis and zero skipped keys.
    let index: Value =
        serde_json::from_slice(&fs::read(out.join("model.safetensors.index.json")).unwrap()).unwrap();
    let weight_map: BTreeMap<String, String> =
        serde_json::from_value(index["weight_map"].clone()).unwrap();
    let plan = validate_weight_map(&parsed_params, &weight_map).unwrap();
    assert_eq!(plan.skipped_key_count, 0);
    assert_eq!(plan.expert_banks.len(), 2);
    assert!(plan.expert_banks.iter().all(|b| b.storage == RoutedExpertStorage::OqhTrellis));

    // Verify all qscale projections were repacked to MXFP8 (U32 + U8) accurately.
    for binding in &plan.qscale_bindings {
        let (wd, ws, wbytes) = read_indexed_tensor(&out, "model.safetensors.index.json", &binding.weight_key);
        let (sd, ss, sbytes) = read_indexed_tensor(&out, "model.safetensors.index.json", &binding.qscale_key);
        assert_eq!((wd.as_str(), ws.as_slice()), ("U32", &[64, 64][..]));
        assert_eq!((sd.as_str(), ss.as_slice()), ("U8", &[64, 8][..]));
        let (_, _, orig_bf16) =
            read_indexed_tensor(&src, "consolidated.safetensors.index.json", &binding.weight_key);
        let mut max_abs = 0.0f32;
        for r in 0..64 {
            for c in 0..256 {
                let idx = r * 256 + c;
                let ref_v = bf16_to_f32(u16::from_le_bytes([orig_bf16[2 * idx], orig_bf16[2 * idx + 1]]));
                let rec_v = dequant_fp8_e4m3(wbytes[idx]) * ue8m0_to_f32(sbytes[r * 8 + c / 32]);
                max_abs = max_abs.max((rec_v - ref_v).abs());
            }
        }
        assert!(max_abs <= 2e-2, "{} max_abs_err {max_abs}", binding.weight_key);
    }

    // Verify shapes, dtypes, matrix reconstruction and reference projection for every expert.
    let mut rng = Rng::new(0xfeed_face);
    let probe_x: Vec<f32> = (0..256).map(|_| rng.next_gaussian() * 0.5).collect();
    for layer in [3usize, 5] {
        for role in ["w1", "w2"] {
            let prefix = format!("layers.{layer}.experts.{role}");
            let (wd, ws, wbytes) =
                read_indexed_tensor(&out, "model.safetensors.index.json", &format!("{prefix}.tq_words"));
            let (rd, rs, rbytes) =
                read_indexed_tensor(&out, "model.safetensors.index.json", &format!("{prefix}.tq_rscale"));
            let (id, is, ibytes) =
                read_indexed_tensor(&out, "model.safetensors.index.json", &format!("{prefix}.tq_isign"));
            let (od, os, obytes) =
                read_indexed_tensor(&out, "model.safetensors.index.json", &format!("{prefix}.tq_osign"));

            assert_eq!((wd.as_str(), ws.as_slice()), ("U32", &[4, 256, 24][..]));
            assert_eq!((rd.as_str(), rs.as_slice()), ("F32", &[4, 256][..]));
            if role == "w1" {
                assert_eq!((id.as_str(), is.as_slice()), ("U32", &[1, 8][..]));
            } else {
                assert_eq!((id.as_str(), is.as_slice()), ("U32", &[4, 1, 8][..]));
            }
            assert_eq!((od.as_str(), os.as_slice()), ("U32", &[4, 2, 4][..]));

            let words_all: Vec<u32> = wbytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let rscale_all: Vec<f32> = rbytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let isign_all: Vec<u32> = ibytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let osign_all: Vec<u32> = obytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

            for e in 0..4usize {
                let (_, _, src_w) = read_indexed_tensor(
                    &src,
                    "consolidated.safetensors.index.json",
                    &format!("layers.{layer}.experts.{e}.{role}.weight"),
                );
                let (_, _, src_s) = read_indexed_tensor(
                    &src,
                    "consolidated.safetensors.index.json",
                    &format!("layers.{layer}.experts.{e}.{role}.weight_scale"),
                );
                let ref_w = dequant_mxfp4_matrix(&src_w, &src_s, 256, 256).unwrap();

                let w_slice = &words_all[e * 256 * 24..(e + 1) * 256 * 24];
                let r_slice = &rscale_all[e * 256..(e + 1) * 256];
                let i_slice = if role == "w1" {
                    &isign_all[..8]
                } else {
                    &isign_all[e * 8..(e + 1) * 8]
                };
                let o_slice = &osign_all[e * 8..(e + 1) * 8];

                let recon = dequant_t3_matrix(w_slice, r_slice, i_slice, o_slice, 256, 256).unwrap();
                let err = rel_l2(&ref_w, &recon);
                assert!(err <= 0.24, "{prefix} expert {e} rel_L2 {err:.4} > 0.24");

                let proj_y =
                    project_t3_reference(w_slice, r_slice, i_slice, o_slice, 256, 256, &probe_x).unwrap();
                let mut ref_y = vec![0.0f32; 256];
                for r in 0..256 {
                    ref_y[r] = ref_w[r * 256..(r + 1) * 256]
                        .iter()
                        .zip(probe_x.iter())
                        .map(|(&a, &b)| a * b)
                        .sum();
                }
                let proj_err = rel_l2(&ref_y, &proj_y);
                assert!(proj_err <= 0.26, "{prefix} expert {e} projection rel_L2 {proj_err:.4}");
            }
        }
    }

    // Verify beam=2 path on a 128x256 matrix improves or matches beam=1 quality.
    let gmat: Vec<f32> = (0..128 * 256).map(|_| rng.next_gaussian()).collect();
    let isign = deterministic_isign(0, "w1", "shared", 256);
    let osign = deterministic_osign(0, "w1", "e0", 128);
    let (w_b1, r_b1) = encode_t3_matrix(&gmat, 128, 256, &isign, &osign, 1).unwrap();
    let (w_b2, r_b2) = encode_t3_matrix(&gmat, 128, 256, &isign, &osign, 2).unwrap();
    let err_b1 = rel_l2(&gmat, &dequant_t3_matrix(&w_b1, &r_b1, &isign, &osign, 128, 256).unwrap());
    let err_b2 = rel_l2(&gmat, &dequant_t3_matrix(&w_b2, &r_b2, &isign, &osign, 128, 256).unwrap());
    assert!(err_b1 <= 0.24 && err_b2 <= 0.24, "beam1={err_b1:.4} beam2={err_b2:.4}");
}

#[test]
fn nemochonk_quantize_oq3e_e2e_loader_compat() {
    let dir = ScratchDir::new("oq3e");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    let src_params = build_synthetic_nemochonk_checkpoint(&src);

    for (gs, bound) in [(128usize, 0.22f64), (64usize, 0.19f64)] {
        let out = dir.path().join(format!("out_g{gs}"));
        let cache = dir.path().join(format!("cache_g{gs}"));
        let mut opts = Options::new(Source::Model(src.clone()), Target::Out(out.clone()));
        opts.calibration.recipe = Recipe::Oq3e;
        opts.calibration.verify = true;
        opts.nemochonk.group_size = gs;
        opts.digest_cache = Some(cache);

        let mut log = Vec::new();
        quantize::run(&opts, &mut log)
            .unwrap_or_else(|err| panic!("{err}\n{}", String::from_utf8_lossy(&log)));

        let parsed_params = NemoChonkParams::from_file(&out.join("params.json")).unwrap();
        assert_eq!(parsed_params, src_params);

        let config: Value = serde_json::from_slice(&fs::read(out.join("config.json")).unwrap()).unwrap();
        let quant = Quantization::from_config(&config).unwrap();
        assert_eq!(
            quant.defaults,
            Some(QuantSpec { group_size: 32, bits: 8, mode: Mode::Mxfp8 })
        );
        for layer in [3usize, 5] {
            for role in ["w1", "w2"] {
                assert_eq!(
                    quant.resolve(&format!("layers.{layer}.experts.{role}")),
                    Some(QuantSpec::affine(gs as i32, 3))
                );
            }
        }

        let index: Value =
            serde_json::from_slice(&fs::read(out.join("model.safetensors.index.json")).unwrap()).unwrap();
        let weight_map: BTreeMap<String, String> =
            serde_json::from_value(index["weight_map"].clone()).unwrap();
        let plan = validate_weight_map(&parsed_params, &weight_map).unwrap();
        assert_eq!(plan.skipped_key_count, 0);
        assert_eq!(plan.expert_banks.len(), 2);
        assert!(plan.expert_banks.iter().all(|b| b.storage == RoutedExpertStorage::OqhAffine));

        let groups = 256 / gs;
        for layer in [3usize, 5] {
            for role in ["w1", "w2"] {
                let prefix = format!("layers.{layer}.experts.{role}");
                let (wd, ws, wbytes) =
                    read_indexed_tensor(&out, "model.safetensors.index.json", &format!("{prefix}.weight"));
                let (sd, ss, sbytes) =
                    read_indexed_tensor(&out, "model.safetensors.index.json", &format!("{prefix}.scales"));
                let (bd, bs, bbytes) =
                    read_indexed_tensor(&out, "model.safetensors.index.json", &format!("{prefix}.biases"));
                assert_eq!((wd.as_str(), ws.as_slice()), ("U32", &[4, 256, 24][..]));
                assert_eq!((sd.as_str(), ss.as_slice()), ("BF16", &[4, 256, groups][..]));
                assert_eq!((bd.as_str(), bs.as_slice()), ("BF16", &[4, 256, groups][..]));

                let words_all: Vec<u32> = wbytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let scales_all: Vec<u16> = sbytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                let biases_all: Vec<u16> = bbytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();

                for e in 0..4usize {
                    let (_, _, src_w) = read_indexed_tensor(
                        &src,
                        "consolidated.safetensors.index.json",
                        &format!("layers.{layer}.experts.{e}.{role}.weight"),
                    );
                    let (_, _, src_s) = read_indexed_tensor(
                        &src,
                        "consolidated.safetensors.index.json",
                        &format!("layers.{layer}.experts.{e}.{role}.weight_scale"),
                    );
                    let ref_w = dequant_mxfp4_matrix(&src_w, &src_s, 256, 256).unwrap();
                    let recon = dequant_affine_3bit_matrix(
                        &words_all[e * 256 * 24..(e + 1) * 256 * 24],
                        &scales_all[e * 256 * groups..(e + 1) * 256 * groups],
                        &biases_all[e * 256 * groups..(e + 1) * 256 * groups],
                        256,
                        256,
                        gs,
                    )
                    .unwrap();
                    let err = rel_l2(&ref_w, &recon);
                    assert!(err <= bound, "{prefix} g={gs} expert {e} rel_L2 {err:.4} > {bound}");
                }
            }
        }
    }
}

#[test]
fn nemochonk_quantize_lossless_e2e_loader_compat() {
    let dir = ScratchDir::new("lossless");
    let src = dir.path().join("src");
    let out = dir.path().join("out");
    let cache = dir.path().join("cache");
    fs::create_dir_all(&src).unwrap();
    let src_params = build_synthetic_nemochonk_checkpoint(&src);

    let mut opts = Options::new(Source::Model(src.clone()), Target::Out(out.clone()));
    opts.calibration.recipe = Recipe::Lossless;
    opts.digest_cache = Some(cache);

    quantize::run(&opts, &mut std::io::sink()).unwrap();
    let parsed_params = NemoChonkParams::from_file(&out.join("params.json")).unwrap();
    assert_eq!(parsed_params, src_params);
    let index: Value =
        serde_json::from_slice(&fs::read(out.join("model.safetensors.index.json")).unwrap()).unwrap();
    let weight_map: BTreeMap<String, String> =
        serde_json::from_value(index["weight_map"].clone()).unwrap();
    let plan = validate_weight_map(&parsed_params, &weight_map).unwrap();
    assert_eq!(plan.skipped_key_count, 0);
    assert!(plan.expert_banks.iter().all(|b| b.storage == RoutedExpertStorage::NativeMxfp4));
    for binding in &plan.qscale_bindings {
        let (wd, _, _) = read_indexed_tensor(&out, "model.safetensors.index.json", &binding.weight_key);
        let (sd, _, _) = read_indexed_tensor(&out, "model.safetensors.index.json", &binding.qscale_key);
        assert_eq!((wd.as_str(), sd.as_str()), ("U32", "U8"));
    }
}

fn directory_digests(root: &Path) -> BTreeMap<String, [u8; 32]> {
    let mut out = BTreeMap::new();
    for entry in fs::read_dir(root).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        if path.is_file() {
            let name = entry.file_name().to_string_lossy().into_owned();
            out.insert(name, sha256_bytes(&fs::read(&path).unwrap()));
        }
    }
    out
}

#[test]
fn nemochonk_quantize_crash_resume_identical() {
    let dir = ScratchDir::new("resume");
    let src = dir.path().join("src");
    let whole = dir.path().join("whole");
    let resumed = dir.path().join("resumed");
    let cache = dir.path().join("cache");
    fs::create_dir_all(&src).unwrap();
    build_synthetic_nemochonk_checkpoint(&src);

    let make_opts = |target: &Path, stop: Stop| {
        let mut opts = Options::new(Source::Model(src.clone()), Target::Out(target.to_path_buf()));
        opts.calibration.recipe = Recipe::Oq3h;
        opts.digest_cache = Some(cache.clone());
        opts.stop = stop;
        opts
    };

    quantize::run(&make_opts(&whole, Stop::default()), &mut std::io::sink()).unwrap();

    // Crash immediately after the first MoE block commits (shard 4 of 6).
    let stop = Stop::at(|point| {
        matches!(point, Point::Committed { output } if *output == "model-00004-of-00006.safetensors")
    });
    let err = quantize::run(&make_opts(&resumed, stop), &mut std::io::sink()).unwrap_err();
    assert!(err.contains("stopped at"), "{err}");

    let mut resume_log = Vec::new();
    let resume_report =
        quantize::run(&make_opts(&resumed, Stop::default()), &mut resume_log).unwrap();
    assert_eq!(resume_report.steps_skipped, 4);
    assert_eq!(resume_report.steps_run, 2);

    let expected = directory_digests(&whole);
    let actual = directory_digests(&resumed);
    assert_eq!(actual, expected);
}

#[test]
fn nemochonk_parse_args_accepts_recipes_and_flags() {
    let parse = |args: &[&str]| quantize::parse_args(args.iter().map(Into::into), |_| None);
    let run_opts = |args: &[&str]| match parse(args) {
        Ok(Command::Run(opts)) => *opts,
        Ok(Command::Help) => panic!("unexpected help"),
        Err(err) => panic!("{err}"),
    };

    let oq3h = run_opts(&[
        "--model", "m", "--out", "o", "--recipe", "oq3h", "--trellis-beam", "4", "--verify",
    ]);
    assert_eq!(oq3h.calibration.recipe, Recipe::Oq3h);
    assert_eq!(oq3h.nemochonk.trellis_beam, 4);
    assert!(oq3h.calibration.verify);

    let oq3e = run_opts(&[
        "--model", "m", "--out", "o", "--recipe", "oq3e", "--group-size", "64", "--keep-non-trunk",
    ]);
    assert_eq!(oq3e.calibration.recipe, Recipe::Oq3e);
    assert_eq!(oq3e.nemochonk.group_size, 64);
    assert!(oq3e.nemochonk.keep_non_trunk);

    assert!(parse(&["--model", "m", "--out", "o", "--recipe", "oq3e", "--group-size", "32"]).is_err());
    assert!(parse(&["--model", "m", "--out", "o", "--recipe", "oq3h", "--group-size", "128"]).is_err());
    assert!(parse(&["--model", "m", "--out", "o", "--recipe", "oq3e", "--trellis-beam", "2"]).is_err());
    assert!(parse(&["--model", "m", "--out", "o", "--recipe", "oq3h", "--calib", "c.jsonl"]).is_err());
    let verify_err = match parse(&["--model", "m", "--out", "o", "--verify"]) {
        Err(err) => err,
        Ok(_) => panic!("expected --verify without recipe to fail"),
    };
    assert!(verify_err.contains("oq3h") && verify_err.contains("oq3e"), "{verify_err}");
}

#[test]
fn rejects_mxfp4_nan_scale_and_non_finite_weights() {
    let weights = vec![0u8; 2 * 16];
    let scales = vec![0x7fu8, 0xff];
    let err = dequant_mxfp4_matrix(&weights, &scales, 2, 32).unwrap_err();
    assert!(err.contains("0xff"), "{err}");

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut affine_w = vec![0.1f32; 64 * 128];
        affine_w[17] = bad;
        let err = quantize_affine_3bit_matrix(&affine_w, 64, 128, 128).unwrap_err();
        assert!(err.contains("non-finite"), "{err}");

        let mut t3_w = vec![0.1f32; 128 * 256];
        t3_w[33] = bad;
        let isign = deterministic_isign(0, "w1", "shared", 256);
        let osign = deterministic_osign(0, "w1", "e0", 128);
        let err = encode_t3_matrix(&t3_w, 128, 256, &isign, &osign, 1).unwrap_err();
        assert!(err.contains("non-finite"), "{err}");
    }

    // Extreme finite bounds must not overflow mid or half calculation in affine quantization.
    let mut wide = vec![0.0f32; 128];
    wide[0] = -2.0e38f32;
    wide[1] = 2.0e38f32;
    let (w, s, b) = quantize_affine_3bit_matrix(&wide, 1, 128, 128).unwrap();
    let recon = dequant_affine_3bit_matrix(&w, &s, &b, 1, 128, 128).unwrap();
    assert!(recon.iter().all(|v| v.is_finite()));
}

#[test]
fn rejects_out_of_range_trellis_beam() {
    let parse = |args: &[&str]| quantize::parse_args(args.iter().map(Into::into), |_| None);
    let max_str = MAX_TRELLIS_BEAM.to_string();
    let over_str = (MAX_TRELLIS_BEAM + 1).to_string();
    assert!(parse(&["--model", "m", "--out", "o", "--recipe", "oq3h", "--trellis-beam", &max_str]).is_ok());
    assert!(parse(&["--model", "m", "--out", "o", "--recipe", "oq3h", "--trellis-beam", "0"]).is_err());
    assert!(parse(&["--model", "m", "--out", "o", "--recipe", "oq3h", "--trellis-beam", &over_str]).is_err());

    let zeros = vec![0.0f32; 128 * 256];
    let isign = deterministic_isign(0, "w1", "shared", 256);
    let osign = deterministic_osign(0, "w1", "e0", 128);
    assert!(encode_t3_matrix(&zeros, 128, 256, &isign, &osign, 0).is_err());
    assert!(encode_t3_matrix(&zeros, 128, 256, &isign, &osign, MAX_TRELLIS_BEAM + 1).is_err());
}

#[test]
fn verify_bound_check_rejects_nan_and_inf() {
    let reference = vec![1.0f32, -2.0, 0.5, 4.0];
    assert!(check_rel_l2_bound("ok", &reference, &reference, 0.1).is_ok());
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut corrupted = reference.clone();
        corrupted[2] = bad;
        assert!(check_rel_l2_bound("bad", &reference, &corrupted, 0.25).is_err());
    }
}

#[test]
fn verify_accepts_unrounded_bf16_mxfp8_within_threshold() {
    let dir = ScratchDir::new("unrounded_bf16_verify");
    let src = dir.path().join("src");
    let out = dir.path().join("out");
    fs::create_dir_all(&src).unwrap();
    build_synthetic_nemochonk_checkpoint(&src);

    // Replace one BF16 projection with unrounded Gaussian BF16 weights and calibrated UE8M0 scales.
    let shard1 = src.join("consolidated-00001-of-00002.safetensors");
    let raw = fs::read(&shard1).unwrap();
    let hlen = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, Value> = serde_json::from_slice(&raw[8..8 + hlen]).unwrap();
    let mut payload = raw[8 + hlen..].to_vec();

    let w_entry = header["layers.1.ffn.ffn.w1.weight"].as_object().unwrap();
    let s_entry = header["layers.1.ffn.ffn.w1.qscale_weight"].as_object().unwrap();
    let w_off = w_entry["data_offsets"].as_array().unwrap();
    let s_off = s_entry["data_offsets"].as_array().unwrap();
    let w_start = w_off[0].as_u64().unwrap() as usize;
    let s_start = s_off[0].as_u64().unwrap() as usize;

    let mut rng = Rng::new(0x1234_9999);
    let mut ref_vals = Vec::with_capacity(64 * 256);
    let mut w_u16 = Vec::with_capacity(64 * 256);
    let mut s_f32 = Vec::with_capacity(64 * 8);
    for r in 0..64 {
        for b in 0..8 {
            let mut blk = [0.0f32; 32];
            let mut amax = 0.0f32;
            for v in &mut blk {
                let u = f32_to_bf16_rne(rng.next_gaussian() * 0.5);
                *v = bf16_to_f32(u);
                amax = amax.max(v.abs());
                w_u16.push(u);
                ref_vals.push(*v);
            }
            let exp = if amax > 0.0 {
                (amax / 448.0).log2().ceil() as i32
            } else {
                -8
            };
            let ue8m0 = (exp + 127).clamp(1, 254) as u8;
            let sc = decode_e8m0(ue8m0);
            s_f32.push(sc);
            let s_pos = s_start + (r * 8 + b) * 4;
            payload[s_pos..s_pos + 4].copy_from_slice(&sc.to_le_bytes());
        }
    }
    for (idx, &u) in w_u16.iter().enumerate() {
        let w_pos = w_start + idx * 2;
        payload[w_pos..w_pos + 2].copy_from_slice(&u.to_le_bytes());
    }
    let mut updated = Vec::with_capacity(8 + hlen + payload.len());
    updated.extend_from_slice(&raw[..8 + hlen]);
    updated.extend_from_slice(&payload);
    fs::write(&shard1, updated).unwrap();

    // Confirm natural E4M3FN quantization rel_L2 sits between 1e-2 and 5e-2.
    let (packed, scales) =
        vesperforge::nemochonk_loader::pack_block_fp8_to_mxfp8(&w_u16, &s_f32, 64, 256).unwrap();
    let mut recon = Vec::with_capacity(64 * 256);
    for r in 0..64 {
        for c in 0..256 {
            let v = vesperforge::nemochonk_loader::dequant_fp8_e4m3(packed[r * 256 + c])
                * vesperforge::nemochonk_loader::ue8m0_to_f32(scales[r * 8 + c / 32]);
            recon.push(v);
        }
    }
    let err = rel_l2(&ref_vals, &recon);
    assert!(err > 1e-2 && err < 5e-2, "expected natural E4M3FN rel_L2 in (1e-2, 5e-2), got {err}");

    let mut opts = Options::new(Source::Model(src), Target::Out(out));
    opts.calibration.recipe = Recipe::Oq3e;
    opts.calibration.verify = true;
    quantize::run(&opts, &mut std::io::sink()).unwrap();
}

fn rewrite_safetensors_header(path: &Path, mutate: impl FnOnce(&mut serde_json::Map<String, Value>)) {
    let raw = fs::read(path).unwrap();
    let hlen = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let payload = &raw[8 + hlen..];
    let mut header: serde_json::Map<String, Value> = serde_json::from_slice(&raw[8..8 + hlen]).unwrap();
    mutate(&mut header);
    let mut new_json = serde_json::to_vec(&Value::Object(header)).unwrap();
    new_json.resize(new_json.len().next_multiple_of(8), b' ');
    let mut out = Vec::with_capacity(8 + new_json.len() + payload.len());
    out.extend_from_slice(&(new_json.len() as u64).to_le_bytes());
    out.extend_from_slice(&new_json);
    out.extend_from_slice(payload);
    fs::write(path, out).unwrap();
}

#[test]
fn rejects_malformed_source_tensor_shapes_dtypes_and_lengths() {
    // Case 1: truncated source tensor byte range relative to dtype and shape.
    {
        let dir = ScratchDir::new("bad_len");
        let src = dir.path().join("src");
        let out = dir.path().join("out");
        fs::create_dir_all(&src).unwrap();
        build_synthetic_nemochonk_checkpoint(&src);
        let shard1 = src.join("consolidated-00001-of-00002.safetensors");
        rewrite_safetensors_header(&shard1, |hdr| {
            let entry = hdr.get_mut("norm.weight").unwrap().as_object_mut().unwrap();
            let offsets = entry.get_mut("data_offsets").unwrap().as_array_mut().unwrap();
            let start = offsets[0].as_u64().unwrap();
            offsets[1] = json!(start + 16);
        });
        let mut opts = Options::new(Source::Model(src), Target::Out(out));
        opts.calibration.recipe = Recipe::Oq3e;
        let err = quantize::run(&opts, &mut std::io::sink()).unwrap_err();
        assert!(err.contains("byte length"), "{err}");
    }

    // Case 2: mismatched qscale_weight shape (same byte count, wrong dimensions).
    {
        let dir = ScratchDir::new("bad_qscale_shape");
        let src = dir.path().join("src");
        let out = dir.path().join("out");
        fs::create_dir_all(&src).unwrap();
        build_synthetic_nemochonk_checkpoint(&src);
        let shard1 = src.join("consolidated-00001-of-00002.safetensors");
        rewrite_safetensors_header(&shard1, |hdr| {
            let entry = hdr
                .get_mut("layers.1.ffn.ffn.w1.qscale_weight")
                .unwrap()
                .as_object_mut()
                .unwrap();
            entry.insert("shape".into(), json!([128, 4]));
        });
        let mut opts = Options::new(Source::Model(src), Target::Out(out));
        opts.calibration.recipe = Recipe::Oq3e;
        let err = quantize::run(&opts, &mut std::io::sink()).unwrap_err();
        assert!(err.contains("does not match"), "{err}");
    }

    // Case 3: unsupported MXFP4 weight_scale dtype (F32 with matching byte length).
    {
        let dir = ScratchDir::new("bad_mxfp4_scale_dtype");
        let src = dir.path().join("src");
        let out = dir.path().join("out");
        fs::create_dir_all(&src).unwrap();
        build_synthetic_nemochonk_checkpoint(&src);
        let shard2 = src.join("consolidated-00002-of-00002.safetensors");
        rewrite_safetensors_header(&shard2, |hdr| {
            let entry = hdr
                .get_mut("layers.3.experts.0.w1.weight_scale")
                .unwrap()
                .as_object_mut()
                .unwrap();
            entry.insert("dtype".into(), json!("F32"));
            entry.insert("shape".into(), json!([64, 8]));
        });
        let mut opts = Options::new(Source::Model(src), Target::Out(out));
        opts.calibration.recipe = Recipe::Oq3e;
        let err = quantize::run(&opts, &mut std::io::sink()).unwrap_err();
        assert!(err.contains("unsupported MXFP4 scale dtype"), "{err}");
    }
}

fn overwrite_shard_tensors(path: &Path, replacements: &[(&str, &[u8])]) {
    let raw = fs::read(path).unwrap();
    let hlen = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, Value> = serde_json::from_slice(&raw[8..8 + hlen]).unwrap();
    let mut payload = raw[8 + hlen..].to_vec();
    for (name, bytes) in replacements {
        let entry = header[*name].as_object().unwrap();
        let offsets = entry["data_offsets"].as_array().unwrap();
        let start = offsets[0].as_u64().unwrap() as usize;
        let end = offsets[1].as_u64().unwrap() as usize;
        assert_eq!(end - start, bytes.len(), "replacement length mismatch for {name}");
        payload[start..end].copy_from_slice(bytes);
    }
    let mut updated = Vec::with_capacity(8 + hlen + payload.len());
    updated.extend_from_slice(&raw[..8 + hlen]);
    updated.extend_from_slice(&payload);
    fs::write(path, updated).unwrap();
}

fn make_cross_block_heavy_tail_mxfp4_expert(
    rng: &mut Rng,
    rows: usize,
    cols: usize,
    outlier_mag: f32,
) -> (Vec<u8>, Vec<u8>) {
    let blocks = cols / 32;
    let mut w_bytes = Vec::with_capacity(rows * (cols / 2));
    let mut s_bytes = Vec::with_capacity(rows * blocks);
    for _ in 0..rows {
        for b in 0..blocks {
            let mut vals = [0.0f32; 32];
            let mut max_abs = 0.0f32;
            for v in &mut vals {
                *v = rng.next_gaussian() * 0.25;
                max_abs = max_abs.max(v.abs());
            }
            if b % 2 == 1 {
                vals[0] = outlier_mag;
                vals[1] = -outlier_mag;
                max_abs = max_abs.max(outlier_mag);
            }
            let raw_exp = if max_abs > 0.0 {
                (max_abs / 6.0).log2().ceil() as i32
            } else {
                -8
            };
            let ue8m0 = (raw_exp + 127).clamp(1, 254) as u8;
            let scale = decode_e8m0(ue8m0);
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

#[test]
fn verify_oq3e_heavy_tail_passes_and_corrupted_fails() {
    let dir = ScratchDir::new("oq3e_heavy_tail_verify");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    build_synthetic_nemochonk_checkpoint(&src);

    // Replace expert 0 w2 with cross block 32 scale jumps and heavy tail outliers.
    let mut rng = Rng::new(0x7a11_0e3e_5eed_1234);
    let (tail_w, tail_s) = make_cross_block_heavy_tail_mxfp4_expert(&mut rng, 256, 256, 1.0);
    let shard2 = src.join("consolidated-00002-of-00002.safetensors");
    overwrite_shard_tensors(
        &shard2,
        &[
            ("layers.3.experts.0.w2.weight", &tail_w),
            ("layers.3.experts.0.w2.weight_scale", &tail_s),
        ],
    );
    let ref_w = dequant_mxfp4_matrix(&tail_w, &tail_s, 256, 256).unwrap();

    for (gs, bound) in [(128usize, 0.35f64), (64usize, 0.30f64)] {
        let (words, scales, biases) = quantize_affine_3bit_matrix(&ref_w, 256, 256, gs).unwrap();
        let recon = dequant_affine_3bit_matrix(&words, &scales, &biases, 256, 256, gs).unwrap();
        let err = rel_l2(&ref_w, &recon);
        assert!(
            err > 0.22 && err < 0.30,
            "expected heavy tail oQ3e g={gs} rel_L2 in (0.22, 0.30), got {err:.4}"
        );

        let out = dir.path().join(format!("out_g{gs}"));
        let mut opts = Options::new(Source::Model(src.clone()), Target::Out(out));
        opts.calibration.recipe = Recipe::Oq3e;
        opts.calibration.verify = true;
        opts.nemochonk.group_size = gs;
        let mut log = Vec::new();
        quantize::run(&opts, &mut log)
            .unwrap_or_else(|e| panic!("g={gs} verify failed: {e}\n{}", String::from_utf8_lossy(&log)));

        // Corrupt packed words to simulate misaligned or damaged output weights.
        let corrupt_words: Vec<u32> = words.iter().map(|w| w ^ 0x5555_5555).collect();
        let corrupt_recon =
            dequant_affine_3bit_matrix(&corrupt_words, &scales, &biases, 256, 256, gs).unwrap();
        let corrupt_err = rel_l2(&ref_w, &corrupt_recon);
        assert!(
            corrupt_err > 0.35,
            "expected corrupted oQ3e g={gs} rel_L2 > 0.35, got {corrupt_err:.4}"
        );
        assert!(check_rel_l2_bound("corrupt oQ3e", &ref_w, &corrupt_recon, bound).is_err());
    }

    // Confirm verify rejects an expert whose oQ3e reconstruction error exceeds the bound.
    let (extreme_w, extreme_s) =
        make_cross_block_heavy_tail_mxfp4_expert(&mut rng, 256, 256, 2.5);
    let extreme_ref = dequant_mxfp4_matrix(&extreme_w, &extreme_s, 256, 256).unwrap();
    overwrite_shard_tensors(
        &shard2,
        &[
            ("layers.3.experts.0.w2.weight", &extreme_w),
            ("layers.3.experts.0.w2.weight_scale", &extreme_s),
        ],
    );
    for (gs, bound_str) in [(128usize, "0.35"), (64usize, "0.3")] {
        let (words, scales, biases) =
            quantize_affine_3bit_matrix(&extreme_ref, 256, 256, gs).unwrap();
        let recon = dequant_affine_3bit_matrix(&words, &scales, &biases, 256, 256, gs).unwrap();
        let err = rel_l2(&extreme_ref, &recon);
        assert!(err > 0.35, "expected extreme oQ3e g={gs} rel_L2 > 0.35, got {err:.4}");

        let out = dir.path().join(format!("out_fail_g{gs}"));
        let mut opts = Options::new(Source::Model(src.clone()), Target::Out(out));
        opts.calibration.recipe = Recipe::Oq3e;
        opts.calibration.verify = true;
        opts.nemochonk.group_size = gs;
        let err_msg = quantize::run(&opts, &mut std::io::sink()).unwrap_err();
        assert!(
            err_msg.contains("oQ3e rel_L2") && err_msg.contains(&format!("exceeds {bound_str}")),
            "unexpected verify error for g={gs}: {err_msg}"
        );
    }
}
