use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use serde_json::{json, Value};
use vesperforge::{
    chat::Chat,
    dialect::DialectKind,
    nemochonk_loader::{
        dequant_fp8_e4m3, f32_to_bf16_rne, pack_block_fp8_to_mxfp8, NemoChonkManifest,
        RoutedExpertStorage,
    },
    precision::{ModelKind, Plan, PrecisionMode},
    protocol::SamplingSpec,
    session_cache::{CacheScope, SessionCache},
    text::TextModel,
    text_engine::{Device, ModelDevice, Readout, SessionOpen, Snapshots, SUSPEND_DURABLE_TIMEOUT},
};

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "vf_nemochonk_e2e_{tag}_{}_{id}",
            std::process::id()
        ));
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
        Self(seed.wrapping_mul(6364136223846793005).wrapping_add(1))
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() >> 8) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn write_tekken_json(dir: &Path, vocab_size: usize) {
    let special_tokens = vec![
        json!({"rank": 0, "token_str": "<unk>", "is_control": true}),
        json!({"rank": 1, "token_str": "<s>", "is_control": true}),
        json!({"rank": 2, "token_str": "</s>", "is_control": true}),
        json!({"rank": 3, "token_str": "[INST]", "is_control": true}),
        json!({"rank": 4, "token_str": "[/INST]", "is_control": true}),
        json!({"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": true}),
        json!({"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": true}),
        json!({"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": true}),
        json!({"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": true}),
        json!({"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true}),
        json!({"rank": 10, "token_str": "[IMG]", "is_control": true}),
        json!({"rank": 11, "token_str": "<pad>", "is_control": true}),
        json!({"rank": 12, "token_str": "[IMG_BREAK]", "is_control": true}),
        json!({"rank": 13, "token_str": "[IMG_END]", "is_control": true}),
        json!({"rank": 14, "token_str": "[PREFIX]", "is_control": true}),
        json!({"rank": 15, "token_str": "[MIDDLE]", "is_control": true}),
        json!({"rank": 16, "token_str": "[SUFFIX]", "is_control": true}),
        json!({"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true}),
        json!({"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true}),
        json!({"rank": 19, "token_str": "[TOOL_CONTENT]", "is_control": true}),
        json!({"rank": 32, "token_str": "[ARGS]", "is_control": true}),
        json!({"rank": 33, "token_str": "[CALL_ID]", "is_control": true}),
        json!({"rank": 34, "token_str": "[THINK]", "is_control": false}),
        json!({"rank": 35, "token_str": "[/THINK]", "is_control": false}),
        json!({"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true}),
        json!({"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true}),
    ];
    let mut vocab = Vec::with_capacity(260);
    for byte in 0u8..=255 {
        vocab.push(json!({"rank": byte as u32, "token_bytes": base64_encode(&[byte])}));
    }
    let tekken = json!({
        "config": {
            "version": "v15",
            "default_vocab_size": vocab_size,
            "default_num_special_tokens": 1000
        },
        "special_tokens": special_tokens,
        "vocab": vocab
    });
    fs::write(dir.join("tekken.json"), serde_json::to_vec(&tekken).unwrap()).unwrap();
}

struct TensorBuf {
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn bf16_buf(shape: &[usize], rng: &mut Rng, scale: f32, bias: f32) -> TensorBuf {
    let n: usize = shape.iter().product();
    let mut bytes = Vec::with_capacity(n * 2);
    for _ in 0..n {
        bytes.extend_from_slice(&f32_to_bf16_rne(rng.next_f32(scale) + bias).to_le_bytes());
    }
    TensorBuf { dtype: "BF16", shape: shape.to_vec(), bytes }
}

fn f32_buf(shape: &[usize], rng: &mut Rng, scale: f32, bias: f32) -> TensorBuf {
    let n: usize = shape.iter().product();
    let mut bytes = Vec::with_capacity(n * 4);
    for _ in 0..n {
        bytes.extend_from_slice(&(rng.next_f32(scale) + bias).to_le_bytes());
    }
    TensorBuf { dtype: "F32", shape: shape.to_vec(), bytes }
}

fn u32_buf(shape: &[usize], rng: &mut Rng) -> TensorBuf {
    let n: usize = shape.iter().product();
    let mut bytes = Vec::with_capacity(n * 4);
    for _ in 0..n {
        bytes.extend_from_slice(&rng.next_u32().to_le_bytes());
    }
    TensorBuf { dtype: "U32", shape: shape.to_vec(), bytes }
}

fn write_safetensors(path: &Path, entries: &[(String, &TensorBuf)]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, buf) in entries {
        let end = offset + buf.bytes.len();
        header.insert(
            name.clone(),
            json!({
                "dtype": buf.dtype,
                "shape": buf.shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for (_, buf) in entries {
        out.extend_from_slice(&buf.bytes);
    }
    fs::write(path, out).unwrap();
}

#[derive(Clone, Copy)]
enum Variant {
    Mxfp4OnlineBf16Qscale,
    Mxfp4PrepackedU32Qscale,
    Oq3eAffine,
    Oq3hTrellis,
}

fn build_synthetic_checkpoint(dir: &Path, variant: Variant, seed: u64) {
    const VOCAB: usize = 2048;
    const DIM: usize = 256;
    const DENSE_HID: usize = 512;
    const K_LAT: usize = 256;
    const N_HID: usize = 256;
    const SH_HID: usize = 256;
    const EXPERTS: usize = 16;
    const DSA_H: usize = 16;
    const IDX_H: usize = 4;
    const GDP_H: usize = 2;
    const PATTERN: &str = "M-M*EME";

    let sharing = PATTERN
        .chars()
        .map(|c| if c == '*' { "full" } else { "off" })
        .collect::<Vec<_>>()
        .join(",");

    let params = json!({
        "dim": DIM,
        "n_layers": PATTERN.len(),
        "head_dim": 256,
        "hidden_dim": DENSE_HID,
        "n_heads": DSA_H,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": VOCAB,
        "tied_embeddings": false,
        "max_position_embeddings": 4096,
        "nope": "true",
        "hybrid_layer_pattern": PATTERN,
        "layer_naming_convention": "v2",
        "ffn_type": "clamped_relu_squared",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": true,
        "dsa": {
            "topk": 16,
            "n_heads": IDX_H,
            "head_dim": 128,
            "rope_head_dim": 64,
            "match_nope": true,
            "ssmax_scaling": true,
            "norm_eps": 1e-6,
            "sharing": sharing,
            "fp8_indexer": true,
            "fp8_kv_cache": true
        },
        "gdp": {
            "n_qk_heads": GDP_H,
            "n_v_heads": GDP_H,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "sigmoid",
            "decay": {"activation": "softplus", "lower_bound": null},
            "num_householder": 3
        },
        "moe": {
            "num_experts": EXPERTS,
            "num_experts_per_tok": 4,
            "num_expert_groups": 4,
            "num_expert_groups_per_tok": 2,
            "routed_scale": 2.5,
            "expert_hidden_dim": N_HID,
            "num_shared_experts": 1,
            "expert_latent_dim": K_LAT,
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
                "retention": {"init": 0.9, "max_forget": 0.2}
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
    });
    fs::write(dir.join("params.json"), serde_json::to_vec_pretty(&params).unwrap()).unwrap();
    write_tekken_json(dir, VOCAB);

    match variant {
        Variant::Oq3eAffine => {
            let companion = json!({
                "quantization": {"bits": 3, "group_size": 128}
            });
            fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&companion).unwrap()).unwrap();
        }
        Variant::Oq3hTrellis => {
            let companion = json!({
                "omlx_oqh": {
                    "version": 2,
                    "tensors": {
                        "layers.3.experts.w1": {"code": "t3"},
                        "layers.3.experts.w2": {"code": "t3"},
                        "layers.5.experts.w1": {"code": "t3"},
                        "layers.5.experts.w2": {"code": "t3"}
                    }
                }
            });
            fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&companion).unwrap()).unwrap();
        }
        _ => {}
    }

    let mut rng = Rng::new(seed);
    let mut tensors: BTreeMap<String, TensorBuf> = BTreeMap::new();
    let prepacked = matches!(variant, Variant::Mxfp4PrepackedU32Qscale | Variant::Oq3eAffine | Variant::Oq3hTrellis);

    let insert_qscale_linear = |prefix: &str,
                                rows: usize,
                                cols: usize,
                                tensors: &mut BTreeMap<String, TensorBuf>,
                                rng: &mut Rng| {
        let groups = cols / 32;
        let mut w_u16 = Vec::with_capacity(rows * cols);
        let mut s_f32 = Vec::with_capacity(rows * groups);
        for _ in 0..rows {
            for _ in 0..groups {
                let ue8m0 = (121 + (rng.next_u32() % 6)) as u8;
                let sc = f32::from_bits((ue8m0 as u32) << 23);
                s_f32.push(sc);
                for _ in 0..32 {
                    let code = ((rng.next_u32() % 64) as u8) | (((rng.next_u32() & 1) as u8) << 7);
                    w_u16.push(f32_to_bf16_rne(dequant_fp8_e4m3(code) * sc));
                }
            }
        }
        if prepacked {
            let (packed_u8, scales_u8) = pack_block_fp8_to_mxfp8(&w_u16, &s_f32, rows, cols).unwrap();
            tensors.insert(
                format!("{prefix}.weight"),
                TensorBuf { dtype: "U32", shape: vec![rows, cols / 4], bytes: packed_u8 },
            );
            tensors.insert(
                format!("{prefix}.qscale_weight"),
                TensorBuf { dtype: "U8", shape: vec![rows, groups], bytes: scales_u8 },
            );
        } else {
            let mut wb = Vec::with_capacity(w_u16.len() * 2);
            for u in w_u16 {
                wb.extend_from_slice(&u.to_le_bytes());
            }
            let mut sb = Vec::with_capacity(s_f32.len() * 4);
            for s in s_f32 {
                sb.extend_from_slice(&s.to_le_bytes());
            }
            tensors.insert(
                format!("{prefix}.weight"),
                TensorBuf { dtype: "BF16", shape: vec![rows, cols], bytes: wb },
            );
            tensors.insert(
                format!("{prefix}.qscale_weight"),
                TensorBuf { dtype: "F32", shape: vec![rows, groups], bytes: sb },
            );
        }
    };

    tensors.insert("tok_embeddings.weight".into(), bf16_buf(&[VOCAB, DIM], &mut rng, 0.15, 0.0));
    tensors.insert("wide_residual_readout.read_logit".into(), f32_buf(&[3], &mut rng, 0.3, 0.0));
    tensors.insert("norm.weight".into(), bf16_buf(&[DIM], &mut rng, 0.1, 1.0));
    tensors.insert("output.weight".into(), bf16_buf(&[VOCAB, DIM], &mut rng, 0.08, 0.0));

    let add_gdp = |layer: usize, tensors: &mut BTreeMap<String, TensorBuf>, rng: &mut Rng| {
        let p = format!("layers.{layer}.");
        tensors.insert(format!("{p}attention_norm.weight"), bf16_buf(&[DIM], rng, 0.1, 1.0));
        tensors.insert(format!("{p}attention_connection.reader.read_logit"), f32_buf(&[3], rng, 0.3, 0.0));
        tensors.insert(format!("{p}attention_connection.writer.discount.retention_logit"), f32_buf(&[3], rng, 0.3, 0.0));
        tensors.insert(format!("{p}attention_connection.writer.write_logit"), f32_buf(&[3], rng, 0.3, 0.0));
        tensors.insert(format!("{p}attention.wq.weight"), bf16_buf(&[GDP_H * 128, DIM], rng, 0.08, 0.0));
        tensors.insert(format!("{p}attention.wk.weight"), bf16_buf(&[3 * GDP_H * 128, DIM], rng, 0.08, 0.0));
        tensors.insert(format!("{p}attention.wv.weight"), bf16_buf(&[3 * GDP_H * 64, DIM], rng, 0.08, 0.0));
        tensors.insert(format!("{p}attention.w_beta.weight"), bf16_buf(&[3 * GDP_H, DIM], rng, 0.08, 0.0));
        tensors.insert(format!("{p}attention.w_decay.weight"), bf16_buf(&[GDP_H, DIM], rng, 0.08, 0.0));
        tensors.insert(format!("{p}attention.wo_gate.weight"), bf16_buf(&[GDP_H * 64, DIM], rng, 0.08, 0.0));
        tensors.insert(format!("{p}attention.wo.weight"), bf16_buf(&[DIM, GDP_H * 64], rng, 0.08, 0.0));
        tensors.insert(format!("{p}attention.q_conv1d.weight"), bf16_buf(&[GDP_H * 128, 4], rng, 0.1, 0.0));
        tensors.insert(format!("{p}attention.k_conv1d.weight"), bf16_buf(&[3 * GDP_H * 128, 4], rng, 0.1, 0.0));
        tensors.insert(format!("{p}attention.v_conv1d.weight"), bf16_buf(&[3 * GDP_H * 64, 4], rng, 0.1, 0.0));
        tensors.insert(format!("{p}attention.decay.A_log"), f32_buf(&[GDP_H], rng, 0.2, 0.0));
        tensors.insert(format!("{p}attention.decay.dt_bias"), f32_buf(&[GDP_H], rng, 0.2, 0.0));
        tensors.insert(format!("{p}attention.o_norm.weight"), bf16_buf(&[GDP_H * 64], rng, 0.1, 1.0));
    };

    // Block 0: GdpDense (sublayers 0, 1)
    add_gdp(0, &mut tensors, &mut rng);
    tensors.insert("layers.1.ffn_norm.weight".into(), bf16_buf(&[DIM], &mut rng, 0.1, 1.0));
    tensors.insert("layers.1.ffn_connection.reader.read_logit".into(), f32_buf(&[3], &mut rng, 0.3, 0.0));
    tensors.insert("layers.1.ffn_connection.writer.discount.retention_logit".into(), f32_buf(&[3], &mut rng, 0.3, 0.0));
    tensors.insert("layers.1.ffn_connection.writer.write_logit".into(), f32_buf(&[3], &mut rng, 0.3, 0.0));
    insert_qscale_linear("layers.1.ffn.ffn.w1", DENSE_HID, DIM, &mut tensors, &mut rng);
    insert_qscale_linear("layers.1.ffn.ffn.w2", DIM, DENSE_HID, &mut tensors, &mut rng);

    // Block 1: GdpOnly (sublayer 2)
    add_gdp(2, &mut tensors, &mut rng);

    // Block 2: DsaMoe (sublayers 3, 4)
    tensors.insert("layers.3.attention_norm.weight".into(), bf16_buf(&[DIM], &mut rng, 0.1, 1.0));
    tensors.insert("layers.3.attention_connection.reader.read_logit".into(), f32_buf(&[3], &mut rng, 0.3, 0.0));
    tensors.insert("layers.3.attention_connection.writer.discount.retention_logit".into(), f32_buf(&[3], &mut rng, 0.3, 0.0));
    tensors.insert("layers.3.attention_connection.writer.write_logit".into(), f32_buf(&[3], &mut rng, 0.3, 0.0));
    insert_qscale_linear("layers.3.attention.wq", DSA_H * 256, DIM, &mut tensors, &mut rng);
    insert_qscale_linear("layers.3.attention.wk", 256, DIM, &mut tensors, &mut rng);
    insert_qscale_linear("layers.3.attention.wv", 256, DIM, &mut tensors, &mut rng);
    insert_qscale_linear("layers.3.attention.wo", DIM, DSA_H * 256, &mut tensors, &mut rng);
    tensors.insert("layers.3.attention.indexer.q_input_norm.weight".into(), bf16_buf(&[DIM], &mut rng, 0.1, 1.0));
    tensors.insert("layers.3.attention.indexer.q_input_norm.bias".into(), bf16_buf(&[DIM], &mut rng, 0.05, 0.0));
    insert_qscale_linear("layers.3.attention.indexer.wq_b", IDX_H * 128, DIM, &mut tensors, &mut rng);
    tensors.insert("layers.3.attention.indexer.wk.weight".into(), bf16_buf(&[128, DIM], &mut rng, 0.08, 0.0));
    tensors.insert("layers.3.attention.indexer.k_norm.weight".into(), bf16_buf(&[128], &mut rng, 0.1, 1.0));
    tensors.insert("layers.3.attention.indexer.k_norm.bias".into(), bf16_buf(&[128], &mut rng, 0.05, 0.0));
    tensors.insert("layers.3.attention.indexer.weights_proj.weight".into(), bf16_buf(&[IDX_H, DIM], &mut rng, 0.08, 0.0));

    // Block 3: GdpMoe (sublayers 5, 6)
    add_gdp(5, &mut tensors, &mut rng);

    // MoE tensors on sublayers 3 and 5
    for layer in [3usize, 5usize] {
        let p = format!("layers.{layer}.");
        tensors.insert(format!("{p}ffn_norm.weight"), bf16_buf(&[DIM], &mut rng, 0.1, 1.0));
        tensors.insert(format!("{p}ffn_connection.reader.read_logit"), f32_buf(&[3], &mut rng, 0.3, 0.0));
        tensors.insert(format!("{p}ffn_connection.writer.discount.retention_logit"), f32_buf(&[3], &mut rng, 0.3, 0.0));
        tensors.insert(format!("{p}ffn_connection.writer.write_logit"), f32_buf(&[3], &mut rng, 0.3, 0.0));
        tensors.insert(format!("{p}shortcut_moe_pre_norm.weight"), bf16_buf(&[DIM], &mut rng, 0.1, 1.0));
        tensors.insert(format!("{p}shortcut_moe_reader.read_logit"), f32_buf(&[3], &mut rng, 0.3, 0.0));
        tensors.insert(format!("{p}gate.weight"), bf16_buf(&[EXPERTS, DIM], &mut rng, 0.1, 0.0));
        tensors.insert(format!("{p}router_biases"), f32_buf(&[EXPERTS], &mut rng, 0.15, 0.0));
        insert_qscale_linear(&format!("{p}shared_experts.w1"), SH_HID, DIM, &mut tensors, &mut rng);
        insert_qscale_linear(&format!("{p}shared_experts.w2"), DIM, SH_HID, &mut tensors, &mut rng);
        tensors.insert(format!("{p}routed_expert_down_proj.weight"), bf16_buf(&[K_LAT, DIM], &mut rng, 0.08, 0.0));
        tensors.insert(format!("{p}routed_expert_norm.weight"), bf16_buf(&[K_LAT], &mut rng, 0.1, 1.0));
        tensors.insert(format!("{p}routed_expert_up_proj.weight"), bf16_buf(&[DIM, K_LAT], &mut rng, 0.08, 0.0));

        match variant {
            Variant::Mxfp4OnlineBf16Qscale | Variant::Mxfp4PrepackedU32Qscale => {
                for e in 0..EXPERTS {
                    let mut mk_mxfp4 = |proj: &str, out_d: usize, in_d: usize| {
                        let w_bytes = (0..(out_d * (in_d / 2)))
                            .map(|_| (rng.next_u32() & 0xff) as u8)
                            .collect();
                        let s_bytes = (0..(out_d * (in_d / 32)))
                            .map(|_| (121 + (rng.next_u32() % 6)) as u8)
                            .collect();
                        tensors.insert(
                            format!("{p}experts.{e}.{proj}.weight"),
                            TensorBuf { dtype: "U8", shape: vec![out_d, in_d / 2], bytes: w_bytes },
                        );
                        tensors.insert(
                            format!("{p}experts.{e}.{proj}.weight_scale"),
                            TensorBuf { dtype: "U8", shape: vec![out_d, in_d / 32], bytes: s_bytes },
                        );
                    };
                    mk_mxfp4("w1", N_HID, K_LAT);
                    mk_mxfp4("w2", K_LAT, N_HID);
                }
            }
            Variant::Oq3eAffine => {
                const BITS: usize = 3;
                const GS: usize = 128;
                tensors.insert(format!("{p}experts.w1.weight"), u32_buf(&[EXPERTS, N_HID, (K_LAT * BITS) / 32], &mut rng));
                tensors.insert(format!("{p}experts.w1.scales"), bf16_buf(&[EXPERTS, N_HID, K_LAT / GS], &mut rng, 0.02, 0.0));
                tensors.insert(format!("{p}experts.w1.biases"), bf16_buf(&[EXPERTS, N_HID, K_LAT / GS], &mut rng, 0.02, 0.0));
                tensors.insert(format!("{p}experts.w2.weight"), u32_buf(&[EXPERTS, K_LAT, (N_HID * BITS) / 32], &mut rng));
                tensors.insert(format!("{p}experts.w2.scales"), bf16_buf(&[EXPERTS, K_LAT, N_HID / GS], &mut rng, 0.02, 0.0));
                tensors.insert(format!("{p}experts.w2.biases"), bf16_buf(&[EXPERTS, K_LAT, N_HID / GS], &mut rng, 0.02, 0.0));
            }
            Variant::Oq3hTrellis => {
                const WPT: usize = 24;
                tensors.insert(format!("{p}experts.w1.tq_words"), u32_buf(&[EXPERTS, N_HID, (K_LAT * WPT) / 256], &mut rng));
                tensors.insert(format!("{p}experts.w1.tq_rscale"), f32_buf(&[EXPERTS, N_HID], &mut rng, 0.001, 0.0015));
                tensors.insert(format!("{p}experts.w1.tq_isign"), u32_buf(&[K_LAT / 256, 256 / 32], &mut rng));
                tensors.insert(format!("{p}experts.w1.tq_osign"), u32_buf(&[EXPERTS, N_HID / 128, 4], &mut rng));
                tensors.insert(format!("{p}experts.w2.tq_words"), u32_buf(&[EXPERTS, K_LAT, (N_HID * WPT) / 256], &mut rng));
                tensors.insert(format!("{p}experts.w2.tq_rscale"), f32_buf(&[EXPERTS, K_LAT], &mut rng, 0.001, 0.0015));
                tensors.insert(format!("{p}experts.w2.tq_isign"), u32_buf(&[EXPERTS, N_HID / 256, 256 / 32], &mut rng));
                tensors.insert(format!("{p}experts.w2.tq_osign"), u32_buf(&[EXPERTS, K_LAT / 128, 4], &mut rng));
            }
        }
    }

    // Split across two numbered consolidated shards to exercise multi-shard streaming.
    let all: Vec<(String, &TensorBuf)> = tensors.iter().map(|(k, v)| (k.clone(), v)).collect();
    let mid = all.len() / 2;
    write_safetensors(&dir.join("consolidated-00001-of-00002.safetensors"), &all[..mid]);
    write_safetensors(&dir.join("consolidated-00002-of-00002.safetensors"), &all[mid..]);
}

#[test]
fn nemochonk_four_formats_w1_to_w4_zero_ulp_and_rollback() {
    let dir_online = ScratchDir::new("online");
    let dir_prepack = ScratchDir::new("prepack");
    build_synthetic_checkpoint(dir_online.path(), Variant::Mxfp4OnlineBf16Qscale, 5101);
    build_synthetic_checkpoint(dir_prepack.path(), Variant::Mxfp4PrepackedU32Qscale, 5101);

    let chat = Chat::load(dir_online.path()).unwrap();
    assert_eq!(chat.dialect_kind(), Some(DialectKind::Mistral5));

    let m_online = TextModel::load_nemochonk_for_context(dir_online.path(), 4, 512, None).unwrap();
    let m_prepack = TextModel::load_nemochonk_for_context(dir_prepack.path(), 4, 512, None).unwrap();
    assert_eq!(m_online.kind(), ModelKind::NemoChonk);

    let prompts: [Vec<u32>; 4] = [
        vec![1, 3, 1072, 1101, 1108, 1108, 1111, 4],
        vec![1, 3, 1065, 1066, 1067, 1068, 1069, 1070, 1071, 1072, 1073, 4],
        vec![1, 3, 1080, 1081, 1082, 4],
        vec![1, 3, 1072, 1101, 1108, 1108, 1111, 4],
    ];

    // 1. Online (BF16, F32) qscale repack vs prepacked (U32, U8) 0-ULP parity.
    let mut s_on = m_online.session(256).unwrap();
    let mut s_pr = m_prepack.session(256).unwrap();
    let out_on = s_on.prefill(&prompts[0]).unwrap();
    let out_pr = s_pr.prefill(&prompts[0]).unwrap();
    assert_eq!(out_on.token_id, out_pr.token_id);
    assert_eq!(
        out_on.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        out_pr.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "online BF16/F32 qscale repack must match prepacked U32/U8 at 0 ULP"
    );

    // 2. W=1 vs W=4 0-ULP parity over 8 decode steps.
    let mut seq_tokens: [Vec<u32>; 4] = Default::default();
    for i in 0..4 {
        let mut s = m_prepack.session(256).unwrap();
        let mut tok = s.prefill(&prompts[i]).unwrap().token_id;
        seq_tokens[i].push(tok);
        for _ in 0..8 {
            tok = s.decode_greedy(tok).unwrap();
            seq_tokens[i].push(tok);
        }
    }

    let mut s0 = m_prepack.session(256).unwrap();
    let mut s1 = m_prepack.session(256).unwrap();
    let mut s2 = m_prepack.session(256).unwrap();
    let mut s3 = m_prepack.session(256).unwrap();
    let mut batch_cur = [
        s0.prefill(&prompts[0]).unwrap().token_id,
        s1.prefill(&prompts[1]).unwrap().token_id,
        s2.prefill(&prompts[2]).unwrap().token_id,
        s3.prefill(&prompts[3]).unwrap().token_id,
    ];
    let mut batch_tokens: [Vec<u32>; 4] = [
        vec![batch_cur[0]],
        vec![batch_cur[1]],
        vec![batch_cur[2]],
        vec![batch_cur[3]],
    ];
    for _ in 0..8 {
        let mut lanes = [
            (&mut s0, batch_cur[0]),
            (&mut s1, batch_cur[1]),
            (&mut s2, batch_cur[2]),
            (&mut s3, batch_cur[3]),
        ];
        let next = m_prepack.decode_batch_greedy(&mut lanes).unwrap();
        for i in 0..4 {
            batch_cur[i] = next[i];
            batch_tokens[i].push(next[i]);
        }
    }
    assert_eq!(batch_tokens, seq_tokens, "W=4 batch decode must match W=1 bit-for-bit");

    // 3. SessionTransaction savepoint / rollback / commit 0-ULP replay.
    let mut stx = m_prepack.session(256).unwrap();
    let first = stx.prefill(&prompts[1]).unwrap().token_id;
    let sp = stx.savepoint().unwrap();
    let expected = stx.decode(first).unwrap();
    stx.rollback(sp).unwrap();
    let mut probe = first;
    for _ in 0..6 {
        probe = stx.decode_greedy(probe).unwrap();
    }
    stx.rollback(sp).unwrap();
    let replayed = stx.decode(first).unwrap();
    stx.commit(sp).unwrap();
    assert_eq!(expected.token_id, replayed.token_id);
    assert_eq!(
        expected.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        replayed.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "rollback replay must match at 0 ULP"
    );

    // 4. Companion config.json oQ3e (3-bit g=128) and oQ3h (V2 t3) checkpoints.
    for (tag, variant, expected_storage) in [
        ("oq3e", Variant::Oq3eAffine, RoutedExpertStorage::OqhAffine),
        ("oq3h", Variant::Oq3hTrellis, RoutedExpertStorage::OqhTrellis),
    ] {
        let dir = ScratchDir::new(tag);
        build_synthetic_checkpoint(dir.path(), variant, 5201);
        let manifest = NemoChonkManifest::inspect(dir.path()).unwrap();
        assert!(manifest.companion_quantization.is_some());
        assert!(manifest
            .key_plan
            .expert_banks
            .iter()
            .all(|b| b.storage == expected_storage));

        let model = TextModel::load_nemochonk_for_context(dir.path(), 2, 256, None).unwrap();
        let mut a = model.session(128).unwrap();
        let mut b = model.session(128).unwrap();
        let ta = a.prefill(&prompts[0]).unwrap().token_id;
        let tb = b.prefill(&prompts[1]).unwrap().token_id;
        let mut sa = model.session(128).unwrap();
        let mut sb = model.session(128).unwrap();
        let tsa = sa.prefill(&prompts[0]).unwrap().token_id;
        let tsb = sb.prefill(&prompts[1]).unwrap().token_id;
        let mut lanes = [(&mut a, ta), (&mut b, tb)];
        let pair = model.decode_batch_greedy(&mut lanes).unwrap();
        assert_eq!(pair[0], sa.decode_greedy(tsa).unwrap(), "{tag} lane 0 W=2 vs W=1");
        assert_eq!(pair[1], sb.decode_greedy(tsb).unwrap(), "{tag} lane 1 W=2 vs W=1");
    }
}

#[test]
fn nemochonk_streamed_embedding_matches_resident_and_drops_wired_bytes() {
    let dir = ScratchDir::new("stream_embed");
    build_synthetic_checkpoint(dir.path(), Variant::Mxfp4PrepackedU32Qscale, 5301);
    let manifest = NemoChonkManifest::inspect(dir.path()).unwrap();
    let embed_bytes = manifest.embed_table_bytes();
    assert_eq!(embed_bytes, 2048 * 256 * 2);

    let m_res =
        TextModel::load_nemochonk_for_context_admitted(dir.path(), 1, 256, None, true, false)
            .unwrap();
    let m_str =
        TextModel::load_nemochonk_for_context_admitted(dir.path(), 1, 256, None, true, true)
            .unwrap();
    assert_eq!(
        m_res.resident_weight_bytes() - m_str.resident_weight_bytes(),
        embed_bytes,
        "streamed embedding must drop resident weight bytes by exact embed_table_bytes"
    );

    let prompt = [1u32, 3, 1072, 1101, 1108, 1108, 1111, 4];
    let mut s_res = m_res.session(128).unwrap();
    let mut s_str = m_str.session(128).unwrap();
    let o_res = s_res.prefill(&prompt).unwrap();
    let o_str = s_str.prefill(&prompt).unwrap();
    assert_eq!(o_res.token_id, o_str.token_id);
    assert_eq!(
        o_res.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        o_str.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "streamed embedding must match resident embedding at 0 ULP"
    );
    let d_res = s_res.decode(o_res.token_id).unwrap();
    let d_str = s_str.decode(o_str.token_id).unwrap();
    assert_eq!(
        d_res.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        d_str.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
    );
}

#[test]
fn nemochonk_flash_normalized_sigmoid_logit_and_post_expert_norm() {
    let prompt = [1u32, 3, 1072, 1101, 1108, 1108, 1111, 4];

    let patch_params = |dir: &Path, renorm: &str, bias_space: &str, routed_scale: f32| {
        let p = dir.join("params.json");
        let mut val: Value = serde_json::from_slice(&fs::read(&p).unwrap()).unwrap();
        let moe = val.get_mut("moe").unwrap().as_object_mut().unwrap();
        moe.insert("renorm_strategy".into(), json!(renorm));
        moe.insert("router_bias_space".into(), json!(bias_space));
        moe.insert("routed_scale".into(), json!(routed_scale));
        fs::write(&p, serde_json::to_vec_pretty(&val).unwrap()).unwrap();
    };

    // 1. NORMALIZED_SIGMOID + logit matches explicit unbiased renorm at 0 ULP
    // and differs from after_bias under logit bias space.
    let dir_norm_sig = ScratchDir::new("norm_sig_logit");
    let dir_unbiased = ScratchDir::new("unbiased_logit");
    let dir_after = ScratchDir::new("after_bias_logit");
    for d in [&dir_norm_sig, &dir_unbiased, &dir_after] {
        build_synthetic_checkpoint(d.path(), Variant::Mxfp4PrepackedU32Qscale, 5401);
    }
    patch_params(dir_norm_sig.path(), "NORMALIZED_SIGMOID", "logit", 3.16);
    patch_params(dir_unbiased.path(), "unbiased", "logit", 3.16);
    patch_params(dir_after.path(), "after_bias", "logit", 3.16);

    let m_ns = TextModel::load_nemochonk_for_context(dir_norm_sig.path(), 1, 256, None).unwrap();
    let m_ub = TextModel::load_nemochonk_for_context(dir_unbiased.path(), 1, 256, None).unwrap();
    let m_ab = TextModel::load_nemochonk_for_context(dir_after.path(), 1, 256, None).unwrap();
    let o_ns = m_ns.session(128).unwrap().prefill(&prompt).unwrap();
    let o_ub = m_ub.session(128).unwrap().prefill(&prompt).unwrap();
    let o_ab = m_ab.session(128).unwrap().prefill(&prompt).unwrap();
    assert_eq!(
        o_ns.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        o_ub.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "NORMALIZED_SIGMOID with logit bias space must match unbiased renorm at 0 ULP"
    );
    let diff_ab = o_ns
        .logits
        .iter()
        .zip(o_ab.logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff_ab > 1e-5,
        "NORMALIZED_SIGMOID with logit bias space must differ from biased renorm (diff={diff_ab})"
    );

    // 2. Post-expert RMSNorm absorbs routed_scale rescaling before up_proj.
    let dir_s2 = ScratchDir::new("post_norm_s2");
    build_synthetic_checkpoint(dir_s2.path(), Variant::Mxfp4PrepackedU32Qscale, 5401);
    patch_params(dir_s2.path(), "NORMALIZED_SIGMOID", "logit", 6.32);
    let m_s2 = TextModel::load_nemochonk_for_context(dir_s2.path(), 1, 256, None).unwrap();
    let o_s2 = m_s2.session(128).unwrap().prefill(&prompt).unwrap();
    let scale_diff = o_ns
        .logits
        .iter()
        .zip(o_s2.logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        scale_diff < 2e-2,
        "post-expert RMSNorm must absorb routed_scale rescaling (diff={scale_diff})"
    );
}

#[test]
fn nemochonk_disk_snapshots_round_trip_and_suspend_slots() {
    let dir = ScratchDir::new("disk_snap");
    build_synthetic_checkpoint(dir.path(), Variant::Mxfp4PrepackedU32Qscale, 5501);
    let model = TextModel::load_nemochonk_for_context(dir.path(), 2, 4096, None).unwrap();
    let weights = model.fingerprint_source_weights(None).unwrap();
    assert_ne!(weights, [0; 32]);
    assert_eq!(model.source_weight_fingerprint(), Some(weights));

    let layout = model.layout();
    let chunk = layout.prefill_boundaries(4096)[0];
    let domain = layout.session_cache_domain(weights, Plan::EXACT, false, false);
    let ragged = layout.session_cache_domain(weights, Plan::EXACT, false, true);
    let prompt: Vec<u32> = (0..(chunk + 7)).map(|i| 7 + ((i as u32) * 13) % 2000).collect();

    let scope = CacheScope::durable(Arc::new(
        SessionCache::open(&dir.path().join("nemochonk-kv")).unwrap(),
    ));
    let open = |context, snapshots| SessionOpen {
        prompt: prompt.clone(),
        context,
        stop_ids: Vec::new(),
        mode: PrecisionMode::Exact,
        plan: Plan::EXACT,
        mtp: false,
        dflash2: false,
        snapshots,
        media: Vec::new(),
        qsa_paging: Default::default(),
    };
    let snapshots = |plan| Snapshots {
        scope: scope.clone(),
        canonical: domain.clone(),
        ragged: ragged.clone(),
        plan,
        restored: None,
        weights: model.streaming_weights(),
    };
    let readout = Readout {
        spec: SamplingSpec {
            temperature: 0.0,
            ..SamplingSpec::default()
        },
        mask: None,
    };

    let mut device = ModelDevice::new(&model);
    device
        .open(0, open(Some(chunk * 2), Some(snapshots(None))))
        .unwrap();
    assert_eq!(device.prefill(0, &readout).unwrap(), None);
    assert!(device.can_suspend_slot(0));
    let deadline = std::time::Instant::now() + SUSPEND_DURABLE_TIMEOUT;
    let suspended = device
        .suspend_slot(0, false, deadline)
        .unwrap()
        .expect("disk spill");
    assert!(!device.can_suspend_slot(0));
    assert_eq!(
        device.resume_slot(0, suspended, None).unwrap().cached_tokens,
        chunk
    );
    let seed = device.prefill(0, &readout).unwrap().unwrap();

    // Cross-slot disk prefix reopen must match baseline at 0 ULP.
    let plan = scope.probe(&domain, &prompt, &[chunk]).unwrap();
    assert!(scope.verify_durable_plan(&plan));
    let mut from_disk = snapshots(Some((plan, false)));
    from_disk.load_restored().unwrap();
    assert_eq!(
        device.open(1, open(None, Some(from_disk))).unwrap().cached_tokens,
        chunk
    );
    assert_eq!(device.prefill(1, &readout).unwrap(), Some(seed));

    let mut reference = model.session(chunk * 2).unwrap();
    reference.set_precision_mode(PrecisionMode::Exact);
    let expected_prefill = reference.prefill(&prompt).unwrap();
    assert_eq!(seed, expected_prefill.token_id);
    let expected_decode = reference.decode(seed).unwrap();

    // Bad block must fail cleanly and leave restored.consumed() == 0.
    let loaded_plan = scope.probe(&domain, &prompt, &[chunk]).unwrap();
    let loaded = scope.load(&loaded_plan).unwrap();
    let mut restored = model.session_unbounded().unwrap();
    restored.set_precision_mode(PrecisionMode::Exact);
    let first = loaded.read_block(0).unwrap();
    let bad_blocks: &[&[u8]] = &[(*first).as_ref(), &[]];
    assert!(restored
        .start_text_prefill_restored(prompt.clone(), chunk, bad_blocks, loaded.anchor())
        .is_err());
    assert_eq!(restored.consumed(), 0);

    // Valid restore must match baseline decode logits bit-for-bit.
    loaded.start(&mut restored, prompt).unwrap();
    assert_eq!(restored.prefill_step_greedy().unwrap(), Some(seed));
    assert!(restored
        .decode(seed)
        .unwrap()
        .logits
        .into_iter()
        .map(f32::to_bits)
        .eq(expected_decode.logits.into_iter().map(f32::to_bits)));
}
