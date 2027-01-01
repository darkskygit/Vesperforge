use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

use serde_json::{json, Value};
use vesperforge::nemochonk_loader::{dequant_fp8_e4m3, f32_to_bf16_rne, pack_block_fp8_to_mxfp8};

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "vf_cli_nemochonk_{tag}_{}_{id}",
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

fn write_safetensors(path: &Path, entries: &[(String, &TensorBuf)]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, buf) in entries {
        let end = offset + buf.bytes.len();
        header.insert(
            name.clone(),
            json!({"dtype": buf.dtype, "shape": buf.shape, "data_offsets": [offset, end]}),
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

fn write_synthetic_cli_checkpoint(dir: &Path, seed: u64) {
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
    let vocab: Vec<Value> = (0u8..=255)
        .map(|b| json!({"rank": b as u32, "token_bytes": base64_encode(&[b])}))
        .collect();
    let tekken = json!({
        "config": {
            "version": "v15",
            "default_vocab_size": VOCAB,
            "default_num_special_tokens": 1000
        },
        "special_tokens": special_tokens,
        "vocab": vocab
    });
    fs::write(dir.join("tekken.json"), serde_json::to_vec(&tekken).unwrap()).unwrap();

    let mut rng = Rng::new(seed);
    let mut tensors: BTreeMap<String, TensorBuf> = BTreeMap::new();
    let insert_mxfp8 = |prefix: &str,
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
        let (packed_u8, scales_u8) = pack_block_fp8_to_mxfp8(&w_u16, &s_f32, rows, cols).unwrap();
        tensors.insert(
            format!("{prefix}.weight"),
            TensorBuf { dtype: "U32", shape: vec![rows, cols / 4], bytes: packed_u8 },
        );
        tensors.insert(
            format!("{prefix}.qscale_weight"),
            TensorBuf { dtype: "U8", shape: vec![rows, groups], bytes: scales_u8 },
        );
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

    add_gdp(0, &mut tensors, &mut rng);
    tensors.insert("layers.1.ffn_norm.weight".into(), bf16_buf(&[DIM], &mut rng, 0.1, 1.0));
    tensors.insert("layers.1.ffn_connection.reader.read_logit".into(), f32_buf(&[3], &mut rng, 0.3, 0.0));
    tensors.insert("layers.1.ffn_connection.writer.discount.retention_logit".into(), f32_buf(&[3], &mut rng, 0.3, 0.0));
    tensors.insert("layers.1.ffn_connection.writer.write_logit".into(), f32_buf(&[3], &mut rng, 0.3, 0.0));
    insert_mxfp8("layers.1.ffn.ffn.w1", DENSE_HID, DIM, &mut tensors, &mut rng);
    insert_mxfp8("layers.1.ffn.ffn.w2", DIM, DENSE_HID, &mut tensors, &mut rng);

    add_gdp(2, &mut tensors, &mut rng);

    tensors.insert("layers.3.attention_norm.weight".into(), bf16_buf(&[DIM], &mut rng, 0.1, 1.0));
    tensors.insert("layers.3.attention_connection.reader.read_logit".into(), f32_buf(&[3], &mut rng, 0.3, 0.0));
    tensors.insert("layers.3.attention_connection.writer.discount.retention_logit".into(), f32_buf(&[3], &mut rng, 0.3, 0.0));
    tensors.insert("layers.3.attention_connection.writer.write_logit".into(), f32_buf(&[3], &mut rng, 0.3, 0.0));
    insert_mxfp8("layers.3.attention.wq", DSA_H * 256, DIM, &mut tensors, &mut rng);
    insert_mxfp8("layers.3.attention.wk", 256, DIM, &mut tensors, &mut rng);
    insert_mxfp8("layers.3.attention.wv", 256, DIM, &mut tensors, &mut rng);
    insert_mxfp8("layers.3.attention.wo", DIM, DSA_H * 256, &mut tensors, &mut rng);
    tensors.insert("layers.3.attention.indexer.q_input_norm.weight".into(), bf16_buf(&[DIM], &mut rng, 0.1, 1.0));
    tensors.insert("layers.3.attention.indexer.q_input_norm.bias".into(), bf16_buf(&[DIM], &mut rng, 0.05, 0.0));
    insert_mxfp8("layers.3.attention.indexer.wq_b", IDX_H * 128, DIM, &mut tensors, &mut rng);
    tensors.insert("layers.3.attention.indexer.wk.weight".into(), bf16_buf(&[128, DIM], &mut rng, 0.08, 0.0));
    tensors.insert("layers.3.attention.indexer.k_norm.weight".into(), bf16_buf(&[128], &mut rng, 0.1, 1.0));
    tensors.insert("layers.3.attention.indexer.k_norm.bias".into(), bf16_buf(&[128], &mut rng, 0.05, 0.0));
    tensors.insert("layers.3.attention.indexer.weights_proj.weight".into(), bf16_buf(&[IDX_H, DIM], &mut rng, 0.08, 0.0));

    add_gdp(5, &mut tensors, &mut rng);

    for layer in [3usize, 5usize] {
        let p = format!("layers.{layer}.");
        tensors.insert(format!("{p}ffn_norm.weight"), bf16_buf(&[DIM], &mut rng, 0.1, 1.0));
        tensors.insert(format!("{p}ffn_connection.reader.read_logit"), f32_buf(&[3], &mut rng, 0.3, 0.0));
        tensors.insert(format!("{p}ffn_connection.writer.discount.retention_logit"), f32_buf(&[3], &mut rng, 0.3, 0.0));
        tensors.insert(format!("{p}ffn_connection.writer.write_logit"), f32_buf(&[3], &mut rng, 0.3, 0.0));
        tensors.insert(format!("{p}shortcut_moe_norm.weight"), bf16_buf(&[DIM], &mut rng, 0.1, 1.0));
        tensors.insert(format!("{p}shortcut_moe_connection.reader.read_logit"), f32_buf(&[3], &mut rng, 0.3, 0.0));
        tensors.insert(format!("{p}gate.weight"), bf16_buf(&[EXPERTS, DIM], &mut rng, 0.1, 0.0));
        tensors.insert(format!("{p}gate.e_score_correction_bias"), f32_buf(&[EXPERTS], &mut rng, 0.15, 0.0));
        insert_mxfp8(&format!("{p}shared_experts.w1"), SH_HID, DIM, &mut tensors, &mut rng);
        insert_mxfp8(&format!("{p}shared_experts.w2"), DIM, SH_HID, &mut tensors, &mut rng);
        tensors.insert(format!("{p}routed_expert_down_proj.weight"), bf16_buf(&[K_LAT, DIM], &mut rng, 0.08, 0.0));
        tensors.insert(format!("{p}routed_expert_down_norm.weight"), bf16_buf(&[K_LAT], &mut rng, 0.1, 1.0));
        tensors.insert(format!("{p}routed_expert_up_proj.weight"), bf16_buf(&[DIM, K_LAT], &mut rng, 0.08, 0.0));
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

    let all: Vec<(String, &TensorBuf)> = tensors.iter().map(|(k, v)| (k.clone(), v)).collect();
    let mid = all.len() / 2;
    write_safetensors(&dir.join("consolidated-00001-of-00002.safetensors"), &all[..mid]);
    write_safetensors(&dir.join("consolidated-00002-of-00002.safetensors"), &all[mid..]);
}

#[test]
fn cli_prompt_batch_w4_parity_and_probe_on_nemochonk() {
    let dir = ScratchDir::new("e2e");
    write_synthetic_cli_checkpoint(dir.path(), 7101);

    // 1. Single-prompt JSON run with Mistral5 chat assembly.
    let run_out = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
        .arg("--model")
        .arg(dir.path())
        .args(["--prompt", "Hello", "--max-tokens", "8", "--json", "--quiet"])
        .output()
        .unwrap();
    assert!(
        run_out.status.success(),
        "prompt failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr)
    );
    let parsed: Value = serde_json::from_slice(&run_out.stdout).unwrap();
    assert!(parsed.get("text").is_some(), "expected text field in JSON output: {parsed}");
    assert!(
        !parsed["text"].as_str().unwrap_or_default().contains("[THINK]"),
        "control token [THINK] must never leak into output text"
    );

    // 2. Batch W=4 vs W=1 bit-for-bit token parity.
    let req_path = dir.path().join("requests.jsonl");
    let reqs = [
        json!({"id": "r0", "prompt": "Hello", "max_tokens": 8, "return_token_ids": true}),
        json!({"id": "r1", "prompt": "Alpha beta gamma", "max_tokens": 8, "return_token_ids": true}),
        json!({"id": "r2", "prompt": "One two", "max_tokens": 8, "return_token_ids": true}),
        json!({"id": "r3", "prompt": "Hello", "max_tokens": 8, "return_token_ids": true}),
    ];
    let body = reqs
        .iter()
        .map(|r| serde_json::to_string(r).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    fs::write(&req_path, body).unwrap();

    let run_batch = |streams: &str| -> BTreeMap<String, Value> {
        let out = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
            .arg("--model")
            .arg(dir.path())
            .arg("--requests")
            .arg(&req_path)
            .args(["--streams", streams, "--quiet"])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "batch streams={streams} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let mut by_id = BTreeMap::new();
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            if line.trim().is_empty() {
                continue;
            }
            let row: Value = serde_json::from_str(line).unwrap();
            if row.get("type").and_then(|v| v.as_str()) != Some("request") {
                continue;
            }
            let id = row["id"].as_str().unwrap().to_owned();
            by_id.insert(id, row);
        }
        assert_eq!(by_id.len(), 4);
        by_id
    };

    let w1 = run_batch("1");
    let w4 = run_batch("4");
    for id in ["r0", "r1", "r2", "r3"] {
        assert_eq!(
            w1[id]["token_ids"], w4[id]["token_ids"],
            "batch W=4 token_ids mismatch vs W=1 on {id}"
        );
        assert_eq!(
            w1[id]["output_tokens"], w4[id]["output_tokens"],
            "batch W=4 output_tokens mismatch vs W=1 on {id}"
        );
        assert_eq!(
            w1[id]["text"], w4[id]["text"],
            "batch W=4 text mismatch vs W=1 on {id}"
        );
        assert_eq!(
            w1[id]["reasoning"], w4[id]["reasoning"],
            "batch W=4 reasoning mismatch vs W=1 on {id}"
        );
    }

    // 3. Guard rejects unsupported MTP probing on NemoChonk checkpoints cleanly.
    let mtp_out = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
        .arg("--model")
        .arg(dir.path())
        .args(["--mtp-probe", "--prompt", "Hello"])
        .output()
        .unwrap();
    assert!(
        !mtp_out.status.success(),
        "expected --mtp-probe to reject NemoChonk cleanly"
    );
    let mtp_stderr = String::from_utf8_lossy(&mtp_out.stderr);
    assert!(
        mtp_stderr.contains("NemoChonk") && mtp_stderr.contains("mtp-probe"),
        "unexpected --mtp-probe error: {mtp_stderr}"
    );
}
