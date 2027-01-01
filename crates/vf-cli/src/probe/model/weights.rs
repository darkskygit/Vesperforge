//! Checkpoint encoding profile. Read headers only, after the measured requests finish.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::Serialize;
use serde_json::{Value, json};
use vesperforge::{chat::CliResult, gguf, moss_lora::SafetensorsHeader};

use super::digest;

#[derive(Default, Serialize)]
struct Group {
    layers: BTreeSet<u32>,
    tensors: u64,
    bytes: u64,
}

type Groups = BTreeMap<(&'static str, String, Vec<u64>), Group>;

fn role(name: &str) -> (&'static str, Option<u32>) {
    let mut parts = name.split('.');
    let layer = parts.find(|part| matches!(*part, "layers" | "blk")).and_then(|_| parts.next())
        .and_then(|n| n.parse().ok());
    let role = if name.contains(".mtp.") || name.starts_with("mtp.") || name.contains(".eh_proj.") {
        "draft"
    } else if name.contains("expert") || name.contains("_exps.") || name.contains("_shexp.") {
        if name.contains("down") || name.contains(".w2.") {
            "expert_down"
        } else if name.contains("gate") || name.contains("up") {
            "expert_gate_up"
        } else {
            "experts"
        }
    } else if name.starts_with("output.") || name.contains("lm_head") {
        "output"
    } else if name.contains("embed") || name.contains("engram") {
        "embedding"
    } else if name.contains("indexer") {
        "indexer"
    } else if name.contains("attn") || name.contains("attention") {
        "attention"
    } else if name.contains("mlp") || name.contains("ffn") {
        "mlp"
    } else {
        "other"
    };
    (role, layer)
}

fn group(groups: &mut Groups, name: &str, encoding: &str, shape: Vec<u64>, bytes: u64) {
    let (role, layer) = role(name);
    let entry = groups.entry((role, encoding.to_owned(), shape)).or_default();
    entry.layers.extend(layer);
    entry.bytes = entry.bytes.saturating_add(bytes);
    entry.tensors += 1;
}

fn rows(groups: Groups) -> Vec<Value> {
    groups.into_iter().map(|((role, encoding, shape), group)| {
        json!({
            "role":role, "encoding": encoding, "shape": shape,
            "layers":group.layers, "tensors":group.tensors, "bytes":group.bytes
        })
    }).collect()
}

fn profile_gguf(path: &Path, mtp: bool) -> CliResult<Value> {
    let cp = gguf::Checkpoint::open(path)?;
    let mut groups = Groups::new();
    let mut import_map: BTreeMap<(&'static str, &str, String), u64> = BTreeMap::new();
    let mut logical_bytes = 0u64;
    cp.visit_tensor_encodings(|name, shape, encoding, bytes| {
        group(&mut groups, name, encoding, shape.iter().map(|&n| n as u64).collect(), bytes);
        logical_bytes = logical_bytes.saturating_add(bytes);
    });
    cp.visit_import_encodings(mtp, |name, from, to, bytes| {
        let key = (role(name).0, from, to);
        let entry = import_map.entry(key).or_default();
        *entry = entry.saturating_add(bytes);
    })?;
    let config = serde_json::to_vec(&cp.config()?)?;
    let mut tokenizer = vesperforge::moss_lora::Sha256::new();
    for key in [
        "tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens", "tokenizer.ggml.merges",
        "tokenizer.ggml.scores", "tokenizer.ggml.token_type", "tokenizer.chat_template",
        "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
    ] {
        tokenizer.update(&serde_json::to_vec(cp.get(key))?);
    }
    Ok(json!({
        "format":"gguf", "source": rows(groups), "logical_source_bytes":logical_bytes,
        "config_sha256":digest(&config),
        "tokenizer_sha256":vesperforge::moss_lora::hex_sha256(&tokenizer.finalize()),
        "disk_bytes":cp.source_file_bytes()?,
        "head_declared":cp.has_mtp(),
        "import_layout":import_map.into_iter().map(|((role, source, import), bytes)| json!({
            "role":role, "source_encoding":source, "import_encoding":import,
            "estimated_import_bytes":bytes,
        })).collect::<Vec<_>>(),
        "import_layout_method":"gguf_repack_plan_before_join_and_streaming",
        "conversion_cache":"none",
    }))
}

fn safe_shard(root: &Path, name: &str) -> CliResult<PathBuf> {
    let relative = Path::new(name);
    let mut components = relative.components();
    if !matches!(components.next(), Some(Component::Normal(_))) || components.next().is_some()
        || relative.extension().and_then(|part| part.to_str()) != Some("safetensors")
    {
        return Err("Invalid SafeTensors shard name".into());
    }
    Ok(root.join(relative))
}

fn profile_safe(path: &Path) -> CliResult<Value> {
    let config = fs::read(path.join("config.json"))
        .or_else(|_| fs::read(path.join("params.json")))?;
    let raw: Value = serde_json::from_slice(&config)?;
    let mut shards = BTreeSet::new();
    let index = ["model.safetensors.index.json", "consolidated.safetensors.index.json"]
        .into_iter()
        .map(|name| path.join(name))
        .find(|p| p.is_file());
    if let Some(index) = index {
        let value: Value = serde_json::from_slice(&fs::read(index)?)?;
        let map = value["weight_map"].as_object().ok_or("Missing SafeTensors weight map")?;
        for name in map.values() {
            shards.insert(safe_shard(path, name.as_str().ok_or("Invalid SafeTensors index entry")?)?);
        }
    } else if path.join("model.safetensors").try_exists()? {
        shards.insert(path.join("model.safetensors"));
    } else if path.join("consolidated.safetensors").try_exists()? {
        shards.insert(path.join("consolidated.safetensors"));
    } else {
        // Some family loaders accept numbered shards without an index.
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let name = entry.file_name();
            if name.to_str().is_some_and(|s| {
                (s.starts_with("model-") || s.starts_with("consolidated-"))
                    && s.ends_with(".safetensors")
            }) {
                shards.insert(entry.path());
            }
        }
    }
    let separate_draft = path.join("mtp.safetensors");
    if separate_draft.try_exists()? {
        shards.insert(separate_draft);
    }
    if shards.is_empty() {
        return Err("No SafeTensors shards".into());
    }
    let mut groups = Groups::new();
    let mut disk_bytes = 0u64;
    let mut logical_bytes = 0u64;
    let mut head = false;
    for file in shards {
        let header = SafetensorsHeader::read(&file)?;
        disk_bytes = disk_bytes.saturating_add(header.file_len);
        for (name, tensor) in &header.tensors {
            let bytes = tensor.file_offset_end - tensor.file_offset_start;
            let encoding = dtype(&tensor.raw_dtype);
            group(&mut groups, name, encoding, tensor.shape.iter().map(|&n| n as u64).collect(), bytes);
            head |= role(name).0 == "draft";
            logical_bytes = logical_bytes.saturating_add(bytes);
        }
    }
    let quant = raw.get("quantization").or_else(|| raw.get("quantization_config"))
        .or_else(|| raw["text_config"].get("quantization")).unwrap_or(&Value::Null);
    let tokenizer_sha256 = ["tokenizer.json", "tekken.json", "tokenizer.model", "tiktoken.model"]
        .into_iter()
        .find_map(|name| fs::read(path.join(name)).ok())
        .map(|data| digest(&data));
    Ok(json!({
        "format":"safetensors","source":rows(groups),"disk_bytes":disk_bytes,
        "logical_source_bytes":logical_bytes,
        "config_sha256":digest(&config),
        "tokenizer_sha256":tokenizer_sha256,
        "head_declared":head,
        "declared_quantization": {
            "mode": quant["mode"].as_str().filter(|v| matches!(*v, "affine" | "mxfp4" | "nvfp4" | "mxfp8")),
            "method": quant["quant_method"].as_str().filter(|v| matches!(*v, "fp8" | "awq" | "gptq" | "compressed-tensors")),
            "group_size": quant["group_size"].as_i64(),
            "bits": quant["bits"].as_u64(),
        },
        "conversion_cache":"none",
    }))
}

fn dtype(raw: &str) -> &'static str {
    match raw {
        "BOOL" => "BOOL",
        "BF16" => "BF16",
        "F16" => "F16",
        "F32" => "F32",
        "F64" => "F64",
        "F8_E4M3" | "F8_E4M3FN" => "F8_E4M3",
        "F8_E5M2" => "F8_E5M2",
        "F4" | "F4_E2M1" => "F4_E2M1",
        "U8" => "U8",
        "I8" => "I8",
        "U16" => "U16",
        "I16" => "I16",
        "U32" => "U32",
        "I32" => "I32",
        "U64" => "U64",
        "I64" => "I64",
        _ => "unknown",
    }
}

pub(super) fn profile(path: &Path, mtp: bool) -> Value {
    let is_gguf = gguf::is_gguf(path);
    let result = if is_gguf { profile_gguf(path, mtp) } else { profile_safe(path) };
    result.unwrap_or_else(|_| json!({"status":"unavailable","reason":"checkpoint_header"}))
}

pub(super) fn resident_layout(model: &vesperforge::text::TextModel) -> Value {
    let mut groups = Groups::new();
    let available = model.visit_weight_layout(|name, encoding, shape, bytes, group_size, bits| {
        let layout = if group_size > 0 && bits > 0 {
            format!("{encoding}-g{group_size}-b{bits}")
        } else {
            encoding.to_owned()
        };
        group(&mut groups, name, &layout, shape.iter().map(|&n| n as u64).collect(), bytes);
    });
    if available {
        json!({"method":"named_array_metadata","groups":rows(groups)})
    } else {
        json!({"method":"unavailable"})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("vf-probe-weights-{tag}-{}-{n}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_safetensors(path: &Path, header: Value, payload_len: usize) {
        let bytes = serde_json::to_vec(&header).unwrap();
        let mut out = Vec::with_capacity(8 + bytes.len() + payload_len);
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&bytes);
        out.resize(out.len() + payload_len, 0);
        fs::write(path, out).unwrap();
    }

    fn push_gguf_str(buf: &mut Vec<u8>, text: &str) {
        buf.extend_from_slice(&(text.len() as u64).to_le_bytes());
        buf.extend_from_slice(text.as_bytes());
    }

    fn push_gguf_kv_str(buf: &mut Vec<u8>, key: &str, value: &str) {
        push_gguf_str(buf, key);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(buf, value);
    }

    fn push_gguf_kv_u32(buf: &mut Vec<u8>, key: &str, value: u32) {
        push_gguf_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&value.to_le_bytes());
    }

    fn push_gguf_kv_f32(buf: &mut Vec<u8>, key: &str, value: f32) {
        push_gguf_str(buf, key);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&value.to_le_bytes());
    }

    fn push_gguf_kv_str_array(buf: &mut Vec<u8>, key: &str, values: &[&str]) {
        push_gguf_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes()); // GGUF_TYPE_ARRAY
        buf.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
        buf.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            push_gguf_str(buf, value);
        }
    }

    #[test]
    fn role_maps_known_tensor_names_and_layer_indices() {
        for (name, expected_role, expected_layer) in [
            ("model.layers.3.self_attn.q_proj.weight", "attention", Some(3)),
            ("blk.12.ffn_down_exps.weight", "expert_down", Some(12)),
            ("blk.5.ffn_gate_exps.weight", "expert_gate_up", Some(5)),
            ("model.layers.0.mlp.down_proj.weight", "mlp", Some(0)),
            ("model.layers.4.indexer.k_proj.weight", "indexer", Some(4)),
            ("model.embed_tokens.weight", "embedding", None),
            ("lm_head.weight", "output", None),
            ("mtp.layers.0.eh_proj.weight", "draft", Some(0)),
            ("model.norm.weight", "other", None),
        ] {
            assert_eq!(role(name), (expected_role, expected_layer), "for {name}");
        }
    }

    #[test]
    fn safetensors_profile_groups_source_encodings_and_rejects_bad_shard_names() {
        let dir = temp_dir("safe");
        assert!(safe_shard(&dir, "../escape.safetensors").is_err());
        assert!(safe_shard(&dir, "sub/model.safetensors").is_err());
        assert!(safe_shard(&dir, "model.bin").is_err());
        assert!(safe_shard(&dir, "model-00001.safetensors").is_ok());

        fs::write(
            dir.join("config.json"),
            br#"{"quantization":{"mode":"affine","group_size":64,"bits":4}}"#,
        )
        .unwrap();
        fs::write(dir.join("tokenizer.json"), br#"{"version":"1.0"}"#).unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            br#"{"weight_map":{"model.layers.0.self_attn.q_proj.weight":"model-00001.safetensors"}}"#,
        )
        .unwrap();
        write_safetensors(
            &dir.join("model-00001.safetensors"),
            json!({
                "model.layers.0.self_attn.q_proj.weight": {
                    "dtype": "U32",
                    "shape": [4, 2],
                    "data_offsets": [0, 32]
                }
            }),
            32,
        );
        write_safetensors(
            &dir.join("mtp.safetensors"),
            json!({
                "mtp.layers.0.eh_proj.weight": {
                    "dtype": "BF16",
                    "shape": [4, 4],
                    "data_offsets": [0, 32]
                }
            }),
            32,
        );

        let result = profile(&dir, true);
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(result["format"], "safetensors");
        assert_eq!(result["head_declared"], true);
        assert_eq!(result["logical_source_bytes"], 64);
        assert_eq!(result["declared_quantization"]["mode"], "affine");
        assert_eq!(result["declared_quantization"]["group_size"], 64);
        assert_eq!(result["declared_quantization"]["bits"], 4);
        assert!(result["config_sha256"].as_str().is_some_and(|s| s.len() == 64));
        assert!(result["tokenizer_sha256"].as_str().is_some_and(|s| s.len() == 64));
        let source = result["source"].as_array().unwrap();
        assert!(source.iter().any(|row| row["role"] == "attention" && row["encoding"] == "U32"));
        assert!(source.iter().any(|row| row["role"] == "draft" && row["encoding"] == "BF16"));
    }

    #[test]
    fn gguf_profile_reports_source_and_import_encodings() {
        let dir = temp_dir("gguf");
        let file = dir.join("tiny.gguf");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes()); // tensor count
        buf.extend_from_slice(&17u64.to_le_bytes()); // kv count
        push_gguf_kv_str(&mut buf, "general.architecture", "qwen35");
        push_gguf_kv_f32(&mut buf, "qwen35.attention.layer_norm_rms_epsilon", 1e-6);
        push_gguf_kv_u32(&mut buf, "qwen35.block_count", 1);
        push_gguf_kv_u32(&mut buf, "qwen35.embedding_length", 32);
        push_gguf_kv_u32(&mut buf, "qwen35.feed_forward_length", 32);
        push_gguf_kv_u32(&mut buf, "qwen35.attention.head_count", 1);
        push_gguf_kv_u32(&mut buf, "qwen35.attention.head_count_kv", 1);
        push_gguf_kv_u32(&mut buf, "qwen35.attention.key_length", 32);
        push_gguf_kv_u32(&mut buf, "qwen35.context_length", 128);
        push_gguf_kv_str_array(&mut buf, "tokenizer.ggml.tokens", &["<a>", "<b>"]);
        push_gguf_kv_u32(&mut buf, "qwen35.rope.dimension_count", 8);
        push_gguf_kv_u32(&mut buf, "qwen35.ssm.group_count", 1);
        push_gguf_kv_u32(&mut buf, "qwen35.ssm.time_step_rank", 1);
        push_gguf_kv_u32(&mut buf, "qwen35.ssm.state_size", 8);
        push_gguf_kv_u32(&mut buf, "qwen35.ssm.inner_size", 32);
        push_gguf_kv_u32(&mut buf, "qwen35.ssm.conv_kernel", 4);
        push_gguf_kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 1);

        // Tensor 0: blk.0.attn_norm.weight, F32 (ggml type 0), dims [32], 128 bytes
        push_gguf_str(&mut buf, "blk.0.attn_norm.weight");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Tensor 1: blk.0.ffn_down.weight, Q8_0 (ggml type 8), dims [32, 32], 32 * 34 = 1088 bytes
        push_gguf_str(&mut buf, "blk.0.ffn_down.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&128u64.to_le_bytes());

        let aligned = (buf.len() + 31) & !31;
        buf.resize(aligned + 128 + 1088, 0);
        fs::write(&file, &buf).unwrap();

        let result = profile(&file, false);
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(result["format"], "gguf", "got {result}");
        assert_eq!(result["logical_source_bytes"], 128 + 1088);
        assert_eq!(result["head_declared"], false);
        let source = result["source"].as_array().unwrap();
        assert!(source.iter().any(|row| row["role"] == "mlp" && row["encoding"] == "Q8_0"));
        let imports = result["import_layout"].as_array().unwrap();
        assert!(imports.iter().any(|row| {
            row["role"] == "mlp"
                && row["source_encoding"] == "Q8_0"
                && row["import_encoding"] == "affine-g32-b8"
        }));
    }

    #[test]
    fn nemochonk_consolidated_shards_and_tekken_profile() {
        let dir = std::env::temp_dir().join(format!(
            "vf_probe_nemochonk_weights_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        fs::write(dir.join("params.json"), br#"{"dim":64,"n_layers":4}"#).unwrap();
        fs::write(dir.join("tekken.json"), br#"{"config":{"version":"v15"}}"#).unwrap();

        let write_shard = |name: &str, key: &str, shape: &[usize], bytes: usize| {
            let hdr = format!(
                r#"{{"{key}":{{"dtype":"BF16","shape":{shape:?},"data_offsets":[0,{bytes}]}}}}"#
            );
            let mut hdr_bytes = hdr.into_bytes();
            hdr_bytes.resize(hdr_bytes.len().next_multiple_of(8), b' ');
            let mut out = Vec::with_capacity(8 + hdr_bytes.len() + bytes);
            out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&hdr_bytes);
            out.resize(out.len() + bytes, 0);
            fs::write(dir.join(name), &out).unwrap();
        };
        write_shard("consolidated-00001-of-00002.safetensors", "tok_embeddings.weight", &[16, 64], 2048);
        write_shard("consolidated-00002-of-00002.safetensors", "output.weight", &[16, 64], 2048);

        let result = profile(&dir, false);
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(result["format"], "safetensors", "got {result}");
        assert_eq!(result["logical_source_bytes"], 4096);
        assert!(result["config_sha256"].as_str().is_some_and(|s| s.len() == 64));
        assert!(result["tokenizer_sha256"].as_str().is_some_and(|s| s.len() == 64));
    }
}
