use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};
use vesperforge::ernie55_chat::Control;

#[allow(dead_code)]
pub struct Fixture(PathBuf);

#[allow(dead_code)]
impl Fixture {
    pub fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "vesperforge-ernie55-session-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub const CONFIG: &str = r#"{
  "activation_situ_beta": 4.0,
  "activation_situ_linear_beta": 25.0,
  "add_full_attention_sink_bias": true,
  "architectures": ["Ernie5_5_MoeForCausalLM"],
  "attention_bias": false,
  "bos_token_id": 1,
  "compress_ratios": [128, 128, 128, 128, 128, 128, 128, -2, 128, 128, 128, 128, 128, 128, -2, 128, 128, 128, 128, 128, 128, -2, 128, 128, 128, 128, 128, 128, -2, 128, 128, 128, 128, 128, 128, -2, 128, 128, 128, 128, 128, 128, -2],
  "compress_rope_theta": 160000.0,
  "csa_dense_mode": true,
  "dspark_block_size": 7,
  "dspark_markov_rank": 256,
  "dspark_noise_token_id": 1024,
  "dspark_target_layer_ids": [40, 41, 42],
  "enable_hyper_connections": true,
  "eos_token_id": 2,
  "experimental_attention_variant": "dsv4_hybrid",
  "first_k_dense_replace": 1,
  "gated_attn_act": "sigmoid",
  "gated_attn_use_q_lora": true,
  "gated_linear_unit": true,
  "hc_eps": 1e-06,
  "hc_mult": 4,
  "hc_sinkhorn_iters": 20,
  "hca_rope_type": "yarn",
  "head_dim": 512,
  "hidden_act": "situ",
  "hidden_size": 4096,
  "hybrid_mla_attention": "mqa_dsa",
  "hybrid_mla_kv_lora_rank": 512,
  "hybrid_mla_num_attention_heads": 64,
  "hybrid_mla_num_key_value_heads": 64,
  "hybrid_mla_q_lora_rank": 1024,
  "hybrid_mla_qk_nope_head_dim": 192,
  "hybrid_mla_qk_rope_head_dim": 64,
  "hybrid_mla_v_head_dim": 256,
  "index_head_dim": 128,
  "index_n_heads": 64,
  "index_topk": 2048,
  "intermediate_size": 14336,
  "kv_lora_rank": 512,
  "latent_moe_use_norm": true,
  "max_position_embeddings": 1048576,
  "model_type": "ernie5_5_moe",
  "moe_group_experts": false,
  "moe_intermediate_size": 2048,
  "moe_latent_size": 2048,
  "moe_layer_freq": 1,
  "moe_shared_expert_gate": false,
  "moe_split_feature_routing": true,
  "moe_token_dispatcher_type": "deepep",
  "mqa_split_kv_b_proj": true,
  "mtp_shared_last_layer": true,
  "multimax": "lm_head",
  "n_group": 1,
  "n_routed_experts": 512,
  "n_shared_experts": 1,
  "norm_topk_prob": true,
  "num_attention_heads": 64,
  "num_experts_per_tok": 10,
  "num_hidden_layers": 43,
  "num_key_value_heads": 1,
  "num_nextn_predict_layers": 0,
  "o_groups": 8,
  "o_lora_rank": 1024,
  "pad_token_id": 0,
  "q_lora_rank": 1024,
  "qk_nope_head_dim": 448,
  "qk_norm_type": "per_head",
  "qk_pos_emb_head_dim": 64,
  "qk_rope_head_dim": 64,
  "rms_norm_eps": 1e-06,
  "rope_interleave": true,
  "rope_scaling": {"beta_fast": 32, "beta_slow": 1, "factor": 16, "original_max_position_embeddings": 65536, "type": "yarn"},
  "rope_theta": 8000000,
  "rope_type": "rope",
  "rotary_base": 8000000,
  "rotary_percent": 1.0,
  "routed_scaling_factor": 3.0,
  "routed_scaling_factor_learnable": true,
  "scoring_func": "sigmoid",
  "sliding_window": 128,
  "tie_word_embeddings": false,
  "topk_group": 1,
  "topk_method": "noaux_tc",
  "torch_dtype": "bfloat16",
  "transformers_version": "4.46.1",
  "use_attn_merger": true,
  "use_bias": false,
  "use_cache": true,
  "use_dense_mtp": false,
  "use_fast_hadamard": true,
  "use_gated_attn": true,
  "use_mla": false,
  "use_qk_norm": true,
  "use_vha_attention": true,
  "v_head_dim": 512,
  "vocab_size": 201216,
  "quantization_config": {"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8", "expert_dtype": "mxfp4", "scale_fmt": "ue8m0", "weight_block_size": [128, 128]}
}"#;

#[allow(dead_code)]
pub fn write_chat(path: &Path) {
    fs::write(path.join("config.json"), CONFIG).unwrap();
    fs::write(
        path.join("generation_config.json"),
        r#"{"eos_token_id":[2,8]}"#,
    )
    .unwrap();
    let controls = [
        (0, "<|ERNIE_PAD|>"),
        (1, "<|ERNIE_BEGIN|>"),
        (2, Control::Mask.spelling()),
        (7, Control::Start.spelling()),
        (8, Control::End.spelling()),
        (9, Control::SystemOpen.spelling()),
        (10, Control::SystemClose.spelling()),
        (11, Control::GlobalOpen.spelling()),
        (12, Control::GlobalClose.spelling()),
        (13, Control::ToolsOpen.spelling()),
        (14, Control::ToolsClose.spelling()),
        (15, Control::OutputOpen.spelling()),
        (16, Control::OutputClose.spelling()),
        (17, Control::CallOpen.spelling()),
        (18, Control::CallClose.spelling()),
        (19, Control::ThinkOpen.spelling()),
        (20, Control::ThinkClose.spelling()),
    ];
    let mut vocab = BTreeMap::new();
    let mut added = Vec::new();
    for (id, control) in controls {
        vocab.insert(control.to_owned(), id);
        added.push(json!({
            "id": id, "content": control, "special": true, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false,
        }));
    }
    // Base vocabulary IDs are consecutive, including the four unused IDs before im_start.
    for id in 3..7 {
        vocab.insert(format!("fixture_{id}"), id);
    }
    let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect();
    alphabet.sort_unstable();
    for (i, ch) in alphabet.into_iter().enumerate() {
        vocab.insert(ch.to_string(), 21 + i as u32);
    }
    let byte_level = json!({"type":"ByteLevel", "add_prefix_space":false, "trim_offsets":false, "use_regex":true});
    let tokenizer = json!({
        "version":"1.0", "added_tokens":added, "pre_tokenizer":byte_level,
        "decoder":byte_level, "model":{"type":"BPE", "vocab":vocab, "merges":[]},
    });
    fs::write(path.join("tokenizer.json"), tokenizer.to_string()).unwrap();
}

#[allow(dead_code)]
pub fn write_sparse_weights(path: &Path) {
    use vesperforge::ernie55_loader::checkpoint_layout;
    let layout = checkpoint_layout(false);
    let mut weights = BTreeMap::new();
    let mut headers = vec![BTreeMap::new(); 128];
    let mut lengths = [0_u64; 128];
    for (index, (name, spec)) in layout.iter().enumerate() {
        let shard = index % 128;
        weights.insert(name, format!("model-{:05}-of-00128.safetensors", shard + 1));
        let start = lengths[shard];
        lengths[shard] += spec.bytes() as u64;
        headers[shard].insert(name, json!({
            "dtype": spec.dtype.tag(), "shape": spec.shape, "data_offsets": [start, lengths[shard]],
        }));
    }
    let index =
        json!({"metadata": {"total_size": lengths.iter().sum::<u64>()}, "weight_map": weights});
    fs::write(path.join("model.safetensors.index.json"), index.to_string()).unwrap();
    for (shard, header) in headers.into_iter().enumerate() {
        let header = serde_json::to_vec(&header).unwrap();
        let mut file =
            fs::File::create(path.join(format!("model-{:05}-of-00128.safetensors", shard + 1)))
                .unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header).unwrap();
        file.set_len(8 + header.len() as u64 + lengths[shard])
            .unwrap();
    }
}
