use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

pub const MAIN: &str = "model-00001-of-00001.safetensors";
const LOCAL: [usize; 20] = [
    0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22,
];

pub fn config() -> Value {
    let mut text: Value = serde_json::from_str(r#"{
        "model_type": "inkling2_loop_text", "torch_dtype": "bfloat16",
        "hidden_size": 2304, "num_hidden_layers": 24, "model_max_length": 1048576,
        "vocab_size": 201024, "unpadded_vocab_size": 200058,
        "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
        "swa_num_attention_heads": 24, "swa_num_key_value_heads": 8, "swa_head_dim": 128,
        "d_rel": 16, "rel_extent": 1024, "q_bias": false, "o_bias": false,
        "rms_norm_eps": 1e-6, "use_value_norm_no_gamma": true,
        "qk_l2_clip_threshold": 22.627416997969522, "rel_l2_clip_threshold": 8.0,
        "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1,
        "local_layer_ids": null, "sconv_kernel_size": 4, "sliding_window_size": 1024,
        "final_logit_softcapping": 30.0, "n_layers_per_attn_res_block": 6,
        "attn_res_normalize_values": true, "use_gate_bias": true,
        "n_routed_experts": 128, "num_experts_per_tok": 8, "n_shared_experts": 0,
        "intermediate_size": 1152, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 8.0,
        "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": false}
    }"#).unwrap();
    text["local_layer_ids"] = json!(LOCAL);
    let mtp = json!({
        "hidden_size": 2304, "num_hidden_layers": 3, "num_attention_heads": 24,
        "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 9216,
        "max_position_embeddings": 1048576, "torch_dtype": "bfloat16", "rms_norm_eps": 1e-6,
        "q_bias": false, "o_bias": false, "rope_theta": 1000000.0, "local_layer_ids": [0, 2],
        "sliding_window_size": 1024, "block_size": 8, "markov_rank": 256,
        "markov_head_type": "rnn_hidden", "target_layer_ids": [5, 23, 41, 48]
    });
    json!({
        "model_type": "inkling2_loop", "architectures": ["Inkling2LoopForConditionalGeneration"],
        "eos_token_id": 200006, "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
        "text_config": text, "mtp_config": mtp,
    })
}

#[derive(Default)]
pub struct Tensors {
    pub offset: u64,
    pub header: BTreeMap<String, Value>,
    groups: BTreeMap<&'static str, Vec<String>>,
}

impl Tensors {
    pub fn add(
        &mut self,
        name: String,
        shape: &[u64],
        dtype: &'static str,
        group: Option<&'static str>,
    ) {
        let width = match dtype {
            "F32" => 4,
            "BF16" => 2,
            _ => 1,
        };
        let end = self.offset + shape.iter().product::<u64>() * width;
        if let Some(group) = group {
            self.groups.entry(group).or_default().push(name.clone());
        }
        assert!(
            self.header
                .insert(
                    name,
                    json!({
                        "dtype": dtype, "shape": shape, "data_offsets": [self.offset, end],
                    })
                )
                .is_none()
        );
        self.offset = end;
    }

    fn dense(&mut self, prefix: &str, tensors: &[(&str, &[u64])], dtype: &'static str) {
        for (name, shape) in tensors {
            self.add(format!("{prefix}{name}"), shape, dtype, Some(dtype));
        }
    }

    pub fn write(&self, path: &Path) {
        let mut data = serde_json::to_vec(&self.header).unwrap();
        data.resize(data.len().next_multiple_of(8), b' ');
        let mut file = File::create(path).unwrap();
        file.write_all(&(data.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&data).unwrap();
        file.set_len(8 + data.len() as u64 + self.offset).unwrap();
    }

    pub fn groups(&self) -> Vec<Value> {
        self.groups.iter().map(|(&group, names)| {
            let (compute, output, transform, block, activation) = match group {
                "NVFP4" => ("nvfp4", "uint8", "nvfp4_nearest", json!([1, 16]), json!({
                    "amax_type": "per_token", "block_size": 16, "format": "nvfp4_e2m1",
                    "rounding": "nearest", "scale_dtype": "float8_e4m3fn", "scale_selection_rule": "fouroversix_mae",
                })),
                "MXFP8" => ("mxfp8", "float8_e4m3fn", "mxfp8_nearest", json!([32, 32]), json!({
                    "block_size": 32, "format": "mxfp8_e4m3", "rounding": "nearest", "scale_dtype": "ue8m0",
                })),
                "F32" => ("float32", "float32", "cast", json!([]), Value::Null),
                _ => ("bfloat16", "bfloat16", "cast", json!([]), Value::Null),
            };
            let mut group_config = json!({
                "compute_dtype": compute, "output_dtype": output, "weight_transform": transform,
                "weight_block_shape": block, "required_activation_quantization": activation, "tensors": names,
            });
            if group == "NVFP4" { group_config["weight_scale_format"] = json!("amax_denominator"); }
            if group == "READOUT" { group_config["fwd_output_dtype"] = json!("float32"); }
            group_config
        }).collect()
    }
}

pub fn text_tensors() -> Tensors {
    let mut t = Tensors::default();
    t.dense(
        "model.llm.",
        &[
            ("embed.weight", &[201024, 2304]),
            ("embed_norm.weight", &[2304]),
            ("norm.weight", &[2304]),
        ],
        "BF16",
    );
    t.add(
        "model.llm.unembed.weight".into(),
        &[201024, 2304],
        "BF16",
        Some("READOUT"),
    );
    t.dense(
        "model.llm.",
        &[
            ("attn_res.output_query", &[2304]),
            ("middle_cycle_cross_pass_queries", &[24, 2304]),
            ("middle_cycle_cross_pass_kv_queries", &[24, 2304]),
        ],
        "F32",
    );
    t.dense("model.visual.", &[("synthetic.weight", &[2, 3])], "BF16");
    for layer in 0..24 {
        let prefix = format!("model.llm.layers.{layer}.");
        let local = LOCAL.contains(&layer);
        if layer > 0 {
            let shape: &[u64] = if local { &[2304] } else { &[3, 2304] };
            t.add(
                format!("model.llm.attn_res.attn_queries.{}", layer - 1),
                shape,
                "F32",
                Some("F32"),
            );
        }
        t.add(
            format!("model.llm.attn_res.mlp_queries.{layer}"),
            &[2304],
            "F32",
            Some("F32"),
        );
        t.dense(&prefix, &[("mlp.gate.bias", &[128])], "F32");
        t.dense(
            &prefix,
            &[
                ("attn.wq_du.weight", &[3072, 2304]),
                ("attn.wk_dv.weight", &[1024, 2304]),
                ("attn.wv_dv.weight", &[1024, 2304]),
                ("attn.wr_du.weight", &[384, 2304]),
                ("attn.gate_attn.weight", &[3072, 2304]),
                ("attn.attn_sink_proj.weight", &[24, 2304]),
                ("attn.wo_ud.weight", &[2304, 3072]),
                ("attn.q_l2_clip.scale", &[24, 128]),
                ("attn.rel_l2_clip.scale", &[24, 16]),
                ("attn.rel_logits_proj.proj", &[16, 1024]),
                ("attn_sconv.weight", &[2304, 1, 4]),
                ("mlp_sconv.weight", &[2304, 1, 4]),
                ("mlp.gate.weight", &[128, 2304]),
                ("mlp_norm.weight", &[2304]),
            ],
            "BF16",
        );
        if local {
            t.dense(
                &prefix,
                &[
                    ("attn_norm.weight", &[2304]),
                    ("attn.k_sconv.weight", &[1024, 1, 4]),
                    ("attn.v_sconv.weight", &[1024, 1, 4]),
                ],
                "BF16",
            );
        } else {
            t.dense(
                &prefix,
                &[
                    ("q_input_norm.weight", &[2304]),
                    ("k_input_norm.weight", &[2304]),
                    ("v_input_norm.weight", &[2304]),
                    ("attn.k_sconv.static_w", &[4, 1024]),
                    ("attn.v_sconv.static_w", &[4, 1024]),
                    ("attn.k_sconv.weight_proj", &[32, 2304]),
                    ("attn.v_sconv.weight_proj", &[32, 2304]),
                ],
                "BF16",
            );
        }
        if (6..18).contains(&layer) {
            for branch in ["attn", "k", "v", "mlp"] {
                t.dense(
                    &format!("{prefix}controllers.{branch}."),
                    &[
                        ("down_weight", &[64, 4608]),
                        ("gain_weight", &[2304, 64]),
                        ("forget_weight", &[2304, 64]),
                    ],
                    "BF16",
                );
            }
        }
        for (proj, cols) in [("w13", 2304), ("w2", 1152)] {
            let name = format!("{prefix}mlp.experts.{proj}_weight");
            if layer < 20 {
                t.add(name.clone(), &[128, 2304, cols / 2], "U8", Some("NVFP4"));
                t.add(
                    format!("{name}_scale"),
                    &[128, 2304, cols / 16],
                    "F8_E4M3",
                    None,
                );
                t.add(format!("{name}_amax"), &[128], "F32", None);
                t.add(format!("{name}_outer_scale_denominator"), &[1], "F32", None);
            } else {
                t.add(name.clone(), &[128, 2304, cols], "F8_E4M3", Some("MXFP8"));
                t.add(format!("{name}_scale"), &[128, 2304, cols / 32], "U8", None);
            }
        }
    }
    t
}

pub fn mtp_tensors() -> Tensors {
    let mut t = Tensors::default();
    t.dense(
        "",
        &[
            ("fuse_weight", &[4, 4]),
            ("mask_embed", &[2304]),
            ("norm.weight", &[2304]),
            ("markov_head.dflare_norm.weight", &[2304]),
            ("markov_head.markov_w1.weight", &[201024, 256]),
            ("markov_head.rnn_proj.weight", &[768, 5120]),
            ("markov_head.rnn_proj.bias", &[768]),
            ("markov_head.hidden_out.weight", &[2304, 256]),
            ("markov_head.hidden_out.bias", &[2304]),
        ],
        "BF16",
    );
    for layer in 0..3 {
        t.dense(
            &format!("layers.{layer}."),
            &[
                ("dflare_norm.weight", &[2304]),
                ("input_layernorm.weight", &[2304]),
                ("post_attention_layernorm.weight", &[2304]),
                ("self_attn.q_proj.weight", &[3072, 2304]),
                ("self_attn.k_proj.weight", &[1024, 2304]),
                ("self_attn.v_proj.weight", &[1024, 2304]),
                ("self_attn.k_proj_ctx.weight", &[1024, 2304]),
                ("self_attn.v_proj_ctx.weight", &[1024, 2304]),
                ("self_attn.o_proj.weight", &[2304, 3072]),
                ("self_attn.q_norm.weight", &[128]),
                ("self_attn.k_norm.weight", &[128]),
                ("self_attn.k_norm_ctx.weight", &[128]),
                ("mlp.gate_proj.weight", &[9216, 2304]),
                ("mlp.up_proj.weight", &[9216, 2304]),
                ("mlp.down_proj.weight", &[2304, 9216]),
            ],
            "BF16",
        );
    }
    t
}

pub struct Fixture(pub PathBuf);

impl Fixture {
    pub fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "inkling2-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    pub fn json(&self, name: &str, data: &Value) {
        fs::write(self.0.join(name), serde_json::to_vec(data).unwrap()).unwrap();
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

pub const TOKENS: &[(&str, u32)] = &[
    ("<|message_user|>", 200000),
    ("<|message_model|>", 200001),
    ("<|message_system|>", 200002),
    ("<|message_tool|>", 200003),
    ("<|content_text|>", 200004),
    ("<|content_model_end_sampling|>", 200006),
    ("<|content_thinking|>", 200008),
    ("<|end_message|>", 200010),
    ("<|content_tool_error|>", 200022),
    ("<|content_xml|>", 200024),
    ("<|begin_of_text|>", 200028),
    ("<|content_invoke_tool_json|>", 200049),
    ("<|content_invoke_tool_text|>", 200057),
];

/// Write a header-only checkpoint and a byte-level tokenizer for entry-point tests.
#[allow(dead_code)]
pub fn session_fixture() -> Fixture {
    use tokenizers::{
        AddedToken, Tokenizer,
        models::bpe::{BPE, Vocab},
        pre_tokenizers::byte_level::ByteLevel,
    };

    let fixture = Fixture::new();
    let text = text_tensors();
    let mtp = mtp_tensors();
    fixture.json("config.json", &config());
    fixture.json(
        "hf_quant_config.json",
        &json!({
            "quant_method": "inkling2",
            "model": {"parameter_groups": text.groups()}, "mtp": {"parameter_groups": mtp.groups()},
        }),
    );
    text.write(&fixture.0.join(MAIN));
    mtp.write(&fixture.0.join("mtp.safetensors"));
    let mut vocab: Vocab = (0..0x200)
        .filter_map(char::from_u32)
        .filter_map(|ch| {
            let text = ch.to_string();
            let id = *vesperforge::grammar::byte_level_decode(&text)?.first()? as u32;
            Some((text, id))
        })
        .collect();
    assert_eq!(vocab.len(), 256);
    vocab.extend(TOKENS.iter().map(|(text, id)| (text.to_string(), *id)));
    let model = BPE::builder()
        .vocab_and_merges(vocab, vec![])
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(model);
    let byte_level = ByteLevel::new(false, false, false);
    tokenizer.with_pre_tokenizer(Some(byte_level));
    tokenizer.with_decoder(Some(byte_level));
    let special: Vec<_> = TOKENS
        .iter()
        .map(|(text, _)| AddedToken::from(*text, true))
        .collect();
    tokenizer.add_special_tokens(&special);
    tokenizer
        .save(fixture.0.join("tokenizer.json"), false)
        .unwrap();
    fs::write(
        fixture.0.join("chat_template.jinja"),
        "{{ raise_exception('fixture template must be bypassed') }}",
    )
    .unwrap();
    fixture
}
