use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};

pub struct SyntheticShard {
    filename: String,
    tensors: Vec<(String, String, Vec<usize>, Vec<u8>)>,
}

impl SyntheticShard {
    pub fn new(filename: impl Into<String>) -> Self {
        Self { filename: filename.into(), tensors: Vec::new() }
    }

    pub fn push(&mut self, name: impl Into<String>, dtype: &str, shape: &[usize], bytes: Vec<u8>) {
        self.tensors.push((name.into(), dtype.to_string(), shape.to_vec(), bytes));
    }

    pub fn push_fp8(&mut self, name: impl Into<String>, shape: &[usize], bytes: Vec<u8>) {
        self.push(name, "F8_E4M3", shape, bytes);
    }

    pub fn push_f32(&mut self, name: impl Into<String>, shape: &[usize], values: &[f32]) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.push(name, "F32", shape, bytes);
    }

    pub fn push_bf16_zeros(&mut self, name: impl Into<String>, shape: &[usize]) {
        let n: usize = shape.iter().product();
        self.push(name, "BF16", shape, vec![0u8; n * 2]);
    }
}

pub struct BailingFixture {
    root: PathBuf,
}

impl BailingFixture {
    pub fn new(tag: &str) -> Self {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let pid = std::process::id();
        let root = std::env::temp_dir().join(format!("vf_bailing_{tag}_{pid}_{stamp}"));
        fs::create_dir_all(&root).unwrap();
        Self { root }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn write_config(&self, value: &Value) {
        let bytes = serde_json::to_vec_pretty(value).unwrap();
        fs::write(self.root.join("config.json"), bytes).unwrap();
    }

    pub fn write_single_shard(&self, shard: &SyntheticShard) {
        write_safetensors_file(&self.root.join(&shard.filename), shard);
    }

    pub fn write_sharded(&self, shards: &[SyntheticShard]) {
        let mut weight_map = Map::new();
        let mut total_size = 0usize;
        for shard in shards {
            let path = self.root.join(&shard.filename);
            write_safetensors_file(&path, shard);
            for (name, _, _, data) in &shard.tensors {
                weight_map.insert(name.clone(), Value::String(shard.filename.clone()));
                total_size += data.len();
            }
        }
        let index = json!({
            "metadata": { "total_size": total_size },
            "weight_map": weight_map,
        });
        fs::write(
            self.root.join("model.safetensors.index.json"),
            serde_json::to_vec_pretty(&index).unwrap(),
        )
        .unwrap();
    }
}

impl Drop for BailingFixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn write_safetensors_file(path: &Path, shard: &SyntheticShard) {
    let mut header = BTreeMap::<String, Value>::new();
    let mut offset = 0usize;
    let mut data_buf = Vec::new();
    for (name, dtype, shape, bytes) in &shard.tensors {
        let end = offset + bytes.len();
        header.insert(
            name.clone(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        data_buf.extend_from_slice(bytes);
        offset = end;
    }
    let header_bytes = serde_json::to_vec(&header).unwrap();
    let mut file = File::create(path).unwrap();
    file.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
    file.write_all(&header_bytes).unwrap();
    file.write_all(&data_buf).unwrap();
    file.sync_all().unwrap();
}

pub fn air_prod_config() -> Value {
    let routed_limits: Vec<f32> = (0..42)
        .map(|l| if l >= 35 { 4.0 } else { 0.0 })
        .collect();
    let shared_limits: Vec<f32> = (0..42)
        .map(|l| {
            if l >= 40 {
                7.0
            } else if l >= 34 {
                5.0
            } else {
                0.0
            }
        })
        .collect();
    let mut text = json!({
        "model_type": "bailing_hybrid",
        "vocab_size": 157184,
        "hidden_size": 2560,
        "num_hidden_layers": 42,
        "num_nextn_predict_layers": 1,
        "layer_group_size": 6,
        "first_k_dense_replace": 2,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "head_dim": 128,
        "intermediate_size": 6144,
        "moe_intermediate_size": 768,
        "moe_shared_expert_intermediate_size": 768,
        "num_experts": 512,
        "num_experts_per_tok": 8,
        "num_shared_experts": 1,
        "n_group": 8,
        "topk_group": 4,
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": true
    });
    let obj = text.as_object_mut().unwrap();
    obj.insert("rms_norm_eps".into(), json!(1e-6));
    obj.insert("q_lora_rank".into(), Value::Null);
    obj.insert("kv_lora_rank".into(), json!(512));
    obj.insert("qk_nope_head_dim".into(), json!(128));
    obj.insert("qk_rope_head_dim".into(), json!(64));
    obj.insert("v_head_dim".into(), json!(128));
    obj.insert("short_conv_kernel_size".into(), json!(4));
    obj.insert("kda_safe_gate".into(), json!(true));
    obj.insert("kda_lower_bound".into(), json!(-5.0));
    obj.insert("no_kda_lora".into(), json!(true));
    obj.insert("expert_swiglu_limit_list".into(), json!(routed_limits));
    obj.insert("share_expert_swiglu_limit_list".into(), json!(shared_limits));
    obj.insert("max_position_embeddings".into(), json!(262144));
    obj.insert("rope_theta".into(), json!(6000000.0));
    obj.insert("partial_rotary_factor".into(), json!(1.0));
    obj.insert("rotary_dim".into(), json!(64));
    obj.insert("mrope_section".into(), json!([8, 12, 12]));
    obj.insert("quantization_config".into(), json!({ "quant_method": "fp8", "weight_block_size": [128, 128] }));
    obj.insert("eos_token_id".into(), json!([156892, 156895]));
    obj.insert("pad_token_id".into(), json!(156892));
    json!({
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "model_type": "bailing_moe_v3_vl",
        "max_position_embeddings": 1048576,
        "rope_scaling": {
            "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 262144
        },
        "text_config": text
    })
}

pub fn flash_prod_config() -> Value {
    let limits: Vec<f32> = (0..72)
        .map(|l| if (64..=71).contains(&l) { 10.0 } else { 0.0 })
        .collect();
    let mut text = air_prod_config()["text_config"].clone();
    let obj = text.as_object_mut().unwrap();
    obj.insert("hidden_size".into(), json!(4096));
    obj.insert("num_hidden_layers".into(), json!(72));
    obj.insert("num_nextn_predict_layers".into(), json!(0));
    obj.insert("layer_group_size".into(), json!(8));
    obj.insert("first_k_dense_replace".into(), json!(4));
    obj.insert("num_attention_heads".into(), json!(64));
    obj.insert("num_key_value_heads".into(), json!(64));
    obj.insert("intermediate_size".into(), json!(10240));
    obj.insert("moe_intermediate_size".into(), json!(1280));
    obj.insert("moe_shared_expert_intermediate_size".into(), json!(1280));
    obj.insert("q_lora_rank".into(), json!(1536));
    obj.insert("expert_swiglu_limit_list".into(), json!(limits.clone()));
    obj.insert("share_expert_swiglu_limit_list".into(), json!(limits));
    json!({
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "model_type": "bailing_moe_v3_vl",
        "text_config": text
    })
}

pub fn mini_streaming_config(
    num_hidden_layers: usize,
    num_experts: usize,
    group_size: usize,
    first_dense: usize,
    num_heads: usize,
) -> Value {
    let mut routed = vec![0.0f32; num_hidden_layers];
    if num_hidden_layers > first_dense {
        routed[first_dense] = 7.0;
    }
    let mut text = air_prod_config()["text_config"].clone();
    let obj = text.as_object_mut().unwrap();
    obj.insert("vocab_size".into(), json!(64));
    obj.insert("hidden_size".into(), json!(256));
    obj.insert("num_hidden_layers".into(), json!(num_hidden_layers));
    obj.insert("num_nextn_predict_layers".into(), json!(0));
    obj.insert("layer_group_size".into(), json!(group_size));
    obj.insert("first_k_dense_replace".into(), json!(first_dense));
    obj.insert("num_attention_heads".into(), json!(num_heads));
    obj.insert("num_key_value_heads".into(), json!(num_heads));
    obj.insert("intermediate_size".into(), json!(256));
    obj.insert("moe_intermediate_size".into(), json!(128));
    obj.insert("moe_shared_expert_intermediate_size".into(), json!(128));
    obj.insert("num_experts".into(), json!(num_experts));
    obj.insert("num_experts_per_tok".into(), json!(2));
    obj.insert("n_group".into(), json!(1));
    obj.insert("topk_group".into(), json!(1));
    obj.insert("q_lora_rank".into(), json!(128));
    obj.insert("expert_swiglu_limit_list".into(), json!(routed));
    obj.insert("share_expert_swiglu_limit_list".into(), json!(vec![0.0f32; num_hidden_layers]));
    obj.insert("eos_token_id".into(), json!([156895]));
    json!({
        "model_type": "bailing_moe_v3_vl",
        "text_config": text
    })
}

/// Write a complete text checkpoint with both KDA and MLA layers and a NextN head.
#[allow(dead_code)]
pub fn session_fixture(tag: &str, flash: bool, literal_stop: bool) -> BailingFixture {
    let fixture = BailingFixture::new(tag);
    let layers = if flash { 4 } else { 3 };
    let d = if flash { 128 } else { 64 };
    let h = 2;
    let hd = 16;
    let kv = 32;
    let rope = 16;
    let inter = 64;
    let vocab = 32;
    let experts = 4;
    let mut raw = mini_streaming_config(layers, experts, layers, 1, h);
    raw["max_position_embeddings"] = json!(1_048_576);
    let t = raw["text_config"].as_object_mut().unwrap();
    for (name, value) in [
        ("hidden_size", json!(d)),
        ("vocab_size", json!(vocab)),
        ("head_dim", json!(hd)),
        ("num_nextn_predict_layers", json!(1)),
        ("kv_lora_rank", json!(kv)),
        ("qk_nope_head_dim", json!(hd)),
        ("qk_rope_head_dim", json!(rope)),
        ("v_head_dim", json!(hd)),
        ("intermediate_size", json!(inter)),
        ("moe_intermediate_size", json!(inter)),
        ("moe_shared_expert_intermediate_size", json!(inter)),
        ("rotary_dim", json!(rope)),
        ("mrope_section", json!([2, 3, 3])),
        ("max_position_embeddings", json!(4096)),
        ("q_lora_rank", if flash { json!(32) } else { Value::Null }),
        (
            "expert_swiglu_limit_list",
            json!(vec![if flash { 2 } else { 3 }; layers]),
        ),
        (
            "share_expert_swiglu_limit_list",
            json!(vec![if flash { 4 } else { 1 }; layers]),
        ),
        ("eos_token_id", json!([31])),
        ("pad_token_id", json!(0)),
    ] {
        t.insert(name.into(), value);
    }
    fixture.write_config(&raw);

    let mut tokenizer_vocab = Map::new();
    for id in 0..vocab {
        let token = match id {
            0 => "[UNK]".to_owned(),
            1 => "prompt".to_owned(),
            2 => "visible<|role_end|>trailing".to_owned(),
            31 => "eos".to_owned(),
            _ => format!("token{id}"),
        };
        tokenizer_vocab.insert(token, json!(id));
    }
    let tokenizer = json!({
        "version": "1.0",
        "model": { "type": "WordLevel", "unk_token": "[UNK]", "vocab": tokenizer_vocab }
    });
    fs::write(
        fixture.root().join("tokenizer.json"),
        serde_json::to_vec(&tokenizer).unwrap(),
    )
    .unwrap();
    fs::write(
        fixture.root().join("chat_template.jinja"),
        "{{ messages[0].content }}",
    )
    .unwrap();

    fn tensor(
        shard: &mut SyntheticShard,
        key: &str,
        shape: &[usize],
        values: impl Iterator<Item = f32>,
    ) {
        let bytes = values
            .take(shape.iter().product())
            .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        shard.push(key, "BF16", shape, bytes);
    }

    fn fp8(shard: &mut SyntheticShard, key: &str, out: usize, input: usize, seed: usize) {
        shard.push_fp8(
            format!("{key}.weight"),
            &[out, input],
            (0..out * input)
                .map(|i| [0x20, 0xa0, 0x18, 0x98, 0x00][(i * 13 + i / input + seed) % 5])
                .collect(),
        );
        let shape = [out.div_ceil(128), input.div_ceil(128)];
        shard.push_f32(
            format!("{key}.weight_scale_inv"),
            &shape,
            &vec![0.125; shape.iter().product()],
        );
    }

    let mut spine = SyntheticShard::new("spine.safetensors");
    let mut banks = SyntheticShard::new("banks.safetensors");
    let mut mtp = SyntheticShard::new("nextn.safetensors");
    let embedding = |i: usize| {
        if i % d == 0 {
            1.0
        } else {
            ((i * 7 + i / d) % 17) as f32 / 32.0 - 0.25
        }
    };
    tensor(
        &mut spine,
        "model.word_embeddings.weight",
        &[vocab, d],
        (0..).map(embedding),
    );
    tensor(
        &mut spine,
        "model.norm.weight",
        &[d],
        std::iter::repeat(1.0),
    );
    let target = if literal_stop { 2 } else { 3 };
    tensor(
        &mut spine,
        "lm_head.weight",
        &[vocab, d],
        (0..).map(|i| {
            if i == target * d {
                8.0
            } else {
                embedding(i) / 128.0
            }
        }),
    );
    for layer in 0..=layers {
        let nextn = layer == layers;
        let (body, experts_shard) = if nextn {
            (&mut mtp, None)
        } else {
            (&mut spine, Some(&mut banks))
        };
        let prefix = format!("model.layers.{layer}");
        let norm = |body: &mut SyntheticShard, name: &str, len| {
            tensor(
                body,
                &format!("{prefix}.{name}.weight"),
                &[len],
                std::iter::repeat(1.0),
            );
        };
        let linear = |body: &mut SyntheticShard, name: &str, rows, cols| {
            fp8(body, &format!("{prefix}.{name}"), rows, cols, layer);
        };
        norm(body, "input_layernorm", d);
        norm(body, "post_attention_layernorm", d);
        if nextn {
            norm(body, "enorm", d);
            norm(body, "hnorm", d);
            norm(body, "final_layernorm", d);
            tensor(
                body,
                &format!("{prefix}.eh_proj.weight"),
                &[d, 2 * d],
                (0..).map(|i| {
                    if i % (2 * d) == d + i / (2 * d) {
                        1.0
                    } else {
                        0.0
                    }
                }),
            );
        }
        if nextn || layer + 1 == layers {
            if flash {
                linear(body, "attention.q_a_proj", 32, d);
                norm(body, "attention.q_a_layernorm", 32);
                linear(body, "attention.q_b_proj", h * (hd + rope), 32);
            } else {
                linear(body, "attention.q_proj", h * (hd + rope), d);
            }
            linear(body, "attention.kv_a_proj_with_mqa", kv + rope, d);
            norm(body, "attention.kv_a_layernorm", kv);
            linear(body, "attention.kv_b_proj", h * (hd + hd), kv);
            linear(body, "attention.g_proj", h, d);
            linear(body, "attention.dense", d, h * hd);
        } else {
            let p = h * hd;
            for name in ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"] {
                linear(body, &format!("attention.{name}"), p, d);
            }
            linear(body, "attention.b_proj", h, d);
            linear(body, "attention.o_proj", d, p);
            norm(body, "attention.o_norm", hd);
            for name in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                tensor(
                    body,
                    &format!("{prefix}.attention.{name}.weight"),
                    &[p, 1, 4],
                    (0..).map(|i| if i % 4 == 3 { 0.5 } else { 0.125 }),
                );
            }
            body.push_f32(format!("{prefix}.attention.A_log"), &[h], &[0.0; 2]);
            body.push_f32(format!("{prefix}.attention.dt_bias"), &[p], &vec![0.0; p]);
        }
        if layer == 0 {
            linear(body, "mlp.gate_proj", inter, d);
            linear(body, "mlp.up_proj", inter, d);
            linear(body, "mlp.down_proj", d, inter);
        } else {
            linear(body, "mlp.gate", experts, d);
            body.push_f32(
                format!("{prefix}.mlp.gate.expert_bias"),
                &[experts],
                &[0.0, 0.1, 0.2, 0.3],
            );
            linear(body, "mlp.shared_experts.gate_proj", inter, d);
            linear(body, "mlp.shared_experts.up_proj", inter, d);
            linear(body, "mlp.shared_experts.down_proj", d, inter);
            let bank = experts_shard.unwrap_or(body);
            for (projection, rows, cols) in [
                ("gate_proj", inter, d),
                ("up_proj", inter, d),
                ("down_proj", d, inter),
            ] {
                if flash {
                    let key = format!("{prefix}.mlp.experts.{projection}");
                    let shape = [experts, rows, cols / 8];
                    let weights = (0..shape.iter().product::<usize>())
                        .flat_map(|i| {
                            let packed = [0x8765_4321_u32, 0x1234_5678, 0xabcd_ef01][i % 3];
                            packed.to_le_bytes()
                        })
                        .collect();
                    bank.push(format!("{key}.weight"), "U32", &shape, weights);
                    let shape = [experts, rows, cols / 64];
                    for (suffix, f16_bits) in [("scales", 0x2400_u16), ("biases", 0xb000)] {
                        bank.push(format!("{key}.{suffix}"), "F16", &shape,
                            f16_bits.to_le_bytes().repeat(shape.iter().product()));
                    }
                } else {
                    for expert in 0..experts {
                        fp8(bank, &format!("{prefix}.mlp.experts.{expert}.{projection}"), rows, cols, expert);
                    }
                }
            }
        }
    }
    fixture.write_sharded(&[spine, banks, mtp]);
    fixture
}
