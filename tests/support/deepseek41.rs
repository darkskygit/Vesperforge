use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Seek, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

use serde_json::{Value, json};

#[derive(Default)]
struct Shard {
    header: BTreeMap<String, Value>,
    data: Vec<u8>,
}

impl Shard {
    fn tensor(
        &mut self,
        name: &str,
        dtype: &str,
        shape: &[usize],
        bytes: impl Iterator<Item = u8>,
    ) {
        let start = self.data.len();
        self.data.extend(bytes);
        self.header.insert(
            name.to_owned(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, self.data.len()],
            }),
        );
    }

    fn bf16(&mut self, name: &str, shape: &[usize], bits: impl Fn(usize) -> u16) {
        self.tensor(
            name,
            "BF16",
            shape,
            (0..shape.iter().product()).flat_map(|i| bits(i).to_le_bytes()),
        );
    }

    fn mxfp8(&mut self, name: &str, rows: usize, cols: usize) {
        self.tensor(
            &format!("{name}.weight"),
            "U32",
            &[rows, cols / 4],
            (0..rows * cols).map(|i| {
                if (i / cols + i % cols) % 7 == 0 {
                    0x28
                } else {
                    0
                }
            }),
        );
        self.tensor(
            &format!("{name}.scales"),
            "U8",
            &[rows, cols / 32],
            std::iter::repeat_n(127, rows * cols / 32),
        );
    }

    fn affine8(&mut self, name: &str, rows: usize, cols: usize) {
        self.tensor(
            &format!("{name}.weight"),
            "U32",
            &[rows, cols / 4],
            (0..rows * cols).map(|i| 48 + ((i * 13 + i / cols) % 67) as u8),
        );
        self.bf16(&format!("{name}.scales"), &[rows, cols / 64], |_| 0x3a00);
        self.bf16(&format!("{name}.biases"), &[rows, cols / 64], |_| 0xbd00);
    }

    fn expert(&mut self, name: &str, bits: usize) {
        self.tensor(
            &format!("{name}.weight"),
            "U32",
            &[8, 64, 2 * bits],
            (0..8 * 64 * 8 * bits).map(|i| (i * 43 + bits) as u8),
        );
        self.bf16(&format!("{name}.scales"), &[8, 64, 1], |_| 0x3b80);
        self.bf16(&format!("{name}.biases"), &[8, 64, 1], |_| 0xbb80);
    }

    fn write(&self, path: &Path) -> u64 {
        let mut header = serde_json::to_vec(&self.header).unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut file = File::create(path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header).unwrap();
        let data_start = file.stream_position().unwrap();
        file.write_all(&self.data).unwrap();
        data_start
    }
}

pub struct Fixture(pub PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Fixture {
    #[allow(dead_code)]
    pub fn write_equivalent_engram(&self, affine_bits: Option<usize>) {
        const ROWS: usize = 128;
        const WIDTH: usize = 256;
        const GROUPS: usize = WIDTH / 32;
        let mut tables = Shard::default();
        for layer in 0..2 {
            let name = format!("language_model.layers.{layer}.engram.embed");
            // Encode the row ID across each group's codes and vary its scale by group.
            let code = |i: usize| {
                let row = i / WIDTH;
                let col = i % WIDTH;
                (((row >> (3 * (col % 3))) + col / 3 + layer) & 7) as u8
            };
            let shift = |i: usize| (i % GROUPS + i / GROUPS % 2 + layer) as i32 - 13;
            if let Some(bits) = affine_bits {
                assert!(matches!(bits, 4 | 8));
                let scale = |i| 2.0f32.powi(shift(i));
                let bf16 = |v: f32| (v.to_bits() >> 16) as u16;
                let base = if bits == 4 { 7 } else { 128 };
                // Both layouts represent (8 + code) * scale exactly.
                tables.tensor(
                    &format!("{name}.weight"),
                    "U32",
                    &[ROWS, WIDTH * bits / 32],
                    (0..ROWS * WIDTH).step_by(8 / bits).map(|i| {
                        let low = base + code(i);
                        if bits == 4 { low | ((base + code(i + 1)) << 4) } else { low }
                    }),
                );
                tables.bf16(&format!("{name}.scales"), &[ROWS, GROUPS], |i| bf16(scale(i)));
                tables.bf16(&format!("{name}.biases"), &[ROWS, GROUPS], |i| {
                    bf16((8.0 - f32::from(base)) * scale(i))
                });
            } else {
                tables.tensor(
                    &format!("{name}.weight"), "F8_E4M3", &[ROWS, WIDTH],
                    (0..ROWS * WIDTH).map(|i| 0x50 + code(i)),
                );
                tables.tensor(
                    &format!("{name}.scale"), "F8_E8M0", &[ROWS, GROUPS],
                    (0..ROWS * GROUPS).map(|i| (127 + shift(i)) as u8),
                );
            }
        }
        let sidecar = self.0.join("engram/1.safetensors");
        if affine_bits.is_some() {
            fs::remove_file(&sidecar).unwrap();
            fs::remove_dir(self.0.join("engram")).unwrap();
            let shard = "affine-engram.safetensors";
            tables.write(&self.0.join(shard));
            let index_path = self.0.join("model.safetensors.index.json");
            let mut index: Value = serde_json::from_slice(&fs::read(&index_path).unwrap()).unwrap();
            index["weight_map"].as_object_mut().unwrap().extend(
                tables.header.into_keys().map(|name| (name, json!(shard))),
            );
            fs::write(index_path, index.to_string()).unwrap();
        } else {
            tables.write(&sidecar);
        }
    }

    pub fn add_dspark(&self, legacy: bool) {
        self.add_dspark_with_shared_w1_rows(legacy, 64);
    }

    pub fn add_dspark_with_shared_w1_rows(&self, legacy: bool, shared_w1_rows: usize) {
        self.write_dspark(legacy, shared_w1_rows, None);
    }

    #[allow(dead_code)]
    pub fn add_dspark_with_constant_draft(&self, token: u32) {
        self.write_dspark(false, 64, Some(token as usize));
    }

    fn write_dspark(&self, legacy: bool, shared_w1_rows: usize, constant_draft: Option<usize>) {
        let cfg_path = self.0.join("config.json");
        let mut cfg: Value = serde_json::from_slice(&fs::read(&cfg_path).unwrap()).unwrap();
        let text = cfg["text_config"].as_object_mut().unwrap();
        text.extend(serde_json::Map::from_iter([
            ("num_nextn_predict_layers".into(), json!(1)),
            ("dspark_block_size".into(), json!(if constant_draft.is_some() { 5 } else { 4 })),
            ("dspark_noise_token_id".into(), json!(3)),
            ("dspark_target_layer_ids".into(), json!([2, 3])),
            ("dspark_markov_rank".into(), json!(16)),
            ("dspark_n_routed_experts".into(), json!(8)),
            ("dspark_num_experts_per_tok".into(), json!(2)),
        ]));
        fs::write(&cfg_path, cfg.to_string()).unwrap();

        let mut draft = Shard::default();
        let base = "language_model.mtp.0";
        for stage in ["attn", "ffn"] {
            draft.bf16(&format!("{base}.{stage}_norm.weight"), &[64], |_| 0x3f80);
            draft.bf16(&format!("{base}.hc_{stage}_fn"), &[24, 256], |i| {
                0x3a00 + (i % 33) as u16
            });
            draft.bf16(&format!("{base}.hc_{stage}_base"), &[24], |i| {
                0x3c00 + i as u16
            });
            draft.bf16(&format!("{base}.hc_{stage}_scale"), &[3], |_| 0x3d80);
        }
        draft.bf16(&format!("{base}.attn.attn_sink"), &[8], |_| 0x3d00);
        draft.bf16(&format!("{base}.attn.q_norm.weight"), &[64], |_| 0x3f80);
        draft.bf16(&format!("{base}.attn.kv_norm.weight"), &[64], |_| 0x3f80);
        for (name, shape) in [
            ("main_proj.weight", &[64, 128][..]),
            ("main_norm.weight", &[64]),
            ("attn.wq_a.weight", &[64, 64]),
            ("attn.wq_b.weight", &[512, 64]),
            ("attn.wkv.weight", &[64, 64]),
            ("attn.wo_a.weight", &[64, 256]),
            ("attn.wo_b.weight", &[64, 64]),
            ("norm.weight", &[64]),
            ("markov_head.embed.weight", &[256, 16]),
            ("markov_head.head.weight", &[256, 16]),
        ] {
            draft.bf16(&format!("{base}.{name}"), shape, |i| {
                match (name, constant_draft) {
                    ("markov_head.embed.weight", Some(_)) => 0x3f80,
                    ("markov_head.head.weight", Some(token)) => {
                        if i / 16 == token { 0x4300 } else { 0 }
                    }
                    _ if name.ends_with("norm.weight") => 0x3f80,
                    _ => 0x3c00 + (i % 29) as u16,
                }
            });
        }
        draft.bf16(&format!("{base}.ffn.gate.weight"), &[8, 64], |i| {
            0x3a00 + (i % 143) as u16
        });
        draft.bf16(&format!("{base}.ffn.gate.bias"), &[8], |i| {
            0x3b00 + 19 * i as u16
        });
        draft.bf16(&format!("{base}.ffn.gate.bias_vl"), &[8], |_| 0);
        for name in ["w1", "w3", "w2"] {
            draft.expert(&format!("{base}.ffn.experts.{name}"), 2);
            let rows = if name == "w1" { shared_w1_rows } else { 64 };
            draft.mxfp8(&format!("{base}.ffn.shared_experts.{name}"), rows, 64);
        }
        if legacy {
            draft.header.get_mut(&format!("{base}.main_proj.weight")).unwrap()["dtype"] = json!("LEGACY");
        }
        let shard = "mtp.safetensors";
        draft.write(&self.0.join(shard));
        let index_path = self.0.join("model.safetensors.index.json");
        let mut index: Value = serde_json::from_slice(&fs::read(&index_path).unwrap()).unwrap();
        let map = index["weight_map"].as_object_mut().unwrap();
        map.extend(draft.header.into_keys().map(|name| (name, json!(shard))));
        fs::write(index_path, index.to_string()).unwrap();
    }

    pub fn new() -> (Self, u64) {
        Self::build(false, 64)
    }

    #[allow(dead_code)]
    pub fn with_affine_dense(shared_w1_rows: usize) -> Self {
        Self::build(true, shared_w1_rows).0
    }

    fn build(affine_dense: bool, shared_w1_rows: usize) -> (Self, u64) {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("vf-deepseek-session-{}-{id}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let fixture = Self(root);
        let root = &fixture.0;
        fs::create_dir(root.join("engram")).unwrap();
        fs::write(root.join("config.json"), json!({
            "model_type": "deepseek_v41",
            "text_config": {
                "model_type": "deepseek_v41_text", "vocab_size": 256,
                "num_hidden_layers": 4, "max_position_embeddings": 2048,
                "index_n_heads": 4, "compress_ratios": [0, 2, 1, 1], "eos_token_id": 1,
                "engram_vocab_size": 256, "engram_compressed_vocab_size": 256,
                "engram_num_embeddings": [128, 128], "engram_layer_ids": [0, 1],
                "engram_head_dim": 256, "engram_n_heads": 8, "engram_max_ngram_size": 4,
                "engram_pad_token_id": 2,
                "rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64}
            }
        }).to_string()).unwrap();
        let mut tokens: Vec<_> = (0..256).map(|i| format!("token{i}")).collect();
        for (id, token) in [
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<pad>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<think>",
            "</think>",
            "<｜System｜>",
            "</｜DSML｜ calls>",
        ]
        .into_iter()
        .enumerate()
        {
            tokens[id] = token.into();
        }
        let vocab: BTreeMap<_, _> = tokens
            .into_iter()
            .enumerate()
            .map(|(i, token)| (token, i))
            .collect();
        fs::write(root.join("tokenizer.json"), json!({
            "version": "1.0", "pre_tokenizer": {"type": "WhitespaceSplit"}, "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "token255"}
        }).to_string()).unwrap();
        fs::write(
            root.join("tokenizer_config.json"),
            r#"{"eos_token":"<｜end▁of▁sentence｜>"}"#,
        )
        .unwrap();
        fs::write(
            root.join("chat_template.jinja"),
            include_str!("../fixtures/deepseek41/chat_template_1017.jinja"),
        )
        .unwrap();

        let mut trunk = Shard::default();
        let mut engram = Shard::default();
        let p = "language_model";
        if affine_dense {
            trunk.affine8(&format!("{p}.embed"), 256, 64);
            trunk.affine8(&format!("{p}.head"), 256, 64);
        } else {
            trunk.bf16(&format!("{p}.embed.weight"), &[256, 64], |i| {
                0x3d00 + ((i * 13 + i / 64) % 31) as u16
            });
            trunk.bf16(&format!("{p}.head.weight"), &[256, 64], |i| {
                0x3e00 + ((i * 7 + i / 64) % 61) as u16
            });
        }
        trunk.bf16(&format!("{p}.norm.weight"), &[64], |_| 0x3f80);
        for layer in 0..4 {
            let prefix = format!("{p}.layers.{layer}");
            let attn = format!("{prefix}.attn");
            for stage in ["attn", "ffn"] {
                trunk.bf16(&format!("{prefix}.{stage}_norm.weight"), &[64], |_| 0x3f80);
                trunk.bf16(&format!("{prefix}.hc_{stage}_fn"), &[24, 256], |i| {
                    0x3a00 + (i % 33) as u16
                });
                trunk.bf16(&format!("{prefix}.hc_{stage}_base"), &[24], |i| {
                    0x3c00 + i as u16
                });
                trunk.bf16(&format!("{prefix}.hc_{stage}_scale"), &[3], |_| 0x3d80);
            }
            trunk.bf16(&format!("{attn}.attn_sink"), &[8], |_| 0x3d00);
            trunk.bf16(&format!("{attn}.q_norm.weight"), &[64], |_| 0x3f80);
            trunk.bf16(&format!("{attn}.kv_norm.weight"), &[64], |_| 0x3f80);
            for (suffix, rows) in [("wq_a", 64), ("wq_b", 512), ("wkv", 64), ("wo_b", 64)] {
                let name = format!("{attn}.{suffix}");
                if affine_dense {
                    trunk.affine8(&name, rows, 64);
                } else {
                    trunk.mxfp8(&name, rows, 64);
                }
            }
            if affine_dense {
                trunk.affine8(&format!("{attn}.wo_a"), 64, 256);
            } else {
                trunk.bf16(&format!("{attn}.wo_a.weight"), &[64, 256], |i| {
                    if i % 256 == i / 256 { 0x3e80 } else { 0 }
                });
            }
            if (1..=2).contains(&layer) {
                trunk.bf16(&format!("{attn}.compressor.norm.weight"), &[64], |_| 0x3f80);
                trunk.mxfp8(&format!("{attn}.compressor.wkv"), 64, 64);
                if layer == 1 {
                    trunk.mxfp8(&format!("{attn}.compressor.wgate"), 64, 64);
                }
                trunk.mxfp8(&format!("{attn}.indexer.wk"), 64, 64);
                trunk.bf16(&format!("{attn}.indexer.k_norm.weight"), &[64], |_| 0x3f80);
            }
            if layer > 0 {
                trunk.mxfp8(&format!("{attn}.indexer.wq_b"), 256, 64);
                trunk.mxfp8(&format!("{attn}.indexer.weights_proj"), 4, 64);
            }
            if layer < 2 {
                let name = format!("{prefix}.engram");
                trunk.mxfp8(&format!("{name}.wkv"), 320, 6144);
                for norm in ["q_weight", "k_weight"] {
                    trunk.bf16(&format!("{name}.{norm}"), &[4, 64], |_| 0x3f80);
                }
                engram.tensor(
                    &format!("{name}.embed.weight"),
                    "F8_E4M3",
                    &[128, 256],
                    (0..128 * 256).map(|i| if (i + i / 256) % 7 == 0 { 0x28 } else { 0 }),
                );
                engram.tensor(
                    &format!("{name}.embed.scale"),
                    "F8_E8M0",
                    &[128, 8],
                    std::iter::repeat_n(127, 128 * 8),
                );
            }
            let ffn = format!("{prefix}.ffn");
            trunk.bf16(&format!("{ffn}.gate.weight"), &[8, 64], |i| {
                0x3a00 + (i % 143) as u16
            });
            trunk.bf16(&format!("{ffn}.gate.bias"), &[8], |i| {
                0x3b00 + 19 * i as u16
            });
            trunk.bf16(&format!("{ffn}.gate.bias_vl"), &[8], |_| 0);
            for w in ["w1", "w3", "w2"] {
                trunk.expert(&format!("{ffn}.experts.{w}"), 2 + layer % 2);
                let name = format!("{ffn}.shared_experts.{w}");
                if affine_dense {
                    let rows = if layer == 0 && w == "w1" { shared_w1_rows } else { 64 };
                    trunk.affine8(&name, rows, 64);
                } else {
                    trunk.mxfp8(&name, 64, 64);
                }
            }
        }
        trunk.write(&root.join("model.safetensors"));
        let weight_map: BTreeMap<_, _> = trunk
            .header
            .keys()
            .map(|k| (k, "model.safetensors"))
            .collect();
        fs::write(
            root.join("model.safetensors.index.json"),
            json!({"weight_map": weight_map}).to_string(),
        )
        .unwrap();
        let offset = engram.write(&root.join("engram/1.safetensors"));
        (fixture, offset)
    }
}
