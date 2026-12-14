//! A loadable four-layer DeepSeek-V4.1 checkpoint in the official layout, a calibration
//! corpus and the options of the quantize integration tests.

#![allow(dead_code)]

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

use serde_json::{Value, json};
use vesperforge::quantize::{Options, Recipe, Source, Target};

pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir()
            .join(format!("vf-quantize-s2-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(fs::canonicalize(path).unwrap())
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A fixed sequence of pseudo-random words.
pub struct Lcg(pub u64);

impl Lcg {
    pub fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }

    /// Uniform in [-scale, scale).
    pub fn value(&mut self, scale: f32) -> f32 {
        (self.next() as f32 / (1u64 << 31) as f32 - 1.0) * scale
    }
}

pub fn bf16(value: f32) -> [u8; 2] {
    let bits = value.to_bits();
    (((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16).to_le_bytes()
}

#[derive(Default)]
pub struct Shard {
    header: BTreeMap<String, Value>,
    data: Vec<u8>,
}

impl Shard {
    pub fn tensor(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: Vec<u8>) {
        let start = self.data.len();
        self.data.extend(bytes);
        self.header.insert(name.into(), json!({"dtype": dtype, "shape": shape, "data_offsets": [start, self.data.len()]}));
    }

    pub fn bf16(&mut self, rng: &mut Lcg, name: &str, shape: &[usize], scale: f32) {
        let n: usize = shape.iter().product();
        self.tensor(name, "BF16", shape, (0..n).flat_map(|_| bf16(rng.value(scale))).collect());
    }

    pub fn ones(&mut self, name: &str, size: usize) {
        self.tensor(name, "BF16", &[size], (0..size).flat_map(|_| bf16(1.0)).collect());
    }

    pub fn f32(&mut self, rng: &mut Lcg, name: &str, shape: &[usize], scale: f32) {
        let n: usize = shape.iter().product();
        self.tensor(name, "F32", shape, (0..n).flat_map(|_| rng.value(scale).to_le_bytes()).collect());
    }

    /// An FP8 weight with one exponent per 32x32 block, values below 0.12.
    pub fn fp8(&mut self, rng: &mut Lcg, stem: &str, rows: usize, cols: usize) {
        let codes = (0..rows * cols).map(|_| {
            let r = rng.next();
            (((r & 3) as u8) << 3) | ((r >> 2) & 7) as u8 | if r & 32 != 0 { 0x80 } else { 0 }
        });
        self.tensor(&format!("{stem}.weight"), "F8_E4M3", &[rows, cols], codes.collect());
        let blocks = rows.div_ceil(32) * cols.div_ceil(32);
        self.tensor(&format!("{stem}.scale"), "F8_E8M0", &[rows.div_ceil(32), cols.div_ceil(32)], vec![127; blocks]);
    }

    /// Routed experts: FP4 codes, two per byte, and one exponent per 32 columns (2^-6).
    pub fn experts(&mut self, rng: &mut Lcg, bank: &str, count: usize, rows: usize, cols: usize) {
        self.experts_with(rng, bank, count, rows, cols, false);
    }

    /// With `loud`, the exponent of input columns 32 to 63 is 16 times larger.
    pub fn experts_with(&mut self, rng: &mut Lcg, bank: &str, count: usize, rows: usize, cols: usize, loud: bool) {
        for expert in 0..count {
            for projection in ["w1", "w3", "w2"] {
                let codes = (0..rows * cols / 2).map(|_| rng.next() as u8).collect();
                self.tensor(&format!("{bank}.{expert}.{projection}.weight"), "I8", &[rows, cols / 2], codes);
                let scales = (0..rows * cols / 32)
                    .map(|i| if loud && i % (cols / 32) == 1 { 125 } else { 121 })
                    .collect();
                self.tensor(&format!("{bank}.{expert}.{projection}.scale"), "F8_E8M0", &[rows, cols / 32], scales);
            }
        }
    }

    pub fn write(&self, path: &Path) {
        let mut json = serde_json::to_vec(&self.header).unwrap();
        json.resize(json.len().next_multiple_of(8), b' ');
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend(json);
        bytes.extend(&self.data);
        fs::write(path, bytes).unwrap();
    }
}

pub const SHARDS: usize = 9;

pub fn shard_name(index: usize) -> String {
    format!("model-{index:05}-of-{SHARDS:05}.safetensors")
}

/// The mini four-layer DeepSeek-V4.1 geometry with values a forward pass keeps finite.
pub fn official_checkpoint(root: &Path) {
    official_checkpoint_with(root, false);
}

/// The same checkpoint. With `loud`, input columns 32 to 63 of every routed expert weigh 16
/// times the others, outlier channels of the kind a rotation spreads.
pub fn official_checkpoint_with(root: &Path, loud: bool) {
    let mut rng = Lcg(7);
    let mut shards: Vec<Shard> = (0..=SHARDS).map(|_| Shard::default()).collect();
    shards[1].bf16(&mut rng, "vision.norm.weight", &[4], 0.5);
    shards[1].bf16(&mut rng, "embed.weight", &[256, 64], 0.15);
    for marker in ["image_start", "image_end", "image_newline"] {
        shards[1].bf16(&mut rng, marker, &[64], 0.1);
    }
    for layer in 0..4 {
        let s = &mut shards[2 + layer];
        let p = format!("layers.{layer}");
        for stage in ["attn", "ffn"] {
            s.ones(&format!("{p}.{stage}_norm.weight"), 64);
            s.f32(&mut rng, &format!("{p}.hc_{stage}_fn"), &[24, 256], 0.05);
            s.f32(&mut rng, &format!("{p}.hc_{stage}_base"), &[24], 0.1);
            s.f32(&mut rng, &format!("{p}.hc_{stage}_scale"), &[3], 0.25);
        }
        s.f32(&mut rng, &format!("{p}.attn.attn_sink"), &[8], 0.5);
        s.ones(&format!("{p}.attn.q_norm.weight"), 64);
        s.ones(&format!("{p}.attn.kv_norm.weight"), 64);
        for (name, rows, cols) in [("wq_a", 64, 64), ("wq_b", 512, 64), ("wkv", 64, 64), ("wo_a", 64, 256), ("wo_b", 64, 64)] {
            s.fp8(&mut rng, &format!("{p}.attn.{name}"), rows, cols);
        }
        if (1..=2).contains(&layer) {
            s.ones(&format!("{p}.attn.compressor.norm.weight"), 64);
            s.bf16(&mut rng, &format!("{p}.attn.compressor.wkv.weight"), &[64, 64], 0.08);
            if layer == 1 {
                s.bf16(&mut rng, &format!("{p}.attn.compressor.wgate.weight"), &[64, 64], 0.08);
            }
            s.bf16(&mut rng, &format!("{p}.attn.indexer.wk.weight"), &[64, 64], 0.08);
            s.ones(&format!("{p}.attn.indexer.k_norm.weight"), 64);
        }
        if layer > 0 {
            s.fp8(&mut rng, &format!("{p}.attn.indexer.wq_b"), 256, 64);
            s.bf16(&mut rng, &format!("{p}.attn.indexer.weights_proj.weight"), &[4, 64], 0.08);
        }
        s.bf16(&mut rng, &format!("{p}.ffn.gate.weight"), &[8, 64], 0.1);
        s.f32(&mut rng, &format!("{p}.ffn.gate.bias"), &[8], 0.05);
        s.f32(&mut rng, &format!("{p}.ffn.gate.bias_vl"), &[8], 0.05);
        s.experts_with(&mut rng, &format!("{p}.ffn.experts"), 8, 64, 64, loud);
        for w in ["w1", "w3", "w2"] {
            s.fp8(&mut rng, &format!("{p}.ffn.shared_experts.{w}"), 64, 64);
        }
    }
    shards[6].bf16(&mut rng, "head.weight", &[256, 64], 0.12);
    shards[6].ones("norm.weight", 64);
    let m = "mtp.0";
    shards[7].fp8(&mut rng, &format!("{m}.main_proj"), 64, 128);
    shards[7].ones(&format!("{m}.main_norm.weight"), 64);
    for (name, rows, cols) in [("wq_a", 64, 64), ("wq_b", 512, 64), ("wkv", 64, 64), ("wo_a", 64, 256), ("wo_b", 64, 64)] {
        shards[7].fp8(&mut rng, &format!("{m}.attn.{name}"), rows, cols);
    }
    shards[7].ones(&format!("{m}.norm.weight"), 64);
    shards[7].bf16(&mut rng, &format!("{m}.markov_head.embed.weight"), &[256, 16], 0.1);
    shards[7].bf16(&mut rng, &format!("{m}.markov_head.head.weight"), &[256, 16], 0.1);
    shards[7].experts(&mut rng, &format!("{m}.ffn.experts"), 8, 64, 64);
    for (index, layer) in [(8, 0), (9, 1)] {
        let s = &mut shards[index];
        let p = format!("layers.{layer}.engram");
        let table = (0..128 * 256).map(|_| { let r = rng.next(); ((r & 3) << 3) as u8 | ((r >> 2) & 7) as u8 }).collect();
        s.tensor(&format!("{p}.embed.weight"), "F8_E4M3", &[128, 256], table);
        s.tensor(&format!("{p}.embed.scale"), "F8_E8M0", &[128, 8], vec![127; 128 * 8]);
        s.bf16(&mut rng, &format!("{p}.q_weight"), &[4, 64], 0.8);
        s.bf16(&mut rng, &format!("{p}.k_weight"), &[4, 64], 0.8);
        s.fp8(&mut rng, &format!("{p}.wkv"), 320, 6144);
    }
    let mut weight_map = BTreeMap::new();
    for (index, shard) in shards.iter().enumerate().skip(1) {
        shard.write(&root.join(shard_name(index)));
        for name in shard.header.keys() {
            weight_map.insert(name.clone(), shard_name(index));
        }
    }
    fs::write(root.join("model.safetensors.index.json"), json!({"weight_map": weight_map}).to_string()).unwrap();
    fs::write(root.join("config.json"), json!({
        "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [32, 32], "scale_fmt": "ue8m0", "expert_dtype": "fp4"},
        "text_config": {
            "model_type": "deepseek_v41_text", "vocab_size": 256,
            "num_hidden_layers": 4, "max_position_embeddings": 2048,
            "index_n_heads": 4, "compress_ratios": [0, 2, 1, 1], "eos_token_id": 1,
            "engram_vocab_size": 256, "engram_compressed_vocab_size": 256,
            "engram_num_embeddings": [128, 128], "engram_layer_ids": [0, 1],
            "engram_head_dim": 256, "engram_n_heads": 8, "engram_max_ngram_size": 4,
            "engram_pad_token_id": 2,
            "rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64},
            "num_nextn_predict_layers": 1, "dspark_block_size": 4, "dspark_noise_token_id": 3,
            "dspark_target_layer_ids": [2, 3], "dspark_markov_rank": 16,
            "dspark_n_routed_experts": 8, "dspark_num_experts_per_tok": 2
        }
    }).to_string()).unwrap();
    let mut tokens: Vec<String> = (0..256).map(|i| format!("token{i}")).collect();
    for (id, token) in ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<pad>"].into_iter().enumerate() {
        tokens[id] = token.into();
    }
    let vocab: BTreeMap<_, _> = tokens.into_iter().enumerate().map(|(i, token)| (token, i)).collect();
    fs::write(root.join("tokenizer.json"), json!({
        "version": "1.0", "pre_tokenizer": {"type": "WhitespaceSplit"},
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "token255"}
    }).to_string()).unwrap();
    fs::write(root.join("tokenizer_config.json"), r#"{"eos_token":"<｜end▁of▁sentence｜>"}"#).unwrap();
}

/// JSON lines of fictional text over the ordinary tokens, about 1,300 tokens.
pub fn corpus(path: &Path) {
    let mut rng = Lcg(11);
    let mut lines = String::new();
    for _ in 0..20 {
        let words: Vec<String> = (0..64).map(|_| format!("token{}", 9 + rng.next() % 240)).collect();
        lines.push_str(&json!({"text": words.join(" ")}).to_string());
        lines.push('\n');
    }
    fs::write(path, lines).unwrap();
}

pub fn options(source: &Path, out: &Path, corpus: &Path, cache: &Path) -> Options {
    let mut options = Options::new(Source::Model(source.to_path_buf()), Target::Out(out.to_path_buf()));
    options.calibration.recipe = Recipe::Oqe;
    options.calibration.calib = Some(corpus.to_path_buf());
    options.calibration.calib_tokens = 1024;
    options.calibration.bpw = 3.0;
    options.calibration.verify = true;
    options.digest_cache = Some(cache.to_path_buf());
    options
}

/// Weight shards and the index, by name.
pub fn weights(root: &Path) -> BTreeMap<String, Vec<u8>> {
    fs::read_dir(root)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".safetensors") || name == "model.safetensors.index.json")
        .map(|name| {
            let bytes = fs::read(root.join(&name)).unwrap();
            (name, bytes)
        })
        .collect()
}
