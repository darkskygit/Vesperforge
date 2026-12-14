//! `vesperforge quantize --recipe oqe`: calibrated 2/3-bit routed experts on a loadable
//! four-layer checkpoint in the official DeepSeek-V4.1-Flash layout, the top-k choice of
//! 3-bit gate and up layers, the `--verify` report, a run interrupted after a layer commit
//! that resumes to the same bytes, and an in-place run that resumes with other calibration
//! settings.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

use serde_json::{Value, json};
use vesperforge::{
    deepseek41_loader::DeepSeek41Manifest,
    quantize::{self, Options, Point, Recipe, Source, Stop, Target},
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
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
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }

    /// Uniform in [-scale, scale).
    fn value(&mut self, scale: f32) -> f32 {
        (self.next() as f32 / (1u64 << 31) as f32 - 1.0) * scale
    }
}

fn bf16(value: f32) -> [u8; 2] {
    let bits = value.to_bits();
    (((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16).to_le_bytes()
}

#[derive(Default)]
struct Shard {
    header: BTreeMap<String, Value>,
    data: Vec<u8>,
}

impl Shard {
    fn tensor(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: Vec<u8>) {
        let start = self.data.len();
        self.data.extend(bytes);
        self.header.insert(name.into(), json!({"dtype": dtype, "shape": shape, "data_offsets": [start, self.data.len()]}));
    }

    fn bf16(&mut self, rng: &mut Lcg, name: &str, shape: &[usize], scale: f32) {
        let n: usize = shape.iter().product();
        self.tensor(name, "BF16", shape, (0..n).flat_map(|_| bf16(rng.value(scale))).collect());
    }

    fn ones(&mut self, name: &str, size: usize) {
        self.tensor(name, "BF16", &[size], (0..size).flat_map(|_| bf16(1.0)).collect());
    }

    fn f32(&mut self, rng: &mut Lcg, name: &str, shape: &[usize], scale: f32) {
        let n: usize = shape.iter().product();
        self.tensor(name, "F32", shape, (0..n).flat_map(|_| rng.value(scale).to_le_bytes()).collect());
    }

    /// An FP8 weight with one exponent per 32x32 block, values below 0.12.
    fn fp8(&mut self, rng: &mut Lcg, stem: &str, rows: usize, cols: usize) {
        let codes = (0..rows * cols).map(|_| {
            let r = rng.next();
            (((r & 3) as u8) << 3) | ((r >> 2) & 7) as u8 | if r & 32 != 0 { 0x80 } else { 0 }
        });
        self.tensor(&format!("{stem}.weight"), "F8_E4M3", &[rows, cols], codes.collect());
        let blocks = rows.div_ceil(32) * cols.div_ceil(32);
        self.tensor(&format!("{stem}.scale"), "F8_E8M0", &[rows.div_ceil(32), cols.div_ceil(32)], vec![127; blocks]);
    }

    /// Routed experts: FP4 codes, two per byte, and one exponent per 32 columns (2^-6).
    fn experts(&mut self, rng: &mut Lcg, bank: &str, count: usize, rows: usize, cols: usize) {
        for expert in 0..count {
            for projection in ["w1", "w3", "w2"] {
                let codes = (0..rows * cols / 2).map(|_| rng.next() as u8).collect();
                self.tensor(&format!("{bank}.{expert}.{projection}.weight"), "I8", &[rows, cols / 2], codes);
                self.tensor(&format!("{bank}.{expert}.{projection}.scale"), "F8_E8M0", &[rows, cols / 32],
                    vec![121; rows * cols / 32]);
            }
        }
    }

    fn write(&self, path: &Path) {
        let mut json = serde_json::to_vec(&self.header).unwrap();
        json.resize(json.len().next_multiple_of(8), b' ');
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend(json);
        bytes.extend(&self.data);
        fs::write(path, bytes).unwrap();
    }
}

const SHARDS: usize = 9;

fn shard_name(index: usize) -> String {
    format!("model-{index:05}-of-{SHARDS:05}.safetensors")
}

/// The mini four-layer DeepSeek-V4.1 geometry with values a forward pass keeps finite.
fn official_checkpoint(root: &Path) {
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
        s.experts(&mut rng, &format!("{p}.ffn.experts"), 8, 64, 64);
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
fn corpus(path: &Path) {
    let mut rng = Lcg(11);
    let mut lines = String::new();
    for _ in 0..20 {
        let words: Vec<String> = (0..64).map(|_| format!("token{}", 9 + rng.next() % 240)).collect();
        lines.push_str(&json!({"text": words.join(" ")}).to_string());
        lines.push('\n');
    }
    fs::write(path, lines).unwrap();
}

fn options(source: &Path, out: &Path, corpus: &Path, cache: &Path) -> Options {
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
fn weights(root: &Path) -> BTreeMap<String, Vec<u8>> {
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

#[test]
fn quantize_s2_resume_and_topk() {
    let dir = TempDir::new("oqe");
    let source = dir.0.join("src");
    fs::create_dir_all(&source).unwrap();
    official_checkpoint(&source);
    let calib = dir.0.join("calib.jsonl");
    corpus(&calib);
    let cache = dir.0.join("cache");

    // An uninterrupted run.
    let whole = dir.0.join("whole");
    let mut log = Vec::new();
    quantize::run(&options(&source, &whole, &calib, &cache), &mut log).unwrap_or_else(|err| {
        panic!("{err}\n{}", String::from_utf8_lossy(&log))
    });
    let log = String::from_utf8(log).unwrap();
    for include_mtp in [true, false] {
        DeepSeek41Manifest::inspect(&whole, include_mtp).unwrap();
    }
    let index: Value = serde_json::from_slice(&fs::read(whole.join("model.safetensors.index.json")).unwrap()).unwrap();
    let files: std::collections::BTreeSet<&str> =
        index["weight_map"].as_object().unwrap().values().map(|file| file.as_str().unwrap()).collect();
    let gu3: Vec<_> = files.iter().filter(|file| file.ends_with("-gu3.safetensors")).collect();
    let gu2: Vec<_> = files.iter().filter(|file| file.ends_with("-gu2.safetensors")).collect();
    let base: Vec<_> = files.iter().filter(|file| file.ends_with("-base.safetensors")).collect();
    assert_eq!((gu3.len(), gu2.len(), base.len()), (1, 3, 4), "{files:?}\n{log}");
    let on_disk = weights(&whole);
    assert_eq!(on_disk.keys().filter(|name| name.contains("-gu")).count(), 4, "unused candidates stay: {:?}", on_disk.keys());
    for i in 2..=5 {
        assert!(!whole.join(format!("model-0000{i}-of-00009.safetensors")).exists(), "lossless layer shard {i} stays");
    }
    let config: Value = serde_json::from_slice(&fs::read(whole.join("config.json")).unwrap()).unwrap();
    // model-layer-LL-gu3.safetensors
    let gu3_layer: usize = gu3[0][12..14].parse().unwrap();
    for layer in 0..4 {
        let bits = if layer == gu3_layer { 3 } else { 2 };
        for projection in ["w1", "w3"] {
            let entry = &config["quantization"][format!("language_model.layers.{layer}.ffn.experts.{projection}")];
            assert_eq!(entry, &json!({"group_size": 64, "bits": bits, "mode": "affine"}), "{layer} {projection}");
        }
        let entry = &config["quantization"][format!("language_model.layers.{layer}.ffn.experts.w2")];
        assert_eq!(entry, &json!({"group_size": 64, "bits": 3, "mode": "affine"}));
    }

    let report: Value = serde_json::from_slice(&fs::read(whole.join("quantize_report.json")).unwrap()).unwrap();
    let metrics = &report["metrics"];
    let bucket = metrics["kld_top128_tail_bucket"].as_f64().unwrap();
    let upper = metrics["kld_strict_upper_bound"].as_f64().unwrap();
    let top1 = metrics["top1_agreement"].as_f64().unwrap();
    let top5 = metrics["top5_recall"].as_f64().unwrap();
    assert!(bucket.is_finite() && upper.is_finite() && 0.0 <= bucket && bucket <= upper, "{report}");
    assert!((0.0..=1.0).contains(&top1) && (0.0..=1.0).contains(&top5), "{report}");
    assert_eq!(metrics["rows"], json!(512), "{report}");
    assert_eq!(report["gu3_layers"], json!([gu3_layer]), "{report}");
    let layers = report["layers"].as_array().unwrap();
    assert_eq!(layers.len(), 4);
    let best = layers
        .iter()
        .max_by(|a, b| a["delta"].as_f64().unwrap().total_cmp(&b["delta"].as_f64().unwrap()))
        .unwrap();
    assert_eq!(best["layer"], json!(gu3_layer), "{report}");
    for layer in layers {
        assert!(layer["mse_gu2"].as_f64().unwrap() > 0.0 && layer["mse_gu3"].as_f64().unwrap() > 0.0, "{report}");
    }

    // A run stopped right after layer 1 commits, then resumed.
    let resumed = dir.0.join("resumed");
    let mut stopped = options(&source, &resumed, &calib, &cache);
    stopped.stop = Stop::at(|point| matches!(point, Point::Committed { output } if *output == "model-layer-01-base.safetensors"));
    let error = quantize::run(&stopped, &mut std::io::sink()).unwrap_err();
    assert!(error.contains("stopped at"), "{error}");
    let mut log = Vec::new();
    quantize::run(&options(&source, &resumed, &calib, &cache), &mut log).unwrap();
    let log = String::from_utf8(log).unwrap();
    assert!(!log.contains("[layer 1/4]") && !log.contains("[layer 2/4]") && log.contains("[layer 3/4]"), "{log}");
    let again = weights(&resumed);
    assert_eq!(again.keys().collect::<Vec<_>>(), on_disk.keys().collect::<Vec<_>>());
    for (name, bytes) in &on_disk {
        assert!(again[name] == *bytes, "{name} differs after the resumed run");
    }
}

#[test]
fn in_place_calibration_resumes_with_other_settings() {
    let dir = TempDir::new("in-place");
    let model = dir.0.join("model");
    fs::create_dir_all(&model).unwrap();
    official_checkpoint(&model);
    let calib = dir.0.join("calib.jsonl");
    corpus(&calib);
    let cache = dir.0.join("cache");
    let in_place = |tokens: u64, bpw: f64| {
        let mut options = options(&model, &model, &calib, &cache);
        options.target = Target::InPlace;
        options.calibration.calib_tokens = tokens;
        options.calibration.bpw = bpw;
        options
    };

    // A corpus too short for two windows stops the run before any source shard goes.
    let error = quantize::run(&in_place(300, 3.0), &mut std::io::sink()).unwrap_err();
    assert!(error.contains("at least 512"), "{error}");
    assert!(model.join(shard_name(2)).exists());

    // Stopped after the repack deleted every source shard and the first layer committed.
    let mut stopped = in_place(1024, 3.0);
    stopped.stop = Stop::at(|point| matches!(point, Point::Committed { output } if *output == "model-layer-00-base.safetensors"));
    let error = quantize::run(&stopped, &mut std::io::sink()).unwrap_err();
    assert!(error.contains("stopped at"), "{error}");
    assert!(!model.join(shard_name(2)).exists(), "the in-place repack keeps a source shard");

    // Other calibration settings calibrate again from the lossless repack.
    let mut log = Vec::new();
    quantize::run(&in_place(768, 3.5), &mut log).unwrap_or_else(|err| panic!("{err}\n{}", String::from_utf8_lossy(&log)));
    let log = String::from_utf8(log).unwrap();
    assert!(log.contains("calibrating again") && log.contains("[layer 1/4]"), "{log}");
    for include_mtp in [true, false] {
        DeepSeek41Manifest::inspect(&model, include_mtp).unwrap();
    }
    let index: Value = serde_json::from_slice(&fs::read(model.join("model.safetensors.index.json")).unwrap()).unwrap();
    let files: std::collections::BTreeSet<&str> =
        index["weight_map"].as_object().unwrap().values().map(|file| file.as_str().unwrap()).collect();
    assert_eq!(files.iter().filter(|file| file.ends_with("-gu3.safetensors")).count(), 4, "{files:?}");
    assert_eq!(files.iter().filter(|file| file.ends_with("-gu2.safetensors")).count(), 0, "{files:?}");
    let report: Value = serde_json::from_slice(&fs::read(model.join("quantize_report.json")).unwrap()).unwrap();
    assert_eq!((report["windows"].as_u64(), report["window_tokens"].as_u64()), (Some(3), Some(256)), "{report}");
    assert_eq!(report["gu3_layers"], json!([0, 1, 2, 3]), "{report}");
    let metrics = &report["metrics"];
    let bucket = metrics["kld_top128_tail_bucket"].as_f64().unwrap();
    assert!(0.0 <= bucket && bucket <= metrics["kld_strict_upper_bound"].as_f64().unwrap(), "{report}");
    assert!(!dir.0.join("model.vf-quantize.work").exists());
}

/// Calibration files in the index and the report beside it.
fn calibrated_files(root: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(root)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with("model-layer-") || name.starts_with("rest-") || name == "quantize_report.json")
        .collect();
    names.sort();
    names
}

fn stop_at(mut options: Options, stage: &'static str) -> Options {
    options.stop = Stop::at(move |point| matches!(point, Point::Calibration { stage: at } if *at == stage));
    options
}

#[test]
fn calibration_stages_decide_what_a_rerun_may_change() {
    let dir = TempDir::new("stages");
    let source = dir.0.join("src");
    fs::create_dir_all(&source).unwrap();
    official_checkpoint(&source);
    let calib = dir.0.join("calib.jsonl");
    corpus(&calib);
    let cache = dir.0.join("cache");
    let work = |out: &Path| out.with_file_name(format!("{}.vf-quantize.work", out.file_name().unwrap().to_string_lossy()));
    let staged = |out: &Path| work(out).join("out");
    let stopped = |options: Options, stage| {
        let error = quantize::run(&stop_at(options, stage), &mut std::io::sink()).unwrap_err();
        assert!(error.contains("stopped at"), "{error}");
    };

    // Stopped with the report written and the lossless layers intact: other settings
    // calibrate again.
    let out = dir.0.join("recalibrated");
    stopped(options(&source, &out, &calib, &cache), "reported");
    assert!(staged(&out).join("quantize_report.json").exists());
    let mut other = options(&source, &out, &calib, &cache);
    other.calibration.bpw = 3.5;
    let mut log = Vec::new();
    quantize::run(&other, &mut log).unwrap();
    let log = String::from_utf8(log).unwrap();
    assert!(log.contains("calibrating again"), "{log}");
    let report: Value = serde_json::from_slice(&fs::read(out.join("quantize_report.json")).unwrap()).unwrap();
    assert_eq!(report["gu3_layers"], json!([0, 1, 2, 3]), "{report}");
    DeepSeek41Manifest::inspect(&out, true).unwrap();

    // The same stop, then the lossless recipe: no calibration file and no report stays.
    let out = dir.0.join("lossless");
    stopped(options(&source, &out, &calib, &cache), "reported");
    let mut lossless = options(&source, &out, &calib, &cache);
    lossless.calibration = quantize::Calibration::default();
    let mut log = Vec::new();
    quantize::run(&lossless, &mut log).unwrap();
    let log = String::from_utf8(log).unwrap();
    assert!(log.contains("dropping an unfinished calibration of 4 layers"), "{log}");
    assert_eq!(calibrated_files(&out), Vec::<String>::new());
    for include_mtp in [true, false] {
        DeepSeek41Manifest::inspect(&out, include_mtp).unwrap();
    }
    for i in 2..=5 {
        assert!(out.join(shard_name(i)).exists(), "lossless layer shard {i} is missing");
    }

    // Stopped once the cleaning is recorded: other settings and the lossless recipe are
    // refused, and the same settings finish.
    let out = dir.0.join("cleaning");
    stopped(options(&source, &out, &calib, &cache), "cleaning");
    let mut other = options(&source, &out, &calib, &cache);
    other.calibration.bpw = 3.5;
    let error = quantize::run(&other, &mut std::io::sink()).unwrap_err();
    assert!(error.contains("already deletes the lossless layers"), "{error}");
    let mut lossless = options(&source, &out, &calib, &cache);
    lossless.calibration = quantize::Calibration::default();
    let error = quantize::run(&lossless, &mut std::io::sink()).unwrap_err();
    assert!(error.contains("can only resume with --recipe oqe"), "{error}");
    quantize::run(&options(&source, &out, &calib, &cache), &mut std::io::sink()).unwrap();
    for include_mtp in [true, false] {
        DeepSeek41Manifest::inspect(&out, include_mtp).unwrap();
    }
    assert!(out.join("quantize_report.json").exists());

    // Stopped after the cleaning: the corpus may be gone, the swap still finishes.
    let out = dir.0.join("cleaned");
    let moved = dir.0.join("moved.jsonl");
    stopped(options(&source, &out, &calib, &cache), "cleaned");
    fs::rename(&calib, &moved).unwrap();
    quantize::run(&options(&source, &out, &calib, &cache), &mut std::io::sink()).unwrap();
    fs::rename(&moved, &calib).unwrap();
    for include_mtp in [true, false] {
        DeepSeek41Manifest::inspect(&out, include_mtp).unwrap();
    }
    assert!(!work(&out).exists());
}
