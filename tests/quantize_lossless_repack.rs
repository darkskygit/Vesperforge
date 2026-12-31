//! `vesperforge quantize`: the lossless DeepSeek-V4.1-Flash repack from a local directory
//! and from a Hugging Face repository served in process, with interruptions at every kind
//! of step and resumed runs that must produce the same bytes.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{BufRead, BufReader, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use serde_json::{Value, json};
use vesperforge::{
    deepseek41_loader::DeepSeek41Manifest,
    moss_lora::{hex_sha256, sha256_bytes},
    quantize::{self, Command, Options, Point, Recipe, Source, Stop, Target},
};

// ---------------------------------------------------------------------------------------
// A four-layer checkpoint in the official DeepSeek-V4.1-Flash layout.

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

    fn pattern(&mut self, name: &str, dtype: &str, shape: &[usize], width: usize, seed: usize) {
        let n = shape.iter().product::<usize>() * width;
        self.tensor(name, dtype, shape, (0..n).map(|i| ((i * 131 + seed * 17 + i / 7) % 251) as u8).collect());
    }

    fn bf16(&mut self, name: &str, shape: &[usize], seed: usize) {
        self.pattern(name, "BF16", shape, 2, seed);
    }

    fn f32(&mut self, name: &str, shape: &[usize], seed: usize) {
        self.pattern(name, "F32", shape, 4, seed);
    }

    /// An FP8 weight with one exponent per 32x32 block. Codes avoid NaN.
    fn fp8(&mut self, stem: &str, rows: usize, cols: usize, seed: usize) {
        let codes = (0..rows * cols)
            .map(|i| ((i * 37 + seed) % 126) as u8 | if (i + seed) % 3 == 0 { 0x80 } else { 0 })
            .collect();
        self.tensor(&format!("{stem}.weight"), "F8_E4M3", &[rows, cols], codes);
        let blocks = rows.div_ceil(32) * cols.div_ceil(32);
        let scales = (0..blocks).map(|i| (118 + (i * 5 + seed) % 17) as u8).collect();
        self.tensor(&format!("{stem}.scale"), "F8_E8M0", &[rows.div_ceil(32), cols.div_ceil(32)], scales);
    }

    /// Routed experts: FP4 codes, two per byte, and one exponent per 32 columns.
    fn experts(&mut self, bank: &str, count: usize, rows: usize, cols: usize, seed: usize) {
        for expert in 0..count {
            for (w, projection) in ["w1", "w3", "w2"].into_iter().enumerate() {
                let s = seed + expert * 3 + w;
                self.pattern(&format!("{bank}.{expert}.{projection}.weight"), "I8", &[rows, cols / 2], 1, s);
                let scales = (0..rows * cols / 32).map(|i| (120 + (i + s) % 11) as u8).collect();
                self.tensor(&format!("{bank}.{expert}.{projection}.scale"), "F8_E8M0", &[rows, cols / 32], scales);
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

const SHARDS: usize = 10;
/// Bytes per range request against the in-process endpoint.
const CHUNK: u64 = 256 * 1024;

fn shard_name(index: usize) -> String {
    format!("model-{index:05}-of-{SHARDS:05}.safetensors")
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir()
            .join(format!("vf-quantize-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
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

/// Write the official-layout checkpoint into `root`.
fn official_checkpoint(root: &Path) {
    let mut shards: Vec<Shard> = (0..=SHARDS).map(|_| Shard::default()).collect();
    // 1: vision stem and aligner.
    shards[1].bf16("aligner.w1.weight", &[8, 4], 1);
    shards[1].bf16("vision.norm.weight", &[4], 2);
    shards[1].bf16("vision.patch_embed.proj.weight", &[4, 12], 3);
    // 2: embeddings and image markers.
    shards[2].bf16("embed.weight", &[256, 64], 4);
    for marker in ["image_start", "image_end", "image_newline"] {
        shards[2].bf16(marker, &[64], 5);
    }
    // 3..=6: one layer each, with one vision block.
    for layer in 0..4 {
        let s = &mut shards[3 + layer];
        let p = format!("layers.{layer}");
        let seed = 100 * (layer + 1);
        for stage in ["attn", "ffn"] {
            s.bf16(&format!("{p}.{stage}_norm.weight"), &[64], seed);
            s.f32(&format!("{p}.hc_{stage}_fn"), &[24, 256], seed + 1);
            s.f32(&format!("{p}.hc_{stage}_base"), &[24], seed + 2);
            s.f32(&format!("{p}.hc_{stage}_scale"), &[3], seed + 3);
        }
        s.f32(&format!("{p}.attn.attn_sink"), &[8], seed + 4);
        s.bf16(&format!("{p}.attn.q_norm.weight"), &[64], seed + 5);
        s.bf16(&format!("{p}.attn.kv_norm.weight"), &[64], seed + 6);
        for (name, rows, cols) in [("wq_a", 64, 64), ("wq_b", 512, 64), ("wkv", 64, 64), ("wo_a", 64, 256), ("wo_b", 64, 64)] {
            s.fp8(&format!("{p}.attn.{name}"), rows, cols, seed + rows + cols);
        }
        if (1..=2).contains(&layer) {
            s.bf16(&format!("{p}.attn.compressor.norm.weight"), &[64], seed + 7);
            s.bf16(&format!("{p}.attn.compressor.wkv.weight"), &[64, 64], seed + 8);
            if layer == 1 {
                s.bf16(&format!("{p}.attn.compressor.wgate.weight"), &[64, 64], seed + 9);
            }
            s.bf16(&format!("{p}.attn.indexer.wk.weight"), &[64, 64], seed + 10);
            s.bf16(&format!("{p}.attn.indexer.k_norm.weight"), &[64], seed + 11);
        }
        if layer > 0 {
            s.fp8(&format!("{p}.attn.indexer.wq_b"), 256, 64, seed + 12);
            s.bf16(&format!("{p}.attn.indexer.weights_proj.weight"), &[4, 64], seed + 13);
        }
        s.bf16(&format!("{p}.ffn.gate.weight"), &[8, 64], seed + 14);
        s.f32(&format!("{p}.ffn.gate.bias"), &[8], seed + 15);
        s.f32(&format!("{p}.ffn.gate.bias_vl"), &[8], seed + 16);
        s.experts(&format!("{p}.ffn.experts"), 8, 64, 64, seed + 17);
        for w in ["w1", "w3", "w2"] {
            s.fp8(&format!("{p}.ffn.shared_experts.{w}"), 64, 64, seed + 40);
        }
        s.bf16(&format!("vision.blocks.{layer}.attn.wqkv.weight"), &[12, 4], seed + 50);
        s.bf16(&format!("vision.blocks.{layer}.norm1.weight"), &[4], seed + 51);
    }
    // 7: output head.
    shards[7].bf16("head.weight", &[256, 64], 7);
    shards[7].bf16("norm.weight", &[64], 8);
    // 8: the DSpark draft stage.
    let m = "mtp.0";
    shards[8].fp8(&format!("{m}.main_proj"), 64, 128, 9);
    shards[8].bf16(&format!("{m}.main_norm.weight"), &[64], 10);
    for (name, rows, cols) in [("wq_a", 64, 64), ("wq_b", 512, 64), ("wkv", 64, 64), ("wo_a", 64, 256), ("wo_b", 64, 64)] {
        shards[8].fp8(&format!("{m}.attn.{name}"), rows, cols, 11 + rows);
    }
    shards[8].bf16(&format!("{m}.norm.weight"), &[64], 12);
    shards[8].bf16(&format!("{m}.markov_head.embed.weight"), &[256, 16], 13);
    shards[8].bf16(&format!("{m}.markov_head.head.weight"), &[256, 16], 14);
    shards[8].experts(&format!("{m}.ffn.experts"), 8, 64, 64, 15);
    // 9, 10: the two Engram layers, table first as in the official shards.
    for (index, layer) in [(9, 0), (10, 1)] {
        let s = &mut shards[index];
        let p = format!("layers.{layer}.engram");
        s.tensor(&format!("{p}.embed.weight"), "F8_E4M3", &[128, 256],
            (0..128 * 256).map(|i| ((i * 7 + layer) % 120) as u8).collect());
        s.tensor(&format!("{p}.embed.scale"), "F8_E8M0", &[128, 8], (0..128 * 8).map(|i| (125 + i % 5) as u8).collect());
        s.bf16(&format!("{p}.q_weight"), &[4, 64], 20 + layer);
        s.bf16(&format!("{p}.k_weight"), &[4, 64], 22 + layer);
        s.fp8(&format!("{p}.wkv"), 320, 6144, 24 + layer);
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
    fs::write(root.join("tokenizer.json"), "{\"version\": \"1.0\"}").unwrap();
    fs::write(root.join("tokenizer_config.json"), "{}").unwrap();
    fs::create_dir_all(root.join("encoding")).unwrap();
    fs::write(root.join("encoding/README.md"), "fictional encoder notes\n").unwrap();
    fs::write(root.join("LICENSE"), "MIT\n").unwrap();
}

// ---------------------------------------------------------------------------------------
// Expected output, computed here from the definitions of the formats.

struct Tensor {
    dtype: String,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn read_safetensors(path: &Path) -> BTreeMap<String, Tensor> {
    let bytes = fs::read(path).unwrap();
    let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: BTreeMap<String, Value> = serde_json::from_slice(&bytes[8..8 + len]).unwrap();
    let data = &bytes[8 + len..];
    header
        .into_iter()
        .filter(|(name, _)| name != "__metadata__")
        .map(|(name, entry)| {
            let [start, end] = [0, 1].map(|i| entry["data_offsets"][i].as_u64().unwrap() as usize);
            let tensor = Tensor {
                dtype: entry["dtype"].as_str().unwrap().into(),
                shape: entry["shape"].as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect(),
                bytes: data[start..end].to_vec(),
            };
            (name, tensor)
        })
        .collect()
}

fn e4m3(code: u8) -> f64 {
    let sign = if code & 0x80 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((code >> 3) & 0xf);
    let mantissa = f64::from(code & 7);
    sign * if exponent == 0 { mantissa / 8.0 * 2f64.powi(-6) } else { (1.0 + mantissa / 8.0) * 2f64.powi(exponent - 7) }
}

fn bf16_bits(value: f64) -> u16 {
    let bits = (value as f32).to_bits();
    assert_eq!(bits & 0xffff, 0, "an FP8 value is exact in BF16");
    (bits >> 16) as u16
}

/// The tensors of the converted checkpoint, from the source and the format definitions.
fn expected_main(source: &Path) -> BTreeMap<String, Tensor> {
    let mut all = BTreeMap::new();
    for index in 1..=SHARDS {
        all.extend(read_safetensors(&source.join(shard_name(index))));
    }
    let mut out = BTreeMap::new();
    let mut banks: BTreeMap<String, Vec<(usize, Vec<u8>, Vec<u8>, Vec<usize>)>> = BTreeMap::new();
    for (name, tensor) in &all {
        if name.contains(".engram.embed.") || name.ends_with(".scale") {
            continue;
        }
        let vision = ["vision.", "aligner.", "image_"].iter().any(|prefix| name.starts_with(prefix));
        let out_name = if vision { name.clone() } else { format!("language_model.{name}") };
        if tensor.dtype == "I8" {
            let parts: Vec<&str> = name.split('.').collect();
            let expert: usize = parts[parts.len() - 3].parse().unwrap();
            let bank = format!("language_model.{}.{}", parts[..parts.len() - 3].join("."), parts[parts.len() - 2]);
            let scale = &all[&name.replace(".weight", ".scale")];
            banks.entry(bank).or_default().push((expert, tensor.bytes.clone(), scale.bytes.clone(), tensor.shape.clone()));
            continue;
        }
        if tensor.dtype != "F8_E4M3" {
            out.insert(out_name, Tensor { dtype: tensor.dtype.clone(), shape: tensor.shape.clone(), bytes: tensor.bytes.clone() });
            continue;
        }
        let scale = &all[&name.replace(".weight", ".scale")];
        let (rows, cols) = (tensor.shape[0], tensor.shape[1]);
        let blocks = cols.div_ceil(32);
        if name.ends_with(".attn.wo_a.weight") {
            let mut bytes = Vec::new();
            for (i, &code) in tensor.bytes.iter().enumerate() {
                let exponent = scale.bytes[(i / cols / 32) * blocks + (i % cols) / 32];
                let value = e4m3(code) * 2f64.powi(i32::from(exponent) - 127);
                bytes.extend(bf16_bits(value).to_le_bytes());
            }
            out.insert(out_name, Tensor { dtype: "BF16".into(), shape: vec![rows, cols], bytes });
        } else {
            let scales = (0..rows).flat_map(|r| scale.bytes[(r / 32) * blocks..(r / 32 + 1) * blocks].to_vec()).collect();
            out.insert(out_name.replace(".weight", ".scales"), Tensor { dtype: "U8".into(), shape: vec![rows, cols / 32], bytes: scales });
            out.insert(out_name, Tensor { dtype: "U32".into(), shape: vec![rows, cols / 4], bytes: tensor.bytes.clone() });
        }
    }
    for (bank, mut experts) in banks {
        experts.sort_by_key(|(expert, ..)| *expert);
        let [rows, half] = experts[0].3[..] else { unreachable!() };
        let n = experts.len();
        out.insert(format!("{bank}.weight"), Tensor {
            dtype: "U32".into(),
            shape: vec![n, rows, half / 4],
            bytes: experts.iter().flat_map(|(_, w, ..)| w.clone()).collect(),
        });
        out.insert(format!("{bank}.scales"), Tensor {
            dtype: "U8".into(),
            shape: vec![n, rows, half * 2 / 32],
            bytes: experts.iter().flat_map(|(_, _, s, _)| s.clone()).collect(),
        });
    }
    out
}

/// Every file of a directory tree with its bytes, for byte-identical comparisons.
fn tree(root: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        for entry in fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            let kind = entry.file_type().unwrap();
            assert!(!kind.is_symlink(), "{} is a symbolic link", entry.path().display());
            if kind.is_dir() {
                walk(root, &entry.path(), out);
            } else {
                let relative = entry.path().strip_prefix(root).unwrap().to_string_lossy().into_owned();
                out.insert(relative, fs::read(entry.path()).unwrap());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, root, &mut out);
    out
}

/// Check a converted checkpoint against the source it came from.
fn check_output(source: &Path, out: &Path, digest_cache: &Path) {
    let files = tree(out);
    assert!(files.keys().all(|name| !name.ends_with(".part") && !name.contains(".vf-quantize")), "{:?}", files.keys());
    let mut main = BTreeMap::new();
    for name in files.keys().filter(|name| name.ends_with(".safetensors") && !name.starts_with("engram/")) {
        for (tensor, value) in read_safetensors(&out.join(name)) {
            assert!(main.insert(tensor.clone(), value).is_none(), "duplicate {tensor}");
        }
    }
    let expected = expected_main(source);
    assert_eq!(main.keys().collect::<Vec<_>>(), expected.keys().collect::<Vec<_>>());
    for (name, want) in &expected {
        let got = &main[name];
        assert_eq!((&got.dtype, &got.shape), (&want.dtype, &want.shape), "{name}");
        assert!(got.bytes == want.bytes, "{name} differs");
    }
    // Engram shards move unchanged.
    for index in [9, 10] {
        assert_eq!(files[&format!("engram/{}", shard_name(index))], fs::read(source.join(shard_name(index))).unwrap());
    }
    for extra in ["tokenizer.json", "tokenizer_config.json", "encoding/README.md", "LICENSE"] {
        assert_eq!(files[extra], fs::read(source.join(extra)).unwrap(), "{extra}");
    }
    let config: Value = serde_json::from_slice(&files["config.json"]).unwrap();
    assert!(config.get("quantization_config").is_none());
    assert_eq!(config["quantization"]["language_model.layers.0.ffn.experts.w1"]["mode"], "mxfp4");
    assert_eq!(config["quantization"]["language_model.layers.0.attn.wq_a"]["mode"], "mxfp8");
    for include_mtp in [true, false] {
        DeepSeek41Manifest::inspect(out, include_mtp).unwrap();
    }
    // The digest cache holds the payload SHA-256 of every main shard, keyed by the file.
    let sidecar = fs::read_to_string(digest_cache.join(".vf-weight-digests-v1")).unwrap();
    for name in files.keys().filter(|name| name.ends_with(".safetensors") && !name.starts_with("engram/")) {
        let bytes = &files[name];
        let start = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let meta = fs::metadata(out.join(name)).unwrap();
        use std::os::unix::fs::MetadataExt;
        let line = sidecar
            .lines()
            .find(|line| line.starts_with(&format!("{:x} {:x} ", meta.dev(), meta.ino())))
            .unwrap_or_else(|| panic!("no digest for {name}"));
        let fields: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(fields[7], format!("{start:x}"), "{name}");
        assert_eq!(fields[8], format!("{:x}", bytes.len()), "{name}");
        assert_eq!(fields[9], hex_sha256(&sha256_bytes(&bytes[start..])), "{name}");
    }
}

fn local_options(source: &Path, out: &Path, cache: &Path) -> Options {
    let mut options = Options::new(Source::Model(source.into()), Target::Out(out.into()));
    options.digest_cache = Some(cache.into());
    options
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for (name, bytes) in tree(from) {
        let path = to.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }
}

#[test]
fn local_repack_is_bit_exact_and_passes_the_loader_check() {
    let dir = TempDir::new("local");
    let source = dir.0.join("src");
    fs::create_dir_all(&source).unwrap();
    official_checkpoint(&source);
    let before = tree(&source);
    let out = dir.0.join("out");
    let cache = dir.0.join("cache");
    let report = quantize::run(&local_options(&source, &out, &cache), &mut std::io::sink()).unwrap();
    // Shard 1 is vision only, 2 to 6 mix vision and text, 7 and 8 are text, and 9 and 10
    // add an Engram step: 1 + 5 x 2 + 2 + 2 x 2 steps.
    assert_eq!((report.steps_run, report.steps_skipped), (17, 0));
    check_output(&source, &out, &cache);
    assert_eq!(tree(&source), before, "a run without --in-place keeps the source");
    assert!(!dir.0.join("out.vf-quantize.work").exists());
    for (name, (size, sha)) in &report.files {
        let bytes = fs::read(out.join(name)).unwrap();
        assert_eq!(bytes.len() as u64, *size, "{name}");
        // A cloned local Engram shard is not read, so its digest is unknown.
        assert_eq!(sha.is_none(), name.starts_with("engram/"), "{name}");
        if let Some(sha) = sha {
            assert_eq!(sha256_bytes(&bytes), *sha, "{name}");
        }
    }
}

/// Every place a run can stop, by the order they come in an uninterrupted run.
fn stop_points(options: &Options) -> Vec<String> {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = seen.clone();
    let dir = TempDir::new("points");
    let mut options = options.clone();
    options.target = Target::Out(dir.0.join("out"));
    options.stop = Stop::at(move |point| {
        record.lock().unwrap().push(format!("{point:?}"));
        false
    });
    quantize::run(&options, &mut std::io::sink()).unwrap();
    // One fetch point per multi-chunk shard keeps the run count small: its second chunk.
    let points = seen.lock().unwrap().clone();
    let second = format!("bytes: {} }}", 2 * CHUNK);
    points.into_iter().filter(|point| !point.starts_with("Fetched") || point.ends_with(&second)).collect()
}

/// Stop the run at each point in turn, resume, and compare with an uninterrupted run.
fn interrupted_runs_resume_to_the_same_bytes(options: &Options, reference: &BTreeMap<String, Vec<u8>>, out: &Path, wanted: &[&str]) {
    let points = stop_points(options);
    for prefix in wanted {
        assert!(points.iter().any(|point| point.starts_with(prefix)), "no {prefix} point in {points:?}");
    }
    for point in &points {
        let mut first = options.clone();
        let target = point.clone();
        first.stop = Stop::at(move |at| format!("{at:?}") == target);
        let error = quantize::run(&first, &mut std::io::sink()).unwrap_err();
        assert!(error.starts_with("stopped at"), "{error}");
        let report = quantize::run(options, &mut std::io::sink()).unwrap();
        assert!(report.steps_skipped > 0 || point.starts_with("Fetched"), "{point}: nothing resumed");
        assert_eq!(&tree(out), reference, "resumed after {point}");
        fs::remove_dir_all(out).unwrap();
    }
}

#[test]
fn local_runs_resume_after_every_interruption() {
    let dir = TempDir::new("resume");
    let source = dir.0.join("src");
    fs::create_dir_all(&source).unwrap();
    official_checkpoint(&source);
    let cache = dir.0.join("cache");
    let reference_dir = dir.0.join("reference");
    quantize::run(&local_options(&source, &reference_dir, &cache), &mut std::io::sink()).unwrap();
    let reference = tree(&reference_dir);
    let out = dir.0.join("out");
    interrupted_runs_resume_to_the_same_bytes(
        &local_options(&source, &out, &cache),
        &reference,
        &out,
        &["Committed", "Finalizing"],
    );
}

#[test]
fn in_place_deletes_a_source_shard_only_after_its_last_reader_commits() {
    let dir = TempDir::new("inplace");
    let pristine = dir.0.join("pristine");
    fs::create_dir_all(&pristine).unwrap();
    official_checkpoint(&pristine);
    let cache = dir.0.join("cache");
    let reference_dir = dir.0.join("reference");
    quantize::run(&local_options(&pristine, &reference_dir, &cache), &mut std::io::sink()).unwrap();
    let reference = tree(&reference_dir);

    let model = dir.0.join("model");
    let in_place = |stop: Stop| {
        let mut options = Options::new(Source::Model(model.clone()), Target::InPlace);
        options.digest_cache = Some(cache.clone());
        options.stop = stop;
        options
    };
    // Layer shard 3 also holds vision block 0: its vision step commits first.
    copy_dir(&pristine, &model);
    let mixed = shard_name(3);
    let error = quantize::run(
        &in_place(Stop::at(move |point| *point == Point::Committed { output: "vision-model-00003-of-00010.safetensors" })),
        &mut std::io::sink(),
    )
    .unwrap_err();
    assert!(error.starts_with("stopped at"));
    assert!(model.join(&mixed).exists(), "the text step still reads the mixed shard");
    assert!(!model.join(shard_name(1)).exists(), "the vision-only shard has no reader left");
    assert!(!model.join(shard_name(2)).exists());
    // Stop right after the text step commits, before the release is journaled.
    let error = quantize::run(
        &in_place(Stop::at(|point| *point == Point::Committed { output: "model-00003-of-00010.safetensors" })),
        &mut std::io::sink(),
    )
    .unwrap_err();
    assert!(error.starts_with("stopped at"));
    assert!(model.join(&mixed).exists(), "a shard stays until its release is journaled");
    // The Engram shard is read by the text step, then moved by the Engram step.
    let error = quantize::run(
        &in_place(Stop::at(|point| *point == Point::Committed { output: "model-00009-of-00010.safetensors" })),
        &mut std::io::sink(),
    )
    .unwrap_err();
    assert!(error.starts_with("stopped at"));
    assert!(!model.join(&mixed).exists());
    assert!(model.join(shard_name(9)).exists(), "the Engram step still moves shard 9");
    // A resumed in-place run cannot start over: some source shards are gone.
    let mut fresh = in_place(Stop::default());
    fresh.fresh = true;
    assert!(quantize::run(&fresh, &mut std::io::sink()).unwrap_err().contains("only resume"));
    let report = quantize::run(&in_place(Stop::default()), &mut std::io::sink()).unwrap();
    assert!(report.steps_skipped > 0);
    assert_eq!(tree(&model), reference);
    check_output(&pristine, &model, &cache);

    // Stopped at every point in turn, an in-place run still ends with the same bytes.
    for point in stop_points(&in_place(Stop::default()).clone_with_source(&pristine)) {
        let _ = fs::remove_dir_all(&model);
        copy_dir(&pristine, &model);
        let target = point.clone();
        let error = quantize::run(&in_place(Stop::at(move |at| format!("{at:?}") == target)), &mut std::io::sink()).unwrap_err();
        assert!(error.starts_with("stopped at"), "{error}");
        quantize::run(&in_place(Stop::default()), &mut std::io::sink()).unwrap();
        assert_eq!(tree(&model), reference, "in place, resumed after {point}");
    }
}

trait WithSource {
    fn clone_with_source(&self, source: &Path) -> Options;
}

impl WithSource for Options {
    /// The same options against a copy of `source` converted to a separate directory.
    fn clone_with_source(&self, source: &Path) -> Options {
        let mut options = self.clone();
        options.source = Source::Model(source.into());
        options
    }
}

#[test]
fn dry_run_fresh_and_plan_changes() {
    let dir = TempDir::new("plan");
    let source = dir.0.join("src");
    fs::create_dir_all(&source).unwrap();
    official_checkpoint(&source);
    let cache = dir.0.join("cache");
    let out = dir.0.join("out");
    let work = dir.0.join("out.vf-quantize.work");

    let mut dry = local_options(&source, &out, &cache);
    dry.dry_run = true;
    let mut log = Vec::new();
    quantize::run(&dry, &mut log).unwrap();
    let log = String::from_utf8(log).unwrap();
    assert!(log.contains("17. engram/model-00010-of-00010.safetensors <- model-00010-of-00010.safetensors [engram (clone)"), "{log}");
    assert!(log.contains("peak extra disk"), "{log}");
    assert!(!out.exists() && !work.exists(), "a dry run writes nothing");

    // An interrupted run, then the same target with another plan.
    let mut first = local_options(&source, &out, &cache);
    first.stop = Stop::at(|point| matches!(point, Point::Committed { output } if output.starts_with("model-00004")));
    quantize::run(&first, &mut std::io::sink()).unwrap_err();
    let mut other = local_options(&source, &out, &cache);
    other.reuse_engram = Some(dir.0.clone());
    let error = quantize::run(&other, &mut std::io::sink()).unwrap_err();
    assert!(error.contains("another plan"), "{error}");
    // The same plan resumes and finishes.
    quantize::run(&local_options(&source, &out, &cache), &mut std::io::sink()).unwrap();
    fs::remove_dir_all(&out).unwrap();

    // A source shard that changed size since the run started is refused.
    quantize::run(&first, &mut std::io::sink()).unwrap_err();
    let mut grown = fs::read(source.join(shard_name(6))).unwrap();
    grown.extend([0; 8]);
    let original = fs::read(source.join(shard_name(6))).unwrap();
    fs::write(source.join(shard_name(6)), &grown).unwrap();
    let error = quantize::run(&local_options(&source, &out, &cache), &mut std::io::sink()).unwrap_err();
    assert!(error.contains("changed since the run started"), "{error}");
    fs::write(source.join(shard_name(6)), original).unwrap();

    // --fresh discards the unfinished run and starts over.
    let mut fresh = local_options(&source, &out, &cache);
    fresh.fresh = true;
    let report = quantize::run(&fresh, &mut std::io::sink()).unwrap();
    assert_eq!((report.steps_run, report.steps_skipped), (17, 0));
    check_output(&source, &out, &cache);
    // The target now exists.
    assert!(quantize::run(&local_options(&source, &out, &cache), &mut std::io::sink()).unwrap_err().contains("already exists"));
}

#[test]
fn command_line_checks() {
    let parse = |args: &[&str]| quantize::parse_args(args.iter().map(Into::into), |_| None);
    let options = |args: &[&str]| match parse(args) {
        Ok(Command::Run(options)) => *options,
        Ok(Command::Help) => panic!("help"),
        Err(error) => panic!("{error}"),
    };
    let error = |args: &[&str]| match parse(args) {
        Err(error) => error,
        Ok(_) => panic!("{args:?} parsed"),
    };
    let repo = options(&["--repo", "deepseek-ai/DeepSeek-V4.1-Flash-1214@8108c1f4", "--out", "x"]);
    assert_eq!(repo.source, Source::Repo { repo: "deepseek-ai/DeepSeek-V4.1-Flash-1214".into(), revision: "8108c1f4".into() });
    assert_eq!(options(&["--repo", "a/b", "--out", "x"]).source, Source::Repo { repo: "a/b".into(), revision: "main".into() });
    assert_eq!(options(&["--model", "m", "--in-place"]).target, Target::InPlace);
    assert!(error(&["--model", "m", "--repo", "a/b", "--out", "x"]).contains("exactly one of --model or --repo"));
    assert!(error(&["--model", "m"]).contains("exactly one of --out or --in-place"));
    assert!(error(&["--model", "m", "--out", "x", "--in-place"]).contains("exactly one of --out or --in-place"));
    assert!(error(&["--repo", "a/b", "--in-place"]).contains("only with --model"));
    assert!(error(&["--repo", "a", "--out", "x"]).contains("OWNER/NAME"));
    for calibrated in [&["--bpw", "3.0"][..], &["--calib", "c.jsonl"], &["--calib-tokens", "1000"], &["--verify"]] {
        let mut args = vec!["--model", "m", "--out", "x"];
        args.extend_from_slice(calibrated);
        assert!(error(&args).contains("needs --recipe oqe"), "{calibrated:?}");
    }
    assert!(error(&["--model", "m", "--out", "x", "--recipe", "oqe"]).contains("needs --calib"));
    let oqe = options(&["--model", "m", "--out", "x", "--recipe", "oqe", "--calib", "c.jsonl", "--bpw", "2.5", "--verify"]);
    assert_eq!(
        (oqe.calibration.recipe, oqe.calibration.bpw, oqe.calibration.calib_tokens, oqe.calibration.verify),
        (Recipe::Oqe, 2.5, 1 << 20, true)
    );
    assert_eq!(options(&["--model", "m", "--out", "x", "--recipe", "lossless"]).calibration.recipe, Recipe::Lossless);
    assert!(error(&["--model", "m", "--out", "x", "--recipe", "q4"]).contains("lossless, oqe or oqh"));
    assert_eq!(
        options(&["--model", "m", "--out", "x", "--recipe", "oqh", "--calib", "c.jsonl"]).calibration.recipe,
        Recipe::Oqh
    );
    assert!(error(&["--model", "m", "--out", "x", "--recipe", "oqh"]).contains("--recipe oqh needs --calib"));
    let with_env = quantize::parse_args(
        ["--repo", "a/b", "--out", "x"].map(Into::into),
        |name| (name == "HF_ENDPOINT").then(|| "http://mirror.example".to_owned()).or_else(|| (name == "HF_TOKEN").then(|| "hf_fictional".to_owned())),
    );
    let Ok(Command::Run(with_env)) = with_env else { panic!() };
    assert_eq!((with_env.endpoint.as_str(), with_env.token.as_deref()), ("http://mirror.example", Some("hf_fictional")));
    assert!(matches!(parse(&["--help"]), Ok(Command::Help)));
}

// ---------------------------------------------------------------------------------------
// An in-process Hugging Face endpoint: revision API, resolve redirects to signed URLs that
// expire, single-range responses and one shard served with wrong bytes on request.

const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

#[derive(Default)]
struct HubState {
    files: BTreeMap<String, Vec<u8>>,
    signature: u64,
    uses: u64,
    /// Range responses a signed URL serves before it expires.
    expire_after: u64,
    resolves: usize,
    ranges: Vec<(String, u64)>,
    corrupt: BTreeSet<String>,
    /// What the next range responses do instead of serving bytes.
    failures: std::collections::VecDeque<Failure>,
    /// The `Authorization` header of each request, by route: `api`, `resolve` or `cdn`.
    auth: Vec<(&'static str, Option<String>)>,
    /// Extra file names the revision API lists.
    extra_siblings: Vec<String>,
    /// `http://host:port` of the CDN listener, which differs from the endpoint.
    cdn: String,
}

#[derive(Clone, Copy, Debug)]
enum Failure {
    Status(&'static str),
    /// Close the connection without a response.
    Drop,
}

struct Hub {
    endpoint: String,
    state: Arc<Mutex<HubState>>,
}

fn listen(state: &Arc<Mutex<HubState>>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let shared = state.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { break };
            let state = shared.clone();
            std::thread::spawn(move || handle(stream, &state));
        }
    });
    address
}

impl Hub {
    fn serve(source: &Path, expire_after: u64) -> Self {
        let mut state = HubState { expire_after, ..HubState::default() };
        state.files = tree(source);
        let state = Arc::new(Mutex::new(state));
        let endpoint = listen(&state);
        let cdn = listen(&state);
        state.lock().unwrap().cdn = cdn;
        Self { endpoint, state }
    }
}

fn respond(mut stream: TcpStream, status: &str, headers: &[(&str, String)], body: &[u8]) {
    let mut head = format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n", body.len());
    for (name, value) in headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("\r\n");
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
}

fn handle(stream: TcpStream, state: &Mutex<HubState>) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    if reader.read_line(&mut line).is_err() {
        return;
    }
    let path = line.split_whitespace().nth(1).unwrap_or("").to_owned();
    let mut range = None;
    let mut auth = None;
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header).is_err() || header.trim().is_empty() {
            break;
        }
        if let Some(value) = header.to_ascii_lowercase().strip_prefix("range: bytes=") {
            let (start, end) = value.trim().split_once('-').unwrap();
            range = Some((start.parse::<u64>().unwrap(), end.parse::<u64>().unwrap()));
        }
        if header.to_ascii_lowercase().starts_with("authorization:") {
            auth = Some(header.split_once(':').unwrap().1.trim().to_owned());
        }
    }
    let mut state = state.lock().unwrap();
    let route = if path.starts_with("/api/") {
        "api"
    } else if path.starts_with("/cdn/") {
        "cdn"
    } else {
        "resolve"
    };
    state.auth.push((route, auth));
    if let Some(rest) = path.strip_prefix("/api/models/fictional/mini-v41/revision/") {
        let revision = rest.split('?').next().unwrap();
        if !matches!(revision, "main" | COMMIT) {
            return respond(stream, "404 Not Found", &[], b"");
        }
        let mut siblings: Vec<Value> = state
            .files
            .iter()
            .map(|(name, bytes)| {
                let mut sibling = json!({"rfilename": name, "size": bytes.len()});
                if name.ends_with(".safetensors") {
                    sibling["lfs"] = json!({"sha256": hex_sha256(&sha256_bytes(bytes)), "size": bytes.len()});
                }
                sibling
            })
            .collect();
        siblings.extend(state.extra_siblings.iter().map(|name| json!({"rfilename": name, "size": 4})));
        let body = json!({"sha": COMMIT, "siblings": siblings}).to_string();
        return respond(stream, "200 OK", &[("Content-Type", "application/json".into())], body.as_bytes());
    }
    if let Some(file) = path.strip_prefix(&format!("/fictional/mini-v41/resolve/{COMMIT}/")) {
        let Some(bytes) = state.files.get(file).cloned() else {
            return respond(stream, "404 Not Found", &[], b"");
        };
        if !file.ends_with(".safetensors") {
            return respond(stream, "200 OK", &[], &bytes);
        }
        state.resolves += 1;
        state.signature += 1;
        state.uses = 0;
        let location = format!("{}/cdn/{file}?signature={}", state.cdn, state.signature);
        return respond(stream, "302 Found", &[("Location", location), ("x-linked-size", bytes.len().to_string())], b"");
    }
    if let Some(rest) = path.strip_prefix("/cdn/") {
        let (file, query) = rest.split_once('?').unwrap();
        let signature: u64 = query.strip_prefix("signature=").unwrap().parse().unwrap();
        if signature != state.signature || state.uses >= state.expire_after {
            return respond(stream, "403 Forbidden", &[], b"expired");
        }
        if range.is_some_and(|(start, _)| start > 8) {
            match state.failures.pop_front() {
                Some(Failure::Status(status)) => return respond(stream, status, &[], b"busy"),
                Some(Failure::Drop) => return,
                None => {}
            }
        }
        state.uses += 1;
        let mut bytes = state.files[file].clone();
        if state.corrupt.contains(file) {
            let middle = bytes.len() / 2;
            bytes[middle] ^= 0xff;
        }
        let Some((start, end)) = range else {
            return respond(stream, "200 OK", &[], &bytes);
        };
        state.ranges.push((file.to_owned(), start));
        let end = end.min(bytes.len() as u64 - 1);
        let body = bytes[start as usize..=end as usize].to_vec();
        let content_range = format!("bytes {start}-{end}/{}", bytes.len());
        return respond(stream, "206 Partial Content", &[("Content-Range", content_range)], &body);
    }
    respond(stream, "404 Not Found", &[], b"")
}

fn hub_options(hub: &Hub, out: &Path, cache: &Path) -> Options {
    let mut options = Options::new(
        Source::Repo { repo: "fictional/mini-v41".into(), revision: "main".into() },
        Target::Out(out.into()),
    );
    options.endpoint = hub.endpoint.clone();
    options.token = Some("hf_fictional".into());
    options.chunk_bytes = CHUNK;
    options.retry_delay = std::time::Duration::ZERO;
    options.digest_cache = Some(cache.into());
    options
}

#[test]
fn hugging_face_fetch_pins_the_commit_resumes_ranges_and_checks_lfs_digests() {
    let dir = TempDir::new("hub");
    let source = dir.0.join("src");
    fs::create_dir_all(&source).unwrap();
    official_checkpoint(&source);
    let cache = dir.0.join("cache");
    let reference_dir = dir.0.join("reference");
    quantize::run(&local_options(&source, &reference_dir, &cache), &mut std::io::sink()).unwrap();
    let reference = tree(&reference_dir);

    // Signed URLs expire after three range responses, so every large shard re-resolves.
    let hub = Hub::serve(&source, 3);
    let out = dir.0.join("out");
    let report = quantize::run(&hub_options(&hub, &out, &cache), &mut std::io::sink()).unwrap();
    assert_eq!(report.steps_run, 17);
    assert_eq!(tree(&out), reference);
    check_output(&source, &out, &cache);
    {
        let state = hub.state.lock().unwrap();
        let shards = (1..=SHARDS).count();
        assert!(state.resolves > 2 * shards, "expired signatures were resolved again: {}", state.resolves);
        let starts: BTreeSet<u64> = state.ranges.iter().filter(|(file, _)| file == &shard_name(10)).map(|(_, start)| *start).collect();
        assert!(starts.len() > 2, "the Engram shard came in several ranges");
    }
    // The Engram payload digest came from the fetch.
    let sidecar = fs::read_to_string(cache.join(".vf-weight-digests-v1")).unwrap();
    let engram = fs::read(out.join("engram").join(shard_name(10))).unwrap();
    let start = 8 + u64::from_le_bytes(engram[..8].try_into().unwrap()) as usize;
    assert!(sidecar.contains(&hex_sha256(&sha256_bytes(&engram[start..]))));
    fs::remove_dir_all(&out).unwrap();

    // Interrupted mid-fetch and at every commit, a fetched run resumes to the same bytes and
    // continues a partial shard from where it stopped.
    hub.state.lock().unwrap().ranges.clear();
    let options = hub_options(&hub, &out, &cache);
    let error = quantize::run(
        &{
            let mut first = options.clone();
            first.stop = Stop::at(|point| matches!(point, Point::Fetched { shard, bytes } if shard.ends_with("00010-of-00010.safetensors") && *bytes == 2 * CHUNK));
            first
        },
        &mut std::io::sink(),
    )
    .unwrap_err();
    assert!(error.starts_with("stopped at"));
    hub.state.lock().unwrap().ranges.clear();
    quantize::run(&options, &mut std::io::sink()).unwrap();
    let resumed: Vec<u64> = hub.state.lock().unwrap().ranges.iter().filter(|(file, _)| file == &shard_name(10)).map(|(_, s)| *s).collect();
    // Only the header is read again from the start. The payload continues after two chunks.
    assert!(resumed.contains(&(2 * CHUNK)) && !resumed.contains(&CHUNK), "{resumed:?}");
    assert_eq!(tree(&out), reference);
    fs::remove_dir_all(&out).unwrap();
    interrupted_runs_resume_to_the_same_bytes(&options, &reference, &out, &["Fetched", "Committed", "Released", "Finalizing"]);

    // A shard whose bytes do not match its LFS SHA-256 stops the run and leaves no file.
    hub.state.lock().unwrap().corrupt.insert(shard_name(5));
    let error = quantize::run(&options, &mut std::io::sink()).unwrap_err();
    assert!(error.contains("does not match its LFS object"), "{error}");
    let work = dir.0.join("out.vf-quantize.work");
    assert!(!work.join(".src").join(shard_name(5)).exists());
    assert!(!work.join(".src").join(format!("{}.part", shard_name(5))).exists());
    hub.state.lock().unwrap().corrupt.clear();
    quantize::run(&options, &mut std::io::sink()).unwrap();
    assert_eq!(tree(&out), reference);
    fs::remove_dir_all(&out).unwrap();

    // Engram shards from --reuse-engram are checked against their LFS digest and not fetched.
    hub.state.lock().unwrap().ranges.clear();
    let reuse = dir.0.join("reuse");
    fs::create_dir_all(&reuse).unwrap();
    for index in [9, 10] {
        fs::copy(source.join(shard_name(index)), reuse.join(shard_name(index))).unwrap();
    }
    let mut reused = options.clone();
    reused.reuse_engram = Some(reuse.clone());
    quantize::run(&reused, &mut std::io::sink()).unwrap();
    assert_eq!(tree(&out), reference);
    let fetched_engram = hub.state.lock().unwrap().ranges.iter().any(|(file, start)| {
        *start > 8 && (file == &shard_name(9) || file == &shard_name(10))
    });
    assert!(!fetched_engram, "only the Engram headers were fetched");
    fs::remove_dir_all(&out).unwrap();
    let mut wrong = fs::read(reuse.join(shard_name(10))).unwrap();
    let middle = wrong.len() / 2;
    wrong[middle] ^= 1;
    fs::write(reuse.join(shard_name(10)), wrong).unwrap();
    let error = quantize::run(&reused, &mut std::io::sink()).unwrap_err();
    assert!(error.contains("does not match"), "{error}");
}

#[test]
fn hugging_face_retries_transient_failures_and_keeps_the_token_on_its_origin() {
    let dir = TempDir::new("hub-net");
    let source = dir.0.join("src");
    fs::create_dir_all(&source).unwrap();
    official_checkpoint(&source);
    let cache = dir.0.join("cache");
    let reference_dir = dir.0.join("reference");
    quantize::run(&local_options(&source, &reference_dir, &cache), &mut std::io::sink()).unwrap();
    let reference = tree(&reference_dir);
    let hub = Hub::serve(&source, 1000);
    let out = dir.0.join("out");
    let options = hub_options(&hub, &out, &cache);

    // A 503 then a dropped connection on one range, and later a 429, are retried and the
    // fetch continues. Three tries per request leave room for two failures.
    hub.state.lock().unwrap().failures = [Failure::Status("503 Service Unavailable"), Failure::Drop].into();
    quantize::run(&options, &mut std::io::sink()).unwrap();
    assert!(hub.state.lock().unwrap().failures.is_empty());
    assert_eq!(tree(&out), reference);
    fs::remove_dir_all(&out).unwrap();
    hub.state.lock().unwrap().failures = [Failure::Status("429 Too Many Requests")].into();
    quantize::run(&options, &mut std::io::sink()).unwrap();
    assert!(hub.state.lock().unwrap().failures.is_empty());
    assert_eq!(tree(&out), reference);
    {
        // The token goes to the API and resolve requests, never to the CDN on another port.
        let state = hub.state.lock().unwrap();
        let bearer = Some("Bearer hf_fictional".to_owned());
        assert!(state.auth.iter().any(|(route, _)| *route == "cdn"));
        for (route, auth) in &state.auth {
            if *route == "cdn" {
                assert_eq!(auth, &None, "the CDN got the token");
            } else {
                assert_eq!(auth, &bearer, "{route}");
            }
        }
    }
    fs::remove_dir_all(&out).unwrap();

    // Three failures in a row stop the run, which then resumes.
    hub.state.lock().unwrap().failures = [Failure::Status("503 Service Unavailable"); 3].into();
    let error = quantize::run(&options, &mut std::io::sink()).unwrap_err();
    assert!(error.contains("503") && error.contains("after 3 tries"), "{error}");
    quantize::run(&options, &mut std::io::sink()).unwrap();
    assert_eq!(tree(&out), reference);
    fs::remove_dir_all(&out).unwrap();

    // A repository that lists a file outside the checkpoint is refused before any write.
    for name in ["../escape.txt", "/etc/escape.txt", "docs/../../escape.txt"] {
        hub.state.lock().unwrap().extra_siblings = vec![name.into()];
        let error = quantize::run(&options, &mut std::io::sink()).unwrap_err();
        assert!(error.contains("outside the checkpoint"), "{name}: {error}");
        assert!(!out.exists() && !dir.0.join("out.vf-quantize.work").exists(), "{name}");
    }
}

#[test]
fn in_place_refuses_other_checkpoints_and_recovers_a_half_swapped_target() {
    let dir = TempDir::new("guard");
    let cache = dir.0.join("cache");
    let in_place = |model: &Path, stop: Stop| {
        let mut options = Options::new(Source::Model(model.into()), Target::InPlace);
        options.digest_cache = Some(cache.clone());
        options.stop = stop;
        options
    };

    // Another model family and an already converted checkpoint stay untouched.
    let pristine = dir.0.join("pristine");
    fs::create_dir_all(&pristine).unwrap();
    official_checkpoint(&pristine);
    let other = dir.0.join("other");
    copy_dir(&pristine, &other);
    let mut config: Value = serde_json::from_slice(&fs::read(other.join("config.json")).unwrap()).unwrap();
    config["model_type"] = json!("qwen3_5");
    config["text_config"]["model_type"] = json!("qwen3_5_text");
    fs::write(other.join("config.json"), config.to_string()).unwrap();
    let converted = dir.0.join("converted");
    quantize::run(&local_options(&pristine, &converted, &cache), &mut std::io::sink()).unwrap();
    // A converted checkpoint whose config lost its layout entry still has no FP8 weights.
    let stripped = dir.0.join("stripped");
    copy_dir(&converted, &stripped);
    let mut config: Value = serde_json::from_slice(&fs::read(stripped.join("config.json")).unwrap()).unwrap();
    config.as_object_mut().unwrap().remove("quantization");
    fs::write(stripped.join("config.json"), config.to_string()).unwrap();
    for (model, wanted) in [
        (&other, "not describe a DeepSeek-V4.1"),
        (&converted, "already converted"),
        (&stripped, "no official FP8 or FP4"),
    ] {
        let before = tree(model);
        for dry_run in [false, true] {
            let mut options = in_place(model, Stop::default());
            options.dry_run = dry_run;
            let error = quantize::run(&options, &mut std::io::sink()).unwrap_err();
            assert!(error.contains(wanted), "{}: {error}", model.display());
        }
        assert_eq!(tree(model), before, "{} changed", model.display());
        assert!(!journal_dir(model).exists());
    }

    // A crash between the two renames of the swap leaves no target. The rerun finishes it.
    let model = dir.0.join("model");
    copy_dir(&pristine, &model);
    let error = quantize::run(&in_place(&model, Stop::at(|point| *point == Point::Swapping)), &mut std::io::sink()).unwrap_err();
    assert!(error.starts_with("stopped at"), "{error}");
    assert!(!model.exists());
    let mut fresh = in_place(&model, Stop::default());
    fresh.fresh = true;
    assert!(quantize::run(&fresh, &mut std::io::sink()).unwrap_err().contains("only resume"));
    quantize::run(&in_place(&model, Stop::default()), &mut std::io::sink()).unwrap();
    assert_eq!(tree(&model), tree(&converted));
    assert!(!journal_dir(&model).exists());
}

#[test]
fn cross_mode_fresh_preserves_in_place_recovery_and_checks_dirty_state() {
    let dir = TempDir::new("cross-mode");
    let pristine = dir.0.join("pristine");
    fs::create_dir_all(&pristine).unwrap();
    official_checkpoint(&pristine);
    let cache = dir.0.join("cache");
    let reference_dir = dir.0.join("reference");
    quantize::run(&local_options(&pristine, &reference_dir, &cache), &mut std::io::sink()).unwrap();
    let reference = tree(&reference_dir);

    let model = dir.0.join("model");
    let other_source = dir.0.join("other-source");
    copy_dir(&pristine, &model);
    copy_dir(&pristine, &other_source);

    // 1. Stop an in-place run after source shards have been released.
    let mut in_place = Options::new(Source::Model(model.clone()), Target::InPlace);
    in_place.digest_cache = Some(cache.clone());
    in_place.stop = Stop::at(|point| *point == Point::Committed { output: "model-00004-of-00010.safetensors" });
    assert!(quantize::run(&in_place, &mut std::io::sink()).unwrap_err().starts_with("stopped at"));
    assert!(!model.join(shard_name(1)).exists(), "source shard 1 was already released");
    let work = journal_dir(&model);
    assert!(work.join("journal.json").exists());

    // A cross-mode `--out <model> --fresh` from another source must be refused without
    // deleting the staged recovery copy in `work/out` or `work/journal.json`.
    let mut cross_fresh = local_options(&other_source, &model, &cache);
    cross_fresh.fresh = true;
    let err = quantize::run(&cross_fresh, &mut std::io::sink()).unwrap_err();
    assert!(err.contains("in-place") && err.contains("--out --fresh"), "{err}");
    assert!(work.join("journal.json").exists(), "journal must remain intact");
    assert!(work.join("out").join("model-00004-of-00010.safetensors").exists(), "recovery copy must remain intact");

    // Corrupting a committed output in `work/out` must be caught on resume.
    let committed = work.join("out").join("model-00004-of-00010.safetensors");
    let original_committed = fs::read(&committed).unwrap();
    let mut tampered = original_committed.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 0xff;
    fs::write(&committed, &tampered).unwrap();
    in_place.stop = Stop::default();
    let err = quantize::run(&in_place, &mut std::io::sink()).unwrap_err();
    assert!(err.contains("digest does not match"), "{err}");
    fs::write(&committed, &original_committed).unwrap();

    // Resuming the in-place run finishes cleanly and matches the reference output.
    quantize::run(&in_place, &mut std::io::sink()).unwrap();
    assert_eq!(tree(&model), reference);
    assert!(!work.exists());

    // 2. Stop an in-place run during Swapping (after `model` moved to `work/old`).
    fs::remove_dir_all(&model).unwrap();
    copy_dir(&pristine, &model);
    in_place.stop = Stop::at(|point| *point == Point::Swapping);
    assert!(quantize::run(&in_place, &mut std::io::sink()).unwrap_err().starts_with("stopped at"));
    assert!(!model.exists());
    assert!(work.join("old").exists());

    // Both `--out --fresh` and `--out` against the swapping target must be refused.
    let err = quantize::run(&cross_fresh, &mut std::io::sink()).unwrap_err();
    assert!(err.contains("in-place") && err.contains("--out --fresh"), "{err}");
    let cross_resume = local_options(&other_source, &model, &cache);
    let err = quantize::run(&cross_resume, &mut std::io::sink()).unwrap_err();
    assert!(err.contains("--in-place"), "{err}");

    // Resuming in-place completes the swap.
    in_place.stop = Stop::default();
    quantize::run(&in_place, &mut std::io::sink()).unwrap();
    assert_eq!(tree(&model), reference);
    assert!(!work.exists());

    // 3. Legacy v1 journal without `target_mode`/`target_path`/`config_sha256` still
    // protects in-place recovery against `--out --fresh` and resumes cleanly.
    fs::remove_dir_all(&model).unwrap();
    copy_dir(&pristine, &model);
    in_place.stop = Stop::at(|point| *point == Point::Committed { output: "model-00004-of-00010.safetensors" });
    assert!(quantize::run(&in_place, &mut std::io::sink()).unwrap_err().starts_with("stopped at"));
    let journal_path = work.join("journal.json");
    let mut legacy: Value = serde_json::from_slice(&fs::read(&journal_path).unwrap()).unwrap();
    let obj = legacy.as_object_mut().unwrap();
    obj.remove("target_mode");
    obj.remove("target_path");
    obj.remove("config_sha256");
    assert!(!obj["released"].as_array().unwrap().is_empty());
    fs::write(&journal_path, serde_json::to_vec_pretty(&legacy).unwrap()).unwrap();

    let err = quantize::run(&cross_fresh, &mut std::io::sink()).unwrap_err();
    assert!(err.contains("in-place") && err.contains("--out --fresh"), "{err}");
    in_place.stop = Stop::default();
    quantize::run(&in_place, &mut std::io::sink()).unwrap();
    assert_eq!(tree(&model), reference);
    assert!(!work.exists());
}

#[test]
fn hf_resume_self_heals_corrupt_staged_and_partial_files() {
    let dir = TempDir::new("hf-heal");
    let source = dir.0.join("src");
    fs::create_dir_all(&source).unwrap();
    official_checkpoint(&source);
    let cache = dir.0.join("cache");
    let reference_dir = dir.0.join("reference");
    quantize::run(&local_options(&source, &reference_dir, &cache), &mut std::io::sink()).unwrap();
    let reference = tree(&reference_dir);
    let hub = Hub::serve(&source, 1000);
    let out = dir.0.join("out");
    let work = journal_dir(&out);
    let options = hub_options(&hub, &out, &cache);

    // 1. Corrupt a staged shard in `.src/` (wrong bytes) and ensure resume self-heals.
    let mut stop_mid = options.clone();
    stop_mid.stop = Stop::at(|point| matches!(point, Point::Committed { output } if output.starts_with("model-00004")));
    assert!(quantize::run(&stop_mid, &mut std::io::sink()).unwrap_err().starts_with("stopped at"));
    let src_dir = work.join(".src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(src_dir.join(shard_name(5)), b"corrupt staged shard").unwrap();
    // 2. Write an oversized `.part` file for shard 6.
    let shard6_size = fs::metadata(source.join(shard_name(6))).unwrap().len();
    fs::write(src_dir.join(format!("{}.part", shard_name(6))), vec![0xabu8; shard6_size as usize + 64]).unwrap();
    // 3. Write a wrong-header `.part` file for shard 7 (including max u64 length to check no overflow).
    let mut bad_header = u64::MAX.to_le_bytes().to_vec();
    bad_header.resize(4096, 0x55);
    fs::write(src_dir.join(format!("{}.part", shard_name(7))), bad_header).unwrap();

    quantize::run(&options, &mut std::io::sink()).unwrap();
    assert_eq!(tree(&out), reference);
    assert!(!work.exists());
}

#[test]
fn dry_run_reuse_engram_excludes_reused_bytes_and_labels_reuse() {
    let dir = TempDir::new("dry-reuse");
    let source = dir.0.join("src");
    fs::create_dir_all(&source).unwrap();
    official_checkpoint(&source);
    let cache = dir.0.join("cache");
    let out = dir.0.join("out");
    let hub = Hub::serve(&source, 1000);

    let mut plain = hub_options(&hub, &out, &cache);
    plain.dry_run = true;
    let mut plain_log = Vec::new();
    quantize::run(&plain, &mut plain_log).unwrap();
    let plain_log = String::from_utf8(plain_log).unwrap();
    assert!(plain_log.contains("[engram (fetch),"), "{plain_log}");

    let reuse = dir.0.join("reuse");
    fs::create_dir_all(&reuse).unwrap();
    for index in [9, 10] {
        fs::copy(source.join(shard_name(index)), reuse.join(shard_name(index))).unwrap();
    }
    let mut reused = hub_options(&hub, &out, &cache);
    reused.dry_run = true;
    reused.reuse_engram = Some(reuse);
    let mut reused_log = Vec::new();
    quantize::run(&reused, &mut reused_log).unwrap();
    let reused_log = String::from_utf8(reused_log).unwrap();
    assert!(!reused_log.contains("[engram (fetch),"), "reused engram must not be labeled fetch:\n{reused_log}");
    assert!(reused_log.contains("[engram (reuse),"), "reused engram must be labeled reuse:\n{reused_log}");
    assert!(reused_log.contains("reusing "), "fetch summary must mention reused engram bytes:\n{reused_log}");

    let parse_ranges = |log: &str| -> u64 {
        let line = log.lines().find(|line| line.starts_with("fetch: ")).unwrap_or_else(|| panic!("missing fetch line in:\n{log}"));
        let after_in = line.split("in ").nth(1).unwrap();
        after_in.split_whitespace().next().unwrap().parse::<u64>().unwrap()
    };
    let plain_ranges = parse_ranges(&plain_log);
    let reused_ranges = parse_ranges(&reused_log);
    assert!(reused_ranges < plain_ranges, "reused range requests {reused_ranges} should be less than plain {plain_ranges}");
}

fn journal_dir(target: &Path) -> PathBuf {
    let mut name = target.file_name().unwrap().to_os_string();
    name.push(".vf-quantize.work");
    target.with_file_name(name)
}
