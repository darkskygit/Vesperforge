use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use vesperforge::gguf::Checkpoint;

struct Fixture(PathBuf);

impl Fixture {
    fn new(name: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("vesperforge-gguf-{name}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

enum Metadata<'a> {
    Text(&'a str),
    Texts(&'a [String]),
    U32(u32),
    U32s(&'a [u32]),
}

fn u32(out: &mut Vec<u8>, n: u32) {
    out.extend(n.to_le_bytes());
}

fn u64(out: &mut Vec<u8>, n: u64) {
    out.extend(n.to_le_bytes());
}

fn text(out: &mut Vec<u8>, s: &str) {
    u64(out, s.len() as u64);
    out.extend(s.as_bytes());
}

type Tensor<'a> = (&'a str, &'a [u64], u32, &'a [u8]);

fn gguf(path: &Path, version: u32, metadata: &[(&str, Metadata<'_>)], tensors: &[Tensor<'_>]) {
    let mut bytes = b"GGUF".to_vec();
    u32(&mut bytes, version);
    u64(&mut bytes, tensors.len() as u64);
    u64(&mut bytes, metadata.len() as u64);
    for (key, value) in metadata {
        text(&mut bytes, key);
        match value {
            Metadata::Text(s) => {
                u32(&mut bytes, 8);
                text(&mut bytes, s);
            }
            Metadata::Texts(items) => {
                u32(&mut bytes, 9);
                u32(&mut bytes, 8);
                u64(&mut bytes, items.len() as u64);
                for item in *items {
                    text(&mut bytes, item);
                }
            }
            Metadata::U32(n) => {
                u32(&mut bytes, 4);
                u32(&mut bytes, *n);
            }
            Metadata::U32s(items) => {
                u32(&mut bytes, 9);
                u32(&mut bytes, 4);
                u64(&mut bytes, items.len() as u64);
                for item in *items {
                    u32(&mut bytes, *item);
                }
            }
        }
    }
    let mut offset = 0usize;
    for (name, dims, kind, data) in tensors {
        text(&mut bytes, name);
        u32(&mut bytes, dims.len() as u32);
        for dim in *dims {
            u64(&mut bytes, *dim);
        }
        u32(&mut bytes, *kind);
        u64(&mut bytes, offset as u64);
        offset += data.len().next_multiple_of(32);
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    for (_, _, _, data) in tensors {
        bytes.extend_from_slice(data);
        bytes.resize(bytes.len().next_multiple_of(32), 0);
    }
    fs::write(path, bytes).unwrap();
}

fn alphabet() -> Vec<String> {
    let mut spare = 256;
    (0..=255)
        .map(|byte| {
            let code = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
                byte
            } else {
                let code = spare;
                spare += 1;
                code
            };
            char::from_u32(code).unwrap().to_string()
        })
        .collect()
}

fn dry_run(path: &Path) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
        .args([
            "--model",
            path.to_str().unwrap(),
            "--prompt",
            "hello",
            "--dry-run",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn cli_renders_embedded_bpe_and_tiktoken_without_sidecars() {
    let root = Fixture::new("tokenizer");
    let mut vocab = alphabet();
    vocab.extend(["he", "hel", "hell", "hello"].map(str::to_owned));
    let merges = ["h e", "he l", "hel l", "hell o"].map(str::to_owned);
    for (arch, pre, eos, file) in [
        ("glm5-next", "glm5", 260, "glm.gguf"),
        ("qwen4exp", "qwen4", 248_044, "qwen.gguf"),
    ] {
        let mut tokens = vocab.clone();
        while tokens.len() < eos {
            tokens.push(format!("<rank{}>", tokens.len()));
        }
        tokens.push("<eos>".into());
        let size = if pre == "qwen4" {
            248_320
        } else {
            tokens.len()
        };
        while tokens.len() < size {
            tokens.push(format!("<special{}>", tokens.len()));
        }
        let mut kinds = vec![1; tokens.len()];
        kinds[eos..].fill(3);
        let path = root.0.join(file);
        gguf(
            &path,
            3,
            &[
                ("general.architecture", Metadata::Text(arch)),
                ("tokenizer.ggml.model", Metadata::Text("gpt2")),
                ("tokenizer.ggml.pre", Metadata::Text(pre)),
                ("tokenizer.ggml.tokens", Metadata::Texts(&tokens)),
                ("tokenizer.ggml.merges", Metadata::Texts(&merges)),
                ("tokenizer.ggml.token_type", Metadata::U32s(&kinds)),
                ("tokenizer.ggml.eos_token_id", Metadata::U32(eos as u32)),
                (
                    "tokenizer.chat_template",
                    Metadata::Text("{{ messages[0].content }}{{ eos_token }}"),
                ),
            ],
            &[
                ("token_embd.weight", &[256, 1], 12, &[0; 144]),
                ("blk.0.ffn_gate_exps.weight", &[256, 1, 1], 13, &[0; 176]),
                ("output.weight", &[256, 1], 14, &[0; 210]),
                ("blk.0.ffn_up_exps.weight", &[32, 1, 1], 8, &[0; 34]),
                ("output_norm.weight", &[1], 0, &1.0f32.to_le_bytes()),
            ],
        );
        let result = dry_run(&path);
        assert_eq!(result["prompt"], "hello<eos>");
        assert_eq!(result["token_ids"], serde_json::json!([259, eos]));
        assert_eq!(result["eos_token_ids"], serde_json::json!([eos]));
    }
}

#[test]
fn engram_split_gguf_keeps_iq4_nl_block_geometry() {
    let fixture = Fixture::new("engram");
    let first = fixture.0.join("model-00001-of-00002.gguf");
    let second = fixture.0.join("model-00002-of-00002.gguf");
    let first_metadata = [
        ("general.architecture", Metadata::Text("qwen4exp")),
        ("split.count", Metadata::U32(2)),
        ("split.no", Metadata::U32(0)),
        ("split.tensors.count", Metadata::U32(1)),
        ("qwen4exp.ple.layers", Metadata::U32s(&[1])),
    ];
    let second_metadata = [
        ("split.count", Metadata::U32(2)),
        ("split.no", Metadata::U32(1)),
    ];
    let weights: Vec<u8> = (0..256 * 72).map(|i| (i % 251) as u8).collect();
    gguf(&first, 3, &first_metadata, &[]);
    gguf(&second, 3, &second_metadata, &[
        ("per_layer_token_embd.weight", &[128, 256], 20, &weights),
    ]);
    let checkpoint = Checkpoint::open(&second).unwrap();
    assert_eq!(checkpoint.resident_bytes(), weights.len() as u64);
    // The parser measures raw 18-byte blocks and rejects missing tail data.
    let len = fs::metadata(&second).unwrap().len();
    fs::OpenOptions::new().write(true).open(&second).unwrap().set_len(len - 1).unwrap();
    assert!(Checkpoint::open(&first).err().unwrap().to_string().contains("truncated GGUF tensor"));
}

#[test]
fn validates_v2_shard_set_and_truncated_tensor_range() {
    let root = Fixture::new("shards");
    let paths = [
        root.0.join("sample-00001-of-00002.gguf"),
        root.0.join("sample-00002-of-00002.gguf"),
    ];
    for (shard, path) in paths.iter().enumerate() {
        gguf(
            path,
            2,
            &[
                ("general.architecture", Metadata::Text("qwen35")),
                ("split.no", Metadata::U32(shard as u32)),
                ("split.count", Metadata::U32(2)),
                ("split.tensors.count", Metadata::U32(2)),
            ],
            &[(
                if shard == 0 {
                    "token_embd.weight"
                } else {
                    "output.weight"
                },
                &[256, 1],
                12,
                &[0; 144],
            )],
        );
    }
    assert_eq!(
        Checkpoint::open(&paths[1]).unwrap().architecture(),
        "qwen35"
    );
    let file = fs::OpenOptions::new().write(true).open(&paths[0]).unwrap();
    file.set_len(file.metadata().unwrap().len() - 32).unwrap();
    let error = Checkpoint::open(&paths[1]).err().unwrap();
    assert!(
        error.to_string().contains("truncated GGUF tensor"),
        "{error}"
    );
}

#[test]
fn glm_split_probe_detects_nextn_and_counts_all_files() {
    let root = Fixture::new("policy");
    let paths = [
        root.0.join("sample-00001-of-00002.gguf"),
        root.0.join("sample-00002-of-00002.gguf"),
    ];
    for (shard, path) in paths.iter().enumerate() {
        let name = if shard == 0 {
            "token_embd.weight"
        } else {
            "blk.45.nextn.eh_proj.weight"
        };
        gguf(
            path,
            3,
            &[
                ("general.architecture", Metadata::Text("glm5-next")),
                ("split.no", Metadata::U32(shard as u32)),
                ("split.count", Metadata::U32(2)),
            ],
            &[(name, &[256, 1], 12, &[0; 144])],
        );
    }
    let probe = vesperforge::load_policy::Checkpoint::probe(&paths[0]);
    assert!(probe.glm && probe.glm_nextn && !probe.flash_next);
    let actual = paths
        .iter()
        .map(|path| fs::metadata(path).unwrap().len())
        .sum::<u64>();
    assert_eq!(
        vesperforge::text::indexed_checkpoint_bytes(&paths[1]).unwrap(),
        actual
    );
    assert_eq!(
        vesperforge::text::glm_checkpoint_bytes(&paths[0]).unwrap(),
        actual
    );
}

#[test]
fn gguf_quant_cache_invalidates_after_in_place_payload_edit_with_verify_env() {
    use std::io::{Seek, SeekFrom, Write};
    use std::os::unix::fs::MetadataExt;
    use vesperforge::session_cache::weights_fingerprint_in_cache;

    let root = Fixture::new("quant-cache-tamper");
    let cache_dir = root.0.join("quant-cache");
    fs::create_dir(&cache_dir).unwrap();
    let gguf_path = root.0.join("synthetic.gguf");

    let payload = vec![0x42u8; 4096];
    gguf(
        &gguf_path,
        3,
        &[("general.architecture", Metadata::Text("qwen35"))],
        &[("token_embd.weight", &[1024, 1], 0, &payload)],
    );

    // 1. Cold pass populates `.vf-weight-digests-v1` and produces a cache path; simulate
    //    the converted `.safetensors` artifact written by `--quant-cache` and confirm a hit.
    let fp_v1 = weights_fingerprint_in_cache(&gguf_path, Some(&cache_dir)).unwrap();
    let cache_v1 = Checkpoint::open(&gguf_path)
        .unwrap()
        .cache_path(&cache_dir, false)
        .unwrap();
    fs::write(&cache_v1, b"stale-converted-weights").unwrap();
    assert_eq!(
        Checkpoint::open(&gguf_path)
            .unwrap()
            .cache_path(&cache_dir, false)
            .unwrap(),
        cache_v1
    );
    assert!(cache_v1.is_file());

    // Capture the original sidecar digest so we can poison the sidecar after in-place tamper.
    let sidecar_path = cache_dir.join(".vf-weight-digests-v1");
    let sidecar_text = fs::read_to_string(&sidecar_path).unwrap();
    let old_digest_hex = sidecar_text
        .lines()
        .skip(1)
        .find_map(|line| line.split_ascii_whitespace().nth(9))
        .expect("sidecar must contain the GGUF shard digest")
        .to_owned();

    // 2. Tamper with tensor payload bytes in-place (preserving file size, GGUF header and mtime).
    let before_meta = fs::metadata(&gguf_path).unwrap();
    let old_mtime = before_meta.modified().unwrap();
    let file_len = before_meta.len();
    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&gguf_path)
        .unwrap();
    file.seek(SeekFrom::Start(file_len - 128)).unwrap();
    file.write_all(&[0x99, 0x88, 0x77, 0x66]).unwrap();
    file.flush().unwrap();
    file.set_modified(old_mtime).unwrap();
    drop(file);

    let after_meta = fs::metadata(&gguf_path).unwrap();
    assert_eq!(after_meta.len(), file_len);
    assert_eq!(
        (after_meta.mtime(), after_meta.mtime_nsec()),
        (before_meta.mtime(), before_meta.mtime_nsec())
    );

    // 3. Poison `.vf-weight-digests-v1` with the post-tamper metadata mapped to the OLD digest,
    //    simulating a weak-metadata volume where metadata failed to advance on overwrite.
    let poisoned_sidecar = format!(
        "vf-weight-digest-v1\n{:x} {:x} {:x} {:x} {:x} {:x} {:x} {:x} {:x} {}\n",
        after_meta.dev(),
        after_meta.ino(),
        after_meta.len(),
        after_meta.mtime() as u64,
        after_meta.mtime_nsec() as u64,
        after_meta.ctime() as u64,
        after_meta.ctime_nsec() as u64,
        0u64,
        after_meta.len(),
        old_digest_hex,
    );
    fs::write(&sidecar_path, poisoned_sidecar).unwrap();

    // 4. With VESPERFORGE_VERIFY_WEIGHT_DIGEST=1, both weights_fingerprint and GGUF cache_path
    //    bypass the poisoned sidecar, recompute full payload SHA-256 and strictly miss cache_v1.
    // SAFETY: no other test in this integration test binary reads this environment variable.
    unsafe { std::env::set_var("VESPERFORGE_VERIFY_WEIGHT_DIGEST", "1") };
    let fp_v2 = weights_fingerprint_in_cache(&gguf_path, Some(&cache_dir)).unwrap();
    let cache_v2 = Checkpoint::open(&gguf_path)
        .unwrap()
        .cache_path(&cache_dir, false)
        .unwrap();
    unsafe { std::env::remove_var("VESPERFORGE_VERIFY_WEIGHT_DIGEST") };

    assert_ne!(fp_v2, fp_v1, "forced verification must detect payload tamper");
    assert_ne!(
        cache_v2, cache_v1,
        "GGUF conversion cache key must strictly invalidate after in-place payload tamper"
    );
    assert!(
        !cache_v2.is_file(),
        "stale GGUF conversion artifact at {cache_v1:?} must not be hit"
    );
}
