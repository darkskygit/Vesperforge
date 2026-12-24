use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::Write,
    os::fd::AsRawFd,
    path::{Path, PathBuf},
    ptr,
    time::{SystemTime, UNIX_EPOCH},
};

use serde_json::{Value, json};
use vesperforge::moss::{
    DEFAULT_MOSS_MAX_BLOCKS, DenoiseOptions, DenoisePrecision, DenoiseRoute, MossConditioning,
    MossModel, MossRunRequest, MossSampler,
};
use vesperforge::moss_lora::{
    AcquireOutcome, AdapterOpKind, AlphaSource, LoraError, MossLoraLayer, PRISTINE_PAGE_SIZE,
    PristineSource, SafetensorsDType, SafetensorsHeader, TargetModel, VariantKey,
    VariantLeaseManager, bf16_to_f32, normalize_lora_layers,
};

struct TempDirGuard {
    dir: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("vf_{prefix}_{pid}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

fn make_bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

fn make_f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

struct TensorSpec<'a> {
    name: &'a str,
    dtype: &'a str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn write_safetensors_nocache(
    path: &Path,
    metadata: Option<BTreeMap<String, String>>,
    tensors: Vec<TensorSpec<'_>>,
) {
    let mut header_map = serde_json::Map::new();
    if let Some(meta) = metadata {
        let meta_obj: serde_json::Map<String, Value> =
            meta.into_iter().map(|(k, v)| (k, Value::String(v))).collect();
        header_map.insert("__metadata__".to_string(), Value::Object(meta_obj));
    }
    let mut offset = 0usize;
    let mut body = Vec::new();
    for t in tensors {
        let end = offset + t.bytes.len();
        header_map.insert(
            t.name.to_string(),
            json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [offset, end],
            }),
        );
        body.extend_from_slice(&t.bytes);
        offset = end;
    }
    let mut header_bytes = serde_json::to_vec(&Value::Object(header_map)).unwrap();
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }
    let len_prefix = (header_bytes.len() as u64).to_le_bytes();

    let mut file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    #[cfg(target_os = "macos")]
    {
        let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
        assert_eq!(rc, 0, "fcntl(F_NOCACHE) failed for writer");
    }
    file.write_all(&len_prefix).unwrap();
    file.write_all(&header_bytes).unwrap();
    file.write_all(&body).unwrap();
    file.sync_all().unwrap();
}

#[cfg(target_os = "macos")]
fn count_resident_ubc_pages(path: &Path) -> usize {
    let file = OpenOptions::new().read(true).open(path).unwrap();
    let len = file.metadata().unwrap().len() as usize;
    if len == 0 {
        return 0;
    }
    let base = unsafe {
        libc::mmap(
            ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            file.as_raw_fd(),
            0,
        )
    };
    assert_ne!(base, libc::MAP_FAILED, "mmap for mincore failed");
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize };
    let pages = len.div_ceil(page);
    let mut vec = vec![0 as libc::c_char; pages];
    let rc = unsafe { libc::mincore(base, len, vec.as_mut_ptr()) };
    let munmap_rc = unsafe { libc::munmap(base, len) };
    assert_eq!(rc, 0, "mincore failed");
    assert_eq!(munmap_rc, 0, "munmap failed");
    vec.into_iter().filter(|&b| (b & 1) != 0).count()
}

fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn matmul_f32(b: &[f32], a: &[f32], out_dim: usize, rank: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_dim * in_dim];
    for r in 0..out_dim {
        for k in 0..rank {
            let bv = b[r * rank + k];
            let a_row = &a[k * in_dim..(k + 1) * in_dim];
            let o_row = &mut out[r * in_dim..(r + 1) * in_dim];
            for c in 0..in_dim {
                o_row[c] += bv * a_row[c];
            }
        }
    }
    out
}

#[test]
fn normalizer_covers_124_dialects_alpha_precedence_and_fail_closed() {
    let tmp = TempDirGuard::new("moss_lora_dialects");
    let target = TargetModel::moss_default();

    // 1) Split attention.{q_proj,k_proj,v_proj} + 5 prefixes + alpha tensor overriding ss_network_alpha + .diff
    let lora_a_path = tmp.path("lora_dialects.safetensors");
    let mut meta_a = BTreeMap::new();
    meta_a.insert("ss_network_alpha".to_string(), "8.0".to_string());
    write_safetensors_nocache(
        &lora_a_path,
        Some(meta_a),
        vec![
            TensorSpec {
                name: "diffusion_model.layers.0.attention.q_proj.lora_A.weight",
                dtype: "BF16",
                shape: vec![4, 3072],
                bytes: make_bf16_bytes(&deterministic_vec(4 * 3072, 1, 0.02)),
            },
            TensorSpec {
                name: "diffusion_model.layers.0.attention.q_proj.lora_B.weight",
                dtype: "BF16",
                shape: vec![3072, 4],
                bytes: make_bf16_bytes(&deterministic_vec(3072 * 4, 2, 0.02)),
            },
            TensorSpec {
                name: "diffusion_model.layers.0.attention.q_proj.alpha",
                dtype: "F32",
                shape: vec![1],
                bytes: make_f32_bytes(&[16.0]),
            },
            TensorSpec {
                name: "transformer.layers.0.attention.k_proj.lora_A.default.weight",
                dtype: "BF16",
                shape: vec![8, 3072],
                bytes: make_bf16_bytes(&deterministic_vec(8 * 3072, 3, 0.02)),
            },
            TensorSpec {
                name: "transformer.layers.0.attention.k_proj.lora_B.default.weight",
                dtype: "BF16",
                shape: vec![3072, 8],
                bytes: make_bf16_bytes(&deterministic_vec(3072 * 8, 4, 0.02)),
            },
            TensorSpec {
                name: "lora_unet_layers_0_attention_v_proj.lora_down.weight",
                dtype: "BF16",
                shape: vec![4, 3072],
                bytes: make_bf16_bytes(&deterministic_vec(4 * 3072, 5, 0.02)),
            },
            TensorSpec {
                name: "lora_unet_layers_0_attention_v_proj.lora_up.weight",
                dtype: "BF16",
                shape: vec![3072, 4],
                bytes: make_bf16_bytes(&deterministic_vec(3072 * 4, 6, 0.02)),
            },
            TensorSpec {
                name: "lycoris_layers_1_proj_ffn_up_gate.lora_down.weight",
                dtype: "BF16",
                shape: vec![4, 3072],
                bytes: make_bf16_bytes(&deterministic_vec(4 * 3072, 7, 0.02)),
            },
            TensorSpec {
                name: "lycoris_layers_1_proj_ffn_up_gate.lora_up.weight",
                dtype: "BF16",
                shape: vec![16384, 4],
                bytes: make_bf16_bytes(&deterministic_vec(16384 * 4, 8, 0.02)),
            },
            TensorSpec {
                name: "layers.2.proj.o.diff",
                dtype: "BF16",
                shape: vec![3072, 3072],
                bytes: make_bf16_bytes(&deterministic_vec(3072 * 3072, 9, 0.001)),
            },
            TensorSpec {
                name: "text_embedder.proj.diff_b",
                dtype: "BF16",
                shape: vec![3072],
                bytes: make_bf16_bytes(&deterministic_vec(3072, 10, 0.001)),
            },
        ],
    );

    // 2) Fused qkv + default alpha = rank (no .alpha tensor and no metadata)
    let lora_b_path = tmp.path("lora_fused_qkv.safetensors");
    write_safetensors_nocache(
        &lora_b_path,
        None,
        vec![
            TensorSpec {
                name: "layers.3.attention.qkv.lora_A",
                dtype: "F32",
                shape: vec![4, 3072],
                bytes: make_f32_bytes(&deterministic_vec(4 * 3072, 11, 0.02)),
            },
            TensorSpec {
                name: "layers.3.attention.qkv.lora_B",
                dtype: "F32",
                shape: vec![9216, 4],
                bytes: make_f32_bytes(&deterministic_vec(9216 * 4, 12, 0.02)),
            },
        ],
    );

    let layers = vec![
        MossLoraLayer {
            path: lora_a_path.to_string_lossy().into_owned(),
            scale: 0.5,
        },
        MossLoraLayer {
            path: lora_b_path.to_string_lossy().into_owned(),
            scale: 0.75,
        },
    ];
    let plan = normalize_lora_layers(&layers, &target).unwrap();
    assert_eq!(plan.files.len(), 2);
    assert_eq!(plan.ops.len(), 7);

    // q_proj had .alpha = 16.0 (overrides ss_network_alpha = 8.0), rank = 4, user_scale = 0.5 -> 2.0
    let q_op = plan
        .ops
        .iter()
        .find(|op| op.target_tensor == "layers.0.proj.qkv.weight" && op.target_rows == (0..3072))
        .unwrap();
    assert_eq!(q_op.alpha_source, AlphaSource::Tensor);
    assert!((q_op.effective_scale - 2.0).abs() < 1e-6);

    // k_proj had no .alpha tensor -> falls back to ss_network_alpha = 8.0, rank = 8, user_scale = 0.5 -> 0.5
    let k_op = plan
        .ops
        .iter()
        .find(|op| op.target_tensor == "layers.0.proj.qkv.weight" && op.target_rows == (3072..6144))
        .unwrap();
    assert_eq!(k_op.alpha_source, AlphaSource::MetadataAlpha);
    assert!((k_op.effective_scale - 0.5).abs() < 1e-6);

    // v_proj had no .alpha tensor -> falls back to ss_network_alpha = 8.0, rank = 4, user_scale = 0.5 -> 1.0
    let v_op = plan
        .ops
        .iter()
        .find(|op| op.target_tensor == "layers.0.proj.qkv.weight" && op.target_rows == (6144..9216))
        .unwrap();
    assert_eq!(v_op.alpha_source, AlphaSource::MetadataAlpha);
    assert!((v_op.effective_scale - 1.0).abs() < 1e-6);

    // fused qkv with no alpha metadata defaults to alpha = rank -> effective_scale = 0.75
    let qkv_op = plan
        .ops
        .iter()
        .find(|op| op.target_tensor == "layers.3.proj.qkv.weight")
        .unwrap();
    assert_eq!(qkv_op.target_rows, 0..9216);
    assert_eq!(qkv_op.alpha_source, AlphaSource::DefaultRank);
    assert!((qkv_op.effective_scale - 0.75).abs() < 1e-6);

    // .diff and .diff_b mapped cleanly
    assert!(plan.ops.iter().any(|op| {
        op.target_tensor == "layers.2.proj.o.weight"
            && matches!(op.kind, AdapterOpKind::FullWeight)
    }));
    assert!(plan.ops.iter().any(|op| {
        op.target_tensor == "text_embedder.proj.bias"
            && matches!(op.kind, AdapterOpKind::FullBias)
    }));

    // Order sensitivity of VariantKey
    let rev_plan = normalize_lora_layers(&[layers[1].clone(), layers[0].clone()], &target).unwrap();
    assert_ne!(plan.variant_key, rev_plan.variant_key);
    assert_ne!(plan.variant_key, VariantKey::base());

    // Fail-Closed checks: unknown key, Text Encoder key, DoRA key, incomplete adapter
    for bad_key in [
        "lora_unet_blocks_0_attn_gate.lora_down.weight",
        "lora_te_layers_0_self_attn_q_proj.lora_down.weight",
        "layers.0.proj.o.dora_scale",
        "layers.0.proj.o.lora_magnitude_vector",
        "video_embedder.weight",
    ] {
        let bad_path = tmp.path("bad_key.safetensors");
        write_safetensors_nocache(
            &bad_path,
            None,
            vec![
                TensorSpec {
                    name: "layers.0.proj.o.lora_A.weight",
                    dtype: "BF16",
                    shape: vec![4, 3072],
                    bytes: make_bf16_bytes(&vec![0.0; 4 * 3072]),
                },
                TensorSpec {
                    name: "layers.0.proj.o.lora_B.weight",
                    dtype: "BF16",
                    shape: vec![3072, 4],
                    bytes: make_bf16_bytes(&vec![0.0; 3072 * 4]),
                },
                TensorSpec {
                    name: bad_key,
                    dtype: "BF16",
                    shape: vec![16],
                    bytes: make_bf16_bytes(&vec![0.0; 16]),
                },
            ],
        );
        let err = normalize_lora_layers(
            &[MossLoraLayer {
                path: bad_path.to_string_lossy().into_owned(),
                scale: 1.0,
            }],
            &target,
        )
        .unwrap_err();
        assert!(
            matches!(err, LoraError::UnsupportedTensorKey { .. }),
            "expected UnsupportedTensorKey for `{bad_key}`, got {err:?}"
        );
    }

    // Bidirectional fused-LoRA -> split-base mapping
    let split_base_path = tmp.path("split_base.safetensors");
    write_safetensors_nocache(
        &split_base_path,
        None,
        vec![
            TensorSpec {
                name: "layers.0.proj.q.weight",
                dtype: "BF16",
                shape: vec![64, 64],
                bytes: make_bf16_bytes(&vec![0.0; 64 * 64]),
            },
            TensorSpec {
                name: "layers.0.proj.k.weight",
                dtype: "BF16",
                shape: vec![64, 64],
                bytes: make_bf16_bytes(&vec![0.0; 64 * 64]),
            },
            TensorSpec {
                name: "layers.0.proj.v.weight",
                dtype: "BF16",
                shape: vec![64, 64],
                bytes: make_bf16_bytes(&vec![0.0; 64 * 64]),
            },
        ],
    );
    let split_target = TargetModel::from_header(&SafetensorsHeader::read(&split_base_path).unwrap()).unwrap();
    let fused_lora_small = tmp.path("fused_small.safetensors");
    write_safetensors_nocache(
        &fused_lora_small,
        None,
        vec![
            TensorSpec {
                name: "layers.0.attention.qkv.lora_A.weight",
                dtype: "F32",
                shape: vec![2, 64],
                bytes: make_f32_bytes(&vec![0.1; 2 * 64]),
            },
            TensorSpec {
                name: "layers.0.attention.qkv.lora_B.weight",
                dtype: "F32",
                shape: vec![192, 2],
                bytes: make_f32_bytes(&vec![0.2; 192 * 2]),
            },
        ],
    );
    let split_plan = normalize_lora_layers(
        &[MossLoraLayer {
            path: fused_lora_small.to_string_lossy().into_owned(),
            scale: 1.0,
        }],
        &split_target,
    )
    .unwrap();
    assert_eq!(split_plan.ops.len(), 3);
    assert_eq!(split_plan.ops[0].lora_row_offset, 0);
    assert_eq!(split_plan.ops[1].lora_row_offset, 64);
    assert_eq!(split_plan.ops[2].lora_row_offset, 128);
}

#[test]
fn pristine_source_nocache_leaves_zero_ubc_pages_via_mincore() {
    let tmp = TempDirGuard::new("moss_pristine_mincore");
    let base_path = tmp.path("pristine_base.safetensors");

    // Span multiple 16 KiB pages (> 256 KiB total) to rigorously verify mincore() == 0.
    let n0 = 96 * 1024usize; // 192 KiB BF16
    let n1 = 64 * 1024usize; // 128 KiB BF16
    let vals0 = deterministic_vec(n0, 101, 0.5);
    let vals1 = deterministic_vec(n1, 202, 0.5);
    let bytes0 = make_bf16_bytes(&vals0);
    let bytes1 = make_bf16_bytes(&vals1);

    write_safetensors_nocache(
        &base_path,
        None,
        vec![
            TensorSpec {
                name: "layers.0.proj.o.weight",
                dtype: "BF16",
                shape: vec![256, 384],
                bytes: bytes0.clone(),
            },
            TensorSpec {
                name: "layers.0.proj.ffn_down.weight",
                dtype: "BF16",
                shape: vec![256, 256],
                bytes: bytes1.clone(),
            },
        ],
    );

    assert!(PRISTINE_PAGE_SIZE == 16 * 1024);

    #[cfg(target_os = "macos")]
    assert_eq!(
        count_resident_ubc_pages(&base_path),
        0,
        "expected 0 UBC pages after F_NOCACHE file creation"
    );

    let src = PristineSource::open(&base_path).unwrap();
    let t0 = src.read_tensor("layers.0.proj.o.weight").unwrap();
    let t1 = src.read_tensor("layers.0.proj.ffn_down.weight").unwrap();
    assert_eq!(t0.dtype, SafetensorsDType::BF16);
    assert_eq!(t0.data, bytes0);
    assert_eq!(t1.data, bytes1);

    #[cfg(target_os = "macos")]
    assert_eq!(
        count_resident_ubc_pages(&base_path),
        0,
        "PristineSource F_NOCACHE pread must leave 0 resident UBC pages in mincore()"
    );
}

#[test]
fn variant_lease_manager_reuses_same_variant_and_blocks_busy_swap() {
    let mgr = VariantLeaseManager::default();
    assert_eq!(mgr.max_live_variants(), 1);
    let key_a = VariantKey::from_layers(&[([1u8; 32], 1.0)]);
    let key_b = VariantKey::from_layers(&[([2u8; 32], 0.5)]);

    let swap = match mgr.begin_acquire(key_a).unwrap() {
        AcquireOutcome::NeedsSwap(s) => s,
        AcquireOutcome::Hit(_) => panic!("expected initial swap"),
    };
    let lease_1 = swap.commit(["layers.0.proj.o.weight".to_string()].into_iter().collect());
    assert_eq!(mgr.active_readers(), 1);

    // Same VariantKey hits directly with zero swap and shares active readers.
    let lease_2 = match mgr.begin_acquire(key_a).unwrap() {
        AcquireOutcome::Hit(l) => l,
        AcquireOutcome::NeedsSwap(_) => panic!("expected cache hit on same VariantKey"),
    };
    assert_eq!(mgr.active_readers(), 2);

    // Swapping while readers are in flight fails cleanly.
    let busy = mgr.begin_acquire(key_b);
    assert!(matches!(busy, Err(LoraError::VariantBusy { .. })));

    drop(lease_1);
    assert_eq!(mgr.active_readers(), 1);
    drop(lease_2);
    assert_eq!(mgr.active_readers(), 0);

    // Once all readers drain, swap succeeds and reports previous touched tensors.
    let swap_b = match mgr.begin_acquire(key_b).unwrap() {
        AcquireOutcome::NeedsSwap(s) => s,
        AcquireOutcome::Hit(_) => panic!("expected swap to key_b"),
    };
    assert!(swap_b
        .previous_touched()
        .contains("layers.0.proj.o.weight"));
    let _lease_b = swap_b.commit(["layers.1.proj.o.weight".to_string()].into_iter().collect());
    assert_eq!(mgr.current_variant(), Some(key_b));
}

#[allow(clippy::too_many_arguments)]
fn build_synthetic_moss_checkpoint(
    dit_path: &Path,
    vae_path: &Path,
    num_layers: usize,
    hidden: usize,
    head_dim: usize,
    ffn: usize,
    text_in: usize,
    latent_ch: usize,
) -> BTreeMap<String, Vec<f32>> {
    let mut base_f32 = BTreeMap::new();
    let mut dit_tensors = Vec::new();
    let mut seed = 1000u64;

    let mut add_bf16 = |name: String, shape: Vec<usize>, scale: f32| {
        seed += 1;
        let len: usize = shape.iter().product();
        let vals = deterministic_vec(len, seed, scale);
        let bytes = make_bf16_bytes(&vals);
        let rounded: Vec<f32> = bytes
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        base_f32.insert(name.clone(), rounded);
        dit_tensors.push((name, shape, bytes));
    };

    for l in 0..num_layers {
        add_bf16(
            format!("layers.{l}.proj.qkv.weight"),
            vec![3 * hidden, hidden],
            0.03,
        );
        add_bf16(
            format!("layers.{l}.proj.o.weight"),
            vec![hidden, hidden],
            0.03,
        );
        add_bf16(
            format!("layers.{l}.proj.ffn_up_gate.weight"),
            vec![2 * ffn, hidden],
            0.03,
        );
        add_bf16(
            format!("layers.{l}.proj.ffn_down.weight"),
            vec![hidden, ffn],
            0.03,
        );
        add_bf16(format!("layers.{l}.norm1.weight"), vec![hidden], 1.0);
        add_bf16(format!("layers.{l}.norm2.weight"), vec![hidden], 1.0);
        add_bf16(format!("layers.{l}.q_norm.weight"), vec![head_dim], 1.0);
        add_bf16(format!("layers.{l}.k_norm.weight"), vec![head_dim], 1.0);
    }

    add_bf16("text_embedder.proj.weight".into(), vec![hidden, text_in], 0.03);
    add_bf16("text_embedder.proj.bias".into(), vec![hidden], 0.01);
    for b in 0..2 {
        add_bf16(
            format!("text_embedder.blocks.{b}.qkv.weight"),
            vec![3 * hidden, hidden],
            0.03,
        );
        add_bf16(
            format!("text_embedder.blocks.{b}.qkv.bias"),
            vec![3 * hidden],
            0.01,
        );
        add_bf16(
            format!("text_embedder.blocks.{b}.proj.weight"),
            vec![hidden, hidden],
            0.03,
        );
        add_bf16(
            format!("text_embedder.blocks.{b}.proj.bias"),
            vec![hidden],
            0.01,
        );
        add_bf16(
            format!("text_embedder.blocks.{b}.ffn_up.weight"),
            vec![ffn, hidden],
            0.03,
        );
        add_bf16(
            format!("text_embedder.blocks.{b}.ffn_up.bias"),
            vec![ffn],
            0.01,
        );
        add_bf16(
            format!("text_embedder.blocks.{b}.ffn_gate.weight"),
            vec![ffn, hidden],
            0.03,
        );
        add_bf16(
            format!("text_embedder.blocks.{b}.ffn_gate.bias"),
            vec![ffn],
            0.01,
        );
        add_bf16(
            format!("text_embedder.blocks.{b}.ffn_down.weight"),
            vec![hidden, ffn],
            0.03,
        );
        add_bf16(
            format!("text_embedder.blocks.{b}.ffn_down.bias"),
            vec![hidden],
            0.01,
        );
        add_bf16(
            format!("text_embedder.blocks.{b}.norm1.weight"),
            vec![hidden],
            1.0,
        );
        add_bf16(
            format!("text_embedder.blocks.{b}.norm2.weight"),
            vec![hidden],
            1.0,
        );
        add_bf16(
            format!("text_embedder.blocks.{b}.q_norm.weight"),
            vec![head_dim],
            1.0,
        );
        add_bf16(
            format!("text_embedder.blocks.{b}.k_norm.weight"),
            vec![head_dim],
            1.0,
        );
    }
    add_bf16("time_embedding.0.weight".into(), vec![hidden, 256], 0.03);
    add_bf16("time_embedding.0.bias".into(), vec![hidden], 0.01);
    add_bf16("time_embedding.2.weight".into(), vec![hidden, hidden], 0.03);
    add_bf16("time_embedding.2.bias".into(), vec![hidden], 0.01);
    add_bf16(
        "shared_block_modulation.weight".into(),
        vec![6 * hidden, hidden],
        0.02,
    );
    add_bf16(
        "shared_block_modulation.bias".into(),
        vec![6 * hidden],
        0.01,
    );
    add_bf16("video_embedder.weight".into(), vec![hidden, latent_ch], 0.03);
    add_bf16("video_embedder.bias".into(), vec![hidden], 0.01);
    add_bf16(
        "video_head_modulation.weight".into(),
        vec![2 * hidden, hidden],
        0.02,
    );
    add_bf16(
        "video_head_modulation.bias".into(),
        vec![2 * hidden],
        0.01,
    );
    add_bf16("final_norm_video.weight".into(), vec![hidden], 1.0);
    add_bf16(
        "final_linear_video.weight".into(),
        vec![latent_ch, hidden],
        0.03,
    );

    let specs: Vec<TensorSpec<'_>> = dit_tensors
        .iter()
        .map(|(n, s, b)| TensorSpec {
            name: n.as_str(),
            dtype: "BF16",
            shape: s.clone(),
            bytes: b.clone(),
        })
        .collect();
    write_safetensors_nocache(dit_path, None, specs);

    // Compact 32-channel FLUX.2-compatible VAE for end-to-end advance(6) + ImageFrame verification.
    let mut vae_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    fn push_vae_f32(
        out: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        name: String,
        shape: Vec<usize>,
        vals: Vec<f32>,
    ) {
        out.push((name, shape, make_f32_bytes(&vals)));
    }
    fn push_res(out: &mut Vec<(String, Vec<usize>, Vec<u8>)>, prefix: String) {
        push_vae_f32(out, format!("{prefix}.norm1.weight"), vec![32], vec![1.0; 32]);
        push_vae_f32(out, format!("{prefix}.norm1.bias"), vec![32], vec![0.0; 32]);
        push_vae_f32(
            out,
            format!("{prefix}.conv1.weight"),
            vec![32, 32, 3, 3],
            deterministic_vec(32 * 32 * 9, 5003, 0.04),
        );
        push_vae_f32(out, format!("{prefix}.conv1.bias"), vec![32], vec![0.0; 32]);
        push_vae_f32(out, format!("{prefix}.norm2.weight"), vec![32], vec![1.0; 32]);
        push_vae_f32(out, format!("{prefix}.norm2.bias"), vec![32], vec![0.0; 32]);
        push_vae_f32(
            out,
            format!("{prefix}.conv2.weight"),
            vec![32, 32, 3, 3],
            deterministic_vec(32 * 32 * 9, 5004, 0.04),
        );
        push_vae_f32(out, format!("{prefix}.conv2.bias"), vec![32], vec![0.0; 32]);
    }

    push_vae_f32(&mut vae_tensors, "bn.running_mean".into(), vec![128], vec![0.0; 128]);
    push_vae_f32(&mut vae_tensors, "bn.running_var".into(), vec![128], vec![1.0; 128]);
    push_vae_f32(
        &mut vae_tensors,
        "decoder.post_quant_conv.weight".into(),
        vec![32, 32, 1, 1],
        deterministic_vec(32 * 32, 5001, 0.05),
    );
    push_vae_f32(&mut vae_tensors, "decoder.post_quant_conv.bias".into(), vec![32], vec![0.0; 32]);
    push_vae_f32(
        &mut vae_tensors,
        "decoder.conv_in.weight".into(),
        vec![32, 32, 3, 3],
        deterministic_vec(32 * 32 * 9, 5002, 0.05),
    );
    push_vae_f32(&mut vae_tensors, "decoder.conv_in.bias".into(), vec![32], vec![0.0; 32]);

    push_res(&mut vae_tensors, "decoder.mid.block_1".into());
    push_vae_f32(
        &mut vae_tensors,
        "decoder.mid.attn_1.norm.weight".into(),
        vec![32],
        vec![1.0; 32],
    );
    push_vae_f32(&mut vae_tensors, "decoder.mid.attn_1.norm.bias".into(), vec![32], vec![0.0; 32]);
    for p in ["q", "k", "v", "proj_out"] {
        push_vae_f32(
            &mut vae_tensors,
            format!("decoder.mid.attn_1.{p}.weight"),
            vec![32, 32, 1, 1],
            deterministic_vec(32 * 32, 5010, 0.05),
        );
        push_vae_f32(
            &mut vae_tensors,
            format!("decoder.mid.attn_1.{p}.bias"),
            vec![32],
            vec![0.0; 32],
        );
    }
    push_res(&mut vae_tensors, "decoder.mid.block_2".into());
    for level in 0..=3 {
        for block in 0..3 {
            push_res(&mut vae_tensors, format!("decoder.up.{level}.block.{block}"));
        }
        if level != 0 {
            push_vae_f32(
                &mut vae_tensors,
                format!("decoder.up.{level}.upsample.conv.weight"),
                vec![32, 32, 3, 3],
                deterministic_vec(32 * 32 * 9, 5020 + level as u64, 0.04),
            );
            push_vae_f32(
                &mut vae_tensors,
                format!("decoder.up.{level}.upsample.conv.bias"),
                vec![32],
                vec![0.0; 32],
            );
        }
    }
    push_vae_f32(&mut vae_tensors, "decoder.norm_out.weight".into(), vec![32], vec![1.0; 32]);
    push_vae_f32(&mut vae_tensors, "decoder.norm_out.bias".into(), vec![32], vec![0.0; 32]);
    push_vae_f32(
        &mut vae_tensors,
        "decoder.conv_out.weight".into(),
        vec![3, 32, 3, 3],
        deterministic_vec(3 * 32 * 9, 5099, 0.05),
    );
    push_vae_f32(&mut vae_tensors, "decoder.conv_out.bias".into(), vec![3], vec![0.0; 3]);

    let vae_specs: Vec<TensorSpec<'_>> = vae_tensors
        .iter()
        .map(|(n, s, b)| TensorSpec {
            name: n.as_str(),
            dtype: "F32",
            shape: s.clone(),
            bytes: b.clone(),
        })
        .collect();
    write_safetensors_nocache(vae_path, None, vae_specs);
    base_f32
}

#[test]
fn gpu_switch_chain_zero_ulp_restore_and_advance_parity() {
    let tmp = TempDirGuard::new("moss_gpu_lora_switch");
    let dit_path = tmp.path("mini_dit.safetensors");
    let vae_path = tmp.path("mini_vae.safetensors");

    let hidden = 256usize;
    let head_dim = 128usize;
    let ffn = 512usize;
    let text_in = 256usize;
    let latent_ch = 128usize;
    let num_layers = 12usize;

    let base_f32 = build_synthetic_moss_checkpoint(
        &dit_path,
        &vae_path,
        num_layers,
        hidden,
        head_dim,
        ffn,
        text_in,
        latent_ch,
    );

    // Build LoRA_A: split q/k/v with .alpha tensor + low-norm distillation scale + .diff on proj.o
    let lora_a_path = tmp.path("lora_a.safetensors");
    let qa = deterministic_vec(4 * hidden, 71, 0.01);
    let qb = deterministic_vec(hidden * 4, 72, 0.01);
    let ka = deterministic_vec(4 * hidden, 73, 0.01);
    let kb = deterministic_vec(hidden * 4, 74, 0.01);
    let diff_o = deterministic_vec(hidden * hidden, 75, 0.0005);
    write_safetensors_nocache(
        &lora_a_path,
        None,
        vec![
            TensorSpec {
                name: "diffusion_model.layers.0.attention.q_proj.lora_A.weight",
                dtype: "F32",
                shape: vec![4, hidden],
                bytes: make_f32_bytes(&qa),
            },
            TensorSpec {
                name: "diffusion_model.layers.0.attention.q_proj.lora_B.weight",
                dtype: "F32",
                shape: vec![hidden, 4],
                bytes: make_f32_bytes(&qb),
            },
            TensorSpec {
                name: "diffusion_model.layers.0.attention.q_proj.alpha",
                dtype: "F32",
                shape: vec![1],
                bytes: make_f32_bytes(&[2.0]),
            },
            TensorSpec {
                name: "diffusion_model.layers.0.attention.k_proj.lora_A.weight",
                dtype: "F32",
                shape: vec![4, hidden],
                bytes: make_f32_bytes(&ka),
            },
            TensorSpec {
                name: "diffusion_model.layers.0.attention.k_proj.lora_B.weight",
                dtype: "F32",
                shape: vec![hidden, 4],
                bytes: make_f32_bytes(&kb),
            },
            TensorSpec {
                name: "layers.1.proj.o.diff",
                dtype: "F32",
                shape: vec![hidden, hidden],
                bytes: make_f32_bytes(&diff_o),
            },
        ],
    );

    // Build LoRA_B: fused qkv + different layer target
    let lora_b_path = tmp.path("lora_b.safetensors");
    let qkv_a = deterministic_vec(4 * hidden, 81, 0.02);
    let qkv_b = deterministic_vec(3 * hidden * 4, 82, 0.02);
    write_safetensors_nocache(
        &lora_b_path,
        None,
        vec![
            TensorSpec {
                name: "transformer.layers.2.attention.qkv.lora_A.weight",
                dtype: "F32",
                shape: vec![4, hidden],
                bytes: make_f32_bytes(&qkv_a),
            },
            TensorSpec {
                name: "transformer.layers.2.attention.qkv.lora_B.weight",
                dtype: "F32",
                shape: vec![3 * hidden, 4],
                bytes: make_f32_bytes(&qkv_b),
            },
        ],
    );

    let options = DenoiseOptions {
        route: DenoiseRoute::PairedPrecast,
        precision: DenoisePrecision::Exact,
        ..Default::default()
    };
    let mut model = MossModel::open(&dit_path, Some(&vae_path), options).unwrap();

    // Baseline check: initial None weights match base_f32 bit-for-bit.
    let (_, orig_qkv0) = model.read_weight_f32("layers.0.proj.qkv.weight").unwrap();
    let (_, orig_o1) = model.read_weight_f32("layers.1.proj.o.weight").unwrap();
    assert_eq!(
        orig_qkv0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        base_f32["layers.0.proj.qkv.weight"]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );

    let layer_a = [MossLoraLayer {
        path: lora_a_path.to_string_lossy().into_owned(),
        scale: 0.8,
    }];
    let layer_b = [MossLoraLayer {
        path: lora_b_path.to_string_lossy().into_owned(),
        scale: 0.6,
    }];

    // None -> LoRA_A
    {
        let _lease_a1 = model.set_loras(&layer_a).unwrap();
    }
    assert_eq!(
        model.weight_dtype("layers.0.proj.qkv.weight").unwrap(),
        SafetensorsDType::F32
    );
    assert_eq!(
        model.weight_dtype("text_embedder.proj.weight").unwrap(),
        SafetensorsDType::BF16
    );
    let (_, fused_qkv_a1) = model.read_weight_f32("layers.0.proj.qkv.weight").unwrap();
    let (_, fused_o_a1) = model.read_weight_f32("layers.1.proj.o.weight").unwrap();

    // Reference FP32 calculation for LoRA_A
    let mut ref_qkv = base_f32["layers.0.proj.qkv.weight"].clone();
    let delta_q = matmul_f32(&qb, &qa, hidden, 4, hidden);
    let scale_q = 0.8f32 * (2.0f32 / 4.0f32);
    for i in 0..(hidden * hidden) {
        ref_qkv[i] += scale_q * delta_q[i];
    }
    let delta_k = matmul_f32(&kb, &ka, hidden, 4, hidden);
    let offset_k = hidden * hidden;
    for i in 0..(hidden * hidden) {
        ref_qkv[offset_k + i] += 0.8f32 * delta_k[i];
    }
    let max_err_qkv = fused_qkv_a1
        .iter()
        .zip(ref_qkv.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err_qkv <= 9e-5,
        "LoRA_A qkv FP32 fusion max abs err {max_err_qkv} > 9e-5"
    );

    let max_err_o = fused_o_a1
        .iter()
        .zip(base_f32["layers.1.proj.o.weight"].iter())
        .zip(diff_o.iter())
        .map(|((actual, base), diff)| (actual - (base + 0.8f32 * diff)).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err_o <= 9e-5,
        "LoRA_A diff FP32 fusion max abs err {max_err_o} > 9e-5"
    );

    // LoRA_A -> LoRA_B -> None -> LoRA_A
    {
        let _lease_b = model.set_loras(&layer_b).unwrap();
    }
    {
        let _lease_none = model.set_loras(&[]).unwrap();
    }
    let (_, restored_qkv0) = model.read_weight_f32("layers.0.proj.qkv.weight").unwrap();
    let (_, restored_o1) = model.read_weight_f32("layers.1.proj.o.weight").unwrap();
    let (_, restored_qkv2) = model.read_weight_f32("layers.2.proj.qkv.weight").unwrap();

    // 0-ULP bitwise equality on None restoration
    for (i, (&got, &want)) in restored_qkv0.iter().zip(orig_qkv0.iter()).enumerate() {
        assert_eq!(got.to_bits(), want.to_bits(), "layers.0 qkv mismatch at {i}");
    }
    for (i, (&got, &want)) in restored_o1.iter().zip(orig_o1.iter()).enumerate() {
        assert_eq!(got.to_bits(), want.to_bits(), "layers.1 o mismatch at {i}");
    }
    for (i, (&got, &want)) in restored_qkv2
        .iter()
        .zip(base_f32["layers.2.proj.qkv.weight"].iter())
        .enumerate()
    {
        assert_eq!(got.to_bits(), want.to_bits(), "layers.2 qkv mismatch at {i}");
    }

    // Re-apply LoRA_A -> must be 0-ULP bitwise identical to first LoRA_A fusion
    {
        let _lease_a2 = model.set_loras(&layer_a).unwrap();
    }
    let (_, fused_qkv_a2) = model.read_weight_f32("layers.0.proj.qkv.weight").unwrap();
    assert_eq!(
        fused_qkv_a1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        fused_qkv_a2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "re-fusing LoRA_A after None must be 0-ULP identical"
    );

    // Zero UBC pages after full F_NOCACHE reload + switch chain!
    #[cfg(target_os = "macos")]
    assert_eq!(
        count_resident_ubc_pages(&dit_path),
        0,
        "base checkpoint must have 0 UBC resident pages after reload chain"
    );

    // Test MossRun::advance(6) + custom sigmas + ImageFrame parity vs advance(usize::MAX)
    let pos_cond = deterministic_vec(4 * text_in, 901, 0.25);
    let neg_cond = deterministic_vec(3 * text_in, 902, 0.25);
    let cond = MossConditioning::from_synthetic_f32(
        &pos_cond,
        4,
        text_in as i32,
        Some((&neg_cond, 3, text_in as i32)),
    )
    .unwrap();
    let custom_sigmas = [1.0f32, 0.72, 0.31, 0.0];
    let req = MossRunRequest {
        sigmas: Some(&custom_sigmas),
        sampler: MossSampler::Euler,
        precision: DenoisePrecision::Exact,
        seed: 42,
        width: 16,
        height: 16,
        guidance: 3.0,
        skip_unconditional: None,
        noise: None,
        dump: None,
        loras: &layer_a,
    };

    let chunked_frame = {
        let mut run = model.start_run(&req, &cond).unwrap();
        let mut yields = 0usize;
        loop {
            let p = run.advance(DEFAULT_MOSS_MAX_BLOCKS).unwrap();
            yields += 1;
            if p.done {
                assert!(p.vae_decoded);
                break;
            }
            assert_eq!(p.blocks_per_step, num_layers);
            assert!(p.blocks_executed_in_call <= DEFAULT_MOSS_MAX_BLOCKS);
        }
        assert!(
            yields >= 6,
            "12 layers x 3 steps with max_blocks=6 should yield at least 6 times, got {yields}"
        );
        run.take_image_frame().unwrap()
    };

    let full_frame = {
        let mut run = model.start_run(&req, &cond).unwrap();
        let p = run.advance(usize::MAX).unwrap();
        assert!(p.done && p.vae_decoded);
        run.take_image_frame().unwrap()
    };

    assert_eq!(chunked_frame.width, 16);
    assert_eq!(chunked_frame.height, 16);
    assert_eq!(chunked_frame.rgb_u8, full_frame.rgb_u8);
    assert_eq!(
        chunked_frame
            .rgb_f32
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        full_frame
            .rgb_f32
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "MossRun::advance(6) must be 0-ULP bitwise identical to advance(usize::MAX)"
    );
}

#[test]
fn paired_non_precast_non_block_lora_bf16_conditioning_and_advance6() {
    let tmp = TempDirGuard::new("moss_paired_bf16_nonblock");
    let dit_path = tmp.path("mini_dit.safetensors");
    let vae_path = tmp.path("mini_vae.safetensors");

    let hidden = 256usize;
    let head_dim = 128usize;
    let ffn = 512usize;
    let text_in = 256usize;
    let latent_ch = 128usize;
    let num_layers = 12usize;

    let base_f32 = build_synthetic_moss_checkpoint(
        &dit_path,
        &vae_path,
        num_layers,
        hidden,
        head_dim,
        ffn,
        text_in,
        latent_ch,
    );

    // Non-block LoRA targets (`text_embedder.proj`, `text_embedder.blocks.0.q`, `shared_block_modulation`)
    // combined with a block LoRA (`layers.0.attention.q_proj`) under `DenoiseRoute::Paired` (`precast_f32 = false`).
    let lora_path = tmp.path("lora_non_block.safetensors");
    write_safetensors_nocache(
        &lora_path,
        None,
        vec![
            TensorSpec {
                name: "transformer.text_embedder.proj.lora_A.weight",
                dtype: "BF16",
                shape: vec![4, text_in],
                bytes: make_bf16_bytes(&deterministic_vec(4 * text_in, 401, 0.02)),
            },
            TensorSpec {
                name: "transformer.text_embedder.proj.lora_B.weight",
                dtype: "BF16",
                shape: vec![hidden, 4],
                bytes: make_bf16_bytes(&deterministic_vec(hidden * 4, 402, 0.02)),
            },
            TensorSpec {
                name: "diffusion_model.text_embedder.blocks.0.attention.q_proj.lora_A.weight",
                dtype: "BF16",
                shape: vec![4, hidden],
                bytes: make_bf16_bytes(&deterministic_vec(4 * hidden, 403, 0.02)),
            },
            TensorSpec {
                name: "diffusion_model.text_embedder.blocks.0.attention.q_proj.lora_B.weight",
                dtype: "BF16",
                shape: vec![hidden, 4],
                bytes: make_bf16_bytes(&deterministic_vec(hidden * 4, 404, 0.02)),
            },
            TensorSpec {
                name: "shared_block_modulation.diff",
                dtype: "BF16",
                shape: vec![6 * hidden, hidden],
                bytes: make_bf16_bytes(&deterministic_vec(6 * hidden * hidden, 405, 0.001)),
            },
            TensorSpec {
                name: "diffusion_model.layers.0.attention.q_proj.lora_A.weight",
                dtype: "BF16",
                shape: vec![4, hidden],
                bytes: make_bf16_bytes(&deterministic_vec(4 * hidden, 406, 0.02)),
            },
            TensorSpec {
                name: "diffusion_model.layers.0.attention.q_proj.lora_B.weight",
                dtype: "BF16",
                shape: vec![hidden, 4],
                bytes: make_bf16_bytes(&deterministic_vec(hidden * 4, 407, 0.02)),
            },
        ],
    );

    let options = DenoiseOptions {
        route: DenoiseRoute::Paired,
        precision: DenoisePrecision::Exact,
        ..Default::default()
    };
    let mut model = MossModel::open(&dit_path, Some(&vae_path), options).unwrap();
    assert!(!model.precast_f32());
    assert_eq!(
        model.weight_dtype("layers.0.proj.qkv.weight").unwrap(),
        SafetensorsDType::BF16
    );
    assert_eq!(
        model.weight_dtype("text_embedder.proj.weight").unwrap(),
        SafetensorsDType::BF16
    );

    let (_, orig_te) = model.read_weight_f32("text_embedder.proj.weight").unwrap();
    let (_, orig_qkv) = model.read_weight_f32("layers.0.proj.qkv.weight").unwrap();

    let layer = [MossLoraLayer {
        path: lora_path.to_string_lossy().into_owned(),
        scale: 1.0,
    }];

    // None -> LoRA: both block and non-block weights must fuse in FP32 and round once back to BF16.
    {
        let _lease = model.set_loras(&layer).unwrap();
    }
    assert_eq!(
        model.weight_dtype("layers.0.proj.qkv.weight").unwrap(),
        SafetensorsDType::BF16
    );
    assert_eq!(
        model.weight_dtype("text_embedder.proj.weight").unwrap(),
        SafetensorsDType::BF16
    );
    assert_eq!(
        model
            .weight_dtype("text_embedder.blocks.0.qkv.weight")
            .unwrap(),
        SafetensorsDType::BF16
    );
    assert_eq!(
        model
            .weight_dtype("shared_block_modulation.weight")
            .unwrap(),
        SafetensorsDType::BF16
    );

    // Run end-to-end with real BF16 conditioning (matching vf_moss_encode_text output dtype)
    // and advance(6) chunked yielding!
    let pos_cond = deterministic_vec(4 * text_in, 911, 0.25);
    let neg_cond = deterministic_vec(3 * text_in, 912, 0.25);
    let cond = MossConditioning::from_synthetic_bf16(
        &pos_cond,
        4,
        text_in as i32,
        Some((&neg_cond, 3, text_in as i32)),
    )
    .unwrap();
    let custom_sigmas = [1.0f32, 0.65, 0.25, 0.0];
    let req = MossRunRequest {
        sigmas: Some(&custom_sigmas),
        sampler: MossSampler::Euler,
        precision: DenoisePrecision::Exact,
        seed: 7,
        width: 16,
        height: 16,
        guidance: 3.0,
        skip_unconditional: None,
        noise: None,
        dump: None,
        loras: &layer,
    };

    let chunked_frame = {
        let mut run = model.start_run(&req, &cond).unwrap();
        loop {
            let p = run.advance(DEFAULT_MOSS_MAX_BLOCKS).unwrap();
            if p.done {
                assert!(p.vae_decoded);
                break;
            }
        }
        run.take_image_frame().unwrap()
    };
    let full_frame = {
        let mut run = model.start_run(&req, &cond).unwrap();
        let p = run.advance(usize::MAX).unwrap();
        assert!(p.done && p.vae_decoded);
        run.take_image_frame().unwrap()
    };
    assert_eq!(chunked_frame.rgb_u8, full_frame.rgb_u8);
    assert_eq!(
        chunked_frame
            .rgb_f32
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        full_frame
            .rgb_f32
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
    );

    // LoRA -> None: 0-ULP bitwise restore to original BF16 weights on both block & non-block layers.
    {
        let _lease_none = model.set_loras(&[]).unwrap();
    }
    assert_eq!(
        model.weight_dtype("layers.0.proj.qkv.weight").unwrap(),
        SafetensorsDType::BF16
    );
    assert_eq!(
        model.weight_dtype("text_embedder.proj.weight").unwrap(),
        SafetensorsDType::BF16
    );
    let (_, restored_te) = model.read_weight_f32("text_embedder.proj.weight").unwrap();
    let (_, restored_qkv) = model.read_weight_f32("layers.0.proj.qkv.weight").unwrap();
    assert_eq!(
        restored_te.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        orig_te.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
        restored_te.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        base_f32["text_embedder.proj.weight"]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        restored_qkv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        orig_qkv.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    #[cfg(target_os = "macos")]
    assert_eq!(count_resident_ubc_pages(&dit_path), 0);
}
