use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Write,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};
use vesperforge::ernie55_loader::{
    DType, Ernie55Config, Ernie55Manifest, Owner, Projection, checkpoint_layout,
    estimate_memory_bytes,
};

#[path = "support/ernie55.rs"]
mod fixture;
use fixture::CONFIG;

#[test]
fn validates_every_config_field_and_rejects_unsupported_combinations() {
    let parsed = Ernie55Config::parse(CONFIG.as_bytes()).unwrap();
    assert_eq!(parsed.max_position_embeddings, 1_048_576);
    assert_eq!(parsed.compress_ratios.len(), 43);
    let golden: Value = serde_json::from_str(CONFIG).unwrap();
    assert_eq!(golden.as_object().unwrap().len(), 98);
    for field in golden.as_object().unwrap().keys() {
        let mut config = golden.clone();
        config.as_object_mut().unwrap().remove(field);
        let err = Ernie55Config::parse(config.to_string().as_bytes()).unwrap_err();
        assert!(err.contains(field), "{err}");
    }
    for (object, key) in [
        ("rope_scaling", "factor"),
        ("quantization_config", "expert_dtype"),
    ] {
        let mut config = golden.clone();
        config[object][key] = json!("unsupported");
        let err = Ernie55Config::parse(config.to_string().as_bytes()).unwrap_err();
        assert!(err.contains(key) || err.contains("invalid type"), "{err}");
    }
    for (key, value) in [
        ("architectures", json!(["Wrong"])),
        ("compress_ratios", json!([128, 128])),
        ("dspark_target_layer_ids", json!([39, 41, 42])),
        ("multimax", json!("off")),
        ("max_position_embeddings", json!(0)),
    ] {
        let mut config = golden.clone();
        config[key] = value;
        let err = Ernie55Config::parse(config.to_string().as_bytes()).unwrap_err();
        assert!(err.contains(key), "{err}");
    }
}

#[test]
fn budget_matches_the_checkpoint_bytes_and_per_stream_cache() {
    for (tokens, streams, expected) in [
        (200_000, 1, 167_656_021_768),
        (200_000, 4, 172_976_289_544),
        (1_048_576, 1, 175_075_989_256),
        (1_048_576, 4, 202_656_159_496),
    ] {
        assert_eq!(
            estimate_memory_bytes(tokens, streams, true).unwrap(),
            expected
        );
        assert_eq!(
            estimate_memory_bytes(tokens, streams, false).unwrap(),
            expected - 11_031_006_620 - streams as u64 * 3 * 128 * 512 * 2
        );
    }
    assert!(estimate_memory_bytes(usize::MAX, usize::MAX, true).is_err());
}

#[test]
fn layout_keeps_expert_and_global_namespaces_distinct() {
    let main = checkpoint_layout(false);
    let sidecar = checkpoint_layout(true);
    assert_eq!(main.len(), 140_457);
    assert_eq!(sidecar.len(), 12);
    assert_eq!(
        main.values()
            .map(|tensor| tensor.bytes() as u64)
            .sum::<u64>(),
        165_882_599_176
    );
    assert_eq!(
        sidecar.values().map(|tensor| tensor.bytes()).sum::<usize>(),
        3_146_496
    );
    assert!(sidecar.keys().all(|key| !main.contains_key(key)));
    for (key, owner, dtype, shape) in [
        (
            "model.layers.1.self_attn.linear_o_group_proj",
            Owner::Trunk(1),
            DType::Fp8,
            &[8192, 4096][..],
        ),
        (
            "model.layers.1.self_attn.linear_o_group_proj_scale_inv",
            Owner::Trunk(1),
            DType::F32,
            &[64, 32],
        ),
        (
            "model.layers.7.self_attn.kv_a_proj_with_mqa.weight_scale_inv",
            Owner::Trunk(7),
            DType::F32,
            &[5, 32],
        ),
        (
            "model.layers.1.self_attn.core_attention.attn_sink",
            Owner::Trunk(1),
            DType::F32,
            &[64],
        ),
        (
            "model.layers.7.self_attn.core_attention.softmax_offset",
            Owner::Trunk(7),
            DType::Bf16,
            &[64],
        ),
        (
            "model.mhc_contract.hc_head_fn",
            Owner::TrunkGlobal,
            DType::F32,
            &[16384, 4],
        ),
        (
            "model.mtp.mhc_contract.hc_head_fn",
            Owner::DraftGlobal,
            DType::F32,
            &[16384, 4],
        ),
        (
            "model.lm_head.multimax_ts",
            Owner::TrunkGlobal,
            DType::Bf16,
            &[4],
        ),
        (
            "model.mtp.2.block_sparse_moe.experts.511.w2.weight_scale_inv",
            Owner::Draft(2),
            DType::E8m0,
            &[2048, 64],
        ),
    ] {
        let spec = &main[key];
        assert_eq!(
            (spec.owner, spec.dtype, spec.shape.as_slice()),
            (owner, dtype, shape)
        );
    }
}

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "vesperforge-ernie55-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        fs::write(path.join("config.json"), CONFIG).unwrap();
        Self(path)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_shard(path: &Path, header: &[u8], payload_len: u64) {
    let mut file = File::create(path).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(header).unwrap();
    file.set_len(8 + header.len() as u64 + payload_len).unwrap();
}

fn check_error(path: &Path, expected: &str) {
    let error = Ernie55Manifest::inspect(path)
        .err()
        .expect("must reject invalid checkpoint");
    assert!(error.contains(expected), "{error}");
}

#[test]
fn inspects_a_128_shard_checkpoint_and_validates_the_optional_sidecar() {
    let fixture = Fixture::new();
    let path = &fixture.0;
    let layout = checkpoint_layout(false);
    let mut weights = BTreeMap::new();
    let mut shards: Vec<BTreeMap<&str, Value>> = vec![BTreeMap::new(); 128];
    let mut lengths = [0_u64; 128];
    for (index, (name, spec)) in layout.iter().enumerate() {
        let shard = index % 128;
        weights.insert(name, format!("model-{:05}-of-00128.safetensors", shard + 1));
        let start = lengths[shard];
        lengths[shard] += spec.bytes() as u64;
        shards[shard].insert(
            name,
            json!({
                "dtype": spec.dtype.tag(),
                "shape": spec.shape,
                "data_offsets": [start, lengths[shard]],
            }),
        );
    }
    let total_size = 165_882_599_176_u64;
    let index_path = path.join("model.safetensors.index.json");
    let index = json!({"metadata": {"total_size": total_size}, "weight_map": weights});
    fs::write(&index_path, index.to_string()).unwrap();
    for (shard, header) in shards.iter().enumerate() {
        write_shard(
            &path.join(format!("model-{:05}-of-00128.safetensors", shard + 1)),
            &serde_json::to_vec(header).unwrap(),
            lengths[shard],
        );
    }
    let packed = [0x80, 0x12, 0xef, 0x7b];
    let ue8m0 = [0xe7, 0x00, 0xff, 0x7f];
    for (expert, sample) in [(0, packed), (511, ue8m0)] {
        for (suffix, payload) in [("weight", sample), ("weight_scale_inv", sample)] {
            let key = format!("model.layers.1.block_sparse_moe.experts.{expert}.w1.{suffix}");
            let name = index["weight_map"][&key].as_str().unwrap();
            let shard: usize = name[6..11].parse::<usize>().unwrap() - 1;
            let header = serde_json::to_vec(&shards[shard]).unwrap();
            let offset = 8
                + header.len() as u64
                + shards[shard][key.as_str()]["data_offsets"][0]
                    .as_u64()
                    .unwrap();
            File::options()
                .write(true)
                .open(path.join(name))
                .unwrap()
                .write_all_at(&payload, offset)
                .unwrap();
        }
    }

    let manifest = Ernie55Manifest::inspect(path).unwrap();
    assert_eq!(manifest.tensors().len(), layout.len());
    let mut delivered = 0;
    let result = manifest.stream_expert_banks(
        |bank| {
            delivered += 1;
            assert_eq!(
                (bank.owner, bank.projection),
                (Owner::Trunk(1), Projection::Gate)
            );
            assert_eq!(bank.weight_shape, [512, 2048, 256]);
            assert_eq!(bank.scale_shape, [512, 2048, 64]);
            assert_eq!(bank.weights[0], u32::from_le_bytes(packed));
            assert_eq!(&bank.scales[..4], &packed);
            assert_eq!(bank.weights[511 * 2048 * 256], u32::from_le_bytes(ue8m0));
            assert_eq!(&bank.scales[511 * 2048 * 64..][..4], &ue8m0);
            Err("first bank verified".into())
        },
        None,
    );
    assert_eq!(result.unwrap_err(), "first bank verified");
    assert_eq!(delivered, 1);
    let mut output = [1; 8];
    manifest
        .read_tensor_into("model.lm_head.multimax_ts", &mut output)
        .unwrap();
    assert_eq!(output, [0; 8]);

    fs::create_dir(path.join("flashindexer")).unwrap();
    let sidecar_path = path.join("flashindexer/flashindexer.safetensors");
    let mut end = 0;
    let sidecar: BTreeMap<_, _> = checkpoint_layout(true)
        .into_iter()
        .map(|(name, spec)| {
            let start = end;
            end += spec.bytes() as u64;
            (
                name,
                json!({"dtype":"BF16", "shape":spec.shape, "data_offsets":[start,end]}),
            )
        })
        .collect();
    write_shard(&sidecar_path, &serde_json::to_vec(&sidecar).unwrap(), end);
    let manifest = Ernie55Manifest::inspect(path).unwrap();
    assert_eq!(manifest.tensors().len(), 140_469);
    assert_eq!(
        manifest.tensors()["model.layers.7.self_attn.core_attention.indexer.flashindexer_bias"]
            .spec
            .owner,
        Owner::FlashIndexer(7)
    );

    let mut missing = index.clone();
    missing["weight_map"]
        .as_object_mut()
        .unwrap()
        .remove("model.lm_head.multimax_ts");
    fs::write(&index_path, missing.to_string()).unwrap();
    check_error(path, "index is missing model.lm_head.multimax_ts");
    let duplicate = index.to_string().replace(
        "\"weight_map\":{",
        "\"weight_map\":{\"lm_head.weight\":\"model-00001-of-00128.safetensors\",",
    );
    fs::write(&index_path, duplicate).unwrap();
    check_error(path, "duplicate key lm_head.weight");
    fs::write(&index_path, index.to_string()).unwrap();

    let shard_path = path.join("model-00001-of-00128.safetensors");
    let mut bad_header = shards[0].clone();
    bad_header.get_mut("lm_head.weight").unwrap()["shape"] = json!([4096, 201216]);
    write_shard(
        &shard_path,
        &serde_json::to_vec(&bad_header).unwrap(),
        lengths[0],
    );
    check_error(path, "expected Bf16 [201216, 4096]");
    let mut bad_header = shards[0].clone();
    bad_header.get_mut("lm_head.weight").unwrap()["dtype"] = json!("F32");
    write_shard(
        &shard_path,
        &serde_json::to_vec(&bad_header).unwrap(),
        lengths[0],
    );
    check_error(path, "got F32 [201216, 4096]");

    let duplicate_entry = serde_json::to_string(&shards[0]).unwrap().replacen(
        '{',
        &format!("{{\"lm_head.weight\":{},", shards[0]["lm_head.weight"]),
        1,
    );
    write_shard(&shard_path, duplicate_entry.as_bytes(), lengths[0]);
    check_error(path, "duplicate key lm_head.weight");

    let sidecar_key = "model.layers.7.self_attn.core_attention.indexer.flashindexer_bias";
    let mut output = [0; 128];
    manifest.read_tensor_into(sidecar_key, &mut output).unwrap();
    File::options()
        .append(true)
        .open(&sidecar_path)
        .unwrap()
        .write_all(&[0])
        .unwrap();
    assert!(
        manifest
            .read_tensor_into(sidecar_key, &mut output)
            .unwrap_err()
            .contains("shard changed")
    );
}

/// Verify independent official index and header receipts when available locally.
#[test]
#[ignore = "requires official index and sparse receipt files"]
fn official_catalog_matches_all_129_shards() {
    let path = std::env::var_os("ERNIE55_RECEIPT_CHECKPOINT").expect("set receipt checkpoint path");
    let manifest = Ernie55Manifest::inspect(Path::new(&path)).unwrap();
    assert_eq!(manifest.tensors().len(), 140_469);
    let tensor = &manifest.tensors()["model.layers.1.block_sparse_moe.experts.0.w1.weight"];
    assert_eq!(tensor.spec.expert.unwrap().projection, Projection::Gate);
    assert_eq!(tensor.spec.dtype, DType::I8);
}
