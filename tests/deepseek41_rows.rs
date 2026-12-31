use std::{
    fs::{self, File},
    io::Write,
    os::unix::fs::{FileExt, symlink},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use serde_json::{Value, json};
use vesperforge::{
    deepseek41_engram::{
        BOS_ID, COMPRESSED_VOCAB_SIZE, DeepSeek41EngramHasher, IMAGE_ID, LAYER_IDS, MULTIPLIERS,
        OFFSETS, PAD_ID, PRIMES, TABLE_ROWS, VOCAB_SIZE,
    },
    deepseek41_loader::{
        DeepSeek41Config, DeepSeek41Manifest, RowExtent, RowTableReader, RowTableSpec,
    },
    quant_config::Mode,
};

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "vf-deepseek41-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn high_rows_cross_pages_in_both_extents_and_scatter_in_order() {
    let scratch = Scratch::new();
    let near_end = TABLE_ROWS[0] - 1;
    let rows = [near_end, 0, 1 << 28, near_end, 0];
    let make_table = |table_id, marker: u8| {
        let extents = [(256, 16_384 - 128), (8, 16_384 - 4)]
            .map(|(bytes, base)| {
                let path = scratch.0.join(format!("{table_id}-{bytes}"));
                let file = File::create(&path).unwrap();
                let stride = bytes as u64;
                file.set_len(base + (near_end + 1) * stride).unwrap();
                for (i, row) in [near_end, 0, 1 << 28].into_iter().enumerate() {
                    let data: Vec<_> = (0..bytes)
                        .map(|col| marker.wrapping_add((bytes + i * 7 + col) as u8))
                        .collect();
                    file.write_all_at(&data, base + row * stride).unwrap();
                }
                RowExtent {
                    path,
                    base,
                    stride,
                    bytes,
                }
            })
            .into();
        RowTableSpec {
            table_id,
            rows: TABLE_ROWS[0],
            extents,
        }
    };
    let specs = [make_table(0, 21), make_table(1, 93)];
    let reference = |spec: &RowTableSpec| {
        let mut output = Vec::new();
        for row in rows {
            for extent in &spec.extents {
                let mut value = vec![0; extent.bytes];
                File::open(&extent.path)
                    .unwrap()
                    .read_exact_at(&mut value, extent.base + row * extent.stride)
                    .unwrap();
                output.extend(value);
            }
        }
        output
    };
    let reader = RowTableReader::with_cache_budget(&specs, 64 * 1024).unwrap();
    assert_eq!(reader.cache_bytes(), 0);
    reader.prefetch_deferred(0, 1, &rows).unwrap();
    assert_eq!(reader.pread_calls(), 0);
    assert_eq!(
        reader.fetch_rows_ordered(1, 0, &rows).unwrap(),
        reference(&specs[1])
    );
    let table_one_calls = reader.pread_calls();
    assert_eq!(table_one_calls, 6);
    reader.prefetch_deferred(1, 1, &rows).unwrap();
    assert_eq!(reader.pread_calls(), table_one_calls);
    reader.start_deferred(0, 1).unwrap();
    reader.start_deferred(1, 1).unwrap();
    assert_eq!(
        reader.fetch_rows_ordered(0, 1, &rows).unwrap(),
        reference(&specs[0])
    );
    assert_eq!(
        reader.fetch_rows_ordered(1, 1, &rows).unwrap(),
        reference(&specs[1])
    );
    assert_eq!(reader.pread_calls(), table_one_calls * 2);
    assert_eq!(
        reader.fetch_rows_ordered(0, 1, &rows).unwrap(),
        reference(&specs[0])
    );
    assert_eq!(reader.pread_calls(), table_one_calls * 2);

    let allocated = reader.cache_bytes();
    assert!((6 * 264..=64 * 1024).contains(&allocated));
    assert_eq!(reader.evict_to(0), allocated);
    assert_eq!(reader.cache_bytes(), 0);
    assert_eq!(reader.evict_to(512), 0);

    reader.prefetch_deferred(0, 2, &rows).unwrap();
    reader.cancel(0, 2);
    assert!(reader.start_deferred(0, 2).is_err());
    assert!(reader.fetch_rows_ordered(0, 2, &rows).is_err());
    assert_eq!(reader.pread_calls(), table_one_calls * 2);
    reader.prefetch_deferred(0, 3, &rows).unwrap();
    reader.prefetch_deferred(0, 4, &rows).unwrap();
    assert!(reader.start_deferred(0, 3).is_err());
    reader.prefetch(0, 4, &rows).unwrap();
    assert_eq!(
        reader.fetch_rows_ordered(0, 4, &rows).unwrap(),
        reference(&specs[0])
    );
    assert_eq!(reader.pread_calls(), table_one_calls * 3);
    assert_eq!(reader.cache_bytes(), 0);
    reader.prefetch(0, 5, &rows).unwrap();
    reader.cancel(0, 5);
    assert!(reader.fetch_rows_ordered(0, 5, &rows).is_err());
    assert!(reader.fetch_rows_ordered(0, 6, &[TABLE_ROWS[0]]).is_err());
    reader.prefetch_deferred(1, 7, &rows).unwrap();
    assert_eq!(reader.pread_calls(), table_one_calls * 3);
    reader.start_deferred(1, 7).unwrap();
    assert_eq!(
        reader.fetch_rows_ordered(1, 7, &rows).unwrap(),
        reference(&specs[1])
    );
    assert_eq!(reader.pread_calls(), table_one_calls * 4);

    let mut malformed = specs[0].clone();
    malformed.extents[0].base = u64::MAX - 8;
    assert!(RowTableReader::open(&[malformed]).is_err());
}

fn config() -> Value {
    json!({"text_config": {
        "engram_vocab_size": 16_000_000, "engram_compressed_vocab_size": 99_092,
        "engram_num_embeddings": TABLE_ROWS, "engram_layer_ids": LAYER_IDS, "engram_head_dim": 256,
        "engram_n_heads": 8, "engram_max_ngram_size": 4, "engram_pad_token_id": PAD_ID,
        "vocab_size": VOCAB_SIZE, "index_n_heads": 32, "num_hidden_layers": 40,
        "max_position_embeddings": 1_048_576, "compress_ratios": vec![0; 43],
        "rope_scaling": {"rope_type": "yarn", "factor": 16, "original_max_position_embeddings": 65_536}
    }})
}

#[test]
fn config_rejects_flattened_or_incompatible_training_defaults() {
    let parsed = config();
    let mut bad = parsed.clone();
    let entries = [
        ("/text_config/engram_vocab_size", json!(3968000)),
        ("/text_config/engram_compressed_vocab_size", json!(97065)),
        (
            "/text_config/engram_num_embeddings",
            json!([95232440, 95233972]),
        ),
        ("/text_config/index_n_heads", json!(64)),
        ("/text_config/rope_scaling/factor", json!(40)),
        (
            "/text_config/rope_scaling/original_max_position_embeddings",
            json!(32768),
        ),
        ("/text_config/compress_ratios", json!(vec![0; 42])),
    ];
    for (key, value) in entries {
        *bad.pointer_mut(key).unwrap() = value;
        assert!(
            DeepSeek41Config::parse(bad.to_string().as_bytes()).is_err(),
            "{key}"
        );
        *bad.pointer_mut(key).unwrap() = parsed.pointer(key).unwrap().clone();
    }
    assert!(DeepSeek41Config::parse(parsed["text_config"].to_string().as_bytes()).is_err());
}

type TensorFixture<'a> = (&'a str, &'a str, &'a [u64], u64);

fn write_header(path: &Path, tensors: &[TensorFixture<'_>]) {
    let mut offset = 0;
    let mut entries = serde_json::Map::new();
    for &(name, dtype, shape, bytes) in tensors {
        entries.insert(
            name.to_owned(),
            json!({
                "dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes]
            }),
        );
        offset += bytes;
    }
    let header = serde_json::to_vec(&entries).unwrap();
    let mut file = File::create(path).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(&header).unwrap();
    file.set_len(8 + header.len() as u64 + offset).unwrap();
}

fn manifest_fixture() -> Scratch {
    let scratch = Scratch::new();
    fs::create_dir(scratch.0.join("engram")).unwrap();
    fs::write(scratch.0.join("config.json"), config().to_string()).unwrap();
    let tensors: Vec<_> = [
        (
            "language_model.layers.1.engram.wkv.weight",
            "U32",
            &[25_600, 1_536][..],
            25_600 * 6_144,
        ),
        (
            "language_model.layers.1.engram.wkv.scales",
            "U8",
            &[25_600, 192],
            25_600 * 192,
        ),
        (
            "language_model.layers.14.engram.wkv.weight",
            "U32",
            &[25_600, 1_536],
            25_600 * 6_144,
        ),
        (
            "language_model.layers.14.engram.wkv.scales",
            "U8",
            &[25_600, 192],
            25_600 * 192,
        ),
        (
            "language_model.layers.0.attn.wo_a.weight",
            "BF16",
            &[2, 32],
            128,
        ),
        (
            "language_model.layers.1.attn.wo_a.weight",
            "BF16",
            &[2, 32],
            128,
        ),
        ("language_model.mtp.0.norm.weight", "BF16", &[2], 4),
        ("vision_tower.norm.weight", "BF16", &[2], 4),
        ("aligner.norm.weight", "BF16", &[2], 4),
    ]
    .into();
    write_header(&scratch.0.join("model.safetensors"), &tensors);
    let index: serde_json::Map<_, _> = tensors
        .iter()
        .map(|(name, _, _, _)| ((*name).to_owned(), json!("model.safetensors")))
        .collect();
    fs::write(
        scratch.0.join("model.safetensors.index.json"),
        json!({"weight_map": index}).to_string(),
    )
    .unwrap();

    for (layer, rows) in LAYER_IDS.into_iter().zip(TABLE_ROWS) {
        let shape = [rows, 256];
        let scale_shape = [rows, 8];
        let weights = format!("layers.{layer}.engram.embed.weight");
        let scales = format!("layers.{layer}.engram.embed.scale");
        let projection = format!("layers.{layer}.engram.wkv.weight");
        let projection_scale = format!("layers.{layer}.engram.wkv.scale");
        write_header(
            &scratch.0.join(format!("engram/{layer}.safetensors")),
            &[
                (&weights, "F8_E4M3", &shape, rows * 256),
                (&scales, "F8_E8M0", &scale_shape, rows * 8),
                (&projection, "F8_E4M3", &[25_600, 6_144], 25_600 * 6_144),
                (&projection_scale, "F8_E8M0", &[800, 192], 800 * 192),
            ],
        );
    }
    scratch
}

#[test]
fn manifest_adopts_only_the_packed_projection_and_validates_nested_paths() {
    let scratch = manifest_fixture();
    let manifest = DeepSeek41Manifest::inspect(&scratch.0, false).unwrap();
    let expected_backbone = 2 * 25_600 * (6_144 + 192) + 256;
    assert_eq!(manifest.resident_bytes(false), expected_backbone);
    assert_eq!(
        manifest.quantization("layers.1.engram.wkv").unwrap().mode,
        Mode::Mxfp8
    );
    assert!(!manifest.tensors().contains_key("layers.1.engram.wkv.scale"));
    let expected_tables = TABLE_ROWS.iter().sum::<u64>() * 264;
    assert_eq!(manifest.streamable_table_bytes().disk, expected_tables);
    assert_eq!(manifest.streamable_table_bytes().resident, expected_tables);
    assert_eq!(
        manifest.device_projection_bytes(false, true, 13),
        expected_backbone + expected_tables + 13
    );
    assert_eq!(
        manifest.engram_table_specs().map(|spec| spec.rows),
        TABLE_ROWS
    );
    let files: Vec<_> = manifest
        .adopted_files()
        .iter()
        .map(|file| {
            file.strip_prefix(scratch.0.canonicalize().unwrap())
                .unwrap()
                .to_path_buf()
        })
        .collect();
    assert_eq!(
        files,
        [
            "engram/1.safetensors",
            "engram/14.safetensors",
            "model.safetensors"
        ]
        .map(PathBuf::from)
    );
    assert_eq!(
        DeepSeek41Manifest::inspect(&scratch.0, true)
            .unwrap()
            .resident_bytes(false),
        expected_backbone + 4
    );

    let index = scratch.0.join("model.safetensors.index.json");
    let original = fs::read(&index).unwrap();
    for path in ["engram/../model.safetensors", "/model.safetensors"] {
        fs::write(&index, json!({"weight_map": {"fake": path}}).to_string()).unwrap();
        let err = DeepSeek41Manifest::inspect(&scratch.0, false).unwrap_err();
        assert!(err.contains("invalid relative checkpoint path"), "{err}");
    }
    fs::write(&index, original).unwrap();
    let outside = Scratch::new();
    let escaped = outside.0.join("escaping.safetensors");
    write_header(&escaped, &[]);
    symlink(escaped, scratch.0.join("engram/escaping.safetensors")).unwrap();
    assert!(
        DeepSeek41Manifest::inspect(&scratch.0, false)
            .unwrap_err()
            .contains("escapes root")
    );
    fs::remove_file(scratch.0.join("engram/escaping.safetensors")).unwrap();

    // Unindexed checkpoints read `model.safetensors` only, and dangling unused
    // links under `engram/` do not block loading.
    fs::remove_file(&index).unwrap();
    symlink("missing-root.safetensors", scratch.0.join("unused.safetensors")).unwrap();
    symlink("missing-engram.safetensors", scratch.0.join("engram/unused.safetensors")).unwrap();
    let unindexed = DeepSeek41Manifest::inspect(&scratch.0, false).unwrap();
    assert_eq!(unindexed.resident_bytes(false), expected_backbone);
}

#[test]
fn manifest_rejects_block_scales_under_the_mlx_row_group_name() {
    let scratch = manifest_fixture();
    let sidecar = scratch.0.join("engram/1.safetensors");
    let rows = TABLE_ROWS[0];
    write_header(
        &sidecar,
        &[
            (
                "layers.1.engram.embed.weight",
                "F8_E4M3",
                &[rows, 256],
                rows * 256,
            ),
            (
                "layers.1.engram.embed.scale",
                "F8_E8M0",
                &[rows, 8],
                rows * 8,
            ),
            (
                "layers.1.engram.wkv.scales",
                "F8_E8M0",
                &[800, 192],
                800 * 192,
            ),
        ],
    );
    assert!(
        DeepSeek41Manifest::inspect(&scratch.0, false)
            .unwrap_err()
            .contains("unexpected Engram layout")
    );
}

#[test]
fn woa8_accounts_only_bit_exact_layers_that_pass_output_parity() {
    let scratch = manifest_fixture();
    let mut manifest = DeepSeek41Manifest::inspect(&scratch.0, false).unwrap();
    let baseline = manifest.resident_bytes(false);
    assert_eq!(manifest.woa8_candidate_bytes(), baseline - 124);
    let row: Vec<_> = [
        0x3f80u16, 0xbf80, 0x0000, 0x8000, 0x3f00, 0x3fc0, 0x3e80, 0x4000,
    ]
    .into_iter()
    .flat_map(u16::to_le_bytes)
    .cycle()
    .take(128)
    .collect();
    let encoded = manifest.woa8_reencode_layer(0, &row, 2, 32).unwrap();
    assert_eq!(encoded.shape(), [2, 32]);
    assert_eq!(
        &encoded.weight_codes()[..8],
        &[112, 240, 0, 128, 104, 116, 96, 120]
    );
    assert_eq!(encoded.scale_codes(), [120, 120]);
    assert_eq!(manifest.resident_bytes(true), baseline);
    assert!(!manifest.adopt_woa8_layer(&encoded, false));
    assert_eq!(manifest.resident_bytes(true), baseline);
    assert!(manifest.adopt_woa8_layer(&encoded, true));
    assert_eq!(manifest.resident_bytes(true), baseline - 62);

    let mut changed = row.clone();
    changed[0] ^= 1;
    assert!(manifest.woa8_reencode_layer(1, &changed, 2, 32).is_none());
    assert_eq!(manifest.resident_bytes(true), baseline - 62);
}

#[test]
fn woa8_accounts_mtp_stages_and_clears_on_drop_mtp() {
    let scratch = manifest_fixture();
    let mut cfg = config();
    cfg["text_config"]["num_nextn_predict_layers"] = json!(1);
    cfg["text_config"]["dspark_block_size"] = json!(4);
    cfg["text_config"]["dspark_noise_token_id"] = json!(3);
    cfg["text_config"]["dspark_target_layer_ids"] = json!([1, 14]);
    fs::write(scratch.0.join("config.json"), cfg.to_string()).unwrap();

    let mtp_tensors: [TensorFixture<'_>; 1] = [
        ("language_model.mtp.0.attn.wo_a.weight", "BF16", &[2, 32], 128),
    ];
    write_header(&scratch.0.join("mtp.safetensors"), &mtp_tensors);
    let index_path = scratch.0.join("model.safetensors.index.json");
    let mut index: Value = serde_json::from_slice(&fs::read(&index_path).unwrap()).unwrap();
    index["weight_map"].as_object_mut().unwrap().insert(
        "language_model.mtp.0.attn.wo_a.weight".to_owned(),
        json!("mtp.safetensors"),
    );
    fs::write(&index_path, index.to_string()).unwrap();

    let mut manifest = DeepSeek41Manifest::inspect(&scratch.0, true).unwrap();
    let baseline = manifest.resident_bytes(false);
    // 2 trunk layers (62 bytes each) + 1 MTP stage (62 bytes) = 186 bytes.
    assert_eq!(manifest.woa8_candidate_bytes(), baseline - 186);

    let row: Vec<_> = [
        0x3f80u16, 0xbf80, 0x0000, 0x8000, 0x3f00, 0x3fc0, 0x3e80, 0x4000,
    ]
    .into_iter()
    .flat_map(u16::to_le_bytes)
    .cycle()
    .take(128)
    .collect();
    let encoded = manifest.woa8_reencode_mtp(0, &row, 2, 32).unwrap();
    assert_eq!(encoded.shape(), [2, 32]);
    assert!(manifest.adopt_woa8_layer(&encoded, true));
    assert_eq!(manifest.resident_bytes(true), baseline - 62);

    manifest.drop_mtp();
    let trunk_only = DeepSeek41Manifest::inspect(&scratch.0, false).unwrap();
    assert_eq!(manifest.resident_bytes(true), trunk_only.resident_bytes(false));
    assert_eq!(manifest.woa8_candidate_bytes(), trunk_only.woa8_candidate_bytes());
}

#[test]
fn woa8_skips_non_bf16_mtp_wo_a_without_error() {
    let scratch = manifest_fixture();
    let mut cfg = config();
    cfg["text_config"]["num_nextn_predict_layers"] = json!(1);
    cfg["text_config"]["dspark_block_size"] = json!(4);
    cfg["text_config"]["dspark_noise_token_id"] = json!(3);
    cfg["text_config"]["dspark_target_layer_ids"] = json!([1, 14]);
    fs::write(scratch.0.join("config.json"), cfg.to_string()).unwrap();

    let mtp_tensors: [TensorFixture<'_>; 1] = [
        ("language_model.mtp.0.attn.wo_a.weight", "F16", &[2, 32], 128),
    ];
    write_header(&scratch.0.join("mtp.safetensors"), &mtp_tensors);
    let index_path = scratch.0.join("model.safetensors.index.json");
    let mut index: Value = serde_json::from_slice(&fs::read(&index_path).unwrap()).unwrap();
    index["weight_map"].as_object_mut().unwrap().insert(
        "language_model.mtp.0.attn.wo_a.weight".to_owned(),
        json!("mtp.safetensors"),
    );
    fs::write(&index_path, index.to_string()).unwrap();

    let manifest = DeepSeek41Manifest::inspect(&scratch.0, true).unwrap();
    let trunk_only = DeepSeek41Manifest::inspect(&scratch.0, false).unwrap();
    // F16 mtp.0.attn.wo_a (128 B) + mtp.0.norm (4 B) are counted in resident_bytes,
    // while WOA8 savings come only from the 2 trunk layers (124 B total, 0 from F16 MTP).
    assert_eq!(manifest.resident_bytes(false), trunk_only.resident_bytes(false) + 128 + 4);
    assert_eq!(manifest.woa8_candidate_bytes(), manifest.resident_bytes(false) - 124);
    assert!(manifest.woa8_reencode_mtp(0, &vec![0u8; 128], 2, 32).is_none());
}

// Values recorded from the reference tokenizer and hash layout.
const EXACT_MULTIPLIERS: [[i64; 4]; 2] = [
    [
        76632096046245,
        4839876093313,
        35959672319349,
        73987337458391,
    ],
    [
        67716810739261,
        51510806800915,
        30921347202721,
        82619226485591,
    ],
];
const EXACT_PRIMES: [[u64; 24]; 2] = [
    [
        16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183, 16000189,
        16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321, 16000339, 16000381,
        16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
    ],
    [
        16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627, 16000667,
        16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769, 16000781, 16000799,
        16000813, 16000819, 16000841, 16000877, 16000879, 16000889,
    ],
];
const EXACT_OFFSETS: [[u64; 25]; 2] = [
    [
        0, 16000057, 32000136, 48000217, 64000314, 80000435, 96000564, 112000697, 128000880,
        144001069, 160001276, 176001487, 192001740, 208002017, 224002306, 240002613, 256002934,
        272003273, 288003654, 304004047, 320004446, 336004849, 352005258, 368005705, 384006168,
    ],
    [
        0, 16000477, 32000964, 48001463, 64001970, 80002481, 96003054, 112003663, 128004290,
        144004957, 160005626, 176006319, 192007016, 208007727, 224008456, 240009215, 256009984,
        272010765, 288011564, 304012377, 320013196, 336014037, 352014914, 368015793, 384016682,
    ],
];

#[test]
fn engram_hash_matches_reference_across_boundaries_and_chunks() {
    let edge_pieces = [
        ("bos", "<BOS>"),
        ("eos", "<EOS>"),
        ("pad", "<PAD>"),
        ("accent", "É"),
        ("e", "e"),
        ("ws", " \t"),
        ("space", " "),
        ("raw byte a", "�"),
        ("raw byte b", "�"),
        ("newline", "\n"),
        ("raw control", "\u{0085}"),
    ];
    let duplicates = 3;
    let mut pieces: Vec<_> = (0..VOCAB_SIZE)
        .map(|id| {
            let (piece, decoded) = if let Some(&(piece, decoded)) = edge_pieces.get(id) {
                (piece.to_owned(), decoded.to_owned())
            } else if id < COMPRESSED_VOCAB_SIZE as usize + duplicates {
                (format!("token-{id}"), format!("token-{id}"))
            } else {
                (format!("duplicate-{id}"), "e".to_owned())
            };
            (id as u32, piece, decoded)
        })
        .collect();
    pieces.reverse();
    let hasher = DeepSeek41EngramHasher::from_tokenizer_pieces(&pieces).unwrap();
    assert_eq!(
        &hasher.token_map()[..11],
        &[0, 1, 2, 3, 3, 4, 4, 5, 6, 4, 7]
    );
    assert_eq!(hasher.token_map().iter().copied().max().unwrap(), 99_091);
    assert_eq!(MULTIPLIERS, EXACT_MULTIPLIERS);
    assert_eq!(PRIMES, EXACT_PRIMES);
    for (table, layer) in LAYER_IDS.into_iter().enumerate() {
        assert_eq!(OFFSETS[table][..], EXACT_OFFSETS[table][..24]);
        assert_eq!(TABLE_ROWS[table], EXACT_OFFSETS[table][24]);
        let tokens = [7, BOS_ID, 3, 11, IMAGE_ID, 7, 8, 3, 5, 6, 10];
        let image = [
            false, false, false, false, false, false, false, false, true, false, false,
        ];
        // Compressed IDs, newest to oldest, with masking applied ahead of the XOR.
        let window = [
            [5, 2, 2, 2],
            [0, 2, 2, 2],
            [3, 0, 2, 2],
            [8, 3, 0, 2],
            [2, 2, 2, 2],
            [5, 2, 2, 2],
            [6, 5, 2, 2],
            [3, 6, 5, 2],
            [2, 2, 2, 2],
            [4, 2, 2, 2],
            [7, 4, 2, 2],
        ];
        let expected: Vec<_> = window
            .into_iter()
            .map(|ids| {
                let terms =
                    std::array::from_fn::<_, 4, _>(|i| ids[i] * EXACT_MULTIPLIERS[table][i]);
                std::array::from_fn(|head| {
                    let hash = terms[..head / 8 + 2]
                        .iter()
                        .copied()
                        .reduce(|a, b| a ^ b)
                        .unwrap();
                    EXACT_OFFSETS[table][head] + (hash % EXACT_PRIMES[table][head] as i64) as u64
                })
            })
            .collect();
        assert_eq!(
            hasher.hash_rows(layer, &tokens, [None; 3], &image),
            expected
        );
        for split in 0..=tokens.len() {
            let mut history = [None; 3];
            for (&id, &is_image) in tokens[..split].iter().zip(&image) {
                history.rotate_left(1);
                history[2] = (!is_image && id != IMAGE_ID).then_some(id);
            }
            let mut actual = hasher.hash_rows(layer, &tokens[..split], [None; 3], &image[..split]);
            actual.extend(hasher.hash_rows(layer, &tokens[split..], history, &image[split..]));
            assert_eq!(actual, expected);
        }
    }
}

#[test]
#[ignore = "requires external weights"]
fn checkpoint_header_matches_reference() {
    let path = std::env::var_os("VF_DEEPSEEK41_HEADER_FIXTURE")
        .expect("set VF_DEEPSEEK41_HEADER_FIXTURE to the checkpoint directory");
    let path = PathBuf::from(path);
    let without_draft = DeepSeek41Manifest::inspect(&path, false).unwrap();
    let with_draft = DeepSeek41Manifest::inspect(&path, true).unwrap();
    assert_eq!(without_draft.resident_bytes(false), 215_197_128_128);
    assert_eq!(without_draft.woa8_candidate_bytes(), 213_896_893_888);
    assert_eq!(with_draft.resident_bytes(false), 223_244_614_472);
    assert_eq!(without_draft.streamable_table_bytes().disk, 202_758_032_400);
    assert_eq!(
        without_draft
            .adopted_files()
            .iter()
            .filter(|p| p.parent().unwrap().ends_with("engram"))
            .count(),
        2
    );
}

#[test]
#[ignore = "requires external weights"]
fn checkpoint_tokenizer_matches_reference() {
    let path = std::env::var_os("VF_DEEPSEEK41_TOKENIZER_FIXTURE")
        .expect("set VF_DEEPSEEK41_TOKENIZER_FIXTURE to the tokenizer file");
    let tokenizer = tokenizers::Tokenizer::from_file(path).unwrap();
    let pieces = (0..VOCAB_SIZE as u32)
        .map(|id| {
            (
                id,
                tokenizer.id_to_token(id).unwrap(),
                tokenizer.decode(&[id], false).unwrap(),
            )
        })
        .collect::<Vec<_>>();
    let hasher = DeepSeek41EngramHasher::from_tokenizer_pieces(&pieces).unwrap();
    assert_eq!(hasher.token_map().len(), VOCAB_SIZE);
    assert_eq!(hasher.token_map()[PAD_ID as usize], PAD_ID);
}
