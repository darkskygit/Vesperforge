#[path = "support/bailing.rs"]
mod bailing_support;

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use serde_json::json;
use bailing_support::{
    air_prod_config, flash_prod_config, mini_streaming_config, BailingFixture, SyntheticShard,
};
use vesperforge::bailing_loader::{
    read_tensor_bytes, validate_fp8_scales, BailingConfig, BailingManifest, BailingTensor,
    BailingVariant, ExpertProjection,
};
use vesperforge::bailing_quant::{
    dequantize_affine_g64, dequantize_fp8_block, estimate_budget, quantization_error,
    quantize_affine_g64, quantize_fp8_to_affine_g64, spine_native_bytes, BailingQuantPlan,
    BailingQuantProfile, CALIBRATED_AIR_1M_CEILING, CALIBRATED_FLASH_CEILING, GIB,
    HOST_CEILING_64G, SAFE_WIRED_CEILING_256G,
};
use vesperforge::dialect::{
    Codec, ControlIds, Dialect, DialectKind, HistoryItem, RenderOptions, ToolDef,
};
use vesperforge::protocol::StopReason;
use vesperforge::stream_parser::{ParserConfig, Step, StreamParser};

struct ByteCodec;

impl Codec for ByteCodec {
    fn encode_text(&self, text: &str) -> Vec<u32> {
        text.as_bytes().iter().map(|&b| b as u32).collect()
    }

    fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().filter(|&&id| id < 256).map(|&id| id as u8).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn bailing_dialect(with_control_think: bool) -> Dialect {
    let ids = ControlIds::resolve(
        DialectKind::Bailing,
        |tok| match tok {
            "<|role_end|>" => Some(156895),
            "<think>" if with_control_think => Some(156901),
            "</think>" if with_control_think => Some(156902),
            _ => None,
        },
        &[156895],
    )
    .unwrap();
    Dialect::new(DialectKind::Bailing, ids).unwrap()
}

fn encode_fp8_e4m3(val: f32) -> u8 {
    if val == 0.0 {
        return 0;
    }
    let sign = u8::from(val.is_sign_negative()) << 7;
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for bits in 1..0x7fu8 {
        let code = sign | bits;
        if let Some(decoded) = vesperforge::bailing_quant::decode_fp8_e4m3(code) {
            let err = (decoded - val).abs();
            if err < best_err {
                best_err = err;
                best = code;
            }
        }
    }
    best
}

#[test]
fn config_differentiates_air_and_flash_and_detects_swiglu_limits() {
    let air_val = air_prod_config();
    let flash_val = flash_prod_config();
    assert!(BailingConfig::recognizes(&air_val));
    assert!(BailingConfig::recognizes(&flash_val));
    assert!(!BailingConfig::recognizes(&json!({"model_type": "deepseek_v41"})));

    let air = BailingConfig::from_value(&air_val).unwrap();
    let flash = BailingConfig::from_value(&flash_val).unwrap();

    assert_eq!(air.variant, BailingVariant::Air);
    assert_eq!(air.q_lora_rank, None);
    assert_eq!(air.layer_group_size, 6);
    assert_eq!(air.first_k_dense_replace, 2);
    assert_eq!(air.kda_layer_count(), 35);
    assert_eq!(air.mla_layer_count(false), 7);
    assert_eq!(air.mla_layer_count(true), 8);
    assert_eq!(air.routed_swiglu_limit(34), 0.0);
    assert_eq!(air.routed_swiglu_limit(35), 4.0);
    assert_eq!(air.shared_swiglu_limit(34), 5.0);
    assert_eq!(air.shared_swiglu_limit(40), 7.0);

    assert_eq!(flash.variant, BailingVariant::Flash);
    assert_eq!(flash.q_lora_rank, Some(1536));
    assert_eq!(flash.layer_group_size, 8);
    assert_eq!(flash.first_k_dense_replace, 4);
    assert_eq!(flash.kda_layer_count(), 63);
    assert_eq!(flash.mla_layer_count(false), 9);
    assert_eq!(flash.mla_layer_count(true), 9);
    assert_eq!(flash.routed_swiglu_limit(63), 0.0);
    for layer in 64..=71 {
        assert_eq!(flash.routed_swiglu_limit(layer), 10.0);
        assert_eq!(flash.shared_swiglu_limit(layer), 10.0);
    }
    assert_eq!(flash.routed_swiglu_limit(72), 0.0);
    assert_eq!(flash.rope_theta, 6_000_000.0);
}

#[test]
fn flash_patches_missing_swiglu_limit_for_layers_64_to_71() {
    let mut raw = flash_prod_config();
    raw["text_config"]["expert_swiglu_limit_list"] = json!(vec![0.0f32; 72]);
    raw["text_config"]["share_expert_swiglu_limit_list"] = json!(vec![0.0f32; 72]);
    let cfg = BailingConfig::from_value(&raw).unwrap();
    for layer in 64..=71 {
        assert_eq!(cfg.routed_swiglu_limit(layer), 10.0);
        assert_eq!(cfg.shared_swiglu_limit(layer), 10.0);
    }

    raw["text_config"].as_object_mut().unwrap().remove("expert_swiglu_limit_list");
    raw["text_config"].as_object_mut().unwrap().remove("share_expert_swiglu_limit_list");
    let cfg2 = BailingConfig::from_value(&raw).unwrap();
    for layer in 64..=71 {
        assert_eq!(cfg2.routed_swiglu_limit(layer), 10.0);
        assert_eq!(cfg2.shared_swiglu_limit(layer), 10.0);
    }
}

#[test]
fn yarn_1m_expansion_preserves_baseline_rotary_attention_scale() {
    let mut air = BailingConfig::from_value(&air_prod_config()).unwrap();
    assert_eq!(air.num_experts_per_tok, 8);
    assert_eq!(air.n_group, 8);
    let baseline_qk = air.qk_attention_scale();
    assert_eq!(air.rotary_attention_scale(), 1.0);
    for requested in [0, 8192, 200_000, 262_144] {
        air.apply_runtime_context(requested).unwrap();
        assert!(air.rope_scaling.is_none());
        assert_eq!(air.max_position_embeddings, 262_144);
    }
    air.apply_runtime_context(262_145).unwrap();
    assert_eq!(air.max_position_embeddings, 1_048_576);
    let yarn = air.rope_scaling.as_ref().unwrap();
    assert_eq!(yarn.rope_type, "yarn");
    assert_eq!(yarn.factor, 4.0);
    assert_eq!(yarn.mscale, 1.0);
    assert_eq!(yarn.mscale_all_dim, 0.0);
    assert!((air.rotary_attention_scale() - (1.0 + 0.1 * 4.0f64.ln())).abs() < 1e-12);
    assert_eq!(air.qk_attention_scale(), baseline_qk);
}

#[test]
fn runtime_context_stays_within_the_checkpoint_window() {
    let raw = air_prod_config();
    for requested in [262_145, 1_048_576] {
        let mut config = BailingConfig::from_value(&raw).unwrap();
        config.apply_runtime_context(requested).unwrap();
        assert_eq!(config.max_position_embeddings, 1_048_576);
        assert_eq!(config.rope_scaling.as_ref().unwrap().factor, 4.0);
        let error = config.apply_runtime_context(1_048_577).unwrap_err();
        assert_eq!(error, "requested context length 1048577 exceeds the Bailing checkpoint limit 1048576");
        assert_eq!(config.max_position_embeddings, 1_048_576);
    }
    let mut native_only = BailingConfig::from_value(&raw["text_config"]).unwrap();
    assert!(native_only.apply_runtime_context(262_145).is_err());
    assert!(native_only.rope_scaling.is_none());
    assert_eq!(native_only.max_position_embeddings, 262_144);
}

#[test]
fn inspect_detects_hidden_mtp_and_validates_non_128_tail_blocks() {
    let fix = BailingFixture::new("mtp_tail");
    fix.write_config(&mini_streaming_config(4, 2, 2, 2, 32));

    let mut shard0 = SyntheticShard::new("model-00001-of-00002.safetensors");
    shard0.push_fp8("model.layers.0.self_attn.kv_a_proj_with_mqa.weight", &[576, 256], vec![0u8; 576 * 256]);
    shard0.push_f32("model.layers.0.self_attn.kv_a_proj_with_mqa.weight_scale_inv", &[5, 2], &vec![0.25; 10]);

    let mut shard1 = SyntheticShard::new("model-00002-of-00002.safetensors");
    shard1.push_bf16_zeros("model.layers.4.eh_proj.weight", &[256, 512]);
    shard1.push_fp8("model.layers.4.attention.g_proj.weight", &[32, 256], vec![0u8; 32 * 256]);
    shard1.push_f32("model.layers.4.attention.g_proj.weight_scale_inv", &[1, 2], &[0.5, 0.5]);

    fix.write_sharded(&[shard0, shard1]);

    let with_mtp = BailingManifest::inspect(fix.root(), true).unwrap();
    assert_eq!(with_mtp.config.config_nextn_predict_layers, 0);
    assert_eq!(with_mtp.detected_mtp_layers, 1);
    assert_eq!(with_mtp.config.num_nextn_predict_layers, 1);
    assert!(with_mtp.has_mtp_weights());
    assert_eq!(with_mtp.shards.len(), 2);
    assert!(with_mtp.skipped_mtp_shards.is_empty());

    let no_mtp = BailingManifest::inspect(fix.root(), false).unwrap();
    assert_eq!(no_mtp.detected_mtp_layers, 1);
    assert_eq!(no_mtp.config.num_nextn_predict_layers, 0);
    assert!(!no_mtp.has_mtp_weights());
    assert_eq!(no_mtp.shards.len(), 1);
    assert_eq!(no_mtp.skipped_mtp_shards.len(), 1);

    let single_fix = BailingFixture::new("single_mtp");
    single_fix.write_config(&mini_streaming_config(3, 2, 2, 2, 64));
    let mut single = SyntheticShard::new("model.safetensors");
    single.push_fp8("model.layers.0.attention.kv_a_proj_with_mqa.weight", &[576, 256], vec![0u8; 576 * 256]);
    single.push_f32("model.layers.0.attention.kv_a_proj_with_mqa.weight_scale_inv", &[5, 2], &vec![0.25; 10]);
    single.push_bf16_zeros("model.layers.3.eh_proj.weight", &[256, 512]);
    single.push_fp8("model.layers.3.attention.g_proj.weight", &[64, 256], vec![0u8; 64 * 256]);
    single.push_f32("model.layers.3.attention.g_proj.weight_scale_inv", &[1, 2], &[0.5, 0.5]);
    single_fix.write_single_shard(&single);
    let single_m = BailingManifest::inspect(single_fix.root(), true).unwrap();
    assert_eq!(single_m.detected_mtp_layers, 1);

    let mut map_ok = BTreeMap::new();
    map_ok.insert(
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight".into(),
        BailingTensor {
            name: "model.layers.0.self_attn.kv_a_proj_with_mqa.weight".into(),
            shard_idx: 0,
            path: PathBuf::from("dummy"),
            dtype: "F8_E4M3".into(),
            shape: vec![576, 256],
            range: 0..(576 * 256) as u64,
        },
    );
    map_ok.insert(
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight_scale_inv".into(),
        BailingTensor {
            name: "model.layers.0.self_attn.kv_a_proj_with_mqa.weight_scale_inv".into(),
            shard_idx: 0,
            path: PathBuf::from("dummy"),
            dtype: "F32".into(),
            shape: vec![5, 2],
            range: 0..40,
        },
    );
    map_ok.insert(
        "model.layers.4.attention.g_proj.weight".into(),
        BailingTensor {
            name: "model.layers.4.attention.g_proj.weight".into(),
            shard_idx: 0,
            path: PathBuf::from("dummy"),
            dtype: "F8_E4M3".into(),
            shape: vec![32, 256],
            range: 0..(32 * 256) as u64,
        },
    );
    map_ok.insert(
        "model.layers.4.attention.g_proj.weight_scale_inv".into(),
        BailingTensor {
            name: "model.layers.4.attention.g_proj.weight_scale_inv".into(),
            shard_idx: 0,
            path: PathBuf::from("dummy"),
            dtype: "F32".into(),
            shape: vec![1, 2],
            range: 0..8,
        },
    );
    assert!(validate_fp8_scales(&map_ok, [128, 128]).is_ok());

    let mut map_bad = map_ok.clone();
    map_bad.get_mut("model.layers.4.attention.g_proj.weight_scale_inv").unwrap().shape = vec![2, 2];
    assert!(validate_fp8_scales(&map_bad, [128, 128]).is_err());

    let bad_fix = BailingFixture::new("bad_scale");
    bad_fix.write_config(&mini_streaming_config(3, 2, 2, 2, 32));
    let mut bad = SyntheticShard::new("model.safetensors");
    bad.push_fp8("model.layers.0.attention.kv_a_proj_with_mqa.weight", &[576, 256], vec![0u8; 576 * 256]);
    bad.push_f32("model.layers.0.attention.kv_a_proj_with_mqa.weight_scale_inv", &[4, 2], &vec![0.25; 8]);
    bad_fix.write_single_shard(&bad);
    assert!(BailingManifest::inspect(bad_fix.root(), true).is_err());
}

#[test]
fn streaming_expert_bank_assembler_merges_across_shards_byte_exactly_with_single_mmap() {
    let fix = BailingFixture::new("stream_bank");
    let num_experts = 6usize;
    let num_layers = 52usize;
    let out_gate = 128usize;
    let hidden = 256usize;
    fix.write_config(&mini_streaming_config(num_layers, num_experts, 2, 2, 32));

    // Spread experts across 50 shards (splitting layer 2 between shard 0 and shard 1)
    // so streaming overhead remains strictly <= 1.05x.
    let num_shards = 50usize;
    let mut shards: Vec<SyntheticShard> = (0..num_shards)
        .map(|i| SyntheticShard::new(format!("model-{:05}-of-{:05}.safetensors", i + 1, num_shards)))
        .collect();

    shards[0].push_bf16_zeros("model.word_embeddings.weight", &[64, 256]);

    let mut expected_w = BTreeMap::<(usize, ExpertProjection), Vec<u8>>::new();
    let mut expected_s = BTreeMap::<(usize, ExpertProjection), Vec<f32>>::new();

    for layer in 2..num_layers {
        let base_shard = layer - 2;
        for proj in [ExpertProjection::Gate, ExpertProjection::Up, ExpertProjection::Down] {
            let (rows, cols) = match proj {
                ExpertProjection::Gate | ExpertProjection::Up => (out_gate, hidden),
                ExpertProjection::Down => (hidden, out_gate),
            };
            let sr = rows.div_ceil(128);
            let sc = cols.div_ceil(128);
            let mut full_w = Vec::with_capacity(num_experts * rows * cols);
            let mut full_s = Vec::with_capacity(num_experts * sr * sc);
            for e in 0..num_experts {
                let w: Vec<u8> = (0..rows * cols)
                    .map(|i| (((layer * 31 + e * 17 + i) % 120) as u8) | 0x01)
                    .collect();
                let s: Vec<f32> = (0..sr * sc)
                    .map(|i| 0.1 + 0.01 * (layer as f32) + 0.005 * (e as f32) + 0.001 * (i as f32))
                    .collect();
                full_w.extend_from_slice(&w);
                full_s.extend_from_slice(&s);

                let prefix = format!("model.layers.{layer}.mlp.experts.{e}.{}", proj.as_str());
                let target_idx = if layer == 2 && e >= 3 { 1 } else { base_shard };
                shards[target_idx].push_fp8(format!("{prefix}.weight"), &[rows, cols], w);
                shards[target_idx].push_f32(format!("{prefix}.weight_scale_inv"), &[sr, sc], &s);
            }
            expected_w.insert((layer, proj), full_w);
            expected_s.insert((layer, proj), full_s);
        }
    }
    shards[num_shards - 1].push_bf16_zeros(format!("model.layers.{num_layers}.eh_proj.weight"), &[256, 512]);
    fix.write_sharded(&shards);

    let manifest = BailingManifest::inspect(fix.root(), true).unwrap();
    let embed = read_tensor_bytes(&manifest.tensors["model.word_embeddings.weight"]).unwrap();
    assert_eq!(embed.len(), 64 * 256 * 2);

    let mut got_banks = HashMap::new();
    let stats = manifest
        .stream_expert_banks(|bank| {
            got_banks.insert((bank.layer, bank.projection), bank);
            Ok(())
        })
        .unwrap();

    assert_eq!(stats.shards_opened, num_shards);
    assert_eq!(stats.max_concurrent_shard_mmaps, 1);
    assert_eq!(stats.banks_emitted, (num_layers - 2) * 3);
    assert!(
        stats.peak_overhead_ratio <= 1.05,
        "peak overhead {} exceeded 1.05x",
        stats.peak_overhead_ratio
    );

    for ((layer, proj), exp_w) in &expected_w {
        let bank = got_banks.get(&(*layer, *proj)).expect("missing bank");
        assert_eq!(bank.num_experts, num_experts);
        assert_eq!(&bank.weight_fp8, exp_w);
        assert_eq!(&bank.scale_inv_f32, &expected_s[&(*layer, *proj)]);
    }
}

#[test]
fn bailing_quant_budgets_match_air_and_flash_calibration_and_fail_closed() {
    let air = BailingConfig::from_value(&air_prod_config()).unwrap();
    let mut flash = BailingConfig::from_value(&flash_prod_config()).unwrap();
    flash.apply_detected_mtp_layers(1);

    let air_mother = BailingQuantPlan::build(&air, BailingQuantProfile::LosslessMother).unwrap();
    let air_1m_rep = estimate_budget(&air, &air_mother, 1_048_576, 4, true, CALIBRATED_AIR_1M_CEILING).unwrap();
    assert!(air_1m_rep.total_resident_bytes <= CALIBRATED_AIR_1M_CEILING);
    assert!(air_1m_rep.total_resident_bytes <= SAFE_WIRED_CEILING_256G);

    let air_q4 = BailingQuantPlan::build(&air, BailingQuantProfile::Air64Q4).unwrap();
    assert!((air_q4.routed_precision(34, ExpertProjection::Gate).unwrap().effective_bpw() - 8.001953125).abs() < 1e-6);
    assert!((air_q4.routed_precision(2, ExpertProjection::Gate).unwrap().effective_bpw() - 4.5).abs() < 0.01);

    let air_oq3 = BailingQuantPlan::build(&air, BailingQuantProfile::Air64OQ3).unwrap();
    let air_64g_rep = estimate_budget(&air, &air_oq3, 32_768, 1, false, HOST_CEILING_64G).unwrap();
    assert!(air_64g_rep.total_resident_bytes <= HOST_CEILING_64G);
    assert!((air_oq3.routed_precision(34, ExpertProjection::Gate).unwrap().effective_bpw() - 8.001953125).abs() < 1e-6);
    assert!(air_oq3.routed_precision(2, ExpertProjection::Gate).unwrap().effective_bpw() < 8.0);

    let flash_spine = spine_native_bytes(&flash, true);
    assert!(flash_spine > 16 * GIB && flash_spine < 18 * GIB);

    let flash_1m = BailingQuantPlan::build(&flash, BailingQuantProfile::Flash1MW4).unwrap();
    let flash_1m_rep = estimate_budget(&flash, &flash_1m, 1_048_576, 4, true, CALIBRATED_FLASH_CEILING).unwrap();
    assert!(flash_1m_rep.total_resident_bytes <= CALIBRATED_FLASH_CEILING);
    assert!(flash_1m_rep.total_resident_bytes <= SAFE_WIRED_CEILING_256G);
    assert!(flash_1m_rep.sensitive_routed_bpw > flash_1m_rep.base_routed_bpw);

    let flash_200k = BailingQuantPlan::build(&flash, BailingQuantProfile::Flash200KW4).unwrap();
    let flash_200k_rep = estimate_budget(&flash, &flash_200k, 204_800, 4, true, CALIBRATED_FLASH_CEILING).unwrap();
    assert!(flash_200k_rep.total_resident_bytes <= CALIBRATED_FLASH_CEILING);
    assert!(flash_200k_rep.avg_routed_bpw > flash_1m_rep.avg_routed_bpw);

    assert!(BailingQuantPlan::build(&flash, BailingQuantProfile::LosslessMother).is_err());
    assert!(estimate_budget(&flash, &flash_1m, 1_048_576, 4, true, 100 * GIB).is_err());

    let mut unlocked = flash_1m.clone();
    unlocked.spine_locked_native = false;
    assert!(estimate_budget(&flash, &unlocked, 1_048_576, 4, true, CALIBRATED_FLASH_CEILING).is_err());
}

#[test]
fn fp8_to_affine_g64_roundtrip_and_negative_checks() {
    let rows = 128usize;
    let cols = 256usize;
    let mut fp8 = Vec::with_capacity(rows * cols);
    let mut f32_src = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let val = ((r as f32 * 0.13 + c as f32 * 0.07).sin()) * 1.8;
            let q = encode_fp8_e4m3(val);
            fp8.push(q);
            f32_src.push(val);
        }
    }
    let scale_inv = vec![1.0f32, 0.5f32];
    let dequant = dequantize_fp8_block(&fp8, &scale_inv, rows, cols, [128, 128]).unwrap();

    let mut prev_rmse = f64::INFINITY;
    for bits in [2, 3, 4, 8] {
        let qmat = quantize_fp8_to_affine_g64(&fp8, &scale_inv, rows, cols, [128, 128], bits).unwrap();
        let rec = dequantize_affine_g64(&qmat).unwrap();
        let err = quantization_error(&dequant, &rec).unwrap();
        assert!(err.rmse < prev_rmse, "bits {bits} rmse {} >= prev {prev_rmse}", err.rmse);
        prev_rmse = err.rmse;
    }

    assert!(dequantize_fp8_block(&fp8, &[1.0], rows, cols, [128, 128]).is_err());
    assert!(dequantize_fp8_block(&fp8, &[0.0, 1.0], rows, cols, [128, 128]).is_err());
    assert!(dequantize_fp8_block(&fp8, &[f32::NAN, 1.0], rows, cols, [128, 128]).is_err());
    let mut nan_fp8 = fp8.clone();
    nan_fp8[0] = 0x7f;
    assert!(dequantize_fp8_block(&nan_fp8, &scale_inv, rows, cols, [128, 128]).is_err());
    assert!(quantize_affine_g64(&[f32::INFINITY; 64], 1, 64, 4).is_err());
}

#[test]
fn bailing_dialect_and_stream_parser_cover_all_edges() {
    assert_eq!(DialectKind::from_model_type("bailing_moe_v3_vl"), Some(DialectKind::Bailing));
    assert_eq!(DialectKind::from_model_type("bailing_hybrid"), Some(DialectKind::Bailing));
    assert_eq!(DialectKind::Bailing.literal_stop_strings(), &["<|role_end|>"]);

    let dialect = bailing_dialect(false);
    let tools = vec![ToolDef {
        name: "lookup".into(),
        canonical: json!({
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "limit": {"type": "integer"}
                },
                "required": ["city"]
            }
        }),
    }];

    // Unclosed <think> transitions directly into <tool_call> and handles split BPE tags + <|role_end|>
    let mut p = StreamParser::new(ParserConfig {
        dialect: dialect.clone(),
        tools: tools.clone(),
        tools_enabled: true,
        parallel_tool_calls: true,
        starts_in_reasoning: true,
        reasoning_prefix: Vec::new(),
        call_id_prefix: "call".into(),
    });
    let tokens = [
        (1, "need "),
        (2, "to check<tool"),
        (3, "_call>lookup\n<arg"),
        (4, "_key>city</arg_key>\n"),
        (5, "<arg_value>Tokyo</arg_val"),
        (6, "ue>\n<arg_key>limit</arg_key><arg_value>5</arg_value>\n</tool_"),
        (7, "call>\n<|role"),
        (8, "_end|>trailing"),
    ];
    for &(id, tok) in &tokens {
        assert_eq!(p.push(id, tok.as_bytes()), Step::Continue);
    }
    assert!(p.hit_literal_stop());
    let outcome = p.finish(None, StopReason::EndTurn);
    assert_eq!(outcome.errors, Vec::<String>::new());
    assert_eq!(outcome.reasoning, "need to check");
    assert_eq!(outcome.content, "");
    assert_eq!(outcome.tool_calls.len(), 1);
    assert_eq!(outcome.tool_calls[0].name, "lookup");
    assert_eq!(outcome.tool_calls[0].arguments_json, r#"{"city":"Tokyo","limit":5}"#);
    assert_eq!(outcome.stop_reason, StopReason::ToolCalls);

    // Parallel tool calls + thinking close + flash vs air newline tolerance
    let mut p2 = StreamParser::new(ParserConfig {
        dialect: bailing_dialect(true),
        tools,
        tools_enabled: true,
        parallel_tool_calls: true,
        starts_in_reasoning: false,
        reasoning_prefix: Vec::new(),
        call_id_prefix: "call".into(),
    });
    for (id, tok) in [
        (156901, ""),
        (10, "think step"),
        (156902, ""),
        (11, "Checking\n<tool_call>lookup\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value></tool_call>"),
        (12, "\n<tool_call>lookup<arg_key>city</arg_key><arg_value>Osaka</arg_value>\n</tool_call><|role_end|>"),
    ] {
        p2.push(id, tok.as_bytes());
    }
    let out2 = p2.finish(None, StopReason::EndTurn);
    assert!(out2.errors.is_empty(), "{:?}", out2.errors);
    assert_eq!(out2.reasoning, "think step");
    assert_eq!(out2.content, "Checking");
    assert_eq!(out2.tool_calls.len(), 2);
    assert_eq!(out2.tool_calls[0].arguments_json, r#"{"city":"Paris"}"#);
    assert_eq!(out2.tool_calls[1].arguments_json, r#"{"city":"Osaka"}"#);

    let plan = dialect
        .assemble(
            &[HistoryItem::System("sys".into()), HistoryItem::User("hi".into())],
            &RenderOptions { thinking: true, ..RenderOptions::default() },
            &ByteCodec,
        )
        .unwrap();
    let rendered: Vec<u8> = plan.ids.iter().map(|&id| id as u8).collect();
    let text = String::from_utf8_lossy(&rendered);
    assert!(text.contains("detailed thinking on"));
    assert!(text.contains("<role>HUMAN</role>"));
    assert!(plan.starts_in_reasoning);
}
