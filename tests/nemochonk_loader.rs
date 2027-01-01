use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use serde_json::json;
use vesperforge::{
    load_policy::{self, Checkpoint, EnvKnobs, Entry, LoadPolicyInput, ModelLoad},
    nemochonk_loader::{
        bf16_to_f32, dequant_fp8_e4m3, f32_to_bf16_rne, pack_block_fp8_to_mxfp8,
        stack_mxfp4_expert_bank, ue8m0_from_f32, ue8m0_to_f32, validate_weight_map, FoldedBlock,
        NemoChonkLoadError, NemoChonkParams, QscaleTargetKind, RoutedExpertStorage,
        DENSE_FFN_QSCALE_SUFFIXES, DENSE_FFN_SUBLAYER_SUFFIXES, DSA_QSCALE_SUFFIXES,
        DSA_SUBLAYER_SUFFIXES, GDP_SUBLAYER_SUFFIXES, MOE_CORE_SUFFIXES,
        REQUIRED_TRUNK_TOP_LEVEL_KEYS, SHARED_EXPERT_QSCALE_SUFFIXES,
    },
    precision::{self, ModelKind, Plan, PrecisionMode},
    quant_config::{is_routed_expert_bank_prefix, OqhConfig, Quantization, TrellisCode},
};

const NANO_HYBRID_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
const FLASH_HYBRID_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM-M-";

fn sharing_for_pattern(pattern: &str) -> String {
    pattern
        .chars()
        .map(|c| if c == '*' { "full" } else { "off" })
        .collect::<Vec<_>>()
        .join(",")
}

fn synthetic_nano_params_json() -> String {
    let sharing = sharing_for_pattern(NANO_HYBRID_PATTERN);
    json!({
        "dim": 3072,
        "n_layers": 72,
        "head_dim": 128,
        "hidden_dim": 12288,
        "n_heads": 32,
        "n_kv_heads": 2,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "tied_embeddings": false,
        "max_position_embeddings": 1048576,
        "nope": "true",
        "hybrid_layer_pattern": NANO_HYBRID_PATTERN,
        "layer_naming_convention": "v2",
        "ffn_type": "clamped_relu_squared",
        "squared_relu_tanh_clamp_scale": 10.0,
        "unemb_logits_in_fp32": true,
        "dsa": {
            "topk": 2048,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 64,
            "match_nope": true,
            "ssmax_scaling": true,
            "norm_eps": 1e-5,
            "sharing": sharing,
            "fp8_indexer": true,
            "fp8_kv_cache": true
        },
        "gdp": {
            "n_qk_heads": 24,
            "n_v_heads": 24,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "sigmoid",
            "decay": {
                "activation": "softplus",
                "lower_bound": null
            },
            "num_householder": 3
        },
        "moe": {
            "num_experts": 512,
            "num_experts_per_tok": 16,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 2.5,
            "expert_hidden_dim": 2048,
            "num_shared_experts": 1,
            "expert_latent_dim": 768,
            "expert_latent_rms_norm": true,
            "shortcut_moe_pos1": true,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "after_bias",
            "use_load_balancing_bias": true,
            "router_bias_space": "score"
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": true,
                "write_init_scale": 0.1,
                "retention": {
                    "init": 0.9,
                    "max_forget": 0.999
                }
            }
        },
        "quantization": {
            "qscheme_act": "block",
            "qformat_weight": "fp8_e4m3",
            "qdynamic_act": true,
            "qscheme_weight": "block",
            "use_ue8m0_for_qscales": true,
            "block_size_out": 1,
            "block_size_in": 32,
            "quantize_kv_a": false,
            "qformat_act": "fp8_e4m3",
            "quantize_attn_projections": true,
            "quantize_indexer_q_projection": true
        },
        "converted": {
            "PackMxfp4RoutedExperts": true
        },
        "mtp": {
            "depth": 3,
            "n_layers": 1,
            "target_activation_layers": "-1",
            "is_moe": true,
            "shortcut_moe": true
        },
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13
        }
    })
    .to_string()
}

fn synthetic_flash_params_json() -> String {
    let sharing = sharing_for_pattern(FLASH_HYBRID_PATTERN);
    json!({
        "dim": 5632,
        "n_layers": 92,
        "head_dim": 128,
        "hidden_dim": 22528,
        "n_heads": 48,
        "n_kv_heads": 2,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "tied_embeddings": false,
        "max_position_embeddings": 1048576,
        "nope": "true",
        "hybrid_layer_pattern": FLASH_HYBRID_PATTERN,
        "layer_naming_convention": "v2",
        "ffn_type": "clamped_relu_squared",
        "squared_relu_tanh_clamp_scale": 10.0,
        "unemb_logits_in_fp32": true,
        "dsa": {
            "topk": 2048,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 64,
            "match_nope": true,
            "ssmax_scaling": true,
            "norm_eps": 1e-5,
            "sharing": sharing,
            "fp8_indexer": true,
            "fp8_kv_cache": true
        },
        "gdp": {
            "n_qk_heads": 40,
            "n_v_heads": 40,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "sigmoid",
            "decay": {
                "activation": "softplus",
                "lower_bound": -20.0
            },
            "num_householder": 3
        },
        "moe": {
            "num_experts": 512,
            "num_experts_per_tok": 16,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 2.5,
            "expert_hidden_dim": 3584,
            "num_shared_experts": 1,
            "expert_latent_dim": 1536,
            "expert_latent_rms_norm": true,
            "shortcut_moe_pos1": true,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "after_bias",
            "use_load_balancing_bias": true,
            "router_bias_space": "logit"
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": true,
                "write_init_scale": 0.1,
                "retention": {
                    "init": 0.9,
                    "max_forget": 0.999
                }
            }
        },
        "converted": {
            "PackMxfp4RoutedExperts": true
        },
        "mtp": {
            "depth": 3,
            "n_layers": 1,
            "target_activation_layers": "-1",
            "is_moe": true
        }
    })
    .to_string()
}

fn build_nano_weight_map(
    params: &NemoChonkParams,
    storage: RoutedExpertStorage,
) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let shard = "consolidated-00001-of-00016.safetensors".to_owned();
    let mut insert = |key: String| {
        map.insert(key, shard.clone());
    };

    for key in REQUIRED_TRUNK_TOP_LEVEL_KEYS {
        insert(key.to_owned());
    }

    let blocks = params.fold_blocks().expect("valid nano pattern");
    let has_quant = params.quantization.is_some();

    for block in blocks {
        match block {
            FoldedBlock::GdpDense {
                gdp_sublayer,
                ffn_sublayer,
            } => {
                for s in GDP_SUBLAYER_SUFFIXES {
                    insert(format!("layers.{gdp_sublayer}.{s}"));
                }
                for s in DENSE_FFN_SUBLAYER_SUFFIXES {
                    insert(format!("layers.{ffn_sublayer}.{s}"));
                }
                if has_quant {
                    for s in DENSE_FFN_QSCALE_SUFFIXES {
                        insert(format!("layers.{ffn_sublayer}.{s}"));
                    }
                }
            }
            FoldedBlock::GdpOnly { gdp_sublayer } => {
                for s in GDP_SUBLAYER_SUFFIXES {
                    insert(format!("layers.{gdp_sublayer}.{s}"));
                }
            }
            FoldedBlock::DsaMoe { sublayer, .. } => {
                for s in DSA_SUBLAYER_SUFFIXES {
                    insert(format!("layers.{sublayer}.{s}"));
                }
                if has_quant {
                    for s in DSA_QSCALE_SUFFIXES {
                        insert(format!("layers.{sublayer}.{s}"));
                    }
                }
                insert_moe_keys(sublayer, params.moe.num_experts, has_quant, storage, &mut insert);
            }
            FoldedBlock::GdpMoe { sublayer, .. } => {
                for s in GDP_SUBLAYER_SUFFIXES {
                    insert(format!("layers.{sublayer}.{s}"));
                }
                insert_moe_keys(sublayer, params.moe.num_experts, has_quant, storage, &mut insert);
            }
        }
    }

    // Add 2,357 skipped non-trunk keys across all 9 skipped prefixes so total equals 60,861.
    insert("mtp_norm.weight".to_owned());
    insert("mtp_norm_e.weight".to_owned());
    insert("mtp_norm_h.weight".to_owned());
    insert("mtp_linear.0.weight".to_owned());
    insert("pre_mm_projector_norm.weight".to_owned());
    insert("patch_merger.merging_layer.weight".to_owned());
    insert("vision_language_adapter.w_in.weight".to_owned());
    for i in 0..2050 {
        insert(format!("mtp_layers.0.experts.{i}.weight"));
    }
    for i in 0..300 {
        insert(format!("vision_encoder.transformer.layers.{i}.weight"));
    }

    map
}

fn insert_moe_keys(
    layer: usize,
    num_experts: usize,
    has_quant: bool,
    storage: RoutedExpertStorage,
    insert: &mut impl FnMut(String),
) {
    for s in MOE_CORE_SUFFIXES {
        insert(format!("layers.{layer}.{s}"));
    }
    if has_quant {
        for s in SHARED_EXPERT_QSCALE_SUFFIXES {
            insert(format!("layers.{layer}.{s}"));
        }
    }
    match storage {
        RoutedExpertStorage::NativeMxfp4 => {
            for e in 0..num_experts {
                insert(format!("layers.{layer}.experts.{e}.w1.weight"));
                insert(format!("layers.{layer}.experts.{e}.w1.weight_scale"));
                insert(format!("layers.{layer}.experts.{e}.w2.weight"));
                insert(format!("layers.{layer}.experts.{e}.w2.weight_scale"));
            }
        }
        RoutedExpertStorage::OqhTrellis => {
            for proj in ["w1", "w2"] {
                for field in ["tq_words", "tq_rscale", "tq_isign", "tq_osign"] {
                    insert(format!("layers.{layer}.experts.{proj}.{field}"));
                }
            }
        }
        RoutedExpertStorage::OqhAffineRotated => {
            for proj in ["w1", "w2"] {
                for field in ["weight", "oqh_scales", "oqh_biases", "oqh_signs"] {
                    insert(format!("layers.{layer}.experts.{proj}.{field}"));
                }
            }
        }
        RoutedExpertStorage::OqhAffine => {
            for proj in ["w1", "w2"] {
                for field in ["weight", "scales", "biases"] {
                    insert(format!("layers.{layer}.experts.{proj}.{field}"));
                }
            }
        }
    }
}

#[test]
fn parses_nano_95b_and_flash_422b_params_exact() {
    let nano = NemoChonkParams::from_json_str(&synthetic_nano_params_json()).unwrap();
    assert!(nano.is_nano_95b());
    assert!(!nano.is_flash_422b());
    assert_eq!(nano.n_layers, 72);
    assert!(nano.quantization.is_some());
    assert_eq!(nano.gdp.decay.lower_bound, None);
    assert_eq!(
        nano.moe.router_bias_space,
        vesperforge::nemochonk_loader::RouterBiasSpace::Score
    );
    assert_eq!(nano.mtp.as_ref().and_then(|m| m.shortcut_moe), Some(true));

    let nano_blocks = nano.fold_blocks().unwrap();
    assert_eq!(nano_blocks.len(), 40);
    let count = |blocks: &[FoldedBlock]| {
        let mut counts = (0usize, 0usize, 0usize, 0usize);
        for b in blocks {
            match b {
                FoldedBlock::GdpDense { .. } => counts.0 += 1,
                FoldedBlock::GdpOnly { .. } => counts.1 += 1,
                FoldedBlock::DsaMoe { .. } => counts.2 += 1,
                FoldedBlock::GdpMoe { .. } => counts.3 += 1,
            }
        }
        counts
    };
    assert_eq!(count(&nano_blocks), (4, 8, 8, 20));
    assert_eq!(nano.kv_bytes_per_token(), 5280);
    assert_eq!(nano.recurrent_state_bytes_per_lane(), 28_409_856);

    let flash = NemoChonkParams::from_json_str(&synthetic_flash_params_json()).unwrap();
    assert!(flash.is_flash_422b());
    assert!(!flash.is_nano_95b());
    assert_eq!(flash.n_layers, 92);
    assert!(flash.quantization.is_none());
    assert_eq!(flash.gdp.decay.lower_bound, Some(-20.0));
    assert_eq!(
        flash.moe.router_bias_space,
        vesperforge::nemochonk_loader::RouterBiasSpace::Logit
    );
    assert_eq!(flash.mtp.as_ref().and_then(|m| m.shortcut_moe), None);

    let flash_blocks = flash.fold_blocks().unwrap();
    assert_eq!(flash_blocks.len(), 52);
    assert_eq!(count(&flash_blocks), (4, 12, 12, 24));
    assert_eq!(flash.kv_bytes_per_token(), 7920);
}

#[test]
fn verifies_60861_key_routing_and_zero_key_e_sublayers() {
    let nano = NemoChonkParams::from_json_str(&synthetic_nano_params_json()).unwrap();
    let weight_map = build_nano_weight_map(&nano, RoutedExpertStorage::NativeMxfp4);
    assert_eq!(weight_map.len(), 60_861);

    let plan = validate_weight_map(&nano, &weight_map).unwrap();
    assert_eq!(plan.blocks.len(), 40);
    assert_eq!(plan.top_level_keys.len(), 4);
    assert_eq!(plan.trunk_key_count + plan.skipped_key_count, 60_861);
    assert_eq!(plan.qscale_bindings.len(), 104);

    let dsa_q = plan
        .qscale_bindings
        .iter()
        .filter(|b| b.kind == QscaleTargetKind::DsaProjection)
        .count();
    let shared_q = plan
        .qscale_bindings
        .iter()
        .filter(|b| b.kind == QscaleTargetKind::SharedExpert)
        .count();
    let dense_q = plan
        .qscale_bindings
        .iter()
        .filter(|b| b.kind == QscaleTargetKind::DenseFfn)
        .count();
    assert_eq!((dsa_q, shared_q, dense_q), (40, 56, 8));

    // Confirm double prefix ffn.ffn.{w1,w2} on dense FFN sublayers 1, 3, 69, 71.
    for dense_idx in [1usize, 3, 69, 71] {
        assert!(weight_map.contains_key(&format!("layers.{dense_idx}.ffn.ffn.w1.weight")));
        assert!(weight_map.contains_key(&format!("layers.{dense_idx}.ffn.ffn.w2.weight")));
        assert!(weight_map.contains_key(&format!("layers.{dense_idx}.ffn.ffn.w1.qscale_weight")));
        assert!(weight_map.contains_key(&format!("layers.{dense_idx}.ffn.ffn.w2.qscale_weight")));
    }

    // Confirm every folded E sublayer owns zero keys.
    for block in &plan.blocks {
        if let FoldedBlock::DsaMoe { empty_e_sublayer, .. }
        | FoldedBlock::GdpMoe { empty_e_sublayer, .. } = block
        {
            let prefix = format!("layers.{empty_e_sublayer}.");
            assert!(
                !weight_map.keys().any(|k| k.starts_with(&prefix)),
                "E sublayer {empty_e_sublayer} must have zero keys"
            );
        }
    }

    // Verify stacked oQ3h trellis and oQ3e affine routed expert layouts also validate cleanly.
    let trellis_map = build_nano_weight_map(&nano, RoutedExpertStorage::OqhTrellis);
    let trellis_plan = validate_weight_map(&nano, &trellis_map).unwrap();
    assert_eq!(trellis_plan.expert_banks.len(), 28);
    assert!(trellis_plan
        .expert_banks
        .iter()
        .all(|b| b.storage == RoutedExpertStorage::OqhTrellis));

    let affine_map = build_nano_weight_map(&nano, RoutedExpertStorage::OqhAffine);
    let affine_plan = validate_weight_map(&nano, &affine_map).unwrap();
    assert_eq!(affine_plan.expert_banks.len(), 28);
    assert!(affine_plan
        .expert_banks
        .iter()
        .all(|b| b.storage == RoutedExpertStorage::OqhAffine));

    // Verify rotated omlx_oqh V1 routed expert layout (weight, oqh_scales, oqh_biases, oqh_signs).
    let oqh_v1_map = build_nano_weight_map(&nano, RoutedExpertStorage::OqhAffineRotated);
    let oqh_v1_plan = validate_weight_map(&nano, &oqh_v1_map).unwrap();
    assert_eq!(oqh_v1_plan.expert_banks.len(), 28);
    assert!(oqh_v1_plan
        .expert_banks
        .iter()
        .all(|b| b.storage == RoutedExpertStorage::OqhAffineRotated));
    let mut incomplete_oqh_v1 = oqh_v1_map;
    incomplete_oqh_v1.remove("layers.5.experts.w2.oqh_signs");
    assert!(matches!(
        validate_weight_map(&nano, &incomplete_oqh_v1),
        Err(NemoChonkLoadError::MissingTrunkKey(ref k)) if k == "layers.5.experts.w2.oqh_signs"
    ));

    // Verify contiguous MXFP4 expert bank stacking helper.
    let e0_w = vec![0x12u8; 4 * 16];
    let e1_w = vec![0x34u8; 4 * 16];
    let e0_s = vec![0x7fu8; 4];
    let e1_s = vec![0x80u8; 4];
    let (bank_w, bank_s) =
        stack_mxfp4_expert_bank(&[&e0_w, &e1_w], &[&e0_s, &e1_s], 2, 4, 32).unwrap();
    assert_eq!(bank_w.len(), 128);
    assert_eq!(bank_s.len(), 8);
    assert_eq!(&bank_w[..64], &e0_w[..]);
    assert_eq!(&bank_w[64..], &e1_w[..]);
}

#[test]
fn rejects_corrupted_e_sublayer_or_dsa_sharing_mismatch() {
    let nano = NemoChonkParams::from_json_str(&synthetic_nano_params_json()).unwrap();

    // Stray key under folded E sublayer 6 must fail immediately.
    let mut bad_e_map = build_nano_weight_map(&nano, RoutedExpertStorage::NativeMxfp4);
    bad_e_map.insert(
        "layers.6.ffn_norm.weight".to_owned(),
        "consolidated-00001-of-00016.safetensors".to_owned(),
    );
    assert!(matches!(
        validate_weight_map(&nano, &bad_e_map),
        Err(NemoChonkLoadError::NonEmptyESublayer { layer: 6, .. })
    ));

    // Unclaimed stray trunk key must fail immediately.
    let mut stray_map = build_nano_weight_map(&nano, RoutedExpertStorage::NativeMxfp4);
    stray_map.insert(
        "unexpected_extra.weight".to_owned(),
        "consolidated-00001-of-00016.safetensors".to_owned(),
    );
    assert!(matches!(
        validate_weight_map(&nano, &stray_map),
        Err(NemoChonkLoadError::UnclaimedKey(_))
    ));

    // Corrupting dsa.sharing on non-star index 4 must fail validation.
    let mut bad_sharing = nano.clone();
    let mut entries: Vec<String> = bad_sharing
        .dsa
        .sharing
        .split(',')
        .map(str::to_owned)
        .collect();
    entries[4] = "full".to_owned();
    bad_sharing.dsa.sharing = entries.join(",");
    assert!(matches!(
        bad_sharing.validate(),
        Err(NemoChonkLoadError::DsaSharingMismatch { layer: 4, .. })
    ));

    // Corrupting hybrid_layer_pattern with standalone '-' must fail folding.
    let mut bad_pattern = nano;
    bad_pattern.hybrid_layer_pattern = format!("-{}", &bad_pattern.hybrid_layer_pattern[1..]);
    assert!(matches!(
        bad_pattern.fold_blocks(),
        Err(NemoChonkLoadError::InvalidHybridPattern(_))
    ));
}

#[test]
fn lossless_mxfp8_repack_preserves_prescaled_bf16_within_1_ulp() {
    let qscale = 2.0f32.powi(-13);
    assert_eq!(qscale, 0.0001220703125);

    // Build two rows of 64 columns (4 blocks of 32) spanning positive, negative, subnormal and zero codes.
    let rows = 2usize;
    let cols = 64usize;
    let sample_codes: [u8; 32] = [
        0x7c, 0xfc, 0x7e, 0xfe, 0x00, 0x80, 0x01, 0x81,
        0x07, 0x87, 0x08, 0x88, 0x10, 0x90, 0x20, 0xa0,
        0x38, 0xb8, 0x40, 0xc0, 0x48, 0xc8, 0x55, 0xd5,
        0x60, 0xe0, 0x67, 0xe7, 0x70, 0xf0, 0x7a, 0xfa,
    ];
    let qscales = [qscale, 2.0f32.powi(-10), 2.0f32.powi(-15), 2.0f32.powi(-8)];
    let mut weights_bf16 = Vec::with_capacity(rows * cols);
    for (block_idx, &scale) in qscales.iter().enumerate() {
        for &code in &sample_codes {
            let real_val = dequant_fp8_e4m3(code) * scale;
            weights_bf16.push(f32_to_bf16_rne(real_val));
        }
        let _ = block_idx;
    }

    let (packed, ue8m0_scales) =
        pack_block_fp8_to_mxfp8(&weights_bf16, &qscales, rows, cols).unwrap();
    assert_eq!(packed.len(), rows * cols);
    assert_eq!(ue8m0_scales.len(), rows * (cols / 32));
    assert_eq!(ue8m0_scales[0], 127 - 13);

    for (idx, (&w_u16, &code)) in weights_bf16.iter().zip(packed.iter()).enumerate() {
        let block = idx / 32;
        let recovered_scale = ue8m0_to_f32(ue8m0_scales[block]);
        assert_eq!(recovered_scale, qscales[block]);
        let recon = dequant_fp8_e4m3(code) * recovered_scale;
        let recon_u16 = f32_to_bf16_rne(recon);
        let ulp = if (w_u16 & 0x7fff) == 0 && (recon_u16 & 0x7fff) == 0 {
            0
        } else {
            w_u16.abs_diff(recon_u16)
        };
        assert!(
            ulp <= 1,
            "mismatch at idx {idx}: w={} recon={} ulp={ulp}",
            bf16_to_f32(w_u16),
            recon
        );
    }

    // Confirm double scaling would catastrophically destroy the pre-scaled weight magnitude.
    let w0 = bf16_to_f32(weights_bf16[0]);
    assert!((w0 - 0.046875).abs() < 1e-6);
    assert!((w0 * qscale) < 1e-5);

    // Non-power-of-two qscale must be rejected.
    let bad_scales = [0.00015f32; 4];
    assert!(matches!(
        pack_block_fp8_to_mxfp8(&weights_bf16, &bad_scales, rows, cols),
        Err(NemoChonkLoadError::InvalidQscale(_))
    ));

    // OCP MX UE8M0 boundary semantics: 0x00 <-> 2^-127 (0x0040_0000), 0xFF -> NaN (rejected).
    let subnormal_scale = f32::from_bits(0x0040_0000);
    assert_eq!(ue8m0_from_f32(subnormal_scale).unwrap(), 0x00);
    assert_eq!(ue8m0_to_f32(0x00).to_bits(), 0x0040_0000);
    assert!(ue8m0_to_f32(0xff).is_nan());
    assert!(matches!(
        ue8m0_from_f32(ue8m0_to_f32(0xff)),
        Err(NemoChonkLoadError::InvalidQscale(_))
    ));
    assert!(matches!(
        ue8m0_from_f32(f32::INFINITY),
        Err(NemoChonkLoadError::InvalidQscale(_))
    ));

    // Verify ue8m0 = 0x00 (2^-127) repacks representable pre-scaled BF16 values losslessly.
    let tiny_weights: Vec<u16> = (0..32)
        .map(|i| f32_to_bf16_rne(dequant_fp8_e4m3(0x38 + (i as u8 & 0x07)) * subnormal_scale))
        .collect();
    let (_, tiny_scales) =
        pack_block_fp8_to_mxfp8(&tiny_weights, &[subnormal_scale], 1, 32).unwrap();
    assert_eq!(tiny_scales, vec![0x00]);

    // Unrounded BF16 weights paired with calibrated block-32 UE8M0 qscale_weight must pack cleanly.
    let mut unrounded_block = vec![0x0000u16; 32];
    unrounded_block[0] = f32_to_bf16_rne(-87.0 * qscale);
    unrounded_block[1] = f32_to_bf16_rne(296.0 * qscale);
    let (unrounded_packed, unrounded_scales) =
        pack_block_fp8_to_mxfp8(&unrounded_block, &[qscale], 1, 32).unwrap();
    assert_eq!(unrounded_scales, vec![127 - 13]);
    assert_eq!(dequant_fp8_e4m3(unrounded_packed[0]), -88.0);
    assert_eq!(dequant_fp8_e4m3(unrounded_packed[1]), 288.0);

    // Reject +/-Inf reconstruction overflow at ue8m0 = 254 (2^127) for 0x7f7f and 0xff7f.
    let max_scale = ue8m0_to_f32(254);
    for overflow_u16 in [0x7f7fu16, 0xff7fu16] {
        let mut overflow_block = vec![0x0000u16; 32];
        overflow_block[0] = overflow_u16;
        assert!(matches!(
            pack_block_fp8_to_mxfp8(&overflow_block, &[max_scale], 1, 32),
            Err(NemoChonkLoadError::InvalidBlockFp8(_))
        ));
    }
}

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "vf_nemochonk_loader_{tag}_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn admits_oq3h_oq3e_on_64g_and_1m_kv_budget() {
    const GIB: u64 = 1 << 30;
    let nano = NemoChonkParams::from_json_str(&synthetic_nano_params_json()).unwrap();
    let flash = NemoChonkParams::from_json_str(&synthetic_flash_params_json()).unwrap();

    // Probe params.json directory detection for both Nano and Flash.
    let nano_dir = ScratchDir::new("nano");
    std::fs::write(nano_dir.path().join("params.json"), synthetic_nano_params_json()).unwrap();
    let nano_cp = Checkpoint::probe(nano_dir.path());
    assert!(nano_cp.nemochonk);
    assert!(!nano_cp.nemochonk_flash_422b);
    assert_eq!(nano_cp.max_position_embeddings, Some(1_048_576));

    let flash_dir = ScratchDir::new("flash");
    std::fs::write(flash_dir.path().join("params.json"), synthetic_flash_params_json()).unwrap();
    let flash_cp = Checkpoint::probe(flash_dir.path());
    assert!(flash_cp.nemochonk);
    assert!(flash_cp.nemochonk_flash_422b);
    assert_eq!(flash_cp.max_position_embeddings, Some(1_048_576));

    let policy = load_policy::resolve(
        &LoadPolicyInput {
            entry: Entry::Serve,
            precision: PrecisionMode::Auto,
            mtp: false,
            no_mtp: false,
            comparison: false,
        },
        &nano_cp,
        &EnvKnobs::default(),
    );
    assert_eq!(policy.load, ModelLoad::Plain);

    // Precision certification stays Plan::EXACT for NemoChonk.
    assert_eq!(
        precision::resolve_with_candidate(
            PrecisionMode::Auto,
            ModelKind::NemoChonk,
            1_048_576,
            1,
            false,
            None,
        ),
        Plan::EXACT
    );

    // Exact 1M KV growth budget check (5,280 B/tok Nano, 7,920 B/tok Flash).
    let lane_nano = load_policy::nemochonk_lane_memory(&nano);
    assert_eq!(lane_nano.kv_bytes_per_token, 5280);
    assert_eq!(lane_nano.recurrent_state_bytes, 28_409_856);
    assert_eq!(lane_nano.kv_bytes_per_token * 1_048_576, 5_536_481_280);

    let lane_flash = load_policy::nemochonk_lane_memory(&flash);
    assert_eq!(lane_flash.kv_bytes_per_token, 7920);
    assert_eq!(lane_flash.kv_bytes_per_token * 1_048_576, 8_304_721_920);

    // 64 GiB host snapshot (recommended 48 GiB, reclaimable 56 GiB, normal pressure).
    let limits_64g = [48 * GIB, 56 * GIB, 1, 0];
    let mxfp4_nano_bytes = (58.94 * GIB as f64) as u64;
    let oq3h_nano_bytes = (41.3 * GIB as f64) as u64;
    let oq3e_nano_bytes = (42.1 * GIB as f64) as u64;

    assert!(load_policy::plan_nemochonk_wired(&nano, mxfp4_nano_bytes, 262_144, 1, limits_64g).is_err());
    let admit_oq3h =
        load_policy::plan_nemochonk_wired(&nano, oq3h_nano_bytes, 1_048_576, 1, limits_64g).unwrap();
    assert_eq!(admit_oq3h.kv_cache_bytes, 5_536_481_280);
    let admit_oq3e =
        load_policy::plan_nemochonk_wired(&nano, oq3e_nano_bytes, 1_048_576, 1, limits_64g).unwrap();
    assert!(admit_oq3e.floor_bytes <= admit_oq3e.wired_limit_bytes);

    // 96 GiB host snapshot admits raw 58.94 GiB MXFP4 Nano at full 1M context.
    let limits_96g = [72 * GIB, 84 * GIB, 1, 0];
    let admit_96g =
        load_policy::plan_nemochonk_wired(&nano, mxfp4_nano_bytes, 1_048_576, 1, limits_96g).unwrap();
    assert_eq!(admit_96g.kv_cache_bytes, 5_536_481_280);

    // Flash-422B admission across 256 GiB (3-bit) and 512 GiB (MXFP4).
    let flash_3bit_bytes = 176 * GIB;
    let flash_mxfp4_bytes = (240.52 * GIB as f64) as u64;
    let limits_256g = [200 * GIB, 224 * GIB, 1, 0];
    let limits_512g = [384 * GIB, 440 * GIB, 1, 0];
    assert!(load_policy::plan_nemochonk_wired(&flash, flash_3bit_bytes, 1_048_576, 1, limits_256g).is_ok());
    assert!(load_policy::plan_nemochonk_wired(&flash, flash_mxfp4_bytes, 1_048_576, 1, limits_256g).is_err());
    assert!(load_policy::plan_nemochonk_wired(&flash, flash_mxfp4_bytes, 1_048_576, 1, limits_512g).is_ok());

    // quant_config accepts Megatron .experts.{w1,w2} and rejects shared/per-expert/invalid projections.
    assert!(is_routed_expert_bank_prefix("layers.5.experts.w1"));
    assert!(is_routed_expert_bank_prefix("layers.5.experts.w2"));
    assert!(!is_routed_expert_bank_prefix("layers.5.shared_experts.w1"));
    assert!(!is_routed_expert_bank_prefix("layers.5.experts.0.w1"));
    assert!(!is_routed_expert_bank_prefix("layers.5.experts.w4"));

    let oq3e_cfg = json!({
        "quantization": {"bits": 4, "group_size": 64},
        "omlx_oqh": {
            "version": 1,
            "tensors": {
                "layers.5.experts.w1": {"bits": 3, "block": 256, "group_size": 64},
                "layers.5.experts.w2": {"bits": 3, "block": 256, "group_size": 64}
            }
        }
    });
    let quant_v1 = Quantization::from_config(&oq3e_cfg).unwrap();
    assert!(matches!(quant_v1.oqh, Some(OqhConfig::V1 { .. })));

    let bad_oq3e_cfg = json!({
        "quantization": {"bits": 4, "group_size": 64},
        "omlx_oqh": {
            "version": 1,
            "tensors": {
                "layers.5.shared_experts.w1": {"bits": 3, "block": 256, "group_size": 64}
            }
        }
    });
    assert!(Quantization::from_config(&bad_oq3e_cfg).is_err());

    let oq3h_cfg = json!({
        "quantization": {"bits": 4, "group_size": 64},
        "omlx_oqh": {
            "version": 2,
            "tensors": {
                "layers.5.experts.w1": {"code": "t3"},
                "layers.5.experts.w2": {"code": "t3"}
            }
        }
    });
    let quant_v2 = Quantization::from_config(&oq3h_cfg).unwrap();
    match quant_v2.oqh {
        Some(OqhConfig::V2 { tensors }) => {
            assert_eq!(tensors.get("layers.5.experts.w1"), Some(&TrellisCode::T3));
            assert_eq!(tensors.get("layers.5.experts.w2"), Some(&TrellisCode::T3));
        }
        other => panic!("expected OqhConfig::V2, got {other:?}"),
    }
}
