//! Load-time checks for oQh projections and affine expert rotation masks.
//!
//! A rotated projection `<p>` stores `<p>.weight`, its affine groups as `<p>.oqh_scales` and
//! `<p>.oqh_biases`, and the signs of its input rotation as `<p>.oqh_signs` (`[K / B, B]`
//! of +1 and -1). The model reads the groups as `<p>.scales` and `<p>.biases`, and the signs
//! as a mask of `K / 32` words where a set bit marks -1. Any other rotation tensor, or a
//! rotated projection with a missing tensor, stops the load.

use std::collections::{BTreeMap, BTreeSet};

use crate::moss_lora::Sha256;
use crate::quant_config::{OqhConfig, OqhTensor};

const SCALES: &str = ".oqh_scales";
const BIASES: &str = ".oqh_biases";
const SIGNS: &str = ".oqh_signs";
const ROW_SCALE: &str = ".rscale";
pub(crate) const TRELLIS_WORDS: &str = ".tq_words";
const TRELLIS_SUFFIXES: [&str; 4] = [TRELLIS_WORDS, ".tq_rscale", ".tq_isign", ".tq_osign"];

/// The signs of one rotated projection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Mask {
    pub prefix: String,
    pub block: i32,
    pub cols: usize,
    pub words: Vec<u32>,
}

/// The name under which the model reads the tensor `name`.
pub(crate) fn model_name(name: &str) -> Option<String> {
    if let Some(prefix) = name.strip_suffix(SCALES) {
        Some(format!("{prefix}.scales"))
    } else {
        name.strip_suffix(BIASES).map(|prefix| format!("{prefix}.biases"))
    }
}

/// Whether `name` holds signs that the loader reads itself.
pub(crate) fn is_signs(name: &str) -> bool {
    name.ends_with(SIGNS)
}

/// Check the tensors that the model loads (`names`) against the rotated projections of `config`.
/// A rotated projection that `accepts` loads needs its weight, groups and signs, and no plain
/// groups. A rotation tensor of any other projection is an error. `heads` are the prefixes of
/// the model's own speculative layer (for example the GLM NextN layer), see [`loads`].
pub(crate) fn check_names<'a>(
    config: Option<&OqhConfig>,
    names: impl IntoIterator<Item = &'a str>,
    accepts: &dyn Fn(&str) -> bool,
    heads: &[&str],
) -> Result<(), String> {
    let names: BTreeSet<&str> = names.into_iter().collect();
    let v1 = match config {
        Some(OqhConfig::V1 { tensors }) => Some(tensors),
        _ => None,
    };
    let v2 = match config {
        Some(OqhConfig::V2 { tensors }) => Some(tensors),
        _ => None,
    };
    let rotated = |prefix: &str| v1.is_some_and(|tensors| tensors.contains_key(prefix));
    for name in &names {
        if let Some((prefix, suffix)) = name.rsplit_once(".")
            && suffix.starts_with("tq_")
            && (!v2.is_some_and(|tensors| tensors.contains_key(prefix))
                || !TRELLIS_SUFFIXES.iter().any(|known| &known[1..] == suffix))
        {
            return Err(format!("{name} is not a registered trellis tensor"));
        }
        if name.ends_with(ROW_SCALE) {
            return Err(format!("{name} holds per-row scales, which are not supported"));
        }
        let prefix = [SCALES, BIASES, SIGNS].iter().find_map(|suffix| name.strip_suffix(suffix));
        if let Some(prefix) = prefix
            && !rotated(prefix)
        {
            return Err(format!("{name} belongs to a projection that \"omlx_oqh\" does not list"));
        }
    }
    if let Some(tensors) = v2 {
        for prefix in tensors.keys() {
            if !loads(prefix, TRELLIS_WORDS, accepts, heads)? {
                continue;
            }
            for suffix in TRELLIS_SUFFIXES {
                if !names.contains(format!("{prefix}{suffix}").as_str()) {
                    return Err(format!("trellis projection {prefix} has no {prefix}{suffix}"));
                }
            }
            for suffix in [".weight", ".scales", ".biases"] {
                if names.contains(format!("{prefix}{suffix}").as_str()) {
                    return Err(format!("trellis projection {prefix} also stores {prefix}{suffix}"));
                }
            }
        }
    }
    for prefix in v1.into_iter().flat_map(|tensors| tensors.keys()) {
        if !loads(prefix, ".weight", accepts, heads)? {
            continue;
        }
        for suffix in [".weight", SCALES, BIASES, SIGNS] {
            if !names.contains(format!("{prefix}{suffix}").as_str()) {
                return Err(format!("rotated projection {prefix} has no {prefix}{suffix}"));
            }
        }
        for suffix in [".scales", ".biases"] {
            if names.contains(format!("{prefix}{suffix}").as_str()) {
                return Err(format!("rotated projection {prefix} also stores {prefix}{suffix}"));
            }
        }
    }
    Ok(())
}

/// Whether the model loads the rotated projection `prefix`. Only a projection of the optional
/// MTP head (`mtp.`, `language_model.mtp.` or one of `heads`, the model's own speculative
/// layer) may stay unloaded. Any other prefix that the model does not load (a misspelled or
/// unprefixed name) is an error, so that no listed rotation is silently dropped.
pub(crate) fn loads(prefix: &str, suffix: &str, accepts: &dyn Fn(&str) -> bool, heads: &[&str]) -> Result<bool, String> {
    if accepts(&format!("{prefix}{suffix}")) {
        Ok(true)
    } else if prefix.starts_with("mtp.")
        || prefix.starts_with("language_model.mtp.")
        || heads.iter().any(|head| prefix.starts_with(head))
    {
        Ok(false)
    } else {
        Err(format!("rotated projection {prefix} is not a tensor of this model"))
    }
}

/// The input width of the packed `[experts, rows, words]` weight of `prefix`.
pub(crate) fn input_width(prefix: &str, tensor: OqhTensor, dtype: &str, shape: &[usize]) -> Result<usize, String> {
    let bits = tensor.bits as usize;
    match shape {
        [_, _, words] if dtype == "U32" && (words * 32) % bits == 0 => Ok(words * 32 / bits),
        _ => Err(format!("rotated projection {prefix} needs a 3D U32 weight, found {dtype} {shape:?}")),
    }
}

/// Pack the signs `[cols / block, block]` of `prefix` (little-endian `F16`, `BF16` or `F32`
/// values of exactly +1 or -1) into `cols / 32` words.
pub(crate) fn pack_signs(
    prefix: &str,
    tensor: OqhTensor,
    cols: usize,
    dtype: &str,
    shape: &[usize],
    bytes: &[u8],
) -> Result<Mask, String> {
    let block = tensor.block as usize;
    if cols == 0 || cols % block != 0 || shape != [cols / block, block] {
        return Err(format!(
            "signs of {prefix} have shape {shape:?}, expected [{}, {block}] for {cols} input columns",
            cols / block
        ));
    }
    let (width, plus, minus): (usize, u32, u32) = match dtype {
        "F16" => (2, 0x3c00, 0xbc00),
        "BF16" => (2, 0x3f80, 0xbf80),
        "F32" => (4, 0x3f80_0000, 0xbf80_0000),
        _ => return Err(format!("signs of {prefix} have unsupported dtype {dtype}")),
    };
    if bytes.len() != cols * width {
        return Err(format!("signs of {prefix} hold {} bytes, expected {}", bytes.len(), cols * width));
    }
    let mut words = vec![0u32; cols / 32];
    for (column, value) in bytes.chunks_exact(width).enumerate() {
        let value = value.iter().rev().fold(0u32, |acc, byte| (acc << 8) | u32::from(*byte));
        if value == minus {
            words[column / 32] |= 1 << (column % 32);
        } else if value != plus {
            return Err(format!("sign {column} of {prefix} is neither +1 nor -1"));
        }
    }
    Ok(Mask { prefix: prefix.to_owned(), block: tensor.block, cols, words })
}

/// Mix the rotated layouts of `config` and the loaded `masks` into the effective weight
/// fingerprint `base`, so session snapshots of a rotated checkpoint never match another.
pub(crate) fn fingerprint(base: [u8; 32], config: &OqhConfig, masks: &[Mask]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    let tensors = match config {
        OqhConfig::V1 { tensors } => tensors,
        OqhConfig::V2 { tensors } => {
            hasher.update(b"vesperforge/effective-weights-oqh/v2\0");
            hasher.update(&base);
            hasher.update(&(tensors.len() as u64).to_le_bytes());
            for (prefix, code) in tensors {
                hasher.update(&(prefix.len() as u64).to_le_bytes());
                hasher.update(prefix.as_bytes());
                hasher.update(&code.words_per_tile().to_le_bytes());
            }
            return hasher.finalize();
        }
    };
    hasher.update(b"vesperforge/effective-weights-oqh/v1\0");
    hasher.update(&base);
    hasher.update(&(tensors.len() as u64).to_le_bytes());
    for (prefix, tensor) in tensors {
        hasher.update(&(prefix.len() as u64).to_le_bytes());
        hasher.update(prefix.as_bytes());
        for value in [tensor.bits, tensor.block, tensor.group_size] {
            hasher.update(&value.to_le_bytes());
        }
    }
    let sorted: BTreeMap<&str, &Mask> = masks.iter().map(|mask| (mask.prefix.as_str(), mask)).collect();
    hasher.update(&(sorted.len() as u64).to_le_bytes());
    for (prefix, mask) in sorted {
        hasher.update(&(prefix.len() as u64).to_le_bytes());
        hasher.update(prefix.as_bytes());
        hasher.update(&mask.block.to_le_bytes());
        hasher.update(&(mask.cols as u64).to_le_bytes());
        for word in &mask.words {
            hasher.update(&word.to_le_bytes());
        }
    }
    hasher.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GATE: &str = "language_model.model.layers.0.mlp.switch_mlp.gate_proj";
    const DOWN: &str = "language_model.model.layers.0.mlp.switch_mlp.down_proj";
    const SPEC: OqhTensor = OqhTensor { bits: 4, block: 256, group_size: 128 };

    fn config() -> OqhConfig {
        OqhConfig::V1 {
            tensors: [GATE, DOWN].into_iter().map(|prefix| (prefix.to_owned(), SPEC)).collect(),
        }
    }

    fn rotated_names() -> Vec<String> {
        let mut names = Vec::new();
        for prefix in [GATE, DOWN] {
            for suffix in [".weight", SCALES, BIASES, SIGNS] {
                names.push(format!("{prefix}{suffix}"));
            }
        }
        for suffix in [".weight", ".scales", ".biases"] {
            names.push(format!("mtp.layers.0.mlp.switch_mlp.gate_proj{suffix}"));
            names.push(format!("language_model.model.layers.0.mlp.shared_expert.gate_proj{suffix}"));
        }
        names
    }

    fn all(_: &str) -> bool {
        true
    }

    fn check(config: Option<&OqhConfig>, names: &[String]) -> Result<(), String> {
        check_names(config, names.iter().map(String::as_str), &all, &[])
    }

    #[test]
    fn trellis_names_require_each_component_and_reject_conflicts() {
        let prefix = "layers.0.attn.wq_a";
        let mut config = OqhConfig::V2 {
            tensors: [(prefix.to_owned(), crate::quant_config::TrellisCode::T6)].into(),
        };
        let names: Vec<_> = TRELLIS_SUFFIXES.map(|suffix| format!("{prefix}{suffix}")).into();
        let accepts = |name: &str| name == format!("{prefix}{TRELLIS_WORDS}");
        check_names(Some(&config), names.iter().map(String::as_str), &accepts, &[]).unwrap();
        for i in 0..names.len() {
            let incomplete = names.iter().enumerate().filter_map(|(j, name)| (j != i).then_some(name.as_str()));
            assert!(check_names(Some(&config), incomplete, &accepts, &[]).is_err());
        }
        for extra in [".weight", ".scales", ".biases", ".tq_extra"] {
            let extra = format!("{prefix}{extra}");
            let mixed = names.iter().map(String::as_str).chain([extra.as_str()]);
            assert!(check_names(Some(&config), mixed, &accepts, &[]).is_err());
        }
        let orphan = names.iter().map(String::as_str).chain(["layers.0.attn.wkv.tq_isign"]);
        assert!(check_names(Some(&config), orphan, &accepts, &[]).is_err());
        let digest = fingerprint([0; 32], &config, &[]);
        let OqhConfig::V2 { tensors } = &mut config else { unreachable!() };
        tensors.insert(prefix.to_owned(), crate::quant_config::TrellisCode::T5);
        assert_ne!(fingerprint([0; 32], &config, &[]), digest);
    }

    #[test]
    fn oqh_names_map_rotated_groups_to_model_names() {
        assert_eq!(model_name(&format!("{GATE}.oqh_scales")).unwrap(), format!("{GATE}.scales"));
        assert_eq!(model_name(&format!("{GATE}.oqh_biases")).unwrap(), format!("{GATE}.biases"));
        assert_eq!(model_name(&format!("{GATE}.weight")), None);
        assert_eq!(model_name(&format!("{GATE}.oqh_signs")), None);
        assert!(is_signs(&format!("{GATE}.oqh_signs")));
        assert!(!is_signs(&format!("{GATE}.scales")));
    }

    #[test]
    fn oqh_check_names_accepts_complete_rotated_projections() {
        let config = config();
        check(Some(&config), &rotated_names()).unwrap();
        // A rotated projection of the MTP head needs no tensors when the head does not load.
        let mtp = "mtp.layers.0.mlp.switch_mlp.down_proj";
        let mut with_mtp = config.clone();
        let OqhConfig::V1 { tensors } = &mut with_mtp else { unreachable!() };
        tensors.insert(mtp.to_owned(), SPEC);
        let no_mtp = |name: &str| !name.starts_with("mtp.") && !name.starts_with("language_model.mtp.");
        let trunk: Vec<_> = rotated_names().into_iter().filter(|name| no_mtp(name)).collect();
        check_names(Some(&with_mtp), trunk.iter().map(String::as_str), &no_mtp, &[]).unwrap();
        assert_eq!(loads(mtp, ".weight", &no_mtp, &[]), Ok(false));
        assert_eq!(loads("language_model.mtp.layers.0.mlp.switch_mlp.up_proj", ".weight", &no_mtp, &[]), Ok(false));
        assert_eq!(loads(GATE, ".weight", &no_mtp, &[]), Ok(true));
        // Plain checkpoints without rotation tensors pass without a config.
        let plain: Vec<_> = rotated_names().into_iter().filter(|name| !name.contains("switch_mlp.") || name.starts_with("mtp.")).collect();
        check(None, &plain).unwrap();
    }

    #[test]
    fn oqh_glm_nextn_rotations_stay_unloaded_without_the_head() {
        let heads = crate::glm53::NEXTN_PREFIXES;
        let trunk = "model.language_model.layers.3.mlp.switch_mlp.gate_proj";
        let no_nextn = |name: &str| crate::glm53::text_tensor(name);
        for head in heads {
            // The mlx-vlm roots store the NextN layer under `block.`.
            let block = if head.contains("mtp.") { "block." } else { "" };
            let nextn = format!("{head}{block}mlp.switch_mlp.down_proj");
            let config = OqhConfig::V1 {
                tensors: [trunk, nextn.as_str()].into_iter().map(|prefix| (prefix.to_owned(), SPEC)).collect(),
            };
            // Without the head, its rotations neither load nor need tensors.
            assert_eq!(loads(&nextn, ".weight", &no_nextn, &heads), Ok(false), "{head}");
            let names: Vec<String> =
                [".weight", SCALES, BIASES, SIGNS].iter().map(|suffix| format!("{trunk}{suffix}")).collect();
            check_names(Some(&config), names.iter().map(String::as_str), &no_nextn, &heads).unwrap();
            // Other models keep treating a layer prefix as a trunk layer that must load.
            if block.is_empty() {
                assert!(loads(&nextn, ".weight", &no_nextn, &[]).is_err(), "{head}");
            }
            // With the head, its rotations load and need every tensor.
            let with_nextn = |name: &str| crate::glm53::text_tensor_with_mtp(name, true);
            assert_eq!(loads(&nextn, ".weight", &with_nextn, &heads), Ok(true), "{head}");
            assert!(check_names(Some(&config), names.iter().map(String::as_str), &with_nextn, &heads).is_err());
        }
        assert_eq!(loads(trunk, ".weight", &no_nextn, &heads), Ok(true));
        assert!(loads("model.language_model.layers.44.mlp.switch_mlp.up_proj", ".weight", &|_: &str| false, &heads).is_err());
    }

    #[test]
    fn oqh_check_names_rejects_incomplete_or_unlisted_rotation_tensors() {
        let config = config();
        for suffix in [".weight", SCALES, BIASES, SIGNS] {
            let names: Vec<_> = rotated_names().into_iter().filter(|name| *name != format!("{GATE}{suffix}")).collect();
            assert!(check(Some(&config), &names).is_err(), "missing {suffix}");
        }
        let cases = [
            format!("language_model.model.layers.0.mlp.switch_mlp.up_proj{SCALES}"),
            format!("language_model.model.layers.0.mlp.switch_mlp.up_proj{SIGNS}"),
            format!("mtp.layers.0.mlp.switch_mlp.down_proj{BIASES}"),
            format!("language_model.model.layers.0.mlp.switch_mlp.up_proj{ROW_SCALE}"),
            format!("{GATE}{ROW_SCALE}"),
            format!("{GATE}.scales"),
            format!("{DOWN}.biases"),
        ];
        for extra in cases {
            let mut names = rotated_names();
            names.push(extra.clone());
            assert!(check(Some(&config), &names).is_err(), "{extra}");
        }
        assert!(check(None, &rotated_names()).is_err(), "rotation tensors without a config");
        // A trunk projection that the model does not load (here without its `language_model.`
        // prefix) stops the load instead of running unrotated.
        let unprefixed = "model.layers.0.mlp.switch_mlp.gate_proj";
        let mut misnamed = config.clone();
        let OqhConfig::V1 { tensors } = &mut misnamed else { unreachable!() };
        tensors.insert(unprefixed.to_owned(), SPEC);
        let text = |name: &str| name.starts_with("language_model.");
        assert!(loads(unprefixed, ".weight", &text, &[]).is_err());
        let names: Vec<_> = rotated_names().into_iter().filter(|name| text(name)).collect();
        assert!(check_names(Some(&misnamed), names.iter().map(String::as_str), &text, &[]).is_err());
    }

    fn signs_bytes(values: &[f32], dtype: &str) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&value| match dtype {
                "F16" => {
                    let bits: u16 = if value == 1.0 { 0x3c00 } else if value == -1.0 { 0xbc00 } else if value == 0.0 { 0 } else { 0x7e00 };
                    bits.to_le_bytes().to_vec()
                }
                "BF16" => ((value.to_bits() >> 16) as u16).to_le_bytes().to_vec(),
                _ => value.to_bits().to_le_bytes().to_vec(),
            })
            .collect()
    }

    fn pattern(cols: usize) -> Vec<f32> {
        (0..cols).map(|c| if (c * 7 + c / 3) % 5 < 2 { -1.0 } else { 1.0 }).collect()
    }

    #[test]
    fn oqh_pack_signs_sets_a_bit_for_each_minus_one() {
        let cols = 512;
        let values = pattern(cols);
        let mut expected = vec![0u32; cols / 32];
        for (c, value) in values.iter().enumerate() {
            if *value < 0.0 {
                expected[c / 32] |= 1 << (c % 32);
            }
        }
        for dtype in ["F16", "BF16", "F32"] {
            let mask = pack_signs(GATE, SPEC, cols, dtype, &[2, 256], &signs_bytes(&values, dtype)).unwrap();
            assert_eq!(mask.words, expected, "{dtype}");
            assert_eq!((mask.block, mask.cols), (256, cols));
        }
        let block128 = OqhTensor { block: 128, ..SPEC };
        let mask = pack_signs(DOWN, block128, 640, "F16", &[5, 128], &signs_bytes(&pattern(640), "F16")).unwrap();
        assert_eq!(mask.words.len(), 20);
    }

    #[test]
    fn oqh_pack_signs_rejects_values_shapes_and_types() {
        let cols = 512;
        let good = pattern(cols);
        let bytes = |values: &[f32], dtype| signs_bytes(values, dtype);
        for bad in [0.0f32, f32::NAN, 2.0, -0.5] {
            let mut values = good.clone();
            values[300] = bad;
            for dtype in ["F16", "BF16", "F32"] {
                assert!(pack_signs(GATE, SPEC, cols, dtype, &[2, 256], &bytes(&values, dtype)).is_err(), "{bad} {dtype}");
            }
        }
        let mut negative_zero = bytes(&good, "F32");
        negative_zero[300 * 4..301 * 4].copy_from_slice(&(-0.0f32).to_bits().to_le_bytes());
        assert!(pack_signs(GATE, SPEC, cols, "F32", &[2, 256], &negative_zero).is_err());
        let f16 = bytes(&good, "F16");
        for shape in [&[256usize, 2][..], &[512], &[1, 512], &[2, 256, 1], &[4, 128]] {
            assert!(pack_signs(GATE, SPEC, cols, "F16", shape, &f16).is_err(), "{shape:?}");
        }
        assert!(pack_signs(GATE, SPEC, 640, "F16", &[2, 256], &f16).is_err(), "640 columns in blocks of 256");
        assert!(pack_signs(GATE, SPEC, cols, "U8", &[2, 256], &f16).is_err());
        assert!(pack_signs(GATE, SPEC, cols, "F16", &[2, 256], &f16[..1000]).is_err());
    }

    #[test]
    fn oqh_input_width_reads_the_packed_weight() {
        assert_eq!(input_width(GATE, SPEC, "U32", &[256, 512, 256]).unwrap(), 2048);
        let five = OqhTensor { bits: 5, ..SPEC };
        assert_eq!(input_width(DOWN, five, "U32", &[256, 2048, 80]).unwrap(), 512);
        assert!(input_width(GATE, SPEC, "U32", &[512, 256]).is_err(), "2D dense weight");
        assert!(input_width(GATE, SPEC, "BF16", &[256, 512, 2048]).is_err());
    }

    #[test]
    fn oqh_fingerprint_changes_with_any_sign_or_layout() {
        let config = config();
        let values = pattern(2048);
        let mask = pack_signs(GATE, SPEC, 2048, "F16", &[8, 256], &signs_bytes(&values, "F16")).unwrap();
        let base = [7u8; 32];
        let reference = fingerprint(base, &config, std::slice::from_ref(&mask));
        assert_ne!(reference, base);
        assert_eq!(reference, fingerprint(base, &config, std::slice::from_ref(&mask)));
        for bit in [0usize, 31, 777, 2047] {
            let mut flipped = mask.clone();
            flipped.words[bit / 32] ^= 1 << (bit % 32);
            assert_ne!(fingerprint(base, &config, &[flipped]), reference, "bit {bit}");
        }
        let mut wider = config.clone();
        let OqhConfig::V1 { tensors } = &mut wider else { unreachable!() };
        tensors.get_mut(DOWN).unwrap().bits = 5;
        assert_ne!(fingerprint(base, &wider, std::slice::from_ref(&mask)), reference);
        assert_ne!(fingerprint([8u8; 32], &config, std::slice::from_ref(&mask)), reference);
        assert_ne!(fingerprint(base, &config, &[]), reference);
    }
}
