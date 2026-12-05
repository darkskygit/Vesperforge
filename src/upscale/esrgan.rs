//! Real-ESRGAN checkpoints: RRDBNet (`RealESRGAN_x4plus`, `_x2plus`,
//! `_x4plus_anime_6B`) and SRVGGNetCompact (`realesr-general-x4v3`).
//!
//! RRDB keys are normalised from the three naming schemes in circulation
//! (BasicSR `conv_first/body.*`, original ESRGAN `model.*` and the older
//! `RRDB_trunk.*`) to the BasicSR names used by the native engine.

use std::collections::BTreeMap;

use super::{Arch, CanonicalTensor, PreparedWeights, UpscaleError, pth::Checkpoint, schema};

fn tensor(checkpoint: &BTreeMap<String, (Vec<usize>, Vec<f32>)>, name: &str) -> Result<(Vec<usize>, Vec<f32>), UpscaleError> {
    checkpoint.get(name).cloned().ok_or_else(|| UpscaleError::Schema(format!("missing tensor {name}")))
}

fn widen(checkpoint: &Checkpoint, rename: impl Fn(&str) -> Option<String>) -> Result<BTreeMap<String, (Vec<usize>, Vec<f32>)>, UpscaleError> {
    let mut out = BTreeMap::new();
    for (name, t) in &checkpoint.tensors {
        let Some(canonical) = rename(name) else {
            return schema(format!("unexpected tensor {name}"));
        };
        let data = t.to_f32()?;
        if data.iter().any(|v| !v.is_finite()) {
            return schema(format!("tensor {name} contains NaN or Inf"));
        }
        if out.insert(canonical.clone(), (t.shape.clone(), data)).is_some() {
            return schema(format!("normalised key collision at {canonical}"));
        }
    }
    Ok(out)
}

fn expect_shape(name: &str, got: &[usize], want: &[usize]) -> Result<(), UpscaleError> {
    if got != want {
        return schema(format!("{name}: shape {got:?}, expected {want:?}"));
    }
    Ok(())
}

/// Maps any of the three RRDB naming schemes to BasicSR names.
pub fn rrdb_key(name: &str, blocks_hint: Option<u32>) -> Option<String> {
    let (stem, suffix) = name.rsplit_once('.')?;
    if suffix != "weight" && suffix != "bias" {
        return None;
    }
    let parts: Vec<&str> = stem.split('.').collect();
    let canonical = match parts.as_slice() {
        ["conv_first"] | ["conv_body"] | ["conv_up1"] | ["conv_up2"] | ["conv_hr"] | ["conv_last"] => stem.to_owned(),
        ["body", b, rdb, conv] if rdb.starts_with("rdb") && conv.starts_with("conv") => format!("body.{b}.{rdb}.{conv}"),
        // Original ESRGAN: model.0 / model.1.sub.<b>.RDB<q>.conv<j>.0 / model.1.sub.<nb> / model.3,6,8,10
        ["model", "0"] => "conv_first".into(),
        ["model", "1", "sub", b, rdb, conv, "0"] if rdb.starts_with("RDB") => {
            format!("body.{b}.rdb{}.{conv}", &rdb[3..])
        }
        ["model", "1", "sub", b] if blocks_hint.is_none_or(|n| b.parse::<u32>().ok() == Some(n)) => "conv_body".into(),
        ["model", "3"] => "conv_up1".into(),
        ["model", "6"] => "conv_up2".into(),
        ["model", "8"] => "conv_hr".into(),
        ["model", "10"] => "conv_last".into(),
        // Older BasicSR: RRDB_trunk.<b>.RDB<q>.conv<j> / trunk_conv / upconv1,2 / HRconv
        ["RRDB_trunk", b, rdb, conv] if rdb.starts_with("RDB") => format!("body.{b}.rdb{}.{conv}", &rdb[3..]),
        ["trunk_conv"] => "conv_body".into(),
        ["upconv1"] => "conv_up1".into(),
        ["upconv2"] => "conv_up2".into(),
        ["HRconv"] => "conv_hr".into(),
        _ => return None,
    };
    Some(format!("{canonical}.{suffix}"))
}

pub fn prepare_rrdb(checkpoint: &Checkpoint) -> Result<PreparedWeights, UpscaleError> {
    // The original ESRGAN layout stores conv_body as model.1.sub.<nb>, where
    // nb is the number of RRDB blocks; find it first.
    let blocks_hint = checkpoint
        .tensors
        .keys()
        .filter_map(|k| k.strip_prefix("model.1.sub."))
        .filter_map(|rest| rest.split('.').next()?.parse::<u32>().ok())
        .max();
    let map = widen(checkpoint, |name| rrdb_key(name, blocks_hint))?;
    let (first, _) = tensor(&map, "conv_first.weight")?;
    if first.len() != 4 {
        return schema("conv_first.weight must be 4-D");
    }
    let features = first[0];
    let unshuffle = match first[1] {
        3 => 1,
        12 => 2,
        48 => 4,
        other => return schema(format!("unsupported RRDB input channels {other} (expected 3, 12 or 48 for RGB)")),
    };
    let mut blocks = 0usize;
    while map.contains_key(&format!("body.{blocks}.rdb1.conv1.weight")) {
        blocks += 1;
    }
    if blocks == 0 {
        return schema("no RRDB blocks found");
    }
    let growth = tensor(&map, "body.0.rdb1.conv1.weight")?.0[0];
    let expected = rrdb_layout(blocks, features, growth, unshuffle);
    finish(map, expected, Arch::Rrdb { blocks: blocks as u32, features: features as u32, growth: growth as u32, unshuffle: unshuffle as u32 })
}

/// Every RRDBNet tensor (BasicSR names, PyTorch shapes).
pub fn rrdb_layout(blocks: usize, features: usize, growth: usize, unshuffle: usize) -> Vec<(String, Vec<usize>)> {
    let mut expected: Vec<(String, Vec<usize>)> = Vec::new();
    let mut conv = |name: String, o: usize, i: usize| {
        expected.push((format!("{name}.weight"), vec![o, i, 3, 3]));
        expected.push((format!("{name}.bias"), vec![o]));
    };
    conv("conv_first".into(), features, 3 * unshuffle * unshuffle);
    for b in 0..blocks {
        for q in 1..=3 {
            for j in 1..=4 {
                conv(format!("body.{b}.rdb{q}.conv{j}"), growth, features + growth * (j - 1));
            }
            conv(format!("body.{b}.rdb{q}.conv5"), features, features + 4 * growth);
        }
    }
    for name in ["conv_body", "conv_up1", "conv_up2", "conv_hr"] {
        conv(name.into(), features, features);
    }
    conv("conv_last".into(), 3, features);
    expected
}

/// Every SRVGGNetCompact tensor (`body.<i>` names, PyTorch shapes).
pub fn compact_layout(convs: usize, features: usize, scale: usize) -> Vec<(String, Vec<usize>)> {
    let mut expected = Vec::new();
    for i in 0..=convs {
        let input = if i == 0 { 3 } else { features };
        expected.push((format!("body.{}.weight", 2 * i), vec![features, input, 3, 3]));
        expected.push((format!("body.{}.bias", 2 * i), vec![features]));
        expected.push((format!("body.{}.weight", 2 * i + 1), vec![features]));
    }
    let last = 2 * convs + 2;
    expected.push((format!("body.{last}.weight"), vec![3 * scale * scale, features, 3, 3]));
    expected.push((format!("body.{last}.bias"), vec![3 * scale * scale]));
    expected
}

pub fn looks_compact(checkpoint: &Checkpoint) -> bool {
    checkpoint.tensors.contains_key("body.0.weight")
        && checkpoint.tensors.get("body.1.weight").is_some_and(|t| t.shape.len() == 1)
}

pub fn prepare_compact(checkpoint: &Checkpoint) -> Result<PreparedWeights, UpscaleError> {
    let map = widen(checkpoint, |name| {
        let rest = name.strip_prefix("body.")?;
        let (index, suffix) = rest.split_once('.')?;
        (index.parse::<u32>().is_ok() && (suffix == "weight" || suffix == "bias")).then(|| name.to_owned())
    })?;
    let (first, _) = tensor(&map, "body.0.weight")?;
    if first.len() != 4 || first[1] != 3 {
        return schema("SRVGGNetCompact must take RGB input");
    }
    let features = first[0];
    let last_index = map
        .keys()
        .filter_map(|k| k.strip_prefix("body.")?.split('.').next()?.parse::<usize>().ok())
        .max()
        .unwrap_or(0);
    if last_index < 4 || last_index % 2 != 0 {
        return schema("SRVGGNetCompact layer sequence is incomplete");
    }
    let convs = last_index / 2 - 1;
    let (tail, _) = tensor(&map, &format!("body.{last_index}.weight"))?;
    let out = tail.first().copied().unwrap_or(0);
    let scale = (1..=8).find(|s| 3 * s * s == out).ok_or_else(|| {
        UpscaleError::Schema(format!("SRVGGNetCompact tail has {out} channels, not 3*s^2"))
    })?;
    let expected = compact_layout(convs, features, scale);
    finish(map, expected, Arch::Compact { convs: convs as u32, features: features as u32, scale: scale as u32 })
}

pub(crate) fn finish(
    mut map: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    expected: Vec<(String, Vec<usize>)>,
    arch: Arch,
) -> Result<PreparedWeights, UpscaleError> {
    let mut tensors = Vec::with_capacity(expected.len());
    for (name, shape) in expected {
        let Some((got, data)) = map.remove(&name) else {
            return schema(format!("missing tensor {name}"));
        };
        expect_shape(&name, &got, &shape)?;
        tensors.push(CanonicalTensor { name, shape, data });
    }
    if let Some(extra) = map.keys().next() {
        return schema(format!("unexpected tensor {extra}"));
    }
    Ok(PreparedWeights { arch, tensors })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rrdb_key_schemes() {
        assert_eq!(rrdb_key("model.0.weight", Some(23)).as_deref(), Some("conv_first.weight"));
        assert_eq!(rrdb_key("model.1.sub.5.RDB2.conv3.0.bias", Some(23)).as_deref(), Some("body.5.rdb2.conv3.bias"));
        assert_eq!(rrdb_key("model.1.sub.23.weight", Some(23)).as_deref(), Some("conv_body.weight"));
        assert_eq!(rrdb_key("model.10.bias", None).as_deref(), Some("conv_last.bias"));
        assert_eq!(rrdb_key("RRDB_trunk.0.RDB1.conv1.weight", None).as_deref(), Some("body.0.rdb1.conv1.weight"));
        assert_eq!(rrdb_key("HRconv.weight", None).as_deref(), Some("conv_hr.weight"));
        assert_eq!(rrdb_key("body.22.rdb3.conv5.weight", None).as_deref(), Some("body.22.rdb3.conv5.weight"));
        assert_eq!(rrdb_key("model.2.weight", None), None);
        assert_eq!(rrdb_key("conv_first.running_mean", None), None);
    }
}
