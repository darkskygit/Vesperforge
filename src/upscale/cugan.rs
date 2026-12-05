//! Real-CUGAN checkpoints (`up2x/up3x/up4x` standard and `pro-*` variants).
//!
//! Standard checkpoints are legacy PyTorch streams, Pro checkpoints are ZIP
//! files with a top-level integer `pro = 1`; both are read by [`super::pth`].
//! Every tensor of the UpCunet topology is checked against its exact shape.

use std::collections::BTreeMap;

use super::{Arch, PreparedWeights, UpscaleError, esrgan::finish, pth::Checkpoint, schema};

/// `(name prefix, out, in, kernel)` of every convolution, per scale. The
/// SE blocks are 1x1 convolutions; transposed convolutions keep PyTorch's
/// `[in, out, k, k]` storage order (the native loader swaps them).
fn layers(scale: u32) -> Vec<(String, [usize; 4])> {
    let u2_in = if scale == 4 { 64 } else { 3 };
    let bottom1 = match scale {
        2 => [64, 3, 4, 4],
        3 => [64, 3, 5, 5],
        _ => [64, 64, 4, 4],
    };
    let bottom2 = if scale == 4 { [64, 64, 3, 3] } else { [3, 64, 3, 3] };
    let mut v: Vec<(&str, [usize; 4])> = vec![
        ("unet1.conv1.conv.0", [32, 3, 3, 3]),
        ("unet1.conv1.conv.2", [64, 32, 3, 3]),
        ("unet1.conv1_down", [64, 64, 2, 2]),
        ("unet1.conv2.conv.0", [128, 64, 3, 3]),
        ("unet1.conv2.conv.2", [64, 128, 3, 3]),
        ("unet1.conv2.seblock.conv1", [8, 64, 1, 1]),
        ("unet1.conv2.seblock.conv2", [64, 8, 1, 1]),
        ("unet1.conv2_up", [64, 64, 2, 2]),
        ("unet1.conv3", [64, 64, 3, 3]),
        ("unet1.conv_bottom", bottom1),
        ("unet2.conv1.conv.0", [32, u2_in, 3, 3]),
        ("unet2.conv1.conv.2", [64, 32, 3, 3]),
        ("unet2.conv1_down", [64, 64, 2, 2]),
        ("unet2.conv2.conv.0", [64, 64, 3, 3]),
        ("unet2.conv2.conv.2", [128, 64, 3, 3]),
        ("unet2.conv2.seblock.conv1", [16, 128, 1, 1]),
        ("unet2.conv2.seblock.conv2", [128, 16, 1, 1]),
        ("unet2.conv2_down", [128, 128, 2, 2]),
        ("unet2.conv3.conv.0", [256, 128, 3, 3]),
        ("unet2.conv3.conv.2", [128, 256, 3, 3]),
        ("unet2.conv3.seblock.conv1", [16, 128, 1, 1]),
        ("unet2.conv3.seblock.conv2", [128, 16, 1, 1]),
        ("unet2.conv3_up", [128, 128, 2, 2]),
        ("unet2.conv4.conv.0", [64, 128, 3, 3]),
        ("unet2.conv4.conv.2", [64, 64, 3, 3]),
        ("unet2.conv4.seblock.conv1", [8, 64, 1, 1]),
        ("unet2.conv4.seblock.conv2", [64, 8, 1, 1]),
        ("unet2.conv4_up", [64, 64, 2, 2]),
        ("unet2.conv5", [64, 64, 3, 3]),
        ("unet2.conv_bottom", bottom2),
    ];
    if scale == 4 {
        v.push(("conv_final", [12, 64, 3, 3]));
    }
    v.into_iter().map(|(n, s)| (n.to_owned(), s)).collect()
}

/// Bias length: output channels (for transposed convs, storage dim 1).
fn bias_len(name: &str, shape: [usize; 4]) -> usize {
    let transposed = matches!(name, "unet1.conv2_up" | "unet1.conv_bottom" | "unet2.conv3_up" | "unet2.conv4_up");
    if transposed { shape[1] } else { shape[0] }
}

/// Every UpCunet tensor (official names, PyTorch shapes).
pub fn layout(scale: u32) -> Vec<(String, Vec<usize>)> {
    let mut expected = Vec::new();
    for (name, shape) in layers(scale) {
        expected.push((format!("{name}.weight"), shape.to_vec()));
        expected.push((format!("{name}.bias"), vec![bias_len(&name, shape)]));
    }
    expected
}

pub fn detect_scale(checkpoint: &Checkpoint) -> Result<u32, UpscaleError> {
    if checkpoint.tensors.contains_key("conv_final.weight") {
        return Ok(4);
    }
    match checkpoint.tensors.get("unet1.conv_bottom.weight").map(|t| t.shape.as_slice()) {
        Some([64, 3, 4, 4]) => Ok(2),
        Some([64, 3, 5, 5]) => Ok(3),
        other => schema(format!("unrecognised Real-CUGAN unet1.conv_bottom shape {other:?}")),
    }
}

pub fn prepare(checkpoint: &Checkpoint) -> Result<PreparedWeights, UpscaleError> {
    let scale = detect_scale(checkpoint)?;
    let pro = checkpoint.cugan_pro();
    let mut map = BTreeMap::new();
    for (name, t) in &checkpoint.tensors {
        let data = t.to_f32()?;
        if data.iter().any(|v| !v.is_finite()) {
            return schema(format!("tensor {name} contains NaN or Inf"));
        }
        map.insert(name.clone(), (t.shape.clone(), data));
    }
    finish(map, layout(scale), Arch::Cugan { scale, pro })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_counts_match_official_files() {
        // 60 tensors for 2x/3x, 62 for 4x.
        assert_eq!(layers(2).len() * 2, 60);
        assert_eq!(layers(3).len() * 2, 60);
        assert_eq!(layers(4).len() * 2, 62);
        let params = |s| -> usize {
            layers(s).iter().map(|(n, sh)| sh.iter().product::<usize>() + bias_len(n, *sh)).sum()
        };
        assert_eq!(params(2), 1_284_598);
        assert_eq!(params(3), 1_286_326);
        assert_eq!(params(4), 1_406_812);
    }
}
