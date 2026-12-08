//! 6-step PDD scheduler, checkpoint detection and Staged sequential lifecycle
//! driver for `MiniMax-H3-Image`.

use std::error::Error;
use std::ffi::{CString, OsStr, c_char, c_void};
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;

use serde::Deserialize;

use crate::h3_cond::TOKEN_TAG_TEXT;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const MAX_CONFIG_JSON_BYTES: u64 = 1024 * 1024;
const H3_MIN_DIM: i32 = 32;
const H3_MAX_DIM: i32 = 4096;
const H3_MAX_TOKENS: usize = 4096;

/// Official 6-step PDD sigma schedule for MiniMax-H3-Image (`pdd_config.json`).
pub const H3_PDD_SIGMAS: [f32; 7] = [
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
];

/// Detected image checkpoint family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageModelKind {
    MossImage,
    MinimaxH3Image,
}

impl ImageModelKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MossImage => "moss-image",
            Self::MinimaxH3Image => "minimax-h3-image",
        }
    }
}

/// One PDD denoising step after FP32 round-trip of sigma.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct H3PddStep {
    pub step_index: usize,
    pub t_k: f32,
    pub sigma_eff_k: f32,
    pub sigma_eff_next: f32,
    pub dt: f32,
}

/// Computes the FP32 round-trip PDD schedule:
/// `t_k = f32(1 - f32(sigma_k))`, `sigma_eff_k = 1 - t_k`,
/// `dt_k = sigma_eff_k - sigma_eff_{k+1}`.
pub fn h3_pdd_schedule(sigmas: &[f32]) -> Result<Vec<H3PddStep>> {
    if sigmas.len() < 2
        || sigmas.first() != Some(&1.0)
        || sigmas.last() != Some(&0.0)
        || sigmas
            .windows(2)
            .any(|pair| !pair[0].is_finite() || !pair[1].is_finite() || pair[0] <= pair[1])
    {
        return Err(
            "Invalid H3 sigma schedule (expected finite decreasing values from 1.0 to 0.0)".into(),
        );
    }
    let t_vals: Vec<f32> = sigmas.iter().map(|&s| 1.0f32 - s).collect();
    let s_eff: Vec<f32> = t_vals.iter().map(|&t| 1.0f32 - t).collect();
    let mut steps = Vec::with_capacity(sigmas.len() - 1);
    for k in 0..(sigmas.len() - 1) {
        steps.push(H3PddStep {
            step_index: k,
            t_k: t_vals[k],
            sigma_eff_k: s_eff[k],
            sigma_eff_next: s_eff[k + 1],
            dt: s_eff[k] - s_eff[k + 1],
        });
    }
    Ok(steps)
}

fn read_small_json(path: &Path) -> Option<String> {
    if path.extension() != Some(OsStr::new("json")) {
        return None;
    }
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > MAX_CONFIG_JSON_BYTES {
        return None;
    }
    fs::read_to_string(path).ok()
}

/// Detects whether a checkpoint root or explicit component paths belong to
/// `MiniMax-H3-Image` (Diffusers directory layout) or `MOSS-Image`.
pub fn detect_image_checkpoint(
    model_root: &Path,
    transformer: Option<&Path>,
    text_encoder: Option<&Path>,
    vae: Option<&Path>,
) -> ImageModelKind {
    for index_name in ["modular_model_index.json", "model_index.json"] {
        if let Some(text) = read_small_json(&model_root.join(index_name)) {
            if text.contains("MiniMaxH3") || text.contains("minimax_h3") || text.contains("H3Image")
            {
                return ImageModelKind::MinimaxH3Image;
            }
        }
    }

    let tf_config_from_arg = transformer.and_then(|p| {
        if p.is_dir() {
            Some(p.join("config.json"))
        } else if p.extension() == Some(OsStr::new("json")) {
            Some(p.to_path_buf())
        } else {
            None
        }
    });
    let tf_candidates = [
        tf_config_from_arg,
        Some(model_root.join("transformer_diffusers/config.json")),
    ];
    for tf_config in tf_candidates.into_iter().flatten() {
        if let Some(text) = read_small_json(&tf_config) {
            if text.contains("MiniMaxH3") || text.contains("pdd") || text.contains("5376") {
                return ImageModelKind::MinimaxH3Image;
            }
        }
    }

    if model_root.join("transformer_diffusers").is_dir()
        && model_root.join("text_encoder").is_dir()
        && model_root.join("vae_diffusers").is_dir()
    {
        return ImageModelKind::MinimaxH3Image;
    }

    if transformer.is_some_and(Path::is_dir)
        && text_encoder.is_some_and(Path::is_dir)
        && vae.is_some_and(Path::is_dir)
    {
        return ImageModelKind::MinimaxH3Image;
    }

    ImageModelKind::MossImage
}

/// Resolved component paths for a Diffusers `MiniMax-H3-Image` checkpoint.
pub struct H3CheckpointPaths {
    pub text_encoder: PathBuf,
    pub transformer: PathBuf,
    pub vae: PathBuf,
    pub tokenizer: PathBuf,
}

pub fn resolve_h3_paths(
    model_root: &Path,
    transformer: Option<PathBuf>,
    text_encoder: Option<PathBuf>,
    vae: Option<PathBuf>,
    tokenizer: Option<PathBuf>,
) -> H3CheckpointPaths {
    H3CheckpointPaths {
        text_encoder: text_encoder.unwrap_or_else(|| model_root.join("text_encoder")),
        transformer: transformer.unwrap_or_else(|| model_root.join("transformer_diffusers")),
        vae: vae.unwrap_or_else(|| model_root.join("vae_diffusers")),
        tokenizer: tokenizer.unwrap_or_else(|| model_root.join("tokenizer/tokenizer.json")),
    }
}

#[derive(Deserialize)]
struct VaeConfigStats {
    latents_mean: Option<Vec<f32>>,
    latents_std: Option<Vec<f32>>,
}

/// Reads required 24-channel `latents_mean` and `latents_std` from
/// `vae_diffusers/config.json`. Fails closed when missing or invalid.
pub fn load_vae_latent_stats(vae_path: &Path) -> Result<([f32; 24], [f32; 24])> {
    let config_path = if vae_path.is_dir() {
        vae_path.join("config.json")
    } else {
        vae_path
            .parent()
            .ok_or("VAE path has no parent directory for config.json")?
            .join("config.json")
    };
    let text = read_small_json(&config_path)
        .ok_or_else(|| format!("Missing or unreadable H3 VAE config {}", config_path.display()))?;
    let parsed: VaeConfigStats = serde_json::from_str(&text)?;
    let (Some(mean), Some(std)) = (parsed.latents_mean, parsed.latents_std) else {
        return Err(format!(
            "Missing latents_mean or latents_std in {}",
            config_path.display()
        )
        .into());
    };
    if mean.len() != 24 || std.len() != 24 {
        return Err(format!(
            "Expected 24-channel latents_mean and latents_std in {}, got {} and {}",
            config_path.display(),
            mean.len(),
            std.len()
        )
        .into());
    }
    if mean.iter().any(|v| !v.is_finite()) || std.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(format!(
            "Invalid non-finite or non-positive latent statistics in {}",
            config_path.display()
        )
        .into());
    }
    let mut mean_arr = [0.0f32; 24];
    let mut std_arr = [1.0f32; 24];
    mean_arr.copy_from_slice(&mean);
    std_arr.copy_from_slice(&std);
    Ok((mean_arr, std_arr))
}

pub struct H3ImageRequest<'a> {
    pub text_encoder: &'a Path,
    pub transformer: &'a Path,
    pub vae: &'a Path,
    pub output: &'a Path,
    pub noise_file: Option<&'a Path>,
    pub dump_stages_dir: Option<&'a Path>,
    pub token_ids: &'a [u32],
    pub token_tags: &'a [i32],
    pub sigmas: &'a [f32],
    pub width: i32,
    pub height: i32,
    pub seed: u64,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct H3ImageReceipt {
    pub total_seconds: f64,
    pub encode_seconds: f64,
    pub denoise_seconds: f64,
    pub decode_seconds: f64,
    pub steps: usize,
}

#[repr(C)]
struct NativeH3ImageRequest {
    text_encoder: *const c_char,
    transformer: *const c_char,
    vae: *const c_char,
    output: *const c_char,
    noise_file: *const c_char,
    dump_stages_dir: *const c_char,
    token_ids: *const u32,
    token_count: usize,
    token_tags: *const i32,
    sigmas: *const f32,
    sigma_count: usize,
    latents_mean: *const f32,
    latents_std: *const f32,
    width: i32,
    height: i32,
    seed: u64,
}

unsafe extern "C" {
    fn vf_h3_image_generate(
        req: *const c_void,
        receipt: *mut c_void,
        error: *mut c_char,
        error_cap: usize,
    ) -> i32;
}

fn c_path(path: &Path) -> Result<CString> {
    Ok(CString::new(path.as_os_str().as_bytes())?)
}

fn c_error_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// Runs the Staged sequential MiniMax-H3-Image pipeline natively on Apple MLX.
pub fn generate_h3_image(request: &H3ImageRequest<'_>) -> Result<H3ImageReceipt> {
    let steps = h3_pdd_schedule(request.sigmas)?;
    if steps.len() != H3_PDD_SIGMAS.len() - 1 {
        return Err("MiniMax-H3-Image requires the 6-step PDD schedule (7 sigma values)".into());
    }
    if request.token_ids.is_empty()
        || request.token_ids.len() > H3_MAX_TOKENS
        || request.token_ids.len() != request.token_tags.len()
    {
        return Err("H3 token_ids and token_tags must have 1 to 4096 matching entries".into());
    }
    if request.token_tags.iter().any(|&tag| tag != TOKEN_TAG_TEXT) {
        return Err("MiniMax-H3-Image text-to-image requires all token_tags to be text (1)".into());
    }
    if [request.width, request.height]
        .into_iter()
        .any(|n| !(H3_MIN_DIM..=H3_MAX_DIM).contains(&n) || n % 32 != 0)
    {
        return Err("MiniMax-H3-Image width and height must be multiples of 32 from 32 to 4096".into());
    }

    let (latents_mean, latents_std) = load_vae_latent_stats(request.vae)?;
    let text_encoder = c_path(request.text_encoder)?;
    let transformer = c_path(request.transformer)?;
    let vae = c_path(request.vae)?;
    let output = c_path(request.output)?;
    let noise_file = request.noise_file.map(c_path).transpose()?;
    let dump_dir = request.dump_stages_dir.map(c_path).transpose()?;

    let native_req = NativeH3ImageRequest {
        text_encoder: text_encoder.as_ptr(),
        transformer: transformer.as_ptr(),
        vae: vae.as_ptr(),
        output: output.as_ptr(),
        noise_file: noise_file.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
        dump_stages_dir: dump_dir.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
        token_ids: request.token_ids.as_ptr(),
        token_count: request.token_ids.len(),
        token_tags: request.token_tags.as_ptr(),
        sigmas: request.sigmas.as_ptr(),
        sigma_count: request.sigmas.len(),
        latents_mean: latents_mean.as_ptr(),
        latents_std: latents_std.as_ptr(),
        width: request.width,
        height: request.height,
        seed: request.seed,
    };

    let mut receipt = H3ImageReceipt::default();
    let mut error_buf = vec![0u8; 1024];
    // SAFETY: all pointers live for the duration of the synchronous FFI call.
    let rc = unsafe {
        vf_h3_image_generate(
            (&native_req as *const NativeH3ImageRequest).cast(),
            (&mut receipt as *mut H3ImageReceipt).cast(),
            error_buf.as_mut_ptr().cast(),
            error_buf.len(),
        )
    };
    if rc != 0 {
        return Err(c_error_string(&error_buf).into());
    }
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h3_cond::TOKEN_TAG_VISUAL;

    #[test]
    fn pdd_schedule_matches_six_step_fp32_roundtrip() {
        let steps = h3_pdd_schedule(&H3_PDD_SIGMAS).unwrap();
        assert_eq!(steps.len(), 6);
        assert_eq!(steps[0].t_k, 0.0);
        assert_eq!(steps[0].sigma_eff_k, 1.0);
        assert_eq!(steps[5].sigma_eff_next, 0.0);
        for step in &steps {
            assert!(step.dt > 0.0);
        }
        let total_dt: f32 = steps.iter().map(|s| s.dt).sum();
        assert!((total_dt - 1.0).abs() < 1e-6);
    }

    #[test]
    fn checkpoint_detection_ignores_non_json_weight_files_and_validates_vae_stats() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("vf_test_h3_detect_diffusers_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("transformer_diffusers")).unwrap();
        fs::create_dir_all(tmp.join("text_encoder")).unwrap();
        fs::create_dir_all(tmp.join("vae_diffusers")).unwrap();
        fs::write(
            tmp.join("modular_model_index.json"),
            r#"{"_class_name": "MiniMaxH3ImageModularPipeline"}"#,
        )
        .unwrap();
        assert_eq!(
            detect_image_checkpoint(&tmp, None, None, None),
            ImageModelKind::MinimaxH3Image
        );
        let paths = resolve_h3_paths(&tmp, None, None, None, None);
        assert_eq!(paths.transformer, tmp.join("transformer_diffusers"));
        assert_eq!(paths.vae, tmp.join("vae_diffusers"));

        // Missing vae_diffusers/config.json must fail closed rather than fall back to identity.
        assert!(load_vae_latent_stats(&paths.vae).is_err());

        let mean: Vec<f32> = (0..24).map(|i| i as f32 * 0.1).collect();
        let std: Vec<f32> = (0..24).map(|i| 1.0 + i as f32 * 0.05).collect();
        fs::write(
            tmp.join("vae_diffusers/config.json"),
            serde_json::json!({"latents_mean": mean, "latents_std": std}).to_string(),
        )
        .unwrap();
        let (loaded_mean, loaded_std) = load_vae_latent_stats(&paths.vae).unwrap();
        assert!((loaded_mean[5] - 0.5).abs() < 1e-6);
        assert!((loaded_std[4] - 1.2).abs() < 1e-6);
        let _ = fs::remove_dir_all(&tmp);

        // Passing a .safetensors file path to --transformer must never read its contents.
        let moss_tmp = std::env::temp_dir().join(format!("vf_test_moss_detect_{pid}"));
        let _ = fs::remove_dir_all(&moss_tmp);
        fs::create_dir_all(moss_tmp.join("DiffusionModels")).unwrap();
        let weight_file = moss_tmp.join("DiffusionModels/moss_image_sft_bf16.safetensors");
        fs::write(&weight_file, b"MiniMaxH3 pdd 5376 fake binary header").unwrap();
        assert_eq!(
            detect_image_checkpoint(&moss_tmp, Some(&weight_file), None, None),
            ImageModelKind::MossImage
        );
        let _ = fs::remove_dir_all(&moss_tmp);
    }

    #[test]
    fn generate_h3_image_rejects_invalid_bounds_and_visual_tags() {
        let p = Path::new("/nonexistent");
        let base = H3ImageRequest {
            text_encoder: p,
            transformer: p,
            vae: p,
            output: p,
            noise_file: None,
            dump_stages_dir: None,
            token_ids: &[1, 2],
            token_tags: &[TOKEN_TAG_TEXT, TOKEN_TAG_TEXT],
            sigmas: &H3_PDD_SIGMAS,
            width: 1024,
            height: 1024,
            seed: 42,
        };
        let bad_tags = H3ImageRequest {
            token_tags: &[TOKEN_TAG_TEXT, TOKEN_TAG_VISUAL],
            ..base
        };
        assert!(generate_h3_image(&bad_tags).is_err());

        let bad_dim = H3ImageRequest { width: 4128, ..base };
        assert!(generate_h3_image(&bad_dim).is_err());

        let bad_sigmas = H3ImageRequest {
            sigmas: &[1.0, 0.5, 0.0],
            ..base
        };
        assert!(generate_h3_image(&bad_sigmas).is_err());
    }
}
