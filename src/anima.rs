//! Dual-tokenizer conditioning, path resolution, and staged native driver for
//! Anima (Qwen3-0.6B + AnimaTextConditioner + CosmosTransformer3DModel + z16 VAE).

use std::error::Error;
use std::ffi::{CString, OsStr, c_char, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;

use tokenizers::{Tokenizer, TruncationDirection, TruncationParams, TruncationStrategy};

use crate::image_flow::{
    ErSde3Coeffs, FlowSampler, FlowSchedule, er_sde3_step_coeffs, static_shift_sigmas,
};
use crate::image_manifest::AnimaPaths;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

pub const ANIMA_MAX_TEXT_TOKENS: usize = 512;
pub const ANIMA_MIN_DIM: i32 = 16;
pub const ANIMA_MAX_DIM: i32 = 4096;
pub const ANIMA_DEFAULT_SHIFT: f32 = 3.0;
pub const ANIMA_T5_EOS_ID: u32 = 1;

/// Tokenized Qwen3 and T5 inputs for a single prompt branch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnimaPromptTokens {
    pub qwen_ids: Vec<u32>,
    pub qwen_mask: Vec<i32>,
    pub t5_ids: Vec<u32>,
    pub t5_mask: Vec<i32>,
}

/// LoRA adapter path and merge scale.
#[derive(Clone, Debug)]
pub struct AnimaLoraSpec {
    pub path: PathBuf,
    pub scale: f32,
}

/// High-level generation request for `generate_anima_image`.
pub struct AnimaRequest<'a> {
    pub paths: &'a AnimaPaths,
    pub prompt: &'a str,
    pub negative_prompt: &'a str,
    pub output: &'a Path,
    pub noise_file: Option<&'a Path>,
    pub dump_stages_dir: Option<&'a Path>,
    pub loras: &'a [AnimaLoraSpec],
    pub sampler: FlowSampler,
    pub schedule: FlowSchedule,
    pub steps: usize,
    pub cfg_scale: f32,
    pub shift: f32,
    pub width: i32,
    pub height: i32,
    pub seed: u64,
}

/// Timing and architecture receipt returned by the native Anima runner.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct AnimaReceipt {
    pub total_seconds: f64,
    pub encode_seconds: f64,
    pub denoise_seconds: f64,
    pub decode_seconds: f64,
    pub steps: usize,
    pub dit_layers: i32,
    pub conditioner_layers: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct NativeErSde3StepCoeffs {
    x_scale: f32,
    d0_scale: f32,
    d1_scale: f32,
    d2_scale: f32,
    noise_scale: f32,
}

impl From<ErSde3Coeffs> for NativeErSde3StepCoeffs {
    fn from(c: ErSde3Coeffs) -> Self {
        Self {
            x_scale: c.x_scale,
            d0_scale: c.d0_scale,
            d1_scale: c.d1_scale,
            d2_scale: c.d2_scale,
            noise_scale: c.noise_scale,
        }
    }
}

#[repr(C)]
struct NativeAnimaRequest {
    text_encoder: *const c_char,
    conditioner: *const c_char,
    transformer: *const c_char,
    vae: *const c_char,
    output: *const c_char,
    noise_file: *const c_char,
    dump_stages_dir: *const c_char,
    lora_paths: *const *const c_char,
    lora_scales: *const f32,
    lora_count: usize,
    pos_qwen_ids: *const u32,
    pos_qwen_mask: *const i32,
    pos_qwen_len: usize,
    pos_t5_ids: *const u32,
    pos_t5_mask: *const i32,
    pos_t5_len: usize,
    neg_qwen_ids: *const u32,
    neg_qwen_mask: *const i32,
    neg_qwen_len: usize,
    neg_t5_ids: *const u32,
    neg_t5_mask: *const i32,
    neg_t5_len: usize,
    sigmas: *const f32,
    sigma_count: usize,
    er_sde_coeffs: *const NativeErSde3StepCoeffs,
    sampler_kind: i32,
    cfg_scale: f32,
    width: i32,
    height: i32,
    seed: u64,
}

unsafe extern "C" {
    fn vf_anima_generate(
        req: *const c_void,
        receipt: *mut c_void,
        error: *mut c_char,
        error_cap: usize,
    ) -> i32;
}

/// Loads a `tokenizer.json` file for Qwen3 or T5. Rejects bare `spiece.model`
/// paths with an explicit error pointing to `t5_tokenizer/tokenizer.json`.
pub fn load_anima_tokenizer(path: &Path, role: &str) -> Result<Tokenizer> {
    if path.file_name() == Some(OsStr::new("spiece.model"))
        || path.extension() == Some(OsStr::new("model"))
    {
        return Err(format!(
            "Unsupported {role} tokenizer file {}: pass t5_tokenizer/tokenizer.json instead of bare spiece.model",
            path.display()
        )
        .into());
    }
    let file = if path.is_dir() {
        let json = path.join("tokenizer.json");
        if !json.is_file() && path.join("spiece.model").is_file() {
            return Err(format!(
                "Directory {} contains spiece.model without tokenizer.json: pass t5_tokenizer/tokenizer.json",
                path.display()
            )
            .into());
        }
        json
    } else {
        path.to_path_buf()
    };

    let mut tokenizer = Tokenizer::from_file(&file)
        .map_err(|e| format!("Load {role} tokenizer {}: {e}", file.display()))?;
    configure_truncation(&mut tokenizer, ANIMA_MAX_TEXT_TOKENS)?;
    Ok(tokenizer)
}

fn configure_truncation(tokenizer: &mut Tokenizer, max_length: usize) -> Result<()> {
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length,
            strategy: TruncationStrategy::LongestFirst,
            stride: 0,
            direction: TruncationDirection::Right,
        }))
        .map_err(|e| format!("Configure tokenizer truncation to {max_length}: {e}"))?;
    Ok(())
}

/// Encodes a prompt on the Qwen3 side (`add_special_tokens = false`, no chat
/// template). Empty prompts map to `ids = [0], mask = [0]` so the native
/// conditioner zeroes the single-token hidden state.
pub fn encode_anima_qwen(tokenizer: &Tokenizer, prompt: &str) -> Result<(Vec<u32>, Vec<i32>)> {
    if prompt.is_empty() {
        return Ok((vec![0], vec![0]));
    }
    let mut tok = tokenizer.clone();
    configure_truncation(&mut tok, ANIMA_MAX_TEXT_TOKENS)?;
    let enc = tok
        .encode(prompt, false)
        .map_err(|e| format!("Encode Qwen3 prompt: {e}"))?;
    let ids = enc.get_ids().to_vec();
    if ids.is_empty() {
        return Ok((vec![0], vec![0]));
    }
    let mask = vec![1i32; ids.len()];
    Ok((ids, mask))
}

/// Encodes a prompt on the T5 side (`add_special_tokens = true`) with
/// pre-postprocessor truncation to 512 so trailing `</s> = 1` is preserved.
/// Empty prompts produce `ids = [1], mask = [1]`.
pub fn encode_anima_t5(tokenizer: &Tokenizer, prompt: &str) -> Result<(Vec<u32>, Vec<i32>)> {
    let mut tok = tokenizer.clone();
    configure_truncation(&mut tok, ANIMA_MAX_TEXT_TOKENS)?;
    let enc = tok
        .encode(prompt, true)
        .map_err(|e| format!("Encode T5 prompt: {e}"))?;
    let ids = enc.get_ids().to_vec();
    if ids.is_empty() {
        return Err("T5 tokenizer returned zero tokens (expected trailing </s> = 1)".into());
    }
    if ids.len() > ANIMA_MAX_TEXT_TOKENS {
        return Err(format!(
            "T5 tokenizer exceeded max length {ANIMA_MAX_TEXT_TOKENS}: got {}",
            ids.len()
        )
        .into());
    }
    let mask = vec![1i32; ids.len()];
    Ok((ids, mask))
}

/// Encodes a prompt through both Qwen3 and T5 tokenizers.
pub fn encode_anima_prompt(
    qwen_tokenizer: &Tokenizer,
    t5_tokenizer: &Tokenizer,
    prompt: &str,
) -> Result<AnimaPromptTokens> {
    let (qwen_ids, qwen_mask) = encode_anima_qwen(qwen_tokenizer, prompt)?;
    let (t5_ids, t5_mask) = encode_anima_t5(t5_tokenizer, prompt)?;
    Ok(AnimaPromptTokens {
        qwen_ids,
        qwen_mask,
        t5_ids,
        t5_mask,
    })
}

fn c_path(path: &Path) -> Result<CString> {
    Ok(CString::new(path.as_os_str().as_bytes())?)
}

fn c_error_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

fn build_er_sde3_step_coeffs(sigmas: &[f32]) -> Vec<NativeErSde3StepCoeffs> {
    let steps = sigmas.len().saturating_sub(1);
    let mut out = Vec::with_capacity(steps);
    for k in 0..steps {
        let recent = match k {
            0 => [0.0f32; 2],
            1 => [sigmas[0], 0.0f32],
            _ => [sigmas[k - 1], sigmas[k - 2]],
        };
        let prev = &recent[..k.min(2)];
        let coeffs = er_sde3_step_coeffs(sigmas[k], sigmas[k + 1], prev);
        out.push(NativeErSde3StepCoeffs::from(coeffs));
    }
    out
}

/// Runs the staged sequential Anima pipeline natively on Apple MLX.
pub fn generate_anima_image(request: &AnimaRequest<'_>) -> Result<AnimaReceipt> {
    if [request.width, request.height]
        .into_iter()
        .any(|n| !(ANIMA_MIN_DIM..=ANIMA_MAX_DIM).contains(&n) || n % 16 != 0)
    {
        return Err("Anima width and height must be multiples of 16 from 16 to 4096".into());
    }
    if request.steps == 0 {
        return Err("Anima steps must be at least 1".into());
    }
    if !request.cfg_scale.is_finite() || request.cfg_scale < 0.0 {
        return Err("Anima cfg_scale must be finite and non-negative".into());
    }
    if !request.shift.is_finite() || request.shift <= 0.0 {
        return Err("Anima shift must be finite and positive".into());
    }

    let sigmas = static_shift_sigmas(request.steps, request.shift, request.schedule)
        .map_err(|e| -> Box<dyn Error + Send + Sync> { e.into() })?;

    let (sampler_kind, er_sde_coeffs) = match request.sampler {
        FlowSampler::Euler => (0, Vec::new()),
        FlowSampler::ErSde3 => (1, build_er_sde3_step_coeffs(&sigmas)),
    };

    let qwen_tok = load_anima_tokenizer(&request.paths.qwen_tokenizer, "Qwen3")?;
    let t5_tok = load_anima_tokenizer(&request.paths.t5_tokenizer, "T5")?;
    let pos = encode_anima_prompt(&qwen_tok, &t5_tok, request.prompt)?;

    let use_cfg = (request.cfg_scale - 1.0).abs() > 1e-6;
    let neg = if use_cfg {
        Some(encode_anima_prompt(&qwen_tok, &t5_tok, request.negative_prompt)?)
    } else {
        None
    };

    let text_encoder = c_path(&request.paths.text_encoder)?;
    let conditioner = request
        .paths
        .text_conditioner
        .as_deref()
        .map(c_path)
        .transpose()?;
    let transformer = c_path(&request.paths.transformer)?;
    let vae = c_path(&request.paths.vae)?;
    let output = c_path(request.output)?;
    let noise_file = request.noise_file.map(c_path).transpose()?;
    let dump_dir = request.dump_stages_dir.map(c_path).transpose()?;

    let lora_cpaths: Vec<CString> = request
        .loras
        .iter()
        .map(|l| c_path(&l.path))
        .collect::<Result<_>>()?;
    let lora_ptrs: Vec<*const c_char> = lora_cpaths.iter().map(|s| s.as_ptr()).collect();
    let lora_scales: Vec<f32> = request.loras.iter().map(|l| l.scale).collect();

    let native_req = NativeAnimaRequest {
        text_encoder: text_encoder.as_ptr(),
        conditioner: conditioner.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
        transformer: transformer.as_ptr(),
        vae: vae.as_ptr(),
        output: output.as_ptr(),
        noise_file: noise_file.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
        dump_stages_dir: dump_dir.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
        lora_paths: if lora_ptrs.is_empty() {
            ptr::null()
        } else {
            lora_ptrs.as_ptr()
        },
        lora_scales: if lora_scales.is_empty() {
            ptr::null()
        } else {
            lora_scales.as_ptr()
        },
        lora_count: lora_ptrs.len(),
        pos_qwen_ids: pos.qwen_ids.as_ptr(),
        pos_qwen_mask: pos.qwen_mask.as_ptr(),
        pos_qwen_len: pos.qwen_ids.len(),
        pos_t5_ids: pos.t5_ids.as_ptr(),
        pos_t5_mask: pos.t5_mask.as_ptr(),
        pos_t5_len: pos.t5_ids.len(),
        neg_qwen_ids: neg.as_ref().map_or(ptr::null(), |n| n.qwen_ids.as_ptr()),
        neg_qwen_mask: neg.as_ref().map_or(ptr::null(), |n| n.qwen_mask.as_ptr()),
        neg_qwen_len: neg.as_ref().map_or(0, |n| n.qwen_ids.len()),
        neg_t5_ids: neg.as_ref().map_or(ptr::null(), |n| n.t5_ids.as_ptr()),
        neg_t5_mask: neg.as_ref().map_or(ptr::null(), |n| n.t5_mask.as_ptr()),
        neg_t5_len: neg.as_ref().map_or(0, |n| n.t5_ids.len()),
        sigmas: sigmas.as_ptr(),
        sigma_count: sigmas.len(),
        er_sde_coeffs: if er_sde_coeffs.is_empty() {
            ptr::null()
        } else {
            er_sde_coeffs.as_ptr()
        },
        sampler_kind,
        cfg_scale: request.cfg_scale,
        width: request.width,
        height: request.height,
        seed: request.seed,
    };

    let mut receipt = AnimaReceipt::default();
    let mut error_buf = vec![0u8; 1024];
    // SAFETY: all pointers live for the duration of the synchronous FFI call.
    let rc = unsafe {
        vf_anima_generate(
            (&native_req as *const NativeAnimaRequest).cast(),
            (&mut receipt as *mut AnimaReceipt).cast(),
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
    use std::fs;
    use std::str::FromStr;

    fn synthetic_qwen_tokenizer() -> Tokenizer {
        let json = r#"{
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {"<pad>": 0, "<eos>": 1, "anime": 2, "sky": 3, "cloud": 4},
                "unk_token": "<eos>"
            },
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "<eos>", "type_id": 0}}
                ],
                "pair": [
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "<eos>", "type_id": 0}}
                ],
                "special_tokens": {
                    "<eos>": {"id": "<eos>", "ids": [1], "tokens": ["<eos>"]}
                }
            }
        }"#;
        Tokenizer::from_str(json).unwrap()
    }

    fn synthetic_t5_tokenizer() -> Tokenizer {
        let json = r#"{
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {"<pad>": 0, "</s>": 1, "anime": 2, "sky": 3, "cloud": 4},
                "unk_token": "</s>"
            },
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "</s>", "type_id": 0}}
                ],
                "pair": [
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "</s>", "type_id": 0}}
                ],
                "special_tokens": {
                    "</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}
                }
            }
        }"#;
        Tokenizer::from_str(json).unwrap()
    }

    #[test]
    fn empty_prompt_produces_asymmetric_qwen_and_t5_tokens() {
        let qwen = synthetic_qwen_tokenizer();
        let t5 = synthetic_t5_tokenizer();
        let toks = encode_anima_prompt(&qwen, &t5, "").unwrap();
        assert_eq!(toks.qwen_ids, vec![0]);
        assert_eq!(toks.qwen_mask, vec![0]);
        assert_eq!(toks.t5_ids, vec![ANIMA_T5_EOS_ID]);
        assert_eq!(toks.t5_mask, vec![1]);
    }

    #[test]
    fn long_prompt_truncates_to_512_and_preserves_t5_eos() {
        let qwen = synthetic_qwen_tokenizer();
        let t5 = synthetic_t5_tokenizer();
        let long_prompt = vec!["anime"; 600].join(" ");
        let toks = encode_anima_prompt(&qwen, &t5, &long_prompt).unwrap();
        assert_eq!(toks.qwen_ids.len(), ANIMA_MAX_TEXT_TOKENS);
        assert_eq!(toks.qwen_mask.len(), ANIMA_MAX_TEXT_TOKENS);
        assert!(toks.qwen_ids.iter().all(|&id| id == 2));

        assert_eq!(toks.t5_ids.len(), ANIMA_MAX_TEXT_TOKENS);
        assert_eq!(toks.t5_mask.len(), ANIMA_MAX_TEXT_TOKENS);
        assert_eq!(toks.t5_ids[ANIMA_MAX_TEXT_TOKENS - 1], ANIMA_T5_EOS_ID);
        assert!(toks.t5_ids[..ANIMA_MAX_TEXT_TOKENS - 1].iter().all(|&id| id == 2));
    }

    #[test]
    fn bare_spiece_model_fails_closed() {
        let err = load_anima_tokenizer(Path::new("/tmp/spiece.model"), "T5").unwrap_err();
        assert!(err.to_string().contains("tokenizer.json"));

        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("vf_anima_spiece_test_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        fs::write(tmp.join("spiece.model"), b"fake").unwrap();
        let dir_err = load_anima_tokenizer(&tmp, "T5").unwrap_err();
        assert!(dir_err.to_string().contains("tokenizer.json"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn er_sde3_coeffs_pass_most_recent_sigmas_first() {
        let sigmas = static_shift_sigmas(10, ANIMA_DEFAULT_SHIFT, FlowSchedule::Simple).unwrap();
        let coeffs = build_er_sde3_step_coeffs(&sigmas);
        assert_eq!(coeffs.len(), 10);

        for k in 0..10 {
            let expected = match k {
                0 => er_sde3_step_coeffs(sigmas[0], sigmas[1], &[]),
                1 => er_sde3_step_coeffs(sigmas[1], sigmas[2], &[sigmas[0]]),
                _ => er_sde3_step_coeffs(sigmas[k], sigmas[k + 1], &[sigmas[k - 1], sigmas[k - 2]]),
            };
            assert_eq!(coeffs[k].x_scale.to_bits(), expected.x_scale.to_bits());
            assert_eq!(coeffs[k].d0_scale.to_bits(), expected.d0_scale.to_bits());
            assert_eq!(coeffs[k].d1_scale.to_bits(), expected.d1_scale.to_bits());
            assert_eq!(coeffs[k].d2_scale.to_bits(), expected.d2_scale.to_bits());
            assert_eq!(coeffs[k].noise_scale.to_bits(), expected.noise_scale.to_bits());
        }

        // Step k=3 must differ from passing oldest-first [sigmas[0], sigmas[1]].
        let wrong = er_sde3_step_coeffs(sigmas[3], sigmas[4], &sigmas[..3]);
        assert_ne!(coeffs[3].d1_scale.to_bits(), wrong.d1_scale.to_bits());
    }
}
