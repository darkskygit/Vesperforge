//! Image checkpoint family detection and Anima / Krea 2 component path resolution.

use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde_json::Value;

const MAX_CONFIG_JSON_BYTES: u64 = 1024 * 1024;
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 16 * 1024 * 1024;

/// Supported image checkpoint families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageModelKind {
    MossImage,
    MinimaxH3Image,
    Anima,
    Krea2,
}

impl ImageModelKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MossImage => "moss-image",
            Self::MinimaxH3Image => "minimax-h3-image",
            Self::Anima => "anima",
            Self::Krea2 => "krea2",
        }
    }
}

/// Krea 2 checkpoint variant (`raw` base midtrain vs `turbo` few-step distilled).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Krea2Variant {
    Raw,
    Turbo,
}

impl Krea2Variant {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Turbo => "turbo",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "raw" | "base" => Ok(Self::Raw),
            "turbo" | "distilled" | "tdm" => Ok(Self::Turbo),
            _ => Err(format!(
                "unknown Krea 2 variant '{raw}' (expected raw or turbo)"
            )),
        }
    }
}

/// Checkpoint directory layout for Krea 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Krea2Layout {
    Diffusers,
    SingleFile,
}

impl Krea2Layout {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Diffusers => "diffusers",
            Self::SingleFile => "single_file",
        }
    }
}

/// Resolved component paths for Diffusers or single-file Krea 2 checkpoints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Krea2Paths {
    pub transformer: PathBuf,
    pub text_encoder: PathBuf,
    pub tokenizer: PathBuf,
    pub vae: PathBuf,
    pub layout: Krea2Layout,
    pub variant: Krea2Variant,
}

/// Resolved component paths for Diffusers or single-file Anima checkpoints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimaPaths {
    pub transformer: PathBuf,
    pub text_encoder: PathBuf,
    pub text_conditioner: Option<PathBuf>,
    pub vae: PathBuf,
    pub qwen_tokenizer: PathBuf,
    pub t5_tokenizer: PathBuf,
    pub is_diffusers_layout: bool,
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

fn read_safetensors_header_with_offset(path: &Path) -> Option<(String, u64, u64)> {
    if path.extension() != Some(OsStr::new("safetensors")) {
        return None;
    }
    let mut file = File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    let file_len = meta.len();
    if !meta.is_file() || file_len < 10 {
        return None;
    }
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf).ok()?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len < 2 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return None;
    }
    let data_start = 8u64.checked_add(header_len)?;
    if file_len < data_start {
        return None;
    }
    let mut buf = vec![0u8; header_len as usize];
    file.read_exact(&mut buf).ok()?;
    let header = String::from_utf8(buf).ok()?;
    Some((header, data_start, file_len))
}

fn read_safetensors_header(path: &Path) -> Option<String> {
    read_safetensors_header_with_offset(path).map(|(header, _, _)| header)
}

fn read_safetensors_u8_tensor(
    path: &Path,
    data_start: u64,
    file_len: u64,
    meta: &Value,
) -> Option<Vec<u8>> {
    let dtype = meta.get("dtype").and_then(Value::as_str)?;
    if !dtype.eq_ignore_ascii_case("U8") {
        return None;
    }
    let shape = parse_safetensors_shape(meta)?;
    if shape.len() != 1 || shape[0] == 0 {
        return None;
    }
    let offsets = meta.get("data_offsets")?.as_array()?;
    if offsets.len() != 2 {
        return None;
    }
    let start = offsets[0].as_u64()?;
    let end = offsets[1].as_u64()?;
    if end < start || end - start != shape[0] || end - start > 64 * 1024 {
        return None;
    }
    let abs_start = data_start.checked_add(start)?;
    let abs_end = data_start.checked_add(end)?;
    if abs_end > file_len {
        return None;
    }
    let mut file = File::open(path).ok()?;
    file.seek(SeekFrom::Start(abs_start)).ok()?;
    let mut buf = vec![0u8; (end - start) as usize];
    file.read_exact(&mut buf).ok()?;
    Some(buf)
}

fn is_anima_safetensors(path: &Path) -> bool {
    let Some(header) = read_safetensors_header(path) else {
        return false;
    };
    let has_dit_prefix =
        header.contains("\"net.") || header.contains("\"model.diffusion_model.");
    has_dit_prefix && header.contains("llm_adapter")
}

fn is_krea2_safetensors(path: &Path) -> bool {
    let Some(header) = read_safetensors_header(path) else {
        return false;
    };
    header.contains("txtfusion.layerwise_blocks.")
        || header.contains("tproj.1.weight")
        || header.contains("text_fusion.layerwise_blocks.")
        || header.contains("time_mod_proj.weight")
}

/// Returns true when `path` is a Comfy pruned MiniMax-H3-Image DiT `.safetensors` file.
pub fn is_h3_safetensors(path: &Path) -> bool {
    let Some(header) = read_safetensors_header(path) else {
        return false;
    };
    header.contains("\"adaln_t_table\"")
        && header.contains("\"video_patch_proj.weight\"")
        && header.contains("\"blocks.0.attn.qkv_proj.weight\"")
}

fn has_h3_single_file(root: &Path) -> bool {
    let candidates = [
        root.join("split_files/diffusion_models"),
        root.join("diffusion_models"),
        root.to_path_buf(),
    ];
    for dir in candidates {
        if !dir.is_dir() {
            continue;
        }
        for path in sorted_dir_entries(&dir) {
            if path.is_file() && is_h3_safetensors(&path) {
                return true;
            }
        }
    }
    false
}

fn file_name_lower(path: &Path) -> Option<String> {
    path.file_name()
        .and_then(OsStr::to_str)
        .map(str::to_ascii_lowercase)
}

fn is_moss_weight_name(name_lower: &str) -> bool {
    name_lower.starts_with("moss_image") || name_lower.starts_with("moss-image")
}

fn is_moss_weight_path(path: &Path) -> bool {
    file_name_lower(path).is_some_and(|name| is_moss_weight_name(&name))
}

fn sorted_dir_entries(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|item| item.path()))
        .collect();
    paths.sort();
    paths
}

pub struct MossWeightPaths {
    pub transformer: PathBuf,
    pub text_encoder: PathBuf,
    pub vae: PathBuf,
}

/// Resolve the CLI and server MOSS weight paths using the same layout.
pub fn resolve_moss_weight_paths(
    root: &Path,
    transformer: Option<PathBuf>,
    text_encoder: Option<PathBuf>,
    vae: Option<PathBuf>,
) -> MossWeightPaths {
    try_resolve_moss_weight_paths(
        root,
        transformer.clone(),
        text_encoder.clone(),
        vae.clone(),
    )
    .unwrap_or_else(|_| {
        let base = if root.is_file() {
            root.parent().unwrap_or(root)
        } else {
            root
        };
        MossWeightPaths {
            transformer: transformer
                .map(|path| moss_override(base, path))
                .unwrap_or_else(|| base.join("DiffusionModels/moss_image_sft_bf16.safetensors")),
            text_encoder: text_encoder
                .map(|path| moss_override(base, path))
                .unwrap_or_else(|| base.join("TextEncoders/qwen3.5_9b_bf16.safetensors")),
            vae: vae
                .map(|path| moss_override(base, path))
                .unwrap_or_else(|| base.join("VAE/flux2-vae.safetensors")),
        }
    })
}

/// Resolve MOSS weight paths, scanning component directories for unique `.safetensors`
/// candidates when the default filenames are absent and failing on ambiguous matches.
pub fn try_resolve_moss_weight_paths(
    root: &Path,
    transformer: Option<PathBuf>,
    text_encoder: Option<PathBuf>,
    vae: Option<PathBuf>,
) -> Result<MossWeightPaths, String> {
    let base = if root.is_file() {
        root.parent().unwrap_or(root)
    } else {
        root
    };
    let transformer = match transformer {
        Some(path) => moss_override(base, path),
        None if root.is_file() => root.to_path_buf(),
        None => resolve_moss_transformer(base)?,
    };
    let text_encoder = match text_encoder {
        Some(path) => moss_override(base, path),
        None => resolve_moss_subcomponent(
            base,
            &[
                "TextEncoders/qwen3.5_9b_bf16.safetensors",
                "text_encoders/qwen3.5_9b_bf16.safetensors",
                "text_encoder/model.safetensors",
            ],
            &["TextEncoders", "text_encoders", "text_encoder"],
            "text encoder",
            "--text-encoder",
        )?,
    };
    let vae = match vae {
        Some(path) => moss_override(base, path),
        None => resolve_moss_subcomponent(
            base,
            &[
                "VAE/flux2-vae.safetensors",
                "VAE/flux2-vae_small.safetensors",
                "vae/diffusion_pytorch_model.safetensors",
                "vae/flux2-vae.safetensors",
                "vae/model.safetensors",
            ],
            &["VAE", "vae"],
            "VAE",
            "--vae",
        )?,
    };
    Ok(MossWeightPaths {
        transformer,
        text_encoder,
        vae,
    })
}

fn resolve_moss_transformer(root: &Path) -> Result<PathBuf, String> {
    let fixed = [
        "DiffusionModels/moss_image_sft_bf16.safetensors",
        "diffusion_models/moss_image_sft_bf16.safetensors",
        "transformer/model.safetensors",
    ];
    if let Some(found) = fixed.iter().map(|p| root.join(p)).find(|p| p.is_file()) {
        return Ok(found);
    }
    for rel in ["DiffusionModels", "diffusion_models", "transformer"] {
        let dir = root.join(rel);
        if !dir.is_dir() {
            continue;
        }
        let all: Vec<PathBuf> = sorted_dir_entries(&dir)
            .into_iter()
            .filter(|p| p.is_file() && p.extension() == Some(OsStr::new("safetensors")))
            .collect();
        if all.len() == 1 {
            return Ok(all.into_iter().next().unwrap());
        }
        if all.len() > 1 {
            let moss: Vec<PathBuf> = all
                .iter()
                .filter(|p| is_moss_weight_path(p))
                .cloned()
                .collect();
            if moss.len() == 1 {
                return Ok(moss.into_iter().next().unwrap());
            }
            return Err(format!(
                "Multiple MOSS transformer safetensors files found in {}, pass --transformer PATH",
                dir.display()
            ));
        }
    }
    let root_moss: Vec<PathBuf> = sorted_dir_entries(root)
        .into_iter()
        .filter(|p| {
            p.is_file()
                && p.extension() == Some(OsStr::new("safetensors"))
                && is_moss_weight_path(p)
        })
        .collect();
    if root_moss.len() == 1 {
        return Ok(root_moss.into_iter().next().unwrap());
    }
    if root_moss.len() > 1 {
        return Err(format!(
            "Multiple MOSS transformer safetensors files found in {}, pass --transformer PATH",
            root.display()
        ));
    }
    Ok(root.join(fixed[0]))
}

fn resolve_moss_subcomponent(
    root: &Path,
    fixed: &[&str],
    scan_dirs: &[&str],
    label: &str,
    flag: &str,
) -> Result<PathBuf, String> {
    if let Some(found) = fixed.iter().map(|p| root.join(p)).find(|p| p.is_file()) {
        return Ok(found);
    }
    for rel in scan_dirs {
        let dir = root.join(rel);
        if !dir.is_dir() {
            continue;
        }
        let matches: Vec<PathBuf> = sorted_dir_entries(&dir)
            .into_iter()
            .filter(|p| p.is_file() && p.extension() == Some(OsStr::new("safetensors")))
            .collect();
        if matches.len() == 1 {
            return Ok(matches.into_iter().next().unwrap());
        }
        if matches.len() > 1 {
            return Err(format!(
                "Multiple MOSS {label} safetensors files found in {}, pass {flag} PATH",
                dir.display()
            ));
        }
    }
    Ok(root.join(fixed[0]))
}

/// Resolve a MOSS tokenizer to its JSON file, including explicit directory overrides.
pub fn resolve_moss_tokenizer_path(explicit: Option<PathBuf>, root: &Path) -> PathBuf {
    try_resolve_moss_tokenizer_path(explicit.clone(), root).unwrap_or_else(|_| {
        let base = if root.is_file() {
            root.parent().unwrap_or(root)
        } else {
            root
        };
        match explicit.map(|path| moss_override(base, path)) {
            Some(path) if path.is_dir() => path.join("tokenizer.json"),
            Some(path) => path,
            None => base.join("DiffusionModels/MOSS-Image-SFT/tokenizer/tokenizer.json"),
        }
    })
}

/// Resolve a MOSS tokenizer JSON path, scanning subdirectories when the fixed path is absent.
pub fn try_resolve_moss_tokenizer_path(
    explicit: Option<PathBuf>,
    root: &Path,
) -> Result<PathBuf, String> {
    let base = if root.is_file() {
        root.parent().unwrap_or(root)
    } else {
        root
    };
    if let Some(path) = explicit.map(|path| moss_override(base, path)) {
        return Ok(if path.is_dir() {
            path.join("tokenizer.json")
        } else {
            path
        });
    }
    let fixed = [
        "DiffusionModels/MOSS-Image-SFT/tokenizer/tokenizer.json",
        "diffusion_models/MOSS-Image-SFT/tokenizer/tokenizer.json",
        "tokenizer.json",
        "tokenizer/tokenizer.json",
    ];
    if let Some(found) = fixed.iter().map(|p| base.join(p)).find(|p| p.is_file()) {
        return Ok(found);
    }
    let mut candidates = Vec::new();
    for rel in ["DiffusionModels", "diffusion_models", "TextEncoders", "text_encoders", "text_encoder"] {
        let dir = base.join(rel);
        if !dir.is_dir() {
            continue;
        }
        let direct = dir.join("tokenizer.json");
        if direct.is_file() {
            candidates.push(direct);
        }
        for sub in sorted_dir_entries(&dir) {
            if !sub.is_dir() {
                continue;
            }
            for suffix in ["tokenizer/tokenizer.json", "tokenizer.json"] {
                let candidate = sub.join(suffix);
                if candidate.is_file() {
                    candidates.push(candidate);
                }
            }
        }
    }
    candidates.sort();
    candidates.dedup();
    if candidates.len() == 1 {
        return Ok(candidates.into_iter().next().unwrap());
    }
    if candidates.len() > 1 {
        return Err(format!(
            "Multiple tokenizer.json files found under {}, pass --tokenizer PATH",
            base.display()
        ));
    }
    Ok(base.join(fixed[0]))
}

fn moss_override(root: &Path, path: PathBuf) -> PathBuf {
    if path.is_relative() && !path.exists() {
        root.join(path)
    } else {
        path
    }
}

fn has_moss_layout(root: &Path) -> bool {
    if ["DiffusionModels", "diffusion_models"].iter().any(|dir| {
        sorted_dir_entries(&root.join(dir))
            .iter()
            .any(|path| is_moss_weight_path(path))
    }) {
        return true;
    }
    sorted_dir_entries(root).iter().any(|path| {
        path.extension() == Some(OsStr::new("safetensors")) && is_moss_weight_path(path)
    })
}

fn has_anima_single_file(root: &Path) -> bool {
    let candidates = [
        root.join("split_files/diffusion_models"),
        root.join("diffusion_models"),
        root.to_path_buf(),
    ];
    for dir in candidates {
        if !dir.is_dir() {
            continue;
        }
        for path in sorted_dir_entries(&dir) {
            if path.is_file() && is_anima_safetensors(&path) {
                return true;
            }
        }
    }
    false
}

fn is_anima_transformer_config(path: &Path) -> bool {
    let Some(text) = read_small_json(path) else {
        return false;
    };
    text.contains("CosmosTransformer3DModel")
        || text.contains("Anima")
        || text.contains("llm_adapter")
}

fn has_anima_diffusers_layout(root: &Path, transformer: Option<&Path>) -> bool {
    if let Some(tf) = transformer {
        let cfg = if tf.is_dir() {
            Some(tf.join("config.json"))
        } else if tf.extension() == Some(OsStr::new("json")) {
            Some(tf.to_path_buf())
        } else {
            None
        };
        if cfg.as_deref().is_some_and(is_anima_transformer_config) {
            return true;
        }
    }
    for index_name in ["modular_model_index.json", "model_index.json"] {
        if let Some(text) = read_small_json(&root.join(index_name)) {
            if text.contains("Anima") || text.contains("anima") || text.contains("text_conditioner")
            {
                return true;
            }
        }
    }
    if is_anima_transformer_config(&root.join("transformer/config.json")) {
        return true;
    }
    if root.join("text_conditioner").is_dir() && root.join("t5_tokenizer/tokenizer.json").is_file()
    {
        return true;
    }
    root.join("text_conditioner").is_dir()
        && root.join("transformer").is_dir()
        && root.join("vae").is_dir()
}

fn is_krea2_transformer_config(path: &Path) -> bool {
    let Some(text) = read_small_json(path) else {
        return false;
    };
    text.contains("Krea2")
        || text.contains("krea2")
        || text.contains("txtfusion")
        || text.contains("text_fusion")
}

fn has_krea2_diffusers_layout(root: &Path, transformer: Option<&Path>) -> bool {
    if let Some(tf) = transformer {
        let cfg = if tf.is_dir() {
            Some(tf.join("config.json"))
        } else if tf.extension() == Some(OsStr::new("json")) {
            Some(tf.to_path_buf())
        } else {
            None
        };
        if cfg.as_deref().is_some_and(is_krea2_transformer_config) {
            return true;
        }
    }
    for index_name in ["modular_model_index.json", "model_index.json"] {
        if let Some(text) = read_small_json(&root.join(index_name)) {
            if text.contains("Krea2") || text.contains("krea2") {
                return true;
            }
        }
    }
    ["transformer", "transformer_diffusers"]
        .into_iter()
        .any(|dir| is_krea2_transformer_config(&root.join(dir).join("config.json")))
}

fn has_krea2_single_file(root: &Path) -> bool {
    let candidates = [
        root.join("split_files/diffusion_models"),
        root.join("diffusion_models"),
        root.to_path_buf(),
    ];
    for dir in candidates {
        if !dir.is_dir() {
            continue;
        }
        for path in sorted_dir_entries(&dir) {
            if path.is_file() && is_krea2_safetensors(&path) {
                return true;
            }
        }
    }
    false
}

fn has_h3_layout(
    root: &Path,
    transformer: Option<&Path>,
    text_encoder: Option<&Path>,
    vae: Option<&Path>,
) -> bool {
    for index_name in ["modular_model_index.json", "model_index.json"] {
        if let Some(text) = read_small_json(&root.join(index_name)) {
            if text.contains("MiniMaxH3")
                || text.contains("minimax_h3")
                || text.contains("H3Image")
            {
                return true;
            }
        }
    }
    let tf_config_from_arg = transformer.and_then(|path| {
        if path.is_dir() {
            Some(path.join("config.json"))
        } else if path.extension() == Some(OsStr::new("json")) {
            Some(path.to_path_buf())
        } else {
            None
        }
    });
    for tf_config in [
        tf_config_from_arg,
        Some(root.join("transformer_diffusers/config.json")),
    ]
    .into_iter()
    .flatten()
    {
        if let Some(text) = read_small_json(&tf_config) {
            if text.contains("MiniMaxH3") || text.contains("pdd") || text.contains("5376") {
                return true;
            }
        }
    }
    if root.join("transformer_diffusers").is_dir()
        && root.join("text_encoder").is_dir()
        && root.join("vae_diffusers").is_dir()
    {
        return true;
    }
    transformer.is_some_and(|path| {
        path.is_dir() && path.file_name() == Some(OsStr::new("transformer_diffusers"))
    }) && text_encoder.is_some_and(Path::is_dir)
        && vae.is_some_and(|path| {
            path.is_dir() && path.file_name() == Some(OsStr::new("vae_diffusers"))
        })
}

/// Detects the image checkpoint family from a root path.
pub fn detect_image_checkpoint(root: &Path) -> Result<ImageModelKind, String> {
    detect_image_checkpoint_with_components(root, None, None, None)
}

/// Detects the image checkpoint family from a root path and optional overrides.
pub fn detect_image_checkpoint_with_components(
    root: &Path,
    transformer: Option<&Path>,
    text_encoder: Option<&Path>,
    vae: Option<&Path>,
) -> Result<ImageModelKind, String> {
    if let Some(tf) = transformer {
        if tf.is_file() {
            if is_anima_safetensors(tf) {
                return Ok(ImageModelKind::Anima);
            }
            if is_krea2_safetensors(tf) {
                return Ok(ImageModelKind::Krea2);
            }
            if is_h3_safetensors(tf) {
                return Ok(ImageModelKind::MinimaxH3Image);
            }
            if is_moss_weight_path(tf) {
                return Ok(ImageModelKind::MossImage);
            }
        } else if tf.is_dir() {
            if has_anima_diffusers_layout(root, transformer) {
                return Ok(ImageModelKind::Anima);
            }
            if has_krea2_diffusers_layout(root, transformer) {
                return Ok(ImageModelKind::Krea2);
            }
            if has_h3_layout(root, transformer, text_encoder, vae) {
                return Ok(ImageModelKind::MinimaxH3Image);
            }
        }
    }

    if !root.exists() {
        return Err(format!(
            "Checkpoint path does not exist: {}",
            root.display()
        ));
    }

    if root.is_file() {
        if is_anima_safetensors(root) {
            return Ok(ImageModelKind::Anima);
        }
        if is_krea2_safetensors(root) {
            return Ok(ImageModelKind::Krea2);
        }
        if is_h3_safetensors(root) {
            return Ok(ImageModelKind::MinimaxH3Image);
        }
        if is_moss_weight_path(root) {
            return Ok(ImageModelKind::MossImage);
        }
        return Err(format!(
            "Unrecognized image checkpoint file: {}",
            root.display()
        ));
    }

    if !root.is_dir() {
        return Err(format!(
            "Checkpoint path is neither a file nor a directory: {}",
            root.display()
        ));
    }

    if has_anima_diffusers_layout(root, transformer) {
        return Ok(ImageModelKind::Anima);
    }

    if has_krea2_diffusers_layout(root, transformer) {
        return Ok(ImageModelKind::Krea2);
    }

    for index_name in ["modular_model_index.json", "model_index.json"] {
        if let Some(text) = read_small_json(&root.join(index_name)) {
            if text.contains("MiniMaxH3")
                || text.contains("minimax_h3")
                || text.contains("H3Image")
            {
                return Ok(ImageModelKind::MinimaxH3Image);
            }
            if text.contains("MossImage") || text.contains("MOSSImage") {
                return Ok(ImageModelKind::MossImage);
            }
            if text.contains("Krea2") || text.contains("krea2") {
                return Ok(ImageModelKind::Krea2);
            }
        }
    }

    if has_moss_layout(root) {
        return Ok(ImageModelKind::MossImage);
    }

    if has_anima_single_file(root) {
        return Ok(ImageModelKind::Anima);
    }

    if has_krea2_single_file(root) {
        return Ok(ImageModelKind::Krea2);
    }

    if has_h3_single_file(root) {
        return Ok(ImageModelKind::MinimaxH3Image);
    }

    if has_h3_layout(root, transformer, text_encoder, vae) {
        return Ok(ImageModelKind::MinimaxH3Image);
    }

    Err(format!(
        "Could not identify image checkpoint family at {}",
        root.display()
    ))
}

fn find_single_safetensors(dirs: &[PathBuf]) -> Result<Option<PathBuf>, String> {
    for dir in dirs {
        if !dir.is_dir() {
            continue;
        }
        let matches: Vec<PathBuf> = sorted_dir_entries(dir)
            .into_iter()
            .filter(|path| path.is_file() && path.extension() == Some(OsStr::new("safetensors")))
            .collect();
        if matches.len() == 1 {
            return Ok(Some(matches.into_iter().next().unwrap()));
        }
        if matches.len() > 1 {
            return Err(format!(
                "Multiple safetensors files found in {}, pass an explicit path",
                dir.display()
            ));
        }
    }
    Ok(None)
}

fn resolve_qwen_tokenizer_path(
    explicit: Option<&Path>,
    base_dir: Option<&Path>,
) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        if path.file_name() == Some(OsStr::new("spiece.model")) {
            return Err(
                "Pass Qwen tokenizer.json via --tokenizer, not spiece.model".to_owned(),
            );
        }
        let resolved = if path.is_dir() {
            path.join("tokenizer.json")
        } else {
            path.to_path_buf()
        };
        if !resolved.is_file() {
            return Err(format!(
                "Missing Anima Qwen tokenizer file: {}",
                resolved.display()
            ));
        }
        return Ok(resolved);
    }
    if let Some(dir) = base_dir {
        for rel in ["tokenizer/tokenizer.json", "tokenizer.json"] {
            let candidate = dir.join(rel);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    Err("Missing Anima Qwen tokenizer JSON, pass --tokenizer PATH".to_owned())
}

fn resolve_t5_tokenizer_path(
    explicit: Option<&Path>,
    base_dir: Option<&Path>,
) -> Result<PathBuf, String> {
    const SPIECE_ERROR: &str =
        "Bare spiece.model is not supported, pass t5_tokenizer/tokenizer.json via --t5-tokenizer";

    if let Some(path) = explicit {
        if path.file_name() == Some(OsStr::new("spiece.model")) {
            return Err(SPIECE_ERROR.to_owned());
        }
        if path.is_dir() {
            let json_path = path.join("tokenizer.json");
            if json_path.is_file() {
                return Ok(json_path);
            }
            if path.join("spiece.model").is_file() {
                return Err(SPIECE_ERROR.to_owned());
            }
            return Err(format!(
                "Missing Anima T5 tokenizer file: {}",
                json_path.display()
            ));
        }
        if !path.is_file() {
            return Err(format!(
                "Missing Anima T5 tokenizer file: {}",
                path.display()
            ));
        }
        return Ok(path.to_path_buf());
    }

    if let Some(dir) = base_dir {
        let candidate = dir.join("t5_tokenizer/tokenizer.json");
        if candidate.is_file() {
            return Ok(candidate);
        }
        if dir.join("t5_tokenizer/spiece.model").is_file() || dir.join("spiece.model").is_file() {
            return Err(SPIECE_ERROR.to_owned());
        }
    }

    Err(
        "Missing Anima T5 tokenizer JSON, pass t5_tokenizer/tokenizer.json via --t5-tokenizer"
            .to_owned(),
    )
}

fn single_file_base_dir(model_root: &Path, transformer: Option<&Path>) -> Option<PathBuf> {
    if let Some(file) = transformer
        .filter(|p| p.is_file())
        .or_else(|| model_root.is_file().then_some(model_root))
    {
        let mut base = file.parent()?;
        if base.file_name() == Some(OsStr::new("diffusion_models")) {
            base = base.parent()?;
            if base.file_name() == Some(OsStr::new("split_files")) {
                base = base.parent()?;
            }
        }
        return Some(base.to_path_buf());
    }
    if model_root.is_dir() {
        return Some(model_root.to_path_buf());
    }
    None
}

fn resolve_single_file_component(
    explicit: Option<&Path>,
    base_dir: Option<&Path>,
    rel_dirs: &[&str],
    label: &str,
    flag: &str,
) -> Result<PathBuf, String> {
    let path = match explicit {
        Some(p) => p.to_path_buf(),
        None => {
            let dirs: Vec<PathBuf> = base_dir
                .into_iter()
                .flat_map(|base| rel_dirs.iter().map(move |rel| base.join(rel)))
                .collect();
            find_single_safetensors(&dirs)?
                .ok_or_else(|| format!("Missing Anima {label} file, pass {flag} PATH"))?
        }
    };
    if !path.is_file() && !(explicit.is_some() && path.is_dir()) {
        return Err(format!("Missing Anima {label} file: {}", path.display()));
    }
    Ok(path)
}

/// Resolves Diffusers or single-file component paths for an Anima checkpoint.
pub fn resolve_anima_paths(
    model_root: &Path,
    transformer: Option<&Path>,
    text_encoder: Option<&Path>,
    vae: Option<&Path>,
    qwen_tokenizer: Option<&Path>,
    t5_tokenizer: Option<&Path>,
) -> Result<AnimaPaths, String> {
    let force_single_file = model_root.is_file() || transformer.is_some_and(Path::is_file);
    let is_diffusers = !force_single_file
        && (model_root.is_dir() || transformer.is_some_and(Path::is_dir))
        && has_anima_diffusers_layout(model_root, transformer);

    if is_diffusers {
        let diffusers_root = if model_root.is_dir() && has_anima_diffusers_layout(model_root, None) {
            model_root
        } else if let Some(tf_parent) = transformer.filter(|p| p.is_dir()).and_then(Path::parent) {
            tf_parent
        } else {
            model_root
        };
        let tf_path = transformer
            .map(Path::to_path_buf)
            .unwrap_or_else(|| diffusers_root.join("transformer"));
        let te_path = text_encoder
            .map(Path::to_path_buf)
            .unwrap_or_else(|| diffusers_root.join("text_encoder"));
        let tc_path = diffusers_root.join("text_conditioner");
        let vae_path = vae
            .map(Path::to_path_buf)
            .unwrap_or_else(|| diffusers_root.join("vae"));

        for (label, path) in [
            ("transformer", &tf_path),
            ("text_encoder", &te_path),
            ("text_conditioner", &tc_path),
            ("vae", &vae_path),
        ] {
            if !path.is_dir() && !path.is_file() {
                return Err(format!(
                    "Missing Anima {label} component at {}",
                    path.display()
                ));
            }
        }

        let qwen_tok = resolve_qwen_tokenizer_path(qwen_tokenizer, Some(diffusers_root))?;
        let t5_tok = resolve_t5_tokenizer_path(t5_tokenizer, Some(diffusers_root))?;

        return Ok(AnimaPaths {
            transformer: tf_path,
            text_encoder: te_path,
            text_conditioner: Some(tc_path),
            vae: vae_path,
            qwen_tokenizer: qwen_tok,
            t5_tokenizer: t5_tok,
            is_diffusers_layout: true,
        });
    }

    if !model_root.exists()
        && (transformer.is_none()
            || text_encoder.is_none()
            || vae.is_none()
            || qwen_tokenizer.is_none()
            || t5_tokenizer.is_none())
    {
        return Err(format!(
            "Anima checkpoint path does not exist: {}",
            model_root.display()
        ));
    }

    let base_dir = single_file_base_dir(model_root, transformer);

    let tf_path = match transformer {
        Some(path) => path.to_path_buf(),
        None if model_root.is_file() => model_root.to_path_buf(),
        None => {
            let mut dirs = vec![
                model_root.join("split_files/diffusion_models"),
                model_root.join("diffusion_models"),
            ];
            if model_root.is_dir() {
                dirs.push(model_root.to_path_buf());
            }
            find_single_safetensors(&dirs)?.ok_or_else(|| {
                "Missing Anima transformer safetensors, pass --transformer PATH".to_owned()
            })?
        }
    };
    if !tf_path.is_file() {
        return Err(format!(
            "Missing Anima transformer file: {}",
            tf_path.display()
        ));
    }
    if !is_anima_safetensors(&tf_path) {
        return Err(format!(
            "Safetensors file is not an Anima checkpoint: {}",
            tf_path.display()
        ));
    }

    let te_path = resolve_single_file_component(
        text_encoder,
        base_dir.as_deref(),
        &["split_files/text_encoders", "text_encoders"],
        "text encoder",
        "--text-encoder",
    )?;
    let vae_path = resolve_single_file_component(
        vae,
        base_dir.as_deref(),
        &["split_files/vae", "vae"],
        "VAE",
        "--vae",
    )?;

    let qwen_tok = resolve_qwen_tokenizer_path(qwen_tokenizer, base_dir.as_deref())?;
    let t5_tok = resolve_t5_tokenizer_path(t5_tokenizer, base_dir.as_deref())?;

    Ok(AnimaPaths {
        transformer: tf_path,
        text_encoder: te_path,
        text_conditioner: None,
        vae: vae_path,
        qwen_tokenizer: qwen_tok,
        t5_tokenizer: t5_tok,
        is_diffusers_layout: false,
    })
}

fn parse_safetensors_shape(meta: &Value) -> Option<Vec<u64>> {
    let arr = meta.get("shape")?.as_array()?;
    let mut dims = Vec::with_capacity(arr.len());
    for v in arr {
        dims.push(v.as_u64()?);
    }
    Some(dims)
}

fn fp8_scale_shape_supported(shape: &[u64], out_features: u64, in_features: u64) -> bool {
    if out_features == 0 || in_features == 0 {
        return false;
    }
    if shape.is_empty() || shape == [1] {
        return true;
    }
    if shape == [out_features] || shape == [out_features, 1] {
        return true;
    }
    let n_blocks = out_features.div_ceil(128);
    let k_blocks = in_features.div_ceil(128);
    shape == [n_blocks, k_blocks]
}

fn find_u8_fp4_weight_shape(map: &serde_json::Map<String, Value>, prefix: &str) -> Option<(u64, u64)> {
    let w = map.get(&format!("{prefix}.weight"));
    let wp = map.get(&format!("{prefix}.weight_packed"));
    let meta = match (w, wp) {
        (Some(_), Some(_)) => return None,
        (Some(m), None) | (None, Some(m)) => m,
        (None, None) => return None,
    };
    let dtype = meta.get("dtype").and_then(Value::as_str)?;
    if !dtype.eq_ignore_ascii_case("U8") {
        return None;
    }
    let shape = parse_safetensors_shape(meta)?;
    if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
        return None;
    }
    Some((shape[0], shape[1]))
}

fn validate_mxfp4_layer(map: &serde_json::Map<String, Value>, prefix: &str) -> bool {
    let Some((out_features, packed_cols)) = find_u8_fp4_weight_shape(map, prefix) else {
        return false;
    };
    if packed_cols % 16 != 0 {
        return false;
    }
    if map.contains_key(&format!("{prefix}.weight_scale_inv"))
        || map.contains_key(&format!("{prefix}.weight_scale_2"))
    {
        return false;
    }
    let Some(scale_meta) = map.get(&format!("{prefix}.weight_scale")) else {
        return false;
    };
    let Some(scale_dt) = scale_meta.get("dtype").and_then(Value::as_str) else {
        return false;
    };
    if !scale_dt.eq_ignore_ascii_case("U8") {
        return false;
    }
    let Some(scale_shape) = parse_safetensors_shape(scale_meta) else {
        return false;
    };
    scale_shape == [out_features, packed_cols / 16]
}

fn validate_nvfp4_layer(map: &serde_json::Map<String, Value>, prefix: &str) -> bool {
    let Some((out_features, packed_cols)) = find_u8_fp4_weight_shape(map, prefix) else {
        return false;
    };
    if packed_cols % 8 != 0 {
        return false;
    }
    if map.contains_key(&format!("{prefix}.weight_scale_inv")) {
        return false;
    }
    let Some(scale_meta) = map.get(&format!("{prefix}.weight_scale")) else {
        return false;
    };
    let Some(scale_dt) = scale_meta.get("dtype").and_then(Value::as_str) else {
        return false;
    };
    if !scale_dt.eq_ignore_ascii_case("F8_E4M3") {
        return false;
    }
    let Some(scale_shape) = parse_safetensors_shape(scale_meta) else {
        return false;
    };
    let Some(n_pad) = out_features.checked_next_multiple_of(128) else {
        return false;
    };
    let Some(k_pad) = (packed_cols / 8).checked_next_multiple_of(4) else {
        return false;
    };
    if scale_shape != [n_pad, k_pad] {
        return false;
    }
    let Some(s2_meta) = map.get(&format!("{prefix}.weight_scale_2")) else {
        return false;
    };
    let Some(s2_dt) = s2_meta.get("dtype").and_then(Value::as_str) else {
        return false;
    };
    if !s2_dt.eq_ignore_ascii_case("F32") {
        return false;
    }
    let Some(s2_shape) = parse_safetensors_shape(s2_meta) else {
        return false;
    };
    s2_shape.is_empty() || s2_shape == [1]
}

fn validate_quantization_metadata_header(
    meta_obj: &serde_json::Map<String, Value>,
    allow_dit_quant: bool,
) -> Option<&'static str> {
    let Some(raw_val) = meta_obj.get("_quantization_metadata") else {
        return None;
    };
    let Some(raw_str) = raw_val.as_str() else {
        return Some("unknown");
    };
    let Ok(Value::Object(root)) = serde_json::from_str::<Value>(raw_str) else {
        return Some("unknown");
    };
    let Some(layers_val) = root.get("layers") else {
        return None;
    };
    let Some(layers) = layers_val.as_object() else {
        return Some("unknown");
    };
    for spec in layers.values() {
        let Some(spec_obj) = spec.as_object() else {
            return Some("unknown");
        };
        let Some(fmt) = spec_obj.get("format").and_then(Value::as_str) else {
            return Some("unknown");
        };
        match fmt {
            "nvfp4" => {
                if !allow_dit_quant {
                    return Some("nvfp4");
                }
                for (k, v) in spec_obj {
                    match k.as_str() {
                        "format" => {}
                        "group_size" => {
                            if v.as_u64() != Some(16) {
                                return Some("nvfp4");
                            }
                        }
                        "full_precision_matrix_mult" => {
                            if !v.is_boolean() {
                                return Some("nvfp4");
                            }
                        }
                        _ => return Some("nvfp4"),
                    }
                }
            }
            "mxfp4" => {
                if !allow_dit_quant {
                    return Some("mxfp4");
                }
                for (k, v) in spec_obj {
                    match k.as_str() {
                        "format" => {}
                        "group_size" => {
                            if v.as_u64() != Some(32) {
                                return Some("mxfp4");
                            }
                        }
                        _ => return Some("mxfp4"),
                    }
                }
            }
            "float8_e4m3fn"
            | "fp8_e4m3fn"
            | "float8_e4m3fn_rowwise"
            | "float8_e4m3fn_blockwise" => {
                if !allow_dit_quant {
                    return Some("fp8");
                }
                for (k, v) in spec_obj {
                    match k.as_str() {
                        "format" => {}
                        "group_size" => {
                            if v.as_u64() != Some(128) {
                                return Some("fp8");
                            }
                        }
                        "convrot" => {
                            if v.as_bool() != Some(false) {
                                return Some("fp8");
                            }
                        }
                        "per_row" => {
                            if !v.is_boolean() {
                                return Some("fp8");
                            }
                        }
                        _ => return Some("fp8"),
                    }
                }
            }
            "int8_tensorwise" => {
                let mut convrot_ok = false;
                for (k, v) in spec_obj {
                    match k.as_str() {
                        "format" => {}
                        "convrot" => {
                            if v.as_bool() == Some(true) {
                                convrot_ok = true;
                            } else {
                                return Some("unknown");
                            }
                        }
                        "convrot_groupsize" => {
                            if v.as_u64() != Some(256) {
                                return Some("unknown");
                            }
                        }
                        "per_row" => {
                            if v.as_bool() != Some(true) {
                                return Some("unknown");
                            }
                        }
                        _ => return Some("unknown"),
                    }
                }
                if !convrot_ok {
                    return Some("unknown");
                }
            }
            "mxfp8" | "float8_e8m0fnu" => return Some("mxfp8"),
            _ => return Some("unknown"),
        }
    }
    None
}

fn unsupported_krea2_quant_in_file(path: &Path, allow_dit_quant: bool) -> Option<&'static str> {
    if let Some(name) = file_name_lower(path) {
        if name.contains("mxfp8") {
            return Some("mxfp8");
        }
        if !allow_dit_quant && name.contains("nvfp4") {
            return Some("nvfp4");
        }
        if !allow_dit_quant && name.contains("mxfp4") {
            return Some("mxfp4");
        }
        if !allow_dit_quant && name.contains("fp8") {
            return Some("fp8");
        }
    }
    let header = read_safetensors_header(path)?;
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&header) {
        if let Some(Value::Object(meta_obj)) = map.get("__metadata__") {
            if let Some(err) = validate_quantization_metadata_header(meta_obj, allow_dit_quant) {
                return Some(err);
            }
        }
        for (key, meta) in &map {
            if key == "__metadata__" {
                continue;
            }
            if let Some(prefix) = key.strip_suffix(".weight_scale_2") {
                if !allow_dit_quant || !validate_nvfp4_layer(&map, prefix) {
                    return Some("nvfp4");
                }
                continue;
            }
            let Some(dtype) = meta.get("dtype").and_then(Value::as_str) else {
                continue;
            };
            let dt = dtype.to_ascii_uppercase();
            match dt.as_str() {
                "F4_E2M1" => return Some("nvfp4"),
                "F8_E8M0" => return Some("mxfp8"),
                "F8_E5M2" => return Some("fp8_e5m2"),
                "F8_E4M3" => {
                    if !allow_dit_quant {
                        return Some("fp8");
                    }
                    if let Some(prefix) = key.strip_suffix(".weight_scale") {
                        if !validate_nvfp4_layer(&map, prefix) {
                            return Some("nvfp4");
                        }
                        continue;
                    }
                    if key.ends_with(".weight_scale_inv") {
                        return Some("nvfp4");
                    }
                    let Some(prefix) = key.strip_suffix(".weight") else {
                        return Some("fp8");
                    };
                    let Some(shape) = parse_safetensors_shape(meta) else {
                        return Some("fp8");
                    };
                    if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                        return Some("fp8");
                    }
                    let scale_key = format!("{prefix}.weight_scale");
                    let scale_inv_key = format!("{prefix}.weight_scale_inv");
                    let scale_meta = match (map.get(&scale_key), map.get(&scale_inv_key)) {
                        (Some(_), Some(_)) => return Some("fp8"),
                        (Some(s), None) | (None, Some(s)) => s,
                        (None, None) => return Some("unscaled fp8"),
                    };
                    let Some(scale_dt) = scale_meta.get("dtype").and_then(Value::as_str) else {
                        return Some("fp8");
                    };
                    match scale_dt.to_ascii_uppercase().as_str() {
                        "F32" | "BF16" | "F16" => {}
                        "U8" | "F8_E8M0" => return Some("mxfp8"),
                        "F8_E4M3" => return Some("nvfp4"),
                        _ => return Some("fp8"),
                    }
                    let Some(scale_shape) = parse_safetensors_shape(scale_meta) else {
                        return Some("fp8");
                    };
                    if !fp8_scale_shape_supported(&scale_shape, shape[0], shape[1]) {
                        return Some("fp8");
                    }
                }
                "U8" => {
                    if key.ends_with(".comfy_quant") {
                        continue;
                    }
                    if let Some(prefix) = key.strip_suffix(".weight_scale") {
                        let is_fp8_weight = map
                            .get(&format!("{prefix}.weight"))
                            .and_then(|m| m.get("dtype"))
                            .and_then(Value::as_str)
                            .map(|s| s.eq_ignore_ascii_case("F8_E4M3"))
                            .unwrap_or(false);
                        if is_fp8_weight {
                            return Some("mxfp8");
                        }
                        if !allow_dit_quant || !validate_mxfp4_layer(&map, prefix) {
                            return Some("mxfp4");
                        }
                        continue;
                    }
                    if key.ends_with(".weight_scale_inv") {
                        return Some("mxfp4");
                    }
                    if let Some(prefix) = key
                        .strip_suffix(".weight")
                        .or_else(|| key.strip_suffix(".weight_packed"))
                    {
                        if let Some(scale_meta) = map.get(&format!("{prefix}.weight_scale")) {
                            let Some(scale_dt) = scale_meta.get("dtype").and_then(Value::as_str) else {
                                return Some("mxfp4");
                            };
                            match scale_dt.to_ascii_uppercase().as_str() {
                                "F8_E4M3" => {
                                    if !allow_dit_quant || !validate_nvfp4_layer(&map, prefix) {
                                        return Some("nvfp4");
                                    }
                                }
                                "U8" => {
                                    if !allow_dit_quant || !validate_mxfp4_layer(&map, prefix) {
                                        return Some("mxfp4");
                                    }
                                }
                                _ => return Some("mxfp4"),
                            }
                        } else {
                            return Some("fp4");
                        }
                    } else {
                        return Some("fp4");
                    }
                }
                "BF16" | "F16" | "F32" | "F64" | "I8" | "I16" | "U16" | "I32" | "U32"
                | "I64" | "U64" | "BOOL" => {}
                _ => return Some("unknown"),
            }
        }
    }
    None
}

fn check_krea2_weight_supported_mode(
    path: &Path,
    allow_dit_quant: bool,
    component: &str,
) -> Result<(), String> {
    let hint = if allow_dit_quant {
        "use bf16, int8_convrot, scaled fp8 (F8_E4M3), mxfp4, or nvfp4"
    } else {
        "use bf16 or int8_convrot"
    };
    if path.is_file() {
        if let Some(quant) = unsupported_krea2_quant_in_file(path, allow_dit_quant) {
            return Err(format!(
                "Unsupported Krea 2 {component} {quant} weights in {}: {hint}",
                path.display()
            ));
        }
        return Ok(());
    }
    if path.is_dir() {
        for entry in sorted_dir_entries(path) {
            if entry.is_file() && entry.extension() == Some(OsStr::new("safetensors")) {
                if let Some(quant) = unsupported_krea2_quant_in_file(&entry, allow_dit_quant) {
                    return Err(format!(
                        "Unsupported Krea 2 {component} {quant} weights in {}: {hint}",
                        entry.display()
                    ));
                }
            }
        }
    }
    Ok(())
}

fn check_krea2_dit_weight_supported(path: &Path) -> Result<(), String> {
    check_krea2_weight_supported_mode(path, true, "transformer")
}

fn check_krea2_non_dit_weight_supported(path: &Path, component: &str) -> Result<(), String> {
    check_krea2_weight_supported_mode(path, false, component)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum H3ComponentKind {
    Dit,
    TextEncoder,
    Vae,
}

fn is_embed_tokens_layer_name(name: &str) -> bool {
    name == "embed_tokens" || name.ends_with(".embed_tokens")
}

fn validate_h3_quant_spec(
    spec_obj: &serde_json::Map<String, Value>,
    layer_name: &str,
    kind: H3ComponentKind,
) -> Option<&'static str> {
    let Some(fmt) = spec_obj.get("format").and_then(Value::as_str) else {
        return Some("unknown");
    };
    if fmt == "asym_w4a8_int8" || fmt.contains("w4a8") {
        return Some("asym_w4a8_int8");
    }
    match fmt {
        "nvfp4" => {
            if kind == H3ComponentKind::Vae {
                return Some("nvfp4");
            }
            for (k, v) in spec_obj {
                match k.as_str() {
                    "format" => {}
                    "group_size" => {
                        if v.as_u64() != Some(16) {
                            return Some("nvfp4");
                        }
                    }
                    "full_precision_matrix_mult" => {
                        if !v.is_boolean() {
                            return Some("nvfp4");
                        }
                    }
                    _ => return Some("nvfp4"),
                }
            }
        }
        "int8_tensorwise" => {
            if kind == H3ComponentKind::Vae {
                return Some("int8_tensorwise");
            }
            let allow_plain = kind == H3ComponentKind::TextEncoder
                && is_embed_tokens_layer_name(layer_name);
            let mut convrot_ok = false;
            let mut has_convrot_groupsize = false;
            for (k, v) in spec_obj {
                match k.as_str() {
                    "format" => {}
                    "convrot" => {
                        if v.as_bool() == Some(true) {
                            convrot_ok = true;
                        } else if allow_plain && v.as_bool() == Some(false) {
                            // Plain int8_tensorwise embed_tokens is supported.
                        } else {
                            return Some("unknown");
                        }
                    }
                    "convrot_groupsize" => {
                        if v.as_u64() != Some(256) {
                            return Some("unknown");
                        }
                        has_convrot_groupsize = true;
                    }
                    "per_row" => {
                        if v.as_bool() != Some(true) {
                            return Some("unknown");
                        }
                    }
                    _ => return Some("unknown"),
                }
            }
            if convrot_ok {
                if !has_convrot_groupsize {
                    return Some("unknown");
                }
            } else if !allow_plain || has_convrot_groupsize {
                return Some("unknown");
            }
        }
        "mxfp4" => return Some("mxfp4"),
        "mxfp8" | "float8_e8m0fnu" => return Some("mxfp8"),
        "float8_e4m3fn"
        | "fp8_e4m3fn"
        | "float8_e4m3fn_rowwise"
        | "float8_e4m3fn_blockwise" => return Some("fp8"),
        _ => return Some("unknown"),
    }
    None
}

fn validate_h3_quantization_metadata_header(
    meta_obj: &serde_json::Map<String, Value>,
    kind: H3ComponentKind,
) -> (Option<&'static str>, std::collections::HashSet<String>) {
    let mut annotated_layers = std::collections::HashSet::new();
    let Some(raw_val) = meta_obj.get("_quantization_metadata") else {
        return (None, annotated_layers);
    };
    let Some(raw_str) = raw_val.as_str() else {
        return (Some("unknown"), annotated_layers);
    };
    let Ok(Value::Object(root)) = serde_json::from_str::<Value>(raw_str) else {
        return (Some("unknown"), annotated_layers);
    };
    let Some(layers_val) = root.get("layers") else {
        return (None, annotated_layers);
    };
    let Some(layers) = layers_val.as_object() else {
        return (Some("unknown"), annotated_layers);
    };
    for (layer_name, spec) in layers {
        let Some(spec_obj) = spec.as_object() else {
            return (Some("unknown"), annotated_layers);
        };
        if let Some(err) = validate_h3_quant_spec(spec_obj, layer_name, kind) {
            return (Some(err), annotated_layers);
        }
        annotated_layers.insert(layer_name.clone());
    }
    (None, annotated_layers)
}

fn unsupported_h3_quant_in_file(path: &Path, kind: H3ComponentKind) -> Option<&'static str> {
    if let Some(name) = file_name_lower(path) {
        if name.contains("w4a8") {
            return Some("asym_w4a8_int8");
        }
        if name.contains("mxfp8") {
            return Some("mxfp8");
        }
        if name.contains("mxfp4") {
            return Some("mxfp4");
        }
        if name.contains("fp8") {
            return Some("fp8");
        }
        if kind == H3ComponentKind::Vae && (name.contains("nvfp4") || name.contains("int8")) {
            return Some("quantized");
        }
    }
    let Some((header, data_start, file_len)) = read_safetensors_header_with_offset(path) else {
        return Some("malformed safetensors header");
    };
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&header) else {
        return Some("malformed safetensors header");
    };
    if let Some(Value::Object(meta_obj)) = map.get("__metadata__") {
        let (err, _layers) = validate_h3_quantization_metadata_header(meta_obj, kind);
        if let Some(e) = err {
            return Some(e);
        }
    }
    for key in map.keys() {
        if key.ends_with(".weight_codebook")
            || key.ends_with(".weight_s_channel")
            || key.ends_with(".weight_s_rel")
        {
            return Some("asym_w4a8_int8");
        }
        if key.ends_with(".weight_packed") {
            return Some("weight_packed");
        }
    }
    for (key, meta) in &map {
        if key == "__metadata__" {
            continue;
        }
        let Some(dtype) = meta.get("dtype").and_then(Value::as_str) else {
            return Some("malformed safetensors header");
        };
        let dt = dtype.to_ascii_uppercase();
        if key.ends_with(".comfy_attention.config") {
            if kind == H3ComponentKind::Dit && dt == "U8" {
                continue;
            }
            return Some("unknown");
        }
        if key.ends_with(".input_scale") {
            if kind != H3ComponentKind::Vae && matches!(dt.as_str(), "F32" | "BF16" | "F16") {
                continue;
            }
            return Some("unknown");
        }
        if key.ends_with(".pre_quant_scale") {
            if kind == H3ComponentKind::TextEncoder
                && matches!(dt.as_str(), "F32" | "BF16" | "F16")
            {
                continue;
            }
            return Some("unknown");
        }
        if let Some(prefix) = key.strip_suffix(".weight_scale_2") {
            if kind == H3ComponentKind::Vae
                || map.contains_key(&format!("{prefix}.weight_packed"))
                || !validate_nvfp4_layer(&map, prefix)
            {
                return Some("nvfp4");
            }
            continue;
        }
        match dt.as_str() {
            "F4_E2M1" => return Some("nvfp4"),
            "F8_E8M0" => return Some("mxfp8"),
            "F8_E5M2" => return Some("fp8_e5m2"),
            "F8_E4M3" => {
                if kind == H3ComponentKind::Vae {
                    return Some("fp8");
                }
                if let Some(prefix) = key.strip_suffix(".weight_scale") {
                    if map.contains_key(&format!("{prefix}.weight_packed"))
                        || !validate_nvfp4_layer(&map, prefix)
                    {
                        return Some("nvfp4");
                    }
                    continue;
                }
                return Some("fp8");
            }
            "U8" => {
                if let Some(prefix) = key.strip_suffix(".comfy_quant") {
                    if kind == H3ComponentKind::Vae {
                        return Some("quantized");
                    }
                    let Some(raw_bytes) = read_safetensors_u8_tensor(path, data_start, file_len, meta)
                    else {
                        return Some("malformed comfy_quant");
                    };
                    let Ok(Value::Object(spec_obj)) = serde_json::from_slice::<Value>(&raw_bytes) else {
                        return Some("malformed comfy_quant");
                    };
                    if let Some(err) = validate_h3_quant_spec(&spec_obj, prefix, kind) {
                        return Some(err);
                    }
                    continue;
                }
                if let Some(prefix) = key.strip_suffix(".weight_scale") {
                    let is_fp8_weight = map
                        .get(&format!("{prefix}.weight"))
                        .and_then(|m| m.get("dtype"))
                        .and_then(Value::as_str)
                        .map(|s| s.eq_ignore_ascii_case("F8_E4M3"))
                        .unwrap_or(false);
                    if is_fp8_weight {
                        return Some("mxfp8");
                    }
                    return Some("mxfp4");
                }
                if key.ends_with(".weight_scale_inv") {
                    return Some("mxfp4");
                }
                if let Some(prefix) = key.strip_suffix(".weight") {
                    if let Some(scale_meta) = map.get(&format!("{prefix}.weight_scale")) {
                        let Some(scale_dt) = scale_meta.get("dtype").and_then(Value::as_str) else {
                            return Some("fp4");
                        };
                        match scale_dt.to_ascii_uppercase().as_str() {
                            "F8_E4M3" => {
                                if kind == H3ComponentKind::Vae
                                    || !validate_nvfp4_layer(&map, prefix)
                                {
                                    return Some("nvfp4");
                                }
                            }
                            "U8" => return Some("mxfp4"),
                            _ => return Some("fp4"),
                        }
                    } else {
                        return Some("fp4");
                    }
                } else {
                    return Some("fp4");
                }
            }
            "I8" => {
                if kind == H3ComponentKind::Vae {
                    return Some("int8");
                }
                let Some(prefix) = key.strip_suffix(".weight") else {
                    return Some("int8");
                };
                let Some(scale_meta) = map.get(&format!("{prefix}.weight_scale")) else {
                    return Some("unscaled int8");
                };
                let Some(scale_dt) = scale_meta.get("dtype").and_then(Value::as_str) else {
                    return Some("unscaled int8");
                };
                if !matches!(scale_dt.to_ascii_uppercase().as_str(), "F32" | "BF16" | "F16") {
                    return Some("int8");
                }
                let Some(cq_meta) = map.get(&format!("{prefix}.comfy_quant")) else {
                    return Some("unannotated int8");
                };
                let Some(raw_bytes) = read_safetensors_u8_tensor(path, data_start, file_len, cq_meta)
                else {
                    return Some("malformed comfy_quant");
                };
                let Ok(Value::Object(spec_obj)) = serde_json::from_slice::<Value>(&raw_bytes) else {
                    return Some("malformed comfy_quant");
                };
                if spec_obj.get("format").and_then(Value::as_str) != Some("int8_tensorwise") {
                    return Some("int8_comfy_quant_mismatch");
                }
                if let Some(err) = validate_h3_quant_spec(&spec_obj, prefix, kind) {
                    return Some(err);
                }
            }
            "BF16" | "F16" | "F32" | "F64" | "I16" | "U16" | "I32" | "U32"
            | "I64" | "U64" | "BOOL" => {}
            _ => return Some("unknown"),
        }
    }
    None
}

fn check_h3_component_dir_unambiguous(
    dir: &Path,
    component: &str,
    flag: &str,
) -> Result<(), String> {
    let shards: Vec<PathBuf> = sorted_dir_entries(dir)
        .into_iter()
        .filter(|p| p.is_file() && p.extension() == Some(OsStr::new("safetensors")))
        .collect();
    if shards.len() <= 1 {
        return Ok(());
    }
    let mut seen_keys = std::collections::HashSet::new();
    for shard in &shards {
        let Some(header) = read_safetensors_header(shard) else {
            return Err(format!(
                "Unreadable MiniMax-H3-Image {component} safetensors header in {}",
                shard.display()
            ));
        };
        let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&header) else {
            return Err(format!(
                "Malformed MiniMax-H3-Image {component} safetensors header in {}",
                shard.display()
            ));
        };
        for key in map.keys() {
            if key == "__metadata__" {
                continue;
            }
            if !seen_keys.insert(key.clone()) {
                return Err(format!(
                    "Multiple MiniMax-H3-Image {component} checkpoints found in {}, pass a single .safetensors file via {flag} PATH",
                    dir.display()
                ));
            }
        }
    }
    Ok(())
}

fn check_h3_weight_supported_mode(
    path: &Path,
    kind: H3ComponentKind,
    component: &str,
) -> Result<(), String> {
    let hint = match kind {
        H3ComponentKind::Dit | H3ComponentKind::TextEncoder => {
            "use bf16, int8_convrot, or nvfp4"
        }
        H3ComponentKind::Vae => "use bf16, fp16, or fp32",
    };
    let flag = match kind {
        H3ComponentKind::Dit => "--transformer",
        H3ComponentKind::TextEncoder => "--text-encoder",
        H3ComponentKind::Vae => "--vae",
    };
    if path.is_file() {
        if let Some(quant) = unsupported_h3_quant_in_file(path, kind) {
            return Err(format!(
                "Unsupported MiniMax-H3-Image {component} {quant} weights in {}: {hint}",
                path.display()
            ));
        }
        return Ok(());
    }
    if path.is_dir() {
        check_h3_component_dir_unambiguous(path, component, flag)?;
        for entry in sorted_dir_entries(path) {
            if entry.is_file() && entry.extension() == Some(OsStr::new("safetensors")) {
                if let Some(quant) = unsupported_h3_quant_in_file(&entry, kind) {
                    return Err(format!(
                        "Unsupported MiniMax-H3-Image {component} {quant} weights in {}: {hint}",
                        entry.display()
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Validates that a MiniMax-H3-Image DiT checkpoint uses a supported format (`bf16`, `int8_convrot`, or `nvfp4`).
pub fn check_h3_dit_weight_supported(path: &Path) -> Result<(), String> {
    check_h3_weight_supported_mode(path, H3ComponentKind::Dit, "transformer")
}

/// Validates that a MiniMax-H3-Image text encoder checkpoint uses a supported format (`bf16`, `int8_convrot`, or `nvfp4`).
pub fn check_h3_text_encoder_weight_supported(path: &Path) -> Result<(), String> {
    check_h3_weight_supported_mode(path, H3ComponentKind::TextEncoder, "text_encoder")
}

/// Validates that a MiniMax-H3-Image VAE checkpoint uses an unquantized floating-point format.
pub fn check_h3_vae_weight_supported(path: &Path) -> Result<(), String> {
    check_h3_weight_supported_mode(path, H3ComponentKind::Vae, "vae")
}

/// Validates all three MiniMax-H3-Image component checkpoints before loading weights.
pub fn check_h3_component_weights_supported(
    transformer: &Path,
    text_encoder: &Path,
    vae: &Path,
) -> Result<(), String> {
    check_h3_dit_weight_supported(transformer)?;
    check_h3_text_encoder_weight_supported(text_encoder)?;
    check_h3_vae_weight_supported(vae)?;
    Ok(())
}

pub(crate) fn comfy_search_roots(model_root: &Path, transformer: Option<&Path>) -> Vec<PathBuf> {
    krea2_search_roots(model_root, transformer)
}

pub(crate) fn is_h3_text_encoder_safetensors(path: &Path) -> bool {
    if path.extension() != Some(OsStr::new("safetensors"))
        || is_h3_safetensors(path)
        || is_vae_safetensors(path)
    {
        return false;
    }
    let Some(header) = read_safetensors_header(path) else {
        return false;
    };
    if header.contains("linear_attn") {
        return false;
    }
    header.contains("embed_tokens.weight") || header.contains("layers.0.")
}

pub(crate) fn is_h3_vae_safetensors(path: &Path) -> bool {
    if path.extension() != Some(OsStr::new("safetensors")) || is_h3_safetensors(path) {
        return false;
    }
    if is_vae_safetensors(path) {
        return true;
    }
    let Some(header) = read_safetensors_header(path) else {
        return false;
    };
    header.contains("post_quant_conv.weight") || header.contains("decoder.register_tokens")
}

pub(crate) fn resolve_h3_tokenizer_path(
    explicit: Option<&Path>,
    search_roots: &[PathBuf],
) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        let resolved = if path.is_dir() {
            path.join("tokenizer.json")
        } else {
            path.to_path_buf()
        };
        if !resolved.is_file() {
            return Err(format!(
                "Missing MiniMax-H3-Image tokenizer file: {}",
                resolved.display()
            ));
        }
        return Ok(resolved);
    }
    for dir in search_roots {
        for rel in [
            "tokenizer/tokenizer.json",
            "text_encoders/tokenizer.json",
            "split_files/text_encoders/tokenizer.json",
            "tokenizer.json",
        ] {
            let candidate = dir.join(rel);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    Err(
        "Missing MiniMax-H3-Image tokenizer JSON, pass --tokenizer /path/to/tokenizer.json"
            .to_owned(),
    )
}

pub(crate) fn find_h3_transformer(search_roots: &[PathBuf]) -> Result<PathBuf, String> {
    for root in search_roots {
        for rel in ["split_files/diffusion_models", "diffusion_models", "."] {
            let dir = if rel == "." {
                root.clone()
            } else {
                root.join(rel)
            };
            if !dir.is_dir() {
                continue;
            }
            let matches: Vec<PathBuf> = sorted_dir_entries(&dir)
                .into_iter()
                .filter(|p| p.is_file() && is_h3_safetensors(p))
                .collect();
            if matches.len() == 1 {
                return Ok(matches.into_iter().next().unwrap());
            }
            if matches.len() > 1 {
                return Err(format!(
                    "Multiple MiniMax-H3-Image transformer files found in {}, pass --transformer PATH",
                    dir.display()
                ));
            }
        }
    }
    Err("Missing MiniMax-H3-Image transformer safetensors, pass --transformer PATH".to_owned())
}

pub(crate) fn find_h3_text_encoder(
    search_roots: &[PathBuf],
    tf_path: &Path,
) -> Result<PathBuf, String> {
    let tf_name = file_name_lower(tf_path).unwrap_or_default();
    let prefer_tag = if tf_name.contains("nvfp4") {
        Some("nvfp4")
    } else if tf_name.contains("int8") {
        Some("int8")
    } else if tf_name.contains("bf16") {
        Some("bf16")
    } else {
        None
    };
    let pick_matching = |matches: Vec<PathBuf>, dir: &Path| -> Result<Option<PathBuf>, String> {
        if matches.is_empty() {
            return Ok(None);
        }
        if matches.len() == 1 {
            return Ok(Some(matches.into_iter().next().unwrap()));
        }
        if let Some(tag) = prefer_tag {
            let narrowed: Vec<PathBuf> = matches
                .iter()
                .filter(|p| file_name_lower(p).is_some_and(|n| n.contains(tag)))
                .cloned()
                .collect();
            if narrowed.len() == 1 {
                return Ok(Some(narrowed.into_iter().next().unwrap()));
            }
        }
        Err(format!(
            "Multiple MiniMax-H3-Image text encoder files found in {}, pass --text-encoder PATH",
            dir.display()
        ))
    };

    for root in search_roots {
        for rel in ["split_files/text_encoders", "text_encoders"] {
            let dir = root.join(rel);
            if !dir.is_dir() {
                continue;
            }
            let matches: Vec<PathBuf> = sorted_dir_entries(&dir)
                .into_iter()
                .filter(|p| p.is_file() && is_h3_text_encoder_safetensors(p))
                .collect();
            if let Some(found) = pick_matching(matches, &dir)? {
                return Ok(found);
            }
        }
        if root.is_dir() {
            let matches: Vec<PathBuf> = sorted_dir_entries(root)
                .into_iter()
                .filter(|p| p.is_file() && is_h3_text_encoder_safetensors(p))
                .collect();
            if let Some(found) = pick_matching(matches, root)? {
                return Ok(found);
            }
        }
    }
    Err("Missing MiniMax-H3-Image text encoder file, pass --text-encoder PATH".to_owned())
}

pub(crate) fn find_h3_vae(search_roots: &[PathBuf]) -> Result<PathBuf, String> {
    for root in search_roots {
        for rel in ["split_files/vae", "vae"] {
            let dir = root.join(rel);
            if !dir.is_dir() {
                continue;
            }
            if let Some(found) = find_single_safetensors(&[dir])? {
                return Ok(found);
            }
        }
        if root.is_dir() {
            let matches: Vec<PathBuf> = sorted_dir_entries(root)
                .into_iter()
                .filter(|p| p.is_file() && is_h3_vae_safetensors(p))
                .collect();
            if matches.len() == 1 {
                return Ok(matches.into_iter().next().unwrap());
            }
            if matches.len() > 1 {
                return Err(format!(
                    "Multiple MiniMax-H3-Image VAE safetensors files found in {}, pass --vae PATH",
                    root.display()
                ));
            }
        }
    }
    Err("Missing MiniMax-H3-Image VAE file, pass --vae PATH".to_owned())
}

fn krea2_search_roots(model_root: &Path, transformer: Option<&Path>) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !roots.contains(&p) {
            roots.push(p);
        }
    };
    let push_ancestors = |file: &Path, push: &mut dyn FnMut(PathBuf)| {
        if let Some(parent) = file.parent() {
            let dir = if parent.as_os_str().is_empty() {
                Path::new(".")
            } else {
                parent
            };
            push(dir.to_path_buf());
            if dir.file_name() == Some(OsStr::new("diffusion_models")) {
                if let Some(grand) = dir.parent() {
                    let grand_dir = if grand.as_os_str().is_empty() {
                        Path::new(".")
                    } else {
                        grand
                    };
                    push(grand_dir.to_path_buf());
                    if grand_dir.file_name() == Some(OsStr::new("split_files")) {
                        if let Some(great) = grand_dir.parent() {
                            let great_dir = if great.as_os_str().is_empty() {
                                Path::new(".")
                            } else {
                                great
                            };
                            push(great_dir.to_path_buf());
                        }
                    }
                }
            }
        }
    };
    if let Some(tf) = transformer {
        if tf.is_dir() {
            push_unique(tf.to_path_buf());
        }
        push_ancestors(tf, &mut push_unique);
        if model_root.is_dir() {
            push_unique(model_root.to_path_buf());
        }
    } else {
        if model_root.is_dir() {
            push_unique(model_root.to_path_buf());
        }
        push_ancestors(model_root, &mut push_unique);
    }
    roots
}

fn resolve_krea2_tokenizer_path(
    explicit: Option<&Path>,
    search_roots: &[PathBuf],
) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        let resolved = if path.is_dir() {
            path.join("tokenizer.json")
        } else {
            path.to_path_buf()
        };
        if !resolved.is_file() {
            return Err(format!(
                "Missing Krea 2 tokenizer file: {}",
                resolved.display()
            ));
        }
        return Ok(resolved);
    }
    for dir in search_roots {
        for rel in [
            "tokenizer/tokenizer.json",
            "text_encoders/tokenizer.json",
            "split_files/text_encoders/tokenizer.json",
            "tokenizer.json",
        ] {
            let candidate = dir.join(rel);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    Err(
        "Missing Krea 2 tokenizer JSON, pass --tokenizer /path/to/Qwen3-VL-4B/tokenizer.json"
            .to_owned(),
    )
}

fn infer_krea2_diffusers_variant(root: &Path, transformer: &Path) -> Krea2Variant {
    for index_name in ["modular_model_index.json", "model_index.json"] {
        if let Some(text) = read_small_json(&root.join(index_name)) {
            if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&text) {
                if let Some(Value::Bool(distilled)) = map.get("is_distilled") {
                    return if *distilled {
                        Krea2Variant::Turbo
                    } else {
                        Krea2Variant::Raw
                    };
                }
            }
        }
    }
    for path in [transformer, root] {
        if let Some(name) = file_name_lower(path) {
            if name.contains("turbo") || name.contains("distill") || name.contains("tdm") {
                return Krea2Variant::Turbo;
            }
        }
    }
    Krea2Variant::Raw
}

fn infer_krea2_single_file_variant(root: &Path, transformer: &Path) -> Krea2Variant {
    if let Some(name) = file_name_lower(transformer) {
        if name.contains("turbo") || name.contains("distill") || name.contains("tdm") {
            return Krea2Variant::Turbo;
        }
        if name.contains("raw") || name.contains("base") || name.contains("midtrain") {
            return Krea2Variant::Raw;
        }
    }
    if root.is_dir() {
        if let Some(name) = file_name_lower(root) {
            if name.contains("turbo") || name.contains("distill") {
                return Krea2Variant::Turbo;
            }
        }
    }
    Krea2Variant::Raw
}

fn matches_krea2_variant_name(path: &Path, variant: Krea2Variant) -> bool {
    let Some(name) = file_name_lower(path) else {
        return false;
    };
    match variant {
        Krea2Variant::Turbo => name.contains("turbo") || name.contains("distill"),
        Krea2Variant::Raw => name.contains("raw") || name.contains("base"),
    }
}

fn is_qwen3vl_text_encoder_safetensors(path: &Path) -> bool {
    if path.extension() != Some(OsStr::new("safetensors")) || is_krea2_safetensors(path) {
        return false;
    }
    if let Some(name) = file_name_lower(path) {
        if name.contains("qwen3vl") || name.contains("qwen3_vl") || name.contains("qwen_3_vl") {
            return true;
        }
    }
    let Some(header) = read_safetensors_header(path) else {
        return false;
    };
    header.contains("embed_tokens.weight")
        && !header.contains("decoder.upsamples.")
        && !header.contains("decoder.up_blocks.")
}

fn is_vae_safetensors(path: &Path) -> bool {
    if path.extension() != Some(OsStr::new("safetensors")) {
        return false;
    }
    if let Some(name) = file_name_lower(path) {
        if name.contains("vae") {
            return true;
        }
    }
    let Some(header) = read_safetensors_header(path) else {
        return false;
    };
    header.contains("decoder.upsamples.") || header.contains("decoder.up_blocks.")
}

fn find_krea2_transformer(
    search_roots: &[PathBuf],
    variant: Option<Krea2Variant>,
) -> Result<PathBuf, String> {
    for root in search_roots {
        for rel in ["split_files/diffusion_models", "diffusion_models", "."] {
            let dir = if rel == "." {
                root.clone()
            } else {
                root.join(rel)
            };
            if !dir.is_dir() {
                continue;
            }
            let matches: Vec<PathBuf> = sorted_dir_entries(&dir)
                .into_iter()
                .filter(|p| p.is_file() && is_krea2_safetensors(p))
                .collect();
            if matches.len() == 1 {
                return Ok(matches.into_iter().next().unwrap());
            }
            if matches.len() > 1 {
                if let Some(v) = variant {
                    let narrowed: Vec<PathBuf> = matches
                        .iter()
                        .filter(|p| matches_krea2_variant_name(p, v))
                        .cloned()
                        .collect();
                    if narrowed.len() == 1 {
                        return Ok(narrowed.into_iter().next().unwrap());
                    }
                }
                return Err(format!(
                    "Multiple Krea 2 transformer files found in {}, pass --transformer PATH",
                    dir.display()
                ));
            }
        }
    }
    Err("Missing Krea 2 transformer safetensors, pass --transformer PATH".to_owned())
}

fn find_krea2_text_encoder(
    search_roots: &[PathBuf],
    tf_path: &Path,
) -> Result<PathBuf, String> {
    let tf_int8 = file_name_lower(tf_path).is_some_and(|n| n.contains("int8"));
    let pick_matching = |matches: Vec<PathBuf>, dir: &Path| -> Result<Option<PathBuf>, String> {
        if matches.is_empty() {
            return Ok(None);
        }
        if matches.len() == 1 {
            return Ok(Some(matches.into_iter().next().unwrap()));
        }
        let narrowed: Vec<PathBuf> = matches
            .iter()
            .filter(|p| {
                file_name_lower(p).is_some_and(|n| {
                    if tf_int8 {
                        n.contains("int8")
                    } else {
                        n.contains("bf16")
                    }
                })
            })
            .cloned()
            .collect();
        if narrowed.len() == 1 {
            return Ok(Some(narrowed.into_iter().next().unwrap()));
        }
        Err(format!(
            "Multiple text encoder safetensors files found in {}, pass --text-encoder PATH",
            dir.display()
        ))
    };

    for root in search_roots {
        for rel in ["split_files/text_encoders", "text_encoders"] {
            let dir = root.join(rel);
            if !dir.is_dir() {
                continue;
            }
            let matches: Vec<PathBuf> = sorted_dir_entries(&dir)
                .into_iter()
                .filter(|p| p.is_file() && p.extension() == Some(OsStr::new("safetensors")))
                .collect();
            if let Some(found) = pick_matching(matches, &dir)? {
                return Ok(found);
            }
        }
        if root.is_dir() {
            let matches: Vec<PathBuf> = sorted_dir_entries(root)
                .into_iter()
                .filter(|p| p.is_file() && is_qwen3vl_text_encoder_safetensors(p))
                .collect();
            if let Some(found) = pick_matching(matches, root)? {
                return Ok(found);
            }
        }
    }
    Err("Missing Krea 2 text encoder file, pass --text-encoder PATH".to_owned())
}

fn find_krea2_vae(search_roots: &[PathBuf]) -> Result<PathBuf, String> {
    for root in search_roots {
        for rel in ["split_files/vae", "vae"] {
            let dir = root.join(rel);
            if !dir.is_dir() {
                continue;
            }
            if let Some(found) = find_single_safetensors(&[dir])? {
                return Ok(found);
            }
        }
        if root.is_dir() {
            let matches: Vec<PathBuf> = sorted_dir_entries(root)
                .into_iter()
                .filter(|p| p.is_file() && is_vae_safetensors(p))
                .collect();
            if matches.len() == 1 {
                return Ok(matches.into_iter().next().unwrap());
            }
            if matches.len() > 1 {
                return Err(format!(
                    "Multiple VAE safetensors files found in {}, pass --vae PATH",
                    root.display()
                ));
            }
        }
    }
    Err("Missing Krea 2 VAE file, pass --vae PATH".to_owned())
}

/// Resolves Diffusers or single-file component paths for a Krea 2 checkpoint.
pub fn resolve_krea2_paths(
    model_root: &Path,
    transformer: Option<&Path>,
    text_encoder: Option<&Path>,
    vae: Option<&Path>,
    tokenizer: Option<&Path>,
    variant: Option<Krea2Variant>,
) -> Result<Krea2Paths, String> {
    let force_single_file = model_root.is_file() || transformer.is_some_and(Path::is_file);
    let is_diffusers = !force_single_file
        && (model_root.is_dir() || transformer.is_some_and(Path::is_dir))
        && has_krea2_diffusers_layout(model_root, transformer);

    if is_diffusers {
        let diffusers_root = if model_root.is_dir() && has_krea2_diffusers_layout(model_root, None) {
            model_root
        } else if let Some(tf_parent) = transformer.filter(|p| p.is_dir()).and_then(Path::parent) {
            tf_parent
        } else {
            model_root
        };
        let tf_path = transformer
            .map(Path::to_path_buf)
            .unwrap_or_else(|| {
                ["transformer", "transformer_diffusers"]
                    .map(|dir| diffusers_root.join(dir))
                    .into_iter()
                    .find(|dir| is_krea2_transformer_config(&dir.join("config.json")))
                    .unwrap_or_else(|| {
                        let transformer = diffusers_root.join("transformer");
                        if transformer.exists() {
                            transformer
                        } else {
                            diffusers_root.join("transformer_diffusers")
                        }
                    })
            });
        let te_path = text_encoder
            .map(Path::to_path_buf)
            .unwrap_or_else(|| diffusers_root.join("text_encoder"));
        let vae_path = vae
            .map(Path::to_path_buf)
            .unwrap_or_else(|| {
                let vae = diffusers_root.join("vae");
                if vae.exists() { vae } else { diffusers_root.join("vae_diffusers") }
            });

        for (label, path, allow_fp8) in [
            ("transformer", &tf_path, true),
            ("text_encoder", &te_path, false),
            ("vae", &vae_path, false),
        ] {
            if !path.is_dir() && !path.is_file() {
                return Err(format!(
                    "Missing Krea 2 {label} component at {}",
                    path.display()
                ));
            }
            if allow_fp8 {
                check_krea2_dit_weight_supported(path)?;
            } else {
                check_krea2_non_dit_weight_supported(path, label)?;
            }
        }

        let tok_path = resolve_krea2_tokenizer_path(tokenizer, &[diffusers_root.to_path_buf()])?;
        let resolved_variant =
            variant.unwrap_or_else(|| infer_krea2_diffusers_variant(diffusers_root, &tf_path));

        return Ok(Krea2Paths {
            transformer: tf_path,
            text_encoder: te_path,
            tokenizer: tok_path,
            vae: vae_path,
            layout: Krea2Layout::Diffusers,
            variant: resolved_variant,
        });
    }

    if !model_root.exists() && transformer.is_none() {
        return Err(format!(
            "Krea 2 checkpoint path does not exist: {}",
            model_root.display()
        ));
    }

    let search_roots = krea2_search_roots(model_root, transformer);

    let tf_path = match transformer {
        Some(path) => path.to_path_buf(),
        None if model_root.is_file() => model_root.to_path_buf(),
        None => find_krea2_transformer(&search_roots, variant)?,
    };
    if !tf_path.is_file() {
        return Err(format!(
            "Missing Krea 2 transformer file: {}",
            tf_path.display()
        ));
    }
    if !is_krea2_safetensors(&tf_path) {
        return Err(format!(
            "Safetensors file is not a Krea 2 checkpoint: {}",
            tf_path.display()
        ));
    }
    check_krea2_dit_weight_supported(&tf_path)?;

    let te_path = match text_encoder {
        Some(path) => {
            if !path.is_file() && !path.is_dir() {
                return Err(format!(
                    "Missing Krea 2 text encoder path: {}",
                    path.display()
                ));
            }
            path.to_path_buf()
        }
        None => find_krea2_text_encoder(&search_roots, &tf_path)?,
    };
    check_krea2_non_dit_weight_supported(&te_path, "text_encoder")?;

    let vae_path = match vae {
        Some(path) => {
            if !path.is_file() && !path.is_dir() {
                return Err(format!("Missing Krea 2 VAE path: {}", path.display()));
            }
            path.to_path_buf()
        }
        None => find_krea2_vae(&search_roots)?,
    };
    check_krea2_non_dit_weight_supported(&vae_path, "vae")?;

    let tok_path = resolve_krea2_tokenizer_path(tokenizer, &search_roots)?;
    let resolved_variant =
        variant.unwrap_or_else(|| infer_krea2_single_file_variant(model_root, &tf_path));

    Ok(Krea2Paths {
        transformer: tf_path,
        text_encoder: te_path,
        tokenizer: tok_path,
        vae: vae_path,
        layout: Krea2Layout::SingleFile,
        variant: resolved_variant,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let root = std::env::temp_dir();
            loop {
                let id = NEXT_ID.fetch_add(1, Relaxed);
                let path = root.join(format!("vf-manifest-{tag}-{}-{id}", std::process::id()));
                match fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(err) => panic!("failed to create temp dir: {err}"),
                }
            }
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_fake_safetensors(path: &Path, keys: &[&str]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let mut json = String::from("{");
        for (idx, key) in keys.iter().enumerate() {
            if idx > 0 {
                json.push(',');
            }
            json.push_str(&format!(
                "\"{key}\":{{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}"
            ));
        }
        json.push('}');
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(json.as_bytes());
        bytes.extend_from_slice(&[0u8; 2]);
        fs::write(path, bytes).unwrap();
    }

    fn create_anima_diffusers_fixture(root: &Path) {
        for dir in [
            "transformer",
            "text_encoder",
            "text_conditioner",
            "vae",
            "tokenizer",
            "t5_tokenizer",
        ] {
            fs::create_dir_all(root.join(dir)).unwrap();
        }
        fs::write(
            root.join("modular_model_index.json"),
            r#"{"_class_name":"AnimaModularPipeline"}"#,
        )
        .unwrap();
        fs::write(root.join("tokenizer/tokenizer.json"), "{}").unwrap();
        fs::write(root.join("t5_tokenizer/tokenizer.json"), "{}").unwrap();
    }

    #[test]
    fn detects_moss_h3_and_anima_diffusers_layouts() {
        let moss = TempDir::new("moss");
        fs::create_dir_all(moss.path().join("DiffusionModels")).unwrap();
        let moss_weight = moss.path().join("DiffusionModels/moss_image_sft_bf16.safetensors");
        fs::write(&moss_weight, b"MiniMaxH3 pdd 5376 non-json bytes").unwrap();
        assert_eq!(
            detect_image_checkpoint(moss.path()).unwrap(),
            ImageModelKind::MossImage
        );
        assert_eq!(
            detect_image_checkpoint_with_components(moss.path(), Some(&moss_weight), None, None)
                .unwrap(),
            ImageModelKind::MossImage
        );

        let h3 = TempDir::new("h3");
        fs::create_dir_all(h3.path().join("transformer_diffusers")).unwrap();
        fs::create_dir_all(h3.path().join("text_encoder")).unwrap();
        fs::create_dir_all(h3.path().join("vae_diffusers")).unwrap();
        fs::write(
            h3.path().join("modular_model_index.json"),
            r#"{"_class_name":"MiniMaxH3ImageModularPipeline"}"#,
        )
        .unwrap();
        assert_eq!(
            detect_image_checkpoint(h3.path()).unwrap(),
            ImageModelKind::MinimaxH3Image
        );

        let anima = TempDir::new("anima-diffusers");
        create_anima_diffusers_fixture(anima.path());
        assert_eq!(
            detect_image_checkpoint(anima.path()).unwrap(),
            ImageModelKind::Anima
        );
        let resolved =
            resolve_anima_paths(anima.path(), None, None, None, None, None).unwrap();
        assert!(resolved.is_diffusers_layout);
        assert_eq!(resolved.transformer, anima.path().join("transformer"));
        assert_eq!(
            resolved.text_conditioner,
            Some(anima.path().join("text_conditioner"))
        );
        assert_eq!(
            resolved.t5_tokenizer,
            anima.path().join("t5_tokenizer/tokenizer.json")
        );
    }

    #[test]
    fn detects_and_resolves_anima_single_file_and_split_files() {
        let split = TempDir::new("anima-split");
        let tf_path = split
            .path()
            .join("split_files/diffusion_models/anima-base-v1.0.safetensors");
        let te_path = split
            .path()
            .join("split_files/text_encoders/qwen_3_06b_base.safetensors");
        let vae_path = split
            .path()
            .join("split_files/vae/qwen_image_vae.safetensors");
        write_fake_safetensors(
            &tf_path,
            &["net.x_embedder.proj.1.weight", "net.llm_adapter.norm.weight"],
        );
        write_fake_safetensors(&te_path, &["model.norm.weight"]);
        write_fake_safetensors(&vae_path, &["decoder.upsamples.0.weight"]);
        fs::create_dir_all(split.path().join("tokenizer")).unwrap();
        fs::create_dir_all(split.path().join("t5_tokenizer")).unwrap();
        fs::write(split.path().join("tokenizer/tokenizer.json"), "{}").unwrap();
        fs::write(split.path().join("t5_tokenizer/tokenizer.json"), "{}").unwrap();

        assert_eq!(
            detect_image_checkpoint(split.path()).unwrap(),
            ImageModelKind::Anima
        );
        assert_eq!(
            detect_image_checkpoint(&tf_path).unwrap(),
            ImageModelKind::Anima
        );
        let paths = resolve_anima_paths(split.path(), None, None, None, None, None).unwrap();
        assert!(!paths.is_diffusers_layout);
        assert_eq!(paths.text_conditioner, None);
        assert_eq!(paths.transformer, tf_path);
        assert_eq!(paths.text_encoder, te_path);
        assert_eq!(paths.vae, vae_path);

        let turbo = TempDir::new("anima-turbo");
        let turbo_tf = turbo.path().join("anima-turbo-v1.2b.safetensors");
        write_fake_safetensors(
            &turbo_tf,
            &[
                "model.diffusion_model.x_embedder.proj.1.weight",
                "model.diffusion_model.llm_adapter.norm.weight",
            ],
        );
        assert_eq!(
            detect_image_checkpoint(&turbo_tf).unwrap(),
            ImageModelKind::Anima
        );
    }

    #[test]
    fn fails_closed_on_unknown_missing_incomplete_and_spiece_model() {
        let missing = Path::new("/nonexistent/vf/checkpoint/root");
        assert!(detect_image_checkpoint(missing).is_err());

        let unknown = TempDir::new("unknown");
        fs::write(unknown.path().join("model_index.json"), "{}").unwrap();
        assert!(detect_image_checkpoint(unknown.path()).is_err());

        let incomplete = TempDir::new("incomplete-anima");
        create_anima_diffusers_fixture(incomplete.path());
        fs::remove_dir_all(incomplete.path().join("vae")).unwrap();
        assert!(resolve_anima_paths(incomplete.path(), None, None, None, None, None).is_err());

        let spiece = TempDir::new("spiece");
        create_anima_diffusers_fixture(spiece.path());
        fs::remove_file(spiece.path().join("t5_tokenizer/tokenizer.json")).unwrap();
        let bare_spiece = spiece.path().join("t5_tokenizer/spiece.model");
        fs::write(&bare_spiece, b"dummy").unwrap();
        let dir_err = resolve_anima_paths(spiece.path(), None, None, None, None, None).unwrap_err();
        assert!(dir_err.contains("t5_tokenizer/tokenizer.json"), "{dir_err}");

        let explicit_err = resolve_anima_paths(
            spiece.path(),
            None,
            None,
            None,
            None,
            Some(&bare_spiece),
        )
        .unwrap_err();
        assert!(
            explicit_err.contains("t5_tokenizer/tokenizer.json"),
            "{explicit_err}"
        );
    }

    #[test]
    fn moss_auto_discovers_unique_weights_and_tokenizer_when_fixed_names_absent() {
        let moss = TempDir::new("moss-auto");
        let tf = moss.path().join("DiffusionModels/moss_image_sft_q8.safetensors");
        let te = moss.path().join("TextEncoders/qwen3.5_9b_q8.safetensors");
        let vae = moss.path().join("VAE/custom_vae.safetensors");
        let tok = moss.path().join("DiffusionModels/CustomMoss/tokenizer/tokenizer.json");
        for path in [&tf, &te, &vae] {
            write_fake_safetensors(path, &["weight"]);
        }
        fs::create_dir_all(tok.parent().unwrap()).unwrap();
        fs::write(&tok, "{}").unwrap();

        assert_eq!(detect_image_checkpoint(moss.path()).unwrap(), ImageModelKind::MossImage);
        let weights = try_resolve_moss_weight_paths(moss.path(), None, None, None).unwrap();
        assert_eq!(weights.transformer, tf);
        assert_eq!(weights.text_encoder, te);
        assert_eq!(weights.vae, vae);
        let resolved_tok = try_resolve_moss_tokenizer_path(None, moss.path()).unwrap();
        assert_eq!(resolved_tok, tok);

        // Multiple ambiguous text encoders fail with an explicit --text-encoder hint.
        let te2 = moss.path().join("TextEncoders/extra_te.safetensors");
        write_fake_safetensors(&te2, &["weight"]);
        let err = match try_resolve_moss_weight_paths(moss.path(), None, None, None) {
            Ok(_) => panic!("expected ambiguous text encoder error"),
            Err(err) => err,
        };
        assert!(err.contains("--text-encoder"), "{err}");
    }

    fn write_typed_safetensors(path: &Path, entries: &[(&str, &str, &[u64])]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let mut json = String::from("{");
        for (idx, (key, dtype, shape)) in entries.iter().enumerate() {
            if idx > 0 {
                json.push(',');
            }
            let shape_str = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            json.push_str(&format!(
                "\"{key}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_str}],\"data_offsets\":[0,4]}}"
            ));
        }
        json.push('}');
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(json.as_bytes());
        bytes.extend_from_slice(&[0u8; 4]);
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn admits_krea2_scaled_fp8_and_rejects_mxfp8_nvfp4_and_unknown_formats() {
        let dir = TempDir::new("krea2-fp8-manifest");

        // 1. Per-tensor scaled FP8 (scalar F32 weight_scale) -> accepted.
        let fp8_tensor = dir.path().join("krea2_turbo_fp8_scaled.safetensors");
        write_typed_safetensors(
            &fp8_tensor,
            &[
                ("blocks.0.attn.wq.weight", "F8_E4M3", &[6144, 6144]),
                ("blocks.0.attn.wq.weight_scale", "F32", &[]),
                ("txtfusion.projector.weight", "BF16", &[6144, 12]),
            ],
        );
        assert!(check_krea2_dit_weight_supported(&fp8_tensor).is_ok());
        // Non-DiT components (text_encoder, vae) must continue rejecting scaled FP8.
        let te_err = check_krea2_non_dit_weight_supported(&fp8_tensor, "text_encoder").unwrap_err();
        assert!(te_err.contains("text_encoder") && te_err.contains("fp8"), "{te_err}");

        // 2. Per-row FP8 ([N, 1] F32 weight_scale) -> accepted for DiT.
        let fp8_row = dir.path().join("krea2_raw_fp8_per_row.safetensors");
        write_typed_safetensors(
            &fp8_row,
            &[
                ("blocks.0.attn.wq.weight", "F8_E4M3", &[6144, 6144]),
                ("blocks.0.attn.wq.weight_scale", "F32", &[6144, 1]),
            ],
        );
        assert!(check_krea2_dit_weight_supported(&fp8_row).is_ok());

        // 3. 128x128 block-scaled FP8 ([ceil(N/128), ceil(K/128)] F32 weight_scale_inv) -> accepted for DiT.
        let fp8_blk = dir.path().join("krea2_turbo_fp8_block128.safetensors");
        write_typed_safetensors(
            &fp8_blk,
            &[
                ("blocks.0.attn.wq.weight", "F8_E4M3", &[6144, 6144]),
                ("blocks.0.attn.wq.weight_scale_inv", "F32", &[48, 48]),
            ],
        );
        assert!(check_krea2_dit_weight_supported(&fp8_blk).is_ok());

        // 4. MXFP8 (by filename or by U8/F8_E8M0 scale header) -> rejected.
        let mxfp8_hdr = dir.path().join("krea2_turbo_quant.safetensors");
        write_typed_safetensors(
            &mxfp8_hdr,
            &[
                ("blocks.0.attn.wq.weight", "F8_E4M3", &[6144, 6144]),
                ("blocks.0.attn.wq.weight_scale", "U8", &[6144, 192]),
            ],
        );
        let err = check_krea2_dit_weight_supported(&mxfp8_hdr).unwrap_err();
        assert!(err.contains("mxfp8"), "{err}");

        // 5. Valid NVFP4 DiT (U8 weight + F8_E4M3 blocked weight_scale + F32 weight_scale_2,
        // including padded N % 128 != 0 and __metadata__["_quantization_metadata"]) -> accepted for DiT only.
        let nvfp4_ok = dir.path().join("krea2_turbo_nvfp4.safetensors");
        {
            let qmeta = serde_json::json!({
                "format_version": "1.0",
                "layers": {
                    "blocks.0.attn.wq": {"format": "nvfp4", "full_precision_matrix_mult": true}
                }
            })
            .to_string();
            let hdr = serde_json::json!({
                "__metadata__": {"_quantization_metadata": qmeta},
                "blocks.0.attn.wq.weight": {"dtype": "U8", "shape": [65, 24], "data_offsets": [0, 4]},
                "blocks.0.attn.wq.weight_scale": {"dtype": "F8_E4M3", "shape": [128, 4], "data_offsets": [0, 4]},
                "blocks.0.attn.wq.weight_scale_2": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]},
                "txtfusion.projector.weight": {"dtype": "BF16", "shape": [6144, 12], "data_offsets": [0, 4]}
            })
            .to_string();
            let mut bytes = (hdr.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(hdr.as_bytes());
            bytes.extend_from_slice(&[0u8; 4]);
            fs::write(&nvfp4_ok, bytes).unwrap();
        }
        assert!(check_krea2_dit_weight_supported(&nvfp4_ok).is_ok());
        let nvfp4_te_err = check_krea2_non_dit_weight_supported(&nvfp4_ok, "text_encoder").unwrap_err();
        assert!(nvfp4_te_err.contains("text_encoder") && nvfp4_te_err.contains("nvfp4"), "{nvfp4_te_err}");
        let nvfp4_vae_err = check_krea2_non_dit_weight_supported(&nvfp4_ok, "vae").unwrap_err();
        assert!(nvfp4_vae_err.contains("vae") && nvfp4_vae_err.contains("nvfp4"), "{nvfp4_vae_err}");

        // 5a. NVFP4 missing weight_scale_2 or unpadded scale shape -> rejected fail-closed.
        let nvfp4_no_s2 = dir.path().join("krea2_turbo_q4_nos2.safetensors");
        write_typed_safetensors(
            &nvfp4_no_s2,
            &[
                ("blocks.0.attn.wq.weight", "U8", &[6144, 3072]),
                ("blocks.0.attn.wq.weight_scale", "F8_E4M3", &[6144, 384]),
            ],
        );
        let err = check_krea2_dit_weight_supported(&nvfp4_no_s2).unwrap_err();
        assert!(err.contains("nvfp4"), "{err}");

        let nvfp4_bad_shape = dir.path().join("krea2_turbo_q4_badshape.safetensors");
        write_typed_safetensors(
            &nvfp4_bad_shape,
            &[
                ("blocks.0.attn.wq.weight", "U8", &[65, 24]),
                ("blocks.0.attn.wq.weight_scale", "F8_E4M3", &[65, 3]),
                ("blocks.0.attn.wq.weight_scale_2", "F32", &[]),
            ],
        );
        let err = check_krea2_dit_weight_supported(&nvfp4_bad_shape).unwrap_err();
        assert!(err.contains("nvfp4"), "{err}");

        // 5b. Valid MXFP4 DiT (.weight_packed U8 + U8 per-32 weight_scale) -> accepted for DiT only.
        let mxfp4_ok = dir.path().join("krea2_turbo_mxfp4.safetensors");
        write_typed_safetensors(
            &mxfp4_ok,
            &[
                ("blocks.0.attn.wq.weight_packed", "U8", &[6144, 3072]),
                ("blocks.0.attn.wq.weight_scale", "U8", &[6144, 192]),
            ],
        );
        assert!(check_krea2_dit_weight_supported(&mxfp4_ok).is_ok());
        let mxfp4_te_err = check_krea2_non_dit_weight_supported(&mxfp4_ok, "text_encoder").unwrap_err();
        assert!(mxfp4_te_err.contains("text_encoder") && mxfp4_te_err.contains("mxfp4"), "{mxfp4_te_err}");
        let mxfp4_vae_err = check_krea2_non_dit_weight_supported(&mxfp4_ok, "vae").unwrap_err();
        assert!(mxfp4_vae_err.contains("vae") && mxfp4_vae_err.contains("mxfp4"), "{mxfp4_vae_err}");

        // 5c. FP4 missing weight_scale -> rejected fail-closed.
        let fp4_no_scale = dir.path().join("krea2_turbo_q4_noscale.safetensors");
        write_typed_safetensors(
            &fp4_no_scale,
            &[("blocks.0.attn.wq.weight", "U8", &[6144, 3072])],
        );
        let err = check_krea2_dit_weight_supported(&fp4_no_scale).unwrap_err();
        assert!(err.contains("fp4"), "{err}");

        // 5d. Unknown U8 suffix (for example MLX native .scales) -> rejected fail-closed.
        let unknown_u8 = dir.path().join("krea2_turbo_unknown_u8.safetensors");
        write_typed_safetensors(
            &unknown_u8,
            &[("blocks.0.attn.wq.scales", "U8", &[6144, 192])],
        );
        let err = check_krea2_dit_weight_supported(&unknown_u8).unwrap_err();
        assert!(err.contains("fp4"), "{err}");

        // 6. Unscaled F8_E4M3 (missing scale) -> rejected fail-closed.
        let unscaled = dir.path().join("krea2_turbo_fp8_unscaled.safetensors");
        write_typed_safetensors(
            &unscaled,
            &[("blocks.0.attn.wq.weight", "F8_E4M3", &[6144, 6144])],
        );
        let err = check_krea2_dit_weight_supported(&unscaled).unwrap_err();
        assert!(err.contains("unscaled fp8"), "{err}");

        // 7. F8_E5M2 -> rejected fail-closed.
        let e5m2 = dir.path().join("krea2_turbo_e5m2.safetensors");
        write_typed_safetensors(
            &e5m2,
            &[("blocks.0.attn.wq.weight", "F8_E5M2", &[6144, 6144])],
        );
        let err = check_krea2_dit_weight_supported(&e5m2).unwrap_err();
        assert!(err.contains("fp8_e5m2"), "{err}");

        // 8. Unsupported FP8 scale shape -> rejected fail-closed.
        let bad_shape = dir.path().join("krea2_turbo_bad_scale.safetensors");
        write_typed_safetensors(
            &bad_shape,
            &[
                ("blocks.0.attn.wq.weight", "F8_E4M3", &[6144, 6144]),
                ("blocks.0.attn.wq.weight_scale", "F32", &[6144, 192]),
            ],
        );
        let err = check_krea2_dit_weight_supported(&bad_shape).unwrap_err();
        assert!(err.contains("fp8"), "{err}");
    }

    #[test]
    fn h3_comfy_detection_whitelist_and_w4a8_rejection() {
        let dir = TempDir::new("h3-comfy-manifest");

        // 1. Comfy pruned H3 DiT with U8 .comfy_attention.config and F32 .input_scale -> detected & admitted.
        let dit_bf16 = dir.path().join("diffusion_models/minimax_h3_bf16.safetensors");
        write_typed_safetensors(
            &dit_bf16,
            &[
                ("adaln_t_table", "F32", &[1024, 8]),
                ("video_patch_proj.weight", "F32", &[5376, 96]),
                ("blocks.0.attn.qkv_proj.weight", "BF16", &[21504, 5376]),
                ("blocks.0.attn.qkv_proj.input_scale", "F32", &[]),
                ("blocks.0.attn.comfy_attention.config", "U8", &[32]),
            ],
        );
        assert!(is_h3_safetensors(&dit_bf16));
        assert_eq!(
            detect_image_checkpoint(dir.path()).unwrap(),
            ImageModelKind::MinimaxH3Image
        );
        assert_eq!(
            detect_image_checkpoint(&dit_bf16).unwrap(),
            ImageModelKind::MinimaxH3Image
        );
        assert_eq!(
            detect_image_checkpoint_with_components(dir.path(), Some(&dit_bf16), None, None)
                .unwrap(),
            ImageModelKind::MinimaxH3Image
        );
        assert!(check_h3_dit_weight_supported(&dit_bf16).is_ok());

        // 2. Comfy pruned NVFP4 H3 DiT with U8 .comfy_attention.config and F32 .input_scale -> admitted.
        let write_safetensors_with_payloads =
            |path: &Path, entries: &[(&str, &str, &[u64], &[u8])]| {
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent).unwrap();
                }
                let mut payload = Vec::new();
                let mut json = String::from("{");
                for (idx, (key, dtype, shape, data)) in entries.iter().enumerate() {
                    if idx > 0 {
                        json.push(',');
                    }
                    let start = payload.len();
                    payload.extend_from_slice(data);
                    let end = payload.len();
                    let shape_str = shape
                        .iter()
                        .map(|d| d.to_string())
                        .collect::<Vec<_>>()
                        .join(",");
                    json.push_str(&format!(
                        "\"{key}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
                    ));
                }
                json.push('}');
                let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
                bytes.extend_from_slice(json.as_bytes());
                bytes.extend_from_slice(&payload);
                fs::write(path, bytes).unwrap();
            };

        let nvfp4_q = br#"{"format":"nvfp4","full_precision_matrix_mult":true}"#;
        let dit_nvfp4 = dir.path().join("h3_nvfp4.safetensors");
        write_safetensors_with_payloads(
            &dit_nvfp4,
            &[
                ("adaln_t_table", "F32", &[1024, 8], &[0u8; 4]),
                ("video_patch_proj.weight", "F32", &[5376, 96], &[0u8; 4]),
                ("blocks.0.attn.qkv_proj.weight", "U8", &[128, 128], &[0u8; 4]),
                ("blocks.0.attn.qkv_proj.weight_scale", "F8_E4M3", &[128, 16], &[0u8; 4]),
                ("blocks.0.attn.qkv_proj.weight_scale_2", "F32", &[], &[0u8; 4]),
                (
                    "blocks.0.attn.qkv_proj.comfy_quant",
                    "U8",
                    &[nvfp4_q.len() as u64],
                    nvfp4_q,
                ),
                ("blocks.0.attn.qkv_proj.input_scale", "F32", &[], &[0u8; 4]),
                ("blocks.0.attn.comfy_attention.config", "U8", &[2], b"{}"),
            ],
        );
        assert!(check_h3_dit_weight_supported(&dit_nvfp4).is_ok());

        // 3. Comfy pruned int8_convrot H3 DiT -> admitted.
        let i8_q = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#;
        let dit_i8 = dir.path().join("h3_int8_convrot.safetensors");
        write_safetensors_with_payloads(
            &dit_i8,
            &[
                ("adaln_t_table", "F32", &[1024, 8], &[0u8; 4]),
                ("video_patch_proj.weight", "F32", &[5376, 96], &[0u8; 4]),
                ("blocks.0.attn.qkv_proj.weight", "I8", &[256, 256], &[0u8; 4]),
                ("blocks.0.attn.qkv_proj.weight_scale", "F32", &[256, 1], &[0u8; 4]),
                (
                    "blocks.0.attn.qkv_proj.comfy_quant",
                    "U8",
                    &[i8_q.len() as u64],
                    i8_q,
                ),
                ("blocks.0.attn.comfy_attention.config", "U8", &[2], b"{}"),
            ],
        );
        assert!(check_h3_dit_weight_supported(&dit_i8).is_ok());

        // 3b. I8 weight without .comfy_quant or with asym_w4a8_int8 in .comfy_quant -> rejected fail-closed.
        let dit_i8_no_meta = dir.path().join("h3_i8_unannotated.safetensors");
        write_typed_safetensors(
            &dit_i8_no_meta,
            &[
                ("adaln_t_table", "F32", &[1024, 8]),
                ("video_patch_proj.weight", "F32", &[5376, 96]),
                ("blocks.0.attn.qkv_proj.weight", "I8", &[256, 256]),
                ("blocks.0.attn.qkv_proj.weight_scale", "F32", &[256, 1]),
            ],
        );
        let err = check_h3_dit_weight_supported(&dit_i8_no_meta).unwrap_err();
        assert!(err.contains("unannotated int8"), "{err}");

        let w4a8_q = br#"{"format":"asym_w4a8_int8"}"#;
        let dit_i8_w4a8_q = dir.path().join("h3_i8_bad_comfy_quant.safetensors");
        write_safetensors_with_payloads(
            &dit_i8_w4a8_q,
            &[
                ("adaln_t_table", "F32", &[1024, 8], &[0u8; 4]),
                ("video_patch_proj.weight", "F32", &[5376, 96], &[0u8; 4]),
                ("blocks.0.attn.qkv_proj.weight", "I8", &[256, 256], &[0u8; 4]),
                ("blocks.0.attn.qkv_proj.weight_scale", "F32", &[256, 1], &[0u8; 4]),
                (
                    "blocks.0.attn.qkv_proj.comfy_quant",
                    "U8",
                    &[w4a8_q.len() as u64],
                    w4a8_q,
                ),
            ],
        );
        let err = check_h3_dit_weight_supported(&dit_i8_w4a8_q).unwrap_err();
        assert!(err.contains("asym_w4a8_int8"), "{err}");

        // 3b-ii. I8 weight with mismatched U8 .comfy_quant ("nvfp4") or non-U8 .comfy_quant -> rejected fail-closed.
        let dit_i8_nvfp4_q = dir.path().join("h3_i8_nvfp4_comfy_quant.safetensors");
        write_safetensors_with_payloads(
            &dit_i8_nvfp4_q,
            &[
                ("adaln_t_table", "F32", &[1024, 8], &[0u8; 4]),
                ("video_patch_proj.weight", "F32", &[5376, 96], &[0u8; 4]),
                ("blocks.0.attn.qkv_proj.weight", "I8", &[256, 256], &[0u8; 4]),
                ("blocks.0.attn.qkv_proj.weight_scale", "F32", &[256, 1], &[0u8; 4]),
                (
                    "blocks.0.attn.qkv_proj.comfy_quant",
                    "U8",
                    &[nvfp4_q.len() as u64],
                    nvfp4_q,
                ),
            ],
        );
        let err = check_h3_dit_weight_supported(&dit_i8_nvfp4_q).unwrap_err();
        assert!(err.contains("int8_comfy_quant_mismatch"), "{err}");

        let dit_i8_f32_q = dir.path().join("h3_i8_f32_comfy_quant.safetensors");
        write_typed_safetensors(
            &dit_i8_f32_q,
            &[
                ("adaln_t_table", "F32", &[1024, 8]),
                ("video_patch_proj.weight", "F32", &[5376, 96]),
                ("blocks.0.attn.qkv_proj.weight", "I8", &[256, 256]),
                ("blocks.0.attn.qkv_proj.weight_scale", "F32", &[256, 1]),
                ("blocks.0.attn.qkv_proj.comfy_quant", "F32", &[1]),
            ],
        );
        let err = check_h3_dit_weight_supported(&dit_i8_f32_q).unwrap_err();
        assert!(err.contains("malformed comfy_quant"), "{err}");

        // 3b-iii. convrot: true without convrot_groupsize -> rejected fail-closed.
        let i8_no_gs_q = br#"{"format":"int8_tensorwise","convrot":true}"#;
        let dit_i8_no_gs = dir.path().join("h3_i8_no_gs.safetensors");
        write_safetensors_with_payloads(
            &dit_i8_no_gs,
            &[
                ("adaln_t_table", "F32", &[1024, 8], &[0u8; 4]),
                ("video_patch_proj.weight", "F32", &[5376, 96], &[0u8; 4]),
                ("blocks.0.attn.qkv_proj.weight", "I8", &[256, 256], &[0u8; 4]),
                ("blocks.0.attn.qkv_proj.weight_scale", "F32", &[256, 1], &[0u8; 4]),
                (
                    "blocks.0.attn.qkv_proj.comfy_quant",
                    "U8",
                    &[i8_no_gs_q.len() as u64],
                    i8_no_gs_q,
                ),
            ],
        );
        let err = check_h3_dit_weight_supported(&dit_i8_no_gs).unwrap_err();
        assert!(err.contains("unknown"), "{err}");

        // 3c. .weight_packed in H3 DiT -> rejected fail-closed.
        let dit_packed = dir.path().join("h3_packed.safetensors");
        write_typed_safetensors(
            &dit_packed,
            &[
                ("adaln_t_table", "F32", &[1024, 8]),
                ("video_patch_proj.weight", "F32", &[5376, 96]),
                ("blocks.0.attn.qkv_proj.weight_packed", "U8", &[128, 128]),
                ("blocks.0.attn.qkv_proj.weight_scale", "F8_E4M3", &[128, 16]),
                ("blocks.0.attn.qkv_proj.weight_scale_2", "F32", &[]),
            ],
        );
        let err = check_h3_dit_weight_supported(&dit_packed).unwrap_err();
        assert!(err.contains("weight_packed"), "{err}");

        // 3d. Malformed / truncated safetensors header -> rejected fail-closed (never treated as supported).
        let bad_st = dir.path().join("h3_corrupt.safetensors");
        fs::write(&bad_st, b"not a valid safetensors file").unwrap();
        let err = check_h3_dit_weight_supported(&bad_st).unwrap_err();
        assert!(err.contains("malformed safetensors header"), "{err}");

        let bad_json_st = dir.path().join("h3_bad_json.safetensors");
        let bad_json = b"{not valid json";
        let mut bad_bytes = (bad_json.len() as u64).to_le_bytes().to_vec();
        bad_bytes.extend_from_slice(bad_json);
        bad_bytes.extend_from_slice(&[0u8; 4]);
        fs::write(&bad_json_st, bad_bytes).unwrap();
        let err = check_h3_dit_weight_supported(&bad_json_st).unwrap_err();
        assert!(err.contains("malformed safetensors header"), "{err}");

        // 4. H3 TE with AWQ NVFP4 (.pre_quant_scale) and plain int8_tensorwise embed_tokens (physical U8 .comfy_quant) -> admitted.
        let te_nvfp4 = dir.path().join("qwen3_vl_nvfp4.safetensors");
        {
            let embed_cq = br#"{"format":"int8_tensorwise"}"#;
            let qmeta = serde_json::json!({
                "format_version": "1.0",
                "layers": {
                    "model.language_model.embed_tokens": {"format": "int8_tensorwise"},
                    "model.language_model.layers.0.self_attn.q_proj": {"format": "nvfp4"}
                }
            })
            .to_string();
            let hdr = serde_json::json!({
                "__metadata__": {"_quantization_metadata": qmeta},
                "model.language_model.embed_tokens.weight": {"dtype": "I8", "shape": [1024, 256], "data_offsets": [0, 4]},
                "model.language_model.embed_tokens.weight_scale": {"dtype": "F32", "shape": [1024, 1], "data_offsets": [0, 4]},
                "model.language_model.embed_tokens.comfy_quant": {"dtype": "U8", "shape": [embed_cq.len()], "data_offsets": [4, 4 + embed_cq.len()]},
                "model.language_model.layers.0.self_attn.q_proj.weight": {"dtype": "U8", "shape": [128, 128], "data_offsets": [0, 4]},
                "model.language_model.layers.0.self_attn.q_proj.weight_scale": {"dtype": "F8_E4M3", "shape": [128, 16], "data_offsets": [0, 4]},
                "model.language_model.layers.0.self_attn.q_proj.weight_scale_2": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]},
                "model.language_model.layers.0.self_attn.q_proj.pre_quant_scale": {"dtype": "BF16", "shape": [256], "data_offsets": [0, 4]}
            })
            .to_string();
            let mut bytes = (hdr.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(hdr.as_bytes());
            bytes.extend_from_slice(&[0u8; 4]);
            bytes.extend_from_slice(embed_cq);
            fs::write(&te_nvfp4, bytes).unwrap();
        }
        assert!(check_h3_text_encoder_weight_supported(&te_nvfp4).is_ok());

        // 4b. H3 TE with I8 embed_tokens annotated ONLY in _quantization_metadata (no physical U8 .comfy_quant) -> rejected fail-closed.
        let te_meta_only = dir.path().join("qwen3_vl_meta_only.safetensors");
        {
            let qmeta = serde_json::json!({
                "format_version": "1.0",
                "layers": {
                    "model.language_model.embed_tokens": {"format": "int8_tensorwise"}
                }
            })
            .to_string();
            let hdr = serde_json::json!({
                "__metadata__": {"_quantization_metadata": qmeta},
                "model.language_model.embed_tokens.weight": {"dtype": "I8", "shape": [1024, 256], "data_offsets": [0, 4]},
                "model.language_model.embed_tokens.weight_scale": {"dtype": "F32", "shape": [1024, 1], "data_offsets": [0, 4]}
            })
            .to_string();
            let mut bytes = (hdr.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(hdr.as_bytes());
            bytes.extend_from_slice(&[0u8; 4]);
            fs::write(&te_meta_only, bytes).unwrap();
        }
        let err = check_h3_text_encoder_weight_supported(&te_meta_only).unwrap_err();
        assert!(err.contains("unannotated int8"), "{err}");

        // 5. w4a8 / asym_w4a8_int8 rejected fail-closed with guidance to use int8_convrot or nvfp4.
        for suffix in ["weight_codebook", "weight_s_channel", "weight_s_rel"] {
            let w4a8_file = dir.path().join(format!("h3_custom_{suffix}.safetensors"));
            write_typed_safetensors(
                &w4a8_file,
                &[
                    ("adaln_t_table", "F32", &[1024, 8]),
                    ("video_patch_proj.weight", "F32", &[5376, 96]),
                    ("blocks.0.attn.qkv_proj.weight", "I8", &[256, 128]),
                    (&format!("blocks.0.attn.qkv_proj.{suffix}"), "F32", &[256]),
                ],
            );
            let err = check_h3_dit_weight_supported(&w4a8_file).unwrap_err();
            assert!(
                err.contains("asym_w4a8_int8")
                    && err.contains("int8_convrot")
                    && err.contains("nvfp4"),
                "{err}"
            );
        }
    }
}
