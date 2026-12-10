//! Image checkpoint family detection and Anima / Krea 2 component path resolution.

use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::Read;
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

fn read_safetensors_header(path: &Path) -> Option<String> {
    if path.extension() != Some(OsStr::new("safetensors")) {
        return None;
    }
    let mut file = File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() < 10 {
        return None;
    }
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf).ok()?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len < 2 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return None;
    }
    if meta.len() < 8u64.saturating_add(header_len) {
        return None;
    }
    let mut buf = vec![0u8; header_len as usize];
    file.read_exact(&mut buf).ok()?;
    String::from_utf8(buf).ok()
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

fn unsupported_krea2_quant_in_file(path: &Path) -> Option<&'static str> {
    if let Some(name) = file_name_lower(path) {
        if name.contains("mxfp8") {
            return Some("mxfp8");
        }
        if name.contains("nvfp4") {
            return Some("nvfp4");
        }
        if name.contains("fp8") {
            return Some("fp8");
        }
    }
    let header = read_safetensors_header(path)?;
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&header) {
        for (key, meta) in map {
            if key == "__metadata__" {
                continue;
            }
            let Some(dtype) = meta.get("dtype").and_then(Value::as_str) else {
                continue;
            };
            match dtype.to_ascii_uppercase().as_str() {
                "F8_E4M3" | "F8_E5M2" | "F8_E8M0" => return Some("fp8"),
                "F4_E2M1" => return Some("nvfp4"),
                _ => {}
            }
        }
    }
    None
}

fn check_krea2_weight_supported(path: &Path) -> Result<(), String> {
    if path.is_file() {
        if let Some(quant) = unsupported_krea2_quant_in_file(path) {
            return Err(format!(
                "Unsupported Krea 2 {quant} weights in {}: use bf16 or int8_convrot",
                path.display()
            ));
        }
        return Ok(());
    }
    if path.is_dir() {
        for entry in sorted_dir_entries(path) {
            if entry.is_file() && entry.extension() == Some(OsStr::new("safetensors")) {
                if let Some(quant) = unsupported_krea2_quant_in_file(&entry) {
                    return Err(format!(
                        "Unsupported Krea 2 {quant} weights in {}: use bf16 or int8_convrot",
                        entry.display()
                    ));
                }
            }
        }
    }
    Ok(())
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
            if !parent.as_os_str().is_empty() {
                push(parent.to_path_buf());
                if parent.file_name() == Some(OsStr::new("diffusion_models")) {
                    if let Some(grand) = parent.parent() {
                        push(grand.to_path_buf());
                        if grand.file_name() == Some(OsStr::new("split_files")) {
                            if let Some(great) = grand.parent() {
                                push(great.to_path_buf());
                            }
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

        for (label, path) in [
            ("transformer", &tf_path),
            ("text_encoder", &te_path),
            ("vae", &vae_path),
        ] {
            if !path.is_dir() && !path.is_file() {
                return Err(format!(
                    "Missing Krea 2 {label} component at {}",
                    path.display()
                ));
            }
            check_krea2_weight_supported(path)?;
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
    check_krea2_weight_supported(&tf_path)?;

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
    check_krea2_weight_supported(&te_path)?;

    let vae_path = match vae {
        Some(path) => {
            if !path.is_file() && !path.is_dir() {
                return Err(format!("Missing Krea 2 VAE path: {}", path.display()));
            }
            path.to_path_buf()
        }
        None => find_krea2_vae(&search_roots)?,
    };
    check_krea2_weight_supported(&vae_path)?;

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
}
