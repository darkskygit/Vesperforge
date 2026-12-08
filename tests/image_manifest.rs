//! Integration tests for three-family image checkpoint detection and Anima path resolution.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use vesperforge::image_manifest::{
    ImageModelKind, detect_image_checkpoint, detect_image_checkpoint_with_components,
    resolve_anima_paths,
};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir();
        loop {
            let id = NEXT_ID.fetch_add(1, Relaxed);
            let path = root.join(format!(
                "vf-manifest-it-{tag}-{}-{id}",
                std::process::id()
            ));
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

fn create_anima_diffusers(root: &Path) {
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
fn detects_moss_h3_and_anima_diffusers() {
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

    let moss_flat = TempDir::new("moss-flat");
    let flat_weight = moss_flat.path().join("moss_image_dev.safetensors");
    fs::write(&flat_weight, b"stub").unwrap();
    assert_eq!(
        detect_image_checkpoint(moss_flat.path()).unwrap(),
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
    create_anima_diffusers(anima.path());
    assert_eq!(
        detect_image_checkpoint(anima.path()).unwrap(),
        ImageModelKind::Anima
    );
    let resolved = resolve_anima_paths(anima.path(), None, None, None, None, None).unwrap();
    assert!(resolved.is_diffusers_layout);
    assert_eq!(
        resolved.text_conditioner,
        Some(anima.path().join("text_conditioner"))
    );
    assert_eq!(
        resolved.qwen_tokenizer,
        anima.path().join("tokenizer/tokenizer.json")
    );
    assert_eq!(
        resolved.t5_tokenizer,
        anima.path().join("t5_tokenizer/tokenizer.json")
    );

    // Real Diffusers Anima transformer/config.json uses CosmosTransformer3DModel
    // without "Anima" or "llm_adapter", and explicit 3-directory overrides must
    // still resolve to Anima rather than falling through to H3's generic rule.
    fs::write(
        anima.path().join("transformer/config.json"),
        r#"{"_class_name":"CosmosTransformer3DModel","num_layers":28}"#,
    )
    .unwrap();
    let tf_dir = anima.path().join("transformer");
    let te_dir = anima.path().join("text_encoder");
    let vae_dir = anima.path().join("vae");
    assert_eq!(
        detect_image_checkpoint_with_components(
            anima.path(),
            Some(&tf_dir),
            Some(&te_dir),
            Some(&vae_dir),
        )
        .unwrap(),
        ImageModelKind::Anima
    );
    let cosmos_only = TempDir::new("anima-cosmos-config");
    fs::create_dir_all(cosmos_only.path().join("transformer")).unwrap();
    fs::write(
        cosmos_only.path().join("transformer/config.json"),
        r#"{"_class_name":"CosmosTransformer3DModel"}"#,
    )
    .unwrap();
    assert_eq!(
        detect_image_checkpoint(cosmos_only.path()).unwrap(),
        ImageModelKind::Anima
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
    let paths = resolve_anima_paths(split.path(), None, None, None, None, None).unwrap();
    assert!(!paths.is_diffusers_layout);
    assert_eq!(paths.text_conditioner, None);
    assert_eq!(paths.transformer, tf_path);
    assert_eq!(paths.text_encoder, te_path);
    assert_eq!(paths.vae, vae_path);

    let turbo = TempDir::new("anima-turbo-explicit");
    let turbo_tf = turbo.path().join("anima-turbo-v1.2b.safetensors");
    let turbo_te = turbo.path().join("qwen_3_06b_base.safetensors");
    let turbo_vae = turbo.path().join("qwen_image_vae.safetensors");
    let qwen_tok = turbo.path().join("qwen_tok.json");
    let t5_tok = turbo.path().join("t5_tok.json");
    write_fake_safetensors(
        &turbo_tf,
        &[
            "model.diffusion_model.blocks.0.self_attn.q_proj.weight",
            "model.diffusion_model.llm_adapter.norm.weight",
        ],
    );
    write_fake_safetensors(&turbo_te, &["model.norm.weight"]);
    write_fake_safetensors(&turbo_vae, &["decoder.upsamples.0.weight"]);
    fs::write(&qwen_tok, "{}").unwrap();
    fs::write(&t5_tok, "{}").unwrap();

    assert_eq!(
        detect_image_checkpoint(&turbo_tf).unwrap(),
        ImageModelKind::Anima
    );
    let explicit = resolve_anima_paths(
        Path::new("/unused/root"),
        Some(&turbo_tf),
        Some(&turbo_te),
        Some(&turbo_vae),
        Some(&qwen_tok),
        Some(&t5_tok),
    )
    .unwrap();
    assert!(!explicit.is_diffusers_layout);
    assert_eq!(explicit.transformer, turbo_tf);
    assert_eq!(explicit.text_conditioner, None);
    assert_eq!(explicit.t5_tokenizer, t5_tok);
}

#[test]
fn fails_closed_on_missing_unknown_incomplete_and_spiece_model() {
    assert!(detect_image_checkpoint(Path::new("/nonexistent/checkpoint/dir")).is_err());

    let unknown = TempDir::new("unknown");
    fs::write(unknown.path().join("README.md"), "empty").unwrap();
    assert!(detect_image_checkpoint(unknown.path()).is_err());

    let incomplete = TempDir::new("incomplete");
    create_anima_diffusers(incomplete.path());
    fs::remove_dir_all(incomplete.path().join("text_conditioner")).unwrap();
    assert!(resolve_anima_paths(incomplete.path(), None, None, None, None, None).is_err());

    let spiece = TempDir::new("spiece");
    create_anima_diffusers(spiece.path());
    fs::remove_file(spiece.path().join("t5_tokenizer/tokenizer.json")).unwrap();
    let bare_spiece = spiece.path().join("t5_tokenizer/spiece.model");
    fs::write(&bare_spiece, b"sentencepiece").unwrap();
    let dir_err = resolve_anima_paths(spiece.path(), None, None, None, None, None).unwrap_err();
    assert!(dir_err.contains("t5_tokenizer/tokenizer.json"), "{dir_err}");

    let arg_err = resolve_anima_paths(
        spiece.path(),
        None,
        None,
        None,
        None,
        Some(&bare_spiece),
    )
    .unwrap_err();
    assert!(arg_err.contains("t5_tokenizer/tokenizer.json"), "{arg_err}");
}
