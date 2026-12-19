//! Integration tests for four-family image checkpoint detection and Anima / Krea 2 path resolution.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use vesperforge::image_manifest::{
    ImageModelKind, Krea2Layout, Krea2Variant, detect_image_checkpoint,
    detect_image_checkpoint_with_components, resolve_anima_paths, resolve_krea2_paths,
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

fn write_fake_safetensors_with_dtype(path: &Path, keys: &[&str], dtype: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let mut json = String::from("{");
    for (idx, key) in keys.iter().enumerate() {
        if idx > 0 {
            json.push(',');
        }
        json.push_str(&format!(
            "\"{key}\":{{\"dtype\":\"{dtype}\",\"shape\":[1],\"data_offsets\":[0,2]}}"
        ));
    }
    json.push('}');
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(json.as_bytes());
    bytes.extend_from_slice(&[0u8; 2]);
    fs::write(path, bytes).unwrap();
}

fn write_fake_safetensors(path: &Path, keys: &[&str]) {
    write_fake_safetensors_with_dtype(path, keys, "BF16");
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

#[test]
fn detects_and_resolves_krea2_diffusers_layouts() {
    let raw = TempDir::new("krea2-diffusers-raw");
    for dir in ["transformer", "text_encoder", "vae", "tokenizer"] {
        fs::create_dir_all(raw.path().join(dir)).unwrap();
    }
    fs::write(
        raw.path().join("model_index.json"),
        r#"{"_class_name":"Krea2Pipeline","is_distilled":false}"#,
    )
    .unwrap();
    fs::write(raw.path().join("tokenizer/tokenizer.json"), "{}").unwrap();

    assert_eq!(
        detect_image_checkpoint(raw.path()).unwrap(),
        ImageModelKind::Krea2
    );
    let tf_dir = raw.path().join("transformer");
    let te_dir = raw.path().join("text_encoder");
    let vae_dir = raw.path().join("vae");
    assert_eq!(
        detect_image_checkpoint_with_components(
            raw.path(),
            Some(&tf_dir),
            Some(&te_dir),
            Some(&vae_dir),
        )
        .unwrap(),
        ImageModelKind::Krea2
    );
    let resolved = resolve_krea2_paths(raw.path(), None, None, None, None, None).unwrap();
    assert_eq!(resolved.layout, Krea2Layout::Diffusers);
    assert_eq!(resolved.variant, Krea2Variant::Raw);
    assert_eq!(resolved.transformer, tf_dir);
    assert_eq!(resolved.text_encoder, te_dir);
    assert_eq!(resolved.vae, vae_dir);
    assert_eq!(
        resolved.tokenizer,
        raw.path().join("tokenizer/tokenizer.json")
    );

    // Detection also works via transformer/config.json containing txtfusion/Krea2.
    let cfg_only = TempDir::new("krea2-diffusers-cfg-turbo");
    for dir in ["transformer", "text_encoder", "vae", "tokenizer"] {
        fs::create_dir_all(cfg_only.path().join(dir)).unwrap();
    }
    fs::write(
        cfg_only.path().join("transformer/config.json"),
        r#"{"_class_name":"Krea2Transformer2DModel","txtfusion_layers":2}"#,
    )
    .unwrap();
    fs::write(cfg_only.path().join("tokenizer/tokenizer.json"), "{}").unwrap();
    assert_eq!(
        detect_image_checkpoint(cfg_only.path()).unwrap(),
        ImageModelKind::Krea2
    );
    let turbo = resolve_krea2_paths(
        cfg_only.path(),
        None,
        None,
        None,
        None,
        Some(Krea2Variant::Turbo),
    )
    .unwrap();
    assert_eq!(turbo.layout, Krea2Layout::Diffusers);
    assert_eq!(turbo.variant, Krea2Variant::Turbo);

    // Explicit --transformer <diffusers/transformer> resolves sibling Diffusers components
    // even when --model is omitted (missing path or an unrelated model directory).
    let missing_root = raw.path().join("does-not-exist");
    let unrelated_root = TempDir::new("unrelated-moss-root");
    fs::create_dir_all(unrelated_root.path().join("DiffusionModels")).unwrap();
    for fallback_root in [missing_root.as_path(), unrelated_root.path()] {
        let from_tf = resolve_krea2_paths(
            fallback_root,
            Some(&cfg_only.path().join("transformer")),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(from_tf.layout, Krea2Layout::Diffusers);
        assert_eq!(from_tf.variant, Krea2Variant::Turbo);
        assert_eq!(from_tf.transformer, cfg_only.path().join("transformer"));
        assert_eq!(from_tf.text_encoder, cfg_only.path().join("text_encoder"));
        assert_eq!(from_tf.vae, cfg_only.path().join("vae"));
        assert_eq!(
            from_tf.tokenizer,
            cfg_only.path().join("tokenizer/tokenizer.json")
        );
    }
}

#[test]
fn detects_and_resolves_krea2_single_file_and_split_dirs() {
    // Comfy-Org single-file / flat root layout with vae/qwen_image_vae.safetensors
    // and external tokenizer passed via --tokenizer.
    let single = TempDir::new("krea2-comfy-single");
    let tf_turbo = single.path().join("krea2_turbo_bf16.safetensors");
    let te_bf16 = single.path().join("qwen3vl_4b_bf16.safetensors");
    let vae_file = single.path().join("vae/qwen_image_vae.safetensors");
    let tok_dir = TempDir::new("krea2-ext-tok");
    let ext_tok = tok_dir.path().join("tokenizer.json");
    write_fake_safetensors(
        &tf_turbo,
        &[
            "txtfusion.layerwise_blocks.0.attn.wq.weight",
            "tproj.1.weight",
        ],
    );
    write_fake_safetensors(&te_bf16, &["model.language_model.embed_tokens.weight"]);
    write_fake_safetensors(&vae_file, &["decoder.upsamples.0.weight"]);
    fs::write(&ext_tok, "{}").unwrap();

    assert_eq!(
        detect_image_checkpoint(&tf_turbo).unwrap(),
        ImageModelKind::Krea2
    );
    assert_eq!(
        detect_image_checkpoint(single.path()).unwrap(),
        ImageModelKind::Krea2
    );
    let resolved_single = resolve_krea2_paths(
        &tf_turbo,
        None,
        None,
        None,
        Some(&ext_tok),
        None,
    )
    .unwrap();
    assert_eq!(resolved_single.layout, Krea2Layout::SingleFile);
    assert_eq!(resolved_single.variant, Krea2Variant::Turbo);
    assert_eq!(resolved_single.transformer, tf_turbo);
    assert_eq!(resolved_single.text_encoder, te_bf16);
    assert_eq!(resolved_single.vae, vae_file);
    assert_eq!(resolved_single.tokenizer, ext_tok);

    // Split-files layout with int8_convrot weights and text_encoders/tokenizer.json.
    let split = TempDir::new("krea2-split-int8");
    let split_tf = split
        .path()
        .join("split_files/diffusion_models/krea2_raw_int8_convrot.safetensors");
    let split_te = split
        .path()
        .join("split_files/text_encoders/qwen3vl_4b_int8_convrot.safetensors");
    let split_vae = split
        .path()
        .join("split_files/vae/qwen_image_vae.safetensors");
    let split_tok = split
        .path()
        .join("split_files/text_encoders/tokenizer.json");
    write_fake_safetensors(&split_tf, &["tproj.1.weight", "blocks.0.attn.wq.weight"]);
    write_fake_safetensors(&split_te, &["model.language_model.embed_tokens.weight"]);
    write_fake_safetensors(&split_vae, &["decoder.upsamples.0.weight"]);
    fs::write(&split_tok, "{}").unwrap();

    assert_eq!(
        detect_image_checkpoint(split.path()).unwrap(),
        ImageModelKind::Krea2
    );
    let resolved_split =
        resolve_krea2_paths(split.path(), None, None, None, None, None).unwrap();
    assert_eq!(resolved_split.layout, Krea2Layout::SingleFile);
    assert_eq!(resolved_split.variant, Krea2Variant::Raw);
    assert_eq!(resolved_split.transformer, split_tf);
    assert_eq!(resolved_split.text_encoder, split_te);
    assert_eq!(resolved_split.vae, split_vae);
    assert_eq!(resolved_split.tokenizer, split_tok);

    // Explicit --transformer <split_files/diffusion_models/*.safetensors> resolves sibling
    // components via krea2_search_roots even when --model is missing or unrelated.
    let missing_root = split.path().join("does-not-exist");
    let unrelated_root = TempDir::new("krea2-unrelated-single-root");
    fs::create_dir_all(unrelated_root.path().join("DiffusionModels")).unwrap();
    for fallback_root in [missing_root.as_path(), unrelated_root.path()] {
        let from_tf = resolve_krea2_paths(
            fallback_root,
            Some(&split_tf),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(from_tf.layout, Krea2Layout::SingleFile);
        assert_eq!(from_tf.variant, Krea2Variant::Raw);
        assert_eq!(from_tf.transformer, split_tf);
        assert_eq!(from_tf.text_encoder, split_te);
        assert_eq!(from_tf.vae, split_vae);
        assert_eq!(from_tf.tokenizer, split_tok);
    }

    // Directory-only --model must prefer its own checkpoint over a sibling checkpoint in
    // its parent directory (for example, models/turbo/ inside models/ containing Raw weights).
    let nested = TempDir::new("krea2-nested-parent-child");
    let parent_raw = nested.path().join("krea2_raw_bf16.safetensors");
    let child_dir = nested.path().join("turbo");
    let child_turbo = child_dir.join("krea2_turbo_bf16.safetensors");
    let shared_te = nested.path().join("text_encoders/qwen3vl_4b_bf16.safetensors");
    let shared_vae = nested.path().join("vae/qwen_image_vae.safetensors");
    let shared_tok = nested.path().join("tokenizer/tokenizer.json");
    write_fake_safetensors(
        &parent_raw,
        &["txtfusion.layerwise_blocks.0.attn.wq.weight", "blocks.0.attn.wq.weight"],
    );
    write_fake_safetensors(
        &child_turbo,
        &["txtfusion.layerwise_blocks.0.attn.wq.weight", "blocks.0.attn.wq.weight"],
    );
    write_fake_safetensors(&shared_te, &["model.language_model.embed_tokens.weight"]);
    write_fake_safetensors(&shared_vae, &["decoder.upsamples.0.weight"]);
    fs::create_dir_all(shared_tok.parent().unwrap()).unwrap();
    fs::write(&shared_tok, "{}").unwrap();
    for explicit_variant in [None, Some(Krea2Variant::Turbo)] {
        let resolved_child = resolve_krea2_paths(
            &child_dir,
            None,
            None,
            None,
            None,
            explicit_variant,
        )
        .unwrap();
        assert_eq!(resolved_child.transformer, child_turbo);
        assert_eq!(resolved_child.variant, Krea2Variant::Turbo);
        assert_eq!(resolved_child.text_encoder, shared_te);
        assert_eq!(resolved_child.vae, shared_vae);
        assert_eq!(resolved_child.tokenizer, shared_tok);
    }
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
fn krea2_admits_scaled_fp8_dit_only_and_fails_closed_on_unsupported_quants() {
    // 1. Valid scaled FP8 DiT (per-tensor, per-row, block-128) is admitted with BF16 TE/VAE.
    for (tag, scale_key, scale_shape) in [
        ("scalar", "blocks.0.attn.wq.weight_scale", &[][..]),
        ("per-row", "blocks.0.attn.wq.weight_scale", &[6144, 1][..]),
        ("block128", "blocks.0.attn.wq.weight_scale_inv", &[48, 48][..]),
    ] {
        let dir = TempDir::new(&format!("krea2-fp8-ok-{tag}"));
        let tf = dir.path().join(format!("krea2_turbo_fp8_{tag}.safetensors"));
        let te = dir.path().join("text_encoders/qwen3vl_4b_bf16.safetensors");
        let vae = dir.path().join("vae/qwen_image_vae.safetensors");
        let tok = dir.path().join("tokenizer/tokenizer.json");
        write_typed_safetensors(
            &tf,
            &[
                ("txtfusion.layerwise_blocks.0.attn.wq.weight", "BF16", &[6144, 6144]),
                ("blocks.0.attn.wq.weight", "F8_E4M3", &[6144, 6144]),
                (scale_key, "F32", scale_shape),
            ],
        );
        write_fake_safetensors(&te, &["model.language_model.embed_tokens.weight"]);
        write_fake_safetensors(&vae, &["decoder.upsamples.0.weight"]);
        fs::create_dir_all(tok.parent().unwrap()).unwrap();
        fs::write(&tok, "{}").unwrap();

        assert_eq!(detect_image_checkpoint(&tf).unwrap(), ImageModelKind::Krea2);
        let resolved = resolve_krea2_paths(dir.path(), None, None, None, None, None).unwrap();
        assert_eq!(resolved.transformer, tf);
        assert_eq!(resolved.text_encoder, te);
        assert_eq!(resolved.vae, vae);
    }

    // 2. Reject unscaled F8_E4M3 DiT (missing .weight_scale / .weight_scale_inv).
    {
        let dir = TempDir::new("krea2-fp8-unscaled");
        let tf = dir.path().join("krea2_raw_model.safetensors");
        let te = dir.path().join("text_encoders/qwen3vl_4b_bf16.safetensors");
        let vae = dir.path().join("vae/qwen_image_vae.safetensors");
        let tok = dir.path().join("tokenizer/tokenizer.json");
        write_typed_safetensors(
            &tf,
            &[
                ("txtfusion.layerwise_blocks.0.attn.wq.weight", "BF16", &[6144, 6144]),
                ("blocks.0.attn.wq.weight", "F8_E4M3", &[6144, 6144]),
            ],
        );
        write_fake_safetensors(&te, &["model.language_model.embed_tokens.weight"]);
        write_fake_safetensors(&vae, &["decoder.upsamples.0.weight"]);
        fs::create_dir_all(tok.parent().unwrap()).unwrap();
        fs::write(&tok, "{}").unwrap();

        let err = resolve_krea2_paths(dir.path(), None, None, None, None, None).unwrap_err();
        assert!(err.contains("unscaled fp8"), "{err}");
    }

    // 3. Reject F8_E5M2 DiT.
    {
        let dir = TempDir::new("krea2-e5m2");
        let tf = dir.path().join("krea2_turbo_e5m2.safetensors");
        write_typed_safetensors(
            &tf,
            &[
                ("tproj.1.weight", "BF16", &[6144, 6144]),
                ("blocks.0.attn.wq.weight", "F8_E5M2", &[6144, 6144]),
            ],
        );
        let err = resolve_krea2_paths(&tf, None, None, None, None, None).unwrap_err();
        assert!(err.contains("fp8_e5m2"), "{err}");
    }

    // 4. Reject mxfp8 by filename and header, admit valid MXFP4 and NVFP4 DiT,
    // and independently reject missing scale_2, invalid scale shape, unknown U8 suffixes,
    // and FP4 on text_encoder or vae.
    {
        let dir = TempDir::new("krea2-mxfp8");
        let tf = dir.path().join("krea2_turbo_mxfp8.safetensors");
        write_fake_safetensors(&tf, &["tproj.1.weight"]);
        let err = resolve_krea2_paths(&tf, None, None, None, None, None).unwrap_err();
        assert!(
            err.contains("mxfp8") && err.contains("bf16") && err.contains("int8_convrot"),
            "{err}"
        );
    }

    // 4a. Valid MXFP4 DiT accepted.
    {
        let dir = TempDir::new("krea2-mxfp4-ok");
        let tf = dir.path().join("krea2_turbo_mxfp4.safetensors");
        let te = dir.path().join("text_encoders/qwen3vl_4b_bf16.safetensors");
        let vae = dir.path().join("vae/qwen_image_vae.safetensors");
        let tok = dir.path().join("tokenizer/tokenizer.json");
        write_typed_safetensors(
            &tf,
            &[
                ("txtfusion.layerwise_blocks.0.attn.wq.weight", "BF16", &[6144, 6144]),
                ("blocks.0.attn.wq.weight", "U8", &[6144, 3072]),
                ("blocks.0.attn.wq.weight_scale", "U8", &[6144, 192]),
            ],
        );
        write_fake_safetensors(&te, &["model.language_model.embed_tokens.weight"]);
        write_fake_safetensors(&vae, &["decoder.upsamples.0.weight"]);
        fs::create_dir_all(tok.parent().unwrap()).unwrap();
        fs::write(&tok, "{}").unwrap();
        let resolved = resolve_krea2_paths(dir.path(), None, None, None, None, None).unwrap();
        assert_eq!(resolved.transformer, tf);
    }

    // 4b. Valid NVFP4 DiT accepted (including blocked scale shape for N % 128 != 0 and K/16 % 4 != 0).
    {
        let dir = TempDir::new("krea2-nvfp4-ok");
        let tf = dir.path().join("krea2_turbo_nvfp4.safetensors");
        let te = dir.path().join("text_encoders/qwen3vl_4b_bf16.safetensors");
        let vae = dir.path().join("vae/qwen_image_vae.safetensors");
        let tok = dir.path().join("tokenizer/tokenizer.json");
        write_typed_safetensors(
            &tf,
            &[
                ("tproj.1.weight", "BF16", &[6144, 6144]),
                ("blocks.0.attn.wq.weight", "U8", &[6144, 3072]),
                ("blocks.0.attn.wq.weight_scale", "F8_E4M3", &[6144, 384]),
                ("blocks.0.attn.wq.weight_scale_2", "F32", &[]),
                ("blocks.0.attn.gate.weight", "U8", &[65, 24]),
                ("blocks.0.attn.gate.weight_scale", "F8_E4M3", &[128, 4]),
                ("blocks.0.attn.gate.weight_scale_2", "F32", &[1]),
            ],
        );
        write_fake_safetensors(&te, &["model.language_model.embed_tokens.weight"]);
        write_fake_safetensors(&vae, &["decoder.upsamples.0.weight"]);
        fs::create_dir_all(tok.parent().unwrap()).unwrap();
        fs::write(&tok, "{}").unwrap();
        let resolved = resolve_krea2_paths(dir.path(), None, None, None, None, None).unwrap();
        assert_eq!(resolved.transformer, tf);
    }

    // 4b2. Reject NVFP4 DiT missing weight_scale_2 or with unpadded scale shape.
    {
        let dir = TempDir::new("krea2-nvfp4-missing-s2");
        let tf = dir.path().join("krea2_turbo_q4.safetensors");
        write_typed_safetensors(
            &tf,
            &[
                ("tproj.1.weight", "BF16", &[6144, 6144]),
                ("blocks.0.attn.wq.weight", "U8", &[6144, 3072]),
                ("blocks.0.attn.wq.weight_scale", "F8_E4M3", &[6144, 384]),
            ],
        );
        let err = resolve_krea2_paths(&tf, None, None, None, None, None).unwrap_err();
        assert!(err.contains("nvfp4"), "{err}");
    }
    {
        let dir = TempDir::new("krea2-nvfp4-unpadded-scale");
        let tf = dir.path().join("krea2_turbo_q4.safetensors");
        write_typed_safetensors(
            &tf,
            &[
                ("tproj.1.weight", "BF16", &[6144, 6144]),
                ("blocks.0.attn.gate.weight", "U8", &[65, 24]),
                ("blocks.0.attn.gate.weight_scale", "F8_E4M3", &[65, 3]),
                ("blocks.0.attn.gate.weight_scale_2", "F32", &[]),
            ],
        );
        let err = resolve_krea2_paths(&tf, None, None, None, None, None).unwrap_err();
        assert!(err.contains("nvfp4"), "{err}");
    }

    // 4b3. _quantization_metadata: accept full_precision_matrix_mult=false and reject convrot=true for nvfp4.
    {
        let write_with_qmeta = |path: &Path, qmeta_json: &str| {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            let escaped = serde_json::to_string(qmeta_json).unwrap();
            let header = format!(
                "{{\"__metadata__\":{{\"_quantization_metadata\":{escaped}}},\
                  \"tproj.1.weight\":{{\"dtype\":\"BF16\",\"shape\":[6144,6144],\"data_offsets\":[0,4]}},\
                  \"blocks.0.attn.wq.weight\":{{\"dtype\":\"U8\",\"shape\":[6144,3072],\"data_offsets\":[0,4]}},\
                  \"blocks.0.attn.wq.weight_scale\":{{\"dtype\":\"F8_E4M3\",\"shape\":[6144,384],\"data_offsets\":[0,4]}},\
                  \"blocks.0.attn.wq.weight_scale_2\":{{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[0,4]}}}}"
            );
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(header.as_bytes());
            bytes.extend_from_slice(&[0u8; 4]);
            fs::write(path, bytes).unwrap();
        };
        let dir_ok = TempDir::new("krea2-nvfp4-qmeta-fp-false");
        let tf_ok = dir_ok.path().join("krea2_turbo_nvfp4.safetensors");
        let te_ok = dir_ok.path().join("text_encoders/qwen3vl_4b_bf16.safetensors");
        let vae_ok = dir_ok.path().join("vae/qwen_image_vae.safetensors");
        let tok_ok = dir_ok.path().join("tokenizer/tokenizer.json");
        write_with_qmeta(
            &tf_ok,
            r#"{"layers":{"blocks.0.attn.wq":{"format":"nvfp4","full_precision_matrix_mult":false}}}"#,
        );
        write_fake_safetensors(&te_ok, &["model.language_model.embed_tokens.weight"]);
        write_fake_safetensors(&vae_ok, &["decoder.upsamples.0.weight"]);
        fs::create_dir_all(tok_ok.parent().unwrap()).unwrap();
        fs::write(&tok_ok, "{}").unwrap();
        assert_eq!(
            resolve_krea2_paths(dir_ok.path(), None, None, None, None, None)
                .unwrap()
                .transformer,
            tf_ok
        );

        let dir_bad = TempDir::new("krea2-nvfp4-qmeta-convrot");
        let tf_bad = dir_bad.path().join("krea2_turbo_nvfp4.safetensors");
        write_with_qmeta(
            &tf_bad,
            r#"{"layers":{"blocks.0.attn.wq":{"format":"nvfp4","convrot":true}}}"#,
        );
        let err = resolve_krea2_paths(&tf_bad, None, None, None, None, None).unwrap_err();
        assert!(err.contains("nvfp4"), "{err}");
    }

    // 4c. Reject FP4 DiT missing weight_scale.
    {
        let dir = TempDir::new("krea2-fp4-no-scale");
        let tf = dir.path().join("krea2_turbo_q4.safetensors");
        write_typed_safetensors(
            &tf,
            &[
                ("tproj.1.weight", "BF16", &[6144, 6144]),
                ("blocks.0.attn.wq.weight", "U8", &[6144, 3072]),
            ],
        );
        let err = resolve_krea2_paths(&tf, None, None, None, None, None).unwrap_err();
        assert!(err.contains("fp4"), "{err}");
    }

    // 4d. Reject unknown U8 suffix (for example MLX .scales).
    {
        let dir = TempDir::new("krea2-unknown-u8-suffix");
        let tf = dir.path().join("krea2_turbo_u8.safetensors");
        write_typed_safetensors(
            &tf,
            &[
                ("tproj.1.weight", "BF16", &[6144, 6144]),
                ("blocks.0.attn.wq.scales", "U8", &[6144, 192]),
            ],
        );
        let err = resolve_krea2_paths(&tf, None, None, None, None, None).unwrap_err();
        assert!(err.contains("fp4"), "{err}");
    }

    // 4e. Reject MXFP4 and NVFP4 on text_encoder and vae independently.
    for (component, is_te) in [("text_encoder", true), ("vae", false)] {
        let dir = TempDir::new(&format!("krea2-mxfp4-{component}"));
        let tf = dir.path().join("krea2_turbo_bf16.safetensors");
        let te = dir.path().join("text_encoders/qwen3vl_4b.safetensors");
        let vae = dir.path().join("vae/qwen_image_vae.safetensors");
        let tok = dir.path().join("tokenizer/tokenizer.json");
        write_fake_safetensors(&tf, &["tproj.1.weight"]);
        if is_te {
            write_typed_safetensors(
                &te,
                &[
                    ("model.language_model.embed_tokens.weight", "BF16", &[16, 256]),
                    ("model.language_model.layers.0.self_attn.q_proj.weight", "U8", &[256, 128]),
                    ("model.language_model.layers.0.self_attn.q_proj.weight_scale", "U8", &[256, 8]),
                ],
            );
            write_fake_safetensors(&vae, &["decoder.upsamples.0.weight"]);
        } else {
            write_fake_safetensors(&te, &["model.language_model.embed_tokens.weight"]);
            write_typed_safetensors(
                &vae,
                &[
                    ("decoder.upsamples.0.weight", "U8", &[64, 32]),
                    ("decoder.upsamples.0.weight_scale", "U8", &[64, 2]),
                ],
            );
        }
        fs::create_dir_all(tok.parent().unwrap()).unwrap();
        fs::write(&tok, "{}").unwrap();
        let err = resolve_krea2_paths(dir.path(), None, None, None, None, None).unwrap_err();
        assert!(err.contains(component) && err.contains("mxfp4"), "{err}");
    }
    for (component, is_te) in [("text_encoder", true), ("vae", false)] {
        let dir = TempDir::new(&format!("krea2-nvfp4-{component}"));
        let tf = dir.path().join("krea2_turbo_bf16.safetensors");
        let te = dir.path().join("text_encoders/qwen3vl_4b.safetensors");
        let vae = dir.path().join("vae/qwen_image_vae.safetensors");
        let tok = dir.path().join("tokenizer/tokenizer.json");
        write_fake_safetensors(&tf, &["tproj.1.weight"]);
        if is_te {
            write_typed_safetensors(
                &te,
                &[
                    ("model.language_model.embed_tokens.weight", "BF16", &[16, 256]),
                    ("model.language_model.layers.0.self_attn.q_proj.weight", "U8", &[256, 128]),
                    ("model.language_model.layers.0.self_attn.q_proj.weight_scale", "F8_E4M3", &[256, 16]),
                    ("model.language_model.layers.0.self_attn.q_proj.weight_scale_2", "F32", &[]),
                ],
            );
            write_fake_safetensors(&vae, &["decoder.upsamples.0.weight"]);
        } else {
            write_fake_safetensors(&te, &["model.language_model.embed_tokens.weight"]);
            write_typed_safetensors(
                &vae,
                &[
                    ("decoder.upsamples.0.weight", "U8", &[128, 32]),
                    ("decoder.upsamples.0.weight_scale", "F8_E4M3", &[128, 4]),
                    ("decoder.upsamples.0.weight_scale_2", "F32", &[]),
                ],
            );
        }
        fs::create_dir_all(tok.parent().unwrap()).unwrap();
        fs::write(&tok, "{}").unwrap();
        let err = resolve_krea2_paths(dir.path(), None, None, None, None, None).unwrap_err();
        assert!(err.contains(component) && err.contains("nvfp4"), "{err}");
    }

    // 5. Reject FP8 text encoder and FP8 VAE (FP8 is DiT-only).
    for (component, te_is_fp8) in [("text_encoder", true), ("vae", false)] {
        let dir = TempDir::new(&format!("krea2-fp8-{component}"));
        let tf = dir.path().join("krea2_turbo_bf16.safetensors");
        let te = dir.path().join("text_encoders/qwen3vl_4b.safetensors");
        let vae = dir.path().join("vae/qwen_image_vae.safetensors");
        let tok = dir.path().join("tokenizer/tokenizer.json");
        write_fake_safetensors(&tf, &["tproj.1.weight"]);
        if te_is_fp8 {
            write_typed_safetensors(
                &te,
                &[
                    ("model.language_model.embed_tokens.weight", "BF16", &[16, 256]),
                    ("model.language_model.layers.0.self_attn.q_proj.weight", "F8_E4M3", &[256, 256]),
                    ("model.language_model.layers.0.self_attn.q_proj.weight_scale", "F32", &[]),
                ],
            );
            write_fake_safetensors(&vae, &["decoder.upsamples.0.weight"]);
        } else {
            write_fake_safetensors(&te, &["model.language_model.embed_tokens.weight"]);
            write_typed_safetensors(
                &vae,
                &[
                    ("decoder.upsamples.0.weight", "F8_E4M3", &[64, 64]),
                    ("decoder.upsamples.0.weight_scale", "F32", &[]),
                ],
            );
        }
        fs::create_dir_all(tok.parent().unwrap()).unwrap();
        fs::write(&tok, "{}").unwrap();
        let err = resolve_krea2_paths(dir.path(), None, None, None, None, None).unwrap_err();
        assert!(err.contains(component) && err.contains("fp8"), "{err}");
    }

    // 6. Reject missing tokenizer.json when --tokenizer is not passed.
    let no_tok = TempDir::new("krea2-no-tok");
    let tf = no_tok.path().join("krea2_turbo_bf16.safetensors");
    let te = no_tok.path().join("text_encoders/qwen3vl_4b_bf16.safetensors");
    let vae = no_tok.path().join("vae/qwen_image_vae.safetensors");
    write_fake_safetensors(&tf, &["tproj.1.weight"]);
    write_fake_safetensors(&te, &["model.language_model.embed_tokens.weight"]);
    write_fake_safetensors(&vae, &["decoder.upsamples.0.weight"]);

    let tok_err = resolve_krea2_paths(no_tok.path(), None, None, None, None, None).unwrap_err();
    assert!(tok_err.contains("--tokenizer"), "{tok_err}");
}

#[test]
fn anima_split_files_and_explicit_overrides_ignore_unrelated_root() {
    let split = TempDir::new("anima-split-files");
    let tf = split.path().join("split_files/diffusion_models/anima_base.safetensors");
    let te = split.path().join("split_files/text_encoders/qwen_3_06b_base.safetensors");
    let vae = split.path().join("split_files/vae/qwen_image_vae.safetensors");
    let qtok = split.path().join("tokenizer/tokenizer.json");
    let t5tok = split.path().join("t5_tokenizer/tokenizer.json");
    write_fake_safetensors(&tf, &["net.llm_adapter.embed.weight", "net.blocks.0.self_attn.q_proj.weight"]);
    write_fake_safetensors(&te, &["model.embed_tokens.weight"]);
    write_fake_safetensors(&vae, &["decoder.upsamples.0.weight"]);
    fs::create_dir_all(qtok.parent().unwrap()).unwrap();
    fs::create_dir_all(t5tok.parent().unwrap()).unwrap();
    fs::write(&qtok, "{}").unwrap();
    fs::write(&t5tok, "{}").unwrap();

    // Passing the file inside split_files/diffusion_models/ directly as --model must
    // peel both diffusion_models and split_files to locate sibling tokenizers and components.
    let resolved = resolve_anima_paths(&tf, None, None, None, None, None).unwrap();
    assert!(!resolved.is_diffusers_layout);
    assert_eq!(resolved.transformer, tf);
    assert_eq!(resolved.text_encoder, te);
    assert_eq!(resolved.vae, vae);
    assert_eq!(resolved.qwen_tokenizer, qtok);
    assert_eq!(resolved.t5_tokenizer, t5tok);

    // Passing an unrelated existing directory (such as default ~/.vesperforge/models/MOSS-Image) with an
    // explicit --transformer file must resolve relative to the transformer, not the unrelated root.
    let unrelated = TempDir::new("unrelated-moss-root");
    let via_tf = resolve_anima_paths(unrelated.path(), Some(&tf), None, None, None, None).unwrap();
    assert!(!via_tf.is_diffusers_layout);
    assert_eq!(via_tf.transformer, tf);
    assert_eq!(via_tf.text_encoder, te);
    assert_eq!(via_tf.qwen_tokenizer, qtok);
    assert_eq!(via_tf.t5_tokenizer, t5tok);

    // Passing an explicit Diffusers transformer dir with a non-existent --model must still
    // take the Diffusers layout using the transformer parent as diffusers_root.
    let diff = TempDir::new("anima-diffusers-override");
    for sub in ["transformer", "text_encoder", "text_conditioner", "vae", "tokenizer", "t5_tokenizer"] {
        fs::create_dir_all(diff.path().join(sub)).unwrap();
    }
    fs::write(diff.path().join("transformer/config.json"), r#"{"_class_name":"CosmosTransformer3DModel"}"#).unwrap();
    fs::write(diff.path().join("tokenizer/tokenizer.json"), "{}").unwrap();
    fs::write(diff.path().join("t5_tokenizer/tokenizer.json"), "{}").unwrap();
    let missing_root = diff.path().join("does-not-exist");
    let diff_resolved = resolve_anima_paths(
        &missing_root,
        Some(&diff.path().join("transformer")),
        None,
        None,
        None,
        None,
    ).unwrap();
    assert!(diff_resolved.is_diffusers_layout);
    assert_eq!(diff_resolved.text_conditioner.as_deref(), Some(diff.path().join("text_conditioner").as_path()));
}
