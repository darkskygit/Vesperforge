use std::{
    env, fs,
    path::{Path, PathBuf},
};

fn main() {
    println!("cargo:rerun-if-changed=native");
    println!("cargo:rerun-if-env-changed=MLX_ROOT");
    println!("cargo:rerun-if-env-changed=VESPERFORGE_PORTABLE_RELEASE");
    assert_eq!(
        env::var("CARGO_CFG_TARGET_OS").as_deref(),
        Ok("macos"),
        "Apple MLX requires macOS"
    );
    assert_eq!(
        env::var("CARGO_CFG_TARGET_ARCH").as_deref(),
        Ok("aarch64"),
        "Apple MLX requires Apple silicon"
    );

    let mlx = env::var_os("MLX_ROOT")
        .map(PathBuf::from)
        .or_else(installed_mlx)
        .expect(
            "Apple MLX not found: set MLX_ROOT to the directory containing \
             include/mlx/mlx.h and lib/libmlx.dylib (for example the oMLX app's \
             site-packages/mlx)",
        );
    assert!(usable(&mlx), "invalid MLX_ROOT: {}", mlx.display());
    let mlx = mlx.canonicalize().expect("resolve MLX_ROOT");
    let lib = mlx.join("lib");
    let include = mlx.join("include");
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++20")
        .flag("-isystem")
        .flag(include.as_os_str())
        .flag("-isystem")
        .flag(include.join("metal_cpp").as_os_str())
        .files([
            "native/text.cpp",
            "native/deepseek41.cpp",
            "native/deepseek41_calib.cpp",
            "native/bailing.cpp",
            "native/inkling2.cpp",
            "native/ernie55.cpp",
            "native/vision.cpp",
            "native/mlx_ffi.cpp",
            "native/moss.cpp",
            "native/moss_text.cpp",
            "native/moss_dit.cpp",
            "native/moss_vae.cpp",
            "native/image_projection.cpp",
            "native/image_text_encoder.cpp",
            "native/image_vae_qwen16.cpp",
            "native/anima.cpp",
            "native/krea2.cpp",
            "native/h3_qwen3vl.cpp",
            "native/h3_dit.cpp",
            "native/h3_vae.cpp",
            "native/h3_image.cpp",
            "native/upscale.cpp",
            "native/probe.cpp",
            "native/deepseek41_gptq.cpp",
        ]);
    if env::var_os("CARGO_FEATURE_FLASH_DECODE_EVAL").is_some() {
        build.define("VESPERFORGE_EXPERIMENT_FLASH_DECODE_EVAL", None);
    }
    build.compile("vesperforge_native");

    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=dylib=mlx");
    println!("cargo:rustc-link-lib=dylib=objc");
    // Release archives ship `libmlx.dylib` and `mlx.metallib` in `../lib`
    // next to `bin/`; portable builds record only that relative path.
    if env::var_os("VESPERFORGE_PORTABLE_RELEASE").is_none_or(|value| value != "1") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../lib");

    // Keep native C entry points in the binaries that expose them.
    for (binary, symbol) in [
        ("vesperforge", "_vf_vision_encode"),
        ("vesperforge", "_vf_gguf_load_tensor"),
        ("vesperforge", "_vf_probe_device"),
        ("vesperforge", "_vf_probe_run"),
        ("vesperforge", "_vf_text_visit_weight_layout"),
        ("vesperforge-check", "_vf_vision_encode"),
        ("vesperforge-lossy-gate", "_vf_text_session_set_preserve_dflash_on_savepoint"),
        ("vesperforge-lossy-gate", "_vf_text_session_qwen27_dflash2_dual_block"),
        ("vesperforge-lossy-gate", "_vf_text_session_qwen27_dflash2_pending_inputs"),
        ("vesperforge-lossy-gate", "_vf_text_session_qwen27_dflash2_bypass_backoff"),
        ("vesperforge-lossy-gate", "_vf_text_sessions_compare"),
        ("vesperforge-lossy-gate", "_vf_text_sessions_state_distance"),
    ] {
        println!("cargo:rustc-link-arg-bin={binary}=-Wl,-u,{symbol}");
    }
    for binary in ["vesperforge", "vesperforge-bench", "vesperforge-check", "vesperforge-quality"] {
        for symbol in [
            "_vf_text_decode_p",
            "_vf_nax_verify_qmv_counts",
            "_vf_nax_verify_sdpa_counts",
            "_vf_text_model_has_nax_verify",
            "_vf_text_model_has_nax_sdpa",
            "_vf_text_model_has_qwen27_dflash2_nax_qmv",
            "_vf_text_forward_p",
            "_vf_text_session_new",
            "_vf_text_wired_exchange",
            "_vf_text_wired_limit",
            "_vf_ernie55_model_new",
            "_vf_ernie55_load_tensor",
            "_vf_ernie55_load_expert_bank",
            "_vf_ernie55_finish",
            "_vf_ernie55_dspark_ready",
            "_vf_ernie55_dspark_step",
            "_vf_ernie55_dspark_stats",
            "_vf_inkling2_model_new",
            "_vf_inkling2_text_load_tensor",
            "_vf_inkling2_text_load_expert_nvfp4",
            "_vf_inkling2_text_load_expert_mxfp8",
            "_vf_inkling2_text_load_mtp_tensor",
            "_vf_inkling2_finish",
            "_vf_inkling2_dspark_ready",
            "_vf_inkling2_dspark_step",
            "_vf_inkling2_dspark_batch_step",
            "_vf_inkling2_dspark_stats",
            "_vf_text_session_cache_bytes",
            "_vf_bailing_model_new",
            "_vf_bailing_load_tensor",
            "_vf_bailing_load_expert_bank",
            "_vf_bailing_finish",
            "_vf_bailing_mtp_ready",
            "_vf_bailing_mtp_step",
            "_vf_bailing_mtp_draft_batch",
            "_vf_bailing_mtp_verify_batch",
            "_vf_bailing_mtp_stats",
            "_vf_dsv41_model_new",
            "_vf_dsv41_set_dspark",
            "_vf_dsv41_cohort_prefill_p",
            "_vf_dsv41_nax_sparse_prefill_calls",
            "_vf_dsv41_indexer_shard_stats",
            "_vf_dsv41_finish_generation_profile",
            "_vf_dsv41_copy_step",
            "_vf_dsv41_copy_batch_step",
            "_vf_dsv41_copy_ready",
            "_vf_dsv41_copy_stats",
            "_vf_dsv41_dspark_stats",
            "_vf_dsv41_load_shard",
            "_vf_dsv41_try_woa8",
            "_vf_dsv41_finish",
        ] {
            println!("cargo:rustc-link-arg-bin={binary}=-Wl,-u,{symbol}");
        }
    }
    for framework in [
        "Foundation",
        "CoreFoundation",
        "CoreGraphics",
        "ImageIO",
        "Metal",
        "Accelerate",
    ] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}

fn usable(path: &Path) -> bool {
    path.join("include/mlx/mlx.h").is_file() && path.join("lib/libmlx.dylib").is_file()
}

/// Finds the MLX bundled with an installed oMLX app when `MLX_ROOT` is unset.
fn installed_mlx() -> Option<PathBuf> {
    const BUNDLE: &str = "oMLX.app/Contents/Resources/Python/framework-mlx-base/lib";
    let home = env::var_os("HOME").map(PathBuf::from);
    let apps = [
        home.as_ref()
            .map(|home| home.join("Source/oMLX").join(BUNDLE)),
        Some(PathBuf::from("/Applications").join(BUNDLE)),
        home.map(|home| home.join("Applications").join(BUNDLE)),
    ];
    apps.into_iter().flatten().find_map(|lib| {
        let mut pythons: Vec<_> = fs::read_dir(lib).ok()?.filter_map(Result::ok).collect();
        pythons.sort_by_key(|entry| entry.file_name());
        pythons
            .into_iter()
            .map(|entry| entry.path().join("site-packages/mlx"))
            .find(|path| usable(path))
    })
}
