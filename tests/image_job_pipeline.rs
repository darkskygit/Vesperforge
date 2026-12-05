//! Upscale loader + ImageFrame pipeline integration tests (Apple GPU).
//!
//! Every checkpoint here is synthetic and built in memory: the three
//! containers (safetensors, PyTorch ZIP, legacy PyTorch `1001` with the
//! Real-CUGAN Pro marker) are written by `upscale::pth::synth` and read back
//! by the Python-free loader. No weights ship with the repository.

use std::sync::Arc;

use vesperforge::image_job::{
    AlphaComposite, EncodeFormat, ImageError, ImageFrame, ImageJobSpec, ImageInput, ImagePipeline, ImageProcessor,
    ModelCapabilities, PadMultiple, ProcessorSpec, ResizeFit, UpscaleProcessor, UpscaleSpec, UpscalerRegistry,
    upscale_bytes,
};
use vesperforge::protocol::{ImageSizeSpec, UpscaleModelKind};
use vesperforge::upscale::{
    Arch, Precision, RunOptions, Tiling, Upscaler, arch_of, cli::compare, prepare,
    pth::{self, Container, DType, synth},
    synthetic_checkpoint,
};

fn assert_same_tensors(a: &pth::Checkpoint, b: &pth::Checkpoint) {
    assert_eq!(a.tensors.len(), b.tensors.len());
    for (name, t) in &a.tensors {
        let u = b.get(name).unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!((t.dtype, &t.shape), (u.dtype, &u.shape), "{name}");
        assert!(t.data == u.data, "{name}: bytes differ");
    }
}

fn gradient(w: u32, h: u32, alpha: bool) -> Vec<u8> {
    let c = if alpha { 4 } else { 3 };
    let mut v = Vec::with_capacity((w * h * c) as usize);
    for y in 0..h {
        for x in 0..w {
            v.push((x * 255 / w.max(1)) as u8);
            v.push((y * 255 / h.max(1)) as u8);
            v.push(((x * 7 + y * 13) % 256) as u8);
            if alpha {
                v.push(if (x / 8 + y / 8) % 2 == 0 { 255 } else { 96 });
            }
        }
    }
    v
}

#[test]
fn three_containers_load_exact_tensors_without_python() {
    // Legacy `1001` stream: Real-CUGAN 2x standard and with `pro = 1`.
    for pro in [false, true] {
        let src = synthetic_checkpoint(Arch::Cugan { scale: 2, pro }, 1, DType::F32);
        let bytes = synth::torch_legacy(&synth::specs_of(&src), pro);
        assert_eq!(pth::detect(&bytes).unwrap(), Container::TorchLegacy);
        let c = pth::load_bytes(&bytes).unwrap();
        assert_same_tensors(&src, &c);
        assert_eq!(c.cugan_pro(), pro);
        let kind = if pro { UpscaleModelKind::RealCuganPro2x } else { UpscaleModelKind::RealCugan2x };
        assert_eq!(prepare(&c, Some(kind)).unwrap().arch, Arch::Cugan { scale: 2, pro });
    }

    // PyTorch ZIP (DEFLATE and STORE) with the BasicSR `params_ema` wrapper.
    let anime = arch_of(UpscaleModelKind::RealEsrganAnime6B);
    let src = synthetic_checkpoint(anime, 2, DType::F16);
    for deflate in [true, false] {
        let bytes = synth::torch_zip(&synth::specs_of(&src), Some("params_ema"), false, deflate);
        let c = pth::load_bytes(&bytes).unwrap();
        assert_eq!(c.container, Some(Container::TorchZip));
        assert_eq!(c.wrapper, vec!["params_ema".to_owned()]);
        assert_same_tensors(&src, &c);
        assert_eq!(prepare(&c, None).unwrap().arch, anime);
    }
    // A wrong product is rejected with a structured message.
    let c = pth::load_bytes(&synth::torch_zip(&synth::specs_of(&src), Some("params"), false, false)).unwrap();
    let e = prepare(&c, Some(UpscaleModelKind::RealEsrganX4Plus)).unwrap_err().to_string();
    assert!(e.contains("not the requested"), "{e}");

    // Pro 3x ZIP with the marker, converted to safetensors with metadata.
    let pro3 = synthetic_checkpoint(Arch::Cugan { scale: 3, pro: true }, 3, DType::F16);
    let zip = pth::load_bytes(&synth::torch_zip(&synth::specs_of(&pro3), None, true, true)).unwrap();
    assert!(zip.cugan_pro());
    let meta = [("vf.cugan.pro".to_owned(), "true".to_owned())].into_iter().collect();
    let st = pth::load_bytes(&pth::write_safetensors(&zip, &meta)).unwrap();
    assert_eq!(st.container, Some(Container::Safetensors));
    assert_same_tensors(&pro3, &st);
    assert_eq!(prepare(&st, Some(UpscaleModelKind::RealCuganPro3x)).unwrap().arch, Arch::Cugan { scale: 3, pro: true });
}

#[test]
fn every_registered_topology_prepares_from_synthetic_weights() {
    use UpscaleModelKind as K;
    for kind in [
        K::RealEsrganX4Plus,
        K::RealEsrganX2Plus,
        K::RealEsrganAnime6B,
        K::RealEsrganGeneralX4V3,
        K::RealCugan2x,
        K::RealCugan3x,
        K::RealCugan4x,
        K::RealCuganPro2x,
        K::RealCuganPro3x,
    ] {
        let c = synthetic_checkpoint(arch_of(kind), 5, DType::F16);
        let p = prepare(&c, Some(kind)).unwrap();
        assert_eq!(p.arch.kind(), Some(kind));
    }
}

/// A probe stage that records where frames live between stages.
struct Probe(Vec<bool>);

impl ImageProcessor for Probe {
    fn name(&self) -> &str {
        "probe"
    }
    fn apply(&mut self, frame: ImageFrame, _: &mut dyn FnMut()) -> Result<ImageFrame, ImageError> {
        self.0.push(frame.is_device());
        Ok(frame)
    }
}

#[test]
fn frame_pipeline_runs_on_device_without_intermediate_files() {
    let arch = arch_of(UpscaleModelKind::RealEsrganGeneralX4V3);
    let bytes = synth::torch_zip(&synth::specs_of(&synthetic_checkpoint(arch, 11, DType::F16)), Some("params"), false, true);
    let upscaler = Arc::new(Upscaler::from_bytes(&bytes, None, Precision::Fp16).unwrap());
    let options = RunOptions { tiling: Tiling::Exact, tile: 24, clamp: true };

    // RGBA host frame -> resize_fit -> pad_multiple -> alpha composite ->
    // upscale -> PNG bytes, all in memory.
    let input = ImageFrame::from_rgba8(150, 90, gradient(150, 90, true)).unwrap();
    let probe = Box::new(Probe(Vec::new()));
    let probe_ptr: *const Probe = &*probe;
    let mut pipeline = ImagePipeline::new(vec![
        Box::new(ResizeFit { max_width: 100, max_height: 100, upscale: false }),
        Box::new(PadMultiple { multiple: 8 }),
        Box::new(AlphaComposite { background: [255, 255, 255] }),
        probe,
        Box::new(UpscaleProcessor::new(upscaler.clone(), options)),
    ]);
    let mut yields = 0;
    let out = pipeline.run(input, &mut || yields += 1).unwrap();
    // 150x90 fits into 100x60, padded to 104x64, upscaled 4x, RGB.
    assert_eq!((out.width(), out.height(), out.channels()), (416, 256, 3));
    assert!(out.is_device(), "the pipeline output stays on the GPU");
    // SAFETY: the probe is owned by the pipeline, which is still alive.
    assert_eq!(unsafe { &(*probe_ptr).0 }, &vec![true]);
    assert!(yields >= 4, "tile fences reach the coordinator ({yields})");

    let png = out.encode(EncodeFormat::Png, 1.0).unwrap();
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    let back = ImageFrame::decode(&png).unwrap();
    assert_eq!((back.width(), back.height(), back.channels()), (416, 256, 3));
    assert_eq!(back.to_u8().unwrap(), out.to_u8().unwrap(), "PNG round trip is lossless");

    // Standalone byte-to-byte upscale (the CLI/API path) agrees.
    let src = ImageFrame::from_rgb8(40, 24, gradient(40, 24, false)).unwrap().encode(EncodeFormat::Png, 1.0).unwrap();
    let (png2, stats) = upscale_bytes(&upscaler, &src, &options, EncodeFormat::Png, &mut || {}).unwrap();
    let decoded = ImageFrame::decode(&png2).unwrap();
    assert_eq!((decoded.width(), decoded.height()), (160, 96));
    assert!(stats.tiles >= 2);
}

#[test]
fn rgba_alpha_is_carried_through_the_upscaler() {
    let arch = Arch::Cugan { scale: 2, pro: false };
    let bytes = synth::torch_legacy(&synth::specs_of(&synthetic_checkpoint(arch, 4, DType::F16)), false);
    let upscaler = Upscaler::from_bytes(&bytes, Some(UpscaleModelKind::RealCugan2x), Precision::Fp16).unwrap();
    let frame = ImageFrame::from_rgba8(33, 21, gradient(33, 21, true)).unwrap();
    let (out, _) = upscaler.run(frame, &RunOptions::default(), &mut || {}).unwrap();
    assert_eq!((out.width(), out.height(), out.channels()), (66, 42, 4));
}

#[test]
fn exact_tiling_matches_whole_image_through_the_frame_api() {
    for (kind, w, h, tile) in [
        (UpscaleModelKind::RealEsrganGeneralX4V3, 61, 45, 16),
        (UpscaleModelKind::RealCugan2x, 75, 51, 24),
        (UpscaleModelKind::RealCuganPro3x, 70, 46, 24),
        (UpscaleModelKind::RealCugan4x, 58, 42, 20),
    ] {
        let c = synthetic_checkpoint(arch_of(kind), 9, DType::F16);
        let up = Upscaler::from_checkpoint(&c, Some(kind), Precision::Fp16).unwrap();
        let run = |tiling| {
            let frame = ImageFrame::from_rgb8(w, h, gradient(w, h, false)).unwrap();
            let (out, stats) = up.run(frame, &RunOptions { tiling, tile, clamp: true }, &mut || {}).unwrap();
            (out.to_f32().unwrap(), stats)
        };
        let (whole, _) = run(Tiling::Whole);
        let (tiled, stats) = run(Tiling::Exact);
        let (psnr, max) = compare(&whole, &tiled);
        assert!(stats.tiles > 4, "{kind:?} really tiled");
        if matches!(up.arch(), Arch::Cugan { .. }) {
            assert_eq!(stats.se_barriers, 4, "{kind:?}");
        }
        assert!(psnr > 115.0 && max <= 1.0 / 255.0, "{kind:?}: PSNR {psnr:.1} dB, max {max:.2e}");
    }
}

#[test]
fn processor_specs_build_from_job_json() {
    let dir = std::env::temp_dir().join(format!("vf-upscale-spec-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let weights = dir.join("x4v3.safetensors");
    let c = synthetic_checkpoint(arch_of(UpscaleModelKind::RealEsrganGeneralX4V3), 12, DType::F16);
    std::fs::write(&weights, pth::write_safetensors(&c, &Default::default())).unwrap();
    let json = serde_json::json!({
        "model": "moss-image",
        "prompt": "harbor at dusk",
        "size": {"mode": "exact", "width": 1024, "height": 768},
        "post_processors": [
            {"type": "upscale", "model": "real_esrgan_general_x4_v3", "weights": weights, "tile_size": 32},
            {"type": "resize_fit", "max_width": 200, "max_height": 200}
        ]
    });
    let job: ImageJobSpec = serde_json::from_value(json).unwrap();
    assert_eq!(ModelCapabilities::moss_image().validate(&job), Ok(()));
    let registry = UpscalerRegistry::default();
    let mut post = ImagePipeline::from_specs(&job.post_processors, &registry).unwrap();
    let frame = ImageFrame::from_rgb8(64, 48, gradient(64, 48, false)).unwrap();
    let out = post.run(frame, &mut || {}).unwrap();
    assert_eq!((out.width(), out.height()), (200, 150));
    // The registry shares the loaded network and checks the product.
    let spec = UpscaleSpec {
        model: Some(UpscaleModelKind::RealCugan2x),
        weights: weights.clone(),
        tile_size: 64,
        halo: None,
        whole: false,
        fp32: false,
    };
    assert!(registry.get(&spec).is_err());
    assert!(matches!(&job.post_processors[0], ProcessorSpec::Upscale(_)));

    // Edit-shaped jobs are rejected by models without edit slots.
    let edit = ImageJobSpec::edit(
        "moss-image",
        "night",
        ImageInput::Path { path: "base.png".into() },
        None,
        ImageSizeSpec::Exact { width: 1024, height: 1024 },
    );
    assert!(ModelCapabilities::moss_image().validate(&edit).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}
