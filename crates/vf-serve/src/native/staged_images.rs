use super::{
    Asset, Fault, HandoffFrame, HandoffPixels, ImageDevice, ImageFrame, ImagePipeline, ImageRun,
    ImageStageOutput, Memory, Path, PathBuf, Result, Tokenizer, build_non_upscale_pipeline,
    handoff_to_image_frame, image_frame_to_handoff, resolve_lora_layers,
};
use crate::{
    backend::GenerationOptions,
    coordinator::{LoadStep, ShardLoader},
    registry::{DiskFingerprint, StagedImagePaths},
    text_api::invalid,
};
use vesperforge::{
    anima::{
        ANIMA_DEFAULT_SHIFT, AnimaLoraSpec, AnimaPromptTokens, AnimaRun, AnimaRunRequest,
        encode_anima_prompt, load_anima_tokenizer,
    },
    governor::{WiredDemand, WiredLimitArbiter, WiredSlotId},
    h3_cond::{H3ConditioningTokens, encode_bare_text_prompt},
    h3_image::{H3_PDD_SIGMAS, H3Run, H3RunRequest},
    image_flow::{FlowSampler, FlowSchedule},
    image_job::{EncodeFormat, ImageJobSpec, ModelCapabilities, ProcessorSpec},
    krea2::{
        Krea2LoraSpec, Krea2Options, Krea2PromptTokens, Krea2Run, encode_krea2_prompt,
        load_krea2_tokenizer, validate_krea2_options,
    },
};

pub(super) struct StagedImage {
    paths: StagedImagePaths,
    disk_fingerprint: Option<DiskFingerprint>,
    lora_dir: Option<PathBuf>,
    tokenizer: Tokenizer,
    t5_tokenizer: Option<Tokenizer>,
    pub(super) memory: Memory,
}

impl StagedImage {
    pub(super) fn new(
        paths: StagedImagePaths,
        lora_dir: Option<&Path>,
        memory: Memory,
        disk_fingerprint: Option<DiskFingerprint>,
    ) -> Result<Self> {
        let (tokenizer, t5_tokenizer) = match &paths {
            StagedImagePaths::Anima(p) => (
                load_anima_tokenizer(&p.qwen_tokenizer, "qwen"),
                Some(load_anima_tokenizer(&p.t5_tokenizer, "t5").map_err(config_error)?),
            ),
            StagedImagePaths::Krea2(p) => (load_krea2_tokenizer(&p.tokenizer), None),
            StagedImagePaths::H3(p) => {
                let file = if p.tokenizer.is_dir() {
                    p.tokenizer.join("tokenizer.json")
                } else {
                    p.tokenizer.clone()
                };
                let tokenizer = Tokenizer::from_file(file).map_err(config_error)?;
                (Ok(tokenizer), None)
            }
        };
        let lora_dir = lora_dir
            .map(Path::canonicalize)
            .transpose()
            .map_err(config_error)?;
        Ok(Self {
            paths,
            disk_fingerprint,
            lora_dir,
            tokenizer: tokenizer.map_err(config_error)?,
            t5_tokenizer,
            memory,
        })
    }

    pub(super) fn prepare(
        &self,
        job: &ImageJobSpec,
        options: &GenerationOptions,
    ) -> Result<(u32, u32, PreparedStaged)> {
        let h3 = matches!(self.paths, StagedImagePaths::H3(_));
        let multiple = if h3 { 32 } else { 16 };
        let caps = ModelCapabilities {
            model: match self.paths {
                StagedImagePaths::Anima(_) => "Anima",
                StagedImagePaths::Krea2(_) => "Krea 2",
                StagedImagePaths::H3(_) => "MiniMax-H3-Image",
            }
            .into(),
            negative_prompt: !h3,
            loras: !h3,
            min_side: multiple,
            max_side: 4096,
            max_pixels: 4096 * 4096,
            size_multiple: multiple,
            ..ModelCapabilities::moss_image()
        };
        if let vesperforge::protocol::ImageSizeSpec::AspectPreset { max_side, .. } = job.size
            && max_side > caps.max_side
        {
            return Err(invalid("Image size exceeds 4096 pixels per side"));
        }
        caps.validate(job).map_err(|err| invalid(err.to_string()))?;
        let (width, height) = job.pixels(&caps).map_err(|err| invalid(err.to_string()))?;
        let seed = job.seed.unwrap_or_else(crate::random_seed);
        if h3 {
            if options
                .steps
                .is_some_and(|steps| steps != H3_PDD_SIGMAS.len() - 1)
            {
                return Err(invalid("MiniMax-H3-Image requires exactly 6 steps"));
            }
            if options.cfg.is_some() || options.sampler.as_deref().is_some_and(|s| s != "pdd") {
                return Err(invalid(
                    "MiniMax-H3-Image uses the fixed PDD sampler without CFG",
                ));
            }
            let tokens = encode_bare_text_prompt(&self.tokenizer, &job.prompt)
                .map_err(|err| invalid(err.to_string()))?;
            if tokens.token_ids.len() > 4096 {
                return Err(invalid(
                    "MiniMax-H3-Image accepts at most 4096 prompt tokens",
                ));
            }
            return Ok((width, height, PreparedStaged::H3(tokens)));
        }

        if options
            .steps
            .is_some_and(|steps| !(1..=1000).contains(&steps))
        {
            return Err(invalid("Steps must be between 1 and 1000"));
        }
        let sampler = options
            .sampler
            .as_deref()
            .map(FlowSampler::parse)
            .transpose()
            .map_err(invalid)?
            .unwrap_or(FlowSampler::Euler);
        let loras = resolve_lora_layers(&job.loras, self.lora_dir.as_deref())?;
        let negative_prompt = job.negative_prompt.as_deref().unwrap_or("");
        let prepared = match &self.paths {
            StagedImagePaths::Anima(_) => {
                let cfg = options.cfg.unwrap_or(4.0);
                if !cfg.is_finite() || cfg < 0.0 {
                    return Err(invalid("Anima CFG must be finite and non-negative"));
                }
                let t5 = self.t5_tokenizer.as_ref().ok_or_else(Fault::internal)?;
                let encode = |prompt| {
                    encode_anima_prompt(&self.tokenizer, t5, prompt)
                        .map_err(|err| invalid(err.to_string()))
                };
                PreparedStaged::Anima {
                    positive: encode(&job.prompt)?,
                    negative: ((cfg - 1.0).abs() > 1e-6)
                        .then(|| encode(negative_prompt))
                        .transpose()?,
                    sampler,
                    steps: options.steps.unwrap_or(30),
                    cfg,
                    loras: loras
                        .into_iter()
                        .map(|l| AnimaLoraSpec {
                            path: l.path.into(),
                            scale: l.scale,
                        })
                        .collect(),
                }
            }
            StagedImagePaths::Krea2(p) => {
                let defaults = Krea2Options::for_variant(p.variant);
                let options = Krea2Options {
                    width,
                    height,
                    seed,
                    sampler,
                    steps: options.steps.unwrap_or(defaults.steps),
                    cfg: options.cfg.unwrap_or(defaults.cfg),
                    loras: loras
                        .into_iter()
                        .map(|l| Krea2LoraSpec {
                            path: l.path.into(),
                            scale: l.scale,
                        })
                        .collect(),
                    ..defaults
                };
                let guidance =
                    validate_krea2_options(&options).map_err(|err| invalid(err.to_string()))?;
                let encode = |prompt| {
                    encode_krea2_prompt(&self.tokenizer, prompt)
                        .map_err(|err| invalid(err.to_string()))
                };
                PreparedStaged::Krea2 {
                    positive: encode(&job.prompt)?,
                    negative: (guidance > 0.0)
                        .then(|| encode(negative_prompt))
                        .transpose()?,
                    options,
                }
            }
            StagedImagePaths::H3(_) => unreachable!(),
        };
        Ok((width, height, prepared))
    }

    pub(super) fn start(
        &self,
        device: &mut dyn ImageDevice,
        input: PreparedStaged,
        width: u32,
        height: u32,
        seed: u64,
        memory: Memory,
        wired_limit: Option<u64>,
        cache_limit: Option<u64>,
        processors: &[ProcessorSpec],
        handoff_only: bool,
    ) -> Result<Box<dyn ImageRun>> {
        if !device.as_any_mut().is::<StagedImageDevice>() {
            return Err(Fault::internal());
        }
        let pipeline = build_non_upscale_pipeline(processors)?;
        super::require_unchanged_image(self.disk_fingerprint.as_ref())?;
        let slot = StagedWiredSlot(
            WiredLimitArbiter::global()
                .acquire_slot(WiredDemand {
                    resident_wired_bytes: memory.wired,
                    target_wired_bytes: wired_limit,
                    cache_limit_bytes: cache_limit,
                })
                .map_err(config_error)?,
        );
        let run = match (&self.paths, input) {
            (
                StagedImagePaths::Anima(paths),
                PreparedStaged::Anima {
                    positive,
                    negative,
                    sampler,
                    steps,
                    cfg,
                    loras,
                },
            ) => AnimaRun::new(&AnimaRunRequest {
                paths,
                positive: &positive,
                negative: negative.as_ref(),
                noise_file: None,
                dump_stages_dir: None,
                loras: &loras,
                sampler,
                schedule: FlowSchedule::Simple,
                steps,
                cfg_scale: cfg,
                shift: ANIMA_DEFAULT_SHIFT,
                width: width as i32,
                height: height as i32,
                seed,
                manage_cache_limit: false,
            })
            .map(NativeRun::Anima),
            (
                StagedImagePaths::Krea2(paths),
                PreparedStaged::Krea2 {
                    positive,
                    negative,
                    options,
                },
            ) => Krea2Run::from_tokens(paths, &positive, negative.as_ref(), None, &options)
                .map(NativeRun::Krea2),
            (StagedImagePaths::H3(paths), PreparedStaged::H3(tokens)) => {
                H3Run::new(&H3RunRequest {
                    text_encoder: &paths.text_encoder,
                    transformer: &paths.transformer,
                    vae: &paths.vae,
                    noise_file: None,
                    dump_stages_dir: None,
                    token_ids: &tokens.token_ids,
                    token_tags: &tokens.token_tags,
                    sigmas: &H3_PDD_SIGMAS,
                    width: width as i32,
                    height: height as i32,
                    seed,
                })
                .map(NativeRun::H3)
            }
            _ => return Err(Fault::internal()),
        }
        .map_err(device_error)?;
        super::require_unchanged_image(self.disk_fingerprint.as_ref())?;
        Ok(Box::new(StagedRun {
            active: Some((run, slot)),
            pipeline,
            handoff_only,
        }))
    }
}

pub(super) enum PreparedStaged {
    Anima {
        positive: AnimaPromptTokens,
        negative: Option<AnimaPromptTokens>,
        sampler: FlowSampler,
        steps: usize,
        cfg: f32,
        loras: Vec<AnimaLoraSpec>,
    },
    Krea2 {
        positive: Krea2PromptTokens,
        negative: Option<Krea2PromptTokens>,
        options: Krea2Options,
    },
    H3(H3ConditioningTokens),
}

pub(super) struct StagedImageDevice;

impl ImageDevice for StagedImageDevice {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl ShardLoader for StagedImageDevice {
    fn advance(&mut self) -> Result<LoadStep> {
        Ok(LoadStep::ReadyImage {
            device: Box::new(Self),
            resident_wired: 0,
            resident_peak: 0,
        })
    }
}

struct StagedWiredSlot(WiredSlotId);

impl Drop for StagedWiredSlot {
    fn drop(&mut self) {
        let _ = WiredLimitArbiter::global().complete_unload_barrier(self.0);
    }
}

enum NativeRun {
    Anima(AnimaRun),
    Krea2(Krea2Run),
    H3(H3Run),
}

impl NativeRun {
    fn advance(&mut self) -> Result<bool> {
        match self {
            Self::Anima(run) => run.advance().map(|step| step.done),
            Self::Krea2(run) => run.advance().map(|step| step.done),
            Self::H3(run) => run.advance().map(|step| step.done),
        }
        .map_err(device_error)
    }

    fn take_frame(&mut self) -> Result<HandoffFrame> {
        let (width, height, data) = match self {
            Self::Anima(run) => run.take_rgb8(),
            Self::Krea2(run) => run.take_rgb8().map(|f| (f.width, f.height, f.rgb_u8)),
            Self::H3(run) => run.take_rgb8().map(|f| (f.width, f.height, f.rgb8)),
        }
        .map_err(device_error)?;
        Ok(HandoffFrame {
            width,
            height,
            channels: 3,
            data: HandoffPixels::U8(data),
        })
    }
}

struct StagedRun {
    // Drop the native run before releasing the allocator demand.
    active: Option<(NativeRun, StagedWiredSlot)>,
    pipeline: ImagePipeline,
    handoff_only: bool,
}

impl ImageRun for StagedRun {
    fn advance(&mut self) -> Result<Option<Asset>> {
        match self.advance_stage()? {
            Some(ImageStageOutput::Asset(asset)) => Ok(Some(asset)),
            Some(ImageStageOutput::Handoff(_)) => Err(Fault::internal()),
            None => Ok(None),
        }
    }

    fn advance_stage(&mut self) -> Result<Option<ImageStageOutput>> {
        let (run, _) = self.active.as_mut().ok_or_else(Fault::internal)?;
        if !run.advance()? {
            return Ok(None);
        }
        let frame = run.take_frame()?;
        let (finished, _slot) = self.active.take().ok_or_else(Fault::internal)?;
        drop(finished);
        if self.handoff_only && self.pipeline.is_empty() {
            return Ok(Some(ImageStageOutput::Handoff(frame)));
        }
        let frame: ImageFrame = self
            .pipeline
            .run(handoff_to_image_frame(frame)?, &mut || {})
            .map_err(device_error)?;
        if self.handoff_only {
            return image_frame_to_handoff(frame)
                .map(ImageStageOutput::Handoff)
                .map(Some);
        }
        let bytes = frame
            .encode(EncodeFormat::Png, 1.0)
            .map_err(|err| Fault::new("invalid_asset", format!("PNG encode failed: {err}")))?;
        Ok(Some(ImageStageOutput::Asset(Asset {
            media_type: "image/png",
            bytes,
        })))
    }

    fn cancel(&mut self) {
        self.active.take();
    }
}

fn config_error(err: impl std::fmt::Display) -> Fault {
    Fault::new(
        "invalid_config",
        format!("Cannot configure staged image model: {err}"),
    )
}

fn device_error(err: impl std::fmt::Display) -> Fault {
    Fault::new(
        "device_unavailable",
        format!("Staged image execution failed: {err}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::Config, coordinator::ModelLoader, native::NativeImages, registry::ModelRegistry,
    };
    use std::fs;

    fn write_tokenizer(path: &Path, token_id: u32) {
        let value = serde_json::json!({
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {"[UNK]": 0, "test": token_id, "other": 3 - token_id},
                "unk_token": "[UNK]"
            }
        });
        fs::write(path, value.to_string()).unwrap();
    }

    #[test]
    fn krea2_preparation_randomizes_omitted_seeds_and_preserves_zero() {
        use vesperforge::{
            image_manifest::{Krea2Layout, Krea2Paths, Krea2Variant},
            protocol::ImageSizeSpec,
        };
        let tokenizer = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "model": {"type":"WordLevel","vocab":{"[UNK]":0,"<|im_start|>":1,"<|im_end|>":2},"unk_token":"[UNK]"},
            "pre_tokenizer": {"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"String":" "},"behavior":"Removed","invert":false},
                {"type":"Split","pattern":{"String":"\n"},"behavior":"Isolated","invert":false},
                {"type":"Punctuation","behavior":"Isolated"}
            ]}
        });
        let model = StagedImage {
            paths: StagedImagePaths::Krea2(Krea2Paths {
                transformer: Default::default(),
                text_encoder: Default::default(),
                tokenizer: Default::default(),
                vae: Default::default(),
                layout: Krea2Layout::Diffusers,
                variant: Krea2Variant::Turbo,
            }),
            disk_fingerprint: None,
            lora_dir: None,
            tokenizer: Tokenizer::from_bytes(tokenizer.to_string()).unwrap(),
            t5_tokenizer: None,
            memory: Memory::default(),
        };
        let mut job = ImageJobSpec::text_to_image("image", "test", ImageSizeSpec::Exact {
            width: 32,
            height: 32,
        });
        let seed = |job: &ImageJobSpec| {
            let (_, _, PreparedStaged::Krea2 { options, .. }) =
                model.prepare(job, &GenerationOptions::default()).unwrap()
            else {
                panic!("expected Krea 2 preparation");
            };
            options.seed
        };
        let first = seed(&job);
        let second = seed(&job);
        assert_ne!(first, second);
        assert_ne!(first, 0);
        assert_ne!(second, 0);
        job.seed = Some(0);
        assert_eq!(seed(&job), 0);
    }

    #[test]
    fn image_checkpoint_refresh_rebuilds_tokenizers_for_each_family() {
        let budget = vesperforge::governor::DualGateBudget::for_host_memory(16 << 30);
        for family in ["moss-image", "anima", "krea2", "h3-image"] {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            let expected = root.join("tokenizer.json");
            let transformer = root.join("transformer");
            let encoder = root.join("text_encoder");
            let vae = root.join("vae");
            for path in [&transformer, &encoder, &vae] {
                fs::create_dir(path).unwrap();
            }
            fs::create_dir(root.join("text_conditioner")).unwrap();
            let t5 = root.join("t5.json");
            write_tokenizer(&expected, 1);
            write_tokenizer(&t5, 1);
            fs::write(
                transformer.join("config.json"),
                match family {
                    "anima" => r#"{"_class_name":"CosmosTransformer3DModel"}"#,
                    "krea2" => r#"{"_class_name":"Krea2Transformer"}"#,
                    _ => "{}",
                },
            )
            .unwrap();
            if family == "h3-image" {
                fs::write(
                    vae.join("config.json"),
                    serde_json::json!({
                        "latents_mean": vec![0.0; 24], "latents_std": vec![1.0; 24],
                    })
                    .to_string(),
                )
                .unwrap();
            }
            let config = Config::parse_toml(&format!(
                "[models.image]\nkind = {family:?}\nresidency_mode = \"staged\"\npath = {root:?}\ntransformer = {transformer:?}\ntext_encoder = {encoder:?}\nvae = {vae:?}\ntokenizer = {expected:?}\nt5_tokenizer = {t5:?}"
            )).unwrap();
            let registry = ModelRegistry::from_config(&config).unwrap();
            let spec = registry.get("image").unwrap();
            let mut images = NativeImages::load(None, Default::default()).unwrap();
            let entry = &config.models["image"];
            if family == "moss-image" {
                images.add_moss_model(&spec, entry, &budget).unwrap();
            } else {
                images.add_staged_model(&spec, entry, &budget).unwrap();
            }
            images.configure_budget(budget, [spec.as_ref()]);
            if family != "moss-image" {
                let mut loader = images.start_load(&spec).unwrap();
                let LoadStep::ReadyImage {
                    device,
                    resident_wired,
                    resident_peak,
                } = loader.advance().unwrap()
                else {
                    panic!("expected an idle image device for {family}");
                };
                assert_eq!((resident_wired, resident_peak), (0, 0));
                assert_eq!(device.resident_memory(), Memory::default());
            }

            let token_ids = |images: &NativeImages| {
                let token = if family == "moss-image" {
                    images.resolve_moss("image").unwrap().1.tokenizer.clone()
                } else {
                    std::sync::Arc::new(
                        images.staged_models.read().unwrap()["image"]
                            .tokenizer
                            .clone(),
                    )
                };
                token.encode("test", false).unwrap().get_ids().to_vec()
            };
            let prepared_before_change = || {
                use crate::backend::{ImageEngineBackend, ImageJob, PreparedImage};
                use vesperforge::protocol::ImageSizeSpec;

                let width = if family == "moss-image" { 256 } else { 32 };
                let job = ImageJob::Generate {
                    model: "image".into(),
                    prompt: "test".into(),
                    negative_prompt: None,
                    size: ImageSizeSpec::Exact {
                        width,
                        height: width,
                    },
                    base: None,
                    mask: None,
                    controls: Vec::new(),
                    references: Vec::new(),
                    strength: None,
                    loras: Vec::new(),
                    post_processors: Vec::new(),
                    seed: None,
                    options: GenerationOptions {
                        cfg: (family == "anima").then_some(1.0),
                        ..Default::default()
                    },
                };
                let PreparedImage::Device(stage) = images.prepare_on_device(job).unwrap() else {
                    panic!("expected an image device stage for {family}");
                };
                stage
            };
            let stale_stage =
                matches!(family, "moss-image" | "anima" | "h3-image").then(prepared_before_change);
            let stale_krea =
                (family == "krea2").then(|| images.staged_models.read().unwrap()["image"].clone());
            assert_eq!(token_ids(&images), [1], "{family}");
            let replacement = root.join("replacement.json");
            write_tokenizer(&replacement, 2);
            fs::rename(&replacement, &expected).unwrap();
            if family == "anima" {
                write_tokenizer(&t5, 2);
            }
            if let Some(stage) = stale_stage {
                let mut device = stage.load_if_single.unwrap()().unwrap();
                let Err(fault) = (stage.start)(device.as_mut()) else {
                    panic!("{family} started against a changed checkpoint");
                };
                assert_eq!(fault.code, "device_unavailable");
                assert_eq!(
                    fault.message,
                    "Image checkpoint changed during request preparation"
                );
            }
            if let Some(model) = stale_krea {
                let StagedImagePaths::Krea2(paths) = &model.paths else {
                    unreachable!()
                };
                let tokens = Krea2PromptTokens {
                    ids: vec![1; 40],
                    prefix_drop: 34,
                    user_token_count: 1,
                };
                let prepared = PreparedStaged::Krea2 {
                    positive: tokens,
                    negative: None,
                    options: Krea2Options::for_variant(paths.variant),
                };
                let Err(fault) = model.start(
                    &mut StagedImageDevice,
                    prepared,
                    32,
                    32,
                    42,
                    model.memory,
                    None,
                    None,
                    &[],
                    false,
                ) else {
                    panic!("Krea 2 started against a changed checkpoint");
                };
                assert_eq!(fault.code, "device_unavailable");
                assert_eq!(
                    fault.message,
                    "Image checkpoint changed during request preparation"
                );
            }
            let mut refreshed = registry.inspect_disk_change("image").unwrap().unwrap();
            assert_ne!(spec.weights_digest, refreshed.weights_digest);
            images.refresh_spec(&mut refreshed, &budget).unwrap();
            images.sync_spec(&refreshed);
            assert_eq!(token_ids(&images), [2], "{family}");
            if family == "h3-image" {
                let stage = prepared_before_change();
                let mut device = stage.load_if_single.unwrap()().unwrap();
                let mut run = (stage.start)(device.as_mut()).unwrap();
                run.cancel();
            }
            if family == "anima" {
                let images = images.staged_models.read().unwrap();
                let t5 = images["image"].t5_tokenizer.as_ref().unwrap();
                assert_eq!(t5.encode("test", false).unwrap().get_ids(), [2]);
            }
        }
    }
    #[test]
    fn moss_refresh_resolves_replacement_components_and_smaller_envelope() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let old_vae = root.join("VAE/flux2-vae.safetensors");
        let new_vae = root.join("VAE/flux2-vae_small.safetensors");
        let dit = root.join("DiffusionModels/moss_image_sft_bf16.safetensors");
        let encoder = root.join("TextEncoders/qwen3.5_9b_bf16.safetensors");
        let tokenizer = root.join("tokenizer.json");
        let new_tokenizer = root.join("tokenizer/tokenizer.json");
        for path in [&old_vae, &dit, &encoder] {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, "weights").unwrap();
        }
        fs::File::options()
            .write(true)
            .open(&old_vae)
            .unwrap()
            .set_len(512 << 20)
            .unwrap();
        write_tokenizer(&tokenizer, 1);
        let config = Config::parse_toml(&format!(
            "[models.image]\nkind = \"moss-image\"\npath = {root:?}",
        ))
        .unwrap();
        let registry = ModelRegistry::from_config(&config).unwrap();
        let spec = registry.get("image").unwrap();
        let budget = vesperforge::governor::DualGateBudget::for_host_memory(16 << 30);
        let mut images = NativeImages::load(None, Default::default()).unwrap();
        images
            .add_moss_model(&spec, &config.models["image"], &budget)
            .unwrap();

        fs::remove_file(old_vae).unwrap();
        fs::write(&new_vae, "weights").unwrap();
        fs::remove_file(tokenizer).unwrap();
        fs::create_dir_all(new_tokenizer.parent().unwrap()).unwrap();
        write_tokenizer(&new_tokenizer, 2);
        let mut refreshed = registry.inspect_disk_change("image").unwrap().unwrap();
        images.refresh_spec(&mut refreshed, &budget).unwrap();
        let model = images.resolve_moss("image").unwrap().1;
        assert_eq!(model.config.vae, new_vae);
        assert_eq!(model.config.tokenizer, new_tokenizer);
        assert_eq!(
            model.tokenizer.encode("test", false).unwrap().get_ids(),
            [2]
        );
        assert_eq!(model.config.lane_wired_bytes, refreshed.full_wired_bytes);
        assert_eq!(model.config.lane_peak_bytes, refreshed.full_peak_bytes);
        assert!(model.config.lane_peak_bytes < spec.full_peak_bytes);
    }
}
