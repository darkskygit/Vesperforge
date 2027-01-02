use super::{
    Asset, Fault, H3_PROMPT_TOKENS, HandoffFrame, HandoffPixels, ImageDetails, ImageDevice,
    ImageFrame, ImageIssue, ImagePipeline, ImageRun, ImageStage, ImageStageOutput, Memory,
    MossLoraLayer, Path, PathBuf, Result, Tokenizer, build_non_upscale_pipeline,
    handoff_to_image_frame, image_frame_to_handoff, image_limits, json, prompt_warning,
    resolve_lora_layers,
};
use crate::{
    backend::GenerationOptions,
    coordinator::{LoadStep, ShardLoader},
    registry::{AnimaDitMeta, DiskFingerprint, LoraFileFingerprint, StagedImagePaths, StagedImageStages},
    text_api::invalid,
};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use vesperforge::{
    anima::{
        ANIMA_DEFAULT_SHIFT, ANIMA_MAX_TEXT_TOKENS, AnimaLoraSpec, AnimaPromptTokens, AnimaRun,
        AnimaRunRequest, AnimaRunStage, encode_anima_prompt_with_stats, load_anima_tokenizer,
    },
    governor::{WiredDemand, WiredLimitArbiter, WiredSlotId},
    h3_cond::{H3ConditioningTokens, encode_bare_text_prompt},
    h3_image::{
        H3_PDD_SIGMAS, H3AdalnPrecomputed, H3Run, H3RunRequest, H3RunStage,
        prepare_h3_adaln_precomputed,
    },
    image_flow::{FlowSampler, FlowSchedule},
    image_job::{EncodeFormat, ImageJobSpec, ProcessorSpec},
    krea2::{
        KREA2_MAX_USER_TOKENS, Krea2DitPrefetcher, Krea2LoraSpec, Krea2Options, Krea2PromptTokens,
        Krea2Run, Krea2RunStage, encode_krea2_prompt_with_stats, load_krea2_tokenizer,
        validate_krea2_options,
    },
};

pub(super) const ANIMA_STEPS: usize = 30;
pub(super) const ANIMA_CFG: f32 = 4.0;
pub(super) const STAGED_MAX_STEPS: usize = 1000;

pub(super) struct Preparation {
    pub width: u32,
    pub height: u32,
    pub prepared: PreparedStaged,
    pub details: ImageDetails,
    pub loras: Vec<MossLoraLayer>,
}

pub(super) struct StagedImage {
    paths: StagedImagePaths,
    disk_fingerprint: Option<DiskFingerprint>,
    lora_dir: Option<PathBuf>,
    tokenizer: Tokenizer,
    t5_tokenizer: Option<Tokenizer>,
    pub(super) memory: Memory,
    stages: StagedImageStages,
    anima_dit: Option<AnimaDitMeta>,
    explicit_wired_override: bool,
    explicit_peak_override: bool,
    explicit_lane_base_bytes: u64,
}

impl StagedImage {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        paths: StagedImagePaths,
        lora_dir: Option<&Path>,
        memory: Memory,
        stages: StagedImageStages,
        disk_fingerprint: Option<DiskFingerprint>,
        anima_dit: Option<AnimaDitMeta>,
        explicit_wired_override: bool,
        explicit_peak_override: bool,
        explicit_lane_base_bytes: u64,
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
                let mut tokenizer = Tokenizer::from_file(file).map_err(config_error)?;
                tokenizer.with_padding(None);
                tokenizer.with_truncation(None).map_err(config_error)?;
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
            stages,
            anima_dit,
            explicit_wired_override,
            explicit_peak_override,
            explicit_lane_base_bytes,
        })
    }

    pub(super) fn anima_paths(&self) -> Option<&vesperforge::image_manifest::AnimaPaths> {
        match &self.paths { StagedImagePaths::Anima(p) => Some(p), _ => None }
    }
    pub(super) fn stages(&self) -> StagedImageStages { self.stages }
    pub(super) fn anima_dit(&self) -> Option<&AnimaDitMeta> { self.anima_dit.as_ref() }
    pub(super) fn explicit_wired_override(&self) -> bool { self.explicit_wired_override }
    pub(super) fn explicit_peak_override(&self) -> bool { self.explicit_peak_override }
    pub(super) fn explicit_lane_base_bytes(&self) -> u64 { self.explicit_lane_base_bytes }

    pub(super) fn krea_defaults(&self) -> Option<Krea2Options> {
        match &self.paths {
            StagedImagePaths::Krea2(paths) => Some(Krea2Options::for_variant(paths.variant)),
            _ => None,
        }
    }

    pub(super) fn lora_dir(&self) -> Option<&Path> {
        match self.paths {
            StagedImagePaths::H3(_) => None,
            _ => self.lora_dir.as_deref(),
        }
    }

    pub(super) fn prepare(
        &self,
        job: &ImageJobSpec,
        options: &GenerationOptions,
        precompute_adaln: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<Preparation> {
        let family = match self.paths {
            StagedImagePaths::Anima(_) => "anima",
            StagedImagePaths::Krea2(_) => "krea2",
            StagedImagePaths::H3(_) => "h3-image",
        };
        if let Some(precision) = options.precision {
            return Err(invalid(format!("Image family {family} does not support precision {precision}")).at("/precision"));
        }
        let caps = image_limits(family);
        if let vesperforge::protocol::ImageSizeSpec::AspectPreset { max_side, .. } = job.size
            && max_side > caps.max_side
        {
            return Err(invalid("Image size exceeds 4096 pixels per side").at("/size"));
        }
        caps.validate(job).map_err(|err| {
            let message = err.to_string();
            let pointer = super::capability_fault(err).pointer;
            invalid(message).at(pointer)
        })?;
        let (width, height) = job.pixels(&caps).map_err(|err| invalid(err.to_string()).at("/size"))?;
        let seed = job.seed.unwrap_or_else(crate::random_seed);
        let mut details = ImageDetails { effective: json!({
            "model": job.model, "width": width, "height": height, "seed": seed,
            "weights_digest": self.disk_fingerprint.as_ref().map(|disk| &disk.weights_digest),
        }), ..Default::default() };
        if let StagedImagePaths::H3(paths) = &self.paths {
            if options
                .steps
                .is_some_and(|steps| steps != H3_PDD_SIGMAS.len() - 1)
            {
                return Err(invalid("MiniMax-H3-Image requires exactly 6 steps").at("/steps"));
            }
            if options.cfg.is_some() || options.sampler.as_deref().is_some_and(|s| s != "pdd") {
                return Err(invalid(
                    "MiniMax-H3-Image uses the fixed PDD sampler without CFG").at(if options.cfg.is_some() { "/cfg" } else { "/sampler" },
                    ),
                );
            }
            let tokens = encode_bare_text_prompt(&self.tokenizer, &job.prompt)
                .map_err(|err| invalid(err.to_string()).at("/prompt"))?;
            if tokens.token_ids.len() > H3_PROMPT_TOKENS {
                return Err(invalid(
                    "MiniMax-H3-Image accepts at most 4096 prompt tokens").at("/prompt"),
                );
            }
            let adaln_precomputed = if precompute_adaln {
                if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                    return Err(Fault::new(
                        "request_cancelled",
                        "The image job was cancelled",
                    ));
                }
                match prepare_h3_adaln_precomputed(&paths.transformer, cancel) {
                    Ok(pre) => pre,
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {
                        return Err(Fault::new(
                            "request_cancelled",
                            "The image job was cancelled",
                        ));
                    }
                    Err(_) => None,
                }
            } else {
                None
            };
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Err(Fault::new(
                    "request_cancelled",
                    "The image job was cancelled",
                ));
            }
            details.effective["steps"] = json!(H3_PDD_SIGMAS.len() - 1);
            details.effective["cfg"] = serde_json::Value::Null;
            details.effective["sampler"] = json!("pdd");
            details.effective["prompt_tokens"] = json!(tokens.token_ids.len());
            details.effective["max_prompt_tokens"] = json!(H3_PROMPT_TOKENS);
            return Ok(Preparation {
                width,
                height,
                prepared: PreparedStaged::H3 {
                    tokens,
                    adaln_precomputed,
                },
                details,
                loras: Vec::new(),
            });
        }

        if options
            .steps
            .is_some_and(|steps| !(1..=STAGED_MAX_STEPS).contains(&steps))
        {
            return Err(invalid(format!("Steps must be between 1 and {STAGED_MAX_STEPS}")).at("/steps"));
        }
        let sampler = options
            .sampler
            .as_deref()
            .map(FlowSampler::parse)
            .transpose()
            .map_err(|err| invalid(err).at("/sampler"))?
            .unwrap_or(FlowSampler::Euler);
        let loras = resolve_lora_layers(&job.loras, self.lora_dir.as_deref())
            .map_err(|fault| fault.at("/loras"))?;
        let negative_prompt = job.negative_prompt.as_deref().unwrap_or("");
        let cfg;
        let steps;
        let limit;
        let negative_used;
        let prepared = match &self.paths {
            StagedImagePaths::Anima(_) => {
                cfg = options.cfg.unwrap_or(ANIMA_CFG);
                steps = options.steps.unwrap_or(ANIMA_STEPS);
                limit = ANIMA_MAX_TEXT_TOKENS;
                negative_used = (cfg - 1.0).abs() > 1e-6;
                if !cfg.is_finite() || cfg < 0.0 {
                    return Err(invalid("Anima CFG must be finite and non-negative").at("/cfg"));
                }
                let t5 = self.t5_tokenizer.as_ref().ok_or_else(Fault::internal)?;
                let mut encode = |prompt: &str, pointer: &str| -> Result<_> {
                    let stats = encode_anima_prompt_with_stats(&self.tokenizer, t5, prompt)
                        .map_err(|err| invalid(err.to_string()).at(pointer))?;
                    let count = stats.qwen_original_tokens.max(stats.t5_original_tokens);
                    prompt_warning(&mut details, pointer, stats.kept_byte_len, limit);
                    if pointer == "/prompt" {
                        details.effective["prompt_tokens"] = json!(count);
                    }
                    Ok(stats.tokens)
                };
                PreparedStaged::Anima {
                    positive: encode(&job.prompt, "/prompt")?,
                    negative: negative_used.then(|| encode(negative_prompt, "/negative_prompt")).transpose()?,
                    sampler,
                    steps,
                    cfg,
                    loras: loras
                        .iter()
                        .map(|l| AnimaLoraSpec {
                            path: PathBuf::from(&l.path),
                            scale: l.scale,
                        })
                        .collect(),
                    lora_fingerprints: Vec::new(),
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
                        .iter()
                        .map(|l| Krea2LoraSpec {
                            path: PathBuf::from(&l.path),
                            scale: l.scale,
                        })
                        .collect(),
                    ..defaults
                };
                let guidance = validate_krea2_options(&options)
                    .map_err(|err| invalid(err.to_string()).at("/cfg"))?;
                cfg = options.cfg;
                steps = options.steps;
                limit = KREA2_MAX_USER_TOKENS;
                negative_used = guidance > 0.0;
                let mut encode = |prompt: &str, pointer: &str| -> Result<_> {
                    let stats = encode_krea2_prompt_with_stats(&self.tokenizer, prompt)
                        .map_err(|err| invalid(err.to_string()).at(pointer))?;
                    prompt_warning(&mut details, pointer, stats.kept_byte_len, limit);
                    if pointer == "/prompt" {
                        details.effective["prompt_tokens"] = json!(stats.original_user_tokens);
                    }
                    Ok(stats.tokens)
                };
                PreparedStaged::Krea2 {
                    positive: encode(&job.prompt, "/prompt")?,
                    negative: negative_used.then(|| encode(negative_prompt, "/negative_prompt")).transpose()?,
                    options,
                }
            }
            StagedImagePaths::H3(_) => unreachable!(),
        };
        if job.negative_prompt.is_some() && !negative_used {
            details.warnings.push(ImageIssue {
                pointer: "/negative_prompt".into(),
                severity: "warning",
                code: "negative_ignored_at_cfg",
                message: "Negative prompt has no effect at this CFG value".into(),
                kept_byte_len: None,
            });
        }
        details.effective["steps"] = json!(steps);
        details.effective["cfg"] = json!(cfg);
        details.effective["sampler"] = json!(sampler.as_str());
        details.effective["max_prompt_tokens"] = json!(limit);
        Ok(Preparation { width, height, prepared, details, loras })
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
                    lora_fingerprints,
                },
            ) => {
                for fp in &lora_fingerprints {
                    fp.verify().map_err(|err| Fault::new("model_changed", err))?;
                }
                AnimaRun::new(&AnimaRunRequest {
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
                    manage_cache_limit: true,
                })
                .map(|run| NativeRun::Anima {
                    run,
                    denoise_steps: steps as u32,
                })
            }
            (
                StagedImagePaths::Krea2(paths),
                PreparedStaged::Krea2 {
                    positive,
                    negative,
                    options,
                },
            ) => Krea2Run::from_tokens(paths, &positive, negative.as_ref(), None, &options).map(
                |run| NativeRun::Krea2 {
                    run,
                    transformer_path: paths.transformer.clone(),
                    prefetch: None,
                },
            ),
            (
                StagedImagePaths::H3(paths),
                PreparedStaged::H3 {
                    tokens,
                    adaln_precomputed,
                },
            ) => H3Run::new(&H3RunRequest {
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
                adaln_precomputed: adaln_precomputed.as_ref(),
            })
            .map(NativeRun::H3),
            _ => return Err(Fault::internal()),
        }
        .map_err(device_error)?;
        super::require_unchanged_image(self.disk_fingerprint.as_ref())?;
        Ok(Box::new(StagedRun {
            active: Some((run, slot)),
            cancel: Arc::new(AtomicBool::new(false)),
            wake: Arc::new(Mutex::new(None)),
            progress: (ImageStage::EncodingPrompt, 0, 0),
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
        lora_fingerprints: Vec<LoraFileFingerprint>,
    },
    Krea2 {
        positive: Krea2PromptTokens,
        negative: Option<Krea2PromptTokens>,
        options: Krea2Options,
    },
    H3 {
        tokens: H3ConditioningTokens,
        adaln_precomputed: Option<H3AdalnPrecomputed>,
    },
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
        let _ = WiredLimitArbiter::global().retire_slot(self.0);
    }
}

enum NativeRun {
    Anima {
        run: AnimaRun,
        denoise_steps: u32,
    },
    Krea2 {
        run: Krea2Run,
        transformer_path: PathBuf,
        prefetch: Option<Krea2DitPrefetcher>,
    },
    H3(H3Run),
}

impl NativeRun {
    fn waiting_io(&self) -> bool {
        match self {
            Self::Krea2 { prefetch: Some(prefetch), .. } => prefetch.is_waiting_io(),
            _ => false,
        }
    }

    fn cancel_io(&mut self) {
        if let Self::Krea2 { prefetch, .. } = self
            && let Some(active) = prefetch.take()
        {
            active.cancel();
        }
    }

    fn advance(
        &mut self,
        cancel: &Arc<AtomicBool>,
        wake: &Arc<Mutex<Option<Arc<dyn Fn() + Send + Sync>>>>,
    ) -> Result<Option<(ImageStage, u32, u32, bool)>> {
        let stage = |encoding, denoising| {
            if encoding { ImageStage::EncodingPrompt }
            else if denoising { ImageStage::Denoising }
            else { ImageStage::DecodingVae }
        };
        match self {
            Self::Anima { run, denoise_steps } => run
                .advance()
                .map(|step| {
                    let pre_denoise = matches!(
                        step.stage,
                        AnimaRunStage::EncodeText
                            | AnimaRunStage::EncodeConditioner
                            | AnimaRunStage::PrepareDit
                            | AnimaRunStage::WarmResidentDit
                    );
                    let (step_index, total_steps) = if pre_denoise {
                        (0, *denoise_steps)
                    } else {
                        (step.step_index as u32, step.total_steps as u32)
                    };
                    Some((
                        stage(pre_denoise, step.stage == AnimaRunStage::DenoiseStep),
                        step_index,
                        total_steps,
                        step.done,
                    ))
                })
                .map_err(device_error),
            Self::Krea2 {
                run,
                transformer_path,
                prefetch,
            } => {
                if run.next_stage() == Krea2RunStage::WarmResidentDit {
                    let prefetcher = prefetch.get_or_insert_with(|| {
                        let resident = run.receipt().resident_dit_layers.max(0) as u32;
                        Krea2DitPrefetcher::spawn(
                            transformer_path.clone(),
                            resident,
                            cancel.clone(),
                            wake.clone(),
                        )
                    });
                    if let Some(next_block) = prefetcher.try_take_next() {
                        let block = next_block.map_err(device_error)?;
                        let step = run
                            .warm_dit_layer(block.layer_index, &block.tensors)
                            .map_err(device_error)?;
                        drop(block);
                        if run.next_stage() != Krea2RunStage::WarmResidentDit {
                            prefetch.take();
                        }
                        return Ok(Some((
                            ImageStage::EncodingPrompt,
                            step.step_index,
                            step.total_steps,
                            step.done,
                        )));
                    }
                    if !prefetcher.is_finished() {
                        return Ok(None);
                    }
                    prefetch.take();
                }
                let step = run.advance().map_err(device_error)?;
                if step.stage == Krea2RunStage::PrepareDit
                    && run.next_stage() == Krea2RunStage::WarmResidentDit
                    && prefetch.is_none()
                {
                    let resident = run.receipt().resident_dit_layers.max(0) as u32;
                    *prefetch = Some(Krea2DitPrefetcher::spawn(
                        transformer_path.clone(),
                        resident,
                        cancel.clone(),
                        wake.clone(),
                    ));
                }
                Ok(Some((
                    stage(
                        matches!(
                            step.stage,
                            Krea2RunStage::EncodeText
                                | Krea2RunStage::PrepareDit
                                | Krea2RunStage::WarmResidentDit
                        ),
                        step.stage == Krea2RunStage::DenoiseStep,
                    ),
                    step.step_index,
                    step.total_steps,
                    step.done,
                )))
            }
            Self::H3(run) => run
                .advance()
                .map(|step| {
                    Some((
                        stage(
                            matches!(
                                step.stage,
                                H3RunStage::EncodeText
                                    | H3RunStage::PrepareDit
                                    | H3RunStage::WarmResidentDit
                            ),
                            step.stage == H3RunStage::DenoiseStep,
                        ),
                        step.step_index,
                        step.total_steps,
                        step.done,
                    ))
                })
                .map_err(device_error),
        }
    }

    fn take_frame(&mut self) -> Result<HandoffFrame> {
        let (width, height, data) = match self {
            Self::Anima { run, .. } => run.take_rgb8(),
            Self::Krea2 { run, .. } => run.take_rgb8().map(|f| (f.width, f.height, f.rgb_u8)),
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
    cancel: Arc<AtomicBool>,
    wake: Arc<Mutex<Option<Arc<dyn Fn() + Send + Sync>>>>,
    progress: (ImageStage, u32, u32),
    pipeline: ImagePipeline,
    handoff_only: bool,
}

impl ImageRun for StagedRun {
    fn step_progress(&self) -> Option<(u32, u32)> {
        Some((self.progress.1, self.progress.2))
    }

    fn stage(&self) -> ImageStage {
        self.progress.0
    }

    fn waiting_io(&self) -> bool {
        if self.cancel.load(Ordering::Acquire) {
            return false;
        }
        self.active
            .as_ref()
            .is_some_and(|(run, _)| run.waiting_io())
    }

    fn set_wake(&mut self, wake: Arc<dyn Fn() + Send + Sync>) {
        *self.wake.lock().unwrap() = Some(wake);
    }

    fn advance(&mut self) -> Result<Option<Asset>> {
        match self.advance_stage()? {
            Some(ImageStageOutput::Asset(asset)) => Ok(Some(asset)),
            Some(ImageStageOutput::Handoff(_)) => Err(Fault::internal()),
            None => Ok(None),
        }
    }

    fn advance_stage(&mut self) -> Result<Option<ImageStageOutput>> {
        if self.cancel.load(Ordering::Acquire) {
            return Err(Fault::new(
                "request_cancelled",
                "The image job was cancelled",
            ));
        }
        let (run, _) = self.active.as_mut().ok_or_else(Fault::internal)?;
        let Some((stage, step, total, done)) = run.advance(&self.cancel, &self.wake)? else {
            return Ok(None);
        };
        self.progress = (stage, step, total);
        if !done {
            return Ok(None);
        }
        let frame = run.take_frame()?;
        let (mut finished, slot) = self.active.take().ok_or_else(Fault::internal)?;
        finished.cancel_io();
        drop(finished);
        drop(slot);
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
        self.cancel.store(true, Ordering::Release);
        if let Some((mut run, slot)) = self.active.take() {
            run.cancel_io();
            drop(run);
            drop(slot);
        }
    }
}

impl Drop for StagedRun {
    fn drop(&mut self) {
        self.cancel();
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
            stages: StagedImageStages::default(),
            anima_dit: None,
            explicit_wired_override: false,
            explicit_peak_override: false,
            explicit_lane_base_bytes: 0,
        };
        let mut job = ImageJobSpec::text_to_image("image", "test", ImageSizeSpec::Exact {
            width: 32,
            height: 32,
        });
        let seed = |job: &ImageJobSpec| {
            let PreparedStaged::Krea2 { options, .. } =
                model.prepare(job, &GenerationOptions::default(), true, None).unwrap()
                .prepared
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
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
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

    struct SynthTensor {
        name: String,
        dtype: &'static str,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    fn lcg_next(state: &mut u32) -> f32 {
        *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let u = (*state >> 8) as f32 / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    fn f32_to_bf16_bytes(val: f32) -> [u8; 2] {
        let bits = val.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7fff + lsb);
        ((rounded >> 16) as u16).to_le_bytes()
    }

    fn make_f32_tensor(
        name: impl Into<String>,
        shape: Vec<usize>,
        seed: &mut u32,
        scale: f32,
        bias: f32,
    ) -> SynthTensor {
        let numel: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(numel * 4);
        for _ in 0..numel {
            let v = bias + lcg_next(seed) * scale;
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        SynthTensor {
            name: name.into(),
            dtype: "F32",
            shape,
            bytes,
        }
    }

    fn make_bf16_tensor(
        name: impl Into<String>,
        shape: Vec<usize>,
        seed: &mut u32,
        scale: f32,
        bias: f32,
    ) -> SynthTensor {
        let numel: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(numel * 2);
        for _ in 0..numel {
            let v = bias + lcg_next(seed) * scale;
            bytes.extend_from_slice(&f32_to_bf16_bytes(v));
        }
        SynthTensor {
            name: name.into(),
            dtype: "BF16",
            shape,
            bytes,
        }
    }

    fn write_safetensors_file(path: &Path, tensors: &[SynthTensor]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for t in tensors {
            let end = offset + t.bytes.len();
            header.insert(
                t.name.clone(),
                serde_json::json!({
                    "dtype": t.dtype,
                    "shape": t.shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let header_str = serde_json::Value::Object(header).to_string();
        let header_bytes = header_str.as_bytes();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(header_bytes);
        for t in tensors {
            out.extend_from_slice(&t.bytes);
        }
        fs::write(path, out).unwrap();
    }

    fn write_synthetic_krea2_checkpoint(root: &Path, dit_layers: usize) -> vesperforge::image_manifest::Krea2Paths {
        use vesperforge::image_manifest::{Krea2Layout, Krea2Paths, Krea2Variant};

        let te_dir = root.join("te");
        fs::create_dir_all(&te_dir).unwrap();
        fs::write(
            te_dir.join("config.json"),
            r#"{"text_config":{"num_hidden_layers":36,"hidden_size":256,"intermediate_size":256,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":128,"rope_theta":5000000,"rms_norm_eps":1e-6,"rope_scaling":{"mrope_section":[24,20,20]}}}"#,
        )
        .unwrap();

        let mut seed = 9100u32;
        let te_h = 256usize;
        let mut te_tensors = Vec::new();
        let r = "model.language_model.";
        te_tensors.push(make_bf16_tensor(format!("{r}embed_tokens.weight"), vec![16, te_h], &mut seed, 0.05, 0.0));
        for i in 0..35usize {
            let l = format!("{r}layers.{i}");
            te_tensors.push(make_bf16_tensor(format!("{l}.input_layernorm.weight"), vec![te_h], &mut seed, 0.02, 1.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.self_attn.q_proj.weight"), vec![256, te_h], &mut seed, 0.02, 0.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.self_attn.k_proj.weight"), vec![128, te_h], &mut seed, 0.02, 0.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.self_attn.v_proj.weight"), vec![128, te_h], &mut seed, 0.02, 0.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.self_attn.o_proj.weight"), vec![te_h, 256], &mut seed, 0.02, 0.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.self_attn.q_norm.weight"), vec![128], &mut seed, 0.02, 1.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.self_attn.k_norm.weight"), vec![128], &mut seed, 0.02, 1.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.post_attention_layernorm.weight"), vec![te_h], &mut seed, 0.02, 1.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.mlp.gate_proj.weight"), vec![256, te_h], &mut seed, 0.02, 0.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.mlp.up_proj.weight"), vec![256, te_h], &mut seed, 0.02, 0.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.mlp.down_proj.weight"), vec![te_h, 256], &mut seed, 0.02, 0.0));
        }
        write_safetensors_file(&te_dir.join("model.safetensors"), &te_tensors);

        let dit_path = root.join("dit.safetensors");
        let d = 512usize;
        let qd = 512usize;
        let kvd = 128usize;
        let ff = 512usize;
        let td = 256usize;
        let pdim = 64usize;
        let pfx = "model.diffusion_model.";
        let mut dit_tensors = Vec::new();
        fn add_lin(
            out: &mut Vec<SynthTensor>,
            pfx: &str,
            name: &str,
            n: usize,
            k: usize,
            bias: bool,
            seed: &mut u32,
        ) {
            out.push(make_bf16_tensor(format!("{pfx}{name}.weight"), vec![n, k], seed, 0.02, 0.0));
            if bias {
                out.push(make_bf16_tensor(format!("{pfx}{name}.bias"), vec![n], seed, 0.01, 0.0));
            }
        }
        add_lin(&mut dit_tensors, pfx, "first", d, pdim, true, &mut seed);
        add_lin(&mut dit_tensors, pfx, "tmlp.0", d, 256, true, &mut seed);
        add_lin(&mut dit_tensors, pfx, "tmlp.2", d, d, true, &mut seed);
        add_lin(&mut dit_tensors, pfx, "tproj.1", 6 * d, d, true, &mut seed);
        dit_tensors.push(make_f32_tensor(format!("{pfx}txtmlp.0.scale"), vec![td], &mut seed, 0.02, 0.0));
        add_lin(&mut dit_tensors, pfx, "txtmlp.1", d, td, true, &mut seed);
        add_lin(&mut dit_tensors, pfx, "txtmlp.3", d, d, true, &mut seed);
        dit_tensors.push(make_f32_tensor(format!("{pfx}last.norm.scale"), vec![d], &mut seed, 0.02, 0.0));
        dit_tensors.push(make_f32_tensor(format!("{pfx}last.modulation.lin"), vec![2, d], &mut seed, 0.04, 0.0));
        add_lin(&mut dit_tensors, pfx, "last.linear", pdim, d, true, &mut seed);
        for group in ["txtfusion.layerwise_blocks", "txtfusion.refiner_blocks"] {
            for i in 0..2usize {
                let p = format!("{group}.{i}");
                dit_tensors.push(make_f32_tensor(format!("{pfx}{p}.prenorm.scale"), vec![td], &mut seed, 0.02, 0.0));
                dit_tensors.push(make_f32_tensor(format!("{pfx}{p}.postnorm.scale"), vec![td], &mut seed, 0.02, 0.0));
                dit_tensors.push(make_f32_tensor(format!("{pfx}{p}.attn.qknorm.qnorm.scale"), vec![128], &mut seed, 0.02, 0.0));
                dit_tensors.push(make_f32_tensor(format!("{pfx}{p}.attn.qknorm.knorm.scale"), vec![128], &mut seed, 0.02, 0.0));
                add_lin(&mut dit_tensors, pfx, &format!("{p}.attn.wq"), td, td, false, &mut seed);
                add_lin(&mut dit_tensors, pfx, &format!("{p}.attn.wk"), td, td, false, &mut seed);
                add_lin(&mut dit_tensors, pfx, &format!("{p}.attn.wv"), td, td, false, &mut seed);
                add_lin(&mut dit_tensors, pfx, &format!("{p}.attn.gate"), td, td, false, &mut seed);
                add_lin(&mut dit_tensors, pfx, &format!("{p}.attn.wo"), td, td, false, &mut seed);
                add_lin(&mut dit_tensors, pfx, &format!("{p}.mlp.gate"), td, td, false, &mut seed);
                add_lin(&mut dit_tensors, pfx, &format!("{p}.mlp.up"), td, td, false, &mut seed);
                add_lin(&mut dit_tensors, pfx, &format!("{p}.mlp.down"), td, td, false, &mut seed);
            }
        }
        dit_tensors.push(make_bf16_tensor(format!("{pfx}txtfusion.projector.weight"), vec![1, 12], &mut seed, 0.1, 0.0));
        for i in 0..dit_layers {
            let p = format!("blocks.{i}");
            dit_tensors.push(make_f32_tensor(format!("{pfx}{p}.prenorm.scale"), vec![d], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_f32_tensor(format!("{pfx}{p}.postnorm.scale"), vec![d], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_f32_tensor(format!("{pfx}{p}.attn.qknorm.qnorm.scale"), vec![128], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_f32_tensor(format!("{pfx}{p}.attn.qknorm.knorm.scale"), vec![128], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_f32_tensor(format!("{pfx}{p}.mod.lin"), vec![6 * d], &mut seed, 0.04, 0.0));
            add_lin(&mut dit_tensors, pfx, &format!("{p}.attn.wq"), qd, d, false, &mut seed);
            add_lin(&mut dit_tensors, pfx, &format!("{p}.attn.wk"), kvd, d, false, &mut seed);
            add_lin(&mut dit_tensors, pfx, &format!("{p}.attn.wv"), kvd, d, false, &mut seed);
            add_lin(&mut dit_tensors, pfx, &format!("{p}.attn.gate"), qd, d, false, &mut seed);
            add_lin(&mut dit_tensors, pfx, &format!("{p}.attn.wo"), d, qd, false, &mut seed);
            add_lin(&mut dit_tensors, pfx, &format!("{p}.mlp.gate"), ff, d, false, &mut seed);
            add_lin(&mut dit_tensors, pfx, &format!("{p}.mlp.up"), ff, d, false, &mut seed);
            add_lin(&mut dit_tensors, pfx, &format!("{p}.mlp.down"), d, ff, false, &mut seed);
        }
        write_safetensors_file(&dit_path, &dit_tensors);

        let vae_path = root.join("vae.safetensors");
        let chs = [32usize, 32, 16, 8];
        let mut vae_tensors = Vec::new();
        fn add_conv3d(
            out: &mut Vec<SynthTensor>,
            p: &str,
            oc: usize,
            ic: usize,
            kh: usize,
            kw: usize,
            seed: &mut u32,
        ) {
            out.push(make_f32_tensor(format!("{p}.weight"), vec![oc, ic, 1, kh, kw], seed, 0.02, 0.0));
            out.push(make_f32_tensor(format!("{p}.bias"), vec![oc], seed, 0.01, 0.0));
        }
        fn add_res(
            out: &mut Vec<SynthTensor>,
            p: &str,
            ic: usize,
            oc: usize,
            seed: &mut u32,
        ) {
            out.push(make_f32_tensor(format!("{p}.norm1.gamma"), vec![ic, 1, 1, 1], seed, 0.05, 1.0));
            add_conv3d(out, &format!("{p}.conv1"), oc, ic, 3, 3, seed);
            out.push(make_f32_tensor(format!("{p}.norm2.gamma"), vec![oc, 1, 1, 1], seed, 0.05, 1.0));
            add_conv3d(out, &format!("{p}.conv2"), oc, oc, 3, 3, seed);
            if ic != oc {
                add_conv3d(out, &format!("{p}.conv_shortcut"), oc, ic, 1, 1, seed);
            }
        }
        add_conv3d(&mut vae_tensors, "post_quant_conv", 16, 16, 1, 1, &mut seed);
        add_conv3d(&mut vae_tensors, "decoder.conv_in", chs[0], 16, 3, 3, &mut seed);
        add_res(&mut vae_tensors, "decoder.mid_block.resnets.0", chs[0], chs[0], &mut seed);
        vae_tensors.push(make_f32_tensor("decoder.mid_block.attentions.0.norm.gamma", vec![chs[0], 1, 1], &mut seed, 0.05, 1.0));
        vae_tensors.push(make_f32_tensor("decoder.mid_block.attentions.0.to_qkv.weight", vec![3 * chs[0], chs[0], 1, 1], &mut seed, 0.02, 0.0));
        vae_tensors.push(make_f32_tensor("decoder.mid_block.attentions.0.to_qkv.bias", vec![3 * chs[0]], &mut seed, 0.01, 0.0));
        vae_tensors.push(make_f32_tensor("decoder.mid_block.attentions.0.proj.weight", vec![chs[0], chs[0], 1, 1], &mut seed, 0.02, 0.0));
        vae_tensors.push(make_f32_tensor("decoder.mid_block.attentions.0.proj.bias", vec![chs[0]], &mut seed, 0.01, 0.0));
        add_res(&mut vae_tensors, "decoder.mid_block.resnets.1", chs[0], chs[0], &mut seed);
        let mut cur = chs[0];
        for (st, &target) in chs.iter().enumerate() {
            for r in 0..3usize {
                add_res(&mut vae_tensors, &format!("decoder.up_blocks.{st}.resnets.{r}"), cur, target, &mut seed);
                cur = target;
            }
            if st < 3 {
                let up = format!("decoder.up_blocks.{st}.upsamplers.0.resample.1");
                vae_tensors.push(make_f32_tensor(format!("{up}.weight"), vec![cur / 2, cur, 3, 3], &mut seed, 0.02, 0.0));
                vae_tensors.push(make_f32_tensor(format!("{up}.bias"), vec![cur / 2], &mut seed, 0.01, 0.0));
                cur /= 2;
            }
        }
        vae_tensors.push(make_f32_tensor("decoder.norm_out.gamma", vec![8, 1, 1, 1], &mut seed, 0.05, 1.0));
        add_conv3d(&mut vae_tensors, "decoder.conv_out", 3, 8, 3, 3, &mut seed);
        write_safetensors_file(&vae_path, &vae_tensors);

        let tok_path = root.join("tokenizer.json");
        write_tokenizer(&tok_path, 1);

        Krea2Paths {
            transformer: dit_path,
            text_encoder: te_dir,
            tokenizer: tok_path,
            vae: vae_path,
            layout: Krea2Layout::SingleFile,
            variant: Krea2Variant::Turbo,
        }
    }

    fn synth_krea2_tokens() -> Krea2PromptTokens {
        Krea2PromptTokens {
            ids: vec![1, 2, 3, 4, 5, 6],
            prefix_drop: 2,
            user_token_count: 4,
        }
    }

    fn synth_krea2_options(dump: Option<PathBuf>) -> Krea2Options {
        let mut opts = Krea2Options::for_variant(vesperforge::image_manifest::Krea2Variant::Turbo);
        opts.width = 32;
        opts.height = 32;
        opts.steps = 1;
        opts.cfg = 1.0;
        opts.seed = 42;
        opts.dump_stages = dump;
        opts
    }

    #[test]
    fn staged_image_warm_resident_dit_yields_per_layer_slice() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let dir = tempfile::tempdir().unwrap();
        let paths = write_synthetic_krea2_checkpoint(dir.path(), 4);
        let tokens = synth_krea2_tokens();
        let opts = synth_krea2_options(None);

        let mut run = Krea2Run::from_tokens(&paths, &tokens, None, None, &opts).unwrap();
        let mut encode_ticks = 0usize;
        while run.next_stage() == Krea2RunStage::EncodeText {
            let step = run.advance().unwrap();
            assert_eq!(step.stage, Krea2RunStage::EncodeText);
            encode_ticks += 1;
        }
        assert!(encode_ticks > 1, "EncodeText must yield across multiple slices");

        let prep = run.advance().unwrap();
        assert_eq!(prep.stage, Krea2RunStage::PrepareDit);
        assert_eq!(run.next_stage(), Krea2RunStage::WarmResidentDit);
        assert_eq!(run.resident_layers_materialized().unwrap(), (0, 4));

        let cancel = Arc::new(AtomicBool::new(false));
        let wake = Arc::new(Mutex::new(None));
        let prefetcher = Krea2DitPrefetcher::spawn(paths.transformer.clone(), 4, cancel, wake);
        let mut warm_ticks = 0u32;
        while run.next_stage() == Krea2RunStage::WarmResidentDit {
            let block = loop {
                if let Some(next) = prefetcher.try_take_next() {
                    break next.unwrap();
                }
                std::thread::yield_now();
            };
            let step = run.warm_dit_layer(block.layer_index, &block.tensors).unwrap();
            assert_eq!(step.stage, Krea2RunStage::WarmResidentDit);
            warm_ticks += 1;
            assert_eq!(
                run.resident_layers_materialized().unwrap(),
                (warm_ticks as i32, 4)
            );
        }
        assert_eq!(warm_ticks, 4);
        assert_eq!(run.next_stage(), Krea2RunStage::DenoiseStep);
        assert_eq!(run.resident_layers_materialized().unwrap(), (4, 4));
    }

    #[test]
    fn staged_image_yield_releases_cache_ceiling_lease() {
        use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
        use vesperforge::governor::{LimitBackend, UnloadBarrierSnapshot, WiredDemand, WiredLimitArbiter};
        use vesperforge::krea2::KREA2_LOAD_CACHE_CEILING_BYTES;

        struct IsolatedBackend {
            wired: AtomicU64,
            cache: Arc<AtomicU64>,
            ceiling_hits: Arc<AtomicU64>,
        }
        impl LimitBackend for IsolatedBackend {
            fn exchange_wired_limit(&self, requested: u64) -> std::result::Result<u64, String> {
                Ok(self.wired.swap(requested, AtomicOrdering::AcqRel))
            }
            fn exchange_cache_limit(&self, requested: u64) -> std::result::Result<u64, String> {
                if requested == KREA2_LOAD_CACHE_CEILING_BYTES {
                    self.ceiling_hits.fetch_add(1, AtomicOrdering::Relaxed);
                }
                Ok(self.cache.swap(requested, AtomicOrdering::AcqRel))
            }
            fn purge_tls_caches(&self) {}
            fn sync_all_streams(&self) -> std::result::Result<(), String> {
                Ok(())
            }
            fn clear_cache(&self) -> std::result::Result<(), String> {
                Ok(())
            }
            fn memory_counters(&self) -> Option<UnloadBarrierSnapshot> {
                Some(UnloadBarrierSnapshot::default())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let paths = write_synthetic_krea2_checkpoint(dir.path(), 2);
        let tokens = synth_krea2_tokens();
        let opts = synth_krea2_options(None);

        let outer_cache = 2u64 << 30;
        let cache = Arc::new(AtomicU64::new(outer_cache));
        let ceiling_hits = Arc::new(AtomicU64::new(0));
        let arbiter = WiredLimitArbiter::with_backend(
            IsolatedBackend {
                wired: AtomicU64::new(32u64 << 30),
                cache: cache.clone(),
                ceiling_hits: ceiling_hits.clone(),
            },
            None,
            None,
        );
        let _outer = arbiter
            .lease(WiredDemand {
                cache_limit_bytes: Some(outer_cache),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(cache.load(AtomicOrdering::Acquire), outer_cache);

        let mut run = Krea2Run::from_tokens(&paths, &tokens, None, None, &opts).unwrap();
        let mut encode_ticks = 0u64;
        while run.next_stage() == Krea2RunStage::EncodeText {
            let hits_before = ceiling_hits.load(AtomicOrdering::Relaxed);
            run.advance_with_arbiter(&arbiter).unwrap();
            assert!(
                ceiling_hits.load(AtomicOrdering::Relaxed) >= hits_before + 1,
                "EncodeText tick must acquire 512 MiB cache ceiling lease"
            );
            assert_eq!(
                cache.load(AtomicOrdering::Acquire),
                outer_cache,
                "EncodeText yield must restore outer cache ceiling"
            );
            encode_ticks += 1;
        }
        assert!(encode_ticks > 1);

        let prep = run.advance_with_arbiter(&arbiter).unwrap();
        assert_eq!(prep.stage, Krea2RunStage::PrepareDit);
        assert_eq!(
            cache.load(AtomicOrdering::Acquire),
            outer_cache,
            "PrepareDit yield must restore outer cache ceiling"
        );
        assert!(ceiling_hits.load(AtomicOrdering::Relaxed) >= 1);

        let hits_before_warm = ceiling_hits.load(AtomicOrdering::Relaxed);
        while run.next_stage() == Krea2RunStage::WarmResidentDit {
            let step = run.advance_with_arbiter(&arbiter).unwrap();
            assert_eq!(step.stage, Krea2RunStage::WarmResidentDit);
            assert_eq!(
                cache.load(AtomicOrdering::Acquire),
                outer_cache,
                "WarmResidentDit yield must restore outer cache ceiling"
            );
        }
        assert!(ceiling_hits.load(AtomicOrdering::Relaxed) >= hits_before_warm + 2);
    }

    #[test]
    fn staged_image_abort_mid_flight_cancels_io_and_retires_wired_slot() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let dir = tempfile::tempdir().unwrap();
        let paths = write_synthetic_krea2_checkpoint(dir.path(), 3);
        let tokens = synth_krea2_tokens();
        let opts = synth_krea2_options(None);

        // Case A: abort while gated in WaitingIo on background pread without blocking.
        {
            let before_slots = WiredLimitArbiter::global().active_slot_count();
            let slot = StagedWiredSlot(
                WiredLimitArbiter::global()
                    .acquire_slot(WiredDemand {
                        resident_wired_bytes: 64 << 20,
                        target_wired_bytes: None,
                        cache_limit_bytes: None,
                    })
                    .unwrap(),
            );
            assert_eq!(
                WiredLimitArbiter::global().active_slot_count(),
                before_slots + 1
            );

            let (entered_tx, entered_rx) = std::sync::mpsc::channel();
            let (release_tx, release_rx) = std::sync::mpsc::channel();
            let cancel = Arc::new(AtomicBool::new(false));
            let wake = Arc::new(Mutex::new(None));
            let prefetcher = Krea2DitPrefetcher::spawn_with_hook(
                paths.transformer.clone(),
                3,
                cancel.clone(),
                wake.clone(),
                Some(Box::new(move |_| {
                    let _ = entered_tx.send(());
                    let _ = release_rx.recv();
                })),
            );
            entered_rx.recv().unwrap();

            let native = NativeRun::Krea2 {
                run: Krea2Run::from_tokens(&paths, &tokens, None, None, &opts).unwrap(),
                transformer_path: paths.transformer.clone(),
                prefetch: Some(prefetcher),
            };
            let mut staged = StagedRun {
                active: Some((native, slot)),
                cancel: cancel.clone(),
                wake,
                progress: (ImageStage::EncodingPrompt, 0, 0),
                pipeline: ImagePipeline::default(),
                handoff_only: false,
            };
            assert!(staged.waiting_io());

            // Must return immediately even while release_tx has not been sent.
            staged.abort();
            assert!(cancel.load(Ordering::Acquire));
            assert!(!staged.waiting_io());
            assert_eq!(
                WiredLimitArbiter::global().active_slot_count(),
                before_slots
            );
            assert!(staged.advance_stage().is_err());
            staged.abort();
            let _ = release_tx.send(());
        }

        // Case B: abort mid-WarmResidentDit after warming layer 0 of 3.
        {
            let before_slots = WiredLimitArbiter::global().active_slot_count();
            let slot = StagedWiredSlot(
                WiredLimitArbiter::global()
                    .acquire_slot(WiredDemand {
                        resident_wired_bytes: 64 << 20,
                        target_wired_bytes: None,
                        cache_limit_bytes: None,
                    })
                    .unwrap(),
            );
            let mut krea = Krea2Run::from_tokens(&paths, &tokens, None, None, &opts).unwrap();
            while krea.next_stage() != Krea2RunStage::WarmResidentDit {
                krea.advance().unwrap();
            }
            let step0 = krea.advance().unwrap();
            assert_eq!(step0.stage, Krea2RunStage::WarmResidentDit);
            assert_eq!(step0.step_index, 1);

            let cancel = Arc::new(AtomicBool::new(false));
            let wake = Arc::new(Mutex::new(None));
            let native = NativeRun::Krea2 {
                run: krea,
                transformer_path: paths.transformer.clone(),
                prefetch: None,
            };
            let mut staged = StagedRun {
                active: Some((native, slot)),
                cancel: cancel.clone(),
                wake,
                progress: (ImageStage::EncodingPrompt, 1, 3),
                pipeline: ImagePipeline::default(),
                handoff_only: false,
            };
            staged.abort();
            assert!(cancel.load(Ordering::Acquire));
            assert_eq!(
                WiredLimitArbiter::global().active_slot_count(),
                before_slots
            );
            assert!(staged.advance_stage().is_err());
        }
    }

    #[test]
    fn krea2_cooperative_warm_dit_is_bit_exact_with_sync_path() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let dir = tempfile::tempdir().unwrap();
        let paths = write_synthetic_krea2_checkpoint(dir.path(), 4);
        let tokens = synth_krea2_tokens();

        // Sync path using Krea2Run::advance() directly.
        let sync_dump = dir.path().join("dump_sync");
        let sync_opts = synth_krea2_options(Some(sync_dump.clone()));
        let mut sync_run = Krea2Run::from_tokens(&paths, &tokens, None, None, &sync_opts).unwrap();
        while !sync_run.advance().unwrap().is_done() {}
        let sync_rgb = sync_run.take_rgb8().unwrap();

        // Cooperative path using Krea2DitPrefetcher + Krea2Run::warm_dit_layer().
        let coop_dump = dir.path().join("dump_coop");
        let coop_opts = synth_krea2_options(Some(coop_dump.clone()));
        let mut coop_run = Krea2Run::from_tokens(&paths, &tokens, None, None, &coop_opts).unwrap();
        while coop_run.next_stage() != Krea2RunStage::WarmResidentDit {
            coop_run.advance().unwrap();
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let wake = Arc::new(Mutex::new(None));
        let prefetcher = Krea2DitPrefetcher::spawn(paths.transformer.clone(), 4, cancel, wake);
        while coop_run.next_stage() == Krea2RunStage::WarmResidentDit {
            let block = loop {
                if let Some(next) = prefetcher.try_take_next() {
                    break next.unwrap();
                }
                std::thread::yield_now();
            };
            coop_run
                .warm_dit_layer(block.layer_index, &block.tensors)
                .unwrap();
        }
        assert_eq!(coop_run.resident_layers_materialized().unwrap(), (4, 4));
        while !coop_run.advance().unwrap().is_done() {}
        let coop_rgb = coop_run.take_rgb8().unwrap();

        assert_eq!(sync_rgb.rgb_u8, coop_rgb.rgb_u8);

        let sync_src = vesperforge::moss_lora::PristineSource::open(
            sync_dump.join("krea2_stages.safetensors"),
        )
        .unwrap();
        let coop_src = vesperforge::moss_lora::PristineSource::open(
            coop_dump.join("krea2_stages.safetensors"),
        )
        .unwrap();
        let v_sync = sync_src.read_tensor("step_0_velocity").unwrap();
        let v_coop = coop_src.read_tensor("step_0_velocity").unwrap();
        assert_eq!(v_sync.shape, v_coop.shape);
        assert_eq!(v_sync.dtype, v_coop.dtype);
        assert_eq!(
            v_sync.data, v_coop.data,
            "DenoiseStep 0 velocity must be 0-ULP bit-exact between cooperative and sync paths"
        );
    }

    fn write_synthetic_h3_checkpoint(
        root: &Path,
        enc_layers: usize,
        dit_layers: usize,
    ) -> vesperforge::h3_image::H3CheckpointPaths {
        let te_path = root.join("h3_te.safetensors");
        let dit_path = root.join("h3_dit.safetensors");
        let vae_path = root.join("h3_vae.safetensors");
        let tok_path = root.join("tokenizer.json");
        write_tokenizer(&tok_path, 1);

        let mut seed = 13100u32;
        let te_h = 64usize;
        let te_ff = 128usize;
        let mut te_tensors = Vec::new();
        let r = "model.language_model.";
        te_tensors.push(make_bf16_tensor(
            format!("{r}embed_tokens.weight"),
            vec![32, te_h],
            &mut seed,
            0.05,
            0.0,
        ));
        for i in 0..enc_layers {
            let l = format!("{r}layers.{i}");
            te_tensors.push(make_bf16_tensor(format!("{l}.input_layernorm.weight"), vec![te_h], &mut seed, 0.02, 1.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.self_attn.q_proj.weight"), vec![64, te_h], &mut seed, 0.02, 0.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.self_attn.k_proj.weight"), vec![32, te_h], &mut seed, 0.02, 0.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.self_attn.v_proj.weight"), vec![32, te_h], &mut seed, 0.02, 0.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.self_attn.o_proj.weight"), vec![te_h, 64], &mut seed, 0.02, 0.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.self_attn.q_norm.weight"), vec![16], &mut seed, 0.02, 1.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.self_attn.k_norm.weight"), vec![16], &mut seed, 0.02, 1.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.post_attention_layernorm.weight"), vec![te_h], &mut seed, 0.02, 1.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.mlp.gate_proj.weight"), vec![te_ff, te_h], &mut seed, 0.02, 0.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.mlp.up_proj.weight"), vec![te_ff, te_h], &mut seed, 0.02, 0.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.mlp.down_proj.weight"), vec![te_h, te_ff], &mut seed, 0.02, 0.0));
        }
        write_safetensors_file(&te_path, &te_tensors);

        let d = 128usize;
        let inner = 256usize;
        let ffn = 256usize;
        let patch_dim = 24 * 2 * 2;
        let mut dit_tensors = Vec::new();
        dit_tensors.push(make_f32_tensor("proj_in.weight", vec![d, patch_dim], &mut seed, 0.02, 0.0));
        dit_tensors.push(make_f32_tensor("proj_in.bias", vec![d], &mut seed, 0.01, 0.0));
        dit_tensors.push(make_bf16_tensor("context_embedder.weight", vec![d, te_h], &mut seed, 0.02, 0.0));
        dit_tensors.push(make_bf16_tensor("context_embedder.bias", vec![d], &mut seed, 0.01, 0.0));
        dit_tensors.push(make_f32_tensor("time_embedder.linear_1.weight", vec![64, 32], &mut seed, 0.02, 0.0));
        dit_tensors.push(make_f32_tensor("time_embedder.linear_1.bias", vec![64], &mut seed, 0.01, 0.0));
        dit_tensors.push(make_f32_tensor("time_embedder.linear_2.weight", vec![64, 64], &mut seed, 0.02, 0.0));
        dit_tensors.push(make_f32_tensor("time_embedder.linear_2.bias", vec![64], &mut seed, 0.01, 0.0));
        let add_dit_block = |out: &mut Vec<SynthTensor>, seed: &mut u32, p: &str| {
            out.push(make_bf16_tensor(format!("{p}.norm1.weight"), vec![d], seed, 0.02, 1.0));
            out.push(make_bf16_tensor(format!("{p}.attn.to_q.weight"), vec![inner, d], seed, 0.02, 0.0));
            out.push(make_bf16_tensor(format!("{p}.attn.to_k.weight"), vec![inner, d], seed, 0.02, 0.0));
            out.push(make_bf16_tensor(format!("{p}.attn.to_v.weight"), vec![inner, d], seed, 0.02, 0.0));
            out.push(make_bf16_tensor(format!("{p}.attn.norm_q.weight"), vec![128], seed, 0.02, 1.0));
            out.push(make_bf16_tensor(format!("{p}.attn.norm_k.weight"), vec![128], seed, 0.02, 1.0));
            out.push(make_bf16_tensor(format!("{p}.attn.to_out.0.weight"), vec![d, inner], seed, 0.02, 0.0));
            out.push(make_bf16_tensor(format!("{p}.norm2.weight"), vec![d], seed, 0.02, 1.0));
            out.push(make_bf16_tensor(format!("{p}.ff.net.0.proj.weight"), vec![2 * ffn, d], seed, 0.02, 0.0));
            out.push(make_bf16_tensor(format!("{p}.ff.net.2.weight"), vec![d, ffn], seed, 0.02, 0.0));
        };
        for i in 0..2usize {
            add_dit_block(&mut dit_tensors, &mut seed, &format!("token_refiner.refiner_blocks.{i}"));
        }
        dit_tensors.push(make_bf16_tensor("token_refiner.final_norm.weight", vec![d], &mut seed, 0.02, 1.0));
        for i in 0..dit_layers {
            let blk = format!("transformer_blocks.{i}");
            add_dit_block(&mut dit_tensors, &mut seed, &blk);
            dit_tensors.push(make_bf16_tensor(format!("{blk}.adaln_proj.linear.weight"), vec![3 * 6 * d, 64], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_bf16_tensor(format!("{blk}.adaln_proj.linear.bias"), vec![3 * 6 * d], &mut seed, 0.01, 0.0));
        }
        dit_tensors.push(make_bf16_tensor("norm_out.norm.weight", vec![d], &mut seed, 0.02, 1.0));
        dit_tensors.push(make_bf16_tensor("norm_out.linear.weight", vec![2 * d, 64], &mut seed, 0.02, 0.0));
        dit_tensors.push(make_bf16_tensor("norm_out.linear.bias", vec![2 * d], &mut seed, 0.01, 0.0));
        for k in 0..6usize {
            dit_tensors.push(make_f32_tensor(format!("pdd_proj_out.{k}.weight"), vec![patch_dim, d], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_f32_tensor(format!("pdd_proj_out.{k}.bias"), vec![patch_dim], &mut seed, 0.01, 0.0));
        }
        write_safetensors_file(&dit_path, &dit_tensors);

        let vd = 64usize;
        let vff = vd * 4;
        let out_dim = 3 * 16 * 16;
        let mut vae_tensors = Vec::new();
        vae_tensors.push(make_f32_tensor("post_quant_conv.weight", vec![24, 24, 1, 1], &mut seed, 0.05, 0.0));
        vae_tensors.push(make_f32_tensor("post_quant_conv.bias", vec![24], &mut seed, 0.01, 0.0));
        vae_tensors.push(make_f32_tensor("decoder.proj_in.weight", vec![vd, 24], &mut seed, 0.02, 0.0));
        vae_tensors.push(make_f32_tensor("decoder.proj_in.bias", vec![vd], &mut seed, 0.01, 0.0));
        vae_tensors.push(make_f32_tensor("decoder.register_tokens", vec![1, 4, vd], &mut seed, 0.05, 0.0));
        for i in 0..2usize {
            let b = format!("decoder.transformer_blocks.{i}");
            vae_tensors.push(make_f32_tensor(format!("{b}.norm1.weight"), vec![vd], &mut seed, 0.02, 1.0));
            vae_tensors.push(make_f32_tensor(format!("{b}.attn.to_q.weight"), vec![vd, vd], &mut seed, 0.02, 0.0));
            vae_tensors.push(make_f32_tensor(format!("{b}.attn.to_q.bias"), vec![vd], &mut seed, 0.01, 0.0));
            vae_tensors.push(make_f32_tensor(format!("{b}.attn.to_k.weight"), vec![vd, vd], &mut seed, 0.02, 0.0));
            vae_tensors.push(make_f32_tensor(format!("{b}.attn.to_k.bias"), vec![vd], &mut seed, 0.01, 0.0));
            vae_tensors.push(make_f32_tensor(format!("{b}.attn.to_v.weight"), vec![vd, vd], &mut seed, 0.02, 0.0));
            vae_tensors.push(make_f32_tensor(format!("{b}.attn.to_v.bias"), vec![vd], &mut seed, 0.01, 0.0));
            vae_tensors.push(make_f32_tensor(format!("{b}.attn.to_out.0.weight"), vec![vd, vd], &mut seed, 0.02, 0.0));
            vae_tensors.push(make_f32_tensor(format!("{b}.attn.to_out.0.bias"), vec![vd], &mut seed, 0.01, 0.0));
            vae_tensors.push(make_f32_tensor(format!("{b}.scale1"), vec![vd], &mut seed, 0.05, 0.5));
            vae_tensors.push(make_f32_tensor(format!("{b}.norm2.weight"), vec![vd], &mut seed, 0.02, 1.0));
            vae_tensors.push(make_f32_tensor(format!("{b}.ff.net.0.proj.weight"), vec![2 * vff, vd], &mut seed, 0.02, 0.0));
            vae_tensors.push(make_f32_tensor(format!("{b}.ff.net.0.proj.bias"), vec![2 * vff], &mut seed, 0.01, 0.0));
            vae_tensors.push(make_f32_tensor(format!("{b}.ff.net.2.weight"), vec![vd, vff], &mut seed, 0.02, 0.0));
            vae_tensors.push(make_f32_tensor(format!("{b}.ff.net.2.bias"), vec![vd], &mut seed, 0.01, 0.0));
            vae_tensors.push(make_f32_tensor(format!("{b}.scale2"), vec![vd], &mut seed, 0.05, 0.5));
        }
        vae_tensors.push(make_f32_tensor("decoder.norm_out.weight", vec![vd], &mut seed, 0.02, 1.0));
        vae_tensors.push(make_f32_tensor("decoder.norm_out.bias", vec![vd], &mut seed, 0.01, 0.0));
        vae_tensors.push(make_f32_tensor("decoder.proj_out.weight", vec![out_dim, vd], &mut seed, 0.02, 0.0));
        vae_tensors.push(make_f32_tensor("decoder.proj_out.bias", vec![out_dim], &mut seed, 0.01, 0.0));
        write_safetensors_file(&vae_path, &vae_tensors);

        vesperforge::h3_image::H3CheckpointPaths {
            text_encoder: te_path,
            transformer: dit_path,
            vae: vae_path,
            tokenizer: tok_path,
        }
    }

    #[test]
    fn h3_yield_releases_cache_ceiling_lease_and_abort_retires_slot() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
        use vesperforge::governor::{LimitBackend, UnloadBarrierSnapshot, WiredDemand, WiredLimitArbiter};
        use vesperforge::h3_image::H3_LOAD_CACHE_CEILING_BYTES;

        struct IsolatedBackend {
            wired: AtomicU64,
            cache: Arc<AtomicU64>,
            ceiling_hits: Arc<AtomicU64>,
        }
        impl LimitBackend for IsolatedBackend {
            fn exchange_wired_limit(&self, requested: u64) -> std::result::Result<u64, String> {
                Ok(self.wired.swap(requested, AtomicOrdering::AcqRel))
            }
            fn exchange_cache_limit(&self, requested: u64) -> std::result::Result<u64, String> {
                if requested == H3_LOAD_CACHE_CEILING_BYTES {
                    self.ceiling_hits.fetch_add(1, AtomicOrdering::Relaxed);
                }
                Ok(self.cache.swap(requested, AtomicOrdering::AcqRel))
            }
            fn purge_tls_caches(&self) {}
            fn sync_all_streams(&self) -> std::result::Result<(), String> {
                Ok(())
            }
            fn clear_cache(&self) -> std::result::Result<(), String> {
                Ok(())
            }
            fn memory_counters(&self) -> Option<UnloadBarrierSnapshot> {
                Some(UnloadBarrierSnapshot::default())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let paths = write_synthetic_h3_checkpoint(dir.path(), 4, 3);
        let precomputed = prepare_h3_adaln_precomputed(&paths.transformer, None)
            .unwrap()
            .expect("adaln precomputed digest");
        assert_eq!(precomputed.shards.len(), 1);

        let outer_cache = 2u64 << 30;
        let cache = Arc::new(AtomicU64::new(outer_cache));
        let ceiling_hits = Arc::new(AtomicU64::new(0));
        let arbiter = WiredLimitArbiter::with_backend(
            IsolatedBackend {
                wired: AtomicU64::new(32u64 << 30),
                cache: cache.clone(),
                ceiling_hits: ceiling_hits.clone(),
            },
            None,
            None,
        );
        let _outer = arbiter
            .lease(WiredDemand {
                cache_limit_bytes: Some(outer_cache),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(cache.load(AtomicOrdering::Acquire), outer_cache);

        let token_ids = [1u32, 2, 3, 4];
        let token_tags = [1i32; 4];
        let req = H3RunRequest {
            text_encoder: &paths.text_encoder,
            transformer: &paths.transformer,
            vae: &paths.vae,
            noise_file: None,
            dump_stages_dir: None,
            token_ids: &token_ids,
            token_tags: &token_tags,
            sigmas: &H3_PDD_SIGMAS,
            width: 64,
            height: 64,
            seed: 42,
            adaln_precomputed: Some(&precomputed),
        };
        let mut run = H3Run::new_synthetic_for_test(&req, 4, 3).unwrap();

        let mut encode_ticks = 0u64;
        while run.step().stage == H3RunStage::EncodeText {
            let before = ceiling_hits.load(AtomicOrdering::Relaxed);
            run.advance_with_arbiter(&arbiter).unwrap();
            assert!(ceiling_hits.load(AtomicOrdering::Relaxed) >= before + 1);
            assert_eq!(cache.load(AtomicOrdering::Acquire), outer_cache);
            encode_ticks += 1;
        }
        assert_eq!(encode_ticks, 2);

        let mut prep_ticks = 0u64;
        while run.step().stage == H3RunStage::PrepareDit {
            let before = ceiling_hits.load(AtomicOrdering::Relaxed);
            run.advance_with_arbiter(&arbiter).unwrap();
            assert!(ceiling_hits.load(AtomicOrdering::Relaxed) >= before + 1);
            assert_eq!(cache.load(AtomicOrdering::Acquire), outer_cache);
            prep_ticks += 1;
        }
        assert!(prep_ticks >= 2);

        let mut warm_ticks = 0u64;
        while run.step().stage == H3RunStage::WarmResidentDit {
            let before = ceiling_hits.load(AtomicOrdering::Relaxed);
            run.advance_with_arbiter(&arbiter).unwrap();
            assert!(ceiling_hits.load(AtomicOrdering::Relaxed) >= before + 1);
            assert_eq!(cache.load(AtomicOrdering::Acquire), outer_cache);
            warm_ticks += 1;
        }
        assert_eq!(warm_ticks, 3);

        let hits_before_denoise = ceiling_hits.load(AtomicOrdering::Relaxed);
        while run.step().stage == H3RunStage::DenoiseStep {
            run.advance_with_arbiter(&arbiter).unwrap();
            assert_eq!(cache.load(AtomicOrdering::Acquire), outer_cache);
        }
        assert_eq!(
            ceiling_hits.load(AtomicOrdering::Relaxed),
            hits_before_denoise,
            "DenoiseStep must not acquire the 512 MiB load cache ceiling"
        );

        assert_eq!(run.step().stage, H3RunStage::DecodeVae);
        let hits_before_vae = ceiling_hits.load(AtomicOrdering::Relaxed);
        let done_step = run.advance_with_arbiter(&arbiter).unwrap();
        assert!(done_step.done && done_step.stage == H3RunStage::Done);
        assert!(ceiling_hits.load(AtomicOrdering::Relaxed) >= hits_before_vae + 1);
        assert_eq!(cache.load(AtomicOrdering::Acquire), outer_cache);

        // Abort mid-WarmResidentDit drops NativeRun::H3 before retiring StagedWiredSlot.
        let before_slots = WiredLimitArbiter::global().active_slot_count();
        let slot = StagedWiredSlot(
            WiredLimitArbiter::global()
                .acquire_slot(WiredDemand {
                    resident_wired_bytes: 64 << 20,
                    target_wired_bytes: None,
                    cache_limit_bytes: None,
                })
                .unwrap(),
        );
        assert_eq!(
            WiredLimitArbiter::global().active_slot_count(),
            before_slots + 1
        );
        let mut h3 = H3Run::new_synthetic_for_test(&req, 4, 3).unwrap();
        while h3.step().stage != H3RunStage::WarmResidentDit {
            h3.advance().unwrap();
        }
        h3.advance().unwrap();
        assert_eq!(h3.step().stage, H3RunStage::WarmResidentDit);
        let cancel = Arc::new(AtomicBool::new(false));
        let mut staged = StagedRun {
            active: Some((NativeRun::H3(h3), slot)),
            cancel: cancel.clone(),
            wake: Arc::new(Mutex::new(None)),
            progress: (ImageStage::EncodingPrompt, 0, 6),
            pipeline: ImagePipeline::default(),
            handoff_only: false,
        };
        staged.abort();
        assert!(cancel.load(Ordering::Acquire));
        assert_eq!(
            WiredLimitArbiter::global().active_slot_count(),
            before_slots
        );
        assert!(staged.advance_stage().is_err());
    }

    #[test]
    fn h3_plan_skips_dit_payload_hash_and_prepare_observes_cancel() {
        use vesperforge::protocol::ImageSizeSpec;

        let dir = tempfile::tempdir().unwrap();
        let paths = write_synthetic_h3_checkpoint(dir.path(), 2, 2);
        let model = StagedImage::new(
            StagedImagePaths::H3(paths.clone()),
            None,
            Memory::default(),
            StagedImageStages::default(),
            None,
            None,
            false,
            false,
            0,
        )
        .unwrap();
        let job = ImageJobSpec::text_to_image(
            "h3",
            "test",
            ImageSizeSpec::Exact {
                width: 64,
                height: 64,
            },
        );
        let opts = GenerationOptions::default();

        // Read-only plan skips H3 DiT payload hashing and leaves adaln_precomputed empty.
        let planned = model.prepare(&job, &opts, false, None).unwrap();
        let PreparedStaged::H3 {
            adaln_precomputed: planned_adaln,
            ..
        } = &planned.prepared
        else {
            panic!("expected H3 preparation");
        };
        assert!(planned_adaln.is_none());

        // Execution prepare precomputes the AdaLN digest and matches plan details.
        let prepared = model.prepare(&job, &opts, true, None).unwrap();
        let PreparedStaged::H3 {
            adaln_precomputed: exec_adaln,
            ..
        } = &prepared.prepared
        else {
            panic!("expected H3 preparation");
        };
        assert!(exec_adaln.is_some());
        assert_eq!(planned.width, prepared.width);
        assert_eq!(planned.height, prepared.height);
        assert_eq!(planned.details.effective["model"], prepared.details.effective["model"]);
        assert_eq!(planned.details.effective["steps"], prepared.details.effective["steps"]);
        assert_eq!(
            planned.details.effective["prompt_tokens"],
            prepared.details.effective["prompt_tokens"]
        );

        // A cancelled execution prepare exits immediately with request_cancelled.
        let cancelled = AtomicBool::new(true);
        let fault = match model.prepare(&job, &opts, true, Some(&cancelled)) {
            Ok(_) => panic!("expected request_cancelled"),
            Err(fault) => fault,
        };
        assert_eq!(fault.code, "request_cancelled");

        // Removing the transformer file proves plan does not touch DiT shards on disk.
        fs::remove_file(&paths.transformer).unwrap();
        let planned_without_dit = model.prepare(&job, &opts, false, None).unwrap();
        let PreparedStaged::H3 {
            adaln_precomputed: missing_adaln,
            ..
        } = &planned_without_dit.prepared
        else {
            panic!("expected H3 preparation");
        };
        assert!(missing_adaln.is_none());
    }


    fn write_synthetic_anima_checkpoint(
        root: &Path,
        qwen_layers: usize,
        dit_layers: usize,
    ) -> vesperforge::image_manifest::AnimaPaths {
        use vesperforge::image_manifest::AnimaPaths;

        let te_dir = root.join("qwen3");
        fs::create_dir_all(&te_dir).unwrap();
        fs::write(
            te_dir.join("config.json"),
            format!(
                r#"{{"num_hidden_layers":{qwen_layers},"hidden_size":256,"intermediate_size":256,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":128,"rope_theta":1000000.0,"rms_norm_eps":1e-6}}"#
            ),
        )
        .unwrap();

        let mut seed = 7100u32;
        let te_h = 256usize;
        let mut te_tensors = Vec::new();
        let r = "model.language_model.";
        te_tensors.push(make_bf16_tensor(format!("{r}embed_tokens.weight"), vec![16, te_h], &mut seed, 0.05, 0.0));
        for i in 0..qwen_layers {
            let l = format!("{r}layers.{i}");
            te_tensors.push(make_bf16_tensor(format!("{l}.input_layernorm.weight"), vec![te_h], &mut seed, 0.02, 1.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.self_attn.q_proj.weight"), vec![256, te_h], &mut seed, 0.02, 0.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.self_attn.k_proj.weight"), vec![128, te_h], &mut seed, 0.02, 0.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.self_attn.v_proj.weight"), vec![128, te_h], &mut seed, 0.02, 0.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.self_attn.o_proj.weight"), vec![te_h, 256], &mut seed, 0.02, 0.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.self_attn.q_norm.weight"), vec![128], &mut seed, 0.02, 1.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.self_attn.k_norm.weight"), vec![128], &mut seed, 0.02, 1.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.post_attention_layernorm.weight"), vec![te_h], &mut seed, 0.02, 1.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.mlp.gate_proj.weight"), vec![te_h, te_h], &mut seed, 0.02, 0.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.mlp.up_proj.weight"), vec![te_h, te_h], &mut seed, 0.02, 0.0));
            te_tensors.push(make_bf16_tensor(format!("{l}.mlp.down_proj.weight"), vec![te_h, te_h], &mut seed, 0.02, 0.0));
        }
        te_tensors.push(make_bf16_tensor(format!("{r}norm.weight"), vec![te_h], &mut seed, 0.02, 1.0));
        write_safetensors_file(&te_dir.join("model.safetensors"), &te_tensors);

        let dit_path = root.join("anima_dit.safetensors");
        let d = 256usize;
        let ff = 512usize;
        let td = 256usize;
        let rank = 256usize;
        let pfx = "net.";
        let mut dit_tensors = Vec::new();
        dit_tensors.push(make_bf16_tensor(format!("{pfx}x_embedder.proj.1.weight"), vec![d, 64], &mut seed, 0.02, 0.0));
        dit_tensors.push(make_bf16_tensor(format!("{pfx}t_embedder.1.linear_1.weight"), vec![d, d], &mut seed, 0.02, 0.0));
        dit_tensors.push(make_bf16_tensor(format!("{pfx}t_embedder.1.linear_2.weight"), vec![3 * d, d], &mut seed, 0.02, 0.0));
        dit_tensors.push(make_f32_tensor(format!("{pfx}t_embedding_norm.weight"), vec![d], &mut seed, 0.02, 1.0));
        for i in 0..dit_layers {
            let p = format!("{pfx}blocks.{i}");
            dit_tensors.push(make_bf16_tensor(format!("{p}.self_attn.q_proj.weight"), vec![d, d], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_bf16_tensor(format!("{p}.self_attn.k_proj.weight"), vec![d, d], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_bf16_tensor(format!("{p}.self_attn.v_proj.weight"), vec![d, d], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_bf16_tensor(format!("{p}.self_attn.output_proj.weight"), vec![d, d], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.self_attn.q_norm.weight"), vec![64], &mut seed, 0.02, 1.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.self_attn.k_norm.weight"), vec![64], &mut seed, 0.02, 1.0));
            dit_tensors.push(make_bf16_tensor(format!("{p}.cross_attn.q_proj.weight"), vec![d, d], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_bf16_tensor(format!("{p}.cross_attn.k_proj.weight"), vec![d, td], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_bf16_tensor(format!("{p}.cross_attn.v_proj.weight"), vec![d, td], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_bf16_tensor(format!("{p}.cross_attn.output_proj.weight"), vec![d, d], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.cross_attn.q_norm.weight"), vec![64], &mut seed, 0.02, 1.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.cross_attn.k_norm.weight"), vec![64], &mut seed, 0.02, 1.0));
            dit_tensors.push(make_bf16_tensor(format!("{p}.mlp.layer1.weight"), vec![ff, d], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_bf16_tensor(format!("{p}.mlp.layer2.weight"), vec![d, ff], &mut seed, 0.02, 0.0));
            for part in ["self_attn", "cross_attn", "mlp"] {
                dit_tensors.push(make_bf16_tensor(format!("{p}.adaln_modulation_{part}.1.weight"), vec![rank, d], &mut seed, 0.02, 0.0));
                dit_tensors.push(make_bf16_tensor(format!("{p}.adaln_modulation_{part}.2.weight"), vec![3 * d, rank], &mut seed, 0.02, 0.0));
            }
        }
        dit_tensors.push(make_bf16_tensor(format!("{pfx}final_layer.linear.weight"), vec![64, d], &mut seed, 0.02, 0.0));
        dit_tensors.push(make_bf16_tensor(format!("{pfx}final_layer.adaln_modulation.1.weight"), vec![rank, d], &mut seed, 0.02, 0.0));
        dit_tensors.push(make_bf16_tensor(format!("{pfx}final_layer.adaln_modulation.2.weight"), vec![2 * d, rank], &mut seed, 0.02, 0.0));

        // Embedded 2-layer llm_adapter.
        let cpfx = "net.llm_adapter.";
        dit_tensors.push(make_f32_tensor(format!("{cpfx}embed.weight"), vec![64, td], &mut seed, 0.05, 0.0));
        for i in 0..2usize {
            let p = format!("{cpfx}blocks.{i}");
            dit_tensors.push(make_f32_tensor(format!("{p}.norm_self_attn.weight"), vec![td], &mut seed, 0.02, 1.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.self_attn.q_proj.weight"), vec![td, td], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.self_attn.k_proj.weight"), vec![td, td], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.self_attn.v_proj.weight"), vec![td, td], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.self_attn.o_proj.weight"), vec![td, td], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.self_attn.q_norm.weight"), vec![64], &mut seed, 0.02, 1.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.self_attn.k_norm.weight"), vec![64], &mut seed, 0.02, 1.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.norm_cross_attn.weight"), vec![td], &mut seed, 0.02, 1.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.cross_attn.q_proj.weight"), vec![td, td], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.cross_attn.k_proj.weight"), vec![td, td], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.cross_attn.v_proj.weight"), vec![td, td], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.cross_attn.o_proj.weight"), vec![td, td], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.cross_attn.q_norm.weight"), vec![64], &mut seed, 0.02, 1.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.cross_attn.k_norm.weight"), vec![64], &mut seed, 0.02, 1.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.norm_mlp.weight"), vec![td], &mut seed, 0.02, 1.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.mlp.0.weight"), vec![ff, td], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.mlp.0.bias"), vec![ff], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.mlp.2.weight"), vec![td, ff], &mut seed, 0.02, 0.0));
            dit_tensors.push(make_f32_tensor(format!("{p}.mlp.2.bias"), vec![td], &mut seed, 0.02, 0.0));
        }
        dit_tensors.push(make_f32_tensor(format!("{cpfx}out_proj.weight"), vec![td, td], &mut seed, 0.02, 0.0));
        dit_tensors.push(make_f32_tensor(format!("{cpfx}out_proj.bias"), vec![td], &mut seed, 0.02, 0.0));
        dit_tensors.push(make_f32_tensor(format!("{cpfx}norm.weight"), vec![td], &mut seed, 0.02, 1.0));
        write_safetensors_file(&dit_path, &dit_tensors);

        let vae_path = root.join("vae.safetensors");
        let chs = [32usize, 32, 16, 8];
        let mut vae_tensors = Vec::new();
        fn add_conv3d(
            out: &mut Vec<SynthTensor>,
            p: &str,
            oc: usize,
            ic: usize,
            kh: usize,
            kw: usize,
            seed: &mut u32,
        ) {
            out.push(make_f32_tensor(format!("{p}.weight"), vec![oc, ic, 1, kh, kw], seed, 0.02, 0.0));
            out.push(make_f32_tensor(format!("{p}.bias"), vec![oc], seed, 0.01, 0.0));
        }
        fn add_res(out: &mut Vec<SynthTensor>, p: &str, ic: usize, oc: usize, seed: &mut u32) {
            out.push(make_f32_tensor(format!("{p}.norm1.gamma"), vec![ic, 1, 1, 1], seed, 0.05, 1.0));
            add_conv3d(out, &format!("{p}.conv1"), oc, ic, 3, 3, seed);
            out.push(make_f32_tensor(format!("{p}.norm2.gamma"), vec![oc, 1, 1, 1], seed, 0.05, 1.0));
            add_conv3d(out, &format!("{p}.conv2"), oc, oc, 3, 3, seed);
            if ic != oc {
                add_conv3d(out, &format!("{p}.conv_shortcut"), oc, ic, 1, 1, seed);
            }
        }
        add_conv3d(&mut vae_tensors, "post_quant_conv", 16, 16, 1, 1, &mut seed);
        add_conv3d(&mut vae_tensors, "decoder.conv_in", chs[0], 16, 3, 3, &mut seed);
        add_res(&mut vae_tensors, "decoder.mid_block.resnets.0", chs[0], chs[0], &mut seed);
        vae_tensors.push(make_f32_tensor("decoder.mid_block.attentions.0.norm.gamma", vec![chs[0], 1, 1], &mut seed, 0.05, 1.0));
        vae_tensors.push(make_f32_tensor("decoder.mid_block.attentions.0.to_qkv.weight", vec![3 * chs[0], chs[0], 1, 1], &mut seed, 0.02, 0.0));
        vae_tensors.push(make_f32_tensor("decoder.mid_block.attentions.0.to_qkv.bias", vec![3 * chs[0]], &mut seed, 0.01, 0.0));
        vae_tensors.push(make_f32_tensor("decoder.mid_block.attentions.0.proj.weight", vec![chs[0], chs[0], 1, 1], &mut seed, 0.02, 0.0));
        vae_tensors.push(make_f32_tensor("decoder.mid_block.attentions.0.proj.bias", vec![chs[0]], &mut seed, 0.01, 0.0));
        add_res(&mut vae_tensors, "decoder.mid_block.resnets.1", chs[0], chs[0], &mut seed);
        let mut cur = chs[0];
        for (st, &target) in chs.iter().enumerate() {
            for r in 0..3usize {
                add_res(&mut vae_tensors, &format!("decoder.up_blocks.{st}.resnets.{r}"), cur, target, &mut seed);
                cur = target;
            }
            if st < 3 {
                let up = format!("decoder.up_blocks.{st}.upsamplers.0.resample.1");
                vae_tensors.push(make_f32_tensor(format!("{up}.weight"), vec![cur / 2, cur, 3, 3], &mut seed, 0.02, 0.0));
                vae_tensors.push(make_f32_tensor(format!("{up}.bias"), vec![cur / 2], &mut seed, 0.01, 0.0));
                cur /= 2;
            }
        }
        vae_tensors.push(make_f32_tensor("decoder.norm_out.gamma", vec![8, 1, 1, 1], &mut seed, 0.05, 1.0));
        add_conv3d(&mut vae_tensors, "decoder.conv_out", 3, 8, 3, 3, &mut seed);
        write_safetensors_file(&vae_path, &vae_tensors);

        let qwen_tok = root.join("qwen_tok.json");
        let t5_tok = root.join("t5_tok.json");
        write_tokenizer(&qwen_tok, 1);
        write_tokenizer(&t5_tok, 1);

        AnimaPaths {
            text_encoder: te_dir,
            text_conditioner: None,
            transformer: dit_path,
            vae: vae_path,
            qwen_tokenizer: qwen_tok,
            t5_tokenizer: t5_tok,
            is_diffusers_layout: false,
        }
    }

    fn synth_anima_tokens() -> AnimaPromptTokens {
        AnimaPromptTokens {
            qwen_ids: vec![2, 3, 4],
            qwen_mask: vec![1, 1, 1],
            t5_ids: vec![5, 1],
            t5_mask: vec![1, 1],
        }
    }

    #[test]
    fn anima_staged_yield_releases_cache_ceiling_lease_across_all_ticks() {
        use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
        use vesperforge::anima::ANIMA_LOAD_CACHE_CEILING_BYTES;
        use vesperforge::governor::{LimitBackend, UnloadBarrierSnapshot, WiredDemand, WiredLimitArbiter};

        struct IsolatedBackend {
            wired: AtomicU64,
            cache: Arc<AtomicU64>,
            ceiling_hits: Arc<AtomicU64>,
        }
        impl LimitBackend for IsolatedBackend {
            fn exchange_wired_limit(&self, requested: u64) -> std::result::Result<u64, String> {
                Ok(self.wired.swap(requested, AtomicOrdering::AcqRel))
            }
            fn exchange_cache_limit(&self, requested: u64) -> std::result::Result<u64, String> {
                if requested == ANIMA_LOAD_CACHE_CEILING_BYTES {
                    self.ceiling_hits.fetch_add(1, AtomicOrdering::Relaxed);
                }
                Ok(self.cache.swap(requested, AtomicOrdering::AcqRel))
            }
            fn purge_tls_caches(&self) {}
            fn sync_all_streams(&self) -> std::result::Result<(), String> { Ok(()) }
            fn clear_cache(&self) -> std::result::Result<(), String> { Ok(()) }
            fn memory_counters(&self) -> Option<UnloadBarrierSnapshot> {
                Some(UnloadBarrierSnapshot::default())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let paths = write_synthetic_anima_checkpoint(dir.path(), 6, 5);
        let pos = synth_anima_tokens();
        let outer_cache = 2u64 << 30;
        let cache = Arc::new(AtomicU64::new(outer_cache));
        let ceiling_hits = Arc::new(AtomicU64::new(0));
        let arbiter = WiredLimitArbiter::with_backend(
            IsolatedBackend {
                wired: AtomicU64::new(32u64 << 30),
                cache: cache.clone(),
                ceiling_hits: ceiling_hits.clone(),
            },
            None,
            None,
        );
        let _outer = arbiter
            .lease(WiredDemand {
                cache_limit_bytes: Some(outer_cache),
                ..Default::default()
            })
            .unwrap();

        let mut run = AnimaRun::new(&AnimaRunRequest {
            paths: &paths,
            positive: &pos,
            negative: None,
            noise_file: None,
            dump_stages_dir: None,
            loras: &[],
            sampler: FlowSampler::Euler,
            schedule: FlowSchedule::Simple,
            steps: 1,
            cfg_scale: 1.0,
            shift: ANIMA_DEFAULT_SHIFT,
            width: 32,
            height: 32,
            seed: 42,
            manage_cache_limit: true,
        })
        .unwrap();

        let mut te_ticks = 0usize;
        while run.next_stage() == AnimaRunStage::EncodeText {
            let hits_before = ceiling_hits.load(AtomicOrdering::Relaxed);
            let step = run.advance_with_arbiter(&arbiter).unwrap();
            assert_eq!(step.stage, AnimaRunStage::EncodeText);
            assert_eq!(ceiling_hits.load(AtomicOrdering::Relaxed), hits_before + 1);
            assert_eq!(cache.load(AtomicOrdering::Acquire), outer_cache);
            te_ticks += 1;
        }
        assert_eq!(te_ticks, 2);

        let hits_before_cond = ceiling_hits.load(AtomicOrdering::Relaxed);
        let cond = run.advance_with_arbiter(&arbiter).unwrap();
        assert_eq!(cond.stage, AnimaRunStage::EncodeConditioner);
        assert_eq!(ceiling_hits.load(AtomicOrdering::Relaxed), hits_before_cond);
        assert_eq!(cache.load(AtomicOrdering::Acquire), outer_cache);

        let mut prep_ticks = 0usize;
        while run.next_stage() == AnimaRunStage::PrepareDit {
            let hits_before = ceiling_hits.load(AtomicOrdering::Relaxed);
            let step = run.advance_with_arbiter(&arbiter).unwrap();
            assert_eq!(step.stage, AnimaRunStage::PrepareDit);
            assert_eq!(ceiling_hits.load(AtomicOrdering::Relaxed), hits_before + 1);
            assert_eq!(cache.load(AtomicOrdering::Acquire), outer_cache);
            prep_ticks += 1;
        }
        assert_eq!(prep_ticks, 5);

        let mut warm_ticks = 0usize;
        while run.next_stage() == AnimaRunStage::WarmResidentDit {
            let hits_before = ceiling_hits.load(AtomicOrdering::Relaxed);
            let step = run.advance_with_arbiter(&arbiter).unwrap();
            assert_eq!(step.stage, AnimaRunStage::WarmResidentDit);
            assert_eq!(ceiling_hits.load(AtomicOrdering::Relaxed), hits_before + 1);
            assert_eq!(cache.load(AtomicOrdering::Acquire), outer_cache);
            warm_ticks += 1;
        }
        assert_eq!(warm_ticks, 5);

        let hits_before_denoise = ceiling_hits.load(AtomicOrdering::Relaxed);
        let denoise = run.advance_with_arbiter(&arbiter).unwrap();
        assert_eq!(denoise.stage, AnimaRunStage::DenoiseStep);
        assert_eq!(ceiling_hits.load(AtomicOrdering::Relaxed), hits_before_denoise);
        assert_eq!(cache.load(AtomicOrdering::Acquire), outer_cache);

        let hits_before_vae = ceiling_hits.load(AtomicOrdering::Relaxed);
        let vae = run.advance_with_arbiter(&arbiter).unwrap();
        assert_eq!(vae.stage, AnimaRunStage::DecodeVae);
        assert!(vae.done);
        assert_eq!(ceiling_hits.load(AtomicOrdering::Relaxed), hits_before_vae + 1);
        assert_eq!(cache.load(AtomicOrdering::Acquire), outer_cache);
    }

    #[test]
    fn anima_staged_cooperative_interleaving_and_abort_retires_wired_slot() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let dir = tempfile::tempdir().unwrap();
        let paths = write_synthetic_anima_checkpoint(dir.path(), 6, 4);
        let pos = synth_anima_tokens();

        let denoise_steps = 2usize;
        let make_staged = |seed: u64| -> StagedRun {
            let slot = StagedWiredSlot(
                WiredLimitArbiter::global()
                    .acquire_slot(WiredDemand {
                        resident_wired_bytes: 64 << 20,
                        target_wired_bytes: None,
                        cache_limit_bytes: None,
                    })
                    .unwrap(),
            );
            let run = AnimaRun::new(&AnimaRunRequest {
                paths: &paths,
                positive: &pos,
                negative: None,
                noise_file: None,
                dump_stages_dir: None,
                loras: &[],
                sampler: FlowSampler::Euler,
                schedule: FlowSchedule::Simple,
                steps: denoise_steps,
                cfg_scale: 1.0,
                shift: ANIMA_DEFAULT_SHIFT,
                width: 32,
                height: 32,
                seed,
                manage_cache_limit: true,
            })
            .unwrap();
            StagedRun {
                active: Some((
                    NativeRun::Anima {
                        run,
                        denoise_steps: denoise_steps as u32,
                    },
                    slot,
                )),
                cancel: Arc::new(AtomicBool::new(false)),
                wake: Arc::new(Mutex::new(None)),
                progress: (ImageStage::EncodingPrompt, 0, denoise_steps as u32),
                pipeline: ImagePipeline::default(),
                handoff_only: false,
            }
        };

        let before_slots = WiredLimitArbiter::global().active_slot_count();
        let mut run_a = make_staged(101);
        let mut run_b = make_staged(202);
        assert_eq!(
            WiredLimitArbiter::global().active_slot_count(),
            before_slots + 2
        );

        // Interleave ticks between run_a and run_b across EncodeText, PrepareDit, and WarmResidentDit.
        let mut a_done = false;
        let mut b_aborted = false;
        let mut b_ticks = 0usize;
        let mut prev_step = 0u32;
        let mut saw_encoding_prompt = 0usize;
        let mut saw_denoising_steps = Vec::new();
        let mut saw_decoding_vae = false;
        while !a_done {
            if let Some(ImageStageOutput::Asset(asset)) = run_a.advance_stage().unwrap() {
                assert_eq!(asset.media_type, "image/png");
                assert!(!asset.bytes.is_empty());
                a_done = true;
            }
            let (step, total) = run_a.step_progress().unwrap();
            assert!(step >= prev_step, "step progress must be monotonically non-decreasing");
            assert!(step <= total, "step progress {step} must never exceed total {total}");
            assert_eq!(total, denoise_steps as u32);
            match run_a.stage() {
                ImageStage::EncodingPrompt => {
                    assert_eq!(step, 0);
                    saw_encoding_prompt += 1;
                }
                ImageStage::Denoising => {
                    saw_denoising_steps.push(step);
                }
                ImageStage::DecodingVae => {
                    assert_eq!(step, denoise_steps as u32);
                    saw_decoding_vae = true;
                }
                _ => panic!("unexpected image stage"),
            }
            prev_step = step;
            if !b_aborted {
                assert!(run_b.advance_stage().unwrap().is_none());
                b_ticks += 1;
                // Abort run_b mid-WarmResidentDit (after 2 TE + 1 Cond + 3 Prep + 1 Warm = 7 ticks).
                if b_ticks == 7 {
                    run_b.abort();
                    b_aborted = true;
                    assert!(run_b.advance_stage().is_err());
                    assert_eq!(
                        WiredLimitArbiter::global().active_slot_count(),
                        before_slots + 1
                    );
                }
            }
        }
        assert!(saw_encoding_prompt >= 10);
        assert_eq!(saw_denoising_steps, vec![0, 1]);
        assert!(saw_decoding_vae);
        assert!(b_aborted);
        assert_eq!(WiredLimitArbiter::global().active_slot_count(), before_slots);
    }
}
