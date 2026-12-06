//! Native execution adapters binding text dialects/sampling/streaming, dual-track
//! `F_NOCACHE` context caches, MOSS-Image block-yielding diffusion with FP32 LoRA
//! fusion, and GPU-resident super-resolution pipelines into `vf-serve`.

use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    path::{Component, Path, PathBuf},
    rc::Rc,
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};

use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;
use vesperforge::{
    context_store::{BlockKey, ContextStore, EphemeralColdPolicy, EphemeralStore},
    session_cache::{self, CacheScope, SessionCache},
    dialect::{
        self, AssistantTurn, Codec, ControlIds, Dialect, DialectKind, HistoryItem, RenderOptions,
        ToolCallItem, ToolDef,
    },
    gguf,
    grammar::{Constraint, Grammar, GrammarSpec, TokenMask, Vocabulary},
    image_job::{
        CapabilityError, ControlInput, ControlKind, EncodeFormat, ImageFrame, ImageInput,
        ImageJobSpec, ImagePipeline, MaskInput, ModelCapabilities, ProcessorSpec, ReferenceImage,
        ReferenceRole, UpscaleSpec, UpscalerRegistry,
    },
    load_policy::{self, Checkpoint, EnvKnobs, LoadPolicyInput},
    precision::PrecisionMode,
    moss::{
        DEFAULT_MOSS_MAX_BLOCKS, DenoiseOptions, DenoisePrecision, DenoiseRoute, MossModel,
        MossRunRequest, OwnedMossRun,
    },
    moss_lora::{PristineSource, TargetModel, normalize_lora_layers},
    protocol::{MossLoraLayer, OutputContract, ReplaySeg, ReplaySegKind, SemanticEvent, StopReason},
    sampling::{Stop, StopRules},
    stream_parser::{ParserConfig, Step, StreamParser},
    text::{CohortPrefill, MtpStep, TextError, TextLayout, TextModel},
    text_engine::{
        self, Device, Facts, LaneSpec, ModelDevice, Opened, Readout, SessionOpen, Snapshots,
    },
    upscale::{self, RunOptions, Tiling},
};

use crate::{
    backend::{
        Asset, ContextScope, ContextStoreBackend, Fault, ImageEngineBackend, ImageJob, ImageRun,
        LaneBudget, Memory, Model, NoContextStore, Prepared, PreparedText, Result,
        TextEngineBackend, TextRequest, TextRun, TextStep, Turn,
    },
    config::{ImageModelConfig, TextModelConfig},
};

#[allow(dead_code)]
mod tokenizer {
    include!("../../../src/chat.rs");

    impl Chat {
        pub(super) fn transcript(&self, messages: &[Value]) -> CliResult<Vec<u32>> {
            if let ChatTemplate::Qwen4 = self.template {
                let mut ids = Vec::new();
                let mut append = |text: &str, special| -> CliResult<()> {
                    ids.extend_from_slice(self.tokenizer.encode(text, special)?.get_ids());
                    Ok(())
                };
                append(
                    "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n",
                    true,
                )?;
                for msg in messages {
                    let role = msg["role"].as_str().unwrap();
                    append(&format!("<|im_start|>{role}\n"), true)?;
                    if role == "assistant" {
                        append("<think></think>", true)?;
                    }
                    append(msg["content"].as_str().unwrap(), false)?;
                    append("<|im_end|>\n", true)?;
                }
                append("<|im_start|>assistant\n<think></think>", true)?;
                return Ok(ids);
            }
            let ChatTemplate::Jinja(template, path) = &self.template else {
                unreachable!()
            };
            let rendered = self.render_jinja_messages(template, path, messages, false)?;
            let recognize_special = matches!(self.tokenizer, ChatTokenizer::Tiktoken(_));
            Ok(self
                .tokenizer
                .encode(&rendered, recognize_special)?
                .get_ids()
                .to_vec())
        }
    }
}

struct ChatCodec<'a>(&'a tokenizer::Chat);

impl Codec for ChatCodec<'_> {
    fn encode_text(&self, text: &str) -> Vec<u32> {
        self.0
            .tokenizer
            .encode(text, false)
            .map(|ids| ids.get_ids().to_vec())
            .unwrap_or_default()
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.0.tokenizer.decode(ids, false).unwrap_or_default()
    }
}

// ---------------------------------------------------------------------------
// Dual-track F_NOCACHE context cache adapter.

pub struct NativeContextStore {
    cache: Arc<SessionCache>,
    policy: EphemeralColdPolicy,
    ephemeral: Mutex<HashMap<String, Arc<EphemeralStore>>>,
}

impl NativeContextStore {
    pub fn open(dir: &Path, encrypted_ephemeral: bool) -> Result<Self> {
        let policy = if encrypted_ephemeral {
            EphemeralColdPolicy::Encrypted
        } else {
            EphemeralColdPolicy::MemoryOnly
        };
        let cache = SessionCache::open(dir).map_err(|error| {
            Fault::new(
                "storage_unavailable",
                format!("Context store initialization failed: {error}"),
            )
        })?;
        Ok(Self {
            cache: Arc::new(cache),
            policy,
            ephemeral: Mutex::new(HashMap::new()),
        })
    }

    pub fn durable(&self) -> &ContextStore {
        self.cache.store()
    }

    pub fn scope_ephemeral(&self, id: &str) -> Result<Arc<EphemeralStore>> {
        let mut guard = self.ephemeral.lock().unwrap();
        if let Some(existing) = guard.get(id) {
            return Ok(existing.clone());
        }
        let created = Arc::new(self.durable().ephemeral(self.policy).map_err(|error| {
            Fault::new(
                "storage_unavailable",
                format!("Ephemeral context store failed: {error}"),
            )
        })?);
        guard.insert(id.to_owned(), created.clone());
        Ok(created)
    }
}

impl ContextStoreBackend for NativeContextStore {
    fn contains_tip(&self, scope: &ContextScope, key: &[u8; 32]) -> bool {
        let block = BlockKey(*key);
        match scope {
            ContextScope::Durable => self.durable().lease(block).is_some(),
            ContextScope::Ephemeral(id) => {
                let store = self.ephemeral.lock().unwrap().get(id).cloned();
                store.is_some_and(|store| store.restore(block).ok().flatten().is_some())
            }
        }
    }

    fn session_scope(&self, scope: &ContextScope) -> Option<CacheScope> {
        match scope {
            ContextScope::Durable => Some(CacheScope::durable(self.cache.clone())),
            ContextScope::Ephemeral(id) => {
                let store = self.scope_ephemeral(id).ok()?;
                Some(CacheScope::ephemeral(self.cache.clone(), store))
            }
        }
    }

    fn release_scope(&self, scope: &ContextScope) {
        if let ContextScope::Ephemeral(id) = scope
            && let Some(store) = self.ephemeral.lock().unwrap().remove(id)
        {
            std::thread::spawn(move || {
                let _ = store.disconnect();
            });
        }
    }
}

pub fn open_context_store(
    dir: Option<&Path>,
    encrypted_ephemeral: bool,
) -> Result<Arc<dyn ContextStoreBackend>> {
    match dir {
        Some(path) => Ok(Arc::new(NativeContextStore::open(
            path,
            encrypted_ephemeral,
        )?)),
        None => Ok(Arc::new(NoContextStore)),
    }
}

// ---------------------------------------------------------------------------
// Text engine adapter (Dialect + ReplaySeg + StreamParser + Grammar + Gumbel).

pub struct NativeText {
    checkpoint: PathBuf,
    weights: Option<[u8; 32]>,
    model: Model,
    chat: Arc<tokenizer::Chat>,
    dialect: Option<Dialect>,
    vocab: OnceLock<Arc<Vocabulary>>,
    vocab_size: usize,
    lane_base_bytes: u64,
    lane_bytes_per_token: u64,
    lane_reserve_tokens: u64,
    precision: PrecisionMode,
    checkpoint_bytes: u64,
    streamable_table_bytes: u64,
    loaded_resident: OnceLock<Memory>,
    /// Set once the device thread loads the model, with the lanes one batched call takes.
    layout: OnceLock<(TextLayout, usize)>,
}

pub struct NoText;
pub struct NoImages;

impl TextEngineBackend for NoText {
    fn models(&self) -> Vec<Model> {
        Vec::new()
    }
    fn prepare(&self, _: TextRequest) -> Result<PreparedText> {
        Err(unavailable())
    }
}

impl ImageEngineBackend for NoImages {
    fn available(&self) -> bool {
        false
    }
    fn prepare(&self, _: ImageJob) -> Result<Prepared<dyn ImageRun>> {
        Err(Fault::new(
            "unsupported_backend",
            "No fence-capable image backend is configured",
        ))
    }
}

fn unavailable() -> Fault {
    Fault::new(
        "device_unavailable",
        "The checkpoint could not be initialized or evaluated",
    )
}

fn unsupported(message: &str) -> Fault {
    Fault::new("unsupported_backend", message)
}

impl NativeText {
    pub fn load(config: TextModelConfig) -> Result<Self> {
        if config.id.is_empty()
            || config.lane_base_bytes == 0
            || config.lane_bytes_per_token == 0
            || config.lane_reserve_tokens < 2
        {
            return Err(Fault::new(
                "invalid_config",
                "A model ID, nonzero lane estimates and a lane reserve of two or more tokens are required",
            ));
        }
        let target = match config.convert_target.as_deref() {
            None => vesperforge::quant_convert::Target::Auto,
            Some(target) => target
                .parse()
                .map_err(|error: String| Fault::new("invalid_config", &error))?,
        };
        vesperforge::quant_convert::set_options(vesperforge::quant_convert::Options {
            target,
            cache: config.quant_cache_dir.clone(),
        });
        let checkpoint = config
            .checkpoint
            .canonicalize()
            .map_err(|_| unavailable())?;
        let gguf = gguf::is_gguf(&checkpoint)
            .then(|| gguf::Checkpoint::open(&checkpoint))
            .transpose()
            .map_err(|error| {
                eprintln!("GGUF initialization failed: {error}");
                unavailable()
            })?;
        let raw: Value = match &gguf {
            Some(gguf) => gguf.config().map_err(|error| {
                eprintln!("GGUF configuration failed: {error}");
                unavailable()
            })?,
            None => std::fs::read(checkpoint.join("config.json"))
                .ok()
                .and_then(|data| serde_json::from_slice(&data).ok())
                .ok_or_else(unavailable)?,
        };
        let max_position_embeddings = raw["text_config"]["max_position_embeddings"]
            .as_u64()
            .or_else(|| raw["max_position_embeddings"].as_u64())
            .filter(|&n| n > 0)
            .ok_or_else(unavailable)?;
        let vocab_size = raw["text_config"]["vocab_size"]
            .as_u64()
            .or_else(|| raw["vocab_size"].as_u64())
            .filter(|&n| n > 0)
            .unwrap_or(262_144) as usize;
        let chat = match &gguf {
            Some(gguf) => tokenizer::Chat::from_gguf(&checkpoint, gguf),
            None => tokenizer::Chat::load(&checkpoint),
        };
        let chat = Arc::new(chat.map_err(|error| {
            eprintln!("Tokenizer initialization failed: {error}");
            unavailable()
        })?);
        let dialect = [raw["text_config"]["model_type"].as_str(), raw["model_type"].as_str()]
            .into_iter()
            .flatten()
            .find_map(DialectKind::from_model_type)
            .and_then(|kind| {
                let ids = ControlIds::resolve(
                    kind,
                    |token| chat.tokenizer.token_to_id(token),
                    &chat.eos_token_ids,
                )
                .ok()?;
                Dialect::new(kind, ids).ok()
            });
        let checkpoint_bytes = if let Some(gguf) = &gguf {
            gguf.resident_bytes()
        } else {
            std::fs::read_dir(&checkpoint)
                .map_err(|_| unavailable())?
                .try_fold(0_u64, |total, entry| {
                    let entry = entry.map_err(|_| unavailable())?;
                    if entry
                        .path()
                        .extension()
                        .is_some_and(|ext| ext == "safetensors")
                    {
                        let size = entry.path().metadata().map_err(|_| unavailable())?.len();
                        return total.checked_add(size).ok_or_else(unavailable);
                    }
                    Ok(total)
                })?
        };
        if checkpoint_bytes == 0 {
            return Err(unavailable());
        }
        let streamable_table_bytes =
            vesperforge::text::streamable_table_bytes(&checkpoint).min(checkpoint_bytes);
        let weights =
            session_cache::weights_fingerprint_in_cache(&checkpoint, config.quant_cache_dir.as_deref())
                .ok();
        Ok(Self {
            checkpoint,
            weights,
            model: Model {
                id: config.id,
                max_position_embeddings,
            },
            chat,
            dialect,
            vocab: OnceLock::new(),
            vocab_size,
            lane_base_bytes: config.lane_base_bytes,
            lane_bytes_per_token: config.lane_bytes_per_token,
            lane_reserve_tokens: config.lane_reserve_tokens,
            precision: config.precision,
            checkpoint_bytes,
            streamable_table_bytes,
            loaded_resident: OnceLock::new(),
            layout: OnceLock::new(),
        })
    }

    pub fn resident_memory(&self) -> Memory {
        self.loaded_resident.get().copied().unwrap_or(Memory {
            wired: self.checkpoint_bytes,
            peak: self.checkpoint_bytes,
        })
    }

    pub fn minimum_resident_memory(&self) -> Memory {
        self.loaded_resident.get().copied().unwrap_or_else(|| {
            let bytes = self.checkpoint_bytes.saturating_sub(self.streamable_table_bytes);
            Memory {
                wired: bytes,
                peak: bytes,
            }
        })
    }

    fn vocabulary(&self) -> Arc<Vocabulary> {
        self.vocab
            .get_or_init(|| {
                let bytes = (0..self.vocab_size as u32)
                    .map(|id| self.chat.tokenizer.raw_token_bytes(id))
                    .collect();
                Arc::new(Vocabulary::new(bytes))
            })
            .clone()
    }

    /// Called on the device owner before any session is created. Limits left open by the
    /// configuration take the checkpoint's defaults. The model loads for `lanes` concurrent
    /// lanes, so batch kernels are chosen before the load-time prewarm. A loader that fails
    /// gives way to the next weaker one: the MTP head goes first, then the NAX route.
    pub fn start_device(
        &self,
        wired_limit: Option<u64>,
        cache_limit: Option<u64>,
        lanes: usize,
    ) -> Result<Box<dyn Device>> {
        unsafe extern "C" {
            fn vf_glm_wired_exchange(requested: u64, previous: *mut u64) -> bool;
        }
        let policy = load_policy::resolve(
            &LoadPolicyInput::serve_with_precision(self.precision),
            &Checkpoint::probe(&self.checkpoint),
            &EnvKnobs::from_env(),
        );
        let wired_limit = wired_limit.or_else(|| {
            load_policy::default_wired_bytes(&self.checkpoint, policy.wired_candidates_gib)
        });
        let cache_limit = cache_limit.or(policy.cache_limit_bytes);
        let mut previous = 0;
        if wired_limit.is_some_and(|limit| !unsafe { vf_glm_wired_exchange(limit, &mut previous) })
            || cache_limit.is_some_and(|limit| load_policy::exchange_cache_limit(limit).is_err())
        {
            return Err(Fault::new(
                "invalid_config",
                "MLX rejected an allocator limit",
            ));
        }
        let streams = lanes.clamp(1, text_engine::MAX_BATCH);
        let mut load = policy.load;
        let model = loop {
            match load.load_batch(&self.checkpoint, streams, |_| Ok(())) {
                Ok(model) => break model,
                Err(error) => match load.degrade() {
                    Some(next) => {
                        eprintln!("vesperforge: {load:?} load failed ({error}); trying {next:?}");
                        load = next;
                    }
                    None => {
                        eprintln!("Checkpoint initialization failed: {error}");
                        return Err(unavailable());
                    }
                },
            }
        };
        let resident = self.checkpoint_bytes.saturating_sub(model.streamed_table_bytes());
        let _ = self.loaded_resident.set(Memory { wired: resident, peak: resident });
        let _ = self.layout.set((model.layout(), streams));
        Ok(Box::new(OwnedDevice::new(Rc::new(model), |model| ModelDevice::new(model))))
    }
}

fn text_parts(value: &Value) -> Result<String> {
    if let Some(text) = value.as_str() {
        return Ok(text.into());
    }
    let parts = value
        .as_array()
        .ok_or_else(|| crate::text_api::invalid("A message requires content"))?;
    let mut text = String::new();
    for part in parts {
        match part["type"].as_str() {
            Some("input_text" | "output_text" | "text" | "reasoning_text" | "summary_text") => {
                text.push_str(
                    part["text"]
                        .as_str()
                        .ok_or_else(|| crate::text_api::invalid("A text part requires text"))?,
                );
            }
            Some("input_image") => {
                return Err(unsupported(
                    "The checkpoint adapter has no multimodal execution binding",
                ));
            }
            _ => {
                return Err(unsupported(
                    "The input part is unavailable in the checkpoint adapter",
                ));
            }
        }
    }
    Ok(text)
}

fn messages(input: &Value, out: &mut Vec<Value>) -> Result<()> {
    if let Some(text) = input.as_str() {
        out.push(json!({"role":"user","content":text}));
        return Ok(());
    }
    for item in input
        .as_array()
        .ok_or_else(|| crate::text_api::invalid("Invalid input items"))?
    {
        if item["type"].as_str().is_some_and(|kind| kind != "message") {
            return Err(unsupported(
                "The input item is unavailable in the checkpoint adapter",
            ));
        }
        let role = match item["role"].as_str() {
            Some("developer" | "system") => "system",
            Some("assistant") => "assistant",
            Some("user") => "user",
            _ => return Err(crate::text_api::invalid("Unsupported input role")),
        };
        out.push(json!({"role":role,"content":text_parts(&item["content"])?}));
    }
    Ok(())
}

fn append_history_items(input: &Value, out: &mut Vec<HistoryItem>) -> Result<()> {
    if let Some(text) = input.as_str() {
        out.push(HistoryItem::User(text.into()));
        return Ok(());
    }
    let items = input
        .as_array()
        .ok_or_else(|| crate::text_api::invalid("Invalid input items"))?;
    let mut pending_assistant: Option<AssistantTurn> = None;
    let flush_assistant = |pending: &mut Option<AssistantTurn>, out: &mut Vec<HistoryItem>| {
        if let Some(turn) = pending.take() {
            out.push(HistoryItem::Assistant(turn));
        }
    };
    for item in items {
        match item["type"].as_str() {
            None | Some("message") => {
                let role = item["role"].as_str().unwrap_or("user");
                let text = text_parts(&item["content"])?;
                match role {
                    "developer" | "system" => {
                        flush_assistant(&mut pending_assistant, out);
                        out.push(HistoryItem::System(text));
                    }
                    "user" => {
                        flush_assistant(&mut pending_assistant, out);
                        out.push(HistoryItem::User(text));
                    }
                    "assistant" => {
                        let turn = pending_assistant.get_or_insert_with(AssistantTurn::default);
                        turn.content.push_str(&text);
                    }
                    _ => return Err(crate::text_api::invalid("Unsupported input role")),
                }
            }
            Some("reasoning") => {
                let turn = pending_assistant.get_or_insert_with(AssistantTurn::default);
                let text = if item["content"].is_array() {
                    text_parts(&item["content"])?
                } else if item["summary"].is_array() {
                    text_parts(&item["summary"])?
                } else {
                    String::new()
                };
                if !text.is_empty() {
                    turn.reasoning
                        .get_or_insert_with(String::new)
                        .push_str(&text);
                }
            }
            Some("function_call") => {
                let call_id = item["call_id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| crate::text_api::invalid("function_call requires call_id"))?;
                let name = item["name"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| crate::text_api::invalid("function_call requires name"))?;
                let arguments_json = item["arguments"]
                    .as_str()
                    .ok_or_else(|| crate::text_api::invalid("function_call requires arguments"))?;
                let turn = pending_assistant.get_or_insert_with(AssistantTurn::default);
                turn.tool_calls.push(ToolCallItem {
                    call_id: call_id.into(),
                    name: name.into(),
                    arguments_json: arguments_json.into(),
                });
            }
            Some("function_call_output") => {
                flush_assistant(&mut pending_assistant, out);
                let call_id = item["call_id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        crate::text_api::invalid("function_call_output requires call_id")
                    })?;
                let output = match &item["output"] {
                    Value::String(s) => s.clone(),
                    other if !other.is_null() => other.to_string(),
                    _ => {
                        return Err(crate::text_api::invalid(
                            "function_call_output requires output",
                        ));
                    }
                };
                out.push(HistoryItem::ToolResult {
                    call_id: call_id.into(),
                    output,
                });
            }
            _ => {
                return Err(unsupported(
                    "The input item is unavailable in the checkpoint adapter",
                ));
            }
        }
    }
    flush_assistant(&mut pending_assistant, out);
    Ok(())
}

fn stored_turn_assistant(turn: &Turn) -> Result<AssistantTurn> {
    let mut items = Vec::new();
    append_history_items(&Value::Array(turn.output.clone()), &mut items)?;
    let mut out = AssistantTurn {
        replay: turn.replay.clone(),
        ..AssistantTurn::default()
    };
    for item in items {
        if let HistoryItem::Assistant(part) = item {
            if let Some(r) = part.reasoning {
                out.reasoning.get_or_insert_with(String::new).push_str(&r);
            }
            out.content.push_str(&part.content);
            out.tool_calls.extend(part.tool_calls);
        }
    }
    Ok(out)
}

fn resolve_tool_choice(
    mut tools: Vec<ToolDef>,
    choice: &Value,
) -> Result<(Vec<ToolDef>, bool, bool)> {
    if let Some(mode) = choice.as_str() {
        return match mode {
            "none" => Ok((Vec::new(), false, false)),
            "auto" => {
                let enabled = !tools.is_empty();
                Ok((tools, enabled, false))
            }
            "required" => {
                if tools.is_empty() {
                    return Err(crate::text_api::invalid(
                        "tool_choice=required needs at least one declared tool",
                    ));
                }
                Ok((tools, true, true))
            }
            _ => Err(crate::text_api::invalid("Unsupported tool_choice")),
        };
    }
    if let Some(kind) = choice["type"].as_str() {
        return match kind {
            "none" => Ok((Vec::new(), false, false)),
            "auto" => {
                let enabled = !tools.is_empty();
                Ok((tools, enabled, false))
            }
            "required" => {
                if tools.is_empty() {
                    return Err(crate::text_api::invalid(
                        "tool_choice=required needs at least one declared tool",
                    ));
                }
                Ok((tools, true, true))
            }
            "function" => {
                let name = choice["name"]
                    .as_str()
                    .or_else(|| choice["function"]["name"].as_str())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        crate::text_api::invalid("function tool_choice requires a name")
                    })?;
                tools.retain(|t| t.name == name);
                if tools.is_empty() {
                    return Err(crate::text_api::invalid(format!(
                        "tool_choice names undeclared function `{name}`"
                    )));
                }
                Ok((tools, true, true))
            }
            _ => Err(crate::text_api::invalid("Unsupported tool_choice.type")),
        };
    }
    Err(crate::text_api::invalid("Invalid tool_choice"))
}

fn reasoning_enabled(reasoning: &Value) -> bool {
    if let Some(flag) = reasoning.as_bool() {
        return flag;
    }
    if let Some(effort) = reasoning["effort"].as_str() {
        return !matches!(effort, "none" | "off");
    }
    reasoning["summary"].is_string()
}

impl TextEngineBackend for NativeText {
    fn models(&self) -> Vec<Model> {
        vec![self.model.clone()]
    }

    fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
        let (layout, width) = *self.layout.get().ok_or_else(unavailable)?;
        let parsed_tools = dialect::canonical_tools(&request.tools)
            .map_err(|e| crate::text_api::invalid(e.to_string()))?;
        let (tools, tools_enabled, strict_tools) =
            resolve_tool_choice(parsed_tools, &request.tool_choice)?;
        let thinking = reasoning_enabled(&request.reasoning);

        let (ids, starts_in_reasoning, reasoning_prefix) =
            if let Some(dialect) = &self.dialect {
                let mut items = Vec::new();
                if let Some(instructions) = &request.instructions {
                    items.push(HistoryItem::System(instructions.clone()));
                }
                for turn in &request.history {
                    append_history_items(&turn.input, &mut items)?;
                    items.push(HistoryItem::Assistant(stored_turn_assistant(turn)?));
                }
                append_history_items(&request.input, &mut items)?;
                let options = RenderOptions {
                    tools: tools.clone(),
                    thinking,
                    ..RenderOptions::default()
                };
                let plan = dialect
                    .assemble(&items, &options, &ChatCodec(&self.chat))
                    .map_err(|e| crate::text_api::invalid(e.to_string()))?;
                let prefix = if plan.starts_in_reasoning {
                    plan.ids
                        .iter()
                        .rposition(|&id| id == dialect.ids.think_open)
                        .map(|at| plan.ids[at..].to_vec())
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                (plan.ids, plan.starts_in_reasoning, prefix)
            } else {
                if tools_enabled {
                    return Err(unsupported(
                        "The checkpoint has no tool-calling dialect binding",
                    ));
                }
                let mut transcript = Vec::new();
                if let Some(instructions) = &request.instructions {
                    transcript.push(json!({"role":"system","content":instructions}));
                }
                for turn in &request.history {
                    messages(&turn.input, &mut transcript)?;
                    messages(&json!(turn.output), &mut transcript)?;
                }
                messages(&request.input, &mut transcript)?;
                let ids = self.chat.transcript(&transcript).map_err(|_| {
                    crate::text_api::invalid("The checkpoint could not render the input")
                })?;
                (ids, false, Vec::new())
            };

        let count = ids.len() as u64;
        let context = request.model.max_position_embeddings;
        let limit = if request.generate {
            request
                .sampling
                .max_output_tokens
                .unwrap_or_else(|| context.saturating_sub(count))
        } else {
            0
        };
        let size = count
            .checked_add(limit)
            .filter(|&n| n <= context && n != 0)
            .ok_or_else(context_error)?;
        if count == 0 || request.generate && limit == 0 {
            return Err(context_error());
        }

        let stop_rules = StopRules::from_spec(&request.sampling, &self.chat.eos_token_ids);
        let terminal = stop_rules.terminal_ids();
        let grammar_spec = match &request.sampling.contract {
            OutputContract::Unconstrained if strict_tools => Some(GrammarSpec::ToolCalls {
                tools: tools.clone(),
                parallel: request.parallel_tool_calls,
                starts_in_reasoning,
            }),
            OutputContract::Unconstrained => None,
            _ if starts_in_reasoning => {
                return Err(crate::text_api::invalid(
                    "Structured JSON output requires reasoning effort set to none",
                ));
            }
            OutputContract::JsonObject => Some(GrammarSpec::Json {
                schema: None,
                strict: true,
            }),
            OutputContract::JsonSchema {
                canonical_schema_json,
                ..
            } => Some(GrammarSpec::Json {
                schema: Some(
                    serde_json::from_str(canonical_schema_json)
                        .map_err(|_| crate::text_api::invalid("Invalid JSON Schema"))?,
                ),
                strict: true,
            }),
        };
        let grammar = grammar_spec
            .map(|spec| {
                Grammar::compile(&spec, self.dialect.as_ref(), self.vocabulary(), &terminal)
                    .map(Arc::new)
            })
            .transpose()
            .map_err(|e| crate::text_api::invalid(e.to_string()))?;
        let greedy = request.sampling.is_greedy_unconstrained() && grammar.is_none();
        let parser = self.dialect.as_ref().map(|dialect| {
            StreamParser::new(ParserConfig {
                dialect: dialect.clone(),
                tools,
                starts_in_reasoning,
                reasoning_prefix,
                parallel_tool_calls: request.parallel_tool_calls,
                tools_enabled,
                call_id_prefix: format!("call_{}", request.id),
            })
        });

        let budget = LaneBudget {
            base: self.lane_base_bytes,
            per_token: self.lane_bytes_per_token,
            step_tokens: self.lane_reserve_tokens,
            max_tokens: size,
        };
        let plan = text_engine::lane_plan(
            layout.kind(),
            layout.mtp_loaded(),
            self.precision,
            size as usize,
            width,
        );
        let mtp = text_engine::lane_mtp(layout.mtp_loaded(), plan, greedy);
        let snapshots = self
            .weights
            .zip(request.context_store.session_scope(&request.scope))
            .map(|(weights, scope)| {
                let canonical = layout.session_cache_domain(weights, plan, mtp, false);
                let ragged = layout.session_cache_domain(weights, plan, mtp, true);
                // Probe snapshot metadata only (zero payload reads). The winning domain's
                // payload is read on a worker thread only after admission reserves a lease.
                let boundaries = layout.prefill_boundaries(ids.len());
                let plan = text_engine::pick_snapshot(
                    self.precision,
                    scope.probe(&canonical, &ids, &boundaries),
                    || scope.probe_ragged(&canonical, &ragged, &ids, &boundaries),
                    |plan| plan.end,
                );
                Snapshots { scope, canonical, ragged, plan, restored: None }
            });
        let constraint = grammar.map(Constraint::new);
        let readout = Readout {
            mask: constraint.as_ref().map(Constraint::mask),
            spec: request.sampling,
        };
        let chat = self.chat.clone();
        let decoder = Decoder::new(chat.clone(), |chat| {
            let mut decoder = chat.tokenizer.decode_stream(true);
            Box::new(move |id| decoder.step(id))
        });
        Ok(PreparedText {
            lane: LaneSpec {
                open: SessionOpen {
                    prompt: ids,
                    context: Some(budget.reserve(count) as usize),
                    stop_ids: terminal,
                    mode: self.precision,
                    plan,
                    mtp,
                    snapshots,
                },
                readout,
                limit,
            },
            budget,
            run: Box::new(NativeRun {
                chat,
                decoder,
                parser,
                constraint,
                stop_rules,
                id: request.id,
                input_tokens: count,
                cached_tokens: 0,
                tip: None,
                limit,
                tokens: Vec::new(),
                text: String::new(),
            }),
        })
    }
}

fn context_error() -> Fault {
    Fault::new(
        "invalid_request",
        "Input and generation exceed the checkpoint context window",
    )
}

self_cell::self_cell! {
    /// The loaded model and the sessions of every text lane, on the device thread.
    struct OwnedDevice {
        owner: Rc<TextModel>,
        #[not_covariant]
        dependent: ModelDevice,
    }
}

impl Device for OwnedDevice {
    fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
        self.with_dependent_mut(|_, device| device.open(slot, open))
    }
    fn close(&mut self, slot: usize) {
        self.with_dependent_mut(|_, device| device.close(slot));
    }
    fn set_context_limit(&mut self, slot: usize, context_len: usize) -> std::result::Result<(), TextError> {
        self.with_dependent_mut(|_, device| device.set_context_limit(slot, context_len))
    }
    fn facts(&self, slot: usize) -> Facts {
        self.with_dependent(|_, device| device.facts(slot))
    }
    fn prefill(&mut self, slot: usize, readout: &Readout) -> std::result::Result<Option<u32>, TextError> {
        self.with_dependent_mut(|_, device| device.prefill(slot, readout))
    }
    fn prefill_cohort(&mut self, slots: &[usize]) -> Vec<std::result::Result<CohortPrefill, TextError>> {
        self.with_dependent_mut(|_, device| device.prefill_cohort(slots))
    }
    fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
        self.with_dependent_mut(|_, device| device.decode(lanes))
    }
    fn decode_one(&mut self, slot: usize, token: u32, readout: &Readout) -> std::result::Result<u32, TextError> {
        self.with_dependent_mut(|_, device| device.decode_one(slot, token, readout))
    }
    fn mtp_draft(&mut self, slot: usize, token: u32) -> std::result::Result<u32, TextError> {
        self.with_dependent_mut(|_, device| device.mtp_draft(slot, token))
    }
    fn mtp_verify(&mut self, lanes: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> {
        self.with_dependent_mut(|_, device| device.mtp_verify(lanes))
    }
    fn capture(&mut self, slot: usize, ragged: bool) -> Option<[u8; 32]> {
        self.with_dependent_mut(|_, device| device.capture(slot, ragged))
    }
    fn streamed_table_bytes(&self) -> u64 {
        self.with_dependent(|_, device| device.streamed_table_bytes())
    }
    fn take_evicted_table_bytes(&mut self) -> u64 {
        self.with_dependent_mut(|_, device| device.take_evicted_table_bytes())
    }
    fn evict(&mut self) -> u64 {
        self.with_dependent_mut(|_, device| device.evict())
    }
    fn now(&self) -> Duration {
        self.with_dependent(|_, device| device.now())
    }
}

type Decode<'a> = Box<dyn FnMut(u32) -> tokenizer::CliResult<Option<String>> + Send + 'a>;

self_cell::self_cell! {
    struct Decoder {
        owner: Arc<tokenizer::Chat>,
        #[not_covariant]
        dependent: Decode,
    }
}

/// The protocol state of one text response: stop rules, the output grammar, the dialect
/// parser and the detokenizer.
struct NativeRun {
    chat: Arc<tokenizer::Chat>,
    decoder: Decoder,
    parser: Option<StreamParser>,
    constraint: Option<Constraint>,
    stop_rules: StopRules,
    id: String,
    input_tokens: u64,
    /// Prompt tokens restored from a snapshot instead of prefilled.
    cached_tokens: u64,
    tip: Option<[u8; 32]>,
    limit: u64,
    tokens: Vec<u32>,
    text: String,
}

impl NativeRun {
    fn finish(
        &mut self,
        stop_token: Option<u32>,
        reason: StopReason,
        mut events: Vec<SemanticEvent>,
    ) -> Result<TextStep> {
        let output_tokens = self.tokens.len() as u64;
        let (stop_reason, replay) = if let Some(parser) = self.parser.as_mut() {
            let outcome = parser.finish(stop_token, reason);
            events.extend(parser.take_events());
            (outcome.stop_reason, outcome.replay)
        } else {
            let replay = if self.tokens.is_empty() {
                Vec::new()
            } else {
                vec![ReplaySeg {
                    kind: ReplaySegKind::Content,
                    token_ids: std::mem::take(&mut self.tokens),
                    item_hash: Sha256::digest(self.text.as_bytes()).into(),
                }]
            };
            (reason, replay)
        };
        Ok(TextStep::Finished {
            events,
            terminal: SemanticEvent::Completed {
                output_tokens,
                stop_reason,
                replay_segments: replay,
                tip_block_key: self.tip,
            },
        })
    }
}

impl TextRun for NativeRun {
    fn start(&mut self, opened: Opened, token: u32) -> Result<TextStep> {
        self.cached_tokens = opened.cached_tokens as u64;
        self.tip = self.tip.or(opened.tip);
        let started = SemanticEvent::ResponseStarted {
            response_id: self.id.clone(),
            input_tokens: self.input_tokens,
            cached_tokens: self.cached_tokens,
        };
        if self.limit == 0 {
            return self.finish(None, StopReason::EndTurn, vec![started]);
        }
        Ok(match self.accept(token)? {
            TextStep::Decode(events) => TextStep::Decode([vec![started], events].concat()),
            TextStep::Finished { events, terminal } => TextStep::Finished {
                events: [vec![started], events].concat(),
                terminal,
            },
        })
    }

    fn accept(&mut self, token: u32) -> Result<TextStep> {
        let produced = self.tokens.len() as u64;
        if let Some(Stop::Token(stop_id)) = self.stop_rules.check(token, produced) {
            let reason = if self.chat.is_eos(stop_id) {
                StopReason::EndTurn
            } else {
                StopReason::StopSequence
            };
            return self.finish(Some(stop_id), reason, Vec::new());
        }

        if let Some(constraint) = self.constraint.as_mut() {
            constraint
                .advance(token)
                .map_err(|e| Fault::new("grammar_violation", e.to_string()))?;
        }
        self.tokens.push(token);

        let mut events = Vec::new();
        let mut stop_after_call = false;
        if let Some(parser) = self.parser.as_mut() {
            let raw = self.chat.tokenizer.raw_token_bytes(token).unwrap_or_default();
            if parser.push(token, &raw) == Step::StopAfterFirstCall {
                stop_after_call = true;
            }
            events.extend(parser.take_events());
        } else {
            let delta = self
                .decoder
                .with_dependent_mut(|_, decode| decode(token))
                .map_err(|_| unavailable())?;
            if let Some(text) = delta {
                self.text.push_str(&text);
                events.push(SemanticEvent::OutputTextDelta {
                    item_index: 0,
                    text,
                });
            }
        }

        if stop_after_call {
            return self.finish(None, StopReason::ToolCalls, events);
        }
        if self.tokens.len() as u64 >= self.limit {
            return self.finish(None, StopReason::MaxOutputTokens, events);
        }
        Ok(TextStep::Decode(events))
    }

    fn captured(&mut self, tip: [u8; 32]) {
        self.tip = Some(tip);
    }

    fn mask(&self) -> Option<Arc<TokenMask>> {
        self.constraint.as_ref().map(Constraint::mask)
    }

    fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
        if self.tokens.is_empty() {
            return Err(fault);
        }
        self.finish(None, StopReason::MemoryPressure, Vec::new())
    }

    fn interrupt(&mut self) -> SemanticEvent {
        SemanticEvent::Interrupted {
            output_tokens: self.tokens.len() as u64,
            rolled_back_to_turn_start: true,
        }
    }
}

// ---------------------------------------------------------------------------
// Image & Super-Resolution engine adapter (MOSS block-yield + ImagePipeline).

struct ConfiguredMoss {
    config: ImageModelConfig,
    tokenizer: Arc<Tokenizer>,
}

pub struct NativeImages {
    moss: Option<Arc<ConfiguredMoss>>,
    upscale_models: BTreeMap<String, PathBuf>,
    registry: Arc<UpscalerRegistry>,
}

impl NativeImages {
    pub fn load(
        image_model: Option<ImageModelConfig>,
        upscale_models: BTreeMap<String, PathBuf>,
    ) -> Result<Self> {
        let moss = match image_model {
            Some(mut config) => {
                if config.id.is_empty() || config.lane_wired_bytes == 0 || config.lane_peak_bytes == 0
                {
                    return Err(Fault::new(
                        "invalid_config",
                        "An image model ID and nonzero memory estimates are required",
                    ));
                }
                config.transformer = config.transformer.canonicalize().map_err(|_| unavailable())?;
                config.text_encoder =
                    config.text_encoder.canonicalize().map_err(|_| unavailable())?;
                config.vae = config.vae.canonicalize().map_err(|_| unavailable())?;
                config.tokenizer = config.tokenizer.canonicalize().map_err(|_| unavailable())?;
                if let Some(dir) = &config.lora_dir {
                    config.lora_dir = Some(dir.canonicalize().map_err(|_| unavailable())?);
                }
                let tokenizer =
                    Tokenizer::from_file(&config.tokenizer).map_err(|_| unavailable())?;
                Some(Arc::new(ConfiguredMoss {
                    config,
                    tokenizer: Arc::new(tokenizer),
                }))
            }
            None => None,
        };
        let mut normalized_upscale = BTreeMap::new();
        for (name, path) in upscale_models {
            let canonical = path.canonicalize().map_err(|_| unavailable())?;
            normalized_upscale.insert(upscale_key(&name), canonical);
        }
        Ok(Self {
            moss,
            upscale_models: normalized_upscale,
            registry: Arc::new(UpscalerRegistry::default()),
        })
    }

    fn resolve_upscale(&self, model: &str) -> Result<(Option<crate::protocol::UpscaleModelKind>, PathBuf)> {
        let key = upscale_key(model);
        let kind = upscale::parse_kind(model);
        if let Some(path) = self.upscale_models.get(&key) {
            return Ok((kind, path.clone()));
        }
        if let Some(parsed) = kind {
            let canonical = serde_json::to_value(parsed)
                .ok()
                .and_then(|v| v.as_str().map(upscale_key));
            if let Some(canon_key) = canonical
                && let Some(path) = self.upscale_models.get(&canon_key)
            {
                return Ok((Some(parsed), path.clone()));
            }
        }
        Err(Fault::new(
            "model_not_found",
            format!("Upscale model `{model}` is not configured"),
        ))
    }

    fn resolve_processors(&self, specs: &[ProcessorSpec]) -> Result<Vec<ProcessorSpec>> {
        let mut out = Vec::with_capacity(specs.len());
        for spec in specs {
            match spec {
                ProcessorSpec::Upscale(u) => {
                    let weights = if u.weights.as_os_str().is_empty() {
                        let Some(kind) = u.model else {
                            return Err(crate::text_api::invalid(
                                "upscale post-processor requires a configured model",
                            ));
                        };
                        let name = serde_json::to_value(kind)
                            .ok()
                            .and_then(|v| v.as_str().map(str::to_owned))
                            .unwrap_or_default();
                        self.resolve_upscale(&name)?.1
                    } else if let Some(name) = u.weights.to_str()
                        && let Ok((_, path)) = self.resolve_upscale(name)
                    {
                        path
                    } else if !self.upscale_models.values().any(|p| p == &u.weights) {
                        return Err(crate::text_api::invalid(
                            "upscale post-processor weights must match a configured upscale_models entry",
                        ));
                    } else {
                        u.weights.clone()
                    };
                    out.push(ProcessorSpec::Upscale(UpscaleSpec {
                        weights,
                        ..u.clone()
                    }));
                }
                other => out.push(other.clone()),
            }
        }
        Ok(out)
    }
}

fn upscale_key(name: &str) -> String {
    name.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect::<String>()
        .to_ascii_lowercase()
}

fn decode_image_data(encoded: &str) -> Result<Vec<u8>> {
    let payload = match encoded.split_once(";base64,") {
        Some((prefix, rest)) if prefix.starts_with("data:") => rest,
        _ => encoded,
    };
    STANDARD
        .decode(payload.trim())
        .map_err(|_| crate::text_api::invalid("Invalid base64 image payload"))
}

fn moss_prompt_ids(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let formatted = if text.starts_with("<|im_start|>") {
        text.to_owned()
    } else {
        format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n",
            text.trim()
        )
    };
    let ids = tokenizer
        .encode(formatted, false)
        .map_err(|_| crate::text_api::invalid("Failed to tokenize image prompt"))?
        .get_ids()
        .to_vec();
    if ids.is_empty() || ids.len() > 4096 {
        return Err(crate::text_api::invalid(
            "Image prompt token count must be in 1..=4096",
        ));
    }
    Ok(ids)
}

fn resolve_lora_layers(
    loras: &[MossLoraLayer],
    lora_dir: Option<&Path>,
) -> Result<Vec<MossLoraLayer>> {
    let mut resolved = Vec::with_capacity(loras.len());
    for layer in loras {
        let raw = Path::new(&layer.path);
        if raw.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(crate::text_api::invalid(
                "LoRA path must not contain parent directory traversal",
            ));
        }
        let full = match lora_dir {
            Some(root) if raw.is_relative() => root.join(raw),
            Some(root) => {
                let canon = raw
                    .canonicalize()
                    .map_err(|_| crate::text_api::invalid("LoRA file not found"))?;
                if !canon.starts_with(root) {
                    return Err(crate::text_api::invalid(
                        "LoRA path is outside the configured lora_dir",
                    ));
                }
                canon
            }
            None => raw
                .canonicalize()
                .map_err(|_| crate::text_api::invalid("LoRA file not found"))?,
        };
        resolved.push(MossLoraLayer {
            path: full.to_string_lossy().into_owned(),
            scale: layer.scale,
        });
    }
    Ok(resolved)
}

fn capability_fault(error: CapabilityError) -> Fault {
    match error {
        CapabilityError::UnsupportedSlot { message, .. }
        | CapabilityError::UnsupportedControl { message, .. } => unsupported(&message),
        CapabilityError::InvalidField { message, .. } => crate::text_api::invalid(message),
    }
}

impl ImageEngineBackend for NativeImages {
    fn available(&self) -> bool {
        self.moss.is_some() || !self.upscale_models.is_empty()
    }

    fn prepare(&self, request: ImageJob) -> Result<Prepared<dyn ImageRun>> {
        match request {
            ImageJob::Upscale {
                model,
                input,
                scale,
                tile_size,
            } => {
                let (kind, weights) = self.resolve_upscale(&model)?;
                let bytes = decode_image_data(&input)?;
                let frame = ImageFrame::decode(&bytes)
                    .map_err(|e| crate::text_api::invalid(format!("Invalid input image: {e}")))?;
                let spec = UpscaleSpec {
                    model: kind,
                    weights,
                    tile_size: tile_size.unwrap_or(512).max(16),
                    halo: None,
                    whole: false,
                    fp32: false,
                };
                let registry = self.registry.clone();
                // Estimate memory conservatively at 1 GiB wired / 2.5 GiB peak for FP16 tiled SR.
                Ok(Prepared {
                    memory: Memory {
                        wired: 1 << 30,
                        peak: 5 << 29,
                    },
                    start: Box::new(move || {
                        let upscaler = registry.get(&spec).map_err(|e| {
                            Fault::new("device_unavailable", format!("Upscaler load failed: {e}"))
                        })?;
                        if let Some(want) = scale
                            && want != upscaler.scale()
                        {
                            return Err(crate::text_api::invalid(format!(
                                "Model `{model}` has native scale {}x, not {want}x",
                                upscaler.scale()
                            )));
                        }
                        let options = RunOptions {
                            tiling: Tiling::Exact,
                            tile: spec.tile_size,
                            clamp: true,
                        };
                        Ok(Box::new(UpscaleRun {
                            upscaler,
                            frame: Some(frame),
                            options,
                        }))
                    }),
                })
            }
            ImageJob::Generate {
                model,
                prompt,
                negative_prompt,
                size,
                base,
                mask,
                controls,
                references,
                strength,
                loras,
                post_processors,
                seed,
            } => {
                let Some(moss) = self.moss.clone() else {
                    return Err(unsupported("No synthesis model is configured"));
                };
                if model != moss.config.id && model != "moss-image" {
                    return Err(Fault::new(
                        "model_not_found",
                        format!("Image model `{model}` is unavailable"),
                    ));
                }
                let post_processors = self.resolve_processors(&post_processors)?;
                let loras = resolve_lora_layers(&loras, moss.config.lora_dir.as_deref())?;
                let spec = ImageJobSpec {
                    model: "moss-image".into(),
                    prompt: prompt.clone(),
                    negative_prompt: negative_prompt.clone(),
                    base: base.map(|id| ImageInput::Asset { id }),
                    mask: mask.map(|id| MaskInput {
                        image: ImageInput::Asset { id },
                        invert: false,
                    }),
                    references: references
                        .into_iter()
                        .map(|id| ReferenceImage {
                            image: ImageInput::Asset { id },
                            role: ReferenceRole::Style,
                            weight: 1.0,
                        })
                        .collect(),
                    controls: controls
                        .iter()
                        .map(|c| {
                            let kind = c["kind"]
                                .as_str()
                                .and_then(|k| serde_json::from_value(json!(k)).ok())
                                .unwrap_or(ControlKind::Canny);
                            ControlInput {
                                kind,
                                image: ImageInput::Asset { id: "ctrl".into() },
                                strength: 1.0,
                            }
                        })
                        .collect(),
                    strength,
                    size,
                    loras: loras.clone(),
                    seed,
                    count: 1,
                    pre_processors: Vec::new(),
                    post_processors: post_processors.clone(),
                };
                let caps = ModelCapabilities::moss_image();
                caps.validate(&spec).map_err(capability_fault)?;
                let (width, height) = spec.pixels(&caps).map_err(capability_fault)?;

                if !loras.is_empty() {
                    let pristine = PristineSource::open(&moss.config.transformer)
                        .map_err(|_| unavailable())?;
                    let target =
                        TargetModel::from_header(pristine.header()).map_err(|_| unavailable())?;
                    normalize_lora_layers(&loras, &target)
                        .map_err(|e| crate::text_api::invalid(e.to_string()))?;
                }
                let positive = moss_prompt_ids(&moss.tokenizer, &prompt)?;
                let negative =
                    moss_prompt_ids(&moss.tokenizer, negative_prompt.as_deref().unwrap_or(""))?;
                let registry = self.registry.clone();
                let memory = Memory {
                    wired: moss.config.lane_wired_bytes,
                    peak: moss.config.lane_peak_bytes,
                };
                Ok(Prepared {
                    memory,
                    start: Box::new(move || {
                        let pipeline = ImagePipeline::from_specs(&post_processors, &registry)
                            .map_err(|e| crate::text_api::invalid(e.to_string()))?;
                        let model = MOSS_MODELS.with(|slot| -> Result<Rc<RefCell<MossModel>>> {
                            let mut borrow = slot.borrow_mut();
                            if let Some((path, handle)) = borrow.as_ref()
                                && *path == moss.config.transformer
                            {
                                return Ok(handle.clone());
                            }
                            let loaded = MossModel::open(
                                &moss.config.transformer,
                                Some(&moss.config.vae),
                                DenoiseOptions {
                                    route: DenoiseRoute::Environment,
                                    precision: DenoisePrecision::Exact,
                                    ..DenoiseOptions::default()
                                },
                            )
                            .map_err(|e| {
                                eprintln!("MOSS model initialization failed: {e}");
                                unavailable()
                            })?;
                            let rc = Rc::new(RefCell::new(loaded));
                            *borrow = Some((moss.config.transformer.clone(), rc.clone()));
                            Ok(rc)
                        })?;
                        let cond = model
                            .borrow()
                            .encode_text(&moss.config.text_encoder, &positive, &negative, 3.0)
                            .map_err(|e| {
                                Fault::new(
                                    "device_unavailable",
                                    format!("MOSS conditioning failed: {e}"),
                                )
                            })?;
                        let run_req = MossRunRequest {
                            sigmas: None,
                            seed: seed.unwrap_or(42),
                            width: width as i32,
                            height: height as i32,
                            guidance: 3.0,
                            skip_unconditional: None,
                            noise: None,
                            dump: None,
                            loras: &loras,
                        };
                        let run =
                            MossModel::start_owned_run(model, &run_req, &cond).map_err(|e| {
                                Fault::new("device_unavailable", format!("MOSS run start failed: {e}"))
                            })?;
                        Ok(Box::new(MossImageRun {
                            run: Some(run),
                            pipeline,
                        }))
                    }),
                })
            }
        }
    }
}

thread_local! {
    static MOSS_MODELS: RefCell<Option<(PathBuf, Rc<RefCell<MossModel>>)>> = const { RefCell::new(None) };
}

struct UpscaleRun {
    upscaler: Arc<upscale::Upscaler>,
    frame: Option<ImageFrame>,
    options: RunOptions,
}

impl ImageRun for UpscaleRun {
    fn advance(&mut self) -> Result<Option<Asset>> {
        let frame = self.frame.take().ok_or_else(Fault::internal)?;
        let (out, _) = self
            .upscaler
            .run(frame, &self.options, &mut || {})
            .map_err(|e| Fault::new("device_unavailable", format!("Upscale failed: {e}")))?;
        let bytes = out
            .encode(EncodeFormat::Png, 1.0)
            .map_err(|e| Fault::new("invalid_asset", format!("PNG encode failed: {e}")))?;
        Ok(Some(Asset {
            media_type: "image/png",
            bytes,
        }))
    }
}

struct MossImageRun {
    run: Option<OwnedMossRun>,
    pipeline: ImagePipeline,
}

impl ImageRun for MossImageRun {
    fn advance(&mut self) -> Result<Option<Asset>> {
        let run = self.run.as_mut().ok_or_else(Fault::internal)?;
        let progress = run
            .advance(DEFAULT_MOSS_MAX_BLOCKS)
            .map_err(|e| Fault::new("device_unavailable", format!("MOSS step failed: {e}")))?;
        if !progress.done {
            return Ok(None);
        }
        let finished = self.run.take().unwrap();
        let (w, h, rgb_f32) = finished
            .take_rgb_f32()
            .map_err(|e| Fault::new("device_unavailable", format!("MOSS frame readout failed: {e}")))?;
        let frame = ImageFrame::from_f32_rgb(w, h, &rgb_f32)
            .map_err(|e| Fault::new("invalid_asset", format!("Frame upload failed: {e}")))?;
        let frame = self
            .pipeline
            .run(frame, &mut || {})
            .map_err(|e| Fault::new("device_unavailable", format!("Post-processor failed: {e}")))?;
        let bytes = frame
            .encode(EncodeFormat::Png, 1.0)
            .map_err(|e| Fault::new("invalid_asset", format!("PNG encode failed: {e}")))?;
        Ok(Some(Asset {
            media_type: "image/png",
            bytes,
        }))
    }

    fn cancel(&mut self) {
        self.run.take();
    }
}

#[cfg(target_os = "macos")]
pub fn host_total_bytes() -> std::io::Result<u64> {
    let mut bytes = 0_u64;
    let mut size = std::mem::size_of_val(&bytes);
    let status = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&mut bytes as *mut u64).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if status == 0 && size == std::mem::size_of_val(&bytes) {
        Ok(bytes)
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(target_os = "macos")]
#[allow(deprecated)]
pub fn host_available_bytes() -> u64 {
    unsafe extern "C" {
        fn mach_port_deallocate(
            task: libc::mach_port_t,
            name: libc::mach_port_t,
        ) -> libc::kern_return_t;
    }
    unsafe {
        let host = libc::mach_host_self();
        let mut info: libc::vm_statistics64 = std::mem::zeroed();
        let mut count = libc::HOST_VM_INFO64_COUNT;
        let status = libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            (&mut info as *mut libc::vm_statistics64).cast(),
            &mut count,
        );
        mach_port_deallocate(libc::mach_task_self(), host);
        if status == 0 && count == libc::HOST_VM_INFO64_COUNT {
            let pages = u64::from(info.free_count.saturating_sub(info.speculative_count))
                + u64::from(info.external_page_count.min(info.inactive_count));
            pages * libc::sysconf(libc::_SC_PAGESIZE).max(0) as u64
        } else {
            0
        }
    }
}

#[cfg(test)]
mod gguf_tests {
    use super::*;

    #[test]
    fn serve_initializes_gguf_metadata_and_embedded_transcript() {
        fn string(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend((value.len() as u64).to_le_bytes());
            bytes.extend(value.as_bytes());
        }

        let numbers = [
            ("qwen35.embedding_length", 5120u32),
            ("qwen35.block_count", 64),
            ("qwen35.context_length", 2_097_152),
            ("qwen35.attention.head_count", 24),
            ("qwen35.attention.head_count_kv", 4),
            ("qwen35.rope.dimension_count", 64),
            ("qwen35.ssm.group_count", 16),
            ("qwen35.ssm.state_size", 128),
            ("qwen35.ssm.inner_size", 6144),
            ("qwen35.ssm.time_step_rank", 48),
            ("qwen35.ssm.conv_kernel", 4),
            ("tokenizer.ggml.eos_token_id", 1),
        ];
        let strings = [
            ("general.architecture", "qwen35"),
            ("tokenizer.ggml.model", "gpt2"),
            ("tokenizer.chat_template", "{{ messages[0].content }}{{ eos_token }}"),
        ];
        let floats = [
            ("qwen35.attention.layer_norm_rms_epsilon", 1e-6f32),
            ("qwen35.rope.freq_base", 1e7),
        ];
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(((numbers.len() + strings.len() + floats.len() + 3) as u64).to_le_bytes());
        for (key, value) in numbers {
            string(&mut bytes, key);
            bytes.extend(4u32.to_le_bytes());
            bytes.extend(value.to_le_bytes());
        }
        for (key, value) in strings {
            string(&mut bytes, key);
            bytes.extend(8u32.to_le_bytes());
            string(&mut bytes, value);
        }
        for (key, value) in floats {
            string(&mut bytes, key);
            bytes.extend(6u32.to_le_bytes());
            bytes.extend(value.to_le_bytes());
        }
        let vocabulary = [
            "a", "<eos>", "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<|im_start|>", "<|im_end|>",
        ];
        for (key, values) in [
            ("tokenizer.ggml.tokens", vocabulary.as_slice()),
            ("tokenizer.ggml.merges", [].as_slice()),
        ] {
            string(&mut bytes, key);
            bytes.extend(9u32.to_le_bytes());
            bytes.extend(8u32.to_le_bytes());
            bytes.extend((values.len() as u64).to_le_bytes());
            for value in values {
                string(&mut bytes, value);
            }
        }
        string(&mut bytes, "tokenizer.ggml.token_type");
        bytes.extend(9u32.to_le_bytes());
        bytes.extend(4u32.to_le_bytes());
        bytes.extend((vocabulary.len() as u64).to_le_bytes());
        bytes.extend(1u32.to_le_bytes());
        for _ in vocabulary.iter().skip(1) {
            bytes.extend(3u32.to_le_bytes());
        }
        string(&mut bytes, "token_embd.weight");
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(256u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(12u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32) + 144, 0);
        let dir = tempfile::tempdir().unwrap();
        let checkpoint = dir.path().join("test.gguf");
        std::fs::write(&checkpoint, bytes).unwrap();
        let model = NativeText::load(TextModelConfig {
            id: "test".to_owned(),
            checkpoint,
            lane_base_bytes: 1,
            lane_bytes_per_token: 1,
            lane_reserve_tokens: 4096,
            precision: PrecisionMode::Auto,
            convert_target: None,
            quant_cache_dir: Some(dir.path().to_path_buf()),
        }).unwrap();
        assert_eq!(model.models()[0].max_position_embeddings, 2_097_152);
        assert_eq!(model.resident_memory().wired, 160);
        assert_eq!(model.minimum_resident_memory().wired, 160);
        assert!(model.dialect.is_some());
        let messages = [json!({"role": "user", "content": "a"})];
        assert_eq!(model.chat.transcript(&messages).unwrap(), [0, 1]);

        let decoder = Decoder::new(model.chat.clone(), |chat| {
            let mut stream = chat.tokenizer.decode_stream(true);
            Box::new(move |id| stream.step(id))
        });
        let mut run = NativeRun {
            chat: model.chat.clone(),
            decoder,
            parser: None,
            constraint: None,
            stop_rules: StopRules::default(),
            id: "resp_mem".to_owned(),
            input_tokens: 2,
            cached_tokens: 0,
            tip: None,
            limit: 8,
            tokens: Vec::new(),
            text: String::new(),
        };
        let Err(err) = run.finish_on_memory_pressure(Fault::new("memory_pressure", "cap")) else {
            panic!("zero-token memory pressure must fail");
        };
        assert_eq!(err.code, "memory_pressure");

        let opened = Opened { cached_tokens: 0, tip: None, ragged: false };
        assert!(matches!(run.start(opened, 1).unwrap(), TextStep::Decode(_)));
        let step = run
            .finish_on_memory_pressure(Fault::new("memory_pressure", "cap"))
            .unwrap();
        match step {
            TextStep::Finished { terminal, .. } => match terminal {
                SemanticEvent::Completed { output_tokens, stop_reason, .. } => {
                    assert_eq!(output_tokens, 1);
                    assert_eq!(stop_reason, StopReason::MemoryPressure);
                }
                other => panic!("expected Completed, got {other:?}"),
            },
            TextStep::Decode(_) => panic!("expected Finished"),
        }
    }
}
