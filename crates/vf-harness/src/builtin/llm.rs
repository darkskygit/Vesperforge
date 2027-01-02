//! Model backend on `llm_adapter`'s IO-free codec and an async HTTP client.
//!
//! `llm_adapter` builds the request and parses the stream. This module only moves bytes, so a
//! cancelled run drops the response future and the connection closes at once.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::{Duration, Instant};

use llm_adapter::backend::{
    BackendConfig, ChatProtocol, HttpBody, HttpRequest, IncrementalStreamParser, SensitiveString,
    build_http_request,
};
use llm_adapter::core::{
    CoreContent, CoreMessage, CorePromptCache, CoreRequest, CoreRole, CoreToolChoice,
    CoreToolChoiceMode, CoreToolDefinition, CoreUsage, ModelReasoningMode, ReasoningConfig,
    ReasoningOrigin, StreamEvent, model_reasoning_mode,
};
use llm_adapter::stream::{SseFrame, SseFrameDecoder};
use llm_adapter::target::EgressPolicy;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use vf_harness_proto::events::RunProgressStage;
use vf_harness_proto::models::{ModelCatalogStatus, ModelState, ModelStatus};

use crate::ext::BoxFuture;
use crate::kernel::Secret;
use crate::kernel::model::usage::uncached_prompt_tokens;
use crate::kernel::model::{
    CacheProbe, CacheProbeStatus, Delta, Effort, Message, Model, ModelCatalog, ModelError,
    FinishReason, ModelIdentity, ModelMetadata, ModelOption, ModelRequest, ModelSelection, ModelTurn,
    ModelWindows, Progress, ResidencyOutcome, TitleGenerator, TitleInput, ToolCallDelta,
    ToolCallReq, Usage, is_public_model_id, title_messages,
};

/// Stream event in which `vesperforge serve` reports the stage of a response.
const PROGRESS_EVENT: &str = "response.vf.progress";
/// How long a request may wait for its response head before the model snapshot is read, and how
/// often it is read after that. A backend that answers at once is never asked.
const LOAD_POLL: Duration = Duration::from_millis(250);
const MAX_TRANSIENT_RETRIES: u8 = 2;
const MAX_QUEUE_WAIT_RETRIES: u8 = 1;
const MAX_RETRY_WAIT: Duration = Duration::from_secs(90);
pub(crate) const STREAM_ERROR: &str = "the model stream reported an error";

/// One configured chat endpoint, such as a local `vesperforge serve` instance or a remote API.
pub struct AdapterModel {
    protocol: ChatProtocol,
    base_url: String,
    provider: String,
    catalog: ModelCatalog,
    api_key: Secret,
    client: reqwest::Client,
}

impl AdapterModel {
    pub fn new(
        protocol: ChatProtocol,
        base_url: String,
        models: Vec<String>,
        api_key: Secret,
        client: reqwest::Client,
    ) -> Result<Self, &'static str> {
        let catalog = if models.is_empty() {
            if !matches!(
                protocol,
                ChatProtocol::OpenaiResponses | ChatProtocol::OpenaiChatCompletions
            ) {
                return Err("--model is required for anthropic and gemini protocols");
            }
            ModelCatalog::dynamic()
        } else {
            let probe = backend_config(&base_url, "");
            ModelCatalog::new(models, |model| encodable_efforts(&probe, protocol, model))?
        };
        let provider = identity_hash("endpoint", base_url.as_bytes());
        Ok(Self {
            protocol,
            base_url,
            provider,
            catalog,
            api_key,
            client,
        })
    }

    /// Parses a protocol name used on the command line.
    pub fn protocol(name: &str) -> Option<ChatProtocol> {
        match name {
            "responses" => Some(ChatProtocol::OpenaiResponses),
            "chat" => Some(ChatProtocol::OpenaiChatCompletions),
            "anthropic" => Some(ChatProtocol::AnthropicMessages),
            "gemini" => Some(ChatProtocol::GeminiGenerateContent),
            _ => None,
        }
    }

    fn protocol_name(&self) -> &'static str {
        match self.protocol {
            ChatProtocol::OpenaiResponses => "responses",
            ChatProtocol::OpenaiChatCompletions => "chat",
            ChatProtocol::AnthropicMessages => "anthropic",
            ChatProtocol::GeminiGenerateContent => "gemini",
        }
    }

    async fn fetch_model_list_result(&self) -> Result<Value, String> {
        let url = format!("{}/models", self.base_url.trim_end_matches('/'));
        let mut request = self.client.get(&url).timeout(Duration::from_secs(5));
        let token = self.api_key.expose();
        if !token.is_empty() {
            request = request.bearer_auth(token);
        }
        let response = request.send().await.map_err(|err| {
            if err.is_timeout() {
                "timed out waiting for the model endpoint".to_owned()
            } else {
                "could not reach the model endpoint".to_owned()
            }
        })?;
        let status = response.status();
        if !status.is_success() {
            return Err(format!("model endpoint returned HTTP {}", status.as_u16()));
        }
        let body = response
            .bytes()
            .await
            .map_err(|_| "could not read the model list response".to_owned())?;
        serde_json::from_slice(&body)
            .map_err(|_| "model endpoint returned an invalid model list".to_owned())
    }

    async fn probe(&self, req: ModelRequest) -> CacheProbe {
        let api = match self.protocol {
            ChatProtocol::OpenaiResponses => "responses",
            ChatProtocol::OpenaiChatCompletions => "chat_completions",
            ChatProtocol::AnthropicMessages | ChatProtocol::GeminiGenerateContent => {
                return CacheProbe::unknown();
            }
        };
        let Some(selected) = req
            .selection
            .clone()
            .or_else(|| self.catalog.default_selection())
        else {
            return CacheProbe::unknown();
        };
        let Ok(http) = self.encode(&req, &selected) else {
            return CacheProbe::unknown();
        };
        let HttpBody::Json(request_body) = &http.body else {
            return CacheProbe::unknown();
        };
        let payload = json!({
            "api": api,
            "request": request_body,
        });
        let mut builder = self
            .client
            .post(cache_probe_url(&self.base_url))
            .timeout(Duration::from_secs(5))
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(payload.to_string());
        let token = self.api_key.expose();
        if !token.is_empty() {
            builder = builder.bearer_auth(token);
        }
        let Ok(response) = builder.send().await else {
            return CacheProbe::unknown();
        };
        if !response.status().is_success() {
            return CacheProbe::unknown();
        }
        let Ok(bytes) = response.bytes().await else {
            return CacheProbe::unknown();
        };
        let Ok(parsed) = serde_json::from_slice::<CacheProbe>(&bytes) else {
            return CacheProbe::unknown();
        };
        match parsed.status {
            CacheProbeStatus::Unknown => CacheProbe::unknown(),
            CacheProbeStatus::Disabled => CacheProbe {
                status: CacheProbeStatus::Disabled,
                input_tokens: parsed.input_tokens,
                reusable_tokens: Some(parsed.reusable_tokens.unwrap_or(0)),
            },
            CacheProbeStatus::Estimated => parsed,
        }
    }

    fn core_request(&self, req: &ModelRequest, selected: &ModelSelection) -> CoreRequest {
        let messages: Vec<CoreMessage> = req
            .messages
            .iter()
            .map(|m| match m {
                Message::System { text } => CoreMessage {
                    role: CoreRole::System,
                    content: vec![CoreContent::Text { text: text.clone() }],
                },
                Message::User { text, images, .. } => {
                    let mut content = Vec::with_capacity(images.len() + 1);
                    if !text.is_empty() || images.is_empty() {
                        content.push(CoreContent::Text { text: text.clone() });
                    }
                    content.extend(images.iter().map(|image| CoreContent::Image {
                        source: json!({
                            "data": base64(&image.data),
                            "media_type": bare_media_type(&image.mime),
                        }),
                    }));
                    CoreMessage {
                        role: CoreRole::User,
                        content,
                    }
                }
                Message::Assistant {
                    reasoning,
                    opaque,
                    text,
                    tool_calls,
                } => {
                    // Intact continuation state replays the exact provider content in order.
                    let replayed = opaque
                        .as_deref()
                        .and_then(|bytes| serde_json::from_slice::<Vec<CoreContent>>(bytes).ok());
                    let content = match replayed {
                        Some(blocks) => blocks,
                        None => {
                            let mut content = Vec::new();
                            if !reasoning.is_empty() {
                                content.push(CoreContent::Reasoning {
                                    text: reasoning.clone(),
                                    signature: None,
                                    id: None,
                                    redacted: false,
                                    origin: None,
                                });
                            }
                            if !text.is_empty() {
                                content.push(CoreContent::Text { text: text.clone() });
                            }
                            for call in tool_calls {
                                content.push(CoreContent::ToolCall {
                                    call_id: call.call_id.clone(),
                                    name: call.name.clone(),
                                    arguments: call.args.clone(),
                                    thought: call.thought.clone(),
                                });
                            }
                            content
                        }
                    };
                    CoreMessage {
                        role: CoreRole::Assistant,
                        content,
                    }
                }
                Message::ToolResult {
                    call_id,
                    content,
                    is_error,
                } => CoreMessage {
                    role: CoreRole::Tool,
                    content: vec![CoreContent::ToolResult {
                        call_id: call_id.clone(),
                        output: Value::String(content.clone()),
                        is_error: Some(*is_error),
                    }],
                },
            })
            .collect();
        // The conversation so far is the prefix of the next step: cache through its last message.
        let key = req.cache_key.as_ref().map(|session| {
            if self.catalog.options().len() <= 1 {
                return session.clone();
            }
            let scope = json!([session, self.provider, self.protocol_name(), selected.model]);
            identity_hash("cache", scope.to_string().as_bytes())
        });
        let prompt_cache = CorePromptCache {
            key,
            breakpoints: messages.len().checked_sub(1).into_iter().collect(),
        };
        CoreRequest {
            model: selected.model.clone(),
            messages,
            stream: true,
            max_tokens: req.max_tokens,
            temperature: None,
            tools: req
                .tools
                .iter()
                .map(|t| CoreToolDefinition {
                    name: t.name.clone(),
                    description: Some(t.description.clone()),
                    parameters: t.parameters.clone(),
                })
                .collect(),
            // The tools stay in the prompt so its prefix matches a run step's.
            tool_choice: (req.disable_tool_calls && !req.tools.is_empty())
                .then_some(CoreToolChoice::Mode(CoreToolChoiceMode::None)),
            include: None,
            reasoning: if req.disable_reasoning {
                lowest_reasoning(self.protocol, &selected.model).map(|config| config.to_value())
            } else {
                (selected.effort != Effort::Auto)
                    .then(|| ReasoningConfig::explicit_effort(selected.effort.as_str()).to_value())
            },
            response_schema: None,
            prompt_cache: Some(prompt_cache),
            parallel_tool_calls: (!req.tools.is_empty() && !req.disable_tool_calls).then_some(true),
        }
    }

    fn encode(
        &self,
        req: &ModelRequest,
        selected: &ModelSelection,
    ) -> Result<HttpRequest, ModelError> {
        let config_error = |message: &str| ModelError {
            kind: "config".to_owned(),
            message: message.to_owned(),
        };
        if !self.catalog.accepts(selected) {
            return Err(config_error("the model or reasoning effort is unavailable"));
        }
        let config = backend_config(&self.base_url, self.api_key.expose());
        let mut http = build_http_request(
            &config,
            &self.protocol,
            &self.core_request(req, selected),
            true,
        )
        .map_err(|_| config_error("could not encode the model request"))?;
        if req.disable_reasoning
            && self.protocol == ChatProtocol::AnthropicMessages
            && model_reasoning_mode(&selected.model) == Some(ModelReasoningMode::AlwaysOn)
            && let HttpBody::Json(Value::Object(body)) = &mut http.body
        {
            let model = selected
                .model
                .strip_prefix("anthropic/")
                .unwrap_or(&selected.model);
            let mode = if model.starts_with("claude-sonnet-5-5")
                || model.starts_with("claude-sonnet-5.5")
            {
                "between_tools"
            } else {
                "disabled"
            };
            body.insert("thinking".to_owned(), json!({"type": mode}));
        }
        if req.ephemeral_store
            && self.protocol == ChatProtocol::OpenaiResponses
            && let HttpBody::Json(Value::Object(body)) = &mut http.body
        {
            body.insert("store".to_owned(), Value::Bool(false));
        }
        if matches!(
            self.protocol,
            ChatProtocol::OpenaiResponses | ChatProtocol::OpenaiChatCompletions
        ) {
            http.headers
                .push(("X-Vesperforge-Progress".to_owned(), "1".to_owned()));
        }
        if selected.effort != Effort::Auto
            && !encodes_effort(&http.body, self.protocol, selected.effort)
        {
            return Err(config_error(
                "could not encode the selected reasoning effort",
            ));
        }
        Ok(http)
    }

    async fn run(
        &self,
        mut req: ModelRequest,
        sink: &(dyn Fn(Delta) + Send + Sync),
    ) -> Result<ModelTurn, ModelError> {
        let Some(selected) = req
            .selection
            .clone()
            .or_else(|| self.catalog.default_selection())
        else {
            return Err(ModelError {
                kind: "config".to_owned(),
                message: "The model endpoint lists no models".to_owned(),
            });
        };
        let started = tokio::time::Instant::now();
        let mut retries: u8 = 0;
        let mut response = loop {
            let http = self.encode(&req, &selected)?;
            let HttpBody::Json(body) = &http.body else {
                return Err(ModelError {
                    kind: "config".to_owned(),
                    message: "multipart chat bodies are not supported".to_owned(),
                });
            };
            let mut builder = self.client.post(&http.url).body(body.to_string());
            for (name, value) in &http.headers {
                builder = builder.header(name, value);
            }
            let response = self
                .send_watching_load(builder.send(), &selected.model, sink)
                .await?;
            let status = response.status();
            if status.is_success() {
                break response;
            }
            let kind = match status.as_u16() {
                401 | 403 => "auth",
                429 => "rate_limit",
                _ => "model",
            };
            let parsed = if matches!(status.as_u16(), 401 | 403) {
                ParsedHttpError::default()
            } else {
                read_http_error(response).await
            };
            let kind = if is_context_overflow_code(parsed.code.as_deref()) {
                "context_overflow"
            } else {
                kind
            };
            if req.disable_reasoning
                && matches!(status.as_u16(), 400 | 422)
                && parsed
                    .detail
                    .as_deref()
                    .is_some_and(|detail| rejects_reasoning_override(self.protocol, body, detail))
            {
                req.disable_reasoning = false;
                continue;
            }
            if matches!(status.as_u16(), 429 | 503) && parsed.retryable == Some(true) {
                let max_retries = if parsed.stage.as_deref() == Some("queue_wait") {
                    MAX_QUEUE_WAIT_RETRIES
                } else {
                    MAX_TRANSIENT_RETRIES
                };
                let wait = Duration::from_secs(parsed.retry_after_seconds.unwrap_or(1).clamp(1, 5));
                if retries < max_retries
                    && started.elapsed().saturating_add(wait) <= MAX_RETRY_WAIT
                {
                    retries += 1;
                    let detail = is_memory_wait(&parsed).then(|| "Waiting for memory".to_owned());
                    sink(Delta::Progress(Progress {
                        detail,
                        ..Progress::stage(RunProgressStage::Queued)
                    }));
                    tokio::time::sleep(wait).await;
                    continue;
                }
            }
            let message = match parsed.detail {
                Some(text) => format!("HTTP {}: {text}", status.as_u16()),
                None => format!("the model endpoint returned HTTP {}", status.as_u16()),
            };
            return Err(ModelError {
                kind: kind.to_owned(),
                message,
            });
        };
        let identity = self.model_identity(&selected);
        let pre_prefill_start = matches!(
            self.protocol,
            ChatProtocol::OpenaiResponses | ChatProtocol::AnthropicMessages
        );
        let mut collector = Collector::new(
            ModelTurn {
                provider: identity.provider,
                protocol: identity.protocol,
                model: identity.model,
                ..ModelTurn::default()
            },
            pre_prefill_start,
        );
        let mut decoder = SseFrameDecoder::default();
        let mut parser = IncrementalStreamParser::new(&self.protocol);
        let mut pending: Vec<u8> = Vec::new();
        let parse_err = |_| ModelError {
            kind: "model".to_owned(),
            message: "could not decode the model stream".to_owned(),
        };
        while let Some(chunk) = response.chunk().await.map_err(net)? {
            pending.extend_from_slice(&chunk);
            for frame in decoder.push_chunk(&decode_utf8(&mut pending, false)) {
                if let Some(progress) = progress_frame(&frame) {
                    progress.into_iter().for_each(|p| sink(Delta::Progress(p)));
                    continue;
                }
                collector.apply(parser.push_frame(frame).map_err(parse_err)?, sink)?;
            }
        }
        let mut frames = decoder.push_chunk(&decode_utf8(&mut pending, true));
        frames.extend(decoder.finish());
        for frame in frames {
            if let Some(progress) = progress_frame(&frame) {
                progress.into_iter().for_each(|p| sink(Delta::Progress(p)));
                continue;
            }
            collector.apply(parser.push_frame(frame).map_err(parse_err)?, sink)?;
        }
        collector.apply(parser.finish(), sink)?;
        Ok(collector.finish())
    }
    /// Waits for the response head. While it waits on an OpenAI style endpoint it reads the
    /// model snapshot, so a model that `vesperforge serve` is still loading reports
    /// `loading_weights` with the percent the snapshot holds. The head arrives only after the
    /// model is resident, so a load that was seen ends in `prefilling`.
    async fn send_watching_load(
        &self,
        send: impl std::future::Future<Output = reqwest::Result<reqwest::Response>>,
        model: &str,
        sink: &(dyn Fn(Delta) + Send + Sync),
    ) -> Result<reqwest::Response, ModelError> {
        if !matches!(
            self.protocol,
            ChatProtocol::OpenaiResponses | ChatProtocol::OpenaiChatCompletions
        ) {
            return send.await.map_err(net);
        }
        let mut send = std::pin::pin!(send);
        let mut poll = tokio::time::interval_at(tokio::time::Instant::now() + LOAD_POLL, LOAD_POLL);
        poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut watching = true;
        let mut last: Option<Progress> = None;
        let response = loop {
            tokio::select! {
                biased;
                response = &mut send => break response.map_err(net)?,
                _ = poll.tick(), if watching => match self.load_progress(model).await {
                    // The endpoint has no model lifecycle, so asking again tells nothing new.
                    None => watching = false,
                    Some(Some(progress)) if last.as_ref() != Some(&progress) => {
                        sink(Delta::Progress(progress.clone()));
                        last = Some(progress);
                    }
                    Some(_) => {}
                },
            }
        };
        if last.is_some() && response.status().is_success() {
            sink(Delta::Progress(Progress::stage(RunProgressStage::Prefilling)));
        }
        Ok(response)
    }

    /// Reads one model snapshot. `None` means the endpoint reports no lifecycle `state`.
    async fn load_progress(&self, model: &str) -> Option<Option<Progress>> {
        let snapshot = self
            .get_json(&format!("{}/models/{}", self.base_url.trim_end_matches('/'), path_segment(model)))
            .await?;
        load_progress(&snapshot)
    }

    async fn get_json(&self, url: &str) -> Option<Value> {
        let mut request = self.client.get(url).timeout(Duration::from_secs(5));
        let token = self.api_key.expose();
        if !token.is_empty() {
            request = request.bearer_auth(token);
        }
        let response = request.send().await.ok()?;
        if !response.status().is_success() {
            return None;
        }
        let body = response.bytes().await.ok()?;
        serde_json::from_slice(&body).ok()
    }

    /// Asks `vesperforge serve` to make `model` resident. Another endpoint, or a server without
    /// a model catalog, has no such control.
    async fn warm_model(&self, model: &str) -> ResidencyOutcome {
        self.control_model(model, "load").await
    }

    /// Asks `vesperforge serve` to unload `model` after its running requests finish.
    async fn evict_model(&self, model: &str) -> ResidencyOutcome {
        self.control_model(model, "unload?drain=true").await
    }

    /// Posts one model lifecycle control and reads the model state it answers with.
    async fn control_model(&self, model: &str, action: &str) -> ResidencyOutcome {
        if !self.catalog.options().iter().any(|option| option.id == model)
            || !matches!(
                self.protocol,
                ChatProtocol::OpenaiResponses | ChatProtocol::OpenaiChatCompletions
            )
        {
            return ResidencyOutcome::unsupported();
        }
        let mut request = self
            .client
            .post(format!(
                "{}/vf/v1/models/{}/{action}",
                endpoint_root(&self.base_url),
                path_segment(model)
            ))
            .timeout(Duration::from_secs(5));
        let token = self.api_key.expose();
        if !token.is_empty() {
            request = request.bearer_auth(token);
        }
        let Ok(response) = request.send().await else {
            return ResidencyOutcome::failed();
        };
        let status = response.status();
        let body: Value = response
            .bytes()
            .await
            .ok()
            .and_then(|body| serde_json::from_slice(&body).ok())
            .unwrap_or(Value::Null);
        if !status.is_success() {
            let code = body["error"]["code"].as_str().or_else(|| body["code"].as_str());
            return if matches!(status.as_u16(), 404 | 405 | 501)
                || code == Some("unsupported_capability")
            {
                ResidencyOutcome::unsupported()
            } else {
                ResidencyOutcome::failed()
            };
        }
        match body["state"].as_str() {
            Some(state) => ResidencyOutcome {
                supported: true,
                status: state.to_owned(),
                load_progress_pct: load_percent(&body),
            },
            None => ResidencyOutcome::failed(),
        }
    }

    fn model_identity(&self, selected: &ModelSelection) -> ModelIdentity {
        ModelIdentity {
            provider: self.provider.clone(),
            protocol: self.protocol_name().to_owned(),
            model: if self.catalog.is_public() {
                selected.model.clone()
            } else {
                identity_hash("private-model", selected.model.as_bytes())
            },
        }
    }
}

fn identity_hash(kind: &str, bytes: &[u8]) -> String {
    format!("{kind}-sha256-v1:{:x}", Sha256::digest(bytes))
}

fn cache_probe_url(base_url: &str) -> String {
    format!("{}/vf/v1/cache/probe", endpoint_root(base_url))
}

/// The server root of an endpoint URL that may end in `/v1`.
fn endpoint_root(base_url: &str) -> &str {
    let trimmed = base_url.trim_end_matches('/');
    trimmed.strip_suffix("/v1").unwrap_or(trimmed)
}

/// Percent encodes every byte of `raw` outside the URL unreserved set, so a model ID with a
/// slash stays one path segment.
fn path_segment(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for byte in raw.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// A percent in `0..=100`, or `None`.
fn percent(value: &Value) -> Option<f32> {
    value
        .as_f64()
        .filter(|pct| (0.0..=100.0).contains(pct))
        .map(|pct| pct as f32)
}

fn parse_model_status(entry: &Value) -> ModelStatus {
    ModelStatus {
        state: entry["state"].as_str().and_then(ModelState::parse),
        residency_tier: entry["residency_tier"].as_str().map(str::to_owned),
        pinned: entry["pinned"].as_bool(),
        resident_wired_bytes: entry["resident_wired_bytes"].as_u64(),
        estimated_wired_bytes: entry["estimated_wired_bytes"].as_u64(),
        active_lanes: entry["active_lanes"].as_u64(),
        load_progress_pct: load_percent(entry),
        input_modalities: entry["input_modalities"].as_array().map(|kinds| {
            kinds
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        }),
    }
}

/// Reads the windows and runtime status of the catalog models from a `/models` list. A field the
/// server did not send stays `None`. `None` when the list has no `data` array.
fn catalog_metadata(catalog: &ModelCatalog, list: &Value) -> Option<ModelMetadata> {
    let entries: HashMap<&str, &Value> = list["data"]
        .as_array()?
        .iter()
        .filter_map(|entry| Some((entry["id"].as_str()?, entry)))
        .collect();
    let windows = catalog.model_windows(|id| {
        entries
            .get(id)
            .and_then(|entry| entry["max_position_embeddings"].as_u64())
            .filter(|&window| window > 0)
    });
    let models = catalog
        .options()
        .iter()
        .filter_map(|option| {
            let entry = entries.get(option.id.as_str())?;
            let status = parse_model_status(entry);
            (!status.is_empty()).then(|| (option.id.clone(), status))
        })
        .collect();
    let models_dir = list["models_dir"]
        .as_str()
        .filter(|dir| !dir.is_empty())
        .map(str::to_owned);
    let config_path = list["config_path"]
        .as_str()
        .filter(|path| !path.is_empty())
        .map(str::to_owned);
    Some(ModelMetadata {
        windows,
        status: ModelCatalogStatus {
            models,
            wired_limit_bytes: list["wired_limit_bytes"].as_u64().filter(|&bytes| bytes > 0),
            models_dir,
            config_path,
        },
    })
}

fn load_percent(snapshot: &Value) -> Option<f32> {
    percent(&snapshot["load_progress_pct"])
}

/// The load or queue stage a model snapshot reports. `None` means the snapshot has no lifecycle `state`.
fn load_progress(snapshot: &Value) -> Option<Option<Progress>> {
    let state = snapshot["state"].as_str()?;
    if state == "loading" {
        return Some(Some(Progress {
            percent: load_percent(snapshot),
            ..Progress::stage(RunProgressStage::LoadingWeights)
        }));
    }
    if snapshot["queued_requests"].as_u64().is_some_and(|n| n > 0) {
        let detail = (state == "cold" || snapshot["draining_for_evict"].as_bool() == Some(true))
            .then(|| "Waiting for memory".to_owned());
        return Some(Some(Progress {
            detail,
            ..Progress::stage(RunProgressStage::Queued)
        }));
    }
    Some(None)
}

/// `Some` when `frame` is a progress event, holding the progress if it is well formed. A
/// malformed progress event is dropped and never reaches the chat stream parser.
fn progress_frame(frame: &SseFrame) -> Option<Option<Progress>> {
    match frame.event.as_deref() {
        Some(PROGRESS_EVENT) => Some(
            serde_json::from_str::<Value>(&frame.data)
                .ok()
                .and_then(|data| parse_progress(&data)),
        ),
        None if frame.data.contains(PROGRESS_EVENT) => {
            let data: Value = serde_json::from_str(&frame.data).ok()?;
            (data["type"] == PROGRESS_EVENT).then(|| parse_progress(&data))
        }
        _ => None,
    }
}

fn parse_progress(data: &Value) -> Option<Progress> {
    let stage = serde_json::from_value::<RunProgressStage>(data["stage"].clone()).ok()?;
    let count = |key: &str| data[key].as_u64();
    let (completed, total) = (count("completed"), count("total"));
    if completed.zip(total).is_some_and(|(done, all)| done > all) {
        return None;
    }
    Some(Progress {
        stage,
        completed,
        total,
        percent: percent(&data["percent"]),
        detail: data["detail"]
            .as_str()
            .filter(|detail| !detail.is_empty())
            .map(|detail| detail.chars().take(MAX_DETAIL_CHARS).collect()),
        cached_tokens: count("cached_tokens"),
        generated_tokens: count("generated_tokens"),
        elapsed_ms: data["elapsed_ms"]
            .as_f64()
            .filter(|ms| ms.is_finite() && *ms >= 0.0),
    })
}

/// Longest stage detail kept from a backend.
const MAX_DETAIL_CHARS: usize = 120;

fn backend_config(base_url: &str, api_key: &str) -> BackendConfig {
    BackendConfig {
        base_url: base_url.to_owned(),
        auth_token: SensitiveString::new(api_key.to_owned()),
        request_layer: None,
        headers: BTreeMap::new(),
        no_streaming: false,
        timeout_ms: None,
        egress_policy: EgressPolicy::AllowPrivate,
    }
}

fn lowest_reasoning(protocol: ChatProtocol, model: &str) -> Option<ReasoningConfig> {
    match protocol {
        ChatProtocol::OpenaiResponses | ChatProtocol::OpenaiChatCompletions => {
            Some(ReasoningConfig::explicit_effort(Effort::None.as_str()))
        }
        ChatProtocol::GeminiGenerateContent => {
            let model = model
                .trim_start_matches("models/")
                .trim_start_matches("google/");
            if model.starts_with("gemini-2.5-pro") {
                Some(ReasoningConfig::explicit_budget(128))
            } else if model.starts_with("gemini-2.5-flash") {
                Some(ReasoningConfig::explicit_budget(0))
            } else if model.starts_with("gemini-3") || model.starts_with("gemini-4") {
                Some(ReasoningConfig::explicit_effort(Effort::Minimal.as_str()))
            } else {
                None
            }
        }
        // The Messages codec only encodes thinking modes that enable reasoning.
        ChatProtocol::AnthropicMessages => None,
    }
}

fn rejects_reasoning_override(protocol: ChatProtocol, body: &Value, detail: &str) -> bool {
    let (path, parameter) = match protocol {
        ChatProtocol::OpenaiResponses => ("/reasoning/effort", "reasoning"),
        ChatProtocol::OpenaiChatCompletions => ("/reasoning_effort", "reasoning"),
        ChatProtocol::AnthropicMessages => ("/thinking/type", "thinking"),
        ChatProtocol::GeminiGenerateContent => ("/generationConfig/thinkingConfig", "thinking"),
    };
    let detail = detail.to_ascii_lowercase();
    body.pointer(path).is_some()
        && detail.contains(parameter)
        && [
            "unsupported",
            "not support",
            "invalid",
            "unavailable",
            "must",
        ]
        .iter()
        .any(|word| detail.contains(word))
}

fn encodable_efforts(config: &BackendConfig, protocol: ChatProtocol, model: &str) -> Vec<Effort> {
    if !matches!(
        protocol,
        ChatProtocol::OpenaiResponses | ChatProtocol::OpenaiChatCompletions
    ) || model_reasoning_mode(model) == Some(ModelReasoningMode::None)
    {
        return Vec::new();
    }
    let mut request = CoreRequest {
        model: model.to_owned(),
        messages: vec![CoreMessage {
            role: CoreRole::User,
            content: vec![CoreContent::Text {
                text: "probe".to_owned(),
            }],
        }],
        stream: true,
        max_tokens: None,
        temperature: None,
        tools: Vec::new(),
        tool_choice: None,
        include: None,
        reasoning: None,
        response_schema: None,
        prompt_cache: None,
        parallel_tool_calls: None,
    };
    Effort::NAMED
        .into_iter()
        .filter(|effort| {
            request.reasoning = Some(ReasoningConfig::explicit_effort(effort.as_str()).to_value());
            build_http_request(config, &protocol, &request, true)
                .is_ok_and(|http| encodes_effort(&http.body, protocol, *effort))
        })
        .collect()
}

fn encodes_effort(body: &HttpBody, protocol: ChatProtocol, effort: Effort) -> bool {
    let HttpBody::Json(body) = body else {
        return false;
    };
    let value = match protocol {
        ChatProtocol::OpenaiResponses => &body["reasoning"]["effort"],
        ChatProtocol::OpenaiChatCompletions => &body["reasoning_effort"],
        _ => return false,
    };
    value.as_str() == Some(effort.as_str())
}

fn net(_: reqwest::Error) -> ModelError {
    ModelError {
        kind: "network".to_owned(),
        message: "could not reach or read from the model endpoint".to_owned(),
    }
}

#[derive(Default)]
struct ParsedHttpError {
    code: Option<String>,
    detail: Option<String>,
    retryable: Option<bool>,
    retry_after_seconds: Option<u64>,
    stage: Option<String>,
}

fn is_context_overflow_code(code: Option<&str>) -> bool {
    matches!(
        code,
        Some("context_length_exceeded" | "context_window_exceeded" | "prompt_too_long" | "max_tokens_exceeded")
    )
}

fn is_memory_wait(err: &ParsedHttpError) -> bool {
    matches!(
        err.code.as_deref(),
        Some("memory_pressure" | "insufficient_memory")
    ) || matches!(err.stage.as_deref(), Some("lane_growth" | "model_load"))
}

/// Reads a bounded error body and Retry-After header from a non-2xx model response.
async fn read_http_error(mut response: reqwest::Response) -> ParsedHttpError {
    const MAX_BYTES: usize = 4096;
    let header_retry_after = response
        .headers()
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok());
    let mut bytes = Vec::new();
    while let Ok(Some(chunk)) = response.chunk().await {
        let remain = MAX_BYTES.saturating_sub(bytes.len());
        if remain == 0 {
            break;
        }
        let take = chunk.len().min(remain);
        bytes.extend_from_slice(&chunk[..take]);
        if bytes.len() >= MAX_BYTES {
            break;
        }
    }
    let text = String::from_utf8_lossy(&bytes);
    let parsed_json = serde_json::from_str::<Value>(&text).ok();
    let error_obj = parsed_json.as_ref().and_then(|j| j.get("error"));
    let code = error_obj
        .and_then(|e| e.get("code"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let retryable = error_obj.and_then(|e| e.get("retryable")).and_then(Value::as_bool);
    let retry_after_seconds = error_obj
        .and_then(|e| e.get("retry_after_seconds"))
        .and_then(|v| v.as_u64().or_else(|| v.as_f64().filter(|f| *f >= 0.0).map(|f| f.ceil() as u64)))
        .or(header_retry_after);
    let stage = error_obj
        .and_then(|e| e.get("stage"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let extracted = parsed_json
        .as_ref()
        .and_then(|json| {
            json.get("error")
                .and_then(|e| e.get("message").and_then(Value::as_str).or_else(|| e.as_str()))
                .or_else(|| json.get("message").and_then(Value::as_str))
                .or_else(|| json.get("detail").and_then(Value::as_str))
                .map(ToOwned::to_owned)
        })
        .unwrap_or_else(|| text.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("").to_owned());
    let detail = sanitize_error_text(&extracted);
    ParsedHttpError {
        code,
        detail: (detail != STREAM_ERROR).then_some(detail),
        retryable,
        retry_after_seconds,
        stage,
    }
}

fn sanitize_error_text(text: &str) -> String {
    const MAX_CHARS: usize = 160;
    let compact = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let lower = compact.to_ascii_lowercase();
    if compact.is_empty()
        || lower.contains("://")
        || lower.contains("bearer ")
        || lower.contains("api_key")
        || lower.contains("secret")
        || lower.contains("token=")
        || lower.contains("key=")
    {
        return STREAM_ERROR.to_owned();
    }
    if compact.chars().count() <= MAX_CHARS {
        compact
    } else {
        let mut out: String = compact.chars().take(MAX_CHARS - 1).collect();
        out.push('…');
        out
    }
}

/// Takes the decodable prefix of `pending`. An invalid byte sequence becomes U+FFFD and decoding
/// goes on. An incomplete trailing sequence waits for the next chunk, or becomes U+FFFD at EOF.
fn decode_utf8(pending: &mut Vec<u8>, eof: bool) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(pending) {
            Ok(text) => {
                out.push_str(text);
                pending.clear();
                return out;
            }
            Err(err) => {
                let valid = err.valid_up_to();
                out.push_str(&String::from_utf8_lossy(
                    pending.get(..valid).unwrap_or_default(),
                ));
                match err.error_len() {
                    Some(bad) => {
                        out.push('\u{FFFD}');
                        pending.drain(..valid + bad);
                    }
                    None => {
                        pending.drain(..valid);
                        if eof {
                            out.push_str(&String::from_utf8_lossy(pending));
                            pending.clear();
                        }
                        return out;
                    }
                }
            }
        }
    }
}

/// Builds one turn from stream events. It also keeps the assistant content in stream order so
/// signed reasoning blocks, including several per turn, go back to the provider verbatim.
struct Collector {
    turn: ModelTurn,
    usage: CoreUsage,
    content: Vec<CoreContent>,
    /// Byte offset in `turn.reasoning` where the reasoning not yet closed by a signature starts.
    open: usize,
    /// Index in `content` of each tool call, taken at its first event, and whether its `ToolCall` arrived.
    calls: HashMap<String, (usize, bool)>,
    /// Index in `content` of the call the previous event completed.
    after_call: Option<usize>,
    message_start_at: Option<Instant>,
    first_output_at: Option<Instant>,
    pre_prefill_start: bool,
}

impl Collector {
    fn new(turn: ModelTurn, pre_prefill_start: bool) -> Self {
        Self {
            turn,
            usage: CoreUsage::default(),
            content: Vec::new(),
            open: 0,
            calls: HashMap::new(),
            after_call: None,
            message_start_at: None,
            first_output_at: None,
            pre_prefill_start,
        }
    }

    fn open_reasoning(&self) -> String {
        self.turn
            .reasoning
            .get(self.open..)
            .unwrap_or_default()
            .to_owned()
    }

    fn flush_reasoning(&mut self) {
        let text = self.open_reasoning();
        if !text.is_empty() {
            self.content.push(CoreContent::Reasoning {
                text,
                signature: None,
                id: None,
                redacted: false,
                origin: None,
            });
            self.open = self.turn.reasoning.len();
        }
    }

    /// Inserts `block` at `index` and moves every call slot behind it.
    fn insert_content(&mut self, index: usize, block: CoreContent) {
        self.content.insert(index, block);
        for (slot, _) in self.calls.values_mut() {
            if *slot >= index {
                *slot += 1;
            }
        }
    }

    /// The slot of `call_id`, taken now at the end of the content if this is its first event.
    fn place_call(&mut self, call_id: &str, name: &str) -> usize {
        if let Some((slot, _)) = self.calls.get(call_id) {
            if !name.is_empty()
                && let Some(CoreContent::ToolCall { name: existing, .. }) = self.content.get_mut(*slot)
                && existing.is_empty()
            {
                *existing = name.to_owned();
            }
            return *slot;
        }
        self.flush_reasoning();
        let slot = self.content.len();
        self.content.push(CoreContent::ToolCall {
            call_id: call_id.to_owned(),
            name: name.to_owned(),
            arguments: Value::Null,
            thought: None,
        });
        self.calls.insert(call_id.to_owned(), (slot, false));
        slot
    }

    fn apply(
        &mut self,
        events: Vec<StreamEvent>,
        sink: &(dyn Fn(Delta) + Send + Sync),
    ) -> Result<(), ModelError> {
        for event in events {
            let after_call = self.after_call.take();
            match event {
                StreamEvent::MessageStart { id, .. } => {
                    if self.message_start_at.is_none() {
                        self.message_start_at = Some(Instant::now());
                    }
                    if id.is_some() {
                        self.turn.response_id = id;
                    }
                }
                StreamEvent::TextDelta { text } | StreamEvent::RefusalDelta { text } => {
                    if self.first_output_at.is_none() {
                        self.first_output_at = Some(Instant::now());
                    }
                    self.flush_reasoning();
                    match self.content.last_mut() {
                        Some(CoreContent::Text { text: last }) => last.push_str(&text),
                        _ => self.content.push(CoreContent::Text { text: text.clone() }),
                    }
                    self.turn.text.push_str(&text);
                    sink(Delta::Text(text));
                }
                StreamEvent::ReasoningDelta { text } => {
                    if self.first_output_at.is_none() {
                        self.first_output_at = Some(Instant::now());
                    }
                    self.turn.reasoning.push_str(&text);
                    sink(Delta::Reasoning(text));
                }
                StreamEvent::ReasoningSignature {
                    signature,
                    id,
                    redacted,
                    origin,
                } => {
                    // A Gemini part signature belongs to the part before it and closes no reasoning.
                    if origin == Some(ReasoningOrigin::GeminiPartSignature) {
                        let block = CoreContent::Reasoning {
                            text: String::new(),
                            signature,
                            id,
                            redacted,
                            origin,
                        };
                        match after_call {
                            Some(slot) => self.insert_content(slot + 1, block),
                            None => self.content.push(block),
                        }
                        continue;
                    }
                    // A later event with the same id completes a block that arrived without its state.
                    if id.is_some()
                        && let Some(CoreContent::Reasoning {
                            signature: existing, ..
                        }) = self.content.iter_mut().find(|block| {
                            matches!(block, CoreContent::Reasoning { id: block_id, origin: block_origin, .. }
                                if *block_id == id && *block_origin == origin)
                        })
                    {
                        if signature.is_some() {
                            *existing = signature;
                        }
                        continue;
                    }
                    let text = self.open_reasoning();
                    self.open = self.turn.reasoning.len();
                    self.content.push(CoreContent::Reasoning {
                        text,
                        signature,
                        id,
                        redacted,
                        origin,
                    });
                }
                StreamEvent::ToolCall {
                    call_id,
                    name,
                    arguments,
                    thought,
                } => {
                    if self.first_output_at.is_none() {
                        self.first_output_at = Some(Instant::now());
                    }
                    // The call keeps the place of its first event.
                    let slot = self.place_call(&call_id, &name);
                    self.content[slot] = CoreContent::ToolCall {
                        call_id: call_id.clone(),
                        name: name.clone(),
                        arguments: arguments.clone(),
                        thought: thought.clone(),
                    };
                    self.calls.insert(call_id.clone(), (slot, true));
                    self.after_call = Some(slot);
                    sink(Delta::ToolCall(ToolCallDelta {
                        call_id: call_id.clone(),
                        name: (!name.is_empty()).then(|| name.clone()),
                        arguments_delta: String::new(),
                        completed_args: Some(arguments.clone()),
                    }));
                    self.turn.tool_calls.push(ToolCallReq {
                        call_id,
                        name,
                        args: arguments,
                        thought,
                    });
                }
                StreamEvent::Usage { usage } => merge_usage(&mut self.usage, &usage),
                StreamEvent::Done { finish_reason, usage } => {
                    self.turn.finish_reason = match finish_reason.as_deref() {
                        Some("stop" | "end_turn") => FinishReason::Stop,
                        Some("tool_calls" | "tool_use" | "function_call") => FinishReason::ToolCalls,
                        Some("length" | "max_tokens") => FinishReason::Length,
                        Some("content_filter" | "refusal") => FinishReason::ContentFilter,
                        _ => FinishReason::Unknown,
                    };
                    if let Some(usage) = usage {
                        merge_usage(&mut self.usage, &usage);
                    }
                }
                StreamEvent::Error { code, message } => {
                    let kind = match code.as_deref() {
                        Some("rate_limit" | "rate_limit_exceeded" | "too_many_requests") => {
                            "rate_limit"
                        }
                        Some(
                            "auth"
                            | "authentication_error"
                            | "invalid_api_key"
                            | "permission_denied",
                        ) => "auth",
                        Some("unexpected_eof") => "unexpected_eof",
                        Some(
                            "output_parse_error"
                            | "grammar_violation"
                            | "duplicate_tool_call"
                            | "invalid_tool_arguments",
                        ) => "output_parse_error",
                        Some(c) if is_context_overflow_code(Some(c)) => "context_overflow",
                        _ => "model",
                    };
                    return Err(ModelError {
                        kind: kind.to_owned(),
                        message: sanitize_error_text(&message),
                    });
                }
                StreamEvent::ToolCallDelta {
                    call_id,
                    name,
                    arguments_delta,
                } => {
                    self.first_output_at.get_or_insert_with(Instant::now);
                    let name = name.filter(|name| !name.is_empty());
                    self.place_call(&call_id, name.as_deref().unwrap_or_default());
                    sink(Delta::ToolCall(ToolCallDelta {
                        call_id,
                        name,
                        arguments_delta,
                        completed_args: None,
                    }));
                }
                StreamEvent::ToolResult { .. } | StreamEvent::Citation { .. } => {}
            }
        }
        Ok(())
    }

    fn finish(self) -> ModelTurn {
        self.finish_at(Instant::now())
    }

    fn finish_at(mut self, finished_at: Instant) -> ModelTurn {
        self.flush_reasoning();
        // A call that never completed takes no place in the replayed turn.
        let mut unfinished: Vec<usize> = self
            .calls
            .values()
            .filter(|(_, done)| !done)
            .map(|(slot, _)| *slot)
            .collect();
        unfinished.sort_unstable_by(|a, b| b.cmp(a));
        for slot in unfinished {
            self.content.remove(slot);
        }
        // An item ID without state resolves only while the provider keeps the response, so an
        // unsigned block goes back as plain text or not at all.
        self.content.retain_mut(|block| match block {
            CoreContent::Reasoning {
                text,
                signature: None,
                id,
                redacted,
                origin,
            } => {
                *id = None;
                *origin = None;
                !text.is_empty() || *redacted
            }
            _ => true,
        });
        if self.content.iter().any(|block| {
            matches!(block, CoreContent::Reasoning { signature: Some(_), .. })
        }) {
            self.turn.opaque = serde_json::to_vec(&self.content).ok();
        }
        let input = uncached_prompt_tokens(&self.usage);
        let output = (self.usage.completion_tokens != 0)
            .then(|| u64::from(self.usage.completion_tokens));
        let timings = self.usage.timings.as_ref();
        let prefill_tokens = timings
            .and_then(|t| t.prefill_tokens.map(u64::from))
            .or(input);
        let prefill_ms = timings
            .and_then(|t| {
                t.prefill_ms
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .map(|v| v.round() as u64)
            })
            .or_else(|| {
                self.pre_prefill_start
                    .then(|| self.message_start_at.zip(self.first_output_at))
                    .flatten()
                    .map(|(start, first)| {
                        u64::try_from(first.saturating_duration_since(start).as_millis())
                            .unwrap_or(u64::MAX)
                    })
                    .filter(|&ms| ms > 0)
            });
        let prefill_tok_s = timings
            .and_then(|t| {
                t.prefill_tok_s
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .map(|v| v as f32)
            })
            .or_else(|| {
                let tokens = prefill_tokens.filter(|&t| t >= 64)?;
                let ms = prefill_ms.filter(|&ms| ms >= 20)?;
                let secs = self
                    .message_start_at
                    .zip(self.first_output_at)
                    .map(|(start, first)| first.saturating_duration_since(start).as_secs_f64())
                    .filter(|&s| s > 0.0)
                    .unwrap_or(ms as f64 / 1000.0);
                Some((tokens as f64 / secs) as f32)
            });
        let decode_ms = timings
            .and_then(|t| {
                t.decode_ms
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .map(|v| v.round() as u64)
            })
            .or_else(|| {
                self.first_output_at
                    .map(|first| {
                        u64::try_from(finished_at.saturating_duration_since(first).as_millis())
                            .unwrap_or(u64::MAX)
                    })
                    .filter(|&ms| ms > 0)
            });
        let decode_tok_s = timings
            .and_then(|t| {
                t.decode_tok_s
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .map(|v| v as f32)
            })
            .or_else(|| {
                let tokens = output.filter(|&t| t >= 2)?;
                let ms = decode_ms.filter(|&ms| ms >= 50)?;
                let secs = self
                    .first_output_at
                    .map(|first| finished_at.saturating_duration_since(first).as_secs_f64())
                    .filter(|&s| s > 0.0)
                    .unwrap_or(ms as f64 / 1000.0);
                Some(((tokens - 1) as f64 / secs) as f32)
            });
        self.turn.usage = Usage {
            input,
            output,
            cache_read: self.usage.cached_tokens.map(u64::from),
            cache_write: self.usage.cache_write_tokens.map(u64::from),
            reasoning: self.usage.reasoning_tokens.map(u64::from),
            prefill_tokens,
            prefill_ms,
            prefill_tok_s,
            decode_ms,
            decode_tok_s,
        };
        self.turn
    }
}

/// Retains each reported count until the complete turn can be split into usage categories.
fn merge_usage(into: &mut CoreUsage, usage: &CoreUsage) {
    if usage.prompt_tokens != 0 {
        into.prompt_tokens = usage.prompt_tokens;
    }
    if usage.completion_tokens != 0 {
        into.completion_tokens = usage.completion_tokens;
    }
    into.cached_tokens = usage.cached_tokens.or(into.cached_tokens);
    into.cache_write_tokens = usage.cache_write_tokens.or(into.cache_write_tokens);
    into.reasoning_tokens = usage.reasoning_tokens.or(into.reasoning_tokens);
    into.timings = usage.timings.clone().or_else(|| into.timings.clone());
}

/// The `type/subtype` part of a stored MIME type, lower case, without parameters.
fn bare_media_type(mime: &str) -> String {
    mime.split(';')
        .next()
        .unwrap_or(mime)
        .trim()
        .to_ascii_lowercase()
}

/// Standard base64 with padding, for inline image payloads.
fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(char::from(ALPHABET[(n >> (18 - 6 * i)) as usize & 63]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

impl Model for AdapterModel {
    fn family(&self) -> &str {
        self.protocol_name()
    }

    fn catalog(&self) -> Option<&ModelCatalog> {
        Some(&self.catalog)
    }

    fn model_windows(&self) -> BoxFuture<'_, Option<ModelWindows>> {
        Box::pin(async { self.model_metadata().await.map(|metadata| metadata.windows) })
    }

    fn model_metadata(&self) -> BoxFuture<'_, Option<ModelMetadata>> {
        Box::pin(async { self.model_metadata_result().await.ok() })
    }

    fn model_metadata_result(&self) -> BoxFuture<'_, Result<ModelMetadata, String>> {
        Box::pin(async {
            if !matches!(
                self.protocol,
                ChatProtocol::OpenaiResponses | ChatProtocol::OpenaiChatCompletions
            ) || (!self.catalog.is_dynamic() && !self.catalog.is_public())
            {
                return Ok(ModelMetadata {
                    windows: self.catalog.model_windows(|_| None),
                    status: ModelCatalogStatus::default(),
                });
            }
            let list = self.fetch_model_list_result().await?;
            let data = list["data"]
                .as_array()
                .ok_or_else(|| "model endpoint returned an invalid model list".to_owned())?;
            if self.catalog.is_dynamic() {
                let probe = backend_config(&self.base_url, "");
                let mut seen = HashSet::new();
                let mut options = Vec::new();
                for entry in data {
                    if entry["capabilities"]["chat"].as_bool() == Some(false)
                        || matches!(entry["kind"].as_str(), Some("image" | "upscale"))
                    {
                        continue;
                    }
                    let Some(id) = entry["id"].as_str() else {
                        continue;
                    };
                    if !is_public_model_id(id) || !seen.insert(id.to_owned()) {
                        continue;
                    }
                    let status = parse_model_status(entry);
                    let efforts = encodable_efforts(&probe, self.protocol, id);
                    options.push(ModelOption {
                        id: id.to_owned(),
                        efforts,
                        status,
                    });
                }
                let default_id = options
                    .iter()
                    .find(|option| option.status.state == Some(ModelState::Loaded))
                    .or_else(|| options.first())
                    .map(|option| option.id.clone());
                self.catalog.update_dynamic(options, default_id);
            }
            catalog_metadata(&self.catalog, &list)
                .ok_or_else(|| "model endpoint returned an invalid model list".to_owned())
        })
    }

    fn identity(&self, selection: Option<&ModelSelection>) -> Option<ModelIdentity> {
        selection.map(|selection| self.model_identity(selection))
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(self.run(req, sink))
    }

    fn endpoint_settings(&self) -> Option<Value> {
        let endpoint = url::Url::parse(&self.base_url).ok()?;
        Some(json!({"base_url": endpoint.origin().ascii_serialization(), "protocol": self.protocol_name()}))
    }

    fn image_backend(&self) -> Option<Box<dyn crate::kernel::jobs::ImageBackend + '_>> {
        if !self.is_loopback_endpoint() { return None; }
        super::image_backend::LocalImageBackend::new(&self.base_url, &self.api_key)
            .map(|backend| Box::new(backend) as Box<dyn crate::kernel::jobs::ImageBackend>)
    }

    fn titles(&self) -> Option<&dyn TitleGenerator> {
        Some(self)
    }

    fn probe_context<'a>(&'a self, req: ModelRequest) -> BoxFuture<'a, CacheProbe> {
        Box::pin(self.probe(req))
    }

    fn warm<'a>(&'a self, model: &'a str) -> BoxFuture<'a, ResidencyOutcome> {
        Box::pin(self.warm_model(model))
    }

    fn evict<'a>(&'a self, model: &'a str) -> BoxFuture<'a, ResidencyOutcome> {
        Box::pin(self.evict_model(model))
    }

    fn endpoint_display(&self) -> Option<String> {
        let Ok(mut url) = reqwest::Url::parse(&self.base_url) else {
            return Some(
                self.base_url
                    .split(['?', '#'])
                    .next()
                    .unwrap_or(&self.base_url)
                    .to_owned(),
            );
        };
        let _ = url.set_username("");
        let _ = url.set_password(None);
        url.set_query(None);
        url.set_fragment(None);
        Some(url.to_string().trim_end_matches('/').to_owned())
    }

    fn is_loopback_endpoint(&self) -> bool {
        let Ok(url) = reqwest::Url::parse(&self.base_url) else {
            return false;
        };
        let Some(host) = url.host_str() else {
            return false;
        };
        let bare = host.trim_start_matches('[').trim_end_matches(']');
        bare.eq_ignore_ascii_case("localhost")
            || bare
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback())
    }
}

impl TitleGenerator for AdapterModel {
    /// One plain request on the endpoint the session uses: no tools, no cache key and no
    /// earlier response to continue.
    fn generate<'a>(
        &'a self,
        selection: Option<&'a ModelSelection>,
        input: &'a TitleInput,
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move { self.run(title_request(selection, input), &|_| {}).await })
    }
}

fn title_request(selection: Option<&ModelSelection>, input: &TitleInput) -> ModelRequest {
    ModelRequest {
        selection: selection.map(|selection| ModelSelection {
            model: selection.model.clone(),
            effort: Effort::Auto,
        }),
        messages: title_messages(input),
        tools: Vec::new(),
        cache_key: None,
        disable_tool_calls: false,
        max_tokens: Some(64),
        disable_reasoning: true,
        ephemeral_store: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::model::ImagePart;
    use serde_json::json;

    #[test]
    fn output_parse_stream_errors_keep_only_safe_diagnostics() {
        for (code, detail, kind, expected) in [
            ("output_parse_error", "argument\tapply_first\n is invalid", "output_parse_error", "argument apply_first is invalid"),
            ("grammar_violation", "incomplete tool call", "output_parse_error", "incomplete tool call"),
            ("unknown_error", "model unavailable", "model", "model unavailable"),
        ] {
            let mut parser = IncrementalStreamParser::new(&ChatProtocol::OpenaiResponses);
            let frame = SseFrame {
                event: Some("response.failed".to_owned()),
                data: json!({
                    "type": "response.failed",
                    "response": {"error": {"code": code, "message": detail}}
                })
                .to_string(),
            };
            let events = parser.push_frame(frame).unwrap();
            let err = Collector::new(ModelTurn::default(), false)
                .apply(events, &|_| {})
                .unwrap_err();
            assert_eq!(err.kind, kind);
            assert_eq!(err.message, expected);
        }
        let long_detail = "界".repeat(200);
        for detail in [
            " \t ",
            "BEARER\tfixture",
            "https://invalid.example",
            "API_KEY",
            "some SECRET",
            "TOKEN=fixture",
            "KEY=fixture",
            &format!("{long_detail} SECRET"),
        ] {
            let err = Collector::new(ModelTurn::default(), false)
                .apply(
                    vec![StreamEvent::Error {
                        code: Some("output_parse_error".into()),
                        message: detail.into(),
                    }],
                    &|_| {},
                )
                .unwrap_err();
            assert_eq!(err.kind, "output_parse_error");
            assert_eq!(err.message, STREAM_ERROR);
        }
        let truncated = sanitize_error_text(&long_detail);
        assert_eq!(truncated.chars().count(), 160);
        assert!(truncated.ends_with('…'));
    }

    #[tokio::test]
    async fn model_windows_ignore_unlisted_or_missing() {
        use axum::{Json, Router, http::HeaderMap, routing::get};

        let app = Router::new().route(
            "/v1/models",
            get(|headers: HeaderMap| async move {
                assert_eq!(headers["authorization"], "Bearer fixture-token");
                Json(json!({"data": [
                    {"id": "fixture-known", "max_position_embeddings": 2_097_152},
                    {"id": "fixture-missing", "context_length": 8192},
                    {"id": "fixture-invalid", "max_position_embeddings": "32768"},
                    {"id": "fixture-zero", "max_position_embeddings": 0},
                    {"id": "fixture-unlisted", "max_position_embeddings": 4096},
                ]}))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let model = |protocol, path| {
            AdapterModel::new(
                protocol,
                format!("http://{addr}{path}"),
                [
                    "fixture-known",
                    "fixture-missing",
                    "fixture-invalid",
                    "fixture-zero",
                    "fixture-absent",
                ]
                .map(str::to_owned)
                .into(),
                Secret::new("fixture-token".to_owned()),
                reqwest::Client::builder().no_proxy().build().unwrap(),
            )
            .unwrap()
        };

        let mut expected = ModelWindows::from([
            ("fixture-known".to_owned(), Some(2_097_152)),
            ("fixture-missing".to_owned(), None),
            ("fixture-invalid".to_owned(), None),
            ("fixture-zero".to_owned(), None),
            ("fixture-absent".to_owned(), None),
        ]);
        for protocol in [
            ChatProtocol::OpenaiResponses,
            ChatProtocol::OpenaiChatCompletions,
        ] {
            let adapter = model(protocol, "/v1/");
            let backend: &dyn Model = &adapter;
            assert_eq!(backend.model_windows().await, Some(expected.clone()));
        }
        expected.insert("fixture-known".to_owned(), None);
        let unavailable = model(ChatProtocol::OpenaiResponses, "/missing/v1");
        assert_eq!(unavailable.model_windows().await, None);
        let unsupported = model(ChatProtocol::AnthropicMessages, "/v1");
        assert_eq!(unsupported.model_windows().await, Some(expected));
        server.abort();
    }

    #[test]
    fn catalog_metadata_reads_lifecycle_fields_and_the_wired_limit() {
        let catalog = ModelCatalog::new(
            ["fixture-loaded", "fixture-loading", "fixture-plain", "fixture-absent"]
                .map(str::to_owned)
                .into(),
            |_| Vec::new(),
        )
        .unwrap();
        let list = json!({
            "wired_limit_bytes": 192_000_000_000u64,
            "data": [
                {"id": "fixture-loaded", "max_position_embeddings": 4096, "state": "loaded",
                 "residency_tier": "l0_full", "pinned": false, "resident_wired_bytes": 21_400_000_000u64,
                 "active_lanes": 1, "input_modalities": ["text", "image"]},
                {"id": "fixture-loading", "state": "loading", "load_progress_pct": 37.5,
                 "input_modalities": ["text"]},
                {"id": "fixture-plain", "max_position_embeddings": 8192},
                {"id": "fixture-unlisted", "state": "loaded"},
            ],
        });
        let metadata = catalog_metadata(&catalog, &list).unwrap();
        assert_eq!(metadata.windows["fixture-loaded"], Some(4096));
        assert_eq!(metadata.windows["fixture-absent"], None);
        assert_eq!(metadata.status.wired_limit_bytes, Some(192_000_000_000));
        let loaded = &metadata.status.models["fixture-loaded"];
        assert_eq!(loaded.state, Some(ModelState::Loaded));
        assert_eq!(loaded.resident_wired_bytes, Some(21_400_000_000));
        assert_eq!(loaded.active_lanes, Some(1));
        assert_eq!(loaded.reads_images(), Some(true));
        let loading = &metadata.status.models["fixture-loading"];
        assert_eq!(loading.state, Some(ModelState::Loading));
        assert_eq!(loading.load_progress_pct, Some(37.5));
        assert_eq!(loading.reads_images(), Some(false));
        assert!(!metadata.status.models.contains_key("fixture-plain"));
        assert!(!metadata.status.models.contains_key("fixture-unlisted"));
        let unlimited = catalog_metadata(&catalog, &json!({"wired_limit_bytes": 0, "data": []})).unwrap();
        assert_eq!(unlimited.status.wired_limit_bytes, None);
        assert_eq!(catalog_metadata(&catalog, &json!({})), None);
    }

    #[test]
    fn title_request_caps_output_and_uses_the_protocols_lowest_reasoning() {
        let input = TitleInput {
            turns: vec![crate::kernel::model::TitleTurn {
                question: "Plan the trip".to_owned(),
                answer: "Here is a plan".to_owned(),
            }],
        };
        use ChatProtocol::*;
        for (protocol, model, cap, reasoning, expected) in [
            (
                OpenaiResponses,
                "qwen3.8-27b",
                "/max_output_tokens",
                "/reasoning/effort",
                Some(json!("none")),
            ),
            (
                OpenaiChatCompletions,
                "qwen3.8-27b",
                "/max_completion_tokens",
                "/reasoning_effort",
                Some(json!("none")),
            ),
            (
                OpenaiResponses,
                "gpt-4o",
                "/max_output_tokens",
                "/reasoning",
                None,
            ),
            (
                OpenaiChatCompletions,
                "gpt-4o",
                "/max_completion_tokens",
                "/reasoning_effort",
                None,
            ),
            (
                AnthropicMessages,
                "claude-opus-5-5",
                "/max_tokens",
                "/thinking/type",
                Some(json!("disabled")),
            ),
            (
                AnthropicMessages,
                "claude-sonnet-5-5",
                "/max_tokens",
                "/thinking/type",
                Some(json!("between_tools")),
            ),
            (
                AnthropicMessages,
                "claude-sonnet-4-5",
                "/max_tokens",
                "/thinking",
                None,
            ),
            (
                GeminiGenerateContent,
                "gemini-2.5-flash",
                "/generationConfig/maxOutputTokens",
                "/generationConfig/thinkingConfig/thinkingBudget",
                Some(json!(0)),
            ),
            (
                GeminiGenerateContent,
                "gemini-2.5-pro",
                "/generationConfig/maxOutputTokens",
                "/generationConfig/thinkingConfig/thinkingBudget",
                Some(json!(128)),
            ),
            (
                GeminiGenerateContent,
                "gemini-3.1-pro-preview",
                "/generationConfig/maxOutputTokens",
                "/generationConfig/thinkingConfig/thinkingLevel",
                Some(json!("low")),
            ),
            (
                GeminiGenerateContent,
                "gemini-2.0-flash",
                "/generationConfig/maxOutputTokens",
                "/generationConfig/thinkingConfig",
                None,
            ),
        ] {
            let adapter = AdapterModel::new(
                protocol,
                "http://127.0.0.1:9/v1".to_owned(),
                vec![model.to_owned()],
                Secret::new(String::new()),
                reqwest::Client::new(),
            )
            .unwrap();
            for custom in [None, Some(Effort::High)] {
                let selection = custom.map(|effort| ModelSelection {
                    model: model.to_owned(),
                    effort,
                });
                let request = title_request(selection.as_ref(), &input);
                let selected = request
                    .selection
                    .clone()
                    .unwrap_or_else(|| adapter.catalog.default_selection().unwrap());
                let http = adapter.encode(&request, &selected).unwrap();
                let HttpBody::Json(body) = &http.body else {
                    panic!("a title request is JSON");
                };
                assert_eq!(body.pointer(cap), Some(&json!(64)), "{protocol:?} {model}");
                assert_eq!(
                    body.pointer(reasoning),
                    expected.as_ref(),
                    "{protocol:?} {model}"
                );
                assert!(
                    body.get("tools")
                        .and_then(Value::as_array)
                        .is_none_or(Vec::is_empty),
                    "{body}"
                );
                assert!(body.get("previous_response_id").is_none(), "{body}");
                assert!(body.get("prompt_cache_key").is_none(), "{body}");
                assert!(
                    body.to_string()
                        .contains("Person: Plan the trip\\nAssistant: Here is a plan"),
                    "{body}"
                );
            }
        }
    }

    #[tokio::test]
    async fn title_retries_an_unsupported_reasoning_setting_with_the_same_cap() {
        use axum::{Json, Router, http::StatusCode, response::IntoResponse, routing::post};

        let (sent, mut seen) = tokio::sync::mpsc::unbounded_channel();
        let app = Router::new().route("/v1/chat/completions", post(move |Json(body): Json<Value>| {
            let sent = sent.clone();
            async move {
                sent.send(body.clone()).unwrap();
                if body.get("reasoning_effort").is_some() {
                    return (StatusCode::BAD_REQUEST, Json(json!({
                        "error": {"message": "Unsupported value: reasoning_effort does not support none"}
                    }))).into_response();
                }
                let chunk = json!({"choices":[{"index":0,"delta":{"content":"Plan a trip"},"finish_reason":"stop"}]});
                ([("content-type", "text/event-stream")], format!("data: {chunk}\n\ndata: [DONE]\n\n")).into_response()
            }
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let adapter = AdapterModel::new(
            ChatProtocol::OpenaiChatCompletions,
            format!("http://{addr}/v1"),
            vec!["gpt-6.2-sol".to_owned()],
            Secret::new(String::new()),
            reqwest::Client::builder().no_proxy().build().unwrap(),
        )
        .unwrap();
        let input = TitleInput {
            turns: vec![crate::kernel::model::TitleTurn {
                question: "Plan the trip".to_owned(),
                answer: "Here is a plan".to_owned(),
            }],
        };
        let result = adapter.generate(None, &input).await;
        server.abort();
        assert_eq!(result.unwrap().text, "Plan a trip");
        let mut first = seen.try_recv().unwrap();
        assert_eq!(first["max_completion_tokens"], 64);
        assert_eq!(
            first.as_object_mut().unwrap().remove("reasoning_effort"),
            Some(json!("none"))
        );
        assert_eq!(seen.try_recv().unwrap(), first);
        assert!(seen.try_recv().is_err());
    }

    #[test]
    fn decode_utf8_replaces_bad_bytes_and_waits_for_split_sequences() {
        let mut pending = b"a\xffb\xe4\xb8".to_vec();
        assert_eq!(decode_utf8(&mut pending, false), "a\u{FFFD}b");
        assert_eq!(pending, b"\xe4\xb8");
        pending.push(0xad);
        assert_eq!(decode_utf8(&mut pending, false), "\u{4e2d}");
        assert!(pending.is_empty());
        pending.extend_from_slice(b"z\xe4");
        assert_eq!(decode_utf8(&mut pending, false), "z");
        assert_eq!(decode_utf8(&mut pending, true), "\u{FFFD}");
        assert!(pending.is_empty());
    }

    fn signature(sig: &str, origin: Option<ReasoningOrigin>) -> StreamEvent {
        StreamEvent::ReasoningSignature {
            signature: Some(sig.to_owned()),
            id: None,
            redacted: false,
            origin,
        }
    }

    /// Streams `events` from a Responses endpoint, then returns the turn and the assistant items
    /// the next request sends back.
    async fn responses_replay(
        model: &str,
        ephemeral_store: bool,
        events: &[Value],
    ) -> (ModelTurn, Vec<Value>) {
        use axum::{Json, Router, routing::post};

        let stream: String = events.iter().map(|event| format!("data: {event}\n\n")).collect();
        let (sent, mut seen) = tokio::sync::mpsc::unbounded_channel();
        let app = Router::new().route("/v1/responses", post(move |Json(body): Json<Value>| {
            sent.send(body).unwrap();
            let stream = stream.clone();
            async move { ([("content-type", "text/event-stream")], stream) }
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let adapter = AdapterModel::new(
            ChatProtocol::OpenaiResponses,
            format!("http://{addr}/v1"),
            vec![model.to_owned()],
            Secret::new(String::new()),
            reqwest::Client::builder().no_proxy().build().unwrap(),
        )
        .unwrap();
        let mut request = ModelRequest {
            selection: None,
            messages: vec![Message::User {
                text: "check".to_owned(),
                steered: false,
                images: Vec::new(),
            }],
            tools: Vec::new(),
            cache_key: None,
            disable_tool_calls: false,
            max_tokens: None,
            disable_reasoning: false,
            ephemeral_store,
        };
        let turn = adapter.complete(request.clone(), &|_| {}).await.unwrap();
        request.messages.push(Message::Assistant {
            reasoning: turn.reasoning.clone(),
            opaque: turn.opaque.clone(),
            text: turn.text.clone(),
            tool_calls: turn.tool_calls.clone(),
        });
        adapter.complete(request, &|_| {}).await.unwrap();
        server.abort();
        seen.try_recv().unwrap();
        let replay = seen.try_recv().unwrap();
        (turn, replay["input"].as_array().unwrap()[1..].to_vec())
    }

    fn summary_delta(id: &str, text: &str) -> Value {
        json!({"type": "response.reasoning_summary_text.delta", "item_id": id, "summary_index": 0,
            "delta": text})
    }

    fn item_done(index: usize, item: &Value) -> Value {
        json!({"type": "response.output_item.done", "output_index": index, "item": item})
    }

    fn answer_delta() -> Value {
        json!({"type": "response.output_text.delta", "delta": "ok"})
    }

    fn completed(output: &[Value]) -> Value {
        json!({"type": "response.completed",
            "response": {"id": "resp_1", "status": "completed", "output": output}})
    }

    fn reasoning_item(id: &str, text: &str, state: Option<&str>) -> Value {
        let mut item = json!({"type": "reasoning", "id": id,
            "summary": [{"type": "summary_text", "text": text}]});
        if let Some(state) = state {
            item["encrypted_content"] = json!(state);
        }
        item
    }

    #[tokio::test]
    async fn late_reasoning_state_completes_its_item_before_the_function_call() {
        let call = json!({"type": "function_call", "id": "fc_1", "call_id": "call_1",
            "name": "read", "arguments": "{}"});
        let sealed = reasoning_item("rs_1", "plan", Some("enc_1"));
        let events = [
            summary_delta("rs_1", "plan"),
            item_done(0, &reasoning_item("rs_1", "plan", None)),
            item_done(1, &call),
            completed(&[sealed.clone(), call]),
        ];
        for ephemeral_store in [false, true] {
            let (turn, replay) = responses_replay("gpt-5.2", ephemeral_store, &events).await;
            assert_eq!(turn.tool_calls.len(), 1, "{ephemeral_store}");
            assert_eq!(
                replay,
                [
                    sealed.clone(),
                    json!({"type": "function_call", "call_id": "call_1", "name": "read",
                        "arguments": "{}"}),
                ],
                "{ephemeral_store}"
            );
        }
    }

    #[tokio::test]
    async fn id_only_reasoning_is_never_replayed_by_id() {
        for text in ["", "plan"] {
            let mut events = vec![
                item_done(0, &json!({"type": "reasoning", "id": "rs_1", "summary": []})),
                answer_delta(),
                completed(&[]),
            ];
            if !text.is_empty() {
                events.insert(0, summary_delta("rs_1", text));
            }
            for ephemeral_store in [false, true] {
                let (turn, replay) = responses_replay("gpt-5.2", ephemeral_store, &events).await;
                assert_eq!(turn.reasoning, text, "{ephemeral_store}");
                assert_eq!(turn.opaque, None, "{text:?} {ephemeral_store}");
                assert_eq!(replay, [json!({"role": "assistant", "content": "ok"})]);
            }
        }
    }

    #[tokio::test]
    async fn open_models_get_id_only_reasoning_back_as_plain_text() {
        let events = [
            json!({"type": "response.reasoning_text.delta", "item_id": "rs_1", "delta": "plan"}),
            item_done(0, &json!({"type": "reasoning", "id": "rs_1", "summary": [],
                "content": [{"type": "reasoning_text", "text": "plan"}]})),
            answer_delta(),
            completed(&[]),
        ];
        for ephemeral_store in [false, true] {
            let (turn, replay) = responses_replay("qwen3.8-27b", ephemeral_store, &events).await;
            assert_eq!(turn.opaque, None, "{ephemeral_store}");
            assert_eq!(
                replay,
                [
                    json!({"type": "reasoning",
                        "content": [{"type": "reasoning_text", "text": "plan"}]}),
                    json!({"role": "assistant", "content": "ok"}),
                ],
                "{ephemeral_store}"
            );
        }
    }

    #[tokio::test]
    async fn an_id_only_reasoning_block_stays_apart_from_the_signed_block_after_it() {
        let sealed = reasoning_item("rs_2", "b", Some("enc_2"));
        let events = [
            summary_delta("rs_1", "a"),
            item_done(0, &reasoning_item("rs_1", "a", None)),
            summary_delta("rs_2", "b"),
            item_done(1, &sealed),
            answer_delta(),
            completed(&[]),
        ];
        let answer = json!({"role": "assistant", "content": "ok"});
        let plain = json!({"type": "reasoning", "content": [{"type": "reasoning_text", "text": "a"}]});
        for (model, expected) in [
            ("gpt-5.2", vec![sealed.clone(), answer.clone()]),
            ("qwen3.8-27b", vec![plain, sealed.clone(), answer]),
        ] {
            for ephemeral_store in [false, true] {
                let (turn, replay) = responses_replay(model, ephemeral_store, &events).await;
                let blocks: Vec<CoreContent> =
                    serde_json::from_slice(turn.opaque.as_deref().unwrap()).unwrap();
                assert_eq!(
                    blocks[..2],
                    [
                        CoreContent::Reasoning {
                            text: "a".to_owned(),
                            signature: None,
                            id: None,
                            redacted: false,
                            origin: None,
                        },
                        CoreContent::Reasoning {
                            text: "b".to_owned(),
                            signature: Some("enc_2".to_owned()),
                            id: Some("rs_2".to_owned()),
                            redacted: false,
                            origin: Some(ReasoningOrigin::OpenaiResponses),
                        },
                    ]
                );
                assert_eq!(replay, expected, "{model} {ephemeral_store}");
            }
        }
    }

    #[test]
    fn collector_places_calls_at_their_first_event_with_their_signatures() {
        let delta = |id: &str, name: &str| StreamEvent::ToolCallDelta {
            call_id: id.to_owned(),
            name: Some(name.to_owned()),
            arguments_delta: String::new(),
        };
        let done = |id: &str, name: &str| StreamEvent::ToolCall {
            call_id: id.to_owned(),
            name: name.to_owned(),
            arguments: json!({}),
            thought: None,
        };
        let call = |id: &str, name: &str| CoreContent::ToolCall {
            call_id: id.to_owned(),
            name: name.to_owned(),
            arguments: json!({}),
            thought: None,
        };
        let part_signature = |sig: &str| CoreContent::Reasoning {
            text: String::new(),
            signature: Some(sig.to_owned()),
            id: None,
            redacted: false,
            origin: Some(ReasoningOrigin::GeminiPartSignature),
        };
        let mut collector = Collector::new(ModelTurn::default(), true);
        collector
            .apply(
                vec![
                    StreamEvent::ReasoningDelta {
                        text: "think".to_owned(),
                    },
                    delta("a", "read"),
                    StreamEvent::TextDelta {
                        text: "between".to_owned(),
                    },
                    delta("b", "write"),
                    delta("c", "list"),
                    done("a", "read"),
                    signature("sig_a", Some(ReasoningOrigin::GeminiPartSignature)),
                    done("b", "write"),
                    signature("sig_b", Some(ReasoningOrigin::GeminiPartSignature)),
                    StreamEvent::TextDelta {
                        text: "after".to_owned(),
                    },
                    signature("sig_text", Some(ReasoningOrigin::GeminiPartSignature)),
                ],
                &|_| {},
            )
            .unwrap();
        let turn = collector.finish();
        let blocks: Vec<CoreContent> =
            serde_json::from_slice(turn.opaque.as_deref().unwrap()).unwrap();
        assert_eq!(
            blocks,
            vec![
                CoreContent::Reasoning {
                    text: "think".to_owned(),
                    signature: None,
                    id: None,
                    redacted: false,
                    origin: None,
                },
                call("a", "read"),
                part_signature("sig_a"),
                CoreContent::Text {
                    text: "between".to_owned(),
                },
                call("b", "write"),
                part_signature("sig_b"),
                CoreContent::Text {
                    text: "after".to_owned(),
                },
                part_signature("sig_text"),
            ],
            "the unfinished call `c` takes no place"
        );
        assert_eq!(
            turn.tool_calls
                .iter()
                .map(|call| call.call_id.as_str())
                .collect::<Vec<_>>(),
            ["a", "b"]
        );
    }

    #[test]
    fn collector_maps_rejected_tool_batches_to_output_parse_errors() {
        for code in ["duplicate_tool_call", "invalid_tool_arguments"] {
            let mut collector = Collector::new(ModelTurn::default(), true);
            let error = collector
                .apply(
                    vec![StreamEvent::Error {
                        message: "bad batch".to_owned(),
                        code: Some(code.to_owned()),
                    }],
                    &|_| {},
                )
                .unwrap_err();
            assert_eq!(error.kind, "output_parse_error", "{code}");
        }
    }

    #[test]
    fn collector_keeps_every_signed_block_thought_and_merged_usage() {
        let mut collector = Collector::new(ModelTurn::default(), true);
        let events = vec![
            StreamEvent::MessageStart {
                id: Some("resp_1".to_owned()),
                model: None,
            },
            StreamEvent::ReasoningDelta {
                text: "one".to_owned(),
            },
            signature("sig1", Some(ReasoningOrigin::Anthropic)),
            StreamEvent::ReasoningDelta {
                text: "two".to_owned(),
            },
            signature("sig2", Some(ReasoningOrigin::Anthropic)),
            StreamEvent::TextDelta {
                text: "h".to_owned(),
            },
            StreamEvent::TextDelta {
                text: "i".to_owned(),
            },
            signature("sig3", Some(ReasoningOrigin::GeminiPartSignature)),
            StreamEvent::ToolCall {
                call_id: "c1".to_owned(),
                name: "read".to_owned(),
                arguments: json!({ "path": "a" }),
                thought: Some("call-sig".to_owned()),
            },
            StreamEvent::Usage {
                usage: CoreUsage {
                    prompt_tokens: 10,
                    cached_tokens: Some(4),
                    ..CoreUsage::default()
                },
            },
            StreamEvent::Done {
                finish_reason: None,
                usage: Some(CoreUsage {
                    completion_tokens: 5,
                    ..CoreUsage::default()
                }),
            },
        ];
        collector.apply(events, &|_| {}).unwrap();
        let turn = collector.finish();
        assert_eq!(turn.response_id.as_deref(), Some("resp_1"));
        assert_eq!(turn.reasoning, "onetwo");
        assert_eq!(turn.text, "hi");
        assert_eq!(turn.tool_calls[0].thought.as_deref(), Some("call-sig"));
        assert_eq!(
            (turn.usage.input, turn.usage.output, turn.usage.cache_read),
            (Some(6), Some(5), Some(4))
        );
        let blocks: Vec<CoreContent> =
            serde_json::from_slice(turn.opaque.as_deref().unwrap()).unwrap();
        let reasoning = |text: &str, sig: &str, origin| CoreContent::Reasoning {
            text: text.to_owned(),
            signature: Some(sig.to_owned()),
            id: None,
            redacted: false,
            origin: Some(origin),
        };
        let call = CoreContent::ToolCall {
            call_id: "c1".to_owned(),
            name: "read".to_owned(),
            arguments: json!({ "path": "a" }),
            thought: Some("call-sig".to_owned()),
        };
        let expected = vec![
            reasoning("one", "sig1", ReasoningOrigin::Anthropic),
            reasoning("two", "sig2", ReasoningOrigin::Anthropic),
            CoreContent::Text {
                text: "hi".to_owned(),
            },
            reasoning("", "sig3", ReasoningOrigin::GeminiPartSignature),
            call.clone(),
        ];
        assert_eq!(blocks, expected);

        let model = AdapterModel::new(
            ChatProtocol::GeminiGenerateContent,
            "http://127.0.0.1:1".to_owned(),
            vec!["m".to_owned()],
            Secret::new(String::new()),
            reqwest::Client::new(),
        )
        .unwrap();
        let selected = model.catalog.default_selection().unwrap();
        let assistant = |opaque: Option<Vec<u8>>| ModelRequest {
            selection: None,
            messages: vec![Message::Assistant {
                reasoning: turn.reasoning.clone(),
                opaque,
                text: turn.text.clone(),
                tool_calls: turn.tool_calls.clone(),
            }],
            tools: Vec::new(),
            cache_key: None,
            disable_tool_calls: false,
            max_tokens: None,
            disable_reasoning: false,
            ephemeral_store: false,
        };
        let replayed = model.core_request(&assistant(turn.opaque.clone()), &selected);
        assert_eq!(replayed.messages[0].content, expected);
        let rebuilt = model.core_request(&assistant(None), &selected);
        assert_eq!(rebuilt.messages[0].content.last(), Some(&call));
    }

    #[test]
    fn only_lossless_efforts_are_selectable_and_auto_has_no_wire_field() {
        for protocol in ["responses", "chat", "anthropic", "gemini"] {
            let model = AdapterModel::new(
                AdapterModel::protocol(protocol).unwrap(),
                "http://127.0.0.1:1/v1".to_owned(),
                vec!["fixture-unknown".into(), "gpt-4o".into(), "gpt-5.2".into()],
                Secret::new(String::new()),
                reqwest::Client::new(),
            )
            .unwrap();
            let compatible = matches!(protocol, "responses" | "chat");
            for option in model.catalog.options() {
                let expected: Vec<_> = Effort::NAMED
                    .into_iter()
                    .filter(|effort| {
                        compatible
                            && option.id != "gpt-4o"
                            && !(option.id == "gpt-5.2" && *effort == Effort::Minimal)
                    })
                    .collect();
                assert_eq!(option.efforts, expected, "{protocol} {}", option.id);
                for effort in std::iter::once(Effort::Auto).chain(Effort::NAMED) {
                    let selected = ModelSelection {
                        model: option.id.clone(),
                        effort,
                    };
                    let req = ModelRequest {
                        selection: Some(selected.clone()),
                        messages: vec![Message::User {
                            text: "fixture".into(),
                            steered: false,
                            images: Vec::new(),
                        }],
                        tools: Vec::new(),
                        cache_key: None,
                        disable_tool_calls: false,
                        max_tokens: None,
                        disable_reasoning: false,
                        ephemeral_store: false,
                    };
                    if effort != Effort::Auto && !expected.contains(&effort) {
                        assert!(
                            matches!(model.encode(&req, &selected), Err(error) if error.kind == "config")
                        );
                        continue;
                    }
                    let encoded = model.encode(&req, &selected).unwrap();
                    let HttpBody::Json(body) = &encoded.body else {
                        panic!("expected a JSON body");
                    };
                    if effort == Effort::Auto {
                        assert!(model.core_request(&req, &selected).reasoning.is_none());
                        assert!(body.pointer("/reasoning/effort").is_none());
                        assert!(body.get("reasoning_effort").is_none());
                    } else {
                        let field = if protocol == "responses" {
                            "/reasoning/effort"
                        } else {
                            "/reasoning_effort"
                        };
                        assert_eq!(
                            body.pointer(field).and_then(Value::as_str),
                            Some(effort.as_str())
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn base64_matches_the_standard_alphabet_with_padding() {
        let cases: [(&[u8], &str); 6] = [
            (b"", ""),
            (b"f", "Zg=="),
            (b"fo", "Zm8="),
            (b"foo", "Zm9v"),
            (b"foob", "Zm9vYg=="),
            (b"\xff\xfe\xfd", "//79"),
        ];
        for (raw, encoded) in cases {
            assert_eq!(base64(raw), encoded);
        }
    }

    #[test]
    fn core_request_puts_images_on_their_user_message_with_bare_media_types() {
        let model = AdapterModel::new(
            ChatProtocol::AnthropicMessages,
            "http://127.0.0.1:1".to_owned(),
            vec!["m".to_owned()],
            Secret::new(String::new()),
            reqwest::Client::new(),
        )
        .unwrap();
        let image = |mime: &str| ImagePart {
            mime: mime.to_owned(),
            data: std::sync::Arc::from(b"foo".as_slice()),
        };
        let core = model.core_request(
            &ModelRequest {
                selection: None,
                messages: vec![
                    Message::User {
                        text: "look".to_owned(),
                        steered: false,
                        images: vec![image("IMAGE/PNG; charset=binary")],
                    },
                    Message::User {
                        text: String::new(),
                        steered: false,
                        images: vec![image("image/jpeg")],
                    },
                ],
                tools: Vec::new(),
                cache_key: Some("s".to_owned()),
                disable_tool_calls: false,
                max_tokens: None,
                disable_reasoning: false,
                ephemeral_store: false,
            },
            &model.catalog.default_selection().unwrap(),
        );
        let source = |mime: &str| CoreContent::Image {
            source: json!({ "data": "Zm9v", "media_type": mime }),
        };
        assert_eq!(
            core.messages[0].content,
            vec![
                CoreContent::Text {
                    text: "look".to_owned()
                },
                source("image/png"),
            ]
        );
        assert_eq!(core.messages[1].content, vec![source("image/jpeg")]);
        let cache = core.prompt_cache.unwrap();
        assert_eq!(
            (cache.key.as_deref(), cache.breakpoints),
            (Some("s"), vec![1])
        );
    }

    #[tokio::test]
    async fn cache_probe_url_and_unsupported_backends_return_unknown() {
        assert_eq!(
            cache_probe_url("http://127.0.0.1:8080/v1"),
            "http://127.0.0.1:8080/vf/v1/cache/probe"
        );
        assert_eq!(
            cache_probe_url("http://127.0.0.1:8080/v1/"),
            "http://127.0.0.1:8080/vf/v1/cache/probe"
        );
        assert_eq!(
            cache_probe_url("http://127.0.0.1:8080/prefix/v1"),
            "http://127.0.0.1:8080/prefix/vf/v1/cache/probe"
        );
        assert_eq!(
            cache_probe_url("http://127.0.0.1:8080"),
            "http://127.0.0.1:8080/vf/v1/cache/probe"
        );
        let req = ModelRequest {
            selection: None,
            messages: vec![Message::User {
                text: "hi".to_owned(),
                steered: false,
                images: Vec::new(),
            }],
            tools: Vec::new(),
            cache_key: Some("s".to_owned()),
            disable_tool_calls: false,
            max_tokens: None,
            disable_reasoning: false,
            ephemeral_store: false,
        };
        let anthropic = AdapterModel::new(
            ChatProtocol::AnthropicMessages,
            "http://127.0.0.1:1/v1".to_owned(),
            vec!["org/model".to_owned()],
            Secret::new(String::new()),
            reqwest::Client::new(),
        )
        .unwrap();
        assert_eq!(anthropic.probe_context(req.clone()).await, CacheProbe::unknown());

        let unreachable = AdapterModel::new(
            ChatProtocol::OpenaiChatCompletions,
            "http://127.0.0.1:1/v1".to_owned(),
            vec!["org/model".to_owned()],
            Secret::new(String::new()),
            reqwest::Client::new(),
        )
        .unwrap();
        assert_eq!(unreachable.probe_context(req).await, CacheProbe::unknown());
    }

    #[test]
    fn progress_frames_keep_only_reported_well_formed_fields() {
        use RunProgressStage::{Decoding, LoadingWeights, Prefilling};
        let frame = |event: Option<&str>, data: Value| SseFrame {
            event: event.map(ToOwned::to_owned),
            data: data.to_string(),
        };
        let progress = |stage, completed, total, percent, detail: Option<&str>| Progress {
            stage,
            completed,
            total,
            percent,
            detail: detail.map(ToOwned::to_owned),
            cached_tokens: None,
            generated_tokens: None,
            elapsed_ms: None,
        };
        let typed = |extra: Value| {
            let mut data = json!({ "type": PROGRESS_EVENT });
            data.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            data
        };
        let cases = [
            (
                frame(Some(PROGRESS_EVENT), json!({"stage": "prefilling", "completed": 64000, "total": 140000})),
                Some(Some(progress(Prefilling, Some(64000), Some(140000), None, None))),
            ),
            (
                frame(None, typed(json!({"stage": "loading_weights", "percent": 74}))),
                Some(Some(progress(LoadingWeights, None, None, Some(74.0), None))),
            ),
            (
                frame(None, typed(json!({"stage": "decoding", "percent": 140, "detail": ""}))),
                Some(Some(progress(Decoding, None, None, None, None))),
            ),
            (
                frame(None, typed(json!({"stage": "prefilling", "completed": 9, "total": 3}))),
                Some(None),
            ),
            (frame(None, typed(json!({"stage": "thinking"}))), Some(None)),
            (
                frame(Some("response.output_text.delta"), json!({"delta": PROGRESS_EVENT})),
                None,
            ),
            (
                frame(None, json!({"type": "response.output_text.delta", "delta": PROGRESS_EVENT})),
                None,
            ),
        ];
        for (frame, want) in cases {
            assert_eq!(progress_frame(&frame), want, "{}", frame.data);
        }
    }

    #[test]
    fn snapshots_report_loading_only_while_the_model_loads() {
        let loading = |pct: Option<f32>| {
            Some(Some(Progress {
                percent: pct,
                ..Progress::stage(RunProgressStage::LoadingWeights)
            }))
        };
        let cases = [
            (json!({"state": "loading", "load_progress_pct": 74}), loading(Some(74.0))),
            (json!({"state": "loading"}), loading(None)),
            (json!({"state": "loading", "load_progress_pct": -1}), loading(None)),
            (json!({"state": "loaded", "load_progress_pct": 100}), Some(None)),
            (json!({"id": "m", "object": "model"}), None),
        ];
        for (snapshot, want) in cases {
            assert_eq!(load_progress(&snapshot), want, "{snapshot}");
        }
        assert_eq!(path_segment("org/Model-1.5_a~b:c"), "org%2FModel-1.5_a~b%3Ac");
        assert_eq!(endpoint_root("http://h:1/v1/"), "http://h:1");
    }

    #[test]
    fn encode_sets_progress_header_parallel_tool_calls_and_open_model_reasoning() {
        use crate::ext::ToolSpec;
        use vf_harness_proto::tree::ExecClass;

        let tool = ToolSpec {
            name: "read".to_owned(),
            description: "Read a file".to_owned(),
            parameters: json!({ "type": "object", "properties": {} }),
            class: ExecClass::Read,
        };
        let req = ModelRequest {
            selection: None,
            messages: vec![
                Message::User {
                    text: "check files".to_owned(),
                    steered: false,
                    images: Vec::new(),
                },
                Message::Assistant {
                    reasoning: "plan parallel reads".to_owned(),
                    opaque: None,
                    text: "Reading now.".to_owned(),
                    tool_calls: Vec::new(),
                },
            ],
            tools: vec![tool],
            cache_key: Some("s".to_owned()),
            disable_tool_calls: false,
            max_tokens: None,
            disable_reasoning: false,
            ephemeral_store: false,
        };

        for protocol in [
            ChatProtocol::OpenaiResponses,
            ChatProtocol::OpenaiChatCompletions,
        ] {
            let adapter = AdapterModel::new(
                protocol,
                "http://127.0.0.1:8080/v1".to_owned(),
                vec!["qwen3.8-27b".to_owned()],
                Secret::new(String::new()),
                reqwest::Client::new(),
            )
            .unwrap();
            let selected = adapter.catalog.default_selection().unwrap();
            let http = adapter.encode(&req, &selected).unwrap();
            assert_eq!(
                http.headers
                    .iter()
                    .find(|(name, _)| name == "X-Vesperforge-Progress")
                    .map(|(_, value)| value.as_str()),
                Some("1")
            );
            let HttpBody::Json(ref body) = http.body else {
                panic!("expected json body");
            };
            assert_eq!(body["parallel_tool_calls"], json!(true));
            if protocol == ChatProtocol::OpenaiResponses {
                assert_eq!(
                    body["input"][1],
                    json!({
                        "type": "reasoning",
                        "content": [{ "type": "reasoning_text", "text": "plan parallel reads" }]
                    })
                );
            }

            let disabled = ModelRequest {
                disable_tool_calls: true,
                ..req.clone()
            };
            let disabled_http = adapter.encode(&disabled, &selected).unwrap();
            let HttpBody::Json(ref disabled_body) = disabled_http.body else {
                panic!("expected json body");
            };
            assert!(disabled_body.get("parallel_tool_calls").is_none());
        }
    }

    #[test]
    fn collector_prefers_vf_timings_and_computes_deterministic_fallback() {
        use llm_adapter::core::CoreTimings;

        let mut with_timings = Collector::new(ModelTurn::default(), true);
        with_timings
            .apply(
                vec![
                    StreamEvent::MessageStart {
                        id: Some("r1".to_owned()),
                        model: None,
                    },
                    StreamEvent::TextDelta {
                        text: "ok".to_owned(),
                    },
                    StreamEvent::Done {
                        finish_reason: Some("stop".to_owned()),
                        usage: Some(CoreUsage {
                            prompt_tokens: 512,
                            completion_tokens: 41,
                            total_tokens: 553,
                            timings: Some(CoreTimings {
                                queue_ms: Some(1.0),
                                prefill_ms: Some(50.4),
                                decode_ms: Some(400.6),
                                prefill_tokens: Some(400),
                                prefill_tok_s: Some(7936.5),
                                decode_tok_s: Some(99.8),
                            }),
                            ..CoreUsage::default()
                        }),
                    },
                ],
                &|_| {},
            )
            .unwrap();
        let turn = with_timings.finish();
        assert_eq!(turn.usage.prefill_tokens, Some(400));
        assert_eq!(turn.usage.prefill_ms, Some(50));
        assert_eq!(turn.usage.prefill_tok_s, Some(7936.5));
        assert_eq!(turn.usage.decode_ms, Some(401));
        assert_eq!(turn.usage.decode_tok_s, Some(99.8));

        let mut fallback = Collector::new(ModelTurn::default(), true);
        fallback
            .apply(
                vec![StreamEvent::Done {
                    finish_reason: Some("stop".to_owned()),
                    usage: Some(CoreUsage {
                        prompt_tokens: 300,
                        cached_tokens: Some(100),
                        completion_tokens: 21,
                        total_tokens: 321,
                        ..CoreUsage::default()
                    }),
                }],
                &|_| {},
            )
            .unwrap();
        let finished = Instant::now();
        fallback.message_start_at = finished.checked_sub(Duration::from_millis(600));
        fallback.first_output_at = finished.checked_sub(Duration::from_millis(500));
        let turn = fallback.finish_at(finished);
        assert_eq!(turn.usage.prefill_tokens, Some(200));
        assert_eq!(turn.usage.prefill_ms, Some(100));
        assert!((turn.usage.prefill_tok_s.unwrap() - 2000.0).abs() < 1.0);
        assert_eq!(turn.usage.decode_ms, Some(500));
        assert!((turn.usage.decode_tok_s.unwrap() - 40.0).abs() < 0.1);
    }

    #[test]
    fn chat_completions_without_vf_timings_omits_zero_prefill_ms() {
        let mut collector = Collector::new(ModelTurn::default(), false);
        collector
            .apply(
                vec![
                    StreamEvent::MessageStart {
                        id: Some("chat_1".to_owned()),
                        model: None,
                    },
                    StreamEvent::TextDelta {
                        text: "hello".to_owned(),
                    },
                    StreamEvent::Done {
                        finish_reason: Some("stop".to_owned()),
                        usage: Some(CoreUsage {
                            prompt_tokens: 256,
                            completion_tokens: 10,
                            total_tokens: 266,
                            ..CoreUsage::default()
                        }),
                    },
                ],
                &|_| {},
            )
            .unwrap();
        let finished = collector.first_output_at.unwrap();
        let turn = collector.finish_at(finished);
        assert_eq!(turn.usage.prefill_tokens, Some(256));
        assert_eq!(turn.usage.prefill_ms, None);
        assert_eq!(turn.usage.prefill_tok_s, None);
        assert_eq!(turn.usage.decode_ms, None);
        assert_eq!(turn.usage.decode_tok_s, None);
    }

    #[test]
    fn tool_call_delta_stamps_first_output_at_before_final_tool_call() {
        let mut collector = Collector::new(ModelTurn::default(), true);
        collector
            .apply(
                vec![
                    StreamEvent::MessageStart {
                        id: Some("resp_tc".to_owned()),
                        model: None,
                    },
                    StreamEvent::ToolCallDelta {
                        call_id: "call_1".to_owned(),
                        name: Some("read".to_owned()),
                        arguments_delta: "{\"path\":".to_owned(),
                    },
                ],
                &|_| {},
            )
            .unwrap();
        assert!(collector.first_output_at.is_some());
        let first_delta_at = collector.first_output_at.unwrap();
        collector
            .apply(
                vec![
                    StreamEvent::ToolCall {
                        call_id: "call_1".to_owned(),
                        name: "read".to_owned(),
                        arguments: json!({ "path": "a.rs" }),
                        thought: None,
                    },
                    StreamEvent::Done {
                        finish_reason: Some("tool_calls".to_owned()),
                        usage: Some(CoreUsage {
                            prompt_tokens: 200,
                            completion_tokens: 11,
                            total_tokens: 211,
                            ..CoreUsage::default()
                        }),
                    },
                ],
                &|_| {},
            )
            .unwrap();
        assert_eq!(collector.first_output_at, Some(first_delta_at));
        let finished = Instant::now();
        collector.message_start_at = finished.checked_sub(Duration::from_millis(400));
        collector.first_output_at = finished.checked_sub(Duration::from_millis(250));
        let turn = collector.finish_at(finished);
        assert_eq!(turn.usage.prefill_ms, Some(150));
        assert_eq!(turn.usage.decode_ms, Some(250));
        assert!((turn.usage.decode_tok_s.unwrap() - 40.0).abs() < 0.1);
    }

    #[test]
    fn responses_provisional_item_id_merges_into_authoritative_call_id() {
        let frames = [
            (
                "response.created",
                json!({"type":"response.created","response":{"id":"resp_wait","model":"vf","status":"in_progress"}}),
            ),
            (
                "response.output_item.added",
                json!({"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","id":"fc_1","name":"read","arguments":""}}),
            ),
            (
                "response.function_call_arguments.delta",
                json!({"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":0,"delta":"{\"path\":"}),
            ),
            (
                "response.function_call_arguments.delta",
                json!({"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":0,"delta":"\"a.txt\"}"}),
            ),
            (
                "response.function_call_arguments.done",
                json!({"type":"response.function_call_arguments.done","item_id":"fc_1","output_index":0,"arguments":"{\"path\":\"a.txt\"}"}),
            ),
            (
                "response.output_item.done",
                json!({"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"read","arguments":"{\"path\":\"a.txt\"}"}}),
            ),
            (
                "response.completed",
                json!({"type":"response.completed","response":{"id":"resp_wait","model":"vf","status":"completed","usage":{"input_tokens":3,"output_tokens":2,"total_tokens":5}}}),
            ),
        ];
        let mut parser = IncrementalStreamParser::new(&ChatProtocol::OpenaiResponses);
        let mut collector = Collector::new(ModelTurn::default(), true);
        let mut seen_events = Vec::new();
        for (event, data) in frames {
            let frame = SseFrame {
                event: Some(event.to_owned()),
                data: data.to_string(),
            };
            let events = parser.push_frame(frame).unwrap();
            seen_events.extend(events.iter().cloned());
            collector.apply(events, &|_| {}).unwrap();
        }
        let tail = parser.finish();
        seen_events.extend(tail.iter().cloned());
        collector.apply(tail, &|_| {}).unwrap();

        assert!(
            !seen_events.iter().any(|event| matches!(
                event,
                StreamEvent::ToolCallDelta { call_id, .. } | StreamEvent::ToolCall { call_id, .. }
                    if call_id == "fc_1"
            )),
            "provisional item_id leaked into stream events: {seen_events:#?}"
        );
        assert!(
            !collector.calls.contains_key("fc_1"),
            "provisional item_id slot left in collector: {:?}",
            collector.calls
        );
        assert_eq!(collector.calls.len(), 1, "unexpected collector slots: {:?}", collector.calls);
        assert_eq!(collector.calls.get("call_1").map(|(_, done)| *done), Some(true));
        let turn = collector.finish();
        assert_eq!(turn.tool_calls.len(), 1, "unexpected tool calls: {:?}", turn.tool_calls);
        assert_eq!(turn.tool_calls[0].call_id, "call_1");
        assert_eq!(turn.tool_calls[0].name, "read");
        assert_eq!(turn.tool_calls[0].args, json!({"path": "a.txt"}));
    }

    #[test]
    fn load_progress_reports_queued_with_memory_detail() {
        let queued_cold = json!({"state": "cold", "queued_requests": 2});
        assert_eq!(
            load_progress(&queued_cold),
            Some(Some(Progress {
                detail: Some("Waiting for memory".to_owned()),
                ..Progress::stage(RunProgressStage::Queued)
            }))
        );
        let queued_loaded = json!({"state": "loaded", "queued_requests": 1});
        assert_eq!(
            load_progress(&queued_loaded),
            Some(Some(Progress::stage(RunProgressStage::Queued)))
        );
        let idle = json!({"state": "loaded", "queued_requests": 0});
        assert_eq!(load_progress(&idle), Some(None));
    }

    #[tokio::test(start_paused = true)]
    async fn pre_header_retry_respects_retryable_stage_and_cancel() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        async fn serve_sequence(responses: Vec<String>) -> (String, Arc<AtomicUsize>) {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}/v1", listener.local_addr().unwrap());
            let hits = Arc::new(AtomicUsize::new(0));
            let hits_bg = hits.clone();
            // Reads one whole request. A load poll that the paused clock times out drops its
            // connection unanswered, so only a complete POST takes the next scripted reply.
            async fn read_request(sock: &mut tokio::net::TcpStream) -> Option<String> {
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                let end = loop {
                    if let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        break end + 4;
                    }
                    let n = sock.read(&mut buf).await.ok().filter(|&n| n > 0)?;
                    raw.extend_from_slice(&buf[..n]);
                };
                let head = String::from_utf8(raw[..end].to_vec()).ok()?;
                let length = head
                    .lines()
                    .find_map(|line| {
                        let line = line.to_ascii_lowercase();
                        line.strip_prefix("content-length:").map(|v| v.trim().parse::<usize>())
                    })
                    .transpose()
                    .ok()?
                    .unwrap_or(0);
                while raw.len() < end + length {
                    let n = sock.read(&mut buf).await.ok().filter(|&n| n > 0)?;
                    raw.extend_from_slice(&buf[..n]);
                }
                Some(head)
            }
            tokio::spawn(async move {
                let mut iter = responses.into_iter();
                loop {
                    let Ok((mut sock, _)) = listener.accept().await else { break };
                    let Some(head) = read_request(&mut sock).await else { continue };
                    if head.starts_with("GET ") {
                        let body = r#"{"state":"loaded"}"#;
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                        let _ = sock.shutdown().await;
                        continue;
                    }
                    let Some(resp) = iter.next() else { break };
                    hits_bg.fetch_add(1, Ordering::SeqCst);
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.shutdown().await;
                }
            });
            (base, hits)
        }
        let client = reqwest::Client::builder().no_proxy().build().unwrap();

        let ok_sse = concat!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n",
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n"
        );
        let retry_503 = |stage: &str, retryable: bool, retry_after: u64| {
            let body = json!({
                "error": {
                    "code": "memory_pressure",
                    "message": "waiting for memory",
                    "retryable": retryable,
                    "retry_after_seconds": retry_after,
                    "stage": stage
                }
            })
            .to_string();
            format!(
                "HTTP/1.1 503 Service Unavailable\r\ncontent-type: application/json\r\nretry-after: {retry_after}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            )
        };
        let req = || ModelRequest {
            selection: Some(ModelSelection {
                model: "m1".into(),
                effort: Effort::Auto,
            }),
            messages: vec![Message::User { text: "hi".into(), steered: false, images: Vec::new() }],
            tools: Vec::new(),
            cache_key: None,
            disable_tool_calls: false,
            max_tokens: None,
            disable_reasoning: false,
            ephemeral_store: false,
        };

        // 1. Transient retryable 503 retries twice and succeeds on attempt 3 with Queued progress.
        let (base, hits) = serve_sequence(vec![
            retry_503("lane_growth", true, 2),
            retry_503("lane_growth", true, 2),
            ok_sse.to_owned(),
        ]).await;
        let model = AdapterModel::new(
            ChatProtocol::OpenaiResponses, base, vec!["m1".into()], Secret::new(String::new()), client.clone(),
        ).unwrap();
        let stages = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stages_cb = stages.clone();
        let turn = model.run(req(), &move |delta| {
            if let Delta::Progress(p) = delta {
                stages_cb.lock().unwrap().push(p);
            }
        }).await.unwrap();
        assert_eq!(turn.text, "ok");
        assert_eq!(hits.load(Ordering::SeqCst), 3);
        let queued: Vec<_> = stages.lock().unwrap().iter().filter(|p| p.stage == RunProgressStage::Queued).cloned().collect();
        assert_eq!(queued.len(), 2);
        assert_eq!(queued[0].detail.as_deref(), Some("Waiting for memory"));

        // 2. Non-retryable 503 fails immediately with 0 retries.
        let (base, hits) = serve_sequence(vec![retry_503("l3_exhausted", false, 2), ok_sse.to_owned()]).await;
        let model = AdapterModel::new(
            ChatProtocol::OpenaiResponses, base, vec!["m1".into()], Secret::new(String::new()), client.clone(),
        ).unwrap();
        let err = model.run(req(), &|_| {}).await.unwrap_err();
        assert!(err.message.contains("HTTP 503"), "{err:?}");
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        // 3. queue_wait stage retries at most once (2 total attempts).
        let (base, hits) = serve_sequence(vec![
            retry_503("queue_wait", true, 1),
            retry_503("queue_wait", true, 1),
            ok_sse.to_owned(),
        ]).await;
        let model = AdapterModel::new(
            ChatProtocol::OpenaiResponses, base, vec!["m1".into()], Secret::new(String::new()), client.clone(),
        ).unwrap();
        assert!(model.run(req(), &|_| {}).await.is_err());
        assert_eq!(hits.load(Ordering::SeqCst), 2);

        // 4. Dropping the future during retry backoff aborts immediately without a second request.
        let (base, hits) = serve_sequence(vec![retry_503("lane_growth", true, 5), ok_sse.to_owned()]).await;
        let model = AdapterModel::new(
            ChatProtocol::OpenaiResponses, base, vec!["m1".into()], Secret::new(String::new()), client.clone(),
        ).unwrap();
        let queued_hit = Arc::new(tokio::sync::Notify::new());
        let queued_cb = queued_hit.clone();
        let on_delta = move |delta| {
            if matches!(delta, Delta::Progress(Progress { stage: RunProgressStage::Queued, .. })) {
                queued_cb.notify_one();
            }
        };
        tokio::select! {
            biased;
            _ = queued_hit.notified() => {}
            _ = model.run(req(), &on_delta) => panic!("retry wait should have been cancelled before completing"),
        }
        assert_eq!(hits.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn four_parallel_tool_calls_stream_deltas_and_late_name_backfill() {
        let mut decoder = SseFrameDecoder::default();
        let mut parser = IncrementalStreamParser::new(&ChatProtocol::OpenaiChatCompletions);
        let mut collector = Collector::new(ModelTurn::default(), false);
        let deltas = std::sync::Mutex::new(Vec::new());
        let sink = |delta: Delta| {
            if let Delta::ToolCall(tc) = delta {
                deltas.lock().unwrap().push(tc);
            }
        };
        let chunks = [
            json!({"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[
                {"index":0,"id":"call-0","type":"function","function":{"name":"","arguments":"{\"path\":\"src/a"}},
                {"index":1,"id":"call-1","type":"function","function":{"name":"search","arguments":"{\"pattern\":\"foo\""}}
            ]},"finish_reason":null}]}),
            json!({"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[
                {"index":0,"function":{"name":"read","arguments":".rs\"}"}},
                {"index":1,"function":{"arguments":",\"path\":\"crates\"}"}},
                {"index":2,"id":"call-2","type":"function","function":{"name":"bash","arguments":"{\"command\":\"cargo test\"}"}},
                {"index":3,"id":"call-3","type":"function","function":{"name":"start_member","arguments":"{\"name\":\"worker\"}"}}
            ]},"finish_reason":null}]}),
            json!({"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}),
        ];
        let mut sse = String::new();
        for c in chunks {
            sse.push_str(&format!("data: {c}\n\n"));
        }
        sse.push_str("data: [DONE]\n\n");
        for frame in decoder.push_chunk(&sse).into_iter().chain(decoder.finish()) {
            collector.apply(parser.push_frame(frame).unwrap(), &sink).unwrap();
        }
        collector.apply(parser.finish(), &sink).unwrap();
        let turn = collector.finish();
        assert_eq!(turn.tool_calls.len(), 4);
        assert_eq!(turn.tool_calls[0].name, "read");
        assert_eq!(turn.tool_calls[0].args, json!({"path": "src/a.rs"}));
        assert_eq!(turn.tool_calls[1].name, "search");
        assert_eq!(turn.tool_calls[2].name, "bash");
        assert_eq!(turn.tool_calls[3].name, "start_member");

        let seen = deltas.lock().unwrap();
        let mut ids: Vec<_> = seen.iter().map(|d| d.call_id.as_str()).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids, vec!["call-0", "call-1", "call-2", "call-3"]);
        assert!(seen.iter().any(|d| d.call_id == "call-0" && d.name.as_deref() == Some("read")));
        assert!(seen.iter().filter(|d| d.completed_args.is_some()).count() >= 4);
    }
}
