//! Model backend on `llm_adapter`'s IO-free codec and an async HTTP client.
//!
//! `llm_adapter` builds the request and parses the stream. This module only moves bytes, so a
//! cancelled run drops the response future and the connection closes at once.

use std::collections::BTreeMap;

use llm_adapter::backend::{
    BackendConfig, ChatProtocol, HttpBody, IncrementalStreamParser, SensitiveString,
    build_http_request,
};
use llm_adapter::core::{
    CoreContent, CoreMessage, CorePromptCache, CoreRequest, CoreRole, CoreToolDefinition,
    CoreUsage, ReasoningOrigin, StreamEvent,
};
use llm_adapter::stream::SseFrameDecoder;
use llm_adapter::target::EgressPolicy;
use serde_json::{Value, json};

use crate::ext::BoxFuture;
use crate::kernel::Secret;
use crate::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq, Usage,
};

/// One configured chat endpoint, such as a local `vesperforge-serve` or a remote API.
pub struct AdapterModel {
    pub protocol: ChatProtocol,
    pub base_url: String,
    pub model: String,
    pub api_key: Secret,
    pub client: reqwest::Client,
}

impl AdapterModel {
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

    fn core_request(&self, req: &ModelRequest) -> CoreRequest {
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
        let prompt_cache = CorePromptCache {
            key: req.cache_key.clone(),
            breakpoints: messages.len().checked_sub(1).into_iter().collect(),
        };
        CoreRequest {
            model: self.model.clone(),
            messages,
            stream: true,
            max_tokens: None,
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
            tool_choice: None,
            include: None,
            reasoning: None,
            response_schema: None,
            prompt_cache: Some(prompt_cache),
        }
    }

    async fn run(
        &self,
        req: ModelRequest,
        sink: &(dyn Fn(Delta) + Send + Sync),
    ) -> Result<ModelTurn, ModelError> {
        let config = BackendConfig {
            base_url: self.base_url.clone(),
            auth_token: SensitiveString::new(self.api_key.expose().to_owned()),
            request_layer: None,
            headers: BTreeMap::new(),
            no_streaming: false,
            timeout_ms: None,
            egress_policy: EgressPolicy::AllowPrivate,
        };
        let http = build_http_request(&config, &self.protocol, &self.core_request(&req), true)
            .map_err(|e| ModelError {
                kind: "config".to_owned(),
                message: e.to_string(),
            })?;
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
        let mut response = builder.send().await.map_err(net)?;
        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            let kind = match status.as_u16() {
                401 | 403 => "auth",
                429 => "rate_limit",
                _ => "model",
            };
            return Err(ModelError {
                kind: kind.to_owned(),
                message: format!("HTTP {status}: {text}"),
            });
        }
        let mut collector = Collector::new(ModelTurn {
            provider: self.base_url.clone(),
            protocol: self.protocol_name().to_owned(),
            model: self.model.clone(),
            ..ModelTurn::default()
        });
        let mut decoder = SseFrameDecoder::default();
        let mut parser = IncrementalStreamParser::new(&self.protocol);
        let mut pending: Vec<u8> = Vec::new();
        let parse_err = |e: llm_adapter::stream::StreamParseError| ModelError {
            kind: "model".to_owned(),
            message: e.to_string(),
        };
        while let Some(chunk) = response.chunk().await.map_err(net)? {
            pending.extend_from_slice(&chunk);
            for frame in decoder.push_chunk(&decode_utf8(&mut pending, false)) {
                collector.apply(parser.push_frame(frame).map_err(parse_err)?, sink)?;
            }
        }
        let mut frames = decoder.push_chunk(&decode_utf8(&mut pending, true));
        frames.extend(decoder.finish());
        for frame in frames {
            collector.apply(parser.push_frame(frame).map_err(parse_err)?, sink)?;
        }
        collector.apply(parser.finish(), sink)?;
        Ok(collector.finish())
    }
}

fn net(err: reqwest::Error) -> ModelError {
    ModelError {
        kind: "network".to_owned(),
        message: err.to_string(),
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
    content: Vec<CoreContent>,
    /// Byte offset in `turn.reasoning` where the reasoning not yet closed by a signature starts.
    open: usize,
    signed: bool,
}

impl Collector {
    fn new(turn: ModelTurn) -> Self {
        Self {
            turn,
            content: Vec::new(),
            open: 0,
            signed: false,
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

    fn apply(
        &mut self,
        events: Vec<StreamEvent>,
        sink: &(dyn Fn(Delta) + Send + Sync),
    ) -> Result<(), ModelError> {
        for event in events {
            match event {
                StreamEvent::MessageStart { id, .. } => {
                    if id.is_some() {
                        self.turn.response_id = id;
                    }
                }
                StreamEvent::TextDelta { text } | StreamEvent::RefusalDelta { text } => {
                    self.flush_reasoning();
                    match self.content.last_mut() {
                        Some(CoreContent::Text { text: last }) => last.push_str(&text),
                        _ => self.content.push(CoreContent::Text { text: text.clone() }),
                    }
                    self.turn.text.push_str(&text);
                    sink(Delta::Text(text));
                }
                StreamEvent::ReasoningDelta { text } => {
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
                    let text = if origin == Some(ReasoningOrigin::GeminiPartSignature) {
                        String::new()
                    } else {
                        let text = self.open_reasoning();
                        self.open = self.turn.reasoning.len();
                        text
                    };
                    self.content.push(CoreContent::Reasoning {
                        text,
                        signature: Some(signature),
                        id,
                        redacted,
                        origin,
                    });
                    self.signed = true;
                }
                StreamEvent::ToolCall {
                    call_id,
                    name,
                    arguments,
                    thought,
                } => {
                    self.flush_reasoning();
                    self.content.push(CoreContent::ToolCall {
                        call_id: call_id.clone(),
                        name: name.clone(),
                        arguments: arguments.clone(),
                        thought: thought.clone(),
                    });
                    self.turn.tool_calls.push(ToolCallReq {
                        call_id,
                        name,
                        args: arguments,
                        thought,
                    });
                }
                StreamEvent::Usage { usage }
                | StreamEvent::Done {
                    usage: Some(usage), ..
                } => merge_usage(&mut self.turn.usage, &usage),
                StreamEvent::Error { message, code } => {
                    return Err(ModelError {
                        kind: code.unwrap_or_else(|| "model".to_owned()),
                        message,
                    });
                }
                StreamEvent::Done { usage: None, .. }
                | StreamEvent::ToolCallDelta { .. }
                | StreamEvent::ToolResult { .. }
                | StreamEvent::Citation { .. } => {}
            }
        }
        Ok(())
    }

    fn finish(mut self) -> ModelTurn {
        self.flush_reasoning();
        if self.signed {
            self.turn.opaque = serde_json::to_vec(&self.content).ok();
        }
        self.turn
    }
}

/// Merges one usage report. A later report that omits a count keeps the earlier value.
/// `CoreUsage::prompt_tokens` counts cached tokens, `Usage::input` does not, so the cache
/// counts merged so far come off the prompt.
fn merge_usage(into: &mut Usage, usage: &CoreUsage) {
    if let Some(cached) = usage.cached_tokens {
        into.cache_read = Some(u64::from(cached));
    }
    if let Some(written) = usage.cache_write_tokens {
        into.cache_write = Some(u64::from(written));
    }
    if let Some(reasoning) = usage.reasoning_tokens {
        into.reasoning = Some(u64::from(reasoning));
    }
    if usage.prompt_tokens > 0 {
        let cached = into.cache_read.unwrap_or(0);
        let written = into.cache_write.unwrap_or(0);
        into.input = Some(
            u64::from(usage.prompt_tokens)
                .saturating_sub(cached)
                .saturating_sub(written),
        );
    }
    if usage.completion_tokens > 0 {
        into.output = Some(u64::from(usage.completion_tokens));
    }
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

    fn configured_model(&self) -> Option<&str> {
        Some(&self.model)
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(self.run(req, sink))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::model::ImagePart;
    use serde_json::json;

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
            signature: sig.to_owned(),
            id: None,
            redacted: false,
            origin,
        }
    }

    #[test]
    fn collector_keeps_every_signed_block_thought_and_merged_usage() {
        let mut collector = Collector::new(ModelTurn::default());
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

        let model = AdapterModel {
            protocol: ChatProtocol::GeminiGenerateContent,
            base_url: "http://127.0.0.1:1".to_owned(),
            model: "m".to_owned(),
            api_key: Secret::new(String::new()),
            client: reqwest::Client::new(),
        };
        let assistant = |opaque: Option<Vec<u8>>| ModelRequest {
            messages: vec![Message::Assistant {
                reasoning: turn.reasoning.clone(),
                opaque,
                text: turn.text.clone(),
                tool_calls: turn.tool_calls.clone(),
            }],
            tools: Vec::new(),
            cache_key: None,
        };
        let replayed = model.core_request(&assistant(turn.opaque.clone()));
        assert_eq!(replayed.messages[0].content, expected);
        let rebuilt = model.core_request(&assistant(None));
        assert_eq!(rebuilt.messages[0].content.last(), Some(&call));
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
        let model = AdapterModel {
            protocol: ChatProtocol::AnthropicMessages,
            base_url: "http://127.0.0.1:1".to_owned(),
            model: "m".to_owned(),
            api_key: Secret::new(String::new()),
            client: reqwest::Client::new(),
        };
        let image = |mime: &str| ImagePart {
            mime: mime.to_owned(),
            data: std::sync::Arc::from(b"foo".as_slice()),
        };
        let core = model.core_request(&ModelRequest {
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
        });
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
}
