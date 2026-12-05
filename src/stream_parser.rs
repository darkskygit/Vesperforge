//! Token-ID state machine for streaming reasoning, content, and parallel tool calls.
//!
//! Boundaries come from dedicated control-token IDs only ([`ControlIds`]): an ordinary BPE
//! run that spells `<tool_call>` inside a code block stays text. Inside a Qwen call the
//! `<function=...>`/`<parameter=...>` framing is ordinary text and is parsed incrementally;
//! GLM frames keys and values with dedicated IDs. Every token may split anywhere, including
//! inside a UTF-8 code point: incomplete tails are held (at most three bytes) and emitted
//! with the token that completes them.
//!
//! Tool arguments stream as a JSON object whose deltas concatenate exactly to the final
//! `arguments_json` of [`SemanticEvent::ToolCallDone`]. String-typed parameters stream as
//! they arrive (JSON-escaped); other values are held until the value closes and are then
//! emitted as JSON. A call whose framing is cut off is never completed.
//!
//! The parser also records the generated token IDs per [`ReplaySeg`] so the next turn can
//! replay them verbatim ([`crate::dialect`]), and [`EventEmitter`] bounds the queue toward
//! the transport with event and byte credits plus one reserved terminal slot.

use std::collections::VecDeque;

use serde_json::Value;

use crate::dialect::{
    canonical_args_sha256, content_item_hash, end_item_hash, reasoning_item_hash, tool_call_item_hash,
    Dialect, DialectKind, ToolCallItem, ToolDef,
};
use crate::protocol::{EventCreditBudget, ReplaySeg, ReplaySegKind, SemanticEvent, StopReason};

/// UTF-8 accumulator: returns the longest complete prefix and keeps an incomplete tail.
/// Invalid sequences become U+FFFD, as a lossy whole-string decode would render them.
#[derive(Clone, Debug, Default)]
pub struct Utf8Pending {
    tail: Vec<u8>,
}

impl Utf8Pending {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.tail.extend_from_slice(bytes);
        let mut out = String::new();
        let mut start = 0;
        loop {
            match std::str::from_utf8(&self.tail[start..]) {
                Ok(text) => {
                    out.push_str(text);
                    start = self.tail.len();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.tail[start..start + valid]).expect("valid prefix"));
                    start += valid;
                    match e.error_len() {
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            start += bad;
                        }
                        None => break,
                    }
                }
            }
        }
        self.tail.drain(..start);
        debug_assert!(self.tail.len() <= 3);
        out
    }

    pub fn finish(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.tail).into_owned();
        self.tail.clear();
        out
    }

    pub fn is_empty(&self) -> bool {
        self.tail.is_empty()
    }
}

/// What the caller should do after a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Continue,
    /// `parallel_tool_calls=false` and the first call closed: stop generating this lane.
    StopAfterFirstCall,
}

#[derive(Clone, Debug)]
pub struct ParserConfig {
    pub dialect: Dialect,
    pub tools: Vec<ToolDef>,
    /// Generation prefix left the model inside an open think block.
    pub starts_in_reasoning: bool,
    /// Prompt-side IDs of that open think block (`<think>` and its framing) that belong to
    /// the reasoning segment, so the segment replays as a complete block.
    pub reasoning_prefix: Vec<u32>,
    pub parallel_tool_calls: bool,
    /// Tool-call control IDs only open calls when the request offered tools.
    pub tools_enabled: bool,
    /// Prefix of generated call IDs (`{prefix}_{n}`).
    pub call_id_prefix: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Reasoning,
    Content,
    Call,
    AfterCall,
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ValueKind {
    /// Streamed as a JSON string.
    String,
    /// Held, then emitted as JSON (falls back to a string when it is not JSON and the
    /// schema does not forbid strings).
    Held { string_allowed: bool },
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum CallStage {
    /// Qwen: expecting `<function=NAME>`; GLM: reading the name.
    Header,
    BetweenArgs,
    /// GLM: inside `<arg_key>`.
    Key,
    /// GLM: key closed, expecting `<arg_value>`.
    AwaitValue,
    Value { first: bool },
    AfterFunction,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QwenFraming {
    /// `<function=NAME>` or `function=NAME>`, parameters `<parameter=KEY>\nVALUE\n</parameter>`, closed by `</function>`.
    Function,
    /// `<invoke name="NAME">` (optionally inside `<function_calls>`), parameters `<parameter name="KEY">VALUE</parameter>`, closed by `</invoke>`.
    Invoke { wrapped: bool },
}

#[derive(Clone, Debug)]
struct CallState {
    stage: CallStage,
    framing: QwenFraming,
    utf8: Utf8Pending,
    buf: String,
    name: Option<String>,
    call_id: String,
    item_index: u32,
    added: bool,
    key: String,
    keys: Vec<String>,
    value_kind: ValueKind,
    value: String,
    arguments: String,
    broken: Option<String>,
}

const QWEN_VALUE_END: &str = "\n</parameter>";
const INVOKE_VALUE_END: &str = "</parameter>";

fn parse_attr_tag<'a>(trimmed: &'a str, tag: &str, attr: &str) -> Result<Option<(&'a str, &'a str)>, ()> {
    if trimmed.len() < tag.len() {
        return if tag.starts_with(trimmed) { Ok(None) } else { Err(()) };
    }
    if !trimmed.starts_with(tag) {
        return Err(());
    }
    let after_tag = &trimmed[tag.len()..];
    if after_tag.is_empty() {
        return Ok(None);
    }
    if !after_tag.starts_with(char::is_whitespace) {
        return Err(());
    }
    let rest = after_tag.trim_start();
    if rest.len() < attr.len() {
        return if attr.starts_with(rest) { Ok(None) } else { Err(()) };
    }
    if !rest.starts_with(attr) {
        return Err(());
    }
    let after_attr = rest[attr.len()..].trim_start();
    let Some(quote) = after_attr.chars().next() else { return Ok(None) };
    if quote != '"' && quote != '\'' {
        return Err(());
    }
    let body = &after_attr[quote.len_utf8()..];
    let Some(close_q) = body.find(quote) else { return Ok(None) };
    let val = &body[..close_q];
    let after_q = body[close_q + quote.len_utf8()..].trim_start();
    let Some(after_gt) = after_q.strip_prefix('>') else {
        return if after_q.is_empty() { Ok(None) } else { Err(()) };
    };
    Ok(Some((val, after_gt)))
}

#[derive(Clone, Debug)]
enum SegBuilder {
    Reasoning,
    Content,
    ToolCall,
}

/// Final summary of one generation.
#[derive(Clone, Debug, PartialEq)]
pub struct ParseOutcome {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ToolCallItem>,
    pub replay: Vec<ReplaySeg>,
    pub stop_reason: StopReason,
    /// Framing errors (an unfinished or malformed call is reported, never completed).
    pub errors: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct StreamParser {
    cfg: ParserConfig,
    mode: Mode,
    text_utf8: Utf8Pending,
    /// Visible whitespace held until it is known not to be leading or trailing.
    held_space: String,
    reasoning: String,
    content: String,
    next_item: u32,
    reasoning_item: Option<u32>,
    message_item: Option<u32>,
    call: Option<CallState>,
    calls: Vec<ToolCallItem>,
    errors: Vec<String>,
    segs: Vec<(SegBuilder, Vec<u32>, Option<ToolCallItem>)>,
    /// Whitespace IDs after a closed call; they go to whichever segment follows.
    loose: Vec<u32>,
    events: Vec<SemanticEvent>,
}

fn json_string(text: &str) -> String {
    Value::String(text.to_string()).to_string()
}

/// Body of a JSON string literal (escaped, without quotes).
fn json_escaped(text: &str) -> String {
    let quoted = json_string(text);
    quoted[1..quoted.len() - 1].to_string()
}

impl StreamParser {
    pub fn new(cfg: ParserConfig) -> Self {
        let mode = if cfg.starts_in_reasoning { Mode::Reasoning } else { Mode::Content };
        let mut parser = Self {
            mode,
            text_utf8: Utf8Pending::default(),
            held_space: String::new(),
            reasoning: String::new(),
            content: String::new(),
            next_item: 0,
            reasoning_item: None,
            message_item: None,
            call: None,
            calls: Vec::new(),
            errors: Vec::new(),
            segs: Vec::new(),
            loose: Vec::new(),
            events: Vec::new(),
            cfg,
        };
        if mode == Mode::Reasoning {
            let prefix = parser.cfg.reasoning_prefix.clone();
            parser.segs.push((SegBuilder::Reasoning, prefix, None));
        }
        parser
    }

    /// Events produced so far (moved out).
    pub fn take_events(&mut self) -> Vec<SemanticEvent> {
        std::mem::take(&mut self.events)
    }

    pub fn tool_calls(&self) -> &[ToolCallItem] {
        &self.calls
    }

    /// Feed one generated token: its ID and its raw bytes (control tokens' bytes ignored).
    pub fn push(&mut self, id: u32, bytes: &[u8]) -> Step {
        if self.mode == Mode::Done {
            return Step::StopAfterFirstCall;
        }
        let ids = self.cfg.dialect.ids.clone();
        if id == ids.think_open && matches!(self.mode, Mode::Content | Mode::AfterCall)
            && self.content.is_empty() && self.calls.is_empty() && self.call.is_none()
        {
            self.flush_text();
            self.mode = Mode::Reasoning;
            self.open_seg(SegBuilder::Reasoning);
            self.record(id);
            return Step::Continue;
        }
        if id == ids.think_close && self.mode == Mode::Reasoning {
            self.flush_text();
            self.record(id);
            self.mode = Mode::Content;
            self.open_seg(SegBuilder::Content);
            return Step::Continue;
        }
        if id == ids.tool_open
            && self.cfg.tools_enabled
            && matches!(self.mode, Mode::Reasoning | Mode::Content | Mode::AfterCall)
        {
            self.flush_text();
            self.held_space.clear();
            self.open_seg(SegBuilder::ToolCall);
            self.record(id);
            let call_id = format!("{}_{}", self.cfg.call_id_prefix, self.calls.len());
            self.call = Some(CallState {
                stage: CallStage::Header,
                framing: QwenFraming::Function,
                utf8: Utf8Pending::default(),
                buf: String::new(),
                name: None,
                call_id,
                item_index: u32::MAX,
                added: false,
                key: String::new(),
                keys: Vec::new(),
                value_kind: ValueKind::String,
                value: String::new(),
                arguments: String::new(),
                broken: None,
            });
            self.mode = Mode::Call;
            return Step::Continue;
        }
        if self.mode == Mode::Call {
            self.record(id);
            if id == ids.tool_close {
                return self.close_call();
            }
            if self.cfg.dialect.kind == DialectKind::Glm53 {
                self.glm_control_or_text(id, bytes);
            } else if !ids.is_control(id) {
                let text = self.call.as_mut().expect("open call").utf8.push(bytes);
                self.qwen_text(&text);
            } else {
                self.break_call(format!("unexpected control token {id} inside a tool call"));
            }
            return Step::Continue;
        }
        // Ordinary token (or a control token that has no meaning here) in a text mode.
        let control = ids.is_control(id);
        if self.mode == Mode::AfterCall {
            let text = if control { String::new() } else { self.text_utf8.push(bytes) };
            if text.chars().all(char::is_whitespace) {
                self.loose.push(id);
                self.held_space.push_str(&text);
                return Step::Continue;
            }
            // Text after a call: a new content run.
            self.mode = Mode::Content;
            self.open_seg(SegBuilder::Content);
            self.record(id);
            self.emit_visible(&text);
            return Step::Continue;
        }
        self.record(id);
        if control {
            return Step::Continue;
        }
        let text = self.text_utf8.push(bytes);
        match self.mode {
            Mode::Reasoning => self.emit_reasoning(&text),
            Mode::Content => self.emit_visible(&text),
            _ => {}
        }
        Step::Continue
    }

    /// End the generation. `stop_token` is the terminating ID when one ended it (it becomes
    /// the `End` segment); `reason` is the caller's view of why generation stopped.
    pub fn finish(&mut self, stop_token: Option<u32>, reason: StopReason) -> ParseOutcome {
        self.flush_text();
        self.held_space.clear();
        if let Some(call) = self.call.take() {
            self.errors.push(format!(
                "tool call {} ended before </tool_call>{}",
                call.call_id,
                call.broken.map(|b| format!(" ({b})")).unwrap_or_default()
            ));
        }
        if !self.loose.is_empty() {
            let loose = std::mem::take(&mut self.loose);
            if let Some((_, ids, _)) = self.segs.last_mut() {
                ids.extend(loose);
            }
        }
        self.mode = Mode::Done;
        let content_hash = content_item_hash(&self.content);
        let mut replay = Vec::with_capacity(self.segs.len() + 1);
        for (kind, ids, call) in std::mem::take(&mut self.segs) {
            if ids.is_empty() {
                continue;
            }
            let seg = match kind {
                SegBuilder::Reasoning => ReplaySeg {
                    kind: ReplaySegKind::Reasoning,
                    token_ids: ids,
                    item_hash: reasoning_item_hash(&self.reasoning),
                },
                SegBuilder::Content => ReplaySeg {
                    kind: ReplaySegKind::Content,
                    token_ids: ids,
                    item_hash: content_hash,
                },
                SegBuilder::ToolCall => {
                    // Only completed calls are replayable structure.
                    let Some(call) = call else { continue };
                    let digest = canonical_args_sha256(&call.arguments_json).expect("completed call JSON");
                    ReplaySeg {
                        kind: ReplaySegKind::ToolCall {
                            call_id: call.call_id.clone(),
                            name: call.name.clone(),
                            canonical_args_sha256: digest,
                        },
                        token_ids: ids,
                        item_hash: tool_call_item_hash(&call.name, &digest),
                    }
                }
            };
            replay.push(seg);
        }
        if let Some(stop) = stop_token {
            replay.push(ReplaySeg { kind: ReplaySegKind::End, token_ids: vec![stop], item_hash: end_item_hash() });
        }
        let stop_reason = match reason {
            StopReason::EndTurn | StopReason::StopSequence if !self.calls.is_empty() => StopReason::ToolCalls,
            other => other,
        };
        ParseOutcome {
            reasoning: self.reasoning.clone(),
            content: self.content.clone(),
            tool_calls: self.calls.clone(),
            replay,
            stop_reason,
            errors: self.errors.clone(),
        }
    }

    // -- segments ------------------------------------------------------------------------

    fn open_seg(&mut self, kind: SegBuilder) {
        let loose = std::mem::take(&mut self.loose);
        self.segs.push((kind, loose, None));
    }

    fn record(&mut self, id: u32) {
        if self.segs.is_empty() {
            self.open_seg(match self.mode {
                Mode::Reasoning => SegBuilder::Reasoning,
                _ => SegBuilder::Content,
            });
        }
        self.segs.last_mut().expect("segment").1.push(id);
    }

    // -- text ----------------------------------------------------------------------------

    fn flush_text(&mut self) {
        let tail = self.text_utf8.finish();
        if tail.is_empty() {
            return;
        }
        match self.mode {
            Mode::Reasoning => self.emit_reasoning(&tail),
            Mode::Content => self.emit_visible(&tail),
            _ => {}
        }
    }

    fn emit_reasoning(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        // Leading newlines of the block are framing (Qwen3.8 `<think>\n`).
        let text = if self.reasoning.is_empty() { text.trim_start_matches('\n') } else { text };
        if text.is_empty() {
            return;
        }
        let mut pending = std::mem::take(&mut self.held_space);
        pending.push_str(text);
        let body = pending.trim_end_matches(char::is_whitespace);
        let held = pending[body.len()..].to_string();
        if !body.is_empty() {
            let index = *self.reasoning_item.get_or_insert_with(|| {
                self.next_item += 1;
                self.next_item - 1
            });
            self.reasoning.push_str(body);
            self.events.push(SemanticEvent::ReasoningDelta { item_index: index, text: body.to_string() });
        }
        self.held_space = held;
    }

    fn emit_visible(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let mut pending = std::mem::take(&mut self.held_space);
        pending.push_str(text);
        let start = if self.content.is_empty() { pending.trim_start_matches(char::is_whitespace) } else { &pending };
        let body = start.trim_end_matches(char::is_whitespace);
        let held = start[body.len()..].to_string();
        if !body.is_empty() {
            let index = *self.message_item.get_or_insert_with(|| {
                self.next_item += 1;
                self.next_item - 1
            });
            self.content.push_str(body);
            self.events.push(SemanticEvent::OutputTextDelta { item_index: index, text: body.to_string() });
        }
        self.held_space = if self.content.is_empty() { String::new() } else { held };
    }

    // -- calls ---------------------------------------------------------------------------

    fn break_call(&mut self, why: String) {
        if let Some(call) = self.call.as_mut() {
            call.broken.get_or_insert(why);
        }
    }

    fn add_call(&mut self, name: String) {
        let known = self.cfg.tools.is_empty() || self.cfg.tools.iter().any(|tool| tool.name == name);
        if name.is_empty() || !known {
            self.break_call(format!("unknown tool `{name}`"));
            return;
        }
        let index = self.next_item;
        self.next_item += 1;
        let call = self.call.as_mut().expect("open call");
        call.name = Some(name.clone());
        call.item_index = index;
        call.added = true;
        self.events.push(SemanticEvent::ToolCallAdded { item_index: index, call_id: call.call_id.clone(), name });
    }

    fn args_delta(&mut self, delta: String) {
        if delta.is_empty() {
            return;
        }
        let call = self.call.as_mut().expect("open call");
        call.arguments.push_str(&delta);
        self.events.push(SemanticEvent::ToolCallArgsDelta {
            item_index: call.item_index,
            call_id: call.call_id.clone(),
            delta,
        });
    }

    fn value_kind(&self, key: &str) -> ValueKind {
        let call = self.call.as_ref().expect("open call");
        let schema = call.name.as_deref().and_then(|name| {
            self.cfg.tools.iter().find(|tool| tool.name == name)?.parameter_schema(key)
        });
        let types: Vec<&str> = match schema.and_then(|s| s.get("type")) {
            Some(Value::String(t)) => vec![t.as_str()],
            Some(Value::Array(list)) => list.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        };
        let is_enum_of_strings = schema
            .and_then(|s| s.get("enum"))
            .and_then(Value::as_array)
            .is_some_and(|items| !items.is_empty() && items.iter().all(Value::is_string));
        if types == ["string"] || (types.is_empty() && is_enum_of_strings) {
            ValueKind::String
        } else {
            ValueKind::Held { string_allowed: types.is_empty() || types.contains(&"string") }
        }
    }

    fn open_value(&mut self, key: String) {
        let duplicate = self.call.as_ref().expect("open call").keys.contains(&key);
        if duplicate {
            self.break_call(format!("duplicate argument `{key}`"));
            return;
        }
        let kind = self.value_kind(&key);
        let first = self.call.as_ref().expect("open call").keys.is_empty();
        let mut delta = String::from(if first { "{" } else { "," });
        delta.push_str(&json_string(&key));
        delta.push(':');
        if kind == ValueKind::String {
            delta.push('"');
        }
        let call = self.call.as_mut().expect("open call");
        call.keys.push(key.clone());
        call.key = key;
        call.value_kind = kind;
        call.value.clear();
        call.stage = CallStage::Value { first: true };
        self.args_delta(delta);
    }

    /// Append value text. String values stream; held values accumulate.
    fn value_text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let call = self.call.as_mut().expect("open call");
        call.value.push_str(text);
        if call.value_kind == ValueKind::String {
            let delta = json_escaped(text);
            self.args_delta(delta);
        }
    }

    fn close_value(&mut self) {
        let call = self.call.as_mut().expect("open call");
        call.stage = CallStage::BetweenArgs;
        let delta = match call.value_kind {
            ValueKind::String => "\"".to_string(),
            ValueKind::Held { string_allowed } => match serde_json::from_str::<Value>(call.value.trim()) {
                Ok(value) if !(value.is_string() && !string_allowed) => value.to_string(),
                _ if string_allowed => json_string(&call.value),
                _ => {
                    let why = format!("argument `{}` is not valid JSON for its schema", call.key);
                    self.break_call(why);
                    return;
                }
            },
        };
        self.args_delta(delta);
    }

    fn qwen_text(&mut self, text: &str) {
        {
            let call = self.call.as_mut().expect("open call");
            if call.broken.is_some() {
                return;
            }
            call.buf.push_str(text);
        }
        loop {
            let call = self.call.as_mut().expect("open call");
            if call.broken.is_some() {
                return;
            }
            match call.stage.clone() {
                CallStage::Header => {
                    let trimmed = call.buf.trim_start();
                    if trimmed.is_empty() {
                        return;
                    }
                    const OPEN: &str = "<function=";
                    const BARE: &str = "function=";
                    const CALLS: &str = "<function_calls>";
                    if let Some(prefix) = [OPEN, BARE].into_iter().find(|p| trimmed.starts_with(*p)) {
                        let Some(end) = trimmed.find('>') else { return };
                        let name = trimmed[prefix.len()..end].trim().to_string();
                        let rest = trimmed[end + 1..].to_string();
                        call.buf = rest;
                        call.framing = QwenFraming::Function;
                        call.stage = CallStage::BetweenArgs;
                        self.add_call(name);
                    } else if OPEN.starts_with(trimmed) || BARE.starts_with(trimmed) {
                        return;
                    } else if let Some(inner_raw) = trimmed.strip_prefix(CALLS) {
                        let inner = inner_raw.trim_start();
                        if inner.is_empty() {
                            return;
                        }
                        match parse_attr_tag(inner, "<invoke", "name=") {
                            Ok(Some((name, rest))) => {
                                let name = name.trim().to_string();
                                let rest = rest.to_string();
                                call.buf = rest;
                                call.framing = QwenFraming::Invoke { wrapped: true };
                                call.stage = CallStage::BetweenArgs;
                                self.add_call(name);
                            }
                            Ok(None) => return,
                            Err(()) => {
                                self.break_call("malformed call header".into());
                                return;
                            }
                        }
                    } else if CALLS.starts_with(trimmed) {
                        return;
                    } else {
                        match parse_attr_tag(trimmed, "<invoke", "name=") {
                            Ok(Some((name, rest))) => {
                                let name = name.trim().to_string();
                                let rest = rest.to_string();
                                call.buf = rest;
                                call.framing = QwenFraming::Invoke { wrapped: false };
                                call.stage = CallStage::BetweenArgs;
                                self.add_call(name);
                            }
                            Ok(None) => return,
                            Err(()) => {
                                self.break_call("malformed call header".into());
                                return;
                            }
                        }
                    }
                }
                CallStage::BetweenArgs => {
                    let trimmed = call.buf.trim_start().to_string();
                    if trimmed.is_empty() {
                        call.buf.clear();
                        return;
                    }
                    let framing = call.framing;
                    const PARAM: &str = "<parameter=";
                    let end_tag = match framing {
                        QwenFraming::Function => "</function>",
                        QwenFraming::Invoke { .. } => "</invoke>",
                    };
                    if trimmed.starts_with(PARAM) {
                        let Some(end) = trimmed.find('>') else { return };
                        let key = trimmed[PARAM.len()..end].trim().to_string();
                        call.buf = trimmed[end + 1..].to_string();
                        self.open_value(key);
                    } else if matches!(framing, QwenFraming::Invoke { .. })
                        && (trimmed.starts_with("<parameter") || "<parameter".starts_with(trimmed.as_str()))
                        && !trimmed.starts_with(PARAM)
                    {
                        match parse_attr_tag(&trimmed, "<parameter", "name=") {
                            Ok(Some((key, rest))) => {
                                let key = key.trim().to_string();
                                call.buf = rest.to_string();
                                self.open_value(key);
                            }
                            Ok(None) => {
                                call.buf = trimmed;
                                return;
                            }
                            Err(()) => {
                                self.break_call("malformed call body".into());
                                return;
                            }
                        }
                    } else if trimmed.starts_with(end_tag) {
                        call.buf = trimmed[end_tag.len()..].to_string();
                        call.stage = CallStage::AfterFunction;
                    } else if PARAM.starts_with(trimmed.as_str()) || end_tag.starts_with(trimmed.as_str()) {
                        call.buf = trimmed;
                        return;
                    } else {
                        self.break_call("malformed call body".into());
                        return;
                    }
                }
                CallStage::Value { first } => {
                    let framing = call.framing;
                    let terminator = match framing {
                        QwenFraming::Function => QWEN_VALUE_END,
                        QwenFraming::Invoke { .. } => INVOKE_VALUE_END,
                    };
                    let mut buf = std::mem::take(&mut call.buf);
                    if first {
                        if buf.is_empty() {
                            return;
                        }
                        if matches!(framing, QwenFraming::Function) {
                            // The template frames every value as "\n{value}\n".
                            if let Some(stripped) = buf.strip_prefix('\n') {
                                buf = stripped.to_string();
                            }
                        }
                        call.stage = CallStage::Value { first: false };
                    }
                    if let Some(end) = buf.find(terminator) {
                        let value = buf[..end].to_string();
                        let rest = buf[end + terminator.len()..].to_string();
                        self.value_text(&value);
                        self.close_value();
                        self.call.as_mut().expect("open call").buf = rest;
                        continue;
                    }
                    // Hold back any suffix that could start the terminator.
                    let mut keep = 0;
                    for len in (1..terminator.len()).rev() {
                        if buf.len() >= len && buf.is_char_boundary(buf.len() - len)
                            && terminator.starts_with(&buf[buf.len() - len..])
                        {
                            keep = len;
                            break;
                        }
                    }
                    let emit = buf[..buf.len() - keep].to_string();
                    let held = buf[buf.len() - keep..].to_string();
                    self.value_text(&emit);
                    self.call.as_mut().expect("open call").buf = held;
                    return;
                }
                CallStage::AfterFunction => {
                    let trimmed = call.buf.trim();
                    if matches!(call.framing, QwenFraming::Invoke { wrapped: true }) {
                        const CLOSE_CALLS: &str = "</function_calls>";
                        if trimmed.is_empty() || CLOSE_CALLS.starts_with(trimmed) {
                            if trimmed == CLOSE_CALLS {
                                call.buf.clear();
                            }
                            return;
                        }
                        if let Some(rest) = trimmed.strip_prefix(CLOSE_CALLS)
                            && rest.trim().is_empty()
                        {
                            call.buf.clear();
                            return;
                        }
                    }
                    let stray = !trimmed.is_empty();
                    call.buf.clear();
                    if stray {
                        self.break_call("text after </function>".into());
                    }
                    return;
                }
                CallStage::Key | CallStage::AwaitValue => unreachable!("GLM stages"),
            }
        }
    }

    fn glm_control_or_text(&mut self, id: u32, bytes: &[u8]) {
        let ids = self.cfg.dialect.ids.clone();
        let stage = {
            let call = self.call.as_mut().expect("open call");
            if call.broken.is_some() {
                return;
            }
            call.stage.clone()
        };
        let take_text = |parser: &mut Self| {
            let call = parser.call.as_mut().expect("open call");
            let tail = call.utf8.finish();
            call.buf.push_str(&tail);
            std::mem::take(&mut call.buf)
        };
        if Some(id) == ids.arg_key_open {
            match stage {
                CallStage::Header => {
                    let name = take_text(self).trim().to_string();
                    self.add_call(name);
                }
                CallStage::BetweenArgs => {
                    if !take_text(self).trim().is_empty() {
                        self.break_call("text between arguments".into());
                    }
                }
                _ => {
                    self.break_call("unexpected <arg_key>".into());
                    return;
                }
            }
            if let Some(call) = self.call.as_mut().filter(|call| call.broken.is_none()) {
                call.stage = CallStage::Key;
            }
        } else if Some(id) == ids.arg_key_close {
            if stage != CallStage::Key {
                self.break_call("unexpected </arg_key>".into());
                return;
            }
            let key = take_text(self).trim().to_string();
            let call = self.call.as_mut().expect("open call");
            call.key = key;
            call.stage = CallStage::AwaitValue;
        } else if Some(id) == ids.arg_value_open {
            if stage != CallStage::AwaitValue || !take_text(self).trim().is_empty() {
                self.break_call("unexpected <arg_value>".into());
                return;
            }
            let key = self.call.as_ref().expect("open call").key.clone();
            self.open_value(key);
        } else if Some(id) == ids.arg_value_close {
            if !matches!(stage, CallStage::Value { .. }) {
                self.break_call("unexpected </arg_value>".into());
                return;
            }
            let text = take_text(self);
            self.value_text(&text);
            self.close_value();
        } else if ids.is_control(id) {
            self.break_call(format!("unexpected control token {id} inside a tool call"));
        } else {
            let call = self.call.as_mut().expect("open call");
            let text = call.utf8.push(bytes);
            match stage {
                CallStage::Value { .. } => self.value_text(&text),
                _ => call.buf.push_str(&text),
            }
        }
    }

    fn close_call(&mut self) -> Step {
        let ids = self.cfg.dialect.ids.clone();
        let _ = ids;
        // GLM: a call without arguments closes straight from the name.
        if self.cfg.dialect.kind == DialectKind::Glm53 {
            let header = self.call.as_ref().is_some_and(|c| c.stage == CallStage::Header && c.broken.is_none());
            if header {
                let call = self.call.as_mut().expect("open call");
                let tail = call.utf8.finish();
                call.buf.push_str(&tail);
                let name = std::mem::take(&mut call.buf).trim().to_string();
                self.add_call(name);
                if let Some(call) = self.call.as_mut() {
                    call.stage = CallStage::BetweenArgs;
                }
            } else if let Some(call) = self.call.as_mut()
                && call.stage == CallStage::BetweenArgs
            {
                let tail = call.utf8.finish();
                call.buf.push_str(&tail);
                if !std::mem::take(&mut call.buf).trim().is_empty() {
                    self.break_call("text before </tool_call>".into());
                }
            }
        } else if let Some(call) = self.call.as_mut() {
            let tail = call.utf8.finish();
            if !tail.is_empty() {
                self.qwen_text(&tail);
            }
        }
        let call = self.call.as_ref().expect("open call");
        let complete = call.broken.is_none()
            && call.added
            && match self.cfg.dialect.kind {
                DialectKind::Glm53 => call.stage == CallStage::BetweenArgs,
                _ => call.stage == CallStage::AfterFunction,
            };
        if !complete {
            let call = self.call.take().expect("open call");
            let why = call.broken.unwrap_or_else(|| "tool call closed before its framing finished".into());
            self.errors.push(format!("tool call {}: {why}", call.call_id));
            self.mode = Mode::AfterCall;
            return Step::Continue;
        }
        let closing = if call.keys.is_empty() { "{}" } else { "}" }.to_string();
        self.args_delta(closing);
        let call = self.call.take().expect("open call");
        let name = call.name.expect("added call has a name");
        debug_assert!(serde_json::from_str::<Value>(&call.arguments).is_ok_and(|v| v.is_object()));
        self.events.push(SemanticEvent::ToolCallDone {
            item_index: call.item_index,
            call_id: call.call_id.clone(),
            name: name.clone(),
            arguments_json: call.arguments.clone(),
        });
        let item = ToolCallItem { call_id: call.call_id, name, arguments_json: call.arguments };
        if let Some(last) = self.segs.last_mut() {
            last.2 = Some(item.clone());
        }
        self.calls.push(item);
        self.mode = Mode::AfterCall;
        if self.cfg.parallel_tool_calls {
            Step::Continue
        } else {
            self.mode = Mode::Done;
            Step::StopAfterFirstCall
        }
    }
}

/// Serialized size used for byte credits.
pub fn event_bytes(event: &SemanticEvent) -> usize {
    match event {
        SemanticEvent::ReasoningDelta { text, .. } | SemanticEvent::OutputTextDelta { text, .. } => text.len() + 32,
        SemanticEvent::ToolCallArgsDelta { delta, call_id, .. } => delta.len() + call_id.len() + 32,
        other => serde_json::to_vec(other).map_or(256, |bytes| bytes.len()),
    }
}

fn is_terminal(event: &SemanticEvent) -> bool {
    matches!(
        event,
        SemanticEvent::Completed { .. } | SemanticEvent::Interrupted { .. } | SemanticEvent::Failed { .. }
    )
}

/// Bounded single-producer queue with event and byte credits. One event slot is reserved
/// for the terminal event, so completion stays observable when the queue is full.
#[derive(Debug)]
pub struct EventEmitter {
    budget: EventCreditBudget,
    queue: VecDeque<(SemanticEvent, usize)>,
    bytes: usize,
    terminal_queued: bool,
}

impl EventEmitter {
    pub fn new(budget: EventCreditBudget) -> Self {
        assert!(budget.max_events >= 2, "an event budget needs a data slot and the terminal slot");
        Self { budget, queue: VecDeque::new(), bytes: 0, terminal_queued: false }
    }

    fn data_events(&self) -> usize {
        self.queue.len() - usize::from(self.terminal_queued)
    }

    /// Whether `events` more data events of `bytes` total would be admitted now. The
    /// scheduler pauses a lane (instead of blocking the tick) while this is false.
    pub fn has_room(&self, events: usize, bytes: usize) -> bool {
        self.queue.is_empty()
            || (self.data_events() + events < self.budget.max_events && self.bytes + bytes <= self.budget.max_bytes)
    }

    /// Queue a data event, or hand it back when credits are exhausted. A lone oversized
    /// event is admitted into an empty queue so progress never deadlocks.
    pub fn try_push(&mut self, event: SemanticEvent) -> Result<(), SemanticEvent> {
        if is_terminal(&event) {
            if self.terminal_queued {
                return Err(event);
            }
            let size = event_bytes(&event);
            self.terminal_queued = true;
            self.queue.push_back((event, size));
            return Ok(());
        }
        if self.terminal_queued {
            return Err(event);
        }
        let size = event_bytes(&event);
        if !self.has_room(1, size) {
            return Err(event);
        }
        self.bytes += size;
        self.queue.push_back((event, size));
        Ok(())
    }

    /// Consumer side: take the oldest event and return its credits.
    pub fn pop(&mut self) -> Option<SemanticEvent> {
        let (event, size) = self.queue.pop_front()?;
        if is_terminal(&event) {
            self.terminal_queued = false;
        } else {
            self.bytes -= size;
        }
        Some(event)
    }

    pub fn len(&self) -> usize {
        self.queue.len()
    }

    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    pub fn queued_bytes(&self) -> usize {
        self.bytes
    }
}
