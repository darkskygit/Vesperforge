//! Typed text rendering and token-ID streaming for the ERNIE 5.5 chat protocol.

use crate::{
    dialect::{HistoryItem, ToolDef, canonical_json, template_json},
    grammar::{Grammar, Vocabulary, byte_level_decode, resolve_schema_alias},
    stream_parser::Utf8Pending,
};
use serde_json::{Map, Value};
use std::{collections::HashSet, path::Path, sync::Arc};
use tokenizers::Tokenizer;

pub const PAD: u32 = 0;
pub const BOS: u32 = 1;
pub const MASK: u32 = 2;
pub const STOP_IDS: [u32; 2] = [MASK, Control::End as u32];

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Mask = MASK,
    Start = 7,
    End = 8,
    SystemOpen = 9,
    SystemClose = 10,
    GlobalOpen = 11,
    GlobalClose = 12,
    ToolsOpen = 13,
    ToolsClose = 14,
    OutputOpen = 15,
    OutputClose = 16,
    CallOpen = 17,
    CallClose = 18,
    ThinkOpen = 19,
    ThinkClose = 20,
}

impl Control {
    pub(crate) const ALL: [Self; 15] = [
        Self::Mask,
        Self::Start,
        Self::End,
        Self::SystemOpen,
        Self::SystemClose,
        Self::GlobalOpen,
        Self::GlobalClose,
        Self::ToolsOpen,
        Self::ToolsClose,
        Self::OutputOpen,
        Self::OutputClose,
        Self::CallOpen,
        Self::CallClose,
        Self::ThinkOpen,
        Self::ThinkClose,
    ];

    pub fn spelling(self) -> &'static str {
        match self {
            Self::Mask => "<|ERNIE_MASK|>",
            Self::Start => "<|ernie:im_start|>",
            Self::End => "<|ernie:im_end|>",
            Self::SystemOpen => "<ernie:system_setting>",
            Self::SystemClose => "</ernie:system_setting>",
            Self::GlobalOpen => "<ernie:global_setting>",
            Self::GlobalClose => "</ernie:global_setting>",
            Self::ToolsOpen => "<ernie:tool_list>",
            Self::ToolsClose => "</ernie:tool_list>",
            Self::OutputOpen => "<ernie:tool_output>",
            Self::OutputClose => "</ernie:tool_output>",
            Self::CallOpen => "<ernie:tool_call>",
            Self::CallClose => "</ernie:tool_call>",
            Self::ThinkOpen => "<ernie:think>",
            Self::ThinkClose => "</ernie:think>",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Segment {
    Control(Control),
    Text(String),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Thinking {
    Off,
    Low,
    Medium,
    #[default]
    High,
}

impl Thinking {
    fn effort(self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::Low => Some("low"),
            Self::Medium => Some("medium"),
            Self::High => Some("high"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FinalMessage {
    #[default]
    Generate,
    End,
    Continue,
}

#[derive(Default)]
pub struct RenderOptions<'a> {
    pub thinking: Thinking,
    pub final_message: FinalMessage,
    pub tools: &'a [Value],
    pub parallel_tool_calls: Option<bool>,
    pub system_settings: Option<&'a str>,
    pub agent_storage: Option<&'a str>,
    pub examples: &'a [Vec<HistoryItem>],
}

#[derive(Debug)]
pub struct RenderedChat {
    pub segments: Vec<Segment>,
    /// Think controls already in the prompt. The role header belongs to the history.
    pub generation_prefix: Vec<Control>,
}

impl RenderedChat {
    pub fn text(&self) -> String {
        self.segments
            .iter()
            .map(|segment| match segment {
                Segment::Control(control) => control.spelling(),
                Segment::Text(text) => text,
            })
            .collect()
    }
    pub(crate) fn encode_with(&self, mut encode_text: impl FnMut(&str) -> Result<Vec<u32>, String>) -> Result<Vec<u32>, String> {
        let mut ids = Vec::new();
        for run in self
            .segments
            .chunk_by(|left, right| matches!((left, right), (Segment::Text(_), Segment::Text(_))))
        {
            match run {
                [Segment::Control(control)] => ids.push(*control as u32),
                [Segment::Text(text)] => ids.extend(encode_text(text)?),
                text_run => {
                    let text: String = text_run
                        .iter()
                        .map(|segment| match segment {
                            Segment::Text(text) => text.as_str(),
                            Segment::Control(_) => unreachable!("control tokens split text runs"),
                        })
                        .collect();
                    ids.extend(encode_text(&text)?);
                }
            }
        }
        Ok(ids)
    }
}

struct Renderer(Vec<Segment>);

impl Renderer {
    fn text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        match self.0.last_mut() {
            Some(Segment::Text(existing)) => existing.push_str(text),
            _ => self.0.push(Segment::Text(text.into())),
        }
    }

    fn control(&mut self, control: Control) {
        self.0.push(Segment::Control(control));
    }

    fn role(&mut self, role: &str) {
        self.control(Control::Start);
        self.text(role);
        self.text("\n");
    }

    fn trim_trailing_newlines(&mut self) {
        if let Some(Segment::Text(text)) = self.0.last_mut() {
            text.truncate(text.trim_end_matches('\n').len());
            if text.is_empty() {
                self.0.pop();
            }
        }
    }

    fn messages(
        &mut self,
        messages: &[HistoryItem],
        thinking: Thinking,
        skip_system: bool,
        continuation: bool,
    ) -> Result<(), String> {
        let mut tool_role = false;
        for (index, message) in messages.iter().enumerate().skip(usize::from(skip_system)) {
            let continuing = continuation && index + 1 == messages.len();
            let tool = matches!(
                message,
                HistoryItem::ToolResult { .. } | HistoryItem::ToolError { .. }
            );
            if tool_role && !tool {
                self.control(Control::End);
                self.text("\n");
                tool_role = false;
            }
            match message {
                HistoryItem::System(text) | HistoryItem::User(text) => {
                    let role = if matches!(message, HistoryItem::System(_)) {
                        "system"
                    } else {
                        "user"
                    };
                    self.role(role);
                    self.text(text);
                }
                HistoryItem::UserParts(_) | HistoryItem::ToolResultParts { .. } => {
                    return Err("Multimodal content parts are unsupported on ERNIE 5.5".into());
                }
                HistoryItem::ToolResult { output, .. } | HistoryItem::ToolError { output, .. } => {
                    if !tool_role {
                        self.control(Control::Start);
                        self.text("tool");
                        tool_role = true;
                    }
                    self.text("\n");
                    self.control(Control::OutputOpen);
                    self.text(output);
                    if !continuing {
                        self.control(Control::OutputClose);
                    }
                }
                HistoryItem::Assistant(turn) => {
                    self.role("assistant");
                    let (reasoning, content) =
                        historical_parts(turn.reasoning.as_deref(), &turn.content);
                    self.control(Control::ThinkOpen);
                    if thinking != Thinking::Off && !reasoning.trim().is_empty() {
                        self.text(reasoning);
                    }
                    self.control(Control::ThinkClose);
                    self.text(content);
                    if !continuing && !turn.tool_calls.is_empty() {
                        self.control(Control::CallOpen);
                        self.text("\n");
                        for call in &turn.tool_calls {
                            render_invocation(call, |text| self.text(text))?;
                        }
                        self.control(Control::CallClose);
                    }
                }
            }
            if continuing {
                return Ok(());
            }
            if !tool {
                self.control(Control::End);
                self.text("\n");
            }
        }
        if tool_role {
            self.control(Control::End);
            self.text("\n");
        }
        self.trim_trailing_newlines();
        Ok(())
    }
}

pub(crate) fn render_invocation(
    call: &crate::dialect::ToolCallItem, mut text: impl FnMut(&str),
) -> Result<(), String> {
    let args: std::collections::BTreeMap<String, Value> = serde_json::from_str(&call.arguments_json)
        .map_err(|err| format!("tool {} arguments: {err}", call.name))?;
    text(&attribute("invoke", &call.name)?);
    for (key, value) in args {
        text(&attribute("parameter", &key)?);
        if let Some(value) = value.as_str() {
            text(value);
        } else {
            text(&template_json(&value));
        }
        text("</parameter>");
    }
    text("</invoke>\n");
    Ok(())
}

fn historical_parts<'a>(reasoning: Option<&'a str>, content: &'a str) -> (&'a str, &'a str) {
    if let Some(reasoning) = reasoning {
        return (reasoning, content);
    }
    let close = Control::ThinkClose.spelling();
    if let Some((before, _)) = content.split_once(close) {
        let open = Control::ThinkOpen.spelling();
        let reasoning = before
            .rsplit_once(open)
            .map_or(before, |(_, reasoning)| reasoning);
        let visible = content.rsplit_once(close).expect("closing tag was found").1;
        return (reasoning, visible);
    }
    ("", content)
}

fn attribute(tag: &str, name: &str) -> Result<String, String> {
    if name.is_empty() || name.contains('"') {
        return Err(format!("invalid ERNIE {tag} name {name:?}"));
    }
    Ok(format!("<{tag} name=\"{name}\">"))
}

/// Render text chat with the official role and generation boundaries.
pub fn render_chat(
    messages: &[HistoryItem],
    options: &RenderOptions<'_>,
) -> Result<RenderedChat, String> {
    if messages.is_empty() {
        return Err("ERNIE chat needs at least one message".into());
    }
    if options.tools.iter().any(|tool| !tool.is_object()) {
        return Err("ERNIE tools must be JSON objects".into());
    }
    let mut out = Renderer(Vec::new());
    out.control(Control::Mask);
    out.role("system");
    let system = match &messages[0] {
        HistoryItem::System(text) => Some(text.as_str()),
        _ => None,
    };
    let settings = options.system_settings.filter(|text| !text.is_empty());
    let storage = options.agent_storage.filter(|text| !text.is_empty());
    let examples = !options.examples.is_empty();
    if system.is_some() || settings.is_some() || storage.is_some() || examples {
        out.control(Control::SystemOpen);
        for value in [settings, system].into_iter().flatten() {
            out.text("\n");
            out.text(value);
        }
        if options.final_message == FinalMessage::Continue
            && messages.len() == 1
            && system.is_some()
        {
            return Ok(RenderedChat {
                segments: out.0,
                generation_prefix: Vec::new(),
            });
        }
        if let Some(storage) = storage {
            out.text("\n【agent storage】记录额外的信息，包含但不限于用户画像、长期记忆内容等。\n");
            out.text(storage);
        }
        if examples && !options.examples[0].is_empty() {
            out.text("\n【行为例子】列举了一些情况下的行为逻辑供你参考。\n");
            for (index, example) in options.examples.iter().rev().enumerate() {
                if example.is_empty() {
                    return Err("ERNIE chat examples must contain a message".into());
                }
                if index != 0 {
                    out.text("\n");
                }
                out.text(&format!("[示例{}]\n", index + 1));
                out.messages(
                    example,
                    options.thinking,
                    matches!(example.first(), Some(HistoryItem::System(_))),
                    false,
                )?;
            }
        }
        out.text("\n");
        out.control(Control::SystemClose);
        out.text("\n");
    }
    out.control(Control::GlobalOpen);
    if let Some(effort) = options.thinking.effort() {
        out.text("\nreasoning_effort=");
        out.text(effort);
    }
    if !options.tools.is_empty() && options.parallel_tool_calls != Some(false) {
        out.text("\nparallel_tool_calls=True");
    }
    out.text("\n");
    out.control(Control::GlobalClose);
    if !options.tools.is_empty() {
        out.text("\n");
        out.control(Control::ToolsOpen);
        out.text("\n[");
        for (index, tool) in options.tools.iter().enumerate() {
            if index != 0 {
                out.text(", ");
            }
            out.text(&template_json(tool));
        }
        out.text("]\n");
        out.control(Control::ToolsClose);
    }
    out.control(Control::End);
    out.text("\n");
    // Only strip the newline on the message list, never the leading system wrapper.
    if messages.len() > usize::from(system.is_some()) {
        out.messages(
            messages,
            options.thinking,
            system.is_some(),
            options.final_message == FinalMessage::Continue,
        )?;
    }
    let mut generation_prefix = Vec::new();
    if options.final_message == FinalMessage::Generate {
        out.text("\n");
        out.role("assistant");
        generation_prefix.push(Control::ThinkOpen);
        if options.thinking == Thinking::Off {
            generation_prefix.push(Control::ThinkClose);
        }
        for &control in &generation_prefix {
            out.control(control);
        }
    }
    Ok(RenderedChat {
        segments: out.0,
        generation_prefix,
    })
}

/// HF BPE with added-token matching disabled for ordinary text.
pub struct ErnieChatTokenizer {
    ordinary: Tokenizer,
    reserved: HashSet<u32>,
    added: std::collections::HashMap<u32, String>,
}

impl ErnieChatTokenizer {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|err| format!("{}: {err}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut config: Value = serde_json::from_slice(bytes).map_err(|err| err.to_string())?;
        let entries = config
            .get_mut("added_tokens")
            .and_then(Value::as_array_mut)
            .ok_or("ERNIE tokenizer is missing added_tokens")?;
        let mut added = std::collections::HashMap::new();
        let mut names = HashSet::new();
        for entry in entries.drain(..) {
            let id = entry["id"]
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or("invalid added token ID")?;
            let spelling = entry["content"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or("invalid added token spelling")?;
            for flag in ["single_word", "lstrip", "rstrip", "normalized"] {
                if entry
                    .get(flag)
                    .is_some_and(|value| value != &Value::Bool(false))
                {
                    return Err(format!(
                        "ERNIE added token {spelling:?} must match literally"
                    ));
                }
            }
            if added.insert(id, spelling.to_owned()).is_some() || !names.insert(spelling.to_owned())
            {
                return Err(format!("duplicate added token {spelling:?} (ID {id})"));
            }
        }
        for (id, spelling) in Control::ALL
            .map(|control| (control as u32, control.spelling()))
            .into_iter()
            .chain([(PAD, "<|ERNIE_PAD|>"), (BOS, "<|ERNIE_BEGIN|>")])
        {
            if added.get(&id).map(String::as_str) != Some(spelling) {
                return Err(format!("ERNIE tokenizer expects {spelling:?} at ID {id}"));
            }
        }
        if config["decoder"]["type"] != "ByteLevel" || config["model"]["type"] != "BPE" {
            return Err("ERNIE tokenizer requires ByteLevel BPE".into());
        }
        config["padding"] = Value::Null;
        config["truncation"] = Value::Null;
        let ordinary =
            Tokenizer::from_bytes(serde_json::to_vec(&config).map_err(|err| err.to_string())?)
                .map_err(|err| err.to_string())?;
        let reserved = added.keys().copied().collect();
        Ok(Self {
            ordinary,
            reserved,
            added,
        })
    }

    pub fn encode_text(&self, text: &str) -> Result<Vec<u32>, String> {
        let encoded = self
            .ordinary
            .encode(text, false)
            .map_err(|err| err.to_string())?;
        if encoded
            .get_ids()
            .iter()
            .any(|id| self.reserved.contains(id))
        {
            return Err("ordinary ERNIE BPE produced a reserved token ID".into());
        }
        Ok(encoded.get_ids().to_vec())
    }

    pub fn encode(&self, rendered: &RenderedChat) -> Result<Vec<u32>, String> {
        rendered.encode_with(|text| self.encode_text(text))
    }

    fn token_bytes(&self, id: u32) -> Result<Vec<u8>, String> {
        let spelling = self
            .added
            .get(&id)
            .cloned()
            .or_else(|| self.ordinary.id_to_token(id))
            .ok_or_else(|| format!("invalid ERNIE token ID {id}"))?;
        Ok(byte_level_decode(&spelling).unwrap_or_else(|| spelling.into_bytes()))
    }

    pub fn push_id(
        &self,
        parser: &mut Ernie55StreamParser<'_>,
        id: u32,
    ) -> Result<Vec<StreamEvent>, String> {
        if completion_control(id).is_some() || id == PAD {
            parser.push(id, &[])
        } else {
            parser.push(id, &self.token_bytes(id)?)
        }
    }
}

fn completion_control(id: u32) -> Option<Control> {
    match id {
        MASK => Some(Control::Mask),
        7 => Some(Control::Start),
        8 => Some(Control::End),
        17 => Some(Control::CallOpen),
        18 => Some(Control::CallClose),
        19 => Some(Control::ThinkOpen),
        20 => Some(Control::ThinkClose),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub enum ArgumentMode<'a> {
    #[default]
    Infer,
    /// Resolve types using the engine's supported tool schema grammar.
    Schema(&'a [ToolDef]),
    Raw,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
}

#[derive(Debug, PartialEq)]
pub enum StreamEvent {
    Reasoning(String),
    Content(String),
    ToolCall(ToolCall),
    End,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Completion {
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub complete: bool,
    pub unparsed_tool_text: String,
}

#[derive(Clone, Copy, Debug)]
enum State {
    Start,
    Thinking,
    Content,
    Calls,
    AfterCalls,
    End,
}

/// The outer tool marker commits the complete block, so a truncated or malformed block cannot
/// publish a partial call. Reasoning and visible text emit as soon as their UTF-8 is complete.
#[derive(Clone, Debug)]
pub struct Ernie55StreamParser<'a> {
    state: State,
    mode: ArgumentMode<'a>,
    utf8: Utf8Pending,
    output: Completion,
    padding: usize,
    failure: Option<String>,
}

impl<'a> Ernie55StreamParser<'a> {
    pub fn new(prefill: &[Control], mode: ArgumentMode<'a>) -> Result<Self, String> {
        let state = match prefill {
            [] => State::Start,
            [Control::ThinkOpen] => State::Thinking,
            [Control::ThinkOpen, Control::ThinkClose] => State::Content,
            _ => return Err("unexpected ERNIE generation prefix".into()),
        };
        Ok(Self {
            state,
            mode,
            utf8: Utf8Pending::default(),
            output: Completion::default(),
            padding: 0,
            failure: None,
        })
    }

    /// Supply exact decoded bytes for an ordinary token. Dedicated protocol IDs ignore bytes.
    pub fn push(&mut self, id: u32, bytes: &[u8]) -> Result<Vec<StreamEvent>, String> {
        self.push_with_mode(id, bytes, self.mode)
    }

    pub(crate) fn push_with_mode(
        &mut self, id: u32, bytes: &[u8], mode: ArgumentMode<'_>,
    ) -> Result<Vec<StreamEvent>, String> {
        if let Some(error) = &self.failure {
            return Err(error.clone());
        }
        let result = self.advance(id, bytes, mode);
        if let Err(error) = &result {
            self.failure = Some(error.clone());
        }
        result
    }

    fn advance(&mut self, id: u32, bytes: &[u8], mode: ArgumentMode<'_>) -> Result<Vec<StreamEvent>, String> {
        let mut events = Vec::new();
        if id == PAD {
            // The tokenizer discards only trailing padding.
            self.padding += 1;
            return Ok(events);
        }
        if self.padding != 0 {
            let padding = "<|ERNIE_PAD|>".repeat(std::mem::take(&mut self.padding));
            let pending = self.utf8.push(padding.as_bytes());
            self.handle_text(pending, &mut events)?;
        }
        let Some(control) = completion_control(id) else {
            let text = self.utf8.push(bytes);
            self.handle_text(text, &mut events)?;
            return Ok(events);
        };
        let tail = self.utf8.finish();
        self.handle_text(tail, &mut events)?;
        self.state = match (self.state, control) {
            (State::Start, Control::ThinkOpen) => State::Thinking,
            (State::Thinking, Control::ThinkClose) => State::Content,
            (State::Start | State::Content, Control::CallOpen) => State::Calls,
            (State::Calls, Control::CallClose) => {
                let text = std::mem::take(&mut self.output.unparsed_tool_text);
                let calls = parse_tool_block(&text, mode)?;
                events.extend(calls.iter().cloned().map(StreamEvent::ToolCall));
                self.output.tool_calls = calls;
                State::AfterCalls
            }
            (State::Start | State::Content | State::AfterCalls, Control::End | Control::Mask) => {
                self.output.complete = true;
                events.push(StreamEvent::End);
                State::End
            }
            _ => {
                return Err(format!(
                    "unexpected ERNIE control {} in completion",
                    control.spelling()
                ));
            }
        };
        Ok(events)
    }

    fn handle_text(&mut self, text: String, events: &mut Vec<StreamEvent>) -> Result<(), String> {
        if text.is_empty() {
            return Ok(());
        }
        match self.state {
            State::Thinking => {
                self.output.reasoning_content.push_str(&text);
                events.push(StreamEvent::Reasoning(text));
            }
            State::Start | State::Content => {
                self.state = State::Content;
                self.output.content.push_str(&text);
                events.push(StreamEvent::Content(text));
            }
            State::Calls => self.output.unparsed_tool_text.push_str(&text),
            State::AfterCalls | State::End if text.trim().is_empty() => {}
            State::AfterCalls | State::End => {
                return Err("unexpected text after ERNIE tool calls or assistant end".into());
            }
        }
        Ok(())
    }

    /// Return the assembled completion, preserving the pending tool text on truncation.
    pub fn finish(mut self, allow_incomplete: bool) -> Result<Completion, String> {
        if let Some(error) = self.failure.take() {
            return Err(error);
        }
        let tail = self.utf8.finish();
        self.handle_text(tail, &mut Vec::new())?;
        if !allow_incomplete && !self.output.complete {
            return Err(match self.state {
                State::Thinking => "missing closing ERNIE think token",
                State::Calls => "missing closing ERNIE tool-call token",
                _ => "missing ERNIE assistant end token",
            }
            .into());
        }
        Ok(self.output)
    }
}

fn parse_tool_block(mut remaining: &str, mode: ArgumentMode<'_>) -> Result<Vec<ToolCall>, String> {
    let mut calls = Vec::new();
    while !remaining.trim_start().is_empty() {
        let (name, tail) = parse_tag(remaining, "invoke")?;
        remaining = tail;
        let mut raw = Map::new();
        loop {
            remaining = remaining.trim_start();
            if let Some(tail) = remaining.strip_prefix("</invoke>") {
                remaining = tail;
                break;
            }
            let (key, tail) = parse_tag(remaining, "parameter")?;
            let (value, tail) = parameter_value(tail)
                .ok_or_else(|| format!("missing closing tag for ERNIE parameter {key:?}"))?;
            if raw
                .insert(key.into(), Value::String(value.into()))
                .is_some()
            {
                return Err(format!("duplicate ERNIE parameter {key:?}"));
            }
            remaining = tail;
        }
        calls.push(ToolCall {
            name: name.into(),
            arguments: resolve_arguments(name, raw, mode)?,
        });
    }
    if calls.is_empty() {
        return Err("empty ERNIE tool-call block".into());
    }
    Ok(calls)
}

fn parse_tag<'a>(text: &'a str, tag: &str) -> Result<(&'a str, &'a str), String> {
    text.trim_start()
        .strip_prefix('<')
        .and_then(|text| text.strip_prefix(tag))
        .filter(|text| text.starts_with(char::is_whitespace))
        .and_then(|text| text.trim_start().strip_prefix("name=\""))
        .and_then(|text| text.split_once('"'))
        .filter(|(name, _)| !name.is_empty())
        .and_then(|(name, rest)| rest.strip_prefix('>').map(|rest| (name, rest)))
        .ok_or_else(|| format!("expected ERNIE {tag} tag"))
}

fn parameter_value(tail: &str) -> Option<(&str, &str)> {
    let end_tag = "</parameter>";
    // A close-looking substring inside a JSON string belongs to the value. When a complete JSON
    // value abuts the delimiter, keep the original spelling so string parameters retain quotes.
    if tail.trim_start().starts_with(['"', '{', '[']) {
        let mut values = serde_json::Deserializer::from_str(tail).into_iter::<Value>();
        if values.next().is_some_and(|value| value.is_ok()) {
            let value_end = values.byte_offset();
            let rest = &tail[value_end..];
            let delimiter = rest.trim_start();
            if let Some(after) = delimiter.strip_prefix(end_tag) {
                let boundary = tail.len() - delimiter.len();
                return Some((&tail[..boundary], after));
            }
        }
    }
    tail.split_once(end_tag)
}

fn resolve_arguments(
    name: &str,
    raw: Map<String, Value>,
    mode: ArgumentMode<'_>,
) -> Result<Map<String, Value>, String> {
    let schema = match mode {
        ArgumentMode::Raw => return Ok(raw),
        ArgumentMode::Infer => None,
        ArgumentMode::Schema(tools) => {
            let tool = tools
                .iter()
                .find(|tool| tool.name == name)
                .ok_or_else(|| format!("generated unknown ERNIE tool {name:?}"))?;
            tool.canonical.get("parameters")
        }
    };
    let properties = schema
        .map(|root| {
            resolve_schema_alias(root, root)
                .map_err(|err| format!("unsupported ERNIE tool schema: {err}"))
        })
        .transpose()?
        .and_then(|object| object.get("properties"));
    let mut possibilities = vec![Map::new()];
    for (key, raw) in raw {
        let mut candidates = vec![raw.clone()];
        if let Ok(other) =
            serde_json::from_str::<Value>(raw.as_str().expect("raw parameter is a string"))
            && !other.is_string()
        {
            candidates.push(other);
        }
        if let Some(root) = schema
            && let Some(property) = properties.and_then(|props| props.get(&key))
        {
            let validator = compile_schema_with_root(root, property)?;
            candidates.retain(|value| schema_accepts(&validator, value));
        }
        if possibilities.len() * candidates.len() > 256 {
            return Err(format!(
                "too many ambiguous ERNIE argument types for {name:?}"
            ));
        }
        let key = &key;
        possibilities = possibilities
            .into_iter()
            .flat_map(|possibility| {
                candidates.iter().map(move |candidate| {
                    let mut map = possibility.clone();
                    map.insert(key.clone(), candidate.clone());
                    map
                })
            })
            .collect();
    }

    let validator = schema
        .map(|root| compile_schema_with_root(root, root))
        .transpose()?;
    let mut valid = possibilities
        .into_iter()
        .map(Value::Object)
        .filter(|value| {
            validator
                .as_ref()
                .is_none_or(|grammar| schema_accepts(grammar, value))
        });
    let candidate = valid
        .next()
        .ok_or_else(|| format!("ERNIE arguments for {name:?} do not match the schema"))?;
    if valid.next().is_some() {
        return Err(format!(
            "ambiguous ERNIE string or JSON argument types for {name:?}"
        ));
    }
    Ok(candidate.as_object().expect("argument object").clone())
}

fn compile_schema_with_root(root: &Value, schema: &Value) -> Result<Grammar, String> {
    Grammar::compile_schema_with_root(
        root,
        schema,
        false,
        Arc::new(Vocabulary::new(Vec::new())),
        &STOP_IDS,
    )
    .map_err(|err| format!("unsupported ERNIE tool schema: {err}"))
}

fn schema_accepts(grammar: &Grammar, value: &Value) -> bool {
    canonical_json(value)
        .bytes()
        .chain([b' '])
        .try_fold(grammar.start(), |state, byte| {
            grammar.step_byte(&state, byte)
        })
        .is_some_and(|state| grammar.accepting(&state))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialect::{ControlIds, Dialect, DialectKind};
    use crate::protocol::{SemanticEvent, StopReason};
    use crate::stream_parser::{ParserConfig, Step, StreamParser};
    use serde_json::json;

    fn ernie_dialect() -> Dialect {
        let ids = ControlIds::resolve(
            DialectKind::Ernie55,
            |token| {
                Control::ALL
                    .iter()
                    .find(|control| control.spelling() == token)
                    .map(|control| *control as u32)
            },
            &STOP_IDS,
        )
        .expect("ERNIE control IDs");
        Dialect::new(DialectKind::Ernie55, ids).expect("ERNIE dialect")
    }

    fn nested_defs_tools() -> Vec<ToolDef> {
        vec![
            ToolDef::from_value(&json!({
                "name": "count_items",
                "parameters": {
                    "$defs": {
                        "Count": {"type": "integer"},
                        "Bucket": {
                            "type": "object",
                            "properties": {"count": {"$ref": "#/$defs/Count"}},
                            "required": ["count"],
                            "additionalProperties": false
                        }
                    },
                    "type": "object",
                    "properties": {
                        "count": {"$ref": "#/$defs/Count"},
                        "bucket": {"$ref": "#/$defs/Bucket"}
                    },
                    "required": ["count", "bucket"],
                    "additionalProperties": false
                }
            }))
            .unwrap(),
            ToolDef::from_value(&json!({
                "name": "aliased_root",
                "parameters": {
                    "$defs": {
                        "Count": {"type": "integer"},
                        "Params": {
                            "type": "object",
                            "properties": {"count": {"$ref": "#/$defs/Count"}},
                            "required": ["count"],
                            "additionalProperties": false
                        }
                    },
                    "$ref": "#/$defs/Params"
                }
            }))
            .unwrap(),
        ]
    }

    #[test]
    fn resolves_nested_defs_refs_in_streaming_and_non_streaming_tool_calls() {
        let tools = nested_defs_tools();
        let body = concat!(
            "<invoke name=\"count_items\">",
            "<parameter name=\"count\">3</parameter>",
            "<parameter name=\"bucket\">{\"count\":7}</parameter>",
            "</invoke>",
            "<invoke name=\"aliased_root\">",
            "<parameter name=\"count\">9</parameter>",
            "</invoke>",
        );

        // Non-streaming path via single-chunk Ernie55StreamParser.
        let mut batch_parser = Ernie55StreamParser::new(&[], ArgumentMode::Schema(&tools)).unwrap();
        batch_parser.push(Control::CallOpen as u32, b"").unwrap();
        batch_parser.push(1000, body.as_bytes()).unwrap();
        let batch_events = batch_parser.push(Control::CallClose as u32, b"").unwrap();
        assert_eq!(batch_events.len(), 2);
        batch_parser.push(Control::End as u32, b"").unwrap();
        let completion = batch_parser.finish(false).unwrap();
        assert_eq!(completion.tool_calls[0].name, "count_items");
        assert_eq!(completion.tool_calls[0].arguments["count"], json!(3));
        assert_eq!(completion.tool_calls[0].arguments["bucket"], json!({"count": 7}));
        assert_eq!(completion.tool_calls[1].name, "aliased_root");
        assert_eq!(completion.tool_calls[1].arguments["count"], json!(9));

        // Streaming path via StreamParser byte-by-byte through DialectKind::Ernie55.
        let mut stream = StreamParser::new(ParserConfig {
            dialect: ernie_dialect(),
            tools,
            starts_in_reasoning: false,
            reasoning_prefix: Vec::new(),
            parallel_tool_calls: true,
            tools_enabled: true,
            call_id_prefix: "call".into(),
        });
        assert_eq!(stream.push(Control::CallOpen as u32, b""), Step::Continue);
        for &byte in body.as_bytes() {
            assert_eq!(stream.push(1000, &[byte]), Step::Continue);
        }
        assert_eq!(stream.push(Control::CallClose as u32, b""), Step::Continue);
        let events = stream.take_events();
        assert!(
            events.iter().any(|ev| matches!(
                ev,
                SemanticEvent::ToolCallDone { name, .. } if name == "count_items"
            )),
            "expected ToolCallDone for count_items, got {events:?}"
        );
        let outcome = stream.finish(Some(Control::End as u32), StopReason::EndTurn);
        assert!(outcome.errors.is_empty(), "unexpected errors: {:?}", outcome.errors);
        assert_eq!(outcome.tool_calls.len(), 2);
        assert_eq!(outcome.tool_calls[0].name, "count_items");
        assert_eq!(
            serde_json::from_str::<Value>(&outcome.tool_calls[0].arguments_json).unwrap(),
            json!({"bucket": {"count": 7}, "count": 3})
        );
        assert_eq!(outcome.tool_calls[1].name, "aliased_root");
        assert_eq!(
            serde_json::from_str::<Value>(&outcome.tool_calls[1].arguments_json).unwrap(),
            json!({"count": 9})
        );
    }
}
