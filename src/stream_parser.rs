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
//! emitted as JSON. A Qwen function call can end at the dedicated close token
//! between parameters.
//!
//! The parser also records the generated token IDs per [`ReplaySeg`] so the next turn can
//! replay them verbatim ([`crate::dialect`]), and [`EventEmitter`] bounds the queue toward
//! the transport with event and byte credits plus one reserved terminal slot.

use std::{collections::VecDeque, ops::Range};

use serde_json::Value;

use crate::dialect::{
    canonical_args_sha256, canonical_json, content_item_hash, end_item_hash, inkling2_call_head, reasoning_item_hash, tool_call_item_hash,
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

pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ThinkMode {
    Start,
    Reasoning,
    Text,
}

/// Parse the leading thinking block of an untyped chat template.
pub struct ThinkParser {
    mode: ThinkMode,
    prefix: String,
    utf8: Utf8Pending,
    output_index: u32,
    reasoning_tokens: u64,
}

impl ThinkParser {
    pub fn new(starts_in_reasoning: bool) -> Self {
        Self {
            mode: if starts_in_reasoning { ThinkMode::Reasoning } else { ThinkMode::Start },
            prefix: String::new(),
            utf8: Utf8Pending::default(),
            output_index: u32::from(starts_in_reasoning),
            reasoning_tokens: 0,
        }
    }

    pub fn push(&mut self, bytes: &[u8]) -> Vec<SemanticEvent> {
        let text = self.utf8.push(bytes);
        let mut text = if self.prefix.is_empty() {
            text
        } else {
            let mut prefix = std::mem::take(&mut self.prefix);
            prefix.push_str(&text);
            prefix
        };
        if self.mode == ThinkMode::Start {
            let lead = text.len() - text.trim_start_matches([' ', '\t', '\n', '\r']).len();
            if lead <= 16 && text[lead..].starts_with(THINK_OPEN) {
                self.mode = ThinkMode::Reasoning;
                self.output_index = 1;
                text.drain(..lead + THINK_OPEN.len());
            } else if lead <= 16 && THINK_OPEN.starts_with(&text[lead..]) {
                self.prefix = text;
                return Vec::new();
            } else {
                self.mode = ThinkMode::Text;
            }
        }
        if self.mode == ThinkMode::Reasoning {
            if let Some(close) = text.find(THINK_CLOSE) {
                let tail = text.split_off(close + THINK_CLOSE.len());
                text.truncate(close);
                self.mode = ThinkMode::Text;
                let mut events: Vec<_> = self.reasoning(text).into_iter().collect();
                events.extend(self.visible(tail));
                return events;
            }
            let start = (text.len().saturating_sub(THINK_CLOSE.len() - 1)..text.len())
                .find(|&i| text.is_char_boundary(i) && THINK_CLOSE.starts_with(&text[i..]));
            if let Some(start) = start {
                self.prefix = text.split_off(start);
            }
            return self.reasoning(text).into_iter().collect();
        }
        self.visible(text).into_iter().collect()
    }

    pub fn finish(&mut self) -> Option<SemanticEvent> {
        let mut text = std::mem::take(&mut self.prefix);
        text.push_str(&self.utf8.finish());
        if self.mode == ThinkMode::Reasoning {
            (!text.is_empty()).then_some(SemanticEvent::ReasoningDelta { item_index: 0, text })
        } else {
            self.visible(text)
        }
    }

    pub fn reasoning_tokens(&self) -> u64 {
        self.reasoning_tokens
    }

    pub fn in_reasoning(&self) -> bool {
        self.mode == ThinkMode::Reasoning
    }

    fn reasoning(&mut self, text: String) -> Option<SemanticEvent> {
        if text.is_empty() {
            return None;
        }
        self.reasoning_tokens += 1;
        Some(SemanticEvent::ReasoningDelta { item_index: 0, text })
    }

    fn visible(&self, text: String) -> Option<SemanticEvent> {
        (!text.is_empty()).then_some(SemanticEvent::OutputTextDelta { item_index: self.output_index, text })
    }
}

#[cfg(test)]
#[test]
fn generic_think_tags_and_utf8_span_arbitrary_token_boundaries() {
    let mut parser = ThinkParser::new(false);
    let mut reasoning = String::new();
    let mut output = String::new();
    for byte in "\n<think>考える</think>{\"ok\":true}".bytes() {
        for event in parser.push(&[byte]) {
            match event {
                SemanticEvent::ReasoningDelta { item_index: 0, text } => reasoning.push_str(&text),
                SemanticEvent::OutputTextDelta { item_index: 1, text } => output.push_str(&text),
                event => panic!("unexpected event {event:?}"),
            }
        }
    }
    assert!(parser.finish().is_none());
    assert_eq!(reasoning, "考える");
    assert_eq!(output, r#"{"ok":true}"#);

    let mut parser = ThinkParser::new(true);
    assert_eq!(parser.push(b"x</think>y").len(), 2);
    assert!(parser.finish().is_none());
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
    /// schema does not forbid strings, unless `require_json` is set).
    Held { string_allowed: bool, require_json: bool, xml_scalars: XmlScalars },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct XmlScalars {
    boolean: bool,
    integer: bool,
    number: bool,
    compact: bool,
}

impl XmlScalars {
    fn normalize(self, text: &str) -> Option<&str> {
        let quoted = text.strip_prefix('"').and_then(|value| value.strip_suffix('"'));
        let scalar = quoted.unwrap_or(text);
        if self.boolean {
            if scalar.eq_ignore_ascii_case("true") {
                return Some("true");
            }
            if scalar.eq_ignore_ascii_case("false") {
                return Some("false");
            }
        }
        let number = quoted?.trim();
        let integer = !number.contains(['.', 'e', 'E']);
        if (self.number || self.integer && integer)
            && serde_json::from_str::<Value>(number).is_ok_and(|value| value.is_number())
        {
            return Some(number);
        }
        None
    }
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
const DSML_CALLS_OPEN: &str = "<｜DSML｜ calls>";
const DSML_CALLS_CLOSE: &str = "</｜DSML｜ calls>";
const DSML_INVOKE_OPEN: &str = "<｜DSML｜ invoke";
const DSML_INVOKE_CLOSE: &str = "</｜DSML｜ invoke>";
const DSML_PARAM_OPEN: &str = "<｜DSML｜ parameter";
const DSML_PARAM_CLOSE: &str = "</｜DSML｜ parameter>";
const DSML_ORPHAN_OPEN: &str = "<parameter name=\"";
const DSML_ORPHAN_NATIVE_OPEN: &str = "<｜DSML｜ parameter name=\"";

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

/// Parse `<｜DSML｜ parameter name="..." string="true|false">` (attributes in either order).
fn parse_dsml_param_tag(trimmed: &str) -> Result<Option<(&str, bool, &str)>, ()> {
    if trimmed.len() < DSML_PARAM_OPEN.len() {
        return if DSML_PARAM_OPEN.starts_with(trimmed) { Ok(None) } else { Err(()) };
    }
    if !trimmed.starts_with(DSML_PARAM_OPEN) {
        return Err(());
    }
    let mut rest = &trimmed[DSML_PARAM_OPEN.len()..];
    if rest.is_empty() {
        return Ok(None);
    }
    if !rest.starts_with(char::is_whitespace) {
        return Err(());
    }
    let mut name: Option<&str> = None;
    let mut is_string: Option<bool> = None;
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            return Ok(None);
        }
        if let Some(after_gt) = rest.strip_prefix('>') {
            return match (name, is_string) {
                (Some(n), Some(s)) => Ok(Some((n, s, after_gt))),
                _ => Err(()),
            };
        }
        let attr_name = if rest.starts_with("name") {
            "name"
        } else if rest.starts_with("string") {
            "string"
        } else if "name".starts_with(rest) || "string".starts_with(rest) {
            return Ok(None);
        } else {
            return Err(());
        };
        rest = rest[attr_name.len()..].trim_start();
        if rest.is_empty() {
            return Ok(None);
        }
        let Some(after_eq) = rest.strip_prefix('=') else { return Err(()) };
        let after_eq = after_eq.trim_start();
        let Some(quote) = after_eq.chars().next() else { return Ok(None) };
        if quote != '"' && quote != '\'' {
            return Err(());
        }
        let body = &after_eq[quote.len_utf8()..];
        let Some(close_q) = body.find(quote) else { return Ok(None) };
        let val = &body[..close_q];
        rest = &body[close_q + quote.len_utf8()..];
        match attr_name {
            "name" => {
                if name.is_some() {
                    return Err(());
                }
                name = Some(val);
            }
            "string" => {
                if is_string.is_some() {
                    return Err(());
                }
                is_string = match val {
                    "true" => Some(true),
                    "false" => Some(false),
                    _ => return Err(()),
                };
            }
            _ => unreachable!(),
        }
    }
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

#[derive(Clone, Debug, Default)]
struct DsmlProseFilter {
    cdata: bool,
    code: Option<(char, usize, bool)>,
    indent: i8,
    escaped: bool,
}

impl DsmlProseFilter {
    fn note_emitted(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let bytes = text.as_bytes();
        let mut backslashes = bytes.len();
        while backslashes > 0 && bytes[backslashes - 1] == b'\\' {
            backslashes -= 1;
        }
        let trailing_bs = bytes.len() - backslashes;
        self.escaped = (self.escaped && backslashes == 0) ^ (trailing_bs % 2 == 1);
        if let Some(nl) = text.rfind('\n') {
            self.indent = 0;
            let tail = &text[nl + 1..];
            if tail.len() <= 3 && tail.bytes().all(|b| b == b' ') {
                self.indent = tail.len() as i8;
            } else {
                self.indent = -1;
            }
        } else if self.indent >= 0 {
            let width = self.indent as usize + text.len();
            if width <= 3 && text.bytes().all(|b| b == b' ') {
                self.indent = width as i8;
            } else {
                self.indent = -1;
            }
        }
    }

    fn handle_run(&mut self, ch: char, len: usize, at_indent: bool) {
        if let Some((open_ch, open_len, fenced)) = self.code {
            if ch == open_ch && ((fenced && at_indent && len >= open_len) || (!fenced && len == open_len)) {
                self.code = None;
            }
        } else if at_indent && len >= 3 {
            self.code = Some((ch, len, true));
        } else if ch == '`' {
            self.code = Some((ch, len, false));
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OrphanMatch {
    Complete(usize),
    Partial,
    Mismatch,
}

fn skip_ws(s: &str, mut pos: usize) -> usize {
    while pos < s.len() {
        let ch = s[pos..].chars().next().unwrap();
        if !ch.is_whitespace() {
            break;
        }
        pos += ch.len_utf8();
    }
    pos
}

fn parse_orphan_name(s: &str, pos: usize) -> Result<Option<usize>, ()> {
    let rest = &s[pos..];
    for (rel, ch) in rest.char_indices() {
        if ch == '"' {
            return if rel == 0 { Err(()) } else { Ok(Some(pos + rel + 1)) };
        }
        if matches!(ch, '<' | '>' | '\r' | '\n') {
            return Err(());
        }
    }
    Ok(None)
}

fn parse_orphan_flags(s: &str, pos: usize) -> Result<Option<usize>, ()> {
    let rest = &s[pos..];
    const T: &str = " string=\"true\">";
    const F: &str = " string=\"false\">";
    if let Some(after) = rest.strip_prefix(T) {
        let _ = after;
        return Ok(Some(pos + T.len()));
    }
    if let Some(after) = rest.strip_prefix(F) {
        let _ = after;
        return Ok(Some(pos + F.len()));
    }
    if T.starts_with(rest) || F.starts_with(rest) {
        return Ok(None);
    }
    Err(())
}

fn dsml_check_orphan(text: &str) -> OrphanMatch {
    let mut pos;
    let mut from_native;
    if text.starts_with(DSML_ORPHAN_OPEN) {
        pos = DSML_ORPHAN_OPEN.len();
        from_native = false;
    } else if text.starts_with(DSML_ORPHAN_NATIVE_OPEN) {
        pos = DSML_ORPHAN_NATIVE_OPEN.len();
        from_native = true;
    } else if DSML_ORPHAN_OPEN.starts_with(text) || DSML_ORPHAN_NATIVE_OPEN.starts_with(text) {
        return OrphanMatch::Partial;
    } else {
        return OrphanMatch::Mismatch;
    }

    let Ok(Some(next)) = parse_orphan_name(text, pos) else {
        return if parse_orphan_name(text, pos).is_err() {
            OrphanMatch::Mismatch
        } else {
            OrphanMatch::Partial
        };
    };
    pos = next;

    if from_native {
        match parse_orphan_flags(text, pos) {
            Ok(Some(next)) => pos = next,
            Ok(None) => return OrphanMatch::Partial,
            Err(()) => return OrphanMatch::Mismatch,
        }
    } else {
        if pos >= text.len() {
            return OrphanMatch::Partial;
        }
        if text.as_bytes()[pos] == b'>' {
            pos += 1;
        } else {
            match parse_orphan_flags(text, pos) {
                Ok(Some(next)) => pos = next,
                Ok(None) => return OrphanMatch::Partial,
                Err(()) => return OrphanMatch::Mismatch,
            }
        }
        let ws_end = skip_ws(text, pos);
        if ws_end < text.len() {
            if text[ws_end..].starts_with(DSML_ORPHAN_NATIVE_OPEN) {
                pos = ws_end + DSML_ORPHAN_NATIVE_OPEN.len();
                let Ok(Some(next)) = parse_orphan_name(text, pos) else {
                    return if parse_orphan_name(text, pos).is_err() {
                        OrphanMatch::Mismatch
                    } else {
                        OrphanMatch::Partial
                    };
                };
                pos = next;
                match parse_orphan_flags(text, pos) {
                    Ok(Some(next)) => pos = next,
                    Ok(None) => return OrphanMatch::Partial,
                    Err(()) => return OrphanMatch::Mismatch,
                }
                from_native = true;
            } else if DSML_ORPHAN_NATIVE_OPEN.starts_with(&text[ws_end..]) {
                return OrphanMatch::Partial;
            }
        } else {
            return OrphanMatch::Partial;
        }
    }

    loop {
        let rest = &text[pos..];
        let mut earliest: Option<(usize, &str)> = None;
        for marker in [DSML_PARAM_CLOSE, "</parameter>", DSML_ORPHAN_OPEN, "<![CDATA["] {
            if let Some(idx) = rest.find(marker)
                && earliest.is_none_or(|(best, _)| idx < best)
            {
                earliest = Some((idx, marker));
            }
        }
        let Some((idx, marker)) = earliest else {
            return OrphanMatch::Partial;
        };
        if marker != DSML_PARAM_CLOSE {
            return OrphanMatch::Mismatch;
        }
        pos += idx + DSML_PARAM_CLOSE.len();
        pos = skip_ws(text, pos);
        if pos >= text.len() {
            return OrphanMatch::Partial;
        }
        if from_native {
            if text[pos..].starts_with(DSML_ORPHAN_NATIVE_OPEN) {
                pos += DSML_ORPHAN_NATIVE_OPEN.len();
                let Ok(Some(next)) = parse_orphan_name(text, pos) else {
                    return if parse_orphan_name(text, pos).is_err() {
                        OrphanMatch::Mismatch
                    } else {
                        OrphanMatch::Partial
                    };
                };
                pos = next;
                match parse_orphan_flags(text, pos) {
                    Ok(Some(next)) => pos = next,
                    Ok(None) => return OrphanMatch::Partial,
                    Err(()) => return OrphanMatch::Mismatch,
                }
                continue;
            }
            if DSML_ORPHAN_NATIVE_OPEN.starts_with(&text[pos..]) {
                return OrphanMatch::Partial;
            }
        }
        break;
    }

    if text[pos..].starts_with(DSML_INVOKE_CLOSE) {
        pos += DSML_INVOKE_CLOSE.len();
    } else if DSML_INVOKE_CLOSE.starts_with(&text[pos..]) {
        return OrphanMatch::Partial;
    } else {
        return OrphanMatch::Mismatch;
    }
    pos = skip_ws(text, pos);
    if pos >= text.len() {
        return OrphanMatch::Partial;
    }
    if text[pos..].starts_with(DSML_CALLS_CLOSE) {
        OrphanMatch::Complete(pos + DSML_CALLS_CLOSE.len())
    } else if DSML_CALLS_CLOSE.starts_with(&text[pos..]) {
        OrphanMatch::Partial
    } else {
        OrphanMatch::Mismatch
    }
}

#[derive(Clone, Debug, Default)]
enum Inkling2Frame {
    #[default]
    Between,
    Header(String),
    Reasoning,
    Text,
    Tool(Inkling2Invocation),
}

#[derive(Clone, Debug)]
struct Inkling2Invocation {
    name: String,
    body: String,
    prefix: Option<String>,
    streamed: Option<Inkling2Arguments>,
    plain_text: bool,
}

#[derive(Clone, Debug)]
struct Inkling2Arguments {
    item_index: u32,
    call_id: String,
    start: usize,
    scanned: usize,
    depth: usize,
    quoted: bool,
    escaped: bool,
    complete: bool,
}

impl Inkling2Arguments {
    /// Return only the argument object, ending before the closing brace of the envelope.
    fn scan(&mut self, body: &str) -> Range<usize> {
        let start = self.scanned;
        if !self.complete {
            for &byte in &body.as_bytes()[start..] {
                self.scanned += 1;
                if self.quoted {
                    if self.escaped {
                        self.escaped = false;
                    } else if byte == b'\\' {
                        self.escaped = true;
                    } else if byte == b'"' {
                        self.quoted = false;
                    }
                } else {
                    match byte {
                        b'"' => self.quoted = true,
                        b'{' => self.depth += 1,
                        b'}' => {
                            self.depth -= 1;
                            if self.depth == 0 {
                                self.complete = true;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        start..self.scanned
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mistral5Stage {
    Name,
    CallId,
    Args,
}

#[derive(Clone, Debug)]
struct Mistral5Call {
    stage: Mistral5Stage,
    utf8: Utf8Pending,
    name: String,
    explicit_call_id: Option<String>,
    call_id: String,
    item_index: u32,
    args: String,
    started: bool,
    depth: usize,
    quoted: bool,
    escaped: bool,
    broken: Option<String>,
}

impl Mistral5Call {
    fn new() -> Self {
        Self {
            stage: Mistral5Stage::Name,
            utf8: Utf8Pending::default(),
            name: String::new(),
            explicit_call_id: None,
            call_id: String::new(),
            item_index: u32::MAX,
            args: String::new(),
            started: false,
            depth: 0,
            quoted: false,
            escaped: false,
            broken: None,
        }
    }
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
    mistral5_call: Option<Mistral5Call>,
    calls: Vec<ToolCallItem>,
    errors: Vec<String>,
    segs: Vec<(SegBuilder, Vec<u32>, Option<ToolCallItem>)>,
    /// Whitespace IDs after a closed call; they go to whichever segment follows.
    loose: Vec<u32>,
    events: Vec<SemanticEvent>,
    /// DeepSeek-V4.1 streaming text/tag buffer and orphan filter state.
    dsml_buf: String,
    dsml_pending_ids: Vec<u32>,
    dsml_calls_open: bool,
    dsml_call_buf: String,
    dsml_prose: DsmlProseFilter,
    orphan_removed: usize,
    bailing_buf: String,
    bailing_pending_ids: Vec<u32>,
    bailing_stopped: bool,
    inkling2: Inkling2Frame,
    inkling2_stop: Option<u32>,
    inkling2_call_index: usize,
    ernie55: Option<crate::ernie55_chat::Ernie55StreamParser<'static>>,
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
        let ernie55 = (cfg.dialect.kind == DialectKind::Ernie55).then(|| {
            use crate::ernie55_chat::{ArgumentMode, Control, Ernie55StreamParser};
            let prefix: &[Control] = if cfg.starts_in_reasoning {
                &[Control::ThinkOpen]
            } else {
                &[Control::ThinkOpen, Control::ThinkClose]
            };
            Ernie55StreamParser::new(prefix, ArgumentMode::Infer).expect("valid ERNIE generation prefix")
        });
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
            mistral5_call: None,
            calls: Vec::new(),
            errors: Vec::new(),
            segs: Vec::new(),
            loose: Vec::new(),
            events: Vec::new(),
            dsml_buf: String::new(),
            dsml_pending_ids: Vec::new(),
            dsml_calls_open: false,
            dsml_call_buf: String::new(),
            dsml_prose: DsmlProseFilter::default(),
            orphan_removed: 0,
            bailing_buf: String::new(),
            bailing_pending_ids: Vec::new(),
            bailing_stopped: false,
            inkling2: Inkling2Frame::Between,
            inkling2_stop: None,
            inkling2_call_index: 0,
            ernie55,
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

    pub fn hit_literal_stop(&self) -> bool {
        self.bailing_stopped
    }

    /// True while the parser is inside an open reasoning block.
    pub fn in_reasoning(&self) -> bool {
        if self.cfg.dialect.kind == DialectKind::Inkling2 {
            matches!(self.inkling2, Inkling2Frame::Reasoning)
        } else {
            self.mode == Mode::Reasoning
        }
    }

    /// Feed one generated token: its ID and its raw bytes (control tokens' bytes ignored).
    pub fn push(&mut self, id: u32, bytes: &[u8]) -> Step {
        if self.mode == Mode::Done {
            return Step::StopAfterFirstCall;
        }
        if self.ernie55.is_some() {
            return self.ernie55_push(id, bytes);
        }
        if self.cfg.dialect.kind == DialectKind::DeepSeek41 {
            return self.dsml_push(id, bytes);
        }
        if self.cfg.dialect.kind == DialectKind::Bailing {
            return self.bailing_push(id, bytes);
        }
        if self.cfg.dialect.kind == DialectKind::Inkling2 {
            return self.inkling2_push(id, bytes);
        }
        if self.cfg.dialect.kind == DialectKind::Mistral5 {
            return self.mistral5_push(id, bytes);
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
        if self.cfg.dialect.kind == DialectKind::DeepSeek41 {
            self.dsml_finish();
        } else if self.cfg.dialect.kind == DialectKind::Bailing {
            self.bailing_finish();
        } else if let Some(parser) = self.ernie55.take() {
            match parser.finish(true) {
                Ok(completion) => {
                    if let Some(tail) = completion.reasoning_content.strip_prefix(&self.reasoning).filter(|tail| !tail.is_empty()) {
                        self.ernie55_text(tail.to_owned(), true);
                    }
                    if let Some(tail) = completion.content.strip_prefix(&self.content).filter(|tail| !tail.is_empty()) {
                        self.ernie55_text(tail.to_owned(), false);
                    }
                    if !completion.unparsed_tool_text.is_empty() {
                        self.errors.push("incomplete ERNIE 5.5 tool call block".into());
                    }
                }
                Err(err) if self.errors.last() != Some(&err) => self.errors.push(err),
                Err(_) => {}
            }
        } else if self.cfg.dialect.kind == DialectKind::Inkling2 {
            self.inkling2_finish_frame();
        } else if self.cfg.dialect.kind == DialectKind::Mistral5 {
            self.flush_text();
            if let Some(call) = self.mistral5_call.take() {
                let reason = call
                    .broken
                    .map(|b| format!(" ({b})"))
                    .unwrap_or_default();
                self.errors.push(format!(
                    "Mistral 5 tool call {} ended before balanced JSON arguments{reason}",
                    if call.name.is_empty() { "<unnamed>" } else { call.name.as_str() }
                ));
            }
        } else {
            self.flush_text();
        }
        self.held_space.clear();
        if let Some(call) = self.call.take() {
            let close_tag = if self.cfg.dialect.kind == DialectKind::DeepSeek41 {
                DSML_INVOKE_CLOSE
            } else {
                "</tool_call>"
            };
            self.errors.push(format!(
                "tool call {} ended before {close_tag}{}",
                call.call_id,
                call.broken.map(|b| format!(" ({b})")).unwrap_or_default()
            ));
        }
        if self.orphan_removed > 0 && self.calls.is_empty() {
            self.errors.push("orphaned DSML tool call markup".into());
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
            if ids.is_empty() && call.is_none() {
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
        if let Some(stop) = stop_token.or(self.inkling2_stop) {
            replay.push(ReplaySeg { kind: ReplaySegKind::End, token_ids: vec![stop], item_hash: end_item_hash() });
        }
        let stop_reason = match reason {
            StopReason::EndTurn if !self.calls.is_empty() => StopReason::ToolCalls,
            StopReason::EndTurn if self.bailing_stopped => StopReason::StopSequence,
            StopReason::StopSequence if !self.calls.is_empty() => StopReason::ToolCalls,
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

    fn ernie55_text(&mut self, text: String, reasoning: bool) {
        let (body, item) = if reasoning {
            (&mut self.reasoning, &mut self.reasoning_item)
        } else {
            (&mut self.content, &mut self.message_item)
        };
        let item_index = *item.get_or_insert_with(|| {
            let index = self.next_item;
            self.next_item += 1;
            index
        });
        body.push_str(&text);
        self.events.push(if reasoning {
            SemanticEvent::ReasoningDelta { item_index, text }
        } else {
            SemanticEvent::OutputTextDelta { item_index, text }
        });
    }

    fn ernie55_push(&mut self, id: u32, bytes: &[u8]) -> Step {
        use crate::ernie55_chat::{ArgumentMode, Control, StreamEvent};
        let arguments = ArgumentMode::Schema(&self.cfg.tools);
        let events = self.ernie55.as_mut().expect("ERNIE parser").push_with_mode(id, bytes, arguments);
        let events = match events {
            Ok(events) => events,
            Err(error) => {
                if self.errors.last() != Some(&error) { self.errors.push(error); }
                return Step::Continue;
            }
        };
        if id == Control::ThinkOpen as u32 {
            self.open_seg(SegBuilder::Reasoning);
            self.mode = Mode::Reasoning;
        } else if id == Control::CallOpen as u32 {
            self.open_seg(SegBuilder::ToolCall);
            self.mode = Mode::Call;
        }
        if !self.cfg.dialect.ids.stop.contains(&id) {
            if self.mode == Mode::AfterCall {
                self.loose.push(id);
            } else {
                self.record(id);
            }
        }
        for event in events {
            match event {
                StreamEvent::Reasoning(text) => self.ernie55_text(text, true),
                StreamEvent::Content(text) => self.ernie55_text(text, false),
                StreamEvent::End => {}
                StreamEvent::ToolCall(call) if self.cfg.tools_enabled
                    && (self.cfg.parallel_tool_calls || self.calls.is_empty()) =>
                {
                    let item_index = self.next_item;
                    self.next_item += 1;
                    let call_id = format!("{}_{}", self.cfg.call_id_prefix, self.calls.len());
                    let arguments_json = canonical_json(&Value::Object(call.arguments));
                    let name = call.name;
                    self.events.push(SemanticEvent::ToolCallAdded { item_index, call_id: call_id.clone(), name: name.clone() });
                    self.events.push(SemanticEvent::ToolCallArgsDelta { item_index, call_id: call_id.clone(), delta: arguments_json.clone() });
                    self.events.push(SemanticEvent::ToolCallDone { item_index, call_id: call_id.clone(), name: name.clone(), arguments_json: arguments_json.clone() });
                    let item = ToolCallItem { call_id, name, arguments_json };
                    match self.segs.last_mut() {
                        Some((SegBuilder::ToolCall, _, slot @ None)) => *slot = Some(item.clone()),
                        _ => self.segs.push((SegBuilder::ToolCall, Vec::new(), Some(item.clone()))),
                    }
                    self.calls.push(item);
                }
                StreamEvent::ToolCall(_) => {}
            }
        }
        if id == Control::ThinkClose as u32 {
            self.mode = Mode::Content;
            self.open_seg(SegBuilder::Content);
        } else if id == Control::CallClose as u32 {
            self.mode = Mode::AfterCall;
        }
        if !self.cfg.parallel_tool_calls && !self.calls.is_empty() {
            self.mode = Mode::Done;
            Step::StopAfterFirstCall
        } else {
            Step::Continue
        }
    }

    fn inkling2_push(&mut self, id: u32, bytes: &[u8]) -> Step {
        let dialect = &self.cfg.dialect;
        let ids = &dialect.ids;
        let extra = dialect.inkling2_ids();
        if ids.stop.contains(&id) {
            self.inkling2_finish_frame();
            self.inkling2_stop = Some(id);
            self.mode = Mode::Done;
        } else if Some(id) == ids.role_assistant {
            self.inkling2_finish_frame();
            self.inkling2 = Inkling2Frame::Header(String::new());
            self.loose.push(id);
        } else if id == ids.tool_close {
            let tail = self.text_utf8.finish();
            self.inkling2_text(&tail);
            match std::mem::take(&mut self.inkling2) {
                Inkling2Frame::Tool(call) => {
                    self.record(id);
                    return self.inkling2_complete_call(call);
                }
                Inkling2Frame::Reasoning | Inkling2Frame::Text => self.record(id),
                _ => self.loose.clear(),
            }
        } else if matches!(self.inkling2, Inkling2Frame::Header(_))
            && (id == ids.think_open || id == extra.text || id == ids.tool_open || id == extra.tool_text)
        {
            let Inkling2Frame::Header(mut name) = std::mem::take(&mut self.inkling2) else {
                unreachable!()
            };
            name.push_str(&self.text_utf8.finish());
            let (frame, kind) = if id == ids.think_open {
                (Inkling2Frame::Reasoning, SegBuilder::Reasoning)
            } else if id == extra.text {
                (Inkling2Frame::Text, SegBuilder::Content)
            } else {
                let plain_text = id == extra.tool_text;
                let prefix = (!plain_text && self.inkling2_tool_enabled(&name)).then(|| inkling2_call_head(&name));
                (Inkling2Frame::Tool(Inkling2Invocation {
                    name, body: String::new(), prefix, streamed: None, plain_text,
                }), SegBuilder::ToolCall)
            };
            self.inkling2 = frame;
            self.open_seg(kind);
            self.record(id);
        } else if !ids.is_control(id) && !matches!(self.inkling2, Inkling2Frame::Between) {
            if matches!(self.inkling2, Inkling2Frame::Header(_)) {
                self.loose.push(id);
            } else {
                self.record(id);
            }
            let text = self.text_utf8.push(bytes);
            self.inkling2_text(&text);
        } else if !matches!(self.inkling2, Inkling2Frame::Between) {
            self.inkling2_finish_frame();
        }
        Step::Continue
    }

    fn inkling2_text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let (body, item, reasoning) = match &mut self.inkling2 {
            Inkling2Frame::Between => return,
            Inkling2Frame::Header(name) => {
                name.push_str(text);
                return;
            }
            Inkling2Frame::Tool(call) => {
                call.body.push_str(text);
                if let Some(prefix) = &call.prefix {
                    if call.body.as_bytes().get(prefix.len()) == Some(&b'{') && call.body.starts_with(prefix) {
                        let item_index = self.next_item;
                        self.next_item += 1;
                        let call_id = format!("{}_{}", self.cfg.call_id_prefix, self.inkling2_call_index);
                        self.inkling2_call_index += 1;
                        self.events.push(SemanticEvent::ToolCallAdded {
                            item_index, call_id: call_id.clone(), name: call.name.clone(),
                        });
                        call.streamed = Some(Inkling2Arguments {
                            item_index, call_id, start: prefix.len(), scanned: prefix.len(),
                            depth: 0, quoted: false, escaped: false, complete: false,
                        });
                        call.prefix = None;
                    } else if call.body.len() > prefix.len() || !prefix.starts_with(&call.body) {
                        call.prefix = None;
                    }
                }
                if let Some(arguments) = &mut call.streamed {
                    let range = arguments.scan(&call.body);
                    if !range.is_empty() {
                        self.events.push(SemanticEvent::ToolCallArgsDelta {
                            item_index: arguments.item_index,
                            call_id: arguments.call_id.clone(),
                            delta: call.body[range].into(),
                        });
                    }
                }
                return;
            }
            Inkling2Frame::Reasoning => (&mut self.reasoning, &mut self.reasoning_item, true),
            Inkling2Frame::Text => (&mut self.content, &mut self.message_item, false),
        };
        let item_index = *item.get_or_insert_with(|| {
            let index = self.next_item;
            self.next_item += 1;
            index
        });
        body.push_str(text);
        let text = text.to_owned();
        self.events.push(if reasoning {
            SemanticEvent::ReasoningDelta { item_index, text }
        } else {
            SemanticEvent::OutputTextDelta { item_index, text }
        });
    }

    fn inkling2_finish_frame(&mut self) {
        let tail = self.text_utf8.finish();
        self.inkling2_text(&tail);
        match std::mem::take(&mut self.inkling2) {
            Inkling2Frame::Tool(call) => {
                self.errors.push(format!("Inkling 2 tool call {} ended before <|end_message|>", call.name));
                self.segs.pop();
            }
            Inkling2Frame::Reasoning => self.segs.retain(|(kind, _, _)| !matches!(kind, SegBuilder::Reasoning)),
            Inkling2Frame::Text => self.segs.retain(|(kind, _, _)| !matches!(kind, SegBuilder::Content)),
            _ => {}
        }
        self.loose.clear();
    }

    fn inkling2_tool_enabled(&self, name: &str) -> bool {
        self.cfg.tools_enabled && !name.is_empty()
            && (self.cfg.tools.is_empty() || self.cfg.tools.iter().any(|tool| tool.name == name))
    }

    fn inkling2_complete_call(&mut self, call: Inkling2Invocation) -> Step {
        if !self.cfg.tools_enabled {
            return Step::Continue;
        }
        let Inkling2Invocation { name, body, plain_text, streamed, .. } = call;
        let arguments = if plain_text {
            Some(serde_json::json!({ "text": body }))
        } else {
            #[derive(serde::Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Invocation {
                name: String,
                args: serde_json::Map<String, Value>,
            }
            serde_json::from_str::<Invocation>(&body).ok()
                .filter(|call| call.name == name)
                .map(|call| Value::Object(call.args))
        };
        let Some(arguments) = arguments.filter(|_| self.inkling2_tool_enabled(&name)) else {
            self.errors.push(format!("invalid Inkling 2 invocation for {name:?}"));
            return Step::Continue;
        };
        let (item_index, call_id, arguments_json) = match streamed {
            Some(args) => (args.item_index, args.call_id, body[args.start..args.scanned].to_owned()),
            None => {
                let item_index = self.next_item;
                self.next_item += 1;
                let call_id = format!("{}_{}", self.cfg.call_id_prefix, self.inkling2_call_index);
                self.inkling2_call_index += 1;
                let arguments = canonical_json(&arguments);
                self.events.push(SemanticEvent::ToolCallAdded {
                    item_index, call_id: call_id.clone(), name: name.clone(),
                });
                self.events.push(SemanticEvent::ToolCallArgsDelta {
                    item_index, call_id: call_id.clone(), delta: arguments.clone(),
                });
                (item_index, call_id, arguments)
            }
        };
        self.events.push(SemanticEvent::ToolCallDone {
            item_index, call_id: call_id.clone(), name: name.clone(), arguments_json: arguments_json.clone(),
        });
        let item = ToolCallItem { call_id, name, arguments_json };
        self.segs.last_mut().expect("Inkling 2 tool segment").2 = Some(item.clone());
        self.calls.push(item);
        if self.cfg.parallel_tool_calls {
            Step::Continue
        } else {
            self.mode = Mode::Done;
            Step::StopAfterFirstCall
        }
    }

    fn mistral5_push(&mut self, id: u32, bytes: &[u8]) -> Step {
        let ids = self.cfg.dialect.ids.clone();
        let m5 = *self.cfg.dialect.mistral5_ids();

        if id == m5.eos || ids.stop.contains(&id) {
            self.flush_text();
            return Step::Continue;
        }
        if id == ids.think_open
            && matches!(self.mode, Mode::Content | Mode::AfterCall)
            && self.content.trim().is_empty()
            && self.calls.is_empty()
            && self.mistral5_call.is_none()
        {
            self.flush_text();
            if self.content.trim().is_empty() {
                self.content.clear();
                self.held_space.clear();
                self.loose.clear();
                if self.reasoning.is_empty() {
                    self.segs.clear();
                }
                self.mode = Mode::Reasoning;
                self.open_seg(SegBuilder::Reasoning);
                self.record(id);
                return Step::Continue;
            }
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
            && matches!(self.mode, Mode::Reasoning | Mode::Content | Mode::AfterCall | Mode::Call)
        {
            if let Some(prev) = self.mistral5_call.take() {
                self.errors.push(format!(
                    "Mistral 5 tool call {} interrupted by another [TOOL_CALLS]",
                    if prev.name.is_empty() { "<unnamed>" } else { prev.name.as_str() }
                ));
            }
            self.flush_text();
            self.held_space.clear();
            self.open_seg(SegBuilder::ToolCall);
            self.record(id);
            self.mistral5_call = Some(Mistral5Call::new());
            self.mode = Mode::Call;
            return Step::Continue;
        }
        if self.mode == Mode::Call {
            self.record(id);
            if m5.tool_call_id == Some(id) {
                if let Some(call) = self.mistral5_call.as_mut() {
                    if call.stage == Mistral5Stage::Name {
                        let tail = call.utf8.finish();
                        call.name.push_str(&tail);
                        call.explicit_call_id = Some(String::new());
                        call.stage = Mistral5Stage::CallId;
                    } else {
                        call.broken.get_or_insert_with(|| "unexpected [CALL_ID]".into());
                    }
                }
                return Step::Continue;
            }
            if id == m5.tool_args {
                let mut added_event = None;
                if let Some(call) = self.mistral5_call.as_mut() {
                    match call.stage {
                        Mistral5Stage::Name => {
                            let tail = call.utf8.finish();
                            call.name.push_str(&tail);
                        }
                        Mistral5Stage::CallId => {
                            let tail = call.utf8.finish();
                            if let Some(cid) = call.explicit_call_id.as_mut() {
                                cid.push_str(&tail);
                            }
                        }
                        Mistral5Stage::Args => {
                            call.broken.get_or_insert_with(|| "unexpected [ARGS]".into());
                            return Step::Continue;
                        }
                    }
                    let name = call.name.trim().to_owned();
                    let known = self.cfg.tools.is_empty()
                        || self.cfg.tools.iter().any(|tool| tool.name == name);
                    if name.is_empty() || !known {
                        call.broken.get_or_insert_with(|| format!("unknown tool `{name}`"));
                    } else {
                        let call_id = call
                            .explicit_call_id
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned)
                            .unwrap_or_else(|| format!("{}_{}", self.cfg.call_id_prefix, self.calls.len()));
                        let item_index = self.next_item;
                        self.next_item += 1;
                        call.name = name.clone();
                        call.call_id = call_id.clone();
                        call.item_index = item_index;
                        call.stage = Mistral5Stage::Args;
                        added_event = Some(SemanticEvent::ToolCallAdded {
                            item_index,
                            call_id,
                            name,
                        });
                    }
                }
                if let Some(event) = added_event {
                    self.events.push(event);
                }
                return Step::Continue;
            }
            if ids.is_control(id) {
                if let Some(call) = self.mistral5_call.as_mut() {
                    call.broken
                        .get_or_insert_with(|| format!("unexpected control token {id} inside tool call"));
                }
                return Step::Continue;
            }
            return self.mistral5_call_bytes(bytes);
        }

        let control = ids.is_control(id);
        if self.mode == Mode::AfterCall {
            let text = if control { String::new() } else { self.text_utf8.push(bytes) };
            if text.chars().all(char::is_whitespace) {
                self.loose.push(id);
                self.held_space.push_str(&text);
                return Step::Continue;
            }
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

    fn mistral5_call_bytes(&mut self, bytes: &[u8]) -> Step {
        let mut delta_event = None;
        let mut finished_call = None;
        let mut trailing_text = String::new();
        let mut trailing_utf8 = Utf8Pending::default();

        if let Some(call) = self.mistral5_call.as_mut() {
            if call.broken.is_some() {
                return Step::Continue;
            }
            let text = call.utf8.push(bytes);
            if text.is_empty() {
                return Step::Continue;
            }
            match call.stage {
                Mistral5Stage::Name => call.name.push_str(&text),
                Mistral5Stage::CallId => {
                    if let Some(cid) = call.explicit_call_id.as_mut() {
                        cid.push_str(&text);
                    }
                }
                Mistral5Stage::Args => {
                    let mut consumed = 0usize;
                    let mut start_in_text = None;
                    let mut completed = false;
                    for (idx, ch) in text.char_indices() {
                        let next_idx = idx + ch.len_utf8();
                        if !call.started {
                            if ch.is_whitespace() {
                                continue;
                            }
                            if ch != '{' {
                                call.broken
                                    .get_or_insert_with(|| "tool arguments must start with '{'".into());
                                break;
                            }
                            call.started = true;
                            call.depth = 1;
                            start_in_text = Some(idx);
                            consumed = next_idx;
                            continue;
                        }
                        if start_in_text.is_none() {
                            start_in_text = Some(idx);
                        }
                        consumed = next_idx;
                        if call.quoted {
                            if call.escaped {
                                call.escaped = false;
                            } else if ch == '\\' {
                                call.escaped = true;
                            } else if ch == '"' {
                                call.quoted = false;
                            }
                        } else {
                            match ch {
                                '"' => call.quoted = true,
                                '{' => call.depth += 1,
                                '}' => {
                                    call.depth -= 1;
                                    if call.depth == 0 {
                                        completed = true;
                                        break;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    if call.broken.is_none()
                        && let Some(start) = start_in_text
                        && consumed > start
                    {
                        let slice = &text[start..consumed];
                        call.args.push_str(slice);
                        delta_event = Some(SemanticEvent::ToolCallArgsDelta {
                            item_index: call.item_index,
                            call_id: call.call_id.clone(),
                            delta: slice.to_owned(),
                        });
                    }
                    if completed && call.broken.is_none() {
                        if consumed < text.len() {
                            trailing_text.push_str(&text[consumed..]);
                        }
                        trailing_utf8 = std::mem::take(&mut call.utf8);
                        finished_call = Some((
                            call.item_index,
                            call.call_id.clone(),
                            call.name.clone(),
                            call.args.clone(),
                        ));
                    }
                }
            }
        }

        if let Some(event) = delta_event {
            self.events.push(event);
        }
        if let Some((item_index, call_id, name, arguments_json)) = finished_call {
            self.mistral5_call = None;
            let valid = match serde_json::from_str::<Value>(&arguments_json) {
                Ok(Value::Object(_)) => {
                    self.events.push(SemanticEvent::ToolCallDone {
                        item_index,
                        call_id: call_id.clone(),
                        name: name.clone(),
                        arguments_json: arguments_json.clone(),
                    });
                    let item = ToolCallItem {
                        call_id,
                        name,
                        arguments_json,
                    };
                    if let Some((_, _, slot)) = self.segs.last_mut() {
                        *slot = Some(item.clone());
                    }
                    self.calls.push(item);
                    true
                }
                _ => {
                    self.errors.push(format!(
                        "Mistral 5 tool call {name} produced invalid JSON arguments"
                    ));
                    false
                }
            };
            if valid && !self.cfg.parallel_tool_calls {
                self.mode = Mode::Done;
                return Step::StopAfterFirstCall;
            }
            self.mode = Mode::AfterCall;
            self.text_utf8 = trailing_utf8;
            if !trailing_text.is_empty() {
                if trailing_text.chars().all(char::is_whitespace) {
                    self.held_space.push_str(&trailing_text);
                } else {
                    self.mode = Mode::Content;
                    self.open_seg(SegBuilder::Content);
                    self.emit_visible(&trailing_text);
                }
            }
            return Step::Continue;
        }
        Step::Continue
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
            let xml_scalars = if matches!(self.cfg.dialect.kind, DialectKind::Qwen4 | DialectKind::Qwen38) {
                XmlScalars {
                    boolean: types.contains(&"boolean"),
                    integer: types.contains(&"integer"),
                    number: types.contains(&"number"),
                    compact: !types.is_empty()
                        && types.iter().all(|&kind| matches!(kind, "boolean" | "integer" | "number" | "null")),
                }
            } else {
                XmlScalars::default()
            };
            ValueKind::Held {
                string_allowed: types.is_empty() || types.contains(&"string"),
                require_json: false,
                xml_scalars,
            }
        }
    }

    fn open_value(&mut self, key: String) {
        let kind = self.value_kind(&key);
        self.open_value_with_kind(key, kind);
    }

    fn open_value_with_kind(&mut self, key: String, kind: ValueKind) {
        let duplicate = self.call.as_ref().expect("open call").keys.contains(&key);
        if duplicate {
            self.break_call(format!("duplicate argument `{key}`"));
            return;
        }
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
            ValueKind::Held { string_allowed, require_json, xml_scalars } => {
                let text = call.value.trim();
                match serde_json::from_str::<Value>(text) {
                    Ok(value) if require_json || string_allowed || !value.is_string() => value.to_string(),
                    _ if !require_json && string_allowed => json_string(&call.value),
                    _ => {
                        let Some(value) = (!require_json).then(|| xml_scalars.normalize(text)).flatten() else {
                            let why = format!("argument `{}` is not valid JSON for its schema", call.key);
                            self.break_call(why);
                            return;
                        };
                        value.to_owned()
                    }
                }
            }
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
                    // Scalar-only values can also use a closing tag on the same line.
                    let terminator = match (framing, call.value_kind) {
                        (QwenFraming::Function, ValueKind::Held { xml_scalars: XmlScalars { compact: true, .. }, .. })
                        | (QwenFraming::Invoke { .. }, _) => INVOKE_VALUE_END,
                        (QwenFraming::Function, _) => QWEN_VALUE_END,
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
        // GLM: a call without arguments closes straight from the name.
        if self.cfg.dialect.kind == DialectKind::Glm53 || self.cfg.dialect.kind == DialectKind::Bailing {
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
                DialectKind::Glm53 | DialectKind::Bailing => call.stage == CallStage::BetweenArgs,
                DialectKind::Qwen4 | DialectKind::Qwen38 => call.stage == CallStage::AfterFunction
                    || (call.framing == QwenFraming::Function
                        && call.stage == CallStage::BetweenArgs
                        && call.buf.trim().is_empty()),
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

    // -- DeepSeek-V4.1 DSML streaming parser ---------------------------------------------

    fn flush_dsml_ids_to_current(&mut self) {
        if self.dsml_pending_ids.is_empty() {
            return;
        }
        let ids = std::mem::take(&mut self.dsml_pending_ids);
        for id in ids {
            self.record(id);
        }
    }

    fn dsml_emit_prose(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        if self.mode == Mode::AfterCall {
            if text.chars().all(char::is_whitespace) {
                self.held_space.push_str(text);
                self.loose.extend(std::mem::take(&mut self.dsml_pending_ids));
                return;
            }
            self.mode = Mode::Content;
            self.open_seg(SegBuilder::Content);
        }
        self.flush_dsml_ids_to_current();
        self.dsml_prose.note_emitted(text);
        self.emit_visible(text);
    }

    fn enter_dsml_calls(&mut self) {
        self.held_space.clear();
        self.open_seg(SegBuilder::ToolCall);
        self.flush_dsml_ids_to_current();
        self.dsml_calls_open = true;
        self.dsml_call_buf = std::mem::take(&mut self.dsml_buf);
        self.mode = Mode::Call;
    }

    fn dsml_push(&mut self, id: u32, bytes: &[u8]) -> Step {
        let ids = self.cfg.dialect.ids.clone();
        if self.mode == Mode::Call {
            if ids.is_control(id) {
                if self.call.is_some() {
                    self.record(id);
                    self.break_call(format!("unexpected control token {id} inside a DSML tool call"));
                } else {
                    self.loose.push(id);
                    self.errors.push(format!("unexpected control token {id} inside DSML envelope"));
                }
                return Step::Continue;
            }
            if self.call.is_some() {
                self.record(id);
                let text = self.text_utf8.push(bytes);
                let call = self.call.as_mut().expect("open call");
                call.buf.push_str(&text);
            } else {
                self.loose.push(id);
                let text = self.text_utf8.push(bytes);
                self.dsml_call_buf.push_str(&text);
            }
            let step = self.dsml_call_loop();
            if step == Step::StopAfterFirstCall {
                return Step::StopAfterFirstCall;
            }
            if !self.dsml_calls_open && !self.dsml_buf.is_empty() {
                return self.dsml_text_loop();
            }
            return Step::Continue;
        }

        if id == ids.think_open
            && matches!(self.mode, Mode::Content | Mode::AfterCall)
            && self.content.is_empty()
            && self.calls.is_empty()
            && self.call.is_none()
        {
            let leftover = std::mem::take(&mut self.dsml_buf);
            self.dsml_emit_prose(&leftover);
            self.flush_dsml_ids_to_current();
            self.mode = Mode::Reasoning;
            self.open_seg(SegBuilder::Reasoning);
            self.record(id);
            return Step::Continue;
        }
        if id == ids.think_close && self.mode == Mode::Reasoning {
            let leftover = std::mem::take(&mut self.dsml_buf);
            self.flush_dsml_ids_to_current();
            self.emit_reasoning(&leftover);
            self.record(id);
            self.mode = Mode::Content;
            self.open_seg(SegBuilder::Content);
            return Step::Continue;
        }
        if ids.is_control(id) {
            self.flush_dsml_ids_to_current();
            self.record(id);
            return Step::Continue;
        }

        self.dsml_pending_ids.push(id);
        let text = self.text_utf8.push(bytes);
        self.dsml_buf.push_str(&text);
        self.dsml_text_loop()
    }

    fn dsml_text_loop(&mut self) -> Step {
        while !self.dsml_buf.is_empty() {
            if self.mode == Mode::Reasoning {
                let Some(lt) = self.dsml_buf.find('<') else {
                    let text = std::mem::take(&mut self.dsml_buf);
                    self.flush_dsml_ids_to_current();
                    self.emit_reasoning(&text);
                    break;
                };
                if lt > 0 {
                    let prefix = self.dsml_buf[..lt].to_owned();
                    self.dsml_buf.drain(..lt);
                    self.flush_dsml_ids_to_current();
                    self.emit_reasoning(&prefix);
                }
                if self.dsml_buf.starts_with("</think>") {
                    self.dsml_buf.drain(.."</think>".len());
                    self.flush_dsml_ids_to_current();
                    self.mode = Mode::Content;
                    self.open_seg(SegBuilder::Content);
                    continue;
                }
                if "</think>".starts_with(&self.dsml_buf) {
                    break;
                }
                self.dsml_buf.drain(..1);
                self.flush_dsml_ids_to_current();
                self.emit_reasoning("<");
                continue;
            }

            if self.mode == Mode::AfterCall && self.dsml_buf.chars().all(char::is_whitespace) {
                let ws = std::mem::take(&mut self.dsml_buf);
                self.held_space.push_str(&ws);
                self.loose.extend(std::mem::take(&mut self.dsml_pending_ids));
                break;
            }

            if self.dsml_prose.cdata {
                if let Some(close) = self.dsml_buf.find("]]>") {
                    let end = close + 3;
                    let chunk = self.dsml_buf[..end].to_owned();
                    self.dsml_buf.drain(..end);
                    self.dsml_prose.cdata = false;
                    self.dsml_emit_prose(&chunk);
                    continue;
                }
                let mut keep = 0;
                for len in (1..3).rev() {
                    if self.dsml_buf.len() >= len
                        && self.dsml_buf.is_char_boundary(self.dsml_buf.len() - len)
                        && "]]>".starts_with(&self.dsml_buf[self.dsml_buf.len() - len..])
                    {
                        keep = len;
                        break;
                    }
                }
                let emit = self.dsml_buf[..self.dsml_buf.len() - keep].to_owned();
                self.dsml_buf.drain(..emit.len());
                self.dsml_emit_prose(&emit);
                break;
            }

            if self.dsml_prose.code.is_some() {
                let (fence_ch, _, fenced) = self.dsml_prose.code.unwrap();
                if let Some(pos) = self.dsml_buf.find(fence_ch) {
                    if pos > 0 {
                        let chunk = self.dsml_buf[..pos].to_owned();
                        self.dsml_buf.drain(..pos);
                        self.dsml_emit_prose(&chunk);
                    }
                    let run_len = self.dsml_buf.bytes().take_while(|&b| b == fence_ch as u8).count();
                    if run_len == self.dsml_buf.len() {
                        break;
                    }
                    let at_indent = self.dsml_prose.indent >= 0;
                    let run = self.dsml_buf[..run_len].to_owned();
                    if fenced && at_indent {
                        // Fenced closer must reach newline before exiting fenced block.
                        let after = &self.dsml_buf[run_len..];
                        let ws_only = after.trim_start_matches([' ', '\t', '\r']);
                        if ws_only.is_empty() {
                            break;
                        }
                        if ws_only.starts_with('\n') {
                            self.dsml_prose.handle_run(fence_ch, run_len, true);
                        }
                    } else if !fenced {
                        self.dsml_prose.handle_run(fence_ch, run_len, at_indent);
                    }
                    self.dsml_buf.drain(..run_len);
                    self.dsml_emit_prose(&run);
                    continue;
                }
                let text = std::mem::take(&mut self.dsml_buf);
                self.dsml_emit_prose(&text);
                break;
            }

            let trigger = self.dsml_buf.find(['<', '`', '~']);
            let Some(pos) = trigger else {
                let text = std::mem::take(&mut self.dsml_buf);
                self.dsml_emit_prose(&text);
                break;
            };
            if pos > 0 {
                let prefix = self.dsml_buf[..pos].to_owned();
                self.dsml_buf.drain(..pos);
                self.dsml_emit_prose(&prefix);
            }

            let first = self.dsml_buf.chars().next().unwrap();
            if first == '`' || first == '~' {
                if first == '`' && self.dsml_prose.escaped {
                    self.dsml_buf.drain(..1);
                    self.dsml_emit_prose("`");
                    continue;
                }
                let run_len = self.dsml_buf.bytes().take_while(|&b| b == first as u8).count();
                if run_len == self.dsml_buf.len() {
                    break;
                }
                let at_indent = self.dsml_prose.indent >= 0;
                self.dsml_prose.handle_run(first, run_len, at_indent);
                let run = self.dsml_buf[..run_len].to_owned();
                self.dsml_buf.drain(..run_len);
                self.dsml_emit_prose(&run);
                continue;
            }

            if self.content.is_empty() && self.calls.is_empty() && self.call.is_none() {
                if self.dsml_buf.starts_with("<think>") {
                    self.dsml_buf.drain(..7);
                    self.flush_dsml_ids_to_current();
                    self.mode = Mode::Reasoning;
                    self.open_seg(SegBuilder::Reasoning);
                    continue;
                }
                if "<think>".starts_with(&self.dsml_buf) {
                    break;
                }
            }

            if self.cfg.tools_enabled {
                if self.dsml_buf.starts_with(DSML_CALLS_OPEN) {
                    self.dsml_buf.drain(..DSML_CALLS_OPEN.len());
                    self.enter_dsml_calls();
                    let step = self.dsml_call_loop();
                    if step == Step::StopAfterFirstCall {
                        return Step::StopAfterFirstCall;
                    }
                    if self.dsml_calls_open {
                        break;
                    }
                    continue;
                }
                if DSML_CALLS_OPEN.starts_with(&self.dsml_buf) {
                    break;
                }
                if self.dsml_buf.starts_with("<![CDATA[") {
                    self.dsml_prose.cdata = true;
                    self.dsml_buf.drain(..9);
                    self.dsml_emit_prose("<![CDATA[");
                    continue;
                }
                if "<![CDATA[".starts_with(&self.dsml_buf) {
                    break;
                }
                match dsml_check_orphan(&self.dsml_buf) {
                    OrphanMatch::Complete(end) => {
                        self.dsml_buf.drain(..end);
                        self.orphan_removed += 1;
                        self.dsml_prose.indent = -1;
                        self.flush_dsml_ids_to_current();
                        continue;
                    }
                    OrphanMatch::Partial => break,
                    OrphanMatch::Mismatch => {}
                }
                if "<｜DSML｜".starts_with(&self.dsml_buf) || "</｜DSML｜".starts_with(&self.dsml_buf) {
                    break;
                }
            }

            self.dsml_buf.drain(..1);
            self.dsml_emit_prose("<");
        }
        Step::Continue
    }

    fn dsml_call_loop(&mut self) -> Step {
        loop {
            if self.call.is_some() {
                let broken_end = {
                    let call = self.call.as_ref().expect("open call");
                    if call.broken.is_some() {
                        Some(call.buf.find(DSML_INVOKE_CLOSE).map(|end| {
                            call.buf[end + DSML_INVOKE_CLOSE.len()..].to_owned()
                        }))
                    } else {
                        None
                    }
                };
                if let Some(found) = broken_end {
                    let Some(rest) = found else {
                        return Step::Continue;
                    };
                    let failed = self.call.take().expect("open call");
                    let why = failed.broken.unwrap_or_else(|| "malformed DSML tool call".into());
                    self.errors.push(format!("tool call {}: {why}", failed.call_id));
                    self.dsml_call_buf = rest;
                    continue;
                }
                let stage = self.call.as_ref().expect("open call").stage.clone();
                match stage {
                    CallStage::BetweenArgs => {
                        let trimmed = self.call.as_ref().expect("open call").buf.trim_start().to_owned();
                        if trimmed.is_empty() {
                            self.call.as_mut().expect("open call").buf.clear();
                            return Step::Continue;
                        }
                        if let Some(rest) = trimmed.strip_prefix(DSML_INVOKE_CLOSE) {
                            self.dsml_call_buf = rest.to_owned();
                            let keys_empty = {
                                let call = self.call.as_mut().expect("open call");
                                call.buf.clear();
                                call.keys.is_empty()
                            };
                            let closing = if keys_empty { "{}" } else { "}" }.to_owned();
                            self.args_delta(closing);
                            let finished = self.call.take().expect("open call");
                            let name = finished.name.expect("added call has a name");
                            debug_assert!(
                                serde_json::from_str::<Value>(&finished.arguments).is_ok_and(|v| v.is_object())
                            );
                            self.events.push(SemanticEvent::ToolCallDone {
                                item_index: finished.item_index,
                                call_id: finished.call_id.clone(),
                                name: name.clone(),
                                arguments_json: finished.arguments.clone(),
                            });
                            let item = ToolCallItem {
                                call_id: finished.call_id,
                                name,
                                arguments_json: finished.arguments,
                            };
                            if let Some(last) = self.segs.last_mut() {
                                last.2 = Some(item.clone());
                            }
                            self.calls.push(item);
                            if !self.cfg.parallel_tool_calls {
                                self.dsml_calls_open = false;
                                self.mode = Mode::Done;
                                return Step::StopAfterFirstCall;
                            }
                            continue;
                        }
                        if DSML_INVOKE_CLOSE.starts_with(&trimmed) {
                            self.call.as_mut().expect("open call").buf = trimmed;
                            return Step::Continue;
                        }
                        match parse_dsml_param_tag(&trimmed) {
                            Ok(Some((key, is_string, rest))) => {
                                let key = key.trim().to_owned();
                                self.call.as_mut().expect("open call").buf = rest.to_owned();
                                let kind = if is_string {
                                    ValueKind::String
                                } else {
                                    ValueKind::Held {
                                        string_allowed: true,
                                        require_json: true,
                                        xml_scalars: XmlScalars::default(),
                                    }
                                };
                                self.open_value_with_kind(key, kind);
                            }
                            Ok(None) => {
                                self.call.as_mut().expect("open call").buf = trimmed;
                                return Step::Continue;
                            }
                            Err(()) => {
                                self.break_call("malformed DSML parameter tag".into());
                            }
                        }
                    }
                    CallStage::Value { .. } => {
                        let buf = std::mem::take(&mut self.call.as_mut().expect("open call").buf);
                        if let Some(end) = buf.find(DSML_PARAM_CLOSE) {
                            let value = buf[..end].to_owned();
                            let rest = buf[end + DSML_PARAM_CLOSE.len()..].to_owned();
                            self.value_text(&value);
                            self.close_value();
                            if let Some(c) = self.call.as_mut() {
                                c.buf = rest;
                            }
                            continue;
                        }
                        let mut keep = 0;
                        for len in (1..DSML_PARAM_CLOSE.len()).rev() {
                            if buf.len() >= len
                                && buf.is_char_boundary(buf.len() - len)
                                && DSML_PARAM_CLOSE.starts_with(&buf[buf.len() - len..])
                            {
                                keep = len;
                                break;
                            }
                        }
                        let emit = buf[..buf.len() - keep].to_owned();
                        let held = buf[buf.len() - keep..].to_owned();
                        self.value_text(&emit);
                        if let Some(c) = self.call.as_mut() {
                            c.buf = held;
                        }
                        return Step::Continue;
                    }
                    _ => unreachable!("DSML call stages"),
                }
            } else {
                let trimmed = self.dsml_call_buf.trim_start().to_owned();
                if trimmed.is_empty() {
                    self.dsml_call_buf.clear();
                    return Step::Continue;
                }
                if let Some(rest) = trimmed.strip_prefix(DSML_CALLS_CLOSE) {
                    let rest = rest.to_owned();
                    self.dsml_call_buf.clear();
                    self.dsml_calls_open = false;
                    let loose = std::mem::take(&mut self.loose);
                    if !loose.is_empty()
                        && let Some((_, ids, _)) = self.segs.last_mut()
                    {
                        ids.extend(loose);
                    }
                    self.dsml_buf = rest;
                    self.mode = Mode::AfterCall;
                    return Step::Continue;
                }
                if DSML_CALLS_CLOSE.starts_with(&trimmed) {
                    self.dsml_call_buf = trimmed;
                    return Step::Continue;
                }
                match parse_attr_tag(&trimmed, DSML_INVOKE_OPEN, "name=") {
                    Ok(Some((name, rest))) => {
                        let name = name.trim().to_owned();
                        let rest = rest.to_owned();
                        self.dsml_call_buf.clear();
                        if self.segs.last().is_some_and(|(k, _, item)| matches!(k, SegBuilder::ToolCall) && item.is_some()) {
                            self.open_seg(SegBuilder::ToolCall);
                        } else if !self.loose.is_empty() {
                            let loose = std::mem::take(&mut self.loose);
                            if let Some((_, ids, _)) = self.segs.last_mut() {
                                ids.extend(loose);
                            }
                        }
                        let call_id = format!("{}_{}", self.cfg.call_id_prefix, self.calls.len());
                        self.call = Some(CallState {
                            stage: CallStage::BetweenArgs,
                            framing: QwenFraming::Invoke { wrapped: true },
                            utf8: Utf8Pending::default(),
                            buf: rest,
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
                        self.add_call(name);
                    }
                    Ok(None) => {
                        self.dsml_call_buf = trimmed;
                        return Step::Continue;
                    }
                    Err(()) => {
                        self.dsml_call_buf.clear();
                        self.errors.push("malformed DSML invoke header".into());
                        self.dsml_calls_open = false;
                        self.mode = Mode::AfterCall;
                        return Step::Continue;
                    }
                }
            }
        }
    }

    fn dsml_finish(&mut self) {
        if self.mode == Mode::Call {
            let tail = self.text_utf8.finish();
            if !tail.is_empty() {
                if let Some(call) = self.call.as_mut() {
                    call.buf.push_str(&tail);
                } else {
                    self.dsml_call_buf.push_str(&tail);
                }
            }
            let _ = self.dsml_call_loop();
            if self.call.is_none()
                && self.dsml_calls_open
                && !self.dsml_call_buf.trim().is_empty()
            {
                let leftover = std::mem::take(&mut self.dsml_call_buf);
                self.errors.push(format!("trailing incomplete DSML framing: {}", leftover.trim()));
            }
            if !self.dsml_calls_open && !self.dsml_buf.is_empty() {
                let _ = self.dsml_text_loop();
            }
            return;
        }
        let tail = self.text_utf8.finish();
        self.dsml_buf.push_str(&tail);
        let _ = self.dsml_text_loop();
        if !self.dsml_buf.is_empty() {
            let leftover = std::mem::take(&mut self.dsml_buf);
            match self.mode {
                Mode::Reasoning => {
                    self.flush_dsml_ids_to_current();
                    self.emit_reasoning(&leftover);
                }
                Mode::Content | Mode::AfterCall => {
                    self.dsml_emit_prose(&leftover);
                }
                _ => {}
            }
        } else {
            self.flush_dsml_ids_to_current();
        }
    }

    // -- Bailing / Ling-3.2 streaming parser ---------------------------------------------

    fn bailing_flush_ids(&mut self) {
        if self.bailing_pending_ids.is_empty() {
            return;
        }
        let ids = std::mem::take(&mut self.bailing_pending_ids);
        for id in ids {
            self.record(id);
        }
    }

    fn bailing_emit_text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        match self.mode {
            Mode::Reasoning => {
                self.bailing_flush_ids();
                self.emit_reasoning(text);
            }
            Mode::Content => {
                self.bailing_flush_ids();
                self.emit_visible(text);
            }
            Mode::AfterCall => {
                if text.chars().all(char::is_whitespace) {
                    self.held_space.push_str(text);
                    self.loose.extend(std::mem::take(&mut self.bailing_pending_ids));
                } else {
                    self.mode = Mode::Content;
                    self.open_seg(SegBuilder::Content);
                    self.bailing_flush_ids();
                    self.emit_visible(text);
                }
            }
            Mode::Call | Mode::Done => {}
        }
    }

    fn enter_bailing_call(&mut self, control_id: Option<u32>) {
        self.flush_text();
        self.held_space.clear();
        self.open_seg(SegBuilder::ToolCall);
        self.bailing_flush_ids();
        if let Some(id) = control_id {
            self.record(id);
        }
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
    }

    fn bailing_push(&mut self, id: u32, bytes: &[u8]) -> Step {
        if self.bailing_stopped {
            return Step::Continue;
        }
        let ids = self.cfg.dialect.ids.clone();
        if self.mode == Mode::Call {
            self.record(id);
            if id != u32::MAX && id == ids.tool_close {
                return self.close_call();
            }
            if id != u32::MAX && ids.is_control(id) {
                if ids.stop.contains(&id) || ids.turn_end == Some(id) {
                    self.bailing_stopped = true;
                    return Step::Continue;
                }
                self.glm_control_or_text(id, bytes);
                return Step::Continue;
            }
            let text = {
                let call = self.call.as_mut().expect("open call");
                call.utf8.push(bytes)
            };
            if !text.is_empty() {
                self.call.as_mut().expect("open call").buf.push_str(&text);
            }
            let step = self.bailing_call_loop();
            if step == Step::StopAfterFirstCall {
                return Step::StopAfterFirstCall;
            }
            if self.mode != Mode::Call && !self.bailing_stopped && !self.bailing_buf.is_empty() {
                return self.bailing_text_loop();
            }
            return Step::Continue;
        }

        if id != u32::MAX && (ids.stop.contains(&id) || ids.turn_end == Some(id)) {
            self.flush_text();
            self.bailing_flush_ids();
            self.record(id);
            self.bailing_stopped = true;
            return Step::Continue;
        }
        if id != u32::MAX
            && id == ids.think_open
            && self.mode == Mode::Content
            && self.content.is_empty()
            && self.calls.is_empty()
            && self.call.is_none()
        {
            self.flush_text();
            self.bailing_flush_ids();
            self.mode = Mode::Reasoning;
            self.open_seg(SegBuilder::Reasoning);
            self.record(id);
            return Step::Continue;
        }
        if id != u32::MAX && id == ids.think_close && self.mode == Mode::Reasoning {
            self.flush_text();
            self.bailing_flush_ids();
            self.record(id);
            self.mode = Mode::Content;
            self.open_seg(SegBuilder::Content);
            return Step::Continue;
        }
        if id != u32::MAX
            && id == ids.tool_open
            && self.cfg.tools_enabled
            && matches!(self.mode, Mode::Reasoning | Mode::Content | Mode::AfterCall)
        {
            self.enter_bailing_call(Some(id));
            return Step::Continue;
        }
        if id != u32::MAX && ids.is_control(id) {
            self.bailing_pending_ids.push(id);
            self.bailing_flush_ids();
            return Step::Continue;
        }

        let text = self.text_utf8.push(bytes);
        self.bailing_pending_ids.push(id);
        self.bailing_buf.push_str(&text);
        self.bailing_text_loop()
    }

    fn bailing_text_loop(&mut self) -> Step {
        const ROLE_END: &str = "<|role_end|>";
        const THINK_OPEN: &str = "<think>";
        const THINK_CLOSE: &str = "</think>";
        const TOOL_OPEN: &str = "<tool_call>";

        loop {
            if self.bailing_stopped {
                self.bailing_buf.clear();
                return Step::Continue;
            }
            if self.mode == Mode::Call {
                if !self.bailing_buf.is_empty() {
                    let carry = std::mem::take(&mut self.bailing_buf);
                    if let Some(call) = self.call.as_mut() {
                        call.buf.push_str(&carry);
                    }
                }
                let step = self.bailing_call_loop();
                if step == Step::StopAfterFirstCall {
                    return Step::StopAfterFirstCall;
                }
                if self.mode == Mode::Call {
                    return Step::Continue;
                }
                continue;
            }

            let Some(pos) = self.bailing_buf.find('<') else {
                let text = std::mem::take(&mut self.bailing_buf);
                self.bailing_emit_text(&text);
                break;
            };
            if pos > 0 {
                let prefix = self.bailing_buf[..pos].to_string();
                self.bailing_buf.drain(..pos);
                self.bailing_emit_text(&prefix);
            }

            if self.bailing_buf.starts_with(ROLE_END) {
                self.bailing_buf.clear();
                self.bailing_pending_ids.clear();
                self.bailing_stopped = true;
                return Step::Continue;
            }

            let allow_think_open = self.mode == Mode::Content
                && self.content.is_empty()
                && self.calls.is_empty()
                && self.call.is_none();
            if self.mode == Mode::Reasoning {
                if self.bailing_buf.starts_with(THINK_CLOSE) {
                    self.bailing_buf.drain(..THINK_CLOSE.len());
                    self.bailing_flush_ids();
                    self.mode = Mode::Content;
                    self.open_seg(SegBuilder::Content);
                    continue;
                }
                if self.cfg.tools_enabled && self.bailing_buf.starts_with(TOOL_OPEN) {
                    self.bailing_buf.drain(..TOOL_OPEN.len());
                    self.enter_bailing_call(None);
                    continue;
                }
            } else if matches!(self.mode, Mode::Content | Mode::AfterCall) {
                if allow_think_open && self.bailing_buf.starts_with(THINK_OPEN) {
                    self.bailing_buf.drain(..THINK_OPEN.len());
                    self.bailing_flush_ids();
                    self.mode = Mode::Reasoning;
                    self.open_seg(SegBuilder::Reasoning);
                    continue;
                }
                if self.cfg.tools_enabled && self.bailing_buf.starts_with(TOOL_OPEN) {
                    self.bailing_buf.drain(..TOOL_OPEN.len());
                    self.enter_bailing_call(None);
                    continue;
                }
            }

            let wait_partial = ROLE_END.starts_with(&self.bailing_buf)
                || (self.mode == Mode::Reasoning
                    && (THINK_CLOSE.starts_with(&self.bailing_buf)
                        || (self.cfg.tools_enabled && TOOL_OPEN.starts_with(&self.bailing_buf))))
                || (matches!(self.mode, Mode::Content | Mode::AfterCall)
                    && ((allow_think_open && THINK_OPEN.starts_with(&self.bailing_buf))
                        || (self.cfg.tools_enabled && TOOL_OPEN.starts_with(&self.bailing_buf))));
            if wait_partial {
                break;
            }

            self.bailing_buf.drain(..1);
            self.bailing_emit_text("<");
        }
        Step::Continue
    }

    fn bailing_call_loop(&mut self) -> Step {
        const TOOL_CLOSE: &str = "</tool_call>";
        const ARG_KEY_OPEN: &str = "<arg_key>";
        const ARG_KEY_CLOSE: &str = "</arg_key>";
        const ARG_VAL_OPEN: &str = "<arg_value>";
        const ARG_VAL_CLOSE: &str = "</arg_value>";
        const ROLE_END: &str = "<|role_end|>";

        loop {
            let Some(call) = self.call.as_ref() else {
                return Step::Continue;
            };
            if call.broken.is_some() {
                if let Some(end) = call.buf.find(TOOL_CLOSE) {
                    let rest = call.buf[end + TOOL_CLOSE.len()..].to_string();
                    let failed = self.call.take().expect("open call");
                    let why = failed.broken.unwrap_or_else(|| "malformed tool call".into());
                    self.errors.push(format!("tool call {}: {why}", failed.call_id));
                    self.mode = Mode::AfterCall;
                    if !rest.is_empty() {
                        self.bailing_buf.push_str(&rest);
                    }
                }
                return Step::Continue;
            }

            let stage = call.stage.clone();
            match stage {
                CallStage::Header => {
                    let buf = &self.call.as_ref().expect("open call").buf;
                    let key_pos = buf.find(ARG_KEY_OPEN).map(|p| (p, 0usize));
                    let close_pos = buf.find(TOOL_CLOSE).map(|p| (p, 1usize));
                    let stop_pos = buf.find(ROLE_END).map(|p| (p, 2usize));
                    let next = [key_pos, close_pos, stop_pos].into_iter().flatten().min_by_key(|x| x.0);
                    match next {
                        Some((pos, 0)) => {
                            let name = buf[..pos].trim().to_string();
                            let rest = buf[pos + ARG_KEY_OPEN.len()..].to_string();
                            self.call.as_mut().expect("open call").buf = rest;
                            self.add_call(name);
                            if let Some(c) = self.call.as_mut().filter(|c| c.broken.is_none()) {
                                c.stage = CallStage::Key;
                            }
                        }
                        Some((pos, 1)) => {
                            let name = buf[..pos].trim().to_string();
                            let rest = buf[pos + TOOL_CLOSE.len()..].to_string();
                            self.call.as_mut().expect("open call").buf.clear();
                            self.add_call(name);
                            if let Some(c) = self.call.as_mut().filter(|c| c.broken.is_none()) {
                                c.stage = CallStage::BetweenArgs;
                            }
                            let step = self.close_call();
                            if step == Step::StopAfterFirstCall {
                                return Step::StopAfterFirstCall;
                            }
                            if !rest.is_empty() {
                                self.bailing_buf.push_str(&rest);
                            }
                            return Step::Continue;
                        }
                        Some((_, 2)) => {
                            self.call.as_mut().expect("open call").buf.clear();
                            self.bailing_stopped = true;
                            self.break_call("tool call closed before </tool_call>".into());
                            return Step::Continue;
                        }
                        _ => return Step::Continue,
                    }
                }
                CallStage::Key => {
                    let buf = &self.call.as_ref().expect("open call").buf;
                    if let Some(pos) = buf.find(ARG_KEY_CLOSE) {
                        let key = buf[..pos].trim().to_string();
                        let rest = buf[pos + ARG_KEY_CLOSE.len()..].to_string();
                        let c = self.call.as_mut().expect("open call");
                        c.key = key;
                        c.buf = rest;
                        c.stage = CallStage::AwaitValue;
                    } else if buf.contains(ROLE_END) {
                        self.call.as_mut().expect("open call").buf.clear();
                        self.bailing_stopped = true;
                        self.break_call("unterminated <arg_key>".into());
                        return Step::Continue;
                    } else {
                        return Step::Continue;
                    }
                }
                CallStage::AwaitValue => {
                    let trimmed = self.call.as_ref().expect("open call").buf.trim_start().to_string();
                    if trimmed.is_empty() {
                        self.call.as_mut().expect("open call").buf.clear();
                        return Step::Continue;
                    }
                    if let Some(rest) = trimmed.strip_prefix(ARG_VAL_OPEN) {
                        let rest = rest.to_string();
                        let key = self.call.as_ref().expect("open call").key.clone();
                        self.call.as_mut().expect("open call").buf = rest;
                        self.open_value(key);
                    } else if trimmed.starts_with(ROLE_END) {
                        self.call.as_mut().expect("open call").buf.clear();
                        self.bailing_stopped = true;
                        self.break_call("missing <arg_value>".into());
                        return Step::Continue;
                    } else if ARG_VAL_OPEN.starts_with(&trimmed) || ROLE_END.starts_with(&trimmed) {
                        self.call.as_mut().expect("open call").buf = trimmed;
                        return Step::Continue;
                    } else {
                        self.break_call("unexpected text before <arg_value>".into());
                        return Step::Continue;
                    }
                }
                CallStage::Value { .. } => {
                    let buf = self.call.as_ref().expect("open call").buf.clone();
                    let close_pos = buf.find(ARG_VAL_CLOSE).map(|p| (p, 0usize));
                    let stop_pos = buf.find(ROLE_END).map(|p| (p, 1usize));
                    match [close_pos, stop_pos].into_iter().flatten().min_by_key(|x| x.0) {
                        Some((pos, 0)) => {
                            let val = buf[..pos].to_string();
                            let rest = buf[pos + ARG_VAL_CLOSE.len()..].to_string();
                            self.call.as_mut().expect("open call").buf = rest;
                            self.value_text(&val);
                            self.close_value();
                        }
                        Some((_, 1)) => {
                            self.call.as_mut().expect("open call").buf.clear();
                            self.bailing_stopped = true;
                            self.break_call("unterminated <arg_value>".into());
                            return Step::Continue;
                        }
                        _ => {
                            let mut keep = 0usize;
                            for delim in [ARG_VAL_CLOSE, ROLE_END] {
                                for len in (1..delim.len()).rev() {
                                    if len > keep
                                        && buf.len() >= len
                                        && buf.is_char_boundary(buf.len() - len)
                                        && delim.starts_with(&buf[buf.len() - len..])
                                    {
                                        keep = len;
                                        break;
                                    }
                                }
                            }
                            let emit = buf[..buf.len() - keep].to_string();
                            let held = buf[buf.len() - keep..].to_string();
                            self.value_text(&emit);
                            self.call.as_mut().expect("open call").buf = held;
                            return Step::Continue;
                        }
                    }
                }
                CallStage::BetweenArgs => {
                    let trimmed = self.call.as_ref().expect("open call").buf.trim_start().to_string();
                    if trimmed.is_empty() {
                        self.call.as_mut().expect("open call").buf.clear();
                        return Step::Continue;
                    }
                    if let Some(rest) = trimmed.strip_prefix(ARG_KEY_OPEN) {
                        let rest = rest.to_string();
                        let c = self.call.as_mut().expect("open call");
                        c.buf = rest;
                        c.stage = CallStage::Key;
                    } else if let Some(rest) = trimmed.strip_prefix(TOOL_CLOSE) {
                        let rest = rest.to_string();
                        self.call.as_mut().expect("open call").buf.clear();
                        let step = self.close_call();
                        if step == Step::StopAfterFirstCall {
                            return Step::StopAfterFirstCall;
                        }
                        if !rest.is_empty() {
                            self.bailing_buf.push_str(&rest);
                        }
                        return Step::Continue;
                    } else if trimmed.starts_with(ROLE_END) {
                        self.call.as_mut().expect("open call").buf.clear();
                        self.bailing_stopped = true;
                        self.break_call("tool call closed before </tool_call>".into());
                        return Step::Continue;
                    } else if ARG_KEY_OPEN.starts_with(&trimmed)
                        || TOOL_CLOSE.starts_with(&trimmed)
                        || ROLE_END.starts_with(&trimmed)
                    {
                        self.call.as_mut().expect("open call").buf = trimmed;
                        return Step::Continue;
                    } else {
                        self.break_call("unexpected text inside tool call".into());
                        return Step::Continue;
                    }
                }
                CallStage::AfterFunction => unreachable!("Bailing call stage"),
            }
        }
    }

    fn bailing_finish(&mut self) {
        if self.bailing_stopped {
            return;
        }
        if self.mode == Mode::Call {
            let tail = self.text_utf8.finish();
            if let Some(call) = self.call.as_mut() {
                let call_tail = call.utf8.finish();
                call.buf.push_str(&tail);
                call.buf.push_str(&call_tail);
            }
            let _ = self.bailing_call_loop();
            if self.mode == Mode::Call {
                return;
            }
        } else {
            let tail = self.text_utf8.finish();
            self.bailing_buf.push_str(&tail);
        }
        if !self.bailing_buf.is_empty() && !self.bailing_stopped {
            let _ = self.bailing_text_loop();
        }
        if !self.bailing_stopped && !self.bailing_buf.is_empty() {
            let leftover = std::mem::take(&mut self.bailing_buf);
            self.bailing_emit_text(&leftover);
        } else {
            self.bailing_flush_ids();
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

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::dialect::ControlIds;

    fn parse_qwen_call(schema_type: Value, body: &str) -> ParseOutcome {
        let kind = DialectKind::Qwen38;
        let controls = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>", "<|im_end|>"];
        let control_id = |token: &str| {
            controls.iter().position(|&control| control == token).map(|index| 256 + index as u32)
        };
        let stop = control_id("<|im_end|>").unwrap();
        let ids = ControlIds::resolve(kind, control_id, &[stop]).unwrap();
        let (open, close) = (ids.tool_open, ids.tool_close);
        let tool = ToolDef::from_value(&json!({
            "name": "update",
            "parameters": {"type": "object", "properties": {"value": {"type": schema_type}}}
        })).unwrap();
        let mut parser = StreamParser::new(ParserConfig {
            dialect: Dialect::new(kind, ids).unwrap(),
            tools: vec![tool],
            starts_in_reasoning: false,
            reasoning_prefix: Vec::new(),
            parallel_tool_calls: true,
            tools_enabled: true,
            call_id_prefix: "test".into(),
        });
        parser.push(open, b"<tool_call>");
        for byte in body.bytes() {
            parser.push(u32::from(byte), &[byte]);
        }
        parser.push(close, b"</tool_call>");
        parser.finish(None, StopReason::EndTurn)
    }

    #[test]
    fn qwen_normalizes_held_xml_scalars_by_schema() {
        for (schema, value, expected) in [
            (json!("boolean"), "True", Some(json!(true))),
            (json!("boolean"), "False", Some(json!(false))),
            (json!("boolean"), r#""true""#, Some(json!(true))),
            (json!("boolean"), r#""False""#, Some(json!(false))),
            (json!(["boolean", "null"]), r#""TrUE""#, Some(json!(true))),
            (json!("integer"), r#""42""#, Some(json!(42))),
            (json!("number"), r#""3.14""#, Some(json!(3.14))),
            (json!("integer"), r#""3.14""#, None),
            (json!("boolean"), r#""yes""#, None),
            (json!("number"), r#""01""#, None),
            (json!("integer"), r#""\"42\"""#, None),
            (json!("string"), "True", Some(json!("True"))),
            (json!(["string", "boolean"]), "False", Some(json!("False"))),
            (json!(["string", "integer"]), r#""42""#, Some(json!("42"))),
        ] {
            let body = format!("<function=update>\n<parameter=value>\n{value}\n</parameter>\n</function>");
            let outcome = parse_qwen_call(schema, &body);
            if let Some(expected) = expected {
                assert!(outcome.errors.is_empty(), "{body}: {:?}", outcome.errors);
                assert_eq!(outcome.tool_calls.len(), 1, "{body}");
                let arguments: Value = serde_json::from_str(&outcome.tool_calls[0].arguments_json).unwrap();
                assert_eq!(arguments, json!({"value": expected}), "{body}");
            } else {
                assert!(outcome.tool_calls.is_empty(), "{body}");
                assert!(outcome.errors[0].contains("not valid JSON for its schema"), "{body}");
            }
        }
    }

    #[test]
    fn qwen_control_close_accepts_a_missing_function_end_between_parameters() {
        for (parameter, complete) in [
            ("\ntrue\n</parameter>\n", true),
            ("\ntrue\n</parameter>\n</function>", true),
            ("True</parameter>", true),
            ("\ntrue", false),
            ("\ntrue\n</parameter", false),
            ("True</parameter", false),
            ("\ntrue\n</parameter>\n<parameter=", false),
            ("\ntrue\n</parameter>\n</fun", false),
        ] {
            let body = format!("<function=update>\n<parameter=value>{parameter}");
            let outcome = parse_qwen_call(json!("boolean"), &body);
            assert_eq!(outcome.errors.is_empty(), complete, "{body}");
            assert_eq!(outcome.tool_calls.len(), usize::from(complete), "{body}");
            if complete {
                assert_eq!(outcome.tool_calls[0].arguments_json, r#"{"value":true}"#, "{body}");
            }
        }
    }
}
