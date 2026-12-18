//! Causal fallback sentinel for lossy precision plans.
//!
//! Only three hard triggers exist:
//! - a lane's logits are not finite (device-side `VfHealth::finite`);
//! - a request that declared a JSON or JSON Schema contract stops (EOS) with output that
//!   breaks it;
//! - a block of period `<= 64` repeats at least 4 times in a row within the last 256 tokens.
//!
//! Margins, top-1 probability and unclosed `<think>` blocks are telemetry only.
//!
//! Three guards keep the fallback from snowballing: one attempt per request (the exact
//! rerun never triggers again), a per-model GPU-second token bucket (2% of wall clock,
//! 60 s burst), and shadow cure-rate statistics measured on the exact reruns.

use std::{collections::BTreeMap, fmt, str::FromStr};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::protocol::SemanticEvent;

/// How the sentinel acts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SentinelMode {
    /// No health readout and no detection.
    Off,
    /// Detect and count. Never rewinds or changes a response.
    #[default]
    Shadow,
    /// Rewind lossy lanes to their exact frontier before the first visible token, and mark
    /// `fallback_recommended` after it.
    Active,
}

impl FromStr for SentinelMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "off" => Ok(Self::Off),
            "shadow" => Ok(Self::Shadow),
            "active" => Ok(Self::Active),
            _ => Err(format!("--sentinel must be off, shadow or active, not {value:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Trigger {
    NonFinite,
    Contract,
    Repetition,
}

impl Trigger {
    pub const ALL: [Self; 3] = [Self::NonFinite, Self::Contract, Self::Repetition];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::NonFinite => "non_finite",
            Self::Contract => "contract",
            Self::Repetition => "repetition",
        }
    }
}

impl fmt::Display for Trigger {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        output.write_str(self.as_str())
    }
}

pub const REPETITION_WINDOW: usize = 256;
pub const REPETITION_MAX_PERIOD: usize = 64;
pub const REPETITION_MIN_REPEATS: usize = 4;
/// A repeated run must also cover this many tokens. Short runs such as four newline or
/// indentation tokens are ordinary text and must not trigger a rerun.
pub const REPETITION_MIN_SPAN: usize = 32;

/// Return the `(period, repeats)` of the shortest qualifying periodic suffix.
pub fn repetition(ids: &[u32]) -> Option<(usize, usize)> {
    let window = &ids[ids.len().saturating_sub(REPETITION_WINDOW)..];
    let n = window.len();
    for period in 1..=REPETITION_MAX_PERIOD.min(n / REPETITION_MIN_REPEATS) {
        // Count how far back the suffix stays periodic with this period.
        let mut run = period;
        while run < n && window[n - 1 - run] == window[n - 1 - run + period] {
            run += 1;
        }
        let repeats = run / period;
        if repeats >= REPETITION_MIN_REPEATS && repeats * period >= REPETITION_MIN_SPAN {
            return Some((period, repeats));
        }
    }
    None
}

/// Output contract a request may declare.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum ContractSpec {
    /// `"json"`: the visible answer must be one JSON value.
    Kind(ContractKind),
    /// `{"json_schema": {...}}`: the visible answer must satisfy the schema subset below.
    Schema { json_schema: Value },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ContractKind {
    Json,
}

/// Check a stopped response's visible text (from [`crate::stream_parser::StreamParser`] or
/// [`crate::stream_parser::ThinkParser`]) against its contract.
pub fn contract_holds(spec: &ContractSpec, visible_text: &str) -> bool {
    let Ok(value) = serde_json::from_str::<Value>(visible_text.trim()) else {
        return false;
    };
    match spec {
        ContractSpec::Kind(ContractKind::Json) => true,
        ContractSpec::Schema { json_schema } => schema_holds(json_schema, &value),
    }
}

fn type_holds(name: &str, value: &Value) -> bool {
    match name {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "number" => value.is_number(),
        "integer" => value.as_i64().is_some() || value.as_u64().is_some()
            || value.as_f64().is_some_and(|number| number.fract() == 0.0),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        _ => false,
    }
}

/// Deterministic JSON Schema subset: `type`, `enum`, `const`, `required`, `properties`,
/// `additionalProperties: false`, `items`, `minItems`, `maxItems`, `minLength`, `maxLength`.
/// Unknown keywords are ignored.
pub fn schema_holds(schema: &Value, value: &Value) -> bool {
    let Some(schema) = schema.as_object() else {
        return schema.as_bool().unwrap_or(true);
    };
    if let Some(kind) = schema.get("type") {
        let ok = match kind {
            Value::String(name) => type_holds(name, value),
            Value::Array(names) => names.iter().filter_map(Value::as_str).any(|name| type_holds(name, value)),
            _ => true,
        };
        if !ok {
            return false;
        }
    }
    if let Some(choices) = schema.get("enum").and_then(Value::as_array)
        && !choices.contains(value)
    {
        return false;
    }
    if let Some(expected) = schema.get("const")
        && expected != value
    {
        return false;
    }
    if let Some(object) = value.as_object() {
        let properties = schema.get("properties").and_then(Value::as_object);
        if let Some(required) = schema.get("required").and_then(Value::as_array)
            && required.iter().filter_map(Value::as_str).any(|key| !object.contains_key(key))
        {
            return false;
        }
        for (key, item) in object {
            match properties.and_then(|properties| properties.get(key)) {
                Some(child) if !schema_holds(child, item) => return false,
                Some(_) => {}
                None if schema.get("additionalProperties") == Some(&Value::Bool(false)) => return false,
                None => {
                    if let Some(extra) = schema.get("additionalProperties").filter(|extra| extra.is_object())
                        && !schema_holds(extra, item)
                    {
                        return false;
                    }
                }
            }
        }
    }
    if let Some(items) = value.as_array() {
        let count = items.len() as u64;
        if schema.get("minItems").and_then(Value::as_u64).is_some_and(|min| count < min)
            || schema.get("maxItems").and_then(Value::as_u64).is_some_and(|max| count > max)
        {
            return false;
        }
        if let Some(child) = schema.get("items")
            && !items.iter().all(|item| schema_holds(child, item))
        {
            return false;
        }
    }
    if let Some(text) = value.as_str() {
        let length = text.chars().count() as u64;
        if schema.get("minLength").and_then(Value::as_u64).is_some_and(|min| length < min)
            || schema.get("maxLength").and_then(Value::as_u64).is_some_and(|max| length > max)
        {
            return false;
        }
    }
    true
}

/// Tracks visible (non-reasoning) output emitted by [`crate::stream_parser::StreamParser`]
/// or [`crate::stream_parser::ThinkParser`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisibleStream {
    collect_text: bool,
    text: String,
    visible: bool,
}

impl Default for VisibleStream {
    fn default() -> Self {
        Self::new(true)
    }
}

impl VisibleStream {
    /// When `collect_text` is false, only visibility is tracked and no text buffer is accumulated.
    pub fn new(collect_text: bool) -> Self {
        Self { collect_text, text: String::new(), visible: false }
    }

    /// Observe one semantic event from the stream parser.
    pub fn observe_event(&mut self, event: &SemanticEvent) {
        match event {
            SemanticEvent::OutputTextDelta { text, .. } => {
                if !text.is_empty() {
                    self.visible = true;
                    if self.collect_text {
                        self.text.push_str(text);
                    }
                }
            }
            SemanticEvent::ToolCallAdded { .. }
            | SemanticEvent::ToolCallArgsDelta { .. }
            | SemanticEvent::ToolCallDone { .. } => {
                self.visible = true;
            }
            _ => {}
        }
    }

    /// Observe a batch of semantic events from the stream parser.
    pub fn observe_events<'a>(&mut self, events: impl IntoIterator<Item = &'a SemanticEvent>) {
        for event in events {
            self.observe_event(event);
        }
    }

    /// True once any visible text or tool call event was emitted.
    pub fn visible(&self) -> bool {
        self.visible
    }

    /// Accumulated visible answer text, excluding reasoning and tool call framing.
    pub fn text(&self) -> &str {
        &self.text
    }
}

/// GPU-second token bucket. It refills at `rate` seconds per wall-clock second up to
/// `capacity` seconds and starts full.
#[derive(Clone, Copy, Debug)]
pub struct TokenBucket {
    rate: f64,
    capacity: f64,
    tokens: f64,
    updated: f64,
}

pub const BUCKET_RATE: f64 = 0.02;
pub const BUCKET_CAPACITY_SECONDS: f64 = 60.0;

impl Default for TokenBucket {
    fn default() -> Self {
        Self::new(BUCKET_RATE, BUCKET_CAPACITY_SECONDS)
    }
}

impl TokenBucket {
    pub fn new(rate: f64, capacity: f64) -> Self {
        Self { rate, capacity, tokens: capacity, updated: 0.0 }
    }

    fn refill(&mut self, now: f64) {
        if now > self.updated {
            self.tokens = (self.tokens + (now - self.updated) * self.rate).min(self.capacity);
            self.updated = now;
        }
    }

    /// Spend `cost` GPU seconds at wall time `now` (seconds since start) when available.
    pub fn try_take(&mut self, cost: f64, now: f64) -> bool {
        self.refill(now);
        if cost <= self.tokens {
            self.tokens -= cost;
            true
        } else {
            false
        }
    }

    pub fn available(&mut self, now: f64) -> f64 {
        self.refill(now);
        self.tokens
    }
}

/// What the scheduler should do with a triggered lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    /// Count only (shadow mode, exact lanes, or a repeat trigger).
    Record,
    /// Roll back to the exact frontier and rerun with `Plan::EXACT`.
    Rewind,
    /// Keep the output and mark the receipt when rollback is unavailable.
    Recommend,
    /// The token bucket is empty: keep going and mark `fallback_suppressed`.
    Suppress,
}

/// Lane facts the decision depends on.
#[derive(Clone, Copy, Debug)]
pub struct LaneFacts {
    /// The lane runs a lossy plan.
    pub lossy: bool,
    /// The lane already used its single attempt (it is an exact rerun).
    pub rerun: bool,
    /// The exact frontier is available and no visible output has been sent.
    pub can_rewind: bool,
    /// GPU seconds a rerun from the frontier would cost.
    pub rerun_cost: f64,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct TriggerStats {
    pub triggered: u64,
    pub rewound: u64,
    pub recommended: u64,
    pub suppressed: u64,
    /// Exact reruns of rewound lanes that did not trigger again.
    pub cured: u64,
    /// Exact reruns of rewound lanes that triggered the same detector again.
    pub not_cured: u64,
}

/// Per-model sentinel state.
#[derive(Debug)]
pub struct Sentinel {
    pub mode: SentinelMode,
    bucket: TokenBucket,
    stats: BTreeMap<Trigger, TriggerStats>,
    requests: u64,
    rerun_seconds: f64,
    low_top1: u64,
    observed_steps: u64,
    unclosed_think: u64,
}

/// Soft telemetry threshold of the top-1 probability.
pub const LOW_TOP1_PROBABILITY: f32 = 0.06;

impl Sentinel {
    pub fn new(mode: SentinelMode) -> Self {
        Self::with_bucket(mode, TokenBucket::default())
    }

    pub fn with_bucket(mode: SentinelMode, bucket: TokenBucket) -> Self {
        Self {
            mode,
            bucket,
            stats: Trigger::ALL.into_iter().map(|trigger| (trigger, TriggerStats::default())).collect(),
            requests: 0,
            rerun_seconds: 0.0,
            low_top1: 0,
            observed_steps: 0,
            unclosed_think: 0,
        }
    }

    pub fn enabled(&self) -> bool {
        self.mode != SentinelMode::Off
    }

    pub fn count_request(&mut self) {
        self.requests += 1;
    }

    /// Record one step's soft telemetry.
    pub fn observe_step(&mut self, top1_probability: f32) {
        self.observed_steps += 1;
        self.low_top1 += u64::from(top1_probability < LOW_TOP1_PROBABILITY);
    }

    pub fn observe_finish(&mut self, thinking: bool) {
        self.unclosed_think += u64::from(thinking);
    }

    /// Decide on a trigger at wall time `now`. Exact lanes and reruns are only recorded.
    pub fn decide(&mut self, trigger: Trigger, lane: LaneFacts, now: f64) -> Action {
        let active = self.mode == SentinelMode::Active;
        let stats = self.stats.get_mut(&trigger).expect("known trigger");
        stats.triggered += 1;
        if !active || !lane.lossy || lane.rerun {
            return Action::Record;
        }
        if !lane.can_rewind {
            stats.recommended += 1;
            return Action::Recommend;
        }
        if self.bucket.try_take(lane.rerun_cost, now) {
            stats.rewound += 1;
            self.rerun_seconds += lane.rerun_cost;
            Action::Rewind
        } else {
            stats.suppressed += 1;
            Action::Suppress
        }
    }

    /// Record the outcome of an exact rerun that followed a rewind for `trigger`.
    pub fn rerun_outcome(&mut self, trigger: Trigger, triggered_again: bool) {
        let stats = self.stats.get_mut(&trigger).expect("known trigger");
        if triggered_again {
            stats.not_cured += 1;
        } else {
            stats.cured += 1;
        }
    }

    pub fn stats(&self, trigger: Trigger) -> TriggerStats {
        self.stats[&trigger]
    }

    /// Fraction of requests that were rerun.
    pub fn rerun_fraction(&self) -> f64 {
        let rewound: u64 = self.stats.values().map(|stats| stats.rewound).sum();
        if self.requests == 0 { 0.0 } else { rewound as f64 / self.requests as f64 }
    }

    /// Recommend demoting the lossy knob when reruns cure most triggers while the trigger
    /// rate is high, or when the net gain inequality `1/s + p <= 0.95` fails for a measured
    /// speedup `s` and rerun fraction `p`.
    pub fn demote_recommended(&self, speedup: Option<f64>) -> bool {
        let reruns: u64 = self.stats.values().map(|stats| stats.cured + stats.not_cured).sum();
        let cured: u64 = self.stats.values().map(|stats| stats.cured).sum();
        let triggered: u64 = self.stats.values().map(|stats| stats.triggered).sum();
        let trigger_rate = if self.requests == 0 { 0.0 } else { triggered as f64 / self.requests as f64 };
        let cure_rate = if reruns == 0 { 0.0 } else { cured as f64 / reruns as f64 };
        let curable = reruns >= 8 && cure_rate >= 0.5 && trigger_rate > 0.02;
        curable || speedup.is_some_and(|s| !net_gain_holds(s, self.rerun_fraction()))
    }

    pub fn summary(&mut self, now: f64, speedup: Option<f64>) -> Value {
        let triggers: serde_json::Map<String, Value> = self
            .stats
            .iter()
            .map(|(trigger, stats)| (trigger.as_str().to_owned(), json!(stats)))
            .collect();
        json!({
            "mode": self.mode,
            "requests": self.requests,
            "triggers": triggers,
            "rerun_fraction": self.rerun_fraction(),
            "rerun_gpu_seconds": self.rerun_seconds,
            "bucket_available_seconds": self.bucket.available(now),
            "demote_recommended": self.demote_recommended(speedup),
            "telemetry": {
                "observed_steps": self.observed_steps,
                "low_top1_steps": self.low_top1,
                "unclosed_think_requests": self.unclosed_think,
            },
        })
    }
}

/// The lossy plan pays off only when `1/s + p <= 0.95`.
pub fn net_gain_holds(speedup: f64, rerun_fraction: f64) -> bool {
    speedup > 0.0 && 1.0 / speedup + rerun_fraction <= 0.95
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetition_needs_four_repeats_and_a_long_span() {
        let block: Vec<u32> = (100..116).collect();
        let mut ids: Vec<u32> = (0..40).collect();
        for _ in 0..3 {
            ids.extend(&block);
        }
        assert_eq!(repetition(&ids), None);
        ids.extend(&block);
        assert_eq!(repetition(&ids), Some((16, 4)));
        // Four newlines are text, 32 identical tokens are a loop.
        let mut short = vec![1, 2, 3];
        short.extend([9; 4]);
        assert_eq!(repetition(&short), None);
        let mut long = vec![1, 2, 3];
        long.extend([9; 32]);
        assert_eq!(repetition(&long), Some((1, 32)));
    }

    #[test]
    fn repetition_ignores_periods_above_64_and_old_tokens() {
        let block: Vec<u32> = (0..65).collect();
        let ids: Vec<u32> = block.iter().cycle().take(65 * 4).copied().collect();
        assert_eq!(repetition(&ids), None);
        // A loop that ended long ago is outside the window.
        let mut ids: Vec<u32> = [7, 8].iter().cycle().take(64).copied().collect();
        ids.extend(1000..1300);
        assert_eq!(repetition(&ids), None);
    }

    #[test]
    fn repetition_period_64_fits_the_window() {
        let block: Vec<u32> = (0..64).collect();
        let ids: Vec<u32> = block.iter().cycle().take(256).copied().collect();
        assert_eq!(repetition(&ids), Some((64, 4)));
    }

    #[test]
    fn contracts_check_json_and_schema() {
        let json: ContractSpec = serde_json::from_value(json!("json")).unwrap();
        assert!(contract_holds(&json, "\n {\"a\": 1}\n"));
        assert!(!contract_holds(&json, "{\"a\": 1"));
        assert!(!contract_holds(&json, ""));
        assert!(contract_holds(&json, "[1, 2]"));
        let schema: ContractSpec = serde_json::from_value(json!({"json_schema": {
            "type": "object",
            "required": ["file", "lines"],
            "additionalProperties": false,
            "properties": {
                "file": {"type": "string", "minLength": 1},
                "lines": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                "kind": {"enum": ["bug", "style"]}
            }
        }})).unwrap();
        assert!(contract_holds(&schema, r#"{"file":"a.rs","lines":[3,9]}"#));
        assert!(contract_holds(&schema, r#"{"file":"a.rs","lines":[3,9],"kind":"bug"}"#));
        assert!(!contract_holds(&schema, r#"{"file":"a.rs","lines":[3]}"#));
        assert!(!contract_holds(&schema, r#"{"file":"","lines":[3,9]}"#));
        assert!(!contract_holds(&schema, r#"{"file":"a.rs","lines":[3,9.5]}"#));
        assert!(!contract_holds(&schema, r#"{"file":"a.rs","lines":[3,9],"extra":1}"#));
        assert!(!contract_holds(&schema, r#"{"file":"a.rs","lines":[3,9],"kind":"perf"}"#));
        assert!(!contract_holds(&schema, r#"{"lines":[3,9]}"#));
        assert!(serde_json::from_value::<ContractSpec>(json!("yaml")).is_err());
    }

    #[test]
    fn visible_stream_handles_split_think_tags_across_tokens() {
        use crate::stream_parser::ThinkParser;

        let json: ContractSpec = serde_json::from_value(json!("json")).unwrap();
        let mut parser = ThinkParser::new(false);
        let mut visible = VisibleStream::default();
        // Split `<think>` and `</think>` across arbitrary token boundaries.
        for (i, chunk) in ["<th", "ink>", "plan ", "</th", "ink>", "{\"ok\":", "true}"].into_iter().enumerate() {
            let events = parser.push(chunk.as_bytes());
            visible.observe_events(&events);
            if i < 5 {
                assert!(!visible.visible(), "chunk {chunk:?} must not mark output visible");
            }
        }
        if let Some(event) = parser.finish() {
            visible.observe_event(&event);
        }
        assert!(visible.visible());
        assert!(!parser.in_reasoning());
        assert!(contract_holds(&json, visible.text()));

        // An unclosed think block produces no visible output and fails a JSON contract.
        let mut unclosed = ThinkParser::new(false);
        let mut unclosed_visible = VisibleStream::default();
        for chunk in ["<th", "ink>", "{\"ok\":true}"] {
            let events = unclosed.push(chunk.as_bytes());
            unclosed_visible.observe_events(&events);
        }
        assert!(unclosed.in_reasoning());
        if let Some(event) = unclosed.finish() {
            unclosed_visible.observe_event(&event);
        }
        assert!(!unclosed_visible.visible());
        assert!(!contract_holds(&json, unclosed_visible.text()));
    }

    #[test]
    fn visible_stream_consumes_multi_dialect_parsers_and_tool_call_boundaries() {
        use crate::dialect::{ControlIds, Dialect, DialectKind, ToolDef};
        use crate::protocol::StopReason;
        use crate::stream_parser::{ParserConfig, StreamParser};

        let json: ContractSpec = serde_json::from_value(json!("json")).unwrap();

        // 1. Multi-token Bailing `<think>` / `</think>` split across tokens.
        let bailing_ids = ControlIds::resolve(DialectKind::Bailing, |_| None, &[999]).unwrap();
        let mut bailing = StreamParser::new(ParserConfig {
            dialect: Dialect::new(DialectKind::Bailing, bailing_ids).unwrap(),
            tools: Vec::new(),
            starts_in_reasoning: false,
            reasoning_prefix: Vec::new(),
            parallel_tool_calls: true,
            tools_enabled: false,
            call_id_prefix: "b".into(),
        });
        let mut visible = VisibleStream::default();
        for (i, chunk) in ["<th", "ink>", "hidden", "</th", "ink>", "{\"a\":1}"].into_iter().enumerate() {
            bailing.push(10 + i as u32, chunk.as_bytes());
            visible.observe_events(&bailing.take_events());
            if i < 5 {
                assert!(!visible.visible(), "bailing chunk {chunk:?} should stay hidden");
            }
        }
        assert!(!bailing.in_reasoning());
        bailing.finish(None, StopReason::EndTurn);
        visible.observe_events(&bailing.take_events());
        assert!(visible.visible());
        assert!(contract_holds(&json, visible.text()));

        // 2. ERNIE-5.5 control-token think block followed by JSON answer.
        let ernie_ids = ControlIds::resolve(
            DialectKind::Ernie55,
            |token| crate::ernie55_chat::Control::ALL.iter().find(|c| c.spelling() == token).map(|c| *c as u32),
            &crate::ernie55_chat::STOP_IDS,
        )
        .unwrap();
        let mut ernie = StreamParser::new(ParserConfig {
            dialect: Dialect::new(DialectKind::Ernie55, ernie_ids).unwrap(),
            tools: Vec::new(),
            starts_in_reasoning: true,
            reasoning_prefix: Vec::new(),
            parallel_tool_calls: true,
            tools_enabled: false,
            call_id_prefix: "e".into(),
        });
        let mut ernie_visible = VisibleStream::default();
        ernie.push(100, b"thinking");
        ernie_visible.observe_events(&ernie.take_events());
        assert!(!ernie_visible.visible());
        assert!(ernie.in_reasoning());
        ernie.push(crate::ernie55_chat::Control::ThinkClose as u32, b"");
        ernie_visible.observe_events(&ernie.take_events());
        assert!(!ernie_visible.visible());
        assert!(!ernie.in_reasoning());
        ernie.push(101, br#"{"ernie":true}"#);
        ernie_visible.observe_events(&ernie.take_events());
        ernie.finish(None, StopReason::EndTurn);
        ernie_visible.observe_events(&ernie.take_events());
        assert!(ernie_visible.visible());
        assert!(contract_holds(&json, ernie_visible.text()));

        // 3. Inkling-2 `<|content_thinking|>` block followed by `<|content_text|>` JSON answer.
        let inkling_controls = [
            ("<|end_message|>", 300u32),
            ("<|content_thinking|>", 301),
            ("<|content_invoke_tool_json|>", 302),
            ("<|content_text|>", 303),
            ("<|content_invoke_tool_text|>", 304),
            ("<|content_tool_error|>", 305),
            ("<|content_xml|>", 306),
            ("<|message_system|>", 307),
            ("<|message_user|>", 308),
            ("<|message_model|>", 309),
            ("<|message_tool|>", 310),
            ("<|begin_of_text|>", 311),
            ("<|content_model_end_sampling|>", crate::inkling2_loader::EOS_TOKEN_ID),
        ];
        let inkling_lookup = |token: &str| inkling_controls.iter().find(|(name, _)| *name == token).map(|(_, id)| *id);
        let inkling_ids = ControlIds::resolve(
            DialectKind::Inkling2,
            inkling_lookup,
            &[crate::inkling2_loader::EOS_TOKEN_ID],
        )
        .unwrap();
        let mut inkling = StreamParser::new(ParserConfig {
            dialect: Dialect::new(DialectKind::Inkling2, inkling_ids).unwrap(),
            tools: Vec::new(),
            starts_in_reasoning: false,
            reasoning_prefix: Vec::new(),
            parallel_tool_calls: true,
            tools_enabled: false,
            call_id_prefix: "i".into(),
        });
        let mut inkling_visible = VisibleStream::default();
        inkling.push(309, b""); // <|message_model|>
        inkling.push(301, b""); // <|content_thinking|>
        inkling.push(100, b"hidden thought");
        inkling_visible.observe_events(&inkling.take_events());
        assert!(!inkling_visible.visible());
        assert!(inkling.in_reasoning());
        inkling.push(300, b""); // <|end_message|>
        inkling.push(309, b""); // <|message_model|>
        inkling.push(303, b""); // <|content_text|>
        inkling_visible.observe_events(&inkling.take_events());
        assert!(!inkling_visible.visible());
        assert!(!inkling.in_reasoning());
        inkling.push(101, br#"{"inkling":2}"#);
        inkling_visible.observe_events(&inkling.take_events());
        inkling.push(300, b""); // <|end_message|>
        inkling.finish(Some(crate::inkling2_loader::EOS_TOKEN_ID), StopReason::EndTurn);
        inkling_visible.observe_events(&inkling.take_events());
        assert!(inkling_visible.visible());
        assert!(contract_holds(&json, inkling_visible.text()));

        // 4. Qwen tool call boundary marks the lane visible even with zero content text.
        let controls = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>", "<|im_end|>"];
        let lookup = |token: &str| controls.iter().position(|&c| c == token).map(|i| 256 + i as u32);
        let qwen_ids = ControlIds::resolve(DialectKind::Qwen38, lookup, &[lookup("<|im_end|>").unwrap()]).unwrap();
        let (think_open, think_close, tool_open, tool_close) =
            (qwen_ids.think_open, qwen_ids.think_close, qwen_ids.tool_open, qwen_ids.tool_close);
        let tool = ToolDef::from_value(&json!({
            "name": "ping",
            "parameters": {"type": "object", "properties": {"host": {"type": "string"}}}
        }))
        .unwrap();
        let mut qwen = StreamParser::new(ParserConfig {
            dialect: Dialect::new(DialectKind::Qwen38, qwen_ids).unwrap(),
            tools: vec![tool],
            starts_in_reasoning: false,
            reasoning_prefix: Vec::new(),
            parallel_tool_calls: true,
            tools_enabled: true,
            call_id_prefix: "q".into(),
        });
        let mut qwen_visible = VisibleStream::default();
        qwen.push(think_open, b"<think>");
        qwen.push(50, b"plan");
        qwen.push(think_close, b"</think>");
        qwen_visible.observe_events(&qwen.take_events());
        assert!(!qwen_visible.visible());
        qwen.push(tool_open, b"<tool_call>");
        for byte in b"<function=ping>\n<parameter=host>\nexample.com\n</parameter>\n</function>" {
            qwen.push(u32::from(*byte), &[*byte]);
            qwen_visible.observe_events(&qwen.take_events());
        }
        assert!(qwen_visible.visible(), "tool call boundary must mark output visible");
        assert!(qwen_visible.text().is_empty());
        qwen.push(tool_close, b"</tool_call>");
        qwen_visible.observe_events(&qwen.take_events());
        assert!(qwen_visible.visible());
    }

    #[test]
    fn bucket_refills_at_two_percent_up_to_sixty_seconds() {
        let mut bucket = TokenBucket::default();
        assert!(bucket.try_take(60.0, 0.0));
        assert!(!bucket.try_take(1.0, 10.0));
        assert!((bucket.available(50.0) - 1.0).abs() < 1e-9);
        assert!(bucket.try_take(1.0, 50.0));
        assert!((bucket.available(1e9) - 60.0).abs() < 1e-9);
    }

    fn lane(lossy: bool, rerun: bool, visible: bool) -> LaneFacts {
        LaneFacts { lossy, rerun, can_rewind: !visible, rerun_cost: 1.0 }
    }

    #[test]
    fn shadow_and_exact_lanes_only_record() {
        let mut shadow = Sentinel::new(SentinelMode::Shadow);
        assert_eq!(shadow.decide(Trigger::Repetition, lane(true, false, false), 0.0), Action::Record);
        let mut active = Sentinel::new(SentinelMode::Active);
        assert_eq!(active.decide(Trigger::NonFinite, lane(false, false, false), 0.0), Action::Record);
        assert_eq!(active.decide(Trigger::NonFinite, lane(true, true, false), 0.0), Action::Record);
        assert_eq!(active.stats(Trigger::NonFinite).triggered, 2);
        assert_eq!(shadow.stats(Trigger::Repetition).rewound, 0);
    }

    #[test]
    fn active_rewinds_before_visible_output_within_budget() {
        let bucket = TokenBucket::new(0.0, 1.5);
        let mut active = Sentinel::with_bucket(SentinelMode::Active, bucket);
        active.count_request();
        active.count_request();
        assert_eq!(active.decide(Trigger::Repetition, lane(true, false, false), 0.0), Action::Rewind);
        assert_eq!(active.decide(Trigger::Repetition, lane(true, false, false), 0.0), Action::Suppress);
        assert_eq!(active.decide(Trigger::Contract, lane(true, false, true), 0.0), Action::Recommend);
        let stats = active.stats(Trigger::Repetition);
        assert_eq!((stats.triggered, stats.rewound, stats.suppressed), (2, 1, 1));
        assert!((active.rerun_fraction() - 0.5).abs() < 1e-9);
    }

    #[test]
    fn demotion_follows_cure_rate_and_net_gain() {
        let mut sentinel = Sentinel::new(SentinelMode::Active);
        for _ in 0..100 {
            sentinel.count_request();
        }
        assert!(!sentinel.demote_recommended(None));
        assert!(!sentinel.demote_recommended(Some(1.5)));
        for _ in 0..10 {
            sentinel.decide(Trigger::Repetition, lane(true, false, false), 0.0);
            sentinel.rerun_outcome(Trigger::Repetition, false);
        }
        assert!(sentinel.demote_recommended(None));
        assert!(net_gain_holds(1.25, 0.1));
        assert!(!net_gain_holds(1.1, 0.1));
        let summary = sentinel.summary(1.0, None);
        assert_eq!(summary["triggers"]["repetition"]["cured"], 10);
        assert_eq!(summary["mode"], "active");
    }

    #[test]
    fn modes_parse() {
        assert_eq!("shadow".parse::<SentinelMode>(), Ok(SentinelMode::Shadow));
        assert_eq!("active".parse::<SentinelMode>(), Ok(SentinelMode::Active));
        assert_eq!("off".parse::<SentinelMode>(), Ok(SentinelMode::Off));
        assert!("on".parse::<SentinelMode>().is_err());
        assert_eq!(SentinelMode::default(), SentinelMode::Shadow);
    }
}
