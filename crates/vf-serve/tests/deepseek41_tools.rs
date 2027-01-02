//! End-to-end `vf-serve` HTTP/SSE and WebSocket multi-turn tool-loop tests driven by
//! real DeepSeek-V4.1 (`1017`) DSML byte/UTF-8 token streams and grammar constraints.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, atomic::{AtomicBool, AtomicUsize, Ordering}},
    time::Duration,
};

use futures_util::{SinkExt, StreamExt};
use reqwest::Client;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio_tungstenite::{connect_async, tungstenite::Message, tungstenite::client::IntoClientRequest};
use vesperforge::{
    deepseek41_loader::deepseek41_prefill_chunk_for_streams,
    dialect::{
        AssistantTurn, Codec, ControlIds, Dialect, DialectKind, HistoryItem, RenderOptions,
        ToolCallItem, ToolDef, canonical_tools,
    },
    grammar::{Constraint, Grammar, GrammarSpec, Vocabulary},
    precision::{Plan, PrecisionMode},
    protocol::{SamplingSpec, SemanticEvent as E, StopReason, ThinkingRetention},
    sampling::{Stop, StopRules},
    stream_parser::{ParserConfig, Step, StreamParser},
    text::{CohortPrefill, CopyStep, MtpStep, TextError},
    text_engine::{Device, Facts, LaneSpec, Opened, Readout, SessionOpen},
};
use vf_serve::{
    App,
    backend::{
        Fault, LaneBudget, Memory, Model, PreparedText, Result, TextEngineBackend, TextRequest,
        TextRun, TextStep, Turn,
    },
    config::Config,
    coordinator::{Coordinator, TextOptions},
    governor::DualGateBudget,
};

const CONTROLS: &[&str] = &[
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜System｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<think>",
    "</think>",
];
const CONTROL_BASE: u32 = 1000;

struct DsServeTok {
    pieces: Vec<Vec<u8>>,
    index: HashMap<Vec<u8>, u32>,
}

impl DsServeTok {
    fn new() -> Self {
        let mut pieces = Vec::new();
        let mut index = HashMap::new();
        for b in 0..=255u8 {
            let v = vec![b];
            index.insert(v.clone(), pieces.len() as u32);
            pieces.push(v);
        }
        for piece in [
            "｜DSML｜",
            "<｜DSML｜",
            "</｜DSML｜",
            " calls>",
            " invoke",
            " parameter",
            " name=\"",
            " string=\"true\">",
            " string=\"false\">",
        ] {
            let v = piece.as_bytes().to_vec();
            index.insert(v.clone(), pieces.len() as u32);
            pieces.push(v);
        }
        Self { pieces, index }
    }

    fn control(&self, name: &str) -> Option<u32> {
        CONTROLS
            .iter()
            .position(|c| *c == name)
            .map(|i| CONTROL_BASE + i as u32)
    }

    fn eos(&self) -> u32 {
        self.control("<｜end▁of▁sentence｜>").unwrap()
    }

    fn bytes(&self, id: u32) -> Vec<u8> {
        if id >= CONTROL_BASE {
            CONTROLS[(id - CONTROL_BASE) as usize].as_bytes().to_vec()
        } else {
            self.pieces[id as usize].clone()
        }
    }

    fn vocab(&self) -> Arc<Vocabulary> {
        let total = CONTROL_BASE as usize + CONTROLS.len();
        let mut table = vec![None; total];
        for (i, piece) in self.pieces.iter().enumerate() {
            table[i] = Some(piece.clone());
        }
        Arc::new(Vocabulary::new(table))
    }

    /// Encode text into byte-level IDs (splitting multi-byte UTF-8 `｜` into individual bytes
    /// to exercise cross-token UTF-8 and tag boundary holdback).
    fn encode_bytes(&self, text: &str) -> Vec<u32> {
        text.as_bytes().iter().map(|&b| b as u32).collect()
    }
}

impl Codec for DsServeTok {
    fn encode_text(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for &b in text.as_bytes() {
            out.push(self.index[&vec![b]]);
        }
        out
    }

    fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&ids.iter().flat_map(|&id| self.bytes(id)).collect::<Vec<_>>())
            .into_owned()
    }
}

struct ObservedPrompt {
    decoded: String,
    replayed_turns: usize,
    retention: Vec<ThinkingRetention>,
}

struct DsServeBackend {
    tok: Arc<DsServeTok>,
    dialect: Dialect,
    vocab: Arc<Vocabulary>,
    observed: Arc<Mutex<Vec<ObservedPrompt>>>,
}

fn text_parts(value: &Value) -> String {
    if let Some(s) = value.as_str() {
        return s.to_owned();
    }
    value
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|p| p["text"].as_str())
                .collect::<Vec<_>>()
                .join("")
        })
        .unwrap_or_default()
}

fn append_history_items(input: &Value, out: &mut Vec<HistoryItem>) {
    if let Some(s) = input.as_str() {
        out.push(HistoryItem::User(s.to_owned()));
        return;
    }
    let Some(items) = input.as_array() else { return };
    let mut pending: Option<AssistantTurn> = None;
    let flush = |pending: &mut Option<AssistantTurn>, out: &mut Vec<HistoryItem>| {
        if let Some(turn) = pending.take() {
            out.push(HistoryItem::Assistant(turn));
        }
    };
    for item in items {
        match item["type"].as_str() {
            None | Some("message") => {
                let role = item["role"].as_str().unwrap_or("user");
                let text = text_parts(&item["content"]);
                match role {
                    "system" | "developer" => {
                        flush(&mut pending, out);
                        out.push(HistoryItem::System(text));
                    }
                    "user" => {
                        flush(&mut pending, out);
                        out.push(HistoryItem::User(text));
                    }
                    "assistant" => {
                        pending
                            .get_or_insert_with(AssistantTurn::default)
                            .content
                            .push_str(&text);
                    }
                    _ => {}
                }
            }
            Some("reasoning") => {
                let content_t = text_parts(&item["content"]);
                let summary_t = text_parts(&item["summary"]);
                let text = if !content_t.is_empty() {
                    content_t
                } else {
                    summary_t
                };
                if !text.is_empty() {
                    pending
                        .get_or_insert_with(AssistantTurn::default)
                        .reasoning
                        .get_or_insert_with(String::new)
                        .push_str(&text);
                }
            }
            Some("function_call") => {
                pending
                    .get_or_insert_with(AssistantTurn::default)
                    .tool_calls
                    .push(ToolCallItem {
                        call_id: item["call_id"].as_str().unwrap_or("").to_owned(),
                        name: item["name"].as_str().unwrap_or("").to_owned(),
                        arguments_json: item["arguments"].as_str().unwrap_or("{}").to_owned(),
                    });
            }
            Some("function_call_output") => {
                flush(&mut pending, out);
                let output = item["output"]
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| item["output"].to_string());
                out.push(HistoryItem::ToolResult {
                    call_id: item["call_id"].as_str().unwrap_or("").to_owned(),
                    output,
                });
            }
            _ => {}
        }
    }
    flush(&mut pending, out);
}

fn stored_turn_assistant(turn: &Turn) -> AssistantTurn {
    let mut items = Vec::new();
    append_history_items(&Value::Array(turn.output.clone()), &mut items);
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
    out
}

fn resolve_tools(raw_tools: &[Value], choice: &Value) -> (Vec<ToolDef>, bool, bool) {
    let mut tools = canonical_tools(raw_tools).unwrap();
    let mode = choice
        .as_str()
        .or_else(|| choice["type"].as_str())
        .unwrap_or("auto");
    match mode {
        "none" => (Vec::new(), false, false),
        "auto" => {
            let enabled = !tools.is_empty();
            (tools, enabled, false)
        }
        "required" => (tools, true, true),
        "function" => {
            let name = choice["name"]
                .as_str()
                .or_else(|| choice["function"]["name"].as_str())
                .unwrap();
            tools.retain(|t| t.name == name);
            (tools, true, true)
        }
        _ => (tools, true, false),
    }
}

impl TextEngineBackend for DsServeBackend {
    fn models(&self) -> Vec<Model> {
        vec![Model {
            id: "deepseek-v4.1-flash".into(),
            max_position_embeddings: 1_048_576,
        }]
    }

    fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
        let (tools, tools_enabled, strict_tools) =
            resolve_tools(&request.tools, &request.tool_choice);
        let thinking = request.reasoning["effort"].as_str() != Some("none");
        let effort = request.reasoning["effort"].as_str();

        let mut items = Vec::new();
        if let Some(sys) = &request.instructions {
            items.push(HistoryItem::System(sys.clone()));
        }
        for turn in &request.history {
            append_history_items(&turn.input, &mut items);
            items.push(HistoryItem::Assistant(stored_turn_assistant(turn)));
        }
        append_history_items(&request.input, &mut items);

        let options = RenderOptions {
            tools: tools.clone(),
            thinking,
            ..RenderOptions::default()
        };
        let plan = self
            .dialect
            .assemble_with_effort(&items, &options, effort, self.tok.as_ref())
            .map_err(|e| Fault::new("invalid_request", e.to_string()))?;

        self.observed.lock().unwrap().push(ObservedPrompt {
            decoded: self.tok.decode(&plan.ids),
            replayed_turns: plan.replayed_turns,
            retention: plan.retention.clone(),
        });

        let reasoning_prefix = if plan.starts_in_reasoning {
            plan.ids
                .iter()
                .rposition(|&id| id == self.dialect.ids.think_open)
                .map(|at| plan.ids[at..].to_vec())
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        let eos = vec![self.tok.eos()];
        let stop_rules = StopRules::from_spec(&request.sampling, &eos);
        let terminal = stop_rules.terminal_ids();
        let grammar = if strict_tools {
            Some(Arc::new(
                Grammar::compile(
                    &GrammarSpec::ToolCalls {
                        tools: tools.clone(),
                        parallel: request.parallel_tool_calls,
                        starts_in_reasoning: plan.starts_in_reasoning,
                    },
                    Some(&self.dialect),
                    self.vocab.clone(),
                    &terminal,
                )
                .map_err(|e| Fault::new("invalid_request", e.to_string()))?,
            ))
        } else {
            None
        };
        let constraint = grammar.map(Constraint::new);
        let parser = StreamParser::new(ParserConfig {
            dialect: self.dialect.clone(),
            tools,
            starts_in_reasoning: plan.starts_in_reasoning,
            reasoning_prefix,
            parallel_tool_calls: request.parallel_tool_calls,
            tools_enabled,
            call_id_prefix: format!("call_{}", request.id),
        });
        let prompt_len = plan.ids.len() as u64;
        let limit = request.sampling.max_output_tokens.unwrap_or(2048);

        Ok(PreparedText {

            vision_bytes: 0,
            lane: LaneSpec {
                open: SessionOpen {
                    prompt: plan.ids,
                    context: None,
                    stop_ids: terminal,
                    mode: PrecisionMode::Auto,
                    plan: Plan::EXACT,
                    mtp: false, dflash2: false,
                    qsa_paging: Default::default(),
                    snapshots: None, media: Vec::new() },
                readout: Readout {
                    mask: constraint.as_ref().map(Constraint::mask),
                    spec: request.sampling,
                },
                limit,
            },
            budget: LaneBudget {
                base: 64 << 20,
                per_token: 1024,
                step_tokens: 16,
                max_tokens: prompt_len + limit,
                growth_peak_per_token: 0,
                deepseek41: None,
                qsa_paged: None,
            },
            run: Box::new(DsRun {
                tok: self.tok.clone(),
                parser,
                constraint,
                stop_rules,
                id: request.id,
                input_tokens: prompt_len,
                limit,
                tokens: Vec::new(),
            }),
        })
    }
}

struct DsRun {
    tok: Arc<DsServeTok>,
    parser: StreamParser,
    constraint: Option<Constraint>,
    stop_rules: StopRules,
    id: String,
    input_tokens: u64,
    limit: u64,
    tokens: Vec<u32>,
}

impl DsRun {
    fn finish(&mut self, stop_token: Option<u32>, reason: StopReason, mut events: Vec<E>) -> Result<TextStep> {
        let outcome = self.parser.finish(stop_token, reason);
        events.extend(self.parser.take_events());
        assert!(outcome.errors.is_empty(), "DSML parse errors: {:?}", outcome.errors);
        Ok(TextStep::Finished {
            events,
            terminal: E::Completed {
                output_tokens: self.tokens.len() as u64,
                stop_reason: outcome.stop_reason,
                replay_segments: outcome.replay,
                tip_block_key: None,
            },
        })
    }
}

impl TextRun for DsRun {
    fn start(&mut self, opened: Opened, token: u32) -> Result<TextStep> {
        let started = E::ResponseStarted {
            response_id: self.id.clone(),
            input_tokens: self.input_tokens,
            cached_tokens: opened.cached_tokens as u64,
        };
        Ok(match self.accept(token)? {
            TextStep::Decode(evs) => TextStep::Decode([vec![started], evs].concat()),
            TextStep::Finished { events, terminal } => TextStep::Finished {
                events: [vec![started], events].concat(),
                terminal,
            },
        })
    }

    fn accept(&mut self, token: u32) -> Result<TextStep> {
        let produced = self.tokens.len() as u64;
        if let Some(Stop::Token(stop_id)) = self.stop_rules.check(token, produced) {
            return self.finish(Some(stop_id), StopReason::EndTurn, Vec::new());
        }
        if let Some(constraint) = self.constraint.as_mut() {
            constraint
                .advance(token)
                .map_err(|e| Fault::new("grammar_violation", e.to_string()))?;
        }
        self.tokens.push(token);
        let raw = self.tok.bytes(token);
        let step = self.parser.push(token, &raw);
        let events = self.parser.take_events();
        if step == Step::StopAfterFirstCall {
            return self.finish(None, StopReason::ToolCalls, events);
        }
        if self.tokens.len() as u64 >= self.limit {
            return self.finish(None, StopReason::MaxOutputTokens, events);
        }
        Ok(TextStep::Decode(events))
    }

    fn mask(&self) -> Option<Arc<vesperforge::grammar::TokenMask>> {
        self.constraint.as_ref().map(Constraint::mask)
    }

    fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
        Err(fault)
    }

    fn interrupt(&mut self) -> E {
        E::Interrupted {
            output_tokens: self.tokens.len() as u64,
            rolled_back_to_turn_start: true,
        }
    }
}

struct ScriptedLane {
    prompt_len: usize,
    tokens: Vec<u32>,
    pos: usize,
    prefilled: bool,
}

struct DsDevice {
    tok: Arc<DsServeTok>,
    think_close: u32,
    lanes: Vec<Option<ScriptedLane>>,
}

impl DsDevice {
    fn script_for_prompt(&self, prompt: &[u32]) -> Vec<u32> {
        let text = self.tok.decode(prompt);
        let mut seq = Vec::new();
        if text.contains("<tool_result>") {
            // Turn 2: extract returned nonce/value from <tool_result> and echo it consistently.
            let start = text.find("<tool_result>").unwrap() + "<tool_result>".len();
            let end = text[start..].find("</tool_result>").unwrap() + start;
            let result_body = &text[start..end];
            seq.extend(self.tok.encode_bytes(&format!("Verified result: {result_body}")));
            seq.push(self.think_close);
            seq.extend(self.tok.encode_bytes(&format!("Tool returned: {result_body}")));
            seq.push(self.tok.eos());
        } else if text.contains("both tools") {
            // Parallel two-invoke DSML output split byte-by-byte (including `｜` UTF-8).
            seq.extend(self.tok.encode_bytes("Need both tools."));
            seq.push(self.think_close);
            let dsml = concat!(
                "<｜DSML｜ calls>\n",
                "<｜DSML｜ invoke name=\"get_weather\">\n",
                "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n",
                "<｜DSML｜ parameter name=\"days\" string=\"false\">2</｜DSML｜ parameter>\n",
                "</｜DSML｜ invoke>\n",
                "<｜DSML｜ invoke name=\"lookup_note\">\n",
                "<｜DSML｜ parameter name=\"tag\" string=\"true\">ops</｜DSML｜ parameter>\n",
                "</｜DSML｜ invoke>\n",
                "</｜DSML｜ calls>",
            );
            seq.extend(self.tok.encode_bytes(dsml));
            seq.push(self.tok.eos());
        } else {
            // Turn 1: single DSML call constrained by grammar (no free prose before <｜DSML｜ calls>).
            seq.extend(self.tok.encode_bytes("Check weather for Paris."));
            seq.push(self.think_close);
            let dsml = concat!(
                "<｜DSML｜ calls>\n",
                "<｜DSML｜ invoke name=\"get_weather\">\n",
                "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n",
                "<｜DSML｜ parameter name=\"days\" string=\"false\">2</｜DSML｜ parameter>\n",
                "</｜DSML｜ invoke>\n",
                "</｜DSML｜ calls>",
            );
            seq.extend(self.tok.encode_bytes(dsml));
            seq.push(self.tok.eos());
        }
        seq
    }
}

impl Device for DsDevice {
    fn defers_prefill(&self) -> bool {
        false
    }
    fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
        let tokens = self.script_for_prompt(&open.prompt);
        if slot >= self.lanes.len() {
            self.lanes.resize_with(slot + 1, || None);
        }
        self.lanes[slot] = Some(ScriptedLane {
            prompt_len: open.prompt.len(),
            tokens,
            pos: 0,
            prefilled: false,
        });
        Ok(Opened::default())
    }

    fn close(&mut self, slot: usize) {
        self.lanes[slot] = None;
    }

    fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> {
        Ok(())
    }

    fn facts(&self, slot: usize) -> Facts {
        let lane = self.lanes[slot].as_ref().unwrap();
        Facts {
            plan: Plan::EXACT,
            plain_plan: Plan::EXACT,
            guard_nax_width: false,
            mode: PrecisionMode::Auto,
            context_left: 1_000_000,
            prefill_remaining: if lane.prefilled { 0 } else { lane.prompt_len },
            mtp_ready: false, dflash2_ready: false,
            copy_ready: false,
            capture_due: false,
            prefill_cohort: None,
            has_media: false,
        }
        }

    fn prefill(&mut self, slot: usize, readout: &Readout) -> std::result::Result<Option<u32>, TextError> {
        let lane = self.lanes[slot].as_mut().unwrap();
        lane.prefilled = true;
        let tok = lane.tokens[lane.pos];
        lane.pos += 1;
        if let Some(mask) = &readout.mask {
            assert!(mask.allows(tok), "first DSML token {tok} masked out by grammar");
        }
        Ok(Some(tok))
    }

    fn prefill_cohort(&mut self, slots: &[usize], readouts: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> {
        slots
            .iter()
            .zip(readouts)
            .map(|(&slot, readout)| {
                let tok = self.prefill(slot, readout)?;
                Ok(CohortPrefill {
                    chunks: vec![1],
                    seed: tok,
                })
            })
            .collect()
    }

    fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
        let default_readout = Readout {
            spec: SamplingSpec::default(),
            mask: None,
        };
        lanes
            .iter()
            .map(|&(slot, _)| self.decode_one(slot, 0, &default_readout))
            .collect()
    }

    fn decode_one(
        &mut self,
        slot: usize,
        _: u32,
        readout: &Readout,
    ) -> std::result::Result<u32, TextError> {
        let lane = self.lanes[slot].as_mut().unwrap();
        let tok = lane.tokens[lane.pos];
        lane.pos += 1;
        if let Some(mask) = &readout.mask {
            assert!(
                mask.allows(tok),
                "DSML token {tok} ({:?}) masked out at pos {}",
                String::from_utf8_lossy(&self.tok.bytes(tok)),
                lane.pos - 1
            );
        }
        Ok(tok)
    }

    fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> {
        unreachable!()
    }

    fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> {
        unreachable!()
    }
    fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<MtpStep, TextError> {
        unreachable!()
    }
    fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<vesperforge::text::DFlash2Step, TextError> {
        unreachable!()
    }

    fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
        unreachable!()
    }

    fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> {
        Ok(None)
    }

    fn resident_weight_bytes(&self) -> Option<u64> {
        Some(1024)
    }

    fn streamed_table_bytes(&self) -> u64 {
        0
    }

    fn take_evicted_table_bytes(&mut self) -> u64 {
        0
    }

    fn evict(&mut self) -> u64 {
        0
    }

    fn now(&self) -> Duration {
        Duration::ZERO
    }
}

fn sse_events(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[tokio::test]
async fn vf_serve_dsml_http_sse_and_ws_multiturn_tool_loop_preserves_think() {
    let tok = Arc::new(DsServeTok::new());
    let ids = ControlIds::resolve(
        DialectKind::DeepSeek41,
        |name| tok.control(name),
        &[tok.eos()],
    )
    .unwrap();
    let dialect = Dialect::new(DialectKind::DeepSeek41, ids.clone()).unwrap();
    let vocab = tok.vocab();
    let observed = Arc::new(Mutex::new(Vec::new()));

    let backend = Arc::new(DsServeBackend {
        tok: tok.clone(),
        dialect,
        vocab,
        observed: observed.clone(),
    });
    let dev_tok = tok.clone();
    let think_close = ids.think_close;
    let budget = DualGateBudget {
        metal_cap_bytes: 1 << 30,
        policy_cap_bytes: 2 << 30,
        os_reserve_bytes: 0,
        max_active_lanes: 4,
    };
    let device = Coordinator::with_text(
        budget,
        Duration::from_millis(50),
        || 1 << 30,
        Memory::default(),
        Memory::default(),
        TextOptions {
            stall_limit: Duration::from_secs(10),
        },
        move || {
            Ok(Box::new(DsDevice {
                tok: dev_tok.clone(),
                think_close,
                lanes: Vec::new(),
            }))
        },
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);

    let dir = tempfile::tempdir().unwrap();
    let config = Config {
        database: dir.path().join("serve.db"),
        websocket: true,
        ..Config::default()
    };
    let app = App::new(
        config,
        Some("dsml-test-token"),
        backend,
        Arc::new(vf_serve::native::NoImages),
        device,
    )
    .await
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::builder().timeout(Duration::from_secs(10)).build().unwrap();

    let tools = json!([
        {
            "type": "function",
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"}
                },
                "required": ["city", "days"],
                "additionalProperties": false
            }
        },
        {
            "type": "function",
            "name": "lookup_note",
            "parameters": {
                "type": "object",
                "properties": {
                    "tag": {"type": "string"}
                },
                "required": ["tag"],
                "additionalProperties": false
            }
        }
    ]);

    // 1. Turn 1 over HTTP /v1/responses SSE (tool_choice = "required").
    let sse1 = client
        .post(format!("{base}/v1/responses"))
        .bearer_auth("dsml-test-token")
        .json(&json!({
            "model": "deepseek-v4.1-flash",
            "input": "What is the weather in Paris?",
            "tools": tools,
            "tool_choice": "required",
            "reasoning": {"effort": "high", "summary": "auto"},
            "stream": true
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .text()
        .await
        .unwrap();
    let ev1 = sse_events(&sse1);
    for (i, ev) in ev1.iter().enumerate() {
        assert_eq!(ev["sequence_number"], i);
    }
    assert!(ev1.iter().any(|e| e["type"] == "response.reasoning_summary_text.delta"));
    let args_streamed: String = ev1
        .iter()
        .filter(|e| e["type"] == "response.function_call_arguments.delta")
        .map(|e| e["delta"].as_str().unwrap())
        .collect();
    let done_ev = ev1
        .iter()
        .find(|e| e["type"] == "response.function_call_arguments.done")
        .unwrap();
    assert_eq!(args_streamed, done_ev["arguments"].as_str().unwrap());
    let parsed_args: Value = serde_json::from_str(&args_streamed).unwrap();
    assert_eq!(parsed_args, json!({"city": "Paris", "days": 2}));

    let completed1 = ev1.last().unwrap();
    assert_eq!(completed1["type"], "response.completed");
    let resp1_id = completed1["response"]["id"].as_str().unwrap().to_owned();
    let call_item = completed1["response"]["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["type"] == "function_call")
        .unwrap();
    let call_id = call_item["call_id"].as_str().unwrap().to_owned();

    // Local tool execution produces deterministic value fed back into Turn 2.
    let tool_output = format!(
        "{}:19C;days={};nonce=dsml-9421",
        parsed_args["city"].as_str().unwrap(),
        parsed_args["days"]
    );

    // 2. Turn 2 over HTTP /v1/responses SSE via previous_response_id + function_call_output.
    let sse2 = client
        .post(format!("{base}/v1/responses"))
        .bearer_auth("dsml-test-token")
        .json(&json!({
            "model": "deepseek-v4.1-flash",
            "previous_response_id": resp1_id,
            "input": [{
                "type": "function_call_output",
                "call_id": call_id,
                "output": tool_output
            }],
            "tools": tools,
            "reasoning": {"effort": "high", "summary": "auto"},
            "stream": true
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .text()
        .await
        .unwrap();
    let ev2 = sse_events(&sse2);
    for (i, ev) in ev2.iter().enumerate() {
        assert_eq!(ev["sequence_number"], i);
    }
    let completed2 = ev2.last().unwrap();
    assert_eq!(completed2["type"], "response.completed");
    let answer_text = completed2["response"]["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["type"] == "message")
        .unwrap()["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(answer_text.contains("Paris:19C;days=2;nonce=dsml-9421"), "{answer_text}");

    {
        let obs = observed.lock().unwrap();
        assert_eq!(obs.len(), 2);
        assert_eq!(obs[1].replayed_turns, 1, "Turn 1 must replay verbatim");
        assert_eq!(obs[1].retention, vec![ThinkingRetention::Keep]);
        assert!(obs[1].decoded.contains("<think>Check weather for Paris.</think>"));
        assert!(obs[1].decoded.contains("<｜User｜><tool_result>Paris:19C;days=2;nonce=dsml-9421</tool_result><｜Assistant｜><think>"));
    }

    // 3. WebSocket parallel multi-tool loop (store: false) with reversed tool outputs.
    let mut ws_req = format!("ws{}/v1/responses", &base[4..])
        .into_client_request()
        .unwrap();
    ws_req
        .headers_mut()
        .insert("Authorization", "Bearer dsml-test-token".parse().unwrap());
    let (mut ws, _) = connect_async(ws_req).await.unwrap();
    ws.send(Message::Text(
        json!({
            "type": "response.create",
            "model": "deepseek-v4.1-flash",
            "input": "Call both tools now",
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": true,
            "reasoning": {"effort": "high"},
            "store": false
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    let ws_resp1 = loop {
        let Some(Ok(Message::Text(txt))) = ws.next().await else {
            panic!("ws closed early");
        };
        let ev: Value = serde_json::from_str(&txt).unwrap();
        if ev["type"] == "response.completed" {
            break ev["response"].clone();
        }
    };
    let ws_calls: Vec<&Value> = ws_resp1["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["type"] == "function_call")
        .collect();
    assert_eq!(ws_calls.len(), 2);
    assert_eq!(ws_calls[0]["name"], "get_weather");
    assert_eq!(ws_calls[1]["name"], "lookup_note");

    // Feed tool outputs in reverse order: dialect must reorder to [c0, c1] and keep <think>.
    ws.send(Message::Text(
        json!({
            "type": "response.create",
            "model": "deepseek-v4.1-flash",
            "previous_response_id": ws_resp1["id"],
            "input": [
                {
                    "type": "function_call_output",
                    "call_id": ws_calls[1]["call_id"],
                    "output": "note=ops-ok"
                },
                {
                    "type": "function_call_output",
                    "call_id": ws_calls[0]["call_id"],
                    "output": "Paris:19C"
                }
            ],
            "tools": tools,
            "reasoning": {"effort": "high"},
            "store": false
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let ws_resp2 = loop {
        let Some(Ok(Message::Text(txt))) = ws.next().await else {
            panic!("ws closed early");
        };
        let ev: Value = serde_json::from_str(&txt).unwrap();
        if ev["type"] == "response.completed" {
            break ev["response"].clone();
        }
    };
    let ws_msg = ws_resp2["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["type"] == "message")
        .unwrap()["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(ws_msg.contains("Paris:19C"), "{ws_msg}");
    ws.close(None).await.unwrap();

    {
        let obs = observed.lock().unwrap();
        assert_eq!(obs.len(), 4);
        assert_eq!(obs[3].replayed_turns, 1);
        assert_eq!(obs[3].retention, vec![ThinkingRetention::Keep]);
        assert!(obs[3].decoded.contains("<think>Need both tools.</think>"));
        assert!(obs[3].decoded.contains("<｜User｜><tool_result>Paris:19C</tool_result>\n\n<tool_result>note=ops-ok</tool_result><｜Assistant｜><think>"));
    }

    // 4. /v1/chat/completions SSE streaming with DSML parallel tool calls.
    let chat_sse = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("dsml-test-token")
        .json(&json!({
            "model": "deepseek-v4.1-flash",
            "stream": true,
            "messages": [{"role": "user", "content": "Call both tools"}],
            "tools": [
                {"type": "function", "function": {"name": "get_weather", "parameters": tools[0]["parameters"]}},
                {"type": "function", "function": {"name": "lookup_note", "parameters": tools[1]["parameters"]}}
            ]
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(chat_sse.contains("data: [DONE]"));
    let chunks = sse_events(&chat_sse);
    let streamed_reasoning: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect();
    assert_eq!(streamed_reasoning, "Need both tools.");
    assert!(
        chunks
            .iter()
            .any(|c| c["choices"][0]["delta"]["tool_calls"].is_array())
    );
    assert!(
        chunks
            .iter()
            .any(|c| c["choices"][0]["finish_reason"] == "tool_calls")
    );

    app.begin_shutdown();
    server.abort();
}

#[path = "../../../tests/support/deepseek41.rs"]
mod checkpoint_fixture;

#[test]
fn native_checkpoint_admission_and_tool_result_prefill() {
    use vf_serve::{backend::{ContextScope, NoContextStore}, config::TextModelConfig, native::NativeText};

    let (fixture, _) = checkpoint_fixture::Fixture::new();
    let native = NativeText::load(TextModelConfig {
        id: "deepseek-fixture".into(),
        checkpoint: fixture.0.clone(),
        lane_base_bytes: Some(1),
        lane_bytes_per_token: Some(1),
        lane_reserve_tokens: 32,
        precision: PrecisionMode::Exact,
        convert_target: None,
        quant_cache_dir: Some(fixture.0.join("cache")), draft_model: None, draft_quant: None,
    }).unwrap();
    let manifest = vesperforge::deepseek41_loader::DeepSeek41Manifest::inspect(&fixture.0, false).unwrap();
    let minimum = native.minimum_resident_memory();
    let table = native.streamable_table_bytes();
    assert_eq!(minimum.wired, manifest.resident_bytes(false) - table);
    let cache = if table > 0 { vesperforge::load_policy::embed_cache_limit_bytes() as u64 } else { 0 };
    assert_eq!(
        minimum.peak - minimum.wired,
        vesperforge::load_policy::deepseek41_engram_cache_bytes(&manifest) + cache,
    );
    let mut device = native.start_device(None, Some(8 << 20), 4).unwrap();

    let request = TextRequest {
        scope: ContextScope::Durable,
        context_store: Arc::new(NoContextStore),
        id: "continued".into(),
        model: native.models().remove(0),
        input: json!([{"type": "function_call_output", "call_id": "lookup-1", "output": "token12"}]),
        instructions: Some("token9".into()),
        reasoning: json!({"effort": "high"}),
        history: vec![Turn {
            input: json!([{"type":"message", "role":"user", "content":"token10"}]),
            output: vec![
                json!({"type":"function_call", "call_id":"lookup-1", "name":"lookup", "arguments":"{}"}),
            ],
            replay: Vec::new(),
            tip: None,
        }],
        tools: vec![json!({"type":"function", "name":"lookup",
                          "parameters":{"type":"object", "properties":{}}})],
        tool_choice: json!("auto"),
        parallel_tool_calls: true,
        sampling: SamplingSpec::default(),
        precision: None,
        generate: true,
    };
    let PreparedText { lane, budget, mut run, .. } = native.prepare(request).unwrap();
    assert_eq!(budget.per_token, 105);
    let lane_memory = vesperforge::load_policy::deepseek41_lane_memory(
        &manifest.config, vesperforge::load_policy::deepseek41_cone_enabled(), 1,
    );
    assert_eq!(budget.base, lane_memory.base);
    assert!(budget.memory(32).unwrap().peak > budget.memory(32).unwrap().wired);
    let opened = device.open(0, lane.open).unwrap();
    let seed = device.prefill(0, &lane.readout).unwrap().unwrap();
    run.start(opened, seed).unwrap();
}

#[test]
fn wide_deepseek_startup_selects_dspark_at_its_wired_floor_and_keeps_one_cone_reserve() {
    use vesperforge::{
        deepseek41_loader::DeepSeek41Manifest,
        load_policy::{deepseek41_cone_enabled, deepseek41_lane_memory},
    };
    use vf_serve::{config::TextModelConfig, native::NativeText};

    let (fixture, _) = checkpoint_fixture::Fixture::new();
    fixture.add_dspark(false);
    let manifest = DeepSeek41Manifest::inspect(&fixture.0, true).unwrap();
    assert!(manifest.has_dspark_weights());
    let memory = deepseek41_lane_memory(&manifest.config, deepseek41_cone_enabled(), 32);
    let cone = memory.prefill_cone_bytes(32);
    assert_eq!(cone, memory.prefill_cone_bytes(4));
    assert!(cone > 0);
    let floor = manifest.device_projection_bytes(false, false, 32 * memory.decode_base_bytes() + cone);
    let inspect = |width, metal_cap, policy_cap| {
        let config = TextModelConfig {
            id: "deepseek-wide".into(),
            checkpoint: fixture.0.clone(),
            lane_base_bytes: Some(1),
            lane_bytes_per_token: Some(1),
            lane_reserve_tokens: 32,
            precision: PrecisionMode::Exact,
            convert_target: None,
            quant_cache_dir: Some(fixture.0.join("cache")), draft_model: None, draft_quant: None,
        };
        NativeText::load_with_limits(config, policy_cap, Some(metal_cap), width).unwrap()
    };

    let narrow = inspect(4, floor, None);
    assert_eq!(narrow.minimum_resident_memory().wired, manifest.resident_bytes(false) - narrow.streamable_table_bytes());
    let tight = inspect(32, floor, None);
    assert_eq!(tight.minimum_resident_memory().wired, manifest.trunk_bytes() + cone - tight.streamable_table_bytes());
    let peak = manifest.resident_bytes(false) + cone
        + vesperforge::load_policy::deepseek41_engram_cache_bytes(&manifest);
    let tight_peak = inspect(32, floor + 1, Some(peak - 1));
    assert_eq!(tight_peak.minimum_resident_memory().wired, manifest.trunk_bytes() + cone - tight_peak.streamable_table_bytes());
    let wide = Arc::new(inspect(32, floor + 1, Some(peak)));
    assert_eq!(wide.minimum_resident_memory().wired, manifest.resident_bytes(false) + cone - wide.streamable_table_bytes());
    assert_eq!(wide.startup_preflight_memory().peak, peak);
    assert_eq!(wide.lane_base_bytes(), memory.decode_base_bytes());

    let baseline = narrow.start_device(None, None, 4).unwrap();
    let weights = baseline.resident_weight_bytes().unwrap();
    drop(baseline);

    let startup = Arc::clone(&wide);
    let coordinator = Coordinator::with_text(
        DualGateBudget {
            metal_cap_bytes: floor + 1,
            policy_cap_bytes: 1 << 30,
            os_reserve_bytes: 0,
            max_active_lanes: 32,
        },
        Duration::ZERO,
        || 1 << 30,
        wide.resident_memory(),
        wide.startup_preflight_memory(),
        TextOptions { stall_limit: Duration::ZERO },
        move || startup.start_device(None, None, 32),
    ).unwrap().with_memory_pressure_sampler(|| 0);
    assert_eq!(wide.resident_memory().wired, weights + cone);
    assert_eq!(coordinator.resident_memory().wired, weights + cone);
}

#[test]
fn native_deepseek41_alias_without_jinja_binds_dsml_tools() {
    use vf_serve::{
        backend::{ContextScope, NoContextStore},
        config::TextModelConfig,
        native::NativeText,
    };

    let (fixture, _) = checkpoint_fixture::Fixture::new();
    let cfg_path = fixture.0.join("config.json");
    let mut cfg: Value = serde_json::from_slice(&std::fs::read(&cfg_path).unwrap()).unwrap();
    cfg["model_type"] = json!("deepseek41");
    cfg["text_config"]["model_type"] = json!("deepseek41");
    std::fs::write(&cfg_path, serde_json::to_vec(&cfg).unwrap()).unwrap();
    std::fs::remove_file(fixture.0.join("chat_template.jinja")).unwrap();

    let tok_path = fixture.0.join("tokenizer.json");
    let mut tok: Value = serde_json::from_slice(&std::fs::read(&tok_path).unwrap()).unwrap();
    {
        let vocab = tok["model"]["vocab"].as_object_mut().unwrap();
        for (old, new_tok, id) in [
            ("token20", "<｜DSML｜ calls>\n", 20),
            ("token21", "<｜DSML｜ invoke name=\"lookup\">\n", 21),
            (
                "token22",
                "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n",
                22,
            ),
            ("token23", "</｜DSML｜ invoke>\n", 23),
        ] {
            vocab.remove(old);
            vocab.insert(new_tok.to_owned(), json!(id));
        }
    }
    std::fs::write(&tok_path, serde_json::to_vec(&tok).unwrap()).unwrap();

    assert!(!fixture.0.join("chat_template.jinja").exists());
    let tok_cfg: Value =
        serde_json::from_slice(&std::fs::read(fixture.0.join("tokenizer_config.json")).unwrap())
            .unwrap();
    assert!(tok_cfg.get("chat_template").is_none());

    let native = NativeText::load(TextModelConfig {
        id: "deepseek41-alias".into(),
        checkpoint: fixture.0.clone(),
        lane_base_bytes: Some(1),
        lane_bytes_per_token: Some(1),
        lane_reserve_tokens: 32,
        precision: PrecisionMode::Exact,
        convert_target: None,
        quant_cache_dir: Some(fixture.0.join("cache")), draft_model: None, draft_quant: None,
    })
    .unwrap();
    let mut device = native.start_device(None, Some(8 << 20), 4).unwrap();
    let request = TextRequest {
        scope: ContextScope::Durable,
        context_store: Arc::new(NoContextStore),
        id: "alias-tool-turn".into(),
        model: native.models().remove(0),
        input: json!("token10"),
        instructions: Some("token9".into()),
        reasoning: json!({"effort": "high"}),
        history: Vec::new(),
        tools: vec![json!({
            "type": "function",
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        })],
        tool_choice: json!("auto"),
        parallel_tool_calls: true,
        sampling: SamplingSpec::default(),
        precision: None,
        generate: true,
    };
    let PreparedText { lane, mut run, .. } = native.prepare(request).unwrap();
    let opened = device.open(0, lane.open).unwrap();
    let _seed = device.prefill(0, &lane.readout).unwrap().unwrap();

    let mut events = Vec::new();
    let collect = |step: TextStep, events: &mut Vec<E>| -> bool {
        match step {
            TextStep::Decode(evs) => {
                events.extend(evs);
                false
            }
            TextStep::Finished { events: evs, terminal } => {
                events.extend(evs);
                events.push(terminal);
                true
            }
        }
    };
    assert!(!collect(run.start(opened, 6).unwrap(), &mut events));
    for id in [20u32, 21, 22, 23, 8] {
        assert!(!collect(run.accept(id).unwrap(), &mut events));
    }
    assert!(collect(run.accept(1).unwrap(), &mut events));
    assert!(
        events.iter().any(|ev| matches!(
            ev,
            E::ToolCallDone { name, arguments_json, .. }
                if name == "lookup" && arguments_json == r#"{"city":"Paris"}"#
        )),
        "expected DSML ToolCallDone event, got: {events:?}"
    );
}


fn production_deepseek_lane_budget(cone: bool, streams: usize) -> LaneBudget {
    let (fixture, _) = checkpoint_fixture::Fixture::new();
    let config = std::fs::read(fixture.0.join("config.json")).unwrap();
    let mut config: Value = serde_json::from_slice(&config).unwrap();
    let text = &mut config["text_config"];
    text["num_hidden_layers"] = json!(40);
    let config = serde_json::from_value(text.clone()).unwrap();
    let deepseek = vesperforge::load_policy::deepseek41_lane_memory(&config, cone, streams);
    LaneBudget {
        base: deepseek.base,
        per_token: deepseek.per_token,
        step_tokens: 4096,
        max_tokens: 16384,
        growth_peak_per_token: 0,
        deepseek41: Some(deepseek),
        qsa_paged: None,
    }
}

#[test]
fn four_deepseek_cones_require_their_wired_memory() {
    use vf_serve::governor::AdmissionDeny;

    for streams in [1, 2, 3, 4, 16, 32] {
        let stock = production_deepseek_lane_budget(false, streams).memory(8192).unwrap();
        let cone = production_deepseek_lane_budget(true, streams).memory(8192).unwrap();
        // A lone lane can take the widest chunk at every stream count.
        let expected_cone_delta = match deepseek41_prefill_chunk_for_streams(1) {
            1024 => 151_283_392,
            4096 => 277_161_664,
            _ => 193_242_816,
        };
        assert_eq!(cone.wired - stock.wired, expected_cone_delta, "streams={streams}");
        assert_eq!(cone.peak - stock.peak, expected_cone_delta, "streams={streams}");
    }
    let stock = production_deepseek_lane_budget(false, 4).memory(8192).unwrap();
    let cone = production_deepseek_lane_budget(true, 4).memory(8192).unwrap();
    let mut caps = DualGateBudget {
        metal_cap_bytes: 4 * stock.wired + 1,
        policy_cap_bytes: 4 * cone.peak,
        os_reserve_bytes: 0,
        max_active_lanes: 4,
    };
    let admit = |caps: &DualGateBudget, memory: Memory| {
        caps.check_admission(4 * memory.wired, 4 * memory.peak, 4 * memory.peak, u64::MAX)
    };
    assert!(admit(&caps, stock).is_ok());
    assert_eq!(
        admit(&caps, cone),
        Err(AdmissionDeny::DeviceWiredExceeded { projected: 4 * cone.wired, cap: caps.metal_cap_bytes }),
    );
    caps.metal_cap_bytes = 4 * cone.wired;
    assert!(admit(&caps, cone).is_ok());
    caps.policy_cap_bytes = 4 * cone.peak - 1;
    assert!(admit(&caps, stock).is_ok());
    assert_eq!(
        admit(&caps, cone),
        Err(AdmissionDeny::PolicyPeakExceeded { projected: 4 * cone.peak, cap: caps.policy_cap_bytes }),
    );
    caps.policy_cap_bytes = 4 * cone.peak;
    assert!(admit(&caps, cone).is_ok());
}

/// A 64 GiB and a 256 GiB host admit the lanes that fit beside one step surplus. One byte less
/// of room rejects the last lane, for every count of active lanes.
#[test]
fn deepseek_hosts_admit_active_lanes_beside_one_step_surplus() {
    use vf_serve::governor::AdmissionDeny;

    let budget = production_deepseek_lane_budget(true, 4);
    let surplus = budget.deepseek41.unwrap().wide_step_surplus_bytes();
    let lane = budget.memory(8192).unwrap();
    for host_gib in [64u64, 256] {
        let caps = DualGateBudget::for_host_memory(host_gib << 30);
        for active in 1..=4u64 {
            let lanes = Memory { wired: active * lane.wired, peak: active * lane.peak };
            let model = caps.policy_cap_bytes - lanes.peak - surplus;
            let admit = |model: u64| {
                caps.check_admission(
                    lanes.wired, model + surplus + lanes.peak, surplus + lanes.peak, u64::MAX,
                )
            };
            assert!(admit(model).is_ok(), "{host_gib} GiB, {active} lanes");
            assert_eq!(
                admit(model + 1),
                Err(AdmissionDeny::PolicyPeakExceeded {
                    projected: caps.policy_cap_bytes + 1,
                    cap: caps.policy_cap_bytes,
                }),
                "{host_gib} GiB, {active} lanes",
            );
        }
    }
}

/// The served device reports deferred prefill, so short prompts step apart from the long lanes
/// and leave their cohort whole. Every lane keeps the tokens of a lone run.
#[test]
fn served_short_prompts_leave_the_long_cohort_whole() {
    use vesperforge::text_engine::{Event, LaneId, PREFILL_SHORT_TOKENS, TextEngine};
    use vf_serve::{config::TextModelConfig, native::NativeText};

    let (fixture, _) = checkpoint_fixture::Fixture::new();
    let path = fixture.0.join("config.json");
    let mut config: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    config["text_config"]["max_position_embeddings"] = json!(8192);
    std::fs::write(&path, config.to_string()).unwrap();
    let native = NativeText::load_with_limits(TextModelConfig {
        id: "deepseek-served-short".into(),
        checkpoint: fixture.0.clone(),
        lane_base_bytes: Some(1),
        lane_bytes_per_token: Some(1),
        lane_reserve_tokens: 32,
        precision: PrecisionMode::Auto,
        convert_target: None,
        quant_cache_dir: Some(fixture.0.join("cache")), draft_model: None, draft_quant: None,
    }, None, None, 4)
    .unwrap();
    let device = native.start_device(None, Some(8 << 20), 4).unwrap();
    assert_eq!(device.defers_prefill(), vesperforge::load_policy::deepseek41_cone_enabled());
    let spy = CohortSpy::new(device, &[]);
    let cohorts = spy.cohorts.clone();
    let steps = spy.steps.clone();
    let mut engine = TextEngine::new(Box::new(spy));
    let spec = |lane: u32, len: u32| LaneSpec {
        open: SessionOpen {
            prompt: (0..len).map(|t| 9 + (t * 7 + lane * 31) % 190).collect(),
            context: None,
            stop_ids: Vec::new(),
            mode: PrecisionMode::Auto,
            plan: Plan::EXACT,
            mtp: false,
            dflash2: false,
            snapshots: None,
            media: Vec::new(),
            qsa_paging: Default::default(),
        },
        readout: Readout { spec: SamplingSpec::default(), mask: None },
        limit: 4,
    };
    fn collect_tokens(events: Vec<Event>, tokens: &mut HashMap<LaneId, Vec<u32>>) {
        for event in events {
            match event {
                Event::Started { lane, token } => tokens.entry(lane).or_default().push(token),
                Event::Tokens { lane, tokens: more } => tokens.entry(lane).or_default().extend(more),
                Event::Failed { error, .. } => panic!("lane failed: {error}"),
                _ => {}
            }
        }
    }
    let lens = [4200u32, 4200, 300, 900];
    let expected: Vec<Vec<u32>> = lens.iter().enumerate().map(|(lane, &len)| {
        let mut tokens = HashMap::new();
        let (id, _) = engine.admit(spec(lane as u32, len)).unwrap();
        while engine.has_work() {
            collect_tokens(engine.tick(), &mut tokens);
        }
        engine.release(id);
        tokens.remove(&id).unwrap()
    }).collect();

    let mut tokens = HashMap::new();
    let mut ids = Vec::new();
    for lane in 0..2 {
        ids.push(engine.admit(spec(lane, lens[lane as usize])).unwrap().0);
    }
    collect_tokens(engine.tick(), &mut tokens);
    let long = cohorts.lock().unwrap()[&0].expect("a long prefill cohort");
    steps.lock().unwrap().clear();
    for lane in 2..4 {
        ids.push(engine.admit(spec(lane, lens[lane as usize])).unwrap().0);
    }
    while ids[2..].iter().any(|id| !tokens.contains_key(id)) {
        collect_tokens(engine.tick(), &mut tokens);
        assert!(ids[..2].iter().all(|id| !tokens.contains_key(id)), "the short prompts finish first");
        assert_eq!(cohorts.lock().unwrap()[&0], Some(long));
        assert_eq!(cohorts.lock().unwrap()[&1], Some(long));
    }
    while engine.has_work() {
        collect_tokens(engine.tick(), &mut tokens);
    }
    let steps = steps.lock().unwrap();
    assert!(steps.iter().any(|slots| slots.iter().all(|&slot| slot < 2)));
    assert!(steps.iter().any(|slots| slots.iter().all(|&slot| slot >= 2)));
    assert!(steps.iter().all(|slots| slots.iter().all(|&slot| slot < 2) || slots.iter().all(|&slot| slot >= 2)),
        "a step mixed short and long lanes: {steps:?}");
    for (lane, id) in ids.iter().enumerate() {
        assert_eq!(tokens[id], expected[lane], "lane {lane}");
    }
    assert!(lens[0] as usize > PREFILL_SHORT_TOKENS);
}

#[test]
fn deepseek41_two_phase_load_reuses_preflight_streams_for_budget_and_model_parity() {
    use vf_serve::{config::TextModelConfig, native::NativeText};

    let (fixture, _) = checkpoint_fixture::Fixture::new();
    let raw = std::fs::read(fixture.0.join("config.json")).unwrap();
    let mut cfg_val: Value = serde_json::from_slice(&raw).unwrap();
    cfg_val["text_config"]["num_hidden_layers"] = json!(40);
    let prod_cfg = serde_json::from_value(cfg_val["text_config"].clone()).unwrap();

    for (preflight_lanes, start_lanes) in [(4usize, 2usize), (2, 4), (32, 1), (1, 32)] {
        let config = TextModelConfig {
            id: format!("deepseek-two-phase-{preflight_lanes}-to-{start_lanes}"),
            checkpoint: fixture.0.clone(),
            lane_base_bytes: Some(1),
            lane_bytes_per_token: Some(1),
            lane_reserve_tokens: 32,
            precision: PrecisionMode::Exact,
            convert_target: None,
            quant_cache_dir: Some(fixture.0.join("cache")), draft_model: None, draft_quant: None,
        };
        let native = NativeText::load_with_limits(config, None, None, preflight_lanes).unwrap();
        let resolved = native.resolved_device_streams(start_lanes);
        assert_eq!(resolved, preflight_lanes, "preflight={preflight_lanes} start={start_lanes}");

        let preflight_chunk = deepseek41_prefill_chunk_for_streams(preflight_lanes);
        let start_chunk = deepseek41_prefill_chunk_for_streams(resolved);
        assert_eq!(start_chunk, preflight_chunk);

        let preflight_mem = vesperforge::load_policy::deepseek41_lane_memory(&prod_cfg, true, preflight_lanes);
        let start_mem = vesperforge::load_policy::deepseek41_lane_memory(&prod_cfg, true, resolved);
        assert_eq!(start_mem.base, preflight_mem.base);
        assert_eq!(
            start_mem.forward_workspace_peak_bytes(8192),
            preflight_mem.forward_workspace_peak_bytes(8192),
        );
    }
}

#[test]
fn four_deepseek_lanes_budget_copy_history_host_peak_without_inflating_wired() {
    use vf_serve::governor::AdmissionDeny;

    let (fixture, _) = checkpoint_fixture::Fixture::new();
    let raw = std::fs::read(fixture.0.join("config.json")).unwrap();
    let mut cfg_val: Value = serde_json::from_slice(&raw).unwrap();
    cfg_val["text_config"]["num_hidden_layers"] = json!(40);
    let config = serde_json::from_value(cfg_val["text_config"].clone()).unwrap();
    let make_budget = |copy: bool| {
        let ds = vesperforge::load_policy::deepseek41_lane_memory_with_copy(&config, true, copy, 4);
        LaneBudget {
            base: ds.base,
            per_token: ds.per_token,
            step_tokens: 4096,
            max_tokens: 16384,
            growth_peak_per_token: 0,
            deepseek41: Some(ds),
            qsa_paged: None,
        }
    };
    let off = make_budget(false).memory(8192).unwrap();
    let on = make_budget(true).memory(8192).unwrap();
    assert_eq!(on.wired, off.wired);
    assert_eq!(on.peak - off.peak, vesperforge::load_policy::COPY_HISTORY_HOST_BYTES);
    assert_eq!(4 * (on.peak - off.peak), 16 * (1 << 20));
    let mut caps = DualGateBudget {
        metal_cap_bytes: 4 * off.wired,
        policy_cap_bytes: 4 * on.peak - 1,
        os_reserve_bytes: 0,
        max_active_lanes: 4,
    };
    let admit = |caps: &DualGateBudget, memory: Memory| {
        caps.check_admission(4 * memory.wired, 4 * memory.peak, 4 * memory.peak, u64::MAX)
    };
    assert!(admit(&caps, off).is_ok());
    assert_eq!(
        admit(&caps, on),
        Err(AdmissionDeny::PolicyPeakExceeded { projected: 4 * on.peak, cap: caps.policy_cap_bytes }),
    );
    caps.policy_cap_bytes = 4 * on.peak;
    assert!(admit(&caps, on).is_ok());
}

#[test]
fn slab_growth_rechecks_host_peak_when_the_lease_expands() {
    use vf_serve::governor::AdmissionDeny;

    let lane = production_deepseek_lane_budget(false, 4);
    let last = lane.memory(4096).unwrap();
    let next = lane.memory(8192).unwrap();
    let clock = 1 << 30;
    assert_eq!(lane.per_token, 890);
    assert_eq!(next.peak - last.peak - (next.wired - last.wired), 4096 * 356);
    let mut caps = DualGateBudget {
        metal_cap_bytes: next.wired,
        policy_cap_bytes: last.peak + (next.wired - last.wired) + clock,
        os_reserve_bytes: 0,
        max_active_lanes: 4,
    };
    let admit = |caps: &DualGateBudget, memory: Memory| {
        caps.check_admission(memory.wired, memory.peak + clock, memory.peak, u64::MAX)
    };
    assert!(admit(&caps, last).is_ok());
    assert_eq!(
        admit(&caps, next),
        Err(AdmissionDeny::PolicyPeakExceeded { projected: next.peak + clock, cap: caps.policy_cap_bytes }),
    );
    caps.policy_cap_bytes = next.peak + clock;
    assert!(admit(&caps, next).is_ok());
}

#[test]
fn cohort_forward_workspace_rejects_under_two_gib_headroom_for_four_2048_lanes() {
    use vf_serve::governor::AdmissionDeny;

    let lane = production_deepseek_lane_budget(false, 4);
    let m = lane.memory(2048).unwrap();
    // Scaled 8-layer production cohort forward peak at M=4096 (four 1024-row chunks,
    // half the M=8192 3,220.19 MiB measurement after fused hc_pre, hc_post, moe_sum).
    // Budget must strictly exceed the measured peak and reject under 2 GiB headroom
    // while fitting inside a 5 GiB independent workspace headroom.
    let measured_8l_floor: u64 = 1611 << 20;
    let headroom_2_gib: u64 = 2 << 30;
    let headroom_5_gib: u64 = 5 << 30;
    assert!(4 * m.peak > measured_8l_floor, "4-lane peak must exceed measured 8-layer MLX peak");
    assert!(4 * m.peak > headroom_2_gib, "4-lane peak must exceed 2 GiB headroom");
    assert!(4 * m.peak < headroom_5_gib, "4-lane peak should stay within 5 GiB independent bound");

    let mut caps = DualGateBudget {
        metal_cap_bytes: 4 * m.wired,
        policy_cap_bytes: headroom_2_gib,
        os_reserve_bytes: 0,
        max_active_lanes: 4,
    };
    let admit = |caps: &DualGateBudget| {
        caps.check_admission(4 * m.wired, 4 * m.peak, 4 * m.peak, u64::MAX)
    };
    assert_eq!(
        admit(&caps),
        Err(AdmissionDeny::PolicyPeakExceeded { projected: 4 * m.peak, cap: headroom_2_gib }),
    );
    caps.policy_cap_bytes = headroom_5_gib;
    assert!(admit(&caps).is_ok());
}

/// Where the device thread waits until the test opens the gate.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Hold {
    /// Inside the first open.
    Open,
    /// After a cohort prefill of `width` lanes.
    AfterCohort(usize),
    /// Before a cohort prefill of `width` lanes.
    BeforeCohort(usize),
}

#[derive(Default)]
struct Gate {
    /// Holds reached and holds opened.
    state: Mutex<(usize, usize)>,
    changed: std::sync::Condvar,
}

impl Gate {
    fn reached(&self) -> bool {
        let state = self.state.lock().unwrap();
        state.0 > state.1
    }

    fn open(&self) {
        self.state.lock().unwrap().1 += 1;
        self.changed.notify_all();
    }

    fn wait(&self) {
        let mut state = self.state.lock().unwrap();
        state.0 += 1;
        let target = state.0;
        while state.1 < target {
            state = self.changed.wait(state).unwrap();
        }
    }
}

/// Forwards every call to the native device and records the prefill cohort that each open
/// slot reports after the calls that move device state. The device thread waits at each
/// hold in turn.
struct CohortSpy {
    inner: Box<dyn Device>,
    cohorts: Arc<Mutex<std::collections::BTreeMap<usize, Option<u64>>>>,
    /// Slots of each prefill step.
    steps: Arc<Mutex<Vec<Vec<usize>>>>,
    holds: std::collections::VecDeque<Hold>,
    gate: Arc<Gate>,
    stops: Arc<Stops>,
}

/// Makes a prefill step wait between two layers until the scheduler wants it to stop. Dropping
/// its [`StopGuard`] ends every wait, so a failed test still joins the device thread.
#[derive(Default)]
struct Stops {
    armed: AtomicUsize,
    aborted: AtomicBool,
    /// Steps that reached their wait.
    reached: tokio::sync::watch::Sender<usize>,
    /// Open slots of the device.
    open: tokio::sync::watch::Sender<usize>,
}

struct StopGuard(Arc<Stops>);

impl Drop for StopGuard {
    fn drop(&mut self) {
        self.0.aborted.store(true, Ordering::SeqCst);
    }
}

impl CohortSpy {
    fn new(inner: Box<dyn Device>, holds: &[Hold]) -> Self {
        Self { inner, cohorts: Arc::default(), steps: Arc::default(), holds: holds.iter().copied().collect(), gate: Arc::default(), stops: Arc::default() }
    }

    fn hold(&mut self, hold: Hold) {
        if self.holds.front() == Some(&hold) {
            self.holds.pop_front();
            self.gate.wait();
        }
    }

    fn refresh(&self) {
        let mut cohorts = self.cohorts.lock().unwrap();
        let slots: Vec<usize> = cohorts.keys().copied().collect();
        for slot in slots {
            cohorts.insert(slot, self.inner.facts(slot).prefill_cohort);
        }
        self.stops.open.send_replace(cohorts.len());
    }
}

impl Device for CohortSpy {
    fn defers_prefill(&self) -> bool {
        self.inner.defers_prefill()
    }
    fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
        self.hold(Hold::Open);
        let opened = self.inner.open(slot, open)?;
        self.cohorts.lock().unwrap().insert(slot, None);
        self.refresh();
        Ok(opened)
    }
    fn close(&mut self, slot: usize) {
        self.inner.close(slot);
        self.cohorts.lock().unwrap().remove(&slot);
        self.refresh();
    }
    fn set_context_limit(&mut self, slot: usize, context_len: usize) -> std::result::Result<(), TextError> {
        self.inner.set_context_limit(slot, context_len)
    }
    fn facts(&self, slot: usize) -> Facts {
        self.inner.facts(slot)
    }
    fn prefill(&mut self, slot: usize, readout: &Readout) -> std::result::Result<Option<u32>, TextError> {
        self.steps.lock().unwrap().push(vec![slot]);
        let outcome = self.inner.prefill(slot, readout);
        self.refresh();
        outcome
    }
    fn prefill_cohort(&mut self, slots: &[usize], readouts: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> {
        self.hold(Hold::BeforeCohort(slots.len()));
        self.steps.lock().unwrap().push(slots.to_vec());
        let outcomes = self.inner.prefill_cohort(slots, readouts);
        self.refresh();
        self.hold(Hold::AfterCohort(slots.len()));
        outcomes
    }
    fn prefill_until(
        &mut self, slots: &[usize], readouts: &[Readout], stop: &mut dyn FnMut(Duration) -> bool,
    ) -> Option<Vec<std::result::Result<CohortPrefill, TextError>>> {
        self.hold(Hold::BeforeCohort(slots.len()));
        self.steps.lock().unwrap().push(slots.to_vec());
        let stops = self.stops.clone();
        let mut stop = |now| {
            if stops.armed.load(Ordering::SeqCst) == 0 {
                return stop(now);
            }
            stops.armed.fetch_sub(1, Ordering::SeqCst);
            stops.reached.send_modify(|reached| *reached += 1);
            loop {
                if stop(now) {
                    return true;
                }
                if stops.aborted.load(Ordering::SeqCst) {
                    return false;
                }
                std::thread::yield_now();
            }
        };
        let outcomes = self.inner.prefill_until(slots, readouts, &mut stop);
        self.refresh();
        if outcomes.is_some() {
            self.hold(Hold::AfterCohort(slots.len()));
        }
        outcomes
    }
    fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
        let outcomes = self.inner.decode(lanes);
        self.refresh();
        outcomes
    }
    fn decode_one(&mut self, slot: usize, token: u32, readout: &Readout) -> std::result::Result<u32, TextError> {
        let outcome = self.inner.decode_one(slot, token, readout);
        self.refresh();
        outcome
    }
    fn mtp_draft(&mut self, slot: usize, token: u32) -> std::result::Result<u32, TextError> {
        self.inner.mtp_draft(slot, token)
    }
    fn mtp_verify(&mut self, lanes: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> {
        self.inner.mtp_verify(lanes)
    }
    fn mtp_verify_constrained(&mut self, slot: usize, token: u32, draft: u32, max_rows: usize, constraint: &mut vesperforge::grammar::Constraint) -> std::result::Result<MtpStep, TextError> {
        self.inner.mtp_verify_constrained(slot, token, draft, max_rows, constraint)
    }
    fn dflash2_verify_constrained(&mut self, slot: usize, token: u32, max_rows: usize, readout: &Readout, constraint: &mut vesperforge::grammar::Constraint) -> std::result::Result<vesperforge::text::DFlash2Step, TextError> {
        self.inner.dflash2_verify_constrained(slot, token, max_rows, readout, constraint)
    }
    fn copy_step(&mut self, slot: usize, token: u32, max_rows: usize) -> std::result::Result<CopyStep, TextError> {
        let outcome = self.inner.copy_step(slot, token, max_rows);
        self.refresh();
        outcome
    }
    fn capture(&mut self, slot: usize, ragged: bool) -> std::result::Result<Option<[u8; 32]>, TextError> {
        let tip = self.inner.capture(slot, ragged);
        self.refresh();
        tip
    }
    fn resident_weight_bytes(&self) -> Option<u64> {
        self.inner.resident_weight_bytes()
    }
    fn host_cache_memory(&self) -> Option<(u64, u64)> {
        self.inner.host_cache_memory()
    }
    fn streamed_table_bytes(&self) -> u64 {
        self.inner.streamed_table_bytes()
    }
    fn take_evicted_table_bytes(&mut self) -> u64 {
        self.inner.take_evicted_table_bytes()
    }
    fn evict(&mut self) -> u64 {
        self.inner.evict()
    }
    fn now(&self) -> Duration {
        self.inner.now()
    }
}

/// Four greedy `auto` lanes of a 1000-token prompt on the native device. Lane 0 captures a snapshot
/// at each 256-token boundary. A block export keeps the shared cohort in place, whether lane 0
/// writes the block or the store already holds it, so the next shared chunk stays in the same
/// cohort. A released lane reports the cohort its peers still hold, which keeps its memory lease
/// until the cohort is gone.
#[test]
fn native_cancelled_cohort_lane_reports_the_cohort_its_peers_hold() {
    use vesperforge::{
        session_cache::{CacheScope, Domain, SessionCache},
        text_engine::{LaneId, Snapshots, TextEngine},
    };
    use vf_serve::{config::TextModelConfig, native::NativeText};

    let (fixture, _) = checkpoint_fixture::Fixture::new();
    let native = NativeText::load(TextModelConfig {
        id: "deepseek-cohort".into(),
        checkpoint: fixture.0.clone(),
        lane_base_bytes: Some(1),
        lane_bytes_per_token: Some(1),
        lane_reserve_tokens: 32,
        precision: PrecisionMode::Auto,
        convert_target: None,
        quant_cache_dir: Some(fixture.0.join("cache")), draft_model: None, draft_quant: None,
    })
    .unwrap();
    let spy = CohortSpy::new(native.start_device(None, Some(8 << 20), 4).unwrap(), &[]);
    let cohorts = spy.cohorts.clone();
    let mut engine = TextEngine::new(Box::new(spy));
    let cache = Arc::new(SessionCache::open(&fixture.0.join("snapshots")).unwrap());
    let reported = |slot: usize| cohorts.lock().unwrap()[&slot];

    let admit = |engine: &mut TextEngine| -> Vec<LaneId> {
        (0..4u32)
            .map(|lane| {
                let prompt = (0..1000u32).map(|t| 9 + (t * 7 + lane * 31) % 190).collect();
                let snapshots = (lane == 0).then(|| Snapshots {
                    scope: CacheScope::durable(cache.clone()),
                    canonical: Domain::new([7; 32], vec![1]),
                    ragged: Domain::new([7; 32], vec![2]),
                    plan: None,
                    restored: None,
                    weights: Default::default(),
                });
                let open = SessionOpen {
                    prompt,
                    context: None,
                    stop_ids: Vec::new(),
                    mode: PrecisionMode::Auto,
                    plan: Plan::EXACT,
                    mtp: false, dflash2: false,
                    qsa_paging: Default::default(),
                    snapshots, media: Vec::new() };
                let readout = Readout { spec: SamplingSpec::default(), mask: None };
                engine.admit(LaneSpec { open, readout, limit: 1 }).unwrap().0
            })
            .collect()
    };
    let drain = |engine: &mut TextEngine, lanes: &[LaneId]| {
        while engine.has_work() {
            assert!(!engine.tick().iter().any(|event| matches!(event, vesperforge::text_engine::Event::Failed { .. })));
        }
        for &lane in lanes {
            assert_eq!(engine.release(lane), None);
        }
    };

    // The store is empty, so lane 0 exports its first block and the cohort stays in place.
    let lanes = admit(&mut engine);
    engine.tick();
    let first = reported(0).expect("a shared prefill cohort");
    assert!((1..4).all(|slot| reported(slot) == Some(first)));
    engine.tick();
    let second = reported(1).expect("a shared prefill cohort");
    assert_eq!(second, first);
    assert!((0..4).all(|slot| reported(slot) == Some(first)));
    assert!(engine.cohort_active(first));
    assert_eq!(engine.release(lanes[1]), Some(first));
    assert!(engine.cohort_active(first));
    // The three remaining lanes no longer match the width of the cohort.
    engine.tick();
    assert!(!engine.cohort_active(first));
    drain(&mut engine, &[lanes[0], lanes[2], lanes[3]]);
    assert!(cohorts.lock().unwrap().is_empty());

    // The store holds the first block now, so lane 0 skips its export and keeps the cohort.
    let lanes = admit(&mut engine);
    engine.tick();
    let held = reported(0).expect("a shared prefill cohort");
    engine.tick();
    assert!((0..4).all(|slot| reported(slot) == Some(held)));
    assert_eq!(engine.release(lanes[0]), Some(held));
    assert!(engine.cohort_active(held));
    engine.tick();
    assert!(!engine.cohort_active(held));
    drain(&mut engine, &lanes[1..]);
    assert!(cohorts.lock().unwrap().is_empty());
}

/// The daemon on the native device: four `auto` lanes share one prefill cohort and a fifth lane
/// does not fit beside them. Cancelling one lane after the first shared chunk keeps its
/// memory lease while its peers hold the cohort, so the fifth lane gets `memory_pressure`.
/// Once the peers flush the cohort, the lease returns and the fifth lane runs.
#[tokio::test(flavor = "multi_thread")]
async fn native_cancelled_cohort_lane_keeps_its_lease_until_the_cohort_flushes() {
    use vf_serve::{
        backend::{ContextScope, NoContextStore, TextEngineBackend},
        config::TextModelConfig,
        native::NativeText,
    };

    async fn until(pred: impl Fn() -> bool) {
        tokio::time::timeout(Duration::from_secs(60), async {
            while !pred() {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        })
        .await
        .expect("the expected condition was not reached");
    }

    let (fixture, _) = checkpoint_fixture::Fixture::new();
    let native = Arc::new(
        NativeText::load(TextModelConfig {
            id: "deepseek-cohort".into(),
            checkpoint: fixture.0.clone(),
            lane_base_bytes: Some(1),
            lane_bytes_per_token: Some(1),
            lane_reserve_tokens: 32,
            precision: PrecisionMode::Auto,
            convert_target: None,
            quant_cache_dir: Some(fixture.0.join("cache")), draft_model: None, draft_quant: None,
        })
        .unwrap(),
    );
    // Every lane has a 600-word prompt, so it prefills in three chunks.
    let input = |lane: u32| -> String {
        (0..600u32).map(|t| format!("token{}", 9 + (t * 7 + lane * 31) % 190)).collect::<Vec<_>>().join(" ")
    };
    // Load once on this thread to learn the resident weights and the lease of one lane.
    let lane = {
        let _device = native.start_device(None, Some(8 << 20), 4).unwrap();
        let prepared = native
            .prepare(TextRequest {
                scope: ContextScope::Durable,
                context_store: Arc::new(NoContextStore),
                id: "probe".into(),
                model: native.models().remove(0),
                input: json!(input(1)),
                instructions: None,
                reasoning: Value::Null,
                history: Vec::new(),
                tools: Vec::new(),
                tool_choice: json!("auto"),
                parallel_tool_calls: true,
                sampling: SamplingSpec { max_output_tokens: Some(1), ..SamplingSpec::default() },
                precision: None,
                generate: true,
            })
            .unwrap();
        prepared.budget.memory(prepared.budget.reserve(prepared.lane.open.prompt.len() as u64)).unwrap()
    };
    let resident = native.resident_memory();
    // Four leases fit and a fifth one does not.
    let budget = DualGateBudget {
        metal_cap_bytes: resident.wired + 4 * lane.wired + lane.wired / 2,
        policy_cap_bytes: u64::MAX,
        os_reserve_bytes: 0,
        max_active_lanes: 8,
    };
    let holds = [Hold::Open, Hold::AfterCohort(4), Hold::BeforeCohort(3)];
    let gate = Arc::new(Mutex::new(None));
    let (init, gate_slot) = (native.clone(), gate.clone());
    let device = Coordinator::with_text(
        budget,
        Duration::from_millis(50),
        || u64::MAX,
        resident,
        resident,
        TextOptions { stall_limit: Duration::from_secs(60) },
        move || {
            let spy = CohortSpy::new(init.start_device(None, Some(8 << 20), 4)?, &holds);
            *gate_slot.lock().unwrap() = Some((spy.gate.clone(), spy.cohorts.clone()));
            Ok(Box::new(spy))
        },
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let (gate, cohorts) = gate.lock().unwrap().clone().expect("a started device");
    let open_lanes = || cohorts.lock().unwrap().len();

    let dir = tempfile::tempdir().unwrap();
    let config = Config { database: dir.path().join("serve.db"), websocket: true, ..Config::default() };
    let app = App::new(config, None, native.clone(), Arc::new(vf_serve::native::NoImages), device).await.unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::builder().timeout(Duration::from_secs(120)).build().unwrap();
    let request = |lane: u32| json!({"model": "deepseek-cohort", "input": input(lane), "max_output_tokens": 1});
    let respond = |lane: u32| {
        let request = client.post(format!("{base}/v1/responses")).json(&request(lane));
        tokio::spawn(async move { request.send().await.unwrap() })
    };

    let ws_request = format!("ws{}/v1/responses", &base[4..]).into_client_request().unwrap();
    let (mut ws, _) = connect_async(ws_request).await.unwrap();
    let mut create = request(1);
    create["type"] = json!("response.create");
    create["store"] = json!(false);
    ws.send(Message::Text(create.to_string().into())).await.unwrap();
    until(|| gate.reached()).await;
    let peers: Vec<_> = (2..=4).map(respond).collect();
    until(|| app.device.submitted_text_lanes() == 4).await;
    gate.open();

    // The four lanes share one cohort after their first chunk.
    until(|| gate.reached()).await;
    let shared = cohorts.lock().unwrap().values().copied().collect::<Vec<_>>();
    assert_eq!(shared.len(), 4);
    assert!(shared[0].is_some() && shared.iter().all(|&cohort| cohort == shared[0]), "{shared:?}");
    ws.close(None).await.unwrap();
    while let Some(Ok(_)) = ws.next().await {}
    gate.open();

    // The three peers wait before the chunk that flushes the cohort.
    until(|| gate.reached()).await;
    assert_eq!(open_lanes(), 3);
    assert_eq!(app.device.active_lanes(), 4);
    let rejected = respond(5).await.unwrap();
    assert_eq!(rejected.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
    let body: Value = rejected.json().await.unwrap();
    assert_eq!(body["error"]["code"], "memory_pressure");

    gate.open();
    until(|| app.device.active_lanes() <= 3).await;
    let admitted = respond(5).await.unwrap();
    assert_eq!(admitted.status(), reqwest::StatusCode::OK);
    for peer in peers {
        assert_eq!(peer.await.unwrap().status(), reqwest::StatusCode::OK);
    }
    until(|| {
        app.device.active_lanes() == 0
            && app.device.submitted_text_lanes() == 0
            && open_lanes() == 0
    })
    .await;

    app.begin_shutdown();
    server.abort();
}

/// The daemon on the native device: a short request that arrives inside a long prefill step stops
/// it between two layers and prefills first. The long request keeps its output. A client that
/// leaves while its step runs frees the lane without the rest of the step.
#[tokio::test(flavor = "multi_thread")]
async fn native_long_prefill_step_stops_for_a_short_request_and_a_cancelled_client() {
    use vf_serve::{config::TextModelConfig, native::NativeText};

    /// Wait for a value that the device thread reports. The limit only turns a hang into a failure.
    async fn until(reports: &tokio::sync::watch::Sender<usize>, value: usize) {
        tokio::time::timeout(Duration::from_secs(60), reports.subscribe().wait_for(|now| *now == value))
            .await
            .expect("the device did not report the expected value")
            .unwrap();
    }

    let (fixture, _) = checkpoint_fixture::Fixture::new();
    let path = fixture.0.join("config.json");
    let mut config: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    config["text_config"]["max_position_embeddings"] = json!(8192);
    std::fs::write(&path, config.to_string()).unwrap();
    let native = Arc::new(
        NativeText::load(TextModelConfig {
            id: "deepseek-stop".into(),
            checkpoint: fixture.0.clone(),
            lane_base_bytes: Some(1),
            lane_bytes_per_token: Some(1),
            lane_reserve_tokens: 32,
            precision: PrecisionMode::Auto,
            convert_target: None,
            quant_cache_dir: Some(fixture.0.join("cache")), draft_model: None, draft_quant: None,
        })
        .unwrap(),
    );
    let budget = DualGateBudget {
        metal_cap_bytes: u64::MAX, policy_cap_bytes: u64::MAX, os_reserve_bytes: 0, max_active_lanes: 8,
    };
    let shared = Arc::new(Mutex::new(None));
    let (init, slot) = (native.clone(), shared.clone());
    let device = Coordinator::with_text(
        budget,
        Duration::from_millis(50),
        || u64::MAX,
        native.resident_memory(),
        native.resident_memory(),
        TextOptions { stall_limit: Duration::from_secs(60) },
        move || {
            let spy = CohortSpy::new(init.start_device(None, Some(8 << 20), 4)?, &[]);
            *slot.lock().unwrap() = Some((spy.stops.clone(), spy.steps.clone()));
            Ok(Box::new(spy))
        },
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let (stops, steps) = shared.lock().unwrap().clone().expect("a started device");
    let dir = tempfile::tempdir().unwrap();
    let config = Config { database: dir.path().join("serve.db"), websocket: true, ..Config::default() };
    let app = App::new(config, None, native.clone(), Arc::new(vf_serve::native::NoImages), device).await.unwrap();
    // Declared after the app, so a failure ends the waits before the app joins the device thread.
    let _guard = StopGuard(stops.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::builder().timeout(Duration::from_secs(120)).build().unwrap();
    let request = |lane: u32, words: u32| {
        let input = (0..words).map(|t| format!("token{}", 9 + (t * 7 + lane * 31) % 190)).collect::<Vec<_>>().join(" ");
        json!({"model": "deepseek-stop", "input": input, "max_output_tokens": 4})
    };
    let respond = |lane: u32, words: u32| {
        let request = client.post(format!("{base}/v1/responses")).json(&request(lane, words));
        tokio::spawn(async move {
            let response = request.send().await.unwrap();
            assert_eq!(response.status(), reqwest::StatusCode::OK);
            response.json::<Value>().await.unwrap()["output"].clone()
        })
    };
    let text = |output: &Value| -> Vec<Value> {
        output.as_array().unwrap().iter().map(|item| item["content"].clone()).collect()
    };
    let (long, short) = (text(&respond(1, 3000).await.unwrap()), text(&respond(2, 100).await.unwrap()));
    until(&stops.open, 0).await;

    steps.lock().unwrap().clear();
    stops.armed.store(1, Ordering::SeqCst);
    let first = respond(1, 3000);
    until(&stops.reached, 1).await;
    let second = respond(2, 100);
    assert_eq!(text(&second.await.unwrap()), short);
    assert_eq!(text(&first.await.unwrap()), long);
    assert_eq!(steps.lock().unwrap()[..3], [vec![0], vec![1], vec![0]]);
    until(&stops.open, 0).await;

    steps.lock().unwrap().clear();
    stops.armed.store(1, Ordering::SeqCst);
    let ws_request = format!("ws{}/v1/responses", &base[4..]).into_client_request().unwrap();
    let (mut ws, _) = connect_async(ws_request).await.unwrap();
    let mut create = request(3, 3000);
    create["type"] = json!("response.create");
    create["store"] = json!(false);
    ws.send(Message::Text(create.to_string().into())).await.unwrap();
    until(&stops.reached, 2).await;
    ws.close(None).await.unwrap();
    while let Some(Ok(_)) = ws.next().await {}
    until(&stops.open, 0).await;
    assert_eq!(*steps.lock().unwrap(), [vec![0]]);
    assert_eq!(text(&respond(1, 3000).await.unwrap()), long);

    app.begin_shutdown();
    server.abort();
}

#[test]
fn native_start_uses_the_dspark_weights_selected_under_the_policy_cap() {
    use vesperforge::{deepseek41_loader::DeepSeek41Manifest, load_policy};
    use vf_serve::{config::TextModelConfig, native::NativeText};

    let (fixture, _) = checkpoint_fixture::Fixture::new();
    fixture.add_dspark(false);
    let manifest = DeepSeek41Manifest::inspect(&fixture.0, true).unwrap();
    let trunk = manifest.trunk_bytes();
    let full = manifest.device_projection_bytes(false, false, 0);
    let cache = load_policy::deepseek41_engram_cache_bytes(&manifest);
    let start = |cap, expected| {
        let native = NativeText::load_with_limits(
            TextModelConfig {
                id: "deepseek".into(),
                checkpoint: fixture.0.clone(),
                lane_base_bytes: Some(1),
                lane_bytes_per_token: Some(1),
                lane_reserve_tokens: 32,
                precision: PrecisionMode::Exact,
                convert_target: None,
                quant_cache_dir: None, draft_model: None, draft_quant: None,
            },
            Some(cap),
            None,
            4,
        )
        .unwrap();
        assert_eq!(native.resident_memory().wired, expected);
        let table = native.streamable_table_bytes();
        let embed_cache = if table > 0 { load_policy::embed_cache_limit_bytes() as u64 } else { 0 };
        assert_eq!(native.minimum_resident_memory().peak, expected + cache + embed_cache - table);
        let device = native.start_device(None, None, 4).unwrap();
        let resident = device.resident_weight_bytes().unwrap();
        assert_eq!(native.resident_memory().wired, resident);
        resident
    };

    let tight = start(trunk + cache, trunk);
    let loose = start(full + cache, full);
    assert_eq!(loose - tight, full - trunk);
}

/// A streamed shard edited under a running daemon fails the next request instead of looking
/// like a snapshot miss.
#[test]
fn native_prepare_fails_after_a_streamed_shard_changes() {
    use std::os::unix::fs::FileExt;
    use vf_serve::{
        backend::{ContextScope, NoContextStore, TextEngineBackend},
        config::TextModelConfig,
        native::NativeText,
    };

    let (fixture, offset) = checkpoint_fixture::Fixture::new();
    let native = NativeText::load(TextModelConfig {
        id: "deepseek-changed".into(),
        checkpoint: fixture.0.clone(),
        lane_base_bytes: Some(1),
        lane_bytes_per_token: Some(1),
        lane_reserve_tokens: 32,
        precision: PrecisionMode::Exact,
        convert_target: None,
        quant_cache_dir: Some(fixture.0.join("cache")), draft_model: None, draft_quant: None,
    })
    .unwrap();
    let _device = native.start_device(None, Some(8 << 20), 1).unwrap();
    let prepare = || {
        native.prepare(TextRequest {
            scope: ContextScope::Durable,
            context_store: Arc::new(NoContextStore),
            id: "changed".into(),
            model: native.models().remove(0),
            input: json!("token10 token11"),
            instructions: None,
            reasoning: Value::Null,
            history: Vec::new(),
            tools: Vec::new(),
            tool_choice: json!("auto"),
            parallel_tool_calls: true,
            sampling: SamplingSpec { max_output_tokens: Some(1), ..SamplingSpec::default() },
            precision: None,
            generate: true,
        })
    };
    assert!(prepare().is_ok());
    let shard = std::fs::File::options().write(true).open(fixture.0.join("engram/1.safetensors")).unwrap();
    shard.write_all_at(&[0x5a], offset).unwrap();
    let fault = prepare().err().expect("a changed shard");
    assert_eq!(fault.code, "device_unavailable");
    assert!(fault.message.contains("streamed weight file changed"), "{}", fault.message);
}

#[test]
fn native_start_device_batches_deepseek41_copy_through_arbiter_and_owned_device() {
    use std::{
        collections::BTreeMap,
        sync::atomic::{AtomicUsize, Ordering},
    };
    use vesperforge::text_engine::{Event, TextEngine};
    use vf_serve::{config::TextModelConfig, native::NativeText};

    struct CountingDevice {
        inner: Box<dyn Device>,
        copy_batch_calls: Arc<AtomicUsize>,
    }

    impl Device for CountingDevice {
        fn defers_prefill(&self) -> bool {
            self.inner.defers_prefill()
        }
        fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
            self.inner.open(slot, open)
        }
        fn close(&mut self, slot: usize) {
            self.inner.close(slot);
        }
        fn retire(&mut self, slot: usize) -> bool {
            self.inner.retire(slot)
        }
        fn retired_due(&self, slots: &[usize]) -> Option<&'static str> {
            self.inner.retired_due(slots)
        }
        fn release_retired(&mut self, reason: &'static str) {
            self.inner.release_retired(reason);
        }
        fn set_context_limit(&mut self, slot: usize, limit: usize) -> std::result::Result<(), TextError> {
            self.inner.set_context_limit(slot, limit)
        }
        fn facts(&self, slot: usize) -> Facts {
            self.inner.facts(slot)
    }
        fn batch_mtp(&self) -> bool {
            self.inner.batch_mtp()
        }
        fn batch_copy(&self) -> bool {
            self.inner.batch_copy()
        }
        fn allows_mtp(&self, plan: Plan) -> bool {
            self.inner.allows_mtp(plan)
        }
        fn prefill(&mut self, slot: usize, readout: &Readout) -> std::result::Result<Option<u32>, TextError> {
            self.inner.prefill(slot, readout)
        }
        fn prefill_cohort(&mut self, slots: &[usize], readouts: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> {
            self.inner.prefill_cohort(slots, readouts)
        }
        fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
            self.inner.decode(lanes)
        }
        fn decode_one(&mut self, slot: usize, token: u32, readout: &Readout) -> std::result::Result<u32, TextError> {
            self.inner.decode_one(slot, token, readout)
        }
        fn decode_sampled(&mut self, lanes: &[(usize, u32, Readout)]) -> Vec<std::result::Result<u32, TextError>> {
            self.inner.decode_sampled(lanes)
        }
        fn mtp_draft(&mut self, slot: usize, token: u32) -> std::result::Result<u32, TextError> {
            self.inner.mtp_draft(slot, token)
        }
        fn mtp_draft_batch(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
            self.inner.mtp_draft_batch(lanes)
        }
        fn mtp_verify(&mut self, lanes: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> {
            self.inner.mtp_verify(lanes)
        }
        fn mtp_verify_constrained(&mut self, slot: usize, token: u32, draft: u32, max_rows: usize, constraint: &mut vesperforge::grammar::Constraint) -> std::result::Result<MtpStep, TextError> {
            self.inner.mtp_verify_constrained(slot, token, draft, max_rows, constraint)
        }
        fn dflash2_verify_constrained(&mut self, slot: usize, token: u32, max_rows: usize, readout: &Readout, constraint: &mut vesperforge::grammar::Constraint) -> std::result::Result<vesperforge::text::DFlash2Step, TextError> {
            self.inner.dflash2_verify_constrained(slot, token, max_rows, readout, constraint)
        }
        fn copy_step(&mut self, slot: usize, token: u32, max_rows: usize) -> std::result::Result<CopyStep, TextError> {
            self.inner.copy_step(slot, token, max_rows)
        }
        fn copy_batch(&mut self, lanes: &[(usize, u32, usize)]) -> std::result::Result<Vec<vesperforge::text::DeepSeekCopyStep>, TextError> {
            if lanes.len() >= 2 {
                self.copy_batch_calls.fetch_add(1, Ordering::Relaxed);
            }
            self.inner.copy_batch(lanes)
        }
        fn restart_snapshot_prefill(&mut self, slot: usize) -> std::result::Result<(), TextError> {
            self.inner.restart_snapshot_prefill(slot)
        }
        fn capture(&mut self, slot: usize, ragged: bool) -> std::result::Result<Option<[u8; 32]>, TextError> {
            self.inner.capture(slot, ragged)
        }
        fn evict(&mut self) -> u64 {
            self.inner.evict()
        }
        fn now(&self) -> Duration {
            self.inner.now()
        }
    }

    let (fixture, _) = checkpoint_fixture::Fixture::new();
    let native = NativeText::load(TextModelConfig {
        id: "deepseek-copy-batch".into(),
        checkpoint: fixture.0.clone(),
        lane_base_bytes: Some(1),
        lane_bytes_per_token: Some(1),
        lane_reserve_tokens: 64,
        precision: PrecisionMode::Exact,
        convert_target: None,
        quant_cache_dir: None, draft_model: None, draft_quant: None,
    })
    .unwrap();
    let device = native.start_device(None, None, 4).unwrap();
    assert!(device.batch_copy(), "ArbiterDevice -> OwnedDevice -> ModelDevice must expose batch_copy");

    let copy_batches = Arc::new(AtomicUsize::new(0));
    let mut engine = TextEngine::new(Box::new(CountingDevice {
        inner: device,
        copy_batch_calls: Arc::clone(&copy_batches),
    }));

    // Build repeated 6-gram prompts within the fixture's 64-token vocabulary.
    let make_prompt = |base: u32| -> Vec<u32> {
        let motif = [base, base + 1, base + 2, base + 3, base + 4, base + 5];
        let mut ids = vec![1];
        for _ in 0..4 {
            ids.extend_from_slice(&motif);
        }
        ids
    };
    let specs = [
        (make_prompt(4), 10u64),
        (make_prompt(10), 8u64),
        (make_prompt(16), 6u64),
        (make_prompt(22), 9u64),
    ];
    let make_spec = |prompt: &[u32], limit: u64| LaneSpec {
        open: SessionOpen {
            prompt: prompt.to_vec(),
            context: Some(128),
            stop_ids: Vec::new(),
            mode: PrecisionMode::Exact,
            plan: Plan::EXACT,
            mtp: false, dflash2: false,
            qsa_paging: Default::default(),
            snapshots: None, media: Vec::new() },
        readout: Readout {
            spec: SamplingSpec { temperature: 0.0, ..SamplingSpec::default() },
            mask: None,
        },
        limit,
    };

    let mut lane_ids = Vec::new();
    for (prompt, limit) in &specs {
        lane_ids.push(engine.admit(make_spec(prompt, *limit)).unwrap().0);
    }
    let mut w4_tokens: BTreeMap<_, Vec<u32>> = BTreeMap::new();
    loop {
        let events = engine.tick();
        if events.is_empty() {
            break;
        }
        for event in events {
            match event {
                Event::Started { lane, token } => w4_tokens.entry(lane).or_default().push(token),
                Event::Tokens { lane, tokens } => w4_tokens.entry(lane).or_default().extend(tokens),
                Event::Failed { lane, error } => panic!("lane {lane:?} failed: {error}"),
                _ => {}
            }
        }
    }
    assert!(
        copy_batches.load(Ordering::Relaxed) > 0,
        "expected DeepSeek-V4.1 copy_batch calls through ArbiterDevice + OwnedDevice"
    );
    for &lane in &lane_ids {
        engine.release(lane);
    }

    for (idx, (prompt, limit)) in specs.iter().enumerate() {
        let lane = engine.admit(make_spec(prompt, *limit)).unwrap().0;
        let mut tokens = Vec::new();
        loop {
            let events = engine.tick();
            if events.is_empty() {
                break;
            }
            for event in events {
                match event {
                    Event::Started { lane: ev_lane, token } if ev_lane == lane => tokens.push(token),
                    Event::Tokens { lane: ev_lane, tokens: batch } if ev_lane == lane => {
                        tokens.extend(batch);
                    }
                    Event::Failed { lane, error } => panic!("w1 lane {lane:?} failed: {error}"),
                    _ => {}
                }
            }
        }
        engine.release(lane);
        assert_eq!(
            w4_tokens.get(&lane_ids[idx]).map(Vec::as_slice),
            Some(tokens.as_slice()),
            "W=4 DeepSeek-V4.1 copy_batch lane {idx} must match W=1 token-for-token"
        );
    }
}

/// Four greedy `auto` lanes that all write snapshots on the native device. Every lane exports
/// each 256-token boundary before the next shared chunk, so the lanes keep one cohort across
/// all boundaries and answer with the tokens of lanes without snapshots. A second round over
/// the same prompts restores every lane and prefills the rest as one cohort again. When one
/// prompt is shorter, the others form one cohort after it leaves.
#[test]
fn native_snapshot_lanes_keep_one_cohort_across_boundaries() {
    use std::collections::{BTreeMap, BTreeSet};
    use vesperforge::{
        session_cache::{CacheScope, Domain, SessionCache},
        text_engine::{Event, LaneId, Snapshots, TextEngine},
    };
    use vf_serve::{config::TextModelConfig, native::NativeText};

    let (fixture, _) = checkpoint_fixture::Fixture::new();
    let native = NativeText::load(TextModelConfig {
        id: "deepseek-snapshot-cohort".into(),
        checkpoint: fixture.0.clone(),
        lane_base_bytes: Some(1),
        lane_bytes_per_token: Some(1),
        lane_reserve_tokens: 32,
        precision: PrecisionMode::Auto,
        convert_target: None,
        quant_cache_dir: Some(fixture.0.join("cache")), draft_model: None, draft_quant: None,
    })
    .unwrap();
    let spy = CohortSpy::new(native.start_device(None, Some(8 << 20), 4).unwrap(), &[]);
    let cohorts = spy.cohorts.clone();
    let mut engine = TextEngine::new(Box::new(spy));
    // Each round reads the store a fresh open recovers, so no record waits in the writer.
    let store_dir = fixture.0.join("snapshots");
    let cache = std::cell::RefCell::new(Some(Arc::new(SessionCache::open(&store_dir).unwrap())));
    let reopen = || {
        let old = cache.borrow_mut().take().unwrap();
        Arc::into_inner(old).expect("no lane holds the store").finish().unwrap();
        *cache.borrow_mut() = Some(Arc::new(SessionCache::open(&store_dir).unwrap()));
    };
    let canonical = Domain::new([9; 32], vec![1]);
    let ragged = Domain::new([9; 32], vec![2]);
    let prompt = |lane: u32, len: u32| -> Vec<u32> { (0..len).map(|t| 9 + (t * 7 + lane * 31) % 190).collect() };

    // Run one round. Return each lane's tokens and restored rows, and the cohorts the lanes
    // that were still prefilling reported after each tick.
    struct Round {
        tokens: Vec<Vec<u32>>,
        restored: Vec<usize>,
        ticks: Vec<BTreeMap<usize, Option<u64>>>,
    }
    let round = |engine: &mut TextEngine, lens: &[u32], salt: u32, snapshots: bool| -> Round {
        let mut ids: Vec<LaneId> = Vec::new();
        let mut restored = Vec::new();
        for (lane, &len) in lens.iter().enumerate() {
            let tokens = prompt(lane as u32 + salt, len);
            let snapshots = snapshots.then(|| {
                let scope = CacheScope::durable(cache.borrow().clone().unwrap());
                let boundaries: Vec<usize> = (1..=tokens.len() / 256).map(|i| i * 256).filter(|&end| end < tokens.len()).collect();
                let plan = scope.probe_ragged(&canonical, &ragged, &tokens, &boundaries).map(|plan| (plan, true));
                let mut snapshots = Snapshots {
                    scope,
                    canonical: canonical.clone(),
                    ragged: ragged.clone(),
                    plan,
                    restored: None,
                    weights: Default::default(),
                };
                snapshots.load_restored().unwrap();
                snapshots
            });
            let open = SessionOpen {
                prompt: tokens,
                context: None,
                stop_ids: Vec::new(),
                mode: PrecisionMode::Auto,
                plan: Plan::EXACT,
                mtp: false, dflash2: false,
                qsa_paging: Default::default(),
                snapshots, media: Vec::new() };
            let readout = Readout { spec: SamplingSpec::default(), mask: None };
            let (id, opened) = engine.admit(LaneSpec { open, readout, limit: 4 }).unwrap();
            ids.push(id);
            restored.push(opened.cached_tokens);
        }
        let mut tokens: Vec<Vec<u32>> = vec![Vec::new(); lens.len()];
        let mut started = BTreeSet::new();
        let mut ticks = Vec::new();
        while engine.has_work() {
            for event in engine.tick() {
                let lane = |id: LaneId| ids.iter().position(|&other| other == id).unwrap();
                match event {
                    Event::Started { lane: id, token } => {
                        started.insert(lane(id));
                        tokens[lane(id)].push(token);
                    }
                    Event::Tokens { lane: id, tokens: more } => tokens[lane(id)].extend(more),
                    Event::Failed { error, .. } => panic!("lane failed: {error}"),
                    _ => {}
                }
            }
            let reported = cohorts.lock().unwrap();
            ticks.push((0..lens.len()).filter(|lane| !started.contains(lane)).map(|lane| (lane, reported[&lane])).collect());
        }
        for id in ids {
            engine.release(id);
        }
        Round { tokens, restored, ticks }
    };
    // The cohorts that two or more prefilling lanes shared after each tick.
    let shared = |round: &Round| -> Vec<BTreeSet<Option<u64>>> {
        round.ticks.iter().filter(|tick| tick.len() >= 2).map(|tick| tick.values().copied().collect()).collect()
    };

    let equal = [1100; 4];
    let reference = round(&mut engine, &equal, 0, false);
    let first = round(&mut engine, &equal, 0, true);
    assert_eq!(first.tokens, reference.tokens, "snapshots keep the tokens exact");
    assert_eq!(first.restored, [0; 4]);
    // Four 256-token boundaries pass while the four lanes share a single cohort.
    let first_shared = shared(&first);
    assert!(first_shared.len() >= 3, "{first_shared:?}");
    let ids: BTreeSet<Option<u64>> = first_shared.iter().flatten().copied().collect();
    assert_eq!(ids.len(), 1, "the lanes kept one cohort: {first_shared:?}");
    assert!(ids.iter().all(Option::is_some));

    // The longer prompts restore the stored prefix and prefill past three more boundaries.
    reopen();
    let second = round(&mut engine, &[1900; 4], 0, true);
    assert!(second.restored.iter().all(|&rows| rows > 0), "{:?}", second.restored);
    let second_shared = shared(&second);
    assert!(second_shared.len() >= 2, "{second_shared:?}");
    assert!(second_shared.iter().all(|cohort| cohort.len() == 1), "{second_shared:?}");
    reopen();

    let unequal = [1100, 1100, 1100, 600];
    let ragged_round = round(&mut engine, &unequal, 10, true);
    // After the short lane leaves, the other three run one new cohort together. Each lane
    // takes its state back when it exports its anchor at the start of its last chunk.
    let after_short: Vec<_> = ragged_round.ticks.iter().filter(|tick| tick.len() == 3).collect();
    assert!(
        after_short.iter().any(|tick| tick.values().all(|cohort| cohort.is_some())
            && tick.values().copied().collect::<BTreeSet<_>>().len() == 1),
        "{after_short:?}"
    );
}
