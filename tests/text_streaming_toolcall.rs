//! Streaming tool calls, replay continuation, constrained decoding and the sampling readout,
//! end to end over the four dialects with a synthetic tokenizer.
//!
//! The tokenizer interns byte strings as ordinary IDs on demand, so every test can cut a
//! generation into arbitrary tokens (including inside a UTF-8 code point) while control
//! tokens keep their dedicated IDs. Ordinary pieces that spell a control token's text (such
//! as `<tool_call>` inside a code block) get ordinary IDs.

use std::{cell::RefCell, collections::HashMap, sync::Arc};

use serde_json::{Value, json};
use vesperforge::{
    dialect::{
        AssistantTurn, Codec, ControlIds, Dialect, DialectKind, HistoryItem, HistoryReasoning, RenderOptions,
        ToolCallItem, ToolDef, canonical_tools,
    },
    grammar::{Constraint, Grammar, GrammarSpec, Vocabulary},
    protocol::{ReplaySegKind, SamplingSpec, SemanticEvent, StopReason, ThinkingRetention},
    sampling::{self, FLAG_MASK, SampleParams, TOP_P_ONE},
    stream_parser::{EventEmitter, ParserConfig, Step, StreamParser},
};

// ---------------------------------------------------------------------------------------
// Synthetic tokenizer.

const CONTROLS: &[&str] = &[
    "<think>", "</think>", "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>",
    "</arg_value>", "<|im_start|>", "<|im_end|>", "<|system|>", "<|user|>", "<|assistant|>",
    "<|observation|>", "[gMASK]", "<sop>", "<|endoftext|>",
];
const CONTROL_BASE: u32 = 100_000;

struct Tok {
    pieces: RefCell<Vec<Vec<u8>>>,
    index: RefCell<HashMap<Vec<u8>, u32>>,
}

impl Tok {
    fn new() -> Self {
        let tok = Self { pieces: RefCell::new(Vec::new()), index: RefCell::new(HashMap::new()) };
        for b in 0..=255u8 {
            tok.intern(&[b]);
        }
        tok
    }

    fn intern(&self, bytes: &[u8]) -> u32 {
        if let Some(&id) = self.index.borrow().get(bytes) {
            return id;
        }
        let mut pieces = self.pieces.borrow_mut();
        let id = pieces.len() as u32;
        pieces.push(bytes.to_vec());
        self.index.borrow_mut().insert(bytes.to_vec(), id);
        id
    }

    fn control(&self, name: &str) -> Option<u32> {
        CONTROLS.iter().position(|c| *c == name).map(|i| CONTROL_BASE + i as u32)
    }

    fn eos(&self) -> u32 {
        self.control("<|endoftext|>").unwrap()
    }

    fn bytes(&self, id: u32) -> Vec<u8> {
        if id >= CONTROL_BASE {
            return CONTROLS[(id - CONTROL_BASE) as usize].as_bytes().to_vec();
        }
        self.pieces.borrow()[id as usize].clone()
    }

    fn is_control(&self, id: u32) -> bool {
        id >= CONTROL_BASE
    }
}

impl Codec for Tok {
    /// Greedy merge of whole words (a word and its leading space form one piece), which is
    /// enough to make literal `<tool_call>` text an ordinary multi-byte piece.
    fn encode_text(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut start = 0;
        let bytes = text.as_bytes();
        while start < bytes.len() {
            let mut end = start + 1;
            while end < bytes.len() && !bytes[end].is_ascii_whitespace() && end - start < 12 {
                end += 1;
            }
            while !text.is_char_boundary(end) {
                end += 1;
            }
            ids.push(self.intern(&bytes[start..end]));
            start = end;
        }
        ids
    }

    fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&ids.iter().flat_map(|&id| self.bytes(id)).collect::<Vec<_>>()).into_owned()
    }
}

/// Small deterministic generator (SplitMix64).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Re-cut every ordinary run of `ids` at random byte offsets (code points split freely).
fn resplit(tok: &Tok, ids: &[u32], rng: &mut Rng) -> Vec<u32> {
    let mut out = Vec::new();
    let mut run = Vec::new();
    let flush = |run: &mut Vec<u8>, out: &mut Vec<u32>, rng: &mut Rng| {
        let mut at = 0;
        while at < run.len() {
            let len = 1 + rng.below(6) as usize;
            let end = (at + len).min(run.len());
            out.push(tok.intern(&run[at..end]));
            at = end;
        }
        run.clear();
    };
    for &id in ids {
        if tok.is_control(id) {
            flush(&mut run, &mut out, rng);
            out.push(id);
        } else {
            run.extend(tok.bytes(id));
        }
    }
    flush(&mut run, &mut out, rng);
    out
}

const MODEL_TYPES: [&str; 4] = ["qwen4_moe", "qwen4_exp", "glm5_next", "qwen3_5"];

fn dialect(tok: &Tok, model_type: &str) -> Dialect {
    let kind = DialectKind::from_model_type(model_type).expect("known model type");
    let ids = ControlIds::resolve(kind, |name| tok.control(name), &[tok.eos()]).expect("control ids");
    Dialect::new(kind, ids).expect("dialect")
}

fn tools() -> Vec<ToolDef> {
    canonical_tools(&[
        json!({"type":"function","name":"get_weather","description":"Weather",
               "parameters":{"type":"object","properties":{
                   "city":{"type":"string"},"days":{"type":"integer"},
                   "units":{"enum":["c","f"]},"detail":{"type":"object"}},
               "required":["city"]}}),
        json!({"type":"function","function":{"name":"search","parameters":{"type":"object",
               "properties":{"query":{"type":"string"},"limit":{"type":"integer"},"exact":{"type":"boolean"}}}}}),
    ])
    .expect("tools")
}

fn calls() -> Vec<ToolCallItem> {
    vec![
        ToolCallItem {
            call_id: "c0".into(),
            name: "get_weather".into(),
            arguments_json: json!({"city":"Zürich 日本 🚀 \"q\"\\n","days":3,"units":"c","detail":{"b":[1,2],"a":null}})
                .to_string(),
        },
        ToolCallItem {
            call_id: "c1".into(),
            name: "search".into(),
            arguments_json: json!({"query":"<tool_call> is text here","limit":10,"exact":false}).to_string(),
        },
        ToolCallItem { call_id: "c2".into(), name: "search".into(), arguments_json: json!({"query":"é"}).to_string() },
    ]
}

fn parser(d: &Dialect, starts_in_reasoning: bool, parallel: bool) -> StreamParser {
    StreamParser::new(ParserConfig {
        dialect: d.clone(),
        tools: tools(),
        starts_in_reasoning,
        reasoning_prefix: if starts_in_reasoning { vec![d.ids.think_open] } else { Vec::new() },
        parallel_tool_calls: parallel,
        tools_enabled: true,
        call_id_prefix: "call".into(),
    })
}

/// One assistant generation: reasoning (closed by the control ID), content that spells the
/// control tags as plain text, then every call in the dialect's wire form and the stop ID.
fn generation(tok: &Tok, d: &Dialect, calls: &[ToolCallItem]) -> Vec<u32> {
    let mut ids = tok.encode_text("\nLet me check <tool_call> and </think> as text.\n");
    ids.push(d.ids.think_close);
    ids.extend(tok.encode_text("\n\nUse `<tool_call>{\"name\":\"x\"}</tool_call>` in code. 結果は"));
    for (i, call) in calls.iter().enumerate() {
        if i == 0 || d.kind != DialectKind::Glm53 {
            ids.extend(tok.encode_text("\n"));
        }
        ids.extend(d.render_tool_call(tok, call).expect("wire form"));
    }
    ids.push(tok.eos());
    ids
}

struct Parsed {
    reasoning: String,
    content: String,
    args_by_call: Vec<(String, String, String)>,
    done: Vec<(String, String, String)>,
    added: usize,
    outcome: vesperforge::stream_parser::ParseOutcome,
}

fn run_parser(tok: &Tok, mut p: StreamParser, ids: &[u32]) -> Parsed {
    let mut parsed = Parsed {
        reasoning: String::new(),
        content: String::new(),
        args_by_call: Vec::new(),
        done: Vec::new(),
        added: 0,
        outcome: p.clone().finish(None, StopReason::EndTurn),
    };
    let handle = |events: Vec<SemanticEvent>, parsed: &mut Parsed| {
        for event in events {
            match event {
                SemanticEvent::ReasoningDelta { text, .. } => parsed.reasoning.push_str(&text),
                SemanticEvent::OutputTextDelta { text, .. } => parsed.content.push_str(&text),
                SemanticEvent::ToolCallAdded { call_id, name, .. } => {
                    parsed.added += 1;
                    parsed.args_by_call.push((call_id, name, String::new()));
                }
                SemanticEvent::ToolCallArgsDelta { call_id, delta, .. } => {
                    let entry = parsed.args_by_call.iter_mut().find(|(id, _, _)| *id == call_id).expect("added first");
                    entry.2.push_str(&delta);
                }
                SemanticEvent::ToolCallDone { call_id, name, arguments_json, .. } => {
                    parsed.done.push((call_id, name, arguments_json))
                }
                other => panic!("unexpected event {other:?}"),
            }
        }
    };
    let stop = tok.eos();
    for &id in ids {
        if id == stop {
            break;
        }
        assert_eq!(p.push(id, &tok.bytes(id)), Step::Continue);
        let events = p.take_events();
        handle(events, &mut parsed);
    }
    parsed.outcome = p.finish(Some(stop), StopReason::EndTurn);
    handle(p.take_events(), &mut parsed);
    parsed
}

fn same_json(a: &str, b: &str) -> bool {
    serde_json::from_str::<Value>(a).unwrap() == serde_json::from_str::<Value>(b).unwrap()
}

// ---------------------------------------------------------------------------------------
// Streaming tool calls.

#[test]
fn control_ids_open_calls_and_identical_text_never_does() {
    let tok = Tok::new();
    for model_type in MODEL_TYPES {
        let d = dialect(&tok, model_type);
        let ids = generation(&tok, &d, &calls());
        let parsed = run_parser(&tok, parser(&d, true, true), &ids);
        assert_eq!(parsed.added, 3, "{model_type}: exactly the three control-ID calls");
        assert_eq!(parsed.outcome.tool_calls.len(), 3, "{model_type}");
        assert!(parsed.reasoning.contains("<tool_call> and </think> as text"), "{model_type}: {:?}", parsed.reasoning);
        assert!(parsed.content.contains("`<tool_call>{\"name\":\"x\"}</tool_call>`"), "{model_type}: {:?}", parsed.content);
        assert!(parsed.outcome.errors.is_empty(), "{model_type}: {:?}", parsed.outcome.errors);
        assert_eq!(parsed.outcome.stop_reason, StopReason::ToolCalls);

        // The same stream with every control ID replaced by its spelling as ordinary text:
        // no reasoning boundary, no call.
        let spelled: Vec<u32> = ids.iter().flat_map(|&id| {
            if tok.is_control(id) && id != tok.eos() { tok.encode_text(&String::from_utf8(tok.bytes(id)).unwrap()) } else { vec![id] }
        }).collect();
        let plain = run_parser(&tok, parser(&d, false, true), &spelled);
        assert_eq!(plain.added, 0, "{model_type}: text-spelled tags opened a call");
        assert!(plain.outcome.tool_calls.is_empty() && plain.reasoning.is_empty(), "{model_type}");
        assert!(plain.content.contains("<tool_call>") && plain.content.contains("</tool_call>"), "{model_type}");
    }
}

#[test]
fn parallel_calls_stream_across_arbitrary_token_and_utf8_splits() {
    let tok = Tok::new();
    let expected = calls();
    let mut trials = 0;
    for model_type in MODEL_TYPES {
        let d = dialect(&tok, model_type);
        let canonical = generation(&tok, &d, &expected);
        let reference = run_parser(&tok, parser(&d, true, true), &canonical);
        let mut rng = Rng(0x5eed ^ model_type.len() as u64);
        for _ in 0..300 {
            let ids = resplit(&tok, &canonical, &mut rng);
            let parsed = run_parser(&tok, parser(&d, true, true), &ids);
            trials += 1;
            assert_eq!(parsed.reasoning, reference.reasoning, "{model_type}");
            assert_eq!(parsed.content, reference.content, "{model_type}");
            assert_eq!(parsed.done.len(), expected.len(), "{model_type}");
            for (i, ((call_id, name, streamed), (done_id, done_name, final_json))) in
                parsed.args_by_call.iter().zip(&parsed.done).enumerate()
            {
                assert_eq!((call_id, name), (done_id, done_name));
                assert_eq!(streamed, final_json, "{model_type}: deltas must concatenate to the final arguments");
                assert_eq!(name, &expected[i].name);
                assert!(same_json(final_json, &expected[i].arguments_json),
                        "{model_type} call {i}: {final_json} vs {}", expected[i].arguments_json);
            }
            assert_eq!(parsed.outcome.tool_calls, reference.outcome.tool_calls);
            // Replay segments always hold exactly the generated IDs, in order.
            let replayed: Vec<u32> = parsed.outcome.replay.iter().flat_map(|seg| seg.token_ids.clone()).collect();
            assert_eq!(&replayed[1..], &ids[..], "{model_type}: replay IDs (after the think prefix)");
        }
    }
    println!("parallel tool-call split trials: {trials} (4 dialects x 300), all exact");
}

#[test]
fn single_call_mode_stops_after_the_first_call() {
    let tok = Tok::new();
    for model_type in MODEL_TYPES {
        let d = dialect(&tok, model_type);
        let ids = generation(&tok, &d, &calls());
        let mut p = parser(&d, true, false);
        let mut stopped_at = None;
        for (i, &id) in ids.iter().enumerate() {
            if p.push(id, &tok.bytes(id)) == Step::StopAfterFirstCall {
                stopped_at = Some(i);
                break;
            }
        }
        let at = stopped_at.unwrap_or_else(|| panic!("{model_type}: no stop"));
        assert_eq!(ids[at], d.ids.tool_close, "{model_type}: stops on the first </tool_call>");
        assert_eq!(p.finish(None, StopReason::EndTurn).tool_calls.len(), 1);
    }
}

#[test]
fn event_emitter_keeps_a_terminal_slot_and_bounds_bytes() {
    let mut emitter = EventEmitter::new(vesperforge::protocol::EventCreditBudget { max_events: 4, max_bytes: 64 });
    let delta = |text: &str| SemanticEvent::OutputTextDelta { item_index: 0, text: text.into() };
    let mut admitted = 0;
    while emitter.try_push(delta("0123456789")).is_ok() {
        admitted += 1;
        assert!(admitted < 10);
    }
    assert!(admitted <= 3, "one of four slots is the terminal's");
    assert!(emitter.queued_bytes() <= 64);
    let done = SemanticEvent::Completed {
        output_tokens: 1,
        stop_reason: StopReason::EndTurn,
        replay_segments: Vec::new(),
        tip_block_key: None,
    };
    assert!(emitter.try_push(done).is_ok(), "the terminal event always fits");
    assert!(emitter.try_push(delta("x")).is_err(), "nothing follows the terminal event");
    let mut drained = 0;
    while emitter.pop().is_some() {
        drained += 1;
    }
    assert_eq!(drained, admitted + 1);
    // A single oversized event still passes an empty queue (no deadlock).
    assert!(emitter.try_push(delta(&"y".repeat(1000))).is_ok());
}

// ---------------------------------------------------------------------------------------
// Replay continuation.

fn shuffled_keys(arguments_json: &str, rng: &mut Rng) -> String {
    fn render(value: &Value, rng: &mut Rng) -> String {
        match value {
            Value::Object(map) => {
                let mut entries: Vec<_> = map.iter().collect();
                for i in (1..entries.len()).rev() {
                    entries.swap(i, rng.below(i as u64 + 1) as usize);
                }
                let body: Vec<String> = entries.iter()
                    .map(|(k, v)| format!("{}: {}", Value::String((*k).clone()), render(v, rng)))
                    .collect();
                format!("{{ {} }}", body.join(" ,\n "))
            }
            Value::Array(items) => format!("[{}]", items.iter().map(|v| render(v, rng)).collect::<Vec<_>>().join(", ")),
            other => other.to_string(),
        }
    }
    render(&serde_json::from_str(arguments_json).unwrap(), rng)
}

fn contains_run(haystack: &[u32], needle: &[u32]) -> bool {
    needle.is_empty() || haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn replay_keeps_generated_ids_under_reordered_json_and_three_retention_states() {
    let tok = Tok::new();
    let mut rng = Rng(42);
    let options = |policy| RenderOptions { tools: tools(), history_reasoning: policy, thinking: true };
    for model_type in MODEL_TYPES {
        let d = dialect(&tok, model_type);
        // Generate a turn with odd tokenization (what the model actually produced).
        let generated = resplit(&tok, &generation(&tok, &d, &calls()), &mut rng);
        let parsed = run_parser(&tok, parser(&d, true, true), &generated);
        let outcome = parsed.outcome;
        // GLM has no turn-end token after an assistant turn: its stop ID is not replayed.
        let answer_ids: Vec<u32> = outcome.replay.iter()
            .filter(|seg| match seg.kind {
                ReplaySegKind::Reasoning => false,
                ReplaySegKind::End => d.ids.turn_end.is_some(),
                _ => true,
            })
            .flat_map(|seg| seg.token_ids.clone())
            .collect();
        for trial in 0..20 {
            // The client sends the calls back with keys in any order and any whitespace.
            let tool_calls: Vec<ToolCallItem> = outcome.tool_calls.iter()
                .map(|call| ToolCallItem { arguments_json: shuffled_keys(&call.arguments_json, &mut rng), ..call.clone() })
                .collect();
            let turn = AssistantTurn {
                reasoning: Some(outcome.reasoning.clone()),
                content: outcome.content.clone(),
                tool_calls: tool_calls.clone(),
                replay: outcome.replay.clone(),
            };
            let results: Vec<HistoryItem> = tool_calls.iter()
                .map(|call| HistoryItem::ToolResult { call_id: call.call_id.clone(), output: format!("ok {}", call.name) })
                .collect();
            // Tool loop: the assistant turn follows the last user message.
            let mut history = vec![HistoryItem::System("sys".into()), HistoryItem::User("weather?".into()),
                                   HistoryItem::Assistant(turn.clone())];
            history.extend(results.clone());
            let plan = d.assemble(&history, &options(HistoryReasoning::ClearBeforeLastUser), &tok).unwrap();
            assert_eq!(plan.replayed_turns, 1, "{model_type} trial {trial}");
            assert_eq!(plan.retention, vec![ThinkingRetention::Keep]);
            assert!(contains_run(&plan.ids, &answer_ids), "{model_type}: generated IDs not spliced verbatim");
            let reasoning_ids = &outcome.replay[0].token_ids;
            assert!(contains_run(&plan.ids, reasoning_ids), "{model_type}: kept reasoning replays verbatim");

            // A later user turn: Preserve keeps, ClearBeforeLastUser drops (Qwen) or leaves an
            // empty pair (GLM); the answer still replays verbatim where the template allows.
            history.push(HistoryItem::User("and tomorrow?".into()));
            let keep = d.assemble(&history, &options(HistoryReasoning::Preserve), &tok).unwrap();
            assert_eq!(keep.retention, vec![ThinkingRetention::Keep]);
            assert!(contains_run(&keep.ids, reasoning_ids) && contains_run(&keep.ids, &answer_ids));
            let cleared = d.assemble(&history, &options(HistoryReasoning::ClearBeforeLastUser), &tok).unwrap();
            let want = if d.kind == DialectKind::Glm53 { ThinkingRetention::EmptyPair } else { ThinkingRetention::Drop };
            assert_eq!(cleared.retention, vec![want], "{model_type}");
            assert!(!contains_run(&cleared.ids, reasoning_ids), "{model_type}: cleared reasoning stayed");
            if d.kind == DialectKind::Glm53 {
                assert!(contains_run(&cleared.ids, &[d.ids.think_open, d.ids.think_close]));
            }
            if d.kind != DialectKind::Qwen38 {
                assert!(contains_run(&cleared.ids, &answer_ids), "{model_type}: answer replays after clearing");
                assert_eq!(cleared.replayed_turns, 1);
            }

            // A semantic edit of an argument is not the generated turn: it re-renders.
            let mut edited = turn.clone();
            edited.tool_calls[0].arguments_json = json!({"city":"Bern"}).to_string();
            let history = vec![HistoryItem::User("weather?".into()), HistoryItem::Assistant(edited)];
            let plan = d.assemble(&history, &options(HistoryReasoning::Preserve), &tok).unwrap();
            assert_eq!((plan.replayed_turns, plan.rendered_turns), (0, 1), "{model_type}");
        }
    }
}

// ---------------------------------------------------------------------------------------
// Sampling readout and constrained decoding.

fn random_logits(rng: &mut Rng, vocab: usize, spread: f32) -> Vec<f32> {
    (0..vocab).map(|_| (rng.unit() - 0.5) * spread + if rng.below(50) == 0 { 6.0 } else { 0.0 }).collect()
}

#[test]
fn device_readout_matches_the_fp32_reference() {
    let mut rng = Rng(7);
    let mut rows = 0;
    for vocab in [97usize, 4096, 151_936, 248_320] {
        for case in 0..12u32 {
            let logits = random_logits(&mut rng, vocab, 12.0);
            let words = vocab.div_ceil(32);
            let mask: Vec<u32> = (0..words).map(|_| rng.next() as u32 | (rng.next() as u32)).collect();
            let spec = SamplingSpec {
                temperature: [0.0, 0.3, 0.7, 1.0, 1.8][case as usize % 5],
                top_p: [1.0, 0.9, 0.5][case as usize % 3],
                top_k: [None, Some(1), Some(40), Some(5000)][case as usize % 4],
                seed: rng.next(),
                ..SamplingSpec::default()
            };
            for abs_pos in [0u64, 1, 65_535, 1 << 20, (1 << 20) + 1, 1 << 33] {
                let mut params = SampleParams::new(&spec, abs_pos);
                let masked = case % 2 == 1;
                if masked {
                    params.flags |= FLAG_MASK;
                }
                let mask = masked.then_some(mask.as_slice());
                let want = sampling::reference_sample(&logits, &params, mask, None).unwrap();
                let got = sampling::device_sample(&logits, &params, mask, None).unwrap();
                assert_eq!(got, want, "vocab {vocab} case {case} pos {abs_pos}");
                // Stateless: the same (seed, abs_pos) draws the same token again.
                assert_eq!(sampling::device_sample(&logits, &params, mask, None).unwrap(), want);
                rows += 1;
            }
        }
    }
    let mut empty = SampleParams::new(&SamplingSpec { temperature: 1.0, ..SamplingSpec::default() }, 0);
    empty.flags = FLAG_MASK;
    assert!(sampling::device_sample(&[1.0; 64], &empty, Some(&[0, 0]), None).is_err());
    println!("device sampling readout: {rows} rows equal to the FP32 reference (top_p one = {TOP_P_ONE})");
}

/// JSON vocabulary: single bytes, multi-byte JSON pieces (some spanning structure), the stop ID.
fn json_vocab() -> (Arc<Vocabulary>, u32) {
    let mut bytes: Vec<Option<Vec<u8>>> = (0..=255u8).map(|b| Some(vec![b])).collect();
    for piece in ["{\"", "\":", "\",\"", "\":\"", "\"}", "},", "true", "false", "null", "12", "-3.5e2", "0",
                  "name", "age", "tags", "\"]", "[\"", "  ", "\n", "é", "日本", "\\n", "\\u00e9", "ok\"}"] {
        bytes.push(Some(piece.as_bytes().to_vec()));
    }
    let stop = bytes.len() as u32;
    bytes.push(None);
    (Arc::new(Vocabulary::new(bytes)), stop)
}

fn constrained_runs(grammar: Arc<Grammar>, stop: u32, runs: u64, device: bool) -> (u64, Vec<String>) {
    let vocab = grammar.vocab().size();
    let mut completed = 0;
    let mut outputs = Vec::new();
    for run in 0..runs {
        let mut rng = Rng(1000 + run);
        let mut constraint = Constraint::new(grammar.clone());
        let mut text = Vec::new();
        let spec = SamplingSpec { temperature: 0.9, top_p: 0.95, seed: run, ..SamplingSpec::default() };
        for step in 0..600u64 {
            let mut logits = random_logits(&mut rng, vocab, 4.0);
            // Drift toward closing so most runs finish inside the step budget.
            let pull = step as f32 * 0.02;
            for (i, b) in [b'"', b'}', b']', b'0'].into_iter().enumerate() {
                logits[b as usize] += pull * if i == 3 { 0.5 } else { 1.0 };
            }
            logits[stop as usize] += pull * 2.0;
            let mut params = SampleParams::new(&spec, step);
            params.flags |= FLAG_MASK;
            let mask = constraint.mask();
            let token = if device {
                sampling::device_sample(&logits, &params, Some(&mask.words), None).unwrap()
            } else {
                sampling::reference_sample(&logits, &params, Some(&mask.words), None).unwrap()
            };
            assert!(mask.allows(token));
            if token == stop {
                assert!(constraint.accepting(), "stop allowed before the value closed");
                completed += 1;
                outputs.push(String::from_utf8(text.clone()).expect("UTF-8 output"));
                break;
            }
            constraint.advance(token).expect("masked token accepted");
            text.extend(grammar.vocab().token_bytes(token).unwrap());
        }
    }
    (completed, outputs)
}

#[test]
fn json_object_and_schema_masks_always_produce_valid_json() {
    let (vocab, stop) = json_vocab();
    let object = Arc::new(Grammar::compile(&GrammarSpec::Json { schema: None, strict: false }, None, vocab.clone(), &[stop]).unwrap());
    let (done, outputs) = constrained_runs(object, stop, 300, false);
    for text in &outputs {
        let value: Value = serde_json::from_str(text).unwrap_or_else(|e| panic!("{e}: {text}"));
        assert!(value.is_object(), "{text}");
    }
    assert!(done >= 270, "json_object completed {done}/300");

    let schema = json!({"type":"object","properties":{
        "name":{"type":"string"},"age":{"type":"integer"},"ok":{"type":"boolean"},
        "tags":{"type":"array","items":{"type":"string"}},"kind":{"enum":["a","b"]}},
        "required":["name","age","ok","tags","kind"],"additionalProperties":false});
    let grammar = Arc::new(Grammar::compile(&GrammarSpec::Json { schema: Some(schema), strict: true }, None, vocab, &[stop]).unwrap());
    let mut total = (0, 0);
    for device in [false, true] {
        let (done, outputs) = constrained_runs(grammar.clone(), stop, 150, device);
        for text in &outputs {
            let value: Value = serde_json::from_str(text).unwrap_or_else(|e| panic!("{e}: {text}"));
            let object = value.as_object().expect("object");
            assert_eq!(object.len(), 5, "{text}");
            // An integer may exceed i64 (up to 64 digits); it never has a fraction or exponent.
            let age = object["age"].as_f64().is_some_and(|v| v.fract() == 0.0)
                && !text.split("\"age\"").nth(1).unwrap().split([',', '}']).next().unwrap().contains(['.', 'e', 'E']);
            assert!(object["name"].is_string() && age && object["ok"].is_boolean(), "{text}");
            assert!(object["tags"].as_array().unwrap().iter().all(Value::is_string), "{text}");
            assert!(["a", "b"].contains(&object["kind"].as_str().unwrap()), "{text}");
        }
        total.0 += done;
        total.1 += outputs.len();
    }
    assert!(total.0 >= 270, "json_schema completed {}/300", total.0);
    println!("constrained decoding: json_object {done}/300 and json_schema {}/300 runs finished, all valid", total.0);
}

/// Strict function calling: every property is required and objects declare their keys.
fn strict_tools() -> Vec<ToolDef> {
    canonical_tools(&[
        json!({"type":"function","name":"get_weather","parameters":{"type":"object","properties":{
            "city":{"type":"string"},"days":{"type":"integer"},"units":{"enum":["c","f"]},
            "detail":{"type":"object","properties":{"a":{"type":"null"},"b":{"type":"array","items":{"type":"integer"}}},
                      "additionalProperties":false}},
            "additionalProperties":false}}),
        json!({"type":"function","name":"search","parameters":{"type":"object","properties":{
            "query":{"type":"string"},"limit":{"type":"integer"},"exact":{"type":"boolean"}},
            "additionalProperties":false}}),
    ])
    .expect("tools")
}

fn strict_calls() -> Vec<ToolCallItem> {
    let mut calls = calls();
    calls[2].arguments_json = json!({"query":"é","limit":1,"exact":true}).to_string();
    calls
}

#[test]
fn strict_tool_grammar_admits_exactly_the_wire_form() {
    let tok = Tok::new();
    for model_type in MODEL_TYPES {
        let d = dialect(&tok, model_type);
        // Strict tool mode: optional reasoning, then only calls (no free content). Intern every
        // piece first so the vocabulary is fixed.
        let mut ids = tok.encode_text("\nweighing the two tools\n");
        ids.push(d.ids.think_close);
        for (i, call) in strict_calls().iter().enumerate() {
            if d.kind == DialectKind::Qwen38 && i > 0 {
                ids.extend(tok.encode_text("\n"));
            }
            ids.extend(d.render_tool_call(&tok, call).expect("wire form"));
        }
        ids.push(tok.eos());
        let size = CONTROL_BASE as usize + CONTROLS.len();
        let pieces = tok.pieces.borrow().clone();
        let bytes: Vec<Option<Vec<u8>>> = (0..size).map(|id| pieces.get(id).cloned()).collect();
        let vocab = Arc::new(Vocabulary::new(bytes));
        let spec = GrammarSpec::ToolCalls { tools: strict_tools(), parallel: true, starts_in_reasoning: true };
        let grammar = Arc::new(Grammar::compile(&spec, Some(&d), vocab, &[tok.eos()]).unwrap());
        let mut constraint = Constraint::new(grammar.clone());
        for &id in &ids {
            assert!(constraint.mask().allows(id), "{model_type}: wire token {id} {:?} masked out",
                    String::from_utf8_lossy(&tok.bytes(id)));
            if id == tok.eos() {
                assert!(constraint.accepting());
                break;
            }
            constraint.advance(id).unwrap();
        }
        // An undeclared function name never passes.
        let bad = ToolCallItem { call_id: "x".into(), name: "rm_rf".into(), arguments_json: "{}".into() };
        let mut constraint = Constraint::new(grammar);
        constraint.advance(d.ids.think_close).unwrap();
        let wire = d.render_tool_call(&tok, &bad).unwrap();
        let mut rejected = false;
        for &id in &wire {
            if !constraint.mask().allows(id) || constraint.advance(id).is_err() {
                rejected = true;
                break;
            }
        }
        assert!(rejected, "{model_type}: an unknown tool name was admitted");
    }
}

#[test]
fn unclosed_reasoning_and_envelope_header_variants_emit_structured_calls() {
    let tok = Tok::new();
    let d = dialect(&tok, "qwen4_moe");

    // 1. Dedicated tool_open emitted directly inside an unclosed reasoning block, while plain
    //    `<tool_call>` bytes earlier in reasoning stay literal reasoning text.
    let mut ids = tok.encode_text("\nchecking `<tool_call>` syntax before calling\n");
    let expected = ToolCallItem {
        call_id: "call_0".into(),
        name: "search".into(),
        arguments_json: json!({"query":"unclosed think","limit":3}).to_string(),
    };
    ids.extend(d.render_tool_call(&tok, &expected).expect("wire form"));
    ids.push(tok.eos());
    let parsed = run_parser(&tok, parser(&d, true, true), &ids);
    assert!(parsed.outcome.errors.is_empty(), "errors: {:?}", parsed.outcome.errors);
    assert_eq!(parsed.reasoning, "checking `<tool_call>` syntax before calling");
    assert_eq!(parsed.outcome.stop_reason, StopReason::ToolCalls);
    assert_eq!(parsed.outcome.tool_calls, vec![expected]);

    // 2. Missing leading `<` (`function=name>`) and `<invoke name="...">` inside a real tool_open envelope.
    for body in [
        "function=search>\n<parameter=query>\nbare header\n</parameter>\n<parameter=limit>\n5\n</parameter>\n</function>",
        "<invoke name=\"search\"><parameter name=\"query\"> bare header </parameter><parameter name=\"limit\">5</parameter></invoke>",
        "<function_calls>\n<invoke name=\"search\">\n<parameter name=\"query\">bare header</parameter>\n<parameter name=\"limit\">5</parameter>\n</invoke>\n</function_calls>",
    ] {
        let mut env_ids = vec![d.ids.tool_open];
        for ch in body.as_bytes().chunks(3) {
            env_ids.extend(tok.encode_text(std::str::from_utf8(ch).unwrap()));
        }
        env_ids.push(d.ids.tool_close);
        env_ids.push(tok.eos());
        let parsed = run_parser(&tok, parser(&d, false, true), &env_ids);
        assert!(parsed.outcome.errors.is_empty(), "body={body:?} errors={:?}", parsed.outcome.errors);
        assert_eq!(parsed.outcome.tool_calls.len(), 1);
        assert_eq!(parsed.outcome.tool_calls[0].name, "search");
        let args: serde_json::Value = serde_json::from_str(&parsed.outcome.tool_calls[0].arguments_json).unwrap();
        assert_eq!(args["limit"], json!(5));
        assert!(args["query"].as_str().unwrap().contains("bare header"));
    }
}
