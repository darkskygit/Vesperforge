use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use serde_json::json;
use vesperforge::{
    chat::{
        pretokenize_tekken_v15, Chat, DigitGrouping, TekkenTokenizer,
        TEKKEN_DEFAULT_NUM_SPECIAL_TOKENS, TEKKEN_DEFAULT_VOCAB_SIZE,
    },
    dialect::{
        AssistantTurn, Codec, ControlIds, Dialect, DialectKind, HistoryItem, HistoryReasoning,
        RenderOptions, ToolCallItem, ToolDef,
    },
    grammar::{Grammar, GrammarSpec, Vocabulary},
    protocol::{SemanticEvent, StopReason},
    stream_parser::{ParserConfig, Step, StreamParser},
};

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "vf_nemochonk_tekken_{tag}_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn synthetic_tekken_json(extra_overflow_entries: bool) -> serde_json::Value {
    let special_tokens = vec![
        json!({"rank": 0, "token_str": "<unk>", "is_control": true}),
        json!({"rank": 1, "token_str": "<s>", "is_control": true}),
        json!({"rank": 2, "token_str": "</s>", "is_control": true}),
        json!({"rank": 3, "token_str": "[INST]", "is_control": true}),
        json!({"rank": 4, "token_str": "[/INST]", "is_control": true}),
        json!({"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": true}),
        json!({"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": true}),
        json!({"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": true}),
        json!({"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": true}),
        json!({"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true}),
        json!({"rank": 10, "token_str": "[IMG]", "is_control": true}),
        json!({"rank": 11, "token_str": "<pad>", "is_control": true}),
        json!({"rank": 12, "token_str": "[IMG_BREAK]", "is_control": true}),
        json!({"rank": 13, "token_str": "[IMG_END]", "is_control": true}),
        json!({"rank": 14, "token_str": "[PREFIX]", "is_control": true}),
        json!({"rank": 15, "token_str": "[MIDDLE]", "is_control": true}),
        json!({"rank": 16, "token_str": "[SUFFIX]", "is_control": true}),
        json!({"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true}),
        json!({"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true}),
        json!({"rank": 19, "token_str": "[TOOL_CONTENT]", "is_control": true}),
        json!({"rank": 24, "token_str": "[AUDIO]", "is_control": true}),
        json!({"rank": 25, "token_str": "[BEGIN_AUDIO]", "is_control": true}),
        json!({"rank": 32, "token_str": "[ARGS]", "is_control": true}),
        json!({"rank": 33, "token_str": "[CALL_ID]", "is_control": true}),
        json!({"rank": 34, "token_str": "[THINK]", "is_control": false}),
        json!({"rank": 35, "token_str": "[/THINK]", "is_control": false}),
        json!({"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true}),
        json!({"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true}),
    ];

    let mut vocab = Vec::with_capacity(270);
    for byte in 0u8..=255 {
        vocab.push(json!({
            "rank": byte as u32,
            "token_bytes": base64_encode(&[byte]),
        }));
    }
    let merges: &[&[u8]] = &[
        b"he", b"ll", b"lo", b"hello", b"fn_a", b"fn_b", b"234", b"567", b"high",
    ];
    for (idx, piece) in merges.iter().enumerate() {
        vocab.push(json!({
            "rank": 256 + idx,
            "token_bytes": base64_encode(piece),
        }));
    }
    if extra_overflow_entries {
        // Ranks >= 261144 must be truncated so token_id = 1000 + rank stays < 262144.
        vocab.push(json!({
            "rank": 261_143,
            "token_bytes": base64_encode(b"LAST_VALID"),
        }));
        vocab.push(json!({
            "rank": 261_144,
            "token_bytes": base64_encode(b"OVERFLOW_A"),
        }));
        vocab.push(json!({
            "rank": 262_143,
            "token_bytes": base64_encode(b"OVERFLOW_B"),
        }));
    }

    json!({
        "config": {
            "version": "v15",
            "default_vocab_size": TEKKEN_DEFAULT_VOCAB_SIZE,
            "default_num_special_tokens": TEKKEN_DEFAULT_NUM_SPECIAL_TOKENS
        },
        "special_tokens": special_tokens,
        "vocab": vocab
    })
}

struct TekkenCodec<'a>(&'a TekkenTokenizer);

impl Codec for TekkenCodec<'_> {
    fn encode_text(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        self.0.encode_ordinary(text, &mut ids);
        ids
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.0.decode(ids, false).unwrap()
    }
}

fn mistral5_dialect(tok: &TekkenTokenizer) -> Dialect {
    let ids = ControlIds::resolve(DialectKind::Mistral5, |t| tok.token_to_id(t), &[2]).unwrap();
    Dialect::new(DialectKind::Mistral5, ids).unwrap()
}

fn minimal_nano_params_for_chat() -> serde_json::Value {
    let pattern = "M-M-";
    json!({
        "dim": 3072,
        "n_layers": 4,
        "head_dim": 128,
        "hidden_dim": 12288,
        "n_heads": 32,
        "n_kv_heads": 2,
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "max_position_embeddings": 1048576,
        "hybrid_layer_pattern": pattern,
        "ffn_type": "clamped_relu_squared",
        "squared_relu_tanh_clamp_scale": 10.0,
        "dsa": {
            "topk": 2048,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 64,
            "norm_eps": 1e-5,
            "sharing": "off,off,off,off",
            "fp8_indexer": true,
            "fp8_kv_cache": true
        },
        "gdp": {
            "n_qk_heads": 24,
            "n_v_heads": 24,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "sigmoid",
            "decay": {"activation": "softplus", "lower_bound": null},
            "num_householder": 3
        },
        "moe": {
            "num_experts": 512,
            "num_experts_per_tok": 16,
            "routed_scale": 2.5,
            "expert_hidden_dim": 2048,
            "num_shared_experts": 1,
            "expert_latent_dim": 768,
            "expert_latent_rms_norm": true,
            "shortcut_moe_pos1": true,
            "renorm_strategy": "after_bias",
            "use_load_balancing_bias": true,
            "router_bias_space": "score"
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": true,
                "write_init_scale": 0.1,
                "retention": {"init": 0.9, "max_forget": 0.999}
            }
        }
    })
}

#[test]
fn tekken_v15_truncates_vocab_to_261144_and_right_groups_digits() {
    let tok = TekkenTokenizer::from_json(&synthetic_tekken_json(true)).unwrap();
    assert_eq!(tok.vocab_size(), 262_144);
    assert_eq!(tok.num_special_tokens(), 1_000);
    assert_eq!(tok.max_bpe_vocab(), 261_144);
    assert_eq!(tok.version(), "v15");

    // Special token IDs 0..37 and is_control flags.
    assert_eq!(tok.token_to_id("<s>"), Some(1));
    assert_eq!(tok.token_to_id("</s>"), Some(2));
    assert_eq!(tok.token_to_id("[INST]"), Some(3));
    assert_eq!(tok.token_to_id("[/INST]"), Some(4));
    assert_eq!(tok.token_to_id("[AVAILABLE_TOOLS]"), Some(5));
    assert_eq!(tok.token_to_id("[/AVAILABLE_TOOLS]"), Some(6));
    assert_eq!(tok.token_to_id("[TOOL_RESULTS]"), Some(7));
    assert_eq!(tok.token_to_id("[/TOOL_RESULTS]"), Some(8));
    assert_eq!(tok.token_to_id("[TOOL_CALLS]"), Some(9));
    assert_eq!(tok.token_to_id("[SYSTEM_PROMPT]"), Some(17));
    assert_eq!(tok.token_to_id("[/SYSTEM_PROMPT]"), Some(18));
    assert_eq!(tok.token_to_id("[ARGS]"), Some(32));
    assert_eq!(tok.token_to_id("[CALL_ID]"), Some(33));
    assert_eq!(tok.token_to_id("[THINK]"), Some(34));
    assert_eq!(tok.token_to_id("[/THINK]"), Some(35));
    assert_eq!(tok.token_to_id("[MODEL_SETTINGS]"), Some(36));
    assert_eq!(tok.token_to_id("[/MODEL_SETTINGS]"), Some(37));

    assert!(tok.is_control_token(1));
    assert!(tok.is_control_token(36));
    assert!(!tok.is_control_token(34));
    assert!(!tok.is_control_token(35));

    // Rank 261,143 maps to 262,143 while ranks >= 261,144 are dropped.
    assert_eq!(tok.token_to_id("LAST_VALID"), Some(262_143));
    assert_eq!(tok.token_to_id("OVERFLOW_A"), None);
    assert_eq!(tok.token_to_id("OVERFLOW_B"), None);
    assert_eq!(tok.token_to_id("A"), Some(1000 + b'A' as u32));

    // decode with skip_control omits <s> (1) but preserves [THINK] (34) and [/THINK] (35).
    let sample_ids = [1, 34, 1000 + b'o' as u32, 1000 + b'k' as u32, 35, 2];
    assert_eq!(tok.decode(&sample_ids, true).unwrap(), "[THINK]ok[/THINK]");
    assert_eq!(
        tok.decode(&sample_ids, false).unwrap(),
        "<s>[THINK]ok[/THINK]</s>"
    );

    // Right-aligned thousands digit grouping vs left-aligned grouping.
    assert_eq!(
        pretokenize_tekken_v15("1234567", DigitGrouping::RightAlignedTriples),
        vec!["1", "234", "567"]
    );
    assert_eq!(
        pretokenize_tekken_v15("12345", DigitGrouping::RightAlignedTriples),
        vec!["12", "345"]
    );
    assert_eq!(
        pretokenize_tekken_v15("123456", DigitGrouping::RightAlignedTriples),
        vec!["123", "456"]
    );
    assert_eq!(
        pretokenize_tekken_v15("1234567", DigitGrouping::LeftAlignedTriples),
        vec!["123", "456", "7"]
    );

    // Complete Unicode \p{M} coverage keeps combining marks attached across scripts.
    assert_eq!(
        pretokenize_tekken_v15("น้ำ", DigitGrouping::RightAlignedTriples),
        vec!["น้ำ"]
    );
    assert_eq!(
        pretokenize_tekken_v15("हिन्दी", DigitGrouping::RightAlignedTriples),
        vec!["हिन्दी"]
    );
    assert_eq!(
        pretokenize_tekken_v15("مَرْحَبًا", DigitGrouping::RightAlignedTriples),
        vec!["مَرْحَبًا"]
    );
    assert_eq!(
        pretokenize_tekken_v15("a\u{FE0F}", DigitGrouping::RightAlignedTriples),
        vec!["a\u{FE0F}"]
    );

    // Verify BPE encodes right-grouped chunks using merged "234" and "567" tokens.
    let mut digit_ids = Vec::new();
    tok.encode_ordinary("1234567", &mut digit_ids);
    assert_eq!(
        digit_ids,
        vec![
            1000 + b'1' as u32,
            tok.token_to_id("234").unwrap(),
            tok.token_to_id("567").unwrap(),
        ]
    );

    // Verify Chat::load discovers tekken.json + params.json when tokenizer.json and config.json are absent.
    let dir = ScratchDir::new("chat");
    std::fs::write(
        dir.path().join("tekken.json"),
        serde_json::to_string(&synthetic_tekken_json(true)).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("params.json"),
        serde_json::to_string(&minimal_nano_params_for_chat()).unwrap(),
    )
    .unwrap();
    let chat = Chat::load(dir.path()).unwrap();
    assert_eq!(chat.dialect_kind(), Some(DialectKind::Mistral5));
    assert_eq!(chat.eos_ids(), &[2]);
}

#[test]
fn mistral5_v15_prompt_wire_parity() {
    let tok = TekkenTokenizer::from_json(&synthetic_tekken_json(false)).unwrap();
    let dialect = mistral5_dialect(&tok);
    let codec = TekkenCodec(&tok);

    let tool = ToolDef::from_value(&json!({
        "name": "get_weather",
        "description": "Lookup city weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }
    }))
    .unwrap();

    // 1. First turn with system, tools, and default high reasoning effort.
    let history = vec![
        HistoryItem::System("Be precise.".into()),
        HistoryItem::User("Weather in Tokyo?".into()),
    ];
    let opts_high = RenderOptions {
        tools: vec![tool.clone()],
        history_reasoning: HistoryReasoning::ClearBeforeLastUser,
        thinking: true,
    };
    let plan = dialect
        .assemble_with_effort(&history, &opts_high, Some("high"), &codec)
        .unwrap();
    assert!(!plan.starts_in_reasoning);
    let rendered = tok.decode(&plan.ids, false).unwrap();
    assert!(rendered.starts_with("<s>[SYSTEM_PROMPT]Be precise.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"));
    assert!(rendered.contains(
        "[/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Weather in Tokyo?[/INST]"
    ));
    assert!(rendered.ends_with("[/INST]"));
    assert!(!rendered.contains("\"strict\""));

    // 2. reasoning_effort = "off" with no json_schema emits zero [MODEL_SETTINGS] tokens.
    let opts_off = RenderOptions {
        thinking: false,
        ..Default::default()
    };
    let plan_off = dialect
        .assemble_with_effort(&[HistoryItem::User("hi".into())], &opts_off, Some("off"), &codec)
        .unwrap();
    assert!(!plan_off.ids.contains(&36));
    assert!(!plan_off.ids.contains(&37));
    assert_eq!(tok.decode(&plan_off.ids, false).unwrap(), "<s>[INST]hi[/INST]");

    // 3. json_schema + reasoning_effort preserves alphabetical key order in [MODEL_SETTINGS].
    let opts_schema = RenderOptions {
        thinking: true,
        ..Default::default()
    };
    let schema = json!({"type": "object"});
    let plan_schema = dialect
        .assemble_with_model_settings(
            &[HistoryItem::User("json".into())],
            &opts_schema,
            Some("max"),
            Some(&schema),
            &codec,
        )
        .unwrap();
    let rendered_schema = tok.decode(&plan_schema.ids, false).unwrap();
    assert!(rendered_schema.contains(
        "[MODEL_SETTINGS]{\"json_schema\": {\"type\": \"object\"}, \"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]"
    ));

    // 4. Multi-turn V15 tool call (NO [CALL_ID]) and V15 tool result (NO JSON wrapper).
    let multi = vec![
        HistoryItem::User("turn 1".into()),
        HistoryItem::Assistant(AssistantTurn {
            reasoning: Some("old thought".into()),
            content: String::new(),
            tool_calls: vec![ToolCallItem {
                call_id: "call_0".into(),
                name: "get_weather".into(),
                arguments_json: r#"{"city":"Tokyo"}"#.into(),
            }],
            replay: Vec::new(),
        }),
        HistoryItem::ToolResult {
            call_id: "call_0".into(),
            output: "22C sunny".into(),
        },
        HistoryItem::Assistant(AssistantTurn {
            reasoning: Some("older reply thought".into()),
            content: "It is 22C.".into(),
            tool_calls: Vec::new(),
            replay: Vec::new(),
        }),
        HistoryItem::User("turn 2".into()),
        HistoryItem::Assistant(AssistantTurn {
            reasoning: Some("active thought".into()),
            content: String::new(),
            tool_calls: vec![ToolCallItem {
                call_id: "call_1".into(),
                name: "get_weather".into(),
                arguments_json: r#"{"city":"Osaka"}"#.into(),
            }],
            replay: Vec::new(),
        }),
        HistoryItem::ToolResult {
            call_id: "call_1".into(),
            output: "19C cloudy".into(),
        },
    ];
    let plan_multi = dialect.assemble(&multi, &opts_high, &codec).unwrap();
    assert!(!plan_multi.ids.contains(&33), "V15 prompt must never emit [CALL_ID]");
    assert_eq!(
        plan_multi.ids.iter().filter(|&&id| id == 5).count(),
        1,
        "[AVAILABLE_TOOLS] must appear only before the first user turn"
    );
    assert_eq!(
        plan_multi.ids.iter().filter(|&&id| id == 36).count(),
        1,
        "[MODEL_SETTINGS] must appear only before the first user turn"
    );
    let rendered_multi = tok.decode(&plan_multi.ids, false).unwrap();
    assert!(!rendered_multi.contains("old thought"));
    assert!(rendered_multi.contains("[THINK]active thought[/THINK]"));
    assert!(rendered_multi.contains("[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Tokyo\"}</s>"));
    assert!(rendered_multi.contains("[TOOL_RESULTS]22C sunny[/TOOL_RESULTS]"));
    assert!(rendered_multi.contains("[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Osaka\"}</s>"));
    assert!(rendered_multi.contains("[TOOL_RESULTS]19C cloudy[/TOOL_RESULTS]"));
}

#[test]
fn mistral5_stream_parser_and_grammar_roundtrip() {
    let tok = TekkenTokenizer::from_json(&synthetic_tekken_json(false)).unwrap();
    let dialect = mistral5_dialect(&tok);

    let tool_a = ToolDef::from_value(&json!({
        "name": "fn_a",
        "description": "Tool A",
        "parameters": {
            "type": "object",
            "properties": {"k": {"type": "integer"}},
            "required": ["k"]
        }
    }))
    .unwrap();
    let tool_b = ToolDef::from_value(&json!({
        "name": "fn_b",
        "description": "Tool B",
        "parameters": {
            "type": "object",
            "properties": {"k": {"type": "integer"}},
            "required": ["k"]
        }
    }))
    .unwrap();

    // 1. StreamParser over [THINK]...[/THINK] + parallel V15 [TOOL_CALLS] with byte-chunked tokens.
    let mut parser = StreamParser::new(ParserConfig {
        dialect: dialect.clone(),
        tools: vec![tool_a.clone(), tool_b.clone()],
        starts_in_reasoning: false,
        reasoning_prefix: Vec::new(),
        parallel_tool_calls: true,
        tools_enabled: true,
        call_id_prefix: "call".into(),
    });
    let push_bytes = |parser: &mut StreamParser, bytes: &[u8]| {
        for &b in bytes {
            let id = 1000 + b as u32;
            assert_eq!(parser.push(id, &[b]), Step::Continue);
        }
    };
    assert_eq!(parser.push(34, b"[THINK]"), Step::Continue);
    push_bytes(&mut parser, "plan \u{2713}".as_bytes());
    assert_eq!(parser.push(35, b"[/THINK]"), Step::Continue);
    assert_eq!(parser.push(9, b"[TOOL_CALLS]"), Step::Continue);
    push_bytes(&mut parser, b"fn_a");
    assert_eq!(parser.push(32, b"[ARGS]"), Step::Continue);
    push_bytes(&mut parser, br#"{"k":1}"#);
    assert_eq!(parser.push(9, b"[TOOL_CALLS]"), Step::Continue);
    push_bytes(&mut parser, b"fn_b");
    assert_eq!(parser.push(32, b"[ARGS]"), Step::Continue);
    push_bytes(&mut parser, br#"{"k":2}"#);
    assert_eq!(parser.push(2, b"</s>"), Step::Continue);

    let events = parser.take_events();
    let outcome = parser.finish(None, StopReason::EndTurn);
    assert!(outcome.errors.is_empty(), "unexpected errors: {:?}", outcome.errors);
    assert_eq!(outcome.reasoning, "plan \u{2713}");
    assert_eq!(outcome.tool_calls.len(), 2);
    assert_eq!(outcome.tool_calls[0].call_id, "call_0");
    assert_eq!(outcome.tool_calls[0].name, "fn_a");
    assert_eq!(outcome.tool_calls[0].arguments_json, r#"{"k":1}"#);
    assert_eq!(outcome.tool_calls[1].call_id, "call_1");
    assert_eq!(outcome.tool_calls[1].name, "fn_b");
    assert_eq!(outcome.tool_calls[1].arguments_json, r#"{"k":2}"#);
    assert!(events
        .iter()
        .any(|e| matches!(e, SemanticEvent::ToolCallAdded { name, .. } if name == "fn_a")));
    assert!(events
        .iter()
        .any(|e| matches!(e, SemanticEvent::ToolCallArgsDelta { .. })));
    assert!(events
        .iter()
        .any(|e| matches!(e, SemanticEvent::ToolCallDone { name, .. } if name == "fn_b")));

    // 2. Legacy V11 [CALL_ID] tolerance + parallel_tool_calls = false stop.
    let mut legacy_parser = StreamParser::new(ParserConfig {
        dialect: dialect.clone(),
        tools: vec![tool_a.clone(), tool_b.clone()],
        starts_in_reasoning: false,
        reasoning_prefix: Vec::new(),
        parallel_tool_calls: false,
        tools_enabled: true,
        call_id_prefix: "call".into(),
    });
    assert_eq!(legacy_parser.push(9, b"[TOOL_CALLS]"), Step::Continue);
    for &b in b"fn_a" {
        assert_eq!(legacy_parser.push(1000 + b as u32, &[b]), Step::Continue);
    }
    assert_eq!(legacy_parser.push(33, b"[CALL_ID]"), Step::Continue);
    for &b in b"legacy999" {
        assert_eq!(legacy_parser.push(1000 + b as u32, &[b]), Step::Continue);
    }
    assert_eq!(legacy_parser.push(32, b"[ARGS]"), Step::Continue);
    for &b in br#"{"k":1"# {
        assert_eq!(legacy_parser.push(1000 + b as u32, &[b]), Step::Continue);
    }
    assert_eq!(
        legacy_parser.push(1000 + b'}' as u32, b"}"),
        Step::StopAfterFirstCall
    );
    let legacy_out = legacy_parser.finish(None, StopReason::EndTurn);
    assert!(legacy_out.errors.is_empty());
    assert_eq!(legacy_out.tool_calls.len(), 1);
    assert_eq!(legacy_out.tool_calls[0].call_id, "legacy999");

    // 3. Grammar token-mask acceptance and rejection for Mistral 5 tool calls.
    let mut vocab_bytes: Vec<Option<Vec<u8>>> = vec![None; 1256];
    for byte in 0u8..=255 {
        vocab_bytes[1000 + byte as usize] = Some(vec![byte]);
    }
    let vocab = Arc::new(Vocabulary::new(vocab_bytes));

    let grammar = Grammar::compile(
        &GrammarSpec::ToolCalls {
            tools: vec![tool_a.clone(), tool_b.clone()],
            parallel: true,
            starts_in_reasoning: false,
        },
        Some(&dialect),
        vocab.clone(),
        &[2],
    )
    .unwrap();

    // Sequence: [THINK]ok[/THINK][TOOL_CALLS]fn_a[ARGS]{"k":1}[TOOL_CALLS]fn_b[ARGS]{"k":2}</s>
    let mut state = grammar.start();
    assert!(grammar.mask(&state).allows(34));
    assert!(grammar.mask(&state).allows(9));
    assert!(!grammar.mask(&state).allows(2));

    let mut seq: Vec<u32> = vec![34];
    seq.extend(b"ok".iter().map(|&b| 1000 + b as u32));
    seq.extend([35, 9]);
    seq.extend(b"fn_a".iter().map(|&b| 1000 + b as u32));
    seq.push(32);
    seq.extend(br#"{"k":1}"#.iter().map(|&b| 1000 + b as u32));
    seq.push(9);
    seq.extend(b"fn_b".iter().map(|&b| 1000 + b as u32));
    seq.push(32);
    seq.extend(br#"{"k":2}"#.iter().map(|&b| 1000 + b as u32));

    for &id in &seq {
        assert!(
            grammar.mask(&state).allows(id),
            "mask rejected valid token {id}"
        );
        state = grammar.advance(&state, id).expect("grammar advance");
    }
    assert!(grammar.mask(&state).allows(2), "completed tool call must allow </s>");
    assert!(grammar.mask(&state).allows(9), "parallel mode must allow another [TOOL_CALLS]");
    assert!(grammar.advance(&state, 2).is_some());

    // Reject unknown tool name and wrong schema value type ("k" must be integer).
    let s_call = grammar.advance(&grammar.start(), 9).unwrap();
    assert!(!grammar.mask(&s_call).allows(1000 + b'z' as u32));

    let mut s_args = s_call;
    for &b in b"fn_a" {
        s_args = grammar.advance(&s_args, 1000 + b as u32).unwrap();
    }
    s_args = grammar.advance(&s_args, 32).unwrap();
    for &b in br#"{"k":"# {
        s_args = grammar.advance(&s_args, 1000 + b as u32).unwrap();
    }
    assert!(grammar.mask(&s_args).allows(1000 + b'7' as u32));
    assert!(!grammar.mask(&s_args).allows(1000 + b'"' as u32));

    // Non-parallel grammar must forbid a second [TOOL_CALLS] after the first call completes.
    let single_grammar = Grammar::compile(
        &GrammarSpec::ToolCalls {
            tools: vec![tool_a],
            parallel: false,
            starts_in_reasoning: false,
        },
        Some(&dialect),
        vocab.clone(),
        &[2],
    )
    .unwrap();
    let mut s_single = single_grammar.advance(&single_grammar.start(), 9).unwrap();
    for &b in b"fn_a" {
        s_single = single_grammar.advance(&s_single, 1000 + b as u32).unwrap();
    }
    s_single = single_grammar.advance(&s_single, 32).unwrap();
    for &b in br#"{"k":1}"# {
        s_single = single_grammar.advance(&s_single, 1000 + b as u32).unwrap();
    }
    assert!(single_grammar.mask(&s_single).allows(2));
    assert!(!single_grammar.mask(&s_single).allows(9));

    // 4. GrammarSpec::Json with Mistral 5 allows optional [THINK]...[/THINK] and direct JSON.
    let json_schema = json!({
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": false
    });
    let json_grammar = Grammar::compile(
        &GrammarSpec::Json {
            schema: Some(json_schema),
            strict: true,
        },
        Some(&dialect),
        vocab.clone(),
        &[2],
    )
    .unwrap();
    let j_start = json_grammar.start();
    assert!(json_grammar.mask(&j_start).allows(34));
    assert!(json_grammar.mask(&j_start).allows(1000 + b'{' as u32));
    assert!(!json_grammar.mask(&j_start).allows(2));

    // Path A: [THINK]plan[/THINK]{"ok":true}</s>
    let mut j_think = json_grammar.advance(&j_start, 34).unwrap();
    for &b in b"plan" {
        j_think = json_grammar.advance(&j_think, 1000 + b as u32).unwrap();
    }
    j_think = json_grammar.advance(&j_think, 35).unwrap();
    for &b in br#"{"ok":true}"# {
        assert!(json_grammar.mask(&j_think).allows(1000 + b as u32));
        j_think = json_grammar.advance(&j_think, 1000 + b as u32).unwrap();
    }
    assert!(json_grammar.mask(&j_think).allows(2));
    assert!(json_grammar.advance(&j_think, 2).is_some());

    // Path B: direct {"ok":false}</s> without [THINK]
    let mut j_direct = j_start.clone();
    for &b in br#"{"ok":false}"# {
        assert!(json_grammar.mask(&j_direct).allows(1000 + b as u32));
        j_direct = json_grammar.advance(&j_direct, 1000 + b as u32).unwrap();
    }
    assert!(json_grammar.mask(&j_direct).allows(2));
    assert!(json_grammar.advance(&j_direct, 2).is_some());

    // Leading whitespace before [THINK] is rejected in both JSON and tool grammars.
    let j_ws = json_grammar.advance(&j_start, 1000 + b' ' as u32).unwrap();
    assert!(!json_grammar.mask(&j_ws).allows(34));
    let t_ws = grammar.advance(&grammar.start(), 1000 + b' ' as u32).unwrap();
    assert!(!grammar.mask(&t_ws).allows(34));

    // 5. StreamParser absorbs leading whitespace before [THINK] without leaking reasoning.
    let mut ws_parser = StreamParser::new(ParserConfig {
        dialect: dialect.clone(),
        tools: Vec::new(),
        starts_in_reasoning: false,
        reasoning_prefix: Vec::new(),
        parallel_tool_calls: true,
        tools_enabled: false,
        call_id_prefix: "call".into(),
    });
    assert_eq!(ws_parser.push(1000 + b' ' as u32, b"  "), Step::Continue);
    assert_eq!(ws_parser.push(1000 + b'\n' as u32, b"\n"), Step::Continue);
    assert_eq!(ws_parser.push(34, b"[THINK]"), Step::Continue);
    for &b in b"hidden" {
        assert_eq!(ws_parser.push(1000 + b as u32, &[b]), Step::Continue);
    }
    assert_eq!(ws_parser.push(35, b"[/THINK]"), Step::Continue);
    for &b in b"visible" {
        assert_eq!(ws_parser.push(1000 + b as u32, &[b]), Step::Continue);
    }
    assert_eq!(ws_parser.push(2, b"</s>"), Step::Continue);
    let ws_out = ws_parser.finish(None, StopReason::EndTurn);
    assert!(ws_out.errors.is_empty());
    assert_eq!(ws_out.reasoning, "hidden");
    assert_eq!(ws_out.content, "visible");

    // 6. StreamParser preserves trailing bytes after closing '}' in the same token ("}foo").
    let mut trail_parser = StreamParser::new(ParserConfig {
        dialect,
        tools: vec![ToolDef::from_value(&json!({
            "name": "fn_a",
            "description": "Tool A",
            "parameters": {
                "type": "object",
                "properties": {"k": {"type": "integer"}},
                "required": ["k"]
            }
        }))
        .unwrap()],
        starts_in_reasoning: false,
        reasoning_prefix: Vec::new(),
        parallel_tool_calls: true,
        tools_enabled: true,
        call_id_prefix: "call".into(),
    });
    assert_eq!(trail_parser.push(9, b"[TOOL_CALLS]"), Step::Continue);
    assert_eq!(trail_parser.push(1000, b"fn_a"), Step::Continue);
    assert_eq!(trail_parser.push(32, b"[ARGS]"), Step::Continue);
    assert_eq!(trail_parser.push(1001, br#"{"k":1"#), Step::Continue);
    assert_eq!(trail_parser.push(1002, b"}foo"), Step::Continue);
    assert_eq!(trail_parser.push(2, b"</s>"), Step::Continue);
    let trail_out = trail_parser.finish(None, StopReason::EndTurn);
    assert!(trail_out.errors.is_empty(), "unexpected errors: {:?}", trail_out.errors);
    assert_eq!(trail_out.tool_calls.len(), 1);
    assert_eq!(trail_out.tool_calls[0].name, "fn_a");
    assert_eq!(trail_out.tool_calls[0].arguments_json, r#"{"k":1}"#);
    assert_eq!(trail_out.content, "foo");
}
