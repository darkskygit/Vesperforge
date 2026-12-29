use std::{process::Command, sync::Arc};

use serde_json::{Value, json};
use vesperforge::{
    dialect::{AssistantTurn, ControlIds, Dialect, DialectKind, ToolDef},
    ernie55_chat::{Control, STOP_IDS},
    ernie55_loader::estimate_memory_bytes,
    grammar::{Grammar, GrammarSpec, Vocabulary},
    load_policy::{
        Checkpoint, EnvKnobs, LoadPolicyInput, ModelLoad, ernie55_lane_memory, ernie55_weight_bytes, resolve,
    },
    precision::{ModelKind, Plan, PrecisionMode, auto_plan_for, resolve as resolve_plan},
    protocol::{ReplaySegKind, StopReason},
    quant_convert::{self, Target},
    stream_parser::{ParserConfig, Step, StreamParser},
};

#[path = "../../../tests/support/ernie55.rs"]
mod fixture;

fn assert_child_passed(output: &std::process::Output, context: &str) {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{context}\nstatus: {}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status
    );
}

#[test]
fn dspark_lane_reserves_copy_history_only_when_copying_is_on() {
    const CHILD: &str = "VESPERFORGE_TEST_ERNIE55_LANE";
    if std::env::var_os(CHILD).is_some() {
        eprintln!("lane bytes {}", ernie55_lane_memory(true).0 - ernie55_lane_memory(false).0);
        return;
    }
    // The three DSpark rings take 1,327,104 bytes and the copy history takes 4 MiB.
    for (copy, expected) in [("1", 5_521_408), ("0", 1_327_104)] {
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "dspark_lane_reserves_copy_history_only_when_copying_is_on", "--nocapture"])
            .env(CHILD, "1")
            .env("VESPERFORGE_COPY_DRAFT", copy)
            .output()
            .unwrap();
        assert_child_passed(&output, &format!("VESPERFORGE_COPY_DRAFT={copy}"));
        let stderr = String::from_utf8_lossy(&output.stderr);
        let bytes = stderr.lines().find_map(|line| line.strip_prefix("lane bytes ")).expect("child result");
        assert_eq!(bytes.parse::<u64>().unwrap(), expected, "VESPERFORGE_COPY_DRAFT={copy}");
    }
}

#[test]
fn cli_dry_run_selects_ernie_and_preserves_literal_reasoning_tags() {
    let directory = fixture::Fixture::new();
    fixture::write_chat(directory.path());
    let output = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
        .arg("--model")
        .arg(directory.path())
        .args(["--prompt", "Literal <ernie:think>", "--dry-run", "--json"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    let ids: Vec<u32> = serde_json::from_value(result["token_ids"].clone()).unwrap();
    assert_eq!(ids.first(), Some(&(Control::Mask as u32)));
    assert!(ids.ends_with(&[Control::ThinkOpen as u32, Control::ThinkClose as u32]));
    assert_eq!(
        ids.iter()
            .filter(|&&id| id == Control::ThinkOpen as u32)
            .count(),
        1
    );
    assert_eq!(result["eos_token_ids"], json!(STOP_IDS));
    assert!(
        result["prompt"]
            .as_str()
            .unwrap()
            .contains("Literal <ernie:think>")
    );

    let checkpoint = Checkpoint::probe(directory.path());
    assert!(checkpoint.ernie55);
    let policy = resolve(
        &LoadPolicyInput::serve_with_precision(PrecisionMode::Auto),
        &checkpoint,
        &EnvKnobs::default(),
    );
    assert!(matches!(policy.load, ModelLoad::Mtp));
    assert!(policy.auto_mtp);
    let disabled = resolve(
        &LoadPolicyInput::serve_with_precision(PrecisionMode::Auto),
        &checkpoint,
        &EnvKnobs {
            mtp: Some("0".into()),
            ..EnvKnobs::default()
        },
    );
    assert!(matches!(disabled.load, ModelLoad::Plain));
    assert!(!disabled.auto_mtp);
    assert_eq!(
        ernie55_weight_bytes(false),
        estimate_memory_bytes(0, 0, false).unwrap() + 6 * 28_672 * 512 * 3
    );
    assert_eq!(
        ernie55_weight_bytes(true) - ernie55_weight_bytes(false),
        11_031_006_620
    );
    let raw_config: Value = serde_json::from_str(fixture::CONFIG).unwrap();
    assert_eq!(
        quant_convert::estimated_resident_bytes(
            directory.path(),
            &raw_config,
            &|_| true,
            Target::Auto,
            1 << 40,
        )
        .unwrap(),
        None
    );
    let (plain_base, plain_per_tok) = ernie55_lane_memory(false);
    let (dspark_base, dspark_per_tok) = ernie55_lane_memory(true);
    assert!(dspark_base > plain_base);
    assert_eq!(dspark_per_tok, plain_per_tok);
    assert_eq!(
        auto_plan_for(ModelKind::Ernie55, 1_048_576, 4),
        Plan::C_ERNIE55_PREFILL
    );
    assert_eq!(
        resolve_plan(PrecisionMode::Exact, ModelKind::Ernie55, 1_048_576, 4),
        Plan::EXACT
    );

    let no_mtp = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
        .arg("--model")
        .arg(directory.path())
        .args(["--prompt", "Hello", "--no-mtp", "--dry-run", "--json"])
        .output()
        .unwrap();
    assert!(
        no_mtp.status.success(),
        "{}",
        String::from_utf8_lossy(&no_mtp.stderr)
    );
}

fn dialect() -> Dialect {
    let kind = DialectKind::from_model_type("ernie5_5_moe").unwrap();
    let controls = [
        Control::Mask,
        Control::Start,
        Control::End,
        Control::SystemOpen,
        Control::SystemClose,
        Control::GlobalOpen,
        Control::GlobalClose,
        Control::ToolsOpen,
        Control::ToolsClose,
        Control::OutputOpen,
        Control::OutputClose,
        Control::CallOpen,
        Control::CallClose,
        Control::ThinkOpen,
        Control::ThinkClose,
    ];
    Dialect::new(
        kind,
        ControlIds::resolve(
            kind,
            |spelling| {
                controls
                    .iter()
                    .find(|control| control.spelling() == spelling)
                    .map(|&control| control as u32)
            },
            &STOP_IDS,
        )
        .unwrap(),
    )
    .unwrap()
}

#[test]
fn tool_grammar_and_shared_parser_handle_split_invocations() {
    let dialect = dialect();
    let tool = ToolDef::from_value(&json!({"name":"read","parameters":{
        "type":"object", "properties":{"floor":{"type":"integer"},"room":{"type":"string","enum":["west","east"]}},
        "required":["floor","room"],"additionalProperties":false
    }})).unwrap();
    let grammar = Grammar::compile(
        &GrammarSpec::ToolCalls {
            tools: vec![tool.clone()],
            parallel: false,
            starts_in_reasoning: true,
        },
        Some(&dialect),
        Arc::new(Vocabulary::new(vec![Some(b"x".to_vec())])),
        &STOP_IDS,
    )
    .unwrap();
    let mut state = grammar.start();
    let mut parser = StreamParser::new(ParserConfig {
        dialect: dialect.clone(),
        tools: vec![tool],
        starts_in_reasoning: true,
        reasoning_prefix: vec![Control::ThinkOpen as u32],
        parallel_tool_calls: false,
        tools_enabled: true,
        call_id_prefix: "call_test".into(),
    });
    assert_eq!(parser.push(100, b"Check"), Step::Continue);
    for control in [Control::ThinkClose, Control::CallOpen] {
        state = grammar.step_special(&state, control as u32).unwrap();
        assert_eq!(parser.push(control as u32, &[]), Step::Continue);
    }
    for fragment in [
        &b"\n<invoke name=\"read\"><parameter name=\"fl"[..],
        &b"oor\">2</parameter><parameter name=\"room\">west</parameter>"[..],
        &b"</invoke>\n"[..],
    ] {
        for &byte in fragment {
            state = grammar.step_byte(&state, byte).unwrap();
        }
        assert_eq!(parser.push(100, fragment), Step::Continue);
        assert!(parser.tool_calls().is_empty());
    }
    state = grammar
        .step_special(&state, Control::CallClose as u32)
        .unwrap();
    assert!(grammar.accepting(&state));
    assert!(grammar.step_special(&state, Control::End as u32).is_some());
    assert_eq!(
        parser.push(Control::CallClose as u32, &[]),
        Step::StopAfterFirstCall
    );
    let outcome = parser.finish(Some(Control::End as u32), StopReason::EndTurn);
    assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
    assert_eq!(outcome.reasoning, "Check");
    assert_eq!(outcome.tool_calls.len(), 1);
    assert_eq!(
        outcome.tool_calls[0].arguments_json,
        r#"{"floor":2,"room":"west"}"#
    );
    assert!(outcome.replay.iter().any(|seg| matches!(
        &seg.kind,
        ReplaySegKind::ToolCall { call_id, name, .. }
            if call_id == "call_test_0" && name == "read"
    )));
    let turn = AssistantTurn {
        reasoning: Some(outcome.reasoning.clone()),
        content: outcome.content.clone(),
        tool_calls: outcome.tool_calls.clone(),
        replay: outcome.replay.clone(),
    };
    assert!(dialect.replay_matches(&turn));
}

#[test]
fn ernie55_parallel_tool_calls_replay_and_thinking_off_rejects_duplicate_think() {
    let dialect = dialect();
    let tool = ToolDef::from_value(&json!({"name":"read","parameters":{
        "type":"object", "properties":{"room":{"type":"string"}},
        "required":["room"],"additionalProperties":false
    }}))
    .unwrap();

    // Parallel tool calls in one <ernie:call> block plus trailing whitespace after CallClose.
    let mut parser = StreamParser::new(ParserConfig {
        dialect: dialect.clone(),
        tools: vec![tool.clone()],
        starts_in_reasoning: true,
        reasoning_prefix: vec![Control::ThinkOpen as u32],
        parallel_tool_calls: true,
        tools_enabled: true,
        call_id_prefix: "call_par".into(),
    });
    assert_eq!(parser.push(100, b"Plan"), Step::Continue);
    assert_eq!(parser.push(Control::ThinkClose as u32, &[]), Step::Continue);
    assert_eq!(parser.push(Control::CallOpen as u32, &[]), Step::Continue);
    assert_eq!(
        parser.push(
            101,
            b"\n<invoke name=\"read\"><parameter name=\"room\">west</parameter></invoke>\n"
        ),
        Step::Continue
    );
    assert_eq!(
        parser.push(
            102,
            b"<invoke name=\"read\"><parameter name=\"room\">east</parameter></invoke>\n"
        ),
        Step::Continue
    );
    assert_eq!(parser.push(Control::CallClose as u32, &[]), Step::Continue);
    assert_eq!(parser.push(103, b"\n"), Step::Continue);
    let outcome = parser.finish(Some(Control::End as u32), StopReason::EndTurn);
    assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
    assert_eq!(outcome.tool_calls.len(), 2);
    let tool_segs: Vec<_> = outcome
        .replay
        .iter()
        .filter(|seg| matches!(seg.kind, ReplaySegKind::ToolCall { .. }))
        .collect();
    assert_eq!(tool_segs.len(), 2);
    let replayed_call_ids: Vec<u32> = tool_segs
        .iter()
        .flat_map(|seg| seg.token_ids.iter().copied())
        .collect();
    assert_eq!(
        replayed_call_ids,
        vec![
            Control::CallOpen as u32,
            101,
            102,
            Control::CallClose as u32,
            103
        ]
    );
    let turn = AssistantTurn {
        reasoning: Some(outcome.reasoning.clone()),
        content: outcome.content.clone(),
        tool_calls: outcome.tool_calls.clone(),
        replay: outcome.replay.clone(),
    };
    assert!(dialect.replay_matches(&turn));

    // thinking: false starts in State::Content and rejects a duplicate <ernie:think>.
    let mut no_think = StreamParser::new(ParserConfig {
        dialect: dialect.clone(),
        tools: vec![tool.clone()],
        starts_in_reasoning: false,
        reasoning_prefix: Vec::new(),
        parallel_tool_calls: true,
        tools_enabled: true,
        call_id_prefix: "call_nt".into(),
    });
    assert_eq!(
        no_think.push(Control::ThinkOpen as u32, &[]),
        Step::Continue
    );
    let rejected = no_think.finish(Some(Control::End as u32), StopReason::EndTurn);
    assert!(
        rejected
            .errors
            .iter()
            .any(|err| err.contains("unexpected ERNIE control")),
        "{:?}",
        rejected.errors
    );

    // thinking: false accepts visible content and tool calls directly with matching replay.
    let mut direct = StreamParser::new(ParserConfig {
        dialect: dialect.clone(),
        tools: vec![tool],
        starts_in_reasoning: false,
        reasoning_prefix: Vec::new(),
        parallel_tool_calls: true,
        tools_enabled: true,
        call_id_prefix: "call_dir".into(),
    });
    assert_eq!(direct.push(200, b"Ready"), Step::Continue);
    assert_eq!(direct.push(Control::CallOpen as u32, &[]), Step::Continue);
    assert_eq!(
        direct.push(
            201,
            b"\n<invoke name=\"read\"><parameter name=\"room\">north</parameter></invoke>\n"
        ),
        Step::Continue
    );
    assert_eq!(direct.push(Control::CallClose as u32, &[]), Step::Continue);
    let direct_out = direct.finish(Some(Control::End as u32), StopReason::EndTurn);
    assert!(direct_out.errors.is_empty(), "{:?}", direct_out.errors);
    assert_eq!(direct_out.content, "Ready");
    assert_eq!(direct_out.tool_calls.len(), 1);
    let direct_turn = AssistantTurn {
        reasoning: None,
        content: direct_out.content.clone(),
        tool_calls: direct_out.tool_calls.clone(),
        replay: direct_out.replay.clone(),
    };
    assert!(dialect.replay_matches(&direct_turn));
}
