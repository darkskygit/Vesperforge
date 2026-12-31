#![recursion_limit = "256"]

use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

use serde_json::{Value, json};
use vesperforge::{
    dialect::{
        AssistantTurn, Codec, ControlIds, Dialect, DialectKind, HistoryItem, RenderOptions,
        ToolCallItem, canonical_tools,
    },
    grammar::{Grammar, GrammarSpec, Vocabulary},
    inkling2_loader::{Inkling2Config, Inkling2Manifest, Inkling2Scratch},
    protocol::{SemanticEvent, StopReason},
    stream_parser::{ParserConfig, Step, StreamParser},
};

#[path = "support/inkling2.rs"]
mod fixture;
use fixture::{Fixture, MAIN, TOKENS, Tensors, config, mtp_tensors, text_tensors};
const GIB: u64 = 1 << 30;

#[test]
fn inkling2_inspects_and_streams_mixed_checkpoint_with_optional_mtp() {
    let fixture = Fixture::new();
    let raw = config();
    assert_eq!(raw["quantization_config"]["quant_method"], "modelopt");
    assert!(Inkling2Config::recognizes(&raw));
    let mut architecture_only = raw.clone();
    architecture_only
        .as_object_mut()
        .unwrap()
        .remove("model_type");
    assert!(Inkling2Config::from_config(&architecture_only).is_ok());
    assert!(!Inkling2Config::recognizes(
        &json!({"model_type": "another_model", "quantization_config": raw["quantization_config"]})
    ));
    let cfg = Inkling2Config::from_config(&raw).unwrap();
    assert_eq!(cfg.text_config.final_logit_softcapping, 30.0);
    assert_eq!(cfg.text_config.route_scale, 8.0);
    fixture.json("config.json", &raw);
    let mut text = text_tensors();
    let mtp = mtp_tensors();
    let mut quant = json!({
        "quant_method": "inkling2",
        "model": {"parameter_groups": text.groups()}, "mtp": {"parameter_groups": mtp.groups()},
    });
    fixture.json("hf_quant_config.json", &quant);
    text.write(&fixture.0.join(MAIN));
    mtp.write(&fixture.0.join("mtp.safetensors"));
    let index: BTreeMap<_, _> = text.header.keys().map(|name| (name, MAIN)).collect();
    fixture.json(
        "model.safetensors.index.json",
        &json!({"weight_map": index}),
    );
    let manifest = Inkling2Manifest::inspect(&fixture.0).unwrap();
    assert_eq!(manifest.text_tensors().count(), 822);
    assert_eq!(manifest.mtp_tensors().count(), 54);
    assert_eq!(manifest.text_bytes, 18_889_358_496);
    assert_eq!(manifest.mtp_bytes, 635_795_744);
    assert_eq!(
        (
            manifest.skipped_vision_tensors,
            manifest.skipped_vision_bytes
        ),
        (1, 12)
    );
    let mut counts = [0, 0];
    manifest
        .stream_tensors(true, |tensor, bytes, draft| {
            counts[usize::from(draft)] += 1;
            assert!(!tensor.name.starts_with("model.visual."));
            assert_eq!(bytes.len(), tensor.range.len());
            assert_eq!(bytes[0], 0);
            Ok(())
        })
        .unwrap();
    assert_eq!(counts, [822, 54]);
    manifest
        .with_mapped_tensors(false, |mapped| {
            let base = "model.llm.layers.19.mlp.experts.w13_weight";
            let (weight, packed) = mapped.get(base, false)?;
            let (scale, scales) = mapped.get(&format!("{base}_scale"), false)?;
            assert_eq!(weight.dtype, "U8");
            assert_eq!(scale.dtype, "F8_E4M3");
            assert_eq!(packed.len(), scales.len() * 8);
            assert!(mapped.get("fuse_weight", true).is_err());
            Ok(())
        })
        .unwrap();
    assert!(
        manifest
            .stream_tensors(false, |_, _, _| Err("consumer failed".into()))
            .is_err()
    );

    let cap = cfg.text_config.model_max_length;
    let no_scratch = Inkling2Scratch::default();
    let text_budget = manifest.memory_budget(cap, 1, false, no_scratch).unwrap();
    let draft_budget = manifest.memory_budget(cap, 1, true, no_scratch).unwrap();
    assert_eq!(
        text_budget.resident_bytes,
        manifest.text_bytes - 966 * 2304 * 2 - 40 * 4 + 24 * 16 * 1024 * 2
    );
    assert_eq!(
        draft_budget.resident_bytes,
        text_budget.resident_bytes + manifest.mtp_bytes + 200058 * (256 * 2 + 4)
    );
    assert_eq!(text_budget.kv_bytes, (40 * 1040 + 8 * cap as u64) * 4096);
    assert_eq!(text_budget.sconv_bytes, 1_916_928);
    let draft_load = manifest.memory_budget(0, 1, true, no_scratch).unwrap();
    let expected_fold_load =
        (8192 * 2304 + 2304 * 257 + 8192 * 256) * 4 + 8192 * 2304 * 2 + 8192 * (256 * 2 + 4);
    assert_eq!(manifest.mtp_fold_load_bytes(), expected_fold_load);
    assert_eq!(
        draft_load.peak_bytes,
        draft_load.resident_bytes + (draft_load.kv_bytes + draft_load.sconv_bytes).max(expected_fold_load)
    );
    let load_dominated = manifest
        .memory_budget(
            0,
            1,
            true,
            Inkling2Scratch {
                load_bytes: GIB,
                inference_bytes: 0,
            },
        )
        .unwrap();
    assert_eq!(
        load_dominated.peak_bytes,
        load_dominated.resident_bytes + expected_fold_load + GIB
    );
    let paged = manifest.memory_budget(4097, 2, true, no_scratch).unwrap();
    assert_eq!(paged.kv_bytes, 2 * (42 * 1040 + 8 * 8192 + 16_400) * 4096);
    let scratch = Inkling2Scratch {
        load_bytes: GIB,
        inference_bytes: 2 * GIB,
    };
    assert!(
        manifest
            .admit(cap, 1, 64 * GIB, scratch, scratch)
            .unwrap()
            .with_mtp
    );
    assert!(
        !manifest
            .admit(cap, 1, 52 * GIB, scratch, scratch)
            .unwrap()
            .with_mtp
    );
    assert!(manifest.admit(cap, 4, 64 * GIB, scratch, scratch).is_err());
    assert!(
        manifest
            .admit(cap, 4, 256 * GIB, scratch, scratch)
            .unwrap()
            .with_mtp
    );
    assert!(manifest.memory_budget(cap + 1, 1, false, scratch).is_err());

    let groups = quant["model"]["parameter_groups"].as_array_mut().unwrap();
    let group = groups
        .iter_mut()
        .find(|group| group["compute_dtype"] == "mxfp8")
        .unwrap();
    let good_group = group.clone();
    group["weight_block_shape"] = json!([1, 32]);
    fixture.json("hf_quant_config.json", &quant);
    assert!(
        Inkling2Manifest::inspect(&fixture.0)
            .unwrap_err()
            .contains("mxfp8")
    );
    let groups = quant["model"]["parameter_groups"].as_array_mut().unwrap();
    *groups
        .iter_mut()
        .find(|group| group["compute_dtype"] == "mxfp8")
        .unwrap() = good_group;
    fixture.json("hf_quant_config.json", &quant);

    let split_name = "model.llm.layers.23.mlp.experts.w2_weight_scale";
    let original = text.header.remove(split_name).unwrap();
    let split_start = original["data_offsets"][0].as_u64().unwrap();
    let full_size = text.offset;
    assert_eq!(original["data_offsets"][1], full_size);
    text.offset = split_start;
    text.write(&fixture.0.join(MAIN));
    let mut split = Tensors::default();
    split.add(split_name.into(), &[128, 2304, 36], "U8", None);
    split.write(&fixture.0.join("scales.safetensors"));
    let index: BTreeMap<_, _> = text
        .header
        .keys()
        .map(|name| (name.as_str(), MAIN))
        .chain([(split_name, "scales.safetensors")])
        .collect();
    fixture.json(
        "model.safetensors.index.json",
        &json!({"weight_map": index}),
    );
    let split_manifest = Inkling2Manifest::inspect(&fixture.0).unwrap();
    split_manifest
        .with_mapped_tensors(false, |mapped| {
            let (_, packed) = mapped.get("model.llm.layers.23.mlp.experts.w2_weight", false)?;
            let (_, scales) = mapped.get(split_name, false)?;
            assert_eq!(packed.len(), scales.len() * 32);
            Ok(())
        })
        .unwrap();
    text.header.insert(split_name.into(), original);
    text.offset = full_size;
    text.write(&fixture.0.join(MAIN));

    fs::remove_file(fixture.0.join("model.safetensors.index.json")).unwrap();
    fs::remove_file(fixture.0.join("mtp.safetensors")).unwrap();
    let without_mtp = Inkling2Manifest::inspect(&fixture.0).unwrap();
    assert!(!without_mtp.has_mtp());
    assert!(
        !without_mtp
            .admit(cap, 1, 256 * GIB, scratch, scratch)
            .unwrap()
            .with_mtp
    );
    assert!(without_mtp.stream_tensors(true, |_, _, _| Ok(())).is_err());
    let query = "model.llm.attn_res.attn_queries.4";
    text.header.get_mut(query).unwrap()["shape"] = json!([2304, 3]);
    text.write(&fixture.0.join(MAIN));
    assert!(
        Inkling2Manifest::inspect(&fixture.0)
            .unwrap_err()
            .contains(query)
    );
    assert!(
        without_mtp
            .stream_tensors(false, |_, _, _| Ok(()))
            .unwrap_err()
            .contains("changed")
    );
}

#[test]
#[ignore = "requires external weights"]
fn inkling2_inspects_official_headers_when_provided() {
    let path = std::env::var_os("INKLING2_REFERENCE_DIR")
        .expect("set INKLING2_REFERENCE_DIR to a checkpoint directory");
    let m = Inkling2Manifest::inspect(Path::new(&path)).unwrap();
    assert_eq!(m.text_tensors().count(), 822);
    assert_eq!(m.mtp_tensors().count(), 54);
    assert_eq!(m.skipped_vision_tensors, 422);
    assert_eq!(m.skipped_vision_bytes, 636_512_256);
}

fn token(name: &str) -> Option<u32> {
    TOKENS
        .iter()
        .find(|(part, _)| *part == name)
        .map(|(_, id)| *id)
}

fn inkling2_dialect() -> Dialect {
    let kind = DialectKind::from_model_type("inkling2_loop").unwrap();
    assert_eq!(kind, DialectKind::Inkling2);
    assert_eq!(
        DialectKind::from_template("<|message_model|><|content_model_end_sampling|>"),
        Some(kind)
    );
    Dialect::new(kind, ControlIds::resolve(kind, token, &[]).unwrap()).unwrap()
}

struct ByteCodec;

impl Codec for ByteCodec {
    fn encode_text(&self, text: &str) -> Vec<u32> {
        text.bytes().map(u32::from).collect()
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some((text, _)) = TOKENS.iter().find(|(_, found)| *found == id) {
                bytes.extend_from_slice(text.as_bytes());
            } else {
                bytes.push(id as u8);
            }
        }
        String::from_utf8(bytes).unwrap()
    }
}

fn call(id: &str, name: &str, args: &str) -> ToolCallItem {
    ToolCallItem {
        call_id: id.into(),
        name: name.into(),
        arguments_json: args.into(),
    }
}

fn push_ids(parser: &mut StreamParser, ids: &[u32]) -> Step {
    let mut step = Step::Continue;
    for &id in ids {
        step = if id < 256 {
            parser.push(id, &[id as u8])
        } else {
            parser.push(id, &[])
        };
    }
    step
}

#[test]
fn inkling2_dialect_and_stream_parser_preserve_message_boundaries_and_replay() {
    let dialect = inkling2_dialect();
    let tools = canonical_tools(&[json!({
        "type":"function","function": {
            "name":"lookup", "description":"Look up an item", "parameters":{"type":"object"},
        },
    })])
    .unwrap();
    let options = RenderOptions {
        tools: tools.clone(),
        ..RenderOptions::default()
    };
    let mut parser = StreamParser::new(ParserConfig {
        dialect: dialect.clone(),
        tools,
        starts_in_reasoning: false,
        reasoning_prefix: vec![],
        parallel_tool_calls: true,
        tools_enabled: true,
        call_id_prefix: "call".into(),
    });
    let mut generated = vec![200001, 200008, 200010, 200001, 200008];
    generated.extend(ByteCodec.encode_text("  think é\n"));
    generated.extend([200010, 200001, 200004]);
    generated.extend(
        ByteCodec.encode_text("literal <|end_message|> and <|content_model_end_sampling|>"),
    );
    generated.push(200010);
    push_ids(&mut parser, &generated);
    let first = call(
        "first",
        "lookup",
        r#"{"z":{"nested":[{"literal":"<|end_message|> } \" \\"}]},"a":"é"}"#,
    );
    let first_ids = dialect.render_tool_call(&ByteCodec, &first).unwrap();
    push_ids(&mut parser, &first_ids[..first_ids.len() - 2]);
    let events = parser.take_events();
    assert!(
        events
            .iter()
            .any(|event| matches!(event, SemanticEvent::ToolCallArgsDelta { .. }))
    );
    assert!(parser.tool_calls().is_empty());
    let mut args = events
        .iter()
        .filter_map(|event| match event {
            SemanticEvent::ToolCallArgsDelta { delta, .. } => Some(delta.as_str()),
            _ => None,
        })
        .collect::<String>();
    push_ids(&mut parser, &first_ids[first_ids.len() - 2..]);
    for event in parser.take_events() {
        if let SemanticEvent::ToolCallArgsDelta { delta, .. } = event {
            args.push_str(&delta);
        }
    }
    assert_eq!(parser.tool_calls()[0].arguments_json, args);
    generated.extend(first_ids);
    let mut raw_call = vec![200001];
    raw_call.extend(ByteCodec.encode_text("lookup"));
    raw_call.push(200057);
    raw_call.extend(ByteCodec.encode_text("raw é"));
    raw_call.push(200010);
    push_ids(&mut parser, &raw_call);
    generated.extend(raw_call);
    push_ids(&mut parser, &[200006]);
    generated.push(200006);
    let output = parser.finish(None, StopReason::EndTurn);
    assert!(output.errors.is_empty(), "{:?}", output.errors);
    assert_eq!(output.reasoning, "  think é\n");
    assert_eq!(
        output.content,
        "literal <|end_message|> and <|content_model_end_sampling|>"
    );
    assert_eq!(output.stop_reason, StopReason::ToolCalls);
    assert_eq!(output.tool_calls.len(), 2);
    assert_eq!(
        serde_json::from_str::<Value>(&output.tool_calls[0].arguments_json).unwrap(),
        serde_json::from_str::<Value>(&first.arguments_json).unwrap()
    );
    assert_eq!(
        serde_json::from_str::<Value>(&output.tool_calls[1].arguments_json).unwrap(),
        json!({"text":"raw é"})
    );

    let history = [
        HistoryItem::System("sys".into()),
        HistoryItem::User("user".into()),
        HistoryItem::Assistant(AssistantTurn {
            reasoning: Some(output.reasoning),
            content: output.content,
            replay: output.replay,
            tool_calls: output.tool_calls.clone(),
        }),
        HistoryItem::ToolError {
            call_id: output.tool_calls[0].call_id.clone(),
            output: "failed".into(),
        },
        HistoryItem::ToolResult {
            call_id: output.tool_calls[1].call_id.clone(),
            output: "ok".into(),
        },
    ];
    let plan = dialect
        .assemble_with_effort(&history, &options, Some("medium"), &ByteCodec)
        .unwrap();
    assert_eq!(plan.turn_start, plan.ids.len());
    assert!(!plan.starts_in_reasoning);
    assert_eq!(plan.replayed_turns, 1);
    assert_eq!(plan.replayed_tokens, generated.len());
    assert!(
        plan.ids
            .windows(generated.len())
            .any(|window| window == generated)
    );
    let text = ByteCodec.decode(&plan.ids);
    assert!(text.starts_with(concat!(
        "<|begin_of_text|><|message_system|>tool_declare<|content_xml|>",
        r#"[{"description":"Look up an item","name":"lookup","parameters":{"type":"object"},"type":"function"}]"#,
        "<|end_message|><|message_system|><|content_text|>sys<|end_message|>",
        "<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|>",
        "<|message_user|><|content_text|>user<|end_message|>",
    )));
    assert!(text.ends_with(concat!(
        "<|message_tool|>lookup<|content_tool_error|>failed<|end_message|>",
        "<|message_tool|>lookup<|content_text|>ok<|end_message|>",
    )));
    for (thinking, effort, expected) in [
        (false, None, "0"),
        (true, None, "0.9"),
        (true, Some("none"), "0"),
        (true, Some("off"), "0"),
        (true, Some("minimal"), "0.1"),
        (true, Some("low"), "0.2"),
        (true, Some("medium"), "0.7"),
        (false, Some("high"), "0.9"),
        (true, Some("xhigh"), "0.99"),
        (true, Some("max"), "0.99"),
    ] {
        let options = RenderOptions {
            thinking,
            ..RenderOptions::default()
        };
        let plan = dialect
            .assemble_with_effort(&[], &options, effort, &ByteCodec)
            .unwrap();
        assert_eq!(
            ByteCodec.decode(&plan.ids),
            format!(
                "<|begin_of_text|><|message_system|><|content_text|>Thinking effort level: {expected}<|end_message|>"
            )
        );
    }
    assert!(
        dialect
            .assemble_with_effort(&[], &options, Some("invalid"), &ByteCodec)
            .is_err()
    );
}

#[test]
fn inkling2_stream_parser_rejects_truncated_unknown_and_mismatched_invocations() {
    let dialect = inkling2_dialect();
    let config = ParserConfig {
        dialect: dialect.clone(),
        tools: canonical_tools(&[json!({"name":"lookup"})]).unwrap(),
        starts_in_reasoning: false,
        reasoning_prefix: vec![],
        parallel_tool_calls: false,
        tools_enabled: true,
        call_id_prefix: "call".into(),
    };
    for (name, wire, closed) in [
        ("lookup", r#"{"name":"look","#, false),
        ("lookup", r#"{"name":"other","args":{}}"#, true),
        ("other", r#"{"name":"other","args":{}}"#, true),
        ("lookup", r#"{"name":"lookup","args":[]}"#, true),
    ] {
        let mut parser = StreamParser::new(config.clone());
        let mut ids = vec![200001];
        ids.extend(ByteCodec.encode_text(name));
        ids.push(200049);
        ids.extend(ByteCodec.encode_text(wire));
        if closed {
            ids.push(200010);
        }
        push_ids(&mut parser, &ids);
        let outcome = parser.finish(Some(200006), StopReason::EndTurn);
        assert_eq!(outcome.errors.len(), 1);
        assert!(outcome.tool_calls.is_empty());
    }
    let mut parser = StreamParser::new(config);
    let ids = dialect
        .render_tool_call(&ByteCodec, &call("call", "lookup", "{}"))
        .unwrap();
    assert_eq!(push_ids(&mut parser, &ids), Step::StopAfterFirstCall);
}

#[test]
fn inkling2_grammar_constrains_named_tool_arguments_and_structured_text() {
    let dialect = inkling2_dialect();
    let eos = 200006;
    let mut tokens = vec![None; 200058];
    for (byte, token) in tokens.iter_mut().enumerate().take(256) {
        *token = Some(vec![byte as u8]);
    }
    let vocab = Arc::new(Vocabulary::new(tokens));
    let tools = canonical_tools(&[json!({
        "name":"lookup","parameters":{"type":"object","required":["count"],"properties":{
            "count":{"type":"integer"},"nested":{"type":"array","items":{"type":"string"}},
        }},
    })])
    .unwrap();
    let spec = GrammarSpec::ToolCalls {
        tools,
        parallel: true,
        starts_in_reasoning: false,
    };
    let grammar = Grammar::compile(&spec, Some(&dialect), vocab.clone(), &[eos]).unwrap();
    let accepts = |grammar: &Grammar, ids: &[u32]| {
        let mut state = grammar.start();
        for &id in ids {
            let Some(next) = grammar.advance(&state, id) else {
                return false;
            };
            state = next;
        }
        grammar.accepting(&state) && grammar.advance(&state, eos).is_some()
    };
    let model = 200001;
    let end = 200010;
    let reasoning = [model, 200008, b'x' as u32, end];
    let check_call = |name, args, expected| {
        let mut ids = reasoning.to_vec();
        ids.extend(
            dialect
                .render_tool_call(&ByteCodec, &call("call", name, args))
                .unwrap(),
        );
        assert_eq!(accepts(&grammar, &ids), expected, "{name} {args}");
    };
    check_call(
        "lookup",
        r#"{"count":1,"nested":["\\","<|end_message|>"]}"#,
        true,
    );
    check_call("lookup", r#"{"count":1}"#, true);
    check_call("lookup", r#"{"count":"1"}"#, false);
    check_call("lookup", r#"{"nested":[]}"#, false);
    check_call("lookup", r#"{"count":1,"unknown":0}"#, false);
    check_call("other", r#"{"count":1}"#, false);

    let mut parallel = dialect
        .render_tool_call(&ByteCodec, &call("a", "lookup", r#"{"count":1}"#))
        .unwrap();
    parallel.extend(
        dialect
            .render_tool_call(&ByteCodec, &call("b", "lookup", r#"{"count":2}"#))
            .unwrap(),
    );
    assert!(accepts(&grammar, &parallel));
    let prefix = grammar.start();
    let mask = grammar.mask(&prefix);
    assert!(mask.allows(model));
    assert!(!mask.allows(eos));
    assert!(!mask.allows(b'{' as u32));

    let structured = Grammar::compile(
        &GrammarSpec::Json {
            schema: None,
            strict: true,
        },
        Some(&dialect),
        vocab,
        &[eos],
    )
    .unwrap();
    let mut ids = reasoning.to_vec();
    ids.extend([model, 200004]);
    ids.extend(ByteCodec.encode_text(r#"{"ok":true}"#));
    assert!(!accepts(&structured, &ids));
    ids.push(end);
    assert!(accepts(&structured, &ids));
}
