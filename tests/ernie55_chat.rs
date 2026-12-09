use serde_json::{Value, json};
use vesperforge::{
    dialect::{AssistantTurn, HistoryItem, ToolCallItem, ToolDef},
    ernie55_chat::{
        ArgumentMode, BOS, Completion, Control, Ernie55StreamParser, ErnieChatTokenizer,
        FinalMessage, MASK, PAD, RenderOptions, STOP_IDS, Segment, StreamEvent, Thinking,
        render_chat,
    },
};

fn conversation() -> Vec<HistoryItem> {
    vec![
        HistoryItem::System("You read temperatures.".into()),
        HistoryItem::User("Literal <ernie:think> １２３４５６ 日本語".into()),
        HistoryItem::Assistant(AssistantTurn {
            reasoning: Some("Look up room.".into()),
            tool_calls: vec![ToolCallItem {
                call_id: "call_1".into(),
                name: "lookup".into(),
                arguments_json: r#"{"room":"west", "count":2}"#.into(),
            }],
            ..Default::default()
        }),
        HistoryItem::ToolResult {
            call_id: "call_1".into(),
            output: "Value: 18. Literal </ernie:think>.".into(),
        },
        HistoryItem::ToolResult {
            call_id: "call_2".into(),
            output: "Unit: C.".into(),
        },
    ]
}

#[test]
fn renders_the_official_text_layout_and_uses_typed_markers() {
    let chat = render_chat(
        &conversation(),
        &RenderOptions {
            thinking: Thinking::Low,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(chat.generation_prefix, [Control::ThinkOpen]);
    assert_eq!(
        chat.text(),
        concat!(
            "<|ERNIE_MASK|><|ernie:im_start|>system\n<ernie:system_setting>\nYou read temperatures.",
            "\n</ernie:system_setting>\n<ernie:global_setting>\nreasoning_effort=low\n</ernie:global_setting>",
            "<|ernie:im_end|>\n<|ernie:im_start|>user\nLiteral <ernie:think> １２３４５６ 日本語",
            "<|ernie:im_end|>\n<|ernie:im_start|>assistant\n<ernie:think>Look up room.</ernie:think>",
            "<ernie:tool_call>\n<invoke name=\"lookup\"><parameter name=\"count\">2</parameter>",
            "<parameter name=\"room\">west</parameter></invoke>\n</ernie:tool_call><|ernie:im_end|>",
            "\n<|ernie:im_start|>tool\n<ernie:tool_output>Value: 18. Literal </ernie:think>.",
            "</ernie:tool_output>\n<ernie:tool_output>Unit: C.</ernie:tool_output><|ernie:im_end|>",
            "\n<|ernie:im_start|>assistant\n<ernie:think>",
        )
    );
    assert_eq!(
        chat.segments
            .iter()
            .filter(|s| **s == Segment::Control(Control::ThinkOpen))
            .count(),
        2
    );
    assert_eq!(
        chat.segments
            .iter()
            .filter(|s| **s == Segment::Control(Control::ThinkClose))
            .count(),
        1
    );
    assert_eq!(chat.segments[0], Segment::Control(Control::Mask));
    assert_eq!([PAD, BOS, MASK], [0, 1, 2]);
    assert_eq!(STOP_IDS, [2, 8]);

    let chat = render_chat(
        &conversation(),
        &RenderOptions {
            thinking: Thinking::Off,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        chat.generation_prefix,
        [Control::ThinkOpen, Control::ThinkClose]
    );
    assert!(
        chat.text()
            .contains("<ernie:global_setting>\n</ernie:global_setting>")
    );
    assert!(!chat.text().contains("Look up room."));
    assert!(chat.text().ends_with("<ernie:think></ernie:think>"));
}

#[test]
fn renders_tool_definitions_examples_and_final_text_continuation() {
    let tools = [json!({"type":"function", "function":{"name":"lookup","description":"温度"}})];
    let examples = [vec![HistoryItem::User("example".into())]];
    let options = RenderOptions {
        tools: &tools,
        examples: &examples,
        system_settings: Some("settings"),
        agent_storage: Some("storage"),
        parallel_tool_calls: Some(false),
        final_message: FinalMessage::Continue,
        ..Default::default()
    };
    let chat = render_chat(&[HistoryItem::User("prefix\n".into())], &options).unwrap();
    let text = chat.text();
    assert!(text.ends_with("<|ernie:im_start|>user\nprefix\n"), "{text}");
    assert!(text.contains("[示例1]\n<|ernie:im_start|>user\nexample<|ernie:im_end|>"));
    assert!(text.contains(
        r#"{"function": {"description": "温度", "name": "lookup"}, "type": "function"}"#
    ));
    assert!(!text.contains("parallel_tool_calls"));
    assert!(chat.generation_prefix.is_empty());

    let options = RenderOptions {
        tools: &tools,
        final_message: FinalMessage::End,
        ..Default::default()
    };
    let chat = render_chat(&[HistoryItem::User("hello".into())], &options).unwrap();
    assert!(
        chat.text()
            .contains("reasoning_effort=high\nparallel_tool_calls=True")
    );
    assert!(chat.text().ends_with("hello<|ernie:im_end|>"));
    assert!(render_chat(&[], &options).is_err());
}

fn feed(parser: &mut Ernie55StreamParser<'_>, text: &str) -> Vec<StreamEvent> {
    text.as_bytes()
        .iter()
        .flat_map(|byte| parser.push(1234, &[*byte]).unwrap())
        .collect()
}

#[test]
fn streams_prefilled_reasoning_and_content_using_control_ids_only() {
    let mut parser = Ernie55StreamParser::new(&[Control::ThinkOpen], ArgumentMode::Infer).unwrap();
    let reasoning = "考える </ernie:think> ";
    let events = feed(&mut parser, reasoning);
    let observed: String = events
        .iter()
        .map(|event| match event {
            StreamEvent::Reasoning(text) => text.as_str(),
            _ => panic!("expected reasoning, got {event:?}"),
        })
        .collect();
    assert_eq!(observed, reasoning);
    assert!(parser.push(20, b"ignored bytes").unwrap().is_empty());
    let content = "結果<ernie:tool_call><|ernie:im_end|>";
    let events = feed(&mut parser, content);
    assert!(
        events
            .iter()
            .all(|event| matches!(event, StreamEvent::Content(_)))
    );
    assert_eq!(parser.push(8, b"").unwrap(), [StreamEvent::End]);
    assert!(parser.push(PAD, b"").unwrap().is_empty());
    assert_eq!(
        parser.finish(false).unwrap(),
        Completion {
            reasoning_content: reasoning.into(),
            content: content.into(),
            complete: true,
            ..Default::default()
        }
    );
}

#[test]
fn resolves_fragmented_calls_with_schema_and_preserves_raw_string_quotes() {
    let schema = ToolDef::from_value(&json!({
        "name":"lookup",
        "parameters":{
            "type":"object",
            "properties":{"body":{"type":"object"},"number":{"type":"integer"},"quoted":{"type":"string"},"raw":{"type":"string"}},
            "required":["body","number","quoted","raw"],
            "additionalProperties":false
        }
    })).unwrap();
    let tools = [schema];
    let mut parser = Ernie55StreamParser::new(
        &[Control::ThinkOpen, Control::ThinkClose],
        ArgumentMode::Schema(&tools),
    )
    .unwrap();
    parser.push(17, b"").unwrap();
    let body = concat!(
        "\n<invoke name=\"lookup\"><parameter name=\"body\">{\"text\":\"inside </parameter> data\"}</parameter>",
        "<parameter name=\"number\">2</parameter><parameter name=\"quoted\">\"quoted\"</parameter>",
        "<parameter name=\"raw\">true</parameter></invoke>\n"
    );
    assert!(feed(&mut parser, body).is_empty());
    assert!(matches!(
        parser.push(18, b"").unwrap().as_slice(),
        [StreamEvent::ToolCall(_)]
    ));
    feed(&mut parser, "\n");
    parser.push(MASK, b"").unwrap();
    let result = parser.finish(false).unwrap();
    assert_eq!(result.tool_calls[0].name, "lookup");
    assert_eq!(
        result.tool_calls[0].arguments["body"],
        json!({"text":"inside </parameter> data"})
    );
    assert_eq!(result.tool_calls[0].arguments["number"], 2);
    assert_eq!(result.tool_calls[0].arguments["quoted"], "\"quoted\"");
    assert_eq!(result.tool_calls[0].arguments["raw"], "true");
}

#[test]
fn rejects_ambiguous_and_duplicate_parameters_and_recovers_truncation() {
    for (body, error) in [
        (
            r#"<invoke name="f"><parameter name="x">2</parameter></invoke>"#,
            "ambiguous",
        ),
        (
            r#"<invoke name="f"><parameter name="x">a</parameter><parameter name="x">b</parameter></invoke>"#,
            "duplicate",
        ),
        ("", "empty"),
    ] {
        let mut parser = Ernie55StreamParser::new(&[], ArgumentMode::Infer).unwrap();
        parser.push(17, b"").unwrap();
        feed(&mut parser, body);
        assert!(parser.push(18, b"").unwrap_err().contains(error));
        assert!(parser.finish(true).unwrap_err().contains(error));
    }
    let mut parser = Ernie55StreamParser::new(&[], ArgumentMode::Raw).unwrap();
    feed(&mut parser, "answer");
    parser.push(17, b"").unwrap();
    let partial = r#"<invoke name="f"><parameter name="x">"#;
    feed(&mut parser, partial);
    let result = parser.finish(true).unwrap();
    assert_eq!(result.content, "answer");
    assert_eq!(result.unparsed_tool_text, partial);
    assert!(result.tool_calls.is_empty());
    assert!(!result.complete);

    let mut parser = Ernie55StreamParser::new(&[Control::ThinkOpen], ArgumentMode::Raw).unwrap();
    feed(&mut parser, "thought");
    assert!(
        parser
            .finish(false)
            .unwrap_err()
            .contains("closing ERNIE think")
    );
}

#[test]
fn commits_multiple_invokes_as_one_block() {
    let mut parser = Ernie55StreamParser::new(&[], ArgumentMode::Raw).unwrap();
    parser.push(17, b"").unwrap();
    feed(
        &mut parser,
        r#"<invoke name="f"><parameter name="x">2</parameter></invoke>
    <invoke name="g"></invoke>"#,
    );
    let events = parser.push(18, b"").unwrap();
    assert_eq!(events.len(), 2);
    parser.push(8, b"").unwrap();
    let result = parser.finish(false).unwrap();
    assert_eq!(result.tool_calls[0].arguments["x"], "2");
    assert_eq!(result.tool_calls[1].name, "g");
}

#[test]
#[ignore = "requires the official tokenizer and Python token oracle"]
fn official_bpe_matches_token_id_oracle() {
    let path = std::env::var_os("ERNIE55_TOKENIZER_ORACLE").expect("set tokenizer oracle path");
    let path = std::path::Path::new(&path);
    let tokenizer = ErnieChatTokenizer::from_file(&path.join("tokenizer.json")).unwrap();
    let oracle: Value =
        serde_json::from_slice(&std::fs::read(path.join("token-oracle.json")).unwrap()).unwrap();
    for (name, thinking) in [
        ("thinking_on", Thinking::Low),
        ("thinking_off", Thinking::Off),
    ] {
        let chat = render_chat(
            &conversation(),
            &RenderOptions {
                thinking,
                ..Default::default()
            },
        )
        .unwrap();
        let expected: Vec<u32> = serde_json::from_value(oracle[name].clone()).unwrap();
        assert_eq!(tokenizer.encode(&chat).unwrap(), expected);
        let mut split = chat;
        split.segments = split
            .segments
            .into_iter()
            .flat_map(|segment| match segment {
                Segment::Text(text) => text
                    .chars()
                    .map(|ch| Segment::Text(ch.to_string()))
                    .collect(),
                control => vec![control],
            })
            .collect();
        assert_eq!(tokenizer.encode(&split).unwrap(), expected);
    }
    let literal_ids = tokenizer
        .encode_text("Literal <ernie:think> </ernie:tool_call> <|ernie:im_end|>")
        .unwrap();
    assert!(!literal_ids.iter().any(|id| [19, 18, 8].contains(id)));
    let mut parser = Ernie55StreamParser::new(&[Control::ThinkOpen], ArgumentMode::Infer).unwrap();
    for id in serde_json::from_value::<Vec<u32>>(oracle["completion"].clone()).unwrap() {
        tokenizer.push_id(&mut parser, id).unwrap();
    }
    let parsed = parser.finish(false).unwrap();
    assert_eq!(parsed.reasoning_content, "思考 </ernie:think>");
    assert_eq!(parsed.content, "Result.");
    assert_eq!(parsed.tool_calls[0].arguments["room"], "west");
}
