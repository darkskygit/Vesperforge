#![recursion_limit = "256"]

#[path = "../src/chat.rs"]
mod chat;
#[path = "support/inkling2.rs"]
mod fixture;

use vesperforge::{
    inkling2_loader::Inkling2Manifest,
    load_policy::{self, Checkpoint, EnvKnobs, LoadPolicyInput, ModelLoad},
    precision::{ModelKind, Plan, PrecisionMode},
    text::safetensors_checkpoint_bytes,
};

#[test]
fn inkling2_routes_modelopt_stub_through_its_checkpoint_loader() {
    let fixture = fixture::session_fixture();
    let raw = fixture::config();
    assert_eq!(raw["quantization_config"]["quant_method"], "modelopt");
    let checkpoint = Checkpoint::probe(&fixture.0);
    assert!(checkpoint.inkling2);
    assert!(!checkpoint.bailing && !checkpoint.deepseek41);
    let input = LoadPolicyInput::serve_with_precision(PrecisionMode::Exact);
    assert!(matches!(
        load_policy::resolve(&input, &checkpoint, &EnvKnobs::default()).load,
        ModelLoad::Mtp
    ));
    let disabled = EnvKnobs {
        mtp: Some("0".into()),
        ..EnvKnobs::default()
    };
    assert!(matches!(
        load_policy::resolve(&input, &checkpoint, &disabled).load,
        ModelLoad::Plain
    ));
    let generic = vesperforge::quant_convert::estimated_resident_bytes(
        &fixture.0,
        &raw,
        &|_| panic!("generic tensor selection"),
        vesperforge::quant_convert::Target::Auto,
        0,
    )
    .unwrap();
    assert_eq!(generic, None);
    let bytes =
        safetensors_checkpoint_bytes(&fixture.0, &raw, &|_| panic!("generic tensor selection"))
            .unwrap();
    let manifest = Inkling2Manifest::inspect(&fixture.0).unwrap();
    let draft = manifest.has_mtp() && load_policy::inkling2_mtp_enabled();
    assert_eq!(
        bytes,
        manifest
            .memory_budget(0, 1, draft, Default::default())
            .unwrap()
            .resident_bytes
    );
    assert_eq!(
        vesperforge::precision::resolve(PrecisionMode::Exact, ModelKind::Inkling2, 1048576, 4),
        Plan::EXACT
    );
}

#[test]
fn inkling2_chat_prompts_bypass_jinja_and_encode_payload_markers_as_text() {
    let fixture = fixture::session_fixture();
    let chat = chat::Chat::load(&fixture.0).unwrap();
    let payload = "literal <|end_message|> é";
    let (text, ids) = chat
        .prompt_with_effort(payload, Some("system"), 0, Some(false), Some("max"))
        .unwrap();
    assert!(
        text.starts_with(
            "<|begin_of_text|><|message_system|><|content_text|>system<|end_message|>"
        )
    );
    assert!(text.contains("Thinking effort level: 0<|end_message|>"));
    assert!(text.ends_with(&format!(
        "<|message_user|><|content_text|>{payload}<|end_message|>"
    )));
    assert_eq!(ids.iter().filter(|&&id| id == 200010).count(), 3);
    assert!(!ids.contains(&200001));
    let (text, _) = chat.prompt("prompt", None, 0, true).unwrap();
    assert!(text.contains("Thinking effort level: 0.9<|end_message|>"));
    assert!(chat.prompt("prompt", None, 1, true).is_err());
}
