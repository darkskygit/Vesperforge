use super::*;

#[test]
fn prefill_stream_progress_includes_cached_tokens_elapsed_ms_and_precision() {
    let request: Create = serde_json::from_value(json!({"model": "test"})).unwrap();
    let mut projection = Projection::new(
        "resp".into(),
        &request,
        &SamplingSpec::default(),
        PrecisionReport::default(),
    );
    let frames = projection.apply_stream(StreamEvent::PrefillProgress {
        completed: 4096,
        total: 8192,
        cached_tokens: 2048,
        elapsed_ms: 125.5,
    });
    assert_eq!(
        frames,
        [json!({
            "type": "response.vf.progress",
            "stage": "prefilling",
            "completed": 4096,
            "total": 8192,
            "cached_tokens": 2048,
            "elapsed_ms": 125.5,
            "vf_precision": PrecisionReport::default().to_json(),
        })]
    );
    assert_eq!(projection.sequence, 0);
}

#[test]
fn decode_progress_throttle_emits_at_four_hz_deterministically() {
    let t0 = Instant::now();
    let mut throttle = DecodeProgressThrottle::default();
    throttle.note_started(t0);

    // Before 250ms, no event is emitted even after multiple MTP tokens.
    assert_eq!(throttle.poll(5, t0 + Duration::from_millis(100)), None);
    assert_eq!(throttle.poll(9, t0 + Duration::from_millis(249)), None);

    // At 250ms, emits generated_tokens and elapsed_ms since first token.
    let first = throttle.poll(13, t0 + Duration::from_millis(250)).unwrap();
    assert_eq!(first.0, 13);
    assert!((first.1 - 250.0).abs() < 1e-6);

    // Within the next 250ms window, throttled.
    assert_eq!(throttle.poll(17, t0 + Duration::from_millis(499)), None);

    // Without token advance, no duplicate emission even past 250ms.
    assert_eq!(throttle.poll(13, t0 + Duration::from_millis(520)), None);

    // At 500ms with new tokens (including tool call args / MTP), emits again.
    let second = throttle.poll(25, t0 + Duration::from_millis(500)).unwrap();
    assert_eq!(second.0, 25);
    assert!((second.1 - 500.0).abs() < 1e-6);

    let request: Create = serde_json::from_value(json!({"model": "test"})).unwrap();
    let mut projection = Projection::new(
        "resp".into(),
        &request,
        &SamplingSpec::default(),
        PrecisionReport::default(),
    );
    let frames = projection.apply_stream(StreamEvent::DecodeProgress {
        generated_tokens: second.0,
        elapsed_ms: second.1,
    });
    assert_eq!(
        frames,
        [json!({
            "type": "response.vf.progress",
            "stage": "decoding",
            "generated_tokens": 25,
            "elapsed_ms": 500.0,
            "vf_precision": PrecisionReport::default().to_json(),
        })]
    );
    assert_eq!(projection.sequence, 0);
}
