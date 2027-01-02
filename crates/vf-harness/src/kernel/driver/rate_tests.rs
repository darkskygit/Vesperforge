use std::time::Duration;

use super::LiveRateWindow;

#[tokio::test(start_paused = true)]
async fn live_rate_window_engine_prefill_and_fallback_prefix_cache_guard() {
    let mut win = LiveRateWindow::default();
    let t0 = tokio::time::Instant::now();

    // Pure prefix cache hit (completed == cached_tokens): must not emit a bogus rate.
    assert_eq!(win.record_prefill(8_000, Some(8_000), Some(12.0), t0), None);

    // Engine prefill with uncached tail tokens uses uncached / elapsed_s.
    let rate = win
        .record_prefill(12_096, Some(8_000), Some(250.0), t0 + Duration::from_millis(250))
        .expect("uncached engine prefill rate");
    assert!((rate - 16_384.0).abs() < 1.0, "got {rate}");

    // Fallback path without elapsed_ms: tiny tail chunk (<64 tokens) must not report bogus "prefill 24".
    let mut fallback = LiveRateWindow::default();
    assert_eq!(fallback.record_prefill(10_000, None, None, t0), None);
    assert_eq!(
        fallback.record_prefill(10_024, None, None, t0 + Duration::from_secs(1)),
        None,
        "delta < 64 tokens must stay None instead of reporting bogus 24 tok/s"
    );
    let fb_rate = fallback
        .record_prefill(10_256, None, None, t0 + Duration::from_secs(2))
        .expect("delta >= 64 reports rate");
    assert!(fb_rate > 100.0, "got {fb_rate}");
}

#[tokio::test(start_paused = true)]
async fn live_rate_window_mtp_decode_and_stale_decay() {
    let mut win = LiveRateWindow::default();
    let t0 = tokio::time::Instant::now();

    // MTP 4 tok/pass: 1 + 20 tokens in 250ms => 80 tok/s.
    let r1 = win
        .record_decode_engine(21, 250.0, t0 + Duration::from_millis(250))
        .expect("first engine decode rate");
    assert!((r1 - 80.0).abs() < 0.5, "got {r1}");

    // Next 250ms: +24 tokens (including tool JSON args / MTP) => 44 / 0.5s = 88 tok/s.
    let r2 = win
        .record_decode_engine(45, 500.0, t0 + Duration::from_millis(500))
        .expect("second engine decode rate");
    assert!((r2 - 88.0).abs() < 0.5, "got {r2}");

    // Still fresh at +1500ms, decays to None past 1500ms without new samples.
    assert!(win.tg_tok_s(t0 + Duration::from_millis(2_000)).is_some());
    assert_eq!(win.tg_tok_s(t0 + Duration::from_millis(2_001)), None);

    // Clearing before tool execution drops all residual rates immediately.
    win.clear();
    assert_eq!(win.tg_tok_s(t0 + Duration::from_millis(600)), None);
    assert_eq!(win.pp_tok_s(t0 + Duration::from_millis(600)), None);
}
