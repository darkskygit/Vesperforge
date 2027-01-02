#[allow(dead_code)]
#[path = "../../../tests/support/bailing.rs"]
mod support;

use serde_json::{Value, json};
use std::process::Command;
use vesperforge::{
    bailing_loader::BailingManifest,
    load_policy::BailingLoadOptions,
    precision::{ModelKind, Plan, PrecisionMode},
    text::{TextModel, TextSession},
};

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
fn air_and_flash_prefill_and_batch_decode_are_exact() {
    for flash in [false, true] {
        let fixture = support::session_fixture("width-parity", flash, false);
        let model = TextModel::load(fixture.root()).unwrap();
        assert_eq!(model.kind(), ModelKind::Bailing);
        assert!(!model.mtp_loaded());
        let mut sessions: Vec<_> = (0..4)
            .map(|i| {
                let mut plain = model.session(64).unwrap();
                let mut batch = model.session(64).unwrap();
                plain.set_precision_mode(PrecisionMode::Exact);
                batch.set_precision_mode(PrecisionMode::Exact);
                plain.set_plan(Plan::EXACT).unwrap();
                batch.set_plan(Plan::EXACT).unwrap();
                let tokens = [1, 4 + i, 7, 16 - i, 26, 9];
                let prompt = &tokens[..3 + i as usize];
                let seed = plain.prefill(prompt).unwrap();
                batch.start_text_prefill(prompt.to_vec()).unwrap();
                (plain, batch, seed.token_id)
            })
            .collect();
        let mut received = [None; 4];
        let mut rows = [0; 4];
        while received.iter().any(Option::is_none) {
            let (indexes, mut prefills): (Vec<_>, Vec<_>) = sessions
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| received[*i].is_none())
                .map(|(i, (_, batch, _))| (i, batch))
                .unzip();
            let outcomes = model.prefill_cohort(&mut prefills).unwrap();
            assert!(outcomes.iter().any(|outcome| !outcome.chunks.is_empty()));
            for (i, outcome) in indexes.into_iter().zip(outcomes) {
                received[i] = outcome.seed;
                rows[i] += outcome.chunks.iter().sum::<usize>();
            }
        }
        for (i, (_, _, seed)) in sessions.iter().enumerate() {
            assert_eq!(received[i], Some(*seed));
            assert_eq!(rows[i], 3 + i);
        }
        for step in 0..8 {
            let mut expected = Vec::new();
            let mut lanes = Vec::new();
            for (i, (plain, batch, input)) in sessions.iter_mut().enumerate() {
                let key = if step % 2 == 0 {
                    *input
                } else {
                    4 + i as u32 + step
                };
                expected.push(plain.decode(key).unwrap());
                lanes.push((batch, key));
            }
            let mut health = [vesperforge::precision::VfHealth::default(); 4];
            let actual = model
                .decode_batch_observed(&mut lanes, None, &mut health)
                .unwrap();
            for (i, (token, expected)) in actual.into_iter().zip(expected).enumerate() {
                assert_eq!(token, expected.token_id);
                let top1 = expected.logits[token as usize];
                assert_eq!(health[i].top1_logit.to_bits(), top1.to_bits());
                sessions[i].2 = token;
            }
        }
    }
}

#[test]
fn nextn_accepts_tokens_and_keeps_exact_plain_state() {
    for flash in [false, true] {
        let fixture = support::session_fixture("mtp-parity", flash, false);
        let plain_model = TextModel::load(fixture.root()).unwrap();
        let model = TextModel::load_mtp(fixture.root()).unwrap();
        assert!(model.mtp_loaded());
        assert!(model.has_recurrent_state());
        let mut peer = model.session(64).unwrap();
        let mut plain = plain_model.session(64).unwrap();
        let mut speculative = model.session(64).unwrap();
        speculative.enable_mtp().unwrap();
        let prompt: &[u32] = if flash { &[1] } else { &[1, 6, 11, 23, 4] };
        let mut input = speculative.prefill(prompt).unwrap().token_id;
        assert_eq!(input, plain.prefill(prompt).unwrap().token_id);
        assert_eq!(input, peer.prefill(prompt).unwrap().token_id);
        for i in 0..7 {
            if i == 3 {
                let expected = plain.decode_greedy(input).unwrap();
                let tokens = model
                    .decode_batch_greedy(&mut [(&mut speculative, input), (&mut peer, input)])
                    .unwrap();
                assert_eq!(tokens, [expected, expected]);
                for session in [&mut speculative, &mut peer] {
                    session.state_probe_capture(0).unwrap();
                    assert_eq!(session.state_probe_distance(0).unwrap(), 0.0);
                }
                assert_eq!(
                    TextSession::compare_state(&speculative, &peer).unwrap(),
                    0.0
                );
                input = expected;
            }
            assert!(speculative.mtp_ready());
            let draft = speculative.mtp_draft(input).unwrap();
            let draft = if i == 2 { (draft + 1) % 32 } else { draft };
            let step = speculative.mtp_verify(input, draft, 2).unwrap();
            for &token in step.committed() {
                assert_eq!(token, plain.decode_greedy(input).unwrap());
                if i < 3 {
                    assert_eq!(token, peer.decode_greedy(input).unwrap());
                }
                input = token;
            }
        }
        let stats = speculative.mtp_stats();
        assert!(
            stats.accepted > 0 && stats.accepted < stats.verify_steps,
            "{stats:?}"
        );
        let after = speculative.decode(input).unwrap();
        let expected = plain.decode(input).unwrap();
        assert_eq!(after.token_id, expected.token_id);
        assert_eq!(
            after.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expected
                .logits
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn single_nextn_lane_commits_copy_rows_like_plain_decode() {
    let fixture = support::session_fixture("copy-rows", false, false);
    let plain_model = TextModel::load(fixture.root()).unwrap();
    let model = TextModel::load_mtp(fixture.root()).unwrap();
    // The synthetic air model decodes 3 after any prompt. The second [7, 7, 7, 5, 9] lets the
    // history continue the first steps with the run of 3 that followed the first one.
    let prompt: &[u32] = &[7, 7, 7, 5, 9, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 7, 7, 7, 5, 9];
    let mut plain = plain_model.session(256).unwrap();
    let mut expected = vec![plain.prefill(prompt).unwrap().token_id];
    while expected.len() < 120 {
        let next = plain.decode_greedy(*expected.last().unwrap()).unwrap();
        expected.push(next);
    }
    for one_lane_batch in [false, true] {
        let mut session = model.session(256).unwrap();
        session.enable_mtp().unwrap();
        let mut input = session.prefill(prompt).unwrap().token_id;
        assert_eq!(input, expected[0]);
        let mut next = 1;
        let mut wide_steps = 0;
        while next + 8 < expected.len() {
            let draft = session.mtp_draft(input).unwrap();
            let step = if one_lane_batch {
                model.mtp_verify_batch(&mut [(&mut session, input, draft, 8)]).unwrap().remove(0)
            } else {
                session.mtp_verify(input, draft, 8).unwrap()
            };
            wide_steps += usize::from(step.count > 2);
            for &token in step.committed() {
                assert_eq!(token, expected[next], "one-lane batch: {one_lane_batch}");
                next += 1;
            }
            input = expected[next - 1];
        }
        let stats = session.mtp_stats();
        assert!(wide_steps > 0, "{stats:?}");
        // Copy rows commit more tokens per step but count one NextN hit at most.
        assert!(stats.accepted <= stats.verify_steps && stats.committed > 2 * stats.accepted, "{stats:?}");
    }
}

#[test]
fn batch_stream_stops_inside_literal_without_leaking_it() {
    let fixture = support::session_fixture("batch-stop", false, true);
    let requests = fixture.root().join("requests.jsonl");
    std::fs::write(
        &requests,
        format!(
            "{}\n",
            json!({
                "id": "stop", "prompt_ids": [1], "stream": true, "max_tokens": 5
            })
        ),
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
        .args([
            "--model",
            fixture.root().to_str().unwrap(),
            "--requests",
            requests.to_str().unwrap(),
            "--streams",
            "1",
            "--no-mtp",
            "--precision",
            "exact",
        ])
        .env("VESPERFORGE_MTP", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        !stdout.contains("<|role_end|>") && !stdout.contains("trailing"),
        "{stdout}"
    );
    let row = stdout
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .find(|value| value["type"] == "request")
        .unwrap();
    assert_eq!(row["status"], "completed", "{stdout}");
    assert_eq!(row["stop_reason"], "stop", "{stdout}");
    assert_eq!(row["output_tokens"], 1, "{stdout}");
    assert_eq!(row["output"]["content"], "visible", "{stdout}");
}

#[test]
fn cli_nextn_matches_both_disable_switches() {
    let fixture = support::session_fixture("cli-mtp", false, false);
    let run = |env: &str, flag: Option<&str>| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_vesperforge"));
        command.args([
            "--model",
            fixture.root().to_str().unwrap(),
            "--prompt",
            "prompt",
            "--json",
            "--max-tokens",
            "9",
            "--precision",
            "exact",
        ]);
        if let Some(flag) = flag {
            command.arg(flag);
        }
        let output = command.env("VESPERFORGE_MTP", env).output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice::<Value>(&output.stdout).unwrap()
    };
    let draft = run("1", Some("--mtp"));
    assert!(draft["mtp"]["head"]["accepted"].as_u64().unwrap() > 0);
    // Explicit --mtp overrides VESPERFORGE_MTP=0, and VESPERFORGE_MTP=1 enables NextN when unset.
    for enabled in [run("0", Some("--mtp")), run("1", None)] {
        assert!(enabled["mtp"]["head"]["accepted"].as_u64().unwrap() > 0);
        for key in ["text", "generated_tokens", "stop_reason"] {
            assert_eq!(draft[key], enabled[key]);
        }
    }
    // VESPERFORGE_MTP=0 disables NextN when unset, and explicit --no-mtp overrides VESPERFORGE_MTP=1.
    for plain in [run("0", None), run("1", Some("--no-mtp"))] {
        assert!(plain["mtp"].is_null());
        for key in ["text", "generated_tokens", "stop_reason"] {
            assert_eq!(draft[key], plain[key]);
        }
    }
}

#[test]
fn q3_draft_head_admission_controls_resident_bytes() {
    const CHILD: &str = "VESPERFORGE_TEST_BAILING_Q3_CHILD";
    const DRAFT_ENV: &str = "VESPERFORGE_BAILING_Q3_DRAFT_HEAD";
    if std::env::var_os(CHILD).is_none() {
        for mode in [None, Some("0"), Some("1")] {
            // Isolate allocator limits and environment variables from parallel tests.
            let mut child = Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", "q3_draft_head_admission_controls_resident_bytes", "--nocapture"])
                .env(CHILD, "1")
                .env("VESPERFORGE_MTP", "1")
                .env_remove(DRAFT_ENV);
            if let Some(mode) = mode {
                child.env(DRAFT_ENV, mode);
            }
            let output = child.output().unwrap();
            assert_child_passed(&output, &format!("mode {mode:?}"));
        }
        return;
    }

    let fixture = support::session_fixture("q3-admission", false, false);
    let path = fixture.root();
    let manifest = BailingManifest::inspect(path, true).unwrap();
    let trunk = manifest.resident_bytes();
    let draft = manifest.q3_draft_head_bytes().unwrap();
    let enabled = std::env::var_os(DRAFT_ENV).is_none_or(|mode| mode != "0");
    let load = |streams| {
        TextModel::load_bailing_for_context(path, streams, true, 0, None)
            .unwrap().resident_weight_bytes()
    };
    assert_eq!(load(1), trunk + if enabled { draft } else { 0 });
    assert_eq!(load(2), trunk);

    let limited = TextModel::load_bailing_for_context_with_options(
        path, 1, true, 0, None, true,
        BailingLoadOptions { allow_draft_head: true, policy_cap_bytes: Some(trunk) },
    ).unwrap();
    assert_eq!(limited.resident_weight_bytes(), trunk);
    let served = TextModel::load_bailing_for_context_admitted(path, 1, true, 0, None, false).unwrap();
    assert_eq!(served.resident_weight_bytes(), trunk);
}

#[test]
fn requested_context_above_native_enables_yarn() {
    let fixture = support::session_fixture("yarn", false, false);
    let model = TextModel::load_bailing_for_context(fixture.root(), 1, false, 4097, None).unwrap();
    assert_eq!(model.max_context(), 1_048_576);
    let mut session = model.session(4097).unwrap();
    assert_eq!(session.prefill(&[1, 3, 7]).unwrap().token_id, 3);
}

#[test]
fn prompt_cli_stops_before_publishing_a_literal_marker() {
    let fixture = support::session_fixture("prompt-stop", false, true);
    for json in [false, true] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_vesperforge"));
        cmd.args([
            "--model",
            fixture.root().to_str().unwrap(),
            "--prompt",
            "prompt",
            "--max-tokens",
            "5",
        ]);
        if json {
            cmd.arg("--json");
        }
        let output = cmd.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        if json {
            let row: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(row["text"], "visible");
            assert_eq!(row["stop_reason"], "eos");
            assert_eq!(row["generated_tokens"], 1);
        } else {
            assert_eq!(text, "visible\n");
        }
    }
}

#[test]
fn packed_affine_f16_banks_load_and_decode() {
    let fixture = support::session_fixture("affine-f16", true, false);
    let model = TextModel::load(fixture.root()).unwrap();
    let mut session = model.session(32).unwrap();
    let seed = session.prefill(&[1, 4, 7]).unwrap().token_id;
    let decoded = session.decode(seed).unwrap();
    assert!(decoded.logits.iter().all(|logit| logit.is_finite()));
}

#[test]
fn request_file_selects_yarn_before_loading() {
    let fixture = support::session_fixture("batch-yarn", false, false);
    let config_file = fixture.root().join("config.json");
    let mut config: Value = serde_json::from_slice(&std::fs::read(&config_file).unwrap()).unwrap();
    config["text_config"]["max_position_embeddings"] = json!(8);
    std::fs::write(config_file, config.to_string()).unwrap();
    let requests = fixture.root().join("requests.jsonl");
    std::fs::write(
        &requests,
        format!(
            "{}\n",
            json!({
                "id": "long", "prompt_ids": vec![1; 10], "max_tokens": 1
            })
        ),
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
        .args([
            "--model",
            fixture.root().to_str().unwrap(),
            "--requests",
            requests.to_str().unwrap(),
            "--streams",
            "1",
            "--no-mtp",
        ])
        .env_remove("VESPERFORGE_BAILING_YARN_1M")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let rows: Vec<Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let row = rows.iter().find(|row| row["type"] == "request").unwrap();
    assert_eq!(row["status"], "completed");
    assert_eq!(row["input_tokens"], 10);
}

#[test]
fn w4_nextn_batch_matches_w1_and_records_stats() {
    let fixture = support::session_fixture("mtp-batch-w4", false, false);
    let model = TextModel::load_mtp(fixture.root()).unwrap();
    let prompts: [&[u32]; 4] = [
        &[1, 6, 11],
        &[2, 7, 12, 17, 22],
        &[3, 8, 13, 18],
        &[4, 9, 14, 19, 24, 29],
    ];
    let mut batch: Vec<_> = (0..4)
        .map(|_| {
            let mut s = model.session(64).unwrap();
            s.enable_mtp().unwrap();
            s
        })
        .collect();
    let mut serial: Vec<_> = (0..4)
        .map(|_| {
            let mut s = model.session(64).unwrap();
            s.enable_mtp().unwrap();
            s
        })
        .collect();
    let mut cur = [0u32; 4];
    for i in 0..4 {
        let tb = batch[i].prefill(prompts[i]).unwrap().token_id;
        let ts = serial[i].prefill(prompts[i]).unwrap().token_id;
        assert_eq!(tb, ts);
        cur[i] = tb;
    }

    for step_idx in 0..5 {
        let drafts = {
            let [s0, s1, s2, s3] = batch.as_mut_slice() else { unreachable!() };
            model
                .mtp_draft_batch(&mut [(s0, cur[0]), (s1, cur[1]), (s2, cur[2]), (s3, cur[3])])
                .unwrap()
        };
        let mut serial_drafts = Vec::with_capacity(4);
        for i in 0..4 {
            let d = serial[i].mtp_draft(cur[i]).unwrap();
            assert_eq!(drafts[i], d, "step {step_idx} lane {i} draft mismatch vs W=1");
            serial_drafts.push(d);
        }
        // Perturb lane 2 on step 2 to exercise rejection + rollback alongside accepted lanes.
        let mut verify_drafts = drafts;
        if step_idx == 2 {
            verify_drafts[2] = (verify_drafts[2] + 1) % 32;
            serial_drafts[2] = verify_drafts[2];
        }
        let steps = {
            let [s0, s1, s2, s3] = batch.as_mut_slice() else { unreachable!() };
            model
                .mtp_verify_batch_observed(
                    &mut [
                        (s0, cur[0], verify_drafts[0], 2),
                        (s1, cur[1], verify_drafts[1], 2),
                        (s2, cur[2], verify_drafts[2], 2),
                        (s3, cur[3], verify_drafts[3], 2),
                    ],
                    None,
                )
                .unwrap()
        };
        for i in 0..4 {
            let s_step = serial[i].mtp_verify(cur[i], serial_drafts[i], 2).unwrap();
            assert_eq!(
                steps[i].committed(),
                s_step.committed(),
                "step {step_idx} lane {i} verify mismatch vs W=1"
            );
            assert_eq!(
                TextSession::compare_state(&batch[i], &serial[i]).unwrap(),
                0.0,
                "step {step_idx} lane {i} post-verify state drift"
            );
            cur[i] = *steps[i].committed().last().unwrap();
        }
    }

    for i in 0..4 {
        let bs = batch[i].mtp_stats();
        let ss = serial[i].mtp_stats();
        assert_eq!(bs.drafts, 5);
        assert_eq!(bs.verify_steps, 5);
        assert_eq!(bs.accepted, ss.accepted);
        assert_eq!(bs.committed, ss.committed);
    }
}

#[test]
fn cli_requests_streams4_nextn_matches_w1_and_omits_stale_note() {
    let fixture = support::session_fixture("mtp-cli-w4", false, false);
    let requests = fixture.root().join("w4-requests.jsonl");
    let lines = [
        serde_json::json!({"id": "r0", "prompt": "alpha one", "max_tokens": 7, "return_token_ids": true, "ignore_eos": true}),
        serde_json::json!({"id": "r1", "prompt": "beta two three", "max_tokens": 5, "return_token_ids": true, "ignore_eos": true}),
        serde_json::json!({"id": "r2", "prompt": "gamma", "max_tokens": 3, "return_token_ids": true, "ignore_eos": true}),
        serde_json::json!({"id": "r3", "prompt": "delta four five six", "max_tokens": 5, "return_token_ids": true, "ignore_eos": true}),
    ];
    std::fs::write(
        &requests,
        lines.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("\n") + "\n",
    )
    .unwrap();

    let run_cli = |extra: &[&str]| -> (std::collections::BTreeMap<String, Vec<u64>>, Value, String) {
        let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_vesperforge"));
        cmd.args([
            "--model",
            fixture.root().to_str().unwrap(),
            "--requests",
            requests.to_str().unwrap(),
        ])
        .args(extra)
        .env_remove("VESPERFORGE_MTP")
        .env_remove("VESPERFORGE_BAILING_YARN_1M");
        let output = cmd.output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(output.status.success(), "{stderr}");
        let mut tokens = std::collections::BTreeMap::new();
        let mut summary = Value::Null;
        for line in String::from_utf8(output.stdout).unwrap().lines() {
            let row: Value = serde_json::from_str(line).unwrap();
            if row.get("native_tg_active").is_some() {
                summary = row;
            } else if row["type"] == "request" {
                assert_eq!(row["status"], "completed");
                let ids: Vec<u64> = row["token_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect();
                tokens.insert(row["id"].as_str().unwrap().to_string(), ids);
            }
        }
        assert_eq!(tokens.len(), 4);
        (tokens, summary, stderr)
    };

    let (tok_w4, sum_w4, err_w4) = run_cli(&["--streams", "4"]);
    let (tok_w1, _, _) = run_cli(&["--streams", "1"]);
    let (tok_plain, _, _) = run_cli(&["--streams", "4", "--no-mtp"]);
    assert_eq!(tok_w4, tok_w1, "--streams 4 NextN must match --streams 1 token-for-token");
    assert_eq!(tok_w4, tok_plain, "--streams 4 NextN must match --no-mtp token-for-token");
    assert!(sum_w4["mtp"]["drafts"].as_u64().unwrap_or(0) > 0, "expected active NextN drafts: {sum_w4}");
    assert!(
        sum_w4["mtp"]["verify_steps"].as_u64().unwrap_or(0) > 0,
        "expected active NextN verify steps: {sum_w4}"
    );
    assert!(
        !err_w4.contains("skips multi-lane decode steps"),
        "stale multi-lane NextN note must be removed: {err_w4}"
    );
}

#[test]
fn engine_streams4_nextn_matches_w1_and_batches_draft_and_verify() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use vesperforge::{
        protocol::SamplingSpec,
        text::{CohortPrefill, CopyStep, MtpStep, TextError},
        text_engine::{
            Device, Event, Facts, LaneSpec, ModelDevice, Opened, Readout, SessionOpen, TextEngine,
        },
    };

    struct CountingDevice {
        inner: ModelDevice<'static>,
        _model: Box<TextModel>,
        draft_batch_calls: Arc<AtomicUsize>,
        verify_batch_calls: Arc<AtomicUsize>,
    }

    impl CountingDevice {
        fn new(model: TextModel) -> (Self, Arc<AtomicUsize>, Arc<AtomicUsize>) {
            let boxed = Box::new(model);
            let model_ref: &'static TextModel = unsafe { &*(boxed.as_ref() as *const TextModel) };
            let draft_batch_calls = Arc::new(AtomicUsize::new(0));
            let verify_batch_calls = Arc::new(AtomicUsize::new(0));
            (
                Self {
                    inner: ModelDevice::new(model_ref),
                    _model: boxed,
                    draft_batch_calls: Arc::clone(&draft_batch_calls),
                    verify_batch_calls: Arc::clone(&verify_batch_calls),
                },
                draft_batch_calls,
                verify_batch_calls,
            )
        }
    }

    impl Device for CountingDevice {
        fn defers_prefill(&self) -> bool {
            self.inner.defers_prefill()
        }
        fn open(&mut self, slot: usize, open: SessionOpen) -> Result<Opened, TextError> {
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
        fn set_context_limit(&mut self, slot: usize, limit: usize) -> Result<(), TextError> {
            self.inner.set_context_limit(slot, limit)
        }
        fn facts(&self, slot: usize) -> Facts {
            self.inner.facts(slot)
        }
        fn prefill(&mut self, slot: usize, readout: &Readout) -> Result<Option<u32>, TextError> {
            self.inner.prefill(slot, readout)
        }
        fn prefill_cohort(&mut self, slots: &[usize], readouts: &[Readout]) -> Vec<Result<CohortPrefill, TextError>> {
            self.inner.prefill_cohort(slots, readouts)
        }
        fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
            self.inner.decode(lanes)
        }
        fn decode_sampled(
            &mut self,
            lanes: &[(usize, u32, Readout)],
        ) -> Vec<Result<u32, TextError>> {
            self.inner.decode_sampled(lanes)
        }
        fn decode_one(
            &mut self,
            slot: usize,
            token: u32,
            readout: &Readout,
        ) -> Result<u32, TextError> {
            self.inner.decode_one(slot, token, readout)
        }
        fn batch_mtp(&self) -> bool {
            self.inner.batch_mtp()
        }
        fn mtp_draft(&mut self, slot: usize, token: u32) -> Result<u32, TextError> {
            self.inner.mtp_draft(slot, token)
        }
        fn mtp_draft_batch(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
            if lanes.len() >= 2 {
                self.draft_batch_calls.fetch_add(1, Ordering::Relaxed);
            }
            self.inner.mtp_draft_batch(lanes)
        }
        fn mtp_verify(
            &mut self,
            lanes: &[(usize, u32, u32, usize)],
        ) -> Vec<Result<MtpStep, TextError>> {
            if lanes.len() >= 2 {
                self.verify_batch_calls.fetch_add(1, Ordering::Relaxed);
            }
            self.inner.mtp_verify(lanes)
        }
        fn mtp_verify_constrained(
            &mut self,
            slot: usize,
            token: u32,
            draft: u32,
            max_rows: usize,
            constraint: &mut vesperforge::grammar::Constraint,
        ) -> Result<MtpStep, TextError> {
            self.inner.mtp_verify_constrained(slot, token, draft, max_rows, constraint)
        }
        fn dflash2_verify_constrained(
            &mut self,
            slot: usize,
            token: u32,
            max_rows: usize,
            readout: &Readout,
            constraint: &mut vesperforge::grammar::Constraint,
        ) -> Result<vesperforge::text::DFlash2Step, TextError> {
            self.inner.dflash2_verify_constrained(slot, token, max_rows, readout, constraint)
        }
        fn batch_copy(&self) -> bool {
            self.inner.batch_copy()
        }
        fn copy_step(
            &mut self,
            slot: usize,
            token: u32,
            max_rows: usize,
        ) -> Result<CopyStep, TextError> {
            self.inner.copy_step(slot, token, max_rows)
        }
        fn copy_batch(
            &mut self,
            lanes: &[(usize, u32, usize)],
        ) -> Result<Vec<vesperforge::text::DeepSeekCopyStep>, TextError> {
            self.inner.copy_batch(lanes)
        }
        fn restart_snapshot_prefill(&mut self, slot: usize) -> Result<(), TextError> {
            self.inner.restart_snapshot_prefill(slot)
        }
        fn capture(&mut self, slot: usize, ragged: bool) -> Result<Option<[u8; 32]>, TextError> {
            self.inner.capture(slot, ragged)
        }
        fn evict(&mut self) -> u64 {
            self.inner.evict()
        }
        fn now(&self) -> std::time::Duration {
            self.inner.now()
        }
    }

    let fixture = support::session_fixture("engine-mtp-w4", false, false);
    let specs: &[(&[u32], u64)] = &[
        (&[1, 6, 11, 23, 4], 7),
        (&[1, 9, 14, 5], 5),
        (&[1, 12, 7, 19, 2, 8], 3),
        (&[1, 5, 17], 5),
    ];
    let make_spec = |prompt: &[u32], limit: u64| LaneSpec {
        open: SessionOpen {
            prompt: prompt.to_vec(),
            context: Some(64),
            stop_ids: Vec::new(),
            mode: PrecisionMode::Auto,
            plan: Plan::EXACT,
            mtp: true, dflash2: false,
            snapshots: None,
            media: Vec::new(),
            qsa_paging: Default::default(),
        },
        readout: Readout {
            spec: SamplingSpec { temperature: 0.0, ..SamplingSpec::default() },
            mask: None,
        },
        limit,
    };

    // W=4 concurrent engine run.
    let (device_w4, draft_batches, verify_batches) =
        CountingDevice::new(TextModel::load_mtp(fixture.root()).unwrap());
    assert!(device_w4.batch_mtp());
    let mut engine_w4 = TextEngine::new(Box::new(device_w4));
    let mut lane_ids = Vec::new();
    for &(prompt, limit) in specs {
        lane_ids.push(engine_w4.admit(make_spec(prompt, limit)).unwrap().0);
    }
    let mut w4_tokens: std::collections::BTreeMap<_, Vec<u32>> = std::collections::BTreeMap::new();
    loop {
        let events = engine_w4.tick();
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
    assert!(draft_batches.load(Ordering::Relaxed) > 0, "expected batched mtp_draft_batch calls");
    assert!(verify_batches.load(Ordering::Relaxed) > 0, "expected batched mtp_verify calls");

    // W=1 reference engine run.
    for (idx, &(prompt, limit)) in specs.iter().enumerate() {
        let (device_w1, _, _) = CountingDevice::new(TextModel::load_mtp(fixture.root()).unwrap());
        let mut engine_w1 = TextEngine::new(Box::new(device_w1));
        let lane = engine_w1.admit(make_spec(prompt, limit)).unwrap().0;
        let mut tokens = Vec::new();
        loop {
            let events = engine_w1.tick();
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
        assert_eq!(
            w4_tokens.get(&lane_ids[idx]).map(Vec::as_slice),
            Some(tokens.as_slice()),
            "W=4 engine NextN lane {idx} must match W=1 token-for-token"
        );
    }
}

#[test]
fn context_store_snapshot_persists_and_restores_w1_and_w4_nextn_bit_exact() {
    use std::sync::Arc;
    use vesperforge::{
        protocol::SamplingSpec,
        session_cache::{CacheScope, SessionCache},
        text::SNAPSHOT_BLOCK,
        text_engine::{
            Device, Event, LaneSpec, ModelDevice, Readout, SessionOpen, Snapshots, TextEngine,
        },
    };

    let fixture = support::session_fixture("snapshot-e2e", false, false);
    // Raise max_position_embeddings so a 4096-token chunk + tail fits on 256 GiB hosts too.
    let cfg_path = fixture.root().join("config.json");
    let mut cfg_json: Value = serde_json::from_slice(&std::fs::read(&cfg_path).unwrap()).unwrap();
    cfg_json["max_position_embeddings"] = json!(8192);
    cfg_json["text_config"]["max_position_embeddings"] = json!(8192);
    std::fs::write(&cfg_path, serde_json::to_vec(&cfg_json).unwrap()).unwrap();

    let cache_dir = fixture.root().join("ctx-cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let model = TextModel::load_mtp(fixture.root()).unwrap();
    assert_eq!(model.max_context(), 8192);
    let weights = [0x42u8; 32];
    let snap_end = model.layout().prefill_boundaries(5000)[0];
    let prompt: Vec<u32> = (0..(snap_end + 64) as u32).map(|i| 1 + ((i * 13 + 5) % 27)).collect();
    let ctx_len = prompt.len() + 64;
    let boundaries = model.layout().prefill_boundaries(prompt.len());

    // 1. Export snapshot at `snap_end` tokens with NextN MTP enabled into persistent SessionCache.
    let cache = Arc::new(SessionCache::open(&cache_dir).unwrap());
    let scope = CacheScope::durable(cache.clone());
    let mut exporter = model.session(ctx_len).unwrap();
    exporter.set_precision_mode(PrecisionMode::Exact);
    exporter.set_plan(Plan::EXACT).unwrap();
    exporter.enable_mtp().unwrap();
    let domain = model.session_cache_domain(weights, &exporter);

    // Run prefill up to `snap_end` and export blocks + anchor at the held snapshot boundary.
    exporter.start_text_prefill(prompt.clone()).unwrap();
    exporter.hold_snapshot_point();
    while exporter.snapshot_boundary().map(|(at, _)| at) != Some(snap_end) {
        assert!(exporter.prefill_step_greedy().unwrap().is_none());
    }
    let tip = scope.store(&domain, &prompt, snap_end, |ends, sink| {
        exporter
            .export_snapshot(snap_end, ends, true, |record| sink(record))
            .unwrap();
        true
    });
    assert!(tip.is_some(), "expected Bailing snapshot store to succeed");

    // Reference cold prefill of the full prompt and 6 NextN decode tokens.
    let mut cold = model.session(ctx_len).unwrap();
    cold.set_precision_mode(PrecisionMode::Exact);
    cold.set_plan(Plan::EXACT).unwrap();
    cold.enable_mtp().unwrap();
    let mut cold_tok = cold.prefill(&prompt).unwrap().token_id;
    let mut cold_seq = vec![cold_tok];
    while cold_seq.len() < 7 {
        let draft = cold.mtp_draft(cold_tok).unwrap();
        let step = cold.mtp_verify(cold_tok, draft, 7 - cold_seq.len()).unwrap();
        for &tok in step.committed() {
            cold_seq.push(tok);
            cold_tok = tok;
        }
    }

    // 2. Reopen SessionCache from disk and restore into a fresh W=1 session.
    drop(scope);
    Arc::into_inner(cache).unwrap().finish().unwrap();
    let cache = Arc::new(SessionCache::open(&cache_dir).unwrap());
    let scope = CacheScope::durable(cache.clone());
    let restored = scope.find(&domain, &prompt, &boundaries).unwrap();
    assert_eq!(restored.end, snap_end);
    assert_eq!(restored.block_count(), snap_end / SNAPSHOT_BLOCK);

    let mut resumed = model.session(ctx_len).unwrap();
    resumed.set_precision_mode(PrecisionMode::Exact);
    resumed.set_plan(Plan::EXACT).unwrap();
    resumed.enable_mtp().unwrap();
    restored.start(&mut resumed, prompt.clone()).unwrap();
    let mut res_tok = loop {
        if let Some(tok) = resumed.prefill_step_greedy().unwrap() {
            break tok;
        }
    };
    let mut res_seq = vec![res_tok];
    while res_seq.len() < 7 {
        let draft = resumed.mtp_draft(res_tok).unwrap();
        let step = resumed.mtp_verify(res_tok, draft, 7 - res_seq.len()).unwrap();
        for &tok in step.committed() {
            res_seq.push(tok);
            res_tok = tok;
        }
    }
    assert_eq!(res_seq, cold_seq, "restored W=1 Bailing NextN must match cold prefill bit-for-bit");

    // 3. Restore 4 concurrent lanes via TextEngine and verify W=4 NextN parity.
    struct OwnedModelDevice {
        inner: ModelDevice<'static>,
        _model: Box<TextModel>,
    }
    impl OwnedModelDevice {
        fn new(model: TextModel) -> Self {
            let boxed = Box::new(model);
            let model_ref: &'static TextModel = unsafe { &*(boxed.as_ref() as *const TextModel) };
            Self { inner: ModelDevice::new(model_ref), _model: boxed }
        }
    }
    impl Device for OwnedModelDevice {
        fn defers_prefill(&self) -> bool { self.inner.defers_prefill() }
        fn open(&mut self, slot: usize, open: SessionOpen) -> Result<vesperforge::text_engine::Opened, vesperforge::text::TextError> { self.inner.open(slot, open) }
        fn close(&mut self, slot: usize) { self.inner.close(slot); }
        fn retire(&mut self, slot: usize) -> bool { self.inner.retire(slot) }
        fn retired_due(&self, slots: &[usize]) -> Option<&'static str> { self.inner.retired_due(slots) }
        fn release_retired(&mut self, reason: &'static str) { self.inner.release_retired(reason); }
        fn set_context_limit(&mut self, slot: usize, limit: usize) -> Result<(), vesperforge::text::TextError> { self.inner.set_context_limit(slot, limit) }
        fn facts(&self, slot: usize) -> vesperforge::text_engine::Facts { self.inner.facts(slot) }
        fn batch_mtp(&self) -> bool { self.inner.batch_mtp() }
        fn prefill(&mut self, slot: usize, readout: &Readout) -> Result<Option<u32>, vesperforge::text::TextError> { self.inner.prefill(slot, readout) }
        fn prefill_cohort(&mut self, slots: &[usize], readouts: &[Readout]) -> Vec<Result<vesperforge::text::CohortPrefill, vesperforge::text::TextError>> { self.inner.prefill_cohort(slots, readouts) }
        fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, vesperforge::text::TextError>> { self.inner.decode(lanes) }
        fn decode_one(&mut self, slot: usize, token: u32, readout: &Readout) -> Result<u32, vesperforge::text::TextError> { self.inner.decode_one(slot, token, readout) }
        fn decode_sampled(&mut self, lanes: &[(usize, u32, Readout)]) -> Vec<Result<u32, vesperforge::text::TextError>> { self.inner.decode_sampled(lanes) }
        fn mtp_draft(&mut self, slot: usize, token: u32) -> Result<u32, vesperforge::text::TextError> { self.inner.mtp_draft(slot, token) }
        fn mtp_draft_batch(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, vesperforge::text::TextError>> { self.inner.mtp_draft_batch(lanes) }
        fn mtp_verify(&mut self, lanes: &[(usize, u32, u32, usize)]) -> Vec<Result<vesperforge::text::MtpStep, vesperforge::text::TextError>> { self.inner.mtp_verify(lanes) }
        fn mtp_verify_constrained(&mut self, slot: usize, token: u32, draft: u32, max_rows: usize, constraint: &mut vesperforge::grammar::Constraint) -> Result<vesperforge::text::MtpStep, vesperforge::text::TextError> { self.inner.mtp_verify_constrained(slot, token, draft, max_rows, constraint) }
        fn dflash2_verify_constrained(&mut self, slot: usize, token: u32, max_rows: usize, readout: &Readout, constraint: &mut vesperforge::grammar::Constraint) -> Result<vesperforge::text::DFlash2Step, vesperforge::text::TextError> { self.inner.dflash2_verify_constrained(slot, token, max_rows, readout, constraint) }
        fn batch_copy(&self) -> bool { self.inner.batch_copy() }
        fn copy_step(&mut self, slot: usize, token: u32, max_rows: usize) -> Result<vesperforge::text::CopyStep, vesperforge::text::TextError> { self.inner.copy_step(slot, token, max_rows) }
        fn copy_batch(&mut self, lanes: &[(usize, u32, usize)]) -> Result<Vec<vesperforge::text::DeepSeekCopyStep>, vesperforge::text::TextError> { self.inner.copy_batch(lanes) }
        fn restart_snapshot_prefill(&mut self, slot: usize) -> Result<(), vesperforge::text::TextError> { self.inner.restart_snapshot_prefill(slot) }
        fn capture(&mut self, slot: usize, ragged: bool) -> Result<Option<[u8; 32]>, vesperforge::text::TextError> { self.inner.capture(slot, ragged) }
        fn evict(&mut self) -> u64 { self.inner.evict() }
        fn now(&self) -> std::time::Duration { self.inner.now() }
    }

    let model_w4 = TextModel::load_mtp(fixture.root()).unwrap();
    let ragged = model_w4.layout().session_cache_domain(weights, Plan::EXACT, true, true);
    let streaming = model_w4.streaming_weights();
    let mut engine = TextEngine::new(Box::new(OwnedModelDevice::new(model_w4)));
    let mut lane_ids = Vec::new();
    for _ in 0..4 {
        let found = scope.find(&domain, &prompt, &boundaries).unwrap();
        let (lane, opened) = engine
            .admit(LaneSpec {
                open: SessionOpen {
                    prompt: prompt.clone(),
                    context: Some(ctx_len),
                    stop_ids: Vec::new(),
                    mode: PrecisionMode::Exact,
                    plan: Plan::EXACT,
                    mtp: true, dflash2: false,
                    snapshots: Some(Snapshots {
                        scope: scope.clone(),
                        canonical: domain.clone(),
                        ragged: ragged.clone(),
                        plan: None,
                        restored: Some((found, false)),
                        weights: streaming.clone(),
                    }),
                    media: Vec::new(),
                    qsa_paging: Default::default(),
                },
                readout: Readout {
                    spec: SamplingSpec { temperature: 0.0, ..SamplingSpec::default() },
                    mask: None,
                },
                limit: 7,
            })
            .unwrap();
        assert_eq!(opened.cached_tokens, snap_end);
        lane_ids.push(lane);
    }
    let mut w4_tokens: std::collections::BTreeMap<_, Vec<u32>> = std::collections::BTreeMap::new();
    loop {
        let events = engine.tick();
        if events.is_empty() {
            break;
        }
        for event in events {
            match event {
                Event::Started { lane, token } => w4_tokens.entry(lane).or_default().push(token),
                Event::Tokens { lane, tokens } => w4_tokens.entry(lane).or_default().extend(tokens),
                Event::Failed { lane, error } => panic!("restored W=4 lane {lane:?} failed: {error}"),
                _ => {}
            }
        }
    }
    for (idx, lane) in lane_ids.iter().enumerate() {
        assert_eq!(
            w4_tokens.get(lane).map(Vec::as_slice),
            Some(cold_seq.as_slice()),
            "restored W=4 Bailing NextN lane {idx} must match cold prefill bit-for-bit"
        );
    }

    // 4. Verify CLI --context-cache save -> restore under PrecisionMode::Auto.
    let cli_cache = fixture.root().join("cli-ctx-cache");
    let req_path = fixture.root().join("snap-req.jsonl");
    std::fs::write(
        &req_path,
        format!(
            "{}\n",
            json!({
                "id": "snap-cli",
                "prompt_ids": prompt,
                "max_tokens": 7,
                "return_token_ids": true,
                "ignore_eos": true
            })
        ),
    )
    .unwrap();
    let run_cli = || -> Value {
        let out = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
            .args([
                "--model",
                fixture.root().to_str().unwrap(),
                "--requests",
                req_path.to_str().unwrap(),
                "--streams",
                "1",
                "--precision",
                "auto",
                "--context-cache",
                cli_cache.to_str().unwrap(),
            ])
            .env_remove("VESPERFORGE_MTP")
            .env_remove("VESPERFORGE_BAILING_YARN_1M")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "stdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .find(|v| v["type"] == "request")
            .unwrap()
    };
    let save_row = run_cli();
    let restore_row = run_cli();
    assert_eq!(save_row["cached_tokens"].as_u64(), Some(0));
    assert_eq!(restore_row["cached_tokens"].as_u64(), Some(snap_end as u64));
    assert_eq!(restore_row["token_ids"], save_row["token_ids"]);
}
