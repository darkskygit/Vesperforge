use std::{
    fs,
    io::{Seek, Write},
    path::Path,
    process::Command,
};

use serde_json::{Value, json};
use vesperforge::{
    deepseek41_loader::DeepSeek41Manifest,
    load_policy,
    precision::{ModelKind, PrecisionMode},
    protocol::{OutputContract, SamplingSpec},
    session_cache,
    text::{SnapshotRecord, TextModel, TextSession},
};

#[path = "../../../tests/support/deepseek41.rs"]
mod fixture;
use fixture::Fixture;

#[test]
fn checkpoint_streaming_batch_and_snapshot_share_one_model() {
    if let Some(root) = std::env::var_os("VF_TEST_DEEPSEEK_TRUNK") {
        let root = Path::new(&root);
        let model = TextModel::load_batch(root).unwrap();
        let mut session = model.session(1024).unwrap();
        session.start_text_prefill(prompt_tokens()).unwrap();
        assert_eq!(session.prefill_step_greedy_with_margin().unwrap(), None);
        let (seed, _) = session.prefill_step_greedy_with_margin().unwrap().unwrap();
        let logits: Vec<_> = session
            .decode(seed)
            .unwrap()
            .logits
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let repeated: Vec<u32> = (0..257).map(|i| 17 + i % 7).collect();
        let mut cohort: Vec<_> = (0..4).map(|_| model.session(1024).unwrap()).collect();
        for lane in &mut cohort {
            lane.start_text_prefill(repeated.clone()).unwrap();
        }
        let mut lanes: Vec<_> = cohort.iter_mut().collect();
        model.prefill_cohort(&mut lanes).unwrap();
        let prefills = model.prefill_cohort(&mut lanes).unwrap();
        let batch_seeds: Vec<_> = prefills.iter().map(|lane| lane.seed.unwrap()).collect();
        let mut batch: Vec<_> = cohort.iter_mut().map(|lane| (lane, 22)).collect();
        let batch_next = model.decode_batch_greedy(&mut batch).unwrap();
        let mut batch: Vec<_> = cohort.iter_mut().map(|lane| (lane, 23, 2)).collect();
        let steps = model.decode_copy_batch(&mut batch).unwrap();
        assert_eq!(
            cohort.iter().map(|lane| lane.deepseek_copy_stats().draft_tokens).sum::<u64>(),
            4
        );
        let batch_spec: Vec<_> = steps.iter().map(|step| step.committed()).collect();
        let trace = json!({
            "weights": model.resident_weight_bytes(), "seed": seed, "logits": logits,
            "batch_seeds": batch_seeds, "batch_next": batch_next, "batch_spec": batch_spec,
        });
        fs::write(
            std::env::var_os("VF_TEST_DEEPSEEK_TRACE").unwrap(),
            trace.to_string(),
        )
        .unwrap();
        return;
    }
    let (fixture, offset) = Fixture::new();
    let root = &fixture.0;
    let manifest = DeepSeek41Manifest::inspect(root, false).unwrap();
    let bytes = manifest.device_projection_bytes(false, false, 0);
    assert_eq!(manifest.adopted_files().len(), 2);
    assert_eq!(manifest.streamable_table_bytes().disk, 2 * 128 * 264);
    let cap = 18 << 30;
    let reserve = 16 << 30;
    assert_eq!(
        load_policy::deepseek41_wired_limit(&manifest, [cap, cap + reserve, 1, 0], 4),
        Some(cap - 1)
    );
    assert_eq!(
        load_policy::deepseek41_wired_limit(&manifest, [bytes, cap + reserve, 1, 0], 4),
        None
    );
    // Smaller hosts scale the wired reserve below 16 GiB while keeping headroom.
    let small_cap = 8 << 30;
    assert_eq!(
        load_policy::deepseek41_wired_limit(&manifest, [small_cap, 5 << 30, 1, 0], 4),
        Some(3 << 30)
    );
    assert_eq!(
        load_policy::deepseek41_wired_limit(&manifest, [small_cap, 2 << 30, 1, 0], 4),
        None
    );
    let cache = root.join("fingerprints");
    let source = session_cache::weights_fingerprint_in_cache(root, Some(&cache)).unwrap();
    let file = root.join("engram/1.safetensors");
    let payload = fs::read(&file).unwrap()[offset as usize] ^ 1;
    let mut target = fs::OpenOptions::new().write(true).open(&file).unwrap();
    target.seek(std::io::SeekFrom::Start(offset)).unwrap();
    target.write_all(&[payload]).unwrap();
    drop(target);
    assert_ne!(
        source,
        session_cache::weights_fingerprint_in_cache(root, Some(&cache)).unwrap()
    );

    let model = TextModel::load_batch(root).unwrap();
    assert_eq!(model.kind(), ModelKind::DeepSeek41);
    assert!(model.resident_weight_bytes() <= bytes);
    let tokens = prompt_tokens();
    let mut lanes: Vec<_> = (0..4).map(|_| model.session(1024).unwrap()).collect();
    for (i, lane) in lanes.iter_mut().enumerate() {
        lane.set_precision_mode(PrecisionMode::Auto);
        lane.start_text_prefill(tokens[..tokens.len() - i].to_vec())
            .unwrap();
    }
    let run = |lanes: &mut [_]| {
        let mut lanes: Vec<_> = lanes.iter_mut().collect();
        model.prefill_cohort(&mut lanes).unwrap()
    };
    let first = run(&mut lanes);
    assert_eq!(first[0].chunks, [256]);
    let mut blocks = Vec::new();
    let mut anchor = Vec::new();
    lanes[0]
        .export_snapshot(256, &[256], true, |record| {
            match record {
                SnapshotRecord::Block { bytes, .. } => blocks.push(bytes.to_vec()),
                SnapshotRecord::Anchor { bytes, .. } => anchor.extend_from_slice(bytes),
            }
            true
        })
        .unwrap();
    let seed = run(&mut lanes[..1])[0].seed.unwrap();
    let mut restored = model.session(1024).unwrap();
    restored
        .start_text_prefill_restored(tokens.clone(), 256, &[&blocks[0]], &anchor)
        .unwrap();
    assert_eq!(restored.prefill_step_greedy().unwrap(), Some(seed));
    let expected = restored.decode(seed).unwrap();
    let mut batch: Vec<_> = lanes.iter_mut().map(|lane| (lane, seed)).collect();
    let mut health = [vesperforge::precision::VfHealth::default(); 4];
    let next = model
        .decode_batch_observed(&mut batch, None, &mut health)
        .unwrap();
    assert_eq!(next[0], expected.token_id);
    assert_eq!(
        health[0].top1_logit.to_bits(),
        expected.logits[expected.token_id as usize].to_bits()
    );
    let turn = restored.savepoint().unwrap();
    let step = restored.savepoint().unwrap();
    let trial = restored.decode(expected.token_id).unwrap();
    restored.rollback(step).unwrap();
    assert_eq!(
        restored.decode(expected.token_id).unwrap().logits,
        trial.logits
    );
    restored.rollback(turn).unwrap();
    assert_eq!(
        restored.decode(expected.token_id).unwrap().logits,
        trial.logits
    );
}

fn prompt_tokens() -> Vec<u32> {
    (0..257).map(|i| 9 + i % 101).collect()
}

#[test]
fn profile_preserves_stock_cone_and_woa8_outputs() {
    let (fixture, _) = Fixture::new();
    let run = |variant: &str, cone: &str, woa8: &str, profile: bool| -> Value {
        let trace = fixture.0.join(variant);
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "checkpoint_streaming_batch_and_snapshot_share_one_model",
                "--nocapture",
            ])
            .env("VF_TEST_DEEPSEEK_TRUNK", &fixture.0)
            .env("VF_TEST_DEEPSEEK_TRACE", &trace)
            .env("VESPERFORGE_DSV41_CONE", cone)
            .env("VESPERFORGE_DSV41_WOA8", woa8)
            .env("VESPERFORGE_DSV41_COPY_DRAFT_K", "3")
            .env("VESPERFORGE_DSV41_COPY_BATCH", "1")
            .env("VESPERFORGE_DSV41_COPY_BATCH_NGRAM", "6")
            .env_remove("VESPERFORGE_DSV41_BATCH_ROW_BUDGET")
            .env_remove("VESPERFORGE_DSV41_PROFILE");
        if profile {
            command.env("VESPERFORGE_DSV41_PROFILE", "1");
        }
        let result = command.output().unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{}{stderr}", String::from_utf8_lossy(&result.stdout));
        let reports: Vec<Value> = stderr
            .lines()
            .filter_map(|line| line.strip_prefix("[dsv41-profile] "))
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        if profile {
            assert_eq!(reports.len(), 4, "{variant}: {reports:?}");
            assert!(reports.iter().all(|row| row["profile_mode"] == "sync_phases"));
            for (width, tokens) in [(1, 257), (4, 1028)] {
                let prefill = reports
                    .iter()
                    .find(|row| row["phase"] == "prefill" && row["max_width"] == width)
                    .unwrap();
                assert_eq!(prefill["prompt_tokens"], tokens);
                assert_eq!(prefill["chunk_count"], 2);
                assert_eq!(prefill["prefill_chunk_rows"], 256);
                assert_eq!(prefill["cone_replay_rows"], if cone == "1" { 129 * width } else { 0 });
                for key in [
                    "encoder_ms", "decoder_ms", "attn_dense_ms", "moe_router_ms", "engram_merge_ms",
                    "kv_append_ms", "swa_write_ms", "indexer_query_ms",
                ] {
                    assert!(prefill[key].as_f64().unwrap() > 0.0, "{variant}: {key}");
                }
            }
            let single = reports
                .iter()
                .find(|row| row["phase"] == "generation" && row["max_width"] == 1)
                .unwrap();
            assert_eq!(single["steps"], 1);
            assert_eq!(single["total_verify_rows"], 1);
            assert_eq!(single["committed_tokens"], 1);
            for key in ["kv_append_ms", "swa_write_ms", "indexer_query_ms"] {
                assert!(single[key].as_f64().unwrap() > 0.0, "{variant}: {key}");
            }
            let batch = reports
                .iter()
                .find(|row| row["phase"] == "generation" && row["max_width"] == 4)
                .unwrap();
            assert_eq!(batch["steps"], 2);
            assert_eq!(batch["total_verify_rows"], 12);
            assert_eq!(batch["draft_tokens"], 4);
            assert_eq!(batch["dspark_loaded"], false);
            assert!(batch["avg_unique_experts_per_layer"].as_f64().unwrap() >= 2.0);
            assert!(batch["avg_ms_per_step"]["lm_head_ms"].as_f64().unwrap() > 0.0);
        } else {
            assert!(reports.is_empty(), "{variant}: {reports:?}");
        }
        serde_json::from_slice(&fs::read(trace).unwrap()).unwrap()
    };
    let stock = run("stock", "0", "0", false);
    assert_eq!(run("profiled", "0", "0", true), stock);
    for (name, cone, woa8) in [("cone", "1", "0"), ("packed", "0", "1")] {
        let result = run(name, cone, woa8, true);
        for key in ["seed", "logits", "batch_seeds", "batch_next", "batch_spec"] {
            assert_eq!(result[key], stock[key], "{name}: {key}");
        }
        if woa8 == "1" {
            assert!(result["weights"].as_u64().unwrap() < stock["weights"].as_u64().unwrap());
        }
    }
}

#[test]
fn cli_wide_deepseek_decode_matches_single_stream_in_exact_and_auto() {
    let (fixture, _) = Fixture::new();
    let requests = fixture.0.join("wide-requests.jsonl");
    let lines: Vec<_> = (0..32).map(|lane| {
        json!({
            "id": format!("lane-{lane:02}"),
            "prompt_ids": (10 + lane..35 + lane).collect::<Vec<_>>(),
            "max_tokens": 5,
            "ignore_eos": true,
            "return_token_ids": true,
        }).to_string()
    }).collect();
    fs::write(&requests, lines.join("\n")).unwrap();
    let run = |width: usize, mode: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
            .arg("--model").arg(&fixture.0)
            .arg("--requests").arg(&requests)
            .arg("--streams").arg(width.to_string())
            .args(["--precision", mode, "--no-mtp"])
            .env_remove("VESPERFORGE_DECODE_SLICE_MAX")
            .output().unwrap();
        assert!(output.status.success(), "{width}/{mode}: {}", String::from_utf8_lossy(&output.stderr));
        let mut tokens = std::collections::BTreeMap::new();
        let mut summary = None;
        for line in String::from_utf8(output.stdout).unwrap().lines() {
            let row: Value = serde_json::from_str(line).unwrap();
            match row["type"].as_str() {
                Some("request") => {
                    assert_eq!(row["token_ids"].as_array().unwrap().len(), 5);
                    tokens.insert(row["id"].as_str().unwrap().to_owned(), row["token_ids"].clone());
                }
                Some("summary") => summary = Some(row),
                _ => {}
            }
        }
        let summary = summary.unwrap();
        assert_eq!(summary["completed"], 32);
        assert_eq!(summary["max_active_sessions"], width);
        assert!(summary["decode_ticks_by_width"][width].as_u64().unwrap() > 0);
        assert_eq!(summary["slot_admissions"].as_array().unwrap().len(), width.max(4));
        (tokens, summary)
    };
    let (expected, _) = run(1, "exact");
    assert_eq!(expected.len(), 32);
    for width in [8, 16, 32] {
        for mode in ["exact", "auto"] {
            assert_eq!(run(width, mode).0, expected, "{width}/{mode}");
        }
    }
}

#[test]
fn cli_wide_prefill_services_existing_slots_before_refills() {
    let (fixture, _) = Fixture::new();
    let requests = fixture.0.join("prefill-refills.jsonl");
    let ids: Vec<_> = (0..16).map(|lane| format!("lane-{lane:02}")).collect();

    for mixed in [false, true] {
        let lines: Vec<_> = ids.iter().enumerate().map(|(lane, id)| {
            let precision = match (mixed, lane) {
                (false, _) => "exact",
                (true, 0) => "auto",
                (true, 1) => "exact",
                (true, _) => "fast",
            };
            json!({
                "id": id, "prompt_ids": [10, 11, 12], "precision": precision,
                "max_tokens": 1, "ignore_eos": true,
            }).to_string()
        }).collect();
        fs::write(&requests, lines.join("\n")).unwrap();

        let output = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
            .arg("--model").arg(&fixture.0)
            .arg("--requests").arg(&requests)
            .args(["--streams", "8", "--precision", "exact", "--no-mtp"])
            .output().unwrap();
        assert!(output.status.success(), "mixed={mixed}: {}", String::from_utf8_lossy(&output.stderr));
        let stdout = String::from_utf8(output.stdout).unwrap();
        let completed: Vec<_> = stdout.lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .filter(|row| row["type"] == "request")
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(completed.len(), ids.len(), "mixed={mixed}");
        let first_wave: std::collections::BTreeSet<_> = completed[..8].iter().collect();
        assert_eq!(first_wave, ids[..8].iter().collect(), "mixed={mixed}");
    }
}

#[test]
fn cli_wide_multichunk_prefill_keeps_cones_and_exact_outputs() {
    let (fixture, _) = Fixture::new();
    let requests = fixture.0.join("long-requests.jsonl");
    let lines: Vec<_> = (0..8).map(|lane| {
        let prompt: Vec<_> = (0..544).map(|i| 10 + (i * 3 + lane) % 64).collect();
        json!({
            "id": format!("lane-{lane}"), "prompt_ids": prompt, "ignore_eos": true,
            "max_tokens": 3, "return_token_ids": true,
        }).to_string()
    }).collect();
    fs::write(&requests, lines.join("\n")).unwrap();

    let run = |width: usize, mode: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
            .arg("--model").arg(&fixture.0)
            .arg("--requests").arg(&requests)
            .arg("--streams").arg(width.to_string())
            .args(["--precision", mode, "--no-mtp"])
            .env("VESPERFORGE_DSV41_CONE", "1")
            .env("VESPERFORGE_DSV41_PROFILE", "1")
            .env_remove("VESPERFORGE_DECODE_SLICE_MAX")
            .output().unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(output.status.success(), "{width}/{mode}: {stderr}");
        let reports: Vec<Value> = stderr.lines()
            .filter_map(|line| line.strip_prefix("[dsv41-profile] "))
            .map(|line| serde_json::from_str(line).unwrap())
            .filter(|report: &Value| report["phase"] == "prefill")
            .collect();
        let cohort_width: u64 = if width == 8 && mode == "auto" { 4 } else { 1 };
        assert_eq!(reports.len(), 8 / cohort_width as usize, "{width}/{mode}: {reports:?}");
        for report in reports {
            assert_eq!(report["max_width"], cohort_width);
            assert_eq!(report["chunk_count"], 3);
            assert_eq!(report["prompt_tokens"], 544 * cohort_width);
            let replay = report["cone_replay_rows"].as_u64().unwrap();
            assert!(replay > 0 && replay < 544 * cohort_width, "{width}/{mode}: {report}");
        }

        let mut tokens = std::collections::BTreeMap::new();
        for line in String::from_utf8(output.stdout).unwrap().lines() {
            let row: Value = serde_json::from_str(line).unwrap();
            if row["type"] == "request" {
                assert_eq!(row["prefill_chunks"], json!([256, 256, 32]));
                tokens.insert(row["id"].as_str().unwrap().to_owned(), row["token_ids"].clone());
            }
        }
        assert_eq!(tokens.len(), 8);
        tokens
    };
    let single = run(1, "exact");
    assert_eq!(run(8, "exact"), single);
    assert_eq!(run(8, "auto"), single);
}

#[test]
fn cli_cold_restore_and_four_stream_output_match() {
    let (fixture, _) = Fixture::new();
    let root = &fixture.0;
    let run = |args: &[&str]| {
        let result = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
            .args(["--model", root.to_str().unwrap()])
            .args(args)
            .env("VESPERFORGE_DSV41_ENGRAM_CACHE_MIB", "1")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        String::from_utf8(result.stdout).unwrap()
    };
    let cache = root.join("contexts");
    let prompt = root.join("prompt.txt");
    fs::write(&prompt, " token10".repeat(270)).unwrap();
    let args = [
        "--prompt-file",
        prompt.to_str().unwrap(),
        "--context-cache",
        cache.to_str().unwrap(),
        "--precision",
        "exact",
        "--max-tokens",
        "4",
        "--json",
    ];
    let cold: Value = serde_json::from_str(&run(&args)).unwrap();
    let warm: Value = serde_json::from_str(&run(&args)).unwrap();
    assert_eq!(cold["cached_tokens"], 0);
    assert_eq!(warm["cached_tokens"], 256);
    assert_eq!(cold["text"], warm["text"]);
    let direct: Value = serde_json::from_str(&run(&[
        "--prompt",
        " token10",
        "--precision",
        "auto",
        "--max-tokens",
        "4",
        "--json",
    ]))
    .unwrap();
    assert!(direct["generated_tokens"].is_u64());

    let requests = root.join("requests.jsonl");
    let lines = (0..4)
        .map(|id| {
            json!({"id": format!("lane-{id}"), "prompt_ids": prompt_tokens(),
                                     "max_tokens": 4, "ignore_eos": true})
            .to_string()
        })
        .collect::<Vec<_>>()
        .join(
            "
",
        );
    fs::write(
        &requests,
        lines
            + "
",
    )
    .unwrap();
    let batch = |width: &str, precision: &str| {
        let stdout = run(&[
            "--requests",
            requests.to_str().unwrap(),
            "--streams",
            width,
            "--precision",
            precision,
            "--stream",
        ]);
        let mut rows: Vec<_> = stdout
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .filter(|row| row["type"] == "request")
            .map(|row| {
                assert_eq!(row["status"], "completed");
                (
                    row["id"].as_str().unwrap().to_owned(),
                    row["output"].clone(),
                )
            })
            .collect();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(rows.len(), 4);
        rows
    };
    for precision in ["exact", "auto"] {
        assert_eq!(batch("1", precision), batch("4", precision), "{precision}");
    }
}


#[test]
fn exact_cohort_advances_one_lane_at_a_time() {
    let (fixture, _) = Fixture::new();
    let model = TextModel::load_batch(&fixture.0).unwrap();
    let prompts: Vec<Vec<u32>> = (0..4)
        .map(|lane| (0..257 + lane).map(|i| 9 + (i + lane) % 101).collect())
        .collect();
    let start = |prompt: &[u32]| {
        let mut lane = model.session(1024).unwrap();
        lane.set_precision_mode(PrecisionMode::Exact);
        assert!(lane.prefill_step_greedy().is_err());
        lane.start_text_prefill(prompt.to_vec()).unwrap();
        lane
    };
    let snapshot = |session: &mut TextSession<'_>| {
        let mut records = Vec::new();
        session.export_snapshot(256, &[256], true, |record| {
            let data = match record {
                SnapshotRecord::Block { bytes, .. } | SnapshotRecord::Anchor { bytes, .. } => bytes,
            };
            records.push(data.to_vec());
            true
        }).unwrap();
        assert_eq!(records.len(), 2);
        records
    };
    let mut cohort: Vec<_> = prompts.iter().map(|prompt| start(prompt)).collect();
    let mut independent: Vec<_> = prompts.iter().map(|prompt| start(prompt)).collect();
    let run = |lanes: &mut [TextSession<'_>]| {
        model.prefill_cohort(&mut lanes.iter_mut().collect::<Vec<_>>()).unwrap()
    };

    // Long chunks and short tails run alone, so the state matches an independent prefill.
    for i in 0..cohort.len() {
        let steps = run(&mut cohort[i..]);
        assert_eq!(steps[0].chunks, [256]);
        assert!(steps.iter().all(|step| step.seed.is_none()));
        assert!(steps[1..].iter().all(|step| step.chunks.is_empty()));
    }
    for (batched, single) in cohort.iter_mut().zip(&mut independent) {
        assert_eq!(single.prefill_step_greedy().unwrap(), None);
        assert_eq!(snapshot(batched), snapshot(single));
    }
    let mut seeds = Vec::new();
    for i in 0..cohort.len() {
        let tails = run(&mut cohort[i..]);
        assert_eq!(tails[0].chunks, [i + 1]);
        assert!(tails[1..].iter().all(|tail| tail.chunks.is_empty() && tail.seed.is_none()));
        seeds.push(tails[0].seed.unwrap());
    }
    for ((batched, single), seed) in cohort.iter_mut().zip(&mut independent).zip(seeds) {
        assert_eq!(single.prefill_step_greedy().unwrap(), Some(seed));
        assert!(batched.prefill_step_greedy().is_err());
        assert!(single.prefill_step_greedy().is_err());
        let batched = batched.decode(seed).unwrap();
        let single = single.decode(seed).unwrap();
        assert_eq!(batched.token_id, single.token_id);
        assert!(batched.logits.iter().map(|v| v.to_bits()).eq(single.logits.iter().map(|v| v.to_bits())));
    }
}

#[test]
fn changed_engram_equivalence_invalidates_cross_process_context_resume() {
    let (fixture, _) = Fixture::new();
    let root = &fixture.0;
    let config_path = root.join("config.json");
    let mut config: Value = serde_json::from_slice(&fs::read(&config_path).unwrap()).unwrap();
    config["text_config"]["engram_compressed_vocab_size"] = json!(255);
    fs::write(&config_path, config.to_string()).unwrap();

    let tokenizer_path = root.join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&fs::read(&tokenizer_path).unwrap()).unwrap();
    let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    assert_eq!(vocab.remove("token9"), Some(json!(9)));
    let change_tokenizer = |alias: &str| {
        let mut variant = tokenizer.clone();
        variant["model"]["vocab"][alias] = json!(9);
        fs::write(&tokenizer_path, variant.to_string()).unwrap();
        let tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_path).unwrap();
        assert_eq!(tokenizer.get_vocab_size(true), 256);
        assert_eq!(tokenizer.token_to_id("<pad>"), Some(2));
        assert_eq!(tokenizer.token_to_id("token10"), Some(10));
    };
    let run = |cache: &Path| -> Value {
        let result = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
            .arg("--model").arg(root)
            .arg("--prompt").arg(" token10".repeat(270))
            .arg("--context-cache").arg(cache)
            .args(["--precision", "exact", "--max-tokens", "4", "--json"])
            .env("VESPERFORGE_DSV41_CONE", "0")
            .output().unwrap();
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        serde_json::from_slice(&result.stdout).unwrap()
    };
    let weights = || session_cache::weights_fingerprint_in_cache(root, Some(&root.join("weights"))).unwrap();
    let cache = root.join("contexts");
    change_tokenizer("TOKEN11");
    let old_weights = weights();
    assert_eq!(run(&cache)["cached_tokens"], 0);
    assert_eq!(run(&cache)["cached_tokens"], 256);

    change_tokenizer("TOKEN10");
    assert_ne!(weights(), old_weights);
    let new = run(&cache);
    assert_eq!(new["cached_tokens"], 0);
    let cold = run(&root.join("fresh-contexts"));
    assert_eq!(new["text"], cold["text"]);
    assert_eq!(new["generated_tokens"], cold["generated_tokens"]);
    let resumed = run(&cache);
    assert_eq!(resumed["cached_tokens"], 256);
    assert_eq!(resumed["text"], cold["text"]);
}

#[test]
fn copy_draft_matches_plain_decode_across_direct_snapshot_and_batch() {
    let (fixture, _) = Fixture::new();
    let root = &fixture.0;
    let model = TextModel::load(root).unwrap();

    // Embed [248, 249, 250, t, 42] for every token t in the 256-token vocab and end
    // the prompt with [248, 249, 250]. Regardless of which seed token y0 the synthetic
    // weights emit, [248, 249, 250, y0] is guaranteed to hit unanchored 4-gram copy
    // drafting on step 1 across direct sessions, snapshot restore, and batch CLI.
    let mut prompt: Vec<u32> = Vec::with_capacity(256 * 5 + 6);
    for t in 0..256u32 {
        prompt.extend_from_slice(&[248, 249, 250, t, 42]);
    }
    prompt.extend_from_slice(&[43, 44, 45, 248, 249, 250]);

    let run_plain = |ids: &[u32], steps: usize| -> (Vec<u32>, Vec<u32>) {
        let mut session = model.session(2048).unwrap();
        let seed = session.prefill(ids).unwrap().token_id;
        let mut tokens = vec![seed];
        let mut tok = seed;
        for _ in 1..steps {
            tok = session.decode_greedy(tok).unwrap();
            tokens.push(tok);
        }
        let next = session.decode(tok).unwrap();
        let bits = next.logits.iter().map(|v| v.to_bits()).collect();
        (tokens, bits)
    };
    let (expected_tokens, expected_logits) = run_plain(&prompt, 12);

    // 1. Direct TextSession::deepseek_copy_step must hit drafting and match plain decode bit-for-bit.
    let mut session = model.session(2048).unwrap();
    let seed = session.prefill(&prompt).unwrap().token_id;
    assert_eq!(seed, expected_tokens[0]);
    assert!(session.deepseek_copy_ready());
    let mut got = vec![seed];
    while got.len() < expected_tokens.len() {
        let last = *got.last().unwrap();
        let rem = expected_tokens.len() - got.len();
        let step = session.deepseek_copy_step(last, rem).unwrap();
        assert!(step.count >= 1 && step.count <= rem);
        got.extend_from_slice(step.committed());
    }
    assert_eq!(got, expected_tokens);
    let direct_stats = session.deepseek_copy_stats();
    assert!(direct_stats.draft_steps > 0, "expected direct draft_steps > 0");
    let after = session.decode(*got.last().unwrap()).unwrap();
    let after_bits: Vec<u32> = after.logits.iter().map(|v| v.to_bits()).collect();
    assert_eq!(after_bits, expected_logits);

    let sampling = SamplingSpec { temperature: 0.9, top_p: 0.8, top_k: Some(12), seed: 31, ..SamplingSpec::default() };
    let mut sampled_plain = model.session(2048).unwrap();
    let mut sampled_copy = model.session(2048).unwrap();
    let mut tok = sampled_plain.prefill(&prompt).unwrap().token_id;
    assert_eq!(sampled_copy.prefill(&prompt).unwrap().token_id, tok);
    let consumed = sampled_copy.consumed();
    for ineligible in [
        SamplingSpec { contract: OutputContract::JsonObject, ..sampling.clone() },
        SamplingSpec { temperature: f32::NAN, ..sampling.clone() },
        SamplingSpec { temperature: f32::INFINITY, ..sampling.clone() },
    ] {
        assert!(sampled_copy.copy_step_sampled(tok, 4, &ineligible).unwrap().is_none());
        assert_eq!(sampled_copy.consumed(), consumed);
    }
    let mut left = 20;
    while left > 1 {
        let step = sampled_copy.copy_step_sampled(tok, left, &sampling).unwrap().unwrap();
        assert!(step.count >= 1 && step.count <= left);
        for &verified in step.committed() {
            tok = sampled_plain.decode_sampled(tok, &sampling, None, None).unwrap();
            assert_eq!(verified, tok);
        }
        left -= step.count;
    }
    assert!(sampled_copy.deepseek_copy_stats().draft_steps > 0);
    let plain_logits = sampled_plain.decode(tok).unwrap().logits;
    let copy_logits = sampled_copy.decode(tok).unwrap().logits;
    assert!(plain_logits.iter().map(|v| v.to_bits()).eq(copy_logits.iter().map(|v| v.to_bits())));

    // ModelDevice::decode_one matches the stock token draw under a grammar mask.
    {
        use std::sync::Arc;
        use vesperforge::{
            grammar::TokenMask,
            precision::Plan,
            text_engine::{Device, ModelDevice, Readout, SessionOpen},
        };

        let mut stock = model.session(2048).unwrap();
        let mut token = stock.prefill(&prompt).unwrap().token_id;
        let mut device = ModelDevice::new(&model);
        device.open(0, SessionOpen {
            prompt: prompt.clone(),
            context: Some(2048),
            stop_ids: Vec::new(),
            mode: PrecisionMode::Exact,
            plan: Plan::EXACT,
            mtp: false,
            snapshots: None,
            media: Vec::new(),
        }).unwrap();
        let greedy = Readout { spec: SamplingSpec::default(), mask: None };
        loop {
            if let Some(seed) = device.prefill(0, &greedy).unwrap() {
                assert_eq!(seed, token);
                break;
            }
        }
        assert!(device.facts(0).copy_ready);
        let constrained = SamplingSpec { contract: OutputContract::JsonObject, ..sampling.clone() };
        for row in 0..12u32 {
            let mut mask = TokenMask::empty(model.vocab_size());
            for id in [row + 80, row + 96, row + 112, row + 128] {
                mask.set(id);
            }
            let readout = Readout { spec: constrained.clone(), mask: Some(Arc::new(mask)) };
            let words = &readout.mask.as_ref().unwrap().words;
            let expected = stock.decode_sampled(token, &constrained, Some(words), None).unwrap();
            let actual = device.decode_one(0, token, &readout).unwrap();
            assert_eq!(actual, expected);
            assert!(readout.mask.as_ref().unwrap().allows(actual));
            token = actual;
        }
    }

    // 2. Stop-token truncation stops cleanly on an early stop ID without over-emitting.
    let stop_idx = (2..expected_tokens.len())
        .find(|&i| !expected_tokens[..i].contains(&expected_tokens[i]))
        .unwrap_or(1);
    let stop_tok = expected_tokens[stop_idx];
    let mut stopped = model.session(2048).unwrap();
    stopped.set_stop_ids(&[stop_tok]);
    let s0 = stopped.prefill(&prompt).unwrap().token_id;
    let mut sg = vec![s0];
    while sg.len() < expected_tokens.len() && *sg.last().unwrap() != stop_tok {
        let step = stopped
            .deepseek_copy_step(*sg.last().unwrap(), expected_tokens.len() - sg.len())
            .unwrap();
        sg.extend_from_slice(step.committed());
    }
    assert_eq!(sg, expected_tokens[..=stop_idx]);

    // 3. Snapshot export -> import rebuilds CopyHistory and matches plain decode bit-for-bit.
    let mut src = model.session(2048).unwrap();
    src.start_text_prefill(prompt.clone()).unwrap();
    assert_eq!(src.prefill_step_greedy().unwrap(), None);
    let mut blocks = Vec::new();
    let mut anchor = Vec::new();
    src.export_snapshot(256, &[256], true, |record| {
        match record {
            SnapshotRecord::Block { bytes, .. } => blocks.push(bytes.to_vec()),
            SnapshotRecord::Anchor { bytes, .. } => anchor.extend_from_slice(bytes),
        }
        true
    })
    .unwrap();
    let mut restored = model.session(2048).unwrap();
    restored
        .start_text_prefill_restored(prompt.clone(), 256, &[&blocks[0]], &anchor)
        .unwrap();
    let mut r_seed = None;
    while r_seed.is_none() {
        r_seed = restored.prefill_step_greedy().unwrap();
    }
    let r_seed = r_seed.unwrap();
    assert_eq!(r_seed, expected_tokens[0]);
    let mut rgot = vec![r_seed];
    while rgot.len() < expected_tokens.len() {
        let last = *rgot.last().unwrap();
        let rem = expected_tokens.len() - rgot.len();
        let step = restored.deepseek_copy_step(last, rem).unwrap();
        assert!(step.count >= 1 && step.count <= rem);
        rgot.extend_from_slice(step.committed());
    }
    assert_eq!(rgot, expected_tokens);
    assert!(restored.deepseek_copy_stats().draft_steps > 0);
    let r_after = restored.decode(*rgot.last().unwrap()).unwrap();
    let r_after_bits: Vec<u32> = r_after.logits.iter().map(|v| v.to_bits()).collect();
    assert_eq!(r_after_bits, expected_logits);

    // 4. Batch CLI with COPY_DRAFT_K=0 vs =2 vs =3 vs =4 produces byte-identical output and stats.
    let req_file = root.join("copy_reqs.jsonl");
    let mut request = json!({
        "id": "copy-0",
        "prompt_ids": prompt,
        "max_tokens": 16,
        "ignore_eos": true,
        "return_token_ids": true,
    });
    let run_cli = |request: &Value, copy_k: &str| -> (Value, Value) {
        fs::write(&req_file, format!("{request}\n")).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
            .arg("--model")
            .arg(root)
            .args([
                "--requests",
                req_file.to_str().unwrap(),
                "--streams",
                "1",
                "--precision",
                "exact",
            ])
            .env("VESPERFORGE_DSV41_COPY_DRAFT_K", copy_k)
            .env("VESPERFORGE_DSV41_COPY_NGRAM", "4")
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let stdout = String::from_utf8(out.stdout).unwrap();
        let mut req = None;
        let mut summary = None;
        for l in stdout.lines() {
            let v: Value = serde_json::from_str(l).unwrap();
            if v["type"] == "request" {
                req = Some(v);
            } else if v["type"] == "summary" {
                summary = Some(v);
            }
        }
        (req.unwrap(), summary.unwrap())
    };
    let (off_req, off_sum) = run_cli(&request, "0");
    let (k2_req, k2_sum) = run_cli(&request, "2");
    let (k3_req, k3_sum) = run_cli(&request, "3");
    let (k4_req, k4_sum) = run_cli(&request, "4");
    assert_eq!(off_req["text"], k2_req["text"]);
    assert_eq!(off_req["text"], k3_req["text"]);
    assert_eq!(off_req["text"], k4_req["text"]);
    for result in [&k2_req, &k3_req, &k4_req] {
        assert_eq!(off_req["token_ids"], result["token_ids"]);
    }
    assert_eq!(off_req["output_tokens"], 16);
    assert_eq!(k2_req["output_tokens"], 16);
    assert_eq!(k3_req["output_tokens"], 16);
    assert_eq!(k4_req["output_tokens"], 16);
    assert!(off_sum.get("deepseek_copy").is_none());
    for sum in [&k2_sum, &k3_sum, &k4_sum] {
        assert!(sum["deepseek_copy"]["steps"].as_u64().unwrap() > 0);
        assert!(sum["deepseek_copy"]["draft_steps"].as_u64().unwrap() > 0);
    }

    request["sampling"] = json!({
        "temperature": sampling.temperature, "top_p": sampling.top_p,
        "top_k": sampling.top_k, "seed": sampling.seed,
    });
    let (plain, _) = run_cli(&request, "0");
    let (coupled, copy_stats) = run_cli(&request, "4");
    assert_eq!(plain["output_tokens"], 16);
    assert_eq!(plain["token_ids"], coupled["token_ids"]);
    assert!(copy_stats["deepseek_copy"]["draft_steps"].as_u64().unwrap() > 0);

    // 5. With an active outer step savepoint (turn + step), copy_ready returns false and a
    // direct copy_step falls back to plain 1-row decode while preserving both outer marks,
    // verified across both rollback and commit paths with bit-exact logits.
    let mut plain_ref = model.session(2048).unwrap();
    let plain_seed = plain_ref.prefill(&prompt).unwrap().token_id;
    let plain_step1 = plain_ref.decode(plain_seed).unwrap();
    let plain_step1_bits: Vec<u32> = plain_step1.logits.iter().map(|v| v.to_bits()).collect();
    let plain_step2 = plain_ref.decode(plain_step1.token_id).unwrap();
    let plain_step2_bits: Vec<u32> = plain_step2.logits.iter().map(|v| v.to_bits()).collect();

    // DeepSeek never uses the Qwen/Flash/GLM vf_text_mtp_* protocol even when DSpark is enabled.
    assert!(!model.mtp_loaded());
    // 5a. Rollback path (stay within SWA ring rollback window).
    let mut tx = model.session(2048).unwrap();
    let tx_seed = tx.prefill(&prompt).unwrap().token_id;
    assert_eq!(tx_seed, expected_tokens[0]);
    assert!(tx.deepseek_copy_ready());
    let turn_mark = tx.savepoint().unwrap();
    assert!(tx.deepseek_copy_ready());
    let step_mark = tx.savepoint().unwrap();
    assert!(!tx.deepseek_copy_ready());
    let fallback = tx.deepseek_copy_step(tx_seed, 4).unwrap();
    assert_eq!(fallback.committed(), &[expected_tokens[1]]);
    assert_eq!(tx.deepseek_copy_stats().draft_steps, 0);
    let step2_got = tx.decode(expected_tokens[1]).unwrap();
    let step2_got_bits: Vec<u32> = step2_got.logits.iter().map(|v| v.to_bits()).collect();
    assert_eq!(step2_got_bits, plain_step2_bits);

    // Rolling back to step_mark keeps step_mark active (copy_ready stays false), while
    // rolling back to turn_mark releases step_mark and re-enables copy_ready.
    tx.rollback(step_mark).unwrap();
    assert!(!tx.deepseek_copy_ready());
    let after_step_rb = tx.decode(tx_seed).unwrap();
    assert_eq!(after_step_rb.token_id, expected_tokens[1]);
    let step_rb_bits: Vec<u32> = after_step_rb.logits.iter().map(|v| v.to_bits()).collect();
    assert_eq!(step_rb_bits, plain_step1_bits);

    tx.rollback(turn_mark).unwrap();
    assert!(tx.deepseek_copy_ready());
    let after_turn_rb = tx.decode(tx_seed).unwrap();
    let turn_rb_bits: Vec<u32> = after_turn_rb.logits.iter().map(|v| v.to_bits()).collect();
    assert_eq!(turn_rb_bits, plain_step1_bits);

    // 5b. Commit path (step commit re-enables copy_ready and preserves exact continuation).
    let mut tx2 = model.session(2048).unwrap();
    let tx2_seed = tx2.prefill(&prompt).unwrap().token_id;
    let turn2 = tx2.savepoint().unwrap();
    let step2 = tx2.savepoint().unwrap();
    assert!(!tx2.deepseek_copy_ready());
    let fallback2 = tx2.deepseek_copy_step(tx2_seed, 4).unwrap();
    assert_eq!(fallback2.committed(), &[expected_tokens[1]]);
    assert_eq!(tx2.deepseek_copy_stats().draft_steps, 0);
    tx2.commit(step2).unwrap();
    assert!(tx2.deepseek_copy_ready());
    tx2.commit(turn2).unwrap();
    assert!(tx2.deepseek_copy_ready());
    let after_commit = tx2.decode(expected_tokens[1]).unwrap();
    let after_commit_bits: Vec<u32> = after_commit.logits.iter().map(|v| v.to_bits()).collect();
    assert_eq!(after_commit_bits, plain_step2_bits);
}

#[test]
fn dspark_multishard_fingerprint_and_live_admission_degradation() {
    if let Some(root) = std::env::var_os("VF_TEST_DSPARK_ADMISSION_ROOT") {
        let manifest = DeepSeek41Manifest::inspect(Path::new(&root), true).unwrap();
        let ample = [240 << 30, 240 << 30, 1, 0];
        assert!(load_policy::deepseek41_dspark_can_admit(&manifest, ample, 1));
        assert!(load_policy::deepseek41_dspark_can_admit(&manifest, ample, 4));
        assert!(load_policy::deepseek41_dspark_supports_streams(1, false));
        assert_eq!(
            load_policy::deepseek41_dspark_supports_streams(4, false),
            std::env::var("VESPERFORGE_DSV41_DSPARK_BATCH_K").unwrap() == "3"
        );
        return;
    }
    let (fixture, _) = Fixture::new();
    let root = &fixture.0;

    // Split an indexed mtp.* shard next to the trunk shard without enabling dspark_config
    // so load_deepseek41 auto-drops mtp.* while still hashing all indexed shards identically
    // to session_cache::weights_fingerprint_in_cache.
    let trunk_bytes = fs::read(root.join("model.safetensors")).unwrap();
    let hdr_len = u64::from_le_bytes(trunk_bytes[..8].try_into().unwrap()) as usize;
    let trunk_hdr: Value = serde_json::from_slice(&trunk_bytes[8..8 + hdr_len]).unwrap();
    let mut weight_map = serde_json::Map::new();
    for key in trunk_hdr.as_object().unwrap().keys() {
        if key != "__metadata__" {
            weight_map.insert(key.clone(), json!("model.safetensors"));
        }
    }
    let mtp_key = "language_model.mtp.0.main_proj.weight";
    let mtp_hdr = json!({
        mtp_key: { "dtype": "BF16", "shape": [64, 64], "data_offsets": [0, 64 * 64 * 2] }
    })
    .to_string();
    let mut mtp_file = Vec::with_capacity(8 + mtp_hdr.len() + 64 * 64 * 2);
    mtp_file.extend_from_slice(&(mtp_hdr.len() as u64).to_le_bytes());
    mtp_file.extend_from_slice(mtp_hdr.as_bytes());
    mtp_file.resize(mtp_file.len() + 64 * 64 * 2, 0u8);
    fs::write(root.join("mtp.safetensors"), &mtp_file).unwrap();
    weight_map.insert(mtp_key.to_owned(), json!("mtp.safetensors"));
    fs::write(
        root.join("model.safetensors.index.json"),
        json!({ "weight_map": weight_map }).to_string(),
    )
    .unwrap();

    // 1. Multi-shard fingerprint parity between session_cache and loaded TextModel.
    let unpinned = session_cache::weights_fingerprint_in_cache(root, None).unwrap();
    let model = TextModel::load_batch(root).unwrap();
    assert_eq!(model.source_weight_fingerprint(), Some(unpinned));
    assert!(!model.mtp_loaded());

    // 2. drop_mtp() clears mtp.* bytes while preserving trunk bytes, and live reclaimable,
    //    override_limit, and missing dspark_config all cleanly reject DSpark admission.
    let mut manifest = DeepSeek41Manifest::inspect(root, true).unwrap();
    assert!(manifest.has_dspark_weights());
    let trunk_only = manifest.trunk_bytes();
    let mtp_sz = manifest.mtp_bytes();
    assert_eq!(mtp_sz, 64 * 64 * 2);
    // Missing dspark_config must reject admission even on abundant headroom.
    assert!(!load_policy::deepseek41_dspark_can_admit(
        &manifest,
        [240 << 30, 240 << 30, 1, 0],
        1
    ));
    // With valid dspark_config, abundant headroom admits while tight reclaimable or override rejects.
    let cfg_path = root.join("config.json");
    let mut cfg: Value = serde_json::from_slice(&fs::read(&cfg_path).unwrap()).unwrap();
    cfg["text_config"]["num_nextn_predict_layers"] = json!(1);
    cfg["text_config"]["dspark_block_size"] = json!(4);
    cfg["text_config"]["dspark_noise_token_id"] = json!(3);
    cfg["text_config"]["dspark_target_layer_ids"] = json!([2, 3]);
    cfg["text_config"]["dspark_markov_rank"] = json!(16);
    cfg["text_config"]["dspark_n_routed_experts"] = json!(8);
    cfg["text_config"]["dspark_num_experts_per_tok"] = json!(2);
    fs::write(&cfg_path, cfg.to_string()).unwrap();

    let mut with_cfg = DeepSeek41Manifest::inspect(root, true).unwrap();
    for batch_k in ["0", "3"] {
        let result = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "dspark_multishard_fingerprint_and_live_admission_degradation"])
            .env("VF_TEST_DSPARK_ADMISSION_ROOT", root)
            .env("VESPERFORGE_DSV41_DSPARK_BATCH_K", batch_k)
            .output()
            .unwrap();
        assert!(result.status.success(), "batch_k={batch_k}: {}{}",
            String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr));
    }
    assert!(!load_policy::deepseek41_dspark_can_admit(
        &with_cfg,
        [240 << 30, 16 << 30, 1, 0],
        1
    ));
    assert!(!load_policy::deepseek41_dspark_can_admit(
        &with_cfg,
        [240 << 30, 240 << 30, 1, 1],
        1
    ));
    with_cfg.drop_mtp();
    assert!(!with_cfg.has_dspark_weights());
    assert_eq!(with_cfg.mtp_bytes(), 0);
    assert_eq!(with_cfg.trunk_bytes(), trunk_only);
    manifest.drop_mtp();
    assert_eq!(manifest.resident_bytes(false), trunk_only);
}


#[test]
fn dspark_policy_selects_the_same_weights_for_estimation_and_loading() {
    if let Some(root) = std::env::var_os("VF_TEST_DSPARK_BATCH_K3_ROOT") {
        let cli_w4 = TextModel::load_batch_streams_with(Path::new(&root), 4, |_| Ok(())).unwrap();
        let expected = std::env::var("VESPERFORGE_DSV41_DSPARK_BATCH_K").is_ok_and(|k| k == "3");
        assert_eq!(cli_w4.session(1024).unwrap().deepseek_dspark_stats().dspark_loaded, expected);
        return;
    }
    let (fixture, _) = Fixture::new();
    fixture.add_dspark(false);
    let full = DeepSeek41Manifest::inspect(&fixture.0, true).unwrap();
    let full_bytes = full.device_projection_bytes(false, false, 0);
    let trunk_bytes = full.trunk_bytes();
    let host_cache = load_policy::deepseek41_engram_cache_bytes(&full);
    let limits = Some([240 << 30, 240 << 30, 1, 0]);

    let plain = TextModel::load_deepseek41_admitted(&fixture.0, 1, false, trunk_bytes, false).unwrap();
    for (cap, include_mtp, expected) in [
        (None, true, full_bytes),
        (Some(trunk_bytes + host_cache), false, trunk_bytes),
        (Some(full_bytes + host_cache), true, full_bytes),
    ] {
        let mut selected = DeepSeek41Manifest::inspect(&fixture.0, true).unwrap();
        load_policy::select_deepseek41_dspark(&mut selected, limits, 1, cap, None);
        assert_eq!(selected.has_dspark_weights(), include_mtp);
        let estimate = selected.device_projection_bytes(false, false, 0);
        assert_eq!(estimate, expected);
        let model = TextModel::load_deepseek41_admitted(&fixture.0, 1, include_mtp, estimate, false).unwrap();
        let session = model.session(1024).unwrap();
        assert_eq!(session.deepseek_dspark_stats().dspark_loaded, include_mtp);
        assert_eq!(model.resident_weight_bytes() - plain.resident_weight_bytes(), estimate - trunk_bytes);
    }

    let cli_w1 = TextModel::load_batch_streams_with(&fixture.0, 1, |_| Ok(())).unwrap();
    assert!(cli_w1.session(1024).unwrap().deepseek_dspark_stats().dspark_loaded);
    for batch_k in [None, Some("0"), Some("3")] {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", "dspark_policy_selects_the_same_weights_for_estimation_and_loading"])
            .env("VF_TEST_DSPARK_BATCH_K3_ROOT", &fixture.0);
        match batch_k {
            Some(k) => command.env("VESPERFORGE_DSV41_DSPARK_BATCH_K", k),
            None => command.env_remove("VESPERFORGE_DSV41_DSPARK_BATCH_K"),
        };
        let result = command.output().unwrap();
        assert!(
            result.status.success(),
            "batch_k={batch_k:?}: {}{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
    }
}

#[test]
fn dspark_single_lane_adapts_after_rejected_drafts_and_honors_fixed_k() {
    use vesperforge::precision::Plan;

    const TEST: &str = "dspark_single_lane_adapts_after_rejected_drafts_and_honors_fixed_k";
    const ROOT: &str = "VF_TEST_DSPARK_SINGLE_ROOT";
    const K: &str = "VESPERFORGE_DSV41_DSPARK_K";
    const STEPS: usize = 10;

    let prompt: Vec<u32> = (3..35).collect();
    if let Some(root) = std::env::var_os(ROOT) {
        let root = Path::new(&root);
        let (stock_tokens, stock_logits): (Vec<u32>, Vec<u32>) =
            serde_json::from_slice(&fs::read(root.join("stock.json")).unwrap()).unwrap();
        let rows = match std::env::var(K).as_deref() {
            Ok("0") => [1; STEPS],
            Ok("5") => [6; STEPS],
            Err(std::env::VarError::NotPresent) => [6, 6, 6, 6, 6, 4, 4, 3, 3, 3],
            other => panic!("unexpected draft budget: {other:?}"),
        };
        let model = TextModel::load_batch(root).unwrap();
        let mut session = model.session(128).unwrap();
        session.set_precision_mode(PrecisionMode::Exact);
        session.set_plan(Plan::EXACT).unwrap();
        assert!(session.deepseek_dspark_stats().dspark_loaded);
        let mut token = session.prefill(&prompt).unwrap().token_id;
        assert_eq!(token, stock_tokens[0]);
        for (step, (expected_rows, &stock_next)) in rows.into_iter().zip(&stock_tokens[1..]).enumerate() {
            let (result, verify_rows) = session.copy_step_wide_with_rows(token, 16).unwrap();
            assert_eq!(verify_rows, expected_rows, "verification rows at step {step}");
            assert_eq!(result.committed(), &[stock_next], "emitted tokens at step {step}");
            token = stock_next;
        }
        let stats = session.deepseek_dspark_stats();
        assert_eq!(stats.draft_tokens, (rows.iter().sum::<usize>() - STEPS) as u64);
        assert_eq!(stats.accepted, 0);
        assert_eq!(session.deepseek_copy_stats().draft_steps, 0);
        let next = session.decode(token).unwrap();
        assert!(next.logits.into_iter().map(f32::to_bits).eq(stock_logits));
        return;
    }

    let (fixture, _) = Fixture::new();
    let (stock_tokens, stock_logits, forced_draft) = {
        let model = TextModel::load_batch(&fixture.0).unwrap();
        let mut stock = model.session(128).unwrap();
        stock.set_precision_mode(PrecisionMode::Exact);
        stock.set_plan(Plan::EXACT).unwrap();
        let mut token = stock.prefill(&prompt).unwrap().token_id;
        let mut tokens = vec![token];
        for _ in 0..STEPS {
            token = stock.decode_greedy(token).unwrap();
            tokens.push(token);
        }
        let logits: Vec<u32> = stock.decode(token).unwrap().logits.into_iter().map(f32::to_bits).collect();
        // The same draft must be rejected at every position without changing the target weights.
        let forced = (3..model.vocab_size() as u32).find(|id| !tokens.contains(id)).unwrap();
        (tokens, logits, forced)
    };
    fixture.add_dspark_with_constant_draft(forced_draft);
    fs::write(
        fixture.0.join("stock.json"),
        serde_json::to_vec(&(stock_tokens, stock_logits)).unwrap(),
    ).unwrap();

    for fixed_k in [None, Some("0"), Some("5")] {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command.args(["--exact", TEST])
            .env(ROOT, &fixture.0)
            .env("VESPERFORGE_DSV41_DSPARK", "1")
            .env("VESPERFORGE_DSV41_DSPARK_BATCH_K", "0")
            .env("VESPERFORGE_DSV41_COPY_DRAFT_K", "0")
            .env("VESPERFORGE_DSV41_DSPARK_CONF", "0");
        if let Some(fixed_k) = fixed_k {
            command.env(K, fixed_k);
        } else {
            command.env_remove(K);
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "draft budget {fixed_k:?}: {}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn dspark_batch_matches_serial_and_mixes_copy_short_circuit() {
    let Ok(width) = std::env::var("VF_TEST_DSPARK_BATCH_WIDTH") else {
        for (width, batch_k) in [(4, "0"), (4, "3"), (32, "3")] {
            let output = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "dspark_batch_matches_serial_and_mixes_copy_short_circuit"])
                .env("VF_TEST_DSPARK_BATCH_WIDTH", width.to_string())
                .env("VESPERFORGE_DSV41_DSPARK_BATCH_K", batch_k)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "batch_k={batch_k} width={width}: {}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        return;
    };
    let width: usize = width.parse().unwrap();
    let neural = load_policy::deepseek41_dspark_batch_k(width, false) > 0;
    let (fixture, _) = Fixture::new();
    fixture.add_dspark(false);
    let model = TextModel::load_batch_streams_with(&fixture.0, width, |_| Ok(())).unwrap();

    // Lane 0 repeats a 16-token prefix so anchor 47 triggers the n-gram copy short-circuit,
    // while lanes 1..3 have non-repeating prompts and must use batched neural DSpark.
    let copy_prompt: Vec<u32> = (32..=47).chain([64, 65, 66, 67]).chain(32..47).collect();
    let dspark_prompts: [Vec<u32>; 3] = [
        (3..25).collect(),
        (10..34).collect(),
        (20..42).collect(),
    ];
    let prompts: [&[u32]; 4] = [
        &copy_prompt,
        &dspark_prompts[0],
        &dspark_prompts[1],
        &dspark_prompts[2],
    ];
    let make_lane = |prompt: &[u32]| {
        let mut lane = model.session(128).unwrap();
        lane.set_precision_mode(PrecisionMode::Exact);
        lane.prefill(prompt).unwrap();
        lane
    };
    let make_lanes = || (0..width).map(|i| make_lane(prompts[i % prompts.len()])).collect::<Vec<_>>();
    let mut batch = make_lanes();
    let mut serial = make_lanes();

    // First step: lane 0 hits copy short-circuit, lanes 1..2 use DSpark, lane 3 has max_emit=1 (0 drafts).
    let anchors = [47u32, 26u32, 35u32, 43u32];
    let budgets = [4usize, 4, 4, 1];
    let mut lanes: Vec<_> = batch
        .iter_mut()
        .enumerate()
        .map(|(i, s)| (s, anchors[i % anchors.len()], budgets[i % budgets.len()]))
        .collect();
    let steps = model.decode_copy_batch(&mut lanes).unwrap();
    assert_eq!(steps.len(), width);
    assert_eq!(steps[3].committed().len(), 1);
    assert_eq!(batch[3].deepseek_dspark_stats().draft_tokens, 0);

    for (i, ((session, step), reference)) in batch.iter_mut().zip(steps).zip(&mut serial).enumerate() {
        let mut token = anchors[i % anchors.len()];
        for &expected in step.committed() {
            token = reference.decode(token).unwrap().token_id;
            assert_eq!(token, expected, "lane {i} token mismatch");
        }
        assert_eq!(session.consumed(), reference.consumed());
    }

    assert_eq!(batch[0].deepseek_dspark_stats().copy_short_circuits >= 1, neural);
    assert_eq!(
        batch[1].deepseek_dspark_stats().steps >= 1 || batch[2].deepseek_dspark_stats().steps >= 1,
        neural
    );

    // Follow-up step across the full width confirms post-rollback KV/SWA/Indexer/Engram/DSpark state is clean.
    let next_anchors = [80u32, 81, 82, 83];
    let mut lanes2: Vec<_> = batch
        .iter_mut()
        .enumerate()
        .map(|(i, s)| (s, next_anchors[i % next_anchors.len()], 4usize))
        .collect();
    let steps2 = model.decode_copy_batch(&mut lanes2).unwrap();
    for (i, ((session, step), reference)) in batch.iter_mut().zip(steps2).zip(&mut serial).enumerate() {
        let mut token = next_anchors[i % next_anchors.len()];
        for &expected in step.committed() {
            token = reference.decode(token).unwrap().token_id;
            assert_eq!(token, expected, "lane {i} follow-up token mismatch");
        }
        assert_eq!(session.consumed(), reference.consumed());
    }
}

#[test]
fn copy_batch_shares_row_budget_and_matches_single_stream() {
    let Some(case) = std::env::var_os("VF_TEST_COPY_BATCH_BUDGET") else {
        for budget in [None, Some("6")] {
            let mut command = Command::new(std::env::current_exe().unwrap());
            command
                .args(["--exact", "copy_batch_shares_row_budget_and_matches_single_stream"])
                .env("VF_TEST_COPY_BATCH_BUDGET", budget.unwrap_or("default"))
                .env("VESPERFORGE_DSV41_COPY_BATCH_NGRAM", "6")
                .env_remove("VESPERFORGE_DSV41_BATCH_ROW_BUDGET")
                .env_remove("VESPERFORGE_DSV41_COPY_BATCH")
                .env_remove("VESPERFORGE_DSV41_COPY_DRAFT_K")
                .env_remove("VESPERFORGE_DSV41_DSPARK_BATCH_K");
            if let Some(rows) = budget {
                command.env("VESPERFORGE_DSV41_BATCH_ROW_BUDGET", rows);
            }
            let output = command.output().unwrap();
            assert!(
                output.status.success(),
                "budget {budget:?}: {}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        return;
    };
    // The first step verifies one draft per matched lane. The second step fills the budget.
    let expected_rows = if case == "6" { [6, 6] } else { [7, 16] };
    let (fixture, _) = Fixture::new();
    let model = TextModel::load_batch(&fixture.0).unwrap();
    for mode in [PrecisionMode::Exact, PrecisionMode::Auto] {
        let open = |prompt: &[u32]| {
            let mut lane = model.session(1024).unwrap();
            lane.set_precision_mode(mode);
            let seed = lane.prefill(prompt).unwrap().token_id;
            (lane, seed)
        };
        // Replay part of a generated history. Keep the replays whose next two greedy
        // tokens repeat it, so the first draft is accepted and the second step starts
        // from a longer match.
        let (mut source, mut token) = open(&(10..34).collect::<Vec<u32>>());
        let mut history = vec![token];
        for _ in 0..80 {
            token = source.decode_greedy(token).unwrap();
            history.push(token);
        }
        let replays: Vec<(Vec<u32>, u32)> = (0..64)
            .filter_map(|start| {
                let prompt = [&history[..], &history[start..start + 8]].concat();
                let anchor = history[start + 8];
                let (mut lane, _) = open(&prompt);
                let next = lane.decode_greedy(anchor).unwrap();
                (next == history[start + 9] && lane.decode_greedy(next).unwrap() == history[start + 10])
                    .then_some((prompt, anchor))
            })
            .take(3)
            .collect();
        assert_eq!(replays.len(), 3, "{mode:?}: too few replays continue the history");

        // The last lane can emit one token, so the other three share the draft rows.
        let prompts: Vec<_> = replays.iter().chain([&replays[0]]).collect();
        let mut batch: Vec<_> = prompts.iter().map(|(prompt, _)| open(prompt).0).collect();
        let mut serial: Vec<_> = prompts.iter().map(|(prompt, _)| open(prompt).0).collect();
        let mut anchors: Vec<_> = prompts.iter().map(|(_, anchor)| *anchor).collect();
        for (tick, total) in expected_rows.into_iter().enumerate() {
            let mut lanes: Vec<_> = batch
                .iter_mut()
                .zip(&anchors)
                .zip([16usize, 16, 16, 1])
                .map(|((lane, &anchor), max_emit)| (lane, anchor, max_emit))
                .collect();
            let steps = model.decode_copy_batch(&mut lanes).unwrap();
            let rows: Vec<_> = steps.iter().map(|step| step.verify_rows()).collect();
            assert_eq!(rows.iter().sum::<usize>(), total, "{mode:?} tick {tick}: {rows:?}");
            assert_eq!(rows[3], 1, "{mode:?} tick {tick}: {rows:?}");
            if total == 16 {
                assert_eq!(rows, [5, 5, 5, 1], "{mode:?} tick {tick}");
            }
            for ((step, reference), anchor) in steps.iter().zip(&mut serial).zip(&mut anchors) {
                for &token in step.committed() {
                    assert_eq!(token, reference.decode_greedy(*anchor).unwrap(), "{mode:?} tick {tick}");
                    *anchor = token;
                }
            }
        }
        for ((lane, reference), anchor) in batch.iter_mut().zip(&mut serial).zip(anchors) {
            assert_eq!(lane.consumed(), reference.consumed());
            let got = lane.decode(anchor).unwrap().logits;
            let expected = reference.decode(anchor).unwrap().logits;
            assert!(got.iter().map(|v| v.to_bits()).eq(expected.iter().map(|v| v.to_bits())), "{mode:?}");
        }
    }
}

#[test]
fn disabled_dspark_skips_legacy_draft_tensor_validation() {
    if let Some(root) = std::env::var_os("VF_TEST_LEGACY_DRAFT") {
        let root = Path::new(&root);
        let model = TextModel::load_batch(root).unwrap();
        let session = model.session(1024).unwrap();
        assert!(!session.deepseek_dspark_stats().dspark_loaded);
        assert_eq!(
            model.source_weight_fingerprint(),
            Some(session_cache::weights_fingerprint_in_cache(root, None).unwrap())
        );
        return;
    }
    let (fixture, _) = Fixture::new();
    fixture.add_dspark(true);
    assert!(DeepSeek41Manifest::inspect(&fixture.0, true).is_err());
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "disabled_dspark_skips_legacy_draft_tensor_validation"])
        .env("VF_TEST_LEGACY_DRAFT", &fixture.0)
        .env("VESPERFORGE_DSV41_DSPARK", "0")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
