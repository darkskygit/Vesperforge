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
    session_cache,
    text::{SnapshotRecord, TextModel, TextSession},
};

#[path = "support/deepseek41.rs"]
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
        let trace =
            json!({"weights": model.resident_weight_bytes(), "seed": seed, "logits": logits});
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
fn stock_cone_and_woa8_match_across_processes() {
    let (fixture, _) = Fixture::new();
    let run = |variant: &str, cone: &str, woa8: &str| -> Value {
        let trace = fixture.0.join(variant);
        let result = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "checkpoint_streaming_batch_and_snapshot_share_one_model",
                "--nocapture",
            ])
            .env("VF_TEST_DEEPSEEK_TRUNK", &fixture.0)
            .env("VF_TEST_DEEPSEEK_TRACE", &trace)
            .env("VESPERFORGE_DSV41_CONE", cone)
            .env("VESPERFORGE_DSV41_WOA8", woa8)
            .env("VESPERFORGE_DSV41_PROFILE", "1")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(
            String::from_utf8_lossy(&result.stderr).contains("dsv41 profile width=1 "),
            "{variant} missed the native single-lane decode path"
        );
        serde_json::from_slice(&fs::read(trace).unwrap()).unwrap()
    };
    let stock = run("stock", "0", "0");
    for (name, cone, woa8) in [("cone", "1", "0"), ("packed", "0", "1")] {
        let result = run(name, cone, woa8);
        assert_eq!(result["seed"], stock["seed"], "{name}");
        assert_eq!(result["logits"], stock["logits"], "{name}");
        if woa8 == "1" {
            assert!(result["weights"].as_u64().unwrap() < stock["weights"].as_u64().unwrap());
        }
    }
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
