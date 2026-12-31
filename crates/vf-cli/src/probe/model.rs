//! Fixed end-to-end measurements through the CLI batch scheduler.

mod weights;

use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{ExitCode, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};
use vesperforge::{
    chat::CliResult,
    glm_wired,
    load_policy::ModelLoad,
    moss_lora::{Sha256, hex_sha256, sha256_bytes},
    precision::{self, ModelKind, Plan},
    text::{self, TextModel, TextSession},
};

use crate::batch;

use super::{catalog::PROTOCOL, host, report, runner};

const SCOPE: &str = "cli-batch-w1-greedy-auto";
const CASE: &str = "p1.8k";
const INPUT_TOKENS: usize = 8192;
const OUTPUT_TOKENS: usize = 128;
const HOT_SAMPLES: usize = 3;
const TEXT: &str = include_str!("fixtures/public-domain.txt");
const CODE: &str = include_str!("fixtures/engine.txt");

fn digest(bytes: &[u8]) -> String {
    hex_sha256(&sha256_bytes(bytes))
}

fn token_digest(ids: impl IntoIterator<Item = u32>) -> String {
    let mut hash = Sha256::new();
    for id in ids {
        hash.update(&id.to_le_bytes());
    }
    hex_sha256(&hash.finalize())
}

/// Truncate only the code excerpt, keeping the complete prose and the model's chat template.
fn fit_input(mut render: impl FnMut(&str) -> CliResult<Vec<u32>>) -> CliResult<Vec<u32>> {
    let code = CODE.repeat(2);
    let mut cuts: Vec<_> = code.char_indices().map(|(i, _)| i).collect();
    cuts.push(code.len());
    let mut low = 0;
    let mut high = cuts.len();
    let mut best = Vec::new();
    while low < high {
        let mid = (low + high) / 2;
        let prompt = format!(
            "Read these excerpts and this Rust code.\n\n{TEXT}\n\n{}\n\nSummarize the prose excerpts and describe how the code schedules work.",
            &code[..cuts[mid]]
        );
        let ids = render(&prompt)?;
        if ids.len() <= INPUT_TOKENS {
            low = mid + 1;
            if ids.len() > best.len() {
                best = ids;
            }
        } else {
            high = mid;
        }
    }
    // The tokenizer can merge across a cut. Report the actual token count.
    if best.len() < INPUT_TOKENS - 32 {
        return Err("Could not fit the fixed probe input to the model tokenizer".into());
    }
    Ok(best)
}

#[derive(Default)]
struct Wired {
    source: Option<&'static str>,
    candidates_gib: Vec<u64>,
    admission: Option<glm_wired::Admission>,
    applied: Option<Value>,
    rejected: Option<&'static str>,
}

impl Wired {
    fn report(&self, totals: &Value) -> Value {
        let state = if self.rejected.is_some() {
            "rejected"
        } else if self.applied.is_some() {
            "applied"
        } else if self.source.is_some() {
            "undetermined"
        } else {
            "no_candidate"
        };
        json!({
            "state": state, "policy_source": self.source, "ladder_gib": self.candidates_gib,
            "admission": self.admission, "applied": self.applied, "reason": self.rejected,
            "restore": if totals["glm_wired_restore_failed"] == true { Some("failed") }
                else if totals.get("glm_wired").is_some() { Some("ok") } else { None }
        })
    }
}

#[derive(Default)]
struct Probe {
    wired: Wired,
    load: Option<Instant>,
    loaded: Option<Value>,
    totals: Value,
    input_sha256: String,
    cases: Vec<Value>,
    request: Option<(String, Plan, RouteCounters)>,
    completed: Option<Value>,
    failure: &'static str,
}

struct RouteCounters {
    qmv: [u64; 9],
    qmv_wide: u64,
    sdpa: [u64; 33],
}

impl RouteCounters {
    fn sample() -> Self {
        Self {
            qmv: text::nax_verify_qmv_calls_by_width(),
            qmv_wide: text::nax_verify_qmv_wide_calls(),
            sdpa: text::nax_verify_sdpa_calls_by_width(),
        }
    }

    fn diff(&self, start: &Self) -> Value {
        json!({
            "nax_verify_qmv_calls_by_rows": counter_diff(start.qmv, self.qmv),
            "nax_verify_qmv_wide_calls": self.qmv_wide.checked_sub(start.qmv_wide),
            "nax_verify_sdpa_calls_by_rows": counter_diff(start.sdpa, self.sdpa),
        })
    }
}

fn counter_diff<const N: usize>(before: [u64; N], after: [u64; N]) -> Option<Vec<u64>> {
    before.into_iter().zip(after).map(|(a, b)| b.checked_sub(a)).collect()
}

fn family(kind: ModelKind) -> &'static str {
    match kind {
        ModelKind::Qwen27 => "qwen27",
        ModelKind::FlashNext => "flash_next",
        ModelKind::Qwen4Moe35B => "qwen4_moe_35b",
        ModelKind::Glm53 => "glm53",
        ModelKind::DeepSeek41 => "deepseek41",
        ModelKind::Bailing => "bailing",
        ModelKind::Inkling2 => "inkling2",
        ModelKind::Ernie55 => "ernie55",
        ModelKind::Moss => "moss",
    }
}

impl batch::Observer for Probe {
    const PROVIDES_INPUT: bool = true;

    fn input(
        &mut self,
        max_context: Option<usize>,
        render: impl FnMut(&str) -> CliResult<Vec<u32>>,
    ) -> CliResult<Option<(Vec<String>, usize)>> {
        self.failure = "protocol_input";
        let ids = fit_input(render)?;
        let horizon = ids.len() + OUTPUT_TOKENS - 1;
        if max_context.is_some_and(|max| horizon > max) {
            self.failure = "context_limit";
            return Err("Checkpoint context length is smaller than the fixed probe horizon".into());
        }
        self.input_sha256 = token_digest(ids.iter().copied());
        let lines = (0..=HOT_SAMPLES).map(|i| {
            json!({
                "id": i.to_string(), "prompt_ids": ids, "max_tokens": OUTPUT_TOKENS,
                "ignore_eos": true, "return_token_ids": true, "warmup": i == 0,
            }).to_string()
        }).collect();
        self.failure = "load_failed";
        Ok(Some((lines, horizon)))
    }

    fn wired_candidate(&mut self, source: &'static str, candidates_gib: &[u64]) {
        self.wired.source = Some(source);
        self.wired.candidates_gib = candidates_gib.to_vec();
    }

    fn wired_admission(&mut self, admission: glm_wired::Admission) {
        self.wired.admission = Some(admission);
    }

    fn wired_rejected(&mut self, reason: &'static str) {
        self.wired.rejected = Some(reason);
    }

    fn wired_applied(&mut self, receipt: Option<glm_wired::Receipt>) {
        self.wired.applied = Some(receipt.map_or_else(
            || json!({"requested_bytes": vesperforge::governor::current_wired_limit()}),
            |receipt| json!(receipt),
        ));
    }

    fn load_start(&mut self) {
        self.load = Some(Instant::now());
    }

    fn loaded(&mut self, model: &TextModel, load: ModelLoad, flash_mtp: bool) {
        self.failure = "batch_failed";
        let layout = model.effective_weight_fingerprint();
        self.loaded = Some(json!({
            "family": family(model.kind()),
            "load_ns": self.load.map(|t| t.elapsed().as_nanos() as u64),
            "resident_bytes": model.resident_weight_bytes(),
            "streamed_at_load_bytes": model.streamed_table_bytes(),
            "resident_layout": weights::resident_layout(model),
            "effective_layout_fingerprint": (layout != [0; 32]).then(|| hex_sha256(&layout)),
            "source_fingerprint": model.source_weight_fingerprint().map(|d| hex_sha256(&d)),
            "speculative_head": {
                "selected_by_policy": flash_mtp || !matches!(load, ModelLoad::Plain | ModelLoad::GlmSparseNax { mtp: false }),
                "loaded": model.mtp_loaded(),
                "kind": match model.kind() {
                    ModelKind::Inkling2 | ModelKind::Ernie55 | ModelKind::DeepSeek41 => "dspark",
                    ModelKind::Bailing | ModelKind::Glm53 => "nextn",
                    _ => "mtp",
                },
            },
        }));
    }

    fn admit(&mut self, id: &str, plan: Plan) {
        self.request = Some((id.to_owned(), plan, RouteCounters::sample()));
    }

    fn finish(&mut self, plan: Plan, session: &TextSession<'_>) {
        let Some((id, admitted, before)) = &self.request else { return };
        let mtp = session.model().mtp_loaded().then(|| {
            let s = session.mtp_stats();
            json!({
                "drafts":s.drafts, "verified_steps":s.verify_steps, "accepted":s.accepted,
                "committed":s.committed, "draft_rows":s.draft_rows, "folded_rows":s.folded_rows
            })
        });
        self.completed = Some(json!({
            "id": id, "plan_bits": {"admitted": admitted.bits(), "committed":plan.bits()},
            "request_routes": RouteCounters::sample().diff(before),
            "speculative": {
                "mtp": mtp, "dspark": session.dspark_stats(),
                "deepseek_copy": session.deepseek_copy_stats(),
                "history_copy": session.history_copy_stats(),
            }
        }));
    }

    fn row(&mut self, row: &Value) {
        if row["type"] == "summary" {
            self.totals = row.clone();
            return;
        }
        if row["status"] != "completed" {
            let reason = if row["reason"] == "context_limit" {
                "context_limit"
            } else {
                "request_failed"
            };
            self.cases.push(json!({"id": CASE, "status": "failed", "reason": reason}));
            return;
        }
        let Some(finished) = self.completed.take().filter(|done| done["id"] == row["id"]) else { return };
        let Some(repeat) = row["id"].as_str().and_then(|id| id.parse::<usize>().ok()) else { return };
        self.cases.push(case_report(row, finished, repeat, &self.input_sha256));
    }
}

fn ns(seconds: &Value) -> Option<u64> {
    let seconds = seconds.as_f64().filter(|v| v.is_finite() && *v >= 0.0)?;
    Some((seconds * 1e9).round() as u64)
}

fn rate(tokens: u64, elapsed: Option<u64>) -> Option<f64> {
    elapsed.filter(|d| *d > 0).map(|d| tokens as f64 * 1e9 / d as f64)
}

fn case_report(row: &Value, finished: Value, repeat: usize, digest: &str) -> Value {
    let admit = ns(&row["admitted_s"]);
    let first = ns(&row["first_token_s"]);
    let last = ns(&row["last_token_s"]);
    let ttft = admit.zip(first).and_then(|(a, b)| b.checked_sub(a));
    let decode = first.zip(last).and_then(|(a, b)| b.checked_sub(a));
    let e2e = admit.zip(last).and_then(|(a, b)| b.checked_sub(a));
    let input = row["input_tokens"].as_u64().unwrap_or(0);
    let output = row["output_tokens"].as_u64().unwrap_or(0);
    let ids = row["token_ids"].as_array().and_then(|ids| {
        ids.iter().map(|id| u32::try_from(id.as_u64()?).ok()).collect::<Option<Vec<_>>>()
    });
    let chunks: Vec<_> = row["prefill_chunks"].as_array().into_iter().flatten()
        .zip(row["prefill_chunk_seconds"].as_array().into_iter().flatten())
        .map(|(tokens, seconds)| json!({"tokens":tokens, "host_wall_ns":ns(seconds)})).collect();
    let valid = ttft.is_some_and(|t| t > 0) && decode.is_some_and(|t| t > 0)
        && ids.as_ref().is_some_and(|ids| ids.len() as u64 == output && output == OUTPUT_TOKENS as u64);
    json!({
        "id":CASE, "status":if valid {"ok"} else {"failed"},
        "reason": (!valid).then_some("incomplete"),
        "first_after_load":repeat == 0, "repeat":repeat,
        "input_tokens":input, "output_tokens":output,
        "input_ids_sha256":digest, "output_ids_sha256":ids.map(token_digest),
        "stop_reason": row["stop_reason"],
        "timestamps_ns":{"admit":admit,"first_token":first,"last_token":last},
        "derived":{
            "ttft_ns":ttft, "prefill_tok_per_s":rate(input, ttft),
            "decode_tok_per_s":rate(output.saturating_sub(1), decode), "e2e_ns":e2e,
            "decode_active_ns":ns(&row["decode_seconds"])
        },
        "prefill_chunks":chunks, "plan_bits":finished["plan_bits"],
        "sentinel_fallback":row.get("fallback").is_some(),
        "routes":finished["request_routes"], "speculative":finished["speculative"]
    })
}

fn projection(row: &Value, keys: &[&str]) -> Map<String, Value> {
    keys.iter().filter_map(|&key| row.get(key).map(|value| (key.into(), value.clone()))).collect()
}

fn summary(cases: &[Value]) -> Value {
    let hot: Vec<_> = cases.iter().filter(|r| r["status"] == "ok" && r["first_after_load"] == false).collect();
    let fields = ["ttft_ns", "prefill_tok_per_s", "decode_tok_per_s", "e2e_ns", "decode_active_ns"];
    Value::Object(fields.into_iter().filter_map(|field| {
        let samples: Vec<_> = hot.iter().filter_map(|r| r["derived"][field].as_f64()).collect();
        let stats = report::stats(&samples)?;
        Some((field.into(), json!({
            "samples":samples, "median":stats.median, "mad":stats.mad,
            "range":stats.range, "unstable":stats.unstable
        })))
    }).collect())
}

fn worker_document(path: PathBuf) -> Value {
    let clock = Instant::now();
    let mut probe = Probe { failure: "checkpoint", ..Probe::default() };
    let options = batch::Options {
        model: Some(path.clone()), requests: PathBuf::new(), streams: 1, max_tokens: OUTPUT_TOKENS,
        quiet: true, precision: precision::PrecisionMode::Auto, sentinel: Default::default(),
        context_length: None, wired_gib: None, glm_sparse_nax: false, mtp: false, no_mtp: false,
        mtp_file: None, draft_model: None, draft_quant: None, stream: false,
        convert: Default::default(), quant_cache_from_cli: false,
        context_cache: None, context_cache_max_gib: None,
    };
    let result = batch::run_observed(options, &mut io::sink(), &mut probe);
    let measured_wall_ns = clock.elapsed().as_nanos() as u64;
    let good = result.is_ok() && probe.cases.len() == HOT_SAMPLES + 1
        && probe.cases.iter().all(|c| c["status"] == "ok");
    let reason = if vesperforge::signal::interrupted() {
        "interrupted"
    } else if probe.wired.rejected.is_some() && result.is_err() {
        "wired_rejected"
    } else if result.is_ok() {
        "incomplete"
    } else {
        probe.failure
    };
    let mtp = probe.loaded.as_ref().is_some_and(|model| model["speculative_head"]["loaded"] == true);
    let mut weights = weights::profile(&path, mtp);
    let mut model = probe.loaded.unwrap_or_else(|| json!({}));
    if let Some(head) = model.get_mut("speculative_head") {
        let executed = probe.cases.iter().any(|case| {
            let spec = &case["speculative"];
            spec["mtp"]["verified_steps"].as_u64().unwrap_or(0) > 0
                || spec["dspark"]["steps"].as_u64().unwrap_or(0) > 0
        });
        finalize_speculative_head(head, &weights["head_declared"], executed);
    }
    for key in ["format", "config_sha256", "tokenizer_sha256", "conversion_cache"] {
        if let Some(value) = weights.get(key) {
            model[key] = value.clone();
        }
    }
    let resident_layout = model.as_object_mut().and_then(|fields| fields.remove("resident_layout"));
    weights["resident"] = json!({
        "bytes":model["resident_bytes"], "method":"loader_accounting",
        "streamed_at_load_bytes":model["streamed_at_load_bytes"], "layout":resident_layout,
    });
    model["external_draft"] = json!("not_tested");
    let totals = &probe.totals;
    let timing = summary(&probe.cases);
    json!({
        "model": model,
        "run": {
            "status": if good {"ok"} else {"failed"}, "reason": (!good).then_some(reason),
            "load_ns": model["load_ns"], "batch_wall_ns": measured_wall_ns,
            "wired": probe.wired.report(totals),
            "protocol_input": {
                "corpus_sha256": digest([TEXT, CODE].concat().as_bytes()),
                "target_input_tokens": INPUT_TOKENS, "output_tokens":OUTPUT_TOKENS,
                "hot_samples":HOT_SAMPLES, "page_cache_at_start":"unknown",
            }
        },
        "totals": projection(totals, &[
            "completed","failed","decode_steps","decode_seconds","max_active_sessions","timed_decode_steps",
            "timed_native_tg_active","cohort_prefill_steps","cohort_prefill_seconds"
        ]),
        "routes": {
            "scope":"run", "counts":projection(totals, &[
                "qsa_rows","qsa_selector_calls","qsa_indexed_decode_calls","batch_kernels","fused_kernels",
                "glm_prefill","glm_decode_route_policy","glm_batch","dsv41_indexer_shards",
                "dsv41_nax_sparse_prefill_calls","flash_moe_routes","ple_stream","gdn_tb12_calls",
                "qwen27_stock_m4_layers","precision","prefill_pipeline"
            ])
        },
        "speculative": projection(totals, &["mtp","flash_mtp","dspark","deepseek_copy","history_copy"]),
        "weights": weights,
        "guard": projection(totals, &["physical_peak_bytes","mlx_peak_bytes"]),
        "cases": probe.cases,
        "summary": {(CASE):timing},
    })
}

pub(super) fn worker(path: PathBuf) -> ExitCode {
    vesperforge::signal::install();
    if serde_json::to_writer(io::stdout().lock(), &worker_document(path)).is_ok() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn guarded_worker(path: &Path, cleared: &[String]) -> (Value, Value) {
    let start = host::counters();
    let mut peak = start.swap_used_bytes;
    let mut abort = runner::guard_verdict(&start, &start, false);
    let mut payload = json!({});
    if abort.is_none() {
        let args = ["--worker-model".to_owned(), path.to_string_lossy().into_owned()];
        if let Ok(mut child) = runner::worker_command(&args, cleared)
            .map(|mut cmd| { cmd.stderr(Stdio::null()); cmd })
            .and_then(|mut cmd| cmd.spawn())
        {
            let mut stdout = child.stdout.take().expect("piped worker output");
            let reader = thread::spawn(move || {
                let mut data = Vec::new();
                stdout.read_to_end(&mut data).ok()?;
                serde_json::from_slice::<Value>(&data).ok()
            });
            let deadline = Instant::now() + Duration::from_secs(1800);
            loop {
                let now = host::counters();
                peak = peak.max(now.swap_used_bytes);
                abort = runner::guard_verdict(&start, &now, Instant::now() >= deadline);
                if abort.is_some() {
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
                match child.try_wait() {
                    Ok(Some(status)) => {
                        if !status.success() { abort = Some("worker_exit"); }
                        break;
                    }
                    Ok(None) => thread::sleep(Duration::from_millis(100)),
                    Err(_) => {
                        abort = Some("worker_exit");
                        let _ = child.kill();
                        let _ = child.wait();
                        break;
                    }
                }
            }
            if let Some(value) = reader.join().ok().flatten() {
                payload = value;
            } else if abort.is_none() {
                abort = Some("worker_exit");
            }
        } else {
            abort = Some("worker_start");
        }
    }
    let end = host::counters();
    peak = peak.max(end.swap_used_bytes);
    abort = abort.or_else(|| runner::guard_verdict(&start, &end, false));
    let guard = build_guard(start, end, peak, &payload["guard"], abort);
    if let Some(reason) = abort {
        payload["run"]["status"] = json!("failed");
        payload["run"]["reason"] = json!(reason);
    }
    (payload, guard)
}

fn build_guard(
    start: host::Counters,
    end: host::Counters,
    peak: u64,
    worker_guard: &Value,
    abort: Option<&'static str>,
) -> Value {
    let sampled = start.complete && end.complete && abort != Some("guard_unavailable");
    let mut guard = Map::new();
    guard.insert("sampling_failed".into(), json!(!sampled));
    if sampled {
        guard.insert("swap_start_bytes".into(), json!(start.swap_used_bytes));
        guard.insert("swap_end_bytes".into(), json!(end.swap_used_bytes));
        guard.insert(
            "swap_peak_increase_bytes".into(),
            json!(peak.saturating_sub(start.swap_used_bytes)),
        );
        guard.insert(
            "swapout_pages_delta".into(),
            json!(end.swapout_pages.saturating_sub(start.swapout_pages)),
        );
        guard.insert("compressed_pages_start".into(), json!(start.compressed_pages));
        guard.insert("compressed_pages_end".into(), json!(end.compressed_pages));
    }
    if let Some(phys) = worker_guard.get("physical_peak_bytes").filter(|v| v.is_u64()) {
        guard.insert("peak_phys_bytes".into(), phys.clone());
    }
    if let Some(mlx) = worker_guard.get("mlx_peak_bytes").filter(|v| v.is_u64()) {
        guard.insert("mlx_peak_bytes".into(), mlx.clone());
    }
    guard.insert(
        "aborts".into(),
        abort.map(|reason| vec![json!({"kind":"model", "reason":reason})]).unwrap_or_default().into(),
    );
    Value::Object(guard)
}

fn finalize_speculative_head(head: &mut Value, head_declared: &Value, executed: bool) {
    head["available"] = head_declared.clone();
    if head_declared == &json!(false) && head["loaded"] != json!(true) {
        head["selected_by_policy"] = json!(false);
    }
    head["executed"] = json!(executed);
}

pub(super) fn run(path: PathBuf, out: Option<PathBuf>) -> Result<bool, String> {
    crate::validate_model_path(&path).map_err(|error| error.to_string())?;
    let clock = Instant::now();
    let cleared = runner::routing_environment();
    let gpu = runner::query_gpu(&cleared)?;
    if !gpu.metal() {
        return Err("no Metal GPU is available".into());
    }
    let host = host::describe(&gpu);
    if let Some(banner) = report::virtual_banner(&host) {
        eprintln!("{banner}");
    }
    if !cleared.is_empty() {
        eprintln!("vesperforge probe: workers run without {}", cleared.join(", "));
    }
    let out = out.unwrap_or_else(|| {
        let chip = host.get("chip").and_then(Value::as_str).unwrap_or("mac");
        let time = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        PathBuf::from(format!("vesperforge-probe-model-{}-{}.json", super::slug(chip), super::timestamp(time)))
    });
    let (mut document, guard) = guarded_worker(&path, &cleared);
    document["schema"] = json!(report::SCHEMA);
    document["protocol"] = json!(PROTOCOL);
    document["scope"] = json!(SCOPE);
    document["host"] = json!(host);
    document["tool"] = json!({
        "version": env!("CARGO_PKG_VERSION"), "mlx_version": gpu.get("mlx_version"),
        "commit": option_env!("VF_COMMIT").filter(|c| !c.is_empty())
    });
    document["guard"] = guard;
    document["run"]["process_wall_ns"] = json!(clock.elapsed().as_nanos() as u64);
    document["run"]["cleared_environment_count"] = json!(cleared.len());
    let text = serde_json::to_string_pretty(&document).map_err(|error| error.to_string())? + "\n";
    super::write_atomic(&out, &text).map_err(|error| format!("cannot write model report: {error}"))?;
    if document["run"]["status"] == "ok" {
        println!("Model probe: {} hot requests. Result: {}", HOT_SAMPLES, out.display());
        Ok(true)
    } else {
        let reason = document["run"]["reason"].as_str().unwrap_or("failed");
        eprintln!("Model probe: {reason}. Result: {}", out.display());
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_constants_and_corpus_digest_are_stable() {
        assert_eq!(SCOPE, "cli-batch-w1-greedy-auto");
        assert_eq!(CASE, "p1.8k");
        assert_eq!(INPUT_TOKENS, 8192);
        assert_eq!(OUTPUT_TOKENS, 128);
        assert_eq!(HOT_SAMPLES, 3);
        assert!(TEXT.contains("桃花源記"));
        assert!(TEXT.contains("Pride and Prejudice"));
        assert!(TEXT.contains("Les Misérables"));
        assert!(TEXT.contains("Die Verwandlung"));
        assert!(CODE.contains("src/scheduler.rs"));
        assert_eq!(token_digest([1, 2, 3]), token_digest([1, 2, 3]));
        assert_ne!(token_digest([1, 2, 3]), token_digest([1, 2, 4]));
    }

    #[test]
    fn fit_input_truncates_code_excerpt_while_keeping_public_domain_prose() {
        let mut last_prompt = String::new();
        let ids = fit_input(|prompt| {
            last_prompt = prompt.to_owned();
            // Four bytes per synthetic token, plus a fixed chat-template overhead.
            let count = 24 + prompt.len().div_ceil(4);
            Ok((0..count as u32).collect())
        })
        .unwrap();
        assert!(ids.len() <= INPUT_TOKENS);
        assert!(ids.len() >= INPUT_TOKENS - 32);
        assert!(last_prompt.contains(TEXT));
    }

    #[test]
    fn wired_report_covers_no_candidate_rejected_and_applied_states() {
        let empty = Wired::default().report(&json!({}));
        assert_eq!(empty["state"], "no_candidate");
        assert!(empty["restore"].is_null());

        let rejected = Wired {
            source: Some("automatic"),
            candidates_gib: vec![192, 160],
            rejected: Some("pool_admission"),
            ..Wired::default()
        }
        .report(&json!({}));
        assert_eq!(rejected["state"], "rejected");
        assert_eq!(rejected["policy_source"], "automatic");
        assert_eq!(rejected["ladder_gib"], json!([192, 160]));
        assert_eq!(rejected["reason"], "pool_admission");

        let applied_ok = Wired {
            source: Some("automatic"),
            candidates_gib: vec![192],
            applied: Some(json!({"requested_bytes": 192u64 << 30})),
            ..Wired::default()
        };
        assert_eq!(applied_ok.report(&json!({"glm_wired": {}}))["state"], "applied");
        assert_eq!(applied_ok.report(&json!({"glm_wired": {}}))["restore"], "ok");
        assert_eq!(
            applied_ok.report(&json!({"glm_wired_restore_failed": true}))["restore"],
            "failed"
        );
    }

    #[test]
    fn counter_diff_and_case_report_compute_exact_metrics_and_exclude_warmup() {
        let before = RouteCounters { qmv: [1, 2, 0, 0, 0, 0, 0, 0, 0], qmv_wide: 4, sdpa: [0; 33] };
        let after = RouteCounters { qmv: [1, 5, 3, 0, 0, 0, 0, 0, 0], qmv_wide: 11, sdpa: [0; 33] };
        let diff = after.diff(&before);
        assert_eq!(diff["nax_verify_qmv_calls_by_rows"][1], 3);
        assert_eq!(diff["nax_verify_qmv_calls_by_rows"][2], 3);
        assert_eq!(diff["nax_verify_qmv_wide_calls"], 7);
        let underflow = RouteCounters { qmv_wide: 3, ..before };
        assert!(underflow.diff(&before)["nax_verify_qmv_wide_calls"].is_null());
        assert!(counter_diff([5], [4]).is_none());

        let tokens: Vec<u32> = (10..10 + OUTPUT_TOKENS as u32).collect();
        let make_case = |repeat: usize, admit_s: f64, first_s: f64, last_s: f64| {
            let row = json!({
                "id": repeat.to_string(),
                "status": "completed",
                "input_tokens": 8192,
                "output_tokens": OUTPUT_TOKENS,
                "token_ids": tokens,
                "stop_reason": "length",
                "admitted_s": admit_s,
                "first_token_s": first_s,
                "last_token_s": last_s,
                "decode_seconds": last_s - first_s,
                "prefill_chunks": [4096, 4096],
                "prefill_chunk_seconds": [0.25, 0.25],
            });
            let finished = json!({
                "id": repeat.to_string(),
                "plan_bits": {"admitted": 1, "committed": 1},
                "request_routes": diff,
                "speculative": {"mtp": null, "dspark": null, "deepseek_copy": null},
            });
            case_report(&row, finished, repeat, "abc")
        };

        // Repeat 0 is first-after-load (slow) and must stay out of hot summary stats.
        let cases = vec![
            make_case(0, 0.0, 2.0, 4.0),
            make_case(1, 5.0, 5.5, 6.5),
            make_case(2, 7.0, 7.5, 8.5),
            make_case(3, 9.0, 9.5, 10.5),
        ];
        assert_eq!(cases[0]["first_after_load"], true);
        assert_eq!(cases[1]["first_after_load"], false);
        assert_eq!(cases[1]["status"], "ok");
        assert_eq!(cases[1]["derived"]["ttft_ns"], 500_000_000);
        assert_eq!(cases[1]["derived"]["e2e_ns"], 1_500_000_000);
        assert!((cases[1]["derived"]["prefill_tok_per_s"].as_f64().unwrap() - 16384.0).abs() < 1e-6);
        assert!((cases[1]["derived"]["decode_tok_per_s"].as_f64().unwrap() - 127.0).abs() < 1e-6);

        let sum = summary(&cases);
        assert_eq!(sum["ttft_ns"]["samples"].as_array().unwrap().len(), 3);
        assert_eq!(sum["ttft_ns"]["median"], 500_000_000.0);
        assert_eq!(sum["ttft_ns"]["mad"], 0.0);
        assert_eq!(sum["ttft_ns"]["unstable"], false);
        assert!(sum["ttft_ns"].get("mean").is_none());
    }

    #[test]
    fn short_context_checkpoint_fails_before_load_with_context_limit() {
        use crate::batch::Observer;
        let mut probe = Probe::default();
        let err = probe.input(Some(4096), |prompt| {
            let count = 24 + prompt.len().div_ceil(4);
            Ok((0..count as u32).collect())
        });
        assert!(err.is_err());
        assert_eq!(probe.failure, "context_limit");
    }

    #[test]
    fn guard_omits_unavailable_fields_instead_of_writing_null() {
        let incomplete = host::Counters { complete: false, ..host::Counters::default() };
        let empty = build_guard(incomplete, incomplete, 0, &json!({}), Some("guard_unavailable"));
        assert_eq!(empty["sampling_failed"], true);
        for key in [
            "swap_start_bytes",
            "swap_end_bytes",
            "swap_peak_increase_bytes",
            "swapout_pages_delta",
            "compressed_pages_start",
            "compressed_pages_end",
            "peak_phys_bytes",
            "mlx_peak_bytes",
        ] {
            assert!(empty.get(key).is_none(), "expected {key} omitted");
        }
    }

    #[test]
    fn wired_report_prefers_rejected_over_applied_while_keeping_applied_receipt() {
        let wired = Wired {
            source: Some("explicit"),
            candidates_gib: vec![16],
            admission: None,
            applied: Some(json!({"requested_gib": 16})),
            rejected: Some("conversion_limit"),
        };
        let report = wired.report(&json!({}));
        assert_eq!(report["state"], "rejected");
        assert_eq!(report["reason"], "conversion_limit");
        assert_eq!(report["applied"]["requested_gib"], 16);
    }

    #[test]
    fn probe_run_rejects_multi_gguf_directory_with_shard_guidance() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("vf-probe-multi-gguf-{nanos}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model-00001-of-00002.gguf"), b"GGUF\x03\x00\x00\x00").unwrap();
        std::fs::write(dir.join("engram.gguf"), b"GGUF\x03\x00\x00\x00").unwrap();
        let err = run(dir.clone(), None).unwrap_err();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(err.contains("2 GGUF files"), "unexpected error: {err}");
        assert!(err.contains("first model .gguf shard"), "unexpected error: {err}");
        assert!(err.contains("--model"), "unexpected error: {err}");
    }

    #[test]
    fn finalize_speculative_head_clears_opportunistic_selection_when_unavailable() {
        let mut gguf_no_mtp = json!({
            "selected_by_policy": true,
            "loaded": false,
            "kind": "mtp",
        });
        finalize_speculative_head(&mut gguf_no_mtp, &json!(false), false);
        assert_eq!(gguf_no_mtp["available"], false);
        assert_eq!(gguf_no_mtp["selected_by_policy"], false);
        assert_eq!(gguf_no_mtp["executed"], false);

        let mut declared_head = json!({
            "selected_by_policy": true,
            "loaded": true,
            "kind": "mtp",
        });
        finalize_speculative_head(&mut declared_head, &json!(true), true);
        assert_eq!(declared_head["available"], true);
        assert_eq!(declared_head["selected_by_policy"], true);
        assert_eq!(declared_head["executed"], true);
    }
}
