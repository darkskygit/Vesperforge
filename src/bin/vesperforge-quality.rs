use std::{
    env, fs,
    io::{self, Write},
    os::unix::fs::FileTypeExt,
    path::Path,
    process::ExitCode,
    time::Instant,
};

use serde_json::json;
use vesperforge::text::TextModel;

const MAX_OUTPUT_TOKENS: usize = 1408;
const WIRED_USAGE: &str = "Use --wired-gib N to set the Metal wired budget in GiB.";

unsafe extern "C" {
    fn vf_bench_set_cache_limit(bytes: u64) -> bool;
    fn vf_bench_switch_cache_limit(bytes: u64) -> bool;
    fn vf_mlx_memory(active: *mut u64, peak: *mut u64, cache: *mut u64);
    fn vf_bench_flash_phase(decode: bool, begin: bool);
    fn vf_bench_memory(out: *mut vesperforge::bench_memory::Memory);
    fn vf_flash_prefill_layer_eval_count() -> u64;
    fn vf_flash_prefill_pipeline_counts(out: *mut u64);
    fn vf_flash_prefill_gate_up_usage(out: *mut u64);
    fn vf_flash_hc_bulk_counts(out: *mut u64);
    fn vf_flash_qsa_counts(rows: *mut u64);
    fn vf_glm_schedule_counts(out: *mut u64);
    fn vf_glm_moe_counts(out: *mut u64);
    fn vf_glm_conv_tail_counts(out: *mut u64);
    fn vf_glm_g6_counts(out: *mut u64);
    fn vf_glm_hc_mix_count() -> u64;
    fn vf_glm_sparse_prefill_counts(out: *mut u64);
    fn vf_glm_indexed_prefill_counts(out: *mut u64);
    fn vf_glm_long_indexed_prefill_counts(out: *mut u64);
    fn vf_glm_kda_prefill_counts(out: *mut u64);
    fn vf_flash_qsa_score_usage(usage: *mut u64);
    fn vf_flash_kv_reuse_count() -> u64;
    fn vf_flash_gdn_decode_count() -> u64;
    fn vf_flash_qsa_indexed_decode_count() -> u64;
    fn vf_flash_gdn_tb12_counts(out: *mut u64);
    fn vf_flash_gdn_prefill_prework_count() -> u64;
    fn vf_flash_hc_v2_counts(out: *mut u64);
    fn vf_flash_singleton_counts(out: *mut u64);
    fn vf_flash_ple_packed_count() -> u64;
    fn vf_flash_ple_mapped_count() -> u64;
    fn vf_flash_qk_prep_count() -> u64;
    fn vf_flash_decode_moe_counts(out: *mut u64);
    fn vf_flash_decode_async_count() -> u64;
    fn vf_qwen27_decode_async_count() -> u64;
    #[cfg(feature = "flash-decode-eval")]
    fn vf_flash_decode_eval_snapshot(out: *mut u64, reset_peak: bool);
}

#[allow(dead_code)]
#[path = "../chat.rs"]
mod chat;

#[allow(dead_code)]
#[path = "../glm_wired.rs"]
mod glm_wired;

fn run() -> Result<(), &'static str> {
    let mut args: Vec<_> = env::args_os().skip(1).collect();
    let glm_sparse_nax = args.last().is_some_and(|flag| flag == "--glm-sparse-nax");
    if glm_sparse_nax {
        args.pop();
    }
    let parse_cache = |value: &std::ffi::OsString, max: u64| {
        value.to_str()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|n| (1..=max).contains(n))
            .ok_or("invalid_cache_limit")
    };
    let (mode, model, limit, cache_bytes, decode_cache_bytes, wired_gib) = match args.as_slice() {
        [mode, model, limit] => (mode, model, limit, 4 << 30, None, None),
        [mode, model, limit, flag, value] if flag == "--mlx-cache-gib" => {
            (mode, model, limit, parse_cache(value, 128)? << 30, None, None)
        }
        [mode, model, limit, flag, prefill, decode] if flag == "--mlx-phase-cache-mib" => {
            (
                mode, model, limit, parse_cache(prefill, 131_072)? << 20,
                Some(parse_cache(decode, 131_072)? << 20), None,
            )
        }
        [mode, model, limit, flag, value] if flag == "--wired-gib" => {
            let gib = value.to_str()
                .and_then(|s| s.parse::<u64>().ok())
                .filter(|n| *n > 0 && n.checked_mul(1 << 30).is_some())
                .ok_or("wired_gib")?;
            (mode, model, limit, 4 << 30, None, Some(gib))
        }
        _ => return Err("usage"),
    };
    let fixed_work = mode == "--quality-bench";
    let normal_answer = mode == "--quality-answer";
    let record_phases = fixed_work || normal_answer;
    if !record_phases && mode != "--quality-probe" {
        return Err("usage");
    }
    if !fs::metadata("/dev/fd/1").is_ok_and(|metadata| metadata.file_type().is_fifo()) {
        return Err("output_requires_pipe");
    }
    let model = Path::new(model);
    let limit: usize = limit
        .to_str()
        .and_then(|value| value.parse().ok())
        .filter(|&value| value > 0 && value <= if normal_answer { 4096 } else { MAX_OUTPUT_TOKENS })
        .ok_or("output_limit")?;
    let ids: Vec<u32> = serde_json::from_reader(io::stdin().lock()).map_err(|_| "input_ids")?;
    if ids.is_empty() {
        return Err("input_ids");
    }
    let chat = chat::Chat::load(model).map_err(|_| "tokenizer")?;
    if !unsafe { vf_bench_set_cache_limit(cache_bytes) } {
        return Err("cache_limit");
    }
    let session_limit = ids.len().checked_add(limit).ok_or("context_limit")?;
    let checkpoint = vesperforge::load_policy::Checkpoint::probe(model);
    let family_wired = checkpoint.manages_wired_budget();
    let wired = wired_gib.filter(|_| !family_wired)
        .map(|gib| {
            glm_wired::Budget::for_checkpoint(
                gib, model, vesperforge::load_policy::ModelLoad::Plain, vesperforge::quant_convert::Target::Auto, 1,
            ).and_then(|budget| {
                budget.enter_observed(|admission| {
                    eprintln!("glm_wired_limits {}", json!(admission));
                })
            })
        })
        .transpose()
        .map_err(|error| {
            eprintln!("Wired admission: {error}");
            "glm_wired"
        })?;
    let weights = if glm_sparse_nax {
        TextModel::load_glm_sparse_nax(model)
    } else if let Some(gib) = wired_gib.filter(|_| family_wired) {
        checkpoint.load_with_family_wired_budget(model, gib << 30)
    } else {
        TextModel::load(model)
    }
    .map_err(|_| "model_load")?;
    let warm = record_phases && env::var_os("VESPERFORGE_ROUND3_WARMUP").is_some_and(|v| v == "1");
    if warm {
        let mut warmup = weights.session(1027).map_err(|_| "warmup_session")?;
        let seed = warmup.prefill(&[42; 1025]).map_err(|_| "warmup_prefill")?;
        warmup
            .decode_greedy(seed.token_id)
            .map_err(|_| "warmup_decode")?;
        drop(warmup);
        std::thread::sleep(std::time::Duration::from_secs(2));
    }
    let route_origin = route_counts();
    let glm_origin = glm_schedule_counts();
    let glm_moe_origin = glm_moe_counts();
    let glm_tail_origin = glm_conv_tail_counts();
    let glm_g6_origin = glm_g6_counts();
    let glm_hc_mix_origin = unsafe { vf_glm_hc_mix_count() };
    let glm_kda_prefill_origin = glm_kda_prefill_counts();
    let prefill_origin = unsafe { vf_flash_prefill_layer_eval_count() };
    let mut pipeline_origin = [0; 3];
    unsafe { vf_flash_prefill_pipeline_counts(pipeline_origin.as_mut_ptr()) };
    let gate_up_origin = gate_up_usage();
    let mut hc_bulk_origin = [0; 2];
    unsafe { vf_flash_hc_bulk_counts(hc_bulk_origin.as_mut_ptr()) };
    let hc_bulk = || {
        let mut counts = [0; 2];
        unsafe { vf_flash_hc_bulk_counts(counts.as_mut_ptr()) };
        std::array::from_fn::<_, 2, _>(|i| counts[i] - hc_bulk_origin[i])
    };
    let kv_origin = unsafe { vf_flash_kv_reuse_count() };
    let singleton_origin = singleton_counts([0; 6]);
    let ple_packed_origin = unsafe { vf_flash_ple_packed_count() };
    let ple_mapped_origin = unsafe { vf_flash_ple_mapped_count() };
    let hc_v2_origin = hc_v2_counts();
    let gdn_origin = unsafe { vf_flash_gdn_decode_count() };
    let qsa_indexed_origin = unsafe { vf_flash_qsa_indexed_decode_count() };
    let mut tb12_origin = [0; 6];
    unsafe { vf_flash_gdn_tb12_counts(tb12_origin.as_mut_ptr()) };
    let gdn_tb12 = || {
        let mut counts = [0; 6];
        unsafe { vf_flash_gdn_tb12_counts(counts.as_mut_ptr()) };
        std::array::from_fn::<_, 6, _>(|i| counts[i] - tb12_origin[i])
    };
    let gdn_prefill_origin = unsafe { vf_flash_gdn_prefill_prework_count() };
    let async_origin = unsafe { vf_flash_decode_async_count() };
    let qwen_async_origin = unsafe { vf_qwen27_decode_async_count() };
    let mut moe_origin = [0; 3];
    unsafe { vf_flash_decode_moe_counts(moe_origin.as_mut_ptr()) };
    #[cfg(feature = "flash-decode-eval")]
    let decode_origin = decode_snapshot(false);

    let mut session = weights
        .session(session_limit)
        .map_err(|_| "context_limit")?;
    let show_progress = env::var_os("VESPERFORGE_QUALITY_PROGRESS").is_some();
    let mut prefill_chunks = 0;
    let mut effective_prefill_chunks = Vec::new();
    let mut max_prefill_chunk = 0;
    let mut previous = 0;
    let trace = env::var_os("VESPERFORGE_FLASH_PHASE_TRACE").is_some_and(|v| v == "1");
    if trace {
        unsafe { vf_bench_flash_phase(false, true) };
    }
    let pp_start = Instant::now();
    let mut next = session
        .prefill_with_progress(&ids, |done| {
            prefill_chunks += 1;
            effective_prefill_chunks.push(done - previous);
            max_prefill_chunk = max_prefill_chunk.max(done - previous);
            previous = done;
            if show_progress && (done == ids.len() || done % 8192 == 0) {
                eprintln!("prefill_tokens {done}");
            }
        })
        .map_err(|_| "prefill")?
        .token_id;
    let pp_seconds = pp_start.elapsed().as_secs_f64();
    if trace {
        unsafe { vf_bench_flash_phase(false, false) };
    }
    let before_transition = record_phases.then(mlx_memory);
    let transition = decode_cache_bytes.map(|bytes| {
        let start = Instant::now();
        let applied = unsafe { vf_bench_switch_cache_limit(bytes) };
        (applied, start.elapsed().as_secs_f64())
    });
    let after_transition = record_phases.then(mlx_memory);
    let mut stdout = io::stdout().lock();
    if record_phases {
        let mut qsa_score_usage = [0; 2];
        unsafe { vf_flash_qsa_score_usage(qsa_score_usage.as_mut_ptr()) };
        let mut moe = [0; 3];
        unsafe { vf_flash_decode_moe_counts(moe.as_mut_ptr()) };
        let gate_up = gate_up_usage();
        let mut pipeline = [0; 3];
        unsafe { vf_flash_prefill_pipeline_counts(pipeline.as_mut_ptr()) };
        let pipeline = std::array::from_fn::<_, 3, _>(|i| pipeline[i] - pipeline_origin[i]);
        let mut marker = json!({
            "event": "prefill_complete",
            "effective_prefill_chunks": effective_prefill_chunks,
            "prefill_pipeline": pipeline,
            "gdn_tb12": gdn_tb12(),
            "gdn_prefill_prework_calls": unsafe { vf_flash_gdn_prefill_prework_count() } - gdn_prefill_origin,
            "mlx_cache_limit_bytes": cache_bytes,
            "mlx_decode_cache_limit_bytes": decode_cache_bytes,
            "cache_clear_seconds": transition.map(|(_, seconds)| seconds),
            "cache_transition_applied": transition.map(|(applied, _)| applied),
            "mlx_memory_before_transition": before_transition,
            "mlx_memory_after_transition": after_transition,
            "prefill_gate_up_probe_passed": gate_up[0],
            "prefill_gate_up_calls": gate_up[1] - gate_up_origin[1],
            "prefill_gate_up_routed_rows": gate_up[2] - gate_up_origin[2],
            "flash_decode_moe_layers": moe[0] - moe_origin[0],
            "flash_decode_moe_alias_layers": moe[1] - moe_origin[1],
            "flash_decode_moe_verified_layers": moe[2] - moe_origin[2],
            "warmup_tokens": if warm { 1025 } else { 0 },
            "flash_decode_async_submissions": unsafe { vf_flash_decode_async_count() } - async_origin,
            "qwen27_decode_async_submissions": unsafe { vf_qwen27_decode_async_count() } - qwen_async_origin,
            "prefill_layer_evals": unsafe { vf_flash_prefill_layer_eval_count() } - prefill_origin,
            "pp_seconds": pp_seconds,
            "prefill_chunks": prefill_chunks,
            "prefill_chunk_sizes": effective_prefill_chunks,
            "max_prefill_chunk": max_prefill_chunk,
            "native_qsa_score_peak_bytes": qsa_score_usage[0],
            "native_qsa_score_flushes": qsa_score_usage[1],
            "route": routes(route_origin),
            "kv_reuse_calls": unsafe { vf_flash_kv_reuse_count() } - kv_origin,
            "singleton": singleton_counts(singleton_origin),
            "ple_packed_calls": unsafe { vf_flash_ple_packed_count() } - ple_packed_origin,
            "hc_v2_calls": hc_v2_counts()[0] - hc_v2_origin[0],
            "hc_v2_write_calls": hc_v2_counts()[1] - hc_v2_origin[1],
            "gdn_decode_calls": unsafe { vf_flash_gdn_decode_count() } - gdn_origin,
            "qsa_indexed_decode_calls": unsafe { vf_flash_qsa_indexed_decode_count() } - qsa_indexed_origin,
        });
        marker["flash_hc_bulk"] = json!(hc_bulk());
        add_glm_schedule(&mut marker, glm_origin);
        add_glm_moe(&mut marker, glm_moe_origin);
        add_glm_tail(&mut marker, glm_tail_origin);
        add_glm_g6(&mut marker, glm_g6_origin);
        marker["glm_hc_mix_calls"] = json!(unsafe { vf_glm_hc_mix_count() } - glm_hc_mix_origin);
        marker["mlx_peak_bytes"] = before_transition
            .as_ref()
            .map_or(serde_json::Value::Null, |memory| memory["peak_bytes"].clone());
        marker["glm_sparse_prefill"] = json!(glm_sparse_prefill_counts());
        marker["glm_indexed_prefill"] = json!(glm_indexed_prefill_counts());
        marker["glm_long_indexed_prefill"] = json!(glm_long_indexed_prefill_counts());
        marker["glm_kda_prefill_origin"] = json!(glm_kda_prefill_origin);
        marker["glm_kda_prefill"] = json!(glm_kda_prefill_delta(glm_kda_prefill_origin));
        #[cfg(feature = "flash-decode-eval")]
        add_decode_snapshot(&mut marker, true, decode_origin);
        marker["ple_mapped_calls"] = json!(unsafe { vf_flash_ple_mapped_count() } - ple_mapped_origin);
        writeln!(stdout, "{marker}").map_err(|_| "output")?;
        stdout.flush().map_err(|_| "output")?;
    }
    if transition.is_some_and(|(applied, _)| !applied) {
        return Err("decode_cache_policy");
    }
    if trace {
        unsafe { vf_bench_flash_phase(true, true) };
    }
    let tg_start = Instant::now();
    let mut generated = Vec::with_capacity(limit);
    let mut first_eos = None;
    let mut decode_calls = 0;
    let mut tg_255_steps_seconds = None;
    let closing_think = (normal_answer && wired_gib.is_some() && weights.is_glm())
        .then(|| chat.tokenizer.token_to_id("</think>")).flatten();
    let mut awaiting_visible = false;
    let mut visible_start = None;
    let mut eos_at = None;
    for step in 0..limit {
        if first_eos.is_none() && chat.eos_token_ids.contains(&next) {
            first_eos = Some(step);
            if !fixed_work {
                if closing_think.is_some() {
                    eos_at = Some(pp_start.elapsed().as_secs_f64());
                }
                break;
            }
        }
        if Some(next) == closing_think {
            awaiting_visible = true;
            visible_start = None;
        } else if awaiting_visible {
            visible_start = Some((step, pp_start.elapsed().as_secs_f64()));
            awaiting_visible = false;
        }
        generated.push(next);
        if step + 1 < limit {
            next = session.decode_greedy(next).map_err(|_| "decode")?;
            decode_calls += 1;
            if normal_answer && decode_calls == 255 {
                tg_255_steps_seconds = Some(tg_start.elapsed().as_secs_f64());
            }
        }
    }
    let tg_seconds = tg_start.elapsed().as_secs_f64();
    if trace {
        unsafe { vf_bench_flash_phase(true, false) };
    }
    let mut result = json!({
        "input_tokens": ids.len(),
        "generated_ids": generated,
        "finish_reason": if first_eos.is_some() { "eos" } else { "length" },
    });
    if record_phases {
        result["event"] = json!("result");
        result["decode_calls"] = json!(decode_calls);
        if normal_answer {
            result["tg_255_steps_seconds"] = json!(tg_255_steps_seconds);
            result["native_request_to_eos_seconds"] = json!(eos_at);
            result["visible_answer_start"] = json!(visible_start.map(|(position, seconds)| json!({
                "generated_position": position,
                "seconds_since_prefill_start": seconds,
            })));
        }
        result["tg_seconds"] = json!(tg_seconds);
        result["mlx_memory_end"] = json!(mlx_memory());
        result["flash_hc_bulk"] = json!(hc_bulk());
        add_glm_schedule(&mut result, glm_origin);
        add_glm_moe(&mut result, glm_moe_origin);
        add_glm_tail(&mut result, glm_tail_origin);
        add_glm_g6(&mut result, glm_g6_origin);
        result["glm_hc_mix_calls"] = json!(unsafe { vf_glm_hc_mix_count() } - glm_hc_mix_origin);
        result["glm_sparse_prefill"] = json!(glm_sparse_prefill_counts());
        result["glm_indexed_prefill"] = json!(glm_indexed_prefill_counts());
        result["glm_long_indexed_prefill"] = json!(glm_long_indexed_prefill_counts());
        result["glm_kda_prefill"] = json!(glm_kda_prefill_delta(glm_kda_prefill_origin));
        result["route"] = routes(route_origin);
        result["kv_reuse_calls"] = json!(unsafe { vf_flash_kv_reuse_count() } - kv_origin);
        let hc_v2 = hc_v2_counts();
        result["singleton"] = json!(singleton_counts(singleton_origin));
        result["ple_packed_calls"] = json!(unsafe { vf_flash_ple_packed_count() } - ple_packed_origin);
        result["ple_mapped_calls"] = json!(unsafe { vf_flash_ple_mapped_count() } - ple_mapped_origin);
        result["hc_v2_calls"] = json!(hc_v2[0] - hc_v2_origin[0]);
        result["hc_v2_write_calls"] = json!(hc_v2[1] - hc_v2_origin[1]);
        result["gdn_decode_calls"] = json!(unsafe { vf_flash_gdn_decode_count() } - gdn_origin);
        result["qsa_indexed_decode_calls"] =
            json!(unsafe { vf_flash_qsa_indexed_decode_count() } - qsa_indexed_origin);
        result["gdn_tb12"] = json!(gdn_tb12());
        result["gdn_prefill_prework_calls"] =
            json!(unsafe { vf_flash_gdn_prefill_prework_count() } - gdn_prefill_origin);
        result["first_eos_index"] = json!(first_eos);
        let mut memory = vesperforge::bench_memory::Memory::default();
        unsafe { vf_bench_memory(&mut memory) };
        result["physical_footprint_peak_bytes"] = json!(memory.footprint_peak_bytes);
        result["mlx_peak_bytes"] = json!(memory.mlx_peak_bytes);
        let mut moe = [0; 3];
        unsafe { vf_flash_decode_moe_counts(moe.as_mut_ptr()) };
        result["flash_decode_moe_layers"] = json!(moe[0] - moe_origin[0]);
        result["flash_decode_moe_alias_layers"] = json!(moe[1] - moe_origin[1]);
        result["flash_decode_moe_verified_layers"] = json!(moe[2] - moe_origin[2]);
        result["flash_decode_async_submissions"] =
            json!(unsafe { vf_flash_decode_async_count() } - async_origin);
        result["qwen27_decode_async_submissions"] =
            json!(unsafe { vf_qwen27_decode_async_count() } - qwen_async_origin);
        #[cfg(feature = "flash-decode-eval")]
        add_decode_snapshot(&mut result, false, decode_origin);
    }
    if let Some(scope) = wired {
        result["glm_wired"] = json!(scope.finish().map_err(|_| "glm_wired_restore")?);
    }
    serde_json::to_writer(&mut stdout, &result).map_err(|_| "output")?;
    Ok(())
}

#[cfg(feature = "flash-decode-eval")]
fn decode_snapshot(reset_peak: bool) -> [u64; 6] {
    let mut values = [0; 6];
    unsafe { vf_flash_decode_eval_snapshot(values.as_mut_ptr(), reset_peak) };
    values
}

#[cfg(feature = "flash-decode-eval")]
fn add_decode_snapshot(event: &mut serde_json::Value, reset_peak: bool, origin: [u64; 6]) {
    let mut values = decode_snapshot(reset_peak);
    for i in 0..4 {
        values[i] -= origin[i];
    }
    let names = [
        "flash_decode_steps",
        "flash_decode_layer_barriers",
        "flash_decode_readout_barriers",
        "flash_decode_verified_cache_arrays",
        "mlx_active_bytes",
        "mlx_peak_bytes",
    ];
    for (name, value) in names.into_iter().zip(values) {
        event[name] = json!(value);
    }
}

fn glm_schedule_counts() -> [u64; 8] {
    let mut values = [0; 8];
    unsafe { vf_glm_schedule_counts(values.as_mut_ptr()) };
    values
}

fn add_glm_schedule(event: &mut serde_json::Value, origin: [u64; 8]) {
    let counts = glm_schedule_counts();
    if counts == origin {
        return;
    }
    let names = [
        "decode_steps", "sparse_sync", "sparse_deferred", "layer_sync",
        "layer_async", "readout_sync", "cache_roots", "cache_verified",
    ];
    let values = names.into_iter().zip(counts.into_iter().zip(origin))
        .map(|(name, (count, before))| (name.to_string(), json!(count - before)));
    event["glm_schedule"] = serde_json::Value::Object(values.collect());
}

fn glm_moe_counts() -> [u64; 4] {
    let mut values = [0; 4];
    unsafe { vf_glm_moe_counts(values.as_mut_ptr()) };
    values
}

fn add_glm_moe(event: &mut serde_json::Value, origin: [u64; 4]) {
    let counts = glm_moe_counts();
    if counts != origin {
        event["glm_moe"] = json!({
            "sorted_layers": counts[0] - origin[0],
            "sorted_routes": counts[1] - origin[1],
            "fused_decode_layers": counts[2] - origin[2],
            "fused_verified_layers": counts[3] - origin[3],
        });
    }
}

fn glm_indexed_prefill_counts() -> [u64; 3] {
    let mut counts = [0; 3];
    unsafe { vf_glm_indexed_prefill_counts(counts.as_mut_ptr()) };
    counts
}

fn glm_long_indexed_prefill_counts() -> [u64; 4] {
    let mut counts = [0; 4];
    unsafe { vf_glm_long_indexed_prefill_counts(counts.as_mut_ptr()) };
    counts
}

fn glm_kda_prefill_delta(origin: [u64; 2]) -> [u64; 2] {
    let now = glm_kda_prefill_counts();
    [now[0] - origin[0], now[1] - origin[1]]
}

fn glm_kda_prefill_counts() -> [u64; 2] {
    let mut counts = [0; 2];
    unsafe { vf_glm_kda_prefill_counts(counts.as_mut_ptr()) };
    counts
}

fn glm_sparse_prefill_counts() -> [u64; 3] {
    let mut counts = [0; 3];
    unsafe { vf_glm_sparse_prefill_counts(counts.as_mut_ptr()) };
    counts
}

fn glm_g6_counts() -> [u64; 9] {
    let mut counts = [0; 9];
    unsafe { vf_glm_g6_counts(counts.as_mut_ptr()) };
    counts
}

fn add_glm_g6(event: &mut serde_json::Value, origin: [u64; 9]) {
    let counts = glm_g6_counts();
    event["glm_g6"] = json!(std::array::from_fn::<_, 9, _>(|i| counts[i] - origin[i]));
}

fn glm_conv_tail_counts() -> [u64; 4] {
    let mut counts = [0; 4];
    unsafe { vf_glm_conv_tail_counts(counts.as_mut_ptr()) };
    counts
}

fn add_glm_tail(event: &mut serde_json::Value, origin: [u64; 4]) {
    let counts = glm_conv_tail_counts();
    if counts != origin {
        event["glm_conv_tail"] = json!({
            "copies": counts[0] - origin[0],
            "checked": counts[1] - origin[1],
            "copied_bytes": counts[2] - origin[2],
            "verified_backing_bytes": counts[3] - origin[3],
        });
    }
}

fn gate_up_usage() -> [u64; 3] {
    let mut usage = [0; 3];
    unsafe { vf_flash_prefill_gate_up_usage(usage.as_mut_ptr()) };
    usage
}

fn route_counts() -> [u64; 4] {
    let mut rows = [0; 4];
    unsafe { vf_flash_qsa_counts(rows.as_mut_ptr()) };
    rows
}

fn routes(origin: [u64; 4]) -> serde_json::Value {
    let counts = route_counts();
    let rows: [u64; 4] = std::array::from_fn(|index| counts[index] - origin[index]);
    json!({
        "dense_rows": rows[0],
        "portable_sparse_rows": rows[1],
        "nax_sparse_rows": rows[2],
        "metal_sparse_rows": rows[3],
    })
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(code) => {
            eprintln!("{code}");
            if code == "usage" {
                eprintln!("{WIRED_USAGE}");
            }
            ExitCode::FAILURE
        }
    }
}


fn hc_v2_counts() -> [u64; 2] {
    let mut counts = [0; 2];
    unsafe { vf_flash_hc_v2_counts(counts.as_mut_ptr()) };
    counts
}


fn mlx_memory() -> serde_json::Value {
    let (mut active, mut peak, mut cache) = (0, 0, 0);
    unsafe { vf_mlx_memory(&mut active, &mut peak, &mut cache) };
    json!({"active_bytes": active, "peak_bytes": peak, "cache_bytes": cache})
}

fn singleton_counts(origin: [u64; 6]) -> [u64; 6] {
    let mut values = [0; 6];
    unsafe { vf_flash_singleton_counts(values.as_mut_ptr()) };
    values[5] = unsafe { vf_flash_qk_prep_count() };
    std::array::from_fn(|index| values[index] - origin[index])
}
