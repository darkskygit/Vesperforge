use std::{env, fs, io, os::unix::fs::FileTypeExt, process::ExitCode, time::Instant};

use serde::Deserialize;
use serde_json::{Value, json};
use vesperforge::text::TextModel;

unsafe extern "C" {
    fn vf_bench_set_cache_limit(bytes: u64) -> bool;
    fn vf_bench_memory(out: *mut u64);
    fn vf_flash_batch_counts(out: *mut u64);
}

#[derive(Deserialize)]
struct Workload {
    prompts: [Vec<u32>; 5],
    eos: Vec<u32>,
    steps: usize,
}

fn counters() -> [u64; 15] {
    let mut values = [0; 15];
    unsafe { vf_flash_batch_counts(values.as_mut_ptr()) };
    values
}

fn memory() -> [u64; 16] {
    let mut values = [0; 16];
    unsafe { vf_bench_memory(values.as_mut_ptr()) };
    values
}

struct Trial {
    order: Vec<usize>,
    outputs: Vec<Vec<u32>>,
    stats: Value,
}

fn trial(model: &TextModel, data: &Workload, order: &[usize]) -> Result<Trial, &'static str> {
    let prefill_start = Instant::now();
    let mut sessions = Vec::with_capacity(order.len());
    let mut outputs = vec![Vec::new(); order.len()];
    for (slot, lane) in order.iter().copied().enumerate() {
        let prompt = &data.prompts[lane];
        let mut session = model
            .session(prompt.len() + data.steps)
            .map_err(|_| "context")?;
        let first = session.prefill(prompt).map_err(|_| "prefill")?;
        outputs[slot].push(first.token_id);
        sessions.push(session);
    }
    let prefill_seconds = prefill_start.elapsed().as_secs_f64();
    let origin = counters();
    let mut seconds = Vec::with_capacity(data.steps);
    for step in 0..data.steps {
        let mut batch = sessions
            .iter_mut()
            .zip(&outputs)
            .map(|(session, ids)| (session, ids[step]))
            .collect::<Vec<_>>();
        let start = Instant::now();
        let next = model.decode_batch_greedy(&mut batch).map_err(|error| {
            if env::var_os("VESPERFORGE_FLASH_BATCH_DIAGNOSTICS").is_some_and(|v| v == "1") {
                eprintln!("{error}");
            }
            "decode"
        })?;
        seconds.push(start.elapsed().as_secs_f64());
        for (ids, token) in outputs.iter_mut().zip(next) {
            ids.push(token);
        }
    }
    let final_counts = counters();
    let end_guard = sessions
        .iter_mut()
        .zip(&outputs)
        .map(|(session, ids)| (session, ids[data.steps]))
        .collect::<Vec<_>>();
    let mut end_guard = end_guard;
    if model.decode_batch_greedy(&mut end_guard).is_ok() || counters() != final_counts {
        return Err("context_guard");
    }
    let deltas: [u64; 15] = std::array::from_fn(|i| final_counts[i] - origin[i]);
    let total = seconds.iter().sum::<f64>();
    seconds.sort_by(f64::total_cmp);
    let visible = outputs
        .iter()
        .map(|ids| {
            let eos = ids.iter().position(|id| data.eos.contains(id));
            let ids = &ids[..eos.unwrap_or(ids.len())];
            json!({"eos_index": eos, "ids": ids})
        })
        .collect::<Vec<_>>();
    let width = order.len();
    let stats = json!({
        "width": width,
        "order": order,
        "prefill_seconds": prefill_seconds,
        "decode_seconds": total,
        "aggregate_tok_s": (data.steps * width) as f64 / total,
        "per_lane_tok_s": data.steps as f64 / total,
        "tick_p50_ms": seconds[seconds.len() / 2] * 1000.0,
        "tick_p95_ms": seconds[(seconds.len() - 1) * 95 / 100] * 1000.0,
        "native_ticks": deltas[width],
        "shared_layer_groups": deltas[5 + width],
        "fused_expert_layer_groups": deltas[10 + width],
        "exact_context_boundary": true,
        "visible": visible,
    });
    Ok(Trial {
        order: order.to_vec(),
        outputs,
        stats,
    })
}

fn compare(trial: &Trial, controls: &[Vec<u32>]) -> Vec<Value> {
    trial
        .order
        .iter()
        .zip(&trial.outputs)
        .map(|(&lane, batch)| {
            let first = batch.iter().zip(&controls[lane]).position(|(a, b)| a != b);
            json!({"lane": lane, "same": first.is_none() && batch.len() == controls[lane].len(),
               "first_mismatch_index": first})
        })
        .collect()
}

fn run() -> Result<Value, &'static str> {
    if !fs::metadata("/dev/fd/1").is_ok_and(|m| m.file_type().is_fifo()) {
        return Err("output_requires_pipe");
    }
    let path = env::args_os().nth(1).ok_or("model_path")?;
    let data: Workload = serde_json::from_reader(io::stdin().lock()).map_err(|_| "workload")?;
    if !(1..=64).contains(&data.steps)
        || data.eos.is_empty()
        || data
            .prompts
            .iter()
            .any(|ids| !(7168..=8192).contains(&ids.len()))
        || data
            .prompts
            .iter()
            .enumerate()
            .any(|(i, ids)| data.prompts[..i].contains(ids))
        || data.prompts[3].len() != data.prompts[4].len()
    {
        return Err("geometry");
    }
    if !unsafe { vf_bench_set_cache_limit(4 * 1024 * 1024 * 1024) } {
        return Err("cache_limit");
    }
    let model = TextModel::load(path).map_err(|_| "model_load")?;
    let baseline_memory = memory();
    let mut controls = Vec::with_capacity(data.prompts.len());
    let mut single = Vec::with_capacity(data.prompts.len());
    for lane in 0..data.prompts.len() {
        let result = trial(&model, &data, &[lane])?;
        controls.push(result.outputs.into_iter().next().ok_or("single_trace")?);
        single.push(result.stats);
    }
    let mut batch = Vec::new();
    for (name, lanes) in [
        ("two_first", &[0, 1][..]),
        ("two_second", &[2, 3][..]),
        ("four", &[0, 1, 2, 3][..]),
        ("four_permuted", &[3, 0, 2, 1][..]),
        ("four_peer_replaced", &[0, 1, 2, 4][..]),
    ] {
        let mut result = trial(&model, &data, lanes)?;
        result.stats["arm"] = json!(name);
        result.stats["comparisons"] = json!(compare(&result, &controls));
        batch.push(result.stats);
    }
    let peak = memory();
    Ok(json!({
        "status": "complete",
        "steps": data.steps,
        "inputs": data.prompts.iter().map(Vec::len).collect::<Vec<_>>(),
        "single": single,
        "batch": batch,
        "one_model_process": true,
        "physical_peak_bytes": peak[3],
        "mlx_peak_bytes": peak[6],
        "swap_used_before_bytes": baseline_memory[13],
        "swap_used_after_bytes": peak[13],
    }))
}

fn main() -> ExitCode {
    match run() {
        Ok(report) => {
            println!("{report}");
            ExitCode::SUCCESS
        }
        Err(stage) => {
            println!("{}", json!({"status":"error","stage":stage}));
            ExitCode::FAILURE
        }
    }
}
