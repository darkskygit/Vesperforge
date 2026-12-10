use std::{
    env, fs,
    io::{self, Read},
    path::PathBuf,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    },
    thread,
    time::{Duration, Instant},
};

use serde_json::{Value, json};
use tokenizers::Tokenizer;
use vesperforge::{
    bench_memory::Memory,
    text::{TextError, TextModel},
};

const SAMPLE_INTERVAL: Duration = Duration::from_millis(250);
const REPORT_INTERVAL: Duration = Duration::from_secs(5);

struct Args {
    model: PathBuf,
    file: Option<PathBuf>,
    ids: bool,
    decode: usize,
    cache_limit: Option<u64>,
}

enum Command {
    Version,
    Run(Args),
}

#[derive(Debug)]
enum Failure {
    Fixed(&'static str),
    Model(TextError),
    Interrupted,
}

unsafe extern "C" {
    fn vf_bench_set_cache_limit(limit: u64) -> bool;
}

struct Progress {
    phase: AtomicUsize,
    done: AtomicUsize,
    total: AtomicUsize,
    stop: AtomicBool,
}

impl Progress {
    fn start(&self, phase: usize, total: usize) {
        self.done.store(0, Relaxed);
        self.total.store(total, Relaxed);
        self.phase.store(phase, Relaxed);
    }
}

fn emit(row: Value) {
    println!("{row}");
}

fn monitor(progress: &Progress) -> Value {
    let started = Instant::now();
    let mut reported = started;
    let mut last_phase = usize::MAX;
    let mut last_done = 0;
    let mut metal_peak = 0;
    let mut footprint_peak = 0;
    let mut rss_peak = 0;
    let mut mlx_peak = 0;
    let mut swap_peak = 0;
    let mut pressure_peak = 0;
    let mut initial = None;
    let mut samples = 0;
    loop {
        let memory = Memory::sample();
        let first = *initial.get_or_insert(memory);
        let now = Instant::now();
        let phase = progress.phase.load(Relaxed);
        let done = progress.done.load(Relaxed);
        let total = progress.total.load(Relaxed);
        let stopped = progress.stop.load(Relaxed);
        metal_peak = metal_peak.max(memory.metal_allocated_bytes);
        rss_peak = rss_peak.max(memory.rss_peak_bytes.max(memory.rss_bytes));
        footprint_peak =
            footprint_peak.max(memory.footprint_peak_bytes.max(memory.footprint_bytes));
        mlx_peak = mlx_peak.max(memory.mlx_peak_bytes);
        swap_peak = swap_peak.max(memory.system_swap_used_bytes);
        pressure_peak = pressure_peak.max(memory.system_pressure_level);
        samples += 1;
        if phase != last_phase || now.duration_since(reported) >= REPORT_INTERVAL || stopped {
            let rate = if phase == last_phase && done > last_done {
                Some((done - last_done) as f64 / now.duration_since(reported).as_secs_f64())
            } else {
                None
            };
            let peak = json!({
                "rss_peak_bytes": rss_peak,
                "footprint_peak_bytes": footprint_peak,
                "metal_sampled_peak_bytes": metal_peak,
                "mlx_peak_bytes": mlx_peak,
                "system_swap_used_peak_bytes": swap_peak,
                "system_pressure_peak": pressure_peak,
                "system_page_ins_delta": memory.system_page_ins.saturating_sub(first.system_page_ins),
                "system_page_outs_delta": memory.system_page_outs.saturating_sub(first.system_page_outs),
                "system_swap_ins_delta": memory.system_swap_ins.saturating_sub(first.system_swap_ins),
                "system_swap_outs_delta": memory.system_swap_outs.saturating_sub(first.system_swap_outs),
                "samples": samples,
                "sample_interval_ms": SAMPLE_INTERVAL.as_millis(),
            });
            emit(json!({
                "event": "progress",
                "phase": (["input", "load", "prefill", "decode", "done"][phase]),
                "elapsed_s": now.duration_since(started).as_secs_f64(),
                "tokens_done": done,
                "tokens_total": total,
                "recent_tok_s": rate,
                "eta_s": rate.map(|rate| total.saturating_sub(done) as f64 / rate),
                "memory": memory,
                "peak": peak,
            }));
            if stopped {
                return peak;
            }
            last_phase = phase;
            last_done = done;
            reported = now;
        }
        thread::park_timeout(SAMPLE_INTERVAL);
    }
}

fn arguments() -> Result<Command, Failure> {
    arguments_from(env::args_os().skip(1))
}

fn arguments_from(args: impl IntoIterator<Item = std::ffi::OsString>) -> Result<Command, Failure> {
    let mut model = None;
    let mut file = None;
    let mut ids = false;
    let mut decode = 512;
    let mut cache_limit = None;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(Failure::Fixed("missing_option_value"));
        match arg.to_str() {
            Some("-V" | "--version") => return Ok(Command::Version),
            Some("--model") => model = Some(PathBuf::from(value()?)),
            Some("--file") => {
                let path = value()?;
                file = (path != "-").then(|| PathBuf::from(path));
            }
            Some("--format") => {
                ids = match value()?.to_str() {
                    Some("ids") => true,
                    Some("text") => false,
                    _ => return Err(Failure::Fixed("unknown_input_format")),
                }
            }
            Some("--mlx-cache-gib") => {
                cache_limit = Some(
                    value()?
                        .to_str()
                        .and_then(|n| n.parse::<u64>().ok())
                        .filter(|n| (1..=128).contains(n))
                        .map(|gib| gib << 30)
                        .ok_or(Failure::Fixed("invalid_cache_limit_gib"))?,
                );
            }
            Some("--decode") => {
                decode = value()?
                    .to_str()
                    .and_then(|n| n.parse().ok())
                    .filter(|n| *n > 0)
                    .ok_or(Failure::Fixed("invalid_decode_count"))?;
            }
            _ => return Err(Failure::Fixed("unknown_option")),
        }
    }
    let model = model.ok_or(Failure::Fixed("missing_model"))?;
    Ok(Command::Run(Args {
        model,
        file,
        ids,
        decode,
        cache_limit,
    }))
}

fn read_ids(args: &Args) -> Result<(Vec<u32>, Option<usize>), Failure> {
    let bytes = if let Some(path) = &args.file {
        fs::read(path)
    } else {
        let mut bytes = Vec::new();
        io::stdin().lock().read_to_end(&mut bytes).map(|_| bytes)
    }
    .map_err(|_| Failure::Fixed("input_read_failed"))?;

    if args.ids {
        #[derive(serde::Deserialize)]
        #[serde(untagged)]
        enum Input {
            Existing {
                target: Option<usize>,
                prompt_ids: Vec<u32>,
            },
            Ids(Vec<u32>),
        }
        return match serde_json::from_slice(&bytes) {
            Ok(Input::Existing { target, prompt_ids }) => Ok((prompt_ids, target)),
            Ok(Input::Ids(ids)) => Ok((ids, None)),
            Err(_) => Err(Failure::Fixed("invalid_token_id_input")),
        };
    }
    let text = String::from_utf8(bytes).map_err(|_| Failure::Fixed("input_is_not_utf8"))?;
    let tokenizer = Tokenizer::from_file(args.model.join("tokenizer.json"))
        .map_err(|_| Failure::Fixed("tokenizer_load_failed"))?;
    let encoded = tokenizer
        .encode(text, false)
        .map_err(|_| Failure::Fixed("tokenization_failed"))?;
    Ok((encoded.get_ids().to_vec(), None))
}

fn benchmark(args: &Args, progress: &Progress) -> Result<Value, Failure> {
    let (ids, target) = read_ids(args)?;
    let context = ids
        .len()
        .checked_add(args.decode)
        .ok_or(Failure::Fixed("context_count_overflow"))?;
    let checkpoint_context = fs::File::open(args.model.join("config.json"))
        .ok()
        .and_then(|file| serde_json::from_reader::<_, Value>(file).ok())
        .and_then(|cfg| cfg["text_config"]["max_position_embeddings"].as_u64());
    emit(json!({
        "event": "admission",
        "corpus_target": target,
        "prompt_tokens": ids.len(),
        "decode_steps": args.decode,
        "requested_context": context,
        "mlx_cache_limit_bytes": args.cache_limit,
        "checkpoint_context": checkpoint_context,
        "input_format": if args.ids { "ids" } else { "text" },
    }));
    progress.start(1, 0);
    let load_started = Instant::now();
    if let Some(limit) = args.cache_limit {
        if !unsafe { vf_bench_set_cache_limit(limit) } {
            return Err(Failure::Fixed("mlx_cache_limit_failed"));
        }
    }
    let model = TextModel::load(&args.model).map_err(Failure::Model)?;
    let mut session = model.session(context).map_err(Failure::Model)?;
    let load_seconds = load_started.elapsed().as_secs_f64();
    progress.start(2, ids.len());
    let prefill_started = Instant::now();
    let mut next = session
        .prefill_with_progress(&ids, |tokens| progress.done.store(tokens, Relaxed))
        .map_err(Failure::Model)?
        .token_id;
    let prefill_seconds = prefill_started.elapsed().as_secs_f64();
    emit(json!({
        "event": "prefill_complete",
        "prompt_tokens": ids.len(),
        "load_seconds": load_seconds,
        "pp_seconds": prefill_seconds,
        "pp_tok_s": ids.len() as f64 / prefill_seconds,
    }));
    progress.start(3, args.decode);
    let decode_started = Instant::now();
    for step in 0..args.decode {
        vesperforge::signal::check().map_err(|_| Failure::Interrupted)?;
        next = session.decode_greedy(next).map_err(Failure::Model)?;
        progress.done.store(step + 1, Relaxed);
    }
    let decode_seconds = decode_started.elapsed().as_secs_f64();
    let memory = Memory::sample();
    progress.start(4, args.decode);
    progress.done.store(args.decode, Relaxed);
    Ok(json!({
        "status": "complete",
        "prompt_tokens": ids.len(),
        "decode_steps": args.decode,
        "load_seconds": load_seconds,
        "pp_seconds": prefill_seconds,
        "pp_tok_s": ids.len() as f64 / prefill_seconds,
        "tg_seconds": decode_seconds,
        "tg_tok_s": args.decode as f64 / decode_seconds,
        "memory_before_release": memory,
    }))
}

fn error_code(error: Failure) -> Value {
    match error {
        Failure::Fixed(code) => json!({"code": code}),
        Failure::Interrupted => json!({"code": "interrupted"}),
        Failure::Model(err) => {
            let reason = err.to_string();
            if reason == "unsupported Flash-Next checkpoint geometry" {
                json!({"code": "unsupported_checkpoint_geometry", "message": reason})
            } else if let Some(limit) = reason
                .strip_prefix("context length must be within 1..=")
                .and_then(|limit| limit.parse::<usize>().ok())
            {
                json!({"code": "context_limit", "maximum_context": limit})
            } else if reason == "non-finite text logits" {
                json!({"code": "non_finite_logits"})
            } else if reason.to_ascii_lowercase().contains("out of memory") {
                json!({"code": "out_of_memory"})
            } else {
                json!({"code": "text_runtime_error"})
            }
        }
    }
}

fn main() -> ExitCode {
    vesperforge::signal::install();
    std::panic::set_hook(Box::new(|_| {
        eprintln!("{{\"event\":\"error\",\"code\":\"benchmark_panic\"}}");
    }));
    let args = match arguments() {
        Ok(Command::Version) => {
            println!("vesperforge-bench {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        Ok(Command::Run(args)) => args,
        Err(error) => {
            emit(json!({"event": "result", "status": "failed", "error": error_code(error)}));
            return ExitCode::FAILURE;
        }
    };
    let progress = Arc::new(Progress {
        phase: 0.into(),
        done: 0.into(),
        total: 0.into(),
        stop: false.into(),
    });
    let observer = Arc::clone(&progress);
    let samples = thread::spawn(move || monitor(&observer));
    let result = benchmark(&args, &progress);
    progress.stop.store(true, Relaxed);
    samples.thread().unpark();
    let peak = samples.join().unwrap_or(Value::Null);
    match result {
        Ok(data) => {
            emit(json!({"event": "result", "metrics": data, "peak": peak}));
            ExitCode::SUCCESS
        }
        Err(Failure::Interrupted) => {
            emit(
                json!({"event": "result", "status": "failed", "error": error_code(Failure::Interrupted), "peak": peak}),
            );
            ExitCode::from(130)
        }
        Err(error) => {
            let code = if vesperforge::signal::interrupted() {
                ExitCode::from(130)
            } else {
                ExitCode::FAILURE
            };
            emit(
                json!({"event": "result", "status": "failed", "error": error_code(error), "peak": peak}),
            );
            code
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_version_flags_without_model() {
        assert!(matches!(
            arguments_from(["-V".into()]).unwrap(),
            Command::Version
        ));
        assert!(matches!(
            arguments_from(["--version".into()]).unwrap(),
            Command::Version
        ));
    }
}
