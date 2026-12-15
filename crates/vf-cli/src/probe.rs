//! `vesperforge probe`: kernel, hardware and fixed model measurements.
//!
//! The command runs a fixed list of cases in worker processes, checks each result against a
//! reference before it times it, and writes one JSON document (`docs/probe.md`).

mod catalog;
mod host;
mod model;
mod report;
mod runner;

use std::ffi::OsString;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};

use catalog::{Group, HOT_ROUNDS, PROTOCOL};
use runner::{Outcome, Runner, Status};

const HELP: &str = "Usage: vesperforge probe [--out PATH]
       vesperforge probe --list
       vesperforge probe --model PATH [--out PATH]
       vesperforge probe --only ID [--only ID ...] [--out PATH]
       vesperforge probe compare RESULT.json RESULT.json [...] [--out PATH]

Measures memory bandwidth, GEMM, quantized and attention kernels of this Mac with
synthetic data, and writes one JSON result. Every case checks its output against a
reference before it is timed. The run stops a case that makes the host swap.

Options:
      --model PATH Measure a local model through the single-stream CLI batch path
      --out PATH   Write the result (or the comparison) to PATH
      --list       List the case ids with an estimated time and exit
      --only ID    Run only this case id, or every id that starts with ID when ID
                   ends in '.' (repeatable). For reruns of single cases.
  -h, --help       Show this help

compare reads two or more results and writes a Markdown table of the changes
relative to the first one.";

enum Command {
    Run {
        only: Vec<String>,
        out: Option<PathBuf>,
    },
    List,
    Model { path: PathBuf, out: Option<PathBuf> },
    WorkerModel(PathBuf),
    Compare {
        inputs: Vec<PathBuf>,
        out: Option<PathBuf>,
    },
    Help,
    WorkerDevice,
    Worker(Vec<String>),
}

fn parse(args: Vec<OsString>) -> Result<Command, String> {
    let args: Vec<String> = args
        .into_iter()
        .map(|a| {
            a.into_string()
                .map_err(|_| "arguments must be UTF-8".to_owned())
        })
        .collect::<Result<_, _>>()?;
    match args.first().map(String::as_str) {
        Some("--worker-model") if args.len() == 2 => {
            return Ok(Command::WorkerModel(PathBuf::from(&args[1])));
        }
        Some("--worker-device") => return Ok(Command::WorkerDevice),
        Some("--worker") => return Ok(Command::Worker(args[1..].to_vec())),
        Some("compare") => {
            let mut inputs = Vec::new();
            let mut out = None;
            let mut rest = args[1..].iter();
            while let Some(arg) = rest.next() {
                match arg.as_str() {
                    "--out" => out = Some(PathBuf::from(rest.next().ok_or("--out needs a path")?)),
                    "-h" | "--help" => return Ok(Command::Help),
                    flag if flag.starts_with('-') => {
                        return Err(format!("unknown option {flag} for compare"));
                    }
                    path => inputs.push(PathBuf::from(path)),
                }
            }
            if inputs.len() < 2 {
                return Err("compare needs two or more result files".into());
            }
            return Ok(Command::Compare { inputs, out });
        }
        _ => {}
    }
    let mut only = Vec::new();
    let mut out = None;
    let mut list = false;
    let mut model = None;
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        match arg.as_str() {
            "--only" => only.push(rest.next().ok_or("--only needs a case id")?.clone()),
            "--out" => out = Some(PathBuf::from(rest.next().ok_or("--out needs a path")?)),
            "--list" => list = true,
            "--model" => {
                if model.is_some() {
                    return Err("--model accepts one path".into());
                }
                let path = rest.next().filter(|path| !path.starts_with("--")).ok_or("--model needs a path")?;
                model = Some(PathBuf::from(path));
            }
            "-h" | "--help" => return Ok(Command::Help),
            other => {
                return Err(format!(
                    "unknown argument {other}. See vesperforge probe --help."
                ));
            }
        }
    }
    if list {
        return if only.is_empty() && out.is_none() && model.is_none() {
            Ok(Command::List)
        } else {
            Err("--list takes no other options".into())
        };
    }
    if let Some(path) = model {
        if !only.is_empty() {
            return Err("--model cannot be combined with --only".into());
        }
        return Ok(Command::Model { path, out });
    }
    Ok(Command::Run { only, out })
}

/// Matches `--only` values: exact ids, or prefixes that end in '.'.
fn selector(only: &[String], groups: &[Group]) -> Result<impl Fn(&str) -> bool + use<>, String> {
    let ids: Vec<&str> = groups
        .iter()
        .flat_map(|g| g.cases.iter().map(|c| c.id.as_str()))
        .collect();
    for value in only {
        let known = if value.ends_with('.') {
            ids.iter().any(|id| id.starts_with(value.as_str()))
        } else {
            ids.contains(&value.as_str())
        };
        if !known {
            return Err(format!(
                "no case matches --only {value}. See vesperforge probe --list."
            ));
        }
    }
    let only = only.to_vec();
    Ok(move |id: &str| {
        only.is_empty()
            || only.iter().any(|v| {
                if v.ends_with('.') {
                    id.starts_with(v.as_str())
                } else {
                    id == v
                }
            })
    })
}

fn list(groups: &[Group]) -> String {
    let mut out = String::new();
    let mut total = 0;
    for group in groups {
        for case in &group.cases {
            let estimate = group.case_estimate_ns(case);
            total += estimate;
            out.push_str(&format!(
                "{:<64} {:>7.1} s {:>7} MiB\n",
                case.id,
                estimate as f64 / 1e9,
                group.memory_bytes >> 20
            ));
        }
    }
    let cases: usize = groups.iter().map(|g| g.cases.len()).sum();
    let starts = groups.len() as f64 * 0.4;
    out.push_str(&format!(
        "{cases} cases in {} worker groups, about {:.0} minutes on a small GPU. The memory column is the group's estimate.\n",
        groups.len(),
        (total as f64 / 1e9 + starts) / 60.0
    ));
    out
}

/// Days since 1970-01-01 to a civil date.
fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(month <= 2), month, day)
}

fn timestamp(seconds: u64) -> String {
    let (y, m, d) = civil((seconds / 86_400) as i64);
    let s = seconds % 86_400;
    format!(
        "{y:04}{m:02}{d:02}T{:02}{:02}{:02}Z",
        s / 3600,
        s / 60 % 60,
        s % 60
    )
}

fn slug(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_matches('-').to_owned()
}

fn write_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let temporary = path.with_file_name(format!(".{name}.partial"));
    fs::write(&temporary, text)?;
    fs::rename(&temporary, path)
}

fn run(only: &[String], out: Option<PathBuf>) -> Result<bool, String> {
    let groups = catalog::groups();
    let keep = selector(only, &groups)?;
    let plan = runner::plan(&groups, keep);
    let cleared = runner::routing_environment();
    let gpu = runner::query_gpu(&cleared)?;
    if !gpu.metal() {
        return Err("no Metal GPU is available".into());
    }
    let host = host::describe(&gpu);
    let ram = host.get("ram_bytes").and_then(Value::as_u64).unwrap_or(0);
    let metal = host
        .get("metal_limit_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(ram);
    // Each group may use 25% of the host memory and 65% of the Metal working set.
    let budget = (ram / 4).min(metal * 13 / 20);
    let started = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let path = out.unwrap_or_else(|| {
        let chip = host.get("chip").and_then(Value::as_str).unwrap_or("mac");
        PathBuf::from(format!(
            "vesperforge-probe-{}-{}.json",
            slug(chip),
            timestamp(started)
        ))
    });

    let cases: usize = plan.values().map(Vec::len).sum();
    let estimate: u64 = plan.keys().map(|&g| groups[g].estimate_ns()).sum();
    if let Some(banner) = report::virtual_banner(&host) {
        eprintln!("{banner}");
    }
    eprintln!(
        "vesperforge probe: {cases} cases in {} groups, about {:.1} minutes, {:.1} GiB per group",
        plan.len(),
        estimate as f64 / 60e9,
        budget as f64 / (1u64 << 30) as f64
    );
    if !cleared.is_empty() {
        eprintln!(
            "vesperforge probe: workers run without {}",
            cleared.join(", ")
        );
    }

    let clock = Instant::now();
    let mut runner = Runner::new(budget, cleared.clone());
    let mut results: Vec<(&catalog::Case, Outcome, u64)> = Vec::new();
    for (step, (&g, selected)) in plan.iter().enumerate() {
        let group = &groups[g];
        let watch = Instant::now();
        let outcomes = runner.run(g, group, selected);
        let ok = outcomes.iter().filter(|o| o.status == Status::Ok).count();
        let failed = outcomes
            .iter()
            .filter(|o| matches!(o.status, Status::Failed(_)))
            .count();
        eprintln!(
            "[{}/{}] {} {:?}: ok {ok}, skipped {}, failed {failed} ({:.1} s)",
            step + 1,
            plan.len(),
            group.kind,
            group.args,
            outcomes.len() - ok - failed,
            watch.elapsed().as_secs_f64()
        );
        for (&c, outcome) in selected.iter().zip(outcomes) {
            results.push((&group.cases[c], outcome, group.memory_bytes));
        }
    }
    let end = host::counters();
    let pairs: Vec<(&catalog::Case, &Outcome)> = results.iter().map(|(c, o, _)| (*c, o)).collect();
    let roofs = report::roofs(&pairs);
    let kernels: Vec<Value> = results
        .iter()
        .map(|(c, o, memory)| report::kernel_entry(c, o, *memory, &roofs))
        .collect();
    let summary: Map<String, Value> = results
        .iter()
        .filter(|(_, o, _)| o.status == Status::Ok)
        .filter_map(|(c, o, _)| Some((c.id.clone(), report::summary_entry(&o.hot_ns)?)))
        .collect();
    let details: Vec<(String, String)> = results
        .iter()
        .filter(|(_, o, _)| matches!(o.status, Status::Failed(_)))
        .map(|(c, o, _)| (c.id.clone(), o.detail.clone()))
        .collect();
    let counts = report::counts(&kernels);

    let mut tool = Map::new();
    tool.insert("version".into(), json!(env!("CARGO_PKG_VERSION")));
    if let Some(commit) = option_env!("VF_COMMIT").filter(|c| !c.is_empty()) {
        tool.insert("commit".into(), json!(commit));
    }
    if let Some(mlx) = gpu.get("mlx_version") {
        tool.insert("mlx_version".into(), json!(mlx));
    }
    let start = runner.start;
    let sampled = start.complete && end.complete && !runner.sampling_failed;
    let mut guard = Map::new();
    guard.insert("sampling_failed".into(), json!(!sampled));
    if start.complete && end.complete {
        guard.insert("swap_start_bytes".into(), json!(start.swap_used_bytes));
        guard.insert("swap_end_bytes".into(), json!(end.swap_used_bytes));
        guard.insert(
            "swap_peak_increase_bytes".into(),
            json!(runner.swap_peak_bytes.saturating_sub(start.swap_used_bytes)),
        );
        guard.insert(
            "swapout_pages_delta".into(),
            json!(end.swapout_pages.saturating_sub(start.swapout_pages)),
        );
        guard.insert(
            "compressed_pages_start".into(),
            json!(start.compressed_pages),
        );
        guard.insert("compressed_pages_end".into(), json!(end.compressed_pages));
    }
    if runner.phys_peak_bytes > 0 {
        guard.insert("peak_phys_bytes".into(), json!(runner.phys_peak_bytes));
    }
    if runner.mlx_peak_bytes > 0 {
        guard.insert("mlx_peak_bytes".into(), json!(runner.mlx_peak_bytes));
    }
    guard.insert(
        "aborts".into(),
        runner
            .aborts
            .iter()
            .map(|a| json!({ "kind": a.kind, "reason": a.reason }))
            .collect(),
    );
    let document = json!({
        "schema": report::SCHEMA,
        "protocol": PROTOCOL,
        "scope": report::SCOPE,
        "tool": tool,
        "host": host,
        "guard": guard,
        "kernel_run": {
            "warmup_rounds": 1,
            "hot_rounds": HOT_ROUNDS,
            "order": "alternating",
            "selection": if only.is_empty() { "all" } else { "only" },
            "budget_bytes": budget,
            "started_unix_s": started,
            "duration_ns": clock.elapsed().as_nanos() as u64,
            "planned": counts.planned,
            "ok": counts.ok,
            "skipped": counts.skipped,
            "failed": counts.failed,
            "roofs": roofs,
            "cleared_environment_count": cleared.len(),
        },
        "kernels": kernels,
        "summary": summary,
    });
    let text = serde_json::to_string_pretty(&document).map_err(|e| e.to_string())? + "\n";
    write_atomic(&path, &text).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    print!(
        "{}",
        report::summary(&document, &details, &path.display().to_string())
    );
    Ok(counts.failed == 0 && runner.aborts.is_empty())
}

fn compare(inputs: &[PathBuf], out: Option<PathBuf>) -> Result<(), String> {
    let mut documents = Vec::new();
    for path in inputs {
        let text =
            fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let value: Value = serde_json::from_str(&text)
            .map_err(|e| format!("{} is not JSON: {e}", path.display()))?;
        if value["schema"].as_str() != Some(report::SCHEMA) {
            return Err(format!(
                "{} is not a {} document",
                path.display(),
                report::SCHEMA
            ));
        }
        let name = path.file_name().map_or_else(
            || path.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        documents.push((name, value));
    }
    let text = report::compare(&documents);
    match out {
        Some(path) => {
            write_atomic(&path, &text).map_err(|e| format!("cannot write {}: {e}", path.display()))
        }
        None => std::io::stdout()
            .write_all(text.as_bytes())
            .map_err(|e| e.to_string()),
    }
}

/// Entry point for `vesperforge probe ARGS`.
pub fn main(args: Vec<OsString>) -> ExitCode {
    let command = match parse(args) {
        Ok(command) => command,
        Err(error) => {
            eprintln!("vesperforge probe: {error}");
            return ExitCode::from(2);
        }
    };
    let result = match command {
        Command::Help => {
            println!("{HELP}");
            Ok(true)
        }
        Command::List => {
            print!("{}", list(&catalog::groups()));
            Ok(true)
        }
        Command::Compare { inputs, out } => compare(&inputs, out).map(|()| true),
        Command::Run { only, out } => run(&only, out),
        Command::Model { path, out } => model::run(path, out),
        Command::WorkerModel(path) => return model::worker(path),
        Command::WorkerDevice => return ExitCode::from(runner::worker_device().clamp(0, 255) as u8),
        Command::Worker(args) => {
            return ExitCode::from(
                runner::worker_run(&catalog::groups(), &args).clamp(0, 255) as u8
            );
        }
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("vesperforge probe: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<OsString> {
        list.iter().map(OsString::from).collect()
    }

    #[test]
    fn unknown_arguments_are_rejected() {
        let error = parse(args(&["--draft-model", "x"])).err().unwrap();
        assert!(error.contains("unknown argument --draft-model"), "{error}");
    }

    #[test]
    fn model_probe_accepts_one_path_and_output() {
        assert!(matches!(
            parse(args(&["--model", "local", "--out", "result.json"])),
            Ok(Command::Model { path, out: Some(out) })
                if path == Path::new("local") && out == Path::new("result.json")
        ));
        for flags in [
            &["--model"][..], &["--model", "x", "--model", "y"],
            &["--model", "x", "--list"], &["--model", "x", "--only", "test"],
        ] {
            assert!(parse(args(flags)).is_err());
        }
    }

    #[test]
    fn only_accepts_ids_and_dotted_prefixes_and_rejects_unknown_values() {
        let groups = catalog::groups();
        let keep = selector(
            &["qsa.attn.".to_owned(), "hw.gemm.bf16.n4096.v1".to_owned()],
            &groups,
        )
        .ok()
        .unwrap();
        assert!(keep("qsa.attn.metal.h24.m2048.kv8192.v1"));
        assert!(keep("hw.gemm.bf16.n4096.v1"));
        assert!(!keep("hw.gemm.bf16.n2048.v1"));
        assert!(selector(&["qsa.atn".to_owned()], &groups).is_err());
        assert!(matches!(parse(args(&[])), Ok(Command::Run { .. })));
        assert!(parse(args(&["compare", "a.json"])).is_err());
    }

    #[test]
    fn utc_timestamp_and_chip_slug_format() {
        assert_eq!(timestamp(0), "19700101T000000Z");
        assert_eq!(timestamp(1_797_100_797), "20261212T183957Z");
        assert_eq!(slug("Apple M4 Max (Virtual)"), "apple-m4-max-virtual");
    }

    #[test]
    fn list_has_one_line_per_case_and_a_total() {
        let groups = catalog::groups();
        let text = list(&groups);
        let cases: usize = groups.iter().map(|g| g.cases.len()).sum();
        assert_eq!(text.lines().count(), cases + 1);
    }
}
