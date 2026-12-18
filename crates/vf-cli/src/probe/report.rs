//! The result document, its terminal summary and the comparison of several results.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde_json::{Map, Value, json};

use super::catalog::{Case, Metric};
use super::runner::{Check, Outcome, Status};

/// Schema of the whole document.
pub const SCHEMA: &str = "vesperforge.measure/1";
/// The path this report describes: kernels on synthetic data, no model.
pub const SCOPE: &str = "kernels-only";
/// A sample set is unstable when its MAD exceeds this share of the median.
const UNSTABLE_MAD_RATIO: f64 = 0.05;
/// A sample set is unstable when its slowest sample exceeds the fastest by this factor.
const UNSTABLE_SPREAD: f64 = 1.5;

/// Median, MAD and range of a sample set, all in the samples' unit.
#[derive(Debug, PartialEq)]
pub struct Stats {
    pub median: f64,
    pub mad: f64,
    pub range: f64,
    pub unstable: bool,
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

pub fn stats(samples: &[f64]) -> Option<Stats> {
    if samples.is_empty() {
        return None;
    }
    let mut values = samples.to_vec();
    let mid = median(&mut values);
    let mut deviations: Vec<f64> = samples.iter().map(|x| (x - mid).abs()).collect();
    let mad = median(&mut deviations);
    let (low, high) = (values[0], values[values.len() - 1]);
    Some(Stats {
        median: mid,
        mad,
        range: high - low,
        unstable: mad > UNSTABLE_MAD_RATIO * mid || high > UNSTABLE_SPREAD * low,
    })
}

/// The `summary` entry of one sample set in nanoseconds.
pub fn summary_entry(samples_ns: &[f64]) -> Option<Value> {
    let s = stats(samples_ns)?;
    let samples: Vec<u64> = samples_ns.iter().map(|x| x.round() as u64).collect();
    Some(json!({
        "unit": "ns",
        "samples": samples,
        "median": s.median.round() as u64,
        "mad": s.mad.round() as u64,
        "range": s.range.round() as u64,
        "unstable": s.unstable,
    }))
}

/// Rate of a case in its own unit per second.
fn rate(case: &Case, median_ns: f64) -> Option<f64> {
    let seconds = median_ns / 1e9;
    match case.metric {
        Metric::Bandwidth if case.bytes > 0 => Some(case.bytes as f64 / seconds),
        Metric::Compute if case.flops > 0 => Some(case.flops as f64 / seconds),
        _ => None,
    }
}

/// Same-host rulers: the best large-buffer read and the best BF16 GEMM.
pub fn roofs(results: &[(&Case, &Outcome)]) -> Map<String, Value> {
    let best = |prefixes: &[&str]| {
        results
            .iter()
            .filter(|(case, outcome)| {
                outcome.status == Status::Ok && prefixes.iter().any(|p| case.id.starts_with(p))
            })
            .filter_map(|(case, outcome)| rate(case, stats(&outcome.hot_ns)?.median))
            .fold(None, |best: Option<f64>, rate| {
                Some(best.map_or(rate, |b| b.max(rate)))
            })
    };
    let mut roofs = Map::new();
    if let Some(read) = best(&[
        "hw.read.f32.256mib.",
        "hw.read.f32.1024mib.",
        "hw.read.f32.4096mib.",
    ]) {
        roofs.insert("read_bytes_per_s".into(), json!(read.round()));
    }
    if let Some(gemm) = best(&["hw.gemm.bf16."]) {
        roofs.insert("bf16_flops_per_s".into(), json!(gemm.round()));
    }
    roofs
}

fn check_value(check: &Check) -> Value {
    let finite = |x: f64| if x.is_finite() { json!(x) } else { Value::Null };
    json!({
        "finite": check.finite,
        "max_abs": finite(check.max_abs),
        "max_ref_abs": finite(check.max_ref_abs),
        "bit_diff_count": check.bit_diff_count,
        "elements": check.elements,
        "reference_elements": check.reference_elements,
        "passed": check.passed,
    })
}

/// One entry of the `kernels` array. Timing samples go to `summary` under the same id.
pub fn kernel_entry(
    case: &Case,
    outcome: &Outcome,
    memory_estimate_bytes: u64,
    roofs: &Map<String, Value>,
) -> Value {
    let mut entry = Map::new();
    entry.insert("id".into(), json!(case.id));
    entry.insert("route".into(), json!(case.route));
    entry.insert("shape".into(), Value::Object(case.shape.clone()));
    match outcome.status {
        Status::Ok => {
            entry.insert("status".into(), json!("ok"));
        }
        Status::Skipped(reason) => {
            entry.insert("status".into(), json!("skipped"));
            entry.insert("reason".into(), json!(reason));
        }
        Status::Failed(reason) => {
            entry.insert("status".into(), json!("failed"));
            entry.insert("reason".into(), json!(reason));
        }
    }
    entry.insert("memory_estimate_bytes".into(), json!(memory_estimate_bytes));
    if case.bytes > 0 {
        entry.insert("bytes".into(), json!(case.bytes));
    }
    if case.flops > 0 {
        entry.insert("flops".into(), json!(case.flops));
    }
    if let Some(first) = outcome.first_ns {
        entry.insert("first_ns".into(), json!(first.round() as u64));
    }
    if let Some(check) = &outcome.check {
        entry.insert("check".into(), check_value(check));
    }
    if outcome.group_aborted {
        entry.insert("group_aborted".into(), json!(true));
    }
    if !outcome.metrics.is_empty() {
        entry.insert("metrics".into(), json!(outcome.metrics));
    }
    if outcome.worker_mlx_peak_bytes > 0 {
        entry.insert(
            "worker_mlx_peak_bytes".into(),
            json!(outcome.worker_mlx_peak_bytes),
        );
    }
    if outcome.status == Status::Ok
        && let Some(s) = stats(&outcome.hot_ns)
        && let Some(rate) = rate(case, s.median)
    {
        entry.insert(format!("rate_{}", case.metric.name()), json!(rate.round()));
        let roof = match case.metric {
            Metric::Bandwidth => roofs.get("read_bytes_per_s"),
            Metric::Compute => roofs.get("bf16_flops_per_s"),
            Metric::Latency => None,
        };
        if let Some(roof) = roof.and_then(Value::as_f64).filter(|&r| r > 0.0) {
            entry.insert("roof_ratio".into(), json!(rate / roof));
        }
    }
    Value::Object(entry)
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct Counts {
    pub planned: usize,
    pub ok: usize,
    pub skipped: usize,
    pub failed: usize,
}

pub fn counts(kernels: &[Value]) -> Counts {
    let mut counts = Counts {
        planned: kernels.len(),
        ..Counts::default()
    };
    for kernel in kernels {
        match kernel["status"].as_str() {
            Some("ok") => counts.ok += 1,
            Some("skipped") => counts.skipped += 1,
            _ => counts.failed += 1,
        }
    }
    counts
}

fn area(id: &str) -> &str {
    id.split('.').next().unwrap_or(id)
}

fn time_text(ns: f64) -> String {
    if ns >= 1e6 {
        format!("{:.3} ms", ns / 1e6)
    } else {
        format!("{:.1} us", ns / 1e3)
    }
}

fn rate_text(kernel: &Value) -> String {
    if let Some(rate) = kernel["rate_bytes_per_s"].as_f64() {
        format!("{:.1} GB/s", rate / 1e9)
    } else if let Some(rate) = kernel["rate_flops_per_s"].as_f64() {
        format!("{:.2} TFLOP/s", rate / 1e12)
    } else {
        String::new()
    }
}

/// Banner for a virtual GPU, where numbers only show direction.
pub fn virtual_banner(host: &Map<String, Value>) -> Option<String> {
    (host.get("virtual_gpu") == Some(&json!(true))).then(|| {
        format!(
            "NOTE: {} is a virtual GPU. Use these numbers for direction only.",
            host.get("gpu_name")
                .and_then(Value::as_str)
                .unwrap_or("This GPU")
        )
    })
}

/// Headline cases shown in the terminal when they ran.
const HEADLINES: [(&str, &str); 12] = [
    ("hw.read.f32.1024mib.v1", "read 1 GiB"),
    ("hw.copy.f32.1024mib.v1", "read and write 1 GiB"),
    ("hw.gemm.bf16.n4096.v1", "BF16 GEMM 4096"),
    ("hw.nax41.int8.tgsram.sg4.bk64.n4096.v1", "NAX41 INT8 TG-SRAM 4096"),
    ("hw.nax41.fp8.tgsram.sg4.bk64.n4096.v1", "NAX41 FP8 TG-SRAM 4096"),
    ("hw.qmm.bf16.n8192.k2048.g64b4.m1.v1", "4-bit QMV 8192x2048"),
    ("hw.sched.fence.v1", "tiny kernel with fence"),
    (
        "qsa.attn.metal.h16.m2048.kv8192.v1",
        "QSA attention 16 heads",
    ),
    (
        "qsa.attn.metal.h24.m2048.kv8192.v1",
        "QSA attention 24 heads",
    ),
    (
        "qsa.attn.nax.h24.m2048.kv8192.v1",
        "QSA NAX attention 24 heads",
    ),
    ("moe.decode.vf.g32b4.m1.v1", "fused MoE decode, 1 row"),
    ("qmv.row.vf.g64b4.m2.v1", "row-exact QMV, 2 rows"),
];

/// The terminal summary. `details` holds error text of failed cases, which the file omits.
pub fn summary(document: &Value, details: &[(String, String)], path: &str) -> String {
    let mut out = String::new();
    let tool = &document["tool"];
    let host = document["host"].as_object().cloned().unwrap_or_default();
    let _ = writeln!(
        out,
        "vesperforge probe {} ({}), MLX {}, protocol {}",
        tool["version"].as_str().unwrap_or("?"),
        tool["commit"].as_str().unwrap_or("unknown commit"),
        tool["mlx_version"].as_str().unwrap_or("?"),
        document["protocol"].as_str().unwrap_or("?")
    );
    let _ = writeln!(
        out,
        "{} | GPU {} ({} cores, {}) | NAX {} | {:.0} GiB | {}",
        host.get("chip").and_then(Value::as_str).unwrap_or("?"),
        host.get("gpu_name").and_then(Value::as_str).unwrap_or("?"),
        host.get("gpu_cores")
            .and_then(Value::as_u64)
            .map_or("?".into(), |n| n.to_string()),
        host.get("gpu_architecture")
            .and_then(Value::as_str)
            .unwrap_or("?"),
        if host.get("apple11_nax") == Some(&json!(true)) {
            "yes (Apple11)"
        } else if host.get("nax") == Some(&json!(true)) {
            "yes"
        } else {
            "no"
        },
        host.get("ram_bytes").and_then(Value::as_f64).unwrap_or(0.0) / (1u64 << 30) as f64,
        host.get("os").and_then(Value::as_str).unwrap_or("?")
    );
    if let Some(banner) = virtual_banner(&host) {
        let line = "!".repeat(banner.len());
        let _ = writeln!(out, "{line}\n{banner}\n{line}");
    }
    let kernels = document["kernels"].as_array().cloned().unwrap_or_default();
    let mut areas: BTreeMap<&str, Counts> = BTreeMap::new();
    for kernel in &kernels {
        let entry = areas
            .entry(area(kernel["id"].as_str().unwrap_or("")))
            .or_default();
        entry.planned += 1;
        match kernel["status"].as_str() {
            Some("ok") => entry.ok += 1,
            Some("skipped") => entry.skipped += 1,
            _ => entry.failed += 1,
        }
    }
    let _ = writeln!(
        out,
        "\n{:<8} {:>8} {:>6} {:>8} {:>7}",
        "area", "planned", "ok", "skipped", "failed"
    );
    for (name, c) in &areas {
        let _ = writeln!(
            out,
            "{:<8} {:>8} {:>6} {:>8} {:>7}",
            name, c.planned, c.ok, c.skipped, c.failed
        );
    }
    let by_id: BTreeMap<&str, &Value> = kernels
        .iter()
        .filter_map(|k| Some((k["id"].as_str()?, k)))
        .collect();
    let mut headline = String::new();
    for (id, label) in HEADLINES {
        let Some(kernel) = by_id.get(id).filter(|k| k["status"] == "ok") else {
            continue;
        };
        let s = &document["summary"][id];
        let median = s["median"].as_f64().unwrap_or(0.0);
        let mad = 100.0 * s["mad"].as_f64().unwrap_or(0.0) / median.max(1.0);
        let flag = if s["unstable"] == true {
            " unstable"
        } else {
            ""
        };
        let _ = writeln!(
            headline,
            "  {label:<28} {:>12}  MAD {mad:>5.1}%  {}{flag}",
            time_text(median),
            rate_text(kernel)
        );
    }
    if !headline.is_empty() {
        let _ = write!(
            out,
            "\nmedian of {} rounds:\n{headline}",
            document["kernel_run"]["hot_rounds"]
        );
    }
    let mut reasons: BTreeMap<&str, usize> = BTreeMap::new();
    for kernel in &kernels {
        if kernel["status"] == "skipped" {
            *reasons
                .entry(kernel["reason"].as_str().unwrap_or("?"))
                .or_default() += 1;
        }
    }
    if !reasons.is_empty() {
        let list: Vec<String> = reasons.iter().map(|(r, n)| format!("{r} {n}")).collect();
        let _ = writeln!(out, "\nskipped: {}", list.join(", "));
    }
    for kernel in kernels.iter().filter(|k| k["status"] == "failed") {
        let id = kernel["id"].as_str().unwrap_or("?");
        let detail = details
            .iter()
            .find(|(d, _)| d == id)
            .map_or("", |(_, text)| text.as_str());
        let _ = writeln!(
            out,
            "FAILED {id}: {} {detail}",
            kernel["reason"].as_str().unwrap_or("?")
        );
    }
    for abort in document["guard"]["aborts"].as_array().into_iter().flatten() {
        let _ = writeln!(
            out,
            "the guard stopped a {} group: {}",
            abort["kind"].as_str().unwrap_or("?"),
            abort["reason"].as_str().unwrap_or("?")
        );
    }
    let c = counts(&kernels);
    let _ = writeln!(
        out,
        "\nplanned {}, ok {}, skipped {}, failed {}\nresult: {path}",
        c.planned, c.ok, c.skipped, c.failed
    );
    out
}

fn host_cell(document: &Value, key: &str) -> String {
    match &document["host"][key] {
        Value::Null => "-".into(),
        Value::String(s) => s.clone(),
        Value::Bool(b) => if *b { "yes" } else { "no" }.into(),
        Value::Number(n) if key.ends_with("_bytes") => {
            format!("{:.1} GiB", n.as_f64().unwrap_or(0.0) / (1u64 << 30) as f64)
        }
        other => other.to_string(),
    }
}

/// Median in microseconds and MAD in percent of the median, or the status and reason.
fn kernel_cell(kernel: Option<&Value>, summary: &Value) -> (String, String) {
    match kernel {
        None => ("absent".into(), String::new()),
        Some(k) => match k["status"].as_str() {
            Some("ok") => match summary["median"].as_f64().filter(|m| *m > 0.0) {
                Some(median) => {
                    let mad = summary["mad"].as_f64().unwrap_or(0.0);
                    (
                        format!("{:.1}", median / 1e3),
                        format!("{:.1}", 100.0 * mad / median),
                    )
                }
                None => ("timing missing".into(), String::new()),
            },
            Some(status) => (
                format!("{status}: {}", k["reason"].as_str().unwrap_or("?")),
                String::new(),
            ),
            None => ("?".into(), String::new()),
        },
    }
}

/// Markdown that compares two or more result documents, section by section. Changes are
/// relative to the first document. A `~` marks a change within twice the larger MAD, or of
/// a case whose group the guard ended.
pub fn compare(documents: &[(String, Value)]) -> String {
    let mut out = String::new();
    let letters: Vec<String> = (0..documents.len())
        .map(|i| ((b'A' + i as u8) as char).to_string())
        .collect();
    let _ = writeln!(out, "# Probe comparison\n");
    let _ = writeln!(out, "| | {} |", letters.join(" | "));
    let _ = writeln!(out, "|---|{}", "---|".repeat(documents.len()));
    let row = |label: &str, cell: &dyn Fn(usize, &Value) -> String| {
        let cells: Vec<String> = documents
            .iter()
            .enumerate()
            .map(|(i, (_, d))| cell(i, d))
            .collect();
        format!("| {label} | {} |\n", cells.join(" | "))
    };
    let text = |value: &Value| value.as_str().map_or("-".to_owned(), str::to_owned);
    out.push_str(&row("file", &|i, _| format!("`{}`", documents[i].0)));
    out.push_str(&row("scope", &|_, d| text(&d["scope"])));
    out.push_str(&row("protocol", &|_, d| text(&d["protocol"])));
    out.push_str(&row("version", &|_, d| text(&d["tool"]["version"])));
    out.push_str(&row("commit", &|_, d| {
        d["tool"]["commit"]
            .as_str()
            .map_or("-".into(), |c| c.chars().take(12).collect())
    }));
    out.push_str(&row("MLX", &|_, d| text(&d["tool"]["mlx_version"])));
    for key in [
        "chip",
        "gpu_name",
        "gpu_cores",
        "gpu_architecture",
        "nax",
        "apple11_nax",
        "virtual_gpu",
        "ram_bytes",
        "metal_limit_bytes",
        "os",
    ] {
        out.push_str(&row(key, &|_, d| host_cell(d, key)));
    }
    out.push_str(&row("planned / ok / skipped / failed", &|_, d| {
        let r = &d["kernel_run"];
        format!(
            "{} / {} / {} / {}",
            r["planned"], r["ok"], r["skipped"], r["failed"]
        )
    }));
    for (letter, (_, document)) in letters.iter().zip(documents) {
        if let Some(banner) = document["host"].as_object().and_then(virtual_banner) {
            let _ = writeln!(out, "\n{letter}: {banner}");
        }
    }
    let protocols: BTreeSet<String> = documents
        .iter()
        .map(|(_, d)| text(&d["protocol"]))
        .collect();
    if protocols.len() > 1 {
        let _ = writeln!(
            out,
            "\nThe documents use different protocols. No change is computed against a document \
             whose protocol differs from the first one."
        );
    }

    let _ = writeln!(out, "\n## Kernels\n");
    let present: Vec<(&String, &Value)> = letters
        .iter()
        .zip(documents)
        .filter(|(_, (_, d))| d["kernels"].is_array())
        .map(|(l, (_, d))| (l, d))
        .collect();
    for (letter, (_, document)) in letters.iter().zip(documents) {
        if !document["kernels"].is_array() {
            let _ = writeln!(
                out,
                "{letter} has no `kernels` section. Its columns are left out.\n"
            );
        }
    }
    if present.len() >= 2 {
        let maps: Vec<BTreeMap<&str, &Value>> = present
            .iter()
            .map(|(_, d)| {
                d["kernels"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|k| Some((k["id"].as_str()?, k)))
                    .collect()
            })
            .collect();
        let ids: BTreeSet<&str> = maps.iter().flat_map(|m| m.keys().copied()).collect();
        let mut header = String::from("| id |");
        let mut rule = String::from("|---|");
        for (i, (letter, _)) in present.iter().enumerate() {
            let _ = write!(header, " {letter} median us | {letter} MAD % |");
            rule.push_str("---:|---:|");
            if i > 0 {
                let _ = write!(header, " {letter} vs {} |", present[0].0);
                rule.push_str("---:|");
            }
        }
        let _ = writeln!(out, "{header}\n{rule}");
        // Median, MAD ratio and whether the guard ended the case's group.
        let timing = |i: usize, id: &str| -> Option<(f64, f64, bool)> {
            let kernel = maps[i].get(id).filter(|k| k["status"] == "ok")?;
            let s = &present[i].1["summary"][id];
            let median = s["median"].as_f64().filter(|m| *m > 0.0)?;
            let mad = s["mad"].as_f64().unwrap_or(0.0) / median;
            Some((median, mad, kernel["group_aborted"] == true))
        };
        for id in ids {
            let mut line = format!("| `{id}` |");
            for (i, map) in maps.iter().enumerate() {
                let (median, mad) = kernel_cell(map.get(id).copied(), &present[i].1["summary"][id]);
                let _ = write!(line, " {median} | {mad} |");
                if i > 0 && present[i].1["protocol"] != present[0].1["protocol"] {
                    let _ = write!(line, " protocol differs |");
                } else if i > 0 {
                    let change = match (timing(0, id), timing(i, id)) {
                        (Some((ma, da, xa)), Some((mb, db, xb))) => {
                            let delta = mb / ma - 1.0;
                            let mark = if xa || xb || delta.abs() < 2.0 * da.max(db) {
                                "~"
                            } else {
                                ""
                            };
                            format!("{mark}{:+.1}%", delta * 100.0)
                        }
                        _ => String::new(),
                    };
                    let _ = write!(line, " {change} |");
                }
            }
            let _ = writeln!(out, "{line}");
        }
    } else {
        let _ = writeln!(
            out,
            "Fewer than two documents have a `kernels` section. Nothing to compare."
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(version: &str, kernels: Value, summary: Value) -> Value {
        json!({
            "schema": SCHEMA, "protocol": "p1", "scope": SCOPE, "tool": {"version": version},
            "host": {"chip": "Apple M9", "virtual_gpu": false},
            "kernel_run": {"planned": 1}, "kernels": kernels, "summary": summary,
        })
    }

    #[test]
    fn stats_give_median_mad_range_and_instability() {
        let s = stats(&[5.0, 1.0, 3.0, 2.0, 4.0, 100.0, 3.0]).unwrap();
        assert_eq!(
            s,
            Stats {
                median: 3.0,
                mad: 1.0,
                range: 99.0,
                unstable: true
            }
        );
        let calm = stats(&[100.0, 101.0, 100.0, 99.0, 100.0, 100.0, 102.0]).unwrap();
        assert!(!calm.unstable);
        let entry = summary_entry(&[100.0, 101.0, 100.0]).unwrap();
        assert_eq!(entry["samples"], json!([100, 101, 100]));
        assert!(entry.get("mean").is_none());
    }

    #[test]
    fn counts_cover_every_status() {
        let kernels = vec![
            json!({"status": "ok"}),
            json!({"status": "skipped"}),
            json!({"status": "failed"}),
            json!({"status": "ok"}),
        ];
        assert_eq!(
            counts(&kernels),
            Counts {
                planned: 4,
                ok: 2,
                skipped: 1,
                failed: 1
            }
        );
    }

    #[test]
    fn compare_reports_changes_noise_and_missing_sections() {
        let ok = |id: &str| json!({"id": id, "status": "ok"});
        let skipped = json!({"id": "z.v1", "status": "skipped", "reason": "requires_nax"});
        let a = document(
            "1",
            json!([ok("x.v1"), ok("y.v1"), skipped]),
            json!({"x.v1": {"median": 1000, "mad": 10}, "y.v1": {"median": 1000, "mad": 200}}),
        );
        let mut b = document(
            "2",
            json!([ok("x.v1"), ok("y.v1")]),
            json!({"x.v1": {"median": 1500, "mad": 15}, "y.v1": {"median": 1100, "mad": 220}}),
        );
        b["host"]["virtual_gpu"] = json!(true);
        b["host"]["gpu_name"] = json!("Apple Paravirtual device");
        b["kernels"][0]["group_aborted"] = json!(true);
        let c = json!({"schema": SCHEMA, "protocol": "p2", "tool": {"version": "3"}, "host": {}});
        let text = compare(&[
            ("a.json".into(), a),
            ("b.json".into(), b),
            ("c.json".into(), c),
        ]);
        for line in [
            "| `x.v1` | 1.0 | 1.0 | 1.5 | 1.0 | ~+50.0% |",
            "| `y.v1` | 1.0 | 20.0 | 1.1 | 20.0 | ~+10.0% |",
            "| `z.v1` | skipped: requires_nax |  | absent |  |  |",
            "C has no `kernels` section",
            "B: NOTE: Apple Paravirtual device is a virtual GPU",
            "different protocols",
        ] {
            assert!(text.contains(line), "{line}\n{text}");
        }
    }

    #[test]
    fn compare_computes_no_change_across_protocols_or_without_timing() {
        let ok = |id: &str| json!({"id": id, "status": "ok"});
        let a = document(
            "1",
            json!([ok("x.v1"), ok("w.v1")]),
            json!({"x.v1": {"median": 1000, "mad": 10}}),
        );
        let mut b = document(
            "2",
            json!([ok("x.v1"), ok("w.v1")]),
            json!({"x.v1": {"median": 1500, "mad": 15}, "w.v1": {"median": 10, "mad": 1}}),
        );
        b["protocol"] = json!("p2");
        let text = compare(&[("a.json".into(), a), ("b.json".into(), b)]);
        assert!(
            text.contains("| `x.v1` | 1.0 | 1.0 | 1.5 | 1.0 | protocol differs |"),
            "{text}"
        );
        assert!(text.contains("| `w.v1` | timing missing |  |"), "{text}");
    }

    #[test]
    fn kernel_entry_names_units_and_holds_no_error_text() {
        let case = Case {
            id: "hw.read.f32.16mib.v1".into(),
            route: "mlx",
            variant: [0; 4],
            shape: Map::new(),
            bytes: 2_000_000,
            flops: 0,
            metric: Metric::Bandwidth,
        };
        let mut outcome = Outcome {
            status: Status::Ok,
            detail: String::new(),
            first_ns: Some(9000.0),
            hot_ns: vec![1000.0; 7],
            check: Some(Check {
                finite: true,
                passed: true,
                ..Check::default()
            }),
            worker_mlx_peak_bytes: 0,
            group_aborted: false,
            explicit: false,
            metrics: Default::default(),
        };
        let mut roofs = Map::new();
        roofs.insert("read_bytes_per_s".into(), json!(4e12));
        let entry = kernel_entry(&case, &outcome, 64, &roofs);
        assert_eq!(entry["status"], "ok");
        assert_eq!(entry["rate_bytes_per_s"].as_f64(), Some(2e12));
        assert_eq!(entry["roof_ratio"].as_f64(), Some(0.5));
        assert_eq!(entry["memory_estimate_bytes"], 64);
        for key in entry.as_object().unwrap().keys() {
            assert!(!key.ends_with("_ms") && !key.contains("median"), "{key}");
        }
        outcome.status = Status::Failed("kernel_error");
        outcome.detail = "/private/path".into();
        let entry = kernel_entry(&case, &outcome, 64, &roofs);
        assert_eq!(entry["reason"], "kernel_error");
        assert!(!entry.to_string().contains("/private/path"));
    }
}
