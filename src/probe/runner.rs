//! Runs groups in worker processes under the memory guard.
//!
//! Each group runs in a fresh child process of this binary, so the guard can stop a group
//! that makes the host swap and a GPU fault ends only that group. The child gets the
//! environment without `VESPERFORGE_*` and `MLX_*` variables, so every kernel takes its
//! default route.

use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_void};
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use super::catalog::{Group, HOT_ROUNDS};
use super::host::{self, Counters, Gpu};

/// Pressure level the kernel reports as critical.
const CRITICAL_PRESSURE: i64 = 4;
/// Free memory a group must leave on the host when it starts.
const FREE_MARGIN_BYTES: u64 = 512 << 20;
/// Guard stops after this many groups that it had to end.
const MAX_ABORTS: usize = 3;
const POLL: Duration = Duration::from_millis(100);
/// Time the GPU query may take, including the first Metal device setup.
const DEVICE_TIMEOUT: Duration = Duration::from_secs(120);

/// Reasons a case did not run. The result holds only these names, never error text.
pub const SKIP_REASONS: [&str; 9] = [
    "requires_nax",
    "not_qualified",
    "shape_unsupported",
    "memory_budget",
    "low_free_memory",
    "swap_growth",
    "memory_pressure",
    "run_stopped",
    "guard_unavailable",
];
/// Reasons a case failed.
pub const FAIL_REASONS: [&str; 6] = [
    "check_failed",
    "kernel_error",
    "worker_error",
    "worker_exit",
    "timeout",
    "incomplete",
];

#[derive(Clone, Debug, PartialEq)]
pub enum Status {
    Ok,
    Skipped(&'static str),
    Failed(&'static str),
}

fn known(list: &[&'static str], name: &str) -> Option<&'static str> {
    list.iter().copied().find(|&known| known == name)
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Check {
    pub finite: bool,
    pub max_abs: f64,
    pub max_ref_abs: f64,
    pub bit_diff_count: u64,
    pub elements: u64,
    /// Elements the reference comparison covered. Finiteness covers all `elements`.
    pub reference_elements: u64,
    pub passed: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub status: Status,
    /// Error text for the terminal only. The result file never holds it.
    pub detail: String,
    pub first_ns: Option<f64>,
    pub hot_ns: Vec<f64>,
    pub check: Option<Check>,
    /// Peak MLX allocation of the worker that ran the case's group.
    pub worker_mlx_peak_bytes: u64,
    /// The guard ended the worker of this case's group or saw swap grow while it ran.
    pub group_aborted: bool,
    /// The worker reported this case's end itself with a skip or fail line.
    pub explicit: bool,
    /// Named values a case reports beside its timing, such as stage times.
    pub metrics: BTreeMap<String, f64>,
}

impl Outcome {
    fn bare(status: Status, detail: impl Into<String>) -> Self {
        Self {
            status,
            detail: detail.into(),
            first_ns: None,
            hot_ns: Vec::new(),
            check: None,
            worker_mlx_peak_bytes: 0,
            group_aborted: false,
            explicit: false,
            metrics: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct GroupReport {
    pub outcomes: Vec<Outcome>,
    /// The worker wrote its end line after the last case.
    pub ended: bool,
    pub mlx_peak_bytes: u64,
    pub phys_peak_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct Abort {
    pub kind: String,
    pub reason: &'static str,
}

/// Parses the text lines of one worker into per-variant outcomes.
pub fn parse_worker(lines: &[String], variants: usize) -> GroupReport {
    #[derive(Default)]
    struct Partial {
        first: Option<f64>,
        hot: Vec<f64>,
        check: Option<Check>,
        end: Option<Status>,
        detail: String,
        malformed: bool,
        metrics: BTreeMap<String, f64>,
    }
    let mut parts: Vec<Partial> = (0..variants).map(|_| Partial::default()).collect();
    let mut report = GroupReport::default();
    let mut error = None;
    for line in lines {
        let mut words = line.splitn(3, ' ');
        let key = words.next().unwrap_or("");
        let index = words.next().unwrap_or("");
        let rest = words.next().unwrap_or("");
        match key {
            "mlx_peak_bytes" => report.mlx_peak_bytes = index.parse().unwrap_or(0),
            "phys_peak_bytes" => report.phys_peak_bytes = index.parse().unwrap_or(0),
            "error" => error = Some(format!("{index} {rest}").trim().to_owned()),
            "end" => report.ended = true,
            _ => {
                let Some(part) = index.parse::<usize>().ok().and_then(|i| parts.get_mut(i)) else {
                    continue;
                };
                let (reason, detail) = rest.split_once(' ').unwrap_or((rest, ""));
                match key {
                    "first" => match rest.parse::<f64>() {
                        Ok(ns) if ns.is_finite() && ns > 0.0 => part.first = Some(ns),
                        _ => part.malformed = true,
                    },
                    "hot" => match rest.parse::<f64>() {
                        Ok(ns) if ns.is_finite() && ns > 0.0 => part.hot.push(ns),
                        _ => part.malformed = true,
                    },
                    "skip" => {
                        part.end = Some(match known(&SKIP_REASONS, reason) {
                            Some(reason) => Status::Skipped(reason),
                            None => Status::Failed("kernel_error"),
                        });
                        part.detail = detail.to_owned();
                    }
                    "fail" => {
                        part.end = Some(Status::Failed(
                            known(&FAIL_REASONS, reason).unwrap_or("kernel_error"),
                        ));
                        part.detail = detail.to_owned();
                    }
                    "metric" => match rest.split_once(' ').map(|(name, value)| (name, value.parse::<f64>())) {
                        Some((name, Ok(value))) if value.is_finite() => {
                            part.metrics.insert(name.to_owned(), value);
                        }
                        _ => part.malformed = true,
                    },
                    "check" => {
                        let v: Vec<&str> = rest.split(' ').collect();
                        let counts = (v.len() == 7)
                            .then(|| {
                                Some((v[3].parse().ok()?, v[4].parse().ok()?, v[5].parse().ok()?))
                            })
                            .flatten();
                        match counts {
                            Some((bit_diff_count, elements, reference_elements)) => {
                                part.check = Some(Check {
                                    finite: v[0] == "1",
                                    max_abs: v[1].parse().unwrap_or(f64::NAN),
                                    max_ref_abs: v[2].parse().unwrap_or(f64::NAN),
                                    bit_diff_count,
                                    elements,
                                    reference_elements,
                                    passed: v[6] == "1",
                                })
                            }
                            None => part.malformed = true,
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    report.outcomes = parts
        .into_iter()
        .map(|part| {
            let complete = !part.malformed
                && part.first.is_some()
                && part.hot.len() == HOT_ROUNDS as usize
                && part.check.as_ref().is_some_and(|c| c.passed);
            let explicit = part.end.is_some() || (!complete && error.is_some());
            let (status, detail) = match (part.end, &error) {
                (Some(end), _) => (end, part.detail),
                (None, _) if complete => (Status::Ok, String::new()),
                (None, Some(error)) => (Status::Failed("worker_error"), error.clone()),
                (None, None) => (
                    Status::Failed("incomplete"),
                    format!("{} of {HOT_ROUNDS} rounds", part.hot.len()),
                ),
            };
            Outcome {
                status,
                detail,
                first_ns: part.first,
                hot_ns: part.hot,
                check: part.check,
                worker_mlx_peak_bytes: report.mlx_peak_bytes,
                group_aborted: false,
                explicit,
                metrics: part.metrics,
            }
        })
        .collect();
    report
}

/// Marks every outcome of a group the guard ended. Cases that had not finished take the
/// guard's reason. Cases that finished, passed or failed keep their result.
fn mark_aborted(outcomes: &mut [Outcome], reason: &'static str) {
    for outcome in outcomes {
        outcome.group_aborted = true;
        if outcome.status == Status::Failed("incomplete") {
            outcome.status = if reason == "timeout" {
                Status::Failed(reason)
            } else {
                Status::Skipped(reason)
            };
        }
    }
}

/// Settles a group's outcomes. `exit` is None when the guard ended the worker, else whether
/// it exited with success. A worker that exited on its own counts only with a clean exit and
/// its end line.
fn finish_group(
    report: &mut GroupReport,
    exit: Option<bool>,
    abort: Option<&'static str>,
    detail: &str,
) {
    if exit.is_some_and(|success| !success || !report.ended) {
        settle_exit(&mut report.outcomes, detail);
    }
    if let Some(reason) = abort {
        mark_aborted(&mut report.outcomes, reason);
    }
}

pub struct Runner {
    pub budget_bytes: u64,
    pub start: Counters,
    pub swap_peak_bytes: u64,
    pub sampling_failed: bool,
    pub aborts: Vec<Abort>,
    pub mlx_peak_bytes: u64,
    pub phys_peak_bytes: u64,
    pub cleared_environment: Vec<String>,
}

pub(super) fn worker_command(args: &[String], cleared: &[String]) -> std::io::Result<Command> {
    let mut command = Command::new(std::env::current_exe()?);
    command.arg("probe").args(args);
    for name in cleared {
        command.env_remove(name);
    }
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    Ok(command)
}

/// Names of variables that would change kernel routes in a worker.
pub fn routing_environment() -> Vec<String> {
    let mut names: Vec<String> = std::env::vars_os()
        .filter_map(|(name, _)| name.into_string().ok())
        .filter(|name| name.starts_with("VESPERFORGE_") || name.starts_with("MLX_"))
        .collect();
    names.sort();
    names
}

/// Asks a worker for the GPU description.
pub fn query_gpu(cleared: &[String]) -> Result<Gpu, String> {
    let mut child = worker_command(&["--worker-device".to_owned()], cleared)
        .and_then(|mut command| command.spawn())
        .map_err(|error| format!("cannot start a probe worker: {error}"))?;
    let mut stdout = child.stdout.take().expect("piped stdout");
    let mut stderr = child.stderr.take().expect("piped stderr");
    let output = std::thread::spawn(move || {
        let mut text = String::new();
        let _ = stdout.read_to_string(&mut text);
        text
    });
    let errors = std::thread::spawn(move || {
        let mut text = String::new();
        let _ = stderr.read_to_string(&mut text);
        text
    });
    let deadline = Instant::now() + DEVICE_TIMEOUT;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if Instant::now() < deadline => std::thread::sleep(POLL),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let text = output.join().unwrap_or_default();
    let errors = errors.join().unwrap_or_default();
    let lines: Vec<(String, String)> = text
        .lines()
        .filter_map(|line| {
            line.split_once(' ')
                .map(|(k, v)| (k.to_owned(), v.to_owned()))
        })
        .collect();
    match status {
        None => Err("the GPU query did not finish in time".into()),
        Some(status) if !status.success() => Err(lines
            .iter()
            .find(|(k, _)| k == "error")
            .map_or_else(|| errors.trim().to_owned(), |(_, v)| v.clone())),
        Some(_) => Ok(Gpu { lines }),
    }
}

/// What the guard does after a sample taken while a group runs or just after it ended.
pub fn guard_verdict(before: &Counters, now: &Counters, late: bool) -> Option<&'static str> {
    if !before.complete || !now.complete {
        Some("guard_unavailable")
    } else if now.swap_used_bytes > before.swap_used_bytes
        || now.swapout_pages > before.swapout_pages
    {
        Some("swap_growth")
    } else if now.pressure_level >= CRITICAL_PRESSURE {
        Some("memory_pressure")
    } else if late {
        Some("timeout")
    } else {
        None
    }
}

/// Gives the cases of a worker that exited with an error the `worker_exit` reason, unless
/// the worker reported their end itself.
fn settle_exit(outcomes: &mut [Outcome], detail: &str) {
    for outcome in outcomes {
        if !outcome.explicit {
            outcome.status = Status::Failed("worker_exit");
            outcome.detail = detail.to_owned();
        }
    }
}

impl Runner {
    pub fn new(budget_bytes: u64, cleared_environment: Vec<String>) -> Self {
        let start = host::counters();
        Self {
            budget_bytes,
            swap_peak_bytes: start.swap_used_bytes,
            sampling_failed: !start.complete,
            start,
            aborts: Vec::new(),
            mlx_peak_bytes: 0,
            phys_peak_bytes: 0,
            cleared_environment,
        }
    }

    pub fn stopped(&self) -> bool {
        self.aborts.len() >= MAX_ABORTS
    }

    /// Runs the selected variants of group `index`. Returns one outcome per selected variant.
    pub fn run(&mut self, index: usize, group: &Group, selected: &[usize]) -> Vec<Outcome> {
        let all = |outcome: Outcome| vec![outcome; selected.len()];
        if self.stopped() {
            return all(Outcome::bare(Status::Skipped("run_stopped"), ""));
        }
        if group.memory_bytes > self.budget_bytes {
            return all(Outcome::bare(Status::Skipped("memory_budget"), ""));
        }
        let before = self.sample();
        if !before.complete {
            return all(Outcome::bare(Status::Skipped("guard_unavailable"), ""));
        }
        if group.memory_bytes + FREE_MARGIN_BYTES > before.available_bytes {
            return all(Outcome::bare(Status::Skipped("low_free_memory"), ""));
        }
        let variants = selected
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let args = [
            "--worker".to_owned(),
            index.to_string(),
            variants,
            self.budget_bytes.to_string(),
        ];
        let mut child =
            match worker_command(&args, &self.cleared_environment).and_then(|mut c| c.spawn()) {
                Ok(child) => child,
                Err(error) => {
                    return all(Outcome::bare(
                        Status::Failed("worker_exit"),
                        error.to_string(),
                    ));
                }
            };
        let stdout = child.stdout.take().expect("piped stdout");
        let mut stderr = child.stderr.take().expect("piped stderr");
        let (send, receive) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if send.send(line).is_err() {
                    break;
                }
            }
        });
        let errors = std::thread::spawn(move || {
            let mut text = String::new();
            let _ = stderr.read_to_string(&mut text);
            text
        });
        let deadline =
            Instant::now() + Duration::from_nanos(group.estimate_ns() * 6 + 120_000_000_000);
        let mut lines = Vec::new();
        let mut abort: Option<&'static str> = None;
        let mut checked = Instant::now();
        // The worker may close its output before it exits, so the loop ends on its exit.
        let status = loop {
            match receive.recv_timeout(POLL) {
                Ok(line) => lines.push(line),
                Err(mpsc::RecvTimeoutError::Disconnected) => std::thread::sleep(POLL),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
            if let Ok(Some(status)) = child.try_wait() {
                break Some(status);
            }
            if checked.elapsed() < POLL {
                continue;
            }
            checked = Instant::now();
            let now = self.sample();
            abort = guard_verdict(&before, &now, Instant::now() > deadline);
            if abort.is_some() {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        };
        let _ = reader.join();
        lines.extend(receive.try_iter());
        let stderr = errors.join().unwrap_or_default();
        let mut report = parse_worker(&lines, selected.len());
        self.mlx_peak_bytes = self.mlx_peak_bytes.max(report.mlx_peak_bytes);
        self.phys_peak_bytes = self.phys_peak_bytes.max(report.phys_peak_bytes);
        if abort.is_none() {
            // Swap that grew between the last sample and the worker's exit still counts.
            let after = self.sample();
            abort = guard_verdict(&before, &after, false);
        }
        let detail = format!(
            "{}: {}",
            status.map_or("stopped by the guard".to_owned(), |s| s.to_string()),
            stderr
                .trim()
                .chars()
                .rev()
                .take(300)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<String>()
        );
        finish_group(&mut report, status.map(|s| s.success()), abort, &detail);
        if let Some(reason) = abort {
            self.aborts.push(Abort {
                kind: group.kind.to_owned(),
                reason,
            });
        }
        report.outcomes
    }

    /// Reads the host counters and keeps the peak swap use and whether a read failed.
    fn sample(&mut self) -> Counters {
        let now = host::counters();
        self.sampling_failed |= !now.complete;
        self.swap_peak_bytes = self.swap_peak_bytes.max(now.swap_used_bytes);
        now
    }
}

// Worker side.

unsafe extern "C" {
    fn vf_probe_device(
        emit: extern "C" fn(*mut c_void, *const c_char),
        context: *mut c_void,
    ) -> i32;
    fn vf_probe_run(
        kind: *const c_char,
        group: *const i64,
        group_len: usize,
        variants: *const i64,
        count: usize,
        stride: usize,
        hot: i32,
        memory_limit_bytes: u64,
        emit: extern "C" fn(*mut c_void, *const c_char),
        context: *mut c_void,
    ) -> i32;
    fn vf_device_gpu_cores() -> i32;
}

extern "C" fn emit_line(_: *mut c_void, line: *const c_char) {
    if line.is_null() {
        return;
    }
    // SAFETY: The probe passes a NUL-terminated line that lives for this call.
    let text = unsafe { CStr::from_ptr(line) }.to_string_lossy();
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{text}");
    let _ = out.flush();
}

/// `probe --worker-device`: prints the GPU description.
pub fn worker_device() -> i32 {
    // SAFETY: The callback only writes the line it receives to stdout.
    let code = unsafe { vf_probe_device(emit_line, std::ptr::null_mut()) };
    // SAFETY: Reads the MLX device description or IOKit.
    let cores = unsafe { vf_device_gpu_cores() };
    println!("gpu_cores {cores}");
    code
}

/// `probe --worker GROUP VARIANTS LIMIT`: runs the selected variants of one group.
pub fn worker_run(groups: &[Group], args: &[String]) -> i32 {
    let parsed = (|| {
        let index: usize = args.first()?.parse().ok()?;
        let group = groups.get(index)?;
        let variants: Vec<usize> = args
            .get(1)?
            .split(',')
            .map(|v| v.parse().ok())
            .collect::<Option<_>>()?;
        let limit: u64 = args.get(2)?.parse().ok()?;
        variants
            .iter()
            .all(|&v| v < group.cases.len())
            .then_some((group, variants, limit))
    })();
    let Some((group, variants, limit)) = parsed else {
        eprintln!("vesperforge probe: invalid worker arguments");
        return 2;
    };
    let flat: Vec<i64> = variants
        .iter()
        .flat_map(|&v| group.cases[v].variant)
        .collect();
    let kind = std::ffi::CString::new(group.kind).expect("kind has no NUL");
    // SAFETY: Pointers and lengths describe live vectors. The callback writes lines to stdout.
    let code = unsafe {
        vf_probe_run(
            kind.as_ptr(),
            group.args.as_ptr(),
            group.args.len(),
            flat.as_ptr(),
            variants.len(),
            4,
            HOT_ROUNDS as i32,
            limit,
            emit_line,
            std::ptr::null_mut(),
        )
    };
    let peak = vesperforge::bench_memory::Memory::sample().footprint_peak_bytes;
    println!("phys_peak_bytes {peak}");
    if code == 0 {
        println!("end");
    }
    code
}

/// Groups the selected case indices by group, keeping the run order.
pub fn plan(groups: &[Group], keep: impl Fn(&str) -> bool) -> BTreeMap<usize, Vec<usize>> {
    let mut plan = BTreeMap::new();
    for (g, group) in groups.iter().enumerate() {
        let selected: Vec<usize> = (0..group.cases.len())
            .filter(|&c| keep(&group.cases[c].id))
            .collect();
        if !selected.is_empty() {
            plan.insert(g, selected);
        }
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(text: &str) -> Vec<String> {
        text.lines().map(str::to_owned).collect()
    }

    #[test]
    fn worker_lines_become_outcomes_with_known_reasons_only() {
        let mut text = String::from("first 0 1000\ncheck 0 1 0.1 1 0 16 16 1\n");
        for round in 0..HOT_ROUNDS {
            text.push_str(&format!("hot 0 {}\n", 100 + round));
        }
        text.push_str("skip 1 requires_nax the GPU has no neural accelerators\n");
        text.push_str("first 2 5\ncheck 2 0 nan 1 3 16 16 0\nfail 2 check_failed\n");
        text.push_str("first 3 5\ncheck 3 1 0 1 0 16 16 1\nhot 3 4\n");
        text.push_str("fail 4 kernel_error /private/path in an error\n");
        text.push_str("skip 5 made_up_reason text\n");
        text.push_str("mlx_peak_bytes 4096\nphys_peak_bytes 8192\n");
        text.push_str("metric 0 panel_ms 12.5\nmetric 0 layer_gptq_s 3\n");
        let report = parse_worker(&lines(&text), 6);
        assert_eq!(
            report.outcomes[0].metrics,
            BTreeMap::from([("layer_gptq_s".to_owned(), 3.0), ("panel_ms".to_owned(), 12.5)])
        );
        assert!(parse_worker(&lines("metric 0 panel_ms nan\n"), 1).outcomes[0].status != Status::Ok);
        let statuses: Vec<Status> = report.outcomes.iter().map(|o| o.status.clone()).collect();
        assert_eq!(
            statuses,
            [
                Status::Ok,
                Status::Skipped("requires_nax"),
                Status::Failed("check_failed"),
                Status::Failed("incomplete"),
                Status::Failed("kernel_error"),
                Status::Failed("kernel_error"),
            ]
        );
        assert_eq!(report.outcomes[0].hot_ns.len(), HOT_ROUNDS as usize);
        assert_eq!(report.outcomes[0].first_ns, Some(1000.0));
        assert!(!report.outcomes[2].check.as_ref().unwrap().finite);
        assert_eq!(report.outcomes[4].worker_mlx_peak_bytes, 4096);
        assert_eq!(
            (report.mlx_peak_bytes, report.phys_peak_bytes),
            (4096, 8192)
        );
    }

    #[test]
    fn an_abort_keeps_finished_results_and_marks_unfinished_cases() {
        let mut text = String::from("first 0 1000\ncheck 0 1 0.1 1 0 16 16 1\n");
        for round in 0..HOT_ROUNDS {
            text.push_str(&format!("hot 0 {}\n", 100 + round));
        }
        text.push_str("first 1 5\ncheck 1 1 9 1 3 16 16 0\nfail 1 check_failed\n");
        text.push_str("first 2 5\ncheck 2 1 0 1 0 16 16 1\nhot 2 4\n");
        let mut outcomes = parse_worker(&lines(&text), 3).outcomes;
        mark_aborted(&mut outcomes, "swap_growth");
        let statuses: Vec<Status> = outcomes.iter().map(|o| o.status.clone()).collect();
        assert_eq!(
            statuses,
            [
                Status::Ok,
                Status::Failed("check_failed"),
                Status::Skipped("swap_growth")
            ]
        );
        assert!(outcomes.iter().all(|o| o.group_aborted));
        assert_eq!(outcomes[0].hot_ns.len(), HOT_ROUNDS as usize);
        mark_aborted(&mut outcomes, "timeout");
        assert_eq!(outcomes[2].status, Status::Skipped("swap_growth"));
    }

    #[test]
    fn malformed_lines_and_failed_exits_never_read_as_ok() {
        let mut good = String::from("first 0 1000\ncheck 0 1 0.1 1 0 16 16 1\n");
        for round in 0..HOT_ROUNDS {
            good.push_str(&format!("hot 0 {}\n", 100 + round));
        }
        let mut bad = good.replace("hot 0 102", "hot 0 1o2");
        bad.push_str("hot 0 103\n");
        let outcome = &parse_worker(&lines(&bad), 1).outcomes[0];
        assert_eq!(outcome.hot_ns.len(), HOT_ROUNDS as usize);
        assert_eq!(outcome.status, Status::Failed("incomplete"));
        let broken_check = good.replace("check 0 1 0.1 1 0 16 16 1", "check 0 1 0.1 1 x 16 16 1");
        assert_eq!(
            parse_worker(&lines(&broken_check), 1).outcomes[0].status,
            Status::Failed("incomplete")
        );
        let mut exited = good.clone();
        exited.push_str("skip 1 requires_nax\nfail 2 check_failed\n");
        let mut outcomes = parse_worker(&lines(&exited), 4).outcomes;
        assert_eq!(outcomes[0].status, Status::Ok);
        settle_exit(&mut outcomes, "signal 9");
        let statuses: Vec<Status> = outcomes.iter().map(|o| o.status.clone()).collect();
        assert_eq!(
            statuses,
            [
                Status::Failed("worker_exit"),
                Status::Skipped("requires_nax"),
                Status::Failed("check_failed"),
                Status::Failed("worker_exit"),
            ]
        );
    }

    #[test]
    fn a_group_counts_only_after_its_end_line_and_a_clean_exit() {
        let mut text = String::from("first 0 1000\ncheck 0 1 0.1 1 0 16 16 1\n");
        for round in 0..HOT_ROUNDS {
            text.push_str(&format!("hot 0 {}\n", 100 + round));
        }
        let settle = |text: &str, exit: Option<bool>, abort: Option<&'static str>| {
            let mut report = parse_worker(&lines(text), 1);
            finish_group(&mut report, exit, abort, "detail");
            report.outcomes[0].status.clone()
        };
        let ended = format!("{text}end\n");
        assert_eq!(
            settle(&text, Some(true), None),
            Status::Failed("worker_exit")
        );
        assert_eq!(
            settle(&ended, Some(false), None),
            Status::Failed("worker_exit")
        );
        assert_eq!(settle(&ended, Some(true), None), Status::Ok);
        assert_eq!(settle(&text, None, Some("swap_growth")), Status::Ok);
        let negative = ended.replace("hot 0 100", "hot 0 -100");
        assert_eq!(
            settle(&negative, Some(true), None),
            Status::Failed("incomplete")
        );
    }

    #[test]
    fn the_guard_refuses_to_run_blind_and_reports_growth_pressure_and_time() {
        let base = Counters {
            complete: true,
            swap_used_bytes: 100,
            swapout_pages: 5,
            compressed_pages: 0,
            available_bytes: 1 << 30,
            pressure_level: 1,
        };
        let with = |f: fn(&mut Counters)| {
            let mut now = base;
            f(&mut now);
            now
        };
        assert_eq!(guard_verdict(&base, &base, false), None);
        assert_eq!(guard_verdict(&base, &base, true), Some("timeout"));
        assert_eq!(
            guard_verdict(&base, &with(|c| c.complete = false), false),
            Some("guard_unavailable")
        );
        assert_eq!(
            guard_verdict(&with(|c| c.complete = false), &base, false),
            Some("guard_unavailable")
        );
        assert_eq!(
            guard_verdict(&base, &with(|c| c.swap_used_bytes += 1), false),
            Some("swap_growth")
        );
        assert_eq!(
            guard_verdict(&base, &with(|c| c.swapout_pages += 1), false),
            Some("swap_growth")
        );
        assert_eq!(
            guard_verdict(
                &base,
                &with(|c| c.pressure_level = CRITICAL_PRESSURE),
                false
            ),
            Some("memory_pressure")
        );
        assert_eq!(
            guard_verdict(&base, &with(|c| c.swap_used_bytes -= 50), false),
            None
        );
    }

    #[test]
    fn a_worker_error_fails_variants_without_results() {
        let report = parse_worker(&lines("error unknown probe kind x"), 2);
        for outcome in report.outcomes {
            assert_eq!(outcome.status, Status::Failed("worker_error"));
            assert_eq!(outcome.detail, "unknown probe kind x");
        }
    }

    #[test]
    fn plan_selects_only_matching_cases() {
        let groups = super::super::catalog::groups();
        let plan = plan(&groups, |id| id.starts_with("qsa.attn.metal.h24."));
        assert!(!plan.is_empty());
        for (g, cases) in &plan {
            for &c in cases {
                assert!(groups[*g].cases[c].id.starts_with("qsa.attn.metal.h24."));
            }
        }
    }
}
