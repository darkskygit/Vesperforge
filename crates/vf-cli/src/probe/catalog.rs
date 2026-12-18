//! The fixed list of probe cases.
//!
//! Every case has a stable id that ends in its method version. A change to how a case
//! measures takes a new version. The list does not depend on the device: a case that
//! cannot run here is reported as skipped with a reason. Cases that share inputs form a
//! group, and one worker process runs one group.

use serde_json::{Map, Value, json};

/// Timed rounds per case after the checked first call and one discarded warmup.
pub const HOT_ROUNDS: u32 = 7;
/// Protocol version. A change to the timing method or to the meaning of a field takes a new
/// version.
pub const PROTOCOL: &str = "p1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    /// Rate in bytes per second over the main operands.
    Bandwidth,
    /// Rate in floating-point operations per second.
    Compute,
    /// Latency only.
    Latency,
}

impl Metric {
    pub fn name(self) -> &'static str {
        match self {
            Metric::Bandwidth => "bytes_per_s",
            Metric::Compute => "flops_per_s",
            Metric::Latency => "latency",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Case {
    pub id: String,
    pub route: &'static str,
    pub variant: [i64; 4],
    pub shape: Map<String, Value>,
    pub bytes: u64,
    pub flops: u64,
    pub metric: Metric,
}

#[derive(Clone, Debug)]
pub struct Group {
    pub kind: &'static str,
    pub args: Vec<i64>,
    /// Upper estimate of the peak memory of the worker.
    pub memory_bytes: u64,
    pub cases: Vec<Case>,
}

impl Group {
    /// Rough wall time of the worker, for the plan and the timeout.
    pub fn estimate_ns(&self) -> u64 {
        const START_NS: u64 = 400_000_000;
        let rounds = u64::from(HOT_ROUNDS) + 2;
        START_NS
            + self
                .cases
                .iter()
                .map(|case| rounds * case_estimate_ns(self.kind, case))
                .sum::<u64>()
    }

    /// Rough wall time of one case including its first call and warmup.
    pub fn case_estimate_ns(&self, case: &Case) -> u64 {
        (u64::from(HOT_ROUNDS) + 2) * case_estimate_ns(self.kind, case)
    }
}

fn case_estimate_ns(kind: &str, case: &Case) -> u64 {
    // Conservative rates of a small Apple GPU.
    let memory = case.bytes as f64 / 60e9;
    let compute = case.flops as f64 / 2e12;
    let slow = match (kind, case.route) {
        ("gather", _) if case.shape.get("sorted") == Some(&json!(false)) => 8.0,
        ("qsa_rows", "portable") => 20.0,
        ("hc", "reference") | ("sdpa", _) => 4.0,
        _ => 1.5,
    };
    ((memory.max(compute) * slow).max(50e-6) * 1e9) as u64
}

const MIB: u64 = 1 << 20;

fn shape(pairs: &[(&str, Value)]) -> Map<String, Value> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect()
}

fn dtype(code: i64) -> (&'static str, u64) {
    match code {
        0 => ("bf16", 2),
        1 => ("fp16", 2),
        _ => ("fp32", 4),
    }
}

/// Bytes of an affine-quantized matrix with BF16 scales and biases.
fn affine_bytes(elements: u64, group: u64, bits: u64) -> u64 {
    elements * bits / 8 + elements / group * 4
}

fn memory(groups: &mut Vec<Group>) {
    // Sizes of 16 MiB stay in the system cache. 4 GiB passes need a larger host.
    for mib in [16_u64, 256, 1024, 4096] {
        for (op, name, factor) in [(0_i64, "read", 1_u64), (1, "copy", 2), (2, "take", 2)] {
            let bytes = mib * MIB;
            groups.push(Group {
                kind: "mem",
                args: vec![mib as i64, op],
                // Setup, the Metal driver and the check add up to 256 MiB on top.
                memory_bytes: factor * bytes + bytes / 1024 + 256 * MIB,
                cases: vec![Case {
                    id: format!("hw.{name}.f32.{mib}mib.v1"),
                    route: "mlx",
                    variant: [0; 4],
                    shape: shape(&[("mib", json!(mib)), ("dtype", json!("fp32"))]),
                    bytes: factor * bytes,
                    flops: 0,
                    metric: Metric::Bandwidth,
                }],
            });
        }
    }
}

fn gemm(groups: &mut Vec<Group>) {
    for n in [2048_u64, 4096] {
        for code in 0..3 {
            let (name, size) = dtype(code);
            groups.push(Group {
                kind: "gemm",
                args: vec![n as i64, code],
                memory_bytes: 3 * n * n * size + 2 * n * n * 4 + 64 * MIB,
                cases: vec![Case {
                    id: format!("hw.gemm.{name}.n{n}.v1"),
                    route: "mlx",
                    variant: [0; 4],
                    shape: shape(&[
                        ("m", json!(n)),
                        ("n", json!(n)),
                        ("k", json!(n)),
                        ("dtype", json!(name)),
                    ]),
                    bytes: 3 * n * n * size,
                    flops: 2 * n * n * n,
                    metric: Metric::Compute,
                }],
            });
        }
    }
}

const QUANT: [(u64, u64); 6] = [(32, 4), (64, 4), (32, 6), (64, 6), (32, 8), (64, 8)];

fn qmm(groups: &mut Vec<Group>) {
    const ROWS: [u64; 8] = [1, 2, 4, 8, 16, 1024, 2048, 4096];
    for (n, k) in [(8192_u64, 2048_u64), (17408, 5120)] {
        for (g, b) in QUANT {
            for code in if (g, b) == (32, 8) {
                vec![0, 1]
            } else {
                vec![0]
            } {
                let (name, size) = dtype(code);
                let weights = affine_bytes(n * k, g, b);
                let cases = ROWS
                    .iter()
                    .map(|&m| Case {
                        id: format!("hw.qmm.{name}.n{n}.k{k}.g{g}b{b}.m{m}.v1"),
                        route: "mlx",
                        variant: [m as i64, 0, 0, 0],
                        shape: shape(&[
                            ("m", json!(m)),
                            ("n", json!(n)),
                            ("k", json!(k)),
                            ("group", json!(g)),
                            ("bits", json!(b)),
                            ("dtype", json!(name)),
                        ]),
                        bytes: weights + m * (k + n) * size,
                        flops: 2 * m * n * k,
                        metric: if m <= 16 {
                            Metric::Bandwidth
                        } else {
                            Metric::Compute
                        },
                    })
                    .collect();
                let rows: u64 = ROWS.iter().sum();
                groups.push(Group {
                    kind: "qmm",
                    args: vec![n as i64, k as i64, g as i64, b as i64, code],
                    memory_bytes: weights
                        + n * k * 4
                        + rows * k * size
                        + 3 * 4096 * n * size
                        + 64 * MIB,
                    cases,
                });
            }
        }
    }
}

/// Expert ids as the worker builds them, to count the experts a batch touches.
fn expert_ids(rows: u64, top: u64, experts: u64, skew: bool) -> Vec<u64> {
    (0..rows * top)
        .map(|i| {
            let bank = if skew && !(i / top).is_multiple_of(5) {
                experts / 8
            } else {
                experts
            };
            (i * 137) % bank
        })
        .collect()
}

fn gather(groups: &mut Vec<Group>) {
    const ROWS: [u64; 6] = [1, 4, 927, 1024, 2048, 4096];
    // Flash-Next 80B and Qwen4-35B-A3B expert banks.
    for (e, n, k, top) in [(512_u64, 640_u64, 2560_u64, 10_u64), (256, 512, 2048, 8)] {
        for (g, b) in QUANT {
            let expert_bytes = affine_bytes(n * k, g, b);
            let mut cases = Vec::new();
            for m in ROWS {
                for skew in [false, true] {
                    for sorted in [true, false] {
                        let mut ids = expert_ids(m, top, e, skew);
                        ids.sort_unstable();
                        ids.dedup();
                        cases.push(Case {
                            id: format!(
                                "hw.gather_qmm.e{e}.n{n}.k{k}.top{top}.g{g}b{b}.m{m}.{}.{}.v1",
                                if sorted { "sorted" } else { "unsorted" },
                                if skew { "skewed" } else { "balanced" }
                            ),
                            route: "mlx",
                            variant: [m as i64, i64::from(skew), i64::from(sorted), 0],
                            shape: shape(&[
                                ("experts", json!(e)),
                                ("m", json!(m)),
                                ("n", json!(n)),
                                ("k", json!(k)),
                                ("top", json!(top)),
                                ("group", json!(g)),
                                ("bits", json!(b)),
                                ("dtype", json!("bf16")),
                                ("sorted", json!(sorted)),
                                ("skewed", json!(skew)),
                            ]),
                            bytes: ids.len() as u64 * expert_bytes + m * top * (k + n) * 2,
                            flops: 2 * m * top * n * k,
                            metric: if m <= 4 {
                                Metric::Bandwidth
                            } else {
                                Metric::Compute
                            },
                        });
                    }
                }
            }
            let rows: u64 = ROWS.iter().sum();
            groups.push(Group {
                kind: "gather",
                args: vec![e as i64, n as i64, k as i64, top as i64, g as i64, b as i64],
                memory_bytes: e * expert_bytes
                    + rows * top * k * 2
                    + 3 * 4096 * top * n * 2
                    + 8 * n * k * 4
                    + 512 * MIB,
                cases,
            });
        }
    }
}

fn sdpa(groups: &mut Vec<Group>) {
    for heads in [16_u64, 24] {
        for code in [0, 1] {
            let (name, size) = dtype(code);
            for (m, length) in [
                (1_u64, 8192_u64),
                (1, 32768),
                (2048, 2048),
                (2048, 8192),
                (2048, 32768),
            ] {
                let kv = 2 * 2 * length * 256 * size;
                let visible = if m == 1 {
                    length as f64
                } else {
                    length as f64 - (m as f64 - 1.0) / 2.0
                };
                groups.push(Group {
                    kind: "sdpa",
                    args: vec![heads as i64, m as i64, length as i64, code],
                    // Prefill with 256-wide heads materializes the score matrix.
                    memory_bytes: kv
                        + 3 * heads * m * 256 * size
                        + if m > 1 { 5 * heads * m * length / 2 } else { 0 }
                        + heads * 8 * length * 4 * 2
                        + 192 * MIB,
                    cases: vec![Case {
                        id: format!("hw.sdpa.{name}.h{heads}.kvh2.d256.m{m}.kv{length}.v1"),
                        route: "mlx",
                        variant: [0; 4],
                        shape: shape(&[
                            ("heads", json!(heads)),
                            ("kv_heads", json!(2)),
                            ("head_dim", json!(256)),
                            ("m", json!(m)),
                            ("kv", json!(length)),
                            ("dtype", json!(name)),
                            ("causal", json!(m > 1)),
                        ]),
                        bytes: kv + 2 * heads * m * 256 * size,
                        flops: (4.0 * heads as f64 * m as f64 * visible * 256.0) as u64,
                        metric: if m == 1 {
                            Metric::Bandwidth
                        } else {
                            Metric::Compute
                        },
                    }],
                });
            }
        }
    }
}

fn gdn(groups: &mut Vec<Group>) {
    for heads in [32_u64, 48] {
        for m in [1_u64, 1024, 2048] {
            let state = heads * 128 * 128 * 4;
            let io = m * (2 * 16 + 2 * heads) * 128 * 2;
            // TB12 takes 64 to 4096 rows.
            let routes: &[(i64, &str)] = if m >= 64 {
                &[(0, "mlx"), (1, "scan"), (2, "tb12")]
            } else {
                &[(0, "mlx"), (1, "scan")]
            };
            groups.push(Group {
                kind: "gdn",
                args: vec![heads as i64, m as i64],
                memory_bytes: 8 * state + 8 * io + 64 * MIB,
                cases: routes
                    .iter()
                    .map(|&(code, route)| Case {
                        id: format!("gdn.update.{route}.h{heads}.m{m}.v1"),
                        route,
                        variant: [code, 0, 0, 0],
                        shape: shape(&[
                            ("value_heads", json!(heads)),
                            ("key_heads", json!(16)),
                            ("head_dim", json!(128)),
                            ("m", json!(m)),
                        ]),
                        bytes: 2 * state + io,
                        flops: 7 * m * heads * 128 * 128,
                        metric: Metric::Compute,
                    })
                    .collect(),
            });
        }
    }
}

fn sched(groups: &mut Vec<Group>) {
    let cases = [
        ("hw.sched.sync.v1", [0, 0, 0, 0], 0_u64, "idle synchronize"),
        (
            "hw.sched.fence.v1",
            [1, 0, 0, 0],
            256,
            "one tiny kernel and its fence",
        ),
        (
            "hw.sched.submit.v1",
            [2, 0, 0, 0],
            256,
            "one tiny kernel without a fence",
        ),
        (
            "hw.sched.chain48.group8.v1",
            [3, 8, 0, 0],
            48 * 256,
            "48 tiny kernels, submit every 8",
        ),
        (
            "hw.sched.chain48.group24.v1",
            [3, 24, 0, 0],
            48 * 256,
            "48 tiny kernels, submit every 24",
        ),
        (
            "hw.sched.chain48.serial.v1",
            [3, 48, 0, 0],
            48 * 256,
            "48 tiny kernels, one submit",
        ),
        (
            "hw.sched.clear_cache.v1",
            [4, 0, 0, 0],
            16 * MIB,
            "release a 16 MiB cached buffer",
        ),
    ];
    groups.push(Group {
        kind: "sched",
        args: vec![],
        memory_bytes: 128 * MIB,
        cases: cases
            .iter()
            .map(|&(id, variant, bytes, what)| Case {
                id: id.to_owned(),
                route: "mlx",
                variant,
                shape: shape(&[("operation", json!(what))]),
                bytes,
                flops: 0,
                metric: Metric::Latency,
            })
            .collect(),
    });
}

/// Query and output bytes plus the K/V rows one row reads through its 512 selected blocks.
fn qsa_work(m: u64, heads: u64) -> (u64, u64) {
    let bytes = 2 * 256 * (2 * m * heads + 2 * 2 * 2048 * m.min(16));
    let flops = 4 * heads * 256 * 2048 * m;
    (bytes, flops)
}

fn qsa(groups: &mut Vec<Group>) {
    // Isolated attention over a fixed block selection. Every head count runs at the
    // Flash-Next prefill shape. 16 and 24 heads are the production layers.
    let mut shapes: Vec<(u64, u64, Vec<u64>)> = vec![(2048, 8192, vec![8, 12, 16, 20, 24, 32])];
    for (m, length) in [
        (128, 8192),
        (512, 8192),
        (1024, 8192),
        (4096, 8192),
        (2048, 32768),
        (4096, 32768),
    ] {
        shapes.push((m, length, vec![16, 24]));
    }
    for (m, length, heads) in shapes {
        let mut cases = Vec::new();
        for (code, route) in [(0_i64, "metal"), (1, "nax")] {
            for &h in &heads {
                if route == "nax" && h != 16 && h != 24 {
                    continue;
                }
                let (bytes, flops) = qsa_work(m, h);
                cases.push(Case {
                    id: format!("qsa.attn.{route}.h{h}.m{m}.kv{length}.v1"),
                    route,
                    variant: [code, h as i64, 0, 0],
                    shape: shape(&[
                        ("heads", json!(h)),
                        ("kv_heads", json!(2)),
                        ("gqa", json!(h / 2)),
                        ("head_dim", json!(256)),
                        ("m", json!(m)),
                        ("kv", json!(length)),
                        ("top_blocks", json!(512)),
                        ("block", json!(4)),
                        ("paged", json!(false)),
                    ]),
                    bytes,
                    flops,
                    metric: Metric::Compute,
                });
            }
        }
        let max_heads = *heads.iter().max().unwrap();
        groups.push(Group {
            kind: "qsa_attention",
            args: vec![m as i64, length as i64],
            memory_bytes: 2 * 2 * length * 256 * 2 * 2
                + heads.iter().sum::<u64>() * m * 256 * 2 * 3
                + max_heads * m * 256 * 2 * 4
                + m * 512 * 4 * 4
                + 256 * MIB,
            cases,
        });
    }
    // Score, selection and attention together, as the prefill calls them.
    for (m, length) in [
        (128_u64, 8192_u64),
        (512, 8192),
        (2048, 8192),
        (2048, 32768),
    ] {
        let mut cases = Vec::new();
        for (code, route) in [(0_i64, "metal"), (1, "nax"), (2, "portable")] {
            if route == "portable" && m > 512 {
                continue;
            }
            for h in [16_u64, 24] {
                let (bytes, flops) = qsa_work(m, h);
                cases.push(Case {
                    id: format!("qsa.rows.{route}.h{h}.m{m}.kv{length}.v1"),
                    route,
                    variant: [code, h as i64, 0, 0],
                    shape: shape(&[
                        ("heads", json!(h)),
                        ("kv_heads", json!(2)),
                        ("gqa", json!(h / 2)),
                        ("head_dim", json!(256)),
                        ("m", json!(m)),
                        ("kv", json!(length)),
                        ("top_blocks", json!(512)),
                        ("block", json!(4)),
                        ("paged", json!(false)),
                        ("index_heads", json!(4)),
                        ("index_dim", json!(128)),
                    ]),
                    bytes,
                    flops,
                    metric: Metric::Compute,
                });
            }
        }
        let portable = if m <= 512 { 1536 * MIB } else { 0 };
        groups.push(Group {
            kind: "qsa_rows",
            args: vec![m as i64, length as i64],
            memory_bytes: 2 * 2 * length * 256 * 2 * 2
                + 40 * m * 256 * 2 * 3
                + m * length / 4 * 4 * 2
                + portable
                + 512 * MIB,
            cases,
        });
    }
}

fn hc(groups: &mut Vec<Group>) {
    for h in [2048_u64, 2560] {
        for m in [1024_u64, 2048] {
            let ops = [
                (0_i64, "norm", "fused", 16 * h * m),
                (1, "norm", "reference", 16 * h * m),
                (2, "write_norm", "fused", 26 * h * m),
                (3, "write_norm", "reference", 26 * h * m),
            ];
            groups.push(Group {
                kind: "hc",
                args: vec![h as i64, m as i64],
                memory_bytes: 40 * h * m * 4 + 64 * MIB,
                cases: ops
                    .iter()
                    .map(|&(code, op, route, bytes)| Case {
                        id: format!("hc.{op}.{route}.h{h}.m{m}.v1"),
                        route,
                        variant: [code, 0, 0, 0],
                        shape: shape(&[
                            ("hidden", json!(h)),
                            ("streams", json!(4)),
                            ("m", json!(m)),
                        ]),
                        bytes,
                        flops: 0,
                        metric: Metric::Bandwidth,
                    })
                    .collect(),
            });
        }
        let m = 128_u64;
        groups.push(Group {
            kind: "pipeline",
            args: vec![h as i64, m as i64],
            memory_bytes: 60 * 4 * h * m * 2 * 3 + 64 * MIB,
            cases: [(0_i64, "serial"), (8, "group8"), (24, "group24")]
                .iter()
                .map(|&(every, name)| Case {
                    id: format!("hc.pipeline.{name}.h{h}.m{m}.layers48.v1"),
                    route: "fused",
                    variant: [every, 0, 0, 0],
                    shape: shape(&[
                        ("hidden", json!(h)),
                        ("streams", json!(4)),
                        ("m", json!(m)),
                        ("layers", json!(48)),
                        ("submit_every", json!(every)),
                    ]),
                    bytes: 16 * h * m * 48,
                    flops: 0,
                    metric: Metric::Bandwidth,
                })
                .collect(),
        });
    }
}

const ROW_N: u64 = 8192;
const ROW_K: u64 = 2560;

fn row(groups: &mut Vec<Group>, g: u64, b: u64, gguf: bool) {
    let weights = affine_bytes(ROW_N * ROW_K, g, b);
    let op = if gguf { "row_gguf" } else { "row" };
    let mut cases = Vec::new();
    // The NAX route runs groups of 32 as the explicit C_VERIFY_NAX_QMV_G32 candidate.
    for (code, route) in [(0_i64, "vf"), (1_i64, "mlx"), (2, "nax")] {
        for m in [1, 2, 3, 4, 8] {
            if route == "vf" && m < 2 {
                continue;
            }
            cases.push(Case {
                id: format!("qmv.{op}.{route}.g{g}b{b}.m{m}.v1"),
                route,
                variant: [code, m as i64, 0, 0],
                shape: shape(&[
                    ("m", json!(m)),
                    ("n", json!(ROW_N)),
                    ("k", json!(ROW_K)),
                    ("group", json!(g)),
                    ("bits", json!(b)),
                    ("layout", json!(if gguf { "gguf" } else { "affine" })),
                ]),
                bytes: weights + m * (ROW_K + ROW_N) * 2,
                flops: 2 * m * ROW_N * ROW_K,
                metric: Metric::Bandwidth,
            });
        }
    }
    groups.push(Group {
        kind: "row",
        args: vec![g as i64, b as i64, i64::from(gguf)],
        memory_bytes: 3 * weights + 32 * MIB + 128 * MIB,
        cases,
    });
}

const MOE_EXPERTS: u64 = 24;
const MOE_TOP: u64 = 10;

fn moe(groups: &mut Vec<Group>, g: u64, b: u64, gguf: bool) {
    let expert = 3 * affine_bytes(640 * 2560, g, b);
    let rows: &[u64] = if gguf { &[1, 2, 4] } else { &[1, 2, 3, 4] };
    let op = if gguf { "decode_gguf" } else { "decode" };
    let mut cases = Vec::new();
    for (code, route) in [(0_i64, "vf"), (1_i64, "mlx")] {
        for &m in rows {
            let mut touched: Vec<u64> = (0..m * MOE_TOP)
                .map(|i| (i * 7 + 3) % MOE_EXPERTS)
                .collect();
            touched.sort_unstable();
            touched.dedup();
            cases.push(Case {
                id: format!("moe.{op}.{route}.g{g}b{b}.m{m}.v1"),
                route,
                variant: [code, m as i64, 0, 0],
                shape: shape(&[
                    ("m", json!(m)),
                    ("hidden", json!(2560)),
                    ("intermediate", json!(640)),
                    ("experts", json!(MOE_EXPERTS)),
                    ("top", json!(MOE_TOP)),
                    ("group", json!(g)),
                    ("bits", json!(b)),
                    ("layout", json!(if gguf { "gguf" } else { "affine" })),
                ]),
                bytes: touched.len() as u64 * expert,
                flops: 2 * m * MOE_TOP * 3 * 640 * 2560,
                metric: Metric::Bandwidth,
            });
        }
    }
    groups.push(Group {
        kind: "moe",
        args: vec![g as i64, b as i64, i64::from(gguf)],
        memory_bytes: 3 * MOE_EXPERTS * expert + 128 * MIB,
        cases,
    });
}

fn decode(groups: &mut Vec<Group>) {
    for g in [32_u64, 64] {
        for b in [4_u64, 5, 6, 8] {
            row(groups, g, b, false);
        }
    }
    for g in [32_u64, 64] {
        for b in [4_u64, 5, 6, 8] {
            moe(groups, g, b, false);
        }
    }
    // GGUF Q4_K and Q6_K weights repacked by the engine against the same kernels.
    row(groups, 32, 4, true);
    row(groups, 64, 8, true);
    moe(groups, 32, 4, true);
}

fn prefill_moe(groups: &mut Vec<Group>) {
    const EXPERTS: u64 = 512;
    const TOP: u64 = 10;
    for g in [32_u64, 64] {
        let weights = 2 * EXPERTS * affine_bytes(640 * 2560, g, 4);
        let mut cases = Vec::new();
        for (code, route) in [(0_i64, "nax"), (1, "mlx")] {
            for m in [1024_u64, 2048, 4096] {
                cases.push(Case {
                    id: format!("moe.prefill_gate_up.{route}.e{EXPERTS}.g{g}b4.m{m}.v1"),
                    route,
                    variant: [code, m as i64, 0, 0],
                    shape: shape(&[
                        ("m", json!(m)),
                        ("hidden", json!(2560)),
                        ("intermediate", json!(640)),
                        ("experts", json!(EXPERTS)),
                        ("top", json!(TOP)),
                        ("group", json!(g)),
                        ("bits", json!(4)),
                        // Routes arrive sorted by expert. Segment routing is not timed.
                        ("stage", json!("mapped_gate_up")),
                    ]),
                    bytes: weights + m * TOP * (2560 + 640) * 2,
                    flops: 2 * 2 * m * TOP * 640 * 2560,
                    metric: Metric::Compute,
                });
            }
        }
        groups.push(Group {
            kind: "prefill_moe",
            args: vec![g as i64],
            memory_bytes: weights + 7168 * TOP * (2560 * 2 + 640 * 2 * 4) + 256 * MIB,
            cases,
        });
    }
}

/// Experts of one DeepSeek-V4.1 layer, which the GPTQ cases scale one batch up to.
const GPTQ_LAYER_EXPERTS: u64 = 384;

/// Calibrated 2/3-bit quantization of a batch of DeepSeek-V4.1 routed experts: the CPU
/// factors each Hessian and the GPU sweeps gate and up (both widths in one pass) and the
/// down projection in act order. One timed round is one batch.
fn gptq(groups: &mut Vec<Group>) {
    const HIDDEN: u64 = 5120;
    const INTERMEDIATE: u64 = 2304;
    const GIB: u64 = 1 << 30;
    for batch in [8_u64, 16, 32] {
        // Factor and triangular inverse (2/3 d^3 each pair), the panel error sweeps and
        // trailing updates (rows x d^2), for gate/up (four candidate row sets) and down.
        let factor = 2 * (HIDDEN.pow(3) + INTERMEDIATE.pow(3)) / 3;
        let sweep = 4 * INTERMEDIATE * HIDDEN * HIDDEN + HIDDEN * INTERMEDIATE * INTERMEDIATE;
        groups.push(Group {
            kind: "gptq",
            args: vec![batch as i64],
            // Per expert: Hessian, factor, its host copy, gate/up weights twice, codes, down.
            memory_bytes: batch * GIB + GIB,
            cases: vec![Case {
                id: format!("quantize.dsv41_gptq.e{batch}.v1"),
                route: "amx_metal",
                variant: [0, 0, 0, 0],
                shape: shape(&[
                    ("experts", json!(batch)),
                    ("layer_experts", json!(GPTQ_LAYER_EXPERTS)),
                    ("hidden", json!(HIDDEN)),
                    ("intermediate", json!(INTERMEDIATE)),
                    ("group", json!(64)),
                    ("gate_up_bits", json!([2, 3])),
                    ("down_bits", json!(3)),
                    ("down_order", json!("act")),
                ]),
                bytes: 0,
                flops: batch * (factor + sweep),
                metric: Metric::Compute,
            }],
        });
    }
}

fn nax41(groups: &mut Vec<Group>) {
    const N: u64 = 4096;
    const SPECS: [(&str, i64, &str, i64, i64, i64, u64); 11] = [
        ("int8", 0, "tgsram", 0, 64, 4, 1),
        ("int8", 0, "inline", 1, 64, 4, 1),
        ("int8", 0, "tgsram", 0, 32, 4, 1),
        ("int8", 0, "tgsram", 0, 64, 1, 1),
        ("uint8", 3, "tgsram", 0, 64, 4, 1),
        ("fp8", 1, "tgsram", 0, 64, 4, 1),
        ("fp8", 1, "inline", 1, 64, 4, 1),
        ("fp8", 1, "tgsram", 0, 32, 4, 1),
        ("fp8", 1, "tgsram", 0, 64, 1, 1),
        ("fp4", 2, "tgsram", 0, 64, 4, 0),
        ("fp4", 2, "inline", 1, 64, 4, 0),
    ];
    let cases = SPECS
        .iter()
        .map(|&(dtype_name, dt, layout_name, lay, bk, sg, elem_bytes)| {
            let in_bytes = if elem_bytes == 0 {
                N * N / 2
            } else {
                N * N * elem_bytes
            };
            Case {
                id: format!("hw.nax41.{dtype_name}.{layout_name}.sg{sg}.bk{bk}.n{N}.v1"),
                route: "nax41",
                variant: [dt, lay, bk, sg],
                shape: shape(&[
                    ("m", json!(N)),
                    ("n", json!(N)),
                    ("k", json!(N)),
                    ("dtype", json!(dtype_name)),
                    ("layout", json!(layout_name)),
                    ("bk", json!(bk)),
                    ("simdgroups", json!(sg)),
                ]),
                bytes: 2 * in_bytes + N * N * 4,
                flops: 2 * N * N * N,
                metric: Metric::Compute,
            }
        })
        .collect();
    groups.push(Group {
        kind: "nax41",
        args: vec![N as i64],
        memory_bytes: 512 * MIB,
        cases,
    });

    // Separate worker group for swizzled INT8 tensor_inline ceiling probes so timing stays
    // isolated from the multi-dtype group above.
    const SWZ_SPECS: [(&str, i64, i64, i64, i64, i64); 4] = [
        ("inline", 1, 64, 64, 64, 3),
        ("inline", 1, 128, 64, 128, 3),
        ("inline", 1, 64, 128, 128, 3),
        ("m40_inline", 2, 128, 64, 128, 3),
    ];
    let swz_cases = SWZ_SPECS
        .iter()
        .map(|&(layout_name, lay, bm, bn, bk, swz)| {
            let packed = 4 | (swz << 8) | (bm << 16) | (bn << 24);
            Case {
                id: format!("hw.nax41.int8.{layout_name}.swz{swz}.{bm}x{bn}x{bk}.n{N}.v1"),
                route: if lay == 2 { "nax" } else { "nax41" },
                variant: [0, lay, bk, packed],
                shape: shape(&[
                    ("m", json!(N)),
                    ("n", json!(N)),
                    ("k", json!(N)),
                    ("dtype", json!("int8")),
                    ("layout", json!(layout_name)),
                    ("bm", json!(bm)),
                    ("bn", json!(bn)),
                    ("bk", json!(bk)),
                    ("swizzle_log", json!(swz)),
                    ("simdgroups", json!(4)),
                ]),
                bytes: 2 * N * N + N * N * 4,
                flops: 2 * N * N * N,
                metric: Metric::Compute,
            }
        })
        .collect();
    groups.push(Group {
        kind: "nax41",
        args: vec![N as i64],
        memory_bytes: 512 * MIB,
        cases: swz_cases,
    });
}

/// Every group in run order: hardware rulers first, then engine kernels.
pub fn groups() -> Vec<Group> {
    let mut groups = Vec::new();
    memory(&mut groups);
    gemm(&mut groups);
    nax41(&mut groups);
    sched(&mut groups);
    qmm(&mut groups);
    gather(&mut groups);
    sdpa(&mut groups);
    gdn(&mut groups);
    qsa(&mut groups);
    hc(&mut groups);
    decode(&mut groups);
    prefill_moe(&mut groups);
    gptq(&mut groups);
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn ids_are_unique_versioned_and_stable_in_count() {
        let groups = groups();
        let mut seen = HashSet::new();
        for group in &groups {
            assert!(!group.cases.is_empty(), "{} has no cases", group.kind);
            for case in &group.cases {
                assert!(case.id.ends_with(".v1"), "{}", case.id);
                assert!(
                    case.id.chars().all(|c| c.is_ascii_lowercase()
                        || c.is_ascii_digit()
                        || c == '.'
                        || c == '_'),
                    "{}",
                    case.id
                );
                assert!(seen.insert(case.id.clone()), "duplicate {}", case.id);
            }
        }
        // A new case is a deliberate change: update the count with it.
        assert_eq!(seen.len(), 775);
    }

    #[test]
    fn regression_ids_exist() {
        let ids: HashSet<String> = groups()
            .into_iter()
            .flat_map(|g| g.cases)
            .map(|c| c.id)
            .collect();
        for id in [
            "qsa.attn.metal.h24.m2048.kv8192.v1",
            "qsa.attn.metal.h16.m2048.kv8192.v1",
            "qsa.attn.nax.h24.m2048.kv8192.v1",
            "hw.read.f32.1024mib.v1",
            "hw.gemm.bf16.n4096.v1",
            "hw.nax41.int8.inline.sg4.bk64.n4096.v1",
            "hw.nax41.fp8.inline.sg4.bk64.n4096.v1",
            "hw.nax41.int8.inline.swz3.64x64x64.n4096.v1",
            "hw.nax41.int8.inline.swz3.128x64x128.n4096.v1",
            "hw.nax41.int8.inline.swz3.64x128x128.n4096.v1",
            "hw.nax41.int8.m40_inline.swz3.128x64x128.n4096.v1",
        ] {
            assert!(ids.contains(id), "{id}");
        }
    }

    #[test]
    fn default_groups_fit_a_16_gib_host_budget() {
        // The budget of a 16 GiB host with a 12 GiB Metal working set. Only the 4 GiB
        // memory passes, 24-head prefill attention over 32K keys and GPTQ of a batch of
        // full-size experts need a larger host.
        let budget = (16_u64 << 30) / 4;
        for group in groups() {
            let large = (group.kind == "mem" && group.args[0] == 4096)
                || (group.kind == "sdpa" && group.args[..3] == [24, 2048, 32768])
                || group.kind == "gptq";
            assert_eq!(
                group.memory_bytes > budget,
                large,
                "{} {:?}",
                group.kind,
                group.args
            );
        }
    }
}
