//! Precision plans and exact kernel routing.
//!
//! A [`Plan`] is the single source of truth for every lossy knob. `Plan::EXACT` (zero) must
//! reproduce the qualified exact trajectories bit for bit. Each nonzero bit is an orthogonal
//! knob that a certification table may enable per model, context bucket and batch width.
//!
//! [`KernelRouting`] carries the exact-preserving kernel switches that the native library
//! used to latch from the process environment. Rust parses the environment once per model
//! and passes the result through the FFI, so native code never calls `getenv` for them.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

/// Requested precision of one request or of the whole CLI run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PrecisionMode {
    /// Use the certified plan for this model, context bucket and width.
    #[default]
    Auto,
    /// Always run `Plan::EXACT`.
    Exact,
    /// Allow explicit acceleration knobs that change the sampling schedule or skip fallback.
    Fast,
    /// Allow certified veryfast acceleration knobs with objective quality recovery.
    VeryFast,
}

impl PrecisionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Exact => "exact",
            Self::Fast => "fast",
            Self::VeryFast => "veryfast",
        }
    }

    /// True when the mode inherits certified `auto` defaults (MTP, ragged cohort
    /// prefill and certified plans). `Exact` keeps bit-exact paths only.
    pub const fn allows_certified_defaults(self) -> bool {
        matches!(self, Self::Auto | Self::Fast | Self::VeryFast)
    }
}

impl FromStr for PrecisionMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "exact" => Ok(Self::Exact),
            "fast" => Ok(Self::Fast),
            "veryfast" => Ok(Self::VeryFast),
            _ => Err(format!("--precision must be auto, exact, fast or veryfast, not {value:?}")),
        }
    }
}

impl fmt::Display for PrecisionMode {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        output.write_str(self.as_str())
    }
}

/// Requested precision of one image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ImagePrecision {
    Exact,
    #[default]
    Auto,
    Fast,
    VeryFast,
}

impl ImagePrecision {
    pub const ALL: [Self; 4] = [Self::Exact, Self::Auto, Self::Fast, Self::VeryFast];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Auto => "auto",
            Self::Fast => "fast",
            Self::VeryFast => "veryfast",
        }
    }
}

impl From<PrecisionMode> for ImagePrecision {
    fn from(mode: PrecisionMode) -> Self {
        match mode {
            PrecisionMode::Exact => Self::Exact,
            PrecisionMode::Auto => Self::Auto,
            PrecisionMode::Fast => Self::Fast,
            PrecisionMode::VeryFast => Self::VeryFast,
        }
    }
}

impl FromStr for ImagePrecision {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|precision| precision.as_str() == value)
            .ok_or_else(|| format!("Image precision must be exact, auto, fast or veryfast, not {value:?}"))
    }
}

impl fmt::Display for ImagePrecision {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        output.write_str(self.as_str())
    }
}

/// Bit set of lossy knobs. Keep in sync with `native/precision.hpp`.
///
/// Bit ranges:
/// - `0..8`, `20..24`, `25..27` C class, compute precision (may act in prefill and decode).
/// - `8..12`  K class, cache representations and quantized prefill paths.
/// - `12..20` W class, hot weight overlays (decode only).
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(transparent)]
pub struct Plan(pub u32);

impl Plan {
    pub const EXACT: Self = Self(0);

    // C class.
    pub const C_BAILING_PREFILL: Self = Self(1 << 5);
    pub const C_ERNIE55_PREFILL: Self = Self(1 << 6);
    pub const C_QWEN_DFLASH_QMM: Self = Self(1 << 7);
    pub const C_VERIFY_NAX_QMV: Self = Self(1 << 20);
    pub const C_VERIFY_NAX_SDPA: Self = Self(1 << 21);
    /// Metal 4 NAX sparse attention for compatible DeepSeek prefill chunks of at least 16 rows.
    pub const C_DS41_PREFILL: Self = Self(1 << 22);

    // K class.
    /// Rotated symmetric 4-bit KV cache with BF16 sink prefix for Qwen3.8-27B on NAX GPUs.
    pub const K_QWEN27_ROT4_KV: Self = Self(1 << 8);
    /// Full DeepSeek-V4.1 Trellis INT8 G128 NAX prefill (routed gate, up, down, and dense FFN).
    pub const K_DS41_PREFILL_INT8: Self = Self(1 << 10);
    pub const DS41_PREFILL_NAX: Self = Self(
        Self::C_DS41_PREFILL.0 | Self::K_DS41_PREFILL_INT8.0,
    );

    pub const C_MASK: Self = Self(0x0070_00ff);
    pub const K_MASK: Self = Self(0x0000_0f00);
    pub const W_MASK: Self = Self(0x000f_f000);
    /// Knobs that may only act in decode. Prefill always keeps a clean exact frontier.
    pub const DECODE_ONLY: Self = Self(
        Self::W_MASK.0
            | Self::C_QWEN_DFLASH_QMM.0
            | Self::C_VERIFY_NAX_QMV.0
            | Self::C_VERIFY_NAX_SDPA.0,
    );

    /// Knobs that act only in prefill. Decode ignores them, so they never block MTP.
    pub const PREFILL_ONLY: Self = Self(
        Self::C_BAILING_PREFILL.0
            | Self::C_ERNIE55_PREFILL.0
            | Self::C_DS41_PREFILL.0
            | Self::K_DS41_PREFILL_INT8.0,
    );

    /// Decode knobs restricted to greedy lanes.
    pub const GREEDY_DECODE_ONLY: Self = Self(
        Self::C_VERIFY_NAX_QMV.0
            | Self::C_VERIFY_NAX_SDPA.0,
    );

    /// Every knob this build defines, with its stable receipt name.
    pub const KNOWN: [(Self, &'static str); 8] = [
        (Self::C_BAILING_PREFILL, "C_BAILING_PREFILL"),
        (Self::C_ERNIE55_PREFILL, "C_ERNIE55_PREFILL"),
        (Self::C_QWEN_DFLASH_QMM, "C_QWEN_DFLASH_QMM"),
        (Self::K_QWEN27_ROT4_KV, "K_QWEN27_ROT4_KV"),
        (Self::C_VERIFY_NAX_QMV, "C_VERIFY_NAX_QMV"),
        (Self::C_VERIFY_NAX_SDPA, "C_VERIFY_NAX_SDPA"),
        (Self::C_DS41_PREFILL, "C_DS41_PREFILL"),
        (Self::K_DS41_PREFILL_INT8, "K_DS41_PREFILL_INT8"),
    ];

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn is_exact(self) -> bool {
        self.0 == 0
    }

    /// True when prefill produces a state or logits distinct from `Plan::EXACT`.
    pub const fn prefill_differs(self) -> bool {
        !self.for_prefill().is_exact()
    }

    pub const fn allows_mtp(self, kind: ModelKind) -> bool {
        let decode = self.for_decode();
        match kind {
            ModelKind::Qwen27 => decode
                .without(
                    Self::C_VERIFY_NAX_QMV
                        .union(Self::C_VERIFY_NAX_SDPA)
                        .union(Self::K_QWEN27_ROT4_KV),
                )
                .is_exact(),
            ModelKind::Qwen4Moe35B | ModelKind::FlashNext => {
                decode.without(Self::C_VERIFY_NAX_QMV).is_exact()
            }
            // The explicit NAX remote attention candidate keeps DSpark verification.
            ModelKind::Inkling2 => decode.without(Self::C_VERIFY_NAX_SDPA).is_exact(),
            _ => decode.is_exact(),
        }
    }

    /// DFlash2 accepts exact verification, Qwen27 NAX, QMM, and rotated KV candidates, Inkling2 NAX SDPA, and Flash-Next/Qwen4 NAX QMV.
    pub fn allows_dflash2(self, kind: ModelKind) -> bool {
        let qwen27_plan = self.without(Self::K_QWEN27_ROT4_KV);
        self.is_exact()
            || (kind == ModelKind::Qwen27
                && matches!(
                    qwen27_plan,
                    Self::EXACT
                        | Self::C_QWEN_DFLASH_QMM
                        | Self::C_VERIFY_NAX_SDPA
                        | Self::C_VERIFY_NAX_QMV
                        | Self::DFLASH2_NAX_VERIFY
                ))
            || (kind == ModelKind::Inkling2 && self == Self::C_VERIFY_NAX_SDPA)
            || (matches!(kind, ModelKind::FlashNext | ModelKind::Qwen4Moe35B)
                && self == Self::C_VERIFY_NAX_QMV)
    }

    pub const DFLASH2_NAX_VERIFY: Self = Self::C_VERIFY_NAX_QMV.union(Self::C_VERIFY_NAX_SDPA);

    /// Single-lane DFlash2 uses the same model allowlist as batched DFlash2.
    pub fn allows_single_dflash2(self, kind: ModelKind) -> bool {
        self.allows_dflash2(kind)
    }

    /// Attribute the projection bit only to committed blocks that launched the eight-row kernel.
    pub fn exercised_dflash2(self, qmv_hit: bool) -> Self {
        if qmv_hit { self } else { self.without(Self::C_VERIFY_NAX_QMV) }
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    fn known_mask() -> u32 {
        Self::KNOWN.iter().fold(0, |mask, (bit, _)| mask | bit.0)
    }

    /// Reject unknown bits.
    pub fn validate(self) -> Result<Self, String> {
        let unknown = self.0 & !Self::known_mask();
        if unknown != 0 {
            return Err(format!("plan {:#x} has unknown bits {unknown:#x}", self.0));
        }
        Ok(self)
    }

    /// Strip decode-only knobs for a prefill call.
    pub const fn for_prefill(self) -> Self {
        self.without(Self::DECODE_ONLY)
    }

    /// Strip DeepSeek NAX prefill plans when the model is not DeepSeek-V4.1 or the device lacks NAX.
    pub const fn admit_dsv41_prefill(self, model: ModelKind, has_nax: bool) -> Self {
        if matches!(model, ModelKind::DeepSeek41) && has_nax {
            self
        } else {
            self.without(Self::DS41_PREFILL_NAX)
        }
    }

    /// Strip rotated 4-bit KV when the model is not Qwen3.8-27B or the device lacks Metal 4 NAX.
    pub const fn admit_qwen27_rot4_kv(self, model: ModelKind, has_nax: bool) -> Self {
        if matches!(model, ModelKind::Qwen27) && has_nax {
            self
        } else {
            self.without(Self::K_QWEN27_ROT4_KV)
        }
    }

    /// Keep NAX decode attention only when the model and device support it.
    pub(crate) fn admit_nax_sdpa(self, supported: impl FnOnce() -> bool) -> Self {
        if self.contains(Self::C_VERIFY_NAX_SDPA) && !supported() {
            self.without(Self::C_VERIFY_NAX_SDPA)
        } else {
            self
        }
    }

    /// Keep width-invariant decode plans unchanged.
    pub const fn for_decode_width(self, _active: usize) -> Self {
        self
    }

    /// Apply the width guard only to a scheduler-selected NAX plan.
    pub const fn for_active_decode_width(self, active: usize, guard_nax: bool) -> Self {
        let plan = self.for_decode_width(active);
        if guard_nax && active < 2 {
            plan.without(Self::C_VERIFY_NAX_QMV)
        } else {
            plan
        }
    }

    /// Strip greedy-only decode knobs for sampled or constrained lanes.
    pub const fn for_sampled_decode(self) -> Self {
        self.without(Self::GREEDY_DECODE_ONLY)
    }

    /// Strip prefill-only knobs for a decode call.
    pub const fn for_decode(self) -> Self {
        self.without(Self::PREFILL_ONLY)
    }

    /// Return the stable names of the set bits.
    pub fn names(self) -> Vec<&'static str> {
        Self::KNOWN.iter().filter(|(bit, _)| self.contains(*bit)).map(|(_, name)| *name).collect()
    }
}

impl std::ops::BitOr for Plan {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        self.union(other)
    }
}

impl fmt::Debug for Plan {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_exact() {
            return output.write_str("Plan::EXACT");
        }
        write!(output, "Plan({:#x}:{})", self.0, self.names().join("|"))
    }
}

/// Model families the certification table distinguishes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    Qwen27,
    FlashNext,
    Qwen4Moe35B,
    Glm53,
    DeepSeek41,
    Bailing,
    Inkling2,
    Ernie55,
    Moss,
    NemoChonk,
}

/// Context buckets of the certification table. A request belongs to the smallest bucket
/// that holds its full context (prompt plus generation budget).
pub const CONTEXT_BUCKETS: [usize; 6] = [8 * 1024, 16 * 1024, 32 * 1024, 64 * 1024, 256 * 1024, usize::MAX];

pub fn context_bucket(context_len: usize) -> usize {
    CONTEXT_BUCKETS.iter().position(|&limit| context_len <= limit).unwrap_or(CONTEXT_BUCKETS.len() - 1)
}

/// One certified promotion. Each entry names the receipt that qualified it.
#[derive(Clone, Copy, Debug)]
pub struct Certification {
    pub model: ModelKind,
    /// Inclusive range of [`CONTEXT_BUCKETS`] indices.
    pub buckets: (usize, usize),
    /// Inclusive range of batch widths.
    pub widths: (usize, usize),
    pub external_draft: bool,
    pub plan: Plan,
    /// SHA-256 of the all-green gate receipt that promoted this entry.
    pub receipt_sha256: &'static str,
}

/// Version of the certification table. Bump it when certification changes.
pub const CERTIFICATION_VERSION: u32 = 11;

const QWEN27_DFLASH2_QMV_RECEIPT_SHA256: &str =
    "f2c931701804f8e97a00ecd501f47383e8c008f397143582d9c7a9c11fcf8281";

/// Certified `auto` promotions. An entry qualifies in one of two ways. It passes the full
/// offline lossy gate and the un-truncated paired session benchmark blind holdout. Or it is a
/// named FP32 reference tolerance exception in `AGENTS.md` with an all-green structural
/// rollback and width receipt, native MTP parity or external draft verification, and a paired
/// session benchmark without accuracy loss. The lossy gate thresholds stay the same for both.
///
/// `C_VERIFY_NAX_QMV` qualifies as such an exception for two to four greedy lanes on Qwen3.8-27B
/// and Qwen4-35B-A3B at every context length on NAX GPUs. `C_VERIFY_NAX_SDPA` qualifies as such
/// an exception for one to four greedy lanes on Qwen3.8-27B at every context length on NAX GPUs,
/// including external DFlash2 verification. One eligible external Qwen27 lane also uses
/// `C_VERIFY_NAX_QMV` for eight-row verification.
/// Inkling-2 uses `C_VERIFY_NAX_SDPA` within FP32 reference tolerance for one to four
/// greedy lanes at every context length on NAX GPUs, including native DSpark verification.
/// DeepSeek-V4.1 uses `C_DS41_PREFILL` for compatible sparse attention in prefill chunks
/// of at least 16 rows on NAX GPUs. Its decode plan stays exact.
/// `--precision exact` and GPUs without NAX keep exact kernels. Sampled and constrained
/// lanes keep exact decode kernels.
pub const AUTO_CERTIFIED: &[Certification] = &[
    Certification {
        model: ModelKind::Qwen27,
        buckets: (0, 5),
        widths: (2, 4),
        external_draft: false,
        plan: Plan::C_VERIFY_NAX_QMV,
        receipt_sha256: "01bfbf08278ea7887cfcd1116610c514839181186320c0de6eba7e50bde1164e",
    },
    Certification {
        model: ModelKind::Qwen4Moe35B,
        buckets: (0, 5),
        widths: (2, 4),
        external_draft: false,
        plan: Plan::C_VERIFY_NAX_QMV,
        receipt_sha256: "1b9f60cd4d1b458fd84ad6b54f86e10f229eea9983c588b7b5f9fad96491638c",
    },
    Certification {
        model: ModelKind::Qwen27,
        buckets: (0, 5),
        widths: (1, 4),
        external_draft: false,
        plan: Plan::C_VERIFY_NAX_SDPA,
        receipt_sha256: "96edf7e2453839233ff1f3dafd80608eac935f27f2481e960a7e55a30c9b7ac8",
    },
    Certification {
        model: ModelKind::Qwen27,
        buckets: (0, 5),
        widths: (1, 4),
        external_draft: true,
        plan: Plan::C_VERIFY_NAX_SDPA,
        receipt_sha256: "1f4acc9fa28d2704fb7cebfb22e76b64e5a0d9a1977d515ad8fbebe62579acfa",
    },
    Certification {
        model: ModelKind::Qwen27,
        buckets: (0, 5),
        widths: (1, 1),
        external_draft: true,
        plan: Plan::C_VERIFY_NAX_QMV,
        receipt_sha256: QWEN27_DFLASH2_QMV_RECEIPT_SHA256,
    },
    Certification {
        model: ModelKind::Inkling2,
        buckets: (0, CONTEXT_BUCKETS.len() - 1),
        widths: (1, 4),
        external_draft: false,
        plan: Plan::C_VERIFY_NAX_SDPA,
        receipt_sha256: "857f938d7f0ed9f347bd9d3265b33841bbe40d1f3dc9893598794867b93ee372",
    },
    Certification {
        model: ModelKind::DeepSeek41,
        buckets: (0, 5),
        widths: (1, usize::MAX),
        external_draft: false,
        plan: Plan::C_DS41_PREFILL,
        receipt_sha256: "935e42ed7669082dfc9da1c18910422a9d865b002965f2c54fb0d0b6ef032f61",
    },
];

/// Certified `fast` promotions layered on top of `AUTO_CERTIFIED`.
pub const FAST_CERTIFIED: &[Certification] = &[];

/// Certified `veryfast` promotions layered on top of `AUTO_CERTIFIED` and `FAST_CERTIFIED`.
///
/// DeepSeek-V4.1 uses `K_DS41_PREFILL_INT8` (combined with `C_DS41_PREFILL` as `0x400400`)
/// for full INT8 trellis prefill on NAX GPUs. Its decode plan stays exact. Models without an
/// entry here safely inherit their certified `fast` and `auto` plans.
pub const VERYFAST_CERTIFIED: &[Certification] = &[
    Certification {
        model: ModelKind::DeepSeek41,
        buckets: (0, 5),
        widths: (1, usize::MAX),
        external_draft: false,
        plan: Plan::K_DS41_PREFILL_INT8,
        receipt_sha256: "251d5ed39c764ac780fce483486c16d3b986ad7fbfc7c34a5b98606db96c04f4",
    },
];

fn lookup(table: &[Certification], model: ModelKind, context_len: usize, max_width: usize, external_draft: bool) -> Plan {
    let bucket = context_bucket(context_len);
    table
        .iter()
        .filter(|entry| {
            entry.external_draft == external_draft
                && entry.model == model
                && (entry.buckets.0..=entry.buckets.1).contains(&bucket)
                && (entry.widths.0..=entry.widths.1).contains(&max_width)
        })
        .fold(Plan::EXACT, |plan, entry| plan | entry.plan)
}

/// Look up the certified `auto` plan.
pub fn auto_plan_for(model: ModelKind, context_len: usize, max_width: usize) -> Plan {
    auto_plan_for_draft(model, context_len, max_width, false)
}

pub fn auto_plan_for_draft(model: ModelKind, context_len: usize, max_width: usize, external_draft: bool) -> Plan {
    if !external_draft && model == ModelKind::Bailing {
        // Ling prefill kernels have a tolerance-qualified Auto exception.
        Plan::C_BAILING_PREFILL
    } else if !external_draft && model == ModelKind::Ernie55 {
        // Preserve the existing wide prefill route.
        Plan::C_ERNIE55_PREFILL
    } else {
        lookup(AUTO_CERTIFIED, model, context_len, max_width, external_draft)
    }
}

/// Resolve the eligible NAX bits of an external DFlash2 plan using the exact bits the caller
/// requested explicitly, so automatic bits keep their graceful fallback when `explicit_bits` is
/// zero or names an orthogonal knob.
pub fn admit_dflash2_nax_with_explicit(
    plan: Plan,
    explicit_bits: Plan,
    (width, special, observe_margins): (usize, bool, bool),
    has_dflash_qmv: impl FnOnce() -> bool,
    has_sdpa: impl FnOnce() -> bool,
) -> Result<Plan, String> {
    if !plan.intersects(Plan::DFLASH2_NAX_VERIFY) {
        return Ok(plan);
    }
    let qmv = plan.contains(Plan::C_VERIFY_NAX_QMV);
    let explicit_qmv = explicit_bits.contains(Plan::C_VERIFY_NAX_QMV);
    let qmv_width_ok = (1..=4).contains(&width);
    if explicit_qmv && qmv && (!qmv_width_ok || special || observe_margins) {
        return Err("DFlash2 NAX projection requires greedy unconstrained lanes within supported width without margin capture".into());
    }
    if special {
        return Ok(plan.without(Plan::DFLASH2_NAX_VERIFY).for_sampled_decode());
    }
    if plan.contains(Plan::C_VERIFY_NAX_SDPA) && !has_sdpa() {
        if explicit_qmv && qmv {
            return Err("Stacked DFlash2 verification requires NAX SDPA".into());
        }
        return Ok(plan.without(Plan::DFLASH2_NAX_VERIFY));
    }
    if qmv && (!qmv_width_ok || observe_margins || !has_dflash_qmv()) {
        if explicit_qmv {
            return Err("DFlash2 NAX projection requires a Q4 draft with at least eight rows and supported affine target projections on a NAX GPU".into());
        }
        return Ok(plan.without(Plan::C_VERIFY_NAX_QMV));
    }
    Ok(plan)
}

/// Parse an optional `VESPERFORGE_CANDIDATE_PLAN` value without panicking.
pub fn parse_candidate_plan_override(raw: Option<&str>) -> Result<Option<Plan>, String> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if let Some(&(plan, _)) = Plan::KNOWN.iter().find(|(_, name)| *name == trimmed) {
        return Ok(Some(plan));
    }
    let bits = match trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
        Some(hex) => u32::from_str_radix(hex, 16),
        None => trimmed.parse::<u32>(),
    }
    .map_err(|e| format!("invalid VESPERFORGE_CANDIDATE_PLAN={trimmed:?}: {e}"))?;
    Plan(bits)
        .validate()
        .map(Some)
        .map_err(|e| format!("invalid VESPERFORGE_CANDIDATE_PLAN={trimmed:?}: {e}"))
}

/// Read and validate `VESPERFORGE_CANDIDATE_PLAN` from the process environment.
pub fn candidate_plan_override() -> Result<Option<Plan>, String> {
    let Some(raw) = std::env::var_os("VESPERFORGE_CANDIDATE_PLAN") else {
        return Ok(None);
    };
    let text = raw
        .into_string()
        .map_err(|_| "invalid VESPERFORGE_CANDIDATE_PLAN: expected UTF-8".to_owned())?;
    parse_candidate_plan_override(Some(&text))
}

/// Normalize decode-step plans for a group of active lanes.
pub fn effective_decode_plans(plans: &[Plan]) -> Vec<Plan> {
    effective_decode_plans_with_nax_guard(plans, |_| false)
}

/// Group prefill-only exact-decode lanes independently of prefill candidates while keeping explicit NAX decode candidates active.
pub fn effective_decode_plans_with_nax_guard(
    plans: &[Plan], guard_nax: impl Fn(usize) -> bool,
) -> Vec<Plan> {
    let prefill_only_decode_exact = Plan::DS41_PREFILL_NAX;
    plans.iter().enumerate().map(|(lane, &plan)| {
        let plan = plan.without(prefill_only_decode_exact);
        if plan.intersects(Plan::C_VERIFY_NAX_QMV) {
            let matching = plans.iter().filter(|&&other| other.without(prefill_only_decode_exact) == plan).count();
            plan.for_active_decode_width(matching, guard_nax(lane))
        } else {
            plan
        }
    }).collect()
}

/// Normalize plain-decode plans. DeepSeek keeps narrow group-64 affine NAX dense projections
/// from 4 Q4 or 6 Q8 rows and enables NAX sparse attention, wide projections and routed MoE
/// from 16 rows.
pub fn effective_plain_decode_plans(
    plans: &[Plan], guard_nax: impl Fn(usize) -> bool,
) -> Vec<Plan> {
    effective_decode_plans_with_nax_guard(plans, guard_nax)
}

/// Resolve a request's mode to a plan, returning an error on invalid `VESPERFORGE_CANDIDATE_PLAN`.
pub fn try_resolve(
    mode: PrecisionMode,
    model: ModelKind,
    context_len: usize,
    max_width: usize,
) -> Result<Plan, String> {
    try_resolve_for_draft(mode, model, context_len, max_width, false)
}

pub fn try_resolve_for_draft(
    mode: PrecisionMode,
    model: ModelKind,
    context_len: usize,
    max_width: usize,
    external_draft: bool,
) -> Result<Plan, String> {
    let candidate = if mode == PrecisionMode::Exact { None } else { candidate_plan_override()? };
    resolve_with_candidate(mode, model, context_len, max_width, external_draft, candidate).validate()
}

pub fn resolve_with_candidate(
    mode: PrecisionMode, model: ModelKind, context_len: usize, max_width: usize, external_draft: bool,
    candidate: Option<Plan>,
) -> Plan {
    if mode == PrecisionMode::Exact {
        return Plan::EXACT;
    }
    let auto = auto_plan_for_draft(model, context_len, max_width, external_draft);
    let base = match mode {
        PrecisionMode::Exact => Plan::EXACT,
        PrecisionMode::Auto => auto,
        PrecisionMode::Fast => {
            auto | lookup(FAST_CERTIFIED, model, context_len, max_width, external_draft)
        }
        PrecisionMode::VeryFast => {
            auto | lookup(FAST_CERTIFIED, model, context_len, max_width, external_draft)
                | lookup(VERYFAST_CERTIFIED, model, context_len, max_width, external_draft)
        }
    };
    match candidate {
        Some(extra) if external_draft && extra.contains(Plan::C_QWEN_DFLASH_QMM) => {
            base.without(Plan::DFLASH2_NAX_VERIFY) | extra
        }
        Some(extra) => base | extra,
        None => base,
    }
}

/// Resolve a request's mode to a plan.
///
/// Non-test callers that read `VESPERFORGE_CANDIDATE_PLAN` should prefer [`try_resolve`].
pub fn resolve(mode: PrecisionMode, model: ModelKind, context_len: usize, max_width: usize) -> Plan {
    try_resolve(mode, model, context_len, max_width).unwrap_or_else(|_| {
        resolve_with_candidate(mode, model, context_len, max_width, false, None)
    })
}

/// Tri-state override of an exact-preserving kernel route.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Override {
    /// Variable unset or not recognized: use the qualified default.
    #[default]
    Automatic = 0,
    Disabled = 1,
    Enabled = 2,
}

/// Exact-preserving kernel routes. Mirrors `vf::precision::Routing`.
///
/// Every field keeps the parse rule of the environment variable it replaces, so a process
/// started with the same environment takes the same routes as before.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelRouting {
    /// `VESPERFORGE_BATCH_ROW_EXACT_QMV`: only "0" disables.
    pub row_exact_qmv: Override,
    /// `VESPERFORGE_GDN_DECODE_FUSED`: off only for a value other than "1".
    pub gdn_decode_fused: Override,
    /// `VESPERFORGE_FLASH_GDN_PREFILL_PREWORK`: off only for "0".
    pub gdn_prefill_prework: Override,
    /// `VESPERFORGE_FLASH_GDN_TB12`: off only for "0".
    pub gdn_tb12: Override,
    /// `VESPERFORGE_GLM_DECODE_ROUTER`: "0" disables, "1" enables every width.
    pub glm_decode_router: Override,
    /// `VESPERFORGE_GLM_DECODE_BATCH_ROUTED_MOE`.
    pub glm_batch_routed_moe: Override,
    /// `VESPERFORGE_GLM_DECODE_BATCH_SHARED_MOE`.
    pub glm_batch_shared_moe: Override,
    /// `VESPERFORGE_GLM_HC_MIX`.
    pub glm_hc_mix: Override,
    /// `VESPERFORGE_GLM_HC_MIX_BATCH`.
    pub glm_hc_mix_batch: Override,
    /// `MLX_ENABLE_TF32`: unset forces exact FP32 for GLM, "0" keeps FP32 through MLX,
    /// and any other value leaves TF32 to MLX.
    pub tf32: Override,
    /// `VESPERFORGE_GLM_DECODE_HC_V2`: only "0" disables.
    pub glm_decode_hc_v2: Override,
    /// `VESPERFORGE_GLM_DECODE_KDA_V2`: only "0" disables.
    pub glm_decode_kda_v2: Override,
    /// `VESPERFORGE_GLM_DECODE_MOE_V2`: only "0" disables.
    pub glm_decode_moe_v2: Override,
    pub reserved: [u8; 2],
}

impl KernelRouting {
    /// Parse the process environment.
    pub fn from_env() -> Self {
        Self::from_lookup(|name| std::env::var_os(name).map(|value| value.to_string_lossy().into_owned()))
    }

    /// Parse variables through `lookup`, which returns a variable's value when it is set.
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Self {
        use Override::{Automatic, Disabled, Enabled};
        // Only "0" turns the route off. Unset keeps the default (on).
        let off_if_zero = |name: &str| match lookup(name).as_deref() {
            None => Automatic,
            Some("0") => Disabled,
            Some(_) => Enabled,
        };
        // "0" and "1" override, anything else keeps the default mask.
        let tristate = |name: &str| match lookup(name).as_deref() {
            Some("0") => Disabled,
            Some("1") => Enabled,
            _ => Automatic,
        };
        Self {
            row_exact_qmv: off_if_zero("VESPERFORGE_BATCH_ROW_EXACT_QMV"),
            // Unset or "1" is on. Any other value is off.
            gdn_decode_fused: match lookup("VESPERFORGE_GDN_DECODE_FUSED").as_deref() {
                None => Automatic,
                Some("1") => Enabled,
                Some(_) => Disabled,
            },
            gdn_prefill_prework: off_if_zero("VESPERFORGE_FLASH_GDN_PREFILL_PREWORK"),
            gdn_tb12: off_if_zero("VESPERFORGE_FLASH_GDN_TB12"),
            glm_decode_router: tristate("VESPERFORGE_GLM_DECODE_ROUTER"),
            glm_batch_routed_moe: tristate("VESPERFORGE_GLM_DECODE_BATCH_ROUTED_MOE"),
            glm_batch_shared_moe: tristate("VESPERFORGE_GLM_DECODE_BATCH_SHARED_MOE"),
            glm_hc_mix: tristate("VESPERFORGE_GLM_HC_MIX"),
            glm_hc_mix_batch: tristate("VESPERFORGE_GLM_HC_MIX_BATCH"),
            tf32: match lookup("MLX_ENABLE_TF32").as_deref() {
                None => Automatic,
                Some("0") => Disabled,
                Some(_) => Enabled,
            },
            glm_decode_hc_v2: off_if_zero("VESPERFORGE_GLM_DECODE_HC_V2"),
            glm_decode_kda_v2: off_if_zero("VESPERFORGE_GLM_DECODE_KDA_V2"),
            glm_decode_moe_v2: off_if_zero("VESPERFORGE_GLM_DECODE_MOE_V2"),
            reserved: [0; 2],
        }
    }
}

/// Device-side readout summary of one lane. Mirrors `vf::precision::Health`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VfHealth {
    pub top1_logit: f32,
    /// Top-1 minus top-2 logit.
    pub margin: f32,
    /// Log-sum-exp of the lane's logits in FP32.
    pub lse: f32,
    /// One when every logit of the lane is finite.
    pub finite: u8,
    pub reserved: [u8; 3],
}

impl VfHealth {
    pub fn is_finite(&self) -> bool {
        self.finite != 0
    }

    /// Probability of the top token.
    pub fn top1_probability(&self) -> f32 {
        (self.top1_logit - self.lse).exp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen27_certification_is_partitioned_by_draft_and_width() {
        let qmm = parse_candidate_plan_override(Some("0x80")).unwrap();
        for width in 1..=4 {
            for draft in [false, true] {
                let auto = if (draft && width == 1) || (!draft && width >= 2) {
                    Plan::DFLASH2_NAX_VERIFY
                } else {
                    Plan::C_VERIFY_NAX_SDPA
                };
                for (mode, candidate, expected) in [
                    (PrecisionMode::Auto, None, auto),
                    (PrecisionMode::Auto, Some(Plan::EXACT), auto),
                    (
                        PrecisionMode::Auto,
                        qmm,
                        if draft { Plan::C_QWEN_DFLASH_QMM } else { auto | Plan::C_QWEN_DFLASH_QMM },
                    ),
                    (PrecisionMode::Exact, None, Plan::EXACT),
                    (PrecisionMode::Exact, qmm, Plan::EXACT),
                ] {
                    assert_eq!(resolve_with_candidate(mode, ModelKind::Qwen27, 8192, width, draft, candidate), expected);
                }
            }
        }
        // Zero candidate matches unset candidate through admission and degrades gracefully.
        let unset = resolve_with_candidate(PrecisionMode::Auto, ModelKind::Qwen27, 8192, 1, true, None);
        let zero = resolve_with_candidate(PrecisionMode::Auto, ModelKind::Qwen27, 8192, 1, true, Some(Plan::EXACT));
        assert_eq!(unset, zero);
        assert_eq!(
            admit_dflash2_nax_with_explicit(unset, Plan::EXACT, (1, false, false), || false, || true),
            Ok(Plan::C_VERIFY_NAX_SDPA)
        );
        assert_eq!(
            admit_dflash2_nax_with_explicit(zero, Plan::EXACT, (1, false, false), || false, || true),
            Ok(Plan::C_VERIFY_NAX_SDPA)
        );
        // Standalone explicit QMM resolves without incompatible NAX verify bits and is admitted.
        let standalone_qmm = resolve_with_candidate(PrecisionMode::Auto, ModelKind::Qwen27, 8192, 1, true, qmm);
        assert_eq!(standalone_qmm, Plan::C_QWEN_DFLASH_QMM);
        assert!(standalone_qmm.allows_single_dflash2(ModelKind::Qwen27));
        assert_eq!(
            admit_dflash2_nax_with_explicit(standalone_qmm, Plan::C_QWEN_DFLASH_QMM, (1, false, false), || false, || false),
            Ok(Plan::C_QWEN_DFLASH_QMM)
        );
    }

    #[test]
    fn nax_verify_certification_checks_context_width_and_external_draft() {
        use ModelKind::*;
        let contexts = [
            1, 8192, 8193, 16_384, 16_385, 32_768, 32_769, 65_536, 65_537, 204_800, 262_144, 262_145,
            1_000_000, 1_048_576, usize::MAX,
        ];
        for model in [Qwen27, Qwen4Moe35B, FlashNext, Inkling2] {
            for context in contexts {
                for width in 1..=5 {
                    for external_draft in [false, true] {
                        let auto = match (model, external_draft, width) {
                            (Qwen27, false, 1) | (Qwen27, true, 2..=4) | (Inkling2, false, 1..=4) => Plan::C_VERIFY_NAX_SDPA,
                            (Qwen27, false, 2..=4) | (Qwen27, true, 1) => Plan::DFLASH2_NAX_VERIFY,
                            (Qwen4Moe35B, false, 2..=4) => Plan::C_VERIFY_NAX_QMV,
                            _ => Plan::EXACT,
                        };
                        for (mode, expected) in [(PrecisionMode::Auto, auto), (PrecisionMode::Exact, Plan::EXACT)] {
                            assert_eq!(
                                resolve_with_candidate(mode, model, context, width, external_draft, None),
                                expected,
                                "{model:?} {mode:?} context {context} width {width} external draft {external_draft}",
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn inkling2_nax_sdpa_is_certified_for_native_greedy_decode() {
        let sdpa = Plan::C_VERIFY_NAX_SDPA;
        for context in [1, 8192, 262_143, 262_144, 1_048_576] {
            for width in 1..=5 {
                for draft in [false, true] {
                    let resolve = |mode, candidate| {
                        resolve_with_candidate(mode, ModelKind::Inkling2, context, width, draft, candidate)
                    };
                    let expected = if width <= 4 && !draft { sdpa } else { Plan::EXACT };
                    let auto = resolve(PrecisionMode::Auto, None);
                    assert_eq!(auto.admit_nax_sdpa(|| true), expected);
                    assert_eq!(auto.admit_nax_sdpa(|| false), Plan::EXACT);
                    assert_eq!(auto.for_sampled_decode(), Plan::EXACT);
                    assert_eq!(resolve(PrecisionMode::Fast, None), expected);
                    assert_eq!(resolve(PrecisionMode::Exact, None), Plan::EXACT);
                    assert_eq!(resolve(PrecisionMode::Auto, Some(sdpa)), sdpa);
                    assert_eq!(resolve(PrecisionMode::Exact, Some(sdpa)), Plan::EXACT);
                }
            }
        }
        assert!(sdpa.allows_mtp(ModelKind::Inkling2));
        assert!(!Plan::C_VERIFY_NAX_QMV.allows_mtp(ModelKind::Inkling2));
        assert!(!(sdpa | Plan::C_QWEN_DFLASH_QMM).allows_mtp(ModelKind::Inkling2));
        assert_eq!(sdpa.for_prefill(), Plan::EXACT);
        assert_eq!(sdpa.for_sampled_decode(), Plan::EXACT);
    }

    #[test]
    fn dflash2_qmm_is_decode_only_and_limited_to_qwen27() {
        let plan = Plan::C_QWEN_DFLASH_QMM;
        assert_eq!(plan.bits(), 0x80);
        assert_eq!(plan.validate(), Ok(plan));
        assert_eq!(plan.names(), ["C_QWEN_DFLASH_QMM"]);
        assert!(Plan::DECODE_ONLY.contains(plan));
        assert_eq!(plan.for_prefill(), Plan::EXACT);
        assert_eq!(plan.for_decode(), plan);
        for width in 1..=4 {
            assert_eq!(plan.for_decode_width(width), plan);
        }

        assert!(plan.allows_dflash2(ModelKind::Qwen27));
        for kind in [ModelKind::Qwen27, ModelKind::FlashNext, ModelKind::Qwen4Moe35B] {
            assert!(Plan::EXACT.allows_dflash2(kind));
            assert!(!Plan::C_BAILING_PREFILL.allows_dflash2(kind));
            assert!(!(plan | Plan::C_VERIFY_NAX_QMV).allows_dflash2(kind));
        }
        assert!(!plan.allows_dflash2(ModelKind::FlashNext));
        assert!(!plan.allows_dflash2(ModelKind::Qwen4Moe35B));
    }
    use std::collections::HashMap;

    #[test]
    fn exact_is_zero_and_every_knob_is_orthogonal() {
        assert_eq!(Plan::EXACT.bits(), 0);
        assert!(Plan::EXACT.is_exact());
        assert_eq!(Plan::KNOWN.len(), 8);
        let mut seen = 0u32;
        for (bit, name) in Plan::KNOWN {
            assert_eq!(bit.bits().count_ones(), 1, "{name}");
            assert_eq!(seen & bit.bits(), 0, "{name} overlaps");
            seen |= bit.bits();
            let classes = [Plan::C_MASK, Plan::K_MASK, Plan::W_MASK];
            assert_eq!(classes.iter().filter(|class| class.contains(bit)).count(), 1, "{name}");
        }
        assert_eq!(Plan::C_MASK.0 & Plan::K_MASK.0, 0);
        assert_eq!(Plan::C_MASK.0 & Plan::W_MASK.0, 0);
        assert_eq!(Plan::K_MASK.0 & Plan::W_MASK.0, 0);
    }

    #[test]
    fn validation_rejects_unknown_and_retired_bits() {
        assert!(Plan::EXACT.validate().is_ok());
        assert!((Plan::C_BAILING_PREFILL | Plan::C_VERIFY_NAX_QMV).validate().is_ok());
        for retired in [1u32 << 0, 1 << 1, 1 << 2, 1 << 4, 1 << 11, 1 << 12, 1 << 13, 1 << 14] {
            assert!(Plan(retired).validate().is_err(), "{retired:#x}");
            assert!((Plan::C_VERIFY_NAX_QMV | Plan(retired)).validate().is_err(), "{retired:#x}");
        }
        assert!(Plan(1 << 23).validate().is_err());
        assert!(Plan(1 << 24).validate().is_err());
        assert!(Plan(1 << 25).validate().is_err());
        assert!(Plan(1 << 26).validate().is_err());
        assert!(Plan(1 << 30).validate().is_err());
    }

    #[test]
    fn bailing_auto_keeps_fused_prefill_and_exact_decode() {
        let plan = auto_plan_for(ModelKind::Bailing, 4096, 4);
        assert_eq!(plan.for_prefill(), Plan::C_BAILING_PREFILL);
        assert_eq!(plan.for_decode(), Plan::EXACT);
        assert_eq!(resolve(PrecisionMode::Exact, ModelKind::Bailing, 4096, 4), Plan::EXACT);
    }

    #[test]
    fn nax_width_guard_preserves_explicit_candidates() {
        let plan = Plan::C_VERIFY_NAX_QMV;
        assert_eq!(plan.for_decode_width(1), plan);
        assert_eq!(effective_decode_plans(&[plan]), [plan]);
        assert_eq!(effective_decode_plans_with_nax_guard(&[plan], |_| true), [Plan::EXACT]);
        assert_eq!(effective_decode_plans_with_nax_guard(&[plan, Plan::EXACT], |_| true), [Plan::EXACT; 2]);
        for width in 2..=4 {
            let lanes = vec![plan; width];
            assert_eq!(effective_decode_plans_with_nax_guard(&lanes, |_| true), lanes);
        }
        let combined = plan | Plan::C_QWEN_DFLASH_QMM;
        assert_eq!(effective_decode_plans_with_nax_guard(&[combined, plan], |_| true),
                   [Plan::C_QWEN_DFLASH_QMM, Plan::EXACT]);
        let table = [Certification {
            model: ModelKind::Qwen27,
            buckets: (0, CONTEXT_BUCKETS.len() - 1),
            widths: (2, 4),
            external_draft: false,
            plan,
            receipt_sha256: "test",
        }];
        assert_eq!(lookup(&table, ModelKind::Qwen27, 8192, 1, false), Plan::EXACT);
        assert_eq!(lookup(&table, ModelKind::Qwen27, 8192, 2, false), plan);
        assert_eq!(
            resolve_with_candidate(PrecisionMode::Auto, ModelKind::Qwen27, 8192, 1, false, Some(plan)),
            Plan::DFLASH2_NAX_VERIFY
        );
    }

    #[test]
    fn nax_verify_plan_is_decode_only_and_preserves_mtp_on_qwen() {
        use ModelKind::*;
        let plan = Plan::C_VERIFY_NAX_QMV;
        assert_eq!(plan.bits(), 0x0010_0000);
        assert!(Plan::C_MASK.contains(plan));
        assert_eq!(plan.validate(), Ok(plan));
        assert_eq!(plan.for_prefill(), Plan::EXACT);
        assert_eq!(plan.for_decode(), plan);
        assert_eq!(parse_candidate_plan_override(Some("C_VERIFY_NAX_QMV")), Ok(Some(plan)));
        assert_eq!(parse_candidate_plan_override(Some("0x100000")), Ok(Some(plan)));
        let certified: Vec<_> = AUTO_CERTIFIED.iter().filter(|entry| entry.plan == plan).collect();
        let expected = [(Qwen27, (2, 4), false), (Qwen4Moe35B, (2, 4), false), (Qwen27, (1, 1), true)];
        assert_eq!(certified.len(), expected.len());
        for (entry, (model, widths, external_draft)) in certified.into_iter().zip(expected) {
            assert_eq!(
                (entry.model, entry.buckets, entry.widths, entry.external_draft),
                (model, (0, CONTEXT_BUCKETS.len() - 1), widths, external_draft)
            );
        }
        assert!(!AUTO_CERTIFIED.iter().any(|entry| entry.model == FlashNext));
        for width in 1..=8 {
            assert_eq!(plan.for_decode_width(width), plan);
        }
        for kind in [Qwen27, Qwen4Moe35B, FlashNext, Glm53, DeepSeek41, Bailing, Inkling2, Ernie55, NemoChonk, Moss] {
            assert_eq!(plan.allows_mtp(kind), matches!(kind, Qwen27 | Qwen4Moe35B | FlashNext));
            assert!(Plan::EXACT.allows_mtp(kind));
            assert_eq!(plan.allows_dflash2(kind), matches!(kind, Qwen27 | Qwen4Moe35B | FlashNext));
            assert!(!(plan | Plan::C_QWEN_DFLASH_QMM).allows_mtp(kind));
        }
        for retired in [1u32 << 1, 1 << 2, 1 << 12, 1 << 13, 1 << 14] {
            assert!((plan | Plan(retired)).validate().is_err());
        }
    }

    #[test]
    fn nax_sdpa_plan_is_decode_only_and_sampled_stripped() {
        use ModelKind::*;
        let sdpa = Plan::C_VERIFY_NAX_SDPA;
        let combined = Plan::C_VERIFY_NAX_QMV | sdpa;
        assert_eq!(sdpa.bits(), 0x0020_0000);
        assert!(Plan::C_MASK.contains(sdpa));
        assert!(Plan::DECODE_ONLY.contains(sdpa));
        assert_eq!(sdpa.validate(), Ok(sdpa));
        assert_eq!(combined.validate(), Ok(combined));
        assert_eq!(sdpa.names(), ["C_VERIFY_NAX_SDPA"]);
        assert_eq!(combined.names(), ["C_VERIFY_NAX_QMV", "C_VERIFY_NAX_SDPA"]);
        assert_eq!(sdpa.for_prefill(), Plan::EXACT);
        assert_eq!(sdpa.for_decode(), sdpa);
        assert_eq!(parse_candidate_plan_override(Some("C_VERIFY_NAX_SDPA")), Ok(Some(sdpa)));
        assert_eq!(parse_candidate_plan_override(Some("0x200000")), Ok(Some(sdpa)));
        assert_eq!(parse_candidate_plan_override(Some("0x300000")), Ok(Some(combined)));
        let certified: Vec<_> = AUTO_CERTIFIED.iter().filter(|entry| entry.plan.contains(sdpa)).collect();
        let routes = [(Qwen27, false), (Qwen27, true), (Inkling2, false)];
        assert_eq!(certified.len(), routes.len());
        for (entry, (model, external_draft)) in certified.into_iter().zip(routes) {
            assert_eq!(
                (entry.model, entry.buckets, entry.widths, entry.external_draft, entry.plan),
                (model, (0, CONTEXT_BUCKETS.len() - 1), (1, 4), external_draft, sdpa)
            );
        }
        for context in [1, 8192, 65_536, 1_048_576] {
            assert_eq!(auto_plan_for(Qwen27, context, 1), sdpa);
            for width in 2..=4 {
                assert_eq!(auto_plan_for(Qwen27, context, width), combined);
                assert_eq!(auto_plan_for(Qwen4Moe35B, context, width), Plan::C_VERIFY_NAX_QMV);
            }
            assert_eq!(auto_plan_for(Qwen4Moe35B, context, 1), Plan::EXACT);
            for width in 1..=4 {
                assert_eq!(auto_plan_for(FlashNext, context, width), Plan::EXACT);
                assert_eq!(auto_plan_for_draft(Inkling2, context, width, true), Plan::EXACT);
                assert_eq!(auto_plan_for_draft(Qwen27, context, width, true),
                    if width == 1 { Plan::DFLASH2_NAX_VERIFY } else { sdpa });
            }
        }
        for kind in [Qwen27, Qwen4Moe35B, FlashNext, Glm53, DeepSeek41, Bailing, Inkling2, Ernie55, NemoChonk, Moss] {
            assert_eq!(sdpa.allows_mtp(kind), matches!(kind, Qwen27 | Inkling2));
            assert_eq!(combined.allows_mtp(kind), kind == Qwen27);
            assert_eq!(sdpa.allows_dflash2(kind), matches!(kind, Qwen27 | Inkling2));
            assert_eq!(combined.allows_dflash2(kind), kind == Qwen27);
        }
        assert!(!Plan::C_VERIFY_NAX_QMV.allows_dflash2(Inkling2));
        assert!(!Plan::C_VERIFY_NAX_QMV.allows_single_dflash2(Inkling2));
        assert!(!combined.allows_single_dflash2(Inkling2));
        assert_eq!(sdpa.for_sampled_decode(), Plan::EXACT);
        assert_eq!(combined.for_sampled_decode(), Plan::EXACT);
        assert_eq!((combined | Plan::C_QWEN_DFLASH_QMM).for_sampled_decode(), Plan::C_QWEN_DFLASH_QMM);
        assert_eq!(sdpa.for_active_decode_width(1, true), sdpa);
        assert_eq!(combined.for_active_decode_width(1, true), sdpa);
        assert_eq!(combined.for_active_decode_width(2, true), combined);
        assert_eq!(effective_decode_plans_with_nax_guard(&[sdpa], |_| true), [sdpa]);
        assert_eq!(effective_decode_plans_with_nax_guard(&[combined], |_| true), [sdpa]);
    }

    #[test]
    fn flash_dflash2_nax_qmv_explicit_admission_and_guards() {
        use ModelKind::*;
        let qmv = Plan::C_VERIFY_NAX_QMV;
        for kind in [FlashNext, Qwen4Moe35B] {
            assert!(qmv.allows_dflash2(kind));
            assert!(qmv.allows_single_dflash2(kind));
            for bad in [
                Plan::C_VERIFY_NAX_SDPA,
                Plan::C_QWEN_DFLASH_QMM,
                Plan::DFLASH2_NAX_VERIFY,
            ] {
                assert!(!bad.allows_dflash2(kind));
                assert!(!bad.allows_single_dflash2(kind));
            }
            for width in 1..=4 {
                assert_eq!(auto_plan_for_draft(kind, 8_192, width, true), Plan::EXACT);
            }
        }
        for width in 1..=4 {
            assert_eq!(
                admit_dflash2_nax_with_explicit(qmv, qmv, (width, false, false), || true, || false),
                Ok(qmv)
            );
            assert_eq!(
                admit_dflash2_nax_with_explicit(
                    Plan::DFLASH2_NAX_VERIFY,
                    Plan::DFLASH2_NAX_VERIFY,
                    (width, false, false),
                    || true,
                    || true,
                ),
                Ok(Plan::DFLASH2_NAX_VERIFY)
            );
        }
        assert!(admit_dflash2_nax_with_explicit(qmv, qmv, (0, false, false), || true, || false).is_err());
        assert!(admit_dflash2_nax_with_explicit(qmv, qmv, (5, false, false), || true, || false).is_err());
        assert!(admit_dflash2_nax_with_explicit(qmv, qmv, (4, true, false), || true, || false).is_err());
        assert!(admit_dflash2_nax_with_explicit(qmv, qmv, (4, false, true), || true, || false).is_err());
        assert!(admit_dflash2_nax_with_explicit(qmv, qmv, (4, false, false), || false, || false).is_err());
        assert!(admit_dflash2_nax_with_explicit(Plan::DFLASH2_NAX_VERIFY, Plan::DFLASH2_NAX_VERIFY, (0, false, false), || true, || true).is_err());
        assert!(admit_dflash2_nax_with_explicit(Plan::DFLASH2_NAX_VERIFY, Plan::DFLASH2_NAX_VERIFY, (5, false, false), || true, || true).is_err());
        assert!(admit_dflash2_nax_with_explicit(Plan::DFLASH2_NAX_VERIFY, Plan::DFLASH2_NAX_VERIFY, (4, true, false), || true, || true).is_err());
        assert!(admit_dflash2_nax_with_explicit(Plan::DFLASH2_NAX_VERIFY, Plan::DFLASH2_NAX_VERIFY, (4, false, true), || true, || true).is_err());
        assert!(admit_dflash2_nax_with_explicit(Plan::DFLASH2_NAX_VERIFY, Plan::DFLASH2_NAX_VERIFY, (4, false, false), || false, || true).is_err());
        assert!(admit_dflash2_nax_with_explicit(Plan::DFLASH2_NAX_VERIFY, Plan::DFLASH2_NAX_VERIFY, (4, false, false), || true, || false).is_err());
        for bad in [
            Plan::C_QWEN_DFLASH_QMM | Plan::C_VERIFY_NAX_QMV,
            Plan::C_QWEN_DFLASH_QMM | Plan::C_VERIFY_NAX_SDPA,
            Plan::C_QWEN_DFLASH_QMM | Plan::DFLASH2_NAX_VERIFY,
            Plan::C_BAILING_PREFILL | Plan::C_VERIFY_NAX_QMV,
            Plan::C_BAILING_PREFILL | Plan::DFLASH2_NAX_VERIFY,
        ] {
            assert!(!bad.allows_dflash2(Qwen27));
            assert!(!bad.allows_single_dflash2(Qwen27));
        }
        // Zero explicit candidate on Qwen27 + DFlash2 keeps automatic fallback to SDPA when QMV is unavailable.
        let resolved_zero = resolve_with_candidate(PrecisionMode::Auto, Qwen27, 8192, 1, true, Some(Plan::EXACT));
        assert_eq!(resolved_zero, Plan::DFLASH2_NAX_VERIFY);
        assert_eq!(
            admit_dflash2_nax_with_explicit(resolved_zero, Plan::EXACT, (1, false, false), || false, || true),
            Ok(Plan::C_VERIFY_NAX_SDPA)
        );
        assert_eq!(
            admit_dflash2_nax_with_explicit(resolved_zero, Plan::EXACT, (1, false, false), || true, || false),
            Ok(Plan::EXACT)
        );
    }

    #[test]
    fn deepseek41_sparse_nax_plan_is_certified_for_prefill_only() {
        let plan = Plan::C_DS41_PREFILL;
        assert_eq!(plan.bits(), 1 << 22);
        assert!(Plan::C_MASK.contains(plan));
        assert_eq!(plan.names(), ["C_DS41_PREFILL"]);
        assert_eq!(plan.validate(), Ok(plan));
        assert_eq!(plan.for_prefill(), plan);
        assert_eq!(plan.for_decode(), Plan::EXACT);
        assert_eq!(parse_candidate_plan_override(Some("C_DS41_PREFILL")), Ok(Some(plan)));
        assert_eq!(effective_decode_plans(&[plan, Plan::EXACT]), [Plan::EXACT; 2]);
        for width in [1, 2, 4, 16, 32, 33, usize::MAX] {
            for context in CONTEXT_BUCKETS {
                assert_eq!(auto_plan_for(ModelKind::DeepSeek41, context, width), plan);
                for mode in [PrecisionMode::Auto, PrecisionMode::Fast, PrecisionMode::Exact] {
                    let expected = if mode == PrecisionMode::Exact { Plan::EXACT } else { plan };
                    assert_eq!(resolve_with_candidate(mode, ModelKind::DeepSeek41, context, width, false, None), expected);
                    assert_eq!(resolve_with_candidate(mode, ModelKind::DeepSeek41, context, width, true, None), Plan::EXACT);
                }
            }
        }
    }

    #[test]
    fn deepseek41_prefill_int8_is_certified_only_in_veryfast_and_prefill_only() {
        let full = Plan::K_DS41_PREFILL_INT8;
        let combined = Plan::C_DS41_PREFILL | full;
        assert_eq!(full.bits(), 0x400);
        assert_eq!(combined.bits(), 0x400400);
        assert!(Plan::K_MASK.contains(full));
        assert!(Plan::PREFILL_ONLY.contains(full));
        assert_eq!(full.validate(), Ok(full));
        assert_eq!(full.for_prefill(), full);
        assert_eq!(full.for_decode(), Plan::EXACT);
        assert!(full.allows_mtp(ModelKind::DeepSeek41));
        assert_eq!(full.admit_dsv41_prefill(ModelKind::DeepSeek41, true), full);
        assert_eq!(full.admit_dsv41_prefill(ModelKind::DeepSeek41, false), Plan::EXACT);
        assert_eq!(full.admit_dsv41_prefill(ModelKind::Qwen27, true), Plan::EXACT);
        assert_eq!(effective_decode_plans(&[full, Plan::EXACT]), [Plan::EXACT; 2]);
        assert_eq!(combined.validate(), Ok(combined));
        assert_eq!(combined.admit_dsv41_prefill(ModelKind::DeepSeek41, true), combined);
        assert_eq!(combined.admit_dsv41_prefill(ModelKind::DeepSeek41, false), Plan::EXACT);
        assert_eq!(combined.admit_dsv41_prefill(ModelKind::Glm53, true), Plan::EXACT);
        assert_eq!(
            parse_candidate_plan_override(Some("0x400400")),
            Ok(Some(combined))
        );
        assert!(parse_candidate_plan_override(Some("0x400800")).is_err());
        assert!(parse_candidate_plan_override(Some("0x800")).is_err());
        assert!(!AUTO_CERTIFIED.iter().any(|entry| entry.plan.intersects(full)));
        assert!(!FAST_CERTIFIED.iter().any(|entry| entry.plan.intersects(full)));
        for width in [1, 2, 4, 16, 32, usize::MAX] {
            for context in CONTEXT_BUCKETS {
                assert_eq!(
                    resolve_with_candidate(PrecisionMode::VeryFast, ModelKind::DeepSeek41, context, width, false, None),
                    combined
                );
                assert_eq!(
                    resolve_with_candidate(PrecisionMode::Auto, ModelKind::DeepSeek41, context, width, false, None),
                    Plan::C_DS41_PREFILL
                );
                assert_eq!(
                    resolve_with_candidate(PrecisionMode::Fast, ModelKind::DeepSeek41, context, width, false, None),
                    Plan::C_DS41_PREFILL
                );
                assert_eq!(
                    resolve_with_candidate(PrecisionMode::Exact, ModelKind::DeepSeek41, context, width, false, None),
                    Plan::EXACT
                );
                assert_eq!(
                    resolve_with_candidate(PrecisionMode::VeryFast, ModelKind::DeepSeek41, context, width, true, None),
                    Plan::EXACT
                );
            }
        }
    }

    #[test]
    fn ernie_prefill_plan_is_explicit_and_stripped_from_decode() {
        let plan = Plan::C_ERNIE55_PREFILL;
        assert_eq!(auto_plan_for(ModelKind::Ernie55, 4096, 4), plan);
        assert_eq!(plan.validate(), Ok(plan));
        assert_eq!(plan.names(), ["C_ERNIE55_PREFILL"]);
        assert_eq!(plan.for_prefill(), plan);
        assert_eq!(plan.for_decode(), Plan::EXACT);
        assert_eq!(resolve(PrecisionMode::Exact, ModelKind::Ernie55, 4096, 4), Plan::EXACT);
    }

    #[test]
    fn prefill_strips_decode_only_knobs() {
        let plan = Plan::C_BAILING_PREFILL
            | Plan::C_QWEN_DFLASH_QMM
            | Plan::C_VERIFY_NAX_QMV
            | Plan::C_VERIFY_NAX_SDPA
            | Plan::C_DS41_PREFILL;
        assert_eq!(
            Plan::DECODE_ONLY,
            Plan::W_MASK
                | Plan::C_QWEN_DFLASH_QMM
                | Plan::C_VERIFY_NAX_QMV
                | Plan::C_VERIFY_NAX_SDPA
        );
        assert_eq!(plan.for_prefill(), Plan::C_BAILING_PREFILL | Plan::C_DS41_PREFILL);
        assert_eq!(Plan::C_QWEN_DFLASH_QMM.for_prefill(), Plan::EXACT);
        assert_eq!(Plan::C_VERIFY_NAX_QMV.for_prefill(), Plan::EXACT);
        assert_eq!(Plan::EXACT.for_prefill(), Plan::EXACT);
    }

    #[test]
    fn decode_strips_every_prefill_only_knob_and_keeps_mtp() {
        use ModelKind::*;
        let kinds = [Qwen27, FlashNext, Qwen4Moe35B, Glm53, DeepSeek41, Bailing, Inkling2, Ernie55, NemoChonk, Moss];
        for (bit, name) in Plan::KNOWN {
            let classes = [Plan::PREFILL_ONLY, Plan::DECODE_ONLY];
            let expected_classes = usize::from(bit != Plan::K_QWEN27_ROT4_KV);
            assert_eq!(
                classes.iter().filter(|class| class.contains(bit)).count(),
                expected_classes,
                "{name}"
            );
            let prefill_only = Plan::PREFILL_ONLY.contains(bit);
            assert!(prefill_only || !name.ends_with("_PREFILL"), "{name}");
            assert_eq!(bit.for_decode(), if prefill_only { Plan::EXACT } else { bit }, "{name}");
            if prefill_only {
                assert_eq!(bit.for_prefill(), bit, "{name}");
                assert!(kinds.iter().all(|&kind| bit.allows_mtp(kind)), "{name}");
            }
        }

        for plan in [Plan::C_BAILING_PREFILL, Plan::PREFILL_ONLY] {
            assert!(plan.allows_mtp(ModelKind::Glm53), "{plan:?}");
            assert!(!plan.for_decode().intersects(Plan::PREFILL_ONLY), "{plan:?}");
            let lossy = plan | Plan::C_QWEN_DFLASH_QMM;
            assert_eq!(lossy.for_decode(), Plan::C_QWEN_DFLASH_QMM);
            assert!(!lossy.allows_mtp(ModelKind::Glm53), "{plan:?}");
        }
        assert!((Plan::C_BAILING_PREFILL | Plan::C_VERIFY_NAX_SDPA).allows_mtp(ModelKind::Qwen27));
    }

    #[test]
    fn for_decode_width_preserves_active_plans() {
        let combined = Plan::C_VERIFY_NAX_QMV | Plan::C_VERIFY_NAX_SDPA;
        for active in [0, 1, 2, 3, 4, 5, 8] {
            assert_eq!(Plan::C_VERIFY_NAX_QMV.for_decode_width(active), Plan::C_VERIFY_NAX_QMV);
            assert_eq!(combined.for_decode_width(active), combined);
            assert_eq!(Plan::EXACT.for_decode_width(active), Plan::EXACT);
        }
    }

    #[test]
    fn certified_tables_match_gate_receipts() {
        use ModelKind::*;
        assert_eq!(CERTIFICATION_VERSION, 11);
        let receipts = [
            (Qwen27, false, Plan::C_VERIFY_NAX_QMV, "01bfbf08278ea7887cfcd1116610c514839181186320c0de6eba7e50bde1164e"),
            (Qwen4Moe35B, false, Plan::C_VERIFY_NAX_QMV, "1b9f60cd4d1b458fd84ad6b54f86e10f229eea9983c588b7b5f9fad96491638c"),
            (Qwen27, false, Plan::C_VERIFY_NAX_SDPA, "96edf7e2453839233ff1f3dafd80608eac935f27f2481e960a7e55a30c9b7ac8"),
            (Qwen27, true, Plan::C_VERIFY_NAX_SDPA, "1f4acc9fa28d2704fb7cebfb22e76b64e5a0d9a1977d515ad8fbebe62579acfa"),
            (Qwen27, true, Plan::C_VERIFY_NAX_QMV, "f2c931701804f8e97a00ecd501f47383e8c008f397143582d9c7a9c11fcf8281"),
            (Inkling2, false, Plan::C_VERIFY_NAX_SDPA, "857f938d7f0ed9f347bd9d3265b33841bbe40d1f3dc9893598794867b93ee372"),
            (DeepSeek41, false, Plan::C_DS41_PREFILL, "935e42ed7669082dfc9da1c18910422a9d865b002965f2c54fb0d0b6ef032f61"),
        ];
        assert_eq!(AUTO_CERTIFIED.len(), receipts.len());
        for (entry, (model, external_draft, plan, sha256)) in AUTO_CERTIFIED.iter().zip(receipts) {
            assert_eq!(
                (entry.model, entry.external_draft, entry.plan, entry.receipt_sha256),
                (model, external_draft, plan, sha256)
            );
            assert!(entry.plan.validate().is_ok());
            assert!(!entry.plan.is_exact());
            assert!(entry.buckets.0 <= entry.buckets.1 && entry.buckets.1 < CONTEXT_BUCKETS.len());
            assert!(entry.widths.0 >= 1 && entry.widths.0 <= entry.widths.1);
            assert_eq!(entry.receipt_sha256.len(), 64);
            assert!(entry.receipt_sha256.bytes().all(|byte| byte.is_ascii_hexdigit()));
            assert!(entry.receipt_sha256.bytes().any(|byte| byte != b'0'));
        }
        for entry in FAST_CERTIFIED {
            assert!(entry.plan.validate().is_ok());
            assert!(!entry.plan.is_exact());
            assert!(entry.buckets.0 <= entry.buckets.1 && entry.buckets.1 < CONTEXT_BUCKETS.len());
            assert!(entry.widths.0 >= 1 && entry.widths.0 <= entry.widths.1);
            assert_eq!(entry.receipt_sha256.len(), 64);
            assert!(entry.receipt_sha256.bytes().all(|byte| byte.is_ascii_hexdigit()));
            assert!(entry.receipt_sha256.bytes().any(|byte| byte != b'0'));
        }
        assert_eq!(VERYFAST_CERTIFIED.len(), 1);
        for entry in VERYFAST_CERTIFIED {
            assert_eq!(entry.model, DeepSeek41);
            assert_eq!(entry.plan, Plan::K_DS41_PREFILL_INT8);
            assert_eq!(
                entry.receipt_sha256,
                "251d5ed39c764ac780fce483486c16d3b986ad7fbfc7c34a5b98606db96c04f4"
            );
            assert!(entry.plan.validate().is_ok());
            assert!(!entry.plan.is_exact());
            assert!(entry.buckets.0 <= entry.buckets.1 && entry.buckets.1 < CONTEXT_BUCKETS.len());
            assert!(entry.widths.0 >= 1 && entry.widths.0 <= entry.widths.1);
            assert_eq!(entry.receipt_sha256.len(), 64);
            assert!(entry.receipt_sha256.bytes().all(|byte| byte.is_ascii_hexdigit()));
            assert!(entry.receipt_sha256.bytes().any(|byte| byte != b'0'));
        }
        for model in [Qwen27, Qwen4Moe35B, FlashNext, Glm53, Moss] {
            for context in [1, 8192, 8193, 32_768, 32_769, 65_536, 65_537, 204_800, 1_000_000] {
                for width in 1..=4 {
                    assert_eq!(resolve(PrecisionMode::Exact, model, context, width), Plan::EXACT);
                    let expected = match (model, width) {
                        (Qwen27, 1) => Plan::C_VERIFY_NAX_SDPA,
                        (Qwen27, 2..=4) => Plan::C_VERIFY_NAX_QMV | Plan::C_VERIFY_NAX_SDPA,
                        (Qwen4Moe35B, 2..=4) => Plan::C_VERIFY_NAX_QMV,
                        _ => Plan::EXACT,
                    };
                    assert_eq!(auto_plan_for(model, context, width), expected);
                    assert_eq!(resolve_with_candidate(PrecisionMode::Auto, model, context, width, false, None), expected);
                    assert_eq!(resolve_with_candidate(PrecisionMode::Fast, model, context, width, false, None), expected);
                    assert_eq!(resolve_with_candidate(PrecisionMode::VeryFast, model, context, width, false, None), expected);
                }
            }
        }
    }

    #[test]
    fn lookup_honours_buckets_and_widths() {
        let table = [Certification {
            model: ModelKind::Qwen27,
            buckets: (1, 2),
            widths: (2, 4),
            external_draft: false,
            plan: Plan::C_QWEN_DFLASH_QMM,
            receipt_sha256: "test",
        }];
        assert_eq!(lookup(&table, ModelKind::Qwen27, 8192, 4, false), Plan::EXACT);
        assert_eq!(lookup(&table, ModelKind::Qwen27, 8193, 4, false), Plan::C_QWEN_DFLASH_QMM);
        assert_eq!(lookup(&table, ModelKind::Qwen27, 32_768, 2, false), Plan::C_QWEN_DFLASH_QMM);
        assert_eq!(lookup(&table, ModelKind::Qwen27, 32_769, 2, false), Plan::EXACT);
        assert_eq!(lookup(&table, ModelKind::Qwen27, 16_384, 1, false), Plan::EXACT);
        assert_eq!(lookup(&table, ModelKind::FlashNext, 16_384, 2, false), Plan::EXACT);
    }

    #[test]
    fn context_buckets_are_inclusive() {
        for (context, bucket) in [
            (8192, 0),
            (8193, 1),
            (16_384, 1),
            (16_385, 2),
            (32_768, 2),
            (32_769, 3),
            (65_536, 3),
            (65_537, 4),
            (204_800, 4),
            (204_801, 4),
            (262_144, 4),
            (262_145, 5),
            (1_000_000, 5),
            (1_048_576, 5),
            (usize::MAX, 5),
        ] {
            assert_eq!(context_bucket(context), bucket, "context {context}");
        }
    }

    #[test]
    fn modes_parse_from_cli_and_json() {
        assert_eq!("auto".parse::<PrecisionMode>(), Ok(PrecisionMode::Auto));
        assert_eq!("exact".parse::<PrecisionMode>(), Ok(PrecisionMode::Exact));
        assert_eq!("fast".parse::<PrecisionMode>(), Ok(PrecisionMode::Fast));
        assert_eq!("veryfast".parse::<PrecisionMode>(), Ok(PrecisionMode::VeryFast));
        assert!(PrecisionMode::Auto.allows_certified_defaults());
        assert!(PrecisionMode::Fast.allows_certified_defaults());
        assert!(PrecisionMode::VeryFast.allows_certified_defaults());
        assert!(!PrecisionMode::Exact.allows_certified_defaults());
        assert!("Exact".parse::<PrecisionMode>().is_err());
        let mode: PrecisionMode = serde_json::from_str("\"fast\"").unwrap();
        assert_eq!(mode, PrecisionMode::Fast);
        let veryfast: PrecisionMode = serde_json::from_str("\"veryfast\"").unwrap();
        assert_eq!(veryfast, PrecisionMode::VeryFast);
        assert!(serde_json::from_str::<PrecisionMode>("\"lossy\"").is_err());
        assert_eq!(PrecisionMode::default(), PrecisionMode::Auto);
    }

    #[test]
    fn text_and_images_share_four_precision_tiers() {
        for precision in ImagePrecision::ALL {
            assert_eq!(precision.as_str().parse(), Ok(precision));
            assert_eq!(serde_json::to_value(precision).unwrap(), precision.as_str());
        }
        assert!("VeryFast".parse::<ImagePrecision>().is_err());
        assert_eq!(ImagePrecision::default(), ImagePrecision::Auto);
        for mode in [PrecisionMode::Exact, PrecisionMode::Auto, PrecisionMode::Fast, PrecisionMode::VeryFast] {
            assert_eq!(ImagePrecision::from(mode).as_str(), mode.as_str());
        }
        let error = "turbo".parse::<PrecisionMode>().unwrap_err();
        assert_eq!(error, "--precision must be auto, exact, fast or veryfast, not \"turbo\"");
        assert!(serde_json::from_str::<PrecisionMode>("\"turbo\"").is_err());
    }

    #[test]
    fn routing_keeps_each_variables_parse_rule() {
        let env = |pairs: &[(&str, &str)]| {
            let map: HashMap<String, String> =
                pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            KernelRouting::from_lookup(move |name| map.get(name).cloned())
        };
        assert_eq!(env(&[]), KernelRouting::default());
        use Override::*;
        let r = env(&[("VESPERFORGE_BATCH_ROW_EXACT_QMV", "1")]);
        assert_eq!(r.row_exact_qmv, Enabled);
        assert_eq!(env(&[("VESPERFORGE_BATCH_ROW_EXACT_QMV", "yes")]).row_exact_qmv, Enabled);
        assert_eq!(env(&[("VESPERFORGE_BATCH_ROW_EXACT_QMV", "0")]).row_exact_qmv, Disabled);
        assert_eq!(env(&[("VESPERFORGE_GDN_DECODE_FUSED", "0")]).gdn_decode_fused, Disabled);
        assert_eq!(env(&[("VESPERFORGE_GDN_DECODE_FUSED", "true")]).gdn_decode_fused, Disabled);
        assert_eq!(env(&[("VESPERFORGE_FLASH_GDN_TB12", "0")]).gdn_tb12, Disabled);
        assert_eq!(env(&[("VESPERFORGE_FLASH_GDN_TB12", "2")]).gdn_tb12, Enabled);
        assert_eq!(env(&[("VESPERFORGE_FLASH_GDN_PREFILL_PREWORK", "0")]).gdn_prefill_prework, Disabled);
        assert_eq!(env(&[("VESPERFORGE_GLM_HC_MIX", "maybe")]).glm_hc_mix, Automatic);
        assert_eq!(env(&[("VESPERFORGE_GLM_DECODE_ROUTER", "0")]).glm_decode_router, Disabled);
        assert_eq!(env(&[("VESPERFORGE_GLM_HC_MIX_BATCH", "1")]).glm_hc_mix_batch, Enabled);
        assert_eq!(env(&[("VESPERFORGE_GLM_DECODE_HC_V2", "0")]).glm_decode_hc_v2, Disabled);
        assert_eq!(env(&[("VESPERFORGE_GLM_DECODE_KDA_V2", "0")]).glm_decode_kda_v2, Disabled);
        assert_eq!(env(&[("VESPERFORGE_GLM_DECODE_MOE_V2", "0")]).glm_decode_moe_v2, Disabled);
        assert_eq!(env(&[("VESPERFORGE_GLM_DECODE_HC_V2", "1")]).glm_decode_hc_v2, Enabled);
        assert_eq!(env(&[("MLX_ENABLE_TF32", "0")]).tf32, Disabled);
        assert_eq!(env(&[("MLX_ENABLE_TF32", "1")]).tf32, Enabled);
    }

    #[test]
    fn ffi_layouts_match_the_native_headers() {
        assert_eq!(std::mem::size_of::<KernelRouting>(), 15);
        assert_eq!(std::mem::align_of::<KernelRouting>(), 1);
        assert_eq!(std::mem::size_of::<VfHealth>(), 16);
        assert_eq!(std::mem::align_of::<VfHealth>(), 4);
        assert_eq!(std::mem::size_of::<Plan>(), 4);
    }

    #[test]
    fn plan_names_and_debug_are_stable() {
        let plan = Plan::C_BAILING_PREFILL | Plan::C_ERNIE55_PREFILL;
        assert_eq!(plan.names(), ["C_BAILING_PREFILL", "C_ERNIE55_PREFILL"]);
        assert_eq!(format!("{:?}", Plan::EXACT), "Plan::EXACT");
        assert_eq!(serde_json::to_string(&plan).unwrap(), "96");
    }

    #[test]
    fn health_probability_uses_lse() {
        let health = VfHealth { top1_logit: 2.0, margin: 1.0, lse: 2.0, finite: 1, reserved: [0; 3] };
        assert!((health.top1_probability() - 1.0).abs() < 1e-6);
        assert!(health.is_finite());
    }

    #[test]
    fn candidate_plan_override_validates_without_panicking() {
        assert_eq!(parse_candidate_plan_override(None), Ok(None));
        assert_eq!(parse_candidate_plan_override(Some("   ")), Ok(None));
        assert_eq!(parse_candidate_plan_override(Some("0")), Ok(Some(Plan::EXACT)));
        assert_eq!(
            parse_candidate_plan_override(Some("0x80")),
            Ok(Some(Plan::C_QWEN_DFLASH_QMM))
        );
        assert_eq!(
            parse_candidate_plan_override(Some("0X20")),
            Ok(Some(Plan::C_BAILING_PREFILL))
        );
        for retired in ["C_NEMOCHONK_PREFILL", "C_QWEN_WIDE_M4", "C_FLASH_WIDE_QMV", "W_HOT_HI6", "W_HOT_HI5", "W_HOT_HI4",
                        "0x1", "0x2", "0x4", "0x8", "0x10", "0x800", "0xC00", "0x1000", "0x2000", "0x4000"] {
            assert!(parse_candidate_plan_override(Some(retired)).is_err(), "{retired}");
        }
        assert_eq!(
            parse_candidate_plan_override(Some("0x100")),
            Ok(Some(Plan::K_QWEN27_ROT4_KV))
        );
        assert_eq!(
            parse_candidate_plan_override(Some("K_QWEN27_ROT4_KV")),
            Ok(Some(Plan::K_QWEN27_ROT4_KV))
        );
        assert!(parse_candidate_plan_override(Some("0x200")).is_err());
        assert!(parse_candidate_plan_override(Some("abc")).is_err());
        assert!(parse_candidate_plan_override(Some("0x40000000")).is_err());
        // Non-env resolve paths remain compatible when no override is set.
        assert_eq!(
            try_resolve(PrecisionMode::Exact, ModelKind::Qwen27, 8192, 4),
            Ok(Plan::EXACT)
        );
    }

    #[test]
    fn qwen27_rot4_kv_plan_spans_prefill_and_decode_without_certification() {
        use ModelKind::*;
        let plan = Plan::K_QWEN27_ROT4_KV;
        assert_eq!(plan.bits(), 0x100);
        assert!(Plan::K_MASK.contains(plan));
        assert!(!Plan::DECODE_ONLY.contains(plan));
        assert!(!Plan::PREFILL_ONLY.contains(plan));
        assert!(!Plan::GREEDY_DECODE_ONLY.contains(plan));
        assert_eq!(plan.validate(), Ok(plan));
        assert_eq!(plan.names(), ["K_QWEN27_ROT4_KV"]);
        assert_eq!(plan.for_prefill(), plan);
        assert_eq!(plan.for_decode(), plan);
        assert_eq!(plan.for_sampled_decode(), plan);
        assert!(plan.prefill_differs());
        assert!(!Plan::EXACT.prefill_differs());
        assert!(!Plan::C_VERIFY_NAX_SDPA.prefill_differs());
        assert_eq!(plan.admit_qwen27_rot4_kv(Qwen27, true), plan);
        assert_eq!(plan.admit_qwen27_rot4_kv(Qwen27, false), Plan::EXACT);
        assert_eq!(plan.admit_qwen27_rot4_kv(DeepSeek41, true), Plan::EXACT);
        assert_eq!(plan.admit_qwen27_rot4_kv(FlashNext, true), Plan::EXACT);
        assert!(plan.allows_mtp(Qwen27));
        assert!((plan | Plan::DFLASH2_NAX_VERIFY).allows_mtp(Qwen27));
        assert!(!plan.allows_mtp(Glm53));
        assert!(!plan.allows_mtp(Inkling2));
        assert!(plan.allows_dflash2(Qwen27));
        assert!((plan | Plan::C_QWEN_DFLASH_QMM).allows_dflash2(Qwen27));
        assert!((plan | Plan::C_VERIFY_NAX_SDPA).allows_dflash2(Qwen27));
        assert!((plan | Plan::C_VERIFY_NAX_QMV).allows_dflash2(Qwen27));
        assert!((plan | Plan::DFLASH2_NAX_VERIFY).allows_dflash2(Qwen27));
        assert!(!plan.allows_dflash2(FlashNext));
        assert!(!plan.allows_dflash2(Qwen4Moe35B));
        assert!(!plan.allows_dflash2(Inkling2));
        assert!(!AUTO_CERTIFIED.iter().any(|entry| entry.plan.intersects(plan)));
        assert!(!FAST_CERTIFIED.iter().any(|entry| entry.plan.intersects(plan)));
        assert!(!VERYFAST_CERTIFIED.iter().any(|entry| entry.plan.intersects(plan)));
        assert_eq!(
            resolve_with_candidate(PrecisionMode::VeryFast, Qwen27, 204_800, 4, false, Some(plan)),
            Plan::DFLASH2_NAX_VERIFY | plan
        );
        assert_eq!(
            resolve_with_candidate(PrecisionMode::Exact, Qwen27, 204_800, 4, false, Some(plan)),
            Plan::EXACT
        );
        let stacked = Plan::DFLASH2_NAX_VERIFY | plan;
        assert_eq!(
            admit_dflash2_nax_with_explicit(stacked, Plan::EXACT, (1, true, false), || true, || true),
            Ok(plan)
        );
        assert_eq!(
            admit_dflash2_nax_with_explicit(stacked, Plan::EXACT, (1, false, false), || true, || false),
            Ok(plan)
        );
    }
}
