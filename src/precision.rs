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
}

impl PrecisionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Exact => "exact",
            Self::Fast => "fast",
        }
    }

    /// True when the mode inherits certified `auto` defaults (MTP, GLM sparse NAX, ragged cohort
    /// prefill and certified plans). `Exact` keeps bit-exact paths only.
    pub const fn allows_certified_defaults(self) -> bool {
        matches!(self, Self::Auto | Self::Fast)
    }
}

impl FromStr for PrecisionMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "exact" => Ok(Self::Exact),
            "fast" => Ok(Self::Fast),
            _ => Err(format!("--precision must be auto, exact or fast, not {value:?}")),
        }
    }
}

impl fmt::Display for PrecisionMode {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        output.write_str(self.as_str())
    }
}

/// Requested precision of one image. Text requests use [`PrecisionMode`], which has no `veryfast`.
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
/// - `8..12`  K class, cache shadows (decode only).
/// - `12..20` W class, hot weight overlays (decode only).
/// - `24`, `28..31` explicit `fast` knobs (never enabled by `auto`).
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(transparent)]
pub struct Plan(pub u32);

impl Plan {
    pub const EXACT: Self = Self(0);

    // C class.
    pub const C_TF32_PREFILL: Self = Self(1 << 0);
    pub const C_QWEN_WIDE_M4: Self = Self(1 << 1);
    pub const C_FLASH_WIDE_QMV: Self = Self(1 << 2);
    pub const C_BAILING_PREFILL: Self = Self(1 << 5);
    pub const C_ERNIE55_PREFILL: Self = Self(1 << 6);
    pub const C_QWEN_DFLASH_QMM: Self = Self(1 << 7);
    pub const C_VERIFY_NAX_QMV: Self = Self(1 << 20);
    pub const C_VERIFY_NAX_SDPA: Self = Self(1 << 21);
    /// Metal 4 NAX sparse attention for compatible DeepSeek prefill chunks of at least 16 rows.
    pub const C_DS41_PREFILL: Self = Self(1 << 22);
    /// Affine NAX verify projections for weights with groups of 32, such as repacked GGUF
    /// tensors. `C_VERIFY_NAX_QMV` covers groups of 64 and 128. Only an explicit candidate sets it.
    pub const C_VERIFY_NAX_QMV_G32: Self = Self(1 << 23);
    /// Narrow group-64 affine NAX dense projections from 4 Q4 or 6 Q8 rows, plus single-pass NAX
    /// sparse attention, wide projections (including wo_a and WOA8) and segmented routed MoE from
    /// 16 rows for greedy DeepSeek-V4.1 decode and verification. Only an explicit candidate sets it.
    pub const C_DS41_VERIFY_NAX: Self = Self(1 << 25);
    /// Single-pass Metal 4 NAX sparse attention for greedy DeepSeek decode and verification.
    pub const C_DS41_SPARSE_DECODE_NAX: Self = Self(1 << 26);
    const DS41_DECODE_NAX: Self = Self::C_DS41_VERIFY_NAX.union(Self::C_DS41_SPARSE_DECODE_NAX);
    const DS41_PREFILL_NAX: Self = Self::C_DS41_PREFILL.union(Self::K_DS41_PREFILL_INT8);
    const DS41_NAX_ALL: Self = Self::DS41_PREFILL_NAX.union(Self::DS41_DECODE_NAX);
    // K class.
    /// Opt-in Q8 storage for sealed Inkling 2 global KV pages on NAX.
    pub const K_INKLING2_KV_Q8: Self = Self(1 << 9);
    /// Opt-in INT8 G128 Metal 4 NAX prefill kernel for DeepSeek-V4.1 Trellis MoE.
    pub const K_DS41_PREFILL_INT8: Self = Self(1 << 10);
    // W class.
    pub const W_HOT_HI6: Self = Self(1 << 12);
    pub const W_HOT_HI4: Self = Self(1 << 13);
    pub const W_HOT_HI5: Self = Self(1 << 14);

    pub const C_MASK: Self = Self(0x06f0_00ff);
    pub const K_MASK: Self = Self(0x0000_0f00);
    pub const W_MASK: Self = Self(0x000f_f000);
    pub const FAST_MASK: Self = Self(0x7100_0000);
    /// Knobs that may only act in decode. Prefill always keeps a clean exact frontier.
    pub const DECODE_ONLY: Self = Self(
        Self::W_MASK.0
            | Self::C_QWEN_WIDE_M4.0
            | Self::C_FLASH_WIDE_QMV.0
            | Self::C_QWEN_DFLASH_QMM.0
            | Self::C_VERIFY_NAX_QMV.0
            | Self::C_VERIFY_NAX_SDPA.0
            | Self::K_INKLING2_KV_Q8.0
            | Self::C_VERIFY_NAX_QMV_G32.0
            | Self::DS41_DECODE_NAX.0,
    );

    /// Knobs that act only in prefill. Decode ignores them, so they never block MTP.
    pub const PREFILL_ONLY: Self = Self(
        Self::C_TF32_PREFILL.0
            | Self::C_BAILING_PREFILL.0
            | Self::C_ERNIE55_PREFILL.0
            | Self::C_DS41_PREFILL.0
            | Self::K_DS41_PREFILL_INT8.0,
    );

    /// Decode knobs restricted to greedy lanes.
    pub const GREEDY_DECODE_ONLY: Self = Self(
        Self::C_QWEN_WIDE_M4.0
            | Self::C_VERIFY_NAX_QMV.0
            | Self::C_VERIFY_NAX_SDPA.0
            | Self::K_INKLING2_KV_Q8.0
            | Self::C_VERIFY_NAX_QMV_G32.0
            | Self::DS41_DECODE_NAX.0,
    );

    /// Every knob this build defines, with its stable receipt name.
    pub const KNOWN: [(Self, &'static str); 17] = [
        (Self::C_TF32_PREFILL, "C_TF32_PREFILL"),
        (Self::C_QWEN_WIDE_M4, "C_QWEN_WIDE_M4"),
        (Self::C_FLASH_WIDE_QMV, "C_FLASH_WIDE_QMV"),
        (Self::C_BAILING_PREFILL, "C_BAILING_PREFILL"),
        (Self::C_ERNIE55_PREFILL, "C_ERNIE55_PREFILL"),
        (Self::C_QWEN_DFLASH_QMM, "C_QWEN_DFLASH_QMM"),
        (Self::C_VERIFY_NAX_QMV, "C_VERIFY_NAX_QMV"),
        (Self::C_VERIFY_NAX_SDPA, "C_VERIFY_NAX_SDPA"),
        (Self::C_DS41_PREFILL, "C_DS41_PREFILL"),
        (Self::C_VERIFY_NAX_QMV_G32, "C_VERIFY_NAX_QMV_G32"),
        (Self::C_DS41_VERIFY_NAX, "C_DS41_VERIFY_NAX"),
        (Self::C_DS41_SPARSE_DECODE_NAX, "C_DS41_SPARSE_DECODE_NAX"),
        (Self::K_INKLING2_KV_Q8, "K_INKLING2_KV_Q8"),
        (Self::K_DS41_PREFILL_INT8, "K_DS41_PREFILL_INT8"),
        (Self::W_HOT_HI6, "W_HOT_HI6"),
        (Self::W_HOT_HI5, "W_HOT_HI5"),
        (Self::W_HOT_HI4, "W_HOT_HI4"),
    ];

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn is_exact(self) -> bool {
        self.0 == 0
    }

    pub const fn allows_mtp(self, kind: ModelKind) -> bool {
        let decode = self.for_decode();
        match kind {
            ModelKind::Qwen27 => decode
                .without(Self::NAX_VERIFY_PROJECTIONS.union(Self::C_VERIFY_NAX_SDPA))
                .is_exact(),
            ModelKind::Qwen4Moe35B | ModelKind::FlashNext => {
                decode.without(Self::NAX_VERIFY_PROJECTIONS).is_exact()
            }
            // The explicit NAX remote attention candidate keeps DSpark verification.
            ModelKind::Inkling2 => decode
                .without(Self::C_VERIFY_NAX_SDPA.union(Self::K_INKLING2_KV_Q8))
                .is_exact(),
            ModelKind::DeepSeek41 => decode.without(Self::DS41_DECODE_NAX).is_exact(),
            _ => decode.is_exact(),
        }
    }

    /// DFlash2 accepts exact verification and isolated Qwen27 candidates.
    pub fn allows_dflash2(self, kind: ModelKind) -> bool {
        self.is_exact()
            || (kind == ModelKind::Qwen27
                && matches!(self, Self::C_QWEN_DFLASH_QMM | Self::C_VERIFY_NAX_SDPA))
    }

    pub const DFLASH2_NAX_VERIFY: Self = Self::C_VERIFY_NAX_QMV.union(Self::C_VERIFY_NAX_SDPA);

    /// Both affine NAX verify projection bits, for groups of 64 and 128 and for groups of 32.
    pub const NAX_VERIFY_PROJECTIONS: Self = Self::C_VERIFY_NAX_QMV.union(Self::C_VERIFY_NAX_QMV_G32);

    /// The projection candidate accepts a single greedy Qwen27 lane.
    pub fn allows_single_dflash2(self, kind: ModelKind) -> bool {
        self.allows_dflash2(kind)
            || (kind == ModelKind::Qwen27
                && matches!(self, Self::C_VERIFY_NAX_QMV | Self::DFLASH2_NAX_VERIFY))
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

    /// Reject unknown bits and conflicting routes.
    pub fn validate(self) -> Result<Self, String> {
        let unknown = self.0 & !Self::known_mask();
        if unknown != 0 {
            return Err(format!("plan {:#x} has unknown bits {unknown:#x}", self.0));
        }
        if (self.0 & (Self::W_HOT_HI6.0 | Self::W_HOT_HI5.0 | Self::W_HOT_HI4.0)).count_ones() > 1 {
            return Err("plan selects multiple W_HOT_HI* overlays".into());
        }
        if self.intersects(Self::NAX_VERIFY_PROJECTIONS)
            && self.intersects(Self::C_QWEN_WIDE_M4 | Self::C_FLASH_WIDE_QMV | Self::W_MASK)
        {
            return Err("C_VERIFY_NAX_QMV and C_VERIFY_NAX_QMV_G32 conflict with wide QMV and hot weight overlays".into());
        }
        Ok(self)
    }

    /// Strip decode-only knobs for a prefill call.
    pub const fn for_prefill(self) -> Self {
        self.without(Self::DECODE_ONLY)
    }

    /// Minimum target row count for the wide DeepSeek NAX projection and routed MoE paths.
    pub const DSV41_VERIFY_NAX_MIN_ROWS: usize = 16;

    /// Strip DeepSeek NAX decode candidates when there are no target rows.
    pub const fn for_verify_rows(self, rows: usize) -> Self {
        if rows == 0 {
            self.without(Self::DS41_DECODE_NAX)
        } else {
            self
        }
    }

    /// Strip DeepSeek NAX candidates when the model is not DeepSeek-V4.1 or the device lacks NAX.
    pub const fn admit_dsv41_verify_nax(self, model: ModelKind, has_nax: bool) -> Self {
        if matches!(model, ModelKind::DeepSeek41) && has_nax {
            self
        } else {
            self.without(Self::DS41_NAX_ALL)
        }
    }

    /// Keep NAX decode attention only when the model and device support it.
    pub(crate) fn admit_nax_sdpa(self, model: ModelKind, supported: impl FnOnce() -> bool) -> Self {
        let sdpa = Self::C_VERIFY_NAX_SDPA;
        let q8 = Self::K_INKLING2_KV_Q8;
        if !self.contains(sdpa) {
            self.without(q8)
        } else if !supported() {
            self.without(sdpa.union(q8))
        } else if !matches!(model, ModelKind::Inkling2) {
            self.without(q8)
        } else {
            self
        }
    }

    /// Strip width-4-only decode knobs when fewer than four lanes decode together.
    pub const fn for_decode_width(self, active: usize) -> Self {
        if active < 4 {
            self.without(Self::C_QWEN_WIDE_M4)
        } else {
            self
        }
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
pub const CERTIFICATION_VERSION: u32 = 10;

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

/// Knobs `fast` may add on top of `auto` once blind-holdout certification passes.
pub const FAST_CERTIFIED: &[Certification] = &[];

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

/// Resolve the eligible NAX bits of an external DFlash2 plan before prefill.
pub fn admit_dflash2_nax(
    plan: Plan,
    explicit: bool,
    (width, special, observe_margins): (usize, bool, bool),
    has_dflash_qmv: impl FnOnce() -> bool,
    has_sdpa: impl FnOnce() -> bool,
) -> Result<Plan, String> {
    if !plan.intersects(Plan::DFLASH2_NAX_VERIFY) {
        return Ok(plan);
    }
    let qmv = plan.contains(Plan::C_VERIFY_NAX_QMV);
    if explicit && qmv && (width != 1 || special || observe_margins) {
        return Err("DFlash2 NAX projection requires one greedy unconstrained lane without margin capture".into());
    }
    if special {
        return Ok(Plan::EXACT);
    }
    if plan.contains(Plan::C_VERIFY_NAX_SDPA) && !has_sdpa() {
        if explicit && qmv {
            return Err("Stacked DFlash2 verification requires NAX SDPA".into());
        }
        return Ok(Plan::EXACT);
    }
    if qmv && (width != 1 || observe_margins || !has_dflash_qmv()) {
        if explicit {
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
///
/// `Plan::C_QWEN_WIDE_M4` stays active only when at least four lanes share that exact plan.
/// Smaller cohorts strip `C_QWEN_WIDE_M4` so mixed exact and wide lanes merge under `0-ULP`
/// decode instead of serializing.
pub fn effective_decode_plans(plans: &[Plan]) -> Vec<Plan> {
    effective_decode_plans_with_nax_guard(plans, |_| false)
}

/// Group DeepSeek lanes independently of prefill candidates while keeping explicit NAX decode candidates active.
pub fn effective_decode_plans_with_nax_guard(
    plans: &[Plan], guard_nax: impl Fn(usize) -> bool,
) -> Vec<Plan> {
    let deepseek_prefill = Plan::DS41_PREFILL_NAX;
    plans.iter().enumerate().map(|(lane, &plan)| {
        let plan = plan.without(deepseek_prefill);
        if plan.intersects(Plan::C_QWEN_WIDE_M4 | Plan::C_VERIFY_NAX_QMV) {
            let matching = plans.iter().filter(|&&other| other.without(deepseek_prefill) == plan).count();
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
    Ok(resolve_with_candidate(mode, model, context_len, max_width, external_draft, candidate))
}

fn resolve_with_candidate(
    mode: PrecisionMode, model: ModelKind, context_len: usize, max_width: usize, external_draft: bool,
    candidate: Option<Plan>,
) -> Plan {
    if mode == PrecisionMode::Exact {
        return Plan::EXACT;
    }
    if let Some(plan) = candidate {
        if model != ModelKind::Inkling2 || max_width > 4 || external_draft {
            return plan.without(Plan::K_INKLING2_KV_Q8);
        }
        return plan;
    }
    let auto = auto_plan_for_draft(model, context_len, max_width, external_draft);
    if mode == PrecisionMode::Fast {
        auto | lookup(FAST_CERTIFIED, model, context_len, max_width, external_draft)
    } else {
        auto
    }
}

/// Resolve a request's mode to a plan.
///
/// Non-test callers that read `VESPERFORGE_CANDIDATE_PLAN` should prefer [`try_resolve`].
pub fn resolve(mode: PrecisionMode, model: ModelKind, context_len: usize, max_width: usize) -> Plan {
    try_resolve(mode, model, context_len, max_width).unwrap_or_else(|_| match mode {
        PrecisionMode::Exact => Plan::EXACT,
        PrecisionMode::Auto => auto_plan_for(model, context_len, max_width),
        PrecisionMode::Fast => {
            auto_plan_for(model, context_len, max_width)
                | lookup(FAST_CERTIFIED, model, context_len, max_width, false)
        }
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
                    (PrecisionMode::Auto, qmm, Plan::C_QWEN_DFLASH_QMM),
                    (PrecisionMode::Exact, None, Plan::EXACT),
                    (PrecisionMode::Exact, qmm, Plan::EXACT),
                ] {
                    assert_eq!(resolve_with_candidate(mode, ModelKind::Qwen27, 8192, width, draft, candidate), expected);
                }
            }
        }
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
                    assert_eq!(auto.admit_nax_sdpa(ModelKind::Inkling2, || true), expected);
                    assert_eq!(auto.admit_nax_sdpa(ModelKind::Inkling2, || false), Plan::EXACT);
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
        assert!(!(sdpa | Plan::C_FLASH_WIDE_QMV).allows_mtp(ModelKind::Inkling2));
        assert_eq!(sdpa.for_prefill(), Plan::EXACT);
        assert_eq!(sdpa.for_sampled_decode(), Plan::EXACT);
    }

    #[test]
    fn inkling2_global_kv_q8_is_greedy_and_opt_in() {
        let q8 = Plan::K_INKLING2_KV_Q8;
        let sdpa = Plan::C_VERIFY_NAX_SDPA;
        let plan = sdpa | q8;
        let model = ModelKind::Inkling2;
        assert!(Plan::K_MASK.contains(q8));
        assert_eq!(plan.for_prefill(), Plan::EXACT);
        assert_eq!(plan.for_sampled_decode(), Plan::EXACT);
        assert!(plan.allows_mtp(model));
        assert!(!plan.allows_mtp(ModelKind::Qwen27));
        assert_eq!(plan.admit_nax_sdpa(model, || false), Plan::EXACT);
        assert_eq!(q8.admit_nax_sdpa(model, || true), Plan::EXACT);
        assert_eq!(plan.admit_nax_sdpa(model, || true), plan);
        assert_eq!(plan.admit_nax_sdpa(ModelKind::Qwen27, || true), sdpa);
        assert_eq!(resolve_with_candidate(PrecisionMode::Auto, model, 8192, 4, false, Some(plan)), plan);
        assert_eq!(resolve_with_candidate(PrecisionMode::Auto, model, 8192, 5, false, Some(plan)), sdpa);
        assert_eq!(resolve_with_candidate(PrecisionMode::Auto, model, 8192, 1, true, Some(plan)), sdpa);
        assert!(!AUTO_CERTIFIED.iter().chain(FAST_CERTIFIED).any(|entry| entry.plan.intersects(q8)));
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
            assert!(!Plan::C_FLASH_WIDE_QMV.allows_dflash2(kind));
            assert!(!Plan::C_QWEN_WIDE_M4.allows_dflash2(kind));
            assert!(!(plan | Plan::C_FLASH_WIDE_QMV).allows_dflash2(kind));
        }
        assert!(!plan.allows_dflash2(ModelKind::FlashNext));
        assert!(!plan.allows_dflash2(ModelKind::Qwen4Moe35B));
    }
    use std::collections::HashMap;

    #[test]
    fn exact_is_zero_and_every_knob_is_orthogonal() {
        assert_eq!(Plan::EXACT.bits(), 0);
        assert!(Plan::EXACT.is_exact());
        assert_eq!(Plan::KNOWN.len(), 17);
        let mut seen = 0u32;
        for (bit, name) in Plan::KNOWN {
            assert_eq!(bit.bits().count_ones(), 1, "{name}");
            assert_eq!(seen & bit.bits(), 0, "{name} overlaps");
            seen |= bit.bits();
            let classes = [Plan::C_MASK, Plan::K_MASK, Plan::W_MASK, Plan::FAST_MASK];
            assert_eq!(classes.iter().filter(|class| class.contains(bit)).count(), 1, "{name}");
        }
        assert_eq!(Plan::C_MASK.0 & Plan::K_MASK.0, 0);
        assert_eq!(Plan::C_MASK.0 & Plan::W_MASK.0, 0);
        assert_eq!(Plan::C_MASK.0 & Plan::FAST_MASK.0, 0);
        assert_eq!(Plan::K_MASK.0 & Plan::W_MASK.0, 0);
        assert_eq!(Plan::W_MASK.0 & Plan::FAST_MASK.0, 0);
    }

    #[test]
    fn validation_rejects_unknown_and_contradictory_bits() {
        assert!(Plan::EXACT.validate().is_ok());
        assert!((Plan::C_TF32_PREFILL | Plan::W_HOT_HI6).validate().is_ok());
        assert!(Plan(1 << 24).validate().is_err());
        assert!(Plan(1 << 30).validate().is_err());
        assert!((Plan::W_HOT_HI6 | Plan::W_HOT_HI4).validate().is_err());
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
        let combined = plan | Plan::C_FLASH_WIDE_QMV;
        assert_eq!(effective_decode_plans_with_nax_guard(&[combined, plan], |_| true),
                   [Plan::C_FLASH_WIDE_QMV, Plan::EXACT]);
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
        assert_eq!(resolve_with_candidate(PrecisionMode::Auto, ModelKind::Qwen27, 8192, 1, false, Some(plan)), plan);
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
        for kind in [Qwen27, Qwen4Moe35B, FlashNext, Glm53, DeepSeek41, Bailing, Inkling2, Ernie55, Moss] {
            assert_eq!(plan.allows_mtp(kind), matches!(kind, Qwen27 | Qwen4Moe35B | FlashNext));
            assert!(Plan::EXACT.allows_mtp(kind));
            assert!(!plan.allows_dflash2(kind));
            assert!(!(plan | Plan::C_FLASH_WIDE_QMV).allows_mtp(kind));
        }
        for conflict in [Plan::C_QWEN_WIDE_M4, Plan::C_FLASH_WIDE_QMV, Plan::W_HOT_HI4,
                         Plan::W_HOT_HI5, Plan::W_HOT_HI6] {
            assert!((plan | conflict).validate().is_err());
        }
    }

    #[test]
    fn group32_nax_verify_plan_is_an_explicit_candidate_only() {
        use ModelKind::*;
        let g32 = Plan::C_VERIFY_NAX_QMV_G32;
        let qmv = Plan::C_VERIFY_NAX_QMV;
        let both = qmv | g32;
        assert_eq!(g32.bits(), 1 << 23);
        assert!(Plan::C_MASK.contains(g32));
        assert!(Plan::DECODE_ONLY.contains(g32) && Plan::GREEDY_DECODE_ONLY.contains(g32));
        assert_eq!(g32.validate(), Ok(g32));
        assert_eq!(both.validate(), Ok(both));
        assert_eq!(g32.names(), ["C_VERIFY_NAX_QMV_G32"]);
        assert_eq!(parse_candidate_plan_override(Some("C_VERIFY_NAX_QMV_G32")), Ok(Some(g32)));
        assert_eq!(parse_candidate_plan_override(Some("0x800000")), Ok(Some(g32)));
        assert_eq!(parse_candidate_plan_override(Some("0x900000")), Ok(Some(both)));
        assert_eq!(g32.for_prefill(), Plan::EXACT);
        assert_eq!(both.for_sampled_decode(), Plan::EXACT);
        for conflict in [Plan::C_QWEN_WIDE_M4, Plan::C_FLASH_WIDE_QMV, Plan::W_HOT_HI4,
                         Plan::W_HOT_HI5, Plan::W_HOT_HI6] {
            assert!((g32 | conflict).validate().is_err());
        }
        for kind in [Qwen27, Qwen4Moe35B, FlashNext, Glm53, DeepSeek41, Bailing, Inkling2, Ernie55, Moss] {
            assert_eq!(g32.allows_mtp(kind), matches!(kind, Qwen27 | Qwen4Moe35B | FlashNext));
            assert_eq!(both.allows_mtp(kind), matches!(kind, Qwen27 | Qwen4Moe35B | FlashNext));
            assert!(!g32.allows_single_dflash2(kind));
        }
        assert!(!AUTO_CERTIFIED.iter().chain(FAST_CERTIFIED).any(|entry| entry.plan.intersects(g32)));
        for model in [Qwen27, Qwen4Moe35B, FlashNext, Glm53, DeepSeek41, Bailing, Inkling2, Ernie55, Moss] {
            for context in [1, 8192, 65_536, 262_145, 1_048_576] {
                for width in 1..=8 {
                    for draft in [false, true] {
                        for mode in [PrecisionMode::Auto, PrecisionMode::Fast] {
                            let plan = resolve_with_candidate(mode, model, context, width, draft, None);
                            assert!(!plan.intersects(g32), "{model:?} {context} W{width} draft={draft} {plan:?}");
                            for candidate in [g32, both] {
                                assert_eq!(resolve_with_candidate(mode, model, context, width, draft, Some(candidate)),
                                           candidate);
                            }
                        }
                        assert_eq!(resolve_with_candidate(PrecisionMode::Exact, model, context, width, draft, Some(g32)),
                                   Plan::EXACT);
                    }
                }
            }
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
                assert_eq!(auto_plan_for_draft(Qwen27, context, width, true),
                    if width == 1 { Plan::DFLASH2_NAX_VERIFY } else { sdpa });
            }
        }
        for kind in [Qwen27, Qwen4Moe35B, FlashNext, Glm53, DeepSeek41, Bailing, Inkling2, Ernie55, Moss] {
            assert_eq!(sdpa.allows_mtp(kind), matches!(kind, Qwen27 | Inkling2));
            assert_eq!(combined.allows_mtp(kind), kind == Qwen27);
            assert_eq!(sdpa.allows_dflash2(kind), kind == Qwen27);
            assert!(!combined.allows_dflash2(kind));
        }
        assert_eq!(sdpa.for_sampled_decode(), Plan::EXACT);
        assert_eq!(combined.for_sampled_decode(), Plan::EXACT);
        assert_eq!((combined | Plan::C_QWEN_WIDE_M4 | Plan::C_FLASH_WIDE_QMV).for_sampled_decode(), Plan::C_FLASH_WIDE_QMV);
        assert_eq!(sdpa.for_active_decode_width(1, true), sdpa);
        assert_eq!(combined.for_active_decode_width(1, true), sdpa);
        assert_eq!(combined.for_active_decode_width(2, true), combined);
        assert_eq!(effective_decode_plans_with_nax_guard(&[sdpa], |_| true), [sdpa]);
        assert_eq!(effective_decode_plans_with_nax_guard(&[combined], |_| true), [sdpa]);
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
        let verify = Plan::C_DS41_VERIFY_NAX;
        assert_eq!(effective_decode_plans(&[plan | verify, verify]), [verify; 2]);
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
    fn deepseek41_verify_nax_plan_is_explicit_decode_and_greedy_only() {
        let plan = Plan::C_DS41_VERIFY_NAX;
        assert_eq!(plan.bits(), 1 << 25);
        assert!(Plan::C_MASK.contains(plan));
        assert!(!Plan::FAST_MASK.contains(plan));
        assert!(Plan::DECODE_ONLY.contains(plan));
        assert!(Plan::GREEDY_DECODE_ONLY.contains(plan));
        assert_eq!(plan.names(), ["C_DS41_VERIFY_NAX"]);
        assert_eq!(plan.validate(), Ok(plan));
        assert_eq!(plan.for_prefill(), Plan::EXACT);
        assert_eq!(plan.for_decode(), plan);
        assert_eq!(plan.for_sampled_decode(), Plan::EXACT);
        assert!(plan.allows_mtp(ModelKind::DeepSeek41));
        assert!(!plan.allows_mtp(ModelKind::Qwen27));
        assert!(!plan.allows_mtp(ModelKind::Inkling2));
        assert!(!(plan | Plan::C_FLASH_WIDE_QMV).allows_mtp(ModelKind::DeepSeek41));
        assert_eq!(plan.for_verify_rows(0), Plan::EXACT);
        assert_eq!(plan.for_verify_rows(1), plan);
        assert_eq!(plan.for_verify_rows(15), plan);
        assert_eq!(plan.for_verify_rows(16), plan);
        assert_eq!(plan.for_verify_rows(32), plan);
        assert_eq!(plan.for_verify_rows(128), plan);
        assert_eq!(plan.admit_dsv41_verify_nax(ModelKind::DeepSeek41, false), Plan::EXACT);
        assert_eq!(plan.admit_dsv41_verify_nax(ModelKind::Qwen27, true), Plan::EXACT);
        assert_eq!(plan.admit_dsv41_verify_nax(ModelKind::DeepSeek41, true), plan);
        assert_eq!(effective_plain_decode_plans(&[plan], |_| false), vec![plan]);
        assert_eq!(effective_plain_decode_plans(&[plan; 15], |_| false), vec![plan; 15]);
        assert_eq!(effective_plain_decode_plans(&[plan; 16], |_| false), vec![plan; 16]);
        assert_eq!(effective_decode_plans_with_nax_guard(&vec![plan; 16], |_| false), vec![plan; 16]);
        assert_eq!(parse_candidate_plan_override(Some("C_DS41_VERIFY_NAX")), Ok(Some(plan)));
        assert_eq!(parse_candidate_plan_override(Some("0x2000000")), Ok(Some(plan)));
        assert!(!AUTO_CERTIFIED.iter().chain(FAST_CERTIFIED).any(|entry| entry.plan.intersects(plan)));
        for context in [1, 8192, 65_536, 262_145, 1_048_576] {
            for width in [1, 2, 4, 32] {
                for draft in [false, true] {
                    assert_eq!(resolve_with_candidate(PrecisionMode::Auto, ModelKind::DeepSeek41, context, width, draft, Some(plan)), plan);
                    assert_eq!(resolve_with_candidate(PrecisionMode::Fast, ModelKind::DeepSeek41, context, width, draft, Some(plan)), plan);
                    assert_eq!(resolve_with_candidate(PrecisionMode::Exact, ModelKind::DeepSeek41, context, width, draft, Some(plan)), Plan::EXACT);
                }
            }
        }
        let all_dsv41_nax = plan | Plan::C_DS41_PREFILL;
        assert_eq!(all_dsv41_nax.admit_dsv41_verify_nax(ModelKind::DeepSeek41, true), all_dsv41_nax);
        assert_eq!(all_dsv41_nax.admit_dsv41_verify_nax(ModelKind::DeepSeek41, false), Plan::EXACT);
        assert_eq!(all_dsv41_nax.admit_dsv41_verify_nax(ModelKind::Qwen27, true), Plan::EXACT);
    }

    #[test]
    fn deepseek41_sparse_decode_nax_plan_is_explicit_and_attention_only() {
        let plan = Plan::C_DS41_SPARSE_DECODE_NAX;
        let model = ModelKind::DeepSeek41;
        assert_eq!(plan.bits(), 1 << 26);
        assert_eq!(parse_candidate_plan_override(Some("C_DS41_SPARSE_DECODE_NAX")), Ok(Some(plan)));
        assert!(Plan::C_MASK.contains(plan));
        assert_eq!(plan.for_prefill(), Plan::EXACT);
        assert_eq!(plan.for_sampled_decode(), Plan::EXACT);
        assert_eq!(plan.for_verify_rows(0), Plan::EXACT);
        for rows in [1, 4, 6, 16, 128] {
            assert_eq!(plan.for_verify_rows(rows), plan);
            assert_eq!(plan.for_decode_width(rows), plan);
        }
        assert!(plan.allows_mtp(model));
        assert!((plan | Plan::C_DS41_VERIFY_NAX).allows_mtp(model));
        assert!(!plan.allows_mtp(ModelKind::Qwen27));
        assert_eq!(plan.admit_dsv41_verify_nax(model, true), plan);
        assert_eq!(plan.admit_dsv41_verify_nax(model, false), Plan::EXACT);
        assert_eq!(plan.admit_dsv41_verify_nax(ModelKind::Qwen27, true), Plan::EXACT);
        assert!(!AUTO_CERTIFIED.iter().chain(FAST_CERTIFIED).any(|entry| entry.plan.intersects(plan)));
        for mode in [PrecisionMode::Auto, PrecisionMode::Fast, PrecisionMode::Exact] {
            let expected = if mode == PrecisionMode::Exact { Plan::EXACT } else { plan };
            assert_eq!(resolve_with_candidate(mode, model, 8192, 1, false, Some(plan)), expected);
        }
    }

    #[test]
    fn deepseek41_prefill_int8_plan_is_explicit_prefill_only_and_keeps_decode_exact() {
        let plan = Plan::K_DS41_PREFILL_INT8;
        let model = ModelKind::DeepSeek41;
        assert_eq!(plan.bits(), 1 << 10);
        assert_eq!(plan.validate(), Ok(plan));
        assert_eq!(plan.names(), ["K_DS41_PREFILL_INT8"]);
        assert!(Plan::K_MASK.contains(plan));
        assert!(Plan::PREFILL_ONLY.contains(plan));
        assert!(!Plan::DECODE_ONLY.contains(plan));
        assert_eq!(plan.for_prefill(), plan);
        assert_eq!(plan.for_decode(), Plan::EXACT);
        assert!(plan.allows_mtp(model));
        assert_eq!(plan.admit_dsv41_verify_nax(model, true), plan);
        assert_eq!(plan.admit_dsv41_verify_nax(model, false), Plan::EXACT);
        assert_eq!(plan.admit_dsv41_verify_nax(ModelKind::Qwen27, true), Plan::EXACT);
        assert_eq!(parse_candidate_plan_override(Some("K_DS41_PREFILL_INT8")), Ok(Some(plan)));
        assert_eq!(parse_candidate_plan_override(Some("0x400")), Ok(Some(plan)));
        assert!(!AUTO_CERTIFIED.iter().chain(FAST_CERTIFIED).any(|entry| entry.plan.intersects(plan)));
        assert_eq!(effective_decode_plans_with_nax_guard(&[plan, Plan::EXACT], |_| false), vec![Plan::EXACT; 2]);
        for mode in [PrecisionMode::Auto, PrecisionMode::Fast, PrecisionMode::Exact] {
            let expected_default = if mode == PrecisionMode::Exact { Plan::EXACT } else { Plan::C_DS41_PREFILL };
            assert_eq!(resolve_with_candidate(mode, model, 8192, 1, false, None), expected_default);
            let expected_cand = if mode == PrecisionMode::Exact { Plan::EXACT } else { plan };
            assert_eq!(resolve_with_candidate(mode, model, 8192, 1, false, Some(plan)), expected_cand);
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
        let plan = Plan::C_TF32_PREFILL
            | Plan::C_QWEN_WIDE_M4
            | Plan::C_FLASH_WIDE_QMV
            | Plan::C_QWEN_DFLASH_QMM
            | Plan::C_VERIFY_NAX_QMV
            | Plan::C_VERIFY_NAX_SDPA
            | Plan::K_INKLING2_KV_Q8
            | Plan::C_VERIFY_NAX_QMV_G32
            | Plan::C_DS41_VERIFY_NAX
            | Plan::C_DS41_SPARSE_DECODE_NAX
            | Plan::K_DS41_PREFILL_INT8
            | Plan::W_HOT_HI6;
        assert_eq!(
            Plan::DECODE_ONLY,
            Plan::W_MASK
                | Plan::C_QWEN_WIDE_M4
                | Plan::C_FLASH_WIDE_QMV
                | Plan::C_QWEN_DFLASH_QMM
                | Plan::C_VERIFY_NAX_QMV
                | Plan::C_VERIFY_NAX_SDPA
                | Plan::K_INKLING2_KV_Q8
                | Plan::C_VERIFY_NAX_QMV_G32
                | Plan::C_DS41_VERIFY_NAX
                | Plan::C_DS41_SPARSE_DECODE_NAX
        );
        assert_eq!(plan.for_prefill(), Plan::C_TF32_PREFILL | Plan::K_DS41_PREFILL_INT8);
        assert_eq!(Plan::C_QWEN_WIDE_M4.for_prefill(), Plan::EXACT);
        assert_eq!(Plan::C_FLASH_WIDE_QMV.for_prefill(), Plan::EXACT);
        assert_eq!(Plan::EXACT.for_prefill(), Plan::EXACT);
    }

    #[test]
    fn decode_strips_every_prefill_only_knob_and_keeps_mtp() {
        use ModelKind::*;
        let kinds = [Qwen27, FlashNext, Qwen4Moe35B, Glm53, DeepSeek41, Bailing, Inkling2, Ernie55, Moss];
        for (bit, name) in Plan::KNOWN {
            let classes = [Plan::PREFILL_ONLY, Plan::DECODE_ONLY];
            assert_eq!(classes.iter().filter(|class| class.contains(bit)).count(), 1, "{name}");
            let prefill_only = Plan::PREFILL_ONLY.contains(bit);
            assert!(prefill_only || !name.ends_with("_PREFILL"), "{name}");
            assert_eq!(bit.for_decode(), if prefill_only { Plan::EXACT } else { bit }, "{name}");
            if prefill_only {
                assert_eq!(bit.for_prefill(), bit, "{name}");
                assert!(kinds.iter().all(|&kind| bit.allows_mtp(kind)), "{name}");
            }
        }

        let glm = Plan::C_TF32_PREFILL;
        for plan in [glm, Plan::PREFILL_ONLY] {
            assert!(plan.allows_mtp(ModelKind::Glm53), "{plan:?}");
            assert!(!plan.for_decode().intersects(Plan::PREFILL_ONLY), "{plan:?}");
            let lossy = plan | Plan::C_FLASH_WIDE_QMV;
            assert_eq!(lossy.for_decode(), Plan::C_FLASH_WIDE_QMV);
            assert!(!lossy.allows_mtp(ModelKind::Glm53), "{plan:?}");
        }
        assert!((glm | Plan::C_VERIFY_NAX_SDPA).allows_mtp(ModelKind::Qwen27));
        assert!(!AUTO_CERTIFIED.iter().any(|entry| entry.plan.intersects(glm)));
    }

    #[test]
    fn for_decode_width_strips_wide_m4_below_four_and_preserves_other_bits() {
        let wide_plus = Plan::C_QWEN_WIDE_M4 | Plan::W_HOT_HI6 | Plan::C_FLASH_WIDE_QMV;
        for active in 0..4 {
            assert_eq!(Plan::C_QWEN_WIDE_M4.for_decode_width(active), Plan::EXACT);
            assert_eq!(
                wide_plus.for_decode_width(active),
                Plan::W_HOT_HI6 | Plan::C_FLASH_WIDE_QMV
            );
            assert_eq!(Plan::EXACT.for_decode_width(active), Plan::EXACT);
        }
        for active in [4, 5, 8] {
            assert_eq!(Plan::C_QWEN_WIDE_M4.for_decode_width(active), Plan::C_QWEN_WIDE_M4);
            assert_eq!(wide_plus.for_decode_width(active), wide_plus);
        }
        assert_eq!(
            effective_decode_plans(&[Plan::C_QWEN_WIDE_M4; 4]),
            vec![Plan::C_QWEN_WIDE_M4; 4]
        );
        assert_eq!(
            effective_decode_plans(&[Plan::C_QWEN_WIDE_M4, Plan::C_QWEN_WIDE_M4, Plan::EXACT]),
            vec![Plan::EXACT; 3]
        );
        assert_eq!(
            effective_decode_plans(&[Plan::C_QWEN_WIDE_M4 | Plan::C_FLASH_WIDE_QMV, Plan::EXACT]),
            vec![Plan::C_FLASH_WIDE_QMV, Plan::EXACT]
        );
    }

    #[test]
    fn certified_tables_match_gate_receipts() {
        use ModelKind::*;
        assert_eq!(CERTIFICATION_VERSION, 10);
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
        assert!(FAST_CERTIFIED.is_empty());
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
            plan: Plan::C_FLASH_WIDE_QMV,
            receipt_sha256: "test",
        }];
        assert_eq!(lookup(&table, ModelKind::Qwen27, 8192, 4, false), Plan::EXACT);
        assert_eq!(lookup(&table, ModelKind::Qwen27, 8193, 4, false), Plan::C_FLASH_WIDE_QMV);
        assert_eq!(lookup(&table, ModelKind::Qwen27, 32_768, 2, false), Plan::C_FLASH_WIDE_QMV);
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
        assert!(PrecisionMode::Auto.allows_certified_defaults());
        assert!(PrecisionMode::Fast.allows_certified_defaults());
        assert!(!PrecisionMode::Exact.allows_certified_defaults());
        assert!("Exact".parse::<PrecisionMode>().is_err());
        let mode: PrecisionMode = serde_json::from_str("\"fast\"").unwrap();
        assert_eq!(mode, PrecisionMode::Fast);
        assert!(serde_json::from_str::<PrecisionMode>("\"lossy\"").is_err());
        assert_eq!(PrecisionMode::default(), PrecisionMode::Auto);
    }

    #[test]
    fn only_images_accept_veryfast() {
        for precision in ImagePrecision::ALL {
            assert_eq!(precision.as_str().parse(), Ok(precision));
            assert_eq!(serde_json::to_value(precision).unwrap(), precision.as_str());
        }
        assert!("VeryFast".parse::<ImagePrecision>().is_err());
        assert_eq!(ImagePrecision::default(), ImagePrecision::Auto);
        for mode in [PrecisionMode::Exact, PrecisionMode::Auto, PrecisionMode::Fast] {
            assert_eq!(ImagePrecision::from(mode).as_str(), mode.as_str());
        }
        let error = "veryfast".parse::<PrecisionMode>().unwrap_err();
        assert_eq!(error, "--precision must be auto, exact or fast, not \"veryfast\"");
        assert!(serde_json::from_str::<PrecisionMode>("\"veryfast\"").is_err());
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
        let plan = Plan::C_TF32_PREFILL | Plan::W_HOT_HI6;
        assert_eq!(plan.names(), ["C_TF32_PREFILL", "W_HOT_HI6"]);
        assert_eq!(format!("{:?}", Plan::EXACT), "Plan::EXACT");
        assert_eq!(serde_json::to_string(&plan).unwrap(), "4097");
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
            parse_candidate_plan_override(Some("0x2")),
            Ok(Some(Plan::C_QWEN_WIDE_M4))
        );
        assert_eq!(
            parse_candidate_plan_override(Some("0X20")),
            Ok(Some(Plan::C_BAILING_PREFILL))
        );
        assert!(parse_candidate_plan_override(Some("0x10")).is_err());
        assert!(parse_candidate_plan_override(Some("0x100")).is_err());
        assert!(parse_candidate_plan_override(Some("abc")).is_err());
        assert!(parse_candidate_plan_override(Some("0x40000000")).is_err());
        let conflicting = (Plan::W_HOT_HI6 | Plan::W_HOT_HI4).bits().to_string();
        assert!(parse_candidate_plan_override(Some(&conflicting)).is_err());
        // Non-env resolve paths remain compatible when no override is set.
        assert_eq!(
            try_resolve(PrecisionMode::Exact, ModelKind::Qwen27, 8192, 4),
            Ok(Plan::EXACT)
        );
    }
}
