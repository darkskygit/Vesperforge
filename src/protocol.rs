//! Shared zero-async semantic protocol, replay segment, sampling, and image job contracts.
//!
//! Kept in the synchronous root crate (`vesperforge`) so core inference, context storage,
//! image pipelines, and `crates/vf-serve` share a single source of truth without pulling
//! async runtime dependencies into the numerical core.

use serde::{Deserialize, Serialize};

/// Segment kind recorded at assistant generation time for deterministic multi-turn replay
/// without re-rendering historical assistant tool-call JSON through chat templates.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReplaySegKind {
    Reasoning,
    Content,
    ToolCall {
        call_id: String,
        name: String,
        canonical_args_sha256: [u8; 32],
    },
    End,
}

/// Token-ID segment persisted per assistant turn for exact prefix-cache continuation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplaySeg {
    pub kind: ReplaySegKind,
    pub token_ids: Vec<u32>,
    pub item_hash: [u8; 32],
}

/// Dialect decision for historical reasoning segments relative to the last user turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingRetention {
    Keep,
    Drop,
    EmptyPair,
}

/// Structured output or tool-call grammar constraint attached to a request.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OutputContract {
    #[default]
    Unconstrained,
    JsonObject,
    JsonSchema {
        name: String,
        canonical_schema_json: String,
        #[serde(default = "strict_by_default")]
        strict: bool,
    },
}

fn strict_by_default() -> bool {
    true
}

/// Stateless position-keyed sampling parameters (`Philox PRF(seed, abs_pos, vocab_idx)`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SamplingSpec {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<u32>,
    #[serde(default)]
    pub presence_penalty: f32,
    pub seed: u64,
    /// Unbounded 64-bit token limit; bounded only by each checkpoint's `max_position_embeddings`.
    pub max_output_tokens: Option<u64>,
    pub ignore_eos: bool,
    pub stop_token_ids: Vec<u32>,
    pub contract: OutputContract,
}

impl Default for SamplingSpec {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            presence_penalty: 0.0,
            seed: 42,
            max_output_tokens: None,
            ignore_eos: false,
            stop_token_ids: Vec::new(),
            contract: OutputContract::Unconstrained,
        }
    }
}

impl SamplingSpec {
    /// DFlash2 verifies unmasked draws with the same sampling readout as plain decode.
    pub fn supports_dflash2(&self) -> bool {
        self.temperature.is_finite()
            && self.temperature >= 0.0
            && self.presence_penalty == 0.0
            && matches!(self.contract, OutputContract::Unconstrained)
    }

    pub fn is_greedy_unconstrained(&self) -> bool {
        self.temperature <= 0.0
            && self.presence_penalty == 0.0
            && matches!(self.contract, OutputContract::Unconstrained)
    }

    /// True when decode must use the sampling readout rather than plain greedy argmax.
    pub fn uses_sampled_readout(&self, has_mask: bool) -> bool {
        self.temperature > 0.0 || self.presence_penalty != 0.0 || has_mask
    }
}

/// Dual-credit backpressure configuration for streaming `SemanticEvent`s from the GPU owner
/// thread to `vf-serve` SSE / WebSocket / CLI consumers, reserving one terminal slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EventCreditBudget {
    pub max_events: usize,
    pub max_bytes: usize,
}

impl Default for EventCreditBudget {
    fn default() -> Self {
        Self {
            max_events: 128,
            max_bytes: 256 * 1024,
        }
    }
}

/// Transport-neutral semantic event emitted only after passing the sentinel / MTP commit frontier.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum SemanticEvent {
    ResponseStarted {
        response_id: String,
        input_tokens: u64,
        cached_tokens: u64,
    },
    /// A prefill chunk finished: `completed` of `total` prompt tokens are in the lane state.
    PrefillProgress {
        completed: u64,
        total: u64,
    },
    ReasoningDelta {
        item_index: u32,
        text: String,
    },
    OutputTextDelta {
        item_index: u32,
        text: String,
    },
    ToolCallAdded {
        item_index: u32,
        call_id: String,
        name: String,
    },
    ToolCallArgsDelta {
        item_index: u32,
        call_id: String,
        delta: String,
    },
    ToolCallDone {
        item_index: u32,
        call_id: String,
        name: String,
        arguments_json: String,
    },
    SentinelRewind {
        from_position: u64,
        to_position: u64,
        reason: String,
    },
    Completed {
        output_tokens: u64,
        stop_reason: StopReason,
        replay_segments: Vec<ReplaySeg>,
        tip_block_key: Option<[u8; 32]>,
    },
    Interrupted {
        output_tokens: u64,
        rolled_back_to_turn_start: bool,
    },
    Failed {
        code: String,
        message: String,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    EndTurn,
    ToolCalls,
    MaxOutputTokens,
    MemoryPressure,
    StopSequence,
}

/// Target dimensions for unified image synthesis / editing jobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ImageSizeSpec {
    Exact { width: u32, height: u32 },
    MaxArea { max_pixels: u32 },
    AspectPreset { num: u16, den: u16, max_side: u32 },
}

/// Supported native Apple MLX / Metal super-resolution architectures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpscaleModelKind {
    RealEsrganX4Plus,
    RealEsrganX2Plus,
    RealEsrganAnime6B,
    RealEsrganGeneralX4V3,
    RealCugan2x,
    RealCugan3x,
    RealCugan4x,
    RealCuganPro2x,
    RealCuganPro3x,
}

/// Single LoRA adapter specification for `MOSS-Image` static FP32 (`D1a`) fusion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MossLoraLayer {
    pub path: String,
    pub scale: f32,
}
