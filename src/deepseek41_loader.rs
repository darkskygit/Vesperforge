//! Header-only checkpoint catalog and exact attention output weight encoding.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    ops::Range,
    os::unix::fs::{FileExt, MetadataExt},
    path::{Component, Path, PathBuf},
    sync::{Arc, OnceLock},
};

use serde::Deserialize;

use crate::{
    deepseek41_engram::{COMPRESSED_VOCAB_SIZE, LAYER_IDS, PAD_ID, TABLE_ROWS, VOCAB_SIZE},
    mapped_safetensors::{Entry, Header},
    oqh,
    quant_config::{Mode, OqhConfig, QuantSpec},
};

pub use crate::engram_stream::{RowExtent, RowTableReader, RowTableSpec, StreamableTableBytes};

const ENGRAM_WIDTH: usize = 256;
const MX_GROUP: usize = 32;

#[derive(Debug, Deserialize)]
pub struct DeepSeek41Yarn {
    pub rope_type: String,
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    pub beta_fast: Option<i32>,
    pub beta_slow: Option<i32>,
}

/// Fixed native dimensions shared by checkpoint validation and memory admission.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct DeepSeek41Geometry {
    pub num_layers: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub rope_head_dim: u32,
    pub hidden_size: u32,
    pub q_lora_rank: u32,
    pub o_lora_rank: u32,
    pub o_groups: u32,
    pub num_experts: u32,
    pub topk: u32,
    pub moe_intermediate: u32,
    pub shared_experts: u32,
    pub swa_window: u32,
    pub swa_ring_rows: u32,
    pub swa_row_bytes: u32,
    pub slab_row_bytes: u32,
    pub ratio1_owners: u32,
    pub ratio2_owners: u32,
    pub hc_mult: u32,
    pub hc_sinkhorn_iters: u32,
    pub index_heads: u32,
    pub index_head_dim: u32,
    pub index_topk: u32,
    pub candidate_source_layer: u32,
    pub candidate_topk_blocks: u32,
    pub candidate_block_size: u32,
    pub cone_tail_rows: u32,
    prefill_chunk_rows: u32,
    pub engram_cols: u32,
    pub engram_head_dim: u32,
    pub beta_fast: u32,
    pub beta_slow: u32,
    kv_sources: [u32; 4],
    index_sources: [u32; 8],
    compress_ratios: [u32; 40],
}

unsafe extern "C" {
    fn vf_dsv41_geometry(num_layers: i32, output: *mut DeepSeek41Geometry) -> bool;
    fn vf_dsv41_prefill_chunk_rows(max_streams: usize) -> u32;
}

/// Production prefill uses 4096 rows for one stream, 2048 for two, and 1024 for
/// three or more. `VESPERFORGE_DSV41_PREFILL_CHUNK_ROWS` can select 1024, 2048, or 4096.
pub fn deepseek41_prefill_chunk_for_streams(max_streams: usize) -> usize {
    // The native policy reads the process environment and takes no pointers.
    unsafe { vf_dsv41_prefill_chunk_rows(max_streams) as usize }
}

impl DeepSeek41Geometry {
    pub(crate) fn prefill_rows_for_streams(&self, max_streams: usize) -> usize {
        if self.num_layers == 40 {
            deepseek41_prefill_chunk_for_streams(max_streams)
        } else {
            self.prefill_chunk_rows as usize
        }
    }

    fn for_layers(num_layers: usize) -> Result<&'static Self, String> {
        use std::{mem::MaybeUninit, sync::OnceLock};
        static MINI: OnceLock<Option<DeepSeek41Geometry>> = OnceLock::new();
        static PRODUCTION: OnceLock<Option<DeepSeek41Geometry>> = OnceLock::new();
        let slot = match num_layers {
            4 => &MINI,
            40 => &PRODUCTION,
            _ => return Err("unsupported DeepSeek V4.1 layer count".into()),
        };
        slot.get_or_init(|| {
            let mut geometry = MaybeUninit::uninit();
            // The native factory initializes every field before returning true.
            unsafe {
                vf_dsv41_geometry(num_layers as i32, geometry.as_mut_ptr())
                    .then(|| geometry.assume_init())
            }
        }).as_ref().ok_or_else(|| "failed to read DeepSeek V4.1 native geometry".into())
    }
}

#[derive(Debug, Deserialize)]
struct DeepSeek41DeclaredGeometry {
    hidden_size: Option<u32>,
    moe_intermediate_size: Option<u32>,
    num_attention_heads: Option<u32>,
    num_key_value_heads: Option<u32>,
    head_dim: Option<u32>,
    qk_rope_head_dim: Option<u32>,
    q_lora_rank: Option<u32>,
    o_lora_rank: Option<u32>,
    o_groups: Option<u32>,
    sliding_window: Option<u32>,
    n_routed_experts: Option<u32>,
    n_shared_experts: Option<u32>,
    num_experts_per_tok: Option<u32>,
    index_head_dim: Option<u32>,
    index_topk: Option<u32>,
    candidate_source_layer_id: Option<u32>,
    candidate_topk_blocks: Option<u32>,
    candidate_block_size: Option<u32>,
    hc_mult: Option<u32>,
    hc_sinkhorn_iters: Option<u32>,
    norm_topk_prob: Option<bool>,
    scoring_func: Option<String>,
    topk_method: Option<String>,
    hidden_act: Option<String>,
    attention_bias: Option<bool>,
    swiglu_limit: Option<f64>,
    rms_norm_eps: Option<f64>,
    routed_scaling_factor: Option<f64>,
    rope_theta: Option<f64>,
    compress_rope_theta: Option<f64>,
    hc_eps: Option<f64>,
    kv_source_layer_ids: Option<Vec<u32>>,
    index_source_layer_ids: Option<Vec<u32>>,
}

#[derive(Debug, Deserialize)]
pub struct DeepSeek41Config {
    pub engram_vocab_size: u64,
    pub engram_compressed_vocab_size: u32,
    pub engram_num_embeddings: [u64; 2],
    pub engram_layer_ids: [usize; 2],
    pub engram_head_dim: usize,
    pub engram_n_heads: usize,
    pub engram_max_ngram_size: usize,
    pub engram_pad_token_id: u32,
    pub vocab_size: usize,
    pub index_n_heads: usize,
    pub rope_scaling: DeepSeek41Yarn,
    pub compress_ratios: Vec<usize>,
    pub max_position_embeddings: usize,
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub image_token_id: Option<u32>,
    #[serde(default)]
    pub num_nextn_predict_layers: Option<usize>,
    #[serde(default)]
    pub dspark_block_size: Option<usize>,
    #[serde(default)]
    pub dspark_noise_token_id: Option<u32>,
    #[serde(default)]
    pub dspark_target_layer_ids: Option<Vec<usize>>,
    #[serde(default)]
    pub dspark_markov_rank: Option<usize>,
    #[serde(default)]
    pub dspark_n_routed_experts: Option<usize>,
    #[serde(default)]
    pub dspark_num_experts_per_tok: Option<usize>,
    #[serde(flatten)]
    declared: DeepSeek41DeclaredGeometry,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeepSeek41DsparkConfig {
    pub num_stages: usize,
    pub block_size: usize,
    pub noise_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub markov_rank: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
}

impl DeepSeek41Config {
    pub fn recognizes(raw: &serde_json::Value) -> bool {
        [&raw["text_config"]["model_type"], &raw["model_type"]]
            .into_iter()
            .any(|kind| matches!(kind.as_str(),
                Some("deepseek_v41" | "deepseek_v41_text" | "deepseek_v41_flash" | "deepseek41")))
    }

    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct ConfigFile {
            #[serde(default)]
            bos_token_id: Option<u32>,
            #[serde(default)]
            image_token_id: Option<u32>,
            text_config: DeepSeek41Config,
        }
        let parsed = serde_json::from_slice::<ConfigFile>(bytes)
            .map_err(|err| err.to_string())?;
        let mut config = parsed.text_config;
        config.bos_token_id = config.bos_token_id.or(parsed.bos_token_id);
        config.image_token_id = parsed
            .image_token_id
            .or(config.image_token_id)
            .or(Some(crate::deepseek41_engram::IMAGE_ID));
        let geometry = config.geometry()?;
        config.validate_declared_dimensions(geometry, false)?;
        let model_geometry = match config.num_hidden_layers {
            40 => config.engram_vocab_size == 16_000_000
                && config.engram_compressed_vocab_size == COMPRESSED_VOCAB_SIZE
                && config.engram_num_embeddings == TABLE_ROWS
                && config.engram_layer_ids == LAYER_IDS
                && config.vocab_size == VOCAB_SIZE
                && config.index_n_heads == geometry.index_heads as usize
                && config.rope_scaling.factor == 16.0
                && config.rope_scaling.original_max_position_embeddings == 65_536
                && config.compress_ratios.len() == 43,
            4 => config.engram_vocab_size >= u64::from(config.engram_compressed_vocab_size)
                && (3..=256).contains(&config.engram_compressed_vocab_size)
                && config.engram_num_embeddings.iter().all(|&rows| rows > 0)
                && config.engram_layer_ids == [0, 1]
                && config.vocab_size == 256
                && config.index_n_heads == geometry.index_heads as usize
                && config.rope_scaling.factor == 4.0
                && config.rope_scaling.original_max_position_embeddings == 64
                && config.compress_ratios.iter().copied().eq(
                    geometry.compress_ratios[..4].iter().map(|&ratio| ratio as usize)
                ),
            _ => false,
        };
        if !model_geometry
            || config.engram_head_dim != ENGRAM_WIDTH
            || config.engram_n_heads != 8
            || config.engram_max_ngram_size != 4
            || config.engram_pad_token_id != PAD_ID
            || config.rope_scaling.rope_type != "yarn"
            || config.max_position_embeddings < config.rope_scaling.original_max_position_embeddings
        {
            return Err("unsupported DeepSeek V4.1 text_config geometry".into());
        }
        Ok(config)
    }
    pub fn image_token_id(&self) -> u32 {
        self.image_token_id
            .unwrap_or(crate::deepseek41_engram::IMAGE_ID)
    }

    pub(crate) fn geometry(&self) -> Result<&'static DeepSeek41Geometry, String> {
        DeepSeek41Geometry::for_layers(self.num_hidden_layers)
    }

    pub fn dspark_config(&self) -> Option<DeepSeek41DsparkConfig> {
        let num_stages = self.num_nextn_predict_layers.filter(|&n| n > 0)?;
        let target_layer_ids = self.dspark_target_layer_ids.clone().filter(|v| !v.is_empty())?;
        let block_size = self.dspark_block_size.unwrap_or(5);
        let noise_token_id = self.dspark_noise_token_id?;
        let markov_rank = self.dspark_markov_rank.unwrap_or(256);
        let n_routed_experts = self.dspark_n_routed_experts.unwrap_or(128);
        let num_experts_per_tok = self.dspark_num_experts_per_tok.unwrap_or(3);
        if block_size == 0
            || usize::try_from(noise_token_id).ok().is_none_or(|id| id >= self.vocab_size)
            || markov_rank == 0
            || n_routed_experts == 0
            || num_experts_per_tok == 0
            || num_experts_per_tok > n_routed_experts
            || target_layer_ids.iter().any(|&l| l >= self.num_hidden_layers)
            || target_layer_ids.windows(2).any(|w| w[1] <= w[0])
        {
            return None;
        }
        Some(DeepSeek41DsparkConfig {
            num_stages,
            block_size,
            noise_token_id,
            target_layer_ids,
            markov_rank,
            n_routed_experts,
            num_experts_per_tok,
        })
    }

    fn validate_declared_dimensions(&self, geometry: &DeepSeek41Geometry, required: bool) -> Result<(), String> {
        macro_rules! check {
            ($actual:expr, $name:ident, $expected:expr) => {
                if match $actual {
                    Some(actual) => actual != $expected,
                    None => required,
                } {
                    return Err(concat!("unsupported DeepSeek text_config field ", stringify!($name)).into());
                }
            };
        }
        check!(self.declared.hidden_size, hidden_size, geometry.hidden_size);
        check!(self.declared.moe_intermediate_size, moe_intermediate_size, geometry.moe_intermediate);
        check!(self.declared.num_attention_heads, num_attention_heads, geometry.q_heads);
        check!(self.declared.num_key_value_heads, num_key_value_heads, geometry.kv_heads);
        check!(self.declared.head_dim, head_dim, geometry.head_dim);
        check!(self.declared.qk_rope_head_dim, qk_rope_head_dim, geometry.rope_head_dim);
        check!(self.declared.q_lora_rank, q_lora_rank, geometry.q_lora_rank);
        check!(self.declared.o_lora_rank, o_lora_rank, geometry.o_lora_rank);
        check!(self.declared.o_groups, o_groups, geometry.o_groups);
        check!(self.declared.sliding_window, sliding_window, geometry.swa_window);
        check!(self.declared.n_routed_experts, n_routed_experts, geometry.num_experts);
        check!(self.declared.n_shared_experts, n_shared_experts, geometry.shared_experts);
        check!(self.declared.num_experts_per_tok, num_experts_per_tok, geometry.topk);
        check!(self.declared.index_head_dim, index_head_dim, geometry.index_head_dim);
        check!(self.declared.index_topk, index_topk, geometry.index_topk);
        check!(self.declared.candidate_source_layer_id, candidate_source_layer_id, geometry.candidate_source_layer);
        check!(self.declared.candidate_topk_blocks, candidate_topk_blocks, geometry.candidate_topk_blocks);
        check!(self.declared.candidate_block_size, candidate_block_size, geometry.candidate_block_size);
        check!(self.declared.hc_mult, hc_mult, geometry.hc_mult);
        check!(self.declared.hc_sinkhorn_iters, hc_sinkhorn_iters, geometry.hc_sinkhorn_iters);
        Ok(())
    }

    /// Check the declared production layout before loading native weights.
    pub(crate) fn validate_native_geometry(&self) -> Result<(), String> {
        let geometry = self.geometry()?;
        self.validate_declared_dimensions(geometry, self.num_hidden_layers == 40)?;
        if self.num_hidden_layers == 4 {
            return Ok(());
        }
        if self.declared.norm_topk_prob != Some(true) {
            return Err("unsupported DeepSeek text_config field norm_topk_prob".into());
        }
        if self.declared.scoring_func.as_deref() != Some("sqrtsoftplus") {
            return Err("unsupported DeepSeek text_config field scoring_func".into());
        }
        if self.declared.topk_method.as_deref() != Some("noaux_tc") {
            return Err("unsupported DeepSeek text_config field topk_method".into());
        }
        if self.declared.hidden_act.as_deref() != Some("silu") {
            return Err("unsupported DeepSeek text_config field hidden_act".into());
        }
        if self.declared.attention_bias != Some(false) {
            return Err("unsupported DeepSeek text_config field attention_bias".into());
        }
        if self.declared.swiglu_limit != Some(10.0) {
            return Err("unsupported DeepSeek text_config field swiglu_limit".into());
        }
        if self.declared.rms_norm_eps != Some(1e-20) {
            return Err("unsupported DeepSeek text_config field rms_norm_eps".into());
        }
        if self.declared.routed_scaling_factor != Some(1.5) {
            return Err("unsupported DeepSeek text_config field routed_scaling_factor".into());
        }
        if self.declared.rope_theta != Some(10_000.0) {
            return Err("unsupported DeepSeek text_config field rope_theta".into());
        }
        if self.declared.compress_rope_theta != Some(160_000.0) {
            return Err("unsupported DeepSeek text_config field compress_rope_theta".into());
        }
        if self.declared.hc_eps != Some(1e-6) {
            return Err("unsupported DeepSeek text_config field hc_eps".into());
        }
        if self.declared.kv_source_layer_ids.as_deref() != Some(&geometry.kv_sources)
            || self.declared.index_source_layer_ids.as_deref() != Some(&geometry.index_sources)
            || self.rope_scaling.beta_fast != Some(geometry.beta_fast as i32)
            || self.rope_scaling.beta_slow != Some(geometry.beta_slow as i32)
            || !self.compress_ratios.iter().take(geometry.num_layers as usize).copied().eq(
                geometry.compress_ratios.iter().map(|&ratio| ratio as usize)
            )
        {
            return Err("unsupported DeepSeek RoPE or compression geometry".into());
        }
        Ok(())
    }

}

#[derive(Debug, Clone)]
pub struct DeepSeek41Tensor {
    /// Name as stored in this file.
    pub name: String,
    pub path: PathBuf,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub range: Range<u64>,
}

impl DeepSeek41Tensor {
    pub fn bytes(&self) -> u64 {
        self.range.end - self.range.start
    }

    fn matches(&self, dtype: &str, shape: &[usize]) -> bool {
        self.dtype == dtype && self.shape == shape
    }
}

/// Snapshot of an open descriptor's metadata for in-place mutation checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FileIdentity {
    pub dev: u64,
    pub ino: u64,
    pub nlink: u64,
    pub size: u64,
    pub mtime_sec: i64,
    pub mtime_nsec: i64,
    pub ctime_sec: i64,
    pub ctime_nsec: i64,
}

impl FileIdentity {
    pub(crate) fn of(file: &File) -> std::io::Result<Self> {
        let meta = file.metadata()?;
        Ok(Self {
            dev: meta.dev(),
            ino: meta.ino(),
            nlink: meta.nlink(),
            size: meta.len(),
            mtime_sec: meta.mtime(),
            mtime_nsec: meta.mtime_nsec(),
            ctime_sec: meta.ctime(),
            ctime_nsec: meta.ctime_nsec(),
        })
    }

    /// Whether `after` is this file once an atomic replacement unlinked it: the same inode,
    /// size and mtime with no link left. The ctime moves with the unlink, so these fields
    /// cannot tell an unlink from an equal-length write that restored the mtime.
    fn unlinked(self, after: Self) -> bool {
        self.nlink > 0
            && after.nlink == 0
            && self.dev == after.dev
            && self.ino == after.ino
            && self.size == after.size
            && self.mtime_sec == after.mtime_sec
            && self.mtime_nsec == after.mtime_nsec
    }

    /// Check the open `file` against `self`, the identity of the bytes a model loaded, and
    /// return the identity to expect next, or `None` when the bytes may differ. Any metadata
    /// change fails, except the first unlink: that one passes only when the bytes still hash
    /// to `digest`, the digest the weight fingerprint read before the unlink.
    pub(crate) fn verify(
        self,
        file: &File,
        digest: Option<&RegionDigest>,
    ) -> std::io::Result<Option<Self>> {
        let current = Self::of(file)?;
        if current == self {
            return Ok(Some(current));
        }
        let Some(digest) = digest.filter(|_| self.unlinked(current)) else {
            return Ok(None);
        };
        if digest.start > 0 {
            let Some(expected_header) = digest.header_sha256 else {
                return Ok(None);
            };
            let rehashed = crate::weight_digest::verify_files(&[
                (file, 0, digest.start),
                (file, digest.start, digest.end),
            ])?;
            // A write during the read moves the ctime.
            return Ok(
                (rehashed == [expected_header, digest.sha256] && Self::of(file)? == current)
                    .then_some(current),
            );
        }
        let rehashed = crate::weight_digest::verify_files(&[(file, 0, digest.end)])?;
        // A write during the read moves the ctime.
        Ok((rehashed == [digest.sha256] && Self::of(file)? == current).then_some(current))
    }
}

/// The SHA-256 of a pinned file as the weight fingerprint read it: payload bytes `start..end`
/// plus the SafeTensors length prefix and JSON header `0..start` when `start > 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RegionDigest {
    pub start: u64,
    pub end: u64,
    pub sha256: [u8; 32],
    pub header_sha256: Option<[u8; 32]>,
}

/// A file descriptor opened once at load and shared by fingerprinting, native ingestion,
/// conversion and streaming. `digest` is set when the weight fingerprint reads the file.
#[derive(Clone, Debug)]
pub(crate) struct PinnedShard {
    pub file: Arc<File>,
    pub identity: FileIdentity,
    pub digest: Arc<OnceLock<RegionDigest>>,
}

impl PinnedShard {
    pub(crate) fn open(path: &Path) -> std::io::Result<Self> {
        Self::new(File::open(path)?)
    }

    pub(crate) fn new(file: File) -> std::io::Result<Self> {
        let identity = FileIdentity::of(&file)?;
        Ok(Self { file: Arc::new(file), identity, digest: Arc::default() })
    }

    /// Fail when the file may no longer hold the bytes it held when it was opened.
    pub(crate) fn verify(&self) -> std::io::Result<()> {
        match self.identity.verify(&self.file, self.digest.get())? {
            Some(_) => Ok(()),
            None => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "a weight file changed after it was opened",
            )),
        }
    }
}

#[derive(Debug)]
pub(crate) struct PinnedDeepSeek41 {
    pub root: PathBuf,
    pub manifest: DeepSeek41Manifest,
    pub config_bytes: Vec<u8>,
    pub index_bytes: Option<Vec<u8>>,
    /// Pinned shards keyed by their resolved path, the `path` of each tensor.
    pub files: BTreeMap<PathBuf, PinnedShard>,
    /// Each adopted shard by its name under the root, mapped to its key in `files`. A
    /// weight fingerprint hashes these names so a symlinked shard matches its unpinned
    /// fingerprint.
    pub names: BTreeMap<PathBuf, PathBuf>,
}

fn read_pinned_bytes(path: &Path) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|err| err.to_string())?;
    let id = FileIdentity::of(&file).map_err(|err| err.to_string())?;
    let mut bytes = vec![0u8; id.size as usize];
    file.read_exact_at(&mut bytes, 0).map_err(|err| err.to_string())?;
    if FileIdentity::of(&file).map_err(|err| err.to_string())? != id {
        return Err(format!("checkpoint metadata changed while reading {}", path.display()));
    }
    Ok(bytes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngramFormat {
    Fp8,
    Affine { bits: u32, group_size: u32 },
}

impl EngramFormat {
    /// Payload bytes in one hash row for a validated Engram format.
    pub const fn row_bytes(self) -> usize {
        match self {
            Self::Fp8 => ENGRAM_WIDTH + ENGRAM_WIDTH / MX_GROUP,
            Self::Affine { bits, group_size } => {
                ENGRAM_WIDTH * bits as usize / 8 + 2 * (ENGRAM_WIDTH / group_size as usize * 2)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Woa8Target {
    Layer(usize),
    Mtp(usize),
}

impl Woa8Target {
    fn key(self) -> String {
        match self {
            Self::Layer(layer) => format!("layers.{layer}.attn.wo_a.weight"),
            Self::Mtp(stage) => format!("mtp.{stage}.attn.wo_a.weight"),
        }
    }
}

#[derive(Debug)]
pub struct DeepSeek41Manifest {
    pub config: DeepSeek41Config,
    tensors: BTreeMap<String, DeepSeek41Tensor>,
    quant: BTreeMap<String, QuantSpec>,
    tables: [RowTableSpec; 2],
    engram_format: EngramFormat,
    files: Vec<PathBuf>,
    base_bytes: u64,
    vision_bytes: u64,
    table_bytes: StreamableTableBytes,
    woa8: BTreeMap<Woa8Target, u64>,
    woa8_savings: BTreeMap<Woa8Target, u64>,
    /// Rotated routed expert banks (`"omlx_oqh"`), keyed like `tensors`.
    oqh: Option<OqhConfig>,
    /// The signs of each rotated projection that loads.
    oqh_masks: Vec<oqh::Mask>,
}

impl DeepSeek41Manifest {
    pub fn inspect(checkpoint: &Path, include_mtp: bool) -> Result<Self, String> {
        Self::inspect_pinned(checkpoint, include_mtp).map(|pinned| pinned.manifest)
    }

    pub(crate) fn inspect_pinned(
        checkpoint: &Path,
        include_mtp: bool,
    ) -> Result<PinnedDeepSeek41, String> {
        Self::inspect_pinned_with_mtp(checkpoint, |_| include_mtp).map(|(pinned, _)| pinned)
    }

    /// Select the drafter from the same config bytes the loader pins.
    pub(crate) fn inspect_pinned_with_mtp(
        checkpoint: &Path,
        include_mtp: impl FnOnce(&serde_json::Value) -> bool,
    ) -> Result<(PinnedDeepSeek41, bool), String> {
        let root = fs::canonicalize(checkpoint).map_err(|err| err.to_string())?;
        let config_path = checkpoint_file(&root, Path::new("config.json"))?;
        let config_bytes = read_pinned_bytes(&config_path)?;
        let config = DeepSeek41Config::parse(&config_bytes)?;
        let raw: serde_json::Value = serde_json::from_slice(&config_bytes).map_err(|err| err.to_string())?;
        let oqh = raw.get("omlx_oqh").map(|value| rotated_banks(value, &raw)).transpose()?;
        let include_mtp = include_mtp(&raw);
        let (index, index_bytes) = read_index_pinned(&root)?;
        let files = indexed_shards(index.as_ref()).with_engram(&root)?;

        let mut adopted = BTreeMap::new();
        let mut pinned_files = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let mut external = BTreeMap::new();
        let mut engram_main = BTreeMap::new();
        let mut found = BTreeSet::new();
        let mut vision_bytes = 0u64;
        // Rotation signs stay out of the model: the loader packs them into masks.
        let mut signs = BTreeMap::new();
        let mut loaded = Vec::new();
        for relative in files {
            let Some(path) = resolve_checkpoint_shard(&root, &relative)? else {
                continue;
            };
            let sidecar = relative.starts_with("engram");
            let shard =
                PinnedShard::open(&path).map_err(|err| format!("{}: {err}", relative.display()))?;
            let header = Header::read(&shard.file)
                .map_err(|err| format!("{}: {err}", relative.display()))?;
            let mut shard_adopted = false;
            for (name, value) in &header.entries {
                if let Some(expected) = index.as_ref().and_then(|map| map.get(name)) {
                    if expected != &relative {
                        return Err(format!("wrong shard for checkpoint tensor {name}"));
                    }
                    found.insert(name.clone());
                } else if index.is_some() && !sidecar {
                    return Err(format!("unindexed model tensor {name}"));
                }
                let key = name.strip_prefix("language_model.").unwrap_or(name);
                let engram_embed = key.contains(".engram.embed.");
                if !sidecar && !include_mtp && key.starts_with("mtp.") {
                    // Keep the source fingerprint independent of which tensors we map.
                    adopted.insert(root.join(&relative), path.clone());
                    shard_adopted = true;
                    continue;
                }
                if !sidecar && excluded(key) {
                    if let Ok(entry) = serde_json::from_value::<Entry>(value.clone())
                        && let Some(byte_len) = entry_bytes(&entry)
                    {
                        vision_bytes = vision_bytes.saturating_add(byte_len as u64);
                    }
                    continue;
                }
                let entry: Entry = serde_json::from_value(value.clone())
                    .map_err(|err| format!("invalid tensor {name}: {err}"))?;
                if !sidecar && !engram_embed && matches!(entry.dtype.as_str(), "F8_E4M3" | "F8_E8M0") {
                    return Err(format!(
                        "unpacked microscaling tensor in main shards: {name}"
                    ));
                }
                let byte_len = entry_bytes(&entry)
                    .ok_or_else(|| format!("invalid dtype or shape for {name}"))?;
                let range = header
                    .range(&entry, byte_len)
                    .map_err(|err| format!("invalid byte range for {name}: {err}"))?;
                let tensor = DeepSeek41Tensor {
                    name: name.clone(),
                    path: path.clone(),
                    dtype: entry.dtype,
                    shape: entry.shape,
                    range: range.start as u64..range.end as u64,
                };
                if !sidecar && !engram_embed {
                    loaded.push(key.to_owned());
                }
                // Rotated groups load under their model names and keep their stored names.
                let model_key = if sidecar || engram_embed { None } else { oqh::model_name(key) };
                let selected = if sidecar {
                    &mut external
                } else if engram_embed {
                    &mut engram_main
                } else if oqh::is_signs(key) {
                    &mut signs
                } else {
                    &mut tensors
                };
                let key = model_key.as_deref().unwrap_or(key);
                if selected.insert(key.to_owned(), tensor).is_some() {
                    return Err(format!("duplicate checkpoint tensor {key}"));
                }
                if !sidecar || engram_embed {
                    adopted.insert(root.join(&relative), path.clone());
                    shard_adopted = true;
                }
            }
            if shard_adopted {
                pinned_files.entry(path).or_insert(shard);
            }
        }
        if let Some(index) = &index
            && let Some(name) = index.keys().find(|key| !found.contains(*key))
        {
            return Err(format!("missing checkpoint tensor {name}"));
        }

        let accepts = |name: &str| include_mtp || !name.starts_with("mtp.");
        oqh::check_names(oqh.as_ref(), loaded.iter().map(String::as_str), &accepts, &[])?;
        let mut oqh_masks = Vec::new();
        if let Some(OqhConfig::V1 { tensors: layouts }) = &oqh {
            for (prefix, spec) in layouts {
                if !oqh::loads(prefix, ".weight", &accepts, &[])? {
                    continue;
                }
                let weight = &tensors[&format!("{prefix}.weight")];
                let cols = oqh::input_width(prefix, *spec, &weight.dtype, &weight.shape)?;
                let sign: &DeepSeek41Tensor = &signs[&format!("{prefix}.oqh_signs")];
                let file = pinned_files
                    .get(&sign.path)
                    .ok_or_else(|| format!("unpinned shard for {prefix}.oqh_signs"))?;
                let mut bytes = vec![0; sign.bytes() as usize];
                crate::weight_digest::read_exact_aligned_at(&file.file, sign.range.start, &mut bytes)
                    .map_err(|err| format!("{prefix}.oqh_signs: {err}"))?;
                oqh_masks.push(oqh::pack_signs(prefix, *spec, cols, &sign.dtype, &sign.shape, &bytes)?);
            }
        }
        let (tables, table_bytes, engram_format) = engram_specs(&config, &tensors, &external, &engram_main)?;
        let quant = packed_projections(&tensors, oqh.as_ref())?;
        let dspark_stages = config.dspark_config().map_or(0, |d| d.num_stages);
        let mut base_bytes = 0u64;
        let mut woa8_savings = BTreeMap::new();
        for (key, tensor) in &tensors {
            base_bytes = base_bytes
                .checked_add(tensor.bytes())
                .ok_or("checkpoint byte count overflows")?;
            if let Some(target) = woa8_target(key) {
                match target {
                    Woa8Target::Layer(layer) if layer >= config.num_hidden_layers => {
                        return Err(format!("invalid attention output weight {key}"));
                    }
                    Woa8Target::Mtp(_) if dspark_stages == 0 => continue,
                    Woa8Target::Mtp(stage) if stage >= dspark_stages => {
                        return Err(format!("invalid attention output weight {key}"));
                    }
                    _ => {}
                }
                if tensor.shape.len() != 2 {
                    return Err(format!("invalid attention output weight {key}"));
                }
                if key.strip_suffix(".weight")
                    .and_then(|name| quant.get(name))
                    .is_some_and(|spec| spec.mode == Mode::Affine || matches!(target, Woa8Target::Mtp(_)))
                {
                    continue;
                }
                if tensor.dtype != "BF16" || tensor.shape[1] % MX_GROUP != 0 {
                    if matches!(target, Woa8Target::Mtp(_)) {
                        continue;
                    }
                    return Err(format!("invalid BF16 attention output weight {key}"));
                }
                let elements = tensor.bytes() / 2;
                woa8_savings.insert(target, elements - elements / MX_GROUP as u64);
            }
        }
        let manifest = Self {
            config,
            tensors,
            quant,
            tables,
            engram_format,
            files: adopted.keys().cloned().collect(),
            base_bytes,
            vision_bytes,
            table_bytes,
            woa8: BTreeMap::new(),
            woa8_savings,
            oqh,
            oqh_masks,
        };
        Ok((PinnedDeepSeek41 {
            root,
            manifest,
            config_bytes,
            index_bytes,
            files: pinned_files,
            names: adopted,
        }, include_mtp))
    }

    /// Main model tensors keyed by their name within the language model.
    pub fn tensors(&self) -> &BTreeMap<String, DeepSeek41Tensor> {
        &self.tensors
    }

    /// Whether the inspected manifest includes checkpoint-local DSpark draft weights.
    pub fn has_dspark_weights(&self) -> bool {
        self.tensors.contains_key("mtp.0.main_proj.weight")
    }

    /// Total payload bytes of loaded `mtp.*` tensors.
    pub fn mtp_bytes(&self) -> u64 {
        self.tensors
            .iter()
            .filter(|(k, _)| k.starts_with("mtp."))
            .map(|(_, t)| t.bytes())
            .sum()
    }

    /// Total payload bytes of trunk tensors excluding `mtp.*`.
    pub fn trunk_bytes(&self) -> u64 {
        self.base_bytes.saturating_sub(self.mtp_bytes())
    }

    /// Total payload bytes of vision tower and aligner tensors excluded from the text trunk.
    pub fn vision_bytes(&self) -> u64 {
        self.vision_bytes
    }

    /// The rotated routed expert banks of an `"omlx_oqh"` checkpoint.
    pub(crate) fn oqh(&self) -> Option<&OqhConfig> {
        self.oqh.as_ref()
    }

    /// The signs of each rotated projection that loads.
    pub(crate) fn oqh_masks(&self) -> &[oqh::Mask] {
        &self.oqh_masks
    }

    /// Drop `mtp.*` tensors from the in-memory manifest without re-opening shards.
    pub fn drop_mtp(&mut self) {
        self.oqh_masks.retain(|mask| !mask.prefix.starts_with("mtp."));
        let mut removed = 0u64;
        self.tensors.retain(|k, t| {
            if k.starts_with("mtp.") {
                removed = removed.saturating_add(t.bytes());
                false
            } else {
                true
            }
        });
        if removed == 0 {
            return;
        }
        self.base_bytes = self.base_bytes.saturating_sub(removed);
        self.quant.retain(|k, _| !k.starts_with("mtp."));
        self.woa8_savings.retain(|target, _| !matches!(target, Woa8Target::Mtp(_)));
        self.woa8.retain(|target, _| !matches!(target, Woa8Target::Mtp(_)));
    }

    /// Layouts for tensors already packed in the checkpoint.
    pub fn quantization(&self, projection: &str) -> Option<QuantSpec> {
        self.quant.get(projection).copied()
    }

    /// Count the actual adopted layouts after re-encoding and output parity checks.
    pub fn resident_bytes(&self, woa8_enabled: bool) -> u64 {
        self.base_bytes
            - if woa8_enabled {
                self.woa8.values().sum::<u64>()
            } else {
                0
            }
    }

    /// Lower bound if every BF16 output projection can adopt the smaller layout.
    pub fn woa8_candidate_bytes(&self) -> u64 {
        self.base_bytes - self.woa8_savings.values().sum::<u64>()
    }

    pub(crate) fn woa8_candidate(&self, key: &str) -> Option<Woa8Target> {
        woa8_target(key).filter(|target| self.woa8_savings.contains_key(target))
    }

    pub fn streamable_table_bytes(&self) -> StreamableTableBytes {
        self.table_bytes
    }

    /// Resident token embedding bytes that can stream from the checkpoint.
    pub fn embed_table_bytes(&self) -> u64 {
        crate::glm_embed::deepseek_embed_layout(self).map_or(0, |(_, bytes)| bytes)
    }

    pub fn adopted_files(&self) -> Vec<PathBuf> {
        self.files.clone()
    }

    pub fn engram_table_specs(&self) -> [RowTableSpec; 2] {
        self.tables.clone()
    }

    pub fn engram_format(&self) -> EngramFormat {
        self.engram_format
    }

    /// Device bytes for weights and caller-projected execution buffers.
    pub fn device_projection_bytes(
        &self,
        woa8_enabled: bool,
        resident_tables: bool,
        runtime_bytes: u64,
    ) -> u64 {
        let tables = if resident_tables {
            self.table_bytes.resident
        } else {
            0
        };
        self.resident_bytes(woa8_enabled)
            .saturating_add(tables)
            .saturating_add(runtime_bytes)
    }

    /// Try 1x32 encodings and keep the original layer if a BF16 bit changes.
    pub fn woa8_reencode_layer(
        &self,
        layer: usize,
        bf16_bytes: &[u8],
        rows: usize,
        cols: usize,
    ) -> Option<Woa8Encoded> {
        self.woa8_reencode(Woa8Target::Layer(layer), bf16_bytes, rows, cols)
    }

    /// Try 1x32 encodings for a DSpark draft stage and keep BF16 if any bit changes.
    pub fn woa8_reencode_mtp(
        &self,
        stage: usize,
        bf16_bytes: &[u8],
        rows: usize,
        cols: usize,
    ) -> Option<Woa8Encoded> {
        self.woa8_reencode(Woa8Target::Mtp(stage), bf16_bytes, rows, cols)
    }

    pub(crate) fn woa8_reencode(
        &self,
        target: Woa8Target,
        bf16_bytes: &[u8],
        rows: usize,
        cols: usize,
    ) -> Option<Woa8Encoded> {
        let weight = self.tensors.get(&target.key())?;
        if !weight.matches("BF16", &[rows, cols]) || weight.bytes() != bf16_bytes.len() as u64 {
            return None;
        }
        let (weight_codes, scale_codes) = encode_woa8(bf16_bytes, cols)?;
        Some(Woa8Encoded {
            target,
            rows,
            cols,
            weight_codes,
            scale_codes,
            source_path: weight.path.clone(),
            source_range: weight.range.clone(),
        })
    }

    /// Call after the native projection has passed stock output parity.
    pub fn adopt_woa8_layer(&mut self, encoded: &Woa8Encoded, stock_output_matches: bool) -> bool {
        let key = encoded.target.key();
        let Some(weight) = self.tensors.get(&key) else {
            return false;
        };
        if weight.range != encoded.source_range || weight.path != encoded.source_path {
            return false;
        }
        if !stock_output_matches {
            self.woa8.remove(&encoded.target);
            return false;
        }
        self.woa8
            .insert(encoded.target, weight.bytes() - encoded.bytes());
        true
    }
}

type WeightIndex = BTreeMap<String, PathBuf>;

fn read_index_pinned(root: &Path) -> Result<(Option<WeightIndex>, Option<Vec<u8>>), String> {
    let relative = Path::new("model.safetensors.index.json");
    match root.join(relative).symlink_metadata() {
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok((None, None)),
        Err(err) => return Err(err.to_string()),
    }
    #[derive(Deserialize)]
    struct Index {
        weight_map: WeightIndex,
    }
    let path = checkpoint_file(root, relative)?;
    let bytes = read_pinned_bytes(&path)?;
    let index = serde_json::from_slice::<Index>(&bytes)
        .map(|index| index.weight_map)
        .map_err(|err| err.to_string())?;
    Ok((Some(index), Some(bytes)))
}

/// The index paths declared by a checkpoint, kept for metadata-only change checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeepSeek41ShardIndex(BTreeSet<PathBuf>);

impl DeepSeek41ShardIndex {
    pub fn read(checkpoint: &Path) -> Result<Self, String> {
        let root = fs::canonicalize(checkpoint).map_err(|err| err.to_string())?;
        let (index, _) = read_index_pinned(&root)?;
        Ok(indexed_shards(index.as_ref()))
    }

    /// List the logical shard paths the loader can open before inspecting tensor contents.
    pub fn checkpoint_paths(&self, checkpoint: &Path) -> Result<Vec<PathBuf>, String> {
        let root = fs::canonicalize(checkpoint).map_err(|err| err.to_string())?;
        let mut paths = Vec::new();
        for relative in self.with_engram(&root)? {
            if resolve_checkpoint_shard(&root, &relative)?.is_some() {
                paths.push(checkpoint.join(relative));
            }
        }
        Ok(paths)
    }

    fn with_engram(&self, root: &Path) -> Result<BTreeSet<PathBuf>, String> {
        let mut files = self.0.clone();
        match root.join("engram").symlink_metadata() {
            Ok(_) => list_safetensors(root, Path::new("engram"), &mut files)?,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.to_string()),
        }
        Ok(files)
    }
}

fn indexed_shards(index: Option<&WeightIndex>) -> DeepSeek41ShardIndex {
    DeepSeek41ShardIndex(match index {
        Some(index) => index.values().cloned().collect(),
        None => BTreeSet::from([PathBuf::from("model.safetensors")]),
    })
}

fn resolve_checkpoint_shard(root: &Path, relative: &Path) -> Result<Option<PathBuf>, String> {
    if relative.extension().and_then(|ext| ext.to_str()) != Some("safetensors") {
        return Err(format!("invalid checkpoint shard {}", relative.display()));
    }
    match checkpoint_file(root, relative) {
        Ok(path) => Ok(Some(path)),
        Err(_) if relative.starts_with("engram") && is_dangling_symlink(&root.join(relative)) => {
            Ok(None)
        }
        Err(err) => Err(err),
    }
}

fn checkpoint_file(root: &Path, relative: &Path) -> Result<PathBuf, String> {
    if relative.as_os_str().is_empty()
        || relative
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err(format!(
            "invalid relative checkpoint path {}",
            relative.display()
        ));
    }
    let path = root.join(relative);
    let resolved =
        fs::canonicalize(&path).map_err(|err| format!("{}: {err}", relative.display()))?;
    if !resolved.starts_with(root) || !resolved.is_file() {
        return Err(format!(
            "checkpoint file escapes root or is not a file: {}",
            relative.display()
        ));
    }
    Ok(resolved)
}

fn is_dangling_symlink(path: &Path) -> bool {
    path.symlink_metadata()
        .is_ok_and(|meta| meta.file_type().is_symlink())
        && fs::metadata(path).is_err_and(|err| err.kind() == std::io::ErrorKind::NotFound)
}

fn list_safetensors(
    root: &Path,
    relative: &Path,
    files: &mut BTreeSet<PathBuf>,
) -> Result<(), String> {
    let path = root
        .join(relative)
        .canonicalize()
        .map_err(|err| err.to_string())?;
    if !path.starts_with(root) {
        return Err(format!(
            "checkpoint directory escapes root: {}",
            relative.display()
        ));
    }
    for item in fs::read_dir(path).map_err(|err| err.to_string())? {
        let item = item.map_err(|err| err.to_string())?;
        let file = relative.join(item.file_name());
        if file.extension().and_then(|ext| ext.to_str()) == Some("safetensors") {
            files.insert(file);
        }
    }
    Ok(())
}

fn excluded(key: &str) -> bool {
    key.starts_with("vision.")
        || key.starts_with("vision_tower.")
        || key.starts_with("aligner.")
        || matches!(key, "image_start" | "image_end" | "image_newline")
}

fn entry_bytes(entry: &Entry) -> Option<usize> {
    let size: usize = match entry.dtype.as_str() {
        "U8" | "I8" | "BOOL" | "F8_E4M3" | "F8_E8M0" => 1,
        "BF16" | "F16" | "U16" | "I16" => 2,
        "F32" | "U32" | "I32" => 4,
        "F64" | "U64" | "I64" => 8,
        _ => return None,
    };
    entry.shape.iter().try_fold(size, |bytes, &dim| {
        (dim != 0).then(|| bytes.checked_mul(dim)).flatten()
    })
}

fn woa8_target(key: &str) -> Option<Woa8Target> {
    if let Some(layer) = key
        .strip_prefix("layers.")
        .and_then(|rest| rest.strip_suffix(".attn.wo_a.weight"))
        .and_then(|num| num.parse().ok())
    {
        return Some(Woa8Target::Layer(layer));
    }
    key.strip_prefix("mtp.")?
        .strip_suffix(".attn.wo_a.weight")?
        .parse()
        .ok()
        .map(Woa8Target::Mtp)
}

fn engram_specs(
    config: &DeepSeek41Config,
    main: &BTreeMap<String, DeepSeek41Tensor>,
    sidecar: &BTreeMap<String, DeepSeek41Tensor>,
    engram_main: &BTreeMap<String, DeepSeek41Tensor>,
) -> Result<([RowTableSpec; 2], StreamableTableBytes, EngramFormat), String> {
    for name in engram_main.keys().chain(sidecar.keys()) {
        if let Some((prefix, _)) = name.split_once(".engram.embed.")
            && !config.engram_layer_ids.iter().any(|layer| prefix == format!("layers.{layer}"))
        {
            return Err(format!("unexpected Engram tensor {name}"));
        }
    }
    let mut tables = Vec::new();
    let mut byte_len = 0;
    let mut table_format = None;
    let geometry = config.geometry()?;
    let hidden = geometry.hidden_size as usize;
    let hc_mult = geometry.hc_mult as usize;
    let input = geometry.engram_cols as usize * geometry.engram_head_dim as usize;
    let output = (hc_mult + 1) * hidden;
    for (table_id, (layer, rows)) in config.engram_layer_ids.into_iter()
        .zip(config.engram_num_embeddings).enumerate()
    {
        let prefix = format!("layers.{layer}.engram");
        let get = |source, suffix, dtype, shape: &[usize]| {
            require_tensor(source, &format!("{prefix}.{suffix}"), dtype, shape)
        };
        get(main, "wkv.weight", "U32", &[output, input / 4])?;
        get(main, "wkv.scales", "U8", &[output, input / MX_GROUP])?;
        for (suffix, dtype, shape) in [
            ("wkv.weight", "F8_E4M3", [output, input]),
            ("wkv.scale", "F8_E8M0", [output / MX_GROUP, input / MX_GROUP]),
            ("q_weight", "BF16", [hc_mult, hidden]),
            ("k_weight", "BF16", [hc_mult, hidden]),
        ] {
            let key = format!("{prefix}.{suffix}");
            if sidecar.contains_key(&key) {
                get(sidecar, suffix, dtype, &shape)?;
            }
        }
        let table_prefix = format!("{prefix}.embed.");
        let embeds = |source: &BTreeMap<String, DeepSeek41Tensor>| {
            source.range(table_prefix.clone()..)
                .take_while(|(name, _)| name.starts_with(&table_prefix))
                .map(|(name, _)| name[table_prefix.len()..].to_owned())
                .collect::<Vec<_>>()
        };
        let main_embeds = embeds(engram_main);
        let sidecar_embeds = embeds(sidecar);
        let in_main = !main_embeds.is_empty();
        let main_fp8 = in_main
            && engram_main
                .get(&format!("{table_prefix}weight"))
                .is_some_and(|tensor| tensor.dtype == "F8_E4M3");
        let unexpected = || format!("unexpected Engram layout for layer {layer}");
        if (in_main && !sidecar_embeds.is_empty())
            || main.contains_key(&format!("{prefix}.wkv.scale"))
            || sidecar.contains_key(&format!("{prefix}.wkv.scales"))
        {
            return Err(unexpected());
        }
        let (names, allowed) = if main_fp8 {
            (main_embeds, &["weight", "scales"][..])
        } else if in_main {
            (main_embeds, &["weight", "scales", "biases"][..])
        } else {
            (sidecar_embeds, &["weight", "scale"][..])
        };
        if let Some(suffix) = names.iter().find(|name| !allowed.contains(&name.as_str())) {
            return Err(format!("unexpected Engram tensor {table_prefix}{suffix}"));
        }
        let rows_usize = usize::try_from(rows).map_err(|err| err.to_string())?;
        let (format, parts) = if main_fp8 {
            let weights = get(engram_main, "embed.weight", "F8_E4M3", &[rows_usize, ENGRAM_WIDTH])?;
            let scales = get(engram_main, "embed.scales", "F8_E8M0", &[rows_usize, ENGRAM_WIDTH / MX_GROUP])?;
            (EngramFormat::Fp8, vec![(weights, ENGRAM_WIDTH), (scales, ENGRAM_WIDTH / MX_GROUP)])
        } else if in_main {
            let cols = |suffix| {
                engram_main.get(&format!("{table_prefix}{suffix}")).and_then(|tensor| {
                    let [_, cols] = tensor.shape[..] else { return None };
                    Some(cols)
                }).ok_or_else(unexpected)
            };
            let packed_cols = cols("weight")?;
            let groups = cols("scales")?;
            let group_size = ENGRAM_WIDTH.checked_div(groups)
                .filter(|size| matches!(size, 32 | 64 | 128) && ENGRAM_WIDTH % groups == 0)
                .ok_or_else(unexpected)?;
            let packed_bits = packed_cols.checked_mul(32).ok_or_else(unexpected)?;
            let bits = packed_bits / ENGRAM_WIDTH;
            if packed_bits % ENGRAM_WIDTH != 0 || !matches!(bits, 2 | 4 | 8) {
                return Err(unexpected());
            }
            let weights = get(engram_main, "embed.weight", "U32", &[rows_usize, packed_cols])?;
            let scales = get(engram_main, "embed.scales", "BF16", &[rows_usize, groups])?;
            let biases = get(engram_main, "embed.biases", "BF16", &[rows_usize, groups])?;
            (
                EngramFormat::Affine { bits: bits as u32, group_size: group_size as u32 },
                vec![(weights, packed_cols * 4), (scales, groups * 2), (biases, groups * 2)],
            )
        } else {
            let weights = get(sidecar, "embed.weight", "F8_E4M3", &[rows_usize, ENGRAM_WIDTH])?;
            let scales = get(sidecar, "embed.scale", "F8_E8M0", &[rows_usize, ENGRAM_WIDTH / MX_GROUP])?;
            (EngramFormat::Fp8, vec![(weights, ENGRAM_WIDTH), (scales, ENGRAM_WIDTH / MX_GROUP)])
        };
        if *table_format.get_or_insert((format, in_main)) != (format, in_main) {
            return Err(unexpected());
        }
        byte_len += parts.iter().map(|(tensor, _)| tensor.bytes()).sum::<u64>();
        tables.push(RowTableSpec {
            table_id: table_id as u32,
            rows,
            extents: parts.into_iter()
                .map(|(tensor, bytes)| RowExtent {
                    path: tensor.path.clone(),
                    base: tensor.range.start,
                    stride: bytes as u64,
                    bytes,
                })
                .collect(),
        });
    }
    Ok((
        tables.try_into().expect("two Engram tables"),
        StreamableTableBytes::same(byte_len),
        table_format.expect("two Engram tables").0,
    ))
}

fn require_tensor<'a>(
    source: &'a BTreeMap<String, DeepSeek41Tensor>,
    key: &str,
    dtype: &str,
    shape: &[usize],
) -> Result<&'a DeepSeek41Tensor, String> {
    source
        .get(key)
        .filter(|tensor| tensor.matches(dtype, shape))
        .ok_or_else(|| format!("expected {key} with {dtype} shape {shape:?}"))
}

/// The rotated banks of `"omlx_oqh"` keyed like the manifest tensors (without
/// `language_model.`). A `"quantization"` or `"quantization_config"` entry that covers a
/// rotated projection (its own name or the nearest module above it, with or without
/// `language_model.`) with another layout is an error.
fn rotated_banks(value: &serde_json::Value, raw: &serde_json::Value) -> Result<OqhConfig, String> {
    let strip = |prefix: String| {
        let Some(key) = prefix.strip_prefix("language_model.") else { return prefix };
        key.to_owned()
    };
    let tables = || ["quantization", "quantization_config"].into_iter().filter_map(|key| raw.get(key));
    let layouts = match OqhConfig::parse(value)? {
        OqhConfig::V1 { tensors } => tensors,
        OqhConfig::V2 { tensors } => {
            let mut keyed = BTreeMap::new();
            for (prefix, code) in tensors {
                let key = strip(prefix);
                if tables().any(|table| quantization_override(table, &key, false).is_some()) {
                    return Err(format!("{key} has two quantization entries"));
                }
                if keyed.insert(key.clone(), code).is_some() {
                    return Err(format!("duplicate trellis tensor {key}"));
                }
            }
            return Ok(OqhConfig::V2 { tensors: keyed });
        }
    };
    let mut tensors = BTreeMap::new();
    for (prefix, spec) in layouts {
        let stripped = prefix.strip_prefix("language_model.").unwrap_or(&prefix);
        for table in tables() {
            let entry = quantization_override(table, stripped, true);
            if let Some(entry) = entry
                && (entry.get("bits").and_then(serde_json::Value::as_i64) != Some(i64::from(spec.bits))
                    || entry.get("group_size").and_then(serde_json::Value::as_i64)
                        != Some(i64::from(spec.group_size)))
            {
                return Err(format!("{prefix} has two quantization entries"));
            }
        }
        let key = strip(prefix);
        if tensors.insert(key.clone(), spec).is_some() {
            return Err(format!("duplicate rotated tensor {key}"));
        }
    }
    Ok(OqhConfig::V1 { tensors })
}

fn quantization_override<'a>(
    table: &'a serde_json::Value, prefix: &str, object_only: bool,
) -> Option<&'a serde_json::Value> {
    std::iter::successors(Some(prefix), |name| name.rsplit_once('.').map(|(head, _)| head))
        .find_map(|name| {
            table.get(name).or_else(|| table.get(format!("language_model.{name}")))
                .filter(|entry| !object_only || entry.is_object())
        })
}

/// MX scales (`U8`) give `mxfp4` or `mxfp8` in groups of 32. Affine projections use 2, 3, 4,
/// 5, 6 or 8 bits with BF16 scales in groups of 64. A rotated projection takes its group size
/// from `"omlx_oqh"` and also accepts F16 scales. Affine biases match their scales.
fn packed_projections(
    tensors: &BTreeMap<String, DeepSeek41Tensor>,
    oqh: Option<&OqhConfig>,
) -> Result<BTreeMap<String, QuantSpec>, String> {
    let mut result = BTreeMap::new();
    for (key, scale) in tensors {
        let Some(projection) = key.strip_suffix(".scales") else {
            continue;
        };
        let invalid = || format!("invalid MLX row-group layout for {projection}");
        let weight = tensors
            .get(&format!("{projection}.weight"))
            .ok_or_else(invalid)?;
        let (groups, scale_rows) = scale.shape.split_last().ok_or_else(invalid)?;
        let (words, weight_rows) = weight.shape.split_last().ok_or_else(invalid)?;
        if weight.dtype != "U32" || scale_rows != weight_rows || scale_rows.is_empty() {
            return Err(invalid());
        }
        let packed_bits = words.checked_mul(32).ok_or_else(invalid)?;
        let rotated = match oqh {
            Some(OqhConfig::V1 { tensors }) => tensors.get(projection),
            _ => None,
        };
        let group_size = match (scale.dtype.as_str(), rotated) {
            ("U8", None) => MX_GROUP,
            ("BF16" | "F16", Some(spec)) => spec.group_size as usize,
            ("BF16", None) => 64,
            _ => return Err(invalid()),
        };
        let input_cols = groups.checked_mul(group_size).ok_or_else(invalid)?;
        if input_cols == 0 || packed_bits % input_cols != 0 {
            return Err(invalid());
        }
        let bits = packed_bits / input_cols;
        let mode = match (scale.dtype.as_str(), bits) {
            ("U8", 8) => Mode::Mxfp8,
            ("U8", 4) => Mode::Mxfp4,
            ("BF16" | "F16", 2 | 3 | 4 | 5 | 6 | 8) => {
                require_tensor(
                    tensors,
                    &format!("{projection}.biases"),
                    &scale.dtype,
                    &scale.shape,
                )?;
                Mode::Affine
            }
            _ => return Err(invalid()),
        };
        if let Some(spec) = rotated
            && spec.bits as usize != bits
        {
            return Err(format!("{projection} does not match its omlx_oqh entry"));
        }
        let spec = QuantSpec {
            group_size: group_size as i32,
            bits: bits as i32,
            mode,
        };
        spec.validate()?;
        result.insert(projection.to_owned(), spec);
    }
    for (key, weight) in tensors {
        if let Some(projection) = key.strip_suffix(".weight")
            && weight.dtype == "U32"
            && !result.contains_key(projection)
        {
            return Err(format!("missing row-group scales for {projection}"));
        }
    }
    Ok(result)
}

/// E4M3 codes in row order and one E8M0 exponent per 32 columns.
#[derive(Debug)]
pub struct Woa8Encoded {
    target: Woa8Target,
    rows: usize,
    cols: usize,
    weight_codes: Vec<u8>,
    scale_codes: Vec<u8>,
    source_path: PathBuf,
    source_range: Range<u64>,
}

impl Woa8Encoded {
    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }

    /// View in MLX as little-endian U32 words of shape [rows, cols / 4].
    pub fn weight_codes(&self) -> &[u8] {
        &self.weight_codes
    }

    /// MLX U8 scales of shape [rows, cols / 32].
    pub fn scale_codes(&self) -> &[u8] {
        &self.scale_codes
    }

    pub fn bytes(&self) -> u64 {
        (self.weight_codes.len() + self.scale_codes.len()) as u64
    }
}

fn encode_woa8(source: &[u8], cols: usize) -> Option<(Vec<u8>, Vec<u8>)> {
    if cols % MX_GROUP != 0 {
        return None;
    }
    let mut weights = Vec::with_capacity(source.len() / 2);
    let mut scales = Vec::with_capacity(source.len() / (2 * MX_GROUP));
    for group in source.chunks_exact(2 * MX_GROUP) {
        let bits: [u16; MX_GROUP] =
            std::array::from_fn(|col| u16::from_le_bytes([group[2 * col], group[2 * col + 1]]));
        let abs_max = bits.iter().map(|bits| bits & 0x7fff).max()?;
        if abs_max >= 0x7f80 {
            return None;
        }

        // Choose the smallest exponent whose E4M3 range covers the whole group.
        // F64 keeps both ends of the BF16 range exact while applying E8M0.
        let max = f64::from(from_bf16(abs_max));
        let mut exponent = (exponent_of(max) - 8).max(-127);
        let mut scale = power_of_two(exponent);
        if max > 448.0 * scale {
            exponent += 1;
            scale *= 2.0;
        }
        scales.push(u8::try_from(exponent + 127).ok()?);
        for bits in bits {
            let abs = f64::from(from_bf16(bits & 0x7fff));
            let code = encode_e4m3(abs / scale);
            let decoded = decode_e4m3(code) * scale;
            let sign = bits & 0x8000;
            if (to_bf16(decoded as f32) | sign) != bits {
                return None;
            }
            weights.push(code | ((sign >> 8) as u8));
        }
    }
    Some((weights, scales))
}

fn from_bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

pub(crate) fn to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn exponent_of(value: f64) -> i32 {
    ((value.to_bits() >> 52) as i32) - 1023
}

pub(crate) fn power_of_two(exponent: i32) -> f64 {
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

fn encode_e4m3(value: f64) -> u8 {
    let exponent = exponent_of(value);
    if exponent < -6 {
        (value * 512.0).round_ties_even() as u8
    } else {
        let mantissa = (value / power_of_two(exponent - 3)).round_ties_even() as u8;
        ((exponent + 6) as u8 * 8) + mantissa
    }
}

pub(crate) fn decode_e4m3(code: u8) -> f64 {
    let exponent = i32::from(code >> 3);
    let mantissa = f64::from(code & 7);
    if exponent == 0 {
        mantissa / 512.0
    } else {
        (8.0 + mantissa) * power_of_two(exponent - 10)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A DeepSeek checkpoint directory: the Engram layout the manifest needs, plus `extra`
    /// main tensors (name, dtype, shape, bytes or zeros) and `config.json` with `extra_config`.
    struct OqhFixture(PathBuf);

    impl Drop for OqhFixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_tensors(path: &Path, tensors: &[(String, &str, Vec<usize>, Option<Vec<u8>>)]) {
        use std::io::Write;
        let mut offset = 0usize;
        let mut entries = serde_json::Map::new();
        let mut sizes = Vec::new();
        for (name, dtype, shape, data) in tensors {
            let item = match *dtype {
                "U8" | "F8_E4M3" | "F8_E8M0" => 1,
                "BF16" | "F16" => 2,
                _ => 4,
            };
            let bytes = shape.iter().product::<usize>() * item;
            assert!(data.as_ref().is_none_or(|data| data.len() == bytes), "{name}");
            entries.insert(name.clone(), serde_json::json!({"dtype": dtype, "shape": shape,
                                                           "data_offsets": [offset, offset + bytes]}));
            sizes.push(bytes);
            offset += bytes;
        }
        let header = serde_json::to_vec(&entries).unwrap();
        let mut file = File::create(path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&header).unwrap();
        let start = 8 + header.len() as u64;
        file.set_len(start + offset as u64).unwrap();
        let mut cursor = start;
        for ((_, _, _, data), bytes) in tensors.iter().zip(sizes) {
            if let Some(data) = data {
                file.write_all_at(data, cursor).unwrap();
            }
            cursor += bytes as u64;
        }
    }

    fn oqh_fixture(extra: Vec<(String, &str, Vec<usize>, Option<Vec<u8>>)>, extra_config: serde_json::Value) -> OqhFixture {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "vf-dsv41-oqh-{}-{}", std::process::id(), NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("engram")).unwrap();
        let mut config = serde_json::json!({"text_config": {
            "engram_vocab_size": 16_000_000, "engram_compressed_vocab_size": 99_092,
            "engram_num_embeddings": TABLE_ROWS, "engram_layer_ids": LAYER_IDS, "engram_head_dim": 256,
            "engram_n_heads": 8, "engram_max_ngram_size": 4, "engram_pad_token_id": PAD_ID,
            "vocab_size": VOCAB_SIZE, "index_n_heads": 32, "num_hidden_layers": 40,
            "max_position_embeddings": 1_048_576, "compress_ratios": vec![0; 43],
            "rope_scaling": {"rope_type": "yarn", "factor": 16, "original_max_position_embeddings": 65_536}
        }});
        for (key, value) in extra_config.as_object().unwrap() {
            config[key] = value.clone();
        }
        fs::write(dir.join("config.json"), config.to_string()).unwrap();
        let mut tensors = Vec::new();
        for layer in LAYER_IDS {
            tensors.push((format!("language_model.layers.{layer}.engram.wkv.weight"), "U32", vec![25_600, 1_536], None));
            tensors.push((format!("language_model.layers.{layer}.engram.wkv.scales"), "U8", vec![25_600, 192], None));
        }
        tensors.extend(extra);
        write_tensors(&dir.join("model.safetensors"), &tensors);
        let index: serde_json::Map<_, _> =
            tensors.iter().map(|(name, ..)| (name.clone(), serde_json::json!("model.safetensors"))).collect();
        fs::write(dir.join("model.safetensors.index.json"), serde_json::json!({"weight_map": index}).to_string()).unwrap();
        for (layer, rows) in LAYER_IDS.into_iter().zip(TABLE_ROWS) {
            let rows = rows as usize;
            write_tensors(&dir.join(format!("engram/{layer}.safetensors")), &[
                (format!("layers.{layer}.engram.embed.weight"), "F8_E4M3", vec![rows, 256], None),
                (format!("layers.{layer}.engram.embed.scale"), "F8_E8M0", vec![rows, 8], None),
                (format!("layers.{layer}.engram.wkv.weight"), "F8_E4M3", vec![25_600, 6_144], None),
                (format!("layers.{layer}.engram.wkv.scale"), "F8_E8M0", vec![800, 192], None),
            ]);
        }
        OqhFixture(dir)
    }

    type FixtureTensor = (String, &'static str, Vec<usize>, Option<Vec<u8>>);

    fn affine_table(layer: usize, rows: u64) -> Vec<FixtureTensor> {
        let prefix = format!("language_model.layers.{layer}.engram.embed");
        vec![
            (format!("{prefix}.weight"), "U32", vec![rows as usize, 32], None),
            (format!("{prefix}.scales"), "BF16", vec![rows as usize, 8], None),
            (format!("{prefix}.biases"), "BF16", vec![rows as usize, 8], None),
        ]
    }

    fn fp8_main_table(layer: usize, rows: u64) -> Vec<FixtureTensor> {
        let prefix = format!("language_model.layers.{layer}.engram.embed");
        vec![
            (format!("{prefix}.weight"), "F8_E4M3", vec![rows as usize, ENGRAM_WIDTH], None),
            (format!("{prefix}.scales"), "F8_E8M0", vec![rows as usize, ENGRAM_WIDTH / MX_GROUP], None),
        ]
    }

    fn affine_fixture(tables: &[(usize, Vec<FixtureTensor>)], keep_sidecars: &[usize]) -> OqhFixture {
        let fixture = oqh_fixture(Vec::new(), serde_json::json!({}));
        let dir = &fixture.0;
        for layer in LAYER_IDS {
            if !keep_sidecars.contains(&layer) {
                fs::remove_file(dir.join(format!("engram/{layer}.safetensors"))).unwrap();
            }
        }
        if keep_sidecars.is_empty() {
            fs::remove_dir(dir.join("engram")).unwrap();
        }
        let index_path = dir.join("model.safetensors.index.json");
        let mut index: serde_json::Value = serde_json::from_slice(&fs::read(&index_path).unwrap()).unwrap();
        for (layer, tensors) in tables {
            let filename = format!("table-{layer}.safetensors");
            write_tensors(&dir.join(&filename), tensors);
            for (name, ..) in tensors {
                index["weight_map"][name] = serde_json::json!(filename);
            }
        }
        fs::write(index_path, index.to_string()).unwrap();
        fixture
    }

    #[test]
    fn affine_engram_streams_from_pinned_main_shards() {
        let tables = LAYER_IDS.into_iter().zip(TABLE_ROWS)
            .map(|(layer, rows)| (layer, affine_table(layer, rows)))
            .collect::<Vec<_>>();
        let fixture = affine_fixture(&tables, &[]);
        let fp8 = oqh_fixture(Vec::new(), serde_json::json!({}));
        let fp8 = DeepSeek41Manifest::inspect(&fp8.0, false).unwrap();
        let pinned = DeepSeek41Manifest::inspect_pinned(&fixture.0, false).unwrap();
        let manifest = &pinned.manifest;
        assert_eq!(fp8.engram_format(), EngramFormat::Fp8);
        assert_eq!(manifest.engram_format(), EngramFormat::Affine { bits: 4, group_size: 32 });
        assert!(!pinned.root.join("engram").exists());
        assert!(manifest.tensors().keys().all(|name| !name.contains(".engram.embed.")));
        assert_eq!(manifest.base_bytes, fp8.base_bytes);
        assert_eq!(
            manifest.streamable_table_bytes(),
            StreamableTableBytes::same(TABLE_ROWS.iter().sum::<u64>() * 160),
        );

        let specs = manifest.engram_table_specs();
        for (table, spec) in specs.iter().enumerate() {
            let path = pinned.root.join(format!("table-{}.safetensors", LAYER_IDS[table]));
            assert!(manifest.adopted_files().contains(&path));
            assert_eq!(spec.table_id as usize, table);
            assert_eq!(spec.rows, TABLE_ROWS[table]);
            assert_eq!(spec.extents.len(), 3);
            let header = Header::read(&pinned.files[&path].file).unwrap();
            for ((extent, stride), (name, ..)) in spec.extents.iter().zip([128, 16, 16]).zip(&tables[table].1) {
                let entry: Entry = serde_json::from_value(header.entries[name].clone()).unwrap();
                let range = header.range(&entry, entry_bytes(&entry).unwrap()).unwrap();
                assert_eq!(extent.path, path);
                assert_eq!(extent.base, range.start as u64);
                assert_eq!(extent.stride, stride);
                assert_eq!(extent.bytes, stride as usize);
            }
        }
        let reader = RowTableReader::with_cache_budget_with_opener(&specs, 0, |path| {
            Ok(pinned.files[path].clone())
        }).unwrap();
        for (table, rows) in TABLE_ROWS.into_iter().enumerate() {
            assert_eq!(reader.fetch_rows_ordered(table as u32, 1, &[rows - 1]).unwrap(), vec![0; 160]);
        }
    }

    #[test]
    fn fp8_engram_streams_from_pinned_main_shards() {
        let tables = LAYER_IDS.into_iter().zip(TABLE_ROWS)
            .map(|(layer, rows)| (layer, fp8_main_table(layer, rows)))
            .collect::<Vec<_>>();
        let fixture = affine_fixture(&tables, &[]);
        for (table, (layer, rows)) in LAYER_IDS.into_iter().zip(TABLE_ROWS).enumerate() {
            let path = fixture.0.join(format!("table-{layer}.safetensors"));
            let file = fs::OpenOptions::new().read(true).write(true).open(&path).unwrap();
            let header = Header::read(&file).unwrap();
            let weight_name = format!("language_model.layers.{layer}.engram.embed.weight");
            let scale_name = format!("language_model.layers.{layer}.engram.embed.scales");
            let weight_entry: Entry = serde_json::from_value(header.entries[&weight_name].clone()).unwrap();
            let scale_entry: Entry = serde_json::from_value(header.entries[&scale_name].clone()).unwrap();
            let weight_range = header.range(&weight_entry, entry_bytes(&weight_entry).unwrap()).unwrap();
            let scale_range = header.range(&scale_entry, entry_bytes(&scale_entry).unwrap()).unwrap();
            let weight_row = vec![0x30u8 + table as u8; ENGRAM_WIDTH];
            let scale_row = vec![0x70u8 + table as u8; ENGRAM_WIDTH / MX_GROUP];
            file.write_all_at(&weight_row, weight_range.start as u64 + (rows - 1) * ENGRAM_WIDTH as u64).unwrap();
            file.write_all_at(&scale_row, scale_range.start as u64 + (rows - 1) * (ENGRAM_WIDTH / MX_GROUP) as u64).unwrap();
        }
        let sidecar = oqh_fixture(Vec::new(), serde_json::json!({}));
        let sidecar = DeepSeek41Manifest::inspect(&sidecar.0, false).unwrap();
        let pinned = DeepSeek41Manifest::inspect_pinned(&fixture.0, false).unwrap();
        let manifest = &pinned.manifest;
        assert_eq!(manifest.engram_format(), EngramFormat::Fp8);
        assert!(!pinned.root.join("engram").exists());
        assert!(manifest.tensors().keys().all(|name| !name.contains(".engram.embed.")));
        assert_eq!(manifest.base_bytes, sidecar.base_bytes);
        assert_eq!(manifest.resident_bytes(false), sidecar.resident_bytes(false));
        assert_eq!(
            manifest.device_projection_bytes(false, false, 0),
            sidecar.device_projection_bytes(false, false, 0),
        );
        assert_eq!(
            manifest.streamable_table_bytes(),
            StreamableTableBytes::same(TABLE_ROWS.iter().sum::<u64>() * 264),
        );

        let specs = manifest.engram_table_specs();
        for (table, spec) in specs.iter().enumerate() {
            let path = pinned.root.join(format!("table-{}.safetensors", LAYER_IDS[table]));
            assert!(manifest.adopted_files().contains(&path));
            assert_eq!(spec.table_id as usize, table);
            assert_eq!(spec.rows, TABLE_ROWS[table]);
            assert_eq!(spec.extents.len(), 2);
            let header = Header::read(&pinned.files[&path].file).unwrap();
            for ((extent, stride), (name, ..)) in spec.extents.iter().zip([256u64, 8]).zip(&tables[table].1) {
                let entry: Entry = serde_json::from_value(header.entries[name].clone()).unwrap();
                let range = header.range(&entry, entry_bytes(&entry).unwrap()).unwrap();
                assert_eq!(extent.path, path);
                assert_eq!(extent.base, range.start as u64);
                assert_eq!(extent.stride, stride);
                assert_eq!(extent.bytes, stride as usize);
            }
        }
        let reader = RowTableReader::with_cache_budget_with_opener(&specs, 0, |path| {
            Ok(pinned.files[path].clone())
        }).unwrap();
        for (table, rows) in TABLE_ROWS.into_iter().enumerate() {
            let mut expected = vec![0x30u8 + table as u8; ENGRAM_WIDTH];
            expected.extend(vec![0x70u8 + table as u8; ENGRAM_WIDTH / MX_GROUP]);
            assert_eq!(reader.fetch_rows_ordered(table as u32, 1, &[rows - 1]).unwrap(), expected);
        }
    }

    #[test]
    fn rejects_invalid_engram_table_layouts() {
        let [first, second] = LAYER_IDS;
        let [rows1, rows2] = TABLE_ROWS;
        let table1 = || affine_table(first, rows1);
        let table2 = || affine_table(second, rows2);
        let second_layout = format!("unexpected Engram layout for layer {second}");
        let first_layout = format!("unexpected Engram layout for layer {first}");
        let check = |tables: &[(usize, Vec<FixtureTensor>)], sidecars: &[usize], expected: &str| {
            let fixture = affine_fixture(tables, sidecars);
            let error = DeepSeek41Manifest::inspect(&fixture.0, false).unwrap_err();
            assert!(error.contains(expected), "expected {expected:?}, got {error:?}");
        };

        check(&[(first, table1())], &[second], &second_layout);
        check(&[(first, table1()), (second, table2())], &[first], &first_layout);
        check(&[(first, table1()), (second, table2()), (2, affine_table(2, rows1))], &[], "unexpected Engram tensor layers.2");

        let mut missing = table2();
        missing.pop();
        check(&[(first, table1()), (second, missing)], &[], "embed.biases");
        let mut unknown = table2();
        unknown.push((format!("layers.{second}.engram.embed.extra"), "BF16", vec![1, 1], None));
        check(&[(first, table1()), (second, unknown)], &[], "unexpected Engram tensor");

        for (packed_cols, groups, expected) in [
            (24, 8, "invalid bit width"),
            (33, 8, "fractional bit width"),
            (32, 16, "invalid group size"),
            (32, 3, "fractional group size"),
            (16, 8, "mismatched bit width"),
            (32, 4, "mismatched group size"),
        ] {
            let mut table = table2();
            table[0].2[1] = packed_cols;
            table[1].2[1] = groups;
            table[2].2[1] = groups;
            let fixture = affine_fixture(&[(first, table1()), (second, table)], &[]);
            assert_eq!(DeepSeek41Manifest::inspect(&fixture.0, false).unwrap_err(), second_layout, "{expected}");
        }
        let mut wrong_rows = table2();
        wrong_rows[0].2[0] -= 1;
        check(&[(first, table1()), (second, wrong_rows)], &[], "embed.weight");
        let mut wrong_rank = table2();
        wrong_rank[1].2.push(1);
        check(&[(first, table1()), (second, wrong_rank)], &[], &second_layout);
        let mut wrong_dtype = table2();
        wrong_dtype[2].1 = "F16";
        check(&[(first, table1()), (second, wrong_dtype)], &[], "embed.biases");

        let fp8_1 = || fp8_main_table(first, rows1);
        let fp8_2 = || fp8_main_table(second, rows2);
        check(&[(first, table1()), (second, fp8_2())], &[], &second_layout);
        check(&[(first, fp8_1())], &[second], &second_layout);
        check(&[(first, fp8_1()), (second, fp8_2())], &[first], &first_layout);

        let mut fp8_biases = fp8_2();
        fp8_biases.push((format!("language_model.layers.{second}.engram.embed.biases"), "BF16", vec![rows2 as usize, 8], None));
        check(&[(first, fp8_1()), (second, fp8_biases)], &[], "unexpected Engram tensor");

        let mut fp8_singular = fp8_2();
        fp8_singular[1].0 = format!("language_model.layers.{second}.engram.embed.scale");
        check(&[(first, fp8_1()), (second, fp8_singular)], &[], "unexpected Engram tensor");

        let mut fp8_extra = fp8_2();
        fp8_extra.push((format!("language_model.layers.{second}.engram.embed.extra"), "F8_E8M0", vec![1, 1], None));
        check(&[(first, fp8_1()), (second, fp8_extra)], &[], "unexpected Engram tensor");

        let mut fp8_missing_scales = fp8_2();
        fp8_missing_scales.pop();
        check(&[(first, fp8_1()), (second, fp8_missing_scales)], &[], "embed.scales");

        let mut fp8_wrong_scale_dtype = fp8_2();
        fp8_wrong_scale_dtype[1].1 = "U8";
        check(&[(first, fp8_1()), (second, fp8_wrong_scale_dtype)], &[], "embed.scales");

        let mut fp8_wrong_shape = fp8_2();
        fp8_wrong_shape[0].2[1] = 128;
        check(&[(first, fp8_1()), (second, fp8_wrong_shape)], &[], "embed.weight");
    }

    /// A rotated affine projection `[2 experts, rows, cols]` with its signs.
    fn rotated(prefix: &str, rows: usize, cols: usize, bits: usize, group: usize, scale: &str)
        -> Vec<(String, &'static str, Vec<usize>, Option<Vec<u8>>)> {
        let signs: Vec<u8> = (0..cols).flat_map(|c| (if c % 7 == 0 { 0xbc00u16 } else { 0x3c00 }).to_le_bytes()).collect();
        let block = if cols % 256 == 0 { 256 } else { 128 };
        let dtype: &'static str = if scale == "F16" { "F16" } else { "BF16" };
        vec![
            (format!("{prefix}.weight"), "U32", vec![2, rows, cols * bits / 32], None),
            (format!("{prefix}.oqh_scales"), dtype, vec![2, rows, cols / group], None),
            (format!("{prefix}.oqh_biases"), dtype, vec![2, rows, cols / group], None),
            (format!("{prefix}.oqh_signs"), "F16", vec![cols / block, block], Some(signs)),
        ]
    }

    fn spec(bits: usize, block: usize, group: usize) -> serde_json::Value {
        serde_json::json!({"bits": bits, "block": block, "group_size": group})
    }

    #[test]
    fn deepseek41_trellis_manifest_counts_original_tensors_with_mixed_weights() {
        let projection = "language_model.layers.2.attn.wq_b";
        let plain = "language_model.layers.2.attn.compressor.wkv";
        let mut extra: Vec<(String, &str, Vec<usize>, Option<Vec<u8>>)> = [
            (".tq_words", "U32", vec![128, 240]),
            (".tq_rscale", "F32", vec![128]),
            (".tq_isign", "U32", vec![5, 8]),
            (".tq_osign", "U32", vec![1, 4]),
        ].into_iter().map(|(suffix, dtype, shape)| (format!("{projection}{suffix}"), dtype, shape, None)).collect();
        extra.extend([
            (format!("{plain}.weight"), "U32", vec![128, 1280], None),
            (format!("{plain}.scales"), "BF16", vec![128, 80], None),
            (format!("{plain}.biases"), "BF16", vec![128, 80], None),
        ]);
        let raw = serde_json::json!({
            "model_type": "deepseek_v41",
            "quantization": null,
            "quantization_config": null,
            "omlx_oqh": {"version": 2, "tensors": {projection: {"code": "t6"}}},
        });
        let fixture = oqh_fixture(extra, raw.clone());
        assert!(crate::load_policy::Checkpoint::probe(&fixture.0).deepseek41);
        let budget = 256 << 30;
        assert_eq!(crate::quant_convert::estimated_resident_bytes(
            &fixture.0, &raw, &|_| true, crate::quant_convert::Target::Auto, budget,
        ).unwrap(), None);
        // The sparse fixture has no full model weights. Stop after the pinned
        // manifest passes inspection and before the runtime loads those weights.
        let reached_load = std::cell::Cell::new(false);
        let _ = crate::text::TextModel::load_deepseek41_with_hooks(
            &fixture.0, 1, None, false, None,
            || {
                reached_load.set(true);
                Err(std::io::Error::other("stop before loading the sparse fixture"))
            },
            || unreachable!("the hook stops before fingerprinting"),
        );
        assert!(reached_load.get());
        let manifest = DeepSeek41Manifest::inspect(&fixture.0, false).unwrap();
        let baseline = DeepSeek41Manifest::inspect(&oqh_fixture(Vec::new(), serde_json::json!({})).0, false).unwrap();
        let trellis = "layers.2.attn.wq_b";
        assert!(matches!(manifest.oqh(), Some(OqhConfig::V2 { tensors })
            if tensors.get(trellis) == Some(&crate::quant_config::TrellisCode::T6)));
        assert_eq!(manifest.tensors()[&format!("{trellis}.tq_words")].name, format!("{projection}.tq_words"));
        assert!(manifest.quantization(trellis).is_none());
        assert_eq!(manifest.quantization("layers.2.attn.compressor.wkv"), Some(QuantSpec::affine(64, 8)));
        let trellis_bytes = 4 * (128 * 240 + 128 + 5 * 8 + 4);
        let affine_bytes = 128 * 1280 * 4 + 2 * 128 * 80 * 2;
        assert_eq!(manifest.resident_bytes(false) - baseline.resident_bytes(false), trellis_bytes + affine_bytes);
        assert_eq!(manifest.engram_format(), baseline.engram_format());
        assert!(crate::load_policy::plan_deepseek41_wired(&manifest, [budget, budget, 1, budget], 1, true).is_ok());
        let lane = |manifest| crate::load_policy::deepseek41_lane_memory_for_manifest(manifest, false, 1);
        let actual = lane(&manifest);
        let baseline = lane(&baseline);
        assert_eq!((actual.base, actual.per_token), (baseline.base, baseline.per_token));
    }

    #[test]
    fn deepseek41_trellis_rejects_conflicting_projection_overrides() {
        let p = "language_model.layers.2.attn.indexer.wq_b";
        let layout = serde_json::json!({"version": 2, "tensors": {p: {"code": "t6"}}});
        for (table, prefix) in [
            ("quantization", p),
            ("quantization", "layers.2.attn.indexer.wq_b"),
            ("quantization_config", "language_model.layers.2.attn.indexer"),
            ("quantization_config", "layers.2.attn"),
        ] {
            for entry in [serde_json::json!({"bits": 6, "group_size": 64}), serde_json::json!(false)] {
                let raw = serde_json::json!({table: {prefix: entry}});
                assert!(rotated_banks(&layout, &raw).unwrap_err().contains("two quantization entries"));
            }
        }
        let other = serde_json::json!({"quantization": {"bits": 8, "group_size": 64,
            "layers.2.attn.compressor.wkv": {"bits": 8, "group_size": 64}}});
        assert!(rotated_banks(&layout, &other).is_ok());
    }

    #[test]
    fn oqh_rotated_experts_load_with_masks_and_layouts() {
        let l2 = "language_model.layers.2.ffn.experts";
        let mtp = "language_model.mtp.0.ffn.experts";
        let mut extra = Vec::new();
        extra.extend(rotated(&format!("{l2}.w1"), 4, 256, 4, 64, "BF16"));
        extra.extend(rotated(&format!("{l2}.w3"), 4, 256, 4, 64, "BF16"));
        extra.extend(rotated(&format!("{l2}.w2"), 4, 128, 5, 128, "F16"));
        extra.extend(rotated(&format!("{mtp}.w1"), 4, 256, 3, 32, "BF16"));
        let tensors = serde_json::json!({
            format!("{l2}.w1"): spec(4, 256, 64), format!("{l2}.w3"): spec(4, 256, 64),
            format!("{l2}.w2"): spec(5, 128, 128), format!("{mtp}.w1"): spec(3, 256, 32)});
        let fixture = oqh_fixture(extra.clone(), serde_json::json!({"omlx_oqh": {"version": 1, "tensors": tensors}}));
        let trunk = DeepSeek41Manifest::inspect(&fixture.0, false).unwrap();
        let prefixes = |m: &DeepSeek41Manifest| m.oqh_masks().iter().map(|mask| mask.prefix.clone()).collect::<Vec<_>>();
        assert_eq!(prefixes(&trunk), ["layers.2.ffn.experts.w1", "layers.2.ffn.experts.w2", "layers.2.ffn.experts.w3"]);
        assert!(matches!(trunk.oqh(), Some(OqhConfig::V1 { tensors })
            if tensors.contains_key("mtp.0.ffn.experts.w1")));
        assert_eq!(trunk.quantization("layers.2.ffn.experts.w1"), Some(QuantSpec::affine(64, 4)));
        assert_eq!(trunk.quantization("layers.2.ffn.experts.w2"), Some(QuantSpec::affine(128, 5)));
        let scales = &trunk.tensors()["layers.2.ffn.experts.w1.scales"];
        assert_eq!(scales.name, format!("{l2}.w1.oqh_scales"));
        assert!(trunk.tensors().keys().all(|key| !key.contains("oqh_")));
        let w1 = &trunk.oqh_masks()[0];
        assert_eq!((w1.block, w1.cols), (256, 256));
        for column in 0..256 {
            assert_eq!(w1.words[column / 32] >> (column % 32) & 1 == 1, column % 7 == 0, "column {column}");
        }
        // The signs neither load nor count toward resident bytes.
        let payload: u64 = trunk.tensors().values().map(DeepSeek41Tensor::bytes).sum();
        assert_eq!(trunk.resident_bytes(false), payload);
        assert!(trunk.tensors().values().all(|tensor| !tensor.name.ends_with(".oqh_signs")));
        let mut with_draft = DeepSeek41Manifest::inspect(&fixture.0, true).unwrap();
        assert_eq!(prefixes(&with_draft).len(), 4);
        assert_eq!(with_draft.quantization("mtp.0.ffn.experts.w1"), Some(QuantSpec::affine(32, 3)));
        let base = [3u8; 32];
        let config = with_draft.oqh().unwrap().clone();
        let full = oqh::fingerprint(base, &config, with_draft.oqh_masks());
        with_draft.drop_mtp();
        assert_eq!(prefixes(&with_draft), prefixes(&trunk));
        let dropped = oqh::fingerprint(base, &config, with_draft.oqh_masks());
        assert_eq!(dropped, oqh::fingerprint(base, trunk.oqh().unwrap(), trunk.oqh_masks()));
        assert_ne!(full, dropped);
        assert_ne!(dropped, base);
        let mut flipped = trunk.oqh_masks().to_vec();
        flipped[0].words[0] ^= 1;
        assert_ne!(oqh::fingerprint(base, &config, &flipped), dropped);
    }

    #[test]
    fn oqh_refuses_shared_experts_row_scales_and_mismatched_layouts() {
        let l2 = "language_model.layers.2.ffn.experts";
        let good = rotated(&format!("{l2}.w1"), 4, 256, 4, 64, "BF16");
        let config = |tensors: serde_json::Value| serde_json::json!({"omlx_oqh": {"version": 1, "tensors": tensors}});
        let cases = [
            ("shared experts", good.clone(), config(serde_json::json!({
                "language_model.layers.2.ffn.shared_experts.w1": spec(4, 256, 64)}))),
            ("row scales", good.clone(), config(serde_json::json!({
                format!("{l2}.w1"): {"bits": 4, "block": 256}}))),
            ("bits differ from the packing", good.clone(), config(serde_json::json!({
                format!("{l2}.w1"): spec(8, 256, 32)}))),
            ("conflicting quantization entry", good.clone(), serde_json::json!({
                "quantization": {format!("{l2}.w1"): {"bits": 4, "group_size": 32}},
                "omlx_oqh": {"version": 1, "tensors": {format!("{l2}.w1"): spec(4, 256, 64)}}})),
            ("signs without a config", good.clone(), serde_json::json!({})),
            ("missing signs", good[..3].to_vec(), config(serde_json::json!({format!("{l2}.w1"): spec(4, 256, 64)}))),
            ("per-row scale tensor", {
                let mut tensors = good.clone();
                tensors.push((format!("{l2}.w3.rscale"), "BF16", vec![2, 4], None));
                tensors
            }, config(serde_json::json!({format!("{l2}.w1"): spec(4, 256, 64)}))),
        ];
        for (label, extra, raw) in cases {
            let fixture = oqh_fixture(extra, raw);
            assert!(DeepSeek41Manifest::inspect(&fixture.0, false).is_err(), "{label}");
        }
        // An entry for the module above a rotated projection also conflicts, under either name.
        for (table, module) in [("quantization", "language_model.layers.2.ffn.experts"),
                                ("quantization", "layers.2.ffn"),
                                ("quantization_config", "language_model.layers.2")] {
            let raw = serde_json::json!({
                table: {module: {"bits": 4, "group_size": 32}},
                "omlx_oqh": {"version": 1, "tensors": {format!("{l2}.w1"): spec(4, 256, 64)}}});
            let fixture = oqh_fixture(good.clone(), raw);
            assert!(DeepSeek41Manifest::inspect(&fixture.0, false).unwrap_err().contains("two quantization entries"),
                    "{table} {module}");
        }
        let raw = serde_json::json!({
            "quantization": {"language_model.layers.2.ffn.experts": {"bits": 4, "group_size": 64}},
            "omlx_oqh": {"version": 1, "tensors": {format!("{l2}.w1"): spec(4, 256, 64)}}});
        assert!(DeepSeek41Manifest::inspect(&oqh_fixture(good.clone(), raw).0, false).is_ok());
    }

    #[test]
    fn unrotated_routed_affine_experts_use_groups_of_64() {
        let name = "layers.2.ffn.experts.w1";
        for bits in [2, 4, 8] {
            let tensors = vec![
                (format!("{name}.weight"), "U32", vec![2, 4, 8 * bits], None),
                (format!("{name}.scales"), "BF16", vec![2, 4, 4], None),
                (format!("{name}.biases"), "BF16", vec![2, 4, 4], None),
            ];
            let config = serde_json::json!({"quantization": {"group_size": 32}});
            let fixture = oqh_fixture(tensors, config);
            let manifest = DeepSeek41Manifest::inspect(&fixture.0, false).unwrap();
            assert_eq!(manifest.quantization(name), Some(QuantSpec::affine(64, bits as i32)));
            assert!(manifest.oqh().is_none() && manifest.oqh_masks().is_empty());
        }
    }

    #[test]
    fn bf16_woa_requires_a_matrix_with_group_aligned_columns() {
        let name = "layers.0.attn.wo_a.weight";
        let cases = [
            (vec![64], "invalid attention output weight"),
            (vec![1, 4, 64], "invalid attention output weight"),
            (vec![4, 63], "invalid BF16 attention output weight"),
        ];
        for (shape, error) in cases {
            let fixture = oqh_fixture(
                vec![(name.into(), "BF16", shape, None)],
                serde_json::json!({}),
            );
            let actual = DeepSeek41Manifest::inspect(&fixture.0, false).unwrap_err();
            assert_eq!(actual, format!("{error} {name}"));
        }
    }

    #[test]
    fn unrotated_dense_affine_requires_supported_bits_and_matching_bf16_biases() {
        let packed = |projection: &str, bits: usize, dtype: &'static str| -> Vec<FixtureTensor> {
            vec![
                (format!("{projection}.weight"), "U32", vec![4, 4 * bits], None),
                (format!("{projection}.scales"), dtype, vec![4, 2], None),
                (format!("{projection}.biases"), dtype, vec![4, 2], None),
            ]
        };
        let projections = ["wq_a", "wq_b", "wkv", "wo_b", "compressor.wkv", "wo_a"];
        let valid = projections.map(|name| format!("layers.0.attn.{name}"));
        let bits = [2, 3, 4, 5, 6, 8];
        let tensors = valid.iter().zip(bits)
            .flat_map(|(name, bits)| packed(name, bits, "BF16"))
            .collect();
        let fixture = oqh_fixture(tensors, serde_json::json!({}));
        let manifest = DeepSeek41Manifest::inspect(&fixture.0, false).unwrap();
        assert!(manifest.oqh().is_none());
        for (name, bits) in valid.iter().zip(bits) {
            assert_eq!(manifest.quantization(name), Some(QuantSpec::affine(64, bits as i32)), "{name}");
        }
        assert_eq!(manifest.woa8_candidate_bytes(), manifest.resident_bytes(false));

        let projection = "layers.0.attn.wkv";
        let bf16 = packed(projection, 8, "BF16");
        let mut wrong_shape = bf16.clone();
        wrong_shape[2].2 = vec![4, 1];
        let mut wrong_dtype = bf16.clone();
        wrong_dtype[2].1 = "F16";
        for (tensors, error) in [
            (packed(projection, 8, "F16"), "invalid MLX row-group layout"),
            (packed(projection, 7, "BF16"), "invalid MLX row-group layout"),
            (bf16[..2].to_vec(), "expected layers.0.attn.wkv.biases"),
            (wrong_shape, "expected layers.0.attn.wkv.biases"),
            (wrong_dtype, "expected layers.0.attn.wkv.biases"),
        ] {
            let fixture = oqh_fixture(tensors, serde_json::json!({}));
            let actual = DeepSeek41Manifest::inspect(&fixture.0, false).unwrap_err();
            assert!(actual.contains(error), "{actual}");
        }
    }

    #[test]
    fn woa8_preserves_bf16_subnormals_and_signed_zero() {
        let source: Vec<_> = [0x0001u16, 0x8040, 0x0000, 0x8000]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .cycle()
            .take(64)
            .collect();
        let (codes, scales) = encode_woa8(&source, 32).unwrap();
        assert_eq!(scales, [0]);
        assert_eq!(&codes[..4], &[8, 184, 0, 128]);
    }

    #[test]
    fn deepseek41_config_merges_top_level_bos_token_id() {
        let top_level = serde_json::json!({
            "bos_token_id": 7,
            "text_config": {
                "engram_vocab_size": 128,
                "engram_compressed_vocab_size": 32,
                "engram_num_embeddings": [16, 16],
                "engram_layer_ids": [0, 1],
                "engram_head_dim": 256,
                "engram_n_heads": 8,
                "engram_max_ngram_size": 4,
                "engram_pad_token_id": 2,
                "vocab_size": 256,
                "index_n_heads": 4,
                "rope_scaling": {
                    "rope_type": "yarn",
                    "factor": 4.0,
                    "original_max_position_embeddings": 64
                },
                "compress_ratios": [0, 2, 1, 1],
                "max_position_embeddings": 2048,
                "num_hidden_layers": 4
            }
        });
        let parsed = DeepSeek41Config::parse(&serde_json::to_vec(&top_level).unwrap()).unwrap();
        assert_eq!(parsed.bos_token_id, Some(7));

        let mut nested = top_level.clone();
        nested["text_config"]["bos_token_id"] = serde_json::json!(3);
        let parsed_nested = DeepSeek41Config::parse(&serde_json::to_vec(&nested).unwrap()).unwrap();
        assert_eq!(parsed_nested.bos_token_id, Some(3));
    }
}
