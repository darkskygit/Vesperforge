//! `--recipe oqe`: calibrated 2/3-bit routed experts for DeepSeek-V4.1.
//!
//! The lossless repack in the staging directory is the teacher. Calibration windows run
//! through it one layer at a time (`native/deepseek41_calib.hpp`), so only one layer's
//! weights are resident. The repack itself streams: the Engram tables and the embedding
//! come first, then the lossless shards of each layer when the layer needs them, and a
//! shard whose last layer is done goes (its non-layer tensors move to a `rest-` file
//! first). The window states advance one window at a time, so only one layer's states
//! stay on disk:
//!
//! 1. The routed inputs of the training windows add up into FP32 Gram matrices, one group
//!    of experts at a time, and GPTQ turns each group into 2-bit and 3-bit gate and up
//!    projections and a 3-bit down projection.
//! 2. Every window advances by the layer. On the evaluation windows (the last ones) the MoE
//!    output error of the 2-bit gate and up candidate minus that of the 3-bit one is the
//!    layer's gain `delta`.
//! 3. The layer's files are written and committed: `model-layer-LL-base.safetensors`
//!    (every other tensor of the layer and the 3-bit down projection), `-gu2` (2-bit gate and
//!    up) and `-gu3` (3-bit gate and up). Only the layers with the K largest gains keep a
//!    3-bit file. The journal is durable before an evicted 3-bit file is unlinked.
//!
//! After the last layer the index points the K kept layers at their 3-bit files and the rest
//! at their 2-bit files, the lossless layer shards and the unused 2-bit files go, and
//! `--verify` scores the student on the evaluation windows against the teacher's top 128
//! log probabilities. A rerun continues from the first layer the journal does not hold and
//! writes the same bytes.
//!
//! `--recipe oqh` runs the same steps on rotated experts: the inputs of every routed
//! projection turn by `R = D H` per block (`D` fixed signs, `H` the normalized Sylvester
//! Hadamard matrix, blocks of 256, 128 or 64 columns), GPTQ quantizes `W R` against
//! `R^T H R`, and each projection stores its groups as `.oqh_scales` and `.oqh_biases` with
//! its signs `.oqh_signs` (`"omlx_oqh"`). The signs come from SHA-256 of the layer and the
//! role (gate and up share theirs), so a rerun writes the same bytes.

use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::{CString, c_char, c_int, c_void},
    fs::{self, File},
    io::Write,
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use super::{
    Point, Recipe, Repack, deepseek41,
    journal::{self, Journal, OutputFile},
    source, writer,
    writer::{SafeTensorsWriter, TensorSpec},
};
use crate::{
    moss_lora::{Sha256, hex_sha256, sha256_bytes},
    text::{DeepSeekLayerHost, native_call},
};

/// Rows of one prefill chunk. A window is a whole number of chunks.
const CHUNK_ROWS: usize = 256;
/// The longest calibration window.
const MAX_WINDOW: usize = 4096;
/// Experts per GPTQ solve. The CPU factors the next batch while the GPU sweeps this one.
const GPTQ_BATCH: c_int = 8;
/// Bytes of one teacher row: 128 ids, 128 log probabilities, tail probability and tail p log p.
pub(crate) const TOP_RECORD_BYTES: usize = 1032;
const JOURNAL: &str = "calib.json";

unsafe extern "C" {
    fn vf_dsv41_calib_begin(
        model: *mut c_void, tokens: *const i32, count: usize, chunk_rows: c_int, path: *const c_char,
        error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_dsv41_calib_gram_new(
        model: *mut c_void, first: c_int, count: c_int, output: *mut *mut c_void, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_dsv41_calib_gram_free(group: *mut c_void);
    fn vf_dsv41_calib_gram_add(
        model: *mut c_void, layer: c_int, path: *const c_char, group: *mut c_void, error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_dsv41_calib_quant_new() -> *mut c_void;
    fn vf_dsv41_calib_quant_free(quant: *mut c_void);
    fn vf_dsv41_calib_quant_set_oqh(
        model: *mut c_void, layer: c_int, quant: *mut c_void, gu_block: c_int, gu_words: *const u32, gu_count: usize,
        down_block: c_int, down_words: *const u32, down_count: usize, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_dsv41_calib_solve(
        model: *mut c_void, layer: c_int, group: *mut c_void, quant: *mut c_void, batch: c_int, error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_dsv41_calib_quant_finish(
        quant: *mut c_void, count: *mut usize, paths: *mut i64, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_dsv41_calib_quant_tensor(
        quant: *mut c_void, index: usize, name: *mut c_char, name_capacity: usize, dtype: *mut i32, shape: *mut i32,
        data: *mut *const u8, bytes: *mut usize, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_dsv41_calib_advance(
        model: *mut c_void, layer: c_int, input: *const c_char, output: *const c_char, quant: *const c_void,
        sums: *mut f64, top: *const c_char, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_dsv41_calib_score(
        model: *mut c_void, path: *const c_char, teacher: *const u8, bytes: usize, out: *mut f64,
        error: *mut c_char, capacity: usize,
    ) -> i32;
}

fn call(f: impl FnOnce(*mut c_char, usize) -> i32) -> Result<(), String> {
    native_call(f).map_err(|err| err.to_string())
}

fn c_path(path: &Path) -> Result<CString, String> {
    CString::new(path.as_os_str().as_bytes()).map_err(|_| format!("{} holds a NUL byte", path.display()))
}

struct Gram(*mut c_void);

impl Drop for Gram {
    fn drop(&mut self) {
        unsafe { vf_dsv41_calib_gram_free(self.0) }
    }
}

/// The GPTQ codes of one layer, in native memory.
struct LayerCodes(*mut c_void);

impl Drop for LayerCodes {
    fn drop(&mut self) {
        unsafe { vf_dsv41_calib_quant_free(self.0) }
    }
}

struct CodeTensor<'a> {
    /// `<variant>/<projection>.<part>`.
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    data: &'a [u8],
}

impl LayerCodes {
    fn tensors(&self, count: usize) -> Result<Vec<CodeTensor<'_>>, String> {
        let mut out = Vec::with_capacity(count);
        for index in 0..count {
            let mut name = [0 as c_char; 128];
            let mut dtype = 0i32;
            let mut shape = [0i32; 3];
            let mut data = std::ptr::null();
            let mut bytes = 0usize;
            call(|err, cap| unsafe {
                vf_dsv41_calib_quant_tensor(self.0, index, name.as_mut_ptr(), name.len(), &mut dtype,
                                            shape.as_mut_ptr(), &mut data, &mut bytes, err, cap)
            })?;
            let name = unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned();
            out.push(CodeTensor {
                name,
                dtype: if dtype == 0 { "U32" } else { "BF16" },
                shape: shape.iter().map(|&d| d as usize).collect(),
                // SAFETY: the native layer keeps the evaluated tensor until it is freed.
                data: unsafe { std::slice::from_raw_parts(data, bytes) },
            });
        }
        Ok(out)
    }
}

/// Layers that keep 3-bit gate and up projections for `bpw` bits per routed expert weight.
/// Down projections take 3 bits, gate and up 2 or 3, and each group of 64 weights adds a
/// BF16 scale and bias (0.5 bits), so `bpw = (2 (2 + K / L) + 3) / 3 + 0.5`.
pub(crate) fn kept_layers(bpw: f64, layers: usize) -> usize {
    let fraction = (3.0 * bpw - 8.5) / 2.0;
    (fraction * layers as f64).round().clamp(0.0, layers as f64) as usize
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct LayerDone {
    /// MoE output MSE of the 2-bit gate and up candidate minus that of the 3-bit one.
    delta: f64,
    mse_gu2: f64,
    mse_gu3: f64,
    /// Experts by solver path (GPTQ, damped, round to nearest), gate/up then down.
    paths: [i64; 6],
    /// Written files by name.
    files: BTreeMap<String, OutputFile>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Stage {
    #[default]
    Calibrating,
    /// Every layer and every rest shard is written in `oqe/layers/`.
    Staged,
    /// The new files are in the output and the index points at them. The lossless layers
    /// are all still there, so other settings can calibrate again.
    Indexed,
    /// The report is written and the deletes of lossless layer shards and unused 2-bit
    /// files have begun. From here the run can only finish.
    Cleaning,
    /// The lossless layer shards and the unused 2-bit files are gone.
    Cleaned,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct CalibState {
    version: u32,
    /// Identity of the settings and the calibration tokens.
    plan: String,
    /// The settings in the plan that a rerun checks without reading the corpus.
    #[serde(default)]
    recipe: String,
    #[serde(default)]
    bpw: f64,
    #[serde(default)]
    calib_tokens: u64,
    windows: usize,
    window_tokens: usize,
    eval_windows: usize,
    /// The window files before layer 0 exist.
    began: bool,
    /// Routed experts, hidden width and expert width, from the first run: a resumed
    /// in-place run no longer has the source shards that tell them.
    #[serde(default)]
    experts: Option<(usize, usize, usize)>,
    /// The layer every window state has reached.
    #[serde(default)]
    advanced: usize,
    layers: BTreeMap<usize, LayerDone>,
    /// Layers that hold a 3-bit gate and up file, best first.
    kept: Vec<usize>,
    /// Shards written from the non-layer tensors of mixed lossless shards.
    rest: BTreeMap<String, OutputFile>,
    stage: Stage,
}

struct CalibJournal {
    path: PathBuf,
    state: CalibState,
}

impl CalibJournal {
    fn save(&self) -> Result<(), String> {
        let bytes = serde_json::to_vec_pretty(&self.state).map_err(|err| err.to_string())?;
        writer::write_atomic(&self.path, &bytes).map_err(|err| format!("{}: {err}", self.path.display()))
    }
}

/// Settings of an `oqe` run.
pub(crate) struct Settings<'a> {
    /// [`Recipe::Oqe`] or [`Recipe::Oqh`].
    pub recipe: Recipe,
    pub calib: &'a Path,
    pub tokens: u64,
    pub bpw: f64,
    pub verify: bool,
}

/// Token ids of the corpus: the `"text"` of each JSON line of a `.jsonl` file, or the whole
/// file as plain text, without special tokens, up to `limit`.
fn corpus_tokens(tokenizer: &Path, corpus: &Path, limit: usize) -> Result<Vec<u32>, String> {
    let tokenizer = tokenizers::Tokenizer::from_file(tokenizer).map_err(|err| format!("{}: {err}", tokenizer.display()))?;
    let raw = fs::read_to_string(corpus).map_err(|err| format!("{}: {err}", corpus.display()))?;
    let encode = |text: &str| -> Result<Vec<u32>, String> {
        Ok(tokenizer.encode(text, false).map_err(|err| format!("{}: {err}", corpus.display()))?.get_ids().to_vec())
    };
    let mut tokens = Vec::new();
    if corpus.extension().is_some_and(|ext| ext == "jsonl") {
        for (number, line) in raw.lines().enumerate() {
            if tokens.len() >= limit {
                break;
            }
            if line.trim().is_empty() {
                continue;
            }
            let value: serde_json::Value = serde_json::from_str(line)
                .map_err(|err| format!("{}:{}: {err}", corpus.display(), number + 1))?;
            let text = value["text"]
                .as_str()
                .ok_or_else(|| format!("{}:{}: no \"text\" string", corpus.display(), number + 1))?;
            tokens.extend(encode(text)?);
        }
    } else {
        tokens = encode(&raw)?;
    }
    tokens.truncate(limit);
    Ok(tokens)
}

/// Window length and count for `tokens` calibration tokens: at least two windows, the
/// longest whole number of chunks up to 4096, and the tokens after the last window dropped.
fn windows_for(tokens: usize) -> Result<(usize, usize), String> {
    let window = (tokens / 2 / CHUNK_ROWS * CHUNK_ROWS).min(MAX_WINDOW);
    if window == 0 {
        return Err(format!(
            "the calibration corpus gives {tokens} tokens and needs at least {} for two windows",
            2 * CHUNK_ROWS
        ));
    }
    Ok((window, tokens / window))
}

fn layer_file(layer: usize, variant: &str) -> String {
    format!("model-layer-{layer:02}-{variant}.safetensors")
}

fn state_dir(dir: &Path, layer: usize) -> PathBuf {
    dir.join("state").join(format!("L{layer:02}"))
}

fn window_path(dir: &Path, window: usize) -> PathBuf {
    dir.join(format!("w{window:05}.bin"))
}

fn output_file(name: &str, written: &writer::Written) -> OutputFile {
    OutputFile {
        path: name.to_owned(),
        size: written.size,
        sha256: hex_sha256(&written.sha256),
        payload: Some((written.payload_start, hex_sha256(&written.payload_sha256))),
    }
}

fn read_range(file: &File, start: u64, len: usize) -> Result<Vec<u8>, String> {
    let mut bytes = vec![0u8; len];
    crate::weight_digest::read_exact_aligned_at(file, start, &mut bytes).map_err(|err| err.to_string())?;
    Ok(bytes)
}

/// Copy `tensors` (name, dtype, shape, file, byte range) into a new SafeTensors file.
fn copy_tensors(path: &Path, tensors: &[(String, &'static str, Vec<usize>, PathBuf, u64, u64)]) -> Result<writer::Written, String> {
    let specs = tensors
        .iter()
        .map(|(name, dtype, shape, _, start, end)| TensorSpec { name: name.clone(), dtype, shape: shape.clone(), bytes: end - start })
        .collect();
    let io = |err: std::io::Error| format!("{}: {err}", path.display());
    let mut out = SafeTensorsWriter::create(path, specs).map_err(io)?;
    let mut files: BTreeMap<&Path, File> = BTreeMap::new();
    for (_, _, _, source, start, end) in tensors {
        if !files.contains_key(source.as_path()) {
            files.insert(source, File::open(source).map_err(|err| format!("{}: {err}", source.display()))?);
        }
        let file = &files[source.as_path()];
        out.next_tensor().map_err(io)?;
        let mut offset = *start;
        while offset < *end {
            let take = (end - offset).min(64 << 20);
            out.write(&read_range(file, offset, take as usize)?).map_err(io)?;
            offset += take;
        }
    }
    out.finish().map_err(io)
}

/// The rotation block of `cols` input columns: the largest of 256, 128 and 64 that divides it.
pub(crate) fn oqh_block(cols: usize) -> Result<usize, String> {
    [256, 128, 64]
        .into_iter()
        .find(|block| cols % block == 0)
        .ok_or_else(|| format!("a rotated projection needs a multiple of 64 input columns, not {cols}"))
}

/// The sign words of `role` (`gate_up` or `down`) in `layer`: bit `c` set means column `c`
/// takes -1. SHA-256 of the layer, the role and a counter gives 8 words per block of output.
pub(crate) fn sign_words(layer: usize, role: &str, cols: usize) -> Vec<u32> {
    let mut words = Vec::with_capacity(cols / 32);
    let mut counter = 0u64;
    while words.len() < cols / 32 {
        let mut hasher = Sha256::new();
        hasher.update(b"vesperforge/oqh-signs/v1\0");
        hasher.update(&(layer as u32).to_le_bytes());
        hasher.update(role.as_bytes());
        hasher.update(&[0u8]);
        hasher.update(&counter.to_le_bytes());
        for chunk in hasher.finalize().chunks_exact(4) {
            words.push(u32::from_le_bytes(chunk.try_into().expect("four bytes")));
        }
        counter += 1;
    }
    words.truncate(cols / 32);
    words
}

/// The signs of one rotated input as the `[cols / block, block]` BF16 tensor of +1 and -1.
fn sign_tensor(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 64);
    for column in 0..words.len() * 32 {
        let minus = (words[column / 32] >> (column % 32)) & 1 == 1;
        bytes.extend_from_slice(&(if minus { 0xbf80u16 } else { 0x3f80 }).to_le_bytes());
    }
    bytes
}

/// The rotation of one layer: blocks and sign words of gate and up (hidden columns) and of
/// down (intermediate columns).
struct LayerSigns {
    gu_block: usize,
    gu: Vec<u32>,
    down_block: usize,
    down: Vec<u32>,
}

impl LayerSigns {
    fn new(layer: usize, hidden: usize, inter: usize) -> Result<Self, String> {
        Ok(Self {
            gu_block: oqh_block(hidden)?,
            gu: sign_words(layer, "gate_up", hidden),
            down_block: oqh_block(inter)?,
            down: sign_words(layer, "down", inter),
        })
    }

    /// Block and signs of the projection `w1`, `w3` or `w2`.
    fn of(&self, projection: &str) -> (usize, &[u32]) {
        if projection == "w2" { (self.down_block, &self.down) } else { (self.gu_block, &self.gu) }
    }
}

fn write_codes(path: &Path, prefix: &str, codes: &[CodeTensor<'_>], variant: &str,
               extra: Vec<(String, &'static str, Vec<usize>, PathBuf, u64, u64)>,
               signs: Option<&LayerSigns>) -> Result<writer::Written, String> {
    // The layer's own tensors first, then the codes, each set in name order, then the signs
    // of rotated projections. A rotated projection names its groups `.oqh_scales` and
    // `.oqh_biases`.
    let chosen: Vec<&CodeTensor<'_>> = codes.iter().filter(|code| code.name.starts_with(&format!("{variant}/"))).collect();
    let mut specs: Vec<TensorSpec> = extra
        .iter()
        .map(|(name, dtype, shape, _, start, end)| TensorSpec { name: name.clone(), dtype, shape: shape.clone(), bytes: end - start })
        .collect();
    let mut rotated = BTreeMap::new();
    for code in &chosen {
        let local = &code.name[variant.len() + 1..];
        let (projection, part) = local.split_once('.').ok_or_else(|| format!("unnamed layer code {}", code.name))?;
        let part = match (signs, part) {
            (Some(signs), "scales" | "biases") => {
                rotated.insert(projection.to_owned(), signs.of(projection));
                format!("oqh_{part}")
            }
            _ => part.to_owned(),
        };
        let name = format!("{prefix}.{projection}.{part}");
        specs.push(TensorSpec { name, dtype: code.dtype, shape: code.shape.clone(), bytes: code.data.len() as u64 });
    }
    let sign_bytes: Vec<(String, Vec<u8>)> = rotated
        .iter()
        .map(|(projection, (_, words))| (projection.clone(), sign_tensor(words)))
        .collect();
    for ((projection, bytes), (block, words)) in sign_bytes.iter().zip(rotated.values()) {
        specs.push(TensorSpec {
            name: format!("{prefix}.{projection}.oqh_signs"),
            dtype: "BF16",
            shape: vec![words.len() * 32 / block, *block],
            bytes: bytes.len() as u64,
        });
    }
    let io = |err: std::io::Error| format!("{}: {err}", path.display());
    let mut out = SafeTensorsWriter::create(path, specs).map_err(io)?;
    let mut files: BTreeMap<PathBuf, File> = BTreeMap::new();
    for (_, _, _, source, start, end) in &extra {
        if !files.contains_key(source) {
            files.insert(source.clone(), File::open(source).map_err(|err| format!("{}: {err}", source.display()))?);
        }
        out.next_tensor().map_err(io)?;
        out.write(&read_range(&files[source], *start, (end - start) as usize)?).map_err(io)?;
    }
    for code in &chosen {
        out.next_tensor().map_err(io)?;
        out.write(code.data).map_err(io)?;
    }
    for (_, bytes) in &sign_bytes {
        out.next_tensor().map_err(io)?;
        out.write(bytes).map_err(io)?;
    }
    out.finish().map_err(io)
}

/// Rank committed layers by gain, ties to the lower layer, and keep the first `k`.
fn rank(layers: &BTreeMap<usize, LayerDone>, k: usize) -> Vec<usize> {
    let mut order: Vec<(usize, f64)> = layers.iter().map(|(&layer, done)| (layer, done.delta)).collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    order.into_iter().take(k).map(|(layer, _)| layer).collect()
}

fn remove_if_present(path: &Path) -> Result<(), String> {
    match fs::remove_file(path) {
        Err(err) if err.kind() != std::io::ErrorKind::NotFound => Err(format!("{}: {err}", path.display())),
        _ => Ok(()),
    }
}

fn read_state(path: &Path) -> Result<Option<CalibState>, String> {
    match fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map(Some).map_err(|err| format!("{}: {err}", path.display())),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(format!("{}: {err}", path.display())),
    }
}

/// The calibration of `work` once it has begun to delete lossless layers. Such a run only
/// finishes, with the settings it began with, and no longer reads the corpus.
fn finishing(work: &Path, settings: &Settings<'_>) -> Result<Option<CalibState>, String> {
    let Some(state) = read_state(&work.join("oqe").join(JOURNAL))? else {
        return Ok(None);
    };
    if state.stage < Stage::Cleaning {
        return Ok(None);
    }
    if state.recipe != settings.recipe.as_str() || state.bpw != settings.bpw || state.calib_tokens != settings.tokens {
        return Err(format!(
            "{} holds a calibration with --recipe {} --bpw {} and --calib-tokens {} that already deletes the lossless \
             layers. Rerun with those settings, or pass --fresh to start over from the source.",
            work.display(),
            state.recipe,
            state.bpw,
            state.calib_tokens
        ));
    }
    if settings.verify && !work.join("out").join("quantize_report.json").exists() {
        return Err(format!(
            "{} holds a calibration that began without --verify and already deletes the lossless layers, so the \
             teacher is gone. Rerun without --verify, or pass --fresh to start over from the source.",
            work.display()
        ));
    }
    Ok(Some(state))
}

/// Check the corpus before the run changes anything: the checkpoint's tokenizer goes to
/// `out`, and the corpus must give at least two windows. A calibration that already
/// deletes lossless layers skips the check.
pub(crate) fn preflight(source: &source::ShardSource, work: &Path, out: &Path, settings: &Settings<'_>) -> Result<(), String> {
    if finishing(work, settings)?.is_some() {
        return Ok(());
    }
    if !source.extra_files().iter().any(|name| name == "tokenizer.json") {
        return Err(format!("--recipe {} needs the checkpoint's tokenizer.json", settings.recipe.as_str()));
    }
    source.copy_extra("tokenizer.json", &out.join("tokenizer.json"))?;
    let tokens = corpus_tokens(&out.join("tokenizer.json"), settings.calib, settings.tokens as usize)?;
    windows_for(tokens.len()).map(|_| ())
}

/// Remove a calibration that has not deleted lossless layers: its files that already
/// moved into `out`, its report and its directory.
fn discard(state: &CalibState, dir: &Path, out: &Path) -> Result<(), String> {
    let files = state.layers.values().flat_map(|done| done.files.keys()).chain(state.rest.keys());
    for name in files {
        remove_if_present(&out.join(name))?;
    }
    remove_if_present(&out.join("quantize_report.json"))?;
    match fs::remove_dir_all(dir) {
        Err(err) if err.kind() != std::io::ErrorKind::NotFound => Err(format!("{}: {err}", dir.display())),
        _ => Ok(()),
    }
}

/// Drop a calibration that has not reached its cleaning, so a lossless run can finish the
/// repack. The lossless layers it already deleted come back from the source, which an
/// in-place run no longer holds. A calibration past that point can only resume.
pub(crate) fn abandon(repack: &mut Repack<'_>, log: &mut dyn Write) -> Result<(), String> {
    let work = repack.work;
    let dir = work.join("oqe");
    let Some(state) = read_state(&dir.join(JOURNAL))? else {
        return Ok(());
    };
    if state.stage >= Stage::Cleaning {
        return Err(format!(
            "{} holds a calibrated run that already deletes the lossless layers, so it can only resume with --recipe {}",
            work.display(),
            state.recipe
        ));
    }
    repack.restore_replaced()?;
    writeln!(log, "dropping an unfinished calibration of {} layers", state.layers.len()).ok();
    discard(&state, &dir, repack.out)
}

/// Run or continue the calibrated recipe over the steps of `repack`, which it runs layer by
/// layer as the calibration needs them. On return `repack.out` holds the calibrated
/// checkpoint and the main journal lists its files.
pub(crate) fn run(settings: &Settings<'_>, repack: &mut Repack<'_>, log: &mut dyn Write) -> Result<(), String> {
    let dir = repack.work.join("oqe");
    let path = dir.join(JOURNAL);
    let mut cj = match finishing(repack.work, settings)? {
        Some(state) => CalibJournal { path, state },
        None => {
            let tokens = corpus_tokens(&repack.out.join("tokenizer.json"), settings.calib, settings.tokens as usize)?;
            return calibrate_and_index(settings, repack, log, tokens);
        }
    };
    finish(repack, &mut cj)
}

/// Calibrate, index, verify and finish a run that has not begun to delete lossless layers.
fn calibrate_and_index(settings: &Settings<'_>, repack: &mut Repack<'_>, log: &mut dyn Write, tokens: Vec<u32>) -> Result<(), String> {
    let (options, out) = (repack.options, repack.out);
    let dir = repack.work.join("oqe");
    let (window, windows) = windows_for(tokens.len())?;
    let eval = (windows / 16).max(1);
    let used = &tokens[..window * windows];
    let mut ids = Vec::with_capacity(used.len() * 4);
    for token in used {
        ids.extend_from_slice(&token.to_le_bytes());
    }
    let mut plan = serde_json::json!({
        "recipe": settings.recipe.as_str(),
        "bpw": settings.bpw,
        "window": window,
        "tokens": hex_sha256(&sha256_bytes(&ids)),
    });
    // Only a rotated plan names its signs, so an oqe plan keeps its identity.
    if settings.recipe == Recipe::Oqh {
        plan["oqh_signs"] = "vesperforge/oqh-signs/v1".into();
    }
    let plan = hex_sha256(&sha256_bytes(plan.to_string().as_bytes()));
    let path = dir.join(JOURNAL);
    let fresh = CalibState {
        version: 1,
        plan: plan.clone(),
        recipe: settings.recipe.as_str().into(),
        bpw: settings.bpw,
        calib_tokens: settings.tokens,
        windows,
        window_tokens: window,
        eval_windows: eval,
        ..CalibState::default()
    };
    let mut fresh = fresh;
    let state = match read_state(&path)? {
        Some(state) if state.plan == plan => Some(state),
        Some(state) => {
            // The checkpoint stays the same, and an in-place source may no longer tell its sizes.
            fresh.experts = state.experts;
            // The lossless layers this calibration deleted come back from the source, and
            // the new settings calibrate again.
            repack.restore_replaced()?;
            writeln!(log, "calibration settings or corpus changed, calibrating again").ok();
            discard(&state, &dir, out)?;
            None
        }
        None => None,
    };
    let staged = dir.join("layers");
    fs::create_dir_all(&staged).map_err(|err| format!("{}: {err}", staged.display()))?;
    journal::remove_parts(&staged)?;
    let mut cj = CalibJournal { path, state: state.unwrap_or(fresh) };
    cj.save()?;
    if cj.state.stage == Stage::Calibrating {
        super::copy_extras(repack.source, out)?;
        calibrate(settings, repack, &dir, used, &mut cj, log)?;
        // The steps no layer reads (vision, the draft stage) run last.
        repack.run_where(|_| true, log)?;
        stage_rest(out, repack.journal, &staged, &mut cj)?;
        cj.state.stage = Stage::Staged;
        cj.save()?;
        options.stop.check(&Point::Calibration { stage: "staged" })?;
    }
    if cj.state.stage == Stage::Staged {
        index(repack.source, out, repack.journal, &staged, &cj)?;
        cj.state.stage = Stage::Indexed;
        cj.save()?;
        options.stop.check(&Point::Calibration { stage: "indexed" })?;
    }
    // The student is scored before the cleaning.
    if settings.verify {
        let metrics = verify(out, &dir, &cj, used, log)?;
        let finite = ["kld_top128_tail_bucket", "kld_strict_upper_bound", "top1_agreement", "top5_recall"]
            .iter()
            .all(|key| metrics[*key].as_f64().is_some_and(f64::is_finite));
        if !finite {
            return Err(format!("the calibrated checkpoint scores non-finite metrics: {metrics}"));
        }
        write_report(out, settings, &cj, used.len(), metrics)?;
    }
    options.stop.check(&Point::Calibration { stage: "reported" })?;
    // The journal holds the cleaning before the first delete, so no later run can
    // calibrate again over a half deleted teacher.
    cj.state.stage = Stage::Cleaning;
    cj.save()?;
    options.stop.check(&Point::Calibration { stage: "cleaning" })?;
    finish(repack, &mut cj)
}

/// Delete the lossless layers and the unused 2-bit files, then record the end.
fn finish(repack: &mut Repack<'_>, cj: &mut CalibJournal) -> Result<(), String> {
    if cj.state.stage == Stage::Cleaning {
        clean(repack.out, repack.journal, cj, &repack.options.stop)?;
        cj.state.stage = Stage::Cleaned;
        cj.save()?;
        repack.options.stop.check(&Point::Calibration { stage: "cleaned" })?;
    }
    Ok(())
}

fn write_report(out: &Path, settings: &Settings<'_>, cj: &CalibJournal, tokens: usize, metrics: serde_json::Value) -> Result<(), String> {
    let layers: Vec<_> = cj
        .state
        .layers
        .iter()
        .map(|(layer, done)| {
            serde_json::json!({
                "layer": layer,
                "delta": done.delta,
                "mse_gu2": done.mse_gu2,
                "mse_gu3": done.mse_gu3,
                "gu3": cj.state.kept.contains(layer),
                "solver_paths": {
                    "gate_up": {"gptq": done.paths[0], "damped": done.paths[1], "rtn": done.paths[2]},
                    "down": {"gptq": done.paths[3], "damped": done.paths[4], "rtn": done.paths[5]},
                },
            })
        })
        .collect();
    let mut kept = cj.state.kept.clone();
    kept.sort_unstable();
    let report = serde_json::json!({
        "recipe": settings.recipe.as_str(),
        "bpw": settings.bpw,
        "calib_tokens": tokens,
        "window_tokens": cj.state.window_tokens,
        "windows": cj.state.windows,
        "eval_windows": cj.state.eval_windows,
        "gu3_layers": kept,
        "layers": layers,
        "metrics": metrics,
    });
    writer::write_atomic(&out.join("quantize_report.json"), &serde_json::to_vec_pretty(&report).map_err(|err| err.to_string())?)
        .map_err(|err| err.to_string())
}

/// The layers whose tensors a repack step writes.
fn step_layers(step: &deepseek41::Step) -> BTreeSet<usize> {
    step.tensors
        .iter()
        .filter_map(|tensor| tensor.spec.name.strip_prefix("language_model.layers."))
        .filter_map(|rest| rest.split('.').next()?.parse().ok())
        .collect()
}

fn writes(step: &deepseek41::Step, prefix: &str) -> bool {
    step.tensors.iter().any(|tensor| tensor.spec.name.starts_with(prefix))
}

/// Engram tables and their projections, which every layer host reads, and the embedding,
/// which the windows start from. The Engram projection shards stay until the cleaning.
fn bootstrap(step: &deepseek41::Step) -> bool {
    step.kind == deepseek41::StepKind::Engram || engram_text(step) || writes(step, "language_model.embed.")
}

fn engram_text(step: &deepseek41::Step) -> bool {
    step.kind == deepseek41::StepKind::Text && step.tensors.iter().any(|tensor| tensor.spec.name.contains(".engram."))
}

/// Whether layer `layer` reads what `step` writes: its own tensors, and for the last layer
/// the final norm and the head.
fn feeds(step: &deepseek41::Step, layer: usize, last: bool) -> bool {
    step.kind == deepseek41::StepKind::Text
        && (step_layers(step).contains(&layer)
            || (last && (writes(step, "language_model.norm.") || writes(step, "language_model.head."))))
}

/// Disk use of a calibrated run, simulated over the repack steps. Byte counts of the
/// calibrated files and window states are estimates.
pub(crate) struct StreamedDisk {
    /// Highest disk use of sources, outputs, calibrated files and window states together.
    pub peak: u64,
    pub calibrated: u64,
    pub states: u64,
    pub windows: usize,
    pub window_tokens: usize,
}

/// Simulate the calibrated run: the lossless shards of each layer arrive when the layer
/// needs them and go once it is done, the window states of one layer stay, and a source
/// shard goes (fetched or consumed) once every step that reads it is done. `baseline` is
/// the disk use before the run.
#[allow(clippy::too_many_arguments)]
pub(crate) fn streamed_disk(
    steps: &[deepseek41::Step],
    sizes: &BTreeMap<&str, u64>,
    engram: &BTreeSet<&str>,
    reused: &BTreeSet<&str>,
    baseline: u64,
    fetched: bool,
    consume: bool,
    tokens: u64,
    bpw: f64,
) -> StreamedDisk {
    let spec = |name: &str| steps.iter().flat_map(|step| &step.tensors).find(|tensor| tensor.spec.name == name);
    let hidden = spec("language_model.layers.0.ffn.gate.weight").map_or(0, |tensor| tensor.spec.shape[1]) as u64;
    let layers = steps.iter().filter_map(|step| step_layers(step).last().copied()).max().map_or(0, |last| last + 1);
    let elements = |layer: usize, projection: &str| {
        spec(&format!("language_model.layers.{layer}.ffn.experts.{projection}.scales"))
            .map_or(0, |tensor| tensor.spec.shape.iter().product::<usize>() as u64 * 32)
    };
    // Affine groups of 64 add a BF16 scale and bias: half a bit per weight.
    let bytes_at = |weights: u64, bits: f64| (weights as f64 * (bits + 0.5) / 8.0) as u64;
    let own = |layer: usize| -> u64 {
        let prefix = format!("language_model.layers.{layer}.");
        steps
            .iter()
            .flat_map(|step| &step.tensors)
            .filter(|tensor| tensor.spec.name.starts_with(&prefix) && !tensor.spec.name.contains(".ffn.experts."))
            .map(|tensor| tensor.spec.bytes)
            .sum()
    };
    let k = kept_layers(bpw, layers);
    let (window, windows) = windows_for(tokens as usize).unwrap_or((CHUNK_ROWS, 2));
    let eval = (windows / 16).max(1) as u64;
    // A window state holds about 16 bytes per hidden column of every row: the four
    // residual streams in BF16 and the attention side state.
    let per_window = window as u64 * 16 * hidden;

    let mut live = baseline;
    let mut peak = live;
    let mut started = BTreeSet::new();
    let mut left: BTreeMap<&str, usize> = BTreeMap::new();
    for step in steps {
        *left.entry(step.shard.as_str()).or_default() += 1;
    }
    let mut done = vec![false; steps.len()];
    let mut run = |pick: &dyn Fn(&deepseek41::Step) -> bool, live: &mut u64, peak: &mut u64| {
        for (index, step) in steps.iter().enumerate() {
            if done[index] || !pick(step) {
                continue;
            }
            done[index] = true;
            if fetched && !reused.contains(step.shard.as_str()) && started.insert(step.shard.as_str()) {
                *live += sizes[step.shard.as_str()];
            }
            if step.kind != deepseek41::StepKind::Engram {
                *live += step.bytes;
            }
            *peak = (*peak).max(*live);
            let count = left.get_mut(step.shard.as_str()).expect("planned shard");
            *count -= 1;
            if *count == 0
                && !engram.contains(step.shard.as_str())
                && !reused.contains(step.shard.as_str())
                && (fetched || consume)
            {
                *live -= sizes[step.shard.as_str()];
            }
        }
    };
    run(&with_vision(steps, bootstrap), &mut live, &mut peak);
    live += windows as u64 * per_window;
    peak = peak.max(live);
    let mut calibrated = 0;
    for layer in 0..layers {
        let last = layer + 1 == layers;
        run(&with_vision(steps, |step| feeds(step, layer, last)), &mut live, &mut peak);
        let gate_up = elements(layer, "w1") + elements(layer, "w3");
        let files = own(layer)
            + bytes_at(elements(layer, "w2"), 3.0)
            + if layer < k { bytes_at(gate_up, 3.0) } else { bytes_at(gate_up, 2.0) };
        calibrated += files;
        // The 2-bit files of kept layers stay until the cleaning.
        live += files + if layer < k { bytes_at(gate_up, 2.0) } else { 0 };
        // The scoring windows hold both states until the layer commits.
        peak = peak.max(live + eval * per_window);
        let keep = |step: &deepseek41::Step| {
            engram_text(step) || writes(step, "language_model.norm.") || writes(step, "language_model.head.")
        };
        for step in steps.iter().filter(|step| step.kind == deepseek41::StepKind::Text && !keep(step)) {
            if step_layers(step).last() == Some(&layer) {
                let rest: u64 = step
                    .tensors
                    .iter()
                    .filter(|tensor| !tensor.spec.name.starts_with("language_model.layers."))
                    .map(|tensor| tensor.spec.bytes)
                    .sum();
                live = live - step.bytes + rest;
            }
        }
    }
    run(&|_| true, &mut live, &mut peak);
    StreamedDisk { peak, calibrated, states: windows as u64 * per_window, windows, window_tokens: window }
}

/// `pick` and the vision steps of the source shards it reads, which are small, so a
/// fetched or in-place source shard goes as soon as its layers are done.
fn with_vision<'a>(steps: &'a [deepseek41::Step], pick: impl Fn(&deepseek41::Step) -> bool + 'a)
    -> impl Fn(&deepseek41::Step) -> bool + 'a {
    let shards: BTreeSet<&str> = steps.iter().filter(|step| pick(step)).map(|step| step.shard.as_str()).collect();
    move |step| pick(step) || (step.kind == deepseek41::StepKind::Vision && shards.contains(step.shard.as_str()))
}

/// The committed lossless shards of the main journal (not the Engram tables).
fn lossless_outputs(journal: &Journal) -> Vec<String> {
    journal
        .state
        .done
        .keys()
        .filter(|name| !name.starts_with("engram/") && name.ends_with(".safetensors"))
        .cloned()
        .collect()
}

/// Index the committed lossless shards so far, for the next layer host.
fn index_present(source: &source::ShardSource, out: &Path, journal: &Journal) -> Result<(), String> {
    super::write_index(source, out, &lossless_outputs(journal))
}

/// Delete the replaced lossless shards that a stopped run journaled but did not unlink yet.
fn remove_replaced(out: &Path, journal: &Journal) -> Result<(), String> {
    for name in &journal.state.replaced {
        remove_if_present(&out.join(name))?;
    }
    writer::sync_dir(out).map_err(|err| err.to_string())
}

/// The layers of the tensors in the shard `name` of `out`, and whether it also holds a
/// tensor that must stay to the cleaning: an Engram projection, the final norm or the head.
fn shard_layers(out: &Path, name: &str) -> Result<(BTreeSet<usize>, bool), String> {
    let path = out.join(name);
    let size = fs::metadata(&path).map_err(|err| format!("{}: {err}", path.display()))?.len();
    let header = source::parse_header(name, &super::read_header(&path)?, size)?;
    let layers = header
        .tensors
        .keys()
        .filter_map(|tensor| tensor.strip_prefix("language_model.layers."))
        .filter_map(|rest| rest.split('.').next()?.parse().ok())
        .collect();
    let keep = header.tensors.keys().any(|tensor| {
        tensor.contains(".engram.") || tensor.starts_with("language_model.norm.") || tensor.starts_with("language_model.head.")
    });
    Ok((layers, keep))
}

/// The window states of `layer` advance to `layer + 1` one window at a time: each new
/// state is durable before the old one goes, so the states of only one layer are on disk.
fn calibrate(
    settings: &Settings<'_>,
    repack: &mut Repack<'_>,
    dir: &Path,
    tokens: &[u32],
    cj: &mut CalibJournal,
    log: &mut dyn Write,
) -> Result<(), String> {
    let (options, out) = (repack.options, repack.out);
    // A stopped run may have journaled a delete it did not finish.
    remove_replaced(out, repack.journal)?;
    // The sizes come from the plan, or for a resumed in-place run whose sources are gone,
    // from the committed shards.
    let spec = |name: &str| -> Result<Option<Vec<usize>>, String> {
        if let Some(tensor) = repack.steps.iter().flat_map(|step| &step.tensors).find(|tensor| tensor.spec.name == name) {
            return Ok(Some(tensor.spec.shape.clone()));
        }
        for file in lossless_outputs(repack.journal) {
            let path = out.join(&file);
            let size = fs::metadata(&path).map_err(|err| format!("{}: {err}", path.display()))?.len();
            let header = source::parse_header(&file, &super::read_header(&path)?, size)?;
            if let Some(tensor) = header.tensors.get(name) {
                return Ok(Some(tensor.shape.clone()));
            }
        }
        Ok(None)
    };
    let (experts, hidden, inter) = match cj.state.experts {
        Some(dims) => dims,
        None => {
            let gate = spec("language_model.layers.0.ffn.gate.weight")?.ok_or("the checkpoint has no layer 0 router")?;
            let w1 = spec("language_model.layers.0.ffn.experts.w1.weight")?.ok_or("the checkpoint has no layer 0 routed experts")?;
            cj.state.experts = Some((gate[0], gate[1], w1[1]));
            cj.save()?;
            (gate[0], gate[1], w1[1])
        }
    };
    // A group's Gram matrices, the update and the new sum hold three copies at once, which
    // stay under an eighth of the memory.
    let budget = crate::text::host_memory_bytes().unwrap_or(64 << 30) / 24;
    let per_expert = 4 * (hidden * hidden + inter * inter) as u64;
    let group = ((budget / per_expert) as usize).clamp(1, experts);
    let windows = cj.state.windows;
    let window = cj.state.window_tokens;
    let eval_from = windows - cj.state.eval_windows;
    let staged = dir.join("layers");
    let top_dir = dir.join("top");

    repack.run_where(with_vision(repack.steps, bootstrap), log)?;
    index_present(repack.source, out, repack.journal)?;
    let open = || DeepSeekLayerHost::open(out).map_err(|err| err.to_string());
    let layers = open()?.manifest().config.num_hidden_layers;
    let k = kept_layers(settings.bpw, layers);
    writeln!(log, "calibration: {windows} windows of {window} tokens ({} for evaluation), {k} of {layers} layers keep 3-bit gate and up, {} experts per Gram group",
             cj.state.eval_windows, group).ok();
    if !cj.state.began {
        let host = open()?;
        let _ = fs::remove_dir_all(dir.join("state"));
        let first = state_dir(dir, 0);
        fs::create_dir_all(&first).map_err(|err| err.to_string())?;
        host.load(|key| key.starts_with("embed.")).map_err(|err| err.to_string())?;
        for w in 0..windows {
            let ids: Vec<i32> = tokens[w * window..(w + 1) * window].iter().map(|&t| t as i32).collect();
            let path = c_path(&window_path(&first, w))?;
            call(|err, cap| unsafe {
                vf_dsv41_calib_begin(host.native(), ids.as_ptr(), ids.len(), CHUNK_ROWS as c_int, path.as_ptr(), err, cap)
            })?;
        }
        writer::sync_dir(&first).map_err(|err| err.to_string())?;
        cj.state.began = true;
        cj.save()?;
    }

    for layer in 0..layers {
        let last = layer + 1 == layers;
        let layer_prefix = format!("layers.{layer}.");
        let input = state_dir(dir, layer);
        let output = state_dir(dir, layer + 1);
        // The host of this layer, opened once the layer's lossless shards are in place.
        let mut host = None;
        let layer_host = |host: &mut Option<DeepSeekLayerHost>, repack: &mut Repack<'_>, log: &mut dyn Write| -> Result<(), String> {
            if host.is_none() {
                repack.run_where(with_vision(repack.steps, |step| feeds(step, layer, last)), log)?;
                index_present(repack.source, out, repack.journal)?;
                let opened = open()?;
                opened
                    .load(|key| key.starts_with(&layer_prefix) || (last && (key.starts_with("norm.") || key.starts_with("head."))))
                    .map_err(|err| err.to_string())?;
                *host = Some(opened);
            }
            Ok(())
        };

        if !cj.state.layers.contains_key(&layer) {
            layer_host(&mut host, repack, log)?;
            let host = host.as_ref().expect("layer host");
            fs::create_dir_all(&output).map_err(|err| err.to_string())?;
            solve_layer(settings, host, layer, last, (experts, hidden, inter, group, k), dir, cj, log)?;
            options.stop.check(&Point::Committed { output: &layer_file(layer, "base") })?;
        }

        // The training windows follow, each state durable before its old one goes.
        for w in (0..eval_from).filter(|_| cj.state.advanced <= layer) {
            if window_path(&output, w).exists() {
                remove_if_present(&window_path(&input, w))?;
                continue;
            }
            layer_host(&mut host, repack, log)?;
            let host = host.as_ref().expect("layer host");
            let from = c_path(&window_path(&input, w))?;
            let to = c_path(&window_path(&output, w))?;
            call(|err, cap| unsafe {
                vf_dsv41_calib_advance(host.native(), layer as c_int, from.as_ptr(), to.as_ptr(), std::ptr::null(),
                                       std::ptr::null_mut(), std::ptr::null(), err, cap)
            })?;
            remove_if_present(&window_path(&input, w))?;
            options.stop.check(&Point::Advanced { layer, window: w })?;
        }
        for w in eval_from..windows {
            remove_if_present(&window_path(&input, w))?;
        }
        let _ = fs::remove_dir_all(&input);
        drop(host);
        if cj.state.advanced <= layer {
            cj.state.advanced = layer + 1;
            cj.save()?;
        }

        // The lossless shards this layer read last go: the rest of a mixed shard first, then
        // the journal, then the file. The journal and the headers tell them, also for the
        // shards of a resumed in-place run whose sources are gone.
        let mut finished = Vec::new();
        for name in lossless_outputs(repack.journal).into_iter().filter(|name| !name.starts_with("vision-")) {
            let (layers, keep) = shard_layers(out, &name)?;
            if !keep && layers.last() == Some(&layer) {
                finished.push(name);
            }
        }
        for name in finished {
            write_rest(out, &name, &staged, cj)?;
            repack.journal.state.done.remove(&name);
            repack.journal.state.replaced.insert(name.clone());
            repack.journal.save()?;
            remove_if_present(&out.join(&name))?;
            writer::sync_dir(out).map_err(|err| err.to_string())?;
        }
    }
    let _ = fs::remove_dir_all(dir.join("state"));
    let _ = fs::remove_dir_all(&top_dir);
    Ok(())
}

/// Pass A, the solve and the evaluation windows of Pass B for `layer`, then its files and
/// the commit. The evaluation windows keep their old states until the commit, so a rerun
/// can compare again.
#[allow(clippy::too_many_arguments)]
fn solve_layer(
    settings: &Settings<'_>,
    host: &DeepSeekLayerHost,
    layer: usize,
    last: bool,
    (experts, hidden, inter, group, k): (usize, usize, usize, usize, usize),
    dir: &Path,
    cj: &mut CalibJournal,
    log: &mut dyn Write,
) -> Result<(), String> {
    let layers = host.manifest().config.num_hidden_layers;
    let windows = cj.state.windows;
    let eval_from = windows - cj.state.eval_windows;
    let staged = dir.join("layers");
    let top_dir = dir.join("top");
    let layer_prefix = format!("layers.{layer}.");
    let input = state_dir(dir, layer);
    let output = state_dir(dir, layer + 1);
    // Pass A and the solve, one expert group at a time.
    let codes = LayerCodes(unsafe { vf_dsv41_calib_quant_new() });
    if codes.0.is_null() {
        return Err("out of memory for the layer codes".into());
    }
    let signs = match settings.recipe {
        Recipe::Oqh => Some(LayerSigns::new(layer, hidden, inter)?),
        _ => None,
    };
    if let Some(signs) = &signs {
        call(|err, cap| unsafe {
            vf_dsv41_calib_quant_set_oqh(
                host.native(), layer as c_int, codes.0, signs.gu_block as c_int, signs.gu.as_ptr(), signs.gu.len(),
                signs.down_block as c_int, signs.down.as_ptr(), signs.down.len(), err, cap,
            )
        })?;
    }
    let mut first = 0;
    while first < experts {
        let count = group.min(experts - first);
        let mut raw = std::ptr::null_mut();
        call(|err, cap| unsafe {
            vf_dsv41_calib_gram_new(host.native(), first as c_int, count as c_int, &mut raw, err, cap)
        })?;
        let gram = Gram(raw);
        for w in 0..eval_from {
            let path = c_path(&window_path(&input, w))?;
            call(|err, cap| unsafe {
                vf_dsv41_calib_gram_add(host.native(), layer as c_int, path.as_ptr(), gram.0, err, cap)
            })?;
        }
        call(|err, cap| unsafe {
            vf_dsv41_calib_solve(host.native(), layer as c_int, gram.0, codes.0, GPTQ_BATCH, err, cap)
        })?;
        first += count;
    }
    let mut count = 0usize;
    let mut paths = [0i64; 6];
    call(|err, cap| unsafe { vf_dsv41_calib_quant_finish(codes.0, &mut count, paths.as_mut_ptr(), err, cap) })?;

    // Pass B of the evaluation windows: compare the candidates.
    let mut sums = [0f64; 3];
    if last {
        let _ = fs::remove_dir_all(&top_dir);
        fs::create_dir_all(&top_dir).map_err(|err| err.to_string())?;
    }
    for w in eval_from..windows {
        let from = c_path(&window_path(&input, w))?;
        let to = c_path(&window_path(&output, w))?;
        let top = if last { Some(c_path(&window_path(&top_dir, w))?) } else { None };
        call(|err, cap| unsafe {
            vf_dsv41_calib_advance(
                host.native(), layer as c_int, from.as_ptr(), to.as_ptr(), codes.0.cast_const(), sums.as_mut_ptr(),
                top.as_ref().map_or(std::ptr::null(), |top| top.as_ptr()), err, cap,
            )
        })?;
    }
    writer::sync_dir(&output).map_err(|err| err.to_string())?;
    if last {
        let mut records = Vec::new();
        for w in eval_from..windows {
            records.extend(fs::read(window_path(&top_dir, w)).map_err(|err| err.to_string())?);
        }
        writer::write_atomic(&dir.join("teacher_eval_top128.bin"), &records).map_err(|err| err.to_string())?;
    }
    let mse_gu2 = sums[0] / sums[2];
    let mse_gu3 = sums[1] / sums[2];
    let delta = mse_gu2 - mse_gu3;

    // The layer's files. A 3-bit gate and up file only when the layer ranks in the top k.
    let mut done = LayerDone { delta, mse_gu2, mse_gu3, paths, files: BTreeMap::new() };
    let mut ranked = cj.state.layers.clone();
    ranked.insert(layer, done.clone());
    let kept = rank(&ranked, k);
    let tensors = codes.tensors(count)?;
    let bank = format!("language_model.layers.{layer}.ffn.experts");
    let mut own = Vec::new();
    for (key, tensor) in host.manifest().tensors() {
        if key.starts_with(&layer_prefix) && !key.starts_with(&format!("{layer_prefix}ffn.experts.")) {
            own.push((tensor.name.clone(), deepseek41::dtype_name(&tensor.dtype)?, tensor.shape.clone(),
                      tensor.path.clone(), tensor.range.start, tensor.range.end));
        }
    }
    own.sort_by(|a, b| a.0.cmp(&b.0));
    let mut variants = vec![("base", own), ("gu2", Vec::new())];
    if kept.contains(&layer) {
        variants.push(("gu3", Vec::new()));
    }
    for (variant, extra) in variants {
        let name = layer_file(layer, variant);
        let written = write_codes(&staged.join(&name), &bank, &tensors, variant, extra, signs.as_ref())?;
        done.files.insert(name.clone(), output_file(&name, &written));
    }
    drop(tensors);
    drop(codes);
    writeln!(log, "[layer {}/{layers}] delta {delta:.4e} (MSE 2-bit {mse_gu2:.4e}, 3-bit {mse_gu3:.4e})", layer + 1).ok();

    // Commit, then unlink the 3-bit file of a layer that left the top k.
    let evicted: Vec<usize> = cj.state.kept.iter().copied().filter(|l| !kept.contains(l)).collect();
    for &l in &evicted {
        cj.state.layers.get_mut(&l).expect("committed layer").files.remove(&layer_file(l, "gu3"));
    }
    cj.state.layers.insert(layer, done);
    cj.state.kept = kept;
    cj.save()?;
    for l in evicted {
        remove_if_present(&staged.join(layer_file(l, "gu3")))?;
    }
    writer::sync_dir(&staged).map_err(|err| err.to_string())?;
    Ok(())
}

/// Lossless shards by kind: only layer tensors, mixed, or no layer tensor.
fn lossless_shards(out: &Path, main_journal: &Journal) -> Result<(Vec<String>, Vec<String>), String> {
    let mut layer_only = Vec::new();
    let mut mixed = Vec::new();
    for name in main_journal.state.done.keys() {
        if name.starts_with("engram/") || !name.ends_with(".safetensors") {
            continue;
        }
        let path = out.join(name);
        let size = fs::metadata(&path).map_err(|err| format!("{}: {err}", path.display()))?.len();
        let header = source::parse_header(name, &super::read_header(&path)?, size)?;
        let layers = header.tensors.keys().filter(|tensor| tensor.starts_with("language_model.layers.")).count();
        if layers == header.tensors.len() {
            layer_only.push(name.clone());
        } else if layers > 0 {
            mixed.push(name.clone());
        }
    }
    Ok((layer_only, mixed))
}

/// Write the non-layer tensors of each mixed lossless shard to `rest-<name>`.
fn stage_rest(out: &Path, main_journal: &Journal, staged: &Path, cj: &mut CalibJournal) -> Result<(), String> {
    let (_, mixed) = lossless_shards(out, main_journal)?;
    for name in mixed {
        write_rest(out, &name, staged, cj)?;
    }
    Ok(())
}

/// Write the non-layer tensors of the lossless shard `name`, if it has any, to
/// `rest-<name>` and record it.
fn write_rest(out: &Path, name: &str, staged: &Path, cj: &mut CalibJournal) -> Result<(), String> {
    let rest = format!("rest-{name}");
    if cj.state.rest.contains_key(&rest) {
        return Ok(());
    }
    let path = out.join(name);
    let size = fs::metadata(&path).map_err(|err| err.to_string())?.len();
    let header = source::parse_header(name, &super::read_header(&path)?, size)?;
    let mut tensors = Vec::new();
    for (tensor, info) in &header.tensors {
        if !tensor.starts_with("language_model.layers.") {
            tensors.push((tensor.clone(), deepseek41::dtype_name(&info.dtype)?, info.shape.clone(), path.clone(),
                          info.start, info.end));
        }
    }
    if tensors.is_empty() {
        return Ok(());
    }
    let written = copy_tensors(&staged.join(&rest), &tensors)?;
    cj.state.rest.insert(rest.clone(), output_file(&rest, &written));
    cj.save()
}

/// Move the staged files into the output, then write the index and `config.json` of the
/// calibrated checkpoint and check them with the loader.
fn index(source: &source::ShardSource, out: &Path, main_journal: &Journal, staged: &Path, cj: &CalibJournal) -> Result<(), String> {
    let mut moved = Vec::new();
    for done in cj.state.layers.values() {
        moved.extend(done.files.keys().cloned());
    }
    moved.extend(cj.state.rest.keys().cloned());
    for name in &moved {
        let from = staged.join(name);
        if from.exists() {
            fs::rename(&from, out.join(name)).map_err(|err| format!("{}: {err}", out.join(name).display()))?;
        } else if !out.join(name).exists() {
            return Err(format!("{name} is missing from the staged calibration output"));
        }
    }
    writer::sync_dir(out).map_err(|err| err.to_string())?;
    let (layer_only, mixed) = lossless_shards(out, main_journal)?;
    let dropped: BTreeSet<&String> = layer_only.iter().chain(&mixed).collect();
    let mut files: Vec<String> = main_journal
        .state
        .done
        .keys()
        .filter(|name| !name.starts_with("engram/") && name.ends_with(".safetensors") && !dropped.contains(name))
        .cloned()
        .collect();
    files.extend(cj.state.rest.keys().cloned());
    for (layer, done) in &cj.state.layers {
        let gate_up = if cj.state.kept.contains(layer) { "gu3" } else { "gu2" };
        for variant in ["base", gate_up] {
            let name = layer_file(*layer, variant);
            if !done.files.contains_key(&name) {
                return Err(format!("{name} is missing from the calibration journal"));
            }
            files.push(name);
        }
    }
    files.sort();
    super::write_index(source, out, &files)
}

/// Delete what the index does not name: the lossless layer shards, the mixed shards whose
/// rest files replace them and the 2-bit files of kept layers. The main journal then lists
/// the files of the calibrated checkpoint.
fn clean(out: &Path, main_journal: &mut Journal, cj: &CalibJournal, stop: &super::Stop) -> Result<(), String> {
    let index_path = out.join("model.safetensors.index.json");
    let index: serde_json::Value = serde_json::from_slice(&fs::read(&index_path).map_err(|err| err.to_string())?)
        .map_err(|err| format!("{}: {err}", index_path.display()))?;
    let named: BTreeSet<String> = index["weight_map"]
        .as_object()
        .ok_or("the index has no weight map")?
        .values()
        .filter_map(|file| file.as_str().map(str::to_owned))
        .collect();
    let lossless: Vec<String> = main_journal
        .state
        .done
        .keys()
        .filter(|name| !name.starts_with("engram/") && name.ends_with(".safetensors") && !named.contains(*name))
        .cloned()
        .collect();
    for name in lossless {
        main_journal.state.done.remove(&name);
        main_journal.state.replaced.insert(name);
    }
    let mut unreferenced = Vec::new();
    let calibrated = cj.state.layers.values().flat_map(|done| &done.files).chain(&cj.state.rest);
    for (name, file) in calibrated {
        if named.contains(name) {
            main_journal.state.done.insert(name.clone(), file.clone());
        } else {
            unreferenced.push(name.clone());
        }
    }
    // Commit the updated journal before unlinking any file so a crash mid-clean never
    // leaves a missing committed output in `done`.
    main_journal.save()?;
    stop.check(&super::Point::Calibration { stage: "cleaning_saved" })?;
    remove_replaced(out, main_journal)?;
    for name in unreferenced {
        remove_if_present(&out.join(name))?;
    }
    writer::sync_dir(out).map_err(|err| err.to_string())?;
    for include_mtp in [true, false] {
        crate::deepseek41_loader::DeepSeek41Manifest::inspect(out, include_mtp)
            .map_err(|err| format!("the calibrated checkpoint fails the loader check: {err}"))?;
    }
    Ok(())
}

/// Run the calibrated checkpoint over the evaluation windows and score its last layer
/// output against the teacher's top 128 records.
fn verify(out: &Path, dir: &Path, cj: &CalibJournal, tokens: &[u32], log: &mut dyn Write) -> Result<serde_json::Value, String> {
    let teacher = fs::read(dir.join("teacher_eval_top128.bin")).map_err(|err| err.to_string())?;
    let student = dir.join("student");
    let _ = fs::remove_dir_all(&student);
    let host = DeepSeekLayerHost::open(out).map_err(|err| err.to_string())?;
    let layers = host.manifest().config.num_hidden_layers;
    let window = cj.state.window_tokens;
    let eval_from = cj.state.windows - cj.state.eval_windows;
    if teacher.len() != cj.state.eval_windows * window * TOP_RECORD_BYTES {
        return Err("the teacher records do not match the evaluation windows".into());
    }
    let first = state_dir(&student, 0);
    fs::create_dir_all(&first).map_err(|err| err.to_string())?;
    host.load(|key| key.starts_with("embed.")).map_err(|err| err.to_string())?;
    for (i, w) in (eval_from..cj.state.windows).enumerate() {
        let ids: Vec<i32> = tokens[w * window..(w + 1) * window].iter().map(|&t| t as i32).collect();
        let path = c_path(&window_path(&first, i))?;
        call(|err, cap| unsafe {
            vf_dsv41_calib_begin(host.native(), ids.as_ptr(), ids.len(), CHUNK_ROWS as c_int, path.as_ptr(), err, cap)
        })?;
    }
    host.unload("embed.").map_err(|err| err.to_string())?;
    for layer in 0..layers {
        let last = layer + 1 == layers;
        let prefix = format!("layers.{layer}.");
        host.load(|key| key.starts_with(&prefix) || (last && (key.starts_with("norm.") || key.starts_with("head."))))
            .map_err(|err| err.to_string())?;
        let input = state_dir(&student, layer);
        let output = state_dir(&student, layer + 1);
        fs::create_dir_all(&output).map_err(|err| err.to_string())?;
        for i in 0..cj.state.eval_windows {
            let from = c_path(&window_path(&input, i))?;
            let to = c_path(&window_path(&output, i))?;
            call(|err, cap| unsafe {
                vf_dsv41_calib_advance(host.native(), layer as c_int, from.as_ptr(), to.as_ptr(), std::ptr::null(),
                                       std::ptr::null_mut(), std::ptr::null(), err, cap)
            })?;
        }
        let _ = fs::remove_dir_all(&input);
        // The final norm and the head stay for the scores.
        host.unload(&prefix).map_err(|err| err.to_string())?;
    }
    let mut sums = [0f64; 5];
    let done = state_dir(&student, layers);
    let rows = window * TOP_RECORD_BYTES;
    for i in 0..cj.state.eval_windows {
        let path = c_path(&window_path(&done, i))?;
        let records = &teacher[i * rows..(i + 1) * rows];
        call(|err, cap| unsafe {
            vf_dsv41_calib_score(host.native(), path.as_ptr(), records.as_ptr(), records.len(), sums.as_mut_ptr(), err, cap)
        })?;
    }
    drop(host);
    let _ = fs::remove_dir_all(&student);
    let rows = sums[4];
    let metrics = serde_json::json!({
        "rows": rows as u64,
        "kld_top128_tail_bucket": sums[0] / rows,
        "kld_strict_upper_bound": sums[1] / rows,
        "top1_agreement": sums[2] / rows,
        "top5_recall": sums[3] / (5.0 * rows),
    });
    writeln!(log, "verify: {metrics}").ok();
    Ok(metrics)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_blocks_and_signs_are_fixed_by_layer_and_role() {
        assert_eq!((oqh_block(5120), oqh_block(2304), oqh_block(640), oqh_block(64)), (Ok(256), Ok(256), Ok(128), Ok(64)));
        assert!(oqh_block(96).is_err());
        let words = sign_words(3, "gate_up", 5120);
        assert_eq!(words.len(), 160);
        assert_eq!(words, sign_words(3, "gate_up", 5120));
        assert_eq!(sign_words(3, "gate_up", 64), words[..2]);
        assert_ne!(words, sign_words(4, "gate_up", 5120));
        assert_ne!(words[..72], sign_words(3, "down", 2304)[..]);
        let ones: u32 = words.iter().map(|word| word.count_ones()).sum();
        assert!((2300..2820).contains(&ones), "{ones} of 5120 signs are -1");
        let tensor = sign_tensor(&[0b101]);
        assert_eq!(&tensor[..6], &[0x80, 0xbf, 0x80, 0x3f, 0x80, 0xbf]);
        assert_eq!(tensor.len(), 64);
    }

    #[test]
    fn bits_per_weight_sets_the_kept_layers() {
        assert_eq!(kept_layers(3.0, 40), 10);
        assert_eq!(kept_layers(3.0, 4), 1);
        assert_eq!(kept_layers(2.84, 40), 0);
        assert_eq!(kept_layers(3.5, 40), 40);
        assert_eq!(kept_layers(9.0, 40), 40);
    }

    #[test]
    fn windows_are_whole_chunks_and_at_least_two() {
        assert_eq!(windows_for(1024).unwrap(), (512, 2));
        assert_eq!(windows_for(1300).unwrap(), (512, 2));
        assert_eq!(windows_for(1 << 20).unwrap(), (4096, 256));
        assert!(windows_for(511).unwrap_err().contains("at least 512"));
    }

    #[test]
    fn ranking_keeps_the_largest_gains_and_breaks_ties_by_layer() {
        let layers: BTreeMap<usize, LayerDone> = [(0, 1.0), (1, 3.0), (2, 3.0), (3, -1.0)]
            .into_iter()
            .map(|(layer, delta)| (layer, LayerDone { delta, ..LayerDone::default() }))
            .collect();
        assert_eq!(rank(&layers, 2), vec![1, 2]);
        assert_eq!(rank(&layers, 3), vec![1, 2, 0]);
        assert!(rank(&layers, 0).is_empty());
    }
}
