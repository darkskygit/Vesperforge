//! `vesperforge quantize`: turn a checkpoint into the layout Vesperforge loads, from a local
//! directory or straight from a Hugging Face repository, without a second full copy on disk.
//!
//! The run works one source shard at a time. Each step writes one output file into a
//! staging directory beside the target and commits it in a journal. A source shard is
//! deleted (`--in-place`) or let go (a fetched shard) only after every step that reads it is
//! committed. Rerunning the same command after a crash continues from the first step the
//! journal does not hold. The finished output passes the loader's own manifest check before
//! one `rename` puts it in place. The default recipe is the lossless DeepSeek-V4.1-Flash
//! repack. `--recipe oqe` calibrates 2/3-bit routed experts on top of it (`calibrate`).

pub(crate) mod calibrate;
pub(crate) mod deepseek41;
pub(crate) mod journal;
pub mod nemochonk;
pub(crate) mod source;
pub(crate) mod writer;

use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    process::ExitCode,
    sync::Arc,
};

use deepseek41::StepKind;
use journal::{Journal, JournalState, OutputFile, Phase, TargetMode, WorkLock};
use source::{HfRepo, LocalDir, ShardSource};

use crate::{
    moss_lora::{hex_sha256, sha256_bytes},
    weight_digest::StreamHasher,
};

const HELP: &str = "Usage: vesperforge quantize (--model PATH | --repo OWNER/NAME[@REV]) (--out DIR | --in-place)
                           [--reuse-engram DIR] [--dry-run] [--fresh]
                           [--recipe lossless|oqe|oqh|oq3h|oq3e] [--calib PATH] [--calib-tokens N]
                           [--bpw FLOAT] [--group-size 128|64] [--trellis-beam N]
                           [--keep-non-trunk] [--qscale-suffix qscale_weight|scales] [--verify]

Converts DeepSeek-V4.1-Flash or NemoChonk checkpoints into the layout Vesperforge loads.
For DeepSeek-V4.1-Flash, dense FP8 weights become MXFP8, attention output weights become
BF16 and the FP4 routed experts become stacked MXFP4 banks, all bit for bit. Engram tables
move to engram/ without a copy. A rerun of the same command after an interruption continues
where it stopped.

--recipe oqe then calibrates the routed experts to MLX affine 2 and 3 bits with GPTQ on a
text corpus, one layer at a time. Every down projection takes 3 bits. Gate and up take 3
bits in the layers where that lowers the MoE output error most, and 2 bits elsewhere.
--recipe oqh does the same on routed experts whose inputs turn by a block Hadamard rotation
with fixed signs (\"omlx_oqh\"), which spreads outlier weights and channels.

For NemoChonk checkpoints (params.json), --recipe oq3h encodes routed experts with FITQ T3
trellis coding and repacks block-FP8 projections to MXFP8. --recipe oq3e encodes routed
experts with unrotated 3-bit MLX affine quantization (default group size 128). --recipe
lossless repacks block-FP8 projections to MXFP8 while preserving native MXFP4 experts.

Options:
      --model PATH         Read a local checkpoint directory
      --repo OWNER/NAME[@REV]
                           Fetch a Hugging Face repository at REV (default main), pinned to
                           its commit. HF_ENDPOINT and HF_TOKEN apply.
      --out DIR            Write the converted checkpoint to DIR, which must not exist
      --in-place           Replace the --model directory, deleting each source shard once
                           its output is durable. The original weights are not kept.
      --reuse-engram DIR   Take Engram shards from DIR instead of fetching or copying them
      --dry-run            Print the plan, disk and memory budget, and write nothing
      --fresh              Discard an unfinished run of this target and start over
      --recipe lossless|oqe|oqh|oq3h|oq3e
                           Conversion recipe (default lossless)
      --calib PATH         Calibration corpus for oqe and oqh: JSON lines with a \"text\" field
                           (.jsonl) or plain text
      --calib-tokens N     Calibration tokens to use (default 1048576). The last
                           windows only score the candidates.
      --bpw FLOAT          Bits per routed expert weight, scales and biases included
                           (default 3.0: 3-bit gate and up in a quarter of the layers)
      --group-size 128|64  Affine group size for NemoChonk oq3e (default 128)
      --trellis-beam N     Beam width for NemoChonk oq3h FITQ T3 encoding (1..=64, default 1)
      --keep-non-trunk     Keep vision and MTP tensors in NemoChonk output
      --qscale-suffix qscale_weight|scales
                           Scale key suffix for repacked MXFP8 projections (default qscale_weight)
      --verify             Score the result against the teacher or spot check dequantization
                           error on converted projections
  -h, --help               Show this help";

const CHUNK_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    Model(PathBuf),
    Repo { repo: String, revision: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    Out(PathBuf),
    InPlace,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Recipe {
    /// The bit-exact repack.
    #[default]
    Lossless,
    /// Calibrated MLX affine 2/3-bit routed experts.
    Oqe,
    /// [`Recipe::Oqe`] on block Hadamard rotated routed experts (`"omlx_oqh"`).
    Oqh,
    /// NemoChonk 3-bit FITQ T3 trellis routed experts with MXFP8 projections.
    Oq3h,
    /// NemoChonk 3-bit unrotated affine routed experts with MXFP8 projections.
    Oq3e,
}

impl Recipe {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lossless => "lossless",
            Self::Oqe => "oqe",
            Self::Oqh => "oqh",
            Self::Oq3h => "oq3h",
            Self::Oq3e => "oq3e",
        }
    }
}

/// Settings of the calibrated recipe.
#[derive(Clone, Debug, PartialEq)]
pub struct Calibration {
    pub recipe: Recipe,
    pub calib: Option<PathBuf>,
    pub calib_tokens: u64,
    pub bpw: f64,
    pub verify: bool,
}

impl Default for Calibration {
    fn default() -> Self {
        Self { recipe: Recipe::Lossless, calib: None, calib_tokens: 1 << 20, bpw: 3.0, verify: false }
    }
}

/// A place where a run can stop on purpose, as a crash would.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Point<'a> {
    /// `bytes` of `shard` are on disk.
    Fetched { shard: &'a str, bytes: u64 },
    /// The journal holds the step that wrote `output`.
    Committed { output: &'a str },
    /// The journal records that no later step reads `shard`.
    Released { shard: &'a str },
    /// The calibration journal recorded `stage` (`staged`, `indexed`, `cleaning`, `cleaned`),
    /// or the report is written and the cleaning not yet recorded (`reported`).
    Calibration { stage: &'a str },
    /// The training window `window` holds its state after `layer`, and its old state is gone.
    Advanced { layer: usize, window: usize },
    /// Every step is committed and the output is about to be checked and swapped in.
    Finalizing,
    /// An in-place target moved aside and the output not yet renamed into its place.
    Swapping,
}

/// Stops a run at a [`Point`] without cleaning up, so tests can resume it.
#[derive(Clone, Default)]
pub struct Stop(Option<Arc<dyn Fn(&Point<'_>) -> bool + Send + Sync>>);

impl Stop {
    pub fn at(stop: impl Fn(&Point<'_>) -> bool + Send + Sync + 'static) -> Self {
        Self(Some(Arc::new(stop)))
    }

    pub(crate) fn check(&self, point: &Point<'_>) -> Result<(), String> {
        match &self.0 {
            Some(stop) if stop(point) => Err(format!("stopped at {point:?}")),
            _ => Ok(()),
        }
    }
}

impl std::fmt::Debug for Stop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() { "Stop(set)" } else { "Stop(none)" })
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    pub source: Source,
    pub target: Target,
    pub reuse_engram: Option<PathBuf>,
    pub calibration: Calibration,
    pub nemochonk: nemochonk::NemoChonkOptions,
    pub dry_run: bool,
    pub fresh: bool,
    pub endpoint: String,
    pub token: Option<String>,
    /// Bytes per range request.
    pub chunk_bytes: u64,
    /// Wait before the first retry of a failed request, doubled for each later one.
    pub retry_delay: std::time::Duration,
    /// Directory of the weight digest cache, the default cache when `None`.
    pub digest_cache: Option<PathBuf>,
    pub stop: Stop,
}

impl Options {
    pub fn new(source: Source, target: Target) -> Self {
        Self {
            source,
            target,
            reuse_engram: None,
            calibration: Calibration::default(),
            nemochonk: nemochonk::NemoChonkOptions::default(),
            dry_run: false,
            fresh: false,
            endpoint: "https://huggingface.co".into(),
            token: None,
            chunk_bytes: CHUNK_BYTES,
            retry_delay: std::time::Duration::from_secs(1),
            digest_cache: None,
            stop: Stop::default(),
        }
    }
}

pub enum Command {
    Run(Box<Options>),
    Help,
}

/// Parse `vesperforge quantize` arguments. `env` supplies `HF_ENDPOINT` and `HF_TOKEN`.
pub fn parse_args(
    args: impl IntoIterator<Item = OsString>,
    env: impl Fn(&str) -> Option<String>,
) -> Result<Command, String> {
    let mut args = args.into_iter();
    let mut model = None;
    let mut repo = None;
    let mut out = None;
    let mut in_place = false;
    let mut reuse_engram = None;
    let mut calibration = Calibration::default();
    let mut nemochonk_opts = nemochonk::NemoChonkOptions::default();
    let mut calibrated = Vec::new();
    let mut calib_only = Vec::new();
    let mut set_group_size = false;
    let mut set_trellis_beam = false;
    let mut dry_run = false;
    let mut fresh = false;
    let value = |args: &mut dyn Iterator<Item = OsString>, flag: &str| {
        args.next().ok_or_else(|| format!("{flag} needs a value"))
    };
    let text = |value: OsString, flag: &str| value.into_string().map_err(|_| format!("{flag} is not UTF-8"));
    while let Some(arg) = args.next() {
        let flag = arg.to_string_lossy().into_owned();
        match flag.as_str() {
            "-h" | "--help" => return Ok(Command::Help),
            "--model" => model = Some(PathBuf::from(value(&mut args, &flag)?)),
            "--repo" => repo = Some(text(value(&mut args, &flag)?, &flag)?),
            "--out" => out = Some(PathBuf::from(value(&mut args, &flag)?)),
            "--in-place" => in_place = true,
            "--reuse-engram" => reuse_engram = Some(PathBuf::from(value(&mut args, &flag)?)),
            "--dry-run" => dry_run = true,
            "--fresh" => fresh = true,
            "--recipe" => {
                calibration.recipe = match text(value(&mut args, &flag)?, &flag)?.as_str() {
                    "lossless" => Recipe::Lossless,
                    "oqe" => Recipe::Oqe,
                    "oqh" => Recipe::Oqh,
                    "oq3h" => Recipe::Oq3h,
                    "oq3e" => Recipe::Oq3e,
                    other => {
                        return Err(format!(
                            "--recipe must be lossless, oqe or oqh (or oq3h, oq3e for NemoChonk), not {other}"
                        ));
                    }
                };
            }
            "--bpw" => {
                let bpw: f64 = text(value(&mut args, &flag)?, &flag)?.parse().map_err(|_| "--bpw needs a number")?;
                if !(bpw.is_finite() && bpw > 0.0) {
                    return Err("--bpw must be positive".into());
                }
                calibration.bpw = bpw;
                calibrated.push("--bpw");
                calib_only.push("--bpw");
            }
            "--calib" => {
                calibration.calib = Some(PathBuf::from(value(&mut args, &flag)?));
                calibrated.push("--calib");
                calib_only.push("--calib");
            }
            "--calib-tokens" => {
                let tokens = text(value(&mut args, &flag)?, &flag)?
                    .parse()
                    .map_err(|_| "--calib-tokens needs a positive integer")?;
                if tokens == 0 {
                    return Err("--calib-tokens needs a positive integer".into());
                }
                calibration.calib_tokens = tokens;
                calibrated.push("--calib-tokens");
                calib_only.push("--calib-tokens");
            }
            "--group-size" => {
                let gs: usize = text(value(&mut args, &flag)?, &flag)?
                    .parse()
                    .map_err(|_| "--group-size must be 64 or 128")?;
                if !matches!(gs, 64 | 128) {
                    return Err("--group-size must be 64 or 128".into());
                }
                nemochonk_opts.group_size = gs;
                set_group_size = true;
            }
            "--trellis-beam" => {
                let beam: usize = text(value(&mut args, &flag)?, &flag)?
                    .parse()
                    .map_err(|_| {
                        format!(
                            "--trellis-beam must be an integer in 1..={}",
                            nemochonk::MAX_TRELLIS_BEAM
                        )
                    })?;
                if !(1..=nemochonk::MAX_TRELLIS_BEAM).contains(&beam) {
                    return Err(format!(
                        "--trellis-beam must be an integer in 1..={}, got {beam}",
                        nemochonk::MAX_TRELLIS_BEAM
                    ));
                }
                nemochonk_opts.trellis_beam = beam;
                set_trellis_beam = true;
            }
            "--keep-non-trunk" => {
                nemochonk_opts.keep_non_trunk = true;
            }
            "--qscale-suffix" => {
                nemochonk_opts.qscale_suffix = match text(value(&mut args, &flag)?, &flag)?.as_str() {
                    "qscale_weight" => nemochonk::QscaleSuffix::QscaleWeight,
                    "scales" => nemochonk::QscaleSuffix::Scales,
                    other => return Err(format!("--qscale-suffix must be qscale_weight or scales, not {other}")),
                };
            }
            "--verify" => {
                calibration.verify = true;
                calibrated.push("--verify");
            }
            other => return Err(format!("unknown quantize option {other} (see --help)")),
        }
    }
    if set_group_size && calibration.recipe != Recipe::Oq3e {
        return Err("--group-size needs --recipe oq3e".into());
    }
    if set_trellis_beam && calibration.recipe != Recipe::Oq3h {
        return Err("--trellis-beam needs --recipe oq3h".into());
    }
    match calibration.recipe {
        Recipe::Lossless if !calibrated.is_empty() => {
            if calibrated == ["--verify"] {
                return Err("--verify needs --recipe oqe, oqh, oq3h or oq3e".into());
            }
            return Err(format!("{} needs --recipe oqe or oqh", calibrated.join(", ")));
        }
        Recipe::Oqe | Recipe::Oqh if calibration.calib.is_none() => {
            return Err(format!("--recipe {} needs --calib PATH", calibration.recipe.as_str()));
        }
        Recipe::Oq3h | Recipe::Oq3e if !calib_only.is_empty() => {
            return Err(format!(
                "{} is not used with --recipe {}",
                calib_only.join(", "),
                calibration.recipe.as_str()
            ));
        }
        _ => {}
    }
    let source = match (model, repo) {
        (Some(path), None) => Source::Model(path),
        (None, Some(spec)) => {
            let (name, revision) = spec.split_once('@').unwrap_or((&spec, "main"));
            let mut parts = name.split('/');
            if !(parts.next().is_some_and(|p| !p.is_empty())
                && parts.next().is_some_and(|p| !p.is_empty())
                && parts.next().is_none())
                || revision.is_empty()
            {
                return Err(format!("--repo needs OWNER/NAME[@REV], not {spec}"));
            }
            Source::Repo { repo: name.to_owned(), revision: revision.to_owned() }
        }
        _ => return Err("pass exactly one of --model or --repo".into()),
    };
    let target = match (out, in_place) {
        (Some(dir), false) => Target::Out(dir),
        (None, true) if matches!(source, Source::Model(_)) => Target::InPlace,
        (None, true) => return Err("--in-place works only with --model".into()),
        _ => return Err("pass exactly one of --out or --in-place".into()),
    };
    let mut options = Options::new(source, target);
    options.reuse_engram = reuse_engram;
    options.calibration = calibration;
    options.nemochonk = nemochonk_opts;
    options.dry_run = dry_run;
    options.fresh = fresh;
    if let Some(endpoint) = env("HF_ENDPOINT").filter(|value| !value.is_empty()) {
        options.endpoint = endpoint;
    }
    options.token = env("HF_TOKEN").filter(|value| !value.is_empty());
    Ok(Command::Run(Box::new(options)))
}

/// Entry point of `vesperforge quantize`.
pub fn main(args: Vec<OsString>) -> ExitCode {
    let command = parse_args(args, |name| std::env::var(name).ok());
    let result = command.and_then(|command| match command {
        Command::Help => {
            println!("{HELP}");
            Ok(())
        }
        Command::Run(options) => run(&options, &mut std::io::stderr()).map(|report| {
            if !options.dry_run {
                println!("{}", report.target.display());
            }
        }),
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("vesperforge quantize: {error}");
            ExitCode::FAILURE
        }
    }
}

/// What a run did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub target: PathBuf,
    /// Output files with their size and, when the run read them, their SHA-256, relative
    /// to the target.
    pub files: BTreeMap<String, (u64, Option<[u8; 32]>)>,
    pub steps_run: usize,
    pub steps_skipped: usize,
}

/// The lossless repack steps of a run and the state that runs them: in order for the
/// lossless recipe, or as each layer needs them for the calibrated ones.
pub(crate) struct Repack<'a> {
    pub options: &'a Options,
    pub steps: &'a [deepseek41::Step],
    pub source: &'a mut ShardSource,
    pub journal: &'a mut Journal,
    pub work: &'a Path,
    pub out: &'a Path,
    pub report: Report,
}

impl Repack<'_> {
    /// Whether step `index` is committed, or committed and then replaced by a calibrated file.
    pub(crate) fn finished(&self, index: usize) -> bool {
        let output = &self.steps[index].output;
        self.journal.state.done.contains_key(output) || self.journal.state.replaced.contains(output)
    }

    /// Run step `index` and commit it.
    pub(crate) fn run_step(&mut self, index: usize, log: &mut dyn Write) -> Result<(), String> {
        let step = &self.steps[index];
        let (source, out) = (&mut *self.source, self.out);
        let engram_dest = matches!(source, ShardSource::Hf(_))
            && source.shards().iter().any(|shard| shard.name == step.shard && deepseek41::is_engram_shard(shard));
        let dest = engram_dest.then(|| out.join("engram").join(&step.shard));
        let fetch = if source.needs_fetch(&step.shard, dest.as_deref()) {
            source.shards().iter().find(|shard| shard.name == step.shard).map_or(0, |shard| shard.size)
        } else {
            0
        };
        let writes = match step.kind {
            StepKind::Engram => 0,
            _ => step.bytes,
        };
        let free = journal::free_bytes(self.work)?;
        if free < writes + fetch {
            return Err(format!(
                "{} needs {} free and the volume has {}. Free space and rerun the same command to continue.",
                step.output,
                gib(writes + fetch),
                gib(free)
            ));
        }
        let path = source.ensure(&step.shard, dest.as_deref(), &self.options.stop)?;
        let output = out.join(&step.output);
        let file = match step.kind {
            StepKind::Engram => {
                // The source stays until the journal holds this step and the release.
                if path != output {
                    match fs::remove_file(&output) {
                        Err(err) if err.kind() != std::io::ErrorKind::NotFound => {
                            return Err(format!("{}: {err}", output.display()));
                        }
                        _ => {}
                    }
                    writer::place_file(&path, &output, false).map_err(|err| format!("{}: {err}", output.display()))?;
                }
                let shard = source.shards().iter().find(|shard| shard.name == step.shard).expect("planned shard");
                let size = fs::metadata(&output).map_err(|err| err.to_string())?.len();
                OutputFile {
                    path: step.output.clone(),
                    size,
                    sha256: shard.sha256.map(|sha| hex_sha256(&sha)).unwrap_or_default(),
                    payload: source.payload_digests().get(&step.shard).map(|sha| (shard.data_start, hex_sha256(sha))),
                }
            }
            StepKind::Text | StepKind::Vision => {
                let written = deepseek41::write_step(step, &path, &output)?;
                OutputFile {
                    path: step.output.clone(),
                    size: written.size,
                    sha256: hex_sha256(&written.sha256),
                    payload: Some((written.payload_start, hex_sha256(&written.payload_sha256))),
                }
            }
        };
        writeln!(log, "[{}/{}] {} ({})", index + 1, self.steps.len(), step.output, gib(file.size)).ok();
        self.journal.state.done.insert(step.output.clone(), file);
        self.journal.save()?;
        self.report.steps_run += 1;
        self.options.stop.check(&Point::Committed { output: &step.output })
    }

    /// Record that no later step reads `shard`, then delete or let go of it.
    pub(crate) fn release(&mut self, shard: &str) -> Result<(), String> {
        // Journal first: a crash before the delete leaves a shard no later step reads,
        // which the swap removes with the old directory.
        self.journal.state.released.insert(shard.to_owned());
        self.journal.save()?;
        self.source.release(shard)?;
        self.options.stop.check(&Point::Released { shard })
    }

    /// Run, in order, the unfinished steps that `pick` accepts, then release every source
    /// shard whose steps are all finished.
    pub(crate) fn run_where(&mut self, pick: impl Fn(&deepseek41::Step) -> bool, log: &mut dyn Write) -> Result<(), String> {
        for index in 0..self.steps.len() {
            if !self.finished(index) && pick(&self.steps[index]) {
                self.run_step(index, log)?;
            }
        }
        let shards: BTreeSet<&str> = self.steps.iter().map(|step| step.shard.as_str()).collect();
        for shard in shards {
            let all = (0..self.steps.len()).filter(|&i| self.steps[i].shard == shard).all(|i| self.finished(i));
            if all && !self.journal.state.released.contains(shard) {
                self.release(shard)?;
            }
        }
        Ok(())
    }

    /// Give the replaced outputs back to their steps, so the next run writes them again
    /// from the source. Only a source that still holds every shard can do that.
    pub(crate) fn restore_replaced(&mut self) -> Result<(), String> {
        if self.journal.state.replaced.is_empty() {
            return Ok(());
        }
        if self.options.target == Target::InPlace {
            return Err("this in-place run already deleted lossless layers of the source, so it can only resume \
                        with the same settings"
                .into());
        }
        let replaced = std::mem::take(&mut self.journal.state.replaced);
        for step in self.steps.iter().filter(|step| replaced.contains(&step.output)) {
            self.journal.state.released.remove(&step.shard);
        }
        self.journal.save()
    }
}

fn absolute(path: &Path) -> Result<PathBuf, String> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let name = path.file_name().ok_or_else(|| format!("{} has no directory name", path.display()))?;
    Ok(fs::canonicalize(parent).map_err(|err| format!("{}: {err}", parent.display()))?.join(name))
}

fn gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
}

fn plan_fingerprint(options: &Options, source: &str) -> String {
    // The lossless repack only. A calibration keeps its own settings in its journal, so a
    // rerun with other calibration settings reuses the repack.
    let plan = serde_json::json!({
        "tool": concat!("vesperforge ", env!("CARGO_PKG_VERSION")),
        "source": source,
        "in_place": options.target == Target::InPlace,
        "reuse_engram": options.reuse_engram.as_ref().map(|path| path.display().to_string()),
    });
    hex_sha256(&sha256_bytes(plan.to_string().as_bytes()))
}

fn verify_committed_outputs(
    out: &Path,
    done: &BTreeMap<String, OutputFile>,
    source_shards: &BTreeMap<String, String>,
    log: &mut dyn Write,
) -> Result<(), String> {
    if done.is_empty() {
        return Ok(());
    }
    writeln!(log, "checking {} committed outputs", done.len()).ok();
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    for file in done.values() {
        let path = out.join(&file.path);
        let handle = File::open(&path).map_err(|err| format!("committed output {} is missing or unreadable: {err}", file.path))?;
        let actual_size = handle.metadata().map_err(|err| err.to_string())?.len();
        if actual_size != file.size {
            return Err(format!(
                "committed output {} has size {}, expected {}",
                file.path, actual_size, file.size
            ));
        }
        if !file.sha256.is_empty() {
            let mut hasher = StreamHasher::new();
            let mut offset = 0u64;
            while offset < actual_size {
                let take = ((actual_size - offset) as usize).min(buf.len());
                crate::weight_digest::read_exact_aligned_at(&handle, offset, &mut buf[..take])
                    .map_err(|err| format!("committed output {}: {err}", file.path))?;
                hasher.update(&buf[..take]);
                offset += take as u64;
            }
            if hex_sha256(&hasher.finalize()) != file.sha256 {
                return Err(format!("committed output {} digest does not match the journal", file.path));
            }
        } else {
            let header = read_header(&path)?;
            let parsed = source::parse_header(&file.path, &header, actual_size)?;
            let shard_name = file.path.strip_prefix("engram/").unwrap_or(&file.path);
            if let Some(expected_identity) = source_shards.get(shard_name)
                && parsed.identity != *expected_identity
            {
                return Err(format!("committed output {} header identity does not match the journal", file.path));
            }
        }
    }
    Ok(())
}

fn open_source(options: &Options, work: &Path, gone: &BTreeSet<String>) -> Result<ShardSource, String> {
    let reuse = options.reuse_engram.as_deref();
    Ok(match &options.source {
        Source::Model(path) => ShardSource::Local(LocalDir::open(path, options.target == Target::InPlace, gone, reuse)?),
        Source::Repo { repo, revision } => ShardSource::Hf(HfRepo::open(
            &options.endpoint,
            repo,
            revision,
            options.token.clone(),
            &work.join(".src"),
            options.chunk_bytes,
            reuse,
            options.retry_delay,
        )?),
    })
}

/// Convert a checkpoint as `options` say, resuming an unfinished run of the same target.
pub fn run(options: &Options, log: &mut dyn Write) -> Result<Report, String> {
    let target = match (&options.target, &options.source) {
        (Target::Out(dir), _) => absolute(dir)?,
        // A crash between the two renames of an in-place swap leaves no directory at the
        // target. The journal beside it finishes the swap.
        (Target::InPlace, Source::Model(dir)) if dir.exists() => {
            fs::canonicalize(dir).map_err(|err| format!("{}: {err}", dir.display()))?
        }
        (Target::InPlace, Source::Model(dir)) => absolute(dir)?,
        (Target::InPlace, Source::Repo { .. }) => return Err("--in-place works only with --model".into()),
    };
    if let Source::Model(dir) = &options.source
        && let Target::Out(_) = options.target
        && fs::canonicalize(dir).is_ok_and(|dir| dir == target)
    {
        return Err("--out must differ from --model (use --in-place to replace it)".into());
    }
    let work = journal::work_dir(&target);
    if options.dry_run {
        return dry_run(options, &target, &work, log);
    }
    let _lock = WorkLock::acquire(&work)?;
    let mut journal = Journal::load(&work)?;
    if options.fresh {
        let irreversible = work.join("old").exists()
            || journal.as_ref().is_some_and(|journal| journal.state.has_irreversible_in_place_state(&target));
        if irreversible {
            if options.target == Target::InPlace {
                return Err("this in-place run already deleted or moved source files, so it can only resume (drop --fresh)".into());
            }
            return Err(format!(
                "{} holds an unfinished in-place run that already deleted or moved source files, so --out --fresh cannot discard it (resume it with --in-place instead)",
                work.display()
            ));
        }
        for entry in ["out", ".src", "oqe", journal::JOURNAL] {
            let path = work.join(entry);
            let _ = if path.is_dir() { fs::remove_dir_all(&path) } else { fs::remove_file(&path) };
        }
        journal = None;
    }
    if let Some(journal) = &journal
        && journal.state.phase == Phase::Swapping
    {
        let was_in_place = journal.state.is_in_place(&target);
        if was_in_place != (options.target == Target::InPlace) {
            let mode = if was_in_place { "--in-place" } else { "--out" };
            return Err(format!(
                "{} holds an unfinished {mode} run ready to finish swapping. Resume it with {mode}.",
                work.display()
            ));
        }
        if let Some(recorded) = journal.state.target_path.as_deref()
            && Path::new(recorded) != target
        {
            return Err(format!(
                "{} holds an unfinished run for {recorded}, not {}.",
                work.display(),
                target.display()
            ));
        }
        if !was_in_place {
            let source_matches = match &options.source {
                Source::Model(dir) => fs::canonicalize(dir)
                    .is_ok_and(|canon| journal.state.source == format!("dir:{}", canon.display())),
                Source::Repo { repo, .. } => journal.state.source.starts_with(&format!("hf:{repo}@")),
            };
            if !source_matches {
                return Err(format!(
                    "{} holds an unfinished run of another source ({}). Resume that command or pass --fresh.",
                    work.display(),
                    journal.state.source
                ));
            }
        }
        let report = swap(options, &target, &work, journal)?;
        writeln!(log, "finished {}", target.display()).ok();
        return Ok(report);
    }
    if let Some(journal) = &journal {
        let was_in_place = journal.state.is_in_place(&target);
        if was_in_place != (options.target == Target::InPlace) {
            if journal.state.has_irreversible_in_place_state(&target) {
                return Err(format!(
                    "{} holds an unfinished in-place run ({}) that already deleted source files. Resume it with --in-place.",
                    work.display(),
                    journal.state.source
                ));
            }
            let mode = if was_in_place { "--in-place" } else { "--out" };
            return Err(format!(
                "{} holds an unfinished {mode} run ({}). Resume it with {mode} or pass --fresh.",
                work.display(),
                journal.state.source
            ));
        }
    }
    if options.target != Target::InPlace && target.exists() {
        return Err(format!("{} already exists", target.display()));
    }

    // Shards an in-place run already deleted have every step committed.
    let gone = match (&journal, &options.target) {
        (Some(journal), Target::InPlace) => journal.state.released.clone(),
        _ => BTreeSet::new(),
    };
    let fresh_run = journal.is_none();
    let opened = match open_source(options, &work, &gone) {
        Ok(source) => source,
        Err(err) => {
            if fresh_run {
                let _ = fs::remove_dir_all(&work);
            }
            return Err(err);
        }
    };
    if nemochonk::is_nemochonk_source(&opened) {
        let result = nemochonk::run(options, &target, &work, opened, journal, log);
        if result.is_err() && fresh_run && !work.join(journal::JOURNAL).exists() {
            let _ = fs::remove_dir_all(&work);
        }
        return result;
    }
    if matches!(options.calibration.recipe, Recipe::Oq3h | Recipe::Oq3e) {
        if fresh_run {
            let _ = fs::remove_dir_all(&work);
        }
        return Err("--recipe oq3h and --recipe oq3e require a NemoChonk checkpoint".into());
    }
    let planned = (|| {
        let (steps, _) = deepseek41::plan(opened.config(), opened.shards())?;
        if fresh_run {
            deepseek41::check_upstream(opened.shards())?;
        }
        Ok((opened, steps))
    })();
    let (mut source, steps) = match planned {
        Ok(planned) => planned,
        Err(err) => {
            if fresh_run {
                let _ = fs::remove_dir_all(&work);
            }
            return Err(err);
        }
    };
    let identity = source.identity();
    let config_sha256 = hex_sha256(&sha256_bytes(source.config()));
    let plan = plan_fingerprint(options, &identity);
    let target_mode = if options.target == Target::InPlace { TargetMode::InPlace } else { TargetMode::Out };
    let target_path = target.display().to_string();
    let out = work.join("out");
    let mut journal = match journal {
        Some(journal) => {
            if let Some(recorded) = journal.state.target_path.as_deref()
                && recorded != target_path
            {
                return Err(format!(
                    "{} holds an unfinished run for {recorded}, not {target_path}.",
                    work.display()
                ));
            }
            if journal.state.plan != plan || journal.state.source != identity {
                if journal.state.has_irreversible_in_place_state(&target) {
                    return Err(format!(
                        "{} holds an unfinished in-place run ({}) that already deleted source files. Resume that in-place command instead.",
                        work.display(),
                        journal.state.source
                    ));
                }
                return Err(format!(
                    "{} holds an unfinished run of another plan ({}). Rerun that command or pass --fresh.",
                    work.display(),
                    journal.state.source
                ));
            }
            if journal.state.config_sha256.as_deref().is_some_and(|sha| sha != config_sha256) {
                return Err("source config.json changed since the run started. Pass --fresh.".into());
            }
            for shard in source.shards() {
                if journal.state.source_shards.get(&shard.name) != Some(&shard.identity) {
                    return Err(format!("source shard {} changed since the run started. Pass --fresh.", shard.name));
                }
            }
            verify_committed_outputs(&out, &journal.state.done, &journal.state.source_shards, log)?;
            journal
        }
        None => {
            let state = JournalState {
                version: 1,
                source: identity.clone(),
                target_mode: Some(target_mode),
                target_path: Some(target_path),
                config_sha256: Some(config_sha256),
                plan,
                source_shards: source.shards().iter().map(|shard| (shard.name.clone(), shard.identity.clone())).collect(),
                ..JournalState::default()
            };
            let journal = Journal::new(&work, state);
            journal.save()?;
            journal
        }
    };
    fs::create_dir_all(out.join("engram")).map_err(|err| format!("{}: {err}", out.display()))?;
    let calibration = &options.calibration;
    let settings = match (calibration.recipe, calibration.calib.as_deref()) {
        (recipe @ (Recipe::Oqe | Recipe::Oqh), Some(calib)) => Some(calibrate::Settings {
            recipe,
            calib,
            tokens: calibration.calib_tokens,
            bpw: calibration.bpw,
            verify: calibration.verify,
        }),
        (recipe @ (Recipe::Oqe | Recipe::Oqh), None) => {
            return Err(format!("--recipe {} needs --calib PATH", recipe.as_str()));
        }
        (Recipe::Lossless | Recipe::Oq3h | Recipe::Oq3e, _) => None,
    };
    // A corpus that cannot calibrate stops the run before any source shard is let go.
    if let Some(settings) = &settings {
        calibrate::preflight(&source, &work, &out, settings)?;
    }
    writer::write_atomic(&out.join(journal::INCOMPLETE), b"").map_err(|err| err.to_string())?;
    journal::remove_parts(&out)?;

    let mut repack = Repack {
        options,
        steps: &steps,
        source: &mut source,
        journal: &mut journal,
        work: &work,
        out: &out,
        report: Report { target: target.clone(), ..Report::default() },
    };
    match &settings {
        None => {
            // A calibration that did not finish gives its lossless outputs back first.
            calibrate::abandon(&mut repack, log)?;
            let mut last_step = BTreeMap::new();
            for (index, step) in steps.iter().enumerate() {
                last_step.insert(step.shard.clone(), index);
            }
            for (index, step) in steps.iter().enumerate() {
                if repack.finished(index) {
                    repack.report.steps_skipped += 1;
                } else {
                    repack.run_step(index, log)?;
                }
                if last_step[&step.shard] == index && !repack.journal.state.released.contains(&step.shard) {
                    repack.release(&step.shard)?;
                }
            }
            options.stop.check(&Point::Finalizing)?;
            finalize(repack.source, &out)?;
        }
        Some(settings) => {
            // The calibrated recipes repack each layer when they need it and delete it after.
            calibrate::run(settings, &mut repack, log)?;
            options.stop.check(&Point::Finalizing)?;
        }
    }
    let mut report = repack.report;
    journal.state.phase = Phase::Swapping;
    journal.save()?;
    let swapped = swap(options, &target, &work, &journal)?;
    report.files = swapped.files;
    writeln!(log, "finished {}", target.display()).ok();
    Ok(report)
}

/// Write the index, `config.json` and the extra files, then check the output with the
/// loader's manifest.
fn finalize(source: &ShardSource, out: &Path) -> Result<(), String> {
    copy_extras(source, out)?;
    let mut names: Vec<String> = fs::read_dir(out)
        .map_err(|err| err.to_string())?
        .filter_map(|entry| entry.ok().map(|entry| entry.file_name().to_string_lossy().into_owned()))
        .filter(|name| name.ends_with(".safetensors"))
        .collect();
    names.sort();
    write_index(source, out, &names)
}

/// Copy the extra files (tokenizer, notes, license) of the source into the output.
fn copy_extras(source: &ShardSource, out: &Path) -> Result<(), String> {
    for name in source.extra_files() {
        source.copy_extra(name, &out.join(name))?;
    }
    Ok(())
}

/// Write the index of the shards `names` and `config.json` with the layout of every packed
/// projection, then check the output with the loader's manifest.
fn write_index(source: &ShardSource, out: &Path, names: &[String]) -> Result<(), String> {
    let mut weight_map = BTreeMap::new();
    let mut layouts = deepseek41::Layouts::new();
    let mut rotations = deepseek41::Rotations::new();
    let mut total = 0u64;
    for name in names {
        let path = out.join(name);
        let size = fs::metadata(&path).map_err(|err| err.to_string())?.len();
        let header = source::parse_header(name, &read_header(&path)?, size)?;
        for (tensor, info) in &header.tensors {
            if let Some(other) = weight_map.insert(tensor.clone(), name.clone()) {
                return Err(format!("{tensor} is in both {other} and {name}"));
            }
            total += info.end - info.start;
            if let Some(stem) = tensor.strip_suffix(".scales")
                && let Some(weight) = header.tensors.get(&format!("{stem}.weight"))
                && let (Some(&words), Some(&groups)) = (weight.shape.last(), info.shape.last())
            {
                let layout = match info.dtype.as_str() {
                    "U8" => deepseek41::Layout::mx((words * 32 / (groups * 32)) as u32),
                    "BF16" => deepseek41::Layout::affine((words * 32 / (groups * 64)) as u32),
                    _ => continue,
                };
                layouts.insert(stem.to_owned(), layout);
            }
            // A rotated projection keeps its groups and signs beside its weight.
            if let Some(stem) = tensor.strip_suffix(".oqh_signs")
                && let (Some(weight), Some(scales)) =
                    (header.tensors.get(&format!("{stem}.weight")), header.tensors.get(&format!("{stem}.oqh_scales")))
                && let (Some(&words), Some(&groups), &[_, block]) = (weight.shape.last(), scales.shape.last(), info.shape.as_slice())
            {
                rotations.insert(stem.to_owned(), ((words * 32 / (groups * 64)) as u32, block as u32));
            }
        }
    }
    let index = serde_json::json!({"metadata": {"total_size": total}, "weight_map": weight_map});
    writer::write_atomic(&out.join("model.safetensors.index.json"), &serde_json::to_vec_pretty(&index).map_err(|err| err.to_string())?)
        .map_err(|err| err.to_string())?;
    writer::write_atomic(&out.join("config.json"), &deepseek41::output_config(source.config(), &layouts, &rotations)?)
        .map_err(|err| err.to_string())?;
    for include_mtp in [true, false] {
        crate::deepseek41_loader::DeepSeek41Manifest::inspect(out, include_mtp)
            .map_err(|err| format!("the converted checkpoint fails the loader check: {err}"))?;
    }
    Ok(())
}

fn read_header(path: &Path) -> Result<Vec<u8>, String> {
    use std::os::unix::fs::FileExt;
    let file = File::open(path).map_err(|err| format!("{}: {err}", path.display()))?;
    let size = file.metadata().map_err(|err| err.to_string())?.len();
    let mut len = [0u8; 8];
    file.read_exact_at(&mut len, 0).map_err(|err| err.to_string())?;
    let len = u64::from_le_bytes(len);
    if len == 0 || 8u64.saturating_add(len) > size || len > 100_000_000 {
        return Err(format!("{}: invalid SafeTensors header length", path.display()));
    }
    let mut json = vec![0u8; len as usize];
    file.read_exact_at(&mut json, 8).map_err(|err| err.to_string())?;
    Ok(json)
}

/// Put the checked output in place of the target and record the digests computed while
/// writing. Each rename is idempotent across a crash: a rerun finishes the swap.
fn swap(options: &Options, target: &Path, work: &Path, journal: &Journal) -> Result<Report, String> {
    let out = work.join("out");
    let old = work.join("old");
    let parent = target.parent().unwrap_or(Path::new("/"));
    let io = |err: std::io::Error| err.to_string();
    if out.exists() {
        let _ = fs::remove_file(out.join(journal::INCOMPLETE));
        writer::sync_dir(&out).map_err(io)?;
        if journal.state.is_in_place(target) && target.exists() {
            fs::rename(target, &old).map_err(io)?;
            writer::sync_dir(parent).map_err(io)?;
            options.stop.check(&Point::Swapping)?;
        }
        fs::rename(&out, target).map_err(|err| format!("{}: {err}", target.display()))?;
        writer::sync_dir(parent).map_err(io)?;
    }
    if old.exists() {
        fs::remove_dir_all(&old).map_err(io)?;
    }
    let mut report = Report { target: target.to_path_buf(), ..Report::default() };
    let mut files = Vec::new();
    for file in journal.state.done.values() {
        let path = target.join(&file.path);
        let handle = File::open(&path).map_err(|err| format!("{}: {err}", path.display()))?;
        report.files.insert(file.path.clone(), (file.size, parse_hex(&file.sha256)));
        if let Some((start, digest)) = &file.payload
            && let Some(digest) = parse_hex(digest)
        {
            files.push((handle, *start, file.size, digest));
        }
    }
    let regions: Vec<_> = files.iter().map(|(file, start, end, digest)| (file, *start, *end, *digest)).collect();
    crate::weight_digest::remember_digests(&regions, options.digest_cache.as_deref()).map_err(io)?;
    fs::remove_dir_all(work).map_err(|err| format!("{}: {err}", work.display()))?;
    Ok(report)
}

fn parse_hex(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, pair) in hex.as_bytes().chunks(2).enumerate() {
        out[i] = u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()?;
    }
    Some(out)
}

fn dry_run(options: &Options, target: &Path, work: &Path, log: &mut dyn Write) -> Result<Report, String> {
    let scratch = std::env::temp_dir().join(format!("vf-quantize-dry-{}", std::process::id()));
    let source = open_source(options, &scratch, &BTreeSet::new())?;
    if nemochonk::is_nemochonk_source(&source) {
        return nemochonk::dry_run(options, target, work, source, log);
    }
    if matches!(options.calibration.recipe, Recipe::Oq3h | Recipe::Oq3e) {
        return Err("--recipe oq3h and --recipe oq3e require a NemoChonk checkpoint".into());
    }
    let (steps, layouts) = deepseek41::plan(source.config(), source.shards())?;
    deepseek41::check_upstream(source.shards())?;
    let fetched = matches!(source, ShardSource::Hf(_));
    let consume = options.target == Target::InPlace;
    let sizes: BTreeMap<&str, u64> = source.shards().iter().map(|shard| (shard.name.as_str(), shard.size)).collect();
    let source_bytes: u64 = sizes.values().sum();
    let engram: BTreeSet<&str> = source
        .shards()
        .iter()
        .filter(|shard| deepseek41::is_engram_shard(shard))
        .map(|shard| shard.name.as_str())
        .collect();
    let reused: BTreeSet<&str> = source
        .shards()
        .iter()
        .filter(|shard| source.is_reused(&shard.name))
        .map(|shard| shard.name.as_str())
        .collect();
    let baseline = if fetched { 0 } else { source_bytes };
    let (peak, output_bytes) = simulate_lossless_disk(&steps, &sizes, &engram, &reused, baseline, fetched, consume);
    writeln!(log, "source: {} ({} shards, {})", source.identity(), sizes.len(), gib(source_bytes)).ok();
    writeln!(log, "target: {}", target.display()).ok();
    writeln!(log, "work directory: {}", work.display()).ok();
    if fetched {
        let reused_bytes: u64 = reused.iter().map(|shard| sizes[shard]).sum();
        let fetch_bytes = source_bytes.saturating_sub(reused_bytes);
        if reused_bytes > 0 {
            writeln!(
                log,
                "fetch: {} once, in {} range requests (reusing {} of engram/)",
                gib(fetch_bytes),
                fetch_bytes.div_ceil(options.chunk_bytes),
                gib(reused_bytes)
            )
            .ok();
        } else {
            writeln!(log, "fetch: {} once, in {} range requests", gib(fetch_bytes), fetch_bytes.div_ceil(options.chunk_bytes)).ok();
        }
    }
    writeln!(log, "recipe: lossless repack ({} MXFP8 and {} MXFP4 projections)",
        layouts.values().filter(|layout| layout.bits == 8).count(),
        layouts.values().filter(|layout| layout.bits == 4).count()).ok();
    if options.calibration.recipe != Recipe::Lossless {
        let layers = serde_json::from_slice::<serde_json::Value>(source.config())
            .ok()
            .and_then(|config| {
                config["text_config"]["num_hidden_layers"].as_u64().or_else(|| config["num_hidden_layers"].as_u64())
            })
            .unwrap_or(0) as usize;
        writeln!(log, "then {}: up to {} calibration tokens, {} bits per routed expert weight, 3-bit gate and up in {} of {layers} layers{}",
            options.calibration.recipe.as_str(), options.calibration.calib_tokens, options.calibration.bpw,
            calibrate::kept_layers(options.calibration.bpw, layers),
            if options.calibration.verify { ", verified" } else { "" }).ok();
        let disk = calibrate::streamed_disk(&steps, &sizes, &engram, &reused, baseline, fetched, consume,
            options.calibration.calib_tokens, options.calibration.bpw);
        writeln!(log, "calibration disk: the lossless shards of each layer arrive when the layer needs them and go once it is done").ok();
        writeln!(log, "calibration windows: {} of {} tokens, states about {} (one layer at a time)",
            disk.windows, disk.window_tokens, gib(disk.states)).ok();
        writeln!(log, "calibrated layers: about {}", gib(disk.calibrated)).ok();
        writeln!(log, "calibration peak extra disk: about {} (volume free: {})", gib(disk.peak.saturating_sub(baseline)),
            journal::free_bytes(target.parent().unwrap_or(Path::new("/"))).map(gib).unwrap_or_else(|err| err)).ok();
    }
    writeln!(log, "output: {} ({} in engram/)", gib(output_bytes),
        gib(steps.iter().filter(|step| step.kind == StepKind::Engram).map(|step| step.bytes).sum())).ok();
    if options.calibration.recipe == Recipe::Lossless {
        writeln!(log, "peak extra disk: {} (volume free: {})", gib(peak.saturating_sub(baseline)),
            journal::free_bytes(target.parent().unwrap_or(Path::new("/"))).map(gib).unwrap_or_else(|err| err)).ok();
    }
    writeln!(log, "memory: about {} of buffers", gib(3 * CHUNK_BYTES)).ok();
    for (index, step) in steps.iter().enumerate() {
        let kind = match step.kind {
            StepKind::Text => "text",
            StepKind::Vision => "vision",
            StepKind::Engram => {
                if reused.contains(step.shard.as_str()) {
                    "engram (reuse)"
                } else if consume {
                    "engram (move)"
                } else if fetched {
                    "engram (fetch)"
                } else {
                    "engram (clone)"
                }
            }
        };
        writeln!(log, "  {:>3}. {} <- {} [{kind}, {}]", index + 1, step.output, step.shard, gib(step.bytes)).ok();
    }
    Ok(Report { target: target.to_path_buf(), ..Report::default() })
}

fn simulate_lossless_disk(
    steps: &[deepseek41::Step],
    sizes: &BTreeMap<&str, u64>,
    engram: &BTreeSet<&str>,
    reused: &BTreeSet<&str>,
    baseline: u64,
    fetched: bool,
    consume: bool,
) -> (u64, u64) {
    // Simulate the disk use: live source copies plus outputs, against what is there now.
    let mut live = baseline;
    let mut peak = live;
    let mut started = BTreeSet::new();
    let mut last = BTreeMap::new();
    for (index, step) in steps.iter().enumerate() {
        last.insert(step.shard.as_str(), index);
    }
    let mut output_bytes = 0;
    for (index, step) in steps.iter().enumerate() {
        let is_reused = reused.contains(step.shard.as_str());
        if fetched && !is_reused && started.insert(step.shard.as_str()) {
            live += sizes[step.shard.as_str()];
        }
        if step.kind != StepKind::Engram {
            live += step.bytes;
            output_bytes += step.bytes;
        } else {
            output_bytes += step.bytes;
        }
        peak = peak.max(live);
        let engram_shard = engram.contains(step.shard.as_str());
        if last[step.shard.as_str()] == index && !engram_shard && !is_reused && (fetched || consume) {
            live -= sizes[step.shard.as_str()];
        }
    }
    (peak, output_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulate_lossless_disk_excludes_reused_engram_from_hf_peak() {
        const GIB: u64 = 1 << 30;
        let step = |shard: &str, output: &str, kind: StepKind, bytes: u64| deepseek41::Step {
            shard: shard.into(),
            output: output.into(),
            kind,
            bytes,
            tensors: Vec::new(),
        };
        let steps = vec![
            step("text.safetensors", "text.safetensors", StepKind::Text, 20 * GIB),
            step("engram-0.safetensors", "engram/engram-0.safetensors", StepKind::Engram, 189 * GIB),
        ];
        let sizes = BTreeMap::from([("text.safetensors", 20 * GIB), ("engram-0.safetensors", 189 * GIB)]);
        let engram = BTreeSet::from(["engram-0.safetensors"]);
        let empty = BTreeSet::new();
        let reused = BTreeSet::from(["engram-0.safetensors"]);

        let (plain_peak, plain_out) = simulate_lossless_disk(&steps, &sizes, &engram, &empty, 0, true, false);
        let (reused_peak, reused_out) = simulate_lossless_disk(&steps, &sizes, &engram, &reused, 0, true, false);
        assert_eq!(plain_out, 209 * GIB);
        assert_eq!(reused_out, 209 * GIB);
        assert_eq!(plain_peak, 209 * GIB);
        assert_eq!(reused_peak, 40 * GIB);
    }
}
