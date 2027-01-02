//! Isolated workspaces and Git views of a workspace. It runs `git` as a child process and links
//! no Git library.
//!
//! An isolated workspace lives in its own directory `dir` in the data directory. In a Git
//! repository it is a detached worktree in `dir/root` that shares the object store, so neither
//! `.git/objects` nor ignored build output such as `target/` is copied. Uncommitted changes and
//! untracked files of the source are carried into the worktree and committed there as its base,
//! so the base is the source exactly as it was and the main worktree is never written. Outside
//! Git it is a `base` and a `root` copy, cloned on file systems that clone and otherwise copied
//! only below `COPY_LIMIT`. A record in `dir` names what was made, and removal touches only that:
//! it never prunes other worktrees of the repository.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read as _, Write as _};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use vf_harness_proto::workspace::{
    ApplyPatchResult, GitDiffHunk, GitDiffLine, GitDiffView, GitFileDiff, GitFileStatus,
    GitLineKind, IsolationKind, WorktreeInfo,
};

use super::KernelError;

/// Largest workspace or set of untracked files that is copied byte by byte.
pub(in crate::kernel) const COPY_LIMIT: u64 = 256 * 1024 * 1024;
/// Lines one file keeps in a diff view.
const FILE_LINES: usize = 400;
/// Bytes of line text one diff view keeps.
const VIEW_BYTES: usize = 512 * 1024;
/// An untracked file larger than this counts as binary in a diff view.
use vf_harness_proto::limits::MAX_WORKSPACE_TEXT_BYTES as TEXT_LIMIT;
const RECORD: &str = "isolation.json";

/// What an isolated workspace directory holds.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(in crate::kernel) struct Record {
    pub kind: IsolationKind,
    pub source: PathBuf,
    /// The directory the session works in.
    pub root: PathBuf,
    /// The worktree directory, the repository top of `root`.
    #[serde(default)]
    pub worktree: Option<PathBuf>,
    /// The worktree's own Git directory inside the source repository.
    #[serde(default)]
    pub admin: Option<PathBuf>,
    #[serde(default)]
    pub base: Option<String>,
    /// The branch the source had checked out, or `worktree` for a detached source.
    #[serde(default)]
    pub label: Option<String>,
}

impl Record {
    pub fn info(&self) -> WorktreeInfo {
        WorktreeInfo {
            kind: self.kind,
            root: self.root.to_string_lossy().into_owned(),
            source: self.source.to_string_lossy().into_owned(),
            base: self.base.clone(),
            source_label: self.label.clone(),
        }
    }

    /// The baseline directory of an `IsolationKind::Copy` workspace, beside `root`.
    pub fn base_dir(&self) -> Option<PathBuf> {
        (self.kind == IsolationKind::Copy)
            .then(|| self.root.parent().map(|dir| dir.join("base")))
            .flatten()
    }
}

/// Reads the record of `dir`, or `None` when `dir` holds no isolated workspace.
pub(in crate::kernel) fn record(dir: &Path) -> Result<Option<Record>, KernelError> {
    match fs::read(dir.join(RECORD)) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|err| KernelError::Invalid(format!("bad isolation record: {err}"))),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err.into()),
    }
}

const WORKSPACE_OVERLAP: KernelError = KernelError::Rejected {
    code: "workspace_overlap",
    message: "Choose a project folder, not /, your home or a Vesperforge data folder",
};

/// Validates and canonicalizes a workspace directory path.
///
/// Rejects nonexistent paths, non-directories, filesystem root, `$HOME`, the data directory
/// (in both directions), `$VESPERFORGE_HOME` itself, and internal subdirectories
/// (`state`, `models`, `cache`, `logs`) while allowing `$VESPERFORGE_HOME/workspace` and normal
/// project folders.
pub fn validate_workspace(
    vesperforge_home: Option<&Path>,
    data_dir: Option<&Path>,
    raw: &Path,
) -> Result<PathBuf, KernelError> {
    let home = super::home::user_home();
    validate_workspace_with_home(home.as_deref(), vesperforge_home, data_dir, raw)
}

pub(crate) fn validate_workspace_with_home(
    home: Option<&Path>,
    vesperforge_home: Option<&Path>,
    data_dir: Option<&Path>,
    raw: &Path,
) -> Result<PathBuf, KernelError> {
    let expanded =
        super::home::expand_tilde_with_home(raw, home).map_err(KernelError::Invalid)?;
    let meta = match fs::metadata(&expanded) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(KernelError::Invalid(format!(
                "No such directory: {}",
                expanded.display()
            )));
        }
        Err(err) => {
            return Err(KernelError::Invalid(format!(
                "Cannot access directory: {}: {err}",
                expanded.display()
            )));
        }
    };
    if !meta.is_dir() {
        return Err(KernelError::Invalid(format!(
            "Not a directory: {}",
            expanded.display()
        )));
    }
    let canon = fs::canonicalize(&expanded).map_err(|err| {
        KernelError::Invalid(format!(
            "Cannot access directory: {}: {err}",
            expanded.display()
        ))
    })?;

    if canon.parent().is_none() {
        return Err(WORKSPACE_OVERLAP);
    }
    if let Some(home_dir) = home {
        let home_canon = fs::canonicalize(home_dir).unwrap_or_else(|_| home_dir.to_path_buf());
        if canon == home_canon {
            return Err(WORKSPACE_OVERLAP);
        }
    }
    if let Some(data) = data_dir {
        let data_canon = fs::canonicalize(data).unwrap_or_else(|_| data.to_path_buf());
        if data_canon.starts_with(&canon) || canon.starts_with(&data_canon) {
            return Err(WORKSPACE_OVERLAP);
        }
    }
    if let Some(vf_home) = vesperforge_home {
        let vf_canon = fs::canonicalize(vf_home).unwrap_or_else(|_| vf_home.to_path_buf());
        if canon == vf_canon {
            return Err(WORKSPACE_OVERLAP);
        }
        for reserved in ["state", "models", "cache", "logs"] {
            let blocked = vf_canon.join(reserved);
            let blocked_canon = fs::canonicalize(&blocked).unwrap_or(blocked);
            if canon.starts_with(&blocked_canon) {
                return Err(WORKSPACE_OVERLAP);
            }
        }
    }
    Ok(canon)
}

const GIT_ENV_REMOVE: &[&str] = &[
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_PREFIX",
    "GIT_CEILING_DIRECTORIES",
    "GIT_CONFIG",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_PARAMETERS",
    "GIT_EXEC_PATH",
    "GIT_SSH",
    "GIT_SSH_COMMAND",
    "GIT_ASKPASS",
    "SSH_ASKPASS",
];

fn contains_ascii_case_insensitive(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|win| win.eq_ignore_ascii_case(needle))
}

fn clear_git_config_env(cmd: &mut Command) {
    for var in GIT_ENV_REMOVE {
        cmd.env_remove(var);
    }
    for (key, _) in std::env::vars_os() {
        if let Some(name) = key.to_str()
            && (name.starts_with("GIT_CONFIG_KEY_") || name.starts_with("GIT_CONFIG_VALUE_"))
        {
            cmd.env_remove(&key);
        }
    }
}

/// Finds the verified workspace repository top and its sandbox-writable local config files.
fn find_verified_repo(dir: &Path) -> Option<(PathBuf, Vec<PathBuf>)> {
    let canon = dir.canonicalize().ok()?;
    for ancestor in canon.ancestors() {
        let dot_git = ancestor.join(".git");
        let Ok(meta) = fs::metadata(&dot_git) else {
            continue;
        };
        let real_git = dot_git.canonicalize().unwrap_or(dot_git);
        if meta.is_dir() {
            return Some((ancestor.to_owned(), vec![real_git.join("config")]));
        }
        if meta.is_file() {
            if let Some(admin) = admin_of(ancestor) {
                let mut files = vec![admin.join("config"), admin.join("config.worktree")];
                if let Ok(common_text) = fs::read_to_string(admin.join("commondir")) {
                    let common = normalize(&admin.join(common_text.trim()));
                    files.push(common.join("config"));
                }
                return Some((ancestor.to_owned(), files));
            }
        }
        break;
    }
    None
}

/// Scans only repository-local config (with `--local --includes`, ignoring global/system config)
/// for `filter.*` / `diff.*` drivers and returns `(key, value)` pairs to neutralize them via
/// `GIT_CONFIG_COUNT`/`KEY_n`/`VALUE_n` (immune to `=` inside subsection names).
fn neutralize_local_drivers(dir: &Path, config_files: &[PathBuf]) -> Vec<(String, String)> {
    let mut needs_scan = false;
    for path in config_files {
        if let Ok(bytes) = fs::read(path)
            && (contains_ascii_case_insensitive(&bytes, b"filter")
                || contains_ascii_case_insensitive(&bytes, b"diff")
                || contains_ascii_case_insensitive(&bytes, b"include"))
        {
            needs_scan = true;
            break;
        }
    }
    if !needs_scan {
        return Vec::new();
    }
    let mut probe = Command::new("git");
    probe
        .arg("--no-pager")
        .arg("-C")
        .arg(dir)
        .args([
            "config",
            "--includes",
            "--name-only",
            "-z",
            "--get-regexp",
            r"^(filter\..*\.(clean|smudge|process|required)|diff\..*\.(command|textconv))$",
        ])
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_TERMINAL_PROMPT", "0")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    clear_git_config_env(&mut probe);
    let Ok(out) = probe.output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let mut overrides = Vec::new();
    for key in fields(&out.stdout) {
        let value = if key.ends_with(".required") {
            "false".to_owned()
        } else {
            String::new()
        };
        overrides.push((key, value));
    }
    overrides
}

fn git(dir: &Path) -> Command {
    let verified = find_verified_repo(dir);
    let mut cmd = Command::new("git");
    cmd.current_dir(dir)
        .args([
            "--no-pager",
            "--literal-pathspecs",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.pager=cat",
            "-c",
            "core.editor=false",
            "-c",
            "core.sshCommand=false",
            "-c",
            "core.gitProxy=none",
            "-c",
            "protocol.allow=never",
            "-c",
            "core.quotePath=false",
            "-c",
            "worktree.useRelativePaths=false",
            "-c",
            "commit.gpgSign=false",
            "-c",
            "user.name=workspace",
            "-c",
            "user.email=workspace@localhost",
        ])
        .env("GIT_OPTIONAL_LOCKS", "0")
        .env("GIT_TERMINAL_PROMPT", "0")
        .stdin(Stdio::null());
    clear_git_config_env(&mut cmd);
    if let Some((verified_top, config_files)) = &verified {
        cmd.env("GIT_WORK_TREE", verified_top);
        let overrides = neutralize_local_drivers(dir, config_files);
        if !overrides.is_empty() {
            cmd.env("GIT_CONFIG_COUNT", overrides.len().to_string());
            for (idx, (key, value)) in overrides.into_iter().enumerate() {
                cmd.env(format!("GIT_CONFIG_KEY_{idx}"), key);
                cmd.env(format!("GIT_CONFIG_VALUE_{idx}"), value);
            }
        }
    }
    cmd
}

fn failed(what: &str, stderr: &[u8]) -> KernelError {
    let text = String::from_utf8_lossy(stderr);
    KernelError::Io(std::io::Error::other(format!(
        "git {what} failed: {}",
        text.trim()
    )))
}

/// Runs `cmd` and returns its output, feeding `input` when given.
fn run(cmd: &mut Command, what: &str, input: Option<&[u8]>) -> Result<Vec<u8>, KernelError> {
    let out = output(cmd, input)?;
    if !out.status.success() {
        return Err(failed(what, &out.stderr));
    }
    Ok(out.stdout)
}

fn output(cmd: &mut Command, input: Option<&[u8]>) -> Result<std::process::Output, KernelError> {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    if input.is_some() {
        cmd.stdin(Stdio::piped());
    }
    let mut child = cmd.spawn()?;
    let Some(input) = input else {
        return Ok(child.wait_with_output()?);
    };
    let mut stdin = child.stdin.take().expect("stdin is piped");
    std::thread::scope(|scope| -> Result<std::process::Output, KernelError> {
        // Write and read at once, so a child that answers before it reads all input never
        // blocks on a full pipe. Dropping the handle closes its input.
        let writer = scope.spawn(move || stdin.write_all(input));
        let out = child.wait_with_output()?;
        writer
            .join()
            .map_err(|_| std::io::Error::other("stdin writer panicked"))??;
        Ok(out)
    })
}

/// Runs `cmd` and keeps at most `cap` bytes of its output. Returns whether output was cut, in
/// which case the child is stopped.
fn run_capped(cmd: &mut Command, what: &str, cap: usize) -> Result<(Vec<u8>, bool), KernelError> {
    let mut child = cmd.stdout(Stdio::piped()).stderr(Stdio::null()).spawn()?;
    let mut stdout = child.stdout.take().expect("stdout is piped");
    let mut out = Vec::new();
    let read = (&mut stdout).take(cap as u64 + 1).read_to_end(&mut out);
    if read.is_err() || out.len() > cap {
        let _ = child.kill();
        let _ = child.wait();
        read?;
        out.truncate(cap);
        return Ok((out, true));
    }
    drop(stdout);
    if !child.wait()?.success() {
        return Err(failed(what, b""));
    }
    Ok((out, false))
}

/// A Git working tree that holds a directory: its top and the directory relative to it, which
/// is empty or ends with `/`.
struct Repo {
    top: PathBuf,
    prefix: String,
}

fn repo_of(dir: &Path) -> Option<Repo> {
    let out = git(dir)
        .args(["rev-parse", "--show-toplevel", "--show-prefix"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let mut lines = text.lines();
    let top = PathBuf::from(lines.next()?);
    let prefix = lines.next().unwrap_or_default().to_owned();
    Some(Repo { top, prefix })
}

/// The commit `rev` names, or `None` when it names none, as in a repository without commits.
fn commit(dir: &Path, rev: &str) -> Option<String> {
    let out = git(dir)
        .args([
            "rev-parse",
            "--verify",
            "--quiet",
            &format!("{rev}^{{commit}}"),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

/// Splits NUL separated output into strings.
fn fields(bytes: &[u8]) -> Vec<String> {
    bytes
        .split(|b| *b == 0)
        .filter(|field| !field.is_empty())
        .map(|field| String::from_utf8_lossy(field).into_owned())
        .collect()
}

/// A relative path that stays below its root: no root, no `..` and not empty.
pub(in crate::kernel) fn safe_rel(path: &str) -> bool {
    let path = Path::new(path);
    !path.as_os_str().is_empty()
        && path
            .components()
            .all(|part| matches!(part, Component::Normal(_) | Component::CurDir))
}

/// Joins `rel` below `root` when `rel` is safe and no link on the way leads out of `root`. The
/// last component may be a link: it is never followed.
pub(in crate::kernel) fn join_inside(root: &Path, rel: &str) -> Option<PathBuf> {
    if !safe_rel(rel) {
        return None;
    }
    let path = root.join(rel);
    let parent = path.parent()?.canonicalize().ok()?;
    parent.starts_with(root).then_some(path)
}

/// Makes an isolated workspace of `source` in `dir`, which must not exist, and returns its
/// record. On failure it removes what it made.
pub(in crate::kernel) fn isolate(source: &Path, dir: &Path) -> Result<Record, KernelError> {
    let parent = dir.parent().ok_or_else(|| KernelError::Invalid("an isolated workspace needs a parent".into()))?;
    let source = &source.canonicalize()?;
    fs::create_dir_all(parent)?;
    let name = dir.file_name().ok_or_else(|| KernelError::Invalid("an isolated workspace needs a name".into()))?;
    let dir = parent.canonicalize()?.join(name);
    if let Some(seed) = prepare_clean_seed(source, dir.parent().unwrap())? {
        let made = (|| -> Result<Record, KernelError> {
            let template = sample_and_prepare_template(seed, &dir)?;
            if let Some(first) = template.first_record.clone() {
                materialize_batch_members(&template, &[], None)?;
                return Ok(first);
            }
            Ok(materialize_batch_members(&template, std::slice::from_ref(&dir), None)?.remove(0))
        })();
        if made.is_err() { let _ = remove(&dir); }
        return made;
    }
    isolate_plain_copy(source, source, &dir)
}

pub(in crate::kernel) fn isolate_plain_copy(source: &Path, from: &Path, dir: &Path) -> Result<Record, KernelError> {
    let parent = dir.parent().ok_or_else(|| KernelError::Invalid("an isolated workspace needs a parent".into()))?;
    let name = dir.file_name().ok_or_else(|| KernelError::Invalid("an isolated workspace needs a name".into()))?;
    let staging = parent.join(format!(".{}.partial", name.to_string_lossy()));
    if staging.exists() { fs::remove_dir_all(&staging)?; }
    let made = (|| -> Result<Record, KernelError> {
        fs::create_dir(&staging)?;
        copy_workspace(from, &staging.join("base"))?;
        copy_workspace(&staging.join("base"), &staging.join("root"))?;
        let record = Record {
            kind: IsolationKind::Copy, source: source.to_owned(), root: dir.join("root"),
            worktree: None, admin: None, base: None, label: None,
        };
        write_record(&staging, &record)?;
        fs::rename(&staging, dir)?;
        Ok(record)
    })();
    if made.is_err() { let _ = fs::remove_dir_all(&staging); }
    made
}

fn io_json(err: serde_json::Error) -> KernelError {
    KernelError::Io(std::io::Error::other(err))
}

const SEEDS_DIR: &str = ".seeds";
const SEED_KEEP_GENS: usize = 4;
const SEED_TMP_TTL: Duration = Duration::from_secs(3600);
const SEED_PRUNE_GRACE: Duration = Duration::from_secs(600);

/// A clean repository checkout seed stored on the same volume as member copies.
pub(in crate::kernel) struct PreparedSeed {
    source: PathBuf, repo_top: PathBuf, prefix: String, label: String,
    head: String, tree: PathBuf, index: PathBuf, copies_dir: PathBuf,
}

/// Template materialized once for a batch of member copies.
pub(in crate::kernel) struct BatchTemplate {
    source: PathBuf, repo_top: PathBuf, prefix: String, label: String,
    base_oid: String, template_tree: PathBuf, template_index: PathBuf,
    pub first_record: Option<Record>,
}

fn sha256_hex16(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(16);
    for b in &digest[..8] { let _ = write!(out, "{b:02x}"); }
    out
}

fn checkout_fingerprint(repo_top: &Path) -> String {
    let mut vals: BTreeMap<String, String> = BTreeMap::new();
    if let Ok(out) = git(repo_top)
        .args(["config", "--includes", "--get-regexp", r"^(core\.autocrlf|core\.eol|core\.symlinks)$"])
        .stdout(Stdio::piped()).stderr(Stdio::null()).output()
        && out.status.success()
    {
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            if let Some((k, v)) = line.split_once(' ') {
                vals.insert(k.to_ascii_lowercase(), v.trim().to_ascii_lowercase());
            }
        }
    }
    let g = |k| vals.get(k).map(String::as_str).unwrap_or("");
    sha256_hex16(format!("a={};e={};s={}", g("core.autocrlf"), g("core.eol"), g("core.symlinks")).as_bytes())
}

fn seed_last_used(seed_dir: &Path) -> SystemTime {
    let dir_t = fs::metadata(seed_dir).and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
    let mark_t = fs::metadata(seed_dir.join(".used")).and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
    dir_t.max(mark_t)
}

fn cleanup_and_prune_seeds(seeds_root: &Path, repo_seeds: &Path, keep: Option<&Path>) {
    let now = SystemTime::now();
    for dir in [seeds_root, repo_seeds] {
        if let Ok(entries) = fs::read_dir(dir) {
            for e in entries.flatten() {
                if e.file_name().to_string_lossy().starts_with(".tmp-")
                    && e.metadata().and_then(|m| m.modified())
                        .is_ok_and(|t| now.duration_since(t).unwrap_or_default() > SEED_TMP_TTL)
                {
                    let _ = remove_entry(&e.path());
                }
            }
        }
    }
    let Some(keep) = keep else { return; };
    let Ok(entries) = fs::read_dir(repo_seeds) else { return; };
    let mut others: Vec<_> = entries.flatten().filter_map(|e| {
        let p = e.path();
        if p == keep || e.file_name().to_string_lossy().starts_with('.') { return None; }
        Some((seed_last_used(&p), p))
    }).collect();
    others.sort_by(|a, b| b.0.cmp(&a.0));
    for (used, old) in others.into_iter().skip(SEED_KEEP_GENS.saturating_sub(1)) {
        if now.duration_since(used).unwrap_or_default() > SEED_PRUNE_GRACE {
            let _ = fs::remove_dir_all(old);
        }
    }
}

fn seed_is_ready(seed_dir: &Path) -> bool { seed_dir.join("tree").is_dir() && seed_dir.join("index").is_file() }

/// Ensures a clean checkout seed exists under `<copies_dir>/.seeds/<repo_common_hash>/<oid>-<fp16>`.
pub(in crate::kernel) fn prepare_clean_seed(source: &Path, copies_dir: &Path) -> Result<Option<PreparedSeed>, KernelError> {
    let source = source.canonicalize()?;
    let Some(repo) = repo_of(&source) else { return Ok(None); };
    let Some(info) = git(&repo.top)
        .args(["rev-parse", "--path-format=absolute", "--git-common-dir", "--verify", "HEAD^{commit}"])
        .stdout(Stdio::piped()).stderr(Stdio::null()).output().ok().filter(|o| o.status.success()) else { return Ok(None); };
    let info_text = String::from_utf8_lossy(&info.stdout);
    let mut lines = info_text.lines();
    let (Some(common_str), Some(head_str)) = (lines.next(), lines.next()) else { return Ok(None); };
    let common = PathBuf::from(common_str.trim());
    let common = common.canonicalize().unwrap_or(common);
    let head = head_str.trim().to_owned();
    let (repo_hash, fp16) = (sha256_hex16(common.as_os_str().as_encoded_bytes()), checkout_fingerprint(&repo.top));

    fs::create_dir_all(copies_dir)?;
    let copies_dir = copies_dir.canonicalize()?;
    let seeds_root = copies_dir.join(SEEDS_DIR);
    let repo_seeds = seeds_root.join(&repo_hash);
    cleanup_and_prune_seeds(&seeds_root, &repo_seeds, None);

    let seed_dir = repo_seeds.join(format!("{head}-{fp16}"));
    if seed_is_ready(&seed_dir) {
        let _ = fs::write(seed_dir.join(".used"), b"");
    } else {
        fs::create_dir_all(&repo_seeds)?;
        let tmp = repo_seeds.join(format!(".tmp-{}", uuid::Uuid::now_v7()));
        let build = (|| -> Result<(), KernelError> {
            fs::create_dir(&tmp)?;
            let wt = tmp.join("wt");
            run(git(&repo.top).args(["worktree", "add", "--quiet", "--no-checkout", "--detach"]).arg(&wt).arg(&head), "worktree add", None)?;
            let admin = admin_of(&wt).ok_or_else(|| failed("worktree add", b"missing worktree admin dir"))?;
            let checkout = (|| -> Result<(), KernelError> {
                run(git(&wt).args(["checkout", "-f", "-q", "HEAD"]), "checkout", None)?;
                fs::copy(admin.join("index"), tmp.join("index"))?;
                Ok(())
            })();
            if owns(&admin, &wt) { let _ = fs::remove_dir_all(&admin); }
            let _ = fs::remove_file(wt.join(".git"));
            checkout?;
            fs::rename(&wt, tmp.join("tree"))?;
            Ok(())
        })();
        if let Err(err) = build { let _ = fs::remove_dir_all(&tmp); return Err(err); }
        match fs::rename(&tmp, &seed_dir) {
            Ok(()) => cleanup_and_prune_seeds(&seeds_root, &repo_seeds, Some(&seed_dir)),
            Err(_) if seed_is_ready(&seed_dir) => { let _ = fs::remove_dir_all(&tmp); }
            Err(err) => { let _ = fs::remove_dir_all(&tmp); return Err(err.into()); }
        }
    }
    Ok(Some(PreparedSeed {
        source, label: branch_of(&repo.top), repo_top: repo.top, prefix: repo.prefix,
        head, tree: seed_dir.join("tree"), index: seed_dir.join("index"), copies_dir,
    }))
}

fn write_record(dir: &Path, record: &Record) -> Result<(), KernelError> {
    Ok(fs::write(dir.join(RECORD), serde_json::to_vec(record).map_err(io_json)?)?)
}

fn register_worktree(
    source: &Path, repo_top: &Path, prefix: &str, label: &str,
    dir: &Path, oid: &str, base: Option<String>,
) -> Result<(Record, PathBuf, PathBuf), KernelError> {
    fs::create_dir(dir)?;
    let dir = dir.canonicalize()?;
    let tree = dir.join("root");
    let root = if prefix.is_empty() { tree.clone() } else { tree.join(prefix.trim_end_matches('/')) };
    let mut record = Record {
        kind: IsolationKind::Worktree, source: source.to_owned(), root,
        worktree: Some(tree.clone()), admin: None, base, label: Some(label.to_owned()),
    };
    run(git(repo_top).args(["worktree", "add", "--quiet", "--no-checkout", "--detach"]).arg(&tree).arg(oid), "worktree add", None)?;
    let admin = admin_of(&tree).ok_or_else(|| failed("worktree add", b"missing worktree gitdir"))?;
    record.admin = Some(admin.clone());
    write_record(&dir, &record)?;
    Ok((record, tree, admin))
}

/// Samples dirty state once under the caller's writer lease and builds a shared template.
pub(in crate::kernel) fn sample_and_prepare_template(mut seed: PreparedSeed, first_dir: &Path) -> Result<BatchTemplate, KernelError> {
    if let Some(cur) = commit(&seed.repo_top, "HEAD") && cur != seed.head
        && let Some(refreshed) = prepare_clean_seed(&seed.source, &seed.copies_dir)?
    {
        seed = refreshed;
    }
    let status = fields(&run(git(&seed.repo_top).args([
        "diff", "HEAD", "--name-status", "-z", "--no-renames", "--no-ext-diff", "--no-textconv", "--ignore-submodules=all",
    ]), "diff", None)?);
    let (mut deleted, mut overlay) = (Vec::new(), Vec::new());
    for pair in status.chunks(2) {
        let [code, rel] = pair else { continue };
        if !safe_rel(rel) { return Err(KernelError::Invalid(format!("unsafe changed path {rel}"))); }
        if code.as_bytes().first() == Some(&b'D') { deleted.push(rel.clone()); } else { overlay.push(rel.clone()); }
    }
    let untracked: Vec<String> = fields(&run(git(&seed.repo_top).args(["ls-files", "--others", "--exclude-standard", "-z"]), "ls-files", None)?)
        .into_iter().filter(|p| !p.ends_with('/')).collect();
    let mut untracked_bytes = 0u64;
    for rel in &untracked {
        if !safe_rel(rel) { return Err(KernelError::Invalid(format!("unsafe untracked path {rel}"))); }
        untracked_bytes += fs::symlink_metadata(seed.repo_top.join(rel)).map_or(0, |m| m.len());
    }
    if untracked_bytes > COPY_LIMIT { return Err(too_large()); }
    if deleted.is_empty() && overlay.is_empty() && untracked.is_empty() {
        return Ok(BatchTemplate {
            source: seed.source, repo_top: seed.repo_top, prefix: seed.prefix, label: seed.label,
            base_oid: seed.head, template_tree: seed.tree, template_index: seed.index, first_record: None,
        });
    }
    let (mut record, tree, admin) = register_worktree(&seed.source, &seed.repo_top, &seed.prefix, &seed.label, first_dir, &seed.head, None)?;
    clone_tree_into(&seed.tree, &tree, true)?;
    let index_dst = admin.join("index");
    let _ = remove_entry(&index_dst);
    clone_file_or_copy(&seed.index, &index_dst)?;
    for rel in &deleted { let _ = remove_entry(&tree.join(rel)); }
    for rel in overlay.iter().chain(&untracked) {
        let (src, dst) = (seed.repo_top.join(rel), tree.join(rel));
        let Ok(meta) = fs::symlink_metadata(&src) else { continue; };
        if meta.is_dir() { continue; }
        if fs::symlink_metadata(&dst).is_ok() { remove_entry(&dst)?; }
        if let Some(parent) = dst.parent() { fs::create_dir_all(parent)?; }
        if meta.file_type().is_symlink() { link(&fs::read_link(&src)?, &dst)?; }
        else if meta.is_file() { clone_file_or_copy(&src, &dst)?; }
    }
    let mut pathspec = Vec::new();
    for rel in deleted.iter().chain(&overlay).chain(&untracked) { pathspec.extend_from_slice(rel.as_bytes()); pathspec.push(0); }
    run(git(&tree).args(["add", "-A", "--pathspec-from-file=-", "--pathspec-file-nul"]), "add", Some(&pathspec))?;
    let tree_oid = String::from_utf8_lossy(&run(git(&tree).args(["write-tree"]), "write-tree", None)?).trim().to_owned();
    let base_oid = String::from_utf8_lossy(&run(git(&tree).args(["commit-tree", &tree_oid, "-p", &seed.head, "-m", "workspace base"]), "commit-tree", None)?).trim().to_owned();
    run(git(&tree).args(["update-ref", "--no-deref", "HEAD", &base_oid]), "update-ref", None)?;
    record.base = Some(base_oid.clone());
    write_record(first_dir, &record)?;
    Ok(BatchTemplate {
        source: seed.source, repo_top: seed.repo_top, prefix: seed.prefix, label: seed.label,
        base_oid, template_tree: tree, template_index: admin.join("index"), first_record: Some(record),
    })
}

/// Registers `--no-checkout` worktrees for `dirs` and materializes them in parallel by cloning
/// `template`. Also refreshes the dirty template member's index in parallel when present.
pub(in crate::kernel) fn materialize_batch_members(
    template: &BatchTemplate,
    dirs: &[PathBuf],
    cancel: Option<&AtomicBool>,
) -> Result<Vec<Record>, KernelError> {
    if dirs.is_empty() && template.first_record.is_none() { return Ok(Vec::new()); }
    let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    let mut registered = Vec::with_capacity(dirs.len());
    let res: Result<Vec<Record>, KernelError> = (|| {
        for dir in dirs {
            if is_cancelled() { return Err(KernelError::Invalid("copy cancelled".into())); }
            let entry = register_worktree(
                &template.source, &template.repo_top, &template.prefix, &template.label,
                dir, &template.base_oid, Some(template.base_oid.clone()),
            )?;
            let idx_dst = entry.2.join("index");
            let _ = remove_entry(&idx_dst);
            clone_file_or_copy(&template.template_index, &idx_dst)?;
            registered.push(entry);
        }
        std::thread::scope(|scope| {
            let mut handles: Vec<_> = registered.iter().map(|(_, tree, _)| {
                let tpl_tree = template.template_tree.as_path();
                scope.spawn(move || -> Result<(), KernelError> {
                    if is_cancelled() { return Err(KernelError::Invalid("copy cancelled".into())); }
                    clone_tree_into(tpl_tree, tree, true)?;
                    if is_cancelled() { return Err(KernelError::Invalid("copy cancelled".into())); }
                    run(git(tree).args(["update-index", "-q", "--refresh"]), "update-index", None)?;
                    Ok(())
                })
            }).collect();
            if template.first_record.is_some() {
                let m1_tree = template.template_tree.as_path();
                handles.push(scope.spawn(move || -> Result<(), KernelError> {
                    if is_cancelled() { return Err(KernelError::Invalid("copy cancelled".into())); }
                    run(git(m1_tree).args(["update-index", "-q", "--refresh"]), "update-index", None)?;
                    Ok(())
                }));
            }
            let mut first_err = None;
            for h in handles {
                let r = h.join().map_err(|_| KernelError::Invalid("copy worker panicked".into())).and_then(|r| r);
                if let Err(err) = r && first_err.is_none() { first_err = Some(err); }
            }
            first_err.map_or(Ok(()), Err)
        })?;
        Ok(registered.into_iter().map(|(rec, _, _)| rec).collect())
    })();
    if res.is_err() {
        for dir in dirs { let _ = remove(dir); }
    }
    res
}

/// The short name of the branch `dir` has checked out, or `worktree` when its HEAD is detached.
fn branch_of(dir: &Path) -> String {
    git(dir)
        .args(["symbolic-ref", "--quiet", "--short", "HEAD"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "worktree".to_owned())
}

fn too_large() -> KernelError {
    KernelError::Rejected {
        code: "copy_too_large",
        message: "the workspace is over the copy limit. Put it in a Git repository or ignore its build output",
    }
}

/// Removes the isolated workspace in `dir` and nothing else. A worktree leaves the source
/// repository through its own entry only: other worktrees, stale ones included, stay as they
/// are. A directory that does not exist is already removed.
pub(in crate::kernel) fn remove(dir: &Path) -> Result<(), KernelError> {
    let Ok(dir) = dir.canonicalize() else {
        return Ok(());
    };
    let dir = dir.as_path();
    let record = record(dir).ok().flatten();
    let tree = record
        .as_ref()
        .and_then(|r| r.worktree.clone())
        .unwrap_or_else(|| dir.join("root"));
    let admin = record
        .as_ref()
        .and_then(|r| r.admin.clone())
        .or_else(|| admin_of(&tree));
    // Only a worktree inside `dir` is ours to take out of its repository.
    let tree = normalize(&tree);
    let admin = admin.filter(|admin| tree.starts_with(dir) && owns(admin, &tree));
    if let Some(admin) = admin {
        if tree.exists()
            && let Some(common) = admin.parent().and_then(Path::parent)
        {
            let _ = run(
                git(dir)
                    .arg("--git-dir")
                    .arg(common)
                    .args(["worktree", "remove", "--force", "--force", "--"])
                    .arg(&tree),
                "worktree remove",
                None,
            );
        }
        if owns(&admin, &tree) {
            fs::remove_dir_all(&admin)?;
        }
    }
    match fs::remove_dir_all(dir) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err.into()),
    }
}

/// The Git directory a worktree's `.git` file names.
fn admin_of(tree: &Path) -> Option<PathBuf> {
    let text = fs::read_to_string(tree.join(".git")).ok()?;
    Some(normalize(&tree.join(text.strip_prefix("gitdir:")?.trim())))
}

/// Resolves `.` and `..` in a path without reading the file system.
fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

/// Whether `admin` is the entry of the worktree at `tree` in some repository's `worktrees`.
fn owns(admin: &Path, tree: &Path) -> bool {
    if admin.parent().and_then(Path::file_name) != Some("worktrees".as_ref()) {
        return false;
    }
    fs::read_to_string(admin.join("gitdir"))
        .is_ok_and(|named| normalize(&admin.join(named.trim())) == normalize(&tree.join(".git")))
}

/// Copies a directory outside Git: a clone where the file system clones, otherwise a copy that
/// refuses a tree over `COPY_LIMIT` before it writes anything.
fn copy_workspace(from: &Path, to: &Path) -> Result<(), KernelError> {
    if clone_dir(from, to)? { return Ok(()); }
    if tree_bytes(from, COPY_LIMIT)? > COPY_LIMIT { return Err(too_large()); }
    copy_tree(from, to)
}

#[cfg(target_os = "macos")]
const CLONE_NOFOLLOW: libc::c_uint = 0x0001;
#[cfg(target_os = "linux")]
const FICLONE: libc::c_ulong = 0x4004_9409;

#[cfg(target_os = "macos")]
fn clone_path_raw(from: &Path, to: &Path) -> Result<bool, KernelError> {
    use std::os::unix::ffi::OsStrExt as _;
    let from = std::ffi::CString::new(from.as_os_str().as_bytes()).map_err(|_| KernelError::Invalid("a path holds a NUL byte".into()))?;
    let to_c = std::ffi::CString::new(to.as_os_str().as_bytes()).map_err(|_| KernelError::Invalid("a path holds a NUL byte".into()))?;
    // SAFETY: both arguments are NUL terminated paths that live across the call.
    if unsafe { libc::clonefile(from.as_ptr(), to_c.as_ptr(), CLONE_NOFOLLOW) } == 0 { return Ok(true); }
    let err = std::io::Error::last_os_error();
    match err.raw_os_error() {
        Some(libc::ENOTSUP | libc::EXDEV | libc::EOPNOTSUPP | libc::ENOSYS | libc::EINVAL | libc::ENOTTY) => {
            let _ = remove_entry(to);
            Ok(false)
        }
        _ => Err(err.into()),
    }
}

#[cfg(target_os = "linux")]
fn clone_path_raw(from: &Path, to: &Path) -> Result<bool, KernelError> {
    use std::os::unix::{fs::PermissionsExt as _, io::AsRawFd as _};
    let meta = fs::symlink_metadata(from)?;
    if meta.file_type().is_symlink() { link(&fs::read_link(from)?, to)?; return Ok(true); }
    if !meta.is_file() { return Ok(false); }
    let src = fs::File::open(from)?;
    let dst = fs::OpenOptions::new().write(true).create_new(true).open(to)?;
    // SAFETY: `dst` and `src` are valid open file descriptors for the duration of `ioctl`.
    if unsafe { libc::ioctl(dst.as_raw_fd(), FICLONE as _, src.as_raw_fd()) } == 0 {
        let mode = meta.permissions().mode() as libc::mode_t;
        // SAFETY: `dst` is a valid open file descriptor.
        if unsafe { libc::fchmod(dst.as_raw_fd(), mode) } != 0 {
            let err = std::io::Error::last_os_error();
            drop(dst); let _ = fs::remove_file(to);
            return Err(err.into());
        }
        return Ok(true);
    }
    let err = std::io::Error::last_os_error();
    drop(dst); let _ = fs::remove_file(to);
    match err.raw_os_error() {
        Some(libc::EXDEV | libc::EOPNOTSUPP | libc::ENOSYS | libc::EINVAL | libc::ENOTTY) => Ok(false),
        _ => Err(err.into()),
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn clone_path_raw(_: &Path, _: &Path) -> Result<bool, KernelError> { Ok(false) }

fn clone_dir(from: &Path, to: &Path) -> Result<bool, KernelError> {
    #[cfg(target_os = "macos")] { clone_path_raw(from, to) }
    #[cfg(not(target_os = "macos"))] { let _ = (from, to); Ok(false) }
}

fn clone_file_or_copy(src: &Path, dst: &Path) -> Result<(), KernelError> {
    if !clone_path_raw(src, dst)? { fs::copy(src, dst)?; }
    Ok(())
}

fn remove_entry(path: &Path) -> std::io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_dir() => fs::remove_dir_all(path),
        Ok(_) => fs::remove_file(path),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err),
    }
}

fn clone_tree_into(src: &Path, dst: &Path, skip_dot_git: bool) -> Result<(), KernelError> {
    clone_tree_into_with(src, dst, skip_dot_git, clone_path_raw)
}

pub(in crate::kernel) fn clone_tree_into_with<F: FnMut(&Path, &Path) -> Result<bool, KernelError>>(
    src: &Path, dst: &Path, skip_dot_git: bool, mut cloner: F,
) -> Result<(), KernelError> {
    let mut created_top = Vec::new();
    let cloned = clone_dir_entries_with(src, dst, skip_dot_git, Some(&mut created_top), &mut cloner);
    match cloned {
        Ok(true) => Ok(()),
        Ok(false) => { for p in created_top { let _ = remove_entry(&p); } copy_tree_entries(src, dst, skip_dot_git) }
        Err(err) => { for p in created_top { let _ = remove_entry(&p); } Err(err) }
    }
}

fn clone_dir_entries_with<F: FnMut(&Path, &Path) -> Result<bool, KernelError>>(
    src: &Path, dst: &Path, skip_dot_git: bool, mut top: Option<&mut Vec<PathBuf>>, cloner: &mut F,
) -> Result<bool, KernelError> {
    let mut children: Vec<_> = fs::read_dir(src)?.collect::<Result<_, _>>()?;
    children.sort_by_key(fs::DirEntry::file_name);
    for child in children {
        let name = child.file_name();
        if skip_dot_git && name == ".git" { continue; }
        let (entry_src, entry_dst) = (child.path(), dst.join(&name));
        if let Some(list) = top.as_deref_mut() { list.push(entry_dst.clone()); }
        #[cfg(target_os = "macos")]
        {
            if !cloner(&entry_src, &entry_dst)? { return Ok(false); }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let kind = child.file_type()?;
            if kind.is_dir() {
                fs::create_dir(&entry_dst)?;
                if !clone_dir_entries_with(&entry_src, &entry_dst, false, None, cloner)? { return Ok(false); }
                fs::set_permissions(&entry_dst, fs::metadata(&entry_src)?.permissions())?;
            } else if kind.is_symlink() {
                link(&fs::read_link(&entry_src)?, &entry_dst)?;
            } else if kind.is_file() && !cloner(&entry_src, &entry_dst)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// The bytes of the files below `dir`, counted until they pass `stop`.
fn tree_bytes(dir: &Path, stop: u64) -> Result<u64, KernelError> {
    let mut total = 0u64;
    let mut stack = vec![dir.to_owned()];
    while let Some(dir) = stack.pop() {
        for child in fs::read_dir(&dir)? {
            let child = child?;
            let kind = child.file_type()?;
            if kind.is_dir() {
                stack.push(child.path());
            } else if kind.is_file() {
                total += child.metadata()?.len();
                if total > stop {
                    return Ok(total);
                }
            }
        }
    }
    Ok(total)
}

/// Copies a directory tree. Files keep their bytes and permissions and links keep their target.
/// Sockets, pipes and devices hold no content and stay behind.
fn copy_tree(from: &Path, to: &Path) -> Result<(), KernelError> {
    fs::create_dir(to)?;
    copy_tree_entries(from, to, false)?;
    fs::set_permissions(to, fs::metadata(from)?.permissions())?;
    Ok(())
}

fn copy_tree_entries(from: &Path, to: &Path, skip_dot_git: bool) -> Result<(), KernelError> {
    let mut children: Vec<_> = fs::read_dir(from)?.collect::<Result<_, _>>()?;
    children.sort_by_key(fs::DirEntry::file_name);
    for child in children {
        let name = child.file_name();
        if skip_dot_git && name == ".git" { continue; }
        let (source, target, kind) = (child.path(), to.join(name), child.file_type()?);
        if kind.is_dir() { copy_tree(&source, &target)?; }
        else if kind.is_file() { fs::copy(&source, &target)?; }
        else if kind.is_symlink() { link(&fs::read_link(&source)?, &target)?; }
    }
    Ok(())
}

#[cfg(unix)]
fn link(target: &Path, at: &Path) -> std::io::Result<()> {
    std::os::unix::fs::symlink(target, at)
}

#[cfg(not(unix))]
fn link(_: &Path, _: &Path) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "copying a link needs a Unix host",
    ))
}

/// The base of a view: the commit given, else `HEAD`, else the empty tree.
fn base_of(root: &Path, base: Option<&str>) -> Result<(String, Option<String>), KernelError> {
    if let Some(sha) = commit(root, base.unwrap_or("HEAD")) {
        return Ok((sha.clone(), Some(sha)));
    }
    let empty = run(
        git(root).args(["hash-object", "-t", "tree", "--stdin"]),
        "hash-object",
        Some(b""),
    )?;
    Ok((String::from_utf8_lossy(&empty).trim().to_owned(), None))
}

/// The files below `root` that differ from `base`, with untracked files last in path order.
/// Paths are relative to `root`. Returns `None` outside Git.
pub(in crate::kernel) fn changed_files(
    root: &Path,
    base: Option<&str>,
) -> Result<Option<Vec<(String, GitFileStatus)>>, KernelError> {
    let root = root.canonicalize()?;
    if repo_of(&root).is_none() {
        return Ok(None);
    }
    let (rev, _) = base_of(&root, base)?;
    Ok(Some(changes(&root, &rev)?))
}

fn changes(root: &Path, rev: &str) -> Result<Vec<(String, GitFileStatus)>, KernelError> {
    let status = fields(&run(
        git(root).args([
            "diff",
            "--name-status",
            "-z",
            "--no-renames",
            "--no-ext-diff",
            "--no-textconv",
            "--relative",
            "--ignore-submodules=all",
            rev,
        ]),
        "diff",
        None,
    )?);
    let mut out = Vec::new();
    for pair in status.chunks(2) {
        let [code, path] = pair else { continue };
        let status = match code.as_bytes().first() {
            Some(b'A') => GitFileStatus::Added,
            Some(b'D') => GitFileStatus::Deleted,
            Some(b'T') => GitFileStatus::TypeChanged,
            _ => GitFileStatus::Modified,
        };
        if safe_rel(path) {
            out.push((path.clone(), status));
        }
    }
    let untracked = fields(&run(
        git(root).args(["ls-files", "--others", "--exclude-standard", "-z"]),
        "ls-files",
        None,
    )?);
    for path in untracked {
        if !path.ends_with('/') && safe_rel(&path) {
            out.push((path, GitFileStatus::Untracked));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out.dedup_by(|a, b| a.0 == b.0);
    Ok(out)
}

/// The changes of the workspace at `root` against `base` (default `HEAD`), changes made by
/// shell commands included. It reads only: no index refresh and no lock. A file keeps at most
/// `FILE_LINES` lines and the view at most `VIEW_BYTES` of line text. Binary files are named
/// without lines. A path that leaves `root`, through `..` or a link, is left out. Outside Git
/// the view is empty with `git` false.
pub(in crate::kernel) fn workspace_diff(
    root: &Path,
    base: Option<&str>,
) -> Result<GitDiffView, KernelError> {
    diff_workspace(root, base, None)
}

/// Like `workspace_diff`, but requires the recorded Git worktree, admin dir and base commit.
pub(in crate::kernel) fn worktree_diff(record: &Record) -> Result<GitDiffView, KernelError> {
    let base = record
        .base
        .as_deref()
        .ok_or_else(|| KernelError::Invalid("the worktree has no base".into()))?;
    diff_workspace(&record.root, Some(base), Some(record))
}

fn diff_workspace(
    root: &Path,
    base: Option<&str>,
    strict: Option<&Record>,
) -> Result<GitDiffView, KernelError> {
    let root = root.canonicalize()?;
    let (rev, base) = if let Some(record) = strict {
        let out = run(
            git(&root).args(["rev-parse", "--path-format=absolute", "--show-toplevel", "--git-dir"]),
            "rev-parse",
            None,
        )?;
        let text = String::from_utf8_lossy(&out);
        let mut lines = text.lines();
        let expected_top = record
            .worktree
            .as_deref()
            .unwrap_or(&record.root)
            .canonicalize()?;
        let actual_top = PathBuf::from(
            lines
                .next()
                .ok_or_else(|| failed("rev-parse", b"missing worktree top"))?,
        )
        .canonicalize()?;
        let actual_git = PathBuf::from(
            lines
                .next()
                .ok_or_else(|| failed("rev-parse", b"missing git dir"))?,
        )
        .canonicalize()?;
        let admin_matches = match record.admin.as_deref() {
            Some(admin) => actual_git == admin.canonicalize()?,
            None => true,
        };
        if actual_top != expected_top || !admin_matches {
            return Err(failed("rev-parse", b"worktree git identity mismatch"));
        }
        let target = base.expect("worktree_diff requires base");
        let sha = run(
            git(&root).args(["rev-parse", "--verify", &format!("{target}^{{commit}}")]),
            "rev-parse",
            None,
        )?;
        let sha = String::from_utf8_lossy(&sha).trim().to_owned();
        (sha.clone(), Some(sha))
    } else {
        if repo_of(&root).is_none() {
            return Ok(GitDiffView::default());
        }
        base_of(&root, base)?
    };
    let counts = numstat(&root, &rev)?;
    let mut view = GitDiffView {
        git: true,
        has_baseline: true,
        workspace_busy: false, file_hashes: Default::default(),
        base,
        files: Vec::new(),
        truncated: false,
    };
    let mut budget = VIEW_BYTES;
    for (path, status) in changes(&root, &rev)? {
        let mut file = GitFileDiff {
            path,
            status,
            added: 0,
            removed: 0,
            binary: false,
            truncated: false,
            can_revert: false,
            hunks: Vec::new(),
        };
        if status == GitFileStatus::Untracked {
            let Some(full) = join_inside(&root, &file.path) else {
                continue;
            };
            if !untracked_file(&root, &full, &mut file, &mut budget)? {
                continue;
            }
        } else {
            match counts.iter().find(|(p, _)| *p == file.path) {
                Some((_, Some((added, removed)))) => {
                    (file.added, file.removed) = (*added, *removed);
                }
                Some((_, None)) => file.binary = true,
                None => {}
            }
            if !file.binary {
                tracked_file(&root, &rev, &mut file, &mut budget)?;
            }
        }
        finalize_can_revert(&mut file);
        view.truncated |= file.truncated;
        view.files.push(file);
    }
    view.file_hashes = file_hashes(&view.files);
    Ok(view)
}

/// The SHA-256 of each file's diff by path.
fn file_hashes(files: &[GitFileDiff]) -> std::collections::BTreeMap<String, String> {
    files
        .iter()
        .map(|file| (file.path.clone(), file_hash(file)))
        .collect()
}

/// The lowercase hex SHA-256 of one file's diff: its status, counts and every hunk line. A file
/// whose lines a view cut keeps its counts in the hash, so a change past the cut still shows.
pub(in crate::kernel) fn file_hash(file: &GitFileDiff) -> String {
    use sha2::{Digest, Sha256};
    let header = format!(
        "{}\0{:?}\0{}\0{}\0{}\0{}\0",
        file.path, file.status, file.added, file.removed, file.binary, file.truncated
    );
    let mut digest = Sha256::new();
    digest.update(header.as_bytes());
    digest.update(unified_hunks(file).as_bytes());
    digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// The hunks of one file as unified diff text.
pub(in crate::kernel) fn unified_hunks(file: &GitFileDiff) -> String {
    let mut out = String::new();
    for hunk in &file.hunks {
        out.push_str(&format!(
            "@@ -{},{} +{},{} @@\n",
            hunk.old_start, hunk.old_lines, hunk.new_start, hunk.new_lines
        ));
        for line in &hunk.lines {
            out.push(match line.kind {
                GitLineKind::Context => ' ',
                GitLineKind::Added => '+',
                GitLineKind::Removed => '-',
            });
            out.push_str(&line.text);
            out.push('\n');
            if line.no_newline {
                out.push_str("\\ No newline at end of file\n");
            }
        }
    }
    out
}

/// Added and removed lines per path, `None` for a binary file.
type Counts = Vec<(String, Option<(u64, u64)>)>;

fn numstat(root: &Path, rev: &str) -> Result<Counts, KernelError> {
    let out = fields(&run(
        git(root).args([
            "diff",
            "--numstat",
            "-z",
            "--no-renames",
            "--no-ext-diff",
            "--no-textconv",
            "--relative",
            "--ignore-submodules=all",
            rev,
        ]),
        "diff",
        None,
    )?);
    Ok(out
        .iter()
        .filter_map(|line| {
            let mut parts = line.splitn(3, '\t');
            let (added, removed, path) = (parts.next()?, parts.next()?, parts.next()?);
            let counts = added.parse().ok().zip(removed.parse().ok());
            Some((path.to_owned(), counts))
        })
        .collect())
}

fn tracked_file(
    root: &Path,
    rev: &str,
    file: &mut GitFileDiff,
    budget: &mut usize,
) -> Result<(), KernelError> {
    if *budget == 0 {
        file.truncated = file.added + file.removed > 0;
        return Ok(());
    }
    // The header lines and the hunk marks come on top of the line text the budget counts.
    let cap = *budget * 2 + 4096;
    let (out, cut) = run_capped(
        git(root)
            .args([
                "diff",
                "--no-color",
                "--no-ext-diff",
                "--no-textconv",
                "--no-renames",
                "--unified=3",
                "--relative",
                rev,
                "--",
            ])
            .arg(&file.path),
        "diff",
        cap,
    )?;
    let text = String::from_utf8_lossy(&out);
    let mut lines = text.split_inclusive('\n');
    // Skip the header up to the first hunk.
    let mut first = None;
    for line in lines.by_ref() {
        if line.starts_with("@@") {
            first = Some(line);
            break;
        }
    }
    let Some(first) = first else {
        return Ok(());
    };
    parse_hunks(std::iter::once(first).chain(lines), file, budget);
    file.truncated |= cut;
    Ok(())
}

/// Reads hunks from unified diff lines that start at a hunk mark.
fn parse_hunks<'a>(
    lines: impl Iterator<Item = &'a str>,
    file: &mut GitFileDiff,
    budget: &mut usize,
) {
    let mut kept = 0usize;
    let (mut old, mut new) = (0u64, 0u64);
    for line in lines {
        let body = line.strip_suffix('\n').unwrap_or(line);
        let body = body.strip_suffix('\r').unwrap_or(body);
        if let Some(mark) = body.strip_prefix("@@ ") {
            let Some((old_start, old_lines, new_start, new_lines)) = hunk_mark(mark) else {
                continue;
            };
            if kept >= FILE_LINES || *budget == 0 {
                file.truncated = true;
                return;
            }
            (old, new) = (old_start, new_start);
            file.hunks.push(GitDiffHunk {
                old_start,
                old_lines,
                new_start,
                new_lines,
                can_revert: false,
                lines: Vec::new(),
            });
            continue;
        }
        if body.starts_with("\\ ") {
            if let Some(last) = file.hunks.last_mut().and_then(|h| h.lines.last_mut()) {
                last.no_newline = true;
            }
            continue;
        }
        let (kind, text) = match body.as_bytes().first() {
            Some(b' ') => (GitLineKind::Context, &body[1..]),
            Some(b'+') => (GitLineKind::Added, &body[1..]),
            Some(b'-') => (GitLineKind::Removed, &body[1..]),
            _ => continue,
        };
        let Some(hunk) = file.hunks.last_mut() else {
            continue;
        };
        if kept >= FILE_LINES {
            file.truncated = true;
            return;
        }
        if text.len() > *budget {
            file.truncated = true;
            *budget = 0;
            return;
        }
        let (old_line, new_line) = match kind {
            GitLineKind::Context => (Some(old), Some(new)),
            GitLineKind::Removed => (Some(old), None),
            GitLineKind::Added => (None, Some(new)),
        };
        old += u64::from(kind != GitLineKind::Added);
        new += u64::from(kind != GitLineKind::Removed);
        *budget -= text.len();
        kept += 1;
        hunk.lines.push(GitDiffLine {
            kind,
            old_line,
            new_line,
            text: text.to_owned(),
            no_newline: false,
        });
    }
}

/// Parses `-a,b +c,d @@` into its four numbers. A missing count is one.
fn hunk_mark(mark: &str) -> Option<(u64, u64, u64, u64)> {
    let mut parts = mark.split(' ');
    let range = |part: &str, sign: char| -> Option<(u64, u64)> {
        let part = part.strip_prefix(sign)?;
        match part.split_once(',') {
            Some((start, count)) => Some((start.parse().ok()?, count.parse().ok()?)),
            None => Some((part.parse().ok()?, 1)),
        }
    };
    let (old_start, old_lines) = range(parts.next()?, '-')?;
    let (new_start, new_lines) = range(parts.next()?, '+')?;
    Some((old_start, old_lines, new_start, new_lines))
}

/// Fills the view of an untracked file. A link shows its target and is never followed. Returns
/// false for a file that is gone or that a link leads out of `root`.
fn untracked_file(
    root: &Path,
    full: &Path,
    file: &mut GitFileDiff,
    budget: &mut usize,
) -> Result<bool, KernelError> {
    let Ok(meta) = fs::symlink_metadata(full) else {
        return Ok(false);
    };
    let text = if meta.file_type().is_symlink() {
        fs::read_link(full)?.to_string_lossy().into_owned()
    } else if meta.is_file() {
        if !full.canonicalize().is_ok_and(|real| real.starts_with(root)) {
            return Ok(false);
        }
        if meta.len() > TEXT_LIMIT {
            file.binary = true;
            return Ok(true);
        }
        match String::from_utf8(fs::read(full)?) {
            Ok(text) if !text.contains('\0') => text,
            _ => {
                file.binary = true;
                return Ok(true);
            }
        }
    } else {
        return Ok(false);
    };
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    file.added = lines.len() as u64;
    if lines.is_empty() {
        return Ok(true);
    }
    let mark = format!("@@ -0,0 +1,{} @@\n", lines.len());
    let mut all: Vec<String> = Vec::with_capacity(lines.len() + 2);
    all.push(mark);
    for line in &lines {
        all.push(format!("+{line}"));
    }
    if lines.last().is_some_and(|line| !line.ends_with('\n')) {
        all.push("\\ No newline at end of file\n".to_owned());
    }
    parse_hunks(all.iter().map(String::as_str), file, budget);
    if *budget == 0 && file.hunks.is_empty() {
        file.truncated = true;
    }
    Ok(true)
}

/// The changes of a worktree against its base as a patch that `git apply` takes in the source,
/// binary files included. Paths are relative to `root`. It builds a fresh index from `base`
/// in `scratch` without stat cache entries, where untracked files enter as intents to add, so
/// the worktree itself is never written.
pub(in crate::kernel) fn export_patch(
    root: &Path,
    base: &str,
    scratch: &Path,
) -> Result<Vec<u8>, KernelError> {
    let copy = scratch.join(format!(".export-{}.index", uuid::Uuid::new_v4()));
    let made = (|| -> Result<Vec<u8>, KernelError> {
        run(
            git(root)
                .env("GIT_INDEX_FILE", &copy)
                .args(["read-tree", base]),
            "read-tree",
            None,
        )?;
        let untracked = run(
            git(root)
                .env("GIT_INDEX_FILE", &copy)
                .args(["ls-files", "--others", "--exclude-standard", "-z"]),
            "ls-files",
            None,
        )?;
        if !untracked.is_empty() {
            run(
                git(root).env("GIT_INDEX_FILE", &copy).args([
                    "add",
                    "--intent-to-add",
                    "--pathspec-from-file=-",
                    "--pathspec-file-nul",
                ]),
                "add",
                Some(&untracked),
            )?;
        }
        run(
            git(root).env("GIT_INDEX_FILE", &copy).args([
                "diff",
                "--binary",
                "--full-index",
                "--no-renames",
                "--no-ext-diff",
                "--no-textconv",
                "--no-color",
                "--relative",
                "--ignore-submodules=all",
                base,
            ]),
            "diff",
            None,
        )
    })();
    let _ = fs::remove_file(&copy);
    made
}

/// The paths a patch names in its headers, read before Git sees the patch.
#[derive(Debug, Default)]
struct PatchPaths {
    /// Every old and new path, renames and copies included.
    files: Vec<String>,
    /// Paths of binary changes the patch names without their content.
    unencoded: Vec<String>,
    /// A header this reader cannot take apart, such as a quoted path.
    unreadable: Option<String>,
}

/// Reads the paths of every file header of a Git style patch. Lines inside a hunk are skipped by
/// the hunk's line counts, so content that looks like a header is never taken for one.
fn patch_paths(patch: &[u8]) -> PatchPaths {
    fn name(out: &mut PatchPaths, section: &mut Vec<String>, line: &str, path: &str, strip: &str) {
        if path == "/dev/null" {
            return;
        }
        if path.starts_with('"') {
            out.unreadable = Some(line.to_owned());
            return;
        }
        let path = path.strip_prefix(strip).unwrap_or(path).to_owned();
        section.push(path.clone());
        out.files.push(path);
    }
    let mut out = PatchPaths::default();
    let mut section: Vec<String> = Vec::new();
    let (mut old_left, mut new_left) = (0u64, 0u64);
    for raw in patch.split(|b| *b == b'\n') {
        let line = String::from_utf8_lossy(raw);
        let line = line.strip_suffix('\r').unwrap_or(&line);
        if old_left > 0 || new_left > 0 {
            let inside = match line.as_bytes().first() {
                Some(b' ') => {
                    old_left = old_left.saturating_sub(1);
                    new_left = new_left.saturating_sub(1);
                    true
                }
                Some(b'-') => {
                    old_left = old_left.saturating_sub(1);
                    true
                }
                Some(b'+') => {
                    new_left = new_left.saturating_sub(1);
                    true
                }
                Some(b'\\') => true,
                _ => {
                    (old_left, new_left) = (0, 0);
                    false
                }
            };
            if inside {
                continue;
            }
        }
        if let Some(rest) = line.strip_prefix("diff --git ") {
            section.clear();
            if rest.starts_with('"') {
                out.unreadable = Some(line.to_owned());
                continue;
            }
            // `a/<path> b/<path>` splits only where both sides name the same path. A rename or a
            // copy names its paths in its own lines.
            let len = rest.len();
            if len > 5 && (len - 5) % 2 == 0 {
                let n = (len - 5) / 2;
                if let (Some(left), Some(right)) = (rest.get(..n + 2), rest.get(n + 2..))
                    && let Some(path) = left.strip_prefix("a/")
                    && right == format!(" b/{path}")
                {
                    name(&mut out, &mut section, line, path, "");
                }
            }
        } else if let Some(path) = line.strip_prefix("--- ") {
            name(&mut out, &mut section, line, path, "a/");
        } else if let Some(path) = line.strip_prefix("+++ ") {
            name(&mut out, &mut section, line, path, "b/");
        } else if let Some(path) = line
            .strip_prefix("rename from ")
            .or_else(|| line.strip_prefix("rename to "))
            .or_else(|| line.strip_prefix("copy from "))
            .or_else(|| line.strip_prefix("copy to "))
        {
            name(&mut out, &mut section, line, path, "");
        } else if line.starts_with("Binary files ") {
            out.unencoded.extend(section.iter().cloned());
        } else if let Some(mark) = line.strip_prefix("@@ ")
            && let Some((_, old_lines, _, new_lines)) = hunk_mark(mark)
        {
            (old_left, new_left) = (old_lines, new_lines);
        }
    }
    out.files.sort();
    out.files.dedup();
    out.unencoded.sort();
    out.unencoded.dedup();
    out
}

/// Whether `rel` stays inside `root`: a safe relative path whose nearest existing ancestor
/// resolves, links included, below `root`.
fn stays_inside(root: &Path, rel: &str) -> bool {
    if !safe_rel(rel) {
        return false;
    }
    let mut at = root.join(rel);
    while at.pop() {
        if let Ok(real) = at.canonicalize() {
            return real.starts_with(root);
        }
    }
    false
}

/// Applies `patch` to the workspace at `root` only when it applies whole and touches no file
/// with uncommitted changes. It reads every path from the patch headers first and refuses a
/// path that leaves `root`, a binary change without its content and a header it cannot read.
/// Then it refuses a touched file, old paths of renames included, with uncommitted changes, and
/// then a patch that `git apply --check` refuses. It writes nothing on any refusal and never
/// stashes, forces or applies part of a patch. A dry run stops after the checks.
pub(in crate::kernel) fn apply_patch(
    root: &Path,
    patch: &[u8],
    dry_run: bool,
) -> Result<ApplyPatchResult, KernelError> {
    let root = root.canonicalize()?;
    let refuse = |files: Vec<String>, conflicts: Vec<String>, message: String| ApplyPatchResult {
        applied: false,
        dry_run,
        files,
        conflicts,
        message,
    };
    if patch.is_empty() {
        return Ok(ApplyPatchResult {
            applied: !dry_run,
            dry_run,
            ..ApplyPatchResult::default()
        });
    }
    let named = patch_paths(patch);
    let files = named.files;
    if let Some(line) = named.unreadable {
        return Ok(refuse(
            files,
            Vec::new(),
            format!("the patch has a header that cannot be read: {line}"),
        ));
    }
    let outside: Vec<String> = files
        .iter()
        .filter(|p| !stays_inside(&root, p))
        .cloned()
        .collect();
    if !outside.is_empty() {
        return Ok(refuse(
            files,
            outside,
            "the patch names a path outside the workspace".into(),
        ));
    }
    if !named.unencoded.is_empty() {
        return Ok(refuse(
            files,
            named.unencoded,
            "the patch names binary changes without their content. Copy those files by hand".into(),
        ));
    }
    let repo = repo_of(&root);
    let prefix = repo.as_ref().map_or("", |repo| repo.prefix.as_str());
    let (cwd, directory) = match &repo {
        Some(repo) if !repo.prefix.is_empty() => (
            repo.top.clone(),
            Some(format!("--directory={}", repo.prefix)),
        ),
        Some(repo) => (repo.top.clone(), None),
        None => (root.clone(), None),
    };
    let apply = |extra: &[&str]| {
        let mut cmd = git(&cwd);
        cmd.args(["apply", "--whitespace=nowarn"]).args(extra);
        if let Some(directory) = &directory {
            cmd.arg(directory);
        }
        cmd
    };
    // Git must find no path the headers did not name.
    let listed = output(&mut apply(&["--numstat", "-z"]), Some(patch))?;
    if !listed.status.success() {
        let message = String::from_utf8_lossy(&listed.stderr).trim().to_owned();
        return Ok(refuse(files, Vec::new(), message));
    }
    let mut unnamed = Vec::new();
    for field in fields(&listed.stdout) {
        let path = match field.splitn(3, '\t').nth(2) {
            Some(path) => path.to_owned(),
            None => field,
        };
        let path = path.strip_prefix(prefix).unwrap_or(&path).to_owned();
        if !path.is_empty() && files.binary_search(&path).is_err() {
            unnamed.push(path);
        }
    }
    if !unnamed.is_empty() {
        return Ok(refuse(
            files,
            unnamed,
            "the patch touches paths its headers do not name".into(),
        ));
    }
    if repo.is_some() {
        let dirty = fields(&run(
            git(&root)
                .args([
                    "status",
                    "--porcelain=v1",
                    "-z",
                    "--untracked-files=all",
                    "--ignore-submodules=all",
                    "--",
                ])
                .args(&files),
            "status",
            None,
        )?);
        let mut conflicts = Vec::new();
        let mut entries = dirty.into_iter();
        while let Some(entry) = entries.next() {
            let (code, path) = (
                entry.get(..2).unwrap_or_default(),
                entry.get(3..).unwrap_or_default(),
            );
            if code.starts_with('R') || code.starts_with('C') {
                let _ = entries.next();
            }
            conflicts.push(path.strip_prefix(prefix).unwrap_or(path).to_owned());
        }
        if !conflicts.is_empty() {
            conflicts.sort();
            conflicts.dedup();
            return Ok(refuse(
                files,
                conflicts,
                "files the patch touches have uncommitted changes".into(),
            ));
        }
    }
    let checked = output(&mut apply(&["--check"]), Some(patch))?;
    if !checked.status.success() {
        let message = String::from_utf8_lossy(&checked.stderr).trim().to_owned();
        let mut conflicts: Vec<String> = message
            .lines()
            .filter_map(|line| failing_path(line, &files, prefix))
            .collect();
        conflicts.sort();
        conflicts.dedup();
        if conflicts.is_empty() {
            conflicts.clone_from(&files);
        }
        return Ok(refuse(files, conflicts, message));
    }
    if dry_run {
        return Ok(refuse(files, Vec::new(), String::new()));
    }
    let applied = output(&mut apply(&[]), Some(patch))?;
    if !applied.status.success() {
        let message = String::from_utf8_lossy(&applied.stderr).trim().to_owned();
        return Ok(refuse(files.clone(), files, message));
    }
    Ok(ApplyPatchResult {
        applied: true,
        dry_run: false,
        files,
        conflicts: Vec::new(),
        message: String::new(),
    })
}

/// The touched file an error line of `git apply --check` names.
fn failing_path(line: &str, files: &[String], prefix: &str) -> Option<String> {
    let rest = line.strip_prefix("error: ")?;
    let rest = rest.strip_prefix("patch failed: ").unwrap_or(rest);
    files
        .iter()
        .find(|file| {
            let full = format!("{prefix}{file}");
            rest.starts_with(&format!("{full}:")) || rest.starts_with(&format!("{file}:"))
        })
        .cloned()
}

fn hunk_is_complete(hunk: &GitDiffHunk) -> bool {
    let (mut context, mut removed, mut added) = (0u64, 0u64, 0u64);
    for line in &hunk.lines {
        match line.kind {
            GitLineKind::Context => context += 1,
            GitLineKind::Removed => removed += 1,
            GitLineKind::Added => added += 1,
        }
    }
    context + removed == hunk.old_lines && context + added == hunk.new_lines && added + removed > 0
}

fn finalize_can_revert(file: &mut GitFileDiff) {
    file.can_revert = true;
    for hunk in &mut file.hunks {
        hunk.can_revert = !file.truncated && hunk_is_complete(hunk);
    }
}

/// The changes of a non-Git `IsolationKind::Copy` workspace at `root_dir` against its `base_dir`
/// copy, sharing the `FILE_LINES` and `VIEW_BYTES` budgets of `workspace_diff`.
pub(in crate::kernel) fn copy_diff(
    base_dir: &Path,
    root_dir: &Path,
) -> Result<GitDiffView, KernelError> {
    use std::collections::BTreeMap;

    use super::team::copies::{self, Content};

    let base_dir = base_dir.canonicalize()?;
    let root_dir = root_dir.canonicalize()?;
    let mut base_entries = BTreeMap::new();
    let mut root_entries = BTreeMap::new();
    copies::entries(&base_dir, "", &mut base_entries)?;
    copies::entries(&root_dir, "", &mut root_entries)?;
    let mut paths: Vec<&String> = base_entries.keys().chain(root_entries.keys()).collect();
    paths.sort();
    paths.dedup();

    let mut view = GitDiffView {
        git: false,
        has_baseline: true,
        workspace_busy: false, file_hashes: Default::default(),
        base: None,
        files: Vec::new(),
        truncated: false,
    };
    let mut budget = VIEW_BYTES;
    for path in paths {
        if !safe_rel(path) {
            continue;
        }
        let old = base_entries.get(path);
        let new = root_entries.get(path);
        let same_content = match (old, new) {
            (Some(old), Some(new)) => copies::same_bytes(old, new)?,
            _ => false,
        };
        if same_content && old.map(|e| e.mode) == new.map(|e| e.mode) {
            continue;
        }
        let status = match (old, new) {
            (None, Some(_)) => GitFileStatus::Added,
            (Some(_), None) => GitFileStatus::Deleted,
            (Some(old), Some(new)) if (old.mode == "120000") != (new.mode == "120000") => {
                GitFileStatus::TypeChanged
            }
            _ => GitFileStatus::Modified,
        };
        let mut file = GitFileDiff {
            path: path.clone(),
            status,
            added: 0,
            removed: 0,
            binary: false,
            truncated: false,
            can_revert: false,
            hunks: Vec::new(),
        };
        let both_empty = old.map_or(0, |e| e.len) == 0 && new.map_or(0, |e| e.len) == 0;
        if !same_content && !both_empty {
            let (Some(before), Some(after)) = (copies::text(old)?, copies::text(new)?) else {
                file.binary = true;
                finalize_can_revert(&mut file);
                view.files.push(file);
                continue;
            };
            if budget == 0 {
                file.truncated = true;
                finalize_can_revert(&mut file);
                view.truncated = true;
                view.files.push(file);
                continue;
            }
            let both_files_or_absent = old.is_none_or(|e| matches!(e.content, Content::File(_)))
                && new.is_none_or(|e| matches!(e.content, Content::File(_)));
            let hunk_text = if both_files_or_absent {
                let old_path = match old {
                    Some(entry) => match &entry.content {
                        Content::File(path) => path.as_path(),
                        Content::Link(_) => unreachable!(),
                    },
                    None => Path::new("/dev/null"),
                };
                let new_path = match new {
                    Some(entry) => match &entry.content {
                        Content::File(path) => path.as_path(),
                        Content::Link(_) => unreachable!(),
                    },
                    None => Path::new("/dev/null"),
                };
                let out = output(
                    git(&root_dir)
                        .args([
                            "diff",
                            "--no-index",
                            "--no-color",
                            "--no-ext-diff",
                            "--no-textconv",
                            "--unified=3",
                            "--",
                        ])
                        .arg(old_path)
                        .arg(new_path),
                    None,
                )?;
                if !out.status.code().is_some_and(|code| code == 0 || code == 1) {
                    return Err(failed("diff --no-index", &out.stderr));
                }
                String::from_utf8_lossy(&out.stdout).into_owned()
            } else {
                let mut patch = String::new();
                copies::hunk(&mut patch, &before, &after);
                patch
            };
            let mut lines = hunk_text.split_inclusive('\n');
            let mut first = None;
            for line in lines.by_ref() {
                if line.starts_with("@@") {
                    first = Some(line);
                    break;
                }
            }
            if let Some(first) = first {
                let collected: Vec<&str> = std::iter::once(first).chain(lines).collect();
                for line in &collected {
                    if line.starts_with("@@") || line.starts_with("\\ ") {
                        continue;
                    }
                    match line.as_bytes().first() {
                        Some(b'+') => file.added += 1,
                        Some(b'-') => file.removed += 1,
                        _ => {}
                    }
                }
                parse_hunks(collected.into_iter(), &mut file, &mut budget);
            }
        }
        finalize_can_revert(&mut file);
        view.truncated |= file.truncated;
        view.files.push(file);
    }
    view.file_hashes = file_hashes(&view.files);
    Ok(view)
}

fn path_touches_git_dir(
    candidate: &Path,
    canonical_root: &Path,
    dot_git: &Path,
    canon_dot_git: Option<&Path>,
    worktree_admin: Option<&Path>,
) -> bool {
    if candidate == dot_git || candidate.starts_with(dot_git) {
        return true;
    }
    if canon_dot_git.is_some_and(|g| candidate == g || candidate.starts_with(g)) {
        return true;
    }
    if worktree_admin.is_some_and(|a| candidate == a || candidate.starts_with(a)) {
        return true;
    }
    if let Ok(rel) = candidate.strip_prefix(canonical_root) {
        for part in rel.components() {
            if let Component::Normal(name) = part
                && name
                    .to_str()
                    .is_none_or(|text| text.eq_ignore_ascii_case(".git"))
            {
                return true;
            }
        }
    }
    false
}

/// Validates that `rel` is a strict normalized relative path inside `root` and outside `.git`
/// (including case-insensitive `.GIT` and symlinks pointing into `.git` or a worktree admin dir).
/// Returns `(canonical_rel, target_path)`.
pub(in crate::kernel) fn validate_revert_path(
    root: &Path,
    rel: &str,
) -> Result<(String, PathBuf), KernelError> {
    if rel.is_empty()
        || rel
            .bytes()
            .any(|b| b < 0x20 || b == 0x7f || matches!(b, b'\t' | b'"' | b'\\'))
    {
        return Err(KernelError::Invalid(format!("unsafe path {rel}")));
    }
    let mut parts = Vec::new();
    for part in Path::new(rel).components() {
        match part {
            Component::Normal(name) => {
                let Some(text) = name.to_str() else {
                    return Err(KernelError::Invalid("path is not UTF-8".to_owned()));
                };
                if text.eq_ignore_ascii_case(".git") {
                    return Err(KernelError::Invalid(
                        "cannot revert files inside .git".to_owned(),
                    ));
                }
                parts.push(text);
            }
            _ => {
                return Err(KernelError::Invalid(format!("unsafe path {rel}")));
            }
        }
    }
    if parts.is_empty() {
        return Err(KernelError::Invalid(format!("unsafe path {rel}")));
    }
    let canon_rel = parts.join("/");
    if canon_rel != rel {
        return Err(KernelError::Invalid(format!("non-canonical path {rel}")));
    }
    let canonical_root = root.canonicalize()?;
    if !stays_inside(&canonical_root, &canon_rel) {
        return Err(KernelError::Invalid(format!(
            "path escapes workspace: {canon_rel}"
        )));
    }
    let dot_git = canonical_root.join(".git");
    let canon_dot_git = dot_git.canonicalize().ok();
    let worktree_admin = admin_of(&canonical_root).and_then(|p| p.canonicalize().ok());
    let mut cur = canonical_root.clone();
    for (idx, part) in parts.iter().enumerate() {
        cur.push(part);
        let is_last = idx + 1 == parts.len();
        if let Ok(real) = cur.canonicalize() {
            if !is_last && !real.starts_with(&canonical_root) {
                return Err(KernelError::Invalid(format!(
                    "path escapes workspace: {canon_rel}"
                )));
            }
            if path_touches_git_dir(
                &real,
                &canonical_root,
                &dot_git,
                canon_dot_git.as_deref(),
                worktree_admin.as_deref(),
            ) {
                return Err(KernelError::Invalid(
                    "cannot revert files inside .git".to_owned(),
                ));
            }
        }
    }
    Ok((canon_rel, canonical_root.join(parts.join("/"))))
}

/// Checks whether `canon_rel` exists in the Git baseline (`base` or `HEAD`).
/// Returns `Err(no_baseline)` when `root` is not inside a Git repository.
pub(in crate::kernel) fn file_in_git_baseline(
    root: &Path,
    base: Option<&str>,
    canon_rel: &str,
) -> Result<bool, KernelError> {
    let Some(repo) = repo_of(root) else {
        return Err(KernelError::Rejected {
            code: "no_baseline",
            message: "workspace has no baseline to revert against",
        });
    };
    let (rev, _) = base_of(root, base)?;
    let repo_rel = format!("{}{}", repo.prefix, canon_rel);
    Ok(output(
        git(&repo.top).args(["cat-file", "-e", &format!("{rev}:{repo_rel}")]),
        None,
    )?
    .status
    .success())
}

/// Atomically reverts one exact hunk in `root` using `git apply --reverse --numstat` and
/// `git apply --reverse --check` before writing.
pub(in crate::kernel) fn revert_hunk(
    root: &Path,
    path: &str,
    hunk: &GitDiffHunk,
    in_base: bool,
) -> Result<(), KernelError> {
    let (canon_rel, target) = validate_revert_path(root, path)?;
    let on_disk = match fs::symlink_metadata(&target) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(KernelError::Invalid(
                    "cannot revert a hunk on a symbolic link".to_owned(),
                ));
            }
            true
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
        Err(err) => return Err(err.into()),
    };
    for line in &hunk.lines {
        if line.text.contains(['\n', '\r', '\0']) {
            return Err(KernelError::Invalid(
                "hunk line text must not contain control newlines".to_owned(),
            ));
        }
    }
    if !hunk_is_complete(hunk) {
        return Err(KernelError::Rejected {
            code: "hunk_truncated",
            message: "hunk is incomplete or truncated and cannot be reverted",
        });
    }
    let old_header = if in_base {
        format!("a/{canon_rel}")
    } else {
        "/dev/null".to_owned()
    };
    let new_header = if on_disk {
        format!("b/{canon_rel}")
    } else {
        "/dev/null".to_owned()
    };
    let mut patch = format!(
        "--- {old_header}\n+++ {new_header}\n@@ -{},{} +{},{} @@\n",
        hunk.old_start, hunk.old_lines, hunk.new_start, hunk.new_lines
    );
    for line in &hunk.lines {
        let prefix = match line.kind {
            GitLineKind::Context => ' ',
            GitLineKind::Removed => '-',
            GitLineKind::Added => '+',
        };
        patch.push(prefix);
        patch.push_str(&line.text);
        patch.push('\n');
        if line.no_newline {
            patch.push_str("\\ No newline at end of file\n");
        }
    }
    let repo = repo_of(root);
    let prefix = repo.as_ref().map_or("", |repo| repo.prefix.as_str());
    let (cwd, directory) = match &repo {
        Some(repo) if !repo.prefix.is_empty() => (
            repo.top.clone(),
            Some(format!("--directory={}", repo.prefix)),
        ),
        Some(repo) => (repo.top.clone(), None),
        None => (root.to_owned(), None),
    };
    let apply = |extra: &[&str]| {
        let mut cmd = git(&cwd);
        cmd.args([
            "apply",
            "--reverse",
            "--unidiff-zero",
            "--whitespace=nowarn",
            "-C3",
        ])
        .args(extra);
        if let Some(directory) = &directory {
            cmd.arg(directory);
        }
        cmd
    };
    let listed = output(&mut apply(&["--numstat", "-z"]), Some(patch.as_bytes()))?;
    if !listed.status.success() {
        return Err(KernelError::Rejected {
            code: "hunk_conflict",
            message: "hunk patch is not valid for the target path",
        });
    }
    let mut touched = Vec::new();
    for field in fields(&listed.stdout) {
        let touched_path = match field.splitn(3, '\t').nth(2) {
            Some(p) => p.to_owned(),
            None => field,
        };
        let touched_path = touched_path
            .strip_prefix(prefix)
            .unwrap_or(&touched_path)
            .to_owned();
        if !touched_path.is_empty() {
            touched.push(touched_path);
        }
    }
    if touched.len() != 1 || touched[0] != canon_rel {
        return Err(KernelError::Rejected {
            code: "hunk_conflict",
            message: "hunk patch does not target the single requested file",
        });
    }
    let checked = output(&mut apply(&["--check"]), Some(patch.as_bytes()))?;
    if !checked.status.success() {
        return Err(KernelError::Rejected {
            code: "hunk_conflict",
            message: "hunk no longer matches the file on disk",
        });
    }
    let applied = output(&mut apply(&[]), Some(patch.as_bytes()))?;
    if !applied.status.success() {
        return Err(KernelError::Rejected {
            code: "hunk_conflict",
            message: "hunk could not be reverted cleanly",
        });
    }
    Ok(())
}

/// Reverts one file in a Git repository or worktree to `base` (or `HEAD`), or deletes it if it
/// does not exist in the baseline. Never removes a non-empty directory.
pub(in crate::kernel) fn revert_file_git(
    root: &Path,
    base: Option<&str>,
    path: &str,
) -> Result<(), KernelError> {
    let (canon_rel, target) = validate_revert_path(root, path)?;
    let Some(repo) = repo_of(root) else {
        return Err(KernelError::Rejected {
            code: "no_baseline",
            message: "workspace has no baseline to revert against",
        });
    };
    let (rev, _) = base_of(root, base)?;
    let repo_rel = format!("{}{}", repo.prefix, canon_rel);
    let in_base = output(
        git(&repo.top).args(["cat-file", "-e", &format!("{rev}:{repo_rel}")]),
        None,
    )?
    .status
    .success();
    if in_base {
        if let Ok(meta) = fs::symlink_metadata(&target)
            && meta.is_dir()
        {
            if fs::read_dir(&target)?.next().is_some() {
                return Err(KernelError::Rejected {
                    code: "path_is_directory",
                    message: "cannot revert file because a non-empty directory occupies that path",
                });
            }
            fs::remove_dir(&target)?;
        }
        run(
            git(root).args(["checkout", &rev, "--", &canon_rel]),
            "checkout",
            None,
        )?;
    } else {
        if let Ok(meta) = fs::symlink_metadata(&target)
            && meta.is_dir()
        {
            return Err(KernelError::Rejected {
                code: "path_is_directory",
                message: "cannot revert a directory path",
            });
        }
        let _ = output(
            git(root).args(["rm", "-f", "--cached", "--ignore-unmatch", "--", &canon_rel]),
            None,
        )?;
        if fs::symlink_metadata(&target).is_ok() {
            fs::remove_file(&target)?;
        }
    }
    Ok(())
}

/// Reverts one file in an `IsolationKind::Copy` workspace from `base_dir`, or deletes it if it
/// does not exist in `base_dir`. Never removes a non-empty directory.
pub(in crate::kernel) fn revert_file_copy(
    base_dir: &Path,
    root: &Path,
    path: &str,
) -> Result<(), KernelError> {
    let (_canon_rel, target) = validate_revert_path(root, path)?;
    let (_base_rel, base_target) = validate_revert_path(base_dir, path)?;
    match fs::symlink_metadata(&base_target) {
        Ok(base_meta) => {
            if base_meta.is_dir() {
                return Err(KernelError::Rejected {
                    code: "path_is_directory",
                    message: "cannot revert a directory path",
                });
            }
            if let Ok(meta) = fs::symlink_metadata(&target)
                && meta.is_dir()
            {
                if fs::read_dir(&target)?.next().is_some() {
                    return Err(KernelError::Rejected {
                        code: "path_is_directory",
                        message: "cannot revert file because a non-empty directory occupies that path",
                    });
                }
                fs::remove_dir(&target)?;
            }
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            if base_meta.file_type().is_symlink() {
                if fs::symlink_metadata(&target).is_ok() {
                    fs::remove_file(&target)?;
                }
                link(&fs::read_link(&base_target)?, &target)?;
            } else if base_meta.is_file() {
                let parent = target.parent().unwrap_or(root);
                let tmp = parent.join(format!(".vf-revert-{}.tmp", uuid::Uuid::new_v4()));
                let copied = (|| -> Result<(), KernelError> {
                    fs::copy(&base_target, &tmp)?;
                    fs::set_permissions(&tmp, base_meta.permissions())?;
                    fs::rename(&tmp, &target)?;
                    Ok(())
                })();
                if copied.is_err() {
                    let _ = fs::remove_file(&tmp);
                }
                copied?;
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if let Ok(meta) = fs::symlink_metadata(&target)
                && meta.is_dir()
            {
                return Err(KernelError::Rejected {
                    code: "path_is_directory",
                    message: "cannot revert a directory path",
                });
            }
            if fs::symlink_metadata(&target).is_ok() {
                fs::remove_file(&target)?;
            }
        }
        Err(err) => return Err(err.into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sh(dir: &Path, args: &[&str]) -> String {
        let out = git(dir).args(args).output().unwrap();
        assert!(
            out.status.success(),
            "git {args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    }

    /// A repository with two committed files, a large ignored `target/` and a large pack.
    fn repo(dir: &Path) -> PathBuf {
        let repo = dir.join("repo");
        fs::create_dir_all(repo.join("src")).unwrap();
        sh(&repo, &["init", "--quiet", "-b", "main"]);
        fs::write(repo.join(".gitignore"), "target/\n").unwrap();
        fs::write(repo.join("notes.txt"), "one\ntwo\nthree\n").unwrap();
        fs::write(repo.join("src/lib.rs"), "fn a() {}\n").unwrap();
        // Incompressible history so the object store is large.
        let mut noise = Vec::with_capacity(8 << 20);
        let mut x = 0x9e37_79b9_7f4a_7c15_u64;
        while noise.len() < 8 << 20 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            noise.extend_from_slice(&x.to_le_bytes());
        }
        fs::write(repo.join("blob.bin"), &noise).unwrap();
        sh(&repo, &["add", "-A"]);
        sh(&repo, &["commit", "--quiet", "-m", "init"]);
        fs::create_dir_all(repo.join("target/debug")).unwrap();
        fs::write(repo.join("target/debug/big"), vec![7u8; 16 << 20]).unwrap();
        repo.canonicalize().unwrap()
    }

    fn bytes_below(dir: &Path) -> u64 {
        let mut total = 0;
        let mut stack = vec![dir.to_owned()];
        while let Some(dir) = stack.pop() {
            for child in fs::read_dir(&dir).unwrap() {
                let child = child.unwrap();
                let kind = child.file_type().unwrap();
                if kind.is_dir() {
                    stack.push(child.path());
                } else if kind.is_file() {
                    total += child.metadata().unwrap().len();
                }
            }
        }
        total
    }

    #[test]
    fn workspace_git_worktree_skips_objects_and_build_output_and_keeps_dirty_base() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = repo(tmp.path());
        // Uncommitted state the base must carry: an edit, a deletion and an untracked file.
        fs::write(repo.join("notes.txt"), "one\n2\nthree\n").unwrap();
        fs::remove_file(repo.join("src/lib.rs")).unwrap();
        fs::write(repo.join("fresh.txt"), "new\n").unwrap();
        let status = sh(&repo, &["status", "--porcelain=v1"]);
        let data = tmp.path().join("data");
        let dir = data.join("iso");
        let record = isolate(&repo, &dir).unwrap();
        assert_eq!(record.kind, IsolationKind::Worktree);
        let tree = record.worktree.clone().unwrap();
        assert!(
            tree.join(".git").is_file(),
            "a worktree has a .git file, not a store"
        );
        assert!(
            !tree.join("target").exists(),
            "ignored build output stays behind"
        );
        assert!(
            bytes_below(&dir) < (8 << 20) + (1 << 20),
            "only the checkout is written"
        );
        assert_eq!(
            fs::read_to_string(tree.join("notes.txt")).unwrap(),
            "one\n2\nthree\n"
        );
        assert!(!tree.join("src/lib.rs").exists());
        assert_eq!(fs::read_to_string(tree.join("fresh.txt")).unwrap(), "new\n");
        // The main worktree is untouched and the copy starts clean against its base.
        assert_eq!(sh(&repo, &["status", "--porcelain=v1"]), status);
        let view = workspace_diff(&record.root, record.base.as_deref()).unwrap();
        assert!(view.git && view.files.is_empty(), "{view:?}");
        // A source that is a subdirectory works below the same subdirectory of the worktree.
        let sub = isolate(&repo.join("src"), &data.join("sub")).unwrap();
        assert_eq!(sub.root, sub.worktree.clone().unwrap().join("src"));
        remove(&dir).unwrap();
        remove(&data.join("sub")).unwrap();
        assert!(!dir.exists());
        assert_eq!(
            sh(&repo, &["worktree", "list", "--porcelain"])
                .matches("worktree ")
                .count(),
            1
        );
    }

    #[test]
    fn workspace_git_remove_keeps_other_worktrees_and_stale_entries() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = repo(tmp.path());
        let live = tmp.path().join("live");
        let stale = tmp.path().join("stale");
        sh(
            &repo,
            &[
                "worktree",
                "add",
                "--quiet",
                "--detach",
                live.to_str().unwrap(),
            ],
        );
        sh(
            &repo,
            &[
                "worktree",
                "add",
                "--quiet",
                "--detach",
                stale.to_str().unwrap(),
            ],
        );
        fs::write(live.join("work.txt"), "unsaved\n").unwrap();
        // A stale entry: a global prune would drop it.
        fs::remove_dir_all(&stale).unwrap();
        let entries = || {
            let mut names: Vec<String> = fs::read_dir(repo.join(".git/worktrees"))
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            names.sort();
            names
        };
        let before = entries();
        let dir = tmp.path().join("data/iso");
        let record = isolate(&repo, &dir).unwrap();
        // Our own worktree, gone from disk, still leaves through its own entry only.
        fs::remove_dir_all(record.worktree.as_ref().unwrap()).unwrap();
        remove(&dir).unwrap();
        assert_eq!(entries(), before);
        assert_eq!(
            fs::read_to_string(live.join("work.txt")).unwrap(),
            "unsaved\n"
        );
        assert!(record.admin.is_some_and(|admin| !admin.exists()));
        // A live one is removed with `git worktree remove` and the others still stay.
        let record = isolate(&repo, &dir).unwrap();
        fs::write(record.root.join("scratch.txt"), "x").unwrap();
        remove(&dir).unwrap();
        assert_eq!(entries(), before);
        assert!(!dir.exists());
    }

    #[test]
    fn workspace_git_apply_patch_fails_closed_on_dirty_or_mismatched_files() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = repo(tmp.path());
        let long: String = (1..=20).map(|i| format!("line {i}\n")).collect();
        fs::write(repo.join("long.txt"), &long).unwrap();
        sh(&repo, &["add", "long.txt"]);
        sh(&repo, &["commit", "--quiet", "-m", "long"]);
        let dir = tmp.path().join("data/iso");
        let record = isolate(&repo, &dir).unwrap();
        let base = record.base.clone().unwrap();
        fs::write(record.root.join("notes.txt"), "one\ntwo\nTHREE\n").unwrap();
        fs::write(
            record.root.join("long.txt"),
            long.replace("line 3\n", "line three\n"),
        )
        .unwrap();
        fs::write(record.root.join("added.txt"), "hello\n").unwrap();
        fs::write(record.root.join("bin.dat"), [0u8, 1, 2, 255]).unwrap();
        let index = fs::read(tree_index(&record)).unwrap();
        let patch = export_patch(&record.root, &base, &dir).unwrap();
        // Export leaves the worktree's index alone and its new files untracked.
        assert_eq!(fs::read(tree_index(&record)).unwrap(), index);
        let status = sh(&record.root, &["status", "--porcelain=v1"]);
        assert!(status.contains("?? added.txt"), "{status}");

        // An uncommitted edit far from the patched lines would merge, but a dirty touched file
        // refuses the whole patch and nothing is written.
        let dirty = long.replace("line 18\n", "line eighteen\n");
        fs::write(repo.join("long.txt"), &dirty).unwrap();
        let result = apply_patch(&repo, &patch, false).unwrap();
        assert!(!result.applied);
        assert_eq!(result.conflicts, ["long.txt"]);
        assert_eq!(
            result.files,
            ["added.txt", "bin.dat", "long.txt", "notes.txt"]
        );
        assert_eq!(fs::read_to_string(repo.join("long.txt")).unwrap(), dirty);
        assert_eq!(
            fs::read_to_string(repo.join("notes.txt")).unwrap(),
            "one\ntwo\nthree\n"
        );
        assert!(!repo.join("added.txt").exists() && !repo.join("bin.dat").exists());
        assert!(sh(&repo, &["stash", "list"]).is_empty());

        // A committed change the patch does not fit fails the check and names the file.
        sh(&repo, &["commit", "--quiet", "-am", "edit"]);
        fs::write(repo.join("notes.txt"), "one\ntwo\nthree changed\n").unwrap();
        sh(&repo, &["commit", "--quiet", "-am", "edit"]);
        let result = apply_patch(&repo, &patch, false).unwrap();
        assert!(!result.applied);
        assert_eq!(result.conflicts, ["notes.txt"]);
        assert_eq!(
            fs::read_to_string(repo.join("notes.txt")).unwrap(),
            "one\ntwo\nthree changed\n"
        );
        assert_eq!(fs::read_to_string(repo.join("long.txt")).unwrap(), dirty);
        assert!(!repo.join("added.txt").exists());

        // A clean workspace takes the whole patch, binary files included.
        sh(&repo, &["reset", "--quiet", "--hard", "HEAD~2"]);
        let checked = apply_patch(&repo, &patch, true).unwrap();
        assert!(
            !checked.applied && checked.dry_run && checked.conflicts.is_empty(),
            "{checked:?}"
        );
        assert!(!repo.join("added.txt").exists());
        let result = apply_patch(&repo, &patch, false).unwrap();
        assert!(result.applied, "{result:?}");
        assert_eq!(
            fs::read_to_string(repo.join("notes.txt")).unwrap(),
            "one\ntwo\nTHREE\n"
        );
        assert!(
            fs::read_to_string(repo.join("long.txt"))
                .unwrap()
                .contains("line three\n")
        );
        assert_eq!(fs::read(repo.join("bin.dat")).unwrap(), [0u8, 1, 2, 255]);
        remove(&dir).unwrap();
    }

    fn tree_index(record: &Record) -> PathBuf {
        let out = sh(
            &record.root,
            &["rev-parse", "--path-format=absolute", "--git-path", "index"],
        );
        PathBuf::from(out.trim())
    }

    #[test]
    fn workspace_git_export_patch_keeps_same_length_rewrite_with_stale_stat_cache() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = repo(tmp.path());
        fs::write(repo.join("same.txt"), "one\ntwo\n").unwrap();
        sh(&repo, &["add", "same.txt"]);
        sh(&repo, &["commit", "--quiet", "-m", "same"]);
        let dir = tmp.path().join("data/iso");
        let record = isolate(&repo, &dir).unwrap();
        let base = record.base.clone().unwrap();

        let past = std::time::SystemTime::now() - std::time::Duration::from_secs(10);
        let file_path = record.root.join("same.txt");
        fs::File::options()
            .write(true)
            .open(&file_path)
            .unwrap()
            .set_modified(past)
            .unwrap();
        sh(&record.root, &["status", "--porcelain=v1"]);
        let index_path = tree_index(&record);
        let index_before = fs::read(&index_path).unwrap();

        fs::write(&file_path, "one\nTWO\n").unwrap();
        fs::File::options()
            .write(true)
            .open(&file_path)
            .unwrap()
            .set_modified(past)
            .unwrap();

        let patch = export_patch(&record.root, &base, &dir).unwrap();
        assert_eq!(fs::read(&index_path).unwrap(), index_before);
        let patch_text = String::from_utf8_lossy(&patch);
        assert!(patch_text.contains("same.txt"), "{patch_text}");
        let result = apply_patch(&repo, &patch, false).unwrap();
        assert!(result.applied, "{result:?}");
        assert_eq!(
            fs::read_to_string(repo.join("same.txt")).unwrap(),
            "one\nTWO\n"
        );
        remove(&dir).unwrap();
    }

    #[test]
    fn workspace_git_apply_patch_in_a_subdirectory_checks_dirty_files_and_refuses_escapes() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = repo(tmp.path());
        fs::create_dir_all(repo.join("sub")).unwrap();
        let ten: String = (1..=10).map(|i| format!("{i}\n")).collect();
        fs::write(repo.join("sub/foo.txt"), &ten).unwrap();
        fs::write(repo.join("Cargo.toml"), "[package]\n").unwrap();
        sh(&repo, &["add", "-A"]);
        sh(&repo, &["commit", "--quiet", "-m", "sub"]);
        let sub = repo.join("sub");
        let edit = "diff --git a/foo.txt b/foo.txt\n--- a/foo.txt\n+++ b/foo.txt\n\
                    @@ -1,5 +1,5 @@\n 1\n-2\n+two\n 3\n 4\n 5\n";

        // A dirty target below the subdirectory refuses the patch, even where the edits would
        // merge.
        let dirty = ten.replace("9\n", "nine\n");
        fs::write(sub.join("foo.txt"), &dirty).unwrap();
        let result = apply_patch(&sub, edit.as_bytes(), false).unwrap();
        assert!(!result.applied);
        assert_eq!(
            (result.files.clone(), result.conflicts.clone()),
            (vec!["foo.txt".to_owned()], vec!["foo.txt".to_owned()])
        );
        assert_eq!(fs::read_to_string(sub.join("foo.txt")).unwrap(), dirty);
        sh(&repo, &["checkout", "--", "sub/foo.txt"]);
        let result = apply_patch(&sub, edit.as_bytes(), false).unwrap();
        assert!(result.applied, "{result:?}");
        assert_eq!(
            fs::read_to_string(sub.join("foo.txt")).unwrap(),
            ten.replace("2\n", "two\n")
        );

        // A rename out of the parent directory is refused before Git runs.
        let escape = "diff --git a/../Cargo.toml b/stolen.toml\nsimilarity index 100%\n\
                      rename from ../Cargo.toml\nrename to stolen.toml\n";
        let link_out = "diff --git a/up/x b/up/x\nnew file mode 100644\n--- /dev/null\n\
                        +++ b/up/x\n@@ -0,0 +1 @@\n+x\n";
        link(&repo, &sub.join("up")).unwrap();
        for patch in [escape, link_out] {
            let result = apply_patch(&sub, patch.as_bytes(), false).unwrap();
            assert!(!result.applied, "{patch}");
            assert!(!result.conflicts.is_empty(), "{result:?}");
        }
        assert_eq!(
            fs::read_to_string(repo.join("Cargo.toml")).unwrap(),
            "[package]\n"
        );
        assert!(!sub.join("stolen.toml").exists() && !repo.join("x").exists());
    }

    #[test]
    fn workspace_git_apply_patch_refuses_renames_from_dirty_files_and_unencoded_binaries() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = repo(tmp.path());
        fs::write(repo.join("old.txt"), "keep\n").unwrap();
        sh(&repo, &["add", "old.txt"]);
        sh(&repo, &["commit", "--quiet", "-m", "old"]);
        let rename = "diff --git a/old.txt b/new.txt\nsimilarity index 100%\n\
                      rename from old.txt\nrename to new.txt\n";
        fs::write(repo.join("old.txt"), "keep\nmine\n").unwrap();
        let result = apply_patch(&repo, rename.as_bytes(), false).unwrap();
        assert!(!result.applied);
        assert_eq!(result.files, ["new.txt", "old.txt"]);
        assert_eq!(result.conflicts, ["old.txt"]);
        assert_eq!(
            fs::read_to_string(repo.join("old.txt")).unwrap(),
            "keep\nmine\n"
        );
        assert!(!repo.join("new.txt").exists());

        // A binary change named without content refuses the whole patch, text included.
        let binary = "diff --git a/notes.txt b/notes.txt\n--- a/notes.txt\n+++ b/notes.txt\n\
                      @@ -1,3 +1,3 @@\n one\n-two\n+2\n three\n\
                      diff --git a/pic.bin b/pic.bin\nBinary files a/pic.bin and b/pic.bin differ\n";
        let result = apply_patch(&repo, binary.as_bytes(), false).unwrap();
        assert!(!result.applied);
        assert_eq!(result.conflicts, ["pic.bin"]);
        assert_eq!(
            fs::read_to_string(repo.join("notes.txt")).unwrap(),
            "one\ntwo\nthree\n"
        );

        // Lines inside a hunk that look like headers are content, not paths.
        let tricky = "diff --git a/notes.txt b/notes.txt\n--- a/notes.txt\n+++ b/notes.txt\n\
                      @@ -1,3 +1,3 @@\n one\n-two\n+++ b/../escape\n three\n";
        assert_eq!(patch_paths(tricky.as_bytes()).files, ["notes.txt"]);
    }

    #[test]
    fn workspace_git_diff_covers_shell_edits_new_deleted_binary_large_and_refuses_escapes() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = repo(tmp.path());
        let outside = tmp.path().join("outside");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("secret.txt"), "do not show\n").unwrap();
        // A shell edit, a deletion, new text, new binary, a large new file and a link out.
        let edited = Command::new("sh")
            .current_dir(&repo)
            .args([
                "-c",
                "printf 'one\\nTWO\\nthree\\n' > notes.txt && rm src/lib.rs",
            ])
            .status()
            .unwrap();
        assert!(edited.success());
        fs::write(repo.join("new.txt"), "a\nb\n").unwrap();
        fs::write(repo.join("raw.bin"), [0u8, 159, 146, 150]).unwrap();
        let long: String = (0..(FILE_LINES + 50))
            .map(|i| format!("line {i}\n"))
            .collect();
        fs::write(repo.join("long.txt"), &long).unwrap();
        link(&outside, &repo.join("escape")).unwrap();
        link(&outside.join("secret.txt"), &repo.join("secret-link")).unwrap();
        let mut blob = fs::read(repo.join("blob.bin")).unwrap();
        blob[0] ^= 1;
        fs::write(repo.join("blob.bin"), &blob).unwrap();

        let view = workspace_diff(&repo, None).unwrap();
        let by = |path: &str| view.files.iter().find(|f| f.path == path).unwrap();
        let paths: Vec<&str> = view.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(
            paths,
            [
                "blob.bin",
                "escape",
                "long.txt",
                "new.txt",
                "notes.txt",
                "raw.bin",
                "secret-link",
                "src/lib.rs"
            ]
        );
        let notes = by("notes.txt");
        assert_eq!(
            (notes.status, notes.added, notes.removed),
            (GitFileStatus::Modified, 1, 1)
        );
        let hunk = &notes.hunks[0];
        assert_eq!(
            (
                hunk.old_start,
                hunk.old_lines,
                hunk.new_start,
                hunk.new_lines
            ),
            (1, 3, 1, 3)
        );
        let marks: Vec<(GitLineKind, Option<u64>, Option<u64>, &str)> = hunk
            .lines
            .iter()
            .map(|l| (l.kind, l.old_line, l.new_line, l.text.as_str()))
            .collect();
        assert_eq!(
            marks,
            [
                (GitLineKind::Context, Some(1), Some(1), "one"),
                (GitLineKind::Removed, Some(2), None, "two"),
                (GitLineKind::Added, None, Some(2), "TWO"),
                (GitLineKind::Context, Some(3), Some(3), "three"),
            ]
        );
        let deleted = by("src/lib.rs");
        assert_eq!(
            (deleted.status, deleted.removed),
            (GitFileStatus::Deleted, 1)
        );
        let new = by("new.txt");
        assert_eq!(
            (new.status, new.added, new.hunks[0].lines.len()),
            (GitFileStatus::Untracked, 2, 2)
        );
        assert!(by("raw.bin").binary && by("raw.bin").hunks.is_empty());
        assert!(by("blob.bin").binary && by("blob.bin").status == GitFileStatus::Modified);
        let long = by("long.txt");
        assert!(long.truncated && view.truncated);
        assert_eq!(long.added, (FILE_LINES + 50) as u64);
        assert_eq!(long.hunks[0].lines.len(), FILE_LINES);
        // Links show their target and are never read through.
        let text = serde_json::to_string(&view).unwrap();
        assert!(!text.contains("do not show"));
        assert_eq!(
            by("escape").hunks[0].lines[0].text,
            outside.to_string_lossy()
        );

        // Paths that leave the root are refused.
        for (rel, inside) in [
            ("../outside/secret.txt", false),
            ("/etc/passwd", false),
            ("escape/secret.txt", false),
            ("new.txt", true),
        ] {
            assert_eq!(join_inside(&repo, rel).is_some(), inside, "{rel}");
        }
        // Outside Git the view is empty and says so.
        let view = workspace_diff(&outside, None).unwrap();
        assert!(!view.git && view.files.is_empty());
    }

    #[test]
    fn workspace_git_copy_outside_git_refuses_over_limit_trees() {
        let tmp = tempfile::tempdir().unwrap();
        let plain = tmp.path().join("plain");
        fs::create_dir_all(&plain).unwrap();
        fs::write(plain.join("a.txt"), "a\n").unwrap();
        let dir = tmp.path().join("data/iso");
        let record = isolate(&plain, &dir).unwrap();
        assert_eq!(record.kind, IsolationKind::Copy);
        assert_eq!(fs::read_to_string(dir.join("base/a.txt")).unwrap(), "a\n");
        assert_eq!(
            fs::read_to_string(record.root.join("a.txt")).unwrap(),
            "a\n"
        );
        remove(&dir).unwrap();
        assert!(!dir.exists());

        // A sparse file over the limit costs no disk here. Without clones it refuses the copy
        // before anything is written.
        fs::File::create(plain.join("huge.bin"))
            .unwrap()
            .set_len(COPY_LIMIT + 1)
            .unwrap();
        let made = isolate(&plain, &dir);
        if cfg!(target_os = "macos") && made.is_ok() {
            remove(&dir).unwrap();
        } else {
            assert_eq!(made.unwrap_err().code(), "copy_too_large");
        }
        assert!(!dir.exists());
        assert!(
            fs::read_dir(tmp.path().join("data"))
                .unwrap()
                .next()
                .is_none()
        );
    }
}
