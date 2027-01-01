//! Where source shards come from: a local checkpoint directory, or a Hugging Face model
//! repository pinned to one commit and fetched shard by shard with single-range requests.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{self, Write},
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};

use serde::Deserialize;

use super::{Point, Stop, writer};
use crate::{moss_lora::hex_sha256, weight_digest::StreamHasher};

/// A SafeTensors source shard and its parsed header.
#[derive(Clone, Debug)]
pub(crate) struct ShardInfo {
    pub name: String,
    pub size: u64,
    /// The SHA-256 the shard must have: the Git LFS object ID for a Hugging Face shard,
    /// `None` for a local shard.
    pub sha256: Option<[u8; 32]>,
    /// Byte offset of the payload, `8 +` the header length.
    pub data_start: u64,
    /// SHA-256 of the raw JSON header bytes.
    pub header_sha256: [u8; 32],
    /// What a resumed run checks the shard against: the LFS SHA-256, or the size and the
    /// header SHA-256 of a local shard.
    pub identity: String,
    pub tensors: BTreeMap<String, SourceTensor>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SourceTensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Absolute byte range in the file.
    pub start: u64,
    pub end: u64,
}

#[derive(Deserialize)]
struct RawEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// Parse the JSON header of a SafeTensors file of `size` bytes.
pub(crate) fn parse_header(name: &str, json: &[u8], size: u64) -> Result<ShardInfo, String> {
    let data_start = 8 + json.len() as u64;
    let mut raw: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(json).map_err(|err| format!("{name}: invalid SafeTensors header: {err}"))?;
    raw.remove("__metadata__");
    let mut tensors = BTreeMap::new();
    for (tensor, value) in raw {
        let entry: RawEntry =
            serde_json::from_value(value).map_err(|err| format!("{name}: tensor {tensor}: {err}"))?;
        let [start, end] = entry.data_offsets;
        if start > end || data_start + end > size {
            return Err(format!("{name}: tensor {tensor} lies outside the file"));
        }
        tensors.insert(
            tensor,
            SourceTensor { dtype: entry.dtype, shape: entry.shape, start: data_start + start, end: data_start + end },
        );
    }
    let header_sha256 = crate::moss_lora::sha256_bytes(json);
    let identity = format!("{size}:{}", hex_sha256(&header_sha256));
    Ok(ShardInfo { name: name.to_owned(), size, sha256: None, data_start, header_sha256, identity, tensors })
}

fn read_local_header(name: &str, path: &Path) -> Result<ShardInfo, String> {
    let file = File::open(path).map_err(|err| format!("{}: {err}", path.display()))?;
    let size = file.metadata().map_err(|err| err.to_string())?.len();
    let mut len = [0u8; 8];
    file.read_exact_at(&mut len, 0).map_err(|err| format!("{name}: {err}"))?;
    let len = u64::from_le_bytes(len);
    if len == 0 || 8 + len > size || len > 100_000_000 {
        return Err(format!("{name}: invalid SafeTensors header length"));
    }
    let mut json = vec![0u8; len as usize];
    file.read_exact_at(&mut json, 8).map_err(|err| format!("{name}: {err}"))?;
    parse_header(name, &json, size)
}

/// The shard names a checkpoint index lists, or `default_shard` without an index.
fn index_shards(index: Option<(&str, &[u8])>, default_shard: &str) -> Result<BTreeSet<String>, String> {
    #[derive(Deserialize)]
    struct Index {
        weight_map: BTreeMap<String, String>,
    }
    let Some((index_name, bytes)) = index else {
        return Ok(BTreeSet::from([default_shard.to_owned()]));
    };
    let index: Index = serde_json::from_slice(bytes).map_err(|err| format!("{index_name}: {err}"))?;
    let shards: BTreeSet<String> = index.weight_map.into_values().collect();
    for shard in &shards {
        if shard.contains('/') || shard.starts_with('.') || !shard.ends_with(".safetensors") {
            return Err(format!("unsupported shard name {shard} in the checkpoint index"));
        }
    }
    Ok(shards)
}

pub(crate) enum ShardSource {
    Local(LocalDir),
    Hf(HfRepo),
}

impl ShardSource {
    /// A stable description of the bytes this source serves, for the plan fingerprint.
    pub(crate) fn identity(&self) -> String {
        match self {
            Self::Local(local) => format!("dir:{}", local.root.display()),
            Self::Hf(hf) => format!("hf:{}@{}", hf.repo, hf.commit),
        }
    }

    pub(crate) fn shards(&self) -> &[ShardInfo] {
        match self {
            Self::Local(local) => &local.shards,
            Self::Hf(hf) => &hf.shards,
        }
    }

    /// Files other than SafeTensors shards that the output keeps, relative to the root.
    pub(crate) fn extra_files(&self) -> &[String] {
        match self {
            Self::Local(local) => &local.extra,
            Self::Hf(hf) => &hf.extra,
        }
    }

    /// Bytes of `config.json`, or `params.json` when a checkpoint omits `config.json`.
    pub(crate) fn config(&self) -> &[u8] {
        match self {
            Self::Local(local) => &local.config,
            Self::Hf(hf) => &hf.config,
        }
    }

    /// Bytes of `params.json` when present in the checkpoint root.
    pub(crate) fn params(&self) -> Option<&[u8]> {
        match self {
            Self::Local(local) => local.params.as_deref(),
            Self::Hf(hf) => hf.params.as_deref(),
        }
    }

    /// Whether `shard` is supplied by `--reuse-engram` instead of fetched or copied from the source.
    pub(crate) fn is_reused(&self, shard: &str) -> bool {
        match self {
            Self::Local(local) => local.reuse.contains_key(shard),
            Self::Hf(hf) => hf.reuse.contains_key(shard),
        }
    }

    /// Whether `shard` still has to be fetched before it can be read.
    pub(crate) fn needs_fetch(&self, shard: &str, dest: Option<&Path>) -> bool {
        match self {
            Self::Local(_) => false,
            Self::Hf(hf) => !hf.reuse.contains_key(shard) && !hf.local_path(shard, dest).exists(),
        }
    }

    /// The readable path of `shard`. A Hugging Face shard is fetched first, into `dest`
    /// when given (its final place in the output) or into the work directory.
    pub(crate) fn ensure(&mut self, shard: &str, dest: Option<&Path>, stop: &Stop) -> Result<PathBuf, String> {
        match self {
            Self::Local(local) => Ok(local.path(shard)),
            Self::Hf(hf) => hf.ensure(shard, dest, stop),
        }
    }

    /// Delete the source copy of `shard` once nothing reads it again. A local source is
    /// deleted only in consume mode. A fetched shard that lives in the output stays.
    pub(crate) fn release(&mut self, shard: &str) -> Result<(), String> {
        let path = match self {
            Self::Local(local) if local.consume && !local.reuse.contains_key(shard) => local.root.join(shard),
            Self::Local(_) => return Ok(()),
            Self::Hf(hf) => hf.work.join(shard),
        };
        match fs::remove_file(&path) {
            Ok(()) => writer::sync_dir(path.parent().unwrap_or(Path::new("."))).map_err(|err| err.to_string()),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(format!("{}: {err}", path.display())),
        }
    }

    /// Copy the extra file `name` to `dst`.
    pub(crate) fn copy_extra(&self, name: &str, dst: &Path) -> Result<(), String> {
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|err| err.to_string())?;
        }
        match self {
            Self::Local(local) => writer::copy_file(&local.root.join(name), dst)
                .map(|_| ())
                .map_err(|err| format!("{name}: {err}")),
            Self::Hf(hf) => {
                let bytes = hf.get_file(name)?;
                writer::write_atomic(dst, &bytes).map_err(|err| format!("{name}: {err}"))
            }
        }
    }

    /// Payload digests of fetched shards, by shard name.
    pub(crate) fn payload_digests(&self) -> &BTreeMap<String, [u8; 32]> {
        static EMPTY: BTreeMap<String, [u8; 32]> = BTreeMap::new();
        match self {
            Self::Local(_) => &EMPTY,
            Self::Hf(hf) => &hf.payload,
        }
    }
}

/// A checkpoint directory on this machine.
pub(crate) struct LocalDir {
    pub root: PathBuf,
    /// Delete each shard once its outputs are durable (`--in-place`).
    pub consume: bool,
    /// Engram shards read from another directory because the checkpoint lacks them.
    reuse: BTreeMap<String, PathBuf>,
    shards: Vec<ShardInfo>,
    extra: Vec<String>,
    config: Vec<u8>,
    params: Option<Vec<u8>>,
}

impl LocalDir {
    /// Read the index, `config.json` or `params.json`, and every shard header. Shards in `gone`
    /// were already consumed by an earlier in-place run. A shard missing from `root` is read
    /// from `reuse_dir` when that directory holds a file of the same name.
    pub(crate) fn open(
        root: &Path,
        consume: bool,
        gone: &BTreeSet<String>,
        reuse_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let root = fs::canonicalize(root).map_err(|err| format!("{}: {err}", root.display()))?;
        let params = match fs::read(root.join("params.json")) {
            Ok(bytes) => Some(bytes),
            Err(err) if err.kind() == io::ErrorKind::NotFound => None,
            Err(err) => return Err(format!("params.json: {err}")),
        };
        let config = match fs::read(root.join("config.json")) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                params.clone().ok_or_else(|| format!("config.json: {err}"))?
            }
            Err(err) => return Err(format!("config.json: {err}")),
        };
        let index = match fs::read(root.join("model.safetensors.index.json")) {
            Ok(bytes) => Some(("model.safetensors.index.json", bytes)),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                match fs::read(root.join("consolidated.safetensors.index.json")) {
                    Ok(bytes) => Some(("consolidated.safetensors.index.json", bytes)),
                    Err(err) if err.kind() == io::ErrorKind::NotFound => None,
                    Err(err) => return Err(format!("consolidated.safetensors.index.json: {err}")),
                }
            }
            Err(err) => return Err(format!("model.safetensors.index.json: {err}")),
        };
        let default_shard = if !root.join("model.safetensors").exists()
            && root.join("consolidated.safetensors").exists()
        {
            "consolidated.safetensors"
        } else {
            "model.safetensors"
        };
        let mut shards = Vec::new();
        let mut reuse = BTreeMap::new();
        for name in index_shards(
            index.as_ref().map(|(label, bytes)| (*label, bytes.as_slice())),
            default_shard,
        )? {
            if gone.contains(&name) {
                continue;
            }
            let mut path = root.join(&name);
            if !path.exists()
                && let Some(dir) = reuse_dir
                && dir.join(&name).is_file()
            {
                path = fs::canonicalize(dir.join(&name)).map_err(|err| err.to_string())?;
                reuse.insert(name.clone(), path.clone());
            }
            let meta = fs::symlink_metadata(&path).map_err(|err| format!("{name}: {err}"))?;
            if consume && !reuse.contains_key(&name) && !meta.is_file() {
                return Err(format!("{name}: --in-place needs regular shard files, not links"));
            }
            shards.push(read_local_header(&name, &path)?);
        }
        let mut extra = Vec::new();
        collect_extra(&root, Path::new(""), &mut extra)?;
        Ok(Self { root, consume, reuse, shards, extra, config, params })
    }

    fn path(&self, shard: &str) -> PathBuf {
        self.reuse.get(shard).cloned().unwrap_or_else(|| self.root.join(shard))
    }
}

fn is_extra(name: &str) -> bool {
    !name.ends_with(".safetensors")
        && !matches!(
            name,
            "config.json"
                | "params.json"
                | "model.safetensors.index.json"
                | "consolidated.safetensors.index.json"
        )
        && !name.ends_with(".part")
        && !name.starts_with('.')
}

fn collect_extra(root: &Path, relative: &Path, out: &mut Vec<String>) -> Result<(), String> {
    let mut entries: Vec<_> = fs::read_dir(root.join(relative))
        .map_err(|err| err.to_string())?
        .collect::<Result<_, _>>()
        .map_err(|err| err.to_string())?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let path = relative.join(&name);
        let kind = entry.file_type().map_err(|err| err.to_string())?;
        if kind.is_dir() {
            if name != "engram" {
                collect_extra(root, &path, out)?;
            }
        } else if kind.is_file() && is_extra(&name) {
            out.push(path.to_string_lossy().into_owned());
        }
    }
    Ok(())
}

/// Tries of a request that fails with a dropped connection, a stall, HTTP 429 or HTTP 5xx.
const ATTEMPTS: u32 = 3;

/// Whether `url` has the scheme, host and port of `endpoint` and carries no credentials,
/// the only URLs that may receive the access token.
fn same_origin(endpoint: &reqwest::Url, url: &str) -> bool {
    reqwest::Url::parse(url).is_ok_and(|url| {
        url.scheme() == endpoint.scheme()
            && url.host_str() == endpoint.host_str()
            && url.port_or_known_default() == endpoint.port_or_known_default()
            && url.username().is_empty()
            && url.password().is_none()
    })
}

/// Whether a repository file name stays inside the checkpoint directory.
fn safe_relative(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('/')
        && !name.contains('\\')
        && name.split('/').all(|part| !part.is_empty() && part != "." && part != "..")
}

/// A Hugging Face model repository pinned to a commit.
pub(crate) struct HfRepo {
    pub repo: String,
    pub commit: String,
    endpoint: String,
    origin: reqwest::Url,
    token: Option<String>,
    /// Wait before the first retry of a transient failure, doubled for each later one.
    retry_delay: std::time::Duration,
    /// Where fetched shards wait until they are consumed.
    work: PathBuf,
    chunk: u64,
    client: reqwest::blocking::Client,
    shards: Vec<ShardInfo>,
    extra: Vec<String>,
    config: Vec<u8>,
    params: Option<Vec<u8>>,
    /// The signed download URL of each file, reused until the CDN refuses it.
    signed: BTreeMap<String, String>,
    payload: BTreeMap<String, [u8; 32]>,
    /// Local copies of Engram shards to verify and place instead of fetching them.
    reuse: BTreeMap<String, PathBuf>,
}

#[derive(Deserialize)]
struct RepoInfo {
    sha: String,
    siblings: Vec<Sibling>,
}

#[derive(Deserialize)]
struct Sibling {
    rfilename: String,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    lfs: Option<Lfs>,
}

#[derive(Deserialize)]
struct Lfs {
    sha256: String,
    size: u64,
}

fn parse_sha256(hex: &str) -> Option<[u8; 32]> {
    let hex = hex.trim_matches('"');
    if hex.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, pair) in hex.as_bytes().chunks(2).enumerate() {
        out[i] = u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()?;
    }
    Some(out)
}

impl HfRepo {
    /// Pin `revision` to its commit and read the index and every shard header.
    pub(crate) fn open(
        endpoint: &str,
        repo: &str,
        revision: &str,
        token: Option<String>,
        work: &Path,
        chunk: u64,
        reuse_dir: Option<&Path>,
        retry_delay: std::time::Duration,
    ) -> Result<Self, String> {
        // The blocking client applies `timeout` to the wait for the response head and to each
        // `read` of the body, never to a whole body read through `std::io::Read`. A slow
        // 64 MiB range therefore completes, while a connection that does not open or a read
        // that stalls fails and is retried.
        let client = reqwest::blocking::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(concat!("vesperforge/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(std::time::Duration::from_secs(30))
            .timeout(std::time::Duration::from_secs(60))
            .build()
            .map_err(|err| err.to_string())?;
        let endpoint = endpoint.trim_end_matches('/').to_owned();
        let origin = reqwest::Url::parse(&endpoint).map_err(|err| format!("{endpoint}: {err}"))?;
        let mut hf = Self {
            repo: repo.to_owned(),
            commit: String::new(),
            endpoint,
            origin,
            token,
            retry_delay,
            work: work.to_path_buf(),
            chunk: chunk.max(writer::ALIGN as u64),
            client,
            shards: Vec::new(),
            extra: Vec::new(),
            config: Vec::new(),
            params: None,
            signed: BTreeMap::new(),
            payload: BTreeMap::new(),
            reuse: BTreeMap::new(),
        };
        let url = format!("{}/api/models/{repo}/revision/{revision}?blobs=true", hf.endpoint);
        let body = read_body(hf.request(&url, None)?).map_err(|err| format!("{url}: {err}"))?;
        let info: RepoInfo = serde_json::from_slice(&body).map_err(|err| format!("{url}: {err}"))?;
        if info.sha.len() != 40 || !info.sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("{repo}@{revision} resolved to an invalid commit {}", info.sha));
        }
        hf.commit = info.sha;
        let siblings: BTreeMap<String, Sibling> =
            info.siblings.into_iter().map(|sibling| (sibling.rfilename.clone(), sibling)).collect();
        if siblings.contains_key("params.json") {
            hf.params = Some(hf.get_file("params.json")?);
        }
        hf.config = if siblings.contains_key("config.json") {
            hf.get_file("config.json")?
        } else if let Some(params) = &hf.params {
            params.clone()
        } else {
            hf.get_file("config.json")?
        };
        let index = if siblings.contains_key("model.safetensors.index.json") {
            Some(("model.safetensors.index.json", hf.get_file("model.safetensors.index.json")?))
        } else if siblings.contains_key("consolidated.safetensors.index.json") {
            Some((
                "consolidated.safetensors.index.json",
                hf.get_file("consolidated.safetensors.index.json")?,
            ))
        } else {
            None
        };
        let default_shard = if !siblings.contains_key("model.safetensors")
            && siblings.contains_key("consolidated.safetensors")
        {
            "consolidated.safetensors"
        } else {
            "model.safetensors"
        };
        for name in index_shards(
            index.as_ref().map(|(label, bytes)| (*label, bytes.as_slice())),
            default_shard,
        )? {
            let sibling = siblings.get(&name).ok_or_else(|| format!("{repo} has no file {name}"))?;
            let lfs = sibling.lfs.as_ref().ok_or_else(|| format!("{name} has no LFS SHA-256"))?;
            let sha256 = parse_sha256(&lfs.sha256).ok_or_else(|| format!("{name}: invalid LFS SHA-256"))?;
            let head = hf.range(&name, 0, 8)?;
            let len = u64::from_le_bytes(head.try_into().map_err(|_| format!("{name}: short header"))?);
            if len == 0 || 8 + len > lfs.size || len > 100_000_000 {
                return Err(format!("{name}: invalid SafeTensors header length"));
            }
            let json = hf.range(&name, 8, 8 + len)?;
            let mut shard = parse_header(&name, &json, lfs.size)?;
            shard.sha256 = Some(sha256);
            shard.identity = hex_sha256(&sha256);
            if let Some(dir) = reuse_dir
                && super::deepseek41::is_engram_shard(&shard)
                && dir.join(&name).is_file()
            {
                hf.reuse.insert(name.clone(), fs::canonicalize(dir.join(&name)).map_err(|err| err.to_string())?);
            }
            hf.shards.push(shard);
        }
        let mut extra = Vec::new();
        for sibling in siblings.values() {
            let base = sibling.rfilename.rsplit('/').next().unwrap_or("");
            if !is_extra(base) || sibling.size.is_some_and(|size| size >= 64 * 1024 * 1024) {
                continue;
            }
            if !safe_relative(&sibling.rfilename) {
                return Err(format!("{repo} lists a file outside the checkpoint: {:?}", sibling.rfilename));
            }
            extra.push(sibling.rfilename.clone());
        }
        hf.extra = extra;
        Ok(hf)
    }

    fn authorized(&self, url: &str, request: reqwest::blocking::RequestBuilder) -> reqwest::blocking::RequestBuilder {
        match &self.token {
            Some(token) if same_origin(&self.origin, url) => request.bearer_auth(token),
            _ => request,
        }
    }

    /// Send a GET, retrying a dropped connection, a stall, HTTP 429 and HTTP 5xx. Any other
    /// status comes back to the caller.
    fn send(&self, url: &str, range: Option<(u64, u64)>) -> Result<reqwest::blocking::Response, String> {
        let mut last = String::new();
        for attempt in 0..ATTEMPTS {
            if attempt > 0 {
                std::thread::sleep(self.retry_delay * 2u32.pow(attempt - 1));
            }
            let mut request = self.authorized(url, self.client.get(url));
            if let Some((start, end)) = range {
                request = request.header(reqwest::header::RANGE, format!("bytes={start}-{}", end - 1));
            }
            match request.send() {
                Ok(response) if response.status().as_u16() == 429 || response.status().is_server_error() => {
                    last = format!("{url}: HTTP {}", response.status());
                }
                Ok(response) => return Ok(response),
                Err(err) => last = format!("{url}: {err}"),
            }
        }
        Err(format!("{last} (after {ATTEMPTS} tries)"))
    }

    fn request(&self, url: &str, range: Option<(u64, u64)>) -> Result<reqwest::blocking::Response, String> {
        let response = self.send(url, range)?;
        if !response.status().is_success() && !response.status().is_redirection() {
            return Err(format!("{url}: HTTP {}", response.status()));
        }
        Ok(response)
    }

    fn resolve_url(&self, file: &str) -> String {
        format!("{}/{}/resolve/{}/{file}", self.endpoint, self.repo, self.commit)
    }

    /// Resolve `file` at the pinned commit to the URL that serves its bytes. A redirect
    /// gives a signed URL that expires, so it is cached only until the server refuses it.
    fn data_url(&mut self, file: &str) -> Result<String, String> {
        if let Some(url) = self.signed.get(file) {
            return Ok(url.clone());
        }
        let resolve = self.resolve_url(file);
        let response = self.request(&resolve, Some((0, 1)))?;
        let url = if response.status().is_redirection() {
            let location = response
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|value| value.to_str().ok())
                .ok_or_else(|| format!("{resolve}: redirect without a location"))?;
            response.url().join(location).map_err(|err| format!("{resolve}: {err}"))?.to_string()
        } else {
            resolve
        };
        self.signed.insert(file.to_owned(), url.clone());
        Ok(url)
    }

    /// Bytes `start..end` of `file`, with one new resolve when a signed URL expired and
    /// retries when the body breaks off.
    fn range(&mut self, file: &str, start: u64, end: u64) -> Result<Vec<u8>, String> {
        let mut resolved_again = false;
        let mut broken = 0;
        loop {
            let url = self.data_url(file)?;
            let response = self.send(&url, Some((start, end)))?;
            let status = response.status();
            if matches!(status.as_u16(), 401 | 403) && !resolved_again {
                self.signed.remove(file);
                resolved_again = true;
                continue;
            }
            if status.as_u16() != 206 {
                return Err(format!("{file}: expected a partial response for bytes {start}..{end}, got HTTP {status}"));
            }
            let expected = format!("bytes {start}-{}/", end - 1);
            let content_range = response
                .headers()
                .get(reqwest::header::CONTENT_RANGE)
                .and_then(|value| value.to_str().ok())
                .unwrap_or("");
            if !content_range.starts_with(&expected) {
                return Err(format!("{file}: server sent range {content_range:?} for bytes {start}..{end}"));
            }
            match read_body(response) {
                Ok(bytes) if bytes.len() as u64 == end - start => return Ok(bytes),
                Ok(_) if broken + 1 >= ATTEMPTS => return Err(format!("{file}: short read for bytes {start}..{end}")),
                Err(err) if broken + 1 >= ATTEMPTS => return Err(format!("{file}: {err}")),
                _ => {
                    broken += 1;
                    std::thread::sleep(self.retry_delay * 2u32.pow(broken - 1));
                }
            }
        }
    }

    /// A small file at the pinned commit.
    fn get_file(&self, file: &str) -> Result<Vec<u8>, String> {
        let mut url = self.resolve_url(file);
        for _ in 0..4 {
            let response = self.request(&url, None)?;
            if response.status().is_redirection() {
                let location = response
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|value| value.to_str().ok())
                    .ok_or_else(|| format!("{url}: redirect without a location"))?;
                url = response.url().join(location).map_err(|err| err.to_string())?.to_string();
                continue;
            }
            return read_body(response).map_err(|err| format!("{file}: {err}"));
        }
        Err(format!("{file}: too many redirects"))
    }

    fn local_path(&self, shard: &str, dest: Option<&Path>) -> PathBuf {
        dest.map_or_else(|| self.work.join(shard), Path::to_path_buf)
    }

    /// Fetch `shard` to its local path, resuming a `.part` file, and check its LFS SHA-256.
    fn ensure(&mut self, shard: &str, dest: Option<&Path>, stop: &Stop) -> Result<PathBuf, String> {
        let path = self.local_path(shard, dest);
        let info = self.shards.iter().find(|info| info.name == shard).cloned()
            .ok_or_else(|| format!("unknown shard {shard}"))?;
        if path.exists() {
            let mut valid = false;
            if let Ok(file) = File::open(&path)
                && let Ok(meta) = file.metadata()
                && meta.len() == info.size
            {
                if self.payload.contains_key(shard) {
                    return Ok(path);
                }
                let (mut whole, mut payload) = (StreamHasher::new(), StreamHasher::new());
                let mut ok = hash_file(&file, 0, info.data_start.min(info.size), &mut whole).is_ok();
                if ok {
                    let mut buf = vec![0u8; 8 * 1024 * 1024];
                    let mut offset = info.data_start;
                    while offset < info.size {
                        let take = ((info.size - offset) as usize).min(buf.len());
                        if crate::weight_digest::read_exact_aligned_at(&file, offset, &mut buf[..take]).is_err() {
                            ok = false;
                            break;
                        }
                        whole.update(&buf[..take]);
                        payload.update(&buf[..take]);
                        offset += take as u64;
                    }
                }
                if ok && Some(whole.finalize()) == info.sha256 {
                    self.payload.insert(shard.to_owned(), payload.finalize());
                    valid = true;
                }
            }
            if valid {
                return Ok(path);
            }
            // Remove a corrupt or truncated staged copy instead of leaving a sticky failure.
            self.payload.remove(shard);
            let _ = fs::remove_file(&path);
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|err| err.to_string())?;
        }
        if let Some(local) = self.reuse.get(shard).cloned() {
            let file = File::open(&local).map_err(|err| format!("{}: {err}", local.display()))?;
            let (mut whole, mut payload) = (StreamHasher::new(), StreamHasher::new());
            hash_file(&file, 0, info.data_start.min(info.size), &mut whole)?;
            let mut buf = vec![0u8; 8 * 1024 * 1024];
            let mut offset = info.data_start;
            while offset < info.size {
                let take = ((info.size - offset) as usize).min(buf.len());
                crate::weight_digest::read_exact_aligned_at(&file, offset, &mut buf[..take]).map_err(|err| err.to_string())?;
                whole.update(&buf[..take]);
                payload.update(&buf[..take]);
                offset += take as u64;
            }
            if file.metadata().map_err(|err| err.to_string())?.len() != info.size || Some(whole.finalize()) != info.sha256 {
                return Err(format!("{}: does not match {shard} at {}", local.display(), self.commit));
            }
            writer::place_file(&local, &path, false).map_err(|err| format!("{}: {err}", path.display()))?;
            self.payload.insert(shard.to_owned(), payload.finalize());
            return Ok(path);
        }
        let part = writer::part_path(&path);
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&part)
            .map_err(|err| format!("{}: {err}", part.display()))?;
        writer::nocache(&file).map_err(|err| err.to_string())?;
        let actual_len = file.metadata().map_err(|err| err.to_string())?.len();
        let mut done = if actual_len > info.size {
            0
        } else {
            // Resume at a chunk boundary and rehash what is already on disk.
            actual_len - (actual_len % writer::ALIGN as u64)
        };
        if done >= 8 {
            let mut len_bytes = [0u8; 8];
            let expected_header_len = info.data_start.saturating_sub(8);
            if file.read_exact_at(&mut len_bytes, 0).is_err()
                || u64::from_le_bytes(len_bytes) != expected_header_len
            {
                done = 0;
            } else if done >= info.data_start {
                let mut header_json = vec![0u8; expected_header_len as usize];
                if file.read_exact_at(&mut header_json, 8).is_err()
                    || crate::moss_lora::sha256_bytes(&header_json) != info.header_sha256
                {
                    done = 0;
                }
            }
        }
        file.set_len(done).map_err(|err| err.to_string())?;
        let mut whole = StreamHasher::new();
        let mut payload = StreamHasher::new();
        hash_file(&file, 0, done, &mut whole)?;
        if done > info.data_start {
            hash_file(&file, info.data_start, done, &mut payload)?;
        }
        while done < info.size {
            let end = (done + self.chunk).min(info.size);
            let bytes = self.range(shard, done, end)?;
            file.write_all_at(&bytes, done).map_err(|err| err.to_string())?;
            file.sync_data().map_err(|err| err.to_string())?;
            whole.update(&bytes);
            let skip = info.data_start.saturating_sub(done).min(bytes.len() as u64) as usize;
            payload.update(&bytes[skip..]);
            done = end;
            stop.check(&Point::Fetched { shard, bytes: done })?;
        }
        if Some(whole.finalize()) != info.sha256 {
            drop(file);
            let _ = fs::remove_file(&part);
            return Err(format!(
                "{shard}: SHA-256 does not match its LFS object {}",
                info.sha256.map(|sha| hex_sha256(&sha)).unwrap_or_default()
            ));
        }
        writer::full_sync(&file).map_err(|err| err.to_string())?;
        file.flush().map_err(|err| err.to_string())?;
        drop(file);
        fs::rename(&part, &path).map_err(|err| format!("{}: {err}", path.display()))?;
        writer::sync_dir(path.parent().unwrap_or(Path::new("."))).map_err(|err| err.to_string())?;
        self.payload.insert(shard.to_owned(), payload.finalize());
        Ok(path)
    }
}

/// The whole body, read with `std::io::Read` so the client's timeout limits each read.
fn read_body(mut response: reqwest::blocking::Response) -> io::Result<Vec<u8>> {
    let mut body = Vec::with_capacity(response.content_length().unwrap_or(0).min(1 << 30) as usize);
    io::Read::read_to_end(&mut response, &mut body)?;
    Ok(body)
}

fn hash_file(file: &File, start: u64, end: u64, hasher: &mut StreamHasher) -> Result<(), String> {
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    let mut offset = start;
    while offset < end {
        let take = ((end - offset) as usize).min(buf.len());
        crate::weight_digest::read_exact_aligned_at(file, offset, &mut buf[..take]).map_err(|err| err.to_string())?;
        hasher.update(&buf[..take]);
        offset += take as u64;
    }
    Ok(())
}
