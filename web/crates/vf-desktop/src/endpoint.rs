//! Single-owner harness discovery and background daemon spawning.

use std::fs::{self, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::http_sse::{HttpRequest, http_request};

pub const WRITE_LOCK_PROTOCOL: i64 = 4;
pub const DEFAULT_TOKEN_ENV: &str = "VF_HARNESS_TOKEN";
pub const HARNESS_URL_ENV: &str = "VF_HARNESS_URL";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EndpointConfig {
    pub connect: Option<String>,
    pub data_dir: Option<PathBuf>,
    pub token_env: String,
}

impl Default for EndpointConfig {
    fn default() -> Self {
        Self {
            connect: None,
            data_dir: None,
            token_env: DEFAULT_TOKEN_ENV.to_owned(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedEndpoint {
    pub base_url: String,
    pub bearer_token: Option<String>,
    pub auth_required: bool,
    pub spawned_daemon: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct ServeInfo {
    pub pid: u32,
    pub listen_url: String,
    pub bind_addr: String,
    pub auth_required: bool,
    pub write_lock_protocol: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DaemonLockState {
    Active,
    Free,
}

/// Validates an HTTP or HTTPS base URL and strips trailing slashes.
pub fn validate_connect_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .ok_or_else(|| format!("connect URL must use http:// or https://: {trimmed}"))?;
    if trimmed
        .bytes()
        .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return Err(format!(
            "connect URL contains invalid whitespace: {trimmed}"
        ));
    }
    let authority = rest.split('/').next().unwrap_or("");
    if authority.is_empty() || authority.starts_with(':') {
        return Err(format!("connect URL is missing a host: {trimmed}"));
    }
    let cleaned = trimmed.trim_end_matches('/');
    if cleaned == "http:" || cleaned == "https:" {
        return Err(format!("connect URL is missing a host: {trimmed}"));
    }
    Ok(cleaned.to_owned())
}

pub fn user_home() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|dir| dir.is_absolute())
}

pub fn expand_tilde_with_home(raw: &Path, home: Option<&Path>) -> Result<PathBuf, String> {
    let home = home.filter(|dir| dir.is_absolute());
    if raw == Path::new("~") {
        return home
            .map(Path::to_path_buf)
            .ok_or_else(|| "HOME is not set to an absolute path".to_owned());
    }
    if let Ok(rest) = raw.strip_prefix("~") {
        let home = home.ok_or_else(|| "HOME is not set to an absolute path".to_owned())?;
        return Ok(home.join(rest));
    }
    Ok(raw.to_path_buf())
}

pub fn resolve_vesperforge_home() -> Option<PathBuf> {
    let vf_home = std::env::var_os("VESPERFORGE_HOME").filter(|v| !v.is_empty());
    let home = user_home();
    if let Some(raw) = vf_home {
        return expand_tilde_with_home(Path::new(&raw), home.as_deref()).ok();
    }
    home.map(|dir| dir.join(".vesperforge"))
}

pub fn resolve_data_dir(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(dir) = explicit {
        return expand_tilde_with_home(dir, user_home().as_deref());
    }
    resolve_vesperforge_home()
        .map(|home| home.join("state").join("harness"))
        .ok_or_else(|| "HOME is not set, pass --data-dir".to_owned())
}

/// Probes `<data_dir>/locks/daemon.lock` with a non-blocking exclusive flock and closes it immediately.
#[cfg(unix)]
pub fn probe_daemon_lock(data_dir: &Path) -> io::Result<DaemonLockState> {
    use std::os::fd::AsRawFd;

    let lock_path = data_dir.join("locks").join("daemon.lock");
    let file = match OpenOptions::new().read(true).write(true).open(&lock_path) {
        Ok(file) => file,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(DaemonLockState::Free),
        Err(err) => return Err(err),
    };
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc == 0 {
        drop(file);
        return Ok(DaemonLockState::Free);
    }
    let err = io::Error::last_os_error();
    drop(file);
    if err.kind() == io::ErrorKind::WouldBlock {
        Ok(DaemonLockState::Active)
    } else {
        Err(err)
    }
}

#[cfg(not(unix))]
pub fn probe_daemon_lock(_data_dir: &Path) -> io::Result<DaemonLockState> {
    Ok(DaemonLockState::Free)
}

pub fn read_serve_info(data_dir: &Path) -> Result<ServeInfo, String> {
    let path = data_dir.join("locks").join("serve.json");
    let raw = fs::read_to_string(&path).map_err(|err| format!("read {}: {err}", path.display()))?;
    let mut info: ServeInfo =
        serde_json::from_str(&raw).map_err(|err| format!("parse {}: {err}", path.display()))?;
    if info.write_lock_protocol != WRITE_LOCK_PROTOCOL {
        return Err(format!(
            "unsupported write lock protocol {}, expected {WRITE_LOCK_PROTOCOL}",
            info.write_lock_protocol
        ));
    }
    info.listen_url = validate_connect_url(&info.listen_url)?;
    Ok(info)
}

/// Returns active serve metadata only when `daemon.lock` is held by a live process.
/// A leftover `serve.json` with a free lock is treated as stale and ignored.
pub fn discover_active_serve(data_dir: &Path) -> Result<Option<ServeInfo>, String> {
    match probe_daemon_lock(data_dir)
        .map_err(|err| format!("probe daemon lock in {}: {err}", data_dir.display()))?
    {
        DaemonLockState::Free => Ok(None),
        DaemonLockState::Active => read_serve_info(data_dir).map(Some),
    }
}

const DEFAULT_SYSTEM_PATH_DIRS: [&str; 4] = ["/usr/bin", "/bin", "/usr/sbin", "/sbin"];
const PREFERRED_TOOL_PATH_DIRS: [&str; 3] =
    ["/opt/homebrew/bin", "/opt/homebrew/sbin", "/usr/local/bin"];

/// Builds a deduplicated `PATH` for a spawned background daemon so Finder launches still find
/// user and Homebrew developer tools alongside standard system directories.
pub fn build_daemon_path(existing_path: Option<&str>, home: Option<&Path>) -> String {
    let mut entries: Vec<String> = Vec::new();
    let mut push_unique = |dir: &str| {
        let trimmed = dir.trim();
        if !trimmed.is_empty() && !entries.iter().any(|existing| existing == trimmed) {
            entries.push(trimmed.to_owned());
        }
    };

    if let Some(raw) = existing_path {
        for dir in raw.split(':') {
            let trimmed = dir.trim();
            if !trimmed.is_empty() && !DEFAULT_SYSTEM_PATH_DIRS.contains(&trimmed) {
                push_unique(trimmed);
            }
        }
    }

    for dir in PREFERRED_TOOL_PATH_DIRS {
        push_unique(dir);
    }

    if let Some(home_dir) = home.filter(|dir| !dir.as_os_str().is_empty()) {
        for rel in [".vesperforge/bin", ".cargo/bin"] {
            let joined = home_dir.join(rel);
            if let Some(s) = joined.to_str() {
                push_unique(s);
            }
        }
    }

    if let Some(raw) = existing_path {
        for dir in raw.split(':') {
            push_unique(dir);
        }
    }

    for dir in DEFAULT_SYSTEM_PATH_DIRS {
        push_unique(dir);
    }

    entries.join(":")
}

fn spawn_daemon_reaper(mut child: Child) {
    let _ = std::thread::Builder::new()
        .name("vf-daemon-reaper".to_owned())
        .spawn(move || {
            let _ = child.wait();
        });
}

fn reap_failed_child(child: &mut Child) {
    if matches!(child.try_wait(), Ok(None)) {
        let _ = child.kill();
        let _ = child.wait();
    }
}

pub fn locate_harness_binary() -> Result<PathBuf, String> {
    if let Some(explicit) = std::env::var_os("VESPERFORGE_HARNESS_BIN").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(explicit);
        if path.is_file() {
            return Ok(path);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("vesperforge-harness");
        if sibling.is_file() {
            return Ok(sibling);
        }
    }
    if let Some(home) = user_home() {
        let local = home
            .join(".vesperforge")
            .join("bin")
            .join("vesperforge-harness");
        if local.is_file() {
            return Ok(local);
        }
    }
    let homebrew = PathBuf::from("/opt/homebrew/bin/vesperforge-harness");
    if homebrew.is_file() {
        return Ok(homebrew);
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join("vesperforge-harness");
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    Err("could not locate vesperforge-harness binary".to_owned())
}

pub fn probe_http_ready(base_url: &str, token: Option<&str>) -> Result<bool, String> {
    let mut headers = Vec::new();
    if let Some(secret) = token {
        headers.push(("Authorization".to_owned(), format!("Bearer {secret}")));
    }
    let req = HttpRequest {
        method: "GET".to_owned(),
        url: format!("{base_url}/v1/models"),
        headers,
        body: None,
        timeout: Some(Duration::from_secs(2)),
        max_bytes: None,
    };
    match http_request(&req) {
        Ok(resp) => Ok(resp.status == 200 || resp.status == 401),
        Err(_) => Ok(false),
    }
}

pub fn resolve_or_spawn_endpoint(cfg: &EndpointConfig) -> Result<ResolvedEndpoint, String> {
    let token_env = if cfg.token_env.is_empty() {
        DEFAULT_TOKEN_ENV
    } else {
        cfg.token_env.as_str()
    };
    let env_token = std::env::var(token_env).ok().filter(|v| !v.is_empty());

    let explicit_url = cfg.connect.clone().or_else(|| {
        std::env::var(HARNESS_URL_ENV)
            .ok()
            .filter(|v| !v.is_empty())
    });
    if let Some(raw_url) = explicit_url {
        let base_url = validate_connect_url(&raw_url)?;
        let bearer_token = crate::keychain::resolve_bearer_token(env_token, || {
            crate::keychain::load_bearer_token(&base_url)
        });
        return Ok(ResolvedEndpoint {
            base_url,
            bearer_token,
            auth_required: false,
            spawned_daemon: false,
        });
    }

    let data_dir = resolve_data_dir(cfg.data_dir.as_deref())?;
    if probe_daemon_lock(&data_dir).map_err(|err| format!("probe daemon lock: {err}"))?
        == DaemonLockState::Active
    {
        let info = wait_for_serve_info(&data_dir, Duration::from_millis(500))?;
        let bearer_token = crate::keychain::resolve_bearer_token(env_token, || {
            crate::keychain::load_bearer_token(&info.listen_url)
        });
        if !probe_http_ready(&info.listen_url, bearer_token.as_deref())? {
            return Err(format!(
                "harness daemon at {} did not answer /v1/models",
                info.listen_url
            ));
        }
        return Ok(ResolvedEndpoint {
            base_url: info.listen_url,
            bearer_token,
            auth_required: info.auth_required,
            spawned_daemon: false,
        });
    }

    let bin = locate_harness_binary()?;
    let mut child = spawn_detached_serve(&bin, &data_dir, &[])?;
    let info = wait_for_spawned_serve(
        &mut child,
        &data_dir,
        env_token.as_deref(),
        Duration::from_secs(5),
    )?;
    spawn_daemon_reaper(child);
    let bearer_token = crate::keychain::resolve_bearer_token(env_token, || {
        crate::keychain::load_bearer_token(&info.listen_url)
    });
    Ok(ResolvedEndpoint {
        base_url: info.listen_url,
        bearer_token,
        auth_required: info.auth_required,
        spawned_daemon: true,
    })
}

fn wait_for_serve_info(data_dir: &Path, budget: Duration) -> Result<ServeInfo, String> {
    let deadline = Instant::now() + budget;
    let backoffs = [5u64, 15, 30, 60];
    let mut step = 0usize;
    loop {
        match read_serve_info(data_dir) {
            Ok(info) => return Ok(info),
            Err(err) => {
                if Instant::now() >= deadline {
                    return Err(format!("serve.json was not ready: {err}"));
                }
            }
        }
        let wait_ms = backoffs.get(step).copied().unwrap_or(60);
        step += 1;
        std::thread::sleep(Duration::from_millis(wait_ms));
    }
}

fn wait_for_spawned_serve(
    child: &mut Child,
    data_dir: &Path,
    token: Option<&str>,
    budget: Duration,
) -> Result<ServeInfo, String> {
    let deadline = Instant::now() + budget;
    let mut last_err = "daemon lock not held yet".to_owned();
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            let tail = read_serve_log_tail(data_dir);
            return Err(format!(
                "harness daemon exited early with {status}{}",
                if tail.is_empty() {
                    String::new()
                } else {
                    format!(": {tail}")
                }
            ));
        }
        if let Ok(DaemonLockState::Active) = probe_daemon_lock(data_dir) {
            match read_serve_info(data_dir) {
                Ok(info) => match probe_http_ready(&info.listen_url, token) {
                    Ok(true) => return Ok(info),
                    Ok(false) => {
                        last_err = format!("waiting for {} to answer /v1/models", info.listen_url);
                    }
                    Err(err) => {
                        reap_failed_child(child);
                        return Err(err);
                    }
                },
                Err(err) => last_err = err,
            }
        }
        if Instant::now() >= deadline {
            reap_failed_child(child);
            let tail = read_serve_log_tail(data_dir);
            return Err(format!(
                "timed out waiting for harness daemon: {last_err}{}",
                if tail.is_empty() {
                    String::new()
                } else {
                    format!(" ({tail})")
                }
            ));
        }
        std::thread::sleep(Duration::from_millis(40));
    }
}

fn read_serve_log_tail(data_dir: &Path) -> String {
    let Ok(raw) = fs::read_to_string(data_dir.join("logs").join("serve.log")) else {
        return String::new();
    };
    let trimmed = raw.trim();
    let tail_start = trimmed.len().saturating_sub(512);
    let safe_start = trimmed.ceil_char_boundary(tail_start);
    trimmed.get(safe_start..).unwrap_or(trimmed).to_owned()
}

/// Spawns a detached `vesperforge-harness serve --service` daemon with explicit listen address
/// and environment overrides, then waits until its `serve.json` and HTTP endpoint are ready.
pub fn spawn_and_wait_service_daemon(
    bin: &Path,
    data_dir: &Path,
    listen_addr: Option<&str>,
    extra_env: &[(&str, &str)],
    probe_token: Option<&str>,
) -> Result<ServeInfo, String> {
    let mut child = spawn_detached_serve_with_options(bin, data_dir, listen_addr, extra_env)?;
    let info = wait_for_spawned_serve(&mut child, data_dir, probe_token, Duration::from_secs(5))?;
    spawn_daemon_reaper(child);
    Ok(info)
}

fn spawn_detached_serve(
    bin: &Path,
    data_dir: &Path,
    extra_env: &[(&str, &str)],
) -> Result<Child, String> {
    spawn_detached_serve_with_options(bin, data_dir, None, extra_env)
}

fn spawn_detached_serve_with_options(
    bin: &Path,
    data_dir: &Path,
    listen_addr: Option<&str>,
    extra_env: &[(&str, &str)],
) -> Result<Child, String> {
    let logs_dir = data_dir.join("logs");
    fs::create_dir_all(&logs_dir)
        .map_err(|err| format!("create logs dir {}: {err}", logs_dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&logs_dir, fs::Permissions::from_mode(0o700));
    }
    let log_path = logs_dir.join("serve.log");
    let log_file = open_private_append(&log_path)
        .map_err(|err| format!("open {}: {err}", log_path.display()))?;

    let mut cmd = Command::new(bin);
    cmd.args(["serve", "--service", "--data-dir"]).arg(data_dir);
    if let Some(addr) = listen_addr {
        cmd.args(["--listen", addr]);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::from(log_file));
    if !extra_env.iter().any(|(k, _)| *k == "PATH") {
        let existing = std::env::var("PATH").ok();
        let home = user_home();
        cmd.env(
            "PATH",
            build_daemon_path(existing.as_deref(), home.as_deref()),
        );
    }
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    cmd.spawn()
        .map_err(|err| format!("spawn {}: {err}", bin.display()))
}

#[cfg(unix)]
fn open_private_append(path: &Path) -> io::Result<fs::File> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(path)?;
    file.set_permissions(fs::Permissions::from_mode(0o600))?;
    Ok(file)
}

#[cfg(not(unix))]
fn open_private_append(path: &Path) -> io::Result<fs::File> {
    OpenOptions::new().create(true).append(true).open(path)
}

#[cfg(test)]
mod tests {
    use std::fs::{self, OpenOptions};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{
        DaemonLockState, ServeInfo, WRITE_LOCK_PROTOCOL, build_daemon_path, discover_active_serve,
        probe_daemon_lock, read_serve_info, validate_connect_url,
    };

    static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_data_dir() -> PathBuf {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("vf-desktop-endpoint-{}-{seq}", std::process::id()));
        let _ = fs::create_dir_all(dir.join("locks"));
        dir
    }

    #[test]
    fn validate_connect_url_accepts_http_https_and_rejects_invalid() {
        assert_eq!(
            validate_connect_url("http://127.0.0.1:7878/"),
            Ok("http://127.0.0.1:7878".to_owned())
        );
        assert_eq!(
            validate_connect_url(" https://harness.example.com:8443/// "),
            Ok("https://harness.example.com:8443".to_owned())
        );
        assert!(validate_connect_url("ws://127.0.0.1:7878").is_err());
        assert!(validate_connect_url("http://").is_err());
        assert!(validate_connect_url("http://127.0.0.1:7878/bad path").is_err());
    }

    #[test]
    fn discover_active_serve_ignores_stale_serve_json_when_lock_is_free() {
        let dir = temp_data_dir();
        let serve_path = dir.join("locks").join("serve.json");
        let info = ServeInfo {
            pid: 999_999,
            listen_url: "http://127.0.0.1:7878".to_owned(),
            bind_addr: "127.0.0.1:7878".to_owned(),
            auth_required: false,
            write_lock_protocol: WRITE_LOCK_PROTOCOL,
        };
        let Ok(raw) = serde_json::to_vec(&info) else {
            panic!("serialize serve info");
        };
        assert!(fs::write(&serve_path, raw).is_ok());

        assert_eq!(probe_daemon_lock(&dir).ok(), Some(DaemonLockState::Free));
        assert_eq!(discover_active_serve(&dir), Ok(None));
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn discover_active_serve_reads_serve_json_when_lock_is_held_and_validates_protocol() {
        use std::os::fd::AsRawFd;

        let dir = temp_data_dir();
        let lock_path = dir.join("locks").join("daemon.lock");
        let serve_path = dir.join("locks").join("serve.json");
        let Ok(lock_file) = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
        else {
            panic!("open lock file");
        };
        let rc = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        assert_eq!(rc, 0);

        let info = ServeInfo {
            pid: std::process::id(),
            listen_url: "http://127.0.0.1:7878/".to_owned(),
            bind_addr: "0.0.0.0:7878".to_owned(),
            auth_required: true,
            write_lock_protocol: WRITE_LOCK_PROTOCOL,
        };
        let Ok(raw) = serde_json::to_vec(&info) else {
            panic!("serialize serve info");
        };
        assert!(fs::write(&serve_path, raw).is_ok());

        let discovered = discover_active_serve(&dir);
        let Ok(Some(parsed)) = discovered else {
            panic!("expected active serve info, got {discovered:?}");
        };
        assert_eq!(parsed.listen_url, "http://127.0.0.1:7878");
        assert!(parsed.auth_required);

        let bad_proto = ServeInfo {
            write_lock_protocol: WRITE_LOCK_PROTOCOL + 1,
            ..info
        };
        let Ok(bad_raw) = serde_json::to_vec(&bad_proto) else {
            panic!("serialize bad serve info");
        };
        assert!(fs::write(&serve_path, bad_raw).is_ok());
        assert!(read_serve_info(&dir).is_err());

        drop(lock_file);
        assert_eq!(probe_daemon_lock(&dir).ok(), Some(DaemonLockState::Free));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_daemon_path_augments_minimal_finder_path_and_deduplicates() {
        let home = Path::new("/Users/example");
        let from_finder = build_daemon_path(Some("/usr/bin:/bin:/usr/sbin:/sbin"), Some(home));
        let parts: Vec<&str> = from_finder.split(':').collect();
        assert_eq!(
            parts,
            vec![
                "/opt/homebrew/bin",
                "/opt/homebrew/sbin",
                "/usr/local/bin",
                "/Users/example/.vesperforge/bin",
                "/Users/example/.cargo/bin",
                "/usr/bin",
                "/bin",
                "/usr/sbin",
                "/sbin",
            ]
        );

        let with_custom = build_daemon_path(
            Some("/custom/bin:/opt/homebrew/bin:/usr/bin:/custom/bin"),
            Some(home),
        );
        let custom_parts: Vec<&str> = with_custom.split(':').collect();
        assert_eq!(custom_parts.first().copied(), Some("/custom/bin"));
        assert_eq!(
            custom_parts
                .iter()
                .filter(|dir| **dir == "/opt/homebrew/bin")
                .count(),
            1
        );
        assert_eq!(
            custom_parts
                .iter()
                .filter(|dir| **dir == "/custom/bin")
                .count(),
            1
        );
        assert!(custom_parts.contains(&"/Users/example/.vesperforge/bin"));
        assert!(custom_parts.contains(&"/Users/example/.cargo/bin"));
        assert!(custom_parts.contains(&"/sbin"));

        let without_env = build_daemon_path(None, None);
        assert!(without_env.contains("/opt/homebrew/bin"));
        assert!(without_env.contains("/usr/bin"));
    }
}
