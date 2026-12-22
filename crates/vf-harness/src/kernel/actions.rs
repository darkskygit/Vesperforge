use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::ffi::{CStr, CString};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, atomic::Ordering};
use std::time::SystemTime;
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde_json::{Value, json};
use tokio::sync::watch;
use vf_harness_proto::events::{Envelope, HostAction, ServerEvent};
use vf_harness_proto::ext::{Origin, PluginRunner, PluginToolClass, SandboxMode};
use vf_harness_proto::session::{PermissionRisk, PluginPermission, PluginPermissionDiff, PluginTier, PreviousTrustInfo};
use vf_harness_proto::tree::{OpId, SessionAddr};

use super::{Ack, KernelError, SessionKernel, lock, op_fingerprint, tree};
use crate::ext::breaker::Health;
use crate::ext::decl::CliTemplateArg;
use crate::ext::manifest::Manifest;
use crate::ext::reload::{PluginPreview, ReloadAuthorization, ReloadRollback, ReloadStage};
use crate::ext::trust::{PluginContent, surface_mime};

const BUILTIN_GLOBAL_PLUGINS: &[(&CStr, &[(&str, &str)])] = &[(
    c"image-studio",
    &[
        ("plugin.toml", include_str!("../../../../plugins/image-studio/plugin.toml")),
        ("src/01_core.js", include_str!("../../../../plugins/image-studio/src/01_core.js")),
        ("src/02_compose.js", include_str!("../../../../plugins/image-studio/src/02_compose.js")),
        ("src/03_catalog.js", include_str!("../../../../plugins/image-studio/src/03_catalog.js")),
        ("src/04_projections.js", include_str!("../../../../plugins/image-studio/src/04_projections.js")),
        ("src/05_mutations.js", include_str!("../../../../plugins/image-studio/src/05_mutations.js")),
        ("src/06_tools.js", include_str!("../../../../plugins/image-studio/src/06_tools.js")),
        ("src/07_service.js", include_str!("../../../../plugins/image-studio/src/07_service.js")),
        ("src/08_stage.js", include_str!("../../../../plugins/image-studio/src/08_stage.js")),
        ("src/09_blocks.js", include_str!("../../../../plugins/image-studio/src/09_blocks.js")),
        ("src/10_subjects.js", include_str!("../../../../plugins/image-studio/src/10_subjects.js")),
        ("src/11_layout.js", include_str!("../../../../plugins/image-studio/src/11_layout.js")),
        ("src/12_index.js", include_str!("../../../../plugins/image-studio/src/12_index.js")),
        ("src/13_v2_domain.js", include_str!("../../../../plugins/image-studio/src/13_v2_domain.js")),
    ],
)];

fn builtin_subdir(dir: &fs::File, name: &CStr) -> io::Result<fs::File> {
    use super::plugin_docs::subdir;
    match subdir(dir, name, false) {
        Err(err) if err.kind() == io::ErrorKind::NotFound => subdir(dir, name, true),
        result => result,
    }
}

fn release_builtin_file(dir: &fs::File, rel_path: &str, content: &str) -> io::Result<()> {
    let mut parts = rel_path.split('/').peekable();
    let mut current = dir.try_clone()?;
    while let Some(part) = parts.next() {
        let name = CString::new(part)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid built-in plugin path"))?;
        if parts.peek().is_some() {
            current = builtin_subdir(&current, &name)?;
        } else {
            return release_builtin_file_at(&current, &name, content);
        }
    }
    Err(io::Error::new(io::ErrorKind::InvalidInput, "empty built-in plugin path"))
}

fn release_builtin_file_at(dir: &fs::File, name: &CStr, content: &str) -> io::Result<()> {
    use super::memory;
    match memory::open_at(dir, name, libc::O_RDONLY | libc::O_NONBLOCK) {
        Ok(file) if file.metadata()?.is_file() => {
            let mut current = Vec::new();
            file.take(content.len() as u64 + 1).read_to_end(&mut current)?;
            if current == content.as_bytes() {
                return Ok(());
            }
        }
        Ok(_) => return Err(io::Error::new(io::ErrorKind::InvalidData, "built-in plugin file is not a regular file")),
        Err(err) if err.kind() == io::ErrorKind::NotFound || err.raw_os_error() == Some(libc::ELOOP) => {}
        Err(err) => return Err(err),
    }
    memory::atomic_write_private_at(dir, name, content)
}

pub(super) struct GlobalPlugin {
    enabled: bool,
    manifest: Option<Manifest>,
    content_hash: Option<String>,
    diagnostic: Option<vf_harness_proto::session::ManifestDiagnostic>,
}

pub(super) struct PendingReload {
    addr: SessionAddr,
    op: Option<OpId>,
    hash: String,
    cancel: watch::Sender<bool>,
}

struct ReloadSlot<'a> {
    kernel: &'a SessionKernel,
    key: (PathBuf, String),
}

impl Drop for ReloadSlot<'_> {
    fn drop(&mut self) {
        lock(&self.kernel.inner.plugin_reloads).remove(&self.key);
    }
}

#[derive(PartialEq, Eq)]
struct Stat {
    kind: fs::FileType,
    len: u64,
    modified: SystemTime,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
    names: BTreeSet<std::ffi::OsString>,
}

fn stat(path: &Path, directory: bool) -> io::Result<Option<Stat>> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err),
    };
    let names = if directory && meta.is_dir() {
        fs::read_dir(path)?.map(|entry| entry.map(|entry| entry.file_name())).collect::<io::Result<_>>()?
    } else {
        BTreeSet::new()
    };
    Ok(Some(Stat {
        kind: meta.file_type(), len: meta.len(), modified: meta.modified()?,
        #[cfg(unix)]
        identity: (meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec()),
        names,
    }))
}

type PluginFiles = BTreeMap<PathBuf, (bool, io::Result<Option<Stat>>)>;

pub(super) struct WorkspacePluginStamp {
    addr: SessionAddr,
    revision: (u64, u64),
    disabled: BTreeSet<String>,
    files: PluginFiles,
}

fn directories(workspace: &Path) -> Vec<PathBuf> {
    find_directories(workspace, &mut |_, _| {})
}

fn find_directories(workspace: &Path, observe: &mut dyn FnMut(&Path, bool)) -> Vec<PathBuf> {
    let mut paths = vec![PathBuf::from(".vf")];
    for root in [".vf", ".vf/plugins"] {
        observe(&workspace.join(root), true);
        if let Ok(entries) = std::fs::read_dir(workspace.join(root)) {
            paths.extend(entries.flatten().filter_map(|entry| {
                entry
                    .file_type()
                    .ok()?
                    .is_dir()
                    .then(|| Path::new(root).join(entry.file_name()))
            }));
        }
    }
    paths.retain(|path| {
        let directory = workspace.join(path);
        let manifest = directory.join("plugin.toml");
        observe(&directory, false);
        observe(&manifest, false);
        manifest.is_file()
    });
    paths.sort();
    paths
}

fn needs_grant(preview: &PluginPreview) -> bool {
    preview.has_surfaces || preview.manifest.requires_execution_trust()
}

fn string<'a>(input: &'a Value, field: &str) -> Result<&'a str, KernelError> {
    input[field]
        .as_str()
        .filter(|value| !value.is_empty())
        .ok_or_else(|| KernelError::Invalid(format!("missing {field}")))
}

fn permission_text(item: &PluginPermission) -> String {
    format!("{} {}", item.verb, item.detail)
}

fn capability_labels(manifest: &Manifest) -> Vec<String> {
    let capabilities = &manifest.capabilities;
    [
        (!capabilities.commands.is_empty(), "commands"),
        (!capabilities.tools.is_empty(), "tools"),
        (!capabilities.points.is_empty(), "hooks"),
        (!capabilities.slots.is_empty(), "views"),
        (capabilities.state, "state"),
        (capabilities.service.is_some(), "services"),
        (capabilities.network.is_some(), "network"),
        (capabilities.docs.is_some(), "documents"),
        (capabilities.records.is_some(), "records"),
        (!capabilities.tasks.is_empty(), "backend tasks"),
    ]
    .into_iter()
    .filter(|(enabled, _)| *enabled)
    .map(|(_, label)| label.to_owned())
    .collect()
}

pub(super) fn disabled_plugins(
    conn: &Connection,
    session: i64,
) -> Result<BTreeSet<String>, KernelError> {
    let mut stmt =
        conn.prepare_cached("SELECT plugin_id FROM session_plugin_disabled WHERE session_id = ?1")?;
    Ok(stmt
        .query_map([session], |row| row.get(0))?
        .collect::<rusqlite::Result<_>>()?)
}

fn update_disabled(
    conn: &Connection,
    session: i64,
    id: &str,
    disabled: bool,
) -> Result<(), KernelError> {
    if disabled {
        conn.execute(
            "INSERT INTO session_plugin_disabled (session_id, plugin_id, updated_ms) VALUES (?1, ?2, ?3)
             ON CONFLICT (session_id, plugin_id) DO UPDATE SET updated_ms = excluded.updated_ms",
            params![session, id, super::db::now_ms()],
        )?;
    } else {
        conn.execute(
            "DELETE FROM session_plugin_disabled WHERE session_id = ?1 AND plugin_id = ?2",
            params![session, id],
        )?;
    }
    Ok(())
}

pub(super) fn plugin_registrations(
    conn: &Connection,
    session: i64,
    branch: &str,
) -> Result<Vec<Value>, KernelError> {
    let mut stmt = conn.prepare_cached(
        "SELECT json_remove(json_extract(payload_json, '$.ev.value'), '$.theme') FROM (
             SELECT payload_json,
                    ROW_NUMBER() OVER (
                        PARTITION BY json_extract(payload_json, '$.ev.plugin_id') ORDER BY seq DESC
                    ) AS position
             FROM change_log WHERE session_id = ?1
               AND json_extract(payload_json, '$.addr.branch') = ?2
               AND json_extract(payload_json, '$.ev.scope') = 'plugin_trust'
         ) WHERE position = 1
             AND COALESCE(json_extract(payload_json, '$.ev.value.removed'), 0) = 0",
    )?;
    let disabled = disabled_plugins(conn, session)?;
    let rows = stmt.query_map(params![session, branch], |row| row.get::<_, String>(0))?;
    rows.map(|value| {
        let mut entry: Value =
            serde_json::from_str(&value?).map_err(|err| KernelError::Invalid(err.to_string()))?;
        entry["disabled"] = json!(
            entry["id_conflict"] == true || entry["plugin_id"]
                .as_str()
                .is_some_and(|id| disabled.contains(id))
        );
        Ok(entry)
    })
    .collect()
}

fn disabled_events(
    tx: &Transaction<'_>,
    addr: &SessionAddr,
    session: i64,
    id: &str,
) -> Result<Vec<Envelope>, KernelError> {
    let mut envs = Vec::new();
    for branch in tree::branches(tx, session, &addr.session)? {
        let target = SessionAddr {
            session: addr.session.clone(),
            branch: branch.id,
        };
        let registration = plugin_registrations(tx, session, &target.branch)?
            .into_iter()
            .find(|entry| entry["plugin_id"] == id && entry["diagnostic"].is_null());
        if let Some(mut value) = registration {
            value["disabled"] = json!(true);
            value["commands"] = json!([]);
            value["keybindings"] = json!([]);
            envs.push(tree::log(
                tx,
                session,
                None,
                &target,
                None,
                ServerEvent::DocPatch {
                    session_uid: addr.session.clone(),
                    scope: "plugin_trust".to_owned(),
                    plugin_id: id.to_owned(),
                    branch_id: Some(target.branch.clone()),
                    key: None,
                    value,
                },
            )?);
        }
    }
    Ok(envs)
}

fn check_revision(
    tx: &Transaction<'_>,
    session: i64,
    addr: &SessionAddr,
    expected: u64,
) -> Result<(), KernelError> {
    tree::branch(tx, session, addr)?;
    let current = tree::last_seq(tx, session, &addr.branch)? + 1;
    if expected != current {
        return Err(KernelError::StaleView { expected, current });
    }
    Ok(())
}

fn action_receipt(
    tx: &Transaction<'_>,
    session: i64,
    addr: &SessionAddr,
    op: &OpId,
    ack: &Ack,
) -> Result<Envelope, KernelError> {
    tree::log(
        tx,
        session,
        Some(&op.0),
        addr,
        ack.run,
        ServerEvent::DocPatch {
            session_uid: addr.session.clone(),
            scope: "host_action".to_owned(),
            plugin_id: "core".to_owned(),
            branch_id: Some(addr.branch.clone()),
            key: None,
            value: json!({ "node": ack.node, "status": ack.status, "branch": ack.branch }),
        },
    )
}

fn receipt_ack(env: &Envelope, duplicate: bool) -> Ack {
    let ServerEvent::DocPatch { value, .. } = &env.ev else {
        unreachable!("host action receipt")
    };
    Ack {
        seq: env.seq,
        run: env.run,
        node: value["node"].as_i64(),
        status: value["status"].as_str().map(str::to_owned),
        branch: value["branch"].as_str().map(str::to_owned),
        duplicate,
        result: None,
    }
}

fn doc_patch_in(
    tx: &Transaction<'_>,
    session: i64,
    addr: &SessionAddr,
    scope: &str,
    id: &str,
    key: Option<String>,
    value: Value,
) -> Result<Vec<Envelope>, KernelError> {
    let mut targets = vec![addr.clone()];
    let registration = scope == "plugin_trust";
    if registration {
        targets.extend(
            tree::branches(tx, session, &addr.session)?
                .into_iter()
                .filter(|branch| branch.id != addr.branch)
                .map(|branch| SessionAddr {
                    session: addr.session.clone(),
                    branch: branch.id,
                }),
        );
    }
    let mut events = Vec::new();
    for target in targets {
        if registration {
            let previous: Option<String> = tx
                .query_row(
                    "SELECT json_extract(payload_json, '$.ev.value')
             FROM change_log WHERE session_id = ?1
               AND json_extract(payload_json, '$.addr.branch') = ?2
               AND json_extract(payload_json, '$.ev.scope') = 'plugin_trust'
               AND json_extract(payload_json, '$.ev.plugin_id') = ?3
             ORDER BY seq DESC LIMIT 1",
                    params![session, target.branch, id],
                    |row| row.get(0),
                )
                .optional()?;
            if (previous.is_none() && target != *addr)
                || previous
                    .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                    .as_ref()
                    == Some(&value)
            {
                continue;
            }
        }
        events.push(tree::log(
            tx,
            session,
            None,
            &target,
            None,
            ServerEvent::DocPatch {
                session_uid: addr.session.clone(),
                scope: scope.to_owned(),
                plugin_id: id.to_owned(),
                branch_id: Some(target.branch.clone()),
                key: key.clone(),
                value: value.clone(),
            },
        )?);
    }
    Ok(events)
}

impl SessionKernel {
    /// Identifies the latest usable workspace plugin registration for the session.
    pub(crate) fn plugin_grant_revision(
        &self,
        addr: &SessionAddr,
        id: &str,
    ) -> Result<u64, KernelError> {
        self.with_db(|conn| self.plugin_grant_revision_in(conn, addr, id))
    }

    pub(super) fn plugin_grant_revision_in(
        &self,
        conn: &Connection,
        addr: &SessionAddr,
        id: &str,
    ) -> Result<u64, KernelError> {
        let session = tree::session(conn, &addr.session)?;
        tree::branch(conn, session.id, addr)?;
        let missing = || KernelError::NotFound("active plugin registration".into());
        let published = self
            .inner
            .registry
            .plugin_doc(Path::new(&session.workspace_root), id)
            .filter(|doc| doc.trusted && doc.health != Health::Quarantined)
            .ok_or_else(missing)?;
        let grant: Option<i64> = conn.query_row(
            "WITH registrations AS (
                SELECT seq, coalesce(
                    json_extract(payload_json, '$.ev.value.content_hash') = ?3
                    AND json_extract(payload_json, '$.ev.value.needs_trust') = 0
                    AND json_extract(payload_json, '$.ev.value.disabled') = 0
                    AND coalesce(json_extract(payload_json, '$.ev.value.removed'), 0) = 0
                    AND json_extract(payload_json, '$.ev.value.diagnostic') IS NULL, 0
                ) AS granted
                FROM change_log JOIN session ON session.id = change_log.session_id
                WHERE session.id = ?1 AND session.archived = 0
                  AND NOT EXISTS (SELECT 1 FROM session_plugin_disabled
                                  WHERE session_id = ?1 AND plugin_id = ?2)
                  AND json_extract(payload_json, '$.ev.scope') = 'plugin_trust'
                  AND json_extract(payload_json, '$.ev.plugin_id') = ?2
             )
             SELECT min(seq) FROM registrations WHERE granted = 1
               AND seq > coalesce((SELECT max(seq) FROM registrations WHERE granted = 0), 0)",
            params![session.id, id, published.content_hash],
            |row| row.get(0),
        )?;
        grant
            .and_then(|seq| u64::try_from(seq).ok())
            .ok_or_else(missing)
    }

    pub(super) fn workspace(&self, addr: &SessionAddr) -> Result<PathBuf, KernelError> {
        self.with_db(|conn| {
            let session = tree::session(conn, &addr.session)?;
            tree::branch(conn, session.id, addr)?;
            Ok(PathBuf::from(session.workspace_root))
        })
    }

    /// Pins the session overlay and project plugins using the current database policy.
    pub fn pin_workspace(
        &self,
        addr: &SessionAddr,
    ) -> Result<crate::ext::RegistrySnapshot, KernelError> {
        self.with_db(|conn| self.pin_workspace_in(conn, addr))
    }

    pub(super) fn pin_workspace_in(
        &self,
        conn: &Connection,
        addr: &SessionAddr,
    ) -> Result<crate::ext::RegistrySnapshot, KernelError> {
        let session = tree::session(conn, &addr.session)?;
        let branch = tree::branch(conn, session.id, addr)?;
        let disabled = disabled_plugins(conn, session.id)?;
        self.refresh_host_prompt(conn, addr, branch.head)?;
        Ok(self.inner.registry.pin_for_workspace(
            addr,
            Path::new(&session.workspace_root),
            &disabled,
        ))
    }

    /// Selects an explicit session or the most recently opened active session outside a team.
    pub fn recovery_address(
        &self,
        session: Option<&str>,
        branch: Option<&str>,
    ) -> Result<Option<SessionAddr>, KernelError> {
        self.with_db(|conn| {
            let uid = match session {
                Some(uid) => Some(uid.to_owned()),
                None => conn.query_row("SELECT uid FROM session WHERE archived = 0 AND id NOT IN (SELECT session_id FROM member)
                    ORDER BY created_ms DESC, id DESC LIMIT 1", [], |row| row.get(0)).optional()?,
            };
            let Some(session) = uid else { return Ok(None) };
            let addr = SessionAddr { session, branch: branch.unwrap_or("main").to_owned() };
            let s = tree::session(conn, &addr.session)?;
            tree::branch(conn, s.id, &addr)?;
            Ok(Some(addr))
        })
    }

    /// Reads the exact asset bytes covered by a project plugin's trust grant.
    pub fn plugin_surface(
        &self,
        session: &str,
        id: &str,
        path: &str,
    ) -> Result<(Vec<u8>, &'static str), KernelError> {
        let denied = || KernelError::Rejected {
            code: "surface_forbidden",
            message: "plugin surface is not available to this session",
        };
        let missing = || KernelError::NotFound("plugin surface is missing".to_owned());
        if path.split('/').any(|part| {
            part.is_empty()
                || part == "."
                || part == ".."
                || part.contains('\\')
                || part.chars().any(char::is_control)
        }) {
            return Err(denied());
        }
        let mime = surface_mime(Path::new(path)).ok_or_else(denied)?;
        let addr = self
            .recovery_address(Some(session), None)?
            .ok_or_else(missing)?;
        let workspace = self
            .workspace(&addr)?
            .canonicalize()
            .map_err(|_| missing())?;
        let disabled =
            self.with_db(|conn| disabled_plugins(conn, tree::session(conn, &addr.session)?.id))?;
        if disabled.contains(id) || self.inner.registry.is_global_plugin_id(id) {
            return Err(denied());
        }
        let mut found = None;
        let host = &self.inner.plugin_host;
        for mut content in directories(&workspace)
            .iter()
            .filter_map(|directory| PluginContent::read(&workspace, directory).ok())
        {
            if content.validated.manifest.id != id {
                continue;
            }
            if found.is_some()
                || !host.trusted(&workspace, id, &content.hash)?
                || host.breaker_for(&workspace)?.health(id, &content.hash) == Health::Quarantined
            {
                return Err(denied());
            }
            found = Some(content.surfaces.remove(&Path::new("surfaces").join(path)));
        }
        found
            .flatten()
            .map(|bytes| (bytes, mime))
            .ok_or_else(missing)
    }

    pub(super) fn doc_patch(
        &self,
        addr: &SessionAddr,
        scope: &str,
        id: &str,
        key: Option<String>,
        value: Value,
    ) -> Result<(), KernelError> {
        let events = self.write(|tx| {
            let session = tree::session(tx, &addr.session)?;
            let mut value = value;
            if scope == "plugin_trust"
                && value.get("removed").and_then(Value::as_bool) != Some(true)
                && let Some(entry) = value.as_object_mut()
            {
                entry.insert(
                    "disabled".to_owned(),
                    json!(self.inner.registry.is_global_plugin_id(id) || disabled_plugins(tx, session.id)?.contains(id)),
                );
            }
            doc_patch_in(tx, session.id, addr, scope, id, key, value)
        })?;
        self.emit(events);
        Ok(())
    }

    fn begin_reload(
        &self,
        workspace: &Path,
        addr: &SessionAddr,
        id: &str,
        hash: &str,
        op: Option<&OpId>,
    ) -> Option<(ReloadSlot<'_>, watch::Receiver<bool>)> {
        let key = (workspace.to_owned(), id.to_owned());
        let mut reloads = lock(&self.inner.plugin_reloads);
        if reloads.contains_key(&key) {
            return None;
        }
        let (cancel, cancelled) = watch::channel(false);
        reloads.insert(
            key.clone(),
            PendingReload {
                addr: addr.clone(),
                op: op.cloned(),
                hash: hash.to_owned(),
                cancel,
            },
        );
        Some((ReloadSlot { kernel: self, key }, cancelled))
    }

    /// Protect listeners owned by the harness or its configured model endpoint.
    pub fn protect_plugin_listener(&self, addr: std::net::SocketAddr) {
        self.inner.plugin_host.network.protect_listener(addr);
    }

    pub async fn protect_plugin_model_endpoint(&self, url: &url::Url) {
        self.inner.plugin_host.network.protect_model(url).await;
    }

    /// Include the shipped plugins when discovering global installations.
    pub fn enable_builtin_plugins(&self) {
        self.inner.builtin_plugins.store(true, Ordering::Release);
    }

    /// Load installed global plugins once before the host accepts plugin requests.
    pub async fn ensure_global_plugins(&self) -> Result<(), KernelError> {
        let mut plugins = self.inner.global_plugins.lock().await;
        if plugins.is_none() {
            *plugins = Some(self.discover_global_plugins(None).await?);
        }
        Ok(())
    }

    async fn stop_global_plugin(&self, id: &str) {
        let previous = self.inner.registry.global_plugin_service(id);
        self.inner.registry.remove_scoped_plugin(None, id);
        if let Some(service) = previous { service.stop().await; }
    }

    async fn discover_global_plugins(&self, reload: Option<&str>)
        -> Result<BTreeMap<String, GlobalPlugin>, KernelError>
    {
        let mut plugins = BTreeMap::new();
        let mut installed = BTreeMap::new();
        if self.inner.builtin_plugins.load(Ordering::Acquire) {
            let data_dir = self.data_dir()?;
            let data = fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
                .open(&data_dir)?;
            let builtins = builtin_subdir(&data, c"builtin-plugins")?;
            for &(id, files) in BUILTIN_GLOBAL_PLUGINS {
                let dir = builtin_subdir(&builtins, id)?;
                for &(name, content) in files {
                    release_builtin_file(&dir, name, content)?;
                }
                let id = id.to_str().expect("built-in plugin id is UTF-8");
                installed.insert(id.to_owned(), (data_dir.clone(), data_dir.join("builtin-plugins").join(id)));
            }
        }
        if let Some(home) = &self.inner.vesperforge_home {
            match fs::read_dir(home.join("plugins")) {
                Ok(entries) => for entry in entries {
                    let entry = entry?;
                    let Ok(id) = entry.file_name().into_string() else { continue; };
                    if entry.file_type()?.is_dir() && entry.path().join("plugin.toml").exists()
                        && super::plugin_docs::validate_name(&id).is_ok()
                    {
                        let path = Path::new("plugins").join(&id);
                        installed.insert(id, (home.clone(), path));
                    }
                },
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        let registry = &self.inner.registry;
        if registry.set_global_plugin_ids(installed.keys().cloned().collect()) {
            self.inner.plugin_stamp_revision.fetch_add(1, Ordering::AcqRel);
        }
        for (id, (root, path)) in installed {
            let enabled = self.inner.plugin_store.plugin_enabled(&id)?;
            let mut entry = GlobalPlugin { enabled, manifest: None, content_hash: None, diagnostic: None };
            match PluginContent::read_from(&root, &path, Origin::UserGlobal, &mut |_, _| {}) {
                Ok(content) if content.validated.manifest.id == id => {
                    if !enabled {
                        self.stop_global_plugin(&id).await;
                    } else if reload == Some(&id) || !registry.global_plugin_matches(&id, &content)
                    {
                        let host = &self.inner.plugin_host;
                        match registry.reload_candidate(host, &root, &path, ReloadAuthorization::Global { id: &id }).await {
                            Ok(loaded) => entry.content_hash = Some(loaded.content_hash),
                            Err(rollback) => entry.diagnostic = Some(rollback.diagnostic),
                        }
                    } else {
                        entry.content_hash = Some(content.hash);
                    }
                    entry.manifest = Some(content.validated.manifest);
                }
                Ok(_) => {
                    self.stop_global_plugin(&id).await;
                    entry.diagnostic = Some(crate::ext::manifest::Diagnostic::new("/id", "plugin id must match its installation directory"));
                }
                Err(diagnostic) => {
                    self.stop_global_plugin(&id).await;
                    entry.diagnostic = Some(diagnostic);
                }
            }
            plugins.insert(id, entry);
        }
        for id in registry.published_global_plugin_ids() {
            if !plugins.contains_key(&id) {
                self.stop_global_plugin(&id).await;
            }
        }
        Ok(plugins)
    }

    pub(crate) fn host_settings(&self) -> Value {
        let sandbox = crate::sandbox::default_backend();
        let available = self.inner.registry.core_sandbox_available();
        let backend = if available { sandbox.kind() } else { crate::sandbox::SandboxKind::Unavailable };
        json!({
            "version": env!("CARGO_PKG_VERSION"), "vesperforge_home": self.inner.vesperforge_home,
            "model": self.inner.model.endpoint_settings(),
            "default_permission_mode": self.inner.permission_mode,
            "sandbox": {"available": available, "backend": backend},
            "project_memory_enabled": self.inner.registry.has_core_tool(super::memory::MEMORY_READ),
        })
    }

    pub(crate) fn mcp_settings(&self) -> (Vec<Value>, Option<PathBuf>) {
        lock(&self.inner.mcp).as_ref().map_or_else(Default::default, |mcp| {
            let (servers, path) = mcp.status();
            (servers.to_vec(), path.map(Path::to_owned))
        })
    }

    pub(crate) async fn global_plugin_settings(&self) -> Result<Vec<Value>, KernelError> {
        let mut plugins = self.inner.global_plugins.lock().await;
        let latest = self.discover_global_plugins(None).await?;
        let rows = latest.iter().map(|(id, entry)| {
            let health = self.inner.registry.global_plugin_health(id);
            let service_health = self.inner.registry.global_service_health(id).map(|health| health.borrow().view());
            let mut service_health = json!(service_health);
            if let Some(fields) = service_health.as_object_mut() { fields.remove("stderr"); }
            json!({"plugin_id": id, "origin": Origin::UserGlobal, "manifest": entry.manifest,
                "enabled": entry.enabled, "health": health, "service_health": service_health,
                "diagnostic": entry.diagnostic, "content_hash": entry.content_hash})
        }).collect();
        *plugins = Some(latest);
        Ok(rows)
    }

    pub(crate) async fn configure_global_plugin(&self, id: &str, enabled: Option<bool>) -> Result<(), KernelError> {
        let mut plugins = self.inner.global_plugins.lock().await;
        if !plugins.as_ref().is_some_and(|plugins| plugins.contains_key(id)) {
            *plugins = Some(self.discover_global_plugins(None).await?);
            if !plugins.as_ref().is_some_and(|plugins| plugins.contains_key(id)) {
                return Err(KernelError::NotFound(format!("global plugin {id}")));
            }
            if enabled.is_none() { return Ok(()); }
        }
        if let Some(enabled) = enabled {
            self.inner.plugin_store.set_plugin_enabled(id, enabled)?;
        }
        *plugins = Some(self.discover_global_plugins(Some(id)).await?);
        self.inner.plugin_stamp_revision.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    /// Refresh workspace plugin registrations before a host loads a branch.
    pub async fn refresh_workspace_plugins(&self, addr: &SessionAddr) -> Result<(), KernelError> {
        self.refresh_plugins(addr, &self.workspace(addr)?).await
    }

    pub(super) async fn refresh_plugins(
        &self,
        addr: &SessionAddr,
        workspace: &Path,
    ) -> Result<(), KernelError> {
        self.ensure_global_plugins().await?;
        let Ok(workspace) = workspace.canonicalize() else {
            return Ok(());
        };
        let registry = &self.inner.registry;
        let host = &self.inner.plugin_host;
        let (trust_revision, trust_path) = host.trust_stamp();
        let revision = (self.inner.plugin_stamp_revision.load(Ordering::Acquire), trust_revision);
        let disabled = self.with_db(|conn| disabled_plugins(conn, tree::session(conn, &addr.session)?.id))?;
        let stamp = lock(&self.inner.plugin_stamps).get(&workspace).cloned();
        if stamp.is_some_and(|stamp| stamp.addr == *addr
            && stamp.revision == revision && stamp.disabled == disabled
            && stamp.files.iter().all(|(path, (directory, expected))|
                expected.as_ref().is_ok_and(|expected| stat(path, *directory).is_ok_and(|actual| actual == *expected))))
            && (self.inner.plugin_stamp_revision.load(Ordering::Acquire), host.trust_stamp().0) == revision
        {
            return Ok(());
        }
        let mut files = PluginFiles::new();
        let mut complete = true;
        let mut observe = |path: &Path, directory| {
            files.entry(path.to_owned()).or_insert_with(|| (directory, stat(path, directory)));
        };
        if let Some(path) = trust_path {
            observe(path, false);
        }
        let paths = find_directories(&workspace, &mut observe);
        let mut candidates: BTreeMap<String, Vec<(&Path, PluginPreview)>> = BTreeMap::new();
        let mut diagnostics = BTreeMap::new();
        for path in &paths {
            match PluginPreview::read_observing(&workspace, path, &mut observe) {
                Ok(preview) => candidates
                    .entry(preview.manifest.id.clone())
                    .or_default()
                    .push((path, preview)),
                Err(diagnostic) => {
                    diagnostics.insert(path.as_path(), diagnostic);
                }
            }
        }

        let registered = self.with_db(|conn| {
            let session = tree::session(conn, &addr.session)?;
            plugin_registrations(conn, session.id, &addr.branch)
        })?;
        let mut ids_by_path = BTreeMap::new();
        for mut registration in registered {
            let (Some(id), Some(path)) = (
                registration["plugin_id"].as_str().map(ToOwned::to_owned),
                registration["plugin_path"].as_str(),
            ) else {
                continue;
            };
            let path = Path::new(path);
            ids_by_path.insert(path.to_owned(), id.clone());
            let overwritten = candidates.iter().any(|(current_id, entries)| {
                current_id != &id && entries.iter().any(|(candidate, _)| *candidate == path)
            });
            let removed = !candidates.contains_key(&id)
                && (!paths.iter().any(|present| present == path) || overwritten);
            let ambiguous = candidates.get(&id).is_some_and(|entries| entries.len() > 1);
            if diagnostics.contains_key(path) {
                registry.remove_workspace_plugin(&workspace, &id);
            }
            if removed || ambiguous {
                registry.remove_workspace_plugin(&workspace, &id);
                registration["removed"] = json!(true);
                registration["disabled"] = json!(true);
                registration["needs_trust"] = json!(false);
                registration["views"] = json!([]);
                self.doc_patch(addr, "plugin_trust", &id, None, registration)?;
            }
        }

        for (path, diagnostic) in diagnostics {
            let published_id = registry.plugin_id_at(&workspace, path);
            let id = ids_by_path
                .get(path)
                .map(String::as_str)
                .or(published_id.as_deref())
                .or_else(|| path.file_name().and_then(|name| name.to_str()))
                .unwrap_or(".vf");
            if candidates.contains_key(id) {
                continue;
            }
            registry.remove_workspace_plugin(&workspace, id);
            self.doc_patch(addr, "plugin_trust", id, None, json!({
                "plugin_id": id, "plugin_path": path, "content_hash": "", "origin": Origin::Project,
                "diagnostic": diagnostic,
            }))?;
        }

        for (id, entries) in candidates {
            let [(path, preview)] = entries.as_slice() else {
                registry.remove_workspace_plugin(&workspace, &id);
                continue;
            };
            if registry.is_global_plugin_id(&id) {
                registry.remove_workspace_plugin(&workspace, &id);
                self.doc_patch(addr, "plugin_trust", &id, None, json!({
                    "plugin_id": id, "plugin_path": path, "content_hash": preview.content_hash,
                    "origin": Origin::Project, "disabled": true, "id_conflict": true, "views": [],
                    "diagnostic": crate::ext::manifest::Diagnostic::new("/id", "plugin id conflicts with an installed global plugin"),
                }))?;
                continue;
            }
            let hash = &preview.content_hash;
            let trusted = !needs_grant(preview) || host.trusted(&workspace, &id, hash)?;
            let published = registry.plugin_doc(&workspace, &id);
            if !trusted || published.as_ref().is_some_and(|doc| doc.content_hash != *hash) {
                if let Some(service) = registry.workspace_service(&workspace, &id) {
                    service.stop().await;
                }
            } else if !disabled.contains(&id)
                && let Some(service) = registry.workspace_service(&workspace, &id)
            {
                service.autostart(false);
            }
            let _reload = if trusted
                && !disabled.contains(&id)
                && published
                    .as_ref()
                    .is_none_or(|doc| doc.content_hash != *hash)
            {
                let Some((slot, _)) = self.begin_reload(&workspace, addr, &id, hash, None) else {
                    complete = false;
                    continue;
                };
                if let Err(rollback) = registry
                    .reload_candidate(host, &workspace, path, ReloadAuthorization::Workspace)
                    .await
                {
                    self.report_reload(
                        addr,
                        &id,
                        hash,
                        published.as_ref().map(|doc| doc.content_hash.as_str()),
                        &rollback,
                    )?;
                }
                Some(slot)
            } else {
                None
            };
            self.register_plugin(addr, path, preview, trusted)?;
        }
        if complete {
            lock(&self.inner.plugin_stamps).insert(workspace, Arc::new(WorkspacePluginStamp {
                addr: addr.clone(), revision, disabled, files,
            }));
        }
        Ok(())
    }

    fn plugin_permissions(
        &self,
        workspace: &Path,
        manifest: &Manifest,
        has_surfaces: bool,
        origin: Origin,
    ) -> (PluginTier, Option<String>, Vec<PluginPermission>) {
        let mut permissions = Vec::new();
        let mut permission = |verb: &str, detail: String, risk| {
            permissions.push(PluginPermission { verb: verb.to_owned(), detail, risk });
        };
        let network = manifest.capabilities.network.as_ref();
        let network_summary = match network {
            Some(spec) if spec.raw_sockets => "Network unrestricted.",
            Some(_) => "Network only to the addresses above.",
            None => "Network off.",
        };
        let run_detail = |entry: String| match manifest.capabilities.service {
            Some(service) if !service.autostart => format!("{entry} in the background after its first use"),
            Some(_) if origin == Origin::UserGlobal => format!("{entry} in the background while the harness is running"),
            Some(_) => format!("{entry} in the background while this workspace is open"),
            None => entry,
        };
        let (tier, summary) = match &manifest.runner {
            PluginRunner::Declarative if !manifest.cli_tools.is_empty() => (
                PluginTier::C1,
                Some("Runs inside the OS sandbox. Read only. Network off.".to_owned()),
            ),
            PluginRunner::Declarative => (PluginTier::A, None),
            PluginRunner::JsWorker { entry, entries } => {
                let detail = if entries.is_empty() {
                    entry.clone()
                } else {
                    entries.join(", ")
                };
                permission("Runs", run_detail(detail), PermissionRisk::Elevated);
                (
                    PluginTier::B,
                    Some(crate::js_worker::sandbox_summary(
                        self.inner.plugin_host.timeout(),
                        network_summary,
                    )),
                )
            }
            PluginRunner::Command { argv } => {
                permission("Runs", run_detail(argv.join(" ")), PermissionRisk::High);
                let writes = !manifest.capabilities.tools.is_empty()
                    && self
                        .inner
                        .plugin_host
                        .policy_for(workspace)
                        .and_then(|policy| {
                            crate::ext::proc::process_tool_policy(&policy, workspace, manifest)
                        })
                        .is_ok_and(|policy| {
                            policy.mode != SandboxMode::ReadOnly
                                && (policy.workspace_root.is_some()
                                    || !policy.additional_writable_roots.is_empty())
                        });
                let access = if writes { "Workspace write." } else { "Read only." };
                (PluginTier::C1, Some(format!("Runs inside the OS sandbox. {access} {network_summary}")))
            }
        };
        if let Some(network) = network {
            if network.raw_sockets {
                permission("Connects to", "any address on the network and the internet".into(), PermissionRisk::High);
            } else {
                permission("Connects to", network.endpoints.join(", "), PermissionRisk::Elevated);
            }
        }
        if has_surfaces {
            permission(
                "Runs",
                "scripts in an isolated browser frame".to_owned(),
                PermissionRisk::Elevated,
            );
        }
        for point in &manifest.capabilities.points {
            let (verb, risk) = match point.as_str() {
                "prepare_tool_args" | "pre_request" => ("Rewrites", PermissionRisk::Elevated),
                "tool_guard" | "pre_tool" => ("Votes on", PermissionRisk::Elevated),
                "driver" => ("Drives", PermissionRisk::High),
                _ => ("Hooks", PermissionRisk::Plain),
            };
            permission(verb, point.clone(), risk);
        }
        for command in &manifest.capabilities.commands {
            permission("Adds", format!("/{command}"), PermissionRisk::Plain);
        }
        for tool in &manifest.capabilities.tools {
            if tool.class() == PluginToolClass::Actuate {
                let mut detail = format!("devices with {}", tool.name());
                if !tool.confirm_domains().is_empty() {
                    detail.push_str(&format!(", asks every time for {}", tool.confirm_domains().join(", ")));
                }
                permission("Controls", detail, PermissionRisk::High);
            } else if !matches!(manifest.runner, PluginRunner::Declarative) {
                permission("Adds", tool.name().to_owned(), PermissionRisk::Plain);
            }
        }
        for tool in &manifest.cli_tools {
            let argv: Vec<_> = tool
                .argv
                .iter()
                .map(|part| match part {
                    CliTemplateArg::Literal(text) => json!(text).to_string(),
                    CliTemplateArg::Parameter { param } => format!("{{{param}}}"),
                })
                .collect();
            permission("Runs", format!("{}: {}", tool.name, argv.join(" ")), PermissionRisk::High);
        }
        if manifest.capabilities.state {
            permission("Stores", "branch and session state".to_owned(), PermissionRisk::Plain);
        }
        if let Some(records) = &manifest.capabilities.records {
            permission("Records", format!("{} for {} days, up to {} MB",
                records.streams.join(", "), records.retention_days, records.max_mb), PermissionRisk::Plain);
        }
        if !manifest.capabilities.tasks.is_empty() {
            permission("Uses", "the local image service".into(), PermissionRisk::High);
        }
        for slot in &manifest.capabilities.slots {
            permission("Renders", slot.clone(), PermissionRisk::Plain);
        }
        (tier, summary, permissions)
    }

    fn register_plugin(
        &self,
        addr: &SessionAddr,
        path: &Path,
        preview: &PluginPreview,
        trusted: bool,
    ) -> Result<(), KernelError> {
        let manifest = &preview.manifest;
        let id = &manifest.id;
        let workspace = self.workspace(addr)?;
        let (tier, summary, permissions) =
            self.plugin_permissions(&workspace, manifest, preview.has_surfaces, Origin::Project);
        let mut previous_trust = None;
        if !trusted
            && let Some((hash, trusted_at)) =
                self.inner
                    .plugin_host
                    .previous_version(&workspace, id, &preview.content_hash)?
        {
            let old_permissions = self
                .inner
                .registry
                .plugin_doc(&workspace, id)
                .filter(|doc| doc.content_hash == hash)
                .map(|doc| {
                    self.plugin_permissions(&workspace, &doc.manifest, doc.has_surfaces, Origin::Project)
                        .2
                });
            let (adds, removes) =
                old_permissions.as_ref().map_or_else(
                    || (Vec::new(), Vec::new()),
                    |old| {
                        let adds = permissions.iter().filter(|item| !old.contains(item))
                        .map(|item| PluginPermissionDiff { detail: permission_text(item), risk: item.risk })
                        .collect();
                        let removes = old
                            .iter()
                            .filter(|item| !permissions.contains(item))
                            .map(permission_text)
                            .collect();
                        (adds, removes)
                    },
                );
            let trusted_at = self.with_db(|conn| {
                let date: Option<String> = conn.query_row(
                    "SELECT date(?1, 'unixepoch')",
                    [i64::try_from(trusted_at).unwrap_or(0)],
                    |row| row.get(0),
                )?;
                Ok(date
                    .filter(|_| trusted_at != 0)
                    .unwrap_or_else(|| "unknown date".to_owned()))
            })?;
            previous_trust = Some(PreviousTrustInfo { content_hash: hash, trusted_at, adds, removes });
        }
        let events = self.write(|tx| {
            let session = tree::session(tx, &addr.session)?;
            let disabled = disabled_plugins(tx, session.id)?.contains(id);
            let published = self.inner.registry.plugin_doc(&workspace, id);
            if trusted
                && !disabled
                && published
                    .as_ref()
                    .is_some_and(|doc| doc.content_hash != preview.content_hash)
            {
                return Ok(Vec::new());
            }
            let declarations = published
                .as_ref()
                .filter(|doc| {
                    trusted && !disabled && doc.trusted && doc.health != Health::Quarantined
                })
                .map(|doc| &doc.manifest);
            let value = json!({
                "plugin_id": id,
                "content_hash": preview.content_hash,
                "origin": Origin::Project,
                "views": manifest.views,
                "title": manifest.title,
                "commands": declarations.map_or(&[][..], |manifest| &manifest.commands),
                "keybindings": declarations.map_or(&[][..], |manifest| &manifest.keybindings),
                "tier": tier,
                "manifest_path": path.join("plugin.toml"),
                "plugin_path": path,
                "capabilities": capability_labels(manifest),
                "permissions": permissions,
                "sandbox_summary": summary,
                "needs_trust": !trusted,
                "service_health": manifest.capabilities.service.map(|_| vf_harness_proto::events::ServiceHealthView::Stopped),
                "disabled": disabled,
                "previous_trust": previous_trust,
            });
            doc_patch_in(tx, session.id, addr, "plugin_trust", id, None, value)
        })?;
        self.emit(events);
        Ok(())
    }

    /// Discovers plugins for recovery without activating a plugin provider.
    pub fn recovery_plugins(&self, addr: &SessionAddr) -> Result<Vec<Value>, KernelError> {
        let workspace = self.workspace(addr)?;
        let Ok(workspace) = workspace.canonicalize() else {
            return Ok(Vec::new());
        };
        let disabled =
            self.with_db(|conn| disabled_plugins(conn, tree::session(conn, &addr.session)?.id))?;
        directories(&workspace).into_iter().map(|path| match PluginPreview::read(&workspace, &path) {
            Ok(preview) => Ok(json!({
                "plugin_id": preview.manifest.id, "disabled": disabled.contains(&preview.manifest.id),
                "needs_trust": needs_grant(&preview) && !self.inner.plugin_host.trusted(&workspace, &preview.manifest.id, &preview.content_hash)?,
            })),
            Err(diagnostic) => Ok(json!({ "plugin_id": path, "diagnostic": diagnostic })),
        }).collect()
    }

    pub fn disable_project_plugins(&self, addr: &SessionAddr) -> Result<(), KernelError> {
        let workspace = self.workspace(addr)?.canonicalize()?;
        let ids: BTreeSet<_> = directories(&workspace)
            .iter()
            .filter_map(|path| {
                PluginPreview::read(&workspace, path)
                    .ok()
                    .map(|preview| preview.manifest.id)
            })
            .collect();
        let envs = self.write(|tx| {
            let session = tree::session(tx, &addr.session)?;
            super::team::admit_write(tx, session.id)?;
            let mut envs = Vec::new();
            for id in ids {
                if !disabled_plugins(tx, session.id)?.contains(&id) {
                    update_disabled(tx, session.id, &id, true)?;
                    envs.extend(disabled_events(tx, addr, session.id, &id)?);
                }
            }
            Ok(envs)
        })?;
        self.emit(envs);
        Ok(())
    }

    pub(super) async fn dispatch_host_action(
        &self,
        addr: &SessionAddr,
        op: &OpId,
        revision: u64,
        action: &str,
        input: &Value,
    ) -> Result<Ack, KernelError> {
        let fingerprint = op_fingerprint(
            "host_action",
            json!({ "addr": addr, "revision": revision, "action": action, "input": input }),
        );
        let parsed = HostAction::parse(action);
        let (session, ack, envs, retry) = self.write(|tx| {
            let session = tree::session(tx, &addr.session)?;
            super::team::admit_write(tx, session.id)?;
            if let Some(receipt) = tree::find_op(tx, session.id, &op.0, &fingerprint)? {
                return Ok((session.id, Some(receipt_ack(&receipt, true)), Vec::new(), None));
            }
            check_revision(tx, session.id, addr, revision)?;
            use HostAction::*;
            let result = match parsed {
                Some(TogglePluginDisabled) => {
                    tree::claim_op(tx, session.id, &op.0, &fingerprint)?;
                    let id = string(input, "plugin_id")?;
                    let disabled = input["disabled"].as_bool().ok_or_else(|| KernelError::Invalid("missing disabled flag".to_owned()))?;
                    let valid = plugin_registrations(tx, session.id, &addr.branch)?.into_iter()
                        .any(|entry| entry["plugin_id"] == id && entry["diagnostic"].is_null());
                    if !valid {
                        return Err(KernelError::NotFound("workspace plugin is missing".to_owned()));
                    }
                    let was_disabled = disabled_plugins(tx, session.id)?.contains(id);
                    if disabled != was_disabled {
                        update_disabled(tx, session.id, id, disabled)?;
                    }
                    let events = if disabled && !was_disabled {
                        disabled_events(tx, addr, session.id, id)?
                    } else {
                        Vec::new()
                    };
                    Some((Ack::default(), events, None))
                }
                Some(tool @ (AdoptReceipt | RunToolHere | MarkToolSkipped | ResolveUnknownExec)) => {
                    tree::claim_op(tx, session.id, &op.0, &fingerprint)?;
                    Some(self.tool_action(tx, addr, session.id, PathBuf::from(session.workspace_root), tool, input)?)
                }
                Some(SandboxAllowOnce | SandboxKeepDenied | CancelPluginTrust | TrustPlugin | ReloadPlugin | RetryPlugin)
                | None => None,
            };
            if let Some((ack, mut envs, retry)) = result {
                let receipt = action_receipt(tx, session.id, addr, op, &ack)?;
                let ack = receipt_ack(&receipt, false);
                envs.push(receipt);
                return Ok((session.id, Some(ack), envs, retry));
            }
            tx.execute("INSERT INTO host_action_pending (session_id, op_id, fingerprint, owner) VALUES (?1, ?2, ?3, ?4)",
                params![session.id, op.0, fingerprint, self.inner.owner])?;
            Ok((session.id, None, Vec::new(), None))
        })?;
        self.emit(envs);
        if let Some(retry) = retry {
            self.start_tool_retry(addr.clone(), retry);
        }
        if let Some(ack) = ack {
            if !ack.duplicate && parsed == Some(HostAction::TogglePluginDisabled) {
                self.inner.plugin_stamp_revision.fetch_add(1, Ordering::AcqRel);
            }
            if !ack.duplicate && parsed == Some(HostAction::TogglePluginDisabled)
                && input["disabled"] == true
                && let (Ok(workspace), Some(id)) = (self.workspace(addr).and_then(|path| Ok(path.canonicalize()?)), input["plugin_id"].as_str())
                && let Some(service) = self.inner.registry.workspace_service(&workspace, id)
            {
                service.stop().await;
            }
            if parsed == Some(HostAction::TogglePluginDisabled)
                && input["disabled"] == false
                && let Err(err) = self.refresh_workspace_plugins(addr).await
            {
                eprintln!("vf-harness: could not refresh enabled plugins: {err}");
            }
            return Ok(ack);
        }

        let result = match parsed {
            Some(action) => self.host_action(addr, op, action, input).await,
            None => Err(KernelError::Unsupported(format!(
                "unknown host action {action}"
            ))),
        };
        if matches!(parsed, Some(HostAction::TrustPlugin | HostAction::ReloadPlugin | HostAction::RetryPlugin)) {
            self.inner.plugin_stamp_revision.fetch_add(1, Ordering::AcqRel);
        }
        let ack = match result {
            Ok(ack) => ack,
            Err(err) => {
                let error = format!("{}: {err}", err.code());
                self.write(|tx| {
                    tx.execute(
                        "UPDATE host_action_pending SET state = 'failed', error = ?3
                         WHERE session_id = ?1 AND op_id = ?2",
                        params![session, op.0, error],
                    )?;
                    Ok(())
                })?;
                return Err(KernelError::HostActionFailed(error));
            }
        };
        let receipt = self.write(|tx| {
            tx.execute(
                "DELETE FROM host_action_pending WHERE session_id = ?1 AND op_id = ?2",
                params![session, op.0],
            )?;
            tree::claim_op(tx, session, &op.0, &fingerprint)?;
            action_receipt(tx, session, addr, op, &ack)
        })?;
        let ack = receipt_ack(&receipt, false);
        self.emit(vec![receipt]);
        Ok(ack)
    }

    async fn host_action(
        &self,
        addr: &SessionAddr,
        op: &OpId,
        action: HostAction,
        input: &Value,
    ) -> Result<Ack, KernelError> {
        use HostAction::*;
        match action {
            SandboxAllowOnce => return self.settle_sandbox(addr, true, input),
            SandboxKeepDenied => return self.settle_sandbox(addr, false, input),
            CancelPluginTrust => {
                let id = string(input, "plugin_id")?;
                let hash = string(input, "content_hash")?;
                let workspace = self.workspace(addr)?.canonicalize()?;
                if let Some(pending) =
                    lock(&self.inner.plugin_reloads).get(&(workspace, id.to_owned()))
                    && pending.addr == *addr
                    && pending.op.as_ref().is_some_and(|op| input["op_id"] == op.0)
                    && pending.hash == hash
                {
                    pending.cancel.send_replace(true);
                }
                return Ok(Ack::default());
            }
            TrustPlugin | ReloadPlugin | RetryPlugin => {}
            TogglePluginDisabled | AdoptReceipt | RunToolHere | MarkToolSkipped
            | ResolveUnknownExec => {
                return Err(KernelError::Unsupported(format!(
                    "invalid asynchronous host action {}",
                    action.as_str()
                )));
            }
        }
        let requested_id = string(input, "plugin_id")?;
        let recovery_path = if action == ReloadPlugin && input["content_hash"] == "" {
            Some(self.with_db(|conn| {
                let session = tree::session(conn, &addr.session)?;
                plugin_registrations(conn, session.id, &addr.branch)?
                    .into_iter()
                    .find(|entry| {
                        entry["plugin_id"] == requested_id && !entry["diagnostic"].is_null()
                    })
                    .and_then(|entry| entry["plugin_path"].as_str().map(PathBuf::from))
                    .ok_or_else(|| KernelError::Invalid("missing content_hash".to_owned()))
            })?)
        } else {
            None
        };
        let workspace = self.workspace(addr)?.canonicalize()?;
        let paths = directories(&workspace);
        let recovered = recovery_path
            .as_ref()
            .map(|path| {
                if !paths.contains(path) {
                    return Err(KernelError::NotFound(
                        "workspace plugin is missing".to_owned(),
                    ));
                }
                PluginPreview::read(&workspace, path)
                    .map_err(|err| KernelError::Invalid(err.to_string()))
            })
            .transpose()?;
        let id = recovered
            .as_ref()
            .map_or(requested_id, |preview| preview.manifest.id.as_str());
        let hash = if let Some(preview) = &recovered {
            preview.content_hash.as_str()
        } else {
            string(input, "content_hash")?
        };
        if self.with_db(|conn| {
            Ok(disabled_plugins(conn, tree::session(conn, &addr.session)?.id)?.contains(id))
        })? {
            return Err(KernelError::Rejected {
                code: "plugin_disabled",
                message: "the project plugin is disabled for this session",
            });
        }
        let registry = &self.inner.registry;
        let host = &self.inner.plugin_host;
        let published = registry.plugin_doc(&workspace, id);
        if action == RetryPlugin {
            let stale = || KernelError::Stale("plugin version is not active".to_owned());
            if published
                .as_ref()
                .is_none_or(|doc| doc.content_hash != hash || !doc.trusted)
            {
                return Err(stale());
            }
            let source_matches = || registry.plugin_directory(&workspace, id)
                .and_then(|directory| PluginContent::read(&workspace, &directory).ok())
                .is_some_and(|source| source.hash == hash);
            if let Some(service) = registry.workspace_service(&workspace, id) {
                if !source_matches() { return Err(stale()); }
                service.stop().await;
            }
            if source_matches() {
                host.breaker_for(&workspace)?.reset(id, hash);
            }
            self.refresh_workspace_plugins(addr).await?;
            let current = registry
                .plugin_doc(&workspace, id)
                .filter(|doc| doc.content_hash == hash && doc.trusted)
                .ok_or_else(stale)?;
            if !source_matches() {
                return Err(stale());
            }
            if let Some(service) = registry.workspace_service(&workspace, id) {
                service.autostart(true);
            }
            self.report_reload_success(addr, id, &current.content_hash)?;
            return Ok(Ack::default());
        }
        let trust = action == TrustPlugin;
        let mut candidate = None;
        for path in paths {
            if let Ok(preview) = PluginPreview::read(&workspace, &path)
                && preview.manifest.id == id
            {
                if candidate.is_some() {
                    return Err(KernelError::Conflict(
                        "duplicate workspace plugin id".to_owned(),
                    ));
                }
                candidate = Some((path, preview));
            }
        }
        if let Some(path) = &recovery_path
            && candidate.as_ref().is_none_or(|(current_path, preview)| {
                current_path != path || preview.content_hash != hash
            })
        {
            return Err(KernelError::Stale(
                "plugin changed while validating its manifest".to_owned(),
            ));
        }
        let directory = match &candidate {
            Some((path, _)) => path.clone(),
            None if !trust => registry
                .plugin_directory(&workspace, id)
                .ok_or_else(|| KernelError::NotFound("workspace plugin is missing".to_owned()))?,
            None => {
                return Err(KernelError::NotFound(
                    "workspace plugin is missing".to_owned(),
                ));
            }
        };
        if trust
            && candidate
                .as_ref()
                .is_none_or(|(_, preview)| preview.content_hash != hash || !needs_grant(preview))
        {
            return Err(KernelError::Stale(
                "plugin has no matching trust request".to_owned(),
            ));
        }
        if !trust
            && let Some((path, preview)) = &candidate
            && needs_grant(preview)
            && !host.trusted(&workspace, id, &preview.content_hash)?
        {
            self.register_plugin(addr, path, preview, false)?;
            if requested_id != id {
                self.doc_patch(
                    addr,
                    "plugin_trust",
                    requested_id,
                    None,
                    json!({"removed": true}),
                )?;
            }
            self.doc_patch(
                addr,
                "plugin_reload",
                id,
                None,
                json!({"status": "cancelled"}),
            )?;
            return Ok(Ack {
                status: Some("needs_trust".to_owned()),
                ..Ack::default()
            });
        }
        let Some((_slot, mut cancelled)) = self.begin_reload(&workspace, addr, id, hash, Some(op))
        else {
            return Err(KernelError::Busy(
                "plugin reload already started".to_owned(),
            ));
        };
        self.doc_patch(
            addr,
            "plugin_reload",
            id,
            None,
            json!({"status": "reloading"}),
        )?;
        let auth = if trust {
            ReloadAuthorization::Confirmed {
                id,
                hash,
                cancelled: cancelled.clone(),
            }
        } else {
            ReloadAuthorization::Reload
        };
        let result = tokio::select! {
            biased;
            _ = cancelled.wait_for(|cancel| *cancel) => {
                self.doc_patch(addr, "plugin_reload", id, None, json!({"status": "cancelled"}))?;
                return Err(KernelError::Conflict("plugin reload cancelled".to_owned()));
            }
            result = registry.reload_candidate(host, &workspace, &directory, auth) => result,
        };
        match result {
            Ok(reloaded) => {
                self.report_reload_success(addr, id, &reloaded.content_hash)?;
                if let Some((path, preview)) = candidate
                    && preview.content_hash == reloaded.content_hash
                {
                    self.register_plugin(addr, &path, &preview, true)?;
                    if requested_id != id {
                        self.doc_patch(
                            addr,
                            "plugin_trust",
                            requested_id,
                            None,
                            json!({"removed": true}),
                        )?;
                    }
                }
                Ok(Ack::default())
            }
            Err(rollback) => {
                self.report_reload(
                    addr,
                    id,
                    hash,
                    published.as_ref().map(|doc| doc.content_hash.as_str()),
                    &rollback,
                )?;
                Err(KernelError::Invalid(rollback.diagnostic.to_string()))
            }
        }
    }

    fn report_reload_success(
        &self,
        addr: &SessionAddr,
        id: &str,
        hash: &str,
    ) -> Result<(), KernelError> {
        self.doc_patch(
            addr,
            "plugin_reload",
            id,
            None,
            json!({
                "status": "succeeded", "content_hash": hash,
            }),
        )
    }

    fn report_reload(
        &self,
        addr: &SessionAddr,
        id: &str,
        hash: &str,
        good_hash: Option<&str>,
        rollback: &ReloadRollback,
    ) -> Result<(), KernelError> {
        let failed = match rollback.stage {
            ReloadStage::StaticValidation => 0,
            ReloadStage::Handshake => 1,
            ReloadStage::SelfTest => 2,
            ReloadStage::Publication => 3,
        };
        let names = ["Validate", "Handshake", "Self test", "Swap"];
        let steps: Vec<_> = names
            .iter()
            .enumerate()
            .map(|(index, name)| match index.cmp(&failed) {
                std::cmp::Ordering::Less => json!({"name": name, "status": "passed"}),
                std::cmp::Ordering::Equal => json!({
                    "name": name, "status": "failed",
                    "message": rollback.diagnostic.message, "pointer": rollback.diagnostic.pointer,
                }),
                std::cmp::Ordering::Greater => json!({"name": name, "status": "not_reached"}),
            })
            .collect();
        self.doc_patch(
            addr,
            "plugin_reload",
            id,
            None,
            json!({
                "status": "failed",
                "good_hash": good_hash.unwrap_or_default(),
                "report": {
                    "target_hash": hash,
                    "failed_stage_index": failed,
                    "failed_stage_name": names[failed],
                    "steps": steps,
                }
            }),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ext::{BoxFuture, Registry};
    use crate::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
    use crate::kernel::{Cursor, HostInjection, KernelConfig, db};
    use std::cell::RefCell;
    use std::sync::Arc;
    use std::time::Duration;

    struct IdleModel;

    impl Model for IdleModel {
        fn family(&self) -> &str {
            "fixture"
        }

        fn complete<'a>(
            &'a self,
            _request: ModelRequest,
            _sink: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            Box::pin(std::future::pending())
        }
    }

    #[test]
    fn permission_rows_describe_services_network_records_and_devices() {
        let data = tempfile::tempdir().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: data.path().into(),
            model: Arc::new(IdleModel),
            registry: Arc::new(Registry::new(Vec::new())),
            streams: None,
            log_poll: None,
        }).unwrap();
        let endpoints: Vec<_> = (1..=32).map(|port| format!("sensor.local:{port}")).collect();
        let source = format!(r#"
id = "example.devices"
version = "1"
entry = "service.js"
[service]
autostart = true
[capabilities.network]
endpoints = {endpoints:?}
[capabilities.records]
streams = ["power", "voltage"]
retention_days = 14
max_mb = 32
[[capabilities.tools]]
name = "device_set"
description = "Set a device."
parameters = {{ type = "object", properties = {{}} }}
class = "actuate"
confirm_domains = ["lock", "alarm"]
[[capabilities.tools]]
name = "light_set"
description = "Set a light."
parameters = {{ type = "object", properties = {{}} }}
class = "actuate"
"#);
        let manifest = Manifest::parse(&source).unwrap();
        let (_, summary, permissions) = kernel.plugin_permissions(workspace.path(), &manifest, false, Origin::Project);
        assert_eq!(json!(permissions), json!([
            json!({"verb":"Runs","detail":"service.js in the background while this workspace is open","risk":"elevated"}),
            json!({"verb":"Connects to","detail":endpoints.join(", "),"risk":"elevated"}),
            json!({"verb":"Controls","detail":"devices with device_set, asks every time for lock, alarm","risk":"high"}),
            json!({"verb":"Controls","detail":"devices with light_set","risk":"high"}),
            json!({"verb":"Records","detail":"power, voltage for 14 days, up to 32 MB","risk":"plain"}),
        ]));
        assert_eq!(summary.as_deref(), Some("Runs in a JS worker inside the OS sandbox. Read only. Network only to the addresses above. 64 MiB memory, 1 MiB stack, 2 s per call."));
        assert_eq!(capability_labels(&manifest), ["tools", "services", "network", "records"]);
        let (_, _, permissions) = kernel.plugin_permissions(workspace.path(), &manifest, true, Origin::UserGlobal);
        assert_eq!(permissions[0].detail, "service.js in the background while the harness is running");
        assert_eq!(json!(permissions[2]), json!({"verb":"Runs","detail":"scripts in an isolated browser frame","risk":"elevated"}));

        let native = source.replace("entry = \"service.js\"", "run = [\"./bridge\", \"serve\"]")
            .replace("autostart = true", "autostart = false")
            .replace(&format!("endpoints = {endpoints:?}"), "raw_sockets = true");
        let manifest = Manifest::parse(&native).unwrap();
        let (_, summary, permissions) = kernel.plugin_permissions(workspace.path(), &manifest, false, Origin::Project);
        assert_eq!(json!(permissions[0]), json!({"verb":"Runs","detail":"./bridge serve in the background after its first use","risk":"high"}));
        assert_eq!(json!(permissions[1]), json!({"verb":"Connects to","detail":"any address on the network and the internet","risk":"high"}));
        assert_eq!(summary.as_deref(), Some("Runs inside the OS sandbox. Read only. Network unrestricted."));
    }

    #[tokio::test]
    async fn registration_waiting_for_a_disable_commit_keeps_declarations_inactive() {
        thread_local! {
            static DISABLE_WRITER: RefCell<Option<Connection>> = const { RefCell::new(None) };
        }

        let data = tempfile::tempdir().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let path = Path::new(".vf");
        std::fs::create_dir(workspace.path().join(path)).unwrap();
        let manifest = workspace.path().join(path).join("plugin.toml");
        let source = r#"
id = "repo.declarations"
version = "1"

[capabilities]
commands = ["audit"]

[[command]]
name = "audit"
description = "Review version one"
template = "Review these changes"
"#;
        std::fs::write(&manifest, source).unwrap();
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: data.path().to_owned(),
            model: Arc::new(IdleModel),
            registry: Arc::new(Registry::new(Vec::new())),
            streams: None,
            log_poll: None,
        })
        .unwrap();
        let addr = kernel
            .open(workspace.path().to_owned(), HostInjection::default())
            .await
            .unwrap();
        let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
        std::fs::write(&manifest, source.replace("version one", "version two")).unwrap();
        let preview = PluginPreview::read(workspace.path(), path).unwrap();
        kernel
            .inner
            .registry
            .reload_candidate(
                &kernel.inner.plugin_host,
                workspace.path(),
                path,
                ReloadAuthorization::Workspace,
            )
            .await
            .unwrap_or_else(|failure| panic!("fixture reload failed: {}", failure.diagnostic));
        let writer = db::open(&data.path().join("harness.sqlite")).unwrap();
        writer.execute_batch("BEGIN IMMEDIATE").unwrap();
        let session = tree::session(&writer, &addr.session).unwrap();
        update_disabled(&writer, session.id, "repo.declarations", true).unwrap();
        kernel.inner.writer.call(move |conn| {
            assert!(DISABLE_WRITER.replace(Some(writer)).is_none());
            conn.busy_handler(Some(|_| {
                DISABLE_WRITER.take()
                    .is_some_and(|writer| writer.execute_batch("COMMIT").is_ok())
            }))?;
            Ok(())
        }).unwrap();

        let result = kernel.register_plugin(&addr, path, &preview, true);
        kernel.inner.writer.call(|conn| {
            assert!(DISABLE_WRITER.take().is_none(), "the registration must wait for the writer");
            conn.busy_timeout(Duration::from_secs(5))?;
            Ok(())
        }).unwrap();
        result.unwrap();

        let event = tokio::time::timeout(Duration::from_secs(5), events.next())
            .await
            .unwrap()
            .unwrap();
        let ServerEvent::DocPatch { scope, value, .. } = event.ev else {
            panic!("expected the registration event");
        };
        assert_eq!(scope, "plugin_trust");
        assert_eq!(value["disabled"], true);
        assert_eq!(value["content_hash"], preview.content_hash);
        assert_eq!(value["commands"], json!([]));
        assert_eq!(value["keybindings"], json!([]));
        assert_eq!(kernel.snapshot(&addr).unwrap().plugins, [value]);
    }
}
