use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};
use tokio::sync::watch;
use vf_harness_proto::events::ServerEvent;
use vf_harness_proto::ext::{Origin, PluginRunner, SandboxMode};
use vf_harness_proto::tree::{OpId, SessionAddr};

use super::{Ack, KernelError, SessionKernel, lock, tree};
use crate::ext::manifest::Manifest;
use crate::ext::reload::{PluginPreview, ReloadAuthorization, ReloadRollback, ReloadStage};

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

fn directories(workspace: &Path) -> Vec<PathBuf> {
    let mut paths = vec![PathBuf::from(".vf")];
    for root in [".vf", ".vf/plugins"] {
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
    paths.retain(|path| workspace.join(path).join("plugin.toml").is_file());
    paths.sort();
    paths
}

fn needs_grant(manifest: &Manifest) -> bool {
    matches!(
        manifest.runner,
        PluginRunner::Command { .. } | PluginRunner::JsWorker { .. }
    )
}

fn string<'a>(input: &'a Value, field: &str) -> Result<&'a str, KernelError> {
    input[field]
        .as_str()
        .filter(|value| !value.is_empty())
        .ok_or_else(|| KernelError::Invalid(format!("missing {field}")))
}

fn permission_text(item: &Value) -> String {
    let verb = item["verb"].as_str().unwrap_or_default();
    let detail = item["detail"].as_str().unwrap_or_default();
    format!("{verb} {detail}")
}

pub(super) fn plugin_registrations(
    conn: &Connection,
    session: i64,
    branch: &str,
) -> Result<Vec<Value>, KernelError> {
    let mut stmt = conn.prepare_cached(
        "SELECT json_extract(payload_json, '$.ev.value') FROM (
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
    let rows = stmt.query_map(params![session, branch], |row| row.get::<_, String>(0))?;
    rows.map(|value| {
        serde_json::from_str(&value?).map_err(|err| KernelError::Invalid(err.to_string()))
    })
    .collect()
}

impl SessionKernel {
    pub(super) fn workspace(&self, addr: &SessionAddr) -> Result<PathBuf, KernelError> {
        self.with_db(|conn| {
            let session = tree::session(conn, &addr.session)?;
            tree::branch(conn, session.id, addr)?;
            Ok(PathBuf::from(session.workspace_root))
        })
    }

    pub(super) fn doc_patch(
        &self,
        addr: &SessionAddr,
        scope: &str,
        id: &str,
        key: Option<String>,
        value: Value,
    ) -> Result<(), KernelError> {
        let env = self.write(|tx| {
            let s = tree::session(tx, &addr.session)?;
            if scope == "plugin_trust" {
                let previous: Option<String> = tx
                    .query_row(
                        "SELECT json_extract(payload_json, '$.ev.value')
                     FROM change_log WHERE session_id = ?1
                       AND json_extract(payload_json, '$.addr.branch') = ?2
                       AND json_extract(payload_json, '$.ev.scope') = 'plugin_trust'
                       AND json_extract(payload_json, '$.ev.plugin_id') = ?3
                     ORDER BY seq DESC LIMIT 1",
                        params![s.id, addr.branch, id],
                        |row| row.get(0),
                    )
                    .optional()?;
                if previous
                    .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                    .as_ref()
                    == Some(&value)
                {
                    return Ok(Vec::new());
                }
            }
            Ok(vec![tree::log(
                tx,
                s.id,
                None,
                addr,
                None,
                ServerEvent::DocPatch {
                    session_uid: addr.session.clone(),
                    scope: scope.to_owned(),
                    plugin_id: id.to_owned(),
                    branch_id: Some(addr.branch.clone()),
                    key,
                    value,
                },
            )?])
        })?;
        self.emit(env);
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

    /// Refresh workspace plugin registrations before a host loads a branch.
    pub async fn refresh_workspace_plugins(&self, addr: &SessionAddr) -> Result<(), KernelError> {
        self.refresh_plugins(addr, &self.workspace(addr)?).await
    }

    pub(super) async fn refresh_plugins(
        &self,
        addr: &SessionAddr,
        workspace: &Path,
    ) -> Result<(), KernelError> {
        let Ok(workspace) = workspace.canonicalize() else {
            return Ok(());
        };
        let registry = &self.inner.registry;
        let host = &self.inner.plugin_host;
        let paths = directories(&workspace);
        let mut candidates: BTreeMap<String, Vec<(&Path, PluginPreview)>> = BTreeMap::new();
        for path in &paths {
            if let Ok(preview) = PluginPreview::read(&workspace, path) {
                candidates
                    .entry(preview.manifest.id.clone())
                    .or_default()
                    .push((path, preview));
            }
        }

        let registered = self.with_db(|conn| {
            let session = tree::session(conn, &addr.session)?;
            plugin_registrations(conn, session.id, &addr.branch)
        })?;
        for mut registration in registered {
            let (Some(id), Some(path)) = (
                registration["plugin_id"].as_str().map(ToOwned::to_owned),
                registration["plugin_path"].as_str(),
            ) else {
                continue;
            };
            let path = Path::new(path);
            let overwritten = candidates.iter().any(|(current_id, entries)| {
                current_id != &id && entries.iter().any(|(candidate, _)| *candidate == path)
            });
            let removed = !candidates.contains_key(&id)
                && (!paths.iter().any(|present| present == path) || overwritten);
            let ambiguous = candidates.get(&id).is_some_and(|entries| entries.len() > 1);
            if removed || ambiguous {
                registry.remove_workspace_plugin(&workspace, &id);
                registration["removed"] = json!(true);
                registration["disabled"] = json!(true);
                registration["needs_trust"] = json!(false);
                registration["views"] = json!([]);
                self.doc_patch(addr, "plugin_trust", &id, None, registration)?;
            }
        }

        for (id, entries) in candidates {
            let [(path, preview)] = entries.as_slice() else {
                registry.remove_workspace_plugin(&workspace, &id);
                continue;
            };
            let hash = &preview.content_hash;
            let trusted = !needs_grant(&preview.manifest) || host.trusted(&workspace, &id, hash)?;
            let published = registry.plugin_doc(&workspace, &id);
            if trusted
                && published
                    .as_ref()
                    .is_none_or(|doc| doc.content_hash != *hash)
            {
                let Some((_slot, _)) = self.begin_reload(&workspace, addr, &id, hash, None) else {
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
            }
            self.register_plugin(addr, path, preview, trusted)?;
        }
        Ok(())
    }

    fn plugin_permissions(
        &self,
        manifest: &Manifest,
    ) -> (&'static str, Option<String>, Vec<Value>) {
        let mut permissions = Vec::new();
        let mut permission = |verb: &str, detail: String, risk: &str| {
            permissions.push(json!({"verb": verb, "detail": detail, "risk": risk}));
        };
        let (tier, summary) = match &manifest.runner {
            PluginRunner::Declarative => ("A", None),
            PluginRunner::JsWorker { entry } => {
                permission("Runs", entry.clone(), "elevated");
                (
                    "B",
                    Some(crate::js_worker::sandbox_summary(
                        self.inner.plugin_host.timeout(),
                    )),
                )
            }
            PluginRunner::Command { argv } => {
                permission("Runs", argv.join(" "), "high");
                let policy = self.inner.plugin_host.policy();
                let writes = policy.mode != SandboxMode::ReadOnly
                    && manifest.capabilities.sandbox == Some(SandboxMode::WorkspaceWrite);
                let summary = if writes {
                    "Runs inside the OS sandbox. Workspace write. Network off."
                } else {
                    "Runs inside the OS sandbox. Read only. Network off."
                };
                ("C1", Some(summary.to_owned()))
            }
            PluginRunner::ServiceRef { .. } => ("C2", None),
        };
        for point in &manifest.capabilities.points {
            let (verb, risk) = match point.as_str() {
                "prepare_tool_args" | "pre_request" => ("Rewrites", "elevated"),
                "tool_guard" | "pre_tool" => ("Votes on", "elevated"),
                _ => ("Hooks", "plain"),
            };
            permission(verb, point.clone(), risk);
        }
        for tool in &manifest.capabilities.tools {
            permission("Adds", tool.clone(), "plain");
        }
        for slot in &manifest.capabilities.slots {
            permission("Renders", slot.clone(), "plain");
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
        let (tier, summary, permissions) = self.plugin_permissions(manifest);
        let mut previous_trust = None;
        if !trusted {
            let workspace = self.workspace(addr)?;
            if let Some((hash, trusted_at)) =
                self.inner
                    .plugin_host
                    .previous_version(&workspace, id, &preview.content_hash)?
            {
                let old_permissions = self
                    .inner
                    .registry
                    .plugin_doc(&workspace, id)
                    .filter(|doc| doc.content_hash == hash)
                    .map(|doc| self.plugin_permissions(&doc.manifest).2);
                let (adds, removes) = old_permissions.as_ref().map_or_else(
                    || (Vec::new(), Vec::new()),
                    |old| {
                        let adds = permissions.iter().filter(|item| !old.contains(item))
                            .map(|item| json!({"detail": permission_text(item), "risk": item["risk"]}))
                            .collect();
                        let removes = old.iter().filter(|item| !permissions.contains(item))
                            .map(permission_text).collect();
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
                previous_trust = Some(
                    json!({"content_hash": hash, "trusted_at": trusted_at, "adds": adds, "removes": removes}),
                );
            }
        }
        self.doc_patch(
            addr,
            "plugin_trust",
            id,
            None,
            json!({
                "plugin_id": id,
                "content_hash": preview.content_hash,
                "origin": Origin::Project,
                "views": manifest.views.iter().map(|view| &view.spec).collect::<Vec<_>>(),
                "tier": tier,
                "manifest_path": path.join("plugin.toml"),
                "plugin_path": path,
                "capabilities": manifest.levels,
                "permissions": permissions,
                "sandbox_summary": summary,
                "needs_trust": !trusted,
                "disabled": self.inner.registry.plugin_disabled(addr, id),
                "previous_trust": previous_trust,
            }),
        )
    }

    pub(super) async fn host_action(
        &self,
        addr: &SessionAddr,
        op: &OpId,
        action: &str,
        input: &Value,
    ) -> Result<Ack, KernelError> {
        match action {
            "sandbox_allow_once" | "sandbox_keep_denied" => {
                return self.settle_sandbox(addr, action, input);
            }
            "cancel_plugin_trust" => {
                let id = string(input, "plugin_id")?;
                let hash = string(input, "content_hash")?;
                let workspace = self.workspace(addr)?.canonicalize()?;
                if let Some(pending) =
                    lock(&self.inner.plugin_reloads).get(&(workspace, id.to_owned()))
                    && pending.addr == *addr
                    && pending.op.as_ref() == Some(op)
                    && pending.hash == hash
                {
                    pending.cancel.send_replace(true);
                }
                return Ok(Ack::default());
            }
            "toggle_plugin_disabled" => {
                let id = string(input, "plugin_id")?;
                let disabled = input["disabled"]
                    .as_bool()
                    .ok_or_else(|| KernelError::Invalid("missing disabled flag".to_owned()))?;
                let workspace = self.workspace(addr)?.canonicalize()?;
                let matching: Vec<_> = directories(&workspace)
                    .into_iter()
                    .filter_map(|path| {
                        let preview = PluginPreview::read(&workspace, &path).ok()?;
                        (preview.manifest.id == id).then_some((path, preview))
                    })
                    .collect();
                let [(path, preview)] = matching.as_slice() else {
                    return Err(KernelError::Stale(
                        "workspace plugin is missing or ambiguous".to_owned(),
                    ));
                };
                let trusted = !needs_grant(&preview.manifest)
                    || self
                        .inner
                        .plugin_host
                        .trusted(&workspace, id, &preview.content_hash)?;
                self.inner.registry.set_plugin_disabled(addr, id, disabled);
                self.register_plugin(addr, path, preview, trusted)?;
                return Ok(Ack::default());
            }
            "trust_plugin" | "reload_plugin" | "retry_plugin" => {}
            _ => {
                return Err(KernelError::Unsupported(format!(
                    "unknown host action {action}"
                )));
            }
        }
        let id = string(input, "plugin_id")?;
        let hash = string(input, "content_hash")?;
        let workspace = self.workspace(addr)?.canonicalize()?;
        let registry = &self.inner.registry;
        let host = &self.inner.plugin_host;
        let published = registry.plugin_doc(&workspace, id);
        if action == "retry_plugin" {
            if published
                .as_ref()
                .is_none_or(|doc| doc.content_hash != hash || !doc.trusted)
            {
                return Err(KernelError::Stale(
                    "plugin version is not active".to_owned(),
                ));
            }
            host.breaker_for(&workspace)?.reset(id, hash);
            self.doc_patch(
                addr,
                "plugin_reload",
                id,
                None,
                json!({
                    "status": "succeeded", "content_hash": hash
                }),
            )?;
            return Ok(Ack::default());
        }
        let trust = action == "trust_plugin";
        let mut candidate = None;
        for path in directories(&workspace) {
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
            && candidate.as_ref().is_none_or(|(_, preview)| {
                preview.content_hash != hash || !needs_grant(&preview.manifest)
            })
        {
            return Err(KernelError::Stale(
                "plugin has no matching trust request".to_owned(),
            ));
        }
        if !trust
            && let Some((path, preview)) = &candidate
            && needs_grant(&preview.manifest)
            && !host.trusted(&workspace, id, &preview.content_hash)?
        {
            self.register_plugin(addr, path, preview, false)?;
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
            ReloadAuthorization::Workspace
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
                self.doc_patch(
                    addr,
                    "plugin_reload",
                    id,
                    None,
                    json!({
                        "status": "succeeded", "content_hash": reloaded.content_hash
                    }),
                )?;
                if let Some((path, preview)) = candidate
                    && preview.content_hash == reloaded.content_hash
                {
                    self.register_plugin(addr, &path, &preview, true)?;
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
