use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, Weak};
use std::time::Duration;

use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use vf_harness_proto::events::PluginViewPatch;
use vf_harness_proto::ext::{DocScope, PluginToolClass, Record, RecordQuery, RpcError};
use vf_harness_proto::tree::{PluginReceipt, ReceiptQuery, SessionAddr};

use crate::ext::actuate::extract_actuate_domains;
use crate::ext::reload::PluginDoc;
use crate::ext::services::{Caller, NetHttpResponse, ServiceHealth, ServiceHostCallbacks, ServiceKey};
use crate::ext::{BoxFuture, ToolCtx};
use crate::sandbox::RunPolicy;

use super::plugin_store::RecordQuota;
use super::{Inner, KernelError, SessionKernel, actions, db, lock, tree};

const FRAME: Duration = Duration::from_millis(50);
type Patches = HashMap<(PathBuf, String), PluginViewPatch>;
pub(super) type PendingViews = Mutex<Option<Patches>>;

#[derive(Default)]
pub(super) struct ServiceCallbacks(pub OnceLock<Weak<Inner>>);

impl ServiceCallbacks {
    fn kernel(&self) -> Result<SessionKernel, RpcError> {
        let inner = self.0.get().and_then(Weak::upgrade).ok_or_else(|| rpc("kernel is closed"))?;
        Ok(SessionKernel { inner, capabilities: super::HostCapabilities::WEB, model_windows: Default::default() })
    }
}

fn rpc(error: impl std::fmt::Display) -> RpcError {
    RpcError { code: -32000, message: error.to_string(), data: None }
}

fn decode<'a, T: Deserialize<'a>>(value: &'a Value) -> Result<T, RpcError> {
    T::deserialize(value).map_err(rpc)
}

impl ServiceHostCallbacks for ServiceCallbacks {
    fn health(&self, key: &ServiceKey, health: &ServiceHealth) {
        if let (Ok(kernel), Some(root)) = (self.kernel(), &key.scope_root) {
            kernel.patch_view(root, &key.plugin_id, |patch| patch.service_health = Some(health.view()));
        }
    }

    fn call<'a>(&'a self, key: &'a ServiceKey, method: &'a str, params: Value) -> BoxFuture<'a, Result<Value, RpcError>> {
        Box::pin(async move {
            let kernel = self.kernel()?;
            let root = key.scope_root.as_deref();
            let store = kernel.plugin_store().scope(&key.plugin_id, root).map_err(rpc)?;
            match method {
                "state.get" => {
                    if let Some(entity) = params["entity_id"].as_str() {
                        Ok(json!(store.live(entity).map_err(rpc)?.map(|(_, state)| state)))
                    } else {
                        Ok(json!(store.all_live().map_err(rpc)?))
                    }
                }
                "state.publish" => {
                    let entity: &str = decode(&params["entity_id"])?;
                    let state = params.get("state").ok_or_else(|| rpc("missing state"))?;
                    store.upsert_live(entity, db::now_ms(), state).map_err(rpc)?;
                    if let Some(root) = root {
                        kernel.patch_view(root, &key.plugin_id, |patch| { patch.live_state.insert(entity.into(), state.clone()); });
                    }
                    Ok(Value::Null)
                }
                "records.query" => Ok(json!(store.records(&decode(&params)?).map_err(rpc)?)),
                "records.append" => {
                    let records: Vec<Record> = decode(&params["records"])?;
                    let doc = root.and_then(|root| kernel.inner.registry.plugin_doc(root, &key.plugin_id))
                        .filter(|doc| doc.content_hash == key.content_hash)
                        .ok_or_else(|| rpc("service registration is inactive"))?;
                    let spec = doc.manifest.capabilities.records.ok_or_else(|| rpc("records unavailable"))?;
                    store.append_records(&records, RecordQuota {
                        max_bytes: spec.max_mb as u32 * 1024 * 1024,
                        retention_days: spec.retention_days as u32, ..RecordQuota::default()
                    }).map_err(rpc)?;
                    if let Some(root) = root.filter(|root| kernel.inner.bus.has_plugin_subscribers(root)) {
                        let streams: std::collections::BTreeSet<_> = records.iter().map(|record| &record.stream).collect();
                        let mut recent = std::collections::BTreeMap::new();
                        for stream in streams {
                            recent.insert(stream.clone(), store.records(&recent_records(stream)).map_err(rpc)?);
                        }
                        kernel.patch_view(root, &key.plugin_id, |patch| {
                            patch.records.extend(recent);
                        });
                    }
                    Ok(Value::Null)
                }
                "docs.get" | "docs.put" => {
                    let scope = match decode(&params["scope"])? {
                        DocScope::User => None,
                        DocScope::Workspace => Some(root.ok_or_else(|| rpc("workspace required"))?),
                    };
                    let docs = kernel.plugin_documents(&key.plugin_id, scope).map_err(rpc)?;
                    let (collection, name) = (decode(&params["collection"])?, decode(&params["key"])?);
                    if method == "docs.get" {
                        Ok(json!(docs.get(collection, name).map_err(rpc)?))
                    } else {
                        let doc = docs.put(collection, name, decode(&params["expected_rev"])?,
                            params.get("value").ok_or_else(|| rpc("missing document value"))?.clone()).map_err(rpc)?;
                        if let Some(root) = scope {
                            kernel.patch_view(root, &key.plugin_id, |patch| {
                                let latest = patch.docs.entry(collection.into()).or_default();
                                if latest.get(name).is_none_or(|old| old.rev < doc.rev) {
                                    latest.insert(name.into(), doc.clone());
                                }
                            });
                        }
                        Ok(json!(doc))
                    }
                }
                _ => Err(rpc("unknown service method")),
            }
        })
    }

    fn http_blob<'a>(&'a self, _key: &'a ServiceKey, mut response: NetHttpResponse) -> BoxFuture<'a, Result<Value, RpcError>> {
        Box::pin(async move {
            let mut bytes = Vec::new();
            while let Some(chunk) = response.body.next().await {
                let chunk = chunk.map_err(rpc)?;
                if bytes.len() + chunk.len() > 16 * 1024 * 1024 { return Err(rpc("response exceeds 16 MiB")); }
                bytes.extend(chunk);
            }
            let mime = response.headers.iter().find(|(name, _)| name.eq_ignore_ascii_case("content-type"))
                .map_or("application/octet-stream", |(_, value)| value.as_str());
            let hash = self.kernel()?.blobs().put(&bytes, mime).map_err(rpc)?;
            Ok(json!({"status":response.status,"headers":response.headers,"blob_hash":hash}))
        })
    }
}

#[derive(Deserialize)]
pub struct UiCall {
    pub tool: String,
    pub op_id: String,
    #[serde(default)]
    pub args: Value,
    #[serde(default)]
    pub confirmed: bool,
}

fn recent_records(stream: &str) -> RecordQuery {
    RecordQuery { stream: stream.into(), limit: 64, entity_id: None, since_ms: None, until_ms: None, before_id: None }
}

impl SessionKernel {
    fn patch_view(&self, root: &Path, plugin: &str, update: impl FnOnce(&mut PluginViewPatch)) {
        if !self.inner.bus.has_plugin_subscribers(root) { return; }
        let mut slot = lock(&self.inner.plugin_views);
        let start = slot.is_none();
        let patches = slot.get_or_insert_default();
        update(patches.entry((root.into(), plugin.into())).or_insert_with(|| PluginViewPatch {
            plugin_id: plugin.into(), ..Default::default()
        }));
        if start {
            let kernel = self.clone();
            let mut clock = tokio::time::interval_at(tokio::time::Instant::now() + FRAME, FRAME);
            clock.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            tokio::spawn(async move {
                clock.tick().await;
                let patches = lock(&kernel.inner.plugin_views).take().unwrap_or_default();
                for ((root, _), patch) in patches { kernel.inner.bus.plugin_view(&root, patch); }
            });
        }
    }

    async fn view_plugin(&self, session: &str, id: &str) -> Result<(PathBuf, PluginDoc), KernelError> {
        let workspace = self.with_db(|conn| {
            let session = tree::session(conn, session)?;
            if actions::disabled_plugins(conn, session.id)?.contains(id) {
                return Err(KernelError::NotFound(format!("plugin {id} is disabled in this session")));
            }
            Ok(PathBuf::from(session.workspace_root).canonicalize()?)
        })?;
        if self.inner.registry.plugin_doc(&workspace, id).is_none() {
            self.refresh_workspace_plugins(&SessionAddr { session: session.into(), branch: "main".into() }).await?;
        }
        let doc = self.inner.registry.plugin_doc(&workspace, id).filter(|doc| doc.trusted)
            .ok_or_else(|| KernelError::NotFound(format!("plugin {id} is not trusted in this workspace")))?;
        Ok((workspace, doc))
    }

    pub async fn plugin_view_state(&self, session: &str, id: &str) -> Result<Value, KernelError> {
        let (root, doc) = self.view_plugin(session, id).await?;
        let service_health = if let Some(service) = self.inner.registry.workspace_service(&root, id) {
            service.wake().await;
            Some(service.health.borrow().view())
        } else { None };
        let store = self.plugin_store().scope(id, Some(&root))?;
        let caps = doc.manifest.capabilities;
        let mut workspace_docs = HashMap::new();
        if let Some(spec) = &caps.docs {
            let docs = self.plugin_documents(id, Some(&root))?;
            for name in &spec.workspace {
                workspace_docs.insert(name, docs.list_collection(name)?);
            }
        }
        let mut records = HashMap::new();
        for stream in caps.records.iter().flat_map(|spec| &spec.streams) {
            records.insert(stream, store.records(&recent_records(stream))?);
        }
        let receipts = self.session_plugin_receipts(id, &ReceiptQuery {
            limit: 64, before_ms: None, before_node_id: None, status: None, tool_name: None, pinned_only: false,
        }, Some(session))?;
        let active_tasks = self.with_db(|conn| {
            let mut stmt = conn.prepare_cached(
                "SELECT t.call_node_id,t.started_ms FROM backend_task t JOIN run r ON r.id=t.run_id
                 JOIN session s ON s.id=r.session_id WHERE s.uid=?1 AND t.plugin_id=?2",
            )?;
            Ok(stmt.query_map(rusqlite::params![session, id], |row| Ok(json!({
                "call_node_id":row.get::<_, i64>(0)?, "started_ms":row.get::<_, i64>(1)?,
            })))?.collect::<rusqlite::Result<Vec<_>>>()?)
        })?;
        Ok(json!({"plugin_id":id,"rev":self.inner.registry.pin(&SessionAddr { session: session.into(), branch: "main".into() }).rev,"service_health":service_health,
            "workspace_docs":workspace_docs,"live_state":store.all_live()?,"recent_records":records,
            "active_tasks":active_tasks,"recent_receipts":receipts,"recent_ui_calls":store.recent_ui(session)?}))
    }

    pub async fn plugin_view_receipts(&self, session: &str, id: &str, mut query: ReceiptQuery) -> Result<Vec<PluginReceipt>, KernelError> {
        self.view_plugin(session, id).await?;
        query.limit = query.limit.clamp(1, 64);
        self.session_plugin_receipts(id, &query, Some(session))
    }

    pub async fn plugin_ui_call(&self, session: String, id: String, call: UiCall) -> Result<Value, KernelError> {
        let (root, doc) = self.view_plugin(&session, &id).await?;
        let declaration = doc.manifest.capabilities.tools.iter().find(|entry| entry.name() == call.tool)
            .ok_or_else(|| KernelError::NotFound(format!("plugin {id} has no tool {}", call.tool)))?;
        if declaration.costly() {
            return Ok(backend_task_requires_run());
        }
        let class = declaration.class();
        let audit = class != PluginToolClass::Read;
        if audit {
            self.with_db(|conn| {
                let session = tree::session(conn, &session)?;
                if session.archived {
                    return Err(KernelError::Rejected { code: "session_archived", message: "the session is archived" });
                }
                if conn.query_row(
                    "SELECT EXISTS(SELECT 1 FROM member WHERE session_id = ?1 AND started_by IS NOT NULL)",
                    [session.id], |row| row.get::<_, bool>(0),
                )? {
                    return Err(KernelError::Rejected { code: "member_session", message: "a team member session cannot run plugin actions" });
                }
                Ok(())
            })?;
        }
        let domain = extract_actuate_domains(&call.args);
        let reason = (class == PluginToolClass::Actuate).then(|| domain.reason(declaration.confirm_domains())).flatten()
            .or_else(|| declaration.confirm().then(|| "this action cannot be undone".into()));
        if !call.confirmed && let Some(reason) = reason {
            return Ok(json!({"code":"confirm_required","plugin_id":id,"tool":call.tool,"domains":domain.domains,"reason":reason}));
        }
        let (tool, service) = self.inner.registry.workspace_plugin_tool(&root, &id, &doc.content_hash, &call.tool)
            .ok_or_else(|| KernelError::NotFound(format!("tool {} of plugin {id} is not available", call.tool)))?;
        let kernel = self.clone();
        if self.inner.backend_work.is_closed() { return Err(KernelError::Busy("kernel is shutting down".into())); }
        self.inner.backend_work.spawn(async move {
            let store = kernel.plugin_store().scope(&id, Some(&root))?;
            if audit {
                if call.op_id.is_empty() || call.op_id.len() > 128 { return Err(KernelError::Invalid("op_id must be 1 to 128 bytes".into())); }
                let fingerprint = format!("{:x}", Sha256::digest(json!([id, call.tool, call.args]).to_string()));
                if let Some(result) = store.claim_ui(&session, &call.op_id, &fingerprint, &call.tool,
                    &json!(domain.domains).to_string())? { return Ok(result); }
            }
            let (content, is_error, needs_run) = if let Some(service) = service {
                match service.call_tool(&call.tool, call.args, Caller::Ui).await {
                    Ok(reply) => (reply.content, reply.is_error, reply.backend_task.is_some()),
                    Err(error) => (error, true, false),
                }
            } else {
                let ctx = ToolCtx { caller_env: None, workspace: root.clone(), run: RunPolicy::HOST };
                let (out, needs_run) = tool.call_ui(call.args, &ctx).await;
                (out.content, out.is_error, needs_run)
            };
            let result = if needs_run {
                backend_task_requires_run()
            } else { json!({"content":content,"is_error":is_error}) };
            if audit {
                let receipt = store.finish_ui(&session, &call.op_id, &result)?;
                kernel.patch_view(&root, &id, |patch| patch.receipt_appended.push(receipt));
            }
            Ok(result)
        }).await.map_err(|error| KernelError::Io(std::io::Error::other(error)))?
    }
}

fn backend_task_requires_run() -> Value {
    json!({"code":"backend_task_requires_run","message":"long-running backend tasks must run through a session turn"})
}
