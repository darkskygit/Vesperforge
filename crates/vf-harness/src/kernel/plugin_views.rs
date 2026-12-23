use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, Weak};
use std::time::Duration;

use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use vf_harness_proto::events::PluginViewPatch;
use vf_harness_proto::ext::{DocScope, PluginToolClass, PluginDocument, Record, RecordQuery, RpcError};
use vf_harness_proto::tree::{ReceiptQuery, SessionAddr};

use crate::ext::actuate::extract_actuate_domains;
use crate::ext::reload::{PluginDoc, referenced_doc_collections};
use crate::ext::services::{Caller, NetHttpResponse, ServiceHealth, ServiceHostCallbacks, ServiceKey};
use crate::ext::{BoxFuture, ToolCtx};
use crate::sandbox::RunPolicy;

use super::plugin_receipts::{Detail, Page, Receipt, ReceiptSelector};
use super::plugin_store::{PluginStoreScope, RecordQuota};
use super::{Inner, KernelError, SessionKernel, actions, db, lock, tree};

const FRAME: Duration = Duration::from_millis(50);
type Patches = HashMap<(Option<PathBuf>, String), PluginViewPatch>;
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

fn invalid_params(error: impl std::fmt::Display) -> RpcError {
    RpcError { code: -32602, message: error.to_string(), data: None }
}

#[derive(Deserialize)]
struct AttachmentSelector {
    ordinal: Option<u64>,
    blob_hash: Option<String>,
    /// Limits the match to attachments of this session.
    #[serde(default)]
    session_uid: Option<String>,
    /// Also matches the images of global tasks. A worker sets it only for a person on a global page.
    #[serde(default)]
    include_global: bool,
}

impl AttachmentSelector {
    fn parse(self) -> Result<ReceiptSelector, RpcError> {
        let image = match (self.ordinal, self.blob_hash) {
            (Some(ordinal), None) => i64::try_from(ordinal).map_or(rusqlite::types::Value::Null, Into::into),
            (None, Some(hash)) => super::blob::parse_hash(&hash).map_err(invalid_params)?.as_bytes().to_vec().into(),
            _ => return Err(invalid_params("provide exactly one of ordinal or blob_hash")),
        };
        Ok(ReceiptSelector { session: self.session_uid, include_global: self.include_global, image })
    }
}

#[derive(Deserialize)]
struct ListReceipts {
    #[serde(flatten)]
    query: ReceiptQuery,
    /// Returns what views show of each attachment instead of its full metadata.
    #[serde(default)]
    summary: bool,
    #[serde(default)]
    after_slot: Option<String>,
}

#[derive(Deserialize)]
struct DeleteAttachments {
    selectors: Vec<AttachmentSelector>,
}

fn decode<'a, T: Deserialize<'a>>(value: &'a Value) -> Result<T, RpcError> {
    T::deserialize(value).map_err(rpc)
}

impl ServiceHostCallbacks for ServiceCallbacks {
    fn health(&self, key: &ServiceKey, health: &ServiceHealth) {
        if let Ok(kernel) = self.kernel()
            && (key.scope_root.is_none() || !kernel.inner.registry.is_global_plugin_id(&key.plugin_id))
        {
            kernel.patch_view(key.scope_root.as_deref(), &key.plugin_id, |patch| patch.service_health = Some(health.view()));
        }
    }

    fn call<'a>(&'a self, key: &'a ServiceKey, method: &'a str, params: Value) -> BoxFuture<'a, Result<Value, RpcError>> {
        Box::pin(async move {
            let kernel = self.kernel()?;
            let root = key.scope_root.as_deref();
            if root.is_some() && kernel.inner.registry.is_global_plugin_id(&key.plugin_id) {
                return Err(rpc("plugin id conflicts with an installed global plugin"));
            }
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
                    // Dispatch patches in the same order as the committed state.
                    let _publish = lock(&kernel.inner.plugin_live_publish);
                    if let Some(seq) = store.upsert_live(entity, db::now_ms(), state).map_err(rpc)? {
                        kernel.patch_view(root, &key.plugin_id, |patch| {
                            patch.live_state.insert(entity.into(), state.clone());
                            patch.live_state_seq = Some(seq);
                        });
                    }
                    Ok(Value::Null)
                }
                "records.query" => Ok(json!(store.records(&decode(&params)?).map_err(rpc)?)),
                "records.append" => {
                    let records: Vec<Record> = decode(&params["records"])?;
                    let doc = match root {
                        Some(root) => kernel.inner.registry.plugin_doc(root, &key.plugin_id),
                        None => kernel.inner.registry.global_plugin_doc(&key.plugin_id),
                    }.filter(|doc| doc.content_hash == key.content_hash)
                        .ok_or_else(|| rpc("service registration is inactive"))?;
                    let spec = doc.manifest.capabilities.records.ok_or_else(|| rpc("records unavailable"))?;
                    store.append_records(&records, RecordQuota {
                        max_bytes: spec.max_mb as u32 * 1024 * 1024,
                        retention_days: spec.retention_days as u32, ..RecordQuota::default()
                    }).map_err(rpc)?;
                    if kernel.inner.bus.has_plugin_subscribers(root) {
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
                "docs.get" | "docs.put" | "docs.list" | "docs.delete" | "docs.batch" => {
                    let scope = match decode(&params["scope"])? {
                        DocScope::User if root.is_none() => None,
                        DocScope::Workspace => Some(root.ok_or_else(|| rpc("workspace required"))?),
                        DocScope::User => return Err(rpc("user documents require a global plugin")),
                    };
                    let docs = kernel.plugin_documents(&key.plugin_id, scope).map_err(rpc)?;
                    if method == "docs.batch" {
                        let edits: Vec<super::plugin_docs::DocEdit> = decode(&params["ops"])?;
                        let keys: Vec<_> = edits.iter().map(|edit| (edit.collection.clone(), edit.key.clone())).collect();
                        let changed = docs.batch(edits).map_err(rpc)?;
                        if kernel.inner.bus.has_plugin_subscribers(None)
                            && let Some(bound) = kernel.inner.registry.bound_doc_collections(None, &key.plugin_id)
                            && keys.iter().any(|(collection, _)| bound.contains(collection))
                        {
                            kernel.patch_global_view(&key.plugin_id, |patch| {
                                for ((collection, name), doc) in keys.iter().zip(&changed) {
                                    if bound.contains(collection) {
                                        patch_document(patch, true, collection, name, doc);
                                    }
                                }
                            });
                        }
                        return Ok(json!(changed));
                    }
                    let collection: &str = decode(&params["collection"])?;
                    if method == "docs.list" {
                        let after_key = match params.get("after_key") {
                            None | Some(Value::Null) => None,
                            Some(value) => Some(decode::<&str>(value)?),
                        };
                        let max_bytes = match params.get("max_bytes") {
                            None | Some(Value::Null) => None,
                            Some(value) => Some(decode::<u64>(value)?.clamp(1024, 2 * 1024 * 1024) as usize),
                        };
                        if after_key.is_some() || max_bytes.is_some() {
                            let (items, next_key) = docs
                                .list_collection_page(collection, after_key, max_bytes.unwrap_or(128 * 1024))
                                .map_err(rpc)?;
                            let rows: Vec<_> = items.into_iter()
                                .map(|(key, doc)| json!({"key": key, "rev": doc.rev, "value": doc.value}))
                                .collect();
                            return Ok(json!({"items": rows, "next_key": next_key}));
                        }
                        return Ok(json!(docs.list_collection(collection).map_err(rpc)?));
                    }
                    let name = decode(&params["key"])?;
                    if method == "docs.get" {
                        return Ok(json!(docs.get(collection, name).map_err(rpc)?));
                    }
                    let expected_rev = decode(&params["expected_rev"])?;
                    let doc = if method == "docs.delete" {
                        docs.delete(collection, name, expected_rev)
                    } else {
                        docs.put(collection, name, expected_rev,
                            params.get("value").ok_or_else(|| rpc("missing document value"))?.clone())
                    }.map_err(rpc)?;
                    if kernel.inner.bus.has_plugin_subscribers(scope)
                        && kernel.inner.registry.bound_doc_collections(scope, &key.plugin_id)
                            .is_some_and(|bound| bound.contains(collection))
                    {
                        kernel.patch_view(scope, &key.plugin_id, |patch| {
                            patch_document(patch, scope.is_none(), collection, name, &doc);
                        });
                    }
                    Ok(json!(doc))
                }
                "receipts.list" => {
                    let ListReceipts { mut query, summary, after_slot } = serde_json::from_value(params).map_err(invalid_params)?;
                    query.limit = query.limit.clamp(1, 64);
                    let detail = if summary { Detail::Summary } else { Detail::Full };
                    let (receipts, next) = kernel
                        .workspace_plugin_receipts(&key.plugin_id, &query, root, Page::new(detail, after_slot.as_deref())).map_err(rpc)?;
                    let mut page = json!({"receipts": receipts});
                    if let Some(next) = next { page["next"] = json!(next); }
                    Ok(page)
                }
                "receipts.lookup" => {
                    let query: AttachmentSelector = serde_json::from_value(params).map_err(invalid_params)?;
                    let found = kernel.lookup_plugin_receipt(&key.plugin_id, root, &query.parse()?).map_err(rpc)?;
                    Ok(match found {
                        Some((receipt, attachment)) => json!({
                            "found": true, "receipt": receipt, "meta": attachment.meta, "attachment": attachment,
                        }),
                        None => json!({"found": false}),
                    })
                }
                "receipts.delete_attachments" => {
                    let request: DeleteAttachments = serde_json::from_value(params).map_err(invalid_params)?;
                    if !(1..=64).contains(&request.selectors.len()) {
                        return Err(invalid_params("expected one to 64 attachment selectors"));
                    }
                    let selectors = request.selectors.into_iter().map(AttachmentSelector::parse)
                        .collect::<Result<Vec<_>, _>>()?;
                    let deleted = kernel.delete_receipt_attachments(&key.plugin_id, root, selectors).map_err(rpc)?;
                    Ok(json!({"deleted": deleted}))
                }
                "vf.image.catalog" => {
                    let backend = kernel.inner.model.image_backend().ok_or_else(|| rpc("image service unavailable"))?;
                    let model: Option<&str> = decode(&params["model"])?;
                    let (models, loras) = tokio::try_join!(backend.models(), backend.loras(model)).map_err(rpc)?;
                    let (loras, complete) = adapter_listing(loras);
                    Ok(json!({"models": models, "loras": loras, "loras_complete": complete}))
                }
                "vf.image.plan" => {
                    let backend = kernel.inner.model.image_backend().ok_or_else(|| rpc("image service unavailable"))?;
                    let mut request = params.get("request").filter(|request| request.is_object())
                        .ok_or_else(|| rpc("missing image request"))?.clone();
                    if let Some(input) = decode(&params["input_blob"])? {
                        kernel.fill_image_input(&key.plugin_id, root, input, &mut request).map_err(rpc)?;
                    }
                    backend.plan(&request).await.map_err(rpc)
                }
                "blobs.pin" => {
                    let hash = decode(&params["blob_hash"])?;
                    let keep: bool = decode(&params["pinned"])?;
                    let label: Option<&str> = decode(&params["label"])?;
                    kernel.with_db(|conn| SessionKernel::require_plugin_blob(conn, &key.plugin_id, root, hash)).map_err(rpc)?;
                    kernel.blobs().pin(&key.plugin_id, hash, keep.then_some(label.unwrap_or("keep"))).map_err(rpc)?;
                    kernel.patch_pinned_receipt(&key.plugin_id, hash).map_err(rpc)?;
                    Ok(json!({"blob_hash": hash, "pinned": keep}))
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

fn patch_document(patch: &mut PluginViewPatch, user: bool, collection: &str, name: &str, doc: &PluginDocument) {
    let docs = if user { &mut patch.user_docs } else { &mut patch.docs };
    let latest = docs.entry(collection.into()).or_default();
    if latest.get(name).is_none_or(|old| old.rev < doc.rev || (!user && old.value.is_null())) {
        latest.insert(name.into(), doc.clone());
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
    fn attach_plugin_live_state(store: &PluginStoreScope<'_>, result: &mut Value) -> Result<(), KernelError> {
        let (seq, live) = store.all_live_with_seq()?;
        result["live_state"] = json!(live);
        result["live_state_seq"] = json!(seq);
        Ok(())
    }

    pub(super) fn patch_view(&self, root: Option<&Path>, plugin: &str, update: impl FnOnce(&mut PluginViewPatch)) {
        if !self.inner.bus.has_plugin_subscribers(root) { return; }
        let mut slot = lock(&self.inner.plugin_views);
        let start = slot.is_none();
        let patches = slot.get_or_insert_default();
        update(patches.entry((root.map(Path::to_owned), plugin.into())).or_insert_with(|| PluginViewPatch {
            plugin_id: plugin.into(), ..Default::default()
        }));
        if start {
            let kernel = self.clone();
            let mut clock = tokio::time::interval_at(tokio::time::Instant::now() + FRAME, FRAME);
            clock.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            tokio::spawn(async move {
                clock.tick().await;
                let mut pending = lock(&kernel.inner.plugin_views);
                for ((root, plugin_id), mut patch) in pending.take().unwrap_or_default() {
                    if !patch.user_docs.is_empty() || !patch.docs.is_empty() {
                        let bound = kernel.inner.registry.bound_doc_collections(root.as_deref(), &plugin_id);
                        let keep = |docs: &mut BTreeMap<String, BTreeMap<String, PluginDocument>>| {
                            docs.retain(|collection, _| bound.as_ref().is_some_and(|set| set.contains(collection)));
                        };
                        keep(&mut patch.user_docs);
                        keep(&mut patch.docs);
                    }
                    let has_any = patch.service_health.is_some()
                        || !patch.live_state.is_empty()
                        || !patch.docs.is_empty()
                        || !patch.user_docs.is_empty()
                        || !patch.records.is_empty()
                        || !patch.media_receipts.is_empty()
                        || !patch.task_receipts.is_empty()
                        || patch.active_tasks.is_some()
                        || !patch.receipt_appended.is_empty();
                    if !has_any {
                        continue;
                    }
                    match root {
                        Some(root) => kernel.inner.bus.plugin_view(&root, patch),
                        None => kernel.inner.bus.plugin_view_global(patch),
                    }
                }
            });
        }
    }

    pub(super) fn patch_global_view(&self, plugin: &str, update: impl FnOnce(&mut PluginViewPatch)) {
        self.patch_view(None, plugin, update);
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
        self.scoped_plugin_view(Some(&root), Some(session), id, doc).await
    }

    pub(super) async fn global_view_plugin(&self, id: &str) -> Result<PluginDoc, KernelError> {
        self.ensure_global_plugins().await?;
        self.inner.registry.global_plugin_doc(id)
            .ok_or_else(|| KernelError::NotFound(format!("global plugin {id} is unavailable")))
    }

    pub async fn global_plugin_view_state(&self, id: &str) -> Result<Value, KernelError> {
        self.scoped_plugin_view(None, None, id, self.global_view_plugin(id).await?).await
    }

    async fn scoped_plugin_view(&self, root: Option<&Path>, session: Option<&str>, id: &str, doc: PluginDoc)
        -> Result<Value, KernelError>
    {
        let service = match root {
            Some(root) => self.inner.registry.workspace_service(root, id),
            None => self.inner.registry.global_plugin_service(id),
        };
        let service_health = if let Some(service) = service {
            service.wake().await;
            Some(service.health.borrow().view())
        } else { None };
        let store = self.plugin_store().scope(id, root)?;
        let caps = &doc.manifest.capabilities;
        let documents = match (root, &caps.docs) {
            (Some(root), Some(spec)) => {
                let bound = referenced_doc_collections(&doc.manifest, false);
                let selected: Vec<_> = spec.workspace.iter().filter(|name| bound.contains(name.as_str())).collect();
                if selected.is_empty() {
                    None
                } else {
                    let docs = self.plugin_documents(id, Some(root))?;
                    Some(selected.into_iter().map(|name| Ok((name.clone(), docs.list_collection(name)?)))
                        .collect::<Result<BTreeMap<_, _>, KernelError>>()?)
                }
            }
            (None, Some(spec)) => {
                let bound = referenced_doc_collections(&doc.manifest, true);
                let selected: Vec<_> = spec.user.iter().filter(|name| bound.contains(name.as_str())).cloned().collect();
                if selected.is_empty() {
                    None
                } else {
                    Some(self.inner.plugin_store.doc_lists(id, &selected)?)
                }
            }
            (_, None) => None,
        };
        let mut records = HashMap::new();
        for stream in caps.records.iter().flat_map(|spec| &spec.streams) {
            records.insert(stream, store.records(&recent_records(stream))?);
        }
        let mut query = ReceiptQuery {
            limit: 64, before_ms: None, before_node_id: None, before_task_id: None, status: None, tool_name: None,
            pinned_only: false, with_attachments: false, session_uid: None, include_global: true,
        };
        // A task that ends between these reads shows in both lists and never in neither.
        let active_tasks = self.inner.active_tasks.view(root, id);
        let receipts = self.session_plugin_receipts(id, &query, session)?;
        query.with_attachments = true;
        let media = if root.is_none() || doc.manifest.views.iter()
            .any(|view| view.data.values().any(|source| source == "receipts.media"))
        {
            Some(self.session_plugin_receipts(id, &query, session)?)
        } else {
            None
        };
        let addr = SessionAddr { session: session.unwrap_or_default().into(), branch: "main".into() };
        let field = if root.is_some() { "workspace_docs" } else { "user_docs" };
        let mut view = json!({"plugin_id":id,"rev":self.inner.registry.pin(&addr).rev,"service_health":service_health,
            "recent_records":records,
            "active_tasks":active_tasks,"recent_receipts":receipts,
            "recent_ui_calls":store.recent_ui(session.unwrap_or_default())?});
        Self::attach_plugin_live_state(&store, &mut view)?;
        if let Some(documents) = documents { view[field] = json!(documents); }
        if let Some(media) = media { view["recent_media_receipts"] = json!(media); }
        Ok(view)
    }

    pub async fn global_plugin_receipts(&self, id: &str, mut query: ReceiptQuery, session: Option<&str>)
        -> Result<Vec<Receipt>, KernelError>
    {
        self.global_view_plugin(id).await?;
        query.limit = query.limit.clamp(1, 64);
        query.include_global = true;
        self.session_plugin_receipts(id, &query, session)
    }

    pub async fn plugin_view_receipts(&self, session: &str, id: &str, mut query: ReceiptQuery) -> Result<Vec<Receipt>, KernelError> {
        self.view_plugin(session, id).await?;
        query.limit = query.limit.clamp(1, 64);
        self.session_plugin_receipts(id, &query, Some(session))
    }

    pub async fn plugin_ui_call(&self, session: String, id: String, call: UiCall) -> Result<Value, KernelError> {
        let (root, doc) = self.view_plugin(&session, &id).await?;
        self.scoped_plugin_ui_call(Some(root), session, id, doc, call).await
    }

    pub async fn global_plugin_ui_call(&self, id: String, call: UiCall) -> Result<Value, KernelError> {
        let doc = self.global_view_plugin(&id).await?;
        self.scoped_plugin_ui_call(None, String::new(), id, doc, call).await
    }

    async fn scoped_plugin_ui_call(&self, root: Option<PathBuf>, session: String, id: String, doc: PluginDoc, call: UiCall)
        -> Result<Value, KernelError>
    {
        let declaration = doc.manifest.capabilities.tools.iter().find(|entry| entry.name() == call.tool)
            .ok_or_else(|| KernelError::NotFound(format!("plugin {id} has no tool {}", call.tool)))?;
        if declaration.costly() {
            return Ok(backend_task_requires_run());
        }
        let class = declaration.class();
        let audit = class != PluginToolClass::Read;
        let reversible = class == PluginToolClass::Write && !declaration.confirm();
        if audit && !session.is_empty() {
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
        let (tool, service) = self.inner.registry.scoped_plugin_tool(root.as_deref(), &id, &doc.content_hash, &call.tool)
            .ok_or_else(|| KernelError::NotFound(format!("tool {} of plugin {id} is not available", call.tool)))?;
        let kernel = self.clone();
        if self.inner.backend_work.is_closed() { return Err(KernelError::Busy("kernel is shutting down".into())); }
        self.inner.backend_work.spawn(async move {
            let store = kernel.plugin_store().scope(&id, root.as_deref())?;
            if audit {
                if call.op_id.is_empty() || call.op_id.len() > 128 { return Err(KernelError::Invalid("op_id must be 1 to 128 bytes".into())); }
                let fingerprint = format!("{:x}", Sha256::digest(json!([id, call.tool, call.args]).to_string()));
                if let Some(mut result) = store.claim_ui(&session, &call.op_id, &fingerprint, &call.tool,
                    &json!(domain.domains).to_string())?
                {
                    if doc.manifest.capabilities.state && result["is_error"] == false {
                        Self::attach_plugin_live_state(&store, &mut result)?;
                    }
                    return Ok(result);
                }
            }
            let (mut content, is_error, needs_run, undo) = if let Some(service) = service {
                match service.call_tool(&call.tool, call.args, Caller::Ui, None).await {
                    Ok(reply) => (reply.content, reply.is_error, reply.backend_task.is_some(), reply.undo),
                    Err(error) => (error, true, false, None),
                }
            } else {
                let ctx = ToolCtx { caller_env: None, workspace: root.clone().or_else(|| kernel.inner.vesperforge_home.clone()).unwrap_or_default(), run: RunPolicy::HOST, session_uid: None };
                let (out, needs_run) = tool.call_ui(call.args, &ctx).await;
                (out.content, out.is_error, needs_run, None)
            };
            let embedded = serde_json::from_str::<Value>(&content).ok().and_then(|mut body| {
                let undo = body.as_object_mut()?.remove("undo")?;
                content = body.to_string();
                Some(undo)
            });
            let mut result = if needs_run { backend_task_requires_run() } else { json!({"content":content,"is_error":is_error}) };
            if audit {
                let receipt = store.finish_ui(&session, &call.op_id, &result)?;
                kernel.patch_view(root.as_deref(), &id, |patch| patch.receipt_appended.push(receipt));
            }
            if !is_error && !needs_run && doc.manifest.capabilities.state {
                Self::attach_plugin_live_state(&store, &mut result)?;
            }
            if reversible && !needs_run && !is_error
                && let Some(value) = undo.or(embedded).filter(|value| value.to_string().len() <= 64 * 1024)
                && let Ok(undo) = serde_json::from_value::<vf_harness_proto::view::ViewUndo>(value)
                && !undo.label.trim().is_empty()
                && doc.manifest.capabilities.tools.iter().any(|entry| entry.name() == undo.tool
                    && entry.class() == PluginToolClass::Write && !entry.costly() && !entry.confirm())
            {
                result["undo"] = json!(undo);
            }
            Ok(result)
        }).await.map_err(|error| KernelError::Io(std::io::Error::other(error)))?
    }
}

fn backend_task_requires_run() -> Value {
    json!({"code":"backend_task_requires_run","message":"long-running backend tasks must run through a session turn"})
}

/// Splits an image adapter listing into its adapters and whether it holds every one. A bare array
/// is a full listing.
fn adapter_listing(listing: Value) -> (Value, bool) {
    match listing {
        Value::Object(mut fields) => {
            let complete = fields.get("complete").and_then(Value::as_bool).unwrap_or(true);
            (fields.remove("data").unwrap_or_else(|| json!([])), complete)
        }
        listing => (listing, true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_listing_keeps_the_array_and_reads_completeness() {
        let rows = json!([{"name": "a.safetensors"}]);
        for (listing, complete) in [
            (json!({"data": rows, "complete": false}), false),
            (json!({"data": rows, "complete": true}), true),
            (json!({"data": rows}), true),
            (rows.clone(), true),
        ] {
            assert_eq!(adapter_listing(listing.clone()), (rows.clone(), complete), "{listing}");
        }
    }
}
