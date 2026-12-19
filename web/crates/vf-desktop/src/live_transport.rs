//! Live HTTP/1.1 and SSE transport bridging `VfWebApp` intents and real-time harness events.

use crate::http_sse::{
    CancelHandle, HttpRequest, HttpResponse, SseStreamExit, http_request,
    http_request_with_progress, stream_sse,
};
use crate::image_io::{self, MAX_BITMAP_EDGE};
use crate::storage::{DesktopUiState, SharedUiState};
use crate::transport::IntentSink;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use vf_harness_proto::events::{
    ActionResponse, BtwFrame, Envelope, KernelCommand, SessionRuleView,
};
use vf_harness_proto::jobs::JobView;
use vf_harness_proto::rollback::{FileRollbackDiff, FileRollbackPlan};
use vf_harness_proto::search::SearchResponse;
use vf_harness_proto::session::{SessionPage, SessionSummary};
use vf_harness_proto::tree::{OpId, SessionAddr};
use vf_harness_proto::workspace::{ApplyPatchResult, GitDiffView, WorktreeInfo};
use vf_web::app::{AttachmentMeta, ReviewReply, UiEvent, VfWebApp};
use vf_web::bridge::tree::RequestKind as TreeRequestKind;
use vf_web::composer::AttachmentUploadState;
use vf_web::state::{
    ClientIntent, ConnectionStatus, ContextProbeResult, FsDirsResponse, ModelCatalogPage,
    PathSnapshot, SkillEntry, ThemePreference, ToastMessage, ToastTone, UnavailableTarget,
};

pub const MAX_BLOB_BYTES: usize = 64 * 1024 * 1024;
const MAX_LOCAL_PREVIEWS: usize = 32;
const WORKER_THREADS: usize = 4;
const MAX_TURN_DETAIL_BYTES: usize = 4 * 1024 * 1024;
const EVENT_NEEDS_RENDER: u32 = 1;
const EVENT_REFRESH_DIFF: u32 = 1 << 1;
const TEAM_EVENT_NEEDS_SNAPSHOT: u32 = 1 << 1;

/// Four-level algebraic fence guarding asynchronous replies against stale views.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FenceScope {
    Generation,
    Session {
        session_uid: String,
    },
    Branch {
        session_uid: String,
        branch_id: String,
    },
    Team {
        team_id: i64,
        lead_uid: String,
    },
}
#[derive(Clone, Debug, PartialEq, Eq)]
enum ConnectionTarget {
    Branch { session: String, branch: String },
    Team { team: i64 },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamSlot {
    MainBranch,
    MainTeam,
    TeamLead,
    MemberPeek,
}
#[derive(Clone, Debug)]
struct HttpOutcome {
    ok: bool,
    status: u16,
    text: String,
}
type HttpSettle = Box<dyn FnOnce(&mut LiveTransport, &mut VfWebApp, HttpOutcome) -> bool + Send>;

/// Routing decision for `ClientIntent::NavigateUrl`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NavigateAction {
    SetSafeMode(bool),
    PromptSignIn,
    OpenRecoveryInBrowser,
    OpenExternalUrl(String),
    Ignore,
}

/// Classifies a `ClientIntent::NavigateUrl` target for the native desktop shell.
pub fn classify_navigate_url(url: &str, auth_required: bool) -> NavigateAction {
    let trimmed = url.trim();
    if trimmed.is_empty()
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return NavigateAction::Ignore;
    }
    let clean = trimmed.split('#').next().unwrap_or("");
    let (path, query) = match clean.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (clean, None),
    };
    let has_safe_param = query.is_some_and(|q| q.split('&').any(|pair| pair == "safe=1"));
    if path == "/" {
        return NavigateAction::SetSafeMode(has_safe_param);
    }
    if path == "/recovery" {
        return if auth_required {
            NavigateAction::PromptSignIn
        } else {
            NavigateAction::OpenRecoveryInBrowser
        };
    }
    if has_safe_param && path.starts_with('/') {
        return NavigateAction::SetSafeMode(true);
    }
    if trimmed.starts_with("https://") || trimmed.starts_with("http://") {
        return NavigateAction::OpenExternalUrl(trimmed.to_owned());
    }
    NavigateAction::Ignore
}

/// Optional initial target for booting a newly opened desktop window directly into a session
/// branch or agent team without creating a blank session first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BootTarget {
    Branch { session: String, branch: String },
    Team { team_id: i64 },
}

/// Native desktop side effect produced by `LiveTransport` for the window shell to execute.
#[derive(Debug)]
pub enum HostEffect {
    SetImageBgra {
        hash: String,
        width: u32,
        height: u32,
        bgra: Vec<u8>,
    },
    RemoveImage {
        hash: String,
    },
    CopyText {
        text: String,
    },
    CopyImagePng {
        png_bytes: Vec<u8>,
    },
    PickAttachments,
    SaveFile {
        file_name: String,
        bytes: Vec<u8>,
    },
    OpenTarget {
        target_kind: String,
        target: String,
    },
    PromptSignIn {
        base_url: String,
    },
    ClearBearerToken {
        base_url: String,
    },
    SetNotifyAway {
        enabled: bool,
    },
    NotifyAway {
        title: String,
    },
    SetTheme {
        preference: String,
    },
}

/// Local file or pasted screenshot payload queued for `POST /blob`.
#[derive(Clone, Debug)]
pub struct PendingUploadFile {
    pub name: String,
    pub mime: String,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
struct PendingUpload {
    session_uid: String,
    branch_id: String,
    name: String,
    mime: String,
    bytes: Vec<u8>,
}

/// Asynchronous event emitted by background HTTP/SSE threads to wake the UI thread.
pub struct TransportEvent(TransportEventInner);
impl std::fmt::Debug for TransportEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TransportEvent(..)")
    }
}
enum TransportEventInner {
    HttpDone {
        g: u64,
        scope: FenceScope,
        bypass_fence: bool,
        settle_on_401: bool,
        on_stale: Option<HttpSettle>,
        settle: HttpSettle,
        response: Result<HttpResponse, String>,
    },
    SseOpened {
        g: u64,
        slot: StreamSlot,
        stream_id: u64,
    },
    SseActivity {
        g: u64,
        slot: StreamSlot,
        stream_id: u64,
    },
    SseReconnecting {
        g: u64,
        slot: StreamSlot,
        stream_id: u64,
        retry_in_s: u32,
    },
    SseEvent {
        g: u64,
        slot: StreamSlot,
        stream_id: u64,
        session_uid: String,
        data: String,
    },
    SseClosed {
        g: u64,
        slot: StreamSlot,
        stream_id: u64,
        exit: Result<SseStreamExit, String>,
    },
    BtwFrame {
        req: u64,
        frame: BtwFrame,
    },
    BtwFailed {
        req: u64,
        message: String,
    },
    BlobUploadProgress {
        id: String,
        progress_pct: u8,
    },
    BlobUploadDone {
        id: String,
        generation: u64,
        response: Result<HttpResponse, String>,
    },
    ImageDecoded {
        hash: String,
        full: bool,
        width: u32,
        height: u32,
        bgra: Vec<u8>,
    },
    ImageFetchFailed {
        hash: String,
        full: bool,
        generation: u64,
        unauthorized: bool,
    },
    CopyImageDone {
        generation: u64,
        unauthorized: bool,
        result: Result<Vec<u8>, String>,
    },
    DownloadBlobDone {
        generation: u64,
        unauthorized: bool,
        file_name: String,
        result: Result<Vec<u8>, String>,
    },
}
enum WorkerTask {
    Http(WorkerJob),
    UploadBlob {
        id: String,
        generation: u64,
        request: HttpRequest,
    },
    FetchImage {
        hash: String,
        full: bool,
        generation: u64,
        request: HttpRequest,
    },
    CopyImageBlob {
        generation: u64,
        request: HttpRequest,
    },
    DownloadBlob {
        generation: u64,
        file_name: String,
        request: HttpRequest,
    },
}
struct WorkerJob {
    g: u64,
    scope: FenceScope,
    bypass_fence: bool,
    settle_on_401: bool,
    on_stale: Option<HttpSettle>,
    settle: HttpSettle,
    request: HttpRequest,
}
#[derive(Default)]
struct SeqCounters {
    stream: u64,
    models: u64,
    models_applied: u64,
    sessions: u64,
    archived: u64,
    settings: u64,
    worktree: u64,
}

pub struct LiveTransport {
    base_url: String,
    bearer_token: Option<String>,
    default_cwd: Option<String>,
    ui_state: SharedUiState,
    notify: Arc<dyn Fn(TransportEvent) + Send + Sync>,
    job_tx: Option<mpsc::Sender<WorkerTask>>,
    workers: Vec<JoinHandle<()>>,
    address_generation: u64,
    address_loading: bool,
    connection_target: Option<ConnectionTarget>,
    streams: [Option<(u64, CancelHandle)>; 3],
    peek_session: Option<String>,
    last_peek_refresh: Option<Instant>,
    btw_streams: BTreeMap<u64, CancelHandle>,
    seqs: SeqCounters,
    composing_new_session: bool,
    pending_effects: Vec<HostEffect>,
    pending_uploads: HashMap<String, PendingUpload>,
    in_flight_images: HashSet<(String, bool)>,
    loaded_images: HashSet<(String, bool)>,
    failed_images: HashSet<String>,
    local_previews: VecDeque<String>,
    next_upload_seq: u64,
}

impl LiveTransport {
    pub fn new(
        base_url: String,
        bearer_token: Option<String>,
        ui_state_path: Option<PathBuf>,
        notify: Arc<dyn Fn(TransportEvent) + Send + Sync>,
    ) -> Self {
        Self::with_shared_ui_state(
            base_url,
            bearer_token,
            SharedUiState::from_path(ui_state_path),
            notify,
        )
    }

    /// Creates a `LiveTransport` backed by a process-shared `SharedUiState` so concurrent windows
    /// merge draft and preference updates safely onto one `ui-state.json`.
    pub fn with_shared_ui_state(
        base_url: String,
        bearer_token: Option<String>,
        ui_state: SharedUiState,
        notify: Arc<dyn Fn(TransportEvent) + Send + Sync>,
    ) -> Self {
        let (tx, rx) = mpsc::channel::<WorkerTask>();
        let shared_rx = Arc::new(Mutex::new(rx));
        let mut workers = Vec::with_capacity(WORKER_THREADS);
        for _ in 0..WORKER_THREADS {
            let (rx_c, n_c) = (Arc::clone(&shared_rx), Arc::clone(&notify));
            if let Ok(h) = thread::Builder::new()
                .name("vf-http-worker".to_owned())
                .spawn(move || {
                    loop {
                        let Some(task) = rx_c.lock().ok().and_then(|g| g.recv().ok()) else {
                            break;
                        };
                        match task {
                            WorkerTask::Http(j) => {
                                let response = http_request(&j.request);
                                (n_c)(TransportEvent(TransportEventInner::HttpDone {
                                    g: j.g,
                                    scope: j.scope,
                                    bypass_fence: j.bypass_fence,
                                    settle_on_401: j.settle_on_401,
                                    on_stale: j.on_stale,
                                    settle: j.settle,
                                    response,
                                }));
                            }
                            WorkerTask::UploadBlob {
                                id,
                                generation,
                                request,
                            } => {
                                let id_prog = id.clone();
                                let mut on_progress = |pct: u8| {
                                    (n_c)(TransportEvent(
                                        TransportEventInner::BlobUploadProgress {
                                            id: id_prog.clone(),
                                            progress_pct: pct,
                                        },
                                    ));
                                };
                                let response =
                                    http_request_with_progress(&request, &mut on_progress);
                                (n_c)(TransportEvent(TransportEventInner::BlobUploadDone {
                                    id,
                                    generation,
                                    response,
                                }));
                            }
                            WorkerTask::FetchImage {
                                hash,
                                full,
                                generation,
                                request,
                            } => {
                                let ev = match http_request(&request) {
                                    Ok(resp) if resp.status == 401 => {
                                        TransportEventInner::ImageFetchFailed {
                                            hash,
                                            full,
                                            generation,
                                            unauthorized: true,
                                        }
                                    }
                                    Ok(resp) if resp.ok() => {
                                        let max_edge = (!full).then_some(MAX_BITMAP_EDGE);
                                        match image_io::decode_image_bgra(&resp.body, max_edge) {
                                            Ok(img) => TransportEventInner::ImageDecoded {
                                                hash,
                                                full,
                                                width: img.width,
                                                height: img.height,
                                                bgra: img.bgra,
                                            },
                                            Err(_) => TransportEventInner::ImageFetchFailed {
                                                hash,
                                                full,
                                                generation,
                                                unauthorized: false,
                                            },
                                        }
                                    }
                                    _ => TransportEventInner::ImageFetchFailed {
                                        hash,
                                        full,
                                        generation,
                                        unauthorized: false,
                                    },
                                };
                                (n_c)(TransportEvent(ev));
                            }
                            WorkerTask::CopyImageBlob {
                                generation,
                                request,
                            } => {
                                let (unauthorized, result) = match http_request(&request) {
                                    Ok(resp) if resp.status == 401 => {
                                        (true, Err("Sign in required to copy image".to_owned()))
                                    }
                                    Ok(resp) if resp.ok() => {
                                        let converted = if image_io::is_png_bytes(&resp.body) {
                                            Ok(resp.body)
                                        } else {
                                            image_io::encode_png(&resp.body)
                                        };
                                        (false, converted)
                                    }
                                    Ok(resp) => (
                                        false,
                                        Err(extract_error_message(&resp.text(), resp.status)),
                                    ),
                                    Err(err) => (false, Err(err)),
                                };
                                (n_c)(TransportEvent(TransportEventInner::CopyImageDone {
                                    generation,
                                    unauthorized,
                                    result,
                                }));
                            }
                            WorkerTask::DownloadBlob {
                                generation,
                                file_name,
                                request,
                            } => {
                                let (unauthorized, result) = match http_request(&request) {
                                    Ok(resp) if resp.status == 401 => {
                                        (true, Err("Sign in required to download file".to_owned()))
                                    }
                                    Ok(resp) if resp.ok() => (false, Ok(resp.body)),
                                    Ok(resp) => (
                                        false,
                                        Err(extract_error_message(&resp.text(), resp.status)),
                                    ),
                                    Err(err) => (false, Err(err)),
                                };
                                (n_c)(TransportEvent(TransportEventInner::DownloadBlobDone {
                                    generation,
                                    unauthorized,
                                    file_name,
                                    result,
                                }));
                            }
                        }
                    }
                })
            {
                workers.push(h);
            }
        }
        Self {
            base_url: base_url.trim_end_matches('/').to_owned(),
            bearer_token,
            default_cwd: None,
            ui_state,
            notify,
            job_tx: Some(tx),
            workers,
            address_generation: 0,
            address_loading: false,
            connection_target: None,
            streams: [None, None, None],
            peek_session: None,
            last_peek_refresh: None,
            btw_streams: BTreeMap::new(),
            seqs: SeqCounters::default(),
            composing_new_session: false,
            pending_effects: Vec::new(),
            pending_uploads: HashMap::new(),
            in_flight_images: HashSet::new(),
            loaded_images: HashSet::new(),
            failed_images: HashSet::new(),
            local_previews: VecDeque::new(),
            next_upload_seq: 0,
        }
    }
    pub fn take_host_effects(&mut self) -> Vec<HostEffect> {
        std::mem::take(&mut self.pending_effects)
    }
    pub fn remove_pending_upload(&mut self, id: &str) {
        self.pending_uploads.remove(id);
    }
    pub fn evict_loaded_image(&mut self, hash: &str) {
        self.loaded_images.remove(&(hash.to_owned(), false));
        self.loaded_images.remove(&(hash.to_owned(), true));
    }
    pub fn is_local_preview(&self, hash: &str) -> bool {
        self.local_previews.iter().any(|k| k == hash)
    }
    pub fn has_loaded_image(&self, hash: &str, full: bool) -> bool {
        if full {
            self.loaded_images.contains(&(hash.to_owned(), true))
        } else {
            self.loaded_images.contains(&(hash.to_owned(), false))
                || self.loaded_images.contains(&(hash.to_owned(), true))
        }
    }

    fn record_local_preview(&mut self, key: String) {
        while self.local_previews.len() >= MAX_LOCAL_PREVIEWS {
            if let Some(evicted) = self.local_previews.pop_front() {
                self.pending_effects
                    .push(HostEffect::RemoveImage { hash: evicted });
            }
        }
        self.local_previews.push_back(key);
    }

    fn prune_pending_uploads(&mut self, app: &VfWebApp) {
        self.pending_uploads.retain(|id, u| {
            app.composer
                .has_attachment(&u.session_uid, &u.branch_id, id)
        });
    }

    /// Queues local files or clipboard screenshots for `POST /blob` upload with immediate local
    /// image previews when `ImageIO` decoding is available.
    pub fn attach_files(
        &mut self,
        app: &mut VfWebApp,
        files: Vec<PendingUploadFile>,
        is_paste: bool,
    ) {
        if files.is_empty() {
            return;
        }
        if app.team_text_only() {
            let ev = if is_paste {
                UiEvent::ComposerPasteFiles { files: Vec::new() }
            } else {
                UiEvent::StageDropFiles { files: Vec::new() }
            };
            self.dispatch_and_execute(app, ev);
            return;
        }
        let (sid, bid) = (active_session_uid(app), active_branch_id(app));
        if sid.is_empty() {
            return;
        }
        let mut metas = Vec::with_capacity(files.len());
        let mut queued = Vec::with_capacity(files.len());
        for file in files {
            self.next_upload_seq = self.next_upload_seq.saturating_add(1);
            let id = format!("att-{}-{}", wall_now_ms(), self.next_upload_seq);
            let mut width = None;
            let mut height = None;
            let mut preview = None;
            if image_io::is_inline_image_mime(&file.mime)
                && let Ok(decoded) = image_io::decode_image_bgra(&file.bytes, Some(MAX_BITMAP_EDGE))
            {
                let preview_key = format!("local-preview-{id}");
                self.record_local_preview(preview_key.clone());
                self.pending_effects.push(HostEffect::SetImageBgra {
                    hash: preview_key.clone(),
                    width: decoded.width,
                    height: decoded.height,
                    bgra: decoded.bgra,
                });
                width = Some(decoded.orig_width);
                height = Some(decoded.orig_height);
                preview = Some(preview_key);
            }
            metas.push(AttachmentMeta {
                id: id.clone(),
                name: file.name.clone(),
                mime: file.mime.clone(),
                byte_len: file.bytes.len() as u64,
                width,
                height,
                preview,
            });
            queued.push((
                id,
                PendingUpload {
                    session_uid: sid.clone(),
                    branch_id: bid.clone(),
                    name: file.name,
                    mime: file.mime,
                    bytes: file.bytes,
                },
            ));
        }
        let ev = if is_paste {
            UiEvent::ComposerPasteFiles { files: metas }
        } else {
            UiEvent::StageDropFiles { files: metas }
        };
        self.dispatch_and_execute(app, ev);
        for (id, payload) in queued {
            self.pending_uploads.insert(id.clone(), payload);
            self.enqueue_blob_upload(&id);
        }
    }

    fn enqueue_blob_upload(&self, id: &str) {
        let Some(tx) = &self.job_tx else { return };
        let Some(item) = self.pending_uploads.get(id) else {
            return;
        };
        let encoded_name = url_encode(&item.name);
        let headers = self.auth_headers(&[
            ("Content-Type", item.mime.as_str()),
            ("x-file-name", encoded_name.as_str()),
        ]);
        let request = HttpRequest {
            method: "POST".to_owned(),
            url: format!("{}/blob", self.base_url),
            headers,
            body: Some(item.bytes.clone()),
            timeout: Some(Duration::from_secs(60)),
            max_bytes: Some(256 * 1024),
        };
        let _ = tx.send(WorkerTask::UploadBlob {
            id: id.to_owned(),
            generation: self.address_generation,
            request,
        });
    }

    /// Requests background `GET /blob/{hash}` fetch and `ImageIO` decoding for any missing scene
    /// images, deduplicating in-flight hashes and skipping hashes that already failed.
    pub fn request_scene_images(&mut self, needed: &[(String, bool)]) {
        let Some(tx) = &self.job_tx else { return };
        for (hash, full) in needed {
            if !image_io::is_valid_blob_hash(hash) || self.is_local_preview(hash) {
                continue;
            }
            if self.failed_images.contains(hash) || self.has_loaded_image(hash, *full) {
                continue;
            }
            let key = (hash.clone(), *full);
            if !self.in_flight_images.insert(key) {
                continue;
            }
            let url = if *full {
                format!("{}/blob/{hash}", self.base_url)
            } else {
                format!("{}/blob/{hash}?max_edge={MAX_BITMAP_EDGE}", self.base_url)
            };
            let request = HttpRequest {
                method: "GET".to_owned(),
                url,
                headers: self.auth_headers(&[]),
                body: None,
                timeout: Some(Duration::from_secs(30)),
                max_bytes: Some(MAX_BLOB_BYTES),
            };
            let _ = tx.send(WorkerTask::FetchImage {
                hash: hash.clone(),
                full: *full,
                generation: self.address_generation,
                request,
            });
        }
    }
    pub fn base_url(&self) -> &str {
        &self.base_url
    }
    pub fn ui_state(&self) -> DesktopUiState {
        self.ui_state.snapshot()
    }
    pub fn address_generation(&self) -> u64 {
        self.address_generation
    }
    pub fn is_address_loading(&self) -> bool {
        self.address_loading
    }
    pub fn open_branch(&mut self, app: &mut VfWebApp, sid: &str, bid: &str) {
        self.load_branch_snapshot(app, sid, bid, None, false);
    }
    pub fn open_team(&mut self, app: &mut VfWebApp, team_id: i64) {
        self.load_team_snapshot(app, team_id, false);
    }
    pub fn flush_drafts(&mut self, app: &mut VfWebApp, force: bool) {
        self.prune_pending_uploads(app);
        let writes = app.take_draft_writes(force);
        self.ui_state
            .mutate_and_save(|state| state.apply_draft_writes(&writes));
    }
    pub fn save_window_size(&mut self, w: u32, h: u32) {
        self.ui_state.mutate_and_save(|state| {
            if state.window_size != Some((w, h)) {
                state.window_size = Some((w, h));
                true
            } else {
                false
            }
        });
    }

    pub fn save_font_scale(&mut self, scale: f32) {
        self.ui_state.mutate_and_save(|state| {
            if state.font_scale != Some(scale) {
                state.font_scale = Some(scale);
                true
            } else {
                false
            }
        });
    }
    pub fn shutdown(&mut self) {
        self.close_all_streams();
        for (_, h) in std::mem::take(&mut self.btw_streams) {
            h.cancel();
        }
        self.job_tx.take();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
    /// Updates the bearer token, clears cached image fetch failures, and reconnects.
    pub fn set_bearer_token(&mut self, app: &mut VfWebApp, token: Option<String>) {
        self.bearer_token = token.map(|t| t.trim().to_owned()).filter(|t| !t.is_empty());
        self.failed_images.clear();
        self.reload_current_or_boot(app);
    }

    /// Clears the in-memory bearer token and moves this window into `AuthRequired` without
    /// issuing another logout HTTP request.
    pub fn clear_bearer_token_and_require_sign_in(&mut self, app: &mut VfWebApp) {
        self.flush_drafts(app, true);
        self.bearer_token = None;
        self.failed_images.clear();
        let g = self.address_generation;
        self.require_sign_in(app, g);
    }

    /// Mirrors a cross-window `notify_when_away` preference update into memory without rewriting
    /// the shared UI state file.
    pub fn sync_notify_when_away(&mut self, enabled: bool) {
        self.ui_state
            .mutate_in_memory(|state| state.notify_when_away = enabled);
    }

    fn reload_current_or_boot(&mut self, app: &mut VfWebApp) {
        match self.connection_target.clone() {
            Some(ConnectionTarget::Branch { session, branch }) => {
                self.load_branch_snapshot(app, &session, &branch, None, false);
                let g = self.address_generation;
                self.fetch_model_catalog(g, None);
                self.fetch_global_settings(g);
                self.fetch_session_list(g, false);
            }
            Some(ConnectionTarget::Team { team }) => {
                self.open_team(app, team);
                let g = self.address_generation;
                self.fetch_model_catalog(g, None);
                self.fetch_global_settings(g);
                self.fetch_session_list(g, false);
            }
            None => {
                self.flush_drafts(app, true);
                let cwd = self.default_cwd.clone();
                self.boot(app, cwd.as_deref());
            }
        }
    }

    pub fn boot(&mut self, app: &mut VfWebApp, default_cwd: Option<&str>) {
        self.boot_with_target(app, default_cwd, None);
    }

    /// Restores persisted UI preferences and connects either to an explicit initial target or by
    /// creating or reusing a default session.
    pub fn boot_with_target(
        &mut self,
        app: &mut VfWebApp,
        default_cwd: Option<&str>,
        target: Option<BootTarget>,
    ) {
        if let Some(cwd) = default_cwd {
            self.default_cwd = Some(cwd.to_owned());
        }
        let snapshot = self.ui_state.snapshot();
        let writes = app.load_drafts(snapshot.draft_entries());
        self.ui_state
            .mutate_and_save(|state| state.apply_draft_writes(&writes));
        app.set_tree_summary(snapshot.tree_summary);
        if !snapshot.collapsed_groups.is_empty() {
            let _ = app.dispatch_ui_event(UiEvent::RestoreCollapsedGroups {
                groups: snapshot.collapsed_groups,
            });
        }
        let _ = app.dispatch_ui_event(UiEvent::NotifyAway {
            enabled: snapshot.notify_when_away,
        });
        match target {
            Some(BootTarget::Branch { session, branch }) => {
                self.open_branch(app, &session, &branch);
                let g = self.address_generation;
                self.fetch_model_catalog(g, None);
                self.fetch_global_settings(g);
                self.fetch_session_list(g, false);
                return;
            }
            Some(BootTarget::Team { team_id }) => {
                self.open_team(app, team_id);
                let g = self.address_generation;
                self.fetch_model_catalog(g, None);
                self.fetch_global_settings(g);
                self.fetch_session_list(g, false);
                return;
            }
            None => {}
        }
        self.address_generation = self.address_generation.saturating_add(1);
        let g = self.address_generation;
        self.post(
            g,
            FenceScope::Generation,
            "/v1/sessions",
            to_json_bytes(&json!({ "cwd": default_cwd.unwrap_or(".") })),
            false,
            Box::new(move |this, app, res| {
                let d: Option<Value> = serde_json::from_str(&res.text).ok();
                if let Some(sid) = d
                    .as_ref()
                    .and_then(|v| v.get("session"))
                    .and_then(Value::as_str)
                {
                    this.load_branch_snapshot(
                        app,
                        sid,
                        d.as_ref()
                            .and_then(|v| v.get("branch"))
                            .and_then(Value::as_str)
                            .unwrap_or("main"),
                        None,
                        false,
                    );
                } else {
                    this.show_connection_error(
                        app,
                        g,
                        res.status,
                        "Unable to open session".to_owned(),
                    );
                }
                true
            }),
        );
        self.fetch_model_catalog(g, None);
        self.fetch_global_settings(g);
        self.fetch_session_list(g, false);
    }

    /// Consumes a pending right-pane turn-detail or raw-output request when not switching addresses.
    pub fn poll_turn_detail(&mut self, app: &mut VfWebApp) {
        if self.address_loading {
            return;
        }
        let Some(req) = app.take_turn_detail_request() else {
            return;
        };
        let (g, dgen) = (self.address_generation, req.generation);
        let path = match req.node {
            Some(node) => format!("{}/nodes/{node}/raw", session_path(&req.session_uid)),
            None => format!(
                "{}/turns/{}?tip={}",
                branch_path(&req.session_uid, &req.branch_id),
                req.turn,
                req.tip
            ),
        };
        self.request_http(
            g,
            FenceScope::Branch {
                session_uid: req.session_uid,
                branch_id: req.branch_id,
            },
            false,
            true,
            "GET",
            &path,
            None,
            Some(MAX_TURN_DETAIL_BYTES),
            Some(Box::new(move |_, app, _| {
                app.discard_turn_detail_request(dgen)
            })),
            Box::new(move |_, app, res| {
                if !app.turn_detail_is_current(dgen) || res.status == 401 {
                    return app.discard_turn_detail_request(dgen);
                }
                app.finish_turn_detail_request(dgen, res.ok, res.text);
                true
            }),
        );
    }

    /// Synchronizes the team member peek snapshot and SSE stream with `app.active_member_peek()`.
    pub fn sync_member_peek(&mut self, app: &mut VfWebApp) {
        let uid = (self.streams.get(1).is_some_and(Option::is_some) && !self.address_loading)
            .then(|| app.active_member_peek().map(str::to_owned))
            .flatten();
        if uid == self.peek_session {
            return;
        }
        if let Some(slot) = self.streams.get_mut(2)
            && let Some((_, h)) = slot.take()
        {
            h.cancel();
            app.clear_peek_stream();
        }
        self.peek_session = uid.clone();
        let (Some(uid), Some(team_id)) = (uid, app.active_team_id()) else {
            return;
        };
        let lead = active_session_uid(app);
        if uid == lead {
            return;
        }
        let g = self.address_generation;
        self.get(
            g,
            FenceScope::Team {
                team_id,
                lead_uid: lead,
            },
            &branch_path(&uid, "main"),
            false,
            Box::new(move |this, app, res| {
                if !res.ok || app.active_member_peek() != Some(uid.as_str()) {
                    return false;
                }
                let Ok(snap) = serde_json::from_str::<PathSnapshot>(&res.text) else {
                    return false;
                };
                let Some(after) = app.load_peek_stream(&uid, snap) else {
                    return false;
                };
                this.spawn_sse_slot(
                    StreamSlot::MemberPeek,
                    g,
                    format!("{}/events?after={after}", branch_path(&uid, "main")),
                    after,
                    uid,
                );
                true
            }),
        );
    }

    fn auth_headers(&self, extra: &[(&str, &str)]) -> Vec<(String, String)> {
        let mut h: Vec<(String, String)> = extra
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        if let Some(t) = &self.bearer_token {
            h.push(("Authorization".to_owned(), format!("Bearer {t}")));
        }
        h
    }
    fn get(&self, g: u64, scope: FenceScope, path: &str, settle_on_401: bool, settle: HttpSettle) {
        self.request_http(
            g,
            scope,
            false,
            settle_on_401,
            "GET",
            path,
            None,
            None,
            None,
            settle,
        );
    }
    fn post(
        &self,
        g: u64,
        scope: FenceScope,
        path: &str,
        body: Option<Vec<u8>>,
        settle_on_401: bool,
        settle: HttpSettle,
    ) {
        self.request_http(
            g,
            scope,
            false,
            settle_on_401,
            "POST",
            path,
            body,
            None,
            None,
            settle,
        );
    }
    #[allow(clippy::too_many_arguments)]
    fn request_http(
        &self,
        g: u64,
        scope: FenceScope,
        bypass_fence: bool,
        settle_on_401: bool,
        method: &str,
        path: &str,
        body: Option<Vec<u8>>,
        max_bytes: Option<usize>,
        on_stale: Option<HttpSettle>,
        settle: HttpSettle,
    ) {
        let Some(tx) = &self.job_tx else { return };
        let extra = if body.is_some() {
            &[("Content-Type", "application/json")][..]
        } else {
            &[]
        };
        let request = HttpRequest {
            method: method.to_owned(),
            url: format!("{}{path}", self.base_url),
            headers: self.auth_headers(extra),
            body,
            timeout: Some(Duration::from_secs(30)),
            max_bytes,
        };
        let _ = tx.send(WorkerTask::Http(WorkerJob {
            g,
            scope,
            bypass_fence,
            settle_on_401,
            on_stale,
            settle,
            request,
        }));
    }

    pub fn check_fence(&self, app: &VfWebApp, g: u64, scope: &FenceScope) -> bool {
        if g != self.address_generation {
            return false;
        }
        match scope {
            FenceScope::Generation => true,
            FenceScope::Team { team_id, lead_uid } => {
                !self.address_loading
                    && app.active_team_id() == Some(*team_id)
                    && active_session_uid(app) == *lead_uid
            }
            FenceScope::Session { session_uid } => {
                !self.address_loading
                    && !session_uid.is_empty()
                    && active_session_uid(app) == *session_uid
            }
            FenceScope::Branch {
                session_uid,
                branch_id,
            } => {
                !self.address_loading
                    && !session_uid.is_empty()
                    && active_session_uid(app) == *session_uid
                    && active_branch_id(app) == *branch_id
            }
        }
    }

    fn close_all_streams(&mut self) {
        for slot in &mut self.streams {
            if let Some((_, h)) = slot.take() {
                h.cancel();
            }
        }
        self.peek_session = None;
    }
    fn slot_index(slot: StreamSlot) -> usize {
        match slot {
            StreamSlot::MainBranch | StreamSlot::MainTeam => 0,
            StreamSlot::TeamLead => 1,
            StreamSlot::MemberPeek => 2,
        }
    }
    fn is_current_stream(&self, g: u64, slot: StreamSlot, id: u64) -> bool {
        g == self.address_generation
            && self
                .streams
                .get(Self::slot_index(slot))
                .and_then(Option::as_ref)
                .is_some_and(|(s, _)| *s == id)
    }

    fn spawn_sse_slot(
        &mut self,
        slot: StreamSlot,
        g: u64,
        path: String,
        after: u64,
        session_uid: String,
    ) {
        self.seqs.stream = self.seqs.stream.saturating_add(1);
        let (stream_id, cancel) = (self.seqs.stream, CancelHandle::new());
        if let Some(cell) = self.streams.get_mut(Self::slot_index(slot))
            && let Some((_, old)) = cell.replace((stream_id, cancel.clone()))
        {
            old.cancel();
        }
        let (base_url, headers, notify) = (
            self.base_url.clone(),
            self.auth_headers(&[]),
            Arc::clone(&self.notify),
        );
        let _ = thread::Builder::new()
            .name("vf-sse-stream".to_owned())
            .spawn(move || {
                let (mut cursor, mut retry_s) = (after.to_string(), 1u32);
                while !cancel.is_cancelled() {
                    let mut on_open = || {
                        (notify)(TransportEvent(TransportEventInner::SseOpened {
                            g,
                            slot,
                            stream_id,
                        }))
                    };
                    let mut on_act = || {
                        retry_s = 1;
                        (notify)(TransportEvent(TransportEventInner::SseActivity {
                            g,
                            slot,
                            stream_id,
                        }));
                    };
                    let mut on_ev = |ty: &str, data: &str| {
                        if ty == "message" {
                            (notify)(TransportEvent(TransportEventInner::SseEvent {
                                g,
                                slot,
                                stream_id,
                                session_uid: session_uid.clone(),
                                data: data.to_owned(),
                            }));
                        }
                    };
                    let exit = stream_sse(
                        &format!("{base_url}{path}"),
                        "GET",
                        &headers,
                        None,
                        &mut cursor,
                        &cancel,
                        &mut on_open,
                        &mut on_act,
                        &mut on_ev,
                    );
                    if matches!(
                        exit,
                        Ok(SseStreamExit::Cancelled) | Ok(SseStreamExit::HttpError { .. })
                    ) || cancel.is_cancelled()
                    {
                        (notify)(TransportEvent(TransportEventInner::SseClosed {
                            g,
                            slot,
                            stream_id,
                            exit,
                        }));
                        break;
                    }
                    let wait = if matches!(
                        exit,
                        Ok(SseStreamExit::Ended {
                            received_activity: true
                        })
                    ) {
                        Duration::from_millis(250)
                    } else {
                        let cur = retry_s;
                        retry_s = (retry_s * 2).min(16);
                        (notify)(TransportEvent(TransportEventInner::SseReconnecting {
                            g,
                            slot,
                            stream_id,
                            retry_in_s: cur,
                        }));
                        Duration::from_secs(u64::from(cur))
                    };
                    if cancel.wait_cancel_timeout(wait) {
                        break;
                    }
                }
            });
    }

    fn begin_address_load(&mut self, app: &mut VfWebApp, target: ConnectionTarget) -> u64 {
        self.close_all_streams();
        app.clear_peek_stream();
        self.address_generation = self.address_generation.saturating_add(1);
        self.address_loading = true;
        self.connection_target = Some(target);
        app.begin_address_load();
        app.state.connection = ConnectionStatus::LoadingHistory;
        self.address_generation
    }

    fn load_branch_snapshot(
        &mut self,
        app: &mut VfWebApp,
        sid: &str,
        bid: &str,
        after_compose: Option<(String, bool)>,
        team_lp: bool,
    ) {
        if sid.is_empty() {
            return;
        }
        let (sid, bid) = (
            sid.to_owned(),
            if bid.is_empty() { "main" } else { bid }.to_owned(),
        );
        let g = self.begin_address_load(
            app,
            ConnectionTarget::Branch {
                session: sid.clone(),
                branch: bid.clone(),
            },
        );
        self.get(
            g,
            FenceScope::Generation,
            &branch_path(&sid, &bid),
            false,
            Box::new(move |this, app, res| {
                this.address_loading = false;
                if !res.ok {
                    this.show_connection_error(
                        app,
                        g,
                        res.status,
                        extract_error_message(&res.text, res.status),
                    );
                    return true;
                }
                let Ok(snap) = serde_json::from_str::<PathSnapshot>(&res.text) else {
                    this.show_connection_error(app, g, 0, "Invalid path snapshot".to_owned());
                    return true;
                };
                if snap.addr.session != sid || snap.addr.branch != bid {
                    this.show_connection_error(app, g, 0, "Snapshot address mismatch".to_owned());
                    return true;
                }
                let after = snap.last_seq;
                app.load_path_snapshot(snap);
                if let Some((text, submit)) = after_compose {
                    let f = app.settle_compose_new_session(text, submit);
                    this.execute_intents(app, f);
                }
                if team_lp {
                    let _ = app.activate_team_launchpad(&sid);
                }
                this.flush_drafts(app, false);
                this.spawn_sse_slot(
                    StreamSlot::MainBranch,
                    g,
                    format!("{}/events?after={after}", branch_path(&sid, &bid)),
                    after,
                    sid.clone(),
                );
                this.fetch_session_diff_and_worktree(g, &sid, true);
                this.dispatch_and_execute(app, UiEvent::SessionsStale);
                true
            }),
        );
    }

    fn load_team_snapshot(&mut self, app: &mut VfWebApp, team_id: i64, keep_stream: bool) {
        if team_id <= 0 {
            return;
        }
        let g = if keep_stream {
            self.address_generation
        } else {
            self.begin_address_load(app, ConnectionTarget::Team { team: team_id })
        };
        let scope = if keep_stream {
            FenceScope::Team {
                team_id,
                lead_uid: active_session_uid(app),
            }
        } else {
            FenceScope::Generation
        };
        self.get(
            g,
            scope,
            &team_path(team_id),
            false,
            Box::new(move |this, app, res| {
                if !res.ok {
                    if !keep_stream {
                        this.address_loading = false;
                    }
                    this.show_connection_error(
                        app,
                        g,
                        res.status,
                        extract_error_message(&res.text, res.status),
                    );
                    return true;
                }
                let Ok(snap) = serde_json::from_str::<vf_web::app::team::TeamSnapshot>(&res.text)
                else {
                    if !keep_stream {
                        this.address_loading = false;
                    }
                    this.show_connection_error(app, g, 0, "Invalid team snapshot".to_owned());
                    return true;
                };
                if snap.team != team_id {
                    return false;
                }
                if keep_stream {
                    app.load_team_snapshot(snap);
                    return true;
                }
                let (lead_uid, team_after) = (snap.lead.clone(), snap.last_seq);
                this.get(
                    g,
                    FenceScope::Generation,
                    &branch_path(&lead_uid, "main"),
                    false,
                    Box::new(move |this, app, lr| {
                        this.address_loading = false;
                        if !lr.ok {
                            this.show_connection_error(
                                app,
                                g,
                                lr.status,
                                extract_error_message(&lr.text, lr.status),
                            );
                            return true;
                        }
                        let Ok(ls) = serde_json::from_str::<PathSnapshot>(&lr.text) else {
                            this.show_connection_error(
                                app,
                                g,
                                0,
                                "Invalid team lead snapshot".to_owned(),
                            );
                            return true;
                        };
                        if ls.addr.session != lead_uid || ls.addr.branch != "main" {
                            this.show_connection_error(
                                app,
                                g,
                                0,
                                "Team branch address mismatch".to_owned(),
                            );
                            return true;
                        }
                        let lead_after = ls.last_seq;
                        app.load_team_snapshot(snap);
                        app.load_team_lead_path(ls);
                        if let Some(t) = app.team.as_mut()
                            && let Some(open) = this
                                .ui_state
                                .snapshot()
                                .team_activity_open
                                .get(&team_id.to_string())
                                .copied()
                        {
                            t.activity_open = open;
                        }
                        this.spawn_sse_slot(
                            StreamSlot::MainTeam,
                            g,
                            format!("{}/events?after={team_after}", team_path(team_id)),
                            team_after,
                            lead_uid.clone(),
                        );
                        this.spawn_sse_slot(
                            StreamSlot::TeamLead,
                            g,
                            format!(
                                "{}/events?after={lead_after}",
                                branch_path(&lead_uid, "main")
                            ),
                            lead_after,
                            lead_uid,
                        );
                        this.sync_member_peek(app);
                        this.dispatch_and_execute(app, UiEvent::SessionsStale);
                        true
                    }),
                );
                true
            }),
        );
    }

    fn fetch_model_catalog(&mut self, g: u64, evict_model: Option<String>) {
        self.seqs.models = self.seqs.models.saturating_add(1);
        let seq = self.seqs.models;
        let (m, path) = match &evict_model {
            Some(v) => ("POST", format!("/v1/models/{}/evict", url_encode(v))),
            None => ("GET", "/v1/models".to_owned()),
        };
        self.request_http(
            g,
            FenceScope::Generation,
            true,
            false,
            m,
            &path,
            None,
            None,
            None,
            Box::new(move |this, app, res| {
                if seq < this.seqs.models_applied {
                    return false;
                }
                this.seqs.models_applied = seq;
                let failure = evict_model.map(|v| format!("Could not unload {v}"));
                if let Ok(page) = serde_json::from_str::<ModelCatalogPage>(&res.text) {
                    this.dispatch_and_execute(
                        app,
                        UiEvent::ModelsLoaded {
                            page,
                            error: (!res.ok).then_some(failure).flatten(),
                        },
                    );
                    return true;
                }
                if !res.ok {
                    this.dispatch_and_execute(
                        app,
                        UiEvent::ModelsLoaded {
                            page: ModelCatalogPage::default(),
                            error: Some(failure.unwrap_or_else(|| {
                                if res.status > 0 {
                                    format!("HTTP {}", res.status)
                                } else {
                                    "Network error".to_owned()
                                }
                            })),
                        },
                    );
                    return true;
                }
                false
            }),
        );
    }

    fn fetch_session_list(&mut self, g: u64, archived: bool) {
        let seq = if archived {
            self.seqs.archived += 1;
            self.seqs.archived
        } else {
            self.seqs.sessions += 1;
            self.seqs.sessions
        };
        let path = if archived {
            "/v1/sessions?archived=true&limit=50"
        } else {
            "/v1/sessions?limit=100"
        };
        self.request_http(
            g,
            FenceScope::Generation,
            false,
            true,
            "GET",
            path,
            None,
            None,
            Some(Box::new(move |this, app, _| {
                this.dispatch_and_execute(app, UiEvent::SessionListAborted { archived });
                true
            })),
            Box::new(move |this, app, res| {
                if seq
                    != if archived {
                        this.seqs.archived
                    } else {
                        this.seqs.sessions
                    }
                {
                    return false;
                }
                let page = res
                    .ok
                    .then(|| serde_json::from_str::<SessionPage>(&res.text).ok())
                    .flatten();
                this.dispatch_and_execute(
                    app,
                    match (archived, page) {
                        (false, Some(p)) => UiEvent::SessionsLoaded {
                            page: p,
                            now_ms: wall_now_ms(),
                        },
                        (false, None) => UiEvent::SessionsFailed,
                        (true, Some(p)) => UiEvent::ArchivedSessionsLoaded { page: p },
                        (true, None) => UiEvent::ArchivedSessionsFailed,
                    },
                );
                true
            }),
        );
    }

    fn fetch_global_settings(&mut self, g: u64) {
        self.seqs.settings = self.seqs.settings.saturating_add(1);
        let seq = self.seqs.settings;
        self.get(
            g,
            FenceScope::Generation,
            "/v1/settings",
            false,
            Box::new(move |this, app, res| {
                if seq != this.seqs.settings || !res.ok || res.text.is_empty() {
                    return false;
                }
                this.dispatch_and_execute(app, UiEvent::GlobalSettings { payload: res.text });
                true
            }),
        );
    }

    fn fetch_session_diff_and_worktree(&mut self, g: u64, sid: &str, include_diff: bool) {
        if sid.is_empty() {
            return;
        }
        let scope = FenceScope::Session {
            session_uid: sid.to_owned(),
        };
        if include_diff {
            let sid_d = sid.to_owned();
            self.get(
                g,
                scope.clone(),
                &format!("{}/diff", session_path(&sid_d)),
                false,
                Box::new(move |_, app, res| {
                    res.ok
                        && serde_json::from_str::<GitDiffView>(&res.text)
                            .map(|d| app.set_session_diff(&sid_d, d))
                            .is_ok()
                }),
            );
        }
        self.seqs.worktree = self.seqs.worktree.saturating_add(1);
        let (seq, sid_w) = (self.seqs.worktree, sid.to_owned());
        self.get(
            g,
            scope,
            &format!("{}/worktree", session_path(&sid_w)),
            true,
            Box::new(move |this, app, res| {
                if seq != this.seqs.worktree {
                    return false;
                }
                app.set_worktree_info(
                    &sid_w,
                    res.ok
                        .then(|| serde_json::from_str::<WorktreeInfo>(&res.text).ok())
                        .flatten(),
                );
                true
            }),
        );
    }

    fn fail_connection(&mut self, app: &mut VfWebApp, status: ConnectionStatus) {
        if matches!(app.state.connection, ConnectionStatus::Connected)
            || app.plugin_offline_since_ms.is_none()
        {
            app.plugin_offline_since_ms = Some(wall_now_ms());
        }
        app.snap_surface_motion();
        app.fail_turn_detail_request();
        app.discard_pending_tree_write();
        app.close_tree();
        app.state.fence_stream(status);
    }

    fn require_sign_in(&mut self, app: &mut VfWebApp, g: u64) {
        if g != self.address_generation {
            return;
        }
        self.close_all_streams();
        app.clear_peek_stream();
        self.address_loading = false;
        self.address_generation = self.address_generation.saturating_add(1);
        app.clear_global_settings();
        self.fail_connection(app, ConnectionStatus::AuthRequired);
    }

    fn show_connection_error(&mut self, app: &mut VfWebApp, g: u64, status: u16, message: String) {
        if g != self.address_generation {
            return;
        }
        if status == 401 {
            self.require_sign_in(app, g);
            return;
        }
        self.close_all_streams();
        app.clear_peek_stream();
        self.address_loading = false;
        if matches!(status, 403 | 404 | 410) {
            let is_team = matches!(self.connection_target, Some(ConnectionTarget::Team { .. }));
            self.fail_connection(
                app,
                ConnectionStatus::Unavailable {
                    target: if is_team {
                        UnavailableTarget::Team
                    } else {
                        UnavailableTarget::Session
                    },
                },
            );
            app.sessions.stale = true;
        } else {
            self.fail_connection(app, ConnectionStatus::Error { message });
        }
    }

    fn dispatch_and_execute(&mut self, app: &mut VfWebApp, event: UiEvent) {
        let f = app.dispatch_ui_event(event);
        if !f.is_empty() {
            self.execute_intents(app, f);
        }
    }
    pub fn execute_intents(&mut self, app: &mut VfWebApp, intents: Vec<ClientIntent>) {
        let g = self.address_generation;
        for i in intents {
            self.execute_one(app, i, g);
        }
        self.sync_member_peek(app);
    }

    fn send_projected_command(
        &mut self,
        app: &mut VfWebApp,
        intent: &ClientIntent,
        g: u64,
        scope: FenceScope,
        reload: bool,
    ) {
        let Ok(proj) = intent.project(&mut app.state) else {
            return;
        };
        if proj.get("kind").and_then(Value::as_str) == Some("stale_host_view") {
            push_danger_toast(
                app,
                "This action needs a current view. Refresh and try again.",
            );
            return;
        }
        let Some(cmd) = proj.get("command") else {
            return;
        };
        let (ty, op, addr) = (
            cmd.get("type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            cmd.get("op")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            extract_cmd_addr(cmd),
        );
        self.post(
            g,
            scope,
            "/v1/commands",
            to_json_bytes(cmd),
            true,
            Box::new(move |this, app, res| {
                let d: Option<Value> = serde_json::from_str(&res.text).ok();
                if ty == "prompt" || ty == "steer" {
                    let ok = res.ok && command_accepted(d.as_ref());
                    let retry = !ok
                        && (d.is_none()
                            || res.status == 0
                            || res.status >= 500
                            || d.as_ref()
                                .and_then(|v| v.get("code"))
                                .and_then(Value::as_str)
                                .is_some_and(|c| c == "internal" || c.starts_with("http_5")));
                    app.handle_prompt_response(
                        &op,
                        ok,
                        retry,
                        command_failure(d.as_ref(), res.status).as_deref(),
                        d.as_ref()
                            .and_then(|v| v.get("run"))
                            .and_then(Value::as_i64),
                    );
                    this.flush_drafts(app, false);
                    return true;
                }
                let resp = parse_action_response(&res.text, d.as_ref(), res.status);
                let (stale, acc) = (
                    matches!(resp, ActionResponse::StaleView { .. }),
                    !matches!(resp, ActionResponse::Rejected { .. }),
                );
                app.handle_action_response(resp);
                if res.status != 401
                    && let Some((sid, bid)) = addr
                    && !this.address_loading
                    && active_session_uid(app) == sid
                    && active_branch_id(app) == bid
                    && (stale || (reload && acc))
                {
                    this.load_branch_snapshot(app, &sid, &bid, None, false);
                }
                true
            }),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn send_update_session(
        &self,
        g: u64,
        sid: String,
        rev: u64,
        title: Option<String>,
        archived: Option<bool>,
        cwd: Option<String>,
        force: bool,
    ) {
        let mut body = json!({ "expected_meta_rev": rev });
        if let Some(o) = body.as_object_mut() {
            if let Some(t) = title {
                o.insert("title".to_owned(), Value::String(t));
            }
            if let Some(a) = archived {
                o.insert("archived".to_owned(), Value::Bool(a));
            }
            if let Some(c) = cwd {
                o.insert("cwd".to_owned(), Value::String(c));
            }
            if force {
                o.insert("force".to_owned(), Value::Bool(true));
            }
        }
        self.request_http(
            g,
            FenceScope::Generation,
            false,
            true,
            "PATCH",
            &session_path(&sid),
            to_json_bytes(&body),
            None,
            Some(Box::new(move |this, app, res| {
                if !res.ok {
                    return false;
                }
                this.dispatch_and_execute(
                    app,
                    if archived.is_none() {
                        UiEvent::SessionsStale
                    } else {
                        UiEvent::SessionArchiveStale
                    },
                );
                true
            })),
            Box::new(move |this, app, res| {
                if res.ok
                    && let Ok(summary) = serde_json::from_str::<SessionSummary>(&res.text)
                    && summary.uid == sid
                {
                    this.dispatch_and_execute(
                        app,
                        UiEvent::SessionUpdated {
                            summary,
                            archive_requested: archived == Some(true),
                        },
                    );
                } else {
                    let code = serde_json::from_str::<Value>(&res.text)
                        .ok()
                        .and_then(|v| v.get("code").and_then(Value::as_str).map(ToOwned::to_owned));
                    this.dispatch_and_execute(
                        app,
                        UiEvent::SessionUpdateFailed {
                            session_uid: sid,
                            code,
                            message: extract_error_message(&res.text, res.status),
                        },
                    );
                }
                true
            }),
        );
    }

    fn open_new_session(
        &mut self,
        g: u64,
        cwd: String,
        worktree: bool,
        compose: Option<(String, bool)>,
        team_lp: bool,
        plugin_op: Option<String>,
    ) {
        let is_compose = compose.is_some();
        if is_compose {
            if self.composing_new_session {
                return;
            }
            self.composing_new_session = true;
        }
        let body = if worktree {
            json!({ "cwd": cwd, "worktree": true })
        } else {
            json!({ "cwd": cwd })
        };
        let on_stale = is_compose.then(|| {
            Box::new(|this: &mut LiveTransport, _: &mut VfWebApp, _| {
                this.composing_new_session = false;
                false
            }) as HttpSettle
        });
        self.request_http(
            g,
            FenceScope::Generation,
            false,
            true,
            "POST",
            "/v1/sessions",
            to_json_bytes(&body),
            None,
            on_stale,
            Box::new(move |this, app, res| {
                if is_compose {
                    this.composing_new_session = false;
                }
                let d: Option<Value> = serde_json::from_str(&res.text).ok();
                let opened = res
                    .ok
                    .then(|| {
                        d.as_ref()
                            .and_then(|v| v.get("session"))
                            .and_then(Value::as_str)
                    })
                    .flatten();
                let branch = d
                    .as_ref()
                    .and_then(|v| v.get("branch"))
                    .and_then(Value::as_str)
                    .unwrap_or("main");
                if let Some(op) = plugin_op {
                    if let Some(sid) = opened {
                        this.load_branch_snapshot(app, sid, branch, None, false);
                        this.dispatch_and_execute(
                            app,
                            UiEvent::PluginRunOpened {
                                op,
                                session_uid: Some(sid.to_owned()),
                                message: None,
                            },
                        );
                    } else {
                        this.dispatch_and_execute(
                            app,
                            UiEvent::PluginRunOpened {
                                op,
                                session_uid: None,
                                message: Some(extract_error_message(&res.text, res.status)),
                            },
                        );
                    }
                } else if let Some(sid) = opened {
                    this.load_branch_snapshot(app, sid, branch, compose, team_lp);
                } else {
                    this.dispatch_and_execute(
                        app,
                        UiEvent::SessionCreateFailed {
                            message: extract_error_message(&res.text, res.status),
                        },
                    );
                }
                true
            }),
        );
    }

    fn execute_one(&mut self, app: &mut VfWebApp, intent: ClientIntent, g: u64) {
        let (sid, bid) = (active_session_uid(app), active_branch_id(app));
        match intent {
            ClientIntent::Submit { .. } => {
                self.prune_pending_uploads(app);
                self.send_projected_command(app, &intent, g, FenceScope::Generation, false);
            }
            ClientIntent::AnswerUser { .. } => {
                self.send_projected_command(app, &intent, g, FenceScope::Generation, false)
            }
            ClientIntent::SelectModel {
                ref session_uid,
                ref branch_id,
                ..
            }
            | ClientIntent::SetContextConfig {
                ref session_uid,
                ref branch_id,
                ..
            }
            | ClientIntent::Compact {
                ref session_uid,
                ref branch_id,
                ..
            } => self.send_projected_command(
                app,
                &intent,
                g,
                FenceScope::Branch {
                    session_uid: session_uid.clone(),
                    branch_id: branch_id.clone(),
                },
                true,
            ),
            ClientIntent::AdoptReceipt { .. }
            | ClientIntent::RunToolHere { .. }
            | ClientIntent::MarkToolSkipped { .. }
            | ClientIntent::ResolveUnknownExec { .. }
            | ClientIntent::SandboxAllowOnce { .. }
            | ClientIntent::SandboxKeepDenied { .. }
            | ClientIntent::TogglePluginDisabled { .. }
            | ClientIntent::RetryPlugin { .. }
            | ClientIntent::TrustPlugin { .. }
            | ClientIntent::CancelPluginTrust { .. }
            | ClientIntent::ReloadPlugin { .. } => self.send_projected_command(
                app,
                &intent,
                g,
                FenceScope::Branch {
                    session_uid: sid,
                    branch_id: bid,
                },
                false,
            ),
            ClientIntent::CreateTeam { .. } => {
                if let Ok(p) = intent.project(&mut app.state)
                    && let Some(cmd) = p.get("command")
                {
                    let (op, s) = (
                        cmd.get("op")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned(),
                        cmd.get("session_uid")
                            .and_then(Value::as_str)
                            .unwrap_or(&sid)
                            .to_owned(),
                    );
                    self.post(
                        g,
                        FenceScope::Session { session_uid: s },
                        "/v1/commands",
                        to_json_bytes(cmd),
                        true,
                        Box::new(move |this, app, res| {
                            if res.ok
                                && let Some(tid) = serde_json::from_str::<Value>(&res.text)
                                    .ok()
                                    .and_then(|v| v.get("team").and_then(Value::as_i64))
                            {
                                this.load_team_snapshot(app, tid, false);
                            } else {
                                app.fail_team_create(
                                    &op,
                                    &extract_error_message(&res.text, res.status),
                                );
                            }
                            true
                        }),
                    );
                }
            }
            ClientIntent::TeamPost { team_id, .. }
            | ClientIntent::StopTeamMembers { team_id, .. }
            | ClientIntent::SetTeamExternalInbox { team_id, .. } => {
                let is_post = matches!(intent, ClientIntent::TeamPost { .. });
                if let Ok(p) = intent.project(&mut app.state)
                    && let Some(cmd) = p.get("command")
                {
                    let op = cmd
                        .get("op")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    self.post(
                        g,
                        FenceScope::Team {
                            team_id,
                            lead_uid: sid,
                        },
                        "/v1/commands",
                        to_json_bytes(cmd),
                        true,
                        Box::new(move |this, app, res| {
                            let d: Option<Value> = serde_json::from_str(&res.text).ok();
                            let ok = res.ok && command_accepted(d.as_ref());
                            if ok {
                                this.load_team_snapshot(app, team_id, true);
                            }
                            if is_post {
                                app.settle_team_post(
                                    team_id,
                                    &op,
                                    ok.then(|| {
                                        d.as_ref()
                                            .and_then(|v| v.get("message"))
                                            .and_then(Value::as_i64)
                                    })
                                    .flatten(),
                                    (!ok).then(|| extract_error_message(&res.text, res.status)),
                                );
                            } else if !ok {
                                app.team_error(&extract_error_message(&res.text, res.status));
                            }
                            true
                        }),
                    );
                }
            }
            ClientIntent::ResolveApproval { approval, decision } => self.post(
                g,
                FenceScope::Generation,
                "/v1/commands",
                to_json_bytes(&KernelCommand::Resolve {
                    approval: approval.clone(),
                    decision,
                }),
                true,
                Box::new(move |this, app, res| {
                    let d: Option<Value> = serde_json::from_str(&res.text).ok();
                    let ok = res.ok && command_accepted(d.as_ref());
                    this.dispatch_and_execute(
                        app,
                        UiEvent::ApprovalResolved {
                            approval,
                            decision,
                            ok,
                            message: (!ok)
                                .then(|| command_failure(d.as_ref(), res.status))
                                .flatten(),
                        },
                    );
                    true
                }),
            ),
            ClientIntent::StopRun {
                session_uid,
                branch_id,
                ..
            } => self.post(
                g,
                FenceScope::Generation,
                "/v1/commands",
                to_json_bytes(&KernelCommand::Cancel {
                    addr: SessionAddr {
                        session: session_uid,
                        branch: branch_id,
                    },
                }),
                true,
                Box::new(|_, app, res| {
                    app.handle_action_response(parse_action_response(
                        &res.text,
                        serde_json::from_str(&res.text).ok().as_ref(),
                        res.status,
                    ));
                    true
                }),
            ),
            ClientIntent::ForkBranch {
                session_uid,
                branch_id,
                node_id,
                new_branch_name,
                op_id,
            } if !self.address_loading && sid == session_uid && bid == branch_id => {
                self.address_generation = self.address_generation.saturating_add(1);
                let body = to_json_bytes(&KernelCommand::Fork {
                    addr: SessionAddr {
                        session: session_uid.clone(),
                        branch: branch_id,
                    },
                    op: OpId(op_id),
                    at: node_id,
                    name: new_branch_name,
                });
                self.post(
                    self.address_generation,
                    FenceScope::Generation,
                    "/v1/commands",
                    body,
                    true,
                    Box::new(move |this, app, res| {
                        let d: Option<Value> = serde_json::from_str(&res.text).ok();
                        if res.ok
                            && command_accepted(d.as_ref())
                            && let Some(b) = d
                                .as_ref()
                                .and_then(|v| v.get("branch"))
                                .and_then(Value::as_str)
                        {
                            this.load_branch_snapshot(app, &session_uid, b, None, false);
                        } else {
                            app.handle_action_response(parse_action_response(
                                &res.text,
                                d.as_ref(),
                                res.status,
                            ));
                        }
                        true
                    }),
                );
            }
            ClientIntent::FileRollback {
                session_uid,
                branch_id,
                plan_id,
                plan_fp,
                choices,
                op_id,
            } => self.post(
                g,
                FenceScope::Generation,
                "/v1/commands",
                to_json_bytes(&KernelCommand::FileRollback {
                    addr: SessionAddr {
                        session: session_uid,
                        branch: branch_id,
                    },
                    op: OpId(op_id.clone()),
                    plan_id,
                    plan_fp,
                    choices,
                }),
                true,
                Box::new(move |_, app, res| {
                    let ok =
                        res.ok && command_accepted(serde_json::from_str(&res.text).ok().as_ref());
                    app.handle_rollback_apply_response(
                        &op_id,
                        ok,
                        if res.text.is_empty() {
                            "{\"code\":\"transport\",\"message\":\"Request failed\"}"
                        } else {
                            &res.text
                        },
                    );
                    true
                }),
            ),
            ClientIntent::KeepBtw {
                req,
                session_uid,
                branch_id,
                op_id,
                anchor_head,
                name,
                question,
                answer,
            } => self.post(
                g,
                FenceScope::Generation,
                "/v1/commands",
                to_json_bytes(&KernelCommand::KeepBtw {
                    addr: SessionAddr {
                        session: session_uid.clone(),
                        branch: branch_id,
                    },
                    op: OpId(op_id),
                    anchor_head,
                    name: (!name.is_empty()).then(|| name.clone()),
                    question: question.clone(),
                    answer,
                }),
                true,
                Box::new(move |this, app, res| {
                    let d: Option<Value> = serde_json::from_str(&res.text).ok();
                    let br = d
                        .as_ref()
                        .and_then(|v| v.get("branch"))
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned);
                    let ok = res.ok && command_accepted(d.as_ref()) && br.is_some();
                    this.dispatch_and_execute(
                        app,
                        UiEvent::BtwKept {
                            req,
                            session_uid,
                            ok,
                            branch: ok.then_some(br).flatten(),
                            node: ok
                                .then(|| {
                                    d.as_ref()
                                        .and_then(|v| v.get("node"))
                                        .and_then(Value::as_i64)
                                })
                                .flatten(),
                            name,
                            anchor_head,
                            question,
                            message: (!ok)
                                .then(|| command_failure(d.as_ref(), res.status))
                                .flatten(),
                        },
                    );
                    true
                }),
            ),
            ClientIntent::SessionTree { request } => self.send_tree_request(g, request),
            ClientIntent::StopJobs {
                session_uid,
                job_id,
            } => {
                let path = match &job_id {
                    Some(id) => format!(
                        "{}/jobs/{}/stop",
                        session_path(&session_uid),
                        url_encode(id)
                    ),
                    None => format!("{}/jobs/stop", session_path(&session_uid)),
                };
                self.post(
                    g,
                    FenceScope::Generation,
                    &path,
                    to_json_bytes(&json!({})),
                    true,
                    Box::new(move |this, app, res| {
                        if active_session_uid(app) != session_uid {
                            if res.ok {
                                this.dispatch_and_execute(app, UiEvent::SessionsStale);
                            }
                            return res.ok;
                        }
                        #[derive(serde::Deserialize)]
                        struct W {
                            #[serde(default)]
                            jobs: Vec<JobView>,
                        }
                        let out = if !res.ok {
                            Err(extract_error_message(&res.text, res.status))
                        } else if job_id.is_some() {
                            serde_json::from_str::<JobView>(&res.text)
                                .map(|j| vec![j])
                                .map_err(|e| e.to_string())
                        } else {
                            serde_json::from_str::<W>(&res.text)
                                .map(|w| w.jobs)
                                .map_err(|e| e.to_string())
                        };
                        app.finish_stopping_jobs(job_id.as_deref(), out);
                        true
                    }),
                );
            }
            ClientIntent::RefreshJobs {
                session_uid,
                branch_id,
                revision,
            } => self.get(
                g,
                FenceScope::Session {
                    session_uid: session_uid.clone(),
                },
                &branch_path(&session_uid, &branch_id),
                true,
                Box::new(move |_, app, res| {
                    #[derive(serde::Deserialize)]
                    struct W {
                        #[serde(default)]
                        jobs: Vec<JobView>,
                    }
                    app.refresh_jobs(
                        revision,
                        res.ok
                            .then(|| serde_json::from_str::<W>(&res.text).ok().map(|s| s.jobs))
                            .flatten(),
                    );
                    true
                }),
            ),
            ClientIntent::AskBtw {
                req,
                session_uid,
                branch_id,
                question,
                head,
            } => self.spawn_btw_stream(req, &session_uid, &branch_id, &question, head),
            ClientIntent::CancelBtw { req } => {
                if let Some(h) = self.btw_streams.remove(&req) {
                    h.cancel();
                }
            }
            ClientIntent::CheckoutBranch {
                session_uid,
                branch_id,
            } => {
                self.flush_drafts(app, true);
                self.load_branch_snapshot(app, &session_uid, &branch_id, None, false);
            }
            ClientIntent::OpenTeam { team_id } => {
                self.flush_drafts(app, true);
                self.load_team_snapshot(app, team_id, false);
            }
            ClientIntent::ClearSessionAddress if g == self.address_generation => {
                self.flush_drafts(app, true);
                self.close_all_streams();
                app.clear_peek_stream();
                self.address_loading = false;
                self.address_generation = self.address_generation.saturating_add(1);
                self.connection_target = None;
            }
            ClientIntent::ReconnectStream if g == self.address_generation => {
                self.failed_images.clear();
                self.close_all_streams();
                match self.connection_target.clone() {
                    Some(ConnectionTarget::Team { team }) => {
                        self.load_team_snapshot(app, team, false)
                    }
                    Some(ConnectionTarget::Branch { session, branch }) => {
                        self.load_branch_snapshot(app, &session, &branch, None, false)
                    }
                    None => self.boot(app, None),
                }
            }
            ClientIntent::LoadSessions => self.fetch_session_list(g, false),
            ClientIntent::LoadArchivedSessions => self.fetch_session_list(g, true),
            ClientIntent::NewSession { cwd } => {
                self.open_new_session(g, cwd, false, None, false, None)
            }
            ClientIntent::NewWorktreeSession { cwd } => {
                self.open_new_session(g, cwd, true, None, false, None)
            }
            ClientIntent::NewTeamLaunchpad { cwd } => {
                self.open_new_session(g, cwd, false, None, true, None)
            }
            ClientIntent::ComposeNewSession { cwd, text, submit } => {
                self.open_new_session(g, cwd, false, Some((text, submit)), false, None)
            }
            ClientIntent::OpenPluginRunSession { op, cwd } => {
                self.open_new_session(g, cwd, false, None, false, Some(op))
            }
            ClientIntent::RunPluginTool {
                session_uid,
                branch_id,
                command,
            } => {
                let op = match &command {
                    vf_harness_proto::events::KernelCommand::Action { op, .. } => op.0.clone(),
                    _ => String::new(),
                };
                self.post(
                    g,
                    FenceScope::Branch {
                        session_uid: session_uid.clone(),
                        branch_id,
                    },
                    "/v1/commands",
                    to_json_bytes(&command),
                    true,
                    Box::new(move |this, app, res| {
                        let d: Option<Value> = serde_json::from_str(&res.text).ok();
                        let run_id = res
                            .ok
                            .then(|| {
                                d.as_ref()
                                    .and_then(|v| v.get("run"))
                                    .and_then(Value::as_i64)
                            })
                            .flatten();
                        let nsr = res.status == 409
                            && d.as_ref()
                                .and_then(|v| v.get("code"))
                                .and_then(Value::as_str)
                                .is_some_and(|c| {
                                    matches!(c, "session_archived" | "team_session" | "plan_mode")
                                });
                        this.dispatch_and_execute(
                            app,
                            UiEvent::PluginRunReply {
                                session_uid,
                                op,
                                run_id,
                                message: run_id
                                    .is_none()
                                    .then(|| extract_error_message(&res.text, res.status)),
                                new_session_required: nsr,
                            },
                        );
                        true
                    }),
                );
            }
            ClientIntent::UpdateSession {
                session_uid,
                expected_meta_rev,
                title,
                archived,
                cwd,
            } => self.send_update_session(
                g,
                session_uid,
                expected_meta_rev,
                title,
                archived,
                cwd,
                false,
            ),
            ClientIntent::RemoveWorktreeAndArchive {
                session_uid,
                expected_meta_rev,
            } => self.request_http(
                g,
                FenceScope::Generation,
                false,
                false,
                "DELETE",
                &format!("{}/worktree", session_path(&session_uid)),
                None,
                None,
                None,
                Box::new(move |this, app, res| {
                    if !res.ok && res.status != 404 {
                        app.handle_archive_check_error(
                            &session_uid,
                            &extract_error_message(&res.text, res.status),
                        );
                    } else {
                        this.send_update_session(
                            g,
                            session_uid,
                            expected_meta_rev,
                            None,
                            Some(true),
                            None,
                            false,
                        );
                    }
                    true
                }),
            ),
            ClientIntent::SetPermissionMode { session_uid, mode } => self.post(
                g,
                FenceScope::Session {
                    session_uid: session_uid.clone(),
                },
                &format!("{}/permissions", session_path(&session_uid)),
                to_json_bytes(&json!({ "mode": mode })),
                false,
                Box::new(move |this, app, res| {
                    if res.ok {
                        return false;
                    }
                    let code = serde_json::from_str::<Value>(&res.text)
                        .ok()
                        .and_then(|v| v.get("code").and_then(Value::as_str).map(ToOwned::to_owned));
                    this.dispatch_and_execute(
                        app,
                        UiEvent::SessionUpdateFailed {
                            session_uid: session_uid.clone(),
                            code,
                            message: extract_error_message(&res.text, res.status),
                        },
                    );
                    let b = active_branch_id(app);
                    this.load_branch_snapshot(app, &session_uid, &b, None, false);
                    true
                }),
            ),
            ClientIntent::RevokeSessionRule {
                session_uid,
                rule_id,
                label,
            } => self.send_session_rule(g, session_uid, rule_id, label, false),
            ClientIntent::RestoreSessionRule {
                session_uid,
                rule_id,
            } => self.send_session_rule(g, session_uid, rule_id, String::new(), true),
            ClientIntent::FetchFsDirs { seq, prefix } => self.get(
                g,
                FenceScope::Generation,
                &format!("/v1/fs/dirs?prefix={}&limit=20", url_encode(&prefix)),
                false,
                Box::new(move |this, app, res| {
                    this.dispatch_and_execute(
                        app,
                        UiEvent::FsDirsLoaded {
                            seq,
                            response: res
                                .ok
                                .then(|| serde_json::from_str::<FsDirsResponse>(&res.text).ok())
                                .flatten()
                                .unwrap_or_default(),
                        },
                    );
                    true
                }),
            ),
            ClientIntent::FetchWorkspaceFiles { session_uid, query } => self.get(
                g,
                FenceScope::Session {
                    session_uid: session_uid.clone(),
                },
                &format!(
                    "{}/files?q={}&limit=32",
                    session_path(&session_uid),
                    url_encode(&query)
                ),
                false,
                Box::new(move |this, app, res| {
                    #[derive(serde::Deserialize)]
                    struct R {
                        files: Vec<String>,
                    }
                    res.ok
                        && serde_json::from_str::<R>(&res.text)
                            .map(|p| {
                                this.dispatch_and_execute(
                                    app,
                                    UiEvent::WorkspaceFilesLoaded {
                                        session_uid,
                                        query,
                                        files: p.files,
                                    },
                                )
                            })
                            .is_ok()
                }),
            ),
            ClientIntent::FetchWorkspaceSkills { session_uid } => self.get(
                g,
                FenceScope::Session {
                    session_uid: session_uid.clone(),
                },
                &format!("{}/skills", session_path(&session_uid)),
                false,
                Box::new(move |this, app, res| {
                    #[derive(serde::Deserialize)]
                    struct R {
                        skills: Vec<SkillEntry>,
                    }
                    res.ok
                        && serde_json::from_str::<R>(&res.text)
                            .map(|p| {
                                this.dispatch_and_execute(
                                    app,
                                    UiEvent::WorkspaceSkillsLoaded {
                                        session_uid,
                                        skills: p.skills,
                                    },
                                )
                            })
                            .is_ok()
                }),
            ),
            ClientIntent::FetchExportSnapshot {
                session_uid,
                branch_id,
                title,
                copy,
                file_name,
            } => self.get(
                g,
                FenceScope::Generation,
                &branch_path(&session_uid, &branch_id),
                false,
                Box::new(move |this, app, res| {
                    if !res.ok {
                        return false;
                    }
                    this.dispatch_and_execute(
                        app,
                        UiEvent::ExportSnapshotLoaded {
                            snapshot: res.text,
                            title,
                            copy,
                            file_name,
                        },
                    );
                    true
                }),
            ),
            ClientIntent::ProbeContextCache {
                session_uid,
                branch_id,
                head_node_id,
                handoff,
            } => self.post(
                g,
                FenceScope::Branch {
                    session_uid: session_uid.clone(),
                    branch_id: branch_id.clone(),
                },
                &format!("{}/context/probe", branch_path(&session_uid, &branch_id)),
                to_json_bytes(&json!({ "head": head_node_id, "handoff": handoff })),
                false,
                Box::new(move |_, app, res| {
                    res.ok
                        && serde_json::from_str::<ContextProbeResult>(&res.text).is_ok_and(|p| {
                            app.handle_context_probe_response(&session_uid, &branch_id, p)
                        })
                }),
            ),
            ClientIntent::SearchMessages { seq, query } => self.get(
                g,
                FenceScope::Generation,
                &format!("/v1/search?q={}&limit=20", url_encode(&query)),
                true,
                Box::new(move |this, app, res| {
                    this.dispatch_and_execute(
                        app,
                        UiEvent::MessageSearchLoaded {
                            seq,
                            query,
                            response: res
                                .ok
                                .then(|| serde_json::from_str::<SearchResponse>(&res.text).ok())
                                .flatten(),
                            now_ms: wall_now_ms(),
                        },
                    );
                    true
                }),
            ),
            ClientIntent::FetchSessionDiff { session_uid } => {
                self.fetch_session_diff_and_worktree(g, &session_uid, true)
            }
            ClientIntent::FetchWorktreeInfo { session_uid } => {
                self.fetch_session_diff_and_worktree(g, &session_uid, false)
            }
            ClientIntent::ApplyWorktree {
                session_uid,
                dry_run,
            } => self.send_apply_patch(
                g,
                FenceScope::Session {
                    session_uid: session_uid.clone(),
                },
                "worktree",
                session_uid.clone(),
                dry_run,
                &format!("{}/worktree/apply", session_path(&session_uid)),
            ),
            ClientIntent::ApplyTeamMemberPatch {
                team_id,
                session_uid,
                dry_run,
            } => self.send_apply_patch(
                g,
                FenceScope::Team {
                    team_id,
                    lead_uid: sid,
                },
                "team",
                session_uid.clone(),
                dry_run,
                &format!("{}/apply-patch", member_path(team_id, &session_uid)),
            ),
            ClientIntent::RevertSessionDiff {
                session_uid,
                request,
            } => self.send_revert_diff(
                g,
                session_uid.clone(),
                false,
                &format!("{}/diff/revert-hunk", session_path(&session_uid)),
                to_json_bytes(&request),
            ),
            ClientIntent::UndoSessionDiffRevert {
                session_uid,
                undo_id,
            } => self.send_revert_diff(
                g,
                session_uid.clone(),
                true,
                &format!("{}/diff/undo-revert", session_path(&session_uid)),
                to_json_bytes(&json!({ "undo_id": undo_id })),
            ),
            ClientIntent::CheckArchiveWorktree { session_uid, .. } => self.get(
                g,
                FenceScope::Generation,
                &format!("{}/diff", session_path(&session_uid)),
                false,
                Box::new(move |this, app, res| {
                    if res.ok
                        && let Ok(d) = serde_json::from_str::<GitDiffView>(&res.text)
                    {
                        let mut f = Vec::new();
                        app.handle_archive_diff_check(&session_uid, d, &mut f);
                        if !f.is_empty() {
                            this.execute_intents(app, f);
                        }
                    } else {
                        app.handle_archive_check_error(
                            &session_uid,
                            &extract_error_message(&res.text, res.status),
                        );
                    }
                    true
                }),
            ),
            ClientIntent::CheckArchiveTeam {
                team_id,
                lead,
                meta_rev,
            } => self.get(
                g,
                FenceScope::Generation,
                &team_path(team_id),
                false,
                Box::new(move |this, app, res| {
                    if res.ok
                        && let Ok(s) =
                            serde_json::from_str::<vf_web::app::team::TeamSnapshot>(&res.text)
                        && s.team == team_id
                        && s.lead == lead
                    {
                        let f = app.request_archive_team(s, meta_rev);
                        if !f.is_empty() {
                            this.execute_intents(app, f);
                        }
                    } else {
                        app.team_error(&extract_error_message(&res.text, res.status));
                    }
                    true
                }),
            ),
            ClientIntent::ArchiveTeam {
                team_id,
                lead,
                meta_rev,
                archived,
                force,
                stop,
            } => {
                if stop.is_empty() {
                    self.send_update_session(g, lead, meta_rev, None, Some(archived), None, force);
                } else {
                    self.post(
                        g,
                        FenceScope::Generation,
                        "/v1/commands",
                        to_json_bytes(&KernelCommand::StopMembers {
                            team: team_id,
                            targets: stop,
                        }),
                        false,
                        Box::new(move |this, app, res| {
                            if !res.ok
                                || !command_accepted(serde_json::from_str(&res.text).ok().as_ref())
                            {
                                app.team_error(&extract_error_message(&res.text, res.status));
                            } else {
                                this.send_update_session(
                                    g,
                                    lead,
                                    meta_rev,
                                    None,
                                    Some(archived),
                                    None,
                                    force,
                                );
                            }
                            true
                        }),
                    );
                }
            }
            ClientIntent::RetireTeamMember {
                team_id,
                session_uid,
                apply_first,
            } => self.post(
                g,
                FenceScope::Team {
                    team_id,
                    lead_uid: sid,
                },
                &format!("{}/retire", member_path(team_id, &session_uid)),
                to_json_bytes(&json!({ "apply_first": apply_first })),
                true,
                Box::new(move |this, app, res| {
                    app.settle_team_retire(
                        team_id,
                        &session_uid,
                        (!res.ok).then(|| extract_error_message(&res.text, res.status)),
                    );
                    if res.ok {
                        this.load_team_snapshot(app, team_id, true);
                    }
                    true
                }),
            ),
            ClientIntent::LoadMemberPatch {
                team_id,
                session_uid,
            } => self.get(
                g,
                FenceScope::Team {
                    team_id,
                    lead_uid: sid,
                },
                &format!("{}/patch", member_path(team_id, &session_uid)),
                true,
                Box::new(move |_, app, res| {
                    app.set_team_member_patch(team_id, &session_uid, res.ok, &res.text);
                    true
                }),
            ),
            ClientIntent::LoadMemberPeek { session_uid } => {
                if let Some(tid) = app.active_team_id() {
                    self.get(
                        g,
                        FenceScope::Team {
                            team_id: tid,
                            lead_uid: sid,
                        },
                        &format!("{}/diff", session_path(&session_uid)),
                        false,
                        Box::new(move |_, app, res| {
                            res.ok
                                && app.active_member_peek() == Some(session_uid.as_str())
                                && serde_json::from_str::<GitDiffView>(&res.text)
                                    .map(|d| app.set_member_peek_data(&session_uid, d))
                                    .is_ok()
                        }),
                    );
                }
            }
            ClientIntent::StartReview {
                session_uid,
                branch_id,
                focus,
            } => self.send_review(
                g,
                ReviewReply::Start,
                session_uid.clone(),
                branch_id.clone(),
                0,
                "POST",
                &format!("{}/review", branch_path(&session_uid, &branch_id)),
                to_json_bytes(&match focus {
                    Some(f) if !f.is_empty() => json!({ "focus": f }),
                    _ => json!({}),
                }),
            ),
            ClientIntent::CancelReview {
                session_uid,
                branch_id,
                review_id,
            } => self.send_review(
                g,
                ReviewReply::Cancel,
                session_uid.clone(),
                branch_id.clone(),
                0,
                "POST",
                &format!(
                    "{}/review/{}/cancel",
                    branch_path(&session_uid, &branch_id),
                    url_encode(&review_id)
                ),
                None,
            ),
            ClientIntent::SetReviewFinding {
                session_uid,
                branch_id,
                finding_id,
                status,
                seq,
            } => self.send_review(
                g,
                ReviewReply::Finding,
                session_uid.clone(),
                branch_id.clone(),
                seq,
                "PATCH",
                &format!(
                    "{}/review/findings/{}",
                    branch_path(&session_uid, &branch_id),
                    url_encode(&finding_id)
                ),
                to_json_bytes(&json!({ "status": status })),
            ),
            ClientIntent::FetchReview {
                session_uid,
                branch_id,
            } => self.send_review(
                g,
                ReviewReply::Fetch,
                session_uid.clone(),
                branch_id.clone(),
                0,
                "GET",
                &format!("{}/review", branch_path(&session_uid, &branch_id)),
                None,
            ),
            ClientIntent::RollbackPreflight {
                session_uid,
                branch_id,
                anchor,
                tip,
            } => self.send_rollback_preflight(
                g,
                session_uid.clone(),
                branch_id.clone(),
                &format!(
                    "{}/rollback/preflight?{}",
                    branch_path(&session_uid, &branch_id),
                    match anchor {
                        Some(a) => format!("anchor={a}&tip={tip}"),
                        None => format!("tip={tip}"),
                    }
                ),
            ),
            ClientIntent::RollbackUndoPreflight {
                session_uid,
                branch_id,
                record,
            } => self.send_rollback_preflight(
                g,
                session_uid.clone(),
                branch_id.clone(),
                &format!(
                    "{}/rollback/undo-preflight?record={record}",
                    branch_path(&session_uid, &branch_id)
                ),
            ),
            ClientIntent::RollbackDiff {
                session_uid,
                branch_id,
                plan_id,
                path: fp,
                from,
                to,
            } => {
                let (f, t) = (
                    serde_json::to_string(&from).unwrap_or_default(),
                    serde_json::to_string(&to).unwrap_or_default(),
                );
                self.get(
                    g,
                    FenceScope::Branch {
                        session_uid: session_uid.clone(),
                        branch_id: branch_id.clone(),
                    },
                    &format!(
                        "{}/rollback/diff?plan={}&path={}&from={}&to={}",
                        branch_path(&session_uid, &branch_id),
                        url_encode(&plan_id),
                        url_encode(&fp),
                        url_encode(f.trim_matches('"')),
                        url_encode(t.trim_matches('"'))
                    ),
                    false,
                    Box::new(move |_, app, res| {
                        app.handle_rollback_diff(
                            &fp,
                            from,
                            to,
                            if res.ok {
                                serde_json::from_str::<FileRollbackDiff>(&res.text)
                                    .map_err(|e| e.to_string())
                            } else {
                                Err(extract_error_message(&res.text, res.status))
                            },
                        );
                        true
                    }),
                );
            }
            ClientIntent::PluginViewState {
                session_uid,
                plugin_id,
                request,
            } => self.send_plugin(
                g,
                "view_state",
                plugin_id.clone(),
                request,
                "GET",
                &format!("{}/view-state", plugin_path(&session_uid, &plugin_id)),
                None,
            ),
            ClientIntent::PluginReceipts {
                session_uid,
                plugin_id,
                request,
                before_ms,
                before_node_id,
            } => self.send_plugin(
                g,
                "receipts",
                plugin_id.clone(),
                request,
                "GET",
                &format!(
                    "{}/receipts?before_ms={}&before_node_id={}&limit=64",
                    plugin_path(&session_uid, &plugin_id),
                    url_encode(&before_ms),
                    url_encode(&before_node_id)
                ),
                None,
            ),
            ClientIntent::PluginUiCall {
                session_uid,
                plugin_id,
                op_id,
                tool,
                args,
                confirmed,
            } => self.send_plugin(
                g,
                "ui_call",
                plugin_id.clone(),
                op_id.clone(),
                "POST",
                &format!("{}/ui-call", plugin_path(&session_uid, &plugin_id)),
                to_json_bytes(
                    &json!({ "tool": tool, "args": args, "op_id": op_id, "confirmed": confirmed }),
                ),
            ),
            ClientIntent::WarmModel { model } => self.post(
                g,
                FenceScope::Generation,
                &format!("/v1/models/{}/warm", url_encode(&model)),
                None,
                false,
                Box::new(move |this, _, _| {
                    this.fetch_model_catalog(g, None);
                    true
                }),
            ),
            ClientIntent::EvictModel { model } => self.fetch_model_catalog(g, Some(model)),
            ClientIntent::RefreshModels => self.fetch_model_catalog(g, None),
            ClientIntent::SetGlobalRoute { .. } => self.fetch_global_settings(g),
            ClientIntent::SetGlobalPluginEnabled { plugin_id, enabled } => self.send_global_plugin(
                g,
                "/v1/settings",
                to_json_bytes(&json!({ "plugin_id": plugin_id, "enabled": enabled })),
            ),
            ClientIntent::ReloadGlobalPlugin { plugin_id } => self.send_global_plugin(
                g,
                &format!("/v1/plugins/{}/reload", url_encode(&plugin_id)),
                None,
            ),
            ClientIntent::SignOut => {
                self.flush_drafts(app, true);
                self.request_http(
                    self.address_generation,
                    FenceScope::Generation,
                    true,
                    false,
                    "POST",
                    "/auth/logout?app=true",
                    None,
                    None,
                    None,
                    Box::new(|_, _, _| false),
                );
                self.bearer_token = None;
                self.pending_effects.push(HostEffect::ClearBearerToken {
                    base_url: self.base_url.clone(),
                });
                self.require_sign_in(app, g);
            }
            ClientIntent::SaveCollapsedGroups { groups } => {
                self.ui_state.mutate_and_save(|state| {
                    if state.collapsed_groups != groups {
                        state.collapsed_groups = groups;
                        true
                    } else {
                        false
                    }
                });
            }
            ClientIntent::SaveTreeSummary { enabled } => {
                self.ui_state.mutate_and_save(|state| {
                    if state.tree_summary != enabled {
                        state.tree_summary = enabled;
                        true
                    } else {
                        false
                    }
                });
            }
            ClientIntent::SetNotifyAway { enabled } => {
                self.ui_state.mutate_and_save(|state| {
                    if state.notify_when_away != enabled {
                        state.notify_when_away = enabled;
                        true
                    } else {
                        false
                    }
                });
                self.pending_effects
                    .push(HostEffect::SetNotifyAway { enabled });
            }
            ClientIntent::NotifyAway { title } => {
                self.pending_effects.push(HostEffect::NotifyAway { title });
            }
            ClientIntent::SetTheme { preference } => {
                let pref = match preference {
                    ThemePreference::System => "system",
                    ThemePreference::Light => "light",
                    ThemePreference::Dark => "dark",
                }
                .to_owned();
                let pref_save = pref.clone();
                self.ui_state.mutate_and_save(|state| {
                    if state.theme_preference.as_deref() != Some(pref_save.as_str()) {
                        state.theme_preference = Some(pref_save);
                        true
                    } else {
                        false
                    }
                });
                self.pending_effects
                    .push(HostEffect::SetTheme { preference: pref });
            }
            ClientIntent::SaveTeamActivity { team_id, open } => {
                let key = team_id.to_string();
                self.ui_state.mutate_and_save(|state| {
                    if state.team_activity_open.get(&key).copied() != Some(open) {
                        state.team_activity_open.insert(key, open);
                        true
                    } else {
                        false
                    }
                });
            }
            ClientIntent::RetryAttachment { id } => {
                if let Some(u) = self.pending_uploads.get(&id) {
                    app.composer.update_attachment_state(
                        &u.session_uid,
                        &u.branch_id,
                        &id,
                        AttachmentUploadState::Uploading { progress_pct: 0 },
                    );
                    self.enqueue_blob_upload(&id);
                }
            }
            ClientIntent::CopyText { text } => {
                self.pending_effects.push(HostEffect::CopyText { text });
            }
            ClientIntent::CopyImage { hash } => {
                if image_io::is_safe_blob_id(&hash)
                    && let Some(tx) = &self.job_tx
                {
                    let request = HttpRequest {
                        method: "GET".to_owned(),
                        url: format!("{}/blob/{}", self.base_url, url_encode(&hash)),
                        headers: self.auth_headers(&[]),
                        body: None,
                        timeout: Some(Duration::from_secs(30)),
                        max_bytes: Some(MAX_BLOB_BYTES),
                    };
                    let _ = tx.send(WorkerTask::CopyImageBlob {
                        generation: g,
                        request,
                    });
                } else {
                    push_danger_toast(app, "Invalid image blob identifier");
                }
            }
            ClientIntent::PickAttachments => {
                self.pending_effects.push(HostEffect::PickAttachments);
            }
            ClientIntent::DownloadBlob { hash, file_name } => {
                if image_io::is_safe_blob_id(&hash)
                    && let Some(tx) = &self.job_tx
                {
                    let fallback = if file_name.is_empty() {
                        hash.clone()
                    } else {
                        file_name
                    };
                    let request = HttpRequest {
                        method: "GET".to_owned(),
                        url: format!("{}/blob/{}", self.base_url, url_encode(&hash)),
                        headers: self.auth_headers(&[]),
                        body: None,
                        timeout: Some(Duration::from_secs(60)),
                        max_bytes: Some(MAX_BLOB_BYTES),
                    };
                    let _ = tx.send(WorkerTask::DownloadBlob {
                        generation: g,
                        file_name: fallback,
                        request,
                    });
                } else {
                    push_danger_toast(app, "Invalid download blob identifier");
                }
            }
            ClientIntent::DownloadText { file_name, text } => {
                self.pending_effects.push(HostEffect::SaveFile {
                    file_name,
                    bytes: text.into_bytes(),
                });
            }
            ClientIntent::OpenTarget {
                target_kind,
                target,
            } => {
                self.pending_effects.push(HostEffect::OpenTarget {
                    target_kind,
                    target,
                });
            }
            ClientIntent::NavigateUrl { url } => {
                let auth_required = matches!(app.state.connection, ConnectionStatus::AuthRequired);
                match classify_navigate_url(&url, auth_required) {
                    NavigateAction::SetSafeMode(enabled) => {
                        app.state.safe_mode = enabled;
                        app.host_menu_open = false;
                        app.command_palette_open = false;
                        app.close_tree();
                        if enabled
                            && matches!(
                                app.right_stage,
                                vf_web::inspector::RightStageMode::PluginPanel { .. }
                            )
                        {
                            app.right_stage = vf_web::inspector::RightStageMode::Closed;
                        }
                        self.reload_current_or_boot(app);
                    }
                    NavigateAction::PromptSignIn => {
                        self.pending_effects.push(HostEffect::PromptSignIn {
                            base_url: self.base_url.clone(),
                        });
                    }
                    NavigateAction::OpenRecoveryInBrowser => {
                        self.pending_effects.push(HostEffect::OpenTarget {
                            target_kind: "url".to_owned(),
                            target: format!("{}/recovery", self.base_url),
                        });
                    }
                    NavigateAction::OpenExternalUrl(ext) => {
                        self.pending_effects.push(HostEffect::OpenTarget {
                            target_kind: "url".to_owned(),
                            target: ext,
                        });
                    }
                    NavigateAction::Ignore => {}
                }
            }
            _ => {}
        }
    }

    fn send_tree_request(&self, g: u64, request: vf_web::bridge::tree::Request) {
        let (tgen, base) = (request.generation, session_path(&request.session));
        let (method, path, body) = match request.kind {
            TreeRequestKind::Load => (
                "GET",
                format!("{base}/tree?branch={}", url_encode(&request.branch)),
                None,
            ),
            TreeRequestKind::Preview { target, placement } => (
                "GET",
                format!(
                    "{base}/tree/preview?branch={}&target={target}&placement={}",
                    url_encode(&request.branch),
                    url_encode(
                        serde_json::to_string(&placement)
                            .unwrap_or_default()
                            .trim_matches('"')
                    )
                ),
                None,
            ),
            TreeRequestKind::Navigate { navigation, .. } => (
                "POST",
                format!(
                    "{base}/tree/navigate?branch={}",
                    url_encode(&request.branch)
                ),
                to_json_bytes(&navigation),
            ),
            TreeRequestKind::Label { target, label } => (
                "PUT",
                format!("{base}/nodes/{target}/label"),
                to_json_bytes(&json!({ "label": label })),
            ),
        };
        self.request_http(
            g,
            FenceScope::Branch {
                session_uid: request.session,
                branch_id: request.branch,
            },
            false,
            true,
            method,
            &path,
            body,
            None,
            Some(Box::new(move |_, app, _| app.discard_tree_request(tgen))),
            Box::new(move |this, app, res| {
                if res.status == 401 {
                    app.discard_tree_request(tgen);
                    return true;
                }
                if app.finish_tree_request(tgen, res.ok, &res.text) {
                    this.address_generation = this.address_generation.saturating_add(1);
                    let (ng, s, b, after) = (
                        this.address_generation,
                        active_session_uid(app),
                        active_branch_id(app),
                        app.state.last_seq,
                    );
                    this.connection_target = Some(ConnectionTarget::Branch {
                        session: s.clone(),
                        branch: b.clone(),
                    });
                    this.spawn_sse_slot(
                        StreamSlot::MainBranch,
                        ng,
                        format!("{}/events?after={after}", branch_path(&s, &b)),
                        after,
                        s.clone(),
                    );
                    this.fetch_session_diff_and_worktree(ng, &s, true);
                    this.dispatch_and_execute(app, UiEvent::SessionsStale);
                } else {
                    let f = app.take_frame_intents();
                    if !f.is_empty() {
                        this.execute_intents(app, f);
                    }
                }
                true
            }),
        );
    }

    fn send_global_plugin(&self, g: u64, path: &str, body: Option<Vec<u8>>) {
        self.post(
            g,
            FenceScope::Generation,
            path,
            body,
            false,
            Box::new(move |this, app, res| {
                if res.ok {
                    this.fetch_global_settings(g);
                } else {
                    push_danger_toast(app, &extract_error_message(&res.text, res.status));
                }
                true
            }),
        );
    }
    fn send_session_rule(
        &self,
        g: u64,
        sid: String,
        rule_id: String,
        label: String,
        restored: bool,
    ) {
        let path = format!(
            "{}/approvals/{}{}",
            session_path(&sid),
            url_encode(&rule_id),
            if restored { "/restore" } else { "" }
        );
        self.request_http(
            g,
            FenceScope::Session {
                session_uid: sid.clone(),
            },
            false,
            false,
            if restored { "POST" } else { "DELETE" },
            &path,
            None,
            None,
            None,
            Box::new(move |this, app, res| {
                #[derive(serde::Deserialize)]
                struct R {
                    session_rules: Vec<SessionRuleView>,
                }
                if res.ok
                    && let Ok(p) = serde_json::from_str::<R>(&res.text)
                {
                    this.dispatch_and_execute(
                        app,
                        UiEvent::SessionRulesUpdated {
                            session_uid: sid,
                            session_rules: p.session_rules,
                            revoked_id: (!restored).then_some(rule_id),
                            revoked_label: (!restored).then_some(label),
                            restored,
                        },
                    );
                } else {
                    this.dispatch_and_execute(
                        app,
                        UiEvent::SessionRuleOpFailed {
                            message: extract_error_message(&res.text, res.status),
                        },
                    );
                }
                true
            }),
        );
    }
    fn send_apply_patch(
        &self,
        g: u64,
        scope: FenceScope,
        kind: &'static str,
        target_id: String,
        dry_run: bool,
        path: &str,
    ) {
        self.post(
            g,
            scope,
            path,
            to_json_bytes(&json!({ "dry_run": dry_run })),
            !dry_run,
            Box::new(move |this, app, res| {
                let parsed =
                    serde_json::from_str::<ApplyPatchResult>(&res.text).unwrap_or_else(|_| {
                        ApplyPatchResult {
                            applied: false,
                            dry_run,
                            files: Vec::new(),
                            conflicts: Vec::new(),
                            message: extract_error_message(&res.text, res.status),
                        }
                    });
                let mut f = Vec::new();
                app.handle_apply_patch_result(kind, &target_id, res.ok, parsed, &mut f);
                if res.status != 401 && !f.is_empty() {
                    this.execute_intents(app, f);
                }
                true
            }),
        );
    }
    fn send_revert_diff(&self, g: u64, sid: String, undo: bool, path: &str, body: Option<Vec<u8>>) {
        self.post(
            g,
            FenceScope::Session {
                session_uid: sid.clone(),
            },
            path,
            body,
            true,
            Box::new(move |this, app, res| {
                let raw = if res.status == 401 {
                    "{\"message\":\"Sign in required.\"}".to_owned()
                } else if res.text.is_empty() {
                    format!("{{\"message\":\"HTTP {}\"}}", res.status)
                } else {
                    res.text
                };
                let mut f = Vec::new();
                if undo {
                    app.handle_undo_diff_revert_result(&sid, res.ok, res.status, &raw, &mut f);
                } else {
                    app.handle_revert_diff_result(&sid, res.ok, res.status, &raw, &mut f);
                }
                if res.status != 401 && !f.is_empty() {
                    this.execute_intents(app, f);
                }
                true
            }),
        );
    }
    #[allow(clippy::too_many_arguments)]
    fn send_review(
        &self,
        g: u64,
        kind: ReviewReply,
        sid: String,
        bid: String,
        seq: u64,
        method: &str,
        path: &str,
        body: Option<Vec<u8>>,
    ) {
        self.request_http(
            g,
            FenceScope::Branch {
                session_uid: sid.clone(),
                branch_id: bid.clone(),
            },
            false,
            true,
            method,
            path,
            body,
            None,
            None,
            Box::new(move |this, app, res| {
                let raw = if res.text.is_empty() {
                    format!(
                        "{{\"message\":\"{}\"}}",
                        if res.status > 0 {
                            format!("HTTP {}", res.status)
                        } else {
                            "Could not reach the server.".to_owned()
                        }
                    )
                } else {
                    res.text
                };
                let mut f = Vec::new();
                app.handle_review_reply(kind, &sid, &bid, res.ok, res.status, &raw, seq, &mut f);
                if res.status != 401 && !f.is_empty() {
                    this.execute_intents(app, f);
                }
                true
            }),
        );
    }
    fn send_rollback_preflight(&self, g: u64, sid: String, bid: String, path: &str) {
        self.get(
            g,
            FenceScope::Branch {
                session_uid: sid,
                branch_id: bid,
            },
            path,
            false,
            Box::new(|_, app, res| {
                if res.ok {
                    match serde_json::from_str::<FileRollbackPlan>(&res.text) {
                        Ok(p) => app.handle_rollback_plan(p),
                        Err(e) => app.handle_rollback_preflight_error(&e.to_string()),
                    }
                } else {
                    app.handle_rollback_preflight_error(&extract_error_message(
                        &res.text, res.status,
                    ));
                }
                true
            }),
        );
    }
    #[allow(clippy::too_many_arguments)]
    fn send_plugin(
        &self,
        g: u64,
        kind: &'static str,
        plugin_id: String,
        request: String,
        method: &str,
        path: &str,
        body: Option<Vec<u8>>,
    ) {
        self.request_http(
            g,
            FenceScope::Generation,
            false,
            true,
            method,
            path,
            body,
            None,
            None,
            Box::new(move |this, app, res| {
                if let Some(ev) = build_plugin_reply(kind, plugin_id, request, res.status, res.text)
                {
                    this.dispatch_and_execute(app, ev);
                }
                true
            }),
        );
    }
    fn spawn_btw_stream(
        &mut self,
        req: u64,
        sid: &str,
        bid: &str,
        question: &str,
        head: Option<i64>,
    ) {
        let cancel = CancelHandle::new();
        if let Some(prev) = self.btw_streams.insert(req, cancel.clone()) {
            prev.cancel();
        }
        let (url, headers, body, notify) = (
            format!("{}{}/btw", self.base_url, branch_path(sid, bid)),
            self.auth_headers(&[("Content-Type", "application/json")]),
            to_json_bytes(&json!({ "question": question, "head": head })),
            Arc::clone(&self.notify),
        );
        let _ = thread::Builder::new()
            .name("vf-btw-stream".to_owned())
            .spawn(move || {
                let (mut cursor, mut finished) = (String::new(), false);
                let mut on_ev = |_ty: &str, data: &str| {
                    if let Ok(frame) = serde_json::from_str::<BtwFrame>(data) {
                        if matches!(frame, BtwFrame::Done { .. } | BtwFrame::Error { .. }) {
                            finished = true;
                        }
                        (notify)(TransportEvent(TransportEventInner::BtwFrame { req, frame }));
                    }
                };
                let exit = stream_sse(
                    &url,
                    "POST",
                    &headers,
                    body.as_deref(),
                    &mut cursor,
                    &cancel,
                    &mut || {},
                    &mut || {},
                    &mut on_ev,
                );
                if !cancel.is_cancelled() && !finished {
                    let message = match exit {
                        Ok(SseStreamExit::HttpError { status, body }) => {
                            extract_error_message(&body, status)
                        }
                        Err(err) => err,
                        _ => String::new(),
                    };
                    (notify)(TransportEvent(TransportEventInner::BtwFailed {
                        req,
                        message,
                    }));
                }
            });
    }

    /// Handles one `TransportEvent` on the main UI thread. Returns `true` when the UI should redraw.
    pub fn handle_event(&mut self, app: &mut VfWebApp, event: TransportEvent) -> bool {
        let redraw = match event.0 {
            TransportEventInner::BtwFrame { req, frame } => {
                if matches!(frame, BtwFrame::Done { .. } | BtwFrame::Error { .. }) {
                    self.btw_streams.remove(&req);
                }
                self.dispatch_and_execute(app, UiEvent::BtwFrame { req, frame });
                true
            }
            TransportEventInner::BtwFailed { req, message } => {
                self.btw_streams.remove(&req);
                self.dispatch_and_execute(app, UiEvent::BtwFailed { req, message });
                true
            }
            TransportEventInner::SseOpened { g, slot, stream_id }
                if self.is_current_stream(g, slot, stream_id) =>
            {
                if matches!(slot, StreamSlot::MainBranch | StreamSlot::MainTeam) {
                    self.failed_images.clear();
                    set_connection_connected(app);
                }
                if slot == StreamSlot::MainBranch {
                    self.dispatch_and_execute(app, UiEvent::EventStreamOpened);
                }
                true
            }
            TransportEventInner::SseActivity { g, slot, stream_id }
                if self.is_current_stream(g, slot, stream_id) =>
            {
                matches!(slot, StreamSlot::MainBranch | StreamSlot::MainTeam)
                    && set_connection_connected(app)
            }
            TransportEventInner::SseReconnecting {
                g,
                slot,
                stream_id,
                retry_in_s,
            } if self.is_current_stream(g, slot, stream_id) => {
                if !matches!(slot, StreamSlot::MainBranch | StreamSlot::MainTeam) {
                    return false;
                }
                if matches!(app.state.connection, ConnectionStatus::Connected)
                    || app.plugin_offline_since_ms.is_none()
                {
                    app.plugin_offline_since_ms = Some(wall_now_ms());
                }
                app.snap_surface_motion();
                app.state.connection = ConnectionStatus::Reconnecting { retry_in_s };
                true
            }
            TransportEventInner::SseEvent {
                g,
                slot,
                stream_id,
                session_uid,
                data,
            } if self.is_current_stream(g, slot, stream_id) => match slot {
                StreamSlot::MainBranch | StreamSlot::TeamLead => {
                    let Ok(env) = serde_json::from_str::<Envelope>(&data) else {
                        return false;
                    };
                    if slot == StreamSlot::TeamLead
                        && app.team.as_ref().is_some_and(|t| {
                            env.addr.session != t.snapshot.lead || env.addr.branch != "main"
                        })
                    {
                        return false;
                    }
                    let flags = app.ingest_wire_event(env);
                    if slot == StreamSlot::MainBranch
                        && (flags & EVENT_REFRESH_DIFF) != 0
                        && !session_uid.is_empty()
                    {
                        self.fetch_session_diff_and_worktree(g, &session_uid, true);
                    }
                    (flags & EVENT_NEEDS_RENDER) != 0
                }
                StreamSlot::MainTeam => {
                    let Ok(ev) = serde_json::from_str::<vf_web::app::team::TeamEvent>(&data) else {
                        return false;
                    };
                    let flags = app.ingest_team_event(ev);
                    if (flags & TEAM_EVENT_NEEDS_SNAPSHOT) != 0
                        && let Some(tid) = app.active_team_id()
                    {
                        self.load_team_snapshot(app, tid, true);
                    }
                    if (flags & EVENT_NEEDS_RENDER) != 0
                        && let Some(puid) = app.active_member_peek().map(str::to_owned)
                        && self
                            .last_peek_refresh
                            .is_none_or(|t| t.elapsed() >= Duration::from_secs(1))
                    {
                        self.last_peek_refresh = Some(Instant::now());
                        self.execute_one(
                            app,
                            ClientIntent::LoadMemberPeek { session_uid: puid },
                            g,
                        );
                    }
                    (flags & EVENT_NEEDS_RENDER) != 0
                }
                StreamSlot::MemberPeek => serde_json::from_str::<Envelope>(&data)
                    .is_ok_and(|env| app.ingest_peek_event(&session_uid, env)),
            },
            TransportEventInner::SseClosed {
                g,
                slot,
                stream_id,
                exit,
            } if self.is_current_stream(g, slot, stream_id) => match exit {
                Ok(SseStreamExit::HttpError { status: 401, .. }) => {
                    self.require_sign_in(app, g);
                    true
                }
                Ok(SseStreamExit::HttpError { status, body })
                    if matches!(
                        slot,
                        StreamSlot::MainBranch | StreamSlot::MainTeam | StreamSlot::TeamLead
                    ) =>
                {
                    self.show_connection_error(
                        app,
                        g,
                        status,
                        extract_error_message(&body, status),
                    );
                    true
                }
                _ => false,
            },
            TransportEventInner::HttpDone {
                g,
                scope,
                bypass_fence,
                settle_on_401,
                on_stale,
                settle,
                response,
            } => {
                let out = match response {
                    Ok(r) => HttpOutcome {
                        ok: r.ok(),
                        status: r.status,
                        text: r.text(),
                    },
                    Err(e) => HttpOutcome {
                        ok: false,
                        status: 0,
                        text: e,
                    },
                };
                if !bypass_fence && !self.check_fence(app, g, &scope) {
                    return on_stale.is_some_and(|f| f(self, app, out));
                }
                let unauth = out.status == 401;
                let mut changed = (!unauth || settle_on_401) && settle(self, app, out);
                if unauth {
                    self.require_sign_in(app, g);
                    changed = true;
                }
                changed
            }
            TransportEventInner::BlobUploadProgress { id, progress_pct } => {
                let Some(u) = self.pending_uploads.get(&id) else {
                    return false;
                };
                if !app
                    .composer
                    .has_attachment(&u.session_uid, &u.branch_id, &id)
                {
                    self.pending_uploads.remove(&id);
                    return false;
                }
                app.composer.update_attachment_state(
                    &u.session_uid,
                    &u.branch_id,
                    &id,
                    AttachmentUploadState::Uploading { progress_pct },
                );
                true
            }
            TransportEventInner::BlobUploadDone {
                id,
                generation,
                response,
            } => {
                let Some((sid, bid)) = self
                    .pending_uploads
                    .get(&id)
                    .map(|u| (u.session_uid.clone(), u.branch_id.clone()))
                else {
                    return false;
                };
                if !app.composer.has_attachment(&sid, &bid, &id) {
                    self.pending_uploads.remove(&id);
                    return false;
                }
                match response {
                    Ok(resp) if resp.ok() => {
                        let hash = serde_json::from_str::<Value>(&resp.text())
                            .ok()
                            .and_then(|v| {
                                v.get("hash").and_then(Value::as_str).map(ToOwned::to_owned)
                            })
                            .unwrap_or_default();
                        if image_io::is_valid_blob_hash(&hash) {
                            self.pending_uploads.remove(&id);
                            app.composer.update_attachment_state(
                                &sid,
                                &bid,
                                &id,
                                AttachmentUploadState::Ready { recipe_hash: hash },
                            );
                        } else {
                            app.composer.update_attachment_state(
                                &sid,
                                &bid,
                                &id,
                                AttachmentUploadState::Failed {
                                    message: "Invalid blob upload response".to_owned(),
                                },
                            );
                        }
                    }
                    Ok(resp) => {
                        let msg = extract_error_message(&resp.text(), resp.status);
                        app.composer.update_attachment_state(
                            &sid,
                            &bid,
                            &id,
                            AttachmentUploadState::Failed { message: msg },
                        );
                        if resp.status == 401 {
                            self.require_sign_in(app, generation);
                        }
                    }
                    Err(err) => {
                        app.composer.update_attachment_state(
                            &sid,
                            &bid,
                            &id,
                            AttachmentUploadState::Failed { message: err },
                        );
                    }
                }
                true
            }
            TransportEventInner::ImageDecoded {
                hash,
                full,
                width,
                height,
                bgra,
            } => {
                self.in_flight_images.remove(&(hash.clone(), full));
                self.loaded_images.insert((hash.clone(), full));
                self.pending_effects.push(HostEffect::SetImageBgra {
                    hash,
                    width,
                    height,
                    bgra,
                });
                true
            }
            TransportEventInner::ImageFetchFailed {
                hash,
                full,
                generation,
                unauthorized,
            } => {
                self.in_flight_images.remove(&(hash.clone(), full));
                if unauthorized {
                    self.require_sign_in(app, generation);
                    true
                } else {
                    self.failed_images.insert(hash);
                    false
                }
            }
            TransportEventInner::CopyImageDone {
                generation,
                unauthorized,
                result,
            } => match result {
                Ok(png_bytes) => {
                    self.pending_effects
                        .push(HostEffect::CopyImagePng { png_bytes });
                    false
                }
                Err(msg) => {
                    push_danger_toast(app, &msg);
                    if unauthorized {
                        self.require_sign_in(app, generation);
                    }
                    true
                }
            },
            TransportEventInner::DownloadBlobDone {
                generation,
                unauthorized,
                file_name,
                result,
            } => match result {
                Ok(bytes) => {
                    self.pending_effects
                        .push(HostEffect::SaveFile { file_name, bytes });
                    false
                }
                Err(msg) => {
                    push_danger_toast(app, &msg);
                    if unauthorized {
                        self.require_sign_in(app, generation);
                    }
                    true
                }
            },
            _ => false,
        };
        self.sync_member_peek(app);
        redraw
    }
}

impl IntentSink for LiveTransport {
    fn execute(&mut self, app: &mut VfWebApp, intents: Vec<ClientIntent>) {
        self.execute_intents(app, intents);
    }
}
impl Drop for LiveTransport {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn set_connection_connected(app: &mut VfWebApp) -> bool {
    app.plugin_offline_since_ms = None;
    if matches!(app.state.connection, ConnectionStatus::Connected) {
        return false;
    }
    if matches!(app.state.connection, ConnectionStatus::Reconnecting { .. }) {
        app.snap_surface_motion();
    }
    app.state.connection = ConnectionStatus::Connected;
    true
}
fn to_json_bytes<T: Serialize + ?Sized>(val: &T) -> Option<Vec<u8>> {
    serde_json::to_string(val).ok().map(String::into_bytes)
}
fn active_session_uid(app: &VfWebApp) -> String {
    if let Some(t) = &app.team {
        return t.snapshot.lead.clone();
    }
    app.state
        .session
        .as_ref()
        .map_or_else(String::new, |s| s.uid.clone())
}
fn active_branch_id(app: &VfWebApp) -> String {
    if app.team.is_some() {
        return "main".to_owned();
    }
    app.state.active_branch_id().unwrap_or("main").to_owned()
}
fn push_danger_toast(app: &mut VfWebApp, msg: &str) {
    app.state.toast_action = None;
    app.state.toast = Some(ToastMessage {
        text: msg.to_owned(),
        tone: ToastTone::Danger,
    });
}
fn wall_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
fn extract_cmd_addr(cmd: &Value) -> Option<(String, String)> {
    let a = cmd.get("addr")?;
    Some((
        a.get("session")?.as_str()?.to_owned(),
        a.get("branch")
            .and_then(Value::as_str)
            .unwrap_or("main")
            .to_owned(),
    ))
}
fn command_accepted(d: Option<&Value>) -> bool {
    d.is_some_and(|v| {
        v.get("code").is_none() && v.get("status").and_then(Value::as_str) != Some("rejected")
    })
}
fn command_failure(d: Option<&Value>, status: u16) -> Option<String> {
    if let Some(v) = d {
        if let Some(m) = v.get("message").and_then(Value::as_str)
            && !m.is_empty()
        {
            return Some(m.to_owned());
        }
        if let Some(c) = v.get("code").and_then(Value::as_str) {
            return Some(format!("Request failed ({c})"));
        }
    }
    Some(if status > 0 {
        format!("HTTP {status}")
    } else {
        "Request failed".to_owned()
    })
}
fn build_plugin_reply(
    kind: &str,
    plugin_id: String,
    request: String,
    status: u16,
    payload: String,
) -> Option<UiEvent> {
    Some(UiEvent::PluginReply {
        kind: serde_json::from_str(&format!("\"{kind}\"")).ok()?,
        plugin_id,
        request,
        status,
        payload,
    })
}
fn parse_action_response(raw: &str, data: Option<&Value>, status: u16) -> ActionResponse {
    if let Ok(parsed) = serde_json::from_str::<ActionResponse>(raw) {
        return parsed;
    }
    if let Some(v) = data
        && let (Some(c), Some(m)) = (
            v.get("code").and_then(Value::as_str),
            v.get("message").and_then(Value::as_str),
        )
    {
        return ActionResponse::Rejected {
            code: c.to_owned(),
            message: m.to_owned(),
        };
    }
    ActionResponse::Rejected {
        code: if status > 0 {
            format!("http_{status}")
        } else {
            "transport".to_owned()
        },
        message: if status > 0 {
            format!("HTTP {status}")
        } else {
            "Request failed".to_owned()
        },
    }
}
fn extract_error_message(raw: &str, status: u16) -> String {
    if let Ok(v) = serde_json::from_str::<Value>(raw)
        && let Some(m) = v.get("message").and_then(Value::as_str)
        && !m.is_empty()
    {
        return m.to_owned();
    }
    if status == 0 && !raw.trim().is_empty() {
        return raw.trim().to_owned();
    }
    if status > 0 {
        format!("HTTP {status}")
    } else {
        "Request failed".to_owned()
    }
}
fn session_path(sid: &str) -> String {
    format!("/v1/sessions/{}", url_encode(sid))
}
fn branch_path(sid: &str, bid: &str) -> String {
    format!(
        "/v1/sessions/{}/branches/{}",
        url_encode(sid),
        url_encode(if bid.is_empty() { "main" } else { bid })
    )
}
fn team_path(tid: i64) -> String {
    format!("/v1/teams/{tid}")
}
fn member_path(tid: i64, sid: &str) -> String {
    format!("/v1/teams/{tid}/members/{}", url_encode(sid))
}
fn plugin_path(sid: &str, pid: &str) -> String {
    if sid.is_empty() {
        format!("/v1/plugins/{}", url_encode(pid))
    } else {
        format!("{}/plugins/{}", session_path(sid), url_encode(pid))
    }
}
fn url_encode(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::{Arc, Mutex, mpsc};
    use std::thread;
    use std::time::Duration;

    use serde_json::{Value, json};
    use vf_gpui::theme::ThemeMode;
    use vf_harness_proto::events::{ApprovalDecision, ApprovalId, Envelope, ServerEvent};
    use vf_harness_proto::tree::{Node, NodeKind, SessionAddr};
    use vf_web::app::VfWebApp;
    use vf_web::composer::AttachmentUploadState;
    use vf_web::state::{ClientIntent, ConnectionStatus, SubmitKind};

    use super::{FenceScope, HostEffect, LiveTransport, PendingUploadFile, TransportEvent};

    struct LoopbackHarness {
        seq: u64,
        next_node_id: i64,
        nodes: Vec<Node>,
        subscribers: Vec<TcpStream>,
        history: Vec<(u64, String)>,
        commands: Vec<Value>,
        sse_connects: usize,
        tree_previews: usize,
        last_event_ids: Vec<String>,
        drop_first_sse: bool,
        blobs: HashMap<String, (Vec<u8>, String)>,
        fail_next_blob_posts: usize,
        empty_hash_next_blob_posts: usize,
        blob_gets: usize,
        required_token: Option<String>,
        logout_auth_headers: Vec<Option<String>>,
        request_auth_headers: Vec<(String, Option<String>)>,
    }

    fn sse_chunk(payload: &str) -> String {
        format!("{:x}\r\n{payload}\r\n", payload.len())
    }

    fn parse_after_query(path: &str) -> u64 {
        path.split_once('?')
            .into_iter()
            .flat_map(|(_, q)| q.split('&'))
            .find_map(|pair| pair.strip_prefix("after="))
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0)
    }

    impl LoopbackHarness {
        fn new(drop_first_sse: bool) -> Self {
            Self {
                seq: 1,
                next_node_id: 10,
                nodes: Vec::new(),
                subscribers: Vec::new(),
                history: Vec::new(),
                commands: Vec::new(),
                sse_connects: 0,
                tree_previews: 0,
                last_event_ids: Vec::new(),
                drop_first_sse,
                blobs: HashMap::new(),
                fail_next_blob_posts: 0,
                empty_hash_next_blob_posts: 0,
                blob_gets: 0,
                required_token: None,
                logout_auth_headers: Vec::new(),
                request_auth_headers: Vec::new(),
            }
        }

        fn path_snapshot_json(&self, sid: &str, bid: &str) -> String {
            json!({
                "addr": { "session": sid, "branch": bid },
                "title": "Sync Test",
                "head": self.nodes.last().map(|n| n.id),
                "rev": 1,
                "last_seq": self.seq,
                "nodes": self.nodes,
                "run": null,
            })
            .to_string()
        }

        fn team_snapshot_json(&self) -> String {
            json!({ "team": 7, "lead": "sess-1", "last_seq": 1 }).to_string()
        }

        fn broadcast(&mut self, ev: ServerEvent) -> u64 {
            self.seq += 1;
            let seq = self.seq;
            let env = Envelope {
                addr: SessionAddr {
                    session: "sess-1".to_owned(),
                    branch: "main".to_owned(),
                },
                run: None,
                seq: Some(seq),
                ev,
            };
            let Ok(payload) = serde_json::to_string(&env) else {
                return seq;
            };
            let frame = format!("id: {seq}\ndata: {payload}\n\n");
            let chunk = sse_chunk(&frame);
            self.history.push((seq, chunk.clone()));
            self.subscribers
                .retain_mut(|s| s.write_all(chunk.as_bytes()).is_ok() && s.flush().is_ok());
            seq
        }
    }

    fn spawn_loopback_harness(drop_first_sse: bool) -> (String, Arc<Mutex<LoopbackHarness>>) {
        let Ok(listener) = TcpListener::bind("127.0.0.1:0") else {
            panic!("bind loopback")
        };
        let Ok(addr) = listener.local_addr() else {
            panic!("local addr")
        };
        let state = Arc::new(Mutex::new(LoopbackHarness::new(drop_first_sse)));
        let st_c = Arc::clone(&state);
        thread::spawn(move || {
            for incoming in listener.incoming() {
                let Ok(stream) = incoming else { break };
                let st = Arc::clone(&st_c);
                thread::spawn(move || handle_conn(stream, st));
            }
        });
        (format!("http://{addr}"), state)
    }

    fn handle_conn(stream: TcpStream, state: Arc<Mutex<LoopbackHarness>>) {
        let mut reader = BufReader::new(stream);
        let mut req_line = String::new();
        if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
            return;
        }
        let mut parts = req_line.split_whitespace();
        let (method, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
        let (mut content_len, mut last_event_id, mut content_type, mut auth_header) = (
            0usize,
            None::<String>,
            "application/octet-stream".to_owned(),
            None::<String>,
        );
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap_or(0) == 0 {
                break;
            }
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                break;
            }
            if let Some((k, v)) = trimmed.split_once(':') {
                if k.eq_ignore_ascii_case("content-length") {
                    content_len = v.trim().parse().unwrap_or(0);
                }
                if k.eq_ignore_ascii_case("last-event-id") {
                    last_event_id = Some(v.trim().to_owned());
                }
                if k.eq_ignore_ascii_case("content-type") {
                    content_type = v.trim().to_owned();
                }
                if k.eq_ignore_ascii_case("authorization") {
                    auth_header = Some(v.trim().to_owned());
                }
            }
        }
        let mut body = vec![0u8; content_len];
        if content_len > 0 && reader.read_exact(&mut body).is_err() {
            return;
        }
        let mut sock = reader.into_inner();
        if method == "POST" && path == "/auth/logout?app=true" {
            if let Ok(mut g) = state.lock() {
                g.logout_auth_headers.push(auth_header);
            }
            let _ = sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
            return;
        }
        if let Ok(mut g) = state.lock() {
            g.request_auth_headers
                .push((path.to_owned(), auth_header.clone()));
        }
        let unauthorized = state.lock().ok().is_some_and(|s| {
            s.required_token
                .as_deref()
                .is_some_and(|tok| auth_header.as_deref() != Some(format!("Bearer {tok}").as_str()))
        });
        if unauthorized {
            let _ = sock.write_all(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n");
            return;
        }
        let send_json = |s: &mut TcpStream, j: &str| {
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{j}",
                j.len()
            );
            let _ = s.write_all(resp.as_bytes());
        };

        if method == "GET" && path == "/v1/sessions/sess-1/branches/main" {
            let j = state
                .lock()
                .map(|s| s.path_snapshot_json("sess-1", "main"))
                .unwrap_or_default();
            send_json(&mut sock, &j);
            return;
        }
        if method == "GET" && path == "/v1/sessions/sess-2/branches/main" {
            let j = state
                .lock()
                .map(|s| s.path_snapshot_json("sess-2", "main"))
                .unwrap_or_default();
            send_json(&mut sock, &j);
            return;
        }
        if method == "GET" && path == "/v1/teams/7" {
            let j = state
                .lock()
                .map(|s| s.team_snapshot_json())
                .unwrap_or_default();
            send_json(&mut sock, &j);
            return;
        }
        if method == "GET" && path.starts_with("/v1/sessions/sess-1/tree?branch=") {
            let nodes = state.lock().map(|s| s.nodes.clone()).unwrap_or_default();
            let head = nodes.last().map(|n| n.id);
            let tree_nodes: Vec<vf_harness_proto::tree::TreeTurnNode> = nodes
                .iter()
                .map(|n| vf_harness_proto::tree::TreeTurnNode {
                    kind: n.kind,
                    turn_node_id: n.id,
                    tip_node_id: n.id,
                    parent_node_id: n.parent_id,
                    user_parent_node_id: None,
                    depth: 0,
                    branch_ids: vec!["main".to_owned()],
                    is_detached_tip: false,
                    on_active_path: true,
                    bookmark_label: None,
                    prompt_preview: n.body.clone(),
                    last_reply_node_id: None,
                    reply_preview: String::new(),
                    tool_names: Vec::new(),
                    changed_files: Vec::new(),
                    steps: 0,
                    tokens_out: 0,
                    duration_ms: 0,
                    has_compaction: false,
                    has_file_checkpoint: false,
                    created_ms: n.created_ms,
                    items: Vec::new(),
                })
                .collect();
            let view = vf_harness_proto::tree::SessionTreeView {
                session_uid: "sess-1".to_owned(),
                active_branch: "main".to_owned(),
                active_head_node_id: head,
                tree_rev: 1,
                branches: vec![vf_harness_proto::tree::Branch {
                    id: "main".to_owned(),
                    session_uid: "sess-1".to_owned(),
                    name: "main".to_owned(),
                    head_node_id: head,
                    rev: 1,
                    updated_ms: 1000,
                }],
                total_nodes: tree_nodes.len() as u64,
                nodes: tree_nodes,
                truncated: false,
            };
            let j = serde_json::to_string(&view).unwrap_or_default();
            send_json(&mut sock, &j);
            return;
        }
        if method == "GET" && path.starts_with("/v1/sessions/sess-1/tree/preview") {
            if let Ok(mut g) = state.lock() {
                g.tree_previews += 1;
            }
            let preview = vf_harness_proto::tree::TreeNavigatePreview {
                target_node_id: 10,
                effective_head_node_id: Some(10),
                lca_node_id: Some(10),
                leaves_turns: 0,
                leaves_has_reply: false,
                joins_other_line: false,
                restore_files: 0,
                conflicted_files: 0,
                other_line_modified_files: false,
                running_jobs: 0,
            };
            let j = serde_json::to_string(&preview).unwrap_or_default();
            send_json(&mut sock, &j);
            return;
        }
        if method == "POST" && path.starts_with("/v1/sessions/sess-1/tree/navigate") {
            let snap: Value = state
                .lock()
                .ok()
                .and_then(|s| serde_json::from_str(&s.path_snapshot_json("sess-1", "fork-1")).ok())
                .unwrap_or(Value::Null);
            let j = json!({ "branch_id": "fork-1", "head_node_id": 10, "abandoned_turns": 0, "snapshot": snap }).to_string();
            send_json(&mut sock, &j);
            return;
        }
        if method == "GET"
            && (path.starts_with("/v1/sessions/sess-1/branches/main/events")
                || path.starts_with("/v1/sessions/sess-2/branches/main/events")
                || path.starts_with("/v1/sessions/sess-1/branches/fork-1/events")
                || path.starts_with("/v1/teams/7/events"))
        {
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
            let is_session_stream = path.starts_with("/v1/sessions/");
            let after = parse_after_query(path).max(
                last_event_id
                    .as_deref()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(0),
            );
            if let Ok(mut g) = state.lock() {
                g.sse_connects += 1;
                if let Some(id) = last_event_id {
                    g.last_event_ids.push(id);
                }
                if g.drop_first_sse && g.sse_connects == 1 {
                    let mut buf = String::from(head);
                    buf.push_str(&sse_chunk("id: 5\n: ping\n\n"));
                    buf.push_str("0\r\n\r\n");
                    let _ = sock.write_all(buf.as_bytes());
                    let _ = sock.flush();
                    return;
                }
                let mut buf = String::from(head);
                buf.push_str(&sse_chunk(": connected\n\n"));
                if is_session_stream {
                    for (seq, chunk) in &g.history {
                        if *seq > after {
                            buf.push_str(chunk);
                        }
                    }
                }
                let pushed = if is_session_stream {
                    match sock.try_clone() {
                        Ok(clone) => {
                            g.subscribers.push(clone);
                            true
                        }
                        Err(_) => false,
                    }
                } else {
                    false
                };
                if sock.write_all(buf.as_bytes()).is_err() || sock.flush().is_err() {
                    if pushed {
                        g.subscribers.pop();
                    }
                    g.sse_connects = g.sse_connects.saturating_sub(1);
                }
            }
            return;
        }
        if method == "POST" && path == "/v1/commands" {
            let cmd: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let ty = cmd.get("type").and_then(Value::as_str).unwrap_or("");
            let reply = if let Ok(mut g) = state.lock() {
                g.commands.push(cmd.clone());
                if ty == "prompt" {
                    let nid = g.next_node_id;
                    g.next_node_id += 1;
                    let text = cmd
                        .get("content")
                        .and_then(Value::as_array)
                        .and_then(|a| a.first())
                        .and_then(|p| p.get("text"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let node = Node {
                        id: nid,
                        session_uid: "sess-1".to_owned(),
                        parent_id: g.nodes.last().map(|n| n.id),
                        gen_id: None,
                        kind: NodeKind::User,
                        call_node_id: None,
                        call_id: None,
                        body: text,
                        body_bytes: None,
                        body_truncated: false,
                        meta: None,
                        blobs: Vec::new(),
                        created_ms: 2000,
                    };
                    g.nodes.push(node.clone());
                    let seq = g.broadcast(ServerEvent::NodeCommitted {
                        session_uid: "sess-1".to_owned(),
                        branch_id: "main".to_owned(),
                        node,
                    });
                    json!({ "status": "accepted", "run": 1, "seq": seq }).to_string()
                } else {
                    json!({ "status": "accepted" }).to_string()
                }
            } else {
                json!({ "status": "rejected" }).to_string()
            };
            send_json(&mut sock, &reply);
            return;
        }
        if method == "POST" && path == "/blob" {
            let mut fail = false;
            let mut hash = String::new();
            if let Ok(mut g) = state.lock() {
                if g.fail_next_blob_posts > 0 {
                    g.fail_next_blob_posts -= 1;
                    fail = true;
                } else if g.empty_hash_next_blob_posts > 0 {
                    g.empty_hash_next_blob_posts -= 1;
                } else {
                    hash = format!("{:064x}", g.blobs.len() + 1);
                    g.blobs.insert(hash.clone(), (body, content_type));
                }
            }
            if fail {
                let err = r#"{"message":"transient blob error"}"#;
                let resp = format!(
                    "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{err}",
                    err.len()
                );
                let _ = sock.write_all(resp.as_bytes());
            } else {
                let j = json!({ "hash": hash }).to_string();
                send_json(&mut sock, &j);
            }
            return;
        }
        if method == "GET"
            && let Some(hash) = path.strip_prefix("/blob/")
        {
            let hash = hash.split('?').next().unwrap_or(hash);
            let found = state.lock().ok().and_then(|mut g| {
                g.blob_gets += 1;
                g.blobs.get(hash).cloned()
            });
            if let Some((bytes, mime)) = found {
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nContent-Length: {}\r\n\r\n",
                    bytes.len()
                );
                let _ = sock.write_all(head.as_bytes());
                let _ = sock.write_all(&bytes);
            } else {
                let err = r#"{"message":"not found"}"#;
                let resp = format!(
                    "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{err}",
                    err.len()
                );
                let _ = sock.write_all(resp.as_bytes());
            }
            return;
        }
        send_json(&mut sock, "{}");
    }

    fn pump_until<F>(
        rx: &mpsc::Receiver<TransportEvent>,
        transport: &mut LiveTransport,
        app: &mut VfWebApp,
        mut done: F,
    ) where
        F: FnMut(&VfWebApp, &LiveTransport) -> bool,
    {
        for _ in 0..96 {
            if done(app, transport) {
                return;
            }
            let Ok(ev) = rx.recv_timeout(Duration::from_secs(5)) else {
                panic!("timed out waiting for transport event")
            };
            transport.handle_event(app, ev);
        }
        assert!(
            done(app, transport),
            "condition not met after pumping events"
        );
    }

    #[test]
    fn dual_clients_sync_prompt_and_approval_bidirectional_over_http_sse() {
        let (base_url, harness) = spawn_loopback_harness(false);
        let ((tx_a, rx_a), (tx_b, rx_b)) = (mpsc::channel(), mpsc::channel());
        let mut client_a = LiveTransport::new(
            base_url.clone(),
            None,
            None,
            Arc::new(move |ev| {
                let _ = tx_a.send(ev);
            }),
        );
        let mut client_b = LiveTransport::new(
            base_url,
            None,
            None,
            Arc::new(move |ev| {
                let _ = tx_b.send(ev);
            }),
        );
        let (mut app_a, mut app_b) = (
            VfWebApp::new(ThemeMode::Light, false),
            VfWebApp::new(ThemeMode::Light, false),
        );

        client_a.open_branch(&mut app_a, "sess-1", "main");
        pump_until(&rx_a, &mut client_a, &mut app_a, |a, _| {
            matches!(a.state.connection, ConnectionStatus::Connected)
                && harness.lock().is_ok_and(|g| g.subscribers.len() >= 1)
        });
        client_b.open_branch(&mut app_b, "sess-1", "main");
        pump_until(&rx_b, &mut client_b, &mut app_b, |a, _| {
            matches!(a.state.connection, ConnectionStatus::Connected)
                && harness.lock().is_ok_and(|g| g.subscribers.len() >= 2)
        });

        client_a.execute_intents(
            &mut app_a,
            vec![ClientIntent::Submit {
                session_uid: "sess-1".to_owned(),
                branch_id: "main".to_owned(),
                submit: SubmitKind::Prompt,
                turn_key: "turn-a".to_owned(),
                head_node_id: None,
                text: "hello from A".to_owned(),
                attachment_blobs: Vec::new(),
                op_id: "op-a-1".to_owned(),
            }],
        );
        pump_until(&rx_a, &mut client_a, &mut app_a, |a, _| {
            a.state.last_seq >= 2 && a.state.nodes.contains_key(&10)
        });
        pump_until(&rx_b, &mut client_b, &mut app_b, |a, _| {
            a.state.last_seq >= 2 && a.state.nodes.contains_key(&10)
        });
        assert_eq!(app_a.state.last_seq, app_b.state.last_seq);

        client_b.execute_intents(
            &mut app_b,
            vec![
                ClientIntent::Submit {
                    session_uid: "sess-1".to_owned(),
                    branch_id: "main".to_owned(),
                    submit: SubmitKind::Prompt,
                    turn_key: "turn-b".to_owned(),
                    head_node_id: Some(10),
                    text: "reply from B".to_owned(),
                    attachment_blobs: Vec::new(),
                    op_id: "op-b-1".to_owned(),
                },
                ClientIntent::ResolveApproval {
                    approval: ApprovalId {
                        call_node_id: 10,
                        fingerprint: "fp-1".to_owned(),
                    },
                    decision: ApprovalDecision::Allow,
                },
                ClientIntent::TeamPost {
                    op_id: "op-team-1".to_owned(),
                    team_id: 7,
                    targets: vec!["lead".to_owned()],
                    body: "sync check".to_owned(),
                    reply_to: None,
                    needs_reply: false,
                    selected_ids: Vec::new(),
                },
            ],
        );
        pump_until(&rx_b, &mut client_b, &mut app_b, |a, _| {
            let n = harness.lock().map_or(0, |g| g.commands.len());
            a.state.last_seq >= 3 && a.state.nodes.contains_key(&11) && n >= 4
        });
        pump_until(&rx_a, &mut client_a, &mut app_a, |a, _| {
            a.state.last_seq >= 3 && a.state.nodes.contains_key(&11)
        });
        assert_eq!(app_a.state.last_seq, app_b.state.last_seq);
        assert!(harness.lock().is_ok_and(|g| {
            g.commands
                .iter()
                .any(|c| c.get("type").and_then(Value::as_str) == Some("resolve"))
        }));
        assert!(harness.lock().is_ok_and(|g| {
            g.commands
                .iter()
                .any(|c| c.get("type").and_then(Value::as_str) == Some("post"))
        }));

        let g = client_a.address_generation();
        assert!(client_a.check_fence(&app_a, g, &FenceScope::Generation));
        assert!(!client_a.check_fence(&app_a, g.saturating_sub(1), &FenceScope::Generation));
        assert!(client_a.check_fence(
            &app_a,
            g,
            &FenceScope::Branch {
                session_uid: "sess-1".to_owned(),
                branch_id: "main".to_owned()
            }
        ));
        assert!(!client_a.check_fence(
            &app_a,
            g,
            &FenceScope::Branch {
                session_uid: "sess-1".to_owned(),
                branch_id: "other".to_owned()
            }
        ));
        client_a.shutdown();
        client_b.shutdown();
    }

    #[test]
    fn open_team_keeps_team_state_after_lead_snapshot_loads() {
        let (base_url, _) = spawn_loopback_harness(false);
        let (tx, rx) = mpsc::channel();
        let mut client = LiveTransport::new(
            base_url,
            None,
            None,
            Arc::new(move |ev| {
                let _ = tx.send(ev);
            }),
        );
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        client.open_team(&mut app, 7);
        pump_until(&rx, &mut client, &mut app, |a, t| {
            !t.is_address_loading() && a.active_team_id() == Some(7)
        });
        assert!(app.team.is_some());
        assert_eq!(
            app.state.session.as_ref().map(|s| s.uid.as_str()),
            Some("sess-1")
        );
        client.shutdown();
    }

    #[test]
    fn sse_reconnects_with_last_event_id_after_eof() {
        let (base_url, harness) = spawn_loopback_harness(true);
        let (tx, rx) = mpsc::channel();
        let mut client = LiveTransport::new(
            base_url,
            None,
            None,
            Arc::new(move |ev| {
                let _ = tx.send(ev);
            }),
        );
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        client.open_branch(&mut app, "sess-1", "main");
        pump_until(&rx, &mut client, &mut app, |_, _| {
            harness
                .lock()
                .is_ok_and(|g| g.sse_connects >= 2 && g.last_event_ids.iter().any(|id| id == "5"))
        });
        client.shutdown();
    }

    #[test]
    fn session_tree_navigation_updates_generation_and_resubscribes_sse() {
        let (base_url, harness) = spawn_loopback_harness(false);
        if let Ok(mut g) = harness.lock() {
            g.nodes.push(Node {
                id: 10,
                session_uid: "sess-1".to_owned(),
                parent_id: None,
                gen_id: None,
                kind: NodeKind::User,
                call_node_id: None,
                call_id: None,
                body: "initial turn".to_owned(),
                body_bytes: None,
                body_truncated: false,
                meta: None,
                blobs: Vec::new(),
                created_ms: 1000,
            });
        }
        let (tx, rx) = mpsc::channel();
        let mut client = LiveTransport::new(
            base_url,
            None,
            None,
            Arc::new(move |ev| {
                let _ = tx.send(ev);
            }),
        );
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        client.open_branch(&mut app, "sess-1", "main");
        pump_until(&rx, &mut client, &mut app, |a, _| {
            matches!(a.state.connection, ConnectionStatus::Connected)
                && harness.lock().is_ok_and(|g| g.sse_connects >= 1)
        });
        let gen_before = client.address_generation();
        let connects_before = harness.lock().map_or(0, |g| g.sse_connects);

        let (_, open_intents) = app.route_key_down_with_repeat(
            true,
            false,
            false,
            true,
            "t".to_owned(),
            false,
            "sess-1",
            "main",
        );
        assert!(
            open_intents
                .iter()
                .any(|i| matches!(i, ClientIntent::SessionTree { .. }))
        );
        client.execute_intents(&mut app, open_intents);
        pump_until(&rx, &mut client, &mut app, |_, _| {
            harness.lock().is_ok_and(|g| g.tree_previews >= 1)
        });

        let (_, commit_intents) = app.route_key_down_with_repeat(
            false,
            false,
            false,
            false,
            "Enter".to_owned(),
            false,
            "sess-1",
            "main",
        );
        client.execute_intents(&mut app, commit_intents);
        pump_until(&rx, &mut client, &mut app, |a, t| {
            t.address_generation() > gen_before
                && a.state.active_branch_id() == Some("fork-1")
                && harness
                    .lock()
                    .is_ok_and(|g| g.sse_connects > connects_before)
        });
        client.shutdown();
    }

    #[cfg(unix)]
    #[test]
    fn real_harness_daemon_dual_clients_sync_over_http_sse() {
        use std::os::unix::fs::MetadataExt;
        use std::sync::atomic::{AtomicU64, Ordering};

        let Some(bin) = std::env::var_os("VESPERFORGE_HARNESS_BIN")
            .map(std::path::PathBuf::from)
            .filter(|p| p.is_file())
        else {
            return;
        };
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let data_dir = std::env::temp_dir().join(format!(
            "vf-real-daemon-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::create_dir_all(&data_dir);
        let cfg = crate::endpoint::EndpointConfig {
            connect: None,
            data_dir: Some(data_dir.clone()),
            token_env: crate::endpoint::DEFAULT_TOKEN_ENV.to_owned(),
        };
        assert!(bin.is_file());
        let Ok(resolved) = crate::endpoint::resolve_or_spawn_endpoint(&cfg) else {
            panic!("failed to spawn real harness daemon")
        };
        let Ok(Some(info)) = crate::endpoint::discover_active_serve(&data_dir) else {
            panic!("expected active serve.json")
        };
        assert_eq!(
            info.write_lock_protocol,
            crate::endpoint::WRITE_LOCK_PROTOCOL
        );
        if let Ok(meta) = std::fs::metadata(data_dir.join("locks").join("serve.json")) {
            assert_eq!(meta.mode() & 0o777, 0o600);
        }

        struct DaemonGuard {
            pid: u32,
            dir: std::path::PathBuf,
        }
        impl Drop for DaemonGuard {
            fn drop(&mut self) {
                if self.pid > 1 {
                    unsafe {
                        libc::kill(self.pid as libc::pid_t, libc::SIGTERM);
                    }
                }
                let _ = std::fs::remove_dir_all(&self.dir);
            }
        }
        let _guard = DaemonGuard {
            pid: info.pid,
            dir: data_dir,
        };

        let ((tx_a, rx_a), (tx_b, rx_b)) = (mpsc::channel(), mpsc::channel());
        let mut client_a = LiveTransport::new(
            resolved.base_url.clone(),
            resolved.bearer_token.clone(),
            None,
            Arc::new(move |ev| {
                let _ = tx_a.send(ev);
            }),
        );
        let mut client_b = LiveTransport::new(
            resolved.base_url,
            resolved.bearer_token,
            None,
            Arc::new(move |ev| {
                let _ = tx_b.send(ev);
            }),
        );
        let (mut app_a, mut app_b) = (
            VfWebApp::new(ThemeMode::Light, false),
            VfWebApp::new(ThemeMode::Light, false),
        );

        client_a.boot(&mut app_a, Some("/tmp"));
        pump_until(&rx_a, &mut client_a, &mut app_a, |a, _| {
            a.state.session.is_some() && matches!(a.state.connection, ConnectionStatus::Connected)
        });
        let sid = app_a
            .state
            .session
            .as_ref()
            .map(|s| s.uid.clone())
            .unwrap_or_default();
        assert!(!sid.is_empty());

        client_b.open_branch(&mut app_b, &sid, "main");
        pump_until(&rx_b, &mut client_b, &mut app_b, |a, _| {
            a.state.session.as_ref().is_some_and(|s| s.uid == sid)
                && matches!(a.state.connection, ConnectionStatus::Connected)
        });
        let seq_before = app_b.state.last_seq;

        client_a.execute_intents(
            &mut app_a,
            vec![ClientIntent::SetContextConfig {
                session_uid: sid.clone(),
                branch_id: "main".to_owned(),
                limits: vf_web::state::PathContextLimits::default(),
                op_id: "op-real-sync-1".to_owned(),
            }],
        );
        pump_until(&rx_b, &mut client_b, &mut app_b, |a, _| {
            a.state.last_seq > seq_before
        });
        pump_until(&rx_a, &mut client_a, &mut app_a, |a, _| {
            a.state.last_seq >= app_b.state.last_seq
        });
        assert_eq!(app_a.state.last_seq, app_b.state.last_seq);

        client_a.shutdown();
        client_b.shutdown();
    }

    #[test]
    fn blob_upload_fetch_and_image_decode_roundtrip() {
        let (base_url, harness) = spawn_loopback_harness(false);
        let (tx, rx) = mpsc::channel();
        let mut client = LiveTransport::new(
            base_url,
            None,
            None,
            Arc::new(move |ev| {
                let _ = tx.send(ev);
            }),
        );
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        client.open_branch(&mut app, "sess-1", "main");
        pump_until(&rx, &mut client, &mut app, |a, _| {
            matches!(a.state.connection, ConnectionStatus::Connected)
        });

        #[cfg(target_os = "macos")]
        let payload = {
            let bgra: Vec<u8> = vec![
                0, 0, 255, 255, 0, 255, 0, 255, 255, 0, 0, 255, 255, 255, 255, 255,
            ];
            crate::image_io::encode_bgra_as(2, 2, &bgra, "public.png")
                .unwrap_or_else(|e| panic!("encode test png: {e}"))
        };
        #[cfg(not(target_os = "macos"))]
        let payload = {
            let mut v = b"\x89PNG\r\n\x1a\n".to_vec();
            v.extend(std::iter::repeat_n(0x42u8, 40 * 1024));
            v
        };

        client.attach_files(
            &mut app,
            vec![PendingUploadFile {
                name: "screenshot.png".to_owned(),
                mime: "image/png".to_owned(),
                bytes: payload.clone(),
            }],
            true,
        );
        let _ = client.take_host_effects();

        pump_until(&rx, &mut client, &mut app, |a, _| {
            a.composer
                .draft_for("sess-1", "main")
                .attachments
                .first()
                .is_some_and(|att| matches!(att.state, AttachmentUploadState::Ready { .. }))
        });
        let hash = app
            .composer
            .draft_for("sess-1", "main")
            .attachments
            .first()
            .and_then(|att| match &att.state {
                AttachmentUploadState::Ready { recipe_hash } => Some(recipe_hash.clone()),
                _ => None,
            })
            .unwrap_or_default();
        assert_eq!(hash.len(), 64);

        client.execute_intents(
            &mut app,
            vec![ClientIntent::DownloadBlob {
                hash: hash.clone(),
                file_name: "saved.png".to_owned(),
            }],
        );
        let mut downloaded = None;
        for _ in 0..32 {
            for eff in client.take_host_effects() {
                if let HostEffect::SaveFile { file_name, bytes } = eff {
                    downloaded = Some((file_name, bytes));
                }
            }
            if downloaded.is_some() {
                break;
            }
            let Ok(ev) = rx.recv_timeout(Duration::from_secs(5)) else {
                panic!("timed out waiting for blob download");
            };
            client.handle_event(&mut app, ev);
        }
        assert_eq!(downloaded, Some(("saved.png".to_owned(), payload)));

        #[cfg(target_os = "macos")]
        {
            client.request_scene_images(&[(hash.clone(), false)]);
            pump_until(&rx, &mut client, &mut app, |_, t| {
                t.has_loaded_image(&hash, false)
            });
            let mut decoded_effect = None;
            for eff in client.take_host_effects() {
                if let HostEffect::SetImageBgra {
                    hash: h,
                    width,
                    height,
                    bgra,
                } = eff
                {
                    if h == hash {
                        decoded_effect = Some((width, height, bgra));
                    }
                }
            }
            let Some((w, h, bgra)) = decoded_effect else {
                panic!("expected SetImageBgra effect after GET /blob/{hash}");
            };
            assert_eq!((w, h), (2, 2));
            let gets_after_first = harness.lock().map_or(0, |g| g.blob_gets);
            client.request_scene_images(&[(hash.clone(), false)]);
            assert_eq!(harness.lock().map_or(0, |g| g.blob_gets), gets_after_first);

            if let Ok(mut renderer) = crate::renderer::MetalRenderer::new() {
                let up = renderer.set_image_bgra(&hash, w, h, &bgra);
                assert!(up.is_ok());
                assert!(renderer.has_image(&hash));
            } else if std::env::var_os("VF_REQUIRE_METAL").is_some() {
                panic!("VF_REQUIRE_METAL=1 set but MetalRenderer::new failed");
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = harness;
        }
        client.shutdown();
    }

    #[test]
    fn retry_attachment_recovers_after_failed_blob_upload() {
        let (base_url, harness) = spawn_loopback_harness(false);
        if let Ok(mut g) = harness.lock() {
            g.fail_next_blob_posts = 1;
        }
        let (tx, rx) = mpsc::channel();
        let mut client = LiveTransport::new(
            base_url,
            None,
            None,
            Arc::new(move |ev| {
                let _ = tx.send(ev);
            }),
        );
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        client.open_branch(&mut app, "sess-1", "main");
        pump_until(&rx, &mut client, &mut app, |a, _| {
            matches!(a.state.connection, ConnectionStatus::Connected)
        });

        client.attach_files(
            &mut app,
            vec![PendingUploadFile {
                name: "notes.txt".to_owned(),
                mime: "text/plain".to_owned(),
                bytes: b"retry payload".to_vec(),
            }],
            false,
        );
        pump_until(&rx, &mut client, &mut app, |a, _| {
            a.composer
                .draft_for("sess-1", "main")
                .attachments
                .first()
                .is_some_and(|att| matches!(att.state, AttachmentUploadState::Failed { .. }))
        });
        let att_id = app
            .composer
            .draft_for("sess-1", "main")
            .attachments
            .first()
            .map(|att| att.id.clone())
            .unwrap_or_default();
        assert!(!att_id.is_empty());

        client.execute_intents(&mut app, vec![ClientIntent::RetryAttachment { id: att_id }]);
        pump_until(&rx, &mut client, &mut app, |a, _| {
            a.composer
                .draft_for("sess-1", "main")
                .attachments
                .first()
                .is_some_and(|att| matches!(att.state, AttachmentUploadState::Ready { .. }))
        });
        client.shutdown();
    }

    #[test]
    fn blob_upload_tracks_origin_session_prunes_removed_and_rejects_empty_hash() {
        let (base_url, harness) = spawn_loopback_harness(false);
        if let Ok(mut g) = harness.lock() {
            g.empty_hash_next_blob_posts = 1;
        }
        let (tx, rx) = mpsc::channel();
        let mut client = LiveTransport::new(
            base_url,
            None,
            None,
            Arc::new(move |ev| {
                let _ = tx.send(ev);
            }),
        );
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        client.open_branch(&mut app, "sess-1", "main");
        pump_until(&rx, &mut client, &mut app, |a, _| {
            matches!(a.state.connection, ConnectionStatus::Connected)
        });

        // 1. HTTP 200 with empty hash must fail and stay retryable.
        client.attach_files(
            &mut app,
            vec![PendingUploadFile {
                name: "empty-hash.txt".to_owned(),
                mime: "text/plain".to_owned(),
                bytes: b"empty hash test".to_vec(),
            }],
            false,
        );
        pump_until(&rx, &mut client, &mut app, |a, _| {
            a.composer
                .draft_for("sess-1", "main")
                .attachments
                .first()
                .is_some_and(|att| matches!(att.state, AttachmentUploadState::Failed { .. }))
        });
        let att_id = app
            .composer
            .draft_for("sess-1", "main")
            .attachments
            .first()
            .map(|att| att.id.clone())
            .unwrap_or_default();
        assert!(client.pending_uploads.contains_key(&att_id));

        // 2. Switch to sess-2 while retrying sess-1 upload so sess-1 draft still settles cleanly.
        client.execute_intents(
            &mut app,
            vec![ClientIntent::RetryAttachment { id: att_id.clone() }],
        );
        client.open_branch(&mut app, "sess-2", "main");
        pump_until(&rx, &mut client, &mut app, |a, _| {
            a.state.session.as_ref().is_some_and(|s| s.uid == "sess-2")
                && a.composer
                    .draft_for("sess-1", "main")
                    .attachments
                    .first()
                    .is_some_and(|att| matches!(att.state, AttachmentUploadState::Ready { .. }))
        });
        assert!(
            app.composer
                .draft_for("sess-2", "main")
                .attachments
                .is_empty()
        );

        // 3. Removing a failed attachment from composer and flushing prunes pending_uploads.
        if let Ok(mut g) = harness.lock() {
            g.fail_next_blob_posts = 1;
        }
        client.attach_files(
            &mut app,
            vec![PendingUploadFile {
                name: "remove-me.txt".to_owned(),
                mime: "text/plain".to_owned(),
                bytes: b"drop me".to_vec(),
            }],
            false,
        );
        pump_until(&rx, &mut client, &mut app, |a, _| {
            a.composer
                .draft_for("sess-2", "main")
                .attachments
                .first()
                .is_some_and(|att| matches!(att.state, AttachmentUploadState::Failed { .. }))
        });
        let remove_id = app
            .composer
            .draft_for("sess-2", "main")
            .attachments
            .first()
            .map(|att| att.id.clone())
            .unwrap_or_default();
        assert!(client.pending_uploads.contains_key(&remove_id));
        app.composer.remove_attachment("sess-2", "main", &remove_id);
        client.flush_drafts(&mut app, false);
        assert!(!client.pending_uploads.contains_key(&remove_id));

        // 4. LRU eviction sync clears both thumbnail and full entries from loaded_images.
        let sample_hash = "ab".repeat(32);
        client.loaded_images.insert((sample_hash.clone(), false));
        client.loaded_images.insert((sample_hash.clone(), true));
        assert!(client.has_loaded_image(&sample_hash, true));
        client.evict_loaded_image(&sample_hash);
        assert!(!client.has_loaded_image(&sample_hash, false));
        assert!(!client.has_loaded_image(&sample_hash, true));

        client.shutdown();
    }

    #[test]
    fn classify_navigate_url_routes_safe_mode_recovery_and_external() {
        assert_eq!(
            super::classify_navigate_url("/?safe=1", false),
            super::NavigateAction::SetSafeMode(true)
        );
        assert_eq!(
            super::classify_navigate_url("/?foo=1&safe=1", false),
            super::NavigateAction::SetSafeMode(true)
        );
        assert_eq!(
            super::classify_navigate_url("/", false),
            super::NavigateAction::SetSafeMode(false)
        );
        assert_eq!(
            super::classify_navigate_url("/?foo=bar", false),
            super::NavigateAction::SetSafeMode(false)
        );
        assert_eq!(
            super::classify_navigate_url("/recovery", true),
            super::NavigateAction::PromptSignIn
        );
        assert_eq!(
            super::classify_navigate_url("/recovery", false),
            super::NavigateAction::OpenRecoveryInBrowser
        );
        assert_eq!(
            super::classify_navigate_url("https://example.com/docs", false),
            super::NavigateAction::OpenExternalUrl("https://example.com/docs".to_owned())
        );
        assert_eq!(
            super::classify_navigate_url("javascript:alert(1)", false),
            super::NavigateAction::Ignore
        );
        assert_eq!(
            super::classify_navigate_url("/?safe=1#top", false),
            super::NavigateAction::SetSafeMode(true)
        );
        assert_eq!(
            super::classify_navigate_url("/recovery#login", true),
            super::NavigateAction::PromptSignIn
        );
        assert_eq!(
            super::classify_navigate_url("/recovery#login", false),
            super::NavigateAction::OpenRecoveryInBrowser
        );
        assert_eq!(
            super::classify_navigate_url("   ", false),
            super::NavigateAction::Ignore
        );
    }

    #[test]
    fn sign_out_sends_bearer_logout_clears_keychain_and_drops_token() {
        let (base_url, harness) = spawn_loopback_harness(false);
        if let Ok(mut g) = harness.lock() {
            g.required_token = Some("secret-token".to_owned());
        }
        let (tx, rx) = mpsc::channel();
        let mut client = LiveTransport::new(
            base_url.clone(),
            Some("secret-token".to_owned()),
            None,
            Arc::new(move |ev| {
                let _ = tx.send(ev);
            }),
        );
        let mut app = VfWebApp::new(ThemeMode::Light, false);

        client.open_branch(&mut app, "sess-1", "main");
        pump_until(&rx, &mut client, &mut app, |a, _| {
            matches!(a.state.connection, ConnectionStatus::Connected)
        });

        client.execute_intents(&mut app, vec![ClientIntent::SignOut]);
        assert!(matches!(
            app.state.connection,
            ConnectionStatus::AuthRequired
        ));
        let effects = client.take_host_effects();
        assert!(effects.iter().any(|eff| matches!(
            eff,
            HostEffect::ClearBearerToken { base_url: url } if url == &base_url
        )));

        // Wait until the logout POST reaches the harness with the prior Bearer header.
        pump_until(&rx, &mut client, &mut app, |_, _| {
            harness
                .lock()
                .ok()
                .is_some_and(|g| !g.logout_auth_headers.is_empty())
        });
        let logout_headers = harness
            .lock()
            .map(|g| g.logout_auth_headers.clone())
            .unwrap_or_default();
        assert_eq!(logout_headers, vec![Some("Bearer secret-token".to_owned())]);

        // Subsequent requests after SignOut on a distinct session must not carry the old token.
        client.open_branch(&mut app, "sess-2", "main");
        pump_until(&rx, &mut client, &mut app, |a, _| {
            matches!(a.state.connection, ConnectionStatus::AuthRequired)
                && harness.lock().ok().is_some_and(|g| {
                    g.request_auth_headers
                        .iter()
                        .any(|(p, _)| p.starts_with("/v1/sessions/sess-2/"))
                })
        });
        let follow_headers: Vec<Option<String>> = harness
            .lock()
            .map(|g| {
                g.request_auth_headers
                    .iter()
                    .filter(|(p, _)| p.starts_with("/v1/sessions/sess-2/"))
                    .map(|(_, h)| h.clone())
                    .collect()
            })
            .unwrap_or_default();
        assert!(!follow_headers.is_empty());
        assert!(follow_headers.iter().all(Option::is_none));

        client.shutdown();
    }

    #[test]
    fn auth_401_then_set_bearer_token_recovers_to_200_and_clears_failed_images() {
        let (base_url, harness) = spawn_loopback_harness(false);
        if let Ok(mut g) = harness.lock() {
            g.required_token = Some("secret-token".to_owned());
        }
        let (tx, rx) = mpsc::channel();
        let mut client = LiveTransport::new(
            base_url.clone(),
            None,
            None,
            Arc::new(move |ev| {
                let _ = tx.send(ev);
            }),
        );
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        client.failed_images.insert("deadbeef".repeat(8));

        client.open_branch(&mut app, "sess-1", "main");
        pump_until(&rx, &mut client, &mut app, |a, _| {
            matches!(a.state.connection, ConnectionStatus::AuthRequired)
        });

        client.execute_intents(
            &mut app,
            vec![ClientIntent::NavigateUrl {
                url: "/recovery".to_owned(),
            }],
        );
        let effects = client.take_host_effects();
        assert!(effects.iter().any(|eff| matches!(
            eff,
            HostEffect::PromptSignIn { base_url: url } if url == &base_url
        )));

        client.set_bearer_token(&mut app, Some("secret-token".to_owned()));
        assert!(client.failed_images.is_empty());
        pump_until(&rx, &mut client, &mut app, |a, _| {
            matches!(a.state.connection, ConnectionStatus::Connected)
        });

        // Safe mode toggle updates app.state.safe_mode and reconnects cleanly.
        client.execute_intents(
            &mut app,
            vec![ClientIntent::NavigateUrl {
                url: "/?safe=1".to_owned(),
            }],
        );
        assert!(app.state.safe_mode);
        pump_until(&rx, &mut client, &mut app, |a, _| {
            matches!(a.state.connection, ConnectionStatus::Connected)
        });
        client.execute_intents(
            &mut app,
            vec![ClientIntent::NavigateUrl {
                url: "/".to_owned(),
            }],
        );
        assert!(!app.state.safe_mode);
        pump_until(&rx, &mut client, &mut app, |a, _| {
            matches!(a.state.connection, ConnectionStatus::Connected)
        });

        client.shutdown();
    }

    #[cfg(unix)]
    #[test]
    fn real_harness_daemon_auth_401_token_recovery_coexistence_and_persistence() {
        use std::os::unix::fs::MetadataExt;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::Duration;

        use crate::http_sse::HttpRequest;

        let Some(bin) = std::env::var_os("VESPERFORGE_HARNESS_BIN")
            .map(std::path::PathBuf::from)
            .filter(|p| p.is_file())
        else {
            return;
        };
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let root_dir = std::env::temp_dir().join(format!(
            "vf-real-auth-daemon-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let data_dir = root_dir.join("data");
        let ws_dir = root_dir.join("ws");
        let _ = std::fs::create_dir_all(&data_dir);
        let _ = std::fs::create_dir_all(&ws_dir);
        let ws_str = ws_dir.to_string_lossy().into_owned();
        let secret = "vf-test-bearer-token-m2";
        let info = match crate::endpoint::spawn_and_wait_service_daemon(
            &bin,
            &data_dir,
            Some("127.0.0.1:0"),
            &[("VF_HARNESS_TOKEN", secret)],
            Some(secret),
        ) {
            Ok(info) => info,
            Err(err) => panic!("failed to spawn authenticated real harness daemon: {err}"),
        };
        assert!(info.auth_required);
        assert_eq!(
            info.write_lock_protocol,
            crate::endpoint::WRITE_LOCK_PROTOCOL
        );
        if let Ok(meta) = std::fs::metadata(data_dir.join("locks").join("serve.json")) {
            assert_eq!(meta.mode() & 0o777, 0o600);
        }

        struct DaemonGuard {
            pid: u32,
            dir: std::path::PathBuf,
        }
        impl Drop for DaemonGuard {
            fn drop(&mut self) {
                if self.pid > 1 {
                    unsafe {
                        libc::kill(self.pid as libc::pid_t, libc::SIGTERM);
                    }
                }
                let _ = std::fs::remove_dir_all(&self.dir);
            }
        }
        let _guard = DaemonGuard {
            pid: info.pid,
            dir: root_dir,
        };

        let base_url = info.listen_url.clone();
        let (tx, rx) = mpsc::channel();
        let mut desktop = LiveTransport::new(
            base_url.clone(),
            None,
            None,
            Arc::new(move |ev| {
                let _ = tx.send(ev);
            }),
        );
        let mut app = VfWebApp::new(ThemeMode::Light, false);

        // Unauthenticated desktop boot receives 401 and transitions to AuthRequired.
        desktop.boot(&mut app, Some(&ws_str));
        pump_until(&rx, &mut desktop, &mut app, |a, _| {
            matches!(a.state.connection, ConnectionStatus::AuthRequired)
        });
        desktop.execute_intents(
            &mut app,
            vec![ClientIntent::NavigateUrl {
                url: "/recovery".to_owned(),
            }],
        );
        assert!(
            desktop
                .take_host_effects()
                .iter()
                .any(|eff| matches!(eff, HostEffect::PromptSignIn { .. }))
        );

        // Injecting the bearer token recovers to 200 Connected and preserves default_cwd.
        desktop.set_bearer_token(&mut app, Some(secret.to_owned()));
        assert_eq!(desktop.default_cwd.as_deref(), Some(ws_str.as_str()));
        pump_until(&rx, &mut desktop, &mut app, |a, _| {
            a.state.session.is_some() && matches!(a.state.connection, ConnectionStatus::Connected)
        });
        let sid = app
            .state
            .session
            .as_ref()
            .map(|s| s.uid.clone())
            .unwrap_or_default();
        assert!(!sid.is_empty());

        // Simulated Web HTTP client coexists on the same authenticated serve.json endpoint.
        let auth_hdr = ("Authorization".to_owned(), format!("Bearer {secret}"));
        let unauth_resp = crate::http_sse::http_request(&HttpRequest {
            method: "GET".to_owned(),
            url: format!("{base_url}/v1/sessions/{sid}/branches/main"),
            headers: Vec::new(),
            body: None,
            timeout: Some(Duration::from_secs(5)),
            max_bytes: None,
        });
        assert!(unauth_resp.as_ref().is_ok_and(|r| r.status == 401));

        let web_branch = crate::http_sse::http_request(&HttpRequest {
            method: "GET".to_owned(),
            url: format!("{base_url}/v1/sessions/{sid}/branches/main"),
            headers: vec![auth_hdr.clone()],
            body: None,
            timeout: Some(Duration::from_secs(5)),
            max_bytes: None,
        });
        assert!(web_branch.as_ref().is_ok_and(|r| r.status == 200));

        // Blob upload from Web client is readable by Desktop over the same authenticated server.
        let blob_bytes = b"desktop-web-coexistence-blob".to_vec();
        let blob_post = crate::http_sse::http_request(&HttpRequest {
            method: "POST".to_owned(),
            url: format!("{base_url}/blob"),
            headers: vec![
                auth_hdr.clone(),
                (
                    "Content-Type".to_owned(),
                    "application/octet-stream".to_owned(),
                ),
            ],
            body: Some(blob_bytes.clone()),
            timeout: Some(Duration::from_secs(5)),
            max_bytes: None,
        });
        let Ok(blob_resp) = blob_post else {
            panic!("POST /blob failed");
        };
        assert_eq!(blob_resp.status, 200);
        let blob_json: Value = serde_json::from_slice(&blob_resp.body).unwrap_or(Value::Null);
        let blob_hash = blob_json
            .get("hash")
            .and_then(Value::as_str)
            .unwrap_or_default();
        assert!(!blob_hash.is_empty());

        let blob_get = crate::http_sse::http_request(&HttpRequest {
            method: "GET".to_owned(),
            url: format!("{base_url}/blob/{blob_hash}"),
            headers: vec![auth_hdr.clone()],
            body: None,
            timeout: Some(Duration::from_secs(5)),
            max_bytes: None,
        });
        assert!(
            blob_get
                .as_ref()
                .is_ok_and(|r| r.status == 200 && r.body == blob_bytes)
        );

        // Command submitted by Desktop updates state visible to the Web HTTP client.
        let seq_before = app.state.last_seq;
        desktop.execute_intents(
            &mut app,
            vec![ClientIntent::SetContextConfig {
                session_uid: sid.clone(),
                branch_id: "main".to_owned(),
                limits: vf_web::state::PathContextLimits::default(),
                op_id: "op-coexist-1".to_owned(),
            }],
        );
        pump_until(&rx, &mut desktop, &mut app, |a, _| {
            a.state.last_seq > seq_before
        });
        let web_after = crate::http_sse::http_request(&HttpRequest {
            method: "GET".to_owned(),
            url: format!("{base_url}/v1/sessions/{sid}/branches/main"),
            headers: vec![auth_hdr],
            body: None,
            timeout: Some(Duration::from_secs(5)),
            max_bytes: None,
        });
        let Ok(web_after_resp) = web_after else {
            panic!("GET branch after command failed");
        };
        assert_eq!(web_after_resp.status, 200);
        let web_snap: Value = serde_json::from_slice(&web_after_resp.body).unwrap_or(Value::Null);
        let web_seq = web_snap
            .get("last_seq")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        assert!(web_seq >= app.state.last_seq);

        // Shutting down the Desktop client leaves the background serve daemon alive.
        desktop.shutdown();
        let alive = unsafe { libc::kill(info.pid as libc::pid_t, 0) };
        assert_eq!(alive, 0);
    }

    #[test]
    fn dual_window_live_transports_sync_sse_survive_secondary_close_and_broadcast_sign_out() {
        let (base_url, harness) = spawn_loopback_harness(false);
        if let Ok(mut g) = harness.lock() {
            g.required_token = Some("shared-window-token".to_owned());
        }

        let (tx1, rx1) = mpsc::channel();
        let (tx2, rx2) = mpsc::channel();
        let mut win1 = LiveTransport::new(
            base_url.clone(),
            Some("shared-window-token".to_owned()),
            None,
            Arc::new(move |ev| {
                let _ = tx1.send(ev);
            }),
        );
        let mut win2 = LiveTransport::new(
            base_url.clone(),
            Some("shared-window-token".to_owned()),
            None,
            Arc::new(move |ev| {
                let _ = tx2.send(ev);
            }),
        );
        let mut app1 = VfWebApp::new(ThemeMode::Light, false);
        let mut app2 = VfWebApp::new(ThemeMode::Light, false);

        // Both windows connect to the same endpoint with distinct targets or shared session.
        win1.boot_with_target(
            &mut app1,
            None,
            Some(super::BootTarget::Branch {
                session: "sess-1".to_owned(),
                branch: "main".to_owned(),
            }),
        );
        win2.boot_with_target(
            &mut app2,
            None,
            Some(super::BootTarget::Branch {
                session: "sess-1".to_owned(),
                branch: "main".to_owned(),
            }),
        );
        pump_until(&rx1, &mut win1, &mut app1, |a, _| {
            matches!(a.state.connection, ConnectionStatus::Connected)
        });
        pump_until(&rx2, &mut win2, &mut app2, |a, _| {
            matches!(a.state.connection, ConnectionStatus::Connected)
        });

        // A live SSE broadcast reaches both windows concurrently.
        let seq1 = if let Ok(mut g) = harness.lock() {
            let nid = g.next_node_id;
            g.next_node_id += 1;
            let node = Node {
                id: nid,
                session_uid: "sess-1".to_owned(),
                parent_id: g.nodes.last().map(|n| n.id),
                gen_id: None,
                kind: NodeKind::User,
                call_node_id: None,
                call_id: None,
                body: "dual-window-sync-1".to_owned(),
                body_bytes: None,
                body_truncated: false,
                meta: None,
                blobs: Vec::new(),
                created_ms: 2100,
            };
            g.nodes.push(node.clone());
            g.broadcast(ServerEvent::NodeCommitted {
                session_uid: "sess-1".to_owned(),
                branch_id: "main".to_owned(),
                node,
            })
        } else {
            0
        };
        pump_until(&rx1, &mut win1, &mut app1, |a, _| a.state.last_seq >= seq1);
        pump_until(&rx2, &mut win2, &mut app2, |a, _| a.state.last_seq >= seq1);
        assert!(
            app1.state
                .nodes
                .values()
                .any(|n| n.body == "dual-window-sync-1")
        );
        assert!(
            app2.state
                .nodes
                .values()
                .any(|n| n.body == "dual-window-sync-1")
        );

        // Signing out in window 1 and syncing window 2 strips the cached token from both windows.
        win1.execute_intents(&mut app1, vec![ClientIntent::SignOut]);
        let effects = win1.take_host_effects();
        assert!(effects.iter().any(|eff| matches!(
            eff,
            HostEffect::ClearBearerToken { base_url: url } if url == &base_url
        )));
        win2.clear_bearer_token_and_require_sign_in(&mut app2);
        assert!(matches!(
            app1.state.connection,
            ConnectionStatus::AuthRequired
        ));
        assert!(matches!(
            app2.state.connection,
            ConnectionStatus::AuthRequired
        ));

        win2.open_branch(&mut app2, "sess-2", "main");
        pump_until(&rx2, &mut win2, &mut app2, |a, _| {
            matches!(a.state.connection, ConnectionStatus::AuthRequired)
                && harness.lock().ok().is_some_and(|g| {
                    g.request_auth_headers
                        .iter()
                        .any(|(p, _)| p.starts_with("/v1/sessions/sess-2/"))
                })
        });
        let win2_headers: Vec<Option<String>> = harness
            .lock()
            .map(|g| {
                g.request_auth_headers
                    .iter()
                    .filter(|(p, _)| p.starts_with("/v1/sessions/sess-2/"))
                    .map(|(_, h)| h.clone())
                    .collect()
            })
            .unwrap_or_default();
        assert!(!win2_headers.is_empty());
        assert!(win2_headers.iter().all(Option::is_none));

        // Broadcasting a fresh bearer token reconnects both windows.
        win1.set_bearer_token(&mut app1, Some("shared-window-token".to_owned()));
        win2.set_bearer_token(&mut app2, Some("shared-window-token".to_owned()));
        pump_until(&rx1, &mut win1, &mut app1, |a, _| {
            matches!(a.state.connection, ConnectionStatus::Connected)
        });
        pump_until(&rx2, &mut win2, &mut app2, |a, _| {
            matches!(a.state.connection, ConnectionStatus::Connected)
        });

        // Closing window 2 leaves window 1 SSE stream alive for subsequent events.
        win2.shutdown();
        let seq2 = if let Ok(mut g) = harness.lock() {
            let nid = g.next_node_id;
            g.next_node_id += 1;
            let node = Node {
                id: nid,
                session_uid: "sess-1".to_owned(),
                parent_id: g.nodes.last().map(|n| n.id),
                gen_id: None,
                kind: NodeKind::User,
                call_node_id: None,
                call_id: None,
                body: "window-1-still-alive".to_owned(),
                body_bytes: None,
                body_truncated: false,
                meta: None,
                blobs: Vec::new(),
                created_ms: 2200,
            };
            g.nodes.push(node.clone());
            g.broadcast(ServerEvent::NodeCommitted {
                session_uid: "sess-1".to_owned(),
                branch_id: "main".to_owned(),
                node,
            })
        } else {
            0
        };
        pump_until(&rx1, &mut win1, &mut app1, |a, _| a.state.last_seq >= seq2);
        assert!(
            app1.state
                .nodes
                .values()
                .any(|n| n.body == "window-1-still-alive")
        );

        win1.shutdown();
    }

    #[cfg(unix)]
    #[test]
    fn real_harness_daemon_dual_window_live_sync_and_secondary_close() {
        use std::sync::atomic::{AtomicU64, Ordering};

        let Some(bin) = std::env::var_os("VESPERFORGE_HARNESS_BIN")
            .map(std::path::PathBuf::from)
            .filter(|p| p.is_file())
        else {
            return;
        };
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let root_dir = std::env::temp_dir().join(format!(
            "vf-real-dual-window-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let data_dir = root_dir.join("data");
        let ws_dir = root_dir.join("ws");
        let _ = std::fs::create_dir_all(&data_dir);
        let _ = std::fs::create_dir_all(&ws_dir);
        let ws_str = ws_dir.to_string_lossy().into_owned();
        let secret = "vf-test-dual-window-token";
        let info = match crate::endpoint::spawn_and_wait_service_daemon(
            &bin,
            &data_dir,
            Some("127.0.0.1:0"),
            &[("VF_HARNESS_TOKEN", secret)],
            Some(secret),
        ) {
            Ok(info) => info,
            Err(err) => panic!("failed to spawn real harness daemon for dual-window test: {err}"),
        };

        struct DaemonGuard {
            pid: u32,
            dir: std::path::PathBuf,
        }
        impl Drop for DaemonGuard {
            fn drop(&mut self) {
                if self.pid > 1 {
                    unsafe {
                        libc::kill(self.pid as libc::pid_t, libc::SIGTERM);
                    }
                }
                let _ = std::fs::remove_dir_all(&self.dir);
            }
        }
        let _guard = DaemonGuard {
            pid: info.pid,
            dir: root_dir,
        };

        let base_url = info.listen_url.clone();
        let (tx1, rx1) = mpsc::channel();
        let (tx2, rx2) = mpsc::channel();
        let mut win1 = LiveTransport::new(
            base_url.clone(),
            Some(secret.to_owned()),
            None,
            Arc::new(move |ev| {
                let _ = tx1.send(ev);
            }),
        );
        let mut win2 = LiveTransport::new(
            base_url,
            Some(secret.to_owned()),
            None,
            Arc::new(move |ev| {
                let _ = tx2.send(ev);
            }),
        );
        let mut app1 = VfWebApp::new(ThemeMode::Light, false);
        let mut app2 = VfWebApp::new(ThemeMode::Light, false);

        win1.boot(&mut app1, Some(&ws_str));
        pump_until(&rx1, &mut win1, &mut app1, |a, _| {
            a.state.session.is_some() && matches!(a.state.connection, ConnectionStatus::Connected)
        });
        let sid = app1
            .state
            .session
            .as_ref()
            .map(|s| s.uid.clone())
            .unwrap_or_default();
        assert!(!sid.is_empty());

        win2.boot_with_target(
            &mut app2,
            Some(&ws_str),
            Some(super::BootTarget::Branch {
                session: sid.clone(),
                branch: "main".to_owned(),
            }),
        );
        pump_until(&rx2, &mut win2, &mut app2, |a, _| {
            a.state.session.as_ref().map(|s| s.uid.as_str()) == Some(sid.as_str())
                && matches!(a.state.connection, ConnectionStatus::Connected)
        });

        // A command from window 2 streams over SSE to window 1.
        let seq1_before = app1.state.last_seq;
        win2.execute_intents(
            &mut app2,
            vec![ClientIntent::SetContextConfig {
                session_uid: sid.clone(),
                branch_id: "main".to_owned(),
                limits: vf_web::state::PathContextLimits::default(),
                op_id: "op-dual-win2".to_owned(),
            }],
        );
        pump_until(&rx1, &mut win1, &mut app1, |a, _| {
            a.state.last_seq > seq1_before
        });

        // Closing window 2 keeps window 1 live and responsive to further updates.
        win2.shutdown();
        let seq1_after_close = app1.state.last_seq;
        win1.execute_intents(
            &mut app1,
            vec![ClientIntent::SetContextConfig {
                session_uid: sid,
                branch_id: "main".to_owned(),
                limits: vf_web::state::PathContextLimits::default(),
                op_id: "op-dual-win1-after-close".to_owned(),
            }],
        );
        pump_until(&rx1, &mut win1, &mut app1, |a, _| {
            a.state.last_seq > seq1_after_close
        });

        win1.shutdown();
    }

    #[test]
    fn shared_ui_state_preserves_drafts_and_preferences_across_windows() {
        use std::sync::atomic::{AtomicU64, Ordering};

        use vf_web::app::UiEvent;

        use crate::storage::{SharedUiState, load_ui_state};

        static SEQ: AtomicU64 = AtomicU64::new(1);
        let root = std::env::temp_dir().join(format!(
            "vf-shared-ui-state-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let path = root.join("ui-state.json");
        let shared = SharedUiState::from_path(Some(path.clone()));

        let (base_url, _harness) = spawn_loopback_harness(false);
        let (tx1, rx1) = mpsc::channel();
        let (tx2, rx2) = mpsc::channel();
        let mut win1 = LiveTransport::with_shared_ui_state(
            base_url.clone(),
            None,
            shared.clone(),
            Arc::new(move |ev| {
                let _ = tx1.send(ev);
            }),
        );
        let mut win2 = LiveTransport::with_shared_ui_state(
            base_url,
            None,
            shared,
            Arc::new(move |ev| {
                let _ = tx2.send(ev);
            }),
        );
        let mut app1 = VfWebApp::new(ThemeMode::Light, false);
        let mut app2 = VfWebApp::new(ThemeMode::Light, false);
        app1.set_now_ms(1000);
        app1.set_local_clock_ms(1_735_689_600_000);
        app2.set_now_ms(1000);
        app2.set_local_clock_ms(1_735_689_600_000);

        win1.boot_with_target(
            &mut app1,
            None,
            Some(super::BootTarget::Branch {
                session: "sess-1".to_owned(),
                branch: "main".to_owned(),
            }),
        );
        win2.boot_with_target(
            &mut app2,
            None,
            Some(super::BootTarget::Branch {
                session: "sess-2".to_owned(),
                branch: "main".to_owned(),
            }),
        );
        pump_until(&rx1, &mut win1, &mut app1, |a, _| {
            matches!(a.state.connection, ConnectionStatus::Connected)
        });
        pump_until(&rx2, &mut win2, &mut app2, |a, _| {
            matches!(a.state.connection, ConnectionStatus::Connected)
        });

        let _ = app1.dispatch_ui_event(UiEvent::ComposerInput {
            text: "window one draft".to_owned(),
        });
        win1.flush_drafts(&mut app1, true);
        win1.save_font_scale(1.2);

        let _ = app2.dispatch_ui_event(UiEvent::ComposerInput {
            text: "window two draft".to_owned(),
        });
        win2.flush_drafts(&mut app2, true);
        win2.save_window_size(1280, 800);
        win2.shutdown();

        let persisted = load_ui_state(&path);
        assert_eq!(persisted.font_scale, Some(1.2));
        assert_eq!(persisted.window_size, Some((1280, 800)));
        assert_eq!(
            persisted
                .drafts
                .get("vf.draft:sess-1:main")
                .map(|d| d.t.as_str()),
            Some("window one draft")
        );
        assert_eq!(
            persisted
                .drafts
                .get("vf.draft:sess-2:main")
                .map(|d| d.t.as_str()),
            Some("window two draft")
        );

        win1.shutdown();
        let _ = std::fs::remove_dir_all(&root);
    }
}
