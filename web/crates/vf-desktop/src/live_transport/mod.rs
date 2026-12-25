//! Live HTTP/1.1 and SSE transport bridging `VfWebApp` intents and real-time harness events.

use crate::http_sse::{
    CancelHandle, HttpRequest, HttpResponse, SseStreamExit, http_request,
    http_request_with_progress,
};
use crate::image_io::{self, MAX_BITMAP_EDGE};
use crate::storage::{DesktopUiState, SharedUiState};
use crate::transport::IntentSink;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use vf_harness_proto::events::BtwFrame;
use vf_web::app::{AttachmentMeta, UiEvent, VfWebApp};
use vf_web::state::{ClientIntent, PathSnapshot};

mod events;
mod fetch;
mod intents;
mod intents_ext;

use fetch::{
    AfterLoad, active_session_uid, branch_path, extract_error_message, session_path, to_json_bytes,
    url_encode, wall_now_ms,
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
    GlobalPlugins,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamSlot {
    MainBranch,
    MainTeam,
    MainGlobal,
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
        let Some((sid, bid)) = app.active_composer_draft_key() else {
            return;
        };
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
        self.load_branch_snapshot(app, sid, bid, AfterLoad::Nothing);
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
        #[cfg(target_os = "macos")]
        let clamped = crate::window::clamp_window_size(w, h);
        #[cfg(not(target_os = "macos"))]
        let clamped = (w.max(390), h.max(480));
        self.ui_state.mutate_and_save(|state| {
            if state.window_size != Some(clamped) {
                state.window_size = Some(clamped);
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

    pub(super) fn connect_global_plugins_stream(&mut self) {
        self.connection_target = Some(ConnectionTarget::GlobalPlugins);
        self.spawn_sse_slot(
            StreamSlot::MainGlobal,
            self.address_generation,
            "/v1/plugins/events".to_owned(),
            0,
            String::new(),
        );
    }

    fn reload_current_or_boot(&mut self, app: &mut VfWebApp) {
        match self.connection_target.clone() {
            Some(ConnectionTarget::Branch { session, branch }) => {
                self.load_branch_snapshot(app, &session, &branch, AfterLoad::Nothing);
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
            Some(ConnectionTarget::GlobalPlugins) => {
                self.connect_global_plugins_stream();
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
        self.boot_default_session(None);
    }

    /// Boots the window into the default workspace session, optionally restoring a danger toast
    /// after the snapshot loads.
    pub(super) fn boot_default_session(&mut self, fallback_toast: Option<String>) {
        self.address_generation = self.address_generation.saturating_add(1);
        let g = self.address_generation;
        let cwd = self.default_cwd.as_deref().unwrap_or(".");
        self.post(
            g,
            FenceScope::Generation,
            "/v1/sessions",
            to_json_bytes(&json!({ "cwd": cwd })),
            false,
            Box::new(move |this, app, res| {
                let d: Option<Value> = serde_json::from_str(&res.text).ok();
                if let Some(sid) = d
                    .as_ref()
                    .and_then(|v| v.get("session"))
                    .and_then(Value::as_str)
                {
                    let after = match fallback_toast {
                        Some(msg) => AfterLoad::DangerToast(msg),
                        None => AfterLoad::Nothing,
                    };
                    this.load_branch_snapshot(
                        app,
                        sid,
                        d.as_ref()
                            .and_then(|v| v.get("branch"))
                            .and_then(Value::as_str)
                            .unwrap_or("main"),
                        after,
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
            FenceScope::Generation,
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

#[cfg(test)]
mod tests;
