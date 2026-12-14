//! Deterministic tests for unified home paths, `validate_workspace`, `/v1/fs/dirs`,
//! empty-session workspace switching, `--service` cwd fallback, and dynamic model catalogs.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::http::{StatusCode, header};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use llm_adapter::backend::ChatProtocol;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use vf_harness::builtin::llm::AdapterModel;
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::front::web::{router, router_with_options};
use vf_harness::kernel::home::prepare_state_dir;
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
use vf_harness::kernel::sessions::SessionUpdate;
use vf_harness::kernel::workspace_git::validate_workspace;
use vf_harness::kernel::{Cursor, HostInjection, KernelConfig, KernelError, Secret, SessionKernel};
use vf_harness_proto::events::{ContentPart, KernelCommand, ServerEvent};
use vf_harness_proto::tree::{OpId, SessionAddr};

struct StaticEcho;

impl Model for StaticEcho {
    fn family(&self) -> &str {
        "test"
    }

    fn complete<'a>(
        &'a self,
        _req: ModelRequest,
        sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            sink(Delta::Text("ok".to_owned()));
            Ok(ModelTurn {
                provider: "test".to_owned(),
                protocol: "test".to_owned(),
                model: "test-model".to_owned(),
                text: "ok".to_owned(),
                ..ModelTurn::default()
            })
        })
    }
}

async fn spawn_router(app: Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{addr}"), handle)
}

async fn post_json<T: Serialize>(
    client: &reqwest::Client,
    url: &str,
    body: &T,
) -> reqwest::Response {
    client
        .post(url)
        .header(header::CONTENT_TYPE, "application/json")
        .body(serde_json::to_string(body).unwrap())
        .send()
        .await
        .unwrap()
}

async fn patch_json<T: Serialize>(
    client: &reqwest::Client,
    url: &str,
    body: &T,
) -> reqwest::Response {
    client
        .patch(url)
        .header(header::CONTENT_TYPE, "application/json")
        .body(serde_json::to_string(body).unwrap())
        .send()
        .await
        .unwrap()
}

async fn read_json<T: DeserializeOwned>(resp: reqwest::Response) -> T {
    let bytes = resp.bytes().await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

fn start_kernel(data_dir: &Path, model: Arc<dyn Model>) -> SessionKernel {
    SessionKernel::start(KernelConfig {
        data_dir: data_dir.to_path_buf(),
        model,
        registry: Arc::new(Registry::new(Vec::new())),
        streams: None,
        log_poll: None,
    })
    .unwrap()
}

#[test]
fn validate_workspace_rejects_invalid_and_internal_paths_and_allows_workspace_and_projects() {
    let temp = tempfile::tempdir().unwrap();
    let vf_home = temp.path().join(".vesperforge");
    let data_dir = vf_home.join("state").join("harness");
    let workspace_dir = vf_home.join("workspace");
    let project_in_ws = workspace_dir.join("demo");
    let external_project = temp.path().join("project-a");
    let plain_file = temp.path().join("not-a-dir.txt");

    for dir in [
        &data_dir,
        &vf_home.join("models"),
        &vf_home.join("cache"),
        &vf_home.join("logs"),
        &project_in_ws,
        &external_project,
    ] {
        fs::create_dir_all(dir).unwrap();
    }
    fs::write(&plain_file, "hello").unwrap();

    // Nonexistent directory -> Invalid (400).
    let missing = temp.path().join("does-not-exist");
    let err = validate_workspace(Some(&vf_home), Some(&data_dir), &missing).unwrap_err();
    assert!(matches!(err, KernelError::Invalid(_)), "{err:?}");
    assert!(err.to_string().starts_with("No such directory:"), "{err}");

    // Regular file -> Invalid (400).
    let err = validate_workspace(Some(&vf_home), Some(&data_dir), &plain_file).unwrap_err();
    assert!(matches!(err, KernelError::Invalid(_)), "{err:?}");
    assert!(err.to_string().starts_with("Not a directory:"), "{err}");

    // Root `/`, `$HOME`, `vf_home`, and internal directories -> Rejected workspace_overlap (409).
    let mut blocked = vec![
        PathBuf::from("/"),
        vf_home.clone(),
        vf_home.join("state"),
        data_dir.clone(),
        vf_home.join("models"),
        vf_home.join("cache"),
        vf_home.join("logs"),
    ];
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        blocked.push(PathBuf::from(home));
    }
    for path in blocked {
        let err = validate_workspace(Some(&vf_home), Some(&data_dir), &path)
            .expect_err(&format!("expected {} to be rejected", path.display()));
        assert_eq!(err.code(), "workspace_overlap", "path={}", path.display());
    }

    // `~/.vesperforge/workspace`, its children, and normal project dirs -> allowed.
    for allowed in [&workspace_dir, &project_in_ws, &external_project] {
        let canon = validate_workspace(Some(&vf_home), Some(&data_dir), allowed)
            .expect(&format!("expected {} to be allowed", allowed.display()));
        assert_eq!(canon, fs::canonicalize(allowed).unwrap());
    }
}

#[tokio::test]
async fn fs_dirs_lists_filtered_sorted_subdirectories_and_handles_hidden_symlinks_and_missing_dirs()
{
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("browse");
    let data_dir = root.join("harness-data");
    fs::create_dir_all(&data_dir).unwrap();
    fs::create_dir_all(root.join("Beta")).unwrap();
    fs::create_dir_all(root.join("alpha")).unwrap();
    fs::create_dir_all(root.join("gamma")).unwrap();
    fs::create_dir_all(root.join(".hidden")).unwrap();
    fs::write(root.join("plain-file"), "x").unwrap();

    let symlink_target = temp.path().join("linked-target");
    fs::create_dir_all(&symlink_target).unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&symlink_target, root.join("delta-link")).unwrap();
        std::os::unix::fs::symlink(temp.path().join("missing-target"), root.join("broken-link"))
            .unwrap();
        std::os::unix::fs::symlink(root.join("plain-file"), root.join("file-link")).unwrap();
    }

    let kernel = start_kernel(&data_dir, Arc::new(StaticEcho));
    let (base, server) = spawn_router(router(kernel)).await;
    let client = reqwest::Client::new();

    // Non-absolute prefix -> 400.
    let resp = client
        .get(format!("{base}/v1/fs/dirs?prefix=relative/path"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // Listing root/ omits hidden dirs, files, broken/file symlinks, and data_dir, and sorts case-insensitively.
    let prefix = format!("{}/", root.display());
    let resp = client
        .get(format!("{base}/v1/fs/dirs"))
        .query(&[("prefix", prefix.as_str()), ("limit", "20")])
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get(header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok()),
        Some("no-store")
    );
    let body: Value = read_json(resp).await;
    let names: Vec<String> = body["dirs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| {
            Path::new(entry["path"].as_str().unwrap())
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    assert_eq!(body["has_more"], json!(false));
    assert!(names.contains(&"alpha".to_owned()), "{names:?}");
    assert!(names.contains(&"Beta".to_owned()), "{names:?}");
    assert!(names.contains(&"gamma".to_owned()), "{names:?}");
    for entry in body["dirs"].as_array().unwrap() {
        assert_eq!(entry["selectable"], json!(true), "{entry}");
    }
    assert!(!names.contains(&".hidden".to_owned()), "{names:?}");
    assert!(!names.contains(&"harness-data".to_owned()), "{names:?}");
    assert!(!names.contains(&"plain-file".to_owned()), "{names:?}");
    assert!(!names.contains(&"broken-link".to_owned()), "{names:?}");
    assert!(!names.contains(&"file-link".to_owned()), "{names:?}");
    #[cfg(unix)]
    assert!(names.contains(&"linked-target".to_owned()), "{names:?}");

    // Traversable ancestor of data_dir stays in results with selectable: false.
    let parent_prefix = format!("{}/", temp.path().display());
    let resp = client
        .get(format!("{base}/v1/fs/dirs"))
        .query(&[("prefix", parent_prefix.as_str())])
        .send()
        .await
        .unwrap();
    let parent_body: Value = read_json(resp).await;
    let browse_canon = fs::canonicalize(&root).unwrap().to_string_lossy().into_owned();
    let browse_entry = parent_body["dirs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["path"] == json!(browse_canon))
        .expect("ancestor directory should remain traversable");
    assert_eq!(browse_entry["selectable"], json!(false));

    // Limit sets has_more accurately.
    let resp = client
        .get(format!("{base}/v1/fs/dirs"))
        .query(&[("prefix", prefix.as_str()), ("limit", "2")])
        .send()
        .await
        .unwrap();
    let limited: Value = read_json(resp).await;
    assert_eq!(limited["dirs"].as_array().unwrap().len(), 2);
    assert_eq!(limited["has_more"], json!(true));

    // Leading '.' in name prefix reveals hidden directories.
    let dot_prefix = format!("{}/.", root.display());
    let resp = client
        .get(format!("{base}/v1/fs/dirs"))
        .query(&[("prefix", dot_prefix.as_str())])
        .send()
        .await
        .unwrap();
    let hidden: Value = read_json(resp).await;
    let hidden_paths: Vec<&str> = hidden["dirs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["path"].as_str().unwrap())
        .collect();
    assert_eq!(
        hidden_paths,
        vec![fs::canonicalize(root.join(".hidden")).unwrap().to_string_lossy()]
    );

    // Missing directory returns 200 with empty dirs.
    let missing_prefix = format!("{}/", temp.path().join("nope").display());
    let resp = client
        .get(format!("{base}/v1/fs/dirs"))
        .query(&[("prefix", missing_prefix.as_str())])
        .send()
        .await
        .unwrap();
    let missing: Value = read_json(resp).await;
    assert_eq!(missing, json!({ "dirs": [], "has_more": false }));

    server.abort();
}

#[tokio::test]
async fn patch_session_cwd_switches_empty_session_and_rejects_non_empty_archived_isolated_or_busy()
{
    let temp = tempfile::tempdir().unwrap();
    let data_dir = temp.path().join("data");
    let ws1 = temp.path().join("ws1");
    let ws2 = temp.path().join("ws2");
    fs::create_dir_all(&ws1).unwrap();
    fs::create_dir_all(&ws2).unwrap();

    let kernel = start_kernel(&data_dir, Arc::new(StaticEcho));
    let (base, server) = spawn_router(router(kernel.clone())).await;
    let client = reqwest::Client::new();

    // Empty session switches workspace in place and emits a session_meta DocPatch.
    let addr = kernel.open(ws1.clone(), HostInjection::default()).await.unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();

    let resp = patch_json(
        &client,
        &format!("{base}/v1/sessions/{}", addr.session),
        &json!({
            "expected_meta_rev": 0,
            "cwd": ws2.to_string_lossy(),
        }),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let summary: Value = read_json(resp).await;
    let ws2_canon = fs::canonicalize(&ws2).unwrap().to_string_lossy().into_owned();
    assert_eq!(summary["workspace"], json!(ws2_canon));
    assert_eq!(summary["meta_rev"], json!(1));

    let env = events.next().await.expect("expected DocPatch event");
    match env.ev {
        ServerEvent::DocPatch {
            scope, key, value, ..
        } => {
            assert_eq!(scope, "session_meta");
            assert_eq!(key.as_deref(), Some("workspace"));
            assert_eq!(value["workspace"], json!(ws2_canon));
            assert_eq!(value["meta_rev"], json!(1));
        }
        other => panic!("unexpected event: {other:?}"),
    }

    // Archived session -> 409 session_archived.
    let archived = kernel.open(ws1.clone(), HostInjection::default()).await.unwrap();
    kernel
        .update_session(
            &archived.session,
            SessionUpdate {
                expected_meta_rev: 0,
                title: None,
                archived: Some(true),
                force: false,
                cwd: None,
            },
        )
        .unwrap();
    let resp = patch_json(
        &client,
        &format!("{base}/v1/sessions/{}", archived.session),
        &json!({ "expected_meta_rev": 1, "cwd": ws2.to_string_lossy() }),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::CONFLICT);
    assert_eq!(read_json::<Value>(resp).await["code"], "session_archived");

    // Non-empty session (has a run / message) -> 409 session_not_empty.
    let used = kernel.open(ws1.clone(), HostInjection::default()).await.unwrap();
    kernel
        .dispatch(KernelCommand::Prompt {
            addr: used.clone(),
            op: OpId("p1".to_owned()),
            expected_head: None,
            content: vec![ContentPart::Text {
                text: "hello".to_owned(),
            }],
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    let resp = patch_json(
        &client,
        &format!("{base}/v1/sessions/{}", used.session),
        &json!({ "expected_meta_rev": 0, "cwd": ws2.to_string_lossy() }),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::CONFLICT);
    assert_eq!(read_json::<Value>(resp).await["code"], "session_not_empty");

    // Isolated session -> 409 session_isolated.
    let isolated = kernel
        .open_isolated(ws1.clone(), HostInjection::default())
        .await
        .unwrap();
    let resp = patch_json(
        &client,
        &format!("{base}/v1/sessions/{}", isolated.session),
        &json!({ "expected_meta_rev": 0, "cwd": ws2.to_string_lossy() }),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::CONFLICT);
    assert_eq!(read_json::<Value>(resp).await["code"], "session_isolated");

    server.abort();
}

#[tokio::test]
async fn dynamic_model_catalog_blocks_empty_runs_reports_unreachable_and_recovers_when_models_appear()
{
    let temp = tempfile::tempdir().unwrap();
    let data_dir = temp.path().join("data");
    let ws = temp.path().join("project");
    fs::create_dir_all(&ws).unwrap();

    // Start a dynamic upstream mock server whose /v1/models reply we control deterministically.
    #[derive(Clone)]
    struct MockUpstream {
        models_reply: Arc<Mutex<Result<Value, StatusCode>>>,
    }
    let upstream_state = MockUpstream {
        models_reply: Arc::new(Mutex::new(Err(StatusCode::SERVICE_UNAVAILABLE))),
    };
    let upstream_app = Router::new()
        .route(
            "/v1/models",
            get({
                let state = upstream_state.clone();
                move || {
                    let reply = state.models_reply.lock().unwrap().clone();
                    async move {
                        match reply {
                            Ok(body) => (StatusCode::OK, axum::Json(body)).into_response(),
                            Err(status) => status.into_response(),
                        }
                    }
                }
            }),
        )
        .route(
            "/v1/responses",
            post(|| async move {
                let sse = concat!(
                    "event: response.created\n",
                    "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\"}}\n\n",
                    "event: response.output_text.delta\n",
                    "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"usage\":{\"input_tokens\":4,\"output_tokens\":2}}}\n\n",
                );
                ([(header::CONTENT_TYPE, "text/event-stream")], sse)
            }),
        );
    let (upstream_base, upstream_server) = spawn_router(upstream_app).await;

    let adapter = AdapterModel::new(
        ChatProtocol::OpenaiResponses,
        format!("{upstream_base}/v1"),
        Vec::new(),
        Secret::new(String::new()),
        reqwest::Client::new(),
    )
    .unwrap();
    let kernel = start_kernel(&data_dir, Arc::new(adapter));
    let (base, server) = spawn_router(router(kernel.clone())).await;
    let client = reqwest::Client::new();

    // 1. Upstream non-2xx -> reachable: false, error present, models empty, endpoint and loopback config_path set.
    let resp = client.get(format!("{base}/v1/models")).send().await.unwrap();
    let view: Value = read_json(resp).await;
    assert_eq!(view["reachable"], json!(false));
    assert!(view["error"].as_str().is_some_and(|s| !s.is_empty()), "{view}");
    assert_eq!(view["models"], json!([]));
    assert!(view.get("models_dir").is_none(), "{view}");
    assert_eq!(view["endpoint"], json!(format!("{upstream_base}/v1")));
    if vf_harness::kernel::home::resolve_vesperforge_home().is_some() {
        assert!(
            view["config_path"]
                .as_str()
                .is_some_and(|path| path.ends_with("vesperforge.toml")),
            "{view}"
        );
    }

    // 2. Prompt while catalog is empty -> 409 no_model_available.
    let addr = kernel.open(ws.clone(), HostInjection::default()).await.unwrap();
    let resp = post_json(
        &client,
        &format!("{base}/v1/commands"),
        &KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("empty-run".to_owned()),
            expected_head: None,
            content: vec![ContentPart::Text {
                text: "hello".to_owned(),
            }],
            turn_key: None,
            plan_implement: false,
        },
    )
    .await;
    assert_eq!(resp.status(), StatusCode::CONFLICT);
    let err_body: Value = read_json(resp).await;
    assert_eq!(err_body["code"], json!("no_model_available"));

    // 3. Upstream starts returning models (first cold, second loaded) -> reachable: true, loaded is default.
    *upstream_state.models_reply.lock().unwrap() = Ok(json!({
        "object": "list",
        "models_dir": "/custom/models",
        "data": [
            { "id": "org/cold-model", "state": "cold", "max_position_embeddings": 32768 },
            { "id": "org/loaded-model", "state": "loaded", "max_position_embeddings": 65536 }
        ]
    }));
    let resp = client.get(format!("{base}/v1/models")).send().await.unwrap();
    let view: Value = read_json(resp).await;
    assert_eq!(view["reachable"], json!(true));
    assert!(view.get("error").is_none(), "{view}");
    assert_eq!(view["models_dir"], json!("/custom/models"));
    let ids: Vec<&str> = view["models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["org/cold-model", "org/loaded-model"]);

    // Snapshot default selection prefers the first loaded model.
    let snap = kernel.snapshot(&addr).unwrap();
    assert_eq!(
        snap.selection.as_ref().map(|s| s.model.as_str()),
        Some("org/loaded-model")
    );

    // 4. Prompt now succeeds immediately.
    let resp = post_json(
        &client,
        &format!("{base}/v1/commands"),
        &KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("ready-run".to_owned()),
            expected_head: None,
            content: vec![ContentPart::Text {
                text: "hello".to_owned(),
            }],
            turn_key: None,
            plan_implement: false,
        },
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);

    server.abort();
    upstream_server.abort();
}

#[tokio::test]
async fn open_session_default_cwd_falls_back_to_default_workspace_in_service_mode() {
    let temp = tempfile::tempdir().unwrap();
    let data_dir = temp.path().join("data");
    let default_ws = temp.path().join("default-workspace");
    assert!(!default_ws.exists());

    let kernel = start_kernel(&data_dir, Arc::new(StaticEcho));
    let app = router_with_options(kernel.clone(), None, Some(default_ws.clone()), true);
    let (base, server) = spawn_router(app).await;
    let client = reqwest::Client::new();

    for raw_cwd in [".", ""] {
        let resp = post_json(
            &client,
            &format!("{base}/v1/sessions"),
            &json!({ "cwd": raw_cwd }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let addr: SessionAddr = read_json(resp).await;
        let ws = kernel.session_workspace(&addr.session).unwrap();
        assert_eq!(ws, fs::canonicalize(&default_ws).unwrap());
    }
    assert!(default_ws.is_dir());

    server.abort();
}

#[test]
fn prepare_state_dir_sets_private_mode_and_keeps_time_machine_backup() {
    let temp = tempfile::tempdir().unwrap();
    let vf_home = temp.path().join(".vesperforge");
    let state_dir = vf_home.join("state");
    let data_dir = state_dir.join("harness");
    prepare_state_dir(&data_dir, Some(&vf_home)).unwrap();

    for dir in [&state_dir, &data_dir] {
        assert!(dir.is_dir());
        assert!(dir.join(".metadata_never_index").is_file());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(dir).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o700, "{}", dir.display());
        }
        #[cfg(target_os = "macos")]
        {
            use std::os::unix::ffi::OsStrExt;
            let c_path = std::ffi::CString::new(dir.as_os_str().as_bytes()).unwrap();
            let xattr = c"com.apple.metadata:com_apple_backup_excludeItem";
            // SAFETY: both strings are NUL terminated and a null buffer queries xattr size only.
            let size = unsafe {
                libc::getxattr(
                    c_path.as_ptr(),
                    xattr.as_ptr(),
                    std::ptr::null_mut(),
                    0,
                    0,
                    0,
                )
            };
            assert!(size <= 0, "state dir must not exclude Time Machine: {}", dir.display());
        }
    }
}

#[tokio::test]
async fn dynamic_catalog_auto_refreshes_on_cold_prompt_and_select_model_unlocks_offline_model() {
    let temp = tempfile::tempdir().unwrap();
    let data_dir = temp.path().join("data");
    let ws = temp.path().join("project");
    fs::create_dir_all(&ws).unwrap();

    let models_reply = Arc::new(Mutex::new(json!({
        "object": "list",
        "data": [
            { "id": "org/old-model", "state": "loaded", "max_position_embeddings": 32768 }
        ]
    })));
    let upstream_app = Router::new()
        .route(
            "/v1/models",
            get({
                let models_reply = models_reply.clone();
                move || {
                    let body = models_reply.lock().unwrap().clone();
                    async move { (StatusCode::OK, axum::Json(body)).into_response() }
                }
            }),
        )
        .route(
            "/v1/responses",
            post(|| async move {
                let sse = concat!(
                    "event: response.created\n",
                    "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\"}}\n\n",
                    "event: response.output_text.delta\n",
                    "data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}\n\n",
                );
                ([(header::CONTENT_TYPE, "text/event-stream")], sse)
            }),
        );
    let (upstream_base, upstream_server) = spawn_router(upstream_app).await;

    let adapter = AdapterModel::new(
        ChatProtocol::OpenaiResponses,
        format!("{upstream_base}/v1"),
        Vec::new(),
        Secret::new(String::new()),
        reqwest::Client::new(),
    )
    .unwrap();
    let kernel = start_kernel(&data_dir, Arc::new(adapter));
    let addr = kernel.open(ws.clone(), HostInjection::default()).await.unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();

    // 1. Cold start without calling /v1/models first: Prompt auto-refreshes and succeeds.
    kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("cold-prompt".to_owned()),
            expected_head: None,
            content: vec![ContentPart::Text {
                text: "hi".to_owned(),
            }],
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    loop {
        let env = events.next().await.expect("expected run event");
        if matches!(
            env.ev,
            ServerEvent::RunState {
                phase: vf_harness_proto::events::RunPhase::Done,
                ..
            }
        ) {
            break;
        }
    }

    // Pin org/old-model explicitly on the branch.
    let head = kernel.snapshot(&addr).unwrap().head;
    kernel
        .dispatch(KernelCommand::SelectModel {
            addr: addr.clone(),
            op: OpId("pin-old".to_owned()),
            expected_head: head,
            model: "org/old-model".to_owned(),
            effort: None,
        })
        .await
        .unwrap();

    // 2. Upstream replaces org/old-model with org/new-model.
    *models_reply.lock().unwrap() = json!({
        "object": "list",
        "data": [
            { "id": "org/new-model", "state": "loaded", "max_position_embeddings": 65536 }
        ]
    });
    let refreshed = kernel.refresh_models().await;
    assert!(refreshed.reachable);
    assert!(refreshed.models_dir.is_none());

    // SelectModel unlocks the branch by switching from the offline model to org/new-model.
    let head = kernel.snapshot(&addr).unwrap().head;
    kernel
        .dispatch(KernelCommand::SelectModel {
            addr: addr.clone(),
            op: OpId("switch-new".to_owned()),
            expected_head: head,
            model: "org/new-model".to_owned(),
            effort: None,
        })
        .await
        .unwrap();
    let snap = kernel.snapshot(&addr).unwrap();
    assert_eq!(
        snap.selection.as_ref().map(|s| s.model.as_str()),
        Some("org/new-model")
    );

    upstream_server.abort();
}
