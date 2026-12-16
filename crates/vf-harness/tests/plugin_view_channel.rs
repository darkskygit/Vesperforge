#![cfg(any(target_os = "linux", target_os = "macos"))]

mod support;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering}};
use std::time::Duration;

use axum::{ServiceExt, body::{Body, to_bytes}, http::{Request, StatusCode}};
use serde_json::{Value, json};
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::{BoxFuture, Registry, reload::{PluginHost, PluginPreview}, trust::TrustStore};
use vf_harness::kernel::{Cursor, HostInjection, KernelConfig, SessionKernel, jobs::{BackendError, BackendImage, BackendJob, ImageAction, ImageBackend}, model::{Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq}};
use vf_harness_proto::events::{ApprovalDecision, ContentPart, KernelCommand, RunPhase, RunProgressStage, ServerEvent};
use vf_harness_proto::tree::{OpId, SessionAddr};

const ID: &str = "fixture.panel";
const MANIFEST: &str = r#"
id = "fixture.panel"
version = "1"
run = ["./worker"]
[service]
autostart = false
[capabilities]
state = true
tasks = ["vf.image"]
[capabilities.docs]
workspace = ["recipes"]
[[capabilities.tools]]
name = "ha_call_service"
description = "Run the ha_call_service fixture."
parameters = { type = "object", properties = {} }
class = "actuate"
confirm_domains = ["lock"]
[[capabilities.tools]]
name = "inspect"
description = "Run the inspect fixture."
parameters = { type = "object", properties = {} }
class = "read"
[[capabilities.tools]]
name = "publish"
description = "Run the publish fixture."
parameters = { type = "object", properties = {} }
class = "read"
[[capabilities.tools]]
name = "generate"
description = "Run the generate fixture."
parameters = { type = "object", properties = {} }
class = "write"
[[capabilities.tools]]
name = "costly"
description = "Run the costly fixture."
parameters = { type = "object", properties = {} }
class = "write"
costly = true
[[capabilities.tools]]
name = "erase"
description = "Run the erase fixture."
parameters = { type = "object", properties = {} }
class = "write"
confirm = true
"#;

const SERVICE: &str = r#"#!/bin/sh
set -eu
count=0
tick=0
reply() { printf '{"jsonrpc":"2.0","id":%s,"result":%s}\n' "$1" "$2"; }
while IFS= read -r line; do
    id=${line#*'"id":'}; id=${id%%,*}
    case "$line" in
        *'"service.init"'*|*'"service.ping"'*) reply "$id" '{"ok":true}' ;;
        *'"service.shutdown"'*) exit 0 ;;
        *'"name":"publish"'*)
            end=$((tick + 100))
            while [ "$tick" -lt "$end" ]; do
                tick=$((tick + 1))
                printf '{"jsonrpc":"2.0","method":"state.publish","params":{"entity_id":"e%s","state":%s}}\n' "$((tick % 3))" "$tick"
            done
            reply "$id" '{"content":"published"}'
            ;;
        *'"name":"ha_call_service"'*|*'"name":"inspect"'*)
            case "$line" in *'"name":"ha_call_service"'*) count=$((count + 1));; esac
            reply "$id" "{\"content\":\"$count\"}"
            ;;
        *'"name":"costly"'*) reply "$id" '{"content":"Audio review completed"}' ;;
        *'"name":"generate"'*)
            reply "$id" '{"content":"queued","task":{"service":"vf.image","idempotency_key":"fixture","endpoint_path":"/vf/v1/image-jobs","request":{}}}'
            ;;
    esac
done
"#;

#[derive(Default)]
struct Scripted {
    stages: Mutex<VecDeque<Value>>,
    queued: u64,
    model_calls: Arc<AtomicUsize>,
    offered: Arc<Mutex<Vec<String>>>,
    submitted: Arc<Mutex<Vec<Value>>>,
}

impl ImageBackend for &Scripted {
    fn endpoint(&self) -> &str { "fixture" }

    fn models(&self) -> BoxFuture<'_, Result<Value, BackendError>> {
        Box::pin(async { Ok(json!([{"id":"image-model","kind":"image","image_capabilities":{"operations":["generate"]}}])) })
    }

    fn loras<'a>(&'a self, model: Option<&'a str>) -> BoxFuture<'a, Result<Value, BackendError>> {
        Box::pin(async move { Ok(json!([{"name":"fixture.safetensors","model":model}])) })
    }

    fn plan<'a>(&'a self, request: &'a Value) -> BoxFuture<'a, Result<Value, BackendError>> {
        Box::pin(async move { Ok(json!({"peak_bytes":42,"request":request})) })
    }

    fn job<'a>(&'a self, action: ImageAction<'a>) -> BoxFuture<'a, Result<BackendJob, BackendError>> {
        Box::pin(async move {
            let value = match action {
                ImageAction::Submit(request) => {
                    self.submitted.lock().unwrap().push(request.clone());
                    json!({"id":"fixture","status":"queued"})
                },
                ImageAction::Check(_) => {
                    if let Some(progress) = self.stages.lock().unwrap().pop_front() {
                        json!({"id":"fixture","status":"running","progress":progress})
                    } else {
                        json!({"id":"fixture","status":"completed","asset_id":"asset",
                            "result":{"elapsed_ms":320 + self.queued,"queued_ms":self.queued}})
                    }
                }
                ImageAction::Cancel(_) => json!({"id":"fixture","status":"cancelled"}),
            };
            Ok(serde_json::from_value(value).unwrap())
        })
    }

    fn asset<'a>(&'a self, _: &'a str) -> BoxFuture<'a, Result<BackendImage, BackendError>> {
        Box::pin(async { Ok(BackendImage { mime: "image/gif".into(), bytes: b"GIF89a\x02\x00\x03\x00".to_vec() }) })
    }
}

impl Model for Scripted {
    fn family(&self) -> &str { "fixture" }

    fn image_backend(&self) -> Option<Box<dyn ImageBackend + '_>> { Some(Box::new(self)) }

    fn complete<'a>(&'a self, req: ModelRequest, _: &'a (dyn Fn(Delta) + Send + Sync))
        -> BoxFuture<'a, Result<ModelTurn, ModelError>>
    {
        Box::pin(async move {
            self.model_calls.fetch_add(1, Ordering::Relaxed);
            self.offered.lock().unwrap().clone_from(&req.tools.iter().map(|tool| tool.name.clone()).collect());
            let mut turn = ModelTurn { text: "done".into(), ..Default::default() };
            if let Some(Message::User { text, .. }) = req.messages.last()
                && let Ok(args) = serde_json::from_str::<Value>(text)
            {
                let name = if args["generate"] == true { "generate" } else { "ha_call_service" };
                turn.tool_calls.push(ToolCallReq {
                    call_id: "fixture-call".into(), name: name.into(), args, thought: None,
                });
            }
            Ok(turn)
        })
    }
}

async fn route<S>(mut app: S, request: Request<Body>) -> axum::response::Response
where
    S: ServiceExt<Request<Body>, Response = axum::response::Response, Error = std::convert::Infallible>,
{
    app.call(request).await.unwrap()
}

struct Fixture {
    _dir: tempfile::TempDir,
    data: PathBuf,
    addr: SessionAddr,
    kernel: SessionKernel,
    http: axum::Router,
}

impl Fixture {
    async fn new(model: Scripted) -> Self {
        Self::with_full_team(model, false).await
    }

    async fn with_full_team(model: Scripted, full_team: bool) -> Self {
        Self::with_manifest(model, full_team, MANIFEST).await
    }

    async fn with_manifest(model: Scripted, full_team: bool, manifest: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(workspace.join(".vf")).unwrap();
        std::fs::write(workspace.join(".vf/plugin.toml"), manifest).unwrap();
        support::write_executable(&workspace.join(".vf/worker"), SERVICE, 0o700);
        let data = dir.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let trust = TrustStore::json_file(data.join("plugin-trust.json")).unwrap();
        let preview = PluginPreview::read(&workspace, Path::new(".vf")).unwrap();
        trust.grant(&workspace, ID, &preview.content_hash).unwrap();
        let config = KernelConfig {
            data_dir: data.clone(), model: Arc::new(model), streams: None, log_poll: None,
            registry: Arc::new(Registry::new(builtin::core_contributions(PermissionMode::FullAccess))),
        };
        let kernel = if full_team {
            SessionKernel::start_with_plugin_host(config, Arc::new(PluginHost::new(
                Arc::new(trust), vf_harness_proto::ext::SandboxPolicy::danger_full_access(),
            )))
        } else {
            SessionKernel::start_with_permission_mode(config, Some(PermissionMode::FullAccess))
        }.unwrap();
        let addr = kernel.open(workspace, HostInjection::default()).await.unwrap();
        let http = vf_harness::front::web::router(kernel.clone());
        Self { _dir: dir, data, addr, kernel, http }
    }

    async fn request(&self, method: &str, suffix: &str, value: Value) -> (StatusCode, Value) {
        let response = route(self.http.clone(), Request::builder().method(method)
            .uri(format!("/v1/sessions/{}/plugins/{ID}/{suffix}", self.addr.session))
            .header("content-type", "application/json").body(Body::from(value.to_string())).unwrap())
            .await;
        let status = response.status();
        if method == "GET" && status.is_success() { assert_eq!(response.headers()["cache-control"], "no-store"); }
        let body = to_bytes(response.into_body(), 512 * 1024).await.unwrap();
        (status, serde_json::from_slice(&body).unwrap())
    }

    async fn ui(&self, tool: &str, op: &str, args: Value, confirmed: bool) -> (StatusCode, Value) {
        self.request("POST", "ui-call", json!({"tool":tool,"op_id":op,"args":args,"confirmed":confirmed})).await
    }

    async fn prompt(&self, op: String, args: &Value) {
        self.kernel.dispatch(KernelCommand::Prompt {
            addr: self.addr.clone(), op: OpId(op), content: vec![ContentPart::Text { text: args.to_string() }],
            expected_head: None, turn_key: None, plan_implement: false,
        }).await.unwrap();
    }

    fn count(&self, file: &str, sql: &str) -> i64 {
        rusqlite::Connection::open(self.data.join(file)).unwrap().query_row(sql, [], |row| row.get(0)).unwrap()
    }
}

#[tokio::test]
async fn workbench_snapshot_and_direct_run_share_the_manifest() {
    let model = Scripted::default();
    let model_calls = model.model_calls.clone();
    let fixture = Fixture::with_manifest(model, false,
        include_str!("../../../web/fixtures/plugins/workbench.toml")).await;
    let workspace = fixture.kernel.session_workspace(&fixture.addr.session).unwrap();
    let sources: Vec<_> = ["Studio mix", "Broadcast", "Field recorder", "Guest microphone", "Interview mix",
        "Music bed", "Room recording", "Telephone", "Web stream"].into_iter().enumerate()
        .map(|(i, label)| json!({"value": if i == 0 { "studio".into() } else { i.to_string() },
            "label": label, "badge": match i { 0 => Some("default"), 1 => Some("shared"), _ => None }}))
        .collect();
    fixture.kernel.plugin_documents(ID, Some(&workspace)).unwrap().put("review", "setup", None, json!({
        "sources": sources,
        "rows": [
            {"id":"speech","kind":"caption","label":"Speech","value":"Interview tracks","badge":"pinned","depth":0},
            {"id":"room","kind":"caption","label":"Room tone","value":"Ambience","depth":1},
            {"id":"mode","kind":"mode","label":"Mix","value":"stereo","depth":1},
            {"id":"source","kind":"caption","label":"Recording","value":"Stereo","depth":2},
            {"id":"channels","kind":"field","label":"Channels","value":["l"],"modified":true,"depth":2},
            {"id":"monitor","kind":"field","label":"Monitor","value":["l","r"],"modified":false,"depth":2},
            {"id":"preview","kind":"field","label":"Reference channel balance for the headphone preview","value":["r"],"depth":3,"notice":true},
            {"id":"missing","kind":"notice","depth":3}
        ]
    })).unwrap();
    let mut events = fixture.kernel.subscribe(&fixture.addr, Cursor::Live).unwrap();
    let view_state = loop {
        let (status, state) = fixture.request("GET", "view-state", Value::Null).await;
        assert_eq!(status, StatusCode::OK);
        if state["service_health"]["state"] == "running" { break state; }
        assert!(events.next().await.is_some(), "workbench service must start");
    };
    let mut plugins = fixture.kernel.snapshot(&fixture.addr).unwrap().plugins;
    assert_eq!(plugins.len(), 1);
    let registration = plugins[0].as_object_mut().unwrap();
    registration.remove("plugin_path");
    registration.remove("manifest_path");
    let footer = &registration["views"][0]["spec"]["footer"]["primary"]["action"];
    assert_eq!(footer["kind"], "run");
    fixture.kernel.dispatch(KernelCommand::RunPluginTool {
        addr: fixture.addr.clone(), op: OpId("workbench-run".into()), plugin: ID.into(),
        tool: footer["tool"].as_str().unwrap().into(),
        args: footer["args"].clone(), summary: footer["summary"].as_str().unwrap().into(),
    }).await.unwrap();
    loop {
        if let ServerEvent::RunState { phase, .. } = events.next().await.unwrap().ev {
            if phase == RunPhase::Done { break; }
            assert!(matches!(phase, RunPhase::Running | RunPhase::Parked), "{phase:?}");
        }
    }
    assert_eq!(model_calls.load(Ordering::Relaxed), 0);
    assert!(fixture.kernel.snapshot(&fixture.addr).unwrap().nodes.iter().any(|node|
        node.body.contains("Audio review completed")));
    fixture.kernel.shutdown().await;
    let rendered = format!("{}\n", serde_json::to_string_pretty(&json!({
        "plugin": plugins.remove(0), "view_state": view_state,
    })).unwrap());
    if let Some(dir) = std::env::var_os("VF_PLUGIN_FIXTURE_DIR") {
        std::fs::write(PathBuf::from(dir).join("workbench.json"), rendered).unwrap();
    } else {
        assert_eq!(rendered, include_str!("../../../web/fixtures/plugins/workbench.json"));
    }
}

#[test]
fn reference_manifests_use_spec_pages_and_host_gates() {
    use vf_harness::ext::manifest::Manifest;
    use vf_harness_proto::view::ViewKind;
    let studio = Manifest::parse(include_str!("../../../plugins/image-studio/plugin.toml")).unwrap();
    let home = Manifest::parse(include_str!("../../../plugins/home-assistant/plugin.toml")).unwrap();
    for plugin in [&studio, &home] {
        assert_eq!(plugin.views.len(), 3);
        assert!(plugin.views.iter().all(|view| view.kind == ViewKind::Spec && view.entrypoint.is_none()));
    }
    assert!(studio.capabilities.tools.iter().any(|tool| tool.confirm()));
    assert!(studio.capabilities.tools.iter().any(|tool| tool.costly()));
    assert_eq!(home.capabilities.tools[0].confirm_domains(), ["lock"]);
}

#[tokio::test(start_paused = true)]
async fn page_state_excludes_user_docs_and_receipt_cursor_covers_the_last_page() {
    let fx = Fixture::new(Scripted::default()).await;
    let workspace = fx.kernel.session_workspace(&fx.addr.session).unwrap();
    fx.kernel.plugin_documents(ID, Some(&workspace)).unwrap()
        .put("recipes", "portrait", None, json!({"guidance":6})).unwrap();
    fx.kernel.plugin_documents(ID, None).unwrap()
        .put("private", "sample", None, json!("private fixture")).unwrap();
    let (status, view) = fx.request("GET", "view-state", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(view["service_health"]["state"], "starting");
    assert_eq!(view["workspace_docs"]["recipes"]["portrait"]["value"]["guidance"], 6);
    assert!(!view.to_string().contains("private"));
    let (status, answer) = fx.ui("erase", "guard", json!({}), false).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(answer["reason"], "this action cannot be undone");
    assert_eq!(fx.ui("costly", "guard", json!({}), true).await.0, StatusCode::UNPROCESSABLE_ENTITY);

    let conn = rusqlite::Connection::open(fx.data.join("harness.sqlite")).unwrap();
    conn.execute("WITH RECURSIVE ids(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM ids WHERE i<70)
        INSERT INTO node (session_id,kind,created_ms) SELECT session.id,'tool_call',42 FROM ids JOIN session ON uid=?1",
        [&fx.addr.session]).unwrap();
    conn.execute("INSERT INTO plugin_receipt_index (call_node_id,plugin_id,tool_name,session_id,branch_id,status,created_ms)
        SELECT n.id,?1,'generate',n.session_id,'main','succeeded',42 FROM node n JOIN session s ON s.id=n.session_id
        WHERE s.uid=?2 AND n.kind='tool_call'", [ID, &fx.addr.session]).unwrap();
    let (_, first) = fx.request("GET", "receipts?limit=64", Value::Null).await;
    let first = first.as_array().unwrap();
    assert_eq!(first.len(), 64);
    let last = first.last().unwrap()["call_node_id"].as_i64().unwrap();
    let (_, rest) = fx.request("GET", &format!("receipts?limit=64&before_ms=42&before_node_id={last}"), Value::Null).await;
    let rest = rest.as_array().unwrap();
    assert_eq!(rest.len(), 6);
    assert_eq!(rest[0]["call_node_id"], last - 1);
    fx.kernel.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn coalescer_20hz_ui_call_d1_guard_and_m4_actuate_gates() {
    let (clock, held) = std::sync::mpsc::channel::<()>();
    let clock_guard = tokio::task::spawn_blocking(move || held.recv());
    let model = Scripted::default();
    let offered = model.offered.clone();
    let fx = Fixture::new(model).await;
    assert_eq!(fx.request("GET", "view-state", Value::Null).await.0, StatusCode::OK);
    let seq = || fx.count("harness.sqlite", "SELECT max(seq) FROM change_log");
    let before = seq();
    assert_eq!(fx.ui("publish", "unused", json!({}), false).await.1["content"], "published");
    assert_eq!(seq(), before);
    assert_eq!(fx.request("GET", "view-state", Value::Null).await.1["live_state"]["e1"], 100);

    let mut events = fx.kernel.subscribe(&fx.addr, Cursor::Live).unwrap();
    let started = tokio::time::Instant::now();
    assert_eq!(fx.ui("publish", "unused", json!({}), false).await.0, StatusCode::OK);
    assert!(started.elapsed() <= Duration::from_millis(10));
    tokio::time::advance(Duration::from_millis(50)).await;
    let mut observed = 0;
    loop {
        let event = events.next().await.unwrap();
        if let ServerEvent::PluginViewPatch(patch) = event.ev {
            observed += 1;
            assert!(observed <= 2);
            assert_eq!(event.seq, None);
            if !patch.live_state.is_empty() {
                assert_eq!(json!(patch.live_state), json!({"e0":198,"e1":199,"e2":200}));
                break;
            }
        }
    }
    assert_eq!(seq(), before);
    let (status, reply) = fx.ui("generate", "needs-run", json!({}), false).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(reply, json!({"code":"backend_task_requires_run","message":"long-running backend tasks must run through a session turn"}));
    assert_eq!(fx.count("harness.sqlite", "SELECT count(*) FROM backend_task"), 0);

    let cases = [
        json!({"entity_id":"lock.front","extra":"x".repeat(2048)}),
        json!({"entity_id":["light.hall","lock.front"]}),
        json!({"target":{"entity_id":["lock.back"]}}),
        json!({"domain":"light","entity_id":"lock.front"}),
        json!({}),
    ];
    for (i, args) in cases.iter().enumerate() {
        let (status, body) = fx.ui("ha_call_service", &format!("actuate-{i}"), args.clone(), false).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["code"], "confirm_required");
        let reason = if i < 3 { "lock always asks" } else { "target domain could not be verified, always asks" };
        assert_eq!(body["reason"], reason);
    }
    assert_eq!(fx.ui("inspect", "unused", json!({}), false).await.1["content"], "0");

    for (i, args) in cases.iter().enumerate() {
        let op = format!("actuate-{i}");
        let first = fx.ui("ha_call_service", &op, args.clone(), true).await;
        assert_eq!(first.0, StatusCode::OK);
        assert_eq!(first.1["content"], (i + 1).to_string());
        assert_eq!(fx.ui("ha_call_service", &op, args.clone(), true).await, first);
        fx.prompt(format!("agent-{i}"), args).await;
        loop {
            let event = events.next().await.unwrap();
            assert!(!matches!(event.ev, ServerEvent::RunState { phase: RunPhase::Done, .. }), "no device approval for {args}");
            if let ServerEvent::ApprovalRequested { approval, reason, args: got, session_rule, .. } = event.ev {
                assert_eq!(&got, args);
                assert!(session_rule.is_none());
                let expected = if i < 3 { "lock always asks" } else { "target domain could not be verified, always asks" };
                assert_eq!(reason.as_deref(), Some(expected));
                assert_eq!(event_reason(&fx.kernel, &fx.addr, approval.call_node_id), reason);
                fx.kernel.dispatch(KernelCommand::Resolve { approval, decision: ApprovalDecision::Deny }).await.unwrap();
                break;
            }
        }
        next_done(&mut events).await;
    }
    assert_eq!(fx.count("plugin_store.sqlite", "SELECT count(*) FROM plugin_ui_audit WHERE tool_name='ha_call_service'"), 5);
    fx.kernel.set_permission_mode(&fx.addr.session, PermissionMode::SandboxAuto).unwrap();
    fx.prompt("ordinary".into(), &json!({"entity_id":"light.office"})).await;
    loop {
        let ev = events.next().await.unwrap().ev;
        assert!(!matches!(ev, ServerEvent::RunState { phase: RunPhase::Done, .. }), "no ordinary device approval");
        if let ServerEvent::ApprovalRequested { approval, reason, session_rule, .. } = ev {
            assert!(reason.is_none());
            let rule = session_rule.unwrap();
            assert_eq!(rule.id, "actuate:fixture.panel:ha_call_service:light");
            assert_eq!(rule.label, "Allow ha_call_service on light.* in this session");
            fx.kernel.dispatch(KernelCommand::Resolve { approval, decision: ApprovalDecision::AllowSession }).await.unwrap();
            break;
        }
    }
    next_done(&mut events).await;
    assert_eq!(fx.ui("inspect", "unused", json!({}), false).await.1["content"], "6");
    assert_team_device_denied(&fx, &offered, vf_harness_proto::events::TeamPreset::WorkspaceWrite).await;
    let session = fx.kernel.list_sessions(&Default::default()).unwrap().sessions.into_iter()
        .find(|session| session.uid == fx.addr.session).unwrap();
    fx.kernel.update_session(&fx.addr.session, vf_harness::kernel::sessions::SessionUpdate {
        expected_meta_rev: session.meta_rev, archived: Some(true), title: None, force: false, cwd: None,
    }).unwrap();
    assert_eq!(fx.ui("generate", "archived", json!({}), false).await.1["code"], "session_archived");
    assert_eq!(fx.request("GET", "view-state", Value::Null).await.0, StatusCode::OK);
    fx.kernel.shutdown().await;
    drop(clock);
    assert!(clock_guard.await.unwrap().is_err());
}

#[tokio::test(start_paused = true)]
async fn full_team_hides_device_tools_and_refuses_direct_calls() {
    let model = Scripted::default();
    let offered = model.offered.clone();
    let fx = Fixture::with_full_team(model, true).await;
    assert_team_device_denied(&fx, &offered, vf_harness_proto::events::TeamPreset::Full).await;
    fx.kernel.shutdown().await;
}

async fn assert_team_device_denied(fx: &Fixture, offered: &Mutex<Vec<String>>, preset: vf_harness_proto::events::TeamPreset) {
    let team = fx.kernel.dispatch(KernelCommand::CreateTeam {
        op: OpId("device-team".into()), workspace: fx.kernel.session_workspace(&fx.addr.session).unwrap().display().to_string(),
        preset, brief: json!({"entity_id":"light.office"}).to_string(), selection: None, session_uid: None,
    }).await.unwrap().result.unwrap();
    let team_addr = SessionAddr { session: team["lead"].as_str().unwrap().into(), branch: "main".into() };
    next_done(&mut fx.kernel.subscribe(&team_addr, Cursor::After(0)).unwrap()).await;
    let offered = offered.lock().unwrap();
    assert!(offered.iter().any(|name| name == "inspect"));
    assert!(!offered.iter().any(|name| name == "ha_call_service"));
    assert!(fx.kernel.snapshot(&team_addr).unwrap().nodes.iter().any(|node|
        node.body.contains("Denied by policy (a team run cannot control devices)")));
}

fn event_reason(kernel: &SessionKernel, addr: &SessionAddr, call: i64) -> Option<String> {
    kernel.snapshot(addr).unwrap().approvals.into_iter().find(|view| view.approval.call_node_id == call).unwrap().reason
}

async fn next_done(events: &mut vf_harness::kernel::EventStream) {
    loop {
        match events.next().await.unwrap().ev {
            ServerEvent::RunState { phase: RunPhase::Done, .. } => return,
            ServerEvent::RunState { phase: RunPhase::Failed | RunPhase::Aborted | RunPhase::Interrupted | RunPhase::Fenced, .. } =>
                panic!("run ended before completing"),
            ServerEvent::Error { code, message, .. } => panic!("{code}: {message}"),
            _ => {}
        }
    }
}

#[tokio::test(start_paused = true)]
async fn m5_waiting_job_stages_and_generation_only_receipt_ms() {
    let cases = [
        ("queued", Some(3)), ("queued", Some(1)), ("loading_model", None),
        ("encoding_prompt", None), ("denoising", None), ("decoding_vae", None),
        ("upscaling", None), ("future_stage", None),
    ];
    for queued in [1200, 200, 0] {
        let (clock, held) = std::sync::mpsc::channel::<()>();
        let clock_guard = tokio::task::spawn_blocking(move || held.recv());
        let fx = Fixture::new(Scripted { queued, stages: Mutex::new(cases.iter().map(|(stage, pos)|
            json!({"stage":stage,"queue_position":pos,"step":if *stage == "denoising" { 12 } else { 50 },"total_steps":50})
        ).collect()), ..Scripted::default() }).await;
        let mut events = fx.kernel.subscribe(&fx.addr, Cursor::Live).unwrap();
        fx.prompt("image".into(), &json!({"generate":true})).await;
        for (stage, pos) in cases {
            loop {
                let ev = events.next().await.unwrap().ev;
                assert!(!matches!(ev, ServerEvent::RunState { phase: RunPhase::Done, .. }), "missing stage {stage}");
                if let ServerEvent::RunProgress { stage: RunProgressStage::WaitingJob {
                    backend_stage: Some(actual), queue_position, ..
                }, completed, total, detail, .. } = ev {
                    assert_eq!(actual, stage);
                    assert_eq!(queue_position, pos);
                    assert_eq!(completed, Some(if stage == "denoising" { 12 } else { 50 }));
                    assert_eq!(total, Some(50));
                    assert!(detail.is_none());
                    tokio::time::advance(Duration::from_millis(250)).await;
                    break;
                }
            }
        }
        next_done(&mut events).await;
        let result = fx.kernel.snapshot(&fx.addr).unwrap().nodes.into_iter()
            .find(|node| node.body.starts_with("Image generated.")).unwrap().body;
        let want = if queued > 1000 { "320 ms, queued 1200 ms" } else { "320 ms" };
        assert!(result.contains(want), "{result}");
        assert_eq!(result.contains(", queued "), queued > 1000);
        fx.kernel.shutdown().await;
        drop(clock);
        assert!(clock_guard.await.unwrap().is_err());
    }
}

const STUDIO: &str = "image-studio";
const HOME: &str = "home-assistant";

async fn reference_kernel() -> (tempfile::TempDir, SessionKernel, SessionAddr) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap().join("workspace");
    let data = dir.path().join("data");
    std::fs::create_dir(&data).unwrap();
    let trust = Arc::new(TrustStore::json_file(data.join("plugin-trust.json")).unwrap());
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../plugins");
    for (id, entry) in [(STUDIO, "worker.js"), (HOME, "service.js")] {
        let path = PathBuf::from(".vf/plugins").join(id);
        let target = root.join(&path);
        std::fs::create_dir_all(&target).unwrap();
        std::fs::copy(source.join(id).join("plugin.toml"), target.join("plugin.toml")).unwrap();
        let mut script = std::fs::read_to_string(source.join(id).join(entry)).unwrap();
        if id == HOME {
            // Fix the worker clock only here. The seed stays inside record retention on every host.
            script.insert_str(0, "Date.now = () => 4102444800000\n");
        }
        std::fs::write(target.join(entry), script).unwrap();
        let preview = PluginPreview::read(&root, &path).unwrap();
        trust.grant(&root, id, &preview.content_hash).unwrap();
    }
    let host = PluginHost::for_workspaces(trust).with_js_worker(env!("CARGO_BIN_EXE_vesperforge-harness"));
    let kernel = SessionKernel::start_with_plugin_host(KernelConfig {
        data_dir: data, model: Arc::new(Scripted::default()), streams: None, log_poll: None,
        registry: Arc::new(Registry::new(builtin::core_contributions(PermissionMode::FullAccess))),
    }, Arc::new(host)).unwrap();
    let addr = kernel.open(root, HostInjection::default()).await.unwrap();
    (dir, kernel, addr)
}

fn assert_reference_bindings(view: &Value, data: &Value, param: Option<&str>) {
    use vf_harness_proto::expr::{EvalBudget, EvalContext, TemplateSegment, eval_expr, eval_parsed, parse_template};
    use vf_harness_proto::view::view_text;

    fn check(value: &Value, ctx: &EvalContext<'_>) {
        let budget = EvalBudget::default();
        match value {
            Value::Object(object) if value["kind"] == "list" => {
                for (key, value) in object {
                    if !matches!(key.as_str(), "template" | "key" | "group_by") {
                        check(value, ctx);
                    }
                }
                let source = value["source"].as_str().unwrap();
                let rows = eval_expr(source, ctx, &budget).unwrap();
                for item in rows.as_array().unwrap() {
                    let row = EvalContext { item: Some(item), ..*ctx };
                    for key in ["key", "group_by", "template"] {
                        check(&value[key], &row);
                    }
                }
                if rows.as_array().unwrap().is_empty() {
                    assert!(value["empty"].as_str().is_some_and(|text| !text.is_empty()));
                }
            }
            Value::Object(object) => object.values().for_each(|value| check(value, ctx)),
            Value::Array(items) => items.iter().for_each(|value| check(value, ctx)),
            Value::String(text) if ["$doc.", "$item.", "$local."].iter().any(|root| text.contains(root)) => {
                let present = |value: Value| {
                    fn missing(value: &Value) -> bool {
                        match value {
                            Value::Null => true,
                            Value::Object(items) => items.values().any(missing),
                            Value::Array(items) => items.iter().any(missing),
                            _ => false,
                        }
                    }
                    assert!(!missing(&value), "{text}: {value} in {}", ctx.doc);
                };
                if text.contains('{') {
                    let template = text.replace("${", "{");
                    let template = template.replace('{', "${");
                    for segment in parse_template(&template, &budget).unwrap() {
                        if let TemplateSegment::Expr(expr) = segment {
                            present(eval_parsed(&expr, ctx, &budget).unwrap());
                        }
                    }
                    assert!(view_text(text, ctx).is_some(), "{text}");
                } else {
                    present(eval_expr(text, ctx, &budget).unwrap());
                }
            }
            _ => {}
        }
    }

    let mut doc = json!({});
    for (alias, source) in view["data"].as_object().into_iter().flatten() {
        let source = source.as_str().unwrap();
        doc[alias] = match source.split_once('.') {
            Some(("docs", key)) => data["workspace_docs"][key.strip_prefix("workspace.").unwrap()].clone(),
            Some(("state", key)) => data["live_state"][key].clone(),
            Some(("records", key)) => data["recent_records"][key].clone(),
            _ if source == "receipts" => data["recent_receipts"].clone(),
            _ => panic!("unknown fixture data source {source}"),
        };
    }
    if let Some(param) = param { doc[view["param"].as_str().unwrap()] = json!(param); }
    let ctx = EvalContext { doc: &doc, local: &json!({"value": 6}), item: None };
    assert!(view_text(view["title"].as_str().unwrap(), &ctx).is_some());
    check(&view["spec"], &ctx);
}

#[tokio::test]
async fn reference_plugins_match_canonical_fixture_and_bindings() {
    let (_dir, kernel, addr) = reference_kernel().await;
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    let mut states = serde_json::Map::new();
    for id in [STUDIO, HOME] {
        let state = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let state = kernel.plugin_view_state(&addr.session, id).await.unwrap();
                let seeded = if id == STUDIO {
                    state["workspace_docs"]["recipes"]["catalog"]["value"].as_array().is_some_and(|rows| rows.len() == 2)
                } else {
                    state["live_state"]["devices"].as_array().is_some_and(|rows| rows.len() == 5)
                        && state["recent_records"]["events"].as_array().is_some_and(|rows| rows.len() == 64)
                };
                if seeded && state["service_health"]["state"] == "running" { break state; }
                events.next().await.expect("reference plugin view event");
            }
        }).await.unwrap_or_else(|_| panic!("{id} did not publish its fixture state"));
        states.insert(id.into(), state);
    }
    let mut plugins = kernel.snapshot(&addr).unwrap().plugins;
    kernel.shutdown().await;
    plugins.sort_by(|a, b| a["plugin_id"].as_str().cmp(&b["plugin_id"].as_str()));
    assert_eq!(plugins.len(), 2);
    let images: Vec<_> = ["a1", "b2", "c3", "d4", "e5"].into_iter().enumerate().map(|(i, hash)| {
        json!({"call_node_id": 5 - i, "created_ms": 50 - i, "attachments": [{"blob_hash": hash.repeat(32)}]})
    }).collect();
    let overlays = json!({
        "gallery": {"recent_receipts": images},
        "gallery_empty": {"recent_receipts": []},
        "recipes_empty": {"workspace_docs": {"recipes": {"catalog": {"rev": 2, "value": []}}}},
        "offline": {"service_health": {"state": "starting"}},
        "isolated": {"service_health": {"state":"quarantined", "crash_count":5, "span_s":21,
            "reason":"service exited", "stderr":""}}
    });
    for plugin in &mut plugins {
        let id = plugin["plugin_id"].as_str().unwrap();
        for view in plugin["views"].as_array().unwrap() {
            let param = match view["id"].as_str().unwrap() {
                "recipe" => Some("portrait"),
                "device" => Some("lock.front_door"),
                _ => None,
            };
            let base = &states[id];
            assert_reference_bindings(view, base, param);
            let variants: &[&str] = match view["id"].as_str().unwrap() {
                "gallery" => &["gallery", "gallery_empty"],
                "recipes" => &["recipes_empty"],
                "devices" | "events" | "device" => &["offline", "isolated"],
                _ => &[],
            };
            for variant in variants {
                let mut data = base.clone();
                data.as_object_mut().unwrap().extend(overlays[variant].as_object().unwrap().clone());
                assert_reference_bindings(view, &data, param);
            }
        }
        // Keep the registration portable across workspaces.
        let entry = plugin.as_object_mut().unwrap();
        entry.remove("plugin_path");
        entry.remove("manifest_path");
    }
    let rendered = format!("{}\n", serde_json::to_string_pretty(&json!({
        "plugins": plugins, "view_state": states, "overlays": overlays
    })).unwrap());
    let fixture = "reference-plugins.json";
    if let Some(dir) = std::env::var_os("VF_PLUGIN_FIXTURE_DIR") {
        std::fs::write(PathBuf::from(dir).join(fixture), rendered).unwrap();
    } else {
        assert_eq!(rendered, include_str!("../../../web/fixtures/plugins/reference-plugins.json"), "{fixture}");
    }
}

#[tokio::test]
async fn image_studio_can_edit_and_rebuild_an_empty_catalog() {
    use vf_harness::kernel::plugin_views::UiCall;
    let (_dir, kernel, addr) = reference_kernel().await;
    let call = |tool: &str, op: &str, args, confirmed| {
        kernel.plugin_ui_call(addr.session.clone(), STUDIO.into(), UiCall {
            tool: format!("studio.{tool}"), op_id: op.into(), args, confirmed,
        })
    };
    let list = || async {
        let reply = call("list_recipes", "", json!({}), false).await.unwrap();
        assert_eq!(reply["is_error"], false);
        serde_json::from_str::<Value>(reply["content"].as_str().unwrap()).unwrap()
    };
    assert_eq!(list().await.as_array().unwrap().len(), 2);
    let created = call("create_recipe", "create", json!({"name":" Dusk "}), false).await.unwrap();
    let rows = list().await;
    let id = rows[0]["id"].as_str().unwrap();
    assert_eq!(created["content"], format!("Saved recipe Dusk with id {id}"));
    assert_eq!(rows[0], json!({"id":id,"name":"Dusk","prompt":"","guidance":6}));

    let edited = call("edit_recipe", "edit", json!({"id":id,"prompt":"Light through the window"}), false).await.unwrap();
    assert_eq!(edited["content"], "Saved recipe Dusk");
    assert_eq!(list().await[0], json!({"id":id,"name":"Dusk","prompt":"Light through the window","guidance":6}));
    let bad = call("edit_recipe", "invalid", json!({"id":id,"guidance":16}), false).await.unwrap();
    assert_eq!(bad, json!({"is_error":true,"content":"Guidance must be a number from 1 to 15"}));
    let unconfirmed = call("delete_recipe", "delete-dusk", json!({"id":id}), false).await.unwrap();
    assert_eq!(unconfirmed["reason"], "this action cannot be undone");
    for recipe in [id, "portrait", "coast"] {
        let deleted = call("delete_recipe", &format!("delete-{recipe}"), json!({"id":recipe}), true).await.unwrap();
        assert_eq!(deleted["is_error"], false);
    }
    assert_eq!(list().await, json!([]));
    call("create_recipe", "rebuild", json!({"name":"Dusk"}), false).await.unwrap();
    let rows = list().await;
    assert_eq!(rows.as_array().unwrap().len(), 1);
    assert_ne!(rows[0]["id"], id);
    kernel.shutdown().await;
}

#[test]
fn image_studio_recipe_replies_match_their_contract() {
    let runtime = rquickjs::Runtime::new().unwrap();
    let context = rquickjs::Context::full(&runtime).unwrap();
    let script = include_str!("../../../plugins/image-studio/worker.js");
    let cases = [
        ("list_recipes", json!({}), 0, "[]", false),
        ("create_recipe", json!({"name":"Dusk"}), 0, "Saved recipe Dusk with id recipe-2", false),
        ("edit_recipe", json!({"id":"recipe-2","prompt":"A quiet coast"}), 1, "Saved recipe Dusk", false),
        ("delete_recipe", json!({"id":"recipe-2"}), 0, "Deleted recipe Dusk", false),
        ("delete_recipe", json!({"id":"missing"}), 0, "No recipe has the id missing", true),
        ("create_recipe", json!({"name":"  "}), 0, "A recipe name is required", true),
        ("create_recipe", json!({"name":"x".repeat(81)}), 0, "A recipe name can have at most 80 characters", true),
        ("create_recipe", json!({"name":"Dusk","prompt":"x".repeat(2001)}), 0, "A prompt can have at most 2000 characters", true),
        ("create_recipe", json!({"name":"Dusk","guidance":16}), 0, "Guidance must be a number from 1 to 15", true),
        ("edit_recipe", json!({"id":"saved"}), 0, "Pass a name, a prompt or a guidance value to change", true),
        ("create_recipe", json!({"name":"Dusk"}), 2, "The recipes changed while saving. Try again.", true),
        ("create_recipe", json!({"name":"Dusk"}), 0, "The catalog holds 100 recipes. Delete one first.", true),
    ];
    context.with(|ctx| {
        ctx.eval::<(), _>(r#"
            const exports = {}
            const frames = []
            const host = { send: frame => frames.push(JSON.parse(frame)) }
            let catalog = { rev: 1, value: [] }
            function invoke(tool, args, conflicts) {
              exports.service({ id: 1, method: "tool.call", params: { name: "studio." + tool, args } })
              while (frames.length > 0) {
                const frame = frames.shift()
                if (!frame.method) return JSON.stringify(frame.result)
                if (frame.method === "docs.get") {
                  exports.service({ id: frame.id, result: catalog })
                } else if (frame.method === "docs.put") {
                  if (frame.params.expected_rev !== catalog.rev) throw new Error("unexpected revision")
                  if (conflicts > 0) {
                    conflicts--
                    catalog = { ...catalog, rev: catalog.rev + 1 }
                    exports.service({ id: frame.id, error: { message: "plugin document revision changed" } })
                  } else {
                    catalog = { rev: catalog.rev + 1, value: frame.params.value }
                    exports.service({ id: frame.id, result: catalog })
                  }
                } else throw new Error(frame.method)
              }
            }
        "#).unwrap();
        ctx.eval::<(), _>(script).unwrap();
        for (tool, args, conflicts, content, is_error) in cases {
            if args["id"] == "saved" {
                ctx.eval::<(), _>(r#"catalog.value = [{ id: "saved", name: "Saved", prompt: "", guidance: 6 }]"#).unwrap();
            }
            if content == "The catalog holds 100 recipes. Delete one first." {
                ctx.eval::<(), _>(r#"catalog.value = Array.from({ length: 100 }, (_, i) => ({ id: "saved-" + i }))"#).unwrap();
            }
            let rendered: String = ctx.eval(format!("invoke({tool:?}, {args}, {conflicts})")).unwrap();
            let reply = serde_json::from_str::<Value>(&rendered).unwrap();
            assert_eq!(reply, json!({"content":content,"is_error":is_error}), "{tool} {args}");
        }
    });
}

const BRIDGE_MANIFEST: &str = r#"
id = "bridge"
version = "1"
entry = "worker.js"
[capabilities]
slots = ["page"]
tasks = ["vf.image"]
tools = [
  { name = "bridge.rpc", class = "read", ui_only = true, description = "Call a fixture method.", parameters = { type = "object" } },
  { name = "bridge.generate", class = "write", costly = true, description = "Generate fixture images.", parameters = { type = "object" } },
]
[capabilities.docs]
user = ["subjects", "recipes"]
[service]
autostart = true
[[view]]
id = "gallery"
title = "Gallery"
data = { recipes = "docs.user.recipes", gallery = "receipts.media" }
[view.spec]
sections = [{ kind = "section", title = "Gallery" }]
"#;

const BRIDGE_WORKER: &str = r#"
let serial = 100
const waiting = new Map()
const send = frame => host.send(JSON.stringify({jsonrpc: "2.0", ...frame}))
exports.service = frame => {
    if (!frame.method) {
        const replyId = waiting.get(frame.id)
        waiting.delete(frame.id)
        send({id: replyId, result: {content: JSON.stringify(frame.error ?? frame.result)}})
        return
    }
    if (frame.method === "service.init" || frame.method === "service.ping") {
        send({id: frame.id, result: {ok: true}})
        return
    }
    if (frame.method === "service.shutdown") {
        send({id: frame.id, result: {ok: true}})
        return
    }
    const {name, args} = frame.params
    if (name === "bridge.rpc") {
        const id = serial++
        waiting.set(id, frame.id)
        send({id, method: args.method, params: args.params})
    } else if (name === "bridge.generate") {
        const items = Array.from({length: args.count}, (_, cell) => ({
            label: "Cell " + (cell + 1),
            request: args.input_blob ? {operation: "upscale"} : {prompt: "fixture"},
            input_blob: args.input_blob,
            provenance: {cell}
        }))
        send({id: frame.id, result: {content: "started", backend_task: {
            service: "vf.image", idempotency_key: args.key, endpoint_path: "/vf/v1/image-jobs",
            items, summary_header: "Fixture recipe"
        }}})
    }
}
"#;

async fn host_request(app: &axum::Router, method: &str, uri: &str, body: Value) -> (StatusCode, Value) {
    let response = route(app.clone(), Request::builder().method(method).uri(uri)
        .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await;
    let status = response.status();
    let body = to_bytes(response.into_body(), 2 * 1024 * 1024).await.unwrap();
    (status, if body.is_empty() { Value::Null } else { serde_json::from_slice(&body).unwrap() })
}

async fn bridge_rpc(app: &axum::Router, method: &str, params: Value) -> Value {
    let (status, reply) = host_request(app, "POST", "/v1/plugins/bridge/ui-call",
        json!({"tool":"bridge.rpc","op_id":"","args":{"method":method,"params":params}})).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["is_error"], false, "{reply}");
    serde_json::from_str(reply["content"].as_str().unwrap()).unwrap()
}

#[tokio::test(start_paused = true)]
async fn worker_receipt_queries_are_paginated_and_scoped() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let data = root.join("data");
    std::fs::create_dir(&data).unwrap();
    let trust = Arc::new(TrustStore::json_file(data.join("plugin-trust.json")).unwrap());
    let workspace = root.join("workspace");
    let other_workspace = root.join("other-workspace");
    let manifest = BRIDGE_MANIFEST.replace("user = [\"subjects\", \"recipes\"]", "workspace = [\"recipes\"]")
        .replace("docs.user.recipes", "docs.workspace.recipes");
    for (workspace, id) in [(&workspace, "bridge"), (&workspace, "other"), (&other_workspace, "bridge")] {
        let path = PathBuf::from(".vf/plugins").join(id);
        let target = workspace.join(&path);
        std::fs::create_dir_all(&target).unwrap();
        std::fs::write(target.join("plugin.toml"), manifest.replace("bridge", id)).unwrap();
        std::fs::write(target.join("worker.js"), BRIDGE_WORKER.replace("bridge", id)).unwrap();
        let preview = PluginPreview::read(workspace, &path).unwrap();
        trust.grant(workspace, id, &preview.content_hash).unwrap();
    }
    let host = PluginHost::for_workspaces(trust).with_js_worker(env!("CARGO_BIN_EXE_vesperforge-harness"));
    let kernel = SessionKernel::start_with_plugin_host(KernelConfig {
        data_dir: data, model: Arc::new(Scripted::default()), streams: None, log_poll: None,
        registry: Arc::new(Registry::new(builtin::core_contributions(PermissionMode::FullAccess))),
    }, Arc::new(host)).unwrap();
    let addr = kernel.open(workspace.clone(), HostInjection::default()).await.unwrap();
    let other_addr = kernel.open(other_workspace, HostInjection::default()).await.unwrap();
    let app = vf_harness::front::web::router(kernel.clone());

    let (clock, held) = std::sync::mpsc::channel::<()>();
    let clock_guard = tokio::task::spawn_blocking(move || held.recv());
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    for key in ["first", "second"] {
        kernel.dispatch(KernelCommand::RunPluginTool {
            addr: addr.clone(), op: OpId(key.into()), plugin: "bridge".into(), tool: "bridge.generate".into(),
            args: json!({"key":key,"count":1}), summary: "Generate fixture image".into(),
        }).await.unwrap();
        next_done(&mut events).await;
    }

    let call = |session: &str, plugin: &str, method: &str, params: Value| {
        let uri = format!("/v1/sessions/{session}/plugins/{plugin}/ui-call");
        let args = json!({"tool":format!("{plugin}.rpc"),"op_id":"","args":{"method":method,"params":params}});
        let app = &app;
        async move {
            let (status, reply) = host_request(app, "POST", &uri, args).await;
            assert_eq!(status, StatusCode::OK, "{reply}");
            assert_eq!(reply["is_error"], false, "{reply}");
            serde_json::from_str::<Value>(reply["content"].as_str().unwrap()).unwrap()
        }
    };
    let own = |method, params| call(&addr.session, "bridge", method, params);

    let first = own("receipts.list", json!({"with_attachments":true,"limit":1})).await;
    assert_eq!(first["receipts"].as_array().unwrap().len(), 1);
    let newest = &first["receipts"][0];
    assert_eq!(newest["attachments"][0]["meta"]["ordinal"], 2);
    let next = own("receipts.list", json!({
        "with_attachments": true, "limit": 1, "before_ms": newest["created_ms"], "before_node_id": newest["call_node_id"],
    })).await;
    assert_eq!(next["receipts"].as_array().unwrap().len(), 1);
    let oldest = &next["receipts"][0];
    assert_eq!(oldest["attachments"][0]["meta"]["ordinal"], 1);
    let hash = newest["attachments"][0]["blob_hash"].as_str().unwrap();

    for (selector, receipt) in [(json!({"ordinal":1}), oldest), (json!({"blob_hash":hash}), newest)] {
        let found = own("receipts.lookup", selector).await;
        assert_eq!(found, json!({
            "found": true, "receipt": receipt, "attachment": receipt["attachments"][0],
            "meta": receipt["attachments"][0]["meta"],
        }));
    }
    assert_eq!(own("blobs.pin", json!({"blob_hash":hash,"pinned":true})).await["pinned"], true);
    let pinned = own("receipts.lookup", json!({"ordinal":1})).await;
    assert_eq!(pinned["attachment"]["pinned"], true);
    assert_eq!(pinned["receipt"]["attachments"][0]["pinned"], true);
    assert_eq!(pinned["meta"], oldest["attachments"][0]["meta"]);
    assert_eq!(own("receipts.list", json!({"pinned_only":true})).await["receipts"].as_array().unwrap().len(), 2);

    for params in [json!({}), json!({"ordinal":1,"blob_hash":hash})] {
        assert_eq!(own("receipts.lookup", params).await["code"], -32602);
    }
    for (session, plugin) in [(&addr.session, "other"), (&other_addr.session, "bridge")] {
        for mut selector in [json!({"ordinal":1}), json!({"blob_hash":hash})] {
            selector["plugin_id"] = json!("bridge");
            selector["scope_root"] = json!(workspace);
            assert_eq!(call(session, plugin, "receipts.lookup", selector).await, json!({"found":false}));
        }
        assert_eq!(call(session, plugin, "receipts.list", json!({
            "with_attachments": true, "plugin_id": "bridge", "scope_root": workspace,
        })).await, json!({"receipts":[]}));
    }
    kernel.shutdown().await;
    drop(clock);
    assert!(clock_guard.await.unwrap().is_err());
}

#[test]
fn project_manifests_cannot_declare_or_link_user_documents_or_bind_settings() {
    use vf_harness::ext::manifest::Manifest;
    assert_eq!(Manifest::parse(BRIDGE_MANIFEST).unwrap_err().pointer, "/capabilities/docs/user");
    let binding = BRIDGE_MANIFEST.replace("user = [\"subjects\", \"recipes\"]", "workspace = [\"recipes\"]");
    assert_eq!(Manifest::parse(&binding).unwrap_err().pointer, "/view/0/data/recipes");
    let key = r#"
id = "example"
version = "1"
[capabilities]
commands = ["command"]
[[command]]
name = "command"
[[keybinding]]
chord = "Mod+,"
command = "command"
"#;
    assert_eq!(Manifest::parse(key).unwrap_err().pointer, "/keybinding/0/chord");
}

async fn direct_result(kernel: &SessionKernel, addr: &SessionAddr, events: &mut vf_harness::kernel::EventStream) {
    loop {
        match events.next().await.unwrap().ev {
            ServerEvent::ApprovalRequested { .. } => panic!("direct tool waited for another approval"),
            ServerEvent::RunState { phase: RunPhase::Done, .. } => break,
            ServerEvent::RunState { phase: RunPhase::Failed | RunPhase::Aborted | RunPhase::Interrupted | RunPhase::Fenced, .. } =>
                panic!("direct tool did not finish"),
            ServerEvent::Error { code, message, .. } => panic!("{code}: {message}"),
            _ => {}
        }
    }
    let last_result = kernel.snapshot(addr).unwrap().nodes.into_iter().rev()
        .find(|node| node.kind == vf_harness_proto::tree::NodeKind::ToolResult).unwrap();
    assert_eq!(last_result.meta.unwrap()["approval_source"], json!({"kind":"approved_once"}));
}

async fn media_patch(events: &mut vf_harness::kernel::EventStream, call_node: i64) -> vf_harness_proto::tree::PluginReceipt {
    tokio::time::advance(Duration::from_millis(50)).await;
    loop {
        if let ServerEvent::PluginViewPatch(patch) = events.next().await.unwrap().ev
            && let Some(receipt) = patch.media_receipts.into_iter().find(|receipt| receipt.call_node_id == call_node)
        {
            assert_eq!(patch.plugin_id, "bridge");
            assert!(patch.receipt_appended.is_empty());
            return receipt;
        }
    }
}

#[tokio::test(start_paused = true)]
async fn global_plugins_open_without_sessions_and_keep_one_service_scope() {
    const CHILD: &str = "VF_TEST_GLOBAL_PLUGIN_HOME";
    let Some(home) = std::env::var_os(CHILD).map(PathBuf::from) else {
        // Set the process-wide home only in this isolated test process.
        let dir = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "global_plugins_open_without_sessions_and_keep_one_service_scope", "--nocapture"])
            .env(CHILD, dir.path()).env("VESPERFORGE_HOME", dir.path())
            .output().unwrap();
        assert!(output.status.success(), "{}\n{}",
            String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    };
    let (clock, held) = std::sync::mpsc::channel::<()>();
    let clock_guard = tokio::task::spawn_blocking(move || held.recv());

    let install = |id: &str, manifest: &str, entry: &str, script: &str| {
        let path = home.join("plugins").join(id);
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("plugin.toml"), manifest).unwrap();
        std::fs::write(path.join(entry), script).unwrap();
    };
    let ha_manifest = include_str!("../../../plugins/home-assistant/plugin.toml").replace("autostart = false", "autostart = true");
    let ha_service = format!("Date.now = () => 4102444800000\n{}", include_str!("../../../plugins/home-assistant/service.js"));
    let model = Arc::new(Scripted::default());
    let data = home.join("state/harness");
    let registry = Arc::new(Registry::new(builtin::core_contributions(PermissionMode::SandboxAuto)));
    let kernel = SessionKernel::start_with_permission_mode(KernelConfig {
        data_dir: data.clone(), model: model.clone(), streams: None, log_poll: None,
        registry: registry.clone(),
    }, Some(PermissionMode::SandboxAuto)).unwrap();
    let app = vf_harness::front::web::router(kernel.clone());
    let (status, settings) = host_request(&app, "GET", "/v1/settings", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(settings["global_plugins"], json!([]));
    assert_eq!(settings["host"]["default_permission_mode"], "sandbox-auto");
    assert_eq!(host_request(&app, "POST", "/v1/settings", json!({"plugin_id":"missing","enabled":true})).await.0,
        StatusCode::NOT_FOUND);
    install("bridge", BRIDGE_MANIFEST, "worker.js", BRIDGE_WORKER);
    assert_eq!(host_request(&app, "POST", "/v1/plugins/bridge/reload", Value::Null).await.0, StatusCode::OK);
    assert_eq!(registry.published_global_plugin_ids(), ["bridge"]);
    install(HOME, &ha_manifest, "service.js", &ha_service);
    install("invalid", "id = not TOML", "worker.js", "");
    let (status, settings) = host_request(&app, "GET", "/v1/settings", Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{settings}");
    let plugins = settings["global_plugins"].as_array().unwrap();
    let entry = |id: &str| plugins.iter().find(|entry| entry["plugin_id"] == id).unwrap();
    assert!(entry("bridge")["content_hash"].is_string(), "{}", entry("bridge"));
    assert_eq!(entry(HOME)["origin"], "user_global");
    assert_eq!(entry(HOME)["enabled"], true);
    let hash = entry(HOME)["content_hash"].as_str().unwrap();
    assert_eq!(hash.len(), 64);
    assert_eq!(hash, PluginPreview::read(&home, &home.join("plugins/home-assistant")).unwrap().content_hash);
    assert!(entry("invalid")["content_hash"].is_null());
    assert!(entry("invalid")["diagnostic"].is_object());

    let no_sessions = kernel.list_sessions(&Default::default()).unwrap();
    assert!(no_sessions.sessions.is_empty());
    let ha_view = "/v1/plugins/home-assistant/view-state";
    assert_eq!(host_request(&app, "GET", ha_view, Value::Null).await.0, StatusCode::OK);
    let call_ha = |confirmed| host_request(&app, "POST", "/v1/plugins/home-assistant/ui-call",
        json!({"tool":"ha.set_device","op_id":"front-door","args":{"entity_id":"lock.front_door","on":false},"confirmed":confirmed}));
    assert_eq!(call_ha(false).await.0, StatusCode::CONFLICT);
    let result = call_ha(true).await;
    assert_eq!(result.0, StatusCode::OK, "{result:?}");
    assert_eq!(result.1["is_error"], false);
    assert_eq!(call_ha(true).await, result);
    let (_, view) = host_request(&app, "GET", ha_view, Value::Null).await;
    assert!(view["live_state"]["devices"].as_array().is_some_and(|rows| rows.len() == 5));
    assert!(view["recent_records"]["events"].as_array().is_some_and(|rows| !rows.is_empty()));
    assert_eq!(view["recent_ui_calls"][0]["op_id"], "front-door");
    let audit = rusqlite::Connection::open(data.join("plugin_store.sqlite")).unwrap();
    assert_eq!(audit.query_row(
        "SELECT count(*) FROM plugin_ui_audit WHERE plugin_id='home-assistant' AND scope_key='user' AND session_uid=''",
        [], |row| row.get::<_, i64>(0),
    ).unwrap(), 1);
    assert_eq!(audit.query_row("SELECT count(*) FROM plugin_setting WHERE plugin_id='missing'",
        [], |row| row.get::<_, i64>(0)).unwrap(), 0);
    drop(audit);

    let workspace = home.join("project");
    std::fs::create_dir_all(workspace.join(".vf")).unwrap();
    std::fs::write(workspace.join(".vf/plugin.toml"), "id = \"bridge\"\nversion = \"1\"\n").unwrap();
    let addr = kernel.open(workspace.clone(), HostInjection::default()).await.unwrap();
    kernel.refresh_workspace_plugins(&addr).await.unwrap();
    let shadow = kernel.snapshot(&addr).unwrap().plugins.into_iter().find(|plugin| plugin["plugin_id"] == "bridge").unwrap();
    assert_eq!(shadow["diagnostic"]["pointer"], "/id");
    assert_eq!(shadow["disabled"], true);
    let other = home.join("other-project");
    std::fs::create_dir_all(&other).unwrap();
    let direct_addr = kernel.open(other, HostInjection::default()).await.unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    let mut direct_events = kernel.subscribe(&direct_addr, Cursor::Live).unwrap();

    let ops = json!([
        {"op":"put","collection":"recipes","key":"snow","value":{"title":"Snow"}},
        {"op":"put","collection":"subjects","key":"fox","value":{"title":"Fox"}}
    ]);
    let committed = bridge_rpc(&app, "docs.batch", json!({"scope":"user","ops":ops})).await;
    assert_eq!(committed[0]["rev"], 1);
    assert_eq!(committed[1]["rev"], 1);
    let bad = bridge_rpc(&app, "docs.batch", json!({"scope":"user","ops":[ops[0],
        {"op":"delete","collection":"undeclared","key":"a","expected_rev":1}
    ]})).await;
    assert_eq!(bad["code"], -32600);
    tokio::time::advance(Duration::from_millis(50)).await;
    for stream in [&mut events, &mut direct_events] {
        loop {
            if let ServerEvent::PluginViewPatch(patch) = stream.next().await.unwrap().ev
                && !patch.user_docs.is_empty()
            {
                assert_eq!(patch.plugin_id, "bridge");
                assert_eq!(patch.user_docs["recipes"]["snow"].rev, 1);
                assert_eq!(patch.user_docs["subjects"]["fox"].rev, 1);
                break;
            }
        }
    }
    let gone = bridge_rpc(&app, "docs.delete", json!({"scope":"user","collection":"recipes","key":"snow","expected_rev":1})).await;
    assert_eq!(gone, json!({"rev":2,"value":null}));
    assert_eq!(bridge_rpc(&app, "docs.list", json!({"scope":"user","collection":"recipes"})).await, json!({}));
    assert_eq!(bridge_rpc(&app, "docs.put", json!({"scope":"user","collection":"recipes","key":"snow","value":true})).await["rev"], 3);
    let large = "a".repeat(200 * 1024);
    let wide = bridge_rpc(&app, "docs.batch", json!({"scope":"user","ops":[
        {"op":"put","collection":"recipes","key":"large","value":large},
        {"op":"put","collection":"subjects","key":"large","value":large}
    ]})).await;
    assert_eq!(wide[0]["value"].as_str().unwrap().len(), 200 * 1024);
    assert_eq!(wide[1]["value"].as_str().unwrap().len(), 200 * 1024);


    kernel.dispatch(KernelCommand::Prompt {
        addr: direct_addr.clone(), op: OpId("tools".into()), content: vec![ContentPart::Text { text: "Hello".into() }],
        expected_head: None, turn_key: None, plan_implement: false,
    }).await.unwrap();
    next_done(&mut direct_events).await;
    let offered = model.offered.lock().unwrap().clone();
    assert!(offered.iter().any(|name| name == "bridge.generate"));
    assert!(!offered.iter().any(|name| name == "bridge.rpc"));
    let catalog = bridge_rpc(&app, "vf.image.catalog", json!({"model":"image-model"})).await;
    assert_eq!(catalog["models"][0]["id"], "image-model");
    assert_eq!(catalog["loras"][0]["model"], "image-model");
    assert_eq!(bridge_rpc(&app, "vf.image.plan", json!({"request":{"prompt":"fixture"}})).await["peak_bytes"], 42);

    model.offered.lock().unwrap().clear();
    let run = |addr: &SessionAddr, key: &str, count: usize, input_blob: Option<&str>| KernelCommand::RunPluginTool {
        addr: addr.clone(), op: OpId(key.into()), plugin: "bridge".into(), tool: "bridge.generate".into(),
        args: json!({"key":key,"count":count,"input_blob":input_blob}), summary: "Generate fixture images".into(),
    };
    let first = run(&direct_addr, "batch", 16, None);
    let ack = kernel.dispatch(first.clone()).await.unwrap();
    assert!(ack.run.is_some());
    assert!(kernel.dispatch(first).await.unwrap().duplicate);
    direct_result(&kernel, &direct_addr, &mut direct_events).await;
    assert!(model.offered.lock().unwrap().is_empty(), "direct run called the model");
    {
        let submitted = model.submitted.lock().unwrap();
        assert_eq!(submitted.len(), 16);
        assert!(submitted.iter().all(|request| request["seed"].as_u64().is_some_and(|seed| seed < 1 << 53)));
        assert_eq!(submitted.iter().map(|request| request["idempotency_key"].as_str().unwrap())
            .collect::<std::collections::BTreeSet<_>>().len(), 16);
    }
    let path = format!("/v1/plugins/bridge/receipts?with_attachments=true&session={}", direct_addr.session);
    let (status, media) = host_request(&app, "GET", &path, Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{media}");
    let attachments = media[0]["attachments"].as_array().unwrap();
    assert_eq!(attachments.len(), 16);
    for (i, image) in attachments.iter().enumerate() {
        assert_eq!(image["meta"]["ordinal"], i + 1);
        assert_eq!(image["meta"]["provenance"]["cell"], i);
        assert_eq!(image["width"], 2);
        assert_eq!(image["height"], 3);
    }
    assert_eq!(media[0]["summary"]["args"]["count"], 16);
    assert_eq!(media[0]["summary"]["session_archived"], false);
    assert!(media[0]["summary"]["session_title"].is_string());
    let hash = attachments[0]["blob_hash"].as_str().unwrap();
    let plan = bridge_rpc(&app, "vf.image.plan", json!({"request":{"operation":"upscale"},"input_blob":hash})).await;
    assert!(plan["request"]["input"].as_str().unwrap().starts_with("data:image/gif;base64,"));
    let call = media[0]["call_node_id"].as_i64().unwrap();
    assert!(!media_patch(&mut direct_events, call).await.attachments[0].pinned);
    for pinned in [true, false] {
        assert_eq!(bridge_rpc(&app, "blobs.pin", json!({"blob_hash":hash,"pinned":pinned})).await["pinned"], pinned);
        assert_eq!(media_patch(&mut direct_events, call).await.attachments[0].pinned, pinned);
    }
    assert!(kernel.snapshot(&direct_addr).unwrap().nodes.iter().any(|node|
        node.body.starts_with("Fixture recipe\n#1 seed") && node.body.contains("\n#16 seed")));
    kernel.set_permission_mode(&direct_addr.session, PermissionMode::Ask).unwrap();
    kernel.dispatch(run(&direct_addr, "upscale", 1, Some(hash))).await.unwrap();
    direct_result(&kernel, &direct_addr, &mut direct_events).await;
    assert!(model.submitted.lock().unwrap().last().unwrap()["input"].as_str().unwrap().starts_with("data:image/gif;base64,"));
    model.stages.lock().unwrap().push_back(json!({"stage":"denoising","step":1,"total_steps":3}));
    kernel.dispatch(run(&direct_addr, "cancel-batch", 4, None)).await.unwrap();
    loop {
        if let ServerEvent::RunProgress { stage: RunProgressStage::WaitingJob { backend_stage: Some(stage), .. }, .. } =
            direct_events.next().await.unwrap().ev
        {
            assert_eq!(stage, "1/4 · denoising");
            break;
        }
    }
    kernel.dispatch(KernelCommand::Cancel { addr: direct_addr.clone() }).await.unwrap();
    loop {
        if let ServerEvent::RunState { phase, .. } = direct_events.next().await.unwrap().ev {
            assert_eq!(phase, RunPhase::Aborted);
            break;
        }
    }
    assert_eq!(model.submitted.lock().unwrap().len(), 18);
    kernel.set_permission_mode(&direct_addr.session, PermissionMode::Plan).unwrap();
    let before_plan = kernel.snapshot(&direct_addr).unwrap().nodes.len();
    assert_eq!(kernel.dispatch(run(&direct_addr, "plan", 1, None)).await.unwrap_err().code(), "plan_mode");
    assert_eq!(kernel.snapshot(&direct_addr).unwrap().nodes.len(), before_plan);

    let db = rusqlite::Connection::open(data.join("harness.sqlite")).unwrap();
    db.execute("WITH RECURSIVE ids(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM ids WHERE i<70)
        INSERT INTO node(session_id,kind,created_ms)
        SELECT session.id,'tool_call',9223372036854775000 FROM ids JOIN session ON uid=?1", [&direct_addr.session]).unwrap();
    db.execute("INSERT INTO plugin_receipt_index(call_node_id,plugin_id,tool_name,session_id,branch_id,status,created_ms)
        SELECT id,'bridge','edit',session_id,'main','done',created_ms FROM node WHERE created_ms=9223372036854775000", []).unwrap();
    drop(db);
    let (_, media) = host_request(&app, "GET", &path, Value::Null).await;
    assert_eq!(media.as_array().unwrap().len(), 2);
    let (_, view) = host_request(&app, "GET", "/v1/plugins/bridge/view-state", Value::Null).await;
    assert_eq!(view["recent_receipts"].as_array().unwrap().len(), 64);
    assert_eq!(view["recent_media_receipts"].as_array().unwrap().len(), 2);

    let sessions = kernel.list_sessions(&Default::default()).unwrap().sessions;
    let session = sessions.iter().find(|session| session.uid == direct_addr.session).unwrap();
    kernel.update_session(&direct_addr.session, vf_harness::kernel::sessions::SessionUpdate {
        expected_meta_rev: session.meta_rev, archived: Some(true), title: None, force: false, cwd: None,
    }).unwrap();
    assert_eq!(kernel.dispatch(run(&direct_addr, "archived", 1, None)).await.unwrap_err().code(), "session_archived");
    let team = kernel.dispatch(KernelCommand::CreateTeam {
        op: OpId("bridge-team".into()), workspace: workspace.display().to_string(),
        preset: vf_harness_proto::events::TeamPreset::WorkspaceWrite, brief: "Hello".into(), selection: None, session_uid: None,
    }).await.unwrap().result.unwrap();
    let team_addr = SessionAddr { session: team["lead"].as_str().unwrap().into(), branch: "main".into() };
    assert_eq!(kernel.dispatch(run(&team_addr, "team", 1, None)).await.unwrap_err().code(), "team_session");

    assert_eq!(host_request(&app, "POST", "/v1/settings", json!({"plugin_id":"bridge","enabled":false})).await.0,
        StatusCode::NO_CONTENT);
    assert_eq!(host_request(&app, "GET", "/v1/plugins/bridge/view-state", Value::Null).await.0, StatusCode::NOT_FOUND);
    assert_eq!(host_request(&app, "POST", "/v1/settings", json!({"plugin_id":"bridge","enabled":true})).await.0,
        StatusCode::NO_CONTENT);
    let cross_site = route(app.clone(), Request::builder().method("POST").uri("/v1/plugins/bridge/reload")
        .header("origin", "https://example.com").header("sec-fetch-site", "cross-site")
        .body(Body::empty()).unwrap()).await;
    assert_eq!(cross_site.status(), StatusCode::FORBIDDEN);
    assert_eq!(host_request(&app, "POST", "/v1/plugins/bridge/reload", Value::Null).await.0, StatusCode::OK);
    let health = registry.global_service_health(HOME).unwrap();
    assert_eq!(health.borrow().view(), vf_harness_proto::events::ServiceHealthView::Running);
    std::fs::remove_dir_all(home.join("plugins")).unwrap();
    let (status, settings) = host_request(&app, "GET", "/v1/settings", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(settings["global_plugins"], json!([]));
    assert!(registry.published_global_plugin_ids().is_empty());
    assert_eq!(health.borrow().view(), vf_harness_proto::events::ServiceHealthView::Stopped);
    kernel.shutdown().await;
    drop(clock);
    assert!(clock_guard.await.unwrap().is_err());
}
