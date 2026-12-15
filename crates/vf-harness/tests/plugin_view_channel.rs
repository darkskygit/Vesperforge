#![cfg(any(target_os = "linux", target_os = "macos"))]

mod support;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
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
user = ["private"]
[[capabilities.tools]]
name = "ha_call_service"
class = "actuate"
confirm_domains = ["lock"]
[[capabilities.tools]]
name = "inspect"
class = "read"
[[capabilities.tools]]
name = "publish"
class = "read"
[[capabilities.tools]]
name = "generate"
class = "write"
[[capabilities.tools]]
name = "costly"
class = "write"
costly = true
[[capabilities.tools]]
name = "erase"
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
    offered: Arc<Mutex<Vec<String>>>,
}

impl ImageBackend for &Scripted {
    fn endpoint(&self) -> &str { "fixture" }

    fn job<'a>(&'a self, action: ImageAction<'a>) -> BoxFuture<'a, Result<BackendJob, BackendError>> {
        Box::pin(async move {
            let value = match action {
                ImageAction::Submit(_) => json!({"id":"fixture","status":"queued"}),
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
        Box::pin(async { Ok(BackendImage { mime: "image/png".into(), bytes: b"fixture".to_vec() }) })
    }
}

impl Model for Scripted {
    fn family(&self) -> &str { "fixture" }

    fn image_backend(&self) -> Option<Box<dyn ImageBackend + '_>> { Some(Box::new(self)) }

    fn complete<'a>(&'a self, req: ModelRequest, _: &'a (dyn Fn(Delta) + Send + Sync))
        -> BoxFuture<'a, Result<ModelTurn, ModelError>>
    {
        Box::pin(async move {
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
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(workspace.join(".vf")).unwrap();
        std::fs::write(workspace.join(".vf/plugin.toml"), MANIFEST).unwrap();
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
    while !matches!(events.next().await.unwrap().ev, ServerEvent::RunState { phase: RunPhase::Done, .. }) {}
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
