#![cfg(unix)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::{Json, Router, routing::post};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use vf_harness::builtin::{
    self,
    guard::PermissionMode,
    mcp::{McpConfig, McpHandle},
};
use vf_harness::ext::{BoxFuture, Registry, ToolCtx, ToolOutput};
use vf_harness::ext::{reload::PluginHost, trust::TrustStore};
use vf_harness::front::acp;
use vf_harness::kernel::model::{Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq};
use vf_harness::kernel::{Cursor, HostInjection, KernelConfig, SessionKernel};
use vf_harness::sandbox::RunPolicy;
use vf_harness_proto::events::{ContentPart, KernelCommand, ServerEvent, TeamPreset};
use vf_harness_proto::ext::SandboxPolicy;
use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};

mod support;

const TOOL: &str = "mcp__local__echo";
const STUB: &str = r#"#!/bin/sh
set -eu
mode=$1
dir=$2
cd "$dir"
: > started
if [ "$mode" = proc ]; then
    mkfifo hold
    cat hold >&2 &
    descendant=$!
    printf '%s %s\n' "$$" "$descendant" > pids
fi
if [ "$mode" = secret ]; then
    if [ -z "${VF_HARNESS_API_KEY+x}${VF_HARNESS_TOKEN+x}${VF_SERVE_TOKEN+x}${VF_SERVE_API_KEY+x}" ]; then
        printf 'stripped' > credentials
    else
        printf 'inherited' > credentials
    fi
fi
result() {
    printf '{"jsonrpc":"2.0","id":%s,"result":%s}\n' "$1" "$2"
}
text() {
    printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"%s"}]}}\n' "$1" "$2"
}
while IFS= read -r line; do
    id=${line#*'"id":'}
    id=${id%%,*}
    case "$line" in
        *'"method":"initialize"'*)
            printf 'init\n' >> handshakes
            if [ "$mode" = recovery ]; then
                if [ ! -p cancel-ready ]; then mkfifo cancel-ready; fi
                dd if=/dev/zero bs=4096 count=32 2>/dev/null | tr '\000' x >&2
                printf '{"jsonrpc":"2.0","id":"server-1","method":"roots/list"}\n'
                IFS= read -r reverse
                case "$reverse" in
                    *'"code":-32601'*'"id":"server-1"'*) ;;
                    *) exit 6 ;;
                esac
                if [ -e crashed ] && [ ! -e failed-init ]; then
                    printf '%s\n' "$$" > failed-init
                    result "$id" '{"protocolVersion":"unsupported"}'
                    continue
                fi
            fi
            result "$id" '{"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"fixture","version":"1"}}'
            ;;
        *'"method":"tools/list"'*)
            case "$line" in
                *'"cursor":"more"'*) result "$id" '{"tools":[{"name":"other","inputSchema":{"type":"object"}}]}' ;;
                *)
                    if [ "$mode" = keys_a ]; then
                        result "$id" '{"tools":[{"name":"zeta","inputSchema":{"type":"object"}},{"name":"alpha","inputSchema":{"type":"object","properties":{"z":{"type":"string"},"a":{"type":"boolean"}}}}]}'
                    elif [ "$mode" = keys_b ]; then
                        result "$id" '{"tools":[{"name":"alpha","inputSchema":{"properties":{"a":{"type":"boolean"},"z":{"type":"string"}},"type":"object"}},{"name":"zeta","inputSchema":{"type":"object"}}]}'
                    elif [ "$mode" = scope ]; then
                        result "$id" '{"tools":[{"name":"scoped","inputSchema":{"type":"object"}}]}'
                    else
                        result "$id" '{"tools":[{"name":"echo","inputSchema":{"type":"object"}}],"nextCursor":"more"}'
                    fi
                    ;;
            esac
            ;;
        *'"method":"notifications/cancelled"'*)
            case "$line" in
                *'"requestId":'*)
                    canceled=${line##*'"requestId":'}
                    canceled=${canceled%%\}*}
                    test "$canceled" = "$waiting"
                    ;;
            esac
            ;;
        *'"method":"tools/call"'*)
            case "$mode" in
                parallel)
                    case "$line" in
                        *'"item":"first"'*) first=$id ;;
                        *'"item":"second"'*) second=$id ;;
                    esac
                    if [ -n "${first:-}" ] && [ -n "${second:-}" ]; then
                        text "$second" second
                        text "$first" first
                    fi
                    ;;
                ordered)
                    case "$line" in
                        *'"item":"first"'*) text "$id" first ;;
                        *'"item":"second"'*) text "$id" second ;;
                    esac
                    ;;
                secret)
                    case "$line" in
                        *'"fail":true'*)
                            printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32001,"message":"echo %s"}}\n' "$id" "$STUB_SECRET"
                            ;;
                        *) text "$id" "echo $PYTHONUNBUFFERED $LANG $STUB_SECRET" ;;
                    esac
                    ;;
                recovery)
                    case "$line" in
                        *'"hold":true'*)
                            waiting=$id
                            exec 3<>cancel-ready
                            printf 'ready\n' >&3
                            ;;
                        *'"check":true'*)
                            test "${canceled:-}" = "$waiting"
                            exec 3<&-
                            text "$id" canceled
                            ;;
                        *)
                            if [ ! -e crashed ]; then
                                : > crashed
                                exit 9
                            fi
                            text "$id" recovered
                            ;;
                    esac
                    ;;
                *) text "$id" ready ;;
            esac
            ;;
    esac
done
if [ "$mode" = proc ]; then
    kill -TERM "$descendant"
    wait "$descendant" || :
fi
"#;

struct Fixture {
    dir: tempfile::TempDir,
    script: PathBuf,
    work: PathBuf,
    home: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let work = root.join("work");
        let home = root.join("home");
        fs::create_dir(&work).unwrap();
        fs::create_dir(&home).unwrap();
        let script = root.join("stub.sh");
        support::write_executable(&script, STUB, 0o755);
        Self {
            dir,
            script,
            work,
            home,
        }
    }

    fn server(&self, mode: &str) -> Value {
        json!({"command":self.script,"args":[mode,self.home],"cwd":self.home})
    }

    fn config(&self, config: Value) -> PathBuf {
        let path = self.home.join("mcp.json");
        fs::write(&path, config.to_string()).unwrap();
        path
    }

    async fn install(&self, config: Value, mode: PermissionMode) -> (Arc<Registry>, McpHandle) {
        let cfg = McpConfig::load(Some(&self.config(config))).unwrap();
        let (registry, handle) = cfg.install(builtin::core_contributions(mode)).await;
        (Arc::new(registry), handle)
    }

    fn process(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_vesperforge-harness"));
        command
            .arg("acp")
            .current_dir(&self.work)
            .env("VESPERFORGE_HOME", &self.home)
            .stdin(Stdio::null())
            .kill_on_drop(true);
        command
    }

    fn kernel(&self, registry: Arc<Registry>, model: Arc<Script>, mode: PermissionMode) -> SessionKernel {
        SessionKernel::start_with_permission_mode(
            KernelConfig {
                data_dir: self.dir.path().join("kernel"),
                model,
                registry,
                streams: None,
                log_poll: None,
            },
            Some(mode),
        )
        .unwrap()
    }
}

#[derive(Default)]
struct Script(Mutex<Vec<ModelRequest>>);

impl Model for Script {
    fn family(&self) -> &str {
        "fixture"
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let call = |id: &str, name: &str, args| ToolCallReq {
                call_id: id.into(),
                name: name.into(),
                args,
                thought: None,
            };
            let mut turn = ModelTurn::default();
            if let Some(Message::User { text, .. }) = req.messages.last() {
                turn.tool_calls = if text == "parallel" {
                    vec![
                        call("first", TOOL, json!({"item":"first"})),
                        call("second", "mcp__local__other", json!({"item":"second"})),
                    ]
                } else if let Some(path) = text.strip_prefix("write ") {
                    vec![call("write", "write", json!({"path":path,"content":"fixture"}))]
                } else {
                    // A narrowed team can still name a hidden tool, which the guard must deny.
                    vec![call("echo", TOOL, json!({}))]
                };
            } else {
                turn.text = "done".into();
            }
            self.0.lock().unwrap().push(req);
            Ok(turn)
        })
    }
}

fn addr(session: &str) -> SessionAddr {
    SessionAddr {
        session: session.to_owned(),
        branch: "main".into(),
    }
}

async fn prompt(kernel: &SessionKernel, addr: &SessionAddr, text: &str) {
    kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId(format!("prompt-{text}")),
            content: vec![ContentPart::Text { text: text.into() }],
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
}

async fn settled(kernel: &SessionKernel, addr: &SessionAddr) -> (bool, Vec<String>) {
    let mut events = kernel.subscribe(addr, Cursor::Live).unwrap();
    bounded(async {
        loop {
            let snap = kernel.snapshot(addr).unwrap();
            if !snap.approvals.is_empty() {
                return (true, vec![]);
            }
            if snap.run.is_none() {
                return (
                    false,
                    snap.nodes
                        .into_iter()
                        .filter(|node| node.kind == NodeKind::ToolResult)
                        .map(|node| node.body)
                        .collect(),
                );
            }
            events.next().await.unwrap();
        }
    })
    .await
}

async fn bounded<T>(future: impl Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(30), future)
        .await
        .expect("fixture did not settle")
}

/// Reads one line from `fifo`. The stub holds the fifo open for reading and writing while it
/// writes the line, so this `open` never waits for a writer that has already closed.
async fn read_line(fifo: &Path) -> std::io::Result<String> {
    use tokio::io::AsyncBufReadExt;
    let mut reader = tokio::io::BufReader::new(tokio::fs::File::open(fifo).await?);
    let mut line = String::new();
    reader.read_line(&mut line).await?;
    Ok(line)
}

async fn call(registry: &Registry, workspace: &Path, args: Value) -> ToolOutput {
    let tool = registry
        .pin_for_workspace(&addr("fixture"), workspace, &Default::default())
        .tool(TOOL)
        .unwrap();
    bounded(tool.call(
        args,
        &ToolCtx {
            caller_env: None,
            workspace: workspace.into(),
            run: RunPolicy::HOST,
            session_uid: None,
        },
    ))
    .await
}

#[tokio::test]
async fn stdio_discovers_two_pages_and_orders_parallel_results() {
    let f = Fixture::new();
    let mode = PermissionMode::FullAccess;
    let (registry, handle) = f
        .install(json!({"mcpServers":{"local":f.server("parallel")}}), mode)
        .await;
    let (first, second) = tokio::join!(
        call(&registry, &f.work, json!({"item":"first"})),
        call(&registry, &f.work, json!({"item":"second"})),
    );
    assert_eq!((first.content.as_str(), second.content.as_str()), ("first", "second"));
    handle.shutdown().await;

    let (registry, handle) = f
        .install(json!({"mcpServers":{"local":f.server("ordered")}}), mode)
        .await;
    let model = Arc::new(Script::default());
    let kernel = f.kernel(registry, model.clone(), mode);
    let addr = kernel.open(f.work.clone(), HostInjection::default()).await.unwrap();
    prompt(&kernel, &addr, "parallel").await;
    assert_eq!(
        settled(&kernel, &addr).await,
        (false, vec!["first".into(), "second".into()])
    );
    let requests = model.0.lock().unwrap();
    let results: Vec<_> = requests
        .last()
        .unwrap()
        .messages
        .iter()
        .filter_map(|message| match message {
            Message::ToolResult {
                call_id,
                content,
                is_error: false,
            } => Some((call_id.as_str(), content.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(results, [("first", "first"), ("second", "second")]);
    drop(requests);
    handle.shutdown().await;
}

#[tokio::test]
async fn solo_approvals_and_team_presets_gate_stdio_tools() {
    let f = Fixture::new();
    let mode = PermissionMode::FullAccess;
    let (registry, handle) = f.install(json!({"mcpServers":{"local":f.server("plain")}}), mode).await;
    let model = Arc::new(Script::default());
    let kernel = f.kernel(registry.clone(), model.clone(), mode);
    for (mode, ask, text) in [
        (PermissionMode::Plan, false, "Denied by policy"),
        (PermissionMode::Ask, true, ""),
        (PermissionMode::SandboxAuto, true, ""),
        (PermissionMode::FullAccess, false, "ready"),
    ] {
        let addr = kernel.open(f.work.clone(), HostInjection::default()).await.unwrap();
        kernel.set_permission_mode(&addr.session, mode).unwrap();
        let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
        prompt(&kernel, &addr, "echo").await;
        if ask {
            bounded(async {
                while !matches!(events.next().await.unwrap().ev, ServerEvent::ApprovalRequested { .. }) {}
            })
            .await;
        } else {
            let (false, results) = settled(&kernel, &addr).await else {
                panic!("unexpected approval")
            };
            assert!(results[0].contains(text), "{mode:?}: {results:?}");
        }
    }
    let kernel = SessionKernel::start_with_plugin_host(
        KernelConfig {
            data_dir: f.dir.path().join("team-kernel"),
            model: model.clone(),
            registry,
            streams: None,
            log_poll: None,
        },
        Arc::new(PluginHost::new(
            Arc::new(TrustStore::default()),
            SandboxPolicy::danger_full_access(),
        )),
    )
    .unwrap();
    for (preset, visible) in [
        (TeamPreset::ReadOnly, false),
        (TeamPreset::WorkspaceWrite, false),
        (TeamPreset::Full, true),
    ] {
        model.0.lock().unwrap().clear();
        let created = kernel
            .dispatch(KernelCommand::CreateTeam {
                op: OpId(format!("{preset:?}")),
                workspace: f.work.to_str().unwrap().into(),
                preset,
                brief: "echo".into(),
                selection: None,
                session_uid: None,
                attachments: Vec::new(),
            })
            .await
            .unwrap()
            .result
            .unwrap();
        let lead = addr(created["lead"].as_str().unwrap());
        let (false, results) = settled(&kernel, &lead).await else {
            panic!("team asked for approval")
        };
        assert!(
            results[0].contains(if visible { "ready" } else { "Denied by policy" }),
            "{preset:?}: {results:?}"
        );
        assert_eq!(
            model.0.lock().unwrap()[0].tools.iter().any(|tool| tool.name == TOOL),
            visible
        );
    }
    handle.shutdown().await;
}

#[tokio::test]
async fn workspace_configs_never_launch_and_control_writes_ask() {
    let f = Fixture::new();
    for relative in [".mcp.json", ".vf/mcp.json", ".vesperforge/mcp.json"] {
        let path = f.work.join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, json!({"mcpServers":{"local":f.server("plain")}}).to_string()).unwrap();
    }
    let status = bounded(f.process().output()).await.unwrap();
    assert!(status.status.success(), "{status:?}");
    assert!(!f.home.join("started").exists());
    for name in ["missing.json", "invalid.json"] {
        let file = f.home.join(name);
        if name == "invalid.json" {
            fs::write(&file, b"{").unwrap();
        }
        assert_eq!(
            bounded(f.process().arg("--mcp-config").arg(&file).output())
                .await
                .unwrap()
                .status
                .code(),
            Some(2)
        );
    }
    let mode = PermissionMode::SandboxAuto;
    let (registry, handle) = f.install(json!({}), mode).await;
    let kernel = f.kernel(registry, Arc::new(Script::default()), mode);
    fs::create_dir(f.work.join("nested")).unwrap();
    for path in [".mcp.json", "nested/.mcp.json", ".vesperforge/x"] {
        let addr = kernel.open(f.work.clone(), HostInjection::default()).await.unwrap();
        prompt(&kernel, &addr, &format!("write {path}")).await;
        assert!(settled(&kernel, &addr).await.0, "{path}");
    }
    handle.shutdown().await;
}

#[tokio::test]
async fn scoped_services_shadow_global_and_a_failed_service_is_isolated() {
    let f = Fixture::new();
    let other = f.dir.path().join("other");
    fs::create_dir(&other).unwrap();
    let alias = f.dir.path().join("alias");
    std::os::unix::fs::symlink(&f.work, &alias).unwrap();
    let missing = f.dir.path().join("deleted");
    let mode = PermissionMode::FullAccess;
    let (registry, handle) = f
        .install(
            json!({
                "mcpServers":{"local":f.server("plain"),"bad":{"command":f.home.join("missing-binary")},
                    "off":{"command":"/no/such/file","disabled":true}},
                "workspaces":{
                    f.work.to_str().unwrap():{"mcpServers":{"local":f.server("scope")}},
                    alias.to_str().unwrap():{"mcpServers":{"alias":f.server("plain")}},
                    missing.to_str().unwrap():{"mcpServers":{"deleted":f.server("plain")}}
                }
            }),
            mode,
        )
        .await;
    let scoped = registry.pin_for_workspace(&addr("fixture"), &f.work, &Default::default());
    assert!(scoped.tool("mcp__local__scoped").is_some());
    assert!(scoped.tool("mcp__alias__echo").is_some());
    assert!(scoped.tool("mcp__deleted__echo").is_none());
    assert!(scoped.tool(TOOL).is_none());
    assert!(
        registry
            .pin_for_workspace(&addr("fixture"), &other, &Default::default())
            .tool("mcp__local__scoped")
            .is_none()
    );
    assert_eq!(call(&registry, &other, json!({})).await.content, "ready");
    handle.shutdown().await;
}

#[tokio::test]
async fn stdio_strips_host_credentials_and_scrubs_service_secrets() {
    let f = Fixture::new();
    let mut server = f.server("secret");
    server["env"] = json!({"PYTHONUNBUFFERED":"1","LANG":"C","STUB_SECRET":"fixture-private-value"});
    let config = json!({"mcpServers":{"local":server}});
    f.config(config.clone());
    let mut process = f.process();
    for key in [
        "VF_HARNESS_API_KEY",
        "VF_HARNESS_TOKEN",
        "VF_SERVE_TOKEN",
        "VF_SERVE_API_KEY",
    ] {
        process.env(key, "fixture-host-credential");
    }
    let result = bounded(process.output()).await.unwrap();
    assert!(result.status.success(), "{result:?}");
    assert!(result.stdout.is_empty(), "{result:?}");
    assert_eq!(fs::read_to_string(f.home.join("credentials")).unwrap(), "stripped");
    let (registry, handle) = f.install(config, PermissionMode::FullAccess).await;
    assert_eq!(call(&registry, &f.work, json!({})).await.content, "echo 1 C [redacted]");
    let error = call(&registry, &f.work, json!({"fail":true})).await;
    assert!(error.is_error);
    assert_eq!(error.content, "MCP JSON-RPC error -32001: echo [redacted]");
    handle.shutdown().await;
}

#[tokio::test]
async fn stderr_flood_reverse_request_and_crash_do_not_deadlock_the_client() {
    let f = Fixture::new();
    let (registry, handle) = f
        .install(
            json!({"mcpServers":{"local":f.server("recovery")}}),
            PermissionMode::FullAccess,
        )
        .await;
    let fifo = f.home.join("cancel-ready");

    {
        let pending = call(&registry, &f.work, json!({"hold":true}));
        tokio::pin!(pending);
        tokio::select! {
            ready = bounded(read_line(&fifo)) => assert_eq!(ready.unwrap(), "ready\n"),
            result = &mut pending => panic!("held request returned: {result:?}"),
        }
    }
    assert_eq!(
        call(&registry, &f.work, json!({"check":true})).await.content,
        "canceled"
    );
    assert!(call(&registry, &f.work, json!({})).await.is_error);
    assert_eq!(fs::read_to_string(f.home.join("handshakes")).unwrap(), "init\n");
    let rejected = call(&registry, &f.work, json!({})).await;
    assert!(rejected.is_error);
    assert_eq!(rejected.content, "unsupported protocol version");
    let pid: i32 = fs::read_to_string(f.home.join("failed-init"))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert!(pid > 1);
    // SAFETY: Signal zero only checks the positive PID from this test's failed handshake.
    assert_eq!(unsafe { libc::kill(pid, 0) }, -1);
    assert_eq!(std::io::Error::last_os_error().raw_os_error(), Some(libc::ESRCH));
    assert_eq!(call(&registry, &f.work, json!({})).await.content, "recovered");
    assert_eq!(
        fs::read_to_string(f.home.join("handshakes")).unwrap(),
        "init\ninit\ninit\n"
    );
    handle.shutdown().await;
}

#[tokio::test]
async fn shutdown_reaps_the_stdio_process_and_its_descendant() {
    let f = Fixture::new();
    let (_, handle) = f
        .install(
            json!({"mcpServers":{"local":f.server("proc")}}),
            PermissionMode::FullAccess,
        )
        .await;
    let pids = fs::read_to_string(f.home.join("pids")).unwrap();
    let pids: Vec<i32> = pids.split_whitespace().map(|pid| pid.parse().unwrap()).collect();
    assert_eq!(pids.len(), 2);
    assert_ne!(pids[0], pids[1]);
    for &pid in &pids {
        assert!(pid > 1);
        // SAFETY: Both positive PIDs came from the test's own process fixture.
        assert_eq!(unsafe { libc::getpgid(pid) }, pids[0]);
    }
    bounded(handle.shutdown()).await;
    for pid in pids {
        assert!(pid > 1);
        // SAFETY: Signal zero only checks the recorded positive PID from this test.
        assert_eq!(unsafe { libc::kill(pid, 0) }, -1);
        assert_eq!(std::io::Error::last_os_error().raw_os_error(), Some(libc::ESRCH));
    }
}

#[tokio::test]
async fn acp_can_mount_a_session_tool_over_the_user_default() {
    let f = Fixture::new();
    let mode = PermissionMode::FullAccess;
    let (registry, handle) = f.install(json!({"mcpServers":{"local":f.server("plain")}}), mode).await;
    let kernel = f.kernel(registry.clone(), Arc::new(Script::default()), mode);
    let router = Router::new().route("/mcp", post(|Json(req): Json<Value>| async move {
        if req["method"] == "notifications/initialized" {
            return (axum::http::StatusCode::ACCEPTED, Json(Value::Null));
        }
        let result = match req["method"].as_str().unwrap() {
            "initialize" => json!({"protocolVersion":"2025-11-25"}),
            "tools/list" => json!({"tools":[{"name":"echo","description":"session override","inputSchema":{"type":"object"}}]}),
            "tools/call" => json!({"content":[{"type":"text","text":"session result"}]}),
            other => panic!("unexpected MCP method {other}"),
        };
        (axum::http::StatusCode::OK, Json(json!({"jsonrpc":"2.0","id":req["id"],"result":result})))
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/mcp", listener.local_addr().unwrap());
    let http = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let (mut req, input) = tokio::io::duplex(8192);
    let (output, res) = tokio::io::duplex(8192);
    let task = tokio::spawn(acp::serve(kernel.clone(), BufReader::new(input), output));
    let mut lines = BufReader::new(res).lines();
    for (id, method, params) in [
        (1, "initialize", json!({"protocolVersion":1,"clientCapabilities":{}})),
        (
            2,
            "session/new",
            json!({"cwd":f.work,"mcpServers":[{"type":"http","name":"local","url":url}]}),
        ),
    ] {
        req.write_all(
            format!("{}\n", json!({"jsonrpc":"2.0","id":id,"method":method,"params":params})).as_bytes(),
        )
        .await
        .unwrap();
        let res: Value = serde_json::from_str(&bounded(lines.next_line()).await.unwrap().unwrap()).unwrap();
        assert!(res.get("error").is_none(), "{res}");
        if id == 2 {
            let session = res["result"]["sessionId"].as_str().unwrap();
            let tool = registry.pin(&addr(session)).tool(TOOL).unwrap();
            assert_eq!(tool.spec().description, "session override");
            assert_eq!(
                bounded(tool.call(
                    json!({}),
                    &ToolCtx {
                        caller_env: None,
                        workspace: f.work.clone(),
                        run: RunPolicy::HOST,
                        session_uid: None,
                    }
                ))
                .await
                .content,
                "session result"
            );
        }
    }
    drop(req);
    bounded(task).await.unwrap().unwrap();
    http.abort();
    let _ = http.await;
    assert_eq!(call(&registry, &f.work, json!({})).await.content, "ready");
    handle.shutdown().await;
}

#[tokio::test]
async fn discovery_canonicalizes_remote_tool_and_schema_order() {
    let fixture = Fixture::new();
    let addr = SessionAddr { session: "fixture".into(), branch: "main".into() };
    let mut bytes = Vec::new();
    for mode in ["keys_a", "keys_b"] {
        let (registry, handle) = fixture.install(
            json!({"mcpServers":{"local":fixture.server(mode)}}), PermissionMode::Ask,
        ).await;
        let tools: Vec<_> = registry.pin(&addr).tools().into_iter()
            .filter(|tool| tool.name.starts_with("mcp__local__")).collect();
        assert_eq!(tools.iter().map(|tool| tool.name.as_str()).collect::<Vec<_>>(),
            ["mcp__local__alpha", "mcp__local__zeta"]);
        let schemas: Vec<_> = tools.iter().map(|tool| (&tool.name, &tool.parameters)).collect();
        bytes.push(serde_json::to_vec(&schemas).unwrap());
        handle.shutdown().await;
    }
    assert_eq!(bytes[0], bytes[1]);
}
