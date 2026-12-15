//! Plan mode keeps a session to reads, sandbox auto runs only what the OS sandbox confines,
//! `ask_user` never leaves a run waiting where nobody can answer, and `update_plan` keeps the
//! plan of each path.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rusqlite::{OptionalExtension, params};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use vf_harness::builtin::{self, guard::PermissionMode, tools::core_tools_with_sandbox_backend};
use vf_harness::ext::{
    BoxFuture, Contribution, GuardInput, Item, Origin, Registry, Tool, ToolCtx, ToolDecision,
    ToolGuard, ToolOutput, ToolSpec,
};
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use vf_harness::kernel::sessions::{SessionQuery, SessionStatus, SessionUpdate};
use vf_harness::kernel::{
    Cursor, EventStream, HostInjection, KernelConfig, KernelError, PathSnapshot, SessionKernel, db,
};
use vf_harness::sandbox::{
    SandboxBackend, SandboxError, SandboxKind, SandboxMode, SandboxPolicy, SandboxedCommand,
    default_backend,
};
use vf_harness_proto::events::{
    ApprovalDecision, ApprovalId, ContentPart, KernelCommand, RunPhase, ServerEvent, TeamPreset,
    WaitFor, WaitKind,
};
use vf_harness_proto::plan::{AskUserAnswer, PlanStatus};
use vf_harness_proto::tree::{ExecClass, NodeKind, OpId, SessionAddr};

mod support;

const UNAVAILABLE: &str =
    "ask_user is unavailable in team or non-interactive runs. State your assumptions and continue.";

/// Answers the latest user text `call <tool> <json args>` with that one call and anything else,
/// a tool result included, with `done`.
struct Script;

fn wanted_call(req: &ModelRequest) -> Option<ToolCallReq> {
    let Some(Message::User { text, .. }) = req.messages.last() else {
        return None;
    };
    let rest = &text[text.find("call ")? + 5..];
    let (name, args) = rest.split_once(' ').unwrap_or((rest, "{}"));
    Some(ToolCallReq {
        call_id: "call".into(),
        name: name.trim().into(),
        args: serde_json::from_str(args.trim()).expect("script arguments are JSON"),
        thought: None,
    })
}

impl Model for Script {
    fn family(&self) -> &str {
        "script"
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let mut turn = ModelTurn::default();
            match wanted_call(&req) {
                Some(call) => turn.tool_calls = vec![call],
                None => turn.text = "done".into(),
            }
            Ok(turn)
        })
    }
}

/// A session tool of class `class` that leaves `<name>.ran` in the workspace when it runs.
struct Marker(ToolSpec);

impl Marker {
    fn contribution(name: &str, class: ExecClass) -> Contribution {
        Contribution {
            origin: Origin::Session,
            plugin_id: format!("host.{name}"),
            order: 0,
            item: Item::Tool(Arc::new(Self(ToolSpec {
                name: name.to_owned(),
                description: "fixture".to_owned(),
                parameters: json!({"type": "object"}),
                class,
            }))),
        }
    }
}

impl Tool for Marker {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, _: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            std::fs::write(ctx.workspace.join(format!("{}.ran", self.0.name)), "").unwrap();
            ToolOutput::ok("ran")
        })
    }
}

/// A shell backend that records each policy it is asked for and has no sandbox to give.
#[derive(Default)]
struct NoSandbox(Mutex<Vec<SandboxPolicy>>);

impl SandboxBackend for NoSandbox {
    fn kind(&self) -> SandboxKind {
        SandboxKind::LandlockSeccomp
    }

    fn is_available(&self) -> bool {
        false
    }

    fn prepare(
        &self,
        _: &Path,
        _: &[String],
        _: &Path,
        _: &[&str],
        policy: &SandboxPolicy,
    ) -> Result<SandboxedCommand, SandboxError> {
        self.0.lock().unwrap().push(policy.clone());
        Err(SandboxError::Unavailable("Landlock ABI 0".into()))
    }
}

/// What a prompt led to.
#[derive(Debug)]
enum Step {
    Approval(ApprovalId),
    Question(i64, String),
    Ended(RunPhase),
}

async fn next_step(events: &mut EventStream) -> Step {
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let env = events.next().await.expect("event stream closed");
            match env.ev {
                ServerEvent::ApprovalRequested { approval, .. } => return Step::Approval(approval),
                ServerEvent::UserQuestionRequested { request, .. } => {
                    return Step::Question(request.call_node_id, request.fingerprint);
                }
                ServerEvent::RunState { phase, .. }
                    if !matches!(phase, RunPhase::Running | RunPhase::Parked) =>
                {
                    return Step::Ended(phase);
                }
                _ => {}
            }
        }
    })
    .await
    .expect("the run neither asked nor ended")
}

struct Session {
    addr: SessionAddr,
    events: EventStream,
    ops: usize,
}

impl Session {
    async fn open(kernel: &SessionKernel, workspace: &Path, tools: Vec<Contribution>) -> Self {
        let addr = kernel
            .open(
                workspace.to_path_buf(),
                HostInjection {
                    caller_env: None,
                    system_prompt: None,
                    contributions: tools,
                },
            )
            .await
            .unwrap();
        let events = kernel.subscribe(&addr, Cursor::Live).unwrap();
        Self {
            addr,
            events,
            ops: 0,
        }
    }

    async fn send(&mut self, kernel: &SessionKernel, text: &str, plan_implement: bool) -> Step {
        self.ops += 1;
        kernel
            .dispatch(KernelCommand::Prompt {
                addr: self.addr.clone(),
                op: OpId(format!("prompt-{}", self.ops)),
                content: vec![ContentPart::Text { text: text.into() }],
                expected_head: None,
                turn_key: None,
                plan_implement,
            })
            .await
            .unwrap();
        next_step(&mut self.events).await
    }

    async fn call(&mut self, kernel: &SessionKernel, tool: &str, args: Value) -> Step {
        self.send(kernel, &format!("call {tool} {args}"), false).await
    }

    fn snapshot(&self, kernel: &SessionKernel) -> PathSnapshot {
        kernel.snapshot(&self.addr).unwrap()
    }

    /// The body and meta of the latest tool result on the path.
    fn last_result(&self, kernel: &SessionKernel) -> (String, Value) {
        let nodes = self.snapshot(kernel).nodes;
        let result = nodes
            .iter()
            .rev()
            .find(|node| node.kind == NodeKind::ToolResult)
            .expect("a tool result");
        (result.body.clone(), result.meta.clone().unwrap_or_default())
    }
}

fn workspace(dir: &Path) -> PathBuf {
    let workspace = dir.join("workspace");
    std::fs::create_dir_all(workspace.join("src")).unwrap();
    std::fs::write(workspace.join("src/a.txt"), "before").unwrap();
    workspace
}

/// Every tool call on the path has a result, as a model request needs.
fn assert_no_orphan_calls(snap: &PathSnapshot) {
    for call in snap.nodes.iter().filter(|node| node.kind == NodeKind::ToolCall) {
        assert!(
            snap.nodes.iter().any(|node| {
                node.call_node_id == Some(call.id)
                    && matches!(node.kind, NodeKind::ToolResult | NodeKind::SkippedToolResult)
            }),
            "call {} has no result",
            call.id
        );
    }
}

fn ask_args() -> Value {
    json!({
        "question": "Which store?",
        "options": [
            {"id": "pg", "label": "Postgres", "recommended": true},
            {"id": "lite", "label": "SQLite"},
        ],
        "allow_custom": true,
    })
}

const OLD_SESSION: &str = "CREATE TABLE session (
    id              INTEGER PRIMARY KEY,
    uid             TEXT NOT NULL UNIQUE,
    workspace_root  TEXT NOT NULL,
    title           TEXT NOT NULL DEFAULT '',
    active_branch   TEXT NOT NULL DEFAULT 'main',
    created_ms      INTEGER NOT NULL,
    archived        INTEGER NOT NULL DEFAULT 0,
    meta_rev        INTEGER NOT NULL DEFAULT 0,
    title_source    TEXT NOT NULL DEFAULT 'empty' CHECK (title_source IN ('empty', 'generated', 'agent', 'user')),
    title_attempted INTEGER NOT NULL DEFAULT 0,
    permission_mode TEXT CHECK (permission_mode IN ('ask', 'full-access'))
) STRICT";

fn session_triggers(conn: &rusqlite::Connection) -> Vec<String> {
    let mut stmt = conn
        .prepare(
            "SELECT name FROM sqlite_schema WHERE type = 'trigger' AND tbl_name = 'session'
             ORDER BY name",
        )
        .unwrap();
    stmt.query_map([], |row| row.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_older_session_table_takes_plan_mode_without_losing_rows() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = workspace(dir.path());
    let data = dir.path().join("data");
    let kernel = builtin::start_kernel(data.clone(), Arc::new(Script), PermissionMode::Ask, None)
        .unwrap();
    let mut session = Session::open(&kernel, &workspace, Vec::new()).await;
    assert!(matches!(
        session.send(&kernel, "hello", false).await,
        Step::Ended(RunPhase::Done)
    ));
    let before = session.snapshot(&kernel);
    drop(session);
    drop(kernel);

    // Put back the session table of an older build, with its fixed mode check and a mode set.
    let conn = db::open(&data.join("harness.sqlite")).unwrap();
    let triggers = session_triggers(&conn);
    assert!(!triggers.is_empty());
    conn.execute_batch(&format!(
        "PRAGMA foreign_keys = OFF;
         PRAGMA legacy_alter_table = ON;
         BEGIN;
         ALTER TABLE session RENAME TO new_session;
         {OLD_SESSION};
         INSERT INTO session SELECT id, uid, workspace_root, title, active_branch, created_ms,
             archived, meta_rev, title_source, title_attempted, 'full-access' FROM new_session;
         DROP TABLE new_session;
         COMMIT;
         PRAGMA legacy_alter_table = OFF;
         PRAGMA foreign_keys = ON;"
    ))
    .unwrap();
    assert!(
        conn.execute("UPDATE session SET permission_mode = 'plan'", [])
            .is_err(),
        "the older check refuses plan mode"
    );
    drop(conn);

    let kernel = builtin::start_kernel(data.clone(), Arc::new(Script), PermissionMode::Ask, None)
        .unwrap();
    let addr = before.addr.clone();
    let after = kernel.snapshot(&addr).unwrap();
    assert_eq!(after.nodes, before.nodes, "the path survives the move");
    assert_eq!(after.permissions.unwrap().mode, PermissionMode::FullAccess);
    assert_eq!(
        kernel
            .set_permission_mode(&addr.session, PermissionMode::Plan)
            .unwrap(),
        PermissionMode::Plan
    );
    let permissions = kernel.snapshot(&addr).unwrap().permissions.unwrap();
    assert_eq!(permissions.mode, PermissionMode::Plan);
    assert_eq!(permissions.pre_plan_mode, Some(PermissionMode::FullAccess));
    kernel
        .set_permission_mode(&addr.session, PermissionMode::Plan)
        .unwrap();
    assert_eq!(
        kernel.snapshot(&addr).unwrap().permissions.unwrap().pre_plan_mode,
        Some(PermissionMode::FullAccess),
        "switching to plan mode again keeps the mode to go back to"
    );
    drop(kernel);

    let conn = db::open(&data.join("harness.sqlite")).unwrap();
    assert_eq!(session_triggers(&conn), triggers, "the member triggers came back");
    conn.execute("UPDATE session SET permission_mode = 'plan'", [])
        .unwrap();
    assert!(
        conn.execute("UPDATE session SET pre_plan_mode = 'plan'", [])
            .is_err(),
        "plan mode never returns to itself"
    );
    let broken: Option<String> = conn
        .query_row("PRAGMA foreign_key_check", [], |row| row.get(0))
        .optional()
        .unwrap();
    assert_eq!(broken, None);
    let branches: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM branch b JOIN session s ON s.id = b.session_id WHERE s.uid = ?1",
            params![addr.session],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(branches, 1);
    drop(conn);

    let kernel = builtin::start_kernel(data, Arc::new(Script), PermissionMode::Ask, None).unwrap();
    kernel
        .set_permission_mode(&addr.session, PermissionMode::Ask)
        .unwrap();
    assert_eq!(
        kernel.snapshot(&addr).unwrap().permissions.unwrap().pre_plan_mode,
        None,
        "leaving plan mode forgets the mode it left"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plan_mode_denies_every_side_effect_even_with_session_rules() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = workspace(dir.path());
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(Script),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let tools = vec![
        Marker::contribution("lint_fix", ExecClass::Plugin),
        Marker::contribution("fetch_page", ExecClass::Mcp),
        Marker::contribution("shell_helper", ExecClass::Shell),
        Marker::contribution("peek", ExecClass::Read),
        Contribution {
            origin: Origin::Session,
            plugin_id: "host.guard".to_owned(),
            order: 0,
            item: Item::Guard(Arc::new(AskBash)),
        },
    ];
    let mut session = Session::open(&kernel, &workspace, tools).await;

    // In ask mode a person allows writes under `src/` and `ls` for the rest of the session.
    for (tool, args) in [
        ("write", json!({"path": "src/new.txt", "content": "x"})),
        ("bash", json!({"command": "ls"})),
    ] {
        let Step::Approval(approval) = session.call(&kernel, tool, args).await else {
            panic!("ask mode asks for {tool}");
        };
        kernel
            .dispatch(KernelCommand::Resolve {
                approval,
                decision: ApprovalDecision::AllowSession,
            })
            .await
            .unwrap();
        assert!(matches!(
            next_step(&mut session.events).await,
            Step::Ended(RunPhase::Done)
        ));
    }
    assert_eq!(session.snapshot(&kernel).session_rules.len(), 2);
    assert!(matches!(
        session
            .call(&kernel, "write", json!({"path": "src/rule.txt", "content": "x"}))
            .await,
        Step::Ended(RunPhase::Done)
    ));
    assert!(workspace.join("src/rule.txt").exists(), "the rule answers in ask mode");

    kernel
        .set_permission_mode(&session.addr.session, PermissionMode::Plan)
        .unwrap();
    let denied = [
        ("write", json!({"path": "src/b.txt", "content": "x"})),
        ("edit", json!({"path": "src/a.txt", "old": "before", "new": "after"})),
        ("start_member", json!({"name": "helper", "brief": "go"})),
        ("send", json!({"to": "lead", "body": "hi"})),
        ("lint_fix", json!({})),
        ("fetch_page", json!({})),
        ("shell_helper", json!({})),
    ];
    for (tool, args) in denied {
        let step = session.call(&kernel, tool, args).await;
        assert!(matches!(step, Step::Ended(RunPhase::Done)), "{tool}: {step:?}");
        let (body, meta) = session.last_result(&kernel);
        assert!(body.starts_with("Denied by policy"), "{tool}: {body}");
        assert_eq!(meta["is_error"], true, "{tool}");
        assert_eq!(meta["policy_blocked"], "plan", "{tool}");
    }
    assert!(!workspace.join("src/b.txt").exists());
    assert_eq!(std::fs::read_to_string(workspace.join("src/a.txt")).unwrap(), "before");
    for name in ["lint_fix", "fetch_page", "shell_helper"] {
        assert!(!workspace.join(format!("{name}.ran")).exists(), "{name} ran");
    }
    let snap = session.snapshot(&kernel);
    assert!(snap.approvals.is_empty() && snap.wait_for.is_empty());

    // Reads, the plan and the core shell still run, without a question.
    assert!(matches!(
        session.call(&kernel, "read", json!({"path": "src/a.txt"})).await,
        Step::Ended(RunPhase::Done)
    ));
    assert_eq!(session.last_result(&kernel).0, "before");
    assert!(matches!(
        session.call(&kernel, "peek", json!({})).await,
        Step::Ended(RunPhase::Done)
    ));
    assert!(session.last_result(&kernel).0.starts_with("Denied by policy"), "a read tool outside the core is denied too");

    // A host guard still asks before `ls`: the `ls` rule from ask mode does not answer in plan
    // mode, and the approval cannot become a rule.
    let Step::Approval(approval) = session.call(&kernel, "bash", json!({"command": "ls"})).await
    else {
        panic!("the host guard asks and no session rule answers");
    };
    let refused = kernel
        .dispatch(KernelCommand::Resolve {
            approval: approval.clone(),
            decision: ApprovalDecision::AllowSession,
        })
        .await
        .unwrap_err();
    assert!(
        matches!(&refused, KernelError::Invalid(message) if message.contains("plan mode")),
        "{refused}"
    );
    kernel
        .dispatch(KernelCommand::Resolve {
            approval,
            decision: ApprovalDecision::Allow,
        })
        .await
        .unwrap();
    assert!(matches!(
        next_step(&mut session.events).await,
        Step::Ended(RunPhase::Done)
    ));
    assert_eq!(session.snapshot(&kernel).session_rules.len(), 2, "no rule was added");
}

/// A host guard that asks before every `bash` call.
struct AskBash;

impl ToolGuard for AskBash {
    fn decide(&self, input: &GuardInput<'_>) -> Result<ToolDecision, String> {
        Ok(if input.tool == "bash" {
            ToolDecision::AskHuman
        } else {
            ToolDecision::Allow
        })
    }
}

fn require_native() -> bool {
    let available = default_backend().kind() != SandboxKind::Unavailable;
    if !available && std::env::var_os("VF_REQUIRE_OS_SANDBOX").is_some() {
        panic!("VF_REQUIRE_OS_SANDBOX is set, but no native sandbox backend is available");
    }
    available
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plan_mode_shell_reads_under_the_os_sandbox_and_offers_no_grant() {
    if !require_native() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let workspace = workspace(dir.path()).canonicalize().unwrap();
    let git = std::process::Command::new("git")
        .args(["init", "-q"])
        .current_dir(&workspace)
        .status()
        .unwrap();
    assert!(git.success());
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(Script),
        PermissionMode::FullAccess,
        None,
    )
    .unwrap();
    let mut session = Session::open(&kernel, &workspace, Vec::new()).await;
    kernel
        .set_permission_mode(&session.addr.session, PermissionMode::Plan)
        .unwrap();

    let step = session
        .call(
            &kernel,
            "bash",
            json!({"command": "echo locks=$GIT_OPTIONAL_LOCKS && git status --short", "timeout_ms": 20000}),
        )
        .await;
    assert!(matches!(step, Step::Ended(RunPhase::Done)), "{step:?}");
    let (body, meta) = session.last_result(&kernel);
    assert_eq!(meta["is_error"], false, "{body}");
    assert!(body.contains("locks=0"), "{body}");
    assert!(body.contains("?? src/"), "{body}");
    assert!(!workspace.join(".git/index.lock").exists());

    let step = session
        .call(&kernel, "bash", json!({"command": "touch pwn", "timeout_ms": 20000}))
        .await;
    assert!(
        matches!(step, Step::Ended(RunPhase::Done)),
        "a refused write ends the turn without a grant offer: {step:?}"
    );
    let (body, meta) = session.last_result(&kernel);
    assert_eq!(meta["is_error"], true, "{body}");
    assert_eq!(meta["policy_blocked"], "plan", "{meta}");
    assert!(!workspace.join("pwn").exists());
    let snap = session.snapshot(&kernel);
    assert!(snap.wait_for.is_empty() && snap.approvals.is_empty());
    assert!(snap.run.is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plan_mode_shell_fails_closed_without_a_sandbox() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = workspace(dir.path());
    let backend = Arc::new(NoSandbox::default());
    let bash = core_tools_with_sandbox_backend(None, backend.clone())
        .into_iter()
        .find(|tool| tool.spec().name == "bash")
        .unwrap();
    let mut contributions = builtin::core_contributions(PermissionMode::FullAccess);
    for contribution in &mut contributions {
        if matches!(&contribution.item, Item::Tool(tool) if tool.spec().name == "bash") {
            contribution.item = Item::Tool(bash.clone());
        }
    }
    let kernel = SessionKernel::start_with_permission_mode(
        KernelConfig {
            data_dir: dir.path().join("data"),
            model: Arc::new(Script),
            registry: Arc::new(Registry::new(contributions)),
            streams: None,
            log_poll: None,
        },
        Some(PermissionMode::FullAccess),
    )
    .unwrap();
    let mut session = Session::open(&kernel, &workspace, Vec::new()).await;
    kernel
        .set_permission_mode(&session.addr.session, PermissionMode::Plan)
        .unwrap();
    let step = session
        .call(&kernel, "bash", json!({"command": "touch pwn"}))
        .await;
    assert!(matches!(step, Step::Ended(RunPhase::Done)), "{step:?}");
    let (body, meta) = session.last_result(&kernel);
    assert_eq!(meta["is_error"], true);
    assert!(body.contains("sandbox unavailable"), "{body}");
    assert!(body.contains("Use the read tool instead"), "{body}");
    assert_eq!(meta["policy_blocked"], "plan", "{meta}");
    assert!(!workspace.join("pwn").exists());
    let asked = backend.0.lock().unwrap().clone();
    assert_eq!(asked.len(), 1, "the shell asked for one confined command");
    assert_eq!(asked[0].mode, SandboxMode::ReadOnly);
    assert!(!asked[0].allow_network);
    let snap = session.snapshot(&kernel);
    assert!(snap.wait_for.is_empty() && snap.approvals.is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ask_user_fails_at_once_in_a_team_and_over_acp() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = workspace(dir.path());
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(Script),
        PermissionMode::Ask,
        None,
    )
    .unwrap();

    // A team lead.
    let ack = kernel
        .dispatch(KernelCommand::CreateTeam {
            op: OpId("team".into()),
            workspace: workspace.to_string_lossy().into_owned(),
            preset: TeamPreset::WorkspaceWrite,
            brief: format!("call ask_user {}", ask_args()),
            selection: None,
            session_uid: None,
        })
        .await
        .unwrap();
    let lead = SessionAddr {
        session: ack.result.unwrap()["lead"].as_str().unwrap().to_owned(),
        branch: "main".into(),
    };
    // Each change of the lead's run sends an event, so the snapshot is read again after each.
    let mut events = kernel.subscribe(&lead, Cursor::Live).unwrap();
    let result = tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let snap = kernel.snapshot(&lead).unwrap();
            if snap.run.is_none()
                && let Some(result) =
                    snap.nodes.iter().find(|node| node.kind == NodeKind::ToolResult)
            {
                return (result.clone(), snap);
            }
            events.next().await.expect("event stream closed");
        }
    })
    .await
    .expect("the lead run ended");
    let (result, snap) = result;
    assert_eq!(result.body, UNAVAILABLE);
    assert_eq!(result.meta.unwrap()["is_error"], true);
    assert!(snap.questions.is_empty() && snap.wait_for.is_empty());

    // An ACP client has no question card.
    let (client_out, agent_in) = tokio::io::duplex(1 << 16);
    let (agent_out, client_in) = tokio::io::duplex(1 << 16);
    let task = tokio::spawn(vf_harness::front::acp::serve(
        kernel.clone(),
        BufReader::new(agent_in),
        agent_out,
    ));
    let mut tx = client_out;
    let mut rx = BufReader::new(client_in).lines();
    let mut request = async |id: u64, method: &str, params: Value| -> Value {
        let frame = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        tx.write_all(format!("{frame}\n").as_bytes()).await.unwrap();
        loop {
            let line = tokio::time::timeout(Duration::from_secs(30), rx.next_line())
                .await
                .expect("an ACP frame")
                .unwrap()
                .expect("the agent closed its output");
            let frame: Value = serde_json::from_str(&line).unwrap();
            if frame["id"] == id && frame.get("method").is_none() {
                return frame;
            }
        }
    };
    request(1, "initialize", json!({"protocolVersion": 1, "clientCapabilities": {}})).await;
    let created = request(2, "session/new", json!({"cwd": workspace, "mcpServers": []})).await;
    let session = created["result"]["sessionId"].as_str().unwrap().to_owned();
    let done = request(
        3,
        "session/prompt",
        json!({"sessionId": session, "prompt": [{"type": "text", "text": format!("call ask_user {}", ask_args())}]}),
    )
    .await;
    assert_eq!(done["result"]["stopReason"], "end_turn", "{done}");
    let addr = SessionAddr {
        session,
        branch: "main".into(),
    };
    let snap = kernel.snapshot(&addr).unwrap();
    let result = snap
        .nodes
        .iter()
        .find(|node| node.kind == NodeKind::ToolResult)
        .unwrap();
    assert_eq!(result.body, UNAVAILABLE);
    assert!(snap.questions.is_empty() && snap.run.is_none());
    drop(request);
    task.abort();
}

fn answer(selected: &[&str], text: Option<&str>) -> AskUserAnswer {
    AskUserAnswer {
        selected: selected.iter().map(|id| (*id).to_owned()).collect(),
        custom_text: text.map(str::to_owned),
    }
}

fn answer_user(
    addr: &SessionAddr,
    op: &str,
    call: i64,
    fingerprint: &str,
    answer: AskUserAnswer,
    skipped: bool,
) -> KernelCommand {
    KernelCommand::AnswerUser {
        addr: addr.clone(),
        op: OpId(op.into()),
        call_node_id: call,
        fingerprint: fingerprint.into(),
        answer,
        skipped,
    }
}

// The synthetic owner change and synchronous recovery must run before the live
// driver can observe the change and close the run itself.
#[tokio::test]
async fn ask_user_parks_for_an_answer_and_survives_reload_cancel_and_crash() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = workspace(dir.path());
    let data = dir.path().join("data");
    let kernel = builtin::start_kernel(data.clone(), Arc::new(Script), PermissionMode::Plan, None)
        .unwrap();
    let mut session = Session::open(&kernel, &workspace, Vec::new()).await;
    let addr = session.addr.clone();

    let Step::Question(call, fp) = session.call(&kernel, "ask_user", ask_args()).await else {
        panic!("an interactive run asks");
    };
    let parked = session.snapshot(&kernel);
    assert_eq!(parked.run.as_ref().unwrap().status, "parked");
    assert_eq!(parked.run.as_ref().unwrap().resume_turn_key, None, "no free reply resumes it");
    assert_eq!(
        parked.wait_for,
        [WaitFor {
            kind: WaitKind::Question,
            target: None,
            request_id: Some(call),
        }]
    );
    assert!(parked.approvals.is_empty(), "a question is not an approval");
    assert_eq!(parked.questions.len(), 1);
    let request = &parked.questions[0];
    assert_eq!((request.call_node_id, request.fingerprint.as_str()), (call, fp.as_str()));
    assert_eq!(request.question.question, "Which store?");
    assert_eq!(request.question.options.len(), 2);
    let wire = serde_json::to_value(&parked).unwrap();
    assert_eq!(wire["questions"][0]["question"], "Which store?");
    assert_eq!(session.snapshot(&kernel).questions, parked.questions, "a reload shows it again");

    // Only `AnswerUser` with the frozen fingerprint and a fitting answer settles it.
    let resolved = kernel
        .dispatch(KernelCommand::Resolve {
            approval: ApprovalId {
                call_node_id: call,
                fingerprint: fp.clone(),
            },
            decision: ApprovalDecision::Allow,
        })
        .await
        .unwrap_err();
    assert!(matches!(resolved, KernelError::Stale(_)), "{resolved}");
    for (command, invalid) in [
        (answer_user(&addr, "bad-1", call, "other", answer(&["pg"], None), false), false),
        (answer_user(&addr, "bad-2", call, &fp, answer(&["mysql"], None), false), true),
        (answer_user(&addr, "bad-3", call, &fp, answer(&["pg", "lite"], None), false), true),
        (answer_user(&addr, "bad-4", call, &fp, answer(&[], None), false), true),
    ] {
        let err = kernel.dispatch(command).await.unwrap_err();
        assert_eq!(matches!(err, KernelError::Invalid(_)), invalid, "{err}");
    }
    assert_eq!(session.snapshot(&kernel).questions.len(), 1);

    let first = kernel
        .dispatch(answer_user(&addr, "answer", call, &fp, answer(&["pg"], Some("v17")), false))
        .await
        .unwrap();
    assert!(!first.duplicate);
    let again = kernel
        .dispatch(answer_user(&addr, "answer", call, &fp, answer(&["pg"], Some("v17")), false))
        .await
        .unwrap();
    assert!(again.duplicate, "a retry returns the first receipt");
    assert!(matches!(
        next_step(&mut session.events).await,
        Step::Ended(RunPhase::Done)
    ));
    let late = kernel
        .dispatch(answer_user(&addr, "late", call, &fp, answer(&["lite"], None), false))
        .await
        .unwrap_err();
    assert!(matches!(late, KernelError::Stale(_)), "{late}");
    let (body, meta) = session.last_result(&kernel);
    assert_eq!(meta["is_error"], false);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap(),
        json!({"selected": ["pg"], "custom_text": "v17", "skipped": false})
    );
    let snap = session.snapshot(&kernel);
    assert!(snap.questions.is_empty() && snap.wait_for.is_empty() && snap.run.is_none());

    // A skip answers with nothing and the run goes on.
    let Step::Question(call, fp) = session.call(&kernel, "ask_user", ask_args()).await else {
        panic!("asks again");
    };
    kernel
        .dispatch(answer_user(&addr, "skip", call, &fp, answer(&["pg"], None), true))
        .await
        .unwrap();
    assert!(matches!(
        next_step(&mut session.events).await,
        Step::Ended(RunPhase::Done)
    ));
    assert_eq!(
        serde_json::from_str::<Value>(&session.last_result(&kernel).0).unwrap(),
        json!({"selected": [], "skipped": true})
    );

    // A cancel ends the wait, and the next turn settles the call as skipped.
    let Step::Question(call, fp) = session.call(&kernel, "ask_user", ask_args()).await else {
        panic!("asks again");
    };
    kernel
        .dispatch(KernelCommand::Cancel { addr: addr.clone() })
        .await
        .unwrap();
    assert!(matches!(next_step(&mut session.events).await, Step::Ended(_)));
    assert!(session.snapshot(&kernel).questions.is_empty());
    let stale = kernel
        .dispatch(answer_user(&addr, "after-cancel", call, &fp, answer(&["pg"], None), false))
        .await
        .unwrap_err();
    assert!(matches!(stale, KernelError::Stale(_)), "{stale}");
    assert!(matches!(
        session.send(&kernel, "hello", false).await,
        Step::Ended(RunPhase::Done)
    ));
    let snap = session.snapshot(&kernel);
    assert_no_orphan_calls(&snap);
    assert!(snap.nodes.iter().any(|node| {
        node.kind == NodeKind::SkippedToolResult && node.call_node_id == Some(call)
    }));

    // The process that asked dies: recovery closes its run and the next turn settles the call.
    let Step::Question(call, _) = session.call(&kernel, "ask_user", ask_args()).await else {
        panic!("asks again");
    };
    let mut conn = db::open(&data.join("harness.sqlite")).unwrap();
    db::write_tx(&mut conn, |tx| {
        tx.execute(
            "UPDATE run SET owner = 'deadbeef01' WHERE status = 'parked'",
            [],
        )?;
        Ok(())
    })
    .unwrap();
    assert_eq!(kernel.recover_dead_runs().unwrap(), 1);
    assert!(matches!(
        next_step(&mut session.events).await,
        Step::Ended(RunPhase::Interrupted)
    ));
    assert!(session.snapshot(&kernel).questions.is_empty());
    assert!(matches!(
        session.send(&kernel, "hello", false).await,
        Step::Ended(RunPhase::Done)
    ));
    let snap = session.snapshot(&kernel);
    assert_no_orphan_calls(&snap);
    assert!(snap.nodes.iter().any(|node| {
        node.kind == NodeKind::SkippedToolResult && node.call_node_id == Some(call)
    }));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plan_ready_to_implement_marks_idle_session_asks_you() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    let kernel =
        builtin::start_kernel(data.clone(), Arc::new(Script), PermissionMode::Plan, None).unwrap();
    let mut session = Session::open(&kernel, &workspace(dir.path()), Vec::new()).await;
    let session_status = || {
        kernel
            .list_sessions(&SessionQuery::default())
            .unwrap()
            .sessions[0]
            .status
    };
    let ready = json!({
        "items": [{"title": "Read the code", "status": "completed"}],
        "ready_to_implement": true,
    });
    assert!(matches!(
        session.call(&kernel, "update_plan", ready).await,
        Step::Ended(RunPhase::Done)
    ));
    let snapshot = session.snapshot(&kernel);
    let plan = snapshot.plan.unwrap();
    assert_eq!(session_status(), SessionStatus::AsksYou);

    let forked = kernel
        .dispatch(KernelCommand::Fork {
            addr: session.addr.clone(),
            op: OpId("fork-ready-plan".into()),
            at: snapshot.head.unwrap(),
            name: "Another direction".into(),
        })
        .await
        .unwrap()
        .branch
        .unwrap();
    let checkout = |branch: &str| {
        let mut conn = db::open(&data.join("harness.sqlite")).unwrap();
        db::write_tx(&mut conn, |tx| {
            tx.execute(
                "UPDATE session SET active_branch = ?1 WHERE uid = ?2",
                params![branch, session.addr.session],
            )?;
            Ok(())
        })
        .unwrap();
    };
    checkout(&forked);
    assert_eq!(session_status(), SessionStatus::Idle);
    checkout(&session.addr.branch);
    assert_eq!(session_status(), SessionStatus::AsksYou);

    assert!(matches!(
        session
            .send(&kernel, "Can you explain the approach?", false)
            .await,
        Step::Ended(RunPhase::Done)
    ));
    assert_eq!(session.snapshot(&kernel).plan, Some(plan));
    assert_eq!(session_status(), SessionStatus::Idle);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn update_plan_keeps_the_plan_of_each_path() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = workspace(dir.path());
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(Script),
        PermissionMode::Plan,
        None,
    )
    .unwrap();
    let mut session = Session::open(&kernel, &workspace, Vec::new()).await;
    let mut plans = session.kernel_plans(&kernel);
    let session_status = || {
        kernel
            .list_sessions(&SessionQuery::default())
            .unwrap()
            .sessions[0]
            .status
    };

    let first = json!({"title": "Ship", "items": [
        {"title": "Read the code", "status": "in_progress"},
        {"title": "Write it", "status": "pending"},
    ]});
    assert!(matches!(
        session.call(&kernel, "update_plan", first).await,
        Step::Ended(RunPhase::Done)
    ));
    let event = plans.next_plan().await;
    let snap = session.snapshot(&kernel);
    let plan = snap.plan.clone().expect("a plan");
    assert_eq!(event, plan);
    assert_eq!(plan.title.as_deref(), Some("Ship"));
    assert_eq!(plan.branch_id, "main");
    assert_eq!(plan.items[0].id, "1");
    assert_eq!(plan.items[0].status, PlanStatus::InProgress);
    assert!(!plan.ready_to_implement);
    assert_eq!(session_status(), SessionStatus::Idle);
    let receipt = snap
        .nodes
        .iter()
        .find(|node| node.id == plan.updated_node_id)
        .unwrap();
    assert_eq!(receipt.kind, NodeKind::ToolResult);
    assert_eq!(receipt.meta.as_ref().unwrap()["plan"], serde_json::to_value(&plan).unwrap());
    let fork_at = snap.head.unwrap();

    let ready = json!({"items": [
        {"id": "a", "title": "Read the code", "status": "completed"},
        {"id": "b", "title": "Write it", "status": "completed"},
    ], "ready_to_implement": true});
    assert!(matches!(
        session.call(&kernel, "update_plan", ready).await,
        Step::Ended(RunPhase::Done)
    ));
    let latest = session.snapshot(&kernel).plan.unwrap();
    assert!(latest.ready_to_implement);
    assert_eq!(latest.items[1].status, PlanStatus::Completed);
    assert_eq!(session_status(), SessionStatus::AsksYou);
    for mode in [PermissionMode::Ask, PermissionMode::FullAccess] {
        kernel
            .set_permission_mode(&session.addr.session, mode)
            .unwrap();
        assert_eq!(session_status(), SessionStatus::Idle);
    }
    kernel
        .set_permission_mode(&session.addr.session, PermissionMode::Plan)
        .unwrap();
    let archived = kernel
        .update_session(
            &session.addr.session,
            SessionUpdate {
                expected_meta_rev: 0,
                title: None,
                archived: Some(true),
                force: false,
                cwd: None,
            },
        )
        .unwrap();
    assert_eq!(archived.status, SessionStatus::Idle);
    let restored = kernel
        .update_session(
            &session.addr.session,
            SessionUpdate {
                expected_meta_rev: 1,
                title: None,
                archived: Some(false),
                force: false,
                cwd: None,
            },
        )
        .unwrap();
    assert_eq!(restored.status, SessionStatus::AsksYou);

    // A refused plan keeps the one before it.
    let refused = json!({"items": [
        {"title": "one", "status": "in_progress"},
        {"title": "two", "status": "in_progress"},
    ]});
    assert!(matches!(
        session.call(&kernel, "update_plan", refused).await,
        Step::Ended(RunPhase::Done)
    ));
    assert_eq!(session.last_result(&kernel).0, "Rejected invalid tool arguments");
    assert_eq!(session.snapshot(&kernel).plan, Some(latest.clone()));

    // A fork from the first plan reads the first plan.
    let fork = kernel
        .dispatch(KernelCommand::Fork {
            addr: session.addr.clone(),
            op: OpId("fork".into()),
            at: fork_at,
            name: "earlier".into(),
        })
        .await
        .unwrap();
    let forked = SessionAddr {
        session: session.addr.session.clone(),
        branch: fork.branch.unwrap(),
    };
    let forked_plan = kernel.snapshot(&forked).unwrap().plan.unwrap();
    assert_eq!(forked_plan, plan);
    assert_eq!(forked_plan.branch_id, "main", "the plan names the branch that made it");

    // The go-ahead prompt is marked so a client can hide it.
    assert!(matches!(
        session.send(&kernel, "Implement the plan", true).await,
        Step::Ended(RunPhase::Done)
    ));
    let user = session
        .snapshot(&kernel)
        .nodes
        .into_iter()
        .rev()
        .find(|node| node.kind == NodeKind::User)
        .unwrap();
    assert_eq!(user.meta.unwrap()["plan_action"], "implement");

    // A plan of only a title and a summary stays, and an empty call clears the plan.
    assert!(matches!(
        session
            .call(
                &kernel,
                "update_plan",
                json!({"title": "Only text", "summary": "Do it in one go", "ready_to_implement": true}),
            )
            .await,
        Step::Ended(RunPhase::Done)
    ));
    let prose = session.snapshot(&kernel).plan.expect("a plan without steps");
    assert!(prose.items.is_empty() && prose.ready_to_implement);
    assert_eq!(prose.summary.as_deref(), Some("Do it in one go"));
    assert!(matches!(
        session.call(&kernel, "update_plan", json!({"items": []})).await,
        Step::Ended(RunPhase::Done)
    ));
    assert_eq!(session.last_result(&kernel).0, "Plan cleared.");
    assert_eq!(session.snapshot(&kernel).plan, None, "a clear never brings an older plan back");
    assert_eq!(session_status(), SessionStatus::Idle);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_approval_given_after_a_switch_to_plan_mode_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = workspace(dir.path());
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(Script),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let mut session = Session::open(&kernel, &workspace, Vec::new()).await;
    let Step::Approval(approval) = session
        .call(&kernel, "write", json!({"path": "src/late.txt", "content": "x"}))
        .await
    else {
        panic!("ask mode asks before a write");
    };
    kernel
        .set_permission_mode(&session.addr.session, PermissionMode::Plan)
        .unwrap();
    kernel
        .dispatch(KernelCommand::Resolve {
            approval,
            decision: ApprovalDecision::Allow,
        })
        .await
        .unwrap();
    assert!(matches!(
        next_step(&mut session.events).await,
        Step::Ended(RunPhase::Done)
    ));
    assert!(!workspace.join("src/late.txt").exists());
    let (body, meta) = session.last_result(&kernel);
    assert!(body.starts_with("Denied by policy"), "{body}");
    assert_eq!(meta["policy_blocked"], "plan", "{meta}");
}

/// Writes a plugin under `.vf/plugins/<name>` of `workspace`.
fn project_plugin(workspace: &Path, name: &str, manifest: &str) -> PathBuf {
    let dir = workspace.join(".vf/plugins").join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("plugin.toml"), manifest).unwrap();
    dir
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plan_mode_keeps_plugins_with_a_wider_boundary_out_of_the_run() {
    if !require_native() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let workspace = workspace(dir.path()).canonicalize().unwrap();
    // A command hook published with workspace write. Each request it sees gets a note.
    let hook = project_plugin(
        &workspace,
        "hook",
        "id = \"fixture.hook\"\nversion = \"1\"\nrun = [\"./worker\"]\n\n[capabilities]\npoints = [\"pre_request\"]\nsandbox = \"workspace-write\"\n",
    );
    let handshake = json!({"jsonrpc": "2.0", "id": 1, "result": {
        "capabilities": {"points": ["pre_request"], "sandbox": "workspace-write"},
        "tools": [],
    }});
    let note = json!({"jsonrpc": "2.0", "id": 1, "result": {"inject": "hook note"}});
    support::write_executable(
        &hook.join("worker"),
        &format!(
            "#!/bin/sh\nIFS= read -r frame || exit 2\ncase \"$frame\" in\n    *'\"method\":\"initialize\"'*) printf '%s\\n' '{handshake}' ;;\n    *'\"method\":\"hook.invoke\"'*) printf '%s\\n' '{note}' ;;\n    *) exit 3 ;;\nesac\n"
        ),
        0o500,
    );
    // A command line tool published with the workspace write ceiling of the host.
    let tool = project_plugin(
        &workspace,
        "tool",
        "id = \"fixture.tool\"\nversion = \"1\"\n[capabilities]\ntools = [\"fixture_print\"]\n\n[[cli_tool]]\nname = \"fixture_print\"\ndescription = \"Print one argument\"\nargv = [\"/usr/bin/printf\", \"<%s>\", { param = \"text\" }]\n",
    );
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(Script),
        PermissionMode::FullAccess,
        None,
    )
    .unwrap();
    let mut session = Session::open(&kernel, &workspace, Vec::new()).await;
    kernel.refresh_workspace_plugins(&session.addr).await.unwrap();
    for (op, id, dir) in [("trust-hook", "fixture.hook", &hook), ("trust-tool", "fixture.tool", &tool)] {
        let preview = vf_harness::ext::reload::PluginPreview::read(&workspace, dir).unwrap();
        kernel
            .dispatch(KernelCommand::Action {
                addr: session.addr.clone(),
                op: OpId(op.into()),
                instance: "host".into(),
                view_revision: kernel.view_revision(&session.addr).unwrap(),
                action_id: "trust_plugin".into(),
                input: json!({"plugin_id": id, "content_hash": preview.content_hash}),
            })
            .await
            .unwrap();
    }
    let notes = |kernel: &SessionKernel, session: &Session| {
        session
            .snapshot(kernel)
            .nodes
            .iter()
            .filter(|node| node.body.contains("hook note"))
            .count()
    };

    assert!(matches!(
        session.send(&kernel, "hello", false).await,
        Step::Ended(RunPhase::Done)
    ));
    let before = notes(&kernel, &session);
    assert!(before > 0, "the hook works outside plan mode");

    kernel
        .set_permission_mode(&session.addr.session, PermissionMode::Plan)
        .unwrap();
    assert!(matches!(
        session.send(&kernel, "hello", false).await,
        Step::Ended(RunPhase::Done)
    ));
    assert_eq!(notes(&kernel, &session), before, "the hook stays out of a plan mode run");
    assert!(matches!(
        session
            .call(&kernel, "fixture_print", json!({"text": "x"}))
            .await,
        Step::Ended(RunPhase::Done)
    ));
    let (body, meta) = session.last_result(&kernel);
    assert_eq!(body, "Denied by policy (plan mode runs only core read tools)");
    assert_eq!(meta["is_error"], true);
    assert_eq!(meta["policy_blocked"], "plan", "{meta}");
    assert_eq!(notes(&kernel, &session), before);
}

struct Plans(EventStream);

impl Session {
    fn kernel_plans(&self, kernel: &SessionKernel) -> Plans {
        Plans(kernel.subscribe(&self.addr, Cursor::Live).unwrap())
    }
}

impl Plans {
    async fn next_plan(&mut self) -> vf_harness_proto::plan::PlanSnapshot {
        tokio::time::timeout(Duration::from_secs(30), async {
            loop {
                if let ServerEvent::PlanUpdated { plan, .. } = self.0.next().await.unwrap().ev {
                    return plan;
                }
            }
        })
        .await
        .expect("a plan event")
    }
}

/// A shell backend with a sandbox that records each policy it is asked for and runs nothing.
#[derive(Default)]
struct Recording(Mutex<Vec<SandboxPolicy>>);

impl SandboxBackend for Recording {
    fn kind(&self) -> SandboxKind {
        SandboxKind::LandlockSeccomp
    }

    fn is_available(&self) -> bool {
        true
    }

    fn prepare(
        &self,
        _: &Path,
        _: &[String],
        _: &Path,
        _: &[&str],
        policy: &SandboxPolicy,
    ) -> Result<SandboxedCommand, SandboxError> {
        self.0.lock().unwrap().push(policy.clone());
        Err(SandboxError::Unavailable("recorded".into()))
    }
}

/// A kernel launched in `mode` whose core shell asks `backend` under the host ceiling `host`.
fn kernel_with_shell(
    data: PathBuf,
    mode: PermissionMode,
    host: Option<SandboxPolicy>,
    backend: Arc<dyn SandboxBackend>,
) -> SessionKernel {
    let bash = core_tools_with_sandbox_backend(host, backend)
        .into_iter()
        .find(|tool| tool.spec().name == "bash")
        .unwrap();
    let mut contributions = builtin::core_contributions(mode);
    for contribution in &mut contributions {
        if matches!(&contribution.item, Item::Tool(tool) if tool.spec().name == "bash") {
            contribution.item = Item::Tool(bash.clone());
        }
    }
    SessionKernel::start_with_permission_mode(
        KernelConfig {
            data_dir: data,
            model: Arc::new(Script),
            registry: Arc::new(Registry::new(contributions)),
            streams: None,
            log_poll: None,
        },
        Some(mode),
    )
    .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sandbox_auto_confines_the_shell_to_workspace_writes_without_network_under_any_host() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = workspace(dir.path());
    let backend = Arc::new(Recording::default());
    let kernel = kernel_with_shell(
        dir.path().join("data"),
        PermissionMode::SandboxAuto,
        Some(SandboxPolicy::danger_full_access()),
        backend.clone(),
    );
    let mut session = Session::open(&kernel, &workspace, Vec::new()).await;
    let permissions = session.snapshot(&kernel).permissions.unwrap();
    assert_eq!(permissions.mode, PermissionMode::SandboxAuto);
    assert!(permissions.sandbox_available);
    let step = session
        .call(&kernel, "bash", json!({"command": "curl example.com"}))
        .await;
    assert!(matches!(step, Step::Ended(RunPhase::Done)), "sandbox auto never asks: {step:?}");
    let asked = backend.0.lock().unwrap().clone();
    assert_eq!(asked.len(), 1);
    assert_eq!(asked[0].mode, SandboxMode::WorkspaceWrite, "a full access host still narrows");
    assert!(!asked[0].allow_network);
    assert!(asked[0].additional_writable_roots.is_empty());
    let root = asked[0].workspace_root.as_deref().map(|root| Path::new(root).canonicalize().unwrap());
    assert_eq!(root, Some(workspace.canonicalize().unwrap()), "the boundary is the session workspace");
    if let Some(home) = std::env::var_os("HOME") {
        let ssh = Path::new(&home).join(".ssh");
        assert!(asked[0].denied_read_paths.iter().any(|path| Path::new(path) == ssh));
    }

    // Full access keeps the host ceiling.
    kernel
        .set_permission_mode(&session.addr.session, PermissionMode::FullAccess)
        .unwrap();
    session.call(&kernel, "bash", json!({"command": "true"})).await;
    assert_eq!(backend.0.lock().unwrap()[1].mode, SandboxMode::DangerFullAccess);

    // A switch to sandbox auto while a call waits for its approval narrows that call too.
    kernel
        .set_permission_mode(&session.addr.session, PermissionMode::Ask)
        .unwrap();
    let Step::Approval(approval) = session.call(&kernel, "bash", json!({"command": "true"})).await
    else {
        panic!("ask mode asks");
    };
    kernel
        .set_permission_mode(&session.addr.session, PermissionMode::SandboxAuto)
        .unwrap();
    kernel
        .dispatch(KernelCommand::Resolve {
            approval,
            decision: ApprovalDecision::Allow,
        })
        .await
        .unwrap();
    assert!(matches!(
        next_step(&mut session.events).await,
        Step::Ended(RunPhase::Done)
    ));
    let asked = backend.0.lock().unwrap()[2].clone();
    assert_eq!((asked.mode, asked.allow_network), (SandboxMode::WorkspaceWrite, false));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sandbox_auto_asks_to_leave_the_workspace_and_writes_nothing_outside() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = workspace(dir.path());
    let outside = dir.path().join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("secret.txt"), "fixture-secret-42").unwrap();
    std::fs::create_dir_all(workspace.join(".git")).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside, workspace.join("src/out")).unwrap();
    let kernel = kernel_with_shell(
        dir.path().join("data"),
        PermissionMode::SandboxAuto,
        None,
        Arc::new(Recording::default()),
    );
    let terminal = Marker::contribution("client_terminal", ExecClass::Shell);
    let mut session = Session::open(&kernel, &workspace, vec![terminal]).await;

    let step = session
        .call(&kernel, "write", json!({"path": "src/ok.txt", "content": "ok"}))
        .await;
    assert!(matches!(step, Step::Ended(RunPhase::Done)), "a workspace write runs: {step:?}");
    assert_eq!(std::fs::read_to_string(workspace.join("src/ok.txt")).unwrap(), "ok");

    let step = session
        .call(&kernel, "read", json!({"path": "../outside/secret.txt"}))
        .await;
    assert!(matches!(step, Step::Ended(RunPhase::Done)), "{step:?}");
    let (body, meta) = session.last_result(&kernel);
    assert_eq!(meta["is_error"], true);
    assert!(!body.contains("fixture-secret-42"), "{body}");

    for (tool, args, file) in [
        ("write", json!({"path": ".git/config", "content": "x"}), workspace.join(".git/config")),
        ("write", json!({"path": "../escape.txt", "content": "x"}), dir.path().join("escape.txt")),
        ("write", json!({"path": "src/out/x.txt", "content": "x"}), outside.join("x.txt")),
        ("client_terminal", json!({"command": "true"}), workspace.join("client_terminal.ran")),
    ] {
        let Step::Approval(approval) = session.call(&kernel, tool, args.clone()).await else {
            panic!("sandbox auto asks before {tool} {args}");
        };
        kernel
            .dispatch(KernelCommand::Resolve { approval, decision: ApprovalDecision::Deny })
            .await
            .unwrap();
        assert!(matches!(
            next_step(&mut session.events).await,
            Step::Ended(RunPhase::Done)
        ));
        assert_eq!(session.last_result(&kernel).1["is_error"], true, "{args}");
        assert!(std::fs::metadata(&file).is_err(), "{} was written", file.display());
    }
    assert!(
        session.snapshot(&kernel).session_rules.is_empty(),
        "a control directory never becomes a rule"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sandbox_auto_falls_back_to_ask_on_a_host_without_a_sandbox() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = workspace(dir.path());
    let backend = Arc::new(NoSandbox::default());
    let kernel = kernel_with_shell(
        dir.path().join("data"),
        PermissionMode::SandboxAuto,
        None,
        backend.clone(),
    );
    let mut session = Session::open(&kernel, &workspace, Vec::new()).await;
    let permissions = session.snapshot(&kernel).permissions.unwrap();
    assert_eq!(permissions.mode, PermissionMode::Ask, "the view shows the mode that runs");
    assert!(!permissions.sandbox_available);
    let Step::Approval(approval) = session
        .call(&kernel, "write", json!({"path": "src/new.txt", "content": "x"}))
        .await
    else {
        panic!("a session on the sandbox auto launch mode asks before a write without a sandbox");
    };
    kernel
        .dispatch(KernelCommand::Resolve {
            approval,
            decision: ApprovalDecision::Deny,
        })
        .await
        .unwrap();
    assert!(matches!(
        next_step(&mut session.events).await,
        Step::Ended(RunPhase::Done)
    ));
    assert!(!workspace.join("src/new.txt").exists(), "a denied write leaves nothing");
    let refused = kernel
        .set_permission_mode(&session.addr.session, PermissionMode::SandboxAuto)
        .unwrap_err();
    assert!(
        matches!(&refused, KernelError::Invalid(message) if message.contains("OS sandbox")),
        "{refused}"
    );
    kernel
        .set_permission_mode(&session.addr.session, PermissionMode::Plan)
        .unwrap();
    assert_eq!(
        session.snapshot(&kernel).permissions.unwrap().pre_plan_mode,
        Some(PermissionMode::Ask)
    );
    kernel
        .set_permission_mode(&session.addr.session, PermissionMode::Ask)
        .unwrap();


    let Step::Approval(approval) = session
        .call(&kernel, "bash", json!({"command": "touch pwn"}))
        .await
    else {
        panic!("without a sandbox every command asks");
    };
    kernel
        .dispatch(KernelCommand::Resolve {
            approval,
            decision: ApprovalDecision::Allow,
        })
        .await
        .unwrap();
    assert!(matches!(
        next_step(&mut session.events).await,
        Step::Ended(RunPhase::Done)
    ));
    let (body, meta) = session.last_result(&kernel);
    assert_eq!(meta["is_error"], true);
    assert!(body.contains("sandbox unavailable"), "{body}");
    assert!(!workspace.join("pwn").exists(), "no bare shell ran");
    let asked = backend.0.lock().unwrap().clone();
    assert_eq!(asked.len(), 1);
    assert_eq!(asked[0].mode, SandboxMode::WorkspaceWrite);
}

const PRE_SANDBOX_AUTO_SESSION: &str = "CREATE TABLE session (
    id              INTEGER PRIMARY KEY,
    uid             TEXT NOT NULL UNIQUE,
    workspace_root  TEXT NOT NULL,
    source_workspace TEXT,
    title           TEXT NOT NULL DEFAULT '',
    active_branch   TEXT NOT NULL DEFAULT 'main',
    created_ms      INTEGER NOT NULL,
    archived        INTEGER NOT NULL DEFAULT 0,
    meta_rev        INTEGER NOT NULL DEFAULT 0,
    title_source    TEXT NOT NULL DEFAULT 'empty' CHECK (title_source IN ('empty', 'generated', 'agent', 'user')),
    title_attempted INTEGER NOT NULL DEFAULT 0,
    permission_mode TEXT CHECK (permission_mode IN ('plan', 'ask', 'full-access')),
    pre_plan_mode   TEXT CHECK (pre_plan_mode IN ('ask', 'full-access'))
) STRICT";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_older_session_table_keeps_every_column_and_pins_kept_modes_to_ask() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = workspace(dir.path());
    let data = dir.path().join("data");
    let kernel = builtin::start_kernel(data.clone(), Arc::new(Script), PermissionMode::Ask, None)
        .unwrap();
    let kept = Session::open(&kernel, &workspace, Vec::new()).await.addr;
    let planned = Session::open(&kernel, &workspace, Vec::new()).await.addr;
    kernel
        .set_permission_mode(&planned.session, PermissionMode::FullAccess)
        .unwrap();
    kernel
        .set_permission_mode(&planned.session, PermissionMode::Plan)
        .unwrap();
    let ack = kernel
        .dispatch(KernelCommand::CreateTeam {
            op: OpId("team".into()),
            workspace: workspace.to_string_lossy().into_owned(),
            preset: TeamPreset::WorkspaceWrite,
            brief: "hello".into(),
            selection: None,
            session_uid: None,
        })
        .await
        .unwrap();
    let lead = ack.result.unwrap()["lead"].as_str().unwrap().to_owned();
    drop(kernel);

    let conn = db::open(&data.join("harness.sqlite")).unwrap();
    let triggers = session_triggers(&conn);
    let rows = |conn: &rusqlite::Connection| -> Vec<Vec<Option<String>>> {
        let mut stmt = conn
            .prepare("SELECT uid, workspace_root, source_workspace, title, active_branch,
                 CAST(created_ms AS TEXT), CAST(archived AS TEXT), CAST(meta_rev AS TEXT),
                 title_source, CAST(title_attempted AS TEXT), pre_plan_mode
                 FROM session ORDER BY id")
            .unwrap();
        stmt.query_map([], |row| (0..11).map(|i| row.get(i)).collect())
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    };
    conn.execute_batch(&format!(
        "PRAGMA foreign_keys = OFF;
         PRAGMA legacy_alter_table = ON;
         BEGIN;
         ALTER TABLE session RENAME TO new_session;
         {PRE_SANDBOX_AUTO_SESSION};
         INSERT INTO session SELECT id, uid, workspace_root, '/source/fixture', title,
             active_branch, created_ms, archived, meta_rev, title_source, title_attempted,
             permission_mode, pre_plan_mode FROM new_session;
         DROP TABLE new_session;
         COMMIT;
         PRAGMA legacy_alter_table = OFF;
         PRAGMA foreign_keys = ON;"
    ))
    .unwrap();
    let before = rows(&conn);
    drop(conn);

    let kernel = kernel_with_shell(
        data.clone(),
        PermissionMode::SandboxAuto,
        None,
        Arc::new(Recording::default()),
    );
    let mode = |addr: &SessionAddr| kernel.snapshot(addr).unwrap().permissions.unwrap();
    assert_eq!(mode(&kept).mode, PermissionMode::Ask, "a kept launch mode stays ask");
    assert_eq!(mode(&planned).mode, PermissionMode::Plan);
    assert_eq!(mode(&planned).pre_plan_mode, Some(PermissionMode::FullAccess));
    let fresh = Session::open(&kernel, &workspace, Vec::new()).await.addr;
    assert_eq!(mode(&fresh).mode, PermissionMode::SandboxAuto, "a new session takes the launch mode");
    kernel
        .set_permission_mode(&fresh.session, PermissionMode::Plan)
        .unwrap();
    assert_eq!(mode(&fresh).pre_plan_mode, Some(PermissionMode::SandboxAuto));
    kernel
        .set_permission_mode(&fresh.session, PermissionMode::SandboxAuto)
        .unwrap();
    assert_eq!(mode(&fresh).mode, PermissionMode::SandboxAuto, "leaving the plan goes back");
    drop(kernel);

    let conn = db::open(&data.join("harness.sqlite")).unwrap();
    let ours = |rows: Vec<Vec<Option<String>>>| -> Vec<Vec<Option<String>>> {
        rows.into_iter()
            .filter(|row| [&kept.session, &planned.session].contains(&row[0].as_ref().unwrap()))
            .collect()
    };
    assert_eq!(ours(rows(&conn)), ours(before), "every column survives the move");
    let stored = |uid: &str| -> Option<String> {
        conn.query_row("SELECT permission_mode FROM session WHERE uid = ?1", [uid], |row| row.get(0))
            .unwrap()
    };
    assert_eq!(stored(&kept.session).as_deref(), Some("ask"));
    assert_eq!(stored(&planned.session).as_deref(), Some("plan"));
    assert_eq!(stored(&lead), None, "a team member keeps no mode");
    assert_eq!(session_triggers(&conn), triggers, "the member triggers came back");
    conn.execute("UPDATE session SET pre_plan_mode = 'sandbox-auto' WHERE uid = ?1", [&planned.session])
        .unwrap();
    let broken: Option<String> = conn
        .query_row("PRAGMA foreign_key_check", [], |row| row.get(0))
        .optional()
        .unwrap();
    assert_eq!(broken, None);
}

/// The first tool result of a new team lead run with `brief` under `preset`.
async fn team_result(kernel: &SessionKernel, workspace: &Path, preset: TeamPreset, brief: String) -> String {
    let ack = kernel
        .dispatch(KernelCommand::CreateTeam {
            op: OpId(format!("team-{brief}")),
            workspace: workspace.to_string_lossy().into_owned(),
            preset,
            brief,
            selection: None,
            session_uid: None,
        })
        .await
        .unwrap();
    let lead = SessionAddr {
        session: ack.result.unwrap()["lead"].as_str().unwrap().to_owned(),
        branch: "main".into(),
    };
    let mut events = kernel.subscribe(&lead, Cursor::Live).unwrap();
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let snap = kernel.snapshot(&lead).unwrap();
            if snap.run.is_none()
                && let Some(result) =
                    snap.nodes.iter().find(|node| node.kind == NodeKind::ToolResult)
            {
                assert!(snap.approvals.is_empty(), "a team run never asks");
                return result.body.clone();
            }
            events.next().await.expect("event stream closed");
        }
    })
    .await
    .expect("the lead run ended")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_team_preset_decides_its_runs_under_a_sandbox_auto_launch() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = workspace(dir.path());
    let kernel = kernel_with_shell(
        dir.path().join("data"),
        PermissionMode::SandboxAuto,
        None,
        Arc::new(Recording::default()),
    );
    let denied = team_result(
        &kernel,
        &workspace,
        TeamPreset::ReadOnly,
        format!("call write {}", json!({"path": "src/t.txt", "content": "x"})),
    )
    .await;
    assert!(denied.starts_with("Denied by policy"), "{denied}");
    assert!(!workspace.join("src/t.txt").exists());
    team_result(
        &kernel,
        &workspace,
        TeamPreset::WorkspaceWrite,
        format!("call write {}", json!({"path": ".github/ci.yml", "content": "x"})),
    )
    .await;
    assert_eq!(
        std::fs::read_to_string(workspace.join(".github/ci.yml")).unwrap(),
        "x",
        "a workspace write preset writes a control directory without asking"
    );
}

#[tokio::test]
async fn search_runs_without_approval_in_plan_and_read_only_members() {
    use vf_harness::ext::Item::Tool;

    let registered = builtin::core_contributions(PermissionMode::Plan);
    for name in ["glob", "grep"] {
        let item = registered
            .iter()
            .find(|c| matches!(&c.item, Tool(t) if t.spec().name == name))
            .unwrap();
        assert_eq!(item.origin, Origin::Core);
        assert_eq!(item.plugin_id, "core.tools");
        assert!(matches!(&item.item, Tool(t) if t.spec().class == ExecClass::Read));
    }
    let dir = tempfile::tempdir().unwrap();
    let workspace = workspace(dir.path());
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(Script),
        PermissionMode::Plan,
        None,
    )
    .unwrap();
    let mut plan = Session::open(&kernel, &workspace, Vec::new()).await;
    for (name, args, expected, summary) in [
        (
            "glob",
            json!({"pattern": "*.txt", "path": "."}),
            "src/a.txt",
            "glob: *.txt",
        ),
        (
            "grep",
            json!({"pattern": "before", "path": "src"}),
            "src/a.txt:1:before",
            "grep: before in src",
        ),
    ] {
        assert!(matches!(
            plan.call(&kernel, name, args.clone()).await,
            Step::Ended(RunPhase::Done)
        ));
        let (body, meta) = plan.last_result(&kernel);
        assert_eq!(body, expected);
        assert_eq!(meta["is_error"], false);
        let tree = kernel.session_tree(&plan.addr.session, None, 100).unwrap();
        assert!(
            tree.nodes
                .iter()
                .flat_map(|n| &n.items)
                .any(|item| item.summary == summary)
        );

        let brief = format!("call {name} {args}");
        let member_args = json!({"name": name, "brief": brief});
        let ack = kernel
            .dispatch(KernelCommand::CreateTeam {
                op: OpId(format!("team-{name}")),
                workspace: workspace.to_string_lossy().into_owned(),
                preset: TeamPreset::ReadOnly,
                brief: format!("call start_member {member_args}"),
                selection: None,
                session_uid: None,
            })
            .await
            .unwrap();
        let lead = SessionAddr {
            session: ack.result.unwrap()["lead"].as_str().unwrap().into(),
            branch: "main".into(),
        };
        let mut events = kernel.subscribe(&lead, Cursor::After(0)).unwrap();
        assert!(matches!(
            next_step(&mut events).await,
            Step::Ended(RunPhase::Done)
        ));
        let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
        let session = conn
            .query_row(
                "SELECT s.uid FROM member m JOIN session s ON s.id = m.session_id
             WHERE m.started_by IS NOT NULL AND s.title = ?1",
                [name],
                |row| row.get(0),
            )
            .unwrap();
        let addr = SessionAddr {
            session,
            branch: "main".into(),
        };
        let events = kernel.subscribe(&addr, Cursor::After(0)).unwrap();
        let mut member = Session {
            addr,
            events,
            ops: 0,
        };
        assert!(matches!(
            next_step(&mut member.events).await,
            Step::Ended(RunPhase::Done)
        ));
        let (body, meta) = member.last_result(&kernel);
        assert_eq!(body, expected);
        assert_eq!(meta["is_error"], false);
        assert!(member.snapshot(&kernel).approvals.is_empty());
    }
}
