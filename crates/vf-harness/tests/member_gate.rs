//! Contracts for the admission of direct changes to team member sessions.

use std::sync::Arc;

use rusqlite::{Connection, params};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, DuplexStream};
use tokio::sync::watch;
use vf_harness::ext::loop_driver::{Directive, DriverInput, DriverPhase, LoopDriver};
use vf_harness::ext::{BoxFuture, Contribution, Item, Origin, Registry};
use vf_harness::front::web::router;
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
use vf_harness::kernel::{Cursor, HostInjection, KernelConfig, SessionKernel, db};
use vf_harness_proto::events::{
    ApprovalDecision, ApprovalId, ContentPart, KernelCommand, RunPhase, ServerEvent,
};
use vf_harness_proto::layout::{BuiltinStageLayout, StageLayoutRef};
use vf_harness_proto::rollback::{FileRollbackPreflight, FileRollbackUndoPreflight};
use vf_harness_proto::tree::{OpId, SessionAddr};

struct Idle;

impl Model for Idle {
    fn family(&self) -> &str {
        "idle"
    }

    fn complete<'a>(
        &'a self,
        _: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async { Ok(ModelTurn::default()) })
    }
}

fn session_id(conn: &Connection, addr: &SessionAddr) -> i64 {
    conn.query_row(
        "SELECT id FROM session WHERE uid = ?1",
        [&addr.session],
        |row| row.get(0),
    )
    .unwrap()
}

/// Everything a direct change to `session` could touch.
fn state(conn: &Connection, session: i64) -> Value {
    conn.query_row(
        "SELECT json_array(
            (SELECT count(*) FROM node WHERE session_id = ?1),
            (SELECT json_group_array(json_array(id, head_node_id, rev)) FROM branch WHERE session_id = ?1),
            (SELECT count(*) FROM change_log WHERE session_id = ?1),
            (SELECT count(*) FROM op_receipt WHERE session_id = ?1),
            (SELECT count(*) FROM steer_queue WHERE session_id = ?1),
            (SELECT count(*) FROM host_action_pending WHERE session_id = ?1),
            (SELECT count(*) FROM session_plugin_disabled WHERE session_id = ?1),
            (SELECT count(*) FROM stage_layout),
            (SELECT json_group_array(json_array(status, epoch)) FROM run WHERE session_id = ?1),
            (SELECT json_group_array(state) FROM exec JOIN run ON run.id = exec.run_id WHERE run.session_id = ?1))",
        [session],
        |row| row.get::<_, String>(0),
    )
    .map(|text| serde_json::from_str(&text).unwrap())
    .unwrap()
}

fn host_action(addr: &SessionAddr, action: &str, input: Value) -> KernelCommand {
    KernelCommand::Action {
        addr: addr.clone(),
        op: OpId(format!("action-{action}")),
        instance: "host".to_owned(),
        view_revision: 0,
        action_id: action.to_owned(),
        input,
    }
}

/// Every command a person or a host can send to one branch.
fn commands(addr: &SessionAddr, call: i64, at: i64) -> Vec<KernelCommand> {
    let op = |name: &str| OpId(format!("{}-{name}", addr.session));
    let text = vec![ContentPart::Text {
        text: "hello".to_owned(),
    }];
    let mut commands = vec![
        KernelCommand::Prompt {
            addr: addr.clone(),
            op: op("prompt"),
            content: text.clone(),
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        },
        KernelCommand::Steer {
            addr: addr.clone(),
            op: op("steer"),
            turn_key: "turn".to_owned(),
            content: text,
        },
        KernelCommand::Cancel { addr: addr.clone() },
        KernelCommand::SetConfig {
            addr: addr.clone(),
            op: op("config"),
            key: "temperature".to_owned(),
            value: json!(0.5),
        },
        KernelCommand::Resolve {
            approval: ApprovalId {
                call_node_id: call,
                fingerprint: "fixture-fp".to_owned(),
            },
            decision: ApprovalDecision::Allow,
        },
        KernelCommand::Fork {
            addr: addr.clone(),
            op: op("fork"),
            at,
            name: "side".to_owned(),
        },
        KernelCommand::MoveHead {
            addr: addr.clone(),
            op: op("move"),
            to: at,
            expected_rev: 1,
        },
        KernelCommand::SetStageLayout {
            addr: addr.clone(),
            op: op("layout"),
            layout: StageLayoutRef::Builtin {
                template_id: BuiltinStageLayout::Focused,
            },
        },
        KernelCommand::FileRollback {
            addr: addr.clone(),
            op: op("rollback"),
            plan_id: "plan".to_owned(),
            plan_fp: "plan-fp".to_owned(),
            choices: Vec::new(),
        },
    ];
    let call_input = json!({ "call_node_id": call, "mark_done": true, "source_branch": "main" });
    for action in [
        "adopt_receipt",
        "run_tool_here",
        "mark_tool_skipped",
        "resolve_unknown_exec",
        "sandbox_allow_once",
        "sandbox_keep_denied",
    ] {
        commands.push(host_action(addr, action, call_input.clone()));
    }
    for action in [
        "toggle_plugin_disabled",
        "trust_plugin",
        "reload_plugin",
        "retry_plugin",
        "cancel_plugin_trust",
    ] {
        commands.push(host_action(
            addr,
            action,
            json!({ "plugin_id": "sample", "content_hash": "", "disabled": true }),
        ));
    }
    commands
}

/// One ACP client over an in-memory pipe.
struct Acp {
    tx: DuplexStream,
    rx: BufReader<DuplexStream>,
    next: u64,
}

impl Acp {
    fn connect(kernel: &SessionKernel) -> Self {
        let (client_out, agent_in) = tokio::io::duplex(1 << 16);
        let (agent_out, client_in) = tokio::io::duplex(1 << 16);
        tokio::spawn(vf_harness::front::acp::serve(
            kernel.clone(),
            BufReader::new(agent_in),
            agent_out,
        ));
        Self {
            tx: client_out,
            rx: BufReader::new(client_in),
            next: 1,
        }
    }

    async fn call(&mut self, method: &str, params: Value) -> Value {
        let id = self.next;
        self.next += 1;
        let frame = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        self.tx
            .write_all(format!("{frame}\n").as_bytes())
            .await
            .unwrap();
        loop {
            let mut line = String::new();
            let read = self.rx.read_line(&mut line).await.unwrap();
            assert!(read > 0, "the agent closed its output");
            let frame: Value = serde_json::from_str(&line).unwrap();
            if frame.get("method").is_none() && frame["id"] == id {
                return frame;
            }
        }
    }
}

#[tokio::test]
async fn all_fronts_reject_member_mutation() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().join("data"),
        model: Arc::new(Idle),
        registry: Arc::new(Registry::new(Vec::new())),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let open = || kernel.open(workspace.clone(), HostInjection::default());
    let fine = open().await.unwrap();
    let lead = open().await.unwrap();
    let member = open().await.unwrap();

    // A team of `lead` and `member`. The member runs a turn that waits for an approval.
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let (fine_id, lead_id, member_id) = (
        session_id(&conn, &fine),
        session_id(&conn, &lead),
        session_id(&conn, &member),
    );
    for addr in [&fine, &lead] {
        db::write_tx(&mut conn, |tx| {
            let id = session_id(tx, addr);
            tx.execute(
                "INSERT INTO node (session_id, kind, body, created_ms) VALUES (?1, 'user', 'brief', 1)",
                [id],
            )?;
            tx.execute(
                "UPDATE branch SET head_node_id = ?1, rev = 1 WHERE session_id = ?2",
                params![tx.last_insert_rowid(), id],
            )?;
            Ok(())
        })
        .unwrap();
    }
    let (start_call, member_at, member_call) = db::write_tx(&mut conn, |tx| {
        let lead_head: i64 = tx.query_row(
            "SELECT head_node_id FROM branch WHERE session_id = ?1",
            [lead_id],
            |row| row.get(0),
        )?;
        tx.execute(
            "INSERT INTO node (session_id, parent_id, kind, call_id, body, created_ms)
             VALUES (?1, ?2, 'tool_call', 'start', '{}', 2)",
            params![lead_id, lead_head],
        )?;
        let start_call = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO node (session_id, kind, body, created_ms) VALUES (?1, 'inject', 'brief', 3)",
            [member_id],
        )?;
        let member_at = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO node (session_id, parent_id, kind, call_id, body, meta_json, created_ms)
             VALUES (?1, ?2, 'tool_call', 'call', '{}', '{\"tool\":\"write\",\"args\":{}}', 4)",
            params![member_id, member_at],
        )?;
        let member_call = tx.last_insert_rowid();
        tx.execute(
            "UPDATE branch SET head_node_id = ?1, rev = 1 WHERE session_id = ?2",
            params![member_call, member_id],
        )?;
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [lead_id],
        )?;
        tx.execute(
            "INSERT INTO member (session_id, team_id) VALUES (?1, 1)",
            [lead_id],
        )?;
        tx.execute(
            "INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, 1, ?2, ?3)",
            params![member_id, lead_id, start_call],
        )?;
        tx.execute(
            "INSERT INTO run (session_id, branch_id, owner, turn_key, epoch, tail_node_id, status, updated_ms, lock_protocol)
             VALUES (?1, 'main', ?2, 'turn', 1, ?3, 'running', 4, ?4)",
            params![member_id, kernel.owner(), member_call, db::WRITE_LOCK_PROTOCOL],
        )?;
        tx.execute(
            "INSERT INTO exec (call_node_id, run_id, class, state, approval_fp, lock_protocol)
             VALUES (?1, ?2, 'fs_write', 'awaiting', 'fixture-fp', ?3)",
            params![member_call, tx.last_insert_rowid(), db::WRITE_LOCK_PROTOCOL],
        )?;
        Ok((start_call, member_at, member_call))
    })
    .unwrap();

    let before = state(&conn, member_id);
    let lead_before = state(&conn, lead_id);
    let (base, http) = {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let app = router(kernel.clone());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (base, reqwest::Client::new())
    };
    let rejected = |err: vf_harness::kernel::KernelError, what: &str| {
        assert_eq!(err.code(), "member_session", "{what}: {err}");
    };

    // The kernel and the Web front refuse every command on a member, the lead included.
    let mut checked = 0;
    for (addr, call, at) in [
        (&member, member_call, member_at),
        (&lead, start_call, start_call),
    ] {
        for command in commands(addr, call, at) {
            let what = format!("{command:?}");
            rejected(kernel.dispatch(command.clone()).await.unwrap_err(), &what);
            let response = http
                .post(format!("{base}/v1/commands"))
                .header("content-type", "application/json")
                .body(serde_json::to_string(&command).unwrap())
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), reqwest::StatusCode::CONFLICT, "{what}");
            let body: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
            assert_eq!(body["code"], "member_session", "{what}: {body}");
            checked += 1;
        }
    }
    assert_eq!(checked, 2 * commands(&member, member_call, member_at).len());

    // Compact on a running member waiting for approval returns 409 busy and leaves DB untouched.
    let busy_compact = KernelCommand::Compact {
        addr: member.clone(),
        op: OpId("member-busy-compact".to_owned()),
    };
    let err = kernel.dispatch(busy_compact.clone()).await.unwrap_err();
    assert_eq!(err.code(), "busy", "{err}");
    let resp = http
        .post(format!("{base}/v1/commands"))
        .header("content-type", "application/json")
        .body(serde_json::to_string(&busy_compact).unwrap())
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::CONFLICT);
    let body: Value = serde_json::from_str(&resp.text().await.unwrap()).unwrap();
    assert_eq!(body["code"], "busy", "{body}");
    assert_eq!(state(&conn, member_id), before);

    // Host entry points: attach, safe mode and ACP load, resume and new prompts.
    for addr in [&member, &lead] {
        rejected(
            kernel
                .attach(addr, HostInjection::default())
                .await
                .unwrap_err(),
            "attach",
        );
        rejected(
            kernel.disable_project_plugins(addr).unwrap_err(),
            "disable_project_plugins",
        );
    }
    let mut acp = Acp::connect(&kernel);
    let init = acp
        .call(
            "initialize",
            json!({ "protocolVersion": 1, "clientCapabilities": {} }),
        )
        .await;
    assert!(init.get("error").is_none(), "{init}");
    for method in ["session/load", "session/resume"] {
        for addr in [&member, &lead] {
            let response = acp
                .call(
                    method,
                    json!({ "sessionId": addr.session, "cwd": workspace, "mcpServers": [] }),
                )
                .await;
            assert_eq!(
                response["error"]["data"]["kind"], "member_session",
                "{method}: {response}"
            );
            // Without an attached session there is nothing to prompt or configure.
            for (follow, params) in [
                (
                    "session/prompt",
                    json!({ "sessionId": addr.session, "prompt": [{ "type": "text", "text": "hi" }] }),
                ),
                (
                    "session/set_config_option",
                    json!({ "sessionId": addr.session, "configId": "model", "value": "x" }),
                ),
            ] {
                let response = acp.call(follow, params).await;
                assert!(response.get("error").is_some(), "{follow}: {response}");
            }
        }
    }

    // Nothing changed in either member session, and the approval still waits.
    assert_eq!(state(&conn, member_id), before);
    assert_eq!(state(&conn, lead_id), lead_before);
    assert_eq!(before[9], json!(["awaiting"]));

    // Members stay readable, and a fine-grained session still takes the same commands.
    assert_eq!(kernel.snapshot(&member).unwrap().head, Some(member_call));
    let response = http
        .get(format!(
            "{base}/v1/sessions/{}/branches/main",
            member.session
        ))
        .send()
        .await
        .unwrap();
    assert!(response.status().is_success(), "{}", response.status());
    let fine_at: i64 = conn
        .query_row(
            "SELECT head_node_id FROM branch WHERE session_id = ?1",
            [fine_id],
            |row| row.get(0),
        )
        .unwrap();
    for command in [
        KernelCommand::SetConfig {
            addr: fine.clone(),
            op: OpId("fine-config".to_owned()),
            key: "temperature".to_owned(),
            value: json!(0.5),
        },
        KernelCommand::Fork {
            addr: fine.clone(),
            op: OpId("fine-fork".to_owned()),
            at: fine_at,
            name: "side".to_owned(),
        },
    ] {
        kernel.dispatch(command).await.unwrap();
    }
    kernel
        .attach(&fine, HostInjection::default())
        .await
        .unwrap();
    // Safe mode without a session picks the newest session outside a team.
    assert_eq!(kernel.recovery_address(None, None).unwrap(), Some(fine));
}

/// Nodes, branches and the open run of a session as `(path, every node, branches, run)`.
fn line(conn: &Connection, session: i64) -> (Vec<i64>, Vec<i64>, Vec<String>, Value) {
    let ids = |sql: &str| -> Vec<i64> {
        let mut stmt = conn.prepare(sql).unwrap();
        stmt.query_map([session], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    };
    let path = ids(
        "WITH RECURSIVE up(id) AS (
            SELECT head_node_id FROM branch WHERE session_id = ?1 AND id = 'main'
            UNION ALL SELECT n.parent_id FROM node n JOIN up ON n.id = up.id WHERE n.parent_id IS NOT NULL
         ) SELECT id FROM up ORDER BY id",
    );
    let nodes = ids("SELECT id FROM node WHERE session_id = ?1 ORDER BY id");
    let mut stmt = conn
        .prepare("SELECT id FROM branch WHERE session_id = ?1 ORDER BY id")
        .unwrap();
    let branches = stmt
        .query_map([session], |row| row.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    let run: String = conn
        .query_row(
            "SELECT json_object('status', r.status, 'tail', r.tail_node_id, 'draft', r.draft_json,
                'rev', (SELECT rev FROM branch WHERE session_id = ?1 AND id = 'main'),
                'exec', json((SELECT json_group_array(state) FROM (SELECT state FROM exec WHERE run_id = r.id ORDER BY call_node_id))),
                'steer', json((SELECT json_group_array(status || ':' || coalesce(reason, '')) FROM steer_queue WHERE run_id = r.id)))
             FROM run r WHERE r.session_id = ?1",
            [session],
            |row| row.get(0),
        )
        .unwrap();
    (path, nodes, branches, serde_json::from_str(&run).unwrap())
}

#[tokio::test]
async fn recovery_keeps_members_linear() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().join("data"),
        model: Arc::new(Idle),
        registry: Arc::new(Registry::new(Vec::new())),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let lead = kernel
        .open(workspace.clone(), HostInjection::default())
        .await
        .unwrap();
    let member = kernel
        .open(workspace.clone(), HostInjection::default())
        .await
        .unwrap();

    // Both members crash in the middle of a turn: a draft, a tool in flight, a pending approval
    // and a queued steer. Their owner holds no lock any more.
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let (lead_id, member_id) = (session_id(&conn, &lead), session_id(&conn, &member));
    let heads = db::write_tx(&mut conn, |tx| {
        let mut heads = Vec::new();
        for session in [lead_id, member_id] {
            tx.execute(
                "INSERT INTO node (session_id, kind, body, created_ms) VALUES (?1, 'inject', 'brief', 1)",
                [session],
            )?;
            let mut parent = tx.last_insert_rowid();
            let mut calls = Vec::new();
            for call in ["running", "asking"] {
                tx.execute(
                    "INSERT INTO node (session_id, parent_id, kind, call_id, body, meta_json, created_ms)
                     VALUES (?1, ?2, 'tool_call', ?3, '{}', '{\"tool\":\"bash\",\"args\":{}}', 2)",
                    params![session, parent, call],
                )?;
                parent = tx.last_insert_rowid();
                calls.push(parent);
            }
            tx.execute(
                "UPDATE branch SET head_node_id = ?1, rev = 3 WHERE session_id = ?2",
                params![parent, session],
            )?;
            tx.execute(
                "INSERT INTO run (session_id, branch_id, owner, turn_key, epoch, tail_node_id, status, draft_json, updated_ms, lock_protocol)
                 VALUES (?1, 'main', 'deadbeef02', 'turn', 1, ?2, 'running', ?3, 3, ?4)",
                params![
                    session,
                    parent,
                    json!({ "reasoning": "half thought", "text": "partial answer" }).to_string(),
                    db::WRITE_LOCK_PROTOCOL
                ],
            )?;
            let run = tx.last_insert_rowid();
            tx.execute(
                "INSERT INTO exec (call_node_id, run_id, class, state, lock_protocol) VALUES (?1, ?2, 'shell', 'intent', ?3)",
                params![calls[0], run, db::WRITE_LOCK_PROTOCOL],
            )?;
            tx.execute(
                "INSERT INTO exec (call_node_id, run_id, class, state, approval_fp, lock_protocol)
                 VALUES (?1, ?2, 'shell', 'awaiting', 'fp', ?3)",
                params![calls[1], run, db::WRITE_LOCK_PROTOCOL],
            )?;
            tx.execute(
                "INSERT INTO steer_queue (session_id, run_id, op_id, payload_json, status, created_ms)
                 VALUES (?1, ?2, 'steer', '[]', 'queued', 3)",
                params![session, run],
            )?;
            heads.push(parent);
        }
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [lead_id],
        )?;
        tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [lead_id])?;
        tx.execute(
            "INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, 1, ?2, ?3)",
            params![member_id, lead_id, heads[0]],
        )?;
        Ok(heads)
    })
    .unwrap();

    assert_eq!(kernel.recover_dead_runs().unwrap(), 2);
    for (session, old_head) in [(lead_id, heads[0]), (member_id, heads[1])] {
        let (path, nodes, branches, run) = line(&conn, session);
        // The sealed draft extends the one line: every node is on the path of `main`.
        assert_eq!(path, nodes, "session {session}");
        assert_eq!(branches, vec!["main".to_owned()]);
        assert_eq!(nodes.len(), 5);
        let sealed: Vec<(String, String, Option<i64>)> = {
            let mut stmt = conn
                .prepare("SELECT kind, body, parent_id FROM node WHERE session_id = ?1 AND id > ?2 ORDER BY id")
                .unwrap();
            stmt.query_map(params![session, old_head], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
        };
        assert_eq!(
            sealed,
            vec![
                (
                    "reasoning".to_owned(),
                    "half thought".to_owned(),
                    Some(old_head)
                ),
                (
                    "assistant".to_owned(),
                    "partial answer".to_owned(),
                    Some(nodes[3])
                ),
            ]
        );
        assert_eq!(
            run,
            json!({
                "status": "interrupted", "tail": nodes[4], "draft": "", "rev": 4,
                "exec": ["unknown", "denied"], "steer": ["unapplied:crashed"],
            })
        );
    }

    // After recovery the line stays closed to every other writer. Rollback plans, manual
    // compaction and branch commands fail, and the derived plugin projection of a read leaves
    // the line as it is.
    let before = [line(&conn, lead_id), line(&conn, member_id)];
    for addr in [&lead, &member] {
        let tip = kernel.snapshot(addr).unwrap().head.unwrap();
        let errors = [
            kernel
                .rollback_preflight(addr, FileRollbackPreflight { anchor: None, tip })
                .unwrap_err(),
            kernel
                .rollback_undo_preflight(addr, FileRollbackUndoPreflight { record: tip })
                .unwrap_err(),
            kernel
                .dispatch(KernelCommand::FileRollback {
                    addr: addr.clone(),
                    op: OpId(format!("{}-rollback", addr.session)),
                    plan_id: "plan".to_owned(),
                    plan_fp: "plan-fp".to_owned(),
                    choices: Vec::new(),
                })
                .await
                .unwrap_err(),
        ];
        for err in errors {
            assert_eq!(err.code(), "member_session", "{err}");
        }
        kernel.refresh_workspace_plugins(addr).await.unwrap();
        kernel.restore_host_overlay(addr).unwrap();
    }
    assert_eq!([line(&conn, lead_id), line(&conn, member_id)], before);
    // Manual handoff on an idle recovered member auto-settles dangling calls (no 409 conflict)
    // and keeps the branch linear even when the Idle model returns an empty note.
    for (addr, session) in [(&lead, lead_id), (&member, member_id)] {
        let err = kernel
            .dispatch(KernelCommand::Compact {
                addr: addr.clone(),
                op: OpId(format!("{}-compact", addr.session)),
            })
            .await
            .unwrap_err();
        assert_eq!(err.code(), "model", "{err}");
        let (path, nodes, branches, _) = line(&conn, session);
        assert_eq!(branches, vec!["main".to_owned()]);
        assert_eq!(path, nodes);
    }
}

/// Waits for `open` on the first decision of a run, then asks for `directive`.
struct Gated {
    open: watch::Receiver<bool>,
    directive: Directive,
}

impl LoopDriver for Gated {
    fn decide<'a>(&'a self, input: &'a DriverInput) -> BoxFuture<'a, Result<Directive, String>> {
        Box::pin(async move {
            Ok(match input.phase {
                DriverPhase::Ready => {
                    let mut open = self.open.clone();
                    open.wait_for(|open| *open)
                        .await
                        .map_err(|err| err.to_string())?;
                    self.directive.clone()
                }
                DriverPhase::ToolsPending => Directive::RunTools {},
                DriverPhase::ModelComplete => Directive::Finish {},
            })
        })
    }
}

#[tokio::test]
async fn member_runs_never_branch_or_park() {
    for (directive, expected) in [
        (
            Directive::SpawnSubtask {
                prompt: "inspect".to_owned(),
            },
            RunPhase::Failed,
        ),
        // The member falls back to the core driver instead of waiting for a person.
        (Directive::Park {}, RunPhase::Done),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let (open, gate) = watch::channel(false);
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: dir.path().join("data"),
            model: Arc::new(Idle),
            registry: Arc::new(Registry::new(vec![Contribution {
                origin: Origin::UserGlobal,
                plugin_id: "gated".to_owned(),
                order: 0,
                item: Item::Driver(Arc::new(Gated {
                    open: gate,
                    directive: directive.clone(),
                })),
            }])),
            streams: None,
            log_poll: None,
        })
        .unwrap();
        let addr = kernel
            .open(workspace, HostInjection::default())
            .await
            .unwrap();
        let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
        // The session joins a team after its run started, so only the paths that read the
        // identity again can stop it.
        kernel
            .dispatch(KernelCommand::Prompt {
                addr: addr.clone(),
                op: OpId("prompt".to_owned()),
                content: vec![ContentPart::Text {
                    text: "go".to_owned(),
                }],
                expected_head: None,
                turn_key: None,
                plan_implement: false,
            })
            .await
            .unwrap();
        let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
        let id = session_id(&conn, &addr);
        db::write_tx(&mut conn, |tx| {
            tx.execute(
                "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
                [id],
            )?;
            tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [id])?;
            Ok(())
        })
        .unwrap();
        open.send_replace(true);

        let mut phases = Vec::new();
        let mut errors = Vec::new();
        let end = loop {
            let env = events.next().await.expect("the event stream closed");
            match env.ev {
                ServerEvent::RunState { phase, .. } => {
                    phases.push(phase);
                    if !matches!(phase, RunPhase::Running) {
                        break phase;
                    }
                }
                ServerEvent::Error { code, .. } => errors.push(code),
                _ => {}
            }
        };
        assert_eq!(end, expected, "{directive:?}: {phases:?} {errors:?}");
        assert!(!phases.contains(&RunPhase::Parked), "{directive:?}");
        let (path, nodes, branches, _) = line(&conn, id);
        assert_eq!(branches, vec!["main".to_owned()], "{directive:?}");
        assert_eq!(path, nodes, "{directive:?}");
        if matches!(directive, Directive::SpawnSubtask { .. }) {
            assert_eq!(errors, vec!["member_session".to_owned()]);
        }
    }
}

#[tokio::test]
async fn member_context_control_and_idle_handoff_boundaries() {
    struct HandoffModel;
    impl Model for HandoffModel {
        fn family(&self) -> &str { "handoff" }
        fn complete<'a>(
            &'a self,
            _: ModelRequest,
            _: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            Box::pin(async {
                Ok(ModelTurn {
                    text: "## Goal\nContinue work.\n## Corrections in force\nNone.\n## Done and evidence\nDone.\n## Files and side effects\nNone.\n## Open items and waits\nWaiting on request #9.\n## Next step\nShip.\n## Do not redo\nNone.".to_owned(),
                    ..ModelTurn::default()
                })
            })
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().join("data"),
        model: Arc::new(HandoffModel),
        registry: Arc::new(Registry::new(Vec::new())),
        streams: None,
        log_poll: None,
    }).unwrap();
    let lead = kernel.open(workspace.clone(), HostInjection::default()).await.unwrap();
    let worker = kernel.open(workspace.clone(), HostInjection::default()).await.unwrap();
    let exited = kernel.open(workspace.clone(), HostInjection::default()).await.unwrap();

    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let (lead_id, worker_id, exited_id) = (
        session_id(&conn, &lead),
        session_id(&conn, &worker),
        session_id(&conn, &exited),
    );
    db::write_tx(&mut conn, |tx| {
        for id in [lead_id, worker_id, exited_id] {
            tx.execute("INSERT INTO node (session_id, kind, body, created_ms) VALUES (?1, 'user', 'brief', 1)", [id])?;
            tx.execute("UPDATE branch SET head_node_id = ?1, rev = 1 WHERE session_id = ?2", params![tx.last_insert_rowid(), id])?;
        }
        tx.execute("INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')", [lead_id])?;
        tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [lead_id])?;
        tx.execute("INSERT INTO member (session_id, team_id, status, wait_for) VALUES (?1, 1, 'active', '{\"kind\":\"inbox\",\"request_id\":9}')", [worker_id])?;
        tx.execute("INSERT INTO member (session_id, team_id, status) VALUES (?1, 1, 'exited')", [exited_id])?;
        Ok(())
    }).unwrap();

    // Active member SetConfig("context") succeeds on main, fails on non-main and exited.
    kernel.dispatch(KernelCommand::SetConfig {
        addr: worker.clone(),
        op: OpId("ctx-ok".into()),
        key: "context".into(),
        value: json!({ "ratio": 70 }),
    }).await.unwrap();
    let off_main = SessionAddr { session: worker.session.clone(), branch: "side".into() };
    let err = kernel.dispatch(KernelCommand::SetConfig {
        addr: off_main.clone(),
        op: OpId("ctx-side".into()),
        key: "context".into(),
        value: json!({ "ratio": 70 }),
    }).await.unwrap_err();
    assert_eq!(err.code(), "member_session");
    let err = kernel.dispatch(KernelCommand::SetConfig {
        addr: exited.clone(),
        op: OpId("ctx-exited".into()),
        key: "context".into(),
        value: json!({ "ratio": 70 }),
    }).await.unwrap_err();
    assert_eq!(err.code(), "member_session");
    let err = kernel.dispatch(KernelCommand::Compact {
        addr: exited.clone(),
        op: OpId("compact-exited".into()),
    }).await.unwrap_err();
    assert_eq!(err.code(), "member_session");

    // Idle active member with pending delivered mail allows Compact, preserves member.wait_for,
    // and wakes the member so pending mail is adopted after the checkpoint.
    let mut worker_events = kernel.subscribe(&worker, Cursor::Live).unwrap();
    db::write_tx(&mut conn, |tx| {
        tx.execute(
            "INSERT INTO message (id, sender_scope, op, body, target, created_ms) VALUES (1, 'person:1', 'op1', 'ping', ?1, 2)",
            [&worker.session],
        )?;
        tx.execute("INSERT INTO delivery (message_id, recipient, status) VALUES (1, ?1, 'delivered')", [worker_id])?;
        Ok(())
    }).unwrap();
    let ack = kernel.dispatch(KernelCommand::Compact {
        addr: worker.clone(),
        op: OpId("compact-ok".into()),
    }).await.unwrap();
    let node_id = ack.node.unwrap();
    loop {
        if let ServerEvent::RunState { phase, .. } = worker_events.next().await.unwrap().ev
            && !matches!(phase, RunPhase::Running)
        {
            break;
        }
    }
    let (delivery_status, adopted_node): (String, Option<i64>) = conn.query_row(
        "SELECT status, adopted_node FROM delivery WHERE message_id = 1 AND recipient = ?1",
        [worker_id],
        |r| Ok((r.get(0)?, r.get(1)?)),
    ).unwrap();
    assert_eq!(delivery_status, "picked_up");
    assert!(adopted_node.is_some_and(|n| n > node_id));
    let meta_raw: String = conn.query_row("SELECT meta_json FROM node WHERE id = ?1", [node_id], |r| r.get(0)).unwrap();
    let meta: Value = serde_json::from_str(&meta_raw).unwrap();
    assert_eq!(meta["refs"]["wait_for"]["request_id"], 9);
    let handoff_logged: bool = conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM change_log WHERE session_id = ?1 AND json_extract(payload_json, '$.ev.value.status') = 'team_handoff')",
        [worker_id],
        |r| r.get(0),
    ).unwrap();
    assert!(handoff_logged);

    // Archived team rejects both SetConfig("context") and Compact with member_session.
    db::write_tx(&mut conn, |tx| {
        tx.execute("UPDATE session SET archived = 1 WHERE id = ?1", [lead_id])?;
        Ok(())
    }).unwrap();
    assert_eq!(
        kernel.dispatch(KernelCommand::SetConfig {
            addr: worker.clone(),
            op: OpId("ctx-archived".into()),
            key: "context".into(),
            value: json!({ "ratio": 55 }),
        }).await.unwrap_err().code(),
        "member_session"
    );
    assert_eq!(
        kernel.dispatch(KernelCommand::Compact {
            addr: worker.clone(),
            op: OpId("compact-archived".into()),
        }).await.unwrap_err().code(),
        "member_session"
    );
}
