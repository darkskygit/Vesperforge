use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::sync::watch;
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::ext::SandboxMode;
use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};

use crate::builtin::{self, guard::PermissionMode};
use crate::ext::BoxFuture;
use crate::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use crate::kernel::{Cursor, HostInjection, SessionKernel, db};

/// Answers a prompt `<name>` with one write of `<name>.txt` and one shell write of
/// `<name>-shell.txt`, once `open` turns true, and ends the turn after the results.
struct Script {
    open: watch::Receiver<bool>,
}

impl Model for Script {
    fn family(&self) -> &str {
        "script"
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let Some(Message::User { text, .. }) = request.messages.last() else {
                return Ok(ModelTurn {
                    text: "done".to_owned(),
                    ..ModelTurn::default()
                });
            };
            let name = text.clone();
            let mut open = self.open.clone();
            let _ = open.wait_for(|open| *open).await;
            let call = |id: &str, tool: &str, args: Value| ToolCallReq {
                call_id: format!("{name}-{id}"),
                name: tool.to_owned(),
                args,
                thought: None,
            };
            Ok(ModelTurn {
                tool_calls: vec![
                    call(
                        "write",
                        "write",
                        json!({ "path": format!("{name}.txt"), "content": "x" }),
                    ),
                    call(
                        "bash",
                        "bash",
                        json!({ "command": format!("printf x > {name}-shell.txt") }),
                    ),
                ],
                ..ModelTurn::default()
            })
        })
    }
}

/// Events of one run until it ends or asks a person.
async fn until_settled(events: &mut crate::kernel::EventStream) -> Vec<ServerEvent> {
    let mut seen = Vec::new();
    loop {
        let env = tokio::time::timeout(Duration::from_secs(30), events.next())
            .await
            .expect("the run did not settle within 30 s")
            .expect("the event stream closed");
        let ev = env.ev;
        let settled = matches!(ev, ServerEvent::ApprovalRequested { .. })
            || matches!(
                ev,
                ServerEvent::RunState { phase, .. } if !matches!(phase, RunPhase::Running)
            );
        seen.push(ev);
        if settled {
            return seen;
        }
    }
}

/// The write and the shell result of a run, as `(body, is_error)`.
fn results(kernel: &SessionKernel, addr: &SessionAddr, name: &str) -> [(String, bool); 2] {
    let nodes = kernel.snapshot(addr).unwrap().nodes;
    ["write", "bash"].map(|id| {
        let node = nodes
            .iter()
            .find(|node| {
                node.kind == NodeKind::ToolResult
                    && node.call_id.as_deref() == Some(&format!("{name}-{id}"))
            })
            .unwrap_or_else(|| panic!("{name}: no {id} result in {nodes:?}"));
        let error = node
            .meta
            .as_ref()
            .is_some_and(|meta| meta["is_error"] == true);
        (node.body.clone(), error)
    })
}

#[tokio::test(flavor = "multi_thread")]
async fn policy_is_run_local_and_never_prompts() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let (open, gate) = watch::channel(false);
    // The process asks a person before every side effect.
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(Script { open: gate }),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let names = ["fine", "reader", "writer", "full"];
    let mut sessions = Vec::new();
    for name in names {
        let addr = kernel
            .open(workspace.clone(), HostInjection::default())
            .await
            .unwrap();
        let events = kernel.subscribe(&addr, Cursor::Live).unwrap();
        kernel
            .dispatch(KernelCommand::Prompt {
                addr: addr.clone(),
                op: OpId(format!("{name}-prompt")),
                content: vec![ContentPart::Text {
                    text: name.to_owned(),
                }],
                expected_head: None,
                turn_key: None,
                plan_implement: false,
            })
            .await
            .unwrap();
        sessions.push((name, addr, events));
    }

    // Three of the running sessions lead one team each, with its own preset.
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    db::write_tx(&mut conn, |tx| {
        for (team, (preset, addr)) in [
            ("read_only", &sessions[1].1),
            ("workspace_write", &sessions[2].1),
            ("full", &sessions[3].1),
        ]
        .into_iter()
        .enumerate()
        {
            let session = super::super::tree::session(tx, &addr.session)?.id;
            tx.execute(
                "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (?1, ?2, ?3, '{}')",
                rusqlite::params![team as i64 + 1, session, preset],
            )?;
            tx.execute(
                "INSERT INTO member (session_id, team_id) VALUES (?1, ?2)",
                rusqlite::params![session, team as i64 + 1],
            )?;
        }
        Ok(())
    })
    .unwrap();

    // The presets narrow the host ceiling, workspace write here, and never widen it.
    let boundary = |addr: &SessionAddr| {
        let session = super::super::tree::session(&conn, &addr.session)
            .unwrap()
            .id;
        let preset = super::run_policy(&conn, session).unwrap();
        preset.map(|preset| {
            let boundary = kernel
                .inner
                .plugin_host
                .run_boundary(&workspace, preset)
                .unwrap();
            (boundary.mode, boundary.allow_network)
        })
    };
    let expected = [
        None,
        Some((SandboxMode::ReadOnly, false)),
        Some((SandboxMode::WorkspaceWrite, false)),
        Some((SandboxMode::WorkspaceWrite, false)),
    ];
    for ((name, addr, _), expected) in sessions.iter().zip(expected) {
        assert_eq!(boundary(addr), expected, "{name}");
    }

    open.send_replace(true);
    let mut settled = Vec::new();
    for (name, addr, events) in &mut sessions {
        settled.push((*name, addr.clone(), until_settled(events).await));
    }
    let asked = |events: &[ServerEvent]| {
        events
            .iter()
            .any(|ev| matches!(ev, ServerEvent::ApprovalRequested { .. }))
    };
    let written = |file: &str| Path::new(&workspace).join(file).exists();

    // The fine-grained session keeps the launch default: its write waits for a person.
    let (_, fine, events) = &settled[0];
    assert!(asked(events), "{events:?}");
    assert!(!written("fine.txt"));
    kernel
        .dispatch(KernelCommand::Cancel { addr: fine.clone() })
        .await
        .unwrap();

    // No team run asks. Each ends on its own, and its sandbox matches its guard.
    for (name, addr, events) in &settled[1..] {
        assert!(!asked(events), "{name}: {events:?}");
        assert!(
            events.iter().any(|ev| matches!(
                ev,
                ServerEvent::RunState {
                    phase: RunPhase::Done,
                    ..
                }
            )),
            "{name}: {events:?}"
        );
        let [write, shell] = results(&kernel, addr, name);
        if *name == "reader" {
            assert!(write.1 && write.0.contains("Denied by policy"), "{write:?}");
            assert!(shell.1, "{shell:?}");
            assert!(!written("reader.txt") && !written("reader-shell.txt"));
        } else {
            assert!(!write.1 && !shell.1, "{name}: {write:?} {shell:?}");
            assert!(written(&format!("{name}.txt")));
            assert!(written(&format!("{name}-shell.txt")));
        }
    }
}
