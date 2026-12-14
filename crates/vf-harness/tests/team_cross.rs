//! Contracts for posts between teams of one harness: frozen targets, the inbox switch, wake
//! limits and what each team sees.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::BoxFuture;
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use vf_harness::kernel::{Ack, Cursor, EventStream, KernelError, SessionKernel, db};
use vf_harness_proto::events::{KernelCommand, RunPhase, ServerEvent, TeamPreset};
use vf_harness_proto::team::TeamEvent;
use vf_harness_proto::tree::{OpId, SessionAddr};

fn text(text: &str) -> ModelTurn {
    ModelTurn {
        text: text.to_owned(),
        ..ModelTurn::default()
    }
}

fn send(id: &str, to: &str, body: &str) -> ModelTurn {
    ModelTurn {
        tool_calls: vec![ToolCallReq {
            call_id: id.to_owned(),
            name: "send".to_owned(),
            args: json!({ "to": to, "body": body, "needs_reply": true }),
            thought: None,
        }],
        ..ModelTurn::default()
    }
}

/// The lead of `alpha` asks the leads of `beta` and `gamma`. The other leads only read.
#[derive(Default)]
struct Leads {
    /// The lead sessions of beta and gamma, once they exist.
    others: Mutex<Option<(String, String)>>,
}

impl Model for Leads {
    fn family(&self) -> &str {
        "leads"
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let others = self.others.lock().unwrap().clone();
            Ok(match request.messages.last() {
                Some(Message::User { text: input, .. }) => match input.as_str() {
                    "alpha brief" => {
                        let (beta, _) = others.expect("beta and gamma exist");
                        send("first", &beta, "first ask")
                    }
                    "beta brief" | "gamma brief" => text("ready"),
                    "all hands" => text("ok all"),
                    input if input.ends_with("first ask") => text("beta saw it"),
                    other => panic!("unexpected input {other}"),
                },
                Some(Message::ToolResult { call_id, .. }) => {
                    let (beta, gamma) = others.expect("beta and gamma exist");
                    match call_id.as_str() {
                        // Beta's lead woke for the first ask, so its one wake is used.
                        "first" => send("second", &beta, "second ask"),
                        // Gamma takes no posts from other teams.
                        "second" => send("third", &gamma, "third ask"),
                        "third" => text("alpha done"),
                        other => panic!("unexpected result of {other}"),
                    }
                }
                other => panic!("unexpected input {other:?}"),
            })
        })
    }
}

fn op(name: &str) -> OpId {
    OpId(name.to_owned())
}

fn main_branch(session: &str) -> SessionAddr {
    SessionAddr {
        session: session.to_owned(),
        branch: "main".to_owned(),
    }
}

async fn create(kernel: &SessionKernel, workspace: &str, brief: &str) -> (i64, String) {
    let ack: Ack = kernel
        .dispatch(KernelCommand::CreateTeam {
            op: op(brief),
            workspace: workspace.to_owned(),
            preset: TeamPreset::WorkspaceWrite,
            brief: brief.to_owned(),
            selection: None,
            session_uid: None,
        })
        .await
        .unwrap();
    let result = ack.result.unwrap();
    (
        result["team"].as_i64().unwrap(),
        result["lead"].as_str().unwrap().to_owned(),
    )
}

/// Reads the branch log until the assistant said `said` and the run that said it ended.
async fn said_then_ended(events: &mut EventStream, said: &str) {
    let mut seen = false;
    loop {
        let event = tokio::time::timeout(Duration::from_secs(30), events.next())
            .await
            .expect("no event within 30 s")
            .expect("the event stream closed")
            .ev;
        match event {
            ServerEvent::NodeCommitted { node, .. } if node.body == said => seen = true,
            ServerEvent::RunState { phase, .. } if seen && phase != RunPhase::Running => {
                assert_eq!(phase, RunPhase::Done);
                return;
            }
            _ => {}
        }
    }
}

fn snapshot(kernel: &SessionKernel, team: i64) -> Value {
    serde_json::to_value(kernel.team_snapshot(team).unwrap()).unwrap()
}

/// `(body, to, from_team, deliveries)` of each post in a part of a snapshot.
fn posts(view: &Value, part: &str) -> Vec<(String, String, Value, Value)> {
    view[part]
        .as_array()
        .unwrap()
        .iter()
        .filter(|post| post["body"].is_string())
        .map(|post| {
            let deliveries: Vec<_> = post["deliveries"]
                .as_array()
                .unwrap()
                .iter()
                .map(|delivery| json!([delivery["to"], delivery["status"], delivery.get("reason")]))
                .collect();
            (
                post["body"].as_str().unwrap().to_owned(),
                post["to"].as_str().unwrap().to_owned(),
                post.get("from_team").cloned().unwrap_or(Value::Null),
                json!(deliveries),
            )
        })
        .collect()
}

/// Every event of `team` up to the snapshot's last sequence number.
async fn events(kernel: &SessionKernel, team: i64) -> Vec<(String, Value)> {
    let last = snapshot(kernel, team)["last_seq"].as_u64().unwrap();
    let mut stream = kernel.subscribe_team(team, 0).unwrap();
    let mut out = Vec::new();
    for seq in 1..=last {
        let event = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if let TeamEvent::Journal(event) = stream.next().await.unwrap() {
                    break event;
                }
            }
        })
        .await
        .unwrap();
        assert_eq!(event.seq, seq);
        out.push((event.kind, event.subject));
    }
    out
}

fn wake_limit(dir: &Path, team: i64, wakes: u64) {
    let mut conn = db::open(&dir.join("data/harness.sqlite")).unwrap();
    db::write_tx(&mut conn, |tx| {
        tx.execute(
            "UPDATE team SET budget = ?2 WHERE id = ?1",
            rusqlite::params![team, json!({ "wakes": wakes }).to_string()],
        )?;
        Ok(())
    })
    .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn fanout_freezes_targets_and_limits_wakes() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let workspace = workspace.to_string_lossy().into_owned();
    let model = Arc::new(Leads::default());
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        model.clone(),
        PermissionMode::Ask,
        None,
    )
    .unwrap();

    // Beta takes one wake from posts of models. Gamma takes no posts from other teams.
    let (beta, beta_lead) = create(&kernel, &workspace, "beta brief").await;
    let (gamma, gamma_lead) = create(&kernel, &workspace, "gamma brief").await;
    let mut beta_events = kernel
        .subscribe(&main_branch(&beta_lead), Cursor::After(0))
        .unwrap();
    let mut gamma_events = kernel
        .subscribe(&main_branch(&gamma_lead), Cursor::After(0))
        .unwrap();
    said_then_ended(&mut beta_events, "ready").await;
    said_then_ended(&mut gamma_events, "ready").await;
    wake_limit(dir.path(), beta, 1);
    // The switch is a plain value: setting it twice answers the same and changes nothing more.
    let gamma_seq = snapshot(&kernel, gamma)["last_seq"].clone();
    for _ in 0..2 {
        let closed = kernel
            .dispatch(KernelCommand::SetExternalInbox {
                team: gamma,
                enabled: false,
            })
            .await
            .unwrap();
        assert_eq!(closed.status.as_deref(), Some("updated"));
        assert_eq!(
            closed.result.unwrap(),
            json!({ "team": gamma, "receive_external": false })
        );
        let view = snapshot(&kernel, gamma);
        assert_eq!(
            (&view["receive_external"], &view["last_seq"]),
            (&json!(false), &gamma_seq)
        );
    }
    let missing = kernel
        .dispatch(KernelCommand::SetExternalInbox {
            team: 99,
            enabled: false,
        })
        .await
        .unwrap_err();
    assert!(matches!(missing, KernelError::NotFound(_)), "{missing}");
    *model.others.lock().unwrap() = Some((beta_lead.clone(), gamma_lead.clone()));

    // Alpha's lead asks beta twice and gamma once. Each target gets its own status.
    let (alpha, alpha_lead) = create(&kernel, &workspace, "alpha brief").await;
    let mut alpha_events = kernel
        .subscribe(&main_branch(&alpha_lead), Cursor::After(0))
        .unwrap();
    said_then_ended(&mut alpha_events, "alpha done").await;
    said_then_ended(&mut beta_events, "beta saw it").await;
    let refused = |to: &str, reason: &str| json!([[to, "refused", reason]]);
    let delivered = |to: &str, status: &str| json!([[to, status, null]]);
    assert_eq!(
        posts(&snapshot(&kernel, alpha), "activity"),
        [
            (
                "first ask".to_owned(),
                beta_lead.clone(),
                Value::Null,
                delivered(&beta_lead, "picked_up")
            ),
            (
                "second ask".to_owned(),
                beta_lead.clone(),
                Value::Null,
                refused(&beta_lead, "the team used its wakes")
            ),
            (
                "third ask".to_owned(),
                gamma_lead.clone(),
                Value::Null,
                refused(&gamma_lead, "the team does not take posts from other teams")
            ),
        ]
    );

    // Beta sees the post that reached it, as activity from alpha. Gamma sees nothing of alpha.
    let beta_view = snapshot(&kernel, beta);
    assert_eq!(
        posts(&beta_view, "activity"),
        [(
            "first ask".to_owned(),
            beta_lead.clone(),
            json!(alpha),
            delivered(&beta_lead, "picked_up")
        )]
    );
    assert_eq!(posts(&snapshot(&kernel, gamma), "activity"), []);
    assert!(!snapshot(&kernel, gamma).to_string().contains("ask"));
    let beta_feed = events(&kernel, beta).await;
    assert_eq!(beta_feed[2].0, "run_closed");
    assert_eq!(
        beta_feed[3],
        (
            "post".to_owned(),
            json!({ "from": alpha_lead, "from_team": alpha, "message": beta_view["activity"][0]["message"],
                "delivered": [beta_lead], "post": beta_view["activity"][0] })
        )
    );
    assert_eq!(beta_feed[4].0, "picked_up");
    assert_eq!(beta_feed[5].0, "run_closed");
    assert_eq!(beta_feed.len(), 6);

    // A person's post fans out to its own lead and both other leads. The list is frozen when it
    // commits: gamma refuses, and opening gamma later delivers nothing more. A person never
    // counts against wakes, so beta takes it although its wake is used.
    let ack = kernel
        .dispatch(KernelCommand::Post {
            op: op("all"),
            team: alpha,
            targets: vec!["lead".to_owned(), beta_lead.clone(), gamma_lead.clone()],
            body: "all hands".to_owned(),
            reply_to: None,
            needs_reply: false,
            selected_ids: Vec::new(),
        })
        .await
        .unwrap();
    let mut receipt = ack.result.unwrap()["deliveries"]
        .as_array()
        .unwrap()
        .clone();
    receipt.sort_by_key(|entry| entry["to"].as_str().unwrap().to_owned());
    let mut want = vec![
        json!({ "to": alpha_lead, "status": "delivered" }),
        json!({ "to": beta_lead, "status": "delivered" }),
        json!({ "to": gamma_lead, "status": "refused", "reason": "the team does not take posts from other teams" }),
    ];
    want.sort_by_key(|entry| entry["to"].as_str().unwrap().to_owned());
    assert_eq!(receipt, want);
    kernel
        .dispatch(KernelCommand::SetExternalInbox {
            team: gamma,
            enabled: true,
        })
        .await
        .unwrap();
    assert_eq!(snapshot(&kernel, gamma)["receive_external"], true);
    said_then_ended(&mut alpha_events, "ok all").await;
    said_then_ended(&mut beta_events, "ok all").await;

    // Each receiving team shows the person's post in its main view with only its own recipient.
    let beta_view = snapshot(&kernel, beta);
    let beta_main = posts(&beta_view, "main");
    assert_eq!(
        beta_main.last().unwrap(),
        &(
            "all hands".to_owned(),
            beta_lead.clone(),
            json!(alpha),
            delivered(&beta_lead, "picked_up")
        )
    );
    assert!(
        !beta_view["main"].to_string().contains(&gamma_lead)
            && !beta_view["activity"].to_string().contains(&gamma_lead),
        "beta never learns the rest of the list: {beta_view}"
    );
    let gamma_view = snapshot(&kernel, gamma);
    assert!(
        !gamma_view.to_string().contains("all hands"),
        "{gamma_view}"
    );
    let alpha_main = posts(&snapshot(&kernel, alpha), "main");
    assert_eq!(alpha_main.last().unwrap().0, "all hands");
    assert!(
        alpha_main
            .last()
            .unwrap()
            .3
            .as_array()
            .unwrap()
            .contains(&json!([
                gamma_lead,
                "refused",
                "the team does not take posts from other teams"
            ])),
        "opening gamma later never delivers the post again"
    );
    assert_eq!(
        alpha_main.last().unwrap().1,
        format!("lead,{beta_lead},{gamma_lead}")
    );

    // The recipient sees only its own delivery in a cross-team journal entry.
    for (kind, subject) in events(&kernel, beta).await {
        if kind == "post" && subject["from_team"] == alpha {
            let post = &subject["post"];
            assert_eq!(post["from_team"], alpha);
            assert!(
                post["deliveries"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|d| d["to"] == beta_lead)
            );
        }
    }

    // A model's post is bound to the call that made it, in the session of its own team.
    let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let sender: String = conn
        .query_row(
            "SELECT s.uid FROM message m JOIN node n ON n.id = m.source_node
             JOIN session s ON s.id = n.session_id WHERE m.body = 'first ask'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(sender, alpha_lead);
}
