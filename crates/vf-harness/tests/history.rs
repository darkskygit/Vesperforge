//! Contracts for the `history` tool: a call reads only its own committed path, in bounded pages.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rusqlite::params;
use serde_json::{Value, json};
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::BoxFuture;
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use vf_harness::kernel::{Cursor, HostInjection, SessionKernel, db};
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};

/// Answers a prompt `call` with one `history` call whose arguments come from `calls`, `think`
/// with visible reasoning, `quiet` with reasoning kept only as provider data, and anything else
/// with a reply. Every reasoning block and call carries provider data a page must never show.
struct Script {
    calls: Mutex<VecDeque<Value>>,
    count: Mutex<usize>,
}

const OPAQUE: &[u8] = b"opaque-replay-bytes";
const SIGNATURE: &str = "call-signature-bytes";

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
            Ok(match text.as_str() {
                "call" => {
                    let args = self.calls.lock().unwrap().pop_front().expect("queued args");
                    let mut count = self.count.lock().unwrap();
                    *count += 1;
                    ModelTurn {
                        tool_calls: vec![ToolCallReq {
                            call_id: format!("history-{count}"),
                            name: "history".to_owned(),
                            args,
                            thought: Some(SIGNATURE.to_owned()),
                        }],
                        ..ModelTurn::default()
                    }
                }
                "think" => ModelTurn {
                    reasoning: "visible thinking alpha".to_owned(),
                    opaque: Some(OPAQUE.to_vec()),
                    text: "answer after thinking".to_owned(),
                    ..ModelTurn::default()
                },
                "quiet" => ModelTurn {
                    opaque: Some(OPAQUE.to_vec()),
                    text: "answer with no shown thoughts".to_owned(),
                    ..ModelTurn::default()
                },
                other => ModelTurn {
                    text: format!("reply to {other}"),
                    ..ModelTurn::default()
                },
            })
        })
    }
}

struct Fixture {
    kernel: SessionKernel,
    script: Arc<Script>,
    ops: Mutex<usize>,
}

impl Fixture {
    fn op(&self) -> OpId {
        let mut ops = self.ops.lock().unwrap();
        *ops += 1;
        OpId(format!("op-{ops}"))
    }

    /// Runs one prompt on `addr` to its end.
    async fn prompt(&self, addr: &SessionAddr, text: &str) {
        let mut events = self.kernel.subscribe(addr, Cursor::Live).unwrap();
        self.kernel
            .dispatch(KernelCommand::Prompt {
                addr: addr.clone(),
                op: self.op(),
                content: vec![ContentPart::Text {
                    text: text.to_owned(),
                }],
                expected_head: None,
                turn_key: None,
                plan_implement: false,
            })
            .await
            .unwrap();
        loop {
            let env = tokio::time::timeout(Duration::from_secs(30), events.next())
                .await
                .expect("the run did not end within 30 s")
                .expect("the event stream closed");
            if let ServerEvent::RunState {
                branch_id, phase, ..
            } = env.ev
                && branch_id == addr.branch
                && phase != RunPhase::Running
            {
                assert_eq!(phase, RunPhase::Done);
                return;
            }
        }
    }

    /// Runs one `history` call on `addr` and returns its receipt `(content, is_error)`.
    async fn history(&self, addr: &SessionAddr, args: Value) -> (String, bool) {
        self.script.calls.lock().unwrap().push_back(args);
        self.prompt(addr, "call").await;
        let snap = self.kernel.snapshot(addr).unwrap();
        let turn_id = snap
            .nodes
            .iter()
            .rev()
            .find(|node| node.kind == NodeKind::User)
            .expect("a turn")
            .id;
        let detail = self.kernel.turn_detail(addr, turn_id, None).unwrap();
        let call = detail
            .steps
            .iter()
            .flat_map(|step| step.tool_calls.iter())
            .last()
            .expect("a receipt");
        assert!(
            call.output.len() <= 8 * 1024,
            "a page is {} bytes",
            call.output.len()
        );
        assert!(
            !call.output.contains("opaque-replay") && !call.output.contains(SIGNATURE),
            "{}",
            call.output
        );
        (call.output.clone(), call.is_error)
    }

    /// Runs one `history` call that must succeed and returns its page.
    async fn page(&self, addr: &SessionAddr, args: Value) -> Value {
        let (body, error) = self.history(addr, args).await;
        assert!(!error, "{body}");
        serde_json::from_str(&body).unwrap()
    }

    /// The id of the newest node of `kind` on `addr` whose body is `body`.
    fn node(&self, addr: &SessionAddr, kind: NodeKind, body: &str) -> i64 {
        self.kernel
            .snapshot(addr)
            .unwrap()
            .nodes
            .into_iter()
            .rev()
            .find(|node| node.kind == kind && node.body == body)
            .unwrap_or_else(|| panic!("no {kind:?} node {body:?}"))
            .id
    }
}

fn entries(page: &Value) -> &Vec<Value> {
    page["entries"].as_array().unwrap()
}

fn ids(page: &Value) -> Vec<i64> {
    entries(page)
        .iter()
        .map(|entry| entry["node"].as_i64().unwrap())
        .collect()
}

/// Revises node `target` of `addr` with an override, as a hook does.
fn append_override(data: &Path, addr: &SessionAddr, target: i64, body: &str) -> i64 {
    let mut conn = db::open(&data.join("harness.sqlite")).unwrap();
    db::write_tx(&mut conn, |tx| {
        let (session, head): (i64, i64) = tx.query_row(
            "SELECT b.session_id, b.head_node_id FROM branch b JOIN session s ON s.id = b.session_id
             WHERE s.uid = ?1 AND b.id = ?2",
            params![addr.session, addr.branch],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        tx.execute(
            "INSERT INTO node (session_id, parent_id, kind, body, meta_json, created_ms)
             VALUES (?1, ?2, 'override', ?3, ?4, 0)",
            params![
                session,
                head,
                body,
                json!({ "plugin_id": "fixture", "target": target }).to_string()
            ],
        )?;
        let id = tx.last_insert_rowid();
        tx.execute(
            "UPDATE branch SET head_node_id = ?1, rev = rev + 1 WHERE session_id = ?2 AND id = ?3",
            params![id, session, addr.branch],
        )?;
        Ok(id)
    })
    .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn ancestor_only_and_bounded() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let script = Arc::new(Script {
        calls: Mutex::new(VecDeque::new()),
        count: Mutex::new(0),
    });
    let f = Fixture {
        kernel: builtin::start_kernel(
            dir.path().join("data"),
            script.clone(),
            PermissionMode::Ask,
            None,
        )
        .unwrap(),
        script,
        ops: Mutex::new(0),
    };
    let main = f
        .kernel
        .open(workspace, HostInjection::default())
        .await
        .unwrap();

    f.prompt(&main, "first words alpha").await;
    let first = f.node(&main, NodeKind::User, "first words alpha");
    let answer = f.node(&main, NodeKind::Assistant, "reply to first words alpha");
    f.prompt(&main, "think").await;
    f.prompt(&main, "quiet").await;
    let thought = f.node(&main, NodeKind::Reasoning, "visible thinking alpha");
    let quiet = f.node(&main, NodeKind::Reasoning, "");
    let long: String = (0..800)
        .map(|line| format!("line {line} says \"ünïcode\" and \\ back\n"))
        .collect();
    assert!(long.len() > 3 * 8 * 1024);
    f.prompt(&main, &long).await;
    let long_node = f.node(&main, NodeKind::User, &long);

    // A sibling branch forks at the first answer and says something main never said.
    let fork = f
        .kernel
        .dispatch(KernelCommand::Fork {
            addr: main.clone(),
            op: f.op(),
            at: answer,
            name: "side".to_owned(),
        })
        .await
        .unwrap();
    let side = SessionAddr {
        session: main.session.clone(),
        branch: fork.branch.unwrap(),
    };
    f.prompt(&side, "sibling secret beta").await;
    let sibling = f.node(&side, NodeKind::User, "sibling secret beta");

    // By default a page shows the newest eight entries of the call's own path, without reasoning.
    let page = f.page(&main, json!({})).await;
    let shown = ids(&page);
    assert_eq!(shown.len(), 8, "{page}");
    assert!(shown.windows(2).all(|pair| pair[0] > pair[1]), "{shown:?}");
    let nodes = f.kernel.snapshot(&main).unwrap().nodes;
    assert!(
        shown
            .iter()
            .all(|id| nodes.iter().any(|node| node.id == *id)),
        "{shown:?}"
    );
    let call = nodes
        .iter()
        .rev()
        .find(|node| node.kind == NodeKind::ToolCall)
        .unwrap()
        .id;
    assert!(
        shown.iter().all(|id| *id < call),
        "the call reads only above itself"
    );
    assert!(!page.to_string().contains("sibling"));
    assert!(
        entries(&page)
            .iter()
            .all(|entry| entry["kind"] != "reasoning")
    );
    let excerpt = entries(&page)
        .iter()
        .find(|entry| entry["node"] == long_node)
        .expect("the long prompt is listed");
    assert_eq!(excerpt["kind"], "user");
    assert_eq!(excerpt["truncated"], true);
    assert!(excerpt["text"].as_str().unwrap().len() <= 512);
    assert!(page["next"].is_string());

    // Reasoning shows only when a call names it, and only its visible text.
    let page = f.page(&main, json!({ "kinds": ["reasoning"] })).await;
    assert_eq!(ids(&page), [quiet, thought]);
    assert_eq!(entries(&page)[0]["unavailable"], "no visible text");
    assert!(entries(&page)[0].get("text").is_none());
    assert_eq!(entries(&page)[1]["text"], "visible thinking alpha");

    // A query matches the visible text of the kinds the call reads. The reasoning page above does
    // not come back through its own receipt, and its call shows without its signature.
    let page = f
        .page(&main, json!({ "query": "visible thinking", "limit": 20 }))
        .await;
    assert_eq!(ids(&page), Vec::<i64>::new(), "{page}");
    let page = f
        .page(
            &main,
            json!({ "kinds": ["tool_call", "tool_result"], "limit": 20 }),
        )
        .await;
    let receipts: Vec<&Value> = entries(&page)
        .iter()
        .filter(|entry| entry["kind"] == "tool_result")
        .collect();
    assert_eq!(receipts.len(), 3, "{page}");
    assert!(receipts.iter().all(|entry| entry["text"]
        == "[an earlier history page, not shown again]"
        && entry["tool"] == "history"));
    let calls: Vec<&Value> = entries(&page)
        .iter()
        .filter(|entry| entry["kind"] == "tool_call")
        .collect();
    assert_eq!(calls.len(), 3);
    assert!(calls.iter().all(|entry| entry["state"] == "done"));
    let page = f.page(&main, json!({ "query": "alpha" })).await;
    assert_eq!(ids(&page), [answer, first]);

    // An override marks the text it revises and shows beside it.
    let revision = append_override(
        &dir.path().join("data"),
        &main,
        first,
        "first words, corrected",
    );
    let page = f.page(&main, json!({ "query": "first words" })).await;
    assert_eq!(ids(&page), [revision, answer, first], "{page}");
    assert_eq!(entries(&page)[0]["revises"], first);
    assert_eq!(entries(&page)[0]["kind"], "user");
    assert_eq!(entries(&page)[2]["overridden_by"], revision);

    // A node off the call's path does not exist for it: a sibling branch or a node after a fork.
    let (body, error) = f.history(&main, json!({ "node": sibling })).await;
    assert!(
        error && body == format!("node {sibling} is not on this path"),
        "{body}"
    );
    let (body, error) = f.history(&side, json!({ "node": long_node })).await;
    assert!(
        error && body == format!("node {long_node} is not on this path"),
        "{body}"
    );
    let (body, error) = f.history(&main, json!({ "node": thought })).await;
    assert!(error && body.contains("which `kinds` leaves out"), "{body}");
    let (body, error) = f.history(&main, json!({ "limit": 21 })).await;
    assert!(error, "{body}");

    // Pages go on where the one before stopped, with no entry twice, while the path grows.
    let first_page = f
        .page(&main, json!({ "kinds": ["user"], "limit": 2 }))
        .await;
    let cursor = first_page["next"].clone();
    let second_page = f
        .page(
            &main,
            json!({ "kinds": ["user"], "limit": 2, "before": cursor }),
        )
        .await;
    let (one, two) = (ids(&first_page), ids(&second_page));
    assert_eq!(two.len(), 2);
    assert!(
        one.last().unwrap() > two.first().unwrap(),
        "{one:?} {two:?}"
    );
    let (body, error) = f
        .history(
            &main,
            json!({ "kinds": ["assistant"], "limit": 2, "before": cursor }),
        )
        .await;
    assert!(error && body.contains("other kinds"), "{body}");
    let (body, error) = f
        .history(
            &side,
            json!({ "kinds": ["user"], "limit": 2, "before": cursor }),
        )
        .await;
    assert!(error && body.contains("another path"), "{body}");

    // One node reads in pieces that each fit a page and join to its whole text.
    let mut text = String::new();
    let mut args = json!({ "node": long_node, "kinds": ["user"] });
    let mut pieces = 0;
    loop {
        let page = f.page(&main, args.clone()).await;
        let entry = &entries(&page)[0];
        assert_eq!(entry["offset"], text.len());
        text.push_str(entry["text"].as_str().unwrap());
        pieces += 1;
        match page.get("next") {
            Some(next) => args["before"] = next.clone(),
            None => break,
        }
    }
    assert_eq!(text, long);
    assert!(pieces >= 3, "{pieces}");
}
