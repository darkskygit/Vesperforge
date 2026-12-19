use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use tokio::sync::Notify;
use vf_harness::builtin;
use vf_harness::builtin::guard::PermissionMode;
use vf_harness::ext::BoxFuture;
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq};
use vf_harness::kernel::{Cursor, HostInjection, SessionKernel};
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent, TeamPreset};
use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};

struct ScriptedModel {
    steps: Mutex<Vec<ModelTurn>>,
    seen_tools: Mutex<Vec<Vec<String>>>,
    seen_tool_results: Mutex<Vec<(String, String)>>,
}

impl ScriptedModel {
    fn new(steps: Vec<ModelTurn>) -> Self {
        Self {
            steps: Mutex::new(steps),
            seen_tools: Mutex::new(Vec::new()),
            seen_tool_results: Mutex::new(Vec::new()),
        }
    }
}

impl Model for ScriptedModel {
    fn family(&self) -> &str {
        "session-tools-test"
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        _sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        self.seen_tools.lock().unwrap().push(
            req.tools
                .iter()
                .map(|tool| tool.name.clone())
                .collect::<Vec<_>>(),
        );
        for msg in &req.messages {
            if let vf_harness::kernel::model::Message::ToolResult {
                call_id, content, ..
            } = msg
            {
                self.seen_tool_results
                    .lock()
                    .unwrap()
                    .push((call_id.clone(), content.clone()));
            }
        }
        let mut steps = self.steps.lock().unwrap();
        let next = if steps.is_empty() {
            ModelTurn {
                text: "done".to_owned(),
                ..ModelTurn::default()
            }
        } else {
            steps.remove(0)
        };
        Box::pin(async move { Ok(next) })
    }
}

async fn run_prompt_to_done(
    kernel: &SessionKernel,
    addr: &SessionAddr,
    op: &str,
    text: &str,
) {
    let mut events = kernel.subscribe(addr, Cursor::Live).unwrap();
    kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId(op.to_owned()),
            expected_head: None,
            content: vec![ContentPart::Text {
                text: text.to_owned(),
            }],
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    loop {
        let ev = events.next().await.unwrap().ev;
        if matches!(
            ev,
            ServerEvent::RunState {
                phase: RunPhase::Done,
                ..
            }
        ) {
            break;
        }
    }
}

#[tokio::test]
async fn solo_session_list_and_read_work_across_permission_modes() {
    for (idx, mode) in [
        PermissionMode::Plan,
        PermissionMode::SandboxAuto,
        PermissionMode::FullAccess,
    ]
    .into_iter()
    .enumerate()
    {
        let dir = tempfile::tempdir().unwrap();
        let ws_a = dir.path().join("ws_a");
        let ws_b = dir.path().join("ws_b");
        std::fs::create_dir(&ws_a).unwrap();
        std::fs::create_dir(&ws_b).unwrap();

        let model = Arc::new(ScriptedModel::new(vec![
            ModelTurn {
                text: "alpha answer".to_owned(),
                ..ModelTurn::default()
            },
            ModelTurn {
                text: "beta answer".to_owned(),
                ..ModelTurn::default()
            },
        ]));
        let kernel = builtin::start_kernel(dir.path().join("data"), model.clone(), mode, None)
            .unwrap();
        let alpha = kernel.open(ws_a.clone(), HostInjection::default()).await.unwrap();
        let beta = kernel.open(ws_b.clone(), HostInjection::default()).await.unwrap();

        run_prompt_to_done(&kernel, &alpha, &format!("p-a-{idx}"), "alpha question").await;
        run_prompt_to_done(&kernel, &beta, &format!("p-b-{idx}"), "beta question").await;

        {
            let mut steps = model.steps.lock().unwrap();
            steps.push(ModelTurn {
                tool_calls: vec![
                    ToolCallReq {
                        call_id: "c-list".to_owned(),
                        name: "session_list".to_owned(),
                        args: json!({ "status": "active", "limit": 10 }),
                        thought: None,
                    },
                    ToolCallReq {
                        call_id: "c-list-dot".to_owned(),
                        name: "session_list".to_owned(),
                        args: json!({ "workspace": "." }),
                        thought: None,
                    },
                    ToolCallReq {
                        call_id: "c-read".to_owned(),
                        name: "session_read".to_owned(),
                        args: json!({ "session": beta.session, "limit": 10, "include_tools": false }),
                        thought: None,
                    },
                ],
                ..ModelTurn::default()
            });
            steps.push(ModelTurn {
                text: "inspected".to_owned(),
                ..ModelTurn::default()
            });
        }
        run_prompt_to_done(&kernel, &alpha, &format!("p-inspect-{idx}"), "inspect sessions").await;

        let snap = kernel.snapshot(&alpha).unwrap();
        let find_result = |call_id: &str| -> &str {
            snap.nodes
                .iter()
                .find(|n| n.kind == NodeKind::ToolResult && n.call_id.as_deref() == Some(call_id))
                .map(|n| n.body.as_str())
                .unwrap_or_else(|| panic!("missing tool result for {call_id} in mode {mode:?}"))
        };

        let list_all: Value = serde_json::from_str(find_result("c-list")).unwrap();
        assert_eq!(list_all["total_count"], 2);
        let sessions = list_all["sessions"].as_array().unwrap();
        assert!(sessions.iter().any(|s| s["session"] == alpha.session && s["is_current"] == true));
        assert!(sessions.iter().any(|s| s["session"] == beta.session && s["is_current"] == false));

        let list_dot: Value = serde_json::from_str(find_result("c-list-dot")).unwrap();
        assert_eq!(list_dot["total_count"], 1);
        assert_eq!(list_dot["sessions"][0]["session"], alpha.session);

        let read_beta: Value = serde_json::from_str(find_result("c-read")).unwrap();
        assert_eq!(read_beta["session"], beta.session);
        assert_eq!(read_beta["kind"], "single");
        assert_eq!(read_beta["truncated"], false);
        let turns = read_beta["turns"].as_array().unwrap();
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0]["text"], "beta question");
        assert_eq!(turns[1]["text"], "beta answer");

        kernel.shutdown().await;
    }
}

#[tokio::test]
async fn team_lead_can_inspect_and_worker_is_hidden_and_refused() {
    struct TeamReadModel {
        lead_uid: Mutex<String>,
        worker_uid: Mutex<String>,
        solo_uid: String,
        lead_step: AtomicUsize,
        worker_step: AtomicUsize,
        worker_done: Arc<AtomicBool>,
        worker_finished: Arc<Notify>,
        worker_saw_session_tools: Mutex<Option<bool>>,
        lead_saw_session_tools: Mutex<Option<bool>>,
    }

    impl Model for TeamReadModel {
        fn family(&self) -> &str {
            "team-read-test"
        }

        fn complete<'a>(
            &'a self,
            req: ModelRequest,
            _sink: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            let lead_uid = self.lead_uid.lock().unwrap().clone();
            let cache_key = req.cache_key.clone().unwrap_or_default();
            if cache_key == self.solo_uid {
                return Box::pin(async {
                    Ok(ModelTurn {
                        text: "solo reply".to_owned(),
                        ..ModelTurn::default()
                    })
                });
            }
            let has_session_tools = req
                .tools
                .iter()
                .any(|t| matches!(t.name.as_str(), "session_list" | "session_read"));
            if cache_key == lead_uid {
                *self.lead_saw_session_tools.lock().unwrap() = Some(has_session_tools);
                let step = self.lead_step.fetch_add(1, Ordering::SeqCst);
                let solo_uid = self.solo_uid.clone();
                let worker_done = self.worker_done.clone();
                let worker_finished = self.worker_finished.clone();
                let worker_uid_slot = &self.worker_uid;
                return Box::pin(async move {
                    match step {
                        0 => Ok(ModelTurn {
                            tool_calls: vec![ToolCallReq {
                                call_id: "spawn-1".to_owned(),
                                name: "start_member".to_owned(),
                                args: json!({ "name": "worker1", "brief": "do task" }),
                                thought: None,
                            }],
                            ..ModelTurn::default()
                        }),
                        1 => {
                            if !worker_done.load(Ordering::SeqCst) {
                                worker_finished.notified().await;
                            }
                            let worker_uid = worker_uid_slot.lock().unwrap().clone();
                            Ok(ModelTurn {
                                tool_calls: vec![
                                    ToolCallReq {
                                        call_id: "lead-list".to_owned(),
                                        name: "session_list".to_owned(),
                                        args: json!({ "status": "all" }),
                                        thought: None,
                                    },
                                    ToolCallReq {
                                        call_id: "lead-read-solo".to_owned(),
                                        name: "session_read".to_owned(),
                                        args: json!({ "session": solo_uid }),
                                        thought: None,
                                    },
                                    ToolCallReq {
                                        call_id: "lead-read-worker".to_owned(),
                                        name: "session_read".to_owned(),
                                        args: json!({ "session": worker_uid }),
                                        thought: None,
                                    },
                                ],
                                ..ModelTurn::default()
                            })
                        }
                        _ => Ok(ModelTurn {
                            text: "lead done".to_owned(),
                            ..ModelTurn::default()
                        }),
                    }
                });
            }

            // Subordinate worker: session_list/session_read must be hidden AND refused if called.
            *self.worker_uid.lock().unwrap() = cache_key;
            *self.worker_saw_session_tools.lock().unwrap() = Some(has_session_tools);
            let w_step = self.worker_step.fetch_add(1, Ordering::SeqCst);
            let solo_uid = self.solo_uid.clone();
            let worker_done = self.worker_done.clone();
            let worker_finished = self.worker_finished.clone();
            Box::pin(async move {
                match w_step {
                    0 => Ok(ModelTurn {
                        tool_calls: vec![
                            ToolCallReq {
                                call_id: "w-list".to_owned(),
                                name: "session_list".to_owned(),
                                args: json!({}),
                                thought: None,
                            },
                            ToolCallReq {
                                call_id: "w-read".to_owned(),
                                name: "session_read".to_owned(),
                                args: json!({ "session": solo_uid }),
                                thought: None,
                            },
                        ],
                        ..ModelTurn::default()
                    }),
                    _ => {
                        worker_done.store(true, Ordering::SeqCst);
                        worker_finished.notify_one();
                        Ok(ModelTurn {
                            text: "worker finished".to_owned(),
                            ..ModelTurn::default()
                        })
                    }
                }
            })
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("ws");
    std::fs::create_dir(&workspace).unwrap();

    // Create a solo session first so we have its uid for the team model.
    let seed_model = Arc::new(ScriptedModel::new(vec![ModelTurn {
        text: "seed".to_owned(),
        ..ModelTurn::default()
    }]));
    let seed_kernel = builtin::start_kernel(
        dir.path().join("data"),
        seed_model,
        PermissionMode::FullAccess,
        None,
    )
    .unwrap();
    let solo = seed_kernel
        .open(workspace.clone(), HostInjection::default())
        .await
        .unwrap();
    run_prompt_to_done(&seed_kernel, &solo, "seed-p", "hello from solo").await;
    seed_kernel.shutdown().await;

    let model = Arc::new(TeamReadModel {
        lead_uid: Mutex::new(String::new()),
        worker_uid: Mutex::new(String::new()),
        solo_uid: solo.session.clone(),
        lead_step: AtomicUsize::new(0),
        worker_step: AtomicUsize::new(0),
        worker_done: Arc::new(AtomicBool::new(false)),
        worker_finished: Arc::new(Notify::new()),
        worker_saw_session_tools: Mutex::new(None),
        lead_saw_session_tools: Mutex::new(None),
    });
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        model.clone(),
        PermissionMode::FullAccess,
        None,
    )
    .unwrap();

    let ack = kernel
        .dispatch(KernelCommand::CreateTeam {
            op: OpId("ct-ro".to_owned()),
            workspace: workspace.to_string_lossy().into_owned(),
            preset: TeamPreset::ReadOnly,
            brief: "inspect sessions".to_owned(),
            selection: None,
            session_uid: None,
            attachments: Vec::new(),
        })
        .await
        .unwrap();
    let res = ack.result.unwrap();
    let lead_uid = res["lead"].as_str().unwrap().to_owned();
    *model.lead_uid.lock().unwrap() = lead_uid.clone();
    let lead_addr = SessionAddr {
        session: lead_uid.clone(),
        branch: "main".to_owned(),
    };

    let mut lead_events = kernel.subscribe(&lead_addr, Cursor::Live).unwrap();
    loop {
        let ev = lead_events.next().await.unwrap().ev;
        if matches!(
            ev,
            ServerEvent::RunState {
                phase: RunPhase::Done,
                ..
            }
        ) {
            break;
        }
    }

    assert_eq!(
        *model.lead_saw_session_tools.lock().unwrap(),
        Some(true),
        "team lead must see session_list and session_read"
    );
    assert_eq!(
        *model.worker_saw_session_tools.lock().unwrap(),
        Some(false),
        "subordinate team worker must not see session_list or session_read"
    );

    let worker_uid = model.worker_uid.lock().unwrap().clone();
    assert!(!worker_uid.is_empty());
    let worker_addr = SessionAddr {
        session: worker_uid.clone(),
        branch: "main".to_owned(),
    };
    let worker_snap = kernel.snapshot(&worker_addr).unwrap();
    let worker_results: Vec<&str> = worker_snap
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::ToolResult)
        .map(|n| n.body.as_str())
        .collect();
    assert_eq!(worker_results.len(), 2);
    for body in worker_results {
        assert!(
            body.contains("only a single-agent session or a team lead can inspect other sessions"),
            "unexpected worker refusal: {body}"
        );
    }

    // Lead's read of solo and its own worker must both succeed (even in ReadOnly preset).
    let lead_snap = kernel.snapshot(&lead_addr).unwrap();
    let solo_read = lead_snap
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::ToolResult && n.call_id.as_deref() == Some("lead-read-solo"))
        .map(|n| n.body.as_str())
        .expect("lead should be able to read solo session");
    let parsed_solo: Value = serde_json::from_str(solo_read).unwrap();
    assert_eq!(parsed_solo["session"], solo.session);
    let worker_read = lead_snap
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::ToolResult && n.call_id.as_deref() == Some("lead-read-worker"))
        .map(|n| n.body.as_str())
        .expect("lead should be able to read its own worker");
    let parsed_worker: Value = serde_json::from_str(worker_read).unwrap();
    assert_eq!(parsed_worker["session"], worker_uid);

    // Now have the solo session attempt to read the subordinate worker directly (must be denied
    // with a hint pointing to the team lead) and read the team lead (must succeed with kind=team).
    kernel.shutdown().await;

    let solo_check_model = Arc::new(ScriptedModel::new(vec![
        ModelTurn {
            tool_calls: vec![
                ToolCallReq {
                    call_id: "solo-read-worker".to_owned(),
                    name: "session_read".to_owned(),
                    args: json!({ "session": worker_uid }),
                    thought: None,
                },
                ToolCallReq {
                    call_id: "solo-read-lead".to_owned(),
                    name: "session_read".to_owned(),
                    args: json!({ "session": lead_uid }),
                    thought: None,
                },
            ],
            ..ModelTurn::default()
        },
        ModelTurn {
            text: "checked".to_owned(),
            ..ModelTurn::default()
        },
    ]));
    let kernel2 = builtin::start_kernel(
        dir.path().join("data"),
        solo_check_model,
        PermissionMode::FullAccess,
        None,
    )
    .unwrap();
    run_prompt_to_done(&kernel2, &solo, "solo-check-team", "read team").await;
    let solo_snap = kernel2.snapshot(&solo).unwrap();
    let worker_res = solo_snap
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::ToolResult && n.call_id.as_deref() == Some("solo-read-worker"))
        .unwrap();
    let lead_res = solo_snap
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::ToolResult && n.call_id.as_deref() == Some("solo-read-lead"))
        .unwrap();
    assert!(
        worker_res.body.contains(&lead_uid),
        "reading subordinate worker must hint team lead {lead_uid}, got: {}",
        worker_res.body
    );
    let team_view: Value = serde_json::from_str(&lead_res.body).unwrap();
    assert_eq!(team_view["kind"], "team");
    assert_eq!(team_view["session"], lead_uid);
    assert!(team_view["members"].as_array().unwrap().len() >= 2);
    kernel2.shutdown().await;
}

#[tokio::test]
async fn session_read_truncation_keeps_valid_json_and_newest_turns() {
    let dir = tempfile::tempdir().unwrap();
    let ws = dir.path().join("ws");
    std::fs::create_dir(&ws).unwrap();

    let big_old = "A".repeat(14 * 1024);
    let big_mid = "B".repeat(14 * 1024);
    let newest_reply = "NEWEST_TURN_MARKER_999";

    let model = Arc::new(ScriptedModel::new(vec![
        ModelTurn {
            text: big_old.clone(),
            ..ModelTurn::default()
        },
        ModelTurn {
            text: big_mid.clone(),
            ..ModelTurn::default()
        },
        ModelTurn {
            text: newest_reply.to_owned(),
            ..ModelTurn::default()
        },
    ]));
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        model.clone(),
        PermissionMode::FullAccess,
        None,
    )
    .unwrap();
    let target = kernel.open(ws.clone(), HostInjection::default()).await.unwrap();
    let reader = kernel.open(ws.clone(), HostInjection::default()).await.unwrap();

    run_prompt_to_done(&kernel, &target, "t1", "OLDEST_TURN_MARKER_111").await;
    run_prompt_to_done(&kernel, &target, "t2", "MIDDLE_TURN_MARKER_222").await;
    run_prompt_to_done(&kernel, &target, "t3", "newest question").await;

    // Also test a single oversized body with multi-byte UTF-8 characters.
    let huge_single = kernel.open(ws.clone(), HostInjection::default()).await.unwrap();
    {
        let mut steps = model.steps.lock().unwrap();
        steps.push(ModelTurn {
            text: "界".repeat(12 * 1024),
            ..ModelTurn::default()
        });
    }
    run_prompt_to_done(&kernel, &huge_single, "t4", "utf8 question").await;

    {
        let mut steps = model.steps.lock().unwrap();
        steps.push(ModelTurn {
            tool_calls: vec![
                ToolCallReq {
                    call_id: "r-multi".to_owned(),
                    name: "session_read".to_owned(),
                    args: json!({ "session": target.session, "limit": 20 }),
                    thought: None,
                },
                ToolCallReq {
                    call_id: "r-single".to_owned(),
                    name: "session_read".to_owned(),
                    args: json!({ "session": huge_single.session, "limit": 5 }),
                    thought: None,
                },
            ],
            ..ModelTurn::default()
        });
        steps.push(ModelTurn {
            text: "done reading".to_owned(),
            ..ModelTurn::default()
        });
    }
    run_prompt_to_done(&kernel, &reader, "r1", "read both").await;

    // Inspect the full tool results delivered to the model (snapshot truncates large bodies to 4 KiB).
    let seen = model.seen_tool_results.lock().unwrap();
    let multi_body = seen
        .iter()
        .find(|(id, _)| id == "r-multi")
        .map(|(_, body)| body.as_str())
        .expect("missing r-multi tool result");
    let single_body = seen
        .iter()
        .find(|(id, _)| id == "r-single")
        .map(|(_, body)| body.as_str())
        .expect("missing r-single tool result");

    assert!(
        multi_body.len() <= 24 * 1024,
        "multi-turn output exceeded 24 KiB: {}",
        multi_body.len()
    );
    let parsed_multi: Value =
        serde_json::from_str(multi_body).expect("truncated multi-turn output must be valid JSON");
    assert_eq!(parsed_multi["truncated"], true);
    let turns = parsed_multi["turns"].as_array().unwrap();
    assert!(
        turns.iter().any(|t| t["text"] == newest_reply),
        "newest turn must be preserved when dropping oldest turns"
    );
    assert!(
        !turns
            .iter()
            .any(|t| t["text"] == "OLDEST_TURN_MARKER_111"),
        "oldest turn should have been dropped to fit 24 KiB"
    );

    assert!(
        single_body.len() <= 24 * 1024,
        "single-turn UTF-8 output exceeded 24 KiB: {}",
        single_body.len()
    );
    let parsed_single: Value =
        serde_json::from_str(single_body).expect("truncated single-turn output must be valid JSON");
    assert_eq!(parsed_single["truncated"], true);
    let single_turns = parsed_single["turns"].as_array().unwrap();
    assert_eq!(single_turns.len(), 1);
    assert!(
        single_turns[0]["text"]
            .as_str()
            .unwrap()
            .ends_with("... [truncated]")
    );

    kernel.shutdown().await;
}
