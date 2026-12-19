//! Deterministic tests for team model catalog injection and heterogeneous member selection.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use serde_json::json;
use vf_harness::builtin;
use vf_harness::builtin::guard::PermissionMode;
use vf_harness::ext::BoxFuture;
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelCatalog, ModelError, ModelMetadata, ModelRequest, ModelTurn,
    ToolCallReq,
};
use vf_harness::kernel::{Cursor, KernelConfig, SessionKernel, db};
use vf_harness_proto::events::{KernelCommand, RunPhase, ServerEvent, TeamPreset};
use vf_harness_proto::models::{Effort, ModelCatalogStatus, ModelSelection, ModelState, ModelStatus};
use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};

const GIB: u64 = 1024 * 1024 * 1024;

#[tokio::test]
async fn team_lead_model_catalog_injection_and_heterogeneous_start_member() {
    struct CatalogModel {
        catalog: ModelCatalog,
        metadata: ModelMetadata,
        lead_uid: Mutex<String>,
        lead_calls: Mutex<usize>,
        captured: Mutex<Vec<(Option<String>, ModelRequest)>>,
    }

    impl Model for CatalogModel {
        fn family(&self) -> &str {
            "fixture"
        }

        fn catalog(&self) -> Option<&ModelCatalog> {
            Some(&self.catalog)
        }

        fn model_metadata(&self) -> BoxFuture<'_, Option<ModelMetadata>> {
            let metadata = self.metadata.clone();
            Box::pin(async move { Some(metadata) })
        }

        fn model_metadata_result(&self) -> BoxFuture<'_, Result<ModelMetadata, String>> {
            let metadata = self.metadata.clone();
            Box::pin(async move { Ok(metadata) })
        }

        fn complete<'a>(
            &'a self,
            req: ModelRequest,
            _sink: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            let key = req.cache_key.clone();
            let is_lead = key.as_deref() == Some(self.lead_uid.lock().unwrap().as_str());
            self.captured.lock().unwrap().push((key, req));
            if !is_lead {
                return Box::pin(async {
                    Ok(ModelTurn {
                        text: "worker finished".to_owned(),
                        ..ModelTurn::default()
                    })
                });
            }
            let mut calls = self.lead_calls.lock().unwrap();
            let step = *calls;
            *calls += 1;
            match step {
                0 => Box::pin(async {
                    Ok(ModelTurn {
                        tool_calls: vec![
                            ToolCallReq {
                                call_id: "m-omit-effort".to_owned(),
                                name: "start_member".to_owned(),
                                args: json!({
                                    "name": "fast-worker",
                                    "brief": "use cold model with omitted effort",
                                    "selection": { "model": "Qwen3.8-9B" }
                                }),
                                thought: None,
                            },
                            ToolCallReq {
                                call_id: "m-upper-effort".to_owned(),
                                name: "start_member".to_owned(),
                                args: json!({
                                    "name": "deep-worker",
                                    "brief": "use uppercase effort",
                                    "selection": { "model": "Qwen3.8-27B", "effort": "High" }
                                }),
                                thought: None,
                            },
                            ToolCallReq {
                                call_id: "m-downgrade".to_owned(),
                                name: "start_member".to_owned(),
                                args: json!({
                                    "name": "plain-worker",
                                    "brief": "downgrade effort for non-reasoning model",
                                    "selection": { "model": "Plain-7B", "effort": "HIGH" }
                                }),
                                thought: None,
                            },
                            ToolCallReq {
                                call_id: "m-bad".to_owned(),
                                name: "start_member".to_owned(),
                                args: json!({
                                    "name": "bad-worker",
                                    "brief": "should fail with catalog list",
                                    "selection": { "model": "Missing-99B" }
                                }),
                                thought: None,
                            },
                        ],
                        ..ModelTurn::default()
                    })
                }),
                _ => Box::pin(async {
                    Ok(ModelTurn {
                        text: "lead done".to_owned(),
                        ..ModelTurn::default()
                    })
                }),
            }
        }
    }

    let catalog = ModelCatalog::new(
        vec![
            "Qwen3.8-27B".to_owned(),
            "Qwen3.8-9B".to_owned(),
            "Plain-7B".to_owned(),
        ],
        |id| match id {
            "Qwen3.8-27B" | "Qwen3.8-9B" => {
                vec![Effort::None, Effort::Low, Effort::Medium, Effort::High]
            }
            _ => Vec::new(),
        },
    )
    .unwrap();
    let mut models_status = BTreeMap::new();
    models_status.insert(
        "Qwen3.8-27B".to_owned(),
        ModelStatus {
            state: Some(ModelState::Loaded),
            resident_wired_bytes: Some((17.2 * GIB as f64) as u64),
            input_modalities: Some(vec!["text".to_owned(), "image".to_owned()]),
            ..ModelStatus::default()
        },
    );
    models_status.insert(
        "Qwen3.8-9B".to_owned(),
        ModelStatus {
            state: Some(ModelState::Cold),
            estimated_wired_bytes: Some((6.1 * GIB as f64) as u64),
            ..ModelStatus::default()
        },
    );
    let metadata = ModelMetadata {
        windows: BTreeMap::new(),
        status: ModelCatalogStatus {
            models: models_status,
            wired_limit_bytes: Some(96 * GIB),
            models_dir: None,
            config_path: None,
        },
    };
    let model = Arc::new(CatalogModel {
        catalog,
        metadata,
        lead_uid: Mutex::new(String::new()),
        lead_calls: Mutex::new(0),
        captured: Mutex::new(Vec::new()),
    });

    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("ws");
    std::fs::create_dir(&workspace).unwrap();
    let registry = Arc::new(vf_harness::ext::Registry::new(builtin::core_contributions(
        PermissionMode::FullAccess,
    )));
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().join("data"),
        model: model.clone(),
        registry,
        streams: None,
        log_poll: None,
    })
    .unwrap();

    let ack = kernel
        .dispatch(KernelCommand::CreateTeam {
            op: OpId("ct-models".to_owned()),
            workspace: workspace.to_string_lossy().into_owned(),
            preset: TeamPreset::WorkspaceWrite,
            brief: "delegate across models".to_owned(),
            selection: Some(ModelSelection {
                model: "Qwen3.8-27B".to_owned(),
                effort: Effort::Auto,
            }),
            session_uid: None,
            attachments: Vec::new(),
        })
        .await
        .unwrap();
    let lead_uid = ack.result.unwrap()["lead"].as_str().unwrap().to_owned();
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

    // Wait for all 3 spawned workers to finish their runs as well.
    let worker_uids: Vec<(String, String)> = {
        let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
        let mut stmt = conn
            .prepare(
                "SELECT s.uid, s.title FROM member m JOIN session s ON s.id = m.session_id
                 WHERE m.started_by IS NOT NULL",
            )
            .unwrap();
        let rows = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap();
        rows.collect::<rusqlite::Result<Vec<_>>>().unwrap()
    };
    assert_eq!(worker_uids.len(), 3, "expected 3 spawned workers: {worker_uids:?}");
    for (uid, _) in &worker_uids {
        let addr = SessionAddr {
            session: uid.clone(),
            branch: "main".to_owned(),
        };
        let mut stream = kernel.subscribe(&addr, Cursor::After(0)).unwrap();
        loop {
            if matches!(
                stream.next().await.unwrap().ev,
                ServerEvent::RunState {
                    phase: RunPhase::Done,
                    ..
                }
            ) {
                break;
            }
        }
    }

    // 1. Verify Lead's first request injected catalog in user_prefix, NOT Message::System.
    let captured = model.captured.lock().unwrap();
    let (_, lead_req) = captured
        .iter()
        .find(|(k, _)| k.as_deref() == Some(lead_uid.as_str()))
        .expect("lead request missing");
    let mut saw_lead_protocol = false;
    for msg in &lead_req.messages {
        if let Message::System { text } = msg {
            assert!(
                !text.contains("Team model catalog"),
                "dynamic model catalog must NEVER be injected into Message::System"
            );
            if text.contains("pass selection: { model, effort } to start_member") {
                saw_lead_protocol = true;
            }
        }
    }
    assert!(saw_lead_protocol, "LEAD_ROLE_PROTOCOL must include static selection rule");
    let first_user = lead_req
        .messages
        .iter()
        .find_map(|m| match m {
            Message::User { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .expect("lead user message missing");
    assert!(first_user.starts_with("<system-reminder>\nTeam model catalog (wired limit 96.0 GiB, currently loaded 17.2 GiB):"));
    assert!(first_user.contains("Qwen3.8-27B [loaded 17.2 GiB, efforts: auto/none/low/medium/high, vision]"));
    assert!(first_user.contains("Qwen3.8-9B [cold ~6.1 GiB, efforts: auto/none/low/medium/high]"));

    // 2. Verify invalid model error listed available models.
    let snap = kernel.snapshot(&lead_addr).unwrap();
    let bad_err = snap
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::ToolResult && n.call_id.as_deref() == Some("m-bad"))
        .expect("missing error result for bad model");
    assert!(bad_err.body.contains("Missing-99B is unavailable"));
    assert!(bad_err.body.contains("Available models:"));
    assert!(bad_err.body.contains("Qwen3.8-27B"));
    assert!(bad_err.body.contains("Qwen3.8-9B"));

    // 3. Verify each worker received its exact normalized ModelSelection.
    let find_worker_selection = |title: &str| {
        let uid = worker_uids
            .iter()
            .find(|(_, t)| t == title)
            .map(|(u, _)| u.as_str())
            .unwrap();
        captured
            .iter()
            .find(|(k, _)| k.as_deref() == Some(uid))
            .and_then(|(_, req)| req.selection.clone())
    };
    assert_eq!(
        find_worker_selection("fast-worker"),
        Some(ModelSelection {
            model: "Qwen3.8-9B".to_owned(),
            effort: Effort::Auto,
        })
    );
    assert_eq!(
        find_worker_selection("deep-worker"),
        Some(ModelSelection {
            model: "Qwen3.8-27B".to_owned(),
            effort: Effort::High,
        })
    );
    assert_eq!(
        find_worker_selection("plain-worker"),
        Some(ModelSelection {
            model: "Plain-7B".to_owned(),
            effort: Effort::Auto,
        })
    );

    kernel.shutdown().await;
}
