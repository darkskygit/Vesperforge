use std::{
    path::Path,
    sync::{Arc, Barrier, Mutex},
};

use rusqlite::params;
use serde_json::{Value, json};
use vf_harness::{
    builtin::{self, guard::PermissionMode},
    ext::{
        BoxFuture, Contribution, Item, Origin, Registry, Tool, ToolCtx, ToolExtras, ToolOutput,
        ToolSpec,
        state::{StatePatch, StateSnapshot},
    },
    kernel::{
        Cursor, HostInjection, KernelConfig, KernelError, SessionKernel, db,
        model::{
            Delta, Message, Model, ModelCatalog, ModelError, ModelIdentity, ModelMetadata,
            ModelRequest, ModelSelection, ModelTurn, ToolCallReq,
        },
        plugin_store::RecordQuota,
    },
};
use vf_harness_proto::{
    events::{ContentPart, KernelCommand, RunPhase, ServerEvent},
    ext::{Record, RecordQuery},
    models::ModelStatus,
    tree::{AttachmentAudience, ExecClass, NodeKind, OpId, ReceiptQuery, ToolAttachment},
};

struct ModelFixture {
    catalog: ModelCatalog,
    seen: Mutex<Vec<ModelRequest>>,
    vision: bool,
}

impl Model for ModelFixture {
    fn family(&self) -> &str {
        "fixture"
    }
    fn catalog(&self) -> Option<&ModelCatalog> {
        Some(&self.catalog)
    }

    fn identity(&self, selection: Option<&ModelSelection>) -> Option<ModelIdentity> {
        Some(ModelIdentity {
            provider: "fixture".into(),
            protocol: "fixture".into(),
            model: selection?.model.clone(),
        })
    }

    fn model_metadata(&self) -> BoxFuture<'_, Option<ModelMetadata>> {
        Box::pin(async {
            let mut metadata = ModelMetadata::default();
            metadata.status.models.insert(
                "fixture".into(),
                ModelStatus {
                    input_modalities: Some(if self.vision {
                        vec!["text".into(), "image".into()]
                    } else {
                        vec!["text".into()]
                    }),
                    ..Default::default()
                },
            );
            Some(metadata)
        })
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let invoke = matches!(req.messages.last(), Some(Message::User { text, images, .. }) if text == "draw" && images.is_empty());
            self.seen.lock().unwrap().push(req);
            if invoke {
                return Ok(ModelTurn {
                    tool_calls: vec![ToolCallReq {
                        call_id: "image-tool".into(),
                        name: "emit_images".into(),
                        args: json!({}),
                        thought: None,
                    }],
                    ..Default::default()
                });
            }
            Ok(ModelTurn {
                text: "done".into(),
                ..Default::default()
            })
        })
    }
}

struct AttachmentTool {
    spec: ToolSpec,
    attachments: Mutex<Vec<ToolAttachment>>,
}

impl Tool for AttachmentTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::ok("Images ready\nThe text remains available.") })
    }

    fn call_with_extras<'a>(
        &'a self,
        _: Value,
        _: &'a ToolCtx,
        _: Option<&'a StateSnapshot>,
    ) -> BoxFuture<'a, (ToolOutput, StatePatch, ToolExtras)> {
        Box::pin(async {
            (
                ToolOutput::ok("Images ready\nThe text remains available."),
                StatePatch::default(),
                ToolExtras {
                    attachments: self.attachments.lock().unwrap().clone(),
                    backend_task: None,
                },
            )
        })
    }
}

fn start(dir: &Path, vision: bool) -> (SessionKernel, Arc<ModelFixture>, Arc<AttachmentTool>) {
    let model = Arc::new(ModelFixture {
        catalog: ModelCatalog::new(vec!["fixture".to_owned()], |_| Vec::new()).unwrap(),
        seen: Mutex::default(),
        vision,
    });
    let tool = Arc::new(AttachmentTool {
        spec: ToolSpec {
            name: "emit_images".into(),
            description: "Emit images".into(),
            parameters: json!({"type": "object"}),
            class: ExecClass::Plugin,
        },
        attachments: Mutex::default(),
    });
    let mut items = builtin::core_contributions_with_memory(PermissionMode::FullAccess, false);
    items.push(Contribution {
        origin: Origin::UserGlobal,
        plugin_id: "images".into(),
        order: 0,
        item: Item::Tool(tool.clone()),
    });
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.join("state"),
        model: model.clone(),
        registry: Arc::new(Registry::new(items)),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    (kernel, model, tool)
}

#[test]
fn record_retention_and_cursor_are_independent_of_session_writes() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, _, _) = start(dir.path(), false);
    let store = kernel.plugin_store().scope("records", None).unwrap();
    let now = db::now_ms();
    let records = [
        (now - 2 * 86_400_000, "a"),
        (now - 1, "b"),
        (now, "c"),
        (now, "d"),
    ]
    .map(|(ts_ms, s)| Record {
        id: None,
        stream: "samples".into(),
        entity_id: "entity".into(),
        ts_ms,
        payload: json!(s),
    });

    for quota in [
        RecordQuota {
            max_rows: 2,
            max_bytes: u32::MAX,
            retention_days: 1,
        },
        RecordQuota {
            max_rows: 500,
            max_bytes: 32,
            retention_days: 1,
        },
    ] {
        let mut dialogue = db::open(&dir.path().join("state/harness.sqlite")).unwrap();
        db::write_tx(&mut dialogue, |tx| {
            tx.execute("INSERT INTO writer_protocol (protocol) SELECT protocol FROM writer_protocol LIMIT 0", [])?;
            std::thread::scope(|scope| scope.spawn(|| store.append_records(&records, quota)).join().unwrap())?;
            Ok(())
        }).unwrap();
        let mut query = RecordQuery {
            stream: "samples".into(),
            entity_id: Some("entity".into()),
            since_ms: None,
            until_ms: None,
            before_id: None,
            limit: 1,
        };
        let recent = store.records(&query).unwrap().pop().unwrap();
        assert_eq!(recent.payload, "d");
        query.before_id = recent.id;
        let older = store.records(&query).unwrap().pop().unwrap();
        assert_eq!(older.payload, "c");
        query.before_id = older.id;
        assert!(store.records(&query).unwrap().is_empty());
    }
    store.upsert_live("entity", now, &json!(2)).unwrap();
    store.upsert_live("entity", now - 1, &json!(1)).unwrap();
    assert_eq!(store.live("entity").unwrap(), Some((now, json!(2))));
    assert!(store.upsert_live(&"a".repeat(129), now, &json!(0)).is_err());
    let mut invalid = records[0].clone();
    for (stream, entity_id) in [
        ("a".repeat(129), String::new()),
        ("a".into(), "b".repeat(257)),
    ] {
        invalid.stream = stream;
        invalid.entity_id = entity_id;
        assert!(
            store
                .append_records(&[invalid.clone()], RecordQuota::default())
                .is_err()
        );
    }
    let other = kernel.plugin_store().scope("other", None).unwrap();
    assert!(other.live("entity").unwrap().is_none());
}

#[test]
fn document_cas_rejects_conflicts_credentials_and_symlinks() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir(&workspace).unwrap();
    let (kernel, _, _) = start(dir.path(), false);
    let docs = kernel.plugin_documents("docs", Some(&workspace)).unwrap();
    assert_eq!(
        docs.put("settings", "preset", Some(0), json!(1))
            .unwrap()
            .rev,
        1
    );
    let barrier = Barrier::new(2);
    let results = std::thread::scope(|scope| {
        let one = scope.spawn(|| {
            barrier.wait();
            docs.put("settings", "preset", Some(1), json!(2))
        });
        let two = scope.spawn(|| {
            barrier.wait();
            docs.put("settings", "preset", Some(1), json!(3))
        });
        [one.join().unwrap(), two.join().unwrap()]
    });
    assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
    assert_eq!(
        results
            .iter()
            .filter(|r| matches!(r, Err(KernelError::Conflict(_))))
            .count(),
        1
    );
    assert_eq!(docs.get("settings", "preset").unwrap().unwrap().rev, 2);
    assert!(matches!(
        docs.put(
            "settings",
            "secret",
            None,
            json!({"auth": "Bearer fixture-token"})
        ),
        Err(KernelError::Invalid(_))
    ));
    assert!(docs.get("settings", "../preset").is_err());
    let alias = dir.path().join("workspace-link");
    std::os::unix::fs::symlink(&workspace, &alias).unwrap();
    let alias_docs = kernel.plugin_documents("docs", Some(&alias)).unwrap();
    assert_eq!(
        alias_docs.get("settings", "preset").unwrap(),
        docs.get("settings", "preset").unwrap()
    );

    let outside = dir.path().join("outside");
    std::fs::create_dir(&outside).unwrap();
    std::os::unix::fs::symlink(&outside, workspace.join(".vf/plugins/docs/escape")).unwrap();
    assert!(docs.put("escape", "preset", None, json!(true)).is_err());
    assert!(!outside.join("preset.json").exists());
    let user = kernel.plugin_documents("docs", None).unwrap();
    assert!(
        user.put("settings", "secret", None, json!("Bearer fixture-token"))
            .is_ok()
    );
    let db = rusqlite::Connection::open(dir.path().join("state/plugin_store.sqlite")).unwrap();
    assert_eq!(db.query_row(
        "SELECT value_json FROM plugin_doc WHERE plugin_id='docs' AND collection='settings' AND doc_key='secret'",
        [], |row| row.get::<_, String>(0),
    ).unwrap(), json!("Bearer fixture-token").to_string());
    assert!(!dir.path().join("state/plugins/docs/settings/secret.json").exists());
}

#[tokio::test(start_paused = true)]
async fn tool_images_obey_audience_budget_and_model_modalities() {
    for vision in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let (kernel, model, tool) = start(dir.path(), vision);
        assert!(kernel.refresh_models().await.reachable);
        let workspace = dir.path().join("workspace");
        std::fs::create_dir(&workspace).unwrap();
        let addr = kernel
            .open(workspace.clone(), HostInjection::default())
            .await
            .unwrap();
        for turn in 0..2 {
            let first = turn * 4;
            *tool.attachments.lock().unwrap() = (first..first + 4)
                .map(|i| ToolAttachment {
                    blob_hash: kernel.blobs().put(&[i], "image/png").unwrap(),
                    mime: "image/png".into(),
                    meta: None,
                    summary: None,
                    audience: match i % 4 {
                        0 => AttachmentAudience::UserOnly,
                        1 => AttachmentAudience::ModelOnly,
                        _ => AttachmentAudience::Both,
                    },
                })
                .collect();
            let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
            kernel
                .dispatch(KernelCommand::Prompt {
                    addr: addr.clone(),
                    op: OpId(format!("images-{turn}")),
                    content: vec![ContentPart::Text {
                        text: "draw".into(),
                    }],
                    expected_head: kernel.snapshot(&addr).unwrap().head,
                    turn_key: None,
                    plan_implement: false,
                })
                .await
                .unwrap();
            loop {
                match stream.next().await.expect("run stream ended").ev {
                    ServerEvent::RunState {
                        phase: RunPhase::Done,
                        ..
                    } => break,
                    ServerEvent::RunState {
                        phase: RunPhase::Running,
                        ..
                    } => {}
                    ServerEvent::RunState { phase, .. } => {
                        panic!(
                            "unexpected image turn phase {phase:?}: {:?}",
                            kernel.snapshot(&addr).unwrap().failure
                        )
                    }
                    _ => {}
                }
            }
        }
        let seen = model.seen.lock().unwrap();
        assert!(seen.last().unwrap().messages.iter().any(|message| {
            matches!(message, Message::ToolResult { content, .. } if content.contains("The text remains available."))
        }));
        let images: Vec<_> = seen
            .last()
            .unwrap()
            .messages
            .iter()
            .filter_map(|m| match m {
                Message::User { images, .. } => Some(images),
                _ => None,
            })
            .flatten()
            .map(|image| image.data[0])
            .collect();
        if vision {
            assert_eq!(images, [1, 5, 6, 7]);
        } else {
            assert!(images.is_empty());
        }
        let snapshot = kernel.snapshot(&addr).unwrap();
        assert!(
            snapshot
                .nodes
                .iter()
                .filter(|node| node.kind == NodeKind::ToolResult)
                .all(|node| node.blobs.len() == 3)
        );
        let copy = kernel
            .copy_path(&addr, snapshot.head.unwrap(), workspace)
            .unwrap();
        assert!(
            kernel
                .snapshot(&copy)
                .unwrap()
                .nodes
                .iter()
                .filter(|node| node.kind == NodeKind::ToolResult)
                .all(|node| node.blobs.len() == 3)
        );
        let query = ReceiptQuery {
            before_ms: None, before_task_id: None, include_global: false,
            before_node_id: None,
            tool_name: None,
            status: Some("done".into()),
            pinned_only: false,
            with_attachments: false,
            limit: 100,
            session_uid: None,
        };
        assert_eq!(kernel.plugin_receipts("images", &query).unwrap().len(), 2);
        let mut conn = db::open(&dir.path().join("state/harness.sqlite")).unwrap();
        db::write_tx(&mut conn, |tx| {
            tx.execute("DELETE FROM session WHERE uid=?1", params![addr.session])?;
            Ok(())
        })
        .unwrap();
        assert!(kernel.plugin_receipts("images", &query).unwrap().is_empty());
    }
}

#[test]
fn pins_keep_originals_and_prebuilt_variants_alive() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, _, _) = start(dir.path(), false);
    let blobs = kernel.blobs();
    let original = blobs.put(b"original", "image/png").unwrap();
    let variant = blobs.put(b"variant", "image/png").unwrap();
    blobs.pin("images", &original, Some("keep")).unwrap();
    assert!(blobs.variant(&original, 512).unwrap().is_none());
    blobs
        .put_variant(&original, 512, &variant, "image/png")
        .unwrap();
    let conn = db::open(&dir.path().join("state/harness.sqlite")).unwrap();
    conn.execute("UPDATE upload_pin SET expires_ms=0", [])
        .unwrap();
    blobs.collect_garbage().unwrap();
    let (bytes, mime) = blobs.get(&original).unwrap().unwrap();
    assert_eq!(bytes, b"original");
    assert_eq!(mime, "image/png");
    assert_eq!(
        blobs.variant(&original, 512).unwrap().unwrap().0,
        b"variant"
    );
    blobs.pin("images", &original, None).unwrap();
    blobs.collect_garbage().unwrap();
    assert!(blobs.get(&original).unwrap().is_none());
    assert!(blobs.variant(&original, 512).unwrap().is_none());
}
