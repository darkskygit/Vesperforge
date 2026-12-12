//! Portable history must survive a move to a different database and workspace.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rusqlite::Connection;
use serde_json::{Value, json};
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, Usage,
};
use vf_harness::kernel::{Cursor, HostInjection, KernelConfig, SessionKernel, db};
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::rollback::{
    FileRollbackBlocked, FileRollbackFileState, FileRollbackOutcome, FileRollbackUndoPreflight,
};
use vf_harness_proto::tree::{OpId, SessionAddr};

const CONTENT: &[u8] = b"\0shared attachment\xff\n";

#[derive(Default)]
struct Answer(Mutex<Vec<ModelRequest>>);

impl Model for Answer {
    fn family(&self) -> &str {
        "fixture"
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        _sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        self.0.lock().unwrap().push(req);
        Box::pin(async {
            Ok(ModelTurn {
                provider: "fixture".into(),
                protocol: "script".into(),
                model: "example".into(),
                reasoning: "reason".into(),
                text: "answer".into(),
                opaque: Some(b"provider-state".to_vec()),
                response_id: Some("provider-response".into()),
                usage: Usage {
                    input: Some(12),
                    output: Some(3),
                    ..Default::default()
                },
                ..Default::default()
            })
        })
    }
}

fn start(dir: &Path) -> (SessionKernel, Connection) {
    start_with(dir, Arc::new(Answer::default()))
}

fn start_with(dir: &Path, model: Arc<Answer>) -> (SessionKernel, Connection) {
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.to_owned(),
        model,
        registry: Arc::new(Registry::new(vec![])),
    })
    .unwrap();
    (kernel, db::open(&dir.join("harness.sqlite")).unwrap())
}

fn object_counts(conn: &Connection) -> Vec<(String, i64)> {
    let mut stmt = conn.prepare(
        "SELECT name FROM sqlite_schema WHERE type = 'table' AND name GLOB 'ap_*' ORDER BY name"
    ).unwrap();
    let names: Vec<String> = stmt
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    names
        .into_iter()
        .map(|name| {
            let size = count(conn, &name);
            (name, size)
        })
        .collect()
}

fn count(db: &Connection, table: &str) -> i64 {
    db.query_row(&format!("SELECT count(*) FROM {table}"), [], |row| {
        row.get(0)
    })
    .unwrap()
}

async fn prompt(kernel: &SessionKernel, addr: &SessionAddr) -> String {
    prompt_with_op(kernel, addr, "prompt").await
}

async fn prompt_with_op(kernel: &SessionKernel, addr: &SessionAddr, op: &str) -> String {
    let mime = "application/octet-stream";
    let hash = kernel.blobs().put(CONTENT, mime).unwrap();
    let blob = ContentPart::Blob {
        hash: hash.clone(),
        mime: mime.into(),
    };
    let mut events = kernel.subscribe(addr, Cursor::Live).unwrap();
    kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId(op.into()),
            content: vec![
                blob.clone(),
                ContentPart::Text {
                    text: "question".into(),
                },
                blob,
            ],
            expected_head: None,
            turn_key: None,
        })
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(event) = events.next().await {
            if let ServerEvent::RunState { phase, .. } = event.ev
                && phase != RunPhase::Running
            {
                assert_eq!(phase, RunPhase::Done);
                return;
            }
        }
        panic!("stream closed before the answer");
    })
    .await
    .unwrap();
    hash
}

async fn config(kernel: &SessionKernel, addr: &SessionAddr, key: &str) {
    kernel
        .dispatch(KernelCommand::SetConfig {
            addr: addr.clone(),
            op: OpId(key.into()),
            key: key.into(),
            value: json!(true),
        })
        .await
        .unwrap();
}

#[tokio::test]
async fn round_trip_keeps_shared_history_detached_nodes_and_deduplicated_attachments() {
    let source = tempfile::tempdir().unwrap();
    let (kernel, sql) = start(source.path());
    let main = kernel
        .open(source.path().to_owned(), HostInjection::default())
        .await
        .unwrap();
    let hash = prompt(&kernel, &main).await;
    let shared = kernel.snapshot(&main).unwrap();
    let fork = kernel
        .dispatch(KernelCommand::Fork {
            addr: main.clone(),
            op: OpId("fork".into()),
            at: shared.head.unwrap(),
            name: "案二".into(),
        })
        .await
        .unwrap()
        .branch
        .unwrap();
    let other = SessionAddr {
        session: main.session.clone(),
        branch: fork.clone(),
    };
    config(&kernel, &other, "other").await;
    config(&kernel, &main, "detached").await;
    kernel
        .dispatch(KernelCommand::MoveHead {
            addr: main.clone(),
            op: OpId("move".into()),
            to: shared.head.unwrap(),
            expected_rev: shared.rev + 1,
        })
        .await
        .unwrap();
    sql.execute(
        "UPDATE session SET title = 'history', active_branch = ?1",
        [&fork],
    )
    .unwrap();
    let unrelated = kernel
        .open(source.path().to_owned(), HostInjection::default())
        .await
        .unwrap();
    config(&kernel, &unrelated, "unrelated").await;
    kernel.blobs().put(b"private upload", "text/plain").unwrap();
    let bytes = kernel.export_session(&main.session).unwrap();
    assert_eq!(bytes, kernel.export_session(&main.session).unwrap());
    assert_eq!(
        bytes
            .windows(CONTENT.len())
            .filter(|w| *w == CONTENT)
            .count(),
        1
    );
    for excluded in [
        "unrelated",
        "private upload",
        "provider-state",
        "provider-response",
    ] {
        assert!(
            !bytes
                .windows(excluded.len())
                .any(|w| w == excluded.as_bytes())
        );
    }

    let dest = tempfile::tempdir().unwrap();
    let (target, db) = start(dest.path());
    let first = target.import_session(dest.path().into(), &bytes).unwrap();
    let objects = object_counts(&db);
    assert!(objects.iter().any(|(_, size)| *size > 0));
    drop(target);
    let (target, _) = start(dest.path());
    let second = target.import_session(dest.path().into(), &bytes).unwrap();
    assert_eq!(object_counts(&db), objects);
    assert_ne!(first.session, main.session);
    assert_ne!(first.session, second.session);
    assert_eq!(second.branch, fork);
    let branch = target.snapshot(&second).unwrap();
    let base = target
        .snapshot(&SessionAddr {
            session: second.session.clone(),
            branch: "main".into(),
        })
        .unwrap();
    assert_eq!(branch.nodes[..base.nodes.len()], base.nodes);
    assert_eq!(branch.nodes.last().unwrap().body, "other");
    assert_eq!(branch.branches.len(), 2);
    assert!(branch.branches.iter().any(|b| b.name == "案二"));
    assert_eq!(base.rev, shared.rev + 2);
    assert_ne!(base.head, shared.head);
    assert_eq!(base.nodes[0].blobs, shared.nodes[0].blobs);
    assert_eq!(base.nodes[0].meta, shared.nodes[0].meta);
    assert_ne!(base.nodes[1].gen_id, shared.nodes[1].gen_id);
    assert_eq!(base.nodes[1].gen_id, base.nodes[2].gen_id);
    assert!(base.nodes.iter().all(|n| n.session_uid == second.session));
    assert!(base.run.is_none() && base.approvals.is_empty() && base.steer.is_empty());
    assert_eq!(count(&db, "node WHERE body = 'detached'"), 2);
    assert_eq!(
        count(
            &db,
            "generation WHERE tokens_in = 12 AND tokens_out = 3 AND response_id IS NULL"
        ),
        2
    );
    assert_eq!(count(&db, "session WHERE title = 'history'"), 2);
    let root: String = db
        .query_row("SELECT workspace_root FROM session LIMIT 1", [], |r| {
            r.get(0)
        })
        .unwrap();
    assert_eq!(
        Path::new(&root).canonicalize().unwrap(),
        dest.path().canonicalize().unwrap()
    );
    for table in [
        "upload_pin",
        "provider_opaque",
        "run",
        "exec",
        "op_receipt",
        "steer_queue",
    ] {
        assert_eq!(count(&db, table), 0, "{table}");
    }
    target.blobs().collect_garbage().unwrap();
    assert_eq!(target.blobs().get(&hash).unwrap().unwrap().0, CONTENT);
    let first_nodes = target.snapshot(&first).unwrap().nodes;
    config(&target, &second, "prompt").await;
    assert_eq!(target.snapshot(&first).unwrap().nodes, first_nodes);
    assert_eq!(
        target.snapshot(&second).unwrap().nodes.len(),
        branch.nodes.len() + 1
    );
}

#[tokio::test]
async fn corrupt_or_aborted_import_leaves_no_session_or_blob() {
    let source = tempfile::tempdir().unwrap();
    let (kernel, _) = start(source.path());
    let addr = kernel
        .open(source.path().into(), HostInjection::default())
        .await
        .unwrap();
    let hash = prompt(&kernel, &addr).await;
    let bytes = kernel.export_session(&addr.session).unwrap();
    let dest = tempfile::tempdir().unwrap();
    let (target, sql) = start(dest.path());
    let original = object_counts(&sql);
    for n in [0, 1, bytes.len() / 2, bytes.len() - 1] {
        assert!(
            target
                .import_session(dest.path().into(), &bytes[..n])
                .is_err()
        );
        let mut bad = bytes.clone();
        bad[n] ^= 1;
        assert!(target.import_session(dest.path().into(), &bad).is_err());
    }
    sql.execute_batch(
        "CREATE TRIGGER reject_branch BEFORE INSERT ON branch
        BEGIN SELECT RAISE(ABORT, 'reject branch'); END;",
    )
    .unwrap();
    let error = target
        .import_session(dest.path().into(), &bytes)
        .unwrap_err();
    assert!(error.to_string().contains("reject branch"), "{error}");
    for table in [
        "session",
        "node",
        "branch",
        "generation",
        "node_blob",
        "upload_pin",
        "change_log",
    ] {
        assert_eq!(count(&sql, table), 0, "{table}");
    }
    assert_eq!(object_counts(&sql), original);
    assert!(target.blobs().get(&hash).unwrap().is_none());
}

#[tokio::test]
async fn tool_links_remap_without_replaying_approvals_or_sandbox_grants() {
    let source = tempfile::tempdir().unwrap();
    let (kernel, sql) = start(source.path());
    let addr = kernel
        .open(source.path().into(), HostInjection::default())
        .await
        .unwrap();
    sql.execute_batch(r#"
        INSERT INTO node (id, session_id, parent_id, kind, call_node_id, call_id, meta_json, created_ms) VALUES
            (10,1,NULL,'tool_call',NULL,'one','{"tool":"example","args":{},"thought":"private-signature"}',1),
            (11,1,10,'tool_result',10,'one','{"is_error":true,"ui_details":{"sandbox":{"grant":"private-grant"}}}',2),
            (12,1,11,'override',NULL,NULL,'{"target":11}',3),
            (13,1,12,'tool_call',NULL,'two','{"tool":"example","args":{},"retry_of":10}',4);
        UPDATE branch SET head_node_id = 13;
        INSERT INTO run (id, session_id, branch_id, owner, epoch, tail_node_id, status, draft_json, updated_ms, lock_protocol)
            VALUES (1,1,'main','fixture',1,13,'parked','{"text":"private-draft"}',5,2);
        INSERT INTO exec (call_node_id, run_id, class, state, approval_fp, lock_protocol)
            VALUES (13,1,'shell','awaiting','private-approval',2);
        INSERT INTO steer_queue (session_id,run_id,op_id,payload_json,status,created_ms)
            VALUES (1,1,'pending','"private-steer"','queued',6);
    "#).unwrap();
    assert_eq!(
        kernel.export_session(&addr.session).unwrap_err().code(),
        "busy"
    );
    sql.execute_batch(
        "UPDATE run SET status = 'interrupted';
                       UPDATE exec SET state = 'denied';
                       UPDATE steer_queue SET status = 'unapplied';",
    )
    .unwrap();
    let bytes = kernel.export_session(&addr.session).unwrap();
    assert!(!bytes.windows(8).any(|w| w == b"private-"));
    let dest = tempfile::tempdir().unwrap();
    let (target, db) = start(dest.path());
    let restored = target.import_session(dest.path().into(), &bytes).unwrap();
    let view = target.snapshot(&restored).unwrap();
    assert!(view.run.is_none() && view.approvals.is_empty() && view.steer.is_empty());
    let nodes = view.nodes;
    assert_ne!(nodes[0].id, 10);
    assert_eq!(nodes[1].call_node_id, Some(nodes[0].id));
    assert_eq!(nodes[2].meta.as_ref().unwrap()["target"], nodes[1].id);
    assert_eq!(nodes[3].meta.as_ref().unwrap()["retry_of"], nodes[0].id);
    assert_eq!(target.recover_dead_runs().unwrap(), 0);
    for table in [
        "run",
        "steer_queue",
        "exec",
        "file_rollback_file",
        "host_action_pending",
    ] {
        assert_eq!(count(&db, table), 0, "{table}");
    }
}

fn rewrite(archive: &[u8], change: impl FnOnce(&mut Value, &mut Vec<u8>)) -> Vec<u8> {
    let end = 16 + u64::from_le_bytes(archive[8..16].try_into().unwrap()) as usize;
    let mut manifest: Value = serde_json::from_slice(&archive[16..end]).unwrap();
    let mut payload = archive[end..archive.len() - 32].to_vec();
    change(&mut manifest, &mut payload);
    let json = serde_json::to_vec(&manifest).unwrap();
    let mut bytes = archive[..8].to_vec();
    bytes.extend_from_slice(&(json.len() as u64).to_le_bytes());
    bytes.extend(json);
    bytes.extend(payload);
    let digest = assetpack::Hash32::sha3_256(&bytes);
    bytes.extend_from_slice(digest.as_bytes());
    bytes
}

#[tokio::test]
async fn archive_model_selection_is_inert_and_cannot_be_forged_active() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, sql) = start(dir.path());
    let addr = kernel
        .open(dir.path().into(), HostInjection::default())
        .await
        .unwrap();
    sql.execute_batch(
        r#"
        INSERT INTO node (id,session_id,kind,meta_json,created_ms) VALUES
            (10,1,'config','{"source":"model_selection","model":"old-route","effort":"high"}',1);
        UPDATE branch SET head_node_id = 10;
    "#,
    )
    .unwrap();
    let archive = kernel.export_session(&addr.session).unwrap();
    assert!(!String::from_utf8_lossy(&archive).contains("old-route"));
    let imported = kernel.import_session(dir.path().into(), &archive).unwrap();
    assert_eq!(
        kernel.snapshot(&imported).unwrap().nodes[0].meta,
        Some(json!({"source":"archived_model_selection"}))
    );
    kernel
        .attach(&imported, HostInjection::default())
        .await
        .unwrap();
    prompt(&kernel, &imported).await;
    assert_eq!(
        kernel
            .snapshot(&imported)
            .unwrap()
            .nodes
            .last()
            .unwrap()
            .body,
        "answer"
    );
    let forged = rewrite(&archive, |manifest, _| {
        manifest["nodes"][0]["meta"] =
            json!({"source":"model_selection","model":"new-route","effort":"auto"});
    });
    let error = kernel
        .import_session(dir.path().into(), &forged)
        .unwrap_err();
    assert!(
        error.to_string().contains("active host or provider data"),
        "{error}"
    );
    assert_eq!(count(&sql, "session"), 2);
}

#[tokio::test]
async fn dot_names_round_trip_as_plugin_ids_but_are_invalid_branch_ids() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, sql) = start(dir.path());
    let addr = kernel
        .open(dir.path().into(), HostInjection::default())
        .await
        .unwrap();
    config(&kernel, &addr, "state").await;
    sql.execute_batch(
        "INSERT INTO session_kv VALUES (1, '.', 'key', '1');
         INSERT INTO plugin_state_patch SELECT head_node_id, '..', 'key', '2' FROM branch;",
    )
    .unwrap();
    let bytes = kernel.export_session(&addr.session).unwrap();
    for id in [".", ".."] {
        let bad = rewrite(&bytes, |m, _| {
            let branches = m["branches"].as_array_mut().unwrap();
            let mut extra = branches[0].clone();
            extra["id"] = json!(id);
            branches.push(extra);
        });
        assert!(kernel.import_session(dir.path().into(), &bad).is_err());
    }
    kernel.import_session(dir.path().into(), &bytes).unwrap();
    assert_eq!(
        count(
            &sql,
            "session_kv WHERE plugin_id = '.' AND value_json = '1'"
        ),
        2
    );
    assert_eq!(
        count(
            &sql,
            "plugin_state_patch WHERE plugin_id = '..' AND value_json = '2'"
        ),
        2
    );
}

#[tokio::test]
async fn valid_checksum_cannot_hide_invalid_graph_state_or_missing_content() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, sql) = start(dir.path());
    let addr = kernel
        .open(dir.path().into(), HostInjection::default())
        .await
        .unwrap();
    // Import back into a store that already holds the file. Even here the
    // archive must supply every byte and each node must own its bindings.
    prompt(&kernel, &addr).await;
    let bytes = kernel.export_session(&addr.session).unwrap();
    let node_count = count(&sql, "node");
    for (pointer, value) in [
        ("/active_branch", json!("missing")),
        ("/branches/0/head_node_id", json!(9999)),
        ("/branches/0/rev", json!(u64::MAX)),
        ("/nodes/0/parent_id", json!(1)),
        ("/nodes/1/id", json!(1)),
        ("/nodes/1/gen_id", json!(9999)),
        ("/nodes/0/session_uid", json!("another")),
        ("/nodes/0/blobs/1/slot", json!("attachment:0")),
        ("/nodes/0/blobs/1/slot", json!("host.system_prompt")),
        ("/nodes/0/blobs/1/byte_len", json!(u64::MAX)),
        ("/nodes/0/blobs/0/recipe_hash", json!("00".repeat(32))),
        ("/nodes/0/meta/content/0/hash", json!("00".repeat(32))),
        (
            "/state",
            json!([{"plugin":"a/b","node":null,"key":"k","value_json":"null"}]),
        ),
        (
            "/state",
            json!([{"plugin":"sample","node":null,"key":"bad\nkey","value_json":"null"}]),
        ),
        (
            "/state",
            json!([{"plugin":"sample","node":1,"key":"k","value_json":json!("x".repeat(32768)).to_string()}]),
        ),
        (
            "/state",
            json!([{"plugin":"sample","node":999,"key":"k","value_json":"null"}]),
        ),
    ] {
        let bad = rewrite(&bytes, |m, _| *m.pointer_mut(pointer).unwrap() = value);
        assert!(
            kernel.import_session(dir.path().into(), &bad).is_err(),
            "{pointer}"
        );
    }
    for payload in [vec![], vec![0; CONTENT.len()], vec![0; CONTENT.len() + 1]] {
        let bad = rewrite(&bytes, |_, p| *p = payload);
        assert!(kernel.import_session(dir.path().into(), &bad).is_err());
    }
    assert_eq!(count(&sql, "session"), 1);
    assert_eq!(count(&sql, "node"), node_count);
}

#[tokio::test]
async fn explicit_compaction_covers_only_a_settled_parent_on_its_own_path() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, sql) = start(dir.path());
    let addr = kernel
        .open(dir.path().into(), HostInjection::default())
        .await
        .unwrap();
    // Call b is settled only on the path to 15. The other path has a legacy
    // compaction without a coverage marker and must remain portable.
    sql.execute_batch(r#"
        INSERT INTO node (id,session_id,parent_id,kind,call_node_id,call_id,meta_json,created_ms) VALUES
          (10,1,NULL,'tool_call',NULL,'a','{"tool":"read","args":{}}',1),
          (11,1,10,'tool_call',NULL,'b','{"tool":"read","args":{}}',2),
          (12,1,11,'tool_result',10,'a',NULL,3),
          (13,1,12,'compaction',NULL,NULL,NULL,4),
          (14,1,12,'skipped_tool_result',11,'b',NULL,5),
          (15,1,14,'compaction',NULL,NULL,'{"covered_through":14}',6);
        UPDATE branch SET head_node_id = 15;
    "#).unwrap();
    let bytes = kernel.export_session(&addr.session).unwrap();
    let imported = kernel.import_session(dir.path().into(), &bytes).unwrap();
    let nodes = kernel.snapshot(&imported).unwrap().nodes;
    let summary = nodes.last().unwrap();
    assert_eq!(
        summary.meta.as_ref().unwrap()["covered_through"],
        nodes[3].id
    );
    assert_eq!(
        count(&sql, "node WHERE kind = 'compaction' AND meta_json IS NULL"),
        2
    );
    kernel.export_session(&imported.session).unwrap();

    for index in [5_usize, 3] {
        let bad = rewrite(&bytes, |m, _| {
            m["nodes"][index]["meta"] = json!({"covered_through":12});
        });
        let err = kernel.import_session(dir.path().into(), &bad).unwrap_err();
        assert!(
            err.to_string().contains("invalid compaction boundary"),
            "{err}"
        );
    }
    assert_eq!(count(&sql, "session"), 2);
}

#[tokio::test]
async fn host_prompts_and_file_history_remain_read_only_across_another_export() {
    let source = tempfile::tempdir().unwrap();
    let (kernel, sql) = start(source.path());
    let addr = kernel
        .open(
            source.path().into(),
            HostInjection {
                system_prompt: Some("old host".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let save = |bytes: &[u8]| {
        kernel
            .blobs()
            .put(bytes, "application/octet-stream")
            .unwrap()
    };
    let before = save(b"before");
    let after = save(b"after");
    let saved = save(b"saved");
    let preserved = save(b"preserved");
    sql.execute_batch(&format!(r#"
        INSERT INTO node (id,session_id,parent_id,kind,call_id,meta_json,created_ms) VALUES
          (10,1,1,'tool_call','a','{{"tool":"write","args":{{}}}}',2),
          (11,1,1,'file_rollback',NULL,'{{"range":{{"anchor_node_id":1,"tip_node_id":10,"steps":1,"first_step":2}},
           "plan_fp":"history","files":[{{"path":"demo","change":"modified","choice":"restore_before","saved_blob_hash":"{saved}" }},
                {{"path":"lost","change":"added","choice":"restore_before"}},
                {{"path":"untouched","change":"added","choice":"keep_current"}}]}}',3),
          (12,1,11,'compaction',NULL,'{{"covered_through":11}}',4);
        UPDATE branch SET head_node_id = 12;
        INSERT INTO run (session_id,branch_id,owner,epoch,status,updated_ms,lock_protocol)
          VALUES (1,'main','fixture',1,'done',4,2);
        INSERT INTO exec (call_node_id,run_id,class,state,lock_protocol)
          VALUES (10,1,'fs_write','done',2);
        INSERT INTO fs_write_file VALUES (10,'demo','{before}','{after}',
            '{{"Present":{{"hash":"{before}","bytes":6,"lines":1}}}}',
            '{{"Present":{{"hash":"{after}","bytes":5,"lines":1}}}}');
        INSERT INTO file_rollback_file (node_id,file_path,owner,workspace_root,state,outcome,
            initial_outcome,saved_blob_hash,preserved_json,updated_ms,restore_json,lock_protocol)
          VALUES (11,'demo','fixture','/old-root','done','restored','pending','{saved}',
            '[{{"hash":"{preserved}","bytes":9,"lines":1}}]',3,'{{"Present":{{"hash":"{before}","bytes":6,"lines":1}}}}',2);
        INSERT INTO file_rollback_file (node_id,file_path,owner,workspace_root,state,initial_outcome,updated_ms,restore_json,lock_protocol)
          VALUES (11,'lost','fixture','/old-root','unknown','pending',3,'"Missing"',2);
        INSERT INTO file_rollback_file (node_id,file_path,owner,workspace_root,state,outcome,
            initial_outcome,updated_ms,restore_json,lock_protocol)
          VALUES (11,'untouched','fixture','/old-root','done','kept','kept',3,'"Missing"',2);
        INSERT INTO plugin_state_patch VALUES (10,'sample','key','{{"target":10}}'),(11,'sample','key',NULL);
        INSERT INTO session_kv VALUES (1,'sample','key','null');
    "#)).unwrap();
    let bytes = kernel.export_session(&addr.session).unwrap();
    let dest = tempfile::tempdir().unwrap();
    let model = Arc::new(Answer::default());
    let (target, db) = start_with(dest.path(), model.clone());
    let restored = target
        .import_session(dest.path().to_owned(), &bytes)
        .unwrap();
    for (path, value) in [
        ("/nodes/0/meta/source", json!("host")),
        ("/nodes/2/meta/files/0/choice", json!("keep_current")),
        ("/nodes/2/meta/files/1/choice", json!("keep_current")),
        ("/nodes/2/meta/files/2/choice", json!("restore_before")),
        (
            "/nodes/2/meta/archived_rollback/0/outcome",
            json!("pending"),
        ),
        ("/nodes/2/meta/archived_rollback/0/state", json!("unknown")),
        ("/nodes/2/meta/archived_rollback/0/path", json!("another")),
        (
            "/nodes/2/meta/archived_rollback/0/saved_blob_hash",
            Value::Null,
        ),
        (
            "/nodes/2/meta/archived_rollback/0/preserved/0/hash",
            json!(after),
        ),
        ("/nodes/2/meta/archived_rollback/1/state", json!("done")),
        ("/nodes/2/meta/range/steps", json!(u64::MAX)),
        ("/nodes/2/meta/range/anchor_node_id", json!(10)),
        ("/nodes/3/meta/covered_through", json!(10)),
        (
            "/nodes/2/meta/archived_rollback/0/restore/Present/hash",
            json!(after),
        ),
        ("/nodes/0/blobs/0/slot", json!("host.system_prompt")),
    ] {
        let bad = rewrite(&bytes, |m, _| *m.pointer_mut(path).unwrap() = value);
        assert!(
            target.import_session(dest.path().into(), &bad).is_err(),
            "{path}"
        );
    }
    for key in ["archived_rollback", "files"] {
        for duplicate in [false, true] {
            let bad = rewrite(&bytes, |m, _| {
                let entries = m["nodes"][2]["meta"][key].as_array_mut().unwrap();
                entries.pop();
                if duplicate {
                    entries.push(entries[0].clone());
                }
            });
            assert!(target.import_session(dest.path().into(), &bad).is_err());
        }
    }
    let again = target.export_session(&restored.session).unwrap();
    let second = target
        .import_session(dest.path().to_owned(), &again)
        .unwrap();
    target.blobs().collect_garbage().unwrap();
    for hash in [&before, &after, &saved, &preserved] {
        assert!(target.blobs().get(hash).unwrap().is_some());
    }
    let view = target.snapshot(&second).unwrap();
    let rows = &view.file_rollback_files;
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].node_id, view.nodes[1].id);
    assert_eq!(rows[0].outcome, Some(FileRollbackOutcome::Restored));
    assert_eq!(rows[0].preserved[0].hash, preserved);
    assert_eq!(rows[0].saved_blob_hash.as_ref(), Some(&saved));
    assert_eq!(rows[1].state, FileRollbackFileState::Unknown);
    assert!(rows[1].outcome.is_none());
    assert_eq!(rows[2].path, "untouched");
    assert_eq!(rows[2].state, FileRollbackFileState::Done);
    assert_eq!(rows[2].outcome, Some(FileRollbackOutcome::Kept));
    let undo = target
        .rollback_undo_preflight(
            &second,
            FileRollbackUndoPreflight {
                record: rows[0].node_id,
            },
        )
        .unwrap();
    assert_eq!(undo.blocked, Some(FileRollbackBlocked::NoTrackedFiles));
    assert!(undo.files.is_empty());
    assert!(target.pin_workspace(&second).unwrap().sections().is_empty());
    let n = &view.nodes;
    assert_eq!(
        target
            .blobs()
            .get(&n[0].blobs[0].content_hash)
            .unwrap()
            .unwrap()
            .0,
        b"old host"
    );
    // The old write is no longer on this path. Its translated tip must
    // still point at the detached call in the same imported session.
    let tip: i64 = db
        .query_row(
            "SELECT n.id FROM node n JOIN session s ON s.id = n.session_id
         WHERE s.uid = ?1 AND n.kind = 'tool_call'",
            [&second.session],
            |r| r.get(0),
        )
        .unwrap();
    let record = n[1].meta.as_ref().unwrap();
    assert_eq!(record["range"]["tip_node_id"], tip);
    assert!(
        n[1].blobs
            .iter()
            .any(|b| b.slot == "restore:demo" && b.content_hash == before)
    );
    assert_eq!(record["range"]["anchor_node_id"], n[0].id);
    assert_eq!(record["archived_rollback"][0]["node_id"], n[1].id);
    assert_eq!(n[2].meta.as_ref().unwrap()["covered_through"], n[1].id);
    assert_eq!(count(&db, "plugin_state_patch WHERE value_json IS NULL"), 2);
    assert_eq!(
        count(
            &db,
            r#"plugin_state_patch WHERE value_json = '{"target":10}'"#
        ),
        2
    );
    assert_eq!(count(&db, "session_kv WHERE value_json = 'null'"), 2);
    for table in [
        "file_rollback_file",
        "exec",
        "run",
        "fs_write_file",
        "upload_pin",
    ] {
        assert_eq!(count(&db, table), 0);
    }
    let branch = target
        .dispatch(KernelCommand::Fork {
            addr: second.clone(),
            op: OpId("fork".into()),
            at: n[1].id,
            name: "review".into(),
        })
        .await
        .unwrap()
        .branch
        .unwrap();
    prompt(
        &target,
        &SessionAddr {
            session: second.session,
            branch,
        },
    )
    .await;
    let requests = model.0.lock().unwrap();
    assert!(
        requests[0]
            .messages
            .iter()
            .any(|msg| matches!(msg, Message::User {text,..}
        if text.contains("demo: restored") && text.contains("lost: unknown after a crash")
            && text.contains("untouched: kept")))
    );
    assert!(!dest.path().join("demo").exists());
}

#[tokio::test]
async fn explicit_reattach_of_the_archived_prompt_survives_restart_exactly_once() {
    let host = || HostInjection {
        system_prompt: Some("same prompt".into()),
        ..Default::default()
    };
    let source = tempfile::tempdir().unwrap();
    let (kernel, _) = start(source.path());
    let addr = kernel.open(source.path().into(), host()).await.unwrap();
    let bytes = kernel.export_session(&addr.session).unwrap();
    let dest = tempfile::tempdir().unwrap();
    let model = Arc::new(Answer::default());
    let (target, _) = start_with(dest.path(), model.clone());
    let restored = target.import_session(dest.path().into(), &bytes).unwrap();
    assert!(
        target
            .pin_workspace(&restored)
            .unwrap()
            .sections()
            .is_empty()
    );
    target.attach(&restored, host()).await.unwrap();
    target.attach(&restored, host()).await.unwrap();
    assert_eq!(target.pin_workspace(&restored).unwrap().sections().len(), 1);
    prompt(&target, &restored).await;
    drop(target);
    let (target, sql) = start_with(dest.path(), model.clone());
    assert_eq!(
        target.pin_workspace(&restored).unwrap().sections(),
        vec![("host.system_prompt".to_owned(), "same prompt".to_owned())]
    );
    prompt_with_op(&target, &restored, "again").await;
    let seen = model.0.lock().unwrap();
    assert_eq!(seen.len(), 2);
    for request in seen.iter() {
        assert_eq!(
            request
                .messages
                .iter()
                .filter(|m| matches!(m, Message::System {text} if text == "same prompt"))
                .count(),
            1
        );
    }
    assert_eq!(
        count(
            &sql,
            "node WHERE json_extract(meta_json,'$.source') = 'host'"
        ),
        1
    );
    assert_eq!(
        count(
            &sql,
            "node WHERE json_extract(meta_json,'$.source') = 'archived_host'"
        ),
        1
    );
}

#[tokio::test]
async fn input_override_retains_a_remapped_user_target_on_its_own_path() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, sql) = start(dir.path());
    let addr = kernel
        .open(dir.path().into(), HostInjection::default())
        .await
        .unwrap();
    sql.execute_batch(
        r#"
        INSERT INTO node (id,session_id,parent_id,kind,body,meta_json,created_ms) VALUES
            (5,1,NULL,'user','initial',NULL,1),
            (6,1,NULL,'user','other',NULL,2),
            (7,1,5,'override','final','{"target":5,"plugin_id":"sample"}',3);
        UPDATE branch SET head_node_id = 7;
    "#,
    )
    .unwrap();
    let bytes = kernel.export_session(&addr.session).unwrap();
    let bad = rewrite(&bytes, |m, _| m["nodes"][2]["meta"]["target"] = json!(6));
    assert!(kernel.import_session(dir.path().into(), &bad).is_err());
    let imported = kernel.import_session(dir.path().into(), &bytes).unwrap();
    let nodes = kernel.snapshot(&imported).unwrap().nodes;
    assert_ne!(nodes[0].id, 5);
    assert_eq!(nodes[1].meta.as_ref().unwrap()["target"], nodes[0].id);
}

#[tokio::test]
async fn archived_unknown_call_keeps_its_uncertainty_when_the_conversation_continues() {
    use vf_harness::kernel::model::UNKNOWN_TEXT;
    use vf_harness_proto::tree::NodeKind;

    let source = tempfile::tempdir().unwrap();
    let (kernel, sql) = start(source.path());
    let addr = kernel
        .open(source.path().into(), HostInjection::default())
        .await
        .unwrap();
    sql.execute_batch(r#"
        INSERT INTO node (id, session_id, kind, call_id, meta_json, created_ms)
            VALUES (10,1,'tool_call','write-one','{"tool":"write","args":{}}',1);
        UPDATE branch SET head_node_id = 10;
        INSERT INTO run (id, session_id, branch_id, owner, epoch, tail_node_id, status, updated_ms, lock_protocol)
            VALUES (1,1,'main','fixture',1,10,'interrupted',2,2);
        INSERT INTO exec (call_node_id, run_id, class, state, lock_protocol)
            VALUES (10,1,'fs_write','unknown',2);
    "#).unwrap();
    let bytes = kernel.export_session(&addr.session).unwrap();
    let dest = tempfile::tempdir().unwrap();
    let model = Arc::new(Answer::default());
    let (target, db) = start_with(dest.path(), model.clone());
    let restored = target.import_session(dest.path().into(), &bytes).unwrap();
    let before = target.snapshot(&restored).unwrap();
    let meta = before.nodes[0].meta.as_ref().unwrap();
    assert_eq!(meta["archived_exec"]["state"], "unknown");
    assert_eq!(meta["status"], "unknown");
    assert!(before.run.is_none() && before.approvals.is_empty());
    assert_eq!(count(&db, "exec"), 0);

    prompt(&target, &restored).await;
    let continued = target.snapshot(&restored).unwrap();
    let marker = &continued.nodes[1];
    assert_eq!(marker.kind, NodeKind::SkippedToolResult);
    assert_eq!(marker.call_node_id, before.head);
    assert_eq!(marker.body, UNKNOWN_TEXT);
    assert_eq!(marker.meta.as_ref().unwrap()["status"], "unknown");
    assert_eq!(count(&db, "exec"), 0);
    let requests = model.0.lock().unwrap();
    assert!(requests[0].messages.iter().any(|msg| matches!(msg,
        Message::ToolResult {call_id,content,is_error:true}
             if call_id == "write-one" && content == UNKNOWN_TEXT)));
}

#[tokio::test]
async fn archive_preserves_the_distinction_between_unknown_and_skipped_results() {
    use vf_harness::kernel::model::{SKIPPED_TEXT, UNKNOWN_TEXT};
    use vf_harness_proto::tree::NodeKind;

    let source = tempfile::tempdir().unwrap();
    let (kernel, sql) = start(source.path());
    let addr = kernel
        .open(source.path().into(), HostInjection::default())
        .await
        .unwrap();
    sql.execute_batch(r#"
        INSERT INTO node (id, session_id, parent_id, kind, call_id, meta_json, created_ms) VALUES
            (10,1,NULL,'tool_call','write-one','{"tool":"write","args":{}}',1),
            (11,1,10,'tool_call','write-two','{"tool":"write","args":{}}',2);
        UPDATE branch SET head_node_id = 11;
        INSERT INTO run (id, session_id, branch_id, owner, epoch, tail_node_id, status, updated_ms, lock_protocol)
            VALUES (1,1,'main','fixture',1,11,'interrupted',3,2);
        INSERT INTO exec (call_node_id, run_id, class, state, approval_fp, lock_protocol)
            VALUES (10,1,'fs_write','unknown','old-approval',2);
    "#).unwrap();

    // The prompt closes the live record. Only the result can now explain the uncertainty.
    prompt(&kernel, &addr).await;
    assert_eq!(
        count(&sql, "exec WHERE call_node_id = 10 AND state = 'failed'"),
        1
    );
    let original = kernel.snapshot(&addr).unwrap();
    let bytes = kernel.export_session(&addr.session).unwrap();
    assert!(
        !bytes
            .windows(b"old-approval".len())
            .any(|w| w == b"old-approval")
    );
    let dest = tempfile::tempdir().unwrap();
    let model = Arc::new(Answer::default());
    let (target, db) = start_with(dest.path(), model.clone());
    let restored = target.import_session(dest.path().into(), &bytes).unwrap();
    let imported = target.snapshot(&restored).unwrap();
    assert!(imported.run.is_none() && imported.approvals.is_empty());
    assert_eq!(count(&db, "run"), 0);
    assert_eq!(count(&db, "exec"), 0);
    assert_ne!(original.nodes[0].id, imported.nodes[0].id);
    let expected = [("write-one", UNKNOWN_TEXT), ("write-two", SKIPPED_TEXT)];
    for view in [&original, &imported] {
        for (index, (id, text)) in expected.into_iter().enumerate() {
            let call = &view.nodes[index];
            let result = &view.nodes[index + 2];
            assert_eq!(call.call_id.as_deref(), Some(id));
            assert_eq!(result.kind, NodeKind::SkippedToolResult);
            assert_eq!(result.call_node_id, Some(call.id));
            assert_eq!(result.call_id, call.call_id);
            assert_eq!(result.body, text);
            assert_eq!(result.meta.as_ref().unwrap()["is_error"], true);
        }
        assert_eq!(view.nodes[2].meta.as_ref().unwrap()["status"], "unknown");
        assert!(view.nodes[3].meta.as_ref().unwrap().get("status").is_none());
    }

    prompt(&target, &restored).await;
    assert_eq!(count(&db, "exec"), 0);
    assert_eq!(count(&db, "node WHERE kind = 'skipped_tool_result'"), 2);
    let requests = model.0.lock().unwrap();
    let results: Vec<_> = requests[0]
        .messages
        .iter()
        .filter_map(|msg| match msg {
            Message::ToolResult {
                call_id,
                content,
                is_error: true,
            } => Some((call_id.as_str(), content.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(results, expected);
}
