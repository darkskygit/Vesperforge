use super::*;
use crate::kernel::{Cursor, HostInjection, KernelConfig, Registry, sessions::SessionQuery};

struct UnusedModel;

impl super::super::model::Model for UnusedModel {
    fn family(&self) -> &str {
        "fixture"
    }

    fn complete<'a>(
        &'a self,
        _: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> crate::ext::BoxFuture<'a, Result<ModelTurn, super::super::model::ModelError>> {
        panic!("the fixture writes its own run state")
    }
}

async fn fixture() -> (tempfile::TempDir, SessionKernel, SessionAddr) {
    let dir = tempfile::tempdir().unwrap();
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().join("state"),
        model: Arc::new(UnusedModel),
        registry: Arc::new(Registry::new(Vec::new())),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir(&workspace).unwrap();
    let addr = kernel
        .open(workspace, HostInjection::default())
        .await
        .unwrap();
    (dir, kernel, addr)
}

#[tokio::test]
async fn the_writer_can_wait_while_reads_and_async_work_complete() {
    let (_dir, kernel, addr) = fixture().await;
    kernel
        .with_db(|conn| {
            conn.execute_batch("BEGIN")?;
            Ok(())
        })
        .unwrap();
    assert!(kernel.with_db(|conn| Ok(conn.is_autocommit())).unwrap());
    kernel
        .write(|tx| {
            let session = tree::session(tx, &addr.session)?;
            tree::log(
                tx,
                session.id,
                None,
                &addr,
                None,
                ServerEvent::Error {
                    code: "fixture".into(),
                    message: "committed".into(),
                    pointer: None,
                },
            )
        })
        .unwrap();
    let (entered, started) = tokio::sync::oneshot::channel();
    let (release, held) = std::sync::mpsc::channel();
    let writer = kernel.clone();
    let write = tokio::spawn(async move {
        writer
            .write_async(move |tx| {
                assert_eq!(std::thread::current().name(), Some("vf-sqlite-writer"));
                assert!(!tx.is_autocommit());
                entered.send(()).unwrap();
                held.recv().unwrap();
                Ok(())
            })
            .await
    });
    started.await.unwrap();

    let reads = (0..4).map(|_| {
        let kernel = kernel.clone();
        let addr = addr.clone();
        tokio::spawn(async move {
            assert_eq!(kernel.snapshot(&addr).unwrap().addr, addr);
            assert_eq!(
                kernel
                    .list_sessions(&SessionQuery::default())
                    .unwrap()
                    .sessions
                    .len(),
                1
            );
        })
    });
    for read in futures_util::future::join_all(reads).await {
        read.unwrap();
    }

    let mut stream = kernel.subscribe(&addr, Cursor::After(0)).unwrap();
    assert!(stream.next().await.unwrap().seq.is_some());
    assert!(!write.is_finished());
    release.send(()).unwrap();
    write.await.unwrap().unwrap();
    kernel.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn draft_ticks_checkpoint_twelve_slots_in_one_transaction_and_close_seals_memory() {
    let (dir, kernel, first) = fixture().await;
    kernel
        .write(|tx| {
            tx.execute_batch(
                "CREATE TABLE draft_writes (rows INTEGER, pending INTEGER, batches INTEGER);
             INSERT INTO draft_writes VALUES (0,0,0);
             CREATE TRIGGER draft_row AFTER UPDATE OF draft_json ON run WHEN NEW.draft_json != ''
             BEGIN UPDATE draft_writes SET rows=rows+1, pending=pending+1; END;
             CREATE TRIGGER draft_batch BEFORE DELETE ON writer_protocol
             WHEN (SELECT pending FROM draft_writes)>0
             BEGIN UPDATE draft_writes SET batches=batches+1, pending=0; END;",
            )?;
            Ok(())
        })
        .unwrap();
    let mut slots = Vec::new();
    for index in 0..12 {
        let addr = if index == 0 {
            first.clone()
        } else {
            kernel
                .open(dir.path().join("workspace"), HostInjection::default())
                .await
                .unwrap()
        };
        let (session_id, run_id, base) = kernel.write(|tx| {
            let session = tree::session(tx, &addr.session)?;
            tx.execute(
                "INSERT INTO run (session_id,branch_id,owner,epoch,status,started_ms,updated_ms,lock_protocol)
                 VALUES (?1,?2,?3,1,'running',0,0,?4)",
                params![session.id, addr.branch, kernel.owner(), db::WRITE_LOCK_PROTOCOL],
            )?;
            Ok((session.id, tx.last_insert_rowid(), tree::last_seq(tx, session.id, &addr.branch)?))
        }).unwrap();
        let start = RunStart {
            run_id,
            epoch: 1,
            session_id,
            turn_key: None,
            workspace: dir.path().to_owned(),
            selection: None,
            capabilities: crate::kernel::HostCapabilities::HEADLESS_CLI,
            caller_env: None,
            inherited_guards: Vec::new(),
            max_model_calls: None,
        };
        slots.push((addr, start, base));
    }
    let slots: Vec<_> = slots
        .into_iter()
        .map(|(addr, start, base)| {
            let live = kernel.begin_live_draft(&addr, &start, base, None);
            (addr, start, base, live)
        })
        .collect();
    let counts = || {
        kernel
            .with_db(|conn| {
                Ok(
                    conn.query_row("SELECT rows,batches FROM draft_writes", [], |row| {
                        Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?))
                    })?,
                )
            })
            .unwrap()
    };
    for (addr, start, base, draft) in &slots {
        for _ in 0..32 {
            kernel.on_delta(addr, start, draft, *base, Delta::Reasoning("思".into()));
            kernel.on_delta(addr, start, draft, *base, Delta::Text("字".into()));
        }
    }
    tokio::time::advance(Duration::from_millis(1999)).await;
    assert_eq!(counts(), (0, 0));
    tokio::time::advance(Duration::from_millis(1)).await;
    kernel.inner.draft_checkpointed.notified().await;
    assert_eq!(counts(), (12, 1));

    // Force one of the two prefix frames to miss the first send.
    let (addr, run, base, draft) = &slots[0];
    let (send, mut output) = tokio::sync::mpsc::channel(1);
    let mut cursor = super::super::DraftCursor::default();
    assert!(cursor.send(&send, run.run_id, &lock(draft), *base, *base));
    assert!(matches!(output.try_recv().unwrap().ev,
        ServerEvent::ReasoningDelta { delta, .. } if delta == "思".repeat(32)));
    kernel.on_delta(addr, run, draft, *base, Delta::Text("末".into()));
    assert!(!cursor.send(&send, run.run_id, &lock(draft), *base, *base));
    assert!(matches!(output.try_recv().unwrap().ev,
        ServerEvent::TokenDelta { delta, .. } if delta == "字".repeat(32) + "末"));
    assert!(!cursor.send(&send, run.run_id, &lock(draft), *base, *base));
    assert!(output.try_recv().is_err());
    assert_eq!(counts(), (12, 1));

    kernel.shutdown().await;
    let nodes = kernel.snapshot(addr).unwrap().nodes;
    assert!(
        nodes
            .iter()
            .any(|node| node.kind == NodeKind::Reasoning && node.body == "思".repeat(32))
    );
    assert!(
        nodes
            .iter()
            .any(|node| node.kind == NodeKind::Assistant && node.body == "字".repeat(32) + "末")
    );
    assert_eq!(counts(), (12, 1));
}

#[tokio::test]
async fn a_full_subscription_channel_retries_only_unsent_draft_bytes() {
    let (_dir, kernel, addr) = fixture().await;
    let start = RunStart {
        run_id: 1,
        epoch: 1,
        session_id: 1,
        turn_key: None,
        workspace: PathBuf::new(),
        selection: None,
        capabilities: crate::kernel::HostCapabilities::HEADLESS_CLI,
        caller_env: None,
        inherited_guards: Vec::new(),
        max_model_calls: None,
    };
    let draft = kernel.begin_live_draft(&addr, &start, 1, None);
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let mut cursor = super::super::DraftCursor::default();
    let mut draft = lock(&draft);
    (draft.reasoning, draft.text) = ("reason".into(), "first".into());

    assert!(cursor.send(&tx, start.run_id, &draft, 1, 1));
    assert!(matches!(rx.try_recv().unwrap().ev,
        ServerEvent::ReasoningDelta { delta, .. } if delta == "reason"));
    assert!(!cursor.send(&tx, start.run_id, &draft, 1, 1));

    draft.text.push_str(" second");
    assert!(cursor.send(&tx, start.run_id, &draft, 1, 1));
    assert!(matches!(rx.try_recv().unwrap().ev,
        ServerEvent::TokenDelta { delta, .. } if delta == "first"));
    assert!(!cursor.send(&tx, start.run_id, &draft, 1, 1));
    assert!(matches!(rx.try_recv().unwrap().ev,
        ServerEvent::TokenDelta { delta, .. } if delta == " second"));

    draft.text.truncate(5);
    assert!(!cursor.send(&tx, start.run_id, &draft, 1, 1));
    assert!(rx.try_recv().is_err());
}

#[test]
fn tool_draft_partial_json_extraction_escapes_utf8_cap_and_no_raw_json() {
    use super::tool_draft::{
        DRAFT_TOOL_ARGS_PREFIX_CAP, DRAFT_TOOL_SUMMARY_MAX_CHARS, ToolCallDraft, apply,
        extract_partial_tool_summary,
    };
    use crate::kernel::model::ToolCallDelta;

    // Never outputs raw `{` JSON on partial or unknown objects.
    assert_eq!(extract_partial_tool_summary("read", "{"), "");
    assert_eq!(extract_partial_tool_summary("read", r#"{"unknown": 123"#), "");
    // Unclosed quotes, escapes, surrogate pairs, truncated escapes.
    assert_eq!(
        extract_partial_tool_summary("bash", r#"{"command":"echo \"hi\" \u4e2d\uD83D\uDE00\nline2"#),
        "echo \"hi\" 中😀"
    );
    assert_eq!(extract_partial_tool_summary("bash", r#"{"command":"echo ok\"#), "echo ok");
    assert_eq!(extract_partial_tool_summary("bash", r#"{"command":"echo ok \u4e"#), "echo ok");
    // Tool-specific extraction: start_member, search, send, generic.
    assert_eq!(
        extract_partial_tool_summary(
            "start_member",
            r#"{"members":[{"name":"alpha","role":"r1"},{"name":"be"#
        ),
        "alpha, be"
    );
    assert_eq!(
        extract_partial_tool_summary(
            "start_member",
            r#"{"members":[{"brief":"\nFirst line\nSecond"}]}"#
        ),
        "First line"
    );
    assert_eq!(
        extract_partial_tool_summary("search", r#"{"pattern":"needle","path":"crates/vf-harness"}"#),
        "needle in crates/vf-harness"
    );
    assert_eq!(
        extract_partial_tool_summary("search", r#"{"pattern":"*.rs","path":"."}"#),
        "*.rs"
    );
    assert_eq!(
        extract_partial_tool_summary("send", r#"{"to":["lead","worker"]}"#),
        "lead, worker"
    );
    let long_cmd = format!(r#"{{"command":"{}"}}"#, "x".repeat(300));
    assert_eq!(
        extract_partial_tool_summary("bash", &long_cmd).chars().count(),
        DRAFT_TOOL_SUMMARY_MAX_CHARS
    );

    // UTF-8 multi-byte cap at 64 KiB, unbounded arg_bytes, and release on completed_args.
    let mut tools: Vec<ToolCallDraft> = Vec::new();
    assert!(apply(&mut tools, ToolCallDelta {
        call_id: "c1".into(),
        name: Some("write".into()),
        arguments_delta: r#"{"path":"src/中文.rs","content":""#.into(),
        completed_args: None,
    }));
    assert_eq!(tools[0].summary, "src/中文.rs");
    let big_utf8 = "中".repeat(25_000); // 75,000 bytes > 65,536
    assert!(apply(&mut tools, ToolCallDelta {
        call_id: "c1".into(),
        name: None,
        arguments_delta: big_utf8.clone(),
        completed_args: None,
    }));
    assert!(tools[0].args_prefix.len() <= DRAFT_TOOL_ARGS_PREFIX_CAP);
    assert!(tools[0].arg_bytes > DRAFT_TOOL_ARGS_PREFIX_CAP as u64);
    assert!(apply(&mut tools, ToolCallDelta {
        call_id: "c1".into(),
        name: None,
        arguments_delta: String::new(),
        completed_args: Some(json!({"path": "src/final.rs", "content": "done"})),
    }));
    assert!(tools[0].done);
    assert_eq!(tools[0].summary, "src/final.rs");
    assert!(tools[0].args_prefix.is_empty());
    assert_eq!(tools[0].args_prefix.capacity(), 0);
}

#[tokio::test(start_paused = true)]
async fn tool_draft_throttle_backpressure_zero_sqlite_writes_cleanup_and_team_activity() {
    use crate::kernel::model::ToolCallDelta;
    use vf_harness_proto::team::TeamActivityKind;

    let (dir, kernel, addr) = fixture().await;
    kernel
        .write(|tx| {
            tx.execute_batch(
                "CREATE TABLE draft_writes (rows INTEGER);
                 INSERT INTO draft_writes VALUES (0);
                 CREATE TRIGGER tool_draft_row AFTER UPDATE OF draft_json ON run WHEN NEW.draft_json != ''
                 BEGIN UPDATE draft_writes SET rows = rows + 1; END;",
            )?;
            Ok(())
        })
        .unwrap();
    let (session_id, run_id, base) = kernel.write(|tx| {
        let session = tree::session(tx, &addr.session)?;
        tx.execute(
            "INSERT INTO run (session_id,branch_id,owner,epoch,status,started_ms,updated_ms,lock_protocol)
             VALUES (?1,?2,?3,1,'running',0,0,?4)",
            params![session.id, addr.branch, kernel.owner(), db::WRITE_LOCK_PROTOCOL],
        )?;
        Ok((session.id, tx.last_insert_rowid(), tree::last_seq(tx, session.id, &addr.branch)?))
    }).unwrap();
    let start = RunStart {
        run_id,
        epoch: 1,
        session_id,
        turn_key: None,
        workspace: dir.path().to_owned(),
        selection: None,
        capabilities: crate::kernel::HostCapabilities::HEADLESS_CLI,
        caller_env: None,
        inherited_guards: Vec::new(),
        max_model_calls: None,
    };
    let draft = kernel.begin_live_draft(&addr, &start, base, None);
    let team_ctx = (42_i64, "worker-a".to_owned());

    // 1. New call_id bumps tools_rev (1).
    kernel.on_delta_with_team(&addr, &start, &draft, base, Some(&team_ctx), Delta::ToolCall(ToolCallDelta {
        call_id: "c1".into(),
        name: None,
        arguments_delta: "{".into(),
        completed_args: None,
    }));
    assert_eq!(lock(&draft).tools_rev, 1);

    // 2. Late name backfill bumps tools_rev (2).
    kernel.on_delta_with_team(&addr, &start, &draft, base, Some(&team_ctx), Delta::ToolCall(ToolCallDelta {
        call_id: "c1".into(),
        name: Some("write".into()),
        arguments_delta: r#""body":""#.into(),
        completed_args: None,
    }));
    assert_eq!(lock(&draft).tools_rev, 2);

    // 3. Small bytes inside same 128 B bucket without summary change do NOT bump tools_rev.
    kernel.on_delta_with_team(&addr, &start, &draft, base, Some(&team_ctx), Delta::ToolCall(ToolCallDelta {
        call_id: "c1".into(),
        name: None,
        arguments_delta: "a".repeat(20),
        completed_args: None,
    }));
    assert_eq!(lock(&draft).tools_rev, 2);

    // 4. Crossing 128 B bucket bumps tools_rev (3).
    kernel.on_delta_with_team(&addr, &start, &draft, base, Some(&team_ctx), Delta::ToolCall(ToolCallDelta {
        call_id: "c1".into(),
        name: None,
        arguments_delta: "b".repeat(120),
        completed_args: None,
    }));
    assert_eq!(lock(&draft).tools_rev, 3);

    // 5. Team pulse records Tool activity while preserving live Decoding telemetry.
    let pulses = kernel.inner.team_pulses.team(42);
    assert_eq!(pulses.len(), 1);
    assert_eq!(pulses[0].activity.as_ref().map(|a| a.kind), Some(TeamActivityKind::Tool));
    assert_eq!(pulses[0].telemetry.as_ref().and_then(|t| t.stage), Some(TeamLiveStage::Decoding));

    // 6. Zero SQLite draft_json writes even after DRAFT_FLUSH_INTERVAL.
    tokio::time::advance(Duration::from_millis(2_500)).await;
    let rows: i64 = kernel.with_db(|c| Ok(c.query_row("SELECT rows FROM draft_writes", [], |r| r.get(0))?)).unwrap();
    assert_eq!(rows, 0, "tool drafts must never dirty SQLite run.draft_json");

    // 7. DraftCursor backpressure coalescing + reconnect fresh cursor resend.
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let mut cursor = super::super::DraftCursor::default();
    assert!(!cursor.send(&tx, run_id, &lock(&draft), base, base));
    assert!(matches!(
        rx.try_recv().unwrap().ev,
        ServerEvent::ToolCallDraft { ref calls, .. } if calls.len() == 1 && calls[0].tool == "write"
    ));
    // Fill channel to simulate backpressure, push two updates, verify coalescing into one frame.
    let dummy = Envelope { addr: addr.clone(), run: Some(run_id), seq: None, ev: ServerEvent::ToolCallDraft {
        session_uid: addr.session.clone(), branch_id: addr.branch.clone(), run_id, epoch: 1, calls: Vec::new(),
    }};
    tx.try_send(dummy).unwrap();
    kernel.on_delta_with_team(&addr, &start, &draft, base, Some(&team_ctx), Delta::ToolCall(ToolCallDelta {
        call_id: "c1".into(),
        name: None,
        arguments_delta: String::new(),
        completed_args: Some(json!({"path": "src/out.rs"})),
    }));
    assert!(cursor.send(&tx, run_id, &lock(&draft), base, base));
    let _ = rx.try_recv().unwrap();
    assert!(!cursor.send(&tx, run_id, &lock(&draft), base, base));
    assert!(matches!(
        rx.try_recv().unwrap().ev,
        ServerEvent::ToolCallDraft { ref calls, .. } if calls[0].done && calls[0].summary == "src/out.rs"
    ));
    // Fresh cursor (reconnect) immediately receives current draft frame.
    let mut reconnect = super::super::DraftCursor::default();
    assert!(!reconnect.send(&tx, run_id, &lock(&draft), base, base));
    assert!(matches!(
        rx.try_recv().unwrap().ev,
        ServerEvent::ToolCallDraft { ref calls, .. } if calls[0].done && calls[0].summary == "src/out.rs"
    ));

    // 8. take_live_draft (cancel/close) clears in-memory tools and seals draft.
    let _ = kernel.take_live_draft(run_id, 1);
    assert!(lock(&draft).sealed);
    assert!(lock(&draft).tools.is_empty());
    kernel.remove_live_draft(run_id, 1);
    assert!(kernel.live_draft(run_id).is_none());
    kernel.shutdown().await;
}
