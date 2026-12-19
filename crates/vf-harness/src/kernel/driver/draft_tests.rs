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
