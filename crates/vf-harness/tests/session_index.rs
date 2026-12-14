//! The session list and the title and archive flag a person sets.

use std::sync::Arc;

use rusqlite::{Connection, params};
use serde_json::{Value, json};
use tempfile::TempDir;
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::front::web::router;
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
use vf_harness::kernel::sessions::{SessionQuery, SessionStatus, SessionSummary, TeamListing};
use vf_harness::kernel::{Cursor, HostInjection, KernelConfig, SessionKernel, db};
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::tree::{OpId, SessionAddr};
use vf_harness_proto::workspace::IsolationKind;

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
        Box::pin(std::future::pending())
    }
}

struct Fixture {
    data: TempDir,
    kernel: SessionKernel,
    base: String,
    client: reqwest::Client,
}

impl Fixture {
    async fn new() -> Self {
        let data = tempfile::tempdir().unwrap();
        Self::on(data).await
    }

    async fn on(data: TempDir) -> Self {
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: data.path().join("data"),
            model: Arc::new(Idle),
            registry: Arc::new(Registry::new(Vec::new())),
            streams: None,
            log_poll: None,
        })
        .unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let app = router(kernel.clone());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self {
            data,
            kernel,
            base,
            client: reqwest::Client::new(),
        }
    }

    fn conn(&self) -> Connection {
        db::open(&self.data.path().join("data/harness.sqlite")).unwrap()
    }

    /// Opens a session in a new workspace whose branch last moved at `updated_ms`.
    async fn open(&self, name: &str, updated_ms: i64) -> SessionAddr {
        let root = self.data.path().join(name);
        std::fs::create_dir_all(&root).unwrap();
        let addr = self
            .kernel
            .open(root, HostInjection::default())
            .await
            .unwrap();
        self.write(|tx| {
            tx.execute(
                "UPDATE branch SET updated_ms = ?2
                 WHERE session_id = (SELECT id FROM session WHERE uid = ?1)",
                params![addr.session, updated_ms],
            )?;
            Ok(())
        });
        addr
    }

    fn write<T>(
        &self,
        body: impl FnOnce(&rusqlite::Transaction<'_>) -> Result<T, vf_harness::kernel::KernelError>,
    ) -> T {
        db::write_tx(&mut self.conn(), body).unwrap()
    }

    fn id(&self, addr: &SessionAddr) -> i64 {
        self.conn()
            .query_row(
                "SELECT id FROM session WHERE uid = ?1",
                [&addr.session],
                |row| row.get(0),
            )
            .unwrap()
    }

    /// Adds a node to the session and moves its branch head there without touching its time.
    fn say(&self, addr: &SessionAddr, kind: &str, body: &str) -> i64 {
        let id = self.id(addr);
        self.write(|tx| {
            tx.execute(
                "INSERT INTO node (session_id, parent_id, kind, body, created_ms)
                 VALUES (?1, (SELECT head_node_id FROM branch WHERE session_id = ?1), ?2, ?3, 1)",
                params![id, kind, body],
            )?;
            let node = tx.last_insert_rowid();
            tx.execute(
                "UPDATE branch SET head_node_id = ?2 WHERE session_id = ?1",
                params![id, node],
            )?;
            Ok(node)
        })
    }

    /// Head, revision and time of the main branch.
    fn branch(&self, addr: &SessionAddr) -> (Option<i64>, i64, i64) {
        self.conn()
            .query_row(
                "SELECT head_node_id, rev, updated_ms FROM branch WHERE session_id = ?1",
                [self.id(addr)],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap()
    }

    fn title_source(&self, addr: &SessionAddr) -> String {
        self.conn()
            .query_row(
                "SELECT title_source FROM session WHERE uid = ?1",
                [&addr.session],
                |row| row.get(0),
            )
            .unwrap()
    }

    fn list(&self, archived: bool) -> Vec<SessionSummary> {
        self.kernel
            .list_sessions(&SessionQuery {
                archived,
                ..SessionQuery::default()
            })
            .unwrap()
            .sessions
    }

    async fn get(&self, query: &str) -> (u16, Value) {
        let response = self
            .client
            .get(format!("{}/v1/sessions{query}", self.base))
            .send()
            .await
            .unwrap();
        let status = response.status().as_u16();
        (
            status,
            serde_json::from_str(&response.text().await.unwrap()).unwrap(),
        )
    }

    async fn patch(&self, addr: &SessionAddr, body: Value) -> (u16, Value) {
        let response = self
            .client
            .patch(format!("{}/v1/sessions/{}", self.base, addr.session))
            .header("content-type", "application/json")
            .body(body.to_string())
            .send()
            .await
            .unwrap();
        let status = response.status().as_u16();
        (
            status,
            serde_json::from_str(&response.text().await.unwrap()).unwrap(),
        )
    }
}

fn uids(rows: &[SessionSummary]) -> Vec<&str> {
    rows.iter().map(|row| row.uid.as_str()).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn user_title_survives_stale_patch() {
    let f = Fixture::new().await;
    let older = f.open("older", 1_000).await;
    let newer = f.open("newer", 2_000).await;
    f.say(&newer, "user", "  Fix the flaky\nbuild please ");
    let before = f.branch(&newer);
    let (status, listed) = f.get("").await;
    assert_eq!(status, 200);
    let row = &listed["sessions"][0];
    assert_eq!(row["uid"], newer.session.as_str());
    assert_eq!(row["title"], "Fix the flaky build please");
    assert_eq!(row["meta_rev"], 0);

    let (status, renamed) = f
        .patch(
            &newer,
            json!({"expected_meta_rev": 0, "title": " Release notes "}),
        )
        .await;
    assert_eq!(status, 200, "{renamed}");
    assert_eq!(renamed["title"], "Release notes");
    assert_eq!(renamed["meta_rev"], 1);
    assert_eq!(f.title_source(&newer), "user");
    let snapshot = f.kernel.snapshot(&newer).unwrap();
    assert_eq!(snapshot.title, "Release notes");
    assert!(!snapshot.archived);
    assert!(f.kernel.snapshot(&older).unwrap().title.is_empty());

    // A patch from the view read before the rename fails and keeps the title.
    let (status, stale) = f
        .patch(&newer, json!({"expected_meta_rev": 0, "title": "Other"}))
        .await;
    assert_eq!(status, 409);
    assert_eq!(stale["code"], "session_meta_stale");
    let rows = f.list(false);
    assert_eq!(
        uids(&rows),
        [newer.session.as_str(), older.session.as_str()]
    );
    assert_eq!(rows[0].title, "Release notes");
    assert_eq!(rows[0].meta_rev, 1);
    // A title is metadata. It never moves the head, the branch revision or the sort time.
    assert_eq!(f.branch(&newer), before);
    assert_eq!(rows[0].updated_ms, 2_000);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn list_pages_in_a_stable_order_and_shows_status_and_preview() {
    let f = Fixture::new().await;
    let a = f.open("a", 3_000).await;
    let b = f.open("b", 3_000).await;
    let c = f.open("c", 1_000).await;
    let fork = f.id(&a);
    f.write(|tx| {
        tx.execute(
            "INSERT INTO branch (session_id, id, name, updated_ms) VALUES (?1, 'side', 'side', 500)",
            [fork],
        )?;
        Ok(())
    });
    f.say(&a, "user", "first question");
    f.say(&a, "assistant", "the latest answer");
    f.say(&a, "tool_call", "{}");

    // Rows with one time keep the newer session first, and every page continues the last.
    let all = f.list(false);
    assert_eq!(
        uids(&all),
        [b.session.as_str(), a.session.as_str(), c.session.as_str()]
    );
    let (status, first) = f.get("?limit=2").await;
    assert_eq!(status, 200);
    assert_eq!(first["sessions"].as_array().unwrap().len(), 2);
    let next = first["next"].as_str().unwrap().to_owned();
    let (_, second) = f.get(&format!("?limit=2&after={next}")).await;
    assert_eq!(second["sessions"][0]["uid"], c.session.as_str());
    assert!(second.get("next").is_none());
    assert_eq!(f.get("?after=bad").await.0, 400);
    assert_eq!(f.get("?workspace=/etc").await.0, 400);

    let row = &all[1];
    assert_eq!(row.branch_count, 2);
    assert_eq!(row.preview, "the latest answer");
    assert_eq!(row.title, "first question");
    assert_eq!(all[0].title, "", "a session without messages has no title");

    let id_b = f.id(&b);
    let id_c = f.id(&c);
    f.write(|tx| {
        for (session, status) in [(id_b, "running"), (id_c, "failed")] {
            tx.execute(
                "INSERT INTO run (session_id, branch_id, owner, epoch, status, updated_ms, lock_protocol)
                 VALUES (?1, 'main', 'fixture', 1, ?2, 1, ?3)",
                params![session, status, db::WRITE_LOCK_PROTOCOL],
            )?;
        }
        Ok(())
    });
    let call = f.say(&b, "tool_call", "{}");
    f.write(|tx| {
        tx.execute(
            "INSERT INTO exec (call_node_id, run_id, class, state, lock_protocol)
             VALUES (?1, (SELECT id FROM run WHERE session_id = ?2), 'fs_write', 'awaiting', ?3)",
            params![call, id_b, db::WRITE_LOCK_PROTOCOL],
        )?;
        Ok(())
    });
    let statuses: Vec<_> = f.list(false).iter().map(|row| row.status).collect();
    assert_eq!(
        statuses,
        [
            SessionStatus::AsksYou,
            SessionStatus::Idle,
            SessionStatus::Failed
        ]
    );
    assert_eq!(uids(&f.list(false)), uids(&all), "status never reorders");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn archive_refuses_an_active_run_and_moves_the_row() {
    let f = Fixture::new().await;
    let busy = f.open("busy", 2_000).await;
    let done = f.open("done", 1_000).await;
    let id = f.id(&busy);
    f.write(|tx| {
        tx.execute(
            "INSERT INTO run (session_id, branch_id, owner, epoch, status, updated_ms, lock_protocol)
             VALUES (?1, 'main', 'fixture', 1, 'parked', 1, ?2)",
            params![id, db::WRITE_LOCK_PROTOCOL],
        )?;
        Ok(())
    });
    let (status, refused) = f
        .patch(&busy, json!({"expected_meta_rev": 0, "archived": true}))
        .await;
    assert_eq!(status, 409);
    assert_eq!(refused["code"], "run_active");
    assert_eq!(f.list(false).len(), 2);

    let (status, archived) = f
        .patch(&done, json!({"expected_meta_rev": 0, "archived": true}))
        .await;
    assert_eq!(status, 200, "{archived}");
    assert_eq!(archived["archived"], true);
    assert_eq!(uids(&f.list(false)), [busy.session.as_str()]);
    assert_eq!(uids(&f.list(true)), [done.session.as_str()]);
    let (_, listed) = f.get("?archived=true").await;
    assert_eq!(listed["sessions"][0]["uid"], done.session.as_str());
    assert_eq!(listed["sessions"][0]["updated_ms"], 1_000);

    let (status, restored) = f
        .patch(&done, json!({"expected_meta_rev": 1, "archived": false}))
        .await;
    assert_eq!(status, 200, "{restored}");
    assert_eq!(f.list(false).len(), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prompt_restores_archived_session_and_reports_its_run_start() {
    let f = Fixture::new().await;
    let addr = f.open("archived", 2_000).await;
    let other = f.open("also archived", 1_000).await;
    for session in [&addr, &other] {
        assert_eq!(
            f.patch(session, json!({"expected_meta_rev": 0, "archived": true, "title": "Saved session"}))
                .await
                .0,
            200,
        );
    }
    let snapshot = f.kernel.snapshot(&addr).unwrap();
    assert_eq!(snapshot.title, "Saved session");
    assert!(snapshot.archived);
    let (_, active) = f.get("").await;
    assert_eq!(active["archived_count"], 2);
    assert_eq!(active["sessions"], json!([]));
    let (_, archived) = f.get("?archived=true&limit=1").await;
    assert_eq!(archived["archived_count"], 2);
    assert_eq!(archived["sessions"].as_array().unwrap().len(), 1);
    let after = archived["next"].as_str().unwrap();
    let (_, next) = f
        .get(&format!("?archived=true&limit=1&after={after}"))
        .await;
    assert_eq!(next["archived_count"], 2);
    assert_eq!(next["sessions"][0]["uid"], other.session);

    let mut events = f.kernel.subscribe(&addr, Cursor::Live).unwrap();
    let prompt = KernelCommand::Prompt {
        addr: addr.clone(),
        op: OpId("resume".into()),
        content: vec![ContentPart::Text {
            text: "Continue".into(),
        }],
        expected_head: None,
        turn_key: None,
        plan_implement: false,
    };
    let ack = f.kernel.dispatch(prompt.clone()).await.unwrap();
    let run = ack.run.unwrap();
    let event = events.next().await.unwrap();
    assert!(
        matches!(
            event.ev,
            ServerEvent::DocPatch { ref scope, ref key, ref value, ref session_uid, .. }
                if scope == "session_meta" && key.as_deref() == Some("archived")
                    && *value == json!(false) && *session_uid == addr.session
        ),
        "{event:?}"
    );

    let started_ms = f.write(|tx| {
        Ok(tx.query_row(
            "UPDATE run SET updated_ms = started_ms + 1 WHERE id = ?1 RETURNING started_ms",
            [run],
            |row| row.get::<_, i64>(0),
        )?)
    });
    assert!(f.kernel.dispatch(prompt).await.unwrap().duplicate);
    let (_, active) = f.get("").await;
    assert_eq!(active["archived_count"], 1);
    let row = &active["sessions"][0];
    assert_eq!(row["uid"], addr.session);
    assert_eq!(row["archived"], false);
    assert_eq!(row["meta_rev"], 2);
    assert_eq!(row["status"], "running");
    assert_eq!(row["running_jobs"], 0);
    assert_eq!(row["run_started_ms"], started_ms);

    f.kernel
        .dispatch(KernelCommand::Cancel { addr })
        .await
        .unwrap();
    loop {
        let event = events.next().await.unwrap();
        if matches!(
            event.ev,
            ServerEvent::RunState {
                phase: RunPhase::Aborted,
                ..
            }
        ) {
            break;
        }
    }
    assert_eq!(f.list(false)[0].run_started_ms, None);
}

#[tokio::test]
async fn team_counts_running_members_once_each() {
    let f = Fixture::new().await;
    let lead = f.open("lead", 3_000).await;
    let member = f.open("member", 2_000).await;
    let parked = f.open("parked", 1_000).await;
    let (lead_id, member_id, parked_id) = (f.id(&lead), f.id(&member), f.id(&parked));
    f.write(|tx| {
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget)
             VALUES (1, ?1, 'workspace_write', '{}')",
            [lead_id],
        )?;
        tx.execute(
            "INSERT INTO member (session_id, team_id) VALUES (?1, 1), (?2, 1), (?3, 1)",
            params![lead_id, member_id, parked_id],
        )?;
        tx.execute(
            "INSERT INTO run (session_id, branch_id, owner, epoch, status, started_ms, updated_ms, lock_protocol)
             VALUES (?1, 'main', 'fixture', 1, 'running', 10, 100, ?4),
                    (?2, 'main', 'fixture', 1, 'running', 20, 200, ?4),
                    (?2, 'side', 'fixture', 1, 'running', 30, 300, ?4),
                    (?3, 'main', 'fixture', 1, 'parked', 40, 400, ?4)",
            params![lead_id, member_id, parked_id, db::WRITE_LOCK_PROTOCOL],
        )?;
        Ok(())
    });
    let rows = f.list(false);
    assert_eq!(uids(&rows), [lead.session.as_str()]);
    let team = rows[0].team.as_ref().unwrap();
    assert_eq!(team.members, 3);
    assert_eq!(team.running_members, 2);
    assert_eq!(rows[0].run_started_ms, Some(30));

    f.write(|tx| {
        tx.execute(
            "UPDATE run SET status = 'done' WHERE session_id = ?1",
            [member_id],
        )?;
        Ok(())
    });
    let rows = f.list(false);
    assert_eq!(rows[0].team.as_ref().unwrap().running_members, 1);
    assert_eq!(rows[0].run_started_ms, Some(10));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn patch_takes_only_metadata_and_folds_team_members() {
    let f = Fixture::new().await;
    let fine = f.open("fine", 3_000).await;
    let lead = f.open("lead", 2_000).await;
    let member = f.open("member", 1_000).await;
    for body in [
        json!({"expected_meta_rev": 0, "workspace_root": "/etc"}),
        json!({"expected_meta_rev": 0, "title": "x", "token": "secret"}),
        json!({"title": "missing revision"}),
        json!({"expected_meta_rev": 0}),
        json!({"expected_meta_rev": 0, "title": "   "}),
        json!({"expected_meta_rev": 0, "title": "two\nlines"}),
    ] {
        let (status, refused) = f.patch(&fine, body.clone()).await;
        assert_eq!(status, 400, "{body} gave {refused}");
    }
    assert_eq!(f.list(false)[0].meta_rev, 0);

    let (lead_id, member_id) = (f.id(&lead), f.id(&member));
    let brief = f.say(&lead, "user", "brief");
    f.write(|tx| {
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
            params![member_id, lead_id, brief],
        )?;
        Ok(())
    });
    // The lead stands for its team in the list. Its members do not show up on their own.
    assert_eq!(
        uids(&f.list(false)),
        [fine.session.as_str(), lead.session.as_str()]
    );
    // A person edits team metadata through the lead.
    for body in [
        json!({"expected_meta_rev": 0, "title": "renamed"}),
        json!({"expected_meta_rev": 0, "archived": true}),
    ] {
        let (status, refused) = f.patch(&member, body.clone()).await;
        assert_eq!(status, 409, "{body} gave {refused}");
        assert_eq!(refused["code"], "member_session");
    }
    let (status, renamed) = f
        .patch(&lead, json!({"expected_meta_rev": 0, "title": "renamed"}))
        .await;
    assert_eq!(status, 200, "{renamed}");
    assert_eq!(
        (&renamed["title"], &renamed["meta_rev"]),
        (&json!("renamed"), &json!(1))
    );
    let source: String = f.write(|tx| {
        Ok(tx.query_row(
            "SELECT title_source FROM session WHERE id = ?1",
            [lead_id],
            |row| row.get(0),
        )?)
    });
    assert_eq!(
        source, "user",
        "a generated title or the lead's tool never replaces it"
    );
    let (status, archived) = f.patch(&lead, json!({
        "expected_meta_rev": 1, "archived": true
    })).await;
    assert_eq!(status, 200, "{archived}");
    assert_eq!(uids(&f.list(true)), [lead.session.as_str()]);
    let (status, restored) = f.patch(&lead, json!({
        "expected_meta_rev": 2, "archived": false
    })).await;
    assert_eq!(status, 200, "{restored}");
    assert_eq!(uids(&f.list(false)), [fine.session.as_str(), lead.session.as_str()]);
    let (status, _) = f
        .patch(
            &SessionAddr {
                session: "missing".into(),
                branch: "main".into(),
            },
            json!({"expected_meta_rev": 0, "title": "x"}),
        )
        .await;
    assert_eq!(status, 404);
}

/// The session table as a build without session metadata created it.
const LEGACY_SESSION: &str = "CREATE TABLE session (
    id              INTEGER PRIMARY KEY,
    uid             TEXT NOT NULL UNIQUE,
    workspace_root  TEXT NOT NULL,
    title           TEXT NOT NULL DEFAULT '',
    active_branch   TEXT NOT NULL DEFAULT 'main',
    created_ms      INTEGER NOT NULL,
    archived        INTEGER NOT NULL DEFAULT 0
) STRICT;";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn titles_from_an_older_build_count_as_set_by_a_person() {
    let data = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(data.path().join("data")).unwrap();
    let conn = db::open(&data.path().join("data/harness.sqlite")).unwrap();
    conn.execute_batch(LEGACY_SESSION).unwrap();
    for (uid, title) in [("titled", "Imported plan"), ("untitled", "")] {
        conn.execute(
            "INSERT INTO session (uid, workspace_root, title, created_ms) VALUES (?1, '/w', ?2, 5)",
            params![uid, title],
        )
        .unwrap();
    }
    drop(conn);
    let f = Fixture::on(data).await;
    let addr = |uid: &str| SessionAddr {
        session: uid.into(),
        branch: "main".into(),
    };
    assert_eq!(f.title_source(&addr("titled")), "user");
    assert_eq!(f.title_source(&addr("untitled")), "empty");
    let rows = f.list(false);
    assert_eq!(uids(&rows), ["untitled", "titled"]);
    assert!(
        rows.iter()
            .all(|row| row.meta_rev == 0 && row.updated_ms == 5)
    );
    // The second start finds the columns and leaves the sources alone.
    drop(f.kernel);
    let again = Fixture::on(f.data).await;
    assert_eq!(again.title_source(&addr("titled")), "user");
}

#[tokio::test]
async fn startup_backfills_legacy_worktree_sources() {
    let data = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(data.path().join("data")).unwrap();
    let conn = db::open(&data.path().join("data/harness.sqlite")).unwrap();
    conn.execute_batch(LEGACY_SESSION).unwrap();
    let uid = uuid::Uuid::now_v7().to_string();
    let record_dir = data.path().join("data/worktrees").join(&uid);
    let worktree = record_dir.join("root");
    let source = data.path().join("repo");
    std::fs::create_dir_all(&worktree).unwrap();
    std::fs::create_dir(&source).unwrap();
    std::fs::write(
        record_dir.join("isolation.json"),
        json!({"kind": "worktree", "source": source, "root": worktree}).to_string(),
    )
    .unwrap();
    conn.execute(
        "INSERT INTO session (uid, workspace_root, created_ms) VALUES (?1, ?2, 1)",
        params![uid, worktree.to_string_lossy()],
    )
    .unwrap();
    drop(conn);

    let f = Fixture::on(data).await;
    let rows = f.list(false);
    assert_eq!(rows[0].uid, uid);
    assert_eq!(rows[0].source_workspace.as_deref(), source.to_str());
    f.write(|tx| {
        tx.execute(
            "UPDATE session SET source_workspace = '/saved' WHERE uid = ?1",
            [&uid],
        )?;
        Ok(())
    });
    let again = Fixture::on(f.data).await;
    assert_eq!(
        again.list(false)[0].source_workspace.as_deref(),
        Some("/saved")
    );
}

#[test]
fn every_listed_field_reaches_the_wire() {
    let row = SessionSummary {
        uid: "s".into(),
        workspace: "/w".into(),
        source_workspace: Some("/source".into()),
        title: "t".into(),
        archived: false,
        meta_rev: 2,
        branch_count: 1,
        preview: "p".into(),
        status: SessionStatus::AsksYou,
        running_jobs: 0,
        run_started_ms: Some(7),
        updated_ms: 9,
        team: Some(TeamListing {
            id: 4,
            members: 2,
            running_members: 1,
            last_from: Some("m".into()),
        }),
        isolation: Some(IsolationKind::Worktree),
    };
    let wire = serde_json::to_value(&row).unwrap();
    assert_eq!(
        wire,
        json!({"uid": "s", "workspace": "/w", "source_workspace": "/source", "title": "t",
            "archived": false, "meta_rev": 2, "branch_count": 1, "preview": "p", "status": "asks_you",
            "running_jobs": 0, "run_started_ms": 7, "updated_ms": 9,
            "team": {"id": 4, "members": 2, "running_members": 1, "last_from": "m"},
            "isolation": "worktree"})
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn patch_session_broadcasts_session_meta_event() {
    let f = Fixture::new().await;
    let addr = f.open("work", 1_000).await;
    let mut stream = f.kernel.subscribe(&addr, vf_harness::kernel::Cursor::Live).unwrap();

    let (status, renamed) = f
        .patch(&addr, json!({"expected_meta_rev": 0, "title": "Live renamed"}))
        .await;
    assert_eq!(status, 200, "{renamed}");

    let env = tokio::time::timeout(std::time::Duration::from_secs(5), stream.next())
        .await
        .expect("session_meta event timeout")
        .expect("stream ended");
    match env.ev {
        vf_harness_proto::events::ServerEvent::DocPatch {
            session_uid,
            scope,
            key,
            value,
            ..
        } => {
            assert_eq!(session_uid, addr.session);
            assert_eq!(scope, "session_meta");
            assert_eq!(key.as_deref(), Some("title"));
            assert_eq!(value["title"], "Live renamed");
            assert_eq!(value["title_source"], "user");
            assert_eq!(value["meta_rev"], 1);
            assert_eq!(value["archived"], false);
        }
        other => panic!("expected DocPatch(session_meta), got {other:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn team_brief_ignores_member_posts_to_user() {
    let f = Fixture::new().await;
    let lead = f.open("lead", 2_000).await;
    let member = f.open("member", 1_000).await;
    let lead_id = f.id(&lead);
    let member_id = f.id(&member);
    let member_call = f.say(&member, "tool_call", "{}");
    f.write(|tx| {
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [lead_id],
        )?;
        tx.execute(
            "INSERT INTO member (session_id, team_id) VALUES (?1, 1), (?2, 1)",
            params![lead_id, member_id],
        )?;
        // Member post to user with LOWER message id than the person's brief.
        tx.execute(
            "INSERT INTO message (id, sender_scope, op, source_node, target, body, needs_reply, created_ms)
             VALUES (1, 'call', '1', ?1, 'user', 'member early report', 0, 10)",
            [member_call],
        )?;
        // Person's brief (source_node IS NULL) with HIGHER message id.
        tx.execute(
            "INSERT INTO message (id, sender_scope, op, source_node, target, body, needs_reply, created_ms)
             VALUES (2, 'create', 'op1', NULL, 'lead', 'original person brief', 0, 20)",
            [],
        )?;
        tx.execute(
            "INSERT INTO delivery (message_id, recipient, status) VALUES (2, ?1, 'delivered')",
            [lead_id],
        )?;
        Ok(())
    });
    let rows = f.list(false);
    let team_row = rows.iter().find(|r| r.uid == lead.session).unwrap();
    assert_eq!(team_row.title, "original person brief");
}
