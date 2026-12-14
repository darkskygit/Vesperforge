//! A file rollback preflight names the runs that block it and leaves them running.

#![cfg(any(target_os = "macos", target_os = "linux"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use rusqlite::{Connection, params};
use serde_json::json;
use tempfile::TempDir;
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
use vf_harness::kernel::{Cursor, HostInjection, KernelConfig, SessionKernel, db};
use vf_harness_proto::events::{KernelCommand, ServerEvent};
use vf_harness_proto::rollback::*;
use vf_harness_proto::tree::{OpId, SessionAddr};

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
        Box::pin(async { Ok(ModelTurn::default()) })
    }
}

struct Fixture {
    data: TempDir,
    root: PathBuf,
    kernel: SessionKernel,
    addr: SessionAddr,
}

impl Fixture {
    async fn new() -> Self {
        let data = tempfile::tempdir().unwrap();
        let root = data.path().canonicalize().unwrap().join("outer/workspace");
        fs::create_dir_all(&root).unwrap();
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: data.path().join("data"),
            model: Arc::new(Idle),
            registry: Arc::new(Registry::new(builtin::core_contributions(
                PermissionMode::Ask,
            ))),
            streams: None,
            log_poll: None,
        })
        .unwrap();
        let addr = kernel
            .open(root.clone(), HostInjection::default())
            .await
            .unwrap();
        Self {
            data,
            root,
            kernel,
            addr,
        }
    }

    fn conn(&self) -> Connection {
        db::open(&self.data.path().join("data/harness.sqlite")).unwrap()
    }

    async fn open(&self, workspace: &Path) -> SessionAddr {
        fs::create_dir_all(workspace).unwrap();
        self.kernel
            .open(workspace.to_owned(), HostInjection::default())
            .await
            .unwrap()
    }

    fn session_id(&self, addr: &SessionAddr) -> i64 {
        self.conn()
            .query_row(
                "SELECT id FROM session WHERE uid = ?1",
                [&addr.session],
                |row| row.get(0),
            )
            .unwrap()
    }

    fn image(&self, bytes: &str) -> (String, String) {
        let hash = self
            .kernel
            .blobs()
            .put(bytes.as_bytes(), "application/octet-stream")
            .unwrap();
        let raw = json!({"Present": {"hash": hash, "bytes": bytes.len(), "lines": bytes.lines().count()}});
        (hash, raw.to_string())
    }

    /// Records one finished write of `path` from `before` to `after` at the head of the session.
    fn seed_write(&self, path: &str, before: &str, after: &str) {
        let (before_hash, before) = self.image(before);
        let (after_hash, after) = self.image(after);
        let conn = self.conn();
        let session = self.session_id(&self.addr);
        let head = self.kernel.snapshot(&self.addr).unwrap().head;
        conn.execute(
            "INSERT INTO node (session_id, parent_id, kind, call_id, meta_json, created_ms)
             VALUES (?1, ?2, 'tool_call', 'fixture-call', '{\"tool\":\"write\"}', 1)",
            params![session, head],
        )
        .unwrap();
        let call = conn.last_insert_rowid();
        conn.execute(
            "INSERT INTO run (session_id, branch_id, owner, epoch, tail_node_id, status, updated_ms, lock_protocol)
             VALUES (?1, 'main', ?2, 1, ?3, 'done', 1, ?4)",
            params![session, self.kernel.owner(), call, db::WRITE_LOCK_PROTOCOL],
        )
        .unwrap();
        let run = conn.last_insert_rowid();
        conn.execute(
            "INSERT INTO exec (call_node_id, run_id, class, state, lock_protocol) VALUES (?1, ?2, 'fs_write', 'done', ?3)",
            params![call, run, db::WRITE_LOCK_PROTOCOL],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO fs_write_file VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![call, path, before_hash, after_hash, before, after],
        )
        .unwrap();
        conn.execute(
            "UPDATE branch SET head_node_id = ?1, rev = rev + 1 WHERE session_id = ?2",
            params![call, session],
        )
        .unwrap();
    }

    /// Starts a fixture run of `addr` with `status` and returns its blocker entry.
    fn start_run(&self, addr: &SessionAddr, epoch: u64, status: &str) -> FileRollbackBlocker {
        let conn = self.conn();
        conn.execute(
            "INSERT INTO run (session_id, branch_id, owner, epoch, status, updated_ms, lock_protocol)
             VALUES (?1, ?2, ?3, ?4, ?5, 1, ?6)",
            params![self.session_id(addr), addr.branch, self.kernel.owner(), epoch as i64, status, db::WRITE_LOCK_PROTOCOL],
        )
        .unwrap();
        FileRollbackBlocker {
            addr: addr.clone(),
            run_id: conn.last_insert_rowid(),
            epoch,
        }
    }

    /// Marks a fixture run as writing `target` through an unsettled call.
    fn write_intent(&self, blocker: &FileRollbackBlocker, target: &Path) {
        let conn = self.conn();
        conn.execute(
            "INSERT INTO node (session_id, kind, call_id, meta_json, created_ms)
             VALUES (?1, 'tool_call', 'fixture-intent', '{\"tool\":\"write\"}', 1)",
            [self.session_id(&blocker.addr)],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO exec (call_node_id, run_id, class, state, write_target, lock_protocol)
             VALUES (?1, ?2, 'fs_write', 'intent', ?3, ?4)",
            params![
                conn.last_insert_rowid(),
                blocker.run_id,
                target.to_str().unwrap(), db::WRITE_LOCK_PROTOCOL,
            ],
        )
        .unwrap();
    }

    fn stop_runs(&self) {
        self.conn()
            .execute(
                "UPDATE run SET status = 'done' WHERE status IN ('running', 'parked', 'fenced')",
                [],
            )
            .unwrap();
    }

    fn run_status(&self, run_id: i64) -> String {
        self.conn()
            .query_row("SELECT status FROM run WHERE id = ?1", [run_id], |row| {
                row.get(0)
            })
            .unwrap()
    }

    fn preflight(&self) -> FileRollbackPlan {
        let tip = self.kernel.snapshot(&self.addr).unwrap().head.unwrap();
        self.kernel
            .rollback_preflight(&self.addr, FileRollbackPreflight { anchor: None, tip })
            .unwrap()
    }
}

fn apply(addr: &SessionAddr, plan: &FileRollbackPlan, op: &str) -> KernelCommand {
    KernelCommand::FileRollback {
        addr: addr.clone(),
        op: OpId(op.into()),
        plan_id: plan.plan_id.clone(),
        plan_fp: plan.plan_fp.clone(),
        choices: vec![FileRollbackSelection {
            path: "file.txt".into(),
            choice: FileRollbackChoice::RestoreBefore,
        }],
    }
}

fn assert_blocked(plan: &FileRollbackPlan, expected: &[FileRollbackBlocker]) {
    assert_eq!(plan.blocked, Some(FileRollbackBlocked::RunActive));
    assert_eq!(plan.blockers, expected);
    assert!(plan.files.is_empty() && plan.untracked.is_empty());
}

#[tokio::test]
async fn lists_nested_workspace_runs() {
    let f = Fixture::new().await;
    let file = f.root.join("file.txt");
    fs::write(&file, "agent\n").unwrap();
    f.seed_write("file.txt", "old\n", "agent\n");
    let clean = f.preflight();
    assert_eq!(clean.blocked, None);
    assert!(clean.blockers.is_empty());
    assert!(
        !serde_json::to_value(&clean)
            .unwrap()
            .as_object()
            .unwrap()
            .contains_key("blockers")
    );

    let outer = f.root.parent().unwrap();
    let inner = f.open(&f.root.join("crates/inner")).await;
    let parent = f.open(outer).await;
    let sibling = f.open(&outer.join("sibling")).await;
    let other_branch = SessionAddr {
        branch: "side".into(),
        ..f.addr.clone()
    };
    f.conn()
        .execute(
            "INSERT INTO branch (session_id, id, name, updated_ms) VALUES (?1, 'side', 'side', 1)",
            [f.session_id(&f.addr)],
        )
        .unwrap();
    let expected = vec![
        f.start_run(&inner, 3, "running"),
        f.start_run(&parent, 1, "parked"),
        f.start_run(&other_branch, 2, "running"),
    ];
    let unrelated = f.start_run(&sibling, 4, "running");
    let plan = f.preflight();
    assert_blocked(&plan, &expected);
    assert!(!plan.blockers.contains(&unrelated));
    let wire = serde_json::to_value(&plan).unwrap();
    assert_eq!(wire["blocked"], "run_active");
    assert_eq!(
        wire["blockers"][0],
        json!({"addr": {"session": inner.session, "branch": "main"}, "run_id": expected[0].run_id, "epoch": 3})
    );
    assert_eq!(
        serde_json::from_value::<FileRollbackPlan>(wire).unwrap(),
        plan
    );
    assert_eq!(
        f.kernel
            .dispatch(apply(&f.addr, &plan, "blocked"))
            .await
            .unwrap_err()
            .code(),
        "run_active"
    );
    let statuses: Vec<_> = expected
        .iter()
        .map(|blocker| f.run_status(blocker.run_id))
        .collect();
    assert_eq!(statuses, ["running", "parked", "running"]);

    // A dead writer in an unrelated workspace still blocks the file it was writing.
    f.stop_runs();
    let fenced = f.start_run(&sibling, 5, "fenced");
    f.write_intent(&fenced, &file);
    assert_blocked(&f.preflight(), std::slice::from_ref(&fenced));

    // A plan checked while idle still fails when a run starts before it applies.
    f.stop_runs();
    let plan = f.preflight();
    assert_eq!(plan.blocked, None);
    let late = f.start_run(&inner, 6, "running");
    assert_eq!(
        f.kernel
            .dispatch(apply(&f.addr, &plan, "late"))
            .await
            .unwrap_err()
            .code(),
        "run_active"
    );
    assert_eq!(f.run_status(late.run_id), "running");

    // Undoing a rollback checks the same overlapping roots.
    f.stop_runs();
    let snapshot = f.kernel.snapshot(&f.addr).unwrap();
    let mut events = f
        .kernel
        .subscribe(&f.addr, Cursor::After(snapshot.last_seq))
        .unwrap();
    let plan = f.preflight();
    let ack = f
        .kernel
        .dispatch(apply(&f.addr, &plan, "apply"))
        .await
        .unwrap();
    let record = ack.node.unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        while let Some(event) = events.next().await {
            if matches!(event.ev, ServerEvent::FileRollbackSettled { node_id, .. } if node_id == record) {
                return;
            }
        }
        panic!("rollback stream closed before settlement");
    })
    .await
    .unwrap();
    assert_eq!(fs::read_to_string(&file).unwrap(), "old\n");
    let undo = |f: &Fixture| {
        f.kernel
            .rollback_undo_preflight(&f.addr, FileRollbackUndoPreflight { record })
            .unwrap()
    };
    assert_eq!(undo(&f).blocked, None);
    let blocker = f.start_run(&parent, 7, "running");
    assert_blocked(&undo(&f), &[blocker]);
}
