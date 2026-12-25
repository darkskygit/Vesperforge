//! Contracts for workspace layout, file rollback and draft ordering.

#![cfg(any(target_os = "macos", target_os = "linux"))]

use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use rusqlite::{Connection, params};
use serde_json::json;
use tempfile::TempDir;
use tokio::sync::Notify;
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::{
    BoxFuture, Contribution, Item, Origin, Registry, Tool, ToolCtx, ToolOutput, ToolSpec,
};
use vf_harness::front::web::router;
use vf_harness::kernel::lock::ProcLock;
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq, Usage,
};
use vf_harness::kernel::plugin_store::PluginStore;
use vf_harness::kernel::{Ack, Cursor, HostInjection, KernelConfig, KernelError, SessionKernel, db};
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::layout::{BuiltinStageLayout, StageLayoutRef};
use vf_harness_proto::rollback::*;
use vf_harness_proto::tree::{ExecClass, NodeKind, OpId, SessionAddr};

struct Script;

impl Model for Script {
    fn family(&self) -> &str {
        "script"
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            if let Some(Message::User { text, .. }) = request.messages.last()
                && let Some(paths) = text.strip_prefix("writes ")
            {
                return Ok(ModelTurn {
                    tool_calls: paths
                        .split(' ')
                        .map(|path| ToolCallReq {
                            call_id: format!("write-{path}"),
                            name: "write".to_owned(),
                            args: json!({"path": path, "content": "agent\n"}),
                            thought: None,
                        })
                        .collect(),
                    ..ModelTurn::default()
                });
            }
            if let Some(Message::User { text, .. }) = request.messages.last()
                && let Some((tool, path)) = text.split_once(' ')
                && matches!(tool, "write" | "edit")
            {
                let args = if tool == "write" {
                    json!({"path": path, "content": "agent\n"})
                } else {
                    json!({"path": path, "old": "agent", "new": "edited"})
                };
                return Ok(ModelTurn {
                    tool_calls: vec![ToolCallReq {
                        call_id: format!("{tool}-{path}"),
                        name: tool.to_owned(),
                        args,
                        thought: None,
                    }],
                    ..ModelTurn::default()
                });
            }
            sink(Delta::Reasoning("think".into()));
            sink(Delta::Text("answer".into()));
            Ok(ModelTurn {
                reasoning: "think".into(),
                text: "answer".into(),
                usage: Usage {
                    input: Some(12),
                    output: Some(5),
                    ..Usage::default()
                },
                ..ModelTurn::default()
            })
        })
    }
}

struct ControlledWrite {
    spec: ToolSpec,
    path: String,
    bytes: &'static [u8],
    targeted: Notify,
    wrote: Notify,
    called: AtomicBool,
    release: Option<Notify>,
}

impl ControlledWrite {
    fn new(path: impl Into<String>, bytes: &'static [u8], pause: bool) -> Self {
        Self {
            spec: ToolSpec {
                name: "write".to_owned(),
                description: "Write fixture bytes".to_owned(),
                parameters: json!({"type": "object"}),
                class: ExecClass::FsWrite,
            },
            path: path.into(),
            bytes,
            targeted: Notify::new(),
            wrote: Notify::new(),
            called: AtomicBool::new(false),
            release: pause.then(Notify::new),
        }
    }
}

impl Tool for ControlledWrite {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn file_write_target(&self, _: &serde_json::Value, ctx: &ToolCtx) -> Option<PathBuf> {
        self.targeted.notify_one();
        Some(ctx.workspace.join(&self.path))
    }

    fn call<'a>(&'a self, _: serde_json::Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            self.called.store(true, Ordering::Relaxed);
            let path = ctx.workspace.join(&self.path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, self.bytes).unwrap();
            self.wrote.notify_one();
            if let Some(release) = &self.release {
                release.notified().await;
            }
            ToolOutput {
                file_path: Some(path.to_str().unwrap().to_owned()),
                ..ToolOutput::ok("done")
            }
        })
    }
}

#[tokio::test]
async fn independent_kernels_serialize_file_write_images() {
    assert_file_write_images("", "tracked.txt", "", "tracked.txt", false).await;
}

#[tokio::test]
async fn nested_workspaces_serialize_write_images_and_default_rollback() {
    assert_file_write_images("", "sub/shared.txt", "sub", "shared.txt", false).await;
}

#[tokio::test]
async fn hard_links_serialize_write_images_and_default_rollback() {
    assert_file_write_images("", "a.txt", "", "b.txt", true).await;
}

/// Whether the volume of `dir` resolves the first components of `left` and `right` to one entry.
fn names_match(dir: &Path, left: &str, right: &str) -> bool {
    let first = |path: &str| path.split('/').next().unwrap().to_owned();
    let probe = dir.join(format!("probe-{}", first(left)));
    fs::write(&probe, b"").unwrap();
    let matched = dir.join(format!("probe-{}", first(right))).exists();
    fs::remove_file(&probe).unwrap();
    matched
}

async fn wait_done(events: &mut vf_harness::kernel::EventStream) {
    loop {
        let event = events.next().await.expect("run ended without a receipt");
        if let ServerEvent::RunState {
            phase: RunPhase::Done,
            ..
        } = event.ev
        {
            break;
        }
    }
}

/// Case variants, and composed and decomposed Unicode names, including a nested name whose
/// directory the first writer creates while it holds the lock.
const SPELLINGS: [(&str, &str); 3] = [
    ("Foo.txt", "foo.txt"),
    ("\u{e9}.txt", "e\u{301}.txt"),
    ("\u{e9}/\u{e9}.txt", "e\u{301}/e\u{301}.txt"),
];

#[tokio::test]
async fn spellings_of_a_new_file_share_one_write_lock_only_when_the_volume_matches_them() {
    for (left, right) in SPELLINGS {
        assert_spellings_share_one_write_lock(left, right).await;
    }
}

async fn assert_spellings_share_one_write_lock(left: &'static str, right: &'static str) {
    let data = tempfile::tempdir().unwrap();
    let root = data.path().canonicalize().unwrap().join("workspace");
    fs::create_dir_all(&root).unwrap();
    let folds = names_match(&root, left, right);
    let first = Arc::new(ControlledWrite::new(left, b"first write", true));
    let second = Arc::new(ControlledWrite::new(right, b"second write", false));
    let a = start_controlled_writer(data.path(), first.clone());
    let b = start_controlled_writer(data.path(), second.clone());
    let a_addr = a
        .open(root.clone(), HostInjection::default())
        .await
        .unwrap();
    let b_addr = b
        .open(root.clone(), HostInjection::default())
        .await
        .unwrap();
    let mut a_events = a.subscribe(&a_addr, Cursor::Live).unwrap();
    let mut b_events = b.subscribe(&b_addr, Cursor::Live).unwrap();
    a.dispatch(prompt(&a_addr, "a", &format!("write {left}")))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        first.wrote.notified().await;
        b.dispatch(prompt(&b_addr, "b", &format!("write {right}")))
            .await
            .unwrap();
        second.targeted.notified().await;
        // One workspace has one writer. Either spelling waits for the first batch to end.
        let blocked = !second.called.load(Ordering::Relaxed);
        first.release.as_ref().unwrap().notify_one();
        assert!(
            blocked,
            "{right:?} was written while the batch writing {left:?} held the workspace"
        );
        wait_done(&mut a_events).await;
        wait_done(&mut b_events).await;
    })
    .await
    .unwrap();
    assert_linked_spellings_share_one_file_lock(left, right).await;

    let conn = db::open(&data.path().join("data/harness.sqlite")).unwrap();
    let images = |addr: &SessionAddr, path: &str| -> (Option<String>, Option<String>) {
        conn.query_row(
            "SELECT f.before_blob_hash, f.after_blob_hash FROM fs_write_file f
             JOIN node n ON n.id = f.call_node_id JOIN session s ON s.id = n.session_id
             WHERE s.uid = ?1 AND f.file_path = ?2",
            params![addr.session, path],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap()
    };
    let bytes = |hash: Option<String>| hash.map(|hash| a.blobs().get(&hash).unwrap().unwrap().0);
    let (before, after) = images(&a_addr, left);
    assert_eq!(bytes(before), None);
    assert_eq!(bytes(after).as_deref(), Some(&b"first write"[..]));
    let (before, after) = images(&b_addr, right);
    let second_before: Option<&[u8]> = if folds { Some(b"first write") } else { None };
    assert_eq!(bytes(before).as_deref(), second_before);
    assert_eq!(bytes(after).as_deref(), Some(&b"second write"[..]));
    let first_now: &[u8] = if folds {
        b"second write"
    } else {
        b"first write"
    };
    assert_eq!(fs::read(root.join(left)).unwrap(), first_now);
    assert_eq!(fs::read(root.join(right)).unwrap(), b"second write");

    for (kernel, addr, path, status, choice) in [
        (
            &a,
            &a_addr,
            left,
            if folds {
                FileRollbackStatus::Conflict
            } else {
                FileRollbackStatus::Clean
            },
            if folds {
                FileRollbackChoice::KeepCurrent
            } else {
                FileRollbackChoice::RestoreBefore
            },
        ),
        (
            &b,
            &b_addr,
            right,
            FileRollbackStatus::Clean,
            FileRollbackChoice::RestoreBefore,
        ),
    ] {
        let tip = kernel.snapshot(addr).unwrap().head.unwrap();
        let plan = kernel
            .rollback_preflight(addr, FileRollbackPreflight { anchor: None, tip })
            .unwrap();
        assert_eq!(plan.files.len(), 1);
        assert_eq!(plan.files[0].path, path);
        assert_eq!(plan.files[0].status, status);
        assert_eq!(plan.files[0].default_choice, Some(choice));
    }
}

/// A writer in a sibling workspace reaches the first workspace through a directory link, so only
/// the file lock stands between the two writers. It waits exactly when the volume folds the names.
async fn assert_linked_spellings_share_one_file_lock(left: &'static str, right: &'static str) {
    let data = tempfile::tempdir().unwrap();
    let base = data.path().canonicalize().unwrap();
    let root = base.join("workspace");
    let other = base.join("other");
    fs::create_dir_all(&root).unwrap();
    fs::create_dir_all(&other).unwrap();
    symlink(&root, other.join("link")).unwrap();
    let folds = names_match(&root, left, right);
    let first = Arc::new(ControlledWrite::new(left, b"first write", true));
    let second = Arc::new(ControlledWrite::new(
        format!("link/{right}"),
        b"second write",
        false,
    ));
    let a = start_controlled_writer(data.path(), first.clone());
    let b = start_controlled_writer(data.path(), second.clone());
    let a_addr = a
        .open(root.clone(), HostInjection::default())
        .await
        .unwrap();
    let b_addr = b.open(other, HostInjection::default()).await.unwrap();
    let mut a_events = a.subscribe(&a_addr, Cursor::Live).unwrap();
    let mut b_events = b.subscribe(&b_addr, Cursor::Live).unwrap();
    a.dispatch(prompt(&a_addr, "a", &format!("write {left}")))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        first.wrote.notified().await;
        b.dispatch(prompt(&b_addr, "b", "write linked"))
            .await
            .unwrap();
        second.targeted.notified().await;
        if folds {
            // The second spelling waits for the file lock the first creator holds.
            let blocked = !second.called.load(Ordering::Relaxed);
            first.release.as_ref().unwrap().notify_one();
            assert!(
                blocked,
                "{right:?} was written while {left:?} was being created"
            );
            wait_done(&mut a_events).await;
            wait_done(&mut b_events).await;
        } else {
            // Distinct names stay independent: the second run ends while the first holds its lock.
            wait_done(&mut b_events).await;
            first.release.as_ref().unwrap().notify_one();
            wait_done(&mut a_events).await;
        }
    })
    .await
    .unwrap();
    let first_now: &[u8] = if folds {
        b"second write"
    } else {
        b"first write"
    };
    assert_eq!(fs::read(root.join(left)).unwrap(), first_now);
    assert_eq!(fs::read(root.join(right)).unwrap(), b"second write");
}

#[tokio::test]
async fn spellings_of_one_entry_in_one_branch_form_one_rollback_range() {
    for &(left, right) in &SPELLINGS[..2] {
        let f = Fixture::new().await;
        let folds = names_match(&f.root, left, right);
        fs::write(f.root.join(left), "first").unwrap();
        let first = f.seed_call(&[(left, None, Some("first"))]);
        fs::write(f.root.join(right), "second").unwrap();
        let second = f.seed_call(&[(right, folds.then_some("first"), Some("second"))]);
        let plan = f.preflight();
        if folds {
            // One entry from the missing original to the last write: restoring it deletes the file.
            assert_eq!(plan.files.len(), 1, "{left:?}");
            let file = &plan.files[0];
            assert_eq!(file.path, left);
            assert_eq!(file.change, FileRollbackChange::Added);
            assert_eq!(file.status, FileRollbackStatus::Clean);
            assert_eq!(file.default_choice, Some(FileRollbackChoice::RestoreBefore));
            assert_eq!(file.call_node_ids, [first, second]);
            let ack = f
                .kernel
                .dispatch(apply(&f.addr, &plan, "rollback", &[left]))
                .await
                .unwrap();
            f.settled(&ack).await;
            assert!(!f.root.join(left).exists());
            assert!(!f.root.join(right).exists());
        } else {
            let mut expected = [(left, first), (right, second)];
            expected.sort();
            assert_eq!(plan.files.len(), 2, "{left:?}");
            for (file, (path, call)) in plan.files.iter().zip(expected) {
                assert_eq!(file.path, path);
                assert_eq!(file.change, FileRollbackChange::Added);
                assert_eq!(file.status, FileRollbackStatus::Clean);
                assert_eq!(file.call_node_ids, [call]);
            }
        }
    }
}

fn start_controlled_writer(data: &Path, writer: Arc<ControlledWrite>) -> SessionKernel {
    let mut contributions = builtin::core_contributions(PermissionMode::FullAccess);
    contributions
        .retain(|item| !matches!(&item.item, Item::Tool(tool) if tool.spec().name == "write"));
    contributions.push(Contribution {
        origin: Origin::Core,
        plugin_id: "fixture".to_owned(),
        order: 0,
        item: Item::Tool(writer),
    });
    SessionKernel::start(KernelConfig {
        data_dir: data.join("data"),
        model: Arc::new(Script),
        registry: Arc::new(Registry::new(contributions)),
        streams: None,
        log_poll: None,
    })
    .unwrap()
}

async fn assert_file_write_images(
    first_root: &str,
    first_path: &'static str,
    second_root: &str,
    second_path: &'static str,
    hard_link: bool,
) {
    let data = tempfile::tempdir().unwrap();
    let root = data.path().canonicalize().unwrap().join("workspace");
    let first_root = root.join(first_root);
    let second_root = root.join(second_root);
    let first_file = first_root.join(first_path);
    let second_file = second_root.join(second_path);
    fs::create_dir_all(first_file.parent().unwrap()).unwrap();
    fs::create_dir_all(second_file.parent().unwrap()).unwrap();
    fs::write(&first_file, b"original").unwrap();
    if hard_link {
        fs::hard_link(&first_file, &second_file).unwrap();
    }
    let first = Arc::new(ControlledWrite::new(first_path, b"first write", true));
    let second = Arc::new(ControlledWrite::new(second_path, b"second write", false));
    let a = start_controlled_writer(data.path(), first.clone());
    let b = start_controlled_writer(data.path(), second.clone());
    assert_ne!(a.owner(), b.owner());
    let a_addr = a.open(first_root, HostInjection::default()).await.unwrap();
    let b_addr = b.open(second_root, HostInjection::default()).await.unwrap();
    let mut a_events = a.subscribe(&a_addr, Cursor::Live).unwrap();
    let mut b_events = b.subscribe(&b_addr, Cursor::Live).unwrap();
    a.dispatch(prompt(&a_addr, "a", &format!("write {first_path}")))
        .await
        .unwrap();

    tokio::time::timeout(Duration::from_secs(5), async {
        first.wrote.notified().await;
        let lock_dir = data.path().join("data/file-locks");
        let meta = fs::symlink_metadata(&second_file).unwrap();
        let mut path_key = b"path:".to_vec();
        if names_match(&root, "Foo", "foo") {
            path_key.extend_from_slice(first_file.to_str().unwrap().to_lowercase().as_bytes());
        } else {
            path_key.extend_from_slice(first_file.as_os_str().as_encoded_bytes());
        }
        let inode_key = format!("inode:{}:{}", meta.dev(), meta.ino());
        for key in [&path_key[..], inode_key.as_bytes()] {
            let hash = assetpack::Hash32::sha3_256(key).to_hex();
            let file = fs::OpenOptions::new()
                .write(true)
                .open(lock_dir.join(format!("{hash}.lock")))
                .unwrap();
            assert!(matches!(file.try_lock(), Err(fs::TryLockError::WouldBlock)));
        }

        b.dispatch(prompt(&b_addr, "b", &format!("write {second_path}")))
            .await
            .unwrap();
        second.targeted.notified().await;
        let blocked = !second.called.load(Ordering::Relaxed);
        first.release.as_ref().unwrap().notify_one();
        assert!(
            blocked,
            "second write entered while the first still held its images"
        );

        for events in [&mut a_events, &mut b_events] {
            loop {
                let event = events.next().await.expect("run ended without a receipt");
                if let ServerEvent::RunState {
                    phase: RunPhase::Done,
                    ..
                } = event.ev
                {
                    break;
                }
            }
        }
    })
    .await
    .unwrap();
    assert_eq!(fs::read(&first_file).unwrap(), b"second write");
    assert_eq!(fs::read(&second_file).unwrap(), b"second write");

    let conn = db::open(&data.path().join("data/harness.sqlite")).unwrap();
    for (addr, path, expected_before, expected_after) in [
        (&a_addr, first_path, &b"original"[..], &b"first write"[..]),
        (
            &b_addr,
            second_path,
            &b"first write"[..],
            &b"second write"[..],
        ),
    ] {
        let (before, after): (String, String) = conn
            .query_row(
                "SELECT f.before_blob_hash, f.after_blob_hash FROM fs_write_file f
             JOIN node n ON n.id = f.call_node_id JOIN session s ON s.id = n.session_id
             WHERE s.uid = ?1 AND f.file_path = ?2",
                params![addr.session, path],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(a.blobs().get(&before).unwrap().unwrap().0, expected_before);
        assert_eq!(a.blobs().get(&after).unwrap().unwrap().0, expected_after);
    }

    for (kernel, addr, path, status, choice, outcome) in [
        (
            &a,
            &a_addr,
            first_path,
            FileRollbackStatus::Conflict,
            FileRollbackChoice::KeepCurrent,
            FileRollbackOutcome::Kept,
        ),
        (
            &b,
            &b_addr,
            second_path,
            FileRollbackStatus::Clean,
            FileRollbackChoice::RestoreBefore,
            FileRollbackOutcome::Restored,
        ),
    ] {
        let tip = kernel.snapshot(addr).unwrap().head.unwrap();
        let plan = kernel
            .rollback_preflight(addr, FileRollbackPreflight { anchor: None, tip })
            .unwrap();
        assert_eq!(plan.files.len(), 1);
        assert_eq!(plan.files[0].path, path);
        assert_eq!(plan.files[0].status, status);
        assert_eq!(plan.files[0].default_choice, Some(choice));
        let selected = [path];
        let restore = if choice == FileRollbackChoice::RestoreBefore {
            selected.as_slice()
        } else {
            &[]
        };
        let ack = kernel
            .dispatch(apply(addr, &plan, "rollback", restore))
            .await
            .unwrap();
        let mut events = kernel
            .subscribe(addr, Cursor::After(ack.seq.unwrap()))
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let event = events
                    .next()
                    .await
                    .expect("rollback stream closed before settlement");
                if let ServerEvent::FileRollbackSettled {
                    node_id, outcomes, ..
                } = event.ev
                    && Some(node_id) == ack.node
                {
                    assert_eq!(outcomes.len(), 1);
                    assert_eq!(outcomes[0].outcome, outcome);
                    break;
                }
            }
        })
        .await
        .unwrap();
    }
    assert_eq!(fs::read(&second_file).unwrap(), b"first write");
    // Rollback replaces the selected name atomically. A different hard link keeps its bytes.
    let first_bytes: &[u8] = if hard_link {
        b"second write"
    } else {
        b"first write"
    };
    assert_eq!(fs::read(&first_file).unwrap(), first_bytes);
}

#[tokio::test]
async fn rollback_preflight_blocks_an_active_hard_link_write_across_workspaces() {
    let owner = Fixture::new().await;
    let tracked = owner.root.join("file");
    fs::write(&tracked, "agent").unwrap();
    owner.seed_call(&[("file", Some("before"), Some("agent"))]);
    let sibling = owner.data.path().canonicalize().unwrap().join("sibling");
    fs::create_dir(&sibling).unwrap();
    fs::hard_link(&tracked, sibling.join("alias")).unwrap();
    let writer = Arc::new(ControlledWrite::new("alias", b"other", true));
    let kernel = start_controlled_writer(owner.data.path(), writer.clone());
    let addr = kernel
        .open(sibling, HostInjection::default())
        .await
        .unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    let plan = owner.preflight();
    assert_eq!(plan.files[0].status, FileRollbackStatus::Clean);
    kernel
        .dispatch(prompt(&addr, "write", "write alias"))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), writer.wrote.notified())
        .await
        .unwrap();

    let blocked = owner.preflight().blocked;
    let apply_result = owner
        .kernel
        .dispatch(apply(&owner.addr, &plan, "rollback", &["file"]))
        .await;
    writer.release.as_ref().unwrap().notify_one();
    assert_eq!(blocked, Some(FileRollbackBlocked::RunActive));
    assert_eq!(apply_result.unwrap_err().code(), "run_active");
    tokio::time::timeout(Duration::from_secs(5), async {
        while let Some(event) = events.next().await {
            if matches!(
                event.ev,
                ServerEvent::RunState {
                    phase: RunPhase::Done,
                    ..
                }
            ) {
                return;
            }
        }
        panic!("run ended without a receipt");
    })
    .await
    .unwrap();
    assert_eq!(
        owner.preflight().files[0].status,
        FileRollbackStatus::Conflict
    );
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
        let root = data.path().canonicalize().unwrap().join("workspace");
        fs::create_dir(&root).unwrap();
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: data.path().join("data"),
            model: Arc::new(Script),
            registry: Arc::new(Registry::new(builtin::core_contributions(
                PermissionMode::FullAccess,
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

    fn preflight(&self) -> FileRollbackPlan {
        let tip = self.kernel.snapshot(&self.addr).unwrap().head.unwrap();
        self.kernel
            .rollback_preflight(&self.addr, FileRollbackPreflight { anchor: None, tip })
            .unwrap()
    }

    async fn settled(&self, ack: &Ack) {
        self.wait_for_record(ack.node.unwrap(), Cursor::After(ack.seq.unwrap()))
            .await;
    }

    async fn wait_for_record(&self, node: i64, cursor: Cursor) {
        let mut events = self.kernel.subscribe(&self.addr, cursor).unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while let Some(event) = events.next().await {
                if matches!(event.ev, ServerEvent::FileRollbackSettled { node_id, .. } if node_id == node) {
                    return;
                }
            }
            panic!("rollback stream closed before settlement");
        }).await.unwrap();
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

    fn image(&self, bytes: Option<&str>) -> (Option<String>, String) {
        let Some(bytes) = bytes else {
            return (None, json!("Missing").to_string());
        };
        let hash = self
            .kernel
            .blobs()
            .put(bytes.as_bytes(), "application/octet-stream")
            .unwrap();
        let raw = json!({"Present": {"hash": hash, "bytes": bytes.len(), "lines": bytes.lines().count()}});
        (Some(hash), raw.to_string())
    }

    fn seed_call(&self, files: &[(&str, Option<&str>, Option<&str>)]) -> i64 {
        let images: Vec<_> = files
            .iter()
            .map(|(path, before, after)| (*path, self.image(*before), self.image(*after)))
            .collect();
        let conn = self.conn();
        let session = self.session_id(&self.addr);
        let branch = self.kernel.snapshot(&self.addr).unwrap();
        conn.execute(
            "INSERT INTO node (session_id, parent_id, kind, call_id, meta_json, created_ms)
             VALUES (?1, ?2, 'tool_call', 'fixture-call', '{\"tool\":\"write\"}', 1)",
            params![session, branch.head],
        )
        .unwrap();
        let call = conn.last_insert_rowid();
        conn.execute(
            "INSERT INTO run (session_id, branch_id, owner, epoch, tail_node_id, status, updated_ms, lock_protocol)
             VALUES (?1, 'main', ?2, 1, ?3, 'done', 1, ?4)",
            params![session, self.kernel.owner(), call, db::WRITE_LOCK_PROTOCOL],
        ).unwrap();
        let run = conn.last_insert_rowid();
        conn.execute("INSERT INTO exec (call_node_id, run_id, class, state, lock_protocol) VALUES (?1, ?2, 'fs_write', 'done', ?3)", params![call, run, db::WRITE_LOCK_PROTOCOL]).unwrap();
        for (path, (before_hash, before), (after_hash, after)) in images {
            conn.execute(
                "INSERT INTO fs_write_file VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![call, path, before_hash, after_hash, before, after],
            )
            .unwrap();
        }
        conn.execute(
            "UPDATE branch SET head_node_id = ?1, rev = rev + 1 WHERE session_id = ?2",
            params![call, session],
        )
        .unwrap();
        call
    }
}

fn prompt(addr: &SessionAddr, op: &str, text: &str) -> KernelCommand {
    KernelCommand::Prompt {
        addr: addr.clone(),
        op: OpId(op.into()),
        content: vec![ContentPart::Text { text: text.into() }],
        expected_head: None,
        turn_key: None,
        plan_implement: false,
    }
}

fn apply(addr: &SessionAddr, plan: &FileRollbackPlan, op: &str, paths: &[&str]) -> KernelCommand {
    KernelCommand::FileRollback {
        addr: addr.clone(),
        op: OpId(op.into()),
        plan_id: plan.plan_id.clone(),
        plan_fp: plan.plan_fp.clone(),
        choices: paths
            .iter()
            .map(|path| FileRollbackSelection {
                path: (*path).to_owned(),
                choice: FileRollbackChoice::RestoreBefore,
            })
            .collect(),
    }
}

async fn turn(fixture: &Fixture, op: &str, text: &str) -> (Option<i64>, String, String) {
    let snapshot = fixture.kernel.snapshot(&fixture.addr).unwrap();
    let mut stream = fixture
        .kernel
        .subscribe(&fixture.addr, Cursor::After(snapshot.last_seq))
        .unwrap();
    fixture
        .kernel
        .dispatch(prompt(&fixture.addr, op, text))
        .await
        .unwrap();
    let (reasoning, answer) = tokio::time::timeout(Duration::from_secs(5), async {
        let mut reasoning = String::new();
        let mut answer = String::new();
        while let Some(env) = stream.next().await {
            match env.ev {
                ServerEvent::ReasoningDelta { delta, .. } => reasoning.push_str(&delta),
                ServerEvent::TokenDelta { delta, .. } => answer.push_str(&delta),
                ServerEvent::NodeCommitted { node, .. } if node.kind == NodeKind::Reasoning => {
                    reasoning = node.body
                }
                ServerEvent::NodeCommitted { node, .. } if node.kind == NodeKind::Assistant => {
                    answer = node.body
                }
                ServerEvent::RunState {
                    phase: RunPhase::Done,
                    ..
                } => break,
                _ => {}
            }
        }
        (reasoning, answer)
    })
    .await
    .unwrap();
    (snapshot.head, reasoning, answer)
}

#[test]
fn concurrent_first_opens_of_one_data_directory_all_succeed() {
    fn failures<T: Send>(
        rounds: usize,
        openers: usize,
        open: impl Fn(&Path) -> Result<T, KernelError> + Sync,
    ) -> Vec<String> {
        (0..rounds)
            .flat_map(|_| {
                let data = tempfile::tempdir().unwrap();
                let barrier = Barrier::new(openers);
                let opened: Vec<_> = std::thread::scope(|scope| {
                    let threads: Vec<_> = (0..openers)
                        .map(|_| {
                            scope.spawn(|| {
                                barrier.wait();
                                open(data.path())
                            })
                        })
                        .collect();
                    threads.into_iter().map(|thread| thread.join().unwrap()).collect()
                });
                opened.into_iter().filter_map(|result| result.err().map(|err| err.to_string()))
            })
            .collect()
    }
    let failed = [
        ("harness.sqlite", failures(64, 4, |dir| db::open(&dir.join("harness.sqlite")))),
        ("plugin_store.sqlite", failures(64, 4, |dir| PluginStore::open(&dir.join("plugin_store.sqlite")))),
        ("kernel", failures(16, 2, start_kernel)),
    ];
    assert!(
        failed.iter().all(|(_, errors)| errors.is_empty()),
        "{:?}",
        failed.map(|(name, errors)| (name, errors.len(), errors.first().cloned()))
    );
}

#[test]
fn opening_a_database_gives_up_when_the_directory_stays_locked() {
    let data = tempfile::tempdir().unwrap();
    let holder = fs::File::open(data.path()).unwrap();
    holder.lock().unwrap();
    let (send, results) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let (harness, plugins) = (send.clone(), send);
        let dir = data.path();
        scope.spawn(move || harness.send(db::open(&dir.join("harness.sqlite")).err()));
        scope.spawn(move || plugins.send(PluginStore::open(&dir.join("plugin_store.sqlite")).err()));
        // The holder keeps the lock until both answers are in. The limit only ends a test whose
        // open waits forever.
        let answers = [(); 2].map(|()| results.recv_timeout(Duration::from_secs(30)));
        holder.unlock().unwrap();
        for answer in answers {
            let err = answer.expect("the open waits forever").expect("the open ignored the lock");
            assert!(
                matches!(&err, KernelError::Db(db) if db.sqlite_error_code() == Some(rusqlite::ErrorCode::DatabaseBusy)),
                "{err:?}"
            );
            assert!(err.to_string().contains("holds the lock on"), "{err}");
        }
    });
    db::open(&data.path().join("harness.sqlite")).unwrap();
    PluginStore::open(&data.path().join("plugin_store.sqlite")).unwrap();
}

#[test]
fn a_file_that_is_not_a_database_fails_to_open() {
    let data = tempfile::tempdir().unwrap();
    let path = data.path().join("broken.sqlite");
    fs::write(&path, "not a database\n".repeat(64)).unwrap();
    for err in [db::open(&path).err(), PluginStore::open(&path).err()] {
        let err = err.unwrap().to_string();
        assert!(err.contains("not a database"), "{err}");
    }
}

#[test]
fn data_directory_refuses_an_older_write_lock_protocol_in_both_directions() {
    let data = tempfile::tempdir().unwrap();
    let path = data.path().join("harness.sqlite");
    {
        // A database written by the older build: no protocol column on any table.
        let conn = db::open(&path).unwrap();
        let old = db::SCHEMA.replace(",\n    lock_protocol   INTEGER NOT NULL DEFAULT 1", "");
        assert!(!old.contains("lock_protocol"));
        conn.execute_batch(&old).unwrap();
        conn.execute_batch(
            "INSERT INTO session (id, uid, workspace_root, created_ms) VALUES (1, 'old', '/workspace', 1);
             INSERT INTO run (id, session_id, branch_id, owner, epoch, status, updated_ms)
                VALUES (1, 1, 'main', 'prior', 1, 'done', 1);",
        )
        .unwrap();
    }
    let start = || {
        SessionKernel::start(KernelConfig {
            data_dir: data.path().to_owned(),
            model: Arc::new(Script),
            registry: Arc::new(Registry::new(builtin::core_contributions(
                PermissionMode::FullAccess,
            ))),
            streams: None,
            log_poll: None,
        })
    };

    // A live process of the older build holds an unmarked lock file.
    let locks = data.path().join("locks");
    fs::create_dir_all(&locks).unwrap();
    let legacy = fs::File::create(locks.join("proc-legacy.lock")).unwrap();
    legacy.lock().unwrap();
    match start() {
        Ok(_) => panic!("a live older build must block the start"),
        Err(err) => assert!(err.to_string().contains("older build"), "{err}"),
    }
    drop(legacy);

    // Two current kernels start together on the same directory.
    let (a, b) = std::thread::scope(|scope| {
        let a = scope.spawn(start);
        let b = scope.spawn(start);
        (a.join().unwrap().unwrap(), b.join().unwrap().unwrap())
    });
    assert_ne!(a.owner(), b.owner());
    for kernel in [&a, &b] {
        let lock = locks.join(format!("proc-{}.lock", kernel.owner()));
        assert_eq!(fs::read(&lock).unwrap(), format!("v{}\n", db::WRITE_LOCK_PROTOCOL).into_bytes());
        let file = fs::OpenOptions::new().write(true).open(&lock).unwrap();
        assert!(matches!(file.try_lock(), Err(fs::TryLockError::WouldBlock)));
    }

    // Rows from before the upgrade stay readable and updatable. New rows from the older build fail.
    let conn = db::open(&path).unwrap();
    let protocol: i64 = conn
        .query_row("SELECT lock_protocol FROM run WHERE id = 1", [], |row| {
            row.get(0)
        })
        .unwrap();
    assert_eq!(protocol, 1);
    conn.execute("UPDATE run SET status = 'aborted' WHERE id = 1", [])
        .unwrap();
    for sql in [
        "INSERT INTO run (session_id, branch_id, owner, epoch, status, updated_ms)
         VALUES (1, 'side', 'legacy', 1, 'done', 1)",
        "INSERT INTO exec (call_node_id, run_id, class, state) VALUES (1, 1, 'read', 'done')",
        "INSERT INTO file_rollback_file (node_id, file_path, owner, workspace_root, state, initial_outcome, updated_ms, restore_json)
         VALUES (1, 'file', 'legacy', '/workspace', 'intent', 'pending', 1, '\"Missing\"')",
    ] {
        let err = conn.execute(sql, []).unwrap_err();
        assert!(err.to_string().contains(&format!("write lock protocol v{}", db::WRITE_LOCK_PROTOCOL)), "{sql}: {err}");
    }
    conn.execute(
        "INSERT INTO run (session_id, branch_id, owner, epoch, status, updated_ms, lock_protocol)
         VALUES (1, 'side', ?1, 1, 'done', 1, ?2)",
        params![a.owner(), db::WRITE_LOCK_PROTOCOL],
    )
    .unwrap();
}

#[test]
fn schema_refuses_an_older_build_that_starts_after_the_instance_lock() {
    let data = tempfile::tempdir().unwrap();
    let locks = data.path().join("locks");
    let lock = ProcLock::acquire(&locks, "current").unwrap();
    // The older build never takes the handoff lock, so it can start after `acquire` returns.
    let legacy = fs::File::create(locks.join("proc-legacy.lock")).unwrap();
    legacy.lock().unwrap();
    let mut conn = db::open(&data.path().join("harness.sqlite")).unwrap();
    let err = db::ensure_schema(&mut conn, &lock).unwrap_err();
    assert!(err.to_string().contains("older build"), "{err}");
    let count = |kind: &str| -> i64 {
        conn.query_row(
            "SELECT count(*) FROM sqlite_schema WHERE type = ?1",
            [kind],
            |row| row.get(0),
        )
        .unwrap()
    };
    assert_eq!(
        (count("table"), count("trigger")),
        (0, 0),
        "the schema transaction rolled back"
    );
    drop(legacy);
    db::ensure_schema(&mut conn, &lock).unwrap();
    let installed: i64 = conn
        .query_row(
            "SELECT count(*) FROM sqlite_schema WHERE type = 'trigger' AND name LIKE '%lock_protocol'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(installed, 3);

    // A start that fails after taking its instance lock deletes the lock file again.
    let broken = tempfile::tempdir().unwrap();
    fs::write(broken.path().join("harness.sqlite"), vec![b'x'; 4096]).unwrap();
    let started = SessionKernel::start(KernelConfig {
        data_dir: broken.path().to_owned(),
        model: Arc::new(Script),
        registry: Arc::new(Registry::new(Vec::new())),
        streams: None,
        log_poll: None,
    });
    assert!(started.is_err());
    let held: Vec<_> = fs::read_dir(broken.path().join("locks"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.starts_with("proc-"))
        .collect();
    assert!(held.is_empty(), "{held:?}");
}

#[test]
fn migrates_old_node_table_without_cascading_dependents() {
    let dir = tempfile::tempdir().unwrap();
    let mut conn = db::open(&dir.path().join("harness.sqlite")).unwrap();
    let old = db::SCHEMA.replace(", 'file_rollback'", "");
    let (first, rest) = old
        .split_once("CREATE TABLE IF NOT EXISTS fs_write_file")
        .unwrap();
    let (_, tail) = rest
        .split_once("CREATE TABLE IF NOT EXISTS plugin_state_patch")
        .unwrap();
    conn.execute_batch(&format!(
        "{first}CREATE TABLE IF NOT EXISTS plugin_state_patch{tail}"
    ))
    .unwrap();
    conn.execute_batch(
        "ALTER TABLE node_blob DROP COLUMN audience;
         INSERT INTO session (id, uid, workspace_root, created_ms) VALUES (1, 'old', '/workspace', 1);
         INSERT INTO generation (id, session_id, registry_rev, provider, protocol, model) VALUES (1, 1, 0, 'p', 'p', 'm');
         INSERT INTO node (id, session_id, gen_id, kind, call_id, body, meta_json, created_ms)
            VALUES (4, 1, 1, 'tool_call', 'call', 'args', '{}', 2);
         INSERT INTO node (id, session_id, parent_id, gen_id, kind, call_node_id, call_id, body, created_ms)
            VALUES (7, 1, 4, 1, 'tool_result', 4, 'call', 'result', 3);
         INSERT INTO branch VALUES (1, 'main', 'Main', 7, 2, 3);
         INSERT INTO run (id, session_id, branch_id, owner, epoch, tail_node_id, status, updated_ms)
            VALUES (1, 1, 'main', 'prior', 1, 7, 'done', 3);
         INSERT INTO exec (call_node_id, run_id, class, state, final_args_json) VALUES (4, 1, 'fs_write', 'done', '{}');
         INSERT INTO node_blob VALUES (4, 'attachment:0', X'1234', X'5678', 'text/plain', 1);
         INSERT INTO provider_opaque VALUES (4, 'p', X'00');
         INSERT INTO plugin_state_patch VALUES (4, 'p', 'key', 'true');",
    ).unwrap();
    let lock = ProcLock::acquire(&dir.path().join("locks"), "schema").unwrap();
    db::ensure_schema(&mut conn, &lock).unwrap();
    db::ensure_schema(&mut conn, &lock).unwrap();
    let result: (i64, i64, i64, i64, i64) = conn
        .query_row(
            "SELECT (SELECT head_node_id FROM branch), (SELECT call_node_id FROM exec),
                (SELECT node_id FROM node_blob), (SELECT node_id FROM provider_opaque),
                (SELECT node_id FROM plugin_state_patch)",
            [],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                ))
            },
        )
        .unwrap();
    assert_eq!(result, (7, 4, 4, 4, 4));
    let audience: String = conn.query_row("SELECT audience FROM node_blob", [], |row| row.get(0)).unwrap();
    assert_eq!(audience, "both");
    let violations: i64 = conn
        .query_row("SELECT COUNT(*) FROM pragma_foreign_key_check", [], |row| {
            row.get(0)
        })
        .unwrap();
    assert_eq!(violations, 0);
    let fk: i64 = conn
        .pragma_query_value(None, "foreign_keys", |row| row.get(0))
        .unwrap();
    assert_eq!(fk, 1);
    conn.execute("INSERT INTO node (session_id, parent_id, kind, created_ms) VALUES (1, 7, 'file_rollback', 4)", []).unwrap();
}

/// The schema and write protocol triggers of the previous protocol, as an older build creates
/// them and runs them again on every start.
fn legacy_schema() -> String {
    let (tables, _) = db::SCHEMA
        .split_once("CREATE TABLE IF NOT EXISTS writer_protocol")
        .unwrap();
    let tables = tables.replace(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_node_session_id",
        "CREATE INDEX IF NOT EXISTS idx_node_session_id",
    );
    let mut triggers = String::new();
    for table in ["run", "exec", "file_rollback_file"] {
        triggers.push_str(&format!(
            "CREATE TRIGGER IF NOT EXISTS {table}_lock_protocol BEFORE INSERT ON {table}
             WHEN NEW.lock_protocol < 2 BEGIN SELECT RAISE(ABORT, 'data directory requires write lock protocol v2'); END;\n"
        ));
    }
    format!("{tables}{triggers}")
}

fn start_kernel(data: &Path) -> Result<SessionKernel, vf_harness::kernel::KernelError> {
    SessionKernel::start(KernelConfig {
        data_dir: data.to_owned(),
        model: Arc::new(Script),
        registry: Arc::new(Registry::new(Vec::new())),
        streams: None,
        log_poll: None,
    })
}

/// Lead session 2 and member session 3 of team 1. The lead started the member from call 11.
const TEAM: &str = "
    INSERT INTO session (id, uid, workspace_root, created_ms) VALUES (2, 'lead', '/workspace', 2), (3, 'member', '/workspace', 2);
    INSERT INTO node (id, session_id, kind, body, created_ms) VALUES (10, 2, 'user', 'brief', 2);
    INSERT INTO node (id, session_id, parent_id, kind, call_id, body, created_ms) VALUES (11, 2, 10, 'tool_call', 'start', '{}', 2);
    INSERT INTO node (id, session_id, kind, body, created_ms) VALUES (12, 3, 'inject', 'brief', 3);
    INSERT INTO branch VALUES (2, 'main', 'main', 11, 1, 2), (3, 'main', 'main', 12, 1, 3);
    INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, 2, 'workspace_write', '{}');
    INSERT INTO member (session_id, team_id) VALUES (2, 1);
    INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (3, 1, 2, 11);
    INSERT INTO node (id, session_id, parent_id, kind, call_id, body, created_ms) VALUES (13, 3, 12, 'tool_call', 'send', '{}', 4);
    INSERT INTO message (id, sender_scope, op, body, target, source_node, created_ms)
        VALUES (1, 'session:3', 'call:13', 'done', 'lead', 13, 4);
    INSERT INTO delivery (message_id, recipient, status) VALUES (1, 2, 'delivered');";

#[test]
fn team_schema_fences_legacy_writers() {
    let data = tempfile::tempdir().unwrap();
    let path = data.path().join("harness.sqlite");
    let legacy = || db::open(&path).unwrap();
    // A database of the previous protocol with a finished run and its tool call.
    legacy()
        .execute_batch(&format!(
            "{}
             INSERT INTO session (id, uid, workspace_root, created_ms) VALUES (1, 'fine', '/workspace', 1);
             INSERT INTO node (id, session_id, kind, body, created_ms) VALUES (1, 1, 'user', 'hello', 1);
             INSERT INTO node (id, session_id, parent_id, kind, call_id, body, created_ms) VALUES (2, 1, 1, 'tool_call', 'call', '{{}}', 1);
             INSERT INTO branch VALUES (1, 'main', 'main', 2, 1, 1);
             INSERT INTO run (id, session_id, branch_id, owner, epoch, tail_node_id, status, updated_ms, lock_protocol)
                VALUES (1, 1, 'main', 'prior', 1, 2, 'done', 1, 2);
             INSERT INTO exec (call_node_id, run_id, class, state, lock_protocol) VALUES (2, 1, 'read', 'done', 2);",
            legacy_schema()
        ))
        .unwrap();

    // A live process of the previous protocol blocks the start, and the start leaves no lock.
    let locks = data.path().join("locks");
    fs::create_dir_all(&locks).unwrap();
    fs::write(locks.join("proc-legacy.lock"), b"v2\n").unwrap();
    let live = fs::File::open(locks.join("proc-legacy.lock")).unwrap();
    live.lock().unwrap();
    let err = start_kernel(data.path()).err().unwrap();
    assert!(err.to_string().contains("older build"), "{err}");
    assert_eq!(
        fs::read_dir(&locks).unwrap().count(),
        2,
        "only the handoff and legacy locks"
    );
    drop(live);

    let kernel = start_kernel(data.path()).unwrap();
    // The previous protocol checks for its own mark, so it refuses to start beside this one.
    let mark = fs::read(locks.join(format!("proc-{}.lock", kernel.owner()))).unwrap();
    assert_eq!(mark, format!("v{}\n", db::WRITE_LOCK_PROTOCOL).into_bytes());
    assert_ne!(mark, b"v2\n");

    let conn = legacy();
    // Old rows keep their values and stay updatable.
    let old: (i64, i64, String, i64) = conn
        .query_row(
            "SELECT (SELECT head_node_id FROM branch WHERE session_id = 1), (SELECT lock_protocol FROM run),
                (SELECT state FROM exec), (SELECT lock_protocol FROM exec)",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .unwrap();
    assert_eq!(old, (2, 2, "done".to_owned(), 2));
    conn.execute("UPDATE run SET status = 'aborted' WHERE id = 1", [])
        .unwrap();
    let unique: bool = conn
        .query_row(
            "SELECT \"unique\" FROM pragma_index_list('node') WHERE name = 'idx_node_session_id'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert!(unique);
    let rebuilt: String = conn
        .query_row(
            "SELECT sql FROM sqlite_schema WHERE name = 'run_lock_protocol'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert!(rebuilt.contains(&format!("< {}", db::WRITE_LOCK_PROTOCOL)), "{rebuilt}");

    // An older build starting alone runs its schema again. That changes nothing.
    let version = |conn: &Connection| -> i64 {
        conn.pragma_query_value(None, "schema_version", |row| row.get(0))
            .unwrap()
    };
    let before = version(&conn);
    conn.execute_batch(&legacy_schema()).unwrap();
    assert_eq!(version(&conn), before);
    // A second current process changes nothing either.
    let second = start_kernel(data.path()).unwrap();
    assert_eq!(version(&conn), before);
    drop(second);

    // The older build keeps every session without a member, but new runs need the current protocol.
    for sql in [
        "INSERT INTO branch VALUES (1, 'side', 'side', 1, 0, 2)",
        "UPDATE branch SET head_node_id = 1, rev = rev + 1 WHERE session_id = 1 AND id = 'main'",
        "INSERT INTO node (session_id, parent_id, kind, body, created_ms) VALUES (1, 1, 'user', 'again', 2)",
    ] {
        conn.execute(sql, [])
            .unwrap_or_else(|err| panic!("{sql}: {err}"));
    }
    let err = conn
        .execute(
            "INSERT INTO run (session_id, branch_id, owner, epoch, status, updated_ms, lock_protocol)
             VALUES (1, 'side', 'legacy', 1, 'done', 2, 2)",
            [],
        )
        .unwrap_err();
    assert!(err.to_string().contains(&format!("write lock protocol v{}", db::WRITE_LOCK_PROTOCOL)), "{err}");

    let mut writer = legacy();
    db::write_tx(&mut writer, |tx| {
        tx.execute_batch(TEAM)?;
        tx.execute(
            "INSERT INTO run (id, session_id, branch_id, owner, epoch, tail_node_id, status, updated_ms, lock_protocol)
             VALUES (2, 3, 'main', ?1, 1, 13, 'running', 4, ?2)",
            params![kernel.owner(), db::WRITE_LOCK_PROTOCOL],
        )?;
        tx.execute(
            "INSERT INTO exec (call_node_id, run_id, class, state, lock_protocol) VALUES (13, 2, 'plugin', 'done', ?1)",
            [db::WRITE_LOCK_PROTOCOL],
        )?;
        Ok(())
    })
    .unwrap();
    let marks: i64 = conn
        .query_row("SELECT count(*) FROM writer_protocol", [], |row| row.get(0))
        .unwrap();
    assert_eq!(
        marks, 0,
        "the write protocol never outlives its transaction"
    );

    // A writer that does not record the write protocol cannot change a member session, even
    // with rows of the current protocol. Every refused write leaves the session as it was.
    let member_run = format!(
        "INSERT INTO run (session_id, branch_id, owner, epoch, status, updated_ms, lock_protocol)
         VALUES (3, 'main', 'legacy', 2, 'done', 5, {})", db::WRITE_LOCK_PROTOCOL,
    );
    for sql in [
        "UPDATE session SET archived = 1 WHERE id = 3",
        "DELETE FROM session WHERE id = 3",
        "INSERT INTO branch VALUES (3, 'side', 'side', 12, 0, 5)",
        "UPDATE branch SET head_node_id = 12, rev = rev + 1 WHERE session_id = 3",
        "INSERT INTO node (session_id, parent_id, kind, body, created_ms) VALUES (3, 13, 'user', 'steer', 5)",
        "UPDATE node SET body = 'edited' WHERE id = 12",
        member_run.as_str(),
        "UPDATE run SET status = 'aborted' WHERE id = 2",
        "UPDATE exec SET state = 'unknown' WHERE call_node_id = 13",
        "INSERT INTO steer_queue (session_id, run_id, op_id, payload_json, status, created_ms)
         VALUES (3, 2, 'steer', '{}', 'queued', 5)",
        "INSERT INTO change_log (session_id, op_id, payload_json) VALUES (3, 'event', '{}')",
        "INSERT INTO op_receipt VALUES (3, 'op', 'fingerprint')",
        "INSERT INTO host_action_pending (session_id, op_id, fingerprint, owner) VALUES (3, 'op', 'fp', 'legacy')",
        "INSERT INTO session_kv VALUES (3, 'plugin', 'key', 'true')",
        "INSERT INTO session_plugin_disabled VALUES (3, 'plugin', 5)",
    ] {
        let err = conn.execute(sql, []).unwrap_err();
        assert!(
            err.to_string()
                .contains(&format!("member sessions require write lock protocol v{}", db::WRITE_LOCK_PROTOCOL)),
            "{sql}: {err}"
        );
    }
    let member: (i64, i64, String, i64) = conn
        .query_row(
            "SELECT (SELECT archived FROM session WHERE id = 3), (SELECT head_node_id FROM branch WHERE session_id = 3),
                (SELECT status FROM run WHERE id = 2), (SELECT count(*) FROM branch WHERE session_id = 3)",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .unwrap();
    assert_eq!(member, (0, 12, "running".to_owned(), 1));

    // The current build writes the same member session through its write transaction.
    db::write_tx(&mut writer, |tx| {
        tx.execute_batch(
            "INSERT INTO node (id, session_id, parent_id, kind, body, created_ms) VALUES (14, 3, 13, 'tool_result', 'sent', 5);
             UPDATE branch SET head_node_id = 14, rev = rev + 1 WHERE session_id = 3;
             UPDATE run SET status = 'done', tail_node_id = 14 WHERE id = 2;
             UPDATE member SET status = 'exited' WHERE session_id = 3;",
        )?;
        Ok(())
    })
    .unwrap();
    let violations: i64 = conn
        .query_row("SELECT count(*) FROM pragma_foreign_key_check", [], |row| {
            row.get(0)
        })
        .unwrap();
    assert_eq!(violations, 0);
}

#[test]
fn team_preset_is_immutable_after_an_upgrade() {
    let data = tempfile::tempdir().unwrap();
    let path = data.path().join("harness.sqlite");
    // A database of a build that did not fix the preset yet, with a team in it.
    let trigger = "CREATE TRIGGER IF NOT EXISTS team_preset";
    let (head, tail) = db::SCHEMA.split_once(trigger).unwrap();
    let (_, tail) = tail.split_once("END;").unwrap();
    let mut conn = db::open(&path).unwrap();
    conn.execute_batch(&format!("{head}{tail}")).unwrap();
    db::write_tx(&mut conn, |tx| Ok(tx.execute_batch(TEAM)?)).unwrap();
    conn.execute("UPDATE team SET preset = 'read_only' WHERE id = 1", [])
        .unwrap();

    let version = |conn: &Connection| -> i64 {
        conn.pragma_query_value(None, "schema_version", |row| row.get(0))
            .unwrap()
    };
    let first = start_kernel(data.path()).unwrap();
    let upgraded = version(&conn);
    let second = start_kernel(data.path()).unwrap();
    assert_eq!(version(&conn), upgraded, "the upgrade runs once");
    drop((first, second));

    // The preset keeps the value it had at the upgrade. The budget and the event order move on.
    for sql in [
        "UPDATE team SET preset = 'full' WHERE id = 1",
        "UPDATE team SET preset = 'read_only', budget = '{}' WHERE id = 1",
    ] {
        let err = db::write_tx(&mut conn, |tx| Ok(tx.execute_batch(sql)?)).unwrap_err();
        assert!(
            err.to_string().contains("team preset is immutable"),
            "{sql}: {err}"
        );
        let err = conn.execute(sql, []).unwrap_err();
        assert!(
            err.to_string().contains("team preset is immutable"),
            "{sql}: {err}"
        );
    }
    db::write_tx(&mut conn, |tx| {
        Ok(tx.execute_batch(
            "UPDATE team SET budget = '{\"tokens\":10}', seq = seq + 1 WHERE id = 1",
        )?)
    })
    .unwrap();
    let team: (String, String, i64) = conn
        .query_row(
            "SELECT preset, budget, seq FROM team WHERE id = 1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .unwrap();
    assert_eq!(
        team,
        ("read_only".to_owned(), "{\"tokens\":10}".to_owned(), 1)
    );
}

#[test]
fn team_rows_bind_nodes_to_their_own_sessions() {
    let data = tempfile::tempdir().unwrap();
    let _kernel = start_kernel(data.path()).unwrap();
    let mut conn = db::open(&data.path().join("harness.sqlite")).unwrap();
    db::write_tx(&mut conn, |tx| Ok(tx.execute_batch(TEAM)?)).unwrap();
    // Each statement runs alone in a write transaction that must fail as a whole.
    for (sql, error) in [
        // The lead of a team is a member of that team.
        (
            "INSERT INTO session (id, uid, workspace_root, created_ms) VALUES (4, 'solo', '/workspace', 6);
             INSERT INTO team (id, lead_session_id, preset, budget) VALUES (2, 4, 'read_only', '{}');",
            "FOREIGN KEY",
        ),
        // Only the lead starts a member, from a call in its own session.
        (
            "INSERT INTO session (id, uid, workspace_root, created_ms) VALUES (4, 'late', '/workspace', 6);
             INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (4, 1, 3, 13);",
            "FOREIGN KEY",
        ),
        (
            "INSERT INTO session (id, uid, workspace_root, created_ms) VALUES (4, 'late', '/workspace', 6);
             INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (4, 1, 2, 12);",
            "FOREIGN KEY",
        ),
        (
            "INSERT INTO session (id, uid, workspace_root, created_ms) VALUES (4, 'late', '/workspace', 6);
             INSERT INTO member (session_id, team_id, started_by) VALUES (4, 1, 2);",
            "CHECK",
        ),
        // A recipient adopts a post only into its own session.
        (
            "UPDATE delivery SET status = 'picked_up', adopted_node = 12 WHERE recipient = 2",
            "FOREIGN KEY",
        ),
        (
            "UPDATE delivery SET status = 'picked_up' WHERE recipient = 2",
            "CHECK",
        ),
        (
            "UPDATE delivery SET status = 'refused' WHERE recipient = 2",
            "CHECK",
        ),
        // A retry of the same post never writes a second one.
        (
            "INSERT INTO message (sender_scope, op, body, target, created_ms) VALUES ('session:3', 'call:13', 'again', 'lead', 6)",
            "UNIQUE",
        ),
        // A member keeps its identity and its row, and a post stays as it was sent.
        ("UPDATE member SET team_id = 2 WHERE session_id = 3", "member identity is immutable"),
        ("UPDATE member SET source_node = 10 WHERE session_id = 3", "member identity is immutable"),
        ("DELETE FROM member WHERE session_id = 3", "member rows are never deleted"),
        ("UPDATE team SET lead_session_id = 3 WHERE id = 1", "team lead is immutable"),
        ("UPDATE message SET body = 'edited' WHERE id = 1", "a committed post is immutable"),
        ("DELETE FROM delivery; DELETE FROM message", "a committed post is never deleted"),
        ("DELETE FROM session WHERE id = 3", "FOREIGN KEY"),
    ] {
        let err = db::write_tx(&mut conn, |tx| Ok(tx.execute_batch(sql)?)).unwrap_err();
        assert!(err.to_string().contains(error), "{sql}: {err}");
    }
    // The member lifecycle and the delivery state move forward.
    db::write_tx(&mut conn, |tx| {
        Ok(tx.execute_batch(
            "INSERT INTO node (id, session_id, parent_id, kind, body, created_ms) VALUES (14, 2, 11, 'inject', 'done', 6);
             UPDATE delivery SET status = 'picked_up', adopted_node = 14 WHERE recipient = 2;
             UPDATE member SET status = 'exited', wait_for = NULL WHERE session_id = 3;
             UPDATE team SET seq = seq + 1, receive_external = 0 WHERE id = 1;",
        )?)
    })
    .unwrap();
    let state: (String, i64, String, i64) = conn
        .query_row(
            "SELECT (SELECT status FROM delivery), (SELECT adopted_node FROM delivery),
                (SELECT status FROM member WHERE session_id = 3), (SELECT seq FROM team)",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .unwrap();
    assert_eq!(state, ("picked_up".to_owned(), 14, "exited".to_owned(), 1));
}

#[tokio::test]
async fn builtin_file_images_support_diff_apply_undo_and_garbage_collection() {
    let mut f = Fixture::new().await;
    let alias = f.data.path().join("workspace-link");
    symlink(&f.root, &alias).unwrap();
    f.addr = f
        .kernel
        .open(alias.clone(), HostInjection::default())
        .await
        .unwrap();
    let stored: String = f
        .conn()
        .query_row(
            "SELECT workspace_root FROM session WHERE uid = ?1",
            [&f.addr.session],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(stored, f.root.to_str().unwrap());
    fs::write(f.root.join("old.txt"), "original\n").unwrap();
    turn(&f, "write-old", "write old.txt").await;
    turn(&f, "edit-old", "edit old.txt").await;
    turn(&f, "write-new", "write new.txt").await;
    let plan = f.preflight();
    assert_eq!(plan.files.len(), 2);
    let old = &plan.files[1];
    assert_eq!(old.path, "old.txt");
    assert_eq!(old.call_node_ids.len(), 2);
    assert_eq!(old.status, FileRollbackStatus::Clean);
    assert_eq!(plan.files[0].change, FileRollbackChange::Added);
    assert_eq!(old.before.as_ref().unwrap().lines, Some(1));
    let diff = f
        .kernel
        .rollback_diff(
            &f.addr,
            FileRollbackDiffRequest {
                plan: plan.plan_id.clone(),
                path: old.path.clone(),
                from: FileRollbackVersion::Current,
                to: FileRollbackVersion::Before,
            },
        )
        .unwrap();
    assert_eq!(
        diff,
        FileRollbackDiff::Lines {
            lines: vec![
                FileRollbackDiffLine::Del {
                    old_ln: 1,
                    text: "edited".into()
                },
                FileRollbackDiffLine::Add {
                    new_ln: 1,
                    text: "original".into()
                },
            ]
        }
    );
    let command = apply(&f.addr, &plan, "restore", &["old.txt", "new.txt"]);
    let first = f.kernel.dispatch(command.clone()).await.unwrap();
    let result: FileRollbackResult = serde_json::from_value(first.result.clone().unwrap()).unwrap();
    assert_eq!(
        f.kernel.dispatch(command).await.unwrap().result,
        first.result
    );
    f.settled(&first).await;
    assert_eq!(
        fs::read_to_string(f.root.join("old.txt")).unwrap(),
        "original\n"
    );
    assert!(!f.root.join("new.txt").exists());
    let rows = f.kernel.snapshot(&f.addr).unwrap().file_rollback_files;
    assert_eq!(
        rows.iter().map(|row| row.outcome).collect::<Vec<_>>(),
        vec![
            Some(FileRollbackOutcome::Deleted),
            Some(FileRollbackOutcome::Restored),
        ]
    );
    let unreachable = f.kernel.blobs().put(b"unreferenced", "text/plain").unwrap();
    f.conn()
        .execute("UPDATE upload_pin SET expires_ms = 0", [])
        .unwrap();
    let report = f.kernel.blobs().collect_garbage().unwrap();
    assert!(report.deleted_recipes > 0);
    assert!(f.kernel.blobs().get(&unreachable).unwrap().is_none());
    for hash in [
        old.before.as_ref().unwrap().hash.as_str(),
        old.after.as_ref().unwrap().hash.as_str(),
        rows[0].saved_blob_hash.as_deref().unwrap(),
    ] {
        assert!(f.kernel.blobs().get(hash).unwrap().is_some());
    }
    let undo = f
        .kernel
        .rollback_undo_preflight(
            &f.addr,
            FileRollbackUndoPreflight {
                record: result.record_node_id,
            },
        )
        .unwrap();
    assert!(
        undo.files
            .iter()
            .all(|file| file.status == FileRollbackStatus::Clean)
    );
    let ack = f
        .kernel
        .dispatch(apply(&f.addr, &undo, "undo", &["old.txt", "new.txt"]))
        .await
        .unwrap();
    f.settled(&ack).await;
    assert_eq!(
        fs::read_to_string(f.root.join("old.txt")).unwrap(),
        "edited\n"
    );
    assert_eq!(
        fs::read_to_string(f.root.join("new.txt")).unwrap(),
        "agent\n"
    );
}

#[tokio::test]
async fn rollback_rebuilds_missing_parents_and_marks_removed_added_files_stale() {
    let f = Fixture::new().await;
    let deleted = "source/nested/deleted.txt";
    let added = "output/nested/added.txt";
    let existing = "private.txt";
    fs::create_dir_all(f.root.join("output/nested")).unwrap();
    fs::write(f.root.join(added), "agent").unwrap();
    fs::write(f.root.join(existing), "agent").unwrap();
    fs::set_permissions(f.root.join(existing), fs::Permissions::from_mode(0o600)).unwrap();
    f.seed_call(&[
        (deleted, Some("original"), None),
        (added, None, Some("agent")),
        (existing, Some("private"), Some("agent")),
    ]);
    assert!(!f.root.join("source").exists());
    let plan = f.preflight();
    assert_eq!(plan.files.len(), 3);
    assert!(
        plan.files
            .iter()
            .all(|file| file.status == FileRollbackStatus::Clean)
    );
    fs::remove_dir_all(f.root.join("output")).unwrap();
    let ack = f
        .kernel
        .dispatch(apply(
            &f.addr,
            &plan,
            "restore",
            &[deleted, added, existing],
        ))
        .await
        .unwrap();
    f.settled(&ack).await;
    assert_eq!(
        fs::read_to_string(f.root.join(deleted)).unwrap(),
        "original"
    );
    assert_eq!(
        fs::metadata(f.root.join(deleted))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    assert_eq!(
        fs::read_to_string(f.root.join(existing)).unwrap(),
        "private"
    );
    assert_eq!(
        fs::metadata(f.root.join(existing))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    assert!(!f.root.join("output").exists());
    let rows = f.kernel.snapshot(&f.addr).unwrap().file_rollback_files;
    for (path, outcome) in [
        (deleted, FileRollbackOutcome::Recreated),
        (added, FileRollbackOutcome::Stale),
        (existing, FileRollbackOutcome::Restored),
    ] {
        let row = rows.iter().find(|row| row.path == path).unwrap();
        assert_eq!(row.outcome, Some(outcome));
        assert!(row.error.is_none());
    }
}

#[tokio::test]
async fn rollback_and_undo_recreate_deleted_files_with_recorded_modes() {
    let f = Fixture::new().await;
    let files = [("secret", 0o600u32), ("executable", 0o755)];
    let paths = files.map(|(path, _)| path);
    let call = f.seed_call(&[
        ("secret", Some("secret"), None),
        ("executable", Some("script"), None),
    ]);
    let conn = f.conn();
    for (path, mode) in files {
        conn.execute(
            "UPDATE fs_write_file SET before_json = json_set(before_json, '$.Present.mode', ?3)
             WHERE call_node_id = ?1 AND file_path = ?2",
            params![call, path, mode],
        )
        .unwrap();
    }
    let restore = f
        .kernel
        .dispatch(apply(&f.addr, &f.preflight(), "restore-mode", &paths))
        .await
        .unwrap();
    f.settled(&restore).await;
    let mode_at = |path| {
        fs::metadata(f.root.join(path))
            .unwrap()
            .permissions()
            .mode()
            & 0o777
    };
    for (path, mode) in files {
        assert_eq!(mode_at(path), mode);
    }

    let undo = |ack: &Ack| {
        f.kernel
            .rollback_undo_preflight(
                &f.addr,
                FileRollbackUndoPreflight {
                    record: ack.node.unwrap(),
                },
            )
            .unwrap()
    };
    let remove = f
        .kernel
        .dispatch(apply(&f.addr, &undo(&restore), "undo-restore", &paths))
        .await
        .unwrap();
    f.settled(&remove).await;
    assert!(paths.iter().all(|path| !f.root.join(path).exists()));
    let restore_again = f
        .kernel
        .dispatch(apply(&f.addr, &undo(&remove), "undo-remove", &paths))
        .await
        .unwrap();
    f.settled(&restore_again).await;
    for (path, mode) in files {
        assert_eq!(mode_at(path), mode);
    }
}

#[tokio::test]
async fn a_second_rollback_accounts_for_the_first_settled_restore() {
    let f = Fixture::new().await;
    fs::write(f.root.join("file"), "first").unwrap();
    let call = f.seed_call(&[("file", Some("original"), Some("first"))]);
    let first = f.preflight();
    let ack = f
        .kernel
        .dispatch(apply(&f.addr, &first, "first", &["file"]))
        .await
        .unwrap();
    f.settled(&ack).await;
    assert_eq!(fs::read_to_string(f.root.join("file")).unwrap(), "original");

    let record = ack.node.unwrap();
    let record_only = f
        .kernel
        .rollback_preflight(
            &f.addr,
            FileRollbackPreflight {
                anchor: Some(call),
                tip: record,
            },
        )
        .unwrap();
    assert_eq!(
        record_only.blocked,
        Some(FileRollbackBlocked::NoTrackedFiles)
    );
    assert!(record_only.files.is_empty());

    fs::write(f.root.join("file"), "second").unwrap();
    let next_call = f.seed_call(&[("file", Some("original"), Some("second"))]);
    let second = f.preflight();
    assert_eq!(second.files[0].status, FileRollbackStatus::Clean);
    assert_eq!(second.files[0].call_node_ids, [call, next_call]);
    let ack = f
        .kernel
        .dispatch(apply(&f.addr, &second, "second", &["file"]))
        .await
        .unwrap();
    f.settled(&ack).await;
    assert_eq!(fs::read_to_string(f.root.join("file")).unwrap(), "original");
}

#[tokio::test]
async fn a_failed_edit_without_a_file_change_is_not_reported_as_untracked() {
    let f = Fixture::new().await;
    fs::write(f.root.join("file"), "original").unwrap();
    turn(&f, "edit", "edit file").await;
    assert_eq!(fs::read_to_string(f.root.join("file")).unwrap(), "original");
    let snapshot = f.kernel.snapshot(&f.addr).unwrap();
    assert!(snapshot.nodes.iter().any(|node| {
        node.kind == NodeKind::ToolResult
            && node
                .meta
                .as_ref()
                .is_some_and(|meta| meta["is_error"].as_bool() == Some(true))
    }));
    let plan = f.preflight();
    assert_eq!(plan.blocked, Some(FileRollbackBlocked::NoTrackedFiles));
    assert!(plan.untracked.is_empty());
}

#[tokio::test]
async fn snapshot_lists_protocol_branches_with_main_first() {
    let f = Fixture::new().await;
    let at = f.seed_call(&[]);
    let fork = f
        .kernel
        .dispatch(KernelCommand::Fork {
            addr: f.addr.clone(),
            op: OpId("fork".into()),
            at,
            name: "Review".to_owned(),
        })
        .await
        .unwrap();
    let branches: Vec<vf_harness_proto::tree::Branch> =
        f.kernel.snapshot(&f.addr).unwrap().branches;
    assert_eq!(
        branches
            .iter()
            .map(|branch| branch.id.as_str())
            .collect::<Vec<_>>(),
        ["main", fork.branch.as_deref().unwrap()]
    );
    assert!(
        branches
            .iter()
            .all(|branch| branch.session_uid == f.addr.session && branch.head_node_id == Some(at))
    );
    assert_eq!(branches[1].name, "Review");
}

#[tokio::test]
async fn classifies_conflicts_and_protects_locked_or_stale_files() {
    let f = Fixture::new().await;
    f.seed_call(&[
        ("after", Some("old"), Some("agent")),
        ("between", Some("old"), Some("agent")),
        ("recreated", Some("old"), None),
        ("removed", Some("old"), Some("agent")),
        ("matching", Some("old"), Some("agent")),
        ("stale", Some("old"), Some("agent")),
    ]);
    let second_call = f.seed_call(&[
        ("between", Some("outside"), Some("latest")),
        ("uncaptured", Some("old"), Some("agent")),
    ]);
    f.conn()
        .execute(
            "UPDATE fs_write_file SET before_blob_hash = NULL, before_json = '\"Unavailable\"'
         WHERE call_node_id = ?1 AND file_path = 'uncaptured'",
            [second_call],
        )
        .unwrap();
    for (path, content) in [
        ("after", "outside"),
        ("between", "latest"),
        ("recreated", "new again"),
        ("matching", "old"),
        ("stale", "agent"),
        ("uncaptured", "agent"),
    ] {
        fs::write(f.root.join(path), content).unwrap();
    }
    let plan = f.preflight();
    for (path, conflict) in [
        ("after", FileRollbackConflict::EditedAfter),
        ("between", FileRollbackConflict::EditedBetween),
        ("recreated", FileRollbackConflict::Recreated),
        ("removed", FileRollbackConflict::Removed),
    ] {
        let file = plan.files.iter().find(|file| file.path == path).unwrap();
        assert_eq!(file.status, FileRollbackStatus::Conflict, "{path}");
        assert_eq!(file.conflict, Some(conflict), "{path}");
        assert_eq!(file.default_choice, Some(FileRollbackChoice::KeepCurrent));
    }
    for (path, status) in [
        ("matching", FileRollbackStatus::AlreadyRestored),
        ("uncaptured", FileRollbackStatus::NoSavedCopy),
    ] {
        let plan = f.preflight();
        assert_eq!(
            plan.files
                .iter()
                .find(|file| file.path == path)
                .unwrap()
                .status,
            status
        );
        assert_eq!(
            f.kernel
                .dispatch(apply(&f.addr, &plan, path, &[path]))
                .await
                .unwrap_err()
                .code(),
            "plan_mismatch"
        );
    }
    let plan = f.preflight();
    fs::write(f.root.join("stale"), "changed during review").unwrap();
    let ack = f
        .kernel
        .dispatch(apply(
            &f.addr,
            &plan,
            "partial",
            &["after", "stale", "recreated", "removed"],
        ))
        .await
        .unwrap();
    f.settled(&ack).await;
    assert_eq!(fs::read_to_string(f.root.join("after")).unwrap(), "old");
    assert_eq!(fs::read_to_string(f.root.join("recreated")).unwrap(), "old");
    assert_eq!(fs::read_to_string(f.root.join("removed")).unwrap(), "old");
    assert_eq!(
        fs::read_to_string(f.root.join("stale")).unwrap(),
        "changed during review"
    );
    let rows = f.kernel.snapshot(&f.addr).unwrap().file_rollback_files;
    assert_eq!(
        rows.iter().find(|row| row.path == "stale").unwrap().outcome,
        Some(FileRollbackOutcome::Stale)
    );
    assert_eq!(
        f.kernel
            .dispatch(apply(&f.addr, &plan, "repeat", &["after"]))
            .await
            .unwrap_err()
            .code(),
        "plan_expired"
    );
}

#[tokio::test]
async fn rollback_rejects_directory_and_target_symlinks() {
    let f = Fixture::new().await;
    let other = tempfile::tempdir().unwrap();
    fs::write(other.path().join("file"), "outside").unwrap();
    fs::create_dir(f.root.join("dir")).unwrap();
    fs::write(f.root.join("dir/file"), "agent").unwrap();
    fs::write(f.root.join("target"), "agent").unwrap();
    f.seed_call(&[
        ("dir/file", Some("old"), Some("agent")),
        ("target", Some("old"), Some("agent")),
    ]);
    let plan = f.preflight();
    fs::rename(f.root.join("dir"), f.root.join("original")).unwrap();
    symlink(other.path(), f.root.join("dir")).unwrap();
    fs::remove_file(f.root.join("target")).unwrap();
    symlink(other.path().join("file"), f.root.join("target")).unwrap();
    let ack = f
        .kernel
        .dispatch(apply(&f.addr, &plan, "restore", &["dir/file", "target"]))
        .await
        .unwrap();
    f.settled(&ack).await;
    let rows = f.kernel.snapshot(&f.addr).unwrap().file_rollback_files;
    assert_eq!(rows.len(), 2);
    for row in rows {
        assert_eq!(
            row.outcome,
            Some(FileRollbackOutcome::Failed),
            "{}",
            row.path
        );
        assert_eq!(row.error.as_deref(), Some("symlink"), "{}", row.path);
    }
    assert_eq!(
        fs::read_to_string(other.path().join("file")).unwrap(),
        "outside"
    );
    assert_eq!(
        fs::read_to_string(f.root.join("original/file")).unwrap(),
        "agent"
    );
}

#[tokio::test]
async fn a_rollback_on_a_linked_target_fails_only_that_call() {
    let f = Fixture::new().await;
    fs::write(f.root.join("file"), "kept").unwrap();
    let sibling = f.data.path().canonicalize().unwrap().join("sibling");
    fs::create_dir(&sibling).unwrap();
    fs::hard_link(f.root.join("file"), sibling.join("alias")).unwrap();
    let conn = f.conn();
    conn.execute(
        "INSERT INTO node (session_id, kind, created_ms) VALUES (?1, 'file_rollback', 1)",
        [f.session_id(&f.addr)],
    )
    .unwrap();
    let record = conn.last_insert_rowid();
    let _live = ProcLock::acquire(&f.data.path().join("locks"), "live-fixture").unwrap();
    conn.execute(
        "INSERT INTO file_rollback_file (node_id, file_path, owner, workspace_root, state, initial_outcome, updated_ms, restore_json, lock_protocol)
         VALUES (?1, 'alias', 'live-fixture', ?2, 'intent', 'pending', 1, '\"Missing\"', ?3)",
        params![record, sibling.to_str().unwrap(), db::WRITE_LOCK_PROTOCOL],
    )
    .unwrap();

    // The run ends normally: the linked target fails alone and its sibling call writes.
    let (_, _, answer) = turn(&f, "both", "writes file other").await;
    assert_eq!(answer, "answer");
    assert_eq!(fs::read_to_string(f.root.join("file")).unwrap(), "kept");
    assert_eq!(fs::read_to_string(f.root.join("other")).unwrap(), "agent\n");
    let nodes = f.kernel.snapshot(&f.addr).unwrap().nodes;
    let call = nodes
        .iter()
        .find(|node| {
            node.kind == NodeKind::ToolCall
                && node
                    .meta
                    .as_ref()
                    .is_some_and(|meta| meta["args"]["path"] == "file")
        })
        .unwrap()
        .id;
    let result = nodes
        .iter()
        .find(|node| node.kind == NodeKind::ToolResult && node.call_node_id == Some(call))
        .unwrap();
    assert!(
        result.body.contains("file rollback is active"),
        "{}",
        result.body
    );
    assert_eq!(result.meta.as_ref().unwrap()["is_error"], true);
}

#[tokio::test]
async fn workspace_run_and_rollback_intents_exclude_each_other_and_recover_dead_owners() {
    let f = Fixture::new().await;
    fs::write(f.root.join("file"), "agent").unwrap();
    let call = f.seed_call(&[("file", Some("old"), Some("agent"))]);
    let child = f.root.join("child");
    fs::create_dir(&child).unwrap();
    let alias = f.data.path().join("alias");
    symlink(&child, &alias).unwrap();
    let other = f
        .kernel
        .open(alias, HostInjection::default())
        .await
        .unwrap();
    let other_id = f.session_id(&other);
    for state in ["running", "parked"] {
        let plan = f.preflight();
        f.conn()
            .execute(
                "INSERT INTO run (session_id, branch_id, owner, epoch, status, updated_ms, lock_protocol)
             VALUES (?1, 'main', ?2, 1, ?3, 1, ?4)",
                params![other_id, f.kernel.owner(), state, db::WRITE_LOCK_PROTOCOL],
            )
            .unwrap();
        assert_eq!(f.preflight().blocked, Some(FileRollbackBlocked::RunActive));
        assert_eq!(
            f.kernel
                .dispatch(apply(&f.addr, &plan, state, &["file"]))
                .await
                .unwrap_err()
                .code(),
            "run_active"
        );
        f.conn()
            .execute("DELETE FROM run WHERE session_id = ?1", [other_id])
            .unwrap();
    }
    let conn = f.conn();
    let session = f.session_id(&f.addr);
    conn.execute(
        "INSERT INTO node (session_id, parent_id, kind, created_ms) VALUES (?1, ?2, 'file_rollback', 1)",
        params![session, call],
    ).unwrap();
    let record = conn.last_insert_rowid();
    let locks = f.data.path().join("data/locks");
    let live = ProcLock::acquire(&locks, "live-fixture").unwrap();
    let dead = ProcLock::acquire(&locks, "dead-fixture").unwrap();
    drop(dead);
    for owner in ["live-fixture", "dead-fixture"] {
        conn.execute(
            "INSERT INTO file_rollback_file (node_id, file_path, owner, workspace_root, state, initial_outcome, updated_ms, restore_json, lock_protocol)
             VALUES (?1, ?2, ?2, ?3, 'intent', 'pending', 1, '\"Missing\"', ?4)",
            params![record, owner, f.root.to_str().unwrap(), db::WRITE_LOCK_PROTOCOL],
        ).unwrap();
    }
    assert_eq!(
        f.kernel
            .dispatch(prompt(&other, "blocked", "ordinary prompt"))
            .await
            .unwrap_err()
            .code(),
        "rollback_active"
    );
    f.kernel.recover_dead_runs().unwrap();
    let state = |owner: &str| {
        conn.query_row(
            "SELECT state FROM file_rollback_file WHERE owner = ?1",
            [owner],
            |row| row.get::<_, String>(0),
        )
        .unwrap()
    };
    assert_eq!(state("dead-fixture"), "unknown");
    assert_eq!(state("live-fixture"), "intent");
    drop(live);
    f.kernel.recover_dead_runs().unwrap();
    assert_eq!(state("live-fixture"), "unknown");
    f.kernel
        .dispatch(prompt(&other, "blocked", "ordinary prompt"))
        .await
        .unwrap();
}

#[tokio::test]
async fn stage_layout_is_shared_and_recovery_validates_origin_and_nonce() {
    let f = Fixture::new().await;
    use vf_harness_proto::layout::BuiltinStageLayout;
    let conn = f.conn();
    conn.execute(
        "INSERT INTO stage_layout (workspace_root, layout_json, title, updated_ms) VALUES (?1, ?2, ?3, 0)",
        params![f.root.canonicalize().unwrap().to_string_lossy(), r#"{"source":"plugin","template_id":"review","plugin_id":"repo.layouts","content_hash":"old"}"#, "Old layout"],
    ).unwrap();
    assert_eq!(f.kernel.snapshot(&f.addr).unwrap().stage_layout, StageLayoutRef::default());
    assert_eq!(f.kernel.saved_stage_layouts().unwrap()[0].layout, StageLayoutRef::default());
    drop(conn);
    let set = |op: &str, layout| KernelCommand::SetStageLayout {
        addr: f.addr.clone(),
        op: OpId(op.into()),
        layout,
    };
    let alias = f.data.path().join("alias");
    symlink(&f.root, &alias).unwrap();
    let other = f
        .kernel
        .open(alias, HostInjection::default())
        .await
        .unwrap();
    let mut events = f.kernel.subscribe(&other, Cursor::Live).unwrap();
    let saved = StageLayoutRef::Builtin { template_id: BuiltinStageLayout::Focused };
    let first = f
        .kernel
        .dispatch(set("review", saved.clone()))
        .await
        .unwrap();
    assert_eq!(first.result, Some(json!(saved)));
    assert_eq!(
        f.kernel
            .dispatch(set("review", saved.clone()))
            .await
            .unwrap()
            .result,
        first.result
    );
    assert_eq!(f.kernel.snapshot(&other).unwrap().stage_layout, saved);
    let event = tokio::time::timeout(Duration::from_secs(5), events.next())
        .await
        .unwrap()
        .unwrap();
    assert!(
        matches!(event.ev, ServerEvent::DocPatch { scope, key: Some(key), .. } if scope == "stage_layout" && key == "saved")
    );

    let (base, client) = serve(f.kernel.clone()).await;
    let listing = client
        .get(format!("{base}/recovery"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(listing.contains("Focused transcript"));
    assert!(!listing.contains("<script") && !listing.contains(".wasm"));
    let layout_form = listing
        .split_once(r#"action="/recovery/stage-layout/reset""#)
        .unwrap()
        .1;
    let read_form = |field: &str| {
        layout_form
            .split_once(&format!("name=\"{field}\" value=\""))
            .unwrap()
            .1
            .split('"')
            .next()
            .unwrap()
    };
    let fields = format!(
        "row_id={}&nonce={}",
        read_form("row_id"),
        read_form("nonce")
    );
    let reset = || {
        client
            .post(format!("{base}/recovery/stage-layout/reset"))
            .header("content-type", "application/x-www-form-urlencoded")
            .body(fields.clone())
    };
    assert_eq!(
        reset()
            .header("sec-fetch-site", "cross-site")
            .header("origin", &base)
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(
        reset()
            .header("origin", "http://elsewhere.example")
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    let response = reset().header("origin", &base).send().await.unwrap();
    assert_eq!(response.status(), 303);
    assert_eq!(response.headers()["location"], "/recovery");
    assert_eq!(
        reset()
            .header("sec-fetch-site", "same-origin")
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(
        f.kernel.snapshot(&other).unwrap().stage_layout,
        StageLayoutRef::default()
    );
    assert_eq!(
        f.kernel
            .dispatch(set("review", saved))
            .await
            .unwrap()
            .result,
        first.result
    );
}

async fn serve(kernel: SessionKernel) -> (String, reqwest::Client) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, router(kernel)).await.unwrap() });
    (
        base,
        reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap(),
    )
}

async fn response_json<T: serde::de::DeserializeOwned>(response: reqwest::Response) -> T {
    let body = response.error_for_status().unwrap().text().await.unwrap();
    serde_json::from_str(&body).unwrap()
}

#[tokio::test]
async fn rollback_http_queries_do_not_write_and_commands_return_protocol_results() {
    let f = Fixture::new().await;
    fs::write(f.root.join("file"), "agent").unwrap();
    let tip = f.seed_call(&[("file", Some("old"), Some("agent"))]);
    let (base, client) = serve(f.kernel.clone()).await;
    let root = format!(
        "{base}/v1/sessions/{}/branches/main/rollback",
        f.addr.session
    );
    let counts = || {
        f.conn()
            .query_row(
                "SELECT (SELECT COUNT(*) FROM change_log), (SELECT COUNT(*) FROM op_receipt)",
                [],
                |row| Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?)),
            )
            .unwrap()
    };
    let previous = counts();
    let plan: FileRollbackPlan = response_json(
        client
            .get(format!("{root}/preflight?tip={tip}"))
            .send()
            .await
            .unwrap(),
    )
    .await;
    let diff: FileRollbackDiff = response_json(
        client
            .get(format!(
                "{root}/diff?plan={}&path=file&from=current&to=before",
                plan.plan_id
            ))
            .send()
            .await
            .unwrap(),
    )
    .await;
    assert!(matches!(diff, FileRollbackDiff::Lines { lines } if lines.len() == 2));
    assert_eq!(counts(), previous);
    let post = |command: KernelCommand| {
        client
            .post(format!("{base}/v1/commands"))
            .header("content-type", "application/json")
            .body(serde_json::to_string(&command).unwrap())
    };
    let command = apply(&f.addr, &plan, "restore", &["file"]);
    let result: FileRollbackResult =
        response_json(post(command.clone()).send().await.unwrap()).await;
    let retry: FileRollbackResult = response_json(post(command).send().await.unwrap()).await;
    assert_eq!(retry, result);
    f.wait_for_record(result.record_node_id, Cursor::After(0))
        .await;
    let previous = counts();
    let undo: FileRollbackPlan = response_json(
        client
            .get(format!(
                "{root}/undo-preflight?record={}",
                result.record_node_id
            ))
            .send()
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(undo.files[0].status, FileRollbackStatus::Clean);
    assert_eq!(counts(), previous);
    let layout = StageLayoutRef::Builtin {
        template_id: BuiltinStageLayout::Focused,
    };
    let saved: StageLayoutRef = response_json(
        post(KernelCommand::SetStageLayout {
            addr: f.addr.clone(),
            op: OpId("layout".into()),
            layout: layout.clone(),
        })
        .send()
        .await
        .unwrap(),
    )
    .await;
    assert_eq!(layout, saved);
}

#[tokio::test]
async fn fast_turns_never_append_deltas_after_the_committed_text() {
    let f = Fixture::new().await;
    assert!(f.kernel.snapshot(&f.addr).unwrap().usage.is_none());
    for n in 0..32 {
        let (_, reasoning, answer) = turn(&f, &format!("round-{n}"), "ordinary prompt").await;
        assert_eq!(reasoning, "think");
        assert_eq!(answer, "answer");
    }
    let usage = f.kernel.snapshot(&f.addr).unwrap().usage.unwrap();
    assert_eq!(usage.used, 17);
    assert!(usage.size.is_none());
}

#[test]
fn an_older_team_table_gains_the_wake_count() {
    let data = tempfile::tempdir().unwrap();
    drop(start_kernel(data.path()).unwrap());
    let conn = db::open(&data.path().join("harness.sqlite")).unwrap();
    conn.execute_batch("ALTER TABLE team DROP COLUMN wakes")
        .unwrap();
    let wakes = |conn: &Connection| -> i64 {
        conn.query_row(
            "SELECT count(*) FROM pragma_table_info('team') WHERE name = 'wakes'",
            [],
            |row| row.get(0),
        )
        .unwrap()
    };
    assert_eq!(wakes(&conn), 0);
    drop(start_kernel(data.path()).unwrap());
    assert_eq!(wakes(&conn), 1);
    let version = |conn: &Connection| -> i64 {
        conn.pragma_query_value(None, "schema_version", |row| row.get(0))
            .unwrap()
    };
    let before = version(&conn);
    drop(start_kernel(data.path()).unwrap());
    assert_eq!(version(&conn), before);
}
