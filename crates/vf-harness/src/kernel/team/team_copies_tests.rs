use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use rusqlite::params;
use serde_json::json;
use tokio::sync::watch;
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::tree::OpId;

use crate::builtin::{self, guard::PermissionMode};
use crate::ext::BoxFuture;
use crate::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use crate::kernel::sessions::{SessionQuery, SessionUpdate};
use crate::kernel::{Cursor, EventStream, HostInjection, db};

/// Answers a prompt `<name>` with a write of `<name>.txt` and a shell write of `<name>-shell.txt`
/// once `open` turns true, and ends the turn after the results.
struct Script {
    open: watch::Receiver<bool>,
}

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
            let name = text.clone();
            let _ = self.open.clone().wait_for(|open| *open).await;
            let call = |id: &str, tool: &str, args| ToolCallReq {
                call_id: format!("{name}-{id}"),
                name: tool.to_owned(),
                args,
                thought: None,
            };
            Ok(ModelTurn {
                tool_calls: vec![
                    call(
                        "write",
                        "write",
                        json!({ "path": format!("{name}.txt"), "content": "x" }),
                    ),
                    call(
                        "bash",
                        "bash",
                        json!({ "command": format!("printf x > {name}-shell.txt") }),
                    ),
                ],
                ..ModelTurn::default()
            })
        })
    }
}

/// Every file under `root` with its bytes.
fn files(root: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(dir: &Path, prefix: &str, out: &mut BTreeMap<String, Vec<u8>>) {
        for child in std::fs::read_dir(dir).unwrap() {
            let child = child.unwrap();
            let name = format!("{prefix}{}", child.file_name().to_str().unwrap());
            if child.file_type().unwrap().is_dir() {
                walk(&child.path(), &format!("{name}/"), out);
            } else {
                out.insert(name, std::fs::read(child.path()).unwrap());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, "", &mut out);
    out
}

async fn settle(events: &mut EventStream) {
    loop {
        let env = events.next().await.expect("the event stream closed");
        if matches!(env.ev, ServerEvent::RunState { phase, .. } if phase != RunPhase::Running) {
            return;
        }
    }
}

#[tokio::test]
async fn failure_never_writes_shared_root() {
    let dir = tempfile::tempdir().unwrap();
    let shared = dir.path().join("shared");
    std::fs::create_dir_all(shared.join("sub")).unwrap();
    std::fs::write(shared.join("notes.txt"), "one\ntwo\nthree\nfour\n").unwrap();
    std::fs::write(shared.join("sub/keep.txt"), "keep\n").unwrap();
    // Text over the limit: one stays as it is and one changes only in its last byte.
    let large = vec![b'a'; super::copies::TEXT_LIMIT as usize + 1];
    std::fs::write(shared.join("large.txt"), &large).unwrap();
    std::fs::write(shared.join("same.txt"), &large).unwrap();
    let original = files(&shared);
    let (open, gate) = watch::channel(false);
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(Script { open: gate }),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let copies = dir.path().join("data").canonicalize().unwrap().join("team-copies");
    let uid = || uuid::Uuid::now_v7().to_string();

    // A copy that cannot be made leaves nothing behind and gives no root to start in.
    let first = uid();
    let refused = [
        (first.clone(), dir.path().to_owned(), "workspace_overlap"),
        (first.clone(), dir.path().join("missing"), "invalid"),
        ("not-a-session".to_owned(), shared.clone(), "invalid"),
    ];
    for (member, root, code) in refused {
        let err = kernel.prepare_copy(&member, &root).await.unwrap_err();
        assert_eq!(err.code(), code, "{root:?}");
    }
    assert!(!copies.exists());
    std::fs::write(&copies, "not a directory").unwrap();
    assert_eq!(kernel.prepare_copy(&first, &shared).await.unwrap_err().code(), "io");
    std::fs::remove_file(&copies).unwrap();
    assert_eq!(files(&shared), original);

    // Two members each work in their own root. The copy of the second goes away before its
    // tools run, and neither run touches the shared root.
    let (kept, lost) = (uid(), uid());
    let mut runs = Vec::new();
    for member in [&kept, &lost] {
        let root = kernel.prepare_copy(member, &shared).await.unwrap();
        assert_eq!(root, copies.join(member).join("root"));
        assert_eq!(files(&root), original);
        let (addr, _) = kernel
            .open_as(
                uuid::Uuid::now_v7().to_string(),
                root.clone(),
                Some(&shared),
                HostInjection::default(),
                None,
            )
            .await
            .unwrap();
        let events = kernel.subscribe(&addr, Cursor::Live).unwrap();
        kernel
            .dispatch(KernelCommand::Prompt {
                addr: addr.clone(),
                op: OpId("prompt".into()),
                content: vec![ContentPart::Text {
                    text: "member".into(),
                }],
                expected_head: None,
                turn_key: None,
                plan_implement: false,
            })
            .await
            .unwrap();
        runs.push((root, addr, events));
    }
    assert_eq!(
        kernel.prepare_copy(&kept, &shared).await.unwrap_err().code(),
        "conflict"
    );
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    db::write_tx(&mut conn, |tx| {
        for (team, (_, addr, _)) in runs.iter().enumerate() {
            let session = crate::kernel::tree::session(tx, &addr.session)?.id;
            tx.execute(
                "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (?1, ?2, 'workspace_write', '{}')",
                rusqlite::params![team as i64 + 1, session],
            )?;
            tx.execute(
                "INSERT INTO member (session_id, team_id) VALUES (?1, ?2)",
                rusqlite::params![session, team as i64 + 1],
            )?;
        }
        Ok(())
    })
    .unwrap();
    std::fs::remove_dir_all(&runs[1].0).unwrap();
    open.send_replace(true);
    for (_, _, events) in &mut runs {
        settle(events).await;
    }
    let root = &runs[0].0;
    assert_eq!(std::fs::read(root.join("member.txt")).unwrap(), b"x");
    assert_eq!(std::fs::read(root.join("member-shell.txt")).unwrap(), b"x");
    assert_eq!(files(&shared), original);

    // The patch names every change against the base. Someone with write access applies it.
    std::fs::write(root.join("notes.txt"), "one\n2\nthree\nfour").unwrap();
    std::fs::remove_file(root.join("sub/keep.txt")).unwrap();
    let mut changed = large.clone();
    *changed.last_mut().unwrap() = b'b';
    std::fs::write(root.join("large.txt"), &changed).unwrap();
    let patch = String::from_utf8(kernel.export_patch(&kept).unwrap()).unwrap();
    let added = |name: &str| {
        format!(
            "diff --git a/{name} b/{name}\nnew file mode 100644\n--- /dev/null\n+++ b/{name}\n\
             @@ -0,0 +1,1 @@\n+x\n\\ No newline at end of file\n"
        )
    };
    let expected = [
        "diff --git a/large.txt b/large.txt\nBinary files a/large.txt and b/large.txt differ\n"
            .to_owned(),
        added("member-shell.txt"),
        added("member.txt"),
        "diff --git a/notes.txt b/notes.txt\n--- a/notes.txt\n+++ b/notes.txt\n\
         @@ -1,4 +1,4 @@\n one\n-two\n-three\n-four\n+2\n+three\n+four\n\\ No newline at end of file\n"
            .to_owned(),
        "diff --git a/sub/keep.txt b/sub/keep.txt\ndeleted file mode 100644\n\
         --- a/sub/keep.txt\n+++ /dev/null\n@@ -1,1 +0,0 @@\n-keep\n"
            .to_owned(),
    ]
    .concat();
    assert_eq!(patch, expected);
    assert_eq!(files(&copies.join(&kept).join("base")), original);
    assert_eq!(files(&shared), original);
}

fn git(dir: &Path, args: &[&str]) -> String {
    let out = std::process::Command::new("git")
        .current_dir(dir)
        .args(["-c", "user.name=t", "-c", "user.email=t@example.com"])
        .args(args)
        .output()
        .unwrap();
    assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

#[tokio::test]
async fn git_copies_and_session_worktrees_apply_fail_closed_and_clean_up() {
    let dir = tempfile::tempdir().unwrap();
    let shared = dir.path().join("shared");
    std::fs::create_dir_all(&shared).unwrap();
    git(&shared, &["init", "--quiet", "-b", "main"]);
    std::fs::write(shared.join(".gitignore"), "target/\n").unwrap();
    std::fs::write(shared.join("notes.txt"), "one\ntwo\n").unwrap();
    git(&shared, &["add", "-A"]);
    git(&shared, &["commit", "--quiet", "-m", "init"]);
    std::fs::create_dir_all(shared.join("target")).unwrap();
    std::fs::write(shared.join("target/cache"), "built").unwrap();
    let (_open, gate) = watch::channel(false);
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(Script { open: gate }),
        PermissionMode::Ask,
        None,
    )
    .unwrap();

    // A member copy of a repository is a worktree without the build output.
    let lead = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
    let member = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
    let other = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
    let root = kernel.prepare_copy(&member.session, &shared).await.unwrap();
    let other_root = kernel.prepare_copy(&other.session, &shared).await.unwrap();
    assert!(root.join(".git").is_file());
    assert!(!root.join("target").exists());
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    db::write_tx(&mut conn, |tx| {
        let lead = crate::kernel::tree::session(tx, &lead.session)?.id;
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [lead],
        )?;
        tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [lead])?;
        tx.execute("INSERT INTO node (session_id, kind, body, created_ms) VALUES (?1, 'tool_call', '', 0)", [lead])?;
        let call = tx.last_insert_rowid();
        for (addr, root) in [(&member, &root), (&other, &other_root)] {
            let id = crate::kernel::tree::session(tx, &addr.session)?.id;
            tx.execute(
                "UPDATE session SET workspace_root = ?2 WHERE id = ?1",
                params![id, root.to_string_lossy()],
            )?;
            tx.execute(
                "INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, 1, ?2, ?3)",
                params![id, lead, call],
            )?;
        }
        Ok(())
    })
    .unwrap();
    std::fs::write(root.join("notes.txt"), "one\nTWO\n").unwrap();
    std::fs::write(root.join("added.txt"), "hi\n").unwrap();
    let (_, _, changes) = kernel.copy_summary(&member.session, None).unwrap();
    assert_eq!(changes, [("added.txt".to_owned(), "added"), ("notes.txt".to_owned(), "modified")]);
    let view = kernel.session_diff(&member.session).unwrap();
    assert_eq!(view.files.len(), 2);

    std::fs::write(other_root.join("notes.txt"), "one\nconflicting change\n").unwrap();
    let view = kernel.team_snapshot(1).unwrap();
    assert_eq!(view.members.iter().filter(|member| {
        member.patch_state == vf_harness_proto::team::TeamPatchState::Conflict
    }).count(), 2);

    // A dirty touched file refuses the patch and leaves the shared root as it was.
    std::fs::write(shared.join("notes.txt"), "one\ntwo\nmine\n").unwrap();
    let refused = kernel.apply_team_member_patch(1, &member.session, false).await.unwrap();
    assert!(!refused.applied);
    assert_eq!(refused.conflicts, ["notes.txt"]);
    assert_eq!(std::fs::read_to_string(shared.join("notes.txt")).unwrap(), "one\ntwo\nmine\n");
    assert!(!shared.join("added.txt").exists());
    git(&shared, &["checkout", "--", "notes.txt"]);
    let applied = kernel.apply_team_member_patch(1, &member.session, false).await.unwrap();
    assert!(applied.applied, "{applied:?}");
    assert_eq!(std::fs::read_to_string(shared.join("notes.txt")).unwrap(), "one\nTWO\n");
    assert_eq!(
        kernel.apply_team_member_patch(2, &member.session, false).await.unwrap_err().code(),
        "not_found"
    );
    let ledger: String = conn.query_row(
        "SELECT p.applied_sha256 FROM team_member_profile p JOIN session s ON s.id = p.session_id
         WHERE s.uid = ?1", [&member.session], |row| row.get(0),
    ).unwrap();
    assert_eq!(ledger, super::copies::patch_hash(&kernel.export_patch(&member.session).unwrap()));
    let err = kernel.retire_team_member(1, &other.session, true).await.unwrap_err();
    assert_eq!(err.code(), "conflict");
    assert!(err.to_string().contains("notes.txt") && other_root.is_dir());
    let active = kernel.team_snapshot(1).unwrap().members.into_iter().find(|m| m.session == other.session).unwrap();
    assert_eq!(active.status, "active");
    let ack = kernel.retire_team_member(1, &member.session, true).await.unwrap();
    assert_eq!(ack.result.unwrap()["diff_stats"], json!({"files": 2, "added": 2, "removed": 1}));
    assert!(!root.exists());
    assert_eq!(
        kernel.apply_team_member_patch(1, &member.session, false).await.unwrap_err().code(),
        "member_session",
    );
    kernel.retire_team_member(1, &other.session, false).await.unwrap();
    assert!(!other_root.exists());
    git(&shared, &["reset", "--quiet", "--hard"]);
    std::fs::remove_file(shared.join("added.txt")).unwrap();

    // A session opened in a worktree reports it, diffs against its base and leaves when
    // archived clean. A dirty one stays until it is removed.
    let clean = kernel.open_isolated(shared.clone(), HostInjection::default()).await.unwrap();
    let info = kernel.session_worktree(&clean.session).unwrap();
    assert_eq!(info.kind, vf_harness_proto::workspace::IsolationKind::Worktree);
    let clean_root = std::path::PathBuf::from(&info.root);
    assert!(clean_root.join("notes.txt").is_file());
    let source = shared.canonicalize().unwrap();
    let page = kernel.list_sessions(&SessionQuery::default()).unwrap();
    let listed = page
        .sessions
        .iter()
        .find(|row| row.uid == clean.session)
        .unwrap();
    assert_eq!(listed.source_workspace.as_deref(), source.to_str());
    assert_eq!(listed.workspace, info.root);
    let dirty = kernel.open_isolated(shared.clone(), HostInjection::default()).await.unwrap();
    let dirty_root = std::path::PathBuf::from(kernel.session_worktree(&dirty.session).unwrap().root);
    std::fs::write(dirty_root.join("new.txt"), "x\n").unwrap();
    let view = kernel.session_diff(&dirty.session).unwrap();
    assert_eq!(view.files.iter().map(|f| f.path.as_str()).collect::<Vec<_>>(), ["new.txt"]);
    for addr in [&clean, &dirty] {
        let update = serde_json::from_value(json!({ "expected_meta_rev": 0, "archived": true })).unwrap();
        let row = kernel.update_session(&addr.session, update).unwrap();
        if addr == &clean {
            assert_eq!(row.workspace, source.to_str().unwrap());
            assert_eq!(row.isolation, None);
        }
    }
    assert!(!clean_root.exists());
    assert_eq!(kernel.session_worktree(&clean.session).unwrap_err().code(), "not_found");
    assert!(dirty_root.join("new.txt").is_file());
    kernel.remove_session_worktree(&dirty.session).unwrap();
    assert!(!dirty_root.exists());
    let page = kernel
        .list_sessions(&SessionQuery {
            archived: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(page.sessions.len(), 2);
    for row in page.sessions {
        assert_eq!(row.workspace, source.to_str().unwrap());
        assert_eq!(row.source_workspace.as_deref(), source.to_str());
        assert_eq!(row.isolation, None);
    }
    assert_eq!(git(&shared, &["worktree", "list", "--porcelain"]).matches("worktree ").count(), 1);
    assert_eq!(git(&shared, &["status", "--porcelain"]), "");

    kernel
        .update_session(
            &clean.session,
            SessionUpdate {
                expected_meta_rev: 1,
                title: None,
                archived: Some(false),
                force: false,
                cwd: None,
            },
        )
        .unwrap();
    let prompt = |addr| KernelCommand::Prompt {
        addr,
        op: OpId("continue".into()),
        content: vec![ContentPart::Text {
            text: "continue".into(),
        }],
        expected_head: None,
        turn_key: None,
        plan_implement: false,
    };
    let mut events = kernel.subscribe(&clean, Cursor::Live).unwrap();
    assert!(
        kernel
            .dispatch(prompt(clean.clone()))
            .await
            .unwrap()
            .run
            .is_some()
    );
    assert_eq!(kernel.workspace(&clean).unwrap(), source);
    kernel
        .dispatch(KernelCommand::Cancel { addr: clean })
        .await
        .unwrap();
    settle(&mut events).await;

    std::fs::rename(&source, dir.path().join("moved")).unwrap();
    let err = kernel.dispatch(prompt(dirty.clone())).await.unwrap_err();
    assert_eq!(err.code(), "not_found");
    assert_eq!(
        err.to_string(),
        format!("source workspace {} is unavailable", source.display())
    );
    let page = kernel
        .list_sessions(&SessionQuery {
            archived: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(page.sessions[0].uid, dirty.session);
    assert_eq!(page.sessions[0].meta_rev, 1);
}

#[tokio::test]
async fn plain_copy_with_a_binary_change_never_applies_part_of_its_patch() {
    let dir = tempfile::tempdir().unwrap();
    let shared = dir.path().join("shared");
    std::fs::create_dir_all(&shared).unwrap();
    std::fs::write(shared.join("notes.txt"), "one\ntwo\n").unwrap();
    std::fs::write(shared.join("pic.bin"), [0u8, 1, 2]).unwrap();
    let (_open, gate) = watch::channel(false);
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(Script { open: gate }),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let lead = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
    let member = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
    let root = kernel.prepare_copy(&member.session, &shared).await.unwrap();
    assert!(root.ends_with("root") && root.parent().unwrap().join("base").is_dir());
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    db::write_tx(&mut conn, |tx| {
        let lead = crate::kernel::tree::session(tx, &lead.session)?.id;
        let member = crate::kernel::tree::session(tx, &member.session)?.id;
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [lead],
        )?;
        for session in [lead, member] {
            tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [session])?;
        }
        Ok(())
    })
    .unwrap();
    std::fs::write(root.join("notes.txt"), "one\n2\n").unwrap();
    std::fs::write(root.join("pic.bin"), [0u8, 9, 9]).unwrap();
    let original = files(&shared);
    for dry_run in [true, false] {
        let result = kernel.apply_team_member_patch(1, &member.session, dry_run).await.unwrap();
        assert!(!result.applied, "{result:?}");
        assert_eq!(result.conflicts, ["pic.bin"]);
        assert_eq!(files(&shared), original);
    }
    // Without the binary change the text applies.
    std::fs::write(root.join("pic.bin"), [0u8, 1, 2]).unwrap();
    let result = kernel.apply_team_member_patch(1, &member.session, false).await.unwrap();
    assert!(result.applied, "{result:?}");
    assert_eq!(std::fs::read_to_string(shared.join("notes.txt")).unwrap(), "one\n2\n");
}

#[tokio::test]
async fn retire_apply_first_fails_when_plain_copy_base_is_missing() {
    let dir = tempfile::tempdir().unwrap();
    let shared = dir.path().join("shared");
    std::fs::create_dir_all(&shared).unwrap();
    std::fs::write(shared.join("notes.txt"), "one\n").unwrap();
    let (_open, gate) = watch::channel(false);
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(Script { open: gate }),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let lead = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
    let member = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
    let root = kernel.prepare_copy(&member.session, &shared).await.unwrap();
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    db::write_tx(&mut conn, |tx| {
        let lead_id = crate::kernel::tree::session(tx, &lead.session)?.id;
        let member_id = crate::kernel::tree::session(tx, &member.session)?.id;
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [lead_id],
        )?;
        tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [lead_id])?;
        tx.execute("INSERT INTO node (session_id, kind, body, created_ms) VALUES (?1, 'tool_call', '', 0)", [lead_id])?;
        let call = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, 1, ?2, ?3)",
            params![member_id, lead_id, call],
        )?;
        Ok(())
    })
    .unwrap();

    std::fs::write(root.join("notes.txt"), "unapplied edit\n").unwrap();
    std::fs::remove_dir_all(root.parent().unwrap().join("base")).unwrap();
    let err = kernel.retire_team_member(1, &member.session, true).await.unwrap_err();
    assert!(matches!(err, crate::kernel::KernelError::Io(_)), "expected io error, got {err:?}");
    let status: String = conn
        .query_row(
            "SELECT m.status FROM member m JOIN session s ON s.id = m.session_id WHERE s.uid = ?1",
            [&member.session],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(status, "active");
    assert_eq!(std::fs::read_to_string(root.join("notes.txt")).unwrap(), "unapplied edit\n");
}

#[tokio::test]
async fn retired_and_archived_snapshots_skip_dirty_disk_and_avoid_false_conflict() {
    use vf_harness_proto::team::TeamPatchState;

    let dir = tempfile::tempdir().unwrap();
    let shared = dir.path().join("shared");
    std::fs::create_dir_all(&shared).unwrap();
    std::fs::write(shared.join("notes.txt"), "one\n").unwrap();
    git(&shared, &["init", "--quiet"]);
    git(&shared, &["add", "-A"]);
    git(&shared, &["commit", "--quiet", "-m", "init"]);
    let (_open, gate) = watch::channel(false);
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(Script { open: gate }),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let lead = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
    let active = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
    let retired = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
    let active_root = kernel.prepare_copy(&active.session, &shared).await.unwrap();
    let retired_root = kernel.prepare_copy(&retired.session, &shared).await.unwrap();
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    db::write_tx(&mut conn, |tx| {
        let lead_id = crate::kernel::tree::session(tx, &lead.session)?.id;
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [lead_id],
        )?;
        for (addr, root) in [(&lead, None), (&active, Some(&active_root)), (&retired, Some(&retired_root))] {
            let id = crate::kernel::tree::session(tx, &addr.session)?.id;
            if let Some(root) = root {
                tx.execute(
                    "UPDATE session SET workspace_root = ?2 WHERE id = ?1",
                    params![id, root.to_string_lossy()],
                )?;
            }
            tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [id])?;
        }
        Ok(())
    })
    .unwrap();

    // Both edit notes.txt and commit retirement for `retired` while leaving its dirty copy on disk.
    std::fs::write(active_root.join("notes.txt"), "active edit\n").unwrap();
    std::fs::write(retired_root.join("notes.txt"), "retired edit\n").unwrap();
    db::write_tx(&mut conn, |tx| {
        let id = crate::kernel::tree::session(tx, &retired.session)?.id;
        tx.execute("UPDATE member SET status = 'exited' WHERE session_id = ?1", [id])?;
        Ok(())
    })
    .unwrap();
    let snap = kernel.team_snapshot(1).unwrap();
    let m_ret = snap.members.iter().find(|m| m.session == retired.session).unwrap();
    let m_act = snap.members.iter().find(|m| m.session == active.session).unwrap();
    assert!(!m_ret.has_copy);
    assert_eq!(m_ret.patch_state, TeamPatchState::Clean);
    assert_eq!(m_act.patch_state, TeamPatchState::Pending);
    assert!(!snap.changes.iter().any(|c| c.session.as_deref() == Some(retired.session.as_str())));

    db::write_tx(&mut conn, |tx| {
        let id = crate::kernel::tree::session(tx, &retired.session)?.id;
        tx.execute(
            "INSERT INTO team_member_profile (session_id, applied_sha256, applied_paths) VALUES (?1, 'abc', '[]')",
            [id],
        )?;
        Ok(())
    })
    .unwrap();
    let snap = kernel.team_snapshot(1).unwrap();
    let m_ret = snap.members.iter().find(|m| m.session == retired.session).unwrap();
    assert_eq!(m_ret.patch_state, TeamPatchState::Applied);

    // Archiving the team must also skip disk reads for still-active members.
    db::write_tx(&mut conn, |tx| {
        let lead_id = crate::kernel::tree::session(tx, &lead.session)?.id;
        tx.execute("UPDATE session SET archived = 1 WHERE id = ?1", [lead_id])?;
        Ok(())
    })
    .unwrap();
    let snap = kernel.team_snapshot(1).unwrap();
    assert!(snap.archived);
    let m_act = snap.members.iter().find(|m| m.session == active.session).unwrap();
    assert!(!m_act.has_copy);
    assert_eq!(m_act.patch_state, TeamPatchState::Clean);
    assert!(snap.changes.is_empty());
}

#[tokio::test]
async fn concurrent_retire_during_snapshot_retries_on_error_and_torn_read() {
    use vf_harness_proto::team::TeamPatchState;

    let dir = tempfile::tempdir().unwrap();
    let shared = dir.path().join("shared");
    std::fs::create_dir_all(&shared).unwrap();
    std::fs::write(shared.join("notes.txt"), "one\n").unwrap();
    git(&shared, &["init", "--quiet"]);
    git(&shared, &["add", "-A"]);
    git(&shared, &["commit", "--quiet", "-m", "init"]);
    let plain = dir.path().join("plain");
    std::fs::create_dir_all(&plain).unwrap();
    std::fs::write(plain.join("a.txt"), "a\n").unwrap();

    let (_open, gate) = watch::channel(false);
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(Script { open: gate }),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let lead = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
    let member_git = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
    let member_plain = kernel.open(plain.clone(), HostInjection::default()).await.unwrap();
    let git_root = kernel.prepare_copy(&member_git.session, &shared).await.unwrap();
    let plain_root = kernel.prepare_copy(&member_plain.session, &plain).await.unwrap();
    let db_path = dir.path().join("data/harness.sqlite");
    let mut conn = db::open(&db_path).unwrap();
    db::write_tx(&mut conn, |tx| {
        let lead_id = crate::kernel::tree::session(tx, &lead.session)?.id;
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [lead_id],
        )?;
        for (addr, root) in [(&lead, None), (&member_git, Some(&git_root))] {
            let id = crate::kernel::tree::session(tx, &addr.session)?.id;
            if let Some(root) = root {
                tx.execute(
                    "UPDATE session SET workspace_root = ?2 WHERE id = ?1",
                    params![id, root.to_string_lossy()],
                )?;
            }
            tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [id])?;
        }
        Ok(())
    })
    .unwrap();

    // (a) Concurrent retirement breaks `.git` mid-snapshot so worktree_diff returns Err -> retry succeeds.
    {
        let db_path = db_path.clone();
        let uid = member_git.session.clone();
        let git_root = git_root.clone();
        *kernel.inner.on_snapshot_before_copy_read.lock().unwrap() = Some(Box::new(move |_team, target| {
            if target != uid {
                return false;
            }
            let mut conn = db::open(&db_path).unwrap();
            db::write_tx(&mut conn, |tx| {
                let id = crate::kernel::tree::session(tx, &uid)?.id;
                tx.execute("UPDATE member SET status = 'exited' WHERE session_id = ?1", [id])?;
                Ok(())
            })
            .unwrap();
            std::fs::remove_file(git_root.join(".git")).unwrap();
            true
        }));
    }
    let snap = kernel.team_snapshot(1).unwrap();
    let m = snap.members.iter().find(|m| m.session == member_git.session).unwrap();
    assert_eq!(m.status, "exited");
    assert!(!m.has_copy);
    assert_eq!(m.patch_state, TeamPatchState::Clean);

    // (b) Concurrent retirement yields a torn empty Ok diff while applied = Some -> retry returns Applied.
    db::write_tx(&mut conn, |tx| {
        let id = crate::kernel::tree::session(tx, &member_plain.session)?.id;
        tx.execute(
            "UPDATE session SET workspace_root = ?2 WHERE id = ?1",
            params![id, plain_root.to_string_lossy()],
        )?;
        tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [id])?;
        tx.execute(
            "INSERT INTO team_member_profile (session_id, applied_sha256, applied_paths) VALUES (?1, 'abc', '[]')",
            [id],
        )?;
        Ok(())
    })
    .unwrap();
    {
        let db_path = db_path.clone();
        let uid = member_plain.session.clone();
        let plain_root = plain_root.clone();
        *kernel.inner.on_snapshot_before_copy_read.lock().unwrap() = Some(Box::new(move |_team, target| {
            if target != uid {
                return false;
            }
            let mut conn = db::open(&db_path).unwrap();
            db::write_tx(&mut conn, |tx| {
                let id = crate::kernel::tree::session(tx, &uid)?.id;
                tx.execute("UPDATE member SET status = 'exited' WHERE session_id = ?1", [id])?;
                Ok(())
            })
            .unwrap();
            std::fs::remove_file(plain_root.parent().unwrap().join("base/a.txt")).unwrap();
            std::fs::remove_file(plain_root.join("a.txt")).unwrap();
            true
        }));
    }
    let snap = kernel.team_snapshot(1).unwrap();
    let m = snap.members.iter().find(|m| m.session == member_plain.session).unwrap();
    assert_eq!(m.status, "exited");
    assert!(!m.has_copy);
    assert_eq!(m.patch_state, TeamPatchState::Applied);
}

#[tokio::test]
async fn active_worktree_rejects_corrupt_dot_git_head_and_index() {
    let dir = tempfile::tempdir().unwrap();
    let shared = dir.path().join("shared");
    std::fs::create_dir_all(&shared).unwrap();
    std::fs::write(shared.join("notes.txt"), "one\n").unwrap();
    git(&shared, &["init", "--quiet"]);
    git(&shared, &["add", "-A"]);
    git(&shared, &["commit", "--quiet", "-m", "init"]);
    let (_open, gate) = watch::channel(false);
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(Script { open: gate }),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let lead = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    db::write_tx(&mut conn, |tx| {
        let lead_id = crate::kernel::tree::session(tx, &lead.session)?.id;
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [lead_id],
        )?;
        tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [lead_id])?;
        Ok(())
    })
    .unwrap();

    for case in ["dot_git", "head", "index"] {
        let member = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
        let root = kernel.prepare_copy(&member.session, &shared).await.unwrap();
        let admin = kernel.copy_record(&member.session).unwrap().unwrap().admin.unwrap();
        match case {
            "dot_git" => std::fs::write(root.join(".git"), b"not a gitdir\n").unwrap(),
            "head" => std::fs::write(admin.join("HEAD"), b"corrupt head\n").unwrap(),
            "index" => std::fs::write(admin.join("index"), b"DIRC\x00\x00\x00\x02bad").unwrap(),
            _ => unreachable!(),
        }
        assert!(
            matches!(kernel.member_copy_diff(&member.session), Err(crate::kernel::KernelError::Io(_))),
            "{case}: member_copy_diff must fail with io error"
        );
        db::write_tx(&mut conn, |tx| {
            let id = crate::kernel::tree::session(tx, &member.session)?.id;
            tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [id])?;
            Ok(())
        })
        .unwrap();
        assert!(
            matches!(kernel.team_snapshot(1), Err(crate::kernel::KernelError::Io(_))),
            "{case}: team_snapshot must fail with io error"
        );
        db::write_tx(&mut conn, |tx| {
            let id = crate::kernel::tree::session(tx, &member.session)?.id;
            tx.execute("UPDATE member SET status = 'exited' WHERE session_id = ?1", [id])?;
            Ok(())
        })
        .unwrap();
    }
}

#[tokio::test]
async fn archive_and_restore_aba_during_snapshot_retries_with_new_copy() {
    let dir = tempfile::tempdir().unwrap();
    let shared = dir.path().join("shared");
    std::fs::create_dir_all(&shared).unwrap();
    std::fs::write(shared.join("notes.txt"), "one\n").unwrap();
    git(&shared, &["init", "--quiet"]);
    git(&shared, &["add", "-A"]);
    git(&shared, &["commit", "--quiet", "-m", "init"]);
    let (_open, gate) = watch::channel(false);
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(Script { open: gate }),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let lead = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
    let member = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
    let root = kernel.prepare_copy(&member.session, &shared).await.unwrap();
    let db_path = dir.path().join("data/harness.sqlite");
    let mut conn = db::open(&db_path).unwrap();
    db::write_tx(&mut conn, |tx| {
        let lead_id = crate::kernel::tree::session(tx, &lead.session)?.id;
        let member_id = crate::kernel::tree::session(tx, &member.session)?.id;
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [lead_id],
        )?;
        tx.execute(
            "UPDATE session SET workspace_root = ?2 WHERE id = ?1",
            params![member_id, root.to_string_lossy()],
        )?;
        for id in [lead_id, member_id] {
            tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [id])?;
        }
        Ok(())
    })
    .unwrap();

    // Simulate archive removing the copy and restore recreating it while incrementing lead meta_rev.
    let copy_dir = root.parent().unwrap().to_path_buf();
    let saved = copy_dir.with_file_name("saved-copy");
    let lead_uid = lead.session.clone();
    let member_uid = member.session.clone();
    let mut phase = 0;
    *kernel.inner.on_snapshot_before_copy_read.lock().unwrap() = Some(Box::new(move |_team, target| {
        if target != member_uid {
            return false;
        }
        if phase == 0 {
            let mut conn = db::open(&db_path).unwrap();
            db::write_tx(&mut conn, |tx| {
                let lead_id = crate::kernel::tree::session(tx, &lead_uid)?.id;
                tx.execute(
                    "UPDATE session SET archived = 0, meta_rev = meta_rev + 1 WHERE id = ?1",
                    [lead_id],
                )?;
                Ok(())
            })
            .unwrap();
            std::fs::rename(&copy_dir, &saved).unwrap();
            phase = 1;
            return false;
        }
        std::fs::rename(&saved, &copy_dir).unwrap();
        true
    }));
    let snap = kernel.team_snapshot(1).unwrap();
    let m = snap.members.iter().find(|m| m.session == member.session).unwrap();
    assert!(!snap.archived);
    assert_eq!(m.status, "active");
    assert!(m.has_copy);
}

#[tokio::test]
async fn active_worktree_inside_parent_git_repo_rejects_deleted_dot_git() {
    let outer = tempfile::tempdir().unwrap();
    git(outer.path(), &["init", "--quiet"]);
    let shared = outer.path().join("shared");
    std::fs::create_dir_all(&shared).unwrap();
    std::fs::write(shared.join("notes.txt"), "one\n").unwrap();
    git(&shared, &["init", "--quiet"]);
    git(&shared, &["add", "-A"]);
    git(&shared, &["commit", "--quiet", "-m", "init"]);
    // Give the outer repository the same base commit object so only identity checks reject it.
    git(outer.path(), &["fetch", "--quiet", shared.to_str().unwrap(), "HEAD"]);
    git(outer.path(), &["reset", "--hard", "--quiet", "FETCH_HEAD"]);

    let (_open, gate) = watch::channel(false);
    let data = outer.path().join("data");
    let kernel = builtin::start_kernel(
        data.clone(),
        Arc::new(Script { open: gate }),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let lead = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
    let member = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
    let root = kernel.prepare_copy(&member.session, &shared).await.unwrap();
    let mut conn = db::open(&data.join("harness.sqlite")).unwrap();
    db::write_tx(&mut conn, |tx| {
        let lead_id = crate::kernel::tree::session(tx, &lead.session)?.id;
        let member_id = crate::kernel::tree::session(tx, &member.session)?.id;
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [lead_id],
        )?;
        for id in [lead_id, member_id] {
            tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [id])?;
        }
        Ok(())
    })
    .unwrap();

    // Deleting `.git` inside an outer repo with the same base SHA must still fail identity check.
    std::fs::remove_file(root.join(".git")).unwrap();
    assert!(
        matches!(kernel.member_copy_diff(&member.session), Err(crate::kernel::KernelError::Io(_))),
        "member_copy_diff must reject parent repository fallback"
    );
    assert!(
        matches!(kernel.team_snapshot(1), Err(crate::kernel::KernelError::Io(_))),
        "team_snapshot must reject parent repository fallback"
    );
}

#[tokio::test]
async fn batch_cow_copies_preserve_dirty_state_and_isolate_diffs_and_patches() {
    let dir = tempfile::tempdir().unwrap();
    let shared = dir.path().join("shared");
    std::fs::create_dir_all(shared.join("sub")).unwrap();
    std::fs::write(shared.join("notes.txt"), "one\ntwo\n").unwrap();
    std::fs::write(shared.join("drop.txt"), "gone soon\n").unwrap();
    std::fs::write(shared.join("blob.bin"), [0u8, 1, 2, 3]).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink("notes.txt", shared.join("link.txt")).unwrap();
    git(&shared, &["init", "--quiet"]);
    git(&shared, &["add", "-A"]);
    git(&shared, &["commit", "--quiet", "-m", "init"]);

    // Dirty tracked modify, delete, binary modify, symlink retarget, and untracked file.
    std::fs::write(shared.join("notes.txt"), "one\nTWO\n").unwrap();
    std::fs::remove_file(shared.join("drop.txt")).unwrap();
    std::fs::write(shared.join("blob.bin"), [9u8, 8, 7, 6]).unwrap();
    #[cfg(unix)]
    {
        std::fs::remove_file(shared.join("link.txt")).unwrap();
        std::os::unix::fs::symlink("blob.bin", shared.join("link.txt")).unwrap();
    }
    std::fs::write(shared.join("sub/untracked.txt"), "fresh\n").unwrap();

    let (_open, gate) = watch::channel(false);
    let data = dir.path().join("data");
    let kernel = builtin::start_kernel(
        data.clone(),
        Arc::new(Script { open: gate }),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let lead = kernel.open(shared.clone(), HostInjection::default()).await.unwrap();
    let batch = kernel.prepare_copies_batch(&shared, 4).await.unwrap();
    assert_eq!(batch.len(), 4);

    // Register members in DB so apply_team_member_patch can be exercised.
    let mut conn = db::open(&data.join("harness.sqlite")).unwrap();
    let lead_id = crate::kernel::tree::session(&conn, &lead.session).unwrap().id;
    db::write_tx(&mut conn, |tx| {
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [lead_id],
        )?;
        tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [lead_id])?;
        for (i, (uid, root)) in batch.iter().enumerate() {
            tx.execute(
                "INSERT INTO session (uid, title, workspace_root, created_ms)
                 VALUES (?1, ?2, ?3, 1)",
                rusqlite::params![uid, format!("w{i}"), root.to_string_lossy().as_ref()],
            )?;
            let sid = tx.last_insert_rowid();
            tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [sid])?;
        }
        Ok(())
    })
    .unwrap();

    let mut bases = Vec::new();
    for (uid, root) in &batch {
        assert_eq!(std::fs::read_to_string(root.join("notes.txt")).unwrap(), "one\nTWO\n");
        assert!(!root.join("drop.txt").exists());
        assert_eq!(std::fs::read(root.join("blob.bin")).unwrap(), [9u8, 8, 7, 6]);
        #[cfg(unix)]
        assert_eq!(std::fs::read_link(root.join("link.txt")).unwrap(), std::path::Path::new("blob.bin"));
        assert_eq!(std::fs::read_to_string(root.join("sub/untracked.txt")).unwrap(), "fresh\n");
        let diff = kernel.member_copy_diff(uid).unwrap().unwrap();
        assert!(diff.files.is_empty(), "fresh copy must have clean diff");
        bases.push(kernel.copy_record(uid).unwrap().unwrap().base.unwrap());
    }
    assert!(bases.windows(2).all(|w| w[0] == w[1]), "batch members share one base commit");

    // Edit member 0 and member 1 independently; diffs must not cross-talk.
    std::fs::write(batch[0].1.join("m0.txt"), "from m0\n").unwrap();
    std::fs::write(batch[1].1.join("m1.txt"), "from m1\n").unwrap();
    let d0: Vec<_> = kernel.member_copy_diff(&batch[0].0).unwrap().unwrap().files.into_iter().map(|f| f.path).collect();
    let d1: Vec<_> = kernel.member_copy_diff(&batch[1].0).unwrap().unwrap().files.into_iter().map(|f| f.path).collect();
    let d2 = kernel.member_copy_diff(&batch[2].0).unwrap().unwrap().files;
    assert_eq!(d0, vec!["m0.txt"]);
    assert_eq!(d1, vec!["m1.txt"]);
    assert!(d2.is_empty());

    let applied = kernel.apply_team_member_patch(1, &batch[0].0, false).await.unwrap();
    assert!(applied.applied);
    assert_eq!(std::fs::read_to_string(shared.join("m0.txt")).unwrap(), "from m0\n");
    assert!(!shared.join("m1.txt").exists());
}

#[tokio::test]
async fn cow_seed_neutralizes_local_filter_and_diff_drivers() {
    let dir = tempfile::tempdir().unwrap();
    let shared = dir.path().join("shared");
    std::fs::create_dir_all(&shared).unwrap();
    std::fs::write(shared.join("file.txt"), "hello\n").unwrap();
    std::fs::write(shared.join(".gitattributes"), "*.txt filter=boom diff=boom\n").unwrap();
    git(&shared, &["init", "--quiet"]);
    git(&shared, &["add", "-A"]);
    git(&shared, &["commit", "--quiet", "-m", "init"]);
    git(&shared, &["config", "filter.boom.clean", "exit 1"]);
    git(&shared, &["config", "filter.boom.smudge", "exit 1"]);
    git(&shared, &["config", "filter.boom.required", "true"]);
    git(&shared, &["config", "diff.boom.command", "exit 1"]);

    let (_open, gate) = watch::channel(false);
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(Script { open: gate }),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let batch = kernel.prepare_copies_batch(&shared, 2).await.unwrap();
    assert_eq!(batch.len(), 2);
    for (_, root) in &batch {
        assert_eq!(std::fs::read_to_string(root.join("file.txt")).unwrap(), "hello\n");
    }
}

#[tokio::test]
async fn cancelled_batch_copy_leaves_zero_orphan_worktrees() {
    let dir = tempfile::tempdir().unwrap();
    let shared = dir.path().join("shared");
    std::fs::create_dir_all(&shared).unwrap();
    std::fs::write(shared.join("a.txt"), "content\n").unwrap();
    git(&shared, &["init", "--quiet"]);
    git(&shared, &["add", "-A"]);
    git(&shared, &["commit", "--quiet", "-m", "init"]);

    let (_open, gate) = watch::channel(false);
    let data = dir.path().join("data");
    let kernel = builtin::start_kernel(
        data.clone(),
        Arc::new(Script { open: gate }),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(true));
    assert!(
        kernel
            .prepare_copies_batch_cancellable(&shared, 4, Some(cancelled))
            .await
            .is_err()
    );
    let out = std::process::Command::new("git")
        .current_dir(&shared)
        .args(["worktree", "list", "--porcelain"])
        .output()
        .unwrap();
    let worktrees = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| l.starts_with("worktree "))
        .count();
    assert_eq!(worktrees, 1, "cancelled batch must leave zero orphan worktrees");

    // Also verify mid-flight cleanup: when dirs[0] registers and dirs[1] fails or cancels,
    // materialize_batch_members removes every registered worktree leaving zero orphans.
    let copies_dir = data.join("team-copies");
    let seed = crate::kernel::workspace_git::prepare_clean_seed(&shared, &copies_dir)
        .unwrap()
        .unwrap();
    let m1_dir = copies_dir.join(uuid::Uuid::now_v7().to_string());
    let tpl = crate::kernel::workspace_git::sample_and_prepare_template(seed, &m1_dir).unwrap();
    let d0 = copies_dir.join(uuid::Uuid::now_v7().to_string());
    let d1 = copies_dir.join(uuid::Uuid::now_v7().to_string());
    std::fs::create_dir_all(&d1).unwrap();
    assert!(
        crate::kernel::workspace_git::materialize_batch_members(
            &tpl,
            &[d0.clone(), d1.clone()],
            None,
        )
        .is_err()
    );
    assert!(!d0.exists(), "mid-flight failure must remove earlier registered member dir");
    let out = std::process::Command::new("git")
        .current_dir(&shared)
        .args(["worktree", "list", "--porcelain"])
        .output()
        .unwrap();
    let worktrees = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| l.starts_with("worktree "))
        .count();
    assert_eq!(worktrees, 1, "mid-flight cleanup must leave zero orphan worktrees");
}

#[test]
fn clone_tree_fallback_on_exdev_leaves_no_residue() {
    let tmp = tempfile::tempdir().unwrap();
    let (src, dst) = (tmp.path().join("src"), tmp.path().join("dst"));
    std::fs::create_dir_all(src.join("sub")).unwrap();
    std::fs::create_dir_all(&dst).unwrap();
    std::fs::write(src.join("a.txt"), "alpha\n").unwrap();
    std::fs::write(src.join("sub/b.txt"), "beta\n").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink("a.txt", src.join("s.txt")).unwrap();
    std::fs::write(dst.join(".git"), "gitdir: /fake/admin\n").unwrap();

    let mut calls = 0usize;
    crate::kernel::workspace_git::clone_tree_into_with(&src, &dst, true, |from, to| {
        calls += 1;
        if calls == 1 {
            std::fs::copy(from, to)?;
            return Ok(true);
        }
        // Simulate EXDEV/EOPNOTSUPP midway through cloning.
        Ok(false)
    })
    .unwrap();
    assert_eq!(std::fs::read_to_string(dst.join(".git")).unwrap(), "gitdir: /fake/admin\n");
    assert_eq!(std::fs::read_to_string(dst.join("a.txt")).unwrap(), "alpha\n");
    assert_eq!(std::fs::read_to_string(dst.join("sub/b.txt")).unwrap(), "beta\n");
    #[cfg(unix)]
    assert_eq!(std::fs::read_link(dst.join("s.txt")).unwrap(), std::path::Path::new("a.txt"));
}
