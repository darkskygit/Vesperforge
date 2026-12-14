use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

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
        let env = tokio::time::timeout(Duration::from_secs(30), events.next())
            .await
            .expect("the run did not settle within 30 s")
            .expect("the event stream closed");
        if matches!(env.ev, ServerEvent::RunState { phase, .. } if phase != RunPhase::Running) {
            return;
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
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

#[tokio::test(flavor = "multi_thread")]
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

#[tokio::test(flavor = "multi_thread")]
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
