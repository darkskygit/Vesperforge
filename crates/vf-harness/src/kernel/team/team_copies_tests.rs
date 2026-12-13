use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use serde_json::json;
use tokio::sync::watch;
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::tree::OpId;

use crate::builtin::{self, guard::PermissionMode};
use crate::ext::BoxFuture;
use crate::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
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
        (first.clone(), dir.path().to_owned(), "copy_overlaps_workspace"),
        (first.clone(), dir.path().join("missing"), "io"),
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
        let addr = kernel.open(root.clone(), HostInjection::default()).await.unwrap();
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
    let patch = kernel.export_patch(&kept).unwrap();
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
