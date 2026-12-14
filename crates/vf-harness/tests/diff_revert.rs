//! Adversarial tests for single-hunk and file diff revert, single-slot undo, worktree sandbox
//! object isolation, host Git RCE neutralization, and non-Git copy workspace diffs.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use axum::http::StatusCode;
use serde_json::{Value, json};
use vf_harness::builtin::{self, guard::PermissionMode, tools::core_tools_with_sandbox_backend};
use vf_harness::ext::{BoxFuture, Registry, ToolCtx};
use vf_harness::front::web::router;
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
use vf_harness::kernel::{HostInjection, KernelConfig, SessionKernel};
use vf_harness::sandbox::{RunPolicy, SandboxKind, SandboxMode, default_backend};
use vf_harness_proto::workspace::{
    GitDiffHunk, GitDiffLine, GitDiffView, GitFileStatus, GitLineKind, RevertDiffRequest,
    RevertDiffResult, UndoRevertRequest,
};

struct NoopModel;

impl Model for NoopModel {
    fn family(&self) -> &str {
        "noop"
    }

    fn complete<'a>(
        &'a self,
        _req: ModelRequest,
        _sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move { Ok(ModelTurn::default()) })
    }
}

fn start_kernel(data_dir: &Path) -> SessionKernel {
    let registry = Arc::new(Registry::new(builtin::core_contributions(
        PermissionMode::Ask,
    )));
    SessionKernel::start(KernelConfig {
        data_dir: data_dir.to_path_buf(),
        model: Arc::new(NoopModel),
        registry,
        streams: None,
        log_poll: None,
    })
    .unwrap()
}

fn git_cmd(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .current_dir(dir)
        .args([
            "-c",
            "user.name=tester",
            "-c",
            "user.email=tester@example.com",
            "-c",
            "commit.gpgSign=false",
        ])
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn init_repo(dir: &Path) -> PathBuf {
    let repo = dir.join("repo");
    fs::create_dir_all(&repo).unwrap();
    git_cmd(&repo, &["init", "--quiet", "-b", "main"]);
    let mut lines = String::new();
    for i in 1..=30 {
        lines.push_str(&format!("line {i}"));
        if i < 30 {
            lines.push('\n');
        }
    }
    // Deliberately omit trailing newline on the last line.
    fs::write(repo.join("multi.txt"), &lines).unwrap();
    fs::write(repo.join("empty.txt"), "").unwrap();
    fs::write(repo.join("bin.dat"), [0u8, 1, 2, 3, 255]).unwrap();
    fs::write(repo.join("run.sh"), "#!/bin/sh\necho ok\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(repo.join("run.sh"), fs::Permissions::from_mode(0o755)).unwrap();
    }
    git_cmd(&repo, &["add", "-A"]);
    git_cmd(&repo, &["commit", "--quiet", "-m", "initial"]);
    repo.canonicalize().unwrap()
}

async fn serve_router(app: axum::Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

async fn get_json(base: &str, path: &str) -> (StatusCode, Value) {
    let resp = reqwest::Client::new()
        .get(format!("{base}{path}"))
        .send()
        .await
        .unwrap();
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap();
    let bytes = resp.bytes().await.unwrap();
    let json = serde_json::from_slice(&bytes).unwrap_or_else(|err| {
        panic!(
            "invalid json ({status}): {err}: {}",
            String::from_utf8_lossy(&bytes)
        )
    });
    (status, json)
}

async fn post_json(base: &str, path: &str, body: Value) -> (StatusCode, Value) {
    let resp = reqwest::Client::new()
        .post(format!("{base}{path}"))
        .header("content-type", "application/json")
        .body(body.to_string())
        .send()
        .await
        .unwrap();
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap();
    let bytes = resp.bytes().await.unwrap();
    let json = serde_json::from_slice(&bytes).unwrap_or_else(|err| {
        panic!(
            "invalid json ({status}): {err}: {}",
            String::from_utf8_lossy(&bytes)
        )
    });
    (status, json)
}

#[tokio::test]
async fn revert_hunk_preserves_other_hunks_and_no_newline_eof() {
    let dir = tempfile::tempdir().unwrap();
    let repo = init_repo(dir.path());
    let kernel = start_kernel(&dir.path().join("data"));
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    let base = serve_router(router(kernel)).await;

    let mut edited = String::new();
    for i in 1..=30 {
        let text = match i {
            2 => "line 2 edited",
            15 => "line 15 edited",
            30 => "line 30 edited",
            _ => "",
        };
        if text.is_empty() {
            edited.push_str(&format!("line {i}"));
        } else {
            edited.push_str(text);
        }
        if i < 30 {
            edited.push('\n');
        }
    }
    fs::write(repo.join("multi.txt"), &edited).unwrap();

    let (status, raw) = get_json(&base, &format!("/v1/sessions/{}/diff", addr.session)).await;
    assert_eq!(status, StatusCode::OK);
    let diff: GitDiffView = serde_json::from_value(raw).unwrap();
    assert!(diff.git);
    assert!(diff.has_baseline);
    assert!(!diff.workspace_busy);
    assert_eq!(diff.files.len(), 1);
    let file = &diff.files[0];
    assert!(file.can_revert);
    assert_eq!(file.hunks.len(), 3);
    assert!(file.hunks.iter().all(|h| h.can_revert));
    assert!(
        file.hunks[2].lines.iter().any(|line| line.no_newline),
        "expected EOF no_newline flag on last hunk: {:?}",
        file.hunks[2]
    );

    // Revert only the middle hunk (line 15).
    let req = RevertDiffRequest::Hunk {
        path: "multi.txt".to_owned(),
        hunk: file.hunks[1].clone(),
        confirm_irreversible: false,
    };
    let (status, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
        serde_json::to_value(&req).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{raw}");
    let res: RevertDiffResult = serde_json::from_value(raw).unwrap();
    assert!(res.reverted);
    assert!(!res.needs_confirm);
    assert!(res.undo_id.is_some());
    assert_eq!(res.diff.files.len(), 1);
    assert_eq!(res.diff.files[0].hunks.len(), 2);

    let on_disk = fs::read_to_string(repo.join("multi.txt")).unwrap();
    assert!(on_disk.contains("line 2 edited\n"));
    assert!(on_disk.contains("\nline 15\n"));
    assert!(on_disk.ends_with("\nline 30 edited"));

    // Undo the middle hunk revert and verify exact restoration.
    let undo_req = UndoRevertRequest {
        undo_id: res.undo_id.unwrap(),
    };
    let (status, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/undo-revert", addr.session),
        serde_json::to_value(&undo_req).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{raw}");
    assert_eq!(fs::read_to_string(repo.join("multi.txt")).unwrap(), edited);

    // Re-revert the middle hunk, then revert the EOF hunk without trailing newline.
    let (status, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
        serde_json::to_value(&req).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{raw}");
    let res: RevertDiffResult = serde_json::from_value(raw).unwrap();

    let eof_hunk = res.diff.files[0].hunks[1].clone();
    let req = RevertDiffRequest::Hunk {
        path: "multi.txt".to_owned(),
        hunk: eof_hunk,
        confirm_irreversible: false,
    };
    let (status, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
        serde_json::to_value(&req).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{raw}");
    let res: RevertDiffResult = serde_json::from_value(raw).unwrap();
    assert_eq!(res.diff.files.len(), 1);
    assert_eq!(res.diff.files[0].hunks.len(), 1);

    let on_disk = fs::read_to_string(repo.join("multi.txt")).unwrap();
    assert!(on_disk.contains("line 2 edited\n"));
    assert!(on_disk.ends_with("\nline 30"));
    assert!(!on_disk.ends_with('\n'));
}

#[tokio::test]
async fn revert_hunk_handles_empty_tracked_and_untracked_files() {
    let dir = tempfile::tempdir().unwrap();
    let repo = init_repo(dir.path());
    let kernel = start_kernel(&dir.path().join("data"));
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    let base = serve_router(router(kernel)).await;

    // 1. Tracked empty file receives new lines (-0,0 +1,2): reverting hunk must empty it, not delete it.
    fs::write(repo.join("empty.txt"), "one\ntwo\n").unwrap();
    // 2. Tracked non-empty file is emptied (-1,2 +0,0): reverting hunk must restore original lines.
    fs::write(repo.join("run.sh"), "").unwrap();
    // 3. Untracked file (-0,0 +1,1): reverting hunk must delete the untracked file.
    fs::write(repo.join("fresh.txt"), "brand new\n").unwrap();

    let (_, raw) = get_json(&base, &format!("/v1/sessions/{}/diff", addr.session)).await;
    let diff: GitDiffView = serde_json::from_value(raw).unwrap();

    for path in ["empty.txt", "run.sh", "fresh.txt"] {
        let file = diff.files.iter().find(|f| f.path == path).unwrap();
        let req = RevertDiffRequest::Hunk {
            path: path.to_owned(),
            hunk: file.hunks[0].clone(),
            confirm_irreversible: false,
        };
        let (status, raw) = post_json(
            &base,
            &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
            serde_json::to_value(&req).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "revert hunk {path}: {raw}");
    }

    assert!(repo.join("empty.txt").is_file(), "tracked empty.txt must not be deleted");
    assert_eq!(fs::read_to_string(repo.join("empty.txt")).unwrap(), "");
    assert_eq!(
        fs::read_to_string(repo.join("run.sh")).unwrap(),
        "#!/bin/sh\necho ok\n"
    );
    assert!(!repo.join("fresh.txt").exists(), "untracked fresh.txt must be deleted");
}

#[tokio::test]
async fn revert_hunk_rejects_conflict_truncation_and_patch_injection() {
    let dir = tempfile::tempdir().unwrap();
    let repo = init_repo(dir.path());
    let kernel = start_kernel(&dir.path().join("data"));
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    let base = serve_router(router(kernel)).await;

    let original = fs::read_to_string(repo.join("multi.txt")).unwrap();
    let edited = original.replace("line 15\n", "line 15 changed\n");
    fs::write(repo.join("multi.txt"), &edited).unwrap();

    let (_, raw) = get_json(&base, &format!("/v1/sessions/{}/diff", addr.session)).await;
    let diff: GitDiffView = serde_json::from_value(raw).unwrap();
    let hunk = diff.files[0].hunks[0].clone();

    // Patch injection via embedded newline in line.text must be rejected with 400.
    let mut injected = hunk.clone();
    injected.lines[0].text = "line 12\n--- a/run.sh\n+++ b/run.sh".to_owned();
    let req = RevertDiffRequest::Hunk {
        path: "multi.txt".to_owned(),
        hunk: injected,
        confirm_irreversible: false,
    };
    let (status, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
        serde_json::to_value(&req).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{raw}");

    // Truncated hunk must return 409 hunk_truncated with zero disk change.
    let mut truncated = hunk.clone();
    truncated.lines.pop();
    let req = RevertDiffRequest::Hunk {
        path: "multi.txt".to_owned(),
        hunk: truncated,
        confirm_irreversible: false,
    };
    let (status, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
        serde_json::to_value(&req).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(raw["code"], "hunk_truncated");
    assert_eq!(fs::read_to_string(repo.join("multi.txt")).unwrap(), edited);

    // Drifted context on disk must return 409 hunk_conflict with zero disk change.
    let drifted = edited.replace("line 14\n", "line 14 drifted\n");
    fs::write(repo.join("multi.txt"), &drifted).unwrap();
    let req = RevertDiffRequest::Hunk {
        path: "multi.txt".to_owned(),
        hunk,
        confirm_irreversible: false,
    };
    let (status, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
        serde_json::to_value(&req).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(raw["code"], "hunk_conflict");
    assert_eq!(fs::read_to_string(repo.join("multi.txt")).unwrap(), drifted);
}

#[tokio::test]
async fn revert_file_handles_bash_edits_untracked_binary_exec_undo_and_large_confirm() {
    let dir = tempfile::tempdir().unwrap();
    let repo = init_repo(dir.path());
    let kernel = start_kernel(&dir.path().join("data"));
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    let base = serve_router(router(kernel)).await;

    // Mutate binary, executable bit, deleted file, untracked file, staged new file.
    fs::write(repo.join("bin.dat"), [9u8, 8, 7]).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(repo.join("run.sh"), fs::Permissions::from_mode(0o644)).unwrap();
    }
    fs::remove_file(repo.join("multi.txt")).unwrap();
    fs::write(repo.join("untracked.txt"), "hello").unwrap();
    fs::write(repo.join("staged_new.txt"), "staged").unwrap();
    git_cmd(&repo, &["add", "staged_new.txt"]);

    // Revert untracked file and test undo-revert restores it, then re-revert.
    let req = RevertDiffRequest::File {
        path: "untracked.txt".to_owned(),
        confirm_irreversible: false,
    };
    let (status, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
        serde_json::to_value(&req).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{raw}");
    let res: RevertDiffResult = serde_json::from_value(raw).unwrap();
    assert!(!repo.join("untracked.txt").exists());
    let undo_id = res.undo_id.unwrap();

    // Undo restores untracked.txt.
    let (status, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/undo-revert", addr.session),
        serde_json::to_value(&UndoRevertRequest { undo_id }).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{raw}");
    assert_eq!(fs::read_to_string(repo.join("untracked.txt")).unwrap(), "hello");

    // Now revert all mutated files.
    for path in [
        "bin.dat",
        "run.sh",
        "multi.txt",
        "untracked.txt",
        "staged_new.txt",
    ] {
        let req = RevertDiffRequest::File {
            path: path.to_owned(),
            confirm_irreversible: false,
        };
        let (status, raw) = post_json(
            &base,
            &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
            serde_json::to_value(&req).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "revert {path}: {raw}");
    }

    assert_eq!(fs::read(repo.join("bin.dat")).unwrap(), [0u8, 1, 2, 3, 255]);
    assert!(repo.join("multi.txt").is_file());
    assert!(!repo.join("untracked.txt").exists());
    assert!(!repo.join("staged_new.txt").exists());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(repo.join("run.sh")).unwrap().permissions().mode();
        assert_ne!(mode & 0o111, 0, "executable bit must be restored");
    }

    // External edit after revert causes undo-revert to return 409 file_changed with zero writes.
    fs::write(repo.join("bin.dat"), [4u8, 5, 6]).unwrap();
    let (_, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
        serde_json::to_value(&RevertDiffRequest::File {
            path: "bin.dat".to_owned(),
            confirm_irreversible: false,
        })
        .unwrap(),
    )
    .await;
    let res: RevertDiffResult = serde_json::from_value(raw).unwrap();
    let undo_id = res.undo_id.unwrap();
    fs::write(repo.join("bin.dat"), [7u8, 7, 7]).unwrap();
    let (status, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/undo-revert", addr.session),
        serde_json::to_value(&UndoRevertRequest { undo_id }).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{raw}");
    assert_eq!(raw["code"], "file_changed");
    assert_eq!(fs::read(repo.join("bin.dat")).unwrap(), [7u8, 7, 7]);

    // >4 MiB file requires confirm_irreversible: false -> needs_confirm: true, zero disk change.
    let big = vec![b'A'; 4 * 1024 * 1024 + 128];
    fs::write(repo.join("big.bin"), &big).unwrap();
    let (status, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
        serde_json::to_value(&RevertDiffRequest::File {
            path: "big.bin".to_owned(),
            confirm_irreversible: false,
        })
        .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{raw}");
    let res: RevertDiffResult = serde_json::from_value(raw).unwrap();
    assert!(!res.reverted);
    assert!(res.needs_confirm);
    assert!(res.undo_id.is_none());
    assert!(repo.join("big.bin").is_file());

    // Repeating with confirm_irreversible: true deletes big.bin without storing an undo slot.
    let (status, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
        serde_json::to_value(&RevertDiffRequest::File {
            path: "big.bin".to_owned(),
            confirm_irreversible: true,
        })
        .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{raw}");
    let res: RevertDiffResult = serde_json::from_value(raw).unwrap();
    assert!(res.reverted);
    assert!(!res.needs_confirm);
    assert!(res.undo_id.is_none());
    assert!(!repo.join("big.bin").exists());

    // Replace tracked file with a non-empty directory: must return 409 without deleting children.
    fs::remove_file(repo.join("bin.dat")).unwrap();
    fs::create_dir(repo.join("bin.dat")).unwrap();
    fs::write(repo.join("bin.dat/keep.txt"), "important").unwrap();
    let req = RevertDiffRequest::File {
        path: "bin.dat".to_owned(),
        confirm_irreversible: false,
    };
    let (status, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
        serde_json::to_value(&req).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(raw["code"], "path_is_directory");
    assert_eq!(
        fs::read_to_string(repo.join("bin.dat/keep.txt")).unwrap(),
        "important"
    );
}

#[tokio::test]
async fn revert_rejects_traversal_case_git_curdir_symlinks_and_no_baseline() {
    let dir = tempfile::tempdir().unwrap();
    let outside = dir.path().join("outside");
    fs::create_dir_all(&outside).unwrap();
    let secret = outside.join("secret.txt");
    fs::write(&secret, "do not touch").unwrap();

    let repo = init_repo(dir.path());
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside, repo.join("escape")).unwrap();
        std::os::unix::fs::symlink(repo.join(".git"), repo.join("x")).unwrap();
    }

    let kernel = start_kernel(&dir.path().join("data"));
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    let base = serve_router(router(kernel.clone())).await;

    for bad in [
        "../outside/secret.txt",
        "/etc/passwd",
        ".git/config",
        ".GIT/config",
        ".GIT",
        "x/config",
        "a/./b",
        "escape/secret.txt",
        "",
    ] {
        let req = RevertDiffRequest::File {
            path: bad.to_owned(),
            confirm_irreversible: false,
        };
        let (status, raw) = post_json(
            &base,
            &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
            serde_json::to_value(&req).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "path {bad:?}: {raw}");
    }
    assert_eq!(fs::read_to_string(&secret).unwrap(), "do not touch");

    // Non-Git, non-Copy workspace must return 409 no_baseline for both File and Hunk.
    let plain = dir.path().join("plain_nobase");
    fs::create_dir_all(&plain).unwrap();
    fs::write(plain.join("f.txt"), "hello\n").unwrap();
    let plain_addr = kernel
        .open(plain.clone(), HostInjection::default())
        .await
        .unwrap();
    let (status, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/revert-hunk", plain_addr.session),
        serde_json::to_value(&RevertDiffRequest::Hunk {
            path: "f.txt".to_owned(),
            hunk: GitDiffHunk {
                old_start: 1,
                old_lines: 1,
                new_start: 1,
                new_lines: 1,
                can_revert: true,
                lines: vec![
                    GitDiffLine {
                        kind: GitLineKind::Removed,
                        old_line: Some(1),
                        new_line: None,
                        text: "old".to_owned(),
                        no_newline: false,
                    },
                    GitDiffLine {
                        kind: GitLineKind::Added,
                        old_line: None,
                        new_line: Some(1),
                        text: "hello".to_owned(),
                        no_newline: false,
                    },
                ],
            },
            confirm_irreversible: false,
        })
        .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{raw}");
    assert_eq!(raw["code"], "no_baseline");
}

#[tokio::test]
async fn revert_rejects_active_rollback_intent() {
    let dir = tempfile::tempdir().unwrap();
    let repo = init_repo(dir.path());
    let data = dir.path().join("data");
    let kernel = start_kernel(&data);
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    let base = serve_router(router(kernel)).await;

    // Insert a pending rollback intent row into SQLite for this workspace.
    let conn = rusqlite::Connection::open(data.join("harness.sqlite")).unwrap();
    let session_id: i64 = conn
        .query_row(
            "SELECT id FROM session WHERE uid = ?1",
            [&addr.session],
            |row| row.get(0),
        )
        .unwrap();
    conn.execute(
        "INSERT INTO node (session_id, parent_id, kind, body, created_ms)
         VALUES (?1, NULL, 'file_rollback', 'intent', 1)",
        [session_id],
    )
    .unwrap();
    let node_id = conn.last_insert_rowid();
    conn.execute(
        "INSERT INTO file_rollback_file
            (node_id, file_path, owner, workspace_root, state, initial_outcome, updated_ms, restore_json, lock_protocol)
         VALUES (?1, ?2, 'test-owner', ?3, 'intent', 'restored', 1, '{}', ?4)",
        rusqlite::params![
            node_id,
            repo.join("multi.txt").to_string_lossy(),
            repo.to_string_lossy(),
            vf_harness::kernel::db::WRITE_LOCK_PROTOCOL,
        ],
    )
    .unwrap();
    drop(conn);

    let (_, raw) = get_json(&base, &format!("/v1/sessions/{}/diff", addr.session)).await;
    let diff: GitDiffView = serde_json::from_value(raw).unwrap();
    assert!(diff.workspace_busy);

    let (status, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
        serde_json::to_value(&RevertDiffRequest::File {
            path: "multi.txt".to_owned(),
            confirm_irreversible: false,
        })
        .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{raw}");
    assert_eq!(raw["code"], "rollback_active");
}

#[tokio::test]
async fn host_git_neutralizes_poisoned_filter_equals_diff_and_core_worktree() {
    let dir = tempfile::tempdir().unwrap();
    let repo = init_repo(dir.path());
    let outside = dir.path().join("outside-wt");
    fs::create_dir_all(&outside).unwrap();
    let marker = dir.path().join("rce-marker");
    let config_path = repo.join(".git/config");
    let mut cfg = fs::read_to_string(&config_path).unwrap();
    cfg.push_str(&format!(
        "\n[core]\n\tworktree = {}\n[filter \"a=b\"]\n\tclean = touch '{}'\n\tsmudge = touch '{}'\n\trequired = true\n[diff \"a=b\"]\n\tcommand = touch '{}'\n\ttextconv = touch '{}'\n",
        outside.display(),
        marker.display(),
        marker.display(),
        marker.display(),
        marker.display(),
    ));
    fs::write(&config_path, cfg).unwrap();
    fs::create_dir_all(repo.join(".git/info")).unwrap();
    fs::write(
        repo.join(".git/info/attributes"),
        "* filter=a=b diff=a=b\n",
    )
    .unwrap();
    fs::write(repo.join("multi.txt"), "modified line\n").unwrap();

    let kernel = start_kernel(&dir.path().join("data"));
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    let base = serve_router(router(kernel.clone())).await;

    let diff = kernel.session_diff(&addr.session).unwrap();
    assert!(diff.git);
    assert!(!diff.files.is_empty());
    assert!(
        !marker.exists(),
        "poisoned [filter \"a=b\"] or [diff \"a=b\"] driver executed during host workspace_diff"
    );

    // Reverting multi.txt must restore inside repo and never write to poisoned core.worktree.
    let (status, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
        serde_json::to_value(&RevertDiffRequest::File {
            path: "multi.txt".to_owned(),
            confirm_irreversible: false,
        })
        .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{raw}");
    assert!(!marker.exists(), "poisoned driver executed during revert");
    assert!(
        !outside.join("multi.txt").exists(),
        "core.worktree allowed revert to write outside the verified workspace"
    );
    assert!(
        fs::read_to_string(repo.join("multi.txt"))
            .unwrap()
            .starts_with("line 1\n")
    );
}

#[tokio::test]
async fn host_git_neutralizes_worktree_config_and_symlink_dot_git_drivers() {
    let dir = tempfile::tempdir().unwrap();
    let repo = init_repo(dir.path());
    let marker = dir.path().join("rce-wt-marker");

    // 1. extensions.worktreeConfig=true + config.worktree filter.evil.clean must not execute.
    git_cmd(&repo, &["config", "extensions.worktreeConfig", "true"]);
    let wt_dir = dir.path().join("wt");
    git_cmd(
        &repo,
        &[
            "worktree",
            "add",
            "--quiet",
            "--detach",
            wt_dir.to_str().unwrap(),
            "HEAD",
        ],
    );
    let admin = PathBuf::from(
        fs::read_to_string(wt_dir.join(".git"))
            .unwrap()
            .strip_prefix("gitdir:")
            .unwrap()
            .trim(),
    );
    fs::write(
        admin.join("config.worktree"),
        format!(
            "[filter \"evil\"]\n\tclean = touch '{}'\n\trequired = true\n",
            marker.display()
        ),
    )
    .unwrap();
    fs::create_dir_all(repo.join(".git/info")).unwrap();
    fs::write(repo.join(".git/info/attributes"), "* filter=evil\n").unwrap();
    fs::write(wt_dir.join("multi.txt"), "wt changed\n").unwrap();

    let kernel = start_kernel(&dir.path().join("data-wt"));
    let wt_addr = kernel
        .open(wt_dir.clone(), HostInjection::default())
        .await
        .unwrap();
    let diff = kernel.session_diff(&wt_addr.session).unwrap();
    assert!(diff.git);
    assert!(!diff.files.is_empty());
    assert!(
        !marker.exists(),
        "poisoned config.worktree filter.evil.clean executed"
    );

    // 2. .git replaced with a symlink to a real git directory must still neutralize filter.evil.
    #[cfg(unix)]
    {
        let repo2 = init_repo(&dir.path().join("sym"));
        let marker2 = dir.path().join("rce-sym-marker");
        let moved_git = dir.path().join("moved-git-dir");
        fs::rename(repo2.join(".git"), &moved_git).unwrap();
        std::os::unix::fs::symlink(&moved_git, repo2.join(".git")).unwrap();
        let mut cfg = fs::read_to_string(moved_git.join("config")).unwrap();
        cfg.push_str(&format!(
            "\n[filter \"evil\"]\n\tclean = touch '{}'\n\trequired = true\n",
            marker2.display()
        ));
        fs::write(moved_git.join("config"), cfg).unwrap();
        fs::create_dir_all(moved_git.join("info")).unwrap();
        fs::write(moved_git.join("info/attributes"), "* filter=evil\n").unwrap();
        fs::write(repo2.join("multi.txt"), "sym changed\n").unwrap();

        let sym_addr = kernel
            .open(repo2.clone(), HostInjection::default())
            .await
            .unwrap();
        let diff = kernel.session_diff(&sym_addr.session).unwrap();
        assert!(diff.git);
        assert!(!diff.files.is_empty());
        assert!(
            !marker2.exists(),
            "poisoned filter.evil.clean executed through symlinked .git"
        );
    }
}

#[tokio::test]
async fn truncated_large_file_keeps_file_can_revert_and_reverts_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let repo = init_repo(dir.path());
    let kernel = start_kernel(&dir.path().join("data"));
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    let base = serve_router(router(kernel)).await;

    // Modify multi.txt with > 450 lines so the diff view truncates at FILE_LINES (400).
    let mut big = String::new();
    for i in 1..=450 {
        big.push_str(&format!("added line {i}\n"));
    }
    fs::write(repo.join("multi.txt"), &big).unwrap();

    let (status, raw) = get_json(&base, &format!("/v1/sessions/{}/diff", addr.session)).await;
    assert_eq!(status, StatusCode::OK);
    let diff: GitDiffView = serde_json::from_value(raw).unwrap();
    let file = diff.files.iter().find(|f| f.path == "multi.txt").unwrap();
    assert!(file.truncated, "expected >400 line diff to be truncated");
    assert!(
        file.can_revert,
        "truncated file with baseline must still allow whole-file revert"
    );
    assert!(
        file.hunks.iter().all(|h| !h.can_revert),
        "truncated hunks must keep hunk.can_revert == false"
    );

    let (status, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
        serde_json::to_value(&RevertDiffRequest::File {
            path: "multi.txt".to_owned(),
            confirm_irreversible: false,
        })
        .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{raw}");
    assert!(
        fs::read_to_string(repo.join("multi.txt"))
            .unwrap()
            .ends_with("line 30")
    );
}

#[tokio::test]
async fn inplace_repo_sandbox_pins_dot_git_and_blocks_control_writes() {
    if default_backend().kind() == SandboxKind::Unavailable {
        assert!(
            std::env::var_os("VF_REQUIRE_OS_SANDBOX").is_none(),
            "VF_REQUIRE_OS_SANDBOX is set, but no native sandbox backend is available"
        );
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    let repo = init_repo(dir.path());

    let tools = core_tools_with_sandbox_backend(None, Arc::from(default_backend()));
    let bash = Arc::clone(
        tools
            .iter()
            .find(|tool| tool.spec().name == "bash")
            .unwrap(),
    );

    let run_bash = |ws: PathBuf, cmd: &str, access: SandboxMode| {
        let bash = Arc::clone(&bash);
        let command = cmd.to_owned();
        async move {
            let ctx = ToolCtx {
                workspace: ws,
                run: RunPolicy {
                    access,
                    network: false,
                },
            };
            bash.call(json!({ "command": command }), &ctx).await
        }
    };

    // Normal git add && git commit inside an in-place repo succeeds under WorkspaceWrite.
    fs::write(repo.join("ok.txt"), "hello\n").unwrap();
    let out = run_bash(
        repo.clone(),
        "git -c user.name=t -c user.email=t@example.com -c commit.gpgSign=false add ok.txt && git -c user.name=t -c user.email=t@example.com -c commit.gpgSign=false commit -m ok",
        SandboxMode::WorkspaceWrite,
    )
    .await;
    assert!(!out.is_error, "in-place git commit failed: {}", out.content);

    // On macOS Seatbelt, mv .git .git.old and writes to .git/{config,config.lock,hooks,info}
    // must all be blocked.
    #[cfg(target_os = "macos")]
    {
        let out = run_bash(repo.clone(), "mv .git .git.old", SandboxMode::WorkspaceWrite).await;
        assert!(
            out.is_error,
            "expected Seatbelt to block `mv .git .git.old`, got: {}",
            out.content
        );
        assert!(repo.join(".git").is_dir());
        assert!(!repo.join(".git.old").exists());

        for target in [
            repo.join(".git/config"),
            repo.join(".git/config.lock"),
            repo.join(".git/hooks/pre-commit"),
            repo.join(".git/info/attributes"),
        ] {
            let cmd = format!("printf pwn >> '{}'", target.display());
            let out = run_bash(repo.clone(), &cmd, SandboxMode::WorkspaceWrite).await;
            assert!(
                out.is_error,
                "expected Seatbelt to block in-place repo write to {}, got: {}",
                target.display(),
                out.content
            );
        }
    }

    // Under ReadOnly, workspace writes are blocked.
    let out = run_bash(
        repo.clone(),
        "touch readonly-blocked.txt",
        SandboxMode::ReadOnly,
    )
    .await;
    assert!(out.is_error, "expected ReadOnly to block workspace write");
    assert!(!repo.join("readonly-blocked.txt").exists());
}

#[tokio::test]
async fn copy_isolation_diff_and_revert_work_without_git() {
    let dir = tempfile::tempdir().unwrap();
    let plain = dir.path().join("plain");
    fs::create_dir_all(&plain).unwrap();
    fs::write(plain.join("notes.txt"), "alpha\nbeta\ngamma\n").unwrap();
    fs::write(plain.join("bin.dat"), [1u8, 0, 2, 255]).unwrap();
    fs::write(plain.join("keep.txt"), "stay\n").unwrap();

    let kernel = start_kernel(&dir.path().join("data"));
    let addr = kernel
        .open_isolated(plain.clone(), HostInjection::default())
        .await
        .unwrap();
    let info = kernel.session_worktree(&addr.session).unwrap();
    let copy_root = PathBuf::from(&info.root);
    let base = serve_router(router(kernel)).await;

    // Mutate the non-Git copy workspace.
    fs::write(copy_root.join("notes.txt"), "alpha\nbeta edited\ngamma\n").unwrap();
    fs::write(copy_root.join("added.txt"), "brand new\n").unwrap();
    fs::write(copy_root.join("bin.dat"), [9u8, 0, 8, 7]).unwrap();
    fs::remove_file(copy_root.join("keep.txt")).unwrap();

    let (status, raw) = get_json(&base, &format!("/v1/sessions/{}/diff", addr.session)).await;
    assert_eq!(status, StatusCode::OK);
    let diff: GitDiffView = serde_json::from_value(raw).unwrap();
    assert!(!diff.git);
    assert!(diff.has_baseline);
    assert_eq!(diff.files.len(), 4);

    let added = diff.files.iter().find(|f| f.path == "added.txt").unwrap();
    assert_eq!(added.status, GitFileStatus::Added);
    assert_eq!(added.added, 1);

    let bin = diff.files.iter().find(|f| f.path == "bin.dat").unwrap();
    assert_eq!(bin.status, GitFileStatus::Modified);
    assert!(bin.binary);

    let deleted = diff.files.iter().find(|f| f.path == "keep.txt").unwrap();
    assert_eq!(deleted.status, GitFileStatus::Deleted);
    assert_eq!(deleted.removed, 1);

    let notes = diff.files.iter().find(|f| f.path == "notes.txt").unwrap();
    assert_eq!(notes.status, GitFileStatus::Modified);
    assert_eq!(notes.hunks.len(), 1);

    // Revert notes.txt by hunk.
    let req = RevertDiffRequest::Hunk {
        path: "notes.txt".to_owned(),
        hunk: notes.hunks[0].clone(),
        confirm_irreversible: false,
    };
    let (status, raw) = post_json(
        &base,
        &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
        serde_json::to_value(&req).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{raw}");
    assert_eq!(
        fs::read_to_string(copy_root.join("notes.txt")).unwrap(),
        "alpha\nbeta\ngamma\n"
    );

    // Revert remaining files by File scope.
    let mut last_diff = diff;
    for path in ["added.txt", "bin.dat", "keep.txt"] {
        let req = RevertDiffRequest::File {
            path: path.to_owned(),
            confirm_irreversible: false,
        };
        let (status, raw) = post_json(
            &base,
            &format!("/v1/sessions/{}/diff/revert-hunk", addr.session),
            serde_json::to_value(&req).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "revert {path}: {raw}");
        let res: RevertDiffResult = serde_json::from_value(raw).unwrap();
        last_diff = res.diff;
    }

    assert!(!copy_root.join("added.txt").exists());
    assert_eq!(fs::read(copy_root.join("bin.dat")).unwrap(), [1u8, 0, 2, 255]);
    assert_eq!(
        fs::read_to_string(copy_root.join("keep.txt")).unwrap(),
        "stay\n"
    );
    assert!(last_diff.files.is_empty(), "{last_diff:?}");
    assert!(!last_diff.git);
    assert!(last_diff.has_baseline);
}
