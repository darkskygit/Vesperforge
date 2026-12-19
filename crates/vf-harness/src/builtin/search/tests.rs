use super::*;
use crate::builtin::tools::core_tools_with_sandbox_policy;
use crate::sandbox::RunPolicy;

async fn call(
    workspace: &Path,
    grep: bool,
    args: Value,
    policy: Option<SandboxPolicy>,
) -> ToolOutput {
    let name = if grep { "grep" } else { "glob" };
    let tools = core_tools_with_sandbox_policy(policy);
    let tool = tools.iter().find(|t| t.spec().name == name).unwrap();
    let ctx = ToolCtx {
        caller_env: None,
        workspace: workspace.to_owned(),
        run: RunPolicy::HOST,
        session_uid: None,
    };
    tool.call(args, &ctx).await
}

fn put(root: &Path, path: &str, text: impl AsRef<[u8]>) {
    let target = root.join(path);
    fs::create_dir_all(target.parent().unwrap()).unwrap();
    fs::write(target, text).unwrap();
}

async fn output(root: &Path, grep: bool, args: Value) -> String {
    let out = call(root, grep, args, None).await;
    assert!(!out.is_error, "{}", out.content);
    out.content
}

fn page_end(output: &str, noun: &str, total: usize, action: &str) -> usize {
    let footer = output.lines().last().unwrap();
    let end: usize = footer
        .strip_prefix(&format!("[Showing {noun} 1-"))
        .unwrap()
        .split_once(' ')
        .unwrap()
        .0
        .parse()
        .unwrap();
    assert_eq!(
        footer,
        format!(
            "[Showing {noun} 1-{end} of {total}. Pass offset={} to {action} more.]",
            end + 1
        )
    );
    assert_eq!(output.lines().count(), end + 1);
    end
}

#[tokio::test]
async fn glob_syntax_visibility_sorting_and_pagination() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    for path in [
        "z/q.rs",
        "d/deep/b7.toml",
        "d/a9.rs",
        "d/c0.rs",
        "d/a.json",
        "A.rs",
        ".hidden/x.rs",
        ".git/a.rs",
        "d/.GiT/case.rs",
    ] {
        put(root, path, "");
    }
    for (pattern, expected) in [
        ("[ab]?.{rs,toml}", "d/a9.rs\nd/deep/b7.toml"),
        ("./d/**/[!c]?.{rs,toml}", "d/a9.rs\nd/deep/b7.toml"),
        ("d/*.rs", "d/a9.rs\nd/c0.rs"),
        ("d/**", "d/a.json\nd/a9.rs\nd/c0.rs\nd/deep/b7.toml"),
        ("*.rs", "A.rs\nd/a9.rs\nd/c0.rs\nz/q.rs"),
    ] {
        assert_eq!(
            output(root, false, json!({ "pattern": pattern })).await,
            expected
        );
    }
    assert_eq!(
        output(
            root,
            false,
            json!({ "pattern": "*.rs", "include_hidden": true, "offset": 2, "limit": 2 })
        )
        .await,
        "A.rs\nd/a9.rs\n[Showing paths 2-3 of 5. Pass offset=4 to list more.]"
    );
    for path in [".git", "d/.GiT"] {
        assert_eq!(
            output(
                root,
                false,
                json!({ "pattern": "*.rs", "path": path, "include_hidden": true })
            )
            .await,
            "No files matched."
        );
    }

    for i in 0..200 {
        put(root, &format!("bulk/{i:03}{}.txt", "a".repeat(195)), "");
    }
    let page = output(root, false, json!({ "pattern": "*.txt" })).await;
    assert!(page.len() <= 32 * 1024);
    let end = page_end(&page, "paths", 200, "list");
    let next = output(
        root,
        false,
        json!({ "pattern": "*.txt", "offset": end + 1, "limit": 1 }),
    )
    .await;
    assert!(next.starts_with(&format!("bulk/{end:03}")));
    for args in [
        json!({ "pattern": "a", "unknown": true }),
        json!({ "pattern": "a", "limit": null }),
        json!({ "pattern": "a", "offset": 0 }),
        json!({ "pattern": "a", "include_hidden": "true" }),
        json!({ "pattern": "a", "literal": true }),
        json!({ "pattern": "" }),
        json!(["a"]),
    ] {
        assert!(
            call(root, false, args.clone(), None).await.is_error,
            "{args}"
        );
    }
}

#[tokio::test]
async fn grep_modes_context_utf8_binary_and_output_budgets() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    put(
        root,
        "src/a.txt",
        "before\nHIT.\nbetween\nhit.\nafter\ngap1\ngap2\nlast before\nhit.\nlast after\n",
    );
    put(root, "src/b.txt", "not here\nhit.\n");
    put(root, "src/binary.txt", b"hit.\n\0rest");
    put(root, "src/large.txt", b"hit.");
    fs::OpenOptions::new()
        .write(true)
        .open(root.join("src/large.txt"))
        .unwrap()
        .set_len((FILE_BYTES + 1) as u64)
        .unwrap();
    put(root, "src/c.txt", "hitX\n");
    let base = json!({ "pattern": "hit.", "literal": true, "case_insensitive": true, "glob": "*.txt", "path": "src" });
    for (mode, expected) in [
        ("files_with_matches", "src/a.txt\nsrc/b.txt"),
        ("count", "src/a.txt:3\nsrc/b.txt:1"),
    ] {
        let mut query = base.clone();
        query["output_mode"] = json!(mode);
        assert_eq!(output(root, true, query).await, expected);
    }
    assert_eq!(
        output(root, true, json!({ "pattern": "hit\\.", "case_insensitive": true, "path": "src/a.txt", "context": 1 })).await,
        "src/a.txt-1-before\nsrc/a.txt:2:HIT.\nsrc/a.txt-3-between\nsrc/a.txt:4:hit.\nsrc/a.txt-5-after\n--\nsrc/a.txt-8-last before\nsrc/a.txt:9:hit.\nsrc/a.txt-10-last after"
    );
    let long = format!("hit{}中rest", "x".repeat(496));
    put(root, "utf8.txt", format!("{long}\n").repeat(150));
    let cut = output(
        root,
        true,
        json!({ "pattern": "hit", "path": "utf8.txt", "limit": 1 }),
    )
    .await;
    assert_eq!(
        cut.lines().next().unwrap(),
        format!("utf8.txt:1:{}... [line truncated]", &long[..499])
    );
    let mut ends = Vec::new();
    for (limit, cap) in [(None, 32), (Some(500), 64)] {
        let mut query = json!({ "pattern": "hit", "path": "utf8.txt" });
        if let Some(limit) = limit {
            query["limit"] = json!(limit);
        }
        let page = output(root, true, query).await;
        assert!(page.len() <= cap * 1024);
        ends.push(page_end(&page, "matches", 150, "read"));
    }
    assert!(ends[0] < ends[1] && ends[1] < 150);
    for args in [
        json!({ "pattern": "hit", "context": 6 }),
        json!({ "pattern": "hit", "output_mode": "invalid" }),
        json!({ "pattern": "hit", "limit": 0 }),
        json!({ "pattern": "\\b(" }),
    ] {
        assert!(
            call(root, true, args.clone(), None).await.is_error,
            "{args}"
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn search_refuses_escapes_denied_paths_and_fifo() {
    use std::ffi::CString;
    use std::os::unix::{ffi::OsStrExt, fs::symlink};

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("workspace");
    put(&root, "allowed.txt", "hit");
    put(&root, ".ssh/key.txt", "hit");
    put(dir.path(), "outside.txt", "hit");
    symlink(dir.path().join("outside.txt"), root.join("escape.txt")).unwrap();
    symlink(dir.path(), root.join("escape-dir")).unwrap();
    symlink(root.join(".ssh/key.txt"), root.join("denied-link.txt")).unwrap();
    symlink(root.join("allowed.txt"), root.join("allowed-link.txt")).unwrap();
    let fifo = CString::new(root.join("pipe.txt").as_os_str().as_bytes()).unwrap();
    // No writer opens the FIFO.
    assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
    let mut policy = SandboxPolicy::workspace_write(root.to_str().unwrap());
    policy
        .denied_read_paths
        .push(root.join(".ssh").to_str().unwrap().to_owned());
    for (grep, pattern, expected) in [
        (false, "*.txt", "allowed-link.txt\nallowed.txt"),
        (true, "hit", "allowed-link.txt:1:hit\nallowed.txt:1:hit"),
    ] {
        let out = call(
            &root,
            grep,
            json!({ "pattern": pattern, "include_hidden": true }),
            Some(policy.clone()),
        )
        .await;
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(out.content, expected);
        for path in ["..", "escape-dir", "escape.txt", ".ssh", "denied-link.txt"] {
            let out = call(
                &root,
                grep,
                json!({ "pattern": pattern, "path": path }),
                Some(policy.clone()),
            )
            .await;
            assert!(
                out.is_error && out.sandbox.is_some(),
                "{path}: {}",
                out.content
            );
        }
        if let Some(home) = std::env::var_os("HOME") {
            let out = call(
                Path::new(&home),
                grep,
                json!({ "pattern": pattern, "path": ".ssh" }),
                None,
            )
            .await;
            assert!(
                out.is_error && out.content.contains("denied by sandbox policy"),
                "{}",
                out.content
            );
        }
    }
    assert_eq!(
        output(&root, true, json!({ "pattern": "hit", "path": "pipe.txt" })).await,
        "No matches found."
    );
}

#[tokio::test]
async fn git_ignores_untracked_files_and_fallback_walk_prunes_generated_dirs() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    for path in [
        "src/sub/keep.txt",
        "src/hidden.tmp",
        "src/tracked.tmp",
        "src/target/skip.txt",
        "src/node_modules/skip.txt",
    ] {
        put(root, path, "hit");
    }
    put(root, ".gitignore", "*.tmp\ntarget/\nnode_modules/\n");
    let args = json!({ "pattern": "*", "path": "src" });
    assert_eq!(
        output(root, false, args.clone()).await,
        "src/hidden.tmp\nsrc/sub/keep.txt\nsrc/tracked.tmp"
    );
    for command in [vec!["init", "-q"], vec!["add", "-f", "src/tracked.tmp"]] {
        assert!(
            Command::new("git")
                .current_dir(root)
                .args(command)
                .status()
                .unwrap()
                .success()
        );
    }
    assert_eq!(
        output(root, false, args).await,
        "src/sub/keep.txt\nsrc/tracked.tmp"
    );
    assert_eq!(
        output(
            root,
            true,
            json!({ "pattern": "hit", "path": "src", "output_mode": "files_with_matches" })
        )
        .await,
        "src/sub/keep.txt\nsrc/tracked.tmp"
    );
}

#[tokio::test]
async fn search_paths_can_be_read_without_rewriting() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("workspace");
    let other = dir.path().join("other");
    put(&root, "src/sub/a.txt", "workspace hit");
    put(&other, "sub/b.txt", "other hit");
    let other = other.canonicalize().unwrap();
    let mut policy = SandboxPolicy::workspace_write(root.to_str().unwrap());
    policy.additional_writable_roots.push(display_path(&other));
    let tools = core_tools_with_sandbox_policy(Some(policy.clone()));
    let read = tools.iter().find(|t| t.spec().name == "read").unwrap();
    let ctx = ToolCtx {
        caller_env: None,
        workspace: root.clone(),
        run: RunPolicy::HOST,
        session_uid: None,
    };
    for (search_root, file, expected, text) in [
        (
            "src".to_owned(),
            "src/sub/a.txt".to_owned(),
            "src/sub/a.txt".to_owned(),
            "workspace hit",
        ),
        (
            display_path(&other),
            display_path(&other.join("sub/b.txt")),
            display_path(&other.join("sub/b.txt")),
            "other hit",
        ),
    ] {
        for (grep, args) in [
            (false, json!({"pattern": "sub/*.txt", "path": search_root})),
            (
                true,
                json!({"pattern": "hit", "glob": "sub/*.txt", "path": search_root, "output_mode": "files_with_matches"}),
            ),
            (
                true,
                json!({"pattern": "hit", "path": file, "output_mode": "files_with_matches"}),
            ),
        ] {
            let out = call(&root, grep, args, Some(policy.clone())).await;
            assert!(!out.is_error, "{}", out.content);
            assert_eq!(out.content, expected);
            let opened = read.call(json!({"path": out.content}), &ctx).await;
            assert!(!opened.is_error, "{}", opened.content);
            assert_eq!(opened.content, text);
        }
    }
}
