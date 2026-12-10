//! Static layering checks. They read source files, so they hold on every platform.

use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn rust_files(dir: &Path) -> Vec<(PathBuf, String)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display())) {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                let text = fs::read_to_string(&path).unwrap();
                out.push((path, text));
            }
        }
    }
    assert!(!out.is_empty(), "no sources under {}", dir.display());
    out
}

/// Splits source text into lower case words at non-identifier characters, `_` and camel case.
fn words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut prev_lower = false;
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            if ch.is_ascii_uppercase() && prev_lower && !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            prev_lower = ch.is_ascii_lowercase() || ch.is_ascii_digit();
            cur.push(ch.to_ascii_lowercase());
        } else {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            prev_lower = false;
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

#[test]
fn kernel_and_ext_never_reference_front_ends_or_http() {
    for dir in ["src/kernel", "src/ext"] {
        for (path, text) in rust_files(&root().join(dir)) {
            for banned in ["crate::front", "front::", "axum", "reqwest", "hyper"] {
                assert!(
                    !text.contains(banned),
                    "{} references {banned}",
                    path.display()
                );
            }
        }
    }
}

#[test]
fn proto_has_no_transport_words() {
    for (path, text) in rust_files(&root().join("../vf-harness-proto/src")) {
        for word in words(&text) {
            assert!(
                word != "acp" && word != "sse",
                "{} contains the word {word}",
                path.display()
            );
        }
    }
    assert_eq!(
        words("SseEvent acp_frame AcpX"),
        ["sse", "event", "acp", "frame", "acp", "x"]
    );
}

#[test]
fn no_child_inherits_stdio_and_library_never_prints_to_stdout() {
    for (path, text) in rust_files(&root().join("src")) {
        assert!(
            !text.contains("Stdio::inherit"),
            "{} lets a child inherit stdio",
            path.display()
        );
        if path.ends_with("main.rs") {
            continue;
        }
        for line in text.lines() {
            let prints = (line.contains("println!") && !line.contains("eprintln!"))
                || (line.contains("print!(") && !line.contains("eprint!("));
            assert!(!prints, "{} writes to stdout: {line}", path.display());
        }
    }
}

#[test]
fn secret_has_no_serialize_debug_or_display() {
    let text = fs::read_to_string(root().join("src/kernel/secret.rs")).unwrap();
    assert!(!text.contains("derive("), "Secret must not derive traits");
    let impls: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("impl") && l.contains("for Secret"))
        .collect();
    assert_eq!(impls, ["impl Drop for Secret {"]);
}
