//! Static layering checks. They read source files, so they hold on every platform.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use syn::visit::{self, Visit};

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

/// Words that wait on the wall clock: thread and timer sleeps and the shell `sleep` command.
const WAITS: [&str; 5] = [
    "sleep",
    "sleep_until",
    "usleep",
    "nanosleep",
    "park_timeout",
];

/// Splits text at characters that cannot appear in an identifier.
fn idents(text: &str) -> impl Iterator<Item = &str> {
    text.split(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
        .filter(|word| !word.is_empty())
}

fn is_test(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|attr| {
        let path = attr.path();
        if path.is_ident("cfg") {
            let tokens = attr
                .meta
                .require_list()
                .map_or_else(|_| String::new(), |list| list.tokens.to_string());
            let words: Vec<&str> = idents(&tokens).collect();
            words.contains(&"test") && !words.contains(&"not")
        } else {
            path.segments
                .last()
                .is_some_and(|last| last.ident == "test")
        }
    })
}

/// Whether a test function runs on the paused tokio clock, where timers only move when the
/// runtime has nothing else to do.
fn is_paused(attrs: &[syn::Attribute], block: &syn::Block) -> bool {
    struct Pause(bool);
    impl<'ast> Visit<'ast> for Pause {
        fn visit_path(&mut self, path: &'ast syn::Path) {
            let names: Vec<String> = path.segments.iter().map(|s| s.ident.to_string()).collect();
            self.0 |= names.ends_with(&["time".to_owned(), "pause".to_owned()]);
            visit::visit_path(self, path);
        }
    }
    let attribute = attrs.iter().any(|attr| {
        attr.meta.require_list().is_ok_and(|list| {
            list.tokens
                .to_string()
                .replace(' ', "")
                .contains("start_paused=true")
        })
    });
    let mut pause = Pause(false);
    pause.visit_block(block);
    attribute || pause.0
}

/// Finds wall clock waits in test code: `tests/` files, items under `#[cfg(test)]` and test
/// functions. A tokio timer is allowed only on the paused clock.
struct ClockScan {
    test: usize,
    paused: usize,
    use_prefix: Vec<String>,
    found: Vec<String>,
    test_modules: Vec<(Vec<syn::Attribute>, String)>,
}

impl ClockScan {
    fn check(&mut self, text: &str, what: &str) {
        if self.test == 0 {
            return;
        }
        let words: Vec<&str> = idents(text).collect();
        for (at, word) in words.iter().enumerate() {
            if !WAITS.contains(word) {
                continue;
            }
            let before = at.checked_sub(1).map(|at| words[at]);
            let timer = matches!(*word, "sleep" | "sleep_until")
                && before != Some("thread")
                && (matches!(what, "path" | "use") || before == Some("time"));
            if !(timer && self.paused > 0) {
                self.found.push(format!("{what} `{text}`"));
                return;
            }
        }
    }

    fn scoped(&mut self, test: bool, paused: bool, walk: impl FnOnce(&mut Self)) {
        self.test += usize::from(test);
        self.paused += usize::from(paused);
        walk(self);
        self.test -= usize::from(test);
        self.paused -= usize::from(paused);
    }
}

impl<'ast> Visit<'ast> for ClockScan {
    /// Doc comments and attribute arguments are not code.
    fn visit_attribute(&mut self, _: &'ast syn::Attribute) {}

    fn visit_item_mod(&mut self, item: &'ast syn::ItemMod) {
        let test = is_test(&item.attrs);
        if item.content.is_none() && (test || self.test > 0) {
            self.test_modules
                .push((item.attrs.clone(), item.ident.to_string()));
        }
        self.scoped(test, false, |scan| visit::visit_item_mod(scan, item));
    }

    fn visit_item_fn(&mut self, item: &'ast syn::ItemFn) {
        let paused = is_paused(&item.attrs, &item.block);
        self.scoped(is_test(&item.attrs), paused, |scan| {
            visit::visit_item_fn(scan, item)
        });
    }

    fn visit_impl_item_fn(&mut self, item: &'ast syn::ImplItemFn) {
        let paused = is_paused(&item.attrs, &item.block);
        self.scoped(is_test(&item.attrs), paused, |scan| {
            visit::visit_impl_item_fn(scan, item)
        });
    }

    fn visit_item_impl(&mut self, item: &'ast syn::ItemImpl) {
        self.scoped(is_test(&item.attrs), false, |scan| {
            visit::visit_item_impl(scan, item)
        });
    }

    fn visit_item_const(&mut self, item: &'ast syn::ItemConst) {
        self.scoped(is_test(&item.attrs), false, |scan| {
            visit::visit_item_const(scan, item)
        });
    }

    fn visit_item_static(&mut self, item: &'ast syn::ItemStatic) {
        self.scoped(is_test(&item.attrs), false, |scan| {
            visit::visit_item_static(scan, item)
        });
    }

    fn visit_path(&mut self, path: &'ast syn::Path) {
        let names: Vec<String> = path.segments.iter().map(|s| s.ident.to_string()).collect();
        self.check(&names.join("::"), "path");
        visit::visit_path(self, path);
    }

    fn visit_use_tree(&mut self, tree: &'ast syn::UseTree) {
        match tree {
            syn::UseTree::Path(path) => {
                self.use_prefix.push(path.ident.to_string());
                self.visit_use_tree(&path.tree);
                self.use_prefix.pop();
            }
            syn::UseTree::Name(name) => {
                self.use_prefix.push(name.ident.to_string());
                let full = self.use_prefix.join("::");
                self.check(&full, "use");
                self.use_prefix.pop();
            }
            syn::UseTree::Rename(rename) => {
                self.use_prefix.push(rename.ident.to_string());
                let full = self.use_prefix.join("::");
                self.check(&full, "use");
                self.use_prefix.pop();
            }
            syn::UseTree::Group(group) => {
                for item in &group.items {
                    self.visit_use_tree(item);
                }
            }
            syn::UseTree::Glob(_) => {}
        }
    }

    fn visit_lit_str(&mut self, lit: &'ast syn::LitStr) {
        self.check(&lit.value(), "string");
    }

    fn visit_lit_byte_str(&mut self, lit: &'ast syn::LitByteStr) {
        let bytes = lit.value();
        let text = String::from_utf8_lossy(&bytes);
        self.check(&text, "byte string");
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        self.check(&mac.tokens.to_string(), "macro");
        visit::visit_macro(self, mac);
    }
}

/// Scans one file and returns its findings and the files of its out of line test modules.
fn clock_waits(
    path: &Path,
    file: &syn::File,
    whole_file_is_test: bool,
) -> (Vec<String>, Vec<PathBuf>) {
    let mut scan = ClockScan {
        test: usize::from(whole_file_is_test || is_test(&file.attrs)),
        paused: 0,
        use_prefix: Vec::new(),
        found: Vec::new(),
        test_modules: Vec::new(),
    };
    scan.visit_file(file);
    let dir = match path.file_stem().and_then(|stem| stem.to_str()) {
        Some("mod" | "lib" | "main") | None => path.parent().unwrap().to_path_buf(),
        Some(stem) => path.parent().unwrap().join(stem),
    };
    let modules = scan
        .test_modules
        .iter()
        .map(|(attrs, name)| {
            let explicit = attrs.iter().find_map(|attr| match &attr.meta {
                syn::Meta::NameValue(pair) if pair.path.is_ident("path") => match &pair.value {
                    syn::Expr::Lit(syn::ExprLit {
                        lit: syn::Lit::Str(lit),
                        ..
                    }) => Some(path.parent().unwrap().join(lit.value())),
                    _ => None,
                },
                _ => None,
            });
            explicit.unwrap_or_else(|| {
                let file = dir.join(format!("{name}.rs"));
                if file.is_file() {
                    file
                } else {
                    dir.join(name).join("mod.rs")
                }
            })
        })
        .collect();
    let found = scan
        .found
        .into_iter()
        .map(|finding| format!("{}: {finding}", path.display()))
        .collect();
    (found, modules)
}

fn may_hold_clock_wait_or_mod(text: &str) -> bool {
    text.contains("sleep")
        || text.contains("park_timeout")
        || text.lines().any(|line| {
            let line = line.split("//").next().unwrap_or("").trim();
            line.contains("mod ") && line.ends_with(';')
        })
}

#[test]
fn tests_never_wait_on_the_wall_clock() {
    let mut found = Vec::new();
    let mut scanned = 0;
    let repo = root().join("../..");
    let crates = [
        root(),
        root().join("../vf-harness-proto"),
        repo.join("web/crates/vf-web"),
        repo.join("web/crates/vf-gpui"),
    ];
    for krate in crates {
        let mut sources = rust_files(&krate.join("src"));
        let tests = krate.join("tests");
        let mut test_files: BTreeSet<PathBuf> = if tests.is_dir() {
            let all = rust_files(&tests);
            let paths = all.iter().map(|(path, _)| path.clone()).collect();
            sources.extend(all);
            paths
        } else {
            BTreeSet::new()
        };
        // This file names the waits it looks for.
        sources.retain(|(path, _)| !path.ends_with("tests/architecture.rs"));
        scanned += sources.len();
        // Only a file that names a wait can hold one, and only a file with a `mod name;` line can
        // name a test module in another file, so the others need no parse.
        let files: Vec<(PathBuf, syn::File)> = sources
            .into_iter()
            .filter(|(_, text)| may_hold_clock_wait_or_mod(text))
            .map(|(path, text)| {
                let file = syn::parse_file(&text)
                    .unwrap_or_else(|err| panic!("parse {}: {err}", path.display()));
                (path, file)
            })
            .collect();
        // A test module can name further test modules, so scan until the set stops growing.
        loop {
            let known = test_files.len();
            let mut waits = Vec::new();
            for (path, file) in &files {
                let (file_waits, modules) = clock_waits(path, file, test_files.contains(path));
                waits.extend(file_waits);
                test_files.extend(modules);
            }
            if test_files.len() == known {
                found.extend(waits);
                break;
            }
        }
    }
    assert!(scanned > 100, "scanned only {scanned} files");
    assert!(
        found.is_empty(),
        "tests must wait on events, never on the wall clock:\n{}",
        found.join("\n")
    );
}

/// Top-level JS E2E helper functions allowed to call `delay(...)` or `setTimeout(...)` for
/// polling backoff (`until`) or process/CDP lifecycle timeout guards.
const ALLOWED_JS_TIMER_HELPERS: [&str; 5] = [
    "until",
    "stop",
    "closeChrome",
    "launch",
    "connectCdp",
];

fn js_top_level_fn_name(line: &str) -> Option<&str> {
    let trimmed = line.strip_prefix("export ").unwrap_or(line);
    let trimmed = trimmed.strip_prefix("async ").unwrap_or(trimmed);
    let rest = trimmed.strip_prefix("function ")?;
    let name = rest
        .split(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
        .next()?;
    (!name.is_empty()).then_some(name)
}

fn has_shell_sleep(code: &str) -> bool {
    let bytes = code.as_bytes();
    for (idx, _) in code.match_indices("sleep") {
        let prev_ok = idx == 0
            || !(bytes[idx - 1].is_ascii_alphanumeric() || bytes[idx - 1] == b'_');
        let rest = &code[idx + "sleep".len()..];
        let next_ws = rest.starts_with(' ') || rest.starts_with('\t');
        if prev_ok && next_ws {
            let after_ws = rest.trim_start_matches([' ', '\t']);
            if after_ws.starts_with(|ch: char| ch.is_ascii_digit()) {
                return true;
            }
        }
    }
    idents(code).any(|word| matches!(word, "usleep" | "nanosleep"))
}

fn has_call(code: &str, name: &str) -> bool {
    let bytes = code.as_bytes();
    for (idx, _) in code.match_indices(name) {
        let prev_ok = idx == 0
            || !(bytes[idx - 1].is_ascii_alphanumeric()
                || bytes[idx - 1] == b'_'
                || bytes[idx - 1] == b'.');
        let after = code[idx + name.len()..].trim_start();
        if prev_ok && after.starts_with('(') {
            return true;
        }
    }
    false
}

/// Returns `(code_without_line_comment, brace_delta)` ignoring `//` and braces inside string
/// literals.
fn scan_js_line(raw: &str) -> (String, i32) {
    let mut code = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut brace_delta: i32 = 0;
    while let Some(ch) = chars.next() {
        if let Some(q) = quote {
            code.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        if ch == '/' && chars.peek() == Some(&'/') {
            break;
        }
        code.push(ch);
        match ch {
            '\'' | '"' | '`' => quote = Some(ch),
            '{' => brace_delta += 1,
            '}' => brace_delta -= 1,
            _ => {}
        }
    }
    (code, brace_delta)
}

/// Scans a browser E2E script for shell `sleep <N>`, `setInterval`, or behavioral `delay(...)` /
/// `setTimeout(...)` outside the named poller and process/CDP timeout helpers.
fn js_e2e_clock_waits(path: &Path, text: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut current_fn: Option<String> = None;
    let mut brace_depth: i32 = 0;
    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let (code, brace_delta) = scan_js_line(raw_line);
        let trimmed = code.trim();
        if brace_depth == 0 {
            if let Some(name) = js_top_level_fn_name(trimmed) {
                current_fn = Some(name.to_owned());
            } else if !trimmed.is_empty() && !trimmed.starts_with("import ") {
                current_fn = None;
            }
        }
        if has_shell_sleep(&code) {
            found.push(format!(
                "{}:{line_no}: shell sleep `{trimmed}`",
                path.display()
            ));
        }
        if has_call(&code, "setInterval") {
            found.push(format!(
                "{}:{line_no}: setInterval `{trimmed}`",
                path.display()
            ));
        }
        let is_import = trimmed.starts_with("import ");
        let in_allowed = current_fn
            .as_deref()
            .is_some_and(|name| ALLOWED_JS_TIMER_HELPERS.contains(&name));
        if !is_import && !in_allowed && (has_call(&code, "delay") || has_call(&code, "setTimeout"))
        {
            found.push(format!(
                "{}:{line_no}: wall-clock wait outside allowed helpers `{trimmed}`",
                path.display()
            ));
        }
        brace_depth = (brace_depth + brace_delta).max(0);
        if brace_depth == 0 && brace_delta < 0 {
            current_fn = None;
        }
    }
    found
}

#[test]
fn js_e2e_tests_never_wait_on_the_wall_clock() {
    let repo = root().join("../..");
    let scripts = [
        "tools/harness_web_e2e.mjs",
        "tools/harness_interaction_e2e.mjs",
        "tools/capture_visual_fixtures.mjs",
        "web/harness_slash_e2e.mjs",
    ];
    let mut found = Vec::new();
    for rel in scripts {
        let path = repo.join(rel);
        let text = fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
        found.extend(js_e2e_clock_waits(&path, &text));
    }
    assert!(
        found.is_empty(),
        "browser E2E scripts must not wait on the wall clock:\n{}",
        found.join("\n")
    );
}

#[test]
fn js_e2e_clock_scan_rejects_wall_clock_waits() {
    let sample = r#"
import { setTimeout as delay } from "node:timers/promises";

async function until(description, probe) {
  await delay(40);
}

async function stop(info) {
  if (!await Promise.race([info.finished, delay(2000, false, { ref: false })])) {}
}

async function testFlow() {
  await delay(200);
  await new Promise(resolve => setTimeout(resolve, 100));
  const timer = setInterval(() => {}, 50);
  run("sleep 5");
}
"#;
    let found = js_e2e_clock_waits(Path::new("fixture.mjs"), sample);
    assert_eq!(found.len(), 4, "{found:#?}");
    assert!(found.iter().any(|item| item.contains("delay(200)")));
    assert!(found.iter().any(|item| item.contains("setTimeout(resolve, 100)")));
    assert!(found.iter().any(|item| item.contains("setInterval")));
    assert!(found.iter().any(|item| item.contains("shell sleep")));
}

#[test]
fn clock_scan_finds_each_kind_of_wait() {
    let source = r#"
        fn production() { std::thread::sleep(D); }
        #[cfg(test)]
        mod tests {
            fn thread() { std::thread::sleep(D); }
            #[tokio::test]
            async fn timer() { tokio::time::sleep(D).await; }
            #[test]
            fn shell() { run("sleep 5"); }
            #[test]
            fn shell_bytes() { run(b"sleep 5"); }
            #[test]
            fn in_macro() { assert!(done(), "{:?}", tokio::time::sleep_until(at)); }
            #[tokio::test(start_paused = true)]
            async fn paused() { tokio::time::sleep(D).await; std::thread::sleep(D); }
            #[tokio::test(start_paused = true)]
            async fn paused_bare_import() { use std::thread::sleep; sleep(D); }
            #[tokio::test]
            async fn paused_in_body() { tokio::time::pause(); tokio::time::sleep(D).await; }
        }
        #[cfg(test)]
        mod out_of_line; // comment
    "#;
    let path = root().join("src/fixture.rs");
    let parse = |text: &str| syn::parse_file(text).unwrap();
    let (found, modules) = clock_waits(&path, &parse(source), false);
    assert_eq!(found.len(), 7, "{found:#?}");
    assert_eq!(modules, [root().join("src/fixture/out_of_line/mod.rs")]);
    assert!(may_hold_clock_wait_or_mod("mod out_of_line; // comment"));
    let helper = parse("fn helper() { std::thread::park_timeout(D); }");
    let (found, _) = clock_waits(&path, &helper, true);
    assert_eq!(found.len(), 1);
}
