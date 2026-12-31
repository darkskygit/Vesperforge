//! Static layering checks. They read source files, so they hold on every platform.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use syn::parse::ParseStream;
use syn::visit::{self, Visit};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn craft_ratchet_e2e_wait_frames() {
    const MAX_WAIT_FRAMES_CALLS: usize = 35;
    let count = include_str!("../../../tools/harness_interaction_e2e.mjs")
        .matches("waitFrames(")
        .count();
    assert!(
        count <= MAX_WAIT_FRAMES_CALLS,
        "tools/harness_interaction_e2e.mjs has {count} waitFrames calls, limit is {MAX_WAIT_FRAMES_CALLS}. Use waitIdleFrames or a layout-settled predicate instead."
    );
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

/// Returns whether `text` sets an owner execute bit through `from_mode(0o...)`.
fn sets_executable_mode(text: &str) -> bool {
    text.split("from_mode(0o").skip(1).any(|rest| {
        let digits: String = rest.chars().take_while(|c| c.is_digit(8)).collect();
        digits.len() >= 3 && digits.as_bytes()[digits.len() - 3] & 1 == 1
    })
}

/// A file that the test process writes and then marks executable stays open in children that other
/// test threads fork, and running it fails with `ETXTBSY` on Linux. `support::write_executable`
/// writes such files through a child process instead.
#[test]
fn integration_tests_write_executables_through_support() {
    assert!(sets_executable_mode("Permissions::from_mode(0o755)"));
    assert!(sets_executable_mode("Permissions::from_mode(0o100)"));
    assert!(!sets_executable_mode("Permissions::from_mode(0o644)"));
    assert!(!sets_executable_mode("Permissions::from_mode(0o400)"));
    let tests = root().join("tests");
    for (path, text) in rust_files(&tests) {
        if path.starts_with(tests.join("support")) || path.ends_with("architecture.rs") {
            continue;
        }
        assert!(
            !sets_executable_mode(&text),
            "{} marks a file executable, use support::write_executable",
            path.display()
        );
    }
}

/// Compares, in each function, the test processes it starts with the checks that such a process ran its test.
#[derive(Default)]
struct ChildScan { spawns: usize, asserts: usize, calls: usize, unchecked: Vec<String> }

impl ChildScan {
    fn check_fn(&mut self, name: &syn::Ident, walk: impl FnOnce(&mut Self)) {
        let outer = std::mem::take(self);
        walk(self);
        let inner = std::mem::replace(self, outer);
        let missing = inner.spawns > inner.asserts + inner.calls || name == "assert_child_passed" && inner.asserts == 0;
        self.unchecked.extend(inner.unchecked.into_iter().chain(missing.then(|| name.to_string())));
    }
}

impl<'ast> Visit<'ast> for ChildScan {
    fn visit_attribute(&mut self, _: &'ast syn::Attribute) {}
    fn visit_item_fn(&mut self, item: &'ast syn::ItemFn) { self.check_fn(&item.sig.ident, |scan| visit::visit_item_fn(scan, item)); }
    fn visit_impl_item_fn(&mut self, item: &'ast syn::ImplItemFn) { self.check_fn(&item.sig.ident, |scan| visit::visit_impl_item_fn(scan, item)); }
    fn visit_trait_item_fn(&mut self, item: &'ast syn::TraitItemFn) { self.check_fn(&item.sig.ident, |scan| visit::visit_trait_item_fn(scan, item)); }
    fn visit_path(&mut self, path: &'ast syn::Path) {
        let name = &path.segments.last().unwrap().ident;
        self.spawns += usize::from(name == "current_exe");
        self.calls += usize::from(name == "assert_child_passed");
        visit::visit_path(self, path);
    }

    /// A local with the name of the check, or another name for either function, can hide a missing check.
    fn visit_pat_ident(&mut self, pat: &'ast syn::PatIdent) {
        if pat.ident == "assert_child_passed" { self.unchecked.push(pat.ident.to_string()); }
        visit::visit_pat_ident(self, pat);
    }
    fn visit_use_rename(&mut self, name: &'ast syn::UseRename) {
        if name.ident == "current_exe" || name.rename == "assert_child_passed" { self.unchecked.push(name.ident.to_string()); }
    }
    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        let (name, text) = (&mac.path.segments.last().unwrap().ident, mac.tokens.to_string());
        self.asserts += usize::from(name.to_string().starts_with("assert") && text.contains("\"1 passed\""));
        match mac.parse_body_with(syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated) {
            Ok(args) => args.iter().for_each(|arg| self.visit_expr(arg)),
            Err(_) => self.spawns += idents(&text).filter(|word| *word == "current_exe").count(),
        }
    }
}

fn unchecked_children(text: &str) -> Vec<String> {
    let mut scan = ChildScan::default();
    scan.visit_file(&syn::parse_file(text).unwrap());
    scan.unchecked.extend((scan.spawns > scan.asserts + scan.calls).then(|| "<file>".into()));
    scan.unchecked
}

/// A test process that matches no test name also exits with success, so its exit status proves nothing.
#[test]
fn integration_tests_check_that_a_child_process_ran_its_test() {
    for (text, expected) in [
        ("fn a() { run(current_exe()); assert!(ok); }", vec!["a"]),
        ("fn a() { run(current_exe()); assert!(out.contains(\"1 passed\")); }", vec![]),
        ("mod m { fn a() { run(std::env::current_exe()); super::assert_child_passed(&out); } }", vec![]),
        ("fn a() { run(current_exe()); run(current_exe()); assert_child_passed(&out); }", vec!["a"]),
        ("fn a() { run(current_exe()); } fn b() { assert_child_passed(&out); }", vec!["a"]),
        ("fn assert_child_passed(out: &Output) { assert!(out.status.success()); self::assert_child_passed(out); }", vec!["assert_child_passed"]),
        ("impl Global { fn home() { run(current_exe()); } }", vec!["home"]),
        ("trait T { fn a() { run(current_exe()); } }", vec!["a"]),
        ("static EXE: Lazy = Lazy::new(|| current_exe());", vec!["<file>"]),
        ("fn a() { assert!(run(current_exe()).success()); } fn b() { println!(\"current_exe\"); } fn c() { vec![current_exe(); 2]; }", vec!["a", "c"]),
        ("fn a() { let assert_child_passed = |_| (); run(current_exe()); assert_child_passed(&out); }", vec!["assert_child_passed"]),
        ("use std::env::current_exe as exe; use other::check as assert_child_passed;", vec!["current_exe", "check"]),
    ] {
        assert_eq!(unchecked_children(text), expected, "{text}");
    }
    let mut files = rust_files(&root().join("tests"));
    files.retain(|(path, text)| !path.ends_with("architecture.rs") && text.contains("current_exe"));
    assert!(!files.is_empty());
    for (path, text) in files {
        let unchecked = unchecked_children(&text);
        assert!(unchecked.is_empty(), "{}: {unchecked:?} must pass the child output to assert_child_passed", path.display());
    }
}

#[derive(Default)]
struct TransportWordScan {
    found: Vec<String>,
}

impl TransportWordScan {
    fn check(&mut self, text: &str) {
        for word in words(text) {
            if word == "acp" || word == "sse" {
                self.found.push(word);
            }
        }
    }
}

impl<'ast> Visit<'ast> for TransportWordScan {
    fn visit_attribute(&mut self, attr: &'ast syn::Attribute) {
        if attr.path().is_ident("doc") {
            return;
        }
        if let syn::Meta::List(list) = &attr.meta {
            self.check(&list.tokens.to_string());
        }
        visit::visit_attribute(self, attr);
    }

    fn visit_ident(&mut self, ident: &'ast syn::Ident) {
        self.check(&ident.to_string());
    }

    fn visit_lit_str(&mut self, lit: &'ast syn::LitStr) {
        self.check(&lit.value());
    }

    fn visit_lit_byte_str(&mut self, lit: &'ast syn::LitByteStr) {
        let bytes = lit.value();
        self.check(&String::from_utf8_lossy(&bytes));
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        self.check(&mac.tokens.to_string());
        visit::visit_macro(self, mac);
    }
}

fn transport_words_in_code(text: &str) -> Vec<String> {
    let file = syn::parse_file(text).unwrap();
    let mut scan = TransportWordScan::default();
    scan.visit_file(&file);
    scan.found
}

#[test]
fn proto_has_no_transport_words() {
    for (path, text) in rust_files(&root().join("../vf-harness-proto/src")) {
        let found = transport_words_in_code(&text);
        assert!(
            found.is_empty(),
            "{} contains transport words in code: {found:?}",
            path.display()
        );
    }
    assert_eq!(
        words("SseEvent acp_frame AcpX"),
        ["sse", "event", "acp", "frame", "acp", "x"]
    );
    assert!(transport_words_in_code(
        "//! sse acp\n/// SseEvent acp_frame\n// AcpX\n/* sse */\n#[doc = \"sse acp\"]\nstruct CleanFrame { id: u32 }\n"
    )
    .is_empty());
    assert_eq!(
        transport_words_in_code("struct SseEvent; fn acp_frame() { let _ = \"AcpX\"; }"),
        ["sse", "acp", "acp"]
    );
    assert_eq!(
        transport_words_in_code("#[serde(rename = \"sse\")] struct Wire; #[serde(tag = \"acp\")] enum Frame { A }"),
        ["sse", "acp"]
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
/// functions. A tokio timer is allowed on the paused clock or inside a bounded timeout predicate
/// poll loop, and a thread sleep is allowed only inside a deadline-asserted predicate poll loop.
struct ClockScan {
    test: usize,
    paused: usize,
    in_timeout: usize,
    in_poll_loop: usize,
    in_deadline_poll: usize,
    imported_tokio_timeout: bool,
    use_prefix: Vec<String>,
    found: Vec<String>,
    test_modules: Vec<(Vec<syn::Attribute>, String)>,
}

fn expr_exits_loop(expr: &syn::Expr) -> bool {
    struct ExitScan(bool);
    impl<'ast> Visit<'ast> for ExitScan {
        fn visit_expr_break(&mut self, _: &'ast syn::ExprBreak) {
            self.0 = true;
        }
        fn visit_expr_return(&mut self, _: &'ast syn::ExprReturn) {
            self.0 = true;
        }
    }
    let mut scan = ExitScan(false);
    scan.visit_expr(expr);
    scan.0
}

fn block_has_conditional_exit(block: &syn::Block) -> bool {
    struct IfExitScan(bool);
    impl<'ast> Visit<'ast> for IfExitScan {
        fn visit_expr_if(&mut self, expr: &'ast syn::ExprIf) {
            if expr.then_branch.stmts.iter().any(|s| matches!(s, syn::Stmt::Expr(e, _) if expr_exits_loop(e)))
                || expr.else_branch.as_ref().is_some_and(|(_, e)| expr_exits_loop(e))
            {
                self.0 = true;
            }
            visit::visit_expr_if(self, expr);
        }
    }
    let mut scan = IfExitScan(false);
    scan.visit_block(block);
    scan.0
}

fn block_rebinds_deadline(block: &syn::Block) -> bool {
    struct DeadlineRebind(bool);
    impl<'ast> Visit<'ast> for DeadlineRebind {
        fn visit_pat_ident(&mut self, pat: &'ast syn::PatIdent) {
            if pat.ident == "deadline" {
                self.0 = true;
            }
            visit::visit_pat_ident(self, pat);
        }

        fn visit_expr_assign(&mut self, assign: &'ast syn::ExprAssign) {
            if let syn::Expr::Path(path) = &*assign.left
                && path.path.is_ident("deadline")
            {
                self.0 = true;
            }
            visit::visit_expr_assign(self, assign);
        }
    }
    let mut check = DeadlineRebind(false);
    check.visit_block(block);
    check.0
}

fn block_asserts_deadline(block: &syn::Block) -> bool {
    if block_rebinds_deadline(block) {
        return false;
    }
    struct DeadlineAssert(bool);
    impl<'ast> Visit<'ast> for DeadlineAssert {
        fn visit_macro(&mut self, mac: &'ast syn::Macro) {
            if mac.path.segments.last().is_some_and(|s| s.ident == "assert") {
                let text = mac.tokens.to_string().replace(' ', "");
                if text.contains("Instant::now()<deadline") {
                    self.0 = true;
                }
            }
            visit::visit_macro(self, mac);
        }
    }
    let mut check = DeadlineAssert(false);
    check.visit_block(block);
    check.0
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
            let allowed_timer = (timer && self.paused > 0)
                || (*word == "sleep"
                    && timer
                    && what == "path"
                    && self.in_timeout > 0
                    && self.in_poll_loop > 0);
            let allowed_thread_poll = *word == "sleep"
                && before == Some("thread")
                && what == "path"
                && self.in_deadline_poll > 0;
            if !(allowed_timer || allowed_thread_poll) {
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

    fn visit_expr_call(&mut self, call: &'ast syn::ExprCall) {
        let is_timeout = match &*call.func {
            syn::Expr::Path(path) => {
                let names: Vec<String> = path
                    .path
                    .segments
                    .iter()
                    .map(|s| s.ident.to_string())
                    .collect();
                names.as_slice() == ["tokio", "time", "timeout"]
                    || (names.len() == 1
                        && names[0] == "timeout"
                        && self.imported_tokio_timeout)
            }
            _ => false,
        };
        self.in_timeout += usize::from(is_timeout);
        visit::visit_expr_call(self, call);
        self.in_timeout -= usize::from(is_timeout);
    }

    fn visit_expr_while(&mut self, expr: &'ast syn::ExprWhile) {
        let deadline = block_asserts_deadline(&expr.body);
        self.in_poll_loop += 1;
        self.in_deadline_poll += usize::from(deadline);
        visit::visit_expr_while(self, expr);
        self.in_poll_loop -= 1;
        self.in_deadline_poll -= usize::from(deadline);
    }

    fn visit_expr_loop(&mut self, expr: &'ast syn::ExprLoop) {
        let has_exit = block_has_conditional_exit(&expr.body);
        let deadline = has_exit && block_asserts_deadline(&expr.body);
        self.in_poll_loop += usize::from(has_exit);
        self.in_deadline_poll += usize::from(deadline);
        visit::visit_expr_loop(self, expr);
        self.in_poll_loop -= usize::from(has_exit);
        self.in_deadline_poll -= usize::from(deadline);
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
                if self.use_prefix.as_slice() == ["tokio", "time", "timeout"] {
                    self.imported_tokio_timeout = true;
                }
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
        in_timeout: 0,
        in_poll_loop: 0,
        in_deadline_poll: 0,
        imported_tokio_timeout: false,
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
    // Temporarily exempted while concurrent cross-modal pool and multi-model lifecycle changes
    // are in flight. Remove once those suites use deterministic synchronization.
    let temp_exempt: [PathBuf; 2] = [
        repo.join("crates/vf-serve/tests/cross_modal_pool.rs"),
        repo.join("crates/vf-serve/tests/multi_model_lifecycle.rs"),
    ];
    let crates = [
        repo.clone(),
        root(),
        root().join("../vf-harness-proto"),
        repo.join("crates/vf-cli"),
        repo.join("crates/vf-serve"),
        repo.join("web/crates/vf-web"),
        repo.join("web/crates/vf-gpui"),
        repo.join("web/crates/vf-desktop"),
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
        // Skip this file because it names the waits it looks for, plus the temporary exemptions.
        sources.retain(|(path, _)| {
            !path.ends_with("crates/vf-harness/tests/architecture.rs")
                && !temp_exempt.iter().any(|ex| ex == path)
        });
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

fn js_unquoted_chars(code: &str) -> impl Iterator<Item = (usize, char)> + '_ {
    let mut quote = None;
    let mut escaped = false;
    code.char_indices().filter(move |&(_, ch)| {
        if let Some(delimiter) = quote {
            if escaped { escaped = false; }
            else if ch == '\\' { escaped = true; }
            else if ch == delimiter { quote = None; }
            false
        } else if matches!(ch, '\'' | '"' | '`') {
            quote = Some(ch);
            false
        } else {
            true
        }
    })
}

fn has_call(code: &str, line_len: usize, name: &str) -> bool {
    let ident = |ch: char| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '$');
    if !code[..line_len].contains(name) { return false; }
    for (idx, _) in js_unquoted_chars(&code[..line_len]) {
        let Some(after) = code[idx..].strip_prefix(name) else { continue; };
        let after = after.trim_start();
        let before = &code[..idx];
        if !after.starts_with('(') || before.ends_with(ident) { continue; }
        if idents(before.trim_end().trim_end_matches('*')).last() == Some("function") { continue; }
        let mut depth = 0;
        let close = js_unquoted_chars(after).find_map(|(idx, ch)| {
            if ch == '(' { depth += 1; }
            if ch == ')' {
                depth -= 1;
                if depth == 0 { return Some(idx); }
            }
            None
        });
        if close.is_some_and(|idx| after[idx + 1..].trim_start().starts_with('{'))
            && !before.trim_end().ends_with('.')
        {
            continue;
        }
        return true;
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
    let lines: Vec<_> = text.lines().map(scan_js_line).collect();
    let source = lines.iter().map(|(code, _)| code.as_str()).collect::<Vec<_>>().join("\n");
    let mut rest = source.as_str();
    for (idx, (code, brace_delta)) in lines.iter().enumerate() {
        let line_no = idx + 1;
        let tail = rest;
        rest = &rest[(code.len() + 1).min(rest.len())..];
        let trimmed = code.trim();
        if brace_depth == 0 {
            if let Some(name) = js_top_level_fn_name(trimmed) {
                current_fn = Some(name.to_owned());
            } else if !trimmed.is_empty() && !trimmed.starts_with("import ") {
                current_fn = None;
            }
        }
        if has_shell_sleep(code) {
            found.push(format!(
                "{}:{line_no}: shell sleep `{trimmed}`",
                path.display()
            ));
        }
        if has_call(tail, code.len(), "setInterval") {
            found.push(format!(
                "{}:{line_no}: setInterval `{trimmed}`",
                path.display()
            ));
        }
        let is_import = trimmed.starts_with("import ");
        let in_allowed = current_fn
            .as_deref()
            .is_some_and(|name| ALLOWED_JS_TIMER_HELPERS.contains(&name));
        if !is_import && !in_allowed && (has_call(tail, code.len(), "delay") || has_call(tail, code.len(), "setTimeout"))
        {
            found.push(format!(
                "{}:{line_no}: wall-clock wait outside allowed helpers `{trimmed}`",
                path.display()
            ));
        }
        brace_depth = (brace_depth + brace_delta).max(0);
        if brace_depth == 0 && *brace_delta < 0 {
            current_fn = None;
        }
    }
    found
}

fn js_test_scripts(dir: &Path, scripts: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_str().unwrap();
        if entry.file_type().unwrap().is_dir() {
            if !matches!(name, "pkg" | "target" | "node_modules" | "fixtures" | "assets") {
                js_test_scripts(&path, scripts);
            }
        } else if let Some((stem, "mjs" | "js")) = name.rsplit_once('.')
            && (stem.starts_with("harness_") || stem.ends_with("_test") || stem.ends_with("_e2e")
                || stem.ends_with(".test") || name == "capture_visual_fixtures.mjs")
        {
            scripts.push(path);
        }
    }
}

#[test]
fn js_e2e_tests_never_wait_on_the_wall_clock() {
    let repo = root().join("../..");
    let workflow = fs::read_to_string(repo.join(".github/workflows/harness-ci.yml")).unwrap();
    let mut scripts = Vec::new();
    for dir in ["tools", "web"] { js_test_scripts(&repo.join(dir), &mut scripts); }
    scripts.sort();
    assert!(scripts.len() >= 5);
    let mut found = Vec::new();
    for path in scripts {
        let rel = path.strip_prefix(&repo).unwrap().to_str().unwrap();
        if rel != "tools/capture_visual_fixtures.mjs" {
            assert!(workflow.lines().any(|line| {
                let mut words = line.split_whitespace();
                words.next() == Some("node") && words.any(|word| word == rel)
            }), "{rel} has no execution step in harness-ci.yml");
        }
        let text = fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
        found.extend(js_e2e_clock_waits(&path, &text));
    }
    assert!(
        found.is_empty(),
        "JavaScript tests must not wait on the wall clock:\n{}",
        found.join("\n")
    );
}

#[test]
fn demo_loads_reference_plugins_from_canonical_fixture() {
    let demo = fs::read_to_string(root().join("../../web/crates/vf-web/src/demo.rs")).unwrap();
    let (body, _) = demo.split_once("fn reference_plugin_demo(").unwrap().1.split_once("\n}").unwrap();
    assert!(body.contains("reference-plugins.json"));
    for text in ["\"sections\"", "\"set_local\"", "studio.", "ha.", "Confirmation", "Invocation"] {
        assert!(!body.contains(text), "reference plugin demo embeds {text}");
    }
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

function setTimeout(handler, ms) {}
const clock = {
  setTimeout(handler, ms) {},
  setInterval(
    handler = makeHandler(")"), ms
  ) {},
};

async function testFlow() {
  await delay(200);
  await new Promise(resolve => setTimeout(resolve, 100));
  const timer = setInterval(() => {}, 50);
  globalThis.setTimeout(() => {}, 50);
  run("sleep 5");
}
"#;
    let found = js_e2e_clock_waits(Path::new("fixture.mjs"), sample);
    assert_eq!(found.len(), 5, "{found:#?}");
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
            #[tokio::test]
            async fn bounded_timeout_poll() {
                tokio::time::timeout(D, async {
                    while !ready() {
                        tokio::time::sleep(D).await;
                    }
                }).await.unwrap();
            }
            #[test]
            fn bounded_deadline_poll() {
                let deadline = Instant::now() + D;
                while !ready() {
                    assert!(Instant::now() < deadline);
                    std::thread::sleep(D);
                }
            }
            #[test]
            fn unasserted_deadline_loop() {
                let deadline = Instant::now() + D;
                while Instant::now() < deadline {
                    std::thread::sleep(D);
                }
            }
            #[tokio::test]
            async fn unbounded_timeout_loop() {
                tokio::time::timeout(D, async {
                    loop {
                        tokio::time::sleep(D).await;
                    }
                }).await.unwrap();
            }
            #[test]
            fn loop_rebinds_deadline() {
                while !ready() {
                    let deadline = Instant::now() + D;
                    assert!(Instant::now() < deadline);
                    std::thread::sleep(D);
                }
            }
            #[test]
            fn loop_reassigns_deadline() {
                let mut deadline = Instant::now() + D;
                while !ready() {
                    deadline = Instant::now() + D;
                    assert!(Instant::now() < deadline);
                    std::thread::sleep(D);
                }
            }
            #[tokio::test]
            async fn arbitrary_timeout_call() {
                custom::timeout(D, async {
                    while !ready() {
                        tokio::time::sleep(D).await;
                    }
                }).await;
            }
            #[tokio::test]
            async fn custom_time_timeout_call() {
                custom::time::timeout(D, async {
                    while !ready() {
                        tokio::time::sleep(D).await;
                    }
                }).await;
            }
        }
        #[cfg(test)]
        mod out_of_line; // comment
    "#;
    let path = root().join("src/fixture.rs");
    let parse = |text: &str| syn::parse_file(text).unwrap();
    let (found, modules) = clock_waits(&path, &parse(source), false);
    assert_eq!(found.len(), 13, "{found:#?}");
    assert_eq!(modules, [root().join("src/fixture/out_of_line/mod.rs")]);
    assert!(may_hold_clock_wait_or_mod("mod out_of_line; // comment"));
    let helper = parse("fn helper() { std::thread::park_timeout(D); }");
    let (found, _) = clock_waits(&path, &helper, true);
    assert_eq!(found.len(), 1);
}

#[derive(Default)]
struct CraftCounts {
    type_scale: usize,
    semibold: usize,
    corner_radii: usize,
    middledot: usize,
    raw_draws: usize,
    raw_texts: usize,
    button_faces: usize,
    non_hairline_strokes: usize,
    demo_motion: usize,
    accent_uses: usize,
    literal_blues: usize,
    mono_uses: usize,
}

#[derive(Default)]
struct CraftScan {
    counts: CraftCounts,
    demo: bool,
    type_roles: Option<usize>,
}

fn fixture_cfg(meta: &syn::Meta) -> bool {
    match meta {
        syn::Meta::NameValue(pair) => {
            pair.path.is_ident("feature")
                && matches!(&pair.value, syn::Expr::Lit(lit)
                    if matches!(&lit.lit, syn::Lit::Str(value) if value.value() == "visual-fixture"))
        }
        syn::Meta::List(list) => list
            .parse_args_with(
                syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated,
            )
            .is_ok_and(|args| {
                (list.path.is_ident("all") && args.iter().any(fixture_cfg))
                    || (list.path.is_ident("any")
                        && !args.is_empty()
                        && args.iter().all(fixture_cfg))
            }),
        syn::Meta::Path(_) => false,
    }
}

fn fixture_only(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|attr| {
        attr.path().is_ident("cfg")
            && attr
                .parse_args::<syn::Meta>()
                .is_ok_and(|meta| fixture_cfg(&meta))
    })
}

fn demo_action(lit: &syn::LitStr) -> bool {
    lit.value().starts_with("demo:")
}

fn demo_condition(expr: &syn::Expr) -> bool {
    match expr {
        syn::Expr::Macro(expr) if expr.mac.path.is_ident("cfg") => expr
            .mac
            .parse_body::<syn::Meta>()
            .is_ok_and(|meta| fixture_cfg(&meta)),
        syn::Expr::Paren(expr) => demo_condition(&expr.expr),
        syn::Expr::Binary(expr) if matches!(expr.op, syn::BinOp::And(_)) => {
            demo_condition(&expr.left) || demo_condition(&expr.right)
        }
        syn::Expr::Binary(expr) if matches!(expr.op, syn::BinOp::Or(_)) => {
            demo_condition(&expr.left) && demo_condition(&expr.right)
        }
        syn::Expr::Binary(expr) if matches!(expr.op, syn::BinOp::Eq(_)) => {
            [&*expr.left, &*expr.right].into_iter().any(|expr| {
                matches!(expr, syn::Expr::Lit(lit)
                    if matches!(&lit.lit, syn::Lit::Str(value) if demo_action(value)))
            })
        }
        syn::Expr::MethodCall(call) if call.method == "starts_with" => {
            matches!(call.args.first(), Some(syn::Expr::Lit(lit))
                if matches!(&lit.lit, syn::Lit::Str(value) if demo_action(value)))
        }
        syn::Expr::Let(expr) => demo_pattern(&expr.pat),
        _ => false,
    }
}

fn demo_pattern(pat: &syn::Pat) -> bool {
    match pat {
        syn::Pat::Lit(lit) => matches!(&lit.lit, syn::Lit::Str(value) if demo_action(value)),
        syn::Pat::Or(pat) => pat.cases.iter().all(demo_pattern),
        syn::Pat::Paren(pat) => demo_pattern(&pat.pat),
        _ => false,
    }
}

fn float_literal(expr: &syn::Expr) -> Option<f64> {
    match expr {
        syn::Expr::Lit(lit) => match &lit.lit {
            syn::Lit::Float(value) => value.base10_parse().ok(),
            _ => None,
        },
        syn::Expr::Paren(expr) => float_literal(&expr.expr),
        syn::Expr::Unary(expr) if matches!(expr.op, syn::UnOp::Neg(_)) => {
            float_literal(&expr.expr).map(|value| -value)
        }
        _ => None,
    }
}

fn corner_slot(method: &str) -> Option<usize> {
    match method {
        "fill_rect" => Some(2),
        "fill_rect_before" => Some(3),
        "stroke_rect" => Some(3),
        "shadow" => Some(1),
        _ => None,
    }
}

fn stroke_width_slot(method: &str) -> Option<usize> {
    match method {
        "stroke_rect" => Some(2),
        "line" => Some(5),
        _ => None,
    }
}

// Maps each function with a `mono: bool` parameter in the web client and its GPU layer to that
// parameter's index. A literal `true` there draws or measures monospace text without a role.
fn mono_params() -> &'static BTreeMap<String, BTreeSet<usize>> {
    static PARAMS: OnceLock<BTreeMap<String, BTreeSet<usize>>> = OnceLock::new();
    PARAMS.get_or_init(|| {
        struct Signatures(BTreeMap<String, BTreeSet<usize>>);
        impl<'ast> Visit<'ast> for Signatures {
            fn visit_signature(&mut self, sig: &'ast syn::Signature) {
                let typed = sig.inputs.iter().filter_map(|input| match input {
                    syn::FnArg::Typed(arg) => Some(arg),
                    syn::FnArg::Receiver(_) => None,
                });
                for (index, arg) in typed.enumerate() {
                    if matches!(&*arg.pat, syn::Pat::Ident(pat) if pat.ident == "mono") {
                        self.0.entry(sig.ident.to_string()).or_default().insert(index);
                    }
                }
            }
        }
        let mut signatures = Signatures(BTreeMap::new());
        for dir in ["../../web/crates/vf-web/src", "../../web/crates/vf-gpui/src"] {
            for (path, text) in rust_files(&root().join(dir)) {
                let file = syn::parse_file(&text)
                    .unwrap_or_else(|err| panic!("parse {}: {err}", path.display()));
                signatures.visit_file(&file);
            }
        }
        signatures.0
    })
}

fn literal_true(expr: &syn::Expr) -> bool {
    match expr {
        syn::Expr::Lit(lit) => matches!(&lit.lit, syn::Lit::Bool(value) if value.value),
        syn::Expr::Paren(expr) => literal_true(&expr.expr),
        syn::Expr::Group(expr) => literal_true(&expr.expr),
        _ => false,
    }
}

fn mono_arguments<'a>(name: &str, args: impl Iterator<Item = &'a syn::Expr> + Clone) -> usize {
    mono_params().get(name).map_or(0, |slots| {
        usize::from(slots.iter().any(|&index| args.clone().nth(index).is_some_and(literal_true)))
    })
}

fn type_slots(method: &str) -> &[usize] {
    match method {
        "text" | "text_weighted" | "left_text" | "right_text" => &[4, 5],
        "measure_width" => &[1],
        "wrap_lines" | "wrap_text_lines" | "wrap_text_lines_with_breaks" => &[2],
        "truncate_end" => &[2],
        _ => &[],
    }
}

const MIDDLE_DOTS: [char; 3] = ['\u{00b7}', '\u{2022}', '\u{30fb}'];

fn is_motion_method(method: &str) -> bool {
    matches!(
        method,
        "trigger" | "start" | "open" | "close" | "replace_anchor" | "retarget"
    )
}

// Most Rust macros here take expression lists. For other grammars, walk nested token groups
// so strings and characters in macros still use the same decoded-literal check.
fn macro_literals(input: ParseStream<'_>, scan: &mut CraftScan) -> syn::Result<()> {
    while !input.is_empty() {
        if input.peek(syn::LitStr) {
            scan.visit_lit_str(&input.parse()?);
        } else if input.peek(syn::LitChar) {
            scan.visit_lit_char(&input.parse()?);
        } else if input.peek(syn::token::Paren) {
            let group;
            syn::parenthesized!(group in input);
            macro_literals(&group, scan)?;
        } else if input.peek(syn::token::Bracket) {
            let group;
            syn::bracketed!(group in input);
            macro_literals(&group, scan)?;
        } else if input.peek(syn::token::Brace) {
            let group;
            syn::braced!(group in input);
            macro_literals(&group, scan)?;
        } else {
            input.step(|cursor| {
                cursor
                    .token_tree()
                    .ok_or_else(|| cursor.error("expected macro token"))
            })?;
        }
    }
    Ok(())
}

impl CraftScan {
    fn scoped_demo(&mut self, demo: bool, visit: impl FnOnce(&mut Self)) {
        let previous = self.demo;
        self.demo |= demo;
        visit(self);
        self.demo = previous;
    }

    fn production(&mut self, attrs: &[syn::Attribute], visit: impl FnOnce(&mut Self)) {
        if !is_test(attrs) {
            self.scoped_demo(fixture_only(attrs), visit);
        }
    }
}

macro_rules! visit_production {
    ($($method:ident: $item:ty),+ $(,)?) => {
        $(
            fn $method(&mut self, node: &'ast $item) {
                self.production(&node.attrs, |scan| visit::$method(scan, node));
            }
        )+
    };
}

fn is_literal_blue(r: u8, g: u8, b: u8) -> bool {
    b > r.saturating_add(24) && b > g.saturating_add(16)
}

fn u8_literal(expr: &syn::Expr) -> Option<u8> {
    match expr {
        syn::Expr::Lit(lit) => match &lit.lit {
            syn::Lit::Int(int) => int.base10_parse::<u8>().ok(),
            _ => None,
        },
        syn::Expr::Group(group) => u8_literal(&group.expr),
        syn::Expr::Paren(paren) => u8_literal(&paren.expr),
        _ => None,
    }
}

fn count_hex_blues(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut count = 0;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'#' {
            let rest = &bytes[i + 1..];
            let hex_len = rest.iter().take_while(|b| b.is_ascii_hexdigit()).count();
            if hex_len == 6 || hex_len == 8 {
                let hex = &text[i + 1..i + 7];
                if let (Ok(r), Ok(g), Ok(b)) = (
                    u8::from_str_radix(&hex[0..2], 16),
                    u8::from_str_radix(&hex[2..4], 16),
                    u8::from_str_radix(&hex[4..6], 16),
                ) && is_literal_blue(r, g, b)
                {
                    count += 1;
                }
            }
            i += 1 + hex_len;
        } else {
            i += 1;
        }
    }
    count
}

impl CraftScan {
    fn count_theme_field(&mut self, member: &syn::Member) {
        if !self.demo && let syn::Member::Named(name) = member {
            if matches!(name.to_string().as_str(), "accent" | "accent_bg") {
                self.counts.accent_uses += 1;
            }
        }
    }
}

impl<'ast> Visit<'ast> for CraftScan {
    visit_production!(
        visit_item_mod: syn::ItemMod,
        visit_item_fn: syn::ItemFn,
        visit_item_impl: syn::ItemImpl,
        visit_impl_item_fn: syn::ImplItemFn,
        visit_item_trait: syn::ItemTrait,
        visit_trait_item_fn: syn::TraitItemFn,
        visit_item_const: syn::ItemConst,
        visit_item_static: syn::ItemStatic,
        visit_item_macro: syn::ItemMacro,
        visit_local: syn::Local,
        visit_expr_block: syn::ExprBlock,
        visit_expr_macro: syn::ExprMacro,
        visit_stmt_macro: syn::StmtMacro,
    );

    // Attributes include doc strings, which do not appear in the rendered interface.
    fn visit_attribute(&mut self, _: &'ast syn::Attribute) {}

    fn visit_item_enum(&mut self, item: &'ast syn::ItemEnum) {
        self.production(&item.attrs, |scan| {
            if item.ident == "TypeRole" {
                scan.type_roles = Some(item.variants.len());
            }
            visit::visit_item_enum(scan, item);
        });
    }

    fn visit_expr_if(&mut self, expr: &'ast syn::ExprIf) {
        self.production(&expr.attrs, |scan| {
            scan.visit_expr(&expr.cond);
            scan.scoped_demo(demo_condition(&expr.cond), |scan| {
                scan.visit_block(&expr.then_branch)
            });
            if let Some((_, other)) = &expr.else_branch {
                let demo = matches!(&*expr.cond, syn::Expr::Unary(unary)
                    if matches!(unary.op, syn::UnOp::Not(_)) && demo_condition(&unary.expr));
                scan.scoped_demo(demo, |scan| scan.visit_expr(other));
            }
        });
    }

    fn visit_arm(&mut self, arm: &'ast syn::Arm) {
        self.production(&arm.attrs, |scan| {
            let demo = demo_pattern(&arm.pat)
                || arm
                    .guard
                    .as_ref()
                    .is_some_and(|(_, guard)| demo_condition(guard));
            scan.scoped_demo(demo, |scan| visit::visit_arm(scan, arm));
        });
    }

    fn visit_expr_call(&mut self, call: &'ast syn::ExprCall) {
        self.production(&call.attrs, |scan| {
            if let syn::Expr::Path(path) = &*call.func
                && path.path.segments.last().is_some_and(|s| s.ident == "button_face")
            {
                scan.counts.button_faces += 1;
            }
            if let syn::Expr::Path(path) = &*call.func
                && let Some(last) = path.path.segments.last()
            {
                scan.counts.mono_uses += mono_arguments(&last.ident.to_string(), call.args.iter());
            }
            if !scan.demo
                && let syn::Expr::Path(path) = &*call.func
            {
                let mut segments = path.path.segments.iter().rev();
                let method = segments.next().map(|s| s.ident.to_string());
                let ty = segments.next().map(|s| s.ident.to_string());
                if ty.as_deref() == Some("Color")
                    && matches!(method.as_deref(), Some("rgb" | "rgba"))
                    && let (Some(r), Some(g), Some(b)) = (
                        call.args.first().and_then(u8_literal),
                        call.args.iter().nth(1).and_then(u8_literal),
                        call.args.iter().nth(2).and_then(u8_literal),
                    )
                    && is_literal_blue(r, g, b)
                {
                    scan.counts.literal_blues += 1;
                }
            }
            visit::visit_expr_call(scan, call);
        });
    }

    fn visit_expr_method_call(&mut self, call: &'ast syn::ExprMethodCall) {
        self.production(&call.attrs, |scan| {
            let method = call.method.to_string();
            scan.counts.mono_uses += mono_arguments(&method, call.args.iter());
            if !scan.demo
                && stroke_width_slot(&method).and_then(|index| call.args.iter().nth(index))
                    .and_then(float_literal) == Some(1.0)
            {
                scan.counts.non_hairline_strokes += 1;
            }
            scan.counts.type_scale += type_slots(&method)
                .iter()
                .filter(|&&index| {
                    call.args
                        .iter()
                        .nth(index)
                        .and_then(float_literal)
                        .is_some()
                })
                .count();
            let scene = match &*call.receiver {
                syn::Expr::Path(expr) => expr.path.is_ident("scene"),
                syn::Expr::Field(expr) => {
                    matches!(&expr.member, syn::Member::Named(name) if name == "scene")
                }
                _ => false,
            };
            scan.counts.raw_texts += usize::from(scene && method == "text");
            if let Some(index) = corner_slot(&method) {
                scan.counts.raw_draws += usize::from(scene);
                scan.counts.corner_radii += usize::from(
                    call.args
                        .iter()
                        .nth(index)
                        .and_then(float_literal)
                        .is_some_and(|value| value != 0.0),
                );
            }
            if scan.demo && is_motion_method(&method) {
                scan.counts.demo_motion += 1;
            }
            visit::visit_expr_method_call(scan, call);
        });
    }

    fn visit_path(&mut self, path: &'ast syn::Path) {
        let mut segments = path.segments.iter().rev();
        if segments.next().is_some_and(|s| s.ident == "Semibold")
            && segments.next().is_some_and(|s| s.ident == "FontWeight")
        {
            self.counts.semibold += 1;
        }
        visit::visit_path(self, path);
    }

    fn visit_expr_path(&mut self, expr: &'ast syn::ExprPath) {
        self.production(&expr.attrs, |scan| {
            let mut segments = expr.path.segments.iter().rev();
            let last = segments.next().map(|s| s.ident.to_string());
            let parent = segments.next().map(|s| s.ident.to_string());
            scan.counts.mono_uses += usize::from(
                matches!(last.as_deref(), Some("mono_meta" | "mono_label"))
                    || (last.as_deref() == Some("Mono") && parent.as_deref() == Some("TypeRole")),
            );
            visit::visit_expr_path(scan, expr);
        });
    }

    fn visit_expr_struct(&mut self, expr: &'ast syn::ExprStruct) {
        self.production(&expr.attrs, |scan| {
            scan.counts.mono_uses += usize::from(expr.fields.iter().any(|field| {
                matches!(&field.member, syn::Member::Named(name) if name == "mono")
                    && literal_true(&field.expr)
            }));
            visit::visit_expr_struct(scan, expr);
        });
    }

    fn visit_expr_field(&mut self, field: &'ast syn::ExprField) {
        self.production(&field.attrs, |scan| {
            scan.count_theme_field(&field.member);
            visit::visit_expr_field(scan, field);
        });
    }

    fn visit_field_value(&mut self, field: &'ast syn::FieldValue) {
        self.production(&field.attrs, |scan| {
            scan.count_theme_field(&field.member);
            visit::visit_field_value(scan, field);
        });
    }

    fn visit_field_pat(&mut self, field: &'ast syn::FieldPat) {
        self.production(&field.attrs, |scan| {
            scan.count_theme_field(&field.member);
            visit::visit_field_pat(scan, field);
        });
    }

    fn visit_lit_str(&mut self, lit: &'ast syn::LitStr) {
        let value = lit.value();
        self.counts.middledot += value.matches(MIDDLE_DOTS).count();
        if !self.demo {
            self.counts.accent_uses += usize::from(value == "accent" || value.starts_with("accent-"));
            self.counts.literal_blues += count_hex_blues(&value);
        }
    }

    fn visit_lit_char(&mut self, lit: &'ast syn::LitChar) {
        self.counts.middledot += usize::from(MIDDLE_DOTS.contains(&lit.value()));
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        let parse = syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated;
        if let Ok(args) = mac.parse_body_with(parse) {
            for expr in &args {
                self.visit_expr(expr);
            }
        } else {
            mac.parse_body_with(|input: ParseStream<'_>| macro_literals(input, self))
                .expect("walk macro token groups");
        }
    }
}

fn may_hold_craft_nodes(text: &str) -> bool {
    text.contains(MIDDLE_DOTS)
        || text.contains(r"\u{")
        || text.contains(r"\x")
        || text.contains("accent")
        || text.contains('#')
        || idents(text).any(|word| {
            matches!(word, "TypeRole" | "Semibold" | "Color" | "button_face" | "mono" | "mono_meta" | "mono_label")
                || mono_params().contains_key(word)
                || is_motion_method(word)
                || corner_slot(word).is_some()
                || stroke_width_slot(word).is_some()
                || !type_slots(word).is_empty()
        })
}

fn craft_counts() -> &'static BTreeMap<String, CraftScan> {
    static COUNTS: OnceLock<BTreeMap<String, CraftScan>> = OnceLock::new();
    COUNTS.get_or_init(|| {
        let src = root().join("../../web/crates/vf-web/src");
        let lib = syn::parse_file(&fs::read_to_string(src.join("lib.rs")).unwrap()).unwrap();
        let fixture_modules: Vec<_> = lib
            .items
            .iter()
            .filter_map(|item| match item {
                syn::Item::Mod(module)
                    if module.content.is_none() && fixture_only(&module.attrs) =>
                {
                    Some(module.ident.to_string())
                }
                _ => None,
            })
            .collect();
        rust_files(&src)
            .into_iter()
            .filter(|(path, text)| !path.ends_with("app/tests.rs") && may_hold_craft_nodes(text))
            .map(|(path, text)| {
                let name = path
                    .strip_prefix(&src)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                let file = syn::parse_file(&text)
                    .unwrap_or_else(|err| panic!("parse {}: {err}", path.display()));
                let mut scan = CraftScan {
                    demo: fixture_modules.iter().any(|module| {
                        name.strip_suffix(".rs").is_some_and(|stem| stem == module)
                            || name.split_once('/').is_some_and(|(part, _)| part == module)
                    }),
                    ..CraftScan::default()
                };
                scan.production(&file.attrs, |scan| scan.visit_file(&file));
                (name, scan)
            })
            .collect()
    })
}

// Only files with baseline findings need an entry. Every other file has a ceiling of zero.
fn assert_craft_ceiling(
    label: &str,
    ceiling: BTreeMap<&'static str, usize>,
    count: impl Fn(&str, &CraftCounts) -> usize,
) {
    let scanned = craft_counts();
    let files: BTreeSet<&str> = scanned
        .keys()
        .map(String::as_str)
        .chain(ceiling.keys().copied())
        .collect();
    let failures: Vec<_> = files
        .into_iter()
        .filter_map(|file| {
            let actual = scanned.get(file).map_or(0, |scan| count(file, &scan.counts));
            let limit = ceiling.get(file).copied().unwrap_or(0);
            match actual.cmp(&limit) {
                std::cmp::Ordering::Greater => Some(format!(
                    "{file}: found {actual} with a ceiling of {limit}; remove the new violations"
                )),
                std::cmp::Ordering::Less => Some(format!(
                    "{file}: found {actual} with a ceiling of {limit}; lower the ceiling to {actual}"
                )),
                std::cmp::Ordering::Equal => None,
            }
        })
        .collect();
    assert!(
        failures.is_empty(),
        "{label} differs from the per-file ceiling:\n{}",
        failures.join("\n")
    );
}

#[test]
fn craft_ratchet_type_scale() {
    assert_craft_ceiling(
        "literal text sizes and line heights",
        BTreeMap::new(),
        |_, c| c.type_scale,
    );
    let roles = craft_counts()
        .get("tokens.rs")
        .and_then(|scan| scan.type_roles);
    assert!(
        roles == Some(8),
        "expected 8 TypeRole variants, found {roles:?}"
    );
}

#[test]
fn craft_ratchet_semibold_whitelist() {
    assert_craft_ceiling(
        "Semibold usages outside prose",
        BTreeMap::from([("tokens.rs", 1)]),
        |file, c| {
            if file == "prose.rs" { 0 } else { c.semibold }
        },
    );
}

#[test]
fn craft_ratchet_corner_radii() {
    assert_craft_ceiling(
        "literal nonzero corner radii",
        BTreeMap::new(),
        |_, c| c.corner_radii,
    );
}

#[test]
fn craft_ratchet_no_middledot() {
    assert_craft_ceiling(
        "middle dots in literals",
        BTreeMap::new(),
        |_, c| c.middledot,
    );
}

#[test]
fn craft_ratchet_accent_scope() {
    // Direct accent tokens belong only in tokens.rs and the four core UI primitives.
    assert_craft_ceiling(
        "production accent references outside tokens and primitives",
        BTreeMap::new(),
        |file, c| {
            if matches!(
                file,
                "tokens.rs" | "ui/button.rs" | "ui/input.rs" | "ui/toggle.rs" | "ui/chip.rs"
            ) {
                0
            } else {
                c.accent_uses
            }
        },
    );
    // Literal blue colors belong only in tokens.rs.
    assert_craft_ceiling(
        "literal blue colors outside tokens.rs",
        BTreeMap::new(),
        |file, c| if file == "tokens.rs" { 0 } else { c.literal_blues },
    );
}

#[test]
fn craft_ratchet_component_boundaries() {
    assert_craft_ceiling(
        "raw scene draws outside UI components",
        BTreeMap::from([
            ("app/turn_detail.rs", 1),
            ("deck.rs", 5),
            ("deck_popovers.rs", 6),
            ("dialogs.rs", 5),
            ("inspector.rs", 15),
            ("launchpad.rs", 9),
            ("layout_row.rs", 1),
            ("lightbox.rs", 2),
            ("palette.rs", 4),
            ("pause_card.rs", 2),
            ("plan_row.rs", 2),
            ("pulse.rs", 6),
            ("rail.rs", 2),
            ("review_card.rs", 7),
            ("ring0.rs", 8),
            ("rollback.rs", 6),
            ("stream.rs", 31),
            ("team_feed.rs", 5),
            ("team_strip.rs", 2),
            ("team_tab.rs", 2),
            ("topbar.rs", 2),
            ("tray_attachments.rs", 6),
            ("tray_queue.rs", 3),
            ("tree_nav.rs", 3),
            ("turn_detail.rs", 7),
            ("workbench.rs", 3),
        ]),
        |file, c| {
            if ui_component_file(file) || file == "tokens.rs" {
                0
            } else {
                c.raw_draws
            }
        },
    );
}

fn ui_component_file(file: &str) -> bool {
    matches!(file, "ui.rs" | "prose.rs") || file.starts_with("ui/")
}

#[test]
fn craft_ratchet_button_primitives() {
    // A bare button face makes the caller place its own content. Only the composer's
    // context ruler paints its gauge on one.
    assert_craft_ceiling(
        "raw button faces outside UI components",
        BTreeMap::from([("deck.rs", 1)]),
        |file, c| if ui_component_file(file) { 0 } else { c.button_faces },
    );
}

#[test]
fn craft_ratchet_raw_text_positioning() {
    // Single line text in a control goes through `label_in`, `ButtonSpec` or `badge`, which
    // center it on the control. Raw `scene.text` takes a hand computed top edge.
    assert_craft_ceiling(
        "raw scene text outside UI components and prose",
        BTreeMap::from([
            ("btw_card.rs", 2),
            ("deck.rs", 1),
            ("deck_popovers.rs", 12),
            ("demo.rs", 1),
            ("dialogs.rs", 24),
            ("inspector.rs", 18),
            ("launchpad.rs", 4),
            ("layout_row.rs", 2),
            ("palette.rs", 2),
            ("plan_row.rs", 4),
            ("review_card.rs", 4),
            ("ring0.rs", 13),
            ("stream.rs", 8),
            ("tooltip.rs", 1),
            ("tray_attachments.rs", 1),
            ("tray_queue.rs", 3),
            ("turn_detail.rs", 2),
            ("workbench.rs", 1),
        ]),
        |file, c| if ui_component_file(file) { 0 } else { c.raw_texts },
    );
}

#[test]
fn craft_ratchet_monospace_uses() {
    // Monospace is for machine values and for numbers that change in place or align by digit.
    // Words, static counts and relative times use the sans roles. Each `TypeRole::Mono`,
    // `mono_meta`, `mono_label`, `mono: true` field and literal `true` passed as a `mono`
    // argument counts once.
    assert_craft_ceiling(
        "monospace uses",
        BTreeMap::from([
            ("context_menu.rs", 4),
            ("deck_popovers.rs", 18),
            ("dialogs.rs", 6),
            ("global_stage.rs", 2),
            ("inspector.rs", 29),
            ("launchpad.rs", 11),
            ("lightbox.rs", 3),
            ("mention_menu.rs", 4),
            ("palette.rs", 3),
            ("perm_rules.rs", 4),
            ("plan_row.rs", 3),
            ("proc_popover.rs", 4),
            ("prose.rs", 9),
            ("pulse.rs", 13),
            ("rail.rs", 1),
            ("review_card.rs", 3),
            ("ring0.rs", 3),
            ("rollback.rs", 17),
            ("stream.rs", 48),
            ("team_feed.rs", 9),
            ("team_strip.rs", 4),
            ("team_tab.rs", 8),
            ("tokens.rs", 2),
            ("tooltip.rs", 3),
            ("topbar.rs", 7),
            ("tray_attachments.rs", 3),
            ("tree_nav.rs", 1),
            ("turn_detail.rs", 9),
            ("ui/button.rs", 2),
            ("ui/chip.rs", 4),
            ("ui/input.rs", 5),
            ("ui/keycap.rs", 1),
            ("ui/media.rs", 7),
            ("ui/row.rs", 11),
            ("ui/text.rs", 1),
            ("view_renderer.rs", 2),
            ("workbench.rs", 1),
        ]),
        |_, c| c.mono_uses,
    );
}

#[test]
fn craft_ratchet_hairline_strokes() {
    assert_craft_ceiling("literal one-pixel strokes", BTreeMap::new(), |_, c| c.non_hairline_strokes);

    let gpui = root().join("../../web/crates/vf-gpui/src");
    for (path, text) in rust_files(&gpui) {
        if !text.contains("stroke_rect") && !text.contains(".line(") {
            continue;
        }
        let file = syn::parse_file(&text).unwrap_or_else(|err| panic!("parse {}: {err}", path.display()));
        let mut scan = CraftScan::default();
        scan.production(&file.attrs, |scan| scan.visit_file(&file));
        assert_eq!(scan.counts.non_hairline_strokes, 0, "{} uses literal one-pixel strokes", path.display());
    }
}

#[test]
fn workbench_renders_only_production_state() {
    let file = root().join("../../web/crates/vf-web/src/workbench.rs");
    let source = fs::read_to_string(file).unwrap();
    for marker in ["visual-fixture", "app.demo"] {
        assert_eq!(source.matches(marker).count(), 0,
            "workbench.rs contains {marker}. Load canonical PathSnapshot, TeamSnapshot or GitDiffView data into ClientState and render through production. Keep fixture branches out of renderers.");
    }
}

#[test]
fn craft_ban_demo_only_motion() {
    assert_craft_ceiling(
        "demo-only motion calls",
        BTreeMap::new(),
        |_, c| c.demo_motion,
    );
}

#[test]
fn craft_scan_counts_production_nodes_and_demo_branches() {
    let file = syn::parse_file(
        r##"
        enum TypeRole { A, B }

        /// A literal doc example with ·
        fn draw() {
            scene.text(12.0, 5.0, "", color, 13.0, 18.0, false, FontWeight::Semibold, false, None);
            ctx.scene.text(x, y, "", color, tm.size, tm.line_height, false, weight, false, None);
            label.text();
            ui::button_face(scene, pal, rect, style, None);
            measurer.wrap_lines("", 400.0, 12.0, false, weight);
            row.left_text(scene, measurer, "", color, 12.0, ui.line_height, false, weight, None);
            row.right_text(scene, measurer, "", color, mono.size, 20.0, true, weight, None);
            scene.fill_rect(rect, color, 0.0);
            scene.stroke_rect(rect, color, 1.0, (6.0), false);
            scene.shadow(rect, R_CARD, 2.0, 4.0, color);
            format!("a \u{00b7} {}", '•');
            custom!(pair => ("・"));
            let _ = (pal.accent, Palette { accent_bg: c("accent-fill") });
            theme.color(mode, if running { "accent" } else { "ink" });
            custom!(pair => ("accent-ink"));
            let Palette { accent, .. } = pal;
            let _ = (TypeRole::Mono.metrics(), TypeRole::mono_meta(), TypeMetrics { mono: true, ..xs });
            let _ = TypeMetrics { mono: false, ..xs };
            ui::mono_label(scene, x, y, "", color, tm, weight, w);
            scene.label(rect, "", color, tm.size, true, weight, align);
            measurer.measure_width("", tm.size, (true), weight);
            measurer.measure_width("", tm.size, false, weight);
            let _ = (Color::rgb(0x24, 0x63, 0xEB), Color::rgba(0x6B, 0x9D, 0xFF, 41), Color::rgb(255, 255, 255));
            let _ = ("#2463EB", "#1B1B1A", "#6B9DFF29");
            if action.starts_with("demo:") {
                anim.trigger(true);
            } else {
                anim.trigger(false);
            }
            match action {
                "demo:reopen" => anim.start(),
                _ => anim.start(),
            }
            if cfg!(feature = "visual-fixture") {
                anim.start();
                presence.open();
                presence.close();
                presence.replace_anchor();
                spring.retarget();
            }
            #[cfg(not(feature = "visual-fixture"))]
            anim.start();
        }

        #[cfg(feature = "visual-fixture")]
        fn demo() { anim.start(); c("accent"); let _ = (Color::rgb(0x24, 0x63, 0xEB), "#2463EB"); }

        #[cfg(test)]
        mod test_helpers {
            fn draw() {
                scene.fill_rect(rect, color, 4.0);
                scene.text(x, y, "", color, tm.size, tm.line_height, false, weight, false, None);
                button_face(scene, pal, rect, style, None);
                let _ = (FontWeight::Semibold, "·", pal.accent_bg);
                let _ = (TypeRole::mono_meta(), TypeMetrics { mono: true, ..xs });
                scene.label(rect, "", color, tm.size, true, weight, align);
            }
        }
    "##,
    )
    .unwrap();
    let mut scan = CraftScan::default();
    scan.visit_file(&file);
    assert_eq!(scan.type_roles, Some(2));
    assert_eq!(scan.counts.type_scale, 5);
    assert_eq!(scan.counts.semibold, 1);
    assert_eq!(scan.counts.corner_radii, 1);
    assert_eq!(scan.counts.middledot, 3);
    assert_eq!(scan.counts.raw_draws, 3);
    assert_eq!(scan.counts.raw_texts, 2);
    assert_eq!(scan.counts.button_faces, 1);
    assert_eq!(scan.counts.demo_motion, 8);
    assert_eq!(scan.counts.accent_uses, 6);
    assert_eq!(scan.counts.literal_blues, 4);
    assert_eq!(scan.counts.mono_uses, 7);
}

/// Yields the trimmed lines that ship: it skips comments, `use` items and each `#[cfg(test)]`
/// module body. Whole test files (`tests.rs`) yield nothing.
fn production_lines<'a>(path: &Path, text: &'a str) -> Vec<&'a str> {
    if path.file_name().is_some_and(|name| name == "tests.rs") {
        return Vec::new();
    }
    let mut out = Vec::new();
    let (mut in_use, mut cfg_test, mut test_depth) = (false, false, 0i32);
    for line in text.lines().map(str::trim) {
        if test_depth > 0 {
            test_depth += line.matches('{').count() as i32 - line.matches('}').count() as i32;
            continue;
        }
        if std::mem::take(&mut cfg_test) && line.starts_with("mod ") {
            test_depth = line.matches('{').count() as i32 - line.matches('}').count() as i32;
            continue;
        }
        if line == "#[cfg(test)]" {
            cfg_test = true;
            continue;
        }
        in_use |= line.starts_with("use ") || line.starts_with("pub use ");
        let skip = in_use || line.starts_with("//");
        in_use &= !line.ends_with(';');
        if !skip {
            out.push(line);
        }
    }
    out
}

/// Fails in both directions, so a removed finding lowers the expected count in the same change.
fn assert_exact_counts(label: &str, actual: BTreeMap<String, usize>, expected: BTreeMap<&str, usize>) {
    let files: BTreeSet<&str> = actual.keys().map(String::as_str).chain(expected.keys().copied()).collect();
    let failures: Vec<_> = files
        .into_iter()
        .filter_map(|file| {
            let found = actual.get(file).copied().unwrap_or(0);
            let want = expected.get(file).copied().unwrap_or(0);
            match found.cmp(&want) {
                std::cmp::Ordering::Greater => {
                    Some(format!("{file}: found {found} with a ceiling of {want}; remove the new uses"))
                }
                std::cmp::Ordering::Less => {
                    Some(format!("{file}: found {found} with a ceiling of {want}; lower the ceiling to {found}"))
                }
                std::cmp::Ordering::Equal => None,
            }
        })
        .collect();
    assert!(failures.is_empty(), "{label} differs from the per-file ceiling:\n{}", failures.join("\n"));
}

#[test]
fn desktop_boundary_dom_anchor_variants() {
    // A native desktop host replaces each DOM anchor with a native view, so a new kind needs review.
    let path = root().join("../../web/crates/vf-gpui/src/anchor.rs");
    let file = syn::parse_file(&fs::read_to_string(&path).unwrap()).unwrap();
    let variants: Vec<String> = file
        .items
        .iter()
        .find_map(|item| match item {
            syn::Item::Enum(e) if e.ident == "DomAnchorKind" => {
                Some(e.variants.iter().map(|v| v.ident.to_string()).collect())
            }
            _ => None,
        })
        .expect("DomAnchorKind is defined in anchor.rs");
    assert_eq!(variants, ["ComposerTextarea", "EphemeralInput", "SurfaceIframe"]);
}

#[test]
fn desktop_boundary_no_css_var_in_rust() {
    // Colors and sizes come from theme tokens, not from CSS variables that only a browser resolves.
    let crates = root().join("../../web/crates");
    let actual: BTreeMap<String, usize> = rust_files(&crates)
        .into_iter()
        .map(|(path, text)| {
            let count = production_lines(&path, &text).iter().map(|line| line.matches("var(--").count()).sum();
            let name = path.strip_prefix(&crates).unwrap().to_string_lossy().replace('\\', "/");
            (name, count)
        })
        .filter(|(_, count)| *count > 0)
        .collect();
    // Only test code reads CSS variables, to check the recovery stylesheet against the theme tokens.
    assert_exact_counts("CSS variable uses in Rust", actual, BTreeMap::new());
}

fn has_touch_size(line: &str) -> bool {
    let bytes = line.as_bytes();
    let literal = line.match_indices("44.0").any(|(at, _)| {
        let before = at.checked_sub(1).map(|i| bytes[i]);
        let after = bytes.get(at + 4);
        !before.is_some_and(|b| b.is_ascii_digit() || b == b'.' || b == b'_')
            && !after.is_some_and(|b| b.is_ascii_digit() || *b == b'_')
    });
    literal || line.contains("TOUCH_TARGET") || line.contains("pointer_size(")
}

#[test]
fn pointer_modality_no_narrow_touch_size() {
    // Touch target size follows the pointer kind, and layout follows the width. A line that picks a
    // touch size from the narrow layout ties the two together again.
    let src = root().join("../../web/crates/vf-web/src");
    let actual: BTreeMap<String, usize> = rust_files(&src)
        .into_iter()
        .map(|(path, text)| {
            let tokens = path.ends_with("tokens.rs");
            let count = production_lines(&path, &text)
                .into_iter()
                .filter(|line| !(tokens && (line.starts_with("pub const ") || line.starts_with("const "))))
                .filter(|line| has_touch_size(line) && line.to_ascii_lowercase().contains("narrow"))
                .count();
            let name = path.strip_prefix(&src).unwrap().to_string_lossy().replace('\\', "/");
            (name, count)
        })
        .filter(|(_, count)| *count > 0)
        .collect();
    // This line folds a control on narrow layouts and keeps the pointer size otherwise.
    assert_exact_counts(
        "touch sizes chosen by narrow layout",
        actual,
        BTreeMap::from([("stream.rs", 1)]),
    );
}

#[test]
fn touch_size_scan_matches_whole_literals() {
    assert!(has_touch_size("let w = if narrow { 26.0 } else { 44.0 };"));
    assert!(has_touch_size("pointer_size(w, touch)"));
    assert!(has_touch_size("h.max(TOUCH_TARGET)"));
    assert!(!has_touch_size("(\"narrow\", 390.0, 844.0)"));
    assert!(!has_touch_size("let x = 44.05;"));
    let text = "let a = 44.0;\n// 44.0 narrow\nuse x::{\n    NARROW, TOUCH_TARGET,\n};\n#[cfg(test)]\nmod tests {\nfn f() {\nlet b = 44.0;\n}\n}\nlet c = 44.0;\n";
    assert_eq!(production_lines(Path::new("x.rs"), text), ["let a = 44.0;", "let c = 44.0;"]);
    assert!(production_lines(Path::new("app/tests.rs"), text).is_empty());
}

fn is_env_var_name(name: &str) -> bool {
    let rest = match name.strip_prefix("VESPERFORGE_").or_else(|| name.strip_prefix("VF_")) {
        Some(rest) if !rest.is_empty() => rest,
        _ => return false,
    };
    rest.bytes()
        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

fn collect_quoted_env_vars(text: &str, out: &mut BTreeSet<String>) {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            let start = i + 1;
            let mut j = start;
            while j < bytes.len() && bytes[j] != b'"' && bytes[j] != b'\n' && bytes[j] != b'\\' {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' {
                let candidate = &text[start..j];
                if is_env_var_name(candidate) {
                    out.insert(candidate.to_owned());
                }
            }
            i = j + 1;
        } else {
            i += 1;
        }
    }
}

fn collect_env_var_tokens(text: &str, out: &mut BTreeSet<String>) {
    for token in idents(text) {
        if is_env_var_name(token) {
            out.insert(token.to_owned());
        }
    }
}

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    if !dir.is_dir() {
        return;
    }
    for entry in fs::read_dir(dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display())) {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_files_recursive(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

/// Every production `VESPERFORGE_*` / `VF_*` environment variable must be referenced in tests,
/// `tools/`, `docs/`, `AGENTS.md`, or `README.md`. Existing unreferenced variables are tracked in
/// this sorted ratchet allowlist: new unreferenced switches fail immediately, and removing or
/// documenting a listed switch requires deleting it from the allowlist.
const ENV_VAR_UNREFERENCED_ALLOWLIST: &[&str] = &[
    "VESPERFORGE_ANIMA_NO_SINK",
    "VESPERFORGE_BAILING_KDA_PERCORE",
    "VESPERFORGE_BATCH_COMPARE_FD",
    "VESPERFORGE_BATCH_COMPARE_MARGINS",
    "VESPERFORGE_BATCH_COMPARE_SEEDS",
    "VESPERFORGE_BATCH_STREAM",
    "VESPERFORGE_BATCH_TOKEN_FD",
    "VESPERFORGE_BFLOAT_SIMDGROUP_MATRIX",
    "VESPERFORGE_CANDIDATE_PLAN",
    "VESPERFORGE_COHORT_LRF",
    "VESPERFORGE_DECODE_DEVICE_ARGMAX",
    "VESPERFORGE_DSV41_ENGRAM_MERGE",
    "VESPERFORGE_DSV41_ENGRAM_RESIDENT_SCALES",
    "VESPERFORGE_DSV41_INDEXER_BLOCK_MAX",
    "VESPERFORGE_ENGRAM_COALESCE_GAP",
    "VESPERFORGE_ENGRAM_IO_THREADS",
    "VESPERFORGE_FLASH_BATCH_M1_CACHE",
    "VESPERFORGE_FLASH_COHORT_ROWS",
    "VESPERFORGE_FLASH_COHORT_SEG",
    "VESPERFORGE_FLASH_DECODE_ASYNC",
    "VESPERFORGE_FLASH_DECODE_EVAL_LAYERS",
    "VESPERFORGE_FLASH_DECODE_EVAL_VERIFY",
    "VESPERFORGE_FLASH_DECODE_MOE_FULL_BINDINGS",
    "VESPERFORGE_FLASH_KV_REUSE",
    "VESPERFORGE_FLASH_MTP",
    "VESPERFORGE_FLASH_MTP_CHECK",
    "VESPERFORGE_FLASH_MTP_COHORT_NORM",
    "VESPERFORGE_FLASH_PREFILL_CACHE_GIB",
    "VESPERFORGE_FLASH_PREFILL_CHUNK",
    "VESPERFORGE_FLASH_PREFILL_GROUP",
    "VESPERFORGE_FLASH_PREFILL_GROUP8",
    "VESPERFORGE_FLASH_PREFILL_GROUP8_LONG",
    "VESPERFORGE_FLASH_PREFILL_PAIR",
    "VESPERFORGE_FLASH_QSA_SELECT_KEEP",
    "VESPERFORGE_FLASH_ROUTER_GEMV_BATCH",
    "VESPERFORGE_GDN_DENSE_FUSED",
    "VESPERFORGE_GLM_DECODE_ASYNC_INTERVAL",
    "VESPERFORGE_GLM_DECODE_ASYNC_LAYERS",
    "VESPERFORGE_GLM_DECODE_BATCH_ROUTED_MOE",
    "VESPERFORGE_GLM_DECODE_BATCH_SHARED_MOE",
    "VESPERFORGE_GLM_DECODE_DEFER_SPARSE",
    "VESPERFORGE_GLM_DECODE_EARLY_EVAL",
    "VESPERFORGE_GLM_DECODE_FUSED_HC",
    "VESPERFORGE_GLM_DECODE_FUSED_KDA",
    "VESPERFORGE_GLM_DECODE_FUSED_MOE",
    "VESPERFORGE_GLM_DECODE_HEAD_TILES",
    "VESPERFORGE_GLM_DECODE_ROUTER_VERIFY",
    "VESPERFORGE_GLM_DECODE_VERIFY_CACHE",
    "VESPERFORGE_GLM_DECODE_VERIFY_G6",
    "VESPERFORGE_GLM_DECODE_VERIFY_MOE",
    "VESPERFORGE_GLM_DENSE_FUSED",
    "VESPERFORGE_GLM_FUSED_POOL_SCORE",
    "VESPERFORGE_GLM_HC_FAST_SINKHORN",
    "VESPERFORGE_GLM_HC_PREFILL",
    "VESPERFORGE_GLM_HC_PREFILL_STOCK_TREE",
    "VESPERFORGE_GLM_KDA_COHORT",
    "VESPERFORGE_GLM_KDA_PREFILL_PREWORK",
    "VESPERFORGE_GLM_KDA_SCAN_ROWS",
    "VESPERFORGE_GLM_KDA_SPLIT_QKV",
    "VESPERFORGE_GLM_MLA_HEAD_QMV",
    "VESPERFORGE_GLM_MLA_MULTI_QMV",
    "VESPERFORGE_GLM_MTP",
    "VESPERFORGE_GLM_PREFILL_CHUNK",
    "VESPERFORGE_GLM_PREFILL_GROUP",
    "VESPERFORGE_GLM_PREFILL_INDEXED_NAX",
    "VESPERFORGE_GLM_PREFILL_LAYER_PAIRS",
    "VESPERFORGE_GLM_PREFILL_OWN_CONV_TAIL",
    "VESPERFORGE_GLM_PREFILL_PHASES",
    "VESPERFORGE_GLM_PREFILL_PREWARM",
    "VESPERFORGE_GLM_PREFILL_RADIX_REFINE_BIN",
    "VESPERFORGE_GLM_PREFILL_ROLLING_PIPE",
    "VESPERFORGE_GLM_PREFILL_SORT_MOE",
    "VESPERFORGE_GLM_PREFILL_SPARSE_TILES",
    "VESPERFORGE_GLM_PREFILL_VERIFY_CONV_TAIL",
    "VESPERFORGE_GLM_VERIFY_FAST_SELECT",
    "VESPERFORGE_GLM_VERIFY_MLA_DECODE_SDPA",
    "VESPERFORGE_INKLING2_BATCH_PROPOSE",
    "VESPERFORGE_INKLING_PREFILL_CHUNK",
    "VESPERFORGE_MOSS_ASYNC_BLOCKS",
    "VESPERFORGE_MOSS_COMPILED_RESIDUAL",
    "VESPERFORGE_MOSS_COMPILED_SITU",
    "VESPERFORGE_MOSS_FUSED_RESIDUAL_NORM",
    "VESPERFORGE_MOSS_PAIRED_CFG",
    "VESPERFORGE_MOSS_PRECAST_FP32",
    "VESPERFORGE_MOSS_SEQUENTIAL",
    "VESPERFORGE_MOSS_TEXT_STREAM",
    "VESPERFORGE_MOSS_TIMING",
    "VESPERFORGE_MTP_DRAFT_VOCAB",
    "VESPERFORGE_MTP_HIDDEN",
    "VESPERFORGE_MTP_PAIR_SDPA",
    "VESPERFORGE_PLE_FUSED_RMS",
    "VESPERFORGE_QSA_CENTERED_NORM",
    "VESPERFORGE_QSA_CENTERED_NORM_ROPE",
    "VESPERFORGE_QSA_KEY_SELECT_KEEP",
    "VESPERFORGE_QSA_MAX_SCORE_ENTRIES",
    "VESPERFORGE_QSA_PAGED",
    "VESPERFORGE_QSA_PAGED_SLOTS",
    "VESPERFORGE_QSA_PAGED_STATS",
    "VESPERFORGE_QSA_PREFILL_SELECT",
    "VESPERFORGE_QWEN27_DECODE_EVAL_GROUP",
    "VESPERFORGE_QWEN27_PREFILL_BATCH",
    "VESPERFORGE_QWEN27_PREFILL_CHUNK",
    "VESPERFORGE_QWEN27_PREFILL_EVAL_GROUP",
    "VESPERFORGE_QWEN27_PREFILL_FENCE",
    "VESPERFORGE_QWEN27_SHARED_ATTENTION",
    "VESPERFORGE_QWEN_COHORT_ROWS",
    "VESPERFORGE_STREAM_LOW_WATERMARK_MIB",
    "VF_COMMIT",
    "VF_HARNESS_URL",
    "VF_MEDIA_FIXTURE",
];

#[derive(Default)]
struct RustEnvVarScan {
    in_test: usize,
    prod_vars: BTreeSet<String>,
    test_refs: BTreeSet<String>,
}

impl RustEnvVarScan {
    fn scoped(&mut self, attrs: &[syn::Attribute], walk: impl FnOnce(&mut Self)) {
        let test = is_test(attrs);
        self.in_test += usize::from(test);
        walk(self);
        self.in_test -= usize::from(test);
    }
}

impl<'ast> Visit<'ast> for RustEnvVarScan {
    fn visit_attribute(&mut self, _: &'ast syn::Attribute) {}

    fn visit_item_mod(&mut self, item: &'ast syn::ItemMod) {
        self.scoped(&item.attrs, |scan| visit::visit_item_mod(scan, item));
    }

    fn visit_item_fn(&mut self, item: &'ast syn::ItemFn) {
        self.scoped(&item.attrs, |scan| visit::visit_item_fn(scan, item));
    }

    fn visit_impl_item_fn(&mut self, item: &'ast syn::ImplItemFn) {
        self.scoped(&item.attrs, |scan| visit::visit_impl_item_fn(scan, item));
    }

    fn visit_item_impl(&mut self, item: &'ast syn::ItemImpl) {
        self.scoped(&item.attrs, |scan| visit::visit_item_impl(scan, item));
    }

    fn visit_item_const(&mut self, item: &'ast syn::ItemConst) {
        self.scoped(&item.attrs, |scan| visit::visit_item_const(scan, item));
    }

    fn visit_item_static(&mut self, item: &'ast syn::ItemStatic) {
        self.scoped(&item.attrs, |scan| visit::visit_item_static(scan, item));
    }

    fn visit_item_struct(&mut self, item: &'ast syn::ItemStruct) {
        self.scoped(&item.attrs, |scan| visit::visit_item_struct(scan, item));
    }

    fn visit_item_enum(&mut self, item: &'ast syn::ItemEnum) {
        self.scoped(&item.attrs, |scan| visit::visit_item_enum(scan, item));
    }

    fn visit_item_trait(&mut self, item: &'ast syn::ItemTrait) {
        self.scoped(&item.attrs, |scan| visit::visit_item_trait(scan, item));
    }

    fn visit_item_macro(&mut self, item: &'ast syn::ItemMacro) {
        self.scoped(&item.attrs, |scan| visit::visit_item_macro(scan, item));
    }

    fn visit_lit_str(&mut self, lit: &'ast syn::LitStr) {
        let value = lit.value();
        if self.in_test > 0 {
            collect_env_var_tokens(&value, &mut self.test_refs);
        } else if is_env_var_name(&value) {
            self.prod_vars.insert(value);
        }
    }

    fn visit_lit_byte_str(&mut self, lit: &'ast syn::LitByteStr) {
        let bytes = lit.value();
        let value = String::from_utf8_lossy(&bytes);
        if self.in_test > 0 {
            collect_env_var_tokens(&value, &mut self.test_refs);
        } else if is_env_var_name(&value) {
            self.prod_vars.insert(value.into_owned());
        }
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        let text = mac.tokens.to_string();
        if self.in_test > 0 {
            collect_env_var_tokens(&text, &mut self.test_refs);
        } else {
            collect_quoted_env_vars(&text, &mut self.prod_vars);
        }
        visit::visit_macro(self, mac);
    }
}

fn scan_rust_env_vars(text: &str) -> (BTreeSet<String>, BTreeSet<String>) {
    let file = syn::parse_file(text).unwrap();
    let mut scan = RustEnvVarScan::default();
    scan.visit_file(&file);
    (scan.prod_vars, scan.test_refs)
}

#[test]
fn env_var_unreferenced_allowlist() {
    assert!(
        ENV_VAR_UNREFERENCED_ALLOWLIST.windows(2).all(|w| w[0] < w[1]),
        "ENV_VAR_UNREFERENCED_ALLOWLIST must be strictly sorted and deduplicated"
    );
    let (prod_sample, test_sample) = scan_rust_env_vars(
        r#"
            #[cfg(test)]
            mod tests {
                const REF: &str = "VESPERFORGE_COVERED";
            }
            fn after_cfg_test() {
                let _ = std::env::var("VESPERFORGE_COVERED");
                let _ = std::env::var("VESPERFORGE_AFTER_TESTS");
            }
        "#,
    );
    assert!(prod_sample.contains("VESPERFORGE_AFTER_TESTS"));
    assert!(prod_sample.contains("VESPERFORGE_COVERED"));
    assert!(test_sample.contains("VESPERFORGE_COVERED"));
    assert!(!test_sample.contains("VESPERFORGE_AFTER_TESTS"));

    let repo = root().join("../..");
    let mut prod_dirs = vec![repo.join("src"), repo.join("native")];
    let mut ref_dirs = vec![repo.join("tests"), repo.join("tools"), repo.join("docs")];
    for crates_root in [repo.join("crates"), repo.join("web/crates")] {
        for entry in fs::read_dir(&crates_root).unwrap() {
            let dir = entry.unwrap().path();
            if dir.join("src").is_dir() {
                prod_dirs.push(dir.join("src"));
            }
            if dir.join("tests").is_dir() {
                ref_dirs.push(dir.join("tests"));
            }
        }
    }

    let mut prod_vars = BTreeSet::new();
    let mut referenced = BTreeSet::new();
    for dir in prod_dirs {
        let mut files = Vec::new();
        collect_files_recursive(&dir, &mut files);
        for path in files {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if !matches!(ext, "rs" | "cpp" | "hpp" | "h" | "mm") {
                continue;
            }
            let text = fs::read_to_string(&path).unwrap();
            let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if file_name.ends_with("_tests.rs") || file_name == "tests.rs" {
                collect_env_var_tokens(&text, &mut referenced);
                continue;
            }
            if ext == "rs" {
                if text.contains("VESPERFORGE_") || text.contains("VF_") {
                    let (prod, tests) = scan_rust_env_vars(&text);
                    prod_vars.extend(prod);
                    referenced.extend(tests);
                }
            } else {
                collect_quoted_env_vars(&text, &mut prod_vars);
            }
        }
    }

    for dir in ref_dirs {
        let mut files = Vec::new();
        collect_files_recursive(&dir, &mut files);
        for path in files {
            if path.ends_with("crates/vf-harness/tests/architecture.rs") {
                continue;
            }
            if fs::metadata(&path).map(|m| m.len()).unwrap_or(u64::MAX) > 5_000_000 {
                continue;
            }
            if let Ok(text) = fs::read_to_string(&path) {
                collect_env_var_tokens(&text, &mut referenced);
            }
        }
    }
    for doc in ["AGENTS.md", "README.md"] {
        let path = repo.join(doc);
        if path.is_file() {
            let text = fs::read_to_string(&path).unwrap();
            collect_env_var_tokens(&text, &mut referenced);
        }
    }

    let actual: BTreeSet<String> = prod_vars.difference(&referenced).cloned().collect();
    let expected: BTreeSet<String> = ENV_VAR_UNREFERENCED_ALLOWLIST
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    let added: Vec<_> = actual.difference(&expected).collect();
    let removed: Vec<_> = expected.difference(&actual).collect();
    assert!(
        added.is_empty() && removed.is_empty(),
        "production env var allowlist drift.\nNew unreferenced switches (document or test them): {added:#?}\nStale allowlist entries (delete from ENV_VAR_UNREFERENCED_ALLOWLIST to tighten): {removed:#?}"
    );
}
