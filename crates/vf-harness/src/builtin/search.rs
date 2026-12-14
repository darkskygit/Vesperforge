//! Read-only workspace path and text search.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

use regex::{Regex, RegexBuilder};
use serde::Deserialize;
use serde_json::{Value, json};
use vf_harness_proto::tree::ExecClass;

use super::tools::{effective_policy, resolve_for_tool, spec};
use crate::ext::{BoxFuture, Tool, ToolCtx, ToolOutput, ToolSpec};
use crate::sandbox::{SandboxPolicy, resolve_existing_or_lexical};

pub(super) const SEARCH_TOOLS: &str = "core.tools";
const WALK_ENTRIES: usize = 100_000;
const WALK_DEPTH: usize = 24;
const FILE_BYTES: usize = 4 * 1024 * 1024;
const REGEX_BYTES: usize = 4 * 1024 * 1024;
const LINE_BYTES: usize = 500;
const FOOTER_BYTES: usize = 160;

pub(super) struct Search(ToolSpec, Option<SandboxPolicy>);

impl Search {
    pub(super) fn new(grep: bool, policy: Option<SandboxPolicy>) -> Self {
        let mut fields = json!({
            "pattern": { "type": "string", "minLength": 1 },
            "path": { "type": "string", "default": "." },
            "include_hidden": { "type": "boolean", "default": false },
            "offset": { "type": "integer", "minimum": 1, "default": 1 },
            "limit": { "type": "integer", "minimum": 1, "description": "Page size. Set it for up to 64 KiB of output." }
        });
        let (name, description) = if grep {
            fields["glob"] = json!({ "type": "string", "minLength": 1 });
            fields["literal"] = json!({ "type": "boolean", "default": false });
            fields["case_insensitive"] = json!({ "type": "boolean", "default": false });
            fields["context"] =
                json!({ "type": "integer", "minimum": 0, "maximum": 5, "default": 0 });
            fields["output_mode"] = json!({
                "type": "string", "enum": ["content", "files_with_matches", "count"], "default": "content"
            });
            (
                "grep",
                "Search text with a regular expression or literal string. Content pages default to 100 matches. Use count or files_with_matches for one row per file.",
            )
        } else {
            (
                "glob",
                "List workspace files matching a glob. Patterns without a slash match basenames at any depth. Pages default to 200 paths.",
            )
        };
        let schema = json!({
            "type": "object", "properties": fields, "required": ["pattern"], "additionalProperties": false
        });
        Self(spec(name, description, ExecClass::Read, schema), policy)
    }
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Query {
    pattern: String,
    path: Option<String>,
    include_hidden: bool,
    offset: Option<usize>,
    limit: Option<usize>,
    glob: Option<String>,
    literal: bool,
    case_insensitive: bool,
    context: usize,
    output_mode: Mode,
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Mode {
    #[default]
    Content,
    FilesWithMatches,
    Count,
}

impl Tool for Search {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let Some(fields) = args.as_object() else {
                return ToolOutput::error("Expected an object.");
            };
            for (key, value) in fields {
                if self.0.parameters["properties"].get(key).is_none() || value.is_null() {
                    return ToolOutput::error(format!("Invalid argument {key}."));
                }
            }
            let query: Query = match serde_json::from_value(args) {
                Ok(query) => query,
                Err(err) => return ToolOutput::error(format!("Invalid arguments: {err}")),
            };
            if query.pattern.is_empty()
                || query.glob.as_deref() == Some("")
                || query.offset == Some(0)
                || query.limit == Some(0)
                || query.context > 5
            {
                return ToolOutput::error(
                    "Expected nonempty patterns, positive offset and limit, and context from 0 to 5.",
                );
            }
            let (ctx, policy) = (ctx.clone(), self.1.clone());
            let grep = self.0.name == "grep";
            tokio::task::spawn_blocking(move || run(&ctx, policy.as_ref(), query, grep))
                .await
                .unwrap_or_else(|err| Err(ToolOutput::error(format!("Search failed: {err}"))))
                .unwrap_or_else(|out| out)
        })
    }
}

fn regex(pattern: &str, case_insensitive: bool) -> Result<Regex, ToolOutput> {
    RegexBuilder::new(pattern)
        .size_limit(REGEX_BYTES)
        .dfa_size_limit(REGEX_BYTES)
        .case_insensitive(case_insensitive)
        .build()
        .map_err(|err| ToolOutput::error(format!("Invalid pattern: {err}")))
}

fn glob(pattern: &str) -> Result<Regex, ToolOutput> {
    let pattern = pattern.trim_start_matches("./");
    let mut source = r"\A".to_owned();
    if !pattern.contains('/') {
        source.push_str("(?:[^/]+/)*");
    }
    let mut chars = pattern.chars().peekable();
    let mut alternatives = false;
    while let Some(c) = chars.next() {
        match c {
            '*' if chars.next_if_eq(&'*').is_some() => {
                if chars.next_if_eq(&'/').is_some() {
                    source.push_str("(?:[^/]*/)*");
                } else {
                    source.push_str("(?s:.*)");
                }
            }
            '*' => source.push_str("[^/]*"),
            '?' => source.push_str("[^/]"),
            '[' => {
                source.push_str("[[^/]&&[");
                if chars.next_if_eq(&'!').is_some() {
                    source.push('^');
                }
                while let Some(c) = chars.next_if(|c| *c != ']') {
                    if c == '-' {
                        source.push(c);
                    } else {
                        source.push_str(&regex::escape(&c.to_string()));
                    }
                }
                chars
                    .next()
                    .ok_or_else(|| ToolOutput::error("Unclosed glob character class."))?;
                source.push_str("]]");
            }
            '{' if !alternatives => {
                alternatives = true;
                source.push_str("(?:");
            }
            '}' if alternatives => {
                alternatives = false;
                source.push(')');
            }
            '{' | '}' => return Err(ToolOutput::error("Invalid glob alternatives.")),
            ',' if alternatives => source.push('|'),
            '\\' => {
                let next = chars
                    .next()
                    .ok_or_else(|| ToolOutput::error("Incomplete glob escape."))?;
                source.push_str(&regex::escape(&next.to_string()));
            }
            _ => source.push_str(&regex::escape(&c.to_string())),
        }
    }
    if alternatives {
        return Err(ToolOutput::error("Unclosed glob alternatives."));
    }
    source.push_str(r"\z");
    regex(&source, false)
}

fn denied(path: &Path, denials: &[(PathBuf, PathBuf)]) -> bool {
    denials
        .iter()
        .any(|(lexical, real)| path.starts_with(lexical) || path.starts_with(real))
}

fn is_git_metadata(path: &Path) -> bool {
    path.components()
        .any(|part| part.as_os_str().eq_ignore_ascii_case(".git"))
}

fn visible(path: &str, hidden: bool) -> bool {
    path.split('/').all(|name| {
        !matches!(name, "" | "." | "..")
            && !name.eq_ignore_ascii_case(".git")
            && (hidden || !name.starts_with('.'))
    })
}

fn git_files(root: &Path, hidden: bool) -> Option<Vec<String>> {
    let mut git = Command::new("git");
    for (key, _) in std::env::vars_os() {
        if key.to_str().is_some_and(|key| key.starts_with("GIT_")) {
            git.env_remove(key);
        }
    }
    let output = git
        .env("GIT_OPTIONAL_LOCKS", "0")
        .arg("-C")
        .arg(root)
        .args(["-c", "core.fsmonitor=false", "ls-files"])
        .args(["--cached", "--others", "--exclude-standard", "-z"])
        .output()
        .ok()?;
    output.status.success().then(|| {
        output
            .stdout
            .split(|&b| b == 0)
            .filter_map(|p| std::str::from_utf8(p).ok())
            .filter(|p| visible(p, hidden))
            .map(str::to_owned)
            .collect()
    })
}

fn walk(
    root: &Path,
    hidden: bool,
    denials: &[(PathBuf, PathBuf)],
) -> Result<Vec<String>, ToolOutput> {
    let mut paths = Vec::new();
    let mut dirs = vec![(PathBuf::new(), 0)];
    let mut visited = 0;
    while let Some((dir, depth)) = dirs.pop() {
        let entries = match fs::read_dir(root.join(&dir)) {
            Ok(entries) => entries,
            Err(err) if depth == 0 => {
                return Err(ToolOutput::error(format!("Cannot list search path: {err}")));
            }
            Err(_) => continue,
        };
        for entry in entries {
            visited += 1;
            if visited > WALK_ENTRIES {
                return Err(ToolOutput::error(
                    "Search visited more than 100000 entries. Choose a narrower path.",
                ));
            }
            let Ok(entry) = entry else { continue };
            let name = entry.file_name();
            let Some(name) = name.to_str().filter(|name| visible(name, hidden)) else {
                continue;
            };
            let path = dir.join(name);
            if denied(&root.join(&path), denials) {
                continue;
            }
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_dir() {
                if depth < WALK_DEPTH && name != "target" && name != "node_modules" {
                    dirs.push((path, depth + 1));
                }
            } else if kind.is_file() || kind.is_symlink() {
                paths.push(display_path(&path));
            }
        }
    }
    Ok(paths)
}

fn display_path(path: &Path) -> String {
    path.to_string_lossy().replace(std::path::MAIN_SEPARATOR, "/")
}

fn checked_file(path: &Path, root: &Path, denials: &[(PathBuf, PathBuf)]) -> Option<PathBuf> {
    let real = path.canonicalize().ok()?;
    (real.starts_with(root)
        && !is_git_metadata(&real)
        && !denied(path, denials)
        && !denied(&real, denials)
        && real.is_file())
    .then_some(real)
}

fn read_text(path: &Path) -> Option<Vec<u8>> {
    let mut opts = File::options();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
    }
    let mut file = opts.open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() > FILE_BYTES as u64 {
        return None;
    }
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    file.by_ref().take(8192).read_to_end(&mut bytes).ok()?;
    if bytes.contains(&0) {
        return None;
    }
    file.take((FILE_BYTES + 1 - bytes.len()) as u64)
        .read_to_end(&mut bytes)
        .ok()?;
    (bytes.len() <= FILE_BYTES).then_some(bytes)
}

struct Page {
    first: usize,
    limit: usize,
    bytes: usize,
    total: usize,
    shown: usize,
    text: String,
}

impl Page {
    fn wants(&mut self) -> bool {
        self.total += 1;
        self.total >= self.first && self.shown < self.limit
    }

    fn push(&mut self, row: &str) {
        // Reserve room for the footer before accepting another whole row.
        if self.text.len() + row.len() + 1 > self.bytes - FOOTER_BYTES {
            self.limit = self.shown;
            return;
        }
        if !row.is_empty() {
            if !self.text.is_empty() {
                self.text.push('\n');
            }
            self.text.push_str(row);
        }
        self.shown += 1;
    }

    fn finish(mut self, noun: &str, empty: &str, action: &str) -> ToolOutput {
        if self.total < self.first {
            return ToolOutput::ok(empty);
        }
        let end = self.first - 1 + self.shown;
        if end < self.total {
            if !self.text.is_empty() {
                self.text.push('\n');
            }
            self.text.push_str(&format!(
                "[Showing {noun} {}-{end} of {}. Pass offset={} to {action} more.]",
                self.first,
                self.total,
                end + 1
            ));
        }
        ToolOutput::ok(self.text)
    }
}

fn content(page: &mut Page, name: &str, text: &str, re: &Regex, context: usize) {
    // One match and its context must be able to fit on an empty page, even for a deep path.
    let rows_per_page = (page.bytes - FOOTER_BYTES) / (name.len() + LINE_BYTES + 64);
    let context = context.min(rows_per_page.saturating_sub(1) / 2);
    let mut lines = text.lines();
    let mut next = 0;
    for (line, value) in text.lines().enumerate() {
        if !re.is_match(value) || !page.wants() {
            continue;
        }
        let start = line.saturating_sub(context).max(next);
        let end = line + context + 1;
        let split = context > 0 && !page.text.is_empty() && (next == 0 || start > next);
        let mut row = String::from(if split { "--\n" } else { "" });
        for (number, value) in (start + 1..=end).zip(lines.by_ref().skip(start - next)) {
            let cut = value.floor_char_boundary(LINE_BYTES);
            let suffix = if value.len() > LINE_BYTES { "... [line truncated]" } else { "" };
            let sep = if context == 0 || re.is_match(value) { ':' } else { '-' };
            writeln!(row, "{name}{sep}{number}{sep}{}{suffix}", &value[..cut])
                .expect("writing to a string");
        }
        row.pop();
        next = end;
        page.push(&row);
    }
}

fn run(
    ctx: &ToolCtx,
    policy: Option<&SandboxPolicy>,
    query: Query,
    grep: bool,
) -> Result<ToolOutput, ToolOutput> {
    let root = resolve_for_tool(ctx, query.path.as_deref().unwrap_or("."), policy, false)?;
    let path_error = |err| ToolOutput::error(format!("Cannot open search path: {err}"));
    let real = root.canonicalize().map_err(path_error)?;
    let workspace = ctx.workspace.canonicalize().map_err(path_error)?;
    let prefix = real.strip_prefix(&workspace).unwrap_or(&real);
    if real != root {
        let raw = real
            .to_str()
            .ok_or_else(|| ToolOutput::error("Target path must be UTF-8."))?;
        resolve_for_tool(ctx, raw, policy, false)?;
    }
    let policy = effective_policy(policy, ctx).map_err(|err| ToolOutput::error(err.to_string()))?;
    let denials = policy
        .denied_read_paths
        .iter()
        .map(|path| resolve_existing_or_lexical(Path::new(path)))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|err| ToolOutput::error(err.to_string()))?;
    let empty = match grep {
        true => "No matches found.",
        false => "No files matched.",
    };
    if is_git_metadata(&root) || is_git_metadata(&real) {
        return Ok(ToolOutput::ok(empty));
    }
    let (filter, matcher) = if grep {
        let filter = query.glob.as_deref().map(glob).transpose()?;
        let mut pattern = query.pattern;
        if query.literal {
            pattern = regex::escape(&pattern);
        }
        (filter, Some(regex(&pattern, query.case_insensitive)?))
    } else {
        (Some(glob(&query.pattern)?), None)
    };
    let directory = real.is_dir();
    let (base, mut paths) = if directory {
        let paths = match git_files(&real, query.include_hidden) {
            Some(paths) => paths,
            None => walk(&real, query.include_hidden, &denials)?,
        };
        (root.as_path(), paths)
    } else if grep
        && let (Some(parent), Some(name)) =
            (root.parent(), root.file_name().and_then(|s| s.to_str()))
    {
        (parent, vec![name.to_owned()])
    } else {
        return Ok(ToolOutput::ok(empty));
    };
    paths.sort_unstable();
    paths.dedup();

    let (default, max, noun, action) = match (grep, query.output_mode) {
        (false, _) => (200, 1000, "paths", "list"),
        (true, Mode::Content) => (100, 500, "matches", "read"),
        (true, _) => (100, 1000, "files", "read"),
    };
    let mut page = Page {
        first: query.offset.unwrap_or(1),
        limit: query.limit.unwrap_or(default).min(max),
        bytes: if query.limit.is_some() { 64 * 1024 } else { 32 * 1024 },
        total: 0,
        shown: 0,
        text: String::new(),
    };
    for name in paths {
        if filter.as_ref().is_some_and(|re| !re.is_match(&name)) {
            continue;
        }
        let Some(file) = checked_file(&base.join(&name), &real, &denials) else {
            continue;
        };
        let label = if directory { prefix.join(&name) } else { prefix.to_owned() };
        let name = display_path(&label);
        let Some(re) = &matcher else {
            if page.wants() {
                page.push(&name);
            }
            continue;
        };
        let Some(bytes) = read_text(&file) else {
            continue;
        };
        let text = String::from_utf8_lossy(&bytes);
        match query.output_mode {
            Mode::Content => content(&mut page, &name, &text, re, query.context),
            Mode::FilesWithMatches => {
                if text.lines().any(|line| re.is_match(line)) && page.wants() {
                    page.push(&name);
                }
            }
            Mode::Count => {
                let count = text.lines().filter(|line| re.is_match(line)).count();
                if count > 0 && page.wants() {
                    page.push(&format!("{name}:{count}"));
                }
            }
        }
    }
    Ok(page.finish(noun, empty, action))
}

#[cfg(test)]
mod tests;
