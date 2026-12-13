//! Workspace rule files (`AGENTS.md`, else `CLAUDE.md`), skill files (`SKILL.md`) and the file
//! index behind `@file`. Every path stays inside the canonical workspace root: a link whose real
//! path leaves it is skipped.

use std::collections::HashSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde::Serialize;

use super::tools::resolve;

/// Rule file names of one directory, in the order they are tried.
pub const RULE_FILES: [&str; 2] = ["AGENTS.md", "CLAUDE.md"];

/// Largest rule file sent whole. A larger one is cut at this size with a line that says so.
pub const RULE_LIMIT: usize = 32 * 1024;

/// Directories whose `*/SKILL.md` files are skills, relative to the workspace root.
pub const SKILL_DIRS: [&str; 3] = [".agents/skills", ".claude/skills", ".vf/skills"];

/// Largest `SKILL.md` read. Only its front matter is used.
const SKILL_LIMIT: u64 = 64 * 1024;

/// Most entries a walk of a directory outside Git visits, and how deep it goes.
const WALK_ENTRIES: usize = 50_000;
const WALK_DEPTH: usize = 16;

/// Directory names a walk outside Git never enters.
const WALK_SKIP: [&str; 3] = [".git", "target", "node_modules"];

/// One rule file. `dir` is its directory relative to the workspace root, empty for the root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuleFile {
    pub dir: String,
    pub name: &'static str,
    pub text: String,
}

impl RuleFile {
    /// The system message that carries the file.
    pub fn message(&self) -> String {
        if self.dir.is_empty() {
            format!("Workspace rules from {}:\n\n{}", self.name, self.text)
        } else {
            format!(
                "Rules for files under {dir}/ from {dir}/{}:\n\n{}",
                self.name,
                self.text,
                dir = self.dir
            )
        }
    }
}

fn inside(root: &Path, path: &Path) -> Option<PathBuf> {
    path.canonicalize()
        .ok()
        .filter(|real| real.starts_with(root))
}

/// Reads at most `limit` bytes of `path` and says whether more followed.
fn read_bounded(path: &Path, limit: u64) -> Option<(Vec<u8>, bool)> {
    let mut bytes = Vec::new();
    fs::File::open(path)
        .ok()?
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    let cut = bytes.len() as u64 > limit;
    bytes.truncate(limit as usize);
    Some((bytes, cut))
}

/// The rule file of `dir` under the canonical `root`: the first of `RULE_FILES` that is a file
/// inside `root`. Text over `RULE_LIMIT` bytes is cut at a character boundary.
pub fn rule_file(root: &Path, dir: &Path) -> Option<RuleFile> {
    let rel = dir.strip_prefix(root).ok()?;
    let rel = rel.to_str()?.replace('\\', "/");
    RULE_FILES.iter().find_map(|name| {
        let real = inside(root, &dir.join(name)).filter(|real| real.is_file())?;
        let (bytes, cut) = read_bounded(&real, RULE_LIMIT as u64)?;
        let mut text = String::from_utf8_lossy(&bytes).into_owned();
        if cut {
            let keep = text.floor_char_boundary(RULE_LIMIT.min(text.len()));
            text.truncate(keep);
            text.push_str(&format!(
                "\n[truncated: {name} is larger than {RULE_LIMIT} bytes and the rest is left out]"
            ));
        }
        Some(RuleFile {
            dir: rel.clone(),
            name,
            text,
        })
    })
}

/// Directories strictly below `root` that lead to the directory of the tool path `raw`,
/// shallowest first. A path that leaves `root`, also through a link, has none.
pub fn rule_dirs(root: &Path, raw: &str) -> Vec<PathBuf> {
    let Ok(target) = resolve(root, raw) else {
        return Vec::new();
    };
    let Some(dir) = target.parent() else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = dir
        .ancestors()
        .take_while(|dir| *dir != root && dir.starts_with(root))
        .filter(|dir| inside(root, dir).is_some())
        .map(Path::to_path_buf)
        .collect();
    dirs.reverse();
    dirs
}

/// Rule files of the directories the tool paths in `raws` lead to, each directory once, in the
/// order the paths name them. Each entry keeps the index of the first path that led to it.
pub fn touched_rules<'a>(
    root: &Path,
    raws: impl IntoIterator<Item = &'a str>,
) -> Vec<(usize, RuleFile)> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for (index, raw) in raws.into_iter().enumerate() {
        for dir in rule_dirs(root, raw) {
            if seen.insert(dir.clone())
                && let Some(rule) = rule_file(root, &dir)
            {
                out.push((index, rule));
            }
        }
    }
    out
}

/// One skill file of the workspace.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Skill {
    pub name: String,
    pub description: String,
    /// The `SKILL.md` path relative to the workspace root.
    pub path: String,
}

/// Reads `name` and `description` from the front matter of a `SKILL.md`. Values are single line
/// scalars, quoted or plain. Anything else is ignored, and a file without a closed front matter
/// or a `name` is no skill.
pub fn parse_skill(text: &str) -> Option<(String, String)> {
    let mut lines = text.strip_prefix('\u{feff}').unwrap_or(text).lines();
    if lines.next()?.trim_end() != "---" {
        return None;
    }
    let (mut name, mut description) = (None, None);
    for line in lines {
        if line.trim_end() == "---" {
            let name: String = name.filter(|name: &String| !name.is_empty())?;
            return Some((name, description.unwrap_or_default()));
        }
        if line.starts_with([' ', '\t']) {
            continue;
        }
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let value = value.trim();
        let value = ['"', '\'']
            .iter()
            .find_map(|q| value.strip_prefix(*q)?.strip_suffix(*q))
            .unwrap_or(value)
            .to_owned();
        match key.trim() {
            "name" => name = Some(value),
            "description" => description = Some(value),
            _ => {}
        }
    }
    None
}

/// Skills under `SKILL_DIRS` of `workspace`, sorted by name and then path. A file that cannot be
/// read or parsed is skipped.
pub fn skills(workspace: &Path) -> Vec<Skill> {
    let Ok(root) = workspace.canonicalize() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for base in SKILL_DIRS {
        let Ok(entries) = fs::read_dir(root.join(base)) else {
            continue;
        };
        for entry in entries.flatten() {
            let file = entry.path().join("SKILL.md");
            let Some(real) = inside(&root, &file).filter(|real| real.is_file()) else {
                continue;
            };
            let Some((bytes, _)) = read_bounded(&real, SKILL_LIMIT) else {
                continue;
            };
            let Some((name, description)) = parse_skill(&String::from_utf8_lossy(&bytes)) else {
                continue;
            };
            let Some(path) = file
                .strip_prefix(&root)
                .ok()
                .and_then(Path::to_str)
                .map(|path| path.replace('\\', "/"))
            else {
                continue;
            };
            out.push(Skill {
                name,
                description,
                path,
            });
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));
    out
}

/// Workspace paths from Git: tracked files and untracked files that `.gitignore` keeps.
/// `None` when `root` is not in a Git work tree or Git fails.
fn git_files(root: &Path) -> Option<Vec<String>> {
    let mut git = Command::new("git");
    // The listing reads the workspace's own repository with no lock, no index refresh and no
    // file system monitor program from its config.
    for var in [
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_NAMESPACE",
        "GIT_CONFIG_PARAMETERS",
        "GIT_CONFIG_COUNT",
    ] {
        git.env_remove(var);
    }
    let out = git
        .env("GIT_OPTIONAL_LOCKS", "0")
        .arg("-C")
        .arg(root)
        .args(["-c", "core.fsmonitor=false"])
        .args([
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|out| out.status.success())?;
    let mut seen = HashSet::new();
    Some(
        out.stdout
            .split(|byte| *byte == 0)
            .filter(|path| !path.is_empty())
            .filter_map(|path| std::str::from_utf8(path).ok())
            .filter(|path| seen.insert(*path))
            .map(str::to_owned)
            .collect(),
    )
}

/// Workspace paths from a bounded walk that never follows a link and skips `WALK_SKIP`.
fn walk_files(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    let mut visited = 0usize;
    while let Some((dir, depth)) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<_> = entries.flatten().collect();
        entries.sort_by_key(fs::DirEntry::file_name);
        for entry in entries {
            visited += 1;
            if visited > WALK_ENTRIES {
                return out;
            }
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            let path = entry.path();
            if kind.is_dir() {
                let skip = entry
                    .file_name()
                    .to_str()
                    .is_none_or(|name| WALK_SKIP.contains(&name));
                if !skip && depth + 1 < WALK_DEPTH {
                    stack.push((path, depth + 1));
                }
            } else if let Some(rel) = path.strip_prefix(root).ok().and_then(Path::to_str) {
                out.push(rel.replace('\\', "/"));
            }
        }
    }
    out
}

/// How well `path` matches the lower case `query`. Lower ranks first, `None` does not match.
fn rank(path: &str, query: &str) -> Option<u8> {
    let lower = path.trim_end_matches('/').to_lowercase();
    let base = lower.rsplit('/').next().unwrap_or(&lower);
    let stem = base.rsplit_once('.').map_or(base, |(stem, _)| stem);
    if base == query || stem == query {
        Some(0)
    } else if base.starts_with(query) {
        Some(1)
    } else if base.contains(query) {
        Some(2)
    } else if lower.contains(query) {
        Some(3)
    } else {
        let mut chars = lower.chars();
        query
            .chars()
            .all(|want| chars.any(|have| have == want))
            .then_some(4)
    }
}

/// Whether the listed file `path` is a link whose real path leaves `root`.
fn escapes(root: &Path, path: &str) -> bool {
    let full = root.join(path.trim_end_matches('/'));
    fs::symlink_metadata(&full).is_ok_and(|meta| meta.file_type().is_symlink())
        && inside(root, &full).is_none()
}

/// Workspace files and directories for `@file`. A directory ends in `/`.
///
/// An empty query or one that ends in `/` lists the direct entries of that directory,
/// directories first. Any other query ranks every file and directory by exact, prefix and
/// substring match of its name, then substring and in-order match of its path, and returns the
/// best `limit`. Inside a Git work tree the list honors `.gitignore`. A link whose real path
/// leaves the workspace is left out.
pub fn files(workspace: &Path, query: &str, limit: usize) -> Vec<String> {
    let Ok(root) = workspace.canonicalize() else {
        return Vec::new();
    };
    let query = query.trim().trim_start_matches("./").to_lowercase();
    let listed = git_files(&root).unwrap_or_else(|| walk_files(&root));
    let mut entries: Vec<(u8, String)> = if query.is_empty() || query.ends_with('/') {
        let mut seen = HashSet::new();
        listed
            .iter()
            .filter(|path| {
                path.is_char_boundary(query.len().min(path.len()))
                    && path.len() >= query.len()
                    && path[..query.len()].to_lowercase() == query
            })
            .filter_map(|path| {
                let rest = &path[query.len()..];
                let entry = match rest.split_once('/') {
                    Some((dir, _)) => (0, format!("{}{dir}/", &path[..query.len()])),
                    None => (1, path.clone()),
                };
                seen.insert(entry.1.clone()).then_some(entry)
            })
            .collect()
    } else {
        let mut dirs = HashSet::new();
        for path in &listed {
            let mut end = 0;
            while let Some(slash) = path[end..].find('/') {
                end += slash + 1;
                dirs.insert(path[..end].to_owned());
            }
        }
        listed
            .into_iter()
            .chain(dirs)
            .filter_map(|path| Some((rank(&path, &query)?, path)))
            .collect()
    };
    entries.sort_by(|(a, pa), (b, pb)| {
        a.cmp(b)
            .then_with(|| pa.len().cmp(&pb.len()))
            .then_with(|| pa.cmp(pb))
    });
    entries
        .into_iter()
        .map(|(_, path)| path)
        .filter(|path| !escapes(&root, path))
        .take(limit)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(root: &Path, rel: &str, text: &str) {
        let path = root.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    #[test]
    fn rules_skills_root_file_falls_back_to_claude_and_cuts_large_files() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        assert_eq!(rule_file(&root, &root), None);
        write(&root, "CLAUDE.md", "claude rules");
        let rule = rule_file(&root, &root).unwrap();
        assert_eq!(
            (rule.name, rule.text.as_str()),
            ("CLAUDE.md", "claude rules")
        );
        assert_eq!(
            rule.message(),
            "Workspace rules from CLAUDE.md:\n\nclaude rules"
        );
        write(&root, "AGENTS.md", &"é".repeat(RULE_LIMIT));
        let rule = rule_file(&root, &root).unwrap();
        assert_eq!(rule.name, "AGENTS.md");
        let (kept, marker) = rule.text.split_once("\n[truncated: ").unwrap();
        assert_eq!(kept.len(), RULE_LIMIT);
        assert!(marker.starts_with("AGENTS.md is larger than 32768 bytes"));
    }

    #[test]
    fn rules_skills_touched_rules_dedupe_ancestors_and_refuse_escapes() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        write(&root, "AGENTS.md", "root");
        write(&root, "a/AGENTS.md", "a rules");
        write(&root, "a/b/CLAUDE.md", "b rules");
        write(&root, "c/x.txt", "");
        write(outside.path(), "AGENTS.md", "outside rules");
        write(outside.path(), "in/AGENTS.md", "outside in rules");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(outside.path(), root.join("out")).unwrap();
            std::os::unix::fs::symlink(outside.path().join("AGENTS.md"), root.join("c/AGENTS.md"))
                .unwrap();
        }
        let rules = touched_rules(
            &root,
            [
                "a/b/new.rs",
                "a/one.rs",
                "../escape/AGENTS.md",
                "out/in/file.rs",
                "c/x.txt",
                "/etc/passwd",
                "a/b/again.rs",
            ],
        );
        let got: Vec<(usize, &str, &str)> = rules
            .iter()
            .map(|(index, rule)| (*index, rule.dir.as_str(), rule.text.as_str()))
            .collect();
        assert_eq!(got, [(0, "a", "a rules"), (0, "a/b", "b rules")]);
        assert_eq!(
            rules[1].1.message(),
            "Rules for files under a/b/ from a/b/CLAUDE.md:\n\nb rules"
        );
    }

    #[test]
    fn rules_skills_parse_valid_and_malformed_skill_files() {
        let cases: [(&str, Option<(&str, &str)>); 7] = [
            (
                "---\nname: lint\ndescription: Run the linter\n---\nbody",
                Some(("lint", "Run the linter")),
            ),
            (
                "---\nname: \"quoted\"\ndescription: 'single: colon'\n---\n",
                Some(("quoted", "single: colon")),
            ),
            ("---\nname: bare\n---\n", Some(("bare", ""))),
            ("---\nname: open\ndescription: never closed\n", None),
            ("name: no fence\n---\n", None),
            ("---\ndescription: no name\n---\n", None),
            ("---\nname:\n---\n", None),
        ];
        for (text, want) in cases {
            let got = parse_skill(text);
            let want = want.map(|(n, d)| (n.to_owned(), d.to_owned()));
            assert_eq!(got, want, "{text:?}");
        }
    }

    #[test]
    fn rules_skills_scan_every_skill_dir_and_skip_bad_files() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            ".agents/skills/b/SKILL.md",
            "---\nname: beta\ndescription: B\n---\n",
        );
        write(
            root,
            ".claude/skills/a/SKILL.md",
            "---\nname: alpha\ndescription: A\n---\n",
        );
        write(root, ".vf/skills/c/SKILL.md", "---\nname: gamma\n---\n");
        write(root, ".vf/skills/broken/SKILL.md", "no front matter");
        fs::write(root.join(".vf/skills/binary"), [0xff, 0xfe]).unwrap();
        fs::create_dir_all(root.join(".vf/skills/empty")).unwrap();
        write(outside.path(), "x/SKILL.md", "---\nname: outside\n---\n");
        #[cfg(unix)]
        std::os::unix::fs::symlink(outside.path().join("x"), root.join(".vf/skills/link")).unwrap();
        let got: Vec<(String, String, String)> = skills(root)
            .into_iter()
            .map(|skill| (skill.name, skill.description, skill.path))
            .collect();
        let want = [
            ("alpha", "A", ".claude/skills/a/SKILL.md"),
            ("beta", "B", ".agents/skills/b/SKILL.md"),
            ("gamma", "", ".vf/skills/c/SKILL.md"),
        ]
        .map(|(n, d, p)| (n.to_owned(), d.to_owned(), p.to_owned()));
        assert_eq!(got, want);
    }

    #[test]
    fn rules_skills_files_rank_matches_and_skip_escaping_links() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let root = dir.path();
        write(root, "src/main.rs", "");
        write(root, "src/domain/main_loop.rs", "");
        write(root, "docs/remain.md", "");
        write(root, "target/debug/main.rs", "");
        write(root, "node_modules/pkg/main.rs", "");
        write(outside.path(), "secret.rs", "");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(outside.path().join("secret.rs"), root.join("main_link.rs"))
                .unwrap();
            std::os::unix::fs::symlink(root.join("src/main.rs"), root.join("main_alias.rs"))
                .unwrap();
        }
        let got = files(root, "main", 100);
        let mut want = vec![
            "src/main.rs",
            "src/domain/main_loop.rs",
            "src/domain/",
            "docs/remain.md",
        ];
        #[cfg(unix)]
        want.insert(0, "main_alias.rs");
        let ordered: Vec<&str> = got.iter().map(String::as_str).collect();
        let mut sorted_got = ordered.clone();
        sorted_got.sort_unstable();
        want.sort_unstable();
        assert_eq!(sorted_got, want);
        assert_eq!(ordered.last(), Some(&"docs/remain.md"));
        assert_eq!(files(root, "dml", 100), ["src/domain/main_loop.rs"]);
        assert_eq!(
            files(root, "main", 1),
            ["src/main.rs"],
            "a stem match ranks first"
        );
        // An empty query and a query that ends in `/` list the direct entries of a directory.
        let mut top = files(root, "", 100);
        top.sort_unstable();
        let mut want_top = vec!["docs/", "src/"];
        #[cfg(unix)]
        want_top.push("main_alias.rs");
        want_top.sort_unstable();
        assert_eq!(top, want_top);
        assert_eq!(files(root, "src/", 100), ["src/domain/", "src/main.rs"]);
        assert_eq!(files(root, "SRC/domain/", 100), ["src/domain/main_loop.rs"]);
    }

    #[test]
    fn rules_skills_files_rank_every_match_before_the_limit() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for i in 0..6000 {
            write(root, &format!("a/dxexcxk{i:04}.txt"), "");
        }
        write(root, "web/deck.rs", "");
        assert_eq!(
            files(root, "deck", 10).first().map(String::as_str),
            Some("web/deck.rs")
        );
        assert_eq!(files(root, "deck", 10).len(), 10);
    }

    #[test]
    fn rules_skills_files_follow_gitignore_inside_git() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let git = |args: &[&str]| {
            Command::new("git")
                .arg("-C")
                .arg(root)
                .args(args)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|status| status.success())
        };
        if !git(&["init", "-q"]) {
            return;
        }
        write(root, ".gitignore", "ignored/\n*.log\n");
        write(root, "kept.rs", "");
        write(root, "ignored/hidden.rs", "");
        write(root, "build.log", "");
        write(root, "target/out.rs", "");
        let mut got = files(root, "", 100);
        got.sort_unstable();
        assert_eq!(got, [".gitignore", "kept.rs", "target/"]);
        assert_eq!(files(root, "hidden", 100), Vec::<String>::new());
        assert_eq!(files(root, "out", 100), ["target/out.rs"]);
    }
}
