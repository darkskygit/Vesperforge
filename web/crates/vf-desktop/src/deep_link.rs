//! Cross-platform parser and validator for `vesperforge://` deep links.

use std::path::{Component, Path};

/// Maximum accepted raw deep link URL length in bytes.
pub const MAX_DEEP_LINK_LEN: usize = 4096;

/// Maximum number of queued deep link URLs retained before draining.
pub const MAX_PENDING_DEEP_LINKS: usize = 32;

const SCHEME_PREFIX: &str = "vesperforge://";

/// Parsed and validated `vesperforge://` deep link route.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeepLink {
    Session {
        uid: String,
        branch: String,
        new_window: bool,
    },
    Team {
        team_id: i64,
        new_window: bool,
    },
    OpenWorkspace {
        path: String,
        new_window: bool,
    },
    NewSession {
        path: Option<String>,
        worktree: bool,
        new_window: bool,
    },
}

impl DeepLink {
    /// Returns whether this deep link explicitly asks for a new window.
    pub fn requests_new_window(&self) -> bool {
        match self {
            Self::Session { new_window, .. }
            | Self::Team { new_window, .. }
            | Self::OpenWorkspace { new_window, .. }
            | Self::NewSession { new_window, .. } => *new_window,
        }
    }
}

/// Parses and validates an untrusted `vesperforge://` URL without filesystem I/O.
pub fn parse_deep_link(raw: &str) -> Result<DeepLink, String> {
    let trimmed = raw.trim_matches(' ');
    if trimmed.is_empty() {
        return Err("deep link URL is empty".to_owned());
    }
    if trimmed.len() > MAX_DEEP_LINK_LEN {
        return Err(format!("deep link URL exceeds {MAX_DEEP_LINK_LEN} bytes"));
    }
    if trimmed.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err("deep link URL contains control characters".to_owned());
    }

    let Some(prefix) = trimmed.get(..SCHEME_PREFIX.len()) else {
        return Err("deep link must start with vesperforge://".to_owned());
    };
    if !prefix.eq_ignore_ascii_case(SCHEME_PREFIX) {
        return Err("deep link must start with vesperforge://".to_owned());
    }

    let rest = trimmed.get(SCHEME_PREFIX.len()..).unwrap_or("");
    let without_fragment = rest.split_once('#').map_or(rest, |(before, _)| before);
    let (authority_and_path, query) = match without_fragment.split_once('?') {
        Some((ap, q)) => (ap, Some(q)),
        None => (without_fragment, None),
    };
    let (authority, path_raw) = match authority_and_path.split_once('/') {
        Some((a, p)) => (a, p),
        None => (authority_and_path, ""),
    };

    if authority.contains('@') || authority.contains(':') {
        return Err("deep link authority must not contain userinfo or port".to_owned());
    }
    let host = authority.to_ascii_lowercase();

    match host.as_str() {
        "session" => parse_session_link(path_raw, query),
        "team" => parse_team_link(path_raw, query),
        "open" => parse_open_link(path_raw, query),
        "new" => parse_new_link(path_raw, query),
        _ => Err(format!("unsupported deep link route: {host}")),
    }
}

fn parse_single_segment<'a>(path_raw: &'a str, route: &str) -> Result<&'a str, String> {
    let seg = path_raw.strip_suffix('/').unwrap_or(path_raw);
    if seg.is_empty() || seg.contains('/') {
        return Err(format!(
            "deep link route '{route}' requires one path segment"
        ));
    }
    Ok(seg)
}

fn parse_session_link(path_raw: &str, query: Option<&str>) -> Result<DeepLink, String> {
    let uid_raw = parse_single_segment(path_raw, "session")?;
    let uid = percent_decode(uid_raw)?;
    validate_identifier(&uid, "session uid")?;

    let mut branch: Option<String> = None;
    let mut new_window: Option<bool> = None;
    for_each_query_pair(query, |k, v| match k {
        "branch" => {
            if branch.is_some() {
                return Err("duplicate deep link query key: branch".to_owned());
            }
            let decoded = percent_decode(v)?;
            validate_identifier(&decoded, "branch")?;
            branch = Some(decoded);
            Ok(())
        }
        "window" => {
            if new_window.is_some() {
                return Err("duplicate deep link query key: window".to_owned());
            }
            let decoded = percent_decode(v)?;
            new_window = Some(parse_window_param(&decoded)?);
            Ok(())
        }
        _ => Err(format!("unsupported deep link query key: {k}")),
    })?;

    Ok(DeepLink::Session {
        uid,
        branch: branch.unwrap_or_else(|| "main".to_owned()),
        new_window: new_window.unwrap_or(false),
    })
}

fn parse_team_link(path_raw: &str, query: Option<&str>) -> Result<DeepLink, String> {
    let team_raw = parse_single_segment(path_raw, "team")?;
    let team_str = percent_decode(team_raw)?;
    if team_str.is_empty() || team_str.len() > 19 || !team_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err("deep link team id must be a positive decimal integer".to_owned());
    }
    let team_id = team_str
        .parse::<i64>()
        .map_err(|_| "deep link team id overflows i64".to_owned())?;
    if team_id <= 0 {
        return Err("deep link team id must be positive".to_owned());
    }

    let mut new_window: Option<bool> = None;
    for_each_query_pair(query, |k, v| match k {
        "window" => {
            if new_window.is_some() {
                return Err("duplicate deep link query key: window".to_owned());
            }
            let decoded = percent_decode(v)?;
            new_window = Some(parse_window_param(&decoded)?);
            Ok(())
        }
        _ => Err(format!("unsupported deep link query key: {k}")),
    })?;

    Ok(DeepLink::Team {
        team_id,
        new_window: new_window.unwrap_or(false),
    })
}

fn parse_open_link(path_raw: &str, query: Option<&str>) -> Result<DeepLink, String> {
    if !path_raw.is_empty() {
        return Err("deep link route 'open' does not accept path segments".to_owned());
    }

    let mut path: Option<String> = None;
    let mut new_window: Option<bool> = None;
    for_each_query_pair(query, |k, v| match k {
        "path" => {
            if path.is_some() {
                return Err("duplicate deep link query key: path".to_owned());
            }
            let decoded = percent_decode(v)?;
            path = Some(validate_abs_dir_path(&decoded)?);
            Ok(())
        }
        "window" => {
            if new_window.is_some() {
                return Err("duplicate deep link query key: window".to_owned());
            }
            let decoded = percent_decode(v)?;
            new_window = Some(parse_window_param(&decoded)?);
            Ok(())
        }
        _ => Err(format!("unsupported deep link query key: {k}")),
    })?;

    let Some(path) = path else {
        return Err("deep link route 'open' requires a path query parameter".to_owned());
    };
    Ok(DeepLink::OpenWorkspace {
        path,
        new_window: new_window.unwrap_or(false),
    })
}

fn parse_new_link(path_raw: &str, query: Option<&str>) -> Result<DeepLink, String> {
    if !path_raw.is_empty() {
        return Err("deep link route 'new' does not accept path segments".to_owned());
    }

    let mut path: Option<String> = None;
    let mut worktree: Option<bool> = None;
    let mut new_window: Option<bool> = None;
    for_each_query_pair(query, |k, v| match k {
        "path" => {
            if path.is_some() {
                return Err("duplicate deep link query key: path".to_owned());
            }
            let decoded = percent_decode(v)?;
            path = Some(validate_abs_dir_path(&decoded)?);
            Ok(())
        }
        "worktree" => {
            if worktree.is_some() {
                return Err("duplicate deep link query key: worktree".to_owned());
            }
            let decoded = percent_decode(v)?;
            worktree = Some(parse_worktree_param(&decoded)?);
            Ok(())
        }
        "window" => {
            if new_window.is_some() {
                return Err("duplicate deep link query key: window".to_owned());
            }
            let decoded = percent_decode(v)?;
            new_window = Some(parse_window_param(&decoded)?);
            Ok(())
        }
        _ => Err(format!("unsupported deep link query key: {k}")),
    })?;

    Ok(DeepLink::NewSession {
        path,
        worktree: worktree.unwrap_or(false),
        new_window: new_window.unwrap_or(false),
    })
}

fn for_each_query_pair(
    query: Option<&str>,
    mut visit: impl FnMut(&str, &str) -> Result<(), String>,
) -> Result<(), String> {
    let Some(q) = query else {
        return Ok(());
    };
    if q.is_empty() {
        return Ok(());
    }
    for pair in q.split('&') {
        let Some((k, v)) = pair.split_once('=') else {
            return Err("deep link query item must be key=value".to_owned());
        };
        if k.is_empty() {
            return Err("deep link query key must not be empty".to_owned());
        }
        visit(k, v)?;
    }
    Ok(())
}

fn parse_window_param(val: &str) -> Result<bool, String> {
    match val {
        "new" => Ok(true),
        "current" => Ok(false),
        _ => Err(format!("invalid window parameter: {val}")),
    }
}

fn parse_worktree_param(val: &str) -> Result<bool, String> {
    match val {
        "1" | "true" => Ok(true),
        "0" | "false" => Ok(false),
        _ => Err(format!("invalid worktree parameter: {val}")),
    }
}

fn validate_identifier(val: &str, label: &str) -> Result<(), String> {
    if val.is_empty() || val.len() > 128 {
        return Err(format!("deep link {label} must be 1 to 128 bytes"));
    }
    if val == "." || val == ".." {
        return Err(format!("deep link {label} must not be '.' or '..'"));
    }
    if !val
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(format!("deep link {label} contains disallowed characters"));
    }
    Ok(())
}

fn validate_abs_dir_path(decoded: &str) -> Result<String, String> {
    if !decoded.starts_with('/') {
        return Err("deep link path must be an absolute path starting with '/'".to_owned());
    }
    let trimmed = decoded.trim_end_matches('/');
    if trimmed.is_empty() {
        return Err("deep link path must not be root '/'".to_owned());
    }
    if trimmed.split('/').any(|seg| seg == "." || seg == "..") {
        return Err("deep link path must not contain '.' or '..' segments".to_owned());
    }
    for comp in Path::new(trimmed).components() {
        if matches!(comp, Component::ParentDir | Component::CurDir) {
            return Err("deep link path must not contain '.' or '..' segments".to_owned());
        }
    }
    Ok(trimmed.to_owned())
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode(raw: &str) -> Result<String, String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b'%' {
            let (Some(&h), Some(&l)) = (bytes.get(i + 1), bytes.get(i + 2)) else {
                return Err("truncated percent encoding in deep link".to_owned());
            };
            let (Some(hi), Some(lo)) = (hex_nibble(h), hex_nibble(l)) else {
                return Err("invalid hex digit in percent encoding".to_owned());
            };
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(b);
            i += 1;
        }
    }
    let decoded =
        String::from_utf8(out).map_err(|_| "deep link contains invalid UTF-8".to_owned())?;
    if decoded.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err("decoded deep link value contains control characters".to_owned());
    }
    Ok(decoded)
}

#[cfg(test)]
mod tests {
    use super::{DeepLink, MAX_DEEP_LINK_LEN, parse_deep_link};

    #[test]
    fn parses_valid_routes_with_normalization_and_utf8() {
        assert_eq!(
            parse_deep_link("vesperforge://session/abc-123_4.5"),
            Ok(DeepLink::Session {
                uid: "abc-123_4.5".to_owned(),
                branch: "main".to_owned(),
                new_window: false,
            })
        );
        assert_eq!(
            parse_deep_link("VESPERFORGE://SESSION/s1/?branch=feat_1&window=new#frag"),
            Ok(DeepLink::Session {
                uid: "s1".to_owned(),
                branch: "feat_1".to_owned(),
                new_window: true,
            })
        );
        assert_eq!(
            parse_deep_link("vesperforge://team/42?window=current#section"),
            Ok(DeepLink::Team {
                team_id: 42,
                new_window: false,
            })
        );
        assert_eq!(
            parse_deep_link("vesperforge://team/99/?window=new"),
            Ok(DeepLink::Team {
                team_id: 99,
                new_window: true,
            })
        );
        assert_eq!(
            parse_deep_link("vesperforge://open?path=%2FUsers%2Fdev%2Fc++%20%E9%A1%B9%E7%9B%AE/"),
            Ok(DeepLink::OpenWorkspace {
                path: "/Users/dev/c++ 项目".to_owned(),
                new_window: false,
            })
        );
        assert_eq!(
            parse_deep_link("vesperforge://open/?path=/Users/dev/repo&window=new"),
            Ok(DeepLink::OpenWorkspace {
                path: "/Users/dev/repo".to_owned(),
                new_window: true,
            })
        );
        assert_eq!(
            parse_deep_link("vesperforge://new"),
            Ok(DeepLink::NewSession {
                path: None,
                worktree: false,
                new_window: false,
            })
        );
        assert_eq!(
            parse_deep_link("vesperforge://new/?path=/Users/dev/c++&worktree=1&window=new"),
            Ok(DeepLink::NewSession {
                path: Some("/Users/dev/c++".to_owned()),
                worktree: true,
                new_window: true,
            })
        );
        assert_eq!(
            parse_deep_link("vesperforge://new?worktree=true"),
            Ok(DeepLink::NewSession {
                path: None,
                worktree: true,
                new_window: false,
            })
        );
        assert_eq!(
            parse_deep_link("vesperforge://new?worktree=false&window=current"),
            Ok(DeepLink::NewSession {
                path: None,
                worktree: false,
                new_window: false,
            })
        );
        assert_eq!(
            parse_deep_link("vesperforge://new?worktree=0"),
            Ok(DeepLink::NewSession {
                path: None,
                worktree: false,
                new_window: false,
            })
        );
        assert_eq!(
            parse_deep_link("  vesperforge://session/s1  "),
            Ok(DeepLink::Session {
                uid: "s1".to_owned(),
                branch: "main".to_owned(),
                new_window: false,
            })
        );
    }

    #[test]
    fn rejects_untrusted_injection_and_malformed_urls() {
        let bad_cases = [
            "",
            "   ",
            "https://example.com/session/abc",
            "vesperforge://unknown/abc",
            "vesperforge://user@session/abc",
            "vesperforge://session:8080/abc",
            "vesperforge://session",
            "vesperforge://session/",
            "vesperforge://session/abc/def",
            "vesperforge://session/abc//",
            "vesperforge://session/.",
            "vesperforge://session/..",
            "vesperforge://session/abc?token=evil",
            "vesperforge://session/abc?bearer=evil",
            "vesperforge://session/abc?auth=evil",
            "vesperforge://session/abc?connect=http://evil",
            "vesperforge://session/abc?url=http://evil",
            "vesperforge://session/abc?server=http://evil",
            "vesperforge://session/abc?endpoint=http://evil",
            "vesperforge://session/abc?data_dir=/tmp/evil",
            "vesperforge://session/abc?prompt=hello",
            "vesperforge://session/abc?cmd=rm",
            "vesperforge://session/abc?branch=a&branch=b",
            "vesperforge://session/abc?window=new&window=current",
            "vesperforge://session/abc?window=popup",
            "vesperforge://session/abc?flagonly",
            "vesperforge://session/abc?=val",
            "vesperforge://team/0",
            "vesperforge://team/-1",
            "vesperforge://team/12a",
            "vesperforge://team/12345678901234567890",
            "vesperforge://open",
            "vesperforge://open/extra?path=/Users/dev/repo",
            "vesperforge://open?path=/",
            "vesperforge://open?path=///",
            "vesperforge://open?path=relative/dir",
            "vesperforge://open?path=~/repo",
            "vesperforge://open?path=/Users/dev/../etc",
            "vesperforge://open?path=/Users/dev/./repo",
            "vesperforge://open?path=%2FUsers%2Fdev%2F%00bad",
            "vesperforge://open?path=%ZZ",
            "vesperforge://new/extra",
            "vesperforge://new?worktree=yes",
            "vesperforge://session/abc\n",
            "vesperforge://session/abc\r",
            "\tvesperforge://session/abc",
            "vesperforge://session/abc\x7f",
        ];
        for raw in bad_cases {
            assert!(
                parse_deep_link(raw).is_err(),
                "expected deep link to be rejected: {raw:?}"
            );
        }

        let oversized = format!("vesperforge://open?path=/{}", "a".repeat(MAX_DEEP_LINK_LEN));
        assert!(parse_deep_link(&oversized).is_err());

        let oversized_with_nl = format!(
            "vesperforge://open?path=/{}\n",
            "a".repeat(MAX_DEEP_LINK_LEN)
        );
        let err = parse_deep_link(&oversized_with_nl)
            .err()
            .unwrap_or_default();
        assert!(
            err.contains("exceeds"),
            "oversized input must fail on length check first: {err}"
        );
    }
}
