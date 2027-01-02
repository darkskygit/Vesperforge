//! Volatile in-memory tool call draft aggregation and partial JSON summary extraction.

use crate::kernel::model::ToolCallDelta;
use vf_harness_proto::events::ToolCallDraftView;

pub(super) const DRAFT_TOOL_ARGS_PREFIX_CAP: usize = 65_536;
pub(super) const DRAFT_TOOL_SUMMARY_MAX_CHARS: usize = 160;
const DRAFT_TOOL_BYTE_STEP: u64 = 128;
const GENERIC_KEYS: &[&str] = &["path", "file", "title", "query", "command", "cmd", "question", "message", "name", "role", "pattern", "url"];

pub(crate) struct ToolCallDraft {
    pub call_id: String, pub tool: String, pub args_prefix: String,
    pub summary: String, pub arg_bytes: u64, pub done: bool,
}

pub(super) fn apply(tools: &mut Vec<ToolCallDraft>, delta: ToolCallDelta) -> bool {
    let mut changed = false;
    let idx = tools.iter().position(|t| t.call_id == delta.call_id).unwrap_or_else(|| {
        changed = true;
        tools.push(ToolCallDraft { call_id: delta.call_id, tool: String::new(), args_prefix: String::new(), summary: String::new(), arg_bytes: 0, done: false });
        tools.len() - 1
    });
    let e = &mut tools[idx];
    if let Some(name) = delta.name.filter(|n| !n.is_empty()) && e.tool.is_empty() { e.tool = name; changed = true; }
    let prev_bucket = e.arg_bytes / DRAFT_TOOL_BYTE_STEP;
    if !delta.arguments_delta.is_empty() {
        e.arg_bytes = e.arg_bytes.saturating_add(delta.arguments_delta.len() as u64);
        if !e.done && e.args_prefix.len() < DRAFT_TOOL_ARGS_PREFIX_CAP {
            let mut take = (DRAFT_TOOL_ARGS_PREFIX_CAP - e.args_prefix.len()).min(delta.arguments_delta.len());
            while take > 0 && !delta.arguments_delta.is_char_boundary(take) { take -= 1; }
            e.args_prefix.push_str(&delta.arguments_delta[..take]);
        }
    }
    if let Some(args) = delta.completed_args {
        let next = extract_partial_tool_summary(&e.tool, &args.to_string());
        if next != e.summary { e.summary = next; changed = true; }
        if !e.done { e.done = true; changed = true; }
        e.args_prefix = String::new();
    } else {
        if !e.done && !e.args_prefix.is_empty() {
            let next = extract_partial_tool_summary(&e.tool, &e.args_prefix);
            if next != e.summary { e.summary = next; changed = true; }
        }
        if e.arg_bytes / DRAFT_TOOL_BYTE_STEP != prev_bucket { changed = true; }
    }
    changed
}

pub(crate) fn views(tools: &[ToolCallDraft]) -> Vec<ToolCallDraftView> {
    tools.iter().map(|t| ToolCallDraftView { call_id: t.call_id.clone(), tool: t.tool.clone(), summary: t.summary.clone(), arg_bytes: t.arg_bytes, done: t.done }).collect()
}

pub(super) fn team_activity_label(tools: &[ToolCallDraft]) -> Option<String> {
    let a = tools.iter().rev().find(|t| !t.done && !t.tool.is_empty()).or_else(|| tools.iter().rev().find(|t| !t.tool.is_empty()))?;
    Some(if a.summary.is_empty() { a.tool.clone() } else { format!("{} {}", a.tool, a.summary) })
}

fn clip_line(raw: &str) -> String {
    raw.lines().map(str::trim).find(|l| !l.is_empty()).map_or_else(String::new, |line| line.chars().take(DRAFT_TOOL_SUMMARY_MAX_CHARS).collect())
}

fn read_u16_hex(chars: &mut std::iter::Peekable<std::str::CharIndices<'_>>) -> Option<u16> {
    let mut hex = String::with_capacity(4);
    for _ in 0..4 { hex.push(chars.next()?.1); }
    u16::from_str_radix(&hex, 16).ok()
}
fn decode_json_str(raw: &str, pos: &mut usize) -> String {
    let (mut out, mut chars) = (String::new(), raw[*pos..].char_indices().peekable());
    if matches!(chars.peek(), Some((_, '"'))) { chars.next(); }
    while let Some((off, ch)) = chars.next() {
        match ch {
            '"' => { *pos += off + 1; return out; }
            '\\' => match chars.next() {
                Some((_, '"')) => out.push('"'), Some((_, '\\')) => out.push('\\'), Some((_, '/')) => out.push('/'),
                Some((_, 'b')) => out.push('\u{0008}'), Some((_, 'f')) => out.push('\u{000C}'),
                Some((_, 'n')) => out.push('\n'), Some((_, 'r')) => out.push('\r'), Some((_, 't')) => out.push('\t'),
                Some((_, 'u')) => if let Some(u1) = read_u16_hex(&mut chars) {
                    if (0xD800..=0xDBFF).contains(&u1) && matches!(chars.next(), Some((_, '\\')))
                        && matches!(chars.next(), Some((_, 'u'))) && let Some(u2) = read_u16_hex(&mut chars)
                        && (0xDC00..=0xDFFF).contains(&u2)
                        && let Some(c) = char::from_u32(0x10000 + (((u32::from(u1) - 0xD800) << 10) | (u32::from(u2) - 0xDC00)))
                    { out.push(c); } else if let Some(c) = char::from_u32(u32::from(u1)) { out.push(c); }
                },
                Some((_, other)) => out.push(other),
                None => break,
            },
            c => out.push(c),
        }
    }
    *pos = raw.len();
    out
}

enum Frame { Obj { key: Option<String>, val: bool, member: bool }, Arr { key: Option<String> } }

pub(super) fn extract_partial_tool_summary(tool: &str, raw: &str) -> String {
    let (mut top, mut m_names, mut m_fb, mut to_arr) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (bytes, mut i, mut stack) = (raw.as_bytes(), 0usize, Vec::<Frame>::new());
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            b'{' => { stack.push(Frame::Obj { key: None, val: false, member: matches!(stack.last(), Some(Frame::Arr { key: Some(k) }) if k == "members") }); i += 1; }
            b'}' | b']' => { stack.pop(); if let Some(Frame::Obj { key, val, .. }) = stack.last_mut() { *key = None; *val = false; } i += 1; }
            b'[' => { let key = if stack.len() == 1 && let Some(Frame::Obj { key, val: true, .. }) = stack.last_mut() { key.take() } else { None }; stack.push(Frame::Arr { key }); i += 1; }
            b':' => { if let Some(Frame::Obj { val, .. }) = stack.last_mut() { *val = true; } i += 1; }
            b',' => { if let Some(Frame::Obj { key, val, .. }) = stack.last_mut() { *key = None; *val = false; } i += 1; }
            b'"' => {
                let (s, depth) = (decode_json_str(raw, &mut i), stack.len());
                match stack.last_mut() {
                    Some(Frame::Obj { key, val, member }) if depth == 1 || (*member && depth == 3) => if !*val { *key = Some(s); } else if let Some(k) = key.take() {
                        *val = false;
                        let v = clip_line(&s);
                        if !v.is_empty() {
                            if *member && k == "name" { m_names.push(v); } else if *member && matches!(k.as_str(), "role" | "brief") { m_fb.push((k, v)); }
                            else if !*member && !top.iter().any(|(tk, _)| tk == &k) { top.push((k, v)); }
                        }
                    },
                    Some(Frame::Arr { key: Some(k) }) if depth == 2 && k == "to" => { let v = clip_line(&s); if !v.is_empty() { to_arr.push(v); } }
                    _ => {}
                }
            }
            _ => i += 1,
        }
    }
    let get = |k: &str| top.iter().find(|(tk, _)| tk == k).map(|(_, v)| v.as_str());
    let out = match tool {
        "start_member" => get("name").map(str::to_owned).or_else(|| (!m_names.is_empty()).then(|| m_names.join(", ")))
            .or_else(|| get("role").or_else(|| get("brief")).map(str::to_owned))
            .or_else(|| m_fb.iter().find(|(k, _)| k == "role").or_else(|| m_fb.iter().find(|(k, _)| k == "brief")).map(|(_, v)| v.clone())).unwrap_or_default(),
        "search" => match (get("pattern"), get("path").filter(|&p| p != ".")) {
            (Some(p), Some(d)) => format!("{p} in {d}"), (Some(p), None) => p.to_owned(), (None, Some(d)) => d.to_owned(), _ => String::new(),
        },
        "send" => get("to").map(str::to_owned).unwrap_or_else(|| to_arr.join(", ")),
        _ => GENERIC_KEYS.iter().find_map(|k| get(k)).unwrap_or_default().to_owned(),
    };
    clip_line(&out)
}
