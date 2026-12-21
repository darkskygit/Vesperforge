//! Handoff notes. Before the history of a branch gets shorter, the model that worked on it writes
//! a note in its own context, and the next request starts from that note. Pure: this module
//! builds the request and checks the note, and reads no storage.

use super::model::{Message, ModelError, ModelRequest};

/// The headings a note must have, in order.
pub const SECTIONS: [&str; 7] = [
    "Goal and acceptance",
    "Corrections in force",
    "Done and evidence",
    "Files and side effects",
    "Open items and waits",
    "Next step",
    "Do not redo",
];

/// Largest note the branch keeps.
pub const MAX_NOTE_BYTES: usize = 32 * 1024;

/// Largest tool result a note request carries whole. A larger one keeps its start and its end
/// around a line that names its call, and the history tool reads the rest.
pub const RESULT_BYTES: usize = 16 * 1024;
const RESULT_TAIL: usize = 4 * 1024;

fn instruction(is_team_member: bool, lead_note: Option<&str>) -> String {
    let headings: Vec<String> = SECTIONS.iter().map(|title| format!("## {title}")).collect();
    let guidance = if is_team_member {
        "State your task brief and how to check it is done. Quote the lead's latest instructions \
         and corrections word for word when they are short. Preserve every open team message \
         number (#N) that still needs a reply."
    } else {
        "State the goal and how to check it is done. Quote the user's latest instructions and \
         corrections word for word when they are short."
    };
    let mut prompt = format!(
        "Stop the task here and write a handoff note. Whoever continues has only this note and \
         can search the earlier history. Use these level two headings, in this order, and write \
         None under a heading that has nothing:\n\n{}\n\n{} Name the evidence for each finished \
         item, the files you changed and any effect outside the workspace. List what is still \
         open and what you wait for. Mark what you are not sure of as uncertain. Do not call \
         tools and do not continue the task.",
        headings.join("\n"),
        guidance,
    );
    if let Some(note) = lead_note.map(str::trim).filter(|s| !s.is_empty()) {
        prompt.push_str("\n\nLead handoff guidance to preserve:\n");
        prompt.push_str(note);
    }
    prompt
}

fn bound_tool_results(messages: &mut [Message]) {
    for message in messages {
        if let Message::ToolResult {
            call_id, content, ..
        } = message
            && content.len() > RESULT_BYTES
        {
            let head = content.floor_char_boundary(RESULT_BYTES - RESULT_TAIL);
            let tail = content.ceil_char_boundary(content.len() - RESULT_TAIL);
            *content = format!(
                "{}\n[{} bytes of the result of call {call_id} are left out here. The history \
                 tool reads them.]\n{}",
                &content[..head],
                tail - head,
                &content[tail..]
            );
        }
    }
}

/// The request for a note: keeps session tools for prefix alignment, disables tool calls, and
/// bounds tool results only when `bound_results` is true.
pub fn build_handoff(request: ModelRequest, bound_results: bool) -> ModelRequest {
    build_handoff_with_options(request, bound_results, false, None)
}

/// Builds a handoff note request with optional team member phrasing and lead guidance.
pub fn build_handoff_with_options(
    mut request: ModelRequest,
    bound_results: bool,
    is_team_member: bool,
    lead_note: Option<&str>,
) -> ModelRequest {
    request.disable_tool_calls = true;
    request.ephemeral_store = true;
    if bound_results {
        bound_tool_results(&mut request.messages);
    }
    request.messages.push(Message::User {
        text: instruction(is_team_member, lead_note),
        steered: false,
        images: Vec::new(),
    });
    request
}

/// Returns true when `(kind, message)` is an explicit context-window overflow from the backend.
pub fn is_context_overflow_parts(kind: &str, message: &str) -> bool {
    if kind == "context_overflow" { return true; }
    if kind != "model" { return false; }
    let lower = message.to_ascii_lowercase();
    [
        "context_length_exceeded", "context length exceeded", "maximum context length",
        "prompt is too long", "input is too long", "exceeds the context",
        "exceeds maximum context", "exceed the checkpoint context window",
        "context window exceeded", "too many tokens", "token limit exceeded",
    ].iter().any(|p| lower.contains(p))
}

pub fn is_context_overflow_error(err: &ModelError) -> bool {
    is_context_overflow_parts(&err.kind, &err.message)
}

#[derive(Clone, Debug, Default)]
pub struct FallbackCheckpointInput {
    pub goal: Option<String>, pub role: Option<String>, pub model: Option<String>,
    pub lead_note: Option<String>, pub next_prompt: Option<String>,
    pub modified_files: Vec<String>, pub recent_actions: Vec<String>,
    pub last_error: Option<String>, pub open_messages: Vec<i64>, pub fallback_reason: String,
}

fn clamp_utf8(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes { text } else { &text[..text.floor_char_boundary(max_bytes)] }
}

fn clamp_fence_safe(text: &str, max_bytes: usize) -> String {
    let c = clamp_utf8(text, max_bytes);
    if c.lines().filter(|l| l.trim_start().starts_with("```")).count() % 2 == 1 { format!("{c}\n```") } else { c.to_owned() }
}

/// Builds a deterministic seven-section handoff note from local state on overflow or format failure.
pub fn build_fallback_note(input: &FallbackCheckpointInput) -> Result<String, String> {
    let pick = |opt: Option<&str>, cap| opt.map(str::trim).filter(|s| !s.is_empty()).map(|s| clamp_fence_safe(s, cap));
    let goal = pick(input.goal.as_deref(), 4096).unwrap_or_else(|| "Continue the assigned task in this session.".into());
    let mut corr = Vec::new();
    if let Some(r) = pick(input.role.as_deref(), 512) { corr.push(format!("Role: {r}")); }
    if let Some(m) = pick(input.model.as_deref(), 256) { corr.push(format!("Active model: {m}")); }
    if let Some(n) = pick(input.lead_note.as_deref(), 2048) { corr.push(format!("Lead note: {n}")); }
    let corr_body = if corr.is_empty() { "None".into() } else { corr.join("\n") };
    let done_body = if input.recent_actions.is_empty() { "None".into() } else {
        input.recent_actions.iter().take(8).map(|s| format!("- {}", clamp_fence_safe(s.trim(), 240))).collect::<Vec<_>>().join("\n")
    };
    let files_body = if input.modified_files.is_empty() { "None".into() } else {
        input.modified_files.iter().take(64).map(|p| format!("- {p}")).collect::<Vec<_>>().join("\n")
    };
    let mut open = Vec::new();
    if !input.open_messages.is_empty() {
        open.push(format!("Unanswered team messages: {}", input.open_messages.iter().map(|id| format!("#{id}")).collect::<Vec<_>>().join(", ")));
    }
    if let Some(e) = pick(input.last_error.as_deref(), 512) { open.push(format!("Previous run error: {e}")); }
    let sanitized = super::sanitize_run_error(&input.fallback_reason);
    if let Some(r) = pick(sanitized.as_deref(), 240) { open.push(format!("Handoff fallback reason: {r}")); }
    let open_body = if open.is_empty() { "None".into() } else { open.join("\n") };
    let next_step = pick(input.next_prompt.as_deref(), 2048)
        .unwrap_or_else(|| "Inspect the workspace and existing edits, then continue from where the previous run stopped.".into());
    normalize_note(&format!(
        "## Goal and acceptance\n{goal}\n\n## Corrections in force\n{corr_body}\n\n\
         ## Done and evidence\n{done_body}\n\n## Files and side effects\n{files_body}\n\n\
         ## Open items and waits\n{open_body}\n\n## Next step\n{next_step}\n\n\
         ## Do not redo\nDo not discard existing workspace edits. Check modified files before rewriting them.\n"
    ))
}

/// Appends a read-only `## Team state` section to a normalized handoff note within `MAX_NOTE_BYTES`.
pub fn append_team_state(note: &str, team_state: &str) -> String {
    let trimmed = team_state.trim();
    if trimmed.is_empty() { return note.to_owned(); }
    let section = format!("\n\n## Team state\n{trimmed}\n");
    let base = note.trim_end();
    if base.len() + section.len() <= MAX_NOTE_BYTES { return format!("{base}{section}"); }
    format!("{}{}", clamp_utf8(base, MAX_NOTE_BYTES.saturating_sub(section.len())).trim_end(), section)
}

fn branch_summary_instruction(
    abandoned_turns: u64,
    first_abandoned_prompt: Option<&str>,
    focus: Option<&str>,
) -> String {
    let mut prompt = String::from(
        "The user is leaving this branch path and returning to an earlier point in the session. \
         Write a concise summary of what was tried on this abandoned path, the key findings or \
         conclusions, any files modified, and what should not be repeated. Keep it factual and \
         compact. Do not call tools and do not continue the task.",
    );
    if let Some(first) = first_abandoned_prompt.map(str::trim).filter(|s| !s.is_empty()) {
        let turns = abandoned_turns.max(1);
        let noun = if turns == 1 { "turn" } else { "turns" };
        prompt.push_str(&format!(
            "\n\nSummarize only the final {turns} abandoned {noun} starting from this user message: \"{first}\"."
        ));
    }
    if let Some(focus) = focus.map(str::trim).filter(|f| !f.is_empty()) {
        prompt.push_str("\n\nFocus especially on: ");
        prompt.push_str(focus);
    }
    prompt
}

/// Builds a branch summary request that keeps session tools for prefix alignment.
pub fn build_abandoned_branch_summary(
    mut request: ModelRequest,
    bound_results: bool,
    abandoned_turns: u64,
    first_abandoned_prompt: Option<&str>,
    focus: Option<&str>,
) -> ModelRequest {
    request.disable_tool_calls = true;
    request.ephemeral_store = true;
    if bound_results {
        bound_tool_results(&mut request.messages);
    }
    request.messages.push(Message::User {
        text: branch_summary_instruction(abandoned_turns, first_abandoned_prompt, focus),
        steered: false,
        images: Vec::new(),
    });
    request
}

/// Accepts a non-empty abandoned branch summary within `MAX_NOTE_BYTES`.
pub fn validate_branch_summary(summary: &str) -> Result<(), String> {
    if summary.trim().is_empty() {
        return Err("the branch summary is empty".to_owned());
    }
    if summary.len() > MAX_NOTE_BYTES {
        return Err(format!("the branch summary is larger than {MAX_NOTE_BYTES} bytes"));
    }
    Ok(())
}

fn match_section(line: &str) -> Option<usize> {
    let t = line.trim();
    let mut s = if t.starts_with('#') {
        let h = t.bytes().take_while(|&b| b == b'#').count();
        (h <= 4).then(|| t[h..].trim().trim_end_matches('#').trim())?
    } else {
        let inner = t.strip_prefix("**")?.strip_suffix("**").or_else(|| t.strip_prefix("**")?.strip_suffix("**:"))?;
        (!inner.contains("**")).then_some(inner.trim())?
    };
    loop {
        let prev = s;
        s = s.trim().trim_end_matches(':').trim();
        for d in ["**", "`"] {
            s = s.strip_prefix(d).and_then(|x| x.strip_suffix(d)).map_or(s, str::trim);
        }
        let n = s.bytes().take_while(u8::is_ascii_digit).count();
        if n > 0 && let Some(rest) = s[n..].strip_prefix('.').or_else(|| s[n..].strip_prefix(')')) {
            s = rest.trim();
        }
        if s == prev { break; }
    }
    let norm = s.to_ascii_lowercase().replace('&', " and ").split_whitespace().collect::<Vec<_>>().join(" ");
    match norm.as_str() {
        "goal and acceptance" | "goal" => Some(0),
        "corrections in force" | "corrections" => Some(1),
        "done and evidence" | "done" => Some(2),
        "files and side effects" | "files" => Some(3),
        "open items and waits" | "open items" => Some(4),
        "next step" | "next steps" => Some(5),
        "do not redo" | "do not repeat" => Some(6),
        _ => None,
    }
}

/// Normalizes a handoff note and fills up to three omitted empty sections with `None`.
pub fn normalize_note(raw: &str) -> Result<String, String> {
    if raw.len() > MAX_NOTE_BYTES {
        return Err(format!("the note is larger than {MAX_NOTE_BYTES} bytes"));
    }
    let trimmed = raw.trim();
    let body = match (trimmed.lines().next(), trimmed.lines().next_back()) {
        (Some(f), Some(l)) if f.trim().starts_with("```") && !f.trim()[3..].contains('`') && l.trim() == "```" && trimmed.len() > f.len() => {
            let inner = trimmed[f.len()..].trim_start_matches(['\r', '\n']).strip_suffix(l).map(|s| s.trim_end_matches(['\r', '\n']).trim());
            match inner {
                Some(s) if !s.lines().any(|line| line.trim_start().starts_with("```")) => s,
                _ => trimmed,
            }
        }
        _ => trimmed,
    };
    if body.is_empty() {
        return Err("the note is empty".to_owned());
    }
    let (mut seen, mut out_lines, mut in_fence) = ([false; SECTIONS.len()], Vec::new(), false);
    for line in body.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            out_lines.push(line.to_owned());
        } else if !in_fence && let Some(idx) = match_section(line) {
            seen[idx] = true;
            out_lines.push(format!("## {}", SECTIONS[idx]));
        } else {
            out_lines.push(line.to_owned());
        }
    }
    if !seen[0] || !seen[5] || seen.iter().filter(|&&hit| hit).count() < 4 {
        let missing: Vec<&str> = SECTIONS.iter().enumerate().filter_map(|(i, t)| (!seen[i]).then_some(*t)).collect();
        return Err(format!("the note misses {}", missing.join(", ")));
    }
    let mut out = out_lines.join("\n");
    for (_, title) in SECTIONS.iter().enumerate().filter(|(i, _)| !seen[*i]) {
        out.push_str(&format!("\n## {title}\nNone"));
    }
    if raw.ends_with('\n') && !out.ends_with('\n') {
        out.push('\n');
    }
    if out.len() > MAX_NOTE_BYTES {
        return Err(format!("the note is larger than {MAX_NOTE_BYTES} bytes"));
    }
    Ok(out)
}

/// Accepts a note that normalizes cleanly within `MAX_NOTE_BYTES`.
pub fn validate_note(note: &str) -> Result<(), String> {
    normalize_note(note).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ext::ToolSpec;
    use serde_json::json;

    fn note(skip: Option<&str>) -> String {
        SECTIONS
            .iter()
            .filter(|title| Some(**title) != skip)
            .map(|title| format!("## {title}\nNone\n"))
            .collect()
    }

    #[test]
    fn build_handoff_keeps_tools_and_bounds_results_only_when_requested() {
        let tool = ToolSpec {
            name: "write".into(),
            description: String::new(),
            parameters: json!({"type": "object"}),
            class: vf_harness_proto::tree::ExecClass::FsWrite,
        };
        let big = format!("{}é{}", "a".repeat(RESULT_BYTES), "z".repeat(RESULT_TAIL));
        let base = ModelRequest {
            selection: None,
            messages: vec![
                Message::System {
                    text: "rules".into(),
                },
                Message::ToolResult {
                    call_id: "c1".into(),
                    content: big.clone(),
                    is_error: false,
                },
                Message::ToolResult {
                    call_id: "c2".into(),
                    content: "small".into(),
                    is_error: false,
                },
            ],
            tools: vec![tool.clone()],
            cache_key: Some("s".into()),
            disable_tool_calls: false,
            max_tokens: None,
            disable_reasoning: false,
            ephemeral_store: false,
        };

        let unbounded = build_handoff(base.clone(), false);
        assert_eq!(unbounded.tools, vec![tool.clone()]);
        assert!(unbounded.disable_tool_calls);
        assert!(unbounded.ephemeral_store);
        assert_eq!(unbounded.cache_key.as_deref(), Some("s"));
        assert_eq!(unbounded.messages[..3], base.messages[..]);
        let Some(Message::User { text, .. }) = unbounded.messages.last() else {
            panic!("the instruction comes last");
        };
        assert!(SECTIONS.iter().all(|t| text.contains(&format!("## {t}"))));

        let bounded = build_handoff(base, true);
        assert_eq!(bounded.tools, vec![tool]);
        assert!(bounded.disable_tool_calls);
        assert!(bounded.ephemeral_store);
        let [
            Message::System { .. },
            Message::ToolResult { content: first, .. },
            Message::ToolResult {
                content: second, ..
            },
            Message::User { .. },
        ] = bounded.messages.as_slice()
        else {
            panic!("results keep their place before the instruction");
        };
        assert!(first.len() < RESULT_BYTES + 200, "{}", first.len());
        assert!(first.starts_with(&big[..RESULT_BYTES - RESULT_TAIL]));
        assert!(first.ends_with(&"z".repeat(RESULT_TAIL)));
        let left_out = big.len() - (RESULT_BYTES - RESULT_TAIL) - RESULT_TAIL;
        assert!(
            first.contains(&format!(
                "[{left_out} bytes of the result of call c1 are left out"
            )),
            "{first}"
        );
        assert_eq!(second, "small");
    }

    #[test]
    fn normalize_note_repairs_heading_drift_and_fills_missing_sections() {
        assert_eq!(normalize_note(&note(None)).unwrap(), note(None));
        let shouted = note(None).replace("## Next step", "### NEXT STEP");
        assert_eq!(normalize_note(&shouted).unwrap(), note(None));

        let drifted = "\
```markdown
#### 1. **Goal & Acceptance:**
Ship prefix alignment.

**2) Done & evidence**:
Updated handoff builder.

### `Files & side effects`:
handoff.rs

**Next steps:**
Run full harness tests.
```";
        let normalized = normalize_note(drifted).unwrap();
        for section in SECTIONS {
            assert!(
                normalized.contains(&format!("## {section}")),
                "missing {section} in:\n{normalized}"
            );
        }
        assert!(normalized.contains("## Corrections in force\nNone"));
        assert!(normalized.contains("## Open items and waits\nNone"));
        assert!(normalized.contains("## Do not redo\nNone"));
        assert!(!normalized.contains("```"));

        let two_blocks = "\
```txt
leading block
```
## Goal and acceptance
Keep both code blocks intact.
## Done and evidence
Added fence guard.
## Files and side effects
handoff.rs
## Next step
```sh
cargo test -p vf-harness
```";
        let preserved = normalize_note(two_blocks).unwrap();
        assert!(preserved.contains("leading block"));
        assert!(preserved.contains("cargo test -p vf-harness"));
        assert!(preserved.contains("## Corrections in force\nNone"));
    }

    #[test]
    fn normalize_note_rejects_broken_outputs() {
        let too_few = "## Goal and acceptance\nA\n## Done\nB\n## Next step\nC\n";
        let missing_goal = note(Some("Goal and acceptance"));
        let missing_next = note(Some("Next step"));
        let inline_only = "Goal and acceptance\nDone\nFiles\nNext step\n";
        let huge = "x".repeat(MAX_NOTE_BYTES + 1);
        for (label, input) in [
            ("empty", "  \n"),
            ("empty_fence", "```markdown\n   \n```"),
            ("too_few", too_few),
            ("missing_goal", &missing_goal),
            ("missing_next", &missing_next),
            ("inline_only", inline_only),
            ("oversized", &huge),
        ] {
            assert!(
                normalize_note(input).is_err(),
                "expected Err for case {label}"
            );
        }
    }
}
