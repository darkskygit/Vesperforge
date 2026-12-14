//! Handoff notes. Before the history of a branch gets shorter, the model that worked on it writes
//! a note in its own context, and the next request starts from that note. Pure: this module
//! builds the request and checks the note, and reads no storage.

use super::model::{Message, ModelRequest};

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

fn instruction() -> String {
    let headings: Vec<String> = SECTIONS.iter().map(|title| format!("## {title}")).collect();
    format!(
        "Stop the task here and write a handoff note. Whoever continues has only this note and \
         can search the earlier history. Use these level two headings, in this order, and write \
         None under a heading that has nothing:\n\n{}\n\nState the goal and how to check it is \
         done. Quote the user's latest instructions and corrections word for word when they are \
         short. Name the evidence for each finished item, the files you changed and any effect \
         outside the workspace. List what is still open and what you wait for. Mark what you are \
         not sure of as uncertain. Do not call tools and do not continue the task.",
        headings.join("\n")
    )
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

/// The request for a note: the request of the next step without tools and with bounded tool
/// results, plus the instruction.
pub fn build_handoff(mut request: ModelRequest) -> ModelRequest {
    request.tools.clear();
    bound_tool_results(&mut request.messages);
    request.messages.push(Message::User {
        text: instruction(),
        steered: false,
        images: Vec::new(),
    });
    request
}

fn branch_summary_instruction(focus: Option<&str>) -> String {
    let mut prompt = String::from(
        "The user is leaving this branch path and returning to an earlier point in the session. \
         Write a concise summary of what was tried on this abandoned path, the key findings or \
         conclusions, any files modified, and what should not be repeated. Keep it factual and \
         compact. Do not call tools and do not continue the task.",
    );
    if let Some(focus) = focus.map(str::trim).filter(|f| !f.is_empty()) {
        prompt.push_str("\n\nFocus especially on: ");
        prompt.push_str(focus);
    }
    prompt
}

/// Builds a bounded summarization request for an abandoned branch segment using the same tool
/// result limits as handoff notes.
pub fn build_abandoned_branch_summary(
    mut request: ModelRequest,
    focus: Option<&str>,
) -> ModelRequest {
    request.tools.clear();
    bound_tool_results(&mut request.messages);
    request.messages.push(Message::User {
        text: branch_summary_instruction(focus),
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

/// Accepts a note with every heading of `SECTIONS` within `MAX_NOTE_BYTES`.
pub fn validate_note(note: &str) -> Result<(), String> {
    if note.trim().is_empty() {
        return Err("the note is empty".to_owned());
    }
    if note.len() > MAX_NOTE_BYTES {
        return Err(format!("the note is larger than {MAX_NOTE_BYTES} bytes"));
    }
    let headings: Vec<String> = note
        .lines()
        .map(str::trim_start)
        .filter(|line| line.starts_with('#'))
        .map(|line| line.trim_start_matches('#').trim().to_ascii_lowercase())
        .collect();
    let missing: Vec<&str> = SECTIONS
        .iter()
        .copied()
        .filter(|title| {
            !headings
                .iter()
                .any(|heading| heading == &title.to_ascii_lowercase())
        })
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(format!("the note misses {}", missing.join(", ")))
    }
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
    fn notes_need_every_section_and_requests_carry_no_tools() {
        assert_eq!(validate_note(&note(None)), Ok(()));
        let shouted = note(None).replace("## Next step", "### NEXT STEP");
        assert_eq!(validate_note(&shouted), Ok(()));
        let missing = validate_note(&note(Some("Do not redo"))).unwrap_err();
        assert!(missing.contains("Do not redo"), "{missing}");
        assert!(validate_note("  \n").is_err());
        assert!(validate_note(&"x".repeat(MAX_NOTE_BYTES + 1)).is_err());
        let inline = note(None).replace("## Next step", "Next step");
        assert!(
            validate_note(&inline).is_err(),
            "a heading needs its own heading line"
        );

        let request = build_handoff(ModelRequest {
            selection: None,
            messages: vec![Message::System {
                text: "rules".into(),
            }],
            tools: vec![ToolSpec {
                name: "write".into(),
                description: String::new(),
                parameters: json!({"type": "object"}),
                class: vf_harness_proto::tree::ExecClass::FsWrite,
            }],
            cache_key: Some("s".into()),
            disable_tool_calls: false,
            ephemeral_store: false,
        });
        assert!(request.tools.is_empty());
        let big = format!("{}é{}", "a".repeat(RESULT_BYTES), "z".repeat(RESULT_TAIL));
        let bounded = build_handoff(ModelRequest {
            selection: None,
            messages: vec![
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
            tools: Vec::new(),
            cache_key: None,
            disable_tool_calls: false,
            ephemeral_store: false,
        });
        let [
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
        assert_eq!(request.cache_key.as_deref(), Some("s"));
        let Some(Message::User { text, .. }) = request.messages.last() else {
            panic!("the instruction comes last");
        };
        assert!(
            SECTIONS
                .iter()
                .all(|title| text.contains(&format!("## {title}")))
        );
    }
}
