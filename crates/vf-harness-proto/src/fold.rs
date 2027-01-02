//! Fold run events into streamed content, token counts and a terminal result.

use std::collections::HashSet;

use crate::events::{RunPhase, ServerEvent, ToolCallDraftView};
use crate::tree::NodeKind;

#[derive(Default)]
struct Draft {
    streamed: String,
    retry: bool,
}

impl Draft {
    fn reset(&mut self) {
        self.retry |= !self.streamed.is_empty();
        self.streamed.clear();
    }

    fn delta<'a>(&mut self, delta: &'a str) -> (&'a str, bool) {
        self.streamed.push_str(delta);
        (delta, !delta.is_empty() && std::mem::take(&mut self.retry))
    }

    fn commit<'a>(&mut self, body: &'a str) -> Option<(&'a str, bool)> {
        let rest = body.strip_prefix(std::mem::take(&mut self.streamed).as_str())?;
        (!rest.is_empty()).then(|| (rest, std::mem::take(&mut self.retry)))
    }
}

/// Content to render from one event.
pub enum RunUpdate<'a> {
    Text(&'a str, bool),
    Reasoning(&'a str, bool),
    ToolDraft(&'a [ToolCallDraftView]),
    Usage { used: u64, size: Option<u64> },
    None,
}

/// The exit status of a headless run and the first error to report, if any.
pub struct RunExit<'a> {
    pub code: u8,
    pub status: &'static str,
    pub error: Option<(&'a str, &'a str)>,
}

#[derive(Default)]
pub struct RunFold {
    epoch: u64,
    text: Draft,
    reasoning: Draft,
    phase: Option<RunPhase>,
    error: Option<(String, String)>,
    usage: Option<[u64; 4]>,
    seen_usage: HashSet<(i64, u64)>,
    context_used: Option<u64>,
    spawned_subtask: bool,
    added_subtask_usage: bool,
}

impl RunFold {
    /// Applies an event from the root run. Descendants contribute generation counts only.
    pub fn observe<'a>(
        &mut self,
        run: i64,
        seq: Option<u64>,
        event: &'a ServerEvent,
    ) -> RunUpdate<'a> {
        match event {
            ServerEvent::RunState {
                phase: RunPhase::Running,
                epoch,
                ..
            } if *epoch > self.epoch => {
                self.epoch = *epoch;
                self.text.reset();
                self.reasoning.reset();
            }
            ServerEvent::RunState { phase, .. }
                if !matches!(phase, RunPhase::Running | RunPhase::Parked) =>
            {
                self.phase.get_or_insert(*phase);
            }
            ServerEvent::TokenDelta { epoch, delta, .. } if *epoch >= self.epoch => {
                let (text, retry) = self.text.delta(delta);
                return RunUpdate::Text(text, retry);
            }
            ServerEvent::ReasoningDelta { epoch, delta, .. } if *epoch >= self.epoch => {
                let (text, retry) = self.reasoning.delta(delta);
                return RunUpdate::Reasoning(text, retry);
            }
            ServerEvent::ToolCallDraft { epoch, calls, .. } if *epoch >= self.epoch => {
                return RunUpdate::ToolDraft(calls);
            }
            ServerEvent::NodeCommitted { node, .. } => match node.kind {
                NodeKind::Assistant => {
                    if let Some((rest, retry)) = self.text.commit(&node.body) {
                        return RunUpdate::Text(rest, retry);
                    }
                }
                NodeKind::Reasoning => {
                    if let Some((rest, retry)) = self.reasoning.commit(&node.body) {
                        return RunUpdate::Reasoning(rest, retry);
                    }
                }
                NodeKind::ToolCall => {
                    self.text.streamed.clear();
                    self.reasoning.streamed.clear();
                }
                NodeKind::Config => {
                    self.spawned_subtask |= node
                        .meta
                        .as_ref()
                        .and_then(|meta| meta.get("subtask_branch"))
                        .is_some_and(serde_json::Value::is_string);
                }
                _ => {}
            },
            ServerEvent::UsageUpdated {
                used,
                size,
                input_tokens,
                output_tokens,
                cache_read_tokens,
                cache_write_tokens,
                ..
            } if seq.is_none_or(|seq| self.seen_usage.insert((run, seq))) => {
                self.add_usage([
                    *input_tokens,
                    *output_tokens,
                    *cache_read_tokens,
                    *cache_write_tokens,
                ]);
                self.context_used = Some(*used);
                return RunUpdate::Usage {
                    used: *used,
                    size: *size,
                };
            }
            ServerEvent::Error { code, message, .. } => {
                if self.error.is_none() {
                    self.error = Some((code.clone(), message.clone()));
                }
            }
            _ => {}
        }
        RunUpdate::None
    }

    pub fn usage(&self) -> Option<[u64; 4]> {
        self.usage
    }
    pub fn phase(&self) -> Option<RunPhase> {
        self.phase
    }
    pub fn context_used(&self) -> Option<u64> {
        self.context_used
    }
    pub fn spawned_subtask(&self) -> bool {
        self.spawned_subtask
    }

    pub fn add_subtask_usage(&mut self, counts: [Option<u64>; 4]) {
        if !std::mem::replace(&mut self.added_subtask_usage, true) {
            self.add_usage(counts);
        }
    }

    fn add_usage(&mut self, counts: [Option<u64>; 4]) {
        if counts.iter().any(Option::is_some) {
            for (sum, count) in self.usage.get_or_insert([0; 4]).iter_mut().zip(counts) {
                *sum = sum.saturating_add(count.unwrap_or(0));
            }
        }
    }

    pub fn failure(&self) -> (&str, &str) {
        self.error
            .as_ref()
            .map_or(("failed", "the run failed"), |(code, message)| {
                (code.as_str(), message.as_str())
            })
    }

    /// A connected client either receives a stop reason or the run failure.
    pub fn stop_reason(&self) -> Option<Result<&'static str, (&str, &str)>> {
        Some(match self.phase? {
            RunPhase::Done => Ok("end_turn"),
            RunPhase::Aborted | RunPhase::Interrupted | RunPhase::Fenced => Ok("cancelled"),
            RunPhase::Failed => Err(self.failure()),
            RunPhase::Running | RunPhase::Parked => return None,
        })
    }

    pub fn exit(&self, local_stop: Option<u8>) -> RunExit<'_> {
        let exit = |code, status, error| RunExit {
            code,
            status,
            error,
        };
        let fixed = |code, kind, message| exit(code, kind, Some((kind, message)));
        match (local_stop, self.phase) {
            (Some(3), _) => fixed(
                3,
                "approval_required",
                "a tool call needs approval and nobody can give it",
            ),
            (Some(124), _) => fixed(124, "timed_out", "the run took longer than --timeout"),
            (Some(code), _) => fixed(code, "aborted", "a signal stopped the run"),
            (None, Some(RunPhase::Done)) => exit(0, "done", None),
            (None, Some(RunPhase::Aborted)) => {
                fixed(5, "aborted", "another client stopped the run")
            }
            (None, Some(RunPhase::Fenced)) => {
                fixed(5, "aborted", "another client moved the branch head")
            }
            (None, Some(RunPhase::Interrupted)) => exit(
                1,
                "failed",
                Some(self.error.as_ref().map_or(
                    ("interrupted", "the harness stopped before the run finished"),
                    |(code, message)| (code.as_str(), message.as_str()),
                )),
            ),
            (None, Some(RunPhase::Failed)) => {
                let error = self.failure();
                let (code, status) = if error.0 == "driver_budget" {
                    (4, "max_turns")
                } else {
                    (1, "failed")
                };
                exit(code, status, Some(error))
            }
            (None, _) => exit(
                1,
                "failed",
                Some(
                    self.error
                        .as_ref()
                        .map_or(("closed", "the event stream closed"), |(code, message)| {
                            (code.as_str(), message.as_str())
                        }),
                ),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_call_draft_obeys_epoch_fencing() {
        let mut fold = RunFold::default();
        let running = ServerEvent::RunState {
            session_uid: "s".into(),
            branch_id: "b".into(),
            run_id: 7,
            phase: RunPhase::Running,
            epoch: 2,
            turn_key: None,
            resume_turn_key: None,
        };
        assert!(matches!(fold.observe(7, None, &running), RunUpdate::None));

        let call = ToolCallDraftView {
            call_id: "call_1".into(),
            tool: "read_file".into(),
            summary: "src/lib.rs".into(),
            arg_bytes: 128,
            done: false,
        };
        let draft = |epoch| ServerEvent::ToolCallDraft {
            session_uid: "s".into(),
            branch_id: "b".into(),
            run_id: 7,
            epoch,
            calls: vec![call.clone()],
        };

        let stale = draft(1);
        assert!(matches!(fold.observe(7, None, &stale), RunUpdate::None));

        let current = draft(2);
        match fold.observe(7, None, &current) {
            RunUpdate::ToolDraft(calls) => assert_eq!(calls, std::slice::from_ref(&call)),
            _ => panic!("expected RunUpdate::ToolDraft for current epoch"),
        }

        let newer = draft(3);
        match fold.observe(7, None, &newer) {
            RunUpdate::ToolDraft(calls) => assert_eq!(calls, std::slice::from_ref(&call)),
            _ => panic!("expected RunUpdate::ToolDraft for newer epoch"),
        }
    }
}
