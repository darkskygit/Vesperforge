use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;

use serde::Serialize;
use vf_harness_proto::tree::{Node, NodeKind, TurnDetailView, TurnStepDetail, TurnSummary, TurnToolCallDetail};

use crate::app::VfWebApp;
use crate::inspector::{ChangedFileSummary, RightStageMode};
use crate::state::ClientState;
use crate::stream::ToolStatus;

pub(crate) struct Detail {
    pub wire: TurnDetailView,
    pub files: Vec<ChangedFileSummary>,
    pub outputs: BTreeMap<i64, OutputLines>,
}

impl Detail {
    fn decode(raw: &str) -> Option<Self> {
        let wire: TurnDetailView = serde_json::from_str(raw).ok()?;
        let diff =
            vf_harness_proto::workspace::GitDiffView { files: wire.files.iter().map(|file| file.diff.clone()).collect(), ..Default::default() };
        let (_, files) = super::from_git_diff_view(&diff);
        let outputs = wire.steps.iter().flat_map(|s| &s.tool_calls).map(|t| (t.call_node_id, OutputLines::new(&t.output))).collect();
        Some(Self { wire, files, outputs })
    }
}

/// Indexes output once so a frame walks only the lines it paints.
pub(crate) struct OutputLines {
    pub ranges: Vec<Range<usize>>,
    pub longest: Range<usize>,
}

impl OutputLines {
    pub fn new(text: &str) -> Self {
        let mut start = 0;
        let mut longest = 0..0;
        let ranges = text
            .split_inclusive('\n')
            .map(|line| {
                let end = start + line.strip_suffix('\n').map_or(line, |s| s.strip_suffix('\r').unwrap_or(s)).len();
                let range = start..end;
                start += line.len();
                if range.len() > longest.len() {
                    longest = range.clone();
                }
                range
            })
            .collect();
        Self { ranges, longest }
    }
}

#[derive(Default)]
pub(crate) struct TurnInspector {
    pub tree_tip: Option<i64>,
    pub scroll: f32,
    pub scroll_x: BTreeMap<String, f32>,
    pub expanded: BTreeSet<i64>,
    pub files: BTreeSet<String>,
    pub focused: Option<i64>,
    pub locate: Option<String>,
    pub menu: bool,
    pub prompt_open: bool,
    pub failed: bool,
    pub raw_failures: BTreeSet<i64>,
    raw: VecDeque<(i64, String, OutputLines)>,
    pub anchor: Option<(String, f32)>,
    pub copied_at: Option<u64>,
    cache: VecDeque<((String, i64, i64), Arc<Detail>)>,
    generation: u32,
    pending: Option<Request>,
    queued_raw: VecDeque<i64>,
    pub(crate) thought_wraps: RefCell<HashMap<i64, crate::stream::ThoughtWrapCache>>,
}

#[derive(Serialize)]
pub struct Request {
    pub generation: u32,
    pub session_uid: String,
    pub branch_id: String,
    pub turn: i64,
    pub tip: i64,
    pub node: Option<i64>,
}

impl TurnInspector {
    pub fn reset(&mut self) {
        let cache = std::mem::take(&mut self.cache);
        let generation = self.generation;
        *self = Self { cache, generation, ..Self::default() };
    }

    pub fn detail(&self, session: &str, turn: i64, tip: i64) -> Option<&Arc<Detail>> {
        self.cache.iter().find(|((sid, id, leaf), _)| (sid.as_str(), *id, *leaf) == (session, turn, tip)).map(|(_, value)| value)
    }

    pub fn loading(&self) -> bool {
        self.pending.is_some()
    }

    pub fn raw(&self, node: i64) -> Option<(&str, &OutputLines)> {
        self.raw.iter().find(|(id, _, _)| *id == node).map(|(_, text, lines)| (text.as_str(), lines))
    }

    pub fn raw_pending(&self, node: i64) -> bool {
        self.queued_raw.contains(&node) || self.pending.as_ref().is_some_and(|req| req.node == Some(node))
    }

    pub fn request_raw(&mut self, node: i64) {
        if self.raw(node).is_none() && !self.raw_pending(node) {
            self.raw_failures.remove(&node);
            self.queued_raw.push_back(node);
        }
    }
}

pub(crate) fn is_turn_start(node: &Node) -> bool {
    (node.kind == NodeKind::User
        && !node
            .meta
            .as_ref()
            .is_some_and(|m| m["steered"] == true || m.get("job_wake").is_some()))
        || super::stream::session_message_meta(node).is_some()
        || super::stream::team_message_meta(node, None).is_some()
}

pub(crate) fn turn_nodes(state: &ClientState, turn: i64) -> Vec<&Node> {
    let nodes = state.active_branch_path();
    let starts_turn = |n: &Node| is_turn_start(n) || n.kind == NodeKind::Summary;
    nodes.iter().copied().enumerate()
        .skip_while(|(_, node)| node.id != turn)
        .take_while(|(idx, node)| node.id == turn || !starts_turn(node) && (node.kind != NodeKind::Compaction
            || nodes[idx + 1..].iter().take_while(|n| !starts_turn(n) && n.kind != NodeKind::Compaction)
                .any(|n| matches!(n.kind, NodeKind::Reasoning | NodeKind::ToolCall | NodeKind::ToolResult | NodeKind::SkippedToolResult | NodeKind::Assistant))))
        .map(|(_, node)| node)
        .collect()
}

/// The prompt a turn detail shows: team mail opens with its sender label instead of the
/// `Message #N from name (uid):` envelope or the `[System: ...]` wrapper.
pub(crate) fn display_prompt<'a>(
    prompt: &'a str,
    first: Option<&Node>,
    labels: Option<&BTreeMap<String, String>>,
) -> std::borrow::Cow<'a, str> {
    match first.and_then(|node| super::stream::team_message_meta(node, labels)) {
        Some(msg) if msg.body.is_empty() => format!("From {}", msg.from_label).into(),
        Some(msg) => format!("From {}\n{}", msg.from_label, msg.body).into(),
        None => prompt.into(),
    }
}

fn results_by_call<'a>(nodes: &[&'a Node]) -> BTreeMap<i64, &'a Node> {
    nodes
        .iter()
        .filter(|n| matches!(n.kind, NodeKind::ToolResult | NodeKind::SkippedToolResult))
        .filter_map(|node| node.call_node_id.map(|id| (id, *node)))
        .collect()
}

/// How the calls of a turn that reported no result ended, as their stream rows show it. The detail
/// response only says that the text stored for the model is an error. A job reports on its own card.
pub(crate) fn stopped_calls(state: &ClientState, nodes: &[&Node]) -> BTreeMap<i64, ToolStatus> {
    let results = results_by_call(nodes);
    nodes
        .iter()
        .filter(|node| node.kind == NodeKind::ToolCall)
        .filter(|node| results.contains_key(&node.id) || !state.jobs.values().any(|job| job.call_node_id == node.id))
        .filter_map(|node| Some((node.id, super::stream::stopped_status(state, node, results.get(&node.id).copied())?)))
        .collect()
}

pub(crate) fn preview(state: &ClientState, nodes: &[&Node], live: bool) -> Option<TurnDetailView> {
    let prompt = *nodes.first()?;
    let tip = nodes.last()?.id;
    let results = results_by_call(nodes);
    let mut steps = Vec::new();
    for node in &nodes[1..] {
        let mut step = TurnStepDetail {
            step_index: steps.len() as u32 + 1,
            gen_id: node.gen_id,
            model: None,
            effort: None,
            reasoning_node_id: None,
            reasoning: String::new(),
            text_node_id: None,
            text: String::new(),
            telemetry: Default::default(),
            tool_calls: Vec::new(),
        };
        match node.kind {
            NodeKind::Reasoning => {
                step.reasoning_node_id = Some(node.id);
                step.reasoning.clone_from(&node.body);
            }
            NodeKind::Assistant => {
                step.text_node_id = Some(node.id);
                step.text.clone_from(&node.body);
            }
            NodeKind::ToolCall => {
                let exec = state.execs.get(&node.id);
                let result = results.get(&node.id);
                let output = if let Some(result) = result {
                    result.body.clone()
                } else {
                    state.live_output.get(&node.id).map(|tail| tail.lines().collect::<Vec<_>>().join("\n")).unwrap_or_default()
                };
                let meta = node.meta.as_ref();
                step.tool_calls.push(TurnToolCallDetail {
                    call_node_id: node.id,
                    result_node_id: result.map(|r| r.id),
                    call_id: node.call_id.clone(),
                    tool: exec
                        .map(|e| e.tool_name.clone())
                        .or_else(|| meta?.get("tool")?.as_str().map(str::to_owned))
                        .unwrap_or_else(|| "tool".to_owned()),
                    args: exec
                        .and_then(|e| e.record.final_args.clone())
                        .or_else(|| meta?.get("args").cloned())
                        .or_else(|| serde_json::from_str(&node.body).ok())
                        .unwrap_or_default(),
                    output_total_bytes: result.and_then(|r| r.body_bytes).unwrap_or(output.len() as u64),
                    output_truncated: result.is_some_and(|r| r.body_truncated),
                    output,
                    is_error: exec.is_some_and(|e| e.is_error),
                    exit_code: None,
                    duration_ms: exec.and_then(|e| e.duration_ms),
                    approval_source: None,
                    changed_file: None,
                });
            }
            _ => continue,
        }
        steps.push(step);
    }
    if live && let Some(run) = state.active_branch_id().and_then(|id| state.active_runs.get(id)) {
        steps.push(TurnStepDetail {
            step_index: steps.len() as u32 + 1,
            gen_id: None,
            model: None,
            effort: None,
            reasoning_node_id: Some(i64::MAX - 1),
            reasoning: run.streaming_reasoning.clone(),
            text_node_id: Some(i64::MAX),
            text: run.streaming_text.clone(),
            telemetry: Default::default(),
            tool_calls: Vec::new(),
        });
    }
    let prompt_text = if let Some(msg) = super::stream::session_message_meta(prompt) {
        let label = crate::stream::session_message_source_label(&msg.from_title);
        if msg.message.is_empty() {
            label
        } else {
            format!("{label}\n{}", msg.message)
        }
    } else {
        prompt.body.clone()
    };
    Some(TurnDetailView {
        turn_node_id: prompt.id,
        tip_node_id: tip,
        branch_id: state.active_branch_id().map(str::to_owned),
        prompt: prompt_text,
        created_ms: prompt.created_ms,
        bookmark_label: None,
        summary: state.turn_summaries.get(&prompt.id).cloned().unwrap_or(TurnSummary {
            turn_node_id: prompt.id,
            tip_node_id: tip,
            ..Default::default()
        }),
        steps,
        files: Vec::new(),
    })
}

impl VfWebApp {
    pub(crate) fn turn_detail_target(&self) -> Option<(i64, bool)> {
        if self.address_loading {
            return None;
        }
        let RightStageMode::TurnDetail { turn, .. } = &self.right_stage else { return None };
        let turn = *turn;
        let state = self.turn_detail_state()?;
        let branch = state.active_branch_id()?;
        let running = state
            .active_runs
            .get(branch)
            .is_some_and(|r| r.phase == vf_harness_proto::events::RunPhase::Running);
        let live = running
            && !state.run_is_summary(branch)
            && state.active_branch_path().iter().rev().find(|n| is_turn_start(n)).is_some_and(|n| n.id == turn);
        Some((turn, live))
    }

    pub fn take_turn_detail_request(&mut self) -> Option<Request> {
        let (turn, live) = self.turn_detail_target()?;
        let (session, branch, tip) = {
            let state = self.turn_detail_state()?;
            let session = state.session.as_ref()?.uid.clone();
            let branch = state.active_branch_id()?.to_owned();
            let tip = self.turn_detail.tree_tip.or_else(|| turn_nodes(state, turn).last().map(|n| n.id))?;
            (session, branch, tip)
        };
        let ui = &mut self.turn_detail;
        if ui.pending.is_some() || ui.failed || live {
            return None;
        }
        let node = ui.queued_raw.pop_front();
        if node.is_none() && ui.detail(&session, turn, tip).is_some() {
            return None;
        }
        ui.generation = ui.generation.wrapping_add(1);
        let request = || Request { generation: ui.generation, session_uid: session.clone(), branch_id: branch.clone(), turn, tip, node };
        ui.pending = Some(request());
        Some(request())
    }

    pub fn turn_detail_is_current(&self, generation: u32) -> bool {
        let Some(state) = self.turn_detail_state() else {
            return false;
        };
        self.turn_detail.pending.as_ref().is_some_and(|req| {
            req.generation == generation
                && self.turn_detail_target() == Some((req.turn, false))
                && state.session.as_ref().is_some_and(|s| s.uid == req.session_uid)
                && state.active_branch_id() == Some(req.branch_id.as_str())
                && self.turn_detail.tree_tip.or_else(|| turn_nodes(state, req.turn).last().map(|n| n.id)) == Some(req.tip)
        })
    }

    pub fn fail_turn_detail_request(&mut self) {
        if let Some(generation) = self.turn_detail.pending.as_ref().map(|req| req.generation) {
            self.finish_turn_detail_request(generation, false, String::new());
        }
    }

    pub fn discard_turn_detail_request(&mut self, generation: u32) -> bool {
        self.turn_detail.pending.take_if(|req| req.generation == generation).is_some()
    }

    pub fn finish_turn_detail_request(&mut self, generation: u32, ok: bool, mut body: String) {
        let current = self.turn_detail_is_current(generation);
        let ui = &mut self.turn_detail;
        let Some(req) = ui.pending.take_if(|req| req.generation == generation) else { return };
        if !current {
            return;
        }
        if ok
            && ui.scroll > 0.0
            && let Some(draw) = &self.right_stage_metrics.turn_draw
        {
            ui.anchor = draw
                .positions
                .iter()
                .min_by(|(_, a), (_, b)| (*a - ui.scroll).abs().total_cmp(&(*b - ui.scroll).abs()))
                .map(|(id, y)| (id.clone(), y - ui.scroll));
        }
        if let Some(node) = req.node {
            if ok {
                body.truncate(body.floor_char_boundary(4 * 1024 * 1024));
                body.shrink_to_fit();
                if ui.raw.len() == 2 {
                    ui.raw.pop_front();
                }
                let lines = OutputLines::new(&body);
                ui.raw.push_back((node, body, lines));
            } else {
                ui.raw_failures.insert(node);
            }
        } else if ok
            && let Some(detail) = Detail::decode(&body)
            && detail.wire.turn_node_id == req.turn
            && detail.wire.tip_node_id == req.tip
        {
            ui.cache.push_back(((req.session_uid, req.turn, req.tip), Arc::new(detail)));
            if ui.cache.len() > 4 {
                ui.cache.pop_front();
            }
        } else {
            ui.failed = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turn_detail_prompt_names_the_team_sender_without_envelope_or_system_wrapper() {
        let uid = "01a295c1-c674-7237-9882-eb119f0825de";
        let labels = BTreeMap::from([(uid.to_owned(), "Lead".to_owned())]);
        let node = |kind: &str, body: &str, meta: serde_json::Value| -> Node {
            serde_json::from_value(serde_json::json!({
                "id": 7, "session_uid": "s-worker", "kind": kind, "body": body, "meta": meta, "created_ms": 1,
            })).unwrap()
        };
        let mail = format!("Message #2 from lead ({uid}):\nRead README.md.\nThen reply.");
        for (node, labels, want) in [
            (node("inject", &mail, serde_json::json!({"message": 2, "from": uid})), Some(&labels),
                "From Lead\nRead README.md.\nThen reply.".to_owned()),
            (node("inject", "[System: member worker ended run (failed: HTTP 503)]",
                serde_json::json!({"message": 5, "from": "system"})), None,
                "From System\nmember worker ended run (failed: HTTP 503)".to_owned()),
            (node("user", &mail, serde_json::Value::Null), Some(&labels), mail.clone()),
        ] {
            assert_eq!(display_prompt(&node.body, Some(&node), labels), want);
        }
        assert_eq!(display_prompt("Typed prompt", None, Some(&labels)), "Typed prompt");
    }
}
