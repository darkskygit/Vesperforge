use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use vf_harness_proto::tree::{
    NodeKind, SessionTreeView, TreeNavigatePlacement, TreeNavigatePreview, TreeNavigateRequest,
};

use crate::state::ClientState;

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Request {
    pub generation: u32,
    pub session: String,
    pub branch: String,
    pub revision: u64,
    #[serde(flatten)]
    pub kind: RequestKind,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(tag = "operation", rename_all = "snake_case")]
pub enum RequestKind {
    Load,
    Preview { target: i64, placement: TreeNavigatePlacement },
    Navigate { navigation: TreeNavigateRequest, previous: Option<i64>, completion: Completion },
    Label { target: i64, label: String },
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub enum Completion {
    Move,
    Sibling,
    Restore { record: i64, files: u64 },
    Undo,
    UndoReview { record: i64 },
}

#[derive(Deserialize)]
pub(crate) struct NavigationResponse {
    #[serde(flatten)]
    pub navigation: vf_harness_proto::tree::NavigateTreeResponse,
    pub snapshot: crate::state::PathSnapshot,
}

#[derive(Default)]
pub(crate) struct TreeNavigator {
    pub open: Option<TreePanel>,
    pub cache: Option<SessionTreeView>,
    pub generation: u32,
    pub loading: Option<Request>,
    pub previewing: Option<Request>,
    pub writing: Option<Request>,
    pub carry_summary: bool,
    pub undo: Option<TreeUndo>,
}

impl TreeNavigator {
    pub fn is_visible(&self) -> bool {
        self.open.as_ref().is_some_and(|panel| !panel.direct_rewind)
    }
}

pub(crate) struct TreeUndo {
    pub branch: String,
    pub head: Option<i64>,
    pub previous: i64,
    pub record: Option<i64>,
}

#[derive(Default)]
pub(crate) struct TreePanel {
    pub selected: Option<i64>,
    pub query: String,
    pub filter: usize,
    pub expanded: BTreeSet<i64>,
    /// Turns whose tool calls show one by one under `All`.
    pub expanded_steps: BTreeSet<i64>,
    pub scroll: f32,
    pub scroll_limit: f32,
    pub keep_selected_visible: bool,
    pub label: Option<String>,
    pub touch_menu: bool,
    pub preview: Option<TreeNavigatePreview>,
    pub preview_rev: Option<u64>,
    pub pending_commit: Option<bool>,
    pub error: Option<String>,
    pub load_error: bool,
    pub direct_rewind: bool,
    pub restore_files: bool,
}

#[derive(Clone)]
pub(crate) struct Row {
    pub id: i64,
    pub turn: i64,
    pub tip: i64,
    pub kind: NodeKind,
    pub text: String,
    pub label: Option<String>,
    pub branch: Option<(String, bool)>,
    pub active: bool,
    pub current: bool,
    pub depth: usize,
    pub fork: bool,
    pub line: Option<i64>,
    pub hidden: usize,
    pub time: i64,
    /// A row inside its turn, one level in: a reply, a step or the folded steps.
    pub inner: bool,
    /// The folded tool calls of the turn `turn` this row stands for. Its `id` is `-turn`, so it
    /// is never a rewind target.
    pub steps: usize,
}

impl Row {
    pub fn ancestor_depths(&self) -> std::ops::Range<usize> {
        0..self.depth
    }

    pub fn placement(&self) -> TreeNavigatePlacement {
        if matches!(self.kind, NodeKind::User | NodeKind::Inject) {
            TreeNavigatePlacement::Before
        } else {
            TreeNavigatePlacement::After
        }
    }
}

pub(crate) fn siblings(state: &ClientState, turn: i64) -> Option<(usize, &[vf_harness_proto::tree::SiblingTurnRef])> {
    let siblings = &state.turn_summaries.get(&turn)?.siblings;
    let index = siblings.iter().position(|s| s.turn_node_id == turn)?;
    (siblings.len() > 1).then_some((index, siblings))
}

fn row_preview(kind: NodeKind, text: &str) -> String {
    match kind {
        NodeKind::Assistant => super::plain_preview_line(text),
        NodeKind::Summary | NodeKind::Compaction => format!("Summary  {}", super::plain_preview_line(text)),
        _ => text.to_owned(),
    }
}

/// Projects the loaded causal path while the tree request is in flight.
fn path_rows(state: &ClientState) -> Vec<Row> {
    let mut turn = None;
    let mut rows: Vec<Row> = Vec::new();
    let head = state.active_branch().and_then(|b| b.head_node_id);
    let mut path = state.active_branch_path().into_iter().filter(|n|
        !matches!(n.kind, NodeKind::Config | NodeKind::FileRollback | NodeKind::PluginStatePatch)).peekable();
    while let Some(node) = path.next() {
        let standalone = node.kind == NodeKind::Summary || node.kind == NodeKind::Compaction
            && path.peek().is_none_or(|next| matches!(next.kind, NodeKind::User | NodeKind::Summary | NodeKind::Compaction));
        if standalone || super::turn_detail::is_turn_start(node) {
            if siblings(state, node.id).is_some() && let Some(parent) = turn
                && let Some(row) = rows.iter_mut().rev().find(|row| row.id == parent)
            {
                row.fork = true;
            }
            turn = Some(node.id);
        }
        if let Some(turn) = turn
            && (standalone
                || matches!(node.kind, NodeKind::User | NodeKind::ToolCall)
                || node.kind == NodeKind::Inject
                    && super::stream::session_message_meta(node).is_some()
                || node.kind == NodeKind::Assistant && !node.body.trim().is_empty())
        {
            let text = if let Some(msg) = super::stream::session_message_meta(node) {
                crate::stream::session_message_one_line(&msg)
            } else {
                row_preview(node.kind, &super::first_line(&node.body))
            };
            rows.push(Row {
                id: node.id, turn, tip: node.id, kind: node.kind,
                text,
                label: None, branch: None, active: true,
                current: false, depth: 0, fork: false, line: None, hidden: 0,
                time: node.created_ms, inner: false, steps: 0,
            });
        }
    }
    if let Some(row) = rows.last_mut() {
        row.current = !matches!(row.kind, NodeKind::User | NodeKind::Inject) || head == Some(row.id);
    }
    rows
}

pub(crate) fn rows(tree: &TreeNavigator, state: &ClientState) -> Vec<Row> {
    let Some(panel) = &tree.open else { return Vec::new() };
    let Some(view) = &tree.cache else {
        let mut rows = path_rows(state);
        if panel.filter == 0 && panel.query.trim().is_empty() {
            let replies: BTreeSet<_> = rows.windows(2).filter_map(|pair| (pair[1].kind == NodeKind::Compaction).then_some(pair[0].id)).collect();
            rows.retain(|r| matches!(r.kind, NodeKind::User | NodeKind::Inject | NodeKind::Summary | NodeKind::Compaction)
                || r.current || r.kind == NodeKind::Assistant && replies.contains(&r.id));
        }
        rows.retain(|r| matches_filter(r, panel));
        return rows;
    };
    let known: BTreeSet<_> = view.nodes.iter().map(|n| n.turn_node_id).collect();
    let parent_of = |node: &vf_harness_proto::tree::TreeTurnNode| node.user_parent_node_id.filter(|id| known.contains(id));
    let mut children: BTreeMap<Option<i64>, Vec<_>> = BTreeMap::new();
    for node in &view.nodes {
        children.entry(parent_of(node)).or_default().push(node);
    }
    let flat = panel.filter == 2 || !panel.query.trim().is_empty();
    enum Visit { Children(Option<i64>, usize, Option<i64>), Rows(Vec<Row>) }
    let mut stack = vec![Visit::Children(None, 0, None)];
    let mut rows = Vec::new();
    let mut counts = BTreeMap::new();
    for node in view.nodes.iter().rev() {
        let count = *counts.entry(Some(node.turn_node_id)).or_insert(0);
        *counts.entry(parent_of(node)).or_insert(0) += count + 1;
    }
    while let Some(visit) = stack.pop() {
        let (parent, depth, line) = match visit {
            Visit::Children(parent, depth, line) => (parent, depth, line),
            Visit::Rows(group) => { rows.extend(group); continue; }
        };
        let Some(siblings) = children.get(&parent) else { continue };
        // Keep each side line next to its fork before following the continuing line.
        let mut siblings = siblings.clone();
        siblings.sort_by_key(|n| (!n.on_active_path, n.turn_node_id));
        let continuing = siblings.first().map(|n| n.turn_node_id);
        siblings.rotate_left(1);
        let mut groups = Vec::new();
        for node in siblings {
            let side = Some(node.turn_node_id) != continuing || (line.is_none() && !node.on_active_path);
            let depth = depth + usize::from(side && parent.is_some());
            let line = if side { Some(node.turn_node_id) } else { line };
            let collapsed = side && !flat && !panel.expanded.contains(&node.turn_node_id);
            let leaf = !children.contains_key(&Some(node.turn_node_id)) || !node.branch_ids.is_empty();
            let branch = view.branches.iter().find(|b| node.branch_ids.contains(&b.id) && b.id == view.active_branch)
                .or_else(|| view.branches.iter().find(|b| node.branch_ids.contains(&b.id)));
            let tip = branch.and_then(|b| b.head_node_id).unwrap_or(node.tip_node_id);
            let current = view.active_head_node_id == Some(tip);
            let base = Row {
                id: node.turn_node_id, turn: node.turn_node_id, tip,
                kind: node.kind,
                text: row_preview(node.kind, &node.prompt_preview), label: node.bookmark_label.clone(),
                branch: leaf.then(|| branch.map(|b| (b.name.clone(), b.id == view.active_branch))).flatten(),
                active: node.on_active_path, current: current && node.items.is_empty(),
                depth, fork: children.get(&Some(node.turn_node_id)).is_some_and(|list| list.len() > 1),
                line, hidden: if collapsed { counts.get(&Some(node.turn_node_id)).copied().unwrap_or(0) } else { 0 },
                time: node.created_ms, inner: false, steps: 0,
            };
            let mut group = vec![base.clone()];
            if !collapsed {
                let last = node.last_reply_node_id.or_else(|| node.items.last().map(|item| item.node_id));
                // `All` folds a turn's tool calls into one row between its prompt and its reply.
                let fold = panel.filter == 1 && !flat;
                let steps = node.items.iter().filter(|item| item.kind == NodeKind::ToolCall).count();
                let open = panel.expanded_steps.contains(&node.turn_node_id);
                let mut folded = false;
                for item in &node.items {
                    let end = last == Some(item.node_id) && (leaf || children[&Some(node.turn_node_id)].iter().any(|n| n.kind == NodeKind::Compaction));
                    if flat || panel.filter == 1 || end {
                        let step = fold && item.kind == NodeKind::ToolCall;
                        if step && !folded {
                            folded = true;
                            group.push(Row {
                                id: -node.turn_node_id, kind: NodeKind::ToolCall,
                                text: format!("{steps} {}", if steps == 1 { "step" } else { "steps" }),
                                label: None, branch: None, current: false, fork: false, hidden: 0, inner: true, steps,
                                ..base.clone()
                            });
                        }
                        if step && !open && !end {
                            continue;
                        }
                        group.push(Row {
                            id: item.node_id, kind: item.kind, text: row_preview(item.kind, &item.summary),
                            label: item.bookmark_label.clone(), branch: if end { base.branch.clone() } else { None },
                            current: current && end, fork: false, hidden: 0, inner: fold, ..base.clone()
                        });
                    }
                }
                if base.label.is_some() && group[1..].iter().any(|row| row.label == base.label && matches_filter(row, panel)) {
                    group[0].label = None;
                }
                if group.len() > 1 && group.last().is_some_and(|row| row.branch.is_some()) {
                    group[0].branch = None;
                }
            }
            // A marker after each group lets this walk stay iterative even for deep sessions.
            groups.push((group, (!collapsed).then_some((Some(node.turn_node_id), depth, line))));
        }
        for (group, next) in groups.into_iter().rev() {
            if let Some((parent, depth, line)) = next { stack.push(Visit::Children(parent, depth, line)); }
            stack.push(Visit::Rows(group));
        }
    }
    rows.retain(|r| matches_filter(r, panel));
    rows
}

fn matches_filter(row: &Row, panel: &TreePanel) -> bool {
    if panel.filter == 2 && row.label.is_none() { return false; }
    let q = panel.query.trim().to_lowercase();
    q.is_empty()
        || row.text.to_lowercase().contains(&q)
        || row.label.as_ref().is_some_and(|l| l.to_lowercase().contains(&q))
        || row.branch.as_ref().is_some_and(|(name, _)| name.to_lowercase().contains(&q))
}
