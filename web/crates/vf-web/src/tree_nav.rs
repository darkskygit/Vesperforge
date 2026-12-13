use std::collections::{BTreeMap, BTreeSet};

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, PathData, SceneBuilder, SurfaceTier};
use vf_gpui::text::{TextMeasurer, TypeMetrics, TypeStep, type_metrics};
use vf_gpui::theme::{ThemeMode, ThemeTokenStore};
use vf_harness_proto::tree::{Node, NodeKind};

use crate::state::ClientState;
use crate::ui::{ButtonKind, button, label};

/// Which nodes the Tree panel presents.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TreeFilter {
    #[default]
    Turns,
    Forks,
    All,
}

impl TreeFilter {
    const OPTIONS: [(Self, &'static str, &'static str); 3] = [
        (Self::Turns, "Turns", "turns"),
        (Self::Forks, "Forks", "forks"),
        (Self::All, "All", "all"),
    ];
}

/// Single row rendered in the Tree panel. An aggregated row targets its last node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeRowModel {
    pub node_id: i64,
    pub node_ids: Vec<i64>,
    pub depth: usize,
    rail: i64,
    from_fork: Option<i64>,
    pub icon: IconId,
    pub on_active_path: bool,
    pub branch_point: bool,
    pub is_head: bool,
    pub branch_labels: Vec<(String, String)>,
    pub unnamed_tip: bool,
    pub summary: String,
    pub steps: usize,
    pub tool_batch: Option<i64>,
}

/// Selection and presentation state for the Tree panel.
#[derive(Clone, Debug, Default)]
pub struct TreeNavState {
    pub selected_node_id: Option<i64>,
    pub pending_move_head_node_id: Option<i64>,
    pub collapsed_turns: BTreeSet<i64>,
    pub menu_open: Option<i64>,
    pub filter: TreeFilter,
}

/// Projects the known causal tree without changing any branch pointer.
pub fn build_tree_rows(state: &ClientState, filter: TreeFilter) -> Vec<TreeRowModel> {
    let active_ids: BTreeSet<i64> = state.active_branch_path().iter().map(|n| n.id).collect();
    let active_bid = state.active_branch_id();
    let active_head = state.active_branch().and_then(|b| b.head_node_id);
    let mut children: BTreeMap<Option<i64>, Vec<i64>> = BTreeMap::new();
    for node in state.nodes.values() {
        let parent = node.parent_id.filter(|id| state.nodes.contains_key(id));
        children.entry(parent).or_default().push(node.id);
    }
    let mut heads: BTreeMap<i64, Vec<(String, String)>> = BTreeMap::new();
    for (bid, branch) in &state.branches {
        if let Some(id) = branch.head_node_id {
            heads
                .entry(id)
                .or_default()
                .push((bid.clone(), branch.name.clone()));
        }
    }

    let mut rows: Vec<TreeRowModel> = Vec::new();
    let mut stack: Vec<_> = children
        .get(&None)
        .into_iter()
        .flatten()
        .rev()
        .map(|&id| (id, 0, id, None))
        .collect();
    let mut steps_in_turn = 0;
    let mut previous_kind: Option<NodeKind> = None;
    let mut visited = BTreeSet::new();
    while let Some((id, depth, rail, from_fork)) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        let node = &state.nodes[&id];
        let kids = children.get(&Some(id)).map_or(&[][..], Vec::as_slice);
        let branch_point = kids.len() > 1;
        let primary = kids
            .iter()
            .find(|kid| active_ids.contains(kid))
            .or_else(|| kids.first());
        if let Some(&primary) = primary {
            // Keep the active path on the current rail. Draw its side branches at the fork.
            stack.push((primary, depth, rail, from_fork));
            stack.extend(
                kids.iter()
                    .rev()
                    .filter(|&&kid| kid != primary)
                    .map(|&kid| (kid, depth + 1, kid, Some(id))),
            );
        }

        let mut labels = heads.get(&id).cloned().unwrap_or_default();
        labels.sort_by_key(|(name, _)| Some(name.as_str()) != active_bid);
        let unnamed_tip = kids.is_empty() && labels.is_empty();
        if filter == TreeFilter::Forks && !branch_point && labels.is_empty() && !unnamed_tip {
            continue;
        }

        let starts_turn = node.kind == NodeKind::User
            && !node
                .meta
                .as_ref()
                .is_some_and(|meta| meta["steered"] == true);
        let continues_turn = filter == TreeFilter::Turns
            && !starts_turn
            && rows.last().is_some_and(|previous| {
                node.parent_id == Some(previous.node_id)
                    && !previous.branch_point
                    && previous.branch_labels.is_empty()
            });
        // Steps count the rows a turn shows: each tool call, and each run of reasoning.
        let steps = if filter == TreeFilter::Turns {
            if !continues_turn {
                steps_in_turn = 0;
                previous_kind = None;
            }
            let new_thought = node.kind == NodeKind::Reasoning && previous_kind != Some(NodeKind::Reasoning);
            if node.kind == NodeKind::ToolCall || new_thought {
                steps_in_turn += 1;
            }
            previous_kind = Some(node.kind);
            steps_in_turn
        } else {
            0
        };
        if continues_turn {
            let row = rows.last_mut().expect("continuation has a preceding row");
            row.node_id = id;
            row.node_ids.push(id);
            row.branch_point = branch_point;
            row.is_head = active_head == Some(id);
            row.branch_labels = labels;
            row.unnamed_tip = unnamed_tip;
            row.steps = steps;
        } else {
            let (icon, summary) = summarize_node(node, state);
            rows.push(TreeRowModel {
                node_id: id,
                node_ids: vec![id],
                depth,
                rail,
                from_fork,
                icon,
                on_active_path: active_ids.contains(&id),
                branch_point,
                is_head: active_head == Some(id),
                branch_labels: labels,
                unnamed_tip,
                summary,
                steps,
                tool_batch: (filter == TreeFilter::All)
                    .then(|| tool_batch(node, state))
                    .flatten(),
            });
        }
    }
    rows
}

fn tool_batch(node: &Node, state: &ClientState) -> Option<i64> {
    match node.kind {
        NodeKind::ToolCall => node.gen_id,
        NodeKind::ToolResult | NodeKind::SkippedToolResult => node
            .call_node_id
            .and_then(|id| state.nodes.get(&id))
            .and_then(|call| call.gen_id),
        _ => None,
    }
}

/// Draws the Tree panel, including the filter and its current row projection.
pub fn render_tree_nav(
    state: &ClientState,
    nav: &TreeNavState,
    bounds: Rect,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);
    let sep = theme.color(mode, "sep");
    let rail_color = theme.color(mode, "sep-strong");
    let ink = theme.color(mode, "ink");
    let secondary = theme.color(mode, "ink-2");
    let accent = theme.color(mode, "accent-ink");
    let bubble = theme.color(mode, "bubble");
    let left = bounds.x + 2.0 * u;
    let right = bounds.x + bounds.w - 2.0 * u;

    // The panel frame or the drawer draws the surface under the tree.
    scene.push_clip(bounds);

    let control_h = (sm.line_height + 2.0 * u).max(26.0);
    let control_y = bounds.y + u;
    let fork_w = measurer.measure_weighted("Fork", sm.size, false, FontWeight::Medium) + 4.0 * u;
    let tab_w = ((right - left - fork_w - u - 4.0) / 3.0).max(0.0);
    let tab_widths: Vec<f32> = TreeFilter::OPTIONS
        .iter()
        .map(|(_, name, _)| {
            (measurer.measure_weighted(name, sm.size, false, FontWeight::Medium) + 3.0 * u)
                .min(tab_w)
        })
        .collect();
    let track_w: f32 = tab_widths.iter().sum::<f32>() + 4.0;
    let track_rect = Rect::new(left, control_y, track_w, control_h);
    scene.fill_rect(
        track_rect,
        theme.color(mode, "sep"),
        geom.capsule(track_rect.h),
    );
    let mut x = left + 2.0;
    for ((filter, name, payload), width) in TreeFilter::OPTIONS.into_iter().zip(tab_widths) {
        let rect = Rect::new(x, control_y + 2.0, width, (control_h - 4.0).max(18.0));
        let selected = filter == nav.filter;
        if selected {
            scene.surface(
                rect,
                geom.capsule(rect.h),
                SurfaceTier::CardRaised,
                theme,
                mode,
            );
        }
        let text_w = measurer.measure_weighted(name, sm.size, false, FontWeight::Medium);
        label(
            scene,
            rect.x + ((rect.w - text_w) * 0.5).max(u),
            rect.y + (rect.h - sm.line_height) / 2.0,
            name,
            if selected { ink } else { secondary },
            sm,
            FontWeight::Medium,
            (width - 2.0 * u).max(1.0),
        );
        tree_hit(
            scene,
            format!("tree:filter:{payload}"),
            rect,
            "tree:filter",
            payload.to_owned(),
        );
        x += width;
    }
    let read_only = state.is_read_only_member();
    if !read_only {
        let fork_target = nav
            .selected_node_id
            .or_else(|| state.active_branch().and_then(|b| b.head_node_id));
        let fork = Rect::new(right - fork_w, control_y, fork_w, control_h);
        button(
            scene,
            theme,
            mode,
            fork,
            "Fork",
            sm,
            ButtonKind::Secondary,
            false,
            fork_target.is_none(),
        );
        if let Some(target) = fork_target {
            tree_hit(
                scene,
                "tree:fork_btn".to_owned(),
                fork,
                "tree:fork",
                target.to_string(),
            );
        }
    }

    let mut y = control_y + control_h + 2.0 * u;
    if !read_only && let Some(pending_id) = nav.pending_move_head_node_id {
        let banner = Rect::new(left, y, right - left, control_h);
        scene.fill_rect(banner, bubble, geom.capsule(banner.h));
        label(
            scene,
            left + 2.0 * u,
            y + (control_h - xs.line_height) / 2.0,
            format!("Move HEAD to #{pending_id}?"),
            accent,
            xs,
            FontWeight::Medium,
            banner.w - 4.0 * u,
        );
        y += control_h + u;
    }
    scene.push_clip(Rect::new(
        bounds.x,
        y,
        bounds.w,
        (bounds.y + bounds.h - y).max(0.0),
    ));

    let mut rail_ends = BTreeMap::<i64, f32>::new();
    let mut forks = BTreeMap::<i64, (f32, f32)>::new();
    let mut previous_batch = None;
    let row_h = (sm.line_height + 2.0 * u).max(28.0);
    let max_indent = ((bounds.w - 152.0) / (3.0 * u)).floor().clamp(0.0, 4.0) as usize;
    for row in build_tree_rows(state, nav.filter) {
        if y >= bounds.y + bounds.h {
            break;
        }
        if previous_batch.is_some() && row.tool_batch.is_some() && previous_batch != row.tool_batch
        {
            y += u;
        }
        let rect = Rect::new(left, y, right - left, row_h);
        let cy = y + row_h / 2.0;
        let marker_x = left + 3.0 * u + row.depth.min(max_indent) as f32 * 3.0 * u;
        let receipt_color = match row.icon {
            IconId::CheckCircle => Some(theme.color(mode, "ok")),
            IconId::Warning => Some(theme.color(mode, "err")),
            IconId::Pause => Some(secondary),
            _ => None,
        };
        let icon_offset = if row.branch_point && receipt_color.is_some() {
            4.0 * u
        } else {
            0.0
        };
        let summary_x = marker_x + icon_offset + 3.0 * u;
        let selected = nav
            .selected_node_id
            .is_some_and(|id| row.node_ids.contains(&id));
        if selected {
            scene.fill_rect(rect, bubble, geom.capsule(rect.h));
        }

        if let Some(prev_y) = rail_ends.insert(row.rail, cy) {
            scene.line(marker_x, prev_y + 7.0, marker_x, cy - 7.0, rail_color, 1.0);
        } else if let Some(&(fork_x, fork_y)) = row.from_fork.and_then(|id| forks.get(&id)) {
            scene.path(
                &PathData::new()
                    .move_to(fork_x + 6.0, fork_y)
                    .line_to(marker_x, fork_y)
                    .line_to(marker_x, cy - 7.0),
                rail_color,
                Some(1.0),
            );
        }
        if row.branch_point {
            forks.insert(row.node_id, (marker_x, cy));
            let marker = PathData::new()
                .move_to(marker_x, cy - 5.0)
                .line_to(marker_x + 5.0, cy)
                .line_to(marker_x, cy + 5.0)
                .line_to(marker_x - 5.0, cy)
                .close();
            scene.path(
                &marker,
                if row.on_active_path {
                    accent
                } else {
                    secondary
                },
                None,
            );
        }
        if !row.branch_point || receipt_color.is_some() {
            let color = receipt_color.unwrap_or(if selected || row.on_active_path {
                accent
            } else {
                secondary
            });
            scene.icon(
                row.icon,
                Rect::new(marker_x + icon_offset - 7.0, cy - 7.0, 14.0, 14.0),
                color,
                ICON_STROKE,
            );
        }

        let mut edge = right - 2.0 * u;
        let mut menu_anchor = None;
        if selected && state.range_has_fs_write(row.node_id) && edge - summary_x >= 48.0 {
            edge -= 22.0;
            let more = Rect::new(edge, y, 22.0, row_h);
            scene.icon(
                IconId::More,
                Rect::new(edge + 3.0, cy - 8.0, 16.0, 16.0),
                accent,
                ICON_STROKE,
            );
            tree_hit(
                scene,
                format!("tree:menu:{}", row.node_id),
                more,
                "tree:menu",
                row.node_id.to_string(),
            );
            menu_anchor = Some(more);
            edge -= u;
        }
        if row.is_head {
            let width =
                measurer.measure_weighted("HEAD", xs.size, false, FontWeight::Medium) + 2.0 * u;
            if edge - summary_x >= width + 24.0 {
                edge -= width;
                let tag = Rect::new(
                    edge,
                    cy - (xs.line_height + u) / 2.0,
                    width,
                    xs.line_height + u,
                );
                scene.fill_rect(tag, theme.color(mode, "card-raised"), geom.capsule(tag.h));
                label(
                    scene,
                    edge + u,
                    cy - xs.line_height / 2.0,
                    "HEAD",
                    accent,
                    xs,
                    FontWeight::Medium,
                    width - 2.0 * u,
                );
                edge -= u;
            }
        }
        for (bid, name) in &row.branch_labels {
            let max_w = (edge - summary_x - 40.0).min(72.0);
            let name = fit_label(measurer, name, xs, FontWeight::Medium, max_w);
            if name.is_empty() {
                break;
            }
            let width =
                measurer.measure_weighted(&name, xs.size, false, FontWeight::Medium) + 2.0 * u;
            edge -= width;
            let tag = Rect::new(edge, y, width, row_h);
            label(
                scene,
                edge + u,
                cy - xs.line_height / 2.0,
                name,
                accent,
                xs,
                FontWeight::Medium,
                width - 2.0 * u,
            );
            tree_hit(
                scene,
                format!("tree:checkout:{bid}"),
                tag,
                "tree:checkout",
                bid.clone(),
            );
            edge -= u;
        }
        if !read_only && row.unnamed_tip && edge - summary_x >= 56.0 {
            edge -= 22.0;
            let name = Rect::new(edge, y, 22.0, row_h);
            scene.icon(
                IconId::Fork,
                Rect::new(edge + 3.0, cy - 8.0, 16.0, 16.0),
                accent,
                ICON_STROKE,
            );
            tree_hit(
                scene,
                format!("tree:name_tip:{}", row.node_id),
                name,
                "tree:fork",
                row.node_id.to_string(),
            );
            edge -= u;
        }
        if row.steps > 0 {
            let steps = format!(
                "{} {}",
                row.steps,
                if row.steps == 1 { "step" } else { "steps" }
            );
            let width = measurer.measure_width(&steps, xs.size, false);
            if edge - summary_x >= width + 40.0 {
                edge -= width;
                label(
                    scene,
                    edge,
                    cy - xs.line_height / 2.0,
                    steps,
                    secondary,
                    xs,
                    FontWeight::Regular,
                    width,
                );
                edge -= u;
            }
        }

        let width = edge - summary_x;
        let summary = fit_label(measurer, &row.summary, sm, FontWeight::Regular, width);
        label(
            scene,
            summary_x,
            cy - sm.line_height / 2.0,
            summary,
            if selected || row.on_active_path {
                ink
            } else {
                secondary
            },
            sm,
            FontWeight::Regular,
            width,
        );
        tree_hit(
            scene,
            format!("tree:node:{}", row.node_id),
            Rect::new(left, y, edge - left, row_h),
            "tree:select_node",
            row.node_id.to_string(),
        );

        previous_batch = row.tool_batch;
        y += row_h;
        if let Some(anchor) = menu_anchor.filter(|_| nav.menu_open == Some(row.node_id)) {
            let menu = Rect::new(
                (anchor.x + anchor.w - 240.0).max(left),
                y,
                240.0_f32.min(right - left),
                row_h,
            );
            scene.fill_rect(menu, theme.color(mode, "card-raised"), geom.radius_card);
            scene.stroke_rect(menu, sep, 1.0, geom.radius_card, false);
            let blocked = state.run_blocks_rollback();
            let title = if blocked {
                "Stop the run first"
            } else {
                "Roll back files to before here"
            };
            label(
                scene,
                menu.x + 2.0 * u,
                y + (row_h - sm.line_height) / 2.0,
                title,
                if blocked { secondary } else { ink },
                sm,
                FontWeight::Regular,
                menu.w - 4.0 * u,
            );
            if !blocked {
                tree_hit(
                    scene,
                    format!("tree:menu_item:{}", row.node_id),
                    menu,
                    "rollback:open",
                    row.node_id.to_string(),
                );
            }
            y += row_h + u;
        }
    }
    scene.pop_clip();
    scene.pop_clip();
}

fn tree_hit(scene: &mut SceneBuilder, id: String, rect: Rect, action: &str, payload: String) {
    if rect.w > 0.0 && rect.h > 0.0 {
        scene.push_hit(HitRegion {
            id,
            rect,
            cursor: CursorKind::Pointer,
            action: action.to_owned(),
            payload,
        });
    }
}

fn fit_label(
    measurer: &dyn TextMeasurer,
    text: &str,
    tm: TypeMetrics,
    weight: FontWeight,
    width: f32,
) -> String {
    let measure = |text| measurer.measure_weighted(text, tm.size, tm.mono, weight);
    if measure(text) <= width {
        return text.to_owned();
    }
    let width = width - measure("…");
    if width <= 0.0 {
        return String::new();
    }
    let end = text
        .char_indices()
        .map(|(index, _)| index)
        .skip(1)
        .take_while(|&index| measure(&text[..index]) <= width)
        .last()
        .unwrap_or(0);
    format!("{}…", text[..end].trim_end())
}

fn tool_name<'a>(node: &'a Node, state: &'a ClientState) -> Option<&'a str> {
    state
        .execs
        .get(&node.id)
        .map(|exec| exec.tool_name.as_str())
        .or_else(|| node.meta.as_ref().and_then(|meta| meta["tool"].as_str()))
}

fn summarize_node(node: &Node, state: &ClientState) -> (IconId, String) {
    let (icon, title) = match node.kind {
        NodeKind::User => (IconId::User, node.body.as_str()),
        NodeKind::Assistant => (IconId::Spark, node.body.as_str()),
        NodeKind::Reasoning => (IconId::Spark, "Thinking"),
        NodeKind::ToolCall => (IconId::Terminal, tool_name(node, state).unwrap_or("Tool")),
        NodeKind::ToolResult | NodeKind::SkippedToolResult => {
            let icon = if node.kind == NodeKind::SkippedToolResult {
                IconId::Pause
            } else if node.meta.as_ref().is_some_and(|meta| {
                meta["is_error"] == true
                    || matches!(meta["status"].as_str(), Some("failed" | "denied"))
            }) {
                IconId::Warning
            } else {
                IconId::CheckCircle
            };
            let call = node.call_node_id.and_then(|id| state.nodes.get(&id));
            let name = call
                .and_then(|call| tool_name(call, state))
                .or_else(|| tool_name(node, state))
                .unwrap_or("Tool result");
            (icon, name)
        }
        NodeKind::Compaction | NodeKind::Summary => (IconId::Box, "Compaction"),
        NodeKind::PluginStatePatch => (IconId::Plugins, "State patch"),
        NodeKind::Config => (IconId::Sliders, "Settings"),
        NodeKind::Inject => (IconId::ArrowDown, "Injected context"),
        NodeKind::Override => (IconId::Pencil, "Edit"),
        NodeKind::FileRollback => (IconId::Undo, "File rollback"),
        NodeKind::System => (IconId::Chip, "System"),
    };
    let title = title
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or(title);
    let mut chars = title.chars();
    let mut summary: String = chars.by_ref().take(96).collect();
    if chars.next().is_some() {
        summary.push('…');
    }
    (icon, summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{ClientIntent, ParallelCallBranchStatus, SessionSnapshot};
    use serde_json::json;
    use vf_harness_proto::tree::{Branch, SessionMeta};

    fn make_node(
        id: i64,
        parent_id: Option<i64>,
        kind: NodeKind,
        call_node_id: Option<i64>,
        body: &str,
    ) -> Node {
        Node {
            id,
            session_uid: "s1".to_owned(),
            parent_id,
            gen_id: Some(1),
            kind,
            call_node_id,
            call_id: None,
            body: body.to_owned(),
            meta: Some(json!({"tool_name": "read", "is_error": false})),
            blobs: Vec::new(),
            created_ms: id * 100,
        }
    }

    #[test]
    fn turn_rows_preserve_receipt_nodes() {
        use NodeKind::*;

        let mut state = ClientState::new(false);
        state.session = Some(SessionMeta {
            uid: "s1".to_owned(),
            workspace_root: "/repo".to_owned(),
            title: "Review".to_owned(),
            active_branch: "main".to_owned(),
            created_ms: 0,
            archived: false,
        });
        for (branch, head) in [("main", 12), ("alternate", 15)] {
            state.branches.insert(
                branch.to_owned(),
                Branch {
                    session_uid: "s1".to_owned(),
                    id: branch.to_owned(),
                    name: branch.to_owned(),
                    head_node_id: Some(head),
                    rev: 1,
                    updated_ms: 1,
                },
            );
        }
        for (id, parent, kind, call, generation, body) in [
            (1, None, User, None, None, "Review files"),
            (2, Some(1), ToolCall, None, Some(41), "{}"),
            (3, Some(2), ToolCall, None, Some(41), "{}"),
            (4, Some(3), ToolResult, Some(2), None, "first receipt"),
            (
                5,
                Some(4),
                SkippedToolResult,
                Some(3),
                None,
                "second receipt",
            ),
            (6, Some(5), Assistant, None, Some(42), "First report"),
            (7, Some(6), User, None, None, "Verify the report"),
            (8, Some(7), ToolCall, None, Some(44), "{}"),
            (9, Some(8), ToolResult, Some(8), None, "later receipt"),
            (10, Some(9), User, None, None, "Check dates too"),
            (11, Some(10), Assistant, None, Some(45), "Report verified"),
            (12, Some(11), Compaction, None, None, ""),
            (13, Some(6), User, None, None, "Compare alternatives"),
            (
                14,
                Some(13),
                Assistant,
                None,
                Some(46),
                "Alternative report",
            ),
            (15, Some(14), Config, None, None, ""),
        ] {
            let mut node = make_node(id, parent, kind, call, body);
            node.gen_id = generation;
            if id == 9 {
                node.meta = Some(json!({"tool": "read", "status": "failed", "is_error": true}));
            } else if id == 10 {
                node.meta = Some(json!({"steered": true}));
            }
            state.nodes.insert(id, node);
        }

        let turns = build_tree_rows(&state, TreeFilter::Turns);
        assert_eq!(
            turns
                .iter()
                .map(|row| (row.node_id, row.depth, row.steps))
                .collect::<Vec<_>>(),
            [(6, 0, 2), (15, 1, 0), (12, 0, 1)],
            "steps count tool calls and runs of reasoning, not replies",
        );
        assert_eq!(turns[0].summary, "Review files");
        assert_eq!(turns[0].node_ids, [1, 2, 3, 4, 5, 6]);
        assert_eq!(turns[2].node_ids, [7, 8, 9, 10, 11, 12]);
        assert!(turns[0].branch_point && turns[2].is_head);

        let forks = build_tree_rows(&state, TreeFilter::Forks);
        assert_eq!(
            forks.iter().map(|row| row.node_id).collect::<Vec<_>>(),
            [6, 15, 12]
        );
        assert_eq!(forks[1].from_fork, Some(6));
        assert_eq!(
            forks[1].branch_labels,
            [("alternate".to_owned(), "alternate".to_owned())]
        );

        let all = build_tree_rows(&state, TreeFilter::All);
        assert_eq!(all.len(), state.nodes.len());
        let receipts: Vec<_> = all
            .iter()
            .filter(|row| {
                matches!(
                    state.nodes[&row.node_id].kind,
                    ToolResult | SkippedToolResult
                )
            })
            .map(|row| (row.node_id, row.tool_batch, row.icon))
            .collect();
        assert_eq!(
            receipts,
            [
                (4, Some(41), IconId::CheckCircle),
                (5, Some(41), IconId::Pause),
                (9, Some(44), IconId::Warning),
            ]
        );
        assert!(
            all.iter()
                .filter(|row| row.on_active_path)
                .all(|row| row.depth == 0)
        );

        // A receipt at a fork keeps its status icon beside the fork marker.
        state.nodes.insert(
            16,
            make_node(16, Some(9), Assistant, None, "Alternate report"),
        );
        let theme = ThemeTokenStore::from_embedded();
        let theme_mode = ThemeMode::Dark;
        let context = vf_gpui::text::CachedTextMeasurer::new();
        let mut scene = SceneBuilder::new(320.0, 600.0, 2.0);
        render_tree_nav(
            &state,
            &TreeNavState {
                filter: TreeFilter::All,
                ..TreeNavState::default()
            },
            Rect::new(0.0, 0.0, 320.0, 600.0),
            &theme,
            theme_mode,
            &context,
            &mut scene,
        );
        let frame = scene.finish();
        for (icon, tone) in [
            (IconId::CheckCircle, "ok"),
            (IconId::Warning, "err"),
            (IconId::Pause, "ink-2"),
        ] {
            assert!(frame.commands.iter().any(|cmd| matches!(
                cmd, vf_gpui::scene::DrawCommand::Icon { id, color, .. }
                    if *id == icon && *color == theme.color(theme_mode, tone).to_css()
            )));
        }

        state.nodes.retain(|&id, _| id <= 12);
        state.branches.remove("alternate");
        assert!(
            build_tree_rows(&state, TreeFilter::All)
                .iter()
                .all(|row| row.depth == 0)
        );
    }

    #[test]
    fn builds_diverging_tree_and_adopts_mid_batch_parallel_receipt() {
        let mut st = ClientState::new(false);
        st.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s1".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Parallel fork".to_owned(),
                active_branch: "fork".to_owned(),
                created_ms: 1,
                archived: false,
            },
            branches: vec![
                Branch {
                    session_uid: "s1".to_owned(),
                    id: "main".to_owned(),
                    name: "main".to_owned(),
                    head_node_id: Some(4),
                    rev: 1,
                    updated_ms: 1,
                },
                Branch {
                    session_uid: "s1".to_owned(),
                    id: "fork".to_owned(),
                    name: "fork".to_owned(),
                    head_node_id: Some(3),
                    rev: 1,
                    updated_ms: 1,
                },
            ],
            nodes: vec![
                make_node(1, None, NodeKind::User, None, "check files"),
                make_node(2, Some(1), NodeKind::ToolCall, None, "a.rs"),
                make_node(3, Some(2), NodeKind::ToolCall, None, "b.rs"),
                make_node(4, Some(3), NodeKind::ToolResult, Some(3), "b done"),
            ],
            execs: Vec::new(),
            last_seq: 4,
            view_revision: 1,
            plugins: Vec::new(),
            models: Vec::new(),
        });

        let rows = build_tree_rows(&st, TreeFilter::All);
        assert_eq!(rows.len(), 4);
        assert!(rows.iter().any(|r| r.node_id == 3 && r.is_head));

        assert!(matches!(
            st.parallel_call_status(3),
            ParallelCallBranchStatus::ResultReadyOnOther { ref branch_name, .. } if branch_name == "main"
        ));
        let adopt = st.adopt_receipt(3, "main");
        assert!(matches!(adopt, Some(ClientIntent::AdoptReceipt { .. })));
    }
}
