use std::collections::{BTreeMap, BTreeSet};

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder};
use vf_gpui::text::{TextMeasurer, TypeStep, truncate_middle, type_metrics};
use vf_gpui::theme::{ThemeMode, ThemeTokenStore};
use vf_harness_proto::tree::{Node, NodeKind};

use crate::state::ClientState;

/// Single row rendered in the `/tree` causal navigation panel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeRowModel {
    pub node_id: i64,
    pub depth: usize,
    pub glyph: &'static str,
    pub on_active_path: bool,
    pub is_shared_ancestor: bool,
    pub is_head: bool,
    pub branch_labels: Vec<(String, String)>,
    pub unnamed_tip: bool,
    pub summary: String,
}

/// Interactive selection state for `/tree` keyboard and two-step move-head confirmation.
#[derive(Clone, Debug, Default)]
pub struct TreeNavState {
    pub selected_node_id: Option<i64>,
    pub pending_move_head_node_id: Option<i64>,
    pub collapsed_turns: BTreeSet<i64>,
    pub menu_open: Option<i64>,
}

/// Derives visual tree rows from immutable nodes and branch pointers.
pub fn build_tree_rows(state: &ClientState) -> Vec<TreeRowModel> {
    if state.nodes.is_empty() {
        return Vec::new();
    }

    let active_ids: BTreeSet<i64> = state.active_branch_path().iter().map(|n| n.id).collect();
    let active_bid = state.active_branch_id().unwrap_or("");
    let active_head_id = state.active_branch().and_then(|b| b.head_node_id);

    let mut children_map: BTreeMap<Option<i64>, Vec<i64>> = BTreeMap::new();
    for node in state.nodes.values() {
        children_map
            .entry(node.parent_id)
            .or_default()
            .push(node.id);
    }

    let mut head_branches: BTreeMap<i64, Vec<(String, String)>> = BTreeMap::new();
    let mut branch_paths: BTreeMap<String, BTreeSet<i64>> = BTreeMap::new();
    for (bid, b) in &state.branches {
        if let Some(hid) = b.head_node_id {
            head_branches
                .entry(hid)
                .or_default()
                .push((bid.clone(), b.name.clone()));
        }
        let ids: BTreeSet<i64> = state.branch_path(bid).iter().map(|n| n.id).collect();
        branch_paths.insert(bid.clone(), ids);
    }

    let mut rows = Vec::new();
    let mut stack: Vec<(i64, usize)> = children_map
        .get(&None)
        .into_iter()
        .flatten()
        .rev()
        .map(|&id| (id, 0))
        .collect();
    let mut visited = BTreeSet::new();

    while let Some((nid, depth)) = stack.pop() {
        if !visited.insert(nid) {
            continue;
        }
        let Some(node) = state.nodes.get(&nid) else {
            continue;
        };
        let kids = children_map.get(&Some(nid)).map_or(&[][..], Vec::as_slice);
        let on_active = active_ids.contains(&nid);
        let on_other = branch_paths
            .iter()
            .any(|(bid, set)| bid != active_bid && set.contains(&nid));
        let is_shared_ancestor = on_active && on_other && kids.len() > 1;
        let is_head = active_head_id == Some(nid);
        let labels = head_branches.get(&nid).cloned().unwrap_or_default();
        let unnamed_tip = kids.is_empty() && labels.is_empty();
        let glyph = if is_shared_ancestor {
            "<>"
        } else if on_active {
            "*"
        } else {
            "o"
        };

        rows.push(TreeRowModel {
            node_id: nid,
            depth,
            glyph,
            on_active_path: on_active,
            is_shared_ancestor,
            is_head,
            branch_labels: labels,
            unnamed_tip,
            summary: summarize_node(node, state),
        });

        for (k_idx, &kid) in kids.iter().rev().enumerate() {
            let next_depth = if kids.len() > 1 && k_idx + 1 < kids.len() {
                depth + 1
            } else {
                depth
            };
            stack.push((kid, next_depth));
        }
    }

    rows
}

/// Renders the `/tree` navigation panel (`Host(TreeNav)`) inside `bounds`.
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

    scene.fill_rect(bounds, theme.color(mode, "sidebar"), 0.0);
    scene.line(
        bounds.x,
        bounds.y,
        bounds.x,
        bounds.y + bounds.h,
        theme.color(mode, "sidebar-border"),
        1.0,
    );

    let header = Rect::new(bounds.x, bounds.y, bounds.w, 32.0);
    scene.line(
        header.x,
        header.y + 31.0,
        header.x + header.w,
        header.y + 31.0,
        theme.color(mode, "sidebar-border"),
        1.0,
    );
    scene.text(
        header.x + 3.0 * u,
        header.y + 7.0,
        "Tree",
        theme.color(mode, "sidebar-foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Semibold,
        false,
        Some(100.0),
    );

    let fork_rect = Rect::new(header.x + header.w - 60.0, header.y + 5.0, 48.0, 22.0);
    scene.stroke_rect(
        fork_rect,
        theme.color(mode, "sidebar-border"),
        1.0,
        geom.radius_sm(),
        false,
    );
    scene.text(
        fork_rect.x + 10.0,
        fork_rect.y + 3.0,
        "Fork",
        theme.color(mode, "sidebar-foreground"),
        xs.size,
        xs.line_height,
        false,
        FontWeight::Medium,
        false,
        None,
    );
    if let Some(target) = nav
        .selected_node_id
        .or_else(|| state.active_branch().and_then(|b| b.head_node_id))
    {
        scene.push_hit(HitRegion {
            id: "tree:fork_btn".to_owned(),
            rect: fork_rect,
            cursor: CursorKind::Pointer,
            action: "tree:fork".to_owned(),
            payload: target.to_string(),
        });
    }

    let sub_h = 26.0;
    let active_branch_name = state.active_branch().map_or("main", |b| b.name.as_str());
    scene.text(
        bounds.x + 3.0 * u,
        bounds.y + 36.0,
        format!("Branch  {active_branch_name}  (0 reruns)"),
        theme.color(mode, "muted-foreground"),
        xs.size,
        xs.line_height,
        false,
        FontWeight::Medium,
        false,
        Some((bounds.w - 6.0 * u).max(0.0)),
    );

    let mut y = bounds.y + 32.0 + sub_h;
    if let Some(pending_id) = nav.pending_move_head_node_id {
        let banner = Rect::new(bounds.x + 2.0 * u, y, (bounds.w - 4.0 * u).max(40.0), 22.0);
        scene.fill_rect(banner, theme.color(mode, "accent"), geom.radius_sm());
        scene.text(
            banner.x + 2.0 * u,
            banner.y + 3.0,
            format!("Confirm move head to #{pending_id}: click/Enter or Esc"),
            theme.color(mode, "accent-foreground"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((banner.w - 4.0 * u).max(0.0)),
        );
        y += 26.0;
    }

    let rows = build_tree_rows(state);
    if rows.is_empty() {
        scene.text(
            bounds.x + 3.0 * u,
            y + 8.0,
            "No tree nodes yet.",
            theme.color(mode, "muted-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some((bounds.w - 6.0 * u).max(0.0)),
        );
        return;
    }

    let list_clip = Rect::new(bounds.x, y, bounds.w, (bounds.y + bounds.h - y).max(0.0));
    scene.push_clip(list_clip);

    for row in &rows {
        if y >= bounds.y + bounds.h {
            break;
        }
        let rrect = Rect::new(bounds.x + u, y, (bounds.w - 2.0 * u).max(0.0), 24.0);
        let selected = nav.selected_node_id == Some(row.node_id);
        if selected {
            scene.fill_rect(rrect, theme.color(mode, "sidebar-accent"), geom.radius_sm());
        }
        let indent = (row.depth.min(4) as f32) * 12.0;
        let gx = rrect.x + 2.0 * u + indent;
        let glyph_col = if row.is_shared_ancestor {
            theme.color(mode, "tree-branch-ancestor")
        } else if row.on_active_path {
            theme.color(mode, "tree-branch-active")
        } else {
            theme.color(mode, "muted-foreground")
        };
        scene.text(
            gx,
            rrect.y + 3.0,
            row.glyph,
            glyph_col,
            sm.size,
            sm.line_height,
            true,
            FontWeight::Semibold,
            false,
            Some(20.0),
        );

        let text_col = if selected {
            theme.color(mode, "sidebar-accent-foreground")
        } else if row.on_active_path {
            theme.color(mode, "sidebar-foreground")
        } else {
            theme.color(mode, "muted-foreground")
        };

        let mut right_edge = rrect.x + rrect.w - u;
        let mut menu_anchor = None;
        if selected && state.range_has_fs_write(row.node_id) {
            right_edge -= 20.0;
            let more = Rect::new(right_edge, rrect.y + 2.0, 20.0, 20.0);
            scene.text(
                more.x + 3.0,
                more.y + 1.0,
                "...",
                text_col,
                sm.size,
                sm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(16.0),
            );
            scene.push_hit(HitRegion {
                id: format!("tree:menu:{}", row.node_id),
                rect: more,
                cursor: CursorKind::Pointer,
                action: "tree:menu".to_owned(),
                payload: row.node_id.to_string(),
            });
            menu_anchor = Some(more);
            right_edge -= u;
        }
        if row.is_head {
            let pill_w = 42.0;
            right_edge -= pill_w;
            let pill = Rect::new(right_edge, rrect.y + 3.0, pill_w, 18.0);
            scene.stroke_rect(pill, theme.color(mode, "primary"), 1.0, 9.0, false);
            scene.text(
                pill.x + 6.0,
                pill.y + 1.0,
                "HEAD",
                theme.color(mode, "primary"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                None,
            );
            right_edge -= u;
        }

        if let Some((bid, bname)) = row.branch_labels.first() {
            let bw = (measurer.measure_width(bname, xs.size, false) + 10.0).min(88.0);
            right_edge -= bw;
            let brect = Rect::new(right_edge, rrect.y + 3.0, bw, 18.0);
            scene.text(
                brect.x + 2.0,
                brect.y + 1.0,
                bname,
                theme.color(mode, "tree-branch-active"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(bw),
            );
            scene.push_hit(HitRegion {
                id: format!("tree:checkout:{bid}"),
                rect: brect,
                cursor: CursorKind::Pointer,
                action: "tree:checkout".to_owned(),
                payload: bid.clone(),
            });
            right_edge -= u;
        } else if row.unnamed_tip {
            let tag_w = 54.0;
            right_edge -= tag_w;
            let name_rect = Rect::new(right_edge, rrect.y + 3.0, tag_w, 18.0);
            scene.text(
                name_rect.x + 2.0,
                name_rect.y + 1.0,
                "[Name]",
                theme.color(mode, "primary"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                None,
            );
            scene.push_hit(HitRegion {
                id: format!("tree:name_tip:{}", row.node_id),
                rect: name_rect,
                cursor: CursorKind::Pointer,
                action: "tree:fork".to_owned(),
                payload: row.node_id.to_string(),
            });
            right_edge -= u;
        }

        let summary_x = gx + 18.0;
        let summary_w = (right_edge - summary_x).max(40.0);
        scene.text(
            summary_x,
            rrect.y + 3.0,
            truncate_middle(&row.summary, 28),
            text_col,
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(summary_w),
        );

        scene.push_hit(HitRegion {
            id: format!("tree:node:{}", row.node_id),
            rect: Rect::new(rrect.x, rrect.y, (right_edge - rrect.x).max(40.0), rrect.h),
            cursor: CursorKind::Pointer,
            action: "tree:select_node".to_owned(),
            payload: row.node_id.to_string(),
        });

        y += 24.0;
        if let Some(anchor) = menu_anchor
            && nav.menu_open == Some(row.node_id)
        {
            let menu = Rect::new(
                (anchor.x + anchor.w - 240.0).max(bounds.x + u),
                y,
                240.0_f32.min(bounds.w - 2.0 * u),
                28.0,
            );
            scene.fill_rect(menu, theme.color(mode, "popover"), geom.radius_sm());
            scene.stroke_rect(
                menu,
                theme.color(mode, "border"),
                1.0,
                geom.radius_sm(),
                false,
            );
            let blocked = state.run_blocks_rollback();
            scene.text(
                menu.x + 3.0 * u,
                menu.y + 5.0,
                if blocked {
                    "Stop the run first. A running tool can write the same files."
                } else {
                    "Roll back files to before here"
                },
                theme.color(
                    mode,
                    if blocked {
                        "muted-foreground"
                    } else {
                        "popover-foreground"
                    },
                ),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(menu.w - 6.0 * u),
            );
            scene.push_hit(HitRegion {
                id: format!("tree:menu_item:{}", row.node_id),
                rect: menu,
                cursor: CursorKind::Pointer,
                action: if blocked {
                    "tree:menu_noop"
                } else {
                    "rollback:open"
                }
                .to_owned(),
                payload: row.node_id.to_string(),
            });
            y += 30.0;
        }
    }

    scene.pop_clip();
}

fn summarize_node(node: &Node, state: &ClientState) -> String {
    match node.kind {
        NodeKind::User => format!("You  {}", node.body),
        NodeKind::Assistant => node.body.clone(),
        NodeKind::Reasoning => "Thinking".to_owned(),
        NodeKind::ToolCall => {
            let name = state
                .execs
                .get(&node.id)
                .map_or("tool", |e| e.tool_name.as_str());
            format!("{name}  {}", node.body)
        }
        NodeKind::ToolResult => "tool result".to_owned(),
        NodeKind::SkippedToolResult => "skipped".to_owned(),
        NodeKind::Compaction | NodeKind::Summary => "compaction".to_owned(),
        NodeKind::PluginStatePatch => "state patch".to_owned(),
        NodeKind::Config => "config".to_owned(),
        NodeKind::Inject => "inject".to_owned(),
        NodeKind::Override => "override".to_owned(),
        NodeKind::FileRollback => "file rollback".to_owned(),
        NodeKind::System => "system".to_owned(),
    }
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

        let rows = build_tree_rows(&st);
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
