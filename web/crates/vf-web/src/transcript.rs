use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};
use vf_gpui::boundary::SlotDiagnostic;
use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder};
use vf_gpui::text::{TextMeasurer, TypeStep, truncate_middle, type_metrics};
use vf_gpui::theme::{Color, ThemeMode, ThemeTokenStore};
use vf_gpui::virtual_list::{VirtualItemMetrics, VirtualListState};
use vf_harness_proto::events::RunPhase;
use vf_harness_proto::ext::{SandboxMode, SandboxPolicy};
use vf_harness_proto::tree::{ExecStatus, Node, NodeKind};

use crate::rollback::{measure_record_card, record_rows, render_record_card};
use crate::state::{
    ClientState, ConnectionStatus, ExecOverlay, ParallelCallBranchStatus, SandboxDecisionState,
    SandboxFailureKind, SandboxUiDetails, abbreviate_home, grant_allows_elevation, is_unknown_skip,
};
use crate::ui::format_clock;
use crate::view_renderer::{
    ViewButtonAction, ViewRenderEnv, measure_view_spec, merge_local_defaults, render_view_spec,
};
use vf_harness_proto::tree::ExecClass;

/// Sub-focus target inside a focused tool card for `Tab` navigation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CardFocusItem {
    Raw,
    CopyFrozenArgs,
    AllowOnce,
    Deny,
}

#[derive(Clone, Debug)]
enum TimelineItem {
    User {
        node: Node,
        fork_info: Option<(usize, usize, Vec<i64>)>,
    },
    Reasoning {
        id: String,
        body: String,
        streaming: bool,
        open: bool,
    },
    Assistant {
        id: String,
        body: String,
        streaming: bool,
        interrupted: bool,
        edited_original: Option<(i64, String)>,
    },
    ToolGroup {
        id: String,
        calls: Vec<ToolEntry>,
        parallel: bool,
    },
    Divider {
        id: String,
        label: String,
    },
    RunFooter {
        elapsed_s: u32,
        tool_count: usize,
        stopped: bool,
    },
    Rollback {
        node_id: i64,
    },
    Shared {
        id: String,
        count: usize,
    },
}

#[derive(Clone, Debug)]
struct ToolEntry {
    call_node: Node,
    overlay: Option<ExecOverlay>,
    skipped: bool,
    late_receipt_branch: Option<String>,
    parallel_status: ParallelCallBranchStatus,
    raw_on: bool,
    local_state: Value,
    rolled_back_record: Option<i64>,
    inspector: bool,
}

/// Renders the virtualized `Host(Transcript)` panel inside `bounds` and returns real row metrics.
#[allow(clippy::too_many_arguments)]
pub fn render_transcript(
    state: &mut ClientState,
    vlist: &mut VirtualListState,
    focused_node_id: Option<i64>,
    card_focus_item: Option<CardFocusItem>,
    bounds: Rect,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    approval_open: bool,
    popover_inert: bool,
    action_sink: &mut Vec<ViewButtonAction>,
    scene: &mut SceneBuilder,
) -> (Vec<VirtualItemMetrics>, f32) {
    let geom = theme.geometry().clone();
    let u = geom.space_unit;
    let col_w = (bounds.w - 8.0 * u).clamp(240.0, 860.0);
    let col_x = bounds.x + ((bounds.w - col_w) * 0.5).max(0.0);

    match &state.connection {
        ConnectionStatus::LoadingHistory => {
            render_loading_skeleton(col_x, bounds.y + 4.0 * u, col_w, theme, mode, scene);
            return (Vec::new(), bounds.h);
        }
        ConnectionStatus::LoadError { message } => {
            render_load_error(
                col_x,
                bounds.y + 6.0 * u,
                col_w,
                message,
                theme,
                mode,
                scene,
            );
            return (Vec::new(), bounds.h);
        }
        _ => {}
    }

    let mut top_offset = 0.0_f32;
    if matches!(state.connection, ConnectionStatus::Reconnecting { .. }) {
        let strip = Rect::new(bounds.x, bounds.y, bounds.w, 28.0);
        scene.fill_rect(strip, theme.color(mode, "card"), 0.0);
        scene.line(
            strip.x,
            strip.y + 27.0,
            strip.x + strip.w,
            strip.y + 27.0,
            theme.color(mode, "status-warning"),
            1.0,
        );
        let sm = type_metrics(geom.text_base, TypeStep::Sm);
        scene.text(
            strip.x + 4.0 * u,
            strip.y + 5.0,
            "Reconnecting. Events resume from where they stopped.",
            theme.color(mode, "status-warning"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((strip.w - 8.0 * u).max(0.0)),
        );
        top_offset = 28.0;
    }

    let list_bounds = Rect::new(
        bounds.x,
        bounds.y + top_offset,
        bounds.w,
        (bounds.h - top_offset).max(0.0),
    );
    let items = build_timeline_items(state);

    if items.is_empty() {
        render_empty_session(col_x, list_bounds.y + 48.0, col_w, theme, mode, scene);
        return (Vec::new(), list_bounds.h);
    }

    let mut metrics = Vec::with_capacity(items.len());
    let mut item_heights = Vec::with_capacity(items.len());
    for item in &items {
        let h = measure_timeline_item(state, item, col_w, list_bounds.h, theme, measurer);
        metrics.push(VirtualItemMetrics {
            id: timeline_item_id(item),
            height: h + 2.0 * u,
        });
        item_heights.push(h);
    }

    let win = vlist.visible_window(&metrics, list_bounds.h, 80.0);
    scene.push_clip(list_bounds);

    for idx in win.start_idx..win.end_idx {
        let Some(item) = items.get(idx) else {
            continue;
        };
        let Some(&top_abs) = win.item_tops.get(idx) else {
            continue;
        };
        let h = item_heights.get(idx).copied().unwrap_or(40.0);
        let y = list_bounds.y + (top_abs - win.scroll_y);
        let item_rect = Rect::new(col_x, y, col_w, h);
        render_timeline_item(
            state,
            item,
            focused_node_id,
            card_focus_item,
            item_rect,
            list_bounds.h,
            theme,
            mode,
            measurer,
            approval_open,
            popover_inert,
            action_sink,
            scene,
        );
    }

    scene.pop_clip();

    if win.show_jump_to_latest {
        let pill_w = 144.0;
        let pill = Rect::new(
            col_x + (col_w - pill_w) * 0.5,
            list_bounds.y + list_bounds.h - 36.0,
            pill_w,
            26.0,
        );
        scene.fill_rect(pill, theme.color(mode, "secondary"), 13.0);
        scene.stroke_rect(pill, theme.color(mode, "border"), 1.0, 13.0, false);
        let sm = type_metrics(geom.text_base, TypeStep::Sm);
        scene.text(
            pill.x + 14.0,
            pill.y + 4.0,
            "Jump to latest  v",
            theme.color(mode, "secondary-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(pill_w - 20.0),
        );
        scene.push_hit(HitRegion {
            id: "transcript:jump_latest".to_owned(),
            rect: pill,
            cursor: CursorKind::Pointer,
            action: "transcript:jump_latest".to_owned(),
            payload: String::new(),
        });
    }

    (metrics, list_bounds.h)
}

fn timeline_item_id(item: &TimelineItem) -> String {
    match item {
        TimelineItem::User { node, .. } => format!("u-{}", node.id),
        TimelineItem::Reasoning { id, .. }
        | TimelineItem::Assistant { id, .. }
        | TimelineItem::ToolGroup { id, .. }
        | TimelineItem::Divider { id, .. }
        | TimelineItem::Shared { id, .. } => id.clone(),
        TimelineItem::RunFooter { .. } => "run-footer".to_owned(),
        TimelineItem::Rollback { node_id } => format!("rb-{node_id}"),
    }
}

fn build_timeline_items(state: &ClientState) -> Vec<TimelineItem> {
    let path = state.active_branch_path();
    let mut out = Vec::new();
    let mut seen_results = BTreeMap::<i64, &Node>::new();
    for node in &path {
        if matches!(
            node.kind,
            NodeKind::ToolResult | NodeKind::SkippedToolResult
        ) && let Some(call_id) = node.call_node_id
        {
            seen_results.insert(call_id, *node);
        }
    }

    let rolled_back = state.rolled_back_steps();
    let mut consumed_calls = BTreeSet::<i64>::new();
    let mut idx = 0_usize;
    if let Some((last_shared, count)) = state.compare_shared
        && let Some(pos) = path.iter().position(|n| n.id == last_shared)
    {
        out.push(TimelineItem::Shared {
            id: format!("shared-{last_shared}"),
            count,
        });
        idx = pos + 1;
    }
    while idx < path.len() {
        let Some(&node) = path.get(idx) else {
            break;
        };
        match node.kind {
            NodeKind::System => {}
            NodeKind::User => {
                let fork_info = state.inline_fork_info(node.id);
                out.push(TimelineItem::User {
                    node: node.clone(),
                    fork_info,
                });
            }
            NodeKind::Reasoning => {
                let open = state
                    .reasoning_expand_overrides
                    .get(&node.id)
                    .copied()
                    .unwrap_or(false);
                out.push(TimelineItem::Reasoning {
                    id: format!("reason-{}", node.id),
                    body: node.body.clone(),
                    streaming: false,
                    open,
                });
            }
            NodeKind::Assistant => {
                let interrupted = node
                    .meta
                    .as_ref()
                    .and_then(|m| m.get("interrupted"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let orig = node
                    .meta
                    .as_ref()
                    .and_then(|m| m.get("original_body"))
                    .and_then(Value::as_str)
                    .map(|s| (node.id, s.to_owned()));
                out.push(TimelineItem::Assistant {
                    id: format!("asst-{}", node.id),
                    body: node.body.clone(),
                    streaming: false,
                    interrupted,
                    edited_original: orig,
                });
            }
            NodeKind::ToolCall => {
                if consumed_calls.contains(&node.id) {
                    idx += 1;
                    continue;
                }
                let gen_id = node.gen_id;
                let mut entries = Vec::new();
                for &cand in path.iter().skip(idx) {
                    if cand.kind == NodeKind::ToolCall
                        && gen_id.is_some()
                        && cand.gen_id == gen_id
                        && !consumed_calls.contains(&cand.id)
                    {
                        consumed_calls.insert(cand.id);
                        entries.push(build_tool_entry(state, cand, &seen_results, &rolled_back));
                    } else if cand.kind == NodeKind::User || cand.kind == NodeKind::Assistant {
                        break;
                    }
                }
                if entries.is_empty() {
                    consumed_calls.insert(node.id);
                    entries.push(build_tool_entry(state, node, &seen_results, &rolled_back));
                }
                let parallel = entries.len() > 1;
                out.push(TimelineItem::ToolGroup {
                    id: format!("tg-{}", node.id),
                    calls: entries,
                    parallel,
                });
            }
            NodeKind::ToolResult | NodeKind::SkippedToolResult => {}
            NodeKind::Compaction | NodeKind::Summary => {
                out.push(TimelineItem::Divider {
                    id: format!("div-{}", node.id),
                    label: if node.body.is_empty() {
                        "Compacted earlier nodes".to_owned()
                    } else {
                        format!("Compacted: {}", truncate_middle(&node.body, 56))
                    },
                });
            }
            NodeKind::PluginStatePatch => {
                let label = node
                    .meta
                    .as_ref()
                    .and_then(|m| m.get("summary").and_then(Value::as_str))
                    .unwrap_or("Context updated")
                    .to_owned();
                out.push(TimelineItem::Divider {
                    id: format!("patch-{}", node.id),
                    label,
                });
            }
            NodeKind::Config => {
                let label = if node.body.is_empty() {
                    "Context config updated".to_owned()
                } else {
                    format!("Config: {}", truncate_middle(&node.body, 56))
                };
                out.push(TimelineItem::Divider {
                    id: format!("cfg-{}", node.id),
                    label,
                });
            }
            NodeKind::Inject => {
                let label = if node.body.is_empty() {
                    "Context injected".to_owned()
                } else {
                    format!("Injected: {}", truncate_middle(&node.body, 56))
                };
                out.push(TimelineItem::Divider {
                    id: format!("inj-{}", node.id),
                    label,
                });
            }
            NodeKind::FileRollback => {
                out.push(TimelineItem::Rollback { node_id: node.id });
            }
            NodeKind::Override => {
                let label = if node.body.is_empty() {
                    "Override applied".to_owned()
                } else {
                    format!("Override: {}", truncate_middle(&node.body, 56))
                };
                out.push(TimelineItem::Divider {
                    id: format!("ovr-{}", node.id),
                    label,
                });
            }
        }
        idx += 1;
    }

    if let Some(bid) = state.active_branch_id()
        && let Some(run) = state.active_runs.get(bid)
    {
        if !run.streaming_reasoning.is_empty() {
            out.push(TimelineItem::Reasoning {
                id: format!("stream-reason-{}", run.run_id),
                body: run.streaming_reasoning.clone(),
                streaming: run.phase == RunPhase::Running,
                open: !run.reasoning_collapsed,
            });
        }
        if !run.streaming_text.is_empty() {
            out.push(TimelineItem::Assistant {
                id: format!("stream-text-{}", run.run_id),
                body: run.streaming_text.clone(),
                streaming: run.phase == RunPhase::Running,
                interrupted: run.phase == RunPhase::Interrupted,
                edited_original: None,
            });
        }
        if matches!(
            run.phase,
            RunPhase::Running | RunPhase::Aborted | RunPhase::Interrupted
        ) {
            out.push(TimelineItem::RunFooter {
                elapsed_s: run.elapsed_s,
                tool_count: run.active_tool_count,
                stopped: run.phase != RunPhase::Running,
            });
        }
    }

    out
}

fn build_tool_entry(
    state: &ClientState,
    call_node: &Node,
    seen_results: &BTreeMap<i64, &Node>,
    rolled_back: &BTreeMap<i64, i64>,
) -> ToolEntry {
    let mut overlay = state.execs.get(&call_node.id).cloned();
    let res_node = seen_results.get(&call_node.id).copied();
    let read_only_unknown =
        state.is_archived_unknown(call_node.id) || res_node.is_some_and(is_unknown_skip);
    if read_only_unknown && let Some(overlay) = &mut overlay {
        overlay.record.status = ExecStatus::Unknown;
        overlay.needs_approval = false;
        overlay.pending_approval = None;
    }
    let skipped =
        !read_only_unknown && res_node.is_some_and(|n| n.kind == NodeKind::SkippedToolResult);
    let late_receipt_branch = if skipped {
        state.late_receipt_branch(call_node.id)
    } else {
        None
    };
    let parallel_status = if read_only_unknown {
        ParallelCallBranchStatus::SettledOnActive
    } else {
        state.parallel_call_status(call_node.id)
    };
    let raw_on = state.raw_toggles.contains(&call_node.id);
    let instance_key = format!("tool-{}", call_node.id);
    let mut local_state = state
        .local_states
        .get(&instance_key)
        .cloned()
        .unwrap_or_else(|| json!({}));

    if let Some(ov) = &overlay
        && ov.tool_name == "bash"
        && local_state.get("stream").is_none()
    {
        let has_stderr = ov
            .ui_details
            .get("has_stderr")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let ok = ov
            .ui_details
            .get("ok")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        if has_stderr
            && !ok
            && let Value::Object(map) = &mut local_state
        {
            map.insert("stream".to_owned(), json!("stderr"));
        }
    }

    ToolEntry {
        call_node: call_node.clone(),
        overlay,
        skipped,
        late_receipt_branch,
        parallel_status,
        raw_on,
        local_state,
        rolled_back_record: rolled_back.get(&call_node.id).copied(),
        inspector: false,
    }
}

fn measure_timeline_item(
    state: &ClientState,
    item: &TimelineItem,
    width: f32,
    slot_height: f32,
    theme: &ThemeTokenStore,
    measurer: &dyn TextMeasurer,
) -> f32 {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let base = type_metrics(geom.text_base, TypeStep::Base);
    let sm = type_metrics(geom.text_base, TypeStep::Sm);

    match item {
        TimelineItem::User { node, .. } => {
            let lines =
                measurer.wrap_lines(&node.body, (width - 4.0 * u).max(80.0), base.size, false);
            24.0 + (lines.len().max(1) as f32) * base.line_height + 2.0 * u
        }
        TimelineItem::Reasoning { body, open, .. } => {
            if *open {
                let lines = measurer.wrap_lines(body, (width - 6.0 * u).max(80.0), sm.size, false);
                26.0 + (lines.len().clamp(1, 6) as f32) * sm.line_height + u
            } else {
                26.0
            }
        }
        TimelineItem::Assistant { body, .. } => {
            let lines = measurer.wrap_lines(body, width, base.size, false);
            (lines.len().max(1) as f32) * base.line_height + 2.0 * u
        }
        TimelineItem::ToolGroup {
            calls, parallel, ..
        } => {
            let header_h = if *parallel { 28.0 } else { 0.0 };
            let mut total = header_h;
            for entry in calls {
                total +=
                    measure_tool_entry(state, entry, width - 2.0 * u, slot_height, theme, measurer)
                        + u;
            }
            total + u
        }
        TimelineItem::Divider { .. } | TimelineItem::Shared { .. } => 24.0,
        TimelineItem::RunFooter { .. } => 28.0,
        TimelineItem::Rollback { node_id } => match state.rollback_meta(*node_id) {
            Some(meta) => {
                let rows = record_rows(
                    &meta,
                    state
                        .rollback_rows
                        .get(node_id)
                        .map(Vec::as_slice)
                        .unwrap_or_default(),
                );
                measure_record_card(
                    &rows,
                    state.rollback_save_open.contains(node_id),
                    !state.is_archived_rollback(*node_id),
                    width,
                    theme,
                    measurer,
                )
            }
            None => 24.0,
        },
    }
}

fn tool_entry_has_footer(entry: &ToolEntry) -> bool {
    if entry.skipped
        || !matches!(
            entry.parallel_status,
            ParallelCallBranchStatus::SettledOnActive
        )
    {
        return false;
    }
    let Some(ov) = &entry.overlay else {
        return false;
    };
    if ov.needs_approval && ov.pending_approval.is_some() {
        return true;
    }
    if ov.record.status == ExecStatus::Unknown {
        return true;
    }
    matches!(
        ov.sandbox_details,
        Some(SandboxUiDetails::PolicyDenied { .. } | SandboxUiDetails::SandboxFailure { .. })
    )
}

fn frozen_args_pretty(ov: &ExecOverlay) -> String {
    if let Some(args) = &ov.record.final_args {
        serde_json::to_string_pretty(args).unwrap_or_else(|_| args.to_string())
    } else {
        "{}".to_owned()
    }
}

fn measure_tool_entry(
    state: &ClientState,
    entry: &ToolEntry,
    width: f32,
    slot_height: f32,
    theme: &ThemeTokenStore,
    measurer: &dyn TextMeasurer,
) -> f32 {
    let header_h = 32.0;
    let geom = theme.geometry();
    let u = geom.space_unit;
    let body_w = (width - 6.0 * u).max(80.0);
    let code_tm = type_metrics(geom.text_base, TypeStep::Code);
    let base_tm = type_metrics(geom.text_base, TypeStep::Base);
    let sm_tm = type_metrics(geom.text_base, TypeStep::Sm);

    if entry.skipped {
        return header_h
            + if entry.late_receipt_branch.is_some() {
                48.0
            } else {
                28.0
            };
    }
    if !matches!(
        entry.parallel_status,
        ParallelCallBranchStatus::SettledOnActive
    ) {
        return header_h + 64.0;
    }

    let collapsed = state
        .card_expand_overrides
        .get(&entry.call_node.id)
        .copied()
        .unwrap_or(false);
    if collapsed {
        return header_h;
    }

    let body_h = if entry.raw_on {
        if let Some(ov) = &entry.overlay {
            if ov.needs_approval && ov.pending_approval.is_some() {
                let pretty = frozen_args_pretty(ov);
                let line_count = pretty.lines().count().clamp(1, 16);
                20.0 + u + (line_count as f32) * code_tm.line_height + 2.0 * u
            } else if ov.had_approval {
                let raw_lines = ov.raw_output.lines().count().clamp(1, 16);
                20.0 + u + (raw_lines as f32) * code_tm.line_height + 2.0 * u
            } else {
                let raw_lines = ov.raw_output.lines().count().clamp(1, 16);
                (raw_lines as f32) * code_tm.line_height + 2.0 * u
            }
        } else {
            code_tm.line_height + 2.0 * u
        }
    } else if let Some(ov) = &entry.overlay
        && let Some(sandbox) = &ov.sandbox_details
    {
        match sandbox {
            SandboxUiDetails::PolicyDenied {
                policy,
                denials,
                grant,
            } => {
                let can_elevate = grant_allows_elevation(policy, denials, grant.as_ref());
                let mut h = base_tm.line_height + u;
                if !can_elevate {
                    h += sm_tm.line_height + u;
                }
                let show_all = state.sandbox_all_denials_open.contains(&entry.call_node.id);
                let row_cnt = if show_all {
                    denials.len()
                } else {
                    denials.len().min(5)
                };
                h += (row_cnt as f32) * 24.0;
                if !show_all && denials.len() > 5 {
                    h += 22.0;
                }
                h += 24.0 + 24.0; // Policy row + Details header
                if state.sandbox_details_open.contains(&entry.call_node.id) {
                    let excerpt_lines: usize = denials
                        .iter()
                        .map(|d| d.stderr_excerpt.lines().count().max(1))
                        .sum::<usize>()
                        .clamp(1, 6);
                    h += 24.0 + (excerpt_lines as f32) * code_tm.line_height + 2.0 * u;
                }
                h
            }
            SandboxUiDetails::SandboxFailure {
                error,
                message,
                backend,
            } => {
                let (heading, _, next_copy) = sandbox_failure_copy(*error, *backend);
                let heading_lines = measurer
                    .wrap_lines(heading, body_w, base_tm.size, false)
                    .len()
                    .max(1) as f32;
                let next_lines = measurer
                    .wrap_lines(next_copy, (body_w - 96.0).max(60.0), sm_tm.size, false)
                    .len()
                    .max(1) as f32;
                let mut h = heading_lines * base_tm.line_height
                    + u
                    + 24.0
                    + next_lines * sm_tm.line_height
                    + u;
                if state.sandbox_details_open.contains(&entry.call_node.id) {
                    let full_diag = sandbox_failure_diag_text(*backend, message, &ov.ui_details);
                    let msg_lines = measurer
                        .wrap_lines(&full_diag, (body_w - 4.0 * u).max(60.0), code_tm.size, true)
                        .len()
                        .clamp(1, 8) as f32;
                    h += u + msg_lines * code_tm.line_height + 2.0 * u;
                }
                h
            }
        }
    } else if let Some(ov) = &entry.overlay
        && let Some(reg) = state.resolve_tool_card_spec(&ov.tool_name)
    {
        measure_view_spec(
            &reg.spec,
            &ov.ui_details,
            &entry.local_state,
            reg.origin,
            theme,
            measurer,
            (body_w, slot_height),
        )
        .unwrap_or(72.0)
    } else {
        56.0
    };

    let footer_total = if tool_entry_has_footer(entry) {
        40.0 + 2.0 * u
    } else {
        0.0
    };
    header_h + body_h + 4.0 * u + footer_total
}

#[allow(clippy::too_many_arguments)]
fn render_timeline_item(
    state: &mut ClientState,
    item: &TimelineItem,
    focused_node_id: Option<i64>,
    card_focus_item: Option<CardFocusItem>,
    bounds: Rect,
    slot_height: f32,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    approval_open: bool,
    popover_inert: bool,
    action_sink: &mut Vec<ViewButtonAction>,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry().clone();
    let u = geom.space_unit;
    let base = type_metrics(geom.text_base, TypeStep::Base);
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);

    match item {
        TimelineItem::User { node, fork_info } => {
            if focused_node_id == Some(node.id) {
                scene.stroke_rect(bounds, theme.color(mode, "ring"), 1.0, geom.radius, false);
            }
            scene.text(
                bounds.x,
                bounds.y,
                "You",
                theme.color(mode, "muted-foreground"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Semibold,
                false,
                Some(64.0),
            );
            if let Some((pos, total, _)) = fork_info {
                let pointer_label = format!("< {pos} / {total} >");
                let px = bounds.x + bounds.w - 160.0;
                scene.text(
                    px,
                    bounds.y,
                    pointer_label,
                    theme.color(mode, "tree-branch-active"),
                    xs.size,
                    xs.line_height,
                    true,
                    FontWeight::Medium,
                    false,
                    Some(96.0),
                );
                scene.push_hit(HitRegion {
                    id: format!("fork_prev:{}", node.id),
                    rect: Rect::new(px, bounds.y, 32.0, 20.0),
                    cursor: CursorKind::Pointer,
                    action: "transcript:fork_prev".to_owned(),
                    payload: node.id.to_string(),
                });
                scene.push_hit(HitRegion {
                    id: format!("fork_next:{}", node.id),
                    rect: Rect::new(px + 64.0, bounds.y, 32.0, 20.0),
                    cursor: CursorKind::Pointer,
                    action: "transcript:fork_next".to_owned(),
                    payload: node.id.to_string(),
                });
            }
            let lines = measurer.wrap_lines(&node.body, bounds.w, base.size, false);
            for (idx, line) in lines.iter().enumerate() {
                scene.text(
                    bounds.x,
                    bounds.y + 22.0 + (idx as f32) * base.line_height,
                    line,
                    theme.color(mode, "foreground"),
                    base.size,
                    base.line_height,
                    false,
                    FontWeight::Regular,
                    false,
                    Some(bounds.w),
                );
            }
        }
        TimelineItem::Reasoning {
            id,
            body,
            streaming,
            open,
        } => {
            let hdr = if *streaming {
                "~ Thinking (streaming)"
            } else if *open {
                "v Thinking"
            } else {
                "> Thinking"
            };
            scene.text(
                bounds.x,
                bounds.y + 2.0,
                hdr,
                theme.color(mode, "muted-foreground"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Medium,
                *streaming,
                Some(bounds.w),
            );
            scene.push_hit(HitRegion {
                id: format!("reason_toggle:{id}"),
                rect: Rect::new(bounds.x, bounds.y, bounds.w, 24.0),
                cursor: CursorKind::Pointer,
                action: "transcript:toggle_reasoning".to_owned(),
                payload: id.clone(),
            });
            if *open {
                let lines =
                    measurer.wrap_lines(body, (bounds.w - 4.0 * u).max(60.0), sm.size, false);
                let tail_skip = if *streaming {
                    lines.len().saturating_sub(3)
                } else {
                    0
                };
                for (idx, line) in lines.iter().skip(tail_skip).take(6).enumerate() {
                    scene.text(
                        bounds.x + 3.0 * u,
                        bounds.y + 24.0 + (idx as f32) * sm.line_height,
                        line,
                        theme.color(mode, "muted-foreground"),
                        sm.size,
                        sm.line_height,
                        false,
                        FontWeight::Regular,
                        true,
                        Some((bounds.w - 4.0 * u).max(60.0)),
                    );
                }
            }
        }
        TimelineItem::Assistant {
            body,
            streaming,
            interrupted,
            edited_original,
            ..
        } => {
            let mut text_to_draw = body.clone();
            if *streaming {
                text_to_draw.push('|');
            }
            let lines = measurer.wrap_lines(&text_to_draw, bounds.w, base.size, false);
            for (idx, line) in lines.iter().enumerate() {
                scene.text(
                    bounds.x,
                    bounds.y + (idx as f32) * base.line_height,
                    line,
                    theme.color(mode, "foreground"),
                    base.size,
                    base.line_height,
                    false,
                    FontWeight::Regular,
                    false,
                    Some(bounds.w),
                );
            }
            if *interrupted {
                scene.text(
                    bounds.x,
                    bounds.y + bounds.h - 18.0,
                    "Interrupted",
                    theme.color(mode, "status-warning"),
                    xs.size,
                    xs.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    Some(100.0),
                );
            }
            if let Some((nid, orig_text)) = edited_original {
                let show_orig = state.show_original_overrides.contains(nid);
                let label = if show_orig {
                    format!("Original: {}", truncate_middle(orig_text, 48))
                } else {
                    "Edited by you  [Show original]".to_owned()
                };
                let rect = Rect::new(bounds.x, bounds.y + bounds.h - 18.0, 260.0, 18.0);
                scene.text(
                    rect.x,
                    rect.y,
                    label,
                    theme.color(mode, "muted-foreground"),
                    xs.size,
                    xs.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    Some(rect.w),
                );
                scene.push_hit(HitRegion {
                    id: format!("show_orig:{nid}"),
                    rect,
                    cursor: CursorKind::Pointer,
                    action: "transcript:toggle_original".to_owned(),
                    payload: nid.to_string(),
                });
            }
        }
        TimelineItem::ToolGroup {
            calls, parallel, ..
        } => {
            let mut cy = bounds.y;
            if *parallel {
                scene.stroke_rect(bounds, theme.color(mode, "border"), 1.0, geom.radius, false);
                scene.text(
                    bounds.x + 3.0 * u,
                    cy + 5.0,
                    format!("Tool calls  {} parallel", calls.len()),
                    theme.color(mode, "muted-foreground"),
                    sm.size,
                    sm.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    Some(bounds.w - 6.0 * u),
                );
                cy += 26.0;
            }
            for entry in calls {
                let eh = measure_tool_entry(
                    state,
                    entry,
                    bounds.w - 2.0 * u,
                    slot_height,
                    theme,
                    measurer,
                );
                let card_rect = Rect::new(
                    bounds.x + if *parallel { u } else { 0.0 },
                    cy,
                    bounds.w - if *parallel { 2.0 * u } else { 0.0 },
                    eh,
                );
                render_tool_card(
                    state,
                    entry,
                    focused_node_id == Some(entry.call_node.id),
                    if focused_node_id == Some(entry.call_node.id) {
                        card_focus_item
                    } else {
                        None
                    },
                    card_rect,
                    slot_height,
                    theme,
                    mode,
                    measurer,
                    approval_open,
                    popover_inert,
                    action_sink,
                    scene,
                );
                cy += eh + u;
            }
        }
        TimelineItem::Divider { label, .. } => {
            scene.line(
                bounds.x,
                bounds.y + 12.0,
                bounds.x + bounds.w,
                bounds.y + 12.0,
                theme.color(mode, "border"),
                1.0,
            );
            scene.fill_rect(
                Rect::new(
                    bounds.x + 12.0,
                    bounds.y + 2.0,
                    measurer.measure_width(label, xs.size, false) + 12.0,
                    18.0,
                ),
                theme.color(mode, "background"),
                0.0,
            );
            scene.text(
                bounds.x + 18.0,
                bounds.y + 3.0,
                label,
                theme.color(mode, "muted-foreground"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Regular,
                false,
                Some((bounds.w - 36.0).max(0.0)),
            );
        }
        TimelineItem::Shared { count, .. } => {
            let text = format!(
                "{count} shared {}",
                if *count == 1 { "step" } else { "steps" }
            );
            scene.text(
                bounds.x,
                bounds.y + 3.0,
                "<>",
                theme.color(mode, "tree-branch-ancestor"),
                xs.size,
                xs.line_height,
                true,
                FontWeight::Semibold,
                false,
                Some(16.0),
            );
            scene.text(
                bounds.x + 20.0,
                bounds.y + 3.0,
                text,
                theme.color(mode, "muted-foreground"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some((bounds.w - 20.0).max(0.0)),
            );
        }
        TimelineItem::Rollback { node_id } => {
            if let Some(meta) = state.rollback_meta(*node_id) {
                let rows = record_rows(
                    &meta,
                    state
                        .rollback_rows
                        .get(node_id)
                        .map(Vec::as_slice)
                        .unwrap_or_default(),
                );
                let time_label = state.nodes.get(node_id).map_or_else(String::new, |n| {
                    format_clock(
                        u64::try_from(n.created_ms.saturating_add(state.clock_offset_ms))
                            .unwrap_or(0),
                    )
                });
                render_record_card(
                    *node_id,
                    &meta,
                    &rows,
                    &time_label,
                    focused_node_id == Some(*node_id),
                    state.rollback_save_open.contains(node_id),
                    !state.is_archived_rollback(*node_id),
                    bounds,
                    theme,
                    mode,
                    measurer,
                    scene,
                );
            } else {
                scene.text(
                    bounds.x,
                    bounds.y + 3.0,
                    "Files rolled back",
                    theme.color(mode, "muted-foreground"),
                    xs.size,
                    xs.line_height,
                    false,
                    FontWeight::Regular,
                    false,
                    Some(bounds.w),
                );
            }
        }
        TimelineItem::RunFooter {
            elapsed_s,
            tool_count,
            stopped,
        } => {
            let (msg, col) = if *stopped {
                (
                    "Stopped. Partial text kept.".to_owned(),
                    theme.color(mode, "status-warning"),
                )
            } else {
                (
                    format!("(~) Running  {elapsed_s} s  {tool_count} tools   Esc to stop"),
                    theme.color(mode, "status-running"),
                )
            };
            scene.text(
                bounds.x,
                bounds.y + 4.0,
                msg,
                col,
                sm.size,
                sm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(bounds.w),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_tool_card(
    state: &mut ClientState,
    entry: &ToolEntry,
    focused: bool,
    focus_item: Option<CardFocusItem>,
    bounds: Rect,
    slot_height: f32,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    approval_open: bool,
    popover_inert: bool,
    action_sink: &mut Vec<ViewButtonAction>,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry().clone();
    let u = geom.space_unit;
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);
    let code_tm = type_metrics(geom.text_base, TypeStep::Code);

    scene.fill_rect(bounds, theme.color(mode, "card"), geom.radius);
    let outline_col = if focused {
        theme.color(mode, "ring")
    } else {
        theme.color(mode, "border")
    };
    scene.stroke_rect(bounds, outline_col, 1.0, geom.radius, false);
    scene.push_hit(HitRegion {
        id: format!("card:focus:{}", entry.call_node.id),
        rect: bounds,
        cursor: CursorKind::Default,
        action: "card:focus".to_owned(),
        payload: entry.call_node.id.to_string(),
    });

    let capsule = host_status_capsule(entry, theme, mode);
    if capsule.left_rule {
        scene.fill_rect(
            Rect::new(bounds.x, bounds.y + 2.0, 2.0, (bounds.h - 4.0).max(0.0)),
            capsule.color,
            0.0,
        );
    }

    let hdr = Rect::new(bounds.x, bounds.y, bounds.w, 32.0);
    scene.line(
        hdr.x + 2.0,
        hdr.y + 31.0,
        hdr.x + hdr.w - 2.0,
        hdr.y + 31.0,
        theme.color(mode, "border"),
        1.0,
    );

    let tool_name = entry
        .overlay
        .as_ref()
        .map_or("tool", |o| o.tool_name.as_str());
    let arg_summary = primary_arg_summary(entry);
    let hdr_left = format!("{tool_name}  {}", truncate_middle(&arg_summary, 38));
    scene.text(
        hdr.x + 3.0 * u,
        hdr.y + 7.0,
        hdr_left,
        theme.color(mode, "card-foreground"),
        sm.size,
        sm.line_height,
        true,
        FontWeight::Medium,
        false,
        Some((hdr.w - 300.0).max(80.0)),
    );

    let raw_w = 46.0;
    let raw_rect = Rect::new(hdr.x + hdr.w - raw_w - 2.0 * u, hdr.y + 6.0, raw_w, 20.0);
    if entry.raw_on {
        scene.fill_rect(raw_rect, theme.color(mode, "accent"), geom.radius_sm());
        scene.stroke_rect(
            raw_rect,
            theme.color(mode, "ring"),
            1.0,
            geom.radius_sm(),
            false,
        );
    }
    if focused && focus_item == Some(CardFocusItem::Raw) {
        scene.stroke_rect(
            Rect::new(
                raw_rect.x - 1.0,
                raw_rect.y - 1.0,
                raw_rect.w + 2.0,
                raw_rect.h + 2.0,
            ),
            theme.color(mode, "ring"),
            1.5,
            geom.radius_sm(),
            false,
        );
    }
    let raw_fg = if entry.raw_on {
        theme.color(mode, "accent-foreground")
    } else {
        theme.color(mode, "muted-foreground")
    };
    scene.text(
        raw_rect.x + 10.0,
        raw_rect.y + 2.0,
        "Raw",
        raw_fg,
        xs.size,
        xs.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(raw_w - 8.0),
    );
    scene.push_hit(HitRegion {
        id: format!("card:raw:{}", entry.call_node.id),
        rect: raw_rect,
        cursor: CursorKind::Pointer,
        action: "card:toggle_raw".to_owned(),
        payload: entry.call_node.id.to_string(),
    });

    let cap_w = (measurer.measure_width(&capsule.text, xs.size, false) + 4.0 * u).max(68.0);
    let cap_rect = Rect::new(raw_rect.x - cap_w - 2.0 * u, hdr.y + 6.0, cap_w, 20.0);
    scene.fill_rect(cap_rect, theme.color(mode, "card"), 10.0);
    scene.stroke_rect(cap_rect, capsule.color, 1.0, 10.0, capsule.dashed);
    scene.text(
        cap_rect.x + 2.0 * u,
        cap_rect.y + 2.0,
        capsule.text,
        capsule.color,
        xs.size,
        xs.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(cap_w - 2.0 * u),
    );

    let mut left_of_capsule_x = cap_rect.x;
    if let Some(ov) = &entry.overlay {
        let decision_badge = match ov.sandbox_decision {
            SandboxDecisionState::KeptDenied => {
                Some(("Kept denied", theme.color(mode, "status-skipped")))
            }
            SandboxDecisionState::AllowedOnce => {
                Some(("Allowed once", theme.color(mode, "status-denial")))
            }
            SandboxDecisionState::None => None,
        };
        if let Some((badge_txt, badge_col)) = decision_badge {
            let bw = measurer.measure_width(badge_txt, xs.size, false) + 3.0 * u;
            let brect = Rect::new(left_of_capsule_x - bw - u, hdr.y + 6.0, bw, 20.0);
            scene.fill_rect(brect, theme.color(mode, "card"), 10.0);
            scene.stroke_rect(brect, badge_col, 1.0, 10.0, false);
            scene.text(
                brect.x + 1.5 * u,
                brect.y + 2.0,
                badge_txt,
                badge_col,
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(bw),
            );
            left_of_capsule_x = brect.x;
        }
    }

    if let Some(record) = entry.rolled_back_record {
        let txt = "Files rolled back";
        let bw = measurer.measure_width(txt, xs.size, false) + 3.0 * u;
        let brect = Rect::new(left_of_capsule_x - bw - u, hdr.y + 6.0, bw, 20.0);
        scene.fill_rect(brect, theme.color(mode, "card"), 10.0);
        scene.stroke_rect(
            brect,
            theme.color(mode, "muted-foreground"),
            1.0,
            10.0,
            false,
        );
        scene.text(
            brect.x + 1.5 * u,
            brect.y + 2.0,
            txt,
            theme.color(mode, "muted-foreground"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(bw),
        );
        scene.push_hit(HitRegion {
            id: format!("card:rolled_back:{}", entry.call_node.id),
            rect: brect,
            cursor: CursorKind::Pointer,
            action: "rollback:focus_record".to_owned(),
            payload: record.to_string(),
        });
        left_of_capsule_x = brect.x;
    }
    if state.rollback_checking == Some(entry.call_node.id) {
        let txt = "Checking files";
        let bw = measurer.measure_width(txt, xs.size, false) + 3.0 * u + 14.0;
        let brect = Rect::new(left_of_capsule_x - bw - u, hdr.y + 6.0, bw, 20.0);
        scene.spinner(
            brect.x + 9.0,
            brect.y + 10.0,
            5.0,
            theme.color(mode, "status-running"),
            0.0,
        );
        scene.text(
            brect.x + 18.0,
            brect.y + 2.0,
            txt,
            theme.color(mode, "muted-foreground"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(bw),
        );
        left_of_capsule_x = brect.x;
    }
    let fs_write = entry
        .overlay
        .as_ref()
        .is_some_and(|o| o.record.class == ExecClass::FsWrite);
    let mut menu_anchor = None;
    if fs_write && !entry.inspector {
        let more = Rect::new(left_of_capsule_x - 28.0, hdr.y + 4.0, 24.0, 24.0);
        menu_anchor = Some(more);
        scene.text(
            more.x + 4.0,
            more.y + 3.0,
            "...",
            theme.color(mode, "muted-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(20.0),
        );
        scene.push_hit(HitRegion {
            id: format!("card:menu:{}", entry.call_node.id),
            rect: more,
            cursor: CursorKind::Pointer,
            action: "card:menu".to_owned(),
            payload: entry.call_node.id.to_string(),
        });
        left_of_capsule_x = more.x;
    }

    let is_sandbox_failure = entry.overlay.as_ref().is_some_and(|o| {
        matches!(
            o.sandbox_details,
            Some(SandboxUiDetails::SandboxFailure { .. })
        ) || o.sandbox_failure.is_some()
    });
    if !is_sandbox_failure
        && let Some(actions_spec) = state.resolve_tool_card_actions_spec(tool_name).cloned()
        && let Some(ov) = &entry.overlay
    {
        let act_rect = Rect::new(left_of_capsule_x - 104.0, hdr.y + 4.0, 96.0, 24.0);
        let act_instance_id = format!("act-{}", entry.call_node.id);
        let mut act_env = ViewRenderEnv {
            instance_id: &act_instance_id,
            origin: actions_spec.origin,
            doc: &ov.ui_details,
            local: &entry.local_state,
            theme,
            mode,
            measurer,
            slot_height: 24.0,
            approval_open,
            popover_inert,
            action_sink,
        };
        let _ = render_view_spec(&actions_spec.spec, act_rect, &mut act_env, scene);
    }

    let body_rect = Rect::new(
        bounds.x + 3.0 * u,
        bounds.y + 32.0 + 2.0 * u,
        (bounds.w - 6.0 * u).max(40.0),
        (bounds.h - 32.0 - 4.0 * u).max(20.0),
    );

    if entry.skipped {
        scene.text(
            body_rect.x,
            body_rect.y,
            "Skipped: the user branched before execution.",
            theme.color(mode, "status-skipped"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(body_rect.w),
        );
        if let Some(other_branch) = &entry.late_receipt_branch {
            let line = format!(
                "A result arrived on {other_branch} after this branch skipped it. [View on {other_branch}]"
            );
            let link_rect = Rect::new(body_rect.x, body_rect.y + 20.0, body_rect.w, 18.0);
            scene.text(
                link_rect.x,
                link_rect.y,
                line,
                theme.color(mode, "muted-foreground"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(link_rect.w),
            );
            scene.push_hit(HitRegion {
                id: format!("card:view_branch:{}", entry.call_node.id),
                rect: link_rect,
                cursor: CursorKind::Pointer,
                action: "tree:checkout_by_name".to_owned(),
                payload: other_branch.clone(),
            });
        }
        return;
    }

    if !matches!(
        entry.parallel_status,
        ParallelCallBranchStatus::SettledOnActive
    ) {
        render_unsettled_parallel_body(entry, body_rect, theme, mode, scene);
        return;
    }

    let has_footer = tool_entry_has_footer(entry) && !entry.inspector;
    let footer_h = if has_footer { 40.0 } else { 0.0 };
    let content_rect = if has_footer {
        Rect::new(
            body_rect.x,
            body_rect.y,
            body_rect.w,
            (body_rect.h - footer_h - 2.0 * u).max(20.0),
        )
    } else {
        body_rect
    };

    if entry.raw_on {
        render_raw_content_region(
            state,
            entry.call_node.id,
            entry.overlay.as_ref(),
            entry.inspector,
            focused,
            focus_item,
            content_rect,
            theme,
            mode,
            measurer,
            &code_tm,
            scene,
        );
    } else if let Some(ov) = &entry.overlay {
        if let Some(sandbox) = &ov.sandbox_details {
            match sandbox {
                SandboxUiDetails::PolicyDenied {
                    policy,
                    denials,
                    grant,
                } => {
                    render_sandbox_denial_body(
                        state,
                        entry.call_node.id,
                        policy,
                        denials,
                        grant.as_ref(),
                        content_rect,
                        theme,
                        mode,
                        measurer,
                        scene,
                    );
                }
                SandboxUiDetails::SandboxFailure {
                    error,
                    message,
                    backend,
                } => {
                    render_sandbox_failure_body(
                        state,
                        entry.call_node.id,
                        *error,
                        message,
                        *backend,
                        &ov.ui_details,
                        content_rect,
                        theme,
                        mode,
                        measurer,
                        scene,
                    );
                }
            }
        } else if let Some(reg) = state.resolve_tool_card_spec(&ov.tool_name).cloned() {
            if reg.origin != vf_harness_proto::ext::Origin::Core {
                state.note_slot_evaluated(&reg.plugin_id, &reg.content_hash);
            }
            let instance_id = format!("tool-{}", entry.call_node.id);
            let merged_local = merge_local_defaults(&reg.spec.local, &entry.local_state);
            let mut env = ViewRenderEnv {
                instance_id: &instance_id,
                origin: reg.origin,
                doc: &ov.ui_details,
                local: &merged_local,
                theme,
                mode,
                measurer,
                slot_height,
                approval_open,
                popover_inert,
                action_sink,
            };
            if let Err(diag) = render_view_spec(&reg.spec, content_rect, &mut env, scene) {
                render_slot_fallback(
                    state,
                    &reg,
                    diag,
                    ov,
                    content_rect,
                    theme,
                    mode,
                    measurer,
                    scene,
                );
            }
        } else if !ov.raw_output.is_empty() {
            scene.text(
                content_rect.x,
                content_rect.y,
                truncate_middle(&ov.raw_output, 160),
                theme.color(mode, "muted-foreground"),
                sm.size,
                sm.line_height,
                true,
                FontWeight::Regular,
                false,
                Some(content_rect.w),
            );
        }
    }

    if has_footer && let Some(ov) = &entry.overlay {
        let footer_rect = Rect::new(
            body_rect.x,
            body_rect.y + body_rect.h - footer_h,
            body_rect.w,
            footer_h,
        );
        render_card_host_footer(
            state,
            entry.call_node.id,
            ov,
            focused,
            focus_item,
            footer_rect,
            theme,
            mode,
            scene,
        );
    }

    if let Some(anchor) = menu_anchor
        && state.card_menu_open == Some(entry.call_node.id)
    {
        render_card_menu(state, entry.call_node.id, anchor, theme, mode, scene);
    }
}

/// Overflow menu of an `edit` or `write` card (section 15.2).
fn render_card_menu(
    state: &ClientState,
    call_id: i64,
    anchor: Rect,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);
    let blocked = state.run_blocks_rollback();
    let h = if blocked {
        28.0 + xs.line_height + 2.0 * u
    } else {
        28.0 + 2.0 * u
    };
    let menu = Rect::new(
        anchor.x + anchor.w - 300.0,
        anchor.y + anchor.h + 2.0,
        300.0,
        h,
    );
    scene.fill_rect(menu, theme.color(mode, "popover"), geom.radius_sm());
    scene.stroke_rect(
        menu,
        theme.color(mode, "border"),
        1.0,
        geom.radius_sm(),
        false,
    );
    let fg = if blocked {
        theme.color(mode, "popover-foreground").with_alpha(0.5)
    } else {
        theme.color(mode, "popover-foreground")
    };
    scene.text(
        menu.x + 3.0 * u,
        menu.y + u + 5.0,
        "Roll back files to before this step",
        fg,
        sm.size,
        sm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(menu.w - 6.0 * u),
    );
    if blocked {
        scene.text(
            menu.x + 3.0 * u,
            menu.y + u + 28.0,
            "Stop the run first. A running tool can write the same files.",
            theme.color(mode, "muted-foreground"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(menu.w - 6.0 * u),
        );
    }
    scene.push_hit(HitRegion {
        id: format!("card:menu_item:{call_id}"),
        rect: menu,
        cursor: if blocked {
            CursorKind::Default
        } else {
            CursorKind::Pointer
        },
        action: if blocked {
            "card:menu_noop"
        } else {
            "rollback:open"
        }
        .to_owned(),
        payload: call_id.to_string(),
    });
}

/// Renders the focused call as the stage inspector: full height, no approval footer.
#[allow(clippy::too_many_arguments)]
pub fn render_inspector_card(
    state: &mut ClientState,
    call_id: i64,
    bounds: Rect,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    approval_open: bool,
    popover_inert: bool,
    action_sink: &mut Vec<ViewButtonAction>,
    scene: &mut SceneBuilder,
) -> bool {
    let Some(call_node) = state.nodes.get(&call_id).cloned() else {
        return false;
    };
    if call_node.kind != NodeKind::ToolCall {
        return false;
    }
    let path = state.active_branch_path();
    let mut seen = BTreeMap::new();
    for n in &path {
        if matches!(n.kind, NodeKind::ToolResult | NodeKind::SkippedToolResult)
            && let Some(c) = n.call_node_id
        {
            seen.insert(c, *n);
        }
    }
    let mut entry = build_tool_entry(state, &call_node, &seen, &BTreeMap::new());
    entry.inspector = true;
    render_tool_card(
        state,
        &entry,
        false,
        None,
        bounds,
        bounds.h,
        theme,
        mode,
        measurer,
        approval_open,
        popover_inert,
        action_sink,
        scene,
    );
    true
}

#[allow(clippy::too_many_arguments)]
fn render_raw_content_region(
    state: &ClientState,
    call_node_id: i64,
    overlay: Option<&ExecOverlay>,
    fit_height: bool,
    focused: bool,
    focus_item: Option<CardFocusItem>,
    content_rect: Rect,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    code_tm: &vf_gpui::text::TypeMetrics,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);

    let Some(ov) = overlay else {
        scene.fill_rect(
            content_rect,
            theme.color(mode, "code-background"),
            geom.radius,
        );
        scene.text(
            content_rect.x + 2.0 * u,
            content_rect.y + u,
            "(no raw output)",
            theme.color(mode, "code-foreground"),
            code_tm.size,
            code_tm.line_height,
            true,
            FontWeight::Regular,
            false,
            Some((content_rect.w - 4.0 * u).max(0.0)),
        );
        return;
    };

    let awaiting = ov.needs_approval && ov.pending_approval.is_some();
    let show_frozen_hdr = awaiting || ov.had_approval;
    let code_rect = if show_frozen_hdr {
        let hdr_rect = Rect::new(content_rect.x, content_rect.y, content_rect.w, 20.0);
        scene.text(
            hdr_rect.x,
            hdr_rect.y + 1.0,
            "Arguments (frozen)",
            theme.color(mode, "foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(150.0),
        );
        if awaiting && let Some(approval) = &ov.pending_approval {
            let fp16: String = approval.fingerprint.chars().take(16).collect();
            let fp_lbl = format!("fp {fp16}");
            let fp_w = measurer.measure_width(&fp_lbl, xs.size, true);
            scene.text(
                (hdr_rect.x + hdr_rect.w - 54.0 - fp_w - 2.0 * u).max(hdr_rect.x + 150.0),
                hdr_rect.y + 2.0,
                fp_lbl,
                theme.color(mode, "muted-foreground"),
                xs.size,
                xs.line_height,
                true,
                FontWeight::Regular,
                false,
                Some(fp_w + 8.0),
            );
        }
        let copy_rect = Rect::new(hdr_rect.x + hdr_rect.w - 48.0, hdr_rect.y - 2.0, 48.0, 24.0);
        if focused && focus_item == Some(CardFocusItem::CopyFrozenArgs) {
            scene.stroke_rect(
                copy_rect,
                theme.color(mode, "ring"),
                1.5,
                geom.radius_sm(),
                false,
            );
        }
        scene.text(
            copy_rect.x + 8.0,
            copy_rect.y + 4.0,
            "Copy",
            theme.color(mode, "primary"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            None,
        );
        scene.push_hit(HitRegion {
            id: format!("card:copy_frozen:{call_node_id}"),
            rect: copy_rect,
            cursor: CursorKind::Pointer,
            action: "card:copy_frozen_args".to_owned(),
            payload: call_node_id.to_string(),
        });
        Rect::new(
            content_rect.x,
            content_rect.y + 20.0 + u,
            content_rect.w,
            (content_rect.h - 20.0 - u).max(20.0),
        )
    } else {
        content_rect
    };

    scene.fill_rect(code_rect, theme.color(mode, "code-background"), geom.radius);
    let text_source = if awaiting {
        frozen_args_pretty(ov)
    } else if ov.raw_output.is_empty() {
        "(no raw output)".to_owned()
    } else {
        ov.raw_output.clone()
    };
    let all_lines: Vec<&str> = text_source.lines().collect();
    let total_lines = all_lines.len().max(1);
    let cap = if fit_height {
        (((code_rect.h - 2.0 * u) / code_tm.line_height).floor() as usize).max(1)
    } else {
        16
    };
    let max_offset = total_lines.saturating_sub(cap);
    let scroll_off = state
        .raw_scroll_offsets
        .get(&call_node_id)
        .copied()
        .unwrap_or(0)
        .min(max_offset);

    for (idx, line) in all_lines.iter().skip(scroll_off).take(cap).enumerate() {
        scene.text(
            code_rect.x + 2.0 * u,
            code_rect.y + u + (idx as f32) * code_tm.line_height,
            *line,
            theme.color(mode, "code-foreground"),
            code_tm.size,
            code_tm.line_height,
            true,
            FontWeight::Regular,
            false,
            Some((code_rect.w - 4.0 * u).max(0.0)),
        );
    }

    if total_lines > cap {
        let track_h = (code_rect.h - 2.0 * u).max(16.0);
        let thumb_h = ((cap as f32 / total_lines as f32) * track_h).clamp(16.0, track_h);
        let ratio = if max_offset > 0 {
            scroll_off as f32 / max_offset as f32
        } else {
            0.0
        };
        let thumb_y = code_rect.y + u + ratio * (track_h - thumb_h);
        scene.fill_rect(
            Rect::new(code_rect.x + code_rect.w - 6.0, thumb_y, 4.0, thumb_h),
            theme.color(mode, "border"),
            2.0,
        );
    }
}

pub(crate) fn external_approval_height(state: &ClientState) -> f32 {
    state.external_approval().map_or(0.0, |(call_id, _)| {
        if state.raw_toggles.contains(&call_id) {
            166.0
        } else {
            112.0
        }
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_external_approval(
    state: &ClientState,
    focused_node: Option<i64>,
    focus_item: Option<CardFocusItem>,
    bounds: Rect,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    let Some((call_id, overlay)) = state.external_approval() else {
        return;
    };
    let geom = theme.geometry();
    let u = geom.space_unit;
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let code = type_metrics(geom.text_base, TypeStep::Code);
    let focused = focused_node == Some(call_id);
    let raw = state.raw_toggles.contains(&call_id);
    let inner = Rect::new(bounds.x + 3.0 * u, bounds.y, bounds.w - 6.0 * u, bounds.h);
    scene.fill_rect(bounds, theme.color(mode, "card"), geom.radius);
    scene.stroke_rect(
        bounds,
        theme.color(mode, if focused { "ring" } else { "border" }),
        1.0,
        geom.radius,
        false,
    );
    scene.push_hit(HitRegion {
        id: format!("card:focus:{call_id}"),
        rect: bounds,
        cursor: CursorKind::Default,
        action: "card:focus".to_owned(),
        payload: call_id.to_string(),
    });
    let raw_rect = Rect::new(inner.x + inner.w - 48.0, inner.y + u, 48.0, 26.0);
    scene.text(
        inner.x,
        inner.y + 2.0 * u,
        format!(
            "Child task #{} · {}",
            overlay.record.run_id, overlay.tool_name
        ),
        theme.color(mode, "foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some((inner.w - 60.0).max(1.0)),
    );
    if focused && focus_item == Some(CardFocusItem::Raw) {
        scene.stroke_rect(
            raw_rect,
            theme.color(mode, "ring"),
            1.5,
            geom.radius_sm(),
            false,
        );
    }
    scene.text(
        raw_rect.x + 4.0,
        raw_rect.y + 4.0,
        "Raw",
        theme.color(mode, "primary"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(raw_rect.w - 8.0),
    );
    scene.push_hit(HitRegion {
        id: format!("card:raw:{call_id}"),
        rect: raw_rect,
        cursor: CursorKind::Pointer,
        action: "card:toggle_raw".to_owned(),
        payload: call_id.to_string(),
    });
    let content = Rect::new(inner.x, inner.y + 36.0, inner.w, inner.h - 80.0);
    if raw {
        render_raw_content_region(
            state,
            call_id,
            Some(overlay),
            true,
            focused,
            focus_item,
            content,
            theme,
            mode,
            measurer,
            &code,
            scene,
        );
    } else if let Some(args) = overlay.record.final_args.as_ref() {
        scene.text(
            content.x,
            content.y + u,
            args.to_string(),
            theme.color(mode, "code-foreground"),
            code.size,
            code.line_height,
            true,
            FontWeight::Regular,
            false,
            Some(content.w),
        );
    }
    let footer = Rect::new(inner.x, inner.y + inner.h - 40.0, inner.w, 40.0);
    render_card_host_footer(
        state, call_id, overlay, focused, focus_item, footer, theme, mode, scene,
    );
}

#[allow(clippy::too_many_arguments)]
fn render_sandbox_denial_body(
    state: &ClientState,
    call_node_id: i64,
    policy: &SandboxPolicy,
    denials: &[crate::state::SandboxDenialItem],
    grant: Option<&crate::state::SandboxGrant>,
    content_rect: Rect,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let base = type_metrics(geom.text_base, TypeStep::Base);
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);
    let code_tm = type_metrics(geom.text_base, TypeStep::Code);

    let mut cy = content_rect.y;
    let summary = if denials.len() == 1 {
        "The sandbox refused 1 operation.".to_owned()
    } else {
        format!("The sandbox refused {} operations.", denials.len())
    };
    scene.text(
        content_rect.x,
        cy,
        summary,
        theme.color(mode, "card-foreground"),
        base.size,
        base.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(content_rect.w),
    );
    cy += base.line_height + u;

    if !grant_allows_elevation(policy, denials, grant) {
        scene.text(
            content_rect.x,
            cy,
            "No single permission would fix this, so allow once is not offered.",
            theme.color(mode, "muted-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(content_rect.w),
        );
        cy += sm.line_height + u;
    }

    let show_all = state.sandbox_all_denials_open.contains(&call_node_id);
    let limit = if show_all {
        denials.len()
    } else {
        denials.len().min(5)
    };
    for d in denials.iter().take(limit) {
        let op_lbl = d.access.as_deref().unwrap_or_else(|| {
            if d.denied_op == "network" {
                "network"
            } else {
                "unknown"
            }
        });
        scene.text(
            content_rect.x,
            cy + 3.0,
            op_lbl,
            theme.color(mode, "status-denial"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(60.0),
        );
        let os_msg = short_os_error(&d.stderr_excerpt);
        let os_w = measurer.measure_width(os_msg, sm.size, false).min(200.0);
        let prot_w = if d.protected { 68.0 } else { 0.0 };
        let target_w = (content_rect.w - 64.0 - os_w - prot_w - 2.0 * u).max(60.0);
        let target = d
            .target_hint
            .as_deref()
            .map(|t| truncate_middle(&abbreviate_home(t, Some(policy)), 48))
            .unwrap_or_else(|| "-".to_owned());
        scene.text(
            content_rect.x + 64.0,
            cy + 3.0,
            target,
            theme.color(mode, "card-foreground"),
            sm.size,
            sm.line_height,
            true,
            FontWeight::Regular,
            false,
            Some(target_w),
        );
        if d.protected {
            scene.text(
                content_rect.x + content_rect.w - os_w - prot_w,
                cy + 4.0,
                "protected",
                theme.color(mode, "status-error"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(64.0),
            );
        }
        scene.text(
            content_rect.x + content_rect.w - os_w,
            cy + 3.0,
            os_msg,
            theme.color(mode, "muted-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(os_w + 4.0),
        );
        cy += 24.0;
    }

    if !show_all && denials.len() > 5 {
        let more_lbl = format!("and {} more", denials.len() - 5);
        let more_rect = Rect::new(content_rect.x, cy, 120.0, 22.0);
        scene.text(
            more_rect.x,
            more_rect.y + 2.0,
            more_lbl,
            theme.color(mode, "primary"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            None,
        );
        scene.push_hit(HitRegion {
            id: format!("card:all_denials:{call_node_id}"),
            rect: more_rect,
            cursor: CursorKind::Pointer,
            action: "card:toggle_all_denials".to_owned(),
            payload: call_node_id.to_string(),
        });
        cy += 22.0;
    }

    scene.text(
        content_rect.x,
        cy + 3.0,
        "Policy",
        theme.color(mode, "muted-foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(60.0),
    );
    let mode_word = match policy.mode {
        SandboxMode::ReadOnly => "Read only",
        SandboxMode::WorkspaceWrite => "Workspace write",
        SandboxMode::DangerFullAccess => "Full access",
    };
    let net_word = if policy.allow_network {
        "network on"
    } else {
        "network off"
    };
    let policy_vals = format!(
        "{mode_word}   {net_word}   {} protected paths",
        policy.denied_read_paths.len()
    );
    scene.text(
        content_rect.x + 64.0,
        cy + 3.0,
        policy_vals,
        theme.color(mode, "foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some((content_rect.w - 64.0).max(40.0)),
    );
    cy += 24.0;

    let det_open = state.sandbox_details_open.contains(&call_node_id);
    let det_rect = Rect::new(content_rect.x, cy, 120.0, 24.0);
    scene.text(
        det_rect.x,
        det_rect.y + 3.0,
        if det_open { "v Details" } else { "> Details" },
        theme.color(mode, "muted-foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Medium,
        false,
        None,
    );
    scene.push_hit(HitRegion {
        id: format!("card:sb_details:{call_node_id}"),
        rect: det_rect,
        cursor: CursorKind::Pointer,
        action: "card:toggle_sandbox_details".to_owned(),
        payload: call_node_id.to_string(),
    });
    cy += 24.0;

    if det_open {
        let backend_name = denials
            .first()
            .map_or("Unavailable", |d| d.backend.display_name());
        let exit_str = denials
            .first()
            .and_then(|d| d.exit_code)
            .map_or_else(|| "none".to_owned(), |c| c.to_string());
        scene.text(
            content_rect.x,
            cy + 2.0,
            format!("Backend: {backend_name}   Exit code: {exit_str}"),
            theme.color(mode, "muted-foreground"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(content_rect.w),
        );
        cy += 20.0;
        let excerpts: Vec<&str> = denials
            .iter()
            .flat_map(|d| d.stderr_excerpt.lines())
            .take(6)
            .collect();
        let code_h = (excerpts.len().max(1) as f32) * code_tm.line_height + 2.0 * u;
        let code_rect = Rect::new(content_rect.x, cy, content_rect.w, code_h);
        scene.fill_rect(
            code_rect,
            theme.color(mode, "code-background"),
            geom.radius_sm(),
        );
        for (idx, line) in excerpts.iter().enumerate() {
            scene.text(
                code_rect.x + 2.0 * u,
                code_rect.y + u + (idx as f32) * code_tm.line_height,
                *line,
                theme.color(mode, "code-foreground"),
                code_tm.size,
                code_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                Some((code_rect.w - 4.0 * u).max(0.0)),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_sandbox_failure_body(
    state: &ClientState,
    call_node_id: i64,
    error: SandboxFailureKind,
    message: &str,
    backend: crate::state::SandboxBackendKind,
    ui_details: &Value,
    content_rect: Rect,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let base = type_metrics(geom.text_base, TypeStep::Base);
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let code_tm = type_metrics(geom.text_base, TypeStep::Code);

    let mut cy = content_rect.y;
    let (heading, cause_copy, next_copy) = sandbox_failure_copy(error, backend);
    for line in measurer.wrap_lines(heading, content_rect.w, base.size, false) {
        scene.text(
            content_rect.x,
            cy,
            line,
            theme.color(mode, "status-error"),
            base.size,
            base.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(content_rect.w),
        );
        cy += base.line_height;
    }
    cy += u;
    scene.text(
        content_rect.x,
        cy + 3.0,
        "Cause",
        theme.color(mode, "muted-foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(88.0),
    );
    scene.text(
        content_rect.x + 96.0,
        cy + 3.0,
        cause_copy,
        theme.color(mode, "foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some((content_rect.w - 96.0).max(40.0)),
    );
    cy += 24.0;

    scene.text(
        content_rect.x,
        cy + 2.0,
        "Next",
        theme.color(mode, "muted-foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(88.0),
    );
    let next_lines =
        measurer.wrap_lines(next_copy, (content_rect.w - 96.0).max(60.0), sm.size, false);
    for line in &next_lines {
        scene.text(
            content_rect.x + 96.0,
            cy + 2.0,
            line,
            theme.color(mode, "foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some((content_rect.w - 96.0).max(40.0)),
        );
        cy += sm.line_height;
    }

    if state.sandbox_details_open.contains(&call_node_id) {
        cy += u;
        let full_diag = sandbox_failure_diag_text(backend, message, ui_details);
        let lines = measurer.wrap_lines(
            &full_diag,
            (content_rect.w - 4.0 * u).max(60.0),
            code_tm.size,
            true,
        );
        let box_h = (lines.len().clamp(1, 8) as f32) * code_tm.line_height + 2.0 * u;
        let box_rect = Rect::new(content_rect.x, cy, content_rect.w, box_h);
        scene.fill_rect(
            box_rect,
            theme.color(mode, "code-background"),
            geom.radius_sm(),
        );
        for (idx, line) in lines.iter().take(8).enumerate() {
            scene.text(
                box_rect.x + 2.0 * u,
                box_rect.y + u + (idx as f32) * code_tm.line_height,
                line,
                theme.color(mode, "code-foreground"),
                code_tm.size,
                code_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                Some((box_rect.w - 4.0 * u).max(0.0)),
            );
        }
    }
}

fn sandbox_failure_diag_text(
    backend: crate::state::SandboxBackendKind,
    message: &str,
    ui_details: &Value,
) -> String {
    let policy_val = ui_details
        .get("policy")
        .or_else(|| ui_details.get("sandbox").and_then(|s| s.get("policy")));
    if let Some(pol) = policy_val
        && !pol.is_null()
    {
        let pol_str = serde_json::to_string_pretty(pol).unwrap_or_else(|_| pol.to_string());
        format!(
            "backend={}  {message}\npolicy: {pol_str}",
            backend.display_name()
        )
    } else {
        format!("backend={}  {message}", backend.display_name())
    }
}

fn sandbox_failure_copy(
    error: SandboxFailureKind,
    backend: crate::state::SandboxBackendKind,
) -> (&'static str, &'static str, &'static str) {
    use crate::state::SandboxBackendKind;
    let provider = matches!(
        backend,
        SandboxBackendKind::Container | SandboxBackendKind::Ssh | SandboxBackendKind::Vm
    );
    const DID_NOT_RUN: &str = "The sandbox could not start, so the command did not run.";
    match error {
        SandboxFailureKind::Unavailable if provider => (
            DID_NOT_RUN,
            "The sandbox provider is unavailable",
            "Check the sandbox provider and its connection before retrying.",
        ),
        SandboxFailureKind::Unavailable => (
            DID_NOT_RUN,
            "No sandbox backend on this platform",
            "Linux: needs a kernel with Landlock ABI 3 or newer (Linux 6.2 and later) with Landlock enabled. macOS: Seatbelt (sandbox-exec) must be present. Then retry.",
        ),
        SandboxFailureKind::PolicyInvalid => (
            DID_NOT_RUN,
            "The sandbox policy is invalid",
            "Fix the path named in the diagnostics. Paths must be absolute, UTF-8 and without \"..\".",
        ),
        SandboxFailureKind::RunnerCrashed if provider => (
            "The sandbox provider could not report the command outcome.",
            "The sandbox runner or connection failed",
            "Check whether the command ran and verify its effects before retrying.",
        ),
        SandboxFailureKind::RunnerCrashed => (
            DID_NOT_RUN,
            "The sandbox runner exited before the command started",
            "Open diagnostics. If it repeats, open recovery.",
        ),
    }
}

fn short_os_error(excerpt: &str) -> &str {
    excerpt
        .rsplit(':')
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("denied")
}

#[allow(clippy::too_many_arguments)]
fn render_card_host_footer(
    state: &ClientState,
    call_node_id: i64,
    ov: &ExecOverlay,
    focused: bool,
    focus_item: Option<CardFocusItem>,
    footer_rect: Rect,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let xs = type_metrics(geom.text_base, TypeStep::Xs);

    scene.line(
        footer_rect.x,
        footer_rect.y,
        footer_rect.x + footer_rect.w,
        footer_rect.y,
        theme.color(mode, "border"),
        1.0,
    );

    let btn_y = footer_rect.y + 8.0;
    let hit_y = btn_y - 4.0;
    let hit_h = 32.0;

    if ov.needs_approval
        && let Some(approval) = &ov.pending_approval
    {
        let payload = format!("{call_node_id}:{}", approval.fingerprint);
        let deny_w = 72.0;
        let allow_w = 96.0;
        let deny_rect = Rect::new(footer_rect.x + footer_rect.w - deny_w, btn_y, deny_w, 24.0);
        let allow_rect = Rect::new(deny_rect.x - 2.0 * u - allow_w, btn_y, allow_w, 24.0);

        scene.text(
            footer_rect.x,
            footer_rect.y + 12.0,
            "Approval required before running this tool.",
            theme.color(mode, "status-warning"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((allow_rect.x - footer_rect.x - 2.0 * u).max(60.0)),
        );

        scene.fill_rect(allow_rect, theme.color(mode, "primary"), geom.radius_sm());
        if focused && focus_item == Some(CardFocusItem::AllowOnce) {
            scene.stroke_rect(
                Rect::new(
                    allow_rect.x - 1.0,
                    allow_rect.y - 1.0,
                    allow_rect.w + 2.0,
                    allow_rect.h + 2.0,
                ),
                theme.color(mode, "ring"),
                1.5,
                geom.radius_sm(),
                false,
            );
        }
        scene.text(
            allow_rect.x + 12.0,
            allow_rect.y + 4.0,
            "Allow once",
            theme.color(mode, "primary-foreground"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            None,
        );
        scene.push_hit(HitRegion {
            id: format!("exec:approve:{call_node_id}"),
            rect: Rect::new(allow_rect.x, hit_y, allow_rect.w, hit_h),
            cursor: CursorKind::Pointer,
            action: "exec:approve".to_owned(),
            payload: payload.clone(),
        });

        scene.stroke_rect(
            deny_rect,
            theme.color(mode, "border"),
            1.0,
            geom.radius_sm(),
            false,
        );
        if focused && focus_item == Some(CardFocusItem::Deny) {
            scene.stroke_rect(
                Rect::new(
                    deny_rect.x - 1.0,
                    deny_rect.y - 1.0,
                    deny_rect.w + 2.0,
                    deny_rect.h + 2.0,
                ),
                theme.color(mode, "ring"),
                1.5,
                geom.radius_sm(),
                false,
            );
        }
        scene.text(
            deny_rect.x + 20.0,
            deny_rect.y + 4.0,
            "Deny",
            theme.color(mode, "foreground"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            None,
        );
        scene.push_hit(HitRegion {
            id: format!("exec:deny:{call_node_id}"),
            rect: Rect::new(deny_rect.x, hit_y, deny_rect.w, hit_h),
            cursor: CursorKind::Pointer,
            action: "exec:deny".to_owned(),
            payload,
        });
        return;
    }

    if ov.record.status == ExecStatus::Unknown {
        if state.is_read_only_unknown(call_node_id) {
            let text = if state.nodes.get(&call_node_id).is_some_and(|node| {
                node.meta
                    .as_ref()
                    .is_some_and(|meta| meta.get("archived_exec").is_some())
            }) {
                "Archived outcome is unknown."
            } else {
                "Outcome is unknown."
            };
            scene.text(
                footer_rect.x,
                footer_rect.y + 12.0,
                text,
                theme.color(mode, "status-warning"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(footer_rect.w),
            );
            return;
        }
        let rerun_rect = Rect::new(footer_rect.x + footer_rect.w - 82.0, btn_y, 82.0, 24.0);
        let done_rect = Rect::new(rerun_rect.x - 2.0 * u - 88.0, btn_y, 88.0, 24.0);
        scene.text(
            footer_rect.x,
            footer_rect.y + 12.0,
            "This call may have run before the restart. Check its effects.",
            theme.color(mode, "status-warning"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((done_rect.x - footer_rect.x - 2.0 * u).max(80.0)),
        );
        scene.stroke_rect(
            done_rect,
            theme.color(mode, "border"),
            1.0,
            geom.radius_sm(),
            false,
        );
        scene.text(
            done_rect.x + 6.0,
            done_rect.y + 4.0,
            "Mark as done",
            theme.color(mode, "foreground"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            None,
        );
        scene.push_hit(HitRegion {
            id: format!("exec:mark_done:{call_node_id}"),
            rect: Rect::new(done_rect.x, hit_y, done_rect.w, hit_h),
            cursor: CursorKind::Pointer,
            action: "exec:mark_done".to_owned(),
            payload: call_node_id.to_string(),
        });

        scene.stroke_rect(
            rerun_rect,
            theme.color(mode, "border"),
            1.0,
            geom.radius_sm(),
            false,
        );
        scene.text(
            rerun_rect.x + 12.0,
            rerun_rect.y + 4.0,
            "Run again",
            theme.color(mode, "foreground"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            None,
        );
        scene.push_hit(HitRegion {
            id: format!("exec:run_again:{call_node_id}"),
            rect: Rect::new(rerun_rect.x, hit_y, rerun_rect.w, hit_h),
            cursor: CursorKind::Pointer,
            action: "exec:run_again".to_owned(),
            payload: call_node_id.to_string(),
        });
        return;
    }

    if let Some(sandbox) = &ov.sandbox_details {
        match sandbox {
            SandboxUiDetails::PolicyDenied {
                policy,
                denials,
                grant,
            } => {
                let can_elevate = grant_allows_elevation(policy, denials, grant.as_ref())
                    && ov.sandbox_decision != SandboxDecisionState::KeptDenied;
                let mut rx = footer_rect.x + footer_rect.w;
                if can_elevate {
                    let allow_rect = Rect::new(rx - 102.0, btn_y, 102.0, 24.0);
                    scene.fill_rect(allow_rect, theme.color(mode, "primary"), geom.radius_sm());
                    scene.text(
                        allow_rect.x + 12.0,
                        allow_rect.y + 4.0,
                        "Allow once...",
                        theme.color(mode, "primary-foreground"),
                        xs.size,
                        xs.line_height,
                        false,
                        FontWeight::Medium,
                        false,
                        None,
                    );
                    scene.push_hit(HitRegion {
                        id: format!("sandbox:allow_once:{call_node_id}"),
                        rect: Rect::new(allow_rect.x, hit_y, allow_rect.w, hit_h),
                        cursor: CursorKind::Pointer,
                        action: "sandbox:open_elevation".to_owned(),
                        payload: call_node_id.to_string(),
                    });
                    rx = allow_rect.x - 2.0 * u;

                    let keep_rect = Rect::new(rx - 90.0, btn_y, 90.0, 24.0);
                    scene.stroke_rect(
                        keep_rect,
                        theme.color(mode, "border"),
                        1.0,
                        geom.radius_sm(),
                        false,
                    );
                    scene.text(
                        keep_rect.x + 10.0,
                        keep_rect.y + 4.0,
                        "Keep denied",
                        theme.color(mode, "foreground"),
                        xs.size,
                        xs.line_height,
                        false,
                        FontWeight::Medium,
                        false,
                        None,
                    );
                    scene.push_hit(HitRegion {
                        id: format!("sandbox:keep_denied:{call_node_id}"),
                        rect: Rect::new(keep_rect.x, hit_y, keep_rect.w, hit_h),
                        cursor: CursorKind::Pointer,
                        action: "sandbox:keep_denied".to_owned(),
                        payload: call_node_id.to_string(),
                    });
                    rx = keep_rect.x - 2.0 * u;
                }

                let copy_rect = Rect::new(rx - 88.0, btn_y, 88.0, 24.0);
                scene.text(
                    copy_rect.x + 8.0,
                    copy_rect.y + 4.0,
                    "Copy details",
                    theme.color(mode, "muted-foreground"),
                    xs.size,
                    xs.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    None,
                );
                scene.push_hit(HitRegion {
                    id: format!("sandbox:copy_details:{call_node_id}"),
                    rect: Rect::new(copy_rect.x, hit_y, copy_rect.w, hit_h),
                    cursor: CursorKind::Pointer,
                    action: "sandbox:copy_details".to_owned(),
                    payload: call_node_id.to_string(),
                });
            }
            SandboxUiDetails::SandboxFailure { .. } => {
                let run_streaming = state
                    .active_branch_id()
                    .and_then(|b| state.active_runs.get(b))
                    .is_some_and(|r| r.phase == RunPhase::Running);
                let rec_rect = Rect::new(footer_rect.x + footer_rect.w - 104.0, btn_y, 104.0, 24.0);
                scene.stroke_rect(
                    rec_rect,
                    theme.color(mode, "border"),
                    1.0,
                    geom.radius_sm(),
                    false,
                );
                scene.text(
                    rec_rect.x + 10.0,
                    rec_rect.y + 4.0,
                    "Open recovery",
                    theme.color(mode, "foreground"),
                    xs.size,
                    xs.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    None,
                );
                scene.push_hit(HitRegion {
                    id: format!("sandbox:open_recovery:{call_node_id}"),
                    rect: Rect::new(rec_rect.x, hit_y, rec_rect.w, hit_h),
                    cursor: CursorKind::Pointer,
                    action: "ring0:open_recovery".to_owned(),
                    payload: "/recovery".to_owned(),
                });

                let retry_rect = Rect::new(rec_rect.x - 2.0 * u - 56.0, btn_y, 56.0, 24.0);
                let retry_fg = if run_streaming {
                    theme.color(mode, "muted-foreground")
                } else {
                    theme.color(mode, "foreground")
                };
                scene.fill_rect(
                    retry_rect,
                    theme.color(mode, "secondary").with_alpha(if run_streaming {
                        0.5
                    } else {
                        1.0
                    }),
                    geom.radius_sm(),
                );
                scene.text(
                    retry_rect.x + 12.0,
                    retry_rect.y + 4.0,
                    "Retry",
                    retry_fg,
                    xs.size,
                    xs.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    None,
                );
                if !run_streaming {
                    scene.push_hit(HitRegion {
                        id: format!("sandbox:retry:{call_node_id}"),
                        rect: Rect::new(retry_rect.x, hit_y, retry_rect.w, hit_h),
                        cursor: CursorKind::Pointer,
                        action: "parallel:run_here".to_owned(),
                        payload: call_node_id.to_string(),
                    });
                }

                let diag_rect = Rect::new(retry_rect.x - 2.0 * u - 112.0, btn_y, 112.0, 24.0);
                scene.text(
                    diag_rect.x + 8.0,
                    diag_rect.y + 4.0,
                    "View diagnostics",
                    theme.color(mode, "muted-foreground"),
                    xs.size,
                    xs.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    None,
                );
                scene.push_hit(HitRegion {
                    id: format!("sandbox:diag:{call_node_id}"),
                    rect: Rect::new(diag_rect.x, hit_y, diag_rect.w, hit_h),
                    cursor: CursorKind::Pointer,
                    action: "card:toggle_sandbox_details".to_owned(),
                    payload: call_node_id.to_string(),
                });
            }
        }
    }
}

/// Falls back to the default card under the shared 3 strike strip (section 8.3.1).
#[allow(clippy::too_many_arguments)]
fn render_slot_fallback(
    state: &mut ClientState,
    reg: &crate::builtins::RegisteredViewSpec,
    diag: SlotDiagnostic,
    ov: &ExecOverlay,
    body_rect: Rect,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    let sm = type_metrics(theme.geometry().text_base, TypeStep::Sm);
    state.record_slot_failure(&reg.plugin_id, &reg.content_hash, diag);
    let slot = crate::state::slot_storage_key(&reg.spec.slot);
    let tab_id = format!("{}/{}", reg.plugin_id, reg.view_id);
    let strip_h = match crate::slot_panels::StripInfo::from_state(
        state,
        &slot,
        &tab_id,
        &reg.title,
        &reg.plugin_id,
        &reg.content_hash,
        false,
        false,
    ) {
        Some(info) => {
            crate::slot_panels::render_fallback_strip(
                &info,
                Rect::new(body_rect.x, body_rect.y, body_rect.w, info.height()),
                theme,
                mode,
                measurer,
                scene,
            );
            info.height()
        }
        None => 0.0,
    };
    scene.text(
        body_rect.x,
        body_rect.y + strip_h + 4.0,
        truncate_middle(&ov.raw_output, 160),
        theme.color(mode, "muted-foreground"),
        sm.size,
        sm.line_height,
        true,
        FontWeight::Regular,
        false,
        Some(body_rect.w),
    );
}

fn render_unsettled_parallel_body(
    entry: &ToolEntry,
    bounds: Rect,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    scene: &mut SceneBuilder,
) {
    let sm = type_metrics(theme.geometry().text_base, TypeStep::Sm);
    let xs = type_metrics(theme.geometry().text_base, TypeStep::Xs);
    let r = theme.geometry().radius_sm();
    match &entry.parallel_status {
        ParallelCallBranchStatus::ResultReadyOnOther {
            branch_name,
            duration_ms,
        } => {
            let dur = duration_ms.map_or(String::new(), |ms| {
                format!(", done in {:.1} s", ms as f64 / 1000.0)
            });
            scene.text(
                bounds.x,
                bounds.y,
                format!("Result ready on {branch_name}{dur}. If you send a message now, this call is recorded as Skipped."),
                theme.color(mode, "foreground"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(bounds.w),
            );
            let adopt_rect = Rect::new(bounds.x, bounds.y + 24.0, 108.0, 22.0);
            scene.fill_rect(adopt_rect, theme.color(mode, "primary"), r);
            scene.text(
                adopt_rect.x + 10.0,
                adopt_rect.y + 3.0,
                "Adopt result",
                theme.color(mode, "primary-foreground"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                None,
            );
            scene.push_hit(HitRegion {
                id: format!("parallel:adopt:{}", entry.call_node.id),
                rect: adopt_rect,
                cursor: CursorKind::Pointer,
                action: "parallel:adopt".to_owned(),
                payload: serde_json::json!({
                    "call_node_id": entry.call_node.id,
                    "source_branch": branch_name,
                })
                .to_string(),
            });

            let run_rect = Rect::new(bounds.x + 116.0, bounds.y + 24.0, 84.0, 22.0);
            scene.stroke_rect(run_rect, theme.color(mode, "border"), 1.0, r, false);
            scene.text(
                run_rect.x + 12.0,
                run_rect.y + 3.0,
                "Run here",
                theme.color(mode, "foreground"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                None,
            );
            scene.push_hit(HitRegion {
                id: format!("parallel:run_here:{}", entry.call_node.id),
                rect: run_rect,
                cursor: CursorKind::Pointer,
                action: "parallel:run_here".to_owned(),
                payload: entry.call_node.id.to_string(),
            });

            let skip_rect = Rect::new(bounds.x + 208.0, bounds.y + 24.0, 64.0, 22.0);
            scene.stroke_rect(skip_rect, theme.color(mode, "border"), 1.0, r, false);
            scene.text(
                skip_rect.x + 14.0,
                skip_rect.y + 3.0,
                "Skip",
                theme.color(mode, "muted-foreground"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                None,
            );
            scene.push_hit(HitRegion {
                id: format!("parallel:skip:{}", entry.call_node.id),
                rect: skip_rect,
                cursor: CursorKind::Pointer,
                action: "parallel:skip".to_owned(),
                payload: entry.call_node.id.to_string(),
            });
        }
        ParallelCallBranchStatus::RunningOnOther { branch_name } => {
            scene.text(
                bounds.x,
                bounds.y,
                format!("Running on {branch_name}. Not run on this branch."),
                theme.color(mode, "status-running"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(bounds.w),
            );
        }
        ParallelCallBranchStatus::FailedOrDeniedOnOther {
            branch_name,
            denied,
        } => {
            let kind_word = if *denied { "Denied" } else { "Failed" };
            scene.text(
                bounds.x,
                bounds.y,
                format!("{kind_word} on {branch_name}. Failed receipts are never adopted."),
                theme.color(
                    mode,
                    if *denied {
                        "status-denial"
                    } else {
                        "status-error"
                    },
                ),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(bounds.w),
            );
        }
        ParallelCallBranchStatus::NotRun | ParallelCallBranchStatus::SettledOnActive => {
            scene.text(
                bounds.x,
                bounds.y,
                "Not run on this branch.",
                theme.color(mode, "muted-foreground"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(bounds.w),
            );
        }
    }
}

struct CapsuleSpec {
    text: String,
    color: Color,
    dashed: bool,
    left_rule: bool,
}

fn host_status_capsule(entry: &ToolEntry, theme: &ThemeTokenStore, mode: ThemeMode) -> CapsuleSpec {
    if entry.skipped {
        return CapsuleSpec {
            text: "(-) Skipped".to_owned(),
            color: theme.color(mode, "status-skipped"),
            dashed: true,
            left_rule: false,
        };
    }
    if !matches!(
        entry.parallel_status,
        ParallelCallBranchStatus::SettledOnActive
    ) {
        return CapsuleSpec {
            text: "( ) Not run".to_owned(),
            color: theme.color(mode, "muted-foreground"),
            dashed: true,
            left_rule: false,
        };
    }
    let Some(ov) = &entry.overlay else {
        return CapsuleSpec {
            text: "(~) Running".to_owned(),
            color: theme.color(mode, "status-running"),
            dashed: false,
            left_rule: false,
        };
    };
    if ov.needs_approval {
        return CapsuleSpec {
            text: "(!) Needs approval".to_owned(),
            color: theme.color(mode, "status-warning"),
            dashed: false,
            left_rule: false,
        };
    }
    if matches!(
        ov.sandbox_details,
        Some(SandboxUiDetails::PolicyDenied { .. })
    ) || ov.sandbox_blocked.is_some()
    {
        return CapsuleSpec {
            text: "(#) Blocked by sandbox".to_owned(),
            color: theme.color(mode, "status-denial"),
            dashed: false,
            left_rule: true,
        };
    }
    if ov.denial_reason.is_some() {
        return CapsuleSpec {
            text: "(#) Denied".to_owned(),
            color: theme.color(mode, "status-denial"),
            dashed: false,
            left_rule: true,
        };
    }
    if matches!(
        ov.sandbox_details,
        Some(SandboxUiDetails::SandboxFailure { .. })
    ) || ov.sandbox_failure.is_some()
    {
        return CapsuleSpec {
            text: "(x) Sandbox failed".to_owned(),
            color: theme.color(mode, "status-error"),
            dashed: false,
            left_rule: true,
        };
    }
    if ov.interrupted {
        return CapsuleSpec {
            text: "(!) Interrupted".to_owned(),
            color: theme.color(mode, "status-warning"),
            dashed: false,
            left_rule: false,
        };
    }
    match ov.record.status {
        ExecStatus::Awaiting => CapsuleSpec {
            text: "(!) Awaiting approval".to_owned(),
            color: theme.color(mode, "status-warning"),
            dashed: false,
            left_rule: false,
        },
        ExecStatus::Approved => CapsuleSpec {
            text: format!("(~) Approved {} s", ov.elapsed_s.unwrap_or(0)),
            color: theme.color(mode, "status-running"),
            dashed: false,
            left_rule: false,
        },
        ExecStatus::Intent => CapsuleSpec {
            text: format!("(~) Running {} s", ov.elapsed_s.unwrap_or(0)),
            color: theme.color(mode, "status-running"),
            dashed: false,
            left_rule: false,
        },
        ExecStatus::Done if !ov.is_error => CapsuleSpec {
            text: match &ov.adopted_from_branch {
                Some(branch) => format!("(v) Done  Adopted from {branch}"),
                None => "(v) Done".to_owned(),
            },
            color: theme.color(mode, "status-success"),
            dashed: false,
            left_rule: false,
        },
        ExecStatus::Denied => CapsuleSpec {
            text: "(!) Denied".to_owned(),
            color: theme.color(mode, "status-error"),
            dashed: false,
            left_rule: true,
        },
        ExecStatus::Done | ExecStatus::Failed => CapsuleSpec {
            text: "(x) Failed".to_owned(),
            color: theme.color(mode, "status-error"),
            dashed: false,
            left_rule: true,
        },
        ExecStatus::Unknown => CapsuleSpec {
            text: "(!) Unknown, verify".to_owned(),
            color: theme.color(mode, "status-warning"),
            dashed: false,
            left_rule: true,
        },
    }
}

fn primary_arg_summary(entry: &ToolEntry) -> String {
    if let Some(ov) = &entry.overlay {
        if let Some(path) = ov.ui_details.get("path").and_then(Value::as_str) {
            return path.to_owned();
        }
        if let Some(cmd) = ov.ui_details.get("command").and_then(Value::as_str) {
            return cmd.to_owned();
        }
    }
    entry.call_node.body.clone()
}

fn render_empty_session(
    x: f32,
    y: f32,
    w: f32,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    scene: &mut SceneBuilder,
) {
    let xl = type_metrics(theme.geometry().text_base, TypeStep::Xl);
    let sm = type_metrics(theme.geometry().text_base, TypeStep::Sm);
    scene.text(
        x,
        y,
        "Start with a task",
        theme.color(mode, "foreground"),
        xl.size,
        xl.line_height,
        false,
        FontWeight::Semibold,
        false,
        Some(w),
    );
    scene.text(
        x,
        y + 34.0,
        "Enter send   / commands   Mod+Shift+T tree",
        theme.color(mode, "muted-foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(w),
    );
}

fn render_loading_skeleton(
    x: f32,
    y: f32,
    w: f32,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    scene: &mut SceneBuilder,
) {
    let heights = [20.0_f32, 64.0, 20.0, 120.0, 20.0, 48.0];
    let mut cy = y;
    for h in heights {
        scene.fill_rect(
            Rect::new(x, cy, w, h),
            theme.color(mode, "muted"),
            theme.geometry().radius,
        );
        cy += h + 12.0;
    }
}

fn render_load_error(
    x: f32,
    y: f32,
    w: f32,
    message: &str,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    scene: &mut SceneBuilder,
) {
    let rect = Rect::new(x, y, w, 96.0);
    scene.fill_rect(
        rect,
        theme.color(mode, "card"),
        theme.geometry().radius_lg(),
    );
    scene.stroke_rect(
        rect,
        theme.color(mode, "status-error"),
        1.0,
        theme.geometry().radius_lg(),
        false,
    );
    let base = type_metrics(theme.geometry().text_base, TypeStep::Base);
    let sm = type_metrics(theme.geometry().text_base, TypeStep::Sm);
    scene.text(
        rect.x + 16.0,
        rect.y + 14.0,
        "This session could not be loaded.",
        theme.color(mode, "status-error"),
        base.size,
        base.line_height,
        false,
        FontWeight::Semibold,
        false,
        Some(rect.w - 32.0),
    );
    scene.text(
        rect.x + 16.0,
        rect.y + 38.0,
        message,
        theme.color(mode, "muted-foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(rect.w - 32.0),
    );
    let rec_rect = Rect::new(rect.x + 16.0, rect.y + 62.0, 112.0, 24.0);
    scene.stroke_rect(
        rec_rect,
        theme.color(mode, "border"),
        1.0,
        theme.geometry().radius_sm(),
        false,
    );
    scene.text(
        rec_rect.x + 10.0,
        rec_rect.y + 3.0,
        "Open recovery",
        theme.color(mode, "foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Medium,
        false,
        None,
    );
    scene.push_hit(HitRegion {
        id: "load_error:recovery".to_owned(),
        rect: rec_rect,
        cursor: CursorKind::Pointer,
        action: "ring0:open_recovery".to_owned(),
        payload: "/recovery".to_owned(),
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{PluginRegistration, SessionSnapshot};
    use vf_gpui::scene::DrawCommand;
    use vf_gpui::text::CachedTextMeasurer;
    use vf_harness_proto::ext::Origin;
    use vf_harness_proto::tree::{Branch, SessionMeta};
    use vf_harness_proto::view::ViewSpec;

    #[test]
    fn broken_plugin_card_trips_breaker_and_falls_back_to_core_preserving_raw_and_status() {
        let mut st = ClientState::new(false);
        let bad_spec: ViewSpec = serde_json::from_value(json!({
            "version": 1,
            "slot": {"slot": "render_tool", "name": "bash"},
            "local": {},
            "root": {"kind": "text", "value": "${len($doc.missing)}"}
        }))
        .unwrap_or_else(|e| panic!("bad spec: {e}"));

        st.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s1".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Breaker test".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 1,
                archived: false,
            },
            branches: vec![Branch {
                session_uid: "s1".to_owned(),
                id: "main".to_owned(),
                name: "main".to_owned(),
                head_node_id: Some(2),
                rev: 1,
                updated_ms: 1,
            }],
            nodes: vec![
                Node {
                    id: 1,
                    session_uid: "s1".to_owned(),
                    parent_id: None,
                    gen_id: Some(1),
                    kind: NodeKind::ToolCall,
                    call_node_id: None,
                    call_id: Some("c1".to_owned()),
                    body: "cargo test".to_owned(),
                    meta: Some(json!({
                        "tool_name": "bash",
                        "status": "intent",
                    })),
                    blobs: Vec::new(),
                    created_ms: 1000,
                },
                Node {
                    id: 2,
                    session_uid: "s1".to_owned(),
                    parent_id: Some(1),
                    gen_id: Some(1),
                    kind: NodeKind::ToolResult,
                    call_node_id: Some(1),
                    call_id: Some("c1".to_owned()),
                    body: "test failed".to_owned(),
                    meta: Some(json!({
                        "tool_name": "bash",
                        "is_error": true,
                        "ui_details": {
                            "command": "cargo test",
                            "cwd": "/repo",
                            "exit_code": 1,
                            "ok": false,
                            "duration_ms": 200,
                            "stdout": "",
                            "stderr": "boom",
                            "has_stderr": true,
                            "truncated": false,
                            "policy": "workspace-write"
                        }
                    })),
                    blobs: Vec::new(),
                    created_ms: 2000,
                },
            ],
            execs: Vec::new(),
            last_seq: 2,
            view_revision: 1,
            plugins: vec![PluginRegistration {
                plugin_id: "broken.bash".to_owned(),
                content_hash: "deadbeef".to_owned(),
                origin: Origin::Project,
                disabled: false,
                views: vec![vf_harness_proto::view::PluginView {
                    id: "bad-spec".to_owned(),
                    title: "Test view".to_owned(),
                    spec: bad_spec,
                }],
                ..PluginRegistration::default()
            }],
            models: Vec::new(),
        });

        let theme = ThemeTokenStore::from_embedded();
        let measurer = CachedTextMeasurer::new();
        let mut vlist = VirtualListState::new();
        for _ in 0..3 {
            let mut scene = SceneBuilder::new(900.0, 600.0, 1.0);
            let mut actions = Vec::new();
            render_transcript(
                &mut st,
                &mut vlist,
                None,
                None,
                Rect::new(0.0, 0.0, 900.0, 600.0),
                &theme,
                ThemeMode::Dark,
                &measurer,
                false,
                false,
                &mut actions,
                &mut scene,
            );
            let frame = scene.finish();
            let has_raw = frame
                .commands
                .iter()
                .any(|c| matches!(c, DrawCommand::Text { text, .. } if text == "Raw"));
            let has_failed = frame
                .commands
                .iter()
                .any(|c| matches!(c, DrawCommand::Text { text, .. } if text == "(x) Failed"));
            assert!(has_raw);
            assert!(has_failed);
        }

        assert!(st.boundary.is_blocked("broken.bash", "deadbeef"));
        let mut scene = SceneBuilder::new(900.0, 600.0, 1.0);
        let mut actions = Vec::new();
        render_transcript(
            &mut st,
            &mut vlist,
            None,
            None,
            Rect::new(0.0, 0.0, 900.0, 600.0),
            &theme,
            ThemeMode::Dark,
            &measurer,
            false,
            false,
            &mut actions,
            &mut scene,
        );
        let frame = scene.finish();
        assert!(
            frame
                .commands
                .iter()
                .any(|c| matches!(c, DrawCommand::Text { text, .. } if text.contains("boom")))
        );
    }
}
