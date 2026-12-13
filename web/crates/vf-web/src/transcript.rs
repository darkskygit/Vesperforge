use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};
use vf_gpui::boundary::SlotDiagnostic;
use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, GlassTier, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::{
    TextMeasurer, TextRun, TypeStep, truncate_middle, type_metrics, wrap_text_runs,
};
use vf_gpui::theme::{Color, ThemeMode, ThemeTokenStore};
use vf_gpui::virtual_list::{VirtualItemMetrics, VirtualListState};
use vf_harness_proto::events::RunPhase;
use vf_harness_proto::expr::{EvalBudget, EvalContext, eval_template};
use vf_harness_proto::ext::{SandboxMode, SandboxPolicy};
use vf_harness_proto::tree::{ExecStatus, Node, NodeKind};
use vf_harness_proto::view::{OpenTarget, ViewAction, ViewNode};

use crate::rollback::{fitted_label, measure_record_card, record_rows, render_record_card};
use crate::state::{
    ClientState, ConnectionStatus, ExecOverlay, ParallelCallBranchStatus, SandboxDecisionState,
    SandboxFailureKind, SandboxUiDetails, abbreviate_home, grant_allows_elevation, is_unknown_skip,
};
use crate::ui::{ButtonKind, button, button_width, format_clock, hit};
use crate::view_renderer::{
    ViewButtonAction, ViewRenderEnv, diff_counts, measure_view_spec, merge_local_defaults,
    render_view_spec,
};
use vf_harness_proto::tree::ExecClass;

mod markdown;
pub(crate) use markdown::MarkdownCache;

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
        parent: i64,
        node_id: Option<i64>,
        body: String,
        streaming: bool,
        open: bool,
    },
    Assistant {
        id: String,
        reply: markdown::Reply,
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
    WorkGroup {
        id: String,
        toggle: i64,
        summary: String,
        steps: Vec<String>,
        open: bool,
    },
    WorkTool(ToolEntry),
    Subtask {
        id: String,
        branch: String,
        status: Option<String>,
    },
    Divider {
        id: String,
        label: String,
    },
    Compaction {
        id: String,
        node_id: i64,
        body: String,
        before_tokens: Option<u64>,
        covered_through: Option<i64>,
        model: Option<String>,
        open: bool,
    },
    RunFooter {
        elapsed_s: u32,
        tool: Option<String>,
        phase: RunPhase,
    },
    Rollback {
        node_id: i64,
    },
    Changes(TurnChanges),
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

#[derive(Clone, Debug)]
struct TurnChanges {
    anchor: i64,
    tip: i64,
    files: BTreeMap<String, ChangedFile>,
}

#[derive(Clone, Debug)]
struct ChangedFile {
    counts: Option<(u64, u64)>,
    calls: Vec<i64>,
}

impl TurnChanges {
    fn id(&self) -> String {
        format!("changes-{}-{}", self.anchor, self.tip)
    }

    fn collect(&mut self, entry: &ToolEntry) {
        let Some(overlay) = changed_file(entry) else {
            return;
        };
        let Some(path) = overlay.ui_details["path"].as_str() else {
            return;
        };
        let counts = change_counts(&overlay.ui_details);
        if counts == Some((0, 0)) && overlay.ui_details["before"] == overlay.ui_details["after"] {
            return;
        }
        let file = self
            .files
            .entry(path.to_owned())
            .or_insert_with(|| ChangedFile {
                counts: Some((0, 0)),
                calls: Vec::new(),
            });
        file.counts = file.counts.zip(counts).map(|((added, removed), next)| {
            (added.saturating_add(next.0), removed.saturating_add(next.1))
        });
        file.calls.push(entry.call_node.id);
    }

    fn selected<'a>(&'a self, state: &ClientState) -> Option<(&'a String, &'a ChangedFile)> {
        let path = state
            .local_states
            .get(&self.id())?
            .get("selected")?
            .as_str()?;
        self.files.get_key_value(path)
    }
}

fn changed_file(entry: &ToolEntry) -> Option<&ExecOverlay> {
    entry.overlay.as_ref().filter(|overlay| {
        !entry.skipped
            && entry.parallel_status == ParallelCallBranchStatus::SettledOnActive
            && overlay.record.class == ExecClass::FsWrite
            && overlay.record.status == ExecStatus::Done
            && !overlay.is_error
            && !overlay.needs_approval
            && matches!(overlay.tool_name.as_str(), "edit" | "write")
    })
}

fn header_file(entry: &ToolEntry) -> Option<(&ExecOverlay, &str)> {
    let overlay = changed_file(entry).filter(|_| !entry.inspector)?;
    Some((overlay, overlay.ui_details["path"].as_str()?))
}

fn tool_header_height(entry: &ToolEntry) -> f32 {
    if header_file(entry).is_some() {
        64.0
    } else {
        32.0
    }
}

fn tool_card_local(entry: &ToolEntry, origin: vf_harness_proto::ext::Origin) -> Cow<'_, Value> {
    if origin == vf_harness_proto::ext::Origin::Core && header_file(entry).is_some() {
        let mut local = entry.local_state.clone();
        local["path_in_header"] = json!(true);
        Cow::Owned(local)
    } else {
        Cow::Borrowed(&entry.local_state)
    }
}

fn change_images(details: &Value) -> Option<(&str, &str)> {
    // Older write details use an empty before image even when the file already existed.
    if details["created"].as_bool() == Some(true) {
        return None;
    }
    Some((details["before"].as_str()?, details["after"].as_str()?))
}

fn change_counts(details: &Value) -> Option<(u64, u64)> {
    change_images(details).map(|(before, after)| diff_counts(before, after))
}

const CHANGE_ROW_H: f32 = 28.0;

fn measure_turn_diff(
    details: &Value,
    size: (f32, f32),
    theme: &ThemeTokenStore,
    measurer: &dyn TextMeasurer,
) -> f32 {
    measure_view_spec(
        crate::builtins::turn_change_spec(change_images(details).is_some()),
        details,
        &Value::Null,
        vf_harness_proto::ext::Origin::Core,
        theme,
        measurer,
        size,
    )
    .unwrap_or(0.0)
}

fn measure_turn_changes(
    state: &ClientState,
    changes: &TurnChanges,
    width: f32,
    slot_height: f32,
    theme: &ThemeTokenStore,
    measurer: &dyn TextMeasurer,
) -> f32 {
    let u = theme.geometry().space_unit;
    let diff_height = changes.selected(state).map_or(0.0, |(_, file)| {
        file.calls
            .iter()
            .filter_map(|call| state.execs.get(call))
            .map(|overlay| {
                measure_turn_diff(
                    &overlay.ui_details,
                    (width - 6.0 * u, slot_height),
                    theme,
                    measurer,
                ) + u
            })
            .sum()
    });
    32.0 + (changes.files.len() as f32 + 1.0) * CHANGE_ROW_H + 5.0 * u + diff_height
}

#[allow(clippy::too_many_arguments)]
fn render_turn_changes(
    state: &ClientState,
    changes: &TurnChanges,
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
    let geom = theme.geometry();
    let u = geom.space_unit;
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let code = type_metrics(geom.text_base, TypeStep::Code);
    let color = |name| theme.color(mode, name);
    let id = changes.id();
    let selected = changes.selected(state).map(|(path, _)| path.as_str());
    let left = bounds.x + 3.0 * u;
    let width = (bounds.w - 6.0 * u).max(0.0);
    let right = left + width;
    scene.fill_rect(bounds, color("card"), geom.radius_card);
    scene.stroke_rect(bounds, color("sep"), 1.0, geom.radius_card, false);
    let title = format!(
        "{} {} changed",
        changes.files.len(),
        if changes.files.len() == 1 {
            "file"
        } else {
            "files"
        }
    );
    fitted_label(
        scene,
        measurer,
        Rect::new(left, bounds.y, width, 32.0),
        TextRun {
            text: &title,
            metrics: sm,
            weight: FontWeight::Semibold,
            color: color("ink"),
            background: None,
        },
    );
    let mut y = bounds.y + 32.0 + u;
    for (path, file) in &changes.files {
        let row = Rect::new(left, y, width, CHANGE_ROW_H);
        let expanded = selected == Some(path.as_str());
        scene.line(row.x, row.y, right, row.y, color("sep"), 1.0);
        scene.icon(
            if expanded {
                IconId::ChevDown
            } else {
                IconId::ChevRight
            },
            Rect::new(row.x, row.y + 6.0, 16.0, 16.0),
            color("ink-3"),
            ICON_STROKE,
        );
        let stats_x = file.counts.map_or(right, |(added, removed)| {
            paint_change_counts(scene, measurer, row, code, added, removed, theme, mode)
        });
        let path_x = row.x + 16.0 + u;
        fitted_label(
            scene,
            measurer,
            Rect::new(path_x, row.y, stats_x - path_x - u, row.h),
            TextRun {
                text: path,
                metrics: code,
                weight: FontWeight::Regular,
                color: color("ink"),
                background: None,
            },
        );
        push_change_selection(
            action_sink,
            scene,
            row,
            &id,
            (!expanded).then_some(path.as_str()),
        );
        y += row.h;
        if expanded {
            for call in &file.calls {
                let Some(overlay) = state.execs.get(call) else {
                    continue;
                };
                let h =
                    measure_turn_diff(&overlay.ui_details, (width, slot_height), theme, measurer);
                let rect = Rect::new(left, y, width, h);
                let instance = format!("{id}-diff-{call}");
                let mut env = ViewRenderEnv {
                    instance_id: &instance,
                    origin: vf_harness_proto::ext::Origin::Core,
                    doc: &overlay.ui_details,
                    local: &Value::Null,
                    theme,
                    mode,
                    measurer,
                    slot_height,
                    approval_open,
                    popover_inert,
                    action_sink,
                };
                let spec =
                    crate::builtins::turn_change_spec(change_images(&overlay.ui_details).is_some());
                let _ = render_view_spec(spec, rect, &mut env, scene);
                y += h + u;
            }
        }
    }
    y += u;
    let review = if selected.is_some() {
        "Close review"
    } else {
        "Review"
    };
    let review_rect = Rect::new(left, y, button_width(measurer, review, sm, u), 24.0);
    button(
        scene,
        theme,
        mode,
        review_rect,
        review,
        sm,
        ButtonKind::Secondary,
        false,
        false,
    );
    let first = changes.files.keys().next().map(String::as_str);
    push_change_selection(
        action_sink,
        scene,
        review_rect,
        &id,
        if selected.is_none() { first } else { None },
    );
    let restore = "Roll back files…";
    let restore_x = review_rect.x + review_rect.w + 2.0 * u;
    let restore_rect = Rect::new(
        restore_x,
        y,
        button_width(measurer, restore, sm, u).min((right - restore_x).max(0.0)),
        24.0,
    );
    button(
        scene,
        theme,
        mode,
        restore_rect,
        restore,
        sm,
        ButtonKind::Ghost,
        false,
        false,
    );
    hit(
        scene,
        restore_rect,
        "rollback:open_range",
        format!("{}:{}", changes.anchor, changes.tip),
    );
}

fn push_change_selection(
    actions: &mut Vec<ViewButtonAction>,
    scene: &mut SceneBuilder,
    rect: Rect,
    instance: &str,
    path: Option<&str>,
) {
    hit(scene, rect, "view:button", actions.len().to_string());
    actions.push(ViewButtonAction {
        instance_id: instance.to_owned(),
        action: ViewAction::SetLocal {
            key: "selected".to_owned(),
            value_expr: "$doc.path".to_owned(),
        },
        doc: json!({"path": path}),
        local: Value::Null,
        item: None,
    });
}

#[allow(clippy::too_many_arguments)]
fn paint_change_counts(
    scene: &mut SceneBuilder,
    measurer: &dyn TextMeasurer,
    bounds: Rect,
    metrics: vf_gpui::text::TypeMetrics,
    added: u64,
    removed: u64,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
) -> f32 {
    let mut x = bounds.x + bounds.w;
    for (text, color) in [
        (format!("−{removed}"), "diff-del-ink"),
        (format!("+{added}"), "diff-add-ink"),
    ] {
        let weight = FontWeight::Medium;
        let width = measurer.measure_weighted(&text, metrics.size, metrics.mono, weight);
        x -= width;
        fitted_label(
            scene,
            measurer,
            Rect::new(x, bounds.y, width, bounds.h),
            TextRun {
                text: &text,
                metrics,
                weight,
                color: theme.color(mode, color),
                background: None,
            },
        );
        x -= theme.geometry().space_unit;
    }
    x
}

/// Space at the top and bottom of the transcript that floating chrome covers. Rows scroll
/// through it, so the list starts and ends clear of the chrome.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContentInsets {
    pub top: f32,
    pub bottom: f32,
}

const INSET_TOP_ID: &str = "inset-top";
const INSET_BOTTOM_ID: &str = "inset-bottom";
const WORK_ROW_HEIGHT: f32 = 38.0;
const DISCLOSURE_HEIGHT: f32 = 26.0;

/// Renders the virtualized `Host(Transcript)` panel inside `bounds` and returns real row metrics.
/// Rows scroll under the chrome in `insets`. The returned metrics include one spacer per inset.
#[allow(clippy::too_many_arguments)]
pub fn render_transcript(
    state: &mut ClientState,
    vlist: &mut VirtualListState,
    focused_node_id: Option<i64>,
    card_focus_item: Option<CardFocusItem>,
    bounds: Rect,
    insets: ContentInsets,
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

    let session = state
        .session
        .as_ref()
        .map_or("", |session| session.uid.as_str());
    state.markdown_cache.begin_frame(session);

    let content_top = bounds.y + insets.top;
    match &state.connection {
        ConnectionStatus::LoadingHistory => {
            render_loading_skeleton(col_x, content_top + 4.0 * u, col_w, theme, mode, scene);
            state.markdown_cache.finish_frame();
            return (Vec::new(), bounds.h);
        }
        ConnectionStatus::LoadError { message } => {
            render_load_error(
                col_x,
                content_top + 6.0 * u,
                col_w,
                message,
                theme,
                mode,
                scene,
            );
            state.markdown_cache.finish_frame();
            return (Vec::new(), bounds.h);
        }
        _ => {}
    }

    let mut top_inset = insets.top;
    let mut strip_below = 0.0_f32;
    if matches!(state.connection, ConnectionStatus::Reconnecting { .. }) {
        let strip = Rect::new(bounds.x, content_top, bounds.w, 28.0);
        scene.fill_rect(strip, theme.color(mode, "card"), 0.0);
        scene.line(
            strip.x,
            strip.y + 27.0,
            strip.x + strip.w,
            strip.y + 27.0,
            theme.color(mode, "warn"),
            1.0,
        );
        let sm = type_metrics(geom.text_base, TypeStep::Sm);
        scene.text(
            strip.x + 4.0 * u,
            strip.y + 5.0,
            "Reconnecting. Events resume from where they stopped.",
            theme.color(mode, "warn"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((strip.w - 8.0 * u).max(0.0)),
        );
        top_inset += 28.0;
        strip_below = content_top + 28.0;
    }

    // The list owns the full height, so rows pass under the chrome. Its clip starts below the
    // strip while one shows.
    let list_bounds = bounds;
    let clip = Rect::new(
        bounds.x,
        bounds.y.max(strip_below),
        bounds.w,
        (bounds.y + bounds.h - bounds.y.max(strip_below)).max(0.0),
    );
    let items = build_timeline_items(state);

    if items.is_empty() {
        render_empty_session(
            col_x,
            bounds.y + top_inset + 48.0,
            col_w,
            theme,
            mode,
            scene,
        );
        state.markdown_cache.finish_frame();
        return (Vec::new(), list_bounds.h);
    }

    let style = markdown::Style {
        theme,
        mode,
        measurer,
    };
    let images = if items
        .iter()
        .any(|item| matches!(item, TimelineItem::Assistant { body, .. } if body.contains("![")))
    {
        session_image_sizes(&state.nodes, session)
    } else {
        BTreeMap::new()
    };
    let mut metrics = Vec::with_capacity(items.len() + 2);
    let mut layouts = Vec::with_capacity(items.len());
    metrics.push(VirtualItemMetrics {
        id: INSET_TOP_ID.to_owned(),
        height: top_inset,
    });
    let mut remaining_work_rows = 0;
    for item in &items {
        let markdown = match item {
            TimelineItem::Assistant {
                reply,
                body,
                streaming,
                ..
            } => Some(
                state
                    .markdown_cache
                    .layout(*reply, body, *streaming, col_w, &images, style),
            ),
            _ => None,
        };
        let h = measure_timeline_item(
            state,
            item,
            col_w,
            list_bounds.h,
            theme,
            measurer,
            markdown.as_deref(),
        );
        if let TimelineItem::WorkGroup {
            steps, open: true, ..
        } = item
        {
            remaining_work_rows = steps.len();
        } else {
            remaining_work_rows = remaining_work_rows.saturating_sub(1);
        }
        metrics.push(VirtualItemMetrics {
            id: timeline_item_id(item),
            height: h + if remaining_work_rows == 0 {
                2.0 * u
            } else {
                0.0
            },
        });
        layouts.push((h, markdown));
    }
    state.markdown_cache.finish_frame();
    metrics.push(VirtualItemMetrics {
        id: INSET_BOTTOM_ID.to_owned(),
        height: insets.bottom,
    });

    reconcile_work_anchor(vlist, &items, &metrics);
    let win = vlist.visible_window(&metrics, list_bounds.h, 80.0);
    scene.push_clip(clip);

    for (index, item) in items.iter().enumerate() {
        if let TimelineItem::WorkGroup {
            steps, open: true, ..
        } = item
        {
            let top = win.item_tops[index + 1];
            let end = win.item_tops[index + 2 + steps.len()] - 2.0 * u;
            if (top - win.scroll_y) < list_bounds.h && end > win.scroll_y {
                scene.fill_rect(
                    Rect::new(col_x, list_bounds.y + top - win.scroll_y, col_w, end - top),
                    theme.color(mode, "card"),
                    geom.radius_card,
                );
            }
        }
    }

    for idx in win.start_idx..win.end_idx {
        // Index 0 and the last index are the inset spacers.
        let Some(item) = idx.checked_sub(1).and_then(|i| items.get(i)) else {
            continue;
        };
        let Some(&top_abs) = win.item_tops.get(idx) else {
            continue;
        };
        let (h, markdown) = &layouts[idx - 1];
        let y = list_bounds.y + (top_abs - win.scroll_y);
        let item_rect = Rect::new(col_x, y, col_w, *h);
        render_timeline_item(
            state,
            item,
            markdown.as_deref(),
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
        // The pill sits in the gap the bottom inset keeps above the chrome.
        let pill = Rect::new(
            col_x + (col_w - pill_w) * 0.5,
            list_bounds.y + list_bounds.h - insets.bottom + 4.0,
            pill_w,
            26.0,
        );
        scene.fill_rect(pill, theme.color(mode, "well"), 13.0);
        scene.stroke_rect(pill, theme.color(mode, "sep"), 1.0, 13.0, false);
        let sm = type_metrics(geom.text_base, TypeStep::Sm);
        scene.text(
            pill.x + 14.0,
            pill.y + 4.0,
            "Jump to latest",
            theme.color(mode, "ink"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(pill_w - 34.0),
        );
        scene.icon(
            IconId::ArrowDown,
            Rect::new(pill.x + pill.w - 26.0, pill.y + 5.0, 16.0, 16.0),
            theme.color(mode, "ink"),
            ICON_STROKE,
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

fn reconcile_work_anchor(
    list: &mut VirtualListState,
    items: &[TimelineItem],
    metrics: &[VirtualItemMetrics],
) {
    if let Some(anchor) = &list.anchor_id {
        if let Some(metric) = metrics.iter().find(|metric| metric.id == *anchor) {
            if list.anchor_offset_in_item >= metric.height {
                list.anchor_offset_in_item = 0.0;
            }
        } else if let Some(id) = items.iter().find_map(|item| match item {
            TimelineItem::WorkGroup {
                id,
                steps,
                open: false,
                ..
            } if steps.contains(anchor) => Some(id),
            _ => None,
        }) {
            list.anchor_id = Some(id.clone());
            list.anchor_offset_in_item = 0.0;
        }
    }
}

fn timeline_item_id(item: &TimelineItem) -> String {
    match item {
        TimelineItem::User { node, .. } => format!("u-{}", node.id),
        TimelineItem::Reasoning { id, .. }
        | TimelineItem::Assistant { id, .. }
        | TimelineItem::ToolGroup { id, .. }
        | TimelineItem::WorkGroup { id, .. }
        | TimelineItem::Subtask { id, .. }
        | TimelineItem::Divider { id, .. }
        | TimelineItem::Compaction { id, .. }
        | TimelineItem::Shared { id, .. } => id.clone(),
        TimelineItem::WorkTool(entry) => format!("tg-{}", entry.call_node.id),
        TimelineItem::RunFooter { .. } => "run-footer".to_owned(),
        TimelineItem::Rollback { node_id } => format!("rb-{node_id}"),
        TimelineItem::Changes(changes) => changes.id(),
    }
}

fn build_timeline_items(state: &ClientState) -> Vec<TimelineItem> {
    let path = state.active_branch_path();
    let mut out = Vec::new();
    let mut seen_results = BTreeMap::<i64, &Node>::new();
    let mut subtask_results = BTreeMap::new();
    for node in &path {
        if matches!(
            node.kind,
            NodeKind::ToolResult | NodeKind::SkippedToolResult
        ) && let Some(call_id) = node.call_node_id
        {
            seen_results.insert(call_id, *node);
        }
        if let Some((branch, Some(status))) = subtask_branch(node) {
            subtask_results.insert(branch, status);
        }
    }

    let rolled_back = state.rolled_back_steps();
    let mut consumed_calls = BTreeSet::<i64>::new();
    let mut seen_subtasks = BTreeSet::new();
    let mut changes: Option<TurnChanges> = None;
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
        if matches!(node.kind, NodeKind::User | NodeKind::FileRollback) {
            if let Some(turn) = changes.take().filter(|turn| !turn.files.is_empty()) {
                out.push(TimelineItem::Changes(turn));
            }
            if node.kind == NodeKind::User {
                changes = Some(TurnChanges {
                    anchor: node.id,
                    tip: node.id,
                    files: BTreeMap::new(),
                });
            }
        } else if let Some(turn) = changes.as_mut() {
            turn.tip = node.id;
        }
        if matches!(node.kind, NodeKind::Config | NodeKind::Inject)
            && let Some((branch, _)) = subtask_branch(node)
        {
            if seen_subtasks.insert(branch) {
                out.push(TimelineItem::Subtask {
                    id: format!("subtask-{}", node.id),
                    branch: branch.to_owned(),
                    status: subtask_results
                        .get(branch)
                        .map(|status| (*status).to_owned()),
                });
            }
            idx += 1;
            continue;
        }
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
                    id: format!("thought-after-{}", node.parent_id.unwrap_or_default()),
                    parent: node.parent_id.unwrap_or_default(),
                    node_id: Some(node.id),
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
                    id: format!("answer-after-{}", answer_parent(&path[..idx], node.gen_id)),
                    reply: markdown::Reply::Node(node.id),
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
                if let Some(turn) = changes.as_mut() {
                    for entry in &entries {
                        turn.collect(entry);
                    }
                }
                let parallel = entries.len() > 1;
                out.push(TimelineItem::ToolGroup {
                    id: format!("tg-{}", node.id),
                    calls: entries,
                    parallel,
                });
            }
            NodeKind::ToolResult | NodeKind::SkippedToolResult => {}
            NodeKind::Compaction => {
                let meta = node.meta.as_ref();
                let before_tokens = meta.and_then(|m| m.get("before")).and_then(Value::as_u64);
                let covered_through = meta
                    .and_then(|m| m.get("covered_through"))
                    .and_then(Value::as_i64);
                let model = meta
                    .and_then(|m| m.get("model"))
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                out.push(TimelineItem::Compaction {
                    id: format!("handoff-{}", node.id),
                    node_id: node.id,
                    body: node.body.clone(),
                    before_tokens,
                    covered_through,
                    model,
                    open: state.expanded_compactions.contains(&node.id),
                });
            }
            NodeKind::Summary => {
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

    let active_run = state
        .active_branch_id()
        .and_then(|id| state.active_runs.get(id));
    if !active_run.is_some_and(|run| matches!(run.phase, RunPhase::Running | RunPhase::Parked))
        && let Some(turn) = changes.filter(|turn| !turn.files.is_empty())
    {
        out.push(TimelineItem::Changes(turn));
    }
    if let Some(run) = active_run {
        if !run.streaming_reasoning.is_empty() {
            let parent = path.last().map_or(0, |node| node.id);
            out.push(TimelineItem::Reasoning {
                id: format!("thought-after-{parent}"),
                parent,
                node_id: None,
                body: run.streaming_reasoning.clone(),
                streaming: run.phase == RunPhase::Running,
                open: !run.reasoning_collapsed,
            });
        }
        if !run.streaming_text.is_empty() {
            let body = match state.streaming_reveal_bytes {
                Some(limit) if limit < run.streaming_text.len() => {
                    let mut end = limit;
                    while end > 0 && !run.streaming_text.is_char_boundary(end) {
                        end -= 1;
                    }
                    run.streaming_text[..end].to_owned()
                }
                _ => run.streaming_text.clone(),
            };
            out.push(TimelineItem::Assistant {
                id: format!(
                    "answer-after-{}",
                    answer_parent(&path, path.last().and_then(|node| node.gen_id))
                ),
                reply: markdown::Reply::Run(run.run_id, run.epoch),
                body,
                streaming: run.phase == RunPhase::Running,
                interrupted: run.phase == RunPhase::Interrupted,
                edited_original: None,
            });
        }
        if matches!(
            run.phase,
            RunPhase::Running
                | RunPhase::Parked
                | RunPhase::Aborted
                | RunPhase::Interrupted
                | RunPhase::Failed
        ) {
            let tool = state
                .execs
                .values()
                .rev()
                .find(|entry| {
                    entry.record.run_id == run.run_id
                        && matches!(
                            entry.record.status,
                            ExecStatus::Approved | ExecStatus::Intent
                        )
                })
                .map(|entry| {
                    let arg = entry
                        .record
                        .final_args
                        .as_ref()
                        .and_then(|args| args.get("command").or_else(|| args.get("path")))
                        .and_then(Value::as_str)
                        .unwrap_or(&entry.tool_name);
                    truncate_middle(arg, 48)
                });
            out.push(TimelineItem::RunFooter {
                elapsed_s: run.elapsed_s,
                tool,
                phase: run.phase,
            });
        }
    }

    group_work(state, out)
}

fn answer_parent(path: &[&Node], generation: Option<i64>) -> i64 {
    let mut prior = path.iter().rev().copied();
    prior
        .find(|node| node.kind != NodeKind::Reasoning || node.gen_id != generation)
        .map_or(0, |node| node.id)
}

fn subtask_branch(node: &Node) -> Option<(&str, Option<&str>)> {
    let meta = node.meta.as_ref()?;
    let branch = meta.get("subtask_branch")?.as_str()?;
    Some((branch, meta.get("status").and_then(Value::as_str)))
}

fn compact_work_tool(state: &ClientState, entry: &ToolEntry) -> bool {
    !entry.skipped
        && entry.parallel_status == ParallelCallBranchStatus::SettledOnActive
        && entry.overlay.as_ref().is_some_and(|overlay| {
            let read = overlay.tool_name == "read" && overlay.record.class == ExecClass::Read;
            let history = overlay.tool_name == "history";
            let readonly_shell = overlay.tool_name == "bash"
                && overlay.ui_details.get("policy").and_then(Value::as_str) == Some("read-only");
            (read || history || readonly_shell)
                && overlay.record.status == ExecStatus::Done
                && !overlay.is_error
                && !overlay.needs_approval
                && !overlay.interrupted
                && overlay.sandbox_blocked.is_none()
                && overlay.sandbox_failure.is_none()
                && overlay.denial_reason.is_none()
                && overlay.sandbox_details.is_none()
                && (history
                    || state
                        .resolve_tool_card_spec(&overlay.tool_name)
                        .is_some_and(|spec| spec.origin == vf_harness_proto::ext::Origin::Core))
        })
}

fn group_work(state: &ClientState, items: Vec<TimelineItem>) -> Vec<TimelineItem> {
    let mut out = Vec::with_capacity(items.len());
    let mut steps = Vec::new();
    let last_user = items
        .iter()
        .rposition(|item| matches!(item, TimelineItem::User { .. }));
    let mut current = last_user.is_none();

    for (index, item) in items.into_iter().enumerate() {
        match item {
            item @ TimelineItem::Reasoning { .. } => steps.push(item),
            TimelineItem::ToolGroup {
                calls, parallel, ..
            } => {
                let mut cards = Vec::new();
                for entry in calls {
                    if compact_work_tool(state, &entry) {
                        push_tool_cards(&mut out, &mut cards, parallel);
                        steps.push(TimelineItem::WorkTool(entry));
                    } else {
                        push_work_group(state, &mut out, &mut steps, current);
                        cards.push(entry);
                    }
                }
                push_tool_cards(&mut out, &mut cards, parallel);
            }
            item => {
                push_work_group(state, &mut out, &mut steps, current);
                out.push(item);
                current |= last_user == Some(index);
            }
        }
    }
    push_work_group(state, &mut out, &mut steps, current);
    out
}

fn push_tool_cards(out: &mut Vec<TimelineItem>, calls: &mut Vec<ToolEntry>, parallel: bool) {
    if let Some(first) = calls.first() {
        out.push(TimelineItem::ToolGroup {
            id: format!("tg-{}", first.call_node.id),
            parallel: parallel && calls.len() > 1,
            calls: std::mem::take(calls),
        });
    }
}

fn push_work_group(
    state: &ClientState,
    out: &mut Vec<TimelineItem>,
    steps: &mut Vec<TimelineItem>,
    current: bool,
) {
    let anchor = match steps.first() {
        Some(TimelineItem::Reasoning { parent, .. }) => *parent,
        Some(TimelineItem::WorkTool(entry)) => entry.call_node.parent_id.unwrap_or_default(),
        _ => return,
    };
    // The existing disclosure action flips a client-local bool. The current turn and a
    // past turn have separate overrides, so a new turn can fold the old one in the same frame.
    let toggle = if current { !anchor } else { anchor };
    let open = current
        ^ state
            .reasoning_expand_overrides
            .get(&toggle)
            .copied()
            .unwrap_or(false);
    let mut reads = BTreeSet::new();
    let mut commands = 0;
    for step in steps.iter() {
        if let TimelineItem::WorkTool(entry) = step {
            if entry
                .overlay
                .as_ref()
                .is_some_and(|overlay| overlay.tool_name == "read")
            {
                reads.insert(primary_arg_summary(entry));
            } else {
                commands += 1;
            }
        }
    }
    let mut summary = Vec::new();
    if !reads.is_empty() {
        summary.push(format!(
            "Read {} {}",
            reads.len(),
            if reads.len() == 1 { "file" } else { "files" }
        ));
    }
    if commands != 0 {
        summary.push(format!(
            "Ran {commands} {}",
            if commands == 1 { "command" } else { "commands" }
        ));
    }
    out.push(TimelineItem::WorkGroup {
        id: format!("work-after-{anchor}"),
        toggle,
        summary: if summary.is_empty() {
            "Work".to_owned()
        } else {
            summary.join("    ")
        },
        steps: steps.iter().map(timeline_item_id).collect(),
        open,
    });
    if open {
        out.append(steps);
    } else {
        steps.clear();
    }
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

    if !raw_on
        && let Some(ov) = &mut overlay
        && ov.tool_name == "bash"
        && ov.is_error
        && state
            .resolve_tool_card_spec("bash")
            .is_some_and(|spec| spec.origin == vf_harness_proto::ext::Origin::Core)
        && let Some(details) = ov.ui_details.as_object_mut()
    {
        for stream in ["stdout", "stderr"] {
            if let Some(value) = details.get_mut(stream)
                && let Some(text) = value.as_str()
            {
                let skip = text.lines().count().saturating_sub(6);
                if skip > 0 {
                    *value = Value::String(text.lines().skip(skip).collect::<Vec<_>>().join("\n"));
                }
            }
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
    markdown: Option<&markdown::Markdown>,
) -> f32 {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let prose = type_metrics(geom.text_base, TypeStep::Body);
    let sm = type_metrics(geom.text_base, TypeStep::Sm);

    match item {
        TimelineItem::User { node, .. } => {
            let max_bubble_w = (width * 0.80).clamp(120.0, width);
            let inner_w = (max_bubble_w - 28.0).max(60.0);
            let lines = measurer.wrap_lines(&node.body, inner_w, prose.size, false);
            let bubble_h = 16.0 + (lines.len().max(1) as f32) * prose.line_height;
            bubble_h + 24.0 + u
        }
        TimelineItem::Reasoning { body, open, .. } => {
            if *open {
                let lines = measurer.wrap_lines(body, (width - 6.0 * u).max(1.0), sm.size, false);
                DISCLOSURE_HEIGHT + lines.len().max(1) as f32 * sm.line_height + u
            } else {
                DISCLOSURE_HEIGHT
            }
        }
        TimelineItem::Assistant {
            interrupted,
            edited_original,
            ..
        } => {
            markdown.expect("assistant layout").height
                + 2.0 * u
                + 18.0 * f32::from(u8::from(*interrupted) + u8::from(edited_original.is_some()))
        }
        TimelineItem::WorkGroup { .. } => WORK_ROW_HEIGHT,
        TimelineItem::WorkTool(entry) if entry.raw_on => {
            measure_tool_entry(
                state,
                entry,
                (width - 4.0 * u).max(1.0),
                slot_height,
                theme,
                measurer,
            ) + 2.0 * u
        }
        TimelineItem::WorkTool(_) | TimelineItem::Subtask { .. } => WORK_ROW_HEIGHT,
        TimelineItem::ToolGroup {
            calls, parallel, ..
        } => {
            let cards: f32 = calls
                .iter()
                .map(|entry| {
                    measure_tool_entry(state, entry, width - 2.0 * u, slot_height, theme, measurer)
                })
                .sum();
            cards
                + if *parallel {
                    28.0 + (calls.len() + 1) as f32 * u
                } else {
                    0.0
                }
        }
        TimelineItem::Divider { .. } | TimelineItem::Shared { .. } => 24.0,
        TimelineItem::Compaction { body, open, .. } => {
            if *open && !body.trim().is_empty() {
                let sm = type_metrics(theme.geometry().text_base, TypeStep::Sm);
                let lines = measurer.wrap_lines(body, (width - 24.0).max(40.0), sm.size, false);
                36.0 + (lines.len() as f32) * sm.line_height + 16.0
            } else {
                36.0
            }
        }
        TimelineItem::RunFooter { .. } => 28.0,
        TimelineItem::Changes(changes) => {
            measure_turn_changes(state, changes, width, slot_height, theme, measurer)
        }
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

fn session_image_sizes<'a>(
    nodes: &'a BTreeMap<i64, Node>,
    session: &str,
) -> markdown::SessionImages<'a> {
    let mut sizes: markdown::SessionImages<'_> = BTreeMap::new();
    for blob in nodes
        .values()
        .filter(|node| node.session_uid == session)
        .flat_map(|node| &node.blobs)
        .filter(|blob| {
            matches!(
                blob.mime.as_str(),
                "image/png" | "image/jpeg" | "image/webp" | "image/gif"
            )
        })
    {
        let size = blob
            .image_size
            .filter(|[width, height]| *width > 0 && *height > 0);
        sizes
            .entry(blob.content_hash.as_str())
            .and_modify(|previous| *previous = previous.or(size))
            .or_insert(size);
    }
    sizes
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
    let header_h = tool_header_height(entry);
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
            &tool_card_local(entry, reg.origin),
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
    markdown: Option<&markdown::Markdown>,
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
    let prose = type_metrics(geom.text_base, TypeStep::Body);
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);

    match item {
        TimelineItem::User { node, fork_info } => {
            let max_bubble_w = (bounds.w * 0.80).clamp(120.0, bounds.w);
            let inner_w = (max_bubble_w - 28.0).max(60.0);
            let lines = measurer.wrap_lines(&node.body, inner_w, prose.size, false);
            let widest_line = lines
                .iter()
                .map(|line| measurer.measure_width(line, prose.size, false))
                .fold(0.0_f32, f32::max);
            let bubble_w = (widest_line + 28.0).clamp(48.0, max_bubble_w);
            let bubble_h = 16.0 + (lines.len().max(1) as f32) * prose.line_height;
            let bubble_x = bounds.x + bounds.w - bubble_w;
            let bubble_rect = Rect::new(bubble_x, bounds.y, bubble_w, bubble_h);
            scene.fill_rect(bubble_rect, theme.color(mode, "bubble"), 18.0);
            if focused_node_id == Some(node.id) {
                scene.stroke_rect(
                    bubble_rect.inset(-1.5, -1.5),
                    theme.color(mode, "accent"),
                    1.5,
                    19.5,
                    false,
                );
            }
            for (idx, line) in lines.iter().enumerate() {
                scene.text(
                    bubble_rect.x + 14.0,
                    bubble_rect.y + 8.0 + (idx as f32) * prose.line_height,
                    line,
                    theme.color(mode, "ink"),
                    prose.size,
                    prose.line_height,
                    false,
                    FontWeight::Regular,
                    false,
                    Some((bubble_w - 28.0).max(1.0)),
                );
            }
            let meta_y = bubble_rect.y + bubble_rect.h + 4.0;
            let mut right_edge = bounds.x + bounds.w - 4.0;
            if state.can_fork_edit() && !approval_open && !popover_inert {
                let edit_label = "Fork and edit";
                let edit_w = (measurer.measure_width(edit_label, xs.size, false) + 12.0).max(76.0);
                let edit_x = (right_edge - edit_w).max(bounds.x);
                if edit_x + edit_w <= right_edge + 1.0 {
                    let edit_rect = Rect::new(edit_x, meta_y, edit_w, 20.0);
                    scene.text(
                        edit_rect.x + 6.0,
                        edit_rect.y + (edit_rect.h - xs.line_height) * 0.5,
                        edit_label,
                        theme.color(mode, "ink-3"),
                        xs.size,
                        xs.line_height,
                        false,
                        FontWeight::Medium,
                        false,
                        Some((edit_rect.w - 8.0).max(1.0)),
                    );
                    scene.push_hit(HitRegion {
                        id: format!("transcript:edit_user:{}", node.id),
                        rect: edit_rect,
                        cursor: CursorKind::Pointer,
                        action: "transcript:edit_user".to_owned(),
                        payload: node.id.to_string(),
                    });
                    right_edge = edit_x - 8.0;
                }
            }
            if let Some((pos, total, _)) = fork_info {
                let pointer_label = format!("< {pos} / {total} >");
                let pw = 96.0;
                let px = (right_edge - pw).max(bounds.x);
                scene.text(
                    px,
                    meta_y + (20.0 - xs.line_height) * 0.5,
                    pointer_label,
                    theme.color(mode, "accent-ink"),
                    xs.size,
                    xs.line_height,
                    true,
                    FontWeight::Medium,
                    false,
                    Some(pw),
                );
                scene.push_hit(HitRegion {
                    id: format!("fork_prev:{}", node.id),
                    rect: Rect::new(px, meta_y, 32.0, 20.0),
                    cursor: CursorKind::Pointer,
                    action: "transcript:fork_prev".to_owned(),
                    payload: node.id.to_string(),
                });
                scene.push_hit(HitRegion {
                    id: format!("fork_next:{}", node.id),
                    rect: Rect::new(px + 64.0, meta_y, 32.0, 20.0),
                    cursor: CursorKind::Pointer,
                    action: "transcript:fork_next".to_owned(),
                    payload: node.id.to_string(),
                });
            }
        }
        TimelineItem::Reasoning {
            id,
            node_id,
            body,
            streaming,
            open,
            ..
        } => {
            let ink = theme.color(mode, "ink-3");
            let icon = if *open {
                IconId::ChevDown
            } else {
                IconId::ChevRight
            };
            scene.icon(
                icon,
                Rect::new(bounds.x + 3.0 * u, bounds.y + 5.0, 16.0, 16.0),
                ink,
                ICON_STROKE,
            );
            scene.text(
                bounds.x + 3.0 * u + 20.0,
                bounds.y + (DISCLOSURE_HEIGHT - sm.line_height) * 0.5,
                "Thinking",
                ink,
                sm.size,
                sm.line_height,
                false,
                FontWeight::Medium,
                *streaming,
                Some((bounds.w - 6.0 * u - 20.0).max(0.0)),
            );
            if let Some(node_id) = node_id {
                scene.push_hit(HitRegion {
                    id: format!("reason_toggle:{id}"),
                    rect: Rect::new(bounds.x, bounds.y, bounds.w, DISCLOSURE_HEIGHT),
                    cursor: CursorKind::Pointer,
                    action: "transcript:toggle_reasoning".to_owned(),
                    payload: format!("reason-{node_id}"),
                });
            }
            if *open {
                let width = (bounds.w - 6.0 * u).max(1.0);
                let lines = measurer.wrap_lines(body, width, sm.size, false);
                for (idx, line) in lines.iter().enumerate() {
                    let y = bounds.y + DISCLOSURE_HEIGHT + idx as f32 * sm.line_height;
                    if y + sm.line_height <= 0.0 || y >= scene.viewport_height() {
                        continue;
                    }
                    scene.text(
                        bounds.x + 3.0 * u,
                        y,
                        line,
                        ink,
                        sm.size,
                        sm.line_height,
                        false,
                        FontWeight::Regular,
                        true,
                        Some(width),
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
            let md = markdown.expect("assistant layout");
            md.paint(
                bounds,
                markdown::Style {
                    theme,
                    mode,
                    measurer,
                },
                (!approval_open && !popover_inert).then_some(action_sink),
                scene,
            );
            if *streaming
                && let Some(alpha) = state.streaming_caret_alpha
                && alpha > 0.01
            {
                let last_line = body.lines().last().unwrap_or("");
                let last_wrapped = measurer.wrap_lines(last_line, bounds.w, prose.size, false);
                let tail = last_wrapped.last().map(String::as_str).unwrap_or("");
                let tail_w = measurer.measure_width(tail, prose.size, false);
                let cx = (bounds.x + tail_w + 2.0).min(bounds.x + bounds.w - 2.0);
                let caret_h = (prose.size + 2.0).min(prose.line_height);
                let cy = (bounds.y + md.height - prose.line_height
                    + (prose.line_height - caret_h) * 0.5)
                    .max(bounds.y);
                scene.fill_rect(
                    Rect::new(cx, cy, 2.0, caret_h),
                    theme.color(mode, "accent").faded(alpha),
                    1.0,
                );
            }
            if *interrupted {
                scene.text(
                    bounds.x,
                    bounds.y + bounds.h
                        - if edited_original.is_some() {
                            36.0
                        } else {
                            18.0
                        },
                    "Interrupted",
                    theme.color(mode, "warn"),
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
                    theme.color(mode, "ink-3"),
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
                scene.stroke_rect(
                    bounds,
                    theme.color(mode, "sep"),
                    1.0,
                    geom.radius_card,
                    false,
                );
                scene.text(
                    bounds.x + 3.0 * u,
                    cy + 5.0,
                    format!("Tool calls  {} parallel", calls.len()),
                    theme.color(mode, "ink-3"),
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
        TimelineItem::WorkGroup {
            id,
            toggle,
            summary,
            open,
            ..
        } => {
            let icon = if *open {
                IconId::ChevDown
            } else {
                IconId::ChevRight
            };
            let ink = theme.color(mode, "ink-3");
            scene.icon(
                icon,
                Rect::new(bounds.x + 3.0 * u, bounds.y + 11.0, 16.0, 16.0),
                ink,
                ICON_STROKE,
            );
            crate::ui::label(
                scene,
                bounds.x + 3.0 * u + 20.0,
                bounds.y + (bounds.h - sm.line_height) * 0.5,
                summary,
                ink,
                sm,
                FontWeight::Medium,
                bounds.w - 6.0 * u - 20.0,
            );
            scene.push_hit(HitRegion {
                id: format!("work_toggle:{id}"),
                rect: bounds,
                cursor: CursorKind::Pointer,
                action: "transcript:toggle_reasoning".to_owned(),
                payload: format!("reason-{toggle}"),
            });
        }
        TimelineItem::WorkTool(entry) => {
            let focused = focused_node_id == Some(entry.call_node.id);
            if entry.raw_on {
                let card = Rect::new(
                    bounds.x + 2.0 * u,
                    bounds.y,
                    (bounds.w - 4.0 * u).max(1.0),
                    bounds.h - 2.0 * u,
                );
                render_tool_card(
                    state,
                    entry,
                    focused,
                    card_focus_item.filter(|_| focused),
                    card,
                    slot_height,
                    theme,
                    mode,
                    measurer,
                    approval_open,
                    popover_inert,
                    action_sink,
                    scene,
                );
            } else {
                render_work_tool(
                    state,
                    entry,
                    focused,
                    bounds,
                    theme,
                    mode,
                    measurer,
                    action_sink,
                    scene,
                );
            }
        }
        TimelineItem::Subtask { branch, status, .. } => {
            let (icon, label, tone) = match status.as_deref() {
                Some("done") => (IconId::Check, "Subtask completed", "ok"),
                Some(_) => (IconId::Warning, "Subtask stopped", "warn"),
                None => (IconId::Branch, "Subtask", "ink-3"),
            };
            let y = bounds.y + (bounds.h - sm.line_height) * 0.5;
            scene.icon(
                icon,
                Rect::new(bounds.x, bounds.y + 11.0, 16.0, 16.0),
                theme.color(mode, tone),
                ICON_STROKE,
            );
            let can_open = state.branches.contains_key(branch);
            let w = crate::ui::button_width(measurer, "Open branch", sm, u);
            crate::ui::label(
                scene,
                bounds.x + 22.0,
                y,
                label,
                theme.color(mode, "ink"),
                sm,
                FontWeight::Medium,
                if can_open {
                    bounds.w - w - 30.0
                } else {
                    bounds.w - 22.0
                },
            );
            if can_open {
                let button = Rect::new(bounds.x + bounds.w - w, bounds.y + 5.0, w, 28.0);
                crate::ui::button(
                    scene,
                    theme,
                    mode,
                    button,
                    "Open branch",
                    sm,
                    crate::ui::ButtonKind::Ghost,
                    false,
                    false,
                );
                crate::ui::hit(scene, button, "tree:checkout", branch);
            }
        }
        TimelineItem::Divider { label, .. } => {
            scene.line(
                bounds.x,
                bounds.y + 12.0,
                bounds.x + bounds.w,
                bounds.y + 12.0,
                theme.color(mode, "sep"),
                1.0,
            );
            scene.fill_rect(
                Rect::new(
                    bounds.x + 12.0,
                    bounds.y + 2.0,
                    measurer.measure_width(label, xs.size, false) + 12.0,
                    18.0,
                ),
                theme.color(mode, "paper"),
                0.0,
            );
            scene.text(
                bounds.x + 18.0,
                bounds.y + 3.0,
                label,
                theme.color(mode, "ink-3"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Regular,
                false,
                Some((bounds.w - 36.0).max(0.0)),
            );
        }
        TimelineItem::Compaction {
            node_id,
            body,
            before_tokens,
            covered_through,
            model,
            open,
            ..
        } => {
            scene.fill_rect(bounds, theme.color(mode, "well"), geom.radius_block);
            scene.stroke_rect(
                bounds,
                theme.color(mode, "sep"),
                1.0,
                geom.radius_block,
                false,
            );
            let header_y = bounds.y + 8.0;
            scene.icon(
                IconId::Branch,
                Rect::new(bounds.x + 10.0, header_y + 2.0, 14.0, 14.0),
                theme.color(mode, "accent"),
                1.5,
            );
            let mut summary_parts = vec!["Handoff checkpoint".to_owned()];
            if let Some(before) = before_tokens {
                summary_parts.push(format!(
                    "{} before",
                    crate::composer::format_tokens(*before)
                ));
            }
            if let Some(through) = covered_through {
                summary_parts.push(format!("through #{through}"));
            }
            if let Some(m) = model.as_deref().filter(|m| !m.is_empty()) {
                summary_parts.push(m.to_owned());
            }
            let summary = summary_parts.join(" · ");
            let has_body = !body.trim().is_empty();
            let toggle_w = if has_body { 72.0 } else { 0.0 };
            scene.text(
                bounds.x + 30.0,
                header_y,
                summary,
                theme.color(mode, "ink-2"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some((bounds.w - 42.0 - toggle_w).max(40.0)),
            );
            if has_body && !popover_inert {
                let toggle_label = if *open { "Hide note" } else { "Show note" };
                let tr = Rect::new(
                    bounds.x + bounds.w - toggle_w - 6.0,
                    bounds.y + 6.0,
                    toggle_w,
                    22.0,
                );
                let tw = measurer.measure_width(toggle_label, xs.size, false);
                scene.text(
                    tr.x + ((tr.w - tw) * 0.5).max(4.0),
                    tr.y + (tr.h - xs.line_height) * 0.5,
                    toggle_label,
                    theme.color(mode, "accent"),
                    xs.size,
                    xs.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    Some(tr.w - 4.0),
                );
                scene.push_hit(HitRegion {
                    id: format!("transcript:toggle_compaction:{node_id}"),
                    rect: tr,
                    cursor: CursorKind::Pointer,
                    action: "transcript:toggle_compaction".to_owned(),
                    payload: node_id.to_string(),
                });
            }
            if *open && has_body {
                let sep_y = bounds.y + 34.0;
                scene.line(
                    bounds.x + 12.0,
                    sep_y,
                    bounds.x + bounds.w - 12.0,
                    sep_y,
                    theme.color(mode, "sep"),
                    1.0,
                );
                let lines = measurer.wrap_lines(body, (bounds.w - 24.0).max(40.0), sm.size, false);
                for (idx, line) in lines.iter().enumerate() {
                    scene.text(
                        bounds.x + 12.0,
                        sep_y + 8.0 + (idx as f32) * sm.line_height,
                        line,
                        theme.color(mode, "ink"),
                        sm.size,
                        sm.line_height,
                        false,
                        FontWeight::Regular,
                        false,
                        Some((bounds.w - 24.0).max(40.0)),
                    );
                }
            }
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
                theme.color(mode, "ink-3"),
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
                theme.color(mode, "ink-3"),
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
                    theme.color(mode, "ink-3"),
                    xs.size,
                    xs.line_height,
                    false,
                    FontWeight::Regular,
                    false,
                    Some(bounds.w),
                );
            }
        }
        TimelineItem::Changes(changes) => {
            render_turn_changes(
                state,
                changes,
                bounds,
                slot_height,
                theme,
                mode,
                measurer,
                approval_open,
                popover_inert,
                action_sink,
                scene,
            );
        }
        TimelineItem::RunFooter {
            elapsed_s,
            tool,
            phase,
        } => {
            let (icon, text, color) = match phase {
                RunPhase::Parked => return,
                RunPhase::Running => (
                    IconId::Clock,
                    tool.as_ref().map_or_else(
                        || format!("Running  {elapsed_s} s"),
                        |tool| format!("Running {tool}  {elapsed_s} s"),
                    ),
                    theme.color(mode, "ink-3"),
                ),
                RunPhase::Failed => (
                    IconId::Warning,
                    "Run failed".to_owned(),
                    theme.color(mode, "err"),
                ),
                _ => (
                    IconId::Stop,
                    "Stopped".to_owned(),
                    theme.color(mode, "ink-3"),
                ),
            };
            scene.icon(
                icon,
                Rect::new(bounds.x, bounds.y + 6.0, 16.0, 16.0),
                color,
                ICON_STROKE,
            );
            crate::ui::label(
                scene,
                bounds.x + 22.0,
                bounds.y + (bounds.h - sm.line_height) * 0.5,
                text,
                color,
                sm,
                FontWeight::Medium,
                bounds.w - 22.0,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_work_tool(
    state: &ClientState,
    entry: &ToolEntry,
    focused: bool,
    bounds: Rect,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    action_sink: &mut Vec<ViewButtonAction>,
    scene: &mut SceneBuilder,
) {
    let Some(overlay) = &entry.overlay else {
        return;
    };
    let geom = theme.geometry();
    let u = geom.space_unit;
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let code = type_metrics(geom.text_base, TypeStep::Code);
    let ink = theme.color(mode, "ink");
    let muted = theme.color(mode, "ink-3");
    let row = Rect::new(
        bounds.x + 2.0 * u,
        bounds.y,
        (bounds.w - 4.0 * u).max(0.0),
        bounds.h,
    );
    if focused {
        scene.stroke_rect(
            row,
            theme.color(mode, "accent"),
            1.0,
            geom.radius_card,
            false,
        );
    }
    let call_id = entry.call_node.id.to_string();
    scene.push_hit(HitRegion {
        id: format!("card:focus:{call_id}"),
        rect: row,
        cursor: CursorKind::Default,
        action: "card:focus".to_owned(),
        payload: call_id.clone(),
    });
    let read = overlay.tool_name == "read" || overlay.tool_name == "history";
    scene.icon(
        if read { IconId::File } else { IconId::Terminal },
        Rect::new(row.x + u, row.y + 11.0, 16.0, 16.0),
        muted,
        ICON_STROKE,
    );
    let tool_x = row.x + u + 20.0;
    let arg = primary_arg_summary(entry);
    let runs = [
        TextRun {
            text: &overlay.tool_name,
            metrics: sm,
            weight: FontWeight::Medium,
            color: ink,
            background: None,
        },
        TextRun {
            text: &arg,
            metrics: code,
            weight: FontWeight::Regular,
            color: ink,
            background: None,
        },
    ];
    let mut line = wrap_text_runs(measurer, &runs, f32::INFINITY).remove(0);
    line.runs[0].width += 2.0 * u;
    let arg_x = tool_x + line.runs[0].width;
    let label_y = row.y + (row.h - sm.line_height) * 0.5;

    let raw_w = crate::ui::button_width(measurer, "Raw", sm, u);
    let raw = Rect::new(row.x + row.w - raw_w, row.y + 7.0, raw_w, 24.0);
    crate::ui::button(
        scene,
        theme,
        mode,
        raw,
        "Raw",
        sm,
        crate::ui::ButtonKind::Ghost,
        false,
        false,
    );
    crate::ui::hit(scene, raw, "card:toggle_raw", call_id);
    let done_w = measurer.measure_width("Done", sm.size, false) + 22.0;
    let done_x = raw.x - done_w - u;
    scene.icon(
        IconId::Check,
        Rect::new(done_x, row.y + 11.0, 16.0, 16.0),
        theme.color(mode, "ok"),
        ICON_STROKE,
    );
    crate::ui::label(
        scene,
        done_x + 20.0,
        label_y,
        "Done",
        muted,
        sm,
        FontWeight::Regular,
        done_w - 20.0,
    );

    let mut arg_right = done_x - 2.0 * u;
    let line_range = read.then(|| read_range_label(state, overlay)).flatten();
    let duration = overlay.duration_ms.map(|ms| {
        if ms < 1000 {
            format!("{ms} ms")
        } else {
            format!("{:.1} s", ms as f64 / 1000.0)
        }
    });
    for (detail, min_arg_width) in [(line_range, 8.0 * u), (duration, 112.0)] {
        let Some(detail) = detail else { continue };
        let w = measurer.measure_width(&detail, sm.size, false);
        if arg_right - arg_x > w + min_arg_width {
            arg_right -= w;
            crate::ui::label(
                scene,
                arg_right,
                label_y,
                detail,
                muted,
                sm,
                FontWeight::Regular,
                w + 1.0,
            );
            arg_right -= 2.0 * u;
        }
    }
    let arg_w = (arg_right - arg_x).max(0.0);
    scene.push_clip(Rect::new(
        tool_x,
        row.y,
        (arg_right - tool_x).max(0.0),
        row.h,
    ));
    scene.text_run_line(tool_x, row.y + (row.h - line.height) * 0.5, &line);
    scene.pop_clip();
    if read && overlay.ui_details.get("path").is_some_and(Value::is_string) {
        let index = action_sink.len();
        action_sink.push(ViewButtonAction {
            instance_id: format!("tool-{}", entry.call_node.id),
            action: ViewAction::Open {
                target_kind: OpenTarget::File,
                target_expr: "$doc.path".to_owned(),
            },
            doc: overlay.ui_details.clone(),
            local: entry.local_state.clone(),
            item: None,
        });
        crate::ui::hit(
            scene,
            Rect::new(arg_x, row.y + 7.0, arg_w, 24.0),
            "view:button",
            index.to_string(),
        );
    }
}

fn read_range_label(state: &ClientState, overlay: &ExecOverlay) -> Option<String> {
    // Use the built-in read card's template so both views format the range the same way.
    let spec = &state.builtins.tool_card("read")?.spec;
    let ViewNode::Col { children, .. } = &spec.root else {
        return None;
    };
    let ViewNode::Row { children, .. } = children.first()? else {
        return None;
    };
    let template = children.iter().find_map(|node| match node {
        ViewNode::Badge {
            label, when: None, ..
        } => Some(label.as_str()),
        _ => None,
    })?;
    eval_template(
        template,
        &EvalContext {
            doc: &overlay.ui_details,
            local: &Value::Null,
            item: None,
        },
        &EvalBudget::default(),
    )
    .ok()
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

    scene.fill_rect(bounds, theme.color(mode, "card"), geom.radius_card);
    let outline_col = if focused {
        theme.color(mode, "accent")
    } else {
        theme.color(mode, "sep")
    };
    scene.stroke_rect(bounds, outline_col, 1.0, geom.radius_card, false);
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
    let header_h = tool_header_height(entry);
    let file = header_file(entry);
    scene.line(
        hdr.x + 2.0,
        hdr.y + header_h - 0.5,
        hdr.x + hdr.w - 2.0,
        hdr.y + header_h - 0.5,
        theme.color(mode, "sep"),
        1.0,
    );

    let tool_name = entry
        .overlay
        .as_ref()
        .map_or("tool", |o| o.tool_name.as_str());
    let raw_w = 46.0;
    let raw_rect = Rect::new(hdr.x + hdr.w - raw_w - 2.0 * u, hdr.y + 6.0, raw_w, 20.0);
    if entry.raw_on {
        scene.fill_rect(
            raw_rect,
            theme.color(mode, "bubble"),
            geom.capsule(raw_rect.h),
        );
        scene.stroke_rect(
            raw_rect,
            theme.color(mode, "accent"),
            1.0,
            geom.capsule(raw_rect.h),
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
            theme.color(mode, "accent"),
            1.5,
            geom.capsule(raw_rect.h + 2.0),
            false,
        );
    }
    let raw_fg = if entry.raw_on {
        theme.color(mode, "accent-ink")
    } else {
        theme.color(mode, "ink-3")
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
            SandboxDecisionState::KeptDenied => Some(("Kept denied", theme.color(mode, "ink-3"))),
            SandboxDecisionState::AllowedOnce => Some(("Allowed once", theme.color(mode, "deny"))),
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
        scene.stroke_rect(brect, theme.color(mode, "ink-3"), 1.0, 10.0, false);
        scene.text(
            brect.x + 1.5 * u,
            brect.y + 2.0,
            txt,
            theme.color(mode, "ink-3"),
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
            theme.color(mode, "accent"),
            0.0,
        );
        scene.text(
            brect.x + 18.0,
            brect.y + 2.0,
            txt,
            theme.color(mode, "ink-3"),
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
    if fs_write && !entry.inspector && file.is_none() {
        let more = Rect::new(left_of_capsule_x - 28.0, hdr.y + 4.0, 24.0, 24.0);
        menu_anchor = Some(more);
        scene.text(
            more.x + 4.0,
            more.y + 3.0,
            "...",
            theme.color(mode, "ink-3"),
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
    let left = hdr.x + 3.0 * u;
    let right = hdr.x + hdr.w - 3.0 * u;
    let rollback = file.map(|_| {
        let text = "Roll back…";
        let w = button_width(measurer, text, sm, u);
        let rect = Rect::new(right - w, hdr.y + 36.0, w, 24.0);
        button(
            scene,
            theme,
            mode,
            rect,
            text,
            sm,
            ButtonKind::Secondary,
            false,
            false,
        );
        hit(scene, rect, "rollback:open", entry.call_node.id.to_string());
        rect
    });
    let mut file_right = rollback.map_or(right, |rect| rect.x - u);
    if !is_sandbox_failure
        && let Some(actions_spec) = state.resolve_tool_card_actions_spec(tool_name).cloned()
        && let Some(ov) = &entry.overlay
    {
        let act_rect = if file.is_some() {
            let rect = Rect::new(file_right - 96.0, hdr.y + 36.0, 96.0, 24.0);
            file_right = rect.x - u;
            rect
        } else {
            let rect = Rect::new(left_of_capsule_x - 104.0, hdr.y + 4.0, 96.0, 24.0);
            left_of_capsule_x = rect.x;
            rect
        };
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
    let title = if file.is_some() {
        tool_name.to_owned()
    } else {
        format!("{tool_name}  {}", primary_arg_summary(entry))
    };
    let title_x = if file.is_some() {
        let icon = if tool_name == "edit" {
            IconId::Pencil
        } else {
            IconId::FilePlus
        };
        scene.icon(
            icon,
            Rect::new(left, hdr.y + 8.0, 16.0, 16.0),
            theme.color(mode, "ink-3"),
            ICON_STROKE,
        );
        left + 16.0 + u
    } else {
        left
    };
    fitted_label(
        scene,
        measurer,
        Rect::new(title_x, hdr.y, left_of_capsule_x - title_x - u, hdr.h),
        TextRun {
            text: &title,
            metrics: sm,
            weight: FontWeight::Medium,
            color: theme.color(mode, "ink"),
            background: None,
        },
    );
    if let Some((overlay, path)) = file {
        let row = Rect::new(left, hdr.y + 36.0, file_right - left, 24.0);
        let path_end = change_counts(&overlay.ui_details).map_or(file_right, |(added, removed)| {
            paint_change_counts(scene, measurer, row, code_tm, added, removed, theme, mode)
        });
        let path_rect = Rect::new(left, row.y, (path_end - left - u).max(0.0), row.h);
        fitted_label(
            scene,
            measurer,
            path_rect,
            TextRun {
                text: path,
                metrics: code_tm,
                weight: FontWeight::Regular,
                color: theme.color(mode, "ink"),
                background: None,
            },
        );
        if path_rect.w > 0.0 {
            hit(
                scene,
                path_rect,
                "view:button",
                action_sink.len().to_string(),
            );
            action_sink.push(ViewButtonAction {
                instance_id: format!("tool-{}", entry.call_node.id),
                action: ViewAction::Open {
                    target_kind: OpenTarget::File,
                    target_expr: "$doc.path".to_owned(),
                },
                doc: json!({"path": path}),
                local: Value::Null,
                item: None,
            });
        }
    }

    let body_rect = Rect::new(
        bounds.x + 3.0 * u,
        bounds.y + header_h + 2.0 * u,
        (bounds.w - 6.0 * u).max(40.0),
        (bounds.h - header_h - 4.0 * u).max(20.0),
    );

    if entry.skipped {
        scene.text(
            body_rect.x,
            body_rect.y,
            "Skipped: the user branched before execution.",
            theme.color(mode, "ink-3"),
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
                theme.color(mode, "ink-3"),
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
            let merged_local =
                merge_local_defaults(&reg.spec.local, &tool_card_local(entry, reg.origin));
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
                theme.color(mode, "ink-3"),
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
            measurer,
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
    scene.fill_rect(menu, theme.color(mode, "card-raised"), geom.radius_card);
    scene.stroke_rect(menu, theme.color(mode, "sep"), 1.0, geom.radius_card, false);
    let fg = if blocked {
        theme.color(mode, "ink").faded(0.5)
    } else {
        theme.color(mode, "ink")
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
            theme.color(mode, "ink-3"),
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
        scene.fill_rect(content_rect, theme.color(mode, "well"), geom.radius_block);
        scene.text(
            content_rect.x + 2.0 * u,
            content_rect.y + u,
            "(no raw output)",
            theme.color(mode, "ink"),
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
            theme.color(mode, "ink"),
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
                theme.color(mode, "ink-3"),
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
                theme.color(mode, "accent"),
                1.5,
                geom.capsule(copy_rect.h),
                false,
            );
        }
        scene.text(
            copy_rect.x + 8.0,
            copy_rect.y + 4.0,
            "Copy",
            theme.color(mode, "accent"),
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

    scene.fill_rect(code_rect, theme.color(mode, "well"), geom.radius_block);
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
            theme.color(mode, "ink"),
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
            theme.color(mode, "sep"),
            2.0,
        );
    }
}

pub(crate) fn external_approval_height(state: &ClientState) -> f32 {
    state.external_approval().map_or(0.0, |(call_id, _)| {
        if state.raw_toggles.contains(&call_id) {
            188.0
        } else {
            134.0
        }
    })
}

fn approval_source_label(state: &ClientState, overlay: &ExecOverlay) -> Option<String> {
    let source = overlay.approval_source.as_ref()?;
    let mut parts = Vec::new();
    let active_branch = state.active_branch_id();
    if active_branch != Some(source.addr.branch.as_str()) {
        parts.push(format!("subtask {}", source.addr.branch));
    } else {
        parts.push(source.addr.branch.clone());
    }
    if !source.principal.trim().is_empty() {
        parts.push(format!("principal {}", source.principal.trim()));
    }
    parts.push(format!("run #{}", source.run_id));
    Some(parts.join(" · "))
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
    let xs = type_metrics(geom.text_base, TypeStep::Xs);
    let code = type_metrics(geom.text_base, TypeStep::Code);
    let focused = focused_node == Some(call_id);
    let raw = state.raw_toggles.contains(&call_id);
    let inner = Rect::new(bounds.x + 3.0 * u, bounds.y, bounds.w - 6.0 * u, bounds.h);
    scene.glass(bounds, geom.radius_overlay, GlassTier::Thick);
    scene.stroke_rect(
        bounds,
        theme.color(mode, if focused { "accent" } else { "sep" }),
        1.0,
        geom.radius_overlay,
        false,
    );
    scene.push_hit(HitRegion {
        id: format!("card:focus:{call_id}"),
        rect: bounds,
        cursor: CursorKind::Default,
        action: "card:focus".to_owned(),
        payload: call_id.to_string(),
    });
    let raw_rect = Rect::new(inner.x + inner.w - 48.0, inner.y + 2.0 * u, 48.0, 26.0);
    let pending = state.pending_approvals();
    let count_badge = if pending.len() > 1 {
        let pos = pending
            .iter()
            .position(|(id, _)| *id == call_id)
            .map_or(1, |i| i + 1);
        Some(format!("{pos} of {}", pending.len()))
    } else {
        None
    };
    let count_w = count_badge.as_deref().map_or(0.0, |b| {
        measurer.measure_width(b, xs.size, false) + 14.0 + u
    });
    scene.text(
        inner.x,
        inner.y + 2.5 * u,
        format!(
            "Child task #{} · {}",
            overlay.record.run_id, overlay.tool_name
        ),
        theme.color(mode, "ink"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some((inner.w - 60.0 - count_w).max(1.0)),
    );
    if let Some(badge) = count_badge {
        let bw = measurer.measure_width(&badge, xs.size, false) + 12.0;
        let brect = Rect::new(raw_rect.x - bw - u, inner.y + 2.5 * u, bw, 20.0);
        scene.fill_rect(brect, theme.color(mode, "well"), geom.capsule(brect.h));
        scene.text(
            brect.x + 6.0,
            brect.y + (brect.h - xs.line_height) * 0.5,
            badge,
            theme.color(mode, "ink-2"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((bw - 8.0).max(1.0)),
        );
    }
    if focused && focus_item == Some(CardFocusItem::Raw) {
        scene.stroke_rect(
            raw_rect,
            theme.color(mode, "accent"),
            1.5,
            geom.capsule(raw_rect.h),
            false,
        );
    }
    scene.text(
        raw_rect.x + 4.0,
        raw_rect.y + 4.0,
        "Raw",
        theme.color(mode, "accent"),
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
    if let Some(src_label) = approval_source_label(state, overlay) {
        scene.text(
            inner.x,
            inner.y + 2.5 * u + sm.line_height + 2.0,
            src_label,
            theme.color(mode, "ink-3"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(inner.w.max(1.0)),
        );
    }
    let content_top = inner.y + 50.0;
    let content = Rect::new(inner.x, content_top, inner.w, (inner.h - 94.0).max(28.0));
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
        let well_r = (geom.radius_overlay - 12.0).max(8.0);
        scene.fill_rect(content, theme.color(mode, "well"), well_r);
        scene.text(
            content.x + 2.0 * u,
            content.y + (content.h - code.line_height) * 0.5,
            args.to_string(),
            theme.color(mode, "ink"),
            code.size,
            code.line_height,
            true,
            FontWeight::Regular,
            false,
            Some((content.w - 4.0 * u).max(1.0)),
        );
    }
    let footer = Rect::new(inner.x, inner.y + inner.h - 40.0, inner.w, 40.0);
    render_card_host_footer(
        state, call_id, overlay, focused, focus_item, footer, theme, mode, measurer, scene,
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
        theme.color(mode, "ink"),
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
            theme.color(mode, "ink-3"),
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
            theme.color(mode, "deny"),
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
            theme.color(mode, "ink"),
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
                theme.color(mode, "err"),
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
            theme.color(mode, "ink-3"),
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
            theme.color(mode, "accent"),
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
        theme.color(mode, "ink-3"),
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
        theme.color(mode, "ink"),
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
        theme.color(mode, "ink-3"),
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
            theme.color(mode, "ink-3"),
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
        scene.fill_rect(code_rect, theme.color(mode, "well"), geom.radius_block);
        for (idx, line) in excerpts.iter().enumerate() {
            scene.text(
                code_rect.x + 2.0 * u,
                code_rect.y + u + (idx as f32) * code_tm.line_height,
                *line,
                theme.color(mode, "ink"),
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
            theme.color(mode, "err"),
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
        theme.color(mode, "ink-3"),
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
        theme.color(mode, "ink"),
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
        theme.color(mode, "ink-3"),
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
            theme.color(mode, "ink"),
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
        scene.fill_rect(box_rect, theme.color(mode, "well"), geom.radius_block);
        for (idx, line) in lines.iter().take(8).enumerate() {
            scene.text(
                box_rect.x + 2.0 * u,
                box_rect.y + u + (idx as f32) * code_tm.line_height,
                line,
                theme.color(mode, "ink"),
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
    measurer: &dyn TextMeasurer,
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
        theme.color(mode, "sep"),
        1.0,
    );

    let btn_y = footer_rect.y + 8.0;
    let hit_y = btn_y - 4.0;
    let hit_h = 32.0;

    if ov.needs_approval
        && let Some(approval) = &ov.pending_approval
    {
        let payload = format!("{call_node_id}:{}", approval.fingerprint);
        let allow_label = "Allow once";
        let deny_label = "Deny";
        let allow_tw = measurer.measure_weighted(allow_label, xs.size, false, FontWeight::Medium);
        let deny_tw = measurer.measure_weighted(deny_label, xs.size, false, FontWeight::Medium);
        let btn_h = (xs.line_height + 8.0).max(24.0);
        let btn_top = footer_rect.y + ((footer_rect.h - btn_h) * 0.5).max(4.0);
        let allow_w = (allow_tw + 24.0).max(88.0);
        let deny_w = (deny_tw + 24.0).max(64.0);
        let allow_rect = Rect::new(
            footer_rect.x + footer_rect.w - allow_w,
            btn_top,
            allow_w,
            btn_h,
        );
        let deny_rect = Rect::new(allow_rect.x - 2.0 * u - deny_w, btn_top, deny_w, btn_h);
        let status_label = match approval_source_label(state, ov) {
            Some(src) if state.nodes.contains_key(&call_node_id) => {
                format!("Approval required · {src}")
            }
            _ => "Approval required before running this tool.".to_owned(),
        };

        let status_max_w = (deny_rect.x - footer_rect.x - 2.0 * u).max(0.0);
        if status_max_w >= 48.0 {
            scene.text(
                footer_rect.x,
                footer_rect.y + ((footer_rect.h - xs.line_height) * 0.5).max(4.0),
                status_label,
                theme.color(mode, "warn"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(status_max_w),
            );
        }

        scene.fill_rect(
            allow_rect,
            theme.color(mode, "accent"),
            geom.capsule(allow_rect.h),
        );
        if focused && focus_item == Some(CardFocusItem::AllowOnce) {
            scene.stroke_rect(
                Rect::new(
                    allow_rect.x - 1.0,
                    allow_rect.y - 1.0,
                    allow_rect.w + 2.0,
                    allow_rect.h + 2.0,
                ),
                theme.color(mode, "accent"),
                1.5,
                geom.capsule(allow_rect.h + 2.0),
                false,
            );
        }
        scene.text(
            allow_rect.x + ((allow_rect.w - allow_tw) * 0.5).max(6.0),
            allow_rect.y + (allow_rect.h - xs.line_height) * 0.5,
            allow_label,
            theme.color(mode, "on-accent"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((allow_rect.w - 8.0).max(20.0)),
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
            theme.color(mode, "sep"),
            1.0,
            geom.capsule(deny_rect.h),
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
                theme.color(mode, "accent"),
                1.5,
                geom.capsule(deny_rect.h + 2.0),
                false,
            );
        }
        scene.text(
            deny_rect.x + ((deny_rect.w - deny_tw) * 0.5).max(6.0),
            deny_rect.y + (deny_rect.h - xs.line_height) * 0.5,
            deny_label,
            theme.color(mode, "ink"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((deny_rect.w - 8.0).max(20.0)),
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
                theme.color(mode, "warn"),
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
            theme.color(mode, "warn"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((done_rect.x - footer_rect.x - 2.0 * u).max(80.0)),
        );
        scene.stroke_rect(
            done_rect,
            theme.color(mode, "sep"),
            1.0,
            geom.capsule(done_rect.h),
            false,
        );
        scene.text(
            done_rect.x + 6.0,
            done_rect.y + 4.0,
            "Mark as done",
            theme.color(mode, "ink"),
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
            theme.color(mode, "sep"),
            1.0,
            geom.capsule(rerun_rect.h),
            false,
        );
        scene.text(
            rerun_rect.x + 12.0,
            rerun_rect.y + 4.0,
            "Run again",
            theme.color(mode, "ink"),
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
                    scene.fill_rect(
                        allow_rect,
                        theme.color(mode, "accent"),
                        geom.capsule(allow_rect.h),
                    );
                    scene.text(
                        allow_rect.x + 12.0,
                        allow_rect.y + 4.0,
                        "Allow once...",
                        theme.color(mode, "on-accent"),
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
                        theme.color(mode, "sep"),
                        1.0,
                        geom.capsule(keep_rect.h),
                        false,
                    );
                    scene.text(
                        keep_rect.x + 10.0,
                        keep_rect.y + 4.0,
                        "Keep denied",
                        theme.color(mode, "ink"),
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
                    theme.color(mode, "ink-3"),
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
                    theme.color(mode, "sep"),
                    1.0,
                    geom.capsule(rec_rect.h),
                    false,
                );
                scene.text(
                    rec_rect.x + 10.0,
                    rec_rect.y + 4.0,
                    "Open recovery",
                    theme.color(mode, "ink"),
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
                    theme.color(mode, "ink-3")
                } else {
                    theme.color(mode, "ink")
                };
                scene.fill_rect(
                    retry_rect,
                    theme
                        .color(mode, "well")
                        .faded(if run_streaming { 0.5 } else { 1.0 }),
                    geom.capsule(retry_rect.h),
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
                    theme.color(mode, "ink-3"),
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
        theme.color(mode, "ink-3"),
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
    let r = theme.geometry().capsule(22.0);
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
                theme.color(mode, "ink"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(bounds.w),
            );
            let adopt_rect = Rect::new(bounds.x, bounds.y + 24.0, 108.0, 22.0);
            scene.fill_rect(adopt_rect, theme.color(mode, "accent"), r);
            scene.text(
                adopt_rect.x + 10.0,
                adopt_rect.y + 3.0,
                "Adopt result",
                theme.color(mode, "on-accent"),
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
            scene.stroke_rect(run_rect, theme.color(mode, "sep"), 1.0, r, false);
            scene.text(
                run_rect.x + 12.0,
                run_rect.y + 3.0,
                "Run here",
                theme.color(mode, "ink"),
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
            scene.stroke_rect(skip_rect, theme.color(mode, "sep"), 1.0, r, false);
            scene.text(
                skip_rect.x + 14.0,
                skip_rect.y + 3.0,
                "Skip",
                theme.color(mode, "ink-3"),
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
                theme.color(mode, "accent"),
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
                theme.color(mode, if *denied { "deny" } else { "err" }),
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
                theme.color(mode, "ink-3"),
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
            color: theme.color(mode, "ink-3"),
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
            color: theme.color(mode, "ink-3"),
            dashed: true,
            left_rule: false,
        };
    }
    let Some(ov) = &entry.overlay else {
        return CapsuleSpec {
            text: "(~) Running".to_owned(),
            color: theme.color(mode, "accent"),
            dashed: false,
            left_rule: false,
        };
    };
    if ov.needs_approval {
        return CapsuleSpec {
            text: "(!) Needs approval".to_owned(),
            color: theme.color(mode, "warn"),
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
            color: theme.color(mode, "deny"),
            dashed: false,
            left_rule: true,
        };
    }
    if ov.denial_reason.is_some() {
        return CapsuleSpec {
            text: "(#) Denied".to_owned(),
            color: theme.color(mode, "deny"),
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
            color: theme.color(mode, "err"),
            dashed: false,
            left_rule: true,
        };
    }
    if ov.interrupted {
        return CapsuleSpec {
            text: "(!) Interrupted".to_owned(),
            color: theme.color(mode, "warn"),
            dashed: false,
            left_rule: false,
        };
    }
    match ov.record.status {
        ExecStatus::Awaiting => CapsuleSpec {
            text: "(!) Awaiting approval".to_owned(),
            color: theme.color(mode, "warn"),
            dashed: false,
            left_rule: false,
        },
        ExecStatus::Approved => CapsuleSpec {
            text: format!("(~) Approved {} s", ov.elapsed_s.unwrap_or(0)),
            color: theme.color(mode, "accent"),
            dashed: false,
            left_rule: false,
        },
        ExecStatus::Intent => CapsuleSpec {
            text: format!("(~) Running {} s", ov.elapsed_s.unwrap_or(0)),
            color: theme.color(mode, "accent"),
            dashed: false,
            left_rule: false,
        },
        ExecStatus::Done if !ov.is_error => CapsuleSpec {
            text: match &ov.adopted_from_branch {
                Some(branch) => format!("(v) Done  Adopted from {branch}"),
                None => "(v) Done".to_owned(),
            },
            color: theme.color(mode, "ok"),
            dashed: false,
            left_rule: false,
        },
        ExecStatus::Denied => CapsuleSpec {
            text: "(!) Denied".to_owned(),
            color: theme.color(mode, "err"),
            dashed: false,
            left_rule: true,
        },
        ExecStatus::Done | ExecStatus::Failed => CapsuleSpec {
            text: "(x) Failed".to_owned(),
            color: theme.color(mode, "err"),
            dashed: false,
            left_rule: true,
        },
        ExecStatus::Unknown => CapsuleSpec {
            text: "(!) Unknown, verify".to_owned(),
            color: theme.color(mode, "warn"),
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
        if ov.tool_name == "history" {
            let args = entry
                .call_node
                .meta
                .as_ref()
                .and_then(|m| m.get("args"))
                .cloned()
                .or_else(|| serde_json::from_str::<Value>(&entry.call_node.body).ok());
            if let Some(a) = args {
                let mut parts = Vec::new();
                if let Some(q) = a
                    .get("query")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    parts.push(format!("\"{}\"", truncate_middle(q, 32)));
                }
                if let Some(kinds) = a.get("kinds").and_then(Value::as_array) {
                    let ks: Vec<&str> = kinds.iter().filter_map(Value::as_str).collect();
                    if !ks.is_empty() {
                        parts.push(ks.join(","));
                    }
                }
                if !parts.is_empty() {
                    return parts.join(" · ");
                }
                return "ancestors".to_owned();
            }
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
        theme.color(mode, "ink"),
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
        theme.color(mode, "ink-3"),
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
            theme.color(mode, "well"),
            theme.geometry().radius_block,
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
        theme.geometry().radius_card,
    );
    scene.stroke_rect(
        rect,
        theme.color(mode, "err"),
        1.0,
        theme.geometry().radius_card,
        false,
    );
    let base = type_metrics(theme.geometry().text_base, TypeStep::Base);
    let sm = type_metrics(theme.geometry().text_base, TypeStep::Sm);
    scene.text(
        rect.x + 16.0,
        rect.y + 14.0,
        "This session could not be loaded.",
        theme.color(mode, "err"),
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
        theme.color(mode, "ink-3"),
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
        theme.color(mode, "sep"),
        1.0,
        theme.geometry().capsule(rec_rect.h),
        false,
    );
    scene.text(
        rec_rect.x + 10.0,
        rec_rect.y + 3.0,
        "Open recovery",
        theme.color(mode, "ink"),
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
                ContentInsets::default(),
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
            ContentInsets::default(),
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

    #[test]
    fn diff_tail_preserves_raw_and_blockers() {
        let path = "packages/with-a-much-longer-name-than-one-line-will-fit/src/net/fixture.rs";
        let node = |id: i64, kind: &str, call_id: Option<i64>, body: &str, meta: Value| {
            json!({
                "id": id, "session_uid": "s1", "parent_id": (id > 1).then_some(id - 1),
                "gen_id": (id + 1) / 2, "kind": kind, "call_node_id": call_id,
                "call_id": null, "body": body, "meta": meta, "blobs": [], "created_ms": id,
            })
        };
        let call = |id, tool: &str, path: &str| {
            node(
                id,
                "tool_call",
                None,
                path,
                json!({"tool_name": tool, "args": {"path": path}}),
            )
        };
        let result = |id, tool: &str, path: &str, error: bool, after: &str| {
            node(
                id,
                "tool_result",
                Some(id - 1),
                if error {
                    "write failed"
                } else {
                    "raw fixture output"
                },
                json!({
                    "tool_name": tool, "is_error": error,
                    "ui_details": {"path": path, "before": "same header\nbaseline\nsame tail", "after": after},
                }),
            )
        };
        let nodes = vec![
            node(1, "user", None, "Review the changes", Value::Null),
            call(2, "edit", path),
            result(
                3,
                "edit",
                path,
                false,
                "same header\nrevised line\nsame tail",
            ),
            call(4, "edit", path),
            result(
                5,
                "edit",
                path,
                false,
                "same header\nrevised line\nextra line\nsame tail",
            ),
            call(6, "write", "failed.txt"),
            result(7, "write", "failed.txt", true, ""),
            node(8, "assistant", None, "Finished.", Value::Null),
            node(9, "user", None, "Next turn", Value::Null),
        ];
        let snapshot = serde_json::from_value(json!({
            "addr": {"session": "s1", "branch": "main"}, "head": 9, "rev": 1, "nodes": nodes,
        }))
        .expect("valid path snapshot");
        let mut state = ClientState::new(false);
        state.load_path_snapshot(snapshot);
        state.raw_toggles.insert(4);
        let items = build_timeline_items(&state);
        let Some(TimelineItem::Changes(changes)) = items.get(items.len() - 2) else {
            panic!("expected the change summary before the next turn");
        };
        assert_eq!((changes.anchor, changes.tip), (1, 8));
        assert_eq!(changes.files.len(), 1);
        assert_eq!(changes.files[path].calls, [2, 4]);
        assert_eq!(changes.files[path].counts, Some((3, 2)));
        assert_eq!(
            items
                .iter()
                .filter(|item| matches!(item, TimelineItem::ToolGroup { .. }))
                .count(),
            3
        );
        state.set_local_value(&changes.id(), "selected", json!(path));
        let theme = ThemeTokenStore::from_embedded();
        let measurer = CachedTextMeasurer::new();
        for width in [390.0, 1440.0] {
            let mut scene = SceneBuilder::new(width, 1400.0, 2.0);
            let mut actions = Vec::new();
            render_transcript(
                &mut state,
                &mut VirtualListState::new(),
                None,
                None,
                Rect::new(0.0, 0.0, width, 1400.0),
                ContentInsets::default(),
                &theme,
                ThemeMode::Light,
                &measurer,
                false,
                false,
                &mut actions,
                &mut scene,
            );
            let frame = scene.finish();
            let has_text = |needle: &str| {
                frame.commands.iter().any(|cmd| {
                matches!(cmd, DrawCommand::Text { text, .. } | DrawCommand::TextRun { text, .. } if text == needle)
            })
            };
            for text in [
                "1 file changed",
                "+3",
                "−2",
                "raw fixture output",
                "(x) Failed",
                "revised line",
            ] {
                assert!(has_text(text), "missing {text} at width {width}");
            }
            for (action, payload) in [
                ("card:toggle_raw", "2"),
                ("card:toggle_raw", "4"),
                ("rollback:open", "2"),
                ("rollback:open_range", "1:8"),
            ] {
                assert!(
                    frame.hit_regions.iter().any(|hit| {
                        hit.action == action
                            && hit.payload == payload
                            && hit.rect.x >= 0.0
                            && hit.rect.x + hit.rect.w <= width
                    }),
                    "missing {action} for {payload}"
                );
            }
        }
    }

    #[test]
    fn grouped_work_keeps_errors_visible() {
        let node = |id: i64, kind: &str, call_id: Option<i64>, body: &str, meta: Value| {
            json!({
                "id": id, "session_uid": "s1", "parent_id": (id > 1).then_some(id - 1),
                "gen_id": (id + 1) / 2, "kind": kind, "call_node_id": call_id,
                "call_id": null, "body": body, "meta": meta, "blobs": [], "created_ms": id,
            })
        };
        let mut nodes = vec![
            node(1, "user", None, "Inspect the files", Value::Null),
            node(
                2,
                "reasoning",
                None,
                "First line\nSecond line\nThird line\nFourth line\nFifth line\nSixth line\nSeventh line\nLast thought",
                Value::Null,
            ),
            node(
                3,
                "tool_call",
                None,
                "fixture.txt",
                json!({"tool_name": "read", "args": {"path": "fixture.txt"}}),
            ),
            node(
                4,
                "tool_result",
                Some(3),
                "fixture",
                json!({"tool_name": "read"}),
            ),
            node(
                5,
                "tool_call",
                None,
                "missing.txt",
                json!({"tool_name": "read", "args": {"path": "missing.txt"}}),
            ),
            node(
                6,
                "tool_result",
                Some(5),
                "File missing",
                json!({"tool_name": "read", "is_error": true}),
            ),
            node(
                7,
                "tool_call",
                None,
                "report.txt",
                json!({"tool_name": "write", "args": {"path": "report.txt"}}),
            ),
        ];
        let mut state = ClientState::new(false);
        let mut load = |nodes: &[Value]| {
            let snapshot = serde_json::from_value(json!({
                "addr": {"session": "s1", "branch": "main"}, "head": nodes.len(), "rev": 1,
                "nodes": nodes, "run": {"id": 9, "epoch": 1, "status": "parked"},
                "approvals": [{"approval": {"call_node_id": 7, "fingerprint": "fixture"},
                    "tool": "write", "args": {"path": "report.txt"},
                    "source": {"addr": {"session": "s1", "branch": "main"}, "run_id": 9, "principal": "main"}}],
            }))
            .expect("valid path snapshot");
            state.load_path_snapshot(snapshot);
            build_timeline_items(&state)
        };
        let active = load(&nodes);
        let Some(TimelineItem::WorkGroup {
            id,
            summary,
            steps,
            open: true,
            ..
        }) = active.get(1)
        else {
            panic!("the active turn has an expanded work group");
        };
        assert_eq!(summary, "Read 1 file");
        assert_eq!(steps, &["thought-after-1", "tg-3"]);
        assert!(
            active
                .iter()
                .any(|item| matches!(item, TimelineItem::WorkTool(_)))
        );
        nodes.push(node(8, "user", None, "Next turn", Value::Null));
        let history = load(&nodes);
        assert!(matches!(
            history.get(1),
            Some(TimelineItem::WorkGroup { open: false, .. })
        ));
        assert!(!history.iter().any(|item| matches!(
            item,
            TimelineItem::Reasoning { .. } | TimelineItem::WorkTool(_)
        )));
        let mut list = VirtualListState::new();
        list.anchor_id = Some("tg-3".to_owned());
        reconcile_work_anchor(&mut list, &history, &[]);
        assert_eq!(list.anchor_id.as_deref(), Some(id.as_str()));

        state.reasoning_expand_overrides.insert(1, true);
        state.reasoning_expand_overrides.insert(2, true);
        let theme = ThemeTokenStore::from_embedded();
        let mut scene = SceneBuilder::new(1000.0, 1200.0, 1.0);
        let mut actions = Vec::new();
        render_transcript(
            &mut state,
            &mut list,
            None,
            None,
            Rect::new(0.0, 0.0, 1000.0, 1200.0),
            ContentInsets::default(),
            &theme,
            ThemeMode::Light,
            &CachedTextMeasurer::new(),
            false,
            false,
            &mut actions,
            &mut scene,
        );
        let frame = scene.finish();
        let row = |id| {
            frame
                .hit_regions
                .iter()
                .find(|hit| hit.id == id)
                .expect("visible row")
                .rect
        };
        let read = row("card:focus:3");
        let baseline = |expected| {
            frame
                .commands
                .iter()
                .find_map(|cmd| match cmd {
                    DrawCommand::TextRun { text, baseline, .. }
                        if text == expected
                            && *baseline >= read.y
                            && *baseline < read.y + read.h =>
                    {
                        Some(*baseline)
                    }
                    _ => None,
                })
                .expect("compact read text")
        };
        assert_eq!(baseline("read"), baseline("fixture.txt"));
        let group = row("work_toggle:work-after-1");
        let failed = row("card:focus:5");
        let approval = row("card:focus:7");
        let group_card = frame
            .commands
            .iter()
            .find_map(|cmd| match cmd {
                DrawCommand::FillRect { rect, .. } if rect.y == group.y && rect.h > group.h => {
                    Some(rect)
                }
                _ => None,
            })
            .expect("expanded work group background");
        let row_gap = 2.0 * theme.geometry().space_unit;
        assert_eq!(failed.y - (group_card.y + group_card.h), row_gap);
        assert_eq!(approval.y - (failed.y + failed.h), row_gap);
        for expected in ["(x) Failed", "(!) Needs approval", "Last thought"] {
            assert!(
                frame.commands.iter().any(|command| matches!(command, DrawCommand::Text { text, .. } if text.contains(expected))),
                "missing {expected}"
            );
        }
    }

    #[test]
    fn markdown_cache_reuses_offscreen_replies_across_frames() {
        const REPLIES: i64 = 600;
        const SHORT_REPLIES: i64 = 7;
        let mut nodes = Vec::new();
        for i in 0..REPLIES * 2 {
            let body = if i % 2 == 0 {
                "Check the result".to_owned()
            } else {
                format!("# Result {i}\nReady.")
            };
            nodes.push(json!({
                "id": i + 1, "session_uid": "long", "kind": if i % 2 == 0 { "user" } else { "assistant" },
                "parent_id": (i > 0).then_some(i), "gen_id": i / 2,
                "body": body, "created_ms": i,
            }));
        }
        let snapshot = serde_json::from_value(json!({
            "addr": {"session": "long", "branch": "main"}, "rev": 1, "head": REPLIES * 2,
            "nodes": nodes,
            "branches": [{
                "session_uid": "long", "id": "short", "name": "Short",
                "head_node_id": SHORT_REPLIES * 2, "rev": 1, "updated_ms": 0,
            }],
        }))
        .expect("valid long transcript");
        let mut app = crate::app::VfWebApp::new(ThemeMode::Light, false);
        app.load_path_snapshot(snapshot);
        app.render_frame(1000.0, 700.0, 1.0);
        assert_eq!(app.state.markdown_cache.parses, REPLIES as usize);
        assert_eq!(app.state.markdown_cache.len(), REPLIES as usize);
        for _ in 0..2 {
            app.render_frame(1000.0, 700.0, 1.0);
            assert_eq!(app.state.markdown_cache.parses, REPLIES as usize);
        }

        assert!(app.state.checkout_branch("short").is_some());
        app.render_frame(1000.0, 700.0, 1.0);
        assert_eq!(app.state.markdown_cache.parses, REPLIES as usize);
        assert_eq!(app.state.markdown_cache.len(), SHORT_REPLIES as usize);
    }

    #[test]
    fn markdown_measure_matches_paint() {
        let attached = "a".repeat(64);
        let foreign = "b".repeat(64);
        let unattached = "c".repeat(64);
        let svg = "d".repeat(64);
        let body = format!(
            "# Review\n\n- Compile `check`\n  - Verify the *test* output\n\n\
             ```rust\nlet status = \"ready\";\n```\n\n\
             | Stage | Result | Owner |\n| --- | :---: | ---: |\n\
             | Build | All the verification steps completed successfully | Runtime |\n\n\
             <img src=external>\n\n![External](https://example.com/x.png)\n\n\
             ![Unknown](blob:{unattached})\n![Foreign](blob:{foreign})\n![SVG](blob:{svg})\n\n\
             ![Review chart](blob:{attached})"
        );
        let blob = |hash: &str, mime: &str| {
            json!({"slot": "attachment", "content_hash": hash, "recipe_hash": hash,
                "byte_len": 42, "mime": mime})
        };
        let node = |id, session: &str, kind: &str, body: &str, blobs: Value| {
            json!({"id": id, "session_uid": session, "parent_id": (id > 1).then_some(id - 1),
                "kind": kind, "body": body, "blobs": blobs, "created_ms": id})
        };
        let mut state = ClientState::new(false);
        state.load_path_snapshot(serde_json::from_value(json!({
            "addr": {"session": "s1", "branch": "main"}, "head": 3, "rev": 1,
            "nodes": [
                node(1, "s1", "user", "Review the delivery", json!([blob(&attached, "image/png"), blob(&svg, "image/svg+xml")])),
                node(2, "s1", "assistant", &body, json!([])),
                node(3, "s1", "user", "Continue", json!([])),
            ],
        })).expect("valid snapshot"));
        state.nodes.insert(
            4,
            serde_json::from_value(node(
                4,
                "s2",
                "user",
                "",
                json!([blob(&foreign, "image/png")]),
            ))
            .expect("foreign session node"),
        );

        let theme = ThemeTokenStore::from_embedded();
        let measurer = CachedTextMeasurer::new();
        let u = theme.geometry().space_unit;
        for width in [390.0, 1000.0] {
            let mode = ThemeMode::Light;
            let style = markdown::Style {
                theme: &theme,
                mode,
                measurer: &measurer,
            };
            let mut scene = SceneBuilder::new(width, 1600.0, 1.0);
            let mut actions = Vec::new();
            let (rows, _) = render_transcript(
                &mut state,
                &mut VirtualListState::new(),
                None,
                None,
                Rect::new(0.0, 0.0, width, 1600.0),
                ContentInsets {
                    top: 64.0,
                    bottom: 0.0,
                },
                &theme,
                mode,
                &measurer,
                false,
                false,
                &mut actions,
                &mut scene,
            );
            let frame = scene.finish();
            let images: Vec<_> = frame
                .commands
                .iter()
                .filter_map(|cmd| match cmd {
                    DrawCommand::Image { hash, rect } => Some((hash.as_str(), rect)),
                    _ => None,
                })
                .collect();
            let [(hash, thumbnail)] = images.as_slice() else {
                panic!("one session-bound image, got {images:?}")
            };
            assert_eq!(*hash, attached);
            let answer_index = rows
                .iter()
                .position(|row| row.id.starts_with("answer-after-"))
                .expect("assistant row");
            let next_y: f32 = rows[..=answer_index].iter().map(|row| row.height).sum();
            // Image commands snap to pixels while the virtual list keeps fractional positions.
            assert!((next_y - (thumbnail.y + thumbnail.h) - 4.0 * u).abs() <= 0.501);
            let find_run = |needle: &str| {
                frame
                    .commands
                    .iter()
                    .find(|cmd| matches!(cmd, DrawCommand::TextRun { text, .. } if text == needle))
                    .unwrap_or_else(|| panic!("missing run {needle}"))
            };
            assert!(matches!(
                find_run("Review"),
                DrawCommand::TextRun { size: 18.0, .. }
            ));
            assert!(matches!(
                find_run("check"),
                DrawCommand::TextRun {
                    mono: true,
                    background: Some(_),
                    ..
                }
            ));
            assert!(matches!(
                find_run("let"),
                DrawCommand::TextRun { mono: true, .. }
            ));
            assert!(matches!(
                find_run("test"),
                DrawCommand::TextRun { weight: 500, .. }
            ));
            assert!(frame.commands.iter().any(
                |cmd| matches!(cmd, DrawCommand::Text { text, .. } if text == "<img src=external>")
            ));
            assert_eq!(actions.len(), 1);
            assert_eq!(actions[0].doc["code"], "let status = \"ready\";\n");
            let bullets: Vec<_> = frame
                .commands
                .iter()
                .filter_map(|cmd| match cmd {
                    DrawCommand::TextRun { text, x, .. } if text == "•" => Some(*x),
                    _ => None,
                })
                .collect();
            let [indent, nested] = bullets.as_slice() else {
                panic!("two bullets")
            };
            assert!(nested > indent);

            let column_width = (width - 8.0 * u).min(860.0);
            let column_right = (width + column_width) * 0.5;
            assert!(frame.commands.iter().all(|cmd| {
                !matches!(cmd, DrawCommand::Line { x2, .. } if *x2 > column_right + 0.01)
            }));
            let images = BTreeMap::new();
            let line_h = type_metrics(theme.geometry().text_base, TypeStep::Body).line_height;
            for (source, closures) in [
                ("Build *the report* carefully", vec!["*the report*"]),
                ("```rust\nlet count = 3;\n```\n\nDone.", vec!["3;\n```"]),
                (
                    "| Stage | Result |\n| --- | --- |\n| Build | All checks passed |\n| Test | Done |",
                    vec!["| --- | -"],
                ),
            ] {
                let mut previous = markdown::runs("", true, column_width, &images, style).height;
                for (i, ch) in source.char_indices() {
                    let prefix = &source[..i + ch.len_utf8()];
                    let height = markdown::runs(prefix, true, column_width, &images, style).height;
                    let allowance = if closures.iter().any(|close| prefix.ends_with(close)) {
                        line_h
                    } else {
                        0.0
                    };
                    assert!(
                        height + allowance + 0.01 >= previous,
                        "{prefix:?}: {previous} -> {height}"
                    );
                    previous = height;
                }
                assert_eq!(
                    markdown::runs(source, false, column_width, &images, style).height,
                    previous
                );
            }
        }
    }

    #[test]
    fn transcript_prose_uses_the_body_step_and_follows_the_font_scale() {
        let node = |id: i64, parent: Option<i64>, kind: &str, body: &str| {
            json!({
                "id": id, "session_uid": "s1", "parent_id": parent, "gen_id": 1, "kind": kind,
                "call_node_id": null, "call_id": null, "body": body, "meta": null, "blobs": [],
                "created_ms": 1000 * id,
            })
        };
        let snapshot = serde_json::from_value(json!({
            "addr": {"session": "s1", "branch": "main"}, "head": 2, "rev": 1, "plugins": [],
            "nodes": [node(1, None, "user", "Fixture question"), node(2, Some(1), "assistant", "Fixture answer")],
        }))
        .unwrap_or_else(|err| panic!("fixture snapshot: {err}"));
        let mut app = crate::app::VfWebApp::new(ThemeMode::Light, false);
        app.load_path_snapshot(snapshot);
        let render = |app: &mut crate::app::VfWebApp| {
            serde_json::to_value(app.render_frame(1000.0, 700.0, 1.0))
                .unwrap_or_else(|err| panic!("frame: {err}"))
        };
        // The session title repeats the first message in smaller type, so take the prose size.
        let size_of = |frame: &serde_json::Value, text: &str| {
            frame
                .pointer("/scene/commands")
                .and_then(serde_json::Value::as_array)
                .into_iter()
                .flatten()
                .filter(|cmd| {
                    cmd.get("op") == Some(&json!("text")) && cmd.get("text") == Some(&json!(text))
                })
                .filter_map(|cmd| cmd.get("size").and_then(serde_json::Value::as_f64))
                .reduce(f64::max)
                .unwrap_or_else(|| panic!("{text} is not drawn"))
        };
        let before = render(&mut app);
        assert_eq!(size_of(&before, "Fixture question"), 14.0);
        assert_eq!(size_of(&before, "Fixture answer"), 14.0);
        // The default scale leaves the frame byte for byte unchanged.
        app.theme.set_font_scale(1.0);
        assert_eq!(render(&mut app), before);

        app.theme.set_font_scale(1.3);
        let grown = render(&mut app);
        assert!((size_of(&grown, "Fixture answer") - 18.2).abs() < 1e-4);
        assert_ne!(
            grown.pointer("/scene/hit_regions"),
            before.pointer("/scene/hit_regions")
        );
    }
}
