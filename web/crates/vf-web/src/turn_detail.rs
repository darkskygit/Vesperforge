use std::collections::BTreeMap;

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder, TextAlign};
use vf_gpui::selection::SpanBreak;
use vf_gpui::text::{TextMeasurer, wrap_text_lines_with_breaks};
use vf_gpui::theme::Color;
use vf_harness_proto::tree::{NodeKind, ToolApprovalSource, TurnDetailView, TurnStepDetail, TurnToolCallDetail};

use crate::app::VfWebApp;
use crate::bridge::turn_detail::{self, Detail, OutputLines, TurnInspector};
use crate::inspector::{ChangedFileSummary, DiffCardRenderOpts, RightStageMetrics};
use crate::stream::{ToolStatus, format_duration_ms, format_receipt_duration, tool_icon};
use crate::tokens::{HAIRLINE, Palette2026, R_CHIP, RectExt, TypeRole, truncate_end};
use crate::ui::status::{STATUS_DOT_W, status_dot};
use crate::ui::{MetaOverflow, format_clock, hit, hit_with_tooltip, meta_row};

enum Content<'a> {
    Thought(&'a str),
    Reply(&'a str),
    /// A call, with how it ended when it reported no result.
    Tool(&'a TurnToolCallDetail, Option<ToolStatus>),
}

struct Step<'a>(i64, &'a TurnStepDetail, Content<'a>);

fn steps<'a>(view: &'a TurnDetailView, stopped: &BTreeMap<i64, ToolStatus>) -> Vec<Step<'a>> {
    let mut rows = Vec::new();
    for step in &view.steps {
        if let Some(id) = step.reasoning_node_id.filter(|_| !step.reasoning.is_empty()) {
            rows.push(Step(id, step, Content::Thought(&step.reasoning)));
        }
        if let Some(id) = step.text_node_id.filter(|_| !step.text.is_empty()) {
            rows.push(Step(id, step, Content::Reply(&step.text)));
        }
        rows.extend(step.tool_calls.iter().map(|tool| {
            Step(tool.call_node_id, step, Content::Tool(tool, stopped.get(&tool.call_node_id).copied()))
        }));
    }
    rows.sort_by_key(|step| step.0);
    rows
}

fn pieces(parts: impl IntoIterator<Item = Option<String>>) -> String {
    parts.into_iter().flatten().filter(|s| !s.is_empty()).collect::<Vec<_>>().join("  ")
}

fn count(n: u64, suffix: &str) -> Option<String> {
    (n > 0).then(|| format!("{}{suffix}", crate::composer::format_tokens(n)))
}

fn ms(ms: Option<u64>, prefix: &str) -> Option<String> {
    ms.filter(|&v| v > 0).map(|v| if v < 100 { format!("{prefix}{v}ms") } else { format!("{prefix}{}", format_duration_ms(v)) })
}

fn rate(rate: Option<f64>) -> Option<String> {
    rate.filter(|v| v.is_finite() && *v > 0.0).map(|v| {
        if v >= 1_000.0 {
            format!("{:.1}k tok/s", v / 1_000.0)
        } else if v < 0.1 {
            "<0.1 tok/s".to_owned()
        } else {
            format!("{v:.1} tok/s")
        }
    })
}

/// A prefill rate in the form the receipt and the Pulse Bar use.
fn prefill_rate(rate: Option<f64>) -> Option<String> {
    rate.filter(|v| v.is_finite() && *v > 0.0).map(|v| format!("{} tok/s", crate::pulse::format_prefill_rate(v as f32)))
}

fn approval_label(source: &ToolApprovalSource) -> Option<String> {
    match source {
        ToolApprovalSource::Auto => None,
        ToolApprovalSource::ApprovedOnce => Some("approved".to_owned()),
        ToolApprovalSource::AllowedByRule { rule } => Some(format!("allowed by rule {rule}")),
        ToolApprovalSource::Denied => Some("denied".to_owned()),
        ToolApprovalSource::BlockedInPlan => Some("blocked in Plan".to_owned()),
    }
}

fn cache(prompt: u64, read: u64, write: u64) -> [Option<String>; 3] {
    [
        (prompt > 0 && read > 0).then(|| format!("{:.0}%", read as f64 * 100.0 / prompt as f64)),
        count(read, "").map(|s| format!("read {s}")),
        count(write, "").map(|s| format!("write {s}")),
    ]
}

fn step_arg(args: &serde_json::Value) -> Option<std::borrow::Cow<'_, str>> {
    crate::bridge::search_summary(args).map(std::borrow::Cow::Owned).or_else(|| {
        ["command", "path", "file", "query", "session"].iter().find_map(|key| {
            Some(std::borrow::Cow::Borrowed(args.get(*key)?.as_str()?.lines().next()?))
        })
    })
}

fn tool_args(tool: &TurnToolCallDetail) -> String {
    if tool.tool == "bash"
        && let Some(cmd) = tool.args.get("command").and_then(|v| v.as_str())
    {
        return cmd.to_owned();
    }
    serde_json::to_string_pretty(&tool.args).unwrap_or_default()
}

fn tool_output<'a>(tool: &'a TurnToolCallDetail, ui: &'a TurnInspector) -> &'a str {
    tool.result_node_id.and_then(|node| ui.raw(node)).map_or(tool.output.as_str(), |(text, _)| text)
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct DrawMetrics {
    pub bounds: Rect,
    pub positions: BTreeMap<String, f32>,
}

struct Draw<'a> {
    scene: &'a mut SceneBuilder,
    pal: &'a Palette2026,
    measure: &'a dyn TextMeasurer,
    bounds: Rect,
    row_h: f32,
    well_top: f32,
    hovered: Option<&'a str>,
    ui: &'a TurnInspector,
    detail: Option<&'a Detail>,
    spinner_phase: f32,
    horizontal: BTreeMap<String, f32>,
}

impl Draw<'_> {
    fn text(&mut self, x: f32, y: f32, text: &str, color: Color, role: TypeRole, w: f32) {
        let tm = role.metrics();
        let shown = truncate_end(self.measure, text, tm.size, tm.mono, FontWeight::Regular, w.max(0.0));
        let start = self.scene.selectable_len();
        self.scene.selectable_text(Rect::new(x, y, 0.0, tm.line_height), &shown, color, self.measure, tm, FontWeight::Regular, false, None);
        self.scene.selectable_break(start, SpanBreak::Line);
    }

    fn button(&mut self, rect: Rect, icon: IconId, action: &str, payload: &str, tip: &str, enabled: bool) {
        let id = format!("{action}:{payload}");
        let id = if payload.is_empty() { action } else { &id };
        if self.scene.motion(id).hover > 0.0 {
            self.scene.fill_rect(rect.inset(3.0, 3.0), self.pal.hover, R_CHIP);
        }
        self.scene.icon(
            icon,
            Rect::new(rect.x + (rect.w - 16.0) / 2.0, rect.y + (rect.h - 16.0) / 2.0, 16.0, 16.0),
            if enabled { self.pal.fg2 } else { self.pal.fg3 },
            ICON_STROKE,
        );
        if enabled {
            hit_with_tooltip(self.scene, rect, action, payload, tip, None);
        }
    }

    fn action(&mut self, rect: Rect, text: &str, action: &str, payload: &str) {
        self.text(rect.x + 8.0, rect.y + (rect.h - 18.0) / 2.0, text, self.pal.fg2, TypeRole::Ui, rect.w - 16.0);
        hit(self.scene, rect, action, payload);
    }

    fn wrapped(&mut self, mut y: f32, text: &str, x: f32, w: f32, lines: usize, ink: Color) -> (f32, usize) {
        let tm = TypeRole::Ui.metrics();
        let mut hidden = 0;
        for (i, (line, after)) in wrap_text_lines_with_breaks(self.measure, text, w, tm.size, false, FontWeight::Regular).enumerate() {
            if i >= lines {
                hidden += 1;
                continue;
            }
            let start = self.scene.selectable_len();
            self.scene.selectable_text(Rect::new(x, y, 0.0, tm.line_height), line, ink, self.measure, tm, FontWeight::Regular, false, None);
            self.scene.selectable_break(start, SpanBreak::from_whitespace(after));
            y += tm.line_height;
        }
        (y, hidden)
    }

    fn well(&mut self, rect: Rect, id: i64, tool: &TurnToolCallDetail, arguments: bool) -> f32 {
        let Rect { x, y, w, .. } = rect;
        let args;
        let (name, text, index, lang) = if arguments {
            args = tool_args(tool);
            (format!("{id}:args"), args.as_str(), None, if tool.tool == "bash" { "bash" } else { "json" })
        } else {
            let index = tool
                .result_node_id
                .and_then(|id| self.ui.raw(id))
                .map(|(_, lines)| lines)
                .or_else(|| self.detail.and_then(|detail| detail.outputs.get(&id)));
            (format!("{id}:output"), tool_output(tool, self.ui), index, "plain")
        };
        let fallback;
        let index = match index {
            Some(index) => index,
            None => {
                fallback = OutputLines::new(text);
                &fallback
            }
        };
        let h = (12.0 + index.ranges.len().max(1) as f32 * 20.0).max(self.row_h);
        let rect = Rect::new(x, y, w, h);
        let visible = self.bounds.intersect(rect);
        if visible.h <= 0.0 {
            return rect.bottom() + 6.0;
        }
        let tm = TypeRole::Mono.metrics();
        let scroll = self.ui.scroll_x.get(&name).copied().unwrap_or(0.0);
        let longest = text.get(index.longest.clone()).unwrap_or("");
        let limit = (self.measure.measure_width(longest, tm.size, true, FontWeight::Regular) + 24.0 - w).max(0.0);
        self.horizontal.insert(name.to_owned(), limit);
        self.scene.fill_rect(rect, self.pal.well, R_CHIP);
        self.scene.stroke_rect(rect, self.pal.line, HAIRLINE, R_CHIP, false);
        self.scene.push_hit(HitRegion {
            id: format!("detail:well:{name}"),
            rect,
            action: "detail:well".to_owned(),
            payload: name.to_owned(),
            cursor: CursorKind::Default,
        });
        self.scene.push_clip(Rect::new(x + 12.0, visible.y, (w - 24.0).max(0.0), visible.h));
        let top = y + 6.0;
        let first = ((visible.y - top) / 20.0).floor().max(0.0) as usize;
        let end = ((visible.bottom() - top) / 20.0).ceil().max(0.0) as usize;
        for (i, range) in index.ranges.iter().enumerate().take(end).skip(first) {
            let line = text.get(range.clone()).unwrap_or("");
            self.scene.set_selectable_owner(-id, (i as u32 + 1) | if arguments { 1 << 31 } else { 0 });
            let start = self.scene.selectable_len();
            let ly = top + i as f32 * 20.0;
            let mut lx = x + 12.0 - scroll.min(limit);
            if lang == "plain" || line.is_empty() {
                self.scene.selectable_text(
                    Rect::new(lx, ly, 0.0, 20.0),
                    line,
                    self.pal.fg2,
                    self.measure,
                    tm,
                    FontWeight::Regular,
                    false,
                    None,
                );
            } else {
                for span in crate::syntax::highlight_line(lang, line) {
                    let segment = &line[span.start..span.end];
                    self.scene.selectable_text(
                        Rect::new(lx, ly, 0.0, 20.0),
                        segment,
                        crate::syntax::syntax_color(span.kind, self.pal),
                        self.measure,
                        tm,
                        FontWeight::Regular,
                        false,
                        None,
                    );
                    lx += self.measure.measure_width(segment, tm.size, true, FontWeight::Regular);
                }
            }
            self.scene.selectable_break(start, SpanBreak::Line);
        }
        self.scene.pop_clip();
        let copy_id = format!("detail:copy_well:{name}");
        let size = if self.row_h == 44.0 { 44.0 } else { 22.0 };
        let copy_y = visible.y.max(self.well_top);
        if copy_y + size <= visible.bottom()
            && (size == 44.0 || self.hovered.is_some_and(|id| id == copy_id || id.strip_prefix("detail:well:") == Some(name.as_str())))
        {
            let key = Rect::new(rect.right() - size, copy_y, size, size);
            self.scene.fill_rect(key, self.pal.well_on(self.pal.bg1), R_CHIP);
            self.button(key, IconId::Copy, "detail:copy_well", &name, "Copy", true);
        }
        rect.bottom() + 6.0
    }

    fn section(&mut self, rect: Rect, name: &str, count: usize) {
        self.scene.fill_rect(rect, self.pal.bg1, 0.0);
        self.scene.line(rect.x, rect.bottom() - 0.5, rect.right(), rect.bottom() - 0.5, self.pal.line, HAIRLINE);
        let y = rect.y + (rect.h - 16.0) / 2.0;
        let count_x = rect.x + self.measure.measure_width(name, TypeRole::Meta.metrics().size, false, FontWeight::Medium) + 8.0;
        for (x, text, mono) in [(rect.x, name.to_owned(), false), (count_x, count.to_string(), true)] {
            self.scene.text(x, y, text, self.pal.fg3, TypeRole::Meta.metrics().size, TypeRole::Meta.metrics().line_height, mono, FontWeight::Medium, false, None);
        }
    }

    fn step_header(&mut self, rect: Rect, Step(id, step, content): &Step<'_>) {
        let (icon, title, duration, failed, stopped) = match content {
            Content::Thought(text) => (IconId::Spark, *text, step.telemetry.duration_ms, false, None),
            Content::Reply(text) => (IconId::Chat, *text, None, false, None),
            Content::Tool(tool, Some(stopped)) => (tool_icon(&tool.tool), tool.tool.as_str(), None, false, stopped.stopped_mark()),
            Content::Tool(tool, None) => (tool_icon(&tool.tool), tool.tool.as_str(), tool.duration_ms, tool.is_error, None),
        };
        if self.ui.focused == Some(*id) {
            self.scene.fill_rect(rect, self.pal.hover, R_CHIP);
        }
        let center = rect.y + rect.h / 2.0;
        self.scene.icon(icon, Rect::new(rect.x + 6.0, center - 7.0, 14.0, 14.0), self.pal.fg2, ICON_STROKE);
        let mut right = rect.right() - 8.0;
        if let Some(elapsed) = ms(duration, "") {
            right -= self.measure.measure_width(&elapsed, TypeRole::Mono.metrics().size, true, FontWeight::Regular) + 4.0;
            self.text(right, center - 10.0, &elapsed, self.pal.fg3, TypeRole::Mono, rect.right() - right);
        }
        if failed {
            right -= 18.0;
            self.scene.icon(IconId::X, Rect::new(right, center - 6.0, 12.0, 12.0), self.pal.red, ICON_STROKE);
        }
        let stopped = stopped.map(|(dot, tip)| {
            right -= 18.0;
            status_dot(self.scene, self.pal, right + (12.0 - STATUS_DOT_W) / 2.0, center, dot);
            (Rect::new(right, center - 6.0, 12.0, 12.0), tip)
        });
        let x = rect.x + 27.0;
        let ink = if matches!(content, Content::Thought(_)) { self.pal.fg2 } else { self.pal.fg1 };
        let title = title.lines().next().unwrap_or("");
        self.text(x, center - 9.0, title, ink, TypeRole::Ui, right - x - 5.0);
        if let Content::Tool(tool, _) = content {
            if let Some(arg) = step_arg(&tool.args) {
                let x = x + self.measure.measure_width(title, TypeRole::Ui.metrics().size, false, FontWeight::Regular) + 8.0;
                self.text(x, center - 10.0, &arg, self.pal.fg2, TypeRole::Mono, right - x - 5.0);
            }
            hit(self.scene, rect, "detail:step", id.to_string());
            if let Some((rect, tip)) = stopped {
                crate::ui::inert_with_tooltip(self.scene, rect, &format!("detail:stopped:{id}"), "detail:stopped", tip);
            }
        } else {
            let t = &step.telemetry;
            let tip = pieces([count(t.tokens_out, " tok"), rate(t.decode_tok_s), ms(t.ttft_ms, "TTFT ")]);
            if tip.is_empty() {
                hit(self.scene, rect, "detail:step", id.to_string());
            } else {
                hit_with_tooltip(self.scene, rect, "detail:step", id.to_string(), tip, None);
            }
        }
    }

    fn step_body(&mut self, rect: Rect, Step(id, _, content): &Step<'_>) -> f32 {
        let (x, mut y, w) = (rect.x, rect.y, rect.w);
        match content {
            Content::Thought(text) => {
                let tm = TypeRole::Ui.metrics();
                let line_h = tm.line_height;
                let mut wraps = self.ui.thought_wraps.borrow_mut();
                let cache = wraps.entry(*id).or_default();
                cache.update(text, w.max(120.0), tm, self.measure);
                let total_lines = cache.lines.len();
                let total_h = total_lines as f32 * line_h;
                let overscan = 240.0;
                let window = Rect::new(
                    self.bounds.x,
                    self.bounds.y - overscan,
                    self.bounds.w,
                    self.bounds.h + overscan * 2.0,
                );
                let view = window.intersect(Rect::new(x, y, w, total_h));
                if view.h > 0.0 && total_lines > 0 {
                    let first = ((view.y - y) / line_h).floor().max(0.0) as usize;
                    let last = ((view.bottom() - y) / line_h).ceil().max(0.0).min(total_lines as f32) as usize;
                    let start = self.scene.selectable_len();
                    for i in first..last {
                        let line_str = text.get(cache.lines[i].clone()).unwrap_or("");
                        let ly = y + i as f32 * line_h;
                        let line_start = self.scene.selectable_len();
                        let line_w = cache.widths.get(i).copied().unwrap_or(0.0);
                        let fixed = crate::stream::FixedWidthMeasurer(line_w);
                        self.scene.selectable_text(
                            Rect::new(x, ly, 0.0, line_h),
                            line_str,
                            self.pal.fg2,
                            &fixed,
                            tm,
                            FontWeight::Regular,
                            false,
                            None,
                        );
                        if let Some(br) = cache.breaks.get(i) {
                            self.scene.selectable_break(line_start, br.clone());
                        }
                    }
                    self.scene.selectable_break(start, SpanBreak::Block);
                }
                y += total_h;
            }
            Content::Reply(text) => y = crate::prose::render(self.scene, self.pal, self.measure, text, x, y, w, None, crate::prose::Surface::Stream),
            Content::Tool(tool, stopped) => {
                y = self.well(Rect::new(x, y, w, 0.0), *id, tool, true);
                if let Some(sentence) = stopped.and_then(ToolStatus::stopped_sentence) {
                    self.scene.set_selectable_owner(-id, 1);
                    y = self.wrapped(y, sentence, x, w, usize::MAX, self.pal.fg1).0;
                } else if let Some(file) = &tool.changed_file {
                    let label = format!("{} +{} −{}", file.path, file.added, file.removed);
                    self.action(Rect::new(x, y, w, self.row_h), &label, "detail:file_jump", &file.path);
                    y += self.row_h;
                } else {
                    let output = tool_output(tool, self.ui);
                    if !output.is_empty() {
                        y = self.well(Rect::new(x, y, w, 0.0), *id, tool, false);
                    }
                    if tool.output_truncated
                        && let Some(node) = tool.result_node_id
                        && (output.len() as u64) < tool.output_total_bytes
                    {
                        let mb = |n: u64| n as f64 / 1_048_576.0;
                        let loading = self.ui.raw_pending(node) || (self.detail.is_none() && self.ui.loading());
                        let raw_loaded = self.ui.raw(node).is_some();
                        let failed = self.ui.raw_failures.contains(&node);
                        let (label, action) = if failed {
                            ("Could not load output".to_owned(), "Retry")
                        } else if loading {
                            ("Loading full output".to_owned(), "")
                        } else {
                            let label = format!("Showing {:.2} of {:.2} MiB", mb(output.len() as u64), mb(tool.output_total_bytes));
                            (label, if raw_loaded { "" } else { "Show all" })
                        };
                        let rect = Rect::new(x, y, w, self.row_h);
                        let tm = TypeRole::Ui.metrics();
                        let top = y + (self.row_h - tm.line_height) / 2.0;
                        if loading {
                            self.scene.spinner(x + 8.0, y + self.row_h / 2.0, 5.0, self.pal.fg3, self.spinner_phase);
                            self.text(x + 22.0, top, &label, self.pal.fg3, TypeRole::Ui, w - 22.0);
                        } else if raw_loaded {
                            self.text(x, top, &label, self.pal.fg3, TypeRole::Ui, w);
                        } else if self.detail.is_some() {
                            meta_row(
                                self.scene, self.measure, Rect::new(x + 8.0, top, w - 16.0, tm.line_height), tm,
                                [(label.as_str(), self.pal.fg2), (action, self.pal.fg2)],
                                MetaOverflow::Ellipsis, true, FontWeight::Regular,
                            );
                            hit(self.scene, rect, "detail:raw", node.to_string());
                        }
                        y += self.row_h;
                    }
                }
                // The numbers of a stopped retry would be those of the attempt before it. A stop also closes an
                // open approval as denied, though nobody denied it.
                let (exit_code, duration_ms, approval) = if stopped.is_some() {
                    (None, None, None)
                } else {
                    (tool.exit_code, tool.duration_ms, tool.approval_source.as_ref().and_then(approval_label))
                };
                if exit_code.is_some() || approval.is_some() {
                    let tm = TypeRole::mono_meta();
                    let exit_ink = if exit_code.is_some_and(|code| code != 0) { self.pal.red } else { self.pal.fg3 };
                    let parts = [
                        (exit_code.map(|code| format!("exit {code}")), exit_ink),
                        (ms(duration_ms, ""), self.pal.fg3),
                        (approval, self.pal.fg3),
                    ];
                    meta_row(
                        self.scene, self.measure, Rect::new(x, y, w, tm.line_height), tm,
                        parts.into_iter().filter_map(|(part, color)| part.map(|part| (part, color))),
                        MetaOverflow::Ellipsis, true, FontWeight::Regular,
                    );
                    y += tm.line_height;
                }
            }
        }
        y + 6.0
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    body: Rect,
    app: &VfWebApp,
    turn: i64,
    member_session: Option<&str>,
    changes: &[ChangedFileSummary],
    narrow: bool,
) -> (RightStageMetrics, DrawMetrics) {
    let state = app.turn_detail_state().unwrap_or(&app.state);
    let nodes = turn_detail::turn_nodes(state, turn);
    let live = app.turn_detail_target().is_some_and(|(_, live)| live);
    let ui = &app.turn_detail;
    let session_uid = member_session.or_else(|| state.session.as_ref().map(|s| s.uid.as_str()));
    let stored = session_uid.and_then(|uid| {
        let tip = ui.tree_tip.or_else(|| nodes.last().map(|n| n.id))?;
        ui.detail(uid, turn, tip)
    }).map(AsRef::as_ref);
    let preview = stored.is_none().then(|| turn_detail::preview(state, &nodes, live)).flatten();
    let Some(view) = stored.map(|d| &d.wire).or(preview.as_ref()) else {
        scene.text(body.x + 16.0, body.y + 16.0, if ui.failed { "Could not load turn details" } else { "Loading turn details…" },
            pal.fg3, TypeRole::Ui.metrics().size, TypeRole::Ui.metrics().line_height, false, FontWeight::Regular, false, Some(body.w - 32.0));
        return Default::default();
    };
    let coarse = app.modality.coarse_pointer;
    let row_h = if coarse { 44.0 } else { 28.0 };
    let head_h = if coarse { 44.0 } else { 34.0 };
    let actions = [
        (if ui.copied_at.is_some_and(|at| app.now_ms < at + 1_200) { IconId::Check } else { IconId::Copy }, "detail:copy", "Copy"),
        (IconId::Undo, "turn:rewind", "Rewind"),
        (IconId::Branch, "nav:show", "Show in tree"),
    ];
    let read_only = member_session.is_some() || state.is_read_only_member();
    let actions = if read_only { &actions[..1] } else { &actions[..] };
    let compact = narrow && body.w < 360.0 && !read_only;
    let head = Rect::new(body.x, body.y, body.w, head_h);
    let body_top = head.bottom() + 5.0 + if compact && ui.menu { head_h } else { 0.0 };
    let bounds = Rect::new(body.x, body_top, body.w, (body.bottom() - body_top).max(0.0));
    let mut d = Draw {
        scene,
        pal,
        measure,
        bounds,
        row_h,
        well_top: bounds.y,
        hovered: app.hovered_hit_id.as_deref(),
        ui,
        detail: stored,
        spinner_phase: if app.reduced_motion { 0.0 } else { (app.now_ms % 900) as f32 * 0.4 },
        horizontal: BTreeMap::new(),
    };
    let back_tip = if member_session.is_some() { "Back" } else { "Session details" };
    d.button(Rect::new(head.x, head.y, head_h, head.h), IconId::ChevLeft, "detail:back", "", back_tip, true);
    let right = if compact { head_h } else { head_h * actions.len() as f32 };
    let labels = app.team_member_labels();
    let prompt = turn_detail::display_prompt(&view.prompt, nodes.first().copied(), labels.as_ref());
    let title = prompt.lines().next().unwrap_or("");
    let title_w = head.w - head_h - right - 8.0;
    let fits_title = title == prompt
        && nodes.first().is_none_or(|n| n.blobs.is_empty())
        && measure.measure_width(title, TypeRole::Ui.metrics().size, false, FontWeight::Medium) <= title_w;
    d.scene.begin_selectable_text();
    d.scene.label(
        Rect::new(head.x + head_h, head.y + (head.h - 18.0) / 2.0, title_w, 18.0),
        title,
        pal.fg1,
        13.0,
        false,
        FontWeight::Medium,
        TextAlign::Left,
    );
    if fits_title {
        d.scene.record_selectable_text(
            Rect::new(head.x + head_h, head.y + (head.h - 18.0) / 2.0, 0.0, 18.0),
            title,
            measure,
            TypeRole::Ui.metrics(),
            FontWeight::Medium,
        );
        d.scene.selectable_break(0, SpanBreak::Block);
    }
    if compact {
        d.button(Rect::new(head.right() - head_h, head.y, head_h, head.h), IconId::More, "detail:menu", "", "Turn actions", true);
    }
    if !compact || ui.menu {
        for (i, &(icon, action, tip)) in actions.iter().enumerate() {
            let r = Rect::new(head.right() - head_h * (actions.len() - i) as f32, if compact { head.bottom() } else { head.y }, head_h, head_h);
            d.button(r, icon, action, &turn.to_string(), tip, action == "detail:copy" || !app.run_busy());
        }
    }
    d.scene.line(head.x, body_top - 0.5, head.right(), body_top - 0.5, pal.line, HAIRLINE);
    d.scene.push_clip(bounds);
    let x = bounds.x + 17.0;
    let w = (bounds.w - 34.0).max(0.0);
    let top = bounds.y + 12.0 - ui.scroll;
    let (mut y, hidden) =
        if fits_title { (top, 0) } else { d.wrapped(top, &prompt, x, w, if ui.prompt_open { usize::MAX } else { 3 }, pal.fg1) };
    if hidden > 0 {
        d.action(Rect::new(x, y, w, row_h), &format!("+{}", crate::tokens::counted(hidden, "line")), "detail:prompt", "");
        y += row_h;
    }
    if let Some(node) = nodes.first() {
        let attachments = crate::bridge::prompt_attachments(node);
        let thumbs = crate::stream::thumb_layout(&attachments, w, narrow);
        for (idx, (att, rect)) in attachments.iter().zip(&thumbs).enumerate() {
            let r = Rect::new(x + rect.x, y + rect.y, rect.w, rect.h);
            if att.is_image() {
                d.scene.image_cover(&att.content_hash, r, R_CHIP);
                hit(d.scene, r, "viewer:open", format!("{turn}:{idx}"));
            }
        }
        y += thumbs.iter().map(|r| r.bottom()).fold(0.0, f32::max);
    }
    if !fits_title {
        y += 12.0;
    }
    let s = &view.summary;
    let wall = crate::bridge::turn_wall_ms(
        view.created_ms,
        nodes
            .iter()
            .filter(|n| match n.kind {
                NodeKind::ToolCall | NodeKind::ToolResult | NodeKind::Reasoning => true,
                NodeKind::Assistant => !n.body.trim().is_empty(),
                _ => false,
            })
            .map(|n| n.created_ms),
    );
    let clock = (view.created_ms > 0).then(|| format_clock(view.created_ms.saturating_add(app.state.clock_offset_ms).max(0) as u64));
    for (label, value) in [
        ("Model", [s.model.clone(), s.effort.clone(), None]),
        ("Time", [clock, wall.map(format_receipt_duration), ms(s.ttft_ms, "TTFT ")]),
        ("Prefill", [count(s.prompt_tokens, " tok"), prefill_rate(s.prefill_tok_s), None]),
        ("Decode", [count(s.tokens_out, " tok"), rate(s.decode_tok_s), None]),
        ("Cached", cache(s.prompt_tokens, s.cache_read, s.cache_write)),
    ] {
        if value.iter().flatten().all(String::is_empty) {
            continue;
        }
        let label_w = if narrow { 64.0 } else { 76.0 };
        d.text(x, y, label, pal.fg2, TypeRole::Ui, label_w);
        let tm = TypeRole::Mono.metrics();
        meta_row(
            d.scene, measure, Rect::new(x + label_w, y, w - label_w, tm.line_height), tm,
            value.into_iter().flatten().map(|part| (part, pal.fg1)),
            MetaOverflow::Ellipsis, true, FontWeight::Regular,
        );
        y += 22.0;
    }
    y += 8.0;
    let rows = steps(view, &turn_detail::stopped_calls(state, &nodes));
    let section = Rect::new(x, y, w, row_h);
    y += row_h;
    if ui.failed {
        d.text(x, y + 5.0, "Could not load the full turn", pal.fg2, TypeRole::Ui, w - 60.0);
        d.action(Rect::new(x + w - 60.0, y, 60.0, row_h), "Retry", "detail:retry", "");
        y += row_h;
    }
    let sticky_y = section.y.max(bounds.y);
    let mut sticky = None;
    let mut positions = BTreeMap::new();
    for row in &rows {
        let key = row.0.to_string();
        positions.insert(key, y - top);
        let r = Rect::new(x, y, w, row_h);
        d.scene.set_selectable_owner(-row.0, 0);
        if r.y >= sticky_y + row_h {
            d.step_header(r, row);
        }
        let opened = ui.expanded.contains(&row.0);
        y += row_h;
        if opened {
            d.well_top = if r.y < sticky_y + row_h { sticky_y + row_h * 2.0 } else { bounds.y };
            y = d.step_body(Rect::new(x + 8.0, y, (w - 8.0).max(0.0), 0.0), row);
        }
        if opened && r.y < sticky_y + row_h && y > sticky_y + row_h {
            sticky = Some((row, y));
        }
    }
    let files = stored.map_or(&[][..], |Detail { files, .. }| files.as_slice());
    let files_y = y;
    if !files.is_empty() {
        let header = Rect::new(x, y, w, row_h);
        d.section(header, "Files", files.len());
        crate::ui::inert_with_tooltip(
            d.scene,
            header,
            "detail:files",
            "detail:files",
            "Files written by edit and write. Commands are not tracked.",
        );
        y += row_h + 6.0;
        for (idx, file) in files.iter().enumerate() {
            d.scene.set_selectable_owner(i64::MIN, idx as u32);
            positions.insert(format!("file:{}", file.path), y - top);
            let expanded = ui.files.contains(&file.path);
            let opts = DiffCardRenderOpts {
                expanded,
                full_expanded: expanded,
                narrow,
                historical: true,
                mention_read_only: read_only,
                focused_line: app.focused_diff_line.as_ref().map(|(path, idx)| (path.as_str(), *idx)),
                scroll_x: ui.scroll_x.get(&file.path).copied().unwrap_or(0.0),
                ..Default::default()
            };
            let (bottom, max_x) =
                crate::inspector::render_diff_file_card_measured(d.scene, pal, measure, file, x, y, w, &opts, &mut Vec::new());
            d.horizontal.insert(file.path.clone(), max_x);
            if !read_only && changes.iter().any(|f| f.path == file.path) {
                d.button(Rect::new(x + w - row_h, y, row_h, row_h), IconId::Diff, "topbar:changes", &file.path, "Open in Changes", true);
            }
            y = bottom + 6.0;
        }
    }
    if sticky_y < files_y && sticky_y < bounds.bottom() {
        let count = rows.iter().filter(|row| !matches!(row.2, Content::Reply(_))).count();
        d.section(Rect::new(x, sticky_y, w, row_h), "Steps", count);
        let tip = if !rows.is_empty() && rows.iter().all(|r| ui.expanded.contains(&r.0)) { "Collapse all" } else { "Expand all" };
        d.button(Rect::new(x + w - row_h, sticky_y, row_h, row_h), IconId::Steps, "detail:all", "", tip, !rows.is_empty());
        if let Some((row, end)) = sticky {
            let r = Rect::new(x, sticky_y + row_h, w, (end - sticky_y - row_h).min(row_h));
            if r.h >= row_h {
                d.scene.fill_rect(r, pal.bg1, 0.0);
                d.step_header(r, row);
            }
        }
    }
    d.scene.pop_clip();
    (
        RightStageMetrics {
            max_scroll_y: (y - top + 24.0 - bounds.h).max(0.0),
            diff_max_scroll_x: d.horizontal,
            viewport_h: bounds.h,
            ..Default::default()
        },
        DrawMetrics { bounds: body, positions },
    )
}

pub(crate) fn interact(
    ui: &mut TurnInspector,
    view: &TurnDetailView,
    stopped: &BTreeMap<i64, ToolStatus>,
    action: &str,
    key: &str,
) -> Option<String> {
    let rows = steps(view, stopped);
    if action == "detail:all" || key == "e" {
        if rows.iter().all(|row| ui.expanded.contains(&row.0)) {
            ui.expanded.clear();
        } else {
            ui.expanded.extend(rows.iter().map(|row| row.0));
        }
        return None;
    }
    if action == "detail:copy_well" {
        let (id, part) = key.split_once(':')?;
        let id = id.parse::<i64>().ok()?;
        let row = rows.iter().find(|row| row.0 == id)?;
        if let Content::Tool(tool, _) = row.2 {
            return Some(if part == "args" { tool_args(tool) } else { tool_output(tool, ui).to_owned() });
        }
        return None;
    }
    let index = ui.focused.and_then(|id| rows.iter().position(|row| row.0 == id));
    let index = match key {
        "j" => index.map_or(0, |i| (i + 1).min(rows.len().saturating_sub(1))),
        "k" => index.map_or(rows.len().saturating_sub(1), |i| i.saturating_sub(1)),
        _ => index.unwrap_or(0),
    };
    let row = rows.get(index)?;
    ui.focused = Some(row.0);
    match key {
        "j" | "k" => ui.locate = Some(row.0.to_string()),
        "Enter" => {
            if !ui.expanded.remove(&row.0) {
                ui.expanded.insert(row.0);
            }
        }
        "c" => {
            return Some(match row.2 {
                Content::Thought(text) | Content::Reply(text) => text.to_owned(),
                Content::Tool(tool, stopped) => {
                    stopped.and_then(ToolStatus::stopped_sentence).unwrap_or_else(|| tool_output(tool, ui)).to_owned()
                }
            });
        }
        _ => {}
    }
    None
}

#[cfg(test)]
mod tests {
    #[test]
    fn search_step_header_includes_pattern_and_path() {
        for (args, expected) in [
            (serde_json::json!({"pattern": "abc", "path": "src"}), "abc in src"),
            (serde_json::json!({"pattern": "*.rs", "path": "."}), "*.rs"),
        ] {
            assert_eq!(super::step_arg(&args).as_deref(), Some(expected));
        }
    }

    #[test]
    fn the_detail_and_the_receipt_write_a_prefill_rate_alike() {
        for (rate, want) in [(923.8, "924 tok/s"), (1_000.0, "1.0k tok/s"), (12_840.0, "12.8k tok/s")] {
            assert_eq!(super::prefill_rate(Some(rate)).as_deref(), Some(want));
            let receipt = crate::stream::TurnReceipt { prefill_tok_s: Some(rate), ..Default::default() };
            assert_eq!(receipt.items(false), [format!("prefill {want}")]);
        }
        assert_eq!(super::prefill_rate(Some(0.0)), None);
    }

    /// The text of the open detail of one `bash` call that the kernel recorded as denied, and its stop marks.
    fn denied_call_detail(result_kind: &str) -> (String, Vec<String>) {
        use serde_json::json;
        use vf_gpui::scene::DrawCommand;
        let node = |id: i64, kind: &str, meta: serde_json::Value| json!({"id": id, "session_uid": "s", "kind": kind,
            "parent_id": (id > 1).then_some(id - 1), "call_node_id": (id == 3).then_some(2), "body": "go", "created_ms": id, "meta": meta});
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.set_reduced_motion(true);
        app.load_path_snapshot(serde_json::from_value(json!({
            "addr": {"session": "s", "branch": "main"}, "head": 3, "rev": 1, "run": {"id": 7, "epoch": 1, "status": "aborted"},
            "nodes": [node(1, "user", json!({})), node(2, "tool_call", json!({"tool": "bash", "args": {"command": "ls"}})),
                node(3, result_kind, json!({"tool": "bash", "status": "denied", "is_error": true}))],
        })).unwrap());
        app.render_frame(1440.0, 900.0, 1.0);
        app.handle_hit_action("turn:details", "1:2", &mut Vec::new());
        let request = app.take_turn_detail_request().expect("detail request");
        let summary = vf_harness_proto::tree::TurnSummary { turn_node_id: 1, tip_node_id: request.tip, ..Default::default() };
        let telemetry = vf_harness_proto::tree::TurnStepTelemetry::default();
        app.finish_turn_detail_request(request.generation, true, json!({
            "turn_node_id": 1, "tip_node_id": request.tip, "prompt": "go", "created_ms": 1, "summary": summary, "files": [],
            "steps": [{"step_index": 1, "reasoning": "", "text": "", "telemetry": telemetry, "tool_calls": [{
                "call_node_id": 2, "result_node_id": 3, "tool": "bash", "args": {"command": "ls"}, "output": "", "output_total_bytes": 0,
                "output_truncated": false, "is_error": true, "approval_source": {"kind": "denied"}}]}],
        }).to_string());
        assert!(!app.turn_detail.failed, "the response decodes");
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        let text = frame.scene.all_commands().filter_map(|command| match command {
            DrawCommand::Text { text, .. } => Some(text.as_str()),
            _ => None,
        }).collect::<Vec<_>>().join("\n");
        let marks = frame.scene.hit_regions.iter().filter(|hit| hit.action == "detail:stopped")
            .map(|hit| frame.scene.tooltips[&hit.id].label.clone()).collect();
        (text, marks)
    }

    #[test]
    fn a_call_stopped_while_it_awaits_approval_is_not_shown_as_denied() {
        let (text, marks) = denied_call_detail("skipped_tool_result");
        assert_eq!(marks, ["Skipped"]);
        assert!(text.contains("This call did not run on this branch."), "{text}");
        assert!(!text.lines().any(|line| line == "denied"), "{text}");
    }

    #[test]
    fn a_call_that_a_person_denies_is_shown_as_denied() {
        let (text, marks) = denied_call_detail("tool_result");
        assert!(marks.is_empty(), "{marks:?}");
        assert!(text.lines().any(|line| line == "denied"), "{text}");
    }
}
