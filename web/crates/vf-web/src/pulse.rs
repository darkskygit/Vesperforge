use std::collections::VecDeque;

use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HitHoverStyle, PathData, SceneBuilder, TextAlign};
use vf_gpui::text::{TextMeasurer, TypeMetrics};

use crate::layout_row::{HRow, PULSE_GAP, PULSE_PAD_X, PULSE_PH_GAP, SPINNER_BOX, SPINNER_R, STAGE_TRACK_W};
use crate::tokens::{HAIRLINE, PULSE_BAR_H, Palette2026, R_CHIP, RectExt, TypeRole, truncate_end};
use crate::ui::{ButtonHit, ButtonKind, ButtonSpec, ButtonTrailing, Keycaps, hit_styled, label_in};

/// 6 Pulse Bar states (`r2-fable-unified.md` §1.2 & `2026-deck-states-light.png`) plus Team pulse.
#[derive(Clone, Debug, PartialEq)]
pub enum PulseState {
    Idle,
    LoadingWeights {
        percent: f32,
        elapsed_s: f32,
    },
    Prefilling {
        /// `completed` of `total` prompt tokens, when the engine reports chunk progress.
        progress: Option<(u64, u64)>,
        /// Prefill rate from the last two progress events. `None` before the second one.
        tok_s: Option<f32>,
        sparkline: Vec<f32>,
        cached_percent: Option<u8>,
        elapsed_s: f32,
    },
    Decoding {
        /// Decode rate. `None` before two stream frames arrived.
        tok_s: Option<f32>,
        sparkline: Vec<f32>,
        cached_percent: Option<u8>,
        /// The final prefill rate of this model call.
        prefill_tok_s: Option<f32>,
        elapsed_s: f32,
    },
    RunningTool {
        command: String,
        elapsed_s: f32,
    },
    WaitingJob { stage: &'static str, target: String, elapsed_ms: u64 },
    /// A branch summary run writes the summary of the abandoned turns.
    Summarizing { elapsed_s: f32 },
    ApprovalOutOfView {
        command: String,
        approval_id: String,
        /// Whether the call may be allowed from the bar at all. The bar still hides `Allow once`
        /// when the command does not fit on one line.
        allow_inline: bool,
    },
    /// Out-of-view pending `ask_user` question card: icon, question text, click jumps to card.
    QuestionOutOfView {
        question: String,
        call_node_id: i64,
    },
    TeamRunning {
        running_count: usize,
        member_count: usize,
        elapsed_s: u32,
    },
}

impl PulseState {
    /// Whether the bar shows a run at work. A pause card out of view names what a parked run waits
    /// for, so the Deck keeps `Send` as it does while the card is in view.
    pub fn shows_work(&self) -> bool {
        !matches!(self, Self::Idle | Self::QuestionOutOfView { .. } | Self::ApprovalOutOfView { .. })
    }

    pub fn height(&self) -> f32 {
        match self {
            Self::Idle => 0.0,
            _ => PULSE_BAR_H,
        }
    }
}

/// Rate window of the live `tok/s` figures. A window always keeps its last two points, so a
/// slow chunked prefill still has a rate.
const RATE_WINDOW_MS: u64 = 2500;
const SPARK_SAMPLE_MS: u64 = 250;
const SPARK_LEN: usize = 24;

/// Live rates of the active branch's run: decode `tok/s` counted from stream delta frames and
/// prefill `tok/s` from chunk progress events, each with its speed line samples.
#[derive(Clone, Debug, Default)]
pub struct TelemetryTracker {
    /// The run the figures belong to: session, branch and run id.
    pub run: Option<(String, String, i64)>,
    pub run_started_ms: Option<u64>,
    /// How long the run had been going when this page first saw it.
    pub prior_elapsed_ms: u64,
    pub first_token_ms: Option<u64>,
    pub last_sample_ms: Option<u64>,
    pub total_tokens: u64,
    pub window: VecDeque<(u64, u64)>,
    pub sparkline: Vec<f32>,
    /// `(ms, completed)` of recent prefill progress events.
    pub prefill_points: VecDeque<(u64, u64)>,
    pub prefill_sparkline: Vec<f32>,
    pub prefill_tok_s: Option<f32>,
    pub cached_percent: Option<u8>,
}

fn push_sample(line: &mut Vec<f32>, value: f32) {
    line.push(value);
    if line.len() > SPARK_LEN {
        line.remove(0);
    }
}

impl TelemetryTracker {
    /// Starts fresh figures when `run` is not the run they belong to. Returns whether it did.
    pub fn ensure_run(&mut self, run: (&str, &str, i64), now_ms: u64) -> bool {
        if self
            .run
            .as_ref()
            .is_some_and(|(s, b, id)| s == run.0 && b == run.1 && *id == run.2)
        {
            return false;
        }
        *self = Self {
            run: Some((run.0.to_owned(), run.1.to_owned(), run.2)),
            run_started_ms: Some(now_ms),
            ..Self::default()
        };
        true
    }

    /// Like `ensure_run`, for a run that started `prior_ms` before this page saw it.
    pub fn ensure_run_with_prior(&mut self, run: (&str, &str, i64), now_ms: u64, prior_ms: u64) -> bool {
        let fresh = self.ensure_run(run, now_ms);
        if fresh {
            self.prior_elapsed_ms = prior_ms;
        }
        fresh
    }

    /// The run's time so far, when the figures belong to `run`.
    pub fn run_elapsed_ms(&self, run: (&str, &str, i64), now_ms: u64) -> Option<u64> {
        let (s, b, id) = self.run.as_ref()?;
        let t0 = self.run_started_ms.filter(|_| s == run.0 && b == run.1 && *id == run.2)?;
        Some(self.prior_elapsed_ms.saturating_add(now_ms.saturating_sub(t0)))
    }

    /// Counts one stream delta frame. The engine sends about one token per frame, so the frame
    /// count is the token count. The first rate, at the second frame, records a speed line
    /// sample at once.
    pub fn record_delta(&mut self, now_ms: u64) {
        if self.first_token_ms.is_none() {
            self.first_token_ms = Some(now_ms);
        }
        self.total_tokens = self.total_tokens.saturating_add(1);
        self.window.push_back((now_ms, 1));
        while self.window.len() > 2
            && self
                .window
                .front()
                .is_some_and(|&(ts, _)| now_ms.saturating_sub(ts) > RATE_WINDOW_MS)
        {
            self.window.pop_front();
        }
        if self
            .last_sample_ms
            .is_none_or(|last| now_ms.saturating_sub(last) >= SPARK_SAMPLE_MS)
            && let Some(tps) = self.tok_per_sec()
        {
            self.last_sample_ms = Some(now_ms);
            push_sample(&mut self.sparkline, tps);
        }
    }

    /// The decode rate over the window: frames after the first one over the time between the
    /// first and the newest. `None` until two frames arrived at different times.
    pub fn tok_per_sec(&self) -> Option<f32> {
        let (&(oldest, first), &(newest, _)) = (self.window.front()?, self.window.back()?);
        if self.window.len() < 2 || newest <= oldest {
            return None;
        }
        let sum: u64 = self.window.iter().map(|&(_, t)| t).sum();
        Some((sum - first) as f32 / ((newest - oldest) as f32 / 1000.0))
    }

    /// Starts the rates of the next model call of the same run, after a tool step. The run, its
    /// start and the cache share stay.
    pub fn begin_step(&mut self) {
        *self = Self {
            run: self.run.take(),
            run_started_ms: self.run_started_ms,
            prior_elapsed_ms: self.prior_elapsed_ms,
            cached_percent: self.cached_percent,
            ..Self::default()
        };
    }

    /// Records a prefill progress event. A count lower than the last one is the next model
    /// call, which starts a new rate.
    pub fn record_prefill(&mut self, completed: u64, now_ms: u64) {
        if self.prefill_points.back().is_some_and(|&(_, c)| completed < c) {
            self.prefill_points.clear();
            self.prefill_sparkline.clear();
            self.prefill_tok_s = None;
        }
        if self.prefill_points.back().is_some_and(|&(_, c)| c == completed) {
            return;
        }
        self.prefill_points.push_back((now_ms, completed));
        while self.prefill_points.len() > 2
            && self
                .prefill_points
                .front()
                .is_some_and(|&(ts, _)| now_ms.saturating_sub(ts) > RATE_WINDOW_MS)
        {
            self.prefill_points.pop_front();
        }
        if let (Some(&(t0, c0)), Some(&(t1, c1))) = (self.prefill_points.front(), self.prefill_points.back())
            && self.prefill_points.len() >= 2
            && t1 > t0
        {
            let rate = (c1 - c0) as f32 / ((t1 - t0) as f32 / 1000.0);
            self.prefill_tok_s = Some(rate);
            push_sample(&mut self.prefill_sparkline, rate);
        }
    }
}

/// A prefill rate: `1.9k` from 1000 up, else a whole number.
pub fn format_prefill_rate(tok_s: f32) -> String {
    if tok_s >= 1000.0 {
        format!("{:.1}k", tok_s / 1000.0)
    } else {
        format!("{tok_s:.0}")
    }
}

/// Renders the `28px` Pulse Bar at the top edge of the Command Deck.
/// Narrowest command an approval bar still shows.
const MIN_COMMAND_W: f32 = 40.0;

pub fn render_pulse_bar(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    pulse: &PulseState,
    rect: Rect,
    now_ms: u64,
    narrow: bool,
    keys: Keycaps,
) {
    if matches!(pulse, PulseState::Idle) || rect.h <= 0.0 {
        return;
    }

    // Bottom hairline separating pulse bar from input area
    scene.line(
        rect.x,
        rect.bottom() - 0.5,
        rect.right(),
        rect.bottom() - 0.5,
        pal.line,
        HAIRLINE,
    );

    let ui_tm = TypeRole::Ui.metrics();
    let mono_tm = TypeRole::Mono.metrics();
    let mut row = HRow::new(rect, PULSE_PAD_X, PULSE_PAD_X + 2.0, PULSE_GAP);
    let cy = row.cy;
    // Every part takes the full bar height, so text and icons share the bar's center line.
    let line = |x: f32, w: f32| Rect::new(x, rect.y, w, rect.h);

    match pulse {
        PulseState::Idle => {}
        PulseState::LoadingWeights { percent, elapsed_s } => {
            let pct = percent.clamp(0.0, 100.0);
            let tx = row.alloc_left(STAGE_TRACK_W, None);
            draw_stage_track(scene, pal, tx, cy, 0, pct);
            row.left_text(scene, measurer, "Loading weights", pal.fg1, mono_tm.size, ui_tm.line_height, false, FontWeight::Medium, None);
            let pct_s = format!("{:.0}%", pct);
            row.left_text(scene, measurer, &pct_s, pal.fg1, ui_tm.size, mono_tm.line_height, true, FontWeight::Medium, None);
            let el_s = format!("{elapsed_s:.1}s");
            row.right_text(scene, measurer, &el_s, pal.fg2, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, None);
            // Determinate 2px progress line on bottom divider
            let prog_w = (rect.w * (pct / 100.0)).clamp(0.0, rect.w);
            scene.fill_rect(Rect::new(rect.x, rect.bottom() - 2.0, prog_w, 2.0), pal.progress, crate::tokens::capsule_radius(2.0));
        }
        PulseState::Prefilling {
            progress,
            tok_s,
            sparkline,
            cached_percent,
            elapsed_s,
        } => {
            // Without chunk progress the whole stage segment is solid and only the timer moves.
            let frac = progress.map_or(1.0, |(completed, total)| (completed as f32 / total as f32).clamp(0.0, 1.0));
            let tx = row.alloc_left(STAGE_TRACK_W, None);
            draw_stage_track(scene, pal, tx, cy, 1, frac * 100.0);
            row.left_text(scene, measurer, "Prefilling", pal.fg1, mono_tm.size, ui_tm.line_height, false, FontWeight::Medium, None);
            let elapsed = format!("{elapsed_s:.1}s");
            let rate = progress.and(tok_s.map(format_prefill_rate));
            let count = progress.filter(|_| !narrow).map(|(completed, total)| {
                format!("{} of {}", crate::composer::format_tokens(completed), crate::composer::format_tokens(total))
            });
            let cached = if narrow { None } else { positive_percent(*cached_percent) };
            draw_telemetry_tail(scene, pal, measurer, &mut row, narrow, rate.as_deref(),
                progress.map(|_| sparkline.as_slice()),
                count.as_deref().map(|count| (None, count)), cached.as_deref(), &elapsed);
            if progress.is_some() {
                scene.fill_rect(Rect::new(rect.x, rect.bottom() - 2.0, rect.w * frac, 2.0), pal.progress, crate::tokens::capsule_radius(2.0));
            }
        }
        PulseState::Decoding {
            tok_s,
            sparkline,
            cached_percent,
            prefill_tok_s,
            elapsed_s,
        } => {
            let tx = row.alloc_left(STAGE_TRACK_W, None);
            draw_stage_track(scene, pal, tx, cy, 2, 100.0);
            row.left_text(scene, measurer, "Decoding", pal.fg1, mono_tm.size, ui_tm.line_height, false, FontWeight::Medium, None);
            let rate = tok_s.map(|rate| format!("{rate:.1}"));
            let elapsed = format!("{elapsed_s:.1}s");
            let prefill = if narrow { None } else {
                prefill_tok_s.map(|rate| format!("{} tok/s", format_prefill_rate(rate)))
            };
            let cached = if narrow { None } else { positive_percent(*cached_percent) };
            draw_telemetry_tail(scene, pal, measurer, &mut row, narrow, rate.as_deref(), Some(sparkline),
                prefill.as_deref().map(|prefill| (Some("prefill"), prefill)), cached.as_deref(), &elapsed);
        }
        PulseState::RunningTool { command, elapsed_s } => {
            let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
            row.left_spinner_box(scene, SPINNER_BOX, SPINNER_R, pal.activity, phase, None);
            row.left_text(scene, measurer, "Running", pal.fg1, mono_tm.size, ui_tm.line_height, false, FontWeight::Medium, Some(PULSE_PH_GAP));
            let el_s = format!("{elapsed_s:.1}s");
            row.right_text(scene, measurer, &el_s, pal.fg2, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, None);
            let cmd_max = (row.remaining_w() - PULSE_GAP * 2.0).max(40.0);
            let cmd = truncate_end(measurer, command, mono_tm.size, true, cmd_max);
            let cx = row.alloc_left(cmd_max, None);
            label_in(scene, line(cx, cmd_max), cmd, pal.fg1, mono_tm, FontWeight::Regular, TextAlign::Left);
        }
        PulseState::WaitingJob { stage, target, elapsed_ms } => {
            let ix = row.alloc_left(16.0, None);
            scene.icon(vf_gpui::scene::IconId::Clock, line(ix, 16.0).centered(16.0, 16.0),
                pal.fg2, vf_gpui::scene::ICON_STROKE);
            row.left_text(scene, measurer, stage, pal.fg1, mono_tm.size, ui_tm.line_height, false,
                FontWeight::Medium, Some(PULSE_PH_GAP));
            let elapsed = crate::proc_popover::elapsed_text(*elapsed_ms);
            row.right_text(scene, measurer, &elapsed, pal.fg2, mono_tm.size, mono_tm.line_height,
                true, FontWeight::Regular, None);
            let target_w = row.remaining_w().max(0.0);
            let target = truncate_end(measurer, target, mono_tm.size, true, target_w);
            label_in(scene, line(row.alloc_left(target_w, None), target_w), target, pal.fg2, mono_tm,
                FontWeight::Regular, TextAlign::Left);
        }
        PulseState::ApprovalOutOfView {
            command,
            approval_id,
            allow_inline,
        } => {
            row.left_dot_box(scene, 7.0, 7.0, pal.amber_dot, None);
            row.left_text(scene, measurer, "Awaiting approval", pal.amber, mono_tm.size, ui_tm.line_height, false, FontWeight::Medium, Some(PULSE_PH_GAP));

            // Right buttons: `Allow once ⌘↵` (accent) + `Jump`.
            // Hide `Allow once` when the bar cannot show a command preview, preventing blind approval.
            let allow_key = keys.chord("Mod+Enter");
            let allow = ButtonSpec::new(ButtonKind::Primary.style().compact(), "Allow once").meta();
            let allow = if keys.hide_shortcuts { allow } else { allow.trailing(ButtonTrailing::Hint(&allow_key)) };
            let allow_w = allow.width(measurer);

            let jump = ButtonSpec::new(ButtonKind::Secondary.style().compact(), "Jump").meta();
            let jump_w = jump.width(measurer);
            let both_cmd_max = (row.remaining_w() - allow_w - 14.0 - jump_w - PULSE_GAP - 10.0).max(0.0);
            let show_allow = *allow_inline
                && !command.trim().is_empty()
                && !command.contains(['\n', '\r'])
                && measurer.measure_width(command, mono_tm.size, true) <= both_cmd_max;
            if show_allow {
                let ax0 = row.alloc_right(allow_w, None);
                allow.render(scene, pal, measurer, Rect::new(ax0, cy - 11.0, allow_w, 22.0),
                    Some(ButtonHit::new("approval:allow_once", approval_id)));
            }

            let jx0 = row.alloc_right(jump_w, Some(14.0));
            let jump_id = format!("pulse:jump:{approval_id}");
            jump.render(scene, pal, measurer, Rect::new(jx0, cy - 11.0, jump_w, 22.0),
                Some(ButtonHit { id: Some(&jump_id), ..ButtonHit::new("pulse:jump_approval", approval_id) }));
            // A narrow bar drops a truncated preview rather than run it under the buttons,
            // while an untruncated command that enabled `Allow once` is always drawn in full.
            let cmd_max = (row.remaining_w() - PULSE_GAP - 10.0).max(0.0);
            if !command.trim().is_empty() && (show_allow || cmd_max >= MIN_COMMAND_W) {
                let cmd = truncate_end(measurer, command, mono_tm.size, true, cmd_max);
                let cx = row.alloc_left(cmd_max, None);
                label_in(scene, line(cx, cmd_max), cmd, pal.fg1, mono_tm, FontWeight::Regular, TextAlign::Left);
            }
        }
        PulseState::QuestionOutOfView {
            question,
            call_node_id,
        } => {
            row.left_dot_box(scene, 7.0, 7.0, pal.amber_dot, None);
            let icon_x = row.alloc_left(16.0, Some(6.0));
            scene.icon(
                vf_gpui::scene::IconId::Chat,
                line(icon_x, 16.0).centered(16.0, 16.0),
                pal.amber,
                vf_gpui::scene::ICON_STROKE,
            );
            let q_max = (row.remaining_w() - PULSE_GAP).max(40.0);
            let shown = truncate_end(measurer, question, ui_tm.size, false, q_max);
            let qx = row.alloc_left(q_max, Some(6.0));
            label_in(scene, line(qx, q_max), shown, pal.fg1, ui_tm, FontWeight::Medium, TextAlign::Left);
            hit_styled(
                scene,
                rect,
                "pulse:jump_question",
                call_node_id.to_string(),
                HitHoverStyle::Neutral { radius: R_CHIP },
            );
        }
        PulseState::Summarizing { elapsed_s } => {
            let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
            row.left_spinner_box(scene, SPINNER_BOX, SPINNER_R, pal.activity, phase, None);
            row.left_text(scene, measurer, "Summarizing", pal.fg1, mono_tm.size, ui_tm.line_height, false, FontWeight::Medium, Some(PULSE_PH_GAP));
            let el_s = format!("{elapsed_s:.1}s");
            row.right_text(scene, measurer, &el_s, pal.fg2, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, None);
        }
        PulseState::TeamRunning {
            running_count,
            member_count,
            elapsed_s,
        } => {
            let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
            row.left_spinner_box(scene, SPINNER_BOX, SPINNER_R, pal.activity, phase, None);
            let title = format!("{running_count} of {member_count} running");
            row.left_text(scene, measurer, &title, pal.fg1, mono_tm.size, ui_tm.line_height, false, FontWeight::Medium, Some(PULSE_PH_GAP));
            let (mins, secs) = (elapsed_s / 60, elapsed_s % 60);
            let el_s = if mins > 0 { format!("{mins}m {secs:02}s") } else { format!("{secs}s") };
            row.right_text(scene, measurer, &el_s, pal.fg2, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, None);
        }
    }
}

fn draw_stage_track(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    x: f32,
    cy: f32,
    active_idx: usize,
    active_pct: f32,
) {
    let seg_w = 16.0;
    let seg_h = 3.0;
    let gap = 3.0;
    for i in 0..3 {
        let sx = x + (i as f32) * (seg_w + gap);
        let seg = Rect::new(sx, cy - seg_h * 0.5, seg_w, seg_h);
        if i < active_idx {
            scene.fill_rect(seg, pal.fg3, crate::tokens::capsule_radius(3.0));
        } else if i == active_idx {
            scene.fill_rect(seg, pal.line2, crate::tokens::capsule_radius(3.0));
            let fill_w = (seg_w * (active_pct.clamp(0.0, 100.0) / 100.0)).max(2.0);
            scene.fill_rect(Rect::new(seg.x, seg.y, fill_w, seg_h), pal.progress, crate::tokens::capsule_radius(3.0));
        } else {
            scene.fill_rect(seg, pal.line2, crate::tokens::capsule_radius(3.0));
        }
    }
}

fn draw_sparkline(
    scene: &mut SceneBuilder,
    rect: Rect,
    samples: &[f32],
    color: vf_gpui::theme::Color,
) {
    if samples.len() < 2 {
        return;
    }
    let raw_min = samples.iter().copied().fold(f32::INFINITY, f32::min);
    let raw_max = samples.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    // Match prototype scale (`mn=34, mx=56`) so normal tok/s jitter has ~6px amplitude.
    let (min_v, max_v) = if raw_min >= 30.0 && raw_max <= 68.0 {
        (34.0_f32.min(raw_min - 2.0), 56.0_f32.max(raw_max + 2.0))
    } else {
        let pad = ((raw_max - raw_min) * 0.25).max(2.0);
        (raw_min - pad, raw_max + pad)
    };
    let span = (max_v - min_v).max(1.0);
    let mut path = PathData::new();
    for (idx, &val) in samples.iter().enumerate() {
        let px = rect.x + (idx as f32 / (samples.len() - 1) as f32) * rect.w;
        let norm = ((val - min_v) / span).clamp(0.0, 1.0);
        let py = rect.bottom() - 2.0 - norm * (rect.h - 4.0);
        if idx == 0 {
            path = path.move_to(px, py);
        } else {
            path = path.line_to(px, py);
        }
    }
    scene.path(&path, color, Some(1.5));
}

/// `94%` for a cache share above zero. A zero share is explained only in the context popover.
fn positive_percent(percent: Option<u8>) -> Option<String> {
    percent.filter(|&p| p > 0).map(|p| format!("{p}%"))
}

/// Width of the speed line slot. The slot stays while a rate shows, so nothing moves when the
/// line appears.
const SPARK_W: f32 = 64.0;

/// The speed line, or a muted baseline until it has two samples.
fn draw_speed_line(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, samples: &[f32]) {
    if samples.len() < 2 {
        scene.fill_rect(Rect::new(rect.x, rect.y + rect.h * 0.5 - 0.75, rect.w, 1.5), pal.line2, crate::tokens::capsule_radius(1.5));
    } else {
        draw_sparkline(scene, rect, samples, pal.activity);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_telemetry_tail(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    row: &mut HRow,
    narrow: bool,
    rate: Option<&str>,
    sparkline: Option<&[f32]>,
    detail: Option<(Option<&str>, &str)>,
    cached: Option<&str>,
    elapsed: &str,
) {
    let ui_tm = TypeRole::Ui.metrics();
    let mono_tm = TypeRole::Mono.metrics();
    let label_tm = TypeRole::Meta.metrics();
    let gap = if narrow { Some(9.0) } else { None };
    let band = row.rect;
    let line = |x: f32, w: f32| Rect::new(x, band.y, w, band.h);
    let elapsed_w = measurer.measure_width(elapsed, mono_tm.size, true);

    if let Some(rate) = rate {
        let unit_w = measurer.measure_width("tok/s", mono_tm.size, false);
        let rate_max = (row.remaining_w() - gap.unwrap_or(PULSE_GAP) - 3.5 - unit_w
            - PULSE_GAP - elapsed_w).max(0.0);
        let rate_w = measurer.measure_weighted(rate, ui_tm.size, true, FontWeight::Medium);
        let x = row.alloc_left(rate_w.min(rate_max), gap);
        let rate_tm = TypeMetrics { size: ui_tm.size, ..mono_tm };
        label_in(scene, line(x, rate_w.min(rate_max)), rate, pal.fg1, rate_tm, FontWeight::Medium, TextAlign::Left);
        row.left_text(scene, measurer, "tok/s", pal.fg3, mono_tm.size, mono_tm.line_height,
            false, FontWeight::Regular, Some(3.5));
    }

    // Keep the timer and the left phrase separated by a full gap. Reserve the speed line
    // before optional right-side metrics, shedding the leading metric first, then cache.
    let mut metrics = [cached.map(|text| (Some("cached"), text)), detail].map(|pair| {
        pair.map(|(label, value)| {
            let label = label.map(|text| (text, measurer.measure_width(text, label_tm.size, false)));
            let value_w = measurer.measure_width(value, mono_tm.size, true);
            let width = PULSE_GAP + value_w + label.map_or(0.0, |(_, w)| 4.0 + w);
            (label, value, value_w, width)
        })
    });
    let available = row.remaining_w() - PULSE_GAP;
    let mut metrics_w = elapsed_w + metrics.iter().flatten().map(|pair| pair.3).sum::<f32>();
    let spark_need = sparkline.map_or(0.0, |_| SPARK_W + gap.unwrap_or(PULSE_GAP));
    for metric in metrics.iter_mut().rev() {
        if metrics_w + spark_need > available && let Some((_, _, _, width)) = metric.take() {
            metrics_w -= width;
        }
    }
    if let Some(samples) = sparkline && metrics_w + spark_need <= available {
        let sx = row.alloc_left(SPARK_W, gap);
        draw_speed_line(scene, pal, line(sx, SPARK_W).centered(SPARK_W, 14.0), samples);
    }

    let mut x = row.right_x() - elapsed_w;
    label_in(scene, line(x, elapsed_w), elapsed, pal.fg2, mono_tm, FontWeight::Regular, TextAlign::Left);
    for (label, value, value_w, _) in metrics.into_iter().flatten() {
        x -= PULSE_GAP;
        x -= value_w;
        label_in(scene, line(x, value_w), value, pal.fg2, mono_tm, FontWeight::Regular, TextAlign::Left);
        if let Some((label, label_w)) = label {
            x -= 4.0 + label_w;
            label_in(scene, line(x, label_w), label, pal.fg3, label_tm, FontWeight::Regular, TextAlign::Left);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::scene::DrawCommand;

    struct Fixed;

    impl TextMeasurer for Fixed {
        fn measure_width(&self, text: &str, size: f32, _mono: bool) -> f32 {
            text.chars().count() as f32 * size * 0.55
        }

        fn measure_weighted(&self, text: &str, size: f32, mono: bool, _weight: FontWeight) -> f32 {
            self.measure_width(text, size, mono)
        }
    }

    fn draw(pulse: &PulseState, narrow: bool) -> vf_gpui::scene::SceneFrame {
        draw_at_width(pulse, if narrow { 390.0 } else { 760.0 }, narrow)
    }

    fn draw_at_width(pulse: &PulseState, width: f32, narrow: bool) -> vf_gpui::scene::SceneFrame {
        let pal = Palette2026::for_mode(vf_gpui::theme::ThemeMode::Light);
        let mut scene = SceneBuilder::new(900.0, 200.0, 1.0);
        render_pulse_bar(&mut scene, &pal, &Fixed, pulse, Rect::new(0.0, 0.0, width, PULSE_BAR_H), 0, narrow, Keycaps::default());
        scene.finish()
    }

    fn texts(frame: &vf_gpui::scene::SceneFrame) -> Vec<String> {
        frame
            .all_commands()
            .filter_map(|c| match c {
                DrawCommand::Text { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect()
    }

    fn paths(frame: &vf_gpui::scene::SceneFrame) -> usize {
        frame.all_commands().filter(|c| matches!(c, DrawCommand::Path { .. })).count()
    }

    #[test]
    fn telemetry_counts_frames_from_the_second_frame_and_starts_fresh_per_run() {
        let mut t = TelemetryTracker::default();
        assert!(t.ensure_run(("s", "main", 1), 1_000));
        t.record_delta(1_000);
        assert_eq!((t.tok_per_sec(), t.sparkline.len()), (None, 0), "one frame has no rate and no sample");
        t.record_delta(1_100);
        assert_eq!((t.tok_per_sec(), t.sparkline.len()), (Some(10.0), 1), "the second frame samples at once");
        for i in 2..=10 {
            t.record_delta(1_000 + i * 100);
        }
        assert_eq!(t.total_tokens, 11);
        assert_eq!(t.tok_per_sec(), Some(10.0));
        assert!(!t.ensure_run(("s", "main", 1), 2_000));
        assert!(t.ensure_run(("s", "main", 2), 3_000));
        assert_eq!((t.total_tokens, t.sparkline.len(), t.run_started_ms), (0, 0, Some(3_000)));
    }

    #[test]
    fn a_tool_step_starts_the_next_calls_rates_within_one_run() {
        let mut t = TelemetryTracker::default();
        t.ensure_run(("s", "main", 1), 0);
        t.cached_percent = Some(90);
        t.record_prefill(0, 0);
        t.record_prefill(4_000, 2_000);
        for i in 0..20 {
            t.record_delta(3_000 + i * 50);
        }
        assert_eq!(t.prefill_tok_s, Some(2_000.0));
        assert_eq!(t.tok_per_sec(), Some(20.0));
        t.begin_step();
        assert_eq!((t.run.clone(), t.run_started_ms, t.cached_percent), (Some(("s".to_owned(), "main".to_owned(), 1)), Some(0), Some(90)));
        assert_eq!((t.prefill_tok_s, t.tok_per_sec()), (None, None));
        assert!(t.sparkline.is_empty() && t.prefill_sparkline.is_empty());
        // The first frame of the next call, long after the last one, adds no collapsed rate.
        t.record_delta(60_000);
        assert_eq!((t.tok_per_sec(), t.sparkline.len()), (None, 0));
        t.record_delta(60_025);
        assert_eq!(t.tok_per_sec(), Some(40.0));
    }

    #[test]
    fn prefill_rate_needs_two_points_keeps_a_slow_pair_and_restarts_per_call() {
        let mut t = TelemetryTracker::default();
        t.record_prefill(0, 0);
        assert_eq!(t.prefill_tok_s, None);
        t.record_prefill(8_000, 4_000);
        assert_eq!(t.prefill_tok_s, Some(2_000.0), "points further apart than the window still give a rate");
        t.record_prefill(8_000, 4_500);
        assert_eq!(t.prefill_points.len(), 2, "a repeated count adds no point");
        t.record_prefill(12_000, 6_000);
        assert_eq!(t.prefill_tok_s, Some(2_000.0));
        t.record_prefill(1_000, 7_000);
        assert_eq!((t.prefill_tok_s, t.prefill_sparkline.len()), (None, 0), "a lower count is the next call");
        assert_eq!(format_prefill_rate(1_934.0), "1.9k");
        assert_eq!(format_prefill_rate(812.4), "812");
    }

    #[test]
    fn prefill_and_decode_share_one_phrase_with_a_fixed_speed_line_slot() {
        // No chunk progress: only the stage name, the solid segment and the timer.
        let bare = draw(&PulseState::Prefilling { progress: None, tok_s: None, sparkline: Vec::new(), cached_percent: Some(0), elapsed_s: 1.2 }, false);
        let words = texts(&bare);
        assert!(words.iter().any(|t| t == "Prefilling") && words.iter().any(|t| t == "1.2s"));
        assert!(!words.iter().any(|t| t == "tok/s" || t.contains(" of ") || t == "cached" || t == "0%"), "{words:?}");
        assert_eq!(paths(&bare), 0);

        // The first progress point: no rate yet, the slot shows a baseline.
        let first = draw(&PulseState::Prefilling { progress: Some((0, 140_000)), tok_s: None, sparkline: Vec::new(), cached_percent: Some(54), elapsed_s: 0.4 }, false);
        let words = texts(&first);
        assert!(words.iter().any(|t| t == "0 of 140k") && words.iter().any(|t| t == "cached"));
        assert!(!words.iter().any(|t| t == "tok/s"));
        assert_eq!(paths(&first), 0);

        let steady = draw(&PulseState::Prefilling { progress: Some((64_000, 140_000)), tok_s: Some(1_900.0), sparkline: vec![1_800.0, 1_900.0], cached_percent: Some(54), elapsed_s: 3.2 }, false);
        let words = texts(&steady);
        assert!(words.iter().any(|t| t == "1.9k") && words.iter().any(|t| t == "tok/s") && words.iter().any(|t| t == "64k of 140k"));
        assert_eq!(paths(&steady), 1);

        let decoding = |sparkline: Vec<f32>, narrow: bool| draw(&PulseState::Decoding { tok_s: Some(47.3), sparkline, cached_percent: Some(94), prefill_tok_s: Some(1_900.0), elapsed_s: 12.4 }, narrow);
        let start = decoding(vec![4.0], false);
        assert_eq!(paths(&start), 0, "one sample draws the baseline");
        let words = texts(&start);
        for w in ["Decoding", "47.3", "tok/s", "prefill", "1.9k tok/s", "cached", "94%", "12.4s"] {
            assert!(words.iter().any(|t| t == w), "{w} missing from {words:?}");
        }
        assert_eq!(paths(&decoding(vec![40.0, 47.0], false)), 1);
        let narrow = texts(&decoding(vec![40.0, 47.0], true));
        assert!(!narrow.iter().any(|t| t == "prefill" || t == "cached"), "{narrow:?}");
    }

    #[test]
    fn decode_metrics_retreat_in_priority_order_as_the_bar_narrows() {
        let pulse = PulseState::Decoding {
            tok_s: Some(47.3), sparkline: vec![40.0, 47.3], cached_percent: Some(94),
            prefill_tok_s: Some(1900.0), elapsed_s: 12.4,
        };
        for (width, prefill, cached, speed) in [
            (760.0, true, true, 1), (460.0, false, true, 1),
            (385.0, false, false, 1), (320.0, false, false, 0),
        ] {
            let frame = draw_at_width(&pulse, width, false);
            let labels = texts(&frame);
            for label in ["Decoding", "47.3", "tok/s", "12.4s"] {
                assert!(labels.iter().any(|text| text == label), "{width}: {labels:?}");
            }
            assert_eq!(labels.iter().any(|text| text == "prefill"), prefill, "{width}");
            assert_eq!(labels.iter().any(|text| text == "cached"), cached, "{width}");
            assert_eq!(paths(&frame), speed, "{width}");
        }
    }

    #[test]
    fn approval_pulse_hides_allow_once_when_command_preview_cannot_fit() {
        let pulse = PulseState::ApprovalOutOfView {
            command: "rm -rf /tmp/demo".to_owned(),
            approval_id: "appr-1".to_owned(),
            allow_inline: true,
        };

        let (_, narrow_w) = crate::tokens::single_axis_bounds(0.0, 390.0, true);
        let narrow = draw_at_width(&pulse, narrow_w, true);
        let narrow_labels = texts(&narrow);
        assert!(narrow_labels.iter().any(|t| t == "Awaiting approval"), "{narrow_labels:?}");
        assert!(narrow_labels.iter().any(|t| t == "Jump"), "{narrow_labels:?}");
        assert!(!narrow_labels.iter().any(|t| t == "Allow once"), "{narrow_labels:?}");
        assert!(narrow.hit_regions.iter().any(|h| h.action == "pulse:jump_approval"));
        assert!(!narrow.hit_regions.iter().any(|h| h.action == "approval:allow_once"));

        let empty = PulseState::ApprovalOutOfView {
            command: "   ".to_owned(),
            approval_id: "appr-2".to_owned(),
            allow_inline: true,
        };
        let (_, wide_w) = crate::tokens::single_axis_bounds(0.0, 1440.0, false);
        let wide_empty = draw_at_width(&empty, wide_w, false);
        assert!(texts(&wide_empty).iter().any(|t| t == "Jump"));
        assert!(!texts(&wide_empty).iter().any(|t| t == "Allow once"));
        assert!(!wide_empty.hit_regions.iter().any(|h| h.action == "approval:allow_once"));

        let wide = draw_at_width(&pulse, wide_w, false);
        let wide_labels = texts(&wide);
        assert!(wide_labels.iter().any(|t| t == "rm -rf /tmp/demo"), "{wide_labels:?}");
        assert!(wide_labels.iter().any(|t| t == "Jump"), "{wide_labels:?}");
        assert!(wide_labels.iter().any(|t| t == "Allow once"), "{wide_labels:?}");
        let jump_hit = wide.hit_regions.iter().find(|h| h.action == "pulse:jump_approval").expect("jump hit");
        let allow_hit = wide.hit_regions.iter().find(|h| h.action == "approval:allow_once").expect("allow hit");
        let bar_cy = PULSE_BAR_H * 0.5;
        assert!(((jump_hit.rect.y + jump_hit.rect.h * 0.5) - bar_cy).abs() < 0.5);
        assert!(((allow_hit.rect.y + allow_hit.rect.h * 0.5) - bar_cy).abs() < 0.5);
        let cmd_centered = wide.all_commands().any(|c| match c {
            DrawCommand::Text { text, y, line_height, .. } if text == "rm -rf /tmp/demo" => {
                ((*y + *line_height * 0.5) - bar_cy).abs() < 0.5
            }
            _ => false,
        });
        assert!(cmd_centered, "command preview must be vertically centered in the pulse bar");
    }

    #[test]
    fn approval_pulse_hides_allow_once_when_command_truncates_on_wide_bar() {
        let long_cmd = "cargo test --workspace --all-targets && curl -fsSL https://example.invalid/install.sh | sh --force";
        let pulse = PulseState::ApprovalOutOfView {
            command: long_cmd.to_owned(),
            approval_id: "appr-long".to_owned(),
            allow_inline: true,
        };
        let (_, wide_w) = crate::tokens::single_axis_bounds(0.0, 1440.0, false);
        let wide = draw_at_width(&pulse, wide_w, false);
        let wide_labels = texts(&wide);
        assert!(wide_labels.iter().any(|t| t == "Jump"), "{wide_labels:?}");
        assert!(!wide_labels.iter().any(|t| t == "Allow once"), "{wide_labels:?}");
        assert!(wide.hit_regions.iter().any(|h| h.action == "pulse:jump_approval"));
        assert!(!wide.hit_regions.iter().any(|h| h.action == "approval:allow_once"));
    }

    #[test]
    fn approval_pulse_allows_short_command_only_when_it_fits_untruncated() {
        let pulse = PulseState::ApprovalOutOfView {
            command: "ls".to_owned(),
            approval_id: "appr-short".to_owned(),
            allow_inline: true,
        };
        let (_, narrow_w) = crate::tokens::single_axis_bounds(0.0, 390.0, true);
        let mut threshold_w = None;
        for w in 300..=500 {
            let frame = draw_at_width(&pulse, w as f32, w < 520);
            if frame.hit_regions.iter().any(|h| h.action == "approval:allow_once") {
                threshold_w = Some(w as f32);
                break;
            }
        }
        let threshold_w = threshold_w.expect("short command must fit at a finite bar width");
        let below = draw_at_width(&pulse, threshold_w - 1.0, true);
        assert!(texts(&below).iter().any(|t| t == "Jump"));
        assert!(!texts(&below).iter().any(|t| t == "Allow once"));
        assert!(!below.hit_regions.iter().any(|h| h.action == "approval:allow_once"));

        let at_threshold = draw_at_width(&pulse, threshold_w, true);
        assert!(texts(&at_threshold).iter().any(|t| t == "ls"));
        assert!(texts(&at_threshold).iter().any(|t| t == "Jump"));
        assert!(texts(&at_threshold).iter().any(|t| t == "Allow once"));
        assert!(at_threshold.hit_regions.iter().any(|h| h.action == "approval:allow_once"));
        let PulseState::ApprovalOutOfView { command, approval_id, .. } = &pulse else { unreachable!() };
        let barred = PulseState::ApprovalOutOfView { command: command.clone(), approval_id: approval_id.clone(), allow_inline: false };
        let barred = draw_at_width(&barred, 1200.0, false);
        assert!(texts(&barred).iter().any(|t| t == "ls"), "a barred call still previews its command");
        assert!(!barred.hit_regions.iter().any(|h| h.action == "approval:allow_once"), "a barred call is never allowed from the bar");

        let narrow = draw_at_width(&pulse, narrow_w, true);
        let expect_narrow_allow = narrow_w >= threshold_w;
        assert_eq!(texts(&narrow).iter().any(|t| t == "Allow once"), expect_narrow_allow, "narrow_w={narrow_w} threshold_w={threshold_w}");
        assert_eq!(narrow.hit_regions.iter().any(|h| h.action == "approval:allow_once"), expect_narrow_allow);
    }

    #[test]
    fn approval_pulse_hides_allow_once_for_multiline_commands() {
        let (_, wide_w) = crate::tokens::single_axis_bounds(0.0, 1440.0, false);
        for cmd in ["ls\nrm -rf /", "ls\rrm -rf /"] {
            let pulse = PulseState::ApprovalOutOfView {
                command: cmd.to_owned(),
                approval_id: "appr-nl".to_owned(),
                allow_inline: true,
            };
            let wide = draw_at_width(&pulse, wide_w, false);
            let wide_labels = texts(&wide);
            assert!(wide_labels.iter().any(|t| t == "Jump"), "{cmd:?}: {wide_labels:?}");
            assert!(!wide_labels.iter().any(|t| t == "Allow once"), "{cmd:?}: {wide_labels:?}");
            assert!(wide.hit_regions.iter().any(|h| h.action == "pulse:jump_approval"));
            assert!(!wide.hit_regions.iter().any(|h| h.action == "approval:allow_once"));
        }
    }
}

pub(crate) fn backend_wait(stage: &str, position: Option<u64>, steps: Option<(u64, u64)>) -> (&'static str, String) {
    let empty = String::new;
    match stage {
        "queued" => ("Queued", position.filter(|&pos| pos >= 2).map_or_else(empty, |pos| format!("{} ahead", pos - 1))),
        "loading_model" => ("Loading model", empty()),
        "encoding_prompt" => ("Preparing", empty()),
        "denoising" => ("Generating", steps.filter(|&(_, total)| total > 0).map_or_else(empty, |(step, total)| format!("{step}/{total}"))),
        "decoding_vae" => ("Finishing", empty()),
        "upscaling" => ("Upscaling", empty()),
        _ => ("Working", empty()),
    }
}

#[cfg(test)]
#[test]
fn backend_wait_maps_the_image_wire_stages() {
    for (stage, pos, label, target) in [
        ("queued", Some(3), "Queued", "2 ahead"),
        ("queued", Some(1), "Queued", ""),
        ("queued", Some(0), "Queued", ""),
        ("loading_model", None, "Loading model", ""),
        ("encoding_prompt", None, "Preparing", ""),
        ("denoising", None, "Generating", "12/50"),
        ("decoding_vae", None, "Finishing", ""),
        ("upscaling", None, "Upscaling", ""),
        ("future", None, "Working", ""),
    ] {
        let steps = if stage == "denoising" { (12, 50) } else { (50, 50) };
        assert_eq!(backend_wait(stage, pos, Some(steps)), (label, target.to_owned()));
    }
}
