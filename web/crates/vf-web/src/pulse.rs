use std::collections::VecDeque;

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HitHoverStyle, PathData, SceneBuilder};
use vf_gpui::text::TextMeasurer;

use crate::layout_row::{HRow, PULSE_GAP, PULSE_PAD_X, PULSE_PH_GAP, SPINNER_BOX, SPINNER_R, STAGE_TRACK_W};
use crate::tokens::{PULSE_BAR_H, Palette2026, RectExt, TypeRole, truncate_end};
use crate::ui::{Keycaps, hit_styled};

/// 6 Pulse Bar states (`r2-fable-unified.md` §1.2 & `2026-deck-states-light.png`) plus Team pulse.
#[derive(Clone, Debug, PartialEq)]
pub enum PulseState {
    Idle,
    LoadingWeights {
        percent: f32,
        elapsed_s: f32,
    },
    Prefilling {
        progress: Option<(u64, u64)>,
        kv_percent: Option<u8>,
        elapsed_s: f32,
    },
    Decoding {
        tok_s: f32,
        sparkline: Vec<f32>,
        kv_percent: Option<u8>,
        prefill_k: Option<f32>,
        elapsed_s: f32,
    },
    RunningTool {
        command: String,
        elapsed_s: f32,
    },
    ApprovalOutOfView {
        command: String,
        approval_id: String,
    },
    /// Out-of-view pending `ask_user` question card: icon, question text, click jumps to card.
    QuestionOutOfView {
        question: String,
        call_node_id: i64,
    },
    TeamRunning {
        running_count: usize,
        tok_s: f32,
        sparkline: Vec<f32>,
        lanes_active: usize,
        lanes_total: usize,
        total_tok_k: f32,
        elapsed_s: u32,
    },
}

impl PulseState {
    pub fn height(&self) -> f32 {
        match self {
            Self::Idle => 0.0,
            _ => PULSE_BAR_H,
        }
    }
}

/// Sliding-window telemetry tracker computing live `tok/s`, TTFT, and sparkline samples
/// from SSE `TokenDelta` / `ReasoningDelta` / `UsageUpdated` events.
#[derive(Clone, Debug, Default)]
pub struct TelemetryTracker {
    pub run_started_ms: Option<u64>,
    pub first_token_ms: Option<u64>,
    pub last_sample_ms: u64,
    pub total_tokens: u64,
    pub window: VecDeque<(u64, u64)>,
    pub sparkline: Vec<f32>,
    pub kv_percent: Option<u8>,
    pub prefill_k: Option<f32>,
}

impl TelemetryTracker {
    pub fn reset_for_run(&mut self, now_ms: u64) {
        self.run_started_ms = Some(now_ms);
        self.first_token_ms = None;
        self.last_sample_ms = now_ms;
        self.total_tokens = 0;
        self.window.clear();
        self.sparkline.clear();
        self.kv_percent = None;
        self.prefill_k = None;
    }

    pub fn record_delta(&mut self, approx_tokens: u64, now_ms: u64) {
        if self.first_token_ms.is_none() {
            self.first_token_ms = Some(now_ms);
        }
        let delta = approx_tokens.max(1);
        self.total_tokens = self.total_tokens.saturating_add(delta);
        self.window.push_back((now_ms, delta));
        while let Some(&(ts, _)) = self.window.front() {
            if now_ms.saturating_sub(ts) > 2500 {
                self.window.pop_front();
            } else {
                break;
            }
        }
        if now_ms.saturating_sub(self.last_sample_ms) >= 250 {
            self.last_sample_ms = now_ms;
            let tps = self.tok_per_sec(now_ms);
            self.sparkline.push(tps);
            if self.sparkline.len() > 24 {
                self.sparkline.remove(0);
            }
        }
    }

    pub fn tok_per_sec(&self, now_ms: u64) -> f32 {
        let Some(&(oldest, _)) = self.window.front() else {
            return 0.0;
        };
        let span_ms = now_ms.saturating_sub(oldest).max(250) as f32;
        let sum: u64 = self.window.iter().map(|&(_, t)| t).sum();
        (sum as f32) / (span_ms / 1000.0)
    }
}

/// Renders the `28px` Pulse Bar at the top edge of the Command Deck.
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
        1.0,
    );

    let ui_tm = TypeRole::Ui.metrics();
    let mono_tm = TypeRole::Mono.metrics();
    let meta_tm = TypeRole::mono_meta();
    let mut row = HRow::new(rect, PULSE_PAD_X, PULSE_PAD_X + 2.0, PULSE_GAP);
    let cy = row.cy;
    let rx = row.right_x();

    match pulse {
        PulseState::Idle => {}
        PulseState::LoadingWeights { percent, elapsed_s } => {
            let pct = percent.clamp(0.0, 100.0);
            let tx = row.alloc_left(STAGE_TRACK_W, None);
            draw_stage_track(scene, pal, tx, cy, 0, pct);
            row.left_text(scene, measurer, "Loading weights", pal.fg1, 12.0, ui_tm.line_height, false, FontWeight::Medium, None);
            let pct_s = format!("{:.0}%", pct);
            row.left_text(scene, measurer, &pct_s, pal.fg1, 13.0, mono_tm.line_height, true, FontWeight::Semibold, None);
            let el_s = format!("{elapsed_s:.1}s");
            row.right_text(scene, measurer, &el_s, pal.fg2, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, None);
            // Determinate 2px progress line on bottom divider
            let prog_w = (rect.w * (pct / 100.0)).clamp(0.0, rect.w);
            scene.fill_rect(Rect::new(rect.x, rect.bottom() - 2.0, prog_w, 2.0), pal.accent, 1.0);
        }
        PulseState::Prefilling {
            progress,
            kv_percent,
            elapsed_s,
        } => {
            let frac = progress.map_or(0.0, |(completed, total)| (completed as f32 / total as f32).clamp(0.0, 1.0));
            let tx = row.alloc_left(STAGE_TRACK_W, None);
            draw_stage_track(scene, pal, tx, cy, 1, frac * 100.0);
            row.left_text(scene, measurer, "Prefilling", pal.fg1, 12.0, ui_tm.line_height, false, FontWeight::Medium, None);
            if let Some((completed, total)) = progress {
                let cur_s = crate::composer::format_tokens(*completed);
                row.left_text(scene, measurer, &cur_s, pal.fg1, 13.0, mono_tm.line_height, true, FontWeight::Semibold, None);
                let of_s = format!("of {}", crate::composer::format_tokens(*total));
                row.left_text(scene, measurer, &of_s, pal.fg3, 12.0, mono_tm.line_height, false, FontWeight::Regular, Some(4.0));
                scene.fill_rect(Rect::new(rect.x, rect.bottom() - 2.0, rect.w * frac, 2.0), pal.accent, 1.0);
            }
            draw_right_kv_elapsed(scene, pal, measurer, rx, cy, *kv_percent, None, *elapsed_s);
        }
        PulseState::Decoding {
            tok_s,
            sparkline,
            kv_percent,
            prefill_k,
            elapsed_s,
        } => {
            let tx = row.alloc_left(STAGE_TRACK_W, None);
            draw_stage_track(scene, pal, tx, cy, 2, 100.0);
            row.left_text(scene, measurer, "Decoding", pal.fg1, 12.0, ui_tm.line_height, false, FontWeight::Medium, None);
            let tps_num = format!("{tok_s:.1}");
            row.left_text(scene, measurer, &tps_num, pal.fg1, 13.0, mono_tm.line_height, true, FontWeight::Semibold, if narrow { Some(9.0) } else { None });
            row.left_text(scene, measurer, "tok/s", pal.fg3, 12.0, mono_tm.line_height, false, FontWeight::Regular, Some(3.5));
            if !sparkline.is_empty() {
                let sx = row.alloc_left(64.0, if narrow { Some(9.0) } else { None });
                draw_sparkline(scene, Rect::new(sx, cy - 7.0, 64.0, 14.0), sparkline, pal.accent);
            }
            if narrow {
                let el_s = format!("{elapsed_s:.1}s");
                row.right_text(scene, measurer, &el_s, pal.fg2, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, None);
            } else {
                draw_right_kv_elapsed(
                    scene,
                    pal,
                    measurer,
                    rx,
                    cy,
                    *kv_percent,
                    *prefill_k,
                    *elapsed_s,
                );
            }
        }
        PulseState::RunningTool { command, elapsed_s } => {
            let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
            row.left_spinner_box(scene, SPINNER_BOX, SPINNER_R, pal.accent, phase, None);
            row.left_text(scene, measurer, "Running", pal.fg1, 12.0, ui_tm.line_height, false, FontWeight::Medium, Some(PULSE_PH_GAP));
            let el_s = format!("{elapsed_s:.1}s");
            row.right_text(scene, measurer, &el_s, pal.fg2, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, None);
            let cmd_max = (row.remaining_w() - PULSE_GAP * 2.0).max(40.0);
            let cmd = truncate_end(measurer, command, mono_tm.size, true, cmd_max);
            let cx = row.alloc_left(cmd_max, None);
            scene.text(
                cx,
                cy - mono_tm.line_height * 0.5,
                cmd,
                pal.fg1,
                mono_tm.size,
                mono_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                Some(cmd_max),
            );
        }
        PulseState::ApprovalOutOfView {
            command,
            approval_id,
        } => {
            row.left_dot_box(scene, 7.0, 7.0, pal.amber_dot, None);
            row.left_text(scene, measurer, "Awaiting approval", pal.amber, 12.0, ui_tm.line_height, false, FontWeight::Medium, Some(PULSE_PH_GAP));

            // Right buttons: `Allow once ⌘↵` (accent) + `Jump`
            let allow_label = "Allow once";
            let allow_key = keys.chord("Mod+Enter");
            let allow_w =
                7.0 + measurer.measure_weighted(allow_label, meta_tm.size, false, FontWeight::Medium)
                    + 5.0
                    + measurer.measure_width(&allow_key, meta_tm.size, true)
                    + 7.0;
            let ax0 = row.alloc_right(allow_w, None);
            let allow_rect = Rect::new(ax0, cy - 10.0, allow_w, 20.0);
            scene.fill_rect(allow_rect, pal.accent_bg, 5.0);
            let mut ax = allow_rect.x + 7.0;
            let white = vf_gpui::theme::Color::rgb(255, 255, 255);
            scene.text(
                ax,
                cy - meta_tm.line_height * 0.5,
                allow_label,
                white,
                meta_tm.size,
                meta_tm.line_height,
                false,
                FontWeight::Medium,
                false,
                None,
            );
            ax += measurer.measure_weighted(allow_label, meta_tm.size, false, FontWeight::Medium) + 5.0;
            scene.text(
                ax,
                cy - meta_tm.line_height * 0.5,
                &allow_key,
                white.faded(0.82),
                meta_tm.size,
                meta_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                None,
            );
            hit_styled(scene, allow_rect, "approval:allow_once", approval_id, HitHoverStyle::Solid { radius: 5.0 });

            let jump_w = 14.0 + measurer.measure_width("Jump", meta_tm.size, false);
            let jx0 = row.alloc_right(jump_w, Some(14.0));
            let jump_rect = Rect::new(jx0, cy - 10.0, jump_w, 20.0);
            scene.fill_rect(jump_rect, pal.raised, 5.0);
            scene.stroke_rect(jump_rect, pal.line2, 1.0, 5.0, false);
            scene.text(
                jump_rect.x + 7.0,
                cy - meta_tm.line_height * 0.5,
                "Jump",
                pal.fg1,
                meta_tm.size,
                meta_tm.line_height,
                false,
                FontWeight::Regular,
                false,
                None,
            );
            let jump_id = format!("pulse:jump:{approval_id}");
            scene.set_hit_hover(&jump_id, HitHoverStyle::Neutral { radius: 5.0 });
            scene.push_hit(HitRegion {
                id: jump_id,
                rect: jump_rect,
                cursor: CursorKind::Pointer,
                action: "pulse:jump_approval".to_owned(),
                payload: approval_id.clone(),
            });

            let cmd_max = (row.remaining_w() - PULSE_GAP - 10.0).max(40.0);
            let cmd = truncate_end(measurer, command, mono_tm.size, true, cmd_max);
            let cx = row.alloc_left(cmd_max, None);
            scene.text(
                cx,
                cy - mono_tm.line_height * 0.5,
                cmd,
                pal.fg1,
                mono_tm.size,
                mono_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                Some(cmd_max),
            );
        }
        PulseState::QuestionOutOfView {
            question,
            call_node_id,
        } => {
            row.left_dot_box(scene, 7.0, 7.0, pal.amber_dot, None);
            let icon_x = row.alloc_left(16.0, Some(6.0));
            scene.icon(
                vf_gpui::scene::IconId::Chat,
                Rect::new(icon_x, cy - 8.0, 16.0, 16.0),
                pal.amber,
                vf_gpui::scene::ICON_STROKE,
            );
            let q_max = (row.remaining_w() - PULSE_GAP).max(40.0);
            let shown = truncate_end(measurer, question, ui_tm.size, false, q_max);
            let qx = row.alloc_left(q_max, Some(6.0));
            scene.text(
                qx,
                cy - ui_tm.line_height * 0.5,
                shown,
                pal.fg1,
                ui_tm.size,
                ui_tm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(q_max),
            );
            hit_styled(
                scene,
                rect,
                "pulse:jump_question",
                call_node_id.to_string(),
                HitHoverStyle::Neutral { radius: 6.0 },
            );
        }
        PulseState::TeamRunning {
            running_count,
            tok_s,
            sparkline,
            lanes_active,
            lanes_total,
            total_tok_k,
            elapsed_s,
        } => {
            let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
            row.left_spinner_box(scene, SPINNER_BOX, SPINNER_R, pal.accent, phase, None);
            let title = format!("{running_count} running");
            row.left_text(scene, measurer, &title, pal.fg1, 12.0, ui_tm.line_height, false, FontWeight::Medium, Some(PULSE_PH_GAP));
            let tps_num = format!("{tok_s:.1}");
            row.left_text(scene, measurer, &tps_num, pal.fg1, 13.0, mono_tm.line_height, true, FontWeight::Semibold, if narrow { Some(9.0) } else { None });
            row.left_text(scene, measurer, "tok/s", pal.fg3, 12.0, mono_tm.line_height, false, FontWeight::Regular, Some(3.5));
            if !sparkline.is_empty() {
                let sx = row.alloc_left(64.0, if narrow { Some(9.0) } else { Some(14.0) });
                draw_sparkline(scene, Rect::new(sx, cy - 5.0, 64.0, 14.0), sparkline, pal.accent);
            }

            let mins = elapsed_s / 60;
            let secs = elapsed_s % 60;
            let el_s = if mins > 0 {
                format!("{mins}m {secs:02}s")
            } else {
                format!("{secs}s")
            };
            let lanes_val = format!("{lanes_active}/{lanes_total}");
            let tok_val = format!("{total_tok_k:.0}k");
            draw_right_metric_pairs(
                scene,
                pal,
                measurer,
                rx,
                cy,
                &[
                    (Some("lanes"), &lanes_val),
                    (Some("tok"), &tok_val),
                    (None, &el_s),
                ],
            );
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
            scene.fill_rect(seg, pal.accent.faded(0.38), 1.5);
        } else if i == active_idx {
            scene.fill_rect(seg, pal.line2, 1.5);
            let fill_w = (seg_w * (active_pct.clamp(0.0, 100.0) / 100.0)).max(2.0);
            scene.fill_rect(Rect::new(seg.x, seg.y, fill_w, seg_h), pal.accent, 1.5);
        } else {
            scene.fill_rect(seg, pal.line2, 1.5);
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

#[allow(clippy::too_many_arguments)]
fn draw_right_kv_elapsed(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    rx: f32,
    cy: f32,
    kv_percent: Option<u8>,
    prefill_k: Option<f32>,
    elapsed_s: f32,
) {
    let kv_val = kv_percent.map(|kv| format!("{kv}%"));
    let pk_val = prefill_k.map(|pk| format!("{pk:.1}k"));
    let el_val = format!("{elapsed_s:.1}s");
    let mut pairs: Vec<(Option<&str>, &str)> = Vec::new();
    if let Some(ref kv) = kv_val {
        pairs.push((Some("KV"), kv.as_str()));
    }
    if let Some(ref pk) = pk_val {
        pairs.push((Some("prefill"), pk.as_str()));
    }
    pairs.push((None, &el_val));
    draw_right_metric_pairs(scene, pal, measurer, rx, cy, &pairs);
}

fn draw_right_metric_pairs(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    mut rx: f32,
    cy: f32,
    pairs: &[(Option<&str>, &str)],
) {
    let label_tm = TypeRole::Meta.metrics();
    let val_tm = TypeRole::Mono.metrics();
    for (idx, &(label, value)) in pairs.iter().enumerate().rev() {
        let vw = measurer.measure_width(value, val_tm.size, true);
        rx -= vw;
        scene.text(
            rx,
            cy - val_tm.line_height * 0.5,
            value,
            pal.fg2,
            val_tm.size,
            val_tm.line_height,
            true,
            FontWeight::Regular,
            false,
            None,
        );
        if let Some(lbl) = label {
            let lw = measurer.measure_width(lbl, label_tm.size, false);
            rx -= 4.0 + lw;
            scene.text(
                rx,
                cy - label_tm.line_height * 0.5,
                lbl,
                pal.fg3,
                label_tm.size,
                label_tm.line_height,
                false,
                FontWeight::Regular,
                false,
                None,
            );
        }
        if idx > 0 {
            rx -= 12.0;
        }
    }
}
