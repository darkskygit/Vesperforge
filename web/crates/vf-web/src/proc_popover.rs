use crate::ui::surface::{FloatDepth, FloatKind, float};
use std::collections::VecDeque;

use vf_harness_proto::jobs::JobView;

/// Keeps the same byte and line limits as the harness live tail.
#[derive(Clone, Debug)]
pub(crate) struct OutputTail {
    lines: VecDeque<String>,
    partial: String,
    complete_bytes: usize,
    limit: usize,
    pub(crate) dropped: usize,
}

impl OutputTail {
    pub(crate) fn from_lines(lines: &[String], limit: usize) -> Self {
        let lines: VecDeque<_> = lines
            .iter()
            .skip(lines.len().saturating_sub(limit))
            .cloned()
            .collect();
        let complete_bytes = lines.iter().map(String::len).sum();
        Self {
            lines,
            partial: String::new(),
            complete_bytes,
            limit,
            dropped: 0,
        }
    }

    pub(crate) fn push(&mut self, chunk: &str) {
        for part in chunk.split_inclusive('\n') {
            let text = part.strip_suffix('\n').unwrap_or(part);
            let room = 4096usize.saturating_sub(self.partial.len());
            let mut end = text.len().min(room);
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            self.partial.push_str(&text[..end]);
            if part.ends_with('\n') {
                if self.partial.ends_with('\r') {
                    self.partial.pop();
                }
                self.complete_bytes += self.partial.len();
                self.lines.push_back(std::mem::take(&mut self.partial));
            }
        }
        while self.lines.len() + usize::from(!self.partial.is_empty()) > self.limit
            || self.complete_bytes + self.partial.len() > 32 * 1024
        {
            let Some(line) = self.lines.pop_front() else {
                break;
            };
            self.complete_bytes -= line.len();
            self.dropped += 1;
        }
    }

    pub(crate) fn lines(&self) -> impl Iterator<Item = &str> {
        self.lines
            .iter()
            .map(String::as_str)
            .chain((!self.partial.is_empty()).then_some(self.partial.as_str()))
    }
}

pub(crate) fn elapsed_ms(job: &JobView, wall_ms: u64) -> u64 {
    let end = job.ended_ms.unwrap_or(wall_ms as i64);
    end.saturating_sub(job.started_ms).max(0) as u64
}

pub(crate) fn elapsed_text(ms: u64) -> String {
    let seconds = ms / 1000;
    let minutes = seconds / 60;
    let seconds = seconds % 60;
    if minutes > 0 {
        format!("{minutes}m {seconds}s")
    } else {
        format!("{seconds}s")
    }
}

pub(crate) fn process_count(count: usize) -> String {
    let noun = if count == 1 { "process" } else { "processes" };
    format!("{count} {noun}")
}

use std::collections::BTreeSet;

use serde_json::Value;
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HitHoverStyle, ICON_STROKE, IconId, LayerId, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_harness_proto::jobs::JobStatus;

use crate::menu::{MENU_PAD, MENU_ROW_H, MENU_SEP_H, menu_separator};
use crate::state::ClientState;
use crate::tokens::{Palette2026, R_CHIP, RectExt, TypeRole};
use crate::ui::{KeyedPresenceAnimator, block_hits, hit, hit_styled, hit_with_tooltip};

pub(crate) fn wait_target(state: &ClientState, args: Option<&Value>) -> String {
    let id = args.and_then(|v| v.get("job_id")).and_then(Value::as_str);
    if let Some(pattern) = args
        .and_then(|v| v.get("until_output"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        return format!("match {pattern:?}");
    }
    id.map(|id| {
        state
            .jobs
            .get(id)
            .map_or(id, |job| job.command.as_str())
            .to_owned()
    })
    .unwrap_or_default()
}

pub(crate) fn stop_button(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    rect: Rect,
    action: &str,
    id: &str,
) {
    let hit_id = format!("{action}:{id}");
    let hover = scene.motion(&hit_id).hover;
    if hover > 0.0 {
        scene.fill_rect(rect, pal.hover.faded(hover), 6.0);
    }
    scene.mark_hit_styled(&hit_id);
    let cx = rect.x + rect.w * 0.5;
    let cy = rect.y + rect.h * 0.5;
    scene.icon(
        IconId::Stop,
        Rect::new(cx - 8.0, cy - 8.0, 16.0, 16.0),
        pal.fg2,
        ICON_STROKE,
    );
    hit_with_tooltip(scene, rect, action, id, "Stop", None);
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Processes {
    pub open: bool,
    pub scroll_y: f32,
    pub selected: Option<usize>,
    pub stopping: BTreeSet<String>,
    pub stopping_all: bool,
    pub rewind_after_stop: Option<String>,
    pub count: usize,
    pub motion: KeyedPresenceAnimator,
    pub syncing: bool,
}

impl Processes {
    pub fn rows<'a>(&self, state: &'a ClientState) -> Vec<&'a JobView> {
        let mut jobs: Vec<_> = state
            .jobs
            .values()
            .filter(|job| job.status == JobStatus::Running && !self.stopping.contains(&job.job_id))
            .collect();
        jobs.sort_by(|a, b| (a.started_ms, &a.job_id).cmp(&(b.started_ms, &b.job_id)));
        jobs
    }

    pub fn update_chip(&mut self, count: usize, now_ms: u64, reduced: bool) -> f32 {
        if count > 0 {
            self.count = count;
        }
        self.motion.set_reduced_motion(reduced);
        self.motion.begin_frame();
        let opacity = self.motion.sync("processes", count > 0, now_ms);
        self.motion.end_frame(now_ms);
        opacity
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    anchor: Rect,
    topbar_bottom: f32,
    rows: &[&JobView],
    selected: Option<usize>,
    hovered_id: Option<&str>,
    wall_ms: u64,
    narrow: bool,
    scroll: f32,
    plates: &mut crate::ui::surface::Plates,
) -> (Rect, f32) {
    if rows.is_empty() {
        return (Rect::default(), 0.0);
    }
    let layer = scene.layer();
    scene.set_layer(LayerId::Overlay);
    let vw = scene.viewport_width();
    hit(
        scene,
        Rect::new(0.0, 0.0, vw, scene.viewport_height()),
        "proc:close",
        "",
    );
    let (x, w) = if narrow {
        (8.0, vw - 16.0)
    } else {
        ((anchor.right() - 320.0).max(8.0), 320.0)
    };
    let row_h = if narrow { 44.0 } else { MENU_ROW_H };
    let all = rows.len() > 1;
    let footer = if all { MENU_SEP_H + row_h } else { 0.0 };
    let y = if narrow {
        topbar_bottom + 4.0
    } else {
        anchor.bottom() + 4.0
    };
    let h = 2.0 * MENU_PAD + rows.len() as f32 * row_h + footer;
    let panel = Rect::new(x, y, w, h.min((scene.viewport_height() - y - 8.0).max(row_h)));
    let max_scroll = h - panel.h;
    float(scene, pal, panel, FloatKind::Menu, FloatDepth::Base, plates);
    block_hits(scene, panel, "proc:surface");
    if max_scroll > 0.0 { scene.push_clip(panel); }
    let mut y = panel.y + MENU_PAD - scroll.clamp(0.0, max_scroll);
    let mono = TypeRole::Mono.metrics();
    let meta = TypeRole::mono_meta();
    for (idx, job) in rows.iter().enumerate() {
        let row = Rect::new(x + MENU_PAD, y, w - 2.0 * MENU_PAD, row_h);
        let cy = y + row_h * 0.5;
        let hovered = hovered_id.and_then(|id| {
            id.strip_prefix("proc:locate:")
                .or_else(|| id.strip_prefix("proc:stop:"))
        }) == Some(job.job_id.as_str());
        if selected == Some(idx) || hovered {
            scene.fill_rect(row, pal.hover, R_CHIP);
        }
        hit(scene, row, "proc:locate", &job.job_id);
        scene.fill_rect(Rect::new(row.x + 8.0, cy - 3.0, 6.0, 6.0), pal.accent, 3.0);
        let mut right = row.right() - 8.0;
        if narrow || hovered {
            let size = if narrow { row_h } else { 24.0 };
            let stop = Rect::new(right - size, cy - size * 0.5, size, size);
            stop_button(scene, pal, stop, "proc:stop", &job.job_id);
            right = stop.x - 6.0;
        }
        if narrow || !hovered {
            let elapsed = elapsed_text(elapsed_ms(job, wall_ms));
            let ew = measurer.measure_width(&elapsed, meta.size, true);
            scene.text(
                right - ew,
                cy - meta.line_height * 0.5,
                &elapsed,
                pal.fg3,
                meta.size,
                meta.line_height,
                true,
                FontWeight::Regular,
                false,
                None,
            );
            right -= ew + 8.0;
        }
        let command_x = row.x + 26.0;
        let command_w = (right - command_x).max(0.0);
        let command =
            crate::perm_rules::truncate_middle(measurer, &job.command, mono.size, true, command_w);
        scene.text(
            command_x,
            cy - mono.line_height * 0.5,
            command,
            pal.fg1,
            mono.size,
            mono.line_height,
            true,
            FontWeight::Regular,
            false,
            Some(command_w),
        );
        y = row.bottom();
    }
    if all {
        y = menu_separator(scene, pal, panel, y);
        let tm = TypeRole::Ui.metrics();
        let label = "Stop all";
        let label_w = measurer.measure_width(label, tm.size, false);
        let button = Rect::new(
            panel.right() - MENU_PAD - label_w - 16.0,
            y,
            label_w + 16.0,
            row_h,
        );
        hit_styled(
            scene,
            button,
            "proc:stop_all",
            "",
            HitHoverStyle::Solid { radius: R_CHIP },
        );
        scene.text(
            button.x + 8.0,
            y + (row_h - tm.line_height) * 0.5,
            label,
            pal.fg1,
            tm.size,
            tm.line_height,
            false,
            FontWeight::Regular,
            false,
            None,
        );
    }
    if max_scroll > 0.0 { scene.pop_clip(); }
    scene.set_layer(layer);
    (panel, max_scroll)
}

impl crate::app::VfWebApp {
    pub(crate) fn job_wall_ms(&self) -> u64 {
        self.local_clock_ms
            .saturating_add_signed(self.state.clock_offset_ms.saturating_neg())
    }

    pub(crate) fn session_job_count(&self, uid: &str) -> usize {
        if self
            .state
            .session
            .as_ref()
            .is_some_and(|session| session.uid == uid)
        {
            self.state.running_jobs()
        } else {
            self.sessions
                .row(uid)
                .map_or(0, |row| row.running_jobs as usize)
        }
    }

    pub(crate) fn sync_job_count(&mut self) {
        if let Some(session) = &self.state.session
            && let Some(row) = self
                .sessions
                .rows
                .iter_mut()
                .find(|row| row.uid == session.uid)
        {
            row.running_jobs = self.state.running_jobs() as u32;
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn refresh_jobs(&mut self, revision: u64, jobs: Option<Vec<JobView>>) {
        self.processes.syncing = false;
        if let Some(jobs) = jobs
            && revision == self.state.job_revision
        {
            self.state
                .jobs
                .retain(|_, job| job.status != JobStatus::Running);
            for job in jobs {
                self.state.jobs.insert(job.job_id.clone(), job);
            }
            self.state.live_output.retain(|id, _| {
                self.state
                    .jobs
                    .values()
                    .any(|job| job.call_node_id == *id && job.status == JobStatus::Running)
                    || self
                        .state
                        .execs
                        .get(id)
                        .is_some_and(|exec| exec.tool_name == "bash")
            });
            self.state.job_revision = self.state.job_revision.wrapping_add(1);
            self.sync_job_count();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_chunks_keep_partial_lines_and_bound_the_window() {
        let mut tail = OutputTail::from_lines(&["old".into()], 3);
        tail.push("two\n三");
        tail.push("行\r\nfour\n");
        assert_eq!(tail.lines().collect::<Vec<_>>(), ["two", "三行", "four"]);
        assert_eq!(tail.dropped, 1);
        tail.push(&"界".repeat(5_000));
        assert_eq!(tail.lines().last().unwrap().len(), 4_095);
        assert_eq!(tail.lines().count(), 3);
        tail.push(&("\n".to_owned() + &("a".repeat(4096) + "\n").repeat(12)));
        assert!(tail.lines().map(str::len).sum::<usize>() <= 32 * 1024);
    }
}
