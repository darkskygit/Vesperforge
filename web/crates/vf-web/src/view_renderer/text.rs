use super::*;
use serde::Deserialize;
use vf_gpui::text::{TextRun, wrap_text_runs};
use vf_harness_proto::view::{NoticeTone, ViewFooterSegment};

#[derive(Deserialize)]
pub(super) struct Segment {
    id: String,
    pub text: String,
    origin_label: Option<String>,
    #[serde(default)]
    muted: bool,
    cut_from_byte: Option<usize>,
    action: Option<ViewAction>,
}

impl Segment {
    pub(super) fn plain(text: &str) -> Self {
        Self { id: String::new(), text: text.into(), origin_label: None, muted: false, cut_from_byte: None, action: None }
    }

    fn split(&self) -> Option<(&str, &str)> {
        let offset = self.cut_from_byte?;
        if offset >= self.text.len() { return None; }
        let offset = self.text.floor_char_boundary(offset);
        Some(self.text.split_at(offset))
    }
}

impl Draw<'_, '_> {
    pub(super) fn text_flow(&mut self, rect: Rect, id: &str, segments: &[Segment], max_lines: Option<u16>, item: Option<&Value>) -> f32 {
        let tm = TypeRole::Ui.metrics();
        let mut runs = Vec::new();
        let mut owners = Vec::new();
        let mut end = 0;
        for (index, segment) in segments.iter().enumerate() {
            let ink = if segment.muted { self.pal.fg3 } else { self.pal.fg1 };
            let mut add = |text, color| {
                let text: &str = text;
                if text.is_empty() { return; }
                runs.push(TextRun { text, metrics: tm, weight: FontWeight::Regular, color, background: None });
                end += text.len();
                owners.push((end, index));
            };
            if let Some((prefix, tail)) = segment.split() {
                add(prefix, ink);
                add(" [cut] ", self.pal.fg3);
                add(tail, self.pal.fg3);
            } else { add(&segment.text, ink); }
        }
        if runs.is_empty() { return 0.0; }
        let lines = wrap_text_runs(self.measure, &runs, rect.w);
        let limit = max_lines.map_or(usize::MAX, |n| usize::from(n.max(1)));
        let toggle = format!("text/{id}");
        let expanded = self.local[&toggle].as_bool().unwrap_or(false);
        let overflow = lines.len() > limit;
        let shown = if expanded { lines.len() } else { lines.len().min(limit) };
        let label = if expanded { "Show less" } else { "Show all" };
        let toggle_w = self.measure.measure_width(label, tm.size, false, FontWeight::Regular) + 8.0;
        let mut y = rect.y;
        let mut x = rect.x;
        for (i, line) in lines.iter().take(shown).enumerate() {
            x = rect.x;
            let right = rect.right() - if overflow && !expanded && i + 1 == shown { toggle_w } else { 0.0 };
            let mut offset = line.source.start;
            for run in &line.runs {
                let owner = owners.partition_point(|(end, _)| *end <= offset);
                offset += run.run.text.len();
                let Some(&(_, index)) = owners.get(owner) else { break; };
                let Some(segment) = segments.get(index) else { break; };
                let width = (right - x).max(0.0).min(run.width);
                if width <= 0.0 { break; }
                let shown = crate::tokens::truncate_end(self.measure, run.run.text, tm.size, false, FontWeight::Regular, width + 0.01);
                if shown.is_empty() { break; }
                let face = Rect::new(x, y, width, line.height);
                let key = format!("{id}/segment/{index}/{}", segment.id);
                let clickable = segment.action.as_ref().is_some_and(|action| !matches!(action, ViewAction::Run { .. })
                    && self.bind(&key, action, item, Value::Null, None));
                let action = if clickable { "view:button" } else { "view:segment" };
                let hit = format!("{action}:{key}");
                ui::menu::menu_row_hover(self.scene, self.pal, face, &hit);
                if let Some(origin) = &segment.origin_label {
                    if clickable { ui::hit_with_tooltip(self.scene, face, action, &key, origin, None); }
                    else { ui::inert_with_tooltip(self.scene, face, &hit, "", origin); }
                } else if clickable { ui::hit(self.scene, face, action, &key); }
                ui::label(self.scene, x, y, shown, run.run.color, tm, FontWeight::Regular, width);
                x += width;
            }
            y += line.height;
        }
        if overflow {
            if x + toggle_w > rect.right() && expanded {
                x = rect.x;
                y += tm.line_height;
            }
            let width = (toggle_w - 4.0).min((rect.right() - x - 4.0).max(0.0));
            let face = Rect::new(x + 4.0, y - tm.line_height, width, tm.line_height);
            ui::label(self.scene, face.x, face.y, label, self.pal.link, tm, FontWeight::Regular, face.w);
            if !self.in_scroll_column || scroll_hit_visible(self.touch(), self.body, face) {
                ui::hit(self.scene, face, "view:fold", format!("closed/{toggle}"));
            }
        }
        y - rect.y
    }

    pub(super) fn summary_parts(&mut self, rect: Rect, parts: &Value, mut x: f32) {
        let tm = TypeRole::Ui.metrics();
        for part in parts.as_array().into_iter().flatten() {
            let Some(text) = part["text"].as_str() else { continue; };
            let modified = part["modified"] == true;
            let width = self.measure.measure_width(text, tm.size, false, FontWeight::Regular);
            if x + width + if modified { 10.0 } else { 0.0 } > rect.right() { break; }
            if modified {
                self.scene.dot(x + 2.0, rect.y + rect.h * 0.5, 2.0, self.pal.marker, 1.0, 0.0);
                x += 10.0;
            }
            ui::label(self.scene, x, rect.y + (rect.h - tm.line_height) * 0.5, text,
                if modified { self.pal.fg1 } else { self.pal.fg3 }, tm, FontWeight::Regular, width);
            x += width + 12.0;
        }
    }

    pub(super) fn footer_parts(&mut self, rect: Rect, summary: &str, parts: &[ViewFooterSegment], one_line: bool) {
        let tm = TypeRole::Meta.metrics();
        let summary_tm = TypeRole::Ui.metrics();
        let hit_height = if self.touch() { 44.0 } else { 28.0 };
        let y = rect.bottom() - hit_height * 0.5 - tm.line_height * 0.5;
        let mut x = rect.x;
        if !one_line {
            ui::label(self.scene, rect.x, y - summary_tm.line_height, summary, self.pal.fg1,
                summary_tm, FontWeight::Regular, rect.w);
        } else if !summary.is_empty() {
            let w = self.measure.measure_width(summary, tm.size, false, FontWeight::Regular);
            ui::label(self.scene, x, y, summary, self.pal.fg1, tm, FontWeight::Regular, rect.w);
            x += w + 12.0;
        }
        let min_w = if self.touch() { 44.0 } else { 0.0 };
        for (i, part) in parts.iter().enumerate() {
            let text = self.text(&part.text, None);
            if text.trim().is_empty() { continue; }
            if part.action.is_some() && rect.right() - x < min_w { break; }
            let text = crate::tokens::truncate_end(self.measure, &text, tm.size,
                false, FontWeight::Regular, rect.right() - x);
            if text.is_empty() { break; }
            let w = self.measure.measure_width(&text, tm.size, false, FontWeight::Regular);
            let id = format!("footer/detail/{i}");
            let click = part.action.as_ref().is_some_and(|action| self.bind(&id, action, None, Value::Null, None));
            let ink = match part.tone {
                Some(NoticeTone::Info) => self.pal.link,
                Some(NoticeTone::Warning) => self.pal.amber,
                Some(NoticeTone::Error) => self.pal.red,
                _ if click => self.pal.fg1,
                _ => self.pal.fg3,
            };
            let face_w = if click { w.max(min_w) } else { w };
            if click {
                let face = Rect::new(x, rect.bottom() - hit_height, face_w, hit_height);
                ui::menu::menu_row_hover(self.scene, self.pal, face, &format!("view:button:{id}"));
                ui::hit_styled(self.scene, face, "view:button", id, HitHoverStyle::None);
            }
            ui::label(self.scene, x, y, &text, ink, tm, FontWeight::Regular, w);
            x += face_w + 12.0;
        }
    }
}
