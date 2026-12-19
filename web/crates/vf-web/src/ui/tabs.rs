use vf_gpui::{layout::Rect, scene::{FontWeight, IconId, LayerId, SceneBuilder, TextAlign}, text::TextMeasurer};

use crate::tokens::{Palette2026, R_CHIP, RectExt, TypeRole, truncate_end};
use super::{ButtonHit, ButtonKind, hit, hit_with_tooltip, icon_button, label, label_in, menu, surface};

const GAP: f32 = 2.0;
const MIN_PLUGIN_W: f32 = 64.0;
const OVERFLOW_W: f32 = 28.0;
const TAB_H: f32 = 26.0;

fn weight(selected: bool) -> FontWeight {
    if selected { FontWeight::Medium } else { FontWeight::Regular }
}

fn label_width(measure: &dyn TextMeasurer, label: &str, selected: bool) -> f32 {
    measure.measure_width(label, TypeRole::Ui.metrics().size, false, weight(selected))
}

fn tab(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, pad: f32, title: &str,
    count: Option<&str>, title_w: f32, selected: bool, action: &str, id: &str, tooltip: Option<&str>) {
    let cy = rect.y + rect.h * 0.5;
    let hit_id = format!("{action}:{id}");
    let motion = scene.motion(&hit_id);
    if selected {
        scene.fill_rect(rect, pal.sel, R_CHIP);
    } else if motion.hover > 0.0 {
        scene.fill_rect(rect, pal.hover.faded(motion.hover), R_CHIP);
    }
    scene.mark_hit_styled(&hit_id);
    let tm = TypeRole::Ui.metrics();
    let ink = if selected { pal.fg1 } else { pal.fg2 };
    if let Some(count) = count {
        label(scene, rect.x + pad, cy - tm.line_height * 0.5, title, ink,
            tm, weight(selected), (rect.w - pad * 2.0).max(0.0));
        let tm = TypeRole::Meta.metrics();
        label(scene, rect.x + pad + title_w + 5.0, cy - tm.line_height * 0.5, count, pal.fg3,
            tm, FontWeight::Regular, rect.w - title_w - 5.0 - pad);
    } else {
        label_in(scene, rect.pad_x(pad, pad), title, ink, tm, weight(selected), TextAlign::Center);
    }
    if let Some(tooltip) = tooltip { hit_with_tooltip(scene, rect, action, id, tooltip, None); }
    else { hit(scene, rect, action, id); }
}

pub(crate) fn builtins(scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
    head: Rect, left: f32, right: f32, tabs: &[(&str, &str, usize)], active: Option<&str>) -> f32 {
    let count_w = |count: &str| 5.0 + measure.measure_width(count, TypeRole::Meta.metrics().size, false, FontWeight::Regular);
    let widths: Vec<_> = tabs.iter().map(|(id, title, count)| {
        let count = (*count > 0).then(|| count.to_string());
        (label_width(measure, title, active == Some(*id)), count)
    }).collect();
    let total = |counts: bool, pad: f32| widths.iter().map(|(w, count)| {
        w + pad * 2.0 + GAP + if counts { count.as_deref().map_or(0.0, count_w) } else { 0.0 }
    }).sum::<f32>() - GAP;
    let avail = right - left;
    let (counts, pad) = if total(true, 10.0) <= avail { (true, 10.0) }
        else if total(false, 10.0) <= avail { (false, 10.0) } else { (false, 6.0) };
    let mut x = left;
    for ((id, title, _), (w, count)) in tabs.iter().zip(widths) {
        let count = count.as_deref().filter(|_| counts);
        let rect = Rect::new(x, head.y + (head.h - TAB_H) * 0.5, w + pad * 2.0 + count.map_or(0.0, count_w), TAB_H);
        tab(scene, pal, rect, pad, title, count, w, active == Some(*id), "inspector:tab", id, None);
        x = rect.right() + GAP;
    }
    x
}

pub(crate) struct PageTab<'a> {
    pub plugin: &'a str,
    pub plugin_title: &'a str,
    pub view: &'a str,
    pub title: &'a str,
}

pub(crate) struct Overflow {
    head: Rect,
    anchor: Rect,
    entries: Vec<OverflowEntry>,
    action: &'static str,
}

struct OverflowEntry {
    plugin: String,
    plugin_title: String,
    title: String,
    target: String,
    selected: bool,
}

pub(crate) fn pages(scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
    head: Rect, left: f32, right: f32, pages: &[PageTab<'_>], active: Option<usize>, open: bool) -> Option<Overflow> {
    page_tabs(scene, pal, measure, head, left, right, pages, active, open, 2, false, "view:page")
}

/// The width left for `count` tabs out of `total` once the gaps and any overflow button take theirs.
fn tab_budget(available: f32, total: usize, count: usize, touch: bool) -> f32 {
    let overflow_w = crate::tokens::pointer_size(OVERFLOW_W, touch);
    available - if total > count { overflow_w + GAP } else { 0.0 } - count.saturating_sub(1) as f32 * GAP
}

/// How many of `total` tabs, at most `max_tabs`, show in `available` before the rest move into the overflow menu.
pub(crate) fn fit_count(available: f32, total: usize, max_tabs: usize, touch: bool) -> usize {
    (0..=max_tabs.min(total)).rev()
        .find(|&n| tab_budget(available, total, n, touch) >= n as f32 * MIN_PLUGIN_W).unwrap_or(0)
}

pub(crate) fn page_tabs(scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
    head: Rect, left: f32, right: f32, pages: &[PageTab<'_>], active: Option<usize>, open: bool,
    max_tabs: usize, touch: bool, action: &'static str) -> Option<Overflow> {
    if pages.is_empty() { return None; }
    let available = (right - left).max(0.0);
    let budget = |count: usize| tab_budget(available, pages.len(), count, touch);
    let count = fit_count(available, pages.len(), max_tabs, touch);
    let overflow_w = crate::tokens::pointer_size(OVERFLOW_W, touch);
    let mut visible: Vec<_> = (0..count).collect();
    if let Some((last, index)) = visible.last_mut().zip(active).filter(|(_, index)| *index >= count) {
        *last = index;
    }
    let prefer: Vec<_> = visible.iter().map(|&i| (label_width(measure, pages[i].title, Some(i) == active) + 16.0).max(MIN_PLUGIN_W)).collect();
    let mut unused = (budget(count) - count as f32 * MIN_PLUGIN_W).max(0.0);
    let mut x = left;
    for (slot, &i) in visible.iter().enumerate() {
        let page = &pages[i];
        let add = (prefer[slot] - MIN_PLUGIN_W).min(unused / (count - slot) as f32);
        unused -= add;
        let w = MIN_PLUGIN_W + add;
        let selected = Some(i) == active;
        let title = truncate_end(measure, page.title, TypeRole::Ui.metrics().size, false, weight(selected), w - 16.0);
        let rect = Rect::new(x, head.y + (head.h - TAB_H) * 0.5, w, TAB_H);
        let target = format!("{}/{}", page.plugin, page.view);
        let first = scene.hit_count();
        tab(scene, pal, rect, 8.0, &title, None, 0.0, selected, action, &target, Some(page.plugin_title));
        if touch {
            scene.retain_hits_from(first, |hit| {
                hit.rect.y = head.y + (head.h - overflow_w) * 0.5;
                hit.rect.h = overflow_w;
                true
            });
        }
        x += w + GAP;
    }
    if pages.len() == count { return None; }
    let overflow = Rect::new(x.min(right - overflow_w).max(left), head.y + (head.h - 28.0) * 0.5, OVERFLOW_W, 28.0);
    let target = Rect::new(overflow.x, head.y + (head.h - overflow_w) * 0.5, overflow_w, overflow_w);
    icon_button(scene, pal, overflow, ButtonKind::Ghost.style(), IconId::More,
        ButtonHit { target: touch.then_some(target), ..ButtonHit::new("view:overflow", "") }, ("Plugin pages", None));
    if !open { return None; }

    let entries = pages.iter().enumerate().filter(|(index, _)| !visible.contains(index)).map(|(index, page)| OverflowEntry {
        plugin: page.plugin.into(), plugin_title: page.plugin_title.into(), title: page.title.into(),
        target: format!("{}/{}", page.plugin, page.view), selected: Some(index) == active,
    }).collect();
    Some(Overflow { head, anchor: overflow, entries, action })
}

pub(crate) fn overflow_menu(scene: &mut SceneBuilder, pal: &Palette2026, overflow: Overflow,
    scroll: f32, touch: bool, plates: &mut surface::Plates) -> (Rect, f32) {
    let Overflow { head, anchor, entries, action } = overflow;
    let groups = entries.chunk_by(|left, right| left.plugin == right.plugin);
    let row_h = menu::menu_row_height(touch);
    let content_h = 8.0 + groups.clone().count() as f32 * 22.0 + entries.len() as f32 * row_h;
    let w = 232.0_f32.min(head.w - 16.0);
    let h = content_h.min((scene.viewport_height() - head.bottom() - 8.0).max(0.0));
    let rect = Rect::new((anchor.right() - w).clamp(head.x + 8.0, head.right() - 8.0 - w), head.bottom(), w, h);
    let max_scroll = content_h - h;
    let layer = scene.layer();
    scene.set_layer(LayerId::Overlay);
    let depth = plates.float_depth(rect);
    surface::float(scene, pal, rect, surface::FloatKind::Menu, depth, plates);
    scene.push_clip(rect);
    super::block_hits(scene, rect, "view:overflow_body");
    let mut y = rect.y + 4.0 - scroll.min(max_scroll);
    for group in groups {
        menu::menu_header(scene, pal, Rect::new(rect.x + 4.0, y, w - 8.0, 22.0), &group[0].plugin_title);
        y += 22.0;
        for entry in group {
            let row = Rect::new(rect.x + 4.0, y, w - 8.0, row_h);
            let id = format!("{action}:{}", entry.target);
            menu::menu_row(scene, pal, row, &id, entry.selected, scene.motion(&id).hover);
            let tm = TypeRole::Ui.metrics();
            label(scene, row.x + 8.0, row.y + (row.h - tm.line_height) * 0.5, &entry.title, pal.fg1, tm, FontWeight::Regular, row.w - 16.0);
            hit(scene, row, action, &entry.target);
            y += row_h;
        }
    }
    scene.pop_clip();
    scene.set_layer(layer);
    (rect, max_scroll)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::scene::DrawCommand;

    #[test]
    fn tabs_sit_on_whole_pixels_centered_in_the_head() {
        let pal = Palette2026::light();
        let measure = vf_gpui::text::CachedTextMeasurer::new();
        let head = Rect::new(0.0, 0.0, 480.0, 40.0);
        let pages = [PageTab { plugin: "notes", plugin_title: "Notes", view: "main", title: "Board" }];
        let mut scene = SceneBuilder::new(480.0, 120.0, 2.0);
        builtins(&mut scene, &pal, &measure, head, 8.0, 240.0, &[("files", "Files", 3)], Some("files"));
        page_tabs(&mut scene, &pal, &measure, head, 240.0, 470.0, &pages, Some(0), false, 2, false, "view:page");
        let frame = scene.finish();
        let fills: Vec<_> = frame.commands.iter().filter_map(|cmd| match cmd {
            DrawCommand::FillRect { rect, .. } => Some(*rect),
            _ => None,
        }).collect();
        assert_eq!(fills.len(), 2);
        for rect in fills {
            assert_eq!((rect.y, rect.h), (7.0, TAB_H));
            assert_eq!(rect.y + rect.h * 0.5, head.y + head.h * 0.5);
        }
    }
}
