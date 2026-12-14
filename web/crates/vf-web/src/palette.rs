use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{
    FontWeight, GlassTier, HitHoverStyle, ICON_STROKE, IconId, PathData, SceneBuilder,
};
use vf_gpui::text::TextMeasurer;

use crate::launchpad::ModelResidency;
use crate::tokens::{
    PALETTE_TOP, PALETTE_W, Palette2026, R_DECK, R_DECK_BTN, RectExt, TypeRole, truncate_end,
};
use crate::ui::{Keycaps, block_hits, hit, hit_styled};

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PaletteGroup {
    Models,
    Commands,
    Files,
    Sessions,
    Branches,
    Members,
}

impl PaletteGroup {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Models => "Models",
            Self::Commands => "Commands",
            Self::Files => "Files",
            Self::Sessions => "Sessions",
            Self::Branches => "Branches",
            Self::Members => "Members",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PaletteItem {
    pub group: PaletteGroup,
    pub title: String,
    pub tag: Option<String>,
    pub residency: Option<ModelResidency>,
    pub right_meta: Option<String>,
    pub action: String,
    pub payload: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PaletteMatch {
    pub item: PaletteItem,
    pub match_indices: Vec<usize>,
    pub score: i32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PrefixScope {
    Commands,
    Models,
    Mentions,
}

impl PrefixScope {
    fn includes(self, group: PaletteGroup) -> bool {
        match self {
            Self::Commands => group == PaletteGroup::Commands,
            Self::Models => group == PaletteGroup::Models,
            Self::Mentions => matches!(group, PaletteGroup::Files | PaletteGroup::Members),
        }
    }
}

/// Fuzzy-matches `items` against `query` (supporting prefix filters `/`, `@`, `:`).
pub fn filter_palette_items(items: &[PaletteItem], raw_query: &str) -> Vec<PaletteMatch> {
    let trimmed = raw_query.trim();
    let (group_filter, needle) = if let Some(rest) = trimmed.strip_prefix('/') {
        (Some(PrefixScope::Commands), rest.trim())
    } else if let Some(rest) = trimmed.strip_prefix(':') {
        (Some(PrefixScope::Models), rest.trim())
    } else if let Some(rest) = trimmed.strip_prefix('@') {
        (Some(PrefixScope::Mentions), rest.trim())
    } else {
        (None, trimmed)
    };

    let mut out = Vec::new();
    for item in items {
        if let Some(gf) = group_filter
            && !gf.includes(item.group)
        {
            continue;
        }
        if needle.is_empty() {
            out.push(PaletteMatch {
                item: item.clone(),
                match_indices: Vec::new(),
                score: 0,
            });
            continue;
        }
        if let Some((score, indices)) = fuzzy_score(&item.title, needle) {
            out.push(PaletteMatch {
                item: item.clone(),
                match_indices: indices,
                score,
            });
        } else if let Some(tag) = &item.tag
            && let Some((score, _)) = fuzzy_score(tag, needle)
        {
            out.push(PaletteMatch {
                item: item.clone(),
                match_indices: Vec::new(),
                score: score - 10,
            });
        }
    }
    out.sort_by(|a, b| a.item.group.cmp(&b.item.group).then_with(|| b.score.cmp(&a.score)));
    out
}

fn fuzzy_score(haystack: &str, needle: &str) -> Option<(i32, Vec<usize>)> {
    let h_chars: Vec<char> = haystack.chars().collect();
    let n_chars: Vec<char> = needle.chars().flat_map(char::to_lowercase).collect();
    if n_chars.is_empty() {
        return Some((0, Vec::new()));
    }
    let mut indices = Vec::with_capacity(n_chars.len());
    let mut hi = 0;
    let mut score = 0_i32;
    let mut prev_match: Option<usize> = None;

    for &nc in &n_chars {
        let mut found = false;
        while hi < h_chars.len() {
            let hc = h_chars.get(hi).copied().unwrap_or('\0');
            let hc_low = hc.to_lowercase().next().unwrap_or(hc);
            if hc_low == nc {
                if prev_match == Some(hi.saturating_sub(1)) {
                    score += 12;
                }
                if hi == 0
                    || h_chars
                        .get(hi.saturating_sub(1))
                        .is_some_and(|p| !p.is_alphanumeric())
                {
                    score += 10;
                }
                score += 4;
                indices.push(hi);
                prev_match = Some(hi);
                hi += 1;
                found = true;
                break;
            }
            hi += 1;
        }
        if !found {
            return None;
        }
    }
    Some((score, indices))
}

/// Renders the `⌘K` Omni-Palette (`560px` wide, `top: 96px`, glass surface + scrim).
#[allow(clippy::too_many_arguments)]
pub fn render_omni_palette(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    vw: f32,
    vh: f32,
    query: &str,
    matches: &[PaletteMatch],
    selected: usize,
    y_offset: f32,
    dom_input: bool,
    keys: Keycaps,
) -> (Rect, Rect) {
    let warm_label = format!("{} warm", keys.chord("Alt+Enter"));
    // Scrim backdrop
    let full = Rect::new(0.0, 0.0, vw, vh);
    scene.fill_rect(full, pal.scrim, 0.0);
    block_hits(scene, full, "palette:scrim");
    hit_styled(scene, full, "palette:close", "", HitHoverStyle::None);

    let pal_w = PALETTE_W.min((vw - 24.0).max(280.0));
    let pal_x = (vw - pal_w) * 0.5;
    let pal_y = PALETTE_TOP.min((vh * 0.14).max(24.0)) + y_offset;

    // Compute dynamic height from grouped rows
    let mut body_h = 0.0_f32;
    let mut last_group: Option<PaletteGroup> = None;
    let max_rows = 9_usize;
    for m in matches.iter().take(max_rows) {
        if last_group != Some(m.item.group) {
            body_h += 30.0;
            last_group = Some(m.item.group);
        }
        body_h += 36.0;
    }
    if matches.is_empty() {
        body_h = 48.0;
    }
    let total_h = (48.0 + body_h + 12.0).min((vh - pal_y - 24.0).max(160.0));
    let rect = Rect::new(pal_x, pal_y, pal_w, total_h);

    let pal_sh_caster = Rect::new(rect.x + 10.0, rect.y + 14.0, (rect.w - 20.0).max(1.0), (rect.h - 14.0).max(1.0));
    scene.shadow(pal_sh_caster, R_DECK, 16.0, 40.0, pal.shadow_float);
    scene.glass(rect, R_DECK, GlassTier::Thick);
    if pal.bg1.r > 128 {
        scene.fill_rect(rect, vf_gpui::theme::Color::rgba(252, 252, 251, 224), R_DECK);
    }
    let border_r = Rect::new(rect.x + 0.5, rect.y + 0.5, rect.w - 1.0, rect.h - 1.0);
    scene.stroke_rect(border_r, pal.line2, 1.0, R_DECK - 0.5, false);
    block_hits(scene, rect, "palette:panel");

    // Search input header (`48px`)
    let head = Rect::new(rect.x, rect.y, rect.w, 48.0);
    scene.line(head.x, head.bottom() - 0.5, head.right(), head.bottom() - 0.5, pal.line, 1.0);
    let cy = head.y + head.h * 0.5;
    draw_search_icon(scene, Rect::new(head.x + 16.0, cy - 6.0, 12.0, 12.0), pal.fg3);

    let meta_tm = TypeRole::mono_meta();
    let esc_w = measurer.measure_width("esc", meta_tm.size, true) + 10.0;
    let esc_rect = Rect::new(head.right() - 12.0 - esc_w, cy - 9.0, esc_w, 18.0);
    scene.stroke_rect(esc_rect, pal.line, 1.0, 4.0, false);
    scene.text(
        esc_rect.x + 5.0,
        cy - meta_tm.line_height * 0.5,
        "esc",
        pal.fg3,
        meta_tm.size,
        meta_tm.line_height,
        true,
        FontWeight::Regular,
        false,
        None,
    );
    hit(scene, esc_rect, "palette:close", "");

    let input_x = head.x + 41.0;
    let input_max_w = (esc_rect.x - 10.0 - input_x).max(60.0);
    let input_rect = Rect::new(input_x, cy - 16.0, input_max_w, 32.0);
    // A mounted DOM input draws the query, its placeholder and its caret itself.
    if dom_input {
    } else if query.is_empty() {
        scene.text(
            input_x,
            cy - 10.0,
            "Search, or / @ :",
            pal.fg3,
            15.0,
            20.0,
            false,
            FontWeight::Regular,
            false,
            Some(input_max_w),
        );
    } else {
        scene.text(
            input_x,
            cy - 10.0,
            query,
            pal.fg1,
            15.0,
            20.0,
            false,
            FontWeight::Regular,
            false,
            Some(input_max_w),
        );
        let qw = measurer.measure_width(query, 15.0, false).min(input_max_w);
        scene.fill_rect(Rect::new(input_x + qw + 1.0, cy - 8.5, 1.5, 17.0), pal.accent, 0.5);
    }

    // Results list
    let list_top = head.bottom() + 1.0;
    let list_bottom = rect.bottom() - 8.0;
    let list_rect = Rect::new(rect.x, list_top, rect.w, (list_bottom - list_top).max(0.0));
    scene.push_clip(list_rect);

    let ui_tm = TypeRole::Ui.metrics();
    let mut y = list_top;
    let mut last_g: Option<PaletteGroup> = None;

    if matches.is_empty() {
        scene.text(
            rect.x + 16.0,
            y + 14.0,
            "No matching items",
            pal.fg3,
            ui_tm.size,
            ui_tm.line_height,
            false,
            FontWeight::Regular,
            false,
            None,
        );
    } else {
        for (idx, m) in matches.iter().take(max_rows).enumerate() {
            if last_g != Some(m.item.group) {
                scene.text(
                    rect.x + 16.0,
                    y + 10.0,
                    m.item.group.label(),
                    pal.fg3,
                    11.0,
                    16.0,
                    false,
                    FontWeight::Regular,
                    false,
                    None,
                );
                y += 30.0;
                last_g = Some(m.item.group);
            }
            let row = Rect::new(rect.x + 6.0, y, rect.w - 12.0, 36.0);
            let is_sel = idx == selected;
            let hit_id = format!("palette:row:{idx}");
            let motion = scene.motion(&hit_id);
            if is_sel {
                scene.fill_rect(row, pal.sel, R_DECK_BTN);
            } else if motion.hover > 0.0 {
                scene.fill_rect(row, pal.hover.faded(motion.hover), R_DECK_BTN);
            }
            scene.mark_hit_styled(&hit_id);

            let rcy = row.y + row.h * 0.5;
            let mut rx_text = row.x + 10.0;
            let icon = match m.item.group {
                PaletteGroup::Models => IconId::Chip,
                PaletteGroup::Commands => IconId::Retry,
                PaletteGroup::Files => IconId::File,
                PaletteGroup::Sessions => IconId::Chat,
                PaletteGroup::Branches => IconId::Fork,
                PaletteGroup::Members => IconId::User,
            };
            scene.icon(icon, Rect::new(rx_text, rcy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
            rx_text += 26.0;

            // Draw title with matched characters bolded
            rx_text = draw_highlighted_title(
                scene,
                measurer,
                rx_text,
                rcy - ui_tm.line_height * 0.5,
                &m.item.title,
                &m.match_indices,
                pal.fg1,
                ui_tm.size,
                ui_tm.line_height,
            );

            // Optional capability tag (`image`)
            if let Some(tag) = &m.item.tag {
                rx_text += 10.0;
                let tw = measurer.measure_width(tag, meta_tm.size, true) + 10.0;
                let tag_rect = Rect::new(rx_text, rcy - 9.0, tw, 18.0);
                scene.fill_rect(tag_rect, pal.sel, 4.0);
                let tag_hit = !query.trim().is_empty() && tag.to_lowercase().contains(&query.trim().to_lowercase());
                scene.text(
                    tag_rect.x + 5.0,
                    rcy - meta_tm.line_height * 0.5,
                    tag,
                    pal.fg2,
                    meta_tm.size,
                    meta_tm.line_height,
                    true,
                    if tag_hit { FontWeight::Semibold } else { FontWeight::Regular },
                    false,
                    None,
                );
            }

            // Right side: residency (`● hot ↵` / `⌥↵ warm  ○ cold`) or date
            let mut right_cursor = row.right() - 12.0;
            if let Some(residency) = &m.item.residency {
                match residency {
                    ModelResidency::Hot { .. } => {
                        if is_sel {
                            let kw = measurer.measure_width("↵", meta_tm.size, true) + 10.0;
                            let kr = Rect::new(right_cursor - kw, rcy - 8.5, kw, 17.0);
                            scene.stroke_rect(kr, pal.line, 1.0, 4.0, false);
                            scene.text(
                                kr.x + 5.0,
                                rcy - meta_tm.line_height * 0.5,
                                "↵",
                                pal.fg3,
                                meta_tm.size,
                                meta_tm.line_height,
                                true,
                                FontWeight::Regular,
                                false,
                                None,
                            );
                            right_cursor = kr.x - 7.0;
                        }
                        let hot_w = measurer.measure_width("hot", meta_tm.size, true);
                        scene.text(
                            right_cursor - hot_w,
                            rcy - meta_tm.line_height * 0.5,
                            "hot",
                            pal.fg3,
                            meta_tm.size,
                            meta_tm.line_height,
                            true,
                            FontWeight::Regular,
                            false,
                            None,
                        );
                        let dot_x = right_cursor - hot_w - 11.0;
                        scene.fill_rect(Rect::new(dot_x, rcy - 3.0, 6.0, 6.0), pal.green, 3.0);
                    }
                    ModelResidency::Cold => {
                        let cold_w = measurer.measure_width("cold", meta_tm.size, true);
                        scene.text(
                            right_cursor - cold_w,
                            rcy - meta_tm.line_height * 0.5,
                            "cold",
                            pal.fg3,
                            meta_tm.size,
                            meta_tm.line_height,
                            true,
                            FontWeight::Regular,
                            false,
                            None,
                        );
                        let dot_x = right_cursor - cold_w - 11.0;
                        scene.stroke_rect(
                            Rect::new(dot_x, rcy - 3.0, 6.0, 6.0),
                            pal.fg3,
                            1.2,
                            3.0,
                            false,
                        );
                        let warm_w = measurer.measure_width(&warm_label, meta_tm.size, true) + 10.0;
                        let wr = Rect::new(dot_x - 10.0 - warm_w, rcy - 8.5, warm_w, 17.0);
                        scene.stroke_rect(wr, pal.line, 1.0, 4.0, false);
                        scene.text(
                            wr.x + 5.0,
                            rcy - meta_tm.line_height * 0.5,
                            &warm_label,
                            pal.fg3,
                            meta_tm.size,
                            meta_tm.line_height,
                            true,
                            FontWeight::Regular,
                            false,
                            None,
                        );
                    }
                    ModelResidency::Loading { percent: None } => {}
                    ModelResidency::Loading { percent: Some(percent) } => {
                        let pct = format!("{:.0}%", percent);
                        let pw = measurer.measure_width(&pct, meta_tm.size, true);
                        scene.text(
                            right_cursor - pw,
                            rcy - meta_tm.line_height * 0.5,
                            &pct,
                            pal.accent,
                            meta_tm.size,
                            meta_tm.line_height,
                            true,
                            FontWeight::Regular,
                            false,
                            None,
                        );
                    }
                }
            } else if let Some(rm) = &m.item.right_meta {
                let rw = measurer.measure_width(rm, meta_tm.size, true);
                scene.text(
                    right_cursor - rw,
                    rcy - meta_tm.line_height * 0.5,
                    rm,
                    pal.fg3,
                    meta_tm.size,
                    meta_tm.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    None,
                );
            }

            scene.push_hit(HitRegion {
                id: hit_id,
                rect: row,
                cursor: CursorKind::Pointer,
                action: m.item.action.clone(),
                payload: m.item.payload.clone(),
            });
            y += 36.0;
        }
    }
    scene.pop_clip();

    let _ = truncate_end;
    (rect, input_rect)
}

#[allow(clippy::too_many_arguments)]
fn draw_highlighted_title(
    scene: &mut SceneBuilder,
    measurer: &dyn TextMeasurer,
    mut x: f32,
    y: f32,
    title: &str,
    match_indices: &[usize],
    color: vf_gpui::theme::Color,
    size: f32,
    line_h: f32,
) -> f32 {
    if match_indices.is_empty() {
        scene.text(x, y, title, color, size, line_h, false, FontWeight::Regular, false, None);
        return x + measurer.measure_width(title, size, false);
    }
    let mut run = String::new();
    let mut run_bold = false;
    for (idx, ch) in title.chars().enumerate() {
        let is_bold = match_indices.contains(&idx);
        if !run.is_empty() && is_bold != run_bold {
            let weight = if run_bold { FontWeight::Semibold } else { FontWeight::Regular };
            scene.text(x, y, &run, color, size, line_h, false, weight, false, None);
            x += measurer.measure_weighted(&run, size, false, weight);
            run.clear();
        }
        run_bold = is_bold;
        run.push(ch);
    }
    if !run.is_empty() {
        let weight = if run_bold { FontWeight::Semibold } else { FontWeight::Regular };
        scene.text(x, y, &run, color, size, line_h, false, weight, false, None);
        x += measurer.measure_weighted(&run, size, false, weight);
    }
    x
}

fn draw_search_icon(scene: &mut SceneBuilder, rect: Rect, color: vf_gpui::theme::Color) {
    let r = rect.w * 0.34;
    let cx = rect.x + rect.w * 0.42;
    let cy = rect.y + rect.h * 0.42;
    let circle = PathData::new().arc(cx, cy, r, 0.0, 360.0);
    scene.path(&circle, color, Some(1.4));
    scene.line(
        cx + r * 0.72,
        cy + r * 0.72,
        rect.right() - 1.5,
        rect.bottom() - 1.5,
        color,
        1.4,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuzzy_search_filters_and_matches_across_groups() {
        let items = vec![
            PaletteItem {
                group: PaletteGroup::Models,
                title: "Qwen3.8-VL-32B".to_owned(),
                tag: Some("image".to_owned()),
                residency: Some(ModelResidency::Hot {
                    context_label: "1M".to_owned(),
                }),
                right_meta: None,
                action: "composer:select_model".to_owned(),
                payload: "qwen-vl".to_owned(),
            },
            PaletteItem {
                group: PaletteGroup::Commands,
                title: "Remove image and retry".to_owned(),
                tag: None,
                residency: None,
                right_meta: None,
                action: "error:remove_image".to_owned(),
                payload: String::new(),
            },
        ];
        let matches = filter_palette_items(&items, "image");
        assert_eq!(matches.len(), 2);
        let cmd_only = filter_palette_items(&items, "/image");
        assert_eq!(cmd_only.len(), 1);
        assert_eq!(cmd_only.first().map(|m| m.item.group), Some(PaletteGroup::Commands));
        // `>` is no longer a prefix filter.
        assert!(filter_palette_items(&items, ">image").is_empty());
        let model_only = filter_palette_items(&items, ":qwen");
        assert_eq!(model_only.len(), 1);
        assert_eq!(model_only.first().map(|m| m.item.group), Some(PaletteGroup::Models));
    }

    #[test]
    fn at_prefix_filters_files_and_members() {
        let items = vec![
            PaletteItem {
                group: PaletteGroup::Files,
                title: "crates/vf-web/src/app.rs".to_owned(),
                tag: None,
                residency: None,
                right_meta: None,
                action: "topbar:changes".to_owned(),
                payload: "crates/vf-web/src/app.rs".to_owned(),
            },
            PaletteItem {
                group: PaletteGroup::Members,
                title: "Lead".to_owned(),
                tag: None,
                residency: None,
                right_meta: None,
                action: "composer:insert_mention".to_owned(),
                payload: "@Lead".to_owned(),
            },
            PaletteItem {
                group: PaletteGroup::Branches,
                title: "feat/app".to_owned(),
                tag: None,
                residency: None,
                right_meta: None,
                action: "branch:checkout".to_owned(),
                payload: "b1".to_owned(),
            },
        ];
        let mentions = filter_palette_items(&items, "@");
        assert_eq!(mentions.len(), 2);
        assert!(mentions.iter().all(|m| matches!(m.item.group, PaletteGroup::Files | PaletteGroup::Members)));
    }
}
