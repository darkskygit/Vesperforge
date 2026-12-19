use vf_gpui::layout::Rect;
use vf_gpui::scene::{DrawCommand, FontWeight, TextAlign};
use vf_gpui::text::TextMeasurer;
use vf_gpui::theme::{Color, ThemeMode};
use vf_web::tokens::{HAIRLINE, Palette2026, R_DECK_BTN, TypeRole};

use crate::editor::TextEditState;

use super::{AnchorOverlay, FocusTarget, ImeHostOp, SlotGeom, TextInputHost};

impl TextInputHost {
    pub fn update_ime_cursor_area(&mut self, m: &dyn TextMeasurer) {
        if !self.has_active_input() {
            return;
        }
        let Some(g) = self.active_geom() else {
            return;
        };
        let Some(ed) = self.active_editor_mut() else {
            return;
        };
        let display = ed.display_text().into_owned();
        let lines = ed.layout_lines(m, g.rect.w, g.fs, g.mono);
        let caret_off = active_caret_offset(ed);
        let (cl, caret_x) = ed.caret_pos_in_lines(&display, caret_off, &lines, m, g.fs, g.mono);
        ed.ensure_caret_visible(caret_x, cl, g.lh, g.rect.w, g.rect.h);
        if !g.scrolls {
            ed.scroll_y = 0.0;
        }

        let (sa, _) = ed.selection_range();
        let (off, cw) = match &ed.preedit {
            Some(p) => match p.clause {
                Some((cs, ce)) if cs < ce => {
                    let w = m
                        .measure_width(
                            p.text.get(cs..ce).unwrap_or(""),
                            g.fs,
                            g.mono,
                            FontWeight::Regular,
                        )
                        .max(2.0);
                    (sa + cs, w)
                }
                _ => (sa, 2.0),
            },
            None => (ed.cursor, 2.0),
        };
        let (li, cx) = ed.caret_pos_in_lines(&display, off, &lines, m, g.fs, g.mono);
        let pad = if ed.multiline {
            0.0
        } else {
            ((g.rect.h - g.lh) * 0.5).max(0.0)
        };
        let ay = g.rect.y + g.offset_y;
        let x = (g.rect.x + cx - ed.scroll_x)
            .clamp(g.rect.x, (g.rect.x + g.rect.w - 2.0).max(g.rect.x))
            .round() as i32;
        let y = (ay + pad + li as f32 * g.lh - ed.scroll_y)
            .clamp(ay, (ay + g.rect.h - g.lh.min(g.rect.h)).max(ay))
            .round() as i32;
        let (w, h) = (cw.round().max(2.0) as i32, g.lh.round().max(1.0) as i32);
        if self.last_ime_area != Some([x, y, w, h]) {
            self.last_ime_area = Some([x, y, w, h]);
            self.pending_ops
                .push(ImeHostOp::SetImeCursorArea { x, y, w, h });
        }
    }

    pub fn build_overlay(&mut self, m: &dyn TextMeasurer, dark: bool) -> AnchorOverlay {
        let mut out = AnchorOverlay::default();
        let pal = Palette2026::for_mode(if dark {
            ThemeMode::Dark
        } else {
            ThemeMode::Light
        });
        let fg = pal.fg1.to_css();
        let muted = pal.fg3.to_css();
        let sel = pal.selection_wash.to_css();
        let surf_bg = pal.card_well.to_css();
        let surf_bd = pal.line2.to_css();
        let ui_metrics = TypeRole::Ui.metrics();
        let caret = self.window_focused
            && !self.security_dialog_open
            && (self.caret_visible || self.is_composing());
        if let Some(g) = self.composer_geom {
            emit_editor(
                &mut out.stage1,
                &mut self.composer,
                g,
                1.0,
                None,
                &fg,
                &muted,
                &sel,
                self.focus == FocusTarget::Composer && !g.inert && caret,
                Some(pal.raised),
                m,
            );
        }
        for surf in &self.surfaces {
            out.stage1.push(DrawCommand::FillRect {
                rect: surf.rect,
                color: surf_bg.clone(),
                radius: R_DECK_BTN,
            });
            out.stage1.push(DrawCommand::StrokeRect {
                rect: surf.rect,
                color: surf_bd.clone(),
                width: HAIRLINE,
                radius: R_DECK_BTN,
                dashed: false,
            });
            out.stage1.push(DrawCommand::Text {
                x: surf.rect.x + 12.0,
                y: surf.rect.y + (surf.rect.h - ui_metrics.line_height) * 0.5,
                text: surf.label.clone(),
                color: muted.clone(),
                size: ui_metrics.size,
                line_height: ui_metrics.line_height,
                mono: ui_metrics.mono,
                weight: 400,
                italic: false,
                max_width: Some((surf.rect.w - 24.0).max(16.0)),
                align: TextAlign::Left,
            });
        }
        if let Some(s) = &mut self.ephemeral
            && !s.geom.inert
        {
            let dest = if s.stage4 {
                &mut out.stage4
            } else {
                &mut out.stage1
            };
            emit_editor(
                dest,
                &mut s.editor,
                s.geom,
                s.opacity,
                Some(&s.placeholder),
                &fg,
                &muted,
                &sel,
                self.focus == FocusTarget::Ephemeral && caret,
                None,
                m,
            );
        }
        out
    }
}

fn active_caret_offset(ed: &TextEditState) -> usize {
    match (&ed.preedit, ed.preedit_display_range()) {
        (Some(p), Some(pr)) => match p.clause {
            Some((cs, ce)) if cs == ce => pr.start + cs,
            _ => pr.end,
        },
        _ => ed.cursor,
    }
}

pub(super) fn offset_rect(r: Rect, dy: f32) -> Rect {
    Rect::new(r.x, r.y + dy, r.w, r.h)
}

pub(super) fn rect_contains(r: Rect, x: f32, y: f32) -> bool {
    x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h
}

#[allow(clippy::too_many_arguments)]
fn emit_editor(
    out: &mut Vec<DrawCommand>,
    ed: &mut TextEditState,
    g: SlotGeom,
    opacity: f32,
    ph: Option<&str>,
    fg: &str,
    muted: &str,
    sel_bg: &str,
    draw_caret: bool,
    edge_fade: Option<Color>,
    m: &dyn TextMeasurer,
) {
    let rect = offset_rect(g.rect, g.offset_y);
    let clip = offset_rect(g.clip.unwrap_or(g.rect), g.offset_y);
    if opacity <= 0.01 || clip.w <= 0.0 || clip.h <= 0.0 {
        return;
    }
    let display = ed.display_text().into_owned();
    let will_draw_caret = draw_caret
        && ed
            .preedit
            .as_ref()
            .is_none_or(|p| p.clause.is_none_or(|(cs, ce)| cs == ce));
    if display.is_empty() && ph.is_none_or(str::is_empty) && !will_draw_caret {
        return;
    }
    let lines = ed.layout_lines(m, rect.w, g.fs, g.mono);
    let caret_off = active_caret_offset(ed);
    let (cl, cx) = ed.caret_pos_in_lines(&display, caret_off, &lines, m, g.fs, g.mono);
    ed.ensure_caret_visible(cx, cl, g.lh, rect.w, rect.h);
    if !g.scrolls {
        ed.scroll_y = 0.0;
    }
    let use_op = opacity < 0.999;
    if use_op {
        out.push(DrawCommand::PushLayer {
            alpha: opacity,
            scale: 1.0,
            origin_x: 0.0,
            origin_y: 0.0,
            offset_x: 0.0,
            offset_y: 0.0,
        });
    }
    out.push(DrawCommand::PushClip { rect: clip });
    let pad = if ed.multiline {
        0.0
    } else {
        ((rect.h - g.lh) * 0.5).max(0.0)
    };
    let (bx, by) = (rect.x - ed.scroll_x, rect.y + pad - ed.scroll_y);
    let meas = |s: &str| m.measure_width(s, g.fs, g.mono, FontWeight::Regular);
    if display.is_empty() {
        if let Some(p) = ph
            && !p.is_empty()
        {
            out.push(DrawCommand::Text {
                x: bx,
                y: by,
                text: p.into(),
                color: muted.into(),
                size: g.fs,
                line_height: g.lh,
                mono: g.mono,
                weight: 400,
                italic: false,
                max_width: Some(rect.w),
                align: TextAlign::Left,
            });
        }
    } else {
        if !ed.is_composing() && ed.has_selection() {
            let (sa, sb) = ed.selection_range();
            for (idx, l) in lines.iter().enumerate() {
                let (s, e) = (sa.max(l.range.start), sb.min(l.range.end));
                if s < e {
                    let x0 = meas(display.get(l.range.start..s).unwrap_or(""));
                    let x1 = meas(display.get(l.range.start..e).unwrap_or(""));
                    out.push(DrawCommand::FillRect {
                        rect: Rect::new(bx + x0, by + idx as f32 * g.lh, (x1 - x0).max(2.0), g.lh),
                        color: sel_bg.into(),
                        radius: 2.0,
                    });
                }
            }
        }
        for (idx, l) in lines.iter().enumerate() {
            let ly = by + idx as f32 * g.lh;
            if ly + g.lh < clip.y || ly > clip.y + clip.h {
                continue;
            }
            let seg = display.get(l.visible.clone()).unwrap_or("");
            if !seg.is_empty() {
                out.push(DrawCommand::Text {
                    x: bx,
                    y: ly,
                    text: seg.into(),
                    color: fg.into(),
                    size: g.fs,
                    line_height: g.lh,
                    mono: g.mono,
                    weight: 400,
                    italic: false,
                    max_width: None,
                    align: TextAlign::Left,
                });
            }
            if let Some(pr) = ed.preedit_display_range() {
                let mut ul = |a: usize, b: usize, col: &str, w: f32| {
                    let (s, e) = (a.max(l.range.start), b.min(l.range.end));
                    if s < e {
                        let y = by + (idx as f32 + 1.0) * g.lh - 2.0;
                        out.push(DrawCommand::Line {
                            x1: bx + meas(display.get(l.range.start..s).unwrap_or("")),
                            y1: y,
                            x2: bx + meas(display.get(l.range.start..e).unwrap_or("")),
                            y2: y,
                            color: col.into(),
                            width: w,
                        });
                    }
                };
                ul(pr.start, pr.end, muted, 1.0);
                if let Some((cs, ce)) = ed.preedit.as_ref().and_then(|p| p.clause) {
                    ul(pr.start + cs, pr.start + ce, fg, 2.0);
                }
            }
        }
    }
    if will_draw_caret {
        out.push(DrawCommand::FillRect {
            rect: Rect::new(
                bx + cx,
                by + cl as f32 * g.lh + 2.0,
                1.5,
                (g.lh - 4.0).max(g.fs),
            ),
            color: fg.into(),
            radius: 0.5,
        });
    }
    if let Some(edge) = edge_fade.filter(|_| g.scrolls) {
        // A slot at its line limit scrolls inside. Its clipped edges fade over 12 px.
        let content_h = lines.len() as f32 * g.lh;
        let (solid, clear) = (edge.to_css(), edge.faded(0.0).to_css());
        if ed.scroll_y > 0.5 {
            out.push(DrawCommand::GradientFill {
                rect: Rect::new(clip.x, rect.y, clip.w, EDGE_FADE),
                top: solid.clone(),
                bottom: clear.clone(),
            });
        }
        if ed.scroll_y + rect.h < content_h - 0.5 {
            out.push(DrawCommand::GradientFill {
                rect: Rect::new(clip.x, rect.y + rect.h - EDGE_FADE, clip.w, EDGE_FADE),
                top: clear,
                bottom: solid,
            });
        }
    }
    out.push(DrawCommand::PopClip);
    if use_op {
        out.push(DrawCommand::PopLayer);
    }
}

/// Height of the fade on a scrolled slot's clipped edge.
const EDGE_FADE: f32 = 12.0;
