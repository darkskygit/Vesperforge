use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HitHoverStyle, ICON_STROKE, IconId, SceneBuilder, TextAlign};
use vf_gpui::text::{TextMeasurer, TypeMetrics};
use vf_gpui::theme::{Color, ThemeMode, ThemeTokenStore};

use crate::tokens::{HAIRLINE, Palette2026, R_CHIP, R_DECK_BTN, RectExt, TypeRole};

use super::hit::hit_id;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ButtonKind {
    Primary,
    Secondary,
    Ghost,
    Reversed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ButtonSize {
    Regular,
    Compact,
}

impl ButtonSize {
    pub const fn height(self) -> f32 {
        match self {
            Self::Regular => 28.0,
            Self::Compact => 22.0,
        }
    }

    fn radius(self) -> f32 {
        match self {
            Self::Regular => R_DECK_BTN,
            Self::Compact => R_CHIP,
        }
    }
}

#[derive(Clone, Copy)]
pub struct ButtonStyle {
    pub kind: ButtonKind,
    pub size: ButtonSize,
    pub focused: bool,
    pub disabled: bool,
    pub selected: bool,
    pub tinted: bool,
    pub link_ink: bool,
}

impl ButtonKind {
    pub const fn style(self) -> ButtonStyle {
        ButtonStyle {
            kind: self,
            size: ButtonSize::Regular,
            focused: false,
            disabled: false,
            selected: false,
            tinted: false,
            link_ink: false,
        }
    }
}

impl ButtonStyle {
    pub fn compact(self) -> Self {
        Self { size: ButtonSize::Compact, ..self }
    }

    pub fn disabled(self, disabled: bool) -> Self {
        Self { disabled, ..self }
    }

    pub fn focused(self, focused: bool) -> Self {
        Self { focused, ..self }
    }

    pub fn link_ink(self) -> Self {
        Self { link_ink: true, ..self }
    }
}

/// A button's activation and optional tooltip. A larger target keeps the face at its visual size.
pub struct ButtonHit<'a> {
    pub action: &'a str,
    pub payload: String,
    pub id: Option<&'a str>,
    pub tooltip: Option<(&'a str, Option<&'a str>)>,
    pub target: Option<Rect>,
}

impl<'a> ButtonHit<'a> {
    pub fn new(action: &'a str, payload: impl Into<String>) -> Self {
        Self { action, payload: payload.into(), id: None, tooltip: None, target: None }
    }

    pub fn tip(mut self, text: &'a str, keycap: Option<&'a str>) -> Self {
        self.tooltip = Some((text, keycap));
        self
    }
}

fn button_height(rect: Rect, size: ButtonSize) -> Rect {
    let h = size.height();
    Rect::new(rect.x, rect.y + (rect.h - h) * 0.5, rect.w, h)
}

fn focus_outline(scene: &mut SceneBuilder, rect: Rect, ink: Color, radius: f32) {
    scene.stroke_rect(Rect::new(rect.x - 3.0, rect.y - 3.0, rect.w + 6.0, rect.h + 6.0), ink, 2.0, radius + 3.0, false);
}

/// Draws the rounded focus ring of a non-button control.
pub fn focus_ring(scene: &mut SceneBuilder, theme: &ThemeTokenStore, mode: ThemeMode, rect: Rect) {
    focus_ring_with_radius(scene, theme, mode, rect, theme.geometry().capsule(rect.h));
}

pub(crate) fn focus_ring_with_radius(scene: &mut SceneBuilder, theme: &ThemeTokenStore, mode: ThemeMode, rect: Rect, radius: f32) {
    focus_outline(scene, rect, theme.color(mode, "accent"), radius);
}

/// Width of a button with `text` at `tm` and horizontal padding of 2.5u. Labels are medium weight.
pub fn button_width(measurer: &dyn TextMeasurer, text: &str, tm: TypeMetrics, u: f32) -> f32 {
    measurer.measure_weighted(text, tm.size, false, FontWeight::Medium) + 5.0 * u
}

fn button_fill(scene: &mut SceneBuilder, pal: &Palette2026, r: Rect, style: ButtonStyle) -> Color {
    let (fill, fg) = match style.kind {
        ButtonKind::Primary => (Some(pal.accent_bg), Color::rgb(255, 255, 255)),
        ButtonKind::Reversed => (Some(pal.fg1), pal.bg1),
        ButtonKind::Secondary => (None, pal.fg1),
        ButtonKind::Ghost if style.selected => (Some(pal.sel), pal.fg1),
        ButtonKind::Ghost if style.link_ink && !style.disabled => (None, pal.link),
        ButtonKind::Ghost if style.tinted => (Some(pal.hover), pal.fg2),
        ButtonKind::Ghost => (None, pal.fg2),
    };
    let solid = matches!(style.kind, ButtonKind::Primary | ButtonKind::Reversed);
    if let Some(fill) = fill {
        scene.fill_rect(r, if style.disabled && solid { pal.well } else { fill }, style.size.radius());
    }
    if style.kind == ButtonKind::Secondary {
        scene.stroke_rect(r, pal.line2, HAIRLINE, style.size.radius(), false);
    }
    if style.focused && !style.disabled {
        focus_outline(scene, r, pal.accent, style.size.radius());
    }
    if style.disabled { pal.fg3 } else { fg }
}

/// Paint feedback on the visible face and register the independent pointer/touch target.
fn activate(scene: &mut SceneBuilder, pal: &Palette2026, r: Rect, style: ButtonStyle, hit: ButtonHit<'_>, solid: bool) {
    let id = hit_id(&hit);
    if let Some((text, keycap)) = hit.tooltip {
        scene.tooltip(&id, text, keycap);
    }
    if !style.disabled {
        let motion = scene.motion(&id);
        let (hover, press) = if solid {
            (Color::rgba(255, 255, 255, 26), Color::rgba(0, 0, 0, 26))
        } else {
            (if style.tinted { pal.sel } else { pal.hover }, pal.sel)
        };
        let hover_alpha = motion.hover * (1.0 - motion.press);
        if hover_alpha > 0.001 {
            scene.fill_rect(r, hover.faded(hover_alpha), style.size.radius());
        }
        if motion.press > 0.001 {
            scene.fill_rect(r, press.faded(motion.press), style.size.radius());
        }
    }
    scene.set_hit_hover(&id, HitHoverStyle::None);
    scene.push_hit(HitRegion {
        id,
        rect: hit.target.unwrap_or(r),
        cursor: if style.disabled { CursorKind::Default } else { CursorKind::Pointer },
        action: if style.disabled { String::new() } else { hit.action.to_owned() },
        payload: hit.payload,
    });
}

/// Draws the face and returns the content bounds and foreground for composite labels.
pub fn button_face(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, style: ButtonStyle, hit: Option<ButtonHit<'_>>) -> (Rect, Color) {
    let r = button_height(rect, style.size);
    let fg = button_fill(scene, pal, r, style);
    if let Some(hit) = hit {
        activate(scene, pal, r, style, hit, matches!(style.kind, ButtonKind::Primary | ButtonKind::Reversed));
    }
    (r, fg)
}

pub(crate) fn button_progress(scene: &mut SceneBuilder, pal: &Palette2026, face: Rect, progress: f32) {
    scene.push_clip(face);
    scene.fill_rect(
        Rect::new(face.x, face.y, face.w * progress.clamp(0.0, 1.0), face.h),
        pal.sel, R_DECK_BTN,
    );
    scene.pop_clip();
}

pub fn button(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, style: ButtonStyle, text: &str, hit: ButtonHit<'_>) {
    let pad = if style.size == ButtonSize::Compact { 8.0 } else { 11.0 };
    let (r, fg) = button_face(scene, pal, rect, style, Some(hit));
    let tm = TypeRole::Ui.metrics();
    let weight = if matches!(style.kind, ButtonKind::Primary | ButtonKind::Reversed) { FontWeight::Medium } else { FontWeight::Regular };
    let label_rect = r.inset(pad, (r.h - tm.line_height) * 0.5);
    scene.label(label_rect, text, fg, tm.size, tm.mono, weight, TextAlign::Center);
}

pub enum ButtonIcon {
    Glyph(IconId),
    Success(IconId),
    Warning(IconId),
    Crossfade { from: IconId, to: IconId, progress: f32 },
}

impl From<IconId> for ButtonIcon {
    fn from(icon: IconId) -> Self {
        Self::Glyph(icon)
    }
}

fn icon_rect(r: Rect, size: ButtonSize) -> Rect {
    let side = match size { ButtonSize::Regular => 16.0, ButtonSize::Compact => 14.0 };
    Rect::new(r.x + (r.w - side) * 0.5, r.y + (r.h - side) * 0.5, side, side)
}

pub fn icon_button(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, style: ButtonStyle, icon: impl Into<ButtonIcon>, hit: ButtonHit<'_>, tooltip: (&str, Option<&str>)) {
    let (r, fg) = button_face(scene, pal, rect, style, Some(hit.tip(tooltip.0, tooltip.1)));
    let r = icon_rect(r, style.size);
    match icon.into() {
        ButtonIcon::Glyph(icon) => scene.icon(icon, r, fg, ICON_STROKE),
        ButtonIcon::Success(icon) => scene.icon(icon, r, if style.disabled { fg } else { pal.green }, ICON_STROKE),
        ButtonIcon::Warning(icon) => scene.icon(icon, r, if style.disabled { fg } else { pal.amber }, ICON_STROKE),
        ButtonIcon::Crossfade { from, to, progress } => {
            if progress < 1.0 {
                scene.icon(from, r, fg.faded(1.0 - progress), ICON_STROKE);
            }
            scene.icon(to, r, fg.faded(progress), ICON_STROKE);
        }
    }
}

pub(crate) fn page_icon_button(scene: &mut SceneBuilder, pal: &Palette2026, face: Rect,
    style: ButtonStyle, icon: Option<IconId>, hit: ButtonHit<'_>, tooltip: &str,
) {
    let style = style.compact();
    let fg = button_fill(scene, pal, face, style);
    let solid = matches!(style.kind, ButtonKind::Primary | ButtonKind::Reversed);
    activate(scene, pal, face, style, hit.tip(tooltip, None), solid);
    let glyph = icon_rect(face, style.size);
    if let Some(icon) = icon {
        scene.icon(icon, glyph, fg, ICON_STROKE);
    } else {
        scene.stroke_rect(glyph, fg, HAIRLINE, R_CHIP / 3.0, false);
    }
}

pub(crate) fn options_button(scene: &mut SceneBuilder, pal: &Palette2026, face: Rect, hit: ButtonHit<'_>, enabled: bool) {
    let hover = if enabled { scene.motion(&hit_id(&hit)).hover } else { 0.0 };
    let style = ButtonKind::Ghost.style().compact().disabled(!enabled);
    let (face, _) = button_face(scene, pal, face, style, Some(hit.tip("Options", None)));
    scene.icon(IconId::ChevDown, icon_rect(face, style.size), pal.fg1.mix(pal.fg3, hover), ICON_STROKE);
}

pub fn split_button(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, style: ButtonStyle, main: ButtonHit<'_>, split: ButtonHit<'_>) -> (Rect, Color) {
    let r = button_height(rect, style.size);
    let fg = button_fill(scene, pal, r, style);
    let main_rect = Rect::new(r.x, r.y, r.w - 24.0, r.h);
    let end = Rect::new(main_rect.right(), r.y, 24.0, r.h);
    activate(scene, pal, main_rect, style, main, true);
    activate(scene, pal, end, style, split.tip("More approval options", None), true);
    scene.fill_rect(Rect::new(end.x, end.y, 1.0, end.h), fg.faded(0.32), 0.0);
    scene.icon(IconId::ChevDown, icon_rect(end, ButtonSize::Compact), fg, ICON_STROKE);
    (main_rect, fg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::input::ControlMotion;
    use vf_gpui::scene::DrawCommand;

    #[test]
    fn ghost_link_ink_depends_on_button_state() {
        for mode in [ThemeMode::Light, ThemeMode::Dark] {
            let pal = Palette2026::for_mode(mode);
            let rect = Rect::new(8.0, 8.0, 96.0, 28.0);
            let link = ButtonKind::Ghost.style().link_ink();
            for (style, expected) in [
                (link, pal.link),
                (link.disabled(true), pal.fg3),
                (ButtonStyle { selected: true, ..link }, pal.fg1),
                (ButtonKind::Ghost.style(), pal.fg2),
                (ButtonKind::Secondary.style().link_ink(), pal.fg1),
            ] {
                let mut scene = SceneBuilder::new(120.0, 90.0, 1.0);
                let (_, ink) = button_face(&mut scene, &pal, rect, style, None);
                assert_eq!(ink, expected);
            }
        }
    }

    #[test]
    fn disabled_button_face_uses_neutral_ink_and_keeps_only_tooltip_hits() {
        for mode in [ThemeMode::Light, ThemeMode::Dark] {
            let pal = Palette2026::for_mode(mode);
            let r = Rect::new(8.0, 8.0, 96.0, 28.0);
            for kind in [ButtonKind::Primary, ButtonKind::Secondary, ButtonKind::Ghost, ButtonKind::Reversed] {
                let mut scene = SceneBuilder::new(120.0, 90.0, 1.0);
                let style = kind.style().disabled(true);
                let (face, fg) = button_face(&mut scene, &pal, r, style, Some(ButtonHit::new("apply", "item").tip("Waiting", None)));
                assert_eq!(face, r);
                assert_eq!(fg, pal.fg3);
                let frame = scene.finish();
                assert_eq!(frame.hit_regions[0].action, "");
                assert_eq!(frame.hit_regions[0].cursor, CursorKind::Default);
                assert_eq!(frame.tooltips["apply:item"].label, "Waiting");
                let fills: Vec<_> = frame.commands.iter().filter_map(|cmd| match cmd {
                    DrawCommand::FillRect { color, radius, .. } => Some((color.as_str(), *radius)),
                    _ => None,
                }).collect();
                match kind {
                    ButtonKind::Primary | ButtonKind::Reversed => assert_eq!(fills, [(pal.well.to_css().as_str(), R_DECK_BTN)]),
                    ButtonKind::Secondary => assert!(fills.is_empty()),
                    ButtonKind::Ghost => assert!(fills.is_empty()),
                }
            }
        }
    }

    #[test]
    fn compact_icon_button_paints_press_inside_its_larger_touch_hit() {
        let pal = Palette2026::light();
        let rect = Rect::new(20.0, 20.0, 22.0, 22.0);
        let target = Rect::new(9.0, 9.0, 44.0, 44.0);
        let mut scene = SceneBuilder::new(100.0, 90.0, 1.0);
        scene.set_interaction([("copy:file".to_owned(), ControlMotion { hover: 1.0, press: 1.0 })].into());
        icon_button(&mut scene, &pal, rect, ButtonKind::Ghost.style().compact().focused(true), IconId::Copy,
            ButtonHit { target: Some(target), ..ButtonHit::new("copy", "file") }, ("Copy", Some("c")));
        let frame = scene.finish();
        assert_eq!(frame.hit_regions[0].rect, target);
        assert_eq!(frame.tooltips["copy:file"].keycap.as_deref(), Some("c"));
        assert!(frame.commands.iter().any(|cmd| matches!(cmd,
            DrawCommand::FillRect { rect: r, radius, color } if *r == rect && *radius == R_CHIP && *color == pal.sel.to_css()
        )));
        assert!(frame.commands.iter().any(|cmd| matches!(cmd,
            DrawCommand::StrokeRect { rect: r, radius, width, .. }
                if *r == Rect::new(17.0, 17.0, 28.0, 28.0) && *radius == R_CHIP + 3.0 && *width == 2.0
        )));
    }
}

pub(crate) fn page_button(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, style: ButtonStyle,
    text: &str, external: bool, hit: ButtonHit<'_>) {
    if !external {
        button(scene, pal, rect, style, text, hit);
        return;
    }
    let (face, ink) = button_face(scene, pal, rect, style, Some(hit));
    let tm = TypeRole::Ui.metrics();
    let y = face.y + (face.h - tm.line_height) * 0.5;
    scene.label(Rect::new(face.x + 5.0, y, (face.w - 24.0).max(0.0), tm.line_height), text,
        ink, tm.size, tm.mono, if matches!(style.kind, ButtonKind::Primary | ButtonKind::Reversed) { FontWeight::Medium } else { FontWeight::Regular }, TextAlign::Center);
    scene.icon(IconId::External, Rect::new(face.right() - 17.0, face.y + (face.h - 11.0) * 0.5, 11.0, 11.0),
        ink, ICON_STROKE);
}
