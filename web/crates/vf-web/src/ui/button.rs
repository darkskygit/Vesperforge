use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::{InlineRow, Rect};
use vf_gpui::scene::{FontWeight, HitHoverStyle, ICON_STROKE, IconId, SceneBuilder, TextAlign};
use vf_gpui::text::{TextMeasurer, TypeMetrics};
use vf_gpui::theme::{Color, ThemeMode, ThemeTokenStore};

use crate::tokens::{HAIRLINE, Palette2026, R_CHIP, R_DECK_BTN, RectExt, TypeRole};

use super::hit::hit_id;
use super::keycap::{KeycapStyle, keycap};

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
    measurer.measure_width(text, tm.size, false, FontWeight::Medium) + 5.0 * u
}

fn button_fill(scene: &mut SceneBuilder, pal: &Palette2026, r: Rect, style: ButtonStyle) -> Color {
    let (fill, fg) = match style.kind {
        ButtonKind::Primary => (Some(pal.accent_bg), Color::rgb(255, 255, 255)),
        ButtonKind::Reversed => (Some(pal.fg1), pal.bg1),
        ButtonKind::Secondary | ButtonKind::Ghost if style.selected && !style.disabled => (Some(pal.sel), pal.fg1),
        ButtonKind::Secondary => (None, pal.fg1),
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
fn activate(scene: &mut SceneBuilder, pal: &Palette2026, r: Rect, style: ButtonStyle, hit: ButtonHit<'_>) {
    let id = hit_id(&hit);
    if let Some((text, keycap)) = hit.tooltip {
        scene.tooltip(&id, text, keycap);
    }
    if !style.disabled {
        let motion = scene.motion(&id);
        let (hover, press) = match style.kind {
            ButtonKind::Primary => (pal.accent_bg_hover, pal.accent_bg_press),
            ButtonKind::Reversed => (Color::rgba(255, 255, 255, 26), Color::rgba(0, 0, 0, 26)),
            ButtonKind::Secondary | ButtonKind::Ghost => (if style.tinted { pal.sel } else { pal.hover }, pal.sel),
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
        activate(scene, pal, r, style, hit);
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

fn label_weight(kind: ButtonKind) -> FontWeight {
    if matches!(kind, ButtonKind::Primary | ButtonKind::Reversed) { FontWeight::Medium } else { FontWeight::Regular }
}

impl ButtonSize {
    const fn pad(self) -> f32 {
        match self {
            Self::Regular => 11.0,
            Self::Compact => 8.0,
        }
    }

    const fn gap(self) -> f32 {
        match self {
            Self::Regular => 6.0,
            Self::Compact => 4.0,
        }
    }

    const fn icon(self) -> f32 {
        match self {
            Self::Regular => 16.0,
            Self::Compact => 14.0,
        }
    }
}

pub fn button(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, style: ButtonStyle, text: &str, hit: ButtonHit<'_>) {
    let (r, fg) = button_face(scene, pal, rect, style, Some(hit));
    let tm = TypeRole::Ui.metrics();
    let pad = style.size.pad();
    scene.label(r.pad_x(pad, pad), text, fg, tm.size, tm.mono, label_weight(style.kind), TextAlign::Center);
}

/// Side of the status marks a button can lead with.
const MARK: f32 = 7.0;
/// Height of a keycap inside a button. Even, so it centers on whole device pixels.
pub const KEYCAP_H: f32 = 18.0;
const CHEVRON: f32 = 12.0;

/// What a composite button shows before its label.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ButtonLeading {
    Icon { id: IconId, color: Option<Color>, size: f32 },
    /// A solid status dot.
    Dot(Color),
    /// A hollow status dot.
    HollowDot(Color),
    /// A half filled loading dot.
    HalfDot(Color),
    StopSquare,
    Spinner { phase_deg: f32, radius: f32 },
}

/// What a composite button shows after its label.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ButtonTrailing<'a> {
    Chevron,
    Icon { id: IconId, color: Option<Color> },
    Keycap(&'a str),
    Spinner { phase_deg: f32, radius: f32 },
    /// Quiet text such as a countdown.
    Hint(&'a str),
}

/// `Center` centers the whole content. `Spread` keeps the label on the left and the trailing
/// part on the right edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ButtonAlign {
    Center,
    Spread,
}

/// A button with an optional leading mark, a label, a detail and a trailing part. `width` and
/// `render` share one layout, so a button sized by `width` paints its content symmetrically.
#[derive(Clone, Copy)]
pub struct ButtonSpec<'a> {
    pub style: ButtonStyle,
    pub text: &'a str,
    pub role: TypeRole,
    pub leading: Option<ButtonLeading>,
    pub trailing: Option<ButtonTrailing<'a>>,
    pub detail: Option<(&'a str, Color)>,
    pub align: ButtonAlign,
    pub arm_progress: Option<f32>,
    /// Label ink and weight in place of the ones the button kind picks.
    pub ink: Option<Color>,
    pub weight: Option<FontWeight>,
}

#[derive(Clone, Copy)]
struct SpecWidths {
    leading: f32,
    text: f32,
    detail: f32,
    trailing: f32,
}

impl SpecWidths {
    fn parts(self) -> [f32; 4] {
        [self.leading, self.text, self.detail, self.trailing]
    }
}

impl<'a> ButtonSpec<'a> {
    pub fn new(style: ButtonStyle, text: &'a str) -> Self {
        Self {
            style,
            text,
            role: TypeRole::Ui,
            leading: None,
            trailing: None,
            detail: None,
            align: ButtonAlign::Center,
            arm_progress: None,
            ink: None,
            weight: None,
        }
    }

    /// Uses the meta type role for compact text actions.
    pub fn meta(self) -> Self {
        Self { role: TypeRole::Meta, ..self }
    }

    pub fn leading(self, leading: ButtonLeading) -> Self {
        Self { leading: Some(leading), ..self }
    }

    pub fn trailing(self, trailing: ButtonTrailing<'a>) -> Self {
        Self { trailing: Some(trailing), ..self }
    }

    pub fn detail(self, text: &'a str, color: Color) -> Self {
        Self { detail: Some((text, color)), ..self }
    }

    pub fn spread(self) -> Self {
        Self { align: ButtonAlign::Spread, ..self }
    }

    pub fn arm_progress(self, progress: f32) -> Self {
        Self { arm_progress: Some(progress), ..self }
    }

    pub fn ink(self, ink: Color) -> Self {
        Self { ink: Some(ink), ..self }
    }

    pub fn weight(self, weight: FontWeight) -> Self {
        Self { weight: Some(weight), ..self }
    }

    fn text_weight(&self) -> FontWeight {
        self.weight.unwrap_or(label_weight(self.style.kind))
    }

    fn widths(&self, measurer: &dyn TextMeasurer) -> SpecWidths {
        let tm = self.role.metrics();
        let size = self.style.size;
        let leading = self.leading.map_or(0.0, |leading| match leading {
            ButtonLeading::Icon { size, .. } => size,
            ButtonLeading::Spinner { radius, .. } => radius * 2.0,
            ButtonLeading::Dot(_) | ButtonLeading::HollowDot(_) | ButtonLeading::HalfDot(_)
            | ButtonLeading::StopSquare => MARK,
        });
        let text = if self.text.is_empty() {
            0.0
        } else {
            measurer.measure_width(self.text, tm.size, tm.mono, self.text_weight())
        };
        let detail = self.detail.map_or(0.0, |(detail, _)| {
            measurer.measure_width(detail, tm.size, tm.mono, FontWeight::Regular)
        });
        let trailing = self.trailing.map_or(0.0, |trailing| match trailing {
            ButtonTrailing::Chevron => CHEVRON,
            ButtonTrailing::Icon { .. } => size.icon(),
            ButtonTrailing::Keycap(key) => keycap_width(measurer, key),
            ButtonTrailing::Spinner { radius, .. } => radius * 2.0,
            ButtonTrailing::Hint(hint) => measurer.measure_width(hint, tm.size, tm.mono, FontWeight::Regular),
        });
        SpecWidths { leading, text, detail, trailing }
    }

    fn content_width(&self, widths: SpecWidths) -> f32 {
        let parts = widths.parts();
        let shown = parts.iter().filter(|w| **w > 0.0).count();
        parts.iter().sum::<f32>() + shown.saturating_sub(1) as f32 * self.style.size.gap()
    }

    /// Width of the button at its natural size.
    pub fn width(&self, measurer: &dyn TextMeasurer) -> f32 {
        self.content_width(self.widths(measurer)) + 2.0 * self.style.size.pad()
    }

    fn keycap_style(&self) -> KeycapStyle {
        match self.style.kind {
            ButtonKind::Primary => KeycapStyle::OnAccent { enabled: !self.style.disabled },
            ButtonKind::Reversed => KeycapStyle::Reversed,
            ButtonKind::Secondary | ButtonKind::Ghost => KeycapStyle::Default,
        }
    }

    /// Paints the button into `rect` and returns its face.
    pub fn render(&self, scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer,
        rect: Rect, hit: Option<ButtonHit<'_>>) -> Rect {
        let (face, fg) = button_face(scene, pal, rect, self.style, hit);
        // Lay content out on the face as painted: fills and outlines snap to device pixels.
        let face = face.snap(scene.dpr());
        if let Some(progress) = self.arm_progress {
            button_progress(scene, pal, face, progress);
        }
        let widths = self.widths(measurer);
        let size = self.style.size;
        let (pad, gap) = (size.pad(), size.gap());
        let content = self.content_width(widths);
        let mut row = if self.align == ButtonAlign::Center && content <= face.w - 2.0 * pad {
            InlineRow::centered(face, content, gap)
        } else {
            InlineRow::new(face, pad, pad, gap)
        };
        let tm = self.role.metrics();
        if let Some(leading) = self.leading {
            let slot = row.take_left(widths.leading);
            let (cx, cy) = (slot.x + slot.w * 0.5, slot.center_y());
            match leading {
                ButtonLeading::Icon { id, color, size } => {
                    scene.icon(id, slot.centered(size, size), color.unwrap_or(fg), ICON_STROKE);
                }
                ButtonLeading::Dot(color) => scene.dot(cx, cy, MARK * 0.5, color, 1.0, 0.0),
                ButtonLeading::HollowDot(color) => scene.dot(cx, cy, MARK * 0.5, color, 0.0, crate::tokens::DOT_STROKE),
                ButtonLeading::HalfDot(color) => scene.dot(cx, cy, MARK * 0.5, color, 0.5, crate::tokens::DOT_STROKE),
                ButtonLeading::StopSquare => scene.fill_rect(slot.centered(MARK, MARK), fg, R_CHIP * 0.25),
                ButtonLeading::Spinner { phase_deg, radius } => scene.spinner(cx, cy, radius, fg, phase_deg),
            }
        }
        if let Some(trailing) = self.trailing {
            let slot = row.take_right(widths.trailing);
            let (cx, cy) = (slot.x + slot.w * 0.5, slot.center_y());
            match trailing {
                ButtonTrailing::Chevron => scene.icon(IconId::ChevDown, slot.centered(CHEVRON, CHEVRON), fg, ICON_STROKE),
                ButtonTrailing::Icon { id, color } => {
                    scene.icon(id, slot.centered(size.icon(), size.icon()), color.unwrap_or(fg), ICON_STROKE);
                }
                ButtonTrailing::Keycap(key) => keycap(scene, pal, slot.centered(slot.w, KEYCAP_H), key, self.keycap_style()),
                ButtonTrailing::Spinner { phase_deg, radius } => scene.spinner(cx, cy, radius, fg, phase_deg),
                ButtonTrailing::Hint(hint) => {
                    scene.label(slot, hint, fg.faded(0.72), tm.size, tm.mono, FontWeight::Regular, TextAlign::Left);
                }
            }
        }
        if widths.text > 0.0 {
            let reserve = if widths.detail > 0.0 { widths.detail + gap } else { 0.0 };
            let slot = row.take_left(widths.text.min(row.rest().w - reserve));
            let ink = if self.style.disabled { fg } else { self.ink.unwrap_or(fg) };
            scene.label(slot, self.text, ink, tm.size, tm.mono, self.text_weight(), TextAlign::Left);
        }
        if let Some((detail, color)) = self.detail {
            let slot = row.take_left(widths.detail);
            scene.label(slot, detail, if self.style.disabled { fg } else { color }, tm.size, tm.mono,
                FontWeight::Regular, TextAlign::Left);
        }
        face
    }
}

/// Width of a keycap for `key`: the monospaced label with 5px on each side, at least square.
pub fn keycap_width(measurer: &dyn TextMeasurer, key: &str) -> f32 {
    let tm = TypeRole::mono_meta();
    (measurer.measure_width(key, tm.size, true, FontWeight::Regular) + 10.0).max(KEYCAP_H)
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
    r.centered(size.icon(), size.icon())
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
    activate(scene, pal, face, style, hit.tip(tooltip, None));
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

pub const SPLIT_BUTTON_TAIL_W: f32 = 24.0;

pub fn split_button_tail_width(coarse: bool) -> f32 {
    crate::tokens::pointer_size(SPLIT_BUTTON_TAIL_W, coarse)
}

pub fn split_button(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    rect: Rect,
    split_w: f32,
    style: ButtonStyle,
    main: ButtonHit<'_>,
    split: ButtonHit<'_>,
    split_enabled: bool,
) -> (Rect, Color) {
    let r = button_height(rect, style.size);
    let tail_style = style.disabled(!split_enabled);
    let main_rect = Rect::new(r.x, r.y, (r.w - split_w).max(0.0), r.h);
    let end = Rect::new(main_rect.right(), r.y, split_w, r.h);
    let mixed = style.disabled != tail_style.disabled;
    if mixed { scene.push_clip(end); }
    let fg = button_fill(scene, pal, r, tail_style);
    if mixed { scene.pop_clip(); }
    let main_ink = if mixed {
        scene.push_clip(main_rect);
        if style.disabled && !matches!(style.kind, ButtonKind::Primary | ButtonKind::Reversed) { scene.fill_rect(r, pal.well, style.size.radius()); }
        let ink = button_fill(scene, pal, r, style.focused(false));
        scene.pop_clip();
        ink
    } else { fg };
    activate(scene, pal, main_rect, style, main);
    let split = if split.tooltip.is_some() { split } else { split.tip("More approval options", None) };
    activate(scene, pal, end, tail_style, split);
    scene.fill_rect(Rect::new(end.x, end.y, 1.0, end.h), fg.faded(0.32), 0.0);
    scene.icon(IconId::ChevDown, icon_rect(end, ButtonSize::Compact), fg, ICON_STROKE);
    (main_rect, main_ink)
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
        let pal = Palette2026::light();
        let rect = Rect::new(8.0, 8.0, 96.0, 28.0);
        let mut scene = SceneBuilder::new(120.0, 90.0, 1.0);
        let (main, ink) = split_button(&mut scene, &pal, rect, 24.0, ButtonKind::Primary.style().disabled(true),
            ButtonHit::new("main", ""), ButtonHit::new("tail", ""), true);
        assert_eq!(ink, pal.fg3);
        let frame = scene.finish();
        let accent = frame.commands.iter().position(|cmd| matches!(cmd,
            DrawCommand::FillRect { color, .. } if *color == pal.accent_bg.to_css())).unwrap();
        assert!(matches!(frame.commands[accent - 1], DrawCommand::PushClip { rect } if rect.x == main.right() && rect.w == 24.0));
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

    fn spec_frame(spec: ButtonSpec<'_>, rect: Rect, mode: ThemeMode) -> vf_gpui::scene::SceneFrame {
        let pal = Palette2026::for_mode(mode);
        let mut scene = SceneBuilder::new(400.0, 120.0, 2.0);
        spec.render(&mut scene, &pal, &vf_gpui::text::CachedTextMeasurer::new(), rect, None);
        scene.finish()
    }

    /// Left and right edges and the vertical center of each painted part after the face.
    fn parts(frame: &vf_gpui::scene::SceneFrame, measure: &dyn TextMeasurer) -> Vec<(f32, f32, f32)> {
        frame.commands.iter().filter_map(|cmd| match cmd {
            DrawCommand::Text { x, y, text, size, mono, weight, line_height, align, .. } => {
                let weight = if *weight == FontWeight::Medium as u16 { FontWeight::Medium } else { FontWeight::Regular };
                let w = measure.measure_width(text, *size, *mono, weight);
                let left = match align { TextAlign::Left => *x, TextAlign::Center => x - w * 0.5, TextAlign::Right => x - w };
                Some((left, left + w, y + line_height * 0.5))
            }
            DrawCommand::Icon { rect, .. } => Some((rect.x, rect.x + rect.w, rect.y + rect.h * 0.5)),
            DrawCommand::Dot { cx, cy, radius, .. } => Some((cx - radius, cx + radius, *cy)),
            DrawCommand::Spinner { cx, cy, radius, .. } => Some((cx - radius, cx + radius, *cy)),
            DrawCommand::StrokeRect { rect, .. } if rect.h < 20.0 => Some((rect.x, rect.x + rect.w, rect.y + rect.h * 0.5)),
            DrawCommand::FillRect { rect, .. } if rect.h < 10.0 => Some((rect.x, rect.x + rect.w, rect.y + rect.h * 0.5)),
            _ => None,
        }).collect()
    }

    #[test]
    fn button_spec_width_and_render_share_one_layout() {
        let measure = vf_gpui::text::CachedTextMeasurer::new();
        let primary = ButtonKind::Primary.style();
        let ghost = ButtonKind::Ghost.style();
        let cases = [
            ButtonSpec::new(primary, "Send").trailing(ButtonTrailing::Keycap("↵")),
            ButtonSpec::new(ButtonKind::Reversed.style(), "Stop").leading(ButtonLeading::StopSquare).trailing(ButtonTrailing::Keycap("esc")),
            ButtonSpec::new(ghost, "Warm").leading(ButtonLeading::HollowDot(Color::rgb(90, 90, 90))),
            ButtonSpec::new(ghost.compact(), "Hand off now").meta(),
            ButtonSpec::new(ButtonKind::Secondary.style(), "Reload").leading(ButtonLeading::Spinner { phase_deg: 30.0, radius: 5.5 }),
            ButtonSpec::new(ghost, "Qwen").detail("High", Color::rgb(120, 120, 120)).trailing(ButtonTrailing::Chevron),
            ButtonSpec::new(ButtonKind::Secondary.style(), "Apply").trailing(ButtonTrailing::Hint("3s")),
        ];
        for mode in [ThemeMode::Light, ThemeMode::Dark] {
            for spec in cases {
                let width = spec.width(&measure);
                // At its natural width and inside a wider face, the content keeps equal margins.
                for extra in [0.0, 40.0] {
                    let face = Rect::new(10.0, 10.0, width + extra, 44.0);
                    let frame = spec_frame(spec, face, mode);
                    let parts = parts(&frame, &measure);
                    let r = button_height(face, spec.style.size);
                    let left = parts.iter().map(|p| p.0).fold(f32::MAX, f32::min);
                    let right = parts.iter().map(|p| p.1).fold(f32::MIN, f32::max);
                    assert!(((left - r.x) - (r.x + r.w - right)).abs() <= 0.5, "{} margins {left} {right} in {r:?}", spec.text);
                    if extra == 0.0 {
                        assert!((left - r.x - spec.style.size.pad()).abs() <= 0.5, "{} left pad", spec.text);
                    }
                    for part in &parts {
                        assert!((part.2 - r.center_y()).abs() <= 0.25, "{} part off center {part:?}", spec.text);
                    }
                }
            }
        }
        // Spread keeps the label at the left pad and the trailing part at the right pad.
        let spec = ButtonSpec::new(ghost, "Model").trailing(ButtonTrailing::Chevron).spread();
        let face = Rect::new(0.0, 0.0, 160.0, 28.0);
        let parts = parts(&spec_frame(spec, face, ThemeMode::Light), &measure);
        assert!(parts.iter().any(|p| (p.0 - 11.0).abs() < 0.01));
        assert!(parts.iter().any(|p| (p.1 - 149.0).abs() < 0.01));
    }

    #[test]
    fn button_spec_keycaps_are_even_and_follow_the_button_kind() {
        let pal = Palette2026::light();
        for (kind, disabled, ink) in [
            (ButtonKind::Primary, false, Color::rgb(255, 255, 255).faded(0.85)),
            (ButtonKind::Primary, true, pal.fg3.faded(0.85)),
            (ButtonKind::Reversed, false, pal.bg1),
            (ButtonKind::Ghost, false, pal.fg3),
        ] {
            let spec = ButtonSpec::new(kind.style().disabled(disabled), "Send").trailing(ButtonTrailing::Keycap("⌘↵"));
            let frame = spec_frame(spec, Rect::new(4.0, 4.0, 120.0, 28.0), ThemeMode::Light);
            let cap = frame.commands.iter().find_map(|cmd| match cmd {
                DrawCommand::StrokeRect { rect, .. } => Some(*rect),
                _ => None,
            }).expect("keycap outline");
            let outer = cap.inset(-0.25, -0.25);
            assert_eq!(outer.h, KEYCAP_H);
            assert_eq!(outer.y, 9.0);
            assert!(frame.commands.iter().any(|cmd| matches!(cmd,
                DrawCommand::Text { text, color, align: TextAlign::Center, .. } if text == "⌘↵" && *color == ink.to_css())));
        }
    }

    #[test]
    fn button_spec_label_ink_follows_link_disabled_and_selected_states() {
        for mode in [ThemeMode::Light, ThemeMode::Dark] {
            let pal = Palette2026::for_mode(mode);
            let link = ButtonKind::Ghost.style().compact().link_ink();
            for (style, ink) in [
                (link, pal.link),
                (link.disabled(true), pal.fg3),
                (ButtonStyle { selected: true, ..link }, pal.fg1),
            ] {
                let frame = spec_frame(ButtonSpec::new(style, "Hand off now").meta(), Rect::new(0.0, 0.0, 96.0, 22.0), mode);
                assert!(frame.commands.iter().any(|cmd| matches!(cmd,
                    DrawCommand::Text { text, color, .. } if text == "Hand off now" && *color == ink.to_css())));
            }
        }
    }

    #[test]
    fn solid_buttons_paint_their_own_hover_and_press_washes() {
        for mode in [ThemeMode::Light, ThemeMode::Dark] {
            let pal = Palette2026::for_mode(mode);
            let rect = Rect::new(8.0, 8.0, 96.0, 28.0);
            for (kind, hover, press) in [
                (ButtonKind::Primary, pal.accent_bg_hover, pal.accent_bg_press),
                (ButtonKind::Reversed, Color::rgba(255, 255, 255, 26), Color::rgba(0, 0, 0, 26)),
            ] {
                for (motion, wash) in [(ControlMotion { hover: 1.0, press: 0.0 }, hover), (ControlMotion { hover: 1.0, press: 1.0 }, press)] {
                    let mut scene = SceneBuilder::new(120.0, 60.0, 2.0);
                    scene.set_interaction([("send".to_owned(), motion)].into());
                    button_face(&mut scene, &pal, rect, kind.style(), Some(ButtonHit::new("send", "")));
                    let fills: Vec<_> = scene.finish().commands.iter().filter_map(|cmd| match cmd {
                        DrawCommand::FillRect { color, .. } => Some(color.clone()),
                        _ => None,
                    }).collect();
                    assert_eq!(fills[1..], [wash.to_css()], "{mode:?}");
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
    scene.label(face.pad_x(5.0, 19.0), text, ink, tm.size, tm.mono, label_weight(style.kind), TextAlign::Center);
    scene.icon(IconId::External, Rect::new(face.right() - 17.0, face.y + (face.h - 11.0) * 0.5, 11.0, 11.0),
        ink, ICON_STROKE);
}
