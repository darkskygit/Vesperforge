use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HitHoverStyle, SceneBuilder, SurfaceTier};
use vf_gpui::text::{TextMeasurer, TypeMetrics};
use vf_gpui::theme::{ThemeMode, ThemeTokenStore};

use super::text::{CONTROL_ICON_SIZE, ControlLabel, icon_on_line, label};

/// Button styles of section 3.3 used by host chrome.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ButtonKind {
    Primary,
    Secondary,
    Ghost,
    /// Ghost button whose label sits on an `accent` fill.
    GhostOnAccent,
}

/// Registers a clickable region.
pub fn hit(scene: &mut SceneBuilder, rect: Rect, action: &str, payload: impl Into<String>) {
    let payload = payload.into();
    scene.push_hit(HitRegion {
        id: if payload.is_empty() {
            action.to_owned()
        } else {
            format!("{action}:{payload}")
        },
        rect,
        cursor: CursorKind::Pointer,
        action: action.to_owned(),
        payload,
    });
}

/// Registers a clickable region that paints hover and press in `style`.
pub fn hit_styled(
    scene: &mut SceneBuilder,
    rect: Rect,
    action: &str,
    payload: impl Into<String>,
    style: HitHoverStyle,
) {
    let payload = payload.into();
    let id = if payload.is_empty() {
        action.to_owned()
    } else {
        format!("{action}:{payload}")
    };
    scene.set_hit_hover(&id, style);
    hit(scene, rect, action, payload);
}

/// Registers a clickable region together with its hover tooltip metadata.
pub fn hit_with_tooltip(
    scene: &mut SceneBuilder,
    rect: Rect,
    action: &str,
    payload: impl Into<String>,
    label: impl Into<String>,
    keycap: Option<&str>,
) {
    let payload = payload.into();
    let id = if payload.is_empty() {
        action.to_owned()
    } else {
        format!("{action}:{payload}")
    };
    scene.tooltip(id.clone(), label, keycap);
    scene.push_hit(HitRegion {
        id,
        rect,
        cursor: CursorKind::Pointer,
        action: action.to_owned(),
        payload,
    });
}

/// Registers a region that does nothing on click but names why on hover, such as a key that is
/// unavailable now.
pub fn inert_with_tooltip(scene: &mut SceneBuilder, rect: Rect, id: &str, action: &str, label: &str) {
    scene.tooltip(id.to_owned(), label, None);
    scene.push_hit(HitRegion {
        id: id.to_owned(),
        rect,
        cursor: CursorKind::Default,
        action: action.to_owned(),
        payload: String::new(),
    });
}

/// Registers a region that swallows clicks so they do not reach what lies below.
pub fn block_hits(scene: &mut SceneBuilder, rect: Rect, action: &str) {
    scene.push_hit(HitRegion {
        id: action.to_owned(),
        rect,
        cursor: CursorKind::Default,
        action: action.to_owned(),
        payload: String::new(),
    });
}

/// Draws a focus ring 2 px outside `rect` with a 1 px gap.
pub fn focus_ring(scene: &mut SceneBuilder, theme: &ThemeTokenStore, mode: ThemeMode, rect: Rect) {
    let radius = theme.geometry().capsule(rect.h + 6.0);
    scene.stroke_rect(
        Rect::new(rect.x - 3.0, rect.y - 3.0, rect.w + 6.0, rect.h + 6.0),
        theme.color(mode, "accent"),
        2.0,
        radius,
        false,
    );
}

/// Width of a button with `text` at `tm` and horizontal padding of 2.5u. Labels are medium weight.
pub fn button_width(measurer: &dyn TextMeasurer, text: &str, tm: TypeMetrics, u: f32) -> f32 {
    measurer.measure_weighted(text, tm.size, false, FontWeight::Medium) + 5.0 * u
}

/// Draws a host button and returns its rect.
#[allow(clippy::too_many_arguments)]
pub fn button(
    scene: &mut SceneBuilder,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    rect: Rect,
    content: impl Into<ControlLabel>,
    tm: TypeMetrics,
    kind: ButtonKind,
    focused: bool,
    disabled: bool,
) -> Rect {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let (fill, fg) = match kind {
        ButtonKind::Primary => (
            Some(theme.color(mode, "accent-fill")),
            theme.color(mode, "on-accent"),
        ),
        ButtonKind::Secondary => (Some(theme.color(mode, "well")), theme.color(mode, "ink")),
        ButtonKind::Ghost => (None, theme.color(mode, "ink-3")),
        ButtonKind::GhostOnAccent => (None, theme.color(mode, "accent-ink")),
    };
    let alpha = if disabled { 0.5 } else { 1.0 };
    if kind == ButtonKind::Secondary && !disabled {
        scene.surface(rect, geom.capsule(rect.h), SurfaceTier::CardRaised, theme, mode);
    } else if let Some(fill) = fill {
        scene.fill_rect(rect, fill.faded(alpha), geom.capsule(rect.h));
        if kind == ButtonKind::Secondary {
            scene.stroke_rect(
                rect,
                theme.color(mode, "sep").faded(alpha),
                0.5,
                geom.capsule(rect.h),
                false,
            );
        }
    }
    if focused && !disabled {
        focus_ring(scene, theme, mode, rect);
    }
    let ty = rect.y + ((rect.h - tm.line_height) * 0.5).max(0.0);
    match content.into() {
        ControlLabel::Text(text) => label(
            scene,
            rect.x + 2.5 * u,
            ty,
            text,
            fg.faded(alpha),
            tm,
            FontWeight::Medium,
            rect.w - 4.0 * u,
        ),
        ControlLabel::Icon(id) if rect.w.min(rect.h) >= CONTROL_ICON_SIZE => {
            let x = rect.x + (rect.w - CONTROL_ICON_SIZE) * 0.5;
            icon_on_line(scene, id, x, rect.y, rect.h, fg.faded(alpha));
        }
        ControlLabel::Icon(_) => {}
    }
    rect
}

/// Hover style of a `button` of `kind` drawn in `rect`: solid for the primary button, neutral for
/// the others, at the button's own radius.
pub fn button_hover(theme: &ThemeTokenStore, rect: Rect, kind: ButtonKind) -> HitHoverStyle {
    let radius = theme.geometry().capsule(rect.h);
    match kind {
        ButtonKind::Primary => HitHoverStyle::Solid { radius },
        ButtonKind::Secondary | ButtonKind::Ghost | ButtonKind::GhostOnAccent => {
            HitHoverStyle::Neutral { radius }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn button_hover_follows_button_kind_and_radius() {
        let theme = ThemeTokenStore::default();
        let r = Rect::new(0.0, 0.0, 96.0, 32.0);
        let radius = theme.geometry().capsule(r.h);
        assert_eq!(button_hover(&theme, r, ButtonKind::Primary), HitHoverStyle::Solid { radius });
        for kind in [ButtonKind::Secondary, ButtonKind::Ghost, ButtonKind::GhostOnAccent] {
            assert_eq!(button_hover(&theme, r, kind), HitHoverStyle::Neutral { radius });
        }
    }

    #[test]
    fn button_hits_preserve_ids_and_tooltips() {
        let mut scene = SceneBuilder::new(100.0, 90.0, 1.0);
        let rect = Rect::new(8.0, 8.0, 28.0, 28.0);
        let style = button_hover(&ThemeTokenStore::default(), rect, ButtonKind::Primary);
        hit_styled(&mut scene, rect, "create", "", style);
        hit_with_tooltip(&mut scene, rect, "select", "light", "Light", Some("L"));
        let frame = scene.finish();

        let hit_ids: Vec<_> = frame.hit_regions.iter().map(|hit| hit.id.as_str()).collect();
        assert_eq!(hit_ids, ["create", "select:light"]);
        assert_eq!(
            frame
                .tooltips
                .get("select:light")
                .map(|tip| (tip.label.as_str(), tip.keycap.as_deref())),
            Some(("Light", Some("L"))),
        );
    }
}
