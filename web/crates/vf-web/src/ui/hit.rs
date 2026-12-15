use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{HitHoverStyle, SceneBuilder};

pub(crate) fn hit_id(hit: &super::ButtonHit<'_>) -> String {
    match hit.id {
        Some(id) => id.to_owned(),
        None if hit.payload.is_empty() => hit.action.to_owned(),
        None => format!("{}:{}", hit.action, hit.payload),
    }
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
