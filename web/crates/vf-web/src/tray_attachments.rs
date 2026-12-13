use vf_gpui::layout::Rect;
use vf_gpui::scene::SceneBuilder;
use vf_gpui::text::TextMeasurer;

use crate::app::VfWebApp;
use crate::tokens::Palette2026;

/// Measures the desired height of the Command Deck attachments tray slot.
pub fn measure_height(_app: &VfWebApp) -> f32 {
    0.0
}

/// Renders the Command Deck attachments tray slot inside `slot_rect`.
pub fn render(
    _app: &VfWebApp,
    _scene: &mut SceneBuilder,
    _pal: &Palette2026,
    _measurer: &dyn TextMeasurer,
    _slot_rect: Rect,
    _now_ms: u64,
) {
}
