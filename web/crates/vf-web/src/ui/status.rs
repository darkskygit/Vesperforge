use vf_gpui::layout::Rect;
use vf_gpui::scene::SceneBuilder;

use crate::tokens::Palette2026;

#[derive(Clone, Copy)]
pub(crate) enum StatusDot {
    Busy(f32),
    Attention,
    Failed,
    Inactive,
    Skipped,
    Ready,
    Active,
    Unread,
}

pub(crate) const STATUS_DOT_W: f32 = 6.0;

pub(crate) fn host_menu_dot(scene: &mut SceneBuilder, pal: &Palette2026, menu_rect: Rect, issue: &str) {
    let cx = menu_rect.x + menu_rect.w * 0.5 + 6.0;
    let cy = menu_rect.y + menu_rect.h * 0.5 - 8.0;
    let radius = STATUS_DOT_W * 0.5;
    let rim = radius + 1.0;
    scene.fill_rect(Rect::new(cx - rim, cy - rim, 2.0 * rim, 2.0 * rim), pal.bg1, rim);
    let color = if issue == "err" { pal.red } else { pal.amber_dot };
    scene.fill_rect(Rect::new(cx - radius, cy - radius, STATUS_DOT_W, STATUS_DOT_W), color, radius);
}

pub(crate) fn status_dot(scene: &mut SceneBuilder, pal: &Palette2026, x: f32, cy: f32, status: StatusDot) {
    let radius = STATUS_DOT_W * 0.5;
    let rect = Rect::new(x, cy - radius, STATUS_DOT_W, STATUS_DOT_W);
    let color = match status {
        StatusDot::Busy(phase) => {
            scene.spinner(x + radius, cy, 4.0, pal.activity, phase);
            return;
        }
        StatusDot::Inactive => {
            scene.stroke_rect(rect, pal.fg3, crate::tokens::DOT_STROKE, radius, false);
            return;
        }
        StatusDot::Skipped => {
            for dash in 0..6 {
                scene.arc(x + radius, cy, 4.5, dash as f32 * 60.0 - 13.0, 26.0, pal.fg3, vf_gpui::scene::ICON_STROKE);
            }
            return;
        }
        StatusDot::Attention => pal.amber_dot,
        StatusDot::Failed => {
            scene.line(x, cy - radius, x + STATUS_DOT_W, cy + radius, pal.red, 1.5);
            scene.line(x, cy + radius, x + STATUS_DOT_W, cy - radius, pal.red, 1.5);
            return;
        }
        StatusDot::Ready => pal.green,
        StatusDot::Active => pal.activity,
        StatusDot::Unread => pal.fg1,
    };
    scene.fill_rect(rect, color, radius);
}
