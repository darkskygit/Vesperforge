use vf_gpui::layout::Rect;
use vf_gpui::scene::SceneBuilder;

use crate::tokens::Palette2026;

#[derive(Clone, Copy)]
pub(crate) enum StatusDot {
    Busy(f32),
    Attention,
    Failed,
    Inactive,
    Ready,
    Active,
    Unread,
}

pub(crate) const STATUS_DOT_W: f32 = 6.0;

pub(crate) fn status_dot(scene: &mut SceneBuilder, pal: &Palette2026, x: f32, cy: f32, status: StatusDot) {
    let radius = STATUS_DOT_W * 0.5;
    let rect = Rect::new(x, cy - radius, STATUS_DOT_W, STATUS_DOT_W);
    let color = match status {
        StatusDot::Busy(phase) => {
            scene.spinner(x + radius, cy, 4.0, pal.activity, phase);
            return;
        }
        StatusDot::Inactive => {
            scene.stroke_rect(rect.inset(0.5, 0.5), pal.fg3, 1.0, radius - 0.5, false);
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
