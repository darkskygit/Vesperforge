/// Drawn keycaps in the platform form. The host reports whether Control is the primary modifier.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Keycaps {
    control_is_mod: bool,
    pub(crate) hide_shortcuts: bool,
}

impl Keycaps {
    pub fn new(control_is_mod: bool) -> Self {
        Self { control_is_mod, hide_shortcuts: false }
    }

    pub(crate) fn with_hover(mut self, can_hover: bool) -> Self {
        self.hide_shortcuts = !can_hover;
        self
    }

    /// Formats a chord written with the names `Mod`, `Shift`, `Alt`, `Ctrl` and `Enter`, such as
    /// `Mod+Shift+Enter`. macOS gets `⌘⇧↵` and other platforms get `Ctrl+Shift+↵`.
    pub fn chord(self, chord: &str) -> String {
        let keys = chord.split('+').map(|key| match (key, self.control_is_mod) {
            ("Enter", _) => "↵",
            ("Mod", false) => "⌘",
            ("Shift", false) => "⇧",
            ("Alt", false) => "⌥",
            ("Ctrl", false) => "⌃",
            ("Mod", true) => "Ctrl",
            (key, _) => key,
        });
        if self.control_is_mod {
            keys.collect::<Vec<_>>().join("+")
        } else {
            keys.collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keycaps_use_the_platform_form() {
        let mac = Keycaps::new(false);
        let ctrl = Keycaps::new(true);
        let cases = [
            ("Mod+Enter", "⌘↵", "Ctrl+↵"),
            ("Mod+Shift+Enter", "⌘⇧↵", "Ctrl+Shift+↵"),
            ("Mod+K", "⌘K", "Ctrl+K"),
            ("Mod+N", "⌘N", "Ctrl+N"),
            ("Mod+Z", "⌘Z", "Ctrl+Z"),
            ("Alt+Enter", "⌥↵", "Alt+↵"),
            ("Enter", "↵", "↵"),
        ];
        for (chord, want_mac, want_ctrl) in cases {
            assert_eq!(mac.chord(chord), want_mac, "{chord} on macOS");
            assert_eq!(ctrl.chord(chord), want_ctrl, "{chord} elsewhere");
        }
        assert_eq!(Keycaps::default(), mac, "a host that reports nothing gets the macOS form");
    }
}

use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder, TextAlign};
use vf_gpui::theme::Color;

use crate::tokens::{HAIRLINE, Palette2026, R_CHIP, TypeRole};

#[derive(Clone, Copy)]
pub(crate) enum KeycapStyle {
    Default,
    OnAccent { enabled: bool },
    Reversed,
    Tooltip,
    Action,
}

pub(crate) fn keycap(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, text: &str, style: KeycapStyle) {
    let (ink, line) = match style {
        KeycapStyle::Default => (pal.fg3, pal.line),
        KeycapStyle::OnAccent { enabled } => {
            let ink = if enabled { Color::rgb(255, 255, 255) } else { pal.fg3 };
            (ink.faded(0.85), ink.faded(0.32))
        }
        KeycapStyle::Reversed => (pal.bg1, pal.bg1.faded(0.32)),
        KeycapStyle::Tooltip => (pal.fg2, pal.line),
        KeycapStyle::Action => (pal.fg1, pal.line2),
    };
    let action = matches!(style, KeycapStyle::Action);
    let radius = if action { R_CHIP } else { R_CHIP - 2.0 };
    if matches!(style, KeycapStyle::Tooltip) {
        scene.fill_rect(rect, pal.well, radius);
    }
    scene.stroke_rect(rect, line, HAIRLINE, radius, false);
    let tm = if action { TypeRole::Meta.metrics() } else { TypeRole::mono_meta() };
    scene.label(rect, text, ink, tm.size, !action, FontWeight::Regular, TextAlign::Center);
}
