/// Drawn keycaps in the platform form. The host reports whether Control is the primary modifier.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Keycaps {
    control_is_mod: bool,
}

impl Keycaps {
    pub fn new(control_is_mod: bool) -> Self {
        Self { control_is_mod }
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
