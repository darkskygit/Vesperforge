use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::layout::Rect;

/// Cursor CSS style hint emitted per frame.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CursorKind {
    #[default]
    Default,
    Pointer,
    Text,
    ColResize,
    RowResize,
}

/// Interactive hit-test region registered during frame layout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HitRegion {
    pub id: String,
    pub rect: Rect,
    pub cursor: CursorKind,
    pub action: String,
    #[serde(default)]
    pub payload: String,
}

/// Returns the topmost hit region covering `(x, y)` in draw order.
pub fn hit_test(regions: &[HitRegion], x: f32, y: f32) -> Option<&HitRegion> {
    regions.iter().rev().find(|r| r.rect.contains(x, y))
}

/// Eased interactive state for one hit region.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ControlMotion {
    pub hover: f32,
    pub press: f32,
}

#[derive(Copy, Clone, Debug, Default, PartialEq)]
struct MotionTrack {
    hover: f32,
    press: f32,
}

/// Standard pointer hover and press transition durations (milliseconds).
pub const M_PRESS: u64 = 80;
pub const M_HOVER: u64 = 120;

/// Tracks pointer hover, press and smooth transition progress per hit id.
/// Zero work runs once every active track reaches its target.
#[derive(Clone, Debug, Default)]
pub struct InteractionState {
    hovered_id: Option<String>,
    pressed_id: Option<String>,
    tracks: BTreeMap<String, MotionTrack>,
    last_tick_ms: Option<u64>,
    reduced_motion: bool,
}

impl InteractionState {
    const HOVER_MS: f32 = M_HOVER as f32;
    const PRESS_MS: f32 = M_PRESS as f32;

    pub fn set_reduced_motion(&mut self, reduced: bool) {
        self.reduced_motion = reduced;
        if reduced {
            self.snap_all();
        }
    }

    pub fn hovered_id(&self) -> Option<&str> {
        self.hovered_id.as_deref()
    }

    pub fn pressed_id(&self) -> Option<&str> {
        self.pressed_id.as_deref()
    }

    /// Updates hovered target and seeds a transition track if changed. Returns `true` if state changed.
    pub fn set_hovered(&mut self, id: Option<String>, now_ms: u64) -> bool {
        if self.hovered_id == id {
            return false;
        }
        self.tick(now_ms);
        self.hovered_id = id.clone();
        if let Some(id) = id {
            let entry = self.tracks.entry(id).or_default();
            if self.reduced_motion {
                entry.hover = 1.0;
            }
        }
        if self.reduced_motion {
            self.snap_all();
        }
        true
    }

    /// Updates pressed target and seeds a transition track if changed. Returns `true` if state changed.
    pub fn set_pressed(&mut self, id: Option<String>, now_ms: u64) -> bool {
        if self.pressed_id == id {
            return false;
        }
        self.tick(now_ms);
        self.pressed_id = id.clone();
        if let Some(id) = id {
            let entry = self.tracks.entry(id).or_default();
            if self.reduced_motion {
                entry.press = 1.0;
            }
        }
        if self.reduced_motion {
            self.snap_all();
        }
        true
    }

    /// Clears hover and press when the pointer leaves the viewport.
    pub fn clear_pointer(&mut self, now_ms: u64) -> bool {
        let changed = self.hovered_id.is_some() || self.pressed_id.is_some();
        if !changed {
            return false;
        }
        self.tick(now_ms);
        self.hovered_id = None;
        self.pressed_id = None;
        if self.reduced_motion {
            self.snap_all();
        }
        true
    }

    fn snap_all(&mut self) {
        let hovered = self.hovered_id.clone();
        let pressed = self.pressed_id.clone();
        self.tracks.retain(|id, track| {
            track.hover = if hovered.as_deref() == Some(id.as_str()) {
                1.0
            } else {
                0.0
            };
            track.press = if pressed.as_deref() == Some(id.as_str()) {
                1.0
            } else {
                0.0
            };
            track.hover > 0.0 || track.press > 0.0
        });
    }

    /// Advances all active hover/press tracks to `now_ms`.
    pub fn tick(&mut self, now_ms: u64) {
        let dt_ms = self
            .last_tick_ms
            .map_or(16.0, |prev| now_ms.saturating_sub(prev).min(100) as f32);
        self.last_tick_ms = Some(now_ms);
        if self.reduced_motion {
            self.snap_all();
            return;
        }
        let dh = (dt_ms / Self::HOVER_MS).max(0.0);
        let dp = (dt_ms / Self::PRESS_MS).max(0.0);
        let hovered = self.hovered_id.as_deref();
        let pressed = self.pressed_id.as_deref();
        self.tracks.retain(|id, track| {
            let target_h = if hovered == Some(id.as_str()) { 1.0 } else { 0.0 };
            let target_p = if pressed == Some(id.as_str()) { 1.0 } else { 0.0 };
            track.hover = approach(track.hover, target_h, dh);
            track.press = approach(track.press, target_p, dp);
            track.hover > 0.001 || track.press > 0.001 || target_h > 0.0 || target_p > 0.0
        });
    }

    /// Returns `true` while any track is still moving toward its target.
    pub fn is_animating(&self) -> bool {
        if self.reduced_motion {
            return false;
        }
        let hovered = self.hovered_id.as_deref();
        let pressed = self.pressed_id.as_deref();
        self.tracks.iter().any(|(id, track)| {
            let target_h = if hovered == Some(id.as_str()) { 1.0 } else { 0.0 };
            let target_p = if pressed == Some(id.as_str()) { 1.0 } else { 0.0 };
            (track.hover - target_h).abs() > 0.001 || (track.press - target_p).abs() > 0.001
        })
    }

    /// Produces a compact map of currently non-zero eased control motions for `SceneBuilder`.
    pub fn snapshot(&self) -> BTreeMap<String, ControlMotion> {
        let mut out = BTreeMap::new();
        for (id, track) in &self.tracks {
            if track.hover > 0.001 || track.press > 0.001 {
                out.insert(
                    id.clone(),
                    ControlMotion {
                        hover: ease_out_cubic(track.hover),
                        press: ease_out_cubic(track.press),
                    },
                );
            }
        }
        out
    }
}

fn approach(current: f32, target: f32, delta: f32) -> f32 {
    if current < target {
        (current + delta).min(target)
    } else {
        (current - delta).max(target)
    }
}

fn ease_out_cubic(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    1.0 - (1.0 - t) * (1.0 - t) * (1.0 - t)
}

/// Normalized keyboard chord (`Mod` is Cmd on macOS and Ctrl elsewhere).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct KeyChord {
    #[serde(default)]
    pub mod_primary: bool,
    #[serde(default)]
    pub ctrl: bool,
    #[serde(default)]
    pub alt: bool,
    #[serde(default)]
    pub shift: bool,
    pub key: String,
}

impl KeyChord {
    pub fn new(key: impl Into<String>) -> Self {
        Self {
            mod_primary: false,
            ctrl: false,
            alt: false,
            shift: false,
            key: key.into(),
        }
    }

    pub fn canonical_label(&self) -> String {
        let mut parts = Vec::new();
        if self.mod_primary {
            parts.push("Mod".to_owned());
        }
        if self.ctrl {
            parts.push("Ctrl".to_owned());
        }
        if self.alt {
            parts.push("Alt".to_owned());
        }
        if self.shift {
            parts.push("Shift".to_owned());
        }
        parts.push(self.key.clone());
        parts.join("+")
    }
}

/// Ring 0 reserved host actions that plugins can never intercept or rebind.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ReservedAction {
    InterruptOrClose,
    ToggleSafeMode,
    ApprovalAllowOnce,
    ToggleRawCard,
}

/// Built-in host shortcuts that are non-reserved but routed by the shell.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HostAction {
    CommandPalette,
    SessionSwitcher,
    BranchMenu,
    FocusTree,
    ToggleSidebarLeft,
    ToggleSidebarRight,
    TogglePanelBottom,
    PrevUserTurn,
    NextUserTurn,
    JumpToLatest,
    UndoHeadMove,
    NewSession,
    NewTeam,
    KeyboardShortcuts,
}

/// Routing result for a key press.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeyRouteResult {
    Reserved(ReservedAction),
    Host(HostAction),
    Plugin(String),
    Unhandled,
}

/// Context flags that determine conditional reserved-key behavior.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct KeyContext {
    pub in_text_input: bool,
    pub approval_dialog_open: bool,
    pub focused_tool_card: bool,
}

/// Diagnostic emitted when a plugin binding collides with a reserved key.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeybindingConflict {
    pub code: String,
    pub chord: String,
    pub plugin_id: String,
    pub reserved_source: String,
}

/// Routes keyboard chords with Ring 0 reserved-key priority before host and plugin maps.
#[derive(Clone, Debug, Default)]
pub struct KeyRouter {
    plugin_bindings: BTreeMap<KeyChord, (String, String)>,
    control_is_mod: bool,
    pub conflicts: Vec<KeybindingConflict>,
}

impl KeyRouter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_control_is_mod(&mut self, enabled: bool) {
        self.control_is_mod = enabled;
    }

    fn plugin_chord(&self, mut chord: KeyChord) -> KeyChord {
        if self.control_is_mod && chord.ctrl {
            chord.mod_primary = true;
            chord.ctrl = false;
        }
        chord
    }

    /// Registers a plugin shortcut unless it collides with a Ring 0 reserved chord.
    pub fn register_plugin_binding(
        &mut self,
        plugin_id: impl Into<String>,
        chord: KeyChord,
        command_id: impl Into<String>,
    ) -> bool {
        let plugin_id = plugin_id.into();
        let normalized = self.plugin_chord(normalize_chord(chord));
        if let Some(source) = reserved_source_name(&normalized) {
            self.conflicts.push(KeybindingConflict {
                code: "keybinding_conflict".to_owned(),
                chord: normalized.canonical_label(),
                plugin_id,
                reserved_source: source.to_owned(),
            });
            return false;
        }
        if let Some((winner, _)) = self.plugin_bindings.get(&normalized) {
            self.conflicts.push(KeybindingConflict {
                code: "keybinding_conflict".to_owned(),
                chord: normalized.canonical_label(),
                plugin_id,
                reserved_source: winner.clone(),
            });
            false
        } else {
            self.plugin_bindings
                .insert(normalized, (plugin_id, command_id.into()));
            true
        }
    }

    /// Clears all plugin-registered bindings (for example on reload or Safe Mode).
    pub fn clear_plugins(&mut self) {
        self.plugin_bindings.clear();
        self.conflicts.clear();
    }

    /// Resolves `chord` under `ctx` checking Ring 0 reserved keys first.
    pub fn route(&self, chord: &KeyChord, ctx: KeyContext, safe_mode: bool) -> KeyRouteResult {
        let norm = normalize_chord(chord.clone());
        if !norm.mod_primary && !norm.ctrl && !norm.alt && !norm.shift && norm.key == "Escape" {
            return KeyRouteResult::Reserved(ReservedAction::InterruptOrClose);
        }
        if norm.mod_primary && norm.alt && !norm.shift && norm.key == "s" {
            return KeyRouteResult::Reserved(ReservedAction::ToggleSafeMode);
        }
        if ctx.approval_dialog_open
            && norm.mod_primary
            && !norm.alt
            && !norm.shift
            && norm.key == "Enter"
        {
            return KeyRouteResult::Reserved(ReservedAction::ApprovalAllowOnce);
        }
        if ctx.focused_tool_card
            && !ctx.in_text_input
            && !norm.mod_primary
            && !norm.ctrl
            && !norm.alt
            && !norm.shift
            && norm.key == "r"
        {
            return KeyRouteResult::Reserved(ReservedAction::ToggleRawCard);
        }

        if let Some(host) = match_host_action(&norm, ctx) {
            return KeyRouteResult::Host(host);
        }

        if !ctx.approval_dialog_open
            && !safe_mode
            && let Some((_, cmd)) = self.plugin_bindings.get(&self.plugin_chord(norm))
        {
            return KeyRouteResult::Plugin(cmd.clone());
        }

        KeyRouteResult::Unhandled
    }
}

fn normalize_chord(mut chord: KeyChord) -> KeyChord {
    chord.key = match chord.key.as_str() {
        "Esc" | "esc" | "escape" => "Escape".to_owned(),
        "ArrowUp" | "Up" => "ArrowUp".to_owned(),
        "ArrowDown" | "Down" => "ArrowDown".to_owned(),
        other if other.len() == 1 => other.to_ascii_lowercase(),
        other => other.to_owned(),
    };
    chord
}

fn reserved_source_name(chord: &KeyChord) -> Option<&'static str> {
    if !chord.mod_primary && !chord.ctrl && !chord.alt && !chord.shift && chord.key == "Escape" {
        return Some("host.reserved:escape");
    }
    if chord.mod_primary && chord.alt && !chord.shift && chord.key == "s" {
        return Some("host.reserved:safe_mode");
    }
    if chord.mod_primary && !chord.alt && !chord.shift && chord.key == "Enter" {
        return Some("host.reserved:approval_confirm");
    }
    if !chord.mod_primary && !chord.ctrl && !chord.alt && !chord.shift && chord.key == "r" {
        return Some("host.reserved:tool_raw_toggle");
    }
    if chord.mod_primary && chord.alt && !chord.shift && chord.key == "0" {
        return Some("host.reserved:reset_stage_layout");
    }
    None
}

fn match_host_action(norm: &KeyChord, ctx: KeyContext) -> Option<HostAction> {
    if norm.mod_primary && !norm.alt && !norm.shift && norm.key == "k" {
        return Some(HostAction::CommandPalette);
    }
    if norm.mod_primary && !norm.alt && !norm.shift && norm.key == "p" {
        return Some(HostAction::SessionSwitcher);
    }
    if norm.mod_primary && !norm.alt && !norm.shift && norm.key == "n" {
        return Some(HostAction::NewSession);
    }
    if norm.mod_primary && !norm.alt && norm.shift && norm.key == "n" {
        return Some(HostAction::NewTeam);
    }
    if norm.mod_primary && !norm.alt && !norm.shift && norm.key == "/" {
        return Some(HostAction::KeyboardShortcuts);
    }
    if norm.mod_primary && !norm.alt && norm.shift && norm.key == "b" {
        return Some(HostAction::BranchMenu);
    }
    if norm.mod_primary && !norm.alt && norm.shift && norm.key == "t" {
        return Some(HostAction::FocusTree);
    }
    if norm.mod_primary && !norm.alt && !norm.shift && norm.key == "b" {
        return Some(HostAction::ToggleSidebarLeft);
    }
    if norm.mod_primary && norm.alt && !norm.shift && norm.key == "b" {
        return Some(HostAction::ToggleSidebarRight);
    }
    if norm.ctrl && !norm.alt && !norm.shift && norm.key == "`" {
        return Some(HostAction::TogglePanelBottom);
    }
    if norm.mod_primary && !norm.alt && !norm.shift && norm.key == "ArrowUp" {
        return Some(HostAction::PrevUserTurn);
    }
    if norm.mod_primary && !norm.alt && !norm.shift && norm.key == "ArrowDown" {
        return Some(HostAction::NextUserTurn);
    }
    if !norm.mod_primary
        && !norm.ctrl
        && !norm.alt
        && !norm.shift
        && norm.key == "End"
        && !ctx.in_text_input
    {
        return Some(HostAction::JumpToLatest);
    }
    if norm.mod_primary && !norm.alt && !norm.shift && norm.key == "z" && !ctx.in_text_input {
        return Some(HostAction::UndoHeadMove);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserved_keys_block_plugin_overrides_and_record_conflict() {
        let mut router = KeyRouter::new();
        let safe_chord = KeyChord {
            mod_primary: true,
            alt: true,
            key: "S".to_owned(),
            ..KeyChord::new("S")
        };
        assert!(!router.register_plugin_binding("bad.plugin", safe_chord.clone(), "hijack"));
        assert_eq!(router.conflicts.len(), 1);
        assert_eq!(
            router.conflicts.first().map(|c| c.code.as_str()),
            Some("keybinding_conflict")
        );
        assert_eq!(
            router.route(&safe_chord, KeyContext::default(), false),
            KeyRouteResult::Reserved(ReservedAction::ToggleSafeMode)
        );

        let custom = KeyChord {
            mod_primary: true,
            shift: true,
            key: "y".to_owned(),
            ..KeyChord::new("y")
        };
        assert!(router.register_plugin_binding("good.plugin", custom.clone(), "open_panel"));
        assert_eq!(
            router.route(&custom, KeyContext::default(), false),
            KeyRouteResult::Plugin("open_panel".to_owned())
        );
        assert_eq!(
            router.route(&custom, KeyContext::default(), true),
            KeyRouteResult::Unhandled
        );
    }

    #[test]
    fn stage_layout_reset_chord_is_reserved_against_plugins() {
        let mut router = KeyRouter::new();
        let reset = KeyChord {
            mod_primary: true,
            alt: true,
            ..KeyChord::new("0")
        };
        assert!(!router.register_plugin_binding("bad.plugin", reset.clone(), "hijack"));
        assert_eq!(
            router.conflicts.first().map(|c| c.reserved_source.as_str()),
            Some("host.reserved:reset_stage_layout")
        );
        assert_ne!(
            router.route(&reset, KeyContext::default(), false),
            KeyRouteResult::Plugin("hijack".to_owned())
        );
    }

    #[test]
    fn raw_toggle_is_reserved_only_when_card_focused_outside_text_input() {
        let router = KeyRouter::new();
        let r_key = KeyChord::new("r");
        assert_eq!(
            router.route(
                &r_key,
                KeyContext {
                    focused_tool_card: true,
                    in_text_input: false,
                    approval_dialog_open: false,
                },
                false,
            ),
            KeyRouteResult::Reserved(ReservedAction::ToggleRawCard)
        );
        assert_eq!(
            router.route(
                &r_key,
                KeyContext {
                    focused_tool_card: true,
                    in_text_input: true,
                    approval_dialog_open: false,
                },
                false,
            ),
            KeyRouteResult::Unhandled
        );
    }

    #[test]
    fn ctrl_backtick_works_on_both_macos_and_linux_mod_primary() {
        let router = KeyRouter::new();
        for mod_primary in [false, true] {
            let chord = KeyChord {
                mod_primary,
                ctrl: true,
                alt: false,
                shift: false,
                key: "`".to_owned(),
            };
            assert_eq!(
                router.route(&chord, KeyContext::default(), false),
                KeyRouteResult::Host(HostAction::TogglePanelBottom)
            );
        }
    }
}
