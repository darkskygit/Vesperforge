//! Native text input host managing DomAnchor focus, CJK IME contracts, caret blink, and overlays.

use vf_gpui::anchor::DomAnchorKind;
use vf_gpui::input::CursorKind;
use vf_gpui::layout::Rect;
use vf_gpui::scene::{DrawCommand, FontWeight, TextAlign};
use vf_gpui::text::TextMeasurer;
use vf_web::app::{RenderedAppFrame, UiEvent};

use crate::editor::TextEditState;

pub const CARET_BLINK_MS: u64 = 530;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FocusTarget {
    None,
    Composer,
    Ephemeral,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImeHostOp {
    SetImeAllowed(bool),
    ResetIme,
    SetImeCursorArea { x: i32, y: i32, w: i32, h: i32 },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeyMods {
    pub mod_primary: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
}

#[derive(Clone, Debug, Default)]
pub struct KeyOutcome {
    pub consumed: bool,
    pub route_to_app: bool,
    pub try_tree_undo: bool,
    pub ui_events: Vec<UiEvent>,
}

#[derive(Clone, Debug, Default)]
pub struct PointerOutcome {
    pub consumed: bool,
    pub ui_events: Vec<UiEvent>,
    pub open_surface: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct AnchorOverlay {
    pub stage1: Vec<DrawCommand>,
    pub stage4: Vec<DrawCommand>,
}

#[derive(Clone, Copy, Debug)]
struct SlotGeom {
    rect: Rect,
    offset_y: f32,
    clip: Option<Rect>,
    inert: bool,
    fs: f32,
    lh: f32,
    mono: bool,
}

#[derive(Clone, Debug)]
struct EphemeralSlot {
    id: String,
    purpose: String,
    placeholder: String,
    rename_uid: Option<String>,
    editor: TextEditState,
    stage4: bool,
    opacity: f32,
    geom: SlotGeom,
}

#[derive(Clone, Debug)]
struct SurfaceSlot {
    rect: Rect,
    label: String,
    entrypoint: String,
    inert: bool,
}

pub struct TextInputHost {
    pub composer: TextEditState,
    composer_geom: Option<SlotGeom>,
    ephemeral: Option<EphemeralSlot>,
    surfaces: Vec<SurfaceSlot>,
    pub focus: FocusTarget,
    pub window_focused: bool,
    pub security_dialog_open: bool,
    composer_blurred: bool,
    last_draft_key: Option<(String, String)>,
    rename_session_uid: Option<String>,
    dragging: Option<FocusTarget>,
    theme_fg: String,
    theme_muted: String,
    caret_visible: bool,
    caret_next_ms: Option<u64>,
    ime_allowed: bool,
    last_ime_area: Option<[i32; 4]>,
    pending_ops: Vec<ImeHostOp>,
    visual_dirty: bool,
}

impl Default for TextInputHost {
    fn default() -> Self {
        Self::new()
    }
}

impl TextInputHost {
    pub fn new() -> Self {
        Self {
            composer: TextEditState::new(true, None),
            composer_geom: None,
            ephemeral: None,
            surfaces: Vec::new(),
            focus: FocusTarget::None,
            window_focused: true,
            security_dialog_open: false,
            composer_blurred: false,
            last_draft_key: None,
            rename_session_uid: None,
            dragging: None,
            theme_fg: "#111827".into(),
            theme_muted: "#6b7280".into(),
            caret_visible: true,
            caret_next_ms: None,
            ime_allowed: false,
            last_ime_area: None,
            pending_ops: Vec::new(),
            visual_dirty: false,
        }
    }

    pub fn begin_rename(&mut self, uid: String, events: &mut Vec<UiEvent>) {
        if self.rename_session_uid.is_some() {
            self.finish_rename(false, events);
        }
        self.rename_session_uid = Some(uid);
    }

    pub fn blur_composer(&mut self, now_ms: u64) -> Vec<UiEvent> {
        let mut events = Vec::new();
        self.composer_blurred = true;
        if self.focus == FocusTarget::Composer {
            self.switch_focus(FocusTarget::None, now_ms, &mut events);
        }
        events
    }

    pub fn focus_composer(&mut self, at_end: bool, now_ms: u64) -> Vec<UiEvent> {
        let mut events = Vec::new();
        self.composer_blurred = false;
        if at_end {
            self.composer.move_doc(true, false);
        }
        if !self.security_dialog_open && self.composer_geom.is_some_and(|s| !s.inert) {
            self.switch_focus(FocusTarget::Composer, now_ms, &mut events);
        }
        events
    }

    pub fn take_ime_ops(&mut self) -> Vec<ImeHostOp> {
        std::mem::take(&mut self.pending_ops)
    }

    pub fn is_visual_dirty(&self) -> bool {
        self.visual_dirty
    }

    pub fn take_visual_dirty(&mut self) -> bool {
        std::mem::replace(&mut self.visual_dirty, false)
    }

    pub fn is_composing(&self) -> bool {
        self.active_editor()
            .is_some_and(TextEditState::is_composing)
    }

    pub fn has_active_input(&self) -> bool {
        self.window_focused
            && !self.security_dialog_open
            && match self.focus {
                FocusTarget::Composer => self.composer_geom.is_some_and(|s| !s.inert),
                FocusTarget::Ephemeral => self.ephemeral.as_ref().is_some_and(|s| !s.geom.inert),
                FocusTarget::None => false,
            }
    }

    pub fn active_ephemeral_purpose(&self) -> Option<&str> {
        if self.focus == FocusTarget::Ephemeral {
            self.ephemeral
                .as_ref()
                .filter(|s| !s.geom.inert)
                .map(|s| s.purpose.as_str())
        } else {
            None
        }
    }

    pub fn cursor_at(&self, x: f32, y: f32) -> Option<CursorKind> {
        if self.security_dialog_open {
            return None;
        }
        if let Some(eph) = &self.ephemeral
            && !eph.geom.inert
            && rect_contains(offset_rect(eph.geom.rect, eph.geom.offset_y), x, y)
        {
            return Some(CursorKind::Text);
        }
        if let Some(g) = self.composer_geom
            && !g.inert
            && rect_contains(offset_rect(g.clip.unwrap_or(g.rect), g.offset_y), x, y)
        {
            return Some(CursorKind::Text);
        }
        if self
            .surfaces
            .iter()
            .any(|s| !s.inert && rect_contains(s.rect, x, y))
        {
            return Some(CursorKind::Pointer);
        }
        None
    }

    fn active_editor(&self) -> Option<&TextEditState> {
        match self.focus {
            FocusTarget::Composer => Some(&self.composer),
            FocusTarget::Ephemeral => self.ephemeral.as_ref().map(|e| &e.editor),
            FocusTarget::None => None,
        }
    }

    fn active_editor_mut(&mut self) -> Option<&mut TextEditState> {
        match self.focus {
            FocusTarget::Composer => Some(&mut self.composer),
            FocusTarget::Ephemeral => self.ephemeral.as_mut().map(|e| &mut e.editor),
            FocusTarget::None => None,
        }
    }

    pub fn sync_frame(
        &mut self,
        frame: &RenderedAppFrame,
        draft_key: (&str, &str),
        now_ms: u64,
    ) -> Vec<UiEvent> {
        let mut events = Vec::new();
        self.theme_fg = frame.composer_theme.foreground.clone();
        self.theme_muted = frame.composer_theme.muted_foreground.clone();
        self.security_dialog_open = frame.security_dialog_open;
        self.surfaces.clear();

        let (mut comp_a, mut eph_a) = (None, None);
        for a in &frame.scene.dom_anchors {
            match &a.kind {
                DomAnchorKind::ComposerTextarea => comp_a = Some(a),
                DomAnchorKind::EphemeralInput { .. } => eph_a = Some(a),
                DomAnchorKind::SurfaceIframe {
                    surface_id,
                    entrypoint,
                } if a.visible && a.rect.w > 0.0 && a.rect.h >= 16.0 => {
                    let label = a
                        .placeholder_reason
                        .clone()
                        .unwrap_or_else(|| format!("Surface {surface_id}: open in browser"));
                    self.surfaces.push(SurfaceSlot {
                        rect: offset_rect(a.rect, a.offset_y),
                        label,
                        entrypoint: entrypoint.clone(),
                        inert: a.inert,
                    });
                }
                DomAnchorKind::SurfaceIframe { .. } => {}
            }
        }

        let draft_changed = self
            .last_draft_key
            .as_ref()
            .is_none_or(|(s, b)| s != draft_key.0 || b != draft_key.1);
        if draft_changed {
            self.last_draft_key = Some((draft_key.0.to_owned(), draft_key.1.to_owned()));
            self.composer.reset_for_session(&frame.composer_text);
            self.visual_dirty = true;
        }

        if let Some(a) = comp_a
            && a.visible
            && !frame.composer_disabled
            && a.rect.h >= 16.0
        {
            self.composer_geom = Some(SlotGeom {
                rect: a.rect,
                offset_y: a.offset_y,
                clip: frame.composer_clip,
                inert: a.inert,
                fs: frame.composer_theme.font_size_px,
                lh: frame.composer_theme.line_height_px,
                mono: false,
            });
            if !draft_changed
                && !self.composer.is_composing()
                && self.composer.text != frame.composer_text
            {
                self.composer
                    .set_text_external_with_undo(&frame.composer_text);
                self.visual_dirty = true;
            }
        } else {
            self.composer_geom = None;
            if self.focus == FocusTarget::Composer {
                self.switch_focus(FocusTarget::None, now_ms, &mut events);
            }
        }

        if let Some(a) = eph_a
            && a.visible
            && a.rect.h > 0.0
            && let DomAnchorKind::EphemeralInput {
                purpose,
                placeholder,
                text,
            } = &a.kind
        {
            let stage4 = matches!(
                purpose.as_str(),
                "palette" | "tree-search" | "tree-label" | "session-title"
            );
            let multi = purpose.starts_with("plugin-field-multiline");
            let rename = purpose == "session-title";
            let mono = purpose == "workspace"
                || (purpose.starts_with("plugin-field") && purpose.ends_with("-mono"));
            let fs = if mono {
                frame.composer_theme.mono_font_size_px
            } else if rename || purpose == "tree-label" {
                frame.composer_theme.ui_font_size_px
            } else {
                frame.composer_theme.font_size_px
            };
            let lh = if multi {
                frame.composer_theme.line_height_px
            } else {
                fs * 1.35
            };
            let op = if stage4 {
                frame.ephemeral_opacity.unwrap_or(1.0)
            } else {
                1.0
            };
            let geom = SlotGeom {
                rect: a.rect,
                offset_y: a.offset_y,
                clip: None,
                inert: false,
                fs,
                lh,
                mono,
            };
            let target_rename = rename.then(|| self.rename_session_uid.clone()).flatten();
            if a.inert {
                self.close_ephemeral(now_ms, &mut events);
            } else if self.ephemeral.as_ref().is_none_or(|e| {
                e.id != a.id || e.purpose != *purpose || (rename && e.rename_uid != target_rename)
            }) {
                if !rename {
                    self.finish_rename(true, &mut events);
                }
                let mut ed = TextEditState::new(multi, rename.then_some(200));
                ed.set_text_external(text);
                if purpose == "workspace" || rename {
                    ed.select_all();
                }
                self.ephemeral = Some(EphemeralSlot {
                    id: a.id.clone(),
                    purpose: purpose.clone(),
                    placeholder: placeholder.clone(),
                    rename_uid: target_rename,
                    editor: ed,
                    stage4,
                    opacity: op,
                    geom,
                });
                if !self.security_dialog_open {
                    self.switch_focus(FocusTarget::Ephemeral, now_ms, &mut events);
                }
                self.visual_dirty = true;
            } else if let Some(s) = &mut self.ephemeral {
                s.geom = geom;
                s.placeholder = placeholder.clone();
                s.opacity = op;
                if !rename && !s.editor.is_composing() && s.editor.text != *text {
                    s.editor.set_text_external(text);
                    self.visual_dirty = true;
                }
            }
        } else {
            self.close_ephemeral(now_ms, &mut events);
        }

        if self.focus == FocusTarget::None
            && !self.composer_blurred
            && !self.security_dialog_open
            && self.window_focused
            && self.ephemeral.is_none()
            && self.composer_geom.is_some_and(|s| !s.inert)
        {
            self.switch_focus(FocusTarget::Composer, now_ms, &mut events);
        }
        self.sync_ime_allowed();
        self.refresh_blink(now_ms, false);
        events
    }

    fn close_ephemeral(&mut self, now_ms: u64, events: &mut Vec<UiEvent>) {
        self.finish_rename(true, events);
        if self.ephemeral.take().is_none() {
            return;
        }
        self.visual_dirty = true;
        if self.focus == FocusTarget::Ephemeral {
            let next = if !self.composer_blurred
                && !self.security_dialog_open
                && self.composer_geom.is_some_and(|s| !s.inert)
            {
                FocusTarget::Composer
            } else {
                FocusTarget::None
            };
            self.switch_focus(next, now_ms, events);
        }
    }

    fn finish_rename(&mut self, keep: bool, events: &mut Vec<UiEvent>) {
        let Some(uid) = self.rename_session_uid.take() else {
            return;
        };
        let title = keep
            .then(|| {
                self.ephemeral
                    .as_ref()
                    .filter(|e| {
                        e.purpose == "session-title"
                            && e.rename_uid.as_deref() == Some(uid.as_str())
                    })
                    .map(|e| e.editor.text.clone())
            })
            .flatten();
        events.push(UiEvent::SessionTitleEdited {
            session_uid: uid,
            title,
        });
    }

    fn switch_focus(&mut self, next: FocusTarget, now_ms: u64, events: &mut Vec<UiEvent>) {
        if self.focus == next {
            return;
        }
        let prev = self.focus;
        let cleared = self
            .active_editor_mut()
            .is_some_and(TextEditState::clear_preedit);
        if prev == FocusTarget::Composer {
            if cleared {
                events.push(UiEvent::ComposerComposition { active: false });
                events.push(UiEvent::ComposerInput {
                    text: self.composer.text.clone(),
                });
            }
            events.push(UiEvent::ComposerFocus { focused: false });
        }
        self.focus = next;
        self.last_ime_area = None;
        if prev != FocusTarget::None && next != FocusTarget::None && self.has_active_input() {
            self.pending_ops.push(ImeHostOp::ResetIme);
            self.ime_allowed = true;
        } else {
            self.sync_ime_allowed();
        }
        if next == FocusTarget::Composer {
            events.push(UiEvent::ComposerFocus { focused: true });
        } else if next == FocusTarget::Ephemeral {
            events.push(UiEvent::ClearTextSelection);
        }
        self.touch_caret(now_ms);
    }

    fn sync_ime_allowed(&mut self) {
        let want = self.has_active_input();
        if want != self.ime_allowed {
            self.ime_allowed = want;
            self.pending_ops.push(ImeHostOp::SetImeAllowed(want));
        }
    }

    pub fn set_window_focused(&mut self, focused: bool, now_ms: u64) -> Vec<UiEvent> {
        let mut events = Vec::new();
        if self.window_focused == focused {
            return events;
        }
        self.window_focused = focused;
        if !focused {
            self.dragging = None;
            if self
                .active_editor_mut()
                .is_some_and(TextEditState::clear_preedit)
            {
                self.emit_text_sync(&mut events, false);
            }
            self.caret_visible = false;
            self.caret_next_ms = None;
        } else {
            self.refresh_blink(now_ms, true);
        }
        self.sync_ime_allowed();
        self.visual_dirty = true;
        events
    }

    pub fn caret_blink_delay_ms(&self, now_ms: u64) -> Option<u64> {
        (self.has_active_input() && !self.is_composing())
            .then(|| self.caret_next_ms.map(|d| d.saturating_sub(now_ms).max(1)))
            .flatten()
    }

    pub fn tick_caret_blink(&mut self, now_ms: u64) -> bool {
        if !self.has_active_input() || self.is_composing() {
            self.caret_next_ms = None;
            return false;
        }
        if self.caret_next_ms.is_some_and(|d| now_ms >= d) {
            self.caret_visible = !self.caret_visible;
            self.caret_next_ms = Some(now_ms.saturating_add(CARET_BLINK_MS));
            self.visual_dirty = true;
            return true;
        }
        false
    }

    fn refresh_blink(&mut self, now_ms: u64, reset: bool) {
        if !self.has_active_input() || self.is_composing() {
            self.caret_visible = false;
            self.caret_next_ms = None;
            return;
        }
        if reset || self.caret_next_ms.is_none() {
            self.caret_visible = true;
            self.caret_next_ms = Some(now_ms.saturating_add(CARET_BLINK_MS));
        }
    }

    fn touch_caret(&mut self, now_ms: u64) {
        self.refresh_blink(now_ms, true);
        self.visual_dirty = true;
    }

    fn handle_ime_update(
        &mut self,
        now_ms: u64,
        composing: bool,
        f: impl FnOnce(&mut TextEditState) -> bool,
    ) -> Vec<UiEvent> {
        let mut evs = Vec::new();
        if self.has_active_input() && self.active_editor_mut().is_some_and(f) {
            self.emit_text_sync(&mut evs, composing);
            self.touch_caret(now_ms);
        }
        evs
    }

    pub fn handle_ime_preedit(
        &mut self,
        raw: String,
        clause: Option<(usize, usize)>,
        now_ms: u64,
    ) -> Vec<UiEvent> {
        let active = !raw.is_empty();
        self.handle_ime_update(now_ms, active, |ed| {
            ed.set_preedit(raw, clause);
            true
        })
    }

    pub fn handle_ime_commit(&mut self, text: String, now_ms: u64) -> Vec<UiEvent> {
        self.handle_ime_update(now_ms, false, |ed| {
            let _ = ed.commit_preedit(&text);
            true
        })
    }

    pub fn undo_active(&mut self, now_ms: u64) -> Vec<UiEvent> {
        self.handle_ime_update(now_ms, false, TextEditState::undo)
    }

    pub fn redo_active(&mut self, now_ms: u64) -> Vec<UiEvent> {
        self.handle_ime_update(now_ms, false, TextEditState::redo)
    }

    pub fn select_all_active(&mut self, now_ms: u64) {
        if let Some(ed) = self.active_editor_mut() {
            ed.select_all();
            self.refresh_blink(now_ms, true);
            self.visual_dirty = true;
        }
    }

    pub fn copy_active_selection(&self) -> Option<String> {
        if !self.has_active_input() {
            return None;
        }
        let ed = self.active_editor()?;
        if !ed.has_selection() {
            return None;
        }
        let (start, end) = ed.selection_range();
        ed.text.get(start..end).map(ToOwned::to_owned)
    }

    pub fn cut_active_selection(&mut self, now_ms: u64) -> Option<(String, Vec<UiEvent>)> {
        let selected = self.copy_active_selection()?;
        let evs = self.handle_ime_update(now_ms, false, TextEditState::delete_backward);
        Some((selected, evs))
    }

    pub fn paste_text(&mut self, text: &str, now_ms: u64) -> Vec<UiEvent> {
        if text.is_empty() {
            return Vec::new();
        }
        self.handle_ime_update(now_ms, false, |ed| ed.insert_text(text))
    }

    pub fn insert_composer_token(&mut self, token: &str, now_ms: u64) -> Vec<UiEvent> {
        if token.is_empty() {
            return Vec::new();
        }
        let mut evs = self.focus_composer(false, now_ms);
        let need_space = self
            .composer
            .text
            .get(..self.composer.cursor)
            .and_then(|s| s.chars().next_back())
            .is_some_and(|c| !c.is_whitespace());
        let insert = if need_space {
            format!(" {token} ")
        } else {
            format!("{token} ")
        };
        if self.composer.insert_text(&insert) {
            self.emit_text_sync(&mut evs, false);
            self.touch_caret(now_ms);
        }
        evs
    }

    pub fn set_workspace_editor_text(&mut self, path: &str, now_ms: u64) -> Vec<UiEvent> {
        let mut evs = Vec::new();
        if let Some(eph) = &mut self.ephemeral
            && eph.purpose == "workspace"
            && !eph.geom.inert
        {
            eph.editor.set_text_external(path);
            eph.editor.move_doc(true, false);
            evs.push(UiEvent::EphemeralInput {
                id: eph.id.clone(),
                purpose: eph.purpose.clone(),
                text: path.to_owned(),
                is_composing: false,
            });
            self.touch_caret(now_ms);
        }
        evs
    }

    #[allow(clippy::too_many_arguments)]
    pub fn handle_key_down(
        &mut self,
        key: &str,
        text: Option<&str>,
        mods: KeyMods,
        repeat: bool,
        menu_open: bool,
        has_pause: bool,
        m: &dyn TextMeasurer,
        now_ms: u64,
    ) -> KeyOutcome {
        let mut out = KeyOutcome {
            consumed: true,
            ..KeyOutcome::default()
        };
        if !self.has_active_input() {
            out.consumed = false;
            return out;
        }
        if self.is_composing() {
            return out;
        }
        let modified = mods.mod_primary || mods.ctrl || mods.alt;
        let lower = key.to_ascii_lowercase();

        if mods.mod_primary || mods.ctrl {
            if mods.mod_primary && !mods.ctrl && !mods.alt {
                match lower.as_str() {
                    "a" if !mods.shift => {
                        if let Some(ed) = self.active_editor_mut() {
                            ed.select_all();
                            self.visual_dirty = true;
                        }
                        return out;
                    }
                    "z" if !mods.shift => {
                        if self.focus == FocusTarget::Composer {
                            out.try_tree_undo = true;
                        } else {
                            out.ui_events = self.undo_active(now_ms);
                        }
                        return out;
                    }
                    "z" if mods.shift => {
                        if self.active_editor_mut().is_some_and(TextEditState::redo) {
                            self.emit_text_sync(&mut out.ui_events, false);
                            self.visual_dirty = true;
                        }
                        return out;
                    }
                    "arrowleft" | "arrowright" => {
                        let l = self.layout_active(m);
                        if let Some(ed) = self.active_editor_mut() {
                            ed.move_line(lower == "arrowright", mods.shift, &l);
                        }
                        self.touch_caret(now_ms);
                        return out;
                    }
                    "arrowup" | "arrowdown" => {
                        if let Some(ed) = self.active_editor_mut() {
                            ed.move_doc(lower == "arrowdown", mods.shift);
                        }
                        self.touch_caret(now_ms);
                        return out;
                    }
                    "l" if self.focus == FocusTarget::Ephemeral
                        && self
                            .ephemeral
                            .as_ref()
                            .is_some_and(|e| e.purpose == "tree-search") =>
                    {
                        self.emit_ephemeral_key(key, mods.shift, true, &mut out.ui_events);
                        return out;
                    }
                    _ => {}
                }
            } else if mods.ctrl && !mods.mod_primary && !mods.alt {
                match lower.as_str() {
                    "a" | "e" => {
                        let l = self.layout_active(m);
                        if let Some(ed) = self.active_editor_mut() {
                            ed.move_line(lower == "e", mods.shift, &l);
                        }
                        self.touch_caret(now_ms);
                        return out;
                    }
                    "k" => {
                        if self
                            .active_editor_mut()
                            .is_some_and(TextEditState::delete_to_line_end)
                        {
                            self.emit_text_sync(&mut out.ui_events, false);
                        }
                        self.touch_caret(now_ms);
                        return out;
                    }
                    _ => {}
                }
            }
            out.consumed = false;
            out.route_to_app = true;
            return out;
        }

        if mods.alt && !mods.shift && key == "Enter" {
            out.consumed = false;
            out.route_to_app = true;
            return out;
        }

        match self.focus {
            FocusTarget::Ephemeral => {
                let (p, multi, empty) = self.ephemeral.as_ref().map_or(("", false, true), |e| {
                    (
                        e.purpose.as_str(),
                        e.editor.multiline,
                        e.editor.text.is_empty(),
                    )
                });
                if p == "session-title" && (key == "Enter" || key == "Escape") {
                    self.finish_rename(key == "Enter", &mut out.ui_events);
                    return out;
                }
                if p != "session-title" {
                    let tree = p == "tree-search"
                        && (matches!(key, "ArrowLeft" | "ArrowRight" | "Home" | "End")
                            || (key == " " && empty));
                    let nav = matches!(
                        key,
                        "Enter" | "Tab" | "ArrowUp" | "ArrowDown" | "PageUp" | "PageDown"
                    );
                    let line = multi
                        && matches!(
                            key,
                            "Enter"
                                | "ArrowUp"
                                | "ArrowDown"
                                | "ArrowLeft"
                                | "ArrowRight"
                                | "Home"
                                | "End"
                        );
                    if tree || (nav && !line) {
                        self.emit_ephemeral_key(
                            key,
                            mods.shift,
                            mods.mod_primary,
                            &mut out.ui_events,
                        );
                        return out;
                    }
                    if key == "Escape" {
                        out.consumed = false;
                        out.route_to_app = true;
                        return out;
                    }
                }
            }
            FocusTarget::Composer => {
                if (key == "Enter" && !mods.shift) || (key == "Escape" && !modified && !mods.shift)
                {
                    if !repeat {
                        out.ui_events.push(UiEvent::ComposerKeyDown {
                            key: key.into(),
                            shift: false,
                            key_code: 0,
                            is_composing: false,
                            modified,
                            inner: false,
                        });
                    }
                    return out;
                }
                if key == "Tab" && !modified && !mods.shift {
                    if !menu_open && has_pause {
                        out.consumed = false;
                        out.route_to_app = true;
                    } else {
                        out.ui_events.push(UiEvent::ComposerKeyDown {
                            key: "Tab".into(),
                            shift: false,
                            key_code: 0,
                            is_composing: false,
                            modified: false,
                            inner: false,
                        });
                    }
                    return out;
                }
                if matches!(key, "ArrowUp" | "ArrowDown") {
                    let l = self.layout_active(m);
                    let li = self.composer.visual_line_index(&l);
                    let inner = self.composer.has_selection()
                        || if key == "ArrowUp" {
                            li > 0
                        } else {
                            li + 1 < l.len()
                        };
                    out.ui_events.push(UiEvent::ComposerKeyDown {
                        key: key.into(),
                        shift: mods.shift,
                        key_code: 0,
                        is_composing: false,
                        modified,
                        inner,
                    });
                    if !menu_open && (inner || mods.shift) {
                        let (fs, mono) =
                            self.active_geom().map_or((14.0, false), |g| (g.fs, g.mono));
                        self.composer.move_vertical(
                            key == "ArrowDown",
                            mods.shift,
                            &l,
                            m,
                            fs,
                            mono,
                        );
                        self.touch_caret(now_ms);
                    }
                    return out;
                }
            }
            FocusTarget::None => {
                out.consumed = false;
                return out;
            }
        }

        let edited = match key {
            "Enter" => self
                .active_editor_mut()
                .is_some_and(|e| e.insert_text("\n")),
            "Backspace" => self.active_editor_mut().is_some_and(|e| {
                if mods.alt {
                    e.delete_word_backward()
                } else {
                    e.delete_backward()
                }
            }),
            "Delete" => self
                .active_editor_mut()
                .is_some_and(TextEditState::delete_forward),
            "ArrowLeft" | "ArrowRight" => {
                if let Some(ed) = self.active_editor_mut() {
                    ed.move_horiz(key == "ArrowRight", mods.shift, mods.alt);
                }
                false
            }
            "ArrowUp" | "ArrowDown" => {
                let l = self.layout_active(m);
                let (fs, mono) = self.active_geom().map_or((14.0, false), |g| (g.fs, g.mono));
                if let Some(ed) = self.active_editor_mut() {
                    ed.move_vertical(key == "ArrowDown", mods.shift, &l, m, fs, mono);
                }
                false
            }
            "Home" | "End" => {
                let l = self.layout_active(m);
                if let Some(ed) = self.active_editor_mut() {
                    ed.move_line(key == "End", mods.shift, &l);
                }
                false
            }
            "PageUp" | "PageDown" => return out,
            _ => {
                if let Some(t) = text
                    && !t.is_empty()
                    && !t.chars().any(char::is_control)
                {
                    self.active_editor_mut().is_some_and(|e| e.insert_text(t))
                } else {
                    return out;
                }
            }
        };
        if edited {
            self.emit_text_sync(&mut out.ui_events, false);
        }
        self.touch_caret(now_ms);
        out
    }

    pub fn handle_pointer_down(
        &mut self,
        x: f32,
        y: f32,
        clicks: u8,
        shift: bool,
        m: &dyn TextMeasurer,
        now_ms: u64,
    ) -> PointerOutcome {
        let mut out = PointerOutcome::default();
        if self.security_dialog_open {
            return out;
        }
        if let Some(eph) = &self.ephemeral
            && !eph.geom.inert
            && rect_contains(offset_rect(eph.geom.rect, eph.geom.offset_y), x, y)
        {
            self.switch_focus(FocusTarget::Ephemeral, now_ms, &mut out.ui_events);
            let l = self.layout_active(m);
            if let Some(s) = &mut self.ephemeral {
                s.editor.click(
                    x - s.geom.rect.x,
                    y - (s.geom.rect.y + s.geom.offset_y),
                    clicks,
                    shift,
                    s.geom.lh,
                    &l,
                    m,
                    s.geom.fs,
                    s.geom.mono,
                );
            }
            self.dragging = Some(FocusTarget::Ephemeral);
            self.touch_caret(now_ms);
            out.consumed = true;
            return out;
        }
        if let Some(e) = &self.ephemeral
            && !e.geom.inert
        {
            if e.purpose == "session-title" {
                self.finish_rename(true, &mut out.ui_events);
            } else {
                out.ui_events.push(UiEvent::EphemeralBlur {
                    id: e.id.clone(),
                    purpose: e.purpose.clone(),
                });
            }
        }
        if let Some(g) = self.composer_geom
            && !g.inert
            && rect_contains(offset_rect(g.clip.unwrap_or(g.rect), g.offset_y), x, y)
        {
            self.composer_blurred = false;
            self.switch_focus(FocusTarget::Composer, now_ms, &mut out.ui_events);
            let l = self.layout_active(m);
            self.composer.click(
                x - g.rect.x,
                y - (g.rect.y + g.offset_y),
                clicks,
                shift,
                g.lh,
                &l,
                m,
                g.fs,
                false,
            );
            self.dragging = Some(FocusTarget::Composer);
            self.touch_caret(now_ms);
            out.consumed = true;
            return out;
        }
        if let Some(ep) = self
            .surfaces
            .iter()
            .find(|s| !s.inert && rect_contains(s.rect, x, y))
            .map(|s| s.entrypoint.clone())
        {
            self.composer_blurred = true;
            self.switch_focus(FocusTarget::None, now_ms, &mut out.ui_events);
            out.consumed = true;
            out.open_surface = Some(ep);
            return out;
        }
        self.composer_blurred = true;
        self.switch_focus(FocusTarget::None, now_ms, &mut out.ui_events);
        out
    }

    pub fn handle_pointer_move(&mut self, x: f32, y: f32, m: &dyn TextMeasurer) -> bool {
        let (Some(target), Some(g)) = (self.dragging, self.active_geom()) else {
            return false;
        };
        let l = self.layout_active(m);
        let (lx, ly) = (x - g.rect.x, y - (g.rect.y + g.offset_y));
        match target {
            FocusTarget::Composer => self.composer.drag_to(lx, ly, g.lh, &l, m, g.fs, false),
            FocusTarget::Ephemeral => {
                if let Some(s) = &mut self.ephemeral {
                    s.editor.drag_to(lx, ly, g.lh, &l, m, g.fs, g.mono);
                }
            }
            FocusTarget::None => return false,
        }
        self.visual_dirty = true;
        true
    }

    pub fn handle_pointer_up(&mut self) {
        self.dragging = None;
    }

    pub fn handle_wheel(&mut self, x: f32, y: f32, dy: f32, m: &dyn TextMeasurer) -> bool {
        if let Some(g) = self.composer_geom
            && !g.inert
            && rect_contains(offset_rect(g.clip.unwrap_or(g.rect), g.offset_y), x, y)
        {
            let l = self.composer.layout_lines(m, g.rect.w, g.fs, false);
            if self.composer.scroll_by(dy, l.len() as f32 * g.lh, g.rect.h) {
                self.visual_dirty = true;
                return true;
            }
        }
        false
    }

    pub fn update_ime_cursor_area(&mut self, m: &dyn TextMeasurer) {
        if !self.has_active_input() {
            return;
        }
        let Some(g) = self.active_geom() else {
            return;
        };
        let Some(ed) = self.active_editor_mut() else {
            return;
        };
        let display = ed.display_text().into_owned();
        let lines = ed.layout_lines(m, g.rect.w, g.fs, g.mono);
        let caret_off = ed.preedit_display_range().map_or(ed.cursor, |r| r.end);
        let (cl, caret_x) = ed.caret_pos_in_lines(&display, caret_off, &lines, m, g.fs, g.mono);
        ed.ensure_caret_visible(caret_x, cl, g.lh, g.rect.w, g.rect.h);

        let (sa, _) = ed.selection_range();
        let (off, cw) = match &ed.preedit {
            Some(p) => p.clause.map_or((sa + p.text.len(), 2.0), |(cs, ce)| {
                let w = m
                    .measure_weighted(
                        p.text.get(cs..ce).unwrap_or(""),
                        g.fs,
                        g.mono,
                        FontWeight::Regular,
                    )
                    .max(2.0);
                (sa + cs, w)
            }),
            None => (ed.cursor, 2.0),
        };
        let (li, cx) = ed.caret_pos_in_lines(&display, off, &lines, m, g.fs, g.mono);
        let pad = if ed.multiline {
            0.0
        } else {
            ((g.rect.h - g.lh) * 0.5).max(0.0)
        };
        let ay = g.rect.y + g.offset_y;
        let x = (g.rect.x + cx - ed.scroll_x)
            .clamp(g.rect.x, (g.rect.x + g.rect.w - 2.0).max(g.rect.x))
            .round() as i32;
        let y = (ay + pad + li as f32 * g.lh - ed.scroll_y)
            .clamp(ay, (ay + g.rect.h - g.lh.min(g.rect.h)).max(ay))
            .round() as i32;
        let (w, h) = (cw.round().max(2.0) as i32, g.lh.round().max(1.0) as i32);
        if self.last_ime_area != Some([x, y, w, h]) {
            self.last_ime_area = Some([x, y, w, h]);
            self.pending_ops
                .push(ImeHostOp::SetImeCursorArea { x, y, w, h });
        }
    }

    pub fn build_overlay(&mut self, m: &dyn TextMeasurer, dark: bool) -> AnchorOverlay {
        let mut out = AnchorOverlay::default();
        let sel = if dark {
            "rgba(96, 165, 250, 0.30)"
        } else {
            "rgba(59, 130, 246, 0.26)"
        };
        let (fg, muted) = (self.theme_fg.clone(), self.theme_muted.clone());
        let caret = self.window_focused && !self.security_dialog_open && self.caret_visible;
        if let Some(g) = self.composer_geom {
            emit_editor(
                &mut out.stage1,
                &mut self.composer,
                g,
                1.0,
                None,
                &fg,
                &muted,
                sel,
                self.focus == FocusTarget::Composer && !g.inert && caret,
                m,
            );
        }
        for surf in &self.surfaces {
            let (bg, bd) = if dark {
                ("#1e2024", "#374151")
            } else {
                ("#f3f4f6", "#d1d5db")
            };
            out.stage1.push(DrawCommand::FillRect {
                rect: surf.rect,
                color: bg.into(),
                radius: 8.0,
            });
            out.stage1.push(DrawCommand::StrokeRect {
                rect: surf.rect,
                color: bd.into(),
                width: 1.0,
                radius: 8.0,
                dashed: false,
            });
            out.stage1.push(DrawCommand::Text {
                x: surf.rect.x + 12.0,
                y: surf.rect.y + (surf.rect.h - 18.0) * 0.5,
                text: surf.label.clone(),
                color: muted.clone(),
                size: 13.0,
                line_height: 18.0,
                mono: false,
                weight: 400,
                italic: false,
                max_width: Some((surf.rect.w - 24.0).max(16.0)),
                align: TextAlign::Left,
            });
        }
        if let Some(s) = &mut self.ephemeral
            && !s.geom.inert
        {
            let dest = if s.stage4 {
                &mut out.stage4
            } else {
                &mut out.stage1
            };
            emit_editor(
                dest,
                &mut s.editor,
                s.geom,
                s.opacity,
                Some(&s.placeholder),
                &fg,
                &muted,
                sel,
                self.focus == FocusTarget::Ephemeral && caret,
                m,
            );
        }
        out
    }

    fn emit_text_sync(&self, events: &mut Vec<UiEvent>, composing: bool) {
        match self.focus {
            FocusTarget::Composer => {
                events.push(UiEvent::ComposerComposition { active: composing });
                events.push(UiEvent::ComposerInput {
                    text: self.composer.display_text().into_owned(),
                });
            }
            FocusTarget::Ephemeral => {
                if let Some(e) = &self.ephemeral
                    && e.purpose != "session-title"
                {
                    events.push(UiEvent::EphemeralInput {
                        id: e.id.clone(),
                        purpose: e.purpose.clone(),
                        text: e.editor.display_text().into_owned(),
                        is_composing: composing,
                    });
                }
            }
            FocusTarget::None => {}
        }
    }

    fn emit_ephemeral_key(
        &self,
        key: &str,
        shift: bool,
        mod_primary: bool,
        events: &mut Vec<UiEvent>,
    ) {
        if let Some(e) = &self.ephemeral {
            events.push(UiEvent::EphemeralKeyDown {
                id: e.id.clone(),
                purpose: e.purpose.clone(),
                key: key.into(),
                shift,
                mod_primary,
            });
        }
    }

    fn active_geom(&self) -> Option<SlotGeom> {
        match self.focus {
            FocusTarget::Composer => self.composer_geom,
            FocusTarget::Ephemeral => self.ephemeral.as_ref().map(|s| s.geom),
            FocusTarget::None => None,
        }
    }

    fn layout_active(&self, m: &dyn TextMeasurer) -> Vec<crate::editor::WrappedLine> {
        let Some(g) = self.active_geom() else {
            return Vec::new();
        };
        self.active_editor()
            .map(|e| e.layout_lines(m, g.rect.w, g.fs, g.mono))
            .unwrap_or_default()
    }
}

fn offset_rect(r: Rect, dy: f32) -> Rect {
    Rect::new(r.x, r.y + dy, r.w, r.h)
}

fn rect_contains(r: Rect, x: f32, y: f32) -> bool {
    x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h
}

#[allow(clippy::too_many_arguments)]
fn emit_editor(
    out: &mut Vec<DrawCommand>,
    ed: &mut TextEditState,
    g: SlotGeom,
    opacity: f32,
    ph: Option<&str>,
    fg: &str,
    muted: &str,
    sel_bg: &str,
    draw_caret: bool,
    m: &dyn TextMeasurer,
) {
    let rect = offset_rect(g.rect, g.offset_y);
    let clip = offset_rect(g.clip.unwrap_or(g.rect), g.offset_y);
    if opacity <= 0.01 || clip.w <= 0.0 || clip.h <= 0.0 {
        return;
    }
    let display = ed.display_text().into_owned();
    let will_draw_caret = draw_caret && !ed.is_composing();
    if display.is_empty() && ph.is_none_or(str::is_empty) && !will_draw_caret {
        return;
    }
    let lines = ed.layout_lines(m, rect.w, g.fs, g.mono);
    let (cl, cx) = ed.caret_pos_in_lines(
        &display,
        ed.preedit_display_range().map_or(ed.cursor, |r| r.end),
        &lines,
        m,
        g.fs,
        g.mono,
    );
    ed.ensure_caret_visible(cx, cl, g.lh, rect.w, rect.h);
    let use_op = opacity < 0.999;
    if use_op {
        out.push(DrawCommand::PushLayer {
            alpha: opacity,
            scale: 1.0,
            origin_x: 0.0,
            origin_y: 0.0,
            offset_x: 0.0,
            offset_y: 0.0,
        });
    }
    out.push(DrawCommand::PushClip { rect: clip });
    let pad = if ed.multiline {
        0.0
    } else {
        ((rect.h - g.lh) * 0.5).max(0.0)
    };
    let (bx, by) = (rect.x - ed.scroll_x, rect.y + pad - ed.scroll_y);
    let meas = |s: &str| m.measure_weighted(s, g.fs, g.mono, FontWeight::Regular);
    if display.is_empty() {
        if let Some(p) = ph
            && !p.is_empty()
        {
            out.push(DrawCommand::Text {
                x: bx,
                y: by,
                text: p.into(),
                color: muted.into(),
                size: g.fs,
                line_height: g.lh,
                mono: g.mono,
                weight: 400,
                italic: false,
                max_width: Some(rect.w),
                align: TextAlign::Left,
            });
        }
    } else {
        if !ed.is_composing() && ed.has_selection() {
            let (sa, sb) = ed.selection_range();
            for (idx, l) in lines.iter().enumerate() {
                let (s, e) = (sa.max(l.range.start), sb.min(l.range.end));
                if s < e {
                    let x0 = meas(display.get(l.range.start..s).unwrap_or(""));
                    let x1 = meas(display.get(l.range.start..e).unwrap_or(""));
                    out.push(DrawCommand::FillRect {
                        rect: Rect::new(bx + x0, by + idx as f32 * g.lh, (x1 - x0).max(2.0), g.lh),
                        color: sel_bg.into(),
                        radius: 2.0,
                    });
                }
            }
        }
        for (idx, l) in lines.iter().enumerate() {
            let ly = by + idx as f32 * g.lh;
            if ly + g.lh < clip.y || ly > clip.y + clip.h {
                continue;
            }
            let seg = display.get(l.range.clone()).unwrap_or("");
            if !seg.is_empty() {
                out.push(DrawCommand::Text {
                    x: bx,
                    y: ly,
                    text: seg.into(),
                    color: fg.into(),
                    size: g.fs,
                    line_height: g.lh,
                    mono: g.mono,
                    weight: 400,
                    italic: false,
                    max_width: None,
                    align: TextAlign::Left,
                });
            }
            if let Some(pr) = ed.preedit_display_range() {
                let mut ul = |a: usize, b: usize, col: &str, w: f32| {
                    let (s, e) = (a.max(l.range.start), b.min(l.range.end));
                    if s < e {
                        let y = by + (idx as f32 + 1.0) * g.lh - 2.0;
                        out.push(DrawCommand::Line {
                            x1: bx + meas(display.get(l.range.start..s).unwrap_or("")),
                            y1: y,
                            x2: bx + meas(display.get(l.range.start..e).unwrap_or("")),
                            y2: y,
                            color: col.into(),
                            width: w,
                        });
                    }
                };
                ul(pr.start, pr.end, muted, 1.0);
                if let Some((cs, ce)) = ed.preedit.as_ref().and_then(|p| p.clause) {
                    ul(pr.start + cs, pr.start + ce, fg, 2.0);
                }
            }
        }
    }
    if will_draw_caret {
        out.push(DrawCommand::FillRect {
            rect: Rect::new(
                bx + cx,
                by + cl as f32 * g.lh + 2.0,
                1.5,
                (g.lh - 4.0).max(g.fs),
            ),
            color: fg.into(),
            radius: 0.5,
        });
    }
    out.push(DrawCommand::PopClip);
    if use_op {
        out.push(DrawCommand::PopLayer);
    }
}

#[cfg(test)]
mod tests {
    use vf_gpui::anchor::DomAnchor;
    use vf_gpui::input::CursorKind;
    use vf_gpui::layout::Rect;
    use vf_gpui::scene::{FontWeight, SceneFrame};
    use vf_gpui::text::TextMeasurer;
    use vf_web::app::{ComposerDomTheme, RenderedAppFrame, UiEvent};

    use super::{CARET_BLINK_MS, FocusTarget, ImeHostOp, KeyMods, TextInputHost};

    struct FixedMeasurer(f32);

    impl TextMeasurer for FixedMeasurer {
        fn measure_weighted(
            &self,
            text: &str,
            _size_px: f32,
            _mono: bool,
            _weight: FontWeight,
        ) -> f32 {
            text.chars().count() as f32 * self.0
        }
    }

    fn frame_with_anchors(anchors: Vec<DomAnchor>, composer_text: &str) -> RenderedAppFrame {
        let scene = SceneFrame {
            width: 1280.0,
            height: 800.0,
            dpr: 2.0,
            commands: Vec::new(),
            overlay: Vec::new(),
            hit_regions: Vec::new(),
            dom_anchors: anchors,
            cursor: CursorKind::Default,
            host: vf_gpui::scene::HostGeometry::default(),
            tooltips: std::collections::BTreeMap::new(),
            context_regions: Vec::new(),
        };
        RenderedAppFrame {
            scene,
            content_unchanged: false,
            content_damage: None,
            overlay_unchanged: false,
            scrim: None,
            float_plates: Vec::new(),
            composer_text: composer_text.to_owned(),
            composer_placeholder: "Ask anything".to_owned(),
            composer_disabled: false,
            composer_theme: ComposerDomTheme {
                foreground: "#111827".to_owned(),
                muted_foreground: "#6b7280".to_owned(),
                font_sans: "system-ui".to_owned(),
                font_size_px: 14.0,
                line_height_px: 22.0,
                ui_font_size_px: 13.0,
                mono_font_size_px: 13.0,
            },
            ephemeral_opacity: Some(1.0),
            safe_mode: false,
            title: "Vesperforge".to_owned(),
            security_dialog_open: false,
            reduced_motion: false,
            next_timer_ms: None,
            live_announcement: None,
            composer_clip: None,
            intents: Vec::new(),
            away: None,
        }
    }

    #[test]
    fn ground_state_text_inserts_while_preedit_silences_keys_and_commit_inserts_once() {
        let m = FixedMeasurer(8.0);
        let mut host = TextInputHost::new();
        let frame = frame_with_anchors(
            vec![DomAnchor::composer(
                "vf-composer",
                Rect::new(40.0, 700.0, 600.0, 44.0),
                true,
            )],
            "",
        );
        let _ = host.sync_frame(&frame, ("s1", "main"), 100);
        assert_eq!(host.focus, FocusTarget::Composer);

        let key_out = host.handle_key_down(
            "a",
            Some("a"),
            KeyMods::default(),
            false,
            false,
            false,
            &m,
            110,
        );
        assert!(key_out.consumed);
        assert_eq!(host.composer.text, "a");
        assert!(key_out.ui_events.contains(&UiEvent::ComposerInput {
            text: "a".to_owned()
        }));

        let pre_evs = host.handle_ime_preedit("nihao".to_owned(), Some((0, 2)), 115);
        assert!(pre_evs.contains(&UiEvent::ComposerComposition { active: true }));
        assert!(pre_evs.contains(&UiEvent::ComposerInput {
            text: "anihao".to_owned()
        }));

        for key in ["Enter", "Escape", "/", "@", "ArrowUp", "ArrowDown"] {
            let out = host.handle_key_down(
                key,
                Some(key),
                KeyMods::default(),
                false,
                true,
                true,
                &m,
                120,
            );
            assert!(
                out.consumed && out.ui_events.is_empty() && !out.route_to_app,
                "key {key} leaked during preedit"
            );
        }

        let commit_evs = host.handle_ime_commit("你好".to_owned(), 130);
        assert_eq!(host.composer.text, "a你好");
        assert!(!host.is_composing());
        assert!(commit_evs.contains(&UiEvent::ComposerComposition { active: false }));
        assert!(commit_evs.contains(&UiEvent::ComposerInput {
            text: "a你好".to_owned()
        }));
    }

    #[test]
    fn focus_switch_emits_reset_ime_and_clears_residual_preedit() {
        let mut host = TextInputHost::new();
        let comp = DomAnchor::composer("vf-composer", Rect::new(40.0, 700.0, 600.0, 44.0), true);
        let _ = host.sync_frame(
            &frame_with_anchors(vec![comp.clone()], ""),
            ("s1", "main"),
            100,
        );
        let _ = host.take_ime_ops();
        let _ = host.handle_ime_preedit("zhong".to_owned(), Some((0, 5)), 110);
        assert!(host.composer.is_composing());
        let cmdk = DomAnchor::ephemeral_input(
            "vf-cmdk",
            "palette",
            Rect::new(300.0, 120.0, 480.0, 36.0),
            "Type a command",
            "",
        );
        let _ = host.sync_frame(
            &frame_with_anchors(vec![comp, cmdk], ""),
            ("s1", "main"),
            120,
        );
        assert_eq!(host.focus, FocusTarget::Ephemeral);
        assert!(!host.composer.is_composing());
        assert!(host.take_ime_ops().contains(&ImeHostOp::ResetIme));
    }

    #[test]
    fn window_unfocus_stops_caret_blink_timer_for_zero_idle_cpu() {
        let mut host = TextInputHost::new();
        let frame = frame_with_anchors(
            vec![DomAnchor::composer(
                "vf-composer",
                Rect::new(40.0, 700.0, 600.0, 44.0),
                true,
            )],
            "hello",
        );
        let _ = host.sync_frame(&frame, ("s1", "main"), 1000);
        assert_eq!(host.caret_blink_delay_ms(1000), Some(CARET_BLINK_MS));
        assert!(host.tick_caret_blink(1000 + CARET_BLINK_MS));
        let _ = host.set_window_focused(false, 2000);
        assert_eq!(host.caret_blink_delay_ms(2000), None);
        assert!(
            host.take_ime_ops()
                .contains(&ImeHostOp::SetImeAllowed(false))
        );
        let _ = host.set_window_focused(true, 3000);
        assert_eq!(host.caret_blink_delay_ms(3000), Some(CARET_BLINK_MS));
    }

    #[test]
    fn multi_modifier_shortcuts_and_soft_wrap_arrows_respect_menus() {
        let m = FixedMeasurer(10.0);
        let mut host = TextInputHost::new();
        let frame = frame_with_anchors(
            vec![DomAnchor::composer(
                "vf-composer",
                Rect::new(40.0, 700.0, 65.0, 66.0),
                true,
            )],
            "hello world rust",
        );
        let _ = host.sync_frame(&frame, ("s1", "main"), 100);

        let opt_cmd_b = host.handle_key_down(
            "b",
            Some("b"),
            KeyMods {
                mod_primary: true,
                ctrl: false,
                alt: true,
                shift: false,
            },
            false,
            false,
            false,
            &m,
            110,
        );
        assert!(!opt_cmd_b.consumed && opt_cmd_b.route_to_app);

        let opt_enter = host.handle_key_down(
            "Enter",
            None,
            KeyMods {
                mod_primary: false,
                ctrl: false,
                alt: true,
                shift: false,
            },
            false,
            false,
            false,
            &m,
            115,
        );
        assert!(!opt_enter.consumed && opt_enter.route_to_app);

        let before = host.composer.cursor;
        let menu_up = host.handle_key_down(
            "ArrowUp",
            None,
            KeyMods::default(),
            false,
            true,
            false,
            &m,
            120,
        );
        assert!(menu_up.consumed);
        assert_eq!(host.composer.cursor, before);

        let free_up = host.handle_key_down(
            "ArrowUp",
            None,
            KeyMods::default(),
            false,
            false,
            false,
            &m,
            125,
        );
        assert!(free_up.consumed);
        assert!(host.composer.cursor < before);
        assert!(matches!(
            free_up.ui_events.first(),
            Some(UiEvent::ComposerKeyDown { inner: true, .. })
        ));
    }

    #[test]
    fn cross_session_rename_cancels_previous_and_isolates_title() {
        let mut host = TextInputHost::new();
        let mut evs = Vec::new();
        host.begin_rename("s-a".to_owned(), &mut evs);
        let rename_a = DomAnchor::ephemeral_input(
            "vf-session-title",
            "session-title",
            Rect::new(20.0, 60.0, 200.0, 28.0),
            "Title",
            "Alpha",
        );
        let _ = host.sync_frame(
            &frame_with_anchors(vec![rename_a], ""),
            ("s-a", "main"),
            100,
        );
        let _ = host.handle_ime_commit(" edited".to_owned(), 110);

        host.begin_rename("s-b".to_owned(), &mut evs);
        assert!(evs.contains(&UiEvent::SessionTitleEdited {
            session_uid: "s-a".to_owned(),
            title: None,
        }));
        let rename_b = DomAnchor::ephemeral_input(
            "vf-session-title",
            "session-title",
            Rect::new(20.0, 100.0, 200.0, 28.0),
            "Title",
            "Beta",
        );
        let _ = host.sync_frame(
            &frame_with_anchors(vec![rename_b], ""),
            ("s-b", "main"),
            120,
        );
        assert_eq!(
            host.ephemeral.as_ref().map(|e| e.editor.text.as_str()),
            Some("Beta")
        );
    }

    #[test]
    fn pointer_click_outside_blurs_composer_and_surface_click_returns_entrypoint() {
        let m = FixedMeasurer(8.0);
        let mut host = TextInputHost::new();
        let comp = DomAnchor::composer("vf-composer", Rect::new(40.0, 700.0, 600.0, 44.0), true);
        let surf = DomAnchor::surface(
            "s1",
            "demo",
            "/plugins/demo/surfaces/index.html",
            Rect::new(40.0, 100.0, 300.0, 200.0),
            false,
        );
        let frame = frame_with_anchors(vec![comp, surf], "hi");
        let _ = host.sync_frame(&frame, ("s1", "main"), 100);
        assert_eq!(host.cursor_at(60.0, 710.0), Some(CursorKind::Text));
        assert_eq!(host.cursor_at(60.0, 150.0), Some(CursorKind::Pointer));

        let hit_surf = host.handle_pointer_down(60.0, 150.0, 1, false, &m, 110);
        assert!(hit_surf.consumed);
        assert_eq!(
            hit_surf.open_surface.as_deref(),
            Some("/plugins/demo/surfaces/index.html")
        );
        assert_eq!(host.focus, FocusTarget::None);

        let _ = host.sync_frame(&frame, ("s1", "main"), 120);
        assert_eq!(host.focus, FocusTarget::None);
    }
}
