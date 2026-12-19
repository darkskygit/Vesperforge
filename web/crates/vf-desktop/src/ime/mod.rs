//! Native text input host managing DomAnchor focus, CJK IME contracts, caret blink, and overlays.

use vf_gpui::anchor::DomAnchorKind;
use vf_gpui::input::CursorKind;
use vf_gpui::layout::Rect;
use vf_gpui::scene::DrawCommand;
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
    /// The draft has more lines than the slot shows. Until then the slot never scrolls.
    scrolls: bool,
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

    /// Commits any active IME preedit in place, syncs text events, and optionally resets OS IME state.
    fn flush_active_preedit(&mut self, events: &mut Vec<UiEvent>, reset_os_ime: bool) -> bool {
        let raw = match self.active_editor().and_then(|ed| ed.preedit.as_ref()) {
            Some(pre) => pre.text.clone(),
            None => return false,
        };
        if let Some(ed) = self.active_editor_mut() {
            let _ = ed.commit_preedit(&raw);
        }
        self.emit_text_sync(events, false);
        self.visual_dirty = true;
        self.last_ime_area = None;
        if reset_os_ime && self.ime_allowed {
            self.pending_ops.push(ImeHostOp::ResetIme);
        }
        true
    }

    pub fn sync_frame(
        &mut self,
        frame: &RenderedAppFrame,
        draft_key: (&str, &str),
        now_ms: u64,
    ) -> Vec<UiEvent> {
        let mut events = Vec::new();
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
            if self.focus == FocusTarget::Composer && self.composer.is_composing() {
                let mut stale = Vec::new();
                let _ = self.flush_active_preedit(&mut stale, !self.security_dialog_open);
                events.push(UiEvent::ComposerComposition { active: false });
            }
            self.last_draft_key = Some((draft_key.0.to_owned(), draft_key.1.to_owned()));
            self.composer.reset_for_session(&frame.composer_text);
            self.visual_dirty = true;
            self.last_ime_area = None;
        }
        if self.security_dialog_open && self.is_composing() {
            let _ = self.flush_active_preedit(&mut events, false);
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
                scrolls: frame.composer_scrolls,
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
                scrolls: true,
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
        if self.focus == FocusTarget::Ephemeral {
            let _ = self.flush_active_preedit(events, false);
        }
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
        let _ = self.flush_active_preedit(events, false);
        if prev == FocusTarget::Composer {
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
            let _ = self.flush_active_preedit(&mut events, false);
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

    pub fn handle_ime_disabled(&mut self, now_ms: u64) -> Vec<UiEvent> {
        let mut evs = Vec::new();
        if self.flush_active_preedit(&mut evs, false) {
            self.touch_caret(now_ms);
        }
        evs
    }

    pub fn flush_composing(&mut self, now_ms: u64) -> Vec<UiEvent> {
        let mut evs = Vec::new();
        if self.flush_active_preedit(&mut evs, true) {
            self.touch_caret(now_ms);
        }
        evs
    }

    pub fn undo_active(&mut self, now_ms: u64) -> Vec<UiEvent> {
        let mut evs = Vec::new();
        if !self.has_active_input() {
            return evs;
        }
        let flushed = self.flush_active_preedit(&mut evs, true);
        if self.active_editor_mut().is_some_and(TextEditState::undo) {
            self.emit_text_sync(&mut evs, false);
            self.touch_caret(now_ms);
        } else if flushed {
            self.touch_caret(now_ms);
        }
        evs
    }

    pub fn redo_active(&mut self, now_ms: u64) -> Vec<UiEvent> {
        let mut evs = Vec::new();
        if !self.has_active_input() {
            return evs;
        }
        let flushed = self.flush_active_preedit(&mut evs, true);
        if self.active_editor_mut().is_some_and(TextEditState::redo) {
            self.emit_text_sync(&mut evs, false);
            self.touch_caret(now_ms);
        } else if flushed {
            self.touch_caret(now_ms);
        }
        evs
    }

    pub fn select_all_active(&mut self, now_ms: u64) -> Vec<UiEvent> {
        let mut evs = Vec::new();
        if !self.has_active_input() {
            return evs;
        }
        let _ = self.flush_active_preedit(&mut evs, true);
        if let Some(ed) = self.active_editor_mut() {
            ed.select_all();
            self.refresh_blink(now_ms, true);
            self.visual_dirty = true;
        }
        evs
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
        if !self.has_active_input() {
            return None;
        }
        let mut evs = Vec::new();
        let flushed = self.flush_active_preedit(&mut evs, true);
        if let Some(selected) = self.copy_active_selection() {
            if self
                .active_editor_mut()
                .is_some_and(TextEditState::delete_backward)
            {
                self.emit_text_sync(&mut evs, false);
                self.touch_caret(now_ms);
            }
            Some((selected, evs))
        } else if flushed {
            self.touch_caret(now_ms);
            Some((String::new(), evs))
        } else {
            None
        }
    }

    pub fn paste_text(&mut self, text: &str, now_ms: u64) -> Vec<UiEvent> {
        if text.is_empty() || !self.has_active_input() {
            return Vec::new();
        }
        let mut evs = Vec::new();
        let flushed = self.flush_active_preedit(&mut evs, true);
        if self
            .active_editor_mut()
            .is_some_and(|ed| ed.insert_text(text))
        {
            self.emit_text_sync(&mut evs, false);
            self.touch_caret(now_ms);
        } else if flushed {
            self.touch_caret(now_ms);
        }
        evs
    }

    pub fn insert_composer_token(&mut self, token: &str, now_ms: u64) -> Vec<UiEvent> {
        if token.is_empty() {
            return Vec::new();
        }
        let mut evs = self.focus_composer(false, now_ms);
        let flushed = self.flush_active_preedit(&mut evs, true);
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
        } else if flushed {
            self.touch_caret(now_ms);
        }
        evs
    }

    pub fn set_workspace_editor_text(&mut self, path: &str, now_ms: u64) -> Vec<UiEvent> {
        let mut evs = Vec::new();
        if self
            .ephemeral
            .as_ref()
            .is_some_and(|eph| eph.purpose == "workspace" && !eph.geom.inert)
        {
            let _ = self.flush_active_preedit(&mut evs, true);
            if let Some(eph) = &mut self.ephemeral {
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
        }
        evs
    }

    #[allow(clippy::too_many_arguments)]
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
            let _ = self.flush_active_preedit(&mut out.ui_events, true);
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
        if self.ephemeral.as_ref().is_some_and(|e| !e.geom.inert) {
            if self.focus == FocusTarget::Ephemeral {
                let _ = self.flush_active_preedit(&mut out.ui_events, false);
            }
            if let Some(e) = &self.ephemeral {
                if e.purpose == "session-title" {
                    self.finish_rename(true, &mut out.ui_events);
                } else {
                    out.ui_events.push(UiEvent::EphemeralBlur {
                        id: e.id.clone(),
                        purpose: e.purpose.clone(),
                    });
                }
            }
        }
        if let Some(g) = self.composer_geom
            && !g.inert
            && rect_contains(offset_rect(g.clip.unwrap_or(g.rect), g.offset_y), x, y)
        {
            self.composer_blurred = false;
            self.switch_focus(FocusTarget::Composer, now_ms, &mut out.ui_events);
            let _ = self.flush_active_preedit(&mut out.ui_events, true);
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
            && g.scrolls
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

mod key;
mod paint;
use paint::{offset_rect, rect_contains};

#[cfg(test)]
mod tests;
