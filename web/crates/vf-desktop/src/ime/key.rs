use vf_gpui::text::TextMeasurer;
use vf_web::app::UiEvent;

use crate::editor::TextEditState;

use super::{FocusTarget, KeyMods, KeyOutcome, TextInputHost};

impl TextInputHost {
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
}
