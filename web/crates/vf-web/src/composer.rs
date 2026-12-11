use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use vf_gpui::anchor::DomAnchor;
use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder};
use vf_gpui::text::{TextMeasurer, TypeStep, truncate_middle, type_metrics};
use vf_gpui::theme::{ThemeMode, ThemeTokenStore};

use crate::state::ClientState;

/// Attachment upload lifecycle state displayed as 64 px tiles in the Composer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum AttachmentUploadState {
    Uploading { progress_pct: u8 },
    Ready { recipe_hash: String },
    Failed { message: String },
}

/// File or image attachment bound to a branch draft.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DraftAttachment {
    pub id: String,
    pub name: String,
    pub mime: String,
    pub byte_len: u64,
    pub state: AttachmentUploadState,
}

/// Per-branch composer draft preserved across branch switches and layout changes.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchDraft {
    pub text: String,
    #[serde(default)]
    pub attachments: Vec<DraftAttachment>,
    #[serde(default)]
    pub queued_text: Option<String>,
    #[serde(default)]
    pub retry_op_id: Option<String>,
    #[serde(default)]
    pub retry_head_node_id: Option<Option<i64>>,
}

/// In-flight prompt submission preserved until the server acknowledges or rejects it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingPromptSend {
    pub session_uid: String,
    pub branch_id: String,
    pub head_node_id: Option<i64>,
    pub draft: BranchDraft,
    pub op_id: String,
}

/// Built-in slash command entry offered in the `/` popover.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlashCommandItem {
    pub command: &'static str,
    pub description: &'static str,
}

pub const BUILTIN_SLASH_COMMANDS: &[SlashCommandItem] = &[
    SlashCommandItem {
        command: "/tree",
        description: "Focus the branch tree panel",
    },
    SlashCommandItem {
        command: "/fork",
        description: "Fork a new branch at the active head",
    },
    SlashCommandItem {
        command: "/safe",
        description: "Toggle Safe mode",
    },
    SlashCommandItem {
        command: "/recovery",
        description: "Open the zero-Wasm recovery page",
    },
    SlashCommandItem {
        command: "/clear",
        description: "Clear the current composer draft",
    },
];

/// Outcome of handling a DOM `<textarea>` keydown inside the Composer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComposerKeyOutcome {
    IgnoreIme,
    InsertNewline,
    Submit,
    CompleteSlash(String),
    RunSlash(String),
    CloseSlashMenu,
    InterruptOrBlur,
    EditLastUserMessage,
    PassThrough,
}

/// State machine for the GPUI-positioned native DOM `<textarea>` Composer.
#[derive(Clone, Debug)]
pub struct ComposerState {
    pub drafts: BTreeMap<(String, String), BranchDraft>,
    pub pending_sends: BTreeMap<String, PendingPromptSend>,
    /// Failed drafts kept while the user already typed a newer draft on the same branch. Each one
    /// keeps its retry identity and returns to the composer when the newer draft is sent.
    pub stashed_failures: Vec<PendingPromptSend>,
    pub is_composing: bool,
    pub slash_menu_open: bool,
    pub slash_selected: usize,
    pub available_models: Vec<String>,
    pub selected_model: String,
    pub focused: bool,
    pub drop_target_active: bool,
    pub model_menu_open: bool,
}

impl Default for ComposerState {
    fn default() -> Self {
        Self::new()
    }
}

impl ComposerState {
    pub fn new() -> Self {
        Self {
            drafts: BTreeMap::new(),
            pending_sends: BTreeMap::new(),
            stashed_failures: Vec::new(),
            is_composing: false,
            slash_menu_open: false,
            slash_selected: 0,
            available_models: vec!["default".to_owned()],
            selected_model: "default".to_owned(),
            focused: false,
            drop_target_active: false,
            model_menu_open: false,
        }
    }

    pub fn draft_for(&self, session_uid: &str, branch_id: &str) -> BranchDraft {
        self.drafts
            .get(&(session_uid.to_owned(), branch_id.to_owned()))
            .cloned()
            .unwrap_or_default()
    }

    pub fn set_draft_text(&mut self, session_uid: &str, branch_id: &str, text: String) {
        let entry = self
            .drafts
            .entry((session_uid.to_owned(), branch_id.to_owned()))
            .or_default();
        self.slash_menu_open = text.starts_with('/') && !text.contains('\n') && !text.contains(' ');
        if !self.slash_menu_open {
            self.slash_selected = 0;
        }
        if entry.text != text {
            entry.retry_op_id = None;
            entry.retry_head_node_id = None;
        }
        entry.text = text;
    }

    pub fn add_attachment(&mut self, session_uid: &str, branch_id: &str, att: DraftAttachment) {
        let entry = self
            .drafts
            .entry((session_uid.to_owned(), branch_id.to_owned()))
            .or_default();
        entry.retry_op_id = None;
        entry.retry_head_node_id = None;
        entry.attachments.push(att);
    }

    pub fn update_attachment_state(
        &mut self,
        session_uid: &str,
        branch_id: &str,
        attachment_id: &str,
        state: AttachmentUploadState,
    ) {
        if let Some(draft) = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))
            && let Some(att) = draft.attachments.iter_mut().find(|a| a.id == attachment_id)
        {
            att.state = state;
        }
    }

    pub fn remove_attachment(&mut self, session_uid: &str, branch_id: &str, attachment_id: &str) {
        if let Some(draft) = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))
        {
            let before = draft.attachments.len();
            draft.attachments.retain(|a| a.id != attachment_id);
            if draft.attachments.len() != before {
                draft.retry_op_id = None;
                draft.retry_head_node_id = None;
            }
        }
    }

    pub fn clear_draft(&mut self, session_uid: &str, branch_id: &str) {
        self.drafts
            .remove(&(session_uid.to_owned(), branch_id.to_owned()));
        self.slash_menu_open = false;
        self.slash_selected = 0;
    }

    /// Moves the active branch draft into `pending_sends` while a prompt request is in flight.
    pub fn begin_pending_send(
        &mut self,
        session_uid: &str,
        branch_id: &str,
        head_node_id: Option<i64>,
        op_id: String,
        mut draft: BranchDraft,
    ) {
        draft.retry_op_id = None;
        draft.retry_head_node_id = None;
        self.clear_draft(session_uid, branch_id);
        self.restore_stashed(session_uid, branch_id);
        self.pending_sends.insert(
            op_id.clone(),
            PendingPromptSend {
                session_uid: session_uid.to_owned(),
                branch_id: branch_id.to_owned(),
                head_node_id,
                draft,
                op_id,
            },
        );
    }

    /// Discards the buffered draft after the server accepts the prompt command.
    pub fn finish_pending_send(&mut self, op_id: &str) -> Option<PendingPromptSend> {
        self.pending_sends.remove(op_id)
    }

    /// Restores the failed draft with its optional retry identity. When the user already typed a
    /// newer draft, the failed one is stashed with its identity instead of being dropped, and it
    /// returns to the composer once the newer draft is sent. Returns whether it is in the composer.
    pub fn fail_pending_send(&mut self, op_id: &str, retry_same_op: bool) -> bool {
        let Some(mut pending) = self.pending_sends.remove(op_id) else {
            return false;
        };
        if retry_same_op {
            pending.draft.retry_op_id = Some(pending.op_id.clone());
            pending.draft.retry_head_node_id = Some(pending.head_node_id);
        } else {
            pending.draft.retry_op_id = None;
            pending.draft.retry_head_node_id = None;
        }
        let key = (pending.session_uid.clone(), pending.branch_id.clone());
        let occupied = self
            .drafts
            .get(&key)
            .is_some_and(|d| !d.text.is_empty() || !d.attachments.is_empty());
        if occupied {
            self.stashed_failures.push(pending);
            return false;
        }
        self.drafts.insert(key, pending.draft);
        true
    }

    /// Moves the oldest stashed failed draft of a branch back into an empty composer.
    pub fn restore_stashed(&mut self, session_uid: &str, branch_id: &str) -> bool {
        let key = (session_uid.to_owned(), branch_id.to_owned());
        if self
            .drafts
            .get(&key)
            .is_some_and(|d| !d.text.is_empty() || !d.attachments.is_empty())
        {
            return false;
        }
        let Some(pos) = self
            .stashed_failures
            .iter()
            .position(|p| p.session_uid == session_uid && p.branch_id == branch_id)
        else {
            return false;
        };
        let stashed = self.stashed_failures.remove(pos);
        self.drafts.insert(key, stashed.draft);
        true
    }

    /// Number of failed drafts waiting behind the current draft of a branch.
    pub fn stashed_count(&self, session_uid: &str, branch_id: &str) -> usize {
        self.stashed_failures
            .iter()
            .filter(|p| p.session_uid == session_uid && p.branch_id == branch_id)
            .count()
    }

    pub fn pending_uploads_count(&self, session_uid: &str, branch_id: &str) -> usize {
        self.drafts
            .get(&(session_uid.to_owned(), branch_id.to_owned()))
            .map_or(0, |d| {
                d.attachments
                    .iter()
                    .filter(|a| matches!(a.state, AttachmentUploadState::Uploading { .. }))
                    .count()
            })
    }

    pub fn can_send(&self, session_uid: &str, branch_id: &str, offline: bool) -> bool {
        if offline {
            return false;
        }
        let Some(d) = self
            .drafts
            .get(&(session_uid.to_owned(), branch_id.to_owned()))
        else {
            return false;
        };
        let has_ready_att = d
            .attachments
            .iter()
            .any(|a| matches!(a.state, AttachmentUploadState::Ready { .. }));
        let has_pending = d
            .attachments
            .iter()
            .any(|a| matches!(a.state, AttachmentUploadState::Uploading { .. }));
        !has_pending && (!d.text.trim().is_empty() || has_ready_att)
    }

    pub fn filtered_slash_commands(&self, text: &str) -> Vec<&'static SlashCommandItem> {
        let query = text.trim();
        BUILTIN_SLASH_COMMANDS
            .iter()
            .filter(|cmd| query.is_empty() || cmd.command.starts_with(query))
            .take(8)
            .collect()
    }

    /// Processes a keydown event with strict CJK IME (`is_composing || key_code == 229`) guarding.
    pub fn handle_key_down(
        &mut self,
        session_uid: &str,
        branch_id: &str,
        key: &str,
        shift: bool,
        key_code: u32,
        dom_is_composing: bool,
    ) -> ComposerKeyOutcome {
        if self.is_composing || dom_is_composing || key_code == 229 {
            return ComposerKeyOutcome::IgnoreIme;
        }

        let current_text = self.draft_for(session_uid, branch_id).text;
        if self.slash_menu_open {
            let matches = self.filtered_slash_commands(&current_text);
            match key {
                "ArrowDown" if !matches.is_empty() => {
                    self.slash_selected = (self.slash_selected + 1) % matches.len();
                    return ComposerKeyOutcome::PassThrough;
                }
                "ArrowUp" if !matches.is_empty() => {
                    self.slash_selected = self
                        .slash_selected
                        .checked_sub(1)
                        .unwrap_or_else(|| matches.len().saturating_sub(1));
                    return ComposerKeyOutcome::PassThrough;
                }
                "Tab" => {
                    if let Some(item) = matches.get(self.slash_selected).or_else(|| matches.first())
                    {
                        let cmd = item.command.to_owned();
                        self.set_draft_text(session_uid, branch_id, cmd.clone());
                        self.slash_menu_open = false;
                        return ComposerKeyOutcome::CompleteSlash(cmd);
                    }
                }
                "Enter" if !shift => {
                    if let Some(item) = matches.get(self.slash_selected).or_else(|| matches.first())
                    {
                        self.slash_menu_open = false;
                        return ComposerKeyOutcome::RunSlash(item.command.to_owned());
                    }
                }
                "Escape" => {
                    self.slash_menu_open = false;
                    return ComposerKeyOutcome::CloseSlashMenu;
                }
                _ => {}
            }
        }

        match key {
            "Enter" if shift => ComposerKeyOutcome::InsertNewline,
            "Enter" => ComposerKeyOutcome::Submit,
            "Escape" => ComposerKeyOutcome::InterruptOrBlur,
            "ArrowUp" if current_text.is_empty() => ComposerKeyOutcome::EditLastUserMessage,
            _ => ComposerKeyOutcome::PassThrough,
        }
    }

    /// Computes total height of the Composer frame including attachments and 32px footer.
    pub fn total_height(
        &self,
        session_uid: &str,
        branch_id: &str,
        stage_h: f32,
        text_width: f32,
        measurer: &dyn TextMeasurer,
        text_base: f32,
    ) -> f32 {
        let draft = self.draft_for(session_uid, branch_id);
        let tm = type_metrics(text_base, TypeStep::Base);
        let wrapped = if draft.text.is_empty() {
            1
        } else {
            measurer
                .wrap_lines(&draft.text, text_width.max(120.0), tm.size, false)
                .len()
        };
        let line_count = wrapped.max(3) as f32;
        let max_ta = (stage_h * 0.4).max(60.0);
        let textarea_h = (line_count * tm.line_height + 16.0).clamp(60.0, max_ta);
        let att_h = if draft.attachments.is_empty() {
            0.0
        } else {
            76.0
        };
        textarea_h + att_h + 32.0
    }
}

/// Renders the GPUI Composer frame, attachment row, footer, and DOM `<textarea>` anchor.
#[allow(clippy::too_many_arguments)]
pub fn render_composer(
    composer: &ComposerState,
    state: &ClientState,
    bounds: Rect,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    offline: bool,
    approval_open: bool,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let sm_tm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs_tm = type_metrics(geom.text_base, TypeStep::Xs);
    let base_tm = type_metrics(geom.text_base, TypeStep::Base);

    let session_uid = state.session.as_ref().map_or("", |s| s.uid.as_str());
    let branch_id = state.active_branch_id().unwrap_or("main");
    let draft = composer.draft_for(session_uid, branch_id);

    scene.fill_rect(bounds, theme.color(mode, "background"), geom.radius_lg());
    if composer.focused && !approval_open {
        let ring = theme.color(mode, "ring");
        scene.stroke_rect(
            Rect::new(
                bounds.x - 2.0,
                bounds.y - 2.0,
                bounds.w + 4.0,
                bounds.h + 4.0,
            ),
            ring.with_alpha(0.25),
            3.0,
            geom.radius_lg() + 2.0,
            false,
        );
        scene.stroke_rect(bounds, ring, 1.0, geom.radius_lg(), false);
    } else {
        scene.stroke_rect(
            bounds,
            theme.color(mode, "input"),
            1.0,
            geom.radius_lg(),
            false,
        );
    }

    let mut cursor_y = bounds.y + u;
    if !draft.attachments.is_empty() {
        let mut ax = bounds.x + 3.0 * u;
        for att in &draft.attachments {
            let tile = Rect::new(ax, cursor_y, 64.0, 64.0);
            scene.fill_rect(tile, theme.color(mode, "card"), geom.radius);
            scene.stroke_rect(tile, theme.color(mode, "border"), 1.0, geom.radius, false);
            let label = truncate_middle(&att.name, 9);
            scene.text(
                tile.x + 4.0,
                tile.y + 8.0,
                label,
                theme.color(mode, "foreground"),
                xs_tm.size,
                xs_tm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(56.0),
            );
            let status_txt = match &att.state {
                AttachmentUploadState::Uploading { progress_pct } => format!("{progress_pct}%"),
                AttachmentUploadState::Ready { .. } => "ready".to_owned(),
                AttachmentUploadState::Failed { .. } => "Retry".to_owned(),
            };
            let status_col = match &att.state {
                AttachmentUploadState::Uploading { .. } => theme.color(mode, "status-running"),
                AttachmentUploadState::Ready { .. } => theme.color(mode, "muted-foreground"),
                AttachmentUploadState::Failed { .. } => theme.color(mode, "status-error"),
            };
            scene.text(
                tile.x + 4.0,
                tile.y + 42.0,
                status_txt,
                status_col,
                xs_tm.size,
                xs_tm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(56.0),
            );
            let close_rect = Rect::new(tile.x + tile.w - 16.0, tile.y + 2.0, 14.0, 14.0);
            scene.text(
                close_rect.x + 2.0,
                close_rect.y,
                "x",
                theme.color(mode, "muted-foreground"),
                xs_tm.size,
                14.0,
                true,
                FontWeight::Semibold,
                false,
                Some(12.0),
            );
            scene.push_hit(HitRegion {
                id: format!("composer:remove_attachment:{}", att.id),
                rect: close_rect,
                cursor: CursorKind::Pointer,
                action: "composer:remove_attachment".to_owned(),
                payload: att.id.clone(),
            });
            ax += 64.0 + 2.0 * u;
        }
        cursor_y += 72.0;
    }

    let footer_h = 32.0;
    let textarea_h = (bounds.y + bounds.h - footer_h - cursor_y).max(40.0);
    let ta_rect = Rect::new(
        bounds.x + 3.0 * u,
        cursor_y + u,
        (bounds.w - 6.0 * u).max(0.0),
        (textarea_h - 2.0 * u).max(24.0),
    );
    scene.push_anchor(DomAnchor::composer(
        "vf-composer",
        ta_rect,
        !approval_open && bounds.w > 80.0,
    ));

    let footer = Rect::new(bounds.x, bounds.y + bounds.h - footer_h, bounds.w, footer_h);
    scene.line(
        footer.x + u,
        footer.y,
        footer.x + footer.w - u,
        footer.y,
        theme.color(mode, "border"),
        1.0,
    );

    let branch_name = state.active_branch().map_or(branch_id, |b| b.name.as_str());
    let head_id = state.active_branch().and_then(|b| b.head_node_id);
    let head_label = if let Some(hid) = head_id
        && let Some(node) = state.nodes.get(&hid)
    {
        format!(
            "[b] {branch_name}  from \"{}\"",
            truncate_middle(&node.body, 28)
        )
    } else {
        format!("[b] {branch_name}")
    };
    scene.text(
        footer.x + 3.0 * u,
        footer.y + 7.0,
        head_label,
        theme.color(mode, "primary"),
        sm_tm.size,
        sm_tm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some((footer.w * 0.45).max(80.0)),
    );

    let run_active = state
        .active_runs
        .get(branch_id)
        .is_some_and(|r| r.phase == vf_harness_proto::events::RunPhase::Running);
    let pending_uploads = composer.pending_uploads_count(session_uid, branch_id);

    let (btn_label, btn_fill, btn_fg, btn_action) = if run_active {
        (
            "Stop  Esc".to_owned(),
            theme.color(mode, "destructive"),
            theme.color(mode, "destructive-foreground"),
            "composer:stop",
        )
    } else if pending_uploads > 0 {
        (
            format!("Uploading {pending_uploads}"),
            theme.color(mode, "secondary"),
            theme.color(mode, "muted-foreground"),
            "composer:noop",
        )
    } else if composer.can_send(session_uid, branch_id, offline) {
        (
            "Send  Enter".to_owned(),
            theme.color(mode, "primary"),
            theme.color(mode, "primary-foreground"),
            "composer:send",
        )
    } else {
        (
            "Send  Enter".to_owned(),
            theme.color(mode, "secondary"),
            theme.color(mode, "muted-foreground"),
            "composer:noop",
        )
    };

    let btn_w = (measurer.measure_width(&btn_label, base_tm.size, false) + 5.0 * u).max(76.0);
    let btn_rect = Rect::new(
        footer.x + footer.w - btn_w - 2.0 * u,
        footer.y + 4.0,
        btn_w,
        24.0,
    );
    scene.fill_rect(btn_rect, btn_fill, geom.radius);
    scene.text(
        btn_rect.x + 2.5 * u,
        btn_rect.y + 2.0,
        btn_label,
        btn_fg,
        sm_tm.size,
        sm_tm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(btn_w),
    );
    if btn_action != "composer:noop" {
        scene.push_hit(HitRegion {
            id: "composer:primary_btn".to_owned(),
            rect: btn_rect,
            cursor: CursorKind::Pointer,
            action: btn_action.to_owned(),
            payload: String::new(),
        });
    }

    let model_label = format!("{} v", composer.selected_model);
    let model_w = measurer.measure_width(&model_label, sm_tm.size, false) + 3.0 * u;
    let model_rect = Rect::new(
        btn_rect.x - model_w - 2.0 * u,
        footer.y + 4.0,
        model_w,
        24.0,
    );
    scene.text(
        model_rect.x + u,
        model_rect.y + 3.0,
        model_label,
        theme.color(mode, "muted-foreground"),
        sm_tm.size,
        sm_tm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(model_w),
    );
    scene.push_hit(HitRegion {
        id: "composer:model_menu".to_owned(),
        rect: model_rect,
        cursor: CursorKind::Pointer,
        action: "composer:toggle_model_menu".to_owned(),
        payload: String::new(),
    });

    if offline {
        scene.text(
            footer.x + footer.w * 0.48,
            footer.y + 7.0,
            "Offline. Your draft is kept.",
            theme.color(mode, "status-warning"),
            xs_tm.size,
            xs_tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(160.0),
        );
    }

    if composer.slash_menu_open {
        let cmds = composer.filtered_slash_commands(&draft.text);
        if !cmds.is_empty() {
            let menu_h = (cmds.len() as f32) * 28.0 + 8.0;
            let menu_rect = Rect::new(bounds.x, bounds.y - menu_h - u, bounds.w.min(420.0), menu_h);
            scene.fill_rect(menu_rect, theme.color(mode, "popover"), geom.radius_lg());
            scene.stroke_rect(
                menu_rect,
                theme.color(mode, "border"),
                1.0,
                geom.radius_lg(),
                false,
            );
            for (idx, item) in cmds.iter().enumerate() {
                let row = Rect::new(
                    menu_rect.x + 4.0,
                    menu_rect.y + 4.0 + (idx as f32) * 28.0,
                    menu_rect.w - 8.0,
                    28.0,
                );
                if idx == composer.slash_selected {
                    scene.fill_rect(row, theme.color(mode, "accent"), geom.radius_sm());
                }
                scene.text(
                    row.x + 2.0 * u,
                    row.y + 4.0,
                    format!("{}  {}", item.command, item.description),
                    theme.color(mode, "popover-foreground"),
                    sm_tm.size,
                    sm_tm.line_height,
                    false,
                    FontWeight::Regular,
                    false,
                    Some((row.w - 4.0 * u).max(0.0)),
                );
                scene.push_hit(HitRegion {
                    id: format!("slash:{}", item.command),
                    rect: row,
                    cursor: CursorKind::Pointer,
                    action: "composer:run_slash".to_owned(),
                    payload: item.command.to_owned(),
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ime_composition_and_keycode_229_never_submit_on_enter() {
        let mut comp = ComposerState::new();
        comp.set_draft_text("s1", "main", "nihao".to_owned());

        assert_eq!(
            comp.handle_key_down("s1", "main", "Enter", false, 229, false),
            ComposerKeyOutcome::IgnoreIme
        );
        comp.is_composing = true;
        assert_eq!(
            comp.handle_key_down("s1", "main", "Enter", false, 13, true),
            ComposerKeyOutcome::IgnoreIme
        );
        comp.is_composing = false;
        assert_eq!(
            comp.handle_key_down("s1", "main", "Enter", true, 13, false),
            ComposerKeyOutcome::InsertNewline
        );
        assert_eq!(
            comp.handle_key_down("s1", "main", "Enter", false, 13, false),
            ComposerKeyOutcome::Submit
        );
    }

    #[test]
    fn drafts_persist_independently_across_branches() {
        let mut comp = ComposerState::new();
        comp.set_draft_text("s1", "main", "draft on main".to_owned());
        comp.set_draft_text("s1", "fix-timeout", "draft on fix".to_owned());

        assert_eq!(comp.draft_for("s1", "main").text, "draft on main");
        assert_eq!(comp.draft_for("s1", "fix-timeout").text, "draft on fix");
    }

    #[test]
    fn failed_or_removed_attachments_never_deadlock_send() {
        let mut comp = ComposerState::new();
        comp.set_draft_text("s1", "main", "ship it".to_owned());
        comp.add_attachment(
            "s1",
            "main",
            DraftAttachment {
                id: "att-1".to_owned(),
                name: "shot.png".to_owned(),
                mime: "image/png".to_owned(),
                byte_len: 120,
                state: AttachmentUploadState::Uploading { progress_pct: 10 },
            },
        );
        assert!(!comp.can_send("s1", "main", false));

        comp.update_attachment_state(
            "s1",
            "main",
            "att-1",
            AttachmentUploadState::Failed {
                message: "network error".to_owned(),
            },
        );
        assert!(comp.can_send("s1", "main", false));

        comp.remove_attachment("s1", "main", "att-1");
        assert!(comp.draft_for("s1", "main").attachments.is_empty());
        assert!(comp.can_send("s1", "main", false));
    }

    #[test]
    fn pending_send_restores_draft_and_skips_when_user_edited_new_text() {
        let mut comp = ComposerState::new();
        comp.set_draft_text("s1", "main", "retry me".to_owned());
        comp.add_attachment(
            "s1",
            "main",
            DraftAttachment {
                id: "att-1".to_owned(),
                name: "log.txt".to_owned(),
                mime: "text/plain".to_owned(),
                byte_len: 42,
                state: AttachmentUploadState::Ready {
                    recipe_hash: "abcd".to_owned(),
                },
            },
        );
        let snap = comp.draft_for("s1", "main");
        comp.begin_pending_send("s1", "main", Some(7), "op-inst-1".to_owned(), snap);
        assert!(comp.draft_for("s1", "main").text.is_empty());
        assert!(comp.fail_pending_send("op-inst-1", true));
        let restored = comp.draft_for("s1", "main");
        assert_eq!(restored.text, "retry me");
        assert_eq!(restored.attachments.len(), 1);
        assert_eq!(restored.retry_op_id.as_deref(), Some("op-inst-1"));
        assert_eq!(restored.retry_head_node_id, Some(Some(7)));

        comp.set_draft_text("s1", "main", "edited text".to_owned());
        assert_eq!(comp.draft_for("s1", "main").retry_op_id, None);
        assert_eq!(comp.draft_for("s1", "main").retry_head_node_id, None);

        let second = comp.draft_for("s1", "main");
        comp.begin_pending_send("s1", "main", Some(8), "op-inst-2".to_owned(), second);
        comp.set_draft_text("s1", "main", "user typed new message".to_owned());
        assert!(!comp.fail_pending_send("op-inst-2", true));
        assert_eq!(comp.draft_for("s1", "main").text, "user typed new message");
        assert_eq!(comp.stashed_count("s1", "main"), 1);

        let third = comp.draft_for("s1", "main");
        comp.begin_pending_send("s1", "main", Some(9), "op-inst-3".to_owned(), third);
        let back = comp.draft_for("s1", "main");
        assert_eq!(back.text, "edited text");
        assert_eq!(back.retry_op_id.as_deref(), Some("op-inst-2"));
        assert_eq!(back.retry_head_node_id, Some(Some(8)));
        assert_eq!(comp.stashed_count("s1", "main"), 0);

        assert!(!comp.fail_pending_send("op-inst-3", false));
        assert_eq!(comp.stashed_count("s1", "main"), 1);
        comp.clear_draft("s1", "main");
        assert!(comp.restore_stashed("s1", "main"));
        let non_retry = comp.draft_for("s1", "main");
        assert_eq!(non_retry.text, "user typed new message");
        assert_eq!(non_retry.retry_op_id, None);
        assert_eq!(non_retry.retry_head_node_id, None);
    }
}
