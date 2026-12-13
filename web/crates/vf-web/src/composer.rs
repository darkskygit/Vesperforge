use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use vf_gpui::anchor::DomAnchor;
use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, GlassTier, IconId, SceneBuilder, SurfaceTier};
use vf_gpui::text::{TextMeasurer, TypeStep, truncate_middle, type_metrics};
use vf_gpui::theme::{ThemeMode, ThemeTokenStore};
use vf_harness_proto::events::RunPhase;

use crate::state::{ClientState, RunWait, SubmitKind};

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

/// Read-only record of a Steer already submitted to the kernel for the active run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SentSteerItem {
    pub op_id: String,
    pub text: String,
    /// True once the kernel acknowledged the steer into `steer_queue`.
    pub confirmed: bool,
}

/// In-page queued follow-up message waiting for the current run on this branch to finish.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueuedMessage {
    pub id: String,
    pub text: String,
    #[serde(default)]
    pub attachments: Vec<DraftAttachment>,
}

/// Active fork-and-edit target loaded into the composer draft.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForkEditTarget {
    /// The user node being edited.
    pub node_id: i64,
    /// Parent node to fork from (`None` for the first message in a session).
    pub parent_node_id: Option<i64>,
    /// Original body text of the user node.
    pub original_body: String,
}

/// Per-branch composer draft preserved across branch switches and layout changes.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchDraft {
    pub text: String,
    #[serde(default)]
    pub attachments: Vec<DraftAttachment>,
    /// Read-only steers submitted to the kernel for the active run on this branch.
    #[serde(default)]
    pub sent_steers: Vec<SentSteerItem>,
    /// In-page queued follow-ups waiting for the active run to finish successfully.
    #[serde(default)]
    pub queued: Vec<QueuedMessage>,
    /// True after the active run was cancelled or failed, or a queued send failed.
    #[serde(default)]
    pub queue_paused: bool,
    /// Queue item currently loaded into the draft for in-place editing.
    #[serde(default)]
    pub editing_queue_id: Option<String>,
    /// Active message fork-and-edit target (from bubble edit or empty-draft ArrowUp).
    #[serde(default)]
    pub editing_fork: Option<ForkEditTarget>,
    /// Where the last send of this draft went, kept after a transport failure so the retry is
    /// the same command and the kernel can deduplicate it. Any edit drops it.
    #[serde(default)]
    pub retry: Option<SendTarget>,
    #[serde(default)]
    pub expanded_slash: bool,
}

/// The command a send became: its kind, turn key, head and op.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SendTarget {
    pub kind: SubmitKind,
    pub turn_key: String,
    pub head_node_id: Option<i64>,
    pub op_id: String,
}

/// In-flight prompt submission preserved until the server acknowledges or rejects it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingPromptSend {
    pub session_uid: String,
    pub branch_id: String,
    pub target: SendTarget,
    pub draft: BranchDraft,
    /// Set when this send was popped from the in-page queue so a failure returns it to the front.
    pub from_queue: Option<QueuedMessage>,
}

/// Slash command entry offered in the `/` popover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlashCommandItem<'a> {
    pub command: &'a str,
    pub description: &'a str,
    pub action: &'a str,
}

pub const BUILTIN_SLASH_COMMANDS: &[SlashCommandItem<'static>] = &[
    SlashCommandItem {
        command: "/tree",
        description: "Focus the branch tree panel",
        action: "/tree",
    },
    SlashCommandItem {
        command: "/fork",
        description: "Fork a new branch at the active head",
        action: "/fork",
    },
    SlashCommandItem {
        command: "/safe",
        description: "Toggle Safe mode",
        action: "/safe",
    },
    SlashCommandItem {
        command: "/recovery",
        description: "Open the zero-Wasm recovery page",
        action: "/recovery",
    },
    SlashCommandItem {
        command: "/clear",
        description: "Clear the current composer draft",
        action: "/clear",
    },
    SlashCommandItem {
        command: "/new",
        description: "Start a new session",
        action: "/new",
    },
    SlashCommandItem {
        command: "/model",
        description: "Choose model and reasoning effort",
        action: "/model",
    },
    SlashCommandItem {
        command: "/rollback",
        description: "Roll back files to before the active turn",
        action: "/rollback",
    },
    SlashCommandItem {
        command: "/handoff",
        description: "Compact context into a handoff checkpoint",
        action: "/handoff",
    },
];

const SLASH_VISIBLE_ROWS: usize = 12;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectSlashCommand {
    pub label: String,
    pub description: String,
    pub action: String,
    pub template: Option<String>,
}

/// What a Composer send or primary seat action does for the current branch state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComposerRoute {
    /// Branch is idle: submitting starts a new turn with a fresh turn key.
    Prompt,
    /// Branch is running (or parked on an approval) with a known turn key: submitting steers it.
    Steer { turn_key: String },
    /// Driver parked waiting for a user reply: submitting steers with `resume_turn_key`.
    Reply { resume_turn_key: String },
    /// Parent run is parked waiting on a subtask branch: cannot send; seat offers Inspect + Stop.
    Inspect { branch: String },
    /// Active run cannot be steered (unknown turn key or unknown park): Stop only.
    StopOnly,
}

/// Chooses the single Composer action for `branch_id` from the committed run and wait state.
pub fn composer_route(state: &ClientState, branch_id: &str) -> ComposerRoute {
    let Some(run) = state.active_runs.get(branch_id) else {
        return ComposerRoute::Prompt;
    };
    match run.phase {
        RunPhase::Running => match state.run_turn_key(branch_id) {
            Some(key) if !key.is_empty() => ComposerRoute::Steer {
                turn_key: key.to_owned(),
            },
            _ => ComposerRoute::StopOnly,
        },
        RunPhase::Parked => match state.run_wait(branch_id) {
            Some(RunWait::User { resume_turn_key }) if !resume_turn_key.is_empty() => {
                ComposerRoute::Reply { resume_turn_key }
            }
            Some(RunWait::Join { branch }) => ComposerRoute::Inspect { branch },
            Some(RunWait::Approval) => match state.run_turn_key(branch_id) {
                Some(key) if !key.is_empty() => ComposerRoute::Steer {
                    turn_key: key.to_owned(),
                },
                _ => ComposerRoute::StopOnly,
            },
            _ => ComposerRoute::StopOnly,
        },
        _ => ComposerRoute::Prompt,
    }
}

/// Whether `branch_id` is actively running with a known `turn_key`, enabling `Queue` and `Steer now`.
pub fn can_queue(state: &ClientState, branch_id: &str) -> bool {
    state
        .active_runs
        .get(branch_id)
        .is_some_and(|r| r.phase == RunPhase::Running)
        && state.run_turn_key(branch_id).is_some_and(|k| !k.is_empty())
}

/// Placeholder text shown in the Composer textarea for the current branch state.
pub fn composer_placeholder(state: &ClientState, branch_id: &str) -> &'static str {
    match composer_route(state, branch_id) {
        ComposerRoute::Steer { .. } => "Steer or queue",
        ComposerRoute::Prompt
        | ComposerRoute::Reply { .. }
        | ComposerRoute::Inspect { .. }
        | ComposerRoute::StopOnly => "Ask, or type / for commands",
    }
}

/// Outcome of handling a DOM `<textarea>` keydown inside the Composer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComposerKeyOutcome {
    IgnoreIme,
    InsertNewline,
    Submit,
    CompleteSlash(String),
    RunSlash(String),
    CloseSlashMenu,
    MoveSlashSelection,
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
    pub(crate) project_commands: Vec<ProjectSlashCommand>,
    pub available_models: Vec<String>,
    pub selected_model: String,
    pub focused: bool,
    pub deny_and_steer_focused: bool,
    pub drop_target_active: bool,
    pub model_menu_open: bool,
    pub usage_popover_open: bool,
    next_queue_id: u64,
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
            project_commands: Vec::new(),
            available_models: vec!["default".to_owned()],
            selected_model: "default".to_owned(),
            focused: false,
            deny_and_steer_focused: false,
            drop_target_active: false,
            model_menu_open: false,
            usage_popover_open: false,
            next_queue_id: 1,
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
        if text.is_empty() {
            entry.expanded_slash = false;
        }
        self.slash_menu_open = !entry.expanded_slash
            && text.starts_with('/')
            && !text.chars().any(char::is_whitespace);
        if entry.text != text || !self.slash_menu_open {
            self.slash_selected = 0;
        }
        if entry.text != text {
            entry.retry = None;
            self.deny_and_steer_focused = false;
        }
        entry.text = text;
    }

    pub(crate) fn stage_slash_text(&mut self, session_uid: &str, branch_id: &str, text: String) {
        self.set_draft_text(session_uid, branch_id, text);
        if let Some(draft) = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))
        {
            draft.expanded_slash = true;
        }
        self.slash_completed();
    }

    pub(crate) fn slash_completed(&mut self) {
        self.slash_menu_open = false;
        self.slash_selected = 0;
    }

    pub fn begin_fork_edit(&mut self, session_uid: &str, branch_id: &str, target: ForkEditTarget) {
        let entry = self
            .drafts
            .entry((session_uid.to_owned(), branch_id.to_owned()))
            .or_default();
        entry.text = target.original_body.clone();
        entry.editing_fork = Some(target);
        entry.editing_queue_id = None;
        entry.retry = None;
        entry.expanded_slash = false;
        self.slash_completed();
        self.deny_and_steer_focused = false;
    }

    pub fn cancel_fork_edit(&mut self, session_uid: &str, branch_id: &str) -> bool {
        let Some(entry) = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))
        else {
            return false;
        };
        if entry.editing_fork.take().is_none() {
            return false;
        }
        entry.text.clear();
        entry.retry = None;
        entry.expanded_slash = false;
        self.slash_completed();
        true
    }

    pub fn clear_branch_draft(&mut self, session_uid: &str, branch_id: &str) {
        if let Some(entry) = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))
        {
            entry.text.clear();
            entry.attachments.clear();
            entry.editing_fork = None;
            entry.editing_queue_id = None;
            entry.retry = None;
            entry.expanded_slash = false;
        }
    }

    pub fn seed_branch_draft(
        &mut self,
        session_uid: &str,
        branch_id: &str,
        text: String,
        attachments: Vec<DraftAttachment>,
    ) {
        let entry = self
            .drafts
            .entry((session_uid.to_owned(), branch_id.to_owned()))
            .or_default();
        entry.text = text;
        entry.attachments = attachments;
        entry.editing_fork = None;
        entry.editing_queue_id = None;
        entry.retry = None;
        entry.expanded_slash = false;
    }

    pub(crate) fn scroll_slash(&mut self, session_uid: &str, branch_id: &str, delta: f32) {
        let text = self.draft_for(session_uid, branch_id).text;
        let last = self.filtered_slash_commands(&text).len().saturating_sub(1);
        if delta < 0.0 {
            self.slash_selected = self.slash_selected.saturating_sub(1);
        } else if delta > 0.0 {
            self.slash_selected = (self.slash_selected + 1).min(last);
        }
    }

    pub fn add_attachment(&mut self, session_uid: &str, branch_id: &str, att: DraftAttachment) {
        let entry = self
            .drafts
            .entry((session_uid.to_owned(), branch_id.to_owned()))
            .or_default();
        entry.retry = None;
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

    pub fn clear_attachments(&mut self, session_uid: &str, branch_id: &str) {
        if let Some(d) = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))
        {
            d.attachments.clear();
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
                draft.retry = None;
            }
        }
    }

    pub fn clear_draft(&mut self, session_uid: &str, branch_id: &str) {
        let key = (session_uid.to_owned(), branch_id.to_owned());
        let remove = if let Some(entry) = self.drafts.get_mut(&key) {
            entry.text.clear();
            entry.attachments.clear();
            entry.retry = None;
            entry.expanded_slash = false;
            entry.editing_queue_id = None;
            entry.sent_steers.is_empty() && entry.queued.is_empty()
        } else {
            false
        };
        if remove {
            self.drafts.remove(&key);
        }
        self.slash_completed();
    }

    pub fn has_pending_send_for(&self, session_uid: &str, branch_id: &str) -> bool {
        self.pending_sends
            .values()
            .any(|p| p.session_uid == session_uid && p.branch_id == branch_id)
    }

    pub fn record_sent_steer(
        &mut self,
        session_uid: &str,
        branch_id: &str,
        op_id: String,
        text: String,
    ) {
        let entry = self
            .drafts
            .entry((session_uid.to_owned(), branch_id.to_owned()))
            .or_default();
        if !entry.sent_steers.iter().any(|item| item.op_id == op_id) {
            entry.sent_steers.push(SentSteerItem {
                op_id,
                text,
                confirmed: false,
            });
        }
    }

    pub fn confirm_sent_steer(&mut self, session_uid: &str, branch_id: &str, op_id: &str) {
        if let Some(entry) = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))
            && let Some(item) = entry.sent_steers.iter_mut().find(|s| s.op_id == op_id)
        {
            item.confirmed = true;
        }
    }

    pub fn remove_sent_steer(&mut self, session_uid: &str, branch_id: &str, op_id: &str) {
        if let Some(entry) = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))
        {
            entry.sent_steers.retain(|s| s.op_id != op_id);
        }
    }

    pub fn pop_injected_sent_steer(&mut self, session_uid: &str, branch_id: &str, body: &str) {
        if let Some(entry) = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))
            && let Some(pos) = entry
                .sent_steers
                .iter()
                .position(|s| s.confirmed && s.text == body)
        {
            entry.sent_steers.remove(pos);
        }
    }

    pub fn clear_sent_steers(&mut self, session_uid: &str, branch_id: &str) {
        if let Some(entry) = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))
        {
            entry.sent_steers.clear();
        }
    }

    /// Moves the current editable draft into the in-page queue for `(session_uid, branch_id)`,
    /// or saves an in-place edit back to its existing queue slot.
    pub fn enqueue_draft(&mut self, session_uid: &str, branch_id: &str) -> Option<String> {
        let key = (session_uid.to_owned(), branch_id.to_owned());
        let has_ready_att = self.drafts.get(&key).is_some_and(|d| {
            d.attachments
                .iter()
                .any(|a| matches!(a.state, AttachmentUploadState::Ready { .. }))
        });
        let has_pending = self.drafts.get(&key).is_some_and(|d| {
            d.attachments
                .iter()
                .any(|a| matches!(a.state, AttachmentUploadState::Uploading { .. }))
        });
        let has_text = self
            .drafts
            .get(&key)
            .is_some_and(|d| !d.text.trim().is_empty());
        if has_pending || (!has_text && !has_ready_att) {
            return None;
        }
        let next_id = self.next_queue_id;
        let entry = self.drafts.entry(key).or_default();
        let text = std::mem::take(&mut entry.text);
        let attachments = std::mem::take(&mut entry.attachments);
        entry.retry = None;
        entry.expanded_slash = false;
        let editing_id = entry.editing_queue_id.take();
        let id = if let Some(edit_id) = editing_id
            && let Some(existing) = entry.queued.iter_mut().find(|q| q.id == edit_id)
        {
            existing.text = text;
            existing.attachments = attachments;
            edit_id
        } else {
            self.next_queue_id = self.next_queue_id.saturating_add(1);
            let id = format!("q-{next_id}");
            entry.queued.push(QueuedMessage {
                id: id.clone(),
                text,
                attachments,
            });
            id
        };
        self.slash_completed();
        Some(id)
    }

    pub fn take_front_queued(
        &mut self,
        session_uid: &str,
        branch_id: &str,
    ) -> Option<QueuedMessage> {
        let entry = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))?;
        if entry.queue_paused || entry.queued.is_empty() {
            return None;
        }
        let item = entry.queued.remove(0);
        if entry.editing_queue_id.as_deref() == Some(item.id.as_str()) {
            entry.editing_queue_id = None;
        }
        Some(item)
    }

    pub fn take_queued_by_id(
        &mut self,
        session_uid: &str,
        branch_id: &str,
        id: &str,
    ) -> Option<QueuedMessage> {
        let entry = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))?;
        let pos = entry.queued.iter().position(|q| q.id == id)?;
        let item = entry.queued.remove(pos);
        if entry.editing_queue_id.as_deref() == Some(id) {
            entry.editing_queue_id = None;
        }
        if entry.queued.is_empty() {
            entry.queue_paused = false;
        }
        Some(item)
    }

    pub fn edit_queued(&mut self, session_uid: &str, branch_id: &str, id: &str) -> bool {
        let Some(entry) = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))
        else {
            return false;
        };
        let Some(item) = entry.queued.iter().find(|q| q.id == id).cloned() else {
            return false;
        };
        entry.text = item.text;
        entry.attachments = item.attachments;
        entry.retry = None;
        entry.expanded_slash = false;
        entry.editing_queue_id = Some(item.id);
        self.slash_completed();
        true
    }

    pub fn delete_queued(&mut self, session_uid: &str, branch_id: &str, id: &str) -> bool {
        let Some(entry) = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))
        else {
            return false;
        };
        let before = entry.queued.len();
        entry.queued.retain(|q| q.id != id);
        if entry.editing_queue_id.as_deref() == Some(id) {
            entry.editing_queue_id = None;
        }
        if entry.queued.is_empty() {
            entry.queue_paused = false;
        }
        entry.queued.len() != before
    }

    pub fn pause_queue(&mut self, session_uid: &str, branch_id: &str) {
        if let Some(entry) = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))
            && !entry.queued.is_empty()
        {
            entry.queue_paused = true;
        }
    }

    pub fn set_queue_paused(&mut self, session_uid: &str, branch_id: &str, paused: bool) {
        if let Some(entry) = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))
        {
            entry.queue_paused = paused && !entry.queued.is_empty();
        }
    }

    /// Moves the active branch draft into `pending_sends` while a prompt request is in flight.
    pub fn begin_pending_send(
        &mut self,
        session_uid: &str,
        branch_id: &str,
        target: SendTarget,
        mut draft: BranchDraft,
    ) {
        draft.retry = None;
        draft.sent_steers.clear();
        draft.queued.clear();
        draft.queue_paused = false;
        draft.editing_queue_id = None;
        self.clear_draft(session_uid, branch_id);
        self.restore_stashed(session_uid, branch_id);
        self.pending_sends.insert(
            target.op_id.clone(),
            PendingPromptSend {
                session_uid: session_uid.to_owned(),
                branch_id: branch_id.to_owned(),
                target,
                draft,
                from_queue: None,
            },
        );
    }

    /// Tracks an in-flight send popped from the in-page queue without touching the current draft.
    pub fn begin_pending_queued_send(
        &mut self,
        session_uid: &str,
        branch_id: &str,
        target: SendTarget,
        item: QueuedMessage,
    ) {
        let draft = BranchDraft {
            text: item.text.clone(),
            attachments: item.attachments.clone(),
            ..BranchDraft::default()
        };
        self.pending_sends.insert(
            target.op_id.clone(),
            PendingPromptSend {
                session_uid: session_uid.to_owned(),
                branch_id: branch_id.to_owned(),
                target,
                draft,
                from_queue: Some(item),
            },
        );
    }

    /// Discards the buffered draft after the server accepts the prompt command.
    pub fn finish_pending_send(&mut self, op_id: &str) -> Option<PendingPromptSend> {
        let pending = self.pending_sends.remove(op_id)?;
        if pending.target.kind == SubmitKind::Steer {
            self.confirm_sent_steer(&pending.session_uid, &pending.branch_id, op_id);
        }
        Some(pending)
    }

    /// Restores the failed draft with its optional retry identity. When the send came from the
    /// in-page queue, it returns to the front of the queue and pauses automatic dispatch.
    pub fn fail_pending_send(&mut self, op_id: &str, retry_same_op: bool) -> bool {
        let Some(mut pending) = self.pending_sends.remove(op_id) else {
            return false;
        };
        if pending.target.kind == SubmitKind::Steer {
            self.remove_sent_steer(&pending.session_uid, &pending.branch_id, op_id);
        }
        let key = (pending.session_uid.clone(), pending.branch_id.clone());
        if let Some(item) = pending.from_queue.take() {
            let entry = self.drafts.entry(key).or_default();
            entry.queued.insert(0, item);
            entry.queue_paused = true;
            return true;
        }
        pending.draft.retry = retry_same_op.then(|| pending.target.clone());
        let occupied = self
            .drafts
            .get(&key)
            .is_some_and(|d| !d.text.is_empty() || !d.attachments.is_empty());
        if occupied {
            self.stashed_failures.push(pending);
            return false;
        }
        let entry = self.drafts.entry(key).or_default();
        entry.text = pending.draft.text;
        entry.attachments = pending.draft.attachments;
        entry.retry = pending.draft.retry;
        entry.expanded_slash = pending.draft.expanded_slash;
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
        let entry = self.drafts.entry(key).or_default();
        entry.text = stashed.draft.text;
        entry.attachments = stashed.draft.attachments;
        entry.retry = stashed.draft.retry;
        entry.expanded_slash = stashed.draft.expanded_slash;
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

    pub fn filtered_slash_commands(&self, text: &str) -> Vec<SlashCommandItem<'_>> {
        let query = text.trim().to_ascii_lowercase();
        BUILTIN_SLASH_COMMANDS
            .iter()
            .copied()
            .chain(self.project_commands.iter().map(|cmd| SlashCommandItem {
                command: &cmd.label,
                description: &cmd.description,
                action: &cmd.action,
            }))
            .filter(|cmd| cmd.command.to_ascii_lowercase().starts_with(&query))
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
                    return ComposerKeyOutcome::MoveSlashSelection;
                }
                "ArrowUp" if !matches.is_empty() => {
                    self.slash_selected = self
                        .slash_selected
                        .checked_sub(1)
                        .unwrap_or_else(|| matches.len().saturating_sub(1));
                    return ComposerKeyOutcome::MoveSlashSelection;
                }
                "Tab" => {
                    if let Some(item) = matches.get(self.slash_selected).or_else(|| matches.first())
                    {
                        let cmd = item.command.to_owned();
                        self.set_draft_text(session_uid, branch_id, cmd.clone());
                        self.slash_completed();
                        return ComposerKeyOutcome::CompleteSlash(cmd);
                    }
                }
                "Enter" if !shift => {
                    if let Some(item) = matches.get(self.slash_selected).or_else(|| matches.first())
                    {
                        return ComposerKeyOutcome::RunSlash(item.action.to_owned());
                    }
                }
                "Escape" => {
                    self.slash_completed();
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

    /// Computes total height of the Composer frame including optional top strip, attachments,
    /// measured textarea wrap (clamped to 40% of stage height), and wrapped control footer.
    #[allow(clippy::too_many_arguments)]
    pub fn total_height(
        &self,
        state: &ClientState,
        session_uid: &str,
        branch_id: &str,
        stage_h: f32,
        composer_w: f32,
        measurer: &dyn TextMeasurer,
        text_base: f32,
        offline: bool,
    ) -> f32 {
        let draft = self.draft_for(session_uid, branch_id);
        let tm = type_metrics(text_base, TypeStep::Base);
        let text_width = (composer_w - 24.0).max(80.0);
        let wrapped = if draft.text.is_empty() {
            1
        } else {
            measurer
                .wrap_lines(&draft.text, text_width, tm.size, false)
                .len()
        };
        let line_count = wrapped.max(3) as f32;
        let max_ta = (stage_h * 0.4).max(60.0);
        let textarea_h = (line_count * tm.line_height + 16.0).clamp(60.0, max_ta);
        let top_h = if top_strip_info(state, branch_id, &draft, offline).is_some() {
            TOP_STRIP_H
        } else {
            0.0
        };
        let queue_h = queue_strip_height(&draft);
        let att_h = if draft.attachments.is_empty() {
            0.0
        } else {
            76.0
        };
        let (footer_h, _, _) = footer_metrics(
            self,
            state,
            session_uid,
            branch_id,
            composer_w,
            measurer,
            text_base,
            offline,
        );
        top_h + queue_h + textarea_h + att_h + footer_h
    }
}

const TOP_STRIP_H: f32 = 24.0;
const SENT_ROW_H: f32 = 26.0;
const QUEUED_ROW_H: f32 = 28.0;
const FOOTER_ROW_H: f32 = 34.0;
const FOOTER_WRAPPED_H: f32 = 64.0;
const FOOTER_SPLIT_SEAT_H: f32 = 94.0;
const CONTROL_GAP: f32 = 6.0;
const PLUS_BTN_W: f32 = 26.0;
const BTN_H: f32 = 24.0;

fn queue_strip_height(draft: &BranchDraft) -> f32 {
    let rows_h =
        (draft.sent_steers.len() as f32) * SENT_ROW_H + (draft.queued.len() as f32) * QUEUED_ROW_H;
    if rows_h > 0.0 { rows_h + 6.0 } else { 0.0 }
}

fn top_strip_info(
    state: &ClientState,
    branch_id: &str,
    draft: &BranchDraft,
    offline: bool,
) -> Option<(IconId, String, &'static str, bool)> {
    if offline {
        return Some((IconId::Warning, "Offline".to_owned(), "warn", false));
    }
    if let Some(edit) = &draft.editing_fork {
        let over_hard = state.prefix_exceeds_hard_line(edit.parent_node_id);
        let label = match edit.parent_node_id {
            Some(pid) if over_hard => {
                format!("Editing message · forks from #{pid} · over hard context line")
            }
            Some(pid) => format!("Editing message · forks from #{pid}"),
            None => "Editing first message · opens a new session".to_owned(),
        };
        let icon = if over_hard {
            IconId::Warning
        } else {
            IconId::Branch
        };
        let tone = if over_hard { "warn" } else { "accent" };
        return Some((icon, label, tone, true));
    }
    if !state.head_is_at_tip(branch_id)
        && let Some(hid) = state.active_branch().and_then(|b| b.head_node_id)
        && let Some(node) = state.nodes.get(&hid)
    {
        let branch_name = state.active_branch().map_or(branch_id, |b| b.name.as_str());
        return Some((
            IconId::Branch,
            format!(
                "{branch_name}  from \"{}\"",
                truncate_middle(&node.body, 28)
            ),
            "accent",
            false,
        ));
    }
    None
}

struct SeatButton {
    id: &'static str,
    label: String,
    icon: Option<IconId>,
    fill: &'static str,
    fg: &'static str,
    border: Option<&'static str>,
    action: &'static str,
    payload: String,
    width: f32,
}

fn measure_seat_button(
    measurer: &dyn TextMeasurer,
    font_size: f32,
    label: &str,
    has_icon: bool,
) -> f32 {
    let icon_w = if has_icon { 16.0 } else { 0.0 };
    (measurer.measure_width(label, font_size, false) + icon_w + 18.0).max(60.0)
}

fn seat_buttons(
    composer: &ComposerState,
    state: &ClientState,
    session_uid: &str,
    branch_id: &str,
    measurer: &dyn TextMeasurer,
    text_base: f32,
    offline: bool,
) -> Vec<SeatButton> {
    let sm_tm = type_metrics(text_base, TypeStep::Sm);
    let route = composer_route(state, branch_id);
    let can_send = composer.can_send(session_uid, branch_id, offline);
    let pending_uploads = composer.pending_uploads_count(session_uid, branch_id);
    let draft = composer.draft_for(session_uid, branch_id);
    let editing_queue = draft.editing_queue_id.is_some();
    let allow_queue = can_queue(state, branch_id);

    let make_queue = |is_edit: bool| {
        let label = if is_edit {
            "Save  ⌥↵".to_owned()
        } else {
            "Queue  ⌥↵".to_owned()
        };
        let width = measure_seat_button(measurer, sm_tm.size, &label, false);
        SeatButton {
            id: "composer:queue_btn",
            label,
            icon: None,
            fill: "well",
            fg: "ink",
            border: Some("sep"),
            action: "composer:queue",
            payload: String::new(),
            width,
        }
    };

    let make_stop = |with_hint: bool| {
        let label = if with_hint {
            "Stop  Esc".to_owned()
        } else {
            "Stop".to_owned()
        };
        let width = measure_seat_button(measurer, sm_tm.size, &label, true);
        SeatButton {
            id: "composer:stop_btn",
            label,
            icon: Some(IconId::Stop),
            fill: "ink",
            fg: "canvas",
            border: None,
            action: "composer:stop",
            payload: String::new(),
            width,
        }
    };

    let mut out = Vec::new();
    match route {
        ComposerRoute::Prompt => {
            if editing_queue && can_send {
                out.push(make_queue(true));
            }
            let editing_fork = composer.draft_for(session_uid, branch_id).editing_fork;
            let (label, fill, fg, action) = if pending_uploads > 0 {
                (
                    format!("Uploading {pending_uploads}"),
                    "well",
                    "ink-3",
                    "composer:noop",
                )
            } else if let Some(edit) = editing_fork {
                let text = match (edit.parent_node_id.is_some(), can_send) {
                    (true, true) => "Fork and send  ↵".to_owned(),
                    (true, false) => "Fork and send".to_owned(),
                    (false, true) => "New session with this draft  ↵".to_owned(),
                    (false, false) => "New session with this draft".to_owned(),
                };
                if can_send {
                    (text, "accent", "on-accent", "composer:send")
                } else {
                    (text, "well", "ink-3", "composer:noop")
                }
            } else if can_send {
                ("Send  ↵".to_owned(), "accent", "on-accent", "composer:send")
            } else {
                ("Send".to_owned(), "well", "ink-3", "composer:noop")
            };
            let width = measure_seat_button(measurer, sm_tm.size, &label, false);
            out.push(SeatButton {
                id: "composer:primary_btn",
                label,
                icon: None,
                fill,
                fg,
                border: None,
                action,
                payload: String::new(),
                width,
            });
        }
        ComposerRoute::Steer { .. } => {
            if pending_uploads > 0 {
                let label = format!("Uploading {pending_uploads}");
                let width = measure_seat_button(measurer, sm_tm.size, &label, false);
                out.push(SeatButton {
                    id: "composer:primary_btn",
                    label,
                    icon: None,
                    fill: "well",
                    fg: "ink-3",
                    border: None,
                    action: "composer:noop",
                    payload: String::new(),
                    width,
                });
                out.push(make_stop(false));
            } else if can_send {
                if state.active_approval().is_some() {
                    let label = "Deny and steer".to_owned();
                    let width = measure_seat_button(measurer, sm_tm.size, &label, false);
                    out.push(SeatButton {
                        id: "composer:deny_and_steer_btn",
                        label,
                        icon: None,
                        fill: "well",
                        fg: "ink",
                        border: Some("sep"),
                        action: "composer:deny_and_steer",
                        payload: String::new(),
                        width,
                    });
                } else if allow_queue || editing_queue {
                    out.push(make_queue(editing_queue));
                }
                let label = "Steer  ↵".to_owned();
                let width = measure_seat_button(measurer, sm_tm.size, &label, false);
                out.push(SeatButton {
                    id: "composer:primary_btn",
                    label,
                    icon: None,
                    fill: "accent",
                    fg: "on-accent",
                    border: None,
                    action: "composer:send",
                    payload: String::new(),
                    width,
                });
                out.push(make_stop(false));
            } else {
                out.push(make_stop(true));
            }
        }
        ComposerRoute::Reply { .. } => {
            let (label, fill, fg, action) = if pending_uploads > 0 {
                (
                    format!("Uploading {pending_uploads}"),
                    "well",
                    "ink-3",
                    "composer:noop",
                )
            } else if can_send {
                (
                    "Reply  ↵".to_owned(),
                    "accent",
                    "on-accent",
                    "composer:send",
                )
            } else {
                ("Reply".to_owned(), "well", "ink-3", "composer:noop")
            };
            let width = measure_seat_button(measurer, sm_tm.size, &label, false);
            out.push(SeatButton {
                id: "composer:primary_btn",
                label,
                icon: None,
                fill,
                fg,
                border: None,
                action,
                payload: String::new(),
                width,
            });
            out.push(make_stop(false));
        }
        ComposerRoute::Inspect { branch } => {
            let label = "Inspect".to_owned();
            let width = measure_seat_button(measurer, sm_tm.size, &label, true);
            out.push(SeatButton {
                id: "composer:primary_btn",
                label,
                icon: Some(IconId::Eye),
                fill: "well",
                fg: "ink",
                border: Some("sep"),
                action: "composer:inspect",
                payload: branch,
                width,
            });
            out.push(make_stop(false));
        }
        ComposerRoute::StopOnly => {
            out.push(make_stop(true));
        }
    }
    out
}

pub(crate) fn format_tokens(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 10_000 {
        format!("{}k", n / 1_000)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

pub(crate) fn active_model_label(composer: &ComposerState, state: &ClientState) -> String {
    if let Some(sel) = &state.model_selection {
        let effort = sel.effort.trim();
        if !effort.is_empty() && effort != "auto" {
            return format!("{} · {effort}", sel.model);
        }
        return sel.model.clone();
    }
    composer.selected_model.clone()
}

pub(crate) fn usage_summary_label(state: &ClientState) -> Option<String> {
    let (used, window, _effective) = state.effective_context_meter()?;
    if let Some(win) = window.filter(|&w| w > 0) {
        let pct = ((used.saturating_mul(100)) / win).min(100);
        Some(format!(
            "{} / {} · {pct}%",
            format_tokens(used),
            format_tokens(win)
        ))
    } else {
        Some(format!("{} tok", format_tokens(used)))
    }
}

#[allow(clippy::too_many_arguments)]
fn footer_metrics(
    composer: &ComposerState,
    state: &ClientState,
    session_uid: &str,
    branch_id: &str,
    composer_w: f32,
    measurer: &dyn TextMeasurer,
    text_base: f32,
    offline: bool,
) -> (f32, bool, bool) {
    let sm_tm = type_metrics(text_base, TypeStep::Sm);
    let model_label = active_model_label(composer, state);
    let model_w = (measurer.measure_width(&model_label, sm_tm.size, false) + 28.0).max(56.0);
    let left_w = PLUS_BTN_W + CONTROL_GAP + model_w;
    let buttons = seat_buttons(
        composer,
        state,
        session_uid,
        branch_id,
        measurer,
        text_base,
        offline,
    );
    let right_w: f32 = buttons.iter().map(|b| b.width).sum::<f32>()
        + CONTROL_GAP * buttons.len().saturating_sub(1) as f32;
    let inner_w = (composer_w - 24.0).max(80.0);
    let split_seat = buttons.len() >= 3 && right_w > inner_w;
    let wrapped = split_seat || left_w + CONTROL_GAP + right_w > inner_w;
    let height = if split_seat {
        FOOTER_SPLIT_SEAT_H
    } else if wrapped {
        FOOTER_WRAPPED_H
    } else {
        FOOTER_ROW_H
    };
    (height, wrapped, split_seat)
}

/// Renders the GPUI Composer frame, optional top strip, attachment row, control footer, and DOM `<textarea>` anchor.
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

    let session_uid = state.session.as_ref().map_or("", |s| s.uid.as_str());
    let branch_id = state.active_branch_id().unwrap_or("main");
    let draft = composer.draft_for(session_uid, branch_id);

    let mut cursor_y = bounds.y + u;
    if let Some((icon, label, color_token, show_cancel)) =
        top_strip_info(state, branch_id, &draft, offline)
    {
        let strip_color = theme.color(mode, color_token);
        let icon_y = cursor_y + (TOP_STRIP_H - 14.0) * 0.5;
        scene.icon(
            icon,
            Rect::new(bounds.x + 3.0 * u, icon_y, 14.0, 14.0),
            strip_color,
            1.5,
        );
        let cancel_w = if show_cancel { 52.0 } else { 0.0 };
        let text_x = bounds.x + 3.0 * u + 18.0;
        let text_w = (bounds.x + bounds.w - 3.0 * u - cancel_w - text_x).max(40.0);
        scene.text(
            text_x,
            cursor_y + (TOP_STRIP_H - xs_tm.line_height) * 0.5,
            label,
            strip_color,
            xs_tm.size,
            xs_tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(text_w),
        );
        if show_cancel {
            let cancel_rect = Rect::new(
                bounds.x + bounds.w - 3.0 * u - 48.0,
                cursor_y + 2.0,
                48.0,
                20.0,
            );
            scene.text(
                cancel_rect.x + 6.0,
                cancel_rect.y + (cancel_rect.h - xs_tm.line_height) * 0.5,
                "Cancel",
                theme.color(mode, "ink-3"),
                xs_tm.size,
                xs_tm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(cancel_rect.w - 8.0),
            );
            scene.push_hit(HitRegion {
                id: "composer:cancel_fork_edit".to_owned(),
                rect: cancel_rect,
                cursor: CursorKind::Pointer,
                action: "composer:cancel_fork_edit".to_owned(),
                payload: String::new(),
            });
        }
        cursor_y += TOP_STRIP_H;
    }

    let queue_h = queue_strip_height(&draft);
    if queue_h > 0.0 {
        let row_x = bounds.x + 3.0 * u;
        let row_w = (bounds.w - 6.0 * u).max(80.0);
        let allow_steer_now = can_queue(state, branch_id) && !offline;
        let allow_send_now = draft.queue_paused
            && composer_route(state, branch_id) == ComposerRoute::Prompt
            && !offline;

        for sent in &draft.sent_steers {
            let badge_label = "Sent";
            let badge_w = (measurer.measure_width(badge_label, xs_tm.size, false) + 12.0).max(36.0);
            let badge_rect = Rect::new(row_x, cursor_y + 4.0, badge_w, 18.0);
            scene.fill_rect(
                badge_rect,
                theme.color(mode, "well"),
                geom.capsule(badge_rect.h),
            );
            scene.text(
                badge_rect.x + 6.0,
                badge_rect.y + (badge_rect.h - xs_tm.line_height) * 0.5,
                badge_label,
                theme.color(mode, "ink-3"),
                xs_tm.size,
                xs_tm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(badge_w - 8.0),
            );
            let text_x = badge_rect.x + badge_rect.w + 8.0;
            let text_w = (row_x + row_w - text_x).max(24.0);
            scene.text(
                text_x,
                cursor_y + (SENT_ROW_H - sm_tm.line_height) * 0.5,
                sent.text.replace('\n', " "),
                theme.color(mode, "ink-2"),
                sm_tm.size,
                sm_tm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(text_w),
            );
            cursor_y += SENT_ROW_H;
        }

        for item in &draft.queued {
            let is_editing = draft.editing_queue_id.as_deref() == Some(item.id.as_str());
            let (badge_label, badge_fill, badge_fg) = if draft.queue_paused {
                ("Queued, paused", "well", "warn")
            } else if is_editing {
                ("Editing", "bubble", "accent-ink")
            } else {
                ("Queued", "bubble", "accent-ink")
            };
            let badge_w = (measurer.measure_width(badge_label, xs_tm.size, false) + 12.0).max(48.0);
            let badge_rect = Rect::new(row_x, cursor_y + 5.0, badge_w, 18.0);
            scene.fill_rect(
                badge_rect,
                theme.color(mode, badge_fill),
                geom.capsule(badge_rect.h),
            );
            scene.text(
                badge_rect.x + 6.0,
                badge_rect.y + (badge_rect.h - xs_tm.line_height) * 0.5,
                badge_label,
                theme.color(mode, badge_fg),
                xs_tm.size,
                xs_tm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(badge_w - 8.0),
            );

            // Right-aligned row actions: [Steer now | Send now] [Edit] [Delete]
            let mut action_right = row_x + row_w;
            let icon_btn = 22.0;
            let del_rect = Rect::new(action_right - icon_btn, cursor_y + 3.0, icon_btn, icon_btn);
            scene.icon(
                IconId::X,
                del_rect.inset(5.0, 5.0),
                theme.color(mode, "ink-3"),
                1.5,
            );
            scene.push_hit(HitRegion {
                id: format!("composer:queue_delete:{}", item.id),
                rect: del_rect,
                cursor: CursorKind::Pointer,
                action: "composer:queue_delete".to_owned(),
                payload: item.id.clone(),
            });
            action_right = del_rect.x - 4.0;

            let edit_rect = Rect::new(action_right - icon_btn, cursor_y + 3.0, icon_btn, icon_btn);
            scene.icon(
                IconId::Pencil,
                edit_rect.inset(5.0, 5.0),
                theme.color(mode, if is_editing { "accent" } else { "ink-3" }),
                1.5,
            );
            scene.push_hit(HitRegion {
                id: format!("composer:queue_edit:{}", item.id),
                rect: edit_rect,
                cursor: CursorKind::Pointer,
                action: "composer:queue_edit".to_owned(),
                payload: item.id.clone(),
            });
            action_right = edit_rect.x - 6.0;

            if allow_steer_now || allow_send_now {
                let (act_label, act_name) = if allow_steer_now {
                    ("Steer now", "composer:queue_steer")
                } else {
                    ("Send now", "composer:queue_send_now")
                };
                let act_w = (measurer.measure_width(act_label, xs_tm.size, false) + 14.0).max(58.0);
                let act_rect = Rect::new(action_right - act_w, cursor_y + 4.0, act_w, 20.0);
                let r = geom.capsule(act_rect.h);
                scene.fill_rect(act_rect, theme.color(mode, "well"), r);
                scene.stroke_rect(act_rect, theme.color(mode, "sep"), 1.0, r, false);
                let lw = measurer.measure_width(act_label, xs_tm.size, false);
                scene.text(
                    act_rect.x + ((act_rect.w - lw) * 0.5).max(6.0),
                    act_rect.y + (act_rect.h - xs_tm.line_height) * 0.5,
                    act_label,
                    theme.color(mode, "ink"),
                    xs_tm.size,
                    xs_tm.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    Some(act_rect.w - 8.0),
                );
                scene.push_hit(HitRegion {
                    id: format!("{act_name}:{}", item.id),
                    rect: act_rect,
                    cursor: CursorKind::Pointer,
                    action: act_name.to_owned(),
                    payload: item.id.clone(),
                });
                action_right = act_rect.x - 8.0;
            }

            let text_x = badge_rect.x + badge_rect.w + 8.0;
            let text_w = (action_right - text_x).max(16.0);
            let preview = if item.text.trim().is_empty() && !item.attachments.is_empty() {
                format!("{} attachment(s)", item.attachments.len())
            } else {
                item.text.replace('\n', " ")
            };
            scene.text(
                text_x,
                cursor_y + (QUEUED_ROW_H - sm_tm.line_height) * 0.5,
                preview,
                theme.color(mode, "ink"),
                sm_tm.size,
                sm_tm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(text_w),
            );
            cursor_y += QUEUED_ROW_H;
        }

        scene.line(
            bounds.x + u,
            cursor_y + 2.0,
            bounds.x + bounds.w - u,
            cursor_y + 2.0,
            theme.color(mode, "sep"),
            1.0,
        );
        cursor_y += 6.0;
    }

    if !draft.attachments.is_empty() {
        let mut ax = bounds.x + 3.0 * u;
        for att in &draft.attachments {
            let tile = Rect::new(ax, cursor_y, 64.0, 64.0);
            scene.fill_rect(tile, theme.color(mode, "card"), geom.radius_block);
            scene.stroke_rect(
                tile,
                theme.color(mode, "sep"),
                1.0,
                geom.radius_block,
                false,
            );
            let label = truncate_middle(&att.name, 9);
            scene.text(
                tile.x + 4.0,
                tile.y + 8.0,
                label,
                theme.color(mode, "ink"),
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
                AttachmentUploadState::Uploading { .. } => theme.color(mode, "accent"),
                AttachmentUploadState::Ready { .. } => theme.color(mode, "ink-3"),
                AttachmentUploadState::Failed { .. } => theme.color(mode, "err"),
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
            scene.icon(
                IconId::X,
                close_rect.inset(2.0, 2.0),
                theme.color(mode, "ink-3"),
                1.5,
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

    let (footer_h, wrapped, split_seat) = footer_metrics(
        composer,
        state,
        session_uid,
        branch_id,
        bounds.w,
        measurer,
        geom.text_base,
        offline,
    );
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

    let left_x = footer.x + 3.0 * u;
    let top_row_y = footer.y + 5.0;
    let mid_row_y = footer.y + 35.0;
    let bottom_row_y = if split_seat {
        footer.y + 65.0
    } else if wrapped {
        footer.y + 35.0
    } else {
        footer.y + 5.0
    };

    // `+` attachment picker button
    let plus_rect = Rect::new(left_x, top_row_y, PLUS_BTN_W, BTN_H);
    let plus_enabled = !offline && !session_uid.is_empty();
    scene.icon(
        IconId::Plus,
        Rect::new(
            plus_rect.x + (plus_rect.w - 16.0) * 0.5,
            plus_rect.y + (plus_rect.h - 16.0) * 0.5,
            16.0,
            16.0,
        ),
        theme.color(mode, if plus_enabled { "ink-2" } else { "ink-3" }),
        1.5,
    );
    if plus_enabled {
        scene.push_hit(HitRegion {
            id: "composer:pick_attachments".to_owned(),
            rect: plus_rect,
            cursor: CursorKind::Pointer,
            action: "composer:pick_attachments".to_owned(),
            payload: String::new(),
        });
    }

    // Seat buttons (right-aligned on the bottom row; combo button wraps above Steer+Stop on narrow widths)
    let buttons = seat_buttons(
        composer,
        state,
        session_uid,
        branch_id,
        measurer,
        geom.text_base,
        offline,
    );
    let draw_seat_btn = |scene: &mut SceneBuilder, btn: &SeatButton, btn_rect: Rect| {
        let radius = geom.capsule(btn_rect.h);
        scene.fill_rect(btn_rect, theme.color(mode, btn.fill), radius);
        if let Some(border_tok) = btn.border {
            scene.stroke_rect(btn_rect, theme.color(mode, border_tok), 1.0, radius, false);
        }
        if btn.id == "composer:deny_and_steer_btn" && composer.deny_and_steer_focused {
            scene.stroke_rect(
                btn_rect.inset(-1.5, -1.5),
                theme.color(mode, "accent"),
                1.5,
                radius + 1.5,
                false,
            );
        }
        let fg = theme.color(mode, btn.fg);
        let label_w = measurer.measure_width(&btn.label, sm_tm.size, false);
        let content_w = if btn.icon.is_some() {
            14.0 + 4.0 + label_w
        } else {
            label_w
        };
        let start_x = btn_rect.x + ((btn_rect.w - content_w) * 0.5).max(8.0);
        let text_x = if let Some(icon) = btn.icon {
            scene.icon(
                icon,
                Rect::new(start_x, btn_rect.y + (btn_rect.h - 14.0) * 0.5, 14.0, 14.0),
                fg,
                1.5,
            );
            start_x + 18.0
        } else {
            start_x
        };
        let text_w = (btn_rect.x + btn_rect.w - text_x - 6.0).max(1.0);
        scene.text(
            text_x,
            btn_rect.y + (btn_rect.h - sm_tm.line_height) * 0.5,
            btn.label.clone(),
            fg,
            sm_tm.size,
            sm_tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(text_w),
        );
        if btn.action != "composer:noop" {
            scene.push_hit(HitRegion {
                id: btn.id.to_owned(),
                rect: btn_rect,
                cursor: CursorKind::Pointer,
                action: btn.action.to_owned(),
                payload: btn.payload.clone(),
            });
        }
    };
    let right_limit = footer.x + footer.w - 3.0 * u;
    let mut right_edge = right_limit;
    let mut seat_left = right_edge;
    let bottom_slice = if split_seat {
        &buttons[1..]
    } else {
        &buttons[..]
    };
    for btn in bottom_slice.iter().rev() {
        let btn_rect = Rect::new(right_edge - btn.width, bottom_row_y, btn.width, BTN_H);
        draw_seat_btn(scene, btn, btn_rect);
        seat_left = btn_rect.x;
        right_edge = btn_rect.x - CONTROL_GAP;
    }
    if split_seat && let Some(combo) = buttons.first() {
        let btn_rect = Rect::new(right_limit - combo.width, mid_row_y, combo.width, BTN_H);
        draw_seat_btn(scene, combo, btn_rect);
    }

    // Model pill + optional Usage readout on the top row, clamped so they never collide with seats.
    let model_label = active_model_label(composer, state);
    let model_x = plus_rect.x + plus_rect.w + CONTROL_GAP;
    let model_max_right = if wrapped {
        footer.x + footer.w - 3.0 * u
    } else {
        seat_left - CONTROL_GAP
    };
    let model_avail = (model_max_right - model_x).max(0.0);
    let mut after_model_x = model_x;
    if model_avail >= 36.0 {
        let desired_w = (measurer.measure_width(&model_label, sm_tm.size, false) + 28.0).max(56.0);
        let model_w = desired_w.min(model_avail);
        let model_rect = Rect::new(model_x, top_row_y, model_w, BTN_H);
        let label_w = (model_w - 22.0).max(1.0);
        scene.text(
            model_rect.x + 6.0,
            model_rect.y + (model_rect.h - sm_tm.line_height) * 0.5,
            model_label,
            theme.color(mode, "ink-2"),
            sm_tm.size,
            sm_tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(label_w),
        );
        scene.icon(
            IconId::ChevDown,
            Rect::new(
                model_rect.x + model_rect.w - 15.0,
                model_rect.y + (model_rect.h - 12.0) * 0.5,
                12.0,
                12.0,
            ),
            theme.color(mode, "ink-3"),
            1.5,
        );
        scene.push_hit(HitRegion {
            id: "composer:model_menu".to_owned(),
            rect: model_rect,
            cursor: CursorKind::Pointer,
            action: "composer:toggle_model_menu".to_owned(),
            payload: String::new(),
        });
        after_model_x = model_rect.x + model_rect.w + CONTROL_GAP;
    }

    let mut usage_anchor_x = after_model_x;
    if let Some(usage_label) = usage_summary_label(state) {
        let meter = state.effective_context_meter();
        let has_bar = meter.is_some_and(|(_, win, _)| win.is_some_and(|w| w > 0));
        let bar_w = if has_bar { 44.0 } else { 0.0 };
        let bar_gap = if has_bar { 6.0 } else { 0.0 };
        let usage_avail = (model_max_right - after_model_x).max(0.0);
        let text_w = measurer.measure_width(&usage_label, xs_tm.size, true);
        let desired_w = text_w + 14.0 + bar_w + bar_gap;
        if usage_avail >= 48.0 {
            let uw = desired_w.min(usage_avail);
            let urect = Rect::new(after_model_x, top_row_y + 2.0, uw, 20.0);
            usage_anchor_x = urect.x;
            scene.fill_rect(urect, theme.color(mode, "well"), geom.capsule(urect.h));
            let draw_bar = has_bar && uw >= text_w + 14.0 + bar_w + bar_gap - 1.0;
            if draw_bar
                && let Some((used, Some(win), effective)) = meter
                && win > 0
            {
                let track = Rect::new(urect.x + 7.0, urect.y + 8.0, bar_w, 4.0);
                scene.fill_rect(track, theme.color(mode, "sep"), 2.0);
                let fill_frac = (used as f32 / win as f32).clamp(0.0, 1.0);
                let fill_w = (track.w * fill_frac).max(if used > 0 { 2.0 } else { 0.0 });
                let past_eff = effective.is_some_and(|eff| used >= eff);
                let fill_col = theme.color(mode, if past_eff { "warn" } else { "accent" });
                scene.fill_rect(
                    Rect::new(track.x, track.y, fill_w.min(track.w), track.h),
                    fill_col,
                    2.0,
                );
                if let Some(eff) = effective {
                    let tick_frac = (eff as f32 / win as f32).clamp(0.0, 1.0);
                    let tx = track.x + (track.w * tick_frac).round();
                    scene.line(
                        tx,
                        track.y - 2.0,
                        tx,
                        track.y + track.h + 2.0,
                        theme.color(mode, "ink-2"),
                        1.5,
                    );
                }
            }
            let label_x = urect.x + 7.0 + if draw_bar { bar_w + bar_gap } else { 0.0 };
            scene.text(
                label_x,
                urect.y + (urect.h - xs_tm.line_height) * 0.5,
                usage_label,
                theme.color(mode, "ink-3"),
                xs_tm.size,
                xs_tm.line_height,
                true,
                FontWeight::Medium,
                false,
                Some((urect.x + urect.w - label_x - 6.0).max(1.0)),
            );
            scene.push_hit(HitRegion {
                id: "composer:usage_pill".to_owned(),
                rect: urect,
                cursor: CursorKind::Pointer,
                action: "composer:toggle_usage_popover".to_owned(),
                payload: String::new(),
            });
        }
    }

    if composer.model_menu_open && !approval_open {
        let catalog: Vec<(String, Vec<String>)> = if !state.models.is_empty() {
            state
                .models
                .iter()
                .map(|m| (m.id.clone(), m.efforts.clone()))
                .collect()
        } else {
            composer
                .available_models
                .iter()
                .map(|id| (id.clone(), Vec::new()))
                .collect()
        };
        let active_model_id = state
            .model_selection
            .as_ref()
            .map(|s| s.model.as_str())
            .unwrap_or(composer.selected_model.as_str());
        let active_effort = state
            .model_selection
            .as_ref()
            .map(|s| s.effort.as_str())
            .filter(|e| !e.is_empty())
            .unwrap_or("auto");
        let active_efforts = catalog
            .iter()
            .find(|(id, _)| id == active_model_id)
            .map(|(_, e)| e.as_slice())
            .unwrap_or(&[]);
        let busy = state
            .active_runs
            .get(branch_id)
            .is_some_and(|r| matches!(r.phase, RunPhase::Running | RunPhase::Parked));
        let header_h = if busy { 44.0 } else { 28.0 };
        let effort_h = if !active_efforts.is_empty() {
            54.0
        } else {
            0.0
        };
        let rows_h = (catalog.len().max(1) as f32) * 32.0;
        let menu_w = bounds.w.clamp(240.0, 320.0);
        let menu_h = header_h + rows_h + effort_h + 12.0;
        let menu_x = model_x.min(bounds.x + bounds.w - menu_w).max(bounds.x);
        let menu_y = (bounds.y - menu_h - u).max(64.0);
        let menu_rect = Rect::new(menu_x, menu_y, menu_w, menu_h);
        let layered = scene.begin_overlay("composer:model", menu_rect, 8.0);
        scene.glass(menu_rect, geom.radius_card, GlassTier::Thick);
        scene.push_hit(HitRegion {
            id: "composer:model_popover".to_owned(),
            rect: menu_rect,
            cursor: CursorKind::Default,
            action: "composer:noop".to_owned(),
            payload: String::new(),
        });
        scene.text(
            menu_rect.x + 12.0,
            menu_rect.y + 8.0,
            "Model",
            theme.color(mode, "ink-3"),
            xs_tm.size,
            xs_tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(menu_w - 24.0),
        );
        if busy {
            scene.text(
                menu_rect.x + 12.0,
                menu_rect.y + 24.0,
                "Finish run to switch models",
                theme.color(mode, "warn"),
                xs_tm.size,
                xs_tm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(menu_w - 24.0),
            );
        }
        let mut ry = menu_rect.y + header_h;
        for (model_id, _) in &catalog {
            let selected = model_id == active_model_id;
            let row_rect = Rect::new(menu_rect.x + 4.0, ry, menu_w - 8.0, 30.0);
            if selected {
                scene.fill_rect(
                    row_rect,
                    theme.color(mode, "bubble"),
                    (geom.radius_card - 4.0).max(8.0),
                );
            }
            scene.text(
                row_rect.x + 10.0,
                row_rect.y + (row_rect.h - sm_tm.line_height) * 0.5,
                model_id.clone(),
                theme.color(mode, if selected { "accent-ink" } else { "ink" }),
                sm_tm.size,
                sm_tm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(row_rect.w - 34.0),
            );
            if selected {
                scene.icon(
                    IconId::Check,
                    Rect::new(row_rect.x + row_rect.w - 22.0, row_rect.y + 8.0, 14.0, 14.0),
                    theme.color(mode, "accent"),
                    1.5,
                );
            }
            scene.push_hit(HitRegion {
                id: format!("composer:select_model:{model_id}"),
                rect: row_rect,
                cursor: CursorKind::Pointer,
                action: "composer:select_model".to_owned(),
                payload: model_id.clone(),
            });
            ry += 32.0;
        }
        if !active_efforts.is_empty() {
            scene.line(
                menu_rect.x + 8.0,
                ry + 2.0,
                menu_rect.x + menu_w - 8.0,
                ry + 2.0,
                theme.color(mode, "sep"),
                1.0,
            );
            scene.text(
                menu_rect.x + 12.0,
                ry + 8.0,
                "Reasoning effort",
                theme.color(mode, "ink-3"),
                xs_tm.size,
                xs_tm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(menu_w - 24.0),
            );
            let mut ex = menu_rect.x + 10.0;
            let ey = ry + 26.0;
            let mut all_efforts = vec!["auto".to_owned()];
            for e in active_efforts {
                if e != "auto" {
                    all_efforts.push(e.clone());
                }
            }
            for eff in &all_efforts {
                let selected = eff == active_effort;
                let ew = (measurer.measure_width(eff, xs_tm.size, false) + 16.0).max(40.0);
                if ex + ew > menu_rect.x + menu_w - 8.0 {
                    break;
                }
                let erect = Rect::new(ex, ey, ew, 22.0);
                scene.fill_rect(
                    erect,
                    theme.color(mode, if selected { "accent" } else { "well" }),
                    geom.capsule(erect.h),
                );
                scene.text(
                    erect.x + 8.0,
                    erect.y + (erect.h - xs_tm.line_height) * 0.5,
                    eff.clone(),
                    theme.color(mode, if selected { "on-accent" } else { "ink-2" }),
                    xs_tm.size,
                    xs_tm.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    Some((ew - 12.0).max(1.0)),
                );
                scene.push_hit(HitRegion {
                    id: format!("composer:select_effort:{eff}"),
                    rect: erect,
                    cursor: CursorKind::Pointer,
                    action: "composer:select_effort".to_owned(),
                    payload: eff.clone(),
                });
                ex += ew + 6.0;
            }
        }
        if layered {
            scene.pop_layer();
        }
    }

    if composer.usage_popover_open
        && !approval_open
        && (state.context.is_some() || state.usage_detail.is_some() || state.usage.is_some())
    {
        let ctx = state.context.as_ref();
        let detail = state.usage_detail.as_ref();
        let meter = state.effective_context_meter();
        let used = meter.map(|(u, _, _)| u).or_else(|| detail.map(|d| d.used));
        let window = meter
            .and_then(|(_, w, _)| w)
            .or_else(|| detail.and_then(|d| d.size))
            .filter(|&w| w > 0);
        let effective = meter.and_then(|(_, _, e)| e);

        let mut rows: Vec<(String, String)> = Vec::new();
        if let Some(used_tok) = used {
            rows.push((
                "Used".to_owned(),
                format!("{} tokens", format_tokens(used_tok)),
            ));
        }
        rows.push((
            "Window".to_owned(),
            match (used, window) {
                (Some(used_tok), Some(w)) => {
                    let pct = ((used_tok.saturating_mul(100)) / w).min(100);
                    format!("{} ({pct}%)", format_tokens(w))
                }
                (None, Some(w)) => format_tokens(w),
                (_, None) => "Unknown".to_owned(),
            },
        ));
        if let Some(c) = ctx {
            let eff_val = match (effective, window) {
                (Some(eff), Some(w)) => {
                    let pct = ((eff.saturating_mul(100).saturating_add(w / 2)) / w).min(100);
                    format!("{} ({pct}%)", format_tokens(eff))
                }
                (Some(eff), None) => format_tokens(eff),
                (None, _) => format!("{}% target", c.ratio),
            };
            rows.push(("Handoff line".to_owned(), eff_val));
        }
        if let Some(d) = detail {
            if let Some(v) = d.input_tokens {
                rows.push(("Input".to_owned(), format_tokens(v)));
            }
            if let Some(v) = d.output_tokens {
                rows.push(("Output".to_owned(), format_tokens(v)));
            }
            if let Some(v) = d.cache_read_tokens {
                rows.push(("Cache read".to_owned(), format_tokens(v)));
            }
            if let Some(v) = d.cache_write_tokens {
                rows.push(("Cache write".to_owned(), format_tokens(v)));
            }
        }
        if let Some(probe) = state.visible_context_probe()
            && let Some(reusable) = probe.reusable_tokens
        {
            let reuse_val = match probe.input_tokens.filter(|&n| n > 0) {
                Some(input) => {
                    let pct = ((reusable.saturating_mul(100)) / input).min(100);
                    format!(
                        "{} / {} ({pct}%)",
                        format_tokens(reusable),
                        format_tokens(input)
                    )
                }
                None => format!("{} tokens", format_tokens(reusable)),
            };
            rows.push(("Cache reuse".to_owned(), reuse_val));
        }

        let show_bar = window.is_some();
        let has_pending = ctx.and_then(|c| c.pending.as_ref()).is_some();
        let has_limits_error = ctx.and_then(|c| c.limits_error.as_deref()).is_some();
        let pop_w = 276.0_f32.min(bounds.w);
        let mut pop_h = 34.0 + (rows.len() as f32) * 22.0;
        if show_bar {
            pop_h += 18.0;
        }
        if has_pending {
            pop_h += 22.0;
        }
        if has_limits_error {
            pop_h += 22.0;
        }
        // Threshold ratio controls + manual handoff action row
        pop_h += 42.0 + 36.0 + 8.0;

        let pop_x = usage_anchor_x
            .min(bounds.x + bounds.w - pop_w)
            .max(bounds.x);
        let pop_y = (bounds.y - pop_h - u).max(64.0);
        let pop_rect = Rect::new(pop_x, pop_y, pop_w, pop_h);
        let layered = scene.begin_overlay("composer:usage", pop_rect, 8.0);
        scene.glass(pop_rect, geom.radius_card, GlassTier::Thick);
        scene.push_hit(HitRegion {
            id: "composer:usage_popover".to_owned(),
            rect: pop_rect,
            cursor: CursorKind::Default,
            action: "composer:noop".to_owned(),
            payload: String::new(),
        });
        scene.text(
            pop_rect.x + 12.0,
            pop_rect.y + 10.0,
            "Context",
            theme.color(mode, "ink"),
            sm_tm.size,
            sm_tm.line_height,
            false,
            FontWeight::Semibold,
            false,
            Some(pop_w - 24.0),
        );
        let mut cy = pop_rect.y + 34.0;
        if let Some(win) = window {
            let track = Rect::new(pop_rect.x + 12.0, cy + 4.0, pop_w - 24.0, 5.0);
            scene.fill_rect(track, theme.color(mode, "sep"), 2.5);
            let used_tok = used.unwrap_or(0);
            let fill_frac = (used_tok as f32 / win as f32).clamp(0.0, 1.0);
            let fill_w = (track.w * fill_frac).max(if used_tok > 0 { 3.0 } else { 0.0 });
            let past_eff = effective.is_some_and(|eff| used_tok >= eff);
            scene.fill_rect(
                Rect::new(track.x, track.y, fill_w.min(track.w), track.h),
                theme.color(mode, if past_eff { "warn" } else { "accent" }),
                2.5,
            );
            if let Some(eff) = effective {
                let tick_frac = (eff as f32 / win as f32).clamp(0.0, 1.0);
                let tx = track.x + (track.w * tick_frac).round();
                scene.line(
                    tx,
                    track.y - 3.0,
                    tx,
                    track.y + track.h + 3.0,
                    theme.color(mode, "ink-2"),
                    1.5,
                );
            }
            cy += 18.0;
        }
        for (k, v) in &rows {
            scene.text(
                pop_rect.x + 12.0,
                cy,
                k.clone(),
                theme.color(mode, "ink-3"),
                xs_tm.size,
                xs_tm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(112.0),
            );
            let vw = measurer.measure_width(v, xs_tm.size, true);
            scene.text(
                (pop_rect.x + pop_w - 12.0 - vw).max(pop_rect.x + 124.0),
                cy,
                v.clone(),
                theme.color(mode, "ink"),
                xs_tm.size,
                xs_tm.line_height,
                true,
                FontWeight::Medium,
                false,
                Some(pop_w - 136.0),
            );
            cy += 22.0;
        }
        if let Some(pending) = ctx.and_then(|c| c.pending.as_ref()) {
            let note = match pending.ratio {
                Some(r) => format!("Queued for next safe step ({r}%)"),
                None => "Queued for next safe step".to_owned(),
            };
            scene.text(
                pop_rect.x + 12.0,
                cy,
                note,
                theme.color(mode, "accent"),
                xs_tm.size,
                xs_tm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(pop_w - 24.0),
            );
            cy += 22.0;
        }
        if let Some(err) = ctx.and_then(|c| c.limits_error.as_deref()) {
            scene.text(
                pop_rect.x + 12.0,
                cy,
                format!("Limits file ignored: {}", truncate_middle(err, 32)),
                theme.color(mode, "warn"),
                xs_tm.size,
                xs_tm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(pop_w - 24.0),
            );
            cy += 22.0;
        }

        // Threshold ratio selector row (presets + step)
        scene.line(
            pop_rect.x + 12.0,
            cy + 2.0,
            pop_rect.x + pop_w - 12.0,
            cy + 2.0,
            theme.color(mode, "sep"),
            1.0,
        );
        cy += 8.0;
        let current_ratio = ctx
            .and_then(|c| c.pending.as_ref().and_then(|p| p.ratio).or(Some(c.ratio)))
            .unwrap_or(60);
        scene.text(
            pop_rect.x + 12.0,
            cy,
            "Handoff threshold",
            theme.color(mode, "ink-3"),
            xs_tm.size,
            xs_tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(pop_w - 24.0),
        );
        cy += 16.0;
        let mut px = pop_rect.x + 12.0;
        let step_down = current_ratio.saturating_sub(5).max(10);
        let step_up = (current_ratio + 5).min(95);
        let ratio_choices: [(&str, u8, bool); 5] = [
            ("-5", step_down, false),
            ("40%", 40, current_ratio == 40),
            ("60%", 60, current_ratio == 60),
            ("80%", 80, current_ratio == 80),
            ("+5", step_up, false),
        ];
        for (lbl, target_ratio, selected) in ratio_choices {
            let pw = (measurer.measure_width(lbl, xs_tm.size, true) + 14.0).max(34.0);
            let pill = Rect::new(px, cy, pw, 20.0);
            let r = geom.capsule(pill.h);
            scene.fill_rect(
                pill,
                theme.color(mode, if selected { "accent" } else { "well" }),
                r,
            );
            let tw = measurer.measure_width(lbl, xs_tm.size, true);
            scene.text(
                pill.x + ((pill.w - tw) * 0.5).max(4.0),
                pill.y + (pill.h - xs_tm.line_height) * 0.5,
                lbl,
                theme.color(mode, if selected { "on-accent" } else { "ink" }),
                xs_tm.size,
                xs_tm.line_height,
                true,
                FontWeight::Medium,
                false,
                Some(pill.w - 4.0),
            );
            scene.push_hit(HitRegion {
                id: format!("composer:set_context_ratio:{lbl}:{target_ratio}"),
                rect: pill,
                cursor: CursorKind::Pointer,
                action: "composer:set_context_ratio".to_owned(),
                payload: target_ratio.to_string(),
            });
            px += pw + 6.0;
        }
        cy += 26.0;

        // Manual handoff action button
        let busy = state
            .active_runs
            .get(branch_id)
            .is_some_and(|r| matches!(r.phase, RunPhase::Running | RunPhase::Parked));
        let btn_rect = Rect::new(pop_rect.x + 12.0, cy, pop_w - 24.0, 26.0);
        let btn_r = geom.concentric(geom.radius_card, 8.0);
        if busy {
            scene.fill_rect(btn_rect, theme.color(mode, "well"), btn_r);
            scene.stroke_rect(btn_rect, theme.color(mode, "sep"), 0.5, btn_r, false);
        } else {
            scene.surface(btn_rect, btn_r, SurfaceTier::CardRaised, theme, mode);
        }
        let btn_label = if busy {
            "Hand off (available when idle)"
        } else {
            "Hand off now  (/handoff)"
        };
        let blw = measurer.measure_weighted(btn_label, xs_tm.size, false, FontWeight::Medium);
        scene.text(
            btn_rect.x + ((btn_rect.w - blw) * 0.5).max(8.0),
            btn_rect.y + (btn_rect.h - xs_tm.line_height) * 0.5,
            btn_label,
            theme.color(mode, if busy { "ink-3" } else { "ink" }),
            xs_tm.size,
            xs_tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(btn_rect.w - 12.0),
        );
        scene.push_hit(HitRegion {
            id: "composer:handoff".to_owned(),
            rect: btn_rect,
            cursor: if busy {
                CursorKind::Default
            } else {
                CursorKind::Pointer
            },
            action: if busy {
                "composer:noop".to_owned()
            } else {
                "composer:handoff".to_owned()
            },
            payload: String::new(),
        });
        if layered {
            scene.pop_layer();
        }
    }

    if composer.slash_menu_open && !approval_open && state.external_approval().is_none() {
        let cmds = composer.filtered_slash_commands(&draft.text);
        let available = ((bounds.y - u - 36.0) / 28.0).floor().max(0.0) as usize;
        let visible = cmds.len().min(SLASH_VISIBLE_ROWS).min(available);
        if visible > 0 {
            let selected = composer.slash_selected.min(cmds.len().saturating_sub(1));
            let first = (selected + 1).saturating_sub(visible);
            let menu_h = (visible as f32) * 28.0 + 8.0;
            let menu_rect = Rect::new(bounds.x, bounds.y - menu_h - u, bounds.w.min(420.0), menu_h);
            scene.fill_rect(
                menu_rect,
                theme.color(mode, "card-raised"),
                geom.radius_card,
            );
            scene.stroke_rect(
                menu_rect,
                theme.color(mode, "sep"),
                1.0,
                geom.radius_card,
                false,
            );
            scene.push_hit(HitRegion {
                id: "slash:menu".to_owned(),
                rect: menu_rect,
                cursor: CursorKind::Default,
                action: "composer:slash_menu".to_owned(),
                payload: String::new(),
            });
            for (idx, item) in cmds.iter().enumerate().skip(first).take(visible) {
                let row = Rect::new(
                    menu_rect.x + 4.0,
                    menu_rect.y + 4.0 + ((idx - first) as f32) * 28.0,
                    menu_rect.w - 8.0,
                    28.0,
                );
                if idx == selected {
                    scene.fill_rect(
                        row,
                        theme.color(mode, "bubble"),
                        geom.concentric(geom.radius_card, 4.0),
                    );
                }
                let x = row.x + 2.0 * u;
                let y = row.y + (row.h - sm_tm.line_height) / 2.0;
                let text_w = (row.w - 4.0 * u).max(0.0);
                let name_w = measurer
                    .measure_width(item.command, sm_tm.size, false)
                    .min(text_w * 0.65);
                scene.text(
                    x,
                    y,
                    item.command,
                    theme.color(mode, if idx == selected { "accent-ink" } else { "ink" }),
                    sm_tm.size,
                    sm_tm.line_height,
                    false,
                    FontWeight::Regular,
                    false,
                    None,
                );
                let desc_x = x + name_w + 2.0 * u;
                scene.push_clip(Rect::new(
                    desc_x,
                    row.y,
                    (x + text_w - desc_x).max(0.0),
                    row.h,
                ));
                scene.text(
                    desc_x,
                    y,
                    item.description,
                    theme.color(
                        mode,
                        if idx == selected {
                            "accent-ink"
                        } else {
                            "ink-3"
                        },
                    ),
                    sm_tm.size,
                    sm_tm.line_height,
                    false,
                    FontWeight::Regular,
                    false,
                    None,
                );
                scene.pop_clip();
                scene.push_hit(HitRegion {
                    id: format!("slash:{}", item.action),
                    rect: row,
                    cursor: CursorKind::Pointer,
                    action: "composer:run_slash".to_owned(),
                    payload: item.action.to_owned(),
                });
            }
        }
    }
}

/// Selectable recipient chip shown in the team main composer's multi-lead recipient picker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TeamRecipientChip {
    pub target: String,
    pub label: String,
    pub selected: bool,
    pub external: bool,
}

const RECIPIENT_STRIP_H: f32 = 28.0;

/// Computes total height for the team main composer (Post / Reply only; no Queue or Steer).
#[allow(clippy::too_many_arguments)]
pub fn team_composer_height(
    composer: &ComposerState,
    team_key: &str,
    reply_to: Option<(i64, &str)>,
    recipients: &[TeamRecipientChip],
    stage_h: f32,
    composer_w: f32,
    measurer: &dyn TextMeasurer,
    text_base: f32,
    offline: bool,
) -> f32 {
    let draft = composer.draft_for(team_key, "main");
    let tm = type_metrics(text_base, TypeStep::Base);
    let text_width = (composer_w - 24.0).max(80.0);
    let wrapped = if draft.text.is_empty() {
        1
    } else {
        measurer
            .wrap_lines(&draft.text, text_width, tm.size, false)
            .len()
    };
    let line_count = wrapped.max(2) as f32;
    let max_ta = (stage_h * 0.35).max(56.0);
    let textarea_h = (line_count * tm.line_height + 16.0).clamp(56.0, max_ta);
    let recip_h = if recipients.is_empty() {
        0.0
    } else {
        RECIPIENT_STRIP_H
    };
    let top_h = if offline || reply_to.is_some() {
        TOP_STRIP_H
    } else {
        0.0
    };
    recip_h + top_h + textarea_h + FOOTER_ROW_H
}

/// Renders the team main composer: multi-lead recipient picker + Post / Reply only,
/// with no Queue, no Steer, and no model menu.
#[allow(clippy::too_many_arguments)]
pub fn render_team_composer(
    composer: &ComposerState,
    team_key: &str,
    reply_to: Option<(i64, &str)>,
    recipients: &[TeamRecipientChip],
    bounds: Rect,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    offline: bool,
    modal_open: bool,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let sm_tm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs_tm = type_metrics(geom.text_base, TypeStep::Xs);
    let draft = composer.draft_for(team_key, "main");

    let mut cursor_y = bounds.y + u;
    if !recipients.is_empty() {
        let mut rx = bounds.x + 3.0 * u;
        let max_x = bounds.x + bounds.w - 3.0 * u;
        scene.text(
            rx,
            cursor_y + (RECIPIENT_STRIP_H - xs_tm.line_height) * 0.5,
            "To",
            theme.color(mode, "ink-3"),
            xs_tm.size,
            xs_tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(22.0),
        );
        rx += 22.0;
        for chip in recipients {
            let cw = (measurer.measure_width(&chip.label, xs_tm.size, false) + 14.0).max(40.0);
            if rx + cw > max_x {
                break;
            }
            let pill = Rect::new(rx, cursor_y + 4.0, cw, 20.0);
            let pr = geom.capsule(pill.h);
            scene.fill_rect(
                pill,
                theme.color(mode, if chip.selected { "bubble" } else { "well" }),
                pr,
            );
            scene.stroke_rect(
                pill,
                theme.color(mode, if chip.selected { "accent" } else { "sep" }),
                1.0,
                pr,
                false,
            );
            let lw = measurer.measure_width(&chip.label, xs_tm.size, false);
            scene.text(
                pill.x + ((pill.w - lw) * 0.5).max(5.0),
                pill.y + (pill.h - xs_tm.line_height) * 0.5,
                chip.label.clone(),
                theme.color(mode, if chip.selected { "accent-ink" } else { "ink-2" }),
                xs_tm.size,
                xs_tm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some((pill.w - 6.0).max(16.0)),
            );
            scene.push_hit(HitRegion {
                id: format!("team:recipient:{}", chip.target),
                rect: pill,
                cursor: CursorKind::Pointer,
                action: "team:toggle_recipient".to_owned(),
                payload: chip.target.clone(),
            });
            rx += cw + 6.0;
        }
        cursor_y += RECIPIENT_STRIP_H;
    }
    if offline {
        let strip_color = theme.color(mode, "warn");
        scene.icon(
            IconId::Warning,
            Rect::new(
                bounds.x + 3.0 * u,
                cursor_y + (TOP_STRIP_H - 14.0) * 0.5,
                14.0,
                14.0,
            ),
            strip_color,
            1.5,
        );
        scene.text(
            bounds.x + 3.0 * u + 18.0,
            cursor_y + (TOP_STRIP_H - xs_tm.line_height) * 0.5,
            "Offline",
            strip_color,
            xs_tm.size,
            xs_tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((bounds.w - 6.0 * u - 18.0).max(40.0)),
        );
        cursor_y += TOP_STRIP_H;
    } else if let Some((msg_id, sender)) = reply_to {
        let strip_color = theme.color(mode, "accent");
        let label = format!("Replying to #{msg_id} · {sender}");
        let cancel_w = 52.0;
        let text_x = bounds.x + 3.0 * u;
        let text_w = (bounds.x + bounds.w - 3.0 * u - cancel_w - text_x).max(40.0);
        scene.text(
            text_x,
            cursor_y + (TOP_STRIP_H - xs_tm.line_height) * 0.5,
            label,
            strip_color,
            xs_tm.size,
            xs_tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(text_w),
        );
        let cancel_rect = Rect::new(
            bounds.x + bounds.w - 3.0 * u - 48.0,
            cursor_y + 2.0,
            48.0,
            20.0,
        );
        scene.text(
            cancel_rect.x + 6.0,
            cancel_rect.y + (cancel_rect.h - xs_tm.line_height) * 0.5,
            "Cancel",
            theme.color(mode, "ink-3"),
            xs_tm.size,
            xs_tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(cancel_rect.w - 8.0),
        );
        scene.push_hit(HitRegion {
            id: "team:cancel_reply".to_owned(),
            rect: cancel_rect,
            cursor: CursorKind::Pointer,
            action: "team:cancel_reply".to_owned(),
            payload: String::new(),
        });
        cursor_y += TOP_STRIP_H;
    }

    let textarea_h = (bounds.y + bounds.h - FOOTER_ROW_H - cursor_y).max(36.0);
    let ta_rect = Rect::new(
        bounds.x + 3.0 * u,
        cursor_y + u,
        (bounds.w - 6.0 * u).max(0.0),
        (textarea_h - 2.0 * u).max(24.0),
    );
    scene.push_anchor(DomAnchor::composer(
        "vf-composer",
        ta_rect,
        !modal_open && bounds.w > 80.0,
    ));

    let footer = Rect::new(
        bounds.x,
        bounds.y + bounds.h - FOOTER_ROW_H,
        bounds.w,
        FOOTER_ROW_H,
    );
    scene.line(
        footer.x + u,
        footer.y,
        footer.x + footer.w - u,
        footer.y,
        theme.color(mode, "sep"),
        1.0,
    );

    let hint = match reply_to {
        Some((msg_id, _)) => format!("Reply to #{msg_id} · Enter to send"),
        None => String::new(),
    };
    let can_post = !offline && !draft.text.trim().is_empty();
    let btn_label = match (reply_to.is_some(), can_post) {
        (true, true) => "Reply  ↵",
        (true, false) => "Reply",
        (false, true) => "Post  ↵",
        (false, false) => "Post",
    };
    let btn_w = measure_seat_button(measurer, sm_tm.size, btn_label, false);
    let btn_rect = Rect::new(
        footer.x + footer.w - 3.0 * u - btn_w,
        footer.y + 5.0,
        btn_w,
        BTN_H,
    );

    scene.text(
        footer.x + 3.0 * u,
        footer.y + (footer.h - xs_tm.line_height) * 0.5,
        hint,
        theme.color(mode, "ink-3"),
        xs_tm.size,
        xs_tm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some((btn_rect.x - (footer.x + 3.0 * u) - 8.0).max(40.0)),
    );

    let radius = geom.capsule(btn_rect.h);
    let (fill, fg, action) = if can_post {
        ("accent", "on-accent", "composer:send")
    } else {
        ("well", "ink-3", "composer:noop")
    };
    scene.fill_rect(btn_rect, theme.color(mode, fill), radius);
    let lw = measurer.measure_width(btn_label, sm_tm.size, false);
    scene.text(
        btn_rect.x + ((btn_rect.w - lw) * 0.5).max(8.0),
        btn_rect.y + (btn_rect.h - sm_tm.line_height) * 0.5,
        btn_label,
        theme.color(mode, fg),
        sm_tm.size,
        sm_tm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some((btn_rect.w - 12.0).max(16.0)),
    );
    if action != "composer:noop" {
        scene.push_hit(HitRegion {
            id: "composer:primary_btn".to_owned(),
            rect: btn_rect,
            cursor: CursorKind::Pointer,
            action: action.to_owned(),
            payload: String::new(),
        });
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
        let target = |op: &str, head: Option<i64>| SendTarget {
            kind: SubmitKind::Prompt,
            turn_key: format!("turn-{op}"),
            head_node_id: head,
            op_id: op.to_owned(),
        };
        let snap = comp.draft_for("s1", "main");
        comp.begin_pending_send("s1", "main", target("op-inst-1", Some(7)), snap);
        assert!(comp.draft_for("s1", "main").text.is_empty());
        assert!(comp.fail_pending_send("op-inst-1", true));
        let restored = comp.draft_for("s1", "main");
        assert_eq!(restored.text, "retry me");
        assert_eq!(restored.attachments.len(), 1);
        assert_eq!(
            restored.retry.as_ref().map(|t| t.op_id.as_str()),
            Some("op-inst-1")
        );
        assert_eq!(
            restored.retry.as_ref().and_then(|t| t.head_node_id),
            Some(7)
        );

        comp.set_draft_text("s1", "main", "edited text".to_owned());
        assert_eq!(comp.draft_for("s1", "main").retry, None);

        let second = comp.draft_for("s1", "main");
        comp.begin_pending_send("s1", "main", target("op-inst-2", Some(8)), second);
        comp.set_draft_text("s1", "main", "user typed new message".to_owned());
        assert!(!comp.fail_pending_send("op-inst-2", true));
        assert_eq!(comp.draft_for("s1", "main").text, "user typed new message");
        assert_eq!(comp.stashed_count("s1", "main"), 1);

        let third = comp.draft_for("s1", "main");
        comp.begin_pending_send("s1", "main", target("op-inst-3", Some(9)), third);
        let back = comp.draft_for("s1", "main");
        assert_eq!(back.text, "edited text");
        assert_eq!(
            back.retry.as_ref().map(|t| t.op_id.as_str()),
            Some("op-inst-2")
        );
        assert_eq!(back.retry.as_ref().and_then(|t| t.head_node_id), Some(8));
        assert_eq!(comp.stashed_count("s1", "main"), 0);

        assert!(!comp.fail_pending_send("op-inst-3", false));
        assert_eq!(comp.stashed_count("s1", "main"), 1);
        comp.clear_draft("s1", "main");
        assert!(comp.restore_stashed("s1", "main"));
        let non_retry = comp.draft_for("s1", "main");
        assert_eq!(non_retry.text, "user typed new message");
        assert_eq!(non_retry.retry, None);
    }

    #[test]
    fn slash_names_stay_whole_with_only_the_first_frame_width_table() {
        use vf_gpui::scene::DrawCommand;

        let mut app = crate::app::VfWebApp::new(ThemeMode::Light, false);
        app.load_path_snapshot(
            serde_json::from_value(serde_json::json!({
                "addr": {"session": "s1", "branch": "main"}, "head": null, "rev": 1, "plugins": [],
            }))
            .unwrap_or_else(|err| panic!("fixture snapshot: {err}")),
        );
        // Wider than the built in estimate, as a real face is, and no exact string widths yet.
        let chars: String = (' '..='~').collect();
        let advances = vec![64.0; chars.chars().count()];
        if let Err(err) =
            app.measurer
                .insert_face(false, FontWeight::Regular, 100.0, &chars, &advances)
        {
            panic!("face table: {err}");
        }
        for name in ["/tree", "/recovery"] {
            app.dispatch_ui_event(crate::app::UiEvent::ComposerInput {
                text: name.to_owned(),
            });
            let frame = app.render_frame(1280.0, 900.0, 1.0);
            let mut clips: Vec<Rect> = Vec::new();
            let mut drawn = None;
            for cmd in &frame.scene.commands {
                match cmd {
                    DrawCommand::PushClip { rect } => clips.push(*rect),
                    DrawCommand::PopClip => {
                        clips.pop();
                    }
                    DrawCommand::Text {
                        x,
                        text,
                        size,
                        max_width,
                        ..
                    } if text == name => {
                        let width = app.measurer.measure_width(name, *size, false);
                        assert!(max_width.is_none(), "{name} must not be squeezed");
                        for clip in &clips {
                            assert!(
                                clip.x <= *x && clip.x + clip.w >= x + width,
                                "{name} is clipped by {clip:?}"
                            );
                        }
                        drawn = Some(x + width);
                    }
                    DrawCommand::Text { x, text, .. } if drawn.is_some() && text != name => {
                        let name_end = drawn.unwrap_or_default();
                        assert!(*x >= name_end, "the description overlaps {name}");
                        break;
                    }
                    _ => {}
                }
            }
            assert!(drawn.is_some(), "{name} is not in the slash menu");
        }
    }
}
