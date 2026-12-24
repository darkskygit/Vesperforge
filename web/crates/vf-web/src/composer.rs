use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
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
    /// Decoded size of an image, when the browser could read it.
    #[serde(default)]
    pub size: Option<[u32; 2]>,
    /// Handle of the browser's local preview, drawn until the upload returns a content hash.
    #[serde(default)]
    pub preview: Option<String>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) plugin_run: Option<crate::app::PluginRunRequest>,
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

/// A builtin command only a single agent can run. A team and a read only member view hide it.
pub fn is_solo_only_slash(cmd: &str) -> bool {
    matches!(cmd, "/tree" | "/fork" | "/rewind" | "/handoff" | "/review" | "/btw" | "/plan" | "/memory")
}

pub const BUILTIN_SLASH_COMMANDS: &[SlashCommandItem<'static>] = &[
    SlashCommandItem {
        command: "/tree",
        description: "Open the session tree",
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
        command: "/plan",
        description: "Toggle Plan mode or plan a prompt",
        action: "/plan",
    },
    SlashCommandItem {
        command: "/memory",
        description: "Show what this project remembers",
        action: "/memory",
    },
    SlashCommandItem {
        command: "/rewind",
        description: "Rewind to before the last turn",
        action: "/rewind",
    },
    SlashCommandItem {
        command: "/handoff",
        description: "Compact context into a handoff checkpoint",
        action: "/handoff",
    },
    SlashCommandItem {
        command: "/btw",
        description: "Ask a side question that stays out of the history",
        action: "/btw",
    },
    SlashCommandItem {
        command: "/review",
        description: "Review the changes with a clean context",
        action: "/review",
    },
];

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
    /// Branch is writing a branch summary: submitting queues the draft until the summary lands.
    Queue,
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
        RunPhase::Running if state.run_is_summary(branch_id) => ComposerRoute::Queue,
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

/// Whether `branch_id` is running or waits on a sandbox denial with a known `turn_key`, enabling `Queue` and `Steer now`.
pub fn can_queue(state: &ClientState, branch_id: &str) -> bool {
    state
        .active_runs
        .get(branch_id)
        .is_some_and(|r| r.phase == RunPhase::Running || state.branch_has_sandbox_grant(branch_id))
        && state.run_turn_key(branch_id).is_some_and(|k| !k.is_empty())
}

/// Placeholder text shown in the Composer textarea for the current branch state.
pub fn composer_placeholder(state: &ClientState, branch_id: &str) -> &'static str {
    if state
        .active_question()
        .is_some_and(|q| q.question.allow_custom)
    {
        return "Answer";
    }
    match composer_route(state, branch_id) {
        ComposerRoute::Steer { .. } => "Steer or queue",
        ComposerRoute::Prompt
        | ComposerRoute::Queue
        | ComposerRoute::Reply { .. }
        | ComposerRoute::Inspect { .. }
        | ComposerRoute::StopOnly => {
            if state
                .permissions
                .as_ref()
                .is_some_and(|p| p.mode == crate::state::PermissionMode::Plan)
            {
                "Plan, or type / for commands"
            } else {
                "Ask, or type / for commands"
            }
        }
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
    /// Lines the host's own text field wraps the draft to, with the text and width it measured.
    pub dom_wrap: Option<DomWrap>,
    next_queue_id: u64,
}

/// A wrap count the host measured in its text field. While the draft and the field width still
/// match it sets the lines the deck shows, so the field holds exactly what the host wraps.
#[derive(Clone, Debug, PartialEq)]
pub struct DomWrap {
    pub text: String,
    pub width: f32,
    pub lines: usize,
}

impl DomWrap {
    pub(crate) fn lines_for(&self, text: &str, width: f32) -> Option<usize> {
        (self.text == text && (self.width - width).abs() < 0.5).then_some(self.lines)
    }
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
            dom_wrap: None,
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
        entry.attachments.clear();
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

    pub fn has_attachment(&self, session_uid: &str, branch_id: &str, id: &str) -> bool {
        self.drafts
            .get(&(session_uid.to_owned(), branch_id.to_owned()))
            .is_some_and(|d| d.attachments.iter().any(|a| a.id == id))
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

    /// Removes the sent steer the kernel just picked up. Returns whether one matched.
    pub fn pop_injected_sent_steer(&mut self, session_uid: &str, branch_id: &str, body: &str) -> bool {
        if let Some(entry) = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))
            && let Some(pos) = entry
                .sent_steers
                .iter()
                .position(|s| s.confirmed && s.text == body)
        {
            entry.sent_steers.remove(pos);
            return true;
        }
        false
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
        // A queued item holds what `can_send` holds: an upload in flight or a failed one.
        let has_pending = self.drafts.get(&key).is_some_and(|d| {
            d.attachments.iter().any(|a| {
                matches!(
                    a.state,
                    AttachmentUploadState::Uploading { .. } | AttachmentUploadState::Failed { .. }
                )
            })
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
                plugin_run: None,
            });
            id
        };
        self.slash_completed();
        Some(id)
    }

    pub(crate) fn enqueue_plugin_run(&mut self, session: &str, branch: &str, run: crate::app::PluginRunRequest) {
        self.drafts.entry((session.into(), branch.into())).or_default().queued.push(QueuedMessage {
            id: run.op.clone(), text: run.summary.clone(), attachments: Vec::new(), plugin_run: Some(run),
        });
    }

    pub(crate) fn queued_plugin_run(&self, session: &str, branch: &str, instance: &str) -> Option<&QueuedMessage> {
        self.drafts.get(&(session.into(), branch.into()))?.queued.iter()
            .find(|message| message.plugin_run.as_ref().is_some_and(|run| run.instance == instance))
    }

    /// The item `take_front_queued` takes next, left in place.
    pub fn front_queued(&self, session_uid: &str, branch_id: &str) -> Option<&QueuedMessage> {
        let entry = self
            .drafts
            .get(&(session_uid.to_owned(), branch_id.to_owned()))?;
        let pos = Self::front_queued_pos(entry)?;
        entry.queued.get(pos)
    }

    pub fn take_front_queued(
        &mut self,
        session_uid: &str,
        branch_id: &str,
    ) -> Option<QueuedMessage> {
        let entry = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))?;
        let pos = Self::front_queued_pos(entry)?;
        Some(entry.queued.remove(pos))
    }

    fn front_queued_pos(entry: &BranchDraft) -> Option<usize> {
        if entry.queue_paused {
            return None;
        }
        // The item open in the composer stays until the edit is saved or dropped.
        let editing = entry.editing_queue_id.as_deref();
        entry.queued.iter().position(|q| Some(q.id.as_str()) != editing)
    }

    pub fn queued_by_id(&self, session_uid: &str, branch_id: &str, id: &str) -> Option<&QueuedMessage> {
        self.drafts
            .get(&(session_uid.to_owned(), branch_id.to_owned()))?
            .queued
            .iter()
            .find(|q| q.id == id)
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
        let Some(item) = entry.queued.iter().find(|q| q.id == id && q.plugin_run.is_none()).cloned() else {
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

    /// Drops the edit of a queued item. The item keeps its text and place.
    pub fn cancel_queue_edit(&mut self, session_uid: &str, branch_id: &str) -> bool {
        let Some(entry) = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))
        else {
            return false;
        };
        if entry.editing_queue_id.take().is_none() {
            return false;
        }
        entry.text.clear();
        entry.attachments.clear();
        entry.retry = None;
        entry.expanded_slash = false;
        self.slash_completed();
        true
    }

    /// Removes a queued item and returns it with its index, so `restore_queued` can undo it.
    pub fn delete_queued(
        &mut self,
        session_uid: &str,
        branch_id: &str,
        id: &str,
    ) -> Option<(usize, QueuedMessage)> {
        let entry = self
            .drafts
            .get_mut(&(session_uid.to_owned(), branch_id.to_owned()))?;
        let pos = entry.queued.iter().position(|q| q.id == id)?;
        let item = entry.queued.remove(pos);
        if entry.editing_queue_id.as_deref() == Some(id) {
            entry.editing_queue_id = None;
            entry.text.clear();
            entry.attachments.clear();
        }
        if entry.queued.is_empty() {
            entry.queue_paused = false;
        }
        Some((pos, item))
    }

    /// Puts a deleted queued item back at its index.
    pub fn restore_queued(
        &mut self,
        session_uid: &str,
        branch_id: &str,
        index: usize,
        item: QueuedMessage,
    ) {
        let entry = self
            .drafts
            .entry((session_uid.to_owned(), branch_id.to_owned()))
            .or_default();
        if entry.queued.iter().any(|q| q.id == item.id) {
            return;
        }
        let at = index.min(entry.queued.len());
        entry.queued.insert(at, item);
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
        // An upload in flight or a failed one holds the send: a failed file is sent again or
        // removed, never dropped without a word.
        let has_pending = d.attachments.iter().any(|a| {
            matches!(
                a.state,
                AttachmentUploadState::Uploading { .. } | AttachmentUploadState::Failed { .. }
            )
        });
        !has_pending && (!d.text.trim().is_empty() || has_ready_att)
    }

    /// The slash commands matching `text`. `hide_solo` leaves out the ones only a single agent
    /// can run, for a team or a read only member view.
    pub fn filtered_slash_commands(&self, text: &str, hide_solo: bool) -> Vec<SlashCommandItem<'_>> {
        let query = text.trim().to_ascii_lowercase();
        BUILTIN_SLASH_COMMANDS
            .iter()
            .copied()
            .filter(|cmd| !(hide_solo && is_solo_only_slash(cmd.command)))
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
        hide_solo: bool,
    ) -> ComposerKeyOutcome {
        if self.is_composing || dom_is_composing || key_code == 229 {
            return ComposerKeyOutcome::IgnoreIme;
        }

        let current_text = self.draft_for(session_uid, branch_id).text;
        if self.slash_menu_open {
            let matches = self.filtered_slash_commands(&current_text, hide_solo);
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
            _ => ComposerKeyOutcome::PassThrough,
        }
    }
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

/// Selectable recipient chip shown in the team main composer's multi-lead recipient picker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TeamRecipientChip {
    pub target: String,
    pub label: String,
    pub selected: bool,
    pub external: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::layout::Rect;
    use vf_gpui::scene::FontWeight;
    use vf_gpui::text::TextMeasurer;
    use vf_gpui::theme::ThemeMode;

    #[test]
    fn the_item_open_for_editing_is_skipped_when_the_run_ends() {
        let mut comp = ComposerState::new();
        for text in ["first", "second"] {
            comp.set_draft_text("s1", "main", text.to_owned());
            comp.enqueue_draft("s1", "main");
        }
        assert!(comp.edit_queued("s1", "main", "q-1"));
        // Queue ids start at `q-1`, so `q-1` is the first item.
        let sent = comp.take_front_queued("s1", "main").map(|q| q.text);
        assert_eq!(sent.as_deref(), Some("second"), "the run end skips the item open for editing");
        assert!(comp.take_front_queued("s1", "main").is_none(), "the item open for editing is not sent");
        assert_eq!(comp.draft_for("s1", "main").queued.len(), 1);
        assert!(comp.cancel_queue_edit("s1", "main"));
        assert_eq!(comp.take_front_queued("s1", "main").map(|q| q.text).as_deref(), Some("first"));
    }

    #[test]
    fn ime_composition_and_keycode_229_never_submit_on_enter() {
        let mut comp = ComposerState::new();
        comp.set_draft_text("s1", "main", "nihao".to_owned());

        assert_eq!(
            comp.handle_key_down("s1", "main", "Enter", false, 229, false, false),
            ComposerKeyOutcome::IgnoreIme
        );
        comp.is_composing = true;
        assert_eq!(
            comp.handle_key_down("s1", "main", "Enter", false, 13, true, false),
            ComposerKeyOutcome::IgnoreIme
        );
        comp.is_composing = false;
        assert_eq!(
            comp.handle_key_down("s1", "main", "Enter", true, 13, false, false),
            ComposerKeyOutcome::InsertNewline
        );
        assert_eq!(
            comp.handle_key_down("s1", "main", "Enter", false, 13, false, false),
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
                size: None,
                preview: None,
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
        assert!(!comp.can_send("s1", "main", false), "a failed file holds the send until it is retried or removed");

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
                size: None,
                preview: None,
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
        // The empty session runs a single agent, which offers `/tree`.
        app.launchpad_team = None;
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
            // The slash menu draws on the overlay layer, above the `/btw` card.
            for cmd in &frame.scene.overlay {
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
                    } if text == name && drawn.is_none() => {
                        let width = app.measurer.measure_width(name, *size, false, FontWeight::Regular);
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
