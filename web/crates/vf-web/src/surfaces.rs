//! Every overlay surface of the workbench and the rules that open, close and layer it.
//!
//! A new dialog, menu or popover adds one `SurfaceId` and answers each `match` below. The
//! overlay checks in `VfWebApp`, the outside press, the hit action and the `Esc` chain all read
//! this table, so a surface cannot be missed by one of them.

use crate::app::VfWebApp;

/// How a surface stacks over the workbench.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LayerKind {
    /// Holds the whole workbench until the user answers it.
    BlockingDialog,
    /// Covers the composer: the viewer, the palette, the host menu and the team dialogs.
    ModalOverlay,
    /// Anchored to the composer and owns `Tab` and `Mod+Enter`.
    ComposerPopover,
    /// An anchored menu, the process list or the workspace path editor.
    TransientMenu,
}

/// What closes a surface besides its own controls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dismiss {
    /// Only an answer closes it. Its own key handler sends the answer.
    Answer,
    /// Only its own controls and keys close it.
    Own,
    /// A press outside every hit region closes it.
    OutsidePress,
    /// Any hit action outside `keep_open_for_action` closes it, and so does an outside press.
    OtherAction,
}

/// The static rules of one surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SurfaceSpec {
    pub layer: LayerKind,
    pub dismiss: Dismiss,
    /// The composer takes no input while the surface is open.
    pub blocks_composer_input: bool,
    /// The single keys of the Changes drawer go to the surface instead.
    pub blocks_drawer_keys: bool,
    /// `Esc` closes the open surface with the highest priority. `None` when an earlier key
    /// handler owns its `Esc`.
    pub esc_priority: Option<u8>,
}

macro_rules! surfaces {
    ($($name:ident),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub(crate) enum SurfaceId {
            $($name),+
        }

        impl SurfaceId {
            /// Every surface, each once, in declaration order.
            pub(crate) const ALL: &'static [SurfaceId] = &[$(SurfaceId::$name),+];
        }
    };
}

// Blocking dialogs first, then the rest from the highest `Esc` priority to the lowest.
surfaces! {
    SecurityDialog,
    ApprovalDialog,
    PluginConfirmation,
    Rollback,
    IrreversibleRevertDialog,
    ApplyDialog,
    ArchiveWorktreeDialog,
    RetireTeamMember,
    ArchiveTeam,
    PluginPicker,
    ContextMenu,
    Viewer,
    TreeNavigator,
    WorkspaceEditor,
    CommandPalette,
    Shortcuts,
    GlobalRailMore,
    PluginTabs,
    Processes,
    CardMenu,
    SplitMenu,
    TurnMenu,
    FileActionMenu,
    SessionsMenu,
    SessionsNewMenu,
    RecipientMenu,
    WorkspaceMenu,
    PermissionMenu,
    MentionMenu,
    SlashMenu,
    ModelMenu,
    TeamModelMenu,
    TeamContextPopover,
    UsagePopover,
    HostMenu,
}

const fn spec(
    layer: LayerKind,
    dismiss: Dismiss,
    blocks_composer_input: bool,
    esc_priority: Option<u8>,
) -> SurfaceSpec {
    SurfaceSpec { layer, dismiss, blocks_composer_input, blocks_drawer_keys: true, esc_priority }
}

impl SurfaceId {
    pub(crate) const fn spec(self) -> SurfaceSpec {
        use Dismiss::*;
        use LayerKind::*;
        match self {
            Self::SecurityDialog
            | Self::ApprovalDialog
            | Self::PluginConfirmation
            | Self::Rollback
            | Self::IrreversibleRevertDialog
            | Self::ApplyDialog
            | Self::ArchiveWorktreeDialog
            | Self::RetireTeamMember
            | Self::ArchiveTeam => spec(BlockingDialog, Answer, true, None),
            Self::TreeNavigator => spec(ModalOverlay, OtherAction, true, Some(22)),
            Self::Viewer => spec(ModalOverlay, OutsidePress, true, Some(23)),
            // Above the viewer it can open on. The composer takes no input under it.
            Self::ContextMenu => spec(TransientMenu, OtherAction, true, Some(24)),
            Self::WorkspaceEditor => spec(TransientMenu, OtherAction, false, Some(21)),
            Self::CommandPalette => spec(ModalOverlay, OtherAction, true, Some(20)),
            Self::Shortcuts => spec(ModalOverlay, OtherAction, true, Some(19)),
            Self::GlobalRailMore => spec(TransientMenu, OtherAction, false, Some(18)),
            Self::PluginPicker => spec(TransientMenu, OtherAction, true, Some(25)),
            Self::PluginTabs => spec(TransientMenu, OtherAction, false, Some(17)),
            Self::Processes => spec(TransientMenu, OtherAction, true, Some(16)),
            Self::CardMenu => spec(TransientMenu, OtherAction, false, Some(15)),
            Self::SplitMenu => spec(TransientMenu, OtherAction, false, Some(14)),
            Self::TurnMenu => spec(TransientMenu, OtherAction, false, Some(13)),
            Self::FileActionMenu => spec(TransientMenu, OtherAction, false, Some(12)),
            Self::SessionsMenu => spec(TransientMenu, OtherAction, false, Some(11)),
            Self::SessionsNewMenu => spec(TransientMenu, OtherAction, false, Some(10)),
            Self::RecipientMenu => spec(TransientMenu, OtherAction, false, Some(9)),
            Self::WorkspaceMenu => spec(TransientMenu, OtherAction, false, Some(8)),
            Self::PermissionMenu => spec(ComposerPopover, OtherAction, false, Some(7)),
            Self::MentionMenu => spec(ComposerPopover, OtherAction, false, Some(6)),
            Self::SlashMenu => spec(ComposerPopover, Own, false, Some(5)),
            Self::ModelMenu => spec(ComposerPopover, OtherAction, false, Some(4)),
            Self::TeamModelMenu => spec(TransientMenu, OtherAction, false, Some(3)),
            Self::TeamContextPopover => spec(TransientMenu, OtherAction, false, Some(2)),
            Self::UsagePopover => spec(ComposerPopover, OtherAction, false, Some(1)),
            Self::HostMenu => spec(ModalOverlay, OutsidePress, true, Some(0)),
        }
    }

    pub(crate) fn is_open(self, app: &VfWebApp) -> bool {
        match self {
            Self::SecurityDialog => app.dialogs.is_open(),
            Self::ApprovalDialog => app.approval_dialog_open,
            Self::PluginConfirmation => app.plugin_views.confirmation.is_some(),
            Self::Rollback => app.rollback.is_some(),
            Self::IrreversibleRevertDialog => app.irreversible_revert_dialog.is_some(),
            Self::ApplyDialog => app.apply_dialog.is_some(),
            Self::ArchiveWorktreeDialog => app.archive_worktree_dialog.is_some(),
            Self::RetireTeamMember => app.retire_member.is_some(),
            Self::ArchiveTeam => app.archive_team.is_some(),
            Self::TreeNavigator => app.tree_nav.is_visible(),
            Self::Viewer => app.viewer.is_open(),
            Self::ContextMenu => app.context_menu.is_some(),
            Self::WorkspaceEditor => app.workspace_editor.is_some(),
            Self::CommandPalette => app.command_palette_open,
            Self::Shortcuts => app.shortcuts_open,
            Self::Processes => app.processes.open,
            Self::SplitMenu => app.fold.split_menu_for.is_some(),
            Self::TurnMenu => app.turn_menu.is_some() || app.turn_detail.menu,
            Self::FileActionMenu => app.file_action_menu.is_some(),
            Self::PluginPicker => app.page_interaction.picker.is_some(),
            Self::PluginTabs => app.plugin_views.overflow,
            Self::GlobalRailMore => app.global.more,
            Self::CardMenu => app.state.card_menu_open.is_some(),
            Self::SessionsMenu => app.sessions.menu.is_some(),
            Self::SessionsNewMenu => app.sessions_new_menu_open,
            Self::RecipientMenu => app.recipient_menu_open,
            Self::WorkspaceMenu => app.workspace_menu_open,
            Self::PermissionMenu => app.permission_menu_open,
            Self::MentionMenu => app.mention_open,
            Self::SlashMenu => app.composer.slash_menu_open,
            Self::ModelMenu => app.composer.model_menu_open,
            Self::TeamModelMenu => {
                app.team_model_menu_open
                    && app.team_context_member.as_deref().is_some_and(|uid| app.can_pick_team_member_model(uid))
            }
            Self::TeamContextPopover => app.team_context_member.is_some(),
            Self::UsagePopover => app.composer.usage_popover_open,
            Self::HostMenu => app.host_menu_open,
        }
    }

    /// Closes the surface without answering it. A security dialog stays, since only its answer
    /// closes it.
    pub(crate) fn close(self, app: &mut VfWebApp) {
        match self {
            Self::SecurityDialog => {}
            Self::ApprovalDialog => app.approval_dialog_open = false,
            Self::PluginConfirmation => {
                app.plugin_views.confirmation = None;
                app.plugin_views.run_after_edit = None;
            }
            Self::Rollback => app.close_rollback(),
            Self::IrreversibleRevertDialog => app.irreversible_revert_dialog = None,
            Self::ApplyDialog => app.apply_dialog = None,
            Self::ArchiveWorktreeDialog => app.archive_worktree_dialog = None,
            Self::RetireTeamMember => app.retire_member = None,
            Self::ArchiveTeam => app.archive_team = None,
            Self::TreeNavigator => app.close_tree(),
            Self::Viewer => app.viewer.close(app.now_ms),
            Self::ContextMenu => app.context_menu = None,
            Self::WorkspaceEditor => app.workspace_editor = None,
            Self::CommandPalette => app.command_palette_open = false,
            Self::Shortcuts => app.shortcuts_open = false,
            Self::Processes => app.processes.open = false,
            Self::SplitMenu => app.fold.split_menu_for = None,
            Self::TurnMenu => { app.turn_menu = None; app.turn_detail.menu = false; }
            Self::FileActionMenu => app.file_action_menu = None,
            Self::PluginPicker => app.close_picker(),
            Self::PluginTabs => app.plugin_views.overflow = false,
            Self::GlobalRailMore => app.global.more = false,
            Self::CardMenu => app.state.card_menu_open = None,
            Self::SessionsMenu => app.sessions.menu = None,
            Self::SessionsNewMenu => app.sessions_new_menu_open = false,
            Self::RecipientMenu => app.recipient_menu_open = false,
            Self::WorkspaceMenu => app.workspace_menu_open = false,
            Self::PermissionMenu => app.permission_menu_open = false,
            Self::MentionMenu => {
                app.mention_open = false;
                app.mention_selected = 0;
            }
            Self::SlashMenu => app.composer.slash_menu_open = false,
            Self::ModelMenu => app.composer.model_menu_open = false,
            Self::TeamModelMenu => {
                app.team_model_menu_open = false;
                app.team_model_menu_scroll = 0.0;
            }
            Self::TeamContextPopover => app.close_team_context_popover(),
            Self::UsagePopover => app.composer.usage_popover_open = false,
            Self::HostMenu => {
                app.host_menu_open = false;
                app.state.popover_overflow_plugin = None;
            }
        }
    }

    /// The hit actions that act inside an `OtherAction` surface and so keep it open. Every other
    /// surface ignores hit actions here.
    pub(crate) fn keep_open_for_action(self, action: &str) -> bool {
        match self {
            Self::SecurityDialog
            | Self::ApprovalDialog
            | Self::PluginConfirmation
            | Self::Rollback
            | Self::IrreversibleRevertDialog
            | Self::ApplyDialog
            | Self::ArchiveWorktreeDialog
            | Self::RetireTeamMember
            | Self::ArchiveTeam
            | Self::Viewer
            | Self::SlashMenu
            | Self::HostMenu => true,
            Self::TreeNavigator => action.starts_with("nav:"),
            Self::ContextMenu => matches!(action, "ctx:item" | "ctx:noop"),
            Self::WorkspaceEditor => matches!(
                action,
                "launchpad:workspace_edit" | "launchpad:ws_input_bg" | "launchpad:ws_menu_bg" | "launchpad:ws_pick"
            ),
            Self::CommandPalette => matches!(action, "palette:run" | "palette:panel" | "composer:noop"),
            Self::Shortcuts => action == "shortcuts:close",
            Self::Processes => action.starts_with("proc:"),
            Self::SplitMenu => matches!(
                action,
                "approval:split_menu" | "approval:split_menu_bg" | "approval:allow_session"
            ),
            Self::TurnMenu => matches!(action, "turn:more_menu" | "detail:menu"),
            Self::FileActionMenu => action == "diff:file_menu",
            Self::PluginPicker => action.starts_with("view:picker") || action == "view:button",
            Self::PluginTabs => matches!(action, "view:overflow" | "view:overflow_body"),
            Self::GlobalRailMore => matches!(action, "global:more" | "global:more_body"),
            Self::CardMenu => matches!(action, "card:menu" | "rollback:open"),
            Self::SessionsMenu => matches!(action, "sessions:menu" | "sessions:noop"),
            Self::SessionsNewMenu => matches!(action, "sessions:new_menu" | "sessions:noop"),
            Self::RecipientMenu => {
                matches!(action, "team:recipient_menu" | "team:toggle_recipient" | "team:toggle_external_inbox" | "composer:menu_bg")
            }
            Self::WorkspaceMenu => {
                matches!(action, "launchpad:workspace_menu" | "launchpad:set_workspace" | "composer:menu_bg")
            }
            Self::PermissionMenu => matches!(
                action,
                "composer:perm_menu"
                    | "topbar:danger_badge"
                    | "composer:permission_current"
                    | "composer:set_permission"
                    | "launchpad:team_preset"
                    | "composer:menu_bg"
                    | "perm:revoke"
                    | "composer:perm_menu_noop"
            ),
            Self::MentionMenu => matches!(
                action,
                "mention:select" | "composer:slash_menu" | "composer:input" | "composer:focus"
            ),
            Self::ModelMenu => matches!(
                action,
                "composer:toggle_model_menu"
                    | "composer:model_menu"
                    | "error:switch_model"
                    | "composer:select_model"
                    | "composer:select_effort"
                    | "composer:evict_model"
                    | "composer:warm_model"
                    | "composer:noop"
                    | "composer:menu_bg"
            ),
            Self::TeamModelMenu => matches!(action, "team:model_menu" | "team:model_menu_bg"),
            Self::TeamContextPopover => matches!(
                action,
                "team:context"
                    | "team:context_popover"
                    | "team:model_menu"
                    | "team:model_menu_bg"
                    | "team:select_model"
                    | "team:set_handoff"
                    | "team:handoff_now"
                    | "composer:usage_popover"
            ),
            Self::UsagePopover => matches!(
                action,
                "composer:toggle_usage_popover"
                    | "composer:usage_menu"
                    | "composer:usage_popover"
                    | "composer:set_handoff"
                    | "composer:set_context_ratio"
                    | "composer:handoff"
                    | "composer:noop"
            ),
        }
    }
}

impl VfWebApp {
    /// Whether any open surface satisfies `rule`.
    pub(crate) fn any_surface_open(&self, rule: impl Fn(SurfaceSpec) -> bool) -> bool {
        SurfaceId::ALL.iter().any(|s| rule(s.spec()) && s.is_open(self))
    }

    /// Closes each open surface whose rules match `close`.
    pub(crate) fn close_surfaces(&mut self, close: impl Fn(SurfaceId) -> bool) {
        for &surface in SurfaceId::ALL {
            if surface.is_open(self) && close(surface) {
                surface.close(self);
            }
        }
    }

    /// The open surface that `Esc` closes first.
    pub(crate) fn top_escape_surface(&self) -> Option<SurfaceId> {
        SurfaceId::ALL
            .iter()
            .copied()
            .filter(|s| s.is_open(self))
            .filter_map(|s| s.spec().esc_priority.map(|p| (p, s)))
            .max_by_key(|&(p, _)| p)
            .map(|(_, s)| s)
    }
}
