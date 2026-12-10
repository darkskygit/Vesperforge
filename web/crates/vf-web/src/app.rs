use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vf_gpui::input::{
    CursorKind, HostAction, KeyChord, KeyContext, KeyRouteResult, KeyRouter, ReservedAction, hit_test,
};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder, SceneFrame};
use vf_gpui::text::{CachedTextMeasurer, TextMeasurer, TypeStep, truncate_middle, type_metrics};
use vf_gpui::theme::{ThemeMode, ThemeTokenStore};
use vf_gpui::virtual_list::{VirtualItemMetrics, VirtualListState};
use vf_harness_proto::events::{ActionRequest, ApprovalDecision, RunPhase, ServerEventEnvelope};
use vf_harness_proto::expr::{EvalBudget, EvalContext, eval_expr};
use vf_harness_proto::tree::NodeKind;
use vf_harness_proto::view::{Tone, ViewAction};

use crate::composer::{
    AttachmentUploadState, ComposerKeyOutcome, ComposerState, DraftAttachment, render_composer,
};
use crate::ring0::render_ring0_bar;
use crate::state::{
    AttachmentBlobRef, ClientIntent, ClientState, PathSnapshot, SessionSnapshot, ToastMessage,
};
use crate::transcript::render_transcript;
use crate::tree_nav::{TreeNavState, render_tree_nav};
use crate::view_renderer::{ViewButtonAction, ViewRenderEnv, merge_local_defaults, render_view_spec};

/// Attachment metadata forwarded from browser paste or drag-and-drop.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttachmentMeta {
    pub id: String,
    pub name: String,
    pub mime: String,
    pub byte_len: u64,
}

/// Incoming browser/host UI event dispatched to `VfWebApp`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum UiEvent {
    PointerMove {
        x: f32,
        y: f32,
    },
    PointerDown {
        x: f32,
        y: f32,
    },
    Wheel {
        x: f32,
        y: f32,
        delta_y: f32,
    },
    KeyDown {
        mod_primary: bool,
        ctrl: bool,
        alt: bool,
        shift: bool,
        key: String,
    },
    ComposerInput {
        text: String,
    },
    ComposerFocus {
        focused: bool,
    },
    ComposerComposition {
        active: bool,
    },
    ComposerKeyDown {
        key: String,
        shift: bool,
        key_code: u32,
        is_composing: bool,
    },
    ComposerPasteFiles {
        files: Vec<AttachmentMeta>,
    },
    StageDragOver {
        active: bool,
    },
    StageDropFiles {
        files: Vec<AttachmentMeta>,
    },
    ComposerAttachmentUpdated {
        id: String,
        state: AttachmentUploadState,
    },
    ComposerAttachmentRemoved {
        id: String,
    },
}

/// Theme styling synced to the native DOM `<textarea>` overlay.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ComposerDomTheme {
    pub background: String,
    pub foreground: String,
    pub muted_foreground: String,
    pub font_sans: String,
    pub font_size_px: f32,
    pub line_height_px: f32,
}

/// Complete frame payload consumed by `boot.js` or host tests.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderedAppFrame {
    pub scene: SceneFrame,
    pub composer_text: String,
    pub composer_placeholder: String,
    pub composer_disabled: bool,
    pub composer_theme: ComposerDomTheme,
    pub safe_mode: bool,
    pub title: String,
}

/// Panel visibility and narrow-viewport drawer flags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShellPanels {
    pub sidebar_left: bool,
    pub sidebar_right: bool,
    pub panel_bottom: bool,
    pub drawer_left_open: bool,
    pub drawer_right_open: bool,
}

impl Default for ShellPanels {
    fn default() -> Self {
        Self {
            sidebar_left: true,
            sidebar_right: true,
            panel_bottom: false,
            drawer_left_open: false,
            drawer_right_open: false,
        }
    }
}

/// Top-level Phase 0 browser client application coordinating GPUI and domain state.
pub struct VfWebApp {
    pub theme: ThemeTokenStore,
    pub mode: ThemeMode,
    pub state: ClientState,
    pub composer: ComposerState,
    pub transcript_scroll: VirtualListState,
    pub tree_nav: TreeNavState,
    pub key_router: KeyRouter,
    pub measurer: CachedTextMeasurer,
    pub panels: ShellPanels,
    pub health_popover_open: bool,
    pub approval_dialog_open: bool,
    pub focused_node_id: Option<i64>,
    last_frame: Option<SceneFrame>,
    last_actions: Vec<ViewButtonAction>,
    last_viewport: (f32, f32, f32),
    current_cursor: CursorKind,
    last_transcript_metrics: Vec<VirtualItemMetrics>,
    last_transcript_viewport_h: f32,
}

impl VfWebApp {
    pub fn new(mode: ThemeMode, safe_mode: bool) -> Self {
        Self {
            theme: ThemeTokenStore::from_embedded(),
            mode,
            state: ClientState::new(safe_mode),
            composer: ComposerState::new(),
            transcript_scroll: VirtualListState::new(),
            tree_nav: TreeNavState::default(),
            key_router: KeyRouter::new(),
            measurer: CachedTextMeasurer::new(),
            panels: ShellPanels::default(),
            health_popover_open: false,
            approval_dialog_open: false,
            focused_node_id: None,
            last_frame: None,
            last_actions: Vec::new(),
            last_viewport: (1280.0, 800.0, 1.0),
            current_cursor: CursorKind::Default,
            last_transcript_metrics: Vec::new(),
            last_transcript_viewport_h: 400.0,
        }
    }

    pub fn load_snapshot(&mut self, snap: SessionSnapshot) {
        if !snap.models.is_empty() {
            self.composer.available_models = snap.models.clone();
            if let Some(first) = snap.models.first() {
                self.composer.selected_model = first.clone();
            }
        }
        self.state.load_snapshot(snap);
        self.tree_nav.selected_node_id = self.state.active_branch().and_then(|b| b.head_node_id);
    }

    pub fn load_path_snapshot(&mut self, snap: PathSnapshot) {
        self.state.load_path_snapshot(snap);
        self.tree_nav.selected_node_id = self.state.active_branch().and_then(|b| b.head_node_id);
    }

    pub fn ingest_server_event(&mut self, env: ServerEventEnvelope) {
        self.state.apply_server_event(env);
    }

    pub fn set_theme_mode(&mut self, mode: ThemeMode) {
        self.mode = mode;
        self.theme.replay_overrides_for_mode(mode);
    }

    /// Renders a full frame at `(viewport_w, viewport_h, dpr)` and retains hit regions.
    pub fn render_frame(&mut self, viewport_w: f32, viewport_h: f32, dpr: f32) -> RenderedAppFrame {
        let vw = viewport_w.max(320.0);
        let vh = viewport_h.max(240.0);
        self.last_viewport = (vw, vh, dpr);

        let geom = self.theme.geometry().clone();
        let u = geom.space_unit;
        let bar_h = geom.ring0_bar_height;
        let status_h = 24.0;
        let bottom_h = if self.panels.panel_bottom {
            geom.panel_bottom_height.clamp(120.0, (0.6 * (vh - bar_h)).max(120.0))
        } else {
            0.0
        };

        let left_docked = self.panels.sidebar_left && vw >= 860.0;
        let right_docked = self.panels.sidebar_right && vw >= 1180.0;
        let overlay_obscuring = self.approval_dialog_open
            || self.health_popover_open
            || (!left_docked && self.panels.drawer_left_open)
            || (!right_docked && self.panels.drawer_right_open);
        let left_w = if left_docked {
            geom.sidebar_left_width
        } else {
            0.0
        };
        let right_w = if right_docked {
            geom.sidebar_right_width
        } else {
            0.0
        };

        let body_y = bar_h;
        let body_h = (vh - bar_h - status_h - bottom_h).max(120.0);
        let stage_x = left_w;
        let stage_w = (vw - left_w - right_w).max(240.0);

        let mut scene = SceneBuilder::new(vw, vh, dpr);
        scene.set_cursor(self.current_cursor);
        let mut actions = Vec::new();

        scene.fill_rect(
            Rect::new(0.0, 0.0, vw, vh),
            self.theme.color(self.mode, "background"),
            0.0,
        );

        if left_docked {
            self.render_sidebar_left(
                Rect::new(0.0, body_y, left_w, body_h),
                overlay_obscuring,
                &mut actions,
                &mut scene,
            );
        }

        let stage_rect = Rect::new(stage_x, body_y, stage_w, body_h);
        self.render_stage_main(stage_rect, overlay_obscuring, &mut actions, &mut scene);

        if right_docked {
            let right_rect = Rect::new(stage_x + stage_w, body_y, right_w, body_h);
            render_tree_nav(
                &self.state,
                &self.tree_nav,
                right_rect,
                &self.theme,
                self.mode,
                &self.measurer,
                &mut scene,
            );
        }

        if bottom_h > 0.0 {
            let panel_rect = Rect::new(0.0, body_y + body_h, vw, bottom_h);
            self.render_bottom_panel(panel_rect, overlay_obscuring, &mut actions, &mut scene);
        }

        self.render_status_bar(
            Rect::new(0.0, vh - status_h, vw, status_h),
            overlay_obscuring,
            &mut actions,
            &mut scene,
        );

        if !left_docked && self.panels.drawer_left_open {
            scene.fill_rect(
                Rect::new(0.0, bar_h, vw, vh - bar_h),
                self.theme.color(self.mode, "overlay"),
                0.0,
            );
            self.render_sidebar_left(
                Rect::new(0.0, bar_h, geom.sidebar_left_width.min(vw * 0.8), vh - bar_h),
                self.approval_dialog_open || self.health_popover_open,
                &mut actions,
                &mut scene,
            );
        } else if !right_docked && self.panels.drawer_right_open {
            let dw = geom.sidebar_right_width.min(vw * 0.85);
            scene.fill_rect(
                Rect::new(0.0, bar_h, vw, vh - bar_h),
                self.theme.color(self.mode, "overlay"),
                0.0,
            );
            render_tree_nav(
                &self.state,
                &self.tree_nav,
                Rect::new(vw - dw, bar_h, dw, vh - bar_h),
                &self.theme,
                self.mode,
                &self.measurer,
                &mut scene,
            );
        }

        if let Some(toast) = &self.state.toast {
            let xs = type_metrics(geom.text_base, TypeStep::Xs);
            let tw = (self.measurer.measure_width(&toast.text, xs.size, false) + 6.0 * u).min(vw - 32.0);
            let trect = Rect::new(
                stage_x + ((stage_w - tw) * 0.5).max(8.0),
                vh - status_h - 34.0,
                tw,
                24.0,
            );
            scene.fill_rect(trect, self.theme.color(self.mode, "popover"), 12.0);
            scene.stroke_rect(
                trect,
                self.theme.tone_color(self.mode, Some(toast.tone)),
                1.0,
                12.0,
                false,
            );
            scene.text(
                trect.x + 3.0 * u,
                trect.y + 4.0,
                toast.text.clone(),
                self.theme.color(self.mode, "popover-foreground"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                Some((tw - 6.0 * u).max(0.0)),
            );
        }

        render_ring0_bar(
            &self.state,
            self.health_popover_open,
            vw,
            &self.theme,
            &self.measurer,
            &mut scene,
        );

        let frame = scene.finish();
        self.last_frame = Some(frame.clone());
        self.last_actions = actions;

        let session_uid = self
            .state
            .session
            .as_ref()
            .map_or("", |s| s.uid.as_str());
        let branch_id = self.state.active_branch_id().unwrap_or("main");
        let draft = self.composer.draft_for(session_uid, branch_id);
        let base_tm = type_metrics(geom.text_base, TypeStep::Base);
        let title = self
            .state
            .session
            .as_ref()
            .map_or_else(|| "VF Harness".to_owned(), |s| s.title.clone());

        RenderedAppFrame {
            scene: frame,
            composer_text: draft.text,
            composer_placeholder: "Ask, or type / for commands".to_owned(),
            composer_disabled: overlay_obscuring || self.state.session.is_none(),
            composer_theme: ComposerDomTheme {
                background: self.theme.color(self.mode, "background").to_hex(),
                foreground: self.theme.color(self.mode, "foreground").to_hex(),
                muted_foreground: self.theme.color(self.mode, "muted-foreground").to_hex(),
                font_sans: geom.font_sans,
                font_size_px: base_tm.size,
                line_height_px: base_tm.line_height,
            },
            safe_mode: self.state.safe_mode,
            title,
        }
    }

    /// Processes a user interaction event and returns outbound intents for transport.
    pub fn dispatch_ui_event(&mut self, event: UiEvent) -> Vec<ClientIntent> {
        let mut intents = Vec::new();
        let session_uid = self
            .state
            .session
            .as_ref()
            .map(|s| s.uid.clone())
            .unwrap_or_default();
        let branch_id = self
            .state
            .active_branch_id()
            .unwrap_or("main")
            .to_owned();

        match event {
            UiEvent::PointerMove { x, y } => {
                let cursor = self
                    .last_frame
                    .as_ref()
                    .and_then(|frame| hit_test(&frame.hit_regions, x, y))
                    .map_or(CursorKind::Default, |r| r.cursor);
                self.current_cursor = cursor;
                if let Some(frame) = &mut self.last_frame {
                    frame.cursor = cursor;
                }
            }
            UiEvent::PointerDown { x, y } => {
                let hit = self
                    .last_frame
                    .as_ref()
                    .and_then(|f| hit_test(&f.hit_regions, x, y))
                    .cloned();
                if let Some(region) = hit {
                    self.handle_hit_action(&region.action, &region.payload, &mut intents);
                } else {
                    self.health_popover_open = false;
                }
            }
            UiEvent::Wheel { x: _, y: _, delta_y } => {
                self.transcript_scroll.scroll_by(
                    delta_y,
                    &self.last_transcript_metrics,
                    self.last_transcript_viewport_h,
                );
            }
            UiEvent::KeyDown {
                mod_primary,
                ctrl,
                alt,
                shift,
                key,
            } => {
                let (_, key_intents) = self.route_key_down(
                    mod_primary,
                    ctrl,
                    alt,
                    shift,
                    key,
                    &session_uid,
                    &branch_id,
                );
                intents.extend(key_intents);
            }
            UiEvent::ComposerInput { text } => {
                if !session_uid.is_empty() {
                    self.composer.set_draft_text(&session_uid, &branch_id, text);
                }
            }
            UiEvent::ComposerFocus { focused } => {
                self.composer.focused = focused;
            }
            UiEvent::ComposerComposition { active } => {
                self.composer.is_composing = active;
            }
            UiEvent::ComposerKeyDown {
                key,
                shift,
                key_code,
                is_composing,
            } => {
                let outcome = self.composer.handle_key_down(
                    &session_uid,
                    &branch_id,
                    &key,
                    shift,
                    key_code,
                    is_composing,
                );
                match outcome {
                    ComposerKeyOutcome::Submit => {
                        if let Some(intent) = self.submit_composer(&session_uid, &branch_id) {
                            intents.push(intent);
                        }
                    }
                    ComposerKeyOutcome::RunSlash(cmd) => {
                        self.execute_slash_command(&cmd, &session_uid, &branch_id, &mut intents);
                    }
                    ComposerKeyOutcome::InterruptOrBlur => {
                        if let Some(intent) = self.stop_active_run(&session_uid, &branch_id) {
                            intents.push(intent);
                        } else {
                            self.composer.focused = false;
                        }
                    }
                    ComposerKeyOutcome::EditLastUserMessage => {
                        if let Some(last_user) = self
                            .state
                            .active_branch_path()
                            .iter()
                            .rev()
                            .find(|n| n.kind == NodeKind::User)
                        {
                            self.composer.set_draft_text(
                                &session_uid,
                                &branch_id,
                                last_user.body.clone(),
                            );
                        }
                    }
                    _ => {}
                }
            }
            UiEvent::ComposerPasteFiles { files } | UiEvent::StageDropFiles { files } => {
                self.composer.drop_target_active = false;
                for f in files {
                    if !session_uid.is_empty() {
                        self.composer.add_attachment(
                            &session_uid,
                            &branch_id,
                            DraftAttachment {
                                id: f.id,
                                name: f.name,
                                mime: f.mime,
                                byte_len: f.byte_len,
                                state: AttachmentUploadState::Uploading { progress_pct: 0 },
                            },
                        );
                    }
                }
            }
            UiEvent::StageDragOver { active } => {
                self.composer.drop_target_active = active;
            }
            UiEvent::ComposerAttachmentUpdated { id, state } => {
                if !session_uid.is_empty() {
                    self.composer
                        .update_attachment_state(&session_uid, &branch_id, &id, state);
                }
            }
            UiEvent::ComposerAttachmentRemoved { id } => {
                if !session_uid.is_empty() {
                    self.composer
                        .remove_attachment(&session_uid, &branch_id, &id);
                }
            }
        }

        intents
    }

    /// Routes a key chord and reports whether a Ring 0, Host, or Plugin shortcut matched.
    #[allow(clippy::too_many_arguments)]
    pub fn route_key_down(
        &mut self,
        mod_primary: bool,
        ctrl: bool,
        alt: bool,
        shift: bool,
        key: String,
        session_uid: &str,
        branch_id: &str,
    ) -> (bool, Vec<ClientIntent>) {
        let mut intents = Vec::new();
        let chord = KeyChord {
            mod_primary,
            ctrl,
            alt,
            shift,
            key,
        };
        let ctx = KeyContext {
            in_text_input: self.composer.focused,
            approval_dialog_open: self.approval_dialog_open || self.state.has_pending_approval(),
            focused_tool_card: self
                .focused_node_id
                .is_some_and(|id| self.state.execs.contains_key(&id)),
        };
        let handled = match self.key_router.route(&chord, ctx, self.state.safe_mode) {
            KeyRouteResult::Reserved(ReservedAction::InterruptOrClose) => {
                if self.health_popover_open {
                    self.health_popover_open = false;
                } else if self.tree_nav.pending_move_head_node_id.is_some() {
                    self.tree_nav.pending_move_head_node_id = None;
                } else if self.panels.drawer_left_open || self.panels.drawer_right_open {
                    self.panels.drawer_left_open = false;
                    self.panels.drawer_right_open = false;
                } else if let Some(intent) = self.stop_active_run(session_uid, branch_id) {
                    intents.push(intent);
                }
                true
            }
            KeyRouteResult::Reserved(ReservedAction::ToggleSafeMode) => {
                self.state.safe_mode = !self.state.safe_mode;
                let target = if self.state.safe_mode {
                    "/?safe=1"
                } else {
                    "/"
                };
                intents.push(ClientIntent::NavigateUrl {
                    url: target.to_owned(),
                });
                true
            }
            KeyRouteResult::Reserved(ReservedAction::ToggleRawCard) => {
                if let Some(nid) = self.focused_node_id
                    && !self.state.raw_toggles.insert(nid)
                {
                    self.state.raw_toggles.remove(&nid);
                }
                true
            }
            KeyRouteResult::Reserved(ReservedAction::ApprovalAllowOnce) => {
                let approval = self
                    .focused_node_id
                    .and_then(|id| self.state.execs.get(&id))
                    .filter(|ov| ov.needs_approval)
                    .and_then(|ov| ov.pending_approval.clone())
                    .or_else(|| {
                        self.state.execs.values().find_map(|ov| {
                            ov.needs_approval
                                .then(|| ov.pending_approval.clone())
                                .flatten()
                        })
                    });
                if let Some(approval) = approval {
                    intents.push(ClientIntent::ResolveApproval {
                        approval,
                        decision: ApprovalDecision::Allow,
                    });
                }
                true
            }
            KeyRouteResult::Host(HostAction::FocusTree | HostAction::BranchMenu) => {
                self.focus_tree();
                true
            }
            KeyRouteResult::Host(HostAction::ToggleSidebarLeft) => {
                self.panels.sidebar_left = !self.panels.sidebar_left;
                true
            }
            KeyRouteResult::Host(HostAction::ToggleSidebarRight) => {
                self.panels.sidebar_right = !self.panels.sidebar_right;
                true
            }
            KeyRouteResult::Host(HostAction::TogglePanelBottom) => {
                self.panels.panel_bottom = !self.panels.panel_bottom;
                true
            }
            KeyRouteResult::Host(HostAction::UndoHeadMove) => {
                if let Some(intent) = self.state.undo_last_head_move() {
                    intents.push(intent);
                }
                true
            }
            KeyRouteResult::Host(HostAction::JumpToLatest) => {
                self.transcript_scroll.follow_tail = true;
                true
            }
            KeyRouteResult::Host(HostAction::PrevUserTurn) => {
                self.step_user_turn(false);
                true
            }
            KeyRouteResult::Host(HostAction::NextUserTurn) => {
                self.step_user_turn(true);
                true
            }
            KeyRouteResult::Host(HostAction::CommandPalette | HostAction::SessionSwitcher) => true,
            KeyRouteResult::Plugin(_) => true,
            KeyRouteResult::Unhandled => false,
        };
        (handled, intents)
    }

    fn step_user_turn(&mut self, forward: bool) {
        let user_ids: Vec<i64> = self
            .state
            .active_branch_path()
            .into_iter()
            .filter(|n| n.kind == NodeKind::User)
            .map(|n| n.id)
            .collect();
        if user_ids.is_empty() {
            return;
        }
        let next_id = match self.focused_node_id.and_then(|cur| user_ids.iter().position(|&id| id == cur)) {
            Some(pos) if forward => user_ids.get((pos + 1).min(user_ids.len() - 1)).copied(),
            Some(pos) => user_ids.get(pos.saturating_sub(1)).copied(),
            None if forward => user_ids.first().copied(),
            None => user_ids.last().copied(),
        };
        if let Some(id) = next_id {
            self.focused_node_id = Some(id);
            self.tree_nav.selected_node_id = Some(id);
        }
    }

    fn handle_hit_action(
        &mut self,
        action: &str,
        payload: &str,
        intents: &mut Vec<ClientIntent>,
    ) {
        let session_uid = self
            .state
            .session
            .as_ref()
            .map(|s| s.uid.clone())
            .unwrap_or_default();
        let branch_id = self
            .state
            .active_branch_id()
            .unwrap_or("main")
            .to_owned();

        match action {
            "view:set_local" => {
                if let Ok(v) = serde_json::from_str::<Value>(payload)
                    && let (Some(inst), Some(key), Some(val)) = (
                        v.get("instance").and_then(Value::as_str),
                        v.get("key").and_then(Value::as_str),
                        v.get("value").cloned(),
                    )
                {
                    self.state.set_local_value(inst, key, val);
                }
            }
            "view:toggle_local" => {
                if let Ok(v) = serde_json::from_str::<Value>(payload)
                    && let (Some(inst), Some(key)) = (
                        v.get("instance").and_then(Value::as_str),
                        v.get("key").and_then(Value::as_str),
                    )
                {
                    let def = v.get("default").and_then(Value::as_bool).unwrap_or(false);
                    self.state.toggle_local_bool(inst, key, def);
                    if let Some(idx) = v.get("action_idx").and_then(Value::as_u64)
                        && let Some(act) = self.last_actions.get(idx as usize).cloned()
                    {
                        self.activate_view_action(act, intents);
                    }
                }
            }
            "view:cycle_select" => {
                if let Ok(v) = serde_json::from_str::<Value>(payload)
                    && let (Some(inst), Some(key), Some(next_val)) = (
                        v.get("instance").and_then(Value::as_str),
                        v.get("key").and_then(Value::as_str),
                        v.get("next_value").cloned(),
                    )
                {
                    self.state.set_local_value(inst, key, next_val);
                    if let Some(idx) = v.get("action_idx").and_then(Value::as_u64)
                        && let Some(act) = self.last_actions.get(idx as usize).cloned()
                    {
                        self.activate_view_action(act, intents);
                    }
                }
            }
            "view:focus_input" => {
                if let Ok(v) = serde_json::from_str::<Value>(payload)
                    && let Some(inst) = v.get("instance").and_then(Value::as_str)
                {
                    self.state.toast = Some(ToastMessage {
                        text: format!("Focused input {inst}"),
                        tone: Tone::Default,
                    });
                }
            }
            "view:button" => {
                if let Ok(idx) = payload.parse::<usize>()
                    && let Some(act) = self.last_actions.get(idx).cloned()
                {
                    self.activate_view_action(act, intents);
                }
            }
            "card:toggle_raw" => {
                if let Ok(nid) = payload.parse::<i64>() {
                    self.focused_node_id = Some(nid);
                    if !self.state.raw_toggles.insert(nid) {
                        self.state.raw_toggles.remove(&nid);
                    }
                }
            }
            "transcript:jump_latest" => {
                self.transcript_scroll.follow_tail = true;
            }
            "transcript:fork_prev" | "transcript:fork_next" => {
                if let Ok(nid) = payload.parse::<i64>()
                    && let Some((pos, _, siblings)) = self.state.inline_fork_info(nid)
                {
                    let cur_idx = pos.saturating_sub(1);
                    let target_idx = if action == "transcript:fork_prev" {
                        cur_idx.checked_sub(1).unwrap_or_else(|| siblings.len().saturating_sub(1))
                    } else {
                        (cur_idx + 1) % siblings.len()
                    };
                    if let Some(&target_nid) = siblings.get(target_idx)
                        && let Some(intent) = self.state.checkout_branch_containing_node(target_nid)
                    {
                        intents.push(intent);
                    }
                }
            }
            "transcript:toggle_reasoning" => {
                if let Some(id_str) = payload.strip_prefix("reason-")
                    && let Ok(nid) = id_str.parse::<i64>()
                {
                    let next = !self
                        .state
                        .reasoning_expand_overrides
                        .get(&nid)
                        .copied()
                        .unwrap_or(false);
                    self.state.reasoning_expand_overrides.insert(nid, next);
                }
            }
            "transcript:toggle_original" => {
                if let Ok(nid) = payload.parse::<i64>()
                    && !self.state.show_original_overrides.insert(nid)
                {
                    self.state.show_original_overrides.remove(&nid);
                }
            }
            "tree:select_node" => {
                if let Ok(nid) = payload.parse::<i64>() {
                    if self.tree_nav.pending_move_head_node_id == Some(nid) {
                        self.tree_nav.pending_move_head_node_id = None;
                        if let Some(intent) = self.state.move_active_head(nid) {
                            intents.push(intent);
                        }
                    } else if self.tree_nav.selected_node_id == Some(nid)
                        && self.state.active_branch_path().iter().any(|n| n.id == nid)
                    {
                        self.tree_nav.pending_move_head_node_id = Some(nid);
                    } else {
                        self.tree_nav.selected_node_id = Some(nid);
                        self.tree_nav.pending_move_head_node_id = None;
                    }
                }
            }
            "tree:checkout" => {
                if let Some(intent) = self.state.checkout_branch(payload) {
                    intents.push(intent);
                }
            }
            "tree:checkout_by_name" => {
                let bid = self
                    .state
                    .branches
                    .values()
                    .find(|b| b.name == payload)
                    .map(|b| b.id.clone());
                if let Some(id) = bid
                    && let Some(intent) = self.state.checkout_branch(&id)
                {
                    intents.push(intent);
                }
            }
            "tree:fork" => {
                if let Ok(nid) = payload.parse::<i64>()
                    && let Some(intent) = self.state.fork_at_node(nid)
                {
                    intents.push(intent);
                }
            }
            "parallel:adopt" => {
                if let Ok(v) = serde_json::from_str::<Value>(payload)
                    && let (Some(cid), Some(src)) = (
                        v.get("call_node_id").and_then(Value::as_i64),
                        v.get("source_branch").and_then(Value::as_str),
                    )
                    && let Some(intent) = self.state.adopt_receipt(cid, src)
                {
                    intents.push(intent);
                }
            }
            "parallel:run_here" => {
                if let Ok(cid) = payload.parse::<i64>() {
                    let op_id = self.state.next_op_id();
                    intents.push(ClientIntent::RunToolHere {
                        session_uid,
                        branch_id,
                        call_node_id: cid,
                        op_id,
                    });
                }
            }
            "parallel:skip" => {
                if let Ok(cid) = payload.parse::<i64>() {
                    let op_id = self.state.next_op_id();
                    intents.push(ClientIntent::MarkToolSkipped {
                        session_uid,
                        branch_id,
                        call_node_id: cid,
                        op_id,
                    });
                }
            }
            "exec:mark_done" | "exec:run_again" => {
                if let Ok(cid) = payload.parse::<i64>() {
                    let op_id = self.state.next_op_id();
                    intents.push(ClientIntent::ResolveUnknownExec {
                        session_uid,
                        branch_id,
                        call_node_id: cid,
                        mark_done: action == "exec:mark_done",
                        op_id,
                    });
                }
            }
            "exec:approve" | "exec:deny" => {
                if let Ok(cid) = payload.parse::<i64>()
                    && let Some(ov) = self.state.execs.get(&cid)
                    && ov.needs_approval
                    && let Some(approval) = ov.pending_approval.clone()
                {
                    intents.push(ClientIntent::ResolveApproval {
                        approval,
                        decision: if action == "exec:approve" {
                            ApprovalDecision::Allow
                        } else {
                            ApprovalDecision::Deny
                        },
                    });
                }
            }
            "composer:send" => {
                if let Some(intent) = self.submit_composer(&session_uid, &branch_id) {
                    intents.push(intent);
                }
            }
            "composer:stop" => {
                if let Some(intent) = self.stop_active_run(&session_uid, &branch_id) {
                    intents.push(intent);
                }
            }
            "composer:run_slash" => {
                self.execute_slash_command(payload, &session_uid, &branch_id, intents);
            }
            "composer:remove_attachment" => {
                if !session_uid.is_empty() {
                    self.composer
                        .remove_attachment(&session_uid, &branch_id, payload);
                }
            }
            "ring0:branch_menu" => {
                self.focus_tree();
            }
            "ring0:toggle_health_popover" => {
                self.health_popover_open = !self.health_popover_open;
            }
            "ring0:toggle_safe_mode" => {
                self.state.safe_mode = !self.state.safe_mode;
                intents.push(ClientIntent::NavigateUrl {
                    url: if self.state.safe_mode {
                        "/?safe=1".to_owned()
                    } else {
                        "/".to_owned()
                    },
                });
            }
            "ring0:open_recovery" => {
                intents.push(ClientIntent::NavigateUrl {
                    url: "/recovery".to_owned(),
                });
            }
            "ring0:jump_running_branch" => {
                if let Some(intent) = self.state.checkout_branch(payload) {
                    intents.push(intent);
                }
            }
            "ring0:retry_plugin" => {
                if let Ok(v) = serde_json::from_str::<Value>(payload)
                    && let (Some(pid), Some(hash)) = (
                        v.get("plugin_id").and_then(Value::as_str),
                        v.get("content_hash").and_then(Value::as_str),
                    )
                {
                    self.state.boundary.retry(pid, hash);
                    intents.push(ClientIntent::RetryPlugin {
                        plugin_id: pid.to_owned(),
                        content_hash: hash.to_owned(),
                    });
                }
            }
            _ => {}
        }
    }

    fn activate_view_action(&mut self, act: ViewButtonAction, intents: &mut Vec<ClientIntent>) {
        let budget = EvalBudget::default();
        let ctx = EvalContext {
            doc: &act.doc,
            local: &act.local,
            item: act.item.as_ref(),
        };
        match act.action {
            ViewAction::SetLocal { key, value_expr } => {
                if let Ok(val) = eval_expr(&value_expr, &ctx, &budget) {
                    self.state.set_local_value(&act.instance_id, &key, val);
                }
            }
            ViewAction::ToggleLocal { key } => {
                self.state.toggle_local_bool(&act.instance_id, &key, false);
            }
            ViewAction::Dispatch {
                action_id,
                input_expr,
            } => {
                let input = input_expr
                    .as_deref()
                    .and_then(|e| eval_expr(e, &ctx, &budget).ok())
                    .unwrap_or(Value::Null);
                let op_id = self.state.next_op_id();
                intents.push(ClientIntent::DispatchAction(ActionRequest {
                    instance: act.instance_id,
                    view_revision: self.state.view_revision,
                    action_id,
                    op_id,
                    input,
                }));
            }
            ViewAction::Open {
                target_kind,
                target_expr,
            } => {
                if let Ok(val) = eval_expr(&target_expr, &ctx, &budget) {
                    let target = val
                        .as_str()
                        .map_or_else(|| val.to_string(), ToOwned::to_owned);
                    intents.push(ClientIntent::OpenTarget {
                        target_kind: format!("{target_kind:?}").to_lowercase(),
                        target,
                    });
                }
            }
            ViewAction::Copy { text_expr } => {
                if let Ok(val) = eval_expr(&text_expr, &ctx, &budget) {
                    let text = val
                        .as_str()
                        .map_or_else(|| val.to_string(), ToOwned::to_owned);
                    self.state.toast = Some(ToastMessage {
                        text: format!("Copied: {}", truncate_middle(&text, 36)),
                        tone: Tone::Default,
                    });
                    intents.push(ClientIntent::CopyText { text });
                }
            }
        }
    }

    fn submit_composer(&mut self, session_uid: &str, branch_id: &str) -> Option<ClientIntent> {
        let offline = matches!(
            self.state.connection,
            crate::state::ConnectionStatus::Reconnecting { .. }
                | crate::state::ConnectionStatus::LoadError { .. }
        );
        if !self.composer.can_send(session_uid, branch_id, offline) {
            return None;
        }
        let draft = self.composer.draft_for(session_uid, branch_id);
        let blobs: Vec<AttachmentBlobRef> = draft
            .attachments
            .iter()
            .filter_map(|a| match &a.state {
                AttachmentUploadState::Ready { recipe_hash } => Some(AttachmentBlobRef {
                    hash: recipe_hash.clone(),
                    mime: a.mime.clone(),
                }),
                _ => None,
            })
            .collect();
        let head_node_id = self
            .state
            .branches
            .get(branch_id)
            .and_then(|b| b.head_node_id);
        let op_id = self.state.next_op_id();
        self.composer.clear_draft(session_uid, branch_id);
        Some(ClientIntent::SendMessage {
            session_uid: session_uid.to_owned(),
            branch_id: branch_id.to_owned(),
            head_node_id,
            text: draft.text,
            model: self.composer.selected_model.clone(),
            attachment_blobs: blobs,
            op_id,
        })
    }

    fn stop_active_run(&mut self, session_uid: &str, branch_id: &str) -> Option<ClientIntent> {
        let run = self.state.active_runs.get(branch_id)?;
        if run.phase != RunPhase::Running {
            return None;
        }
        Some(ClientIntent::StopRun {
            session_uid: session_uid.to_owned(),
            branch_id: branch_id.to_owned(),
            run_id: run.run_id,
        })
    }

    fn execute_slash_command(
        &mut self,
        cmd: &str,
        session_uid: &str,
        branch_id: &str,
        intents: &mut Vec<ClientIntent>,
    ) {
        self.composer.clear_draft(session_uid, branch_id);
        match cmd {
            "/tree" => self.focus_tree(),
            "/fork" => {
                if let Some(hid) = self
                    .state
                    .branches
                    .get(branch_id)
                    .and_then(|b| b.head_node_id)
                    && let Some(intent) = self.state.fork_at_node(hid)
                {
                    intents.push(intent);
                }
            }
            "/safe" => {
                self.state.safe_mode = !self.state.safe_mode;
                intents.push(ClientIntent::NavigateUrl {
                    url: if self.state.safe_mode {
                        "/?safe=1".to_owned()
                    } else {
                        "/".to_owned()
                    },
                });
            }
            "/recovery" => {
                intents.push(ClientIntent::NavigateUrl {
                    url: "/recovery".to_owned(),
                });
            }
            _ => {}
        }
    }

    fn focus_tree(&mut self) {
        if self.last_viewport.0 < 1180.0 {
            self.panels.drawer_right_open = true;
        } else {
            self.panels.sidebar_right = true;
        }
    }

    fn render_sidebar_left(
        &mut self,
        bounds: Rect,
        obscured: bool,
        actions: &mut Vec<ViewButtonAction>,
        scene: &mut SceneBuilder,
    ) {
        let geom = self.theme.geometry();
        let u = geom.space_unit;
        let sm = type_metrics(geom.text_base, TypeStep::Sm);
        let xs = type_metrics(geom.text_base, TypeStep::Xs);

        scene.fill_rect(bounds, self.theme.color(self.mode, "sidebar"), 0.0);
        scene.line(
            bounds.x + bounds.w - 1.0,
            bounds.y,
            bounds.x + bounds.w - 1.0,
            bounds.y + bounds.h,
            self.theme.color(self.mode, "sidebar-border"),
            1.0,
        );
        scene.text(
            bounds.x + 3.0 * u,
            bounds.y + 10.0,
            "Sessions",
            self.theme.color(self.mode, "sidebar-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Semibold,
            false,
            Some((bounds.w - 6.0 * u).max(0.0)),
        );
        if let Some(s) = &self.state.session {
            let row = Rect::new(bounds.x + 2.0 * u, bounds.y + 34.0, (bounds.w - 4.0 * u).max(0.0), 28.0);
            scene.fill_rect(row, self.theme.color(self.mode, "sidebar-accent"), geom.radius_sm());
            scene.text(
                row.x + 2.0 * u,
                row.y + 5.0,
                truncate_middle(&s.title, 26),
                self.theme.color(self.mode, "sidebar-accent-foreground"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some((row.w - 4.0 * u).max(0.0)),
            );
        }

        scene.text(
            bounds.x + 3.0 * u,
            bounds.y + 76.0,
            "Branches",
            self.theme.color(self.mode, "muted-foreground"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((bounds.w - 6.0 * u).max(0.0)),
        );
        let mut by = bounds.y + 98.0;
        let active_id = self.state.active_branch_id().unwrap_or("");
        for (bid, b) in &self.state.branches {
            let row = Rect::new(bounds.x + 2.0 * u, by, (bounds.w - 4.0 * u).max(0.0), 24.0);
            let is_active = bid == active_id;
            if is_active {
                scene.fill_rect(row, self.theme.color(self.mode, "sidebar-accent"), geom.radius_sm());
            }
            scene.text(
                row.x + 2.0 * u,
                row.y + 3.0,
                format!("[b] {}", truncate_middle(&b.name, 22)),
                self.theme.color(
                    self.mode,
                    if is_active { "sidebar-accent-foreground" } else { "sidebar-foreground" },
                ),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some((row.w - 4.0 * u).max(0.0)),
            );
            scene.push_hit(vf_gpui::input::HitRegion {
                id: format!("sidebar:branch:{bid}"),
                rect: row,
                cursor: CursorKind::Pointer,
                action: "tree:checkout".to_owned(),
                payload: bid.clone(),
            });
            by += 26.0;
        }

        self.render_plugin_slot(
            "sidebar.left",
            Rect::new(
                bounds.x + 2.0 * u,
                by + 12.0,
                (bounds.w - 4.0 * u).max(0.0),
                (bounds.y + bounds.h - by - 16.0).max(0.0),
            ),
            obscured,
            actions,
            scene,
        );
    }

    fn render_stage_main(
        &mut self,
        bounds: Rect,
        obscured: bool,
        actions: &mut Vec<ViewButtonAction>,
        scene: &mut SceneBuilder,
    ) {
        let geom = self.theme.geometry().clone();
        let u = geom.space_unit;
        let sm = type_metrics(geom.text_base, TypeStep::Sm);

        let topbar_h = 32.0;
        let topbar = Rect::new(bounds.x, bounds.y, bounds.w, topbar_h);
        scene.line(
            topbar.x,
            topbar.y + topbar_h - 1.0,
            topbar.x + topbar.w,
            topbar.y + topbar_h - 1.0,
            self.theme.color(self.mode, "border"),
            1.0,
        );
        let active_name = self
            .state
            .active_branch()
            .map_or("main", |b| b.name.as_str());
        scene.text(
            topbar.x + 4.0 * u,
            topbar.y + 7.0,
            format!("Branch: {active_name}"),
            self.theme.color(self.mode, "muted-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(220.0),
        );

        self.render_plugin_slot(
            "topbar.items",
            Rect::new(topbar.x + 240.0, topbar.y + 4.0, (topbar.w - 248.0).max(0.0), 24.0),
            obscured,
            actions,
            scene,
        );

        let session_uid = self
            .state
            .session
            .as_ref()
            .map_or("", |s| s.uid.as_str());
        let branch_id = self.state.active_branch_id().unwrap_or("main");
        let col_w = (bounds.w - 8.0 * u).clamp(240.0, 860.0);
        let col_x = bounds.x + ((bounds.w - col_w) * 0.5).max(0.0);

        let dock_entries_count = if self.state.safe_mode {
            0
        } else {
            self.state
                .plugin_views
                .get("composer.dock")
                .map_or(0, |v| v.len().min(3))
        };
        let dock_h = if dock_entries_count > 0 {
            (dock_entries_count as f32) * 32.0
        } else {
            0.0
        };

        let comp_h = self.composer.total_height(
            session_uid,
            branch_id,
            bounds.h,
            col_w - 6.0 * u,
            &self.measurer,
            geom.text_base,
        );
        let bottom_margin = 3.0 * u;
        let comp_y = (bounds.y + bounds.h - bottom_margin - comp_h).max(bounds.y + topbar_h + 40.0);
        let transcript_h = (comp_y - dock_h - (bounds.y + topbar_h) - u).max(40.0);

        let transcript_rect = Rect::new(bounds.x, bounds.y + topbar_h, bounds.w, transcript_h);
        let (metrics, list_h) = render_transcript(
            &mut self.state,
            &mut self.transcript_scroll,
            self.focused_node_id,
            transcript_rect,
            &self.theme,
            self.mode,
            &self.measurer,
            obscured,
            actions,
            scene,
        );
        self.last_transcript_metrics = metrics;
        self.last_transcript_viewport_h = list_h;

        if dock_h > 0.0 {
            self.render_plugin_slot(
                "composer.dock",
                Rect::new(col_x, comp_y - dock_h - u, col_w, dock_h),
                obscured,
                actions,
                scene,
            );
        }

        let offline = matches!(
            self.state.connection,
            crate::state::ConnectionStatus::Reconnecting { .. }
                | crate::state::ConnectionStatus::LoadError { .. }
        );
        let comp_rect = Rect::new(col_x, comp_y, col_w, comp_h);
        render_composer(
            &self.composer,
            &self.state,
            comp_rect,
            &self.theme,
            self.mode,
            &self.measurer,
            offline,
            obscured,
            scene,
        );

        if self.composer.drop_target_active {
            scene.fill_rect(
                bounds,
                self.theme.color(self.mode, "accent").with_alpha(0.85),
                geom.radius_lg(),
            );
            scene.stroke_rect(
                bounds.inset(8.0, 8.0),
                self.theme.color(self.mode, "ring"),
                2.0,
                geom.radius_lg(),
                true,
            );
            scene.text(
                bounds.x + bounds.w * 0.42,
                bounds.y + bounds.h * 0.48,
                "Drop to attach",
                self.theme.color(self.mode, "foreground"),
                type_metrics(geom.text_base, TypeStep::Lg).size,
                22.0,
                false,
                FontWeight::Semibold,
                false,
                Some(200.0),
            );
        }
    }

    fn render_bottom_panel(
        &mut self,
        bounds: Rect,
        obscured: bool,
        actions: &mut Vec<ViewButtonAction>,
        scene: &mut SceneBuilder,
    ) {
        scene.fill_rect(bounds, self.theme.color(self.mode, "card"), 0.0);
        scene.line(
            bounds.x,
            bounds.y,
            bounds.x + bounds.w,
            bounds.y,
            self.theme.color(self.mode, "border"),
            1.0,
        );
        self.render_plugin_slot("panel.bottom", bounds.inset(8.0, 8.0), obscured, actions, scene);
    }

    fn render_status_bar(
        &mut self,
        bounds: Rect,
        obscured: bool,
        actions: &mut Vec<ViewButtonAction>,
        scene: &mut SceneBuilder,
    ) {
        let xs = type_metrics(self.theme.geometry().text_base, TypeStep::Xs);
        let u = self.theme.geometry().space_unit;
        scene.fill_rect(bounds, self.theme.color(self.mode, "card"), 0.0);
        scene.line(
            bounds.x,
            bounds.y,
            bounds.x + bounds.w,
            bounds.y,
            self.theme.color(self.mode, "border"),
            1.0,
        );
        let usage_suffix = match self.state.usage {
            Some((used, Some(size))) => format!("   ctx: {used}/{size}"),
            Some((used, None)) => format!("   ctx: {used}"),
            None => String::new(),
        };
        let left_text = format!(
            "nodes: {}   seq: {}   theme: {}{}",
            self.state.nodes.len(),
            self.state.last_seq,
            self.mode.as_str(),
            usage_suffix
        );
        scene.text(
            bounds.x + 2.0 * u,
            bounds.y + 4.0,
            left_text,
            self.theme.color(self.mode, "muted-foreground"),
            xs.size,
            xs.line_height,
            true,
            FontWeight::Regular,
            false,
            Some(280.0),
        );
        self.render_plugin_slot(
            "statusbar.items",
            Rect::new(bounds.x + 290.0, bounds.y + 2.0, (bounds.w - 300.0).max(0.0), 20.0),
            obscured,
            actions,
            scene,
        );
    }

    fn render_plugin_slot(
        &mut self,
        slot_key: &str,
        bounds: Rect,
        obscured: bool,
        actions: &mut Vec<ViewButtonAction>,
        scene: &mut SceneBuilder,
    ) {
        if self.state.safe_mode || bounds.w <= 8.0 || bounds.h <= 8.0 {
            return;
        }
        let Some(entries) = self.state.plugin_views.get(slot_key).cloned() else {
            return;
        };
        let active_bid = self.state.active_branch_id().map(ToOwned::to_owned);
        let u = self.theme.geometry().space_unit;
        let xs = type_metrics(self.theme.geometry().text_base, TypeStep::Xs);
        let mut y = bounds.y;
        for (idx, reg) in entries.iter().enumerate() {
            if self.state.boundary.is_blocked(&reg.plugin_id, &reg.content_hash) {
                continue;
            }
            let inst = format!("slot:{slot_key}:{idx}");
            let doc = self
                .state
                .plugin_docs
                .get(&(
                    "branch".to_owned(),
                    reg.plugin_id.clone(),
                    active_bid.clone(),
                    None,
                ))
                .cloned()
                .unwrap_or_else(|| json!({}));
            let local = merge_local_defaults(
                &reg.spec.local,
                self.state.local_states.get(&inst).unwrap_or(&Value::Null),
            );
            let mut env = ViewRenderEnv {
                instance_id: &inst,
                origin: reg.origin,
                doc: &doc,
                local: &local,
                theme: &self.theme,
                mode: self.mode,
                measurer: &self.measurer,
                slot_height: bounds.h,
                approval_open: obscured,
                action_sink: actions,
            };
            let slot_rect = Rect::new(bounds.x, y, bounds.w, (bounds.y + bounds.h - y).max(0.0));
            if let Err(diag) = render_view_spec(&reg.spec, slot_rect, &mut env, scene) {
                self.state
                    .record_slot_failure(&reg.plugin_id, &reg.content_hash, diag.clone());
                let strip = Rect::new(bounds.x, y, bounds.w, 24.0_f32.min(slot_rect.h));
                scene.fill_rect(strip, self.theme.color(self.mode, "card"), 0.0);
                scene.fill_rect(
                    Rect::new(strip.x, strip.y, 2.0, strip.h),
                    self.theme.color(self.mode, "status-warning"),
                    0.0,
                );
                scene.text(
                    strip.x + 2.0 * u,
                    strip.y + 4.0,
                    format!("! {} slot failed ({})", reg.plugin_id, diag.code),
                    self.theme.color(self.mode, "status-warning"),
                    xs.size,
                    xs.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    Some((strip.w - 4.0 * u).max(0.0)),
                );
            }
            y += 32.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::anchor::DomAnchorKind;
    use vf_harness_proto::tree::{Branch, Node, SessionMeta};

    #[test]
    fn full_app_renders_all_phase0_surfaces_and_syncs_composer_dom_anchor() {
        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s1".to_owned(),
                workspace_root: "/workspace/demo-repo".to_owned(),
                title: "Fix flaky fetch".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 1,
                archived: false,
            },
            branches: vec![Branch {
                session_uid: "s1".to_owned(),
                id: "main".to_owned(),
                name: "main".to_owned(),
                head_node_id: Some(2),
                rev: 1,
                updated_ms: 1,
            }],
            nodes: vec![
                Node {
                    id: 1,
                    session_uid: "s1".to_owned(),
                    parent_id: None,
                    gen_id: None,
                    kind: NodeKind::User,
                    call_node_id: None,
                    call_id: None,
                    body: "Add retry to fetch".to_owned(),
                    meta: None,
                    blobs: Vec::new(),
                    created_ms: 1000,
                },
                Node {
                    id: 2,
                    session_uid: "s1".to_owned(),
                    parent_id: Some(1),
                    gen_id: Some(1),
                    kind: NodeKind::ToolCall,
                    call_node_id: None,
                    call_id: Some("c1".to_owned()),
                    body: "src/net.rs".to_owned(),
                    meta: Some(json!({
                        "tool_name": "read",
                        "status": "done",
                        "ui_details": {
                            "path": "src/net.rs",
                            "language": "rust",
                            "start": 1,
                            "end": 10,
                            "total_lines": 10,
                            "content": "fn fetch() {}",
                            "truncated": false
                        }
                    })),
                    blobs: Vec::new(),
                    created_ms: 2000,
                },
            ],
            execs: Vec::new(),
            last_seq: 2,
            view_revision: 1,
            plugins: Vec::new(),
            models: vec!["qwen4".to_owned()],
        });

        let frame = app.render_frame(1280.0, 800.0, 2.0);
        assert!(!frame.scene.commands.is_empty());
        let composer_anchor = frame
            .scene
            .dom_anchors
            .iter()
            .find(|a| matches!(a.kind, DomAnchorKind::ComposerTextarea));
        assert!(composer_anchor.is_some());
        assert_eq!(composer_anchor.map(|a| a.visible), Some(true));

        let ime_intents = app.dispatch_ui_event(UiEvent::ComposerKeyDown {
            key: "Enter".to_owned(),
            shift: false,
            key_code: 229,
            is_composing: false,
        });
        assert!(ime_intents.is_empty());

        app.dispatch_ui_event(UiEvent::ComposerInput {
            text: "Continue".to_owned(),
        });
        let send_intents = app.dispatch_ui_event(UiEvent::ComposerKeyDown {
            key: "Enter".to_owned(),
            shift: false,
            key_code: 13,
            is_composing: false,
        });
        assert!(matches!(
            send_intents.first(),
            Some(ClientIntent::SendMessage { .. })
        ));
    }

    #[test]
    fn transcript_and_topbar_button_action_indices_align_without_offset() {
        use crate::state::PluginRegistration;
        use vf_harness_proto::ext::Origin;
        use vf_harness_proto::tree::{Branch, Node, SessionMeta};
        use vf_harness_proto::view::ViewSpec;

        let top_btn: ViewSpec = serde_json::from_value(json!({
            "version": 1,
            "slot": {"slot": "topbar_items"},
            "local": {},
            "root": {"kind": "row", "children": [
                {"kind": "button", "label": "TopAction", "action": {"kind": "copy", "text_expr": "\"top-val\""}}
            ]}
        }))
        .unwrap_or_else(|e| panic!("bad spec: {e}"));

        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s1".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Action alignment".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 1,
                archived: false,
            },
            branches: vec![Branch {
                session_uid: "s1".to_owned(),
                id: "main".to_owned(),
                name: "main".to_owned(),
                head_node_id: Some(1),
                rev: 1,
                updated_ms: 1,
            }],
            nodes: vec![Node {
                id: 1,
                session_uid: "s1".to_owned(),
                parent_id: None,
                gen_id: Some(1),
                kind: NodeKind::ToolCall,
                call_node_id: None,
                call_id: Some("c1".to_owned()),
                body: "src/lib.rs".to_owned(),
                meta: Some(json!({
                    "tool_name": "read",
                    "status": "committed",
                    "ui_details": {
                        "path": "src/lib.rs",
                        "language": "rust",
                        "start": 1,
                        "end": 10,
                        "total_lines": 10,
                        "content": "fn a() {}",
                        "truncated": false
                    }
                })),
                blobs: Vec::new(),
                created_ms: 1,
            }],
            execs: Vec::new(),
            last_seq: 1,
            view_revision: 1,
            plugins: vec![PluginRegistration {
                plugin_id: "top.plugin".to_owned(),
                content_hash: "1112223".to_owned(),
                origin: Origin::Project,
                disabled: false,
                views: vec![top_btn],
            }],
            models: Vec::new(),
        });

        let frame = app.render_frame(1280.0, 800.0, 1.0);
        let copy_region = frame
            .scene
            .hit_regions
            .iter()
            .find(|r| r.id.starts_with("btn:act-1:"))
            .cloned();
        assert!(copy_region.is_some());
        if let Some(region) = copy_region {
            let intents = app.dispatch_ui_event(UiEvent::PointerDown {
                x: region.rect.x + 2.0,
                y: region.rect.y + 2.0,
            });
            assert_eq!(
                intents.first(),
                Some(&ClientIntent::CopyText {
                    text: "src/lib.rs".to_owned(),
                })
            );
        }
    }

    #[test]
    fn u2_plugin_slot_failure_trips_three_strike_breaker_and_popover_hides_composer() {
        use crate::state::PluginRegistration;
        use vf_harness_proto::ext::Origin;
        use vf_harness_proto::tree::{Branch, SessionMeta};
        use vf_harness_proto::view::ViewSpec;

        let broken_dock: ViewSpec = serde_json::from_value(json!({
            "version": 1,
            "slot": {"slot": "composer_dock"},
            "local": {},
            "root": {"kind": "text", "value": "${len($doc.missing)}"}
        }))
        .unwrap_or_else(|e| panic!("bad spec: {e}"));

        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s1".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Slot breaker".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 1,
                archived: false,
            },
            branches: vec![Branch {
                session_uid: "s1".to_owned(),
                id: "main".to_owned(),
                name: "main".to_owned(),
                head_node_id: None,
                rev: 1,
                updated_ms: 1,
            }],
            nodes: Vec::new(),
            execs: Vec::new(),
            last_seq: 0,
            view_revision: 1,
            plugins: vec![PluginRegistration {
                plugin_id: "dock.broken".to_owned(),
                content_hash: "badhash".to_owned(),
                origin: Origin::Project,
                disabled: false,
                views: vec![broken_dock],
            }],
            models: Vec::new(),
        });

        for _ in 0..3 {
            let _ = app.render_frame(1280.0, 800.0, 1.0);
        }
        assert!(app.state.boundary.is_blocked("dock.broken", "badhash"));

        app.health_popover_open = true;
        let frame = app.render_frame(1280.0, 800.0, 1.0);
        assert!(frame.composer_disabled);
        let ta_visible = frame
            .scene
            .dom_anchors
            .iter()
            .find(|a| matches!(a.kind, DomAnchorKind::ComposerTextarea))
            .map(|a| a.visible);
        assert_eq!(ta_visible, Some(false));
    }

    #[test]
    fn wheel_uses_real_transcript_metrics_and_prev_next_turn_steps_focus() {
        use vf_harness_proto::tree::{Branch, Node, SessionMeta};

        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        let mut nodes = Vec::new();
        for i in 1..=30_i64 {
            nodes.push(Node {
                id: i,
                session_uid: "s1".to_owned(),
                parent_id: if i == 1 { None } else { Some(i - 1) },
                gen_id: Some(i),
                kind: NodeKind::User,
                call_node_id: None,
                call_id: None,
                body: format!("Turn message number {i} with several words for wrapping"),
                meta: None,
                blobs: Vec::new(),
                created_ms: i * 1000,
            });
        }
        app.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s1".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Scroll test".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 1,
                archived: false,
            },
            branches: vec![Branch {
                session_uid: "s1".to_owned(),
                id: "main".to_owned(),
                name: "main".to_owned(),
                head_node_id: Some(30),
                rev: 1,
                updated_ms: 1,
            }],
            nodes,
            execs: Vec::new(),
            last_seq: 30,
            view_revision: 1,
            plugins: Vec::new(),
            models: Vec::new(),
        });

        let _ = app.render_frame(1280.0, 500.0, 1.0);
        assert_eq!(app.last_transcript_metrics.len(), 30);
        app.dispatch_ui_event(UiEvent::Wheel {
            x: 500.0,
            y: 250.0,
            delta_y: -300.0,
        });
        assert!(!app.transcript_scroll.follow_tail);

        app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "ArrowUp".to_owned(),
        });
        assert_eq!(app.focused_node_id, Some(30));
        app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "ArrowUp".to_owned(),
        });
        assert_eq!(app.focused_node_id, Some(29));
    }

    #[test]
    fn path_snapshot_synthesizes_builtin_cards_and_routes_approval_actions() {
        use vf_gpui::scene::DrawCommand;
        use vf_harness_proto::events::ApprovalId;

        let raw_snapshot = json!({
            "addr": { "session": "s-cards", "branch": "main" },
            "head": 10,
            "rev": 5,
            "nodes": [
                {
                    "id": 1,
                    "session_uid": "s-cards",
                    "parent_id": null,
                    "gen_id": null,
                    "kind": "user",
                    "call_node_id": null,
                    "call_id": null,
                    "body": "inspect and update",
                    "meta": null,
                    "blobs": [],
                    "created_ms": 10
                },
                {
                    "id": 2,
                    "session_uid": "s-cards",
                    "parent_id": 1,
                    "gen_id": 1,
                    "kind": "tool_call",
                    "call_node_id": null,
                    "call_id": "c-read",
                    "body": "{\"path\":\"src/lib.rs\"}",
                    "meta": { "tool": "read", "args": { "path": "src/lib.rs" }, "thought": null },
                    "blobs": [],
                    "created_ms": 11
                },
                {
                    "id": 3,
                    "session_uid": "s-cards",
                    "parent_id": 2,
                    "gen_id": null,
                    "kind": "tool_result",
                    "call_node_id": 2,
                    "call_id": "c-read",
                    "body": "pub fn a() {}\npub fn b() {}\n",
                    "meta": { "tool": "read", "is_error": false },
                    "blobs": [],
                    "created_ms": 12
                },
                {
                    "id": 4,
                    "session_uid": "s-cards",
                    "parent_id": 3,
                    "gen_id": 2,
                    "kind": "tool_call",
                    "call_node_id": null,
                    "call_id": "c-bash",
                    "body": "{\"command\":\"cargo test -q\"}",
                    "meta": { "tool": "bash", "args": { "command": "cargo test -q" }, "thought": null },
                    "blobs": [],
                    "created_ms": 13
                },
                {
                    "id": 5,
                    "session_uid": "s-cards",
                    "parent_id": 4,
                    "gen_id": null,
                    "kind": "tool_result",
                    "call_node_id": 4,
                    "call_id": "c-bash",
                    "body": "3 passed\n[stderr]\nwarning: unused\n[exit 0]",
                    "meta": { "tool": "bash", "is_error": false },
                    "blobs": [],
                    "created_ms": 14
                },
                {
                    "id": 6,
                    "session_uid": "s-cards",
                    "parent_id": 5,
                    "gen_id": 3,
                    "kind": "tool_call",
                    "call_node_id": null,
                    "call_id": "c-write",
                    "body": "{\"path\":\"out.txt\",\"content\":\"hello world\"}",
                    "meta": { "tool": "write", "args": { "path": "out.txt", "content": "hello world" }, "thought": null },
                    "blobs": [],
                    "created_ms": 15
                },
                {
                    "id": 7,
                    "session_uid": "s-cards",
                    "parent_id": 6,
                    "gen_id": null,
                    "kind": "tool_result",
                    "call_node_id": 6,
                    "call_id": "c-write",
                    "body": "wrote 11 bytes",
                    "meta": { "tool": "write", "is_error": false },
                    "blobs": [],
                    "created_ms": 16
                },
                {
                    "id": 8,
                    "session_uid": "s-cards",
                    "parent_id": 7,
                    "gen_id": 4,
                    "kind": "tool_call",
                    "call_node_id": null,
                    "call_id": "c-edit",
                    "body": "{\"path\":\"src/lib.rs\",\"old\":\"pub fn a() {}\",\"new\":\"pub fn a() -> i32 { 1 }\"}",
                    "meta": {
                        "tool": "edit",
                        "args": {
                            "path": "src/lib.rs",
                            "old": "pub fn a() {}",
                            "new": "pub fn a() -> i32 { 1 }"
                        },
                        "thought": null
                    },
                    "blobs": [],
                    "created_ms": 17
                },
                {
                    "id": 9,
                    "session_uid": "s-cards",
                    "parent_id": 8,
                    "gen_id": null,
                    "kind": "tool_result",
                    "call_node_id": 8,
                    "call_id": "c-edit",
                    "body": "edited 1 occurrence",
                    "meta": { "tool": "edit", "is_error": false },
                    "blobs": [],
                    "created_ms": 18
                },
                {
                    "id": 10,
                    "session_uid": "s-cards",
                    "parent_id": 9,
                    "gen_id": 5,
                    "kind": "tool_call",
                    "call_node_id": null,
                    "call_id": "c-ask",
                    "body": "{\"command\":\"touch ok.txt\"}",
                    "meta": { "tool": "bash", "args": { "command": "touch ok.txt" }, "thought": null },
                    "blobs": [],
                    "created_ms": 19
                }
            ],
            "run": { "id": 1, "epoch": 1, "status": "parked", "turn_key": "t1", "owner": "p1" },
            "approvals": [{
                "approval": { "call_node_id": 10, "fingerprint": "fp-10" },
                "run_id": 1,
                "tool": "bash",
                "args": { "command": "touch ok.txt" }
            }],
            "steer": []
        });

        let snap: PathSnapshot = match serde_json::from_value(raw_snapshot) {
            Ok(s) => s,
            Err(e) => panic!("invalid path snapshot json: {e}"),
        };
        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.load_path_snapshot(snap);

        let frame = app.render_frame(1280.0, 2400.0, 1.0);
        let texts: Vec<&str> = frame
            .scene
            .commands
            .iter()
            .filter_map(|cmd| match cmd {
                DrawCommand::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();

        assert!(!texts.iter().any(|t| t.contains("view failed")));
        for expected in [
            "L1-2 of 2",
            "$ cargo test -q",
            "exit 0",
            "3 passed",
            "out.txt",
            "created",
            "11 bytes",
            "+1",
            "-1",
            "pub fn a() -> i32 { 1 }",
            "$ touch ok.txt",
            "Allow once",
            "Deny",
        ] {
            assert!(
                texts.iter().any(|t| t.contains(expected)),
                "missing rendered text {expected:?} in {texts:?}"
            );
        }

        let Some(allow_region) = frame
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "exec:approve" && r.payload == "10")
            .cloned()
        else {
            panic!("missing exec:approve hit region");
        };
        let Some(deny_region) = frame
            .scene
            .hit_regions
            .iter()
            .find(|r| r.action == "exec:deny" && r.payload == "10")
            .cloned()
        else {
            panic!("missing exec:deny hit region");
        };

        let expected_id = ApprovalId {
            call_node_id: 10,
            fingerprint: "fp-10".to_owned(),
        };
        let allow_intents = app.dispatch_ui_event(UiEvent::PointerDown {
            x: allow_region.rect.x + 2.0,
            y: allow_region.rect.y + 2.0,
        });
        assert_eq!(
            allow_intents.first(),
            Some(&ClientIntent::ResolveApproval {
                approval: expected_id.clone(),
                decision: ApprovalDecision::Allow,
            })
        );
        if let Some(first) = allow_intents.first() {
            let wire = serde_json::to_value(first);
            assert_eq!(
                wire.ok(),
                Some(json!({
                    "kind": "resolve_approval",
                    "approval": { "call_node_id": 10, "fingerprint": "fp-10" },
                    "decision": "allow"
                }))
            );
        }

        let deny_intents = app.dispatch_ui_event(UiEvent::PointerDown {
            x: deny_region.rect.x + 2.0,
            y: deny_region.rect.y + 2.0,
        });
        assert_eq!(
            deny_intents.first(),
            Some(&ClientIntent::ResolveApproval {
                approval: expected_id.clone(),
                decision: ApprovalDecision::Deny,
            })
        );

        let key_intents = app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "Enter".to_owned(),
        });
        assert_eq!(
            key_intents.first(),
            Some(&ClientIntent::ResolveApproval {
                approval: expected_id,
                decision: ApprovalDecision::Allow,
            })
        );
    }
}
