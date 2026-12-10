use std::collections::VecDeque;

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder};
use vf_gpui::text::{TextMeasurer, TypeStep, truncate_middle, type_metrics};
use vf_gpui::theme::{Color, ThemeMode, ThemeTokenStore};
use vf_harness_proto::ext::{SandboxMode, SandboxPolicy};

use crate::state::{
    ClientIntent, PermissionRisk, PluginTier, SandboxDenialItem, SandboxGrant, TrustRequest,
    abbreviate_home, format_fingerprint_16,
};

const ARM_DELAY_DEFAULT_MS: u64 = 500;
const ARM_DELAY_PROTECTED_READ_MS: u64 = 1500;
const KEY_HINT_DURATION_MS: u64 = 2000;
const COPIED_DURATION_MS: u64 = 1500;

/// Elevation modal visual variant determined by the most sensitive grant item.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ElevationVariant {
    WriteOutsideRoots,
    Network,
    ProtectedRead { target_path: String },
}

/// Lifecycle state for the workspace plugin trust reload transaction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrustApplyState {
    Idle,
    Applying { op_id: String },
    Error { stage: String, message: String },
}

/// State for an active or queued Workspace Plugin Trust modal (Section 13.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrustModalState {
    pub req: TrustRequest,
    pub show_all_permissions: bool,
    pub apply_state: TrustApplyState,
}

/// State for an active or queued OS Sandbox Allow Once modal (Section 10.3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElevationModalState {
    pub call_node_id: i64,
    pub tool_name: String,
    pub command_or_arg: String,
    pub policy: SandboxPolicy,
    pub denials: Vec<SandboxDenialItem>,
    pub grant: SandboxGrant,
    pub variant: ElevationVariant,
    pub checkbox_checked: bool,
}

/// Request parameters queued when opening a sandbox elevation modal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElevationRequest {
    pub call_node_id: i64,
    pub tool_name: String,
    pub command_or_arg: String,
    pub policy: SandboxPolicy,
    pub denials: Vec<SandboxDenialItem>,
    pub grant: SandboxGrant,
}

#[derive(Clone, Copy)]
struct FieldRow<'a> {
    x: f32,
    y: f32,
    w: f32,
    label: &'a str,
    value: &'a str,
    value_color: Color,
}

/// Tagged payload inside the single-slot Ring 0 security dialog queue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QueuedSecurityDialog {
    Trust(TrustModalState),
    Elevation(ElevationModalState),
}

/// Focusable control inside the active security dialog in reading order.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DialogFocusTarget {
    CopyHash,
    ShowMorePermissions,
    ProtectedCheckbox,
    SafeButton,
    ApproveButton,
}

/// Active Ring 0 modal with timing, focus trapping, and transient hint state.
#[derive(Clone, Debug, PartialEq)]
pub struct ActiveSecurityDialog {
    pub payload: QueuedSecurityDialog,
    pub opened_at_ms: u64,
    pub arm_delay_ms: u64,
    pub focus: DialogFocusTarget,
    pub key_hint_until_ms: Option<u64>,
    pub copied_until_ms: Option<u64>,
    pub scroll_y: f32,
    pub max_scroll_y: f32,
}

impl ActiveSecurityDialog {
    pub fn is_armed(&self, now_ms: u64) -> bool {
        now_ms.saturating_sub(self.opened_at_ms) >= self.arm_delay_ms
    }

    pub fn is_applying(&self) -> bool {
        matches!(
            &self.payload,
            QueuedSecurityDialog::Trust(t) if matches!(t.apply_state, TrustApplyState::Applying { .. })
        )
    }

    pub fn approve_gate_met(&self, now_ms: u64) -> bool {
        if !self.is_armed(now_ms) || self.is_applying() {
            return false;
        }
        match &self.payload {
            QueuedSecurityDialog::Trust(_) => true,
            QueuedSecurityDialog::Elevation(el) => match el.variant {
                ElevationVariant::ProtectedRead { .. } => el.checkbox_checked,
                ElevationVariant::WriteOutsideRoots | ElevationVariant::Network => true,
            },
        }
    }

    pub fn focus_targets(&self) -> Vec<DialogFocusTarget> {
        match &self.payload {
            QueuedSecurityDialog::Trust(t) => {
                let mut list = vec![DialogFocusTarget::CopyHash];
                if t.req.permissions.len() > 8 {
                    list.push(DialogFocusTarget::ShowMorePermissions);
                }
                list.push(DialogFocusTarget::SafeButton);
                list.push(DialogFocusTarget::ApproveButton);
                list
            }
            QueuedSecurityDialog::Elevation(el) => {
                let mut list = Vec::new();
                if matches!(el.variant, ElevationVariant::ProtectedRead { .. }) {
                    list.push(DialogFocusTarget::ProtectedCheckbox);
                }
                list.push(DialogFocusTarget::SafeButton);
                list.push(DialogFocusTarget::ApproveButton);
                list
            }
        }
    }
}

/// FIFO queue showing at most one Ring 0 security dialog at a time.
#[derive(Clone, Debug, Default)]
pub struct SecurityDialogQueue {
    pub active: Option<ActiveSecurityDialog>,
    pub pending: VecDeque<QueuedSecurityDialog>,
    pub return_focus_node_id: Option<i64>,
}

impl SecurityDialogQueue {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_open(&self) -> bool {
        self.active.is_some()
    }

    pub fn total_count(&self) -> usize {
        usize::from(self.active.is_some()) + self.pending.len()
    }

    pub fn enqueue_trust(&mut self, req: TrustRequest, now_ms: u64, return_focus: Option<i64>) {
        let already = self.active.as_ref().is_some_and(|a| {
            matches!(&a.payload, QueuedSecurityDialog::Trust(t) if t.req.plugin_id == req.plugin_id && t.req.content_hash == req.content_hash)
        }) || self.pending.iter().any(|p| {
            matches!(p, QueuedSecurityDialog::Trust(t) if t.req.plugin_id == req.plugin_id && t.req.content_hash == req.content_hash)
        });
        if already {
            return;
        }
        let item = QueuedSecurityDialog::Trust(TrustModalState {
            req,
            show_all_permissions: false,
            apply_state: TrustApplyState::Idle,
        });
        self.push_item(item, now_ms, return_focus);
    }

    pub fn enqueue_elevation(
        &mut self,
        req: ElevationRequest,
        now_ms: u64,
        return_focus: Option<i64>,
    ) {
        let already = self.active.as_ref().is_some_and(|a| {
            matches!(&a.payload, QueuedSecurityDialog::Elevation(e) if e.call_node_id == req.call_node_id && e.grant.fingerprint == req.grant.fingerprint)
        }) || self.pending.iter().any(|p| {
            matches!(p, QueuedSecurityDialog::Elevation(e) if e.call_node_id == req.call_node_id && e.grant.fingerprint == req.grant.fingerprint)
        });
        if already {
            return;
        }
        let variant = classify_elevation_variant(&req.policy, &req.denials, &req.grant);
        let item = QueuedSecurityDialog::Elevation(ElevationModalState {
            call_node_id: req.call_node_id,
            tool_name: req.tool_name,
            command_or_arg: req.command_or_arg,
            policy: req.policy,
            denials: req.denials,
            grant: req.grant,
            variant,
            checkbox_checked: false,
        });
        self.push_item(item, now_ms, return_focus);
    }

    fn push_item(&mut self, item: QueuedSecurityDialog, now_ms: u64, return_focus: Option<i64>) {
        if self.active.is_none() {
            self.return_focus_node_id = return_focus;
            self.active = Some(activate_item(item, now_ms));
        } else {
            self.pending.push_back(item);
        }
    }

    pub fn advance(&mut self, now_ms: u64) -> Option<i64> {
        self.active = self.pending.pop_front().map(|it| activate_item(it, now_ms));
        if self.active.is_none() {
            self.return_focus_node_id.take()
        } else {
            None
        }
    }

    /// Removes active and queued trust dialogs for a removed plugin.
    pub fn remove_trust_for_plugin(&mut self, plugin_id: &str, now_ms: u64) -> Option<i64> {
        self.pending.retain(|item| {
            !matches!(
                item,
                QueuedSecurityDialog::Trust(t) if t.req.plugin_id == plugin_id
            )
        });
        let active_matches = self.active.as_ref().is_some_and(|active| {
            matches!(
                &active.payload,
                QueuedSecurityDialog::Trust(t) if t.req.plugin_id == plugin_id
            )
        });
        if active_matches {
            return self.advance(now_ms);
        }
        None
    }

    pub fn next_timer_ms(&self, now_ms: u64, reduced_motion: bool) -> Option<u64> {
        let active = self.active.as_ref()?;
        let mut next: Option<u64> = None;
        let arm_at = active.opened_at_ms.saturating_add(active.arm_delay_ms);
        if now_ms < arm_at {
            let rem = arm_at.saturating_sub(now_ms);
            next = Some(if reduced_motion { rem } else { rem.min(50) });
        }
        if let Some(until) = active.key_hint_until_ms
            && now_ms < until
        {
            let d = until.saturating_sub(now_ms);
            next = Some(next.map_or(d, |cur| cur.min(d)));
        }
        if let Some(until) = active.copied_until_ms
            && now_ms < until
        {
            let d = until.saturating_sub(now_ms);
            next = Some(next.map_or(d, |cur| cur.min(d)));
        }
        next
    }
}

fn activate_item(payload: QueuedSecurityDialog, now_ms: u64) -> ActiveSecurityDialog {
    let arm_delay_ms = match &payload {
        QueuedSecurityDialog::Elevation(el)
            if matches!(el.variant, ElevationVariant::ProtectedRead { .. }) =>
        {
            ARM_DELAY_PROTECTED_READ_MS
        }
        _ => ARM_DELAY_DEFAULT_MS,
    };
    ActiveSecurityDialog {
        payload,
        opened_at_ms: now_ms,
        arm_delay_ms,
        focus: DialogFocusTarget::SafeButton,
        key_hint_until_ms: None,
        copied_until_ms: None,
        scroll_y: 0.0,
        max_scroll_y: 0.0,
    }
}

pub fn classify_elevation_variant(
    policy: &SandboxPolicy,
    denials: &[SandboxDenialItem],
    grant: &SandboxGrant,
) -> ElevationVariant {
    for add in &grant.adds {
        if add.kind == "protected_read" {
            let raw_target = add.path.clone().unwrap_or_default();
            return ElevationVariant::ProtectedRead {
                target_path: abbreviate_home(&raw_target, Some(policy)),
            };
        }
        if add.kind == "read" {
            let raw_target = add.path.clone().unwrap_or_default();
            let is_protected = denials.iter().any(|d| d.protected)
                || policy
                    .denied_read_paths
                    .iter()
                    .any(|p| !p.is_empty() && raw_target.starts_with(p));
            if is_protected {
                return ElevationVariant::ProtectedRead {
                    target_path: abbreviate_home(&raw_target, Some(policy)),
                };
            }
        }
    }
    if grant.adds.iter().any(|a| a.kind == "network") {
        return ElevationVariant::Network;
    }
    ElevationVariant::WriteOutsideRoots
}

/// Outcome returned when a key event is routed to an open Ring 0 security dialog.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DialogActionOutcome {
    pub intents: Vec<ClientIntent>,
    pub kept_denied_call_id: Option<i64>,
    pub allowed_once_call_id: Option<i64>,
    pub trust_applying: Option<(String, String, String)>,
    pub cancelled_trust_op: Option<String>,
    pub restore_focus_node_id: Option<i64>,
}

/// Processes a key event while a security dialog is open, trapping focus and ignoring repeats.
#[allow(clippy::too_many_arguments)]
pub fn handle_dialog_key(
    queue: &mut SecurityDialogQueue,
    mod_primary: bool,
    alt: bool,
    shift: bool,
    key: &str,
    repeat: bool,
    now_ms: u64,
    session_uid: &str,
    branch_id: &str,
    next_op_id: &mut dyn FnMut() -> String,
) -> DialogActionOutcome {
    let mut out = DialogActionOutcome::default();
    if repeat {
        return out;
    }
    let Some(active) = queue.active.as_mut() else {
        return out;
    };

    if key == "Escape" || key == "Esc" {
        return trigger_safe_action(queue, now_ms, session_uid, branch_id, next_op_id);
    }

    if active.is_applying() {
        return out;
    }

    if key == "Tab" {
        let targets = active.focus_targets();
        if !targets.is_empty() {
            let cur_pos = targets.iter().position(|t| *t == active.focus).unwrap_or(0);
            let next_pos = if shift {
                cur_pos
                    .checked_sub(1)
                    .unwrap_or_else(|| targets.len().saturating_sub(1))
            } else {
                (cur_pos + 1) % targets.len()
            };
            if let Some(&next_target) = targets.get(next_pos) {
                active.focus = next_target;
            }
        }
        return out;
    }

    if mod_primary && !alt && !shift && key == "Enter" {
        if active.approve_gate_met(now_ms) {
            return trigger_approve_action(queue, now_ms, session_uid, branch_id, next_op_id);
        }
        return out;
    }

    let is_enter = key == "Enter" && !mod_primary && !alt;
    let is_space = key == " " || key == "Spacebar";
    if !is_enter && !is_space {
        return out;
    }

    match active.focus {
        DialogFocusTarget::ApproveButton => {
            if !active.is_applying() {
                active.key_hint_until_ms = Some(now_ms.saturating_add(KEY_HINT_DURATION_MS));
            }
        }
        DialogFocusTarget::CopyHash => {
            if let QueuedSecurityDialog::Trust(t) = &active.payload {
                out.intents.push(ClientIntent::CopyText {
                    text: t.req.content_hash.clone(),
                });
                active.copied_until_ms = Some(now_ms.saturating_add(COPIED_DURATION_MS));
            }
        }
        DialogFocusTarget::ShowMorePermissions => {
            if let QueuedSecurityDialog::Trust(t) = &mut active.payload {
                t.show_all_permissions = !t.show_all_permissions;
            }
        }
        DialogFocusTarget::ProtectedCheckbox => {
            if is_space {
                if let QueuedSecurityDialog::Elevation(el) = &mut active.payload {
                    el.checkbox_checked = !el.checkbox_checked;
                }
            } else {
                return trigger_safe_action(queue, now_ms, session_uid, branch_id, next_op_id);
            }
        }
        DialogFocusTarget::SafeButton => {
            return trigger_safe_action(queue, now_ms, session_uid, branch_id, next_op_id);
        }
    }

    out
}

pub fn trigger_safe_action(
    queue: &mut SecurityDialogQueue,
    now_ms: u64,
    session_uid: &str,
    branch_id: &str,
    next_op_id: &mut dyn FnMut() -> String,
) -> DialogActionOutcome {
    let mut out = DialogActionOutcome::default();
    let Some(active) = queue.active.take() else {
        return out;
    };
    match active.payload {
        QueuedSecurityDialog::Trust(t) => {
            if let TrustApplyState::Applying { op_id } = t.apply_state {
                out.cancelled_trust_op = Some(op_id.clone());
                out.intents.push(ClientIntent::CancelPluginTrust {
                    plugin_id: t.req.plugin_id,
                    content_hash: t.req.content_hash,
                    op_id,
                });
            }
        }
        QueuedSecurityDialog::Elevation(el) => {
            let op_id = next_op_id();
            out.kept_denied_call_id = Some(el.call_node_id);
            out.intents.push(ClientIntent::SandboxKeepDenied {
                session_uid: session_uid.to_owned(),
                branch_id: branch_id.to_owned(),
                call_node_id: el.call_node_id,
                op_id,
            });
        }
    }
    out.restore_focus_node_id = queue.advance(now_ms);
    out
}

pub fn trigger_approve_action(
    queue: &mut SecurityDialogQueue,
    now_ms: u64,
    session_uid: &str,
    branch_id: &str,
    next_op_id: &mut dyn FnMut() -> String,
) -> DialogActionOutcome {
    let mut out = DialogActionOutcome::default();
    let Some(active) = queue.active.as_mut() else {
        return out;
    };
    if !active.approve_gate_met(now_ms) {
        return out;
    }

    let op_id = next_op_id();
    match &mut active.payload {
        QueuedSecurityDialog::Trust(t) => {
            t.apply_state = TrustApplyState::Applying {
                op_id: op_id.clone(),
            };
            out.trust_applying = Some((
                op_id.clone(),
                t.req.plugin_id.clone(),
                t.req.content_hash.clone(),
            ));
            out.intents.push(ClientIntent::TrustPlugin {
                plugin_id: t.req.plugin_id.clone(),
                content_hash: t.req.content_hash.clone(),
                op_id,
            });
            return out;
        }
        QueuedSecurityDialog::Elevation(_) => {}
    }

    if let Some(active) = queue.active.take()
        && let QueuedSecurityDialog::Elevation(el) = active.payload
    {
        out.allowed_once_call_id = Some(el.call_node_id);
        out.intents.push(ClientIntent::SandboxAllowOnce {
            session_uid: session_uid.to_owned(),
            branch_id: branch_id.to_owned(),
            call_node_id: el.call_node_id,
            grant: el.grant,
            op_id,
        });
        out.restore_focus_node_id = queue.advance(now_ms);
    }
    out
}

/// Renders the active Ring 0 security dialog (scrim from `y = 28` plus centered modal).
#[allow(clippy::too_many_arguments)]
pub fn render_security_dialog(
    queue: &mut SecurityDialogQueue,
    viewport_w: f32,
    viewport_h: f32,
    now_ms: u64,
    reduced_motion: bool,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    let total_count = queue.total_count();
    let Some(active) = queue.active.as_mut() else {
        return;
    };

    let geom = theme.geometry().clone();
    let u = geom.space_unit;
    let bar_h = geom.ring0_bar_height;
    let pad = 6.0 * u;

    let scrim = Rect::new(0.0, bar_h, viewport_w, (viewport_h - bar_h).max(0.0));
    scene.fill_rect(scrim, theme.color(mode, "overlay"), 0.0);
    scene.push_hit(HitRegion {
        id: "dialog:scrim".to_owned(),
        rect: scrim,
        cursor: CursorKind::Default,
        action: "dialog:scrim".to_owned(),
        payload: String::new(),
    });

    let dlg_w = 560.0_f32.min((viewport_w - 32.0).max(260.0));
    let max_dlg_h = (viewport_h - bar_h - 96.0).max(200.0);
    let inner_w = (dlg_w - 2.0 * pad).max(120.0);

    let lg = type_metrics(geom.text_base, TypeStep::Lg);
    let base = type_metrics(geom.text_base, TypeStep::Base);
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);

    let title_h = lg.line_height + 3.0 * u;
    let footer_error_h = match &active.payload {
        QueuedSecurityDialog::Trust(t)
            if matches!(t.apply_state, TrustApplyState::Error { .. }) =>
        {
            sm.line_height + 2.0 * u
        }
        _ => 0.0,
    };
    let hint_extra_h = if active.key_hint_until_ms.is_some_and(|until| now_ms < until) {
        xs.line_height + u
    } else {
        0.0
    };
    let footer_h = 6.0 * u + 32.0 + footer_error_h + hint_extra_h;
    let content_h = measure_dialog_body_height(&active.payload, inner_w, u, theme, measurer);

    let ideal_h = 2.0 * pad + title_h + content_h + footer_h;
    let dlg_h = ideal_h.min(max_dlg_h);
    let body_viewport_h = (dlg_h - 2.0 * pad - title_h - footer_h).max(40.0);
    active.max_scroll_y = (content_h - body_viewport_h).max(0.0);
    active.scroll_y = active.scroll_y.clamp(0.0, active.max_scroll_y);

    let dlg_x = ((viewport_w - dlg_w) * 0.5).max(8.0);
    let dlg_y = bar_h
        + ((viewport_h - bar_h - dlg_h) * 0.5)
            .max(48.0)
            .min((viewport_h - bar_h - dlg_h).max(0.0));
    let dlg_rect = Rect::new(dlg_x, dlg_y, dlg_w, dlg_h);

    if mode == ThemeMode::Light {
        scene.fill_rect(
            Rect::new(dlg_rect.x, dlg_rect.y + 4.0, dlg_rect.w, dlg_rect.h),
            Color::rgba(11, 15, 19, 41),
            geom.radius_lg(),
        );
    }
    scene.fill_rect(
        dlg_rect,
        theme.color(mode, "surface-elevated"),
        geom.radius_lg(),
    );
    scene.stroke_rect(
        dlg_rect,
        theme.color(mode, "border"),
        1.0,
        geom.radius_lg(),
        false,
    );
    scene.push_hit(HitRegion {
        id: "dialog:surface".to_owned(),
        rect: dlg_rect,
        cursor: CursorKind::Default,
        action: "dialog:noop".to_owned(),
        payload: String::new(),
    });

    let title_text = dialog_title(&active.payload);
    scene.text(
        dlg_rect.x + pad,
        dlg_rect.y + pad,
        title_text,
        theme.color(mode, "foreground"),
        lg.size,
        lg.line_height,
        false,
        FontWeight::Semibold,
        false,
        Some((inner_w - if total_count > 1 { 64.0 } else { 0.0 }).max(80.0)),
    );
    if total_count > 1 {
        let q_label = format!("1 of {total_count}");
        let qw = measurer.measure_width(&q_label, xs.size, false);
        scene.text(
            dlg_rect.x + dlg_rect.w - pad - qw,
            dlg_rect.y + pad + 3.0,
            q_label,
            theme.color(mode, "muted-foreground"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(64.0),
        );
    }

    let body_rect = Rect::new(
        dlg_rect.x + pad,
        dlg_rect.y + pad + title_h,
        inner_w,
        body_viewport_h,
    );
    scene.push_clip(body_rect);
    let body_start_y = body_rect.y - active.scroll_y;
    match &active.payload {
        QueuedSecurityDialog::Trust(t) => render_trust_body(
            t,
            body_rect.x,
            body_start_y,
            body_rect.w,
            active.focus,
            active.copied_until_ms.is_some_and(|until| now_ms < until),
            theme,
            mode,
            measurer,
            scene,
        ),
        QueuedSecurityDialog::Elevation(el) => render_elevation_body(
            el,
            body_rect.x,
            body_start_y,
            body_rect.w,
            active.focus,
            theme,
            mode,
            measurer,
            scene,
        ),
    }
    scene.pop_clip();

    if active.max_scroll_y > 0.0 {
        let bar_track_h = body_rect.h;
        let thumb_h = ((body_rect.h / content_h) * bar_track_h).clamp(24.0, bar_track_h);
        let ratio = active.scroll_y / active.max_scroll_y;
        let thumb_y = body_rect.y + ratio * (bar_track_h - thumb_h);
        scene.fill_rect(
            Rect::new(dlg_rect.x + dlg_rect.w - 8.0, thumb_y, 4.0, thumb_h),
            theme.color(mode, "border"),
            2.0,
        );
    }

    let footer_top = dlg_rect.y + dlg_rect.h - pad - footer_h + 6.0 * u;
    if let QueuedSecurityDialog::Trust(t) = &active.payload
        && let TrustApplyState::Error { stage, message } = &t.apply_state
    {
        scene.text(
            dlg_rect.x + pad,
            footer_top - footer_error_h,
            format!("Reload failed at {stage}: {message}"),
            theme.color(mode, "status-error"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(inner_w),
        );
    }

    render_dialog_footer(
        active,
        Rect::new(dlg_rect.x + pad, footer_top, inner_w, 32.0),
        now_ms,
        reduced_motion,
        theme,
        mode,
        measurer,
        &base,
        &xs,
        scene,
    );
}

fn dialog_title(payload: &QueuedSecurityDialog) -> &'static str {
    match payload {
        QueuedSecurityDialog::Trust(t) => {
            if t.req.previous_trust.is_some() {
                "Plugin changed. Trust the new version?"
            } else {
                "Trust this plugin?"
            }
        }
        QueuedSecurityDialog::Elevation(el) => match el.variant {
            ElevationVariant::WriteOutsideRoots => "Allow once?",
            ElevationVariant::Network => "Allow network once?",
            ElevationVariant::ProtectedRead { .. } => "Allow reading a protected path?",
        },
    }
}

fn measure_dialog_body_height(
    payload: &QueuedSecurityDialog,
    inner_w: f32,
    u: f32,
    theme: &ThemeTokenStore,
    measurer: &dyn TextMeasurer,
) -> f32 {
    let base = type_metrics(theme.geometry().text_base, TypeStep::Base);
    let sm = type_metrics(theme.geometry().text_base, TypeStep::Sm);

    match payload {
        QueuedSecurityDialog::Trust(t) => {
            let id_lines = measurer
                .wrap_lines(&t.req.plugin_id, inner_w, base.size, true)
                .len()
                .max(1) as f32;
            let mut h = id_lines * base.line_height + sm.line_height + u + 20.0 + 3.0 * u;
            if let Some(prev) = &t.req.previous_trust {
                let rows = if prev.adds.is_empty() && prev.removes.is_empty() {
                    3.0
                } else {
                    2.0 + (prev.adds.len() + prev.removes.len()) as f32
                };
                h += 4.0 * u + sm.line_height + rows * (24.0 + u) + 3.0 * u;
            }
            h += 24.0 + 3.0 * u;
            h += sm.line_height + u;
            let visible_perms = if t.show_all_permissions {
                t.req.permissions.len()
            } else {
                t.req.permissions.len().min(8)
            };
            h += (visible_perms as f32) * 28.0;
            if t.req.permissions.len() > 8 {
                h += 24.0;
            }
            let sb_lines = measurer
                .wrap_lines(&t.req.sandbox_summary, inner_w, sm.size, false)
                .len()
                .max(1) as f32;
            h += u + sb_lines * sm.line_height + 2.0 * u;
            h += 2.0 * sm.line_height;
            h
        }
        QueuedSecurityDialog::Elevation(el) => {
            let mut h = 0.0_f32;
            if let ElevationVariant::ProtectedRead { target_path } = &el.variant {
                let body = format!(
                    "{} would be able to read {target_path} and send it anywhere its output goes, including the model.",
                    el.tool_name
                );
                let lines = measurer
                    .wrap_lines(&body, (inner_w - 6.0 * u).max(80.0), sm.size, false)
                    .len()
                    .max(1) as f32;
                h += 4.0 * u + sm.line_height + lines * sm.line_height + 3.0 * u;
            } else {
                h += base.line_height + 3.0 * u;
            }
            let mut rows = 1_usize; // Command
            if el.policy.workspace_root.is_some() {
                rows += 1;
            }
            rows += el.denials.len().max(1);
            rows += el.grant.adds.len().max(1);
            if matches!(el.variant, ElevationVariant::Network) {
                rows += 1;
            }
            rows += 2; // Keeps + Fingerprint
            h += (rows as f32) * (24.0 + u) + 2.0 * u;
            if matches!(el.variant, ElevationVariant::ProtectedRead { .. }) {
                h += 24.0 + 2.0 * u;
            }
            h += 2.0 * sm.line_height;
            h
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_trust_body(
    t: &TrustModalState,
    x: f32,
    mut y: f32,
    w: f32,
    focus: DialogFocusTarget,
    copied: bool,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry().clone();
    let u = geom.space_unit;
    let base = type_metrics(geom.text_base, TypeStep::Base);
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);

    for line in measurer.wrap_lines(&t.req.plugin_id, w, base.size, true) {
        scene.text(
            x,
            y,
            line,
            theme.color(mode, "foreground"),
            base.size,
            base.line_height,
            true,
            FontWeight::Medium,
            false,
            None,
        );
        y += base.line_height;
    }

    scene.text(
        x,
        y,
        t.req.manifest_path.clone(),
        theme.color(mode, "muted-foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(w),
    );
    y += sm.line_height + u;

    let mut bx = x;
    let (tier_label, tier_col) = match t.req.tier {
        PluginTier::B => ("Tier B  JS worker", theme.color(mode, "foreground")),
        PluginTier::C1 => (
            "Tier C1  Project command",
            theme.color(mode, "status-warning"),
        ),
        PluginTier::A => ("Tier A  Declarative", theme.color(mode, "foreground")),
        PluginTier::C2 => ("Tier C2  Global service", theme.color(mode, "foreground")),
    };
    let tier_border = match t.req.tier {
        PluginTier::C1 => theme.color(mode, "status-warning"),
        _ => theme.color(mode, "border"),
    };
    let tier_w = measurer.measure_width(tier_label, xs.size, false) + 4.0 * u;
    let tier_rect = Rect::new(bx, y, tier_w, 20.0);
    scene.stroke_rect(tier_rect, tier_border, 1.0, 10.0, false);
    scene.text(
        tier_rect.x + 2.0 * u,
        tier_rect.y + 2.0,
        tier_label,
        tier_col,
        xs.size,
        xs.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(tier_w),
    );
    bx += tier_w + 2.0 * u;

    for cap in ordered_capabilities(&t.req.capabilities) {
        let cw = measurer.measure_width(&cap, xs.size, false) + 3.0 * u;
        if bx + cw > x + w {
            bx = x;
            y += 24.0;
        }
        let crect = Rect::new(bx, y, cw, 20.0);
        scene.fill_rect(crect, theme.color(mode, "secondary"), 10.0);
        scene.text(
            crect.x + 1.5 * u,
            crect.y + 2.0,
            cap,
            theme.color(mode, "secondary-foreground"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(cw),
        );
        bx += cw + u;
    }
    y += 20.0 + 3.0 * u;

    if let Some(prev) = &t.req.previous_trust {
        let rows_count = if prev.adds.is_empty() && prev.removes.is_empty() {
            3.0
        } else {
            2.0 + (prev.adds.len() + prev.removes.len()) as f32
        };
        let box_h = 4.0 * u + sm.line_height + rows_count * (24.0 + u);
        let box_rect = Rect::new(x, y, w, box_h);
        scene.fill_rect(box_rect, theme.color(mode, "muted"), geom.radius_sm());
        scene.fill_rect(
            Rect::new(box_rect.x, box_rect.y, 2.0, box_rect.h),
            theme.color(mode, "status-warning"),
            0.0,
        );
        let mut cy = box_rect.y + 2.0 * u;
        scene.text(
            box_rect.x + 3.0 * u,
            cy,
            "Changed since you trusted it",
            theme.color(mode, "status-warning"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((w - 6.0 * u).max(40.0)),
        );
        cy += sm.line_height + u;
        let trusted_txt = format!(
            "{}   on {}",
            format_fingerprint_16(&prev.content_hash),
            prev.trusted_at
        );
        draw_field_row(
            FieldRow {
                x: box_rect.x + 3.0 * u,
                y: cy,
                w: w - 6.0 * u,
                label: "Trusted",
                value: &trusted_txt,
                value_color: theme.color(mode, "foreground"),
            },
            theme,
            mode,
            scene,
        );
        cy += 24.0 + u;
        let now_txt = format_fingerprint_16(&t.req.content_hash);
        draw_field_row(
            FieldRow {
                x: box_rect.x + 3.0 * u,
                y: cy,
                w: w - 6.0 * u,
                label: "Now",
                value: &now_txt,
                value_color: theme.color(mode, "foreground"),
            },
            theme,
            mode,
            scene,
        );
        cy += 24.0 + u;
        if prev.adds.is_empty() && prev.removes.is_empty() {
            scene.text(
                box_rect.x + 3.0 * u,
                cy + 3.0,
                "Same permissions. Only the content changed.",
                theme.color(mode, "muted-foreground"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some((w - 6.0 * u).max(40.0)),
            );
        } else {
            for add in &prev.adds {
                draw_field_row(
                    FieldRow {
                        x: box_rect.x + 3.0 * u,
                        y: cy,
                        w: w - 6.0 * u - 64.0,
                        label: "Adds",
                        value: &add.detail,
                        value_color: theme.color(mode, "foreground"),
                    },
                    theme,
                    mode,
                    scene,
                );
                draw_risk_tag(
                    box_rect.x + w - 3.0 * u,
                    cy + 4.0,
                    add.risk,
                    theme,
                    mode,
                    measurer,
                    scene,
                );
                cy += 24.0 + u;
            }
            for rem in &prev.removes {
                draw_field_row(
                    FieldRow {
                        x: box_rect.x + 3.0 * u,
                        y: cy,
                        w: w - 6.0 * u,
                        label: "Removes",
                        value: rem,
                        value_color: theme.color(mode, "muted-foreground"),
                    },
                    theme,
                    mode,
                    scene,
                );
                cy += 24.0 + u;
            }
        }
        y += box_h + 3.0 * u;
    }

    let fp_str = format_fingerprint_16(&t.req.content_hash);
    draw_field_row(
        FieldRow {
            x,
            y,
            w: (w - 72.0).max(120.0),
            label: "Fingerprint",
            value: &fp_str,
            value_color: theme.color(mode, "foreground"),
        },
        theme,
        mode,
        scene,
    );
    let copy_label = if copied { "Copied" } else { "Copy" };
    let copy_w = 56.0;
    let copy_rect = Rect::new(x + w - copy_w, y, copy_w, 24.0);
    if focus == DialogFocusTarget::CopyHash {
        scene.stroke_rect(
            copy_rect,
            theme.color(mode, "ring"),
            1.5,
            geom.radius_sm(),
            false,
        );
    }
    scene.text(
        copy_rect.x + 8.0,
        copy_rect.y + 4.0,
        copy_label,
        theme.color(mode, if copied { "status-success" } else { "primary" }),
        xs.size,
        xs.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(copy_w - 8.0),
    );
    scene.push_hit(HitRegion {
        id: "dialog:copy_hash".to_owned(),
        rect: copy_rect,
        cursor: CursorKind::Pointer,
        action: "dialog:copy_hash".to_owned(),
        payload: String::new(),
    });
    y += 24.0 + 3.0 * u;

    scene.text(
        x,
        y,
        "Permissions",
        theme.color(mode, "foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(w),
    );
    y += sm.line_height + u;

    let mut sorted_perms = t.req.permissions.clone();
    sorted_perms.sort_by_key(|p| p.risk);
    let show_count = if t.show_all_permissions {
        sorted_perms.len()
    } else {
        sorted_perms.len().min(8)
    };
    for perm in sorted_perms.iter().take(show_count) {
        let (icon, icon_col) = match perm.risk {
            PermissionRisk::High => ("[!]", theme.color(mode, "status-error")),
            PermissionRisk::Elevated => ("[!]", theme.color(mode, "status-warning")),
            PermissionRisk::Plain => ("[.]", theme.color(mode, "muted-foreground")),
        };
        scene.text(
            x,
            y + 5.0,
            icon,
            icon_col,
            xs.size,
            xs.line_height,
            true,
            FontWeight::Medium,
            false,
            Some(20.0),
        );
        scene.text(
            x + 20.0,
            y + 5.0,
            perm.verb.clone(),
            theme.color(mode, "muted-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(72.0),
        );
        scene.text(
            x + 92.0,
            y + 5.0,
            truncate_middle(&perm.detail, 46),
            theme.color(mode, "foreground"),
            sm.size,
            sm.line_height,
            true,
            FontWeight::Regular,
            false,
            Some((w - 160.0).max(80.0)),
        );
        draw_risk_tag(x + w, y + 5.0, perm.risk, theme, mode, measurer, scene);
        y += 28.0;
    }

    if sorted_perms.len() > 8 {
        let hidden = sorted_perms.len() - 8;
        let toggle_lbl = if t.show_all_permissions {
            "Show fewer".to_owned()
        } else {
            format!("Show {hidden} more")
        };
        let toggle_rect = Rect::new(x, y, 120.0, 22.0);
        if focus == DialogFocusTarget::ShowMorePermissions {
            scene.stroke_rect(
                toggle_rect,
                theme.color(mode, "ring"),
                1.0,
                geom.radius_sm(),
                false,
            );
        }
        scene.text(
            toggle_rect.x + 2.0,
            toggle_rect.y + 2.0,
            toggle_lbl,
            theme.color(mode, "primary"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(116.0),
        );
        scene.push_hit(HitRegion {
            id: "dialog:toggle_perms".to_owned(),
            rect: toggle_rect,
            cursor: CursorKind::Pointer,
            action: "dialog:toggle_perms".to_owned(),
            payload: String::new(),
        });
        y += 24.0;
    }

    y += u;
    for line in measurer.wrap_lines(&t.req.sandbox_summary, w, sm.size, false) {
        scene.text(
            x,
            y,
            line,
            theme.color(mode, "muted-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(w),
        );
        y += sm.line_height;
    }
    y += 2.0 * u;
    scene.text(
        x,
        y,
        "Trust applies to this workspace and this exact content.",
        theme.color(mode, "muted-foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(w),
    );
    scene.text(
        x,
        y + sm.line_height,
        "Any change to the plugin files asks again.",
        theme.color(mode, "muted-foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(w),
    );
}

#[allow(clippy::too_many_arguments)]
fn render_elevation_body(
    el: &ElevationModalState,
    x: f32,
    mut y: f32,
    w: f32,
    focus: DialogFocusTarget,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry().clone();
    let u = geom.space_unit;
    let base = type_metrics(geom.text_base, TypeStep::Base);
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);

    match &el.variant {
        ElevationVariant::ProtectedRead { target_path } => {
            let body = format!(
                "{} would be able to read {target_path} and send it anywhere its output goes, including the model.",
                el.tool_name
            );
            let lines = measurer.wrap_lines(&body, (w - 6.0 * u).max(80.0), sm.size, false);
            let box_h = 4.0 * u + sm.line_height + (lines.len().max(1) as f32) * sm.line_height;
            let box_rect = Rect::new(x, y, w, box_h);
            scene.fill_rect(box_rect, theme.color(mode, "muted"), geom.radius_sm());
            scene.fill_rect(
                Rect::new(box_rect.x, box_rect.y, 2.0, box_rect.h),
                theme.color(mode, "destructive"),
                0.0,
            );
            let mut cy = box_rect.y + 2.0 * u;
            scene.text(
                box_rect.x + 3.0 * u,
                cy,
                "High risk. This path holds credentials.",
                theme.color(mode, "status-error"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Semibold,
                false,
                Some((w - 6.0 * u).max(40.0)),
            );
            cy += sm.line_height;
            for line in lines {
                scene.text(
                    box_rect.x + 3.0 * u,
                    cy,
                    line,
                    theme.color(mode, "foreground"),
                    sm.size,
                    sm.line_height,
                    false,
                    FontWeight::Regular,
                    false,
                    Some((w - 6.0 * u).max(40.0)),
                );
                cy += sm.line_height;
            }
            y += box_h + 3.0 * u;
        }
        ElevationVariant::WriteOutsideRoots | ElevationVariant::Network => {
            scene.text(
                x,
                y,
                format!(
                    "{} wants one extra permission for this exact call.",
                    el.tool_name
                ),
                theme.color(mode, "foreground"),
                base.size,
                base.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(w),
            );
            y += base.line_height + 3.0 * u;
        }
    }

    let cmd_trunc = truncate_middle(&el.command_or_arg, 54);
    draw_field_row(
        FieldRow {
            x,
            y,
            w,
            label: "Command",
            value: &cmd_trunc,
            value_color: theme.color(mode, "foreground"),
        },
        theme,
        mode,
        scene,
    );
    y += 24.0 + u;

    if let Some(ws) = &el.policy.workspace_root {
        let dir_trunc = truncate_middle(&abbreviate_home(ws, Some(&el.policy)), 54);
        draw_field_row(
            FieldRow {
                x,
                y,
                w,
                label: "Directory",
                value: &dir_trunc,
                value_color: theme.color(mode, "foreground"),
            },
            theme,
            mode,
            scene,
        );
        y += 24.0 + u;
    }

    for denial in &el.denials {
        let op = denial
            .access
            .as_deref()
            .unwrap_or(denial.denied_op.as_str());
        let target = denial
            .target_hint
            .as_deref()
            .map(|t| abbreviate_home(t, Some(&el.policy)))
            .unwrap_or_else(|| "unknown".to_owned());
        let refused_val = format!("{op:<6} {}", truncate_middle(&target, 46));
        draw_field_row(
            FieldRow {
                x,
                y,
                w,
                label: "Refused",
                value: &refused_val,
                value_color: theme.color(mode, "foreground"),
            },
            theme,
            mode,
            scene,
        );
        y += 24.0 + u;
    }

    let adds_col = match el.variant {
        ElevationVariant::ProtectedRead { .. } => theme.color(mode, "status-error"),
        ElevationVariant::WriteOutsideRoots | ElevationVariant::Network => {
            theme.color(mode, "status-denial")
        }
    };
    for add in &el.grant.adds {
        if add.kind == "network" {
            draw_field_row(
                FieldRow {
                    x,
                    y,
                    w,
                    label: "Adds",
                    value: "network on",
                    value_color: adds_col,
                },
                theme,
                mode,
                scene,
            );
            y += 24.0 + u;
            draw_field_row(
                FieldRow {
                    x,
                    y,
                    w,
                    label: "",
                    value: "Reaches any host",
                    value_color: theme.color(mode, "muted-foreground"),
                },
                theme,
                mode,
                scene,
            );
            y += 24.0 + u;
        } else {
            let path = add
                .path
                .as_deref()
                .map(|p| abbreviate_home(p, Some(&el.policy)))
                .unwrap_or_default();
            let adds_val = format!("{:<6} {}", add.kind, truncate_middle(&path, 46));
            draw_field_row(
                FieldRow {
                    x,
                    y,
                    w,
                    label: "Adds",
                    value: &adds_val,
                    value_color: adds_col,
                },
                theme,
                mode,
                scene,
            );
            y += 24.0 + u;
        }
    }

    let keeps_str = format_keeps_summary(&el.policy);
    draw_field_row(
        FieldRow {
            x,
            y,
            w,
            label: "Keeps",
            value: &keeps_str,
            value_color: theme.color(mode, "muted-foreground"),
        },
        theme,
        mode,
        scene,
    );
    y += 24.0 + u;

    let grant_fp = format_fingerprint_16(&el.grant.fingerprint);
    draw_field_row(
        FieldRow {
            x,
            y,
            w,
            label: "Fingerprint",
            value: &grant_fp,
            value_color: theme.color(mode, "foreground"),
        },
        theme,
        mode,
        scene,
    );
    y += 24.0 + 2.0 * u;

    if let ElevationVariant::ProtectedRead { target_path } = &el.variant {
        let cb_rect = Rect::new(x, y + 3.0, 16.0, 16.0);
        let outline_col = match mode {
            ThemeMode::Light => theme.color(mode, "input"),
            ThemeMode::Dark => theme.color(mode, "foreground").with_alpha(0.60),
        };
        if el.checkbox_checked {
            scene.fill_rect(cb_rect, theme.color(mode, "primary"), 3.0);
            scene.text(
                cb_rect.x + 3.0,
                cb_rect.y,
                "v",
                theme.color(mode, "primary-foreground"),
                xs.size,
                16.0,
                true,
                FontWeight::Semibold,
                false,
                None,
            );
        } else {
            scene.stroke_rect(cb_rect, outline_col, 1.0, 3.0, false);
        }
        if focus == DialogFocusTarget::ProtectedCheckbox {
            scene.stroke_rect(
                Rect::new(cb_rect.x - 2.0, cb_rect.y - 2.0, 20.0, 20.0),
                theme.color(mode, "ring"),
                1.5,
                4.0,
                false,
            );
        }
        scene.text(
            x + 24.0,
            y + 2.0,
            format!("I understand this call can read {target_path}"),
            theme.color(mode, "foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some((w - 24.0).max(60.0)),
        );
        scene.push_hit(HitRegion {
            id: "dialog:toggle_checkbox".to_owned(),
            rect: Rect::new(x, y, w, 24.0),
            cursor: CursorKind::Pointer,
            action: "dialog:toggle_checkbox".to_owned(),
            payload: String::new(),
        });
        y += 24.0 + 2.0 * u;
    }

    scene.text(
        x,
        y,
        "Applies to this call with these exact arguments only.",
        theme.color(mode, "muted-foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(w),
    );
    scene.text(
        x,
        y + sm.line_height,
        "Any change to the arguments needs a new approval.",
        theme.color(mode, "muted-foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(w),
    );
}

#[allow(clippy::too_many_arguments)]
fn render_dialog_footer(
    active: &ActiveSecurityDialog,
    rect: Rect,
    now_ms: u64,
    reduced_motion: bool,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    base: &vf_gpui::text::TypeMetrics,
    xs: &vf_gpui::text::TypeMetrics,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let is_applying = active.is_applying();
    let armed = active.is_armed(now_ms);
    let gate_met = active.approve_gate_met(now_ms);

    let (safe_label, approve_base_label, is_destructive) = match &active.payload {
        QueuedSecurityDialog::Trust(t) => match &t.apply_state {
            TrustApplyState::Idle => ("Keep read-only preview", "Trust this hash", false),
            TrustApplyState::Applying { .. } => ("Keep read-only preview", "Trusting", false),
            TrustApplyState::Error { .. } => ("Close", "Retry", false),
        },
        QueuedSecurityDialog::Elevation(el) => match el.variant {
            ElevationVariant::ProtectedRead { .. } => ("Keep denied", "Allow read once", true),
            ElevationVariant::WriteOutsideRoots | ElevationVariant::Network => {
                ("Keep denied", "Allow once", false)
            }
        },
    };

    let approve_label = if !armed && reduced_motion && !is_applying {
        let rem_ms = active
            .opened_at_ms
            .saturating_add(active.arm_delay_ms)
            .saturating_sub(now_ms);
        let secs = (rem_ms as f32 / 1000.0).max(0.1);
        format!("Ready in {secs:.1} s")
    } else {
        approve_base_label.to_owned()
    };

    let hint_text = "Mod+Enter";
    let show_hint_in_btn = armed && !is_applying;
    let approve_text_w = measurer.measure_width(&approve_label, base.size, false);
    let hint_w = if show_hint_in_btn {
        measurer.measure_width(hint_text, xs.size, false) + 2.0 * u
    } else {
        0.0
    };
    let spinner_w = if is_applying { 18.0 } else { 0.0 };
    let approve_w = (approve_text_w + hint_w + spinner_w + 6.0 * u).max(120.0);
    let safe_w = (measurer.measure_width(safe_label, base.size, false) + 5.0 * u).max(104.0);

    let approve_rect = Rect::new(rect.x + rect.w - approve_w, rect.y, approve_w, 32.0);
    let safe_rect = Rect::new(approve_rect.x - 2.0 * u - safe_w, rect.y, safe_w, 32.0);

    let safe_bg = if is_applying {
        theme.color(mode, "secondary").with_alpha(0.5)
    } else {
        theme.color(mode, "secondary")
    };
    let safe_fg = if is_applying {
        theme.color(mode, "secondary-foreground").with_alpha(0.5)
    } else {
        theme.color(mode, "secondary-foreground")
    };
    scene.fill_rect(safe_rect, safe_bg, geom.radius_sm());
    if active.focus == DialogFocusTarget::SafeButton && !is_applying {
        scene.stroke_rect(
            Rect::new(
                safe_rect.x - 2.0,
                safe_rect.y - 2.0,
                safe_rect.w + 4.0,
                safe_rect.h + 4.0,
            ),
            theme.color(mode, "ring"),
            2.0,
            geom.radius_sm() + 1.0,
            false,
        );
    }
    scene.text(
        safe_rect.x + 2.5 * u,
        safe_rect.y + 6.0,
        safe_label,
        safe_fg,
        base.size,
        base.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(safe_w - 4.0 * u),
    );
    if !is_applying {
        scene.push_hit(HitRegion {
            id: "dialog:safe".to_owned(),
            rect: safe_rect,
            cursor: CursorKind::Pointer,
            action: "dialog:safe".to_owned(),
            payload: String::new(),
        });
    }

    let (base_fill, base_fg) = if is_destructive {
        (
            theme.color(mode, "destructive"),
            theme.color(mode, "destructive-foreground"),
        )
    } else {
        (
            theme.color(mode, "primary"),
            theme.color(mode, "primary-foreground"),
        )
    };

    let (btn_fill, btn_fg) = if gate_met {
        (base_fill, base_fg)
    } else {
        (base_fill.with_alpha(0.45), base_fg.with_alpha(0.65))
    };
    scene.fill_rect(approve_rect, btn_fill, geom.radius_sm());

    if !armed && !reduced_motion && !is_applying && active.arm_delay_ms > 0 {
        let elapsed = now_ms.saturating_sub(active.opened_at_ms);
        let progress = (elapsed as f32 / active.arm_delay_ms as f32).clamp(0.0, 1.0);
        scene.fill_rect(
            Rect::new(
                approve_rect.x,
                approve_rect.y,
                approve_rect.w * progress,
                approve_rect.h,
            ),
            theme.color(mode, "primary").with_alpha(0.24),
            geom.radius_sm(),
        );
    }

    if active.focus == DialogFocusTarget::ApproveButton && !is_applying {
        scene.stroke_rect(
            Rect::new(
                approve_rect.x - 2.0,
                approve_rect.y - 2.0,
                approve_rect.w + 4.0,
                approve_rect.h + 4.0,
            ),
            theme.color(mode, "ring"),
            2.0,
            geom.radius_sm() + 1.0,
            false,
        );
    }

    let mut label_x = approve_rect.x + 2.5 * u;
    if is_applying {
        let phase = ((now_ms / 16) % 360) as f32;
        scene.spinner(label_x + 6.0, approve_rect.y + 16.0, 6.0, btn_fg, phase);
        label_x += 16.0;
    }
    scene.text(
        label_x,
        approve_rect.y + 6.0,
        approve_label,
        btn_fg,
        base.size,
        base.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(approve_text_w + 4.0),
    );
    if show_hint_in_btn {
        scene.text(
            approve_rect.x + approve_rect.w
                - 2.5 * u
                - measurer.measure_width(hint_text, xs.size, false),
            approve_rect.y + 8.0,
            hint_text,
            btn_fg.with_alpha(0.70),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            None,
        );
    }

    if gate_met {
        scene.push_hit(HitRegion {
            id: "dialog:approve".to_owned(),
            rect: approve_rect,
            cursor: CursorKind::Pointer,
            action: "dialog:approve".to_owned(),
            payload: String::new(),
        });
    }

    if active.key_hint_until_ms.is_some_and(|until| now_ms < until) {
        let msg = "Press Mod+Enter to confirm";
        let mw = measurer.measure_width(msg, xs.size, false);
        scene.text(
            (approve_rect.x + approve_rect.w - mw).max(rect.x),
            approve_rect.y + approve_rect.h + u,
            msg,
            theme.color(mode, "muted-foreground"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(approve_rect.w + 48.0),
        );
    }
}

fn draw_field_row(
    row: FieldRow<'_>,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    scene: &mut SceneBuilder,
) {
    let sm = type_metrics(theme.geometry().text_base, TypeStep::Sm);
    if !row.label.is_empty() {
        scene.text(
            row.x,
            row.y + 3.0,
            row.label,
            theme.color(mode, "muted-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(92.0),
        );
    }
    scene.text(
        row.x + 96.0,
        row.y + 3.0,
        row.value,
        row.value_color,
        sm.size,
        sm.line_height,
        true,
        FontWeight::Regular,
        false,
        Some((row.w - 96.0).max(40.0)),
    );
}

fn draw_risk_tag(
    right_x: f32,
    y: f32,
    risk: PermissionRisk,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    let word = match risk {
        PermissionRisk::High => "high",
        PermissionRisk::Elevated => "elevated",
        PermissionRisk::Plain => return,
    };
    let color = match risk {
        PermissionRisk::High => theme.color(mode, "status-error"),
        PermissionRisk::Elevated => theme.color(mode, "status-warning"),
        PermissionRisk::Plain => return,
    };
    let xs = type_metrics(theme.geometry().text_base, TypeStep::Xs);
    let ww = measurer.measure_width(word, xs.size, false);
    scene.text(
        right_x - ww,
        y,
        word,
        color,
        xs.size,
        xs.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(ww + 4.0),
    );
}

fn ordered_capabilities(caps: &[String]) -> Vec<String> {
    let order = ["L0", "L1", "L2a", "L2b", "L3", "L4"];
    let mut out = Vec::new();
    for &lvl in &order {
        if caps.iter().any(|c| c == lvl) {
            out.push(lvl.to_owned());
        }
    }
    for cap in caps {
        if !order.contains(&cap.as_str()) && !out.contains(cap) {
            out.push(cap.clone());
        }
    }
    out
}

fn format_keeps_summary(policy: &SandboxPolicy) -> String {
    let mode_str = match policy.mode {
        SandboxMode::ReadOnly => "Read only",
        SandboxMode::WorkspaceWrite => "Workspace write",
        SandboxMode::DangerFullAccess => "Full access",
    };
    let net_str = if policy.allow_network {
        "Network on"
    } else {
        "Network off"
    };
    let n = policy.denied_read_paths.len();
    if n > 0 {
        format!("{mode_str}. {net_str}. {n} protected paths hidden.")
    } else {
        format!("{mode_str}. {net_str}.")
    }
}
