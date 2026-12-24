use crate::tokens::Palette2026;
use crate::ui::button::{ButtonHit, ButtonKind, ButtonLeading, ButtonSize, ButtonSpec, ButtonTrailing, focus_ring};
use crate::ui::{BadgeStyle, badge, badge_width};
use crate::ui::dialog::{ConfirmFooter, DialogTier};
use std::collections::VecDeque;

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HOST_SAFE_BOTTOM, SceneBuilder};
use vf_gpui::text::{TextMeasurer, TypeStep, truncate_middle, type_metrics};
use vf_gpui::theme::{Color, ThemeMode, ThemeTokenStore};
use vf_harness_proto::ext::{SandboxMode, SandboxPolicy};

use crate::tokens::TypeRole;

use crate::state::{
    ClientIntent, PermissionRisk, PluginTier, SandboxDenialItem, SandboxGrant, TrustRequest,
    abbreviate_home, format_fingerprint_16,
};

const ARM_DELAY_DEFAULT_MS: u64 = 500;
const ARM_DELAY_PROTECTED_READ_MS: u64 = 1500;
const KEY_HINT_DURATION_MS: u64 = 2000;
const COPIED_DURATION_MS: u64 = 1500;
const FIELD_ROW_H: f32 = 24.0;
const FIELD_LABEL_W: f32 = 92.0;
const PERMISSION_ROW_H: f32 = 28.0;
const BODY_FADE_H: f32 = 16.0;

/// Top of an item of `item_h` centered in a row of `row_h` that starts at `row_y`.
fn center_in_row(row_y: f32, row_h: f32, item_h: f32) -> f32 {
    row_y + (row_h - item_h) * 0.5
}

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
        self.remove_items(|item| matches!(item, QueuedSecurityDialog::Trust(t) if t.req.plugin_id == plugin_id), now_ms)
    }

    /// Removes active and queued elevation dialogs whose denial no longer waits.
    pub fn prune_stale_elevation(&mut self, waits: impl Fn(i64) -> bool, now_ms: u64) -> Option<i64> {
        self.remove_items(|item| matches!(item, QueuedSecurityDialog::Elevation(el) if !waits(el.call_node_id)), now_ms)
    }

    /// Returns the node that takes the focus back when the last dialog closes.
    fn remove_items(&mut self, stale: impl Fn(&QueuedSecurityDialog) -> bool, now_ms: u64) -> Option<i64> {
        self.pending.retain(|item| !stale(item));
        if self.active.as_ref().is_some_and(|active| stale(&active.payload)) {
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
pub(crate) fn render_security_dialog(
    queue: &mut SecurityDialogQueue,
    viewport_w: f32,
    viewport_h: f32,
    now_ms: u64,
    reduced_motion: bool,
    coarse: bool,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    keys: crate::ui::Keycaps,
    scene: &mut SceneBuilder,
    plates: &mut crate::ui::surface::Plates,
) {
    let total_count = queue.total_count();
    let Some(active) = queue.active.as_mut() else {
        return;
    };

    let geom = theme.geometry().clone();
    let u = geom.space_unit;
    let safe_top = HOST_SAFE_BOTTOM;
    let m = DialogTier::Review.metrics(u);
    let pad = m.pad_x;

    let scrim = Rect::new(0.0, 0.0, viewport_w, viewport_h);
    scene.push_hit(HitRegion {
        id: "dialog:scrim".to_owned(),
        rect: scrim,
        cursor: CursorKind::Default,
        action: "dialog:scrim".to_owned(),
        payload: String::new(),
    });

    let dlg_w = 560.0_f32.min((viewport_w - 32.0).max(260.0));
    let max_dlg_h = (viewport_h - safe_top - 96.0).max(200.0);
    let inner_w = (dlg_w - 2.0 * pad).max(120.0);

    let title_tm = TypeRole::Title.metrics();
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);

    let title_h = title_tm.line_height + m.title_gap;
    let error_lines: Vec<String> = match &active.payload {
        QueuedSecurityDialog::Trust(t) => match &t.apply_state {
            TrustApplyState::Error { stage, message } => {
                let text = format!("Reload failed at {stage}: {message}");
                let lines =
                    measurer.wrap_lines(&text, inner_w, sm.size, false, FontWeight::Medium);
                if lines.is_empty() { vec![text] } else { lines }
            }
            _ => Vec::new(),
        },
        _ => Vec::new(),
    };
    let footer_error_h = if error_lines.is_empty() {
        0.0
    } else {
        error_lines.len() as f32 * sm.line_height + 2.0 * u
    };
    let hint_extra_h = if shows_key_hint(active, now_ms, reduced_motion, keys, measurer, inner_w, u) {
        xs.line_height + u
    } else {
        0.0
    };
    let footer_rows_h = footer_rows_height(active, now_ms, reduced_motion, coarse, keys, measurer, inner_w, u);
    let footer_h = m.footer_gap + footer_rows_h + footer_error_h + hint_extra_h;
    let content_h = measure_dialog_body_height(&active.payload, inner_w, u, theme, measurer);

    let ideal_h = m.pad_top + m.pad_bottom + title_h + content_h + footer_h;
    let dlg_h = ideal_h.min(max_dlg_h);
    let body_viewport_h = (dlg_h - m.pad_top - m.pad_bottom - title_h - footer_h).max(40.0);
    active.max_scroll_y = (content_h - body_viewport_h).max(0.0);
    active.scroll_y = active.scroll_y.clamp(0.0, active.max_scroll_y);

    let dlg_x = ((viewport_w - dlg_w) * 0.5).max(8.0);
    let dlg_y = safe_top
        + ((viewport_h - safe_top - dlg_h) * 0.5)
            .max(48.0)
            .min((viewport_h - safe_top - dlg_h).max(0.0));
    let dlg_rect = Rect::new(dlg_x, dlg_y, dlg_w, dlg_h);

    let pal = Palette2026::for_mode(mode);
    crate::ui::surface::dialog_shell(scene, &pal, dlg_rect, plates);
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
        dlg_rect.y + m.pad_top,
        title_text,
        theme.color(mode, "ink"),
        title_tm.size,
        title_tm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some((inner_w - if total_count > 1 { 64.0 } else { 0.0 }).max(80.0)),
    );
    if total_count > 1 {
        let q_label = format!("1 of {total_count}");
        let qw = measurer.measure_width(&q_label, xs.size, false, FontWeight::Medium);
        scene.text(
            dlg_rect.x + dlg_rect.w - pad - qw,
            center_in_row(dlg_rect.y + m.pad_top, title_tm.line_height, xs.line_height),
            q_label,
            theme.color(mode, "ink-3"),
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
        dlg_rect.y + m.pad_top + title_h,
        inner_w,
        body_viewport_h,
    );
    scene.push_hit(HitRegion {
        id: "dialog:scroll".to_owned(),
        rect: body_rect,
        cursor: CursorKind::Default,
        action: "dialog:noop".to_owned(),
        payload: String::new(),
    });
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
    let remaining = (active.max_scroll_y - active.scroll_y).max(0.0);
    let fade_h = BODY_FADE_H.min(remaining).min(body_rect.h * 0.5);
    if fade_h > 0.5 {
        let fade = Rect::new(body_rect.x, body_rect.y + body_rect.h - fade_h, body_rect.w, fade_h);
        scene.gradient_fill(fade, pal.float.faded(0.0), pal.float);
    }
    scene.pop_clip();

    if active.max_scroll_y > 0.0 {
        let bar_track_h = body_rect.h;
        let thumb_h = ((body_rect.h / content_h) * bar_track_h).clamp(24.0, bar_track_h);
        let ratio = active.scroll_y / active.max_scroll_y;
        let thumb_y = body_rect.y + ratio * (bar_track_h - thumb_h);
        scene.fill_rect(
            Rect::new(dlg_rect.x + dlg_rect.w - 8.0, thumb_y, 4.0, thumb_h),
            theme.color(mode, "sep"),
            crate::tokens::capsule_radius(4.0),
        );
    }

    // The reload error is the first footer row, so the buttons sit below it.
    let footer_top = dlg_rect.y + dlg_rect.h - m.pad_bottom - footer_h + m.footer_gap + footer_error_h;
    let mut err_y = footer_top - footer_error_h;
    for line in &error_lines {
        scene.text(
            dlg_rect.x + pad,
            err_y,
            line.clone(),
            theme.color(mode, "err"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(inner_w),
        );
        err_y += sm.line_height;
    }

    render_dialog_footer(
        active,
        Rect::new(dlg_rect.x + pad, footer_top, inner_w, footer_rows_h),
        now_ms,
        reduced_motion,
        coarse,
        theme,
        mode,
        measurer,
        &xs,
        keys,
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
                .wrap_lines(&t.req.plugin_id, inner_w, base.size, true, FontWeight::Medium)
                .len()
                .max(1) as f32;
            let mut h = id_lines * base.line_height + sm.line_height + u + 20.0 + 3.0 * u;
            if let Some(prev) = &t.req.previous_trust {
                let rows = if prev.adds.is_empty() && prev.removes.is_empty() {
                    3.0
                } else {
                    2.0 + (prev.adds.len() + prev.removes.len()) as f32
                };
                h += 4.0 * u + sm.line_height + rows * (FIELD_ROW_H + u) + 3.0 * u;
            }
            h += FIELD_ROW_H + 3.0 * u;
            h += sm.line_height + u;
            let visible_perms = if t.show_all_permissions {
                t.req.permissions.len()
            } else {
                t.req.permissions.len().min(8)
            };
            h += (visible_perms as f32) * PERMISSION_ROW_H;
            if t.req.permissions.len() > 8 {
                h += FIELD_ROW_H;
            }
            let sb_lines = measurer
                .wrap_lines(&t.req.sandbox_summary, inner_w, sm.size, false, FontWeight::Regular)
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
                    .wrap_lines(&body, (inner_w - 6.0 * u).max(80.0), sm.size, false, FontWeight::Regular)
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
            h += (rows as f32) * (FIELD_ROW_H + u) + 2.0 * u;
            if matches!(el.variant, ElevationVariant::ProtectedRead { .. }) {
                h += FIELD_ROW_H + 2.0 * u;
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

    for line in measurer.wrap_lines(&t.req.plugin_id, w, base.size, true, FontWeight::Medium) {
        scene.text(
            x,
            y,
            line,
            theme.color(mode, "ink"),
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
        theme.color(mode, "ink-3"),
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
        PluginTier::B => ("JS worker", theme.color(mode, "ink")),
        PluginTier::C1 => ("Project command", theme.color(mode, "warn")),
        PluginTier::A => ("Declarative", theme.color(mode, "ink")),
        PluginTier::C2 => ("Global service", theme.color(mode, "ink")),
    };
    let tier_border = match t.req.tier {
        PluginTier::C1 => theme.color(mode, "warn"),
        _ => theme.color(mode, "sep"),
    };
    let tier_style = BadgeStyle::new(tier_col, xs).outline(tier_border).weight(FontWeight::Medium);
    let tier_w = badge_width(measurer, tier_label, tier_style);
    badge(scene, measurer, Rect::new(bx, y, tier_w, 20.0), tier_label, tier_style);
    bx += tier_w + 2.0 * u;

    let cap_style = BadgeStyle::new(theme.color(mode, "ink"), xs)
        .fill(Palette2026::for_mode(mode).well)
        .weight(FontWeight::Medium);
    for cap in &t.req.capabilities {
        let cw = badge_width(measurer, cap, cap_style);
        if bx + cw > x + w {
            bx = x;
            y += 24.0;
        }
        badge(scene, measurer, Rect::new(bx, y, cw, 20.0), cap, cap_style);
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
        scene.fill_rect(box_rect, Palette2026::for_mode(mode).well, geom.radius_block);
        scene.fill_rect(
            Rect::new(box_rect.x, box_rect.y, 2.0, box_rect.h),
            theme.color(mode, "warn"),
            0.0,
        );
        let mut cy = box_rect.y + 2.0 * u;
        scene.text(
            box_rect.x + 3.0 * u,
            cy,
            "Changed since you trusted it",
            theme.color(mode, "warn"),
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
                value_color: theme.color(mode, "ink"),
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
                value_color: theme.color(mode, "ink"),
            },
            theme,
            mode,
            scene,
        );
        cy += 24.0 + u;
        if prev.adds.is_empty() && prev.removes.is_empty() {
            scene.text(
                box_rect.x + 3.0 * u,
                center_in_row(cy, FIELD_ROW_H, sm.line_height),
                "Same permissions. Only the content changed.",
                theme.color(mode, "ink-3"),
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
                        value_color: theme.color(mode, "ink"),
                    },
                    theme,
                    mode,
                    scene,
                );
                draw_risk_tag(
                    box_rect.x + w - 3.0 * u,
                    cy,
                    FIELD_ROW_H,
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
                        value_color: theme.color(mode, "ink-3"),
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

    let copy_label = if copied { "Copied" } else { "Copy" };
    let copy_spec = ButtonSpec::new(
        ButtonKind::Ghost.style().compact().focused(focus == DialogFocusTarget::CopyHash),
        copy_label,
    );
    let copy_w = copy_spec.width(measurer);
    let fp_str = format_fingerprint_16(&t.req.content_hash);
    draw_field_row(
        FieldRow {
            x,
            y,
            w: (w - copy_w - 4.0 * u).max(120.0),
            label: "Fingerprint",
            value: &fp_str,
            value_color: theme.color(mode, "ink"),
        },
        theme,
        mode,
        scene,
    );
    let copy_rect = Rect::new(x + w - copy_w, y, copy_w, FIELD_ROW_H);
    copy_spec.render(
        scene,
        &Palette2026::for_mode(mode),
        measurer,
        copy_rect,
        Some(ButtonHit { target: Some(copy_rect), ..ButtonHit::new("dialog:copy_hash", "") }),
    );
    y += FIELD_ROW_H + 3.0 * u;

    scene.text(
        x,
        y,
        "Permissions",
        theme.color(mode, "ink"),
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
    let icon_mono = TypeRole::mono_meta().mono;
    let icon_w = measurer
        .measure_width("[!]", xs.size, icon_mono, FontWeight::Medium)
        .ceil()
        .max(20.0);
    for perm in sorted_perms.iter().take(show_count) {
        let (icon, icon_col) = match perm.risk {
            PermissionRisk::High => ("[!]", theme.color(mode, "err")),
            PermissionRisk::Elevated => ("[!]", theme.color(mode, "warn")),
            PermissionRisk::Plain => ("[.]", theme.color(mode, "ink-3")),
        };
        let text_y = center_in_row(y, PERMISSION_ROW_H, sm.line_height);
        scene.text(
            x,
            center_in_row(y, PERMISSION_ROW_H, xs.line_height),
            icon,
            icon_col,
            xs.size,
            xs.line_height,
            icon_mono,
            FontWeight::Medium,
            false,
            Some(icon_w),
        );
        scene.text(
            x + icon_w,
            text_y,
            perm.verb.clone(),
            theme.color(mode, "ink-3"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(72.0),
        );
        scene.text(
            x + 92.0,
            text_y,
            truncate_middle(&perm.detail, 46),
            theme.color(mode, "ink"),
            sm.size,
            sm.line_height,
            true,
            FontWeight::Regular,
            false,
            Some((w - 160.0).max(80.0)),
        );
        draw_risk_tag(x + w, y, PERMISSION_ROW_H, perm.risk, theme, mode, measurer, scene);
        y += PERMISSION_ROW_H;
    }

    if sorted_perms.len() > 8 {
        let hidden = sorted_perms.len() - 8;
        let toggle_lbl = if t.show_all_permissions {
            "Show fewer".to_owned()
        } else {
            format!("Show {hidden} more")
        };
        let toggle_spec = ButtonSpec::new(
            ButtonKind::Ghost.style().compact().focused(focus == DialogFocusTarget::ShowMorePermissions),
            &toggle_lbl,
        );
        let toggle_w = toggle_spec.width(measurer).min(w);
        let toggle_rect = Rect::new(x, y, toggle_w, ButtonSize::Compact.height());
        toggle_spec.render(
            scene,
            &Palette2026::for_mode(mode),
            measurer,
            toggle_rect,
            Some(ButtonHit::new("dialog:toggle_perms", "")),
        );
        y += FIELD_ROW_H;
    }

    y += u;
    for line in measurer.wrap_lines(&t.req.sandbox_summary, w, sm.size, false, FontWeight::Regular) {
        scene.text(
            x,
            y,
            line,
            theme.color(mode, "ink-3"),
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
        theme.color(mode, "ink-3"),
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
        theme.color(mode, "ink-3"),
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

    match &el.variant {
        ElevationVariant::ProtectedRead { target_path } => {
            let body = format!(
                "{} would be able to read {target_path} and send it anywhere its output goes, including the model.",
                el.tool_name
            );
            let lines = measurer.wrap_lines(&body, (w - 6.0 * u).max(80.0), sm.size, false, FontWeight::Regular);
            let box_h = 4.0 * u + sm.line_height + (lines.len().max(1) as f32) * sm.line_height;
            let box_rect = Rect::new(x, y, w, box_h);
            scene.fill_rect(box_rect, Palette2026::for_mode(mode).well, geom.radius_block);
            scene.fill_rect(
                Rect::new(box_rect.x, box_rect.y, 2.0, box_rect.h),
                theme.color(mode, "err"),
                0.0,
            );
            let mut cy = box_rect.y + 2.0 * u;
            scene.text(
                box_rect.x + 3.0 * u,
                cy,
                "High risk. This path holds credentials.",
                theme.color(mode, "err"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some((w - 6.0 * u).max(40.0)),
            );
            cy += sm.line_height;
            for line in lines {
                scene.text(
                    box_rect.x + 3.0 * u,
                    cy,
                    line,
                    theme.color(mode, "ink"),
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
                theme.color(mode, "ink"),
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
            value_color: theme.color(mode, "ink"),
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
                value_color: theme.color(mode, "ink"),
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
                value_color: theme.color(mode, "ink"),
            },
            theme,
            mode,
            scene,
        );
        y += 24.0 + u;
    }

    let adds_col = match el.variant {
        ElevationVariant::ProtectedRead { .. } => theme.color(mode, "err"),
        ElevationVariant::WriteOutsideRoots | ElevationVariant::Network => {
            theme.color(mode, "deny")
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
                    value_color: theme.color(mode, "ink-3"),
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
            value_color: theme.color(mode, "ink-3"),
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
            value_color: theme.color(mode, "ink"),
        },
        theme,
        mode,
        scene,
    );
    y += 24.0 + 2.0 * u;

    if let ElevationVariant::ProtectedRead { target_path } = &el.variant {
        let cb_rect = Rect::new(x, center_in_row(y, FIELD_ROW_H, 16.0), 16.0, 16.0);
        crate::ui::toggle::checkbox(scene, theme, mode, cb_rect, el.checkbox_checked, false);
        if focus == DialogFocusTarget::ProtectedCheckbox {
            focus_ring(scene, theme, mode, cb_rect);
        }
        scene.text(
            x + 24.0,
            center_in_row(y, FIELD_ROW_H, sm.line_height),
            format!("I understand this call can read {target_path}"),
            theme.color(mode, "ink"),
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
        theme.color(mode, "ink-3"),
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
        theme.color(mode, "ink-3"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(w),
    );
}

/// Labels of a security dialog's footer buttons.
struct FooterLabels {
    safe: &'static str,
    approve: String,
    destructive: bool,
}

fn footer_labels(active: &ActiveSecurityDialog, now_ms: u64, reduced_motion: bool) -> FooterLabels {
    let is_applying = active.is_applying();
    let armed = active.is_armed(now_ms);
    let (safe, approve_base, destructive) = match &active.payload {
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
    let approve = if !armed && reduced_motion && !is_applying {
        let rem_ms = active
            .opened_at_ms
            .saturating_add(active.arm_delay_ms)
            .saturating_sub(now_ms);
        let secs = (rem_ms as f32 / 1000.0).max(0.1);
        format!("Ready in {secs:.1} s")
    } else {
        approve_base.to_owned()
    };
    FooterLabels { safe, approve, destructive }
}

fn footer_width(spec: &ButtonSpec<'_>, measurer: &dyn TextMeasurer, min: f32) -> f32 {
    spec.width(measurer).max(min)
}

/// Whether a footer row keeps the primary button's keycap: only when both buttons fit on one
/// line with it, the same rule the plan card uses.
pub(crate) fn footer_keeps_keycap(avail: f32, gap: f32, secondary_w: f32, primary_with_keycap_w: f32) -> bool {
    secondary_w + gap + primary_with_keycap_w <= avail
}

/// The footer buttons of a security dialog and whether the primary shows its keycap.
#[allow(clippy::too_many_arguments)]
fn footer_specs<'a>(active: &ActiveSecurityDialog, labels: &'a FooterLabels, hint: &'a str, keys: crate::ui::Keycaps,
    now_ms: u64, reduced_motion: bool, measurer: &dyn TextMeasurer, avail: f32, u: f32,
) -> (ButtonSpec<'a>, ButtonSpec<'a>, bool) {
    let is_applying = active.is_applying();
    let armed = active.is_armed(now_ms);
    let kind = if labels.destructive { ButtonKind::Reversed } else { ButtonKind::Primary };
    let approve_style = kind.style()
        .disabled(!active.approve_gate_met(now_ms))
        .focused(active.focus == DialogFocusTarget::ApproveButton);
    let mut approve = ButtonSpec::new(approve_style, &labels.approve);
    if is_applying {
        let phase = ((now_ms / 16) % 360) as f32;
        approve = approve.leading(ButtonLeading::Spinner { phase_deg: phase, radius: 6.0 });
    }
    if !armed && !reduced_motion && !is_applying && active.arm_delay_ms > 0 {
        let elapsed = now_ms.saturating_sub(active.opened_at_ms);
        approve = approve.arm_progress(elapsed as f32 / active.arm_delay_ms as f32);
    }
    let safe_style = ButtonKind::Secondary.style()
        .disabled(is_applying)
        .focused(active.focus == DialogFocusTarget::SafeButton);
    let safe = ButtonSpec::new(safe_style, labels.safe);
    let with_keycap = approve.trailing(ButtonTrailing::Keycap(hint));
    let keycap = !keys.hide_shortcuts && armed && !is_applying && footer_keeps_keycap(avail, DialogTier::Review.metrics(u).button_gap,
        footer_width(&safe, measurer, 104.0), footer_width(&with_keycap, measurer, 120.0));
    (safe, if keycap { with_keycap } else { approve }, keycap)
}

/// Whether the footer shows the `Press ... to confirm` line under the primary button. It
/// only teaches the chord to a fine pointer whose primary button left out its keycap.
fn shows_key_hint(active: &ActiveSecurityDialog, now_ms: u64, reduced_motion: bool, keys: crate::ui::Keycaps,
    measurer: &dyn TextMeasurer, avail: f32, u: f32) -> bool {
    if keys.hide_shortcuts || !active.key_hint_until_ms.is_some_and(|until| now_ms < until) {
        return false;
    }
    let labels = footer_labels(active, now_ms, reduced_motion);
    let hint = keys.chord("Mod+Enter");
    let (_, _, keycap) = footer_specs(active, &labels, &hint, keys, now_ms, reduced_motion, measurer, avail, u);
    !keycap
}

const REVIEW_FOOTER_BUTTON_H: f32 = 32.0;

fn review_footer(safe_w: f32, approve_w: f32, avail: f32, coarse: bool, u: f32) -> ConfirmFooter {
    let m = DialogTier::Review.metrics(u);
    let wraps = safe_w + m.button_gap + approve_w > avail;
    let safe_w = if wraps { safe_w.min(avail) } else { safe_w };
    ConfirmFooter::with_metrics(vec![safe_w, approve_w], avail, coarse, REVIEW_FOOTER_BUTTON_H, m)
}

/// Height of a security dialog's footer row or rows.
#[allow(clippy::too_many_arguments)]
fn footer_rows_height(active: &ActiveSecurityDialog, now_ms: u64, reduced_motion: bool, coarse: bool,
    keys: crate::ui::Keycaps, measurer: &dyn TextMeasurer, avail: f32, u: f32) -> f32 {
    let labels = footer_labels(active, now_ms, reduced_motion);
    let hint = keys.chord("Mod+Enter");
    let (safe, approve, _) = footer_specs(active, &labels, &hint, keys, now_ms, reduced_motion, measurer, avail, u);
    review_footer(
        footer_width(&safe, measurer, 104.0),
        footer_width(&approve, measurer, 120.0),
        avail,
        coarse,
        u,
    )
    .rows_height()
}

#[allow(clippy::too_many_arguments)]
fn render_dialog_footer(
    active: &ActiveSecurityDialog,
    rect: Rect,
    now_ms: u64,
    reduced_motion: bool,
    coarse: bool,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    xs: &vf_gpui::text::TypeMetrics,
    keys: crate::ui::Keycaps,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let is_applying = active.is_applying();
    let gate_met = active.approve_gate_met(now_ms);

    let labels = footer_labels(active, now_ms, reduced_motion);
    let hint_text = keys.chord("Mod+Enter");
    let hint_text = hint_text.as_str();
    let (safe, approve, _) = footer_specs(active, &labels, hint_text, keys, now_ms, reduced_motion, measurer, rect.w, u);
    let (safe_w, approve_w) = (footer_width(&safe, measurer, 104.0), footer_width(&approve, measurer, 120.0));
    let footer = review_footer(safe_w, approve_w, rect.w, coarse, u);
    let faces = footer.faces(rect.x + rect.w, rect.y + rect.h - REVIEW_FOOTER_BUTTON_H);
    let (safe_rect, approve_rect) = (faces[0], faces[1]);
    let (safe_target, approve_target) = (footer.target(safe_rect), footer.target(approve_rect));

    let pal = Palette2026::for_mode(mode);
    safe.render(scene, &pal, measurer, safe_rect,
        (!is_applying).then(|| ButtonHit {
            target: Some(safe_target),
            ..ButtonHit::new("dialog:safe", "")
        }));
    let approve_rect = approve.render(scene, &pal, measurer, approve_rect,
        gate_met.then(|| ButtonHit {
            target: Some(approve_target),
            ..ButtonHit::new("dialog:approve", "")
        }));

    if shows_key_hint(active, now_ms, reduced_motion, keys, measurer, rect.w, u) {
        let msg = format!("Press {hint_text} to confirm");
        let msg = msg.as_str();
        let mw = measurer.measure_width(msg, xs.size, false, FontWeight::Regular);
        scene.text(
            (approve_rect.x + approve_rect.w - mw).max(rect.x),
            approve_rect.y + approve_rect.h + u,
            msg,
            theme.color(mode, "ink-2"),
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
    let value_offset = FIELD_LABEL_W + theme.geometry().space_unit;
    let text_y = center_in_row(row.y, FIELD_ROW_H, sm.line_height);
    if !row.label.is_empty() {
        scene.text(
            row.x,
            text_y,
            row.label,
            theme.color(mode, "ink-3"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(FIELD_LABEL_W),
        );
    }
    scene.text(
        row.x + value_offset,
        text_y,
        row.value,
        row.value_color,
        sm.size,
        sm.line_height,
        true,
        FontWeight::Regular,
        false,
        Some((row.w - value_offset).max(40.0)),
    );
}

fn draw_risk_tag(
    right_x: f32,
    row_y: f32,
    row_h: f32,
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
        PermissionRisk::High => theme.color(mode, "err"),
        PermissionRisk::Elevated => theme.color(mode, "warn"),
        PermissionRisk::Plain => return,
    };
    let xs = type_metrics(theme.geometry().text_base, TypeStep::Xs);
    let ww = measurer.measure_width(word, xs.size, false, FontWeight::Medium);
    scene.text(
        right_x - ww,
        center_in_row(row_y, row_h, xs.line_height),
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

pub(crate) fn render_plugin_confirmation(
    scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer, keys: crate::ui::Keycaps, coarse: bool,
    confirmation: &crate::app::plugin_pages::Confirmation, plates: &mut crate::ui::surface::Plates,
) {
    use crate::ui::{self, dialog::{CONFIRM_LINE_GAP, ConfirmFooter, ConfirmLayout, ConfirmWidth, draw_lines, wrapped}};
    // The card keeps this margin to the top and bottom of the viewport.
    const MARGIN: f32 = 16.0;
    let viewport = Rect::new(0.0, 0.0, scene.viewport_width(), scene.viewport_height());
    let width = ConfirmWidth::Compact.px(viewport.w);
    let column = ConfirmLayout::column(width);
    let (ui_tm, meta_tm) = (TypeRole::Ui.metrics(), TypeRole::Meta.metrics());
    let body = wrapped(measure, &format!("{} will do this right away.", confirmation.call.plugin_title),
        TypeRole::Ui, column);

    let cancel = ButtonSpec::new(ButtonKind::Secondary.style().focused(!confirmation.confirm_focused), "Cancel");
    let chord = keys.chord("Mod+Enter");
    let confirm = ButtonSpec::new(ButtonKind::Reversed.style().focused(confirmation.confirm_focused),
        &confirmation.call.label);
    let keyed = confirm.trailing(ButtonTrailing::Keycap(&chord));
    let cancel_w = cancel.width(measure);
    let confirm = if !keys.hide_shortcuts && ConfirmFooter::fits(&[cancel_w, keyed.width(measure)], column) {
        keyed
    } else {
        confirm
    };
    let footer = ConfirmFooter::new(vec![cancel_w, confirm.width(measure).min(column)], column, coarse);

    // The reason wraps in full while the card fits the viewport. Past that its last line ends in
    // an ellipsis, so the buttons stay on screen.
    let lead_h = body.len() as f32 * ui_tm.line_height + CONFIRM_LINE_GAP;
    let frame_h = ConfirmLayout::new(viewport, width, lead_h, &footer).card.h;
    let max_lines = ((viewport.h - 2.0 * MARGIN - frame_h) / meta_tm.line_height).floor().max(2.0) as usize;
    let mut reason = wrapped(measure, &confirmation.reason, TypeRole::Meta, column);
    if reason.len() > max_lines {
        let rest = reason.split_off(max_lines - 1).join(" ");
        reason.push(crate::tokens::truncate_end(measure, &rest, meta_tm.size, false, FontWeight::Regular, column));
    }
    let body_h = lead_h + reason.len() as f32 * meta_tm.line_height;
    let layout = ConfirmLayout::new(viewport, width, body_h, &footer);

    let layer = scene.layer();
    scene.set_layer(vf_gpui::scene::LayerId::Overlay);
    ui::surface::scrim(scene, plates, ui::surface::Scrim::Workbench(pal), 1.0);
    ui::block_hits(scene, viewport, "view:cancel");
    ui::surface::dialog_shell(scene, pal, layout.card, plates);
    ui::block_hits(scene, layout.card, "view:confirm_body");
    layout.title(scene, &confirmation.call.title, pal.fg1);
    let y = draw_lines(scene, layout.x, layout.body_y, layout.w, &body, pal.fg1, TypeRole::Ui);
    draw_lines(scene, layout.x, y + CONFIRM_LINE_GAP, layout.w, &reason, pal.fg3, TypeRole::Meta);
    ui::dialog::render_footer(scene, pal, measure, &layout, &footer, vec![
        (cancel, ButtonHit::new("view:cancel", "")),
        (confirm, ButtonHit::new("view:confirm", "")),
    ]);
    scene.set_layer(layer);
}

#[cfg(all(test, feature = "visual-fixture"))]
mod geometry_tests {
    use crate::tokens::RectExt;
    use crate::app::VfWebApp;
    use vf_gpui::scene::DrawCommand;
    use vf_gpui::theme::ThemeMode;

    fn frame(scene: &str, dpr: f32) -> vf_gpui::scene::SceneFrame {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.set_reduced_motion(true);
        app.set_now_ms(10_000);
        app.load_demo_state(scene);
        let _ = app.render_frame(1440.0, 900.0, dpr);
        app.render_frame(1440.0, 900.0, dpr).scene
    }

    const FOOTER_ACTIONS: [&str; 10] = [
        "dialog:safe", "dialog:approve", "worktree:apply_confirm", "worktree:apply_cancel",
        "diff:revert_confirm_apply", "diff:revert_confirm_cancel", "rollback:cancel", "rollback:apply",
        "rollback:check_again", "view:confirm",
    ];


    #[test]
    fn narrow_dialog_footers_stay_inside_the_dialog_and_drop_keycaps_first() {
        // Each of these dialogs is the viewport minus 16px on both sides at 390px.
        let container_x = 16.0;
        for scene in ["dialog-keycap", "revert-irreversible-dialog", "apply-preflight", "apply-conflict",
            "rollback-button-focused", "rollback-conflict-drawer", "host-menu-rollback", "hover-four-classes"] {
            for touch in [false, true] {
                let frame = modal_frame(scene, 390.0, 844.0, touch);
                let buttons: Vec<_> = frame.hit_regions.iter()
                    .filter(|hit| FOOTER_ACTIONS.contains(&hit.action.as_str()))
                    .map(|hit| hit.rect)
                    .collect();
                assert!(!buttons.is_empty(), "{scene}: no footer buttons");
                let left = buttons.iter().map(|r| r.x).fold(f32::MAX, f32::min);
                // A focused button draws its ring 4px outside the face.
                assert!(left - 4.0 >= container_x + 12.0, "{scene} touch={touch}: footer starts at {left}");
                let keycaps = frame.all_commands().filter(|cmd| matches!(cmd,
                    DrawCommand::Text { x, y, text, .. } if text.contains('↵')
                        && buttons.iter().any(|r| r.contains(*x, *y + 1.0)))).count();
                if touch {
                    assert_eq!(keycaps, 0, "{scene}: a coarse pointer shows no keycap");
                }
            }
        }
    }

    fn modal_frame(scene: &str, vw: f32, vh: f32, touch: bool) -> vf_gpui::scene::SceneFrame {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.set_reduced_motion(true);
        app.set_now_ms(10_000);
        app.set_input_modality(crate::state::InputModality { coarse_pointer: touch, can_hover: !touch });
        app.load_demo_state(scene);
        let _ = app.render_frame(vw, vh, 2.0);
        app.render_frame(vw, vh, 2.0).scene
    }

    fn hit_rect(frame: &vf_gpui::scene::SceneFrame, action: &str) -> vf_gpui::layout::Rect {
        frame.hit_regions.iter().find(|hit| hit.action == action).map(|hit| hit.rect)
            .unwrap_or_else(|| panic!("no {action} button"))
    }

    fn has_keycap(frame: &vf_gpui::scene::SceneFrame, button: vf_gpui::layout::Rect) -> bool {
        frame.all_commands().any(|cmd| matches!(cmd,
            DrawCommand::Text { x, y, text, .. } if text.contains('↵') && button.contains(*x, *y + 1.0)))
    }

    #[test]
    fn trust_dialog_teaches_the_chord_only_when_its_primary_has_no_keycap() {
        // The fixture keeps the hint armed. A fine pointer with room shows the keycap and no hint
        // line. Without room it shows the hint line instead. A coarse pointer shows neither.
        for (vw, vh) in [(1440.0_f32, 900.0), (390.0, 844.0)] {
            for touch in [false, true] {
                let frame = modal_frame("dialog-keycap", vw, vh, touch);
                let keycap = has_keycap(&frame, hit_rect(&frame, "dialog:approve"));
                let hint = frame.all_commands().any(|cmd| matches!(cmd,
                    DrawCommand::Text { text, .. } if text.starts_with("Press ") && text.ends_with(" to confirm")));
                assert_eq!(hint, !touch && !keycap, "{vw} touch={touch}: keycap={keycap} hint={hint}");
                if touch {
                    assert!(!keycap, "{vw}: a coarse pointer shows no keycap");
                } else if vw >= 1440.0 {
                    assert!(keycap, "{vw}: a wide dialog keeps the keycap");
                }
            }
        }
    }

    #[test]
    fn retire_confirmation_keeps_its_buttons_inside_the_card() {
        // The card is centered on the viewport, at most 560px wide and 16px in from each side.
        for (vw, vh) in [(1440.0_f32, 900.0), (390.0, 844.0)] {
            let card_w = if vw >= 1440.0 { 560.0 } else { 358.0 };
            let card_x = (vw - card_w) * 0.5;
            for touch in [false, true] {
                let frame = modal_frame("team-retire-confirm", vw, vh, touch);
                let buttons: Vec<_> = ["team:retire_apply", "team:retire_discard", "team:confirm_cancel"]
                    .into_iter().map(|action| hit_rect(&frame, action)).collect();
                for button in &buttons {
                    assert!(button.x >= card_x + 12.0 && button.x + button.w <= card_x + card_w - 12.0,
                        "{vw} touch={touch}: {button:?} leaves the card from {card_x} to {}", card_x + card_w);
                }
                for (i, a) in buttons.iter().enumerate() {
                    for b in &buttons[i + 1..] {
                        let apart = a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y;
                        assert!(apart, "{vw} touch={touch}: {a:?} overlaps {b:?}");
                    }
                }
                let keycap = has_keycap(&frame, buttons[0]);
                if touch {
                    assert!(!keycap, "{vw}: a coarse pointer shows no keycap");
                } else if vw >= 1440.0 {
                    assert!(keycap, "{vw}: a wide card keeps the keycap");
                }
            }
        }
    }

    /// The confirm dialog card: the last wide fill drawn under the buttons.
    fn confirm_card(frame: &crate::app::RenderedAppFrame, faces: &[vf_gpui::layout::Rect]) -> vf_gpui::layout::Rect {
        frame.scene.all_commands().filter_map(|cmd| match cmd {
            DrawCommand::FillRect { rect, .. } => Some(*rect),
            _ => None,
        })
            .filter(|card| card.w >= 200.0 && faces.iter().all(|f| card.contains(f.x + 1.0, f.y + 1.0)
                && card.contains(f.right() - 1.0, f.bottom() - 1.0)))
            .last()
            .expect("dialog card")
    }

    /// Text commands drawn over the card, after its fill, as `(x, y, text, size, mono)`.
    fn card_texts(frame: &crate::app::RenderedAppFrame, card: vf_gpui::layout::Rect)
        -> Vec<(f32, f32, String, f32, bool)> {
        frame.scene.all_commands()
            .skip_while(|cmd| !matches!(cmd, DrawCommand::FillRect { rect, .. } if *rect == card))
            .filter_map(|cmd| match cmd {
                DrawCommand::Text { x, y, text, size, mono, .. } if card.contains(*x + 1.0, *y + 1.0) =>
                    Some((*x, *y, text.clone(), *size, *mono)),
                _ => None,
            }).collect()
    }

    fn confirm_render(scene: &str, vw: f32, vh: f32, touch: bool) -> (VfWebApp, crate::app::RenderedAppFrame) {
        confirm_render_with(scene, vw, vh, crate::state::InputModality { coarse_pointer: touch, can_hover: !touch })
    }

    fn confirm_render_with(scene: &str, vw: f32, vh: f32, modality: crate::state::InputModality)
        -> (VfWebApp, crate::app::RenderedAppFrame) {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.set_reduced_motion(true);
        app.set_now_ms(10_000);
        app.set_input_modality(modality);
        app.load_demo_state(scene);
        let _ = app.render_frame(vw, vh, 2.0);
        let frame = app.render_frame(vw, vh, 2.0);
        (app, frame)
    }

    const CONFIRM_DIALOGS: [(&str, &[&str]); 8] = [
        ("apply-preflight", &["worktree:apply_cancel", "worktree:apply_confirm"]),
        ("archive-dirty-worktree", &["worktree:archive_discard", "worktree:archive_cancel"]),
        ("archive-running-session", &["worktree:archive_discard", "worktree:archive_cancel"]),
        ("revert-irreversible-dialog", &["diff:revert_confirm_cancel", "diff:revert_confirm_apply"]),
        ("team-retire-confirm", &["team:confirm_cancel", "team:retire_discard", "team:retire_apply"]),
        ("team-archive-confirm", &["team:confirm_cancel", "team:archive_confirm"]),
        ("plugin-view-home-confirm", &["view:cancel", "view:confirm"]),
        ("plugin-view-home-confirm-long", &["view:cancel", "view:confirm"]),
    ];

    #[test]
    fn confirm_dialogs_draw_the_compact_or_wide_card() {
        let cases: [(&str, &[&str], f32); 9] = [
            ("plugin-view-home-confirm", &["view:cancel", "view:confirm"], 420.0),
            ("plugin-view-home-confirm-long", &["view:cancel", "view:confirm"], 420.0),
            ("revert-irreversible-dialog", &["diff:revert_confirm_cancel", "diff:revert_confirm_apply"], 420.0),
            ("archive-running-session", &["worktree:archive_cancel", "worktree:archive_discard"], 420.0),
            ("team-archive-confirm", &["team:confirm_cancel", "team:archive_confirm"], 420.0),
            ("archive-dirty-worktree", &["worktree:archive_cancel", "worktree:archive_discard"], 560.0),
            ("apply-preflight", &["worktree:apply_cancel", "worktree:apply_confirm"], 560.0),
            ("apply-conflict", &["worktree:apply_cancel"], 560.0),
            ("team-retire-confirm", &["team:confirm_cancel", "team:retire_discard", "team:retire_apply"], 560.0),
        ];
        for (scene, actions, wide) in cases {
            for (vw, vh, expected) in [(1440.0_f32, 900.0, wide), (800.0, 900.0, wide), (390.0, 844.0, 358.0)] {
                let (_, frame) = confirm_render(scene, vw, vh, false);
                let faces: Vec<_> = actions.iter().map(|action| {
                    frame.scene.hit_regions.iter().rev().find(|hit| hit.action == *action)
                        .map(|hit| hit.rect).unwrap_or_else(|| panic!("{scene}: no {action}"))
                }).collect();
                let card = confirm_card(&frame, &faces);
                assert_eq!(card.w, expected, "{scene} @{vw}: card width");
                assert_eq!(card.x, (vw - expected) * 0.5, "{scene} @{vw}: card is centered");
            }
        }
    }

    /// Whether `fill` is the face `face` after its edges snap to device pixels.
    fn snapped(fill: vf_gpui::layout::Rect, face: vf_gpui::layout::Rect) -> bool {
        (fill.x - face.x).abs() <= 0.5 && (fill.right() - face.right()).abs() <= 0.5
            && (fill.y - face.y).abs() <= 0.5 && (fill.bottom() - face.bottom()).abs() <= 0.5
    }

    #[test]
    fn team_archive_confirms_with_the_reversed_fill_and_regular_cancel() {
        use crate::tokens::Palette2026;
        use vf_gpui::scene::FontWeight;
        for mode in [ThemeMode::Light, ThemeMode::Dark] {
            let pal = Palette2026::for_mode(mode);
            for (files, label) in [(3_u64, "Discard and archive"), (0, "Archive")] {
                let mut app = VfWebApp::new(mode, false);
                app.set_reduced_motion(true);
                app.set_now_ms(10_000);
                app.load_demo_state("team-archive-confirm");
                app.archive_team.as_mut().expect("archive confirmation").files = files;
                let _ = app.render_frame(1440.0, 900.0, 2.0);
                let frame = app.render_frame(1440.0, 900.0, 2.0).scene;
                let at = format!("{mode:?} files={files}");
                let last_hit = |action: &str| frame.hit_regions.iter().rev().find(|hit| hit.action == action)
                    .map(|hit| hit.rect).unwrap_or_else(|| panic!("{at}: no {action}"));
                let face = last_hit("team:archive_confirm");
                let fills: Vec<String> = frame.all_commands().filter_map(|cmd| match cmd {
                    DrawCommand::FillRect { rect, color, .. } if snapped(*rect, face) => Some(color.clone()),
                    _ => None,
                }).collect();
                assert_eq!(fills, [pal.fg1.to_css()], "{at}: action fill");
                let text = |rect: vf_gpui::layout::Rect, label: &str| frame.all_commands().find_map(|cmd| match cmd {
                    DrawCommand::Text { x, y, text, color, weight, .. } if text == label && rect.contains(*x + 1.0, *y + 1.0) =>
                        Some((color.clone(), *weight)),
                    _ => None,
                }).unwrap_or_else(|| panic!("{at}: no {label} in {rect:?}"));
                assert_eq!(text(face, label), (pal.bg1.to_css(), FontWeight::Medium as u16), "{at}: action label");
                let cancel = text(last_hit("team:confirm_cancel"), "Cancel");
                assert_eq!(cancel.1, FontWeight::Regular as u16, "{at}: cancel label");
            }
        }
    }

    #[test]
    fn team_retire_keeps_the_primary_apply_and_regular_secondary_labels() {
        use vf_gpui::scene::FontWeight;
        let frame = modal_frame("team-retire-confirm", 1440.0, 900.0, false);
        let hit_rect = |frame: &vf_gpui::scene::SceneFrame, action: &str| frame.hit_regions.iter().rev()
            .find(|hit| hit.action == action).map(|hit| hit.rect).unwrap_or_else(|| panic!("no {action}"));
        for (action, label, weight) in [
            ("team:confirm_cancel", "Cancel", FontWeight::Regular),
            ("team:retire_discard", "Discard and retire", FontWeight::Regular),
            ("team:retire_apply", "Apply and retire", FontWeight::Medium),
        ] {
            let face = hit_rect(&frame, action);
            let found = frame.all_commands().find_map(|cmd| match cmd {
                DrawCommand::Text { x, y, text, weight, .. } if text == label && face.contains(*x + 1.0, *y + 1.0) => Some(*weight),
                _ => None,
            });
            assert_eq!(found, Some(weight as u16), "{action}: {label}");
        }
        let pal = crate::tokens::Palette2026::for_mode(ThemeMode::Light);
        let apply = hit_rect(&frame, "team:retire_apply");
        assert!(frame.all_commands().any(|cmd| matches!(cmd,
            DrawCommand::FillRect { rect, color, .. } if snapped(*rect, apply) && *color == pal.accent_bg.to_css())),
            "apply and retire keeps the primary fill");
    }

    #[test]
    fn confirm_dialogs_share_one_frame_and_right_aligned_footer() {
        use crate::ui::dialog::DialogTier;
        let m = DialogTier::Confirm.metrics(4.0);
        let title_h = crate::tokens::TypeRole::Title.metrics().line_height;
        for (scene, actions) in CONFIRM_DIALOGS {
            for (vw, vh) in [(1440.0_f32, 900.0), (390.0, 844.0)] {
                let (_, fine) = confirm_render(scene, vw, vh, false);
                let faces: Vec<_> = actions.iter().map(|action| {
                    fine.scene.hit_regions.iter().rev().find(|hit| hit.action == *action)
                        .map(|hit| hit.rect).unwrap_or_else(|| panic!("{scene}: no {action}"))
                }).collect();
                let card = confirm_card(&fine, &faces);
                let mut texts: Vec<(f32, f32)> = card_texts(&fine, card).into_iter()
                    .filter(|t| !faces.iter().any(|f| f.contains(t.0 + 1.0, t.1 + 1.0)))
                    .map(|t| (t.0, t.1)).collect();
                texts.sort_by(|a, b| a.1.total_cmp(&b.1));
                let at = format!("{scene} @{vw}");
                assert_eq!(texts[0], (card.x + m.pad_x, card.y + m.pad_top), "{at}: title");
                assert_eq!(texts[1].1, card.y + m.pad_top + title_h + m.title_gap, "{at}: title to body");
                let right = faces.iter().map(|f| f.right()).fold(f32::MIN, f32::max);
                assert!((right - (card.right() - m.pad_x)).abs() < 0.01, "{at}: buttons end at {right}");
                let hint = fine.scene.all_commands().any(|cmd| matches!(cmd,
                    DrawCommand::Text { text, .. } if text.starts_with("Press ")));
                let bottom = faces.iter().map(|f| f.bottom()).fold(f32::MIN, f32::max);
                if !hint {
                    assert!((card.bottom() - bottom - m.pad_bottom).abs() < 0.01, "{at}: bottom inset");
                }
                for (i, a) in faces.iter().enumerate() {
                    assert_eq!(a.h, crate::ui::ButtonSize::Regular.height(), "{at}: button height");
                    for b in &faces[i + 1..] {
                        let apart = a.right() <= b.x || b.right() <= a.x || a.bottom() <= b.y || b.bottom() <= a.y;
                        assert!(apart, "{at}: {a:?} overlaps {b:?}");
                        if a.y == b.y && (b.x - a.right()).abs() < 40.0 {
                            assert!((b.x - a.right() - m.button_gap).abs() < 0.01, "{at}: button gap {}", b.x - a.right());
                        }
                        if a.y != b.y {
                            assert!(((a.y - b.y).abs() - a.h - m.row_gap).abs() < 0.01, "{at}: row gap");
                        }
                    }
                }

                // A coarse pointer gets touch sized targets with the button gap between them in a
                // row and the row gap between rows. It follows the pointer, not hover.
                for can_hover in [false, true] {
                    let modality = crate::state::InputModality { coarse_pointer: true, can_hover };
                    let (_, coarse) = confirm_render_with(scene, vw, vh, modality);
                    let targets: Vec<_> = actions.iter().map(|action| {
                        coarse.scene.hit_regions.iter().rev().find(|hit| hit.action == *action).map(|hit| hit.rect).unwrap()
                    }).collect();
                    let card = confirm_card(&coarse, &targets);
                    let at = format!("{at} coarse hover={can_hover}");
                    for (i, t) in targets.iter().enumerate() {
                        assert!(t.h >= crate::tokens::TOUCH_TARGET, "{at}: {t:?} is short");
                        assert!(t.x >= card.x && t.right() <= card.right() && t.y >= card.y && t.bottom() <= card.bottom(),
                            "{at}: {t:?} leaves {card:?}");
                        for u in &targets[i + 1..] {
                            let same_row = (t.center_y() - u.center_y()).abs() < 0.01;
                            if same_row {
                                let apart = (u.x - t.right()).max(t.x - u.right());
                                assert!(apart >= m.button_gap - 0.01, "{at}: {t:?} and {u:?} are {apart} apart");
                            } else {
                                let apart = (u.y - t.bottom()).max(t.y - u.bottom());
                                assert!(apart >= m.row_gap - 0.01, "{at}: rows {t:?} and {u:?} are {apart} apart");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn plugin_confirmation_wraps_the_host_reason_and_grows() {
        use crate::ui::dialog::DialogTier;
        let column_right = |card: vf_gpui::layout::Rect| card.right() - DialogTier::Confirm.metrics(4.0).pad_x;
        for (vw, vh) in [(1440.0_f32, 900.0), (390.0, 844.0)] {
            let (_, short) = confirm_render("plugin-view-home-confirm", vw, vh, false);
            let (app, long) = confirm_render("plugin-view-home-confirm-long", vw, vh, false);
            let faces = |f: &crate::app::RenderedAppFrame| vec![hit_rect(&f.scene, "view:confirm")];
            let (short_card, card) = (confirm_card(&short, &faces(&short)), confirm_card(&long, &faces(&long)));
            let measure = crate::browser_measure::LiveMeasurer::new(&app.measurer);
            let confirm = hit_rect(&long.scene, "view:confirm");
            let mut lines: Vec<(f32, String)> = card_texts(&long, card).into_iter()
                .filter(|t| t.3 == crate::tokens::TypeRole::Meta.metrics().size && !confirm.contains(t.0 + 1.0, t.1 + 1.0))
                .map(|(x, y, text, size, mono)| {
                    use vf_gpui::text::TextMeasurer;
                    assert!(x + measure.measure_width(&text, size, mono, vf_gpui::scene::FontWeight::Regular) <= column_right(card) + 0.5,
                        "@{vw}: {text:?} runs past the column");
                    (y, text)
                }).collect();
            lines.sort_by(|a, b| a.0.total_cmp(&b.0));
            assert!(lines.len() >= 2, "@{vw}: the long reason wraps");
            let joined = lines.iter().map(|(_, t)| t.trim()).collect::<Vec<_>>().join(" ");
            assert!(joined.ends_with("until someone locks it again by hand."), "@{vw}: reason cut: {joined}");
            let line_h = crate::tokens::TypeRole::Meta.metrics().line_height;
            assert!((card.h - short_card.h - (lines.len() - 1) as f32 * line_h).abs() < 0.01, "@{vw}: the card grows per line");
        }
    }

    #[test]
    fn plugin_confirmation_caps_a_reason_taller_than_the_viewport() {
        let (vw, vh) = (390.0_f32, 480.0);
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.set_reduced_motion(true);
        app.set_now_ms(10_000);
        app.load_demo_state("plugin-view-home-confirm");
        let confirmation = app.plugin_views.confirmation.as_mut().expect("confirmation");
        confirmation.reason = "The lock asks again for every remote change. ".repeat(40);
        let _ = app.render_frame(vw, vh, 2.0);
        let frame = app.render_frame(vw, vh, 2.0);
        let confirm = hit_rect(&frame.scene, "view:confirm");
        let card = confirm_card(&frame, &[confirm]);
        assert!(card.y >= 16.0 && card.bottom() <= vh - 16.0, "{card:?} leaves the viewport");
        let cancel = frame.scene.hit_regions.iter().rev().find(|hit| hit.action == "view:cancel").unwrap().rect;
        assert!(confirm.bottom() <= card.bottom() && cancel.y >= card.y, "the buttons stay on the card");
        let last = card_texts(&frame, card).into_iter()
            .filter(|t| t.3 == crate::tokens::TypeRole::Meta.metrics().size && !confirm.contains(t.0 + 1.0, t.1 + 1.0))
            .max_by(|a, b| a.1.total_cmp(&b.1)).expect("reason lines");
        assert!(last.2.ends_with('…'), "the last reason line ends in an ellipsis: {:?}", last.2);
    }

    #[test]
    fn question_option_numbers_center_in_their_boxes() {
        for dpr in [1.0, 2.0] {
            let frame = frame("team-question", dpr);
            for label in ["1", "2"] {
                let boxed: Vec<_> = crate::ui::centering_tests::labels(&frame, label).into_iter()
                    .filter_map(|p| crate::ui::centering_tests::face_of(&frame, p).filter(|f| f.h <= 16.0).map(|f| (p, f)))
                    .collect();
                assert!(!boxed.is_empty(), "team-question @{dpr}x: no boxed {label}");
                for (p, f) in boxed {
                    let dx = (p.left + p.right) * 0.5 - (f.x + f.w * 0.5);
                    let dy = p.cy - f.center_y();
                    assert!(dx.abs() <= 0.5 && dy.abs() <= 0.5, "team-question @{dpr}x: {label} off by {dx:+.2},{dy:+.2}");
                }
            }
        }
    }

    fn text_y(frame: &vf_gpui::scene::SceneFrame, needle: &str) -> f32 {
        frame.all_commands().find_map(|cmd| match cmd {
            DrawCommand::Text { y, text, .. } if text == needle => Some(*y),
            _ => None,
        }).unwrap_or_else(|| panic!("no text {needle}"))
    }

    fn region(frame: &vf_gpui::scene::SceneFrame, id: &str) -> vf_gpui::layout::Rect {
        frame.hit_regions.iter().find(|hit| hit.id == id).map(|hit| hit.rect)
            .unwrap_or_else(|| panic!("no region {id}"))
    }

    #[test]
    fn trust_reload_error_is_the_first_footer_row() {
        let plain = frame("dialog-keycap", 1.0);
        let failed = frame("dialog-trust-error", 1.0);
        let gap_under_body = |f: &vf_gpui::scene::SceneFrame, top: f32| top - region(f, "dialog:scroll").bottom();
        let plain_approve = hit_rect(&plain, "dialog:approve");
        let approve = hit_rect(&failed, "dialog:approve");
        let error_y = text_y(&failed, "Reload failed at restart: the worker exited with code 1");
        assert_eq!(gap_under_body(&plain, plain_approve.y), 24.0, "body to buttons");
        assert_eq!(gap_under_body(&failed, error_y), 24.0, "body to error");
        assert_eq!(approve.y - (error_y + 16.0), 8.0, "error to buttons");
        assert_eq!(region(&failed, "dialog:surface").bottom() - approve.bottom(),
            region(&plain, "dialog:surface").bottom() - plain_approve.bottom(), "bottom under the buttons");
    }

    #[test]
    fn security_dialog_rows_center_their_text() {
        use crate::state::{PermissionRisk, PreviousTrustInfo};
        use vf_harness_proto::session::PluginPermissionDiff;
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.set_reduced_motion(true);
        app.set_now_ms(10_000);
        app.load_demo_state("dialog-keycap");
        let mut req = crate::demo::trust_request();
        req.plugin_id = "lint-bot-next".to_owned();
        req.previous_trust = Some(PreviousTrustInfo {
            content_hash: "0".repeat(64),
            trusted_at: "2026-01-01T00:00:00Z".to_owned(),
            adds: vec![PluginPermissionDiff { detail: "net example.com".to_owned(), risk: PermissionRisk::High }],
            removes: Vec::new(),
        });
        app.dialogs = super::SecurityDialogQueue::new();
        app.dialogs.enqueue_trust(req, 0, None);
        app.dialogs.enqueue_trust(crate::demo::trust_request(), 0, None);
        let _ = app.render_frame(1440.0, 900.0, 1.0);
        let frame = app.render_frame(1440.0, 900.0, 1.0).scene;
        // A 24 high field row and its risk tag, both 16 high text.
        assert_eq!(text_y(&frame, "Adds"), text_y(&frame, "net example.com"));
        assert_eq!(text_y(&frame, "Adds"), text_y(&frame, "high"), "risk tag shares the field row");
        // A 28 high permission row: icon, verb, detail and risk tag on one line.
        let run_y = text_y(&frame, "Run");
        for part in ["[!]", "cargo clippy", "elevated"] {
            assert_eq!(text_y(&frame, part), run_y, "{part}");
        }
        assert_eq!((text_y(&frame, "Read") - run_y).abs(), 28.0, "rows are 28 apart");
        // The queue count centers on the 24 high title line.
        let title = text_y(&frame, "Plugin changed. Trust the new version?");
        assert_eq!(text_y(&frame, "1 of 2"), title + 4.0);
    }

    #[test]
    fn dialog_keycaps_are_even_and_sit_inside_their_buttons() {
        for (scene, label) in [("apply-preflight", "Apply"), ("revert-irreversible-dialog", "Revert"), ("dialog-keycap", "Trust this hash")] {
            for dpr in [1.0, 2.0] {
                let frame = frame(scene, dpr);
                let part = crate::ui::centering_tests::labels(&frame, label)[0];
                let face = crate::ui::centering_tests::face_of(&frame, part).expect("button face");
                let caps: Vec<_> = frame.all_commands().filter_map(|cmd| match cmd {
                    DrawCommand::StrokeRect { rect, .. } if rect.h < face.h - 1.0
                        && rect.x > part.right && rect.right() <= face.right() && rect.y >= face.y => Some(*rect),
                    _ => None,
                }).collect();
                assert_eq!(caps.len(), 1, "{scene} @{dpr}x keycap");
                let cap_cy = caps[0].y + caps[0].h * 0.5;
                assert!((cap_cy - face.center_y()).abs() <= 0.25, "{scene} @{dpr}x keycap off center");
                let DrawCommand::StrokeRect { width, .. } = frame.all_commands().find(|cmd|
                    matches!(cmd, DrawCommand::StrokeRect { rect, .. } if *rect == caps[0])).expect("keycap stroke") else {
                    unreachable!()
                };
                // The outline is inset by half its width, so its outer edge is the keycap height.
                assert_eq!(caps[0].h + width, crate::ui::KEYCAP_H, "{scene} @{dpr}x keycap height");
            }
        }
    }

    #[test]
    fn trust_dialog_copy_and_show_more_buttons_use_button_spec_width() {
        use crate::state::{PermissionRisk, PluginPermission};
        use crate::ui::button::{ButtonKind, ButtonSpec};
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.set_reduced_motion(true);
        app.set_now_ms(10_000);
        let mut req = crate::demo::trust_request();
        req.permissions = (0..10).map(|i| PluginPermission {
            verb: "Read".to_owned(),
            detail: format!("src/mod_{i}.rs"),
            risk: PermissionRisk::Plain,
        }).collect();
        app.dialogs = super::SecurityDialogQueue::new();
        app.dialogs.enqueue_trust(req, 0, None);
        let _ = app.render_frame(1440.0, 900.0, 1.0);
        let frame = app.render_frame(1440.0, 900.0, 1.0).scene;
        let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
        let copy = hit_rect(&frame, "dialog:copy_hash");
        let show_more = hit_rect(&frame, "dialog:toggle_perms");
        let copy_w = ButtonSpec::new(ButtonKind::Ghost.style().compact(), "Copy").width(&measurer);
        let show_more_w = ButtonSpec::new(ButtonKind::Ghost.style().compact(), "Show 2 more").width(&measurer);
        assert!((copy.w - copy_w).abs() < 0.01, "copy width {} != {copy_w}", copy.w);
        assert!((show_more.w - show_more_w).abs() < 0.01, "show_more width {} != {show_more_w}", show_more.w);
    }

    #[test]
    fn security_dialog_coarse_footer_expands_targets_and_keeps_8px_gaps() {
        let fine_wide = modal_frame("dialog-keycap", 1024.0, 768.0, false);
        let fine_safe_face = crate::ui::centering_tests::face_of(
            &fine_wide,
            crate::ui::centering_tests::labels(&fine_wide, "Keep read-only preview")[0],
        )
        .expect("fine safe face");
        let fine_approve_face = crate::ui::centering_tests::face_of(
            &fine_wide,
            crate::ui::centering_tests::labels(&fine_wide, "Trust this hash")[0],
        )
        .expect("fine approve face");

        // Narrow viewport wraps the trust footer into two rows with at least 8px between targets.
        let wrapped = modal_frame("dialog-keycap", 320.0, 844.0, true);
        let safe = hit_rect(&wrapped, "dialog:safe");
        let approve = hit_rect(&wrapped, "dialog:approve");
        assert!(safe.h >= crate::tokens::TOUCH_TARGET && safe.w >= crate::tokens::TOUCH_TARGET);
        assert!(approve.h >= crate::tokens::TOUCH_TARGET && approve.w >= crate::tokens::TOUCH_TARGET);
        let safe_face = crate::ui::centering_tests::face_of(
            &wrapped,
            crate::ui::centering_tests::labels(&wrapped, "Keep read-only preview")[0],
        )
        .expect("safe face");
        let approve_face = crate::ui::centering_tests::face_of(
            &wrapped,
            crate::ui::centering_tests::labels(&wrapped, "Trust this hash")[0],
        )
        .expect("approve face");
        assert_eq!(safe_face.h, fine_safe_face.h, "safe button face height stays unchanged");
        assert_eq!(approve_face.h, fine_approve_face.h, "approve button face height stays unchanged");
        assert!((safe.center_y() - safe_face.center_y()).abs() < 0.01);
        assert!((approve.center_y() - approve_face.center_y()).abs() < 0.01);
        assert!(
            approve.y - safe.bottom() >= 8.0 - 0.01,
            "wrapped targets must keep 8px gap: safe={safe:?} approve={approve:?}"
        );

        // Wide viewport keeps both buttons on one row with at least 8px between targets.
        let single = modal_frame("dialog-keycap", 1024.0, 768.0, true);
        let safe = hit_rect(&single, "dialog:safe");
        let approve = hit_rect(&single, "dialog:approve");
        assert_eq!(safe.y, approve.y);
        assert!(safe.h >= crate::tokens::TOUCH_TARGET && approve.h >= crate::tokens::TOUCH_TARGET);
        assert!(
            approve.x - safe.right() >= 8.0 - 0.01,
            "single row targets must keep 8px gap: safe={safe:?} approve={approve:?}"
        );
    }

    #[test]
    fn trust_reload_error_wraps_in_narrow_dialog_and_shifts_footer_down() {
        let narrow = modal_frame("dialog-trust-error", 390.0, 844.0, false);
        let surface = region(&narrow, "dialog:surface");
        let scroll = region(&narrow, "dialog:scroll");
        let approve = hit_rect(&narrow, "dialog:approve");
        let err_color = vf_gpui::theme::ThemeTokenStore::default().color(ThemeMode::Light, "err").to_css();
        let mut lines: Vec<(f32, String)> = narrow
            .all_commands()
            .filter_map(|cmd| match cmd {
                DrawCommand::Text { x, y, text, color, .. }
                    if *x >= surface.x && *y >= scroll.bottom() && *y < approve.y && *color == err_color =>
                {
                    Some((*y, text.clone()))
                }
                _ => None,
            })
            .collect();
        lines.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert!(lines.len() >= 2, "narrow error must wrap onto multiple lines: {lines:?}");
        let joined = lines.iter().map(|(_, t)| t.trim()).collect::<Vec<_>>().join(" ");
        assert_eq!(joined, "Reload failed at restart: the worker exited with code 1");
        let last_y = lines.last().unwrap().0;
        assert!((approve.y - (last_y + 16.0) - 8.0).abs() < 0.01, "8px gap below last wrapped error line");
    }
}

#[cfg(test)]
mod wrap_weight_tests {
    use super::*;
    use vf_gpui::scene::DrawCommand;

    #[test]
    fn trust_reload_error_wraps_using_medium_font_weight_metrics() {
        struct WiderMediumMeasurer;
        impl TextMeasurer for WiderMediumMeasurer {
            fn measure_width(
                &self,
                text: &str,
                size_px: f32,
                _mono: bool,
                weight: FontWeight,
            ) -> f32 {
                let factor = match weight {
                    FontWeight::Medium => 0.9,
                    _ => 0.5,
                };
                text.chars().count() as f32 * size_px * factor
            }
        }

        let theme = ThemeTokenStore::default();
        let mut queue = SecurityDialogQueue::default();
        queue.enqueue_trust(
            TrustRequest {
                plugin_id: "demo-plugin".to_owned(),
                content_hash: "abc123".to_owned(),
                manifest_path: ".vf/plugins/demo-plugin/manifest.toml".to_owned(),
                tier: PluginTier::B,
                capabilities: Vec::new(),
                permissions: Vec::new(),
                sandbox_summary: "Runs in a worker.".to_owned(),
                previous_trust: None,
            },
            1000,
            None,
        );
        if let Some(active) = queue.active.as_mut()
            && let QueuedSecurityDialog::Trust(trust) = &mut active.payload
        {
            trust.apply_state = TrustApplyState::Error {
                stage: "manifest".to_owned(),
                message: "could not parse .vf/plugins/demo-plugin/manifest.toml".to_owned(),
            };
        }

        let measurer = WiderMediumMeasurer;
        let mut scene = SceneBuilder::new(560.0, 640.0, 2.0);
        let mut plates = crate::ui::surface::Plates::default();
        render_security_dialog(
            &mut queue,
            560.0,
            640.0,
            2000,
            true,
            false,
            &theme,
            ThemeMode::Light,
            &measurer,
            crate::ui::Keycaps::default(),
            &mut scene,
            &mut plates,
        );
        let frame = scene.finish();
        let err_lines: Vec<(&str, f32)> = frame
            .commands
            .iter()
            .chain(frame.overlay.iter())
            .filter_map(|cmd| match cmd {
                DrawCommand::Text {
                    text,
                    weight,
                    max_width,
                    ..
                } if *weight == FontWeight::Medium as u16
                    && (text.contains("Reload failed") || text.contains("manifest.toml")) =>
                {
                    Some((text.as_str(), max_width.unwrap_or(f32::INFINITY)))
                }
                _ => None,
            })
            .collect();
        assert!(
            err_lines.len() >= 2,
            "medium-weight metrics should wrap long error line: {err_lines:?}"
        );
        for (line, max_w) in err_lines {
            let measured = measurer.measure_width(line, 12.0, false, FontWeight::Medium);
            assert!(
                measured <= max_w + 0.01,
                "wrapped line {line:?} width {measured} exceeds max_width {max_w}"
            );
        }
    }

    #[test]
    fn security_dialog_scroll_body_draws_bottom_fade_until_bottom() {
        let theme = ThemeTokenStore::default();
        let measurer = crate::stream::FixedWidthMeasurer(0.55);
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let mut queue = SecurityDialogQueue::new();
        queue.enqueue_trust(TrustRequest {
            plugin_id: "demo-plugin".to_owned(),
            content_hash: "deadbeefcafebabe0123456789abcdef0123456789abcdef0123456789abcdef".to_owned(),
            manifest_path: ".vf/plugins/demo-plugin/plugin.toml".to_owned(),
            tier: PluginTier::B,
            capabilities: vec!["tools".to_owned()],
            permissions: (0..8).map(|i| crate::state::PluginPermission {
                verb: "Read".to_owned(), detail: format!("src/module_{i}/**"), risk: PermissionRisk::Plain,
            }).collect(),
            sandbox_summary: "Runs in the workspace sandbox without network.".to_owned(),
            previous_trust: None,
        }, 1000, None);

        let render = |queue: &mut SecurityDialogQueue, vw: f32, vh: f32| {
            let (mut scene, mut plates) = (SceneBuilder::new(vw, vh, 2.0), crate::ui::surface::Plates::default());
            render_security_dialog(queue, vw, vh, 2000, true, false, &theme, ThemeMode::Light,
                &measurer, crate::ui::Keycaps::default(), &mut scene, &mut plates);
            scene.finish()
        };
        let fades = |frame: &vf_gpui::scene::SceneFrame| -> Vec<Rect> {
            frame.all_commands().filter_map(|cmd| match cmd {
                DrawCommand::GradientFill { rect, top, bottom }
                    if *top == pal.float.faded(0.0).to_css() && *bottom == pal.float.to_css() => Some(*rect),
                _ => None,
            }).collect()
        };

        let frame_top = render(&mut queue, 390.0, 480.0);
        let max_scroll = queue.active.as_ref().expect("active dialog").max_scroll_y;
        assert!(max_scroll > 0.5, "390x480 trust dialog should overflow vertically");
        let top_fades = fades(&frame_top);
        assert_eq!(top_fades.len(), 1);
        assert!((12.0..=16.0).contains(&top_fades[0].h), "fade height: {:?}", top_fades[0]);

        queue.active.as_mut().expect("active dialog").scroll_y = max_scroll;
        assert!(fades(&render(&mut queue, 390.0, 480.0)).is_empty());

        queue.active.as_mut().expect("active dialog").scroll_y = 0.0;
        assert!(fades(&render(&mut queue, 560.0, 900.0)).is_empty());
        assert_eq!(queue.active.as_ref().expect("active dialog").max_scroll_y, 0.0);
    }
}
