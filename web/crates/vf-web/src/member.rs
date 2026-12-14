use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HitHoverStyle, IconId, SceneBuilder};
use vf_gpui::text::{TextMeasurer, TypeStep, type_metrics};
use vf_gpui::theme::{ThemeMode, ThemeTokenStore};

use crate::composer::format_tokens;
use crate::state::{ClientState, MemberDetailMeta};

/// Height of the read-only member detail header strip.
pub const MEMBER_HEADER_H: f32 = 44.0;

/// Confirmation modal state for copying a read-only member path into a new fine-grained session.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CopyMemberPathDialogState {
    pub open: bool,
    pub session_uid: String,
    pub branch_id: String,
    pub member_name: String,
    pub node_id: i64,
    pub cwd: String,
    pub error: Option<String>,
}

/// Read-only member detail view header and mutation guard.
pub struct MemberView;

impl MemberView {
    /// Returns true if `action` would mutate a member session or trigger a write command,
    /// which is strictly forbidden in the read-only member detail view.
    pub fn is_blocked_action(action: &str) -> bool {
        if matches!(
            action,
            "member:back_to_team"
                | "member:open_copy_dialog"
                | "member:copy_cwd_focus"
                | "member:copy_confirm"
                | "member:copy_cancel"
        ) {
            return false;
        }
        action.starts_with("composer:")
            || action.starts_with("approval:")
            || action.starts_with("dialog:")
            || action.starts_with("rollback:")
            || action.starts_with("sandbox:")
            || action.starts_with("session:")
            || action == "palette:run"
            || action == "turn:rewind"
            || action == "turn:undo_rewind"
            || action == "turn:edit"
            || action == "turn:fork"
            || action == "branch:prev_sibling"
            || action == "branch:next_sibling"
            || action == "transcript:fork_prev"
            || action == "transcript:fork_next"
            || action == "error:edit_prompt"
            || action == "error:remove_image"
            || action == "error:remove_image_retry"
            || action == "tree:fork"
            || action == "tree:move_head"
            || action == "tree:confirm_move_head"
            || action == "tree:undo_move_head"
            || action == "tree:rollback"
            || action == "card:adopt"
            || action == "card:run_here"
            || action == "card:grant"
            || action == "card:retry"
            || action == "ring0:sign_out"
    }

    /// Renders the concise read-only member header bar at the top of the stage:
    /// back button, member name, optional Lead badge, status pill, short linear context bar,
    /// and a read-only indicator.
    #[allow(clippy::too_many_arguments)]
    pub fn render_header(
        state: &ClientState,
        meta: &MemberDetailMeta,
        rect: Rect,
        theme: &ThemeTokenStore,
        mode: ThemeMode,
        measurer: &dyn TextMeasurer,
        scene: &mut SceneBuilder,
    ) {
        let geom = theme.geometry();
        let u = geom.space_unit;
        let sm = type_metrics(geom.text_base, TypeStep::Sm);
        let xs = type_metrics(geom.text_base, TypeStep::Xs);

        scene.fill_rect(rect, theme.color(mode, "paper"), 0.0);
        scene.line(
            rect.x,
            rect.y + rect.h - 1.0,
            rect.x + rect.w,
            rect.y + rect.h - 1.0,
            theme.color(mode, "sep"),
            1.0,
        );

        let cy = rect.y + rect.h * 0.5;
        let mut lx = rect.x + 3.0 * u;

        // Back to team button
        let back_label = meta
            .team_name
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("Team");
        let back_w = (measurer.measure_width(back_label, sm.size, false) + 28.0).max(64.0);
        let back_rect = Rect::new(lx, cy - 13.0, back_w, 26.0);
        let back_r = geom.capsule(back_rect.h);
        scene.fill_rect(back_rect, theme.color(mode, "well"), back_r);
        scene.icon(
            IconId::ChevLeft,
            Rect::new(back_rect.x + 6.0, back_rect.y + 6.0, 14.0, 14.0),
            theme.color(mode, "ink-2"),
            1.5,
        );
        scene.text(
            back_rect.x + 22.0,
            back_rect.y + (back_rect.h - sm.line_height) * 0.5,
            back_label,
            theme.color(mode, "ink"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((back_rect.w - 28.0).max(12.0)),
        );
        let hover_id = "member:back_to_team".to_owned();
        scene.set_hit_hover(&hover_id, HitHoverStyle::Neutral { radius: geom.capsule(back_rect.h) });
        scene.push_hit(HitRegion {
            id: hover_id,
            rect: back_rect,
            cursor: CursorKind::Pointer,
            action: "member:back_to_team".to_owned(),
            payload: meta.team_id.map(|id| id.to_string()).unwrap_or_default(),
        });
        lx = back_rect.x + back_rect.w + 10.0;

        // Right-aligned copy-path button + read-only pill + short linear context bar
        let mut rx = rect.x + rect.w - 3.0 * u;
        let has_copy_node = state.active_branch().and_then(|b| b.head_node_id).is_some();
        if has_copy_node {
            let cp_label = "New session from here";
            let cp_w = (measurer.measure_width(cp_label, xs.size, false) + 36.0).max(140.0);
            let cp_rect = Rect::new(rx - cp_w, cy - 12.0, cp_w, 24.0);
            let cp_r = geom.capsule(cp_rect.h);
            scene.fill_rect(cp_rect, theme.color(mode, "bubble"), cp_r);
            scene.stroke_rect(cp_rect, theme.color(mode, "sep"), 1.0, cp_r, false);
            scene.icon(
                IconId::Branch,
                Rect::new(cp_rect.x + 8.0, cp_rect.y + 6.0, 12.0, 12.0),
                theme.color(mode, "accent-ink"),
                1.5,
            );
            scene.text(
                cp_rect.x + 22.0,
                cp_rect.y + (cp_rect.h - xs.line_height) * 0.5,
                cp_label,
                theme.color(mode, "accent-ink"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                Some((cp_rect.w - 32.0).max(20.0)),
            );
            let hover_id = "member:open_copy_dialog".to_owned();
            scene.set_hit_hover(&hover_id, HitHoverStyle::Neutral { radius: geom.capsule(cp_rect.h) });
            scene.push_hit(HitRegion {
                id: hover_id,
                rect: cp_rect,
                cursor: CursorKind::Pointer,
                action: "member:open_copy_dialog".to_owned(),
                payload: String::new(),
            });
            rx = cp_rect.x - 8.0;
        }
        let ro_label = "Read-only";
        let ro_w = (measurer.measure_width(ro_label, xs.size, false) + 14.0).max(60.0);
        let ro_rect = Rect::new(rx - ro_w, cy - 10.0, ro_w, 20.0);
        scene.fill_rect(ro_rect, theme.color(mode, "well"), geom.capsule(ro_rect.h));
        let ro_tw = measurer.measure_width(ro_label, xs.size, false);
        scene.text(
            ro_rect.x + ((ro_rect.w - ro_tw) * 0.5).max(4.0),
            ro_rect.y + (ro_rect.h - xs.line_height) * 0.5,
            ro_label,
            theme.color(mode, "ink-3"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(ro_rect.w - 4.0),
        );
        rx = ro_rect.x - 8.0;

        // Short linear context bar (never a ring)
        if let Some((used, window, effective)) = state.effective_context_meter() {
            let txt = match window.filter(|&w| w > 0) {
                Some(w) => format!("{} / {}", format_tokens(used), format_tokens(w)),
                None => format!("{} tok", format_tokens(used)),
            };
            let tw = measurer.measure_width(&txt, xs.size, true);
            let has_bar = window.is_some_and(|w| w > 0);
            let bar_w = if has_bar { 44.0 } else { 0.0 };
            let bar_gap = if has_bar { 6.0 } else { 0.0 };
            let pill_w = tw + 14.0 + bar_w + bar_gap;
            if rx - pill_w >= lx + 100.0 {
                let pill = Rect::new(rx - pill_w, cy - 10.0, pill_w, 20.0);
                scene.fill_rect(pill, theme.color(mode, "well"), geom.capsule(pill.h));
                if has_bar && let Some(win) = window.filter(|&w| w > 0) {
                    let track = Rect::new(pill.x + 7.0, pill.y + 8.0, bar_w, 4.0);
                    scene.fill_rect(track, theme.color(mode, "sep"), 2.0);
                    let frac = (used as f32 / win as f32).clamp(0.0, 1.0);
                    let fill_w = (track.w * frac).max(if used > 0 { 2.0 } else { 0.0 });
                    let past_eff = effective.is_some_and(|eff| used >= eff);
                    scene.fill_rect(
                        Rect::new(track.x, track.y, fill_w.min(track.w), track.h),
                        theme.color(mode, if past_eff { "warn" } else { "accent" }),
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
                let text_x = pill.x + 7.0 + bar_w + bar_gap;
                scene.text(
                    text_x,
                    pill.y + (pill.h - xs.line_height) * 0.5,
                    txt,
                    theme.color(mode, "ink-3"),
                    xs.size,
                    xs.line_height,
                    true,
                    FontWeight::Medium,
                    false,
                    Some(tw + 2.0),
                );
                rx = pill.x - 8.0;
            }
        }

        // Member name + optional Lead pill + status badge
        let name_w = measurer
            .measure_width(&meta.name, sm.size, false)
            .min((rx - lx - 90.0).max(48.0));
        scene.text(
            lx,
            cy - sm.line_height * 0.5,
            meta.name.clone(),
            theme.color(mode, "ink"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Semibold,
            false,
            Some(name_w + 4.0),
        );
        lx += name_w + 8.0;

        if meta.lead && lx + 44.0 <= rx {
            let lead_rect = Rect::new(lx, cy - 9.0, 40.0, 18.0);
            scene.fill_rect(
                lead_rect,
                theme.color(mode, "bubble"),
                geom.capsule(lead_rect.h),
            );
            scene.text(
                lead_rect.x + 7.0,
                lead_rect.y + (lead_rect.h - xs.line_height) * 0.5,
                "Lead",
                theme.color(mode, "accent-ink"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(28.0),
            );
            lx = lead_rect.x + lead_rect.w + 6.0;
        }

        let (status_lbl, status_tok) = match meta.status.as_str() {
            "running" => ("Running", "accent"),
            "parked" => ("Waiting", "warn"),
            "exited" => ("Exited", "ink-3"),
            _ => ("Active", "ok"),
        };
        let st_w = (measurer.measure_width(status_lbl, xs.size, false) + 12.0).max(44.0);
        if lx + st_w <= rx {
            let st_rect = Rect::new(lx, cy - 9.0, st_w, 18.0);
            scene.fill_rect(st_rect, theme.color(mode, "well"), geom.capsule(st_rect.h));
            let slw = measurer.measure_width(status_lbl, xs.size, false);
            scene.text(
                st_rect.x + ((st_rect.w - slw) * 0.5).max(4.0),
                st_rect.y + (st_rect.h - xs.line_height) * 0.5,
                status_lbl,
                theme.color(mode, status_tok),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(st_rect.w - 4.0),
            );
        }
    }

    /// Renders the confirmation modal for copying a member's committed history into a new
    /// independent fine-grained session (permission mode resets to `Ask`; source untouched).
    pub fn render_copy_dialog(
        dialog: &CopyMemberPathDialogState,
        viewport: Rect,
        theme: &ThemeTokenStore,
        mode: ThemeMode,
        measurer: &dyn TextMeasurer,
        scene: &mut SceneBuilder,
    ) {
        if !dialog.open {
            return;
        }
        let geom = theme.geometry();
        let lg = type_metrics(geom.text_base, TypeStep::Lg);
        let sm = type_metrics(geom.text_base, TypeStep::Sm);
        let xs = type_metrics(geom.text_base, TypeStep::Xs);

        let scrim = match mode {
            ThemeMode::Light => vf_gpui::theme::Color::rgba(0, 0, 0, 96),
            ThemeMode::Dark => vf_gpui::theme::Color::rgba(0, 0, 0, 152),
        };
        scene.fill_rect(viewport, scrim, 0.0);
        scene.push_hit(HitRegion {
            id: "member:copy_scrim".to_owned(),
            rect: viewport,
            cursor: CursorKind::Default,
            action: "member:copy_cancel".to_owned(),
            payload: String::new(),
        });

        let has_err = dialog.error.is_some();
        let card_w = (viewport.w - 32.0).clamp(340.0, 480.0);
        let card_h = if has_err { 276.0 } else { 226.0 };
        let card = Rect::new(
            viewport.x + (viewport.w - card_w) * 0.5,
            viewport.y + ((viewport.h - card_h) * 0.5).max(16.0),
            card_w,
            card_h,
        );
        scene.fill_rect(card, theme.color(mode, "card"), geom.radius_card);
        scene.stroke_rect(card, theme.color(mode, "sep"), 1.0, geom.radius_card, false);
        scene.push_hit(HitRegion {
            id: "member:copy_card".to_owned(),
            rect: card,
            cursor: CursorKind::Default,
            action: "dialog:noop".to_owned(),
            payload: String::new(),
        });

        let pad = 20.0;
        let inner_w = card.w - 2.0 * pad;
        let mut cy = card.y + pad;

        scene.text(
            card.x + pad,
            cy,
            "Start fine-grained session",
            theme.color(mode, "ink"),
            lg.size,
            lg.line_height,
            false,
            FontWeight::Semibold,
            false,
            Some(inner_w - 28.0),
        );
        let close_rect = Rect::new(card.x + card.w - pad - 24.0, cy, 24.0, 24.0);
        scene.icon(
            IconId::X,
            close_rect.inset(5.0, 5.0),
            theme.color(mode, "ink-3"),
            1.5,
        );
        scene.push_hit(HitRegion {
            id: "member:copy_close".to_owned(),
            rect: close_rect,
            cursor: CursorKind::Pointer,
            action: "member:copy_cancel".to_owned(),
            payload: String::new(),
        });
        cy += lg.line_height + 10.0;

        let summary = format!(
            "Copy {} up to node #{} into a new session (Ask mode).",
            dialog.member_name, dialog.node_id
        );
        scene.text(
            card.x + pad,
            cy,
            summary,
            theme.color(mode, "ink-2"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(inner_w),
        );
        cy += sm.line_height + 12.0;

        scene.text(
            card.x + pad,
            cy,
            "Workspace",
            theme.color(mode, "ink-2"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(inner_w),
        );
        cy += xs.line_height + 5.0;

        let cwd_box = Rect::new(card.x + pad, cy, inner_w, 34.0);
        scene.fill_rect(cwd_box, theme.color(mode, "well"), geom.radius_block);
        scene.stroke_rect(
            cwd_box,
            theme.color(mode, "accent"),
            1.0,
            geom.radius_block,
            false,
        );
        let cwd_empty = dialog.cwd.trim().is_empty();
        let cwd_display = if cwd_empty {
            "/path/to/workspace"
        } else {
            dialog.cwd.as_str()
        };
        scene.text(
            cwd_box.x + 10.0,
            cwd_box.y + (cwd_box.h - sm.line_height) * 0.5,
            cwd_display,
            theme.color(mode, if cwd_empty { "ink-3" } else { "ink" }),
            sm.size,
            sm.line_height,
            true,
            FontWeight::Regular,
            false,
            Some((cwd_box.w - 20.0).max(20.0)),
        );
        scene.push_hit(HitRegion {
            id: "member:copy_cwd_focus".to_owned(),
            rect: cwd_box,
            cursor: CursorKind::Text,
            action: "member:copy_cwd_focus".to_owned(),
            payload: String::new(),
        });
        cy += 42.0;

        if let Some(err) = &dialog.error {
            let err_box = Rect::new(card.x + pad, cy, inner_w, 40.0);
            scene.fill_rect(err_box, theme.color(mode, "well"), geom.radius_block);
            scene.stroke_rect(
                err_box,
                theme.color(mode, "err"),
                1.0,
                geom.radius_block,
                false,
            );
            scene.text(
                err_box.x + 12.0,
                err_box.y + (err_box.h - xs.line_height) * 0.5,
                format!("Copy failed: {err}"),
                theme.color(mode, "err"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(err_box.w - 24.0),
            );
        }

        let btn_y = card.y + card.h - pad - 30.0;
        let can_submit = !dialog.cwd.trim().is_empty();
        let ok_lbl = "Start new session";
        let ok_w = (measurer.measure_width(ok_lbl, sm.size, false) + 28.0).max(132.0);
        let ok_rect = Rect::new(card.x + card.w - pad - ok_w, btn_y, ok_w, 30.0);
        scene.fill_rect(
            ok_rect,
            theme.color(mode, if can_submit { "accent-fill" } else { "well" }),
            geom.capsule(ok_rect.h),
        );
        let otw = measurer.measure_width(ok_lbl, sm.size, false);
        scene.text(
            ok_rect.x + ((ok_rect.w - otw) * 0.5).max(8.0),
            ok_rect.y + (ok_rect.h - sm.line_height) * 0.5,
            ok_lbl,
            theme.color(mode, if can_submit { "on-accent" } else { "ink-3" }),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(ok_rect.w - 12.0),
        );
        if can_submit {
            let hover_id = "member:copy_confirm".to_owned();
            scene.set_hit_hover(&hover_id, HitHoverStyle::Solid { radius: geom.capsule(ok_rect.h) });
            scene.push_hit(HitRegion {
                id: hover_id,
                rect: ok_rect,
                cursor: CursorKind::Pointer,
                action: "member:copy_confirm".to_owned(),
                payload: String::new(),
            });
        }

        let cancel_lbl = "Cancel";
        let cancel_w = (measurer.measure_width(cancel_lbl, sm.size, false) + 24.0).max(74.0);
        let cancel_rect = Rect::new(ok_rect.x - 8.0 - cancel_w, btn_y, cancel_w, 30.0);
        let cr = geom.capsule(cancel_rect.h);
        scene.fill_rect(cancel_rect, theme.color(mode, "well"), cr);
        scene.stroke_rect(cancel_rect, theme.color(mode, "sep"), 1.0, cr, false);
        let ctw = measurer.measure_width(cancel_lbl, sm.size, false);
        scene.text(
            cancel_rect.x + ((cancel_rect.w - ctw) * 0.5).max(8.0),
            cancel_rect.y + (cancel_rect.h - sm.line_height) * 0.5,
            cancel_lbl,
            theme.color(mode, "ink"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(cancel_rect.w - 12.0),
        );
        let hover_id = "member:copy_cancel".to_owned();
        scene.set_hit_hover(&hover_id, HitHoverStyle::Neutral { radius: geom.capsule(cancel_rect.h) });
        scene.push_hit(HitRegion {
            id: hover_id,
            rect: cancel_rect,
            cursor: CursorKind::Pointer,
            action: "member:copy_cancel".to_owned(),
            payload: String::new(),
        });
    }
}
