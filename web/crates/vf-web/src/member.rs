use crate::tokens::HAIRLINE;
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, IconId, SceneBuilder, TextAlign};
use vf_gpui::text::{TextMeasurer, TypeMetrics, TypeStep, type_metrics};

use crate::ui::{BadgeStyle, ButtonHit, ButtonKind, ButtonLeading, ButtonSpec, ButtonStyle, badge, badge_width, label_in};
use vf_gpui::theme::{ThemeMode, ThemeTokenStore};

use crate::composer::format_tokens;
use crate::state::{ClientState, MemberDetailMeta};

/// Height of the read-only member detail header strip.
pub const MEMBER_HEADER_H: f32 = 44.0;

/// Read-only member detail view header and mutation guard.
pub struct MemberView;

impl MemberView {
    /// Returns true if `action` would mutate a member session or trigger a write command,
    /// which is strictly forbidden in the read-only member detail view.
    pub fn is_blocked_action(action: &str) -> bool {
        action.starts_with("composer:")
            || action.starts_with("approval:")
            || action.starts_with("dialog:")
            || action.starts_with("rollback:")
            || action.starts_with("sandbox:")
            || action.starts_with("session:")
            || action == "palette:run"
            || action == "turn:rewind"
            || action.starts_with("nav:")
            || action == "branch:prev_sibling"
            || action == "branch:next_sibling"
            || action == "error:edit_prompt"
            || action == "error:remove_image"
            || action == "error:remove_image_retry"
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
            HAIRLINE,
        );

        let cy = rect.y + rect.h * 0.5;
        let mut lx = rect.x + 3.0 * u;

        // Back to team button
        let back_label = meta
            .team_name
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("Team");
        let back = ButtonSpec::new(ButtonStyle { tinted: true, ..ButtonKind::Ghost.style().compact() }, back_label)
            .leading(ButtonLeading::Icon { id: IconId::ChevLeft, color: Some(theme.color(mode, "ink-2")), size: 14.0 });
        let back_w = back.width(measurer).max(64.0).ceil();
        let back_rect = Rect::new(lx, cy - 13.0, back_w, 26.0);
        let payload = meta.team_id.map(|id| id.to_string()).unwrap_or_default();
        back.render(scene, &crate::tokens::Palette2026::for_mode(mode), measurer, back_rect,
            Some(ButtonHit {
                id: Some("member:back_to_team"),
                // The face is the compact 22px button. The pointer target keeps the 28px row height.
                target: Some(Rect::new(lx, cy - 14.0, back_w, 28.0)),
                ..ButtonHit::new("member:back_to_team", payload)
            }));
        lx = back_rect.x + back_rect.w + 10.0;

        let mut rx = rect.x + rect.w - 3.0 * u;
        let ro_label = "Read-only";
        let ro_style = BadgeStyle::new(theme.color(mode, "ink-3"), xs)
            .fill(crate::tokens::Palette2026::for_mode(mode).well)
            .weight(FontWeight::Medium);
        let ro_w = badge_width(measurer, ro_label, ro_style).max(60.0);
        let ro_rect = Rect::new(rx - ro_w, cy - 10.0, ro_w, 20.0);
        badge(scene, measurer, ro_rect, ro_label, ro_style);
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
            let pal = crate::tokens::Palette2026::for_mode(mode);
            if rx - pill_w >= lx + 100.0 {
                let pill = Rect::new(rx - pill_w, cy - 10.0, pill_w, 20.0);
                scene.fill_rect(pill, pal.well, geom.capsule(pill.h));
                if has_bar && let Some(win) = window.filter(|&w| w > 0) {
                    let track = Rect::new(pill.x + 7.0, pill.y + 8.0, bar_w, 4.0);
                    scene.fill_rect(track, theme.color(mode, "sep"), crate::tokens::capsule_radius(4.0));
                    let frac = (used as f32 / win as f32).clamp(0.0, 1.0);
                    let fill_w = (track.w * frac).max(if used > 0 { 2.0 } else { 0.0 });
                    let past_eff = effective.is_some_and(|eff| used >= eff);
                    scene.fill_rect(
                        Rect::new(track.x, track.y, fill_w.min(track.w), track.h),
                        if past_eff { theme.color(mode, "warn") } else { pal.progress },
                        crate::tokens::capsule_radius(4.0),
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
                label_in(scene, Rect::new(text_x, pill.y, tw + 2.0, pill.h), txt, theme.color(mode, "ink-3"),
                    TypeMetrics { mono: true, ..xs }, FontWeight::Medium, TextAlign::Left);
                rx = pill.x - 8.0;
            }
        }

        // Member name + optional Lead pill + status badge
        let name_w = measurer
            .measure_width(&meta.name, sm.size, false)
            .min((rx - lx - 90.0).max(48.0));
        label_in(scene, Rect::new(lx, cy - 13.0, name_w + 4.0, 26.0), meta.name.clone(), theme.color(mode, "ink"), sm,
            FontWeight::Medium, TextAlign::Left);
        // Badges after the name start on a whole pixel so their fill and label snap together.
        lx += (name_w + 8.0).ceil();

        let pal = crate::tokens::Palette2026::for_mode(mode);
        if meta.lead && lx + 44.0 <= rx {
            let lead_rect = Rect::new(lx, cy - 9.0, 40.0, 18.0);
            badge(scene, measurer, lead_rect, "Lead",
                BadgeStyle::new(pal.active, xs).fill(theme.color(mode, "bubble")).weight(FontWeight::Medium));
            lx = lead_rect.x + lead_rect.w + 6.0;
        }

        let (status_lbl, status_color) = match meta.status.as_str() {
            "running" => ("Running", pal.activity),
            "parked" => ("Waiting", theme.color(mode, "warn")),
            "exited" => ("Exited", theme.color(mode, "ink-3")),
            _ => ("Active", theme.color(mode, "ok")),
        };
        let st_style = BadgeStyle::new(status_color, xs).fill(pal.well).weight(FontWeight::Medium);
        let st_w = badge_width(measurer, status_lbl, st_style).max(44.0);
        if lx + st_w <= rx {
            badge(scene, measurer, Rect::new(lx, cy - 9.0, st_w, 18.0), status_lbl, st_style);
        }
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialogs::centering::assert_centered;
    use vf_gpui::input::hit_test_touch;

    #[test]
    fn header_badges_center_and_the_compact_back_button_keeps_pointer_and_touch_targets() {
        let meta = MemberDetailMeta {
            team_id: Some(7),
            team_name: Some("Docs crew".to_owned()),
            session_uid: "s-1".to_owned(),
            name: "Rowan".to_owned(),
            lead: true,
            status: "running".to_owned(),
        };
        let theme = ThemeTokenStore::from_embedded();
        let measurer = vf_gpui::text::CachedTextMeasurer::new();
        for dpr in [1.0, 2.0] {
            let mut scene = SceneBuilder::new(900.0, 80.0, dpr);
            MemberView::render_header(&ClientState::default(), &meta, Rect::new(0.0, 0.0, 900.0, MEMBER_HEADER_H),
                &theme, ThemeMode::Light, &measurer, &mut scene);
            let frame = scene.finish();
            assert_centered(&frame, &["Docs crew", "Lead", "Running", "Read-only"], dpr, true, "member header");
            let back = frame.hit_regions.iter().find(|hit| hit.action == "member:back_to_team").expect("back hit");
            assert!(back.rect.h >= 28.0, "back target {:?}", back.rect);
            let (cx, cy) = (back.rect.x + back.rect.w * 0.5, back.rect.y + back.rect.h * 0.5);
            for dy in [-21.5, 21.5] {
                assert_eq!(hit_test_touch(&frame.hit_regions, cx, cy + dy).map(|hit| hit.action.as_str()),
                    Some("member:back_to_team"), "touch at {dy}");
            }
        }
    }
}
