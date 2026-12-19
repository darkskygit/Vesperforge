use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, LayerId, SceneBuilder, TextAlign};
use vf_gpui::text::TextMeasurer;
use vf_harness_proto::team::TeamPatchState;

use crate::app::team::TeamState;
use crate::bridge::team::{BentoAgentCard, MemberShape, build_agent};
use crate::inspector::{ApplyKey, GHOST_KEY_GAP, PatchActions, RightStageMetrics, SOLID_KEY_GAP, draw_apply_header_actions};
use crate::team_feed::label;
use crate::team_strip::{activity, gauge, shape, stats};
use crate::tokens::{Palette2026, RectExt, TypeRole, pointer_size, truncate_end};
use crate::ui::{block_hits, format_clock, hit, inert_with_tooltip};

#[allow(clippy::too_many_arguments)]
pub(crate) fn render(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    team: &TeamState,
    cards: &[BentoAgentCard],
    body: Rect,
    scroll: f32,
    touch: bool,
    can_hover: bool,
    now_ms: u64,
    wall_ms: i64,
    clock_offset_ms: i64,
) -> RightStageMetrics {
    let x = body.x + 8.0;
    let width = body.w - 16.0;
    let start = body.y + 8.0 - scroll;
    let mut y = start;
    let large_actions = touch;
    const MEMBER_PAD_L: f32 = 8.0;
    const SHAPE_SIZE: f32 = 12.0;
    const SHAPE_GAP: f32 = 6.0;
    const SECONDARY_GAP: f32 = 2.0;
    const STATS_PAD_R: f32 = 8.0;
    const HOVER_BTN_PAD_R: f32 = 4.0;
    const GAUGE_W: f32 = 34.0;
    const GAUGE_H: f32 = 4.0;
    let ui_lh = TypeRole::Ui.metrics().line_height;
    let meta_lh = TypeRole::Meta.metrics().line_height;
    let title_offset = MEMBER_PAD_L + SHAPE_SIZE + SHAPE_GAP;
    let row_h = if large_actions { 56.0 } else { 48.0 };
    let title_top = if large_actions {
        7.0
    } else {
        (row_h - (ui_lh + SECONDARY_GAP + meta_lh)) * 0.5
    };
    for card in cards {
        let row = Rect::new(x, y, width, row_h);
        let id = format!("team:peek:{}", card.session_uid);
        let show_buttons = touch
            || !can_hover
            || scene.motion(&id).hover > 0.0
            || scene
                .motion(&format!("team:message:{}", card.session_uid))
                .hover
                > 0.0
            || scene
                .motion(&format!("team:stop_member:{}", card.session_uid))
                .hover
                > 0.0;
        if show_buttons && !touch && can_hover {
            scene.fill_rect(row, pal.hover, crate::tokens::R_CHIP);
        }
        scene.mark_hit_styled(&id);
        hit(scene, row, "team:peek", &card.session_uid);
        shape(scene, pal, card.shape, x + MEMBER_PAD_L, y + title_top + (ui_lh - SHAPE_SIZE) * 0.5, now_ms);
        let title_x = x + title_offset;
        let title_width = (width - title_offset - 108.0).max(35.0);
        let name = truncate_end(measure, &card.name, TypeRole::Ui.metrics().size, false, FontWeight::Medium, title_width);
        label(
            scene,
            Rect::new(title_x, y + title_top, title_width, ui_lh),
            &name,
            pal.fg1,
            TypeRole::Ui.metrics().size,
            false,
            true,
        );
        if card.is_lead {
            let tag_x =
                title_x + measure.measure_width(&name, TypeRole::Ui.metrics().size, false, FontWeight::Medium) + 6.0;
            let style = crate::ui::BadgeStyle::new(pal.fg2, TypeRole::Meta.metrics()).fill(pal.sel);
            let tag_w = crate::ui::badge_width(measure, "lead", style);
            crate::ui::badge(scene, measure, Rect::new(tag_x, y + title_top, tag_w, ui_lh), "lead", style);
        }
        if show_buttons && !team.snapshot.archived {
            let right = row.right() - HOVER_BTN_PAD_R;
            let size = pointer_size(22.0, large_actions);
            let top = y + if large_actions { 4.0 } else { title_top - (size - ui_lh) * 0.5 };
            action_icon(
                scene,
                pal,
                Rect::new(right - size, top, size, size),
                IconId::Chat,
                "team:message",
                &card.session_uid,
                &format!("Message {}", card.name),
            );
            if card.running {
                action_icon(
                    scene,
                    pal,
                    Rect::new(right - 2.0 * size - 4.0, top, size, size),
                    IconId::Stop,
                    "team:stop_member",
                    &card.session_uid,
                    "Stop",
                );
            }
        } else {
            stats(scene, pal, measure, card, row.right() - STATS_PAD_R, y + title_top + (ui_lh - meta_lh) * 0.5);
        }
        let secondary_y = y + title_top + ui_lh + SECONDARY_GAP;
        let gauge_y = if large_actions {
            y + 47.0
        } else {
            secondary_y + (meta_lh - GAUGE_H) * 0.5
        };
        gauge(
            scene,
            pal,
            card,
            Rect::new(row.right() - STATS_PAD_R - GAUGE_W, gauge_y, GAUGE_W, GAUGE_H),
        );
        activity(
            scene,
            pal,
            measure,
            card,
            Rect::new(title_x, secondary_y, width - 108.0, meta_lh),
            wall_ms,
        );
        y += row_h;
    }
    let retired: Vec<_> = team
        .snapshot
        .members
        .iter()
        .filter(|m| m.status == "exited")
        .collect();
    let group_h = if touch { 34.0 } else { 28.0 };
    if !retired.is_empty() {
        group(
            scene,
            pal,
            measure,
            Rect::new(x, y, width, group_h),
            "Retired",
            "retired",
            retired.len(),
            team.retired_open,
            false,
            can_hover,
        );
        y += group_h;
        if team.retired_open {
            for member in retired {
                let Some(card) = build_agent(team, &member.session, None) else {
                    continue;
                };
                let row = Rect::new(x, y, width, pointer_size(32.0, touch));
                let cy = row.y + row.h * 0.5;
                shape(scene, pal, MemberShape::Retired, x + MEMBER_PAD_L, cy - SHAPE_SIZE * 0.5, now_ms);
                label(
                    scene,
                    Rect::new(x + title_offset, cy - ui_lh * 0.5, width - 105.0, ui_lh),
                    &card.name,
                    pal.fg2,
                    TypeRole::Ui.metrics().size,
                    false,
                    false,
                );
                if card.patch_state == TeamPatchState::Applied {
                    stats(scene, pal, measure, &card, row.right() - STATS_PAD_R, cy - 8.0);
                }
                hit(scene, row, "team:peek", &card.session_uid);
                y += row.h;
            }
        }
    }
    if !team.snapshot.activity.is_empty() {
        group(
            scene,
            pal,
            measure,
            Rect::new(x, y, width, group_h),
            "Activity",
            "activity",
            team.snapshot.activity.len(),
            team.activity_open,
            !team.activity_open && team.activity_read < team.snapshot.activity.len(),
            can_hover,
        );
        y += group_h;
        if team.activity_open {
            for post in &team.snapshot.activity {
                let row = Rect::new(x, y, width, pointer_size(30.0, touch));
                let cy = row.y + row.h * 0.5;
                let from = post
                    .from
                    .as_deref()
                    .map_or_else(|| "You".to_owned(), |uid| team.recipient_label(uid));
                let to = post
                    .to
                    .split(',')
                    .map(|uid| team.recipient_label(uid.trim()))
                    .collect::<Vec<_>>()
                    .join(", ");
                let from = truncate_end(measure, &from, TypeRole::Ui.metrics().size, false, FontWeight::Medium, width * 0.23);
                let to = truncate_end(measure, &to, TypeRole::Ui.metrics().size, false, FontWeight::Regular, width * 0.23);
                const ACTIVITY_PAD_X: f32 = 8.0;
                const ACTIVITY_ICON_W: f32 = 12.0;
                const ACTIVITY_ICON_GAP: f32 = 4.0;
                const ACTIVITY_TIME_W: f32 = 37.0;
                const ACTIVITY_TIME_GAP: f32 = 8.0;
                let prefix_x = x + ACTIVITY_PAD_X;
                let title_y = cy - 9.0;
                label(
                    scene,
                    Rect::new(prefix_x, title_y, width * 0.25, 18.0),
                    &from,
                    pal.fg1,
                    TypeRole::Ui.metrics().size,
                    false,
                    true,
                );
                let icon_x = prefix_x
                    + measure.measure_width(&from, TypeRole::Ui.metrics().size, false, FontWeight::Medium)
                    + 4.0;
                let icon = if post.kind.as_deref() == Some("handoff") {
                    IconId::Handoff
                } else {
                    IconId::ChevRight
                };
                scene.icon(
                    icon,
                    Rect::new(icon_x, cy - ACTIVITY_ICON_W * 0.5, ACTIVITY_ICON_W, ACTIVITY_ICON_W),
                    pal.fg3,
                    ICON_STROKE,
                );
                let to_x = icon_x + ACTIVITY_ICON_W + ACTIVITY_ICON_GAP;
                label(
                    scene,
                    Rect::new(to_x, title_y, width * 0.25, 18.0),
                    &to,
                    pal.fg2,
                    TypeRole::Ui.metrics().size,
                    false,
                    false,
                );
                let text_x = to_x + measure.measure_width(&to, TypeRole::Ui.metrics().size, false, FontWeight::Regular) + 8.0;
                let time_str = format_clock(post.created_ms.saturating_add(clock_offset_ms).max(0) as u64);
                let time_x = row.right() - ACTIVITY_PAD_X - ACTIVITY_TIME_W;
                let text_w = (time_x - text_x - ACTIVITY_TIME_GAP).max(0.0);
                let preview = truncate_end(
                    measure,
                    post.body.lines().next().unwrap_or(""),
                    TypeRole::Ui.metrics().size,
                    false,
                    FontWeight::Regular, text_w,
                );
                label(
                    scene,
                    Rect::new(text_x, title_y, text_w, 18.0),
                    &preview,
                    pal.fg2,
                    TypeRole::Ui.metrics().size,
                    false,
                    false,
                );
                scene.label(
                    Rect::new(time_x, title_y, ACTIVITY_TIME_W, 18.0),
                    &time_str,
                    pal.fg3,
                    TypeRole::Meta.metrics().size,
                    true,
                    FontWeight::Regular,
                    TextAlign::Right,
                );
                hit(scene, row, "team:activity", post.message.to_string());
                y += row.h;
                if team.activity_expanded.contains(&post.message) {
                    let body_w = width - ACTIVITY_PAD_X * 2.0;
                    let lines = measure.wrap_lines(&post.body, body_w, TypeRole::Ui.metrics().size, false, FontWeight::Regular);
                    for line in lines.iter().take(8) {
                        label(
                            scene,
                            Rect::new(prefix_x, y, body_w, 18.0),
                            line,
                            pal.fg2,
                            TypeRole::Ui.metrics().size,
                            false,
                            false,
                        );
                        y += 18.0;
                    }
                    if lines.len() > 8 {
                        label(
                            scene,
                            Rect::new(prefix_x, y, body_w, 18.0),
                            &format!("+{}", crate::tokens::counted(lines.len() - 8, "line")),
                            pal.fg3,
                            TypeRole::Meta.metrics().size,
                            true,
                            false,
                        );
                        y += 18.0;
                    }
                }
            }
        }
    }
    RightStageMetrics {
        max_scroll_y: (y - start + 16.0 - body.h).max(0.0),
        viewport_h: body.h,
        ..Default::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn group(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    row: Rect,
    title: &str,
    id: &str,
    count: usize,
    open: bool,
    unread: bool,
    can_hover: bool,
) {
    const CHEV_X: f32 = 4.0;
    const CHEV_SIZE: f32 = 12.0;
    const CHEV_GAP: f32 = 6.0;
    let title_offset = CHEV_X + CHEV_SIZE + CHEV_GAP;
    let x = row.x + title_offset;
    let cy = row.y + row.h * 0.5;
    if scene.motion(&format!("team:group:{id}")).hover > 0.0 || open || !can_hover {
        scene.icon(
            if open {
                IconId::ChevDown
            } else {
                IconId::ChevRight
            },
            Rect::new(row.x + CHEV_X, cy - CHEV_SIZE * 0.5, CHEV_SIZE, CHEV_SIZE),
            pal.fg3,
            ICON_STROKE,
        );
    }
    label(
        scene,
        Rect::new(x, cy - 8.0, row.w - title_offset, 16.0),
        title,
        pal.fg3,
        TypeRole::Meta.metrics().size,
        false,
        true,
    );
    let count_x = x + measure.measure_width(title, TypeRole::Meta.metrics().size, false, FontWeight::Medium) + 8.0;
    let count = count.to_string();
    label(
        scene,
        Rect::new(count_x, cy - 8.0, 32.0, 16.0),
        &count,
        pal.fg3,
        TypeRole::Meta.metrics().size,
        true,
        false,
    );
    if unread {
        let dot_x = count_x + measure.measure_width(&count, TypeRole::Meta.metrics().size, true, FontWeight::Regular) + 6.0;
        scene.fill_rect(Rect::new(dot_x, cy - 3.0, 6.0, 6.0), pal.fg2, crate::tokens::capsule_radius(6.0));
    }
    hit(scene, row, "team:group", id);
}

#[allow(clippy::too_many_arguments)]
fn action_icon(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    rect: Rect,
    icon: IconId,
    action: &str,
    uid: &str,
    text: &str,
) {
    crate::ui::icon_button(scene, pal, rect, crate::ui::ButtonKind::Ghost.style(), icon,
        crate::ui::ButtonHit { target: Some(rect), ..crate::ui::ButtonHit::new(action, uid) }, (text, None));
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn preview_header(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    team: &TeamState,
    uid: &str,
    body: Rect,
    touch: bool,
    now_ms: u64,
) -> f32 {
    let Some(card) = build_agent(team, uid, None) else {
        return body.y;
    };
    let retired = card.shape == MemberShape::Retired;
    let narrow = body.w < 480.0;
    let title = Rect::new(body.x, body.y, body.w, pointer_size(34.0, touch));
    let center = title.y + title.h * 0.5;
    let back_size = pointer_size(28.0, touch);
    let pad_x = crate::inspector::HEADER_PAD_X;
    action_icon(
        scene,
        pal,
        Rect::new(title.x + pad_x, center - back_size * 0.5, back_size, back_size),
        IconId::ChevLeft,
        "inspector:tab",
        "team",
        "Team",
    );
    let mut rx = title.right() - pad_x;
    let can_message = !retired && !team.snapshot.archived;
    if can_message {
        let message_btn = crate::ui::ButtonSpec::new(crate::ui::ButtonKind::Secondary.style(), "Message");
        let width = message_btn.width(measure).ceil();
        rx -= width;
        let target = Rect::new(rx, title.y, width, title.h);
        let face = Rect::new(rx, center - 14.0, width, 28.0);
        message_btn.render(scene, pal, measure, face,
            Some(crate::ui::ButtonHit { target: Some(target), ..crate::ui::ButtonHit::new("team:message", uid) }));
    }
    let has_patch = card.has_copy && card.diff_stats.files > 0;
    let apply = match card.patch_state {
        _ if !can_message => None,
        TeamPatchState::Pending => Some(ApplyKey::Apply),
        TeamPatchState::Conflict => Some(ApplyKey::Conflict),
        _ => None,
    };
    let keys = PatchActions { apply, copy: has_patch, apply_action: "team:apply_patch", copy_action: "team:copy_patch", payload: uid };
    // A narrow header moves the patch keys to a sub-bar as tall as the inspector's.
    let subbar = narrow && has_patch;
    let subbar_h = subbar.then(|| pointer_size(40.0, touch));
    if let Some(h) = subbar_h {
        draw_apply_header_actions(scene, pal, measure, title.right() - pad_x, title.bottom() + h * 0.5, keys, touch);
    } else if apply.is_some() || has_patch {
        // Message sits a solid gap from the solid Apply key and a ghost gap from a ghost key.
        let gap = match (can_message, apply) {
            (false, _) => 0.0,
            (true, Some(ApplyKey::Apply)) => SOLID_KEY_GAP,
            (true, _) => GHOST_KEY_GAP,
        };
        rx = draw_apply_header_actions(scene, pal, measure, rx - gap, center, keys, touch);
    }
    if can_message && !card.is_lead {
        let size = pointer_size(28.0, touch);
        rx -= GHOST_KEY_GAP + size;
        let retire = Rect::new(rx, center - size * 0.5, size, size);
        if team
            .snapshot
            .members
            .iter()
            .any(|m| m.session == uid && m.run.is_some())
        {
            scene.icon(
                IconId::Logout,
                Rect::new(retire.x + (size - 16.0) * 0.5, center - 8.0, 16.0, 16.0),
                pal.fg2.faded(0.4),
                ICON_STROKE,
            );
            inert_with_tooltip(
                scene,
                retire,
                "team:retire_running",
                "team:delivery",
                "Running",
            );
        } else {
            action_icon(
                scene,
                pal,
                retire,
                IconId::Logout,
                "team:retire",
                uid,
                "Retire",
            );
        }
    }
    const PREVIEW_BACK_GAP: f32 = 8.0;
    const PREVIEW_SHAPE_GAP: f32 = 6.0;
    const PREVIEW_SHAPE_SIZE: f32 = 12.0;
    const PREVIEW_SHAPE_MIN_PAD: f32 = 2.0;
    let name_x = title.x + pad_x + back_size + PREVIEW_BACK_GAP;
    let name_w = (rx - name_x - (PREVIEW_SHAPE_GAP + PREVIEW_SHAPE_SIZE + PREVIEW_SHAPE_MIN_PAD)).max(20.0);
    let name = truncate_end(measure, &card.name, TypeRole::Ui.metrics().size, false, FontWeight::Medium, name_w);
    label(
        scene,
        Rect::new(name_x, center - 9.0, name_w, 18.0),
        &name,
        pal.fg1,
        TypeRole::Ui.metrics().size,
        false,
        true,
    );
    shape(
        scene,
        pal,
        card.shape,
        name_x + measure.measure_width(&name, TypeRole::Ui.metrics().size, false, FontWeight::Medium) + PREVIEW_SHAPE_GAP,
        center - PREVIEW_SHAPE_SIZE * 0.5,
        now_ms,
    );
    let edge = title.bottom() - crate::tokens::HAIRLINE;
    scene.line(title.x, edge, title.right(), edge, pal.line, crate::tokens::HAIRLINE);
    if let Some(h) = subbar_h {
        let edge = title.bottom() + h - crate::tokens::HAIRLINE;
        scene.line(title.x, edge, title.right(), edge, pal.line, crate::tokens::HAIRLINE);
    }
    let top = title.bottom() + subbar_h.unwrap_or(0.0);
    let speed = team.snapshot.members.iter().find(|m| m.session == uid).and_then(|m| m.speed);
    speed.map_or(top, |speed| member_speed(scene, pal, speed, Rect::new(body.x, top, body.w, MEMBER_SPEED_H)))
}

/// Space above the speed rows and between the rows and the separator under them.
const SPEED_PAD_Y: f32 = 8.0;
/// Space between the two speed rows.
const SPEED_ROW_GAP: f32 = 2.0;
/// Space between the separator and the block bottom. The control row below keeps 4 px above
/// its control, so the separator sits `SPEED_PAD_Y` from the content on both sides.
const SPEED_SEP_BELOW: f32 = 4.0;
/// Height of a member's `Prefill` and `Decode` rows under the detail header.
const MEMBER_SPEED_H: f32 = SPEED_PAD_Y * 2.0 + TypeRole::Meta.metrics().line_height * 2.0 + SPEED_ROW_GAP + SPEED_SEP_BELOW;

/// The member's token weighted `Prefill` and `Decode` rates over all of its model calls, with
/// the same cells as the context popover's `Session` column. Returns the bottom.
fn member_speed(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    speed: vf_harness_proto::session::SpeedTotals,
    r: Rect,
) -> f32 {
    let label_tm = TypeRole::Meta.metrics();
    let meta_tm = TypeRole::mono_meta();
    let cells = crate::deck_popovers::speed_cells(Some(speed));
    let content = crate::inspector::content_rect(r);
    for (row, (label, value)) in ["Prefill", "Decode"].iter().zip(&cells).enumerate() {
        let y = r.y + SPEED_PAD_Y + (label_tm.line_height + SPEED_ROW_GAP) * row as f32;
        let line = Rect::new(content.x, y, content.w, label_tm.line_height);
        crate::ui::label_in(scene, line, *label, pal.fg3, label_tm, FontWeight::Regular, TextAlign::Left);
        let fg = if value == crate::deck_popovers::NO_SPEED { pal.fg3 } else { pal.fg1 };
        crate::ui::label_in(scene, line, value.as_str(), fg, meta_tm, FontWeight::Regular, TextAlign::Right);
    }
    // `menu_separator` takes the top of its band: 4 px, the 1 px line, then 4 px.
    let line_y = r.bottom() - SPEED_SEP_BELOW;
    let band_y = line_y - (crate::menu::MENU_SEP_H - 1.0) * 0.5;
    crate::menu::menu_separator(scene, pal, Rect::new(r.x + 8.0, r.y, r.w - 16.0, r.h), band_y);
    r.bottom()
}

/// Team Changes content top. Each 28 px member head keeps 4 px above its name.
const CHANGES_PAD_TOP: f32 = 8.0;

pub(crate) fn changes(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    team: &TeamState,
    body: Rect,
    scroll: f32,
) -> RightStageMetrics {
    let content = crate::inspector::content_rect(body);
    let start = body.y + CHANGES_PAD_TOP - scroll;
    let mut y = start;
    for member in &team.snapshot.members {
        let mut files = team
            .snapshot
            .changes
            .iter()
            .filter(|file| file.session.as_deref() == Some(&member.session))
            .peekable();
        if files.peek().is_none() {
            continue;
        }
        let Some(card) = build_agent(team, &member.session, None) else {
            continue;
        };
        const MEMBER_HEAD_H: f32 = 28.0;
        const MEMBER_HEAD_TEXT_H: f32 = 20.0;
        let head_y = y + (MEMBER_HEAD_H - MEMBER_HEAD_TEXT_H) * 0.5;
        label(
            scene,
            Rect::new(content.x, head_y, body.w - 116.0, MEMBER_HEAD_TEXT_H),
            &card.name,
            pal.fg1,
            TypeRole::Ui.metrics().size,
            false,
            true,
        );
        stats(scene, pal, measure, &card, content.right(), head_y);
        y += MEMBER_HEAD_H;
        const FILE_ICON_X: f32 = 6.0;
        const FILE_ICON_W: f32 = 14.0;
        const FILE_ICON_GAP: f32 = 6.0;
        const FILE_PAD_R: f32 = 4.0;
        let path_offset = FILE_ICON_X + FILE_ICON_W + FILE_ICON_GAP;
        for file in files {
            let row = Rect::new(body.x + 12.0, y, body.w - 24.0, 30.0);
            scene.icon(
                IconId::File,
                Rect::new(row.x + FILE_ICON_X, y + (row.h - FILE_ICON_W) * 0.5, FILE_ICON_W, FILE_ICON_W),
                pal.fg2,
                ICON_STROKE,
            );
            let path_max_w = row.w - path_offset - FILE_PAD_R;
            let path = truncate_end(measure, &file.path, TypeRole::Mono.metrics().size, true, FontWeight::Regular, path_max_w);
            label(
                scene,
                Rect::new(row.x + path_offset, y + 6.0, path_max_w, 18.0),
                &path,
                pal.fg2,
                TypeRole::Mono.metrics().size,
                true,
                false,
            );
            hit(scene, row, "team:peek", &member.session);
            y += row.h;
        }
    }
    RightStageMetrics {
        max_scroll_y: (if y > start { crate::inspector::card_list_height(start, y, CHANGES_PAD_TOP) - body.h } else { 0.0 }).max(0.0),
        viewport_h: body.h,
        ..Default::default()
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn confirmation(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    viewport: Rect,
    retire: Option<&crate::app::RetireMember>,
    archive: Option<&crate::app::ArchiveTeam>,
    keys: crate::ui::Keycaps,
    coarse: bool,
    plates: &mut crate::ui::surface::Plates,
) {
    use crate::ui::dialog::{ConfirmFooter, ConfirmLayout, ConfirmWidth, draw_lines, wrapped};
    use crate::ui::{ButtonHit, ButtonKind, ButtonSpec, ButtonTrailing};
    let (title, message) = if let Some(retire) = retire {
        let count = retire.files;
        let noun = if count == 1 { "file" } else { "files" };
        let verb = if count == 1 { "is" } else { "are" };
        let explanation = if retire.conflict {
            let verb = if count == 1 { "overlaps" } else { "overlap" };
            format!("{count} {noun} {verb} another member's changes.")
        } else {
            format!("{count} {noun} {verb} not applied.")
        };
        (
            format!("Retire {}?", retire.name),
            retire.error.clone().unwrap_or(explanation),
        )
    } else if let Some(archive) = archive {
        let mut clauses = Vec::new();
        if !archive.targets.is_empty() {
            let count = archive.targets.len();
            let noun = if count == 1 { "member" } else { "members" };
            clauses.push(format!("Stops {count} running {noun}."));
        }
        if archive.files > 0 {
            let noun = if archive.files == 1 { "file" } else { "files" };
            clauses.push(format!("Discards {} unapplied {noun}.", archive.files));
        }
        ("Archive team?".to_owned(), clauses.join(" "))
    } else {
        return;
    };
    let previous = scene.layer();
    scene.set_layer(LayerId::Overlay);
    block_hits(scene, viewport, "dialog:surface");
    let width = if retire.is_some() { ConfirmWidth::Wide } else { ConfirmWidth::Compact }.px(viewport.w);
    let column = ConfirmLayout::column(width);
    let spec = |kind: ButtonKind, enabled: bool, text| ButtonSpec::new(kind.style().disabled(!enabled), text);
    let cap = keys.chord("Mod+Enter");
    let cancel = spec(ButtonKind::Secondary, true, "Cancel");
    let mut buttons = vec![(cancel, ButtonHit::new("team:confirm_cancel", ""))];
    if let Some(retire) = retire {
        let discard = spec(ButtonKind::Secondary, !retire.pending, "Discard and retire");
        let apply = spec(ButtonKind::Primary, !retire.conflict && !retire.pending, "Apply and retire");
        let keyed = apply.trailing(ButtonTrailing::Keycap(&cap));
        let widths = [cancel.width(measure), discard.width(measure), keyed.width(measure)];
        let apply = if !keys.hide_shortcuts && ConfirmFooter::fits(&widths, column) { keyed } else { apply };
        buttons.push((discard, ButtonHit::new("team:retire_discard", "")));
        buttons.push((apply, ButtonHit::new("team:retire_apply", "")));
    } else if let Some(archive) = archive {
        let text = if archive.files > 0 { "Discard and archive" } else { "Archive" };
        buttons.push((spec(ButtonKind::Reversed, true, text), ButtonHit::new("team:archive_confirm", "")));
    }
    let footer = ConfirmFooter::new(buttons.iter().map(|(spec, _)| spec.width(measure)).collect(), column, coarse);
    let lines = wrapped(measure, &message, TypeRole::Ui, column);
    let body_h = lines.len() as f32 * TypeRole::Ui.metrics().line_height;
    let layout = ConfirmLayout::new(viewport, width, body_h, &footer);
    crate::ui::surface::dialog_shell(scene, pal, layout.card, plates);
    layout.title(scene, &title, pal.fg1);
    draw_lines(scene, layout.x, layout.body_y, layout.w, &lines, pal.fg2, TypeRole::Ui);
    crate::ui::dialog::render_footer(scene, pal, measure, &layout, &footer, buttons);
    scene.set_layer(previous);
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::scene::DrawCommand;
    use vf_gpui::text::CachedTextMeasurer;
    use vf_gpui::theme::ThemeMode;

    fn sample_team() -> TeamState {
        let raw = include_str!("../../../fixtures/team/retired-and-answered.json");
        let snapshot: crate::app::team::TeamSnapshot = serde_json::from_str(raw).expect("team fixture");
        TeamState::new(snapshot)
    }

    #[test]
    fn preview_header_and_team_changes_align_to_insets() {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let measure = CachedTextMeasurer::default();
        let team = sample_team();
        let body = Rect::new(1000.0, 40.0, 440.0, 860.0);

        let mut head_scene = SceneBuilder::new(1440.0, 900.0, 2.0);
        preview_header(&mut head_scene, &pal, &measure, &team, "s-writer", body, false, 0);
        let head_frame = head_scene.finish();
        let back_x = head_frame.hit_regions.iter()
            .find(|h| h.action == "inspector:tab" && h.payload == "team")
            .expect("back hit")
            .rect
            .x;
        assert_eq!(back_x, body.x + 8.0);
        let name_x = head_frame.commands.iter().find_map(|c| match c {
            DrawCommand::Text { x, text, .. } if text == "writer" => Some(*x),
            _ => None,
        });
        assert_eq!(name_x, Some(body.x + 8.0 + 28.0 + 8.0));

        let mut changes_scene = SceneBuilder::new(1440.0, 900.0, 2.0);
        changes(&mut changes_scene, &pal, &measure, &team, body, 0.0);
        let changes_frame = changes_scene.finish();
        let member_x = changes_frame.commands.iter().find_map(|c| match c {
            DrawCommand::Text { x, text, .. } if text == "writer" => Some(*x),
            _ => None,
        });
        assert_eq!(member_x, Some(body.x + 16.0));
        let stat_x = changes_frame.commands.iter().find_map(|c| match c {
            DrawCommand::Text { x, text, .. } if text == "+2" => Some(*x),
            _ => None,
        }).expect("+2 stat");
        let stat_w = measure.measure_width("+2", TypeRole::Meta.metrics().size, true, FontWeight::Regular);
        assert!(
            ((stat_x + stat_w) - (body.right() - 16.0)).abs() <= 0.5,
            "stat_x={stat_x} stat_w={stat_w} expected_right={}",
            body.right() - 16.0
        );
    }

    #[test]
    fn preview_header_key_gaps_and_targets() {
        use crate::inspector::tests::key_gaps;
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let measure = CachedTextMeasurer::default();
        let title = (40.0, 40.0 + 34.0);
        let sub = (title.1, title.1 + 40.0);
        let touch_title = (40.0, 40.0 + 44.0);
        let header: &[&str] = &["team:message", "team:apply_patch", "team:copy_patch", "team:retire"];
        let cases: [(&str, TeamPatchState, f32, bool, &[(&[&str], (f32, f32), &[f32])]); 7] = [
            ("pending", TeamPatchState::Pending, 520.0, false, &[(header, title, &[8.0, 8.0, 4.0, 4.0])]),
            ("conflict", TeamPatchState::Conflict, 520.0, false, &[(header, title, &[8.0, 4.0, 4.0, 4.0])]),
            ("touch pending", TeamPatchState::Pending, 520.0, true, &[(header, touch_title, &[8.0, 8.0, 4.0, 4.0])]),
            ("touch conflict", TeamPatchState::Conflict, 520.0, true, &[(header, touch_title, &[8.0, 4.0, 4.0, 4.0])]),
            ("clean", TeamPatchState::Clean, 520.0, false,
                &[(&["team:message", "team:copy_patch", "team:retire"], title, &[8.0, 4.0, 4.0])]),
            ("drawer pending", TeamPatchState::Pending, 440.0, false, &[
                (&["team:message", "team:retire"], title, &[8.0, 4.0]),
                (&["team:apply_patch", "team:copy_patch"], sub, &[8.0, 4.0]),
            ]),
            ("drawer conflict", TeamPatchState::Conflict, 440.0, false, &[
                (&["team:message", "team:retire"], title, &[8.0, 4.0]),
                (&["team:apply_patch", "team:copy_patch"], sub, &[8.0, 4.0]),
            ]),
        ];
        for (name, state, width, touch, rows) in cases {
            let mut team = sample_team();
            team.snapshot.members.iter_mut().find(|m| m.session == "s-writer").unwrap().patch_state = state;
            let body = Rect::new(1440.0 - width, 40.0, width, 860.0);
            let mut scene = SceneBuilder::new(1440.0, 900.0, 2.0);
            preview_header(&mut scene, &pal, &measure, &team, "s-writer", body, touch, 0);
            let frame = scene.finish();
            for (actions, band, gaps) in rows {
                assert_eq!(key_gaps(&frame.hit_regions, actions, body.right(), *band), *gaps, "{name}");
            }
            let retire_x = frame.hit_regions.iter().find(|h| h.action == "team:retire").unwrap().rect.x;
            let name_right = frame.commands.iter().find_map(|c| match c {
                DrawCommand::Text { x, text, .. } if text == "writer" => {
                    Some(*x + measure.measure_width(text, TypeRole::Ui.metrics().size, false, FontWeight::Medium))
                }
                _ => None,
            }).expect("member name");
            assert!(name_right < retire_x, "{name}: name ends at {name_right}, retire starts at {retire_x}");
        }
    }

    #[test]
    fn preview_header_keys_take_touch_targets() {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let measure = CachedTextMeasurer::default();
        for (state, width) in [(TeamPatchState::Pending, 520.0), (TeamPatchState::Conflict, 520.0), (TeamPatchState::Pending, 390.0)] {
            let mut team = sample_team();
            team.snapshot.members.iter_mut().find(|m| m.session == "s-writer").unwrap().patch_state = state;
            let body = Rect::new(0.0, 44.0, width, 800.0);
            let mut scene = SceneBuilder::new(width, 844.0, 2.0);
            preview_header(&mut scene, &pal, &measure, &team, "s-writer", body, true, 0);
            let frame = scene.finish();
            for action in ["team:message", "team:apply_patch", "team:copy_patch", "team:retire"] {
                let hit = frame.hit_regions.iter().find(|h| h.action == action).unwrap_or_else(|| panic!("{action}"));
                assert!(hit.rect.w >= 44.0 && hit.rect.h >= 44.0, "{state:?} {width}: {action} target {:?}", hit.rect);
            }
        }
    }

    #[test]
    fn member_row_centers_desktop_lines_and_keeps_touch_row_unchanged() {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let measure = CachedTextMeasurer::default();
        let mut team = sample_team();
        team.activity_open = true;
        let cards: Vec<_> = team.snapshot.members.iter()
            .filter(|m| m.status != "exited")
            .filter_map(|m| build_agent(&team, &m.session, None))
            .collect();
        let body = Rect::new(1000.0, 40.0, 440.0, 860.0);

        let mut desktop = SceneBuilder::new(1440.0, 900.0, 2.0);
        render(&mut desktop, &pal, &measure, &team, &cards, body, 0.0, false, true, 0, 0, 0);
        let desktop_frame = desktop.finish();
        let writer_y = desktop_frame.commands.iter().find_map(|c| match c {
            DrawCommand::Text { y, text, .. } if text == "writer" => Some(*y),
            _ => None,
        }).expect("writer desktop title");
        let writer_row_y = desktop_frame.hit_regions.iter()
            .find(|h| h.action == "team:peek" && h.payload == "s-writer")
            .expect("writer hit")
            .rect
            .y;
        assert_eq!(writer_y, writer_row_y + 6.0);
        let stat_x = desktop_frame.commands.iter().find_map(|c| match c {
            DrawCommand::Text { x, text, .. } if text == "+2" => Some(*x),
            _ => None,
        }).expect("+2 desktop stat");
        let stat_w = measure.measure_width("+2", TypeRole::Meta.metrics().size, true, FontWeight::Regular);
        assert!(
            ((stat_x + stat_w) - (body.right() - 16.0)).abs() <= 0.5,
            "stat_x={stat_x} stat_w={stat_w} expected_right={}",
            body.right() - 16.0
        );
        let expected_time = format_clock(team.snapshot.activity[0].created_ms.max(0) as u64);
        let time_right = desktop_frame.commands.iter().find_map(|c| match c {
            DrawCommand::Text { x, text, align: TextAlign::Right, .. } if *text == expected_time => Some(*x),
            _ => None,
        }).expect("right-aligned activity timestamp");
        assert!(
            (time_right - (stat_x + stat_w)).abs() <= 0.5,
            "activity time right {time_right} must match member stats right {}",
            stat_x + stat_w
        );

        let mut touch_scene = SceneBuilder::new(390.0, 844.0, 2.0);
        let narrow_body = Rect::new(0.0, 44.0, 390.0, 800.0);
        render(&mut touch_scene, &pal, &measure, &team, &cards, narrow_body, 0.0, true, false, 0, 0, 0);
        let touch_frame = touch_scene.finish();
        let touch_writer_y = touch_frame.commands.iter().find_map(|c| match c {
            DrawCommand::Text { y, text, .. } if text == "writer" => Some(*y),
            _ => None,
        }).expect("writer touch title");
        let touch_row_y = touch_frame.hit_regions.iter()
            .find(|h| h.action == "team:peek" && h.payload == "s-writer")
            .expect("writer touch hit")
            .rect
            .y;
        assert_eq!(touch_writer_y, touch_row_y + 7.0);
    }

    #[test]
    fn member_speed_rows_sit_eight_from_the_header_and_the_separator() {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let r = Rect::new(1000.0, 100.0, 440.0, MEMBER_SPEED_H);
        let speed = vf_harness_proto::session::SpeedTotals { prefill_tokens: 4_000, prefill_ms: 2_000, decode_tokens: 300, decode_ms: 6_000 };
        let mut scene = SceneBuilder::new(1440.0, 900.0, 2.0);
        let bottom = member_speed(&mut scene, &pal, speed, r);
        let frame = scene.finish();
        let row = |name: &str| frame.commands.iter().find_map(|c| match c {
            DrawCommand::Text { y, text, line_height, .. } if text == name => Some((*y, *y + *line_height)),
            _ => None,
        }).unwrap_or_else(|| panic!("{name} row"));
        // The top edge of the drawn hairline, which snaps to the device grid.
        let separator = frame.commands.iter().find_map(|c| match c {
            DrawCommand::Line { y1, y2, width, .. } if y1 == y2 => Some(*y1 - *width * 0.5),
            _ => None,
        }).expect("separator");
        let (prefill, decode) = (row("Prefill"), row("Decode"));
        let gaps = [
            ("header to rows", prefill.0 - r.y, 8.0),
            ("between rows", decode.0 - prefill.1, 2.0),
            ("rows to separator", separator - decode.1, 8.0),
            ("separator to block bottom", r.bottom() - separator, 4.0),
            ("block height", bottom - r.y, 54.0),
        ];
        for (name, got, want) in gaps {
            assert!((got - want).abs() < 0.01, "{name}: {got}, want {want}");
        }
    }

    #[test]
    fn team_changes_leave_sixteen_under_the_last_file_at_full_scroll() {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let measure = CachedTextMeasurer::default();
        let team = sample_team();
        let body = Rect::new(1000.0, 40.0, 440.0, 40.0);
        let mut scene = SceneBuilder::new(1440.0, 900.0, 2.0);
        let metrics = changes(&mut scene, &pal, &measure, &team, body, 0.0);
        let frame = scene.finish();
        let last = frame.hit_regions.iter().filter(|h| h.action == "team:peek")
            .map(|h| h.rect.bottom()).fold(f32::MIN, f32::max);
        assert!(metrics.max_scroll_y > 0.0, "list must scroll");
        let gap = body.bottom() - (last - metrics.max_scroll_y);
        assert!((gap - 16.0).abs() < 0.01, "gap under the last file: {gap}");
    }
}
