use std::collections::BTreeSet;

use crate::ui::button::{button, ButtonHit, ButtonKind};
use serde_json::Value;
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::selection::SpanBreak;
use vf_gpui::text::{TextMeasurer, wrap_text_lines_with_breaks};

use crate::app::team::{TeamMainEntry, TeamState};
use crate::state::ClientState;
use crate::stream::{StreamCard, StreamFold, StreamLayout, StreamTurn, ToolStatus, TurnBlock};
use crate::tokens::{
    PROSE_MAX_W, Palette2026, RectExt, TypeRole, truncate_end,
};
use crate::ui::{format_clock, hit, hit_with_tooltip};
use vf_harness_proto::team::{TeamDiffStats, TeamPostView};

pub(crate) fn label(
    scene: &mut SceneBuilder,
    rect: Rect,
    text: &str,
    color: vf_gpui::theme::Color,
    size: f32,
    mono: bool,
    medium: bool,
) {
    scene.text(
        rect.x,
        rect.y,
        text,
        color,
        size,
        rect.h,
        mono,
        if medium {
            FontWeight::Medium
        } else {
            FontWeight::Regular
        },
        false,
        Some(rect.w.max(0.0)),
    );
}

enum FeedRow<'a> {
    Entry(&'a TeamMainEntry),
    Lead { turn: Box<StreamTurn>, post: Option<i64> },
}

fn entry_time(entry: &TeamMainEntry) -> i64 {
    match entry {
        TeamMainEntry::Post(post) => post.created_ms,
        TeamMainEntry::Run { at_ms, .. } => *at_ms,
    }
}

fn block_node(block: &TurnBlock) -> Option<i64> {
    match block {
        TurnBlock::Thought { node_id, .. } | TurnBlock::Summary { node_id, .. } => Some(*node_id),
        TurnBlock::Tool(step) => Some(step.node_id),
        TurnBlock::Card(StreamCard::Command { call_node_id, .. }) => Some(*call_node_id),
        _ => None,
    }.filter(|&id| id > 0)
}

fn continuation_id(node: i64, begin: usize) -> i64 {
    i64::MIN.saturating_add(node.saturating_mul(1_024)).saturating_add(begin as i64)
}

fn keep_lead_step(
    block: &mut TurnBlock,
    team: &TeamState,
    lead: &ClientState,
    public_posts: &BTreeSet<i64>,
) -> bool {
    let TurnBlock::Tool(step) = block else { return true };
    if step.tool != "send" {
        return true;
    }
    if let Ok(receipt) = serde_json::from_str::<Value>(&step.output)
        && let Some(message) = receipt.get("message").and_then(Value::as_i64)
    {
        if step.status == ToolStatus::Done {
            if public_posts.contains(&message) {
                return false;
            }
            step.output.clear();
        } else if let Some(deliveries) = receipt.get("deliveries").and_then(Value::as_array) {
            step.output = deliveries.iter().filter_map(|delivery| delivery.get("reason")?.as_str())
                .collect::<Vec<_>>().join("\n");
        }
    }
    let args = lead.execs.get(&step.node_id).and_then(|exec| exec.record.final_args.as_ref())
        .filter(|args| !args.is_null())
        .or_else(|| lead.nodes.get(&step.node_id)?.meta.as_ref()?.get("args"));
    let first_line = |key| args.and_then(|args| args.get(key)).and_then(Value::as_str)
        .and_then(|text| text.lines().next()).unwrap_or_default();
    let recipient = team.recipient_label(first_line("to"));
    let body = first_line("body");
    step.summary = match (recipient.as_str(), body) {
        ("", body) => body.to_owned(),
        (recipient, "") => recipient.to_owned(),
        (recipient, body) => format!("@{recipient} {body}"),
    };
    true
}

fn weave<'a>(team: &'a TeamState, lead: &ClientState, wall_ms: u64) -> Vec<FeedRow<'a>> {
    let mut rows = Vec::new();
    let mut entries = team.snapshot.main.iter().enumerate().peekable();
    let post_positions: std::collections::BTreeMap<_, _> = team.snapshot.main.iter()
        .enumerate()
        .filter_map(|(i, entry)| match entry {
            TeamMainEntry::Post(post) if post.from.is_none() => Some((post.message, i)),
            _ => None,
        }).collect();
    let public_posts = team.snapshot.main.iter().filter_map(|entry| match entry {
        TeamMainEntry::Post(post) if post.to == "user" && post.from.as_deref() == Some(team.snapshot.lead.as_str()) =>
            Some(post.message),
        _ => None,
    }).collect();
    let turns = if lead.matches_session(&team.snapshot.lead) {
        crate::bridge::build_stream_turns(lead, wall_ms)
    } else {
        Vec::new()
    };
    for mut turn in turns {
        let mut ends = std::mem::take(&mut turn.ends_ms).into_iter();
        let completed = ends.as_slice().iter().copied().max();
        turn.blocks.retain_mut(|block| {
            let end = ends.next();
            let keep = keep_lead_step(block, team, lead, &public_posts);
            if keep {
                turn.ends_ms.extend(end);
            }
            keep
        });
        if turn.receipt.is_some()
            && let Some(completed) = completed
            && turn.ends_ms.iter().all(|end| *end < completed)
        {
            turn.ends_ms.push(completed);
        }
        let message = lead.nodes.get(&turn.node_id).and_then(|node| node.meta.as_ref())
            .and_then(|meta| meta.get("message"))
            .and_then(serde_json::Value::as_i64);
        let position = message.and_then(|id| post_positions.get(&id).copied());
        let mut post = None;
        turn.hide_prompt = true;
        while let Some(&(i, entry)) = entries.peek() {
            if position.map_or(entry_time(entry) > turn.start_ms, |matched| i > matched) {
                break;
            }
            entries.next();
            if Some(i) == position
                && let TeamMainEntry::Post(published) = entry
                && published.reply_to.is_none()
                && !published.to.contains(',')
                && (published.to == "lead" || published.to == team.snapshot.lead || team.snapshot.members.len() == 1)
            {
                // The team post owns the prompt text. Its branch node supplies geometry and steps.
                post = Some(published.message);
                turn.prompt.clone_from(&published.body);
                turn.hide_prompt = false;
            } else {
                rows.push(FeedRow::Entry(entry));
            }
        }

        // Place a tool at its call and a receipt at completion. A post can arrive
        // while the tool is still working.
        let mut begin = 0;
        let mut step_time = turn.start_ms;
        let blocks = turn.blocks.len();
        for end in 0..(blocks + usize::from(turn.receipt.is_some())) {
            let completed_at = turn.ends_ms.get(end).copied()
                .or_else(|| turn.ends_ms.iter().copied().max()).unwrap_or(0);
            let stamp = turn.blocks.get(end).and_then(block_node).and_then(|id| lead.nodes.get(&id))
                .map_or(completed_at, |node| node.created_ms);
            step_time = step_time.max(if stamp == 0 { wall_ms as i64 } else { stamp });
            if !entries.peek().is_some_and(|(_, entry)| entry_time(entry) < step_time) {
                continue;
            }
            if begin < end || (!turn.hide_prompt && begin == 0) {
                let mut prefix = turn.clone();
                prefix.blocks = turn.blocks[begin..end].to_vec();
                prefix.ends_ms = Vec::new();
                prefix.receipt = None;
                prefix.is_live = false;
                if begin != 0 { prefix.node_id = continuation_id(turn.node_id, begin); }
                if prefix.hide_prompt { prefix.prompt.clear(); }
                rows.push(FeedRow::Lead { turn: Box::new(prefix), post: post.take() });
            }
            turn.hide_prompt = true;
            begin = end;
            while entries.peek().is_some_and(|(_, entry)| entry_time(entry) < step_time) {
                rows.push(FeedRow::Entry(entries.next().unwrap().1));
            }
        }
        if begin < blocks || !turn.hide_prompt || turn.receipt.is_some() {
            if turn.hide_prompt { turn.prompt.clear(); }
            if begin != 0 {
                turn.blocks.drain(..begin);
                turn.node_id = continuation_id(turn.node_id, begin);
            }
            rows.push(FeedRow::Lead { turn: Box::new(turn), post });
        }
    }
    rows.extend(entries.map(|(_, entry)| FeedRow::Entry(entry)));
    rows
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    team: &mut TeamState,
    lead: &ClientState,
    fold: &mut StreamFold,
    stage: Rect,
    scroll_y: f32,
    strip_scroll: f32,
    now_ms: u64,
    wall_ms: i64,
    clock_offset_ms: i64,
    narrow: bool,
    bottom_pad: f32,
    selected_member: Option<&str>,
    selection: bool,
    tops: &mut Vec<(i64, f32)>,
    pending_brief: Option<&str>,
    reduced_motion: bool,
    anchoring: bool,
) -> StreamLayout {
    let (x, width) = crate::team_strip::axis_bounds(stage, narrow);
    scene.push_clip(Rect::new(
        stage.x,
        stage.y,
        stage.w,
        (stage.h - bottom_pad + 28.0).max(0.0),
    ));
    if selection {
        scene.begin_selectable_text();
    }
    let previous_tops = std::mem::take(tops);
    let previous_scroll_y = std::mem::replace(&mut team.previous_scroll_y, scroll_y);
    let anchor = if anchoring {
        previous_tops
            .iter()
            .find(|(_, y)| *y >= stage.y + 38.0)
            .copied()
    } else {
        None
    };
    let mut start = stage.y + 16.0 - scroll_y;
    let cards = crate::bridge::build_bento_agents(team, selected_member);
    let mut y = crate::team_strip::render_bento_strip(
        scene,
        pal,
        measure,
        &cards,
        x,
        start,
        width,
        if reduced_motion { 0 } else { now_ms },
        narrow,
        strip_scroll,
        wall_ms,
    );
    let sticky = !cards.is_empty() && y - 18.0 <= stage.y;
    if team.sticky_shown != sticky {
        team.sticky_shown = sticky;
        team.sticky_started_ms = Some(now_ms);
    }
    let mut scroll_delta = 0.0_f32;
    let mut question_in_view = None;
    let latest_question = team.latest_question();
    if let Some(brief) = pending_brief {
        scene.set_selectable_owner(i64::MIN, 0);
        y = human_post(scene, pal, measure, x, y, width, brief, &[], "", narrow);
    }
    let rows = weave(team, lead, wall_ms.max(0) as u64);
    let latest_lead = rows.iter().rposition(|row| matches!(row, FeedRow::Lead { .. }));
    let mut after_lead = false;
    let mut previous: Option<&TeamPostView> = None;
    for (index, row) in rows.into_iter().enumerate() {
        let entry = match row {
            FeedRow::Entry(entry) => entry,
            FeedRow::Lead { turn, post } => {
                if index > 0 && !after_lead { y += 14.0; }
                if let Some(id) = post {
                    tops.push((id, y));
                }
                let first_hit = scene.hit_count();
                let historical = Some(index) != latest_lead;
                let receipt_in = if historical { fold.receipt_in.take() } else { None };
                let layout = crate::stream::render_work_stream(scene, pal, measure, stage,
                    stage.y + 16.0 - y, std::slice::from_ref(turn.as_ref()), None, None,
                    fold, &mut Vec::new(), now_ms, narrow, 0.0, false, true,
                    crate::ui::Keycaps::new(false), false, None);
                if historical { fold.receipt_in = receipt_in; }
                scene.retain_hits_from(first_hit, |hit| matches!(hit.action.as_str(),
                    "turn:toggle_step" | "turn:toggle_work" | "viewer:open"
                    | "prose:link" | "prose:copy_code" | "topbar:changes"));
                y += layout.total_h;
                after_lead = true;
                previous = None;
                continue;
            }
        };
        match entry {
            TeamMainEntry::Post(post) => {
                let grouped = previous.is_some_and(|last| {
                    post.from.is_some()
                        && post.from == last.from
                        && post.created_ms.saturating_sub(last.created_ms) <= 120_000
                        && !team.can_answer(last)
                });
                if index > 0 && !after_lead {
                    y += if post.from.is_none() {
                        22.0
                    } else if grouped {
                        10.0
                    } else {
                        14.0
                    };
                }
                if let Some((id, old_y)) = anchor
                    && post.message == id
                    && previous_tops
                        .first()
                        .zip(tops.first())
                        .is_some_and(|(before, after)| before.0 == after.0)
                {
                    // Compensate for a closing question above the first visible post.
                    if team.is_collapsing(now_ms, reduced_motion) {
                        scroll_delta = (y + scroll_y) - (old_y + previous_scroll_y);
                        y -= scroll_delta;
                        start -= scroll_delta;
                        for (_, top) in tops.iter_mut() {
                            *top -= scroll_delta;
                        }
                    }
                }
                if let Some(id) = latest_question
                    && id == post.message
                {
                    question_in_view = Some((id, post.body.clone(), y));
                }
                tops.push((post.message, y));
                y = render_post(
                    scene,
                    pal,
                    measure,
                    team,
                    post,
                    x,
                    y,
                    width,
                    narrow,
                    grouped,
                    now_ms,
                    reduced_motion,
                    clock_offset_ms,
                );
                previous = Some(post);
            }
            TeamMainEntry::Run {
                member,
                status,
                at_ms,
                applied,
                diff_stats,
                ..
            } => {
                if index > 0 && !after_lead {
                    y += 14.0;
                }
                if let Some((word, icon, color)) = match status.as_str() {
                    "aborted" => Some(("stopped", IconId::Stop, pal.fg3)),
                    "failed" => Some(("failed", IconId::X, pal.red)),
                    "retired" => Some(("retired", IconId::Check, pal.fg3)),
                    _ => None,
                } {
                    let name = team.member_name(member);
                    let time = format_clock(at_ms.saturating_add(clock_offset_ms).max(0) as u64);
                    scene.icon(icon, Rect::new(x, y + 6.0, 16.0, 16.0), color, ICON_STROKE);
                    label(
                        scene,
                        Rect::new(x + 22.0, y + 5.0, width - 70.0, 18.0),
                        name,
                        pal.fg1,
                        TypeRole::Ui.metrics().size,
                        false,
                        true,
                    );
                    let state_x =
                        x + 28.0 + measure.measure_weighted(name, TypeRole::Ui.metrics().size, false, FontWeight::Medium);
                    label(
                        scene,
                        Rect::new(state_x, y + 5.0, width - (state_x - x) - 44.0, 18.0),
                        word,
                        pal.fg2,
                        TypeRole::Ui.metrics().size,
                        false,
                        false,
                    );
                    if *applied == Some(true)
                        && let Some(TeamDiffStats { added, removed, .. }) = diff_stats
                    {
                        let stats_x = state_x + measure.measure_width(word, TypeRole::Ui.metrics().size, false) + 8.0;
                        let add = format!("+{added}");
                        label(
                            scene,
                            Rect::new(stats_x, y + 5.0, width - (stats_x - x), 18.0),
                            &add,
                            pal.green,
                            TypeRole::Mono.metrics().size,
                            true,
                            false,
                        );
                        let minus_x = stats_x + measure.measure_width(&add, TypeRole::Mono.metrics().size, true) + 6.0;
                        label(
                            scene,
                            Rect::new(minus_x, y + 5.0, width - (minus_x - x), 18.0),
                            &format!("−{removed}"),
                            pal.red,
                            TypeRole::Mono.metrics().size,
                            true,
                            false,
                        );
                    }
                    label(
                        scene,
                        Rect::new(x + width - 36.0, y + 5.0, 36.0, 18.0),
                        &time,
                        pal.fg3,
                        TypeRole::Meta.metrics().size,
                        true,
                        false,
                    );
                    hit(scene, Rect::new(x, y, width, 28.0), "team:peek", member);
                    y += 28.0;
                }
                previous = None;
            }
        }
        after_lead = false;
    }
    team.previous_scroll_y += scroll_delta;
    for (_, post) in &team.pending_posts {
        y = render_post(
            scene,
            pal,
            measure,
            team,
            post,
            x,
            y + 22.0,
            width,
            narrow,
            false,
            now_ms,
            reduced_motion,
            clock_offset_ms,
        );
    }
    team.question_out_of_view = question_in_view.and_then(|(id, body, top)| {
        (top < stage.y || top > stage.bottom() - bottom_pad).then_some((id, body))
    });
    let elapsed = team
        .sticky_started_ms
        .map_or(u64::MAX, |start| now_ms.saturating_sub(start));
    let opacity = if reduced_motion {
        if sticky { 1.0 } else { 0.0 }
    } else if sticky {
        (elapsed as f32 / 160.0).min(1.0)
    } else {
        1.0 - (elapsed as f32 / 100.0).min(1.0)
    };
    let sticky_bottom = if opacity > 0.0 {
        let mut tinted = *pal;
        tinted.bg1 = pal.bg1.faded(opacity);
        tinted.fg1 = pal.fg1.faded(opacity);
        tinted.fg2 = pal.fg2.faded(opacity);
        tinted.line = pal.line.faded(opacity);
        let paint = |scene: &mut SceneBuilder| {
            crate::team_strip::render_sticky(
                scene,
                &tinted,
                measure,
                stage,
                &cards,
                narrow,
                strip_scroll,
                if reduced_motion { 0 } else { now_ms },
            )
        };
        if sticky {
            paint(scene)
        } else {
            scene.with_hits_inert(|scene| {
                paint(scene);
            });
            stage.y
        }
    } else {
        stage.y
    };
    scene.pop_clip();
    StreamLayout {
        total_h: y - start + 16.0 + bottom_pad,
        sticky: None,
        sticky_bottom,
        scroll_delta,
    }
}

#[allow(clippy::too_many_arguments)]
fn render_post(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    team: &TeamState,
    post: &TeamPostView,
    x: f32,
    y: f32,
    width: f32,
    narrow: bool,
    grouped: bool,
    now_ms: u64,
    reduced_motion: bool,
    clock_offset_ms: i64,
) -> f32 {
    let key = post.message.to_string();
    scene.set_selectable_owner(-post.message, 0);
    let hover_id = format!("team:post_hover:{key}");
    let author_id = format!("team:post_author:{key}");
    let copy_id = format!("team:post_copy:{key}");
    let hovered = [&hover_id, &author_id, &copy_id]
        .into_iter()
        .any(|id| scene.motion(id).hover > 0.0);
    let first_hit = scene.hit_count();
    scene.mark_hit_styled(&hover_id);
    scene.push_hit(vf_gpui::input::HitRegion {
        id: hover_id,
        rect: Rect::new(x, y, width, f32::MAX),
        cursor: vf_gpui::input::CursorKind::Text,
        action: "team:post_hover".to_owned(),
        payload: key.clone(),
    });
    if let Some((located, started)) = team.located_post
        && located == post.message
    {
        let elapsed = now_ms.saturating_sub(started);
        if elapsed < 400 {
            scene.fill_rect(
                Rect::new(x - 4.0, y - 3.0, width + 8.0, 28.0),
                pal.sel.faded(1.0 - elapsed as f32 / 400.0),
                crate::tokens::R_CHIP,
            );
        }
    }
    let bottom = if let Some(sender) = &post.from {
        let name = team.recipient_label(sender);
        let collapse = team.collapse_progress(post.message, now_ms, reduced_motion);
        if team.can_answer(post) || collapse.is_some() {
            let bottom = question(
                scene, pal, measure, team, post, &name, x, y, width, narrow, now_ms, collapse,
            );
            fit_post_hover(scene, first_hit, Rect::new(x, y, width, bottom - y));
            return bottom;
        }
        if !grouped {
            let icon = if *sender == team.snapshot.lead {
                IconId::Star
            } else {
                IconId::Agent
            };
            scene.icon(
                icon,
                Rect::new(x, y + 2.0, 16.0, 16.0),
                pal.fg2,
                ICON_STROKE,
            );
            label(
                scene,
                Rect::new(x + 22.0, y + 1.0, width - 65.0, 18.0),
                &name,
                pal.fg1,
                TypeRole::Ui.metrics().size,
                false,
                true,
            );
            let time_x =
                x + 30.0 + measure.measure_weighted(&name, TypeRole::Ui.metrics().size, false, FontWeight::Medium);
            if hovered {
                label(
                    scene,
                    Rect::new(time_x, y + 1.0, 40.0, 18.0),
                    &format_clock(post.created_ms.saturating_add(clock_offset_ms).max(0) as u64),
                    pal.fg3,
                    TypeRole::Meta.metrics().size,
                    true,
                    false,
                );
            }
        }
        crate::prose::render(
            scene,
            pal,
            measure,
            &post.body,
            x,
            if grouped { y } else { y + 24.0 },
            (width - if grouped && !narrow { 30.0 } else { 0.0 }).min(PROSE_MAX_W),
            None,
            crate::prose::Surface::Stream,
        )
    } else {
        let reply = post.reply_to.and_then(|id| team.question(id));
        let targets: Vec<_> = post
            .to
            .split(',')
            .map(str::trim)
            .filter(|target| !target.is_empty())
            .map(|target| {
                let external = team
                    .snapshot
                    .external_leads
                    .iter()
                    .any(|lead| lead.lead_session == target);
                (
                    format!("@{}", team.recipient_label(target)),
                    external.then_some(IconId::External),
                )
            })
            .collect();
        let targets = if matches!(post.to.trim(), "lead") || post.to.trim() == team.snapshot.lead {
            Vec::new()
        } else {
            targets
        };
        let reply_name = reply
            .and_then(|p| p.from.as_deref())
            .map(|id| team.recipient_label(id))
            .unwrap_or_default();
        let mut delivery = String::new();
        for receipt in &post.deliveries {
            let name = team.recipient_label(&receipt.to);
            let notice = match receipt.status.as_str() {
                "picked_up" | "answered" => continue,
                "refused" => match &receipt.reason {
                    Some(reason) => format!("{name} refused. {reason}"),
                    None => format!("{name} refused"),
                },
                _ => format!("Not picked up yet: {name}"),
            };
            if !delivery.is_empty() {
                delivery.push('\n');
            }
            delivery.push_str(&notice);
        }
        let bottom = human_post(
            scene,
            pal,
            measure,
            x,
            y,
            width,
            &post.body,
            &targets,
            &reply_name,
            narrow,
        );
        if let Some(reply) = reply {
            hit(
                scene,
                Rect::new(
                    x + 14.0,
                    y + 11.0,
                    (measure.measure_width(&reply_name, TypeRole::Ui.metrics().size, false) + 28.0).min(width - 34.0),
                    20.0,
                ),
                "team:post_locate",
                reply.message.to_string(),
            );
        }
        if !delivery.is_empty() {
            let refused = post.deliveries.iter().any(|d| d.status == "refused");
            let icon = if refused {
                IconId::Warning
            } else {
                IconId::Clock
            };
            let color = if refused { pal.amber } else { pal.fg3 };
            let rect = Rect::new(x + width - 21.0, y + 14.0, 12.0, 12.0);
            scene.icon(icon, rect, color, ICON_STROKE);
            crate::ui::inert_with_tooltip(
                scene,
                Rect::new(rect.x - 3.0, rect.y - 3.0, 18.0, 18.0),
                &format!("team:delivery:{key}"),
                "team:delivery",
                &delivery,
            );
        }
        bottom
    };
    if let Some(sender) = &post.from
        && !grouped
    {
        scene.mark_hit_styled(&author_id);
        scene.push_hit(vf_gpui::input::HitRegion {
            id: author_id,
            rect: Rect::new(x, y, width - 28.0, 20.0),
            cursor: vf_gpui::input::CursorKind::Pointer,
            action: "team:peek".to_owned(),
            payload: sender.clone(),
        });
    }
    if (hovered || narrow) && (!narrow || !grouped) {
        let hit_size = if narrow { 44.0 } else { 22.0 };
        let right = x + width - if post.from.is_none() { 28.0 } else { 0.0 };
        let button = Rect::new(right - 22.0, y, 22.0, 22.0);
        let hit_rect = Rect::new(right - hit_size, y, hit_size, hit_size);
        scene.icon(
            IconId::Copy,
            Rect::new(button.x + 4.0, button.y + 4.0, 14.0, 14.0),
            pal.fg3,
            ICON_STROKE,
        );
        hit_with_tooltip(scene, hit_rect, "team:post_copy", &key, "Copy", None);
    }
    fit_post_hover(scene, first_hit, Rect::new(x, y, width, bottom - y));
    bottom
}

fn fit_post_hover(scene: &mut SceneBuilder, first_hit: usize, rect: Rect) {
    scene.retain_hits_from(first_hit, |region| {
        if region.action == "team:post_hover" {
            region.rect = region.rect.intersect(rect);
        }
        region.rect.w > 0.0 && region.rect.h > 0.0
    });
}

#[allow(clippy::too_many_arguments)]
fn human_post(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    x: f32,
    y: f32,
    width: f32,
    body: &str,
    targets: &[(String, Option<IconId>)],
    reply: &str,
    narrow: bool,
) -> f32 {
    let show = if narrow || targets.len() > 2 { 1 } else { 2 };
    let tags: Vec<_> = if reply.is_empty() {
        let mut tags = targets.iter().take(show).cloned().collect::<Vec<_>>();
        if targets.len() > show {
            tags.push((format!("+{}", targets.len() - show), None));
        }
        tags
    } else {
        vec![(reply.to_owned(), Some(IconId::Reply))]
    };
    let tags: Vec<_> = tags
        .into_iter()
        .map(|(name, icon)| {
            let name = truncate_end(measure, &name, TypeRole::Ui.metrics().size, false, (width / 2.0 - 58.0).max(55.0));
            let icon_w = if icon.is_some() { 17.0 } else { 0.0 };
            let width =
                measure.measure_weighted(&name, TypeRole::Ui.metrics().size, false, FontWeight::Medium) + icon_w + 12.0;
            (name, icon, width)
        })
        .collect();
    let metrics = TypeRole::Prompt.metrics();
    let max_width = (width - 28.0).max(40.0);
    let top_width = (max_width - if narrow { 64.0 } else { 40.0 }).max(40.0);
    let tags_width: f32 = tags.iter().map(|(_, _, w)| w + 4.0).sum();
    let single_line = (top_width - tags_width) >= 75.0;
    let first_width = if single_line { top_width - tags_width } else { max_width };
    let mut lines = Vec::new();
    if let Some(first) =
        wrap_text_lines_with_breaks(measure, body, first_width, metrics.size, false).next()
    {
        let consumed = first.0.len() + first.1.len();
        lines.push(first);
        if let Some(rest) = body.get(consumed..).filter(|rest| !rest.is_empty()) {
            lines.extend(wrap_text_lines_with_breaks(
                measure,
                rest,
                max_width,
                metrics.size,
                false,
            ));
        }
    }
    let text_offset = if single_line { 0.0 } else { 25.0 };
    let h = 22.0 + text_offset + metrics.line_height * lines.len().max(1) as f32;
    scene.fill_rect(Rect::new(x, y, width, h), pal.bg2, crate::tokens::R_CARD);
    let mut tx = x + 14.0;
    for (tag, icon, w) in tags {
        let pill = Rect::new(tx, y + 12.0, w, 20.0);
        scene.fill_rect(pill, pal.sel, crate::tokens::R_CHIP);
        let reply = icon == Some(IconId::Reply);
        if let Some(icon) = icon {
            let icon_x = if reply { tx + 5.0 } else { pill.right() - 17.0 };
            scene.icon(
                icon,
                Rect::new(icon_x, y + 16.0, 12.0, 12.0),
                pal.fg2,
                ICON_STROKE,
            );
        }
        label(
            scene,
            Rect::new(tx + if reply { 23.0 } else { 6.0 }, y + 13.0, w, 18.0),
            &tag,
            pal.fg1,
            TypeRole::Ui.metrics().size,
            false,
            true,
        );
        if tag.starts_with('+') && targets.len() > show {
            let names = targets
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            crate::ui::inert_with_tooltip(
                scene,
                pill,
                &format!("team:recipients:{x}:{y}"),
                "team:delivery",
                &names,
            );
        }
        tx += w + 4.0;
    }
    let first = scene.selectable_len();
    for (index, (line, after)) in lines.iter().enumerate() {
        let start = scene.selectable_len();
        scene.selectable_text(
            Rect::new(
                x + 14.0
                    + if single_line && index == 0 {
                        tags_width
                    } else {
                        0.0
                    },
                y + 11.0 + text_offset + index as f32 * metrics.line_height,
                0.0,
                metrics.line_height,
            ),
            line,
            pal.fg1,
            measure,
            metrics,
            FontWeight::Regular,
            false,
            None,
        );
        scene.selectable_break(start, SpanBreak::from_whitespace(after));
    }
    scene.selectable_break(first, SpanBreak::Block);
    y + h
}

#[allow(clippy::too_many_arguments)]
fn question(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    team: &TeamState,
    post: &TeamPostView,
    name: &str,
    x: f32,
    y: f32,
    width: f32,
    narrow: bool,
    now_ms: u64,
    collapse: Option<f32>,
) -> f32 {
    let focused = team.question_focus == Some(post.message);
    let row_h = if narrow { 44.0 } else { 32.0 };
    let prose_w = (width - 26.0).min(PROSE_MAX_W);
    let prose_h = crate::prose::cached_layout(measure, &post.body, prose_w, crate::prose::Surface::Card).height;
    let option_count =
        post.options.len() + usize::from(post.allow_custom && !post.options.is_empty());
    let actions_h = if post.options.is_empty() {
        if narrow { 44.0 } else { 28.0 }
    } else {
        row_h * option_count as f32 + if post.multiple { 34.0 } else { 0.0 }
    };
    let progress = collapse.unwrap_or(0.0);
    let h = 40.0 + prose_h + 12.0 + actions_h + 12.0;
    let h = h - (h - 24.0 - prose_h) * progress;
    let card = Rect::new(x, y, width, h);
    scene.push_clip(card);
    scene.fill_rect(card, pal.bg1.faded(1.0 - progress), crate::tokens::R_CARD);
    scene.stroke_rect(
        card,
        if focused { pal.amber } else { pal.amber_line }.faded(1.0 - progress),
        1.0,
        crate::tokens::R_CARD,
        false,
    );
    if collapse.is_none() {
        hit(
            scene,
            Rect::new(x, y, width, 40.0),
            "team:ask_focus",
            post.message.to_string(),
        );
    }
    scene.icon(
        IconId::Chat,
        Rect::new(x + 13.0, y + 12.0, 16.0, 16.0),
        pal.amber,
        ICON_STROKE,
    );
    label(
        scene,
        Rect::new(x + 37.0, y + 11.0, width - 50.0, 18.0),
        name,
        pal.fg1,
        TypeRole::Ui.metrics().size,
        false,
        true,
    );
    let mut row_y = crate::prose::render(
        scene,
        pal,
        measure,
        &post.body,
        x + 13.0 * (1.0 - progress),
        y + 40.0 - 16.0 * progress,
        prose_w,
        None,
        crate::prose::Surface::Card,
    ) + 12.0;
    if collapse.is_some() {
        scene.pop_clip();
        return card.bottom();
    }
    let key = post.message.to_string();
    if post.options.is_empty() {
        let rect = Rect::new(x + 13.0, row_y, if focused && !narrow { 76.0 } else { 60.0 },
            if narrow { 44.0 } else { 28.0 });
        button(
            scene,
            pal,
            rect,
            ButtonKind::Primary.style(),
            if focused && !narrow {
                "Reply ↵"
            } else {
                "Reply"
            },
            ButtonHit { target: Some(rect), ..ButtonHit::new("team:reply_to", &key) },
        );
    } else {
        let chosen = team.question_choices.get(&post.message);
        for (i, (option, detail)) in post
            .options
            .iter()
            .map(|o| (o.label.as_str(), o.detail.as_deref()))
            .chain(post.allow_custom.then_some(("Other", None)))
            .enumerate()
        {
            let row = Rect::new(x + 13.0, row_y, width - 26.0, row_h);
            let payload = format!("{}:{i}", post.message);
            let action = if i < post.options.len() {
                "team:ask_option"
            } else {
                "team:ask_other"
            };
            let picked = post
                .options
                .get(i)
                .is_some_and(|o| chosen.is_some_and(|ids| ids.contains(&o.id)));
            let hovered = scene.motion(&format!("{action}:{payload}")).hover > 0.0;
            if picked || (focused && team.question_cursor == i) || hovered {
                scene.fill_rect(row, if picked { pal.sel } else { pal.hover }, crate::tokens::R_CHIP);
            }
            let center_y = row.y + (row_h - 18.0) * 0.5;
            let icon = Rect::new(row.x + 7.0, center_y + 2.0, 14.0, 14.0);
            if post.multiple && i < post.options.len() {
                if picked {
                    scene.fill_rect(icon, pal.accent, crate::tokens::R_CHIP - 3.0);
                } else {
                    scene.stroke_rect(icon, pal.line3, 1.0, crate::tokens::R_CHIP - 3.0, false);
                }
                if picked {
                    scene.icon(IconId::Check, icon, pal.bg1, ICON_STROKE);
                }
            } else if i < 4 && i < post.options.len() {
                scene.fill_rect(icon, pal.bg2, crate::tokens::R_CHIP - 3.0);
                label(
                    scene,
                    Rect::new(icon.x + 4.0, icon.y - 1.0, 10.0, 16.0),
                    &(i + 1).to_string(),
                    pal.fg3,
                    TypeRole::Meta.metrics().size,
                    true,
                    false,
                );
            }
            let text_width = row.w - 37.0;
            let detail_room = if detail.is_some() && !narrow {
                text_width * 0.40
            } else {
                0.0
            };
            let option_w = text_width - detail_room;
            let label_y = if narrow && detail.is_some() {
                row.y + 5.0
            } else {
                center_y
            };
            let text = truncate_end(measure, option, TypeRole::Ui.metrics().size, false, option_w);
            label(
                scene,
                Rect::new(row.x + 29.0, label_y, option_w, 18.0),
                &text,
                pal.fg1,
                TypeRole::Ui.metrics().size,
                false,
                true,
            );
            if let Some(detail) = detail {
                let (dx, dy, dw) = if narrow {
                    (row.x + 29.0, row.y + 23.0, text_width)
                } else {
                    let offset =
                        measure.measure_weighted(&text, TypeRole::Ui.metrics().size, false, FontWeight::Medium) + 8.0;
                    (row.x + 29.0 + offset, center_y + 1.0, text_width - offset)
                };
                let detail = truncate_end(measure, detail, TypeRole::Meta.metrics().size, false, dw);
                label(
                    scene,
                    Rect::new(dx, dy, dw, 16.0),
                    &detail,
                    pal.fg3,
                    TypeRole::Meta.metrics().size,
                    false,
                    false,
                );
            }
            if !team.question_armed(post.message, now_ms) {
                row_y += row_h;
                continue;
            }
            if let Some(detail) = detail {
                hit_with_tooltip(scene, row, action, payload, detail, None);
            } else {
                hit(scene, row, action, payload);
            }
            row_y += row_h;
        }
        if post.multiple {
            let enabled = chosen.is_some_and(|ids| !ids.is_empty())
                && team.question_armed(post.message, now_ms);
            button(
                scene,
                pal,
                Rect::new(x + 13.0, row_y + 6.0, 68.0, 28.0),
                ButtonKind::Primary.style().disabled(!enabled),
                "Submit",
                ButtonHit::new("team:ask_submit", &key),
            );
        }
    }
    scene.pop_clip();
    card.bottom()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn team_weaves_lead_steps_and_public_posts_without_repeating_prompts() {
        let snapshot = serde_json::from_value(json!({
            "team": 1, "lead": "s-lead",
            "members": [{"session": "s-lead", "name": "Lead", "lead": true, "status": "active"}],
            "main": [{"type": "post", "message": 42, "to": "lead", "body": "Check the build", "created_ms": 100}]
        })).unwrap();
        let mut team = TeamState::new(snapshot);
        let mut lead = ClientState::new(false);
        lead.load_path_snapshot(serde_json::from_value(json!({
            "addr": {"session": "s-lead", "branch": "main"}, "head": 7, "rev": 7,
            "nodes": [
                {"id": 1, "session_uid": "s-lead", "kind": "user", "body": "Check the build",
                    "created_ms": 100, "meta": {"message": 42}},
                {"id": 2, "session_uid": "s-lead", "parent_id": 1, "kind": "reasoning",
                    "body": "Inspect the logs", "created_ms": 200},
                {"id": 3, "session_uid": "s-lead", "parent_id": 2, "kind": "tool_call",
                    "created_ms": 400, "meta": {"tool": "read", "args": {"path": "build.log"}}},
                {"id": 8, "session_uid": "s-lead", "parent_id": 3, "kind": "tool_result",
                    "call_node_id": 3, "body": "ok", "created_ms": 470},
                {"id": 4, "session_uid": "s-lead", "parent_id": 8, "kind": "assistant",
                    "body": "The build passed.", "created_ms": 500},
                {"id": 5, "session_uid": "s-lead", "parent_id": 4, "kind": "user",
                    "body": "<system-reminder>Queued results</system-reminder>", "created_ms": 600},
                {"id": 6, "session_uid": "s-lead", "parent_id": 5, "kind": "inject",
                    "body": "Message #44 from reviewer", "created_ms": 700,
                    "meta": {"message": 44, "from": "reviewer"}},
                {"id": 7, "session_uid": "s-lead", "parent_id": 6, "kind": "assistant",
                    "body": "Reviewed.", "created_ms": 800}
            ]
        })).unwrap());
        let solo = crate::bridge::build_stream_turns(&lead, 900);
        let rows = weave(&team, &lead, 900);
        let [FeedRow::Lead { turn, post: Some(42) }, FeedRow::Lead { turn: wake, post: None }] = rows.as_slice() else {
            panic!("expected one published user prompt and one hidden wake turn");
        };
        assert_eq!(turn.as_ref(), &solo[0]);
        assert!(wake.hide_prompt);

        team.snapshot.main.push(serde_json::from_value(json!({
            "type": "post", "message": 43, "from": "reviewer", "to": "user",
            "body": "I checked the artifact.", "created_ms": 300
        })).unwrap());
        team.snapshot.main.push(serde_json::from_value(json!({
            "type": "post", "message": 45, "from": "reviewer", "to": "user",
            "body": "The test log is ready.", "created_ms": 450
        })).unwrap());
        let rows = weave(&team, &lead, 900);
        let [
            FeedRow::Lead { turn: first, post: Some(42) },
            FeedRow::Entry(TeamMainEntry::Post(member)),
            FeedRow::Lead { turn: tool, post: None },
            FeedRow::Entry(TeamMainEntry::Post(during_read)),
            FeedRow::Lead { turn: reply, post: None },
            FeedRow::Lead { turn: wake, post: None },
        ] = rows.as_slice() else {
            panic!("expected the read call before the post that arrived while the tool ran");
        };
        assert_eq!(member.message, 43);
        assert_eq!(during_read.message, 45);
        assert!(matches!(first.blocks.as_slice(), [TurnBlock::Thought { .. }]));
        assert!(first.receipt.is_none());
        assert!(matches!(tool.blocks.as_slice(), [TurnBlock::Tool(_)]));
        assert!(tool.node_id < 0);
        assert_ne!(first.node_id, tool.node_id, "split work rows have independent fold keys");
        assert!(matches!(reply.blocks.as_slice(), [TurnBlock::Prose(_)]));
        assert!(reply.hide_prompt && reply.receipt.is_some());
        assert!(matches!(wake.blocks.as_slice(), [TurnBlock::Prose(text)] if text == "Reviewed."));
    }
}
