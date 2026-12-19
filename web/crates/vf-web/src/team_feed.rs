use std::collections::BTreeSet;

use crate::ui::button::{button, ButtonHit, ButtonKind, ButtonSize};
use serde_json::Value;
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder, TextAlign};
use vf_gpui::selection::SpanBreak;
use vf_gpui::text::{TextMeasurer, wrap_text_lines_with_breaks};

use crate::app::team::{TeamMainEntry, TeamState};
use crate::layout_row::{CARD_GAP_Y, TURN_GAP_Y};
use crate::state::ClientState;
use crate::stream::{StreamAttachment, StreamCard, StreamFold, StreamLayout, StreamTurn, ToolStatus, TurnBlock};
use crate::tokens::{
    PROSE_MAX_W, Palette2026, RectExt, TypeRole, truncate_end,
};
use crate::ui::{format_clock, hit, hit_with_tooltip};
use crate::ui::option_row::{OPTION_GAP, OptionLayout, OptionText};
use vf_harness_proto::events::{RunPhase, RunProgressStage};
use vf_harness_proto::team::{TeamActivityKind, TeamDiffStats, TeamPostView};

const CARD_PAD_X: f32 = 12.0;
const CARD_PAD_Y: f32 = 12.0;
const PILL_TOP_DELTA: f32 = 1.0;
const PILL_H: f32 = 20.0;
const DELIVERY_ICON_SIZE: f32 = 12.0;
/// Gap above a post that continues the same author's run of posts.
const GROUPED_POST_GAP: f32 = 8.0;

pub(crate) fn label(
    scene: &mut SceneBuilder,
    rect: Rect,
    text: &str,
    color: vf_gpui::theme::Color,
    size: f32,
    mono: bool,
    medium: bool,
) {
    let weight = if medium { FontWeight::Medium } else { FontWeight::Regular };
    scene.label(rect, text, color, size, mono, weight, TextAlign::Left);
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

fn lead_live_stage(
    team: &TeamState,
    lead: &ClientState,
    tail: Option<&StreamTurn>,
    wall_ms: u64,
) -> Option<(&'static str, Option<u64>)> {
    let member = team.snapshot.members.iter()
        .find(|member| member.lead || member.session == team.snapshot.lead);
    let branch = lead.active_branch_id().unwrap_or("main");
    let run = lead.matches_session(&team.snapshot.lead)
        .then(|| lead.active_runs.get(branch))
        .flatten()
        .filter(|run| run.phase == RunPhase::Running && !lead.run_is_summary(branch));
    if (run.is_none() && !member.is_some_and(|member| team.member_is_running(member)))
        || lead.plan_is_pending()
        || lead.waiting_job().is_some()
        || tail.is_some_and(|turn| turn.show_caret || turn.blocks.iter().any(|block| match block {
            TurnBlock::Thought { live, .. } | TurnBlock::Card(StreamCard::Command { running: live, .. }) => *live,
            TurnBlock::Tool(step) => step.status == ToolStatus::Running,
            TurnBlock::Card(StreamCard::Approval { .. } | StreamCard::AskCard(_)) => true,
            _ => false,
        }))
    {
        return None;
    }
    let activity = member.and_then(|member| member.activity.as_ref());
    let stage = match run.and_then(|run| run.progress.as_ref()).map(|progress| &progress.stage) {
        Some(RunProgressStage::Prefilling) => "Prefilling",
        Some(RunProgressStage::Decoding) => "Decoding",
        _ if run.is_some_and(|run| !run.streaming_text.is_empty() || !run.streaming_reasoning.is_empty())
            || activity.is_some_and(|activity| activity.kind == TeamActivityKind::Writing) => "Decoding",
        _ => "Thinking",
    };
    let elapsed = activity.map(|activity| activity.started_ms).filter(|&start| start > 0)
        .or_else(|| run.map(|run| run.started_ms).filter(|&start| start > 0))
        .or_else(|| tail.map(|turn| turn.start_ms).filter(|&start| start > 0))
        .map(|start| (wall_ms as i64).saturating_sub(start).max(0) as u64)
        .filter(|&ms| ms >= 10_000);
    Some((stage, elapsed))
}

fn is_lead_prompt(team: &TeamState, post: &TeamPostView) -> bool {
    post.from.is_none()
        && post.reply_to.is_none()
        && !post.to.contains(',')
        && (post.to == "lead" || post.to == team.snapshot.lead || team.snapshot.members.len() == 1)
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
    let mut turns = if lead.matches_session(&team.snapshot.lead) {
        crate::bridge::build_stream_turns(lead, wall_ms)
    } else {
        Vec::new()
    };
    for turn in &mut turns {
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
    }
    let live_stage = lead_live_stage(team, lead, turns.last(), wall_ms);
    let wave_active = team.wave_start_ms().is_some() || live_stage.is_some();
    let turn_count = turns.len();
    for (index, mut turn) in turns.into_iter().enumerate() {
        if wave_active || index + 1 != turn_count {
            turn.allow_exposed = false;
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
                && is_lead_prompt(team, published)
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
                prefix.allow_exposed = false;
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
        if begin < blocks || !turn.hide_prompt || turn.receipt.is_some()
            || (index + 1 == turn_count && live_stage.is_some())
        {
            if turn.hide_prompt { turn.prompt.clear(); }
            if begin != 0 {
                turn.blocks.drain(..begin);
                turn.node_id = continuation_id(turn.node_id, begin);
            }
            rows.push(FeedRow::Lead { turn: Box::new(turn), post });
        }
    }
    rows.extend(entries.map(|(_, entry)| FeedRow::Entry(entry)));
    if let Some((label, elapsed_ms)) = live_stage {
        let block = TurnBlock::LiveStage { label, elapsed_ms };
        if let Some(FeedRow::Lead { turn, .. }) = rows.last_mut() {
            turn.is_live = true;
            turn.allow_exposed = false;
            turn.receipt = None;
            turn.blocks.push(block);
        } else {
            // The team post may arrive before the same prompt on the Lead branch.
            let published = match rows.last() {
                Some(FeedRow::Entry(TeamMainEntry::Post(post))) if is_lead_prompt(team, post) => Some(post),
                _ => None,
            };
            if published.is_some() {
                rows.pop();
            }
            rows.push(FeedRow::Lead {
                turn: Box::new(StreamTurn {
                    node_id: published.map_or(i64::MIN + 1, |post| -post.message),
                    is_fork: false,
                    is_live: true,
                    is_error: false,
                    is_approval: false,
                    hide_prompt: published.is_none(),
                    prompt: published.map_or_else(String::new, |post| post.body.clone()),
                    wake: None,
                    session_message: None,
                    attachments: published.map_or_else(Vec::new, |post| post_attachments(post)),
                    sibling_idx: 1,
                    sibling_total: 1,
                    blocks: vec![block],
                    start_ms: published.map_or(0, |post| post.created_ms),
                    ends_ms: Vec::new(),
                    show_caret: false,
                    caret_alpha: 0.0,
                    receipt: None,
                    allow_exposed: false,
                }),
                post: published.map(|post| post.message),
            });
        }
    }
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
    pending_brief: Option<(&str, &[vf_harness_proto::tree::BlobRef])>,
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
    if let Some((brief, files)) = pending_brief {
        let pending_files: Vec<StreamAttachment> = files.iter().map(crate::bridge::stream_attachment).collect();
        scene.set_selectable_owner(i64::MIN, 0);
        y = human_post(scene, pal, measure, x, y, width, brief, &[], "", narrow, &pending_files, "post:0");
    }
    let rows = weave(team, lead, wall_ms.max(0) as u64);
    let latest_lead = rows.iter().rposition(|row| matches!(row, FeedRow::Lead { .. }));
    let mut after_lead = false;
    let mut previous: Option<&TeamPostView> = None;
    for (index, row) in rows.into_iter().enumerate() {
        let entry = match row {
            FeedRow::Entry(entry) => entry,
            FeedRow::Lead { turn, post } => {
                if index > 0 && !after_lead { y += CARD_GAP_Y; }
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
                    | "prose:link" | "prose:copy_code" | "topbar:changes" | "thought:scroll"));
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
                        TURN_GAP_Y
                    } else if grouped {
                        GROUPED_POST_GAP
                    } else {
                        CARD_GAP_Y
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
                    fold.coarse_pointer,
                    fold.prompt_menu,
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
                    y += CARD_GAP_Y;
                }
                if let Some((word, icon, color)) = match status.as_str() {
                    "aborted" => Some(("stopped", IconId::Stop, pal.fg3)),
                    "failed" => Some(("failed", IconId::X, pal.red)),
                    "retired" => Some(("retired", IconId::Check, pal.fg3)),
                    _ => None,
                } {
                    const RUN_ROW_H: f32 = 28.0;
                    const RUN_ICON_W: f32 = 16.0;
                    const RUN_ICON_GAP: f32 = 6.0;
                    const RUN_NAME_GAP: f32 = 6.0;
                    let ui_tm = TypeRole::Ui.metrics();
                    let text_y = y + (RUN_ROW_H - ui_tm.line_height) * 0.5;
                    let icon_y = y + (RUN_ROW_H - RUN_ICON_W) * 0.5;
                    let name_x = x + RUN_ICON_W + RUN_ICON_GAP;
                    let name = team.member_name(member);
                    let time = format_clock(at_ms.saturating_add(clock_offset_ms).max(0) as u64);
                    scene.icon(icon, Rect::new(x, icon_y, RUN_ICON_W, RUN_ICON_W), color, ICON_STROKE);
                    label(
                        scene,
                        Rect::new(name_x, text_y, width - 70.0, ui_tm.line_height),
                        name,
                        pal.fg1,
                        ui_tm.size,
                        false,
                        true,
                    );
                    let state_x =
                        name_x + measure.measure_width(name, ui_tm.size, false, FontWeight::Medium) + RUN_NAME_GAP;
                    label(
                        scene,
                        Rect::new(state_x, text_y, width - (state_x - x) - 44.0, ui_tm.line_height),
                        word,
                        pal.fg2,
                        ui_tm.size,
                        false,
                        false,
                    );
                    if *applied == Some(true)
                        && let Some(TeamDiffStats { added, removed, .. }) = diff_stats
                    {
                        let stats_x = state_x + measure.measure_width(word, ui_tm.size, false, FontWeight::Regular) + 8.0;
                        let add = format!("+{added}");
                        label(
                            scene,
                            Rect::new(stats_x, text_y, width - (stats_x - x), ui_tm.line_height),
                            &add,
                            pal.green,
                            TypeRole::Mono.metrics().size,
                            true,
                            false,
                        );
                        let minus_x = stats_x + measure.measure_width(&add, TypeRole::Mono.metrics().size, true, FontWeight::Regular) + 6.0;
                        label(
                            scene,
                            Rect::new(minus_x, text_y, width - (minus_x - x), ui_tm.line_height),
                            &format!("−{removed}"),
                            pal.red,
                            TypeRole::Mono.metrics().size,
                            true,
                            false,
                        );
                    }
                    label(
                        scene,
                        Rect::new(x + width - 36.0, text_y, 36.0, ui_tm.line_height),
                        &time,
                        pal.fg3,
                        TypeRole::Meta.metrics().size,
                        true,
                        false,
                    );
                    hit(scene, Rect::new(x, y, width, RUN_ROW_H), "team:peek", member);
                    y += RUN_ROW_H;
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
            y + TURN_GAP_Y,
            width,
            narrow,
            fold.coarse_pointer,
            fold.prompt_menu,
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
                fold.coarse_pointer,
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
    coarse: bool,
    prompt_menu: bool,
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
            const LOCATE_HIGHLIGHT_H: f32 = 28.0;
            const LOCATE_ROW_H: f32 = 22.0;
            const LOCATE_BLEED_X: f32 = 4.0;
            let locate_bleed_y = (LOCATE_HIGHLIGHT_H - LOCATE_ROW_H) * 0.5;
            scene.fill_rect(
                Rect::new(x - LOCATE_BLEED_X, y - locate_bleed_y, width + 2.0 * LOCATE_BLEED_X, LOCATE_HIGHLIGHT_H),
                pal.accent_soft.faded(1.0 - elapsed as f32 / 400.0),
                crate::tokens::R_CHIP,
            );
        }
    }
    let bottom = if let Some(sender) = &post.from {
        let name = team.recipient_label(sender);
        let collapse = team.collapse_progress(post.message, now_ms, reduced_motion);
        if team.can_answer(post) || collapse.is_some() {
            let bottom = question(
                scene, pal, measure, team, post, &name, x, y, width, narrow, coarse, now_ms, collapse,
            );
            fit_post_hover(scene, first_hit, Rect::new(x, y, width, bottom - y));
            return bottom;
        }
        const HEAD_ROW_H: f32 = 20.0;
        const HEAD_ICON_W: f32 = 16.0;
        const HEAD_ICON_GAP: f32 = 6.0;
        const HEAD_TIME_GAP: f32 = 8.0;
        const HEAD_BODY_GAP: f32 = 4.0;
        const COPY_BTN_W: f32 = 22.0;
        const COPY_BTN_GAP: f32 = 8.0;
        if !grouped {
            let ui_tm = TypeRole::Ui.metrics();
            let icon = if *sender == team.snapshot.lead {
                IconId::Star
            } else {
                IconId::Agent
            };
            let head_icon_y = y + (HEAD_ROW_H - HEAD_ICON_W) * 0.5;
            let head_text_y = y + (HEAD_ROW_H - ui_tm.line_height) * 0.5;
            let name_x = x + HEAD_ICON_W + HEAD_ICON_GAP;
            scene.icon(
                icon,
                Rect::new(x, head_icon_y, HEAD_ICON_W, HEAD_ICON_W),
                pal.fg2,
                ICON_STROKE,
            );
            label(
                scene,
                Rect::new(name_x, head_text_y, width - 65.0, ui_tm.line_height),
                &name,
                pal.fg1,
                ui_tm.size,
                false,
                true,
            );
            let time_x =
                name_x + measure.measure_width(&name, ui_tm.size, false, FontWeight::Medium) + HEAD_TIME_GAP;
            if hovered {
                label(
                    scene,
                    Rect::new(time_x, head_text_y, 40.0, ui_tm.line_height),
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
            if grouped { y } else { y + HEAD_ROW_H + HEAD_BODY_GAP },
            (width - if grouped && !narrow { COPY_BTN_W + COPY_BTN_GAP } else { 0.0 }).min(PROSE_MAX_W),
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
            &post_attachments(post),
            &format!("post:{}", post.message),
        );
        if let Some(reply) = reply {
            let reply_shown = truncate_end(
                measure,
                &reply_name,
                TypeRole::Ui.metrics().size,
                false,
                FontWeight::Medium,
                (width / 2.0 - 58.0).max(55.0),
            );
            hit(
                scene,
                Rect::new(
                    x + CARD_PAD_X,
                    y + CARD_PAD_Y + PILL_TOP_DELTA,
                    (measure.measure_width(&reply_shown, TypeRole::Ui.metrics().size, false, FontWeight::Medium) + 28.0)
                        .min(width - CARD_PAD_X * 2.0 - 6.0),
                    PILL_H,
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
            let first_line_center = y + CARD_PAD_Y + TypeRole::Prompt.metrics().line_height * 0.5;
            let rect = Rect::new(
                x + width - CARD_PAD_X - DELIVERY_ICON_SIZE,
                first_line_center - DELIVERY_ICON_SIZE * 0.5,
                DELIVERY_ICON_SIZE,
                DELIVERY_ICON_SIZE,
            );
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
    if (hovered || prompt_menu) && (!prompt_menu || !grouped) {
        let hit_size = if coarse { 44.0 } else { 22.0 };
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
    files: &[StreamAttachment],
    owner: &str,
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
    let base_badge = crate::ui::BadgeStyle::new(pal.fg1, TypeRole::Ui.metrics())
        .fill(pal.sel)
        .weight(FontWeight::Medium);
    let pill_style = |icon: Option<IconId>| match icon {
        Some(IconId::External) => base_badge.trailing_icon(IconId::External),
        Some(id) => base_badge.icon(id),
        None => base_badge,
    };
    let tags: Vec<_> = tags
        .into_iter()
        .map(|(name, icon)| {
            let name = truncate_end(measure, &name, TypeRole::Ui.metrics().size, false, FontWeight::Medium, (width / 2.0 - 58.0).max(55.0));
            let width = crate::ui::badge_width(measure, &name, pill_style(icon));
            (name, icon, width)
        })
        .collect();
    let metrics = TypeRole::Prompt.metrics();
    let max_width = (width - CARD_PAD_X * 2.0).max(40.0);
    let top_width = (max_width - if narrow { 64.0 } else { 40.0 }).max(40.0);
    let tags_width: f32 = tags.iter().map(|(_, _, w)| w + 4.0).sum();
    let single_line = (top_width - tags_width) >= 75.0;
    let first_width = if single_line { top_width - tags_width } else { max_width };
    let mut lines = Vec::new();
    if let Some(first) =
        wrap_text_lines_with_breaks(measure, body, first_width, metrics.size, false, FontWeight::Regular).next()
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
             FontWeight::Regular,));
        }
    }
    const PILL_TEXT_GAP: f32 = 4.0;
    let text_offset = if single_line { 0.0 } else { PILL_TOP_DELTA + PILL_H + PILL_TEXT_GAP };
    let text_h = metrics.line_height * lines.len().max(1) as f32;
    // Thumbnails sit 8 px below the text, as under a prompt.
    let thumbs = crate::stream::thumb_layout(files, max_width, narrow);
    let files_h = thumbs.iter().map(|r| r.bottom()).fold(0.0_f32, f32::max);
    let files_h = if files_h > 0.0 { files_h + 8.0 } else { 0.0 };
    let h = CARD_PAD_Y * 2.0 + text_offset + text_h + files_h;
    scene.fill_rect(Rect::new(x, y, width, h), pal.bg2, crate::tokens::R_CARD);
    let mut tx = x + CARD_PAD_X;
    for (tag, icon, w) in tags {
        let pill = Rect::new(tx, y + CARD_PAD_Y + PILL_TOP_DELTA, w, PILL_H);
        crate::ui::badge(scene, measure, pill, &tag, pill_style(icon));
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
                x + CARD_PAD_X
                    + if single_line && index == 0 {
                        tags_width
                    } else {
                        0.0
                    },
                y + CARD_PAD_Y + text_offset + index as f32 * metrics.line_height,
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
    crate::stream::render_attachment_thumbs(scene, pal, measure, files, &thumbs, x + CARD_PAD_X,
        y + CARD_PAD_Y + text_offset + text_h + 8.0, owner);
    y + h
}

/// The files of a team post, as a prompt shows them.
pub(crate) fn post_attachments(post: &TeamPostView) -> Vec<StreamAttachment> {
    post.blobs.iter().map(crate::bridge::stream_attachment).collect()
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
    coarse: bool,
    now_ms: u64,
    collapse: Option<f32>,
) -> f32 {
    const HEAD_ICON_W: f32 = 16.0;
    const HEAD_ICON_GAP: f32 = 8.0;
    const SUBMIT_GAP: f32 = 6.0;
    const OPTION_PAD_L: f32 = 8.0;
    const OPTION_ICON_W: f32 = 14.0;
    const OPTION_ICON_GAP: f32 = 8.0;
    const OPTION_PAD_R: f32 = 8.0;
    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::Meta.metrics();
    let focused = team.question_focus == Some(post.message);
    let prose_w = (width - 2.0 * CARD_PAD_X).min(PROSE_MAX_W);
    let prose_h = crate::prose::cached_layout(measure, &post.body, prose_w, crate::prose::Surface::Card).height;
    // Rows measure with the same layout they draw with, so the card height is exact.
    let option_text_offset = OPTION_PAD_L + OPTION_ICON_W + OPTION_ICON_GAP;
    let text_width = width - 2.0 * CARD_PAD_X - option_text_offset - OPTION_PAD_R;
    let options: Vec<(OptionText<'_>, OptionLayout)> = post.options.iter()
        .map(|o| OptionText::new(&o.label, o.detail.as_deref()))
        .chain((post.allow_custom && !post.options.is_empty()).then(|| OptionText::new("Other", None)))
        .map(|text| (text, text.layout(measure, text_width, coarse)))
        .collect();
    let actions_h = if post.options.is_empty() {
        if coarse { 44.0 } else { ButtonSize::Regular.height() }
    } else {
        options.iter().map(|(_, layout)| layout.height).sum::<f32>()
            + options.len().saturating_sub(1) as f32 * OPTION_GAP
            + if post.multiple { SUBMIT_GAP + ButtonSize::Regular.height() } else { 0.0 }
    };
    let progress = collapse.unwrap_or(0.0);
    let h = 40.0 + prose_h + 12.0 + actions_h + 12.0;
    let h = h - (h - 24.0 - prose_h) * progress;
    let card = Rect::new(x, y, width, h);
    scene.push_clip(card);
    scene.fill_rect(card, pal.pause_card.faded(1.0 - progress), crate::tokens::R_CARD);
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
        Rect::new(x + CARD_PAD_X, y + 12.0, HEAD_ICON_W, HEAD_ICON_W),
        pal.amber,
        ICON_STROKE,
    );
    let head_name_offset = CARD_PAD_X + HEAD_ICON_W + HEAD_ICON_GAP;
    label(
        scene,
        Rect::new(x + head_name_offset, y + 11.0, width - head_name_offset - CARD_PAD_X, ui_tm.line_height),
        name,
        pal.fg1,
        ui_tm.size,
        false,
        true,
    );
    let mut row_y = crate::prose::render(
        scene,
        pal,
        measure,
        &post.body,
        x + CARD_PAD_X * (1.0 - progress),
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
        let reply_label = if focused && !narrow {
            "Reply ↵"
        } else {
            "Reply"
        };
        let min_w = if focused && !narrow { 76.0 } else { 60.0 };
        let btn_w = crate::ui::ButtonSpec::new(ButtonKind::Primary.style(), reply_label)
            .width(measure)
            .max(min_w);
        let rect = Rect::new(
            x + CARD_PAD_X,
            row_y,
            btn_w,
            if coarse { 44.0 } else { ButtonSize::Regular.height() },
        );
        button(
            scene,
            pal,
            rect,
            ButtonKind::Primary.style(),
            reply_label,
            ButtonHit { target: Some(rect), ..ButtonHit::new("team:reply_to", &key) },
        );
    } else {
        let chosen = team.question_choices.get(&post.message);
        for (i, (text, layout)) in options.iter().enumerate() {
            if i > 0 {
                row_y += OPTION_GAP;
            }
            let row = Rect::new(x + CARD_PAD_X, row_y, width - 2.0 * CARD_PAD_X, layout.height);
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
            let label_cy = text.draw(scene, pal, measure, row, row.x + option_text_offset, text_width, layout);
            let icon = Rect::new(row.x + OPTION_PAD_L, label_cy - OPTION_ICON_W * 0.5, OPTION_ICON_W, OPTION_ICON_W);
            if post.multiple && i < post.options.len() {
                crate::ui::toggle::option_checkbox(scene, pal, icon, picked);
            } else if i < 4 && i < post.options.len() {
                scene.fill_rect(icon, pal.bg2, crate::tokens::R_CHIP - 3.0);
                scene.label(icon, (i + 1).to_string(), pal.fg3, meta_tm.size, true,
                    FontWeight::Regular, TextAlign::Center);
            }
            row_y += layout.height;
            if !team.question_armed(post.message, now_ms) {
                continue;
            }
            if let Some(detail) = text.detail {
                hit_with_tooltip(scene, row, action, payload, detail, None);
            } else {
                hit(scene, row, action, payload);
            }
        }
        if post.multiple {
            let enabled = chosen.is_some_and(|ids| !ids.is_empty())
                && team.question_armed(post.message, now_ms);
            let style = ButtonKind::Primary.style().disabled(!enabled);
            let submit_w = crate::ui::ButtonSpec::new(style, "Submit").width(measure).max(68.0);
            button(
                scene,
                pal,
                Rect::new(x + CARD_PAD_X, row_y + SUBMIT_GAP, submit_w, ButtonSize::Regular.height()),
                style,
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
    use vf_gpui::scene::DrawCommand;
    use vf_harness_proto::events::{ServerEvent, ServerEventEnvelope};

    const PROMPT: &str = "Check the build";

    fn team_with_prompt(run: Value) -> TeamState {
        TeamState::new(serde_json::from_value(json!({
            "team": 1, "lead": "s-lead",
            "members": [{"session": "s-lead", "name": "Lead", "lead": true, "status": "active", "run": run}],
            "main": [{"type": "post", "message": 42, "to": "lead", "body": PROMPT, "created_ms": 1_000}]
        })).unwrap())
    }

    fn lead_with_prompt() -> ClientState {
        let mut lead = ClientState::new(false);
        lead.load_path_snapshot(serde_json::from_value(json!({
            "addr": {"session": "s-lead", "branch": "main"}, "head": 1, "rev": 1,
            "run": {"id": 1, "epoch": 1, "status": "running", "started_ms": 1_001},
            "nodes": [{"id": 1, "session_uid": "s-lead", "kind": "user", "body": PROMPT,
                "created_ms": 1_000, "meta": {"message": 42}}]
        })).unwrap());
        lead
    }

    #[test]
    fn lead_stage_follows_branch_progress_and_stops_with_the_run() {
        let team = team_with_prompt(Value::Null);
        let mut lead = lead_with_prompt();
        for (i, (progress, wall_ms, label, elapsed_ms)) in [
            (None, 11_000, "Thinking", None),
            (Some(RunProgressStage::Prefilling), 11_001, "Prefilling", Some(10_000)),
            (Some(RunProgressStage::Decoding), 13_001, "Decoding", Some(12_000)),
        ].into_iter().enumerate() {
            if let Some(stage) = progress {
                lead.apply_server_event(ServerEventEnvelope { seq: i as u64 + 1, event: ServerEvent::RunProgress {
                    session_uid: "s-lead".to_owned(), branch_id: "main".to_owned(), run_id: 1, epoch: 1,
                    stage, completed: None, total: None, percent: None, detail: None,
                } });
            }
            let rows = weave(&team, &lead, wall_ms);
            let [FeedRow::Lead { turn, post: Some(42) }] = rows.as_slice() else {
                panic!("expected one Lead prompt");
            };
            assert_eq!(turn.blocks, [TurnBlock::LiveStage { label, elapsed_ms }]);
            assert!(turn.is_live && !turn.hide_prompt && turn.receipt.is_none());
        }
        lead.apply_server_event(ServerEventEnvelope { seq: 4, event: ServerEvent::RunState {
            session_uid: "s-lead".to_owned(), branch_id: "main".to_owned(), run_id: 1, epoch: 1,
            phase: RunPhase::Done, turn_key: None, resume_turn_key: None,
        } });
        let rows = weave(&team, &lead, 14_001);
        assert!(matches!(rows.as_slice(), [FeedRow::Lead { turn, post: Some(42) }] if turn.blocks.is_empty() && !turn.is_live));
    }

    #[test]
    fn roster_activity_covers_posts_that_arrive_before_the_lead_branch() {
        let mut team = team_with_prompt(json!({"id": 1, "epoch": 1, "status": "running"}));
        let lead = ClientState::new(false);
        team.snapshot.members[0].activity = Some(serde_json::from_value(json!({
            "kind": "writing", "summary": "Writing", "started_ms": 2_000,
        })).unwrap());
        let rows = weave(&team, &lead, 14_000);
        let [FeedRow::Lead { turn, post: Some(42) }] = rows.as_slice() else {
            panic!("expected the unmatched post to use the Lead renderer");
        };
        assert_eq!(turn.node_id, -42);
        assert_eq!(turn.prompt, PROMPT);
        assert!(!turn.hide_prompt);
        assert_eq!(turn.blocks, [TurnBlock::LiveStage { label: "Decoding", elapsed_ms: Some(12_000) }]);

        team.snapshot.main.push(serde_json::from_value(json!({
            "type": "post", "message": 43, "from": "s-lead", "to": "user",
            "body": "The build is queued.", "created_ms": 3_000,
        })).unwrap());
        let rows = weave(&team, &lead, 14_000);
        assert!(matches!(rows.as_slice(), [
            FeedRow::Entry(TeamMainEntry::Post(prompt)),
            FeedRow::Entry(TeamMainEntry::Post(reply)),
            FeedRow::Lead { turn, post: None },
        ] if prompt.message == 42 && reply.message == 43
            && turn.node_id == i64::MIN + 1 && turn.hide_prompt
            && matches!(turn.blocks.as_slice(), [TurnBlock::LiveStage { .. }])));
    }

    struct Fixed;

    impl TextMeasurer for Fixed {
        fn measure_width(&self, text: &str, size: f32, _mono: bool, _weight: FontWeight) -> f32 {
            text.chars().count() as f32 * size * 0.55
        }
    }

    #[test]
    fn first_live_step_replaces_the_stage_without_moving_the_prompt_or_row() {
        let mut team = team_with_prompt(json!({"id": 1, "epoch": 1, "status": "running"}));
        for (width, coarse) in [(390.0, true), (1440.0, false)] {
            let stage = Rect::new(0.0, 0.0, width, 800.0);
            let mut fold = StreamFold::default();
            fold.coarse_pointer = coarse;
            let mut frame = |lead: &ClientState, row_label: &str, pending: bool| {
                let mut scene = SceneBuilder::new(width, stage.h, 1.0);
                let mut tops = Vec::new();
                render(&mut scene, &Palette2026::light(), &Fixed, &mut team, lead, &mut fold,
                    stage, 0.0, 0.0, 900, 13_001, 0, coarse, 0.0, None, false, &mut tops,
                    None, false, false);
                let [(42, bubble_y)] = tops.as_slice() else {
                    panic!("expected a single prompt in the frame");
                };
                let commands = scene.finish().commands;
                let (axis_x, axis_w) = crate::tokens::single_axis_bounds(stage.x, stage.w, coarse);
                let bubble = commands.iter().find_map(|cmd| match cmd {
                    DrawCommand::FillRect { rect, radius, .. }
                        if rect.x == axis_x && rect.y == *bubble_y && rect.w == axis_w
                            && *radius == crate::tokens::R_CARD => Some(*rect),
                    _ => None,
                }).unwrap();
                let row_h = crate::tokens::pointer_size(28.0, coarse);
                let row_y = commands.iter().find_map(|cmd| match cmd {
                    DrawCommand::Text { x, y, text, line_height, .. }
                        if *x == axis_x + 40.0 && *y > bubble.bottom() && text == row_label =>
                            Some(*y + (*line_height - row_h) * 0.5),
                    _ => None,
                }).unwrap();
                assert_eq!(row_y, bubble.bottom() + 6.0);
                assert_eq!(commands.iter().any(|cmd| matches!(cmd,
                    DrawCommand::Spinner { cx, cy, radius, .. }
                        if *cx == axis_x + 26.0 && *cy == row_y + row_h * 0.5 && *radius == 5.5
                )), pending);
                (bubble.y, row_y)
            };
            let mut lead = lead_with_prompt();
            let pending = frame(&lead, "Thinking", true);
            assert_eq!(frame(&ClientState::new(false), "Thinking", true), pending);

            lead.apply_server_event(ServerEventEnvelope { seq: 2, event: ServerEvent::ReasoningDelta {
                session_uid: "s-lead".to_owned(), branch_id: "main".to_owned(), run_id: 1, epoch: 1,
                delta: "Inspect the log".to_owned(),
            } });
            assert_eq!(frame(&lead, "Thinking", false), pending);
            let mut lead = lead_with_prompt();
            lead.apply_server_event(ServerEventEnvelope { seq: 2, event: ServerEvent::NodeCommitted {
                session_uid: "s-lead".to_owned(), branch_id: "main".to_owned(),
                node: serde_json::from_value(json!({
                    "id": 2, "session_uid": "s-lead", "parent_id": 1, "kind": "tool_call",
                    "created_ms": 2_000, "meta": {"tool": "read", "args": {"path": "build.log"}},
                })).unwrap(),
            } });
            assert_eq!(frame(&lead, "read", false), pending);
        }
    }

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

    #[test]
    fn human_post_padding_and_delivery_icon_align_to_12px_insets() {
        let pal = Palette2026::for_mode(vf_gpui::theme::ThemeMode::Light);
        let measure = vf_gpui::text::CachedTextMeasurer::default();
        let mut scene = SceneBuilder::new(1440.0, 900.0, 2.0);
        let raw = include_str!("../../../fixtures/team/recipients-and-applied-retirement.json");
        let snapshot: crate::app::team::TeamSnapshot = serde_json::from_str(raw).expect("team fixture");
        let team = TeamState::new(snapshot);
        let entry_post = team
            .snapshot
            .main
            .iter()
            .find_map(|entry| match entry {
                TeamMainEntry::Post(p)
                    if p.from.is_none()
                        && p.deliveries
                            .iter()
                            .any(|d| !matches!(d.status.as_str(), "picked_up" | "answered")) =>
                {
                    Some(p)
                }
                _ => None,
            })
            .expect("user post with pending or refused delivery receipt");
        let (x, y, width) = (40.0, 100.0, 560.0);
        render_post(
            &mut scene, &pal, &measure, &team, entry_post, x, y, width,
            false, false, false, false, 0, false, 0,
        );
        let frame = scene.finish();
        let icon_rect = frame.commands.iter().find_map(|c| match c {
            vf_gpui::scene::DrawCommand::Icon { id: IconId::Clock | IconId::Warning, rect, .. } => Some(*rect),
            _ => None,
        }).expect("delivery icon");
        assert_eq!(icon_rect.right(), x + width - 12.0);
        let expected_center = y + 12.0 + TypeRole::Prompt.metrics().line_height * 0.5;
        assert!((icon_rect.y + icon_rect.h * 0.5 - expected_center).abs() < 0.01);
        let first_text = frame.commands.iter().find_map(|c| match c {
            vf_gpui::scene::DrawCommand::Text { x: tx, y: ty, text, .. }
                if entry_post.body.starts_with(text.as_str()) => Some((*tx, *ty)),
            _ => None,
        }).expect("user post text");
        assert_eq!(first_text.1, y + 12.0);
    }

    #[test]
    fn team_posts_keep_the_stream_rhythm() {
        let mut team = TeamState::new(serde_json::from_value(json!({
            "team": 1, "lead": "s-lead",
            "members": [
                {"session": "s-lead", "name": "Lead", "lead": true, "status": "active"},
                {"session": "s-a", "name": "Ada", "status": "active"}
            ],
            "main": [
                {"type": "post", "message": 42, "to": "lead", "body": PROMPT, "created_ms": 1_000},
                {"type": "post", "message": 43, "from": "s-lead", "to": "user", "body": "Queued the build.", "created_ms": 2_000},
                {"type": "post", "message": 44, "from": "s-lead", "to": "user", "body": "It passed.", "created_ms": 2_500},
                {"type": "post", "message": 45, "from": "s-a", "to": "user", "body": "Logs are clean.", "created_ms": 3_000},
                {"type": "post", "message": 46, "to": "lead", "body": "Ship it", "created_ms": 4_000}
            ]
        })).unwrap());
        let lead = ClientState::new(false);
        let stage = Rect::new(0.0, 0.0, 1440.0, 1200.0);
        let mut scene = SceneBuilder::new(stage.w, stage.h, 2.0);
        render(&mut scene, &Palette2026::light(), &Fixed, &mut team, &lead, &mut StreamFold::default(),
            stage, 0.0, 0.0, 900, 13_001, 0, false, 0.0, None, false, &mut Vec::new(),
            None, false, false);
        let frame = scene.finish();
        let post = |id: i64| frame.hit_regions.iter()
            .find(|h| h.id == format!("team:post_hover:{id}"))
            .map(|h| h.rect)
            .unwrap_or_else(|| panic!("post {id}"));
        // Gaps above each post: another author, the same author again, another author, the user.
        let cases = [(42, 43, 12.0), (43, 44, 8.0), (44, 45, 12.0), (45, 46, 24.0)];
        for (above, below, want) in cases {
            let gap = post(below).y - post(above).bottom();
            assert!((gap - want).abs() < 0.01, "{above} to {below}: gap {gap}, want {want}");
        }
    }

    #[test]
    fn team_question_multiline_detail_grows_card_and_aligns_bottom() {
        let long = "Clears all cached build artifacts across the workspace, rewrites the fixture index from the active branch, runs the full browser verification pass from scratch, and records a fresh baseline before resuming the paused turn.";
        let team = TeamState::new(serde_json::from_value(json!({
            "team": 1, "lead": "s-lead",
            "members": [
                {"session": "s-lead", "name": "Lead", "lead": true, "status": "active"},
                {"session": "s-a", "name": "Ada", "status": "active"}
            ],
            "main": [
                {
                    "type": "post",
                    "message": 70,
                    "from": "s-a",
                    "to": "user",
                    "body": "Which build strategy should run next?",
                    "created_ms": 1_000,
                    "needs_reply": true,
                    "options": [
                        {"id": "fast", "label": "Keep base", "detail": "Fast"},
                        {"id": "replay", "label": "Replay commits", "detail": "Keeps linear history with no extra merge commit."},
                        {"id": "rebuild", "label": "Rebuild cache", "detail": long}
                    ]
                }
            ]
        })).unwrap());
        let post = match &team.snapshot.main[0] {
            TeamMainEntry::Post(p) => p,
            _ => panic!("expected post entry"),
        };
        let pal = Palette2026::light();
        let measurer = vf_gpui::text::CachedTextMeasurer::new();
        let (ui, meta) = (TypeRole::Ui.metrics(), TypeRole::Meta.metrics());
        for (width, coarse) in [(560.0, false), (360.0, true)] {
            let text_width = width - 2.0 * CARD_PAD_X - (8.0 + 14.0 + 8.0) - 8.0;
            let want = OptionText::new("Rebuild cache", Some(long)).layout(&measurer, text_width, coarse);
            assert!(want.detail_lines.len() >= 3, "width={width}: expected >= 3 detail lines");
            let mut scene = SceneBuilder::new(800.0, 900.0, 1.0);
            let card_bottom = question(
                &mut scene, &pal, &measurer, &team, post, "Ada", 40.0, 20.0, width, coarse, coarse, 5_000, None,
            );
            let frame = scene.finish();
            let rows: Vec<Rect> = frame.hit_regions.iter()
                .filter(|h| h.action == "team:ask_option")
                .map(|h| h.rect)
                .collect();
            assert_eq!(rows.len(), 3, "width={width}");
            assert_eq!(rows[0].h, crate::ui::option_row::single_line_height(coarse), "width={width}");
            assert_eq!(
                rows[2].h,
                crate::ui::option_row::two_line_height(coarse) + (want.detail_lines.len() - 1) as f32 * meta.line_height,
                "width={width}: multiline option height"
            );
            for pair in rows.windows(2) {
                assert!((pair[1].y - pair[0].bottom() - OPTION_GAP).abs() < 0.01, "width={width}: option gap");
            }
            assert!((card_bottom - rows[2].bottom() - CARD_PAD_Y).abs() < 0.01, "width={width}: card bottom aligns");
            let label_y = frame.all_commands().find_map(|cmd| match cmd {
                DrawCommand::Text { y, text, .. } if text == "Rebuild cache" => Some(*y),
                _ => None,
            }).expect("label");
            let label_cy = label_y + ui.line_height * 0.5;
            let badge_cy = frame.all_commands().find_map(|cmd| match cmd {
                DrawCommand::Text { y, line_height, text, .. } if text == "3" => Some(*y + *line_height * 0.5),
                _ => None,
            }).expect("badge 3");
            assert!((badge_cy - label_cy).abs() <= 0.5, "width={width}: badge centers on label line");
            for line in &want.detail_lines {
                assert!(
                    frame.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text == line)),
                    "width={width}: missing wrapped detail line {line:?}"
                );
            }
        }
    }
}

#[cfg(all(test, feature = "visual-fixture"))]
mod fixture_tests {
    use super::*;
    use vf_gpui::scene::DrawCommand;
    use vf_gpui::theme::ThemeMode;

    #[test]
    fn question_rows_keep_the_option_gap_and_fill_the_measured_card() {
        for (vw, vh, touch) in [(1440.0, 900.0, false), (390.0, 844.0, true)] {
            let mut app = crate::app::VfWebApp::new(ThemeMode::Light, false);
            app.set_reduced_motion(true);
            if touch {
                app.set_input_modality(crate::state::InputModality { coarse_pointer: true, can_hover: false });
            }
            app.load_demo_state("team-question");
            let _ = app.render_frame(vw, vh, 2.0);
            let frame = app.render_frame(vw, vh, 2.0).scene;
            let text_y = |needle: &str| frame.all_commands().find_map(|cmd| match cmd {
                DrawCommand::Text { y, text, .. } if text == needle => Some(*y),
                _ => None,
            }).unwrap_or_else(|| panic!("{vw}: no {needle}"));
            let row_h = crate::ui::option_row::single_line_height(touch);
            let label_inset = (row_h - TypeRole::Ui.metrics().line_height) * 0.5;
            let (ship, hold) = (text_y("Ship") - label_inset, text_y("Hold") - label_inset);
            assert!((hold - (ship + row_h) - OPTION_GAP).abs() <= 0.25, "{vw}: rows {ship} and {hold}");
            let card_ink = Palette2026::for_mode(ThemeMode::Light).pause_card.to_css();
            let card = frame.all_commands().find_map(|cmd| match cmd {
                DrawCommand::FillRect { rect, color, .. } if *color == card_ink && rect.y < ship && rect.bottom() > hold => Some(*rect),
                _ => None,
            }).unwrap_or_else(|| panic!("{vw}: no question card"));
            assert!((card.bottom() - (hold + row_h) - CARD_PAD_Y).abs() <= 0.25, "{vw}: card ends {} after the last row", card.bottom() - hold - row_h);
        }
    }
}
