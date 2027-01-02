use vf_harness_proto::events::RunPhase;

use crate::app::VfWebApp;
use crate::deck::DeckViewModel;
use crate::launchpad::ModelResidency;
use crate::pulse::PulseState;

fn recipient_flash(elapsed: u64) -> f32 {
    match elapsed {
        0..=150 => elapsed as f32 / 150.0,
        151..=399 => (400 - elapsed) as f32 / 250.0,
        _ => 0.0,
    }
}

pub(crate) fn build_deck_vm(
    app: &VfWebApp,
    pulse: PulseState,
    input_text: String,
    disabled: bool,
    is_team: bool,
    is_launchpad: bool,
) -> DeckViewModel {
    let team_launchpad = is_launchpad && app.is_team_launchpad();
    let preset = app.team_preset();
    let running = if let Some(team) = &app.team {
        !team.active_local_stop_targets().is_empty()
    } else { pulse.shows_work() || app.state.has_pending_sandbox_grant()
        || app
            .state
            .active_branch_id()
            .and_then(|b| app.state.active_runs.get(b))
            .is_some_and(|r| r.phase == RunPhase::Running) };
    let model_name = app
        .state
        .model_selection
        .as_ref()
        .map_or_else(|| "Qwen3.8-27B".to_owned(), |m| m.model.clone());
    let model_effort = app
        .state
        .model_selection
        .as_ref()
        .map(|m| {
            let named = app.state.models.iter().any(|o| o.id == m.model && !o.efforts.is_empty());
            (named || m.effort != vf_harness_proto::models::Effort::Auto)
                .then(|| m.effort.as_str().to_owned())
        })
        .unwrap_or_else(|| Some("High".to_owned()));
    let ctx_frac = app.state.context.as_ref().map_or(0.0, |c| {
        let win = c.window.unwrap_or(0);
        let used = c.used.unwrap_or(0);
        if win > 0 { (used as f32 / win as f32).clamp(0.0, 1.0) } else { 0.0 }
    });
    let handoff_frac = app.state.context.as_ref().map_or(0.60, |c| {
        let win = c.window.unwrap_or(0);
        let eff = c.effective.unwrap_or((win * 60) / 100);
        if win > 0 {
            (eff as f32 / win as f32).clamp(0.1, 0.95)
        } else {
            0.60
        }
    });
    let permission_mode = preset.is_none().then(|| app.state.permissions.as_ref().map(|p| p.mode)).flatten();
    let perm_label = match preset {
        Some(preset) => preset.label().to_owned(),
        None => crate::state::permission_label(permission_mode.unwrap_or(crate::state::PermissionMode::Ask)).to_owned(),
    };
    let ask_allows_custom = app
        .state
        .active_question()
        .is_some_and(|q| q.question.allow_custom);
    let team_target_running = app.team.as_ref().is_some_and(|team| team.selected_target_running());
    let reply = app.team.as_ref().and_then(|team| team.reply_to.as_ref());
    let placeholder = if let Some(team) = &app.team {
        team.composer_placeholder_for(team_target_running)
    } else if team_launchpad {
        "Brief the team".to_owned()
    } else if app.ask_other_active || ask_allows_custom {
        "Answer".to_owned()
    } else if app.plan_revising {
        "Revise the plan".to_owned()
    } else {
        crate::composer::composer_placeholder(&app.state, app.state.active_branch_id().unwrap_or("main")).to_owned()
    };

    let show_model_controls = !app.state.model_catalog_unavailable();
    let approval = if is_team || team_launchpad || app.state.active_approval().is_none() {
        crate::deck::DeckApproval::None
    } else if app.composer.deny_and_steer_focused {
        crate::deck::DeckApproval::DenyAndSteer
    } else {
        crate::deck::DeckApproval::Waiting
    };

    use crate::deck::SendState;
    let send = if is_team || team_launchpad {
        if app.team.as_ref().is_some_and(|team| team.snapshot.archived || team.snapshot.team == 0) {
            SendState::Empty
        } else if team_launchpad && (app.state.model_catalog_unavailable() || app.state.model_selection.is_none()) {
            let reason = if app.state.models_reachable { "No model" } else { "Engine unreachable" };
            SendState::Blocked { reason: reason.to_owned() }
        } else if disabled {
            SendState::Empty
        } else {
            let files = draft_attachments(app);
            if let Some(state) = upload_state(&files) {
                state
            } else if let Some(reason) = app.team_send_blocked() {
                SendState::Blocked { reason }
            } else if input_text.trim().is_empty() && files.is_empty() {
                SendState::Empty
            } else {
                SendState::Ready
            }
        }
    } else { send_state(app) };
    DeckViewModel {
        pulse,
        keys: crate::ui::Keycaps::new(app.key_router.control_is_mod()).with_hover(app.modality.can_hover),
        input_text,
        placeholder,
        running,
        is_team,
        team_launchpad,
        reply_bound: reply.is_some(),
        wider_project_guards: team_launchpad && app.state.permissions.is_some_and(|p| p.has_wider_project_guards)
            && preset != Some(crate::app::team::TeamPresetOption::Full),
        recipient_label: is_team.then(|| {
            if let Some((_, sender)) = reply { return sender.clone(); }
            let picked: Vec<String> = app
                .team
                .as_ref()
                .map(|t| {
                    t.recipient_chips()
                        .into_iter()
                        .filter(|c| c.selected)
                        .map(|c| format!("@{}", c.label))
                        .collect()
                })
                .unwrap_or_default();
            match picked.as_slice() {
                [] => "@Lead".to_owned(),
                [one] => one.clone(),
                [one, two] => format!("{one} {two}"),
                [one, rest @ ..] => format!("{one} +{}", rest.len()),
            }
        }),
        recipient_flash: app.team.as_ref().and_then(|team| team.recipient_flash_at)
            .filter(|_| !app.reduced_motion)
            .map_or(0.0, |start| recipient_flash(app.now_ms.saturating_sub(start))),
        model_effort,
        model_residency: deck_residency(app, &model_name),
        model_name,
        show_model_controls,
        permission_label: perm_label,
        permission_mode,
        has_session_rules: !app.state.session_rules.is_empty(),
        context_fraction: ctx_frac,
        handoff_fraction: handoff_frac,
        handing_off: app.state.handoff_writing(),
        context_popover_open: app.composer.usage_popover_open,
        context_popover: build_context_popover(app, ctx_frac, running),
        menu: build_deck_menu(app, is_team, is_launchpad),
        disabled,
        is_launchpad,
        workspace_git: app.state.workspace_diff.as_ref().is_some_and(|d| d.git),
        workspace_worktree: app.launchpad_worktree,
        border_pulse: app.deck_border_pulse(),
        queue_editing: app
            .composer
            .draft_for(app.state.session.as_ref().map_or("", |s| s.uid.as_str()), app.state.active_branch_id().unwrap_or("main"))
            .editing_queue_id
            .is_some(),
        queue_only: app.state.active_branch_id().is_some_and(|b| app.state.run_is_summary(b)),
        run_send: if is_team {
            team_target_running.then_some("Steer")
        } else {
            run_send(app, running && !team_launchpad && approval == crate::deck::DeckApproval::None)
        },
        approval,
        input_extra_h: 0.0,
        attachable: !disabled && app.active_composer_draft_key().is_some(),
        model_menu: (app.composer.model_menu_open && !is_team && show_model_controls).then(|| {
            let draft_has_image = draft_attachments(app).iter().any(|a| a.mime.starts_with("image/"));
            crate::bridge::build_model_menu(&app.state, draft_has_image)
        }),
        send,
        focused: app.composer.focused && !app.has_modal_overlay() && app.fold.pause_focus.is_none(),
        drop_target: app.composer.drop_target_active,
    }
}

/// Lines the draft takes in a text area `width` wide. The wrap the host's own text field reports
/// for this draft and width wins, so the text area holds exactly the lines it shows. Without one
/// the measured wrap stands in.
pub(crate) fn composer_lines(app: &VfWebApp, text: &str, width: f32) -> usize {
    use vf_gpui::text::TextMeasurer;
    if text.is_empty() {
        return 1;
    }
    if let Some(lines) = app.composer.dom_wrap.as_ref().and_then(|wrap| wrap.lines_for(text, width)) {
        return lines.max(1);
    }
    let prompt = crate::tokens::TypeRole::Prompt.metrics();
    crate::browser_measure::LiveMeasurer::new(&app.measurer)
        .wrap_lines(text, width.max(1.0), prompt.size, false, vf_gpui::scene::FontWeight::Regular)
        .len()
        .max(1)
}

/// Lines the deck in the stream shows before its text area scrolls: half the stage, in whole
/// lines, and never fewer than five.
pub(crate) fn flow_max_lines(stage_h: f32) -> usize {
    let line_h = crate::tokens::TypeRole::Prompt.metrics().line_height;
    ((stage_h * 0.5 / line_h).floor() as usize).max(5)
}

/// How far the deck in the stream grows upward for the draft, and whether its text area scrolls.
pub(crate) fn flow_input_growth(app: &VfWebApp, text: &str, width: f32, stage_h: f32) -> (f32, bool) {
    let line_h = crate::tokens::TypeRole::Prompt.metrics().line_height;
    let lines = composer_lines(app, text, width);
    let max_lines = flow_max_lines(stage_h);
    ((lines.min(max_lines) - 1) as f32 * line_h, lines > max_lines)
}

/// The primary key label for a draft the working run can take. `None` keeps `Stop`.
fn run_send(app: &VfWebApp, solo_running: bool) -> Option<&'static str> {
    use crate::composer::ComposerRoute;
    let (Some(session), Some(branch)) = (app.state.session.as_ref(), app.state.active_branch_id()) else {
        return None;
    };
    if !solo_running {
        return None;
    }
    if app.composer.draft_for(&session.uid, branch).editing_queue_id.is_some() {
        return Some("Save");
    }
    match crate::composer::composer_route(&app.state, branch) {
        ComposerRoute::Steer { .. } => Some("Steer"),
        ComposerRoute::Queue => Some("Queue"),
        ComposerRoute::Prompt | ComposerRoute::Reply { .. } | ComposerRoute::Inspect { .. } | ComposerRoute::StopOnly => None,
    }
}

fn draft_attachments(app: &VfWebApp) -> Vec<crate::composer::DraftAttachment> {
    app.active_draft_attachments()
}

/// The chip's dot follows the reported state of the model named on it.
fn deck_residency(app: &VfWebApp, model_name: &str) -> Option<ModelResidency> {
    let model = app.state.models.iter().find(|model| model.id == model_name)?;
    crate::bridge::model_residency(model, String::new)
}

/// The send key waits for uploads and refuses a draft the model cannot read.
fn send_state(app: &VfWebApp) -> crate::deck::SendState {
    use crate::composer::AttachmentUploadState;
    if app.state.model_catalog_unavailable() {
        let reason = if !app.state.models_reachable {
            "Engine unreachable"
        } else {
            "No model"
        };
        return crate::deck::SendState::Blocked {
            reason: reason.to_owned(),
        };
    }
    let attachments = draft_attachments(app);
    if let Some(state) = upload_state(&attachments) {
        return state;
    }
    if crate::bridge::draft_blocked_by_modality(&app.state, &attachments) {
        let model = crate::bridge::selected_model(&app.state).map_or("", |m| m.id.as_str());
        return crate::deck::SendState::Blocked {
            reason: format!("{model}  text only"),
        };
    }
    if app
        .state
        .active_question()
        .is_some_and(|q| !q.question.allow_custom)
    {
        return crate::deck::SendState::Empty;
    }
    let text_empty = match (app.state.session.as_ref(), app.state.active_branch_id()) {
        (Some(session), Some(branch)) => app.composer.draft_for(&session.uid, branch).text.trim().is_empty(),
        _ => true,
    };
    let has_ready = attachments
        .iter()
        .any(|a| matches!(a.state, AttachmentUploadState::Ready { .. }));
    if text_empty && !has_ready {
        return crate::deck::SendState::Empty;
    }
    crate::deck::SendState::Ready
}

/// The send key waits while a file uploads and names the first file that failed.
fn upload_state(files: &[crate::composer::DraftAttachment]) -> Option<crate::deck::SendState> {
    use crate::composer::AttachmentUploadState;
    if files.iter().any(|a| matches!(a.state, AttachmentUploadState::Uploading { .. })) {
        return Some(crate::deck::SendState::Uploading);
    }
    files.iter().find_map(|file| match &file.state {
        AttachmentUploadState::Failed { message } => {
            Some(crate::deck::SendState::Blocked { reason: format!("{}  {message}", file.name) })
        }
        _ => None,
    })
}

/// The context popover reads the window, the line, a pending preset and the cache: a fresh
/// probe first, then the last model call's usage. A probe that reports the cache off wins over
/// usage counts.
pub(crate) fn build_context_popover(app: &VfWebApp, fraction: f32, running: bool) -> crate::deck_popovers::ContextPopover {
    use crate::deck_popovers::CacheLine;
    use crate::state::CacheProbeStatus;
    let ctx = app.state.context.as_ref();
    let window = ctx.and_then(|c| c.window).filter(|&w| w > 0);
    // The line and the solid preset show what is in effect. A preset picked during a run is
    // drawn dashed until the run takes it.
    let pending = ctx
        .and_then(|c| c.pending.as_ref())
        .and_then(|p| p.ratio)
        .filter(|_| running);
    let preset = ctx.map_or(60, |c| c.ratio);
    let probe = app.state.context_probe.as_ref().map(|(_, p)| p);
    // A finished model call leaves usage behind. Before it, a zero share is the first turn.
    let ran = app.state.usage_detail.is_some();
    let cache = if probe.is_some_and(|p| p.status == CacheProbeStatus::Disabled) {
        Some(CacheLine::Off)
    } else {
        probe
            .filter(|p| p.status == CacheProbeStatus::Estimated)
            .and_then(|p| Some((p.reusable_tokens?, p.input_tokens.filter(|&t| t > 0)?)))
            .or_else(|| {
                let u = app.state.usage_detail.as_ref()?;
                let read = u.cache_read_tokens?;
                let prompt = crate::state::prompt_token_total(u.input_tokens, u.cache_read_tokens, u.cache_write_tokens);
                (prompt > 0).then_some((read, prompt))
            })
            .and_then(|(reused, prompt)| {
                if reused > 0 {
                    let percent = ((reused as f64 / prompt as f64) * 100.0).round().clamp(0.0, 100.0) as u8;
                    Some(CacheLine::Hit { percent, tokens: reused })
                } else {
                    ran.then_some(CacheLine::Zero)
                }
            })
    };
    let handoff_fraction = app.handoff_tick.value(
        window.map_or(0.6, |_| f32::from(preset) / 100.0),
        app.now_ms,
        app.reduced_motion,
    );
    let cached_fraction = match (window, cache) {
        (Some(w), Some(CacheLine::Hit { tokens, .. })) => Some(tokens as f32 / w as f32),
        _ => None,
    };
    crate::deck_popovers::ContextPopover {
        fraction,
        cached_fraction,
        handoff_fraction,
        preset,
        pending,
        used: ctx.and_then(|c| c.used),
        window,
        hard: ctx.and_then(|c| c.hard),
        cache,
        running,
        hand_off: app.can_hand_off(),
        speed: speed_section(app),
        ..Default::default()
    }
}

pub(crate) fn build_member_context_popover(
    app: &VfWebApp,
    session_uid: &str,
) -> Option<crate::deck_popovers::ContextPopover> {
    use crate::deck_popovers::{CacheLine, SpeedSection};
    let team = app.team.as_ref()?;
    let member = team
        .snapshot
        .members
        .iter()
        .find(|m| m.session == session_uid)?;
    let window = member.context_window.filter(|&w| w > 0);
    let used = team.effective_member_context_used(member);
    let fraction = window.map_or(0.0, |w| (used.unwrap_or(0) as f32 / w as f32).clamp(0.0, 1.0));
    let running = crate::bridge::team::member_has_live_run(member);
    let preset = member.context_ratio.unwrap_or(60);
    let pending = member.context_pending_ratio.filter(|_| running);
    let handoff_fraction = member
        .context_effective
        .zip(window)
        .map(|(eff, win)| (eff as f32 / win as f32).clamp(0.1, 0.95))
        .unwrap_or_else(|| (f32::from(preset) / 100.0).clamp(0.1, 0.95));
    let cache = match (member.cache_read_tokens, member.prompt_tokens) {
        (Some(reused), Some(prompt)) if prompt > 0 => {
            if reused > 0 {
                let percent = ((reused as f64 / prompt as f64) * 100.0)
                    .round()
                    .clamp(0.0, 100.0) as u8;
                Some(CacheLine::Hit { percent, tokens: reused })
            } else {
                Some(CacheLine::Zero)
            }
        }
        _ => None,
    };
    let cached_fraction = match (window, cache) {
        (Some(w), Some(CacheLine::Hit { tokens, .. })) => Some(tokens as f32 / w as f32),
        _ => None,
    };
    let read_only = member.status == "exited" || team.snapshot.archived;
    let hand_off = !read_only
        && !running
        && !app.address_loading
        && matches!(app.state.connection, crate::state::ConnectionStatus::Connected);
    Some(crate::deck_popovers::ContextPopover {
        fraction,
        cached_fraction,
        handoff_fraction,
        preset,
        pending,
        used,
        window,
        hard: None,
        cache,
        running,
        hand_off,
        speed: SpeedSection {
            session: member.speed,
            last_turn: member.last_turn_speed,
        },
        member_name: Some(team.member_name(session_uid).to_owned()),
        member_is_lead: member.lead || member.session == team.snapshot.lead,
        member_session: Some(session_uid.to_owned()),
        member_model: member.model.as_deref().map(str::trim).filter(|m| !m.is_empty()).map(str::to_owned),
        model_menu_open: app.team_model_menu_open && app.team_context_member.as_deref() == Some(session_uid),
        read_only,
        prefer_below: true,
    })
}

/// A single session reads the kernel's session sums. A team adds the sums of every member,
/// the lead and retired members included. `Last turn` is the newest turn on the path with a
/// measured call, the turn whose receipt shows rates.
pub(crate) fn speed_section(app: &VfWebApp) -> crate::deck_popovers::SpeedSection {
    let session = match &app.team {
        Some(team) => team
            .snapshot
            .members
            .iter()
            .filter_map(|member| member.speed)
            .reduce(|mut sum, speed| {
                sum += speed;
                sum
            }),
        None => app.state.session_speed,
    };
    crate::deck_popovers::SpeedSection {
        session,
        last_turn: app.state.active_branch_path().into_iter().rev()
            .find_map(|node| app.state.turn_summaries.get(&node.id)?.speed),
    }
}

pub(crate) fn build_deck_menu(app: &VfWebApp, is_team: bool, is_launchpad: bool) -> Option<crate::deck::DeckMenu> {
    use crate::deck::{DeckMenu, DeckMenuItem, DeckMenuKind};
    let item = |label: &str, detail: Option<String>, checked: bool, action: Option<(&str, &str)>| DeckMenuItem {
        label: label.to_owned(),
        detail,
        checked,
        action: action.map(|(a, p)| (a.to_owned(), p.to_owned())),
        disabled: false,
        switch: false,
    };
    // An empty conversation ends its permission menu with the switch to the other kind of run.
    let switch_row = |team: bool| {
        let (label, detail, mode) = if team {
            ("Single agent", "One agent with Plan and Ask modes", "single")
        } else {
            ("Team", "A lead hands work to members", "team")
        };
        DeckMenuItem { switch: true, ..item(label, Some(detail.to_owned()), false, Some(("launchpad:mode", mode))) }
    };
    let can_switch = is_launchpad && !is_team && app.is_empty_launchpad() && app.team_available();
    if is_team && app.recipient_menu_open {
        let chips = app.team.as_ref().map(|t| t.recipient_chips()).unwrap_or_default();
        let enabled = app.team.as_ref().is_some_and(|t| t.snapshot.receive_external);
        let mut items: Vec<_> = chips.iter().map(|c| {
            item(&format!("@{}", c.label), None, c.selected, Some(("team:toggle_recipient", &c.target)))
        }).collect();
        items.push(item("Posts from other teams", None, enabled,
            Some(("team:toggle_external_inbox", if enabled { "off" } else { "on" }))));
        return Some(DeckMenu { kind: DeckMenuKind::Recipient, items, session_rules: Vec::new() });
    }
    if is_launchpad && app.workspace_menu_open && !is_team && !app.is_team_launchpad() {
        let wt = app.launchpad_worktree;
        return Some(DeckMenu {
            kind: DeckMenuKind::Workspace,
            items: vec![
                item("In place", None, !wt, Some(("launchpad:set_workspace", "in_place"))),
                item("Worktree", None, wt, Some(("launchpad:set_workspace", "worktree"))),
            ],
            session_rules: Vec::new(),
        });
    }
    if app.permission_menu_open {
        if let Some(preset) = app.team_preset() {
            use crate::app::team::TeamPresetOption;
            let mut items = Vec::new();
            if !is_team {
                for choice in TeamPresetOption::ALL {
                    if choice != TeamPresetOption::Full || app.team_full_allowed() {
                        items.push(item(choice.label(), None, choice == preset, Some(("launchpad:team_preset", choice.as_str()))));
                    }
                }
            }
            items.push(item("Sandbox", Some(preset.sandbox().to_owned()), false, None));
            if !is_team && preset != TeamPresetOption::Full && app.state.permissions.is_some_and(|p| p.has_wider_project_guards) {
                items.push(item("Project guards allow wider access than this preset.", None, false, None));
            }
            if can_switch {
                items.push(switch_row(true));
            }
            return Some(DeckMenu { kind: DeckMenuKind::Permission, items, session_rules: Vec::new() });
        }
        use crate::state::PermissionMode;
        let perms = app.state.permissions.as_ref();
        let mode = perms.map_or(PermissionMode::Ask, |p| p.mode);
        let mut items = Vec::with_capacity(6);
        for (choice, detail) in [
            (PermissionMode::Plan, "Plans without changing files"),
            (PermissionMode::Ask, "Asks before commands and edits"),
            (PermissionMode::SandboxAuto, "Asks only to leave the sandbox"),
            (PermissionMode::FullAccess, "Runs without asking"),
        ] {
            if is_team && matches!(choice, PermissionMode::Plan | PermissionMode::SandboxAuto) {
                continue;
            }
            let current = mode == choice;
            // A host without the approval guard reports no permissions and has nothing to switch.
            let action = Some(if current { ("composer:permission_current", "") } else { ("composer:set_permission", choice.as_str()) })
                .filter(|_| perms.is_some());
            let mut row = item(crate::state::permission_label(choice), Some(detail.to_owned()), current, action);
            // Sandbox auto needs an OS sandbox, which this host lacks.
            if choice == PermissionMode::SandboxAuto && perms.is_some_and(|p| !p.sandbox_available) {
                row.detail = Some("No sandbox on this platform".to_owned());
                row.action = None;
                row.disabled = true;
            }
            items.push(row);
        }
        if let Some(p) = perms {
            let (sandbox, network) = p.effective_boundary();
            let sandbox = match sandbox {
                vf_harness_proto::ext::SandboxMode::ReadOnly => "read only",
                vf_harness_proto::ext::SandboxMode::WorkspaceWrite => "workspace write",
                vf_harness_proto::ext::SandboxMode::DangerFullAccess => "none",
            };
            let network = if network { "network on" } else { "network off" };
            let fact = if p.sandbox_available { format!("{sandbox}, {network}") } else { "unavailable".to_owned() };
            items.push(item("Sandbox", Some(fact), false, None));
        }
        if can_switch {
            items.push(switch_row(false));
        }
        return Some(DeckMenu {
            kind: DeckMenuKind::Permission,
            items,
            session_rules: app.state.session_rules.clone(),
        });
    }
    None
}


#[cfg(test)]
mod speed_tests;
