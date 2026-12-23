use super::*;

impl VfWebApp {
    /// Opening or closing a row grows the stream below it. Stop following the tail so the row
    /// the reader clicked stays where it is on screen.
    pub(super) fn pin_stream_for_toggle(&mut self) {
        let scroll = &mut self.transcript_scroll;
        if scroll.follow_tail {
            scroll.follow_tail = false;
            scroll.anchor_id = Some("stream".to_owned());
            scroll.anchor_offset_in_item = scroll.scroll_y;
        }
    }

    pub(crate) fn handle_hit_action(&mut self, action: &str, payload: &str, intents: &mut Vec<ClientIntent>) -> bool {
        self.note_motion_event();
        let session_uid = self
            .state
            .session
            .as_ref()
            .map(|s| s.uid.clone())
            .unwrap_or_default();
        let branch_id = self.state.active_branch_id().unwrap_or("main").to_owned();

        if self.tree_action(action, payload, intents) { return true; }
        if (self.team.is_some() || self.state.is_read_only_member())
            && (matches!(action, "turn:rewind" | "rollback:open"))
        {
            return true;
        }
        if action == "turn:details" || action.starts_with("detail:") {
            self.detail_action(action, payload, intents);
            return true;
        }
        if action.starts_with("proc:") {
            match action {
                "proc:toggle" => {
                    self.processes.open = !self.processes.open && self.state.running_jobs() > 0;
                    self.processes.selected = None;
                }
                "proc:close" => self.processes.open = false,
                "proc:locate" => {
                    if let Some(job) = self.state.jobs.get(payload) {
                        let locate = format!("{session_uid}\n{}\n{}", job.branch_id, job.call_node_id);
                        self.processes.open = false;
                        self.open_message_hit(&locate, intents);
                    }
                }
                "proc:wake" => {
                    self.open_message_hit(&format!("{session_uid}\n{branch_id}\n{payload}"), intents);
                }
                "proc:toggle_output" => {
                    if let Ok(node_id) = payload.parse::<i64>()
                        && let Some(tail) = self.fold.commands.get_mut(&node_id)
                    {
                        tail.expanded = !tail.expanded;
                        if !tail.expanded {
                            tail.scroll(f32::MAX);
                        }
                        self.pin_stream_for_toggle();
                    }
                }
                "proc:stop" => self.stop_jobs(Some(payload), intents),
                "proc:stop_all" => self.stop_jobs(None, intents),
                "proc:stop_for_rollback" => {
                    if !self.processes.stopping_all
                        && !self.is_offline()
                        && !self.state.is_read_only_member()
                        && let Some(dialog) = self.rollback.as_mut()
                        && dialog.plan.running_jobs > 0
                    {
                        self.processes.rewind_after_stop = Some(dialog.plan.plan_id.clone());
                        dialog.stopping_jobs = true;
                        self.stop_jobs(None, intents);
                    }
                }
                _ => {}
            }
            return true;
        }
        if action.starts_with("review:") {
            self.handle_review_action(action, payload, intents);
            return true;
        }

        if action == "toast:dismiss" {
            if self.undo_toast.as_ref().is_some_and(|toast| toast.action == "sessions:unarchive") {
                self.undo_toast = None;
                self.archive_undo = None;
            }
            self.state.toast = None;
            self.state.toast_action = None;
            return true;
        }
        if action == "rail:scrim" {
            self.panels.drawer_left_open = false;
            return true;
        }
        if action == "topbar:sidebar" {
            self.toggle_sidebar_left();
            return true;
        }
        if action == "topbar:cmdk" {
            if payload == "rail" {
                self.panels.drawer_left_open = false;
            }
            self.command_palette_open = !self.command_palette_open;
            self.command_palette_selected = 0;
            self.palette_query.clear();
            if self.command_palette_open && !self.state.skills_loaded && !session_uid.is_empty() {
                intents.push(ClientIntent::FetchWorkspaceSkills { session_uid });
            }
            return true;
        }
        if action == "topbar:changes" {
            if !payload.is_empty() {
                self.right_stage = crate::inspector::RightStageMode::Changes;
                self.panels.drawer_left_open = false;
                self.expanded_diffs.insert(payload.to_owned());
                self.collapsed_diffs.remove(payload);
                // Scroll drawer to the selected file card
                let (_, files) = crate::bridge::build_changes(&self.state);
                let default_open = files.len() <= 3;
                let mut offset = 0.0_f32;
                for f in &files {
                    if f.path == payload {
                        break;
                    }
                    let exp = if default_open {
                        !self.collapsed_diffs.contains(&f.path)
                    } else {
                        self.expanded_diffs.contains(&f.path)
                    };
                    let rows = if exp { f.preview_lines.len().min(12) } else { 0 };
                    let bh = if rows == 0 { 0.0 } else { 8.0 + rows as f32 * 20.0 };
                    offset += 34.0 + bh + 10.0;
                }
                self.diff_scroll_y = offset;
                return true;
            }
            let next = if matches!(self.right_stage, crate::inspector::RightStageMode::Changes) {
                crate::inspector::RightStageMode::Closed
            } else {
                crate::inspector::RightStageMode::Changes
            };
            let opening = matches!(next, crate::inspector::RightStageMode::Changes);
            self.right_stage = next.clone();
            if opening {
                self.panels.drawer_left_open = false;
            }
            // Switching tabs inside an open drawer does not slide it again.
            return true;
        }
        if action == "palette:close" {
            self.command_palette_open = false;
            self.palette_query.clear();
            return true;
        }
        if action == "palette:slash" {
            self.command_palette_open = false;
            self.palette_query.clear();
            self.run_palette_command(payload, &session_uid, &branch_id, intents);
            return true;
        }
        if action == "inspector:close" || action == "inspector:scrim" {
            self.close_right_stage_by_user();
            return true;
        }
        if action == "inspector:maximize" {
            if matches!(self.right_stage, crate::inspector::RightStageMode::PluginPanel { .. }) {
                self.plugin_views.full_stage = !self.plugin_views.full_stage;
                self.motion_cause = vf_gpui::motion::MotionCause::Epistemic;
            } else {
                self.inspector_maximized = !self.inspector_maximized;
            }
            return true;
        }
        if action == "inspector:tab" {
            let Some(next) = crate::inspector::RightStageMode::from_tab(payload) else {
                return true;
            };
            self.save_plugin_scroll();
            self.plugin_views.parents.clear();
            self.close_team_context_popover();
            if matches!(next, crate::inspector::RightStageMode::Team)
                && let Some(team) = &self.team
                && self.team_selected_member.is_none()
            {
                self.team_selected_member = Some(team.snapshot.lead.clone());
                self.peek_activity = crate::inspector::PeekActivity::for_team_member();
            }
            if !matches!(next, crate::inspector::RightStageMode::Team) {
                self.peek_stream = None;
            }
            self.right_stage = next;
            self.diff_scroll_y = 0.0;
            self.panels.drawer_left_open = false;
            return true;
        }
        if action == "team:peek" {
            let Some(team_id) = self.team.as_ref().and_then(|team| {
                team.snapshot
                    .members
                    .iter()
                    .any(|member| member.session == payload)
                    .then_some(team.snapshot.team)
            }) else {
                return true;
            };
            self.close_team_context_popover();
            if team_id > 0 {
                self.closed_team_panels.remove(&team_id);
            }
            self.pending_team_auto_open = None;
            let changed = self.team_selected_member.as_deref() != Some(payload);
            if changed {
                self.team_selected_member = Some(payload.to_owned());
                self.peek_activity = crate::inspector::PeekActivity::for_team_member();
                self.peek_stream = None;
                self.diff_scroll_y = 0.0;
            }
            self.right_stage = crate::inspector::RightStageMode::Team;
            self.panels.drawer_left_open = false;
            if !payload.is_empty() {
                intents.push(ClientIntent::LoadMemberPeek {
                    session_uid: payload.to_owned(),
                });
            }
            return true;
        }
        if action == "team:context" {
            if self.team_context_member.as_deref() == Some(payload) {
                self.close_team_context_popover();
            } else if self.team.as_ref().is_some_and(|team| {
                team.snapshot.members.iter().any(|m| m.session == payload)
            }) {
                self.close_team_context_popover();
                self.team_context_member = Some(payload.to_owned());
            }
            return true;
        }
        if action == "team:context_popover" || action == "team:model_menu_bg" {
            return true;
        }
        if action == "team:model_menu" {
            let can_pick = self.team_context_member.as_deref() == Some(payload)
                && self.can_pick_team_member_model(payload);
            self.team_model_menu_open = can_pick && !self.team_model_menu_open;
            self.team_model_menu_scroll = 0.0;
            if self.team_model_menu_open {
                intents.push(ClientIntent::RefreshModels);
            }
            return true;
        }
        if action == "team:select_model" {
            self.team_model_menu_open = false;
            self.team_model_menu_scroll = 0.0;
            if let Some((uid, model)) = payload.split_once(':')
                && !model.is_empty()
                && self.can_pick_team_member_model(uid)
            {
                let op_id = self.state.next_op_id();
                intents.push(ClientIntent::SelectModel {
                    session_uid: uid.to_owned(),
                    branch_id: "main".to_owned(),
                    expected_head: None,
                    model: model.to_owned(),
                    effort: None,
                    op_id,
                });
            }
            return true;
        }
        if action == "team:set_handoff" {
            if let Some((uid, pct_s)) = payload.split_once(':')
                && let Ok(pct) = pct_s.parse::<u8>()
            {
                let op_id = self.state.next_op_id();
                if let Some(team) = self.team.as_mut().filter(|t| !t.snapshot.archived)
                    && let Some(member) = team
                        .snapshot
                        .members
                        .iter()
                        .find(|m| m.session == uid && m.status != "exited")
                {
                    let running = crate::bridge::team::member_has_live_run(member);
                    if let Some(member_mut) = team
                        .snapshot
                        .members
                        .iter_mut()
                        .find(|m| m.session == uid && m.status != "exited")
                    {
                        if running {
                            member_mut.context_pending_ratio = Some(pct);
                        } else {
                            member_mut.context_ratio = Some(pct);
                            member_mut.context_pending_ratio = None;
                            if let Some(win) = member_mut.context_window {
                                member_mut.context_effective = Some((win * u64::from(pct)) / 100);
                            }
                        }
                    }
                    intents.push(ClientIntent::SetContextConfig {
                        session_uid: uid.to_owned(),
                        branch_id: "main".to_owned(),
                        limits: crate::state::PathContextLimits {
                            ratio: Some(pct),
                            ..Default::default()
                        },
                        op_id,
                    });
                }
            }
            return true;
        }
        if action == "team:handoff_now" {
            if !self.is_offline() && !self.address_loading {
                let can_compact = self.team.as_ref().is_some_and(|team| {
                    !team.snapshot.archived
                        && team.snapshot.members.iter().any(|m| {
                            m.session == payload
                                && m.status != "exited"
                                && !crate::bridge::team::member_has_live_run(m)
                        })
                });
                if can_compact {
                    let op_id = self.state.next_op_id();
                    self.close_team_context_popover();
                    intents.push(ClientIntent::Compact {
                        session_uid: payload.to_owned(),
                        branch_id: "main".to_owned(),
                        op_id,
                    });
                }
            }
            return true;
        }
        if action == "team:peek_tab" {
            if self.active_member_peek().is_some() {
                self.peek_activity.changes = payload == "changes";
            }
            return true;
        }
        if action == "team:peek_step" {
            if let Ok(node) = payload.parse() {
                self.peek_activity.fold.toggle_step(node, self.now_ms);
            }
            return true;
        }
        if action == "team:peek_work" {
            if let Some((node, segment)) = payload.split_once(':')
                && let (Ok(node), Ok(segment)) = (node.parse(), segment.parse())
            {
                self.peek_activity.fold.toggle_work((node, segment), self.now_ms);
            }
            return true;
        }
        if action == "team:peek_expand_preview" {
            self.peek_activity.fold.expanded_previews.insert(payload.to_owned());
            return true;
        }
        if action == "team:peek_turn_details" {
            if let Some(uid) = self.active_member_peek().map(str::to_owned) {
                let (turn, step) = payload.split_once(':').unwrap_or((payload, ""));
                if let Ok(turn) = turn.parse() {
                    self.open_member_turn_detail(&uid, turn, step.parse().ok(), intents);
                }
            }
            return true;
        }
        if action == "diff:toggle_file" {
            let (_, files) = crate::bridge::build_changes(&self.state);
            let default_open = files.len() <= 3 || self.file_has_review(payload);
            if default_open {
                if !self.collapsed_diffs.insert(payload.to_owned()) {
                    self.collapsed_diffs.remove(payload);
                }
            } else if !self.expanded_diffs.insert(payload.to_owned()) {
                self.expanded_diffs.remove(payload);
            }
            return true;
        }
        if action == "diff:expand" {
            if !self.full_diffs.insert(payload.to_owned()) {
                self.full_diffs.remove(payload);
            }
            return true;
        }
        if action == "diff:file_menu" {
            self.file_action_menu = if self.file_action_menu.as_deref() == Some(payload) {
                None
            } else {
                Some(payload.to_owned())
            };
            return true;
        }
        if matches!(action, "diff:line" | "diff:focus_line") {
            if let Some((path, idx_s)) = payload.rsplit_once(':')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                self.focused_diff_line = Some((path.to_owned(), idx));
                self.review_ui.focus = None;
            }
            return true;
        }
        if action == "diff:mention_file" {
            self.file_action_menu = None;
            self.insert_mention(payload, None, false, intents);
            if self.current_panes().right_overlay() {
                self.close_right_stage();
                self.composer.focused = true;
                intents.push(ClientIntent::FocusComposer);
            }
            return true;
        }
        if action == "diff:mention_line" {
            if let Some((path, line_s)) = payload.rsplit_once(':')
                && let Ok(line_no) = line_s.parse::<usize>()
            {
                self.insert_mention(path, Some(line_no), self.last_shift_down, intents);
                if self.current_panes().right_overlay() {
                    self.close_right_stage();
                    self.composer.focused = true;
                    intents.push(ClientIntent::FocusComposer);
                }
            }
            return true;
        }
        if action == "composer:set_handoff" {
            // The preset goes to the kernel. An idle branch shows the new line at once, and a
            // running one shows it as pending until its next safe step.
            if self.team.is_none()
                && let Ok(pct) = payload.parse::<u8>()
                && let Some(intent) = self.state.set_context_limits(crate::state::PathContextLimits {
                    ratio: Some(pct),
                    ..Default::default()
                })
            {
                let running = self.state.active_branch_id().is_some_and(|b| self.state.active_runs.contains_key(b));
                if !running && let Some(ctx) = self.state.context.as_mut() {
                    ctx.ratio = pct;
                    if let Some(win) = ctx.window {
                        ctx.effective = Some((win * u64::from(pct)) / 100);
                    }
                }
                intents.push(intent);
            }
            return true;
        }
        if action == "launchpad:slash" {
            self.composer.set_draft_text(&session_uid, &branch_id, payload.to_owned());
            return true;
        }
        if action == "launchpad:review_modified" {
            self.right_stage = crate::inspector::RightStageMode::Changes;
            self.panels.drawer_left_open = false;
            return true;
        }
        if action == "pulse:jump_approval" {
            let card = payload
                .split_once(':')
                .and_then(|(call_id, _)| call_id.parse::<i64>().ok())
                .and_then(|call_id| self.fold.approval_card_bounds.get(&call_id));
            if let Some(&(top, bottom)) = card {
                // Lands on the clamped offset in one frame. At the end of the stream it follows
                // the tail again, so output after the decision stays in view. The card keeps at
                // least 16 px from the top and from the Deck when it fits between them.
                self.scroll_motion = None;
                let total_h: f32 = self.last_transcript_metrics.iter().map(|item| item.height.max(0.0)).sum();
                let max_scroll = (total_h - self.last_transcript_viewport_h.max(0.0)).max(0.0);
                let visible = self.last_transcript_viewport_h - (self.stream_bottom_pad - 48.0).max(0.0);
                let lowest = (bottom + 16.0 - visible).min(top - 16.0);
                let scroll = &mut self.transcript_scroll;
                scroll.scroll_y = (top - 48.0).max(lowest).clamp(0.0, max_scroll);
                scroll.follow_tail = total_h > 0.0 && max_scroll - scroll.scroll_y <= 1.0;
                if scroll.follow_tail {
                    scroll.anchor_id = None;
                    scroll.anchor_offset_in_item = 0.0;
                }
            } else {
                self.transcript_scroll.scroll_by(
                    1e9,
                    &self.last_transcript_metrics,
                    self.last_transcript_viewport_h,
                );
            }
            return true;
        }
        if action == "member:back_to_team" {
            let team_id = payload
                .parse::<i64>()
                .ok()
                .or_else(|| self.state.member_view.as_ref().and_then(|m| m.team_id))
                .or_else(|| self.team.as_ref().map(|t| t.snapshot.team));
            self.state.close_member_view();
            if let Some(team_id) = team_id {
                intents.push(ClientIntent::OpenTeam { team_id });
            }
            return true;
        }
        if action == "team:load_patch" {
            if let Some(team) = self.team.as_mut()
                && !payload.is_empty()
            {
                let team_id = team.snapshot.team;
                team.selected_patch_member = Some(payload.to_owned());
                team.selected_patch_text = None;
                team.selected_patch_error = None;
                intents.push(ClientIntent::LoadMemberPatch {
                    team_id,
                    session_uid: payload.to_owned(),
                });
            }
            return true;
        }
        if action == "team:toggle_recipient" {
            if let Some(team) = self.team.as_mut() {
                team.toggle_recipient(payload);
            }
            return true;
        }
        if action == "launchpad:mode" {
            self.set_launchpad_mode(payload == "team", intents);
            return true;
        }
        if action == "launchpad:team_preset" {
            if let Some(preset) = team::TeamPresetOption::from_str_opt(payload)
                && (preset != team::TeamPresetOption::Full || self.team_full_allowed())
            {
                self.launchpad_team = Some(preset);
                self.permission_menu_open = false;
            }
            return true;
        }
        if action == "team:reply_to" || action == "team:ask_other" {
            let id = payload.split(':').next().and_then(|id| id.parse::<i64>().ok());
            if let (Some(id), Some(team)) = (id, self.team.as_mut())
                && let Some(post) = team.question(id).filter(|post| team.can_answer(post)
                    && (post.options.is_empty() || post.allow_custom))
                && let Some(sender) = post.from.as_deref()
            {
                team.reply_to = Some((id, team.recipient_label(sender)));
                team.question_focus = None;
                self.recipient_menu_open = false;
                self.composer.focused = true;
                intents.push(ClientIntent::FocusComposer);
            }
            return true;
        }
        if action == "team:ask_focus" {
            if let (Ok(id), Some(team)) = (payload.parse::<i64>(), self.team.as_mut())
                && team.question(id).is_some_and(|post| team.can_answer(post))
            {
                team.question_focus = Some(id);
                team.question_cursor = 0;
                self.composer.focused = false;
                intents.push(ClientIntent::BlurComposer);
            }
            return true;
        }
        if action == "team:ask_option" {
            if let Some((id, index)) = payload.split_once(':')
                && let (Ok(id), Ok(index)) = (id.parse(), index.parse())
            {
                self.choose_team_option(id, index, intents);
            }
            return true;
        }
        if action == "team:ask_submit" {
            if let Ok(id) = payload.parse() { self.submit_team_choices(id, intents); }
            return true;
        }
        if action == "team:post_copy" {
            if let Ok(id) = payload.parse()
                && let Some(post) = self.team.as_ref().and_then(|team| team.question(id))
            {
                intents.push(ClientIntent::CopyText { text: post.body.clone() });
            }
            return true;
        }
        if action == "team:post_locate" || (action == "pulse:jump_question" && self.team.is_some()) {
            if let Ok(id) = payload.parse::<i64>()
                && let Some((_, y)) = self.turn_tops.iter().find(|(post, _)| *post == id)
            {
                self.transcript_scroll.follow_tail = false;
                let delta = *y - (self.last_viewport.1 - self.last_transcript_viewport_h) - 52.0;
                if let Some(team) = self.team.as_mut() {
                    team.located_post = Some((id, self.now_ms));
                }
                self.transcript_scroll.scroll_by(delta, &self.last_transcript_metrics, self.last_transcript_viewport_h);
            }
            return true;
        }
        if action == "team:group" {
            if let Some(team) = self.team.as_mut()
                && payload == "retired"
            {
                team.retired_open = !team.retired_open;
            }
            return true;
        }
        if action == "team:message" {
            if let Some(team) = self.team.as_mut().filter(|t| !t.snapshot.archived) {
                team.reply_to = None;
                let target = if team.snapshot.lead == payload { "lead" } else { payload };
                team.selected_targets = vec![target.to_owned()];
                team.recipient_flash_at = Some(self.now_ms);
                team.question_focus = None;
                self.composer.focused = true;
                if self.current_panes().right_overlay() {
                    self.close_right_stage();
                }
                intents.push(ClientIntent::FocusComposer);
            }
            return true;
        }
        if action == "team:retire" {
            self.request_retire_member(payload, intents);
            return true;
        }
        if matches!(action, "team:retire_apply" | "team:retire_discard") {
            self.confirm_retire_member(action == "team:retire_apply", intents);
            return true;
        }
        if action == "team:confirm_cancel" {
            self.retire_member = None;
            self.archive_team = None;
            return true;
        }
        if action == "team:archive_confirm" {
            self.confirm_archive_team(intents);
            return true;
        }
        if action == "team:cancel_reply" {
            if let Some(team) = self.team.as_mut() {
                team.reply_to = None;
            }
            return true;
        }
        if action == "team:toggle_external_inbox" {
            if let Some(team) = self.team.as_mut().filter(|team| !team.snapshot.archived) {
                let enabled = payload == "on";
                team.snapshot.receive_external = enabled;
                intents.push(ClientIntent::SetTeamExternalInbox {
                    team_id: team.snapshot.team,
                    enabled,
                });
            }
            return true;
        }
        if action == "team:stop_member" {
            if let Some(team) = self.team.as_ref()
                && let Some(target) = team.stop_target_for_member(payload)
            {
                intents.push(ClientIntent::StopTeamMembers {
                    team_id: team.snapshot.team,
                    targets: vec![target],
                });
            }
            return true;
        }
        if action == "team:stop_all" {
            if let Some(team) = self.team.as_ref() {
                let targets = team.active_local_stop_targets();
                if !targets.is_empty() {
                    intents.push(ClientIntent::StopTeamMembers {
                        team_id: team.snapshot.team,
                        targets,
                    });
                }
            }
            return true;
        }
        if self.state.is_read_only_member() && member::MemberView::is_blocked_action(action) {
            return true;
        }

        if self.rollback.is_some() {
            if action.starts_with("rollback:") {
                self.handle_phase_two_hit(action, payload, intents);
                return true;
            }
            if !action.starts_with("ring0:") {
                return true;
            }
        }
        if self.dialogs.is_open() && !action.starts_with("dialog:") && !action.starts_with("ring0:")
        {
            return true;
        }
        if self.handle_phase_two_hit(action, payload, intents) {
            return true;
        }

        if self.handle_global_hit(action, payload, intents) { return true; }
        match action {
            "dialog:scrim" | "dialog:noop" | "health_pop:noop" => {}
            "dialog:safe" => {
                let mut next_id = || self.state.next_op_id();
                let outcome = trigger_safe_action(
                    &mut self.dialogs,
                    self.now_ms,
                    &session_uid,
                    &branch_id,
                    &mut next_id,
                );
                self.apply_dialog_outcome(outcome, intents);
            }
            "dialog:approve" => {
                let mut next_id = || self.state.next_op_id();
                let outcome = trigger_approve_action(
                    &mut self.dialogs,
                    self.now_ms,
                    &session_uid,
                    &branch_id,
                    &mut next_id,
                );
                self.apply_dialog_outcome(outcome, intents);
            }
            "dialog:copy_hash" => {
                if let Some(active) = self.dialogs.active.as_mut()
                    && let QueuedSecurityDialog::Trust(t) = &active.payload
                {
                    intents.push(ClientIntent::CopyText {
                        text: t.req.content_hash.clone(),
                    });
                    active.copied_until_ms = Some(self.now_ms.saturating_add(1500));
                }
            }
            "dialog:toggle_perms" => {
                if let Some(active) = self.dialogs.active.as_mut()
                    && let QueuedSecurityDialog::Trust(t) = &mut active.payload
                {
                    t.show_all_permissions = !t.show_all_permissions;
                }
            }
            "dialog:toggle_checkbox" => {
                if let Some(active) = self.dialogs.active.as_mut()
                    && let QueuedSecurityDialog::Elevation(el) = &mut active.payload
                {
                    el.checkbox_checked = !el.checkbox_checked;
                }
            }
            "view:page" => {
                self.command_palette_open = false;
                if let Some((plugin, page)) = payload.split_once('/') {
                    if self.state.global_plugins().any(|entry| entry.plugin_id == plugin) {
                        self.open_global_plugin(plugin, Some(page), None, intents);
                    } else {
                        self.navigate_global(None, intents);
                        self.open_plugin_page(plugin, page, None);
                    }
                }
            }
            "view:back" => {
                if let Some(parent) = self.plugin_views.parents.pop() {
                    self.save_plugin_scroll();
                    self.right_stage = parent;
                    self.restore_plugin_scroll();
                }
            }
            "view:overflow" => {
                self.plugin_views.overflow = !self.plugin_views.overflow;
                self.plugin_views.overflow_scroll = 0.0;
            }
            "view:overflow_body" | "view:confirm_body" => {}
            "view:cancel" => {
                self.plugin_views.confirmation = None;
                self.plugin_views.run_after_edit = None;
                self.dispatch_coalesced_plugin_call(intents);
            }
            "view:confirm" => self.confirm_plugin_call(intents),
            "view:fold" => {
                let default_open = !payload.starts_with("closed/");
                let key = payload.strip_prefix("closed/").unwrap_or(payload);
                if let Some(crate::global_stage::GlobalRoute::Page { plugin, view, param }) = &self.global.route {
                    let instance = crate::view_renderer::instance(plugin, view, param.as_deref());
                    self.state.toggle_local_bool(&instance, key, default_open);
                } else if let crate::inspector::RightStageMode::PluginPanel { plugin_id, view_id, param } = &self.right_stage {
                    let instance = crate::view_renderer::instance(plugin_id, view_id, param.as_deref());
                    self.state.toggle_local_bool(&instance, key, default_open);
                }
            }
            "view:picker" => self.open_picker(payload, intents),
            "view:picker_close" => self.close_picker(),
            "view:picker_body" => {}
            "view:picker_search" => if let Some(picker) = &mut self.page_interaction.picker { picker.search_focused = true; },
            "view:picker_group" => self.picker_group(payload),
            "view:picker_pick" => self.pick(payload, intents),
            "view:picker_retry" => self.retry_query(payload),
            "view:query_row" => {
                self.commit_page_edit(false, intents);
                if self.picks_rows(payload) { self.select_query_pointer(payload, self.last_shift_down); }
                else { self.activate_query_row(payload, intents); }
            }
            "view:query_group" => self.toggle_query_group(payload),
            "view:stage_button" => {
                if let Some((id, button)) = payload.rsplit_once('/')
                    && self.page_frame.stages.contains_key(id)
                {
                    self.page_interaction.stage_focus = Some(id.into());
                    self.page_interaction.query_focus = None;
                    let stage = self.page_interaction.stages.entry(id.into()).or_default();
                    stage.toggle(button);
                }
            }
            "view:query_select" => self.select_query_pointer(payload, self.last_shift_down),
            "view:media_cell" => {
                if !self.picks_rows(payload) && self.page_action(payload).is_some() { self.activate_query_row(payload, intents); }
                else { self.select_query_pointer(payload, self.last_shift_down); }
            }
            "view:query_clear" => self.clear_query_selection(payload),
            "view:query_retry" => self.retry_query(payload),
            "view:dismiss_drawer" => self.dismiss_stage_drawer(intents),
            "view:drawer_body" | "view:selection_bar" | "view:query_header" => {}
            "view:detail_open" => {
                self.open_collection_detail();
                if let Some(action) = self.page_action(payload) { self.activate_view_action(action, intents); }
            }
            "view:detail_back" => { self.close_collection_detail(); }
            "view:menu" => {
                self.commit_page_edit(false, intents);
                let open = self.page_interaction.menu.as_deref() != Some(payload);
                self.page_interaction.close_menu();
                if open {
                    self.page_interaction.menu = Some(payload.to_owned());
                    self.page_interaction.focus = Some(payload.to_owned());
                    self.page_interaction.menu_scroll = 0.0;
                    self.page_interaction.menu_query.clear();
                }
            }
            "view:menu_search" => {
                if payload.strip_prefix("search/") == self.page_interaction.menu.as_deref() {
                    self.page_interaction.menu_search_focused = true;
                }
            }
            "view:menu_body" => {}
            "view:stop" => self.stop_page_run(payload, intents),
            "view:cancel_slot" => self.cancel_task_slot(payload, intents),
            "view:edit" => {
                if self.page_interaction.edit.as_ref().is_some_and(|(act, _)| act.id == payload) {
                    return true;
                }
                self.commit_page_edit(false, intents);
                if let Some(act) = self.page_action(payload) {
                    if !self.page_interaction.menu.as_ref().is_some_and(|menu|
                        payload.strip_prefix(menu).is_some_and(|tail| tail.starts_with('/')))
                    {
                        self.page_interaction.close_menu();
                    }
                    let draft = if act.value.is_null() { String::new() } else {
                        act.value.as_str().map_or_else(|| act.value.to_string(), str::to_owned)
                    };
                    self.page_interaction.focus = Some(act.id.clone());
                    self.page_interaction.edit = Some((act, draft));
                    self.page_interaction.edit_due = None;
                    self.page_interaction.edit_composing = false;
                    self.page_interaction.edit_synced = None;
                }
            }
            "view:image" => self.open_plugin_image(payload),
            "view:button" if !self.cell_button_ready(payload) => {}
            "view:button" | "view:compose_new" => {
                self.commit_page_edit(false, intents);
                let button = self.page_action(payload);
                if !button.as_ref().is_some_and(|button| button.keep_menu_open) {
                    self.page_interaction.escape();
                }
                if let Some(button) = button {
                    // Calls clear selection on success. Local controls may use it in the current view.
                    let batch = payload.split_once("/selection/").filter(|_| !button.action.is_invoke() && !matches!(button.action, ViewAction::SetLocal { .. }));
                    let edit_pending = self.plugin_views.pending.as_ref().is_some_and(|(call, _)| call.instance == button.instance_id)
                        || self.plugin_views.coalesced_next.as_ref().is_some_and(|call| call.instance == button.instance_id);
                    if matches!(button.action, ViewAction::Run { .. }) && edit_pending {
                        self.plugin_views.run_after_edit = Some(button);
                    } else {
                        self.activate_view_action_in(button, action == "view:compose_new", false, intents);
                    }
                    if let Some((list, _)) = batch { self.clear_query_selection(list); }
                }
            }
            "card:focus" => {
                if let Ok(cid) = payload.parse::<i64>() {
                    self.set_focused_node(Some(cid));
                }
            }
            "card:toggle_raw" => {
                if let Ok(nid) = payload.parse::<i64>() {
                    self.toggle_raw_with_anchor(nid);
                }
            }
            "card:copy_frozen_args" => {
                if let Ok(cid) = payload.parse::<i64>() {
                    self.set_focused_node(Some(cid));
                    self.copy_frozen_args(cid, intents);
                }
            }
            "card:toggle_sandbox_details" => {
                if let Ok(cid) = payload.parse::<i64>() {
                    self.set_focused_node(Some(cid));
                    if !self.state.sandbox_details_open.insert(cid) {
                        self.state.sandbox_details_open.remove(&cid);
                    }
                }
            }
            "card:toggle_all_denials" => {
                if let Ok(cid) = payload.parse::<i64>() {
                    self.set_focused_node(Some(cid));
                    if !self.state.sandbox_all_denials_open.insert(cid) {
                        self.state.sandbox_all_denials_open.remove(&cid);
                    }
                }
            }
            "sandbox:copy_details" => {
                if let Ok(cid) = payload.parse::<i64>()
                    && let Some(ov) = self.state.execs.get(&cid)
                    && let Some(SandboxUiDetails::PolicyDenied {
                        policy, denials, ..
                    }) = &ov.sandbox_details
                {
                    let mut lines = vec![format!("{} ({})", ov.tool_name, denials.len())];
                    for d in denials {
                        let op = d.access.as_deref().unwrap_or(d.denied_op.as_str());
                        let tgt = d
                            .target_hint
                            .as_deref()
                            .map(|t| abbreviate_home(t, Some(policy)))
                            .unwrap_or_else(|| "-".to_owned());
                        lines.push(format!("{op}: {tgt} ({})", d.stderr_excerpt));
                    }
                    self.state.toast = Some(ToastMessage {
                        text: "Copied sandbox details".to_owned(),
                        tone: ToastTone::Default,
                    });
                    intents.push(ClientIntent::CopyText {
                        text: lines.join("\n"),
                    });
                }
            }
            "sandbox:keep_denied" => {
                if let Ok(cid) = payload.parse::<i64>()
                    && let Some(ov) = self.state.execs.get_mut(&cid)
                {
                    ov.sandbox_decision = SandboxDecisionState::KeptDenied;
                    let op_id = self.state.next_op_id();
                    intents.push(ClientIntent::SandboxKeepDenied {
                        session_uid,
                        branch_id,
                        call_node_id: cid,
                        op_id,
                    });
                }
            }
            "sandbox:open_elevation" => {
                if let Ok(cid) = payload.parse::<i64>()
                    && let Some(ov) = self.state.execs.get(&cid)
                    && let Some(SandboxUiDetails::PolicyDenied {
                        policy,
                        denials,
                        grant: Some(grant),
                    }) = &ov.sandbox_details
                    && grant_allows_elevation(policy, denials, Some(grant))
                {
                    let cmd = ov
                        .ui_details
                        .get("command")
                        .or_else(|| ov.ui_details.get("path"))
                        .and_then(Value::as_str)
                        .unwrap_or(ov.tool_name.as_str())
                        .to_owned();
                    self.dialogs.enqueue_elevation(
                        ElevationRequest {
                            call_node_id: cid,
                            tool_name: ov.tool_name.clone(),
                            command_or_arg: cmd,
                            policy: policy.clone(),
                            denials: denials.clone(),
                            grant: grant.clone(),
                        },
                        self.now_ms,
                        self.focused_node_id,
                    );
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
                if let Ok(cid) = payload.parse::<i64>()
                    && !self.state.is_read_only_unknown(cid)
                {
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
                if let Ok(cid) = payload.parse::<i64>()
                    && !self.state.is_read_only_unknown(cid)
                {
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
                if let Ok(cid) = payload.parse::<i64>()
                    && !self.state.is_read_only_unknown(cid)
                {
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
                let decision = if action == "exec:approve" {
                    ApprovalDecision::Allow
                } else {
                    ApprovalDecision::Deny
                };
                if let Some((call_id, fingerprint)) = payload.split_once(':')
                    && let Ok(call_node_id) = call_id.parse::<i64>()
                    && let Some(approval) = self.state.visible_approval(call_node_id)
                    && approval.fingerprint == fingerprint
                    && let Some(intent) = self.approval_intent(approval, decision)
                {
                    intents.push(intent);
                }
            }
            "composer:send" => {
                if self.active_team_draft_key().is_some() {
                    if let Some(intent) = self.submit_team_post() {
                        intents.push(intent);
                    }
                } else if self
                    .composer
                    .draft_for(&session_uid, &branch_id)
                    .editing_queue_id
                    .is_some()
                {
                    self.queue_composer_draft(&session_uid, &branch_id);
                } else if let Some(intent) = self.submit_or_expand_slash(&session_uid, &branch_id) {
                    intents.push(intent);
                }
            }
            "composer:cancel_fork_edit" => {
                self.composer.cancel_fork_edit(&session_uid, &branch_id);
            }
            "composer:toggle_model_menu" => {
                self.composer.model_menu_open = !self.composer.model_menu_open;
                if self.composer.model_menu_open {
                    self.composer.usage_popover_open = false;
                    self.composer.slash_completed();
                }
            }
            "composer:toggle_usage_popover" => {
                self.composer.usage_popover_open = !self.composer.usage_popover_open;
                if self.composer.usage_popover_open {
                    self.composer.model_menu_open = false;
                    if let Some(intent) = self.probe_context_cache_intent(false) {
                        intents.push(intent);
                    }
                }
            }
            "composer:set_context_ratio" => {
                if let Ok(ratio) = payload.parse::<u8>()
                    && let Some(intent) =
                        self.state
                            .set_context_limits(crate::state::PathContextLimits {
                                ratio: Some(ratio),
                                ..Default::default()
                            })
                {
                    intents.push(intent);
                }
            }
            "composer:handoff" => {
                self.hand_off(intents);
            }
            "composer:select_model" => {
                if let Some(intent) = self.state.select_model(payload.to_owned(), None) {
                    self.composer.model_menu_open = false;
                    intents.push(intent);
                }
            }
            "composer:select_effort" => {
                let model = self
                    .state
                    .model_selection
                    .as_ref()
                    .map(|s| s.model.clone())
                    .unwrap_or_else(|| self.composer.selected_model.clone());
                if let Some(intent) = self.state.select_model(model, Some(payload.to_owned())) {
                    self.composer.model_menu_open = false;
                    intents.push(intent);
                }
            }
            "palette:close" => {
                self.command_palette_open = false;
            }
            "palette:message" => {
                self.command_palette_open = false;
                self.palette_query.clear();
                self.open_message_hit(payload, intents);
            }
            "btw:copy" | "btw:keep" | "btw:close" | "btw:retry" => {
                self.handle_btw_action(action, intents);
            }
            "palette:run" => {
                self.command_palette_open = false;
                self.run_palette_command(payload, &session_uid, &branch_id, intents);
            }
            "shortcuts:close" => {
                self.shortcuts_open = false;
            }
            "composer:queue" => {
                self.queue_composer_draft(&session_uid, &branch_id);
            }
            "composer:queue_steer" => {
                if let Some(intent) = self.steer_queued_now(&session_uid, &branch_id, payload) {
                    intents.push(intent);
                }
            }
            "composer:queue_send_now" => {
                if let Some(intent) = self.send_queued_now(&session_uid, &branch_id, payload) {
                    intents.push(intent);
                }
            }
            "composer:queue_edit" => {
                if self.composer.edit_queued(&session_uid, &branch_id, payload) {
                    self.composer.focused = true;
                    intents.push(ClientIntent::FocusComposer);
                }
            }
            "composer:queue_delete" => {
                if let Some((index, item)) =
                    self.composer
                        .delete_queued(&session_uid, &branch_id, payload)
                {
                    self.queue_tray.note_deleted(payload);
                    self.queue_undo = Some((session_uid.clone(), branch_id.clone(), index, item));
                    self.state.toast = None;
                    self.undo_toast = Some(UndoToast {
                        text: "Removed".to_owned(),
                        action_label: "Undo".to_owned(),
                        action: "composer:queue_restore".to_owned(),
                        payload: payload.to_owned(),
                        until_ms: self.now_ms.saturating_add(UNDO_TOAST_MS),
                        tone: ToastTone::Default,
                    });
                }
            }
            "composer:queue_restore" => {
                if let Some((sid, bid, index, item)) = self.queue_undo.take() {
                    self.composer.restore_queued(&sid, &bid, index, item);
                }
            }
            "composer:queue_expand" => {
                self.queue_tray.expanded = true;
            }
            "composer:queue_collapse" => {
                self.queue_tray.expanded = false;
                self.queue_tray.scroll_y = 0.0;
            }
            "queue:focus" => {
                self.queue_tray.focused = if self.queue_tray.focused.as_deref() == Some(payload) {
                    None
                } else {
                    Some(payload.to_owned())
                };
            }
            "composer:stop" => {
                if let Some(intent) = self.stop_active_run(&session_uid, &branch_id) {
                    intents.push(intent);
                }
            }
            "composer:inspect" => {
                if !session_uid.is_empty() && !payload.is_empty() {
                    intents.push(ClientIntent::CheckoutBranch {
                        session_uid,
                        branch_id: payload.to_owned(),
                    });
                }
            }
            "composer:pick_attachments" => {
                let offline = self.state.connection.is_offline();
                if !offline && !session_uid.is_empty() {
                    intents.push(ClientIntent::PickAttachments);
                }
            }
            "composer:perm_menu_noop" => {}
            "perm:revoke" => {
                if !session_uid.is_empty()
                    && !payload.is_empty()
                {
                    let label = self
                        .state
                        .session_rules
                        .iter()
                        .find(|r| r.id == payload)
                        .map(|r| r.label.clone())
                        .unwrap_or_else(|| payload.to_owned());
                    intents.push(ClientIntent::RevokeSessionRule {
                        session_uid,
                        rule_id: payload.to_owned(),
                        label,
                    });
                }
            }
            "perm:restore" => {
                if !session_uid.is_empty() && !payload.is_empty() {
                    intents.push(ClientIntent::RestoreSessionRule {
                        session_uid,
                        rule_id: payload.to_owned(),
                    });
                }
            }
            "mention:select" => {
                if !session_uid.is_empty() {
                    let (draft_sid, draft_bid) = self
                        .active_team_draft_key()
                        .map_or_else(|| (session_uid.clone(), branch_id.clone()), |k| (k, "main".to_owned()));
                    let draft = self.composer.draft_for(&draft_sid, &draft_bid);
                    let next_text = if let Some((at_idx, _)) =
                        crate::mention_menu::active_at_token(&draft.text)
                    {
                        let prefix = draft.text.get(..at_idx).unwrap_or("");
                        format!("{prefix}{payload}")
                    } else {
                        format!("{}{payload}", draft.text)
                    };
                    self.composer.set_draft_text(&draft_sid, &draft_bid, next_text);
                    self.mention_selected = 0;
                    if payload.ends_with('/') {
                        self.mention_open = true;
                        let dir_q = payload.trim_start_matches('@').to_owned();
                        self.last_files_query_sent = Some(dir_q.clone());
                        intents.push(ClientIntent::FetchWorkspaceFiles {
                            session_uid,
                            query: dir_q,
                        });
                    } else {
                        self.mention_open = false;
                    }
                    self.composer.focused = true;
                    intents.push(ClientIntent::FocusComposer);
                }
            }
            "mention:select_skill" => {
                if !session_uid.is_empty() {
                    let (draft_sid, draft_bid) = self
                        .active_team_draft_key()
                        .map_or_else(|| (session_uid.clone(), branch_id.clone()), |k| (k, "main".to_owned()));
                    let existing = self.composer.draft_for(&draft_sid, &draft_bid).text;
                    let trimmed = existing.trim_start();
                    let next_text = if !trimmed.is_empty() && !trimmed.starts_with('/') {
                        let prefix = if payload.ends_with(' ') {
                            payload.to_owned()
                        } else {
                            format!("{payload} ")
                        };
                        format!("{prefix}{trimmed}")
                    } else {
                        payload.to_owned()
                    };
                    self.composer.set_draft_text(&draft_sid, &draft_bid, next_text);
                    self.composer.slash_completed();
                    self.composer.focused = true;
                    intents.push(ClientIntent::FocusComposer);
                }
            }
            "composer:insert_mention" => {
                if !session_uid.is_empty() {
                    let (draft_sid, draft_bid) = self
                        .active_team_draft_key()
                        .map_or_else(|| (session_uid.clone(), branch_id.clone()), |k| (k, "main".to_owned()));
                    let draft = self.composer.draft_for(&draft_sid, &draft_bid);
                    let sep = if draft.text.is_empty() || draft.text.ends_with(char::is_whitespace) {
                        ""
                    } else {
                        " "
                    };
                    let suffix = if payload.ends_with(' ') || payload.ends_with('/') { "" } else { " " };
                    let next_text = format!("{}{sep}{payload}{suffix}", draft.text);
                    self.composer.set_draft_text(&draft_sid, &draft_bid, next_text);
                    self.composer.focused = true;
                    intents.push(ClientIntent::FocusComposer);
                }
            }
            "composer:run_slash" => {
                let draft = self.composer.draft_for(&session_uid, &branch_id);
                if self.composer.slash_menu_open
                    && self
                        .composer
                        .filtered_slash_commands(&draft.text, self.hide_solo_slash())
                        .iter()
                        .any(|item| item.action == payload)
                {
                    self.execute_slash_command(payload, &session_uid, &branch_id, intents);
                }
            }
            "composer:remove_attachment" => {
                if let Some((scope, branch)) = self.active_composer_draft_key() {
                    self.composer.remove_attachment(&scope, &branch, payload);
                }
            }
            "ring0:toggle_host_menu" => {
                self.host_menu_open = !self.host_menu_open;
                self.popover_scroll_y = 0.0;
                if !self.host_menu_open {
                    self.state.popover_overflow_plugin = None;
                }
            }
            "ring0:toggle_sidebar" => self.toggle_sidebar_left(),
            "ring0:hand_off" => self.hand_off(intents),
            "sessions:noop" => {}
            "sessions:new_menu" => {
                self.sessions_new_menu_open = !self.sessions_new_menu_open;
            }
            "sessions:new" => {
                self.sessions_new_menu_open = false;
                self.panels.drawer_left_open = false;
                self.navigate_global(None, intents);
                let cwd = self
                    .sessions
                    .row(&session_uid)
                    .map_or_else(|| ".".to_owned(), |row| row.workspace.clone());
                intents.push(ClientIntent::NewSession { cwd });
            }
            "sessions:open" => {
                self.sessions.menu = None;
                self.sessions_new_menu_open = false;
                self.panels.drawer_left_open = false;
                let returning = self.global_origin() == Some(payload) && self.active_rail_uid() == Some(payload);
                self.navigate_global(None, intents);
                if returning { return true; }
                if let Some(team_id) = self
                    .sessions
                    .row(payload)
                    .and_then(|row| row.team.as_ref())
                    .map(|t| t.id)
                {
                    if let Some(row) = self.sessions.row(payload) {
                        self.sessions.seen.insert(row.uid.clone(), row.updated_ms);
                    }
                    intents.push(ClientIntent::OpenTeam { team_id });
                } else if payload != session_uid || self.team.is_some() {
                    if !session_uid.is_empty() {
                        self.sessions
                            .branch_of
                            .insert(session_uid.clone(), branch_id.clone());
                    }
                    if let Some(row) = self.sessions.row(payload) {
                        self.sessions.seen.insert(row.uid.clone(), row.updated_ms);
                    }
                    let branch = self
                        .sessions
                        .branch_of
                        .get(payload)
                        .cloned()
                        .unwrap_or_else(|| "main".to_owned());
                    intents.push(ClientIntent::CheckoutBranch {
                        session_uid: payload.to_owned(),
                        branch_id: branch,
                    });
                }
            }
            "sessions:menu" => {
                self.sessions.menu = if self.sessions.menu.as_deref() == Some(payload) {
                    None
                } else {
                    Some(payload.to_owned())
                };
            }
            "sessions:rename" => {
                self.sessions.menu = None;
                let rect = self
                    .sessions
                    .row_rects
                    .iter()
                    .find(|(uid, _)| uid == payload)
                    .map(|(_, r)| Rect::new(r.x + 4.0, r.y + 4.0, r.w - 8.0, r.h - 8.0));
                if let (Some(row), Some(rect)) = (self.sessions.row(payload), rect) {
                    let (title, placeholder) = display_title(&row.title, &row.uid, None);
                    let title = if placeholder { String::new() } else { title };
                    intents.push(ClientIntent::EditSessionTitle {
                        session_uid: payload.to_owned(),
                        rect,
                        title: title.clone(),
                    });
                    self.sessions.editing = Some(payload.to_owned());
                    let field = Rect::new(rect.x + 8.0, rect.y, rect.w - 16.0, rect.h);
                    self.sync_presence(
                        PresenceKey::Rename, Some(PresenceSnapshot::Rename(payload.to_owned(), field, title)),
                        false, SpringSpec::OVERLAY,
                    );
                }
            }
            "sessions:toggle_group" => {
                self.sessions.toggle_group(Some(payload), self.now_ms);
                intents.push(ClientIntent::SaveCollapsedGroups {
                    groups: self.sessions.collapsed.iter().cloned().collect(),
                });
            }
            "sessions:toggle_archived" => {
                self.sessions.toggle_group(None, self.now_ms);
                intents.extend(self.sessions.request_archived());
            }
            "sessions:unarchive" => {
                if let Some(row) = self.sessions.row(payload) && let Some(team) = row.team.as_ref() {
                    intents.push(ClientIntent::ArchiveTeam {
                        team_id: team.id, lead: row.uid.clone(), meta_rev: row.meta_rev,
                        archived: false, force: false, stop: Vec::new(),
                    });
                } else if let (Some(team), Some((uid, rev))) = (&self.team, &self.archive_undo)
                    && uid == payload && team.snapshot.lead == *uid
                {
                    intents.push(ClientIntent::ArchiveTeam {
                        team_id: team.snapshot.team, lead: uid.clone(), meta_rev: *rev,
                        archived: false, force: false, stop: Vec::new(),
                    });
                } else {
                    self.unarchive_session(payload, None, intents);
                }
            }
            "sessions:archive" => {
                self.sessions.menu = None;
                if let Some(row) = self.sessions.row(payload).cloned() {
                    if let Some(team) = row.team {
                        intents.push(ClientIntent::CheckArchiveTeam {
                            team_id: team.id, lead: row.uid, meta_rev: row.meta_rev,
                        });
                    } else if row.isolation == Some(vf_harness_proto::workspace::IsolationKind::Worktree) {
                        self.pending_archive_check = Some((payload.to_owned(), row.meta_rev));
                        intents.push(ClientIntent::CheckArchiveWorktree {
                            session_uid: payload.to_owned(),
                            expected_meta_rev: row.meta_rev,
                        });
                    } else if self.session_job_count(payload) > 0 {
                        self.archive_worktree_dialog = Some(crate::inspector::ArchiveWorktreeDialog {
                            remove_worktree: false,
                            running_jobs: self.session_job_count(payload),
                            session_uid: row.uid,
                            expected_meta_rev: row.meta_rev,
                            files: Vec::new(),
                        });
                    } else {
                        intents.push(ClientIntent::UpdateSession {
                            session_uid: payload.to_owned(),
                            expected_meta_rev: row.meta_rev,
                            title: None,
                            archived: Some(true),
                            cwd: None,
                        });
                    }
                }
            }
            "sessions:new_worktree" => {
                self.command_palette_open = false;
                self.palette_query.clear();
                self.panels.drawer_left_open = false;
                let cwd = self.current_workspace().unwrap_or_else(|| ".".to_owned());
                intents.push(ClientIntent::NewWorktreeSession { cwd });
            }
            "launchpad:workspace_edit" => {
                self.open_workspace_editor();
            }
            "launchpad:ws_pick" => {
                if let Ok(idx) = payload.parse::<usize>() {
                    self.pick_workspace_candidate(idx, intents);
                }
            }
            "launchpad:copy_model_path" => {
                if !payload.is_empty() {
                    intents.push(ClientIntent::CopyText {
                        text: payload.to_owned(),
                    });
                }
            }
            "launchpad:workspace_menu" => {
                self.composer.model_menu_open = false;
                self.permission_menu_open = false;
                self.workspace_menu_open = !self.workspace_menu_open;
            }
            "launchpad:set_workspace" => {
                self.workspace_menu_open = false;
                self.launchpad_worktree = payload == "worktree";
            }
            "worktree:copy_patch" => {
                if let Some(diff) = &self.state.workspace_diff {
                    intents.push(ClientIntent::CopyText {
                        text: crate::bridge::format_unified_patch(diff),
                    });
                }
            }
            "worktree:apply" => {
                if let Some(s) = &self.state.session {
                    intents.push(ClientIntent::ApplyWorktree {
                        session_uid: s.uid.clone(),
                        dry_run: true,
                    });
                }
            }
            "team:apply_patch" => {
                if let Some(team) = &self.team
                    && !payload.is_empty()
                {
                    intents.push(ClientIntent::ApplyTeamMemberPatch {
                        team_id: team.snapshot.team,
                        session_uid: payload.to_owned(),
                        dry_run: true,
                    });
                }
            }
            "worktree:apply_confirm" => {
                if let Some(dlg) = self.apply_dialog.as_mut()
                    && dlg.result.conflicts.is_empty()
                    && dlg.result.message.is_empty()
                    && !dlg.applying
                {
                    dlg.applying = true;
                    match &dlg.target {
                        crate::inspector::ApplyTargetKind::Worktree { session_uid } => {
                            intents.push(ClientIntent::ApplyWorktree {
                                session_uid: session_uid.clone(),
                                dry_run: false,
                            });
                        }
                        crate::inspector::ApplyTargetKind::TeamMember { team_id, session_uid } => {
                            intents.push(ClientIntent::ApplyTeamMemberPatch {
                                team_id: *team_id,
                                session_uid: session_uid.clone(),
                                dry_run: false,
                            });
                        }
                    }
                }
            }
            "worktree:apply_cancel" => {
                self.apply_dialog = None;
            }
            "worktree:archive_cancel" => {
                self.archive_worktree_dialog = None;
            }
            "worktree:archive_discard" => {
                if let Some(dlg) = self.archive_worktree_dialog.take() {
                    intents.push(if dlg.remove_worktree {
                        ClientIntent::RemoveWorktreeAndArchive {
                            session_uid: dlg.session_uid,
                            expected_meta_rev: dlg.expected_meta_rev,
                        }
                    } else {
                        ClientIntent::UpdateSession {
                            session_uid: dlg.session_uid,
                            expected_meta_rev: dlg.expected_meta_rev,
                            title: None,
                            archived: Some(true),
                            cwd: None,
                        }
                    });
                }
            }
            "topbar:worktree_info" | "team:bento_scroll" => {}
            "ring0:toggle_inspector" => self.toggle_sidebar_right(),
            "health_pop:toggle_details" => {
                if !self
                    .state
                    .popover_expanded_details
                    .insert(payload.to_owned())
                {
                    self.state.popover_expanded_details.remove(payload);
                }
            }
            "health_pop:toggle_overflow" => {
                if self.state.popover_overflow_plugin.as_deref() == Some(payload) {
                    self.state.popover_overflow_plugin = None;
                } else {
                    self.state.popover_overflow_plugin = Some(payload.to_owned());
                }
            }
            "ring0:review_trust" => {
                self.host_menu_open = false;
                self.state.popover_overflow_plugin = None;
                if let Some(req) = self.state.pending_trust_requests.get(payload).cloned() {
                    self.dialogs
                        .enqueue_trust(req, self.now_ms, self.focused_node_id);
                }
            }
            "ring0:reload_plugin" => {
                if let Ok(value) = serde_json::from_str::<Value>(payload)
                    && let Some(id) = value["plugin_id"].as_str()
                    && self.state.global_plugins().any(|plugin| plugin.plugin_id == id)
                {
                    return self.handle_global_hit("global:reload_plugin", id, intents);
                }
                if let Ok(v) = serde_json::from_str::<Value>(payload)
                    && let (Some(pid), Some(hash)) = (
                        v.get("plugin_id").and_then(Value::as_str),
                        v.get("content_hash").and_then(Value::as_str),
                    )
                {
                    let op_id = self.state.next_op_id();
                    self.state.reload_reloading.insert(pid.to_owned());
                    self.state
                        .pending_reload_ops
                        .insert(op_id.clone(), (pid.to_owned(), hash.to_owned()));
                    intents.push(ClientIntent::ReloadPlugin {
                        plugin_id: pid.to_owned(),
                        content_hash: hash.to_owned(),
                        op_id,
                    });
                }
            }
            "ring0:disable_plugin" | "ring0:enable_plugin" => {
                self.state.popover_overflow_plugin = None;
                if self.state.global_plugins().any(|plugin| plugin.plugin_id == payload) {
                    return self.handle_global_hit("global:toggle_plugin", payload, intents);
                }
                intents.push(ClientIntent::TogglePluginDisabled {
                    plugin_id: payload.to_owned(),
                    disabled: action == "ring0:disable_plugin",
                });
            }
            "ring0:copy_plugin_diagnostics" => {
                self.state.popover_overflow_plugin = None;
                if let Some(rec) = self
                    .state
                    .boundary
                    .records()
                    .into_iter()
                    .find(|r| r.plugin_id == payload)
                {
                    let theme_diagnostics: Vec<_> = self
                        .theme
                        .diagnostics
                        .iter()
                        .filter(|diag| diag.plugin_id == rec.plugin_id)
                        .collect();
                    let text = if rec.service_health.is_some() {
                        serde_json::to_string_pretty(&json!({"service":rec.service_health,"theme":theme_diagnostics,
                            "reload":rec.reload_report,"slot":rec.last_diagnostic})).unwrap_or_default()
                    } else if !theme_diagnostics.is_empty() {
                        serde_json::to_string_pretty(&json!({
                            "theme": theme_diagnostics,
                            "reload": rec.reload_report,
                            "slot": rec.last_diagnostic,
                        }))
                        .unwrap_or_default()
                    } else if let Some(rep) = &rec.reload_report {
                        serde_json::to_string_pretty(rep).unwrap_or_default()
                    } else if let Some(d) = &rec.last_diagnostic {
                        serde_json::to_string_pretty(d).unwrap_or_default()
                    } else {
                        format!("{} ({})", rec.plugin_id, rec.short_hash())
                    };
                    self.state.toast = Some(ToastMessage {
                        text: "Copied plugin diagnostics".to_owned(),
                        tone: ToastTone::Default,
                    });
                    intents.push(ClientIntent::CopyText { text });
                }
            }
            "ring0:copy_plugin_path" => {
                self.state.popover_overflow_plugin = None;
                if let Some(path) =
                    self.state
                        .boundary
                        .records()
                        .into_iter()
                        .find(|r| r.plugin_id == payload)
                        .and_then(|r| r.plugin_path.clone())
                        .or_else(|| {
                            self.state.plugin_registrations.get(payload).and_then(|r| {
                                r.plugin_path.clone().or_else(|| r.manifest_path.clone())
                            })
                        })
                {
                    self.state.toast = Some(ToastMessage {
                        text: "Copied plugin path".to_owned(),
                        tone: ToastTone::Default,
                    });
                    intents.push(ClientIntent::CopyText { text: path });
                }
            }
            "reload:toggle_details" => {
                self.state.reload_details_open = !self.state.reload_details_open;
            }
            "reload:dismiss" => {
                let to_dismiss: Vec<(String, String)> = self
                    .state
                    .boundary
                    .records()
                    .into_iter()
                    .filter_map(|r| {
                        r.reload_report
                            .as_ref()
                            .map(|rep| (r.plugin_id.clone(), rep.target_hash.clone()))
                    })
                    .collect();
                for pair in to_dismiss {
                    self.state.reload_dismissed_hashes.insert(pair);
                }
                self.state.reload_details_open = false;
            }
            "reload:rerun" => {
                let failed: Vec<(String, String)> = self
                    .state
                    .boundary
                    .records()
                    .into_iter()
                    .filter_map(|r| {
                        r.reload_report
                            .as_ref()
                            .map(|rep| (r.plugin_id.clone(), rep.target_hash.clone()))
                    })
                    .collect();
                for (pid, hash) in failed {
                    let op_id = self.state.next_op_id();
                    self.state.reload_reloading.insert(pid.clone());
                    self.state
                        .pending_reload_ops
                        .insert(op_id.clone(), (pid.clone(), hash.clone()));
                    intents.push(ClientIntent::ReloadPlugin {
                        plugin_id: pid,
                        content_hash: hash,
                        op_id,
                    });
                }
            }
            "ring0:toggle_safe_mode" => {
                let url = self.toggle_safe_mode_url();
                intents.push(ClientIntent::NavigateUrl { url });
            }
            "ring0:open_recovery" => {
                intents.push(ClientIntent::NavigateUrl {
                    url: "/recovery".to_owned(),
                });
            }
            "ring0:set_theme" => {
                let pref = match payload {
                    "light" => {
                        self.mode = ThemeMode::Light;
                        crate::state::ThemePreference::Light
                    }
                    "dark" => {
                        self.mode = ThemeMode::Dark;
                        crate::state::ThemePreference::Dark
                    }
                    _ => crate::state::ThemePreference::System,
                };
                self.state.theme_preference = pref;
                intents.push(ClientIntent::SetTheme { preference: pref });
            }
            "ring0:toggle_notify_away" => {
                let enabled = !self.state.notify_when_away;
                self.state.notify_when_away = enabled;
                intents.push(ClientIntent::SetNotifyAway { enabled });
            }
            "ring0:sign_out" => {
                if self.state.can_sign_out {
                    self.host_menu_open = false;
                    self.state.fence_stream(crate::state::ConnectionStatus::AuthRequired);
                    self.draft_store.clear();
                    intents.push(ClientIntent::SignOut);
                }
            }
            "ring0:reconnect" => {
                self.host_menu_open = false;
                intents.push(ClientIntent::ReconnectStream);
            }
            "ring0:jump_running_branch" => {
                if let Some(intent) = self.state.checkout_branch(payload) {
                    intents.push(intent);
                }
            }
            "ring0:retry_plugin" => {
                if let Ok(value) = serde_json::from_str::<Value>(payload)
                    && let Some(id) = value["plugin_id"].as_str()
                    && self.state.global_plugins().any(|plugin| plugin.plugin_id == id)
                {
                    return self.handle_global_hit("global:reload_plugin", id, intents);
                }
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
            // Regions that only swallow a click so it does not reach what lies below.
            "deck:bg" | "topbar:bg" | "rail:bg" | "inspector:bg" | "palette:scrim" | "palette:panel"
            | "composer:usage_popover" | "composer:menu_bg" | "host_menu:bg"
            | "turn:hover" | "dialog:surface" | "team:post_hover" | "team:sticky_surface" | "team:delivery" | "btw:card" => {}
            "composer:attach" => {
                return self.handle_hit_action("composer:pick_attachments", payload, intents);
            }
            "composer:model_menu" | "error:switch_model" => {
                self.permission_menu_open = false;
                self.composer.model_menu_open =
                    action == "error:switch_model" || !self.composer.model_menu_open;
                // The menu shows what the server reports now, not what the snapshot read.
                if self.composer.model_menu_open && !self.state.models.is_empty() {
                    self.composer.usage_popover_open = false;
                    intents.push(ClientIntent::RefreshModels);
                }
            }
            "composer:usage_menu" => {
                self.composer.usage_popover_open = !self.composer.usage_popover_open;
                if self.composer.usage_popover_open {
                    self.composer.model_menu_open = false;
                    if let Some(intent) = self.probe_context_cache_intent(false) {
                        intents.push(intent);
                    }
                }
            }
            "composer:handoff_now" => {
                self.hand_off(intents);
            }
            "composer:evict_model" | "launchpad:evict_model" => {
                let blocked = self
                    .state
                    .models
                    .iter()
                    .any(|m| m.id == payload && crate::bridge::unload_blocked(&m.status).is_some());
                if !blocked && !payload.is_empty() {
                    intents.push(ClientIntent::EvictModel {
                        model: payload.to_owned(),
                    });
                }
            }
            "composer:warm_model" => {
                if !payload.is_empty() {
                    intents.push(ClientIntent::WarmModel {
                        model: payload.to_owned(),
                    });
                }
            }
            "composer:retry_attachment" => {
                if let Some((scope, branch)) = self.active_composer_draft_key() {
                    self.composer.update_attachment_state(
                        &scope,
                        &branch,
                        payload,
                        AttachmentUploadState::Uploading { progress_pct: 0 },
                    );
                    intents.push(ClientIntent::RetryAttachment {
                        id: payload.to_owned(),
                    });
                }
            }
            "composer:send_blocked" | "composer:send_waiting" | "composer:send_empty" | "composer:evict_blocked"
            | "launchpad:evict_blocked" | "launchpad:ws_input_bg" | "launchpad:ws_menu_bg"
            | "launchpad:engine_unreachable" | "tray:attachments" | "viewer:closing" | "diff:scroll"
            | "turn:attachment" => {}
            "viewer:open" | "viewer:open_draft" => {
                self.open_viewer(action, payload);
            }
            "viewer:close" | "viewer:scrim" => {
                self.viewer.close(self.now_ms);
            }
            "viewer:previous" => self.viewer.step(-1),
            "viewer:next" => self.viewer.step(1),
            "viewer:toggle_compare" => {
                let comparing = !self.viewer.compare.is_empty();
                let change = match payload {
                    "single" => comparing,
                    "compare" => !comparing,
                    "" => true,
                    _ => false,
                };
                if change {
                    self.viewer.toggle_compare();
                }
            }
            "viewer:focus_cell" => {
                if let Ok(index) = payload.parse() {
                    self.viewer.focus_cell(index);
                }
            }
            "viewer:image" => {}
            "composer:perm_menu" | "topbar:danger_badge" => {
                if action == "topbar:danger_badge" && self.state.safe_mode {
                    self.host_menu_open = true;
                } else {
                    self.composer.model_menu_open = false;
                    self.permission_menu_open = !self.permission_menu_open;
                }
            }
            "composer:permission_current" => {
                self.permission_menu_open = false;
            }
            "composer:set_permission" => {
                self.permission_menu_open = false;
                let mode = crate::state::PermissionMode::parse(payload).unwrap_or(crate::state::PermissionMode::Ask);
                self.set_permission_mode_optimistic(mode, intents);
            }
            "plan:implement" => {
                self.implement_pending_plan(intents);
            }
            "plan:revise" => {
                let sid = self.state.session.as_ref().map(|s| s.uid.clone());
                let bid = self.state.active_branch_id().map(ToOwned::to_owned);
                if let (Some(sid), Some(bid)) = (sid, bid) {
                    let has_text = !self.composer.draft_for(&sid, &bid).text.trim().is_empty();
                    if has_text {
                        self.plan_revising = false;
                        if let Some(intent) = self.submit_or_expand_slash(&sid, &bid) {
                            intents.push(intent);
                        }
                    } else {
                        self.plan_revising = true;
                        self.fold.pause_focus = None;
                        self.composer.focused = true;
                        self.deck_pulse_started_ms = Some(self.now_ms);
                        intents.push(ClientIntent::FocusComposer);
                    }
                }
            }
            "plan:toggle" => {
                if let Ok(nid) = payload.parse::<i64>() {
                    self.fold.toggle_plan(nid, self.now_ms);
                    self.transcript_scroll.follow_tail = false;
                }
            }
            "plan:toggle_body" => {
                if let Ok(nid) = payload.parse::<i64>() {
                    if !self.fold.plan_body_open.insert(nid) {
                        self.fold.plan_body_open.remove(&nid);
                    }
                    self.transcript_scroll.follow_tail = false;
                }
            }
            "plan:jump" => {
                if let Ok(nid) = payload.parse::<i64>() {
                    if !self.fold.plan_open.contains(&nid) {
                        self.fold.toggle_plan(nid, self.now_ms);
                    }
                    if let Some(&top) = self.fold.plan_row_tops.get(&nid) {
                        self.transcript_scroll.scroll_y = (top - 48.0).max(0.0);
                        self.transcript_scroll.follow_tail = false;
                    }
                }
            }
            "ask:pick" => {
                let mut parts = payload.splitn(3, ':');
                if let (Some(cid_s), Some(fp), Some(opt_id)) = (parts.next(), parts.next(), parts.next())
                    && let Ok(cid) = cid_s.parse::<i64>()
                {
                    let ans = vf_harness_proto::plan::AskUserAnswer {
                        selected: vec![opt_id.to_owned()],
                        custom_text: None,
                    };
                    self.send_ask_user_answer(cid, fp, ans, false, intents);
                }
            }
            "ask:toggle" => {
                let mut parts = payload.splitn(3, ':');
                if let (Some(cid_s), Some(_fp), Some(opt_id)) = (parts.next(), parts.next(), parts.next())
                    && let Ok(cid) = cid_s.parse::<i64>()
                {
                    let set = self.fold.ask_selected.entry(cid).or_default();
                    if !set.insert(opt_id.to_owned()) {
                        set.remove(opt_id);
                    }
                }
            }
            "ask:submit" => {
                if let Some((cid_s, fp)) = payload.split_once(':')
                    && let Ok(cid) = cid_s.parse::<i64>()
                {
                    self.submit_multi_ask_user(cid, fp, intents);
                }
            }
            "ask:skip" => {
                if let Some((cid_s, fp)) = payload.split_once(':')
                    && let Ok(cid) = cid_s.parse::<i64>()
                {
                    self.send_ask_user_answer(
                        cid,
                        fp,
                        vf_harness_proto::plan::AskUserAnswer::default(),
                        true,
                        intents,
                    );
                }
            }
            "ask:other" => {
                self.ask_other_active = true;
                self.fold.pause_focus = None;
                self.composer.focused = true;
                self.deck_pulse_started_ms = Some(self.now_ms);
                intents.push(ClientIntent::FocusComposer);
            }
            "ask:toggle_row" => {
                if let Ok(cid) = payload.parse::<i64>() {
                    self.fold.toggle_ask(cid, self.now_ms);
                    self.transcript_scroll.follow_tail = false;
                }
            }
            "pulse:jump_question" => {
                if let Ok(cid) = payload.parse::<i64>()
                    && let Some(&(top, _)) = self.fold.ask_card_bounds.get(&cid)
                {
                    self.transcript_scroll.scroll_y = (top - 48.0).max(0.0);
                    self.transcript_scroll.follow_tail = false;
                }
            }
            "step:plan_blocked" | "ctx:noop" => {}
            "ctx:item" => {
                if let Ok(index) = payload.parse::<usize>() {
                    self.run_context_item(index, intents);
                }
            }
            "prose:link" => {
                intents.push(ClientIntent::OpenTarget {
                    target_kind: "url".to_owned(),
                    target: payload.to_owned(),
                });
            }
            "prose:copy_code" => {
                intents.push(ClientIntent::CopyText {
                    text: payload.to_owned(),
                });
            }
            "team:recipient_menu" => {
                self.recipient_menu_open = self.team.as_ref().is_some_and(|team| team.reply_to.is_none()) && !self.recipient_menu_open;
            }
            "team:toggle_external" => {
                let next = !self.team.as_ref().is_some_and(|t| t.snapshot.receive_external);
                return self.handle_hit_action(
                    "team:toggle_external_inbox",
                    if next { "on" } else { "off" },
                    intents,
                );
            }
            "topbar:crumb" => {
                self.command_palette_open = true;
                self.command_palette_selected = 0;
                self.palette_query.clear();
            }
            "topbar:details" => {
                // The inspector opens on the default tab for this stage.
                let opening = !self.right_stage.is_drawer();
                if opening {
                    self.panels.drawer_left_open = false;
                    if let Some(team) = &self.team {
                        if team.snapshot.team > 0 {
                            self.closed_team_panels.remove(&team.snapshot.team);
                        }
                        self.pending_team_auto_open = None;
                        if self.team_selected_member.is_none() {
                            self.team_selected_member = Some(team.snapshot.lead.clone());
                        }
                        self.peek_activity.fold.default_work_open = true;
                        self.peek_activity.fold.follow_last_step = true;
                        self.right_stage = crate::inspector::RightStageMode::Team;
                    } else {
                        self.right_stage = crate::inspector::RightStageMode::Details;
                    }
                } else {
                    self.close_right_stage_by_user();
                }
            }
            "launchpad:warm_model" => {
                if let Some(intent) = self.state.select_model(payload.to_owned(), None) {
                    intents.push(intent);
                }
                intents.push(ClientIntent::WarmModel {
                    model: payload.to_owned(),
                });
            }
            "approval:expand_preview" | "stream:expand_preview" => {
                self.fold.expanded_previews.insert(payload.to_owned());
            }
            "approval:allow_once" => {
                self.fold.split_menu_for = None;
                return self.handle_hit_action("exec:approve", payload, intents);
            }
            "approval:split_menu" => {
                self.fold.split_menu_for = if self.fold.split_menu_for.as_deref() == Some(payload) {
                    None
                } else {
                    Some(payload.to_owned())
                };
            }
            "approval:split_menu_bg" => {}
            "approval:allow_session" => {
                self.fold.split_menu_for = None;
                if let Some((call_id, fingerprint)) = payload.split_once(':')
                    && let Ok(call_node_id) = call_id.parse::<i64>()
                    && let Some(approval) = self.state.visible_approval(call_node_id)
                    && approval.fingerprint == fingerprint
                    && let Some(intent) =
                        self.approval_intent(approval, ApprovalDecision::AllowSession)
                {
                    intents.push(intent);
                }
            }
            "approval:deny" => {
                self.fold.split_menu_for = None;
                return self.handle_hit_action("exec:deny", payload, intents);
            }
            "approval:deny_and_steer" => {
                self.sync_deny_and_steer_binding();
                let bound = self.deny_and_steer_binding.as_ref().is_some_and(|b| {
                    payload.is_empty() || payload == format!("{}:{}", b.approval.call_node_id, b.approval.fingerprint)
                });
                if bound {
                    self.trigger_deny_and_steer(intents);
                }
            }
            "diff:revert_file" => {
                self.file_action_menu = None;
                let busy = self.run_busy()
                    || self.state.workspace_diff.as_ref().is_some_and(|d| d.workspace_busy);
                if busy || self.pending_diff_revert.is_some() || session_uid.is_empty() || payload.is_empty() {
                    return true;
                }
                let can_revert = self
                    .state
                    .workspace_diff
                    .as_ref()
                    .and_then(|d| d.files.iter().find(|f| f.path == payload))
                    .map_or(true, |f| f.can_revert);
                if !can_revert {
                    return true;
                }
                let request = vf_harness_proto::workspace::RevertDiffRequest::File {
                    path: payload.to_owned(),
                    confirm_irreversible: false,
                };
                self.pending_diff_revert = Some(PendingDiffRevert {
                    session_uid: session_uid.clone(),
                    path: payload.to_owned(),
                    hunk_idx: None,
                    request: request.clone(),
                    started_ms: self.now_ms,
                });
                intents.push(ClientIntent::RevertSessionDiff {
                    session_uid,
                    request,
                });
            }
            "diff:revert_hunk" => {
                let busy = self.run_busy()
                    || self.state.workspace_diff.as_ref().is_some_and(|d| d.workspace_busy);
                if busy || self.pending_diff_revert.is_some() || session_uid.is_empty() {
                    return true;
                }
                if let Some((path, idx_s)) = payload.rsplit_once(':')
                    && let Ok(hunk_idx) = idx_s.parse::<usize>()
                    && let Some(hunk) = self
                        .state
                        .workspace_diff
                        .as_ref()
                        .and_then(|d| d.files.iter().find(|f| f.path == path))
                        .and_then(|f| f.hunks.get(hunk_idx))
                        .filter(|h| h.can_revert)
                        .cloned()
                {
                    let request = vf_harness_proto::workspace::RevertDiffRequest::Hunk {
                        path: path.to_owned(),
                        hunk,
                        confirm_irreversible: false,
                    };
                    self.pending_diff_revert = Some(PendingDiffRevert {
                        session_uid: session_uid.clone(),
                        path: path.to_owned(),
                        hunk_idx: Some(hunk_idx),
                        request: request.clone(),
                        started_ms: self.now_ms,
                    });
                    intents.push(ClientIntent::RevertSessionDiff {
                        session_uid,
                        request,
                    });
                }
            }
            "diff:undo_revert" => {
                self.undo_toast = None;
                let undo_id = if !payload.is_empty() {
                    Some(payload.to_owned())
                } else {
                    self.last_diff_undo
                        .as_ref()
                        .filter(|u| u.session_uid == session_uid && self.now_ms < u.expires_at_ms)
                        .map(|u| u.undo_id.clone())
                };
                self.last_diff_undo = None;
                if let Some(undo_id) = undo_id
                    && !session_uid.is_empty()
                {
                    intents.push(ClientIntent::UndoSessionDiffRevert {
                        session_uid,
                        undo_id,
                    });
                }
            }
            "diff:revert_confirm_cancel" => {
                self.irreversible_revert_dialog = None;
            }
            "diff:revert_confirm_apply" => {
                if let Some(dlg) = self.irreversible_revert_dialog.take() {
                    let hunk_idx = dlg.hunk_idx;
                    let (path, request) = match dlg.request {
                        vf_harness_proto::workspace::RevertDiffRequest::File { path, .. } => (
                            path.clone(),
                            vf_harness_proto::workspace::RevertDiffRequest::File {
                                path,
                                confirm_irreversible: true,
                            },
                        ),
                        vf_harness_proto::workspace::RevertDiffRequest::Hunk { path, hunk, .. } => (
                            path.clone(),
                            vf_harness_proto::workspace::RevertDiffRequest::Hunk {
                                path,
                                hunk,
                                confirm_irreversible: true,
                            },
                        ),
                    };
                    self.pending_diff_revert = Some(PendingDiffRevert {
                        session_uid: dlg.session_uid.clone(),
                        path,
                        hunk_idx,
                        request: request.clone(),
                        started_ms: self.now_ms,
                    });
                    intents.push(ClientIntent::RevertSessionDiff {
                        session_uid: dlg.session_uid,
                        request,
                    });
                }
            }
            "turn:copy" => {
                if let Ok(nid) = payload.parse::<i64>()
                    && let Some(turn) = self.stream_turns().into_iter().find(|t| t.node_id == nid)
                {
                    intents.push(ClientIntent::CopyText {
                        text: crate::stream::turn_markdown(&turn),
                    });
                    self.fold.copied = Some((nid, self.now_ms));
                }
            }
            "turn:rewind" => {
                if let Ok(nid) = payload.parse::<i64>() {
                    self.rewind_turn(nid, intents);
                }
            }
            "sessions:copy_md" | "sessions:export_md" => {
                self.sessions.menu = None;
                self.export_markdown(payload, action == "sessions:copy_md", intents);
            }
            "error:edit_prompt" => {
                if let Ok(nid) = payload.parse::<i64>() {
                    self.begin_fork_edit_for_node(nid, intents);
                }
            }
            "error:retry" => {
                let nid = payload.parse::<i64>().ok().or_else(|| {
                    self.state
                        .active_branch_path()
                        .into_iter()
                        .rev()
                        .find(|n| n.kind == NodeKind::User)
                        .map(|n| n.id)
                });
                if let Some(nid) = nid
                    && self.begin_fork_edit_for_node(nid, intents)
                    && let Some(intent) = self.submit_composer(&session_uid, &branch_id)
                {
                    intents.push(intent);
                }
            }
            "error:remove_image" | "error:remove_image_retry" => {
                let nid = payload.parse::<i64>().ok().or_else(|| {
                    self.state
                        .active_branch_path()
                        .into_iter()
                        .rev()
                        .find(|n| n.kind == NodeKind::User)
                        .map(|n| n.id)
                });
                if let Some(nid) = nid
                    && self.begin_fork_edit_for_node(nid, intents)
                {
                    self.composer.clear_attachments(&session_uid, &branch_id);
                    if action == "error:remove_image_retry"
                        && let Some(intent) = self.submit_composer(&session_uid, &branch_id)
                    {
                        intents.push(intent);
                    }
                }
            }
            "turn:more_menu" => {
                let nid = payload.parse::<i64>().ok();
                self.turn_menu = if self.turn_menu == nid { None } else { nid };
            }
            "turn:scroll_to" => {
                if let Ok(nid) = payload.parse::<i64>()
                    && let Some((_, top)) = self.turn_tops.iter().find(|(id, _)| *id == nid)
                {
                    let delta = *top - self.transcript_scroll.scroll_y;
                    self.transcript_scroll.follow_tail = false;
                    self.transcript_scroll.scroll_by(
                        delta,
                        &self.last_transcript_metrics,
                        self.last_transcript_viewport_h,
                    );
                    if self.current_panes().right_overlay() {
                        self.close_right_stage();
                    }
                }
            }
            "turn:toggle_step" => {
                if let Ok(nid) = payload.parse::<i64>() {
                    self.set_focused_node(Some(nid));
                    self.pin_stream_for_toggle();
                    self.fold.toggle_step(nid, self.now_ms);
                }
            }
            "turn:toggle_work" => {
                if let Some((turn, seg)) = payload.split_once(':')
                    && let (Ok(turn), Ok(seg)) = (turn.parse::<i64>(), seg.parse::<usize>())
                {
                    self.pin_stream_for_toggle();
                    self.fold.toggle_work_instant((turn, seg));
                }
            }
            "inspector:resize" => {
                let (x, start_w) = match self
                    .last_frame
                    .as_ref()
                    .and_then(|f| f.hit_regions.iter().find(|r| r.action == "inspector:resize"))
                {
                    Some(r) => {
                        let x = r.rect.x + r.rect.w * 0.5;
                        let drawn = (self.last_viewport.0 - x)
                            .clamp(crate::tokens::INSPECTOR_MIN_W, crate::tokens::INSPECTOR_MAX_W);
                        (x, drawn)
                    }
                    None => (0.0, self.inspector_w),
                };
                self.inspector_drag = Some((x, start_w));
            }
            "team:copy_patch" => {
                let loaded = self.team.as_ref().and_then(|team| {
                    (team.selected_patch_member.as_deref() == Some(payload))
                        .then(|| team.selected_patch_text.clone())
                        .flatten()
                });
                match loaded {
                    Some(text) => intents.push(ClientIntent::CopyText { text }),
                    None => return self.handle_hit_action("team:load_patch", payload, intents),
                }
            }
            _ => return false,
        }
        true
    }

    /// Whether the held keys turn a click on a row into a selection.
    fn picks_rows(&self, payload: &str) -> bool {
        (self.last_shift_down || self.last_mod_down) && payload.split_once("/row/")
            .is_some_and(|(id, _)| self.page_frame.batch_lists.contains(id))
    }

    pub(super) fn page_action(&self, id: &str) -> Option<ViewButtonAction> {
        self.page_frame.actions.iter().find(|action| action.id == id).cloned()
    }

    pub(super) fn open_plugin_page(&mut self, plugin_id: &str, view_id: &str, param: Option<String>) {
        if !self.state.plugin_pages().any(|(plugin, view)| {
            plugin.plugin_id == plugin_id && view.id == view_id && view.param.is_some() == param.is_some()
        }) { return; }
        let next = crate::inspector::RightStageMode::PluginPanel {
            plugin_id: plugin_id.to_owned(), view_id: view_id.to_owned(), param,
        };
        if next == self.right_stage { return; }
        if !matches!(self.right_stage, crate::inspector::RightStageMode::PluginPanel { .. }) {
            self.plugin_views.full_stage = false;
        }
        if matches!(&next, crate::inspector::RightStageMode::PluginPanel { param: Some(_), .. }) {
            if matches!(&self.right_stage, crate::inspector::RightStageMode::PluginPanel { plugin_id: id, param: None, .. } if id == plugin_id) {
                self.plugin_views.parents.push(self.right_stage.clone());
            }
        } else {
            self.plugin_views.parents.clear();
        }
        self.save_plugin_scroll();
        self.right_stage = next;
        self.plugin_views.refresh();
        self.restore_plugin_scroll();
        self.panels.drawer_left_open = false;
    }

    pub(super) fn sync_page_edit(&mut self) {
        if self.page_interaction.edit_due.is_none_or(|due| self.now_ms < due) { return; }
        self.page_interaction.edit_due = None;
        let Some((action, draft)) = &self.page_interaction.edit else { return; };
        let Some(change) = action.on_change.clone() else { return; };
        let previous = self.page_interaction.edit_synced.as_deref().or_else(|| action.value.as_str()).unwrap_or_default();
        if previous == draft { return; }
        self.page_interaction.edit_synced = Some(draft.clone());
        let mut call = action.clone();
        call.value = json!(draft);
        call.action = change;
        if let Some(current) = self.page_action(&call.id) {
            call.doc = current.doc;
            call.item = current.item;
        }
        let mut intents = Vec::new();
        self.activate_view_action_in(call, false, true, &mut intents);
        self.frame_intents.extend(intents);
        self.needs_rerender = true;
    }

    pub(super) fn commit_page_edit(&mut self, enter: bool, intents: &mut Vec<ClientIntent>) {
        use crate::view_renderer::InputKind;
        if enter && self.page_interaction.edit.as_ref().is_some_and(|(action, _)| {
            matches!(action.input, Some(InputKind::Text { multiline: true }))
        }) { return; }
        let Some((mut action, draft)) = self.page_interaction.edit.take() else { return };
        self.page_interaction.edit_due = None;
        self.page_interaction.focus = None;
        self.needs_rerender = true;
        let synced = self.page_interaction.edit_synced.take();
        if std::mem::take(&mut self.page_interaction.edit_composing) { return; }
        if let Some(current) = self.page_action(&action.id) {
            action.doc = current.doc;
            action.item = current.item;
        }
        action.value = if let Some(kind @ InputKind::Number { clearable, .. }) = action.input.as_ref() {
            if *clearable && draft.trim().is_empty() {
                if action.value.is_null() { return; }
                Value::Null
            } else {
                let Some(value) = draft.parse::<f64>().ok().and_then(|n| kind.number(n)) else { return };
                if Some(value) == action.value.as_f64() { return; }
                json!(value)
            }
        } else {
            let previous = if action.on_change.as_ref() == Some(&action.action) {
                synced.as_deref().or_else(|| action.value.as_str())
            } else { action.value.as_str() };
            if draft == previous.unwrap_or_default() { return; }
            json!(draft)
        };
        self.activate_view_action_in(action, false, true, intents);
    }

    pub(crate) fn activate_view_action(&mut self, act: ViewButtonAction, intents: &mut Vec<ClientIntent>) {
        self.activate_view_action_in(act, false, false, intents);
    }

    fn activate_view_action_in(&mut self, act: ViewButtonAction, new_session: bool, coalesce: bool, intents: &mut Vec<ClientIntent>) {
        use vf_harness_proto::view::{OpenTarget, RunArgs, view_text, web_url};
        let mut local = self.state.local_states.get(&act.instance_id).cloned().unwrap_or_else(|| json!({}));
        local["value"] = act.value.clone();
        let ctx = EvalContext { doc: &act.doc, local: &local, item: act.item.as_ref() };
        let session = self.state.session.as_ref().map(|s| s.uid.clone()).unwrap_or_default();
        match act.action {
            ViewAction::ScrollTo { target } => if let Some(target) = view_text(&target, &ctx) {
                self.page_interaction.local_scroll = None;
                self.page_interaction.scroll_target = Some((target, None));
                self.needs_rerender = true;
            },
            ViewAction::SetLocal { key, value, scroll_to } => {
                let value = match value {
                    Some(expr) => eval_expr(&expr, &ctx, &EvalBudget::default()).ok(),
                    None => Some(act.value),
                };
                let Some(value) = value else { return; };
                if let Some((list, _)) = act.id.split_once("/selection/")
                    && let Some(page) = self.plugin_views.queries.get_mut(list)
                {
                    page.selection_locals.insert((act.instance_id.clone(), key.clone()));
                }
                let was_on = local[&key] == true;
                if !was_on && value == true && let Some(target) = scroll_to.and_then(|target| view_text(&target, &ctx)) {
                    self.page_interaction.local_scroll = Some(crate::view_renderer::LocalScroll {
                        instance: act.instance_id.clone(), key: key.clone(),
                        before: [*self.plugin_scroll(false), *self.plugin_scroll(true)], landed: None,
                    });
                    self.page_interaction.scroll_target = Some((target, None));
                    self.needs_rerender = true;
                } else if was_on && value == false {
                    self.finish_local_scroll(&act.instance_id, &key, true);
                }
                self.state.set_local_value(&act.instance_id, &key, value);
            }
            ViewAction::Invoke { tool, args, then_open } if (self.global.catalog_loaded && self.global.route.is_some()
                || !session.is_empty() && !self.state.is_read_only_member())
                && self.state.connection == crate::state::ConnectionStatus::Connected
                && self.state.plugin_enabled(&act.plugin_id) && (self.plugin_views.pending.is_none() || coalesce) => {
                let args = match args {
                    Some(expr) => eval_expr(&expr, &ctx, &EvalBudget::default()).ok(),
                    None => Some(json!({})),
                };
                if let Some(args) = args {
                    let then_open = match then_open {
                        Some(OpenTarget::Page { id, param: None }) => Some((id, None)),
                        Some(OpenTarget::Page { id, param: Some(expr) }) => view_text(&expr, &ctx).map(|p| (id, Some(p))),
                        _ => None,
                    };
                    let selection = act.id.split_once("/selection/").and_then(|(list, _)| Some((self.plugin_views.queries.get(list)?.generation,
                        serde_json::from_value(act.item.as_ref()?["keys"].clone()).ok()?))).unwrap_or_default();
                    let label = act.button_label.as_deref().unwrap_or("Confirm").to_owned();
                    let verb = act.button_label.as_deref().unwrap_or("Change");
                    let session = if self.global.route.is_some() { String::new() } else { session };
                    let call = super::plugin_pages::Invocation { session, plugin_title: act.plugin_title,
                        plugin: act.plugin_id, op: self.state.next_op_id(), tool, args, label,
                        title: format!("{verb} {}?", act.target_title), action: act.id, instance: act.instance_id,
                        then_open, selection };
                    if self.plugin_views.pending.is_some() || (coalesce && self.plugin_views.confirmation.is_some()) {
                        self.plugin_views.coalesced_next = Some(call);
                    } else {
                        intents.push(call.intent(false));
                        self.plugin_views.pending = Some((call, false));
                    }
                }
            }
            ViewAction::Run { tool, args, summary } => {
                let args = match args {
                    RunArgs::Object(args) => Some(Value::Object(args)),
                    RunArgs::Expression(expr) => eval_expr(&expr, &ctx, &EvalBudget::default()).ok(),
                };
                let summary = view_text(&summary, &ctx);
                if let Some((args, summary)) = args.filter(Value::is_object).zip(summary.filter(|s| !s.trim().is_empty())) {
                    let op = self.state.next_op_id();
                    self.start_page_run(super::PluginRunRequest {
                        instance: act.instance_id, action: act.id, plugin: act.plugin_id, tool, args, summary, op,
                    }, intents);
                }
            }
            ViewAction::Invoke { .. } => {}
            ViewAction::Open { target } => match target {
                OpenTarget::Page { id, param } => {
                    let param = param.as_deref().and_then(|s| view_text(s, &ctx));
                    if self.global.route.is_some() {
                        self.open_global_plugin(&act.plugin_id, Some(&id), param, intents);
                    } else {
                        self.open_plugin_page(&act.plugin_id, &id, param);
                    }
                }
                OpenTarget::Url { href } => {
                    if let Some(target) = view_text(&href, &ctx).filter(|s| web_url(s)) {
                        intents.push(ClientIntent::OpenTarget { target_kind: "url".into(), target });
                    }
                }
                OpenTarget::Node { id, session: target_session, branch } => {
                    if let Some(node) = view_text(&id, &ctx).and_then(|id| id.parse().ok()) {
                        let target = |value: Option<String>| value.as_deref().and_then(|s| view_text(s, &ctx))
                            .filter(|s| !s.trim().is_empty());
                        let sid = target(target_session).unwrap_or_else(|| session.clone());
                        let current_branch = self.state.active_branch_id().unwrap_or("main");
                        let branch = target(branch).unwrap_or_else(|| if sid == session {
                            current_branch.to_owned()
                        } else {
                            self.sessions.branch_of.get(&sid).cloned().unwrap_or_else(|| "main".into())
                        });
                        if self.global.route.is_none() && sid == session && branch == current_branch {
                            self.set_focused_node(Some(node));
                        } else if !sid.is_empty() {
                            self.jump_to_node(sid, branch, node, intents);
                        }
                    }
                }
                OpenTarget::Viewer { hashes, labels, index, compare } => {
                    let eval = |source| eval_expr(source, &ctx, &EvalBudget::default()).unwrap_or_default();
                    let entries = eval(&hashes);
                    let labels = labels.as_deref().map(eval).unwrap_or_default();
                    let index = index.as_deref().map(eval).as_ref().and_then(Value::as_u64)
                        .and_then(|index| usize::try_from(index).ok()).unwrap_or_default();
                    self.open_plugin_viewer(&act.plugin_id, ("view:button", &act.id), &entries, &labels, index, compare);
                }
                OpenTarget::Blob { hash } => {
                    if let Some(hash) = view_text(&hash, &ctx) {
                        intents.push(ClientIntent::DownloadBlob { hash, file_name: "attachment".into() });
                    }
                }
                OpenTarget::File { path } => {
                    if let Some(path) = view_text(&path, &ctx) {
                        self.insert_mention(&path, None, false, intents);
                    }
                }
            },
            ViewAction::Compose { text, attachments } => {
                let attachments = attachments.map(|source| {
                    let entries = eval_expr(&source, &ctx, &EvalBudget::default()).unwrap_or_default();
                    self.view_attachments(&act.plugin_id, &entries)
                });
                if let Some(text) = view_text(&text, &ctx) {
                    self.compose_from_view(text, attachments, new_session, intents);
                }
            }
        }
    }

    /// Handles toast, card menu and rollback hit actions. Returns whether it did.
    pub(super) fn handle_phase_two_hit(
        &mut self,
        action: &str,
        payload: &str,
        intents: &mut Vec<ClientIntent>,
    ) -> bool {
        match action {
            "rollback:noop" | "card:menu_noop" | "toast:bg" => {}
            "toast:action" => {
                if let Some(toast) = self.undo_toast.take() {
                    if toast.action == "plugin:undo" {
                        if self.now_ms < toast.until_ms {
                            self.undo_plugin_call(&toast.payload, intents);
                        }
                    } else if toast.action == "sessions:unarchive" {
                        let revision = self.archive_undo.take()
                            .filter(|(uid, _)| uid == &toast.payload)
                            .map(|(_, revision)| revision);
                        self.unarchive_session(&toast.payload, revision, intents);
                    } else {
                        self.handle_hit_action(&toast.action, &toast.payload, intents);
                    }
                }
            }
            "card:menu" => {
                if let Ok(cid) = payload.parse::<i64>() {
                    self.state.card_menu_open = if self.state.card_menu_open == Some(cid) {
                        None
                    } else {
                        Some(cid)
                    };
                    self.set_focused_node(Some(cid));
                }
            }
            "rollback:open" => {
                if let Ok(nid) = payload.parse::<i64>() {
                    self.open_rollback_for_node(nid, intents);
                }
            }
            "rollback:open_range" => {
                if let Some((a, t)) = payload.split_once(':')
                    && let (Ok(anchor), Ok(tip)) = (a.parse::<i64>(), t.parse::<i64>())
                {
                    if self.state.run_blocks_rollback() {
                        self.state.toast = Some(ToastMessage {
                            text: "Stop the run first. A running tool can write the same files."
                                .to_owned(),
                            tone: ToastTone::Warning,
                        });
                    } else {
                        self.request_rollback_preflight(
                            RollbackRequest::Range {
                                anchor: Some(anchor),
                                tip,
                            },
                            None,
                            intents,
                        );
                    }
                }
            }
            "rollback:retry" => {
                if let Some(p) = self.rollback_retry.take() {
                    self.request_rollback_preflight(p.request, p.node_id, intents);
                }
            }
            "rollback:undo" => {
                if let Ok(record) = payload.parse::<i64>()
                    && !self.state.is_archived_rollback(record)
                {
                    if self.state.run_blocks_rollback() {
                        self.state.toast = Some(ToastMessage {
                            text: "Stop the run first. A running tool can write the same files."
                                .to_owned(),
                            tone: ToastTone::Warning,
                        });
                    } else {
                        self.request_rollback_preflight(
                            RollbackRequest::Undo { record },
                            Some(record),
                            intents,
                        );
                    }
                }
            }
            "rollback:focus_record" => {
                if let Ok(record) = payload.parse::<i64>() {
                    self.set_focused_node(Some(record));
                    self.transcript_scroll.follow_tail = false;
                    self.transcript_scroll.anchor_id = Some(format!("rb-{record}"));
                    self.transcript_scroll.anchor_offset_in_item = 0.0;
                }
            }
            "rollback:save_menu" => {
                if let Ok(record) = payload.parse::<i64>()
                    && !self.state.rollback_save_open.remove(&record)
                {
                    self.state.rollback_save_open.insert(record);
                }
            }
            "rollback:save_blob" => {
                if let Some((hash, path)) = payload.split_once('|') {
                    let file_name = path.rsplit('/').next().unwrap_or(path).to_owned();
                    intents.push(ClientIntent::DownloadBlob {
                        hash: hash.to_owned(),
                        file_name,
                    });
                }
            }
            "rollback:cancel" => {
                if self.rollback.as_ref().is_some_and(|d| !d.is_applying()) {
                    self.close_rollback();
                }
            }
            "rollback:apply" => self.apply_rollback(intents),
            "rollback:check_again" => {
                if let Some(d) = self.rollback.take() {
                    self.request_rollback_preflight(d.request, None, intents);
                    if let Some(p) = self.rollback_pending.as_mut() {
                        p.return_focus = d.return_focus;
                    }
                }
            }
            "rollback:toggle" => {
                if let Some(d) = self.rollback.as_mut() {
                    d.toggle_ready(payload);
                }
            }
            "rollback:open_file" => {
                let vw = self.last_viewport.0;
                if let Some(d) = self.rollback.as_mut() {
                    d.focus = RollbackFocus::FileList;
                    d.open_file(payload, vw);
                }
            }
            "rollback:toggle_already" => {
                if let Some(d) = self.rollback.as_mut() {
                    d.already_open = !d.already_open;
                }
            }
            "rollback:toggle_details" => {
                if let Some(d) = self.rollback.as_mut() {
                    d.details_open = !d.details_open;
                    d.focus = RollbackFocus::Details;
                }
            }
            "rollback:back" => {
                if let Some(d) = self.rollback.as_mut() {
                    d.narrow_compare = false;
                }
            }
            "rollback:tab" => {
                if let Some(d) = self.rollback.as_mut() {
                    d.tab = match payload {
                        "since_agent" => DiffTab::SinceAgent,
                        "agents_change" => DiffTab::AgentsChange,
                        _ => DiffTab::IfRestored,
                    };
                    d.diff_scroll = 0.0;
                    d.focus = RollbackFocus::DiffTabs;
                }
            }
            "rollback:choose" => {
                if let Some(d) = self.rollback.as_mut()
                    && let Some((choice, path)) = payload.split_once('|')
                {
                    let c = if choice == "restore_before" {
                        FileRollbackChoice::RestoreBefore
                    } else {
                        FileRollbackChoice::KeepCurrent
                    };
                    d.set_choice(path, c);
                    d.focus = RollbackFocus::Choice;
                }
            }
            "rollback:copy_hash" => {
                intents.push(ClientIntent::CopyText {
                    text: payload.to_owned(),
                });
            }
            "rollback:diff_area" => {}
            _ => return false,
        }
        true
    }
}
