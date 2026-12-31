use super::*;

impl VfWebApp {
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
        self.route_key_down_with_repeat(
            mod_primary,
            ctrl,
            alt,
            shift,
            key,
            false,
            session_uid,
            branch_id,
        )
    }

    /// Routes a key chord with explicit `repeat` tracking for dialog and approval safeguards.
    #[allow(clippy::too_many_arguments)]
    pub fn route_key_down_with_repeat(
        &mut self,
        mod_primary: bool,
        ctrl: bool,
        alt: bool,
        shift: bool,
        key: String,
        repeat: bool,
        session_uid: &str,
        branch_id: &str,
    ) -> (bool, Vec<ClientIntent>) {
        self.route_key_down_with_input_policy(
            mod_primary,
            ctrl,
            alt,
            shift,
            key,
            repeat,
            false,
            session_uid,
            branch_id,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn route_key_down_with_input_policy(
        &mut self,
        mod_primary: bool,
        ctrl: bool,
        alt: bool,
        shift: bool,
        key: String,
        repeat: bool,
        prefer_text: bool,
        session_uid: &str,
        branch_id: &str,
    ) -> (bool, Vec<ClientIntent>) {
        self.note_motion_event();
        if let Some(confirm) = &mut self.plugin_views.confirmation
            && !self.dialogs.is_open() && !self.state.has_pending_approval()
        {
            let mut intents = Vec::new();
            if !repeat && !alt && key == "Enter" && (mod_primary || confirm.confirm_focused) {
                self.confirm_plugin_call(&mut intents);
            } else if key == "Escape" || (!repeat && !mod_primary && key == "Enter") {
                self.plugin_views.confirmation = None;
                self.plugin_views.run_after_edit = None;
            } else if !mod_primary && matches!(key.as_str(), "Tab" | "ArrowLeft" | "ArrowRight") {
                confirm.confirm_focused = !confirm.confirm_focused;
            }
            self.needs_rerender = true;
            return (true, intents);
        }
        if key == "Escape" && !mod_primary && !ctrl && !alt && !shift
            && !self.has_blocking_dialog() && self.top_escape_surface() == Some(SurfaceId::PluginPicker)
        {
            self.close_picker();
            return (true, Vec::new());
        }
        if !mod_primary && !ctrl && !alt && !shift {
            let mut intents = Vec::new();
            if self.context_menu_key(&key, &mut intents) {
                return (true, intents);
            }
        }
        if !mod_primary && !ctrl && !alt {
            if self.viewer.is_open() && key.eq_ignore_ascii_case("c") && !prefer_text
                && !self.composer.focused && self.page_interaction.edit.is_none()
            {
                if !repeat {
                    self.viewer.toggle_compare();
                    self.needs_rerender = true;
                }
                return (true, Vec::new());
            }
            if self.viewer_key(&key) {
                return (true, Vec::new());
            }
        }
        if self.tree_nav.is_visible() && !self.has_blocking_dialog() {
            let mut intents = Vec::new();
            let handled = self.tree_key(&key, mod_primary, shift, &mut intents);
            return (handled || !prefer_text, intents);
        }
        if key == "Escape" && self.workspace_editor.is_some() {
            let surface = if self.is_team_launchpad() {
                SurfaceId::ALL.iter().copied().find(|surface| {
                    surface.spec().layer == crate::surfaces::LayerKind::ComposerPopover
                        && surface.is_open(self)
                })
            } else {
                None
            };
            surface.unwrap_or(SurfaceId::WorkspaceEditor).close(self);
            self.last_escape_ms = None;
            return (true, Vec::new());
        }
        let mut intents = Vec::new();
        if mod_primary && !shift && !alt && key.eq_ignore_ascii_case("z") && (self.tree_undo_available() || !prefer_text && self.plugin_undo_available()) {
            if !repeat { self.handle_hit_action("toast:action", "", &mut intents); }
            return (true, intents);
        }
        let chord = KeyChord { mod_primary, ctrl, alt, shift, key: key.clone() };
        if !self.has_blocking_dialog()
            && self.key_router.route(&chord, KeyContext::default(), self.state.safe_mode) == KeyRouteResult::Host(HostAction::OpenSettings)
        {
            if !repeat { self.handle_hit_action("global:settings", "", &mut intents); }
            return (true, intents);
        }
        if self.global.route.is_some() && !mod_primary && !ctrl && !alt && !shift && key == "Escape" {
            if let Some(surface) = self.top_escape_surface() {
                surface.close(self);
            } else if self.page_interaction.escape() || self.escape_query_layer(&mut intents) {
            } else if self.panels.drawer_left_open {
                self.panels.drawer_left_open = false;
            } else if !prefer_text && !self.has_blocking_dialog() && !repeat {
                self.return_from_global(&mut intents);
            }
            self.needs_rerender = true;
            return (true, intents);
        }
        if self.state.is_read_only_member() {
            if key == "Escape" {
                return (self.close_escape_layer_with_intents(&mut intents), intents);
            }
            if !prefer_text && !alt && !shift && !self.has_drawer_blocking_overlay() {
                if mod_primary && self.turn_detail_target().is_some() && matches!(key.as_str(), "ArrowUp" | "ArrowDown") {
                    self.step_user_turn(key == "ArrowDown");
                    return (self.open_focused_turn_detail(&mut intents), intents);
                }
                if !mod_primary && !ctrl { return (self.turn_detail_key(&key, &mut intents), intents); }
            }
            return (false, intents);
        }
        let ctx = KeyContext {
            in_text_input: self.composer.focused,
            approval_dialog_open: self.dialogs.is_open()
                || self.rollback.is_some()
                || self.approval_dialog_open
                || self.state.has_pending_approval(),
            focused_tool_card: self
                .focused_node_id
                .is_some_and(|id| self.state.execs.contains_key(&id)),
        };
        if ctx.approval_dialog_open
            && mod_primary
            && shift
            && !ctrl
            && !alt
            && key == "Enter"
        {
            if repeat {
                return (true, intents);
            }
            if let Some(cid) = self.focused_node_id
                && self.card_focused_for_500ms(cid)
                && let Some(ov) = self.state.execs.get(&cid)
                && ov.session_rule.is_some()
                && let Some(approval) = &self.focused_approval
                && self.approval_allow_visible_in_last_frame(approval)
                && let Some(intent) = self.approval_intent(approval, ApprovalDecision::AllowSession)
            {
                self.fold.split_menu_for = None;
                intents.push(intent);
            }
            return (true, intents);
        }

        if matches!(
            self.key_router.route(&chord, ctx, self.state.safe_mode),
            KeyRouteResult::Reserved(ReservedAction::ToggleSafeMode)
        ) {
            let url = self.toggle_safe_mode_url();
            intents.push(ClientIntent::NavigateUrl { url });
            return (true, intents);
        }

        if let Some(routed) =
            self.route_dialog_and_changes_key(mod_primary, ctrl, alt, shift, &key, repeat)
        {
            intents.extend(routed);
            return (true, intents);
        }

        if !prefer_text && !self.composer.focused && !mod_primary && !ctrl && !alt && !shift
            && !self.has_drawer_blocking_overlay()
        {
            if self.turn_detail_key(&key, &mut intents) { return (true, intents); }
        }
        if self.global.route.is_none() && self.team.is_some() && !self.has_drawer_blocking_overlay() {
            if !mod_primary && !ctrl && !alt && key == "Tab" && self.composer.focused && !self.mention_open
                && let Some(id) = self.team.as_ref().and_then(|team| team.latest_question())
            {
                self.handle_hit_action("team:ask_focus", &id.to_string(), &mut intents);
                self.handle_hit_action("team:post_locate", &id.to_string(), &mut intents);
                return (true, intents);
            }
            if !mod_primary && !ctrl && !alt && self.team_question_key(&key, &mut intents) {
                return (true, intents);
            }
            let lower = key.to_ascii_lowercase();
            if (mod_primary && ((!alt && lower == "z") || (shift && (lower == "b" || lower == "t"))
                || matches!(key.as_str(), "ArrowUp" | "ArrowDown")))
                && !(mod_primary && lower == "z" && self.undo_toast.is_some())
            {
                return (true, intents);
            }
            if !mod_primary && !ctrl && !alt && !self.composer.focused && matches!(lower.as_str(), "z" | "escape" | "esc")
                && !(key == "Escape" && (self.current_panes().has_overlay_drawer()
                    || self.turn_detail_target().is_some()
                    || self.team_context_member.is_some()
                    || matches!(self.right_stage, crate::inspector::RightStageMode::PluginPanel { .. })
                    || (self.plugin_page_accepts_keys()
                        && (self.page_interaction.edit.is_some() || self.page_interaction.menu.is_some()))))
            {
                if let Some(team) = self.team.as_mut() {
                    team.reply_to = None;
                }
                return (true, intents);
            }
        }
        if !mod_primary && !ctrl && !alt && self.picker_key(&key, &mut intents) {
            return (true, intents);
        }
        if !prefer_text && !mod_primary && !ctrl && !alt && !self.composer.focused
            && self.plugin_page_accepts_keys()
        {
            if key.eq_ignore_ascii_case("c") && self.page_interaction.menu.is_none()
                && self.page_interaction.edit.is_none() && self.page_interaction.picker.is_none()
                && let Some(id) = self.page_interaction.stage_focus.as_ref()
                    .filter(|id| self.page_frame.stages.get(*id).is_some_and(|frame| frame.cells.len() == 2))
                    .or_else(|| self.page_frame.stages.iter().find_map(|(id, frame)| (frame.cells.len() == 2).then_some(id)))
                    .cloned()
            {
                if !repeat {
                    self.handle_hit_action("view:stage_button", &format!("{id}/wipe"), &mut intents);
                    self.needs_rerender = true;
                }
                return (true, intents);
            }
            if !shift && self.step_stage(&key, &mut intents) || self.query_key(&key, &mut intents) { return (true, intents); }
            if key == "Tab" && self.move_page_focus(shift).is_some() {
                return (true, intents);
            }
            if self.page_interaction.edit.is_none()
                && let Some(id) = self.page_interaction.focus.clone()
            {
                if matches!(key.as_str(), "ArrowLeft" | "ArrowRight")
                    && let Some(mut action) = self.page_action(&id)
                    && let Some(kind @ crate::view_renderer::InputKind::Number { min, step, track: Some(_), .. }) = action.input.as_ref()
                {
                    let n = action.value.as_f64().unwrap_or(min.unwrap_or_default());
                    let direction = if key == "ArrowLeft" { -1.0 } else { 1.0 };
                    if let Some(next) = kind.number(n + direction * step * if shift { 5.0 } else { 1.0 })
                        && next != n
                    {
                        action.value = serde_json::json!(next);
                        self.activate_view_action(action, &mut intents);
                        self.needs_rerender = true;
                    }
                    return (true, intents);
                }
                if key == "Enter" || key == " " {
                    let hit = self.last_frame.as_ref().and_then(|frame| frame.hit_regions.iter().rev()
                        .find(|hit| matches!(hit.action.as_str(), "view:menu" | "view:picker" | "view:button" | "view:fold") && hit.payload == id))
                        .map(|hit| hit.action.clone());
                    let action = hit.as_deref().or_else(|| (key == "Enter"
                        && self.page_action(&id).is_some_and(|action| action.input.is_some())).then_some("view:edit"));
                    if let Some(action) = action {
                        self.handle_hit_action(action, &id, &mut intents);
                        self.needs_rerender = true;
                        return (true, intents);
                    }
                }
            }
        }
        if alt
            && !mod_primary
            && !ctrl
            && !shift
            && key == "Enter"
            && !repeat
            && self.composer.focused
            && !self.composer.is_composing
            && !self.dialogs.is_open()
            && self.rollback.is_none()
            && !self.approval_dialog_open
            && self.queue_composer_draft(session_uid, branch_id)
        {
            return (true, intents);
        }

        if self.dialogs.is_open() {
            let mut next_id = || self.state.next_op_id();
            let outcome = handle_dialog_key(
                &mut self.dialogs,
                mod_primary,
                alt,
                shift,
                &key,
                repeat,
                self.now_ms,
                session_uid,
                branch_id,
                &mut next_id,
            );
            self.apply_dialog_outcome(outcome, &mut intents);
            return (true, intents);
        }

        if self.command_palette_open {
            let rows = self.palette_list().rows;
            match key.as_str() {
                "Escape" => {
                    self.command_palette_open = false;
                    self.palette_query.clear();
                    return (true, intents);
                }
                "ArrowUp" => {
                    self.command_palette_selected = self.command_palette_selected.saturating_sub(1);
                    return (true, intents);
                }
                "ArrowDown" => {
                    if !rows.is_empty() {
                        self.command_palette_selected =
                            (self.command_palette_selected + 1).min(rows.len().saturating_sub(1));
                    }
                    return (true, intents);
                }
                "Backspace" => {
                    self.palette_query.pop();
                    self.command_palette_selected = 0;
                    return (true, intents);
                }
                "Enter" if !repeat => {
                    if let Some(row) = rows.get(self.command_palette_selected.min(rows.len().saturating_sub(1))) {
                        let act = row.action().to_owned();
                        let pay = row.payload();
                        self.command_palette_open = false;
                        self.palette_query.clear();
                        self.handle_hit_action(&act, &pay, &mut intents);
                    }
                    return (true, intents);
                }
                _ if !mod_primary && !ctrl && !alt && key.chars().count() == 1 => {
                    self.palette_query.push_str(&key);
                    self.command_palette_selected = 0;
                    return (true, intents);
                }
                _ => return (true, intents),
            }
        }
        if self.shortcuts_open {
            if key == "Escape" {
                self.shortcuts_open = false;
            }
            return (true, intents);
        }
        if key == "Escape"
            && let Some(surface @ (SurfaceId::PluginTabs | SurfaceId::GlobalRailMore)) = self.top_escape_surface()
        {
            surface.close(self);
            return (true, intents);
        }
        if self.processes.open && !mod_primary && !ctrl && !alt {
            let rows = self.processes.rows(&self.state);
            let selected = self.processes.selected.filter(|&idx| idx < rows.len());
            match key.as_str() {
                "ArrowDown" if !rows.is_empty() => {
                    self.processes.selected = Some(selected.map_or(0, |idx| (idx + 1) % rows.len()));
                }
                "ArrowUp" if !rows.is_empty() => {
                    let last = rows.len() - 1;
                    self.processes.selected = Some(selected.map_or(last, |idx| if idx == 0 { last } else { idx - 1 }));
                }
                "Enter" | "Backspace" => {
                    if !repeat
                        && let Some(idx) = selected
                        && let Some(job) = rows.get(idx)
                    {
                        let id = job.job_id.clone();
                        let action = if key == "Enter" { "proc:locate" } else { "proc:stop" };
                        self.handle_hit_action(action, &id, &mut intents);
                    }
                }
                "Escape" => self.processes.open = false,
                _ => return (false, intents),
            }
            return (true, intents);
        }

        // Inline pause cards (Plan card & `ask_user` question card) keyboard navigation.
        let overlay_open = self.has_composer_popover();

        // `Mod+Enter` implements a pending armed Plan card when the card is focused or the Deck
        // draft is empty.
        if mod_primary
            && !ctrl
            && !alt
            && !shift
            && key == "Enter"
            && !repeat
            && !overlay_open
            && self.state.plan_is_pending()
            && self.plan_armed_now()
        {
            let draft_empty = self
                .composer
                .draft_for(session_uid, branch_id)
                .text
                .trim()
                .is_empty();
            let on_plan = matches!(self.fold.pause_focus, Some(crate::stream::PauseFocus::Plan(_)));
            if on_plan || (self.composer.focused && draft_empty) {
                self.implement_pending_plan(&mut intents);
                return (true, intents);
            }
        }

        // `Tab` toggles focus between the Deck and a pending Plan or Ask card when no popover is open.
        if key == "Tab" && !mod_primary && !ctrl && !alt && !overlay_open {
            if self.fold.pause_focus.is_some() {
                self.fold.pause_focus = None;
                self.composer.focused = true;
                intents.push(ClientIntent::FocusComposer);
                return (true, intents);
            } else if self.composer.focused {
                if let Some(req) = self.state.active_question() {
                    self.fold.pause_focus = Some(crate::stream::PauseFocus::Ask(req.call_node_id));
                    self.composer.focused = false;
                    intents.push(ClientIntent::BlurComposer);
                    return (true, intents);
                }
                if self.state.plan_is_pending()
                    && let Some(plan) = self.state.plan.as_ref()
                {
                    self.fold.pause_focus = Some(crate::stream::PauseFocus::Plan(plan.updated_node_id));
                    self.composer.focused = false;
                    intents.push(ClientIntent::BlurComposer);
                    return (true, intents);
                }
            }
        }

        // Focused `ask_user` card shortcuts: Up/Down, 1-4, Space, Enter, Esc, or printable char.
        if let Some(crate::stream::PauseFocus::Ask(cid)) = self.fold.pause_focus
            && let Some(req) = self.state.pending_questions.get(&cid).cloned()
        {
            let total_rows = req.question.options.len() + usize::from(req.question.allow_custom);
            if total_rows > 0 && !mod_primary && !ctrl && !alt {
                match key.as_str() {
                    "ArrowUp" => {
                        let cur = self.fold.ask_cursor.get(&cid).copied().unwrap_or(0);
                        let next = cur.checked_sub(1).unwrap_or(total_rows.saturating_sub(1));
                        self.fold.ask_cursor.insert(cid, next);
                        return (true, intents);
                    }
                    "ArrowDown" => {
                        let cur = self.fold.ask_cursor.get(&cid).copied().unwrap_or(0);
                        let next = (cur + 1) % total_rows;
                        self.fold.ask_cursor.insert(cid, next);
                        return (true, intents);
                    }
                    "1" | "2" | "3" | "4" => {
                        let idx = key.parse::<usize>().unwrap_or(1).saturating_sub(1);
                        if let Some(opt) = req.question.options.get(idx) {
                            if req.question.multiple {
                                let set = self.fold.ask_selected.entry(cid).or_default();
                                if !set.insert(opt.id.clone()) {
                                    set.remove(&opt.id);
                                }
                            } else {
                                let ans = vf_harness_proto::plan::AskUserAnswer {
                                    selected: vec![opt.id.clone()],
                                    custom_text: None,
                                };
                                self.send_ask_user_answer(cid, &req.fingerprint, ans, false, &mut intents);
                            }
                            return (true, intents);
                        }
                    }
                    " " if req.question.multiple => {
                        let cur = self.fold.ask_cursor.get(&cid).copied().unwrap_or(0);
                        if let Some(opt) = req.question.options.get(cur) {
                            let set = self.fold.ask_selected.entry(cid).or_default();
                            if !set.insert(opt.id.clone()) {
                                set.remove(&opt.id);
                            }
                            return (true, intents);
                        }
                    }
                    "Enter" if !repeat => {
                        let cur = self.fold.ask_cursor.get(&cid).copied().unwrap_or(0);
                        if req.question.allow_custom && cur == req.question.options.len() {
                            self.ask_other_active = true;
                            self.fold.pause_focus = None;
                            self.composer.focused = true;
                            intents.push(ClientIntent::FocusComposer);
                        } else if req.question.multiple {
                            self.submit_multi_ask_user(cid, &req.fingerprint, &mut intents);
                        } else if let Some(opt) = req.question.options.get(cur) {
                            let ans = vf_harness_proto::plan::AskUserAnswer {
                                selected: vec![opt.id.clone()],
                                custom_text: None,
                            };
                            self.send_ask_user_answer(cid, &req.fingerprint, ans, false, &mut intents);
                        }
                        return (true, intents);
                    }
                    "Escape" => {
                        self.send_ask_user_answer(
                            cid,
                            &req.fingerprint,
                            vf_harness_proto::plan::AskUserAnswer::default(),
                            true,
                            &mut intents,
                        );
                        return (true, intents);
                    }
                    _ if key.chars().count() == 1 && key != " " => {
                        self.fold.pause_focus = None;
                        self.composer.focused = true;
                        intents.push(ClientIntent::FocusComposer);
                        return (false, intents);
                    }
                    _ => {}
                }
            }
        }

        if !self.composer.focused
            && let Some(cid) = self.focused_node_id
            && self.state.execs.contains_key(&cid)
        {
            if key == "Tab" && !mod_primary && !ctrl && !alt {
                let items = self.card_focus_items(cid);
                if !items.is_empty() {
                    let cur = self
                        .card_focus_item
                        .and_then(|it| items.iter().position(|x| *x == it));
                    let next_idx = match cur {
                        Some(p) if shift => {
                            p.checked_sub(1).unwrap_or(items.len().saturating_sub(1))
                        }
                        Some(p) => (p + 1) % items.len(),
                        None if shift => items.len().saturating_sub(1),
                        None => 0,
                    };
                    self.card_focus_item = items.get(next_idx).copied();
                    return (true, intents);
                }
            }

            let is_enter = key == "Enter" && !mod_primary && !ctrl && !alt && !shift;
            if is_enter {
                if repeat {
                    return (true, intents);
                }
                match self.card_focus_item {
                    Some(CardFocusItem::Deny) => {
                        if let Some(approval) = &self.focused_approval
                            && let Some(intent) =
                                self.approval_intent(approval, ApprovalDecision::Deny)
                        {
                            intents.push(intent);
                            return (true, intents);
                        }
                    }
                    Some(CardFocusItem::AllowOnce) => {
                        if self.card_focused_for_500ms(cid)
                            && let Some(approval) = &self.focused_approval
                            && self.approval_allow_visible_in_last_frame(approval)
                            && let Some(intent) =
                                self.approval_intent(approval, ApprovalDecision::Allow)
                        {
                            intents.push(intent);
                        }
                        return (true, intents);
                    }
                    Some(CardFocusItem::CopyFrozenArgs) => {
                        self.copy_frozen_args(cid, &mut intents);
                        return (true, intents);
                    }
                    Some(CardFocusItem::Raw) => {
                        self.toggle_raw_with_anchor(cid);
                        return (true, intents);
                    }
                    None => {}
                }
            }
        }

        let handled = match self.key_router.route(&chord, ctx, self.state.safe_mode) {
            KeyRouteResult::Reserved(ReservedAction::InterruptOrClose) => {
                if self.close_escape_layer_with_intents(&mut intents) || self.dismiss_btw(&mut intents) {
                } else if let Some(intent) = self.stop_active_run(session_uid, branch_id) {
                    self.escape_stopped_ms = Some(self.now_ms);
                    self.last_escape_ms = Some(self.now_ms);
                    intents.push(intent);
                } else if !repeat {
                    self.escape_twice(&mut intents);
                }
                true
            }
            KeyRouteResult::Reserved(ReservedAction::ToggleSafeMode) => true,
            KeyRouteResult::Reserved(ReservedAction::ToggleRawCard) => {
                if let Some(nid) = self.focused_node_id {
                    self.toggle_raw_with_anchor(nid);
                }
                true
            }
            KeyRouteResult::Reserved(ReservedAction::ApprovalAllowOnce) => {
                if repeat {
                    return (true, intents);
                }
                let Some(cid) = self.focused_node_id else {
                    return (true, intents);
                };
                let Some(ov) = self.state.execs.get(&cid) else {
                    return (true, intents);
                };
                let is_sandbox_fail = matches!(
                    ov.sandbox_details,
                    Some(SandboxUiDetails::SandboxFailure { .. })
                ) || ov.sandbox_failure.is_some();
                if is_sandbox_fail {
                    return (false, intents);
                }
                if !self.card_focused_for_500ms(cid) {
                    return (true, intents);
                }
                if let Some(approval) = &self.focused_approval
                    && self.approval_allow_visible_in_last_frame(approval)
                    && let Some(intent) = self.approval_intent(approval, ApprovalDecision::Allow)
                {
                    intents.push(intent);
                }
                true
            }
            KeyRouteResult::Host(HostAction::OpenSettings) => true,
            KeyRouteResult::Host(HostAction::FocusTree | HostAction::BranchMenu | HostAction::ToggleSidebarRight
                | HostAction::TogglePanelBottom | HostAction::JumpToLatest | HostAction::PrevUserTurn
                | HostAction::NextUserTurn) if self.global.route.is_some() => true,
            KeyRouteResult::Host(HostAction::FocusTree | HostAction::BranchMenu) => {
                self.open_tree(None, false, &mut intents);
                true
            }
            KeyRouteResult::Host(HostAction::ToggleSidebarLeft) => {
                self.toggle_sidebar_left();
                true
            }
            KeyRouteResult::Host(HostAction::ToggleSidebarRight) => {
                self.toggle_sidebar_right();
                true
            }
            KeyRouteResult::Host(HostAction::TogglePanelBottom) => {
                self.panels.panel_bottom = !self.panels.panel_bottom;
                true
            }
            KeyRouteResult::Host(HostAction::UndoHeadMove) => {
                if let Some(t) = self
                    .undo_toast
                    .take_if(|t| t.action == "diff:undo_revert")
                {
                    self.handle_hit_action(&t.action, &t.payload, &mut intents);
                }
                true
            }
            KeyRouteResult::Host(HostAction::JumpToLatest) => {
                self.transcript_scroll.follow_tail = true;
                true
            }
            KeyRouteResult::Host(HostAction::PrevUserTurn) => {
                let detail = self.turn_detail_target().is_some();
                self.step_user_turn(false);
                if detail { self.open_focused_turn_detail(&mut intents); }
                true
            }
            KeyRouteResult::Host(HostAction::NextUserTurn) => {
                let detail = self.turn_detail_target().is_some();
                self.step_user_turn(true);
                if detail { self.open_focused_turn_detail(&mut intents); }
                true
            }
            KeyRouteResult::Host(HostAction::CommandPalette) => {
                let open = !self.command_palette_open;
                self.close_transient_overlays();
                self.command_palette_open = open;
                self.command_palette_selected = 0;
                if open {
                    if !self.state.skills_loaded && !session_uid.is_empty() {
                        intents.push(ClientIntent::FetchWorkspaceSkills {
                            session_uid: session_uid.to_owned(),
                        });
                    }
                }
                true
            }
            KeyRouteResult::Host(HostAction::SessionSwitcher) => {
                self.close_transient_overlays();
                if self.current_panes().right_overlay() {
                    self.close_right_stage();
                }
                let global = self.global.route.is_some();
                let right_open = !global && self.right_stage.is_drawer();
                let plugin_panel = !global
                    && matches!(self.right_stage, crate::inspector::RightStageMode::PluginPanel { .. });
                let probe = crate::workbench::resolve_panes(
                    self.last_viewport.0.max(320.0),
                    true,
                    false,
                    right_open,
                    plugin_panel,
                    self.plugin_views.full_stage,
                    self.inspector_maximized,
                    self.inspector_w,
                );
                if probe.left_uses_overlay {
                    self.panels.drawer_left_open = true;
                } else {
                    self.rail_open_override = Some(true);
                    self.panels.sidebar_left = true;
                }
                true
            }
            KeyRouteResult::Host(HostAction::NewSession) => {
                let cwd = self.current_workspace().unwrap_or_default();
                intents.push(ClientIntent::NewSession { cwd });
                true
            }
            KeyRouteResult::Host(HostAction::NewTeam) => {
                self.open_team_launchpad(&mut intents);
                true
            }
            KeyRouteResult::Host(HostAction::KeyboardShortcuts) => {
                let open = !self.shortcuts_open;
                self.close_transient_overlays();
                self.shortcuts_open = open;
                true
            }
            KeyRouteResult::Plugin(command) => {
                if prefer_text
                    || repeat
                    || self.composer.is_composing
                    || (ctx.in_text_input && !(mod_primary || ctrl || alt))
                    || !self
                        .composer
                        .draft_for(session_uid, branch_id)
                        .text
                        .trim()
                        .is_empty()
                {
                    return (false, intents);
                }
                if let Some(intent) = self.expand_project_slash(&command, session_uid, branch_id) {
                    intents.push(intent);
                    true
                } else {
                    false
                }
            }
            KeyRouteResult::Unhandled => false,
        };
        (handled, intents)
    }

    pub(super) fn card_focused_for_500ms(&self, cid: i64) -> bool {
        match self.focused_card_at_ms {
            Some((id, at_ms)) if id == cid => self.now_ms.saturating_sub(at_ms) >= 500,
            _ => false,
        }
    }

    pub(super) fn approval_allow_visible_in_last_frame(&self, approval: &ApprovalId) -> bool {
        match &self.last_frame {
            Some(frame) => {
                let target = format!("{}:{}", approval.call_node_id, approval.fingerprint);
                frame.hit_regions.iter().any(|r| r.action == "approval:allow_once" && r.payload == target)
            }
            None => true,
        }
    }

    pub(super) fn card_focus_items(&self, cid: i64) -> Vec<CardFocusItem> {
        let mut out = vec![CardFocusItem::Raw];
        if let Some(ov) = self.state.execs.get(&cid) {
            let awaiting = self.state.visible_approval(cid).is_some();
            if self.state.raw_toggles.contains(&cid) && (awaiting || ov.had_approval) {
                out.push(CardFocusItem::CopyFrozenArgs);
            }
            if awaiting {
                out.push(CardFocusItem::AllowOnce);
                out.push(CardFocusItem::Deny);
            }
        }
        out
    }

    pub(super) fn toggle_raw_with_anchor(&mut self, nid: i64) {
        if !self.transcript_scroll.follow_tail {
            self.transcript_scroll.anchor_id = Some(format!("tg-{nid}"));
            self.transcript_scroll.anchor_offset_in_item = 0.0;
        }
        self.set_focused_node(Some(nid));
        if !self.state.raw_toggles.insert(nid) {
            self.state.raw_toggles.remove(&nid);
        }
    }

    pub(super) fn copy_frozen_args(&mut self, cid: i64, intents: &mut Vec<ClientIntent>) {
        if let Some(ov) = self.state.execs.get(&cid) {
            let text = ov
                .record
                .final_args
                .as_ref()
                .and_then(|v| serde_json::to_string_pretty(v).ok())
                .unwrap_or_else(|| "{}".to_owned());
            self.state.toast = Some(ToastMessage {
                text: "Copied frozen arguments".to_owned(),
                tone: ToastTone::Default,
            });
            intents.push(ClientIntent::CopyText { text });
        }
    }

    pub(super) fn apply_dialog_outcome(
        &mut self,
        outcome: crate::dialogs::DialogActionOutcome,
        intents: &mut Vec<ClientIntent>,
    ) {
        if let Some((op_id, pid, hash)) = outcome.trust_applying {
            self.state.pending_trust_op = Some((op_id, pid, hash));
        }
        if let Some(cancel_op) = outcome.cancelled_trust_op
            && let Some((pending_op, _, _)) = &self.state.pending_trust_op
            && pending_op == &cancel_op
        {
            self.state.pending_trust_op = None;
        }
        if let Some(ret) = outcome.restore_focus_node_id {
            self.set_focused_node(Some(ret));
        }
        // An answer to a denial that no longer waits is dropped.
        intents.extend(outcome.intents.into_iter().filter(|intent| match intent {
            ClientIntent::SandboxKeepDenied { call_node_id, op_id, .. } =>
                self.state.record_sandbox_op(op_id, *call_node_id, SandboxDecisionState::KeptDenied),
            ClientIntent::SandboxAllowOnce { call_node_id, op_id, .. } =>
                self.state.record_sandbox_op(op_id, *call_node_id, SandboxDecisionState::AllowedOnce),
            _ => true,
        }));
    }

    pub(super) fn step_user_turn(&mut self, forward: bool) {
        let detail = self.turn_detail_target().is_some();
        let user_ids: Vec<i64> = self
            .state
            .active_branch_path()
            .into_iter()
            .filter(|n| if detail { crate::bridge::turn_detail::is_turn_start(n) } else { n.kind == NodeKind::User })
            .map(|n| n.id)
            .collect();
        if user_ids.is_empty() {
            return;
        }
        let next_id = match self
            .focused_node_id
            .and_then(|cur| user_ids.iter().position(|&id| id == cur))
        {
            Some(pos) if forward => user_ids.get((pos + 1).min(user_ids.len() - 1)).copied(),
            Some(pos) => user_ids.get(pos.saturating_sub(1)).copied(),
            None if forward => user_ids.first().copied(),
            None => user_ids.last().copied(),
        };
        if let Some(id) = next_id {
            self.set_focused_node(Some(id));
        }
    }

    /// Keys of the open viewer. Returns `true` when the viewer took the key.
    pub(super) fn viewer_key(&mut self, key: &str) -> bool {
        if !self.viewer.is_open() {
            // Space on a hovered thumbnail opens it.
            if key == " "
                && !self.composer.focused
                && !self.has_modal_overlay()
                && let Some(id) = self.hovered_hit_id.clone()
            {
                for action in ["viewer:open_draft", "viewer:open"] {
                    if let Some(payload) = id.strip_prefix(&format!("{action}:")) {
                        self.open_viewer(action, payload);
                        return true;
                    }
                }
            }
            return false;
        }
        match key {
            "Escape" | " " => {
                self.viewer.close(self.now_ms);
                self.last_escape_ms = None;
            }
            "ArrowLeft" => self.viewer.step(-1),
            "ArrowRight" => self.viewer.step(1),
            _ => return false,
        }
        self.needs_rerender = true;
        true
    }

    #[cfg(test)]
    pub(super) fn close_escape_layer(&mut self) -> bool { self.close_escape_layer_with_intents(&mut Vec::new()) }

    pub(super) fn close_escape_layer_with_intents(&mut self, intents: &mut Vec<ClientIntent>) -> bool {
        if let Some(surface) = self.top_escape_surface() {
            surface.close(self);
        } else if self.plugin_page_accepts_keys()
            && (self.page_interaction.escape() || self.escape_query_layer(intents))
        {
            self.needs_rerender = true;
        } else if self.tree_nav.open.is_some() {
            self.close_tree();
        } else if self.selection.has_selection() || self.detail_selection.has_selection() {
            self.clear_text_selection();
        } else if self.panels.drawer_left_open {
            self.panels.drawer_left_open = false;
        } else if self.close_turn_detail() {
        } else if self.current_panes().right_overlay() {
            self.close_right_stage();
        } else if matches!(self.right_stage, crate::inspector::RightStageMode::PluginPanel { .. }) {
            if self.plugin_views.full_stage {
                self.plugin_views.full_stage = false;
            } else {
                self.close_right_stage();
            }
            self.motion_cause = vf_gpui::motion::MotionCause::Epistemic;
        } else {
            return false;
        }
        self.last_escape_ms = None;
        true
    }

    /// Closes the highest-priority open overlay, drawer, or global page for desktop `Cmd+W`.
    /// Returns `None` when the workbench has no open layer so the shell can close its window.
    pub fn close_top_desktop_layer(&mut self) -> Option<Vec<ClientIntent>> {
        if self.dialogs.is_open() {
            return Some(Vec::new());
        }
        if let Some(surface) = SurfaceId::ALL
            .iter()
            .copied()
            .filter(|&s| s != SurfaceId::SecurityDialog && s.is_open(self))
            .max_by_key(|s| s.spec().esc_priority.unwrap_or(u8::MAX))
        {
            surface.close(self);
            if surface == SurfaceId::CommandPalette {
                self.palette_query.clear();
            }
            self.last_escape_ms = None;
            self.needs_rerender = true;
            return Some(Vec::new());
        }
        let mut intents = Vec::new();
        if self.plugin_page_accepts_keys() && (self.page_interaction.escape() || self.escape_query_layer(&mut intents)) {
            self.last_escape_ms = None;
            self.needs_rerender = true;
            return Some(intents);
        }
        if self.panels.drawer_left_open {
            self.panels.drawer_left_open = false;
            self.last_escape_ms = None;
            self.needs_rerender = true;
            return Some(Vec::new());
        }
        if self.close_turn_detail() {
            self.last_escape_ms = None;
            self.needs_rerender = true;
            return Some(Vec::new());
        }
        if !matches!(self.right_stage, crate::inspector::RightStageMode::Closed) {
            if matches!(
                self.right_stage,
                crate::inspector::RightStageMode::PluginPanel { .. }
            ) && self.plugin_views.full_stage
            {
                self.plugin_views.full_stage = false;
            } else {
                self.close_right_stage();
            }
            self.last_escape_ms = None;
            self.needs_rerender = true;
            return Some(Vec::new());
        }
        if self.global.route.is_some() {
            let mut intents = Vec::new();
            self.return_from_global(&mut intents);
            self.last_escape_ms = None;
            self.needs_rerender = true;
            return Some(intents);
        }
        None
    }

    /// Records an `Escape` that nothing else used. The second one within `ESCAPE_TWICE_MS`, with
    /// no run, an empty draft and no run stopped by `Escape` in the last `ESCAPE_AFTER_STOP_MS`,
    /// opens the tree at the last prompt. Returns whether it did.
    pub(super) fn escape_twice(&mut self, intents: &mut Vec<ClientIntent>) -> bool {
        if !self.tree_allowed() {
            return false;
        }
        let now = self.now_ms;
        let twice = self
            .last_escape_ms
            .is_some_and(|t| now.saturating_sub(t) <= ESCAPE_TWICE_MS);
        let after_stop = self
            .escape_stopped_ms
            .is_some_and(|t| now.saturating_sub(t) < ESCAPE_AFTER_STOP_MS);
        self.last_escape_ms = Some(now);
        let sid = self.state.session.as_ref().map_or("", |s| s.uid.as_str());
        let bid = self.state.active_branch_id().unwrap_or("main");
        let draft = self.composer.draft_for(sid, bid);
        let empty = draft.text.trim().is_empty() && draft.attachments.is_empty();
        if !twice || after_stop || !empty || self.run_busy() {
            return false;
        }
        let Some(nid) = self.last_user_turn() else {
            return false;
        };
        self.last_escape_ms = None;
        self.open_tree(Some(nid), false, intents);
        true
    }

    /// Keys for the rollback dialog, apply/archive dialogs, Changes drawer, and `z` rewind/rollback.
    /// Returns `None` when the key is not theirs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn route_dialog_and_changes_key(
        &mut self,
        mod_primary: bool,
        ctrl: bool,
        alt: bool,
        shift: bool,
        key: &str,
        repeat: bool,
    ) -> Option<Vec<ClientIntent>> {
        let mut intents = Vec::new();
        let plain = !mod_primary && !ctrl && !alt && !shift;
        let lower = key.to_ascii_lowercase();
        let is_esc = key == "Escape" || key == "Esc";
        if let Some(d) = self.rollback.as_mut() {
            let vw = self.last_viewport.0;
            match d.handle_key(key, mod_primary, shift, repeat, self.now_ms, vw) {
                RollbackKeyOutcome::Nothing => {}
                RollbackKeyOutcome::Cancel => self.close_rollback(),
                RollbackKeyOutcome::Apply => self.apply_rollback(&mut intents),
                RollbackKeyOutcome::CheckAgain => {
                    self.handle_overlay_and_rollback_hit("rollback:check_again", "", &mut intents);
                }
            }
            return Some(intents);
        }
        if self.dialogs.is_open() {
            return None;
        }
        if let Some(dlg) = self.irreversible_revert_dialog.as_mut() {
            if is_esc || (plain && key == "Enter" && !repeat) {
                self.irreversible_revert_dialog = None;
                return Some(intents);
            }
            if mod_primary && key == "Enter" && !repeat {
                if self.now_ms.saturating_sub(dlg.opened_at_ms) >= 500 {
                    self.handle_hit_action("diff:revert_confirm_apply", "", &mut intents);
                } else {
                    dlg.hint_until_ms = Some(self.now_ms.saturating_add(2_000));
                }
                return Some(intents);
            }
            return Some(intents);
        }
        if let Some(dlg) = self.apply_dialog.as_ref() {
            if is_esc {
                self.apply_dialog = None;
                return Some(intents);
            }
            if mod_primary
                && key == "Enter"
                && !repeat
                && self.now_ms.saturating_sub(dlg.opened_at_ms) >= 500
                && dlg.result.conflicts.is_empty()
                && dlg.result.message.is_empty()
            {
                self.handle_hit_action("worktree:apply_confirm", "", &mut intents);
                return Some(intents);
            }
            return Some(intents);
        }
        if self.retire_member.is_some() || self.archive_team.is_some() {
            if is_esc || (plain && key == "Enter" && !repeat) {
                self.retire_member = None;
                self.archive_team = None;
            } else if mod_primary && key == "Enter" && !repeat {
                self.confirm_retire_member(true, &mut intents);
            }
            return Some(intents);
        }
        if self.archive_worktree_dialog.is_some() {
            if is_esc || (key == "Enter" && !repeat) {
                self.archive_worktree_dialog = None;
            }
            return Some(intents);
        }
        if self.processes.open {
            return None;
        }
        // A palette, menu or dialog above the drawer owns the keys.
        if self.global.route.is_none() && self.team.is_none() && !self.composer.focused
            && !self.has_drawer_blocking_overlay()
            && matches!(self.right_stage, crate::inspector::RightStageMode::Changes)
            && (plain || key == "@")
            && !repeat
        {
            if plain {
                let focus = self.review_ui.focus.clone();
                match (lower.as_str(), focus) {
                    ("r", _) => {
                        self.start_review(None, &mut intents);
                        return Some(intents);
                    }
                    ("n" | "p", _) => {
                        if self.step_review_focus(lower == "n") {
                            return Some(intents);
                        }
                    }
                    ("enter", Some(id)) => {
                        self.steer_finding(&id, &mut intents);
                        return Some(intents);
                    }
                    ("backspace", Some(id)) => {
                        self.dismiss_finding(&id, &mut intents);
                        return Some(intents);
                    }
                    _ => {}
                }
            }
            let (_, files) = crate::bridge::build_changes(&self.state);
            if !files.is_empty() {
                let default_open = files.len() <= 3;
                let mut rows: Vec<(String, Option<usize>, Option<usize>)> = Vec::new();
                for f in &files {
                    rows.push((f.path.clone(), None, None));
                    let reviewed = self.file_has_review(&f.path);
                    let expanded = if default_open || reviewed {
                        !self.collapsed_diffs.contains(&f.path)
                    } else {
                        self.expanded_diffs.contains(&f.path)
                    };
                    if expanded {
                        let limit = if reviewed || self.full_diffs.contains(&f.path) {
                            usize::MAX
                        } else {
                            12
                        };
                        for (idx, l) in f.preview_lines.iter().take(limit).enumerate() {
                            if !l.is_hunk_sep {
                                rows.push((f.path.clone(), Some(idx), l.line_no));
                            }
                        }
                    }
                }
                let cur_pos = self.focused_diff_line.as_ref().and_then(|(fp, fidx)| {
                    rows.iter().position(|(p, idx, _)| {
                        p == fp && (*idx == Some(*fidx) || (*fidx == usize::MAX && idx.is_none()))
                    })
                });
                match lower.as_str() {
                    "j" | "arrowdown" => {
                        self.review_ui.focus = None;
                        let next = cur_pos.map_or(0, |p| (p + 1).min(rows.len() - 1));
                        let (p, idx, _) = &rows[next];
                        self.focused_diff_line = Some((p.clone(), idx.unwrap_or(usize::MAX)));
                        return Some(intents);
                    }
                    "k" | "arrowup" => {
                        self.review_ui.focus = None;
                        let prev = cur_pos.map_or(0, |p| p.saturating_sub(1));
                        let (p, idx, _) = &rows[prev];
                        self.focused_diff_line = Some((p.clone(), idx.unwrap_or(usize::MAX)));
                        return Some(intents);
                    }
                    "enter" => {
                        if let Some(pos) = cur_pos {
                            let path = rows[pos].0.clone();
                            self.handle_hit_action("diff:toggle_file", &path, &mut intents);
                            return Some(intents);
                        }
                    }
                    "@" => {
                        if let Some(pos) = cur_pos {
                            let (p, _, line_no) = rows[pos].clone();
                            self.insert_mention(&p, line_no, shift, &mut intents);
                            return Some(intents);
                        }
                    }
                    "z" => {
                        if let Some(pos) = cur_pos {
                            let (path, idx, _) = rows[pos].clone();
                            if let Some(line_idx) = idx {
                                let hunk_idx = files
                                    .iter()
                                    .find(|f| f.path == path)
                                    .map(|f| {
                                        f.preview_lines
                                            .iter()
                                            .take(line_idx)
                                            .filter(|l| l.is_hunk_sep)
                                            .count()
                                    })
                                    .unwrap_or(0);
                                let payload = format!("{path}:{hunk_idx}");
                                self.handle_hit_action("diff:revert_hunk", &payload, &mut intents);
                            } else {
                                self.handle_hit_action("diff:revert_file", &path, &mut intents);
                            }
                            return Some(intents);
                        }
                    }
                    "c" => {
                        if let Some(pos) = cur_pos {
                            let (p, idx, _) = &rows[pos];
                            let text = if let Some(line_idx) = idx {
                                files
                                    .iter()
                                    .find(|f| &f.path == p)
                                    .and_then(|f| f.preview_lines.get(*line_idx))
                                    .map_or_else(|| p.clone(), |l| l.text.clone())
                            } else {
                                p.clone()
                            };
                            intents.push(ClientIntent::CopyText { text });
                            return Some(intents);
                        }
                    }
                    _ => {}
                }
            }
        }
        if is_esc {
            return None;
        }
        if self.composer.focused {
            return None;
        }
        if plain && lower == "z" && !repeat {
            let target = self
                .focused_node_id
                .filter(|id| self.state.nodes.contains_key(id));
            // `z` on a focused turn rewinds to before it. On a step it rolls back the files.
            if let Some(nid) = target
                && self.state.nodes.get(&nid).is_some_and(|n| n.kind == NodeKind::User)
            {
                self.rewind_turn(nid, &mut intents);
                return Some(intents);
            }
            if let Some(nid) = target
                && self.state.range_has_fs_write(nid)
            {
                self.open_rollback_for_node(nid, &mut intents);
                return Some(intents);
            }
            return None;
        }
        None
    }
}
