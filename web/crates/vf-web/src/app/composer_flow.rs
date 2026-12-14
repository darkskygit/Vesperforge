use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum PendingForkEditKind {
    ForkParent {
        source_session: String,
        source_branch: String,
        parent_node_id: i64,
    },
    NewSession {
        source_session: String,
        source_branch: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PendingForkEdit {
    pub(super) kind: PendingForkEditKind,
    pub(super) text: String,
    pub(super) attachments: Vec<DraftAttachment>,
}


impl VfWebApp {
    pub(super) fn begin_fork_edit_for_node(&mut self, node_id: i64, intents: &mut Vec<ClientIntent>) -> bool {
        if self.address_loading
            || self.is_offline()
            || self.dialogs.is_open()
            || self.rollback.is_some()
            || self.approval_dialog_open
            || self.pending_fork_edit.is_some()
            || !self.state.can_fork_edit()
        {
            return false;
        }
        let Some(session_uid) = self.state.session.as_ref().map(|s| s.uid.clone()) else {
            return false;
        };
        let Some(branch_id) = self.state.active_branch_id().map(ToOwned::to_owned) else {
            return false;
        };
        if composer_route(&self.state, &branch_id) != ComposerRoute::Prompt {
            return false;
        }
        let Some(node) = self
            .state
            .active_branch_path()
            .into_iter()
            .find(|n| n.id == node_id && n.kind == NodeKind::User)
        else {
            return false;
        };
        self.composer.begin_fork_edit(
            &session_uid,
            &branch_id,
            ForkEditTarget {
                node_id: node.id,
                parent_node_id: node.parent_id,
                original_body: node.body.clone(),
            },
        );
        self.composer.focused = true;
        intents.push(ClientIntent::FocusComposer);
        true
    }

    pub(super) fn settle_pending_fork_edit(
        &mut self,
        loaded_session: Option<&str>,
        loaded_branch: Option<&str>,
    ) {
        let Some(pending) = self.pending_fork_edit.take() else {
            return;
        };
        let (Some(sid), Some(bid)) = (loaded_session, loaded_branch) else {
            return;
        };
        match pending.kind {
            PendingForkEditKind::ForkParent {
                source_session,
                source_branch,
                parent_node_id,
            } => {
                let current_head = self.state.branches.get(bid).and_then(|b| b.head_node_id);
                if sid == source_session
                    && bid != source_branch
                    && current_head == Some(parent_node_id)
                    && self.state.can_fork_edit()
                {
                    self.composer
                        .clear_branch_draft(&source_session, &source_branch);
                    self.composer
                        .seed_branch_draft(sid, bid, pending.text, pending.attachments);
                    if let Some(intent) = self.submit_composer(sid, bid) {
                        self.frame_intents.push(intent);
                    }
                }
            }
            PendingForkEditKind::NewSession {
                source_session,
                source_branch,
            } => {
                if sid != source_session && self.state.nodes.is_empty() {
                    self.composer
                        .clear_branch_draft(&source_session, &source_branch);
                    self.composer
                        .seed_branch_draft(sid, bid, pending.text, pending.attachments);
                    self.composer.focused = true;
                    self.frame_intents.push(ClientIntent::FocusComposer);
                }
            }
        }
    }


    pub(super) fn set_permission_mode_optimistic(
        &mut self,
        mode: crate::state::PermissionMode,
        intents: &mut Vec<ClientIntent>,
    ) {
        if let (Some(session), Some(perms)) =
            (self.state.session.as_ref(), self.state.permissions.as_mut())
            && perms.mode != mode
        {
            if mode == crate::state::PermissionMode::Plan
                && perms.mode != crate::state::PermissionMode::Plan
            {
                perms.pre_plan_mode = Some(perms.mode);
            }
            perms.mode = mode;
            intents.push(ClientIntent::SetPermissionMode {
                session_uid: session.uid.clone(),
                mode,
            });
        }
    }

    pub(super) fn implement_pending_plan(&mut self, intents: &mut Vec<ClientIntent>) -> bool {
        if !self.state.plan_is_pending() || !self.plan_armed_now() {
            return false;
        }
        let (Some(session_uid), Some(branch_id)) = (
            self.state.session.as_ref().map(|s| s.uid.clone()),
            self.state.active_branch_id().map(ToOwned::to_owned),
        ) else {
            return false;
        };
        if let Some(perms) = self.state.permissions.as_ref()
            && perms.mode == crate::state::PermissionMode::Plan
        {
            let target = perms
                .pre_plan_mode
                .filter(|m| *m != crate::state::PermissionMode::Plan)
                .unwrap_or(crate::state::PermissionMode::Ask);
            self.set_permission_mode_optimistic(target, intents);
        }
        self.plan_revising = false;
        self.fold.pause_focus = None;
        let head_node_id = self
            .state
            .branches
            .get(&branch_id)
            .and_then(|b| b.head_node_id);
        let turn_key = self.state.next_turn_key();
        let op_id = self.state.next_op_id();
        intents.push(ClientIntent::Submit {
            session_uid,
            branch_id,
            submit: SubmitKind::PlanImplement,
            turn_key,
            head_node_id,
            text: "Implement the plan.".to_owned(),
            attachment_blobs: Vec::new(),
            op_id,
        });
        true
    }

    pub(super) fn send_ask_user_answer(
        &mut self,
        call_node_id: i64,
        fingerprint: &str,
        answer: vf_harness_proto::plan::AskUserAnswer,
        skipped: bool,
        intents: &mut Vec<ClientIntent>,
    ) -> bool {
        if !self.ask_armed_now() {
            return false;
        }
        let (Some(session_uid), Some(branch_id)) = (
            self.state.session.as_ref().map(|s| s.uid.clone()),
            self.state.active_branch_id().map(ToOwned::to_owned),
        ) else {
            return false;
        };
        let op_id = self.state.next_op_id();
        self.state.pending_questions.remove(&call_node_id);
        self.fold.ask_selected.remove(&call_node_id);
        self.fold.ask_cursor.remove(&call_node_id);
        self.ask_other_active = false;
        if self.fold.pause_focus == Some(crate::stream::PauseFocus::Ask(call_node_id)) {
            self.fold.pause_focus = None;
        }
        intents.push(ClientIntent::AnswerUser {
            session_uid,
            branch_id,
            op_id,
            call_node_id,
            fingerprint: fingerprint.to_owned(),
            answer,
            skipped,
        });
        true
    }

    pub(super) fn submit_multi_ask_user(
        &mut self,
        call_node_id: i64,
        fingerprint: &str,
        intents: &mut Vec<ClientIntent>,
    ) -> bool {
        let sid = self.state.session.as_ref().map(|s| s.uid.clone());
        let bid = self.state.active_branch_id().map(ToOwned::to_owned);
        let custom_text = match (&sid, &bid) {
            (Some(s), Some(b)) => {
                let txt = self.composer.draft_for(s, b).text.trim().to_owned();
                (!txt.is_empty()).then_some(txt)
            }
            _ => None,
        };
        let selected: Vec<String> = self
            .fold
            .ask_selected
            .get(&call_node_id)
            .map(|set| set.iter().cloned().collect())
            .unwrap_or_default();
        if selected.is_empty() && custom_text.is_none() {
            return false;
        }
        if custom_text.is_some()
            && let (Some(s), Some(b)) = (sid, bid)
        {
            self.composer.clear_draft(&s, &b);
        }
        let ans = vf_harness_proto::plan::AskUserAnswer {
            selected,
            custom_text,
        };
        self.send_ask_user_answer(call_node_id, fingerprint, ans, false, intents)
    }

    pub(super) fn submit_or_expand_slash(
        &mut self,
        session_uid: &str,
        branch_id: &str,
    ) -> Option<ClientIntent> {
        let draft = self.composer.draft_for(session_uid, branch_id);
        if !draft.expanded_slash
            && let Some((name, rest)) = split_slash(&draft.text)
        {
            if name.eq_ignore_ascii_case("/plan") {
                let mut intents = Vec::new();
                let prompt = rest.trim().to_owned();
                if prompt.is_empty() {
                    self.execute_slash_command("/plan", session_uid, branch_id, &mut intents);
                    self.frame_intents.extend(intents);
                    return None;
                }
                self.set_permission_mode_optimistic(
                    crate::state::PermissionMode::Plan,
                    &mut intents,
                );
                self.frame_intents.extend(intents);
                self.composer.set_draft_text(session_uid, branch_id, prompt);
                return self.submit_composer(session_uid, branch_id);
            }
            if let Some(command) = self
                .composer
                .project_commands
                .iter()
                .find(|cmd| cmd.label.eq_ignore_ascii_case(name))
            {
                let action = command.action.clone();
                return self.expand_project_slash(&action, session_uid, branch_id);
            }
        }
        self.submit_composer(session_uid, branch_id)
    }

    pub(super) fn expand_project_slash(
        &mut self,
        action: &str,
        session_uid: &str,
        branch_id: &str,
    ) -> Option<ClientIntent> {
        if session_uid.is_empty()
            || self.state.safe_mode
            || self.dialogs.is_open()
            || self.rollback.is_some()
            || self.approval_dialog_open
            || self.composer.is_composing
        {
            return None;
        }
        let command = self
            .composer
            .project_commands
            .iter()
            .find(|cmd| cmd.action == action)?;
        let draft = self.composer.draft_for(session_uid, branch_id);
        if draft.expanded_slash {
            return None;
        }
        let args = split_slash(&draft.text)
            .filter(|(name, _)| command.label.eq_ignore_ascii_case(name))
            .map_or("", |(_, args)| args);
        let text = if let Some(template) = &command.template {
            let doc = json!({"args": args});
            let ctx = EvalContext {
                doc: &doc,
                local: &Value::Null,
                item: None,
            };
            match eval_template(template, &ctx, &EvalBudget::default()) {
                Ok(text) if !text.trim().is_empty() => text,
                Ok(_) | Err(_) => {
                    self.state.toast = Some(ToastMessage {
                        text: "This command could not fill the draft.".to_owned(),
                        tone: Tone::Danger,
                    });
                    return None;
                }
            }
        } else if args.is_empty() {
            command.label.clone()
        } else {
            draft.text
        };
        self.composer.stage_slash_text(session_uid, branch_id, text);
        self.composer.focused = true;
        Some(ClientIntent::FocusComposer)
    }

    pub(super) fn is_offline(&self) -> bool {
        matches!(
            self.state.connection,
            crate::state::ConnectionStatus::Reconnecting { .. }
                | crate::state::ConnectionStatus::LoadError { .. }
        )
    }

    pub(super) fn clear_stale_sent_steers(&mut self) {
        let Some(sid) = self.state.session.as_ref().map(|s| s.uid.clone()) else {
            return;
        };
        let Some(bid) = self.state.active_branch_id().map(ToOwned::to_owned) else {
            return;
        };
        let active = self
            .state
            .active_runs
            .get(&bid)
            .is_some_and(|r| matches!(r.phase, RunPhase::Running | RunPhase::Parked));
        if !active {
            self.composer.clear_sent_steers(&sid, &bid);
        }
    }

    pub(super) fn build_submit_intent(
        session_uid: &str,
        branch_id: &str,
        target: SendTarget,
        text: String,
        attachments: &[DraftAttachment],
    ) -> ClientIntent {
        let blobs: Vec<AttachmentBlobRef> = attachments
            .iter()
            .filter_map(|a| match &a.state {
                AttachmentUploadState::Ready { recipe_hash } => Some(AttachmentBlobRef {
                    hash: recipe_hash.clone(),
                    mime: a.mime.clone(),
                }),
                _ => None,
            })
            .collect();
        ClientIntent::Submit {
            session_uid: session_uid.to_owned(),
            branch_id: branch_id.to_owned(),
            submit: target.kind,
            turn_key: target.turn_key,
            head_node_id: target.head_node_id,
            text,
            attachment_blobs: blobs,
            op_id: target.op_id,
        }
    }

    pub(super) fn active_draft_attachments(&self) -> Vec<DraftAttachment> {
        let (Some(session), Some(branch)) = (self.state.session.as_ref(), self.state.active_branch_id()) else {
            return Vec::new();
        };
        self.composer.draft_for(&session.uid, branch).attachments
    }

    /// The send key shows a spinner while an attachment uploads.
    pub(super) fn send_waits_for_upload(&self) -> bool {
        self.active_draft_attachments()
            .iter()
            .any(|a| matches!(a.state, AttachmentUploadState::Uploading { .. }))
    }

    pub(crate) fn active_team_draft_key(&self) -> Option<String> {
        if self.state.is_read_only_member() {
            return None;
        }
        self.team
            .as_ref()
            .map(|t| format!("team:{}", t.snapshot.team))
    }

    pub(super) fn submit_team_post(&mut self) -> Option<ClientIntent> {
        let tkey = self.active_team_draft_key()?;
        if self.composer.is_composing || self.is_offline() {
            return None;
        }
        let draft = self.composer.draft_for(&tkey, "main");
        let body = draft.text.trim().to_owned();
        if body.is_empty() {
            return None;
        }
        let (team_id, targets, reply_to) = {
            let team = self.team.as_mut()?;
            let r = team.reply_to.take().map(|(id, _)| id);
            let t = if team.selected_targets.is_empty() {
                vec!["lead".to_owned()]
            } else {
                team.selected_targets.clone()
            };
            (team.snapshot.team, t, r)
        };
        self.composer.clear_branch_draft(&tkey, "main");
        let op_id = self.state.next_op_id();
        Some(ClientIntent::TeamPost {
            op_id,
            team_id,
            targets,
            body,
            reply_to,
            needs_reply: false,
        })
    }

    pub(super) fn queue_composer_draft(&mut self, session_uid: &str, branch_id: &str) -> bool {
        if self.active_team_draft_key().is_some() {
            return false;
        }
        if self.composer.is_composing || self.is_offline() {
            return false;
        }
        let draft = self.composer.draft_for(session_uid, branch_id);
        if draft.editing_queue_id.is_none() && !can_queue(&self.state, branch_id) {
            return false;
        }
        // A queued item keeps the send rules: no image the selected model cannot read.
        if crate::bridge::draft_blocked_by_modality(&self.state, &draft.attachments) {
            return false;
        }
        self.composer
            .enqueue_draft(session_uid, branch_id)
            .is_some()
    }

    pub(super) fn dispatch_next_queued(&mut self, session_uid: &str, branch_id: &str) -> Option<ClientIntent> {
        if self.is_offline()
            || self.composer.has_pending_send_for(session_uid, branch_id)
            || composer_route(&self.state, branch_id) != ComposerRoute::Prompt
        {
            return None;
        }
        // An image the selected model cannot read holds the queue until the model or the item changes.
        let front = self.composer.front_queued(session_uid, branch_id)?;
        if crate::bridge::draft_blocked_by_modality(&self.state, &front.attachments) {
            self.composer.set_queue_paused(session_uid, branch_id, true);
            return None;
        }
        let item = self.composer.take_front_queued(session_uid, branch_id)?;
        let target = SendTarget {
            kind: SubmitKind::Prompt,
            turn_key: self.state.next_turn_key(),
            head_node_id: self
                .state
                .branches
                .get(branch_id)
                .and_then(|b| b.head_node_id),
            op_id: self.state.next_op_id(),
        };
        let intent = Self::build_submit_intent(
            session_uid,
            branch_id,
            target.clone(),
            item.text.clone(),
            &item.attachments,
        );
        self.composer
            .begin_pending_queued_send(session_uid, branch_id, target, item);
        Some(intent)
    }

    pub(super) fn steer_queued_now(
        &mut self,
        session_uid: &str,
        branch_id: &str,
        id: &str,
    ) -> Option<ClientIntent> {
        if self.is_offline() || !can_queue(&self.state, branch_id) {
            return None;
        }
        if self.queued_blocked_by_modality(session_uid, branch_id, id) {
            return None;
        }
        let turn_key = self.state.run_turn_key(branch_id)?.to_owned();
        let item = self
            .composer
            .take_queued_by_id(session_uid, branch_id, id)?;
        let target = SendTarget {
            kind: SubmitKind::Steer,
            turn_key,
            head_node_id: None,
            op_id: self.state.next_op_id(),
        };
        self.composer.record_sent_steer(
            session_uid,
            branch_id,
            target.op_id.clone(),
            item.text.clone(),
        );
        let intent = Self::build_submit_intent(
            session_uid,
            branch_id,
            target.clone(),
            item.text.clone(),
            &item.attachments,
        );
        self.composer
            .begin_pending_queued_send(session_uid, branch_id, target, item);
        Some(intent)
    }

    pub(super) fn send_queued_now(
        &mut self,
        session_uid: &str,
        branch_id: &str,
        id: &str,
    ) -> Option<ClientIntent> {
        if self.is_offline()
            || self.composer.has_pending_send_for(session_uid, branch_id)
            || composer_route(&self.state, branch_id) != ComposerRoute::Prompt
            || self.queued_blocked_by_modality(session_uid, branch_id, id)
        {
            return None;
        }
        let item = self
            .composer
            .take_queued_by_id(session_uid, branch_id, id)?;
        self.composer
            .set_queue_paused(session_uid, branch_id, false);
        let target = SendTarget {
            kind: SubmitKind::Prompt,
            turn_key: self.state.next_turn_key(),
            head_node_id: self
                .state
                .branches
                .get(branch_id)
                .and_then(|b| b.head_node_id),
            op_id: self.state.next_op_id(),
        };
        let intent = Self::build_submit_intent(
            session_uid,
            branch_id,
            target.clone(),
            item.text.clone(),
            &item.attachments,
        );
        self.composer
            .begin_pending_queued_send(session_uid, branch_id, target, item);
        Some(intent)
    }

    pub(super) fn queued_blocked_by_modality(&self, session_uid: &str, branch_id: &str, id: &str) -> bool {
        self.composer
            .queued_by_id(session_uid, branch_id, id)
            .is_some_and(|q| crate::bridge::draft_blocked_by_modality(&self.state, &q.attachments))
    }

    pub(super) fn submit_composer(&mut self, session_uid: &str, branch_id: &str) -> Option<ClientIntent> {
        let offline = self.is_offline();
        if self.composer.is_composing || !self.composer.can_send(session_uid, branch_id, offline) {
            return None;
        }
        let draft = self.composer.draft_for(session_uid, branch_id);
        // While an `ask_user` question is pending, submitting text from the Deck answers it
        // directly instead of creating a steer turn.
        if let Some(req) = self.state.active_question().cloned() {
            let txt = draft.text.trim().to_owned();
            let selected: Vec<String> = if req.question.multiple {
                self.fold
                    .ask_selected
                    .get(&req.call_node_id)
                    .map(|set| set.iter().cloned().collect())
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            if (!txt.is_empty() && req.question.allow_custom) || !selected.is_empty() {
                self.composer.clear_draft(session_uid, branch_id);
                let mut intents = Vec::new();
                let ans = vf_harness_proto::plan::AskUserAnswer {
                    selected,
                    custom_text: (!txt.is_empty()).then_some(txt),
                };
                if self.send_ask_user_answer(req.call_node_id, &req.fingerprint, ans, false, &mut intents) {
                    return intents.into_iter().next();
                }
            }
            return None;
        }
        self.plan_revising = false;
        // An image the selected model cannot read never leaves, whether by key or by button.
        if crate::bridge::draft_blocked_by_modality(&self.state, &draft.attachments) {
            return None;
        }
        if let Some(edit) = draft.editing_fork.clone()
            && composer_route(&self.state, branch_id) == ComposerRoute::Prompt
        {
            if self.pending_fork_edit.is_some() || !self.state.can_fork_edit() {
                return None;
            }
            if let Some(parent_node_id) = edit.parent_node_id {
                let intent = self.state.fork_at_node(parent_node_id)?;
                self.pending_fork_edit = Some(PendingForkEdit {
                    kind: PendingForkEditKind::ForkParent {
                        source_session: session_uid.to_owned(),
                        source_branch: branch_id.to_owned(),
                        parent_node_id,
                    },
                    text: draft.text,
                    attachments: draft.attachments,
                });
                return Some(intent);
            }
            let cwd = self
                .state
                .session
                .as_ref()
                .map(|s| s.workspace_root.clone())
                .unwrap_or_default();
            self.pending_fork_edit = Some(PendingForkEdit {
                kind: PendingForkEditKind::NewSession {
                    source_session: session_uid.to_owned(),
                    source_branch: branch_id.to_owned(),
                },
                text: draft.text,
                attachments: draft.attachments,
            });
            return Some(ClientIntent::NewSession { cwd });
        }
        if self.launchpad_worktree
            && self.state.branches.get(branch_id).and_then(|b| b.head_node_id).is_none()
            && composer_route(&self.state, branch_id) == ComposerRoute::Prompt
        {
            let cwd = self
                .state
                .session
                .as_ref()
                .map(|s| s.workspace_root.clone())
                .unwrap_or_default();
            self.pending_fork_edit = Some(PendingForkEdit {
                kind: PendingForkEditKind::NewSession {
                    source_session: session_uid.to_owned(),
                    source_branch: branch_id.to_owned(),
                },
                text: draft.text,
                attachments: draft.attachments,
            });
            self.launchpad_worktree = false;
            return Some(ClientIntent::NewWorktreeSession { cwd });
        }
        let target = if let Some(retry) = draft.retry.clone() {
            retry
        } else {
            match composer_route(&self.state, branch_id) {
                ComposerRoute::Prompt => SendTarget {
                    kind: SubmitKind::Prompt,
                    turn_key: self.state.next_turn_key(),
                    head_node_id: self
                        .state
                        .branches
                        .get(branch_id)
                        .and_then(|b| b.head_node_id),
                    op_id: self.state.next_op_id(),
                },
                ComposerRoute::Steer { turn_key } => SendTarget {
                    kind: SubmitKind::Steer,
                    turn_key,
                    head_node_id: None,
                    op_id: self.state.next_op_id(),
                },
                ComposerRoute::Reply { resume_turn_key } => SendTarget {
                    kind: SubmitKind::Steer,
                    turn_key: resume_turn_key,
                    head_node_id: None,
                    op_id: self.state.next_op_id(),
                },
                ComposerRoute::Inspect { .. } | ComposerRoute::StopOnly => return None,
            }
        };
        if target.kind == SubmitKind::Steer {
            self.composer.record_sent_steer(
                session_uid,
                branch_id,
                target.op_id.clone(),
                draft.text.clone(),
            );
        }
        let intent = Self::build_submit_intent(
            session_uid,
            branch_id,
            target.clone(),
            draft.text.clone(),
            &draft.attachments,
        );
        self.composer
            .begin_pending_send(session_uid, branch_id, target, draft);
        Some(intent)
    }

    pub(super) fn stop_active_run(&mut self, session_uid: &str, branch_id: &str) -> Option<ClientIntent> {
        let run = self.state.active_runs.get(branch_id)?;
        if !matches!(run.phase, RunPhase::Running | RunPhase::Parked) {
            return None;
        }
        Some(ClientIntent::StopRun {
            session_uid: session_uid.to_owned(),
            branch_id: branch_id.to_owned(),
            run_id: run.run_id,
        })
    }

    pub(super) fn execute_slash_command(
        &mut self,
        cmd: &str,
        session_uid: &str,
        branch_id: &str,
        intents: &mut Vec<ClientIntent>,
    ) {
        if !cmd.starts_with('/') {
            if let Some(intent) = self.expand_project_slash(cmd, session_uid, branch_id) {
                intents.push(intent);
            }
            return;
        }
        self.composer.clear_draft(session_uid, branch_id);
        match cmd {
            "/tree" => self.focus_tree(),
            "/fork" => {
                if let Some(hid) = self
                    .state
                    .branches
                    .get(branch_id)
                    .and_then(|b| b.head_node_id)
                    && let Some(intent) = self.state.fork_at_node(hid)
                {
                    intents.push(intent);
                }
            }
            "/safe" => {
                let url = self.toggle_safe_mode_url();
                intents.push(ClientIntent::NavigateUrl { url });
            }
            "/recovery" => {
                intents.push(ClientIntent::NavigateUrl {
                    url: "/recovery".to_owned(),
                });
            }
            "/new" => {
                let cwd = self
                    .state
                    .session
                    .as_ref()
                    .map(|s| s.workspace_root.clone())
                    .unwrap_or_default();
                intents.push(ClientIntent::NewSession { cwd });
            }
            "/model" => {
                self.composer.model_menu_open = true;
                self.composer.usage_popover_open = false;
            }
            "/plan" => {
                let next = match self.state.permissions.as_ref().map(|p| p.mode) {
                    Some(crate::state::PermissionMode::Plan) => self
                        .state
                        .permissions
                        .as_ref()
                        .and_then(|p| p.pre_plan_mode)
                        .filter(|m| *m != crate::state::PermissionMode::Plan)
                        .unwrap_or(crate::state::PermissionMode::Ask),
                    _ => crate::state::PermissionMode::Plan,
                };
                self.set_permission_mode_optimistic(next, intents);
            }
            "/rewind" => {
                if let Some(nid) = self.last_user_turn() {
                    self.rewind_turn(nid, intents);
                }
            }
            "/handoff" => {
                if let Some(intent) = self.state.request_handoff() {
                    self.composer.usage_popover_open = false;
                    intents.push(intent);
                }
            }
            _ => {}
        }
    }

    pub(super) fn run_palette_command(
        &mut self,
        cmd: &str,
        session_uid: &str,
        branch_id: &str,
        intents: &mut Vec<ClientIntent>,
    ) {
        if cmd == "shortcuts" {
            self.shortcuts_open = true;
            return;
        }
        if cmd == "/team" {
            self.open_create_team_dialog();
            return;
        }
        self.execute_slash_command(cmd, session_uid, branch_id, intents);
    }




}
