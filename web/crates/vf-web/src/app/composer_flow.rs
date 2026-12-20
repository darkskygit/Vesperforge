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

/// The kernel's answer to a `KeepBtw`, with what the request asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BtwKept {
    pub req: u64,
    pub session_uid: String,
    pub ok: bool,
    pub branch: Option<String>,
    pub node: Option<i64>,
    pub name: String,
    pub anchor_head: Option<i64>,
    pub question: String,
    pub message: Option<String>,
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
        let restored_attachments: Vec<DraftAttachment> = node
            .blobs
            .iter()
            .enumerate()
            .map(|(idx, b)| DraftAttachment {
                id: format!("blob-{idx}"),
                name: if b.slot.starts_with("attachment:") {
                    String::new()
                } else {
                    b.slot.clone()
                },
                mime: b.mime.clone(),
                byte_len: b.byte_len,
                size: b.image_size,
                preview: None,
                state: AttachmentUploadState::Ready {
                    recipe_hash: b.content_hash.clone(),
                },
            })
            .collect();
        self.composer.begin_fork_edit(
            &session_uid,
            &branch_id,
            ForkEditTarget {
                node_id: node.id,
                parent_node_id: node.parent_id,
                original_body: node.body.clone(),
            },
        );
        if !restored_attachments.is_empty() {
            self.composer.clear_attachments(&session_uid, &branch_id);
            for att in restored_attachments {
                self.composer.add_attachment(&session_uid, &branch_id, att);
            }
        }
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
                    // An edited prompt carried to a new session stays with a single agent.
                    self.launchpad_team = None;
                    self.launchpad_worktree = false;
                    self.composer
                        .clear_branch_draft(&source_session, &source_branch);
                    self.composer
                        .seed_branch_draft(sid, bid, pending.text, pending.attachments);
                    if let Some(intent) = self.submit_composer(sid, bid) {
                        self.frame_intents.push(intent);
                    } else {
                        self.composer.focused = true;
                        self.frame_intents.push(ClientIntent::FocusComposer);
                    }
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
        if self.launchpad_team.is_some() {
            // A project command fills the brief from its template before the brief goes out.
            if let Some(action) = self.project_slash_action(session_uid, branch_id) {
                return self.expand_project_slash(&action, session_uid, branch_id);
            }
            return self.submit_launchpad_team(session_uid, branch_id);
        }
        let draft = self.composer.draft_for(session_uid, branch_id);
        if draft.text.trim().eq_ignore_ascii_case("/team") {
            self.composer.clear_draft(session_uid, branch_id);
            let mut intents = Vec::new();
            self.open_team_launchpad(&mut intents);
            self.frame_intents.extend(intents);
            return None;
        }
        if let Some((name, question)) = split_slash(&draft.text)
            && name.eq_ignore_ascii_case("/btw")
        {
            let question = question.trim().to_owned();
            if question.is_empty() || session_uid.is_empty() || self.is_offline() || self.composer.is_composing {
                return None;
            }
            // The Deck clears in the same frame and keeps the focus, so the next steer can follow.
            self.composer.clear_draft(session_uid, branch_id);
            let mut intents = Vec::new();
            self.start_btw(session_uid, branch_id, &question, &mut intents);
            let ask = intents.pop();
            self.frame_intents.extend(intents);
            return ask;
        }
        if let Some((name, focus)) = split_slash(&draft.text)
            && name.eq_ignore_ascii_case("/review")
        {
            if self.composer.is_composing {
                return None;
            }
            let focus = focus.trim().to_owned();
            let mut intents = Vec::new();
            self.start_review(Some(focus), &mut intents);
            // A review that cannot start leaves the typed focus in the Deck.
            if !intents.is_empty() {
                self.composer.clear_draft(session_uid, branch_id);
            }
            self.frame_intents.extend(intents);
            return None;
        }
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
                if self.hold_enter_for_approval() {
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
        }
        if let Some(action) = self.project_slash_action(session_uid, branch_id) {
            return self.expand_project_slash(&action, session_uid, branch_id);
        }
        if self.hold_enter_for_approval() {
            return None;
        }
        self.submit_composer(session_uid, branch_id)
    }

    /// The action of the project command a draft not yet expanded starts with.
    fn project_slash_action(&self, session_uid: &str, branch_id: &str) -> Option<String> {
        let draft = self.composer.draft_for(session_uid, branch_id);
        let (name, _) = split_slash(&draft.text).filter(|_| !draft.expanded_slash)?;
        self.composer.project_commands.iter()
            .find(|cmd| cmd.label.eq_ignore_ascii_case(name))
            .map(|cmd| cmd.action.clone())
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
        if let Some(page) = action.strip_prefix("view:") {
            if self.composer.draft_for(session_uid, branch_id).text.trim_start().starts_with('/') {
                self.composer.clear_draft(session_uid, branch_id);
            }
            self.handle_hit_action("view:page", page, &mut Vec::new());
            return None;
        }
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
                        tone: ToastTone::Danger,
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
        self.state.connection.is_offline()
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

    /// The draft the composer edits: the team's draft in a team, else the active branch's. A
    /// read only member view has none.
    pub fn active_composer_draft_key(&self) -> Option<(String, String)> {
        if let Some(key) = self.active_team_draft_key() {
            return Some((key, "main".to_owned()));
        }
        if self.team.is_some() || self.state.is_read_only_member() {
            return None;
        }
        let session = self.state.session.as_ref().filter(|session| !session.uid.is_empty())?;
        Some((session.uid.clone(), self.state.active_branch_id()?.to_owned()))
    }

    pub(crate) fn active_draft_attachments(&self) -> Vec<DraftAttachment> {
        self.active_composer_draft_key()
            .map(|(scope, branch)| self.composer.draft_for(&scope, &branch).attachments)
            .unwrap_or_default()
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
        if (body.is_empty() && draft.attachments.is_empty())
            || !super::team_flow::files_ready(&draft.attachments)
            || self.team_send_blocked().is_some()
        {
            return None;
        }
        let reply_to = self.team.as_ref()?.reply_to.as_ref().map(|(id, _)| *id);
        let intent = self.send_team_post(body, reply_to, Vec::new(), draft.attachments)?;
        if let Some(team) = self.team.as_mut() {
            team.reply_to = None;
        }
        self.composer.clear_branch_draft(&tkey, "main");
        Some(intent)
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
            || self.sending_page_run(session_uid, branch_id)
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
        if let Some(run) = item.plugin_run {
            return self.send_queued_page_run(session_uid, branch_id, run);
        }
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
        if self.is_offline() || !can_queue(&self.state, branch_id) || self.state.run_is_summary(branch_id) {
            return None;
        }
        if self.queued_blocked_by_modality(session_uid, branch_id, id) {
            return None;
        }
        if self.composer.queued_by_id(session_uid, branch_id, id)?.plugin_run.is_some() { return None; }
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
            || self.sending_page_run(session_uid, branch_id)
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
        if let Some(run) = item.plugin_run {
            return self.send_queued_page_run(session_uid, branch_id, run);
        }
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
        if self.launchpad_team.is_some() {
            return self.submit_launchpad_team(session_uid, branch_id);
        }
        let offline = self.is_offline();
        if self.composer.is_composing
            || self.state.model_catalog_unavailable()
            || !self.composer.can_send(session_uid, branch_id, offline)
        {
            return None;
        }
        let draft = self.composer.draft_for(session_uid, branch_id);
        if session_uid.is_empty() {
            return Some(ClientIntent::ComposeNewSession {
                cwd: self.current_workspace().unwrap_or_else(|| ".".into()),
                text: draft.text, submit: true,
            });
        }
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
                ComposerRoute::Queue => {
                    self.queue_composer_draft(session_uid, branch_id);
                    return None;
                }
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
        self.launchpad_send_waiting = target.kind == SubmitKind::Prompt && self.is_empty_launchpad();
        self.composer
            .begin_pending_send(session_uid, branch_id, target, draft);
        Some(intent)
    }

    /// A message sent while an approval waits goes nowhere. The send moves the focus to
    /// `Deny and steer` and brings the card into view, so only a second `↵` denies the call and
    /// then steers. Returns whether it held the send.
    pub(super) fn hold_enter_for_approval(&mut self) -> bool {
        if self.state.active_approval().is_none() {
            return false;
        }
        self.sync_deny_and_steer_binding();
        if let Some(approval) = self.deny_and_steer_binding.as_ref().map(|b| b.approval.clone()) {
            self.composer.deny_and_steer_focused = true;
            if self.state.approval_out_of_view.is_some() {
                let payload = format!("{}:{}", approval.call_node_id, approval.fingerprint);
                let mut intents = Vec::new();
                self.handle_hit_action("pulse:jump_approval", &payload, &mut intents);
                self.frame_intents.extend(intents);
            }
        }
        true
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
        if self.hide_solo_slash() && crate::composer::is_solo_only_slash(cmd) {
            return;
        }
        if cmd == "/team" {
            self.open_team_launchpad(intents);
            return;
        }
        if !cmd.starts_with('/') {
            if let Some(intent) = self.expand_project_slash(cmd, session_uid, branch_id) {
                intents.push(intent);
            }
            return;
        }
        if cmd == "/btw" {
            // The command takes a question, so it fills the Deck and waits for one.
            self.composer.set_draft_text(session_uid, branch_id, "/btw ".to_owned());
            self.composer.slash_completed();
            self.composer.focused = true;
            intents.push(ClientIntent::FocusComposer);
            return;
        }
        if cmd == "/memory" {
            self.composer.stage_slash_text(session_uid, branch_id, "Show this project's memory as it is.".to_owned());
            self.composer.focused = true;
            intents.push(ClientIntent::FocusComposer);
            return;
        }
        self.composer.clear_draft(session_uid, branch_id);
        match cmd {
            "/tree" => self.open_tree(None, false, intents),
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
            "/review" => self.start_review(None, intents),
            "/handoff" => {
                self.hand_off(intents);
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
            self.open_team_launchpad(intents);
            return;
        }
        self.execute_slash_command(cmd, session_uid, branch_id, intents);
    }





    /// Opens a `/btw` card for `question` on the branch. A card already open gives way.
    pub(super) fn start_btw(&mut self, session_uid: &str, branch_id: &str, question: &str, intents: &mut Vec<ClientIntent>) {
        let head = self.state.branches.get(branch_id).and_then(|b| b.head_node_id);
        let ask = self.btw.ask(session_uid, branch_id, question, head);
        if let Some(req) = ask.cancelled {
            intents.push(ClientIntent::CancelBtw { req });
        }
        intents.push(ClientIntent::AskBtw {
            req: ask.req,
            session_uid: session_uid.to_owned(),
            branch_id: branch_id.to_owned(),
            question: question.to_owned(),
            head,
        });
    }

    /// Drops the `/btw` card of the view, leaving no trace. Returns whether there was one.
    pub(super) fn dismiss_btw(&mut self, intents: &mut Vec<ClientIntent>) -> bool {
        let sid = self.state.session.as_ref().map_or("", |s| s.uid.as_str());
        let bid = self.state.active_branch_id().unwrap_or("main");
        if self.btw.visible(sid, bid).is_none() {
            return false;
        }
        if let Some(req) = self.btw.dismiss() {
            intents.push(ClientIntent::CancelBtw { req });
        }
        true
    }

    /// The keys of the `/btw` card. A click on the card never moves the focus away from the Deck.
    pub(super) fn handle_btw_action(&mut self, action: &str, intents: &mut Vec<ClientIntent>) {
        let refocus = self.composer.focused;
        let done = self.btw.card.as_ref().is_some_and(|c| c.phase == crate::btw_card::BtwPhase::Done);
        match action {
            "btw:copy" if done => {
                if let Some(card) = self.btw.card.as_mut() {
                    card.copied_ms = Some(self.now_ms);
                    intents.push(ClientIntent::CopyText { text: card.answer.clone() });
                }
            }
            "btw:keep" if done => {
                let req = self.btw.card.as_ref().map_or(0, |c| c.req);
                if let Some(card) = self.btw.begin_keep(req) {
                    intents.push(ClientIntent::KeepBtw {
                        req,
                        session_uid: card.session_uid.clone(),
                        branch_id: card.branch_id.clone(),
                        op_id: self.state.next_op_id(),
                        anchor_head: card.anchor,
                        name: card.branch_name(),
                        question: card.question.clone(),
                        answer: card.answer.clone(),
                    });
                }
            }
            "btw:close" => {
                self.dismiss_btw(intents);
            }
            "btw:retry" => {
                if let Some(card) = self.btw.card.clone() {
                    self.start_btw(&card.session_uid, &card.branch_id, &card.question, intents);
                }
            }
            _ => {}
        }
        if refocus {
            intents.push(ClientIntent::FocusComposer);
        }
    }

    /// A frame of side question `req` arrived.
    pub(super) fn handle_btw_frame(&mut self, req: u64, frame: vf_harness_proto::events::BtwFrame) {
        self.btw.apply_frame(req, frame);
    }

    /// The stream of side question `req` broke before it finished.
    pub(super) fn handle_btw_failed(&mut self, req: u64, message: &str) {
        self.btw.fail(req, message);
    }

    /// The kernel answered a `KeepBtw`. A kept answer becomes a branch of the session on screen
    /// at once, so the branch count and `Open` work before the next snapshot. The view stays on its
    /// branch. A refused keep leaves the card and says why.
    pub(super) fn handle_btw_kept(&mut self, kept: BtwKept) {
        let branch = kept.branch.clone().filter(|b| kept.ok && !b.is_empty());
        self.btw.finish_keep(kept.req, branch.is_some());
        // Another session is on screen now: its branches and toasts are not this answer's.
        if !self.state.session.as_ref().is_some_and(|s| s.uid == kept.session_uid) {
            return;
        }
        let Some(branch) = branch else {
            self.state.toast = Some(ToastMessage {
                text: kept.message.filter(|m| !m.trim().is_empty()).unwrap_or_else(|| "The answer could not be kept.".to_owned()),
                tone: ToastTone::Danger,
            });
            return;
        };
        let name = if kept.name.is_empty() { branch.clone() } else { kept.name.clone() };
        self.state.branches.entry(branch.clone()).or_insert_with(|| vf_harness_proto::tree::Branch {
            session_uid: kept.session_uid.clone(),
            id: branch.clone(),
            name: name.clone(),
            head_node_id: kept.node,
            rev: 1,
            updated_ms: 0,
        });
        self.undo_toast = Some(UndoToast {
            text: "Kept as branch".to_owned(),
            action_label: "Open".to_owned(),
            action: "branch:checkout".to_owned(),
            payload: branch,
            until_ms: self.now_ms.saturating_add(UNDO_TOAST_MS),
            tone: ToastTone::Success,
        });
    }
}

impl VfWebApp {
    /// Asks for a hand off from any entry. The popover and menus close, and the stream follows
    /// its end, where the hand off shows until its checkpoint lands.
    pub(crate) fn can_hand_off(&self) -> bool {
        self.team.is_none() && !self.state.is_read_only_member() && self.state.active_branch().is_some()
            && self.state.session.as_ref().is_some_and(|s| !s.uid.is_empty())
    }

    pub(super) fn hand_off(&mut self, intents: &mut Vec<ClientIntent>) {
        if !self.can_hand_off() {
            return;
        }
        if let Some(intent) = self.state.request_handoff() {
            self.composer.usage_popover_open = false;
            self.host_menu_open = false;
            self.transcript_scroll.follow_tail = true;
            self.needs_rerender = true;
            intents.push(intent);
        }
    }
}
