use super::*;
use vf_harness_proto::team::{TeamPatchState, TeamPostView, TeamSnapshot};

#[derive(Clone, Debug)]
pub(crate) struct TeamCreate {
    pub op: String,
    pub brief: String,
    pub launchpad_draft: String,
    /// The brief's files, given back to the Launchpad draft when the team cannot start.
    pub attachments: Vec<DraftAttachment>,
    pub preset: team::TeamPresetOption,
    pub session: String,
}

impl TeamCreate {
    /// The brief's files, shown on the brief while the team starts.
    pub(crate) fn blobs(&self) -> Vec<vf_harness_proto::tree::BlobRef> {
        post_blobs(&self.attachments)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct RetireMember {
    pub uid: String,
    pub name: String,
    pub files: u64,
    pub conflict: bool,
    pub error: Option<String>,
    pub pending: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct ArchiveTeam {
    pub team_id: i64,
    pub lead: String,
    pub meta_rev: u64,
    pub files: u64,
    pub targets: Vec<vf_harness_proto::events::StopTarget>,
}

impl VfWebApp {
    pub fn active_member_peek(&self) -> Option<&str> {
        if self.address_loading || self.global.route.is_some() {
            return None;
        }
        let team = self.team.as_ref()?;
        match &self.right_stage {
            crate::inspector::RightStageMode::MemberPeek { session_uid } => Some(session_uid),
            crate::inspector::RightStageMode::TurnDetail { member_session: Some(session_uid), .. } => Some(session_uid),
            crate::inspector::RightStageMode::Team => Some(
                self.team_selected_member
                    .as_deref()
                    .unwrap_or(team.snapshot.lead.as_str()),
            ),
            _ => None,
        }
    }

    pub fn load_team_lead_path(&mut self, snap: PathSnapshot) {
        let before = self.snapshot_marks();
        self.state.load_path_snapshot(snap);
        self.state.member_view = None;
        self.restore_run_telemetry();
        self.settle_after_load(before, None);
    }

    pub fn load_peek_stream(&mut self, session_uid: &str, snap: PathSnapshot) -> Option<u64> {
        if snap.addr.session != session_uid
            || snap.addr.branch != "main"
            || self.active_member_peek() != Some(session_uid)
            || self.team.as_ref().is_some_and(|team| team.snapshot.lead == session_uid)
        {
            return None;
        }
        let state = self.peek_stream.get_or_insert_with(Default::default);
        state.load_path_snapshot(snap);
        Some(state.last_seq)
    }

    pub fn ingest_peek_event(
        &mut self,
        session_uid: &str,
        env: vf_harness_proto::events::Envelope,
    ) -> u32 {
        if self.active_member_peek() != Some(session_uid)
            || env.addr.session != session_uid
            || env.addr.branch != "main"
        {
            return 0;
        }
        let Some(state) = self
            .peek_stream
            .as_mut()
            .filter(|state| state.matches_session(session_uid))
        else {
            return 0;
        };
        state.apply_server_event(vf_harness_proto::events::ServerEventEnvelope {
            seq: env.seq.unwrap_or(0),
            event: env.ev,
        });
        EVENT_NEEDS_RENDER | if state.take_branch_gap_resync() { EVENT_RESYNC_BRANCH } else { 0 }
    }

    pub fn clear_peek_stream(&mut self) {
        self.peek_stream = None;
    }

    pub(crate) fn team_preset(&self) -> Option<team::TeamPresetOption> {
        self.team
            .as_ref()
            .map(|team| team::TeamPresetOption::from_proto(team.snapshot.preset))
            .or_else(|| self.launchpad_team.filter(|_| self.is_empty_launchpad()))
    }

    /// A conversation can start a team when it has a session and does not work in an isolated
    /// copy, whose changes a team cannot share. The brief checks the workspace when it is sent.
    pub(crate) fn team_available(&self) -> bool {
        self.state.session.is_some() && !self.state.is_read_only_member() && self.state.worktree_info.is_none()
    }

    /// An empty conversation that will start as a team.
    pub(crate) fn is_team_launchpad(&self) -> bool {
        self.launchpad_team.is_some() && self.is_empty_launchpad()
    }

    /// An empty conversation starts as a team when the host can run one.
    pub(crate) fn default_launchpad_team(&self) -> Option<team::TeamPresetOption> {
        (self.is_empty_launchpad() && self.team_available()).then_some(team::TeamPresetOption::WorkspaceWrite)
    }

    /// An empty conversation seen for the first time starts as a team. The same one keeps the
    /// kind picked for it, and a conversation with a message has none.
    pub(crate) fn settle_launchpad_team(&mut self) {
        if !self.is_empty_launchpad() {
            self.launchpad_team = None;
            self.launchpad_addr = None;
            return;
        }
        let addr = self.state.session.as_ref().map(|s| s.uid.clone())
            .zip(self.state.active_branch_id().map(str::to_owned));
        if addr != self.launchpad_addr {
            self.launchpad_addr = addr;
            self.launchpad_team = self.default_launchpad_team();
        } else if self.launchpad_team == Some(team::TeamPresetOption::Full) && !self.team_full_allowed() {
            self.launchpad_team = Some(team::TeamPresetOption::WorkspaceWrite);
        }
    }

    /// Switches an empty conversation between a team and a single agent. The draft, its files and
    /// the focus stay. A team starts from `Workspace write`, and a single agent from the host's mode.
    pub(super) fn set_launchpad_mode(&mut self, team: bool, intents: &mut Vec<ClientIntent>) {
        self.permission_menu_open = false;
        if !self.is_empty_launchpad() {
            return;
        }
        self.launchpad_team = (team && self.team_available()).then_some(team::TeamPresetOption::WorkspaceWrite);
        if self.launchpad_team.is_some() {
            self.launchpad_worktree = false;
        }
        self.composer.focused = true;
        intents.push(ClientIntent::FocusComposer);
    }

    pub(crate) fn team_full_allowed(&self) -> bool {
        self.state.permissions.is_some_and(|p| p.allow_full_access)
    }

    pub(super) fn open_team_launchpad(&mut self, intents: &mut Vec<ClientIntent>) {
        self.close_transient_overlays();
        if self.is_empty_launchpad() && self.state.session.is_some() {
            self.launchpad_team.get_or_insert_default();
            self.composer.focused = true;
            intents.push(ClientIntent::FocusComposer);
        } else {
            let cwd = self.current_workspace().unwrap_or_default();
            intents.push(ClientIntent::NewTeamLaunchpad { cwd });
        }
    }

    pub fn activate_team_launchpad(&mut self, session: &str) -> bool {
        if self.is_empty_launchpad()
            && self
                .state
                .session
                .as_ref()
                .is_some_and(|s| s.uid == session)
        {
            self.launchpad_team.get_or_insert_default();
            self.composer.focused = true;
            true
        } else {
            false
        }
    }

    pub(super) fn submit_launchpad_team(
        &mut self,
        session: &str,
        branch: &str,
    ) -> Option<ClientIntent> {
        let preset = self.launchpad_team.filter(|_| self.is_empty_launchpad())?;
        if self.composer.is_composing
            || self.is_offline()
            || self.state.model_catalog_unavailable()
            || self.address_loading
            || (preset == team::TeamPresetOption::Full && !self.team_full_allowed())
        {
            return None;
        }
        let selection = self.state.model_selection.clone()?;
        let workspace = self.current_workspace()?;
        let draft = self.composer.draft_for(session, branch);
        let launchpad_draft = draft.text;
        let attachments = draft.attachments;
        let brief = launchpad_draft.trim().to_owned();
        if (brief.is_empty() && attachments.is_empty()) || session.is_empty() || !files_ready(&attachments)
            || crate::bridge::draft_blocked_by_modality(&self.state, &attachments)
        {
            return None;
        }
        let blobs = ready_blobs(&attachments);
        let op = self.state.next_op_id();
        self.composer.set_draft_text(session, branch, String::new());
        self.composer.clear_attachments(session, branch);
        let motion_cause = self.motion_cause;
        self.load_team_snapshot(TeamSnapshot {
            team: 0,
            name: None,
            lead: session.to_owned(),
            preset: preset.to_proto(),
            allow_full_preset: self.team_full_allowed(),
            archived: false,
            wave_started_ms: None,
            last_seq: 0,
            receive_external: false,
            members: Vec::new(),
            wait_for: Vec::new(),
            main: Vec::new(),
            activity: Vec::new(),
            changes: Vec::new(),
            external_leads: Vec::new(),
        });
        self.team_create = Some(TeamCreate {
            op: op.clone(),
            brief: brief.clone(),
            launchpad_draft,
            attachments,
            preset,
            session: session.to_owned(),
        });
        self.motion_cause = motion_cause;
        self.launchpad_send_waiting = true;
        Some(ClientIntent::CreateTeam {
            op_id: op,
            workspace,
            preset: preset.to_proto(),
            brief,
            selection: Some(selection),
            session_uid: Some(session.to_owned()),
            attachments: blobs,
        })
    }

    pub fn fail_team_create(&mut self, op: &str, message: &str) {
        if !self
            .team_create
            .as_ref()
            .is_some_and(|pending| pending.op == op)
        {
            return;
        }
        let Some(pending) = self.team_create.take() else {
            return;
        };
        self.team = None;
        self.launchpad_send_waiting = false;
        // A message that arrived meanwhile keeps the conversation with a single agent.
        self.settle_launchpad_team();
        if self.is_team_launchpad() && (pending.preset != team::TeamPresetOption::Full || self.team_full_allowed()) {
            self.launchpad_team = Some(pending.preset);
        }
        self.composer
            .set_draft_text(&pending.session, "main", pending.launchpad_draft);
        for file in pending.attachments {
            self.composer.add_attachment(&pending.session, "main", file);
        }
        self.frame_intents.push(ClientIntent::FocusComposer);
        self.team_error(message);
    }

    /// Why a team draft cannot go: it holds an image and no one it goes to reads images. A brief
    /// goes to the lead model the deck selects. A post goes to the person it answers or to the
    /// picked recipients, and `@everyone` reaches every active member. A recipient whose model is
    /// unknown can read it.
    pub(crate) fn team_send_blocked(&self) -> Option<String> {
        let files = self.active_draft_attachments();
        if !files.iter().any(|file| file.mime.starts_with("image/")) {
            return None;
        }
        let reads = |model: &str| self.state.models.iter().find(|m| m.id == model).and_then(|m| m.status.reads_images());
        let Some(team) = &self.team else {
            let model = crate::bridge::selected_model(&self.state)?;
            return (model.status.reads_images() == Some(false)).then(|| format!("{} reads text only", model.id));
        };
        let targets = match team.reply_to.as_ref() {
            Some((id, _)) => team.question(*id).and_then(|post| post.from.clone()).into_iter().collect(),
            None => team.selected_targets.clone(),
        };
        let active = team.snapshot.members.iter().filter(|member| member.status != "exited");
        let mut models: Vec<Option<&str>> = Vec::new();
        for target in &targets {
            match target.as_str() {
                "everyone" => models.extend(active.clone().map(|member| member.model.as_deref())),
                "lead" => models.extend(active.clone()
                    .filter(|member| member.lead || member.session == team.snapshot.lead)
                    .map(|member| member.model.as_deref())),
                uid => models.push(active.clone().find(|member| member.session == uid).and_then(|member| member.model.as_deref())),
            }
        }
        let first = models.first().copied().flatten()?;
        models.iter().all(|model| model.is_some_and(|model| reads(model) == Some(false)))
            .then(|| format!("{first} reads text only"))
    }

    pub fn team_error(&mut self, message: &str) {
        self.state.toast = Some(ToastMessage {
            text: message.to_owned(),
            tone: ToastTone::Danger,
        });
    }

    pub(super) fn send_team_post(
        &mut self,
        body: String,
        reply_to: Option<i64>,
        selected_ids: Vec<String>,
        files: Vec<DraftAttachment>,
    ) -> Option<ClientIntent> {
        if self.is_offline() || self.address_loading {
            return None;
        }
        let now = self.job_wall_ms() as i64;
        let op_id = self.state.next_op_id();
        let team = self
            .team
            .as_mut()
            .filter(|team| team.snapshot.team > 0 && !team.snapshot.archived)?;
        let targets = if let Some(id) = reply_to {
            let question = team.question(id).filter(|post| team.can_answer(post))?;
            if team
                .pending_posts
                .iter()
                .any(|(_, post)| post.reply_to == Some(id))
            {
                return None;
            }
            vec![question.from.clone()?]
        } else {
            team.selected_targets.clone()
        };
        if targets.is_empty() {
            return None;
        }
        let team_id = team.snapshot.team;
        let optimistic = TeamPostView {
            seq: None,
            message: -(now + team.pending_posts.len() as i64),
            from: None,
            from_team: None,
            to: targets.join(","),
            body: body.clone(),
            reply_to,
            needs_reply: false,
            options: Vec::new(),
            multiple: false,
            allow_custom: false,
            answered: false,
            selected_ids: selected_ids.clone(),
            created_ms: now,
            deliveries: Vec::new(),
            kind: None,
            blobs: post_blobs(&files),
        };
        team.pending_posts.push((op_id.clone(), optimistic));
        let attachments = ready_blobs(&files);
        if !files.is_empty() {
            team.pending_files.insert(op_id.clone(), files);
        }
        Some(ClientIntent::TeamPost {
            op_id,
            team_id,
            targets,
            body,
            reply_to,
            needs_reply: false,
            selected_ids,
            attachments,
        })
    }

    pub fn settle_team_post(
        &mut self,
        team_id: i64,
        op: &str,
        committed: Option<i64>,
        message: Option<String>,
    ) {
        let Some(team) = self
            .team
            .as_mut()
            .filter(|team| team.snapshot.team == team_id)
        else {
            return;
        };
        self.sessions.stale = true;
        let Some(index) = team.pending_posts.iter().position(|(id, _)| id == op) else {
            return;
        };
        if let Some(id) = committed {
            if let Some((_, pending)) = team.pending_posts.get_mut(index) {
                pending.message = id;
            }
            team.sync_questions(self.now_ms);
            self.draft_store.poke(self.now_ms);
            return;
        }
        let (_, post) = team.pending_posts.remove(index);
        let files = team.pending_files.remove(op).unwrap_or_default();
        if let Some(message) = message {
            let key = format!("team:{team_id}");
            for file in files {
                self.composer.add_attachment(&key, "main", file);
            }
            let draft = self.composer.draft_for(&key, "main").text;
            if post.selected_ids.is_empty() {
                let text = if draft.is_empty() {
                    post.body
                } else {
                    format!("{}\n{draft}", post.body)
                };
                self.composer.set_draft_text(&key, "main", text);
                if let Some(id) = post.reply_to
                    && let Some(sender) = team.question(id).filter(|post| team.can_answer(post)).and_then(|q| q.from.as_deref())
                {
                    team.reply_to = Some((id, team.recipient_label(sender)));
                }
            }
            self.team_error(&message);
        } else if let Some(id) = post.reply_to {
            team.question_choices.remove(&id);
            if team.question_focus == Some(id) {
                team.question_focus = None;
            }
        }
    }

    pub(super) fn choose_team_option(
        &mut self,
        id: i64,
        index: usize,
        intents: &mut Vec<ClientIntent>,
    ) {
        let Some(team) = self.team.as_mut() else {
            return;
        };
        if !team.question_armed(id, self.now_ms) {
            return;
        }
        let Some(question) = team.question(id).filter(|post| team.can_answer(post)) else {
            return;
        };
        let Some(option) = question.options.get(index).cloned() else {
            return;
        };
        if question.multiple {
            let choices = team.question_choices.entry(id).or_default();
            if !choices.remove(&option.id) {
                choices.insert(option.id);
            }
            team.question_cursor = index;
        } else if let Some(intent) = self.send_team_post(option.label, Some(id), vec![option.id], Vec::new()) {
            intents.push(intent);
        }
    }

    pub(super) fn submit_team_choices(&mut self, id: i64, intents: &mut Vec<ClientIntent>) {
        let Some(team) = self.team.as_ref() else {
            return;
        };
        if !team.question_armed(id, self.now_ms) {
            return;
        }
        let Some(question) = team.question(id) else {
            return;
        };
        let Some(selected) = team.question_choices.get(&id) else {
            return;
        };
        let options: Vec<_> = question
            .options
            .iter()
            .filter(|o| selected.contains(&o.id))
            .collect();
        if options.is_empty() {
            return;
        }
        let body = options
            .iter()
            .map(|o| o.label.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let ids = options.iter().map(|o| o.id.clone()).collect();
        if let Some(intent) = self.send_team_post(body, Some(id), ids, Vec::new()) {
            intents.push(intent);
        }
    }

    pub(super) fn team_question_key(&mut self, key: &str, intents: &mut Vec<ClientIntent>) -> bool {
        let Some(team) = self.team.as_mut() else {
            return false;
        };
        let Some(id) = team.question_focus else {
            return false;
        };
        let Some(question) = team.question(id).filter(|post| !post.answered) else {
            team.question_focus = None;
            return false;
        };
        let count = question.options.len();
        let custom = question.allow_custom;
        let multiple = question.multiple;
        let cursor = team.question_cursor;
        let rows = (count + usize::from(count > 0 && custom) + usize::from(multiple)).max(1);
        match key {
            "Tab" => {
                team.question_focus = None;
                intents.push(ClientIntent::FocusComposer);
            }
            "ArrowDown" => team.question_cursor = (cursor + 1) % rows,
            "ArrowUp" => team.question_cursor = (cursor + rows - 1) % rows,
            "1" | "2" | "3" | "4" => {
                if let Ok(number) = key.parse::<usize>() {
                    self.choose_team_option(id, number - 1, intents);
                }
            }
            "Enter" | " " => {
                if (cursor == count && custom && count > 0) || count == 0 {
                    self.handle_hit_action("team:reply_to", &id.to_string(), intents);
                } else if multiple && (cursor >= count || key == "Enter") {
                    self.submit_team_choices(id, intents);
                } else if cursor < count {
                    self.choose_team_option(id, cursor, intents);
                }
            }
            _ => return false,
        }
        true
    }

    pub(super) fn request_retire_member(&mut self, uid: &str, intents: &mut Vec<ClientIntent>) {
        let Some(team) = self.team.as_ref().filter(|team| !team.snapshot.archived) else {
            return;
        };
        let Some(member) = team
            .snapshot
            .members
            .iter()
            .find(|m| m.session == uid && !m.lead && m.status != "exited")
        else {
            return;
        };
        if member.run.is_some() {
            return;
        }
        if matches!(
            member.patch_state,
            TeamPatchState::Pending | TeamPatchState::Conflict
        ) {
            self.retire_member = Some(RetireMember {
                uid: uid.to_owned(),
                name: team.member_name(uid).to_owned(),
                files: member.diff_stats.files,
                conflict: member.patch_state == TeamPatchState::Conflict,
                error: None,
                pending: false,
            });
        } else {
            intents.push(ClientIntent::RetireTeamMember {
                team_id: team.snapshot.team,
                session_uid: uid.to_owned(),
                apply_first: false,
            });
        }
    }

    pub(super) fn confirm_retire_member(&mut self, apply: bool, intents: &mut Vec<ClientIntent>) {
        if let (Some(team), Some(retire)) = (self.team.as_ref(), self.retire_member.as_mut()) {
            if !retire.pending && (!apply || !retire.conflict) {
                retire.pending = true;
                retire.error = None;
                intents.push(ClientIntent::RetireTeamMember {
                    team_id: team.snapshot.team,
                    session_uid: retire.uid.clone(),
                    apply_first: apply,
                });
            }
        }
    }

    pub fn settle_team_retire(&mut self, team_id: i64, uid: &str, error: Option<String>) {
        if self.active_team_id() != Some(team_id) {
            return;
        }
        self.sessions.stale = true;
        if self
            .retire_member
            .as_ref()
            .is_some_and(|retire| retire.uid == uid)
        {
            if let (Some(retire), Some(error)) = (self.retire_member.as_mut(), error.as_ref()) {
                retire.pending = false;
                retire.error = Some(error.clone());
            } else {
                self.retire_member = None;
            }
        } else if let Some(error) = error {
            self.team_error(&error);
        }
    }

    pub(super) fn confirm_archive_team(&mut self, intents: &mut Vec<ClientIntent>) {
        if let Some(archive) = self.archive_team.take() {
            intents.push(ClientIntent::ArchiveTeam {
                team_id: archive.team_id,
                lead: archive.lead,
                meta_rev: archive.meta_rev,
                archived: true,
                force: archive.files > 0,
                stop: archive.targets,
            });
        }
    }

    pub fn request_archive_team(&mut self, snap: TeamSnapshot, meta_rev: u64) -> Vec<ClientIntent> {
        let team = team::TeamState::new(snap);
        let targets = team.active_local_stop_targets();
        let files = team
            .snapshot
            .members
            .iter()
            .filter(|m| {
                matches!(
                    m.patch_state,
                    TeamPatchState::Pending | TeamPatchState::Conflict
                )
            })
            .map(|m| m.diff_stats.files)
            .sum();
        if targets.is_empty() && files == 0 {
            vec![ClientIntent::ArchiveTeam {
                team_id: team.snapshot.team,
                lead: team.snapshot.lead.clone(),
                meta_rev,
                archived: true,
                force: false,
                stop: Vec::new(),
            }]
        } else {
            self.archive_team = Some(ArchiveTeam {
                team_id: team.snapshot.team,
                lead: team.snapshot.lead,
                meta_rev,
                files,
                targets,
            });
            Vec::new()
        }
    }
}

/// Every file of the draft finished its upload.
pub(super) fn files_ready(files: &[DraftAttachment]) -> bool {
    files.iter().all(|file| matches!(file.state, AttachmentUploadState::Ready { .. }))
}

/// The uploaded files a brief or post sends.
pub(super) fn ready_blobs(files: &[DraftAttachment]) -> Vec<crate::state::AttachmentBlobRef> {
    files
        .iter()
        .filter_map(|file| match &file.state {
            AttachmentUploadState::Ready { recipe_hash } => {
                Some(crate::state::AttachmentBlobRef { hash: recipe_hash.clone(), mime: file.mime.clone() })
            }
            _ => None,
        })
        .collect()
}

/// The files of a post the person just sent. The upload hash names the content, so a thumbnail
/// draws from the image the tray already shows.
fn post_blobs(files: &[DraftAttachment]) -> Vec<vf_harness_proto::tree::BlobRef> {
    files
        .iter()
        .enumerate()
        .filter_map(|(index, file)| match &file.state {
            AttachmentUploadState::Ready { recipe_hash } => Some(vf_harness_proto::tree::BlobRef {
                slot: format!("attachment:{index}"),
                recipe_hash: recipe_hash.clone(),
                content_hash: recipe_hash.clone(),
                mime: file.mime.clone(),
                byte_len: file.byte_len,
                audience: None,
                image_size: file.size,
            }),
            _ => None,
        })
        .collect()
}
