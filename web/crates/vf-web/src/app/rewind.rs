use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PendingRewind {
    pub(super) record: i64,
    pub(super) node_id: i64,
    pub(super) files: usize,
}


/// A rollback preflight in flight.
#[derive(Clone, Debug, PartialEq)]
pub struct PendingPreflight {
    pub session_uid: String,
    pub branch_id: String,
    pub request: RollbackRequest,
    pub node_id: Option<i64>,
    pub started_ms: u64,
    pub return_focus: Option<i64>,
    /// A rewind of the turn `node_id`: the conversation moves back with the files.
    pub rewind: bool,
}

impl VfWebApp {
    /// Rewinds to before the turn `node_id`: the head moves to before it and its prompt returns
    /// to the composer. When the turn changed files, the rollback dialog opens first.
    pub(super) fn rewind_turn(&mut self, node_id: i64, intents: &mut Vec<ClientIntent>) {
        self.open_rollback_preflight(node_id, true, intents);
    }

    /// Moves the head to before `node_id` and loads its prompt into the composer. A first turn
    /// has no parent, so its prompt opens as the edit that starts a new session.
    pub(super) fn rewind_conversation(&mut self, node_id: i64, files: usize, record: Option<i64>, intents: &mut Vec<ClientIntent>) {
        let Some(node) = self.state.nodes.get(&node_id).cloned() else {
            return;
        };
        let Some(parent) = node.parent_id else {
            self.begin_fork_edit_for_node(node_id, intents);
            return;
        };
        let (Some(sid), Some(bid)) = (
            self.state.session.as_ref().map(|s| s.uid.clone()),
            self.state.active_branch_id().map(ToOwned::to_owned),
        ) else {
            return;
        };
        let Some(intent) = self.state.move_active_head(parent) else {
            return;
        };
        intents.push(intent);
        self.state.toast = None;
        let attachments = node
            .blobs
            .iter()
            .map(|b| DraftAttachment {
                id: format!("rewind-{}", b.recipe_hash),
                name: b.slot.clone(),
                mime: b.mime.clone(),
                byte_len: b.byte_len,
                state: AttachmentUploadState::Ready {
                    recipe_hash: b.recipe_hash.clone(),
                },
                size: b.image_size,
                preview: None,
            })
            .collect();
        self.composer.seed_branch_draft(&sid, &bid, node.body.clone(), attachments);
        self.composer.focused = true;
        intents.push(ClientIntent::FocusComposer);
        self.undo_toast = Some(UndoToast {
            text: match files {
                0 => "Rewound".to_owned(),
                1 => "Rewound 1 file".to_owned(),
                n => format!("Rewound {n} files"),
            },
            action_label: "Undo".to_owned(),
            action: "turn:undo_rewind".to_owned(),
            payload: record.map(|r| r.to_string()).unwrap_or_default(),
            until_ms: self.now_ms.saturating_add(UNDO_TOAST_MS),
            tone: Tone::Success,
        });
    }

    /// Moves the head back once the file rollback of a rewind is the branch head.
    pub(super) fn finish_pending_rewind(&mut self) {
        let Some(p) = self.pending_rewind.as_ref() else {
            return;
        };
        if self.state.active_branch().and_then(|b| b.head_node_id) != Some(p.record) {
            return;
        }
        let PendingRewind { record, node_id, files } = self.pending_rewind.take().unwrap_or(PendingRewind {
            record: 0,
            node_id: 0,
            files: 0,
        });
        let mut intents = Vec::new();
        self.rewind_conversation(node_id, files, Some(record), &mut intents);
        self.frame_intents.extend(intents);
    }

    /// Opens the undo review of a rewind's file rollback once the head is back on its record.
    pub(super) fn finish_pending_undo_rewind(&mut self, intents: &mut Vec<ClientIntent>) {
        let Some((record, asked_rev)) = self.pending_undo_rewind else {
            return;
        };
        // The head moves on the client at once. Only a newer revision says the server moved it.
        let moved = self
            .state
            .active_branch()
            .is_some_and(|b| b.head_node_id == Some(record) && b.rev > asked_rev);
        if !moved {
            return;
        }
        self.pending_undo_rewind = None;
        self.handle_hit_action("rollback:undo", &record.to_string(), intents);
    }

    /// Opens a rollback preflight for the range that ends at the head and starts after the parent
    /// of `node_id` (section 15.2).
    pub(super) fn open_rollback_for_node(&mut self, node_id: i64, intents: &mut Vec<ClientIntent>) {
        self.open_rollback_preflight(node_id, false, intents);
    }

    pub(super) fn open_rollback_preflight(&mut self, node_id: i64, rewind: bool, intents: &mut Vec<ClientIntent>) {
        if self.state.is_read_only_member() {
            return;
        }
        self.state.card_menu_open = None;
        if self.state.run_blocks_rollback() {
            self.state.toast = Some(ToastMessage {
                text: "Stop the run first. A running tool can write the same files.".to_owned(),
                tone: Tone::Warning,
            });
            return;
        }
        let Some(node) = self.state.nodes.get(&node_id) else {
            return;
        };
        let anchor = node.parent_id;
        let Some(tip) = self.state.active_branch().and_then(|b| b.head_node_id) else {
            return;
        };
        self.request_rollback_preflight(
            RollbackRequest::Range { anchor, tip },
            Some(node_id),
            intents,
        );
        if let Some(p) = self.rollback_pending.as_mut() {
            p.rewind = rewind;
        }
    }

    pub(super) fn request_rollback_preflight(
        &mut self,
        request: RollbackRequest,
        node_id: Option<i64>,
        intents: &mut Vec<ClientIntent>,
    ) {
        let Some(session) = self.state.session.as_ref() else {
            return;
        };
        let session_uid = session.uid.clone();
        let branch_id = self.state.active_branch_id().unwrap_or("main").to_owned();
        intents.push(match &request {
            RollbackRequest::Range { anchor, tip } => ClientIntent::RollbackPreflight {
                session_uid,
                branch_id,
                anchor: *anchor,
                tip: *tip,
            },
            RollbackRequest::Undo { record } => ClientIntent::RollbackUndoPreflight {
                session_uid,
                branch_id,
                record: *record,
            },
        });
        self.rollback_pending = Some(PendingPreflight {
            session_uid: self
                .state
                .session
                .as_ref()
                .map_or_else(String::new, |s| s.uid.clone()),
            branch_id: self.state.active_branch_id().unwrap_or("main").to_owned(),
            request,
            node_id,
            started_ms: self.now_ms,
            return_focus: self.focused_node_id.or(node_id),
            rewind: false,
        });
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn finish_stopping_jobs(
        &mut self, job_id: Option<&str>, result: Result<Vec<vf_harness_proto::jobs::JobView>, String>,
    ) {
        if let Some(id) = job_id {
            self.processes.stopping.remove(id);
        } else {
            self.processes.stopping_all = false;
            self.processes.stopping.clear();
        }
        let rewind = job_id.is_none().then(|| self.processes.rewind_after_stop.take()).flatten();
        match result {
            Ok(jobs) => {
                for job in jobs {
                    self.state.apply_job_update(job);
                }
                self.sessions.stale = true;
                self.sync_job_count();
                if let Some(plan_id) = rewind
                    && self.rollback.as_ref().is_some_and(|d| d.plan.plan_id == plan_id)
                    && let Some(dialog) = self.rollback.take()
                {
                    let mut intents = Vec::new();
                    self.request_rollback_preflight(dialog.request, dialog.rewind_node, &mut intents);
                    if let Some(pending) = self.rollback_pending.as_mut() {
                        pending.rewind = dialog.rewind_node.is_some();
                        pending.return_focus = dialog.return_focus;
                    }
                    self.frame_intents.extend(intents);
                }
            }
            Err(message) => {
                if let Some(dialog) = self.rollback.as_mut() {
                    dialog.stopping_jobs = false;
                }
                self.state.toast = Some(ToastMessage { text: message, tone: Tone::Danger });
            }
        }
    }

    pub(super) fn stop_jobs(&mut self, job_id: Option<&str>, intents: &mut Vec<ClientIntent>) {
        let Some(session) = &self.state.session else { return };
        if self.processes.stopping_all || self.state.is_read_only_member() || self.is_offline() {
            return;
        }
        if let Some(id) = job_id {
            if self.state.jobs.get(id).is_none_or(|job| job.status != vf_harness_proto::jobs::JobStatus::Running)
                || !self.processes.stopping.insert(id.to_owned())
            {
                return;
            }
        } else {
            self.processes.stopping_all = true;
            self.processes.stopping.extend(self.state.jobs.values()
                .filter(|job| job.status == vf_harness_proto::jobs::JobStatus::Running)
                .map(|job| job.job_id.clone()));
        }
        intents.push(ClientIntent::StopJobs { session_uid: session.uid.clone(), job_id: job_id.map(str::to_owned) });
    }

    /// Settles a preflight. `NoTrackedFiles` shows a toast; `RunActive` opens the read-only blocker
    /// review in `RollbackDialog` so the user can inspect blocking runs without applying.
    pub fn handle_rollback_plan(&mut self, plan: FileRollbackPlan) {
        let Some(pending) = self.rollback_pending.take() else {
            return;
        };
        if !self.pending_matches_path(&pending) {
            self.state.rollback_checking = None;
            return;
        }
        self.state.rollback_checking = None;
        let rewind_node = pending.node_id.filter(|_| pending.rewind);
        if plan.blocked == Some(FileRollbackBlocked::NoTrackedFiles) {
            // A rewind with no file changes needs no dialog: it is undone with one key.
            if let Some(nid) = rewind_node {
                let mut intents = Vec::new();
                self.rewind_conversation(nid, 0, None, &mut intents);
                self.frame_intents.extend(intents);
                return;
            }
            self.state.toast = Some(ToastMessage {
                text: "No file changes to roll back in these steps.".to_owned(),
                tone: Tone::Default,
            });
            return;
        }
        self.rollback_queued = Some((plan, pending.request, pending.return_focus, rewind_node));
        self.activate_queued_rollback();
    }

    pub(super) fn activate_queued_rollback(&mut self) {
        if self.rollback.is_some() || self.dialogs.is_open() {
            return;
        }
        let Some((plan, request, return_focus, rewind_node)) = self.rollback_queued.take() else {
            return;
        };
        self.host_menu_open = false;
        let mut dialog = RollbackDialog::open(plan, request, &self.state, self.now_ms, return_focus);
        dialog.set_rewind(rewind_node);
        self.rollback = Some(dialog);
    }

    /// Whether a preflight still belongs to the session and branch on screen.
    pub(super) fn pending_matches_path(&self, pending: &PendingPreflight) -> bool {
        self.state
            .session
            .as_ref()
            .is_some_and(|s| s.uid == pending.session_uid)
            && self.state.active_branch_id() == Some(pending.branch_id.as_str())
    }

    /// A preflight that failed shows an error toast with `Retry`.
    pub fn handle_rollback_preflight_error(&mut self, message: &str) {
        let Some(pending) = self.rollback_pending.take() else {
            return;
        };
        if !self.pending_matches_path(&pending) {
            self.state.rollback_checking = None;
            return;
        }
        self.state.rollback_checking = None;
        let text = format!(
            "Could not check the files: {}.",
            message.trim_end_matches('.')
        );
        self.rollback_retry = Some(pending);
        self.undo_toast = Some(UndoToast {
            text,
            action_label: "Retry".to_owned(),
            action: "rollback:retry".to_owned(),
            payload: String::new(),
            until_ms: self.now_ms.saturating_add(10_000),
            tone: Tone::Danger,
        });
    }

    /// Stores a compare for the open dialog.
    pub fn handle_rollback_diff(
        &mut self,
        path: &str,
        from: FileRollbackVersion,
        to: FileRollbackVersion,
        result: Result<FileRollbackDiff, String>,
    ) {
        let Some(tab) = DiffTab::from_versions(from, to) else {
            return;
        };
        if let Some(d) = self.rollback.as_mut() {
            let load = match result {
                Ok(diff) => DiffLoad::Ready(diff),
                Err(e) => DiffLoad::Failed(e),
            };
            d.diffs.insert((path.to_owned(), tab), load);
        }
    }

    pub(super) fn sync_rollback_diffs(&mut self) {
        let Some(d) = self.rollback.as_mut() else {
            return;
        };
        let Some((path, tab)) = d.wanted_diff() else {
            return;
        };
        let Some(session) = self.state.session.as_ref() else {
            return;
        };
        d.diffs.insert((path.clone(), tab), DiffLoad::Loading);
        let (from, to) = tab.versions();
        self.frame_intents.push(ClientIntent::RollbackDiff {
            session_uid: session.uid.clone(),
            branch_id: self.state.active_branch_id().unwrap_or("main").to_owned(),
            plan_id: d.plan.plan_id.clone(),
            path,
            from,
            to,
        });
    }

    pub(super) fn apply_rollback(&mut self, intents: &mut Vec<ClientIntent>) {
        let now = self.now_ms;
        let Some(session_uid) = self.state.session.as_ref().map(|s| s.uid.clone()) else {
            return;
        };
        let branch_id = self.state.active_branch_id().unwrap_or("main").to_owned();
        let op_id = self.state.next_op_id();
        let Some(d) = self.rollback.as_mut() else {
            return;
        };
        if !d.can_apply(now) {
            return;
        }
        d.phase = RollbackPhase::Applying {
            op_id: op_id.clone(),
        };
        intents.push(ClientIntent::FileRollback {
            session_uid,
            branch_id,
            plan_id: d.plan.plan_id.clone(),
            plan_fp: d.plan.plan_fp.clone(),
            choices: d.selections(),
            op_id,
        });
    }

    pub(crate) fn close_rollback(&mut self) {
        if let Some(d) = self.rollback.take() {
            if let Some(ret) = d.return_focus {
                self.set_focused_node(Some(ret));
            }
            if let Some(active) = self.dialogs.active.as_mut() {
                active.opened_at_ms = self.now_ms;
            }
        }
    }

    /// Settles `file_rollback`. Success closes the dialog and focuses the record card. A refusal
    /// keeps the dialog with the reason and "Check again".
    pub fn handle_rollback_apply_response(&mut self, op_id: &str, ok: bool, raw: &str) {
        let matches = self.rollback.as_ref().is_some_and(|d| {
            d.phase
                == RollbackPhase::Applying {
                    op_id: op_id.to_owned(),
                }
        });
        if !matches {
            return;
        }
        let parsed: Value = serde_json::from_str(raw).unwrap_or(Value::Null);
        if ok && let Ok(result) = serde_json::from_value::<FileRollbackResult>(parsed.clone()) {
            self.state
                .apply_rollback_outcomes(result.record_node_id, &result.outcomes);
            let rewind = self.rollback.as_ref().and_then(RollbackDialog::rewinds_conversation);
            if let Some(d) = self.rollback.as_mut() {
                d.return_focus = Some(result.record_node_id);
            }
            self.close_rollback();
            self.transcript_scroll.follow_tail = true;
            if let Some(node_id) = rewind {
                use FileRollbackOutcome::*;
                let files = result
                    .outcomes
                    .iter()
                    .filter(|o| matches!(o.outcome, Restored | Deleted | Recreated | Pending))
                    .count();
                self.pending_rewind = Some(PendingRewind {
                    record: result.record_node_id,
                    node_id,
                    files,
                });
                self.finish_pending_rewind();
                return;
            }
            self.show_rollback_receipt(result.record_node_id);
            return;
        }
        let code = parsed
            .get("code")
            .and_then(Value::as_str)
            .unwrap_or("rejected")
            .to_owned();
        let message = parsed
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("Request failed")
            .to_owned();
        if let Some(d) = self.rollback.as_mut() {
            d.phase = RollbackPhase::Refused { code, message };
            d.focus = RollbackFocus::Approve;
        }
    }

    pub(super) fn rollback_view_is(&self, session_uid: &str, branch_id: &str) -> bool {
        self.state
            .session
            .as_ref()
            .is_some_and(|s| s.uid == session_uid)
            && self.state.active_branch_id() == Some(branch_id)
    }

    pub(super) fn show_rollback_receipt(&mut self, node_id: i64) {
        let Some(rows) = self.state.rollback_rows.get(&node_id) else {
            return;
        };
        use FileRollbackOutcome::*;
        let pending = rows.iter().any(|row| row.outcome == Some(Pending));
        self.pending_rollback_toast = pending
            .then(|| {
                let session = self.state.session.as_ref()?.uid.clone();
                let branch = self.state.active_branch_id()?.to_owned();
                Some((session, branch, node_id))
            })
            .flatten();
        let (text, label, action, tone) = if pending {
            (
                "Rolling back files".to_owned(),
                "View",
                "rollback:focus_record",
                Tone::Default,
            )
        } else if rows
            .iter()
            .any(|row| matches!(row.outcome, Some(Stale | Failed)))
        {
            (
                "Review rollback results".to_owned(),
                "View",
                "rollback:focus_record",
                Tone::Warning,
            )
        } else {
            let restored = rows
                .iter()
                .filter(|row| matches!(row.outcome, Some(Restored | Deleted | Recreated)))
                .count();
            if restored == 0 {
                self.undo_toast = None;
                return;
            }
            let files = if restored == 1 { "file" } else { "files" };
            (
                format!("{restored} {files} rolled back"),
                "Undo",
                "rollback:undo",
                Tone::Success,
            )
        };
        self.undo_toast = Some(UndoToast {
            text,
            action_label: label.to_owned(),
            action: action.to_owned(),
            payload: node_id.to_string(),
            until_ms: self.now_ms.saturating_add(6000),
            tone,
        });
    }
}
