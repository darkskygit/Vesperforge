use super::*;
use crate::bridge::tree::{self, Completion, NavigationResponse, Request, RequestKind, TreePanel, TreeUndo};
use vf_harness_proto::tree::{SessionTreeView, TreeNavigateMode, TreeNavigatePlacement, TreeNavigatePreview, TreeNavigateRequest};

impl VfWebApp {
    pub(super) fn rewind_turn(&mut self, node: i64, intents: &mut Vec<ClientIntent>) {
        if !self.run_busy() { self.open_tree(Some(node), true, intents); }
    }

    pub(super) fn finish_tree_rollback(&mut self) {
        let Some((record, files)) = self.tree_rollback_record else { return };
        if self.state.active_branch().and_then(|b| b.head_node_id) != Some(record) { return; }
        self.tree_rollback_record = None;
        if let Some((target, placement, fork, summary)) = self.tree_after_rollback.take() {
            let completion = if std::mem::take(&mut self.tree_undoing_files) {
                Completion::Undo
            } else {
                Completion::Restore { record, files }
            };
            let mut intents = Vec::new();
            self.navigate_tree(target, placement, fork, false, summary, completion, &mut intents);
            self.frame_intents.extend(intents);
        }
    }

    pub(crate) fn tree_allowed(&self) -> bool {
        !self.address_loading && self.team.is_none() && !self.state.is_read_only_member()
            && self.state.session.as_ref().is_some_and(|s| !s.uid.is_empty())
    }

    pub(crate) fn tree_undo_available(&self) -> bool {
        self.tree_allowed() && !self.has_modal_overlay()
            && self.undo_toast.as_ref().is_some_and(|t| t.action == "nav:undo" && self.now_ms < t.until_ms)
            && self.tree_nav.undo.as_ref().is_some_and(|undo| self.state.active_branch()
                .is_some_and(|branch| branch.id == undo.branch && branch.head_node_id == undo.head))
    }

    pub fn close_tree(&mut self) {
        self.tree_nav.open = None;
        self.tree_nav.loading = None;
        self.tree_nav.previewing = None;
        self.tree_nav.writing.take_if(|r| !matches!(&r.kind, RequestKind::Navigate { navigation, .. } if navigation.summarize_abandoned));
    }

    pub(crate) fn open_tree(&mut self, selected: Option<i64>, direct: bool, intents: &mut Vec<ClientIntent>) {
        if !self.tree_allowed() || self.has_blocking_dialog() || self.tree_nav.writing.is_some() {
            return;
        }
        self.last_escape_ms = None;
        self.close_transient_overlays();
        self.composer.slash_completed();
        // The panel opens scrolled to its end, where the current position is.
        self.tree_nav.open = Some(TreePanel {
            selected, direct_rewind: direct, restore_files: true, keep_selected_visible: true, scroll: f32::MAX, ..Default::default()
        });
        if self.tree_nav.cache.is_none() {
            self.tree_request(RequestKind::Load, intents);
        }
        self.refresh_tree_selection(intents);
    }

    fn tree_request(&mut self, kind: RequestKind, intents: &mut Vec<ClientIntent>) {
        if !self.tree_allowed() { return; }
        let Some(session) = self.state.session.as_ref() else { return };
        let Some(branch) = self.state.active_branch() else { return };
        self.tree_nav.generation = self.tree_nav.generation.wrapping_add(1);
        let request = Request { generation: self.tree_nav.generation, session: session.uid.clone(), branch: branch.id.clone(), revision: branch.rev, kind };
        if let RequestKind::Navigate { navigation, .. } = &request.kind
            && navigation.summarize_abandoned && navigation.mode == TreeNavigateMode::RewindInPlace { self.state.pending_summary_branch = Some(request.branch.clone()); }
        let slot = match request.kind {
            RequestKind::Load => &mut self.tree_nav.loading,
            RequestKind::Preview { .. } => &mut self.tree_nav.previewing,
            _ => &mut self.tree_nav.writing,
        };
        *slot = Some(request.clone());
        intents.push(ClientIntent::SessionTree { request });
    }

    pub(crate) fn refresh_tree(&mut self) {
        let invalid = self.tree_nav.cache.as_ref().is_some_and(|view| {
            view.tree_rev < self.state.tree_rev || self.state.active_branch_id() != Some(view.active_branch.as_str())
        });
        if invalid && self.tree_nav.writing.is_none() {
            let mut intents = Vec::new();
            if let Some(panel) = &mut self.tree_nav.open {
                panel.preview_rev = None;
                self.tree_nav.previewing = None;
                if self.tree_nav.loading.is_none() { self.tree_request(RequestKind::Load, &mut intents); }
            } else {
                self.tree_nav.cache = None;
            }
            self.frame_intents.extend(intents);
        }
    }

    fn refresh_tree_selection(&mut self, intents: &mut Vec<ClientIntent>) {
        let rows = tree::rows(&self.tree_nav, &self.state);
        let Some(panel) = &mut self.tree_nav.open else { return };
        // The latest prompt on the line is the most common rewind target.
        let row = rows.iter().find(|r| Some(r.id) == panel.selected)
            .or_else(|| rows.iter().rev().find(|r| r.active && matches!(r.kind, NodeKind::User | NodeKind::Inject)))
            .or_else(|| rows.iter().find(|r| r.current))
            .or_else(|| rows.first());
        let Some(row) = row else {
            panel.preview = None;
            panel.pending_commit = None;
            self.tree_nav.previewing = None;
            return;
        };
        // Keep an off-path selection across the initial path-only paint.
        if panel.selected.is_some() && panel.selected != Some(row.id) && self.tree_nav.loading.is_some() {
            return;
        }
        if panel.selected.replace(row.id) != Some(row.id) {
            panel.pending_commit = None;
            panel.keep_selected_visible = true;
        }
        if row.steps > 0 {
            panel.preview = None;
            self.tree_nav.previewing = None;
            return;
        }
        let rev = self.state.active_branch().map(|b| b.rev);
        if row.current && !matches!(row.kind, NodeKind::User | NodeKind::Inject) {
            panel.preview = None;
            self.tree_nav.previewing = None;
        } else if panel.preview_rev == rev && panel.preview.as_ref().is_some_and(|p| p.target_node_id == row.id) {
            self.tree_nav.previewing = None;
        } else if !self.tree_nav.previewing.as_ref().is_some_and(|r| {
            Some(r.revision) == rev && matches!(r.kind, RequestKind::Preview { target, .. } if target == row.id)
        }) {
            self.tree_request(RequestKind::Preview { target: row.id, placement: row.placement() }, intents);
        }
    }

    fn tree_select(&mut self, id: i64, intents: &mut Vec<ClientIntent>) {
        let Some(panel) = &mut self.tree_nav.open else { return };
        if self.tree_nav.writing.is_some() { return; }
        if panel.selected != Some(id) { panel.pending_commit = None; }
        panel.selected = Some(id);
        panel.keep_selected_visible = true;
        panel.direct_rewind = false;
        panel.label = None;
        panel.touch_menu = false;
        panel.error = None;
        self.refresh_tree_selection(intents);
    }

    pub(crate) fn tree_input(&mut self, purpose: &str, text: String, intents: &mut Vec<ClientIntent>) {
        let Some(panel) = &mut self.tree_nav.open else { return };
        if purpose == "tree-label" {
            if self.tree_nav.writing.is_none() {
                panel.label = Some(text.chars().take(64).collect());
            }
        } else {
            panel.query = text;
            self.refresh_tree_selection(intents);
        }
    }

    pub(crate) fn tree_key(&mut self, key: &str, primary: bool, shift: bool, intents: &mut Vec<ClientIntent>) -> bool {
        let Some(panel) = self.tree_nav.open.as_mut() else { return false };
        if panel.label.is_some() {
            match key {
                "Escape" => { panel.label = None; panel.error = None; }
                "Enter" => {
                    if let (Some(target), Some(label), None) = (panel.selected, panel.label.clone(), &self.tree_nav.writing) {
                        self.tree_request(RequestKind::Label { target, label }, intents);
                    }
                }
                _ => return false,
            }
            return true;
        }
        if key == "Escape" {
            if panel.touch_menu { panel.touch_menu = false; }
            else if panel.query.is_empty() { self.close_tree(); }
            else { panel.query.clear(); self.refresh_tree_selection(intents); }
            return true;
        }
        let rows = tree::rows(&self.tree_nav, &self.state);
        let panel = self.tree_nav.open.as_mut().expect("tree is open");
        let index = rows.iter().position(|row| Some(row.id) == panel.selected).unwrap_or(0);
        let Some(row) = rows.get(index) else {
            if key == "Tab" { panel.filter = (panel.filter + if shift { 2 } else { 1 }) % 3; return true; }
            return false;
        };
        if row.steps > 0 && matches!(key, "Enter" | " " | "ArrowLeft" | "ArrowRight") {
            let open = panel.expanded_steps.contains(&row.turn);
            if key == "ArrowRight" && !open || key == "ArrowLeft" && open || matches!(key, "Enter" | " ") {
                if !panel.expanded_steps.remove(&row.turn) { panel.expanded_steps.insert(row.turn); }
            }
            return true;
        }
        let next = match key {
            "ArrowUp" => index.saturating_sub(1),
            "ArrowDown" => (index + 1).min(rows.len() - 1),
            "Home" => 0,
            "End" => rows.iter().position(|r| r.current).unwrap_or(rows.len() - 1),
            "ArrowLeft" | "ArrowRight" => {
                let right = key == "ArrowRight";
                if panel.query.is_empty() && panel.filter != 2 && let Some(line) = row.line
                    && (if right { panel.expanded.insert(line) } else { panel.expanded.remove(&line) })
                {
                    self.tree_select(if right { row.id } else { line }, intents);
                    return true;
                }
                if right {
                    (index + 1..rows.len()).find(|&i| rows[i].fork || rows[i].current || rows[i].branch.is_some()).unwrap_or(rows.len() - 1)
                } else {
                    (0..index).rev().find(|&i| rows[i].fork).unwrap_or(0)
                }
            }
            "Tab" => {
                panel.filter = (panel.filter + if shift { 2 } else { 1 }) % 3;
                self.refresh_tree_selection(intents);
                return true;
            }
            "Enter" => { self.commit_tree(primary, intents); return true; }
            " " if panel.query.is_empty() => {
                self.show_tree_details(row, intents);
                return true;
            }
            "l" | "L" if primary => {
                panel.pending_commit = None;
                panel.label = Some(row.label.clone().unwrap_or_default());
                panel.keep_selected_visible = true;
                return true;
            }
            _ => return false,
        };
        self.tree_select(rows[next].id, intents);
        true
    }

    fn show_tree_details(&mut self, row: &tree::Row, intents: &mut Vec<ClientIntent>) {
        if matches!(row.kind, NodeKind::Summary | NodeKind::Compaction) { return; }
        self.close_tree();
        if self.state.nodes.contains_key(&row.turn) {
            self.open_turn_detail(row.turn, (row.kind == NodeKind::ToolCall).then_some(row.id), intents);
        } else {
            self.open_tree_turn_detail(row.turn, row.tip, intents);
        }
    }

    pub(super) fn tree_action(&mut self, action: &str, payload: &str, intents: &mut Vec<ClientIntent>) -> bool {
        if !(action.starts_with("nav:") || action.starts_with("branch:") || action == "topbar:branch") {
            return false;
        }
        if !self.tree_allowed() { return true; }
        let id = payload.parse::<i64>().ok();
        match action {
            "branch:checkout" => if let Some(intent) = self.state.checkout_branch(payload) { intents.push(intent); },
            "nav:open" | "topbar:branch" => self.open_tree(None, false, intents),
            "nav:show" | "nav:fork" => self.open_tree(id, false, intents),
            "nav:close" => self.close_tree(),
            "nav:row" => if let Some(id) = id { self.tree_select(id, intents); },
            "nav:touch_menu" => if let Some(id) = id {
                self.tree_select(id, intents);
                if let Some(panel) = &mut self.tree_nav.open { panel.touch_menu = true; }
            },
            "nav:steps" => if let (Some(id), Some(panel)) = (id, &mut self.tree_nav.open) {
                if !panel.expanded_steps.remove(&id) { panel.expanded_steps.insert(id); }
            },
            "nav:toggle" => if let (Some(id), Some(panel)) = (id, &mut self.tree_nav.open) {
                if !panel.expanded.remove(&id) { panel.expanded.insert(id); }
                self.tree_select(id, intents);
            },
            "nav:filter" => if let (Some(index @ 0..=2), Some(panel)) = (id, &mut self.tree_nav.open) {
                panel.filter = index as usize;
                self.refresh_tree_selection(intents);
            },
            "nav:label" => { self.tree_key("l", true, false, intents); }
            "nav:details" => {
                if let Some(row) = tree::rows(&self.tree_nav, &self.state).iter().find(|r| Some(r.id) == id) {
                    self.show_tree_details(row, intents);
                }
            }
            "nav:retry" => {
                if let Some(panel) = &mut self.tree_nav.open {
                    panel.error = None;
                    panel.preview = None;
                    if std::mem::take(&mut panel.load_error) { self.tree_request(RequestKind::Load, intents); }
                    self.refresh_tree_selection(intents);
                }
            }
            "nav:restore" => if let Some(panel) = &mut self.tree_nav.open { panel.restore_files = !panel.restore_files; },
            "nav:summary" => {
                self.tree_nav.carry_summary = !self.tree_nav.carry_summary;
                intents.push(ClientIntent::SaveTreeSummary { enabled: self.tree_nav.carry_summary });
            }
            "nav:commit" => self.commit_tree(false, intents),
            "branch:next_sibling" | "branch:prev_sibling" => {
                if let Some((index, list)) = id.and_then(|turn| tree::siblings(&self.state, turn)) {
                    let offset = if action == "branch:next_sibling" { 1 } else { list.len() - 1 };
                    let target = list[(index + offset) % list.len()].leaf_node_id;
                    self.navigate_tree(target, TreeNavigatePlacement::After, false, false, false, Completion::Sibling, intents);
                }
            }
            "nav:undo" => {
                if let Some(undo) = self.tree_nav.undo.take()
                    && self.state.active_branch().is_some_and(|b| b.id == undo.branch && b.head_node_id == undo.head)
                {
                    let completion = if let Some(record) = undo.record {
                        if self.state.active_branch_path().iter().any(|node| node.id == record) {
                            self.tree_after_rollback = Some((undo.previous, TreeNavigatePlacement::After, false, false));
                            self.tree_undoing_files = true;
                            self.request_rollback_preflight(RollbackRequest::Undo { record }, Some(record), intents);
                            return true;
                        }
                        Completion::UndoReview { record }
                    } else {
                        Completion::Undo
                    };
                    self.navigate_tree(undo.previous, TreeNavigatePlacement::After, false, false, false, completion, intents);
                }
            }
            _ => {}
        }
        true
    }

    fn commit_tree(&mut self, fork: bool, intents: &mut Vec<ClientIntent>) {
        if self.tree_nav.writing.is_some() { return; }
        let running = self.run_busy();
        let rows = tree::rows(&self.tree_nav, &self.state);
        let Some(panel) = &mut self.tree_nav.open else { return };
        let Some(row) = rows.iter().find(|r| Some(r.id) == panel.selected) else { return };
        if row.current && row.kind != NodeKind::User && !fork {
            self.close_tree();
            return;
        }
        let Some(preview) = panel.preview.as_ref().filter(|p| {
            p.target_node_id == row.id && self.state.active_branch().is_some_and(|b| Some(b.rev) == panel.preview_rev)
        }) else {
            if self.tree_nav.previewing.is_some() {
                panel.pending_commit = Some(fork);
            } else if fork && row.current {
                self.navigate_tree(row.tip, TreeNavigatePlacement::After, true, false, false, Completion::Move, intents);
            } else {
                self.tree_action("nav:retry", "", intents);
            }
            return;
        };
        let restore = panel.restore_files && preview.restore_files > 0;
        let summary = self.tree_nav.carry_summary && preview.leaves_has_reply;
        if !running && restore && (preview.conflicted_files > 0 || preview.running_jobs > 0)
            && let Some(tip) = self.state.active_branch().and_then(|b| b.head_node_id)
        {
            let anchor = preview.lca_node_id;
            self.tree_after_rollback = Some((row.id, row.placement(), fork, summary));
            self.close_tree();
            self.request_rollback_preflight(RollbackRequest::Range { anchor, tip }, Some(row.turn), intents);
        } else {
            self.navigate_tree(row.id, row.placement(), fork, restore, summary, Completion::Move, intents);
        }
    }

    pub(super) fn navigate_tree(
        &mut self, target_node_id: i64, placement: TreeNavigatePlacement, fork: bool, restore_files: bool,
        summarize_abandoned: bool, completion: Completion, intents: &mut Vec<ClientIntent>,
    ) {
        if self.run_busy() || self.tree_nav.writing.is_some() || self.is_offline() { return; }
        let Some(branch) = self.state.active_branch() else { return };
        let navigation = TreeNavigateRequest {
            target_node_id, placement,
            mode: if fork { TreeNavigateMode::ForkBranch } else { TreeNavigateMode::RewindInPlace },
            branch_name: None, expected_rev: Some(branch.rev), restore_files, summarize_abandoned, summary_focus: None,
        };
        self.tree_request(RequestKind::Navigate { navigation, previous: branch.head_node_id, completion }, intents);
    }

    fn take_tree_request(&mut self, generation: u32) -> Option<Request> {
        [&mut self.tree_nav.loading, &mut self.tree_nav.previewing, &mut self.tree_nav.writing]
            .into_iter().find_map(|slot| slot.take_if(|r| r.generation == generation))
            .inspect(|request| {
                if matches!(request.kind, RequestKind::Navigate { .. }) { self.state.pending_summary_branch = None; }
            })
    }

    pub fn set_tree_summary(&mut self, enabled: bool) {
        self.tree_nav.carry_summary = enabled;
    }

    pub fn discard_pending_tree_write(&mut self) {
        if let Some(generation) = self.tree_nav.writing.as_ref().map(|req| req.generation) {
            self.discard_tree_request(generation);
        }
    }

    pub fn discard_tree_request(&mut self, generation: u32) -> bool {
        self.take_tree_request(generation).is_some()
    }

    pub fn finish_tree_request(&mut self, generation: u32, ok: bool, body: &str) -> bool {
        let Some(request) = self.take_tree_request(generation) else { return false };
        if !self.tree_allowed()
            || self.state.session.as_ref().is_none_or(|s| s.uid != request.session)
            || self.state.active_branch_id() != Some(&request.branch)
        {
            return false;
        }
        let mut intents = Vec::new();
        let load = matches!(request.kind, RequestKind::Load);
        if ok {
            match request.kind {
                RequestKind::Load => if let Ok(view) = serde_json::from_str::<SessionTreeView>(body)
                    && view.session_uid == request.session && view.active_branch == request.branch
                {
                    if view.tree_rev < self.state.tree_rev {
                        self.tree_request(RequestKind::Load, &mut intents);
                    } else {
                        self.tree_nav.cache = Some(view);
                        self.refresh_tree_selection(&mut intents);
                    }
                    self.frame_intents.extend(intents);
                    return false;
                },
                RequestKind::Preview { target, .. } => if let Ok(preview) = serde_json::from_str::<TreeNavigatePreview>(body)
                    && preview.target_node_id == target && let Some(panel) = &mut self.tree_nav.open
                    && panel.selected == Some(target)
                {
                    let current = self.state.active_branch().is_some_and(|b| b.rev == request.revision);
                    if !current {
                        self.refresh_tree_selection(&mut intents);
                    } else if panel.direct_rewind && preview.restore_files == 0 {
                        self.navigate_tree(target, TreeNavigatePlacement::Before, false, false, false, Completion::Move, &mut intents);
                        if self.tree_nav.writing.is_none() { self.close_tree(); }
                    } else {
                        panel.direct_rewind = false;
                        panel.preview = Some(preview);
                        panel.preview_rev = Some(request.revision);
                        if let Some(fork) = panel.pending_commit.take() {
                            self.commit_tree(fork, &mut intents);
                        }
                    }
                    self.frame_intents.extend(intents);
                    return false;
                },
                RequestKind::Label { .. } => {
                    if let Some(panel) = &mut self.tree_nav.open { panel.label = None; panel.error = None; }
                    self.tree_request(RequestKind::Load, &mut intents);
                    self.frame_intents.extend(intents);
                    return false;
                }
                RequestKind::Navigate { navigation, previous, completion } => if let Ok(response) = serde_json::from_str::<NavigationResponse>(body)
                    && response.snapshot.addr.session == request.session && response.snapshot.addr.branch == response.navigation.branch_id
                {
                    self.finish_tree_navigation(navigation, previous, completion, response);
                    return true;
                },
            }
        }
        let message = serde_json::from_str::<Value>(body).ok()
            .and_then(|v| v["message"].as_str().map(str::to_owned))
            .unwrap_or_else(|| if load {
                "Could not load the tree".to_owned()
            } else { "Could not complete the tree request".to_owned() });
        if let Some(panel) = &mut self.tree_nav.open {
            if !load { panel.pending_commit = None; }
            panel.direct_rewind = false;
            panel.load_error = load;
            panel.error = Some(message);
        } else {
            self.state.toast = Some(ToastMessage { text: message, tone: ToastTone::Danger });
        }
        false
    }

    fn finish_tree_navigation(&mut self, request: TreeNavigateRequest, previous: Option<i64>, completion: Completion, response: NavigationResponse) {
        let NavigationResponse { navigation, snapshot } = response;
        let previous = previous.filter(|head| Some(*head) != navigation.head_node_id);
        let switched = self.tree_nav.open.as_ref().and_then(|p| p.preview.as_ref())
            .map_or(request.placement == TreeNavigatePlacement::After, |p| p.joins_other_line);
        let (record, files) = match completion {
            Completion::Restore { record, files } => (Some(record), files),
            _ => (navigation.rollback_node_id, self.tree_nav.open.as_ref().and_then(|p| p.preview.as_ref()).map_or(0, |p| p.restore_files)),
        };
        let sid = snapshot.addr.session.clone();
        let bid = navigation.branch_id.clone();
        self.close_tree();
        self.tree_nav.cache = None;
        if let Some(run) = navigation.summary_run_id {
            self.state.remember_run_turn_key(run, crate::state::BRANCH_SUMMARY_TURN_KEY.to_owned());
        }
        self.load_path_snapshot(snapshot);
        self.transcript_scroll.follow_tail = true;
        let attachments = navigation.prefill_blobs.into_iter().map(|blob| DraftAttachment {
            id: format!("rewind-{}", blob.recipe_hash), name: blob.slot, mime: blob.mime, byte_len: blob.byte_len,
            state: AttachmentUploadState::Ready { recipe_hash: blob.recipe_hash }, size: blob.image_size, preview: None,
        }).collect();
        if let Some(prompt) = navigation.prefill_prompt.filter(|_| request.placement == TreeNavigatePlacement::Before) {
            self.composer.seed_branch_draft(&sid, &bid, prompt, attachments);
            self.frame_intents.push(ClientIntent::FocusComposer);
        } else if completion != Completion::Sibling {
            self.composer.clear_branch_draft(&sid, &bid);
        }
        if let Completion::UndoReview { record } = completion {
            let mut intents = Vec::new();
            self.request_rollback_preflight(RollbackRequest::Undo { record }, Some(record), &mut intents);
            self.frame_intents.extend(intents);
            return;
        }
        let previous = previous.filter(|_| completion != Completion::Undo);
        self.tree_nav.undo = previous.map(|previous| TreeUndo { branch: bid, previous, head: navigation.head_node_id, record });
        self.undo_toast = previous.map(|_| UndoToast {
            text: if record.is_some() && files > 0 {
                format!("Rewound {files} {}", if files == 1 { "file" } else { "files" })
            } else if switched { "Switched".to_owned() } else { "Rewound".to_owned() },
            action_label: "Undo".to_owned(), action: "nav:undo".to_owned(), payload: String::new(),
            until_ms: self.now_ms.saturating_add(UNDO_TOAST_MS), tone: ToastTone::Success,
        });
    }
}
