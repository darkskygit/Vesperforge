//! Prompt history on `↑` and `↓`, and the drafts kept in browser storage.

use super::*;
use crate::draft_store::{DraftKey, Writes};

/// An arrow key in the composer: edit a queued item, or show a history item (empty past the newest).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Recall { EditQueued(String), Show(Option<usize>) }

impl VfWebApp {
    fn draft_key(&self) -> Option<DraftKey> {
        match self.active_team_draft_key() {
            Some(tkey) => Some((tkey, "main".to_owned())),
            None => Some((self.state.session.as_ref()?.uid.clone(), self.state.active_branch_id()?.to_owned())),
        }
    }

    /// Your own prompts on this branch path, or your own posts in a team, newest first, with
    /// repeats in a row counted once.
    pub(crate) fn prompt_history(&self) -> Vec<String> {
        let mut items: Vec<String> = match &self.team {
            Some(team) => {
                let posted = team.snapshot.main.iter().filter_map(|entry| match entry {
                    team::TeamMainEntry::Post(post) => Some(post),
                    _ => None,
                });
                let pending = team.pending_posts.iter().map(|(_, p)| p).filter(|p| p.message <= 0);
                posted.chain(pending)
                    .filter(|p| p.from.is_none() && p.from_team.is_none() && p.kind.is_none() && p.selected_ids.is_empty())
                    .map(|p| p.body.clone()).collect()
            }
            None => self.state.active_branch_path().into_iter()
                .filter(|n| crate::bridge::typed_prompt(n)).map(|n| n.body.clone()).collect(),
        };
        items.retain(|t| !t.is_empty());
        items.dedup();
        items.reverse();
        items
    }

    /// The arrow key step, or `None` to leave the key to the text area. `modified` covers IME
    /// composition and every modifier key. `inner` (a selection or a caret off the edge line)
    /// leaves the key to the text area while stepping through history.
    pub(crate) fn recall_step(&self, key: &str, modified: bool, inner: bool) -> Option<Recall> {
        let up = key == "ArrowUp";
        if !up && key != "ArrowDown" || modified || self.composer.is_composing || self.composer.slash_menu_open || self.mention_open
            || self.composer.deny_and_steer_focused || self.fold.pause_focus.is_some() || self.ask_other_active
            || self.plan_revising || self.team.as_ref().is_some_and(|t| t.question_focus.is_some())
        {
            return None;
        }
        let (sid, bid) = self.draft_key()?;
        let draft = self.composer.draft_for(&sid, &bid);
        if draft.editing_queue_id.is_some() || draft.editing_fork.is_some() {
            return None;
        }
        if draft.text.is_empty() {
            return match draft.queued.last() {
                _ if !up => None,
                Some(item) => Some(Recall::EditQueued(item.id.clone())),
                None => (!self.prompt_history().is_empty()).then_some(Recall::Show(Some(0))),
            };
        }
        let index = self.recall.as_ref().filter(|(s, b, _)| *s == sid && *b == bid && !inner)?.2;
        let history = self.prompt_history();
        (history.get(index) == Some(&draft.text))
            .then(|| Recall::Show(if up { Some((index + 1).min(history.len() - 1)) } else { index.checked_sub(1) }))
    }

    pub(super) fn apply_recall(&mut self, step: Recall, intents: &mut Vec<ClientIntent>) {
        let Some((sid, bid)) = self.draft_key() else { return };
        match step {
            Recall::EditQueued(id) => _ = self.composer.edit_queued(&sid, &bid, &id),
            Recall::Show(index) => {
                let text = index.and_then(|i| self.prompt_history().into_iter().nth(i)).unwrap_or_default();
                self.composer.set_draft_text(&sid, &bid, text);
                self.recall = index.map(|i| (sid, bid, i));
                intents.push(ClientIntent::FocusComposerAtEnd);
            }
        }
    }

    /// Drops a loaded draft equal to the last prompt of its branch, since that send went through,
    /// then notes every draft.
    pub(super) fn reconcile_loaded_draft(&mut self) {
        let view = self.draft_key().filter(|_| !self.address_loading);
        if let Some((sid, bid)) = view.as_ref().filter(|key| self.draft_store.unchecked.remove(*key))
            && self.prompt_history().first() == Some(&self.composer.draft_for(sid, bid).text)
        {
            self.composer.set_draft_text(sid, bid, String::new());
        }
        if view.is_some() && view != self.draft_view {
            self.draft_view = view;
            self.draft_store.poke(self.now_ms);
        }
    }

    fn sync_drafts(&mut self) {
        self.reconcile_loaded_draft();
        self.draft_store.observe(self.composer.drafts.iter().map(|(k, d)| (k, d.text.as_str())), self.now_ms);
    }

    /// Reads the stored `(key, value)` pairs before the first frame. A draft already in memory wins.
    pub fn load_drafts(&mut self, entries: Vec<(String, String)>) -> Writes {
        for ((sid, bid), text) in self.draft_store.load(entries, self.local_clock_ms) {
            if self.composer.draft_for(&sid, &bid).text.is_empty() {
                self.composer.set_draft_text(&sid, &bid, text);
            }
        }
        self.composer.slash_completed();
        self.take_draft_writes(false)
    }

    pub fn take_draft_writes(&mut self, force: bool) -> Writes {
        self.sync_drafts();
        let mut store = std::mem::take(&mut self.draft_store);
        // An empty draft keeps its stored text until the server confirms the send.
        let writes = store.take(force, self.now_ms, self.local_clock_ms, |(sid, bid)| match &self.team {
            Some(team) if *sid == format!("team:{}", team.snapshot.team) => {
                team.pending_posts.iter().any(|(_, p)| p.message <= 0)
            }
            _ => self.composer.has_pending_send_for(sid, bid)
                || self.team_create.as_ref().is_some_and(|create| create.session == *sid && bid == "main"),
        });
        self.draft_store = store;
        writes
    }
}
