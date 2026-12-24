use super::*;
use crate::bridge::turn_detail;
use crate::inspector::RightStageMode;

impl VfWebApp {
    pub(crate) fn turn_detail_state(&self) -> Option<&crate::state::ClientState> {
        match &self.right_stage {
            RightStageMode::TurnDetail { member_session: Some(uid), .. } => {
                if self.team.as_ref().is_some_and(|team| team.snapshot.lead == *uid) {
                    Some(&self.state)
                } else {
                    self.peek_stream.as_deref().filter(|state| state.matches_session(uid))
                }
            }
            RightStageMode::TurnDetail { member_session: None, .. } => Some(&self.state),
            _ => None,
        }
    }

    pub(crate) fn close_turn_detail(&mut self) -> bool {
        let member = match &self.right_stage {
            RightStageMode::TurnDetail { member_session, .. } => member_session.clone(),
            _ => return false,
        };
        if let Some(uid) = member {
            self.team_selected_member = Some(uid);
            self.right_stage = RightStageMode::Team;
        } else {
            self.right_stage = RightStageMode::Details;
        }
        self.turn_detail.reset();
        self.clear_text_selection();
        true
    }

    pub(super) fn open_turn_detail(&mut self, turn: i64, step: Option<i64>, intents: &mut Vec<ClientIntent>) {
        if self.address_loading {
            return;
        }
        if self.team.is_some() {
            if let Some(uid) = self.active_member_peek().map(str::to_owned) {
                self.open_member_turn_detail(&uid, turn, step, intents);
            }
            return;
        }
        let Some(turn) = self.state.path_to_node(turn).into_iter().rev().find(|node| turn_detail::is_turn_start(node)).map(|node| node.id)
        else {
            return;
        };
        self.present_turn_detail(turn, None, None, step, intents);
    }

    pub(super) fn open_member_turn_detail(
        &mut self,
        member_session: &str,
        turn: i64,
        step: Option<i64>,
        intents: &mut Vec<ClientIntent>,
    ) {
        if self.address_loading || self.team.is_none() {
            return;
        }
        let is_lead = self.team.as_ref().is_some_and(|team| team.snapshot.lead == member_session);
        let state = if is_lead {
            Some(&self.state)
        } else {
            self.peek_stream.as_deref().filter(|s| s.matches_session(member_session))
        };
        let Some(state) = state else { return };
        let Some(turn) = state
            .path_to_node(turn)
            .into_iter()
            .rev()
            .find(|node| turn_detail::is_turn_start(node))
            .map(|node| node.id)
        else {
            return;
        };
        self.team_selected_member = Some(member_session.to_owned());
        self.present_turn_detail(turn, Some(member_session.to_owned()), None, step, intents);
    }

    pub(super) fn open_tree_turn_detail(&mut self, turn: i64, tip: i64, intents: &mut Vec<ClientIntent>) {
        self.present_turn_detail(turn, None, Some(tip), None, intents);
    }

    fn present_turn_detail(
        &mut self,
        turn: i64,
        member_session: Option<String>,
        tip: Option<i64>,
        step: Option<i64>,
        intents: &mut Vec<ClientIntent>,
    ) {
        let next = RightStageMode::TurnDetail { turn, member_session };
        if self.right_stage != next || self.turn_detail.tree_tip != tip {
            self.right_stage = next;
            self.turn_detail.reset();
            self.turn_detail.tree_tip = tip;
            self.clear_text_selection();
        }
        if matches!(self.right_stage, RightStageMode::TurnDetail { member_session: None, .. }) {
            self.set_focused_node(Some(turn));
        }
        if let Some(step) = step {
            self.turn_detail.expanded.insert(step);
            self.turn_detail.focused = Some(step);
            self.turn_detail.locate = Some(step.to_string());
        }
        self.panels.drawer_left_open = false;
        intents.push(ClientIntent::BlurComposer);
    }

    pub(super) fn open_focused_turn_detail(&mut self, intents: &mut Vec<ClientIntent>) -> bool {
        let Some(node) = self.focused_node_id else { return false };
        let Some(turn) = self
            .state
            .active_branch_path()
            .into_iter()
            .take_while(|n| n.id <= node)
            .filter(|n| turn_detail::is_turn_start(n))
            .last()
            .map(|n| n.id)
        else {
            return false;
        };
        self.open_turn_detail(turn, (node != turn).then_some(node), intents);
        self.turn_detail_target().is_some()
    }

    pub(super) fn turn_detail_key(&mut self, key: &str, intents: &mut Vec<ClientIntent>) -> bool {
        if key.eq_ignore_ascii_case("i") {
            return self.open_focused_turn_detail(intents);
        }
        let handled = self.turn_detail_target().is_some() && matches!(key, "j" | "k" | "Enter" | "e" | "c");
        if handled {
            self.detail_action("detail:key", key, intents);
        }
        handled
    }

    pub(super) fn detail_action(&mut self, action: &str, payload: &str, intents: &mut Vec<ClientIntent>) {
        if action == "turn:details" {
            let (turn, step) = payload.split_once(':').unwrap_or((payload, ""));
            if let Ok(turn) = turn.parse() {
                self.open_turn_detail(turn, step.parse().ok(), intents);
            }
            return;
        }
        let Some((turn, live)) = self.turn_detail_target() else { return };
        let id = payload.parse::<i64>();
        let ui = &mut self.turn_detail;
        match action {
            "detail:back" => {
                self.close_turn_detail();
            }
            "detail:menu" => ui.menu = !ui.menu,
            "detail:prompt" => ui.prompt_open = true,
            "detail:retry" => ui.failed = false,
            "detail:raw" => {
                if let Ok(node) = id {
                    ui.request_raw(node);
                }
            }
            "detail:file" => {
                if !ui.files.remove(payload) {
                    ui.files.insert(payload.to_owned());
                }
            }
            "detail:file_jump" => {
                ui.files.insert(payload.to_owned());
                ui.locate = Some(format!("file:{payload}"));
            }
            "detail:step" => {
                if let Ok(step) = id {
                    ui.focused = Some(step);
                    if !ui.expanded.remove(&step) {
                        ui.expanded.insert(step);
                    }
                }
            }
            "detail:copy" => {
                if let Some(state) = self.turn_detail_state() {
                    let nodes = turn_detail::turn_nodes(state, turn);
                    let reply: String = nodes
                        .iter()
                        .filter(|n| n.kind == vf_harness_proto::tree::NodeKind::Assistant && !n.body.trim().is_empty())
                        .map(|n| n.body.as_str())
                        .collect::<Vec<_>>()
                        .join("\n\n");
                    let text = if reply.is_empty() {
                        let labels = self.team_member_labels();
                        nodes
                            .first()
                            .map(|first| turn_detail::display_prompt(&first.body, Some(first), labels.as_ref()).into_owned())
                            .unwrap_or_default()
                    } else {
                        reply
                    };
                    if !text.is_empty() {
                        intents.push(ClientIntent::CopyText { text });
                        self.turn_detail.copied_at = Some(self.now_ms);
                    }
                }
            }
            "detail:all" | "detail:copy_well" | "detail:key" => {
                let Some(state) = self.turn_detail_state() else { return };
                let nodes = turn_detail::turn_nodes(state, turn);
                let detail = nodes.last().and_then(|tip| self.turn_detail.detail(&tip.session_uid, turn, tip.id)).cloned();
                let preview = detail.is_none().then(|| turn_detail::preview(state, &nodes, live)).flatten();
                let Some(view) = detail.as_ref().map(|d| &d.wire).or(preview.as_ref()) else { return };
                let stopped = turn_detail::stopped_calls(state, &nodes);
                if let Some(text) = crate::turn_detail::interact(&mut self.turn_detail, view, &stopped, action, payload) {
                    intents.push(ClientIntent::CopyText { text });
                }
            }
            _ => {}
        }
    }

    pub(crate) fn settle_turn_detail_draw(&mut self, scene: &mut vf_gpui::scene::SceneBuilder, pal: &crate::tokens::Palette2026) {
        let Some(draw) = &self.right_stage_metrics.turn_draw else { return };
        let bounds = draw.bounds;
        let ui = &mut self.turn_detail;
        let scroll = ui
            .locate
            .take()
            .and_then(|id| {
                draw.positions
                    .get(&id)
                    .copied()
                    .map(|y| (y - if self.modality.coarse_pointer { 44.0 } else { 28.0 }).max(0.0))
            })
            .or_else(|| ui.anchor.take().and_then(|(id, offset)| draw.positions.get(&id).map(|y| y - offset)))
            .unwrap_or(ui.scroll)
            .clamp(0.0, self.right_stage_metrics.max_scroll_y);
        ui.anchor = None;
        self.needs_rerender |= (ui.scroll - scroll).abs() > 0.5;
        ui.scroll = scroll;
        let blocks_selection = SurfaceId::ALL.iter().any(|&surface| {
            surface != SurfaceId::ContextMenu && surface.spec().blocks_drawer_keys && surface.is_open(self)
        });
        if self.has_modal_overlay() || blocks_selection || self.current_panes().rail_overlay() {
            scene.take_selectable_text();
            self.detail_selection_bounds = Rect::default();
            self.detail_selection.set_spans(Vec::new());
            return;
        }
        self.detail_selection_bounds = bounds;
        self.detail_selection.set_spans(scene.take_selectable_text());
        if self.detail_selection.is_dragging() {
            self.extend_text_selection();
        }
        let measure = crate::browser_measure::LiveMeasurer::new(&self.measurer);
        scene.push_clip(bounds);
        for rect in self.detail_selection.highlight_rects(&measure) {
            scene.fill_rect(rect, pal.selection_wash, 0.0);
        }
        scene.pop_clip();
    }
}
