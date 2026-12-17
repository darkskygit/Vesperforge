use serde_json::Value;
use vf_gpui::theme::ThemeMode;
use vf_harness_proto::events::{ActionResponse, Envelope};
use wasm_bindgen::prelude::*;

use crate::app::{UiEvent, VfWebApp};
use crate::state::{ClientIntent, ConnectionStatus, PathSnapshot, SessionSnapshot, ToastMessage, ToastTone, UnavailableTarget};

/// Wasm-exported client facade bridging browser events and Canvas/DOM rendering.
#[wasm_bindgen]
pub struct WasmClient {
    app: VfWebApp,
}

#[wasm_bindgen]
impl WasmClient {
    #[wasm_bindgen(constructor)]
    pub fn new(dark_mode: bool, safe_mode: bool) -> Self {
        let mode = if dark_mode {
            ThemeMode::Dark
        } else {
            ThemeMode::Light
        };
        Self {
            app: VfWebApp::new(mode, safe_mode),
        }
    }

    pub fn set_dark_mode(&mut self, dark_mode: bool) {
        self.app.set_theme_mode(if dark_mode {
            ThemeMode::Dark
        } else {
            ThemeMode::Light
        });
    }

    pub fn set_now_ms(&mut self, now_ms: f64) {
        let clamped = if now_ms.is_finite() && now_ms > 0.0 {
            now_ms as u64
        } else {
            0
        };
        self.app.set_now_ms(clamped);
    }

    pub fn set_reduced_motion(&mut self, reduced: bool) {
        self.app.set_reduced_motion(reduced);
    }

    pub fn set_op_prefix(&mut self, prefix: &str) {
        self.app.state.set_op_prefix(prefix);
    }

    pub fn set_control_is_mod(&mut self, enabled: bool) {
        self.app.key_router.set_control_is_mod(enabled);
        self.app.state.control_is_mod = enabled;
    }

    pub fn begin_address_load(&mut self) {
        self.app.begin_address_load();
        self.app.state.connection = ConnectionStatus::LoadingHistory;
    }

    pub fn load_snapshot_json(&mut self, raw: &str) -> Result<(), JsValue> {
        let val: Value = serde_json::from_str(raw)
            .map_err(|err| JsValue::from_str(&format!("invalid snapshot: {err}")))?;
        if val.get("addr").is_some() {
            let snap: PathSnapshot = serde_json::from_value(val)
                .map_err(|err| JsValue::from_str(&format!("invalid path snapshot: {err}")))?;
            self.app.load_path_snapshot(snap);
        } else {
            let snap: SessionSnapshot = serde_json::from_value(val)
                .map_err(|err| JsValue::from_str(&format!("invalid snapshot: {err}")))?;
            self.app.load_snapshot(snap);
        }
        Ok(())
    }

    pub fn ingest_event_json(&mut self, raw: &str) -> Result<u32, JsValue> {
        let env: Envelope = serde_json::from_str(raw)
            .map_err(|err| JsValue::from_str(&format!("invalid server event: {err}")))?;
        if self.app.team.as_ref().is_some_and(|team| env.addr.session != team.snapshot.lead || env.addr.branch != "main") {
            return Ok(0);
        }
        Ok(self.app.ingest_wire_event(env))
    }

    pub fn invalidate_text_measurements(&mut self) {
        crate::browser_measure::invalidate();
        self.app.snap_motion();
        self.app.force_full_frame = true;
    }

    pub fn set_input_modality(&mut self, coarse_pointer: bool, can_hover: bool) -> bool {
        self.app.set_input_modality(crate::state::InputModality { coarse_pointer, can_hover })
    }

    pub fn pointer_changed(&self) -> bool {
        self.app.pointer_changed
    }

    pub fn service_hidden_page_json(&mut self) -> Result<String, JsValue> {
        let intents = std::mem::take(&mut self.app.frame_intents);
        Ok(serde_json::json!({
            "title": self.app.page_title(self.app.current_title_string()),
            "away": self.app.away_mark(),
            "intents": self.project_intents(&intents)?,
        }).to_string())
    }

    pub fn settle_compose_new_session(&mut self, text: String, submit: bool) -> Result<String, JsValue> {
        let intents = self.app.settle_compose_new_session(text, submit);
        self.project_intents(&intents).and_then(|intents| serde_json::to_string(&intents).map_err(|err| JsValue::from_str(&err.to_string())))
    }


    /// Multiplies every type step except the host islands, after the theme override clamp, so
    /// layout, wrapping and hit regions follow a larger reading size. Returns the scale in effect,
    /// clamped to `vf_gpui::theme::FONT_SCALE_RANGE`.
    pub fn set_font_scale(&mut self, scale: f32) -> f32 {
        let previous = self.app.theme.geometry().text_base;
        let applied = self.app.theme.set_font_scale(scale);
        if self.app.theme.geometry().text_base != previous {
            self.invalidate_text_measurements();
        }
        applied
    }

    pub fn dispatch_ui_event_json(&mut self, raw: &str) -> Result<String, JsValue> {
        let event: UiEvent = serde_json::from_str(raw)
            .map_err(|err| JsValue::from_str(&format!("invalid ui event: {err}")))?;
        let intents = self.app.dispatch_ui_event(event);
        serde_json::to_string(&self.project_intents(&intents)?)
            .map_err(|err| JsValue::from_str(&format!("serialize intents: {err}")))
    }

    pub fn try_key_shortcut_json(&mut self, raw: &str) -> Result<String, JsValue> {
        let req: ShortcutInput = serde_json::from_str(raw)
            .map_err(|err| JsValue::from_str(&format!("invalid shortcut event: {err}")))?;
        let sid = self.active_session_uid();
        let bid = self
            .app
            .state
            .active_branch_id()
            .unwrap_or("main")
            .to_owned();
        let (handled, intents) = self.app.route_key_down_with_input_policy(
            req.mod_primary,
            req.ctrl,
            req.alt,
            req.shift,
            req.key,
            req.repeat,
            req.prefer_text,
            &sid,
            &bid,
        );
        serde_json::to_string(&serde_json::json!({
            "handled": handled,
            "intents": self.project_intents(&intents)?,
        }))
        .map_err(|err| JsValue::from_str(&format!("serialize shortcut result: {err}")))
    }

    pub fn render_frame_json(
        &mut self,
        width: f32,
        height: f32,
        dpr: f32,
    ) -> Result<String, JsValue> {
        let mut frame = self.app.render_frame(width, height, dpr);
        if frame.content_unchanged {
            frame.scene.commands.clear();
        }
        if frame.overlay_unchanged {
            frame.scene.overlay.clear();
            frame.scrim = None;
            frame.glass_plates.clear();
        }
        serde_json::to_string(&frame)
            .map_err(|err| JsValue::from_str(&format!("serialize frame: {err}")))
    }

    pub fn discard_tree_request(&mut self, generation: u32) -> bool {
        self.app.discard_tree_request(generation)
    }

    pub fn finish_tree_request(&mut self, generation: u32, ok: bool, body: &str) -> bool {
        self.app.finish_tree_request(generation, ok, body)
    }

    pub fn set_tree_summary(&mut self, enabled: bool) {
        self.app.tree_nav.carry_summary = enabled;
    }

    pub fn tree_undo_available(&self) -> bool {
        self.app.tree_undo_available()
    }

    pub fn take_turn_detail_request(&mut self) -> Option<String> {
        let request = self.app.take_turn_detail_request()?;
        serde_json::to_string(&request).ok()
    }

    pub fn turn_detail_is_current(&self, generation: u32) -> bool {
        self.app.turn_detail_is_current(generation)
    }

    pub fn discard_turn_detail_request(&mut self, generation: u32) -> bool {
        self.app.discard_turn_detail_request(generation)
    }

    pub fn finish_turn_detail_request(&mut self, generation: u32, ok: bool, body: String) {
        self.app.finish_turn_detail_request(generation, ok, body);
    }

    pub fn set_connection_connected(&mut self) -> bool {
        self.app.plugin_offline_since_ms = None;
        if matches!(self.app.state.connection, crate::state::ConnectionStatus::Connected) {
            return false;
        }
        if matches!(self.app.state.connection, crate::state::ConnectionStatus::Reconnecting { .. }) {
            self.app.snap_surface_motion();
        }
        self.app.state.connection = crate::state::ConnectionStatus::Connected;
        true
    }

    pub fn set_connection_reconnecting(&mut self, retry_in_s: u32) {
        if matches!(self.app.state.connection, crate::state::ConnectionStatus::Connected) || self.app.plugin_offline_since_ms.is_none() {
            self.app.plugin_offline_since_ms = Some(self.app.local_clock_ms);
        }
        self.app.snap_surface_motion();
        self.app.state.connection = crate::state::ConnectionStatus::Reconnecting { retry_in_s };
    }

    pub fn set_connection_auth_required(&mut self) {
        self.app.clear_global_settings();
        self.fail_connection(ConnectionStatus::AuthRequired);
    }

    pub fn set_connection_unavailable(&mut self, team: bool) {
        self.fail_connection(ConnectionStatus::Unavailable {
            target: if team { UnavailableTarget::Team } else { UnavailableTarget::Session },
        });
        self.app.sessions.stale = true;
    }

    pub fn set_connection_error(&mut self, message: &str) {
        self.fail_connection(ConnectionStatus::Error { message: message.to_owned() });
    }

    fn fail_connection(&mut self, status: ConnectionStatus) {
        if matches!(self.app.state.connection, ConnectionStatus::Connected) || self.app.plugin_offline_since_ms.is_none() {
            self.app.plugin_offline_since_ms = Some(self.app.local_clock_ms);
        }
        self.app.snap_surface_motion();
        self.app.fail_turn_detail_request();
        if let Some(request) = &self.app.tree_nav.writing { self.app.discard_tree_request(request.generation); }
        self.app.close_tree();
        self.app.state.fence_stream(status);
    }

    pub fn push_toast(&mut self, message: &str) {
        self.app.state.toast_action = None;
        self.app.state.toast = Some(ToastMessage {
            text: message.to_owned(),
            tone: ToastTone::Danger,
        });
    }

    /// Change log cursor as a JS number. A `u64` export would reach JS as a `BigInt`.
    pub fn last_seq(&self) -> f64 {
        self.app.state.last_seq as f64
    }

    pub fn load_team_snapshot_json(&mut self, raw: &str) -> Result<(), JsValue> {
        let snap: crate::app::team::TeamSnapshot = serde_json::from_str(raw)
            .map_err(|err| JsValue::from_str(&format!("invalid team snapshot: {err}")))?;
        self.app.load_team_snapshot(snap);
        Ok(())
    }

    pub fn ingest_team_event_json(&mut self, raw: &str) -> Result<u32, JsValue> {
        let ev: crate::app::team::TeamEvent = serde_json::from_str(raw)
            .map_err(|err| JsValue::from_str(&format!("invalid team event: {err}")))?;
        Ok(self.app.ingest_team_event(ev))
    }

    pub fn active_team_id(&self) -> Option<f64> {
        self.app.active_team_id().map(|id| id as f64)
    }

    pub fn activate_team_launchpad(&mut self, session: &str) -> bool {
        self.app.activate_team_launchpad(session)
    }

    pub fn team_text_only(&self) -> bool {
        self.app.team_preset().is_some()
    }

    pub fn fail_team_create(&mut self, op: &str, message: &str) {
        self.app.fail_team_create(op, message);
    }

    pub fn settle_team_post(&mut self, team_id: f64, op: &str, committed: Option<f64>, message: Option<String>) {
        self.app.settle_team_post(team_id as i64, op, committed.map(|id| id as i64), message);
    }

    pub fn settle_team_retire(&mut self, team_id: f64, session: &str, message: Option<String>) {
        self.app.settle_team_retire(team_id as i64, session, message);
    }

    pub fn set_team_activity_open(&mut self, team_id: f64, open: bool) {
        if let Some(team) = self.app.team.as_mut().filter(|team| team.snapshot.team == team_id as i64) {
            team.activity_open = open;
        }
    }

    pub fn check_archive_team_json(&mut self, snapshot: &str, revision: f64) -> Result<String, JsValue> {
        let snapshot = serde_json::from_str(snapshot)
            .map_err(|err| JsValue::from_str(&format!("invalid team snapshot: {err}")))?;
        let intents = self.app.request_archive_team(snapshot, revision as u64);
        serde_json::to_string(&intents).map_err(|err| JsValue::from_str(&err.to_string()))
    }

    pub fn report_team_error(&mut self, message: &str) {
        self.app.team_error(message);
    }

    pub fn team_last_seq(&self) -> f64 {
        self.app.team_last_seq() as f64
    }

    pub fn set_team_member_patch(&mut self, team_id: f64, session_uid: &str, ok: bool, body: &str) {
        self.app
            .set_team_member_patch(team_id as i64, session_uid, ok, body);
    }

    pub fn set_session_diff_json(&mut self, session_uid: &str, raw: &str) -> Result<(), JsValue> {
        let diff: vf_harness_proto::workspace::GitDiffView = serde_json::from_str(raw)
            .map_err(|err| JsValue::from_str(&format!("invalid diff: {err}")))?;
        self.app.set_session_diff(session_uid, diff);
        Ok(())
    }

    pub fn set_worktree_info_json(
        &mut self,
        session_uid: &str,
        raw: Option<String>,
    ) -> Result<(), JsValue> {
        let info = match raw {
            Some(text) if !text.trim().is_empty() => Some(
                serde_json::from_str::<vf_harness_proto::workspace::WorktreeInfo>(&text)
                    .map_err(|err| JsValue::from_str(&format!("invalid worktree info: {err}")))?,
            ),
            _ => None,
        };
        self.app.set_worktree_info(session_uid, info);
        Ok(())
    }

    pub fn handle_apply_patch_result_json(
        &mut self,
        target_kind: &str,
        target_id: &str,
        ok: bool,
        dry_run: bool,
        raw: &str,
    ) -> Result<String, JsValue> {
        let res: vf_harness_proto::workspace::ApplyPatchResult =
            serde_json::from_str(raw).unwrap_or_else(|_| {
                let message = serde_json::from_str::<Value>(raw)
                    .ok()
                    .and_then(|v| v.get("message").and_then(Value::as_str).map(ToOwned::to_owned))
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| {
                        let t = raw.trim();
                        if t.is_empty() {
                            "Apply failed.".to_owned()
                        } else {
                            t.to_owned()
                        }
                    });
                vf_harness_proto::workspace::ApplyPatchResult {
                    applied: false,
                    dry_run,
                    files: Vec::new(),
                    conflicts: Vec::new(),
                    message,
                }
            });
        let mut intents = Vec::new();
        self.app
            .handle_apply_patch_result(target_kind, target_id, ok, res, &mut intents);
        serde_json::to_string(&self.project_intents(&intents)?)
            .map_err(|err| JsValue::from_str(&format!("serialize intents: {err}")))
    }

    pub fn handle_revert_diff_result_json(
        &mut self,
        session_uid: &str,
        ok: bool,
        status: u16,
        raw: &str,
    ) -> Result<String, JsValue> {
        let mut intents = Vec::new();
        self.app
            .handle_revert_diff_result(session_uid, ok, status, raw, &mut intents);
        serde_json::to_string(&self.project_intents(&intents)?)
            .map_err(|err| JsValue::from_str(&format!("serialize intents: {err}")))
    }

    /// The answer of a review request: `kind` is `start`, `cancel`, `finding` or `fetch`,
    /// `status` is `0` when the server could not be reached and `seq` is the number of the
    /// finding change a `finding` answer settles.
    pub fn handle_review_reply_json(
        &mut self,
        kind: &str,
        session_uid: &str,
        branch_id: &str,
        ok: bool,
        status: u16,
        raw: &str,
        seq: f64,
    ) -> Result<String, JsValue> {
        let reply = crate::app::ReviewReply::parse(kind)
            .ok_or_else(|| JsValue::from_str(&format!("unknown review reply: {kind}")))?;
        let mut intents = Vec::new();
        // A finding change number reaches JS as a plain number.
        let seq = if seq.is_finite() && seq >= 0.0 { seq as u64 } else { 0 };
        self.app
            .handle_review_reply(reply, session_uid, branch_id, ok, status, raw, seq, &mut intents);
        serde_json::to_string(&self.project_intents(&intents)?)
            .map_err(|err| JsValue::from_str(&format!("serialize intents: {err}")))
    }

    pub fn handle_undo_diff_revert_result_json(
        &mut self,
        session_uid: &str,
        ok: bool,
        status: u16,
        raw: &str,
    ) -> Result<String, JsValue> {
        let mut intents = Vec::new();
        self.app
            .handle_undo_diff_revert_result(session_uid, ok, status, raw, &mut intents);
        serde_json::to_string(&self.project_intents(&intents)?)
            .map_err(|err| JsValue::from_str(&format!("serialize intents: {err}")))
    }

    pub fn active_peek_session_uid(&self) -> Option<String> {
        self.app.active_member_peek().map(str::to_owned)
    }

    pub fn load_team_lead_json(&mut self, session_uid: &str, raw: &str) -> Result<(), JsValue> {
        let snapshot = team_branch_snapshot(session_uid, raw)?;
        if self.app.team.as_ref().is_some_and(|team| team.snapshot.lead == session_uid) {
            self.app.load_team_lead_path(snapshot);
        }
        Ok(())
    }

    pub fn load_peek_stream_json(&mut self, session_uid: &str, raw: &str) -> Result<f64, JsValue> {
        let snapshot = team_branch_snapshot(session_uid, raw)?;
        if self.app.active_member_peek() != Some(session_uid)
            || self.app.team.as_ref().is_some_and(|team| team.snapshot.lead == session_uid)
        {
            return Err(JsValue::from_str("Member preview changed"));
        }
        let state = self.app.peek_stream.get_or_insert_with(Default::default);
        state.load_path_snapshot(snapshot);
        Ok(state.last_seq as f64)
    }

    pub fn ingest_peek_event_json(&mut self, session_uid: &str, raw: &str) -> Result<bool, JsValue> {
        let env: Envelope = serde_json::from_str(raw)
            .map_err(|err| JsValue::from_str(&format!("invalid member event: {err}")))?;
        if self.app.active_member_peek() != Some(session_uid)
            || env.addr.session != session_uid || env.addr.branch != "main"
        {
            return Ok(false);
        }
        let Some(state) = self.app.peek_stream.as_mut().filter(|state| state.matches_session(session_uid)) else {
            return Ok(false);
        };
        state.apply_server_event(vf_harness_proto::events::ServerEventEnvelope { seq: env.seq.unwrap_or(0), event: env.ev });
        Ok(true)
    }

    pub fn clear_peek_stream(&mut self) {
        self.app.peek_stream = None;
    }

    pub fn handle_archive_check_error(&mut self, session_uid: &str, message: &str) {
        self.app.handle_archive_check_error(session_uid, message);
    }

    pub fn set_member_peek_json(&mut self, session_uid: &str, diff_raw: &str) -> Result<(), JsValue> {
        let diff = serde_json::from_str(diff_raw)
            .map_err(|err| JsValue::from_str(&format!("invalid member diff: {err}")))?;
        self.app.set_member_peek_data(session_uid, diff);
        Ok(())
    }

    pub fn handle_archive_diff_check_json(
        &mut self,
        session_uid: &str,
        raw: &str,
    ) -> Result<String, JsValue> {
        let diff: vf_harness_proto::workspace::GitDiffView = serde_json::from_str(raw)
            .map_err(|err| JsValue::from_str(&format!("invalid diff: {err}")))?;
        let mut intents = Vec::new();
        self.app
            .handle_archive_diff_check(session_uid, diff, &mut intents);
        serde_json::to_string(&self.project_intents(&intents)?)
            .map_err(|err| JsValue::from_str(&format!("serialize intents: {err}")))
    }

    pub fn handle_context_probe_json(
        &mut self,
        session_uid: &str,
        branch_id: &str,
        raw: &str,
    ) -> Result<bool, JsValue> {
        let probe: crate::state::ContextProbeResult = serde_json::from_str(raw)
            .map_err(|err| JsValue::from_str(&format!("invalid context probe: {err}")))?;
        Ok(self
            .app
            .handle_context_probe_response(session_uid, branch_id, probe))
    }

    pub fn handle_action_response_json(&mut self, raw: &str) -> Result<(), JsValue> {
        let val: Value = serde_json::from_str(raw)
            .map_err(|err| JsValue::from_str(&format!("invalid action response: {err}")))?;
        if val
            .get("status")
            .and_then(Value::as_str)
            .is_some_and(|s| matches!(s, "accepted" | "stale_view" | "rejected"))
        {
            let resp: ActionResponse = serde_json::from_value(val)
                .map_err(|err| JsValue::from_str(&format!("invalid action response: {err}")))?;
            self.app.handle_action_response(resp);
        } else if let (Some(code), Some(message)) = (
            val.get("code").and_then(Value::as_str),
            val.get("message").and_then(Value::as_str),
        ) {
            self.app.handle_action_response(ActionResponse::Rejected {
                code: code.to_owned(),
                message: message.to_owned(),
            });
        }
        Ok(())
    }

    pub fn handle_prompt_response_json(&mut self, raw: &str) -> Result<(), JsValue> {
        let resp: PromptResponseInput = serde_json::from_str(raw)
            .map_err(|err| JsValue::from_str(&format!("invalid prompt response: {err}")))?;
        self.app.handle_prompt_response(
            &resp.op_id,
            resp.ok,
            resp.retry_same_op,
            resp.message.as_deref(),
            resp.run_id,
        );
        Ok(())
    }

    pub fn apply_theme_override_json(
        &mut self,
        origin: &str,
        raw_req: &str,
        viewport_h: f32,
    ) -> Result<String, JsValue> {
        let parsed_origin = match origin {
            "core" => vf_harness_proto::ext::Origin::Core,
            "user_global" => vf_harness_proto::ext::Origin::UserGlobal,
            _ => return Err(JsValue::from_str("theme overrides require a host or user origin")),
        };
        let req = serde_json::from_str(raw_req)
            .map_err(|err| JsValue::from_str(&format!("invalid theme override: {err}")))?;
        self.app
            .theme
            .apply_overrides(parsed_origin, self.app.mode, viewport_h, &req);
        self.app.snap_motion();
        serde_json::to_string(&self.app.theme.diagnostics)
            .map_err(|err| JsValue::from_str(&format!("serialize diagnostics: {err}")))
    }

    pub fn active_session_uid(&self) -> String {
        if let Some(team) = &self.app.team { return team.snapshot.lead.clone(); }
        self.app
            .state
            .session
            .as_ref()
            .map_or_else(String::new, |s| s.uid.clone())
    }

    pub fn active_branch_id(&self) -> String {
        if self.app.team.is_some() { return "main".to_owned(); }
        self.app
            .state
            .active_branch_id()
            .unwrap_or("main")
            .to_owned()
    }

    /// Whether the composer takes this arrow key for the prompt history or the queue.
    pub fn composer_takes_arrow(&self, key: &str, modified: bool, inner: bool) -> bool {
        self.app.recall_step(key, modified, inner).is_some()
    }

    /// Takes the stored drafts as JSON `[key, value]` pairs. Each draft call returns storage writes
    /// as JSON, or an empty string.
    pub fn load_drafts(&mut self, raw: &str) -> String {
        draft_writes_json(self.app.load_drafts(serde_json::from_str(raw).unwrap_or_default()))
    }

    pub fn take_draft_writes(&mut self, force: bool) -> String {
        draft_writes_json(self.app.take_draft_writes(force))
    }

    /// Storage refused a write: returns the JSON list of older keys to remove before one retry.
    pub fn draft_storage_full(&mut self, key: &str) -> String {
        serde_json::to_string(&self.app.draft_store.oldest(key, true)).unwrap_or_default()
    }

    pub fn composer_has_slash_matches(&self) -> bool {
        self.app.composer_has_slash_matches()
    }

    pub fn has_pending_pause_card(&self) -> bool {
        if let Some(team) = &self.app.team {
            return !self.app.has_drawer_blocking_overlay() && team.latest_question().is_some();
        }

        self.app.has_pending_pause_card()
    }

    /// Local wall clock in ms (UTC plus the browser time zone offset) and that offset.
    pub fn set_local_clock_ms(&mut self, local_ms: f64, offset_ms: f64) {
        let clamp = |v: f64| if v.is_finite() { v } else { 0.0 };
        self.app.set_local_clock_ms(clamp(local_ms).max(0.0) as u64);
        self.app.state.clock_offset_ms = clamp(offset_ms) as i64;
    }

    /// Opens the rollback review for a preflight plan.
    pub fn handle_rollback_plan_json(&mut self, raw: &str) -> Result<(), JsValue> {
        let plan: vf_harness_proto::rollback::FileRollbackPlan = serde_json::from_str(raw)
            .map_err(|err| JsValue::from_str(&format!("invalid rollback plan: {err}")))?;
        self.app.handle_rollback_plan(plan);
        Ok(())
    }

    pub fn settle_jobs_json(&mut self, job_id: Option<String>, ok: bool, raw: &str) {
        let result = if ok {
            serde_json::from_str::<Vec<vf_harness_proto::jobs::JobView>>(raw).map_err(|err| err.to_string())
        } else {
            Err(raw.to_owned())
        };
        self.app.finish_stopping_jobs(job_id.as_deref(), result);
    }

    pub fn refresh_jobs_json(&mut self, revision: f64, raw: Option<String>) {
        let jobs = raw.and_then(|text| serde_json::from_str(&text).ok());
        self.app.refresh_jobs(revision as u64, jobs);
    }

    pub fn handle_rollback_preflight_error(&mut self, message: &str) {
        self.app.handle_rollback_preflight_error(message);
    }

    /// Stores one compare of the open rollback review.
    pub fn handle_rollback_diff_json(
        &mut self,
        path: &str,
        from: &str,
        to: &str,
        ok: bool,
        raw: &str,
    ) -> Result<(), JsValue> {
        let parse_version = |v: &str| {
            serde_json::from_value::<vf_harness_proto::rollback::FileRollbackVersion>(
                serde_json::Value::String(v.to_owned()),
            )
            .map_err(|err| JsValue::from_str(&format!("invalid version: {err}")))
        };
        let from = parse_version(from)?;
        let to = parse_version(to)?;
        let result = if ok {
            serde_json::from_str::<vf_harness_proto::rollback::FileRollbackDiff>(raw)
                .map_err(|err| err.to_string())
        } else {
            Err(serde_json::from_str::<Value>(raw)
                .ok()
                .and_then(|v| {
                    v.get("message")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned)
                })
                .unwrap_or_else(|| "request failed".to_owned()))
        };
        self.app.handle_rollback_diff(path, from, to, result);
        Ok(())
    }

    /// Settles `file_rollback`. `raw` is the response body.
    pub fn handle_rollback_apply_response_json(&mut self, op_id: &str, ok: bool, raw: &str) {
        self.app.handle_rollback_apply_response(op_id, ok, raw);
    }

    pub fn debug_state_json(&self) -> String {
        let val: Value = serde_json::json!({
            "nodes": self.app.state.nodes.len(),
            "branches": self.app.state.branches.len(),
            "last_seq": self.app.state.last_seq,
            "safe_mode": self.app.state.safe_mode,
        });
        val.to_string()
    }

    /// Returns the active canvas text selection for `Cmd+C` clipboard copy.
    pub fn selection_text(&self) -> String {
        if self.app.detail_selection.has_selection() {
            self.app.detail_selection.selected_text()
        } else {
            self.app.selection.selected_text()
        }
    }

    /// Loads a deterministic 2026 visual-fixture state (`empty`, `active`,
    /// `cmdk-error`, `team`, `narrow`, `deck-states`) or clears it with `""`/`"none"`.
    #[cfg(feature = "visual-fixture")]
    pub fn load_demo_state(&mut self, name: &str) {
        self.app.load_demo_state(name);
    }

}

impl WasmClient {
    fn project_intents(&mut self, intents: &[ClientIntent]) -> Result<Vec<Value>, JsValue> {
        intents
            .iter()
            .map(|intent| {
                intent
                    .project(&mut self.app.state)
                    .map_err(|err| JsValue::from_str(&format!("project intent: {err}")))
            })
            .collect()
    }
}

fn team_branch_snapshot(session_uid: &str, raw: &str) -> Result<PathSnapshot, JsValue> {
    let snapshot: PathSnapshot = serde_json::from_str(raw)
        .map_err(|err| JsValue::from_str(&format!("invalid team branch snapshot: {err}")))?;
    if snapshot.addr.session != session_uid || snapshot.addr.branch != "main" {
        return Err(JsValue::from_str("Team branch address mismatch"));
    }
    Ok(snapshot)
}

#[derive(serde::Deserialize)]
struct ShortcutInput {
    mod_primary: bool,
    ctrl: bool,
    alt: bool,
    shift: bool,
    key: String,
    #[serde(default)]
    repeat: bool,
    #[serde(default)]
    prefer_text: bool,
}

#[derive(serde::Deserialize)]
struct PromptResponseInput {
    op_id: String,
    ok: bool,
    #[serde(default)]
    retry_same_op: bool,
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    run_id: Option<i64>,
}

fn draft_writes_json(w: crate::draft_store::Writes) -> String {
    if w.is_empty() { String::new() } else { serde_json::to_string(&w).unwrap_or_default() }
}
