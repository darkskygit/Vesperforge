use serde_json::Value;
use vf_gpui::theme::ThemeMode;
use vf_harness_proto::events::{ActionResponse, Envelope, ServerEventEnvelope};
use wasm_bindgen::prelude::*;

use crate::app::{UiEvent, VfWebApp};
use crate::state::{PathSnapshot, SessionSnapshot};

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

    pub fn ingest_event_json(&mut self, raw: &str) -> Result<(), JsValue> {
        let env: Envelope = serde_json::from_str(raw)
            .map_err(|err| JsValue::from_str(&format!("invalid server event: {err}")))?;
        self.app.ingest_server_event(ServerEventEnvelope {
            seq: env.seq.unwrap_or(0),
            event: env.ev,
        });
        Ok(())
    }

    pub fn set_measured_widths_json(&mut self, raw: &str) -> Result<(), JsValue> {
        let entries: Vec<MeasuredWidthEntry> = serde_json::from_str(raw)
            .map_err(|err| JsValue::from_str(&format!("invalid widths: {err}")))?;
        for entry in entries {
            self.app
                .measurer
                .insert_width(entry.text, entry.size_px, entry.mono, entry.width);
        }
        Ok(())
    }

    pub fn dispatch_ui_event_json(&mut self, raw: &str) -> Result<String, JsValue> {
        let event: UiEvent = serde_json::from_str(raw)
            .map_err(|err| JsValue::from_str(&format!("invalid ui event: {err}")))?;
        let intents = self.app.dispatch_ui_event(event);
        serde_json::to_string(&intents)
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
        let (handled, intents) = self.app.route_key_down_with_repeat(
            req.mod_primary,
            req.ctrl,
            req.alt,
            req.shift,
            req.key,
            req.repeat,
            &sid,
            &bid,
        );
        serde_json::to_string(&serde_json::json!({
            "handled": handled,
            "intents": intents,
        }))
        .map_err(|err| JsValue::from_str(&format!("serialize shortcut result: {err}")))
    }

    pub fn render_frame_json(&mut self, width: f32, height: f32, dpr: f32) -> Result<String, JsValue> {
        let frame = self.app.render_frame(width, height, dpr);
        serde_json::to_string(&frame)
            .map_err(|err| JsValue::from_str(&format!("serialize frame: {err}")))
    }

    pub fn set_connection_connected(&mut self) {
        self.app.state.connection = crate::state::ConnectionStatus::Connected;
    }

    pub fn set_connection_reconnecting(&mut self, retry_in_s: u32) {
        self.app.state.connection = crate::state::ConnectionStatus::Reconnecting { retry_in_s };
    }

    pub fn set_connection_error(&mut self, message: &str) {
        self.app.state.connection = crate::state::ConnectionStatus::LoadError {
            message: message.to_owned(),
        };
    }

    pub fn last_seq(&self) -> u64 {
        self.app.state.last_seq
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
        );
        Ok(())
    }

    pub fn apply_theme_override_json(&mut self, origin: &str, raw_req: &str, viewport_h: f32) -> Result<String, JsValue> {
        let parsed_origin = match origin {
            "core" => vf_harness_proto::ext::Origin::Core,
            "user_global" => vf_harness_proto::ext::Origin::UserGlobal,
            "session" => vf_harness_proto::ext::Origin::Session,
            _ => vf_harness_proto::ext::Origin::Project,
        };
        let req = serde_json::from_str(raw_req)
            .map_err(|err| JsValue::from_str(&format!("invalid theme override: {err}")))?;
        self.app
            .theme
            .apply_overrides(parsed_origin, self.app.mode, viewport_h, &req);
        serde_json::to_string(&self.app.theme.diagnostics)
            .map_err(|err| JsValue::from_str(&format!("serialize diagnostics: {err}")))
    }

    pub fn active_session_uid(&self) -> String {
        self.app
            .state
            .session
            .as_ref()
            .map_or_else(String::new, |s| s.uid.clone())
    }

    pub fn active_branch_id(&self) -> String {
        self.app
            .state
            .active_branch_id()
            .unwrap_or("main")
            .to_owned()
    }

    pub fn view_revision(&self) -> u64 {
        self.app.state.view_revision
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
}

#[derive(serde::Deserialize)]
struct MeasuredWidthEntry {
    text: String,
    size_px: f32,
    mono: bool,
    width: f32,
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
}

#[derive(serde::Deserialize)]
struct PromptResponseInput {
    op_id: String,
    ok: bool,
    #[serde(default)]
    retry_same_op: bool,
    #[serde(default)]
    message: Option<String>,
}
