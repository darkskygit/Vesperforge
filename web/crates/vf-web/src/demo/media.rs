use serde_json::Value;

use crate::{
    app::{UiEvent, VfWebApp, plugin_pages::PluginRequest},
    inspector::RightStageMode,
    state::{ClientIntent, ConnectionStatus},
};

pub(super) fn load(app: &mut VfWebApp, view: &str) {
    let path = std::env::var_os("VF_MEDIA_FIXTURE").expect("path to the captured media protocol");
    let fixture: Value = serde_json::from_slice(&std::fs::read(path).expect("media protocol file")).expect("media protocol");
    let plugin = fixture["plugin"]["plugin_id"].as_str().expect("media plugin ID");
    app.state.register_plugin_entry(serde_json::from_value(fixture["plugin"].clone()).expect("media registration"));
    app.right_stage = RightStageMode::PluginPanel { plugin_id: plugin.into(), view_id: view.into(), param: None };
    app.plugin_views.full_stage = true;
    app.state.connection = ConnectionStatus::Connected;
    app.set_reduced_motion(true);
    app.prepare_plugin_frame();
    let request = std::mem::take(&mut app.frame_intents).into_iter().find_map(|intent| match intent {
        ClientIntent::PluginViewState { request, .. } => Some(request),
        _ => None,
    }).expect("media view state request");
    app.dispatch_ui_event(UiEvent::PluginReply { kind: PluginRequest::ViewState, plugin_id: plugin.into(), request,
        status: 200, payload: fixture["view_state"].to_string() });
    let frame = app.render_frame(1440.0, 900.0, 2.0);
    for intent in frame.intents {
        if let ClientIntent::PluginQuery { request, .. } = intent {
            app.dispatch_ui_event(UiEvent::PluginReply { kind: PluginRequest::Query, plugin_id: plugin.into(), request,
                status: 200, payload: fixture["query"].to_string() });
        }
    }
    let frame = app.render_frame(1440.0, 900.0, 2.0);
    match view {
        "comparison" => {
            for hit in &frame.scene.hit_regions {
                if hit.action == "view:stage_button" && (hit.payload.ends_with("/wipe") || hit.payload.ends_with("/overlay")) {
                    app.handle_hit_action(&hit.action, &hit.payload, &mut Vec::new());
                }
            }
        }
        "gallery" => {
            for key in ["image-0", "image-1"] { app.select_query_pointer(&format!("s0/0/row/{key}"), false); }
            app.diff_scroll_y = 88.0;
        }
        _ => {}
    }
}
