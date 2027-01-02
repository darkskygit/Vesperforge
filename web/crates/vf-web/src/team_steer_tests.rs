use serde_json::json;
use vf_gpui::scene::DrawCommand;
use vf_gpui::theme::ThemeMode;

use super::*;
use crate::app::{AttachmentMeta, ClientIntent, RenderedAppFrame, UiEvent, VfWebApp};
use crate::composer::AttachmentUploadState;
use crate::pulse::PulseState;
use crate::state::ConnectionStatus;
use crate::tokens::RectExt;

const READY_HASH: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn running_team_app() -> VfWebApp {
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.state.connection = ConnectionStatus::Connected;
    let snap: TeamSnapshot = serde_json::from_value(json!({
        "team": 42,
        "lead": "s-lead",
        "last_seq": 3,
        "wave_started_ms": 1_000,
        "members": [
            {
                "session": "s-lead",
                "name": "Lead",
                "lead": true,
                "status": "active",
                "run": {"id": 10, "epoch": 1, "status": "running"},
                "activity": {"kind": "writing", "summary": "", "started_ms": 1_000}
            },
            {
                "session": "s-scout",
                "name": "Scout",
                "lead": false,
                "status": "active",
                "run": {"id": 11, "epoch": 1, "status": "running"},
                "activity": {"kind": "thinking", "summary": "", "started_ms": 1_100}
            },
            {
                "session": "s-idle",
                "name": "Idle",
                "lead": false,
                "status": "active"
            }
        ],
        "main": []
    }))
    .unwrap_or_else(|err| panic!("team snapshot: {err}"));
    app.load_team_snapshot(snap);
    app.load_team_lead_path(
        serde_json::from_value(json!({
            "addr": {"session": "s-lead", "branch": "main"},
            "head": 1,
            "rev": 1,
            "run": {"id": 10, "epoch": 1, "status": "running"},
            "nodes": [{"id": 1, "session_uid": "s-lead", "kind": "user", "body": "brief", "created_ms": 1}]
        }))
        .unwrap_or_else(|err| panic!("lead path: {err}")),
    );
    app
}

fn scene_texts(frame: &RenderedAppFrame) -> Vec<String> {
    frame
        .scene
        .commands
        .iter()
        .filter_map(|cmd| match cmd {
            DrawCommand::Text { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect()
}

fn set_team_draft(app: &mut VfWebApp, text: &str) {
    let Some((scope, branch)) = app.active_composer_draft_key() else {
        panic!("active team draft key missing");
    };
    app.composer.set_draft_text(&scope, &branch, text.to_owned());
}

fn attach_ready_file(app: &mut VfWebApp, id: &str) {
    app.dispatch_ui_event(UiEvent::ComposerPasteFiles {
        files: vec![AttachmentMeta {
            id: id.to_owned(),
            name: format!("{id}.txt"),
            mime: "text/plain".to_owned(),
            byte_len: 32,
            width: None,
            height: None,
            preview: None,
        }],
    });
    app.dispatch_ui_event(UiEvent::ComposerAttachmentUpdated {
        id: id.to_owned(),
        state: AttachmentUploadState::Ready {
            recipe_hash: READY_HASH.to_owned(),
        },
    });
}

#[test]
fn running_lead_focuses_on_deck_click_shows_steer_and_posts_to_lead() {
    let mut app = running_team_app();
    app.composer.focused = false;
    let mut intents = Vec::new();
    app.handle_hit_action("deck:bg", "", &mut intents);
    assert!(app.composer.focused);
    assert!(intents.contains(&ClientIntent::FocusComposer));

    let idle_draft_frame = app.render_frame(1440.0, 900.0, 1.0);
    assert_eq!(idle_draft_frame.composer_placeholder, "Steer @Lead");
    assert!(idle_draft_frame.scene.hit_regions.iter().any(|h| h.action == "team:stop_all"));
    assert!(!idle_draft_frame.scene.hit_regions.iter().any(|h| h.action == "composer:send"));

    let draft = "Prioritize the regression test".to_owned();
    set_team_draft(&mut app, &draft);
    let vm = crate::deck_vm::build_deck_vm(&app, PulseState::Idle, draft, false, true, false);
    assert_eq!(vm.placeholder, "Steer @Lead");
    assert_eq!(vm.run_send, Some("Steer"));

    let typed_frame = app.render_frame(1440.0, 900.0, 1.0);
    let send_hit = typed_frame
        .scene
        .hit_regions
        .iter()
        .find(|h| h.action == "composer:send")
        .map(|h| h.rect);
    let stop_hit = typed_frame
        .scene
        .hit_regions
        .iter()
        .find(|h| h.action == "team:stop_all")
        .map(|h| h.rect);
    let (Some(send_rect), Some(stop_rect)) = (send_hit, stop_hit) else {
        panic!("expected both composer:send and side team:stop_all");
    };
    assert!(stop_rect.right() <= send_rect.x, "side stop icon sits left of Steer");
    let texts = scene_texts(&typed_frame);
    assert!(texts.iter().any(|t| t == "Steer"), "expected Steer button: {texts:?}");

    let Some(ClientIntent::TeamPost { targets, body, .. }) = app.submit_team_post() else {
        panic!("expected TeamPost intent");
    };
    assert_eq!(targets, vec!["lead"]);
    assert_eq!(body, "Prioritize the regression test");
}

#[test]
fn member_peek_running_target_steers_and_idle_target_sends() {
    let mut app = running_team_app();
    let mut intents = Vec::new();

    // Selecting running member @Scout switches target and aligns Steer semantics.
    app.handle_hit_action("team:peek", "s-scout", &mut intents);
    let Some(team) = app.team.as_ref() else {
        panic!("team missing");
    };
    assert_eq!(team.selected_targets, vec!["s-scout"]);
    assert!(team.selected_target_running());
    assert_eq!(team.composer_placeholder(), "Steer @Scout");

    let scout_draft = "Check parser edge case".to_owned();
    set_team_draft(&mut app, &scout_draft);
    let scout_vm = crate::deck_vm::build_deck_vm(&app, PulseState::Idle, scout_draft, false, true, false);
    assert_eq!(scout_vm.run_send, Some("Steer"));
    assert_eq!(scout_vm.placeholder, "Steer @Scout");

    let Some(ClientIntent::TeamPost { targets, body, .. }) = app.submit_team_post() else {
        panic!("expected TeamPost to Scout");
    };
    assert_eq!(targets, vec!["s-scout"]);
    assert_eq!(body, "Check parser edge case");

    // Selecting idle member @Idle switches target to idle placeholder and Send label.
    app.handle_hit_action("team:peek", "s-idle", &mut intents);
    let Some(team) = app.team.as_ref() else {
        panic!("team missing");
    };
    assert_eq!(team.selected_targets, vec!["s-idle"]);
    assert!(!team.selected_target_running());
    assert_eq!(team.composer_placeholder(), "Message Idle");

    let idle_draft = "Start after Scout finishes".to_owned();
    set_team_draft(&mut app, &idle_draft);
    let idle_vm = crate::deck_vm::build_deck_vm(&app, PulseState::Idle, idle_draft, false, true, false);
    assert_eq!(idle_vm.run_send, None);
    assert_eq!(idle_vm.placeholder, "Message Idle");
    let idle_frame = app.render_frame(1440.0, 900.0, 1.0);
    let texts = scene_texts(&idle_frame);
    assert!(texts.iter().any(|t| t == "Send"), "expected Send button for idle member: {texts:?}");
    assert!(!texts.iter().any(|t| t == "Steer"), "unexpected Steer for idle member: {texts:?}");

    // Everyone target reflects running state with team-wide Steer placeholder.
    if let Some(team) = app.team.as_mut() {
        team.selected_targets = vec!["everyone".to_owned()];
        assert!(team.selected_target_running());
        assert_eq!(team.composer_placeholder(), "Steer the team");
        team.reply_to = Some((99, "Scout".to_owned()));
        assert_eq!(team.composer_placeholder_for(true), "Steer reply");
        assert_eq!(team.composer_placeholder_for(false), "Reply");
    }
}

#[test]
fn attachment_only_draft_exposes_steer_and_side_stop_while_running() {
    let mut app = running_team_app();
    attach_ready_file(&mut app, "notes");

    let frame = app.render_frame(1440.0, 900.0, 1.0);
    let send_hit = frame
        .scene
        .hit_regions
        .iter()
        .find(|h| h.action == "composer:send")
        .map(|h| h.rect);
    let stop_hit = frame
        .scene
        .hit_regions
        .iter()
        .find(|h| h.action == "team:stop_all")
        .map(|h| h.rect);
    let (Some(send_rect), Some(stop_rect)) = (send_hit, stop_hit) else {
        panic!("attachment-only team steer must expose composer:send and side team:stop_all");
    };
    assert!(stop_rect.right() <= send_rect.x);
    let texts = scene_texts(&frame);
    assert!(texts.iter().any(|t| t == "Steer"), "expected Steer button for attachment-only steer: {texts:?}");
}
