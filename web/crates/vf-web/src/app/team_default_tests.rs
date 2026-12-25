use super::*;
use crate::tokens::RectExt;

const IMAGE_HASH: &str = "abababababababababababababababababababababababababababababababab";

fn empty_session(uid: &str, models: Value) -> PathSnapshot {
    serde_json::from_value(json!({
        "addr": {"session": uid, "branch": "main"},
        "workspace": "/work/release",
        "head": null, "rev": 1, "nodes": [],
        "branches": [{"session_uid": uid, "id": "main", "name": "main", "head_node_id": null, "rev": 1, "updated_ms": 0}],
        "models": models,
        "selection": {"model": "model-a", "effort": "high"},
        "permissions": {"mode": "ask", "sandbox": "workspace-write", "allow_network": false}
    }))
    .unwrap_or_else(|err| panic!("snapshot: {err}"))
}

fn image_models() -> Value {
    json!([{"id": "model-a", "efforts": ["high"], "input_modalities": ["text", "image"]},
        {"id": "model-t", "input_modalities": ["text"]}])
}

fn launchpad_app() -> VfWebApp {
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.set_reduced_motion(true);
    app.load_path_snapshot(empty_session("launchpad", image_models()));
    app
}

fn attach_ready(app: &mut VfWebApp, id: &str, mime: &str) {
    app.dispatch_ui_event(UiEvent::ComposerPasteFiles {
        files: vec![AttachmentMeta {
            id: id.to_owned(),
            name: format!("{id}.png"),
            mime: mime.to_owned(),
            byte_len: 64,
            width: Some(40),
            height: Some(30),
            preview: None,
        }],
    });
    app.dispatch_ui_event(UiEvent::ComposerAttachmentUpdated {
        id: id.to_owned(),
        state: AttachmentUploadState::Ready { recipe_hash: IMAGE_HASH.to_owned() },
    });
}

fn permission_rows(app: &mut VfWebApp) -> Vec<(String, Option<String>, bool)> {
    app.permission_menu_open = true;
    let vm = crate::deck_vm::build_deck_vm(app, crate::pulse::PulseState::Idle, String::new(), false, false, true);
    vm.menu.map_or_else(Vec::new, |menu| {
        menu.items.into_iter().map(|item| (item.label, item.action.map(|(a, p)| format!("{a}:{p}")), item.switch)).collect()
    })
}

fn active_team(models: Value, members: Value) -> VfWebApp {
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.set_reduced_motion(true);
    app.load_path_snapshot(empty_session("lead", models));
    let snap: team::TeamSnapshot = serde_json::from_value(json!({
        "team": 4, "lead": "lead", "members": members,
    }))
    .unwrap_or_else(|err| panic!("team: {err}"));
    app.load_team_snapshot(snap);
    app
}

fn hit(app: &mut VfWebApp, action: &str, payload: &str) -> Vec<ClientIntent> {
    let mut intents = Vec::new();
    app.handle_hit_action(action, payload, &mut intents);
    intents
}

fn member(session: &str, lead: bool, model: &str) -> Value {
    json!({"session": session, "name": session, "lead": lead, "status": "active", "model": model})
}

#[test]
fn empty_sessions_start_as_a_team_and_the_permission_menu_switches_the_kind() {
    let mut app = launchpad_app();
    assert_eq!(app.launchpad_team, Some(team::TeamPresetOption::WorkspaceWrite), "a new session starts as a team");
    let rows = permission_rows(&mut app);
    let last = rows.last().cloned().unwrap_or_else(|| panic!("no rows"));
    assert_eq!(last, ("Single agent".to_owned(), Some("launchpad:mode:single".to_owned()), true));
    assert_eq!(rows.iter().filter(|row| row.2).count(), 1);

    app.composer.set_draft_text("launchpad", "main", "Ship the release".to_owned());
    attach_ready(&mut app, "att-1", "image/png");
    app.composer.focused = false;
    let control = |app: &mut VfWebApp, action: &str| {
        app.permission_menu_open = false;
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        frame.scene.hit_regions.iter().find(|h| h.action == action).map(|h| h.rect)
            .unwrap_or_else(|| panic!("no {action}"))
    };
    let team_controls = [control(&mut app, "composer:attach"), control(&mut app, "composer:model_menu")];
    let intents = hit(&mut app, "launchpad:mode", "single");
    assert_eq!([control(&mut app, "composer:attach"), control(&mut app, "composer:model_menu")], team_controls,
        "the attach and model keys hold still across the switch");
    assert_eq!(app.launchpad_team, None);
    assert!(!app.permission_menu_open, "the row closes the menu");
    app.permission_menu_open = false;
    assert!(app.composer.focused && intents.contains(&ClientIntent::FocusComposer), "the focus stays in the composer");
    let draft = app.composer.draft_for("launchpad", "main");
    assert_eq!(draft.text, "Ship the release");
    assert_eq!(draft.attachments.len(), 1, "the draft keeps its files");
    let last = permission_rows(&mut app).last().cloned().unwrap_or_else(|| panic!("no rows"));
    assert_eq!(last, ("Team".to_owned(), Some("launchpad:mode:team".to_owned()), true));

    hit(&mut app, "launchpad:mode", "team");
    assert_eq!(app.launchpad_team, Some(team::TeamPresetOption::WorkspaceWrite), "a team starts again from Workspace write");

    // The choice holds only for this empty session. A reload keeps it and another session starts as a team.
    hit(&mut app, "launchpad:mode", "single");
    app.load_path_snapshot(empty_session("launchpad", image_models()));
    assert_eq!(app.launchpad_team, None);
    app.load_path_snapshot(empty_session("next", image_models()));
    assert_eq!(app.launchpad_team, Some(team::TeamPresetOption::WorkspaceWrite));

    // A path snapshot without its workspace still starts as a team. The brief checks the workspace when sent.
    let mut bare = empty_session("bare", image_models());
    bare.workspace = None;
    app.load_path_snapshot(bare);
    assert_eq!(app.launchpad_team, Some(team::TeamPresetOption::WorkspaceWrite));
}

#[test]
fn escape_keeps_team_mode_and_a_worktree_session_offers_no_switch() {
    let mut app = launchpad_app();
    app.composer.focused = true;
    app.dispatch_ui_event(UiEvent::ComposerKeyDown {
        key: "Escape".to_owned(), shift: false, key_code: 27, is_composing: false, modified: false, inner: false,
    });
    assert_eq!(app.launchpad_team, Some(team::TeamPresetOption::WorkspaceWrite), "Esc never leaves team mode");

    app.set_worktree_info("launchpad", Some(serde_json::from_value(json!({
        "kind": "worktree", "root": "/work/release-wt", "source": "/work/release"
    })).unwrap_or_else(|err| panic!("worktree: {err}"))));
    assert_eq!(app.launchpad_team, None, "an isolated worktree runs a single agent");
    assert!(permission_rows(&mut app).iter().all(|row| !row.2), "no switch row without a team host");
    hit(&mut app, "launchpad:mode", "team");
    assert_eq!(app.launchpad_team, None);
}

#[test]
fn the_switch_row_leaves_with_the_first_message() {
    let mut app = launchpad_app();
    app.load_path_snapshot(serde_json::from_value(json!({
        "addr": {"session": "launchpad", "branch": "main"}, "workspace": "/work/release",
        "head": 1, "rev": 2,
        "nodes": [{"id": 1, "session_uid": "launchpad", "kind": "user", "body": "hello", "created_ms": 1}],
        "branches": [{"session_uid": "launchpad", "id": "main", "name": "main", "head_node_id": 1, "rev": 2, "updated_ms": 0}],
        "models": image_models(), "selection": {"model": "model-a", "effort": "high"},
        "permissions": {"mode": "ask", "sandbox": "workspace-write", "allow_network": false}
    })).unwrap_or_else(|err| panic!("snapshot: {err}")));
    assert_eq!(app.launchpad_team, None);
    app.permission_menu_open = true;
    let vm = crate::deck_vm::build_deck_vm(&app, crate::pulse::PulseState::Idle, String::new(), false, false, false);
    assert!(vm.menu.is_some_and(|menu| menu.items.iter().all(|item| !item.switch)));
}

#[test]
fn a_team_brief_carries_its_files_and_a_refused_brief_gives_them_back() {
    let mut app = launchpad_app();
    let vm = crate::deck_vm::build_deck_vm(&app, crate::pulse::PulseState::Idle, String::new(), false, false, true);
    assert!(vm.attachable, "the team Launchpad shows the attach key");
    app.composer.set_draft_text("launchpad", "main", "Read the screenshot".to_owned());
    attach_ready(&mut app, "att-1", "image/png");
    assert_eq!(crate::tray_attachments::measure_height(&app), crate::tray_attachments::TRAY_ATTACH_H);
    let intent = app.submit_composer("launchpad", "main");
    let Some(ClientIntent::CreateTeam { attachments, op_id, .. }) = intent else { panic!("brief: {intent:?}") };
    assert_eq!(attachments, vec![crate::state::AttachmentBlobRef { hash: IMAGE_HASH.to_owned(), mime: "image/png".to_owned() }]);
    let projected = ClientIntent::CreateTeam {
        op_id: op_id.clone(), workspace: "/w".to_owned(), preset: vf_harness_proto::events::TeamPreset::WorkspaceWrite,
        brief: "b".to_owned(), selection: None, session_uid: None, attachments,
    }.project(&mut app.state).unwrap_or_else(|err| panic!("project: {err}"));
    assert_eq!(projected["command"]["attachments"], json!([{"type": "blob", "hash": IMAGE_HASH, "mime": "image/png"}]));
    assert!(app.composer.draft_for("launchpad", "main").attachments.is_empty(), "the files move with the brief");
    assert_eq!(app.team_create.as_ref().map(|pending| pending.blobs().len()), Some(1), "the pending brief shows its file");

    app.fail_team_create(&op_id, "No team");
    let draft = app.composer.draft_for("launchpad", "main");
    assert_eq!(draft.text, "Read the screenshot");
    assert_eq!(draft.attachments.len(), 1, "a refused brief gives its files back");
    assert_eq!(app.launchpad_team, Some(team::TeamPresetOption::WorkspaceWrite));
}

fn commit_node(app: &mut VfWebApp, seq: u64, id: i64, parent: Option<i64>, kind: &str) {
    let event = json!({"type": "node_committed", "session_uid": "launchpad", "branch_id": "main", "node": {
        "id": id, "session_uid": "launchpad", "parent_id": parent, "kind": kind, "body": "hello", "created_ms": id
    }});
    let event = serde_json::from_value(event).unwrap_or_else(|err| panic!("event: {err}"));
    app.ingest_server_event(vf_harness_proto::events::ServerEventEnvelope { seq, event });
}

fn placeholder(app: &mut VfWebApp) -> String {
    app.render_frame(1440.0, 900.0, 1.0).composer_placeholder
}

#[test]
fn a_first_message_from_the_event_stream_ends_team_mode_and_the_next_send_stays_in_the_session() {
    for submit in [VfWebApp::submit_composer, VfWebApp::submit_or_expand_slash] {
        let mut app = launchpad_app();
        commit_node(&mut app, 1, 1, None, "config");
        assert!(app.is_empty_launchpad(), "a config node is no message");
        assert_eq!(app.launchpad_team, Some(team::TeamPresetOption::WorkspaceWrite));
        assert_eq!(placeholder(&mut app), "Brief the team");

        commit_node(&mut app, 2, 2, Some(1), "user");
        assert_eq!(app.launchpad_team, None);
        assert_eq!(app.team_preset(), None);
        assert_ne!(placeholder(&mut app), "Brief the team");
        app.composer.set_draft_text("launchpad", "main", "Follow up".to_owned());
        let intent = submit(&mut app, "launchpad", "main");
        assert!(matches!(&intent, Some(ClientIntent::Submit { session_uid, head_node_id: Some(2), text, .. })
            if session_uid == "launchpad" && text == "Follow up"), "follow up: {intent:?}");
        assert!(app.team_create.is_none());
    }
}

#[test]
fn a_host_that_withdraws_full_access_lowers_the_picked_preset_on_the_next_event() {
    let mut app = launchpad_app();
    let allow = |app: &mut VfWebApp, full| {
        app.state.permissions.as_mut().unwrap_or_else(|| panic!("permissions")).allow_full_access = full;
    };
    allow(&mut app, true);
    hit(&mut app, "launchpad:team_preset", "full");
    commit_node(&mut app, 1, 1, None, "config");
    assert_eq!(app.launchpad_team, Some(team::TeamPresetOption::Full), "an allowed pick holds");
    allow(&mut app, false);
    commit_node(&mut app, 2, 2, Some(1), "config");
    assert_eq!(app.launchpad_team, Some(team::TeamPresetOption::WorkspaceWrite));
}

#[test]
fn a_conversation_with_a_message_ignores_a_late_or_leftover_team_preset() {
    let mut app = launchpad_app();
    commit_node(&mut app, 1, 1, None, "user");
    hit(&mut app, "launchpad:team_preset", "workspace_write");
    assert_eq!(app.launchpad_team, None, "a late menu click picks no preset");

    app.launchpad_team = Some(team::TeamPresetOption::WorkspaceWrite);
    assert_eq!(app.team_preset(), None);
    assert_ne!(placeholder(&mut app), "Brief the team");
    app.composer.set_draft_text("launchpad", "main", "Follow up".to_owned());
    assert!(app.submit_launchpad_team("launchpad", "main").is_none());
    assert!(matches!(app.submit_composer("launchpad", "main"), Some(ClientIntent::Submit { .. })));
}

#[test]
fn a_refused_brief_restores_the_picked_preset_only_while_the_conversation_is_empty() {
    for (kind, restored) in [("config", Some(team::TeamPresetOption::Full)), ("user", None)] {
        let mut app = launchpad_app();
        app.state.permissions.as_mut().unwrap_or_else(|| panic!("permissions")).allow_full_access = true;
        hit(&mut app, "launchpad:team_preset", "full");
        app.composer.set_draft_text("launchpad", "main", "Ship it".to_owned());
        let intent = app.submit_composer("launchpad", "main");
        let Some(ClientIntent::CreateTeam { op_id, .. }) = intent else { panic!("brief: {intent:?}") };
        commit_node(&mut app, 1, 1, None, kind);
        app.fail_team_create(&op_id, "No team");
        assert_eq!(app.launchpad_team, restored, "after a {kind} node");
        assert_eq!(app.composer.draft_for("launchpad", "main").text, "Ship it", "the refused brief comes back");
        commit_node(&mut app, 2, 2, Some(1), "config");
        assert_eq!(app.launchpad_team, restored, "the next event keeps it");
    }
}

#[test]
fn fail_team_create_clears_send_waiting_restores_draft_and_handles_late_sse() {
    let mut app = launchpad_app();
    app.set_reduced_motion(false);
    app.render_frame(1440.0, 900.0, 1.0);
    app.composer
        .set_draft_text("launchpad", "main", "Brief the crew".to_owned());
    attach_ready(&mut app, "att-1", "image/png");

    let intent = app.submit_composer("launchpad", "main");
    let Some(ClientIntent::CreateTeam { op_id, .. }) = intent else {
        panic!("brief: {intent:?}");
    };
    assert!(app.launchpad_send_waiting);

    // Simulate a local 409 arriving before the SSE node_committed event.
    app.fail_team_create(&op_id, "Session already has messages");
    assert!(
        !app.launchpad_send_waiting,
        "fail_team_create must clear launchpad_send_waiting"
    );
    assert!(app.team.is_none());
    assert!(app.team_create.is_none());
    let draft = app.composer.draft_for("launchpad", "main");
    assert_eq!(draft.text, "Brief the crew");
    assert_eq!(draft.attachments.len(), 1);
    let toast = app.state.toast.as_ref().expect("danger toast");
    assert_eq!(toast.tone, ToastTone::Danger);
    assert_eq!(toast.text, "Session already has messages");
    assert_eq!(app.launchpad_team, Some(team::TeamPresetOption::WorkspaceWrite));

    app.render_frame(1440.0, 900.0, 1.0);
    assert!(!app.launchpad_prompt_waiting);
    assert!(app.launchpad_deck_y.position().abs() < 1e-6);
    assert!(!app.launchpad_deck_y.is_animating());

    // Late SSE node_committed settles launchpad out of team mode while keeping the restored draft.
    commit_node(&mut app, 1, 1, None, "user");
    assert_eq!(app.launchpad_team, None);
    let draft = app.composer.draft_for("launchpad", "main");
    assert_eq!(draft.text, "Brief the crew");
    assert_eq!(draft.attachments.len(), 1);
}

#[test]
fn a_team_post_carries_its_files_shows_them_at_once_and_a_refused_post_gives_them_back() {
    let mut app = active_team(image_models(), json!([member("lead", true, "model-a"), member("w1", false, "model-a")]));
    assert_eq!(app.active_composer_draft_key(), Some(("team:4".to_owned(), "main".to_owned())));
    attach_ready(&mut app, "att-1", "image/png");
    assert_eq!(app.composer.draft_for("team:4", "main").attachments.len(), 1, "a paste lands in the team draft");
    assert!(app.composer.draft_for("lead", "main").attachments.is_empty());
    let intent = app.submit_team_post();
    let Some(ClientIntent::TeamPost { attachments, op_id, body, .. }) = intent else { panic!("post: {intent:?}") };
    assert!(body.is_empty(), "a post may carry files alone");
    assert_eq!(attachments.len(), 1);
    let team = app.team.as_ref().unwrap_or_else(|| panic!("team"));
    let (_, pending) = team.pending_posts.last().unwrap_or_else(|| panic!("pending post"));
    assert_eq!(pending.blobs.first().map(|blob| blob.content_hash.as_str()), Some(IMAGE_HASH),
        "the pending post draws the image the tray already showed");
    let message = pending.message;
    app.open_viewer("viewer:open", &format!("post:{message}:0"));
    assert!(app.viewer.is_open(), "a pending post's image opens the viewer");
    app.reset_viewer();

    app.settle_team_post(4, &op_id, None, Some("Refused".to_owned()));
    assert_eq!(app.composer.draft_for("team:4", "main").attachments.len(), 1, "a refused post gives its files back");
}

#[test]
fn a_posted_image_opens_the_viewer_from_the_team_stream() {
    let mut app = active_team(image_models(), json!([member("lead", true, "model-a")]));
    let snap: team::TeamSnapshot = serde_json::from_value(json!({
        "team": 4, "lead": "lead", "last_seq": 2, "members": [member("lead", true, "model-a"), member("w1", false, "model-a")],
        "main": [{"type": "post", "message": 7, "to": "w1", "body": "Look at this", "created_ms": 10,
            "blobs": [{"slot": "attachment:0", "recipe_hash": IMAGE_HASH, "content_hash": IMAGE_HASH,
                "mime": "image/png", "byte_len": 64, "image_size": [40, 30]}]}],
    }))
    .unwrap_or_else(|err| panic!("team: {err}"));
    app.load_team_snapshot(snap);
    let frame = app.render_frame(1440.0, 900.0, 1.0);
    let thumb = frame.scene.hit_regions.iter().find(|hit| hit.action == "viewer:open" && hit.payload == "post:7:0");
    assert!(thumb.is_some(), "the human post draws its thumbnail");
    app.open_viewer("viewer:open", "post:7:0");
    assert_eq!(app.viewer.current().map(|item| item.hash.clone()).as_deref(), Some(IMAGE_HASH));
    app.load_team_snapshot(serde_json::from_value(json!({
        "team": 4, "lead": "lead", "last_seq": 3, "members": [member("lead", true, "model-a")], "main": [],
    })).unwrap_or_else(|err| panic!("team: {err}")));
    app.drop_orphaned_viewer();
    assert!(!app.viewer.is_open(), "the viewer closes when its post leaves");
}

#[test]
fn a_team_send_blocks_images_only_when_every_recipient_reads_text() {
    let models = image_models();
    let mut app = active_team(models.clone(), json!([member("lead", true, "model-a"), member("w1", false, "model-t")]));
    attach_ready(&mut app, "att-1", "image/png");
    assert_eq!(app.team_send_blocked(), None, "the Lead reads images");
    if let Some(team) = app.team.as_mut() { team.selected_targets = vec!["w1".to_owned()]; }
    assert_eq!(app.team_send_blocked().as_deref(), Some("model-t reads text only"));
    assert!(app.submit_team_post().is_none(), "Enter never sends an image a text model would get");
    if let Some(team) = app.team.as_mut() { team.selected_targets = vec!["everyone".to_owned()]; }
    assert_eq!(app.team_send_blocked(), None, "everyone sends while the Lead reads images");

    let mut app = active_team(models, json!([member("lead", true, "model-t"), member("w1", false, "model-t")]));
    attach_ready(&mut app, "att-1", "image/png");
    if let Some(team) = app.team.as_mut() { team.selected_targets = vec!["everyone".to_owned()]; }
    assert_eq!(app.team_send_blocked().as_deref(), Some("model-t reads text only"));

    let mut app = launchpad_app();
    app.state.model_selection = Some(serde_json::from_value(json!({"model": "model-t", "effort": "auto"}))
        .unwrap_or_else(|err| panic!("selection: {err}")));
    attach_ready(&mut app, "att-1", "image/png");
    let vm = crate::deck_vm::build_deck_vm(&app, crate::pulse::PulseState::Idle, "x".to_owned(), false, false, true);
    assert_eq!(vm.send, crate::deck::SendState::Blocked { reason: "model-t reads text only".to_owned() });
}

#[test]
fn the_launchpad_deck_grows_down_then_moves_up_then_scrolls() {
    let line_h = crate::tokens::TypeRole::Prompt.metrics().line_height;
    let mut app = launchpad_app();
    let deck = |app: &mut VfWebApp, lines: usize| {
        let text = (0..lines).map(|i| format!("line {i}")).collect::<Vec<_>>().join("\n");
        app.composer.set_draft_text("launchpad", "main", text);
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        let deck = frame.scene.hit_regions.iter().find(|hit| hit.action == "deck:bg").map(|hit| hit.rect)
            .unwrap_or_else(|| panic!("deck"));
        let input = frame.scene.dom_anchors.iter().find(|a| a.id == "vf-composer").map(|a| a.rect)
            .unwrap_or_else(|| panic!("composer"));
        (deck, input, frame.composer_scrolls)
    };
    let (rest, rest_input, _) = deck(&mut app, 1);
    let (two, ..) = deck(&mut app, 2);
    assert_eq!(two, rest, "two lines fit the resting deck");
    let (five, five_input, scrolls) = deck(&mut app, 5);
    assert_eq!(five.y, rest.y, "the deck first grows down from where it rests");
    assert!((five.h - rest.h - 3.0 * line_h).abs() < 0.01 && !scrolls);
    assert!(five_input.h >= 5.0 * line_h && (five_input.h - rest_input.h - 3.0 * line_h).abs() < 0.01);
    let mut previous = five;
    let mut moved_up = false;
    let mut lines = 5;
    let floor = 900.0 - 24.0;
    let stage_bottom = 900.0;
    loop {
        lines += 1;
        let (next, input, scrolls) = deck(&mut app, lines);
        if scrolls {
            assert_eq!(next, previous, "the deck holds once both edges are reached");
            assert!(input.h < lines as f32 * line_h);
            break;
        }
        assert!(input.h >= lines as f32 * line_h, "line {lines} fits without scrolling");
        assert!((next.h - previous.h - line_h).abs() < 0.01, "each line grows the deck by one line");
        if next.y < previous.y {
            if moved_up {
                assert!((next.bottom() - previous.bottom()).abs() < 0.01, "the bottom holds while the group moves up");
            }
            assert!((next.bottom() - floor).abs() < 0.01, "the deck bottom stops 24 px above the stage bottom");
            moved_up = true;
        } else {
            assert!(!moved_up, "the deck never grows down again once the group moves up");
        }
        assert!(next.bottom() < stage_bottom);
        previous = next;
        assert!(lines < 60, "the deck stops growing");
    }
    assert!(moved_up, "the group moves up before the text area scrolls");
    let title = previous.y - 41.0;
    assert!((title - (crate::tokens::TOPBAR_H + 24.0)).abs() < line_h, "the group stops 24 px below the top bar");
    let (back, ..) = deck(&mut app, 1);
    assert_eq!(back, rest, "removing lines walks the same path back");
}

#[test]
fn a_stream_draft_grows_upward_to_half_the_stage_then_scrolls() {
    let line_h = crate::tokens::TypeRole::Prompt.metrics().line_height;
    let mut app = active_team(image_models(), json!([member("lead", true, "model-a")]));
    let anchor = |app: &mut VfWebApp, lines: usize| {
        let text = (0..lines).map(|i| format!("line {i}")).collect::<Vec<_>>().join("\n");
        app.composer.set_draft_text("team:4", "main", text);
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        let rect = frame.scene.dom_anchors.iter().find(|a| a.id == "vf-composer").map(|a| a.rect)
            .unwrap_or_else(|| panic!("composer"));
        (rect, frame.composer_scrolls)
    };
    let (one, _) = anchor(&mut app, 1);
    let mut cap = 0;
    for lines in 2..80 {
        let (rect, scrolls) = anchor(&mut app, lines);
        if scrolls {
            cap = lines - 1;
            let (held, _) = anchor(&mut app, lines - 1);
            assert_eq!(rect, held, "past the limit the composer scrolls instead of growing");
            break;
        }
        assert!((rect.h - one.h - (lines - 1) as f32 * line_h).abs() < 0.01, "line {lines} grows a whole line");
        assert!((rect.bottom() - one.bottom()).abs() < 0.01, "the text area grows upward");
        assert!(rect.h >= lines as f32 * line_h);
    }
    let stage_h = 900.0 - crate::tokens::TOPBAR_H;
    assert_eq!(cap, crate::deck_vm::flow_max_lines(stage_h), "the limit is half the stage in whole lines");
    assert!(cap >= 5 && cap as f32 * line_h <= stage_h * 0.5);
}

#[test]
fn the_host_wrap_count_grows_the_deck_when_it_wraps_more_lines() {
    let mut app = active_team(image_models(), json!([member("lead", true, "model-a")]));
    app.composer.set_draft_text("team:4", "main", "short".to_owned());
    let rect = |app: &mut VfWebApp| app.render_frame(1440.0, 900.0, 1.0).scene.dom_anchors.iter()
        .find(|a| a.id == "vf-composer").map(|a| a.rect).unwrap_or_else(|| panic!("composer"));
    let one = rect(&mut app);
    app.dispatch_ui_event(UiEvent::ComposerWrap { text: "short".to_owned(), width: one.w, lines: 3 });
    let three = rect(&mut app);
    assert!((three.h - one.h - 2.0 * crate::tokens::TypeRole::Prompt.metrics().line_height).abs() < 0.01);
    app.dispatch_ui_event(UiEvent::ComposerWrap { text: "short".to_owned(), width: one.w + 40.0, lines: 3 });
    assert_eq!(rect(&mut app), one, "a count for another width does not apply");
}

#[test]
fn the_host_wrap_count_shrinks_the_deck_when_it_wraps_fewer_lines() {
    let mut app = active_team(image_models(), json!([member("lead", true, "model-a")]));
    let rect = |app: &mut VfWebApp| app.render_frame(1440.0, 900.0, 1.0).scene.dom_anchors.iter()
        .find(|a| a.id == "vf-composer").map(|a| a.rect).unwrap_or_else(|| panic!("composer"));
    app.composer.set_draft_text("team:4", "main", "short".to_owned());
    let one = rect(&mut app);
    let long = "word ".repeat(400);
    app.composer.set_draft_text("team:4", "main", long.clone());
    let measured = rect(&mut app);
    assert!(measured.h >= one.h + crate::tokens::TypeRole::Prompt.metrics().line_height, "the measured wrap takes two lines or more");
    app.dispatch_ui_event(UiEvent::ComposerWrap { text: long, width: one.w, lines: 1 });
    assert_eq!(rect(&mut app), one, "the host wrap count sets the lines even when it is fewer");
}

#[test]
fn the_team_launchpad_slash_menu_hides_single_agent_commands_and_enter_runs_the_row_shown() {
    let mut app = launchpad_app();
    app.dispatch_ui_event(UiEvent::ComposerInput { text: "/".to_owned() });
    assert!(app.composer.slash_menu_open);
    let shown: Vec<String> = crate::mention_menu::build_slash_items(&app.composer, &app.state, "/", app.hide_solo_slash())
        .into_iter().filter(|item| item.action == "composer:run_slash").map(|item| item.label).collect();
    for solo in ["/tree", "/fork", "/rewind", "/handoff", "/review", "/btw", "/plan", "/memory"] {
        assert!(!shown.iter().any(|label| label == solo), "a team Launchpad hides {solo}");
    }
    assert!(shown.iter().any(|label| label == "/clear") && shown.iter().any(|label| label == "/model"));
    let keyed: Vec<String> = app.composer.filtered_slash_commands("/", app.hide_solo_slash())
        .into_iter().map(|cmd| cmd.command.to_owned()).collect();
    assert_eq!(shown, keyed, "the rows drawn are the rows the keys walk");
    app.composer.slash_selected = 1;
    let outcome = app.composer.handle_key_down("launchpad", "main", "Enter", false, 13, false, app.hide_solo_slash());
    assert_eq!(outcome, crate::composer::ComposerKeyOutcome::RunSlash(keyed[1].clone()), "Enter runs the selected row");
    let palette = crate::bridge::build_palette_items(&app.state, &app.sessions, &[], 0, app.hide_solo_slash());
    assert!(!palette.iter().any(|item| item.payload == "/tree"), "the palette hides single agent commands too");
}

fn open_run_page(app: &mut VfWebApp) {
    app.state.connection = crate::state::ConnectionStatus::Connected;
    app.state.register_plugin_entry(crate::state::PluginRegistration {
        plugin_id: "audio".into(), origin: vf_harness_proto::ext::Origin::UserGlobal, ..Default::default()
    });
    app.global.catalog_loaded = true;
    app.set_global_route(Some(crate::global_stage::GlobalRoute::Page {
        plugin: "audio".into(), view: "review".into(), param: None,
    }));
}

#[test]
fn a_page_run_submits_a_task_and_leaves_every_conversation_as_it_is() {
    for origin in ["launchpad", "team", "archived", "plan", "none"] {
        let mut app = if origin == "team" { active_team(image_models(), json!([member("lead", true, "model-a")])) } else { launchpad_app() };
        open_run_page(&mut app);
        match origin {
            "archived" => app.state.session.as_mut().unwrap_or_else(|| panic!("session")).archived = true,
            "plan" => app.state.permissions.as_mut().unwrap_or_else(|| panic!("permissions")).mode = crate::state::PermissionMode::Plan,
            "none" => app.state.session = None,
            _ => {}
        }
        let conversation = |app: &VfWebApp| (app.global_origin().map(str::to_owned), app.is_team_launchpad());
        let before = conversation(&app);
        let run = super::plugin_runs::PluginRunRequest {
            op: "analyze-1".into(), instance: "audio/review/".into(), action: "footer/primary".into(),
            plugin: "audio".into(), tool: "analyze".into(), args: json!({"source": "studio"}), summary: "Analyze audio".into(),
        };
        let mut intents = Vec::new();
        app.start_page_run(run, &mut intents);
        assert!(matches!(intents.as_slice(), [ClientIntent::SubmitGlobalPluginTask { plugin_id, op_id, tool, args }]
            if plugin_id == "audio" && op_id == "analyze-1" && tool == "analyze" && args["source"] == "studio"), "{origin}: {intents:?}");
        assert_eq!(conversation(&app), before, "{origin}");
        assert_eq!(app.page_run_action("audio/review/"), Some(("footer/primary", crate::view_renderer::PageRunPhase::Submitting)));
        intents.clear();
        app.return_from_global(&mut intents);
        assert!(matches!(intents.as_slice(), [ClientIntent::ReturnFromGlobal]), "{origin}: {intents:?}");
    }
}

fn image_hash(n: u8) -> String {
    format!("{n:02x}").repeat(32)
}

/// One run receipt of the `audio` page with an image per hash, numbered from one.
fn page_images(app: &mut VfWebApp, images: &[(String, &str)]) {
    let attachments: Vec<Value> = images.iter().enumerate().map(|(index, (hash, mime))| json!({
        "blob_hash": hash, "mime": mime, "pinned": false, "width": 64, "height": 48,
        "meta": {"ordinal": index + 1},
    })).collect();
    app.state.plugin_view_data.insert("audio".into(), json!({"recent_media_receipts": [{"attachments": attachments}]}));
}

fn ready_hashes(attachments: &[DraftAttachment]) -> Vec<String> {
    attachments.iter().map(|attachment| match &attachment.state {
        AttachmentUploadState::Ready { recipe_hash } => recipe_hash.clone(),
        state => panic!("not ready: {state:?}"),
    }).collect()
}

#[test]
fn page_images_accept_only_bound_image_receipts_without_duplicates_up_to_four() {
    let mut app = launchpad_app();
    let upper = "AB".repeat(32);
    let mut images: Vec<(String, &str)> = (1..=6).map(|n| (image_hash(n), "image/png")).collect();
    images.push((image_hash(7), "application/pdf"));
    images.push((upper.clone(), "image/png"));
    images.push((image_hash(10), "image/png\r\n"));
    page_images(&mut app, &images);
    app.state.plugin_view_data.insert("other".into(), json!({"recent_media_receipts": [{"attachments": [
        {"blob_hash": image_hash(8), "mime": "image/png", "pinned": false, "meta": null}
    ]}]}));
    let picked = json!([image_hash(1), {"blob_hash": image_hash(1)}, image_hash(7), image_hash(10), image_hash(8), upper, "abcd",
        image_hash(9), {"blob_hash": image_hash(2)}, image_hash(3), image_hash(4), image_hash(5)]);
    let attachments = app.view_attachments("audio", &picked);
    assert_eq!(ready_hashes(&attachments), [1, 2, 3, 4].map(image_hash));
    assert_eq!(attachments[0].name, "#1");
    assert_eq!((attachments[0].mime.as_str(), attachments[0].size), ("image/png", Some([64, 48])));
    assert_eq!(attachments[0].preview, None);
    for (entries, count) in [(json!(image_hash(6)), 1), (json!({"blob_hash": image_hash(6)}), 1), (Value::Null, 0)] {
        assert_eq!(app.view_attachments("audio", &entries).len(), count, "{entries}");
    }
    assert!(app.view_attachments("missing", &json!([image_hash(1)])).is_empty());
    app.state.plugin_view_data.insert("audio".into(), json!({"items": [{"blob_hash": image_hash(1), "mime": "image/webp"}]}));
    let unnamed = app.view_attachments("audio", &json!([image_hash(1)]));
    assert_eq!((unnamed[0].name.as_str(), unnamed[0].mime.as_str(), unnamed[0].size), ("Image", "image/webp", None));
}

#[test]
fn compose_writes_the_team_draft_and_keeps_typed_text_for_images() {
    let mut app = active_team(image_models(), json!([member("lead", true, "model-a")]));
    page_images(&mut app, &[(image_hash(1), "image/png"), (image_hash(2), "image/png")]);
    let one = app.view_attachments("audio", &json!([image_hash(1)]));
    let both = app.view_attachments("audio", &json!([image_hash(1), image_hash(2)]));
    let mut intents = Vec::new();
    app.compose_from_view("Look at this".into(), Some(one), false, &mut intents);
    let draft = app.composer.draft_for("team:4", "main");
    assert_eq!((draft.text.as_str(), ready_hashes(&draft.attachments)), ("Look at this", vec![image_hash(1)]));
    assert!(app.composer.draft_for("lead", "main").text.is_empty(), "the team draft takes the text");
    assert!(matches!(intents.last(), Some(ClientIntent::FocusComposerAtEnd)));

    app.composer.set_draft_text("team:4", "main", "my words".into());
    app.compose_from_view(String::new(), Some(both), false, &mut intents);
    app.compose_from_view(String::new(), Some(Vec::new()), false, &mut intents);
    let draft = app.composer.draft_for("team:4", "main");
    assert_eq!((draft.text.as_str(), ready_hashes(&draft.attachments)), ("my words", vec![image_hash(1), image_hash(2)]));
    assert!(app.undo_toast.is_none(), "images alone never replace the text");

    let one = app.view_attachments("audio", &json!([image_hash(1)]));
    app.compose_from_view("Look at this".into(), Some(one.clone()), false, &mut intents);
    app.compose_from_view(" Look at this ".into(), Some(one), false, &mut intents);
    let draft = app.composer.draft_for("team:4", "main");
    assert_eq!((draft.text.as_str(), draft.attachments.len()), ("my words\nLook at this", 2), "text with images adds one line");
    assert!(app.undo_toast.is_none(), "an added line drops nothing");

    app.compose_from_view("Replace".into(), None, false, &mut intents);
    assert_eq!(app.composer.draft_for("team:4", "main").text, "Replace");
    assert_eq!(app.undo_toast.as_ref().map(|toast| toast.text.as_str()), Some("Draft replaced"));
    app.handle_hit_action("toast:action", "", &mut intents);
    assert_eq!(app.composer.draft_for("team:4", "main").text, "my words\nLook at this");
}

#[test]
fn compose_in_a_new_chat_carries_page_images_and_a_failed_create_drops_them() {
    for mode in ["created", "create fails", "page closes", "connection fails"] {
        let fails = mode != "created";
        let mut app = launchpad_app();
        open_run_page(&mut app);
        page_images(&mut app, &[(image_hash(1), "image/png")]);
        let images = app.view_attachments("audio", &json!([image_hash(1)]));
        let mut intents = Vec::new();
        app.compose_from_view(String::new(), Some(images), true, &mut intents);
        assert!(matches!(intents.as_slice(), [ClientIntent::ComposeNewSession { text, submit: false, .. }] if text.is_empty()));
        match mode {
            "create fails" => { app.dispatch_ui_event(UiEvent::SessionCreateFailed { message: "No room".into() }); }
            "page closes" => app.set_global_route(None),
            "connection fails" => app.fail_connection(crate::state::ConnectionStatus::Error { message: "Offline".into() }, 0),
            _ => {}
        }
        assert_eq!(app.global.pending_compose.is_none(), fails, "{mode}");
        app.load_path_snapshot(empty_session("fresh", image_models()));
        app.settle_compose_new_session(String::new(), false);
        let expected = if fails { Vec::new() } else { vec![image_hash(1)] };
        assert_eq!(ready_hashes(&app.composer.draft_for("fresh", "main").attachments), expected, "{mode}");
        assert!(app.global.pending_compose.is_none());
    }
}
