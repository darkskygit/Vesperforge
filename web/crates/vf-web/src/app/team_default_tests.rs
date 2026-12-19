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
fn a_page_run_from_a_team_opens_a_new_chat_and_closing_returns_to_the_team() {
    let launchpad = || {
        let app = launchpad_app();
        assert!(app.is_team_launchpad());
        app
    };
    let team = || active_team(image_models(), json!([member("lead", true, "model-a")]));
    for (start, origin) in [(Box::new(launchpad) as Box<dyn Fn() -> VfWebApp>, "launchpad"), (Box::new(team), "lead")] {
        let mut app = start();
        open_run_page(&mut app);
        assert_eq!(app.global_origin(), Some(origin));
        let run = super::plugin_runs::PluginRunRequest {
            op: "analyze-1".into(), instance: "audio/review/".into(), action: "footer/primary".into(),
            plugin: "audio".into(), tool: "analyze".into(), args: json!({}), summary: "Analyze audio".into(),
        };
        let mut intents = Vec::new();
        app.start_page_run(run, &mut intents);
        assert!(matches!(intents.as_slice(), [ClientIntent::OpenPluginRunSession { .. }]), "{origin}: {intents:?}");
        if origin == "launchpad" {
            assert!(app.is_team_launchpad(), "the launchpad stays a team");
        }

        app.load_path_snapshot(empty_session("fresh", image_models()));
        app.state.connection = crate::state::ConnectionStatus::Connected;
        intents.clear();
        app.settle_plugin_run_open("analyze-1", Some("fresh"), None, &mut intents);
        assert!(intents.iter().any(|intent| matches!(intent,
            ClientIntent::RunPluginTool { command: vf_harness_proto::events::KernelCommand::RunPluginTool { addr, .. }, .. }
            if addr.session == "fresh")), "{origin}: {intents:?}");
        assert_eq!(app.global.origin.as_deref(), Some(origin));
        assert_eq!(app.global_origin(), Some(origin));
        assert_eq!(app.state.toast.as_ref().map(|toast| toast.text.as_str()), Some("Running in a new chat"));
        assert_eq!(app.page_run_action("audio/review/").map(|(action, _)| action), Some("footer/primary"));

        intents.clear();
        app.return_from_global(&mut intents);
        assert!(app.global.route.is_none());
        let returned = intents.iter().any(|intent| match intent {
            ClientIntent::OpenTeam { team_id } => origin == "lead" && *team_id == 4,
            ClientIntent::CheckoutBranch { session_uid, .. } => origin == "launchpad" && session_uid == origin,
            _ => false,
        });
        assert!(returned, "{origin}: {intents:?}");
    }
}

fn listed(uid: &str, archived: bool) -> vf_harness_proto::session::SessionSummary {
    serde_json::from_value(json!({
        "uid": uid, "workspace": "/work/release", "title": uid, "archived": archived, "meta_rev": 1,
        "branch_count": 1, "preview": "", "status": "idle", "updated_ms": 0,
    }))
    .unwrap_or_else(|err| panic!("row: {err}"))
}

#[test]
fn a_page_run_keeps_its_new_chat_when_the_origin_is_archived_or_gone() {
    for archived_locally in [true, false] {
        let mut app = launchpad_app();
        open_run_page(&mut app);
        let run = |op: &str| super::plugin_runs::PluginRunRequest {
            op: op.into(), instance: "audio/review/".into(), action: "footer/primary".into(),
            plugin: "audio".into(), tool: "analyze".into(), args: json!({}), summary: "Analyze audio".into(),
        };
        let mut intents = Vec::new();
        app.start_page_run(run("analyze-1"), &mut intents);
        app.load_path_snapshot(empty_session("fresh", image_models()));
        app.state.connection = crate::state::ConnectionStatus::Connected;
        app.settle_plugin_run_open("analyze-1", Some("fresh"), None, &mut intents);
        app.settle_plugin_run_reply("fresh", "analyze-1", Some(7), None, false, &mut intents);
        app.settle_page_run_closed("fresh", "main", 7);
        let page = |rows| vf_harness_proto::session::SessionPage { sessions: rows, archived_count: 0, next: None };
        app.sessions.apply_page(page(vec![listed("launchpad", false), listed("fresh", false)]), 0, Some("fresh"));
        assert_eq!(app.global_origin(), Some("launchpad"));
        if archived_locally {
            app.sessions.apply_update(listed("launchpad", true));
        } else {
            app.sessions.apply_page(page(vec![listed("fresh", false)]), 0, Some("fresh"));
            assert!(!app.sessions.has_more);
        }
        assert_eq!(app.global_origin(), Some("fresh"), "archived locally {archived_locally}");

        intents.clear();
        app.start_page_run(run("analyze-2"), &mut intents);
        assert!(matches!(intents.as_slice(), [ClientIntent::RunPluginTool { session_uid, .. }] if session_uid == "fresh"),
            "archived locally {archived_locally}: {intents:?}");
        intents.clear();
        app.return_from_global(&mut intents);
        assert!(matches!(intents.as_slice(), [ClientIntent::ReturnFromGlobal]), "archived locally {archived_locally}: {intents:?}");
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

fn team_row(uid: &str) -> vf_harness_proto::session::SessionSummary {
    let mut row = listed(uid, false);
    row.team = Some(vf_harness_proto::session::TeamListing { id: 4, members: 1, running_members: 0, last_from: None });
    row
}

fn run_in_new_chat(app: &mut VfWebApp) {
    open_run_page(app);
    let run = super::plugin_runs::PluginRunRequest {
        op: "analyze-1".into(), instance: "audio/review/".into(), action: "footer/primary".into(),
        plugin: "audio".into(), tool: "analyze".into(), args: json!({}), summary: "Analyze audio".into(),
    };
    let mut intents = Vec::new();
    app.start_page_run(run, &mut intents);
    app.load_path_snapshot(empty_session("fresh", image_models()));
    app.state.connection = crate::state::ConnectionStatus::Connected;
    app.settle_plugin_run_open("analyze-1", Some("fresh"), None, &mut intents);
    assert_eq!(app.global.run_session.as_deref(), Some("fresh"));
    assert!(app.global.route.is_some());
}

#[test]
fn compose_from_a_run_chat_lands_in_the_origin_team_once_it_loads() {
    let team = || {
        let mut app = active_team(image_models(), json!([member("lead", true, "model-a")]));
        run_in_new_chat(&mut app);
        page_images(&mut app, &[(image_hash(1), "image/png")]);
        app
    };
    let team_snapshot = || serde_json::from_value::<team::TeamSnapshot>(json!({
        "team": 4, "lead": "lead", "members": [member("lead", true, "model-a")],
    })).unwrap_or_else(|err| panic!("team: {err}"));
    for detour in [false, true] {
        let mut app = team();
        let images = app.view_attachments("audio", &json!([image_hash(1)]));
        let mut intents = Vec::new();
        app.compose_from_view("Discuss".into(), Some(images), false, &mut intents);
        assert!(intents.iter().any(|intent| matches!(intent, ClientIntent::OpenTeam { team_id: 4 })), "{intents:?}");
        assert!(app.composer.draft_for("fresh", "main").attachments.is_empty(), "the run chat keeps no draft");
        if detour {
            app.load_path_snapshot(empty_session("elsewhere", image_models()));
        } else {
            app.load_path_snapshot(empty_session("lead", image_models()));
        }
        app.frame_intents.clear();
        app.load_team_snapshot(team_snapshot());
        let draft = app.composer.draft_for("team:4", "main");
        if detour {
            assert!(draft.text.is_empty() && draft.attachments.is_empty(), "another address drops the draft");
        } else {
            assert_eq!((draft.text.as_str(), ready_hashes(&draft.attachments)), ("Discuss", vec![image_hash(1)]));
            assert!(app.frame_intents.iter().any(|intent| matches!(intent, ClientIntent::FocusComposerAtEnd)));
        }
        assert!(app.global.pending_compose.is_none());
    }

    let mut app = team();
    app.compose_from_view("Discuss".into(), None, false, &mut Vec::new());
    assert!(app.global.pending_compose.is_some());
    app.fail_connection(crate::state::ConnectionStatus::Error { message: "Offline".into() }, 0);
    assert!(app.global.pending_compose.is_none(), "a failed load drops the held draft");

    let mut app = team();
    let page = vf_harness_proto::session::SessionPage { sessions: vec![team_row("lead"), listed("fresh", false)],
        archived_count: 0, next: None };
    app.sessions.apply_page(page, 0, Some("fresh"));
    app.global.origin_team = None;
    let mut intents = Vec::new();
    app.compose_from_view("Discuss".into(), None, false, &mut intents);
    assert!(intents.iter().any(|intent| matches!(intent, ClientIntent::OpenTeam { team_id: 4 })), "the row names the team");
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

#[test]
fn page_runs_reuse_the_newest_live_plugin_chat_of_the_workspace() {
    let row = |uid: &str, title: &str, workspace: &str, archived: bool, updated_ms: i64| {
        let mut row = listed(uid, archived);
        (row.title, row.workspace, row.updated_ms) = (title.into(), workspace.into(), updated_ms);
        row
    };
    let mut studio_team = team_row("studio-team");
    (studio_team.title, studio_team.updated_ms) = ("Studio".into(), 40);
    let reusable = || vec![row("studio-old", "Studio", "/work/release", false, 5),
        row("studio-new", "Studio", "/work/release", false, 9), row("studio-archived", "Studio", "/work/release", true, 20),
        row("studio-away", "Studio", "/other", false, 30), studio_team.clone()];
    for (rows, reused, running) in [
        (reusable(), Some("studio-new"), false),
        (reusable(), Some("studio-new"), true),
        (vec![row("studio-archived", "Studio", "/work/release", true, 20), row("notes", "Notes", "/work/release", false, 9)], None, false),
    ] {
        let mut app = active_team(image_models(), json!([member("lead", true, "model-a")]));
        let mut sessions = vec![team_row("lead")];
        sessions.extend(rows);
        app.sessions.apply_page(vf_harness_proto::session::SessionPage { sessions, archived_count: 0, next: None }, 0, Some("lead"));
        open_run_page(&mut app);
        app.state.plugin_registrations.get_mut("audio").unwrap_or_else(|| panic!("audio")).title = Some("Studio".into());
        let run = super::plugin_runs::PluginRunRequest {
            op: "analyze-1".into(), instance: "audio/review/".into(), action: "footer/primary".into(),
            plugin: "audio".into(), tool: "analyze".into(), args: json!({}), summary: "Analyze audio".into(),
        };
        let mut intents = Vec::new();
        app.start_page_run(run, &mut intents);
        assert!(matches!(intents.as_slice(), [ClientIntent::OpenPluginRunSession { cwd, session_uid, .. }]
            if cwd == "/work/release" && session_uid.as_deref() == reused), "{reused:?}: {intents:?}");
        let opened = reused.unwrap_or("fresh");
        app.load_path_snapshot(empty_session(opened, image_models()));
        app.state.connection = crate::state::ConnectionStatus::Connected;
        if running {
            app.state.active_runs.insert("main".into(), crate::state::ActiveRunState {
                run_id: 2, epoch: 1, phase: RunPhase::Running, turn_key: None, resume_turn_key: None, started_ms: 0,
                elapsed_s: 0, streaming_text: String::new(), streaming_reasoning: String::new(),
                reasoning_collapsed: false, active_tool_count: 0, progress: None,
            });
        }
        intents.clear();
        app.settle_plugin_run_open("analyze-1", Some(opened), None, &mut intents);
        let renamed = intents.iter().find_map(|intent| match intent {
            ClientIntent::UpdateSession { title, .. } => title.clone(),
            _ => None,
        });
        assert_eq!(renamed.as_deref(), reused.xor(Some("Studio")), "{reused:?}: {intents:?}");
        let sent = intents.iter().any(|intent| matches!(intent, ClientIntent::RunPluginTool { session_uid, .. } if session_uid == opened));
        assert_eq!(sent, !running, "a busy reused chat queues the run");
        assert_eq!(app.composer.front_queued(opened, "main").is_some(), running);
        let toast = if reused.is_some() { "Running in Studio" } else { "Running in a new chat" };
        assert_eq!(app.state.toast.as_ref().map(|toast| toast.text.as_str()), Some(toast));
        assert_eq!(app.global.origin.as_deref(), Some("lead"));
        assert_eq!(app.global.origin_team, Some(4));
    }
}

fn studio_row(uid: &str, updated_ms: i64) -> vf_harness_proto::session::SessionSummary {
    let mut row = listed(uid, false);
    (row.title, row.updated_ms) = ("Studio".into(), updated_ms);
    row
}

fn studio_run(op: &str) -> super::plugin_runs::PluginRunRequest {
    super::plugin_runs::PluginRunRequest {
        op: op.into(), instance: "audio/review/".into(), action: "footer/primary".into(),
        plugin: "audio".into(), tool: "analyze".into(), args: json!({}), summary: "Analyze audio".into(),
    }
}

fn open_studio_page(app: &mut VfWebApp) {
    open_run_page(app);
    app.state.plugin_registrations.get_mut("audio").unwrap_or_else(|| panic!("audio")).title = Some("Studio".into());
}

fn plan_mode(app: &mut VfWebApp) {
    app.state.permissions.as_mut().unwrap_or_else(|| panic!("permissions")).mode = crate::state::PermissionMode::Plan;
}

fn opened_with(intents: &[ClientIntent]) -> Option<Option<String>> {
    intents.iter().find_map(|intent| match intent {
        ClientIntent::OpenPluginRunSession { session_uid, .. } => Some(session_uid.clone()),
        _ => None,
    })
}

#[test]
fn a_plan_mode_chat_is_never_reused_and_a_declining_reuse_opens_a_new_chat() {
    let page = |sessions| vf_harness_proto::session::SessionPage { sessions, archived_count: 0, next: None };

    // The open conversation declined the run, so the older plugin chat takes it.
    let mut app = launchpad_app();
    app.load_path_snapshot(empty_session("studio-new", image_models()));
    plan_mode(&mut app);
    app.sessions.apply_page(page(vec![studio_row("studio-new", 9), studio_row("studio-old", 5)]), 0, Some("studio-new"));
    open_studio_page(&mut app);
    let mut intents = Vec::new();
    app.start_page_run(studio_run("analyze-1"), &mut intents);
    assert_eq!(opened_with(&intents), Some(Some("studio-old".into())), "{intents:?}");

    // A reused chat in Plan mode or archived meanwhile falls back to a new chat once.
    for archived in [false, true] {
        let mut app = active_team(image_models(), json!([member("lead", true, "model-a")]));
        app.sessions.apply_page(page(vec![team_row("lead"), studio_row("studio-new", 9)]), 0, Some("lead"));
        open_studio_page(&mut app);
        let mut intents = Vec::new();
        app.start_page_run(studio_run("analyze-1"), &mut intents);
        assert_eq!(opened_with(&intents), Some(Some("studio-new".into())));
        app.load_path_snapshot(empty_session("studio-new", image_models()));
        app.state.connection = crate::state::ConnectionStatus::Connected;
        if archived {
            app.state.session.as_mut().unwrap_or_else(|| panic!("session")).archived = true;
        } else {
            plan_mode(&mut app);
        }
        intents.clear();
        app.settle_plugin_run_open("analyze-1", Some("studio-new"), None, &mut intents);
        assert!(matches!(intents.as_slice(), [ClientIntent::OpenPluginRunSession { session_uid: None, .. }]),
            "archived {archived}: {intents:?}");
        assert_eq!(app.page_run_action("audio/review/").map(|(_, phase)| phase),
            Some(crate::view_renderer::PageRunPhase::Opening));
        assert!(app.global.run_session.is_none());
        assert_eq!((app.global.origin.as_deref(), app.global.origin_team), (Some("lead"), Some(4)));
        app.load_path_snapshot(empty_session("fresh", image_models()));
        intents.clear();
        app.settle_plugin_run_open("analyze-1", Some("fresh"), None, &mut intents);
        assert!(intents.iter().any(|intent| matches!(intent, ClientIntent::UpdateSession { title: Some(title), .. } if title == "Studio")));
        assert!(intents.iter().any(|intent| matches!(intent, ClientIntent::RunPluginTool { session_uid, .. } if session_uid == "fresh")));
    }
}

#[test]
fn a_reused_chat_keeps_its_queue_order_and_can_recover_from_a_stale_session() {
    let page = |sessions| vf_harness_proto::session::SessionPage { sessions, archived_count: 0, next: None };
    let reuse = || {
        let mut app = active_team(image_models(), json!([member("lead", true, "model-a")]));
        app.sessions.apply_page(page(vec![team_row("lead"), studio_row("studio-new", 9)]), 0, Some("lead"));
        open_studio_page(&mut app);
        let mut intents = Vec::new();
        app.start_page_run(studio_run("analyze-1"), &mut intents);
        app.load_path_snapshot(empty_session("studio-new", image_models()));
        app.state.connection = crate::state::ConnectionStatus::Connected;
        app
    };

    let mut app = reuse();
    app.composer.enqueue_plugin_run("studio-new", "main", PluginRunRequest { instance: "audio/other/".into(), ..studio_run("earlier") });
    let mut intents = Vec::new();
    app.settle_plugin_run_open("analyze-1", Some("studio-new"), None, &mut intents);
    let sent: Vec<_> = intents.iter().filter_map(|intent| match intent {
        ClientIntent::RunPluginTool { command: vf_harness_proto::events::KernelCommand::RunPluginTool { op, .. }, .. } => Some(op.0.clone()),
        _ => None,
    }).collect();
    assert_eq!(sent, ["earlier"], "queued work goes first");
    assert!(app.composer.queued_plugin_run("studio-new", "main", "audio/review/").is_some());

    let mut app = reuse();
    let mut intents = Vec::new();
    app.settle_plugin_run_open("analyze-1", Some("studio-new"), None, &mut intents);
    assert!(intents.iter().any(|intent| matches!(intent, ClientIntent::RunPluginTool { session_uid, .. } if session_uid == "studio-new")));
    intents.clear();
    app.settle_plugin_run_reply("studio-new", "analyze-1", None, None, true, &mut intents);
    assert_eq!(opened_with(&intents), Some(None), "a reused chat is not opened, so a stale one recovers: {intents:?}");
}
