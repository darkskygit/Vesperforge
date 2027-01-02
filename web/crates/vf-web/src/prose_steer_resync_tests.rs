use serde_json::json;
use vf_gpui::scene::{DrawCommand, SceneBuilder};
use vf_gpui::text::CachedTextMeasurer;
use vf_gpui::theme::ThemeMode;
use vf_harness_proto::events::{Envelope, ServerEvent};
use vf_harness_proto::tree::SessionAddr;

use crate::app::{EVENT_RESYNC_BRANCH, VfWebApp};
use crate::prose::{self, ProseStreamCache, Surface};
use crate::state::ClientIntent;
use crate::tokens::Palette2026;

#[test]
fn prompt_surface_mixes_markdown_with_mentions_and_leading_command_only_outside_code_and_links() {
    let measurer = CachedTextMeasurer::new();
    let pal = Palette2026::for_mode(ThemeMode::Light);
    let mut scene = SceneBuilder::new(800.0, 600.0, 1.0);
    scene.begin_selectable_text();
    let src = "/audit Check **bold** and @src/lib.rs:L42 plus `@in_code` and [link @in_link](https://example.com) and /etc/hosts";
    let h = prose::render(&mut scene, &pal, &measurer, src, 0.0, 0.0, 600.0, None, Surface::Prompt);
    assert!(h > 0.0);
    let frame = scene.finish();
    let changes_hits: Vec<&str> = frame
        .hit_regions
        .iter()
        .filter(|r| r.action == "topbar:changes")
        .map(|r| r.payload.as_str())
        .collect();
    assert_eq!(changes_hits, vec!["src/lib.rs"]);
    assert!(frame.hit_regions.iter().any(|r| r.action == "prose:link" && r.payload == "https://example.com"));
    let texts: Vec<&str> = frame.all_commands().filter_map(|cmd| match cmd {
        DrawCommand::Text { text, .. } => Some(text.as_str()),
        _ => None,
    }).collect();
    assert!(texts.iter().any(|t| *t == "/audit"));
    assert!(texts.iter().any(|t| *t == "bold"));
    assert!(!texts.iter().any(|t| t.contains("**")));

    // Thought surface caps headings at 13-14px Medium and promotes bold/code to fg1.
    let mut thought_scene = SceneBuilder::new(800.0, 600.0, 1.0);
    prose::render(
        &mut thought_scene,
        &pal,
        &measurer,
        "# Top\n## Sub\nRegular **strong** `code`",
        0.0,
        0.0,
        500.0,
        None,
        Surface::Thought,
    );
    let thought_frame = thought_scene.finish();
    let fg1 = pal.fg1.to_css();
    let fg2 = pal.fg2.to_css();
    let mut saw_h1 = false;
    let mut saw_h2 = false;
    let mut saw_bold = false;
    let mut saw_reg = false;
    for cmd in thought_frame.all_commands() {
        if let DrawCommand::Text { text, size, weight, color, .. } = cmd {
            match text.as_str() {
                "Top" => {
                    assert_eq!(*size, 14.0);
                    assert_eq!(*weight, 500);
                    saw_h1 = true;
                }
                "Sub" => {
                    assert_eq!(*size, 13.0);
                    assert_eq!(*weight, 500);
                    saw_h2 = true;
                }
                "strong" => {
                    assert_eq!(*color, fg1);
                    saw_bold = true;
                }
                t if t.contains("Regular") => {
                    assert_eq!(*color, fg2);
                    saw_reg = true;
                }
                _ => {}
            }
        }
    }
    assert!(saw_h1 && saw_h2 && saw_bold && saw_reg);
}

#[test]
fn clipped_markdown_handles_unclosed_code_fence_and_expands_cleanly() {
    let measurer = CachedTextMeasurer::new();
    let pal = Palette2026::for_mode(ThemeMode::Light);
    let mut body = String::from("Intro line\n\n```rust\n");
    for i in 0..20 {
        body.push_str(&format!("let x_{i} = {i};\n"));
    }
    let mut clipped_scene = SceneBuilder::new(800.0, 600.0, 1.0);
    let clip = prose::render_clipped(
        &mut clipped_scene, &pal, &measurer, &body, 0.0, 0.0, 480.0, Surface::Prompt, Some(6),
    );
    assert!(clip.hidden_lines > 0, "unclosed fence must report hidden lines");
    let mut full_scene = SceneBuilder::new(800.0, 600.0, 1.0);
    let full = prose::render_clipped(
        &mut full_scene, &pal, &measurer, &body, 0.0, 0.0, 480.0, Surface::Prompt, None,
    );
    assert_eq!(full.hidden_lines, 0);
    assert!(full.height > clip.height + 100.0);
    let clipped_frame = clipped_scene.finish();
    assert!(clipped_frame.all_commands().any(|c| matches!(c, DrawCommand::Text { text, .. } if text == "rust")));

    // Anti-sliver hysteresis: <= cap + 1.5 * base_line_h shows full content without clipping.
    let short = "Line 1\nLine 2\nLine 3\nLine 4\nLine 5\nLine 6\nLine 7";
    let mut short_scene = SceneBuilder::new(800.0, 600.0, 1.0);
    let short_clip = prose::render_clipped(
        &mut short_scene, &pal, &measurer, short, 0.0, 0.0, 480.0, Surface::Prompt, Some(6),
    );
    assert_eq!(short_clip.hidden_lines, 0);
}

#[test]
fn prose_stream_cache_matches_full_layout_twin_oracle_and_scales_to_50kb() {
    let measurer = CachedTextMeasurer::new();
    let pal = Palette2026::for_mode(ThemeMode::Light);
    let mut doc = String::from("# Heading\n\nFirst **bold** paragraph with `code`.\n\n- item one\n- item two\n\n- item three\n\n> quoted line\n\n```rust\n");
    for i in 0..80 {
        doc.push_str(&format!("let v{i} = {i} + 1;\n"));
    }
    doc.push_str("```\n\nTrailing paragraph after closed fence.\n\n```python\n");
    for i in 0..70 {
        doc.push_str(&format!("x_{i} = {i}\n"));
    }

    let mut cache = ProseStreamCache::default();
    let mut offset = 0;
    let step = 37;
    while offset < doc.len() {
        let mut next = (offset + step).min(doc.len());
        while next < doc.len() && !doc.is_char_boundary(next) {
            next += 1;
        }
        cache.update(&doc[..next], 420.0, Surface::Thought, &measurer);
        offset = next;
    }
    let oracle = prose::layout(&measurer, &doc, 420.0, Surface::Thought);
    let actual = cache.to_layout();
    assert_eq!(actual, oracle, "incremental ProseStreamCache must match full layout item-for-item");

    // 50 KB streaming document: verify windowed painting emits only viewport items.
    let mut big = String::with_capacity(55_000);
    for p in 0..420 {
        big.push_str(&format!("Paragraph {p}: reviewing **token** layout with `inline_{p}` and structured markdown details for streaming viewport.\n\n"));
    }
    big.push_str("```rust\n");
    for i in 0..200 {
        big.push_str(&format!("fn step_{i}() -> usize {{ {i} * 2 }}\n"));
    }
    assert!(big.len() >= 50_000);
    let mut big_cache = ProseStreamCache::default();
    let split = big.len() - 400;
    let split = (split..=big.len()).find(|&i| big.is_char_boundary(i)).unwrap_or(big.len());
    big_cache.update(&big[..split], 460.0, Surface::Thought, &measurer);
    big_cache.update(&big, 460.0, Surface::Thought, &measurer);
    let big_oracle = prose::layout(&measurer, &big, 460.0, Surface::Thought);
    assert!((big_cache.height - big_oracle.height).abs() < 0.01);

    let mut win_scene = SceneBuilder::new(600.0, 300.0, 1.0);
    big_cache.paint_window(&mut win_scene, &pal, 0.0, 0.0, big_cache.height * 0.5, 220.0);
    let win_frame = win_scene.finish();
    let drawn_texts = win_frame.all_commands().filter(|c| matches!(c, DrawCommand::Text { .. })).count();
    assert!(drawn_texts > 0 && drawn_texts < 60, "windowed paint drew {drawn_texts} text commands");
}

#[test]
fn deck_bg_focuses_during_active_run_and_team_peek_syncs_targets_safely() {
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.set_reduced_motion(true);
    app.load_team_snapshot(serde_json::from_value(json!({
        "team": 1,
        "lead": "s-lead",
        "members": [
            {"session": "s-lead", "name": "Lead", "lead": true, "status": "active", "run": {"id": 9, "epoch": 1, "status": "running"}},
            {"session": "s-scout", "name": "Scout", "lead": false, "status": "active"},
            {"session": "s-done", "name": "Retired", "lead": false, "status": "exited"}
        ],
        "main": []
    })).expect("team snapshot"));
    app.load_team_lead_path(serde_json::from_value(json!({
        "addr": {"session": "s-lead", "branch": "main"},
        "head": 1,
        "rev": 1,
        "run": {"id": 9, "epoch": 1, "status": "running"},
        "nodes": [{"id": 1, "session_uid": "s-lead", "kind": "user", "body": "go", "created_ms": 1}]
    })).expect("lead path"));

    // Clicking deck:bg while streaming closes local popovers and focuses composer.
    app.composer.focused = false;
    app.composer.model_menu_open = true;
    app.composer.usage_popover_open = true;
    app.permission_menu_open = true;
    let mut intents = Vec::new();
    app.handle_hit_action("deck:bg", "", &mut intents);
    assert!(app.composer.focused);
    assert!(!app.composer.model_menu_open);
    assert!(!app.composer.usage_popover_open);
    assert!(!app.permission_menu_open);
    assert!(intents.contains(&ClientIntent::FocusComposer));

    // Clicking team:peek on an active member syncs selected_targets when draft is empty.
    intents.clear();
    app.handle_hit_action("team:peek", "s-scout", &mut intents);
    assert_eq!(app.team.as_ref().expect("team").selected_targets, vec!["s-scout"]);

    // Returning to team overview via inspector:tab resets selected_targets to lead when draft is empty.
    app.handle_hit_action("inspector:tab", "team", &mut intents);
    assert_eq!(app.team.as_ref().expect("team").selected_targets, vec!["lead"]);

    // Retired member does not overwrite selected_targets.
    app.handle_hit_action("team:peek", "s-done", &mut intents);
    assert_eq!(app.team.as_ref().expect("team").selected_targets, vec!["lead"]);

    // Non-empty draft protects user-selected target on both peek and overview return.
    app.handle_hit_action("team:peek", "s-scout", &mut intents);
    assert_eq!(app.team.as_ref().expect("team").selected_targets, vec!["s-scout"]);
    app.composer.set_draft_text("s-lead", "main", "Hold on, check line 42".to_owned());
    app.handle_hit_action("team:peek", "s-lead", &mut intents);
    assert_eq!(app.team.as_ref().expect("team").selected_targets, vec!["s-scout"]);
    app.handle_hit_action("inspector:tab", "team", &mut intents);
    assert_eq!(app.team.as_ref().expect("team").selected_targets, vec!["s-scout"]);
}

#[test]
fn node_committed_parent_gap_triggers_branch_resync_for_lead_and_member_peek() {
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.load_team_snapshot(serde_json::from_value(json!({
        "team": 1,
        "lead": "s-lead",
        "members": [
            {"session": "s-lead", "name": "Lead", "lead": true, "status": "active"},
            {"session": "s-scout", "name": "Scout", "lead": false, "status": "active"}
        ],
        "main": []
    })).expect("team"));
    app.load_team_lead_path(serde_json::from_value(json!({
        "addr": {"session": "s-lead", "branch": "main"},
        "head": 1,
        "rev": 1,
        "nodes": [{"id": 1, "session_uid": "s-lead", "kind": "user", "body": "start", "created_ms": 1}]
    })).expect("lead path"));

    // Gap event: parent_id = 2 while branch head = 1.
    let gap_env = Envelope {
        seq: Some(5),
        run: None,
        addr: SessionAddr { session: "s-lead".to_owned(), branch: "main".to_owned() },
        ev: ServerEvent::NodeCommitted {
            session_uid: "s-lead".to_owned(),
            branch_id: "main".to_owned(),
            node: serde_json::from_value(json!({
                "id": 3, "session_uid": "s-lead", "parent_id": 2,
                "kind": "assistant", "body": "after gap", "created_ms": 3
            })).expect("gap node"),
        },
    };
    let flags = app.ingest_wire_event(gap_env);
    assert_ne!(flags & EVENT_RESYNC_BRANCH, 0, "lead parent gap must signal branch resync");

    // Reloading full snapshot heals head and clears gap flag.
    app.load_team_lead_path(serde_json::from_value(json!({
        "addr": {"session": "s-lead", "branch": "main"},
        "head": 3,
        "rev": 3,
        "nodes": [
            {"id": 1, "session_uid": "s-lead", "kind": "user", "body": "start", "created_ms": 1},
            {"id": 2, "session_uid": "s-lead", "parent_id": 1, "kind": "reasoning", "body": "plan", "created_ms": 2},
            {"id": 3, "session_uid": "s-lead", "parent_id": 2, "kind": "assistant", "body": "after gap", "created_ms": 3}
        ]
    })).expect("healed lead path"));
    assert_eq!(app.state.branches.get("main").and_then(|b| b.head_node_id), Some(3));
    assert!(!app.state.branch_gap_resync);

    // Same parent gap detection on MemberPeek stream.
    app.handle_hit_action("team:peek", "s-scout", &mut Vec::new());
    app.load_peek_stream("s-scout", serde_json::from_value(json!({
        "addr": {"session": "s-scout", "branch": "main"},
        "head": 10,
        "rev": 1,
        "nodes": [{"id": 10, "session_uid": "s-scout", "kind": "user", "body": "task", "created_ms": 10}]
    })).expect("peek path"));
    let peek_gap = Envelope {
        seq: Some(9),
        run: None,
        addr: SessionAddr { session: "s-scout".to_owned(), branch: "main".to_owned() },
        ev: ServerEvent::NodeCommitted {
            session_uid: "s-scout".to_owned(),
            branch_id: "main".to_owned(),
            node: serde_json::from_value(json!({
                "id": 12, "session_uid": "s-scout", "parent_id": 11,
                "kind": "assistant", "body": "peek after gap", "created_ms": 12
            })).expect("peek gap node"),
        },
    };
    let peek_flags = app.ingest_peek_event("s-scout", peek_gap);
    assert_ne!(peek_flags & EVENT_RESYNC_BRANCH, 0, "member peek parent gap must signal branch resync");
}

#[test]
fn scroll_thought_detaches_stick_bottom_when_max_scroll_is_below_line_height() {
    use crate::stream::{StreamFold, ThoughtScroll};

    let mut fold = StreamFold::default();
    fold.thought_scrolls.insert(
        7,
        ThoughtScroll {
            offset_px: 4.0,
            stick_bottom: true,
            max_scroll: 4.0,
            last_scroll_ms: None,
        },
    );

    assert!(fold.scroll_thought(7, -120.0, 1_000));
    let up = fold.thought_scrolls.get(&7).expect("scroll state");
    assert_eq!(up.offset_px, 0.0);
    assert!(!up.stick_bottom, "scrolling to top must detach stick_bottom even when max_scroll < line_h");

    assert!(!fold.scroll_thought(7, -120.0, 1_020));
    let still_top = fold.thought_scrolls.get(&7).expect("scroll state");
    assert_eq!(still_top.offset_px, 0.0);
    assert!(!still_top.stick_bottom);

    assert!(fold.scroll_thought(7, 120.0, 1_050));
    let down = fold.thought_scrolls.get(&7).expect("scroll state");
    assert_eq!(down.offset_px, 4.0);
    assert!(down.stick_bottom, "scrolling back down to bottom must restore stick_bottom");
}

#[test]
fn expanded_thought_absorbs_micro_overflow_and_scrolls_without_snap_back() {
    use crate::app::UiEvent;

    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.set_reduced_motion(true);
    app.load_path_snapshot(
        serde_json::from_value(json!({
            "addr": {"session": "thought-micro", "branch": "main"},
            "head": 1,
            "rev": 1,
            "last_seq": 1,
            "title": "Micro overflow",
            "nodes": [
                {"id": 1, "session_uid": "thought-micro", "parent_id": null, "kind": "user", "body": "Think carefully.", "created_ms": 1000}
            ]
        }))
        .expect("snapshot"),
    );

    let send_ev = |app: &mut VfWebApp, ev: serde_json::Value| {
        let env: Envelope = serde_json::from_value(json!({
            "addr": {"session": "thought-micro", "branch": "main"},
            "ev": ev
        }))
        .expect("envelope");
        app.ingest_wire_event(env);
    };

    send_ev(&mut app, json!({"type": "run_state", "session_uid": "thought-micro", "branch_id": "main", "run_id": 1, "epoch": 1, "phase": "running"}));

    // Five 2-line paragraphs: 10 * 18px + 4 * 10px block gaps = 220px (max_h + 4px).
    let micro_body = (1..=5)
        .map(|i| format!("MicroPara{i} line A  \nMicroPara{i} line B"))
        .collect::<Vec<_>>()
        .join("\n\n");
    send_ev(&mut app, json!({"type": "reasoning_delta", "session_uid": "thought-micro", "branch_id": "main", "run_id": 1, "epoch": 1, "delta": micro_body}));
    app.fold.toggle_step(0, 1_000);
    app.set_now_ms(1_016);
    let micro_frame = app.render_frame(1440.0, 900.0, 2.0);
    let micro_h = app.fold.thought_wraps.get(&0).expect("thought cache").height;
    assert!((micro_h - 220.0).abs() < 0.5, "expected 220px micro overflow, got {micro_h}");
    assert!(
        !micro_frame.scene.hit_regions.iter().any(|h| h.action == "thought:scroll"),
        "micro overflow below one line must not clip or emit thought:scroll"
    );
    assert_eq!(app.fold.thought_scroll_bounds(0), None);

    // Append more paragraphs to cross max_h + line_h (234px).
    let extra = "\n\nMicroPara6 line A  \nMicroPara6 line B\n\nMicroPara7 line A  \nMicroPara7 line B";
    send_ev(&mut app, json!({"type": "reasoning_delta", "session_uid": "thought-micro", "branch_id": "main", "run_id": 1, "epoch": 1, "delta": extra}));
    app.set_now_ms(1_032);
    let scroll_frame = app.render_frame(1440.0, 900.0, 2.0);
    let hit = scroll_frame
        .scene
        .hit_regions
        .iter()
        .find(|h| h.action == "thought:scroll")
        .expect("overflow beyond max_h + line_h must emit thought:scroll");
    assert!((hit.rect.h - 216.0).abs() < 0.5, "expected 216px viewport, got {}", hit.rect.h);
    let (offset_before, max_scroll_before) = app.fold.thought_scroll_bounds(0).expect("scroll bounds");
    assert!(max_scroll_before >= 18.0, "expected max_scroll >= 18px, got {max_scroll_before}");
    assert!((offset_before - max_scroll_before).abs() < 0.5);

    let line_y = |frame: &crate::app::RenderedAppFrame, needle: &str| -> Option<f32> {
        frame.scene.all_commands().find_map(|cmd| match cmd {
            DrawCommand::Text { text, y, .. } if text.contains(needle) => Some(*y),
            _ => None,
        })
    };
    let y_before = line_y(&scroll_frame, "MicroPara5 line A").expect("para 5 visible before scroll");

    // Scroll up inside thought viewport: body shifts downward >= 18px and stays detached on further streaming tokens.
    app.set_now_ms(1_300);
    app.dispatch_ui_event(UiEvent::Wheel {
        x: hit.rect.x + hit.rect.w * 0.5,
        y: hit.rect.y + hit.rect.h * 0.5,
        delta_x: 0.0,
        delta_y: -120.0,
        delta_mode: 0,
    });
    app.set_now_ms(1_316);
    let scrolled_frame = app.render_frame(1440.0, 900.0, 2.0);
    let y_after = line_y(&scrolled_frame, "MicroPara5 line A").expect("para 5 visible after scroll");
    assert!(y_after - y_before >= 18.0, "expected body to shift down >= 18px, got {}", y_after - y_before);
    assert!(!app.fold.thought_scrolls.get(&0).expect("scroll state").stick_bottom);
    let offset_after_wheel = app.fold.thought_scrolls.get(&0).expect("scroll state").offset_px;

    // Additional streaming tokens must not snap scroll back to bottom.
    send_ev(&mut app, json!({"type": "reasoning_delta", "session_uid": "thought-micro", "branch_id": "main", "run_id": 1, "epoch": 1, "delta": "\n\nMicroPara8 line A  \nMicroPara8 line B"}));
    app.set_now_ms(1_332);
    let after_delta_frame = app.render_frame(1440.0, 900.0, 2.0);
    let scroll_after_delta = app.fold.thought_scrolls.get(&0).expect("scroll state");
    assert!(!scroll_after_delta.stick_bottom, "streaming tokens must not re-enable stick_bottom");
    assert!((scroll_after_delta.offset_px - offset_after_wheel).abs() < 0.5, "scroll offset must stay stable");
    let y_after_delta = line_y(&after_delta_frame, "MicroPara5 line A").expect("para 5 stays visible");
    assert!((y_after_delta - y_after).abs() < 0.5, "visible text position must not snap back");
}
