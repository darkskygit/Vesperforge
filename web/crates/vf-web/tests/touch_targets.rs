#![cfg(feature = "visual-fixture")]

use vf_gpui::input::{CursorKind, HitRegion, hit_test, hit_test_touch};
use vf_gpui::layout::Rect;
use vf_gpui::theme::ThemeMode;
use vf_harness_proto::events::{ServerEvent, ServerEventEnvelope};
use vf_harness_proto::jobs::{JobStatus, JobView};
use vf_harness_proto::models::Effort;
use vf_web::app::{UiEvent, VfWebApp};
use vf_web::state::InputModality;

fn touch_app(scene: &str) -> VfWebApp {
    assert!(vf_web::demo::DEMO_SCENES.contains(&scene));
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.set_reduced_motion(true);
    app.set_now_ms(1_000);
    app.set_input_modality(InputModality {
        coarse_pointer: true,
        can_hover: false,
    });
    app.load_demo_state(scene);
    app
}

fn center(rect: Rect) -> (f32, f32) {
    (rect.x + rect.w * 0.5, rect.y + rect.h * 0.5)
}

fn effective_cross(
    regions: &[HitRegion],
    target: &HitRegion,
    visible: Rect,
    viewport: Rect,
) -> (f32, f32) {
    let (x, y) = center(visible);
    let hits_target = |x, y| {
        viewport.contains(x, y)
            && hit_test_touch(regions, x, y).is_some_and(|hit| std::ptr::eq(hit, target))
    };
    if !hits_target(x, y) {
        return (0.0, 0.0);
    }
    // Count contiguous half-pixel cells from the visible center. Their midpoints
    // go through the live resolver with the original paint order and all barriers.
    let span = |dx: f32, dy: f32| {
        [-1.0, 1.0]
            .into_iter()
            .map(|direction| {
                (0..)
                    .take_while(|i| {
                        let d = (*i as f32 * 0.5 + 0.25) * direction;
                        hits_target(x + d * dx, y + d * dy)
                    })
                    .count() as f32
                    * 0.5
            })
            .sum()
    };
    (span(1.0, 0.0), span(0.0, 1.0))
}

fn is_covering_surface(hit: &HitRegion) -> bool {
    hit.cursor != CursorKind::Pointer || hit.action.is_empty()
}

fn covering_surface(regions: &[HitRegion], index: usize, rect: Rect) -> Option<usize> {
    regions
        .iter()
        .rposition(|hit| {
            is_covering_surface(hit)
                && hit.rect.contains(rect.x, rect.y)
                && hit.rect.contains(rect.x + rect.w, rect.y + rect.h)
        })
        .filter(|&cover| cover > index)
}

fn axis_pinched(
    target_span: f32,
    vis_start: f32,
    vis_end: f32,
    cov_start: f32,
    cov_end: f32,
    vp_start: f32,
    vp_end: f32,
) -> bool {
    let touches_cover = cov_start <= vis_start + 0.5 || cov_end >= vis_end - 0.5;
    if !touches_cover {
        return false;
    }
    if target_span >= 44.0 {
        return true;
    }
    (cov_start <= vis_start + 0.5 && vis_end >= vp_end - 0.5)
        || (cov_end >= vis_end - 0.5 && vis_start <= vp_start + 0.5)
}

fn partial_occlusion_cover(
    regions: &[HitRegion],
    index: usize,
    target: &HitRegion,
    visible: Rect,
    viewport: Rect,
    width: f32,
    height: f32,
) -> Option<usize> {
    if width >= 44.0 && height >= 44.0 {
        return None;
    }
    for (cover, hit) in regions.iter().enumerate().skip(index + 1).rev() {
        if !is_covering_surface(hit) {
            continue;
        }
        let overlap = visible.intersect(hit.rect);
        if overlap.w <= 0.0 || overlap.h <= 0.0 {
            continue;
        }
        let x_ok = width >= 44.0
            || axis_pinched(
                target.rect.w,
                visible.x,
                visible.x + visible.w,
                hit.rect.x,
                hit.rect.x + hit.rect.w,
                viewport.x,
                viewport.x + viewport.w,
            );
        let y_ok = height >= 44.0
            || axis_pinched(
                target.rect.h,
                visible.y,
                visible.y + visible.h,
                hit.rect.y,
                hit.rect.y + hit.rect.h,
                viewport.y,
                viewport.y + viewport.h,
            );
        if x_ok && y_ok {
            return Some(cover);
        }
    }
    None
}

fn floating_deck_bottom_gap_cover(
    regions: &[HitRegion],
    index: usize,
    visible: Rect,
    viewport: Rect,
    width: f32,
    height: f32,
) -> Option<usize> {
    if width < 44.0 || height >= 44.0 {
        return None;
    }
    let vp_bottom = viewport.y + viewport.h;
    if visible.y + visible.h < vp_bottom - 0.5 {
        return None;
    }
    regions.iter().enumerate().skip(index + 1).rev().find_map(|(cover, hit)| {
        let cover_bottom = hit.rect.y + hit.rect.h;
        let horiz_overlap = visible.x < hit.rect.x + hit.rect.w && hit.rect.x < visible.x + visible.w;
        (hit.id == "deck:bg"
            && horiz_overlap
            && cover_bottom < vp_bottom
            && vp_bottom - cover_bottom <= 16.0
            && visible.y >= cover_bottom - 0.5)
            .then_some(cover)
    })
}

fn is_named_touch_exception(target: &HitRegion, width: f32, height: f32) -> bool {
    match (target.action.as_str(), target.payload.as_str()) {
        ("sessions:toggle_group", _) | ("team:group", "retired" | "activity") => {
            width >= 200.0 && height >= 34.0
        }
        ("diff:line", _) => width >= 160.0 && height >= 19.0,
        _ => false,
    }
}

fn assert_surface_blocks(regions: &[HitRegion], cover: usize, visible: Rect, target: &HitRegion) {
    for dx in [0.0, 0.5, 1.0] {
        for dy in [0.0, 0.5, 1.0] {
            let x = visible.x + dx * visible.w;
            let y = visible.y + dy * visible.h;
            let hit = hit_test_touch(regions, x, y).expect("covering surface must absorb the tap");
            assert!(
                regions[cover..]
                    .iter()
                    .any(|region| std::ptr::eq(region, hit)),
                "{} let a tap at ({x}, {y}) through to {} over {}",
                regions[cover].id,
                hit.id,
                target.id,
            );
        }
    }
}

fn open_process_popover(app: &mut VfWebApp, w: f32, h: f32) {
    let session_uid = app.state.session.as_ref().unwrap().uid.clone();
    let branch_id = app.state.active_branch_id().unwrap().to_owned();
    for (call_node_id, command) in [(1, "cargo watch"), (2, "tail -f build.log")] {
        app.ingest_server_event(ServerEventEnvelope {
            seq: app.state.last_seq + 1,
            event: ServerEvent::JobUpdated {
                session_uid: session_uid.clone(),
                branch_id: branch_id.clone(),
                job: JobView {
                    job_id: format!("job-{call_node_id}"),
                    branch_id: branch_id.clone(),
                    call_node_id,
                    command: command.to_owned(),
                    started_ms: 1,
                    ended_ms: None,
                    status: JobStatus::Running,
                    tail_lines: Vec::new(),
                },
            },
        });
    }
    let frame = app.render_frame(w, h, 2.0);
    let hits = &frame.scene.hit_regions;
    let toggle = hits
        .iter()
        .find(|hit| hit.action == "proc:toggle")
        .expect("running jobs must have a process chip");
    let (x, y) = center(toggle.rect);
    assert_eq!(hit_test_touch(hits, x, y), Some(toggle));
    tap(app, x, y);
}

#[test]
fn pg10_coarse_pointer_targets() {
    const VIEWPORTS: [(f32, f32); 3] = [(390.0, 844.0), (640.0, 844.0), (1024.0, 768.0)];
    const SCENES: &[&str] = &[
        "active",
        "lightbox-compare-2up",
        "lightbox-compare-4up",
        "lightbox-compare-zoom",
        "launchpad-resident",
        "approval-split",
        "approval-split-menu-bottom",
        "ask-card-focused",
        "ask-card-long-detail",
        "hover-four-classes",
        "rail-groups",
        "rail-menu-export",
        "error-recovery",
        "slash-with-skills",
        "host-menu-plugins",
        "global-draft-replaced",
        "global-page-direct",
        "global-page-return",
        "global-rail-eight",
        "global-rail-more",
        "global-rail-one",
        "global-rail-safe",
        "global-rail-three",
        "global-settings-empty",
        "global-settings-general",
        "global-settings-menu",
        "global-settings-plugins",
        "global-settings-plugins-direct",
        "global-workbench",
        "global-workbench-folded",
        "global-workbench-menu",
        "global-workbench-multiselect",
        "global-workbench-running",
        "global-workbench-search",
        "global-workbench-search-empty",
        "global-workbench-single-select",
        "plugin-view-home-devices",
        "plugin-view-studio-recipe",
        "changes-apply-header",
        "archive-running-session",
        "team-archive-confirm",
        "team-retire-confirm",
        "changes-line-selected",
        "changes-file-actions",
        "drawer-narrow-details",
        "drawer-narrow-team",
        "tree-reply-heading",
        "cmdk-prefix-slash",
        "active-process-popover",
        "model-menu-3-states",
        "plugin-view-studio-gallery",
        "plugin-view-studio-gallery-selected",
        "plugin-view-studio-adapters-open",
        "plugin-view-studio-image",
        "plugin-view-studio-library-single",
        "plugin-view-studio-library-agent",
        "plugin-view-studio-multi",
        "plugin-view-studio-parameters",
        "plugin-view-studio-slot-menu",
        "plugin-view-studio-untitled",
        "dialog-keycap",
        "dialog-trust-error",
        "dialog-trust-error-long",
        "rollback-button-focused",
        "rollback-conflict-drawer",
        "tree-rewind-plain",
        "tree-rewind-other-line",
    ];
    let mut regressions = Vec::new();
    for &scene in SCENES {
        let fixture = match scene {
            "active-process-popover" => "active",
            "changes-line-selected" | "changes-file-actions" => "changes-apply-header",
            _ => scene,
        };
        let required_actions: &[&str] = match scene {
            "lightbox-compare-2up" | "lightbox-compare-4up" | "lightbox-compare-zoom" => {
                &["viewer:image", "viewer:focus_cell", "viewer:toggle_compare", "viewer:close"]
            }
            "changes-apply-header" => &["worktree:apply", "worktree:copy_patch", "diff:toggle_file"],
            "archive-running-session" => &["worktree:archive_cancel", "worktree:archive_discard"],
            "team-archive-confirm" => &["team:confirm_cancel", "team:archive_confirm"],
            "team-retire-confirm" => &["team:confirm_cancel", "team:retire_discard", "team:retire_apply"],
            "approval-split" => &["approval:allow_once", "approval:split_menu", "approval:deny"],
            "drawer-narrow-details" => &["inspector:close"],
            "drawer-narrow-team" => &["team:peek"],
            "tree-reply-heading" => &["nav:row"],
            "cmdk-prefix-slash" => &["palette:slash"],
            "active-process-popover" => &["proc:locate", "proc:stop", "proc:stop_all"],
            "model-menu-3-states" => &["composer:select_model", "composer:select_effort"],
            "plugin-view-studio-gallery" => &["view:button"],
            "plugin-view-studio-image" => &["view:stage_image", "view:stage_button", "global:back", "global:return"],
            "global-draft-replaced" => &["toast:action", "toast:dismiss"],
            "global-rail-safe" | "global-settings-empty" => &["global:settings"],
            "global-page-return" => &["global:return", "view:compose_new"],
            "global-rail-eight" | "global-rail-more" => &["global:plugin", "global:more", "global:settings"],
            "global-rail-one" | "global-rail-three" => &["global:plugin", "global:settings"],
            "global-settings-general" => &["ring0:set_theme", "ring0:toggle_notify_away"],
            "global-settings-menu" => &["ring0:all_plugins"],
            "global-workbench" => &["view:fold", "view:menu", "view:button"],
            "global-workbench-folded" => &["view:fold"],
            "global-workbench-menu" | "global-workbench-search" | "global-workbench-search-empty" => &["view:menu_search", "view:button"],
            "global-workbench-multiselect" | "global-workbench-single-select" => &["view:menu", "view:button"],
            "global-workbench-running" => &["view:stop"],
            "dialog-keycap" | "dialog-trust-error" | "dialog-trust-error-long" => &["dialog:safe", "dialog:approve", "dialog:copy_hash"],
            "rollback-button-focused" | "rollback-conflict-drawer" => &["rollback:cancel", "rollback:apply", "rollback:open_file"],
            "tree-rewind-plain" => &["nav:row", "nav:commit"],
            "tree-rewind-other-line" => &["nav:row", "nav:restore", "nav:commit"],
            _ => &[],
        };
        for (w, h) in VIEWPORTS {
            let mut app = touch_app(fixture);
            match scene {
                "active-process-popover" => open_process_popover(&mut app, w, h),
                "changes-line-selected" | "changes-file-actions" => {
                    // A write lease disables revert. Exercise the idle Changes controls.
                    app.state.active_runs.clear();
                    let frame = app.render_frame(w, h, 2.0);
                    let hits = &frame.scene.hit_regions;
                    let target = if scene == "changes-line-selected" {
                        Some(hits.iter().find(|hit| hit.id == "diff:line:src/net.rs:0")
                            .expect("Changes must show its first diff line"))
                    } else {
                        hits.iter().find(|hit| hit.id == "diff:file_menu:src/net.rs")
                    };
                    if let Some(target) = target {
                        let (x, y) = center(target.rect);
                        assert_eq!(hit_test_touch(hits, x, y), Some(target));
                        tap(&mut app, x, y);
                    }
                }
                "model-menu-3-states" => {
                    let selected = &app.state.model_selection.as_ref().unwrap().model;
                    let model = app
                        .state
                        .models
                        .iter_mut()
                        .find(|model| &model.id == selected)
                        .expect("selected model must be in the fixture catalog");
                    model.efforts = vec![Effort::Low, Effort::High];
                }
                _ => {}
            }
            let frame = app.render_frame(w, h, 2.0);
            let regions = &frame.scene.hit_regions;
            let viewport = Rect::new(0.0, 0.0, w, h);
            let controls: &[&str] = match scene {
                "changes-line-selected" => &["diff:mention_line:src/net.rs:41", "diff:revert_hunk:src/net.rs:0"],
                "changes-file-actions" => &["diff:mention_file:src/net.rs", "diff:revert_file:src/net.rs"],
                _ => &[],
            };
            for id in controls {
                let hit = regions.iter().find(|hit| hit.id == *id && hit.cursor == CursorKind::Pointer)
                    .unwrap_or_else(|| panic!("{scene} {w}×{h} is missing {id}"));
                let (width, height) = effective_cross(regions, hit, hit.rect.intersect(viewport), viewport);
                assert!(width >= 44.0 && height >= 44.0, "{scene} {w}×{h} {id} is {width}×{height}");
            }
            for action in required_actions {
                if !regions.iter().any(|hit| {
                    let visible = hit.rect.intersect(viewport);
                    hit.action == *action
                        && (hit.cursor == CursorKind::Pointer || hit.action == "view:stage_image")
                        && visible.w > 0.0
                        && visible.h > 0.0
                }) {
                    regressions.push(format!("{scene} {w}×{h} is missing {action}"));
                }
            }
            let mut count = 0;
            let mut total = 0;
            let mut covered = 0;
            let mut partially_occluded = 0;
            let mut allowed = 0;
            for (index, target) in regions
                .iter()
                .enumerate()
                .filter(|(_, hit)| hit.cursor == CursorKind::Pointer && !hit.action.is_empty())
            {
                let r = target.rect;
                let visible = r.intersect(viewport);
                if visible.w == 0.0 || visible.h == 0.0 {
                    continue;
                }
                if let Some(cover) = covering_surface(regions, index, visible) {
                    assert_surface_blocks(regions, cover, visible, target);
                    eprintln!(
                        "pg10-covered\t{scene}\t{w}×{h}\t{}\t{}\t{:.2},{:.2}\t{:.2}×{:.2}\t{}",
                        target.id, target.action, r.x, r.y, r.w, r.h, regions[cover].id,
                    );
                    covered += 1;
                    continue;
                }
                let (width, height) = effective_cross(regions, target, visible, viewport);
                let (x, y) = center(visible);
                if width == 0.0
                    && height == 0.0
                    && let Some(cover) = covering_surface(regions, index, Rect::new(x, y, 0.0, 0.0))
                {
                    assert_surface_blocks(
                        regions,
                        cover,
                        visible.intersect(regions[cover].rect),
                        target,
                    );
                    eprintln!(
                        "pg10-partial\t{scene}\t{w}×{h}\t{}\t{}\t{:.2},{:.2}\t{:.2}×{:.2}\t{}",
                        target.id, target.action, r.x, r.y, r.w, r.h, regions[cover].id,
                    );
                    partially_occluded += 1;
                    continue;
                }
                if let Some(cover) =
                    partial_occlusion_cover(regions, index, target, visible, viewport, width, height)
                {
                    assert_surface_blocks(
                        regions,
                        cover,
                        visible.intersect(regions[cover].rect),
                        target,
                    );
                    eprintln!(
                        "pg10-partial\t{scene}\t{w}×{h}\t{}\t{}\t{:.2},{:.2}\t{:.2}×{:.2}\t{}",
                        target.id, target.action, r.x, r.y, r.w, r.h, regions[cover].id,
                    );
                    partially_occluded += 1;
                    continue;
                }
                if let Some(cover) =
                    floating_deck_bottom_gap_cover(regions, index, visible, viewport, width, height)
                {
                    eprintln!(
                        "pg10-partial\t{scene}\t{w}×{h}\t{}\t{}\t{:.2},{:.2}\t{:.2}×{:.2}\t{}",
                        target.id, target.action, r.x, r.y, r.w, r.h, regions[cover].id,
                    );
                    partially_occluded += 1;
                    continue;
                }
                total += 1;
                if width < 44.0 || height < 44.0 {
                    if is_named_touch_exception(target, width, height) {
                        eprintln!(
                            "pg10-allow\t{scene}\t{w}×{h}\t{}\t{}\t{:.2},{:.2}\t{:.2}×{:.2}\t{width:.1}×{height:.1}",
                            target.id, target.action, r.x, r.y, r.w, r.h,
                        );
                        allowed += 1;
                        continue;
                    }
                    eprintln!(
                        "pg10\t{scene}\t{w}×{h}\t{}\t{}\t{:.2},{:.2}\t{:.2}×{:.2}\t{width:.1}×{height:.1}",
                        target.id, target.action, r.x, r.y, r.w, r.h,
                    );
                    count += 1;
                }
            }
            assert!(total > 0, "{scene} {w}×{h} has no visible touch targets");
            eprintln!(
                "pg10-total\t{scene}\t{w}×{h}\t{count}\t{total}\t{covered}\t{partially_occluded}\t{allowed}"
            );
            if count > 0 {
                regressions.push(format!("{scene} {w}×{h}: {count} undersized targets"));
            }
        }
    }
    assert!(regressions.is_empty(), "{}", regressions.join("\n"));
}

fn tap(app: &mut VfWebApp, x: f32, y: f32) {
    assert!(
        app.dispatch_ui_event(UiEvent::TouchStart { x, y, clicks: 1 })
            .is_empty()
    );
    assert!(
        app.dispatch_ui_event(UiEvent::TouchEnd {
            x,
            y,
            cancelled: false
        })
        .is_empty()
    );
}

#[test]
fn tablet_session_menu_rows_are_44_pixels_tall() {
    let frame = touch_app("rail-menu-export").render_frame(1024.0, 768.0, 2.0);
    let hits = &frame.scene.hit_regions;
    for action in ["sessions:rename", "sessions:copy_md", "sessions:export_md", "sessions:archive"] {
        let row = hits.iter().find(|hit| hit.action == action).unwrap();
        assert_eq!(row.rect.h, 44.0, "{action}");
        let (x, y) = center(row.rect);
        assert_eq!(hit_test_touch(hits, x, y), Some(row));
    }
}

#[test]
fn tablet_prompt_menu_opens_rewind_and_show_in_tree_on_tap() {
    let mut app = touch_app("active");
    let frame = app.render_frame(1024.0, 768.0, 2.0);
    let hits = &frame.scene.hit_regions;
    let more = hits.iter().rev().find(|hit| hit.action == "turn:more_menu").unwrap();
    assert_eq!((more.rect.w, more.rect.h), (44.0, 44.0));
    assert!(hits.iter().all(|hit| !matches!(hit.action.as_str(), "turn:rewind" | "nav:show")));
    let (x, y) = center(more.rect);
    assert_eq!(hit_test_touch(hits, x, y), Some(more));
    tap(&mut app, x, y);

    let open = app.render_frame(1024.0, 768.0, 2.0);
    let hits = &open.scene.hit_regions;
    for action in ["turn:rewind", "nav:show"] {
        let button = hits.iter().find(|hit| hit.action == action && hit.payload == more.payload).unwrap();
        assert_eq!((button.rect.w, button.rect.h), (44.0, 44.0));
        let (x, y) = center(button.rect);
        assert_eq!(hit_test_touch(hits, x, y), Some(button));
    }
}

#[test]
fn tablet_sibling_switcher_has_three_separate_44_pixel_targets() {
    let frame = touch_app("active").render_frame(1024.0, 768.0, 2.0);
    let hits = &frame.scene.hit_regions;
    let [prev, count, next] = ["branch:prev_sibling", "nav:fork", "branch:next_sibling"]
        .map(|action| hits.iter().find(|hit| hit.action == action).unwrap());
    assert_eq!(prev.payload, count.payload);
    assert_eq!(count.payload, next.payload);
    for button in [prev, count, next] {
        assert_eq!((button.rect.w, button.rect.h), (44.0, 44.0));
        let (x, y) = center(button.rect);
        assert_eq!(hit_test_touch(hits, x, y), Some(button));
    }
    assert_eq!(prev.rect.x + prev.rect.w, count.rect.x);
    assert_eq!(count.rect.x + count.rect.w, next.rect.x);
    assert_eq!(prev.rect.y, count.rect.y);
    assert_eq!(count.rect.y, next.rect.y);
}

fn phone_point(regions: &[HitRegion], action: Option<&str>) -> (f32, f32) {
    (2..844)
        .step_by(4)
        .flat_map(|y| (2..390).step_by(4).map(move |x| (x as f32, y as f32)))
        .find(|&(x, y)| hit_test_touch(regions, x, y).map(|hit| hit.action.as_str()) == action)
        .unwrap_or_else(|| panic!("missing touch point for {action:?}"))
}

#[test]
fn touch_outside_closes_host_and_split_menus() {
    for (scene, menu) in [
        ("host-menu-plugins", "host_menu:bg"),
        ("approval-split-menu-bottom", "approval:split_menu_bg"),
    ] {
        for action in [None, Some("deck:bg")] {
            let mut app = touch_app(scene);
            let open = app.render_frame(390.0, 844.0, 2.0);
            assert!(
                open.scene.hit_regions.iter().any(|hit| hit.id == menu),
                "{scene}"
            );
            let (x, y) = phone_point(&open.scene.hit_regions, action);
            tap(&mut app, x, y);
            let closed = app.render_frame(390.0, 844.0, 2.0);
            assert!(
                closed.scene.hit_regions.iter().all(|hit| hit.id != menu),
                "{scene} at {action:?}"
            );
        }
    }
}

#[test]
fn palette_stays_open_on_its_panel_and_closes_on_its_scrim() {
    let mut app = touch_app("cmdk-prefix-slash");
    let open = app.render_frame(390.0, 844.0, 2.0);
    let (x, y) = phone_point(&open.scene.hit_regions, Some("palette:panel"));
    tap(&mut app, x, y);
    let open = app.render_frame(390.0, 844.0, 2.0);
    assert!(
        open.scene
            .hit_regions
            .iter()
            .any(|hit| hit.id == "palette:scrim")
    );
    let (x, y) = phone_point(&open.scene.hit_regions, Some("palette:close"));
    assert_eq!(
        hit_test_touch(&open.scene.hit_regions, x, y).unwrap().id,
        "palette:scrim"
    );
    tap(&mut app, x, y);
    let closed = app.render_frame(390.0, 844.0, 2.0);
    assert!(
        closed
            .scene
            .hit_regions
            .iter()
            .all(|hit| hit.id != "palette:scrim")
    );
}

#[test]
fn mouse_and_touch_resolve_fixture_scrims_to_the_same_action() {
    let mut sampled = std::collections::BTreeSet::new();
    for scene in vf_web::demo::DEMO_SCENES {
        for (w, h) in [(390.0, 844.0), (1440.0, 900.0)] {
            let mut app = touch_app(scene);
            if *scene == "active" {
                open_process_popover(&mut app, w, h);
            }
            let frame = app.render_frame(w, h, 2.0);
            let hits = &frame.scene.hit_regions;
            for scrim in hits.iter().filter(|hit| hit.id.ends_with(":scrim")) {
                for dx in [0.02, 0.25, 0.5, 0.75, 0.98] {
                    for dy in [0.02, 0.25, 0.5, 0.75, 0.98] {
                        let x = scrim.rect.x + dx * scrim.rect.w;
                        let y = scrim.rect.y + dy * scrim.rect.h;
                        let Some(mouse) = hit_test(hits, x, y) else {
                            continue;
                        };
                        if std::ptr::eq(mouse, scrim)
                            || (mouse.rect == scrim.rect && mouse.cursor == CursorKind::Pointer)
                        {
                            let touch =
                                hit_test_touch(hits, x, y).expect("scrim must absorb a tap");
                            // A button painted above the scrim can expand into its edge.
                            if scrim.cursor == CursorKind::Pointer
                                && touch.cursor == CursorKind::Pointer
                                && !touch.id.ends_with(":scrim")
                            {
                                continue;
                            }
                            assert_eq!(
                                touch.action, mouse.action,
                                "{scene} {} at ({x}, {y})",
                                scrim.id
                            );
                            sampled.insert(scrim.id.clone());
                        }
                    }
                }
            }
        }
    }
    assert!(
        ["palette:scrim", "nav:scrim", "proc:scrim"].iter().all(|id| sampled.contains(*id)),
        "{sampled:?}"
    );
}

#[test]
fn drawer_scrim_tap_closes_without_activating_the_covered_button() {
    let mut app = touch_app("active");
    let before = app.render_frame(390.0, 844.0, 2.0);
    let regions = &before.scene.hit_regions;
    let sidebar = regions
        .iter()
        .find(|hit| hit.action == "topbar:sidebar")
        .unwrap();
    let (x, y) = center(sidebar.rect);
    assert_eq!(hit_test_touch(regions, x, y), Some(sidebar));
    tap(&mut app, x, y);

    let open = app.render_frame(390.0, 844.0, 2.0);
    let (x, y) = regions
        .iter()
        .filter(|hit| hit.action == "composer:stop")
        .map(|hit| center(hit.rect))
        .find(|&(x, y)| {
            hit_test_touch(&open.scene.hit_regions, x, y).is_some_and(|hit| hit.id == "rail:scrim")
        })
        .expect("drawer scrim covers the Stop button");
    assert_eq!(hit_test(regions, x, y).unwrap().action, "composer:stop");
    tap(&mut app, x, y);
    let closed = app.render_frame(390.0, 844.0, 2.0);
    assert!(
        closed
            .scene
            .hit_regions
            .iter()
            .all(|hit| hit.id != "rail:scrim")
    );
}

#[test]
fn touch_image_navigation_steps_and_wraps() {
    use vf_gpui::scene::DrawCommand;

    let mut app = touch_app("viewer-fit");
    for (action, before, after) in [
        ("viewer:next", "1 / 4", "2 / 4"),
        ("viewer:previous", "2 / 4", "1 / 4"),
        ("viewer:previous", "1 / 4", "4 / 4"),
        ("viewer:next", "4 / 4", "1 / 4"),
    ] {
        let frame = app.render_frame(390.0, 844.0, 2.0);
        let has_count = |draws: &[DrawCommand], value| draws.iter().any(|draw| {
            matches!(draw, DrawCommand::Text { text, .. } if text == value)
        });
        assert!(has_count(&frame.scene.overlay, before));
        let hits = &frame.scene.hit_regions;
        let button = hits.iter().find(|hit| hit.action == action).unwrap();
        assert_eq!((button.rect.w, button.rect.h), (44.0, 44.0));
        let (x, y) = center(button.rect);
        assert_eq!(hit_test_touch(hits, x, y).unwrap().action, action);
        tap(&mut app, x, y);
        let frame = app.render_frame(390.0, 844.0, 2.0);
        assert!(has_count(&frame.scene.overlay, after));
    }

    let single = touch_app("stream-tool-image-viewer").render_frame(390.0, 844.0, 2.0);
    assert!(single.scene.hit_regions.iter().any(|hit| hit.action == "viewer:close"));
    assert!(single.scene.hit_regions.iter().all(|hit| !matches!(hit.action.as_str(), "viewer:next" | "viewer:previous")));
}

#[test]
fn global_child_back_and_return_share_one_touch_row() {
    use vf_gpui::scene::DrawCommand;
    use vf_web::state::ClientIntent;
    for (w, h) in [(390.0, 844.0), (640.0, 844.0), (1024.0, 768.0)] {
        let mut app = touch_app("plugin-view-studio-image");
        let frame = app.render_frame(w, h, 2.0);
        let hit = |action| {
            let mut hits = frame.scene.hit_regions.iter().filter(|hit| hit.action == action);
            let first = hits.next().unwrap();
            assert!(hits.next().is_none());
            let (x, y) = center(first.rect);
            assert_eq!(hit_test_touch(&frame.scene.hit_regions, x, y), Some(first));
            first.rect
        };
        let back = hit("global:back");
        let origin = hit("global:return");
        assert_eq!((back.h, back.y), (44.0, origin.y));
        assert_eq!(origin.h, 44.0);
        assert!(back.x + back.w <= origin.x && origin.w <= w * 0.40);
        for text in ["Gallery / ", "#1"] {
            assert!(frame.scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text: s, y, .. }
                if s == text && *y >= back.y && *y < back.y + back.h)));
        }
        let (x, y) = center(origin);
        assert!(app.dispatch_ui_event(UiEvent::TouchStart { x, y, clicks: 1 }).is_empty());
        let intents = app.dispatch_ui_event(UiEvent::TouchEnd { x, y, cancelled: false });
        assert!(matches!(intents.as_slice(), [ClientIntent::ReturnFromGlobal]));
        let frame = app.render_frame(w, h, 2.0);
        assert!(frame.scene.hit_regions.iter().all(|hit| !matches!(hit.action.as_str(), "global:back" | "global:return")));
    }
}

#[test]
fn lightbox_compare_routes_button_hotkey_and_cell_focus() {
    let mut app = touch_app("lightbox-compare-2up");
    let frame = app.render_frame(390.0, 844.0, 2.0);
    let hit = |regions: &[HitRegion], action| {
        regions.iter().find(|hit| hit.action == action).unwrap().rect
    };
    let (x, y) = center(hit(&frame.scene.hit_regions, "viewer:focus_cell"));
    tap(&mut app, x, y);
    let frame = app.render_frame(390.0, 844.0, 2.0);
    assert!(hit(&frame.scene.hit_regions, "viewer:image").contains(x, y));

    let tap_mode = |app: &mut VfWebApp, regions: &[HitRegion], mode| {
        let button = regions.iter().find(|hit| hit.action == "viewer:toggle_compare" && hit.payload == mode).unwrap();
        assert!(button.rect.w >= 44.0 && button.rect.h >= 44.0);
        let (x, y) = center(button.rect);
        tap(app, x, y);
    };
    tap_mode(&mut app, &frame.scene.hit_regions, "compare");
    let frame = app.render_frame(390.0, 844.0, 2.0);
    assert!(frame.scene.hit_regions.iter().any(|hit| hit.action == "viewer:focus_cell"));
    tap_mode(&mut app, &frame.scene.hit_regions, "single");
    let frame = app.render_frame(390.0, 844.0, 2.0);
    assert!(frame.scene.hit_regions.iter().all(|hit| hit.action != "viewer:focus_cell"));
    tap_mode(&mut app, &frame.scene.hit_regions, "compare");
    let frame = app.render_frame(390.0, 844.0, 2.0);
    assert!(frame.scene.hit_regions.iter().any(|hit| hit.action == "viewer:focus_cell"));
    tap_mode(&mut app, &frame.scene.hit_regions, "single");

    let key = |repeat| UiEvent::KeyDown {
        mod_primary: false, ctrl: false, alt: false, shift: false,
        key: "c".into(), repeat,
    };
    app.dispatch_ui_event(UiEvent::ComposerFocus { focused: true });
    app.dispatch_ui_event(key(false));
    let frame = app.render_frame(390.0, 844.0, 2.0);
    assert!(frame.scene.hit_regions.iter().all(|hit| hit.action != "viewer:focus_cell"));

    app.dispatch_ui_event(UiEvent::ComposerFocus { focused: false });
    app.dispatch_ui_event(key(false));
    app.dispatch_ui_event(key(true));
    let frame = app.render_frame(390.0, 844.0, 2.0);
    assert!(frame.scene.hit_regions.iter().any(|hit| hit.action == "viewer:focus_cell"));
    let close = hit(&frame.scene.hit_regions, "viewer:close");
    assert!(close.w >= 44.0 && close.h >= 44.0);
    assert_eq!(hit_test_touch(&frame.scene.hit_regions, 2.0, 2.0).unwrap().action, "viewer:scrim");
    tap(&mut app, 2.0, 2.0);
    let frame = app.render_frame(390.0, 844.0, 2.0);
    assert!(frame.scene.hit_regions.iter().all(|hit| !hit.action.starts_with("viewer:") || hit.action == "viewer:open"));
}

#[test]
fn partial_occlusion_still_flags_genuinely_small_targets() {
    let viewport = Rect::new(0.0, 0.0, 1024.0, 768.0);
    let cover = HitRegion {
        id: "deck:bg".to_owned(),
        rect: Rect::new(260.0, 640.0, 736.0, 112.0),
        cursor: CursorKind::Default,
        action: String::new(),
        payload: String::new(),
    };

    // 1. Small target in the open is never classified as partially occluded.
    let small_open = HitRegion {
        id: "btn:small".to_owned(),
        rect: Rect::new(300.0, 300.0, 28.0, 28.0),
        cursor: CursorKind::Pointer,
        action: "btn:small".to_owned(),
        payload: String::new(),
    };
    let regions = [small_open.clone(), cover.clone()];
    assert!(partial_occlusion_cover(&regions, 0, &small_open, small_open.rect, viewport, 28.0, 28.0).is_none());

    // 2. Small target clipped slightly by a cover without being pinched at the viewport edge is still flagged.
    let small_grazed = HitRegion {
        id: "btn:grazed".to_owned(),
        rect: Rect::new(300.0, 748.0, 100.0, 16.0),
        cursor: CursorKind::Pointer,
        action: "btn:grazed".to_owned(),
        payload: String::new(),
    };
    let regions = [small_grazed.clone(), cover.clone()];
    assert!(partial_occlusion_cover(&regions, 0, &small_grazed, small_grazed.rect, viewport, 100.0, 12.0).is_none());

    // 3. Full-height target narrowed by an overlying surface is classified as partially occluded.
    let full_occluded = HitRegion {
        id: "row:full".to_owned(),
        rect: Rect::new(268.0, 724.0, 720.0, 44.0),
        cursor: CursorKind::Pointer,
        action: "turn:toggle_step".to_owned(),
        payload: "1".to_owned(),
    };
    let regions = [full_occluded.clone(), cover.clone()];
    assert_eq!(
        partial_occlusion_cover(&regions, 0, &full_occluded, full_occluded.rect, viewport, 720.0, 16.0),
        Some(1)
    );

    // 4. Viewport-clipped target pinched between cover and viewport bottom is classified as partially occluded.
    let pinched = HitRegion {
        id: "row:pinched".to_owned(),
        rect: Rect::new(268.0, 750.0, 720.0, 18.0),
        cursor: CursorKind::Pointer,
        action: "turn:toggle_step".to_owned(),
        payload: "121".to_owned(),
    };
    let regions = [pinched.clone(), cover.clone()];
    assert_eq!(
        partial_occlusion_cover(&regions, 0, &pinched, pinched.rect, viewport, 720.0, 16.0),
        Some(1)
    );

    // 5. Scroll row clipped into the floating gap below deck:bg is exempt, while open small targets still fail.
    let deck_gap_row = HitRegion {
        id: "row:deck_gap".to_owned(),
        rect: Rect::new(268.0, 756.0, 720.0, 12.0),
        cursor: CursorKind::Pointer,
        action: "turn:toggle_step".to_owned(),
        payload: "121".to_owned(),
    };
    let regions = [deck_gap_row.clone(), cover.clone()];
    assert_eq!(
        floating_deck_bottom_gap_cover(&regions, 0, deck_gap_row.rect, viewport, 720.0, 16.0),
        Some(1)
    );
    let open_small = [small_open.clone(), cover];
    assert!(floating_deck_bottom_gap_cover(&open_small, 0, small_open.rect, viewport, 28.0, 28.0).is_none());
}

#[test]
fn tablet_ask_card_options_and_skip_meet_44_pixel_touch_targets() {
    let frame = touch_app("ask-card-focused").render_frame(1024.0, 768.0, 2.0);
    let hits = &frame.scene.hit_regions;
    let skip = hits.iter().find(|hit| hit.action == "ask:skip").unwrap();
    assert_eq!((skip.rect.w, skip.rect.h), (44.0, 44.0));
    for hit in hits.iter().filter(|hit| matches!(hit.action.as_str(), "ask:pick" | "ask:other")) {
        assert!(hit.rect.h >= 44.0, "{} height {}", hit.id, hit.rect.h);
    }
}

#[test]
fn security_dialog_body_controls_meet_touch_target() {
    use vf_harness_proto::ext::SandboxPolicy;
    use vf_web::dialogs::{ElevationRequest, SecurityDialogQueue};
    use vf_web::state::{PermissionRisk, PluginPermission, SandboxGrant, SandboxGrantAdd};

    const VIEWPORTS: [(f32, f32); 3] = [(390.0, 844.0), (640.0, 844.0), (1024.0, 768.0)];
    let mut failures = Vec::new();

    for (w, h) in VIEWPORTS {
        let mut app = touch_app("dialog-keycap");
        let mut req = vf_web::demo::trust_request();
        req.permissions = (0..10)
            .map(|i| PluginPermission {
                verb: "Read".to_owned(),
                detail: format!("src/mod_{i}.rs"),
                risk: PermissionRisk::Plain,
            })
            .collect();
        app.dialogs = SecurityDialogQueue::new();
        app.dialogs.enqueue_trust(req, 0, None);
        let frame = app.render_frame(w, h, 2.0);
        let regions = &frame.scene.hit_regions;
        let viewport = Rect::new(0.0, 0.0, w, h);
        for action in ["dialog:copy_hash", "dialog:toggle_perms"] {
            let hit = regions
                .iter()
                .find(|hit| hit.action == action && hit.cursor == CursorKind::Pointer)
                .unwrap_or_else(|| panic!("trust {w}×{h} missing {action}"));
            let visible = hit.rect.intersect(viewport);
            let (ew, eh) = effective_cross(regions, hit, visible, viewport);
            if ew < 44.0 || eh < 44.0 {
                failures.push(format!(
                    "trust {w}×{h} {action} rect={:.1}×{:.1} effective={ew:.1}×{eh:.1}",
                    hit.rect.w, hit.rect.h
                ));
            }
        }

        let mut app = touch_app("active");
        app.dialogs = SecurityDialogQueue::new();
        let mut policy = SandboxPolicy::workspace_write("/workspace/demo");
        policy.denied_read_paths = vec!["/Users/demo/.ssh".to_owned()];
        app.dialogs.enqueue_elevation(
            ElevationRequest {
                call_node_id: 7,
                tool_name: "read_file".to_owned(),
                command_or_arg: "cat ~/.ssh/id_ed25519".to_owned(),
                policy,
                denials: Vec::new(),
                grant: SandboxGrant {
                    fingerprint: "a".repeat(64),
                    adds: vec![SandboxGrantAdd {
                        kind: "protected_read".to_owned(),
                        path: Some("/Users/demo/.ssh/id_ed25519".to_owned()),
                    }],
                },
            },
            0,
            None,
        );
        let frame = app.render_frame(w, h, 2.0);
        let regions = &frame.scene.hit_regions;
        let hit = regions
            .iter()
            .find(|hit| hit.action == "dialog:toggle_checkbox" && hit.cursor == CursorKind::Pointer)
            .unwrap_or_else(|| panic!("protected_read {w}×{h} missing dialog:toggle_checkbox"));
        let visible = hit.rect.intersect(viewport);
        let (ew, eh) = effective_cross(regions, hit, visible, viewport);
        if ew < 44.0 || eh < 44.0 {
            failures.push(format!(
                "protected_read {w}×{h} dialog:toggle_checkbox rect={:.1}×{:.1} effective={ew:.1}×{eh:.1}",
                hit.rect.w, hit.rect.h
            ));
        }
    }

    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn rollback_conflict_drawer_compare_controls_meet_touch_target() {
    use vf_harness_proto::rollback::{FileRollbackDiff, FileRollbackDiffLine};
    use vf_web::rollback::{DiffLoad, DiffTab};

    let sample_diff = FileRollbackDiff::Lines {
        lines: vec![
            FileRollbackDiffLine::Context {
                old_ln: 1,
                new_ln: 1,
                text: "fn retry() {}".to_owned(),
            },
            FileRollbackDiffLine::Add {
                new_ln: 2,
                text: "// updated".to_owned(),
            },
        ],
    };

    for (w, h, narrow) in [(390.0, 844.0, true), (640.0, 844.0, true), (1024.0, 768.0, false)] {
        let mut app = touch_app("rollback-conflict-drawer");
        if let Some(dialog) = app.rollback.as_mut() {
            for tab in DiffTab::ALL {
                dialog
                    .diffs
                    .insert(("src/net.rs".to_owned(), tab), DiffLoad::Ready(sample_diff.clone()));
            }
        }
        if narrow {
            let initial = app.render_frame(w, h, 2.0);
            let open_file = initial
                .scene
                .hit_regions
                .iter()
                .find(|hit| hit.action == "rollback:open_file" && hit.payload == "src/net.rs")
                .expect("narrow drawer must show rollback:open_file");
            let (x, y) = center(open_file.rect);
            tap(&mut app, x, y);
        }

        let frame = app.render_frame(w, h, 2.0);
        let regions = &frame.scene.hit_regions;
        let viewport = Rect::new(0.0, 0.0, w, h);

        let diff_area = regions
            .iter()
            .find(|hit| hit.id == "rollback:diff_area")
            .unwrap_or_else(|| panic!("{w}×{h} missing rollback:diff_area"));
        assert_eq!(diff_area.cursor, CursorKind::Default, "{w}×{h} diff_area cursor");

        let mut required: Vec<&str> = vec!["rollback:tab", "rollback:copy_hash", "rollback:choose"];
        if narrow {
            required.push("rollback:back");
        }
        for action in required {
            let matches: Vec<&HitRegion> = regions
                .iter()
                .filter(|hit| hit.action == action && hit.cursor == CursorKind::Pointer)
                .collect();
            let min_count = match action {
                "rollback:tab" => 3,
                "rollback:choose" => 2,
                _ => 1,
            };
            assert!(
                matches.len() >= min_count,
                "{w}×{h} expected at least {min_count} {action}, got {}",
                matches.len()
            );
            for hit in matches {
                let visible = hit.rect.intersect(viewport);
                let (ew, eh) = effective_cross(regions, hit, visible, viewport);
                assert!(
                    ew >= 44.0 && eh >= 44.0,
                    "{w}×{h} {action} ({}) rect={:.1}×{:.1} effective={ew:.1}×{eh:.1}",
                    hit.id,
                    hit.rect.w,
                    hit.rect.h
                );
            }
        }
    }
}
