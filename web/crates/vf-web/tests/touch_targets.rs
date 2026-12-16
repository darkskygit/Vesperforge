#![cfg(feature = "visual-fixture")]

use vf_gpui::input::{CursorKind, HitRegion, hit_test, hit_test_touch};
use vf_gpui::layout::Rect;
use vf_gpui::theme::ThemeMode;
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

fn covering_surface(regions: &[HitRegion], index: usize, rect: Rect) -> Option<usize> {
    regions
        .iter()
        .rposition(|hit| {
            (hit.cursor != CursorKind::Pointer || hit.action.is_empty())
                && hit.rect.contains(rect.x, rect.y)
                && hit.rect.contains(rect.x + rect.w, rect.y + rect.h)
        })
        .filter(|&cover| cover > index)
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

#[test]
fn pg8_coarse_pointer_targets() {
    // Each scenario has its own ceiling at phone and tablet size. Only lower
    // these ceilings when more targets pass, so one scene cannot mask another.
    const SCENES: [(&str, usize, usize); 10] = [
        ("active", 0, 2),
        ("launchpad-resident", 0, 2),
        ("approval-split-menu-bottom", 0, 3),
        ("ask-card-focused", 0, 7),
        ("hover-four-classes", 0, 0),
        ("rail-menu-export", 0, 0),
        ("slash-with-skills", 0, 2),
        ("host-menu-plugins", 0, 2),
        ("plugin-view-home-devices", 0, 16),
        ("plugin-view-studio-recipe", 0, 13),
    ];
    let mut regressions = Vec::new();
    for (scene, phone, tablet) in SCENES {
        for (w, h, ceiling) in [(390.0, 844.0, phone), (1024.0, 768.0, tablet)] {
            let frame = touch_app(scene).render_frame(w, h, 2.0);
            let regions = &frame.scene.hit_regions;
            let viewport = Rect::new(0.0, 0.0, w, h);
            let mut count = 0;
            let mut total = 0;
            let mut covered = 0;
            let mut partially_occluded = 0;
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
                        "pg8-covered\t{scene}\t{w}×{h}\t{}\t{}\t{:.2},{:.2}\t{:.2}×{:.2}\t{}",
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
                        "pg8-partial\t{scene}\t{w}×{h}\t{}\t{}\t{:.2},{:.2}\t{:.2}×{:.2}\t{}",
                        target.id, target.action, r.x, r.y, r.w, r.h, regions[cover].id,
                    );
                    partially_occluded += 1;
                    continue;
                }
                total += 1;
                if width < 44.0 || height < 44.0 {
                    eprintln!(
                        "pg8\t{scene}\t{w}×{h}\t{}\t{}\t{:.2},{:.2}\t{:.2}×{:.2}\t{width:.1}×{height:.1}",
                        target.id, target.action, r.x, r.y, r.w, r.h,
                    );
                    count += 1;
                }
            }
            assert!(total > 0, "{scene} {w}×{h} has no visible touch targets");
            eprintln!(
                "pg8-total\t{scene}\t{w}×{h}\t{count}\t{total}\t{covered}\t{partially_occluded}"
            );
            if count > ceiling {
                regressions.push(format!(
                    "{scene} {w}×{h}: {count} violations exceed {ceiling}"
                ));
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
            let frame = touch_app(scene).render_frame(w, h, 2.0);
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
        sampled.contains("palette:scrim") && sampled.contains("nav:scrim"),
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
