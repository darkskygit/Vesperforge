//! Geometry checks for single line controls: each label and mark sits on the vertical center
//! of its face, and a centered control keeps equal margins on both sides.

use crate::tokens::RectExt;
use vf_gpui::layout::Rect;
use vf_gpui::scene::{DrawCommand, FontWeight, SceneFrame, TextAlign};
use vf_gpui::text::{CachedTextMeasurer, TextMeasurer};

/// Horizontal extent and vertical center of one painted part.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Part {
    pub left: f32,
    pub right: f32,
    pub cy: f32,
}

fn text_part<'a>(cmd: &'a DrawCommand, measurer: &dyn TextMeasurer) -> Option<(&'a str, Part)> {
    let DrawCommand::Text { x, y, text, size, mono, weight, line_height, align, max_width, .. } = cmd else {
        return None;
    };
    let weight = if *weight == FontWeight::Medium as u16 { FontWeight::Medium } else { FontWeight::Regular };
    // Canvas squeezes text that overshoots its slot by a snapped fraction of a pixel, so only a
    // real overflow clips the measured extent.
    let natural = measurer.measure_width(text, *size, *mono, weight);
    let w = match max_width {
        Some(max) if natural > max + 1.0 => *max,
        _ => natural,
    };
    let left = match align {
        TextAlign::Left => *x,
        TextAlign::Center => x - w * 0.5,
        TextAlign::Right => x - w,
    };
    Some((text.as_str(), Part { left, right: left + w, cy: y + line_height * 0.5 }))
}

/// Single line faces: pills, buttons, badges, keycaps and fixed strips.
fn faces_in(commands: &[DrawCommand]) -> Vec<Rect> {
    commands.iter().filter_map(|cmd| match cmd {
        DrawCommand::FillRect { rect, .. } | DrawCommand::StrokeRect { rect, .. }
            if (13.5..=40.0).contains(&rect.h) => Some(*rect),
        _ => None,
    }).collect()
}

fn parts_in(commands: &[DrawCommand], measurer: &dyn TextMeasurer, face: Rect) -> Vec<Part> {
    let inside = |p: Part| p.left >= face.x - 0.01 && p.right <= face.right() + 0.01 && p.cy > face.y && p.cy < face.bottom();
    commands.iter().filter_map(|cmd| match cmd {
        DrawCommand::Text { .. } => text_part(cmd, measurer).map(|(_, p)| p),
        DrawCommand::Icon { rect, .. } => Some(Part { left: rect.x, right: rect.right(), cy: rect.center_y() }),
        DrawCommand::Dot { cx, cy, radius, .. } | DrawCommand::Spinner { cx, cy, radius, .. } => {
            Some(Part { left: cx - radius, right: cx + radius, cy: *cy })
        }
        // An outline is inset by half its width, so its painted edge lies that far outside.
        DrawCommand::StrokeRect { rect, width, .. } if rect.h < face.h - 1.0 => {
            Some(Part { left: rect.x - width * 0.5, right: rect.right() + width * 0.5, cy: rect.center_y() })
        }
        DrawCommand::FillRect { rect, .. } if rect.h < 10.0 => {
            Some(Part { left: rect.x, right: rect.right(), cy: rect.center_y() })
        }
        _ => None,
    }).filter(|p| inside(*p)).collect()
}

fn face_of_in(commands: &[DrawCommand], part: Part) -> Option<Rect> {
    faces_in(commands).into_iter()
        .filter(|f| part.left >= f.x - 0.01 && part.right <= f.right() + 0.01 && part.cy > f.y && part.cy < f.bottom())
        .min_by(|a, b| (a.w * a.h).total_cmp(&(b.w * b.h)))
}

/// The smallest face that holds the part.
pub(crate) fn face_of(frame: &SceneFrame, part: Part) -> Option<Rect> {
    face_of_in(&frame.overlay, part).or_else(|| face_of_in(&frame.commands, part))
}

/// Text parts painted with `label`.
pub(crate) fn labels(frame: &SceneFrame, label: &str) -> Vec<Part> {
    let measurer = CachedTextMeasurer::new();
    frame.all_commands().filter_map(|cmd| text_part(cmd, &measurer))
        .filter(|(text, _)| *text == label).map(|(_, p)| p).collect()
}

/// Asserts that each `label` sits on the vertical center of its face. With `symmetric`, the
/// face's whole content also keeps equal margins on both sides.
pub(crate) fn assert_centered(frame: &SceneFrame, labels_to_check: &[&str], dpr: f32, symmetric: bool, case: &str) {
    check_centered(frame, labels_to_check, 0.0, true, dpr, symmetric, case);
}

/// Like `assert_centered` for a full frame: only checks the copies of each label whose face is
/// at least `min_face_h` tall. Copies of the same words in running text or in a smaller control
/// elsewhere do not count, but at least one copy must sit on such a face.
#[cfg(feature = "visual-fixture")]
fn assert_centered_in(frame: &SceneFrame, labels_to_check: &[&str], min_face_h: f32, dpr: f32,
    symmetric: bool, case: &str) {
    check_centered(frame, labels_to_check, min_face_h, false, dpr, symmetric, case);
}

#[allow(clippy::too_many_arguments)]
fn check_centered(frame: &SceneFrame, labels_to_check: &[&str], min_face_h: f32, every_copy: bool, dpr: f32,
    symmetric: bool, case: &str) {
    let measurer = CachedTextMeasurer::new();
    let v_tol = if dpr >= 2.0 { 0.25 } else { 0.5 };
    for label in labels_to_check {
        let mut found = Vec::new();
        for layer in [&frame.commands, &frame.overlay] {
            for (_, part) in layer.iter().filter_map(|cmd| text_part(cmd, &measurer)).filter(|(text, _)| *text == *label) {
                let face = face_of_in(layer, part);
                if if every_copy { face.is_none_or(|f| f.h >= min_face_h) } else { face.is_some_and(|f| f.h >= min_face_h) } {
                    found.push((layer, part, face));
                }
            }
        }
        assert!(!found.is_empty(), "{case} @{dpr}x: no {label:?} on a face");
        for (layer, part, face) in found {
            let face = face.unwrap_or_else(|| panic!("{case} @{dpr}x: {label:?} has no face"));
            let dy = part.cy - face.center_y();
            assert!(dy.abs() <= v_tol, "{case} @{dpr}x: {label:?} is {dy:+.2}px off the center of {face:?}");
            if symmetric {
                let content = parts_in(layer, &measurer, face);
                let left = content.iter().map(|p| p.left).fold(f32::MAX, f32::min);
                let right = content.iter().map(|p| p.right).fold(f32::MIN, f32::max);
                let skew = (left - face.x) - (face.right() - right);
                // Each part lands on whole device pixels, so the margins can differ by one device pixel.
                assert!(skew.abs() <= 1.0 / dpr + 0.01, "{case} @{dpr}x: {label:?} margins differ by {skew:+.2}px in {face:?} {content:?}");
                for p in &content {
                    let dy = p.cy - face.center_y();
                    assert!(dy.abs() <= v_tol, "{case} @{dpr}x: a part of {label:?} is {dy:+.2}px off center {p:?}");
                }
            }
        }
    }
}

/// Representative fixture scenes at both pixel ratios, both themes and two reading sizes.
#[cfg(feature = "visual-fixture")]
mod scenes {
    use super::assert_centered_in;
    use crate::app::VfWebApp;
    use crate::tokens::RectExt;
    use vf_gpui::scene::SceneFrame;
    use vf_gpui::theme::ThemeMode;

    fn frame(scene: &str, mode: ThemeMode, dpr: f32, font_scale: f32) -> SceneFrame {
        let mut app = VfWebApp::new(mode, false);
        assert_eq!(app.theme.set_font_scale(font_scale), font_scale, "reading size in range");
        app.set_reduced_motion(true);
        app.set_now_ms(10_000);
        app.load_demo_state(scene);
        let _ = app.render_frame(1440.0, 900.0, dpr);
        app.render_frame(1440.0, 900.0, dpr).scene
    }

    #[test]
    fn controls_center_their_content_at_each_ratio_theme_and_reading_size() {
        // (scene, labels, whether the whole content of each face keeps equal side margins)
        let cases: &[(&str, &[&str], bool)] = &[
            ("ctx-popover-full", &["40%", "60%", "80%", "Send"], true),
            // The search glyph is drawn with lines. `topbar.rs` checks the side margins of the top bar pills.
            ("ctx-popover-full", &["⌘K", "+39", "−1"], false),
            ("danger", &["Full access", "Stop"], true),
            ("topbar-narrow-full-access", &["Full access"], true),
            ("deck-running-typing", &["Steer"], true),
            ("changes-apply-header", &["Apply"], true),
            ("changes-apply-header", &["Changes"], false),
            ("apply-preflight", &["Apply", "Cancel"], true),
            ("dialog-keycap", &["JS worker", "tools", "Keep read-only preview", "Trust this hash"], true),
            ("revert-irreversible-dialog", &["Revert", "Cancel"], true),
            ("rollback-button-focused", &["Roll back 2 files", "Cancel"], true),
            ("host-menu", &["Details"], false),
            ("team-retire-confirm", &["Apply and retire", "Discard and retire", "Cancel"], true),
            ("team-archive-confirm", &["Discard and archive", "Cancel"], true),
            ("approval-plain", &["Allow once", "Deny"], true),
            ("approval-split", &["Allow once"], false),
            ("ask-card-multi", &["Submit"], true),
            ("plan-card-pending", &["Implement", "Revise"], true),
            ("cmdk-error", &["Switch model", "Edit prompt"], true),
            ("hover-four-classes", &["Cancel"], true),
        ];
        let mut failures = Vec::new();
        for dpr in [1.0, 2.0] {
            for mode in [ThemeMode::Light, ThemeMode::Dark] {
                for font_scale in [1.0, 1.25] {
                    for (scene, labels, symmetric) in cases {
                        let case = format!("{scene} {mode:?} x{font_scale}");
                        // Controls here are at least 20px tall (19px inside an outline). Smaller
                        // copies of the same words belong to other surfaces.
                        let frame = frame(scene, mode, dpr, font_scale);
                        if let Err(err) = std::panic::catch_unwind(|| assert_centered_in(&frame, labels, 19.0, dpr, *symmetric, &case)) {
                            failures.push(err.downcast_ref::<String>().cloned().unwrap_or_default());
                        }
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{} off-center controls:\n{}", failures.len(), failures.join("\n"));
    }

    /// Space between the model chevron and the permission icon, and between the permission chevron and the
    /// context ruler gauge, in an empty session at `width`.
    fn deck_row_gaps(width: f32, height: f32, coarse: bool) -> (bool, f32, f32) {
        use vf_gpui::scene::DrawCommand;
        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.set_reduced_motion(true);
        app.set_now_ms(10_000);
        app.set_input_modality(crate::state::InputModality { coarse_pointer: coarse, can_hover: !coarse });
        app.load_demo_state("empty");
        let _ = app.render_frame(width, height, 2.0);
        let frame = app.render_frame(width, height, 2.0).scene;
        let hit = |action: &str| frame.hit_regions.iter().find(|h| h.action == action)
            .unwrap_or_else(|| panic!("{width} coarse {coarse}: no {action}")).rect;
        let (model, perm, ruler) = (hit("composer:model_menu"), hit("composer:perm_menu"), hit("composer:usage_menu"));
        assert!(model.right() <= perm.x && perm.right() <= ruler.x, "{width} coarse {coarse}: {model:?} {perm:?} {ruler:?}");
        let icons_in = |r: vf_gpui::layout::Rect| -> Vec<vf_gpui::layout::Rect> {
            frame.all_commands().filter_map(|cmd| match cmd {
                DrawCommand::Icon { rect, .. } if (rect.x + rect.w * 0.5) > r.x && (rect.x + rect.w * 0.5) < r.right()
                    && (rect.y + rect.h * 0.5) > r.y && (rect.y + rect.h * 0.5) < r.y + r.h => Some(*rect),
                _ => None,
            }).collect()
        };
        let model_chevron = icons_in(model).into_iter().map(|r| r.right()).fold(f32::MIN, f32::max);
        let perm_icons = icons_in(perm);
        let shield = perm_icons.iter().map(|r| r.x).fold(f32::MAX, f32::min);
        let perm_chevron = perm_icons.iter().map(|r| r.right()).fold(f32::MIN, f32::max);
        let gauge = frame.all_commands().filter_map(|cmd| match cmd {
            DrawCommand::FillRect { rect, .. } if rect.h <= 4.0 && rect.x >= ruler.x && rect.right() <= ruler.right() => Some(rect.x),
            _ => None,
        }).fold(f32::MAX, f32::min);
        let full = !super::labels(&frame, "Qwen3.8-27B").is_empty();
        (full, shield - model_chevron, gauge - perm_chevron)
    }

    #[test]
    fn narrow_deck_tightens_its_buttons_before_it_cuts_the_model_name() {
        for coarse in [false, true] {
            let (full, model_gap, ruler_gap) = deck_row_gaps(390.0, 844.0, coarse);
            assert!(full, "390 coarse {coarse}: model name cut");
            assert!((0.0..=18.0).contains(&model_gap) && (0.0..=18.0).contains(&ruler_gap), "390 coarse {coarse}: gaps {model_gap} {ruler_gap}");
        }
        let (full, model_gap, ruler_gap) = deck_row_gaps(1440.0, 900.0, false);
        assert!(full);
        assert_eq!((model_gap, ruler_gap), (26.0, 22.5), "1440 keeps regular buttons");
    }
}

#[test]
fn plugin_page_tabs_center_labels_and_counted_builtins_keep_left_alignment() {
    use crate::tokens::Palette2026;
    use crate::ui::tabs::{self, PageTab};
    use vf_gpui::scene::SceneBuilder;
    use vf_gpui::theme::ThemeMode;

    let measurer = CachedTextMeasurer::new();
    let pal = Palette2026::for_mode(ThemeMode::Light);
    let head = Rect::new(0.0, 0.0, 600.0, 44.0);
    let pages = [
        PageTab { plugin: "image-studio", plugin_title: "Image Studio", view: "create", title: "Create" },
        PageTab { plugin: "image-studio", plugin_title: "Image Studio", view: "library", title: "Library" },
        PageTab { plugin: "image-studio", plugin_title: "Image Studio", view: "gallery", title: "Gallery" },
    ];

    for dpr in [1.0_f32, 2.0] {
        let v_tol = if dpr >= 2.0 { 0.25 } else { 0.5 };
        for active in [None, Some(0), Some(1), Some(2)] {
            let mut scene = SceneBuilder::new(600.0, 44.0, dpr);
            let _ = tabs::page_tabs(&mut scene, &pal, &measurer, head, 12.0, 588.0, &pages, active, false, 3, false, "view:page");
            let frame = scene.finish();
            for (index, page) in pages.iter().enumerate() {
                let target = format!("{}/{}", page.plugin, page.view);
                let face = frame.hit_regions.iter()
                    .find(|h| h.action == "view:page" && h.payload == target)
                    .unwrap_or_else(|| panic!("@{dpr}x active={active:?}: missing hit for {}", page.title))
                    .rect;
                let found = labels(&frame, page.title);
                assert_eq!(found.len(), 1, "@{dpr}x active={active:?}: expected one label for {}", page.title);
                let part = found[0];
                let dy = part.cy - face.center_y();
                assert!(dy.abs() <= v_tol, "@{dpr}x active={active:?}: {} is {dy:+.2}px off vertical center of {face:?}", page.title);
                let skew = (part.left - face.x) - (face.right() - part.right);
                assert!(skew.abs() <= 1.0 / dpr + 0.01,
                    "@{dpr}x active={active:?}: {} margins differ by {skew:+.2}px in {face:?} ({part:?})", page.title);
                if active == Some(index) {
                    assert_centered(&frame, &[page.title], dpr, true, &format!("page-tab-selected-{}", page.title));
                }
            }
        }

        let mut scene = SceneBuilder::new(600.0, 44.0, dpr);
        let _ = tabs::builtins(&mut scene, &pal, &measurer, head, 12.0, 588.0, &[("team", "Team", 3)], Some("team"));
        let frame = scene.finish();
        let team = labels(&frame, "Team");
        let count = labels(&frame, "3");
        assert_eq!((team.len(), count.len()), (1, 1), "@{dpr}x: Team 3 should paint label and count");
        let face = face_of(&frame, team[0]).expect("selected Team 3 tab has a face");
        let left_margin = team[0].left - face.x;
        let right_margin = face.right() - team[0].right;
        assert!((left_margin - 10.0).abs() <= 1.0 / dpr + 0.01,
            "@{dpr}x: Team 3 label should stay left-aligned at pad=10, got left={left_margin:.2}");
        assert!(right_margin > left_margin + 5.0,
            "@{dpr}x: Team 3 count should sit to the right of label (left={left_margin:.2}, right={right_margin:.2})");
        assert!(count[0].left > team[0].right + 4.0,
            "@{dpr}x: count {:?} should follow Team {:?}", count[0], team[0]);
    }
}
