use serde_json::json;
use vf_gpui::anchor::DomAnchor;
use vf_gpui::layout::Rect;
use vf_gpui::scene::DrawCommand;
use vf_web::app::RenderedAppFrame;

use crate::headless::HeadlessSurface;
use crate::ime::TextInputHost;

#[test]
fn metal_dual_plane_anchors_block_composer_bleed_and_draw_cmdk_on_top() {
    let mut surface = match HeadlessSurface::new() {
        Ok(s) => s,
        Err(e) if std::env::var("VF_REQUIRE_METAL").as_deref() == Ok("1") => {
            panic!("Metal required: {e}");
        }
        Err(_) => return,
    };
    let comp_rect = Rect::new(20.0, 30.0, 280.0, 44.0);
    let cmdk_rect = Rect::new(20.0, 110.0, 280.0, 36.0);
    let frame_json = json!({
        "scene": {
            "width": 320.0, "height": 200.0, "dpr": 1.0,
            "commands": [DrawCommand::FillRect {
                rect: Rect::new(0.0, 0.0, 320.0, 200.0),
                color: "#000000".to_owned(),
                radius: 0.0,
            }],
            "overlay": [],
            "hit_regions": [],
            "dom_anchors": [
                DomAnchor::composer("vf-composer", comp_rect, true),
                DomAnchor::ephemeral_input("vf-cmdk", "palette", cmdk_rect, "Search", "MMMMMM"),
            ],
            "cursor": "default",
            "host": {
                "left": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0},
                "right": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0},
                "safe_bottom": 0.0,
                "dock": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0}
            }
        },
        "content_unchanged": false,
        "overlay_unchanged": false,
        "scrim": {"color": "#14181e", "opacity": 0.8},
        "float_plates": [{
            "rect": {"x": 10.0, "y": 10.0, "w": 300.0, "h": 180.0},
            "radius": 0.0,
            "fill": "#182028",
            "border_top": "#182028",
            "border_bottom": "#182028",
            "shadow_tier": "panel",
            "shadow_color": "rgba(0, 0, 0, 0.0)",
            "opacity": 1.0
        }],
        "composer_text": "WWWWWW",
        "composer_placeholder": "",
        "composer_disabled": false,
        "composer_theme": {
            "foreground": "#ffffff",
            "muted_foreground": "#888888",
            "font_sans": "system-ui",
            "font_size_px": 20.0,
            "line_height_px": 28.0,
            "ui_font_size_px": 16.0,
            "mono_font_size_px": 16.0
        },
        "ephemeral_opacity": 1.0,
        "safe_mode": false,
        "title": "",
        "security_dialog_open": false,
        "reduced_motion": false
    });
    let Ok(frame) = serde_json::from_value::<RenderedAppFrame>(frame_json) else {
        panic!("test RenderedAppFrame failed to deserialize");
    };

    let mut host = TextInputHost::new();
    let _ = host.sync_frame(&frame, ("s1", "main"), 100);
    let overlay = host.build_overlay(&*surface.measurer, true);
    assert!(!overlay.stage1.is_empty());
    assert!(!overlay.stage4.is_empty());

    let Ok(target) = surface.ensure_target(320, 200) else {
        panic!("target creation failed");
    };
    if let Err(err) = surface.renderer.render_app_frame_with_anchors(
        &frame,
        &overlay,
        &surface.measurer,
        true,
        &target,
    ) {
        panic!("render failed: {err}");
    }
    assert!(surface.renderer.has_content_cache);
    assert_eq!(surface.renderer.cached_stage1, overlay.stage1);

    let bgra = surface.renderer.ctx.readback_bgra(&target, 320, 200);
    let max_bright = |x0: u32, y0: u32, x1: u32, y1: u32| -> u8 {
        let mut best = 0u8;
        for y in y0..y1 {
            for x in x0..x1 {
                let i = ((y * 320 + x) * 4) as usize;
                let r = bgra.get(i + 2).copied().unwrap_or(0);
                let g = bgra.get(i + 1).copied().unwrap_or(0);
                let b = bgra.get(i).copied().unwrap_or(0);
                best = best.max(r).max(g).max(b);
            }
        }
        best
    };

    let composer_peak = max_bright(20, 30, 220, 72);
    assert!(
        composer_peak <= 45,
        "composer text bled through opaque float plate: max channel {composer_peak}"
    );
    let cmdk_peak = max_bright(20, 110, 220, 146);
    assert!(
        cmdk_peak >= 200,
        "cmdk stage4 text did not render above float plate: max channel {cmdk_peak}"
    );

    let mut frame2 = frame;
    frame2.content_unchanged = true;
    frame2.scene.dom_anchors = vec![
        DomAnchor::composer("vf-composer", comp_rect, true),
        DomAnchor::ephemeral_input("vf-cmdk", "palette", cmdk_rect, "Search", "MMMMMM2"),
    ];
    let _ = host.sync_frame(&frame2, ("s1", "main"), 110);
    let overlay2 = host.build_overlay(&*surface.measurer, true);
    assert_eq!(overlay2.stage1, overlay.stage1);
    assert_ne!(overlay2.stage4, overlay.stage4);
    if let Err(err) = surface.renderer.render_app_frame_with_anchors(
        &frame2,
        &overlay2,
        &surface.measurer,
        true,
        &target,
    ) {
        panic!("second render failed: {err}");
    }
    assert!(surface.renderer.has_content_cache);
    assert_eq!(surface.renderer.cached_stage1, overlay2.stage1);
}

#[test]
fn with_context_shares_metal_context_and_isolates_per_window_image_cache() {
    let Ok(first) = super::MetalRenderer::new() else {
        if std::env::var_os("VF_REQUIRE_METAL").is_some() {
            panic!("VF_REQUIRE_METAL=1 set but MetalRenderer::new failed");
        }
        return;
    };
    let Ok(mut second) = super::MetalRenderer::with_context(std::rc::Rc::clone(&first.ctx)) else {
        panic!("MetalRenderer::with_context failed");
    };
    assert!(std::rc::Rc::ptr_eq(&first.ctx, &second.ctx));
    let pixel = [0u8, 128, 255, 255];
    assert!(
        second
            .set_image_bgra("a".repeat(64).as_str(), 1, 1, &pixel)
            .is_ok()
    );
    assert!(second.has_image(&"a".repeat(64)));
    assert!(!first.has_image(&"a".repeat(64)));
}
