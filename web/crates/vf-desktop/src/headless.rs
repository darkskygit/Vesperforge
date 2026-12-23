use std::rc::Rc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLPixelFormat, MTLTexture, MTLTextureUsage};
use vf_web::app::RenderedAppFrame;

#[cfg(feature = "visual-fixture")]
use std::{fs, path::Path};
#[cfg(feature = "visual-fixture")]
use vf_gpui::{scene::DrawCommand, theme::ThemeMode};
#[cfg(feature = "visual-fixture")]
use vf_web::{
    app::{UiEvent, VfWebApp},
    state::{ClientIntent::PluginQuery, InputModality},
};

use crate::core_text::CoreTextMeasurer;
use crate::renderer::MetalRenderer;

/// Encodes a tightly packed `BGRA8Unorm` pixel buffer as a lossless RGBA PNG.
pub fn encode_bgra_to_png(width: u32, height: u32, bgra: &[u8]) -> Result<Vec<u8>, String> {
    let mut rgba = Vec::with_capacity(bgra.len());
    for px in bgra.chunks_exact(4) {
        if let [b, g, r, a] = *px {
            rgba.extend_from_slice(&[r, g, b, a]);
        }
    }
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, width, height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut w = enc.write_header().map_err(|e| e.to_string())?;
    w.write_image_data(&rgba).map_err(|e| e.to_string())?;
    w.finish().map_err(|e| e.to_string())?;
    Ok(out)
}

/// Offscreen Metal rendering surface for headless captures and pixel calibration tests.
pub struct HeadlessSurface {
    pub renderer: MetalRenderer,
    pub measurer: Rc<CoreTextMeasurer>,
    target: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    size: (u32, u32),
}

impl HeadlessSurface {
    /// Initializes an offscreen Metal renderer and CoreText measurer.
    pub fn new() -> Result<Self, String> {
        Ok(Self {
            renderer: MetalRenderer::new()?,
            measurer: Rc::new(CoreTextMeasurer::new()),
            target: None,
            size: (0, 0),
        })
    }

    pub(crate) fn ensure_target(
        &mut self,
        w: u32,
        h: u32,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, String> {
        if self.size != (w, h) || self.target.is_none() {
            self.target = Some(self.renderer.ctx.create_texture(
                w,
                h,
                MTLPixelFormat::BGRA8Unorm,
                MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead,
            )?);
            self.size = (w, h);
        }
        self.target
            .clone()
            .ok_or_else(|| "missing offscreen target".to_owned())
    }

    /// Renders `frame` offscreen and reads back tightly packed `BGRA8Unorm` pixels.
    pub fn render_bgra(
        &mut self,
        frame: &RenderedAppFrame,
        dark: bool,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        let dpr = frame.scene.dpr.max(1.0);
        let (w, h) = (
            (frame.scene.width * dpr).round().max(1.0) as u32,
            (frame.scene.height * dpr).round().max(1.0) as u32,
        );
        let target = self.ensure_target(w, h)?;
        self.renderer
            .render_app_frame(frame, &self.measurer, dark, &target)?;
        Ok((w, h, self.renderer.ctx.readback_bgra(&target, w, h)))
    }

    /// Renders `frame` offscreen and returns lossless PNG bytes.
    pub fn render_png(&mut self, frame: &RenderedAppFrame, dark: bool) -> Result<Vec<u8>, String> {
        let (w, h, bgra) = self.render_bgra(frame, dark)?;
        encode_bgra_to_png(w, h, &bgra)
    }
}

#[cfg(feature = "visual-fixture")]
pub(crate) fn ensure_demo_images(
    renderer: &mut MetalRenderer,
    frame: &RenderedAppFrame,
) -> Result<(), String> {
    for cmd in frame.scene.commands.iter().chain(&frame.scene.overlay) {
        if let DrawCommand::Image { hash, .. } = cmd
            && !renderer.has_image(hash)
            && let Some((idx, w, h)) = crate::demo_assets::demo_image_info(hash)
        {
            let img = crate::demo_assets::generate_demo_image(idx, w, h);
            let _ = renderer.set_image_bgra(hash, img.width, img.height, &img.bgra)?;
        }
    }
    Ok(())
}

/// Runs `--capture-demos` headless Metal rendering over requested demo scenes, sizes, and themes.
#[cfg(feature = "visual-fixture")]
pub fn run_capture_demos(args: &[String]) -> Result<usize, String> {
    let (mut all, mut scenes_arg, mut sizes_arg, mut themes_arg, mut out_dir) = (
        false,
        None,
        "1440x900".to_owned(),
        "light,dark".to_owned(),
        None,
    );
    let (mut dpr, mut touch, mut i) = (2.0f32, false, 0usize);
    while i < args.len() {
        match args.get(i).map(String::as_str) {
            Some("--all") => all = true,
            Some("--scenes") => {
                i += 1;
                scenes_arg = args.get(i).cloned();
            }
            Some("--sizes") => {
                i += 1;
                if let Some(v) = args.get(i) {
                    sizes_arg = v.clone();
                }
            }
            Some("--themes") => {
                i += 1;
                if let Some(v) = args.get(i) {
                    themes_arg = v.clone();
                }
            }
            Some("--dpr") => {
                i += 1;
                dpr = args
                    .get(i)
                    .ok_or("missing --dpr")?
                    .parse()
                    .map_err(|_| "bad --dpr")?;
            }
            Some("--input") => {
                i += 1;
                touch = args.get(i).map(String::as_str) == Some("touch");
            }
            Some("--out") => {
                i += 1;
                out_dir = args.get(i).cloned();
            }
            _ => {}
        }
        i += 1;
    }
    let out = out_dir.ok_or("missing --out <dir>")?;
    fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let scenes: Vec<String> = if all {
        vf_web::demo::DEMO_SCENES
            .iter()
            .map(|s| (*s).to_owned())
            .collect()
    } else {
        scenes_arg
            .ok_or("pass --all or --scenes a,b")?
            .split(',')
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect()
    };
    let sizes: Vec<(u32, u32)> = sizes_arg
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| {
            let (w, h) = s.split_once('x').ok_or_else(|| format!("bad size {s}"))?;
            Ok((
                w.parse().map_err(|_| format!("bad width {w}"))?,
                h.parse().map_err(|_| format!("bad height {h}"))?,
            ))
        })
        .collect::<Result<_, String>>()?;
    let (mut surface, mut written) = (HeadlessSurface::new()?, 0usize);
    let measurer_dyn: Rc<dyn vf_gpui::text::TextMeasurer> = surface.measurer.clone();
    for &(w, h) in &sizes {
        for theme in themes_arg.split(',').filter(|s| !s.is_empty()) {
            let (dark, mode) = (
                theme == "dark",
                if theme == "dark" {
                    ThemeMode::Dark
                } else {
                    ThemeMode::Light
                },
            );
            for scene in &scenes {
                let mut app = VfWebApp::new(mode, false);
                app.measurer.set_backend(Rc::clone(&measurer_dyn));
                app.set_input_modality(InputModality {
                    coarse_pointer: touch,
                    can_hover: !touch,
                });
                let team = scene == "team"
                    || scene.starts_with("team-")
                    || matches!(
                        scene.as_str(),
                        "at-team-members"
                            | "drawer-narrow-team"
                            | "drawer-narrow-peek"
                            | "peek-running"
                    );
                let wall_origin: u64 = if team {
                    1_781_532_030_000
                } else {
                    1_735_689_600_000
                };
                app.set_now_ms(1000);
                app.set_local_clock_ms(wall_origin + 1000);
                app.load_demo_state(scene);
                app.set_native_text_input(false);
                let mut frame = app.render_frame(w as f32, h as f32, dpr);
                let query = |intent: &_| matches!(intent, PluginQuery { .. });
                for step in 1..=42 {
                    vf_web::demo::settle_studio_demo_queries(&mut app, &frame, scene);
                    let now = 1000 + step * 1000;
                    app.set_now_ms(now);
                    app.set_local_clock_ms(wall_origin + now);
                    frame = app.render_frame(w as f32, h as f32, dpr);
                    if step >= 3 && !frame.intents.iter().any(query) {
                        break;
                    }
                }
                ensure_demo_images(&mut surface.renderer, &frame)?;
                surface.renderer.invalidate_content_cache();
                let base = format!("{scene}.{theme}.{w}x{h}");
                fs::write(
                    Path::new(&out).join(format!("{base}.png")),
                    surface.render_png(&frame, dark)?,
                )
                .map_err(|e| e.to_string())?;
                written += 1;
                for sub in crate::demo_assets::CLICK_SUBSTATES
                    .iter()
                    .filter(|c| c.scene == scene.as_str())
                {
                    if let Some(hit) = frame
                        .scene
                        .hit_regions
                        .iter()
                        .find(|r| r.action == sub.action && r.payload == sub.payload)
                    {
                        let (cx, cy) =
                            (hit.rect.x + hit.rect.w * 0.5, hit.rect.y + hit.rect.h * 0.5);
                        let _ = app.dispatch_ui_event(UiEvent::PointerDown {
                            x: cx,
                            y: cy,
                            clicks: 1,
                            shift: false,
                            mod_primary: false,
                            button: 0,
                            touch,
                        });
                        let _ = app.dispatch_ui_event(UiEvent::PointerUp { x: cx, y: cy });
                        let sf = app.render_frame(w as f32, h as f32, dpr);
                        ensure_demo_images(&mut surface.renderer, &sf)?;
                        surface.renderer.invalidate_content_cache();
                        fs::write(
                            Path::new(&out).join(format!("{base}.{}.png", sub.suffix)),
                            surface.render_png(&sf, dark)?,
                        )
                        .map_err(|e| e.to_string())?;
                        written += 1;
                    }
                }
            }
        }
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use vf_gpui::layout::Rect;
    use vf_gpui::scene::DrawCommand;

    use crate::renderer::PlateSpec;

    use super::HeadlessSurface;

    fn render_raw(
        s: &mut HeadlessSurface,
        w: u32,
        h: u32,
        dpr: f32,
        dark: bool,
        cmds: &[DrawCommand],
        plates: &[PlateSpec<'_>],
    ) -> (u32, u32, Vec<u8>) {
        let target = s.ensure_target(w, h).expect("target");
        s.renderer
            .render_commands_and_plates(cmds, plates, &s.measurer, dark, w, h, dpr, &target)
            .expect("render");
        (w, h, s.renderer.ctx.readback_bgra(&target, w, h))
    }

    fn px_rgba(bgra: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * w + x) * 4) as usize;
        [bgra[i + 2], bgra[i + 1], bgra[i], bgra[i + 3]]
    }

    fn surface_or_skip() -> Option<HeadlessSurface> {
        match HeadlessSurface::new() {
            Ok(s) => Some(s),
            Err(e) if std::env::var("VF_REQUIRE_METAL").as_deref() == Ok("1") => {
                panic!("Metal required: {e}")
            }
            Err(_) => None,
        }
    }

    #[test]
    fn metal_srgb_alpha_blend_matches_canvas_formula() {
        let Some(mut s) = surface_or_skip() else {
            return;
        };
        let cmds = vec![
            DrawCommand::FillRect {
                rect: Rect::new(0.0, 0.0, 32.0, 32.0),
                color: "#151618".into(),
                radius: 0.0,
            },
            DrawCommand::FillRect {
                rect: Rect::new(0.0, 0.0, 32.0, 32.0),
                color: "rgba(255, 255, 255, 0.08)".into(),
                radius: 0.0,
            },
        ];
        let (w, _, bgra) = render_raw(&mut s, 32, 32, 1.0, true, &cmds, &[]);
        let got = px_rgba(&bgra, w, 16, 16);
        let expect = [
            (21.0f32 * 0.92 + 255.0 * 0.08).round() as u8,
            (22.0f32 * 0.92 + 255.0 * 0.08).round() as u8,
            (24.0f32 * 0.92 + 255.0 * 0.08).round() as u8,
        ];
        for c in 0..3 {
            assert!(
                (got[c] as i32 - expect[c] as i32).abs() <= 1,
                "ch {c}: got {got:?}, expect {expect:?}"
            );
        }
    }

    #[test]
    fn metal_shadow_preserves_interior_and_decays_monotonically() {
        let Some(mut s) = surface_or_skip() else {
            return;
        };
        let cmds = vec![
            DrawCommand::FillRect {
                rect: Rect::new(0.0, 0.0, 128.0, 128.0),
                color: "#ffffff".into(),
                radius: 0.0,
            },
            DrawCommand::Shadow {
                rect: Rect::new(32.0, 32.0, 64.0, 48.0),
                radius: 8.0,
                offset_y: 4.0,
                blur: 12.0,
                color: "rgba(0, 0, 0, 0.5)".into(),
            },
        ];
        let (w, _, bgra) = render_raw(&mut s, 128, 128, 1.0, false, &cmds, &[]);
        assert_eq!(
            px_rgba(&bgra, w, 64, 56)[0],
            255,
            "interior must stay unpolluted"
        );
        let (d1, d2, d3) = (
            px_rgba(&bgra, w, 64, 84)[0],
            px_rgba(&bgra, w, 64, 90)[0],
            px_rgba(&bgra, w, 64, 98)[0],
        );
        assert!(
            d1 < 255 && d1 < d2 && d2 <= d3,
            "shadow decay not monotonic: {d1} {d2} {d3}"
        );
    }

    #[test]
    fn metal_gradient_fill_switches_orientation_for_narrow_tall_rects() {
        let Some(mut s) = surface_or_skip() else {
            return;
        };
        let cmds = vec![
            DrawCommand::GradientFill {
                rect: Rect::new(8.0, 8.0, 32.0, 100.0),
                top: "#ff0000".into(),
                bottom: "#0000ff".into(),
            },
            DrawCommand::GradientFill {
                rect: Rect::new(50.0, 8.0, 100.0, 32.0),
                top: "#ff0000".into(),
                bottom: "#0000ff".into(),
            },
        ];
        let (w, _, bgra) = render_raw(&mut s, 160, 120, 1.0, false, &cmds, &[]);
        let (nl, nr) = (px_rgba(&bgra, w, 10, 58), px_rgba(&bgra, w, 38, 58));
        assert!(
            nl[0] > 200 && nr[2] > 200,
            "narrow tall rect must be horizontal: L={nl:?} R={nr:?}"
        );
        let (wt, wb) = (px_rgba(&bgra, w, 100, 10), px_rgba(&bgra, w, 100, 38));
        assert!(
            wt[0] > 200 && wb[2] > 200,
            "wide rect must be vertical: T={wt:?} B={wb:?}"
        );
    }

    #[test]
    fn metal_gradient_stroke_is_strictly_inner_one_pixel_ring() {
        let Some(mut s) = surface_or_skip() else {
            return;
        };
        let cmds = vec![
            DrawCommand::FillRect {
                rect: Rect::new(0.0, 0.0, 64.0, 64.0),
                color: "#000000".into(),
                radius: 0.0,
            },
            DrawCommand::GradientStroke {
                rect: Rect::new(10.0, 10.0, 40.0, 40.0),
                radius: 0.0,
                top: "#ff0000".into(),
                bottom: "#00ff00".into(),
            },
        ];
        let (w, _, bgra) = render_raw(&mut s, 64, 64, 1.0, true, &cmds, &[]);
        assert_eq!(
            px_rgba(&bgra, w, 30, 30)[0..3],
            [0, 0, 0],
            "center must remain background"
        );
        assert_eq!(
            px_rgba(&bgra, w, 30, 8)[0..3],
            [0, 0, 0],
            "outside must have no bleed"
        );
        assert!(
            px_rgba(&bgra, w, 30, 10)[0] > 200,
            "top inner edge must be red"
        );
        assert!(
            px_rgba(&bgra, w, 30, 49)[1] > 200,
            "bottom inner edge must be green"
        );
    }

    #[test]
    fn metal_float_plate_blurs_when_translucent_and_short_circuits_when_opaque() {
        let Some(mut s) = surface_or_skip() else {
            return;
        };
        let bg = vec![
            DrawCommand::FillRect {
                rect: Rect::new(0.0, 0.0, 64.0, 128.0),
                color: "#000000".into(),
                radius: 0.0,
            },
            DrawCommand::FillRect {
                rect: Rect::new(64.0, 0.0, 64.0, 128.0),
                color: "#ffffff".into(),
                radius: 0.0,
            },
        ];
        let trans = PlateSpec {
            rect: Rect::new(24.0, 24.0, 80.0, 80.0),
            radius: 8.0,
            fill: "rgba(128, 128, 128, 0.2)",
            border_top: "#ff0000",
            border_bottom: "#0000ff",
            panel_shadow: false,
            shadow_color: "rgba(0, 0, 0, 0.0)",
            opacity: 1.0,
        };
        let (w, _, bgra) = render_raw(&mut s, 128, 128, 1.0, false, &bg, &[trans]);
        let (p1, p2, p3, p4) = (
            px_rgba(&bgra, w, 54, 64)[0],
            px_rgba(&bgra, w, 61, 64)[0],
            px_rgba(&bgra, w, 66, 64)[0],
            px_rgba(&bgra, w, 74, 64)[0],
        );
        assert!(
            p1 < p2 && p2 < p3 && p3 < p4,
            "expected smooth S-curve blur: {p1} {p2} {p3} {p4}"
        );

        let opaque = PlateSpec {
            rect: Rect::new(24.0, 24.0, 80.0, 80.0),
            radius: 0.0,
            fill: "#808080",
            border_top: "#ff0000",
            border_bottom: "#0000ff",
            panel_shadow: false,
            shadow_color: "rgba(0, 0, 0, 0.0)",
            opacity: 1.0,
        };
        let (w2, _, bgra2) = render_raw(&mut s, 128, 128, 1.0, false, &bg, &[opaque]);
        assert_eq!(
            px_rgba(&bgra2, w2, 40, 64)[0],
            px_rgba(&bgra2, w2, 88, 64)[0],
            "opaque plate must have zero background bleed"
        );
        assert!(
            px_rgba(&bgra2, w2, 64, 24)[0] > 200,
            "top border must use border_top"
        );
        assert!(
            px_rgba(&bgra2, w2, 64, 103)[2] > 200,
            "bottom border must use border_bottom"
        );
    }

    #[test]
    fn metal_atlas_grow_and_reset_keeps_all_glyphs_intact() {
        let Some(mut s) = surface_or_skip() else {
            return;
        };
        s.renderer.atlas.gray = crate::atlas::ShelfPage::new(64, 128, 1);
        let draw_line = |text: &str| {
            vec![
                DrawCommand::FillRect {
                    rect: Rect::new(0.0, 0.0, 320.0, 48.0),
                    color: "#000000".into(),
                    radius: 0.0,
                },
                DrawCommand::Text {
                    x: 8.0,
                    y: 8.0,
                    text: text.into(),
                    color: "#ffffff".into(),
                    size: 22.0,
                    line_height: 28.0,
                    mono: false,
                    weight: 600,
                    italic: false,
                    max_width: None,
                    align: vf_gpui::scene::TextAlign::Left,
                },
            ]
        };
        let (w, h, bgra1) = render_raw(
            &mut s,
            320,
            48,
            1.0,
            true,
            &draw_line("ABCDEFGHIJKLMN"),
            &[],
        );
        assert_eq!(
            s.renderer.atlas.gray.width, 128,
            "atlas should grow from 64 to 128"
        );
        let has_ink = |buf: &[u8], x0: u32, x1: u32| {
            (0..h).any(|y| (x0..x1).any(|x| px_rgba(buf, w, x, y)[0] > 80))
        };
        assert!(has_ink(&bgra1, 6, 30), "first glyph missing after grow");
        assert!(has_ink(&bgra1, 180, 260), "last glyph missing after grow");

        let gen_before = s.renderer.atlas.gray.generation;
        let _ = s.renderer.atlas.gray.allocate(120, 80);
        let (_, _, bgra2) = render_raw(&mut s, 320, 48, 1.0, true, &draw_line("OPQRSTUVWXYZ"), &[]);
        assert!(
            s.renderer.atlas.gray.generation > gen_before,
            "atlas should trigger reset"
        );
        assert!(has_ink(&bgra2, 6, 30), "first glyph missing after reset");
        assert!(has_ink(&bgra2, 160, 240), "last glyph missing after reset");
    }

    #[test]
    fn metal_wide_disjoint_path_and_empty_path_render_safely() {
        let Some(mut s) = surface_or_skip() else {
            return;
        };
        let cmds = vec![
            DrawCommand::FillRect {
                rect: Rect::new(0.0, 0.0, 3020.0, 48.0),
                color: "#000000".into(),
                radius: 0.0,
            },
            DrawCommand::Path {
                d: String::new(),
                color: "#ffffff".into(),
                stroke: None,
            },
            DrawCommand::Path {
                d: "M10 10L30 10L30 30L10 30ZM2980 10L3000 10L3000 30L2980 30Z".into(),
                color: "#00ff00".into(),
                stroke: None,
            },
        ];
        let (w, _, bgra) = render_raw(&mut s, 3020, 48, 1.0, true, &cmds, &[]);
        assert!(
            px_rgba(&bgra, w, 20, 20)[1] > 200,
            "left corner subpath must render"
        );
        assert!(
            px_rgba(&bgra, w, 2990, 20)[1] > 200,
            "right corner subpath must render"
        );
        assert_eq!(
            px_rgba(&bgra, w, 1500, 20)[1],
            0,
            "middle gap must stay black"
        );
    }
}
