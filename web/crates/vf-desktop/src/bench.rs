use std::fs;
use std::rc::Rc;
use std::time::Instant;

use objc2_metal::{MTLPixelFormat, MTLTextureUsage};
use serde_json::{Map, Value, json};
use vf_gpui::theme::ThemeMode;
use vf_web::app::{UiEvent, VfWebApp};
use vf_web::state::InputModality;

use crate::headless::{HeadlessSurface, ensure_demo_images};

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn summarize(samples: &[f64]) -> Value {
    if samples.is_empty() {
        return json!({
            "n": 0,
            "min": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
            "mean": 0.0,
        });
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let pct = |p: f64| -> f64 {
        let idx = (((p / 100.0) * n as f64).ceil() as usize)
            .saturating_sub(1)
            .min(n.saturating_sub(1));
        sorted.get(idx).copied().unwrap_or(0.0)
    };
    let mean = sorted.iter().sum::<f64>() / n as f64;
    let min = sorted.first().copied().unwrap_or(0.0);
    let max = sorted.last().copied().unwrap_or(0.0);
    json!({
        "n": n,
        "min": round4(min),
        "p50": round4(pct(50.0)),
        "p95": round4(pct(95.0)),
        "p99": round4(pct(99.0)),
        "max": round4(max),
        "mean": round4(mean),
    })
}

fn is_team_scene(scene: &str) -> bool {
    scene == "team"
        || scene.starts_with("team-")
        || matches!(
            scene,
            "at-team-members" | "drawer-narrow-team" | "drawer-narrow-peek" | "peek-running"
        )
}

/// Runs offscreen Metal frame timing across classic demo scenes using the same clock and
/// alternating scroll invalidation protocol as `tools/wasm_frame_bench.mjs`.
pub fn run_bench_scenes(args: &[String]) -> Result<String, String> {
    let mut scenes_raw: Option<String> = None;
    let mut size_raw = "1440x900".to_owned();
    let mut dpr = 2.0f32;
    let mut theme = "light".to_owned();
    let mut warmup = 30usize;
    let mut frames = 200usize;
    let mut out_path: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args.get(i).map(String::as_str) {
            Some("--bench-scenes") => {
                i += 1;
                scenes_raw = args.get(i).cloned();
            }
            Some("--size") => {
                i += 1;
                if let Some(v) = args.get(i) {
                    size_raw = v.clone();
                }
            }
            Some("--dpr") => {
                i += 1;
                dpr = args
                    .get(i)
                    .ok_or_else(|| "missing --dpr".to_owned())?
                    .parse()
                    .map_err(|_| "bad --dpr".to_owned())?;
            }
            Some("--theme") => {
                i += 1;
                if let Some(v) = args.get(i) {
                    theme = v.clone();
                }
            }
            Some("--warmup") => {
                i += 1;
                warmup = args
                    .get(i)
                    .ok_or_else(|| "missing --warmup".to_owned())?
                    .parse()
                    .map_err(|_| "bad --warmup".to_owned())?;
            }
            Some("--frames") => {
                i += 1;
                frames = args
                    .get(i)
                    .ok_or_else(|| "missing --frames".to_owned())?
                    .parse()
                    .map_err(|_| "bad --frames".to_owned())?;
            }
            Some("--out") => {
                i += 1;
                out_path = args.get(i).cloned();
            }
            Some(other) => return Err(format!("unknown bench argument: {other}")),
            None => {}
        }
        i += 1;
    }

    let (w, h) = size_raw
        .split_once('x')
        .ok_or_else(|| format!("bad --size {size_raw}"))?;
    let width: u32 = w.parse().map_err(|_| format!("bad width {w}"))?;
    let height: u32 = h.parse().map_err(|_| format!("bad height {h}"))?;
    let dark = match theme.as_str() {
        "dark" => true,
        "light" => false,
        other => return Err(format!("--theme must be light or dark, got {other}")),
    };
    let mode = if dark {
        ThemeMode::Dark
    } else {
        ThemeMode::Light
    };
    let scenes: Vec<String> = scenes_raw
        .ok_or_else(|| "missing scene list after --bench-scenes".to_owned())?
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    if scenes.is_empty() {
        return Err("at least one scene is required".to_owned());
    }

    let mut surface = HeadlessSurface::new()?;
    let measurer_dyn: Rc<dyn vf_gpui::text::TextMeasurer> = surface.measurer.clone();
    let w_px = (width as f32 * dpr).round().max(1.0) as u32;
    let h_px = (height as f32 * dpr).round().max(1.0) as u32;
    let target = surface.renderer.ctx.create_private_texture(
        w_px,
        h_px,
        MTLPixelFormat::BGRA8Unorm,
        MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead,
    )?;

    let mut scene_results = Map::new();
    for scene in &scenes {
        let mut app = VfWebApp::new(mode, false);
        app.measurer.set_backend(Rc::clone(&measurer_dyn));
        app.set_input_modality(InputModality {
            coarse_pointer: false,
            can_hover: true,
        });
        let wall_origin: u64 = if is_team_scene(scene) {
            1_781_532_030_000
        } else {
            1_735_689_600_000
        };
        app.set_now_ms(1000);
        app.set_local_clock_ms(wall_origin + 1000);
        app.load_demo_state(scene);
        app.set_native_text_input(false);
        let first_frame = app.render_frame(width as f32, height as f32, dpr);
        ensure_demo_images(&mut surface.renderer, &first_frame)?;

        app.set_now_ms(2000);
        app.set_local_clock_ms(wall_origin + 2000);
        let initial_frame = app.render_frame(width as f32, height as f32, dpr);
        ensure_demo_images(&mut surface.renderer, &initial_frame)?;
        let command_count = initial_frame.scene.commands.len();
        let overlay_count = initial_frame.scene.overlay.len();

        app.set_now_ms(2016);
        app.set_local_clock_ms(wall_origin + 2016);
        let probe = app.render_frame(width as f32, height as f32, dpr);
        let clock_invalidates = !probe.content_unchanged;

        surface.renderer.invalidate_content_cache();

        let mut layout_samples = Vec::with_capacity(frames);
        let mut encode_samples = Vec::with_capacity(frames);
        let mut gpu_samples = Vec::with_capacity(frames);
        let mut desktop_render_samples = Vec::with_capacity(frames);
        let mut pipelined_samples = Vec::with_capacity(frames);
        let mut full_samples = Vec::with_capacity(frames);
        let mut unchanged_count = 0usize;

        let total_steps = warmup.saturating_add(frames);
        for step in 0..total_steps {
            let now = 3000 + (step as u64) * 16;
            app.set_now_ms(now);
            app.set_local_clock_ms(wall_origin + now);
            if !clock_invalidates {
                let dy = if step % 2 == 0 { 1.0 } else { -1.0 };
                let _ = app.dispatch_ui_event(UiEvent::Wheel {
                    x: (width as f32) * 0.5,
                    y: (height as f32) * 0.5,
                    delta_x: 0.0,
                    delta_y: dy,
                    delta_mode: 0,
                });
            }
            let t0 = Instant::now();
            let frame = app.render_frame(width as f32, height as f32, dpr);
            let layout_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let timing = surface.renderer.render_app_frame_timed(
                &frame,
                &surface.measurer,
                dark,
                &target,
            )?;
            let full_ms = t0.elapsed().as_secs_f64() * 1000.0;

            if step >= warmup {
                if frame.content_unchanged {
                    unchanged_count += 1;
                }
                layout_samples.push(layout_ms);
                encode_samples.push(timing.encode_cpu_ms);
                gpu_samples.push(timing.gpu_ms);
                desktop_render_samples.push(timing.encode_cpu_ms + timing.gpu_ms);
                pipelined_samples.push((layout_ms + timing.encode_cpu_ms).max(timing.gpu_ms));
                full_samples.push(full_ms);
            }
        }

        scene_results.insert(
            scene.clone(),
            json!({
                "command_count": command_count,
                "overlay_count": overlay_count,
                "clock_invalidates": clock_invalidates,
                "unchanged_count": unchanged_count,
                "layout_cpu_ms": summarize(&layout_samples),
                "encode_cpu_ms": summarize(&encode_samples),
                "gpu_ms": summarize(&gpu_samples),
                "desktop_render_ms": summarize(&desktop_render_samples),
                "pipelined_interval_ms": summarize(&pipelined_samples),
                "full_metal_frame_ms": summarize(&full_samples),
            }),
        );
    }

    let report = json!({
        "config": {
            "width": width,
            "height": height,
            "dpr": dpr,
            "physical_width": w_px,
            "physical_height": h_px,
            "theme": theme,
            "warmup": warmup,
            "frames": frames,
            "scenes": scenes,
        },
        "scenes": Value::Object(scene_results),
    });
    let pretty = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    if let Some(path) = out_path {
        fs::write(&path, format!("{pretty}\n")).map_err(|e| format!("write {path}: {e}"))?;
    }
    Ok(pretty)
}
