use std::path::PathBuf;
use std::rc::Rc;

use serde_json::json;
use vf_gpui::theme::ThemeMode;
use vf_web::app::VfWebApp;
use vf_web::state::InputModality;
use winit::event_loop::EventLoop;
use winit::window::WindowId;

use crate::endpoint::DEFAULT_TOKEN_ENV;
use crate::headless::HeadlessSurface;
use crate::live_transport::{
    BootTarget, HostEffect, LiveTransport, PendingUploadFile, TransportEvent,
};
use crate::macos_menu::DesktopAction;
use crate::transport::{IntentSink, NoopIntentSink};

mod app;
mod handler;
mod policy;
mod session;

use app::DesktopApp;
pub use policy::*;

/// Custom user events that wake the winit runloop without polling timers.
#[derive(Debug)]
enum DesktopEvent {
    Transport(WindowId, TransportEvent),
    MenuAction(DesktopAction),
    OpenUrlsPending,
}

/// Process-wide effects bubbled up from a single `WindowSession` to `DesktopApp`.
enum CrossWindowEffect {
    BearerTokenUpdated {
        token: String,
    },
    BearerTokenCleared {
        base_url: String,
    },
    NotifyAwayChanged {
        enabled: bool,
    },
    NotifyAway {
        active_session_uid: Option<String>,
        title: String,
    },
    ThemeChanged {
        preference: String,
    },
}

enum ActiveTransport {
    Offline(NoopIntentSink),
    Live(LiveTransport),
}

impl ActiveTransport {
    fn execute(&mut self, app: &mut VfWebApp, intents: Vec<vf_web::state::ClientIntent>) {
        match self {
            Self::Offline(sink) => sink.execute(app, intents),
            Self::Live(live) => live.execute(app, intents),
        }
    }

    fn boot_if_live(
        &mut self,
        app: &mut VfWebApp,
        default_cwd: Option<&str>,
        target: Option<BootTarget>,
    ) {
        if let Self::Live(live) = self {
            live.boot_with_target(app, default_cwd, target);
        }
    }

    fn handle_event(&mut self, app: &mut VfWebApp, event: TransportEvent) -> bool {
        match self {
            Self::Offline(_) => false,
            Self::Live(live) => live.handle_event(app, event),
        }
    }

    fn poll_turn_detail(&mut self, app: &mut VfWebApp) {
        if let Self::Live(live) = self {
            live.poll_turn_detail(app);
        }
    }

    fn save_window_size(&mut self, width: u32, height: u32) {
        if let Self::Live(live) = self {
            live.save_window_size(width, height);
        }
    }

    fn save_font_scale(&mut self, scale: f32) {
        if let Self::Live(live) = self {
            live.save_font_scale(scale);
        }
    }

    fn base_url(&self) -> Option<&str> {
        match self {
            Self::Offline(_) => None,
            Self::Live(live) => Some(live.base_url()),
        }
    }

    fn is_address_loading(&self) -> bool {
        match self {
            Self::Offline(_) => false,
            Self::Live(live) => live.is_address_loading(),
        }
    }

    fn flush_drafts(&mut self, app: &mut VfWebApp, force: bool) {
        if let Self::Live(live) = self {
            live.flush_drafts(app, force);
        }
    }

    fn open_branch(&mut self, app: &mut VfWebApp, sid: &str, bid: &str) {
        if let Self::Live(live) = self {
            live.open_branch(app, sid, bid);
        }
    }

    fn open_team(&mut self, app: &mut VfWebApp, team_id: i64) {
        if let Self::Live(live) = self {
            live.open_team(app, team_id);
        }
    }

    fn flush_and_shutdown(&mut self, app: &mut VfWebApp) {
        if let Self::Live(live) = self {
            live.flush_drafts(app, true);
            live.shutdown();
        }
    }

    fn set_bearer_token(&mut self, app: &mut VfWebApp, token: Option<String>) {
        if let Self::Live(live) = self {
            live.set_bearer_token(app, token);
        }
    }

    fn clear_bearer_token_and_require_sign_in(&mut self, app: &mut VfWebApp) {
        if let Self::Live(live) = self {
            live.clear_bearer_token_and_require_sign_in(app);
        }
    }

    fn sync_notify_when_away(&mut self, enabled: bool) {
        if let Self::Live(live) = self {
            live.sync_notify_when_away(enabled);
        }
    }

    fn take_host_effects(&mut self) -> Vec<HostEffect> {
        match self {
            Self::Offline(_) => Vec::new(),
            Self::Live(live) => live.take_host_effects(),
        }
    }

    fn attach_files(&mut self, app: &mut VfWebApp, files: Vec<PendingUploadFile>, is_paste: bool) {
        if let Self::Live(live) = self {
            live.attach_files(app, files, is_paste);
        }
    }

    fn request_scene_images(&mut self, needed: &[(String, bool)]) {
        if let Self::Live(live) = self {
            live.request_scene_images(needed);
        }
    }

    fn remove_pending_upload(&mut self, id: &str) {
        if let Self::Live(live) = self {
            live.remove_pending_upload(id);
        }
    }

    fn evict_loaded_image(&mut self, hash: &str) {
        if let Self::Live(live) = self {
            live.evict_loaded_image(hash);
        }
    }

    fn is_local_preview(&self, hash: &str) -> bool {
        match self {
            Self::Offline(_) => false,
            Self::Live(live) => live.is_local_preview(hash),
        }
    }

    fn has_loaded_image(&self, hash: &str, full: bool) -> bool {
        match self {
            Self::Offline(_) => false,
            Self::Live(live) => live.has_loaded_image(hash, full),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ThemeSelection {
    Light,
    Dark,
    System,
}

struct WindowConfig {
    demo: Option<String>,
    connect: Option<String>,
    data_dir: Option<PathBuf>,
    token_env: String,
    theme: ThemeSelection,
    theme_explicit: bool,
    width: u32,
    height: u32,
    size_explicit: bool,
    open_urls: Vec<String>,
}

fn apply_saved_window_size(cfg: &mut WindowConfig, saved_window_size: Option<(u32, u32)>) {
    if !cfg.size_explicit
        && let Some((w, h)) = saved_window_size
        && w > 0
        && h > 0
    {
        let (cw, ch) = clamp_window_size(w, h);
        cfg.width = cw;
        cfg.height = ch;
    }
}

fn parse_size(raw: &str) -> Result<(u32, u32), String> {
    let (w, h) = raw
        .split_once('x')
        .ok_or_else(|| format!("bad --size {raw}"))?;
    let w: u32 = w.parse().map_err(|_| format!("bad width {w}"))?;
    let h: u32 = h.parse().map_err(|_| format!("bad height {h}"))?;
    if w == 0 || h == 0 {
        return Err(format!("size must be non-zero: {raw}"));
    }
    Ok((w, h))
}

fn parse_window_config(args: &[String]) -> Result<WindowConfig, String> {
    let mut cfg = WindowConfig {
        demo: None,
        connect: None,
        data_dir: None,
        token_env: DEFAULT_TOKEN_ENV.to_owned(),
        theme: ThemeSelection::System,
        theme_explicit: false,
        width: 1440,
        height: 900,
        size_explicit: false,
        open_urls: Vec::new(),
    };
    let mut i = 0usize;
    while i < args.len() {
        match args.get(i).map(String::as_str) {
            Some("--demo") => {
                i += 1;
                let scene = args
                    .get(i)
                    .ok_or_else(|| "missing scene name after --demo".to_owned())?;
                cfg.demo = Some(scene.clone());
            }
            Some("--connect") => {
                i += 1;
                let url = args
                    .get(i)
                    .ok_or_else(|| "missing URL after --connect".to_owned())?;
                cfg.connect = Some(crate::endpoint::validate_connect_url(url)?);
            }
            Some("--data-dir") => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| "missing path after --data-dir".to_owned())?;
                cfg.data_dir = Some(PathBuf::from(raw));
            }
            Some("--token-env") => {
                i += 1;
                let var = args
                    .get(i)
                    .ok_or_else(|| "missing env var name after --token-env".to_owned())?;
                if var.is_empty() {
                    return Err("--token-env requires a non-empty variable name".to_owned());
                }
                cfg.token_env = var.clone();
            }
            Some("--token") => {
                return Err("plaintext --token is not supported, use --token-env <VAR>".to_owned());
            }
            Some("--theme") => {
                i += 1;
                cfg.theme_explicit = true;
                cfg.theme = match args.get(i).map(String::as_str) {
                    Some("light") => ThemeSelection::Light,
                    Some("dark") => ThemeSelection::Dark,
                    Some("system") => ThemeSelection::System,
                    other => {
                        return Err(format!("bad --theme {}", other.unwrap_or("<missing>")));
                    }
                };
            }
            Some("--size") => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| "missing WxH after --size".to_owned())?;
                let (w, h) = parse_size(raw)?;
                let (cw, ch) = clamp_window_size(w, h);
                cfg.width = cw;
                cfg.height = ch;
                cfg.size_explicit = true;
            }
            Some("--open-url") => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| "missing URL after --open-url".to_owned())?;
                crate::deep_link::parse_deep_link(raw)?;
                if cfg.open_urls.len() >= crate::deep_link::MAX_PENDING_DEEP_LINKS {
                    return Err(format!(
                        "too many --open-url arguments (max {})",
                        crate::deep_link::MAX_PENDING_DEEP_LINKS
                    ));
                }
                cfg.open_urls.push(raw.clone());
            }
            Some(other) => return Err(format!("unknown argument: {other}")),
            None => {}
        }
        i += 1;
    }
    #[cfg(not(feature = "visual-fixture"))]
    if cfg.demo.is_some() {
        return Err("--demo requires the visual-fixture feature".to_owned());
    }
    if cfg.demo.is_some() && !cfg.open_urls.is_empty() {
        return Err("--open-url cannot be combined with --demo".to_owned());
    }
    Ok(cfg)
}

/// Launches the native 120Hz `CAMetalLayer` desktop window for either a demo scene or live harness.
pub fn run_window_cli(args: &[String]) -> Result<(), String> {
    let cfg = parse_window_config(args)?;
    let event_loop = EventLoop::<DesktopEvent>::with_user_event()
        .build()
        .map_err(|e| format!("event loop failed: {e}"))?;
    let proxy = event_loop.create_proxy();
    let mut handler = DesktopApp::new(cfg, proxy)?;
    event_loop
        .run_app(&mut handler)
        .map_err(|e| format!("event loop error: {e}"))?;
    if let Some(err) = handler.fatal_error {
        return Err(err);
    }
    Ok(())
}

fn process_cpu_time_ms() -> f64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    if rc != 0 {
        return 0.0;
    }
    let u = unsafe { usage.assume_init() };
    let user_ms = (u.ru_utime.tv_sec as f64) * 1000.0 + (u.ru_utime.tv_usec as f64) / 1000.0;
    let sys_ms = (u.ru_stime.tv_sec as f64) * 1000.0 + (u.ru_stime.tv_usec as f64) / 1000.0;
    user_ms + sys_ms
}

fn wait_idle_kqueue(secs: u64) -> Result<(), String> {
    let kq = unsafe { libc::kqueue() };
    if kq < 0 {
        return Err("kqueue creation failed".to_owned());
    }
    let ts = libc::timespec {
        tv_sec: secs as libc::time_t,
        tv_nsec: 0,
    };
    let rc = unsafe { libc::kevent(kq, std::ptr::null(), 0, std::ptr::null_mut(), 0, &ts) };
    unsafe {
        libc::close(kq);
    }
    if rc < 0 {
        return Err("kevent idle wait failed".to_owned());
    }
    Ok(())
}

/// Converges a static scene, renders one Metal frame, verifies `FrameSchedule::Wait`, suspends
/// for `secs` via `kqueue`, and measures `getrusage(RUSAGE_SELF)` CPU time delta.
pub fn run_check_idle_cpu(secs: u64) -> Result<(String, bool), String> {
    let mut surface = HeadlessSurface::new()?;
    let measurer_dyn: Rc<dyn vf_gpui::text::TextMeasurer> = surface.measurer.clone();
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.measurer.set_backend(measurer_dyn);
    app.set_input_modality(InputModality {
        coarse_pointer: false,
        can_hover: true,
    });
    let wall_origin: u64 = 1_735_689_600_000;
    app.set_now_ms(1000);
    app.set_local_clock_ms(wall_origin + 1000);
    #[cfg(feature = "visual-fixture")]
    app.load_demo_state("cjk-mixed-prose");
    app.set_native_text_input(false);
    let mut frame = app.render_frame(1440.0, 900.0, 2.0);
    for step in 1..=3u64 {
        let now = 1000 + step * 1000;
        app.set_now_ms(now);
        app.set_local_clock_ms(wall_origin + now);
        frame = app.render_frame(1440.0, 900.0, 2.0);
    }
    #[cfg(feature = "visual-fixture")]
    crate::headless::ensure_demo_images(&mut surface.renderer, &frame)?;
    let target = surface.ensure_target(2880, 1800)?;
    surface
        .renderer
        .render_app_frame(&frame, &surface.measurer, false, &target)?;

    let schedule = FrameSchedule::plan(frame.next_timer_ms);
    let cpu_before = process_cpu_time_ms();
    if schedule.action == ScheduleAction::Wait && !schedule.redraw_requested {
        wait_idle_kqueue(secs)?;
    }
    let cpu_after = process_cpu_time_ms();
    let cpu_ms = (cpu_after - cpu_before).max(0.0);
    let cpu_pct = (cpu_ms / (secs as f64 * 1000.0)) * 100.0;
    let pass = frame.next_timer_ms.is_none()
        && schedule.action == ScheduleAction::Wait
        && !schedule.redraw_requested
        && cpu_ms < 1.0;

    let report = json!({
        "seconds": secs,
        "next_timer_ms": frame.next_timer_ms,
        "schedule": match schedule.action {
            ScheduleAction::Wait => "wait",
            ScheduleAction::WaitUntilMs(_) => "wait_until",
        },
        "redraw_requested": schedule.redraw_requested,
        "cpu_ms": (cpu_ms * 10000.0).round() / 10000.0,
        "cpu_pct": (cpu_pct * 10000.0).round() / 10000.0,
        "pass": pass,
    });
    let pretty = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    Ok((pretty, pass))
}

#[cfg(test)]
mod tests;
