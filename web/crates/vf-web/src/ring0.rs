use vf_gpui::boundary::PluginHealthState;
use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder};
use vf_gpui::text::{TextMeasurer, TypeStep, type_metrics, truncate_middle};
use vf_gpui::theme::{Color, ThemeMode, ThemeTokenStore};
use vf_harness_proto::events::RunPhase;

use crate::state::{ClientState, ConnectionStatus};

/// Visual state for the 28 px Ring 0 top security bar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ring0BarView {
    pub workspace_label: String,
    pub session_title: String,
    pub branch_name: Option<String>,
    pub running_branch: Option<(String, u32)>,
    pub safe_mode: bool,
    pub health_popover_open: bool,
}

/// Renders the immutable 28 px Ring 0 safety bar at the topmost Z layer.
pub fn render_ring0_bar(
    state: &ClientState,
    health_popover_open: bool,
    viewport_w: f32,
    theme: &ThemeTokenStore,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    let bar_h = theme.geometry().ring0_bar_height;
    let bar_rect = Rect::new(0.0, 0.0, viewport_w, bar_h);
    let bg = theme.color(ThemeMode::Dark, "ring0-bar");
    let fg = theme.color(ThemeMode::Dark, "ring0-bar-foreground");
    let border = theme.color(ThemeMode::Dark, "ring0-bar-border");
    let tm = type_metrics(13.0, TypeStep::Ring0);
    let u = theme.geometry().space_unit;

    scene.fill_rect(bar_rect, bg, 0.0);
    scene.line(0.0, bar_h - 1.0, viewport_w, bar_h - 1.0, border, 1.0);

    let mut x = 2.0 * u;
    scene.fill_rect(Rect::new(x, 6.0, 16.0, 16.0), border, 3.0);
    scene.text(
        x + 4.0,
        6.0,
        "V",
        bg,
        tm.size,
        tm.line_height,
        true,
        FontWeight::Semibold,
        false,
        None,
    );
    x += 22.0;

    if let Some(session) = &state.session {
        let ws = workspace_basename(&session.workspace_root);
        let title = if session.title.is_empty() {
            "Untitled session"
        } else {
            session.title.as_str()
        };
        let label = format!("{ws} / {}", truncate_middle(title, 32));
        let lw = measurer.measure_width(&label, tm.size, false).min(280.0);
        scene.text(
            x,
            6.0,
            label,
            fg,
            tm.size,
            tm.line_height,
            false,
            FontWeight::Semibold,
            false,
            Some(lw),
        );
        scene.push_hit(HitRegion {
            id: "ring0:session".to_owned(),
            rect: Rect::new(x, 2.0, lw, 24.0),
            cursor: CursorKind::Pointer,
            action: "ring0:session_switcher".to_owned(),
            payload: String::new(),
        });
        x += lw + 3.0 * u;

        if let Some(branch) = state.active_branch() {
            let branch_label = format!("[b] {}", truncate_middle(&branch.name, 22));
            let bw = measurer.measure_width(&branch_label, tm.size, false) + 3.0 * u;
            let brect = Rect::new(x, 4.0, bw, 20.0);
            scene.fill_rect(brect, fg.with_alpha(0.12), theme.geometry().radius_sm());
            scene.text(
                brect.x + 1.5 * u,
                6.0,
                branch_label,
                fg,
                tm.size,
                tm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(bw),
            );
            scene.push_hit(HitRegion {
                id: "ring0:branch_chip".to_owned(),
                rect: brect,
                cursor: CursorKind::Pointer,
                action: "ring0:branch_menu".to_owned(),
                payload: branch.id.clone(),
            });
            x += bw + 2.0 * u;
        }
    } else {
        scene.text(
            x,
            6.0,
            "No session",
            fg.with_alpha(0.75),
            tm.size,
            tm.line_height,
            false,
            FontWeight::Medium,
            false,
            None,
        );
        x += 90.0;
    }

    match &state.connection {
        ConnectionStatus::Reconnecting { retry_in_s } => {
            let warn = theme.ring0_health_color("warning");
            scene.text(
                x,
                6.0,
                format!("Reconnecting ({retry_in_s} s)"),
                warn,
                tm.size,
                tm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(180.0),
            );
        }
        _ => {
            if let Some((bid, run)) = state
                .active_runs
                .iter()
                .find(|(_, r)| r.phase == RunPhase::Running)
            {
                let bname = state
                    .branches
                    .get(bid)
                    .map_or(bid.as_str(), |b| b.name.as_str());
                let run_lbl = format!("~ {bname} running {} s", run.elapsed_s);
                let rw = measurer.measure_width(&run_lbl, tm.size, false) + 3.0 * u;
                let rrect = Rect::new(x, 4.0, rw, 20.0);
                scene.fill_rect(rrect, fg.with_alpha(0.12), theme.geometry().radius_sm());
                scene.text(
                    rrect.x + 1.5 * u,
                    6.0,
                    run_lbl,
                    border,
                    tm.size,
                    tm.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    Some(rw),
                );
                scene.push_hit(HitRegion {
                    id: "ring0:run_chip".to_owned(),
                    rect: rrect,
                    cursor: CursorKind::Pointer,
                    action: "ring0:jump_running_branch".to_owned(),
                    payload: bid.clone(),
                });
            }
        }
    }

    let mut right_x = viewport_w - 2.0 * u;

    let rec_lbl = "Recovery";
    let rec_w = measurer.measure_width(rec_lbl, tm.size, false) + 3.0 * u;
    right_x -= rec_w;
    let rec_rect = Rect::new(right_x, 4.0, rec_w, 20.0);
    scene.text(
        rec_rect.x + 1.5 * u,
        6.0,
        rec_lbl,
        border,
        tm.size,
        tm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(rec_w),
    );
    scene.push_hit(HitRegion {
        id: "ring0:recovery_link".to_owned(),
        rect: rec_rect,
        cursor: CursorKind::Pointer,
        action: "ring0:open_recovery".to_owned(),
        payload: "/recovery".to_owned(),
    });
    right_x -= 2.0 * u;

    let safe_lbl = if state.safe_mode {
        "SAFE MODE [on]"
    } else {
        "Safe mode [off]"
    };
    let safe_w = measurer.measure_width(safe_lbl, tm.size, false) + 3.0 * u;
    right_x -= safe_w;
    let safe_rect = Rect::new(right_x, 4.0, safe_w, 20.0);
    let safe_fg = if state.safe_mode {
        theme.ring0_health_color("warning")
    } else {
        fg
    };
    scene.fill_rect(safe_rect, fg.with_alpha(0.12), theme.geometry().radius_sm());
    scene.text(
        safe_rect.x + 1.5 * u,
        6.0,
        safe_lbl,
        safe_fg,
        tm.size,
        tm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(safe_w),
    );
    scene.push_hit(HitRegion {
        id: "ring0:safe_mode".to_owned(),
        rect: safe_rect,
        cursor: CursorKind::Pointer,
        action: "ring0:toggle_safe_mode".to_owned(),
        payload: String::new(),
    });
    right_x -= 3.0 * u;

    if state.safe_mode {
        let off_lbl = "Plugin UI off";
        let off_w = measurer.measure_width(off_lbl, tm.size, false) + 2.0 * u;
        right_x -= off_w;
        scene.text(
            right_x,
            6.0,
            off_lbl,
            theme.ring0_health_color("warning"),
            tm.size,
            tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(off_w),
        );
    } else {
        let summary = state.boundary.summary();
        let lights = [
            (
                format!("(o){}", summary.healthy),
                theme.ring0_health_color("success"),
                summary.healthy == 0,
            ),
            (
                format!("(!){}", summary.degraded),
                theme.ring0_health_color("warning"),
                summary.degraded == 0,
            ),
            (
                format!("(x){}", summary.breaker_open),
                theme.ring0_health_color("error"),
                summary.breaker_open == 0,
            ),
        ];
        let total_health_w = 136.0;
        right_x -= total_health_w;
        let health_rect = Rect::new(right_x, 4.0, total_health_w, 20.0);
        scene.push_hit(HitRegion {
            id: "ring0:health_lights".to_owned(),
            rect: health_rect,
            cursor: CursorKind::Pointer,
            action: "ring0:toggle_health_popover".to_owned(),
            payload: String::new(),
        });
        let mut lx = health_rect.x;
        for (lbl, col, dim) in lights {
            let c: Color = if dim { col.with_alpha(0.45) } else { col };
            scene.text(
                lx,
                6.0,
                lbl,
                c,
                tm.size,
                tm.line_height,
                true,
                FontWeight::Medium,
                false,
                Some(44.0),
            );
            lx += 44.0;
        }
        if health_popover_open {
            render_health_popover(state, health_rect.x, bar_h + 4.0, viewport_w, theme, scene);
        }
    }
}

fn render_health_popover(
    state: &ClientState,
    anchor_x: f32,
    y: f32,
    viewport_w: f32,
    theme: &ThemeTokenStore,
    scene: &mut SceneBuilder,
) {
    let pop_w = 420.0_f32.min((viewport_w - 16.0).max(260.0));
    let px = anchor_x.min((viewport_w - pop_w - 8.0).max(8.0));
    let records = state.boundary.records();
    let row_h = 34.0;
    let pop_h = 44.0 + (records.len().max(1) as f32) * row_h + 8.0;
    let rect = Rect::new(px, y, pop_w, pop_h);
    let u = theme.geometry().space_unit;
    let sm = type_metrics(theme.geometry().text_base, TypeStep::Sm);

    scene.fill_rect(rect, theme.color(ThemeMode::Dark, "popover"), theme.geometry().radius_lg());
    scene.stroke_rect(
        rect,
        theme.color(ThemeMode::Dark, "border"),
        1.0,
        theme.geometry().radius_lg(),
        false,
    );

    scene.text(
        rect.x + 3.0 * u,
        rect.y + 10.0,
        format!("Plugins ({})", records.len()),
        theme.color(ThemeMode::Dark, "popover-foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Semibold,
        false,
        Some(200.0),
    );

    let open_rec_rect = Rect::new(rect.x + rect.w - 112.0, rect.y + 6.0, 100.0, 24.0);
    scene.text(
        open_rec_rect.x + 4.0,
        open_rec_rect.y + 3.0,
        "Open recovery",
        theme.color(ThemeMode::Dark, "primary"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(96.0),
    );
    scene.push_hit(HitRegion {
        id: "health_pop:open_recovery".to_owned(),
        rect: open_rec_rect,
        cursor: CursorKind::Pointer,
        action: "ring0:open_recovery".to_owned(),
        payload: "/recovery".to_owned(),
    });

    if records.is_empty() {
        scene.text(
            rect.x + 3.0 * u,
            rect.y + 42.0,
            "No plugins registered.",
            theme.color(ThemeMode::Dark, "muted-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(pop_w - 6.0 * u),
        );
        return;
    }

    for (idx, rec) in records.iter().enumerate() {
        let ry = rect.y + 40.0 + (idx as f32) * row_h;
        let (glyph, col, label) = match rec.state {
            PluginHealthState::Healthy => ("(o)", theme.color(ThemeMode::Dark, "status-success"), "healthy"),
            PluginHealthState::Degraded => ("(!)", theme.color(ThemeMode::Dark, "status-warning"), "degraded"),
            PluginHealthState::BreakerOpen => ("(x)", theme.color(ThemeMode::Dark, "status-error"), "breaker open"),
        };
        let summary_line = format!(
            "{glyph} {}  {}  {label}",
            truncate_middle(&rec.plugin_id, 18),
            rec.short_hash()
        );
        scene.text(
            rect.x + 3.0 * u,
            ry + 4.0,
            summary_line,
            col,
            sm.size,
            sm.line_height,
            true,
            FontWeight::Medium,
            false,
            Some(290.0),
        );
        if rec.state == PluginHealthState::BreakerOpen {
            let retry_rect = Rect::new(rect.x + rect.w - 110.0, ry + 2.0, 48.0, 22.0);
            scene.text(
                retry_rect.x + 4.0,
                retry_rect.y + 2.0,
                "Retry",
                theme.color(ThemeMode::Dark, "primary"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(44.0),
            );
            scene.push_hit(HitRegion {
                id: format!("health_pop:retry:{}", rec.plugin_id),
                rect: retry_rect,
                cursor: CursorKind::Pointer,
                action: "ring0:retry_plugin".to_owned(),
                payload: serde_json::json!({
                    "plugin_id": rec.plugin_id,
                    "content_hash": rec.content_hash,
                })
                .to_string(),
            });
        }
    }
}

fn workspace_basename(path: &str) -> &str {
    path.rsplit('/')
        .find(|seg| !seg.is_empty())
        .unwrap_or("workspace")
}
