use vf_gpui::boundary::{PluginHealthRecord, PluginHealthState, ReloadReport, ReloadStageStatus};
use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder};
use vf_gpui::text::{TextMeasurer, TypeStep, truncate_middle, type_metrics};
use vf_gpui::theme::{Color, ThemeDiagnostic, ThemeMode, ThemeTokenStore};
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

/// Renders the immutable 28 px Ring 0 safety bar and returns the capsule right edge X for popover anchoring.
#[allow(clippy::too_many_arguments)]
pub fn render_ring0_bar(
    state: &ClientState,
    capsule_hovered: bool,
    pulse_alpha: f32,
    viewport_w: f32,
    theme: &ThemeTokenStore,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) -> f32 {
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
            fg.with_alpha(0.70),
            tm.size,
            tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(off_w),
        );
        return right_x + off_w;
    }

    let spec = compute_capsule_spec(state, viewport_w, theme, measurer);
    let cap_w = spec.width.clamp(40.0, 136.0);
    let cap_right = right_x;
    right_x -= cap_w;
    let cap_rect = Rect::new(right_x, 4.0, cap_w, 20.0);

    if let Some(base_fill) = spec.fill {
        let boosted = if pulse_alpha > 0.0 {
            let base_a = f32::from(base_fill.a) / 255.0;
            base_fill.with_alpha((base_a + 0.22 * pulse_alpha).min(0.45))
        } else {
            base_fill
        };
        scene.fill_rect(cap_rect, boosted, 10.0);
    } else if pulse_alpha > 0.0 {
        scene.fill_rect(cap_rect, spec.color.with_alpha(0.22 * pulse_alpha), 10.0);
    }
    if capsule_hovered {
        scene.fill_rect(cap_rect, fg.with_alpha(0.12), 10.0);
    }
    if let Some(outline) = spec.outline {
        scene.stroke_rect(cap_rect, outline, 1.0, 10.0, false);
    }

    let main_w = measurer.measure_width(&spec.main_label, tm.size, false);
    scene.text(
        cap_rect.x + 2.0 * u,
        6.0,
        spec.main_label,
        spec.color,
        tm.size,
        tm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some((cap_w - 4.0 * u).max(16.0)),
    );
    if !spec.suffix.is_empty() {
        scene.text(
            cap_rect.x + 2.0 * u + main_w,
            6.0,
            spec.suffix,
            fg.with_alpha(0.70),
            tm.size,
            tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(36.0),
        );
    }

    scene.push_hit(HitRegion {
        id: "ring0:health_capsule".to_owned(),
        rect: Rect::new(cap_rect.x, 0.0, cap_rect.w, bar_h),
        cursor: CursorKind::Pointer,
        action: "ring0:toggle_health_popover".to_owned(),
        payload: String::new(),
    });

    cap_right
}

struct CapsuleRenderSpec {
    main_label: String,
    suffix: String,
    color: Color,
    fill: Option<Color>,
    outline: Option<Color>,
    width: f32,
}

fn theme_diagnostics<'a>(
    rec: &'a PluginHealthRecord,
    theme: &'a ThemeTokenStore,
) -> impl Iterator<Item = &'a ThemeDiagnostic> {
    theme
        .diagnostics
        .iter()
        .filter(move |diag| diag.plugin_id == rec.plugin_id)
}

fn visible_health(rec: &PluginHealthRecord, theme: &ThemeTokenStore) -> PluginHealthState {
    if rec.state == PluginHealthState::Healthy && theme_diagnostics(rec, theme).next().is_some() {
        PluginHealthState::Degraded
    } else {
        rec.state
    }
}

fn compute_capsule_spec(
    state: &ClientState,
    viewport_w: f32,
    theme: &ThemeTokenStore,
    measurer: &dyn TextMeasurer,
) -> CapsuleRenderSpec {
    let mut summary = state.boundary.summary();
    let theme_degraded = state
        .boundary
        .records()
        .into_iter()
        .filter(|rec| {
            !rec.disabled
                && rec.state == PluginHealthState::Healthy
                && visible_health(rec, theme) == PluginHealthState::Degraded
        })
        .count();
    summary.healthy = summary.healthy.saturating_sub(theme_degraded);
    summary.degraded += theme_degraded;
    let tm = type_metrics(13.0, TypeStep::Ring0);
    let u = theme.geometry().space_unit;
    let fg = theme.color(ThemeMode::Dark, "ring0-bar-foreground");
    let border = theme.color(ThemeMode::Dark, "ring0-bar-border");

    let non_healthy_total =
        summary.breaker_open + summary.needs_trust + summary.rolled_back + summary.degraded;

    let (icon, full_word, short_word, count, color, fill, outline) = if summary.breaker_open > 0 {
        let col = theme.ring0_health_color("error");
        (
            "(x)",
            "isolated",
            "iso",
            summary.breaker_open,
            col,
            Some(col.with_alpha(0.12)),
            None,
        )
    } else if summary.needs_trust > 0 {
        (
            "(?)",
            "need trust",
            "trust",
            summary.needs_trust,
            fg,
            Some(fg.with_alpha(0.12)),
            Some(border),
        )
    } else if summary.rolled_back > 0 {
        let col = theme.ring0_health_color("warning");
        (
            "(!)",
            "rolled back",
            "rb",
            summary.rolled_back,
            col,
            Some(col.with_alpha(0.12)),
            None,
        )
    } else if summary.degraded > 0 {
        let col = theme.ring0_health_color("warning");
        (
            "(!)",
            "degraded",
            "deg",
            summary.degraded,
            col,
            Some(col.with_alpha(0.12)),
            None,
        )
    } else {
        let col = theme.ring0_health_color("success");
        let word = if summary.healthy == 1 {
            "plugin"
        } else {
            "plugins"
        };
        ("(o)", word, "", summary.healthy, col, None, None)
    };

    let other_non_healthy = if non_healthy_total > 0 {
        non_healthy_total.saturating_sub(count)
    } else {
        0
    };
    let suffix = if other_non_healthy > 0 {
        format!("  +{other_non_healthy}")
    } else {
        String::new()
    };

    let measure = |main: &str| -> f32 {
        measurer.measure_width(main, tm.size, false)
            + measurer.measure_width(&suffix, tm.size, false)
            + 4.0 * u
    };

    let compact = format!("{icon} {count}");
    let full = format!("{icon} {count} {full_word}");
    let short = if short_word.is_empty() {
        compact.clone()
    } else {
        format!("{icon} {count} {short_word}")
    };

    let main_label = if viewport_w < 1180.0 {
        compact
    } else if measure(&full) <= 136.0 {
        full
    } else if measure(&short) <= 136.0 {
        short
    } else {
        compact
    };

    let width = measure(&main_label).clamp(40.0, 136.0);
    CapsuleRenderSpec {
        main_label,
        suffix,
        color,
        fill,
        outline,
        width,
    }
}

/// Renders the Ring 0 Plugin Health Popover (Section 8.2), below security dialogs in Z-order.
#[allow(clippy::too_many_arguments)]
pub fn render_health_popover(
    state: &ClientState,
    capsule_right_x: f32,
    scroll_y: &mut f32,
    max_scroll_y: &mut f32,
    viewport_w: f32,
    viewport_h: f32,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    let bar_h = theme.geometry().ring0_bar_height;
    let u = theme.geometry().space_unit;
    let sm = type_metrics(theme.geometry().text_base, TypeStep::Sm);
    let xs = type_metrics(theme.geometry().text_base, TypeStep::Xs);
    let geom = theme.geometry();

    let pop_w = 420.0_f32.min((viewport_w - 16.0).max(260.0));
    let px = (capsule_right_x - pop_w).clamp(8.0, (viewport_w - pop_w - 8.0).max(8.0));
    let py = bar_h + 4.0;
    let max_h = (viewport_h * 0.60).max(160.0);

    let records = state.boundary.records();
    let isolated: Vec<&PluginHealthRecord> = records
        .iter()
        .copied()
        .filter(|r| !r.disabled && r.state == PluginHealthState::BreakerOpen)
        .collect();
    let rolled_back: Vec<&PluginHealthRecord> = records
        .iter()
        .copied()
        .filter(|r| !r.disabled && r.state == PluginHealthState::RolledBack)
        .collect();
    let degraded: Vec<&PluginHealthRecord> = records
        .iter()
        .copied()
        .filter(|r| !r.disabled && visible_health(r, theme) == PluginHealthState::Degraded)
        .collect();
    let needs_trust: Vec<&PluginHealthRecord> = records
        .iter()
        .copied()
        .filter(|r| !r.disabled && r.state == PluginHealthState::NeedsTrust)
        .collect();
    let healthy: Vec<&PluginHealthRecord> = records
        .iter()
        .copied()
        .filter(|r| !r.disabled && visible_health(r, theme) == PluginHealthState::Healthy)
        .collect();

    let disabled: Vec<_> = records.iter().copied().filter(|rec| rec.disabled).collect();
    let groups: [(&str, &[&PluginHealthRecord]); 5] = [
        ("ISOLATED", &isolated),
        ("ROLLED BACK", &rolled_back),
        ("DEGRADED", &degraded),
        ("NEEDS TRUST", &needs_trust),
        ("DISABLED", &disabled),
    ];
    let header_h = 36.0;
    let content_h = measure_popover_content_h(state, &groups, &healthy, theme, u);
    let pop_h = (header_h + content_h + 2.0 * u).min(max_h);
    let rect = Rect::new(px, py, pop_w, pop_h);

    scene.fill_rect(rect, theme.color(mode, "popover"), geom.radius_lg());
    scene.stroke_rect(
        rect,
        theme.color(mode, "border"),
        1.0,
        geom.radius_lg(),
        false,
    );
    scene.push_hit(HitRegion {
        id: "health_pop:bg".to_owned(),
        rect,
        cursor: CursorKind::Default,
        action: "health_pop:noop".to_owned(),
        payload: String::new(),
    });

    // Header: "Plugins" + state counts + Open recovery
    let mut hx = rect.x + 3.0 * u;
    scene.text(
        hx,
        rect.y + 9.0,
        "Plugins",
        theme.color(mode, "popover-foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Semibold,
        false,
        Some(64.0),
    );
    hx += measurer.measure_width("Plugins", sm.size, false) + 2.0 * u;

    for (cnt, lbl, tok) in [
        (isolated.len(), "isolated", "status-error"),
        (rolled_back.len(), "rolled back", "status-warning"),
        (degraded.len(), "degraded", "status-warning"),
        (needs_trust.len(), "need trust", "popover-foreground"),
        (healthy.len(), "healthy", "status-success"),
    ] {
        if cnt == 0 {
            continue;
        }
        let chip = format!("{cnt} {lbl}");
        let cw = measurer.measure_width(&chip, xs.size, false);
        if hx + cw > rect.x + rect.w - 110.0 {
            break;
        }
        scene.text(
            hx,
            rect.y + 10.0,
            chip,
            theme.color(mode, tok),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(cw + 4.0),
        );
        hx += cw + 2.0 * u;
    }

    let open_rec_rect = Rect::new(rect.x + rect.w - 108.0, rect.y + 6.0, 96.0, 24.0);
    scene.text(
        open_rec_rect.x + 4.0,
        open_rec_rect.y + 3.0,
        "Open recovery",
        theme.color(mode, "primary"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(92.0),
    );
    scene.push_hit(HitRegion {
        id: "health_pop:open_recovery".to_owned(),
        rect: open_rec_rect,
        cursor: CursorKind::Pointer,
        action: "ring0:open_recovery".to_owned(),
        payload: "/recovery".to_owned(),
    });
    scene.line(
        rect.x,
        rect.y + header_h - 1.0,
        rect.x + rect.w,
        rect.y + header_h - 1.0,
        theme.color(mode, "border"),
        1.0,
    );

    let body_rect = Rect::new(
        rect.x,
        rect.y + header_h,
        rect.w,
        (rect.h - header_h).max(20.0),
    );
    *max_scroll_y = (content_h - body_rect.h).max(0.0);
    *scroll_y = scroll_y.clamp(0.0, *max_scroll_y);

    scene.push_clip(body_rect);
    let mut cy = body_rect.y - *scroll_y;

    if records.is_empty() {
        scene.text(
            rect.x + 3.0 * u,
            cy + 8.0,
            "No plugins registered.",
            theme.color(mode, "muted-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(pop_w - 6.0 * u),
        );
        scene.pop_clip();
        return;
    }

    for (label, list) in groups {
        if list.is_empty() {
            continue;
        }
        scene.text(
            rect.x + 3.0 * u,
            cy + 2.0 * u,
            label,
            theme.color(mode, "muted-foreground"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Semibold,
            false,
            Some(pop_w - 6.0 * u),
        );
        cy += 2.0 * u + xs.line_height + u;
        for rec in list {
            cy = render_popover_row(state, rec, rect.x, cy, rect.w, theme, mode, measurer, scene);
            scene.line(
                rect.x,
                cy,
                rect.x + rect.w,
                cy,
                theme.color(mode, "border"),
                1.0,
            );
        }
    }

    if !healthy.is_empty() {
        let fold_lbl = if state.popover_healthy_expanded {
            format!("v {} healthy", healthy.len())
        } else {
            format!("> {} healthy", healthy.len())
        };
        let fold_rect = Rect::new(rect.x, cy, rect.w, 28.0);
        scene.text(
            rect.x + 3.0 * u,
            cy + 5.0,
            fold_lbl,
            theme.color(mode, "muted-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(pop_w - 6.0 * u),
        );
        scene.push_hit(HitRegion {
            id: "health_pop:toggle_healthy".to_owned(),
            rect: fold_rect,
            cursor: CursorKind::Pointer,
            action: "health_pop:toggle_healthy".to_owned(),
            payload: String::new(),
        });
        cy += 28.0;
        if state.popover_healthy_expanded {
            for rec in &healthy {
                cy = render_popover_row(
                    state, rec, rect.x, cy, rect.w, theme, mode, measurer, scene,
                );
            }
        }
    }

    scene.pop_clip();
}

fn measure_popover_content_h(
    state: &ClientState,
    groups: &[(&str, &[&PluginHealthRecord])],
    healthy: &[&PluginHealthRecord],
    theme: &ThemeTokenStore,
    u: f32,
) -> f32 {
    if groups.iter().all(|(_, list)| list.is_empty()) && healthy.is_empty() {
        return 40.0;
    }
    let mut h = 0.0_f32;
    for &(_, list) in groups {
        if list.is_empty() {
            continue;
        }
        h += 2.0 * u + 16.0 + u;
        for rec in list {
            h += popover_row_height(state, rec, theme);
        }
    }
    if !healthy.is_empty() {
        h += 28.0;
        if state.popover_healthy_expanded {
            for rec in healthy {
                h += popover_row_height(state, rec, theme);
            }
        }
    }
    h
}

fn has_manifest_diagnostic(rec: &PluginHealthRecord) -> bool {
    rec.last_diagnostic
        .as_ref()
        .is_some_and(|diag| diag.code == "invalid_manifest")
}

fn overflow_height(rec: &PluginHealthRecord) -> f32 {
    if has_manifest_diagnostic(rec) {
        54.0
    } else {
        76.0
    }
}

const THEME_DIAGNOSTIC_ROW_H: f32 = 22.0;

fn popover_row_height(
    state: &ClientState,
    rec: &PluginHealthRecord,
    theme: &ThemeTokenStore,
) -> f32 {
    let mut h = 28.0;
    h += THEME_DIAGNOSTIC_ROW_H * theme_diagnostics(rec, theme).count() as f32;
    if rec.reload_report.is_some() || rec.last_diagnostic.is_some() {
        h += 20.0;
    }
    h += 32.0;
    if state.popover_expanded_details.contains(&rec.plugin_id) {
        if rec.reload_report.is_some() {
            h += 64.0;
        } else if rec.last_diagnostic.is_some() {
            h += 44.0;
        }
    }
    if state.popover_overflow_plugin.as_deref() == Some(rec.plugin_id.as_str()) {
        h += overflow_height(rec);
    }
    h
}

#[allow(clippy::too_many_arguments)]
fn render_popover_row(
    state: &ClientState,
    rec: &PluginHealthRecord,
    x: f32,
    y: f32,
    w: f32,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) -> f32 {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);
    let pad_x = 3.0 * u;

    let (glyph, col, state_word) = if rec.disabled {
        (
            "(-)",
            theme.color(mode, "muted-foreground"),
            "disabled".to_owned(),
        )
    } else {
        match visible_health(rec, theme) {
            PluginHealthState::BreakerOpen => (
                "(x)",
                theme.color(mode, "status-error"),
                format!("isolated after {} failures", rec.strikes.max(3)),
            ),
            PluginHealthState::NeedsTrust => (
                "(?)",
                theme.color(mode, "popover-foreground"),
                "read-only preview".to_owned(),
            ),
            PluginHealthState::RolledBack => (
                "(!)",
                theme.color(mode, "status-warning"),
                "running last known good".to_owned(),
            ),
            PluginHealthState::Degraded => (
                "(!)",
                theme.color(mode, "status-warning"),
                "degraded".to_owned(),
            ),
            PluginHealthState::Healthy => (
                "(o)",
                theme.color(mode, "status-success"),
                "healthy".to_owned(),
            ),
        }
    };

    scene.text(
        x + pad_x,
        y + 5.0,
        glyph,
        col,
        sm.size,
        sm.line_height,
        true,
        FontWeight::Medium,
        false,
        Some(22.0),
    );
    let id_text = truncate_middle(&rec.plugin_id, 18);
    scene.text(
        x + pad_x + 24.0,
        y + 5.0,
        id_text.clone(),
        theme.color(mode, "popover-foreground"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(132.0),
    );
    let hash_x = x + pad_x + 160.0;
    scene.text(
        hash_x,
        y + 6.0,
        rec.short_hash(),
        theme.color(mode, "muted-foreground"),
        xs.size,
        xs.line_height,
        true,
        FontWeight::Regular,
        false,
        Some(64.0),
    );
    scene.text(
        hash_x + 68.0,
        y + 5.0,
        state_word,
        col,
        sm.size,
        sm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some((w - pad_x - 234.0).max(60.0)),
    );

    let mut cy = y + 28.0;

    if let Some(report) = &rec.reload_report {
        let msg = format!(
            "Reload of {} failed at stage {} of 4 ({})",
            short7(&report.target_hash),
            report.failed_stage_index,
            report.failed_stage_name
        );
        scene.text(
            x + pad_x + 24.0,
            cy + 1.0,
            msg,
            theme.color(mode, "muted-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some((w - 2.0 * pad_x - 24.0).max(60.0)),
        );
        cy += 20.0;
    } else if let Some(diag) = &rec.last_diagnostic {
        let ptr = diag.pointer.as_deref().unwrap_or("");
        let span = rec.strike_span_s.map_or_else(String::new, |s| {
            format!("   {} times in {s} s", rec.strikes)
        });
        let line = if ptr.is_empty() {
            format!("{}  {}{span}", diag.stage, diag.code)
        } else {
            format!("{}  {} at {ptr}{span}", diag.stage, diag.code)
        };
        scene.text(
            x + pad_x + 24.0,
            cy + 1.0,
            line,
            theme.color(mode, "muted-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some((w - 2.0 * pad_x - 24.0).max(60.0)),
        );
        cy += 20.0;
    }

    for diag in theme_diagnostics(rec, theme) {
        let label = match diag.code.as_str() {
            "unknown_token" => "Unknown theme token",
            "token_locked" => "Theme token is locked",
            "invalid_color" => "Invalid theme color",
            "invalid_value" => "Invalid theme value",
            "contrast_clamped" => "Theme contrast adjusted",
            "geometry_clamped" => "Theme geometry adjusted",
            _ => "Theme override rejected",
        };
        scene.text(
            x + pad_x + 24.0,
            cy + 1.0,
            format!("{label} · {}", diag.token),
            theme.color(mode, "muted-foreground"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some((w - 2.0 * pad_x - 24.0).max(60.0)),
        );
        cy += THEME_DIAGNOSTIC_ROW_H;
    }

    {
        let mut bx = x + w - pad_x;
        let payload_id = serde_json::json!({
            "plugin_id": rec.plugin_id,
            "content_hash": rec.content_hash,
        })
        .to_string();

        if rec.state == PluginHealthState::NeedsTrust && !rec.disabled {
            let btn_w = 96.0;
            bx -= btn_w;
            let brect = Rect::new(bx, cy + 4.0, btn_w, 24.0);
            scene.fill_rect(brect, theme.color(mode, "primary"), geom.radius_sm());
            scene.text(
                brect.x + 10.0,
                brect.y + 4.0,
                "Review trust",
                theme.color(mode, "primary-foreground"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(btn_w - 8.0),
            );
            scene.push_hit(HitRegion {
                id: format!("health_pop:review_trust:{}", rec.plugin_id),
                rect: brect,
                cursor: CursorKind::Pointer,
                action: "ring0:review_trust".to_owned(),
                payload: rec.plugin_id.clone(),
            });
            cy += 32.0;
        } else {
            let more_w = 28.0;
            bx -= more_w;
            let more_rect = Rect::new(bx, cy + 4.0, more_w, 24.0);
            scene.stroke_rect(
                more_rect,
                theme.color(mode, "border"),
                1.0,
                geom.radius_sm(),
                false,
            );
            scene.text(
                more_rect.x + 6.0,
                more_rect.y + 3.0,
                "...",
                theme.color(mode, "popover-foreground"),
                xs.size,
                xs.line_height,
                true,
                FontWeight::Medium,
                false,
                None,
            );
            scene.push_hit(HitRegion {
                id: format!("health_pop:more:{}", rec.plugin_id),
                rect: more_rect,
                cursor: CursorKind::Pointer,
                action: "health_pop:toggle_overflow".to_owned(),
                payload: rec.plugin_id.clone(),
            });
            bx -= 2.0 * u;

            let reload_w = 58.0;
            bx -= reload_w;
            let reload_rect = Rect::new(bx, cy + 4.0, reload_w, 24.0);
            scene.fill_rect(
                reload_rect,
                theme.color(mode, "secondary"),
                geom.radius_sm(),
            );
            scene.text(
                reload_rect.x + 10.0,
                reload_rect.y + 4.0,
                "Reload",
                theme.color(mode, "secondary-foreground"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                None,
            );
            scene.push_hit(HitRegion {
                id: format!("health_pop:reload:{}", rec.plugin_id),
                rect: reload_rect,
                cursor: CursorKind::Pointer,
                action: "ring0:reload_plugin".to_owned(),
                payload: payload_id.clone(),
            });
            bx -= 2.0 * u;

            if rec.state == PluginHealthState::BreakerOpen {
                let reset_w = 54.0;
                bx -= reset_w;
                let reset_rect = Rect::new(bx, cy + 4.0, reset_w, 24.0);
                scene.stroke_rect(
                    reset_rect,
                    theme.color(mode, "border"),
                    1.0,
                    geom.radius_sm(),
                    false,
                );
                scene.text(
                    reset_rect.x + 10.0,
                    reset_rect.y + 4.0,
                    "Reset",
                    theme.color(mode, "popover-foreground"),
                    xs.size,
                    xs.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    None,
                );
                scene.push_hit(HitRegion {
                    id: format!("health_pop:reset:{}", rec.plugin_id),
                    rect: reset_rect,
                    cursor: CursorKind::Pointer,
                    action: "ring0:retry_plugin".to_owned(),
                    payload: payload_id,
                });
            } else if rec.reload_report.is_some() || rec.last_diagnostic.is_some() {
                let det_w = 60.0;
                bx -= det_w;
                let det_rect = Rect::new(bx, cy + 4.0, det_w, 24.0);
                scene.stroke_rect(
                    det_rect,
                    theme.color(mode, "border"),
                    1.0,
                    geom.radius_sm(),
                    false,
                );
                scene.text(
                    det_rect.x + 10.0,
                    det_rect.y + 4.0,
                    "Details",
                    theme.color(mode, "popover-foreground"),
                    xs.size,
                    xs.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    None,
                );
                scene.push_hit(HitRegion {
                    id: format!("health_pop:details:{}", rec.plugin_id),
                    rect: det_rect,
                    cursor: CursorKind::Pointer,
                    action: "health_pop:toggle_details".to_owned(),
                    payload: rec.plugin_id.clone(),
                });
            }
            cy += 32.0;
        }
    }

    if state.popover_expanded_details.contains(&rec.plugin_id) {
        if let Some(report) = &rec.reload_report {
            cy = render_reload_stages_block(
                report,
                x + pad_x + 24.0,
                cy,
                w - 2.0 * pad_x - 24.0,
                theme,
                mode,
                measurer,
                scene,
            );
        } else if let Some(diag) = &rec.last_diagnostic {
            let box_rect = Rect::new(x + pad_x + 24.0, cy, w - 2.0 * pad_x - 24.0, 38.0);
            scene.fill_rect(
                box_rect,
                theme.color(mode, "code-background"),
                geom.radius_sm(),
            );
            scene.text(
                box_rect.x + 8.0,
                box_rect.y + 4.0,
                truncate_middle(&format!("{}: {}", diag.code, diag.message), 52),
                theme.color(mode, "code-foreground"),
                xs.size,
                xs.line_height,
                true,
                FontWeight::Regular,
                false,
                Some(box_rect.w - 16.0),
            );
            if let Some(ptr) = &diag.pointer {
                scene.text(
                    box_rect.x + 8.0,
                    box_rect.y + 20.0,
                    ptr,
                    theme.color(mode, "muted-foreground"),
                    xs.size,
                    xs.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    Some(box_rect.w - 16.0),
                );
            }
            cy += 44.0;
        }
    }

    if state.popover_overflow_plugin.as_deref() == Some(rec.plugin_id.as_str()) {
        let menu_w = 196.0;
        let height = overflow_height(rec);
        let menu_rect = Rect::new(x + w - pad_x - menu_w, cy, menu_w, height - 4.0);
        scene.fill_rect(menu_rect, theme.color(mode, "popover"), geom.radius_sm());
        scene.stroke_rect(
            menu_rect,
            theme.color(mode, "border"),
            1.0,
            geom.radius_sm(),
            false,
        );
        let toggle = if rec.disabled {
            ("Enable for this session", "ring0:enable_plugin")
        } else {
            ("Disable for this session", "ring0:disable_plugin")
        };
        let items = [
            (!has_manifest_diagnostic(rec)).then_some(toggle),
            Some(("Copy diagnostics", "ring0:copy_plugin_diagnostics")),
            Some(("Copy plugin path", "ring0:copy_plugin_path")),
        ];
        for (idx, (lbl, act)) in items.into_iter().flatten().enumerate() {
            let row = Rect::new(
                menu_rect.x + 4.0,
                menu_rect.y + 4.0 + (idx as f32) * 22.0,
                menu_w - 8.0,
                22.0,
            );
            scene.text(
                row.x + 6.0,
                row.y + 3.0,
                lbl,
                theme.color(mode, "popover-foreground"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(row.w - 12.0),
            );
            scene.push_hit(HitRegion {
                id: format!("health_pop:ov:{}:{idx}", rec.plugin_id),
                rect: row,
                cursor: CursorKind::Pointer,
                action: act.to_owned(),
                payload: rec.plugin_id.clone(),
            });
        }
        cy += height;
    }

    cy
}

/// Renders the non-blocking `plugin_reload` failure or success strip at the top of `stage.main` (Section 8.4).
#[allow(clippy::too_many_arguments)]
pub fn render_reload_strip(
    state: &ClientState,
    bounds: Rect,
    now_ms: u64,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) -> f32 {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);

    let active_failures: Vec<(&PluginHealthRecord, &ReloadReport)> = state
        .boundary
        .records()
        .into_iter()
        .filter_map(|rec| {
            let report = rec.reload_report.as_ref()?;
            if rec.disabled
                || state
                    .reload_dismissed_hashes
                    .contains(&(rec.plugin_id.clone(), report.target_hash.clone()))
            {
                return None;
            }
            Some((rec, report))
        })
        .collect();

    if active_failures.is_empty() {
        if let Some((pid, new_hash, _)) = &state.reload_success {
            let strip = Rect::new(bounds.x, bounds.y, bounds.w, 32.0);
            scene.fill_rect(strip, theme.color(mode, "muted"), 0.0);
            scene.fill_rect(
                Rect::new(strip.x, strip.y, 2.0, strip.h),
                theme.color(mode, "status-success"),
                0.0,
            );
            scene.line(
                strip.x,
                strip.y + strip.h - 1.0,
                strip.x + strip.w,
                strip.y + strip.h - 1.0,
                theme.color(mode, "border"),
                1.0,
            );
            scene.text(
                strip.x + 3.0 * u,
                strip.y + 7.0,
                format!("(v) {pid} reloaded. Now running {}.", short7(new_hash)),
                theme.color(mode, "status-success"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some((strip.w - 6.0 * u).max(80.0)),
            );
            return 32.0;
        }
        return 0.0;
    }

    let strip = Rect::new(bounds.x, bounds.y, bounds.w, 32.0);
    scene.fill_rect(strip, theme.color(mode, "muted"), 0.0);
    scene.fill_rect(
        Rect::new(strip.x, strip.y, 2.0, strip.h),
        theme.color(mode, "status-warning"),
        0.0,
    );

    let is_reloading = active_failures
        .iter()
        .any(|(rec, _)| state.reload_reloading.contains(&rec.plugin_id));

    // Right-side fixed buttons (never truncate).
    let mut rx = strip.x + strip.w - 3.0 * u;
    let close_w = 24.0;
    rx -= close_w;
    let close_rect = Rect::new(rx, strip.y + 4.0, close_w, 24.0);
    scene.text(
        close_rect.x + 7.0,
        close_rect.y + 4.0,
        "x",
        theme.color(mode, "muted-foreground"),
        xs.size,
        xs.line_height,
        true,
        FontWeight::Semibold,
        false,
        None,
    );
    if !is_reloading {
        scene.push_hit(HitRegion {
            id: "reload_strip:dismiss".to_owned(),
            rect: close_rect,
            cursor: CursorKind::Pointer,
            action: "reload:dismiss".to_owned(),
            payload: String::new(),
        });
    }
    rx -= u;

    let reload_w = if is_reloading { 86.0 } else { 58.0 };
    rx -= reload_w;
    let reload_rect = Rect::new(rx, strip.y + 4.0, reload_w, 24.0);
    scene.fill_rect(
        reload_rect,
        theme.color(mode, "secondary"),
        geom.radius_sm(),
    );
    if is_reloading {
        let phase = ((now_ms / 16) % 360) as f32;
        scene.spinner(
            reload_rect.x + 12.0,
            reload_rect.y + 12.0,
            5.0,
            theme.color(mode, "secondary-foreground"),
            phase,
        );
        scene.text(
            reload_rect.x + 22.0,
            reload_rect.y + 4.0,
            "Reloading",
            theme.color(mode, "muted-foreground"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            None,
        );
    } else {
        scene.text(
            reload_rect.x + 10.0,
            reload_rect.y + 4.0,
            "Reload",
            theme.color(mode, "secondary-foreground"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            None,
        );
        scene.push_hit(HitRegion {
            id: "reload_strip:reload".to_owned(),
            rect: reload_rect,
            cursor: CursorKind::Pointer,
            action: "reload:rerun".to_owned(),
            payload: String::new(),
        });
    }
    rx -= u;

    let det_w = 58.0;
    rx -= det_w;
    let det_rect = Rect::new(rx, strip.y + 4.0, det_w, 24.0);
    scene.stroke_rect(
        det_rect,
        theme.color(mode, "border"),
        1.0,
        geom.radius_sm(),
        false,
    );
    scene.text(
        det_rect.x + 10.0,
        det_rect.y + 4.0,
        "Details",
        theme.color(mode, "foreground"),
        xs.size,
        xs.line_height,
        false,
        FontWeight::Medium,
        false,
        None,
    );
    scene.push_hit(HitRegion {
        id: "reload_strip:details".to_owned(),
        rect: det_rect,
        cursor: CursorKind::Pointer,
        action: "reload:toggle_details".to_owned(),
        payload: String::new(),
    });

    let avail_text_w = (rx - strip.x - 4.0 * u).max(60.0);
    let mut tx = strip.x + 3.0 * u;
    if let Some((rec, report)) = active_failures
        .first()
        .filter(|_| active_failures.len() == 1)
    {
        let lead = format!("! {} reload failed", rec.plugin_id);
        let lead_w = measurer.measure_width(&lead, sm.size, false);
        scene.text(
            tx,
            strip.y + 7.0,
            lead,
            theme.color(mode, "status-warning"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(avail_text_w),
        );
        tx += lead_w;
        let rest_w = (rx - tx - u).max(0.0);
        if rest_w > 24.0 {
            let suffix = format!(
                " at stage {} of 4 ({}). Still running {}.",
                report.failed_stage_index,
                report.failed_stage_name,
                short7(&rec.content_hash)
            );
            let suffix_w = measurer.measure_width(&suffix, sm.size, false);
            scene.text(
                tx,
                strip.y + 7.0,
                suffix,
                theme.color(mode, "foreground"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(rest_w),
            );
            if report.agent_initiated && tx + suffix_w + 110.0 < rx {
                scene.text(
                    tx + suffix_w + 8.0,
                    strip.y + 8.0,
                    "started by the agent",
                    theme.color(mode, "muted-foreground"),
                    xs.size,
                    xs.line_height,
                    false,
                    FontWeight::Regular,
                    false,
                    Some(120.0),
                );
            }
        }
    } else {
        let lead = format!("! {} plugin reloads failed.", active_failures.len());
        let lead_w = measurer.measure_width(&lead, sm.size, false);
        scene.text(
            tx,
            strip.y + 7.0,
            lead,
            theme.color(mode, "status-warning"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(avail_text_w),
        );
        tx += lead_w;
        let rest_w = (rx - tx - u).max(0.0);
        if rest_w > 24.0 {
            scene.text(
                tx,
                strip.y + 7.0,
                " Still running the last good versions.",
                theme.color(mode, "foreground"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(rest_w),
            );
        }
    }

    let mut total_h = 32.0;
    if state.reload_details_open {
        let mut dy = strip.y + 32.0;
        for (_, report) in &active_failures {
            let block_h = 64.0;
            let block_rect = Rect::new(bounds.x, dy, bounds.w, block_h);
            scene.fill_rect(block_rect, theme.color(mode, "muted"), 0.0);
            scene.fill_rect(
                Rect::new(block_rect.x, block_rect.y, 2.0, block_rect.h),
                theme.color(mode, "status-warning"),
                0.0,
            );
            render_reload_stages_block(
                report,
                block_rect.x + 3.0 * u,
                dy + 4.0,
                (block_rect.w - 6.0 * u).max(100.0),
                theme,
                mode,
                measurer,
                scene,
            );
            dy += block_h;
            total_h += block_h;
        }
    }

    scene.line(
        bounds.x,
        bounds.y + total_h - 1.0,
        bounds.x + bounds.w,
        bounds.y + total_h - 1.0,
        theme.color(mode, "border"),
        1.0,
    );
    total_h
}

#[allow(clippy::too_many_arguments)]
fn render_reload_stages_block(
    report: &ReloadReport,
    x: f32,
    y: f32,
    w: f32,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) -> f32 {
    let geom = theme.geometry();
    let xs = type_metrics(geom.text_base, TypeStep::Xs);
    let default_names = ["Validate", "Handshake", "Self test", "Swap"];
    let mut sx = x;
    let mut failed_diag: Option<(String, Option<String>)> = None;

    for (idx, default_name) in default_names.iter().enumerate() {
        let step = report.steps.get(idx);
        let name = step.map_or(*default_name, |s| s.name.as_str());
        let status = step.map_or_else(
            || {
                let stage_num = (idx + 1) as u8;
                if stage_num < report.failed_stage_index {
                    ReloadStageStatus::Passed
                } else if stage_num == report.failed_stage_index {
                    ReloadStageStatus::Failed
                } else {
                    ReloadStageStatus::NotReached
                }
            },
            |s| s.status,
        );
        let (glyph, col) = match status {
            ReloadStageStatus::Passed => ("(v)", theme.color(mode, "status-success")),
            ReloadStageStatus::Failed => ("(x)", theme.color(mode, "status-error")),
            ReloadStageStatus::NotReached => ("(.)", theme.color(mode, "muted-foreground")),
        };
        if status == ReloadStageStatus::Failed
            && let Some(s) = step
        {
            let msg = s
                .message
                .clone()
                .or_else(|| s.code.clone())
                .unwrap_or_else(|| "stage failed".to_owned());
            failed_diag = Some((msg, s.pointer.clone()));
        }
        let lbl = format!("{glyph} {name}");
        let lw = measurer.measure_width(&lbl, xs.size, false) + 12.0;
        scene.text(
            sx,
            y + 2.0,
            lbl,
            col,
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(lw),
        );
        sx += lw;
    }

    if let Some((msg, ptr)) = failed_diag {
        let diag_rect = Rect::new(x, y + 22.0, w, 34.0);
        scene.fill_rect(
            diag_rect,
            theme.color(mode, "code-background"),
            geom.radius_sm(),
        );
        let txt = if let Some(p) = ptr {
            format!("{msg}  {p}")
        } else {
            msg
        };
        scene.text(
            diag_rect.x + 8.0,
            diag_rect.y + 8.0,
            truncate_middle(&txt, 72),
            theme.color(mode, "code-foreground"),
            xs.size,
            xs.line_height,
            true,
            FontWeight::Regular,
            false,
            Some((diag_rect.w - 16.0).max(40.0)),
        );
    }

    y + 64.0
}

fn short7(hash: &str) -> &str {
    let len = hash.len().min(7);
    hash.get(..len).unwrap_or(hash)
}

fn workspace_basename(path: &str) -> &str {
    path.rsplit('/')
        .find(|seg| !seg.is_empty())
        .unwrap_or("workspace")
}
