use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use vf_gpui::anchor::{DomAnchor, is_safe_surface_entrypoint};
use vf_gpui::boundary::SlotDiagnostic;
use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::{
    EdgeInsets, FlexDirection, FlexItemSpec, Rect, layout_flex_items, layout_split_panes,
};
use vf_gpui::scene::{FontWeight, HitHoverStyle, IconId, SceneBuilder};
use vf_gpui::text::{TextMeasurer, TypeStep, type_metrics};
use vf_gpui::theme::{Color, ThemeMode, ThemeTokenStore};
use vf_harness_proto::expr::{EvalBudget, EvalContext, EvalError, eval_expr, eval_template};
use vf_harness_proto::ext::Origin;
use vf_harness_proto::view::{
    Align, HostWidget, SplitDirection, Tone, ViewAction, ViewNode, ViewSpec, validate_view_spec,
};

use crate::ui::{ButtonKind, CONTROL_ICON_SIZE, button, mono_label};

/// Action emitted when a `ViewSpec` interactive control activates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViewButtonAction {
    pub instance_id: String,
    pub action: ViewAction,
    pub doc: Value,
    pub local: Value,
    #[serde(default)]
    pub item: Option<Value>,
}

/// Environment passed into the declarative `ViewSpec` renderer.
pub struct ViewRenderEnv<'a> {
    pub instance_id: &'a str,
    pub origin: Origin,
    pub doc: &'a Value,
    pub local: &'a Value,
    pub theme: &'a ThemeTokenStore,
    pub mode: ThemeMode,
    pub measurer: &'a dyn TextMeasurer,
    pub slot_height: f32,
    pub approval_open: bool,
    pub popover_inert: bool,
    pub action_sink: &'a mut Vec<ViewButtonAction>,
}

/// Evaluates `spec` against `env.doc` and `env.local` and measures its layout height.
pub fn measure_view_spec(
    spec: &ViewSpec,
    doc: &Value,
    local: &Value,
    origin: Origin,
    theme: &ThemeTokenStore,
    measurer: &dyn TextMeasurer,
    slot_size: (f32, f32),
) -> Result<f32, SlotDiagnostic> {
    let (width, slot_height) = slot_size;
    validate_view_spec(spec).map_err(|err| SlotDiagnostic {
        stage: "validate".to_owned(),
        code: "invalid_view_spec".to_owned(),
        message: err.to_string(),
        pointer: None,
    })?;
    let budget = budget_for_origin(origin);
    let merged_local = merge_local_defaults(&spec.local, local);
    let ctx = EvalContext {
        doc,
        local: &merged_local,
        item: None,
    };
    measure_node(
        &spec.root,
        &ctx,
        &budget,
        theme,
        measurer,
        width.max(40.0),
        slot_height.max(48.0),
    )
}

/// Renders a validated `ViewSpec` into `scene` inside `bounds` without panicking.
pub fn render_view_spec(
    spec: &ViewSpec,
    bounds: Rect,
    env: &mut ViewRenderEnv<'_>,
    scene: &mut SceneBuilder,
) -> Result<(), SlotDiagnostic> {
    validate_view_spec(spec).map_err(|err| SlotDiagnostic {
        stage: "validate".to_owned(),
        code: "invalid_view_spec".to_owned(),
        message: err.to_string(),
        pointer: None,
    })?;
    let budget = budget_for_origin(env.origin);
    let merged_local = merge_local_defaults(&spec.local, env.local);
    let ctx = EvalContext {
        doc: env.doc,
        local: &merged_local,
        item: None,
    };
    let cp = scene.checkpoint();
    let action_len = env.action_sink.len();
    if let Err(diag) = render_node(&spec.root, bounds, &ctx, &budget, env, scene) {
        scene.rollback(cp);
        env.action_sink.truncate(action_len);
        return Err(diag);
    }
    Ok(())
}

/// Ensures `$local` always starts with the `ViewSpec` defaults plus any user interactions.
pub fn merge_local_defaults(defaults: &BTreeMap<String, Value>, live: &Value) -> Value {
    let mut map = Map::new();
    for (k, v) in defaults {
        map.insert(k.clone(), v.clone());
    }
    if let Value::Object(existing) = live {
        for (k, v) in existing {
            map.insert(k.clone(), v.clone());
        }
    }
    Value::Object(map)
}

fn budget_for_origin(origin: Origin) -> EvalBudget {
    match origin {
        Origin::Core => EvalBudget {
            max_ops: 8192,
            max_depth: 32,
            max_array_len: 2048,
            max_string_len: 131_072,
        },
        _ => EvalBudget::default(),
    }
}

fn eval_err_to_diag(stage: &str, err: EvalError) -> SlotDiagnostic {
    let code = match &err {
        EvalError::ParseError { .. } => "expr_parse_error",
        EvalError::DepthExceeded { .. } => "expr_depth_exceeded",
        EvalError::BudgetExceeded { .. } => "expr_budget_exceeded",
        EvalError::TypeMismatch { .. } => "expr_type_mismatch",
        EvalError::UnknownRoot { .. } => "expr_unknown_root",
        EvalError::UnknownFunction { .. } => "expr_unknown_function",
        EvalError::ArityMismatch { .. } => "expr_arity_mismatch",
        EvalError::ArrayLimitExceeded { .. } => "expr_array_limit",
        EvalError::StringLimitExceeded { .. } => "expr_string_limit",
    };
    SlotDiagnostic {
        stage: stage.to_owned(),
        code: code.to_owned(),
        message: err.to_string(),
        pointer: None,
    }
}

fn check_when(
    when: Option<&str>,
    ctx: &EvalContext<'_>,
    budget: &EvalBudget,
) -> Result<bool, SlotDiagnostic> {
    let Some(expr) = when else {
        return Ok(true);
    };
    let val = eval_expr(expr, ctx, budget).map_err(|e| eval_err_to_diag("eval_when", e))?;
    Ok(value_is_truthy(&val))
}

pub fn value_is_truthy(val: &Value) -> bool {
    match val {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_i64().map_or_else(
            || n.as_f64().is_some_and(|f| f != 0.0 && !f.is_nan()),
            |i| i != 0,
        ),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn local_bool(local: &Value, key: &str, default: bool) -> bool {
    local.get(key).and_then(Value::as_bool).unwrap_or(default)
}

fn local_str<'a>(local: &'a Value, key: &str) -> Option<&'a str> {
    local.get(key).and_then(Value::as_str)
}

fn eval_tmpl(
    tmpl: &str,
    ctx: &EvalContext<'_>,
    budget: &EvalBudget,
) -> Result<String, SlotDiagnostic> {
    eval_template(tmpl, ctx, budget).map_err(|e| eval_err_to_diag("eval_template", e))
}

#[allow(clippy::too_many_arguments)]
fn measure_node(
    node: &ViewNode,
    ctx: &EvalContext<'_>,
    budget: &EvalBudget,
    theme: &ThemeTokenStore,
    measurer: &dyn TextMeasurer,
    width: f32,
    slot_height: f32,
) -> Result<f32, SlotDiagnostic> {
    if !check_when(node_when(node), ctx, budget)? {
        return Ok(0.0);
    }
    let geom = theme.geometry();
    let u = geom.space_unit;
    let base_tm = type_metrics(geom.text_base, TypeStep::Base);
    let code_tm = type_metrics(geom.text_base, TypeStep::Code);

    match node {
        ViewNode::Row { children, .. } => {
            let mut max_h = 0.0_f32;
            for child in children {
                let ch = measure_node(child, ctx, budget, theme, measurer, width, slot_height)?;
                max_h = max_h.max(ch);
            }
            Ok(max_h)
        }
        ViewNode::Col { children, gap, .. } => {
            let g = f32::from(gap.unwrap_or(6)).clamp(0.0, 32.0);
            let mut total = 0.0_f32;
            let mut count = 0_usize;
            for child in children {
                let ch = measure_node(child, ctx, budget, theme, measurer, width, slot_height)?;
                if ch > 0.0 {
                    if count > 0 {
                        total += g;
                    }
                    total += ch;
                    count += 1;
                }
            }
            Ok(total)
        }
        ViewNode::Split {
            direction,
            ratio,
            first,
            second,
            ..
        } => {
            let horizontal = matches!(direction, SplitDirection::Horizontal);
            if horizontal {
                let r = ratio.unwrap_or(0.5);
                let (a, _, b) =
                    layout_split_panes(Rect::new(0.0, 0.0, width, 1000.0), true, r, 160.0);
                let h1 = measure_node(first, ctx, budget, theme, measurer, a.w, slot_height)?;
                let h2 = measure_node(second, ctx, budget, theme, measurer, b.w, slot_height)?;
                Ok(h1.max(h2))
            } else {
                let h1 = measure_node(first, ctx, budget, theme, measurer, width, slot_height)?;
                let h2 = measure_node(second, ctx, budget, theme, measurer, width, slot_height)?;
                Ok(h1 + 1.0 + h2)
            }
        }
        ViewNode::Tabs {
            bind_local, tabs, ..
        } => {
            let active_id = local_str(ctx.local, bind_local)
                .or_else(|| tabs.first().map(|t| t.id.as_str()))
                .unwrap_or("");
            let body_h = if let Some(tab) = tabs
                .iter()
                .find(|t| t.id == active_id)
                .or_else(|| tabs.first())
            {
                measure_node(
                    &tab.content,
                    ctx,
                    budget,
                    theme,
                    measurer,
                    width,
                    slot_height,
                )?
            } else {
                0.0
            };
            Ok(32.0 + u + body_h)
        }
        ViewNode::Scroll {
            child, max_height, ..
        } => {
            let inner_h = measure_node(child, ctx, budget, theme, measurer, width, slot_height)?;
            let cap = max_height
                .map_or(slot_height, |m| f32::from(m.min(u16::MAX as u32) as u16))
                .clamp(48.0, slot_height.max(48.0));
            Ok(inner_h.min(cap))
        }
        ViewNode::List {
            items_expr,
            item_template,
            empty,
            ..
        } => {
            let arr_val =
                eval_expr(items_expr, ctx, budget).map_err(|e| eval_err_to_diag("eval_list", e))?;
            let items = arr_val.as_array().ok_or_else(|| SlotDiagnostic {
                stage: "eval_list".to_owned(),
                code: "expr_type_mismatch".to_owned(),
                message: "list items_expr did not return an array".to_owned(),
                pointer: None,
            })?;
            if items.is_empty() {
                return if let Some(empty_node) = empty {
                    measure_node(empty_node, ctx, budget, theme, measurer, width, slot_height)
                } else {
                    Ok(0.0)
                };
            }
            let visible_cap = items.len().min(200);
            let mut total = 0.0_f32;
            for item in items.iter().take(visible_cap) {
                let item_ctx = EvalContext {
                    doc: ctx.doc,
                    local: ctx.local,
                    item: Some(item),
                };
                let rh = measure_node(
                    item_template,
                    &item_ctx,
                    budget,
                    theme,
                    measurer,
                    width,
                    slot_height,
                )?;
                total += rh.max(28.0);
            }
            Ok(total)
        }
        ViewNode::Disclosure {
            bind_local,
            default_open,
            child,
            ..
        } => {
            let open = local_bool(ctx.local, bind_local, *default_open);
            if open {
                let ch = measure_node(child, ctx, budget, theme, measurer, width, slot_height)?;
                Ok(28.0 + u + ch)
            } else {
                Ok(28.0)
            }
        }
        ViewNode::Text { value, .. } => {
            let text = eval_tmpl(value, ctx, budget)?;
            let lines = measurer.wrap_lines(&text, width, base_tm.size, false);
            Ok((lines.len().max(1) as f32) * base_tm.line_height)
        }
        ViewNode::Badge { .. } => Ok(18.0),
        ViewNode::Icon { .. } => Ok(CONTROL_ICON_SIZE),
        ViewNode::Button { .. }
        | ViewNode::Toggle { .. }
        | ViewNode::Input { .. }
        | ViewNode::Select { .. } => Ok(28.0),
        ViewNode::Progress { .. } => Ok(18.0),
        ViewNode::Markdown { content, .. } => {
            let text = eval_tmpl(content, ctx, budget)?;
            let lines = measurer.wrap_lines(&text, width, base_tm.size, false);
            Ok((lines.len().max(1) as f32) * base_tm.line_height + u)
        }
        ViewNode::Code { content, .. } => {
            let text = eval_tmpl(content, ctx, budget)?;
            let line_count = text.lines().count().max(1);
            Ok((line_count as f32) * code_tm.line_height + 4.0 * u)
        }
        ViewNode::Diff {
            before,
            after,
            path,
            ..
        } => {
            let before_str = eval_tmpl(before, ctx, budget)?;
            let after_str = eval_tmpl(after, ctx, budget)?;
            let header_h = if path.is_some() { 24.0 } else { 0.0 };
            let rows = compute_folded_diff(&before_str, &after_str);
            Ok(header_h + (rows.len().max(1) as f32) * 18.0)
        }
        ViewNode::Image { max_height, .. } => {
            let h = max_height
                .map_or(180.0, |v| (v as f32).clamp(16.0, 1600.0))
                .min(320.0);
            Ok(h)
        }
        ViewNode::Host { .. } => Ok(40.0),
        ViewNode::Surface { height, .. } => {
            Ok(height.map_or(320.0, |h| (h as f32).clamp(120.0, 1600.0)))
        }
    }
}

fn render_node(
    node: &ViewNode,
    bounds: Rect,
    ctx: &EvalContext<'_>,
    budget: &EvalBudget,
    env: &mut ViewRenderEnv<'_>,
    scene: &mut SceneBuilder,
) -> Result<(), SlotDiagnostic> {
    if !check_when(node_when(node), ctx, budget)? || bounds.w <= 0.0 || bounds.h <= 0.0 {
        return Ok(());
    }

    let geom = env.theme.geometry().clone();
    let u = geom.space_unit;
    let base_tm = type_metrics(geom.text_base, TypeStep::Base);
    let sm_tm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs_tm = type_metrics(geom.text_base, TypeStep::Xs);
    let code_tm = type_metrics(geom.text_base, TypeStep::Code);
    let mode = env.mode;

    match node {
        ViewNode::Row {
            children,
            gap,
            align,
            ..
        } => {
            let g = f32::from(gap.unwrap_or(8)).clamp(0.0, 32.0);
            let mut specs = Vec::with_capacity(children.len());
            for child in children {
                let cw =
                    estimate_inline_width(child, ctx, budget, env.measurer, geom.text_base, u)?;
                let ch = measure_node(
                    child,
                    ctx,
                    budget,
                    env.theme,
                    env.measurer,
                    bounds.w,
                    env.slot_height,
                )?;
                let grow = match child {
                    ViewNode::Input { .. } | ViewNode::Progress { .. } => 1.0,
                    _ => 0.0,
                };
                specs.push(FlexItemSpec {
                    basis: cw,
                    min_main: if cw > 0.0 { 16.0_f32.min(cw) } else { 0.0 },
                    max_main: None,
                    flex_grow: grow,
                    flex_shrink: 1.0,
                    cross_size: ch,
                });
            }
            let rects = layout_flex_items(
                bounds,
                FlexDirection::Row,
                align.unwrap_or(Align::Center),
                g,
                EdgeInsets::default(),
                &specs,
            );
            for (index, (child, mut rect)) in children.iter().zip(rects.iter().copied()).enumerate()
            {
                if matches!(child, ViewNode::Icon { .. })
                    && let Some((next, next_rect)) =
                        children.get(index + 1).zip(rects.get(index + 1))
                    && next_rect.h > 0.0
                {
                    let first_line_y = match next {
                        ViewNode::Button { .. } => {
                            Some(next_rect.y + (next_rect.h - 28.0).max(0.0) * 0.5 + 4.0)
                        }
                        ViewNode::Text { .. } => Some(next_rect.y),
                        _ => None,
                    };
                    if let Some(y) = first_line_y {
                        rect.y = y + (base_tm.line_height - CONTROL_ICON_SIZE) * 0.5;
                        rect.h = CONTROL_ICON_SIZE;
                    }
                }
                render_node(child, rect, ctx, budget, env, scene)?;
            }
        }
        ViewNode::Col {
            children,
            gap,
            align,
            ..
        } => {
            let g = f32::from(gap.unwrap_or(6)).clamp(0.0, 32.0);
            let mut specs = Vec::with_capacity(children.len());
            for child in children {
                let ch = measure_node(
                    child,
                    ctx,
                    budget,
                    env.theme,
                    env.measurer,
                    bounds.w,
                    env.slot_height,
                )?;
                specs.push(FlexItemSpec {
                    basis: ch,
                    min_main: ch,
                    max_main: None,
                    flex_grow: 0.0,
                    flex_shrink: 0.0,
                    cross_size: bounds.w,
                });
            }
            let rects = layout_flex_items(
                bounds,
                FlexDirection::Column,
                align.unwrap_or(Align::Stretch),
                g,
                EdgeInsets::default(),
                &specs,
            );
            for (child, rect) in children.iter().zip(rects) {
                render_node(child, rect, ctx, budget, env, scene)?;
            }
        }
        ViewNode::Split {
            direction,
            ratio,
            first,
            second,
            ..
        } => {
            let horizontal = matches!(direction, SplitDirection::Horizontal);
            let (r1, div, r2) = layout_split_panes(bounds, horizontal, ratio.unwrap_or(0.5), 160.0);
            render_node(first, r1, ctx, budget, env, scene)?;
            scene.fill_rect(div, env.theme.color(mode, "sep"), 0.0);
            render_node(second, r2, ctx, budget, env, scene)?;
        }
        ViewNode::Tabs {
            bind_local, tabs, ..
        } => {
            let active_id = local_str(ctx.local, bind_local)
                .or_else(|| tabs.first().map(|t| t.id.as_str()))
                .unwrap_or("")
                .to_owned();
            let bar_rect = Rect::new(bounds.x, bounds.y, bounds.w, 32.0);
            scene.line(
                bar_rect.x,
                bar_rect.y + 31.0,
                bar_rect.x + bar_rect.w,
                bar_rect.y + 31.0,
                env.theme.color(mode, "sep"),
                1.0,
            );
            let mut tab_x = bar_rect.x;
            for tab in tabs {
                let label = eval_tmpl(&tab.label, ctx, budget)?;
                let tw = env.measurer.measure_width(&label, base_tm.size, false) + 6.0 * u;
                let trect = Rect::new(tab_x, bar_rect.y, tw, 32.0);
                let is_active = tab.id == active_id;
                let color = if is_active {
                    env.theme.color(mode, "ink")
                } else {
                    env.theme.color(mode, "ink-3")
                };
                scene.text(
                    trect.x + 3.0 * u,
                    trect.y + 6.0,
                    label,
                    color,
                    base_tm.size,
                    base_tm.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    Some(tw),
                );
                if is_active {
                    scene.fill_rect(
                        Rect::new(trect.x, trect.y + 30.0, trect.w, 2.0),
                        env.theme.color(mode, "accent"),
                        0.0,
                    );
                }
                scene.push_hit(HitRegion {
                    id: format!("tab:{}:{}", env.instance_id, tab.id),
                    rect: trect,
                    cursor: CursorKind::Pointer,
                    action: "view:set_local".to_owned(),
                    payload: serde_json::json!({
                        "instance": env.instance_id,
                        "key": bind_local,
                        "value": tab.id,
                    })
                    .to_string(),
                });
                tab_x += tw + u;
            }
            if let Some(tab) = tabs
                .iter()
                .find(|t| t.id == active_id)
                .or_else(|| tabs.first())
            {
                let content_rect = Rect::new(
                    bounds.x,
                    bounds.y + 32.0 + u,
                    bounds.w,
                    (bounds.h - 32.0 - u).max(0.0),
                );
                render_node(&tab.content, content_rect, ctx, budget, env, scene)?;
            }
        }
        ViewNode::Scroll {
            child, max_height, ..
        } => {
            let cap = max_height
                .map_or(bounds.h, |m| f32::from(m.min(u16::MAX as u32) as u16))
                .clamp(48.0, env.slot_height.max(48.0));
            let clip_rect = Rect::new(bounds.x, bounds.y, bounds.w, bounds.h.min(cap));
            let child_h = measure_node(
                child,
                ctx,
                budget,
                env.theme,
                env.measurer,
                clip_rect.w,
                env.slot_height,
            )?;
            scene.push_clip(clip_rect);
            let res = render_node(
                child,
                Rect::new(
                    clip_rect.x,
                    clip_rect.y,
                    clip_rect.w,
                    child_h.max(clip_rect.h),
                ),
                ctx,
                budget,
                env,
                scene,
            );
            scene.pop_clip();
            res?;
        }
        ViewNode::List {
            items_expr,
            item_template,
            empty,
            ..
        } => {
            let arr_val =
                eval_expr(items_expr, ctx, budget).map_err(|e| eval_err_to_diag("eval_list", e))?;
            let items = arr_val.as_array().ok_or_else(|| SlotDiagnostic {
                stage: "eval_list".to_owned(),
                code: "expr_type_mismatch".to_owned(),
                message: "list items_expr did not return an array".to_owned(),
                pointer: None,
            })?;
            if items.is_empty() {
                if let Some(empty_node) = empty {
                    render_node(empty_node, bounds, ctx, budget, env, scene)?;
                }
                return Ok(());
            }
            let mut y = bounds.y;
            for item in items.iter().take(200) {
                if y >= bounds.y + bounds.h {
                    break;
                }
                let item_ctx = EvalContext {
                    doc: ctx.doc,
                    local: ctx.local,
                    item: Some(item),
                };
                let rh = measure_node(
                    item_template,
                    &item_ctx,
                    budget,
                    env.theme,
                    env.measurer,
                    bounds.w,
                    env.slot_height,
                )?
                .max(28.0);
                render_node(
                    item_template,
                    Rect::new(bounds.x, y, bounds.w, rh),
                    &item_ctx,
                    budget,
                    env,
                    scene,
                )?;
                y += rh;
            }
        }
        ViewNode::Disclosure {
            bind_local,
            title,
            default_open,
            child,
            ..
        } => {
            let open = local_bool(ctx.local, bind_local, *default_open);
            let title_text = eval_tmpl(title, ctx, budget)?;
            let header = Rect::new(bounds.x, bounds.y, bounds.w, 28.0);
            let icon = if open {
                IconId::ChevDown
            } else {
                IconId::ChevRight
            };
            let title_y = header.y + 4.0;
            mono_label(
                scene,
                header.x + 2.0 * u,
                title_y,
                icon,
                env.theme.color(mode, "ink-3"),
                base_tm,
                FontWeight::Medium,
                (header.w - 4.0 * u).max(0.0),
            );
            scene.text(
                header.x + 2.0 * u + 16.0,
                title_y,
                title_text,
                env.theme.color(mode, "ink"),
                base_tm.size,
                base_tm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some((header.w - 4.0 * u - 16.0).max(0.0)),
            );
            scene.push_hit(HitRegion {
                id: format!("disclosure:{}:{}", env.instance_id, bind_local),
                rect: header,
                cursor: CursorKind::Pointer,
                action: "view:toggle_local".to_owned(),
                payload: serde_json::json!({
                    "instance": env.instance_id,
                    "key": bind_local,
                    "default": *default_open,
                })
                .to_string(),
            });
            if open {
                let child_rect = Rect::new(
                    bounds.x,
                    bounds.y + 28.0 + u,
                    bounds.w,
                    (bounds.h - 28.0 - u).max(0.0),
                );
                render_node(child, child_rect, ctx, budget, env, scene)?;
            }
        }
        ViewNode::Text { value, tone, .. } => {
            let text = eval_tmpl(value, ctx, budget)?;
            let color = env.theme.tone_color(mode, *tone);
            let lines = env
                .measurer
                .wrap_lines(&text, bounds.w, base_tm.size, false);
            for (idx, line) in lines.iter().enumerate() {
                scene.text(
                    bounds.x,
                    bounds.y + (idx as f32) * base_tm.line_height,
                    line,
                    color,
                    base_tm.size,
                    base_tm.line_height,
                    false,
                    FontWeight::Regular,
                    false,
                    Some(bounds.w),
                );
            }
        }
        ViewNode::Badge { label, tone, .. } => {
            let text = eval_tmpl(label, ctx, budget)?;
            let color = env.theme.tone_color(mode, *tone);
            let pill_w =
                (env.measurer.measure_width(&text, xs_tm.size, false) + 3.0 * u).min(bounds.w);
            let pill = Rect::new(
                bounds.x,
                bounds.y + ((bounds.h - 18.0).max(0.0) * 0.5),
                pill_w,
                18.0,
            );
            scene.fill_rect(pill, env.theme.color(mode, "card"), 9.0);
            scene.stroke_rect(pill, color, 1.0, 9.0, false);
            scene.text(
                pill.x + 1.5 * u,
                pill.y + 1.0,
                text,
                color,
                xs_tm.size,
                xs_tm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some((pill.w - 3.0 * u).max(0.0)),
            );
        }
        ViewNode::Icon { name, tone, .. } => {
            let color = env.theme.tone_color(mode, *tone);
            mono_label(
                scene,
                bounds.x,
                bounds.y + (bounds.h - base_tm.line_height) * 0.5,
                icon_id(name),
                color,
                base_tm,
                FontWeight::Medium,
                bounds.w,
            );
        }
        ViewNode::Button {
            label,
            action,
            disabled_expr,
            tone,
            ..
        } => {
            let text = eval_tmpl(label, ctx, budget)?;
            let disabled = if let Some(expr) = disabled_expr {
                let v = eval_expr(expr, ctx, budget)
                    .map_err(|e| eval_err_to_diag("eval_disabled", e))?;
                value_is_truthy(&v)
            } else {
                false
            };
            let bw = (env.measurer.measure_width(&text, base_tm.size, false) + 5.0 * u)
                .min(bounds.w)
                .max(28.0);
            let brect = Rect::new(
                bounds.x,
                bounds.y + ((bounds.h - 28.0).max(0.0) * 0.5),
                bw,
                28.0,
            );
            let (fill, fg, outline) =
                button_colors(env.theme, mode, tone.unwrap_or(Tone::Default), disabled);
            if let Some(bg) = fill {
                scene.fill_rect(brect, bg, geom.capsule(brect.h));
            }
            if let Some(border) = outline {
                scene.stroke_rect(brect, border, 1.0, geom.capsule(brect.h), false);
            }
            scene.text(
                brect.x + 2.5 * u,
                brect.y + 4.0,
                text,
                fg,
                base_tm.size,
                base_tm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some((brect.w - 5.0 * u).max(0.0)),
            );
            if !disabled {
                let action_idx = env.action_sink.len();
                env.action_sink.push(ViewButtonAction {
                    instance_id: env.instance_id.to_owned(),
                    action: action.clone(),
                    doc: ctx.doc.clone(),
                    local: ctx.local.clone(),
                    item: ctx.item.cloned(),
                });
                let id = format!("btn:{}:{action_idx}", env.instance_id);
                let radius = geom.capsule(brect.h);
                let solid = matches!(tone, Some(Tone::Accent | Tone::Danger));
                scene.set_hit_hover(
                    &id,
                    if solid { HitHoverStyle::Solid { radius } } else { HitHoverStyle::Neutral { radius } },
                );
                scene.push_hit(HitRegion {
                    id,
                    rect: brect,
                    cursor: CursorKind::Pointer,
                    action: "view:button".to_owned(),
                    payload: action_idx.to_string(),
                });
            }
        }
        ViewNode::Toggle {
            label,
            bind_local,
            on_change,
            ..
        } => {
            let on = local_bool(ctx.local, bind_local, false);
            let text = eval_tmpl(label, ctx, budget)?;
            let track = Rect::new(bounds.x, bounds.y + 6.0, 28.0, 16.0);
            let track_color = if on {
                env.theme.color(mode, "accent")
            } else {
                env.theme.color(mode, "ink-3")
            };
            scene.fill_rect(track, track_color, 8.0);
            let knob_x = if on { track.x + 14.0 } else { track.x + 2.0 };
            let knob_color = if on {
                env.theme.color(mode, "on-accent")
            } else {
                env.theme.color(mode, "paper")
            };
            scene.fill_rect(
                Rect::new(knob_x, track.y + 2.0, 12.0, 12.0),
                knob_color,
                6.0,
            );
            scene.text(
                bounds.x + 28.0 + 2.0 * u,
                bounds.y + 4.0,
                text,
                env.theme.color(mode, "ink"),
                base_tm.size,
                base_tm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some((bounds.w - 28.0 - 2.0 * u).max(0.0)),
            );
            let action_idx = on_change.as_ref().map(|act| {
                let idx = env.action_sink.len();
                let mut next_local = ctx.local.clone();
                if let Value::Object(map) = &mut next_local {
                    map.insert(bind_local.clone(), Value::Bool(!on));
                }
                env.action_sink.push(ViewButtonAction {
                    instance_id: env.instance_id.to_owned(),
                    action: act.clone(),
                    doc: ctx.doc.clone(),
                    local: next_local,
                    item: ctx.item.cloned(),
                });
                idx
            });
            scene.push_hit(HitRegion {
                id: format!("toggle:{}:{}", env.instance_id, bind_local),
                rect: Rect::new(bounds.x, bounds.y, bounds.w, 28.0),
                cursor: CursorKind::Pointer,
                action: "view:toggle_local".to_owned(),
                payload: serde_json::json!({
                    "instance": env.instance_id,
                    "key": bind_local,
                    "default": false,
                    "action_idx": action_idx,
                })
                .to_string(),
            });
        }
        ViewNode::Input {
            bind_local,
            placeholder,
            ..
        } => {
            let val = local_str(ctx.local, bind_local).unwrap_or("");
            let box_rect = Rect::new(bounds.x, bounds.y, bounds.w, 28.0);
            scene.fill_rect(
                box_rect,
                env.theme.color(mode, "paper"),
                geom.capsule(box_rect.h),
            );
            scene.stroke_rect(
                box_rect,
                env.theme.color(mode, "sep-strong"),
                1.0,
                geom.capsule(box_rect.h),
                false,
            );
            let (shown, color) = if val.is_empty() {
                let ph = match placeholder {
                    Some(p) => eval_tmpl(p, ctx, budget)?,
                    None => String::new(),
                };
                (ph, env.theme.color(mode, "ink-3"))
            } else {
                (val.to_owned(), env.theme.color(mode, "ink"))
            };
            scene.text(
                box_rect.x + 2.0 * u,
                box_rect.y + 4.0,
                shown,
                color,
                base_tm.size,
                base_tm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some((box_rect.w - 4.0 * u).max(0.0)),
            );
            scene.push_hit(HitRegion {
                id: format!("input:{}:{}", env.instance_id, bind_local),
                rect: box_rect,
                cursor: CursorKind::Text,
                action: "view:focus_input".to_owned(),
                payload: serde_json::json!({
                    "instance": env.instance_id,
                    "key": bind_local,
                })
                .to_string(),
            });
        }
        ViewNode::Select {
            bind_local,
            options,
            on_change,
            ..
        } => {
            let cur_val = local_str(ctx.local, bind_local).unwrap_or("");
            let cur_idx = options.iter().position(|o| o.value == cur_val).unwrap_or(0);
            let next_val = options
                .get((cur_idx + 1) % options.len().max(1))
                .map_or("", |o| o.value.as_str())
                .to_owned();
            let selected_label = options
                .get(cur_idx)
                .or_else(|| options.first())
                .map_or("", |o| o.label.as_str());
            let label = eval_tmpl(selected_label, ctx, budget)?;
            let box_rect = Rect::new(bounds.x, bounds.y, bounds.w.min(220.0), 28.0);
            scene.fill_rect(
                box_rect,
                env.theme.color(mode, "paper"),
                geom.capsule(box_rect.h),
            );
            scene.stroke_rect(
                box_rect,
                env.theme.color(mode, "sep-strong"),
                1.0,
                geom.capsule(box_rect.h),
                false,
            );
            let indicator = Rect::new(
                box_rect.x + (box_rect.w - 20.0).max(0.0),
                box_rect.y + 3.0,
                box_rect.w.min(20.0),
                20.0,
            );
            let label_x = box_rect.x + 2.0 * u;
            scene.text(
                label_x,
                box_rect.y + 4.0,
                label,
                env.theme.color(mode, "ink"),
                base_tm.size,
                base_tm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some((indicator.x - label_x - 2.0).max(0.0)),
            );
            button(
                scene,
                env.theme,
                mode,
                indicator,
                IconId::ChevDown,
                base_tm,
                ButtonKind::Ghost,
                false,
                false,
            );
            let action_idx = on_change.as_ref().map(|act| {
                let idx = env.action_sink.len();
                let mut next_local = ctx.local.clone();
                if let Value::Object(map) = &mut next_local {
                    map.insert(bind_local.clone(), Value::String(next_val.clone()));
                }
                env.action_sink.push(ViewButtonAction {
                    instance_id: env.instance_id.to_owned(),
                    action: act.clone(),
                    doc: ctx.doc.clone(),
                    local: next_local,
                    item: ctx.item.cloned(),
                });
                idx
            });
            let id = format!("select:{}:{}", env.instance_id, bind_local);
            scene.set_hit_hover(&id, HitHoverStyle::Neutral { radius: geom.capsule(box_rect.h) });
            scene.push_hit(HitRegion {
                id,
                rect: box_rect,
                cursor: CursorKind::Pointer,
                action: "view:cycle_select".to_owned(),
                payload: serde_json::json!({
                    "instance": env.instance_id,
                    "key": bind_local,
                    "next_value": next_val,
                    "action_idx": action_idx,
                })
                .to_string(),
            });
        }
        ViewNode::Progress {
            value_expr,
            max_expr,
            label,
            ..
        } => {
            let val = eval_expr(value_expr, ctx, budget)
                .map_err(|e| eval_err_to_diag("eval_progress", e))?;
            let max_val = if let Some(me) = max_expr {
                Some(
                    eval_expr(me, ctx, budget)
                        .map_err(|e| eval_err_to_diag("eval_progress_max", e))?,
                )
            } else {
                None
            };
            let mut track_x = bounds.x;
            if let Some(lbl) = label {
                let text = eval_tmpl(lbl, ctx, budget)?;
                let lw = env.measurer.measure_width(&text, xs_tm.size, false) + 2.0 * u;
                scene.text(
                    bounds.x,
                    bounds.y + 1.0,
                    text,
                    env.theme.color(mode, "ink-3"),
                    xs_tm.size,
                    xs_tm.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    Some(lw),
                );
                track_x += lw;
            }
            let track_w = (bounds.x + bounds.w - track_x).max(64.0);
            let track = Rect::new(track_x, bounds.y + 7.0, track_w, 4.0);
            scene.fill_rect(track, env.theme.color(mode, "well"), 2.0);
            let ratio = match (val.as_f64(), max_val.and_then(|m| m.as_f64())) {
                (Some(v), Some(m)) if m > 0.0 => (v / m).clamp(0.0, 1.0) as f32,
                _ => 0.30,
            };
            scene.fill_rect(
                Rect::new(track.x, track.y, track.w * ratio, track.h),
                env.theme.color(mode, "accent"),
                2.0,
            );
        }
        ViewNode::Markdown { content, .. } => {
            let text = eval_tmpl(content, ctx, budget)?;
            let lines = env
                .measurer
                .wrap_lines(&text, bounds.w, base_tm.size, false);
            for (idx, line) in lines.iter().enumerate() {
                let is_heading = line.starts_with("# ");
                let (sz, lh, weight) = if is_heading {
                    let lg = type_metrics(geom.text_base, TypeStep::Lg);
                    (lg.size, lg.line_height, FontWeight::Semibold)
                } else {
                    (base_tm.size, base_tm.line_height, FontWeight::Regular)
                };
                scene.text(
                    bounds.x,
                    bounds.y + (idx as f32) * base_tm.line_height,
                    line.trim_start_matches("# "),
                    env.theme.color(mode, "ink"),
                    sz,
                    lh,
                    false,
                    weight,
                    false,
                    Some(bounds.w),
                );
            }
        }
        ViewNode::Code { content, .. } => {
            let text = eval_tmpl(content, ctx, budget)?;
            scene.fill_rect(bounds, env.theme.color(mode, "well"), geom.radius_block);
            let lines: Vec<&str> = text.lines().collect();
            let show_nums = lines.len() > 3;
            let gutter_w = if show_nums { 36.0 } else { 0.0 };
            let fg = env.theme.color(mode, "ink");
            let muted = env.theme.color(mode, "ink-3");
            for (idx, line) in lines.iter().enumerate() {
                let ly = bounds.y + 2.0 * u + (idx as f32) * code_tm.line_height;
                if ly > bounds.y + bounds.h {
                    break;
                }
                if show_nums {
                    scene.text(
                        bounds.x + 2.0 * u,
                        ly,
                        format!("{:>3}", idx + 1),
                        muted,
                        code_tm.size,
                        code_tm.line_height,
                        true,
                        FontWeight::Regular,
                        false,
                        Some(gutter_w),
                    );
                }
                scene.text(
                    bounds.x + 3.0 * u + gutter_w,
                    ly,
                    *line,
                    fg,
                    code_tm.size,
                    code_tm.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    Some((bounds.w - 6.0 * u - gutter_w).max(0.0)),
                );
            }
        }
        ViewNode::Diff {
            before,
            after,
            path,
            ..
        } => {
            let before_str = eval_tmpl(before, ctx, budget)?;
            let after_str = eval_tmpl(after, ctx, budget)?;
            let mut y = bounds.y;
            if let Some(p_tmpl) = path {
                let p_text = eval_tmpl(p_tmpl, ctx, budget)?;
                let hdr = Rect::new(bounds.x, y, bounds.w, 24.0);
                scene.fill_rect(hdr, env.theme.color(mode, "well"), geom.radius_block);
                scene.text(
                    hdr.x + 2.0 * u,
                    hdr.y + 3.0,
                    p_text,
                    env.theme.color(mode, "ink"),
                    sm_tm.size,
                    sm_tm.line_height,
                    true,
                    FontWeight::Medium,
                    false,
                    Some((hdr.w - 4.0 * u).max(0.0)),
                );
                y += 24.0;
            }
            let rows = compute_folded_diff(&before_str, &after_str);
            for row in rows {
                if y >= bounds.y + bounds.h {
                    break;
                }
                let r = Rect::new(bounds.x, y, bounds.w, 18.0);
                match row {
                    DiffRow::Add { new_ln, text } => {
                        scene.fill_rect(r, env.theme.color(mode, "diff-add"), 0.0);
                        scene.text(
                            r.x + 44.0,
                            r.y,
                            format!("{new_ln:>4} +"),
                            env.theme.color(mode, "diff-add-ink"),
                            code_tm.size,
                            18.0,
                            true,
                            FontWeight::Regular,
                            false,
                            Some(56.0),
                        );
                        scene.text(
                            r.x + 104.0,
                            r.y,
                            text,
                            env.theme.color(mode, "ink"),
                            code_tm.size,
                            18.0,
                            true,
                            FontWeight::Regular,
                            false,
                            Some((r.w - 108.0).max(0.0)),
                        );
                    }
                    DiffRow::Del { old_ln, text } => {
                        scene.fill_rect(r, env.theme.color(mode, "diff-del"), 0.0);
                        scene.text(
                            r.x + 4.0,
                            r.y,
                            format!("{old_ln:>4} -"),
                            env.theme.color(mode, "diff-del-ink"),
                            code_tm.size,
                            18.0,
                            true,
                            FontWeight::Regular,
                            false,
                            Some(56.0),
                        );
                        scene.text(
                            r.x + 104.0,
                            r.y,
                            text,
                            env.theme.color(mode, "ink"),
                            code_tm.size,
                            18.0,
                            true,
                            FontWeight::Regular,
                            false,
                            Some((r.w - 108.0).max(0.0)),
                        );
                    }
                    DiffRow::Context {
                        old_ln,
                        new_ln,
                        text,
                    } => {
                        scene.text(
                            r.x + 4.0,
                            r.y,
                            format!("{old_ln:>4} {new_ln:>4}"),
                            env.theme.color(mode, "ink-3"),
                            code_tm.size,
                            18.0,
                            true,
                            FontWeight::Regular,
                            false,
                            Some(88.0),
                        );
                        scene.text(
                            r.x + 104.0,
                            r.y,
                            text,
                            env.theme.color(mode, "ink"),
                            code_tm.size,
                            18.0,
                            true,
                            FontWeight::Regular,
                            false,
                            Some((r.w - 108.0).max(0.0)),
                        );
                    }
                    DiffRow::Folded { count } => {
                        scene.fill_rect(r, env.theme.color(mode, "well"), 0.0);
                        scene.text(
                            r.x + 16.0,
                            r.y,
                            format!("{count} unchanged lines"),
                            env.theme.color(mode, "ink-3"),
                            xs_tm.size,
                            18.0,
                            false,
                            FontWeight::Regular,
                            true,
                            Some((r.w - 24.0).max(0.0)),
                        );
                    }
                }
                y += 18.0;
            }
        }
        ViewNode::Image {
            asset_id,
            alt,
            max_width,
            max_height,
            ..
        } => {
            let mw = max_width.map_or(bounds.w, |v| (v as f32).clamp(16.0, bounds.w.max(16.0)));
            let mh = max_height.map_or(bounds.h, |v| (v as f32).clamp(16.0, 1600.0));
            let img_rect = Rect::new(bounds.x, bounds.y, bounds.w.min(mw), bounds.h.min(mh));
            scene.fill_rect(img_rect, env.theme.color(mode, "well"), geom.radius_block);
            scene.stroke_rect(
                img_rect,
                env.theme.color(mode, "sep"),
                1.0,
                geom.radius_block,
                false,
            );
            let label = match alt {
                Some(a) => eval_tmpl(a, ctx, budget)?,
                None => asset_id.clone(),
            };
            scene.text(
                img_rect.x + 2.0 * u,
                img_rect.y + 2.0 * u,
                label,
                env.theme.color(mode, "ink-3"),
                xs_tm.size,
                xs_tm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some((img_rect.w - 4.0 * u).max(0.0)),
            );
        }
        ViewNode::Host { widget, .. } => {
            let tag = match widget {
                HostWidget::Transcript => "host:transcript",
                HostWidget::CompareTranscript => "host:compare_transcript",
                HostWidget::Composer => "host:composer",
                HostWidget::TreeNav => "host:tree_nav",
                HostWidget::ToolCardDefault => "host:tool_card_default",
                HostWidget::ToolCardRawOutput => "host:tool_card_raw_output",
            };
            scene.text(
                bounds.x,
                bounds.y,
                tag,
                env.theme.color(mode, "ink-3"),
                xs_tm.size,
                xs_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                Some(bounds.w),
            );
        }
        ViewNode::Surface {
            surface_id,
            entrypoint,
            height,
            ..
        } => {
            if !is_safe_surface_entrypoint(entrypoint) {
                return Err(SlotDiagnostic {
                    stage: "security".to_owned(),
                    code: "unsafe_surface_entrypoint".to_owned(),
                    message: format!("blocked unsafe surface entrypoint: {entrypoint}"),
                    pointer: Some("/entrypoint".to_owned()),
                });
            }
            let h = height
                .map_or(320.0, |v| (v as f32).clamp(120.0, 1600.0))
                .min(bounds.h);
            let srect = Rect::new(bounds.x, bounds.y, bounds.w, h);
            let anchor = DomAnchor::surface(
                format!("surface:{}:{}", env.instance_id, surface_id),
                surface_id,
                entrypoint,
                srect,
                env.approval_open,
            )
            .with_inert(env.popover_inert);
            let bg_token = if env.approval_open { "card" } else { "well" };
            scene.fill_rect(srect, env.theme.color(mode, bg_token), geom.radius_block);
            scene.stroke_rect(
                srect,
                env.theme.color(mode, "sep"),
                1.0,
                geom.radius_block,
                false,
            );
            if let Some(reason) = &anchor.placeholder_reason {
                let tm = if env.approval_open { xs_tm } else { sm_tm };
                let wt = if env.approval_open {
                    FontWeight::Regular
                } else {
                    FontWeight::Medium
                };
                scene.text(
                    srect.x + 3.0 * u,
                    srect.y + 3.0 * u,
                    reason.clone(),
                    env.theme.color(mode, "ink-3"),
                    tm.size,
                    tm.line_height,
                    false,
                    wt,
                    false,
                    Some((srect.w - 6.0 * u).max(0.0)),
                );
            }
            scene.push_anchor(anchor);
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn estimate_inline_width(
    node: &ViewNode,
    ctx: &EvalContext<'_>,
    budget: &EvalBudget,
    measurer: &dyn TextMeasurer,
    text_base: f32,
    u: f32,
) -> Result<f32, SlotDiagnostic> {
    if !check_when(node_when(node), ctx, budget)? {
        return Ok(0.0);
    }
    let xs = type_metrics(text_base, TypeStep::Xs).size;
    let base = type_metrics(text_base, TypeStep::Base).size;
    let w = match node {
        ViewNode::Icon { .. } => 18.0,
        ViewNode::Badge { label, .. } => {
            let s = eval_tmpl(label, ctx, budget)?;
            measurer.measure_width(&s, xs, false) + 3.0 * u
        }
        ViewNode::Button { label, .. } => {
            let s = eval_tmpl(label, ctx, budget)?;
            measurer.measure_width(&s, base, false) + 5.0 * u
        }
        ViewNode::Text { value, .. } => {
            let s = eval_tmpl(value, ctx, budget)?;
            measurer.measure_width(&s, base, false)
        }
        ViewNode::Toggle { label, .. } => {
            let s = eval_tmpl(label, ctx, budget)?;
            28.0 + 2.0 * u + measurer.measure_width(&s, base, false)
        }
        _ => 120.0,
    };
    Ok(w)
}

fn button_colors(
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    tone: Tone,
    disabled: bool,
) -> (Option<Color>, Color, Option<Color>) {
    let (fill, fg, border) = match tone {
        Tone::Default => (
            Some(theme.color(mode, "well")),
            theme.color(mode, "ink"),
            Some(theme.color(mode, "sep")),
        ),
        Tone::Muted => (None, theme.color(mode, "ink-3"), None),
        Tone::Accent => (
            Some(theme.color(mode, "accent")),
            theme.color(mode, "on-accent"),
            None,
        ),
        Tone::Success => (
            Some(theme.color(mode, "card")),
            theme.color(mode, "ok"),
            Some(theme.color(mode, "ok")),
        ),
        Tone::Warning => (
            Some(theme.color(mode, "card")),
            theme.color(mode, "warn"),
            Some(theme.color(mode, "warn")),
        ),
        Tone::Danger => (
            Some(theme.color(mode, "err")),
            theme.color(mode, "on-accent"),
            None,
        ),
    };
    if disabled {
        (
            fill.map(|c| c.faded(0.5)),
            fg.faded(0.5),
            border.map(|c| c.faded(0.5)),
        )
    } else {
        (fill, fg, border)
    }
}

fn icon_id(name: &str) -> IconId {
    match name {
        "file" => IconId::File,
        "file-plus" => IconId::FilePlus,
        "pencil" => IconId::Pencil,
        "terminal" => IconId::Terminal,
        "check" => IconId::Check,
        "triangle" | "warning" => IconId::Warning,
        "shield" => IconId::Shield,
        "x" | "cross" => IconId::X,
        _ => IconId::Spark,
    }
}

fn node_when(node: &ViewNode) -> Option<&str> {
    match node {
        ViewNode::Row { when, .. }
        | ViewNode::Col { when, .. }
        | ViewNode::Split { when, .. }
        | ViewNode::Tabs { when, .. }
        | ViewNode::Scroll { when, .. }
        | ViewNode::List { when, .. }
        | ViewNode::Disclosure { when, .. }
        | ViewNode::Text { when, .. }
        | ViewNode::Badge { when, .. }
        | ViewNode::Icon { when, .. }
        | ViewNode::Button { when, .. }
        | ViewNode::Toggle { when, .. }
        | ViewNode::Input { when, .. }
        | ViewNode::Select { when, .. }
        | ViewNode::Progress { when, .. }
        | ViewNode::Markdown { when, .. }
        | ViewNode::Code { when, .. }
        | ViewNode::Diff { when, .. }
        | ViewNode::Image { when, .. }
        | ViewNode::Host { when, .. }
        | ViewNode::Surface { when, .. } => when.as_deref(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum DiffRow {
    Context {
        old_ln: usize,
        new_ln: usize,
        text: String,
    },
    Del {
        old_ln: usize,
        text: String,
    },
    Add {
        new_ln: usize,
        text: String,
    },
    Folded {
        count: usize,
    },
}

fn diff_context(old_lines: &[&str], new_lines: &[&str]) -> (usize, usize) {
    let mut prefix = 0_usize;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines.get(prefix) == new_lines.get(prefix)
    {
        prefix += 1;
    }

    let mut suffix = 0_usize;
    while suffix + prefix < old_lines.len()
        && suffix + prefix < new_lines.len()
        && old_lines.get(old_lines.len() - 1 - suffix)
            == new_lines.get(new_lines.len() - 1 - suffix)
    {
        suffix += 1;
    }
    (prefix, suffix)
}

fn compute_folded_diff(before: &str, after: &str) -> Vec<DiffRow> {
    let old_lines: Vec<&str> = before.lines().collect();
    let new_lines: Vec<&str> = after.lines().collect();
    let (prefix, suffix) = diff_context(&old_lines, &new_lines);

    let mut raw = Vec::new();
    for (idx, line) in old_lines.iter().take(prefix).enumerate() {
        raw.push(DiffRow::Context {
            old_ln: idx + 1,
            new_ln: idx + 1,
            text: (*line).to_owned(),
        });
    }
    let old_mid_end = old_lines.len().saturating_sub(suffix);
    for (offset, line) in old_lines
        .get(prefix..old_mid_end)
        .unwrap_or(&[])
        .iter()
        .enumerate()
    {
        raw.push(DiffRow::Del {
            old_ln: prefix + offset + 1,
            text: (*line).to_owned(),
        });
    }
    let new_mid_end = new_lines.len().saturating_sub(suffix);
    for (offset, line) in new_lines
        .get(prefix..new_mid_end)
        .unwrap_or(&[])
        .iter()
        .enumerate()
    {
        raw.push(DiffRow::Add {
            new_ln: prefix + offset + 1,
            text: (*line).to_owned(),
        });
    }
    for offset in 0..suffix {
        let oi = old_mid_end + offset;
        let ni = new_mid_end + offset;
        if let Some(line) = old_lines.get(oi) {
            raw.push(DiffRow::Context {
                old_ln: oi + 1,
                new_ln: ni + 1,
                text: (*line).to_owned(),
            });
        }
    }

    let mut folded = Vec::new();
    let mut ctx_run: Vec<DiffRow> = Vec::new();
    for row in raw {
        if matches!(row, DiffRow::Context { .. }) {
            ctx_run.push(row);
        } else {
            flush_ctx_run(&mut ctx_run, &mut folded);
            folded.push(row);
        }
    }
    flush_ctx_run(&mut ctx_run, &mut folded);
    folded
}

fn flush_ctx_run(run: &mut Vec<DiffRow>, out: &mut Vec<DiffRow>) {
    if run.len() > 6 {
        for r in run.iter().take(2) {
            out.push(r.clone());
        }
        out.push(DiffRow::Folded {
            count: run.len() - 4,
        });
        let start = run.len().saturating_sub(2);
        for r in run.iter().skip(start) {
            out.push(r.clone());
        }
    } else {
        out.append(run);
    }
    run.clear();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::BuiltinCardRegistry;
    use serde_json::json;
    use vf_gpui::scene::DrawCommand;
    use vf_gpui::text::CachedTextMeasurer;

    fn collect_texts(scene: &vf_gpui::scene::SceneFrame) -> Vec<String> {
        scene
            .commands
            .iter()
            .filter_map(|cmd| match cmd {
                DrawCommand::Text { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn renders_all_four_builtin_tool_cards_and_local_interactions() {
        let reg = BuiltinCardRegistry::new();
        let theme = ThemeTokenStore::from_embedded();
        let measurer = CachedTextMeasurer::new();

        let cases = [
            (
                "read",
                json!({
                    "path": "src/net.rs",
                    "language": "rust",
                    "start": 1,
                    "end": 120,
                    "total_lines": 342,
                    "content": "fn fetch() {}\n",
                    "truncated": true
                }),
                json!({"open": true}),
                "fn fetch() {}",
            ),
            (
                "edit",
                json!({
                    "path": "src/net.rs",
                    "language": "rust",
                    "before": "let x = 1;\n",
                    "after": "let x = 2;\n",
                    "added": 1,
                    "removed": 1
                }),
                json!({}),
                "+1",
            ),
            (
                "write",
                json!({
                    "path": "docs/retry.md",
                    "language": "markdown",
                    "created": true,
                    "bytes": 2100,
                    "before": "",
                    "after": "# Retry\n"
                }),
                json!({"open": true}),
                "created",
            ),
            (
                "bash",
                json!({
                    "command": "cargo test -p net",
                    "cwd": "/repo",
                    "exit_code": 0,
                    "ok": true,
                    "duration_ms": 1420,
                    "stdout": "14 passed",
                    "stderr": "",
                    "has_stderr": false,
                    "truncated": false,
                    "policy": "workspace-write"
                }),
                json!({"stream": "stdout"}),
                "14 passed",
            ),
        ];

        for (tool, doc, local, expected_text) in cases {
            let entry = reg.tool_card(tool);
            assert!(entry.is_some());
            let Some(entry) = entry else { continue };
            let mut scene = SceneBuilder::new(800.0, 600.0, 1.0);
            let mut actions = Vec::new();
            let mut env = ViewRenderEnv {
                instance_id: tool,
                origin: entry.origin,
                doc: &doc,
                local: &local,
                theme: &theme,
                mode: ThemeMode::Dark,
                measurer: &measurer,
                slot_height: 500.0,
                approval_open: false,
                popover_inert: false,
                action_sink: &mut actions,
            };
            let res = render_view_spec(
                &entry.spec,
                Rect::new(0.0, 0.0, 760.0, 480.0),
                &mut env,
                &mut scene,
            );
            assert!(res.is_ok(), "render failed for {tool}: {res:?}");
            let texts = collect_texts(&scene.finish());
            assert!(
                texts.iter().any(|t| t.contains(expected_text)),
                "{tool} output missing {expected_text}, got {texts:?}"
            );
        }
    }

    #[test]
    fn surface_hides_iframe_anchor_when_approval_open() {
        let spec: ViewSpec = serde_json::from_value(json!({
            "version": 1,
            "slot": {"slot": "sidebar_right"},
            "local": {},
            "root": {"kind": "surface", "surface_id": "preview", "entrypoint": "/plugins/openpencil/surfaces/index.html", "height": 240}
        }))
        .unwrap_or_else(|e| panic!("bad spec: {e}"));
        let theme = ThemeTokenStore::from_embedded();
        let measurer = CachedTextMeasurer::new();
        let doc = json!({});
        let local = json!({});
        let mut scene = SceneBuilder::new(400.0, 400.0, 1.0);
        let mut actions = Vec::new();
        let mut env = ViewRenderEnv {
            instance_id: "p1",
            origin: Origin::Project,
            doc: &doc,
            local: &local,
            theme: &theme,
            mode: ThemeMode::Light,
            measurer: &measurer,
            slot_height: 400.0,
            approval_open: true,
            popover_inert: false,
            action_sink: &mut actions,
        };
        assert!(
            render_view_spec(
                &spec,
                Rect::new(0.0, 40.0, 300.0, 300.0),
                &mut env,
                &mut scene
            )
            .is_ok()
        );
        let frame = scene.finish();
        assert_eq!(frame.dom_anchors.len(), 1);
        assert_eq!(frame.dom_anchors.first().map(|a| a.visible), Some(false));
    }

    #[test]
    fn scroll_error_rolls_back_clip_stack_and_action_sink() {
        let spec: ViewSpec = serde_json::from_value(json!({
            "version": 1,
            "slot": {"slot": "panel_bottom"},
            "local": {},
            "root": {
                "kind": "col",
                "children": [
                    {"kind": "button", "label": "Before", "action": {"kind": "copy", "text_expr": "\"ok\""}},
                    {"kind": "scroll", "max_height": 120, "child": {"kind": "text", "value": "${len($doc.missing)}"}}
                ]
            }
        }))
        .unwrap_or_else(|e| panic!("bad spec: {e}"));
        let theme = ThemeTokenStore::from_embedded();
        let measurer = CachedTextMeasurer::new();
        let doc = json!({});
        let local = json!({});
        let mut scene = SceneBuilder::new(500.0, 400.0, 1.0);
        let mut actions = Vec::new();
        let mut env = ViewRenderEnv {
            instance_id: "scroll-err",
            origin: Origin::Project,
            doc: &doc,
            local: &local,
            theme: &theme,
            mode: ThemeMode::Dark,
            measurer: &measurer,
            slot_height: 300.0,
            approval_open: false,
            popover_inert: false,
            action_sink: &mut actions,
        };
        let res = render_view_spec(
            &spec,
            Rect::new(0.0, 40.0, 400.0, 300.0),
            &mut env,
            &mut scene,
        );
        assert!(res.is_err());
        assert_eq!(scene.clip_depth(), 0);
        assert!(actions.is_empty());
        assert!(scene.finish().commands.is_empty());
    }

    #[test]
    fn unsafe_surface_entrypoint_returns_diagnostic_and_rolls_back() {
        let spec: ViewSpec = serde_json::from_value(json!({
            "version": 1,
            "slot": {"slot": "sidebar_right"},
            "local": {},
            "root": {"kind": "surface", "surface_id": "bad", "entrypoint": "javascript:alert(1)", "height": 200}
        }))
        .unwrap_or_else(|e| panic!("bad spec: {e}"));
        let theme = ThemeTokenStore::from_embedded();
        let measurer = CachedTextMeasurer::new();
        let doc = json!({});
        let local = json!({});
        let mut scene = SceneBuilder::new(400.0, 400.0, 1.0);
        let mut actions = Vec::new();
        let mut env = ViewRenderEnv {
            instance_id: "s-bad",
            origin: Origin::Project,
            doc: &doc,
            local: &local,
            theme: &theme,
            mode: ThemeMode::Dark,
            measurer: &measurer,
            slot_height: 300.0,
            approval_open: false,
            popover_inert: false,
            action_sink: &mut actions,
        };
        let res = render_view_spec(
            &spec,
            Rect::new(0.0, 40.0, 300.0, 200.0),
            &mut env,
            &mut scene,
        );
        assert!(matches!(res, Err(d) if d.code == "unsafe_surface_entrypoint"));
        assert!(scene.finish().dom_anchors.is_empty());
    }

    #[test]
    fn list_row_button_captures_item_context() {
        let spec: ViewSpec = serde_json::from_value(json!({
            "version": 1,
            "slot": {"slot": "panel_bottom"},
            "local": {},
            "root": {
                "kind": "list",
                "items_expr": "$doc.rows",
                "item_template": {
                    "kind": "button",
                    "label": "${$item.name}",
                    "action": {"kind": "copy", "text_expr": "$item.id"}
                }
            }
        }))
        .unwrap_or_else(|e| panic!("bad spec: {e}"));
        let theme = ThemeTokenStore::from_embedded();
        let measurer = CachedTextMeasurer::new();
        let doc = json!({"rows": [{"id": "row-42", "name": "Alpha"}]});
        let local = json!({});
        let mut scene = SceneBuilder::new(500.0, 400.0, 1.0);
        let mut actions = Vec::new();
        let mut env = ViewRenderEnv {
            instance_id: "list-1",
            origin: Origin::Project,
            doc: &doc,
            local: &local,
            theme: &theme,
            mode: ThemeMode::Dark,
            measurer: &measurer,
            slot_height: 300.0,
            approval_open: false,
            popover_inert: false,
            action_sink: &mut actions,
        };
        assert!(
            render_view_spec(
                &spec,
                Rect::new(0.0, 40.0, 400.0, 200.0),
                &mut env,
                &mut scene
            )
            .is_ok()
        );
        assert_eq!(actions.len(), 1);
        assert_eq!(
            actions
                .first()
                .and_then(|a| a.item.as_ref())
                .and_then(|v| v.get("id"))
                .and_then(Value::as_str),
            Some("row-42")
        );
    }

    #[test]
    fn bad_expression_returns_diagnostic_instead_of_panicking() {
        let spec: ViewSpec = serde_json::from_value(json!({
            "version": 1,
            "slot": {"slot": "render_tool", "name": "broken"},
            "local": {},
            "root": {"kind": "text", "value": "${$doc.missing.deep / 0}"}
        }))
        .unwrap_or_else(|e| panic!("bad spec: {e}"));
        let theme = ThemeTokenStore::from_embedded();
        let measurer = CachedTextMeasurer::new();
        let doc = json!({});
        let local = json!({});
        let mut scene = SceneBuilder::new(400.0, 200.0, 1.0);
        let mut actions = Vec::new();
        let mut env = ViewRenderEnv {
            instance_id: "bad",
            origin: Origin::Project,
            doc: &doc,
            local: &local,
            theme: &theme,
            mode: ThemeMode::Dark,
            measurer: &measurer,
            slot_height: 200.0,
            approval_open: false,
            popover_inert: false,
            action_sink: &mut actions,
        };
        let res = render_view_spec(
            &spec,
            Rect::new(0.0, 0.0, 300.0, 100.0),
            &mut env,
            &mut scene,
        );
        assert!(res.is_err());
    }
}
