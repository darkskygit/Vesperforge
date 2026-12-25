use std::{borrow::Cow, cell::RefCell, collections::{BTreeMap, BTreeSet, HashMap}, rc::Rc, sync::Arc};

use serde_json::{Value, json};
use vf_gpui::{anchor::DomAnchor, input::ControlMotion, layout::Rect, scene::{FontWeight, HitHoverStyle, IconId, LayerId, SceneBuilder, SceneFrame}, text::TextMeasurer, theme::ThemeMode};
use vf_harness_proto::{
    events::ServiceHealthView,
    expr::{EvalBudget, EvalContext, Expr, TemplateSegment, eval_parsed, parse_expr},
    view::{ButtonVariant, ChoiceOption, FooterDetail, ItemStatus, ListLayout, PickerTrigger, PluginView, SectionEmphasis, ViewSpec,
        SurfaceStyle, TagMode, ViewAction, ViewActionItem, ViewFooter, ViewNode, ViewNotice, compile_view_text, eval_compiled_view_text, image_aspect},
};

use crate::{
    app::VfWebApp,
    state::{ClientState, PluginRegistration},
    tokens::{HAIRLINE, PHONE_BREAKPOINT, Palette2026, RectExt, TypeRole},
    ui::{self, ButtonHit, ButtonKind, status::StatusDot, toggle::ControlSurface},
};

pub(crate) mod collection;
mod picker;
mod text;
mod stage;
pub(crate) use stage::{StageFrame, StagePress, StageState};
pub(crate) use picker::PickerState;
mod layout;

use crate::app::plugin_pages::{QueryPage, QueryPlan};

const VIEW_PROGRAM_CACHE_MAX: usize = 2048;

#[derive(Default)]
struct ViewProgramCache {
    exprs: HashMap<Box<str>, Option<Rc<Expr>>>,
    templates: HashMap<Box<str>, Option<Rc<[TemplateSegment]>>>,
}

thread_local! {
    static VIEW_PROGRAMS: RefCell<ViewProgramCache> = RefCell::new(ViewProgramCache::default());
}

fn eval_cached_text(src: &str, ctx: &EvalContext<'_>) -> Option<String> {
    if !src.contains(['{', '}', '\\']) && src.len() <= EvalBudget::default().max_string_len {
        return Some(src.to_owned());
    }
    let template = VIEW_PROGRAMS.with(|cell| {
        let mut cache = cell.borrow_mut();
        if let Some(cached) = cache.templates.get(src) { return cached.clone(); }
        if cache.templates.len() >= VIEW_PROGRAM_CACHE_MAX { cache.templates.clear(); }
        let compiled = compile_view_text(src).ok().map(Rc::from);
        cache.templates.insert(src.into(), compiled.clone());
        compiled
    })?;
    eval_compiled_view_text(&template, ctx)
}

fn eval_cached_expr(src: &str, ctx: &EvalContext<'_>) -> Value {
    let Some(expr) = VIEW_PROGRAMS.with(|cell| {
        let mut cache = cell.borrow_mut();
        if let Some(cached) = cache.exprs.get(src) { return cached.clone(); }
        if cache.exprs.len() >= VIEW_PROGRAM_CACHE_MAX { cache.exprs.clear(); }
        let compiled = parse_expr(src, &EvalBudget::default()).ok().map(Rc::new);
        cache.exprs.insert(src.into(), compiled.clone());
        compiled
    }) else { return Value::Null; };
    eval_parsed(&expr, ctx, &EvalBudget::default()).unwrap_or_default()
}

#[derive(Clone)]
pub(crate) struct ViewButtonAction {
    pub id: String,
    pub plugin_id: String,
    pub instance_id: String,
    pub action: ViewAction,
    pub doc: Arc<Value>,
    pub item: Option<Value>,
    pub value: Value,
    pub input: Option<InputKind>,
    pub on_change: Option<ViewAction>,
    pub keep_menu_open: bool,
    pub plugin_title: String,
    pub target_title: String,
    pub button_label: Option<String>,
    pub disabled: Option<String>,
}

#[derive(Clone)]
pub(crate) enum InputKind {
    Text { multiline: bool },
    Number { min: Option<f64>, max: Option<f64>, step: f64, track: Option<Rect>, clearable: bool, marks: Arc<[f64]> },
}

impl InputKind {
    pub(crate) fn number(&self, value: f64) -> Option<f64> {
        let Self::Number { min, max, step, .. } = self else { return None };
        if !value.is_finite() { return None; }
        let bounded = value.max(min.unwrap_or(f64::MIN)).min(max.unwrap_or(f64::MAX));
        let value = if let (Some(min), Some(max)) = (*min, *max) {
            (min + ((bounded - min) / step).round() * step).min(max)
        } else { bounded };
        Some(value)
    }

    pub(crate) fn at(&self, x: f32) -> Option<f64> {
        let Self::Number { min: Some(min), max: Some(max), track: Some(track), marks, .. } = self else { return None };
        let span = max - min;
        let value = min + span * f64::from(((x - track.x) / track.w).clamp(0.0, 1.0));
        let mark = marks.iter().copied().min_by(|a, b| (a - value).abs().total_cmp(&(b - value).abs()));
        mark.filter(|mark| (mark - value).abs() <= span * (6.0 / f64::from(track.w))).or_else(|| self.number(value))
    }
}

#[derive(Clone)]
pub(crate) struct LocalScroll {
    pub instance: String,
    pub key: String,
    pub before: [f32; 2],
    pub landed: Option<(bool, f32)>,
}

#[derive(Clone, Default)]
pub(crate) struct PageInteraction {
    pub stages: BTreeMap<String, StageState>,
    pub stage_press: Option<StagePress>,
    pub stage_focus: Option<String>,
    pub strip_offsets: BTreeMap<String, f32>,
    pub picker: Option<PickerState>,
    pub scroll_target: Option<(String, Option<u64>)>,
    pub local_scroll: Option<LocalScroll>,
    pub menu: Option<String>,
    pub menu_scroll: f32,
    pub menu_query: String,
    pub menu_search_focused: bool,
    pub sidebar_scroll: f32,
    pub inspector_width: Option<f32>,
    pub inspector_drag: Option<(f32, f32, f32, f32)>,
    pub drawer_closed: Option<Value>,
    pub drawer_offset: f32,
    pub category_offset: f32,
    pub detail_back: Option<f32>,
    pub query_focus: Option<String>,
    pub query_search: Option<String>,
    pub focus: Option<String>,
    pub edit: Option<(ViewButtonAction, String)>,
    pub edit_due: Option<u64>,
    pub edit_composing: bool,
    pub edit_synced: Option<String>,
    pub drag: Option<(ViewButtonAction, f64)>,
}

impl PageInteraction {
    pub(crate) fn escape(&mut self) -> bool {
        if self.edit.take().is_some() {
            self.edit_due = None;
            self.focus = None;
            return true;
        }
        if let Some(menu) = self.menu.take() {
            self.menu_search_focused = false;
            self.focus = Some(menu.find("/more/").map_or(menu.as_str(), |i| &menu[..i + 5]).to_owned());
            return true;
        }
        false
    }


    pub(crate) fn close_menu(&mut self) -> bool {
        self.menu_search_focused = false;
        self.menu.take().is_some()
    }
}

/// The main button of a page footer.
pub(crate) const PRIMARY_ACTION: &str = "footer/primary";

pub(crate) fn primary_run<'a>(spec: &'a ViewSpec, context: &EvalContext<'_>) -> Option<(&'a ViewNode, bool)> {
    let visible = |node: &ViewNode| node.when().is_none_or(|when| eval_cached_expr(when, context).as_bool() == Some(true));
    fn marked<'a>(node: &'a ViewNode, visible: &impl Fn(&ViewNode) -> bool) -> Option<&'a ViewNode> {
        if !visible(node) { return None; }
        match node {
            ViewNode::Button { primary: true, action: Some(ViewAction::Run { .. }), .. }
            | ViewNode::Button { variant: ButtonVariant::Primary, action: Some(ViewAction::Run { .. }), .. } => Some(node),
            ViewNode::Section { lead, actions, children, .. } =>
                lead.iter().map(Box::as_ref).chain(actions).chain(children).find_map(|node| marked(node, visible)),
            ViewNode::Field { control, .. } => marked(control, visible),
            ViewNode::Item { actions, .. } => actions.iter().find_map(|node| marked(node, visible)),
            ViewNode::Choice { footer_actions, .. } => footer_actions.iter().find_map(|node| marked(node, visible)),
            ViewNode::Picker { preview, .. } => preview.iter().find_map(|node| marked(node, visible)),
            _ => None,
        }
    }
    spec.footer.as_ref().map(|footer| footer.primary.as_ref())
        .filter(|node| visible(node) && matches!(node, ViewNode::Button { action: Some(ViewAction::Run { .. }), .. }))
        .map(|button| (button, true))
        .or_else(|| {
            spec.footer.iter().flat_map(|footer| footer.secondary.iter().chain(footer.issue_action.as_deref())).find_map(|node| marked(node, &visible))
                .or_else(|| spec.sidebar.iter().chain(&spec.sections).find_map(|node| marked(node, &visible)))
                .or_else(|| match &spec.layout {
                    vf_harness_proto::view::ViewLayout::StageRightInspector { stage_drawer, .. } => stage_drawer.as_deref().and_then(|node| marked(node, &visible)),
                    _ => None,
                }).map(|button| (button, false))
        })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PageRunPhase {
    Submitting,
    Running,
    Queued,
}

impl PageRunPhase {
    fn label(self) -> &'static str {
        match self {
            Self::Submitting => "Submitting",
            Self::Running => "Running",
            Self::Queued => "Queued",
        }
    }
}

#[derive(Default)]
pub(crate) struct PageFrame {
    pub stages: BTreeMap<String, StageFrame>,
    /// The IDs of the previous and next action of each stage. A stage that shows no single image has none.
    pub stage_steps: Vec<(String, [Option<String>; 2])>,
    pub strips: Vec<(String, Rect, f32, f32)>,
    pub picker_popup: Option<Rect>,
    pub picker_scroll: Option<(Rect, f32)>,
    pub picker_group_scroll: Option<(Rect, f32)>,
    pub picker_multiple: bool,
    pub scroll_target: Option<(f32, bool, bool)>,
    pub scroll_expand: Option<(String, String)>,
    pub actions: Vec<ViewButtonAction>,
    pub queries: Vec<QueryPlan>,
    pub inspector_resize: Option<(f32, f32, f32)>,
    pub drawer_key: Option<Value>,
    pub drawer_scroll: Option<(Rect, f32)>,
    pub category_scroll: Option<(Rect, f32, bool)>,
    pub batch_lists: BTreeSet<String>,
    pub inactive_batch_switches: BTreeMap<String, BTreeSet<String>>,
    pub drawer_open: bool,
    pub narrow_detail: bool,
    pub collection_viewports: BTreeMap<String, (Rect, f32, f32, Option<usize>, f32)>,

    pub busy: bool,
    pub choice_scroll: Option<(Rect, f32)>,
    pub live_choice: bool,
    pub sidebar_scroll: Option<(Rect, f32)>,
    pub footer: Option<Rect>,
    pub overflow: Option<ui::tabs::Overflow>,
    pub first_visible: Option<(String, f32)>,
    pub anchor_position: Option<f32>,
    pub receipts: bool,
    pub scroll_y: Option<f32>,
}

pub(crate) fn document(state: &ClientState, plugin: &str, view: &PluginView, param: Option<&str>) -> Value {
    let data = state.plugin_view_data.get(plugin).unwrap_or(&Value::Null);
    let global = state.plugin_registrations.get(plugin).is_some_and(|entry| entry.origin == vf_harness_proto::ext::Origin::UserGlobal);
    let mut doc = serde_json::Map::new();
    for (alias, source) in &view.data {
        let (kind, key) = source.split_once('.').unwrap_or((source, ""));
        let value = match kind {
            "state" => data["live_state"].get(key),
            "tasks" => data.get("active_tasks"),
            "records" => data["recent_records"].get(key),
            "receipts" if key == "media" => data.get("recent_media_receipts"),
            "receipts" => data.get("recent_receipts"),
            "docs" if global => key.strip_prefix("user.").and_then(|name| data["user_docs"].get(name)),
            "docs" => key.strip_prefix("workspace.").and_then(|name| data["workspace_docs"].get(name)),
            _ => None,
        };
        doc.insert(alias.clone(), value.cloned().unwrap_or(Value::Null));
    }
    if let Some((key, value)) = view.param.as_deref().zip(param) {
        doc.insert(key.to_owned(), json!(value));
    }
    Value::Object(doc)
}

pub(crate) fn instance(plugin: &str, view: &str, param: Option<&str>) -> String {
    format!("{plugin}/{view}/{}", param.unwrap_or_default())
}

fn is_tile_list(node: &ViewNode) -> bool {
    matches!(node, ViewNode::List { layout, .. } if layout.is_tiles())
}

fn is_canvas_filter(node: &ViewNode) -> bool {
    matches!(node, ViewNode::Input { .. })
        || matches!(node, ViewNode::Field { label, control, .. }
            if label.is_empty() && matches!(control.as_ref(), ViewNode::Input { .. }))
}

fn is_notice_only(node: &ViewNode) -> bool {
    match node {
        ViewNode::Notice { .. } => true,
        ViewNode::List { layout, template, templates, .. } if !layout.is_tiles() => {
            (template.is_some() || !templates.is_empty())
                && template.as_deref().is_none_or(|t| matches!(t, ViewNode::Notice { .. }))
                && templates.iter().all(|t| matches!(t, ViewNode::Notice { .. }))
        }
        _ => false,
    }
}

fn section_has_tiles(section: &ViewNode) -> bool {
    matches!(section, ViewNode::Section { children, .. }
        if children.iter().any(is_tile_list))
}

pub(crate) fn has_tiles(view: &PluginView) -> bool {
    view.spec.as_ref().is_some_and(|spec| spec.sections.iter().any(section_has_tiles))
}

#[derive(Clone)]
pub(crate) struct Page<'a> {
    pub state: &'a ClientState,
    pub global: bool,
    pub invokes_available: bool,
    pub compose_new_session: bool,
    pub interaction: &'a PageInteraction,
    pub plugin: &'a str,
    pub view: &'a PluginView,
    pub param: Option<&'a str>,
    pub offline: bool,
    pub offline_since_ms: Option<u64>,
    pub local_ms: u64,
    pub service: Option<ServiceHealthView>,
    pub stage: bool,
    pub anchor: Option<&'a str>,
    pub busy_action: Option<(&'a str, &'a str)>,
    pub run_action: Option<(&'a str, PageRunPhase)>,
    pub stop_target: Option<&'a str>,
    pub obscured: bool,
    pub coarse: bool,
    pub now_ms: u64,
}

/// The narrowest results column beside a form: two 120 px thumbnails, a 12 px gap and 24 px on each side.
const RESULTS_MIN_W: f32 = 300.0;
/// Each form width a split page can take, widest first, with the results width it must leave.
const SPLIT_RULES: [(f32, f32); 2] = [(420.0, 420.0), (360.0, RESULTS_MIN_W)];

/// The form column width when a page of this width splits into a form and its results, or `None` for one column.
fn split_form_width(page_w: f32) -> Option<f32> {
    SPLIT_RULES.into_iter().find(|(form, results)| page_w - form >= *results).map(|(form, _)| form)
}

struct CachedDoc {
    plugin_id: String, view_id: String, view_data: BTreeMap<String, String>, view_param: Option<String>,
    param: Option<String>, user_global: bool, split: bool, offline: bool, raw_data: Value, doc: Arc<Value>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PageScalarKey {
    flags: [bool; 9], body: [u32; 4], viewport: [u32; 3], layer: LayerId, scroll: u32,
    offline_since_ms: Option<u64>, local_minute: u64, mode: ThemeMode, measurement_revision: u64,
}

type InteractionSnap = (
    Option<String>, u32, String, bool, u32, Option<String>,
    Option<(String, String)>, bool, Option<(String, u64)>,
);

struct CachedPageScene {
    scalars: PageScalarKey, plugin_reg: Option<PluginRegistration>, service: Option<ServiceHealthView>,
    busy_action: Option<(String, String)>, run_action: Option<(String, PageRunPhase)>, stop_target: Option<String>,
    anchor: Option<String>, hovered_view_hit: Option<String>,
    active_view_motions: Vec<(String, ControlMotion)>, interaction: InteractionSnap, local_value: Value,
    doc: Arc<Value>, scene: SceneFrame, frame: PageFrame, max_scroll: f32,
}

pub(crate) struct PagePaint {
    doc: CachedDoc,
    paint: Option<CachedPageScene>,
}

fn is_view_hit(id: &str) -> bool {
    id.starts_with("view:") || id.starts_with("plugin:") || id.starts_with("ring0:retry_plugin")
}

fn interaction_matches(k: &InteractionSnap, i: &PageInteraction) -> bool {
    k.0 == i.menu && k.1 == i.menu_scroll.to_bits() && k.2 == i.menu_query && k.3 == i.menu_search_focused
        && k.4 == i.sidebar_scroll.to_bits() && k.5 == i.focus && k.7 == i.edit_composing
        && k.6.as_ref().map(|(id, t)| (id.as_str(), t.as_str())) == i.edit.as_ref().map(|(a, t)| (a.id.as_str(), t.as_str()))
        && k.8.as_ref().map(|(id, b)| (id.as_str(), *b)) == i.drag.as_ref().map(|(a, v)| (a.id.as_str(), v.to_bits()))
}

fn clone_page_frame(s: &PageFrame) -> PageFrame {
    PageFrame {
        stages: BTreeMap::new(), stage_steps: Vec::new(), strips: Vec::new(),
        picker_popup: None, picker_scroll: None, picker_group_scroll: None, picker_multiple: false,
        scroll_target: None, scroll_expand: None,
        queries: Vec::new(), collection_viewports: BTreeMap::new(),
        inspector_resize: None, drawer_key: None, drawer_scroll: None, category_scroll: None,
        batch_lists: BTreeSet::new(), inactive_batch_switches: BTreeMap::new(), drawer_open: false, narrow_detail: false,
        actions: s.actions.clone(), busy: s.busy, choice_scroll: s.choice_scroll, live_choice: s.live_choice,
        sidebar_scroll: s.sidebar_scroll, footer: s.footer, overflow: None,
        first_visible: s.first_visible.clone(), anchor_position: s.anchor_position, receipts: s.receipts, scroll_y: s.scroll_y,
    }
}

impl PagePaint {
    pub(crate) fn viewport(&self, plugin: &str, view: &str, param: Option<&str>) -> Option<&Value> {
        (self.doc.plugin_id == plugin && self.doc.view_id == view && self.doc.param.as_deref() == param)
            .then(|| &self.doc.doc["viewport"])
    }
}

fn replay_scene(scene: &mut SceneBuilder, baked: &SceneFrame) {
    let prev = scene.layer();
    if !baked.commands.is_empty() { scene.set_layer(LayerId::Content); scene.replay_draws(&baked.commands); }
    if !baked.overlay.is_empty() { scene.set_layer(LayerId::Overlay); scene.replay_draws(&baked.overlay); }
    scene.set_layer(prev);
    let base = scene.hit_count();
    for hit in &baked.hit_regions { scene.set_hit_hover(&hit.id, HitHoverStyle::None); scene.push_hit(hit.clone()); }
    for ctx in &baked.context_regions { scene.push_context(ctx.rect, ctx.kind, ctx.payload.clone(), base + ctx.z); }
    for anchor in &baked.dom_anchors { scene.push_anchor(anchor.clone()); }
    for (id, tip) in &baked.tooltips { scene.tooltip(id.clone(), tip.label.clone(), tip.keycap.as_deref()); }
}

impl Page<'_> {
    /// Draws the page and returns its offset and the largest offset. A page or sidebar offset past the end, or a moved
    /// anchor, is known only after a draw, so the page then draws again in the same frame.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_settled(&self, scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
        body: Rect, old: f32, plates: &mut ui::surface::Plates, frame: &mut PageFrame, app: &VfWebApp) -> (f32, f32) {
        let (checkpoint, old_plates) = (scene.checkpoint(), plates.clone());
        let mut max = self.render_cached(scene, pal, measure, body, old, plates, frame, app);
        let correction = app.plugin_views.anchor.as_ref().zip(frame.anchor_position).map_or(0.0, |((_, old), new)| new - old);
        let scroll = (old + correction).clamp(0.0, max);
        let old_side = self.interaction.sidebar_scroll;
        let side = frame.sidebar_scroll.map_or(old_side, |(_, max)| old_side.min(max));
        if (scroll - old).abs() > 0.001 || side < old_side {
            scene.rollback(checkpoint);
            *plates = old_plates;
            *frame = PageFrame::default();
            let interaction = PageInteraction { sidebar_scroll: side, ..self.interaction.clone() };
            max = Page { interaction: &interaction, ..self.clone() }.render_cached(scene, pal, measure, body, scroll, plates, frame, app);
            // The scroll correction for content that moved starts from the offset before the limit.
            for plan in &mut frame.queries {
                if let Some((_, drawn, _)) = &mut plan.scroll_anchor { *drawn = if plan.sidebar { old_side } else { old }; }
            }
        }
        (scroll, max)
    }

    pub(crate) fn render_cached(&self, scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
        body: Rect, scroll: f32, plates: &mut ui::surface::Plates, frame: &mut PageFrame, app: &VfWebApp) -> f32 {
        let Some(spec) = self.view.spec.as_ref().filter(|_| self.view.entrypoint.is_none()) else {
            return self.render(scene, pal, measure, body, scroll, plates, frame);
        };
        let split = split_form_width(body.w).filter(|_| !spec.sidebar.is_empty()).is_some();
        let offline = self.invokes_disabled();
        let raw_data = self.state.plugin_view_data.get(self.plugin).unwrap_or(&Value::Null);
        let reg = self.state.plugin_registrations.get(self.plugin);
        let user_global = reg.is_some_and(|e| e.origin == vf_harness_proto::ext::Origin::UserGlobal);
        let mut slot = app.page_paint.borrow_mut();
        let doc = if let Some(c) = slot.as_ref().filter(|c| {
            c.doc.plugin_id == self.plugin && c.doc.view_id == self.view.id && c.doc.param.as_deref() == self.param
                && c.doc.user_global == user_global && c.doc.split == split && c.doc.offline == offline
                && c.doc.view_param == self.view.param && c.doc.view_data == self.view.data && &c.doc.raw_data == raw_data
        }) { Arc::clone(&c.doc.doc) } else {
            let mut built = document(self.state, self.plugin, self.view, self.param);
            built["viewport"] = json!({"split": split, "offline": offline});
            let built = Arc::new(built);
            *slot = Some(PagePaint {
                doc: CachedDoc {
                    plugin_id: self.plugin.to_owned(), view_id: self.view.id.clone(), view_data: self.view.data.clone(),
                    view_param: self.view.param.clone(), param: self.param.map(str::to_owned),
                    user_global, split, offline, raw_data: raw_data.clone(), doc: Arc::clone(&built),
                },
                paint: None,
            });
            built
        };
        let mut page = self.clone();
        if page.global {
            let instance = instance(page.plugin, &page.view.id, page.param);
            if let Some((action, phase, target)) = app.global_task_action(&instance, Some(&doc)) {
                page.run_action = Some((action, phase));
                page.stop_target = Some(target);
            }
        }
        if (matches!(self.service, Some(ServiceHealthView::Starting)) && !self.offline)
            || !matches!(spec.layout, vf_harness_proto::view::ViewLayout::Default)
            || self.interaction.scroll_target.is_some() || self.interaction.picker.is_some() || !app.plugin_views.queries.is_empty()
            || !self.interaction.stages.is_empty()
            || app.force_full_frame || self.interaction.menu.is_some() || scene.clip_depth() != 0
        {
            if let Some(entry) = slot.as_mut() { entry.paint = None; }
            return page.render_with_doc(scene, pal, measure, body, scroll, plates, frame, Some(doc), Some(&app.plugin_views.queries));
        }
        let local = self.state.local_states.get(&instance(self.plugin, &self.view.id, self.param)).unwrap_or(&Value::Null);
        let motion = app.control_motion();
        let hovered = app.hovered_hit_id.as_deref().filter(|id| is_view_hit(id));
        let scalars = PageScalarKey {
            flags: [self.global, self.invokes_available, self.compose_new_session, self.state.safe_mode,
                self.state.is_read_only_member(), self.offline, self.stage, self.obscured, self.coarse],
            body: [body.x.to_bits(), body.y.to_bits(), body.w.to_bits(), body.h.to_bits()],
            viewport: [scene.viewport_width().to_bits(), scene.viewport_height().to_bits(), scene.dpr().to_bits()],
            layer: scene.layer(), scroll: scroll.to_bits(), offline_since_ms: self.offline_since_ms,
            local_minute: self.local_ms / 60_000, mode: app.mode, measurement_revision: measure.measurement_revision(),
        };
        if let Some(c) = slot.as_ref().and_then(|e| e.paint.as_ref()).filter(|c| {
            Arc::ptr_eq(&c.doc, &doc) && c.scalars == scalars && c.plugin_reg.as_ref() == reg
                && c.service == self.service && interaction_matches(&c.interaction, self.interaction)
                && c.busy_action.as_ref().map(|(a, b)| (a.as_str(), b.as_str())) == self.busy_action
                && c.run_action.as_ref().map(|(a, p)| (a.as_str(), *p)) == page.run_action
                && c.stop_target.as_deref() == page.stop_target
                && c.anchor.as_deref() == self.anchor && c.hovered_view_hit.as_deref() == hovered
                && &c.local_value == local && c.active_view_motions.iter().map(|(id, m)| (id.as_str(), *m))
                    .eq(motion.iter().filter(|(id, _)| is_view_hit(id)).map(|(id, m)| (id.as_str(), *m)))
        }) {
            replay_scene(scene, &c.scene);
            *frame = clone_page_frame(&c.frame);
            return c.max_scroll;
        }
        let mut sub = SceneBuilder::new(scene.viewport_width(), scene.viewport_height(), scene.dpr());
        sub.set_layer(scalars.layer);
        sub.set_host_geometry(scene.host_geometry());
        let active_view_motions: Vec<_> = motion.iter().filter(|(id, _)| is_view_hit(id)).map(|(id, m)| (id.clone(), *m)).collect();
        sub.set_interaction(motion);
        sub.set_palette_hover(pal.hover, pal.sel);
        let max_scroll = page.render_with_doc(&mut sub, pal, measure, body, scroll, plates, frame, Some(Arc::clone(&doc)), Some(&app.plugin_views.queries));
        let baked = sub.finish();
        replay_scene(scene, &baked);
        if let Some(entry) = slot.as_mut() {
            let i = self.interaction;
            entry.paint = (!frame.busy && frame.queries.is_empty() && frame.stages.is_empty()).then(|| CachedPageScene {
                scalars, plugin_reg: reg.cloned(), service: self.service.clone(),
                hovered_view_hit: hovered.map(str::to_owned),
                busy_action: self.busy_action.map(|(a, b)| (a.to_owned(), b.to_owned())),
                run_action: page.run_action.map(|(a, p)| (a.to_owned(), p)), stop_target: page.stop_target.map(str::to_owned),
                anchor: self.anchor.map(str::to_owned), active_view_motions, local_value: local.clone(),
                interaction: (i.menu.clone(), i.menu_scroll.to_bits(), i.menu_query.clone(), i.menu_search_focused,
                    i.sidebar_scroll.to_bits(), i.focus.clone(), i.edit.as_ref().map(|(a, t)| (a.id.clone(), t.clone())),
                    i.edit_composing, i.drag.as_ref().map(|(a, v)| (a.id.clone(), v.to_bits()))),
                doc, scene: baked, frame: clone_page_frame(frame), max_scroll,
            });
        }
        max_scroll
    }

    pub(crate) fn render(&self, scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
        body: Rect, scroll: f32, plates: &mut ui::surface::Plates, frame: &mut PageFrame) -> f32 {
        self.render_with_doc(scene, pal, measure, body, scroll, plates, frame, None, None)
    }

    fn render_with_doc(&self, scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
        body: Rect, scroll: f32, plates: &mut ui::surface::Plates, frame: &mut PageFrame,
        cached_doc: Option<Arc<Value>>, queries: Option<&BTreeMap<String, QueryPage>>) -> f32 {
        let mut body = body;
        if self.offline || self.service.as_ref().is_some_and(|health| *health != ServiceHealthView::Running) {
            let notice_h = body.h.min(28.0);
            self.notice(scene, pal, measure, Rect { h: notice_h, ..body }, frame);
            body.y += notice_h;
            body.h -= notice_h;
        }
        if let Some(path) = &self.view.entrypoint {
            if !self.global && self.state.session.is_some() {
                let url = format!("/plugins/{}/{}", self.plugin, path);
                scene.push_anchor(DomAnchor::surface(
                    format!("{}/{}", self.plugin, self.view.id), &self.view.id, url, body, self.obscured,
                ));
            }
            return 0.0;
        }
        let Some(spec) = &self.view.spec else { return 0.0 };
        let instance_id = instance(self.plugin, &self.view.id, self.param);
        let local = self.state.local_states.get(&instance_id).unwrap_or(&Value::Null);
        let form_w = split_form_width(body.w).filter(|_| !spec.sidebar.is_empty());
        let split = form_w.is_some();
        let offline = self.invokes_disabled();
        let doc = cached_doc.unwrap_or_else(|| {
            let mut doc = document(self.state, self.plugin, self.view, self.param);
            doc["viewport"] = json!({"split": split, "offline": offline});
            Arc::new(doc)
        });
        let context = EvalContext { doc: &doc, local, item: None };
        let title = self.view.resolved_title(&context).into_owned();
        let primary_run = self.global.then(|| primary_run(spec, &context)).flatten();
        let stop_payload = self.stop_target.map(|target| json!([instance_id, target]).to_string());
        let plugin_title = self.state.plugin_registrations.get(self.plugin).map_or(self.plugin, |plugin| plugin.title());
        frame.receipts = self.view.data.values().any(|source| source == "receipts");
        let mut draw = Draw {
            scene, pal, measure, plates, frame, page: self, doc, local, instance: instance_id, body, page_body: body, menu: None,
            in_scroll_column: false, canvas: false, queries, picker: None, collection_row: None, query_sidebar: false, query_scroll: None, compact_stage: false, solo_stage: false,
            title, item_title: None, plugin_title, primary_run, stop_payload, stop_drawn: false,
        };
        if !matches!(spec.layout, vf_harness_proto::view::ViewLayout::Default) {
            return draw.layout(spec, body, scroll);
        }
        let mut sidebar = Rect { w: form_w.unwrap_or(body.w), ..body };
        let footer = spec.footer.as_ref().map(|footer| {
            let height = sidebar.h.min(draw.footer_height(footer, sidebar.w, 56.0));
            sidebar.h -= height;
            (footer, Rect { y: sidebar.bottom(), h: height, ..sidebar })
        });
        let mut results = if split { body } else { sidebar };
        let mut y = body.y + 16.0 - scroll;
        draw.query_scroll = Some((scroll, results.y));
        if split {
            let side_scroll = self.interaction.sidebar_scroll;
            draw.query_sidebar = true;
            draw.query_scroll = Some((side_scroll, sidebar.y));
            let side_y = draw.column(&spec.sidebar, sidebar, sidebar.y + 16.0 - side_scroll, "side", false);
            draw.query_sidebar = false;
            draw.query_scroll = Some((scroll, results.y));
            draw.frame.sidebar_scroll = Some((sidebar, (side_y + side_scroll - sidebar.bottom()).max(0.0)));
            results.x += sidebar.w;
            results.w -= sidebar.w;
            ui::row::workbench_divider(draw.scene, pal, results);
        } else if !spec.sidebar.is_empty() {
            y = draw.column(&spec.sidebar, sidebar, y, "side", false);
        }
        draw.canvas = self.stage && draw.is_canvas(&spec.sections);
        if draw.canvas {
            let top = if split || spec.sidebar.is_empty() { results.y } else {
                y.clamp(results.y, results.bottom())
            };
            ui::row::workbench_canvas(draw.scene, pal, Rect { y: top, h: results.bottom() - top, ..results });
        }
        y = draw.column(&spec.sections, results, y, "s", self.stage);
        if self.view.data.iter().any(|(alias, source)| source.starts_with("records.")
            && draw.doc[alias].as_array().is_some_and(|records| records.len() == 64)) {
            draw.scene.push_clip(results);
            ui::row::section_header(draw.scene, pal,
                Rect::new(results.x + 16.0, y, (results.w - 32.0).max(1.0), 24.0), "Showing the latest 64");
            draw.scene.pop_clip();
            y += 28.0;
        }
        if let Some((footer, rect)) = footer {
            draw.body = Rect { h: sidebar.h + rect.h, ..sidebar };
            draw.frame.footer = Some(rect);
            draw.footer(footer, rect);
        }
        while let Some(menu) = draw.menu.take() {
            draw.choice_menu(menu);
        }
        if let Some(picker) = draw.picker.take() { draw.picker_overlay(picker); }
        (y + scroll - results.bottom()).max(0.0)
    }

    fn invokes_disabled(&self) -> bool {
        !self.invokes_available || self.offline || self.service.as_ref().is_some_and(|health| *health != ServiceHealthView::Running)
            || self.state.is_read_only_member()
    }

    fn notice(&self, scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer, rect: Rect, frame: &mut PageFrame) {
        let since = || {
            let Some(ts) = self.offline_since_ms else {
                return if !self.offline && self.service == Some(ServiceHealthView::Stopped) { "Not running" }
                    else { "Not updating" }.into();
            };
            let clock = ui::text::format_clock(ts);
            let time = if self.local_ms / 86_400_000 == ts / 86_400_000 { clock }
                else { format!("{}, {clock}", crate::tokens::format_month_day(ts)) };
            format!("Not updating since {time}")
        };
        let crash = |n| if n == 1 { "1 crash".into() } else { format!("{n} crashes") };
        let (left, right, dot) = match (&self.service, self.offline) {
            (Some(ServiceHealthView::Quarantined { crash_count, .. }), _) => (if self.offline { since() } else { String::new() },
                format!("isolated after {crash_count} service crashes"), Some(StatusDot::Failed)),
            (Some(ServiceHealthView::Restarting { crash_count, .. }), _) => (since(),
                format!("restarting after {}", crash(*crash_count)), Some(StatusDot::Attention)),
            (Some(ServiceHealthView::Starting), false) => {
                frame.busy = true;
                ("Starting service".into(), String::new(), Some(StatusDot::Busy((self.now_ms % 1000) as f32 * 0.36)))
            }
            _ => (since(), String::new(), None),
        };
        let reset = matches!(self.service, Some(ServiceHealthView::Quarantined { .. })).then(|| {
            self.state.plugin_registrations.get(self.plugin).map(|plugin| json!({"plugin_id": self.plugin, "content_hash": plugin.content_hash}).to_string())
        }).flatten();
        ui::row::plugin_notice(scene, pal, measure, rect, &left, &right, dot, reset.as_deref());
    }
}

struct ChoiceRow {
    label: String,
    badge: Option<String>,
    key: String,
    selected: bool,
    option: Option<String>,
}

struct ChoiceMenu {
    rect: Rect,
    id: String,
    rows: Vec<ChoiceRow>,
    action: ViewAction,
    value: Value,
    multiple: bool,
    clearable: bool,
    enabled: bool,
    footer: Vec<(String, ViewNode)>,
    item: Option<Value>,
    search: bool,
    controls: Vec<(String, ViewNode)>,
}

fn choice_value(value: &Value, option: Option<&str>, multiple: bool, clearable: bool) -> Value {
    let Some(option) = option else { return Value::Null; };
    if !multiple { return json!(option); }
    let mut next = value.as_array().cloned().unwrap_or_default();
    if let Some(index) = next.iter().position(|value| value == option) {
        next.remove(index);
    } else {
        next.push(json!(option));
    }
    if clearable && next.is_empty() { Value::Null } else { Value::Array(next) }
}

fn choice_selected(value: &Value, option: &str) -> bool {
    value.as_str() == Some(option) || value.as_array().is_some_and(|values| values.iter().any(|v| v == option))
}

fn scroll_hit_visible(touch: bool, body: Rect, raw: Rect) -> bool {
    !touch || raw.h < 44.0 || raw.intersect(body).h >= 44.0
}

#[derive(Clone, Copy, Default)]
struct RowMetrics {
    label: f32,
    options: bool,
    caption: f32,
    has_fields: bool,
}

/// The space between two fields on touch, which keeps their controls apart.
const TOUCH_FIELD_GAP: f32 = 8.0;

#[derive(Clone, Copy)]
enum ControlPlacement {
    Default,
    Inactive,
    Field { options: Option<Rect> },
    Inline,
    Lead,
    LeadModified,
    Menu,
    Notice,
    PairedNumber,
    Tile { selected: bool, enabled: bool },
}

const NUMBER_WIDTH: f32 = 72.0;
const READOUT_WIDTH: f32 = 40.0;
const READOUT_MAX_WIDTH: f32 = 56.0;
/// A 72 px track and its insets.
const MARKED_TRACK_WIDTH: f32 = 82.0;
/// A row title keeps this much room before the controls move to their own row.
const ITEM_TITLE_WIDTH: f32 = 120.0;

fn image_ratio(item: &Value) -> Option<f32> {
    let (width, height) = item["width"].as_f64().zip(item["height"].as_f64())?;
    let ratio = (width / height) as f32;
    (width > 0.0 && height > 0.0 && ratio.is_finite() && ratio > 0.0).then_some(ratio)
}

/// A tile's declared aspect and the ratio it draws at: the declared aspect, else the
/// image's own ratio clamped to 2:3 through 3:2.
fn tile_fit(row: &ViewNode, item: &Value) -> (Option<f32>, f32, f32) {
    let aspect = match row {
        ViewNode::Item { aspect, .. } => aspect.as_deref().and_then(image_aspect),
        _ => None,
    };
    let native = image_ratio(item).unwrap_or(1.0);
    (aspect, native, aspect.unwrap_or_else(|| native.clamp(2.0 / 3.0, 3.0 / 2.0)))
}

fn attachment_ratio(value: &Value, hash: &str) -> Option<f32> {
    match value {
        Value::Object(fields) => {
            if fields.get("blob_hash").and_then(Value::as_str) == Some(hash)
                && let Some(ratio) = image_ratio(value)
            {
                return Some(ratio);
            }
            fields.values().find_map(|child| attachment_ratio(child, hash))
        }
        Value::Array(items) => items.iter().find_map(|child| attachment_ratio(child, hash)),
        _ => None,
    }
}

fn list_templates(node: &ViewNode) -> Option<impl Iterator<Item = &ViewNode> + Clone> {
    let ViewNode::List { template, templates, .. } = node else { return None };
    Some(templates.iter().chain(template.as_deref()))
}

/// A list of read-only captions, where notices may sit between the rows. Its captions join the label column
/// of the section around it.
fn caption_list(node: &ViewNode) -> bool {
    list_templates(node).is_some_and(|rows| {
        rows.clone().all(|row| matches!(row, ViewNode::Caption { .. } | ViewNode::Notice(_)))
            && rows.into_iter().any(|row| matches!(row, ViewNode::Caption { .. }))
    })
}

fn caption_row_height(touch: bool, actionable: bool) -> f32 {
    match (touch, actionable) {
        (false, _) => 24.0,
        (true, false) => 28.0,
        (true, true) => 44.0,
    }
}

fn text_block(node: &ViewNode) -> bool {
    matches!(node, ViewNode::Text { .. } | ViewNode::SegmentedText { .. })
        || list_templates(node).is_some_and(|mut rows| rows.all(|row| matches!(row, ViewNode::Text { .. })))
}

fn number_slider(min: Option<f64>, max: Option<f64>, step: Option<f64>) -> Option<(f64, f64)> {
    min.zip(max).filter(|&(lo, hi)| {
        let stride = step.filter(|step| step.is_finite() && *step > 0.0).unwrap_or(1.0);
        // A short, explicitly integral range works as a numeric stepper.
        let discrete = step == Some(1.0) && lo.fract() == 0.0 && hi.fract() == 0.0 && hi - lo < 16.0;
        hi > lo && (hi - lo) / stride <= 200.0 && !discrete
    })
}

/// Formats a number with the decimals of its step. A value between two steps keeps its own digits.
fn step_text(n: f64, step: f64) -> String {
    let decimals = step.to_string().split_once('.').map_or(0, |(_, digits)| digits.len());
    let text = format!("{:.decimals$}", n + 0.0);
    if text.parse::<f64>().is_ok_and(|shown| (shown - n).abs() < 1e-9) { text } else { n.to_string() }
}

fn icon_button(node: &ViewNode) -> bool {
    matches!(node, ViewNode::Button { icon: Some(_), .. }) || close_button(node)
}

fn close_button(node: &ViewNode) -> bool {
    matches!(node, ViewNode::Button { icon, label, .. } if icon.as_deref().unwrap_or(label) == if icon.is_some() { "x" } else { "×" })
}

/// An item number that draws as a slider instead of a named box.
fn inline_slider(node: &ViewNode) -> bool {
    matches!(node, ViewNode::Number { min, max, step, unit, inline, .. }
        if (*inline || unit.is_none()) && number_slider(*min, *max, *step).is_some())
}

/// A plugin row value that reads as a clock, fraction, percent or decimal (`02:18`, `3/5`, `60%`)
/// changes in place or aligns by digit, so it uses monospace. Words and plain counts use sans.
fn item_value_metrics(value: &str) -> vf_gpui::text::TypeMetrics {
    let reading = value.chars().any(|c| c.is_ascii_digit())
        && !value.chars().any(char::is_alphabetic)
        && value.contains([':', '/', '%', '.']);
    if reading { TypeRole::mono_meta() } else { TypeRole::Meta.metrics() }
}

fn icon_named(name: &str) -> Option<IconId> {
    IconId::ALL.iter().copied().find(|icon| icon.as_str() == name)
}

struct Draw<'a, 'b> {
    scene: &'a mut SceneBuilder,
    pal: &'a Palette2026,
    measure: &'a dyn TextMeasurer,
    plates: &'a mut ui::surface::Plates,
    frame: &'a mut PageFrame,
    page: &'a Page<'b>,
    doc: Arc<Value>,
    local: &'a Value,
    instance: String,
    body: Rect,
    /// The whole page below its notice. A menu opens inside it, past the column that holds the control.
    page_body: Rect,
    in_scroll_column: bool,
    canvas: bool,
    menu: Option<ChoiceMenu>,
    picker: Option<picker::Picker>,
    title: String,
    item_title: Option<String>,
    plugin_title: &'a str,
    primary_run: Option<(&'b ViewNode, bool)>,
    stop_drawn: bool,
    stop_payload: Option<String>,
    queries: Option<&'a BTreeMap<String, QueryPage>>,
    collection_row: Option<bool>,
    query_sidebar: bool,
    query_scroll: Option<(f32, f32)>,
    compact_stage: bool,
    solo_stage: bool,
}

impl Draw<'_, '_> {
    fn context<'v>(&'v self, item: Option<&'v Value>) -> EvalContext<'v> {
        EvalContext { doc: &self.doc, local: self.local, item }
    }

    fn text(&self, src: &str, item: Option<&Value>) -> String {
        eval_cached_text(src, &self.context(item)).unwrap_or_default()
    }

    fn value(&self, src: &str, item: Option<&Value>) -> Value {
        eval_cached_expr(src, &self.context(item))
    }

    fn bind(&mut self, id: &str, action: &ViewAction, item: Option<&Value>, value: Value, input: Option<InputKind>) -> bool {
        // The host queues the tasks of a global page, so a run there blocks only itself and the primary button.
        let running = self.page.run_action.is_some_and(|(running, _)|
            !self.page.global || id == PRIMARY_ACTION || running == id);
        if matches!(action, ViewAction::Run { .. }) && (running
            || self.page.offline || self.page.state.safe_mode || !self.page.invokes_available
            || self.page.service.as_ref().is_some_and(|health| *health != ServiceHealthView::Running))
        {
            return false;
        }
        if action.is_invoke() {
            let editing = input.is_some() && self.page.interaction.edit.as_ref().is_some_and(|(act, _)| act.id == id);
            let busy = self.busy(id);
            if self.page.invokes_disabled() || input.is_none() && self.page.busy_action.is_some() || busy && !editing {
                return false;
            }
        }
        self.frame.actions.push(ViewButtonAction {
            id: id.to_owned(), plugin_id: self.page.plugin.to_owned(), instance_id: self.instance.clone(),
            action: action.clone(), doc: self.doc.clone(), item: item.cloned(), value, input,
            plugin_title: self.plugin_title.into(), target_title: self.item_title.as_ref().unwrap_or(&self.title).clone(),
            button_label: None, disabled: None, on_change: None, keep_menu_open: false,
        });
        true
    }

    fn busy(&mut self, id: &str) -> bool {
        let busy = self.page.busy_action == Some((self.instance.as_str(), id));
        self.frame.busy |= busy;
        busy
    }

    fn visible(&self, node: &ViewNode, item: Option<&Value>) -> bool {
        self.test(node.when(), item, true) && !matches!(node, ViewNode::Button { action: None, menu_actions, .. }
            if !self.has_menu(menu_actions, item))
    }

    fn has_menu(&self, actions: &[ViewActionItem], item: Option<&Value>) -> bool {
        actions.iter().any(|entry| self.test(entry.when.as_deref(), item, true))
    }

    /// A button that only opens its menu: it has no action of its own, or its icon already says more.
    fn menu_only(&self, node: &ViewNode, item: Option<&Value>) -> bool {
        matches!(node, ViewNode::Button { action, icon, menu_actions, .. }
            if (action.is_none() || icon.as_deref() == Some("more")) && self.has_menu(menu_actions, item))
    }

    /// The width of a ghost button that shows all of `label`.
    fn ghost_width(&self, label: &str) -> f32 {
        ui::button::ButtonSpec::new(ButtonKind::Ghost.style(), label).width(self.measure).ceil() + 1.0
    }

    /// The width of the box beside a slider or an inline number, wide enough for its bounds and value.
    fn readout_width(&self, node: &ViewNode, item: Option<&Value>, inset: f32) -> f32 {
        let ViewNode::Number { value, min, max, step, unit, inline, .. } = node else { return 0.0 };
        let step = step.unwrap_or(1.0);
        let unit = unit.as_deref().filter(|_| *inline).map_or(String::new(), |unit| format!(" {}", self.text(unit, item)));
        let tm = ui::input::readout_metrics();
        let width = [*min, *max, self.value(value, item).as_f64()].into_iter().flatten()
            .map(|n| self.measure.measure_width(&format!("{}{unit}", step_text(n, step)), tm.size, tm.mono, FontWeight::Regular))
            .fold(0.0, f32::max);
        (width + inset).ceil().clamp(crate::tokens::pointer_size(READOUT_WIDTH, self.touch()), READOUT_MAX_WIDTH)
    }

    fn test(&self, binding: Option<&str>, item: Option<&Value>, default: bool) -> bool {
        binding.map_or(default, |expr| self.value(expr, item).as_bool() == Some(true))
    }

    fn touch(&self) -> bool {
        self.page.coarse
    }

    fn is_canvas(&self, nodes: &[ViewNode]) -> bool {
        let mut content = false;
        for node in nodes.iter().filter(|node| self.visible(node, None)) {
            let children = if let ViewNode::Section { children, .. } = node { children.as_slice() }
                else { std::slice::from_ref(node) };
            for child in children.iter().filter(|child| self.visible(child, None)) {
                if is_notice_only(child) || is_canvas_filter(child) { continue; }
                if !is_tile_list(child) && !matches!(child, ViewNode::Image { .. }) { return false; }
                content = true;
            }
        }
        content
    }

    fn column(&mut self, nodes: &[ViewNode], rect: Rect, mut y: f32, prefix: &str, center: bool) -> f32 {
        let old_body = std::mem::replace(&mut self.body, rect);
        self.in_scroll_column = true;
        let pad = if self.canvas { 24.0 } else { 16.0 };
        let full = (rect.w - 2.0 * pad).max(1.0);
        let wide = self.canvas || nodes.iter().any(section_has_tiles);
        let w = if center && !wide { full.min(crate::tokens::PROSE_MAX_W) } else { full };
        let x = rect.x + pad + (full - w) * 0.5;
        let touch = self.touch();
        let row_h = if touch { 44.0 } else { 32.0 };
        let row = Rect::new(x, y, w, row_h);
        let metrics = self.row_metrics(row, false, nodes.iter().filter(|node| self.visible(node, None)).map(|node| (node, None)));
        let column_has_fields = nodes.iter().enumerate().any(|(i, node)| {
            let ViewNode::Section { children, collapsible, open, .. } = node else { return false };
            self.visible(node, None)
                && (!collapsible || self.local[&format!("{prefix}{i}")].as_bool().unwrap_or(*open))
                && children.iter().any(|child| matches!(child, ViewNode::Field { label, .. }
                    if self.visible(child, None) && !self.text(label, None).is_empty()))
        });
        let mut section_seen = false;
        let shared_captions = if prefix == "side" { self.shared_caption_columns(nodes, row) } else { vec![None; nodes.len()] };
        self.scene.push_clip(rect);
        for (i, node) in nodes.iter().enumerate() {
            if !self.visible(node, None) { continue; }
            let id = format!("{prefix}{i}");
            if let ViewNode::Section { title, actions: node_actions, children, collapsible, summary, summary_segments, modified, open,
                lead, emphasis, surface, .. } = node
            {
                let title = title.as_deref().map_or(String::new(), |s| self.text(s, None));
                let closed = *collapsible && !self.local[&id].as_bool().unwrap_or(*open);
                let lead = lead.as_deref().filter(|node| self.visible(node, None));
                let mut actions: Vec<_> = node_actions.iter().enumerate().filter(|(_, action)| self.visible(action, None)).collect();
                let shown: Vec<_> = children.iter().enumerate().filter(|(_, child)| self.visible(child, None)).collect();
                let parts = collapsible.then(|| summary_segments.as_deref().map(|expr| self.value(expr, None))).flatten();
                let summary = summary.as_deref().filter(|_| parts.is_none()).map_or(String::new(), |s| self.text(s, None));
                if closed && let Some((target, None)) = &self.page.interaction.scroll_target
                    && shown.iter().any(|(_, node)| node.anchor_id().is_some_and(|id| self.text(id, None) == *target)
                        || matches!(node, ViewNode::List { source, query: None, .. } if
                            list_templates(node).is_some_and(|templates| self.value(source, None).as_array().into_iter().flatten().any(|item|
                                templates.clone().find(|row| self.visible(row, Some(item))).and_then(ViewNode::anchor_id)
                                    .is_some_and(|id| self.text(id, Some(item)) == *target)))))
                {
                    self.frame.scroll_expand = Some((self.instance.clone(), id.clone()));
                }
                let modified = self.test(modified.as_deref(), None, false);
                let card = *surface == SurfaceStyle::Card;
                let inset = if card { 8.0 } else { 0.0 };
                let x = x + inset;
                let w = (w - 2.0 * inset).max(1.0);
                let row = Rect { x, w, ..row };
                let mut metrics = self.section_metrics(row, &shown);
                if !shown.iter().any(|(_, child)| caption_list(child)) {
                    metrics.has_fields |= column_has_fields;
                }
                if let Some(caption) = shared_captions[i] { metrics.caption = caption; }
                let start = y;
                if prefix == "side" && section_seen { y += 8.0; }
                let top = y;
                let card_start = card.then(|| self.scene.checkpoint());
                let has_bar = *collapsible || !title.is_empty() || !summary.is_empty()
                    || lead.is_some() || !actions.is_empty() || modified;
                y += inset;
                let single = shown.len() == 1 && !has_bar && !matches!(shown[0].1, ViewNode::List { .. });
                if has_bar {
                    let fold_h = if touch { 44.0 } else { 36.0 };
                    if !*collapsible && !title.is_empty() && !self.canvas { y += 12.0; }
                    let action_h = if touch && (!node_actions.is_empty() || lead.is_some()) { 44.0 }
                        else { ui::row::SECTION_BAR_HEIGHT };
                    let tm = TypeRole::Ui.metrics();
                    let title_w = self.measure.measure_width(&title, tm.size, false, FontWeight::Medium);
                    // A picker takes all the width the title and actions leave. Other leads keep their own width.
                    let lead_w = lead.map_or(0.0, |control| if matches!(control, ViewNode::Picker { trigger: PickerTrigger::Dropdown, .. }) { w } else {
                        self.control_width_in(control, None, ControlPlacement::Lead) + if modified { 10.0 } else { 0.0 }
                    });
                    let min = crate::tokens::pointer_size(28.0, touch);
                    let gap = 6.0;
                    let title_reserve = title_w.min(96.0) + if *collapsible { 18.0 } else { 0.0 };
                    let lead_reserve = lead_w.min(140.0).min(w * 0.46);
                    actions.sort_by_key(|(_, node)| match node {
                        ViewNode::Button { primary: true, .. } | ViewNode::Button { variant: ButtonVariant::Primary, .. } => 0,
                        ViewNode::Button { action: Some(_), menu_actions, .. } if !menu_actions.is_empty() => 1,
                        ViewNode::Choice { .. } => 1,
                        _ => 2,
                    });
                    let budget = (w - title_reserve - lead_reserve - if modified && lead.is_none() { 12.0 } else { 0.0 }).max(min);
                    let widths: Vec<_> = actions.iter().map(|(_, node)| self.control_width(node, None).max(min)).collect();
                    let total: f32 = widths.iter().map(|width| width + gap).sum();
                    let overflow = total > budget;
                    let show = if overflow {
                        let mut available = budget - min - gap;
                        widths.iter().take_while(|&&width| {
                            available -= width + gap;
                            available >= 0.0
                        }).count()
                    } else { actions.len() };
                    let mut measured: Vec<_> = actions.into_iter().zip(widths).collect();
                    let (shown, hidden) = measured.split_at_mut(show);
                    shown.sort_by_key(|((j, _), _)| *j);
                    hidden.sort_by_key(|((j, _), _)| *j);
                    let bar_h = if *collapsible { fold_h } else if lead.is_some() { 44.0 }
                        else if *emphasis == SectionEmphasis::Title { action_h.max(36.0) } else { action_h };
                    let actions_y = y + (bar_h - action_h) * 0.5;
                    let mut right = x + w;
                    if overflow {
                        right -= min;
                        let overflow_id = format!("{id}/more");
                        let controls = hidden.iter().map(|((j, node), _)|
                            (format!("{overflow_id}/a{j}"), (*node).clone())).collect();
                        self.control_menu(Rect::new(right, actions_y, min, action_h), &overflow_id, controls, None, Some(IconId::More), modified);
                        right -= gap;
                    }
                    for ((j, control), width) in shown.iter().copied().rev() {
                        let dx = match control {
                            ViewNode::Button { label, action: Some(action), primary: false, variant: ButtonVariant::Ghost, icon: None, menu_actions, .. }
                                if !card && right == x + w && !action.opens_url() && menu_actions.is_empty() =>
                            {
                                let text_w = self.measure.measure_width(&self.text(label, None), tm.size, false, FontWeight::Regular);
                                ((width - text_w).max(0.0) * 0.5).min(rect.right() - (x + w))
                            }
                            _ => 0.0,
                        };
                        right -= width;
                        self.control(control, Rect::new(right + dx, actions_y, width, action_h), &format!("{id}/a{j}"), None);
                        right -= gap;
                    }
                    let lead_w = lead_w.min((right - x - title_reserve).max(0.0));
                    if let Some(control) = lead {
                        let marked = matches!(control, ViewNode::Choice { .. } | ViewNode::Picker { .. });
                        let placement = if modified && marked { ControlPlacement::LeadModified } else { ControlPlacement::Lead };
                        self.control_in(control, Rect::new(x, y, lead_w, bar_h), &format!("{id}/lead"), None, placement);
                    }
                    let left = x + lead_w + if lead.is_some() && !title.is_empty() { 8.0 } else { 0.0 };
                    let bar = Rect::new(left, y, (right - left).max(0.0), bar_h);
                    let fold_key = if *open { id.clone() } else { format!("closed/{id}") };
                    self.mark_scroll_target(node, bar, None);
                    ui::row::section_bar(self.scene, self.pal, self.measure, bar, &title, &summary,
                        modified && lead.is_none() && !overflow, *emphasis == SectionEmphasis::Title,
                        collapsible.then_some((fold_key.as_str(), closed)), scroll_hit_visible(touch, self.body, bar), metrics.label, &id);
                    if let Some(parts) = &parts {
                        let offset = if modified && lead.is_none() && !overflow { 12.0 } else { 0.0 };
                        let x = (bar.x + metrics.label).max(bar.x + 18.0 + title_w + 12.0);
                        self.summary_parts(Rect { w: (bar.w - offset).max(0.0), ..bar }, parts, x);
                    }
                    y = bar.bottom();
                    if lead.is_some() {
                        y += 4.0;
                        if prefix != "side" {
                            self.scene.line(x, y + 0.5, x + w, y + 0.5, self.pal.line, HAIRLINE);
                            y += 1.0;
                        }
                    }
                }
                if !has_bar { self.mark_scroll_target(node, Rect { y, ..row }, None); }
                if !closed && !shown.is_empty() {
                    let content_y = y;
                    let canvas_filter = self.canvas && shown.iter().all(|(_, child)| is_canvas_filter(child));
                    let pad = if canvas_filter { 8.0 }
                        else if self.canvas || single { 0.0 }
                        else if prefix == "side" && !has_bar && !touch { 4.0 }
                        else { 8.0 };
                    y += pad;
                    let rows_y = y;
                    let row = if single && !touch { Rect { h: 36.0, ..row } } else { row };
                    y = self.section_rows(&shown, Rect { y, ..row }, &id, metrics);
                    y = if y == rows_y { content_y } else if single {
                        y.max(top + if touch { 44.0 } else { 36.0 })
                    } else if canvas_filter { y } else { y + pad };
                }
                if y > top + inset {
                    if let Some(start) = card_start {
                        y += inset;
                        ui::row::workbench_card(self.scene, &start, self.pal, Rect::new(x - inset, top, w + 2.0 * inset, y - top));
                        y += 8.0;
                    }
                    section_seen = true;
                } else {
                    y = start;
                }
            } else {
                y += self.node(node, Rect { y, ..row }, &id, None, metrics);
            }
        }
        self.scene.pop_clip();
        self.body = old_body;
        self.in_scroll_column = false;
        y
    }

    fn section_rows(&mut self, rows: &[(usize, &ViewNode)], mut row: Rect, id: &str, metrics: RowMetrics) -> f32 {
        let mut rows = rows.iter().copied().peekable();
        let mut after_text = false;
        let mut after_field = false;
        while let Some((i, child)) = rows.next() {
            let field = self.touch() && matches!(child, ViewNode::Field { .. });
            let field_gap = if field && after_field { TOUCH_FIELD_GAP } else { 0.0 };
            if let Some(&(j, next)) = rows.peek()
                && child.anchor_id().is_none() && next.anchor_id().is_none()
                && self.number_pair([(i, child), (j, next)], Rect { y: row.y + field_gap, ..row }, id, metrics.label)
            {
                rows.next();
                row.y += row.h + field_gap;
                after_text = false;
                after_field = field;
                continue;
            }
            let text = text_block(child);
            let gap = if text && after_text { 12.0 } else { field_gap };
            let h = self.node(child, Rect { y: row.y + gap, ..row }, &format!("{id}/{i}"), None, metrics);
            if h == 0.0 { continue; }
            if h == row.h && let Some(&(j, next)) = rows.peek()
                && let Some(rect) = self.number_after_choice(child, next, Rect { y: row.y + gap, ..row }, metrics)
            {
                self.node(next, rect, &format!("{id}/{j}"), None, RowMetrics { label: 0.0, options: false, ..metrics });
                rows.next();
            }
            row.y += h + gap;
            after_text = text;
            after_field = field;
        }
        row.y
    }

    fn number_pair(&mut self, fields: [(usize, &ViewNode); 2], row: Rect, id: &str, label_w: f32) -> bool {
        let pair = fields.map(|(slot, field)| {
            let ViewNode::Field { label, control, notice: None, modified, on_reset, indent: None,
                muted: None, locked: None, origin: None, status_text: None, menu_actions, .. } = field
                else { return None };
            if !menu_actions.is_empty() { return None; }
            let ViewNode::Number { min, max, step, unit, .. } = control.as_ref() else { return None };
            number_slider(*min, *max, *step).is_none().then_some((slot, label, control.as_ref(), unit, modified, on_reset))
        });
        let [Some(first), Some(second)] = pair else { return false };
        if !self.text(first.1, None).is_empty() || first.3.is_some() || self.text(second.1, None) != "×" {
            return false;
        }
        const BOX: f32 = 64.0;
        const SIGN: f32 = 20.0;
        let (x, cy) = (row.x + label_w, row.y + row.h * 0.5);
        let tm = TypeRole::Ui.metrics();
        let unit = second.3.as_deref().map_or(String::new(), |unit| self.text(unit, None));
        let unit_x = x + 2.0 * BOX + SIGN + 8.0;
        let unit_w = self.measure.measure_width(&unit, tm.size, false, FontWeight::Regular);
        let mark_size = crate::tokens::pointer_size(20.0, self.touch());
        let mut mark_x = unit_x + unit_w;
        let changed = [first, second].map(|number| self.test(number.4.as_deref(), None, false));
        let marks = changed.iter().filter(|&&changed| changed).count() as f32;
        let spare = row.right() - mark_x - mark_size * marks;
        if spare < 0.0 {
            return false;
        }
        let mark_gap = (spare / marks.max(1.0)).min(4.0);
        self.scene.label(Rect::new(x + BOX, row.y, SIGN, row.h), "×", self.pal.fg2,
            tm.size, false, FontWeight::Regular, vf_gpui::scene::TextAlign::Center);
        ui::label(self.scene, unit_x, cy - tm.line_height * 0.5, &unit, self.pal.fg3, tm, FontWeight::Regular, unit_w);
        for (index, (slot, _, control, _, _, on_reset)) in [first, second].into_iter().enumerate() {
            let id = format!("{id}/{slot}");
            self.control_in(control, Rect { x: x + index as f32 * (BOX + SIGN), w: BOX, ..row },
                &id, None, ControlPlacement::PairedNumber);
            if changed[index] {
                let hit = Rect::new(mark_x + mark_gap, cy - mark_size * 0.5, mark_size, mark_size);
                let reset_id = format!("{id}/reset");
                let reset = scroll_hit_visible(self.touch(), self.body, hit)
                    && on_reset.as_ref().is_some_and(|action| self.bind(&reset_id, action, None, Value::Null, None));
                ui::row::workbench_modified(self.scene, self.pal, hit, cy, reset.then_some(reset_id.as_str()));
                mark_x = hit.right();
            }
        }
        true
    }

    fn number_after_choice(&self, first: &ViewNode, next: &ViewNode, row: Rect, metrics: RowMetrics) -> Option<Rect> {
        let ViewNode::Field { label, control, locked: None, status_text: None, menu_actions, .. } = first else { return None };
        if !menu_actions.is_empty() { return None; }
        if !matches!(control.as_ref(), ViewNode::Choice { multiple: false, .. }) { return None; }
        let (width, _) = self.choice_layout(control, None)?;
        let ViewNode::Field { label: next_label, control, notice: None, modified, indent: None,
            muted: None, locked: None, origin: None, status_text: None, menu_actions, .. } = next else { return None };
        if !menu_actions.is_empty() { return None; }
        let ViewNode::Number { min, max, step, unit: None, .. } = control.as_ref() else { return None; };
        if !self.text(next_label, None).is_empty() || number_slider(*min, *max, *step).is_some() { return None; }
        let column = ui::row::field_control_column(row, &self.text(label, None), metrics.label, self.touch(), metrics.options);
        let x = column.x + width + 8.0;
        let reset_w = if modified.is_some() { crate::tokens::pointer_size(20.0, self.touch()) + 4.0 } else { 0.0 };
        let w = NUMBER_WIDTH + reset_w;
        (x + w <= column.right()).then_some(Rect { x, w, ..row })
    }

    fn footer_rows(&self, footer: &ViewFooter, width: f32) -> (Option<f32>, bool) {
        let copy = if self.touch() { 48.0 } else { 36.0 };
        if let [second @ ViewNode::Button { .. }] = footer.secondary.as_slice()
            && matches!(footer.primary.as_ref(), ViewNode::Button { .. })
            && self.visible(&footer.primary, None) && self.visible(second, None)
            && footer.issue_action.is_none()
        {
            let minimum = if self.touch() { 44.0 } else { 24.0 };
            let need = self.footer_control_width(&footer.primary).max(minimum) + self.footer_control_width(second).max(minimum) + 44.0;
            return ((need + 76.0 > width).then_some(copy), need > width);
        }
        let choice = footer.secondary.iter().any(|node| matches!(node, ViewNode::Choice { .. }) && self.visible(node, None));
        ((choice || !footer.detail_items.is_empty()).then_some(copy), false)
    }

    fn footer_height(&self, footer: &ViewFooter, width: f32, single_row: f32) -> f32 {
        let (copy, stack) = self.footer_rows(footer, width);
        copy.map_or(single_row, |copy| copy + if stack { 96.0 } else { 48.0 })
    }

    fn footer_control_width(&self, node: &ViewNode) -> f32 {
        match self.choice_layout(node, None) {
            Some((width, true)) => (width + ui::row::options_width(self.touch()) + 4.0).ceil(),
            Some((width, false)) => width,
            None => self.control_width(node, None),
        }
    }

    fn footer(&mut self, footer: &ViewFooter, rect: Rect) {
        self.scene.push_clip(rect);
        ui::row::workbench_footer(self.scene, self.pal, rect);
        let touch = self.touch();
        let h = if touch { 44.0 } else { 32.0 };
        let pad = 16.0;
        let (copy_h, stack) = self.footer_rows(footer, rect.w);
        let row = copy_h.map_or(rect, |top| Rect { y: rect.y + top, h: (rect.h - top).max(0.0), ..rect });
        let controls: Vec<_> = std::iter::once(("footer/primary".to_owned(), footer.primary.as_ref()))
            .chain(footer.secondary.iter().enumerate().map(|(i, node)| (format!("footer/secondary/{i}"), node)))
            .chain(footer.issue_action.iter().map(|node| ("footer/issue".into(), node.as_ref())))
            .filter(|(_, node)| self.visible(node, None))
            .collect();
        let (mut left, mut right) = (rect.x + pad, rect.right() - pad);
        let minimum = if touch { 44.0 } else { 24.0 };
        let widths: Vec<_> = controls.iter().map(|(_, node)| self.footer_control_width(node).max(minimum)).collect();
        let extra: Vec<_> = widths.iter().map(|width| width - minimum).collect();
        let copy_min = if copy_h.is_some() { 0.0 } else { 76.0 };
        let room = rect.w - 2.0 * pad - copy_min - controls.len() as f32 * (minimum + 6.0);
        let scale = (room / extra.iter().sum::<f32>().max(1.0)).clamp(0.0, 1.0);
        for (index, ((id, control), width)) in controls.into_iter().zip(widths).enumerate() {
            if stack {
                let lane = row.h * 0.5;
                self.control(control, Rect::new(left, row.y + index as f32 * lane + (lane - h) * 0.5, (right - left).max(0.0), h), &id, None);
                continue;
            }
            let w = if scale < 1.0 { minimum + scale * (width - minimum) } else { width };
            let x = if copy_h.is_some() && id.starts_with("footer/secondary/") {
                left += w + 6.0;
                left - w - 6.0
            } else {
                right -= w + 6.0;
                right + 6.0
            };
            self.control(control, Rect::new(x, row.y + (row.h - h) * 0.5, w, h), &id, None);
        }
        // Detail items replace the summary on the copy row. A run in progress still shows its status there.
        let mut summary = if copy_h.is_some() && !footer.detail_items.is_empty() { String::new() }
            else { self.text(&footer.summary, None) };
        let tasks = self.page.view.data.iter().any(|(alias, source)| {
            source == "tasks" && self.doc[alias].as_array().is_some_and(|tasks| !tasks.is_empty())
        });
        if let Some((_, phase)) = self.page.run_action.filter(|(_, phase)| !tasks || *phase == PageRunPhase::Submitting) {
            summary = if summary.is_empty() { phase.label().into() } else { format!("{}  {summary}", phase.label()) };
        }
        let mut detail = match &footer.detail {
            Some(FooterDetail::Segments(parts)) => parts.iter().map(|part| self.text(part, None)).collect(),
            Some(FooterDetail::Text(text)) => match self.value(text, None) {
                Value::Array(parts) => parts.into_iter().filter_map(|part| part.as_str().map(str::to_owned)).collect(),
                _ => vec![self.text(text, None)],
            },
            None => Vec::new(),
        };
        detail.retain(|part| !part.trim().is_empty());
        let copy_right = if copy_h.is_some() { rect.right() - pad } else { right };
        let copy_w = (copy_right - rect.x - pad).max(0.0);
        // A disabled run button gives the whole footer copy to the reason it is blocked.
        let blocked = match footer.primary.as_ref() {
            ViewNode::Button { disabled, action, .. } => self.test(disabled.as_deref(), None, false)
                && !(matches!(action, Some(ViewAction::Run { .. })) && self.page.run_action.is_some()),
            _ => false,
        };
        if blocked && self.measure.measure_width(&summary, TypeRole::Ui.metrics().size, false, FontWeight::Regular) > copy_w {
            detail.clear();
        }
        let copy = Rect::new(rect.x + pad, rect.y, copy_w, copy_h.unwrap_or(rect.h));
        if footer.detail_items.is_empty() {
            ui::row::workbench_footer_copy(self.scene, self.pal, self.measure, copy, &summary, &detail);
        } else {
            self.footer_parts(copy, &summary, &footer.detail_items, copy_h.is_some());
        }
        self.scene.pop_clip();
    }

    fn indent(&self, rect: Rect, indent: Option<&str>, item: Option<&Value>) -> (Rect, u64) {
        let depth = indent.and_then(|expr| self.value(expr, item).as_u64()).unwrap_or_default().min(3);
        let dx = depth as f32 * 14.0;
        (Rect { x: rect.x + dx, w: (rect.w - dx).max(1.0), ..rect }, depth)
    }

    fn notice_row(&mut self, notice: &ViewNotice, rect: Rect, id: &str, item: Option<&Value>) -> f32 {
        if !self.test(notice.when.as_deref(), item, true) { return 0.0; }
        let mut shown: Vec<_> = notice.actions.iter().enumerate().filter(|(_, n)| self.visible(n, item)).collect();
        // A close icon stays at the top right beside the first line, and the other actions flow after the text.
        let close = shown.iter().position(|(_, node)| close_button(node))
            .map(|at| shown.remove(at));
        let h = if self.touch() { 44.0 } else { 28.0 };
        let text = self.text(&notice.text, item);
        let detail = notice.detail.as_deref().map_or(String::new(), |s| self.text(s, item));
        let (ui_tm, meta_tm) = (TypeRole::Ui.metrics(), TypeRole::Meta.metrics());
        let pad = if close.is_some() { ((h - ui_tm.line_height) * 0.5).max(10.0) } else { 10.0 };
        let right_pad = if close.is_some() { h + 8.0 } else { 12.0 };
        let full_text_w = (rect.w - 36.0 - right_pad).max(0.0);
        let action_gap = 6.0;
        let action_widths: Vec<f32> = shown.iter().map(|(_, c)| self.control_width(c, item).max(h)).collect();
        let actions_span = if action_widths.is_empty() { 0.0 }
            else { action_widths.iter().sum::<f32>() + action_gap * (action_widths.len() - 1) as f32 };
        let inline_text_w = full_text_w - actions_span - 12.0;
        let single_line_w = self.measure.measure_width(&text, ui_tm.size, false, FontWeight::Regular);
        let inline = !shown.is_empty() && detail.is_empty() && !text.contains('\n')
            && inline_text_w >= 80.0 && single_line_w <= inline_text_w;

        if inline {
            let height = h + 16.0;
            let copy_rect = Rect::new(rect.x + 36.0, rect.y + (height - ui_tm.line_height) * 0.5, inline_text_w, ui_tm.line_height);
            let text_lines = if text.is_empty() { Vec::new() } else { vec![text] };
            ui::row::workbench_notice(self.scene, self.pal, Rect { h: height, ..rect }, notice.tone, copy_rect, &text_lines, &[]);
            let mut x = rect.right() - right_pad - actions_span;
            let action_y = rect.y + (height - h) * 0.5;
            self.notice_close(close, Rect::new(rect.right() - 4.0 - h, action_y, h, h), id, item);
            for ((i, control), w) in shown.into_iter().zip(action_widths) {
                self.control_in(control, Rect::new(x, action_y, w, h), &format!("{id}/action/{i}"), item, ControlPlacement::Notice);
                x += w + action_gap;
            }
            return height;
        }

        let text_lines = ui::row::wrap_notice_lines(self.measure, &text, full_text_w, ui_tm, 6);
        let detail_lines = ui::row::wrap_notice_lines(self.measure, &detail, full_text_w, meta_tm, 2);
        let detail_gap = if !text_lines.is_empty() && !detail_lines.is_empty() { 2.0 } else { 0.0 };
        let copy_h = (text_lines.len() as f32 * ui_tm.line_height + detail_gap + detail_lines.len() as f32 * meta_tm.line_height)
            .max(ui_tm.line_height);
        let height = 2.0 * pad + copy_h + if shown.is_empty() { 0.0 } else { 6.0 + h };
        let copy_rect = Rect::new(rect.x + 36.0, rect.y + pad, full_text_w, copy_h);
        ui::row::workbench_notice(self.scene, self.pal, Rect { h: height, ..rect }, notice.tone, copy_rect, &text_lines, &detail_lines);
        self.notice_close(close, Rect::new(rect.right() - 4.0 - h, copy_rect.y + (ui_tm.line_height - h) * 0.5, h, h), id, item);
        let mut x = rect.x + 12.0;
        let limit = ((rect.w - 24.0) / shown.len().max(1) as f32 - action_gap).max(h);
        let action_y = rect.y + pad + 6.0 + copy_h;
        for ((i, control), preferred) in shown.into_iter().zip(action_widths) {
            let w = preferred.clamp(h, limit);
            self.control_in(control, Rect::new(x, action_y, w, h), &format!("{id}/action/{i}"), item, ControlPlacement::Notice);
            x += w + action_gap;
        }
        height
    }

    fn notice_close(&mut self, close: Option<(usize, &ViewNode)>, rect: Rect, id: &str, item: Option<&Value>) {
        if let Some((i, control)) = close {
            self.control_in(control, rect, &format!("{id}/action/{i}"), item, ControlPlacement::Notice);
        }
    }

    /// Reads the count override and the right text of a group header. Each part shows only when every row
    /// of the group gives the same nonempty value, so the header never states one row's value for the group.
    fn group_meta(&self, expr: &str, rows: &[(String, &Value, &ViewNode)]) -> (String, String) {
        let parts: Vec<_> = rows.iter().map(|(_, item, _)| match self.value(expr, Some(item)) {
            Value::String(right) => (String::new(), right),
            Value::Array(parts) => (
                parts.first().and_then(Value::as_str).unwrap_or_default().to_owned(),
                parts.get(1).and_then(Value::as_str).unwrap_or_default().to_owned(),
            ),
            _ => Default::default(),
        }).collect();
        let shared = |part: fn(&(String, String)) -> &String| {
            let first = parts.first().map(part).cloned().unwrap_or_default();
            if parts.iter().all(|row| *part(row) == first) { first } else { String::new() }
        };
        let left = shared(|row| &row.0);
        let valid_count = left.split_once(' ').is_some_and(|(count, unit)| {
            count.parse::<usize>() == Ok(rows.len()) && !matches!(unit.trim(), "image" | "images")
        });
        (if valid_count { left } else { String::new() }, shared(|row| &row.1))
    }

    /// Gives consecutive sidebar sections that hold only read-only captions one label column, so their values
    /// share one axis. A section with fields or without captions ends the run. Hidden and folded sections are
    /// skipped.
    fn shared_caption_columns(&self, nodes: &[ViewNode], row: Rect) -> Vec<Option<f32>> {
        let mut shared = vec![None; nodes.len()];
        let mut run: Vec<(usize, f32)> = Vec::new();
        let mut close = |run: &mut Vec<(usize, f32)>| {
            let width = run.iter().map(|(_, width)| *width).fold(0.0, f32::max);
            for (i, _) in run.drain(..) { shared[i] = Some(width); }
        };
        for (i, node) in nodes.iter().enumerate() {
            if !self.visible(node, None) { continue; }
            let ViewNode::Section { children, collapsible, open, surface, .. } = node else { close(&mut run); continue };
            if *collapsible && !self.local[&format!("side{i}")].as_bool().unwrap_or(*open) { continue; }
            let inset = if *surface == SurfaceStyle::Card { 8.0 } else { 0.0 };
            let row = Rect { x: row.x + inset, w: (row.w - 2.0 * inset).max(1.0), ..row };
            let shown: Vec<_> = children.iter().enumerate().filter(|(_, child)| self.visible(child, None)).collect();
            if shown.is_empty() { continue; }
            let metrics = self.section_metrics(row, &shown);
            if metrics.has_fields || metrics.caption <= 0.0 { close(&mut run); continue; }
            run.push((i, metrics.caption));
        }
        close(&mut run);
        shared
    }

    fn row_metrics<'a>(&self, rect: Rect, list: bool, rows: impl Iterator<Item = (&'a ViewNode, Option<&'a Value>)> + Clone) -> RowMetrics {
        let phone = self.scene.viewport_width() < PHONE_BREAKPOINT;
        let touch = self.touch();
        let tm = TypeRole::Ui.metrics();
        let mut metrics = RowMetrics { label: if phone { 96.0 } else { 112.0 }, options: false, caption: 0.0, has_fields: false };
        for (node, item) in rows.clone() {
            match node {
                ViewNode::Field { label, indent, modified, .. } => {
                    let label = self.text(label, item);
                    if label.is_empty() { continue; }
                    metrics.has_fields = true;
                    if phone && list {
                        let (indented, _) = self.indent(rect, indent.as_deref(), item);
                        let mark_space = if modified.is_some() { 28.0 } else { 12.0 };
                        let width = indented.x - rect.x + self.measure.measure_width(&label, tm.size, false, FontWeight::Regular) + mark_space;
                        metrics.label = metrics.label.max(width.min(128.0));
                    }
                }
                ViewNode::Caption { .. } => {
                    metrics.caption = metrics.caption.max(self.caption_width(rect, node, item));
                }
                _ => {}
            }
        }
        metrics.options = rows.filter_map(|(node, item)| {
            let ViewNode::Field { label, control, .. } = node else { return None };
            self.visible(control, item).then_some((label, control, item))
        }).any(|(label, control, item)| {
            let label = self.text(label, item);
            let column = ui::row::field_control_column(rect, &label, metrics.label, touch, true);
            self.choice_layout(control, item).is_some_and(|(width, menu)| menu && width <= column.w)
        });
        metrics
    }

    fn caption_width(&self, rect: Rect, node: &ViewNode, item: Option<&Value>) -> f32 {
        let ViewNode::Caption { label, indent, value, .. } = node else { return 0.0 };
        if self.text(value, item).is_empty() { return 0.0; }
        let label = self.text(label, item);
        let size = TypeRole::Ui.metrics().size;
        let (indented, _) = self.indent(rect, indent.as_deref(), item);
        (indented.x - rect.x + self.measure.measure_width(&label, size, false, FontWeight::Regular).ceil() + 12.0).min(rect.w * 0.45)
    }

    fn section_metrics(&self, rect: Rect, rows: &[(usize, &ViewNode)]) -> RowMetrics {
        let mut metrics = self.row_metrics(rect, false, rows.iter().map(|(_, row)| (*row, None)));
        for (_, node) in rows {
            let ViewNode::List { source, surface: SurfaceStyle::Plain, .. } = node else { continue };
            let Some(templates) = list_templates(node).filter(|_| caption_list(node)) else { continue };
            let items = self.value(source, None);
            for item in items.as_array().into_iter().flatten() {
                if let Some(row) = templates.clone().find(|node| self.visible(node, Some(item))) {
                    metrics.caption = metrics.caption.max(self.caption_width(rect, row, Some(item)));
                }
            }
        }
        metrics
    }

    fn choice_layout(&self, node: &ViewNode, item: Option<&Value>) -> Option<(f32, bool)> {
        let ViewNode::Choice { value, options, options_source, multiple, placeholder, clearable, footer_actions, .. } = node
            else { return None };
        let options = self.choices(options, options_source.as_deref(), item);
        if placeholder.is_some() {
            let value = self.value(value, item);
            if !options.iter().any(|option| choice_selected(&value, &option.value)) { return None; }
        }
        let labels: Vec<_> = options.iter().take(9).map(|option| option.label.as_str()).collect();
        let width = self.choice_inline_width(&labels, *multiple, self.touch())?;
        let menu = *clearable || options.iter().any(|option| option.badge.is_some())
            || footer_actions.iter().any(|node| self.visible(node, item));
        Some((width, menu))
    }

    fn input_height(&self, node: &ViewNode, width: f32, id: &str, item: Option<&Value>) -> Option<f32> {
        let ViewNode::Input { multiline: true, mono, value, .. } = node else { return None };
        let value = self.value(value, item);
        let text = self.page.interaction.edit.as_ref().filter(|(action, _)| action.id == id)
            .map_or_else(|| value.as_str().unwrap_or_default(), |(_, draft)| draft.as_str());
        Some(ui::input::multiline_height(self.measure, text, width, *mono))
    }

    /// The height of an item that is `width` wide, with the second row that holds its controls when it needs one.
    fn item_height(&self, node: &ViewNode, width: f32, item: Option<&Value>) -> f32 {
        self.item_row_height(node, item) + if self.item_stacks(node, width, item) { self.item_controls_height() } else { 0.0 }
    }

    fn item_controls_height(&self) -> f32 {
        if self.touch() { 44.0 } else { 32.0 }
    }

    /// The room that the status dot and the icon take before an item title.
    fn item_leading_width(&self, node: &ViewNode, item: Option<&Value>) -> f32 {
        let ViewNode::Item { status, leading, locked, .. } = node else { return 0.0 };
        [status.is_some(), leading.is_some() || self.test(locked.as_deref(), item, false)].iter().filter(|slot| **slot).count() as f32 * 16.0
    }

    /// Whether the controls of an item move below its title: on touch, or when they leave the title too little room.
    /// A collection row keeps its fixed height.
    fn item_stacks(&self, node: &ViewNode, width: f32, item: Option<&Value>) -> bool {
        let ViewNode::Item { actions, menu_actions, status_text, .. } = node else { return false };
        if self.collection_row.is_some() { return false; }
        let shown: Vec<_> = actions.iter().filter(|node| self.visible(node, item)).collect();
        let lead = shown.len() - shown.iter().rev().take_while(|node| icon_button(node)).count();
        if lead < 2 && !shown[..lead].iter().any(|node| inline_slider(node)) { return false; }
        if self.touch() { return true; }
        let status = status_text.as_deref().map_or(String::new(), |s| self.text(s, item));
        let controls: f32 = self.item_control_widths(&shown, width, item).iter().map(|w| w + 4.0).sum();
        let menu = if self.has_menu(menu_actions, item) { 32.0 } else { 0.0 };
        width - 24.0 - self.item_leading_width(node, item) - controls - menu - self.status_width(width, &status) < ITEM_TITLE_WIDTH
    }

    /// The widths of item controls that share a row with the title. They take at most 60% of it.
    fn item_control_widths(&self, controls: &[&ViewNode], width: f32, item: Option<&Value>) -> Vec<f32> {
        let mins: Vec<_> = controls.iter().map(|node| self.item_control_min(node, item)).collect();
        let minimum = mins.iter().sum::<f32>();
        let budget = (width * 0.60 - 4.0 * controls.len() as f32).max(minimum);
        let mut widths: Vec<_> = controls.iter().zip(&mins)
            .map(|(node, min)| self.control_width_in(node, item, ControlPlacement::Inline).max(*min)).collect();
        let total = widths.iter().sum::<f32>();
        if total > budget {
            let scale = (budget - minimum) / (total - minimum);
            widths.iter_mut().zip(&mins).for_each(|(width, min)| *width = min + (*width - min) * scale);
        }
        widths
    }

    fn item_control_min(&self, node: &ViewNode, item: Option<&Value>) -> f32 {
        if inline_slider(node) && matches!(node, ViewNode::Number { marks: Some(_), .. }) {
            MARKED_TRACK_WIDTH + self.readout_width(node, item, 4.0)
        } else { crate::tokens::pointer_size(24.0, self.touch()) }
    }

    fn item_row_height(&self, node: &ViewNode, item: Option<&Value>) -> f32 {
        let ViewNode::Item { title, subtitle, progress_text, .. } = node else { return 0.0 };
        let two_lines = subtitle.is_some() && !self.item_subtitle(subtitle.as_deref(), &self.text(title, item), item).is_empty()
            || progress_text.as_deref().is_some_and(|s| !self.text(s, item).is_empty());
        match (self.touch(), two_lines) {
            (false, false) => 32.0,
            (false, true) | (true, false) => 44.0,
            (true, true) => 52.0,
        }
    }

    fn item_subtitle(&self, subtitle: Option<&str>, title: &str, item: Option<&Value>) -> String {
        subtitle.map(|s| self.text(s, item)).filter(|s| s != title).unwrap_or_default()
    }

    fn mark_scroll_target(&mut self, node: &ViewNode, rect: Rect, item: Option<&Value>) {
        let Some((target, until)) = &self.page.interaction.scroll_target else { return; };
        if !node.anchor_id().is_some_and(|id| self.text(id, item) == *target) { return; }
        let stage = matches!(node, ViewNode::Stage { .. });
        if until.is_some() {
            if !stage { ui::menu::menu_row(self.scene, self.pal, rect, "", true, 0.0); }
        } else if self.frame.scroll_target.is_none() {
            let delta = if rect.h + 16.0 > self.body.h {
                rect.y - self.body.y - 8.0
            } else {
                rect.y + rect.h * 0.5 - self.body.y - self.body.h * 0.5
            };
            self.frame.scroll_target = Some((delta, self.query_sidebar, stage));
        }
    }

    fn node(&mut self, node: &ViewNode, rect: Rect, id: &str, item: Option<&Value>, metrics: RowMetrics) -> f32 {
        if !self.visible(node, item) { return 0.0; }
        if !matches!(node, ViewNode::Stage { .. }) { self.mark_scroll_target(node, rect, item); }
        match node {
            ViewNode::List { query: Some(_), .. } => self.collection(node, rect, id, metrics),
            ViewNode::List { source, layout, key, empty, group_by, group_meta, surface, template, templates, .. } => {
                let items = self.value(source, None);
                let mut group_indices = BTreeMap::new();
                let mut groups = Vec::<(String, Vec<(String, &Value, &ViewNode)>)>::new();
                let mut identities = BTreeSet::new();
                for (i, item) in items.as_array().into_iter().flatten().enumerate() {
                    let Some(row) = templates.iter().chain(template.as_deref())
                        .find(|node| self.visible(node, Some(item))) else { continue };
                    let identity = if let Some(expr) = key {
                        let value = self.value(expr, Some(item));
                        if !(value.is_number() || value.as_str().is_some_and(|s| !s.is_empty())) {
                            continue;
                        }
                        format!("key:{}", value.to_string().replace('~', "~0").replace('/', "~1"))
                    } else { i.to_string() };
                    if !identities.insert(identity.clone()) { continue; }
                    let (group_key, group) = match group_by.as_deref().map(|expr| self.value(expr, Some(item))) {
                        Some(Value::String(s)) => (Value::String(s.clone()), s),
                        Some(Value::Object(mut group)) => {
                            let key = group.remove("key").unwrap_or_default();
                            let title = match group.remove("title") { Some(Value::String(s)) => s, _ => String::new() };
                            (key, title)
                        }
                        _ => (Value::String(String::new()), String::new()),
                    };
                    let index = *group_indices.entry(group_key.to_string()).or_insert_with(|| {
                        groups.push((group, Vec::new()));
                        groups.len() - 1
                    });
                    groups[index].1.push((identity, item, row));
                }
                let tiles = layout.is_tiles();
                if groups.is_empty() {
                    return empty.as_deref().map_or(0.0, |text| {
                        let label = self.text(text, None);
                        if tiles && self.canvas {
                            let y = rect.y.max(self.body.y + self.body.h * 0.40 - 9.0);
                            ui::row::canvas_empty(self.scene, self.pal, Rect { y, h: 18.0, ..rect }, &label);
                            y + 18.0 - rect.y
                        } else {
                            ui::row::section_header(self.scene, self.pal, rect, &label);
                            rect.h
                        }
                    });
                }
                let card = *surface == SurfaceStyle::Card;
                let outer = rect;
                let rect = if card { Rect { x: rect.x + 8.0, w: (rect.w - 16.0).max(1.0), ..rect } } else { rect };
                let mut list_metrics = self.row_metrics(rect, true, groups.iter().flat_map(|(_, rows)| rows.iter()
                    .map(|(_, item, node)| (*node, Some(*item)))));
                if !card && caption_list(node) {
                    list_metrics.caption = list_metrics.caption.max(metrics.caption);
                    list_metrics.has_fields |= metrics.has_fields;
                }
                let (columns, w) = if tiles {
                    let largest = groups.iter().map(|(_, rows)| rows.len()).max().unwrap_or(1);
                    ui::row::tile_columns(rect.w, largest, false)
                } else { (1, rect.w) };
                let any_selected = tiles && groups.iter().flat_map(|(_, rows)| rows).any(|(_, item, node)| {
                    matches!(node, ViewNode::Item { selected, .. } if self.test(selected.as_deref(), Some(item), false))
                });
                let hero_tiles = (*layout == ListLayout::HeroTiles).then(|| {
                    let first = &groups[0].1;
                    let hero = match first.len() {
                        1 => (1, rect.w.min(640.0).min(0.70 * self.body.h * tile_fit(first[0].2, first[0].1).2)),
                        2..=4 if rect.w >= 212.0 => (2, ((rect.w - ui::row::TILE_GAP) * 0.5).min(512.0)),
                        2..=4 => (1, rect.w),
                        n => ui::row::tile_columns(rect.w, n, true),
                    };
                    let older_max = groups.get(1..).and_then(|g| g.iter().map(|(_, rows)| rows.len()).max()).unwrap_or(1);
                    let hist_w = ui::row::tile_columns(rect.w, older_max, false).1.min(280.0).min(hero.1);
                    let hist_cols = (((rect.w + ui::row::TILE_GAP) / (hist_w + ui::row::TILE_GAP)).floor() as usize).max(1);
                    (hero, (hist_cols, hist_w))
                });
                let mut y = rect.y;
                let field_gap = if self.touch() { TOUCH_FIELD_GAP } else { 0.0 };
                for (group_index, (group, rows)) in groups.into_iter().enumerate() {
                    let n = rows.len();
                    let hero = hero_tiles.is_some() && group_index == 0;
                    let (columns, w) = match hero_tiles {
                        Some((hero_size, _)) if hero => hero_size,
                        Some((_, history)) => history,
                        None => (columns, w),
                    };
                    if card && group_index > 0 { y += 8.0; }
                    let top = y;
                    let card_start = card.then(|| self.scene.checkpoint());
                    if card { y += 8.0; }
                    let meta = group_meta.as_deref().map(|expr| self.group_meta(expr, &rows));
                    if !group.is_empty() || meta.is_some() {
                        if tiles || meta.is_some() {
                            if group_index > 0 && !card {
                                y += 20.0;
                                self.scene.line(rect.x, y + 0.5, rect.right(), y + 0.5, self.pal.line, HAIRLINE);
                                y += 13.0;
                            }
                            let count = format!("{n} {}", if n == 1 { "image" } else { "images" });
                            let (count, right) = match meta.as_ref() {
                                Some((left, right)) => (if left.is_empty() { count.as_str() } else { left.as_str() }, right.as_str()),
                                None => (count.as_str(), ""),
                            };
                            ui::row::tile_group(self.scene, self.pal, self.measure, Rect { y, h: 28.0, ..rect },
                                &group, count, right);
                            y += 28.0;
                        } else if !card {
                            if group_index > 0 { y += 8.0; }
                            ui::row::section_header(self.scene, self.pal, Rect { y, h: 24.0, ..rect }, &group);
                            y += 24.0;
                        }
                    }
                    let mut row_h: f32 = 0.0;
                    for (i, (key, item, row)) in rows.iter().enumerate() {
                        if i > 0 && matches!((rows[i - 1].2, row), (ViewNode::Field { .. }, ViewNode::Field { .. })) { y += field_gap; }
                        let x = rect.x + (i % columns) as f32 * (w + ui::row::TILE_GAP);
                        let cell = Rect::new(x, y, w, rect.h);
                        let id = format!("{id}/{key}");
                        let height = if tiles {
                            let (aspect, native, fitted) = tile_fit(row, item);
                            let image_h = w / fitted;
                            let h = if !hero && n == 1 && aspect.is_none() { image_h.min(self.body.h * 0.70) } else { image_h };
                            self.tile(row, Rect { w, h, ..cell }, &id, item, aspect.is_some() || fitted == native && h == image_h,
                                any_selected)
                        } else if matches!(row, ViewNode::Item { .. }) {
                            let h = self.item_height(row, w, Some(item));
                            self.mark_scroll_target(row, Rect { h, ..cell }, Some(item));
                            if (Rect { h, ..cell }).intersect(self.body).h > 0.0
                                || matches!(row, ViewNode::Item { notice: Some(_), .. })
                            {
                                self.item(row, Rect { h, ..cell }, &id, Some(item))
                            } else { h }
                        } else {
                            let cell = if let ViewNode::Caption { action, .. } = row {
                                Rect { h: caption_row_height(self.touch(), action.is_some()), ..cell }
                            } else { cell };
                            self.node(row, cell, &id, Some(item), list_metrics)
                        };
                        if key.starts_with("key:") {
                            if self.page.anchor == Some(&id) { self.frame.anchor_position = Some(cell.y); }
                            if self.frame.first_visible.is_none()
                                && (Rect { h: height, ..cell }).intersect(self.body).h > 0.0
                            {
                                self.frame.first_visible = Some((id.clone(), cell.y));
                            }
                        }
                        row_h = row_h.max(height);
                        if (i + 1) % columns == 0 || i + 1 == rows.len() {
                            y += row_h;
                            if tiles && i + 1 < rows.len() { y += ui::row::TILE_GAP; }
                            row_h = 0.0;
                        }
                    }
                    if let Some(start) = card_start {
                        y += 8.0;
                        ui::row::workbench_card(self.scene, &start, self.pal, Rect { y: top, h: y - top, ..outer });
                    }
                }
                y - rect.y
            }
            ViewNode::Item { .. } => self.item(node, Rect { h: self.item_height(node, rect.w, item), ..rect }, id, item),
            ViewNode::Field { label, control, notice, modified, on_reset, indent, muted, locked, origin, status_text, menu_actions, .. } => {
                let (indented, depth) = self.indent(rect, indent.as_deref(), item);
                let title = self.text(label, item);
                let touch = self.touch();
                let menu_id = format!("{id}/more");
                let menu = self.action_controls(menu_actions, &menu_id, item);
                let menu_w = if menu.is_empty() { 0.0 } else { crate::tokens::pointer_size(28.0, touch) + 4.0 };
                let status = status_text.as_deref().map_or(String::new(), |s| self.text(s, item));
                let suffix_w = self.row_status(rect, &status, menu_w);
                let available = Rect { w: (rect.w - menu_w - suffix_w).max(0.0), ..rect };
                self.control_menu(Rect { x: rect.right() - menu_w + 4.0, w: menu_w - 4.0, ..rect },
                    &menu_id, menu, item, Some(IconId::More), false);
                let field_options = metrics.options && (!title.is_empty()
                    || self.choice_layout(control, item).is_some_and(|(_, menu)| menu));
                let number_without_label = title.is_empty() && matches!(control.as_ref(), ViewNode::Number { .. });
                let mut column = ui::row::field_control_column(available, &title, metrics.label.min(available.w), touch, field_options);
                if number_without_label {
                    column.x += metrics.label;
                    column.w = (column.w - metrics.label).max(0.0);
                }
                let stack = self.choice_path_width(control, item).is_some_and(|width| width > column.w);
                let changed = self.test(modified.as_deref(), item, false);
                let mark_size = if touch { 44.0 } else { 20.0 };
                let locked = self.test(locked.as_deref(), item, false);
                let muted = self.test(muted.as_deref(), item, false);
                let mut label_area = available;
                if locked {
                    self.scene.icon(IconId::Lock, Rect::new(indented.x, rect.y + (rect.h - 12.0) * 0.5, 12.0, 12.0),
                        self.pal.fg3, vf_gpui::scene::ICON_STROKE);
                    label_area.x += 16.0;
                    label_area.w = (label_area.w - 16.0).max(0.0);
                }
                let (mut face, label_rect) = ui::row::field_row_layout(self.scene, self.pal, self.measure,
                    label_area, column, &title, depth, if modified.is_some() { mark_size } else { 0.0 }, stack, id, muted);
                let origin = origin.as_deref().map_or(String::new(), |s| self.text(s, item));
                let edge = if face.y > rect.y { available.right() } else { face.x };
                let origin_x = label_rect.right() + 6.0 + if changed { mark_size * 0.5 + 4.0 } else { 0.0 };
                let origin_rect = Rect { x: origin_x, w: (edge - origin_x - 8.0).max(0.0), ..label_rect };
                if ui::row::origin_fits(self.measure, &origin, origin_rect.w) {
                    ui::row::label_with_tip(self.scene, self.pal.fg3, self.measure, origin_rect, &origin,
                        TypeRole::Meta.metrics(), FontWeight::Regular, &format!("{id}/origin"));
                } else if !origin.is_empty() {
                    ui::inert_with_tooltip(self.scene, label_rect, &format!("view:tip:{id}/label"), "",
                        &ui::row::title_tip(&title, &origin));
                }
                if changed {
                    let cy = label_rect.y + label_rect.h * 0.5;
                    let x = if number_without_label { face.x + face.w.min(NUMBER_WIDTH) + 4.0 }
                        else { label_rect.right() + 6.0 - mark_size * 0.5 };
                    let hit = Rect::new(x, cy - mark_size * 0.5, mark_size, mark_size);
                    let reset_id = format!("{id}/reset");
                    let reset = scroll_hit_visible(touch, self.body, hit)
                        && on_reset.as_ref().is_some_and(|reset| self.bind(&reset_id, reset, item, Value::Null, None));
                    ui::row::workbench_modified(self.scene, self.pal, hit, cy, reset.then_some(reset_id.as_str()));
                }
                let option_w = ui::row::options_width(touch);
                let field_options = if face.y > rect.y {
                    let reserved = option_w + 4.0;
                    let menu = self.choice_layout(control, item)
                        .is_some_and(|(width, menu)| menu && width + reserved <= face.w);
                    if menu { face.w -= reserved; }
                    menu
                } else { field_options };
                let multiline_h = self.input_height(control, face.w, id, item);
                if let Some(h) = multiline_h {
                    face.y += 6.0;
                    face.h = h;
                }
                let options = field_options.then(|| Rect::new(available.right() - option_w, face.y, option_w, face.h));
                if matches!(control.as_ref(), ViewNode::Button { .. } | ViewNode::Picker { trigger: PickerTrigger::Button, .. })
                    || !title.is_empty() && matches!(control.as_ref(), ViewNode::Toggle { .. })
                {
                    let preferred = self.control_width(control, item);
                    face.w = face.w.min(crate::tokens::pointer_size(preferred, touch));
                }
                let ghost = match control.as_ref() {
                    ViewNode::Button { label, action: Some(action), primary: false, variant: ButtonVariant::Ghost, icon: None, .. }
                        if !action.opens_url() => Some(self.text(label, item)),
                    ViewNode::Picker { trigger: PickerTrigger::Button, .. } => Some(self.picker_label(control, item)),
                    _ => None,
                };
                if let Some(label) = ghost.filter(|_| title.is_empty()) {
                    // A ghost text button in an unlabelled field starts its text on the label edge. The face keeps
                    // its width, so the touch target does not shrink.
                    let text_w = self.measure.measure_width(&label, TypeRole::Ui.metrics().size, false, FontWeight::Regular);
                    face.x = label_rect.x - (face.w - text_w).max(0.0) * 0.5;
                }
                let control_h = if matches!(control.as_ref(), ViewNode::TagGroup { .. }) {
                    let target = crate::tokens::pointer_size(28.0, touch);
                    if face.w < target * 2.0 && !title.is_empty() && face.y == rect.y {
                        face = Rect { y: rect.bottom(), ..available };
                    }
                    self.tag_group(control, face, id, item)
                } else {
                    self.control_in(control, face, id, item, ControlPlacement::Field { options });
                    face.h
                };
                let h = face.y - rect.y + control_h + if multiline_h.is_some() { 6.0 } else { 0.0 };
                let h = self.row_notice(notice.as_ref(), Rect { h, ..self.indent(rect, indent.as_deref(), item).0 }, id, item);
                ui::row::workbench_indent(self.scene, self.pal, Rect { h, ..rect }, depth);
                h
            }
            ViewNode::TagGroup { .. } => self.tag_group(node, rect, id, item),
            ViewNode::Notice(notice) => {
                let height = self.notice_row(notice, Rect { y: rect.y + 4.0, ..rect }, id, item);
                if height > 0.0 { height + 8.0 } else { 0.0 }
            }
            ViewNode::Text { label, value, max_lines, .. } => {
                let value = self.value(value, item);
                let Some(value) = value.as_str().filter(|value| !value.trim().is_empty()) else { return 0.0; };
                let mut y = rect.y;
                if let Some(label) = label {
                    let label = self.text(label, item);
                    let tm = TypeRole::Meta.metrics();
                    ui::row::label_with_tip(self.scene, self.pal.fg3, self.measure, Rect { h: tm.line_height, ..rect },
                        &label, tm, FontWeight::Medium, id);
                    y += tm.line_height + 4.0;
                }
                if max_lines.is_some() {
                    return y - rect.y + self.text_flow(Rect { y, ..rect }, id, &[text::Segment::plain(value)], *max_lines, item);
                }
                let tm = TypeRole::Ui.metrics();
                for line in self.measure.wrap_lines(value, rect.w, tm.size, tm.mono, FontWeight::Regular) {
                    ui::label(self.scene, rect.x, y, &line, self.pal.fg1, tm, FontWeight::Regular, rect.w);
                    y += tm.line_height;
                }
                y - rect.y
            }
            ViewNode::SegmentedText { segments, max_lines, .. } => {
                let values = self.value(segments, item);
                let segments: Vec<_> = values.as_array().into_iter().flatten()
                    .filter_map(|segment| serde_json::from_value::<text::Segment>(segment.clone()).ok()).collect();
                self.text_flow(rect, id, &segments, *max_lines, item)
            }
            ViewNode::Caption { label, value, previous_value, badge, action, indent, .. } => {
                let touch = self.touch();
                let row_h = caption_row_height(touch, action.is_some());
                let h = if metrics.has_fields || rect.h > row_h { rect.h } else { row_h };
                let rect = Rect { h, ..rect };
                let (indented, depth) = self.indent(rect, indent.as_deref(), item);
                ui::row::workbench_indent(self.scene, self.pal, rect, depth);
                let label = self.text(label, item);
                let value = self.text(value, item);
                let previous = previous_value.as_deref().map_or(String::new(), |s| self.text(s, item));
                let badge = badge.as_deref().map_or(String::new(), |s| self.text(s, item));
                let hit = scroll_hit_visible(touch, self.body, rect)
                    && action.as_ref().is_some_and(|a| self.bind(id, a, item, Value::Null, None));
                let value_x = if metrics.has_fields { rect.x + metrics.label }
                    else if label.is_empty() { indented.x }
                    else { rect.x + metrics.caption };
                // The caption chevron sits 6 px inside the row edge. Pull it in so its center matches the field
                // options button center.
                let chevron_inset = if action.is_some() { ui::row::options_width(touch) * 0.5 - 6.0 } else { 0.0 };
                ui::row::workbench_caption(self.scene, self.pal, self.measure, Rect { w: rect.w - chevron_inset, ..rect },
                    indented.x, value_x, &label, (&previous, &value), &badge, action.is_some());
                if hit { ui::hit(self.scene, rect, "view:button", id); }
                h
            }
            ViewNode::Stage { .. } => self.stage(node, rect, id, item),
            ViewNode::AspectBox { width_expr, height_expr, boxes_expr, on_select, .. } => {
                let height = (rect.w * 0.75).clamp(96.0, 220.0);
                self.aspect_box(Rect { h: height, ..rect }, id, [width_expr, height_expr, boxes_expr],
                    on_select.as_ref(), item, false);
                height
            }
            ViewNode::Image { src, aspect } => {
                let hash = self.text(src, item);
                if hash.is_empty() { return 0.0; }
                let ratio = attachment_ratio(&self.doc, &hash).or_else(|| aspect.as_deref().and_then(image_aspect))
                    .unwrap_or(1.6);
                let pad = if self.canvas { 8.0 } else { 0.0 };
                let w = if self.scene.viewport_width() < PHONE_BREAKPOINT { rect.w }
                    else { rect.w.min((self.body.h - 48.0).max(1.0) * ratio) };
                let h = w / ratio;
                let top = rect.y;
                let y = if self.canvas && self.scene.viewport_width() >= PHONE_BREAKPOINT {
                    top.max(self.body.y + (self.body.h - h) * 0.5)
                } else { top + pad };
                let rect = Rect::new(rect.x + (rect.w - w) * 0.5, y, w, h);
                self.scene.image_contain(&hash, rect, crate::tokens::R_CARD);
                if scroll_hit_visible(self.touch(), self.body, rect) {
                    ui::hit(self.scene, rect, "view:image", &hash);
                }
                rect.bottom() - top
            }
            ViewNode::Picker { trigger, .. } => {
                let mut face = rect;
                if *trigger == PickerTrigger::Button {
                    // The button text starts on the label edge.
                    let text_w = self.measure.measure_width(&self.picker_label(node, item), TypeRole::Ui.metrics().size, false, FontWeight::Regular);
                    face.w = self.control_width(node, item).min(rect.w);
                    face.x -= (face.w - text_w).max(0.0) * 0.5;
                }
                self.control(node, face, id, item);
                rect.h
            }
            ViewNode::Input { .. } => {
                let height = self.input_height(node, rect.w, id, item);
                let rect = height.map_or(rect, |h| Rect { h, y: rect.y + 6.0, ..rect });
                self.control(node, rect, id, item);
                rect.h + if height.is_some() { 12.0 } else { 0.0 }
            }
            _ => 0.0,
        }
    }

    fn row_notice(&mut self, notice: Option<&ViewNotice>, rect: Rect, id: &str, item: Option<&Value>) -> f32 {
        let Some(notice) = notice else { return rect.h };
        let height = self.notice_row(notice, Rect { y: rect.bottom() + 4.0, ..rect }, &format!("{id}/notice"), item);
        rect.h + if height > 0.0 { height + 8.0 } else { 0.0 }
    }

    /// The width of the status text at the end of a row with its gap.
    fn status_width(&self, row_w: f32, status: &str) -> f32 {
        if status.is_empty() { return 0.0; }
        self.measure.measure_width(status, TypeRole::Meta.metrics().size, false, FontWeight::Regular).min(row_w * 0.25) + 8.0
    }

    fn row_status(&mut self, rect: Rect, status: &str, menu_w: f32) -> f32 {
        if status.is_empty() { return 0.0; }
        let tm = TypeRole::Meta.metrics();
        let width = self.status_width(rect.w, status) - 8.0;
        ui::label_in(self.scene, Rect { x: rect.right() - menu_w - width - 4.0, w: width, ..rect },
            status, self.pal.fg3, tm, FontWeight::Regular, vf_gpui::scene::TextAlign::Right);
        width + 8.0
    }

    fn tag_group(&mut self, node: &ViewNode, rect: Rect, id: &str, item: Option<&Value>) -> f32 {
        let ViewNode::TagGroup { mode, value, options_source, on_change, group_action, add_action, .. } = node else { return rect.h };
        if !self.visible(node, item) || rect.w <= 0.0 { return 0.0; }
        let options = self.choices(&[], Some(options_source), item);
        let value = self.value(value, item);
        let touch = self.touch();
        let size = crate::tokens::pointer_size(28.0, touch);
        let tm = TypeRole::Ui.metrics();
        let gap = 4.0;
        let top = rect.y + (rect.h - size).max(0.0) * 0.5;
        let (mut x, mut y) = (rect.x, top);
        let remove = *mode == TagMode::Removable;
        let measure = self.measure;
        let tag_w = |option: &ChoiceOption| ui::button::button_width(measure, &option.label, tm, 4.0).max(size)
            + if remove { size } else { 0.0 };
        // Wrapped rows start at `left`, which is the first tag after a group button when every tag fits there.
        let mut left = rect.x;
        let mut place = |w: f32, left: f32| {
            let w = w.min(rect.right() - left);
            if x > left && x + w > rect.right() {
                x = left;
                y += size + gap;
            }
            let face = Rect::new(x, y, w, size);
            x += w + gap;
            face
        };
        if let Some(entry) = group_action.as_ref().filter(|a| self.test(a.when.as_deref(), item, true)) {
                let label = self.text(&entry.label, item);
                let face = place(self.ghost_width(&label).max(size), left);
                let widest = options.iter().map(tag_w).fold(size, f32::max);
                if face.right() + gap + widest <= rect.right() { left = face.right() + gap; }
                let all = !options.is_empty() && options.iter().all(|option| choice_selected(&value, &option.value));
                let values = if all { Vec::new() } else { options.iter().map(|o| &o.value).collect() };
                let key = format!("{id}/group");
                let enabled = !self.test(entry.disabled.as_deref(), item, false)
                    && self.bind(&key, &entry.action, item, json!(values), None);
                ui::button::page_button(self.scene, self.pal, face, ButtonKind::Ghost.style().disabled(!enabled),
                    &label, false, ButtonHit { target: Some(face), ..ButtonHit::new(if enabled && scroll_hit_visible(touch, self.body, face) { "view:button" } else { "" }, &key) });
        }
        for (i, option) in options.iter().enumerate() {
            let selected = choice_selected(&value, &option.value);
            if remove && !selected { continue; }
            let face = place(tag_w(option), left);
            let key = format!("{id}/tag/{i}");
            let next = choice_value(&value, Some(&option.value), true, false);
            let enabled = self.bind(&key, on_change, item, next, None) && scroll_hit_visible(touch, self.body, face);
            let ink = ui::chip::tag_face(self.scene, self.pal, face, selected && !remove);
            let ink = if remove { self.pal.fg1 } else { ink };
            let label = Rect { x: face.x + 10.0, w: (face.w - 20.0 - if remove { size } else { 0.0 }).max(0.0), ..face };
            ui::row::label_with_tip(self.scene, ink, self.measure, label, &option.label, tm, FontWeight::Regular, &key);
            if remove {
                let remove = Rect { x: face.right() - size.min(face.w), w: size.min(face.w), ..face };
                ui::button::page_icon_button(self.scene, self.pal, remove, ButtonKind::Ghost.style().disabled(!enabled), Some(IconId::X),
                    ButtonHit { target: Some(remove), ..ButtonHit::new("view:button", &key) }, "Remove");
            } else if enabled {
                ui::hit(self.scene, face, "view:button", &key);
            }
        }
        if let Some(entry) = add_action.as_ref().filter(|a| self.test(a.when.as_deref(), item, true)) {
            let face = place(size, left);
            let key = format!("{id}/add");
            let enabled = !self.test(entry.disabled.as_deref(), item, false)
                && self.bind(&key, &entry.action, item, value, None)
                && scroll_hit_visible(touch, self.body, face);
            ui::button::page_icon_button(self.scene, self.pal, face, ButtonKind::Ghost.style().disabled(!enabled),
                Some(IconId::Plus), ButtonHit { target: Some(face), ..ButtonHit::new(if enabled { "view:button" } else { "" }, &key) },
                &self.text(&entry.label, item));
        }
        y - top + size.max(rect.h)
    }

    /// Draws an item in `full`. A height that has room for the second row of `item_height` puts the controls there.
    fn item(&mut self, node: &ViewNode, full: Rect, id: &str, item: Option<&Value>) -> f32 {
        let ViewNode::Item { title, subtitle, status, leading, value, progress, progress_text, action, actions, selected,
            muted, locked, origin, status_text: suffix, menu_actions, notice, modified, on_reset, .. } = node else { return 0.0 };
        let row_h = self.item_row_height(node, item);
        let stacked = full.h >= row_h + self.item_controls_height() && self.item_stacks(node, full.w, item);
        let rect = if stacked { Rect { h: row_h, ..full } } else { full };
        let stop = self.page.run_action.is_some_and(|(running, _)| running == id) && matches!(action, Some(ViewAction::Run { .. }));
        let title = if stop { "Stop".into() } else { self.text(title, item) };
        self.item_title = Some(title.clone());
        let status_text = status.as_deref().map(|s| self.text(s, item));
        let dot = match status_text.and_then(|s| serde_json::from_value(json!(s)).ok()) {
            Some(ItemStatus::Busy) => {
                self.frame.busy = true;
                Some(StatusDot::Busy((self.page.now_ms % 1000) as f32 * 0.36))
            }
            Some(ItemStatus::Attention) => Some(StatusDot::Attention),
            Some(ItemStatus::Failed) => Some(StatusDot::Failed),
            Some(ItemStatus::Inactive) => Some(StatusDot::Inactive),
            _ => None,
        };
        let act = action.as_ref().is_some_and(|a| self.bind(id, a, item, Value::Null, None));
        let hit = if stop { ButtonHit::new("view:stop", self.stop_payload.as_deref().unwrap_or(&self.instance)) }
            else { ButtonHit::new(if self.collection_row.is_some() { "view:query_row" } else if act && self.frame.narrow_detail && id.starts_with("list") { "view:detail_open" } else if act { "view:button" } else { "" }, id) };
        let touch = self.touch();
        let hit = if scroll_hit_visible(touch, self.body, rect) { hit } else { ButtonHit::new("", id) };
        let mut controls: Vec<_> = actions.iter().enumerate().filter(|(_, node)| self.visible(node, item)).collect();
        let below = if stacked {
            let lead = controls.len() - controls.iter().rev().take_while(|(_, node)| icon_button(node)).count();
            controls.drain(..lead).collect()
        } else { Vec::new() };
        let widths = self.item_control_widths(&controls.iter().map(|(_, node)| *node).collect::<Vec<_>>(), rect.w, item);
        let menu_id = format!("{id}/more");
        let menu = self.action_controls(menu_actions, &menu_id, item);
        let menu_w = if menu.is_empty() { 0.0 } else { crate::tokens::pointer_size(28.0, touch) + 4.0 };
        let suffix = suffix.as_deref().map_or(String::new(), |s| self.text(s, item));
        let suffix_w = self.row_status(rect, &suffix, menu_w);
        let control_w = widths.iter().map(|w| w + 4.0).sum::<f32>() + menu_w + suffix_w;
        let subtitle = self.item_subtitle(subtitle.as_deref(), &title, item);
        let value = value.as_deref().map_or(String::new(), |s| self.text(s, item));
        let progress_text = progress_text.as_deref().map_or(String::new(), |s| self.text(s, item));
        let progress = progress.as_deref().and_then(|s| self.value(s, item).as_f64()).map(|v| v as f32);
        let locked = self.test(locked.as_deref(), item, false);
        let icon = if locked { Some(IconId::Lock) } else { leading.as_deref().and_then(|s| icon_named(&self.text(s, item))) };
        let selected = self.collection_row.unwrap_or_default() || self.test(selected.as_deref(), item, false);
        let leading = if status.is_some() {
            Some(ui::row::RowLeading::Status { dot, icon, has_icon_slot: leading.is_some() || locked })
        } else {
            (leading.is_some() || locked).then(|| icon.map_or(ui::row::RowLeading::EmptyIcon, ui::row::RowLeading::Icon))
        };
        let origin = origin.as_deref().map_or(String::new(), |s| self.text(s, item));
        let changed = self.test(modified.as_deref(), item, false);
        let mark = if !changed { 0.0 } else if on_reset.is_some() { crate::tokens::pointer_size(20.0, touch) } else { 20.0 };
        let (mark, mark_cy) = ui::row::list_row(self.scene, self.pal, self.measure, rect, hit,
            ui::row::ListRow { title: &title, origin: &origin, title_tip: Some(id), subtitle: &subtitle, progress, progress_text: &progress_text,
                inactive: matches!(dot, Some(StatusDot::Inactive)) || self.test(muted.as_deref(), item, false), leading, detail: None, process_count: None,
                value: &value, value_tm: item_value_metrics(&value), status: None, trailing: None,
                external: action.as_ref().is_some_and(ViewAction::opens_url), emphasis: true, selected, hovered: false, control_w, mark, more_h: full.h - rect.h });
        if changed {
            let reset_id = format!("{id}/reset");
            let reset = scroll_hit_visible(touch, self.body, mark)
                && on_reset.as_ref().is_some_and(|reset| self.bind(&reset_id, reset, item, Value::Null, None));
            ui::row::workbench_modified(self.scene, self.pal, mark, mark_cy, reset.then_some(reset_id.as_str()));
        }
        self.control_menu(Rect { x: rect.right() - menu_w + 4.0, w: menu_w - 4.0, ..rect },
            &menu_id, menu, item, Some(IconId::More), false);
        let mut right = rect.right() - menu_w - suffix_w;
        for ((i, node), w) in controls.into_iter().zip(widths).rev() {
            right -= w;
            self.control_in(node, Rect::new(right, rect.y, w, rect.h), &format!("{id}/control/{i}"), item, ControlPlacement::Inline);
            right -= 4.0;
        }
        if !below.is_empty() {
            let x = rect.x + 8.0 + self.item_leading_width(node, item);
            self.item_controls(&below, Rect { x, y: rect.bottom(), w: (rect.right() - 8.0 - x).max(0.0), h: full.h - rect.h }, id, item);
        }
        self.item_title = None;
        self.row_notice(notice.as_ref(), full, id, item)
    }

    /// The second row of an item. Its sliders share the width that the other controls leave.
    fn item_controls(&mut self, controls: &[(usize, &ViewNode)], row: Rect, id: &str, item: Option<&Value>) {
        const GAP: f32 = 8.0;
        let min = crate::tokens::pointer_size(24.0, self.touch());
        let sliders = controls.iter().filter(|(_, node)| inline_slider(node)).count() as f32;
        let width = |draw: &Self, node: &ViewNode| draw.control_width_in(node, item, ControlPlacement::Inline).max(min);
        let fixed: f32 = controls.iter().filter(|(_, node)| !inline_slider(node)).map(|(_, node)| width(self, node)).sum();
        let room = (row.w - GAP * (controls.len() - 1) as f32).max(0.0);
        let slider_min: f32 = controls.iter().filter(|(_, node)| inline_slider(node)).map(|(_, node)| self.item_control_min(node, item)).sum();
        let scale = ((room - slider_min).max(0.0) / fixed.max(1.0)).min(1.0);
        let mut x = row.x;
        for (i, node) in controls {
            let w = if inline_slider(node) { (room - fixed * scale) / sliders } else { width(self, node) * scale };
            let placement = if matches!(node, ViewNode::Toggle { .. }) { ControlPlacement::Field { options: None } }
                else { ControlPlacement::Inline };
            self.control_in(node, Rect { x, w, ..row }, &format!("{id}/control/{i}"), item, placement);
            x += w + GAP;
        }
    }

    fn tile(&mut self, node: &ViewNode, image: Rect, id: &str, item: &Value, cover: bool, any_selected: bool) -> f32 {
        let ViewNode::Item { title, subtitle, image: hash, action, actions, status, leading, progress,
            progress_text, value, selected, muted, locked, origin, status_text, menu_actions, notice, modified, on_reset, .. } = node else { return 0.0 };
        let item = Some(item);
        let touch = self.touch();
        let details = muted.is_some() || locked.is_some() || origin.is_some() || status_text.is_some()
            || !menu_actions.is_empty() || notice.is_some() || status.is_some() || progress.is_some() || progress_text.is_some() || value.is_some()
            || modified.is_some() || on_reset.is_some()
            || actions.iter().any(|node| self.visible(node, item) && !matches!(node, ViewNode::Button { icon: Some(_), .. }));
        let caption_h = if details { self.item_height(node, image.w, item) } else { ui::row::TILE_CAPTION_H };
        let caption = Rect { y: image.bottom() + ui::row::TILE_CAPTION_GAP, h: caption_h, ..image };
        let mut height = caption.bottom() - image.y;
        let bounds = Rect { h: height, ..image };
        if bounds.intersect(self.body).h <= 0.0 && notice.is_none() { return height; }

        let hash = hash.as_deref().map_or(String::new(), |s| self.text(s, item));
        let stop = matches!(action, Some(ViewAction::Run { .. }))
            && self.page.run_action.is_some_and(|(running, _)| running == id);
        let title = if stop { "Stop".into() } else { self.text(title, item) };
        self.item_title = Some(title.clone());
        let active = !details && action.as_ref().is_some_and(|action| self.bind(id, action, item, Value::Null, None));
        self.item_title = None;
        let selected = self.test(selected.as_deref(), item, false);
        ui::row::tile_card(self.scene, self.pal, image, &hash, cover, selected);
        let active = if details {
            let previous_actions = self.frame.actions.len();
            height += self.item(node, caption, id, item) - caption.h;
            self.frame.actions.get(previous_actions).is_some_and(|action| action.id == id)
        } else {
            let subtitle = self.item_subtitle(subtitle.as_deref(), &title, item);
            ui::row::tile_caption(self.scene, self.pal, self.measure, caption, &title, &subtitle);
            active
        };
        let hit = if !details && (active || stop) { bounds } else { image };
        if (!touch || hit.w >= 44.0 && hit.h >= 44.0) && scroll_hit_visible(touch, self.body, hit) {
            if stop { ui::hit(self.scene, hit, "view:stop", self.stop_payload.as_deref().unwrap_or(&self.instance)); }
            else if active { ui::hit(self.scene, hit, "view:button", id); }
            else if !hash.is_empty() { ui::hit(self.scene, hit, "view:image", hash.as_str()); }
        }
        if !details {
            if let Some(icon) = leading.as_deref().and_then(|name| icon_named(&self.text(name, item))) {
                ui::row::tile_badge(self.scene, image, icon);
            }
            let target = crate::tokens::pointer_size(24.0, touch);
            self.item_title = Some(title);
            let controls: Vec<_> = actions.iter().enumerate().filter(|(_, node)| self.visible(node, item)).collect();
            for (slot, (i, control)) in controls.into_iter().enumerate() {
                let key = format!("{id}/control/{i}");
                let check = matches!(control, ViewNode::Button { icon: Some(icon), .. } if icon == "check");
                if check && !touch && !any_selected && !selected {
                    let parent = if active { format!("view:button:{id}") } else { format!("view:image:{hash}") };
                    if self.scene.motion(&parent).hover <= 0.0
                        && self.scene.motion(&format!("view:button:{key}")).hover <= 0.0
                    {
                        continue;
                    }
                }
                let (x, y) = if slot == 0 { (image.x + 2.0, image.y + 2.0) } else {
                    (image.right() - (slot as f32) * target - 2.0, image.bottom() - target - 2.0)
                };
                if x >= image.x && y + target <= image.bottom() && x + target <= image.right() {
                    let rect = Rect::new(x, y, target, target);
                    self.control_in(control, rect, &key, item, ControlPlacement::Tile { selected, enabled: true });
                }
            }
            if let Some(slot) = item.filter(|item| item["pending"] == true && item["task_id"].is_string() && !self.page.offline) {
                let rect = Rect::new(image.right() - target - 2.0, image.y + 2.0, target, target);
                let slot = json!([slot["task_id"], slot["slot_id"]]).to_string();
                let face = rect.centered(24.0, 24.0);
                let pal = ui::row::tile_action_plate(self.scene, self.pal, face, false);
                let hit = if scroll_hit_visible(touch, self.body, rect) { "view:cancel_slot" } else { "" };
                ui::button::page_icon_button(self.scene, &pal, face, ButtonKind::Ghost.style(), Some(IconId::X),
                    ButtonHit { target: Some(rect), ..ButtonHit::new(hit, &slot) }, "Cancel image");
            }
            self.item_title = None;
        }
        height
    }

    fn choices<'a>(&self, options: &'a [ChoiceOption], source: Option<&str>, item: Option<&Value>) -> Cow<'a, [ChoiceOption]> {
        if let Some(source) = source {
            let value = self.value(source, item);
            let options = value.as_array().into_iter().flatten().filter_map(|entry| {
                serde_json::from_value(entry.clone()).ok()
            }).collect();
            Cow::Owned(options)
        } else {
            Cow::Borrowed(options)
        }
    }

    fn choice_menu(&mut self, menu: ChoiceMenu) {
        let touch = self.touch();
        self.frame.live_choice = menu.multiple;
        let footer_gap = 4.0;
        let footer_widths: Vec<_> = menu.footer.iter().map(|(_, node)|
            crate::tokens::pointer_size(self.control_width(node, menu.item.as_ref()), touch)).collect();
        let footer_total: f32 = footer_widths.iter().sum();
        let footer_gaps = footer_widths.len().saturating_sub(1) as f32 * footer_gap;
        let width = if footer_widths.is_empty() { menu.rect.w } else { menu.rect.w.max(footer_total + footer_gaps + 8.0) };
        let anchor = Rect { x: menu.rect.right() - width, w: width, ..menu.rect };
        let layout = ui::row::choice_menu_layout(self.page_body, anchor, menu.rows.len().max(menu.controls.len()),
            menu.search, !menu.footer.is_empty(), touch, self.page.interaction.menu_scroll);
        if layout.bounds.h <= 0.0 { return; }
        let prior = self.scene.layer();
        self.scene.set_layer(vf_gpui::scene::LayerId::Overlay);
        ui::row::choice_menu_surface(self.scene, self.pal, self.plates, layout.bounds);
        self.scene.push_clip(layout.bounds);
        if let Some(rect) = layout.search {
            let focused = !touch || self.page.interaction.menu_search_focused;
            ui::input::page_text_field(self.scene, self.pal, self.measure, rect, &menu.id,
                &self.page.interaction.menu_query, "Search options", focused, false, false, false);
            ui::hit(self.scene, rect, "view:menu_search", &menu.id);
        }
        self.scene.push_clip(layout.rows);
        if menu.rows.is_empty() && menu.controls.is_empty() {
            ui::row::section_header(self.scene, self.pal, layout.rows, "No matching options");
        }
        for i in layout.visible.clone() {
            let rect = Rect::new(layout.rows.x, layout.rows.y + i as f32 * layout.row_h - layout.scroll,
                layout.rows.w, layout.row_h);
            if let Some((id, control)) = menu.controls.get(i) {
                self.control_in(control, rect, id, menu.item.as_ref(), ControlPlacement::Menu);
                continue;
            }
            let row = &menu.rows[i];
            let enabled = menu.enabled && (!touch || rect.intersect(layout.rows).h >= layout.row_h) && {
                let value = choice_value(&menu.value, row.option.as_deref(), menu.multiple, menu.clearable);
                self.bind(&row.key, &menu.action, menu.item.as_ref(), value, None)
            };
            if enabled && menu.multiple && row.option.is_some() {
                self.frame.actions.last_mut().unwrap().keep_menu_open = true;
            }
            ui::row::choice_menu_row(self.scene, self.pal, self.measure, rect, &row.label,
                row.badge.as_deref(), enabled.then_some(ButtonHit::new("view:button", &row.key)), row.selected);
        }
        self.scene.pop_clip();
        if let Some(footer) = layout.footer {
            let available = (footer.w - footer_gaps).max(0.0);
            let scale = (available / footer_total).min(1.0);
            let extra = (available - footer_total).max(0.0) / footer_widths.len() as f32;
            let mut x = footer.x;
            for ((id, node), preferred) in menu.footer.into_iter().zip(footer_widths) {
                let w = preferred * scale + extra;
                self.control(&node, Rect::new(x, footer.y, w, footer.h), &id, menu.item.as_ref());
                x += w + footer_gap;
            }
        }
        self.scene.pop_clip();
        self.scene.set_layer(prior);
        self.frame.choice_scroll = Some((layout.bounds, layout.max_scroll));
    }

    fn control_menu(&mut self, rect: Rect, id: &str, controls: Vec<(String, ViewNode)>,
        item: Option<&Value>, icon: Option<IconId>, modified: bool) {
        if controls.is_empty() { return; }
        let open = self.page.interaction.menu.as_deref().is_some_and(|menu|
            menu == id || menu.strip_prefix(id).is_some_and(|tail| tail.starts_with('/')));
        let target = ui::row::page_control_target(rect, self.touch());
        let hit = ButtonHit { target: Some(target), ..ButtonHit::new("view:menu", id) };
        if let Some(picker) = &self.page.interaction.picker
            && let Some((key, node @ ViewNode::Picker { .. })) = controls.iter().find(|(key, _)| *key == picker.id)
            && scroll_hit_visible(self.touch(), self.body, target)
        {
            self.picker = Some(picker::Picker { node: node.clone(), id: key.clone(), anchor: target, item: item.cloned() });
        }
        let style = ButtonKind::Ghost.style().focused(self.page.interaction.focus.as_deref() == Some(id));
        if icon.is_some() && scroll_hit_visible(self.touch(), self.body, target) {
            ui::button::page_icon_button(self.scene, self.pal, rect, style, icon, hit, "More actions");
        }
        if modified {
            self.scene.dot(rect.right() - 6.0, rect.y + rect.h * 0.5 - 6.0, 2.0, self.pal.marker, 1.0, 0.0);
        }
        if open && (!self.in_scroll_column || target.intersect(self.body).h > 0.0) {
            let width = controls.iter().map(|(_, node)| self.control_width(node, item) + 16.0)
                .fold(160.0, f32::max).min(self.page_body.w);
            let y = self.frame.footer.filter(|_| id.starts_with("footer/")).map_or(rect.y, |footer| footer.y);
            self.menu = Some(ChoiceMenu {
                rect: Rect { x: rect.right() - width, y, w: width, ..rect },
                id: id.into(), rows: Vec::new(), controls,
                action: ViewAction::SetLocal { key: String::new(), value: None, scroll_to: None },
                value: Value::Null, multiple: false, clearable: false, enabled: true,
                footer: Vec::new(), item: item.cloned(), search: false,
            });
        }
    }

    fn action_controls(&self, actions: &[ViewActionItem], id: &str, item: Option<&Value>) -> Vec<(String, ViewNode)> {
        actions.iter().enumerate().filter(|(_, entry)| self.test(entry.when.as_deref(), item, true))
            .map(|(i, entry)| (format!("{id}/{i}"), ViewNode::Button {
                label: entry.label.clone(), disabled: entry.disabled.clone(), selected: None, action: Some(entry.action.clone()),
                primary: false, variant: ButtonVariant::Ghost, icon: None, when: None, menu_actions: Vec::new(),
            })).collect()
    }

    fn choice_inline_width(&self, labels: &[&str], multiple: bool, touch: bool) -> Option<f32> {
        if multiple && (1..=8).contains(&labels.len()) {
            Some(ui::row::choice_pills_width(self.measure, labels, touch))
        } else if !multiple && (2..=6).contains(&labels.len())
            && labels.iter().all(|label| !label.contains(" / ")) {
            Some(ui::toggle::segmented_width_for_pointer(self.measure, labels, touch))
        } else {
            None
        }
    }

    fn control_width(&self, node: &ViewNode, item: Option<&Value>) -> f32 {
        self.control_width_in(node, item, ControlPlacement::Default)
    }

    fn control_width_in(&self, node: &ViewNode, item: Option<&Value>, placement: ControlPlacement) -> f32 {
        match node {
            ViewNode::Toggle { .. } => 44.0,
            ViewNode::Button { label, action, primary, variant, icon, menu_actions, .. } => {
                if self.menu_only(node, item) { return crate::tokens::pointer_size(28.0, self.touch()); }
                let button = if icon.is_some() { crate::tokens::pointer_size(24.0, self.touch()) }
                    else { ui::button::button_width(self.measure, &self.text(label, item), TypeRole::Ui.metrics(), 5.0) };
                button + if self.has_menu(menu_actions, item) {
                    crate::tokens::pointer_size(28.0, self.touch())
                } else { 0.0 }
                    + if action.as_ref().is_some_and(ViewAction::opens_url) { 16.0 } else { 0.0 }
                    + if self.page.compose_new_session && (*primary || *variant == ButtonVariant::Primary) && matches!(action, Some(ViewAction::Compose { .. })) {
                        ui::button::button_width(self.measure, "In new session", TypeRole::Ui.metrics(), 5.0) + 6.0
                    } else { 0.0 }
            }
            ViewNode::Number { unit: Some(unit), .. } if matches!(placement, ControlPlacement::Inline) => {
                let unit = self.text(unit, item);
                self.readout_width(node, item, 14.0) + 8.0 + self.measure.measure_width(&unit, TypeRole::Ui.metrics().size, false, FontWeight::Regular)
            }
            ViewNode::Number { .. } | ViewNode::Input { .. } => 160.0,
            ViewNode::Choice { value, options, options_source, multiple, clearable, footer_actions, placeholder, .. } => {
                let options = self.choices(options, options_source.as_deref(), item);
                let labels: Vec<_> = options.iter().take(9).map(|option| option.label.as_str()).collect();
                let touch = self.touch();
                let menu = *clearable || footer_actions.iter().any(|node| self.visible(node, item))
                    || options.iter().any(|option| option.badge.is_some());
                let value = self.value(value, item);
                let (selected, has_pick) = self.choice_label(&options, &value, *multiple, placeholder.as_deref(), item);
                let lead = matches!(placement, ControlPlacement::Lead | ControlPlacement::LeadModified);
                let tm = TypeRole::Ui.metrics();
                let dropdown = if lead {
                    crate::tokens::pointer_size(self.measure.measure_width(&selected, tm.size, false, FontWeight::Medium) + ui::chip::CHOICE_CHROME_WIDTH, touch).ceil()
                } else {
                    (self.measure.measure_width(&selected, tm.size, false, FontWeight::Regular) + ui::chip::CHOICE_CHROME_WIDTH).max(114.0)
                };
                self.choice_inline_width(&labels, *multiple, touch)
                    .filter(|_| (!lead || options_source.is_none()) && (has_pick || placeholder.is_none()))
                    .map_or(dropdown, |width| {
                        let trigger = if menu { crate::tokens::pointer_size(24.0, touch) + 4.0 } else { 0.0 };
                        if lead { width + trigger } else { (width + trigger).max(if *multiple { 114.0 } else { 100.0 }) }
                    })
            }
            ViewNode::Picker { trigger: PickerTrigger::Button, .. } =>
                crate::tokens::pointer_size(self.ghost_width(&self.picker_label(node, item)), self.touch()),
            _ => 114.0,
        }
    }

    fn control(&mut self, node: &ViewNode, rect: Rect, id: &str, item: Option<&Value>) {
        self.control_in(node, rect, id, item, ControlPlacement::Default);
    }

    fn control_in(&mut self, node: &ViewNode, rect: Rect, id: &str, item: Option<&Value>, placement: ControlPlacement) {
        if !self.visible(node, item) { return; }
        let pal = self.pal;
        let cy = rect.y + rect.h * 0.5;
        let touch = self.touch();
        let target = ui::row::page_control_target(rect, touch);
        let inactive = matches!(placement, ControlPlacement::Inactive | ControlPlacement::Tile { enabled: false, .. });
        let hittable = !inactive && (!self.in_scroll_column || scroll_hit_visible(touch, self.body, target));
        match node {
            ViewNode::Picker { .. } => self.picker_trigger(node, target, id, item, hittable,
                matches!(placement, ControlPlacement::LeadModified)),
            ViewNode::Button { label, disabled, menu_actions, .. } if self.menu_only(node, item) => {
                let id = format!("{id}/menu");
                let controls = self.action_controls(menu_actions, &id, item);
                let enabled = !inactive && !self.test(disabled.as_deref(), item, false);
                if matches!(placement, ControlPlacement::Menu) {
                    ui::row::choice_menu_row(self.scene, pal, self.measure, rect, &self.text(label, item), None,
                        (enabled && hittable).then_some(ButtonHit::new("view:menu", &id)), false);
                } else if !enabled {
                    ui::button::page_icon_button(self.scene, pal, rect, ButtonKind::Ghost.style().disabled(true),
                        Some(IconId::More), ButtonHit::new("", &id), "More actions");
                }
                let icon = (!matches!(placement, ControlPlacement::Menu)).then_some(IconId::More);
                if enabled { self.control_menu(rect, &id, controls, item, icon, false); }
            }
            ViewNode::Button { label, action, primary, variant, icon, disabled, selected, menu_actions, .. } => {
                let Some(action) = action else { return };
                let primary = *primary || *variant == ButtonVariant::Primary;
                let stop = matches!(action, ViewAction::Run { .. }) && self.page.run_action.is_some_and(|(running, _)|
                    if self.page.global && running == PRIMARY_ACTION {
                        !self.stop_drawn && self.primary_run.is_some_and(|(button, footer)| button == node && (!footer || id == PRIMARY_ACTION))
                    } else { running == id || !self.page.global && (primary || id == PRIMARY_ACTION) });
                if stop {
                    self.stop_drawn |= hittable;
                    if matches!(placement, ControlPlacement::Menu) {
                        ui::row::choice_menu_row(self.scene, pal, self.measure, rect, "Stop", None,
                            hittable.then_some(ButtonHit::new("view:stop", self.stop_payload.as_deref().unwrap_or(&self.instance))), false);
                    } else {
                        ui::button::page_button(self.scene, pal, rect, ButtonKind::Secondary.style(), "Stop", false,
                            ButtonHit { target: Some(target), ..ButtonHit::new(if hittable { "view:stop" } else { "" }, self.stop_payload.as_deref().unwrap_or(&self.instance)) });
                    }
                    return;
                }
                let label = self.text(label, item);
                let off = inactive || self.test(disabled.as_deref(), item, false);
                let action_name = if hittable && !off { "view:button" } else { "" };
                let enabled = !off && self.bind(id, action, item, Value::Null, None);
                if enabled {
                    let act = self.frame.actions.last_mut().unwrap();
                    act.button_label = Some(label.clone());
                    act.disabled = disabled.clone();
                }
                let kind = if primary || id == "footer/primary" && *variant != ButtonVariant::Ghost { ButtonKind::Primary }
                    else if icon.is_some() || *variant == ButtonVariant::Ghost { ButtonKind::Ghost }
                    else { ButtonKind::Secondary };
                let mut style = kind.style().disabled(!enabled);
                style.selected = self.test(selected.as_deref(), item, false);
                let dismiss = matches!(placement, ControlPlacement::Notice)
                    && matches!(label.trim().to_ascii_lowercase().as_str(), "dismiss" | "close" | "hide" | "cancel");
                if kind == ButtonKind::Ghost && icon.is_none() && !primary && !id.starts_with("footer/secondary/") && !dismiss {
                    style = style.link_ink();
                }
                if rect.h < 28.0 { style = style.compact(); }
                let menu_id = format!("{id}/menu");
                let controls = self.action_controls(menu_actions, &menu_id, item);
                if matches!(placement, ControlPlacement::Menu) {
                    let w = if controls.is_empty() { 0.0 } else { ui::row::options_width(touch) };
                    ui::row::choice_menu_row(self.scene, pal, self.measure, Rect { w: rect.w - w, ..rect },
                        &label, None, (enabled && hittable).then_some(ButtonHit::new("view:button", id)), style.selected);
                    self.control_menu(Rect { x: rect.right() - w, w, ..rect }, &menu_id, controls, item, Some(IconId::ChevDown), false);
                    return;
                }
                if !controls.is_empty() {
                    let w = crate::tokens::pointer_size(28.0, touch).min(rect.w * 0.5);
                    let split = Rect { x: rect.right() - w, w, ..rect };
                    let face = Rect { w: rect.w - w, ..rect };
                    let main = ButtonHit { target: Some(face), ..ButtonHit::new(if enabled { action_name } else { "" }, id) };
                    let arrow = ButtonHit { target: Some(split), ..ButtonHit::new(if hittable { "view:menu" } else { "" }, &menu_id) };
                    let focused = self.page.interaction.focus.as_deref().is_some_and(|key| key == id || key == menu_id);
                    let (face, ink) = ui::button::split_button(self.scene, pal, rect, w, style.focused(focused),
                        main, arrow.tip("More actions", None), true);
                    if let Some(icon) = icon.as_deref().and_then(icon_named) {
                        self.scene.icon(icon, face.centered(12.0, 12.0), if enabled { ink } else { pal.fg3 }, vf_gpui::scene::ICON_STROKE);
                    } else {
                        ui::label_in(self.scene, face.inset(5.0, 0.0), &label, if enabled { ink } else { pal.fg3 },
                            TypeRole::Ui.metrics(), FontWeight::Medium, vf_gpui::scene::TextAlign::Center);
                    }
                    if !inactive { self.control_menu(split, &menu_id, controls, item, None, false); }
                    return;
                }
                if let Some(icon) = icon.as_deref().and_then(icon_named) {
                    let face = Rect::new(rect.x + (rect.w - 24.0) * 0.5, cy - 12.0, 24.0, 24.0);
                    let tile_pal;
                    let pal = if let ControlPlacement::Tile { selected, .. } = placement {
                        style.selected = selected;
                        tile_pal = ui::row::tile_action_plate(self.scene, pal, face, selected);
                        &tile_pal
                    } else { pal };
                    let icon = (!matches!(placement, ControlPlacement::Tile { selected: false, .. }) || icon != IconId::Check)
                        .then_some(icon);
                    ui::button::page_icon_button(self.scene, pal, face, style, icon,
                        ButtonHit { target: Some(target), ..ButtonHit::new(action_name, id) }, &label);
                } else if self.page.compose_new_session && primary && matches!(action, ViewAction::Compose { .. }) {
                    let gap = 6.0;
                    let extra = ui::button::button_width(self.measure, "In new session", TypeRole::Ui.metrics(), 5.0);
                    let mut secondary = ButtonKind::Secondary.style().disabled(!enabled);
                    if rect.h < 28.0 { secondary = secondary.compact(); }
                    let extra = extra.min((rect.w - gap) * 0.65);
                    let first = Rect { w: (rect.w - gap - extra).max(0.0), ..rect };
                    let second = Rect { x: first.right() + gap, w: extra, ..rect };
                    ui::button::page_button(self.scene, pal, first, style, &label, false,
                        ButtonHit { target: Some(ui::row::page_control_target(first, touch)), ..ButtonHit::new(action_name, id) });
                    ui::button::page_button(self.scene, pal, second, secondary,
                        "In new session", false, ButtonHit { target: Some(ui::row::page_control_target(second, touch)),
                            ..ButtonHit::new(if hittable && !off { "view:compose_new" } else { "" }, id) });
                } else {
                    let hit = ButtonHit { target: Some(target), ..ButtonHit::new(action_name, id) };
                    ui::button::page_button(self.scene, pal, rect, style, &label, action.opens_url(), hit);
                }
            }
            ViewNode::Toggle { value, on_change } => {
                let on = self.value(value, item).as_bool().unwrap_or_default();
                let enabled = !inactive && self.bind(id, on_change, item, json!(!on), None);
                let edge = if matches!(placement, ControlPlacement::Field { .. }) { rect.x + ui::toggle::SWITCH_W } else { rect.right() };
                ui::toggle::switch(self.scene, pal, ControlSurface::Paper, edge, cy, if on { 1.0 } else { 0.0 }, if enabled { 1.0 } else { 0.42 });
                if enabled && hittable { ui::hit(self.scene, target, "view:button", id); }
            }
            ViewNode::Choice { value, options, options_source, on_change, multiple, placeholder, clearable, footer_actions, .. } => {
                let options = self.choices(options, options_source.as_deref(), item);
                let value = self.value(value, item);
                let selected = |option: &str| choice_selected(&value, option);
                let picked = options.iter().position(|o| selected(&o.value));
                let footer: Vec<_> = footer_actions.iter().enumerate().filter(|(_, node)| self.visible(node, item))
                    .map(|(i, node)| (format!("{id}/footer/{i}"), node.clone())).collect();
                let busy = self.page.busy_action.is_some_and(|(instance, pending)| {
                    instance == self.instance && pending.strip_prefix(id).is_some_and(|tail| tail.starts_with('/'))
                });
                self.frame.busy |= busy;
                let enabled = !inactive && (!options.is_empty() || !footer.is_empty() || *clearable && !value.is_null())
                    && !(on_change.is_invoke() && (self.page.invokes_disabled() || self.page.busy_action.is_some()));
                let has_menu_actions = !footer.is_empty() || *clearable || options.iter().any(|option| option.badge.is_some());
                let trigger = ui::row::options_width(touch);
                let (inline_rect, options_rect) = match placement {
                    ControlPlacement::Field { options } => (rect, options),
                    _ if has_menu_actions => (Rect { w: rect.w - trigger - 4.0, ..rect },
                        Some(Rect::new(rect.right() - trigger, rect.y, trigger, rect.h))),
                    _ => (rect, None),
                };
                let labels: Vec<_> = options.iter().take(9).map(|option| option.label.as_str()).collect();
                let lead = matches!(placement, ControlPlacement::Lead | ControlPlacement::LeadModified);
                let inline_width = self.choice_inline_width(&labels, *multiple, touch).filter(|&width|
                    !matches!(placement, ControlPlacement::LeadModified) &&
                    (!lead || options_source.is_none()) && (picked.is_some() || placeholder.is_none()) && width <= inline_rect.w
                    && (!has_menu_actions || options_rect.is_some()));
                if let Some(width) = inline_width {
                    let inline_rect = if matches!(placement, ControlPlacement::Field { .. } | ControlPlacement::Lead) {
                        Rect { w: width, ..inline_rect }
                    } else { inline_rect };
                    let keys: Vec<_> = (0..options.len()).map(|i| format!("{id}/{i}")).collect();
                    let segments: Vec<_> = labels.iter().zip(&keys).map(|(label, key)| (*label, key.as_str())).collect();
                    let raw = if touch && !multiple { Rect { y: cy - 22.0, h: 44.0, ..inline_rect } } else { inline_rect };
                    let hittable = enabled && scroll_hit_visible(touch, self.body, raw);
                    let action = if hittable { "view:button" } else { "" };
                    if *multiple {
                        let pills = Rect { x: inline_rect.right() - width, w: width, ..inline_rect };
                        ui::row::choice_pills(self.scene, pal, self.measure, pills, &segments, touch, action,
                            |i| selected(&options[i].value));
                    } else {
                        ui::toggle::segmented_for_pointer(self.scene, pal, ControlSurface::Paper, self.measure, inline_rect.right(), cy,
                            &segments, picked.unwrap_or(usize::MAX), picked.unwrap_or_default() as f32, action, touch);
                    }
                    if hittable {
                        for (option, key) in options.iter().zip(keys) {
                            let next = choice_value(&value, Some(&option.value), *multiple, *clearable);
                            self.bind(&key, on_change, item, next, None);
                        }
                    }
                    if !has_menu_actions { return; }
                }
                let open = !inactive && (enabled || *multiple && busy) && self.page.interaction.menu.as_deref() == Some(id);
                let (anchor, hittable) = if let Some(target) = options_rect.filter(|_| inline_width.is_some()) {
                    let hittable = scroll_hit_visible(touch, self.body, target);
                    let face = Rect { x: target.x + (target.w - 24.0) * 0.5, w: 24.0, ..target };
                    let hit = ButtonHit { target: Some(target), ..ButtonHit::new(if enabled && hittable { "view:menu" } else { "" }, id) };
                    ui::button::options_button(self.scene, pal, face, hit, enabled);
                    (target, hittable)
                } else {
                    let (label, has_pick) = self.choice_label(&options, &value, *multiple, placeholder.as_deref(), item);
                    let truncated = ui::chip::choice_chip(self.scene, pal, self.measure, rect, &label, lead, open,
                        !has_pick, matches!(placement, ControlPlacement::LeadModified));
                    let hittable = scroll_hit_visible(touch, self.body, target);
                    let action = if enabled && hittable { "view:menu" } else { "" };
                    if truncated && hittable {
                        ui::hit_with_tooltip(self.scene, target, action, id, label, None);
                    } else {
                        ui::hit(self.scene, target, action, id);
                    }
                    (target, hittable)
                };
                if !open || !hittable || anchor.intersect(self.body).h <= 0.0 { return; }
                let search = options.len() > 8;
                let query = self.page.interaction.menu_query.to_lowercase();
                let mut rows: Vec<_> = options.iter().enumerate()
                    .filter(|(_, o)| query.is_empty() || o.label.to_lowercase().contains(&query)
                        || o.value.to_lowercase().contains(&query)
                        || o.badge.as_ref().is_some_and(|badge| badge.to_lowercase().contains(&query)))
                    .map(|(i, o)| ChoiceRow { label: o.label.clone(), badge: o.badge.clone(), key: format!("{id}/option/{i}"),
                        selected: selected(&o.value), option: Some(o.value.clone()) })
                    .collect();
                if *clearable && !value.is_null() && (query.is_empty() || "clear".contains(&query)) {
                    rows.insert(0, ChoiceRow { label: "Clear".into(), badge: None, key: format!("{id}/clear"),
                        selected: false, option: None });
                }
                self.menu = Some(ChoiceMenu { rect: anchor, id: format!("search/{id}"), rows, action: on_change.clone(),
                    value, multiple: *multiple, clearable: *clearable, enabled, footer, item: item.cloned(), search, controls: Vec::new() });
            }
            ViewNode::Input { value, placeholder, multiline, mono, on_submit, on_change, .. } => {
                let value = self.value(value, item);
                let enabled = self.bind(id, on_submit, item, value.clone(), Some(InputKind::Text { multiline: *multiline }));
                if enabled { self.frame.actions.last_mut().unwrap().on_change = on_change.clone(); }
                let placeholder = placeholder.as_deref().map_or(String::new(), |s| self.text(s, item));
                self.text_field(rect, id, value.as_str().unwrap_or_default(), &placeholder, enabled, *mono, *multiline);
            }
            ViewNode::Number { value, min, max, step, unit, on_change, placeholder, clearable, marks, inline } => {
                let readout_w = self.readout_width(node, item, 4.0);
                let value = self.value(value, item);
                let slider_range = number_slider(*min, *max, *step);
                let step = step.filter(|s| *s > 0.0 && s.is_finite()).unwrap_or(1.0);
                let in_field = matches!(placement, ControlPlacement::Field { .. }) && (!inline || rect.w < 148.0);
                let unit = if matches!(placement, ControlPlacement::PairedNumber) { String::new() }
                    else { unit.as_deref().map_or(String::new(), |s| self.text(s, item)) };
                let named_inline = matches!(placement, ControlPlacement::Inline) && !unit.is_empty() && !inline;
                let number = if named_inline {
                    let tm = TypeRole::Ui.metrics();
                    let label_w = self.measure.measure_width(&unit, tm.size, false, FontWeight::Regular);
                    let min_box = crate::tokens::pointer_size(READOUT_WIDTH, touch).min(rect.w);
                    let w = (rect.w - label_w - 8.0).clamp(min_box, self.readout_width(node, item, 14.0).min(rect.w));
                    let x = rect.right() - w;
                    ui::label(self.scene, rect.x, cy - tm.line_height * 0.5, &unit, pal.fg3,
                        tm, FontWeight::Regular, (x - rect.x - 8.0).max(0.0));
                    Rect { x, w, ..rect }
                } else if in_field { Rect { w: rect.w.min(NUMBER_WIDTH), ..rect } } else { rect };
                let slider = if in_field {
                    let x = number.right() + 8.0;
                    Rect::new(x, rect.y, (rect.right() - x).clamp(0.0, 88.0), rect.h)
                } else { Rect { w: rect.w - readout_w, ..rect } };
                let bounded = slider_range.filter(|_| !named_inline && slider.w >= 44.0);
                let track = bounded.map(|_| if in_field { ui::input::slider_track(slider) } else { ui::input::number_track(rect, readout_w) });
                let marks: Vec<_> = bounded.and_then(|(lo, hi)| {
                    let marks = self.value(marks.as_deref()?, item);
                    Some(marks.as_array()?.iter().filter_map(|mark| {
                        let value = mark["value"].as_f64().filter(|v| (lo..=hi).contains(v))?;
                        Some((value, mark["label"].as_str().map(str::to_owned), mark["emphasis"] == true))
                    }).collect())
                }).unwrap_or_default();
                let kind = InputKind::Number { min: *min, max: *max, step, track, clearable: *clearable,
                    marks: marks.iter().map(|(value, _, _)| *value).collect() };
                let enabled = self.bind(id, on_change, item, value.clone(), Some(kind));
                let n = self.page.interaction.drag.as_ref().filter(|(act, _)| act.id == id).map(|(_, value)| *value)
                    .or_else(|| value.as_f64()).unwrap_or(min.unwrap_or_default());
                let editing = self.page.interaction.edit.as_ref().is_some_and(|(act, _)| act.id == id);
                let digits = if bounded.is_some() && !in_field || matches!(placement, ControlPlacement::Inline) { step_text(n, step) } else { n.to_string() };
                let text = if named_inline || unit.is_empty() { digits } else { format!("{digits} {unit}") };
                let unset = value.is_null() && (placeholder.is_some() || *clearable);
                let fraction = bounded.zip(track).filter(|_| !editing && !unset)
                    .map(|((lo, hi), track)| (((n - lo) / (hi - lo)).clamp(0.0, 1.0) as f32, track));
                if let Some((fraction, track)) = fraction.filter(|_| !in_field) {
                    ui::input::number_field(self.scene, pal, rect, track, fraction, &text, id,
                        enabled, self.page.interaction.focus.as_deref() == Some(id));
                    let value_rect = Rect::new(rect.right() - readout_w, rect.y, readout_w, rect.h);
                    ui::hit(self.scene, slider, if enabled && hittable { "view:slide" } else { "" }, id);
                    ui::hit(self.scene, value_rect, if enabled && hittable { "view:edit" } else { "" }, id);
                } else {
                    let placeholder = placeholder.as_deref().map_or(String::new(), |s| self.text(s, item));
                    self.text_field(number, id, if unset { "" } else { &text }, &placeholder, enabled, true, false);
                    if let Some((fraction, track)) = fraction {
                        ui::input::slider(self.scene, pal, track, fraction, enabled);
                        ui::hit(self.scene, slider, if enabled && hittable { "view:slide" } else { "" }, id);
                    }
                }
                if let Some(((_, track), (lo, hi))) = fraction.zip(bounded) {
                    for (value, label, emphasis) in marks {
                        let x = track.x + track.w * ((value - lo) / (hi - lo)) as f32;
                        ui::input::slider_mark(self.scene, pal, track, x, emphasis);
                        // On touch the whole slider is the target, and a drag snaps to its marks.
                        if hittable && !touch && (enabled || label.is_some()) {
                            let mark = Rect::new(x - 3.0, slider.y, 6.0, slider.h).intersect(slider);
                            let hit_id = format!("view:mark:{id}/{value}");
                            if let Some(label) = label { self.scene.tooltip(&hit_id, label, None); }
                            self.scene.push_hit(vf_gpui::input::HitRegion {
                                id: hit_id, rect: mark, payload: id.into(),
                                cursor: if enabled { vf_gpui::input::CursorKind::Pointer } else { vf_gpui::input::CursorKind::Default },
                                action: if enabled { "view:slide".into() } else { String::new() },
                            });
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn choice_path_width(&self, node: &ViewNode, item: Option<&Value>) -> Option<f32> {
        let ViewNode::Choice { options, options_source, value, placeholder, multiple: false, .. } = node else { return None };
        let options = self.choices(options, options_source.as_deref(), item);
        let (label, _) = self.choice_label(&options, &self.value(value, item), false, placeholder.as_deref(), item);
        label.contains(" / ").then(|| self.measure.measure_width(&label, TypeRole::Ui.metrics().size, false, FontWeight::Regular)
            + ui::chip::CHOICE_CHROME_WIDTH)
    }

    fn choice_label(&self, options: &[ChoiceOption], value: &Value, multiple: bool, placeholder: Option<&str>, item: Option<&Value>) -> (String, bool) {
        let mut selection = options.iter().filter(|option| choice_selected(value, &option.value));
        let Some(first) = selection.next() else {
            let fallback = if options.is_empty() { "No options" } else { "Choose" };
            return (placeholder.map(|s| self.text(s, item)).filter(|s| !s.is_empty()).unwrap_or_else(|| fallback.into()), false);
        };
        if multiple && let Some(second) = selection.next() {
            let more = selection.count();
            return (if more > 0 { format!("{}, {} +{more}", first.label, second.label) }
                else { format!("{}, {}", first.label, second.label) }, true);
        }
        (first.label.clone(), true)
    }

    fn text_field(&mut self, rect: Rect, id: &str, value: &str, placeholder: &str, enabled: bool, mono: bool, multiline: bool) {
        let edit = self.page.interaction.edit.as_ref().filter(|(act, _)| enabled && act.id == id);
        let text = edit.map_or(value, |(_, draft)| draft);
        let touch = self.touch();
        let h = if multiline { rect.h } else if touch { 44.0 } else { 28.0 };
        let face = Rect { y: rect.y + (rect.h - h) * 0.5, h, ..rect };
        ui::input::page_text_field(self.scene, self.pal, self.measure, face, id, text, placeholder, edit.is_some(), !enabled, mono, multiline);
        let target = ui::row::page_control_target(face, touch);
        let hittable = !self.in_scroll_column || scroll_hit_visible(touch, self.body, target);
        if enabled && hittable { ui::hit(self.scene, target, "view:edit", id); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::{anchor::DomAnchorKind, scene::DrawCommand, text::CachedTextMeasurer};
    use vf_harness_proto::view::ViewKind;

    #[test]
    fn long_selector_keeps_its_prefix_and_names_the_ellipsized_choice() {
        let label = "Prefix / Very Long Name With Many Words";
        let view = serde_json::from_value(json!({"id":"selectors","title":"Selectors","spec":{"sections":[
            {"kind":"section","lead":{"kind":"choice","value":"1","placeholder":label,"options":[
                {"value":"a","label":"A"}],"on_change":{"kind":"set_local","key":"selection"}}}
        ]}})).unwrap();
        let mut app = crate::app::VfWebApp::new(ThemeMode::Light, false);
        let scene = draw_at_width(&mut app, view, false, 180.0);
        let hit = scene.hit_regions.iter().find(|hit| hit.payload == "s0/lead").unwrap();
        let prefix_x = scene.all_commands().find_map(|command| match command {
            DrawCommand::Text { text, x, .. } if text == "Prefix / " => Some(*x),
            _ => None,
        }).expect("prefix survives truncation");
        assert_eq!(prefix_x, hit.rect.x + 10.0);
        assert!(scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text.ends_with('…'))));
        assert_eq!(scene.tooltips[&hit.id].label, label);
    }

    #[test]
    fn long_removable_tags_wrap_and_the_remove_target_is_separate() {
        let change = json!({"kind":"set_local","key":"selected","value":"$local.value"});
        let mut app = crate::app::VfWebApp::new(ThemeMode::Light, false);
        let labels: Vec<_> = (0..5).map(|i| json!({"value":i.to_string(),"label":format!("Long descriptive category {i}")})).collect();
        app.state.plugin_view_data.insert("studio".into(), json!({"live_state":{"labels":labels,"selected":["0","1","2","3","4"]}}));
        let view = serde_json::from_value(json!({"id":"tags","title":"Tags","data":{"labels":"state.labels","selected":"state.selected"},"spec":{"sections":[
            {"kind":"section","children":[{"kind":"tag_group","mode":"removable",
                "value":"$doc.selected","options_source":"$doc.labels","on_change":change},
                {"kind":"field","label":"","control":{"kind":"button","label":"Next","action":change}}]}
        ]}})).unwrap();
        let scene = draw_page(&mut app, view, false, 390.0, 844.0, true);
        let removes: Vec<_> = scene.hit_regions.iter().filter(|hit| hit.payload.contains("/tag/")).collect();
        assert_eq!(removes.len(), 5);
        assert!(removes.windows(2).all(|pair| pair[0].rect.bottom() < pair[1].rect.y));
        let first = &removes[0].rect;
        assert!(first.w >= 44.0 && first.h >= 44.0);
        let y = first.y + first.h * 0.5;
        let pointer = vf_gpui::input::hit_test(&scene.hit_regions, first.x - 16.0, y);
        assert!(!pointer.is_some_and(|hit| hit.action == "view:button"));
        let pointer = vf_gpui::input::hit_test_touch(&scene.hit_regions, first.x + first.w * 0.5, y).unwrap();
        assert_eq!(pointer.payload, removes[0].payload);
        let next = scene.hit_regions.iter().find(|hit| hit.payload == "s0/1").unwrap();
        assert!(next.rect.y >= removes[4].rect.bottom());
    }

    #[test]
    fn header_paints_actions_in_declaration_order_with_or_without_overflow() {
        let action = json!({"kind":"set_local","key":"pressed"});
        let view: PluginView = serde_json::from_value(json!({"id":"settings","title":"Settings","spec":{"sections":[
            {"kind":"section","actions":[{"kind":"button","label":"Reset","action":action},
                {"kind":"button","label":"Save","variant":"primary","action":action},
                {"kind":"button","label":"Restore all default values for this configuration","action":action}]}
        ]}})).unwrap();
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        for (width, overflow) in [(520.0, false), (240.0, true)] {
            let scene = draw_at_width(&mut app, view.clone(), false, width);
            let x = |label| scene.all_commands().find_map(|cmd| match cmd {
                DrawCommand::Text { x, text, .. } if text == label => Some(*x), _ => None,
            }).unwrap();
            assert!(x("Reset") < x("Save"));
            assert_eq!(scene.hit_regions.iter().any(|hit| hit.payload == "s0/more"), overflow);
        }
    }

    #[test]
    fn slider_marks_preview_then_commit_once() {
        use crate::app::UiEvent;
        let mut app = crate::app::VfWebApp::new(ThemeMode::Light, false);
        app.state.plugin_view_data.insert("studio".into(), json!({"live_state":{"marks":[{"value":40.25},{"value":70.25}]}}));
        let view = serde_json::from_value(json!({"id":"settings","title":"Settings","data":{"marks":"state.marks"},
            "spec":{"sections":[{"kind":"section","children":[{"kind":"field","label":"Level","control":{
                "kind":"number","inline":true,"value":"25","min":0,"max":100,"step":1,"marks":"$doc.marks",
                "on_change":{"kind":"set_local","key":"level","value":"$local.value"}
            }}]}]}})).unwrap();
        let frame = draw_at_width(&mut app, view, false, 800.0);
        let slider = frame.hit_regions.iter().find(|h| h.action == "view:slide").unwrap();
        let act = app.page_frame.actions.iter().find(|a| a.id == slider.payload).unwrap();
        let kind @ InputKind::Number { track: Some(track), .. } = act.input.as_ref().unwrap() else { panic!("expected slider") };
        let x = |fraction: f32| track.x + track.w * fraction;
        assert_eq!(kind.at(x(0.41)), Some(40.25));
        assert_eq!(kind.at(x(0.43)), Some(43.0));
        let (first, next, y) = (x(0.41), x(0.71), slider.rect.centered(1.0, 1.0).y);
        let instance = act.instance_id.clone();
        app.last_frame = Some(frame);
        assert!(app.dispatch_ui_event(UiEvent::PointerDown { x: first, y, clicks: 1, shift: false, mod_primary: false, button: 0, touch: false }).is_empty());
        assert!(app.dispatch_ui_event(UiEvent::PointerMove { x: next, y }).is_empty());
        assert_eq!(app.page_interaction.drag.as_ref().map(|(_, value)| *value), Some(70.25));
        assert!(!app.state.local_states.contains_key(&instance));
        app.dispatch_ui_event(UiEvent::PointerUp { x: next, y });
        assert_eq!(app.state.local_states[&instance]["level"], json!(70.25));
        assert!(app.page_interaction.drag.is_none());
        app.dispatch_ui_event(UiEvent::PointerUp { x: first, y });
        assert_eq!(app.state.local_states[&instance]["level"], json!(70.25));
    }

    #[test]
    fn a_touch_row_keeps_a_usable_marked_track_below_its_close_button() {
        for unit in [None, Some("%")] {
            let set = json!({"kind":"set_local","key":"level","value":"$local.value"});
            let view = serde_json::from_value(json!({"id":"settings","title":"Settings","data":{"marks":"state.marks"},
                "spec":{"sections":[{"kind":"section","children":[{"kind":"item","title":"Reference photograph","origin":"{'Shared library'}",
                    "actions":[{"kind":"toggle","value":"true","on_change":set},
                        {"kind":"number","inline":true,"unit":unit,"value":"25","min":0,"max":100,"step":1,"marks":"$doc.marks","on_change":set},
                        {"kind":"button","label":"×","action":set}]}]}]}})).unwrap();
            let mut app = crate::app::VfWebApp::new(ThemeMode::Light, false);
            app.state.plugin_view_data.insert("studio".into(), json!({"live_state":{"marks":[{"value":40},{"value":70}]}}));
            let frame = draw_at_width(&mut app, view, false, 392.0);
            let hit = |action: &str, id: &str| frame.hit_regions.iter().find(|hit| hit.action == action && hit.payload == id).unwrap().rect;
            let number = "s0/0/control/1";
            let act = app.page_frame.actions.iter().find(|act| act.id == number).unwrap();
            let Some(InputKind::Number { track: Some(track), .. }) = &act.input else { panic!("expected slider") };
            let (toggle, readout, close) = (hit("view:button", "s0/0/control/0"), hit("view:edit", number), hit("view:button", "s0/0/control/2"));
            assert!(track.w >= 72.0, "{track:?}");
            assert!(toggle.right() <= track.x && track.right() <= readout.x && close.bottom() <= readout.y, "{toggle:?} {track:?} {readout:?} {close:?}");
            assert!(readout.w >= 44.0 && readout.right() <= 376.0 && close.w >= 44.0 && close.right() <= 376.0, "{readout:?} {close:?}");
            let value = if unit.is_some() { "25 %" } else { "25" };
            for text in [value, "×", "Reference photograph", "Shared library"] {
                assert!(frame.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text: drawn, .. } if drawn == text)), "{text}");
            }
        }
    }

    #[test]
    fn bare_ghost_button_uses_link_ink_and_other_controls_keep_their_ink() {
        let action = json!({"kind":"set_local","key":"picked"});
        let view: PluginView = serde_json::from_value(json!({
            "id":"actions","title":"Actions","spec":{"sections":[{"kind":"section","title":"Results","actions":[
                {"kind":"button","label":"Compare","variant":"ghost","action":action},
                {"kind":"button","label":"Unavailable","variant":"ghost","disabled":"true","action":action},
                {"kind":"button","label":"Back to Create","action":action},
                {"kind":"button","label":"Keep","variant":"ghost","icon":"star","action":action}
            ],"children":[]}],"footer":{
                "summary":"Fix the input",
                "primary":{"kind":"button","label":"Generate","disabled":"true","action":action},
                "secondary":[
                    {"kind":"button","label":"Upscale","variant":"ghost","action":action},
                    {"kind":"button","label":"Vary","variant":"ghost","action":action}
                ],
                "issue_action":{"kind":"button","label":"Show notes","variant":"ghost","action":action}
            }}
        })).unwrap();
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let frame = draw_at_width(&mut app, view, false, 800.0);
        let pal = Palette2026::light();
        for (label, ink) in [
            ("Compare", pal.link), ("Unavailable", pal.fg3), ("Back to Create", pal.fg1),
            ("Upscale", pal.fg2), ("Vary", pal.fg2), ("Show notes", pal.link),
        ] {
            assert!(frame.all_commands().any(|cmd| matches!(cmd,
                DrawCommand::Text { text, color, .. } if text == label && *color == ink.to_css()
            )), "{label}");
        }
        assert!(frame.all_commands().any(|cmd| matches!(cmd,
            DrawCommand::Icon { id: IconId::Star, color, .. } if *color == pal.fg2.to_css()
        )));
    }

    #[cfg(feature = "visual-fixture")]
    #[test]
    fn studio_page_tabs_and_back_use_neutral_ink() {
        use vf_gpui::theme::ThemeMode;

        for mode in [ThemeMode::Light, ThemeMode::Dark] {
            let pal = Palette2026::for_mode(mode);
            let mut app = crate::app::VfWebApp::new(mode, false);
            app.set_reduced_motion(true);
            app.load_demo_state("plugin-view-studio-gallery");
            let frame = app.render_frame(1440.0, 900.0, 2.0).scene;
            for (tab, label, ink) in [("gallery", "Gallery", pal.fg1), ("create", "Create", pal.fg2)] {
                let payload = format!("image-studio/{tab}");
                let hit = frame.hit_regions.iter().find(|hit| hit.action == "global:tab" && hit.payload == payload)
                    .expect("Studio page tab");
                assert!(frame.all_commands().any(|cmd| matches!(cmd,
                    DrawCommand::Text { x, y, text, color, .. }
                        if hit.rect.contains(*x, *y) && text == label && *color == ink.to_css()
                )), "{label}");
            }

            app.load_demo_state("plugin-view-studio-image");
            let frame = app.render_frame(1440.0, 900.0, 2.0).scene;
            let back = frame.hit_regions.iter().find(|hit| hit.action == "global:back").expect("Studio back");
            assert!(frame.all_commands().any(|cmd| matches!(cmd,
                DrawCommand::Icon { id: IconId::ChevLeft, rect, color, .. }
                    if back.rect.contains(rect.x, rect.y) && *color == pal.fg2.to_css()
            )));
        }
    }

    #[test]
    fn touch_scroll_hides_clipped_hits_and_keeps_undersized_controls_visible_to_checks() {
        let state = ClientState::default();
        let interaction = PageInteraction::default();
        let view: PluginView = serde_json::from_value(json!({
            "id":"list","title":"Items","spec":{"sections":[{"kind":"section","children":[
                {"kind":"item","title":"First","action":{"kind":"set_local","key":"first"}},
                {"kind":"item","title":"Second","action":{"kind":"set_local","key":"second"}}
            ]}]}
        })).unwrap();
        let body = Rect::new(0.0, 0.0, 390.0, 77.0);
        let render = |scroll| {
            let mut scene = SceneBuilder::new(390.0, 77.0, 2.0);
            let pal = Palette2026::light();
            Page {
                global: true, invokes_available: true, compose_new_session: false,
                state: &state, interaction: &interaction, plugin: "studio", view: &view,
                param: None, offline: false, offline_since_ms: None, obscured: false,
                coarse: true, now_ms: 0, stage: true, service: None,
                local_ms: 0, anchor: None, busy_action: None, run_action: None, stop_target: None,
            }.render(&mut scene, &pal, &CachedTextMeasurer::new(), body, scroll,
                &mut ui::surface::Plates::default(), &mut PageFrame::default());
            scene.finish()
        };
        let clipped = render(0.0);
        assert!(clipped.commands.iter().any(|draw| matches!(draw, DrawCommand::Text { text, .. } if text == "Second")));
        assert!(!clipped.hit_regions.iter().any(|hit| hit.action == "view:button" && hit.payload == "s0/1"));
        let shown = render(48.0);
        assert!(shown.hit_regions.iter().any(|hit| hit.action == "view:button" && hit.payload == "s0/1" && hit.rect.h == 44.0));
        assert!(scroll_hit_visible(true, body, Rect::new(20.0, 20.0, 60.0, 24.0)));
    }

    fn draw(app: &mut crate::app::VfWebApp, view: PluginView, offline: bool) -> vf_gpui::scene::SceneFrame {
        draw_at_width(app, view, offline, 390.0)
    }

    fn draw_at_width(app: &mut crate::app::VfWebApp, view: PluginView, offline: bool, width: f32) -> vf_gpui::scene::SceneFrame {
        draw_page(app, view, offline, width, 800.0, false)
    }

    fn draw_page(app: &mut crate::app::VfWebApp, view: PluginView, offline: bool, width: f32, height: f32, stage: bool)
        -> vf_gpui::scene::SceneFrame {
        draw_page_in(app, &view, offline, width, Rect::new(0.0, 44.0, width, height), stage, &CachedTextMeasurer::new())
    }

    fn draw_page_in(app: &mut crate::app::VfWebApp, view: &PluginView, offline: bool, width: f32, body: Rect, stage: bool,
        measure: &dyn TextMeasurer) -> vf_gpui::scene::SceneFrame {
        let mut scene = SceneBuilder::new(width, body.bottom(), 2.0);
        app.page_frame = PageFrame::default();
        Page {
            global: false, invokes_available: true, compose_new_session: false,
            state: &app.state, interaction: &app.page_interaction, plugin: "studio", view,
            param: None, offline, offline_since_ms: None, obscured: false, coarse: width < 600.0, now_ms: 0,
            local_ms: 0, service: None, stage, anchor: None, busy_action: None, run_action: None, stop_target: None,
        }.render(&mut scene, &Palette2026::light(), measure, body,
            0.0, &mut ui::surface::Plates::default(), &mut app.page_frame);
        scene.finish()
    }

    #[test]
    fn media_stage_clips_each_side_and_shares_selectable_region_geometry() {
        let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let overlay = json!({"width_expr":"800","height_expr":"600","boxes_expr":"$doc.media.boxes",
            "on_select":{"kind":"set_local","key":"box"}});
        let view: PluginView = serde_json::from_value(json!({"id":"media","title":"Media","data":{"media":"state.media"},
            "spec":{"sections":[{"kind":"section","children":[
                {"kind":"stage","images_expr":"$doc.media.images","overlay":overlay},
                {"kind":"aspect_box","width_expr":"800","height_expr":"600","boxes_expr":"$doc.media.boxes",
                    "on_select":{"kind":"set_local","key":"box"}}
            ]},{"kind":"section","children":vec![json!({"kind":"item","title":"Below"}); 24]}]}})).unwrap();
        app.state.plugin_view_data.insert("studio".into(), json!({"live_state":{"media":{
            "images":[{"hash":"a".repeat(64),"width":2400,"height":1800},{"hash":"b".repeat(64),"width":2400,"height":1800}],
            "boxes":[{"id":"region","x":0.1,"y":0.2,"w":0.3,"h":0.4,"tone":"warning","label":"Region"}]
        }}}));
        app.state.register_plugin_entry(PluginRegistration { plugin_id:"studio".into(), views:vec![view],
            origin:vf_harness_proto::ext::Origin::UserGlobal, ..Default::default() });
        app.state.connection = crate::state::ConnectionStatus::Connected;
        app.global.catalog_loaded = true;
        use crate::app::UiEvent;
        app.dispatch_ui_event(UiEvent::GlobalRoute { route: Some(crate::global_stage::GlobalRoute::Page {
            plugin:"studio".into(), view:"media".into(), param:None }) });
        app.set_reduced_motion(true);
        let first = app.render_frame(1000.0, 800.0, 2.0).scene;
        let divider = |scene: &vf_gpui::scene::SceneFrame| scene.hit_regions.iter().any(|hit| hit.action == "view:stage_divider");
        assert!(!divider(&first));
        let id = app.page_frame.stages.keys().next().unwrap().clone();
        let state = app.page_interaction.stages.entry(id.clone()).or_default();
        state.toggle("wipe");
        state.toggle("overlay");
        let scene = app.render_frame(1000.0, 800.0, 2.0).scene;
        assert!(divider(&scene));
        let frame = &app.page_frame.stages[&id];
        assert_eq!(frame.rect, frame.cells[0].cell);
        assert_eq!(frame.rect, frame.cells[1].cell);
        assert_eq!(scene.all_commands().filter(|cmd| matches!(cmd,
            DrawCommand::PushClip { rect } if (rect.w - frame.rect.w / 2.0).abs() < 1.0 && (rect.h - frame.rect.h).abs() < 1.0)).count(), 2);
        assert!(scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::StrokeRect { color, dashed:true, .. }
            if color == &Palette2026::light().amber.to_css())));
        for key in [format!("{id}/image/0/overlay/box/0"), "s0/1/box/0".into()] {
            assert!(app.page_frame.actions.iter().any(|action| action.id == key && action.value == "region"));
            assert!(scene.hit_regions.iter().any(|hit| hit.payload == key && hit.rect.w > 0.0 && hit.rect.h > 0.0));
        }
        app.page_interaction.stages.get_mut(&id).unwrap().toggle_zoom();
        for width in [840.0, 1080.0] {
            let resized = app.render_frame(width, 800.0, 2.0).scene;
            assert!(resized.all_commands().any(|cmd| matches!(cmd,
                DrawCommand::Image { hash, rect, .. } if hash.starts_with('a') && rect.w == 1200.0)));
        }
        app.page_interaction.stages.clear();
        let frame = app.render_frame(390.0, 550.0, 2.0);
        let rect = frame.scene.hit_regions.iter().find(|hit| hit.action == "view:stage_image").unwrap().rect;
        let (x, y) = (rect.x + rect.w / 2.0, rect.y + rect.h / 2.0);
        app.dispatch_ui_event(UiEvent::Wheel { x, y, delta_x:0.0, delta_y:40.0, delta_mode:0 });
        assert!(app.global.scroll > 0.0);
        app.global.scroll = 0.0;
        app.render_frame(390.0, 550.0, 2.0);
        app.dispatch_ui_event(UiEvent::TouchStart { x, y, clicks:1 });
        app.dispatch_ui_event(UiEvent::TouchMove { x, y:y - 40.0 });
        assert!(app.global.scroll > 0.0);
    }

    #[test]
    fn readonly_text_wraps_full_words_and_long_unspaced_text_at_body_line_height() {
        let english = "Window reflections, falling rain, soft film grain, silver highlights, and a muted evening palette";
        let cjk = "晚雨拍打窗户墙上闪着微光城市天际线渐渐笼罩在薄雾中".repeat(3);
        let unspaced = "unbroken".repeat(16);
        let value = format!("{english}\n{cjk}\n{unspaced}");
        let view: PluginView = serde_json::from_value(json!({
            "id":"text","title":"Prompt","spec":{"sections":[{"kind":"section","children":[
                {"kind":"text","label":"Final prompt","value":json!(value).to_string()}
            ]}]}
        })).unwrap();
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let frame = draw(&mut app, view, false);
        let tm = TypeRole::Ui.metrics();
        let lines: Vec<_> = frame.commands.iter().filter_map(|command| match command {
            DrawCommand::Text { text, y, size, color, .. } if *size == tm.size && color == &Palette2026::light().fg1.to_css() => Some((text.as_str(), *y)),
            _ => None,
        }).collect();
        let split = lines.iter().position(|(line, _)| line.starts_with('晚')).unwrap();
        assert!(split > 1);
        assert_eq!(lines[..split].iter().map(|(word, _)| *word).collect::<Vec<_>>().join(" "), english);
        assert_eq!(lines[split..].iter().map(|(part, _)| *part).collect::<String>(), format!("{cjk}{unspaced}"));
        assert!(lines.windows(2).all(|pair| pair[1].1 - pair[0].1 == tm.line_height));
    }

    #[test]
    fn field_rows_share_control_and_options_axes() {
        let set = json!({"kind":"set_local","key":"value"});
        let with_options = |label, indent| json!({
            "kind":"field","label":label,"indent":indent,
            "control":{"kind":"choice","value":"null","options":[{"label":"X","value":"x","badge":"Hint"},{"label":"Y","value":"y"}],
                "on_change":set}
        });
        let view: PluginView = serde_json::from_value(json!({
            "id":"axes","title":"Axes","spec":{"sections":[{"kind":"section","children":[
                with_options("Pick", "1"), with_options("A label long enough to stack above the control", "2"),
                {"kind":"field","label":"Write","control":{"kind":"input","value":"null","on_submit":set}},
                {"kind":"field","label":"Choose","control":{"kind":"choice","value":"null","placeholder":"Pick a value",
                    "options":[{"label":"Other","value":"other"}],"on_change":set}},
                {"kind":"field","label":"Count","control":{"kind":"number","value":"4","on_change":set}},
                {"kind":"field","label":"Power","control":{"kind":"toggle","value":"true","on_change":set}},
                {"kind":"field","label":"","control":{"kind":"input","value":"null","multiline":true,"on_submit":set}},
                {"kind":"field","label":"Long label for a full-width stacked input","indent":"2","modified":"false",
                 "control":{"kind":"input","value":"null","on_submit":set}}
            ]}]}
        })).unwrap();
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        for (width, axis, option_w, row_h) in [(960.0, 112.0, 24.0, 32.0), (390.0, 96.0, 44.0, 52.0)] {
            let scene = draw_page(&mut app, view.clone(), false, width, 800.0, false);
            let hit = |payload: &str, action: &str| scene.hit_regions.iter()
                .find(|hit| hit.payload == payload && hit.action == action).unwrap().rect;
            let edge = 16.0 + axis;
            let input = hit("s0/2", "view:edit");
            let dropdown = hit("s0/3", "view:menu");
            let toggle = hit("s0/5", "view:button");
            let number = hit("s0/4", "view:edit");
            assert_eq!((input.x, dropdown.x, toggle.x, number.x), (edge, edge, edge, edge));
            assert_eq!(number.w, 72.0);
            assert_eq!(toggle.y - dropdown.y, 2.0 * row_h);
            let options = hit("s0/0", "view:menu");
            assert_eq!(options.w, option_w);
            assert_eq!(options.x, hit("s0/1", "view:menu").x);
            assert_eq!(input.right(), options.x - 4.0);
            assert_eq!(dropdown.right(), options.x - 4.0);
            assert_eq!(hit("s0/0/0", "view:button").x, edge + 2.0);
            assert_eq!(hit("s0/1/0", "view:button").x, 16.0 + 28.0 + 2.0);
            let multiline = hit("s0/6", "view:edit");
            assert_eq!((multiline.x, multiline.h), (16.0, 56.0));
            assert_eq!(multiline.right(), width - 16.0);
            let label_y = |label: &str| scene.commands.iter().find_map(|cmd| match cmd {
                DrawCommand::Text { text, y, .. } if text == label => Some(*y),
                _ => None,
            }).unwrap();
            let stacked = hit("s0/7", "view:edit");
            assert_eq!((stacked.x, stacked.right()), (44.0, width - 16.0));
            assert_eq!(stacked.y - label_y("Long label for a full-width stacked input"),
                if width == 390.0 { 22.0 } else { 24.0 });
        }
    }

    #[test]
    fn compact_number_follows_segmented_choice_or_uses_the_control_axis() {
        let change = json!({"kind":"set_local","key":"value"});
        let view: PluginView = serde_json::from_value(json!({
            "id":"controls","title":"Controls","spec":{"sections":[{"kind":"section","children":[
                {"kind":"field","label":"Mode","control":{"kind":"choice","value":"\"fixed\"","on_change":change,
                    "options":[{"label":"Automatic","value":"auto"},{"label":"Fixed value","value":"fixed"}]}},
                {"kind":"field","label":"","control":{"kind":"number","value":"123","on_change":change}},
                {"kind":"caption","label":"Value","value":"Current value"},
                {"kind":"field","label":"Count","control":{"kind":"number","value":"4","min":1,"max":16,"step":1,"on_change":change}}
            ]}]}
        })).unwrap();
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        for width in [720.0, 330.0] {
            let scene = draw_at_width(&mut app, view.clone(), false, width);
            let hit = |id: &str, action: &str| scene.hit_regions.iter()
                .find(|hit| hit.payload == id && hit.action == action).unwrap().rect;
            let choice = hit("s0/0/1", "view:button");
            let number = hit("s0/1", "view:edit");
            let count = hit("s0/3", "view:edit");
            assert!(!scene.hit_regions.iter().any(|hit| hit.payload == "s0/3" && hit.action == "view:slide"));
            assert!(scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, x, .. }
                if text == "Current value" && *x == count.x)));
            if width > 400.0 {
                assert!(number.x > choice.right() && number.y + number.h * 0.5 == choice.y + choice.h * 0.5);
            } else {
                assert!(number.y > choice.y && number.x == count.x);
            }
        }
    }

    #[test]
    fn narrow_item_actions_keep_number_units_and_unlabelled_fields_leave_captions_aligned() {
        let change = json!({"kind":"set_local","key":"value"});
        let view: PluginView = serde_json::from_value(json!({
            "id":"controls","title":"Controls","data":{"rows":"state.rows"},"spec":{"sections":[{"kind":"section","children":[
                {"kind":"item","title":"Adjustment","actions":[
                    {"kind":"toggle","value":"true","on_change":change},
                    {"kind":"number","value":"0.7","unit":"Scale","on_change":change},
                    {"kind":"button","label":"Reset","icon":"undo","action":change}
                ]},
                {"kind":"field","label":"","control":{"kind":"input","value":"null","on_submit":change}},
                {"kind":"list","source":"$doc.rows","template":{"kind":"caption","label":"Source","value":"Reference"}}
            ]}]}
        })).unwrap();
        let mut state = ClientState::default();
        state.plugin_view_data.insert("studio".into(), json!({"live_state":{"rows":[{}]}}));
        let measure = CachedTextMeasurer::new();
        let size = TypeRole::Ui.metrics().size;
        let interaction = PageInteraction::default();
        for coarse in [false, true] {
            let mut scene = SceneBuilder::new(800.0, 600.0, 2.0);
            Page { state: &state, interaction: &interaction, plugin: "studio", view: &view, param: None,
                global: false, invokes_available: true, compose_new_session: false, offline: false,
                offline_since_ms: None, local_ms: 0, service: None, stage: false, anchor: None, busy_action: None,
                run_action: None, stop_target: None, obscured: false, coarse, now_ms: 0,
            }.render(&mut scene, &Palette2026::light(), &measure, Rect::new(0.0, 44.0, 344.0, 500.0),
                0.0, &mut ui::surface::Plates::default(), &mut PageFrame::default());
            let scene = scene.finish();
            assert!(scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, max_width: Some(width), .. }
                if text == "Scale" && *width + 0.001 >= measure.measure_width("Scale", size, false, FontWeight::Regular))));
            let number = scene.hit_regions.iter().find(
                |hit| hit.action == "view:edit" && hit.payload == "s0/0/control/1").unwrap();
            if coarse { assert!(number.rect.w >= 44.0); }
            let caption_x = 16.0 + (measure.measure_width("Source", size, false, FontWeight::Regular).ceil() + 12.0);
            assert!(scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, x, .. }
                if text == "Reference" && *x == caption_x)));
        }
    }

    #[test]
    fn phone_field_lists_keep_deep_labels_inline() {
        let view: PluginView = serde_json::from_value(json!({
            "id":"slots","title":"Slots","data":{"slots":"state.slots"},"spec":{"sections":[
                {"kind":"section","children":[{"kind":"list","source":"$doc.slots","template":{
                    "kind":"field","label":"{$item.label}","indent":"$item.depth","modified":"false",
                    "control":{"kind":"choice","value":"null","options":[{"label":"None","value":"none"},{"label":"Pick","value":"pick"}],
                        "on_change":{"kind":"set_local","key":"choice"}}
                }}]}
            ]}
        })).unwrap();
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.plugin_view_data.insert("studio".into(), json!({"live_state":{"slots":[
            {"label":"Style","depth":0}, {"label":"Emblem","depth":3}
        ]}}));
        let scene = draw_at_width(&mut app, view, false, 390.0);
        let hit = |id: &str| scene.hit_regions.iter().find(|hit| hit.payload == id).unwrap().rect;
        let emblem = hit("s0/0/1/0");
        assert_eq!(emblem.x, hit("s0/0/0/0").x);
        assert!(emblem.x > 16.0 + 96.0 && emblem.x <= 16.0 + 128.0 + 2.0);
        assert!(scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, y, .. }
            if text == "Emblem" && (emblem.y..emblem.bottom()).contains(y))));
    }

    #[test]
    fn sidebar_leaves_eight_pixels_between_folded_sections() {
        let section = |name, summary| json!({"kind":"section","title":name,"summary":summary,"collapsible":true,"open":false,
            "children":[{"kind":"field","label":"Name","control":{
                "kind":"input","value":"null","on_submit":{"kind":"set_local","key":"name"}
            }}]});
        let view: PluginView = serde_json::from_value(json!({
            "id":"folds","title":"Folds","spec":{"sections":[],"sidebar":[
                section("First", "One"), {"kind":"section","when":"false","title":"Hidden"},
                section("Second", "Two"), section("Third", "Three"), section("Review settings", "Four")
            ]}
        })).unwrap();
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let scene = draw_at_width(&mut app, view.clone(), false, 1440.0);
        let tops: Vec<_> = scene.hit_regions.iter().filter(|hit| hit.action == "view:fold")
            .map(|hit| hit.rect.y).collect();
        assert_eq!(tops, [60.0, 104.0, 148.0, 192.0]);
        assert!(scene.commands.iter().all(|command| !matches!(command,
            DrawCommand::Line { x1: 0.0, x2: 420.0, y1, y2, .. } if y1 == y2
        )));
        let summary = |scene: &vf_gpui::scene::SceneFrame| scene.commands.iter().find_map(|cmd| match cmd {
            DrawCommand::Text { text, x, y, size: 13.0, .. } if text == "One" => Some((*x,*y)),
            _ => None,
        }).unwrap();
        assert_eq!(summary(&scene).0, 128.0);
        app.state.set_local_value("studio/folds/", "side0", json!(true));
        let open = draw_at_width(&mut app, view.clone(), false, 1440.0);
        assert_eq!(summary(&scene), summary(&open));
        let phone = draw_at_width(&mut app, view, false, 390.0);
        let title = "Review settings";
        let width = CachedTextMeasurer::new().measure_width(title, TypeRole::Ui.metrics().size, false, FontWeight::Medium);
        assert!(phone.commands.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, max_width: Some(room), .. }
            if text == title && *room >= width)));
        assert!(phone.commands.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, x, .. }
            if text == "Four" && *x >= 16.0 + 18.0 + width + 12.0)));
    }

    #[test]
    fn caption_values_share_one_axis_with_truncated_labels() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let long = "A long label that must end with an ellipsis".repeat(4);
        app.state.plugin_view_data.insert("studio".into(), json!({"recent_records":{"facts":[
            {"title":"A","value":"First value"}, {"title":long,"value":"Second value"}
        ]}}));
        let view: PluginView = serde_json::from_value(json!({
            "id":"facts","title":"Facts","data":{"facts":"records.facts"},"spec":{"sections":[
                {"kind":"section","children":[{"kind":"list","source":"$doc.facts","template":
                    {"kind":"caption","label":"{$item.title}","value":"{$item.value}","badge":"Badge"}}]}
            ]}
        })).unwrap();
        for (width, row_h) in [(1440.0, 24.0), (390.0, 28.0)] {
            let scene = draw_at_width(&mut app, view.clone(), false, width);
            let positions: Vec<_> = scene.commands.iter().filter_map(|cmd| match cmd {
                DrawCommand::Text { text, x, y, size: 13.0, .. } if text.ends_with(" value") => Some((*x, *y)),
                _ => None,
            }).collect();
            assert_eq!(positions.len(), 2);
            assert_eq!(positions[0].0, 16.0 + (width - 32.0) * 0.45);
            assert_eq!(positions[0].0, positions[1].0);
            assert_eq!(positions[1].1 - positions[0].1, row_h);
            assert!(scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. }
                if text.starts_with("A long") && text.ends_with('…'))));
        }
    }

    #[test]
    fn standalone_caption_inherits_open_form_axis_and_centers_in_the_full_row() {
        let view = serde_json::from_value(json!({
            "id":"create","title":"Create","data":{"facts":"state.facts"},"spec":{"sections":[],"sidebar":[
                {"kind":"section","children":[{"kind":"caption","label":"Model","value":"anima-turbo"}]},
                {"kind":"section","title":"Settings","collapsible":true,"open":true,"children":[
                    {"kind":"field","label":"Size","control":{"kind":"input","value":"null",
                        "on_submit":{"kind":"set_local","key":"size"}}}]},
                {"kind":"section","title":"Build","children":[
                    {"kind":"list","source":"$doc.facts","template":{"kind":"caption","label":"{$item}","value":"Built"}}]}
            ]}
        })).unwrap();
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.plugin_view_data.insert("studio".into(), json!({"live_state":{"facts":["Long label ".repeat(20)]}}));
        let measure = CachedTextMeasurer::new();
        let tm = TypeRole::Ui.metrics();
        for (width, left, axis, height) in [(1440.0, 232.0, 360.0, 36.0), (1024.0, 232.0, 360.0, 36.0), (390.0, 0.0, 112.0, 44.0)] {
            let body = Rect::new(left, 44.0, width - left, 800.0);
            let scene = draw_page_in(&mut app, &view, false, width, body, false, &measure);
            let text = |label: &str| scene.commands.iter().find_map(|cmd| match cmd {
                DrawCommand::Text { text, x, y, color, .. } if text == label => Some((*x, *y, color.as_str())),
                _ => None,
            }).unwrap();
            let label = text("Model");
            assert_eq!(label.1, 60.0 + (height - tm.line_height) * 0.5);
            assert_eq!(label.2, text("Size").2);
            assert_eq!(label.2, Palette2026::light().fg2.to_css());
            assert_eq!((text("anima-turbo").0, text("anima-turbo").1), (axis, label.1));
            let side_width = if width >= 1200.0 { 420.0 } else if width >= 900.0 { 360.0 } else { width };
            assert_eq!(text("Built").0, left + 16.0 + (side_width - 32.0) * 0.45);
        }
        let mut view = view;
        app.state.local_states.insert(instance("studio", &view.id, None), json!({"side1":false}));
        for hidden in [false, true] {
            if hidden {
                app.state.local_states.clear();
                if let ViewNode::Section { when, .. } = &mut view.spec.as_mut().unwrap().sidebar[1] {
                    *when = Some("false".into());
                }
            }
            let scene = draw_page(&mut app, view.clone(), false, 1440.0, 800.0, false);
            let shared_axis = 16.0 + (420.0 - 32.0) * 0.45;
            for value in ["anima-turbo", "Built"] {
                assert!(scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, x, .. }
                    if text == value && *x == shared_axis)));
            }
        }
    }

    #[test]
    fn fractional_conversation_width_fits_shared_sidebar_caption_axis() {
        let view = serde_json::from_value(json!({
            "id":"image","title":"Image","spec":{"sections":[],"sidebar":[
                {"kind":"section","children":[{"kind":"caption","label":"Conversation","value":"Source"}]},
                {"kind":"section","children":[{"kind":"caption","label":"Seed","value":"42"}]}
            ]}
        })).unwrap();
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let mut measure = CachedTextMeasurer::new();
        let label_width = f32::from_bits(82.6875_f32.to_bits() + 1);
        measure.insert_width("Conversation", TypeRole::Ui.metrics().size, false, FontWeight::Regular, label_width);
        for width in [390.0, 1024.0, 1440.0] {
            let left = if width < 900.0 { 0.0 } else { 232.0 };
            let body = Rect::new(left, 44.0, width - left, 800.0);
            let scene = draw_page_in(&mut app, &view, false, width, body, false, &measure);
            let axis = left + 16.0 + 83.0 + 12.0;
            for value in ["Source", "42"] {
                assert!(scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, x, .. }
                    if text == value && *x == axis)));
            }
            assert!(scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, max_width: Some(width), .. }
                if text == "Conversation" && *width >= label_width)));
        }
    }

    #[test]
    fn canvas_tiles_use_attachment_ratios_and_group_size() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let view: PluginView = serde_json::from_value(json!({
            "id":"tiles","title":"Tiles","data":{"images":"records.images"},
            "spec":{"sections":[{"kind":"section","children":[
                {"kind":"list","layout":"tiles","source":"$doc.images","empty":"Nothing here",
                 "template":{"kind":"item","title":"{$item.title}","subtitle":"Variant","image":"{$item.hash}"}}
            ]}]}
        })).unwrap();
        let fixtures = [
            json!({"title":"#1","hash":"ab".repeat(32),"width":1,"height":4}),
            json!({"title":"#2","hash":"bc".repeat(32),"width":3,"height":2}),
            json!({"title":"#3","hash":"cd".repeat(32),"width":0,"height":5}),
        ];
        for (count, width, expected_widths) in [
            (0, 1440.0, vec![]), (1, 1440.0, vec![360.0]), (2, 1440.0, vec![280.0, 280.0]),
            (3, 640.0, vec![189.5, 189.5, 189.5]), (3, 390.0, vec![165.0, 165.0, 165.0]),
        ] {
            app.state.plugin_view_data.insert("studio".into(), json!({"recent_records":{"images":&fixtures[..count]}}));
            let height = if width == 390.0 { 1_500.0 } else { 700.0 };
            let scene = draw_page(&mut app, view.clone(), false, width, height, true);
            let images: Vec<_> = scene.commands.iter().filter_map(|command| match command {
                DrawCommand::Image { rect, cover, radius: 10.0, .. } => Some((*rect, *cover)),
                _ => None,
            }).collect();
            assert_eq!(images.len(), count);
            assert!(scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::FillRect { rect, color, .. }
                if rect.w == width && color == &Palette2026::light().bg0.to_css())));
            if count == 0 {
                assert!(scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, x, y: 315.0, .. }
                    if text == "Nothing here" && *x == width * 0.5)));
            }
            for (i, ((image, cover), expected_w)) in images.iter().zip(expected_widths).enumerate() {
                assert_eq!(*cover, i != 0);
                assert!((image.w - expected_w).abs() <= 0.5);
                let ratio = [2.0 / 3.0, 3.0 / 2.0, 1.0][i];
                let expected_h = if count == 1 { 490.0 } else { image.w / ratio };
                assert!((image.h - expected_h).abs() <= 1.0);
            }
            if count >= 2 {
                if width == 390.0 { assert!(images[1].0.y == images[0].0.y && images[2].0.y > images[0].0.bottom()); }
                else { assert_eq!(images[1].0.x - images[0].0.right(), 12.0); }
            }
        }
    }

    #[test]
    fn square_tiles_keep_selection_controls_on_the_image() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.plugin_view_data.insert("studio".into(), json!({"recent_records":{"images":[
            {"title":"Portrait","hash":"ab".repeat(32),"width":1,"height":4,"selected":true}
        ]}}));
        let view = serde_json::from_value(json!({
            "id":"tiles","title":"Tiles","data":{"images":"records.images"},
            "spec":{"sections":[{"kind":"section","children":[
                {"kind":"list","layout":"tiles","source":"$doc.images",
                 "template":{"kind":"item","title":"{$item.title}","image":"{$item.hash}","leading":"star",
                    "aspect":"1:1","selected":"$item.selected","action":{"kind":"set_local","key":"open"},
                    "actions":[{"kind":"button","icon":"check","label":"Select","action":{"kind":"set_local","key":"selected"}}]}}
            ]}]}
        })).unwrap();
        let scene = draw_page(&mut app, view, false, 390.0, 800.0, true);
        let image = scene.commands.iter().find_map(|command| match command {
            DrawCommand::Image { rect, cover: true, .. } => Some(*rect),
            _ => None,
        }).expect("square cover image");
        assert_eq!(image.w, image.h);
        let select = scene.hit_regions.iter().find(|hit| hit.payload == "s0/0/0/control/0").unwrap();
        assert_eq!(select.action, "view:button");
        assert_eq!((select.rect.w, select.rect.h), (44.0, 44.0));
        assert_eq!(select.rect.intersect(image), select.rect);
        assert_eq!(scene.tooltips[&select.id].label, "Select");
        assert!(scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::StrokeRect { color, width: 2.0, .. }
            if *color == Palette2026::light().active.to_css())));
    }

    #[test]
    fn task_details_and_stop_share_the_footer_while_the_run_button_is_disabled() {
        let mut state = ClientState::default();
        state.plugin_view_data.insert("studio".into(), json!({"active_tasks":[
            {"stage":"Step 4/8","details":["896 × 1152", "", "30 tokens"]}
        ]}));
        for detail in [json!(["896 × 1152", "", "30 tokens"]), json!("$doc.tasks[0].details")] {
            let view = serde_json::from_value(json!({
                "id":"create","title":"Create","data":{"tasks":"tasks"},
                "spec":{"sections":[{"kind":"section"}],"footer":{"summary":"{$doc.tasks[0].stage}","detail":detail,
                    "primary":{"kind":"button","label":"Generate","disabled":"true",
                        "action":{"kind":"run","tool":"studio.generate","summary":"Generate","args":{}}}}}
            })).unwrap();
            for phase in [None, Some(PageRunPhase::Running), Some(PageRunPhase::Queued)] {
                let mut scene = SceneBuilder::new(420.0, 680.0, 2.0);
                let mut frame = PageFrame::default();
                Page {
                    global: true, invokes_available: true, compose_new_session: false,
                    state: &state, interaction: &PageInteraction::default(), plugin: "studio", view: &view,
                    param: None, offline: false, offline_since_ms: None, obscured: false,
                    coarse: false, now_ms: 0, service: None, local_ms: 0, anchor: None, busy_action: None,
                    run_action: phase.map(|phase| ("footer/primary", phase)), stop_target: None, stage: true,
                }.render(&mut scene, &Palette2026::light(), &CachedTextMeasurer::new(), Rect::new(0.0, 0.0, 420.0, 680.0),
                    0.0, &mut ui::surface::Plates::default(), &mut frame);
                let scene = scene.finish();
                let texts = scene.commands.iter().filter_map(|cmd| match cmd {
                    DrawCommand::Text { text, .. } => Some(text.as_str()),
                    _ => None,
                }).collect::<Vec<_>>();
                assert!(texts.contains(&"Step 4/8"));
                assert!(texts.contains(&"896 × 1152") && texts.contains(&"30 tokens"));
                assert!(texts.contains(&if phase.is_some() { "Stop" } else { "Generate" }));
                assert_eq!(scene.hit_regions.iter().any(|hit| hit.action == "view:stop"), phase.is_some());
                assert!(frame.actions.is_empty());
            }
        }
    }

    #[test]
    fn phone_footer_sizes_actions_and_opens_split_menu_above_the_footer() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let button = |label| json!({"kind":"button","label":label,"action":{"kind":"set_local","key":"choice"}});
        let mut view: PluginView = serde_json::from_value(json!({"id":"details","title":"Details","spec":{
            "sections":[{"kind":"section"}],"footer":{
                "summary":"Summary","primary":button("Use settings"),"secondary":[button("Vary"),button("Upscale")]
            }
        }})).unwrap();
        let scene = draw(&mut app, view.clone(), false);
        let tm = TypeRole::Ui.metrics();
        let width = CachedTextMeasurer::new().measure_width("Use settings", tm.size, false, FontWeight::Medium);
        assert!(scene.commands.iter().any(|cmd| matches!(cmd,
            DrawCommand::Text { text, max_width: Some(max), .. } if text == "Use settings" && *max >= width)));
        assert!(scene.hit_regions.iter().filter(|hit| hit.action == "view:button").all(|hit| hit.rect.w >= 44.0));
        let ViewNode::Button { menu_actions, .. } = view.spec.as_mut().unwrap().footer.as_mut().unwrap().primary.as_mut()
            else { unreachable!() };
        menu_actions.push(serde_json::from_value(json!({"label":"Restore","action":{"kind":"set_local","key":"restored"}})).unwrap());
        let frame = draw(&mut app, view.clone(), false);
        let trigger = frame.hit_regions.iter().find(|hit| hit.action == "view:menu" && hit.payload == "footer/primary/menu").unwrap();
        app.handle_hit_action("view:menu", &trigger.payload, &mut Vec::new());
        let open = draw(&mut app, view, false);
        let row = open.hit_regions.iter().find(|hit| hit.action == "view:button" && hit.payload == "footer/primary/menu/0").unwrap();
        assert!(row.rect.bottom() <= app.page_frame.footer.unwrap().y);
        assert!(open.overlay.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, x, .. }
            if text == "Restore" && (*x - row.rect.x - 8.0).abs() <= 0.5)));
    }

    #[test]
    fn clickable_footer_details_stay_above_the_controls_with_or_without_a_choice() {
        let go = json!({"kind":"scroll_to","target":"name"});
        let button = |label, disabled| json!({"kind":"button","label":label,"disabled":disabled,"action":{"kind":"set_local","key":"done"}});
        for (width, blocked, choice) in [(800.0, false, true), (390.0, true, true), (360.0, false, true),
            (800.0, false, false), (390.0, true, false), (360.0, false, false)] {
            let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
            let texts = ["2x", "5", "PNG", "sRGB", "4", "8"];
            let view = serde_json::from_value(json!({"id":"export","title":"Export","spec":{
                "sections":[{"kind":"section"}],"footer":{"summary":"Summary",
                    "detail_items":texts.map(|text| json!({"text":text,"action":go})),
                    "issue_action":button("Show notes", "false"),"primary":button("Generate", if blocked { "true" } else { "false" }),
                    "secondary":[{"kind":"choice","when":choice.to_string(),"value":"\"draft\"","options":[
                        {"value":"draft","label":"Draft"},{"value":"final","label":"Final"}],"on_change":{"kind":"set_local","key":"mode"}}]}
            }})).unwrap();
            let scene = draw_at_width(&mut app, view, false, width);
            let footer = app.page_frame.footer.unwrap();
            let hit = |payload: &str| scene.hit_regions.iter()
                .find(|hit| hit.action == "view:button" && hit.payload == payload).map(|hit| hit.rect);
            let touch = width < 600.0;
            assert_eq!(footer.h, if touch { 96.0 } else { 84.0 });
            assert_eq!(hit("footer/primary").is_none(), blocked);
            let items: Vec<_> = (0..6).filter_map(|i| hit(&format!("footer/detail/{i}"))).collect();
            assert!(!items.is_empty() && items.windows(2).all(|pair| pair[0].right() <= pair[1].x));
            assert!(items.iter().all(|item| item.y >= footer.y && item.right() <= footer.right() - 16.0), "{items:?}");
            if touch { assert!(items.iter().all(|item| item.w >= 44.0 && item.h >= 44.0)); }
            let shows = |label| scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text == label));
            assert!(!shows("Summary"));
            assert_eq!(items.len(), 6);
            let issue = hit("footer/issue").unwrap();
            assert!(items.iter().all(|item| item.bottom() <= issue.y) && issue.bottom() <= footer.bottom());
            assert_eq!(hit("footer/secondary/0/0").is_some(), choice);
            if !choice { continue; }
            let (draft, last) = (hit("footer/secondary/0/0").unwrap(), hit("footer/secondary/0/1").unwrap());
            assert!(draft.x >= 16.0 && draft.x <= 18.5 && last.right() < issue.x, "{draft:?} {last:?} {issue:?}");
            assert!(items.iter().all(|item| item.bottom() <= draft.y));
            if touch { assert!(draft.h >= 44.0 && last.w >= 44.0 && issue.h >= 44.0); }
            assert!(app.page_frame.actions.iter().any(|action| action.id == "footer/secondary/0/1" && action.value == "final"));
            let tm = TypeRole::Ui.metrics();
            let need = CachedTextMeasurer::new().measure_width("Generate", tm.size, false, FontWeight::Medium);
            assert!(scene.commands.iter().any(|cmd| matches!(cmd,
                DrawCommand::Text { text, max_width: Some(max), .. } if text == "Generate" && *max >= need)));
        }
    }

    #[test]
    fn sample_labels_keep_an_inset_from_the_stage_corner() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.plugin_view_data.insert("studio".into(), json!({"live_state":{"images":[
            {"id":"one","hash":"a".repeat(64),"width":800,"height":600,"label":"Study"}]}}));
        let view = serde_json::from_value(json!({"id":"samples","title":"Samples","data":{"images":"state.images"},"spec":{
            "sections":[{"kind":"section","children":[{"kind":"stage","mode":"samples","images_expr":"$doc.images",
                "on_select":{"kind":"set_local","key":"sample"}}]}]}})).unwrap();
        let scene = draw_at_width(&mut app, view, false, 800.0);
        let cell = scene.hit_regions.iter().find(|hit| hit.payload.ends_with("/image/0")).unwrap().rect;
        assert!(scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, x, .. } if text == "Study" && *x == cell.x + 8.0)));
    }

    #[test]
    fn section_leads_align_short_dynamic_selectors_and_static_segments_to_the_left() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.plugin_view_data.insert("studio".into(), json!({"live_state":{"options":[
            {"label":"One","value":"one"}, {"label":"Two","value":"two"}
        ]}}));
        let view = serde_json::from_value(json!({
            "id":"leads","title":"Leads","data":{"options":"state.options"},"spec":{"sections":[
                {"kind":"section","lead":{"kind":"choice","value":"\"one\"","options_source":"$doc.options",
                    "on_change":{"kind":"set_local","key":"one"}}},
                {"kind":"section","lead":{"kind":"choice","value":"\"all\"",
                    "options":[{"label":"All","value":"all"},{"label":"Kept","value":"kept"}],
                    "on_change":{"kind":"set_local","key":"filter"}}},
                {"kind":"section","lead":{"kind":"choice","value":"\"one\"",
                    "options":[{"label":"One","value":"one"}],"on_change":{"kind":"set_local","key":"one"}}}
            ]}
        })).unwrap();
        let pal = Palette2026::light();
        let scene = draw_at_width(&mut app, view, false, 1440.0);
        let dropdown = scene.hit_regions.iter().find(|hit| hit.payload == "s0/lead").unwrap();
        assert_eq!(dropdown.action, "view:menu");
        assert_eq!(dropdown.rect.x, 16.0);
        assert!(dropdown.rect.w < 80.0);
        assert!(scene.hit_regions.iter().any(|hit| hit.action == "view:menu" && hit.payload == "s2/lead"));
        assert!(scene.hit_regions.iter().any(|hit| hit.action == "view:button" && hit.payload == "s1/lead/1"));
        assert!(scene.commands.iter().any(|command| matches!(command, DrawCommand::FillRect { rect, color, .. }
            if rect.x == 16.0 && *color == pal.page_segmented_well.to_css())));
    }

    #[test]
    fn grouped_cards_use_their_rows_as_the_title() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.plugin_view_data.insert("studio".into(), json!({"live_state":{"rows":[
            {"title":"File one"}, {"title":"File two"}
        ]}}));
        let view = serde_json::from_value(json!({
            "id":"cards","title":"Cards","data":{"rows":"state.rows"},"spec":{"sections":[
                {"kind":"section","children":[{"kind":"list","source":"$doc.rows",
                    "surface":"card","group_by":"$item.title","template":{"kind":"item","title":"{$item.title}"}}]}
            ]}
        })).unwrap();
        let scene = draw_at_width(&mut app, view, false, 1440.0);
        let well = Palette2026::light().card_well.to_css();
        let cards: Vec<_> = scene.commands.iter().enumerate().filter_map(|(index, cmd)| match cmd {
            DrawCommand::FillRect { rect, color, radius: crate::tokens::R_CARD }
                if *color == well => Some((index, *rect)),
            _ => None,
        }).collect();
        assert_eq!(cards.len(), 2);
        for (label, (card, bounds)) in ["File one", "File two"].into_iter().zip(cards) {
            let rows: Vec<_> = scene.commands.iter().enumerate().filter_map(|(index, cmd)| match cmd {
                DrawCommand::Text { text, x, y, .. } if text == label => Some((index, *x, *y)),
                _ => None,
            }).collect();
            assert_eq!(rows.len(), 1);
            let (row, x, y) = rows[0];
            assert!(card < row && bounds.contains(x, y));
        }
        assert!(scene.commands.iter().all(|cmd| !matches!(cmd, DrawCommand::StrokeRect { .. })));
    }

    #[test]
    fn dropdown_fits_measured_selection_and_short_choices_stay_inline() {
        let selected = "Character / Mira / Outfit / Winter coat / Hat";
        let view: PluginView = serde_json::from_value(json!({
            "id":"choices","title":"Choices","spec":{"sections":[{"kind":"section","children":[
                {"kind":"field","label":"Vary","control":{"kind":"choice","value":"\"hat\"",
                    "options":[{"label":selected,"value":"hat"},{"label":"Recipe","value":"recipe"}],
                    "on_change":{"kind":"set_local","key":"vary"}}},
                {"kind":"field","label":"Mode","control":{"kind":"choice","value":"\"single\"",
                    "options":[{"label":"Single","value":"single"},{"label":"Compare","value":"compare"}],
                    "on_change":{"kind":"set_local","key":"mode"}}}
            ]}]}
        })).unwrap();
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let find = |frame: &vf_gpui::scene::SceneFrame, action, payload| frame.hit_regions.iter()
            .find(|hit| hit.action == action && hit.payload == payload).unwrap().rect;
        let desktop = draw_at_width(&mut app, view.clone(), false, 1440.0);
        let width = CachedTextMeasurer::new().measure_width(selected, TypeRole::Ui.metrics().size, false, FontWeight::Regular);
        assert!(find(&desktop, "view:menu", "s0/0").w >= width + 24.0);
        let phone = draw_at_width(&mut app, view, false, 390.0);
        let dropdown = find(&phone, "view:menu", "s0/0");
        assert_eq!(dropdown.x, 16.0);
        let mode = find(&phone, "view:button", "s0/1/0");
        assert!(phone.commands.iter().any(|command| matches!(command, DrawCommand::Text { text, y, .. }
            if text == "Mode" && *y >= mode.y && *y < mode.bottom())));
    }

    #[test]
    fn invoke_buttons_match_dispatch_availability_while_an_action_is_pending() {
        let state = ClientState::default();
        let interaction = PageInteraction::default();
        let view: PluginView = serde_json::from_value(json!({
            "id":"actions","title":"Actions","spec":{"sections":[{"kind":"section","actions":[
                {"kind":"button","label":"Keep","action":{"kind":"invoke","tool":"test.keep"}},
                {"kind":"button","label":"Apply","action":{"kind":"invoke","tool":"test.apply"}},
                {"kind":"button","label":"Show","action":{"kind":"set_local","key":"shown"}}
            ]}]}
        })).unwrap();
        let draw = |busy_action| {
            let body = Rect::new(0.0, 0.0, 960.0, 800.0);
            let mut scene = SceneBuilder::new(body.w, body.h, 2.0);
            Page { state: &state, interaction: &interaction, plugin: "studio", view: &view, param: None,
                global: true, invokes_available: true, compose_new_session: false, offline: false,
                offline_since_ms: None, local_ms: 0, service: None, stage: true, anchor: None, busy_action,
                run_action: None, stop_target: None, obscured: false, coarse: false, now_ms: 0,
            }.render(&mut scene, &Palette2026::light(), &CachedTextMeasurer::new(), body, 0.0,
                &mut ui::surface::Plates::default(), &mut PageFrame::default());
            scene.finish().hit_regions.into_iter().filter(|hit| hit.action == "view:button")
                .map(|hit| hit.payload).collect::<Vec<_>>()
        };
        assert_eq!(draw(Some(("studio/actions/", "s0/a0"))), ["s0/a2"]);
        assert_eq!(draw(None), ["s0/a2", "s0/a1", "s0/a0"]);
    }

    #[test]
    fn changing_fields_or_opening_search_commits_the_old_editor_once() {
        use crate::app::UiEvent;
        let set = json!({"kind":"set_local","key":"first"});
        let options: Vec<_> = (0..9).map(|i| json!({"label":format!("Option {i}"),"value":i.to_string()})).collect();
        let view: PluginView = serde_json::from_value(json!({
            "id":"edit","title":"Edit","spec":{"sections":[{"kind":"section","children":[
                {"kind":"input","value":"$local.first","on_submit":set},
                {"kind":"input","value":"$local.second","on_submit":{"kind":"set_local","key":"second"}},
                {"kind":"field","label":"Source","control":{"kind":"choice","value":"null","options":options,"on_change":set}}
            ]}]}
        })).unwrap();
        for (action, target) in [("view:edit", "s0/1"), ("view:menu", "s0/2")] {
            let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
            draw(&mut app, view.clone(), false);
            app.handle_hit_action("view:edit", "s0/0", &mut Vec::new());
            app.state.connection = crate::state::ConnectionStatus::Connected;
            app.undo_toast = Some(crate::app::UndoToast {
                text: "Changed".into(), action_label: "Undo".into(), action: "plugin:undo".into(),
                payload: String::new(), until_ms: 6_000, tone: crate::state::ToastTone::Default,
            });
            assert!(app.page_interaction.edit.is_some());
            app.route_key_down_with_repeat(true, false, false, false, "z".into(), false, "", "");
            assert!(app.undo_toast.is_some());
            app.dispatch_ui_event(UiEvent::EphemeralInput {
                id: "s0/0".into(), purpose: "plugin-field".into(), text: "saved".into(), is_composing: false,
            });
            app.handle_hit_action(action, target, &mut Vec::new());
            assert_eq!(app.state.local_states["studio/edit/"]["first"], "saved");
            assert!(app.dispatch_ui_event(UiEvent::EphemeralBlur { id: "s0/0".into(), purpose: "plugin-field".into() }).is_empty());
            let frame = draw(&mut app, view.clone(), false);
            let inputs: Vec<_> = frame.dom_anchors.iter().filter(|anchor|
                anchor.visible && matches!(&anchor.kind, DomAnchorKind::EphemeralInput { .. })).collect();
            if action == "view:menu" {
                assert!(inputs.is_empty());
                let search = frame.hit_regions.iter().find(|hit| hit.action == "view:menu_search").unwrap();
                assert_eq!(search.payload, "search/s0/2");
                app.handle_hit_action(&search.action, &search.payload, &mut Vec::new());
                let frame = draw(&mut app, view.clone(), false);
                let mut inputs = frame.dom_anchors.iter().filter(|anchor|
                    anchor.visible && matches!(&anchor.kind, DomAnchorKind::EphemeralInput { .. }));
                assert_eq!(inputs.next().unwrap().id, "search/s0/2");
                assert!(inputs.next().is_none());
                app.dispatch_ui_event(UiEvent::EphemeralBlur { id: "search/s0/2".into(), purpose: "plugin-field".into() });
                assert!(!app.page_interaction.menu_search_focused);
                assert_eq!(app.page_interaction.menu.as_deref(), Some(target));
                app.close_transient_menus("global:settings");
                assert!(!app.page_interaction.menu_search_focused);
                app.handle_hit_action("view:menu", target, &mut Vec::new());
                let frame = draw_at_width(&mut app, view.clone(), false, 960.0);
                assert!(frame.dom_anchors.iter().any(|anchor| anchor.visible && anchor.id == "search/s0/2"));
            } else {
                assert_eq!(inputs.len(), 1);
                assert_eq!(inputs[0].id, "s0/1");
            }
        }
    }

    #[test]
    fn modified_dot_keeps_field_label_and_controls_in_place() {
        let view: PluginView = serde_json::from_value(json!({
            "id":"channels","title":"Channels","spec":{"sections":[{"kind":"section","children":[
                {"kind":"field","label":"Reference channel balance for the headphone preview",
                    "indent":"3","modified":"$local.changed","origin":"Preset",
                    "on_reset":{"kind":"set_local","key":"changed","value":"false"},
                    "control":{"kind":"choice","multiple":true,"value":"$local.channels",
                        "options":[{"label":"Left","value":"l"},{"label":"Right","value":"r"}],
                        "on_change":{"kind":"set_local","key":"channels"}}}
            ]}]}
        })).unwrap();
        for width in [390.0, 960.0] {
            let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
            let geometry = |frame: &vf_gpui::scene::SceneFrame| {
                let label = frame.commands.iter().find_map(|command| match command {
                    DrawCommand::Text { text, x, y, .. } if text.starts_with("Reference") => Some((*x, *y)),
                    _ => None,
                }).unwrap();
                let controls: Vec<_> = frame.hit_regions.iter().filter(|hit| {
                    hit.action == "view:menu" || hit.action == "view:button" && hit.payload != "s0/0/reset"
                }).map(|hit| (hit.action.clone(), hit.payload.clone(), hit.rect)).collect();
                assert_eq!(controls.len(), 2);
                (label, controls)
            };
            let before = draw_at_width(&mut app, view.clone(), false, width);
            app.state.set_local_value("studio/channels/", "changed", json!(true));
            let after = draw_at_width(&mut app, view.clone(), false, width);
            assert_eq!(geometry(&before), geometry(&after));
            if width == 960.0 {
                assert!(after.all_commands().any(|draw| matches!(draw, DrawCommand::Text { text, .. } if text == "Preset")));
            }
            let reset = after.hit_regions.iter().find(|hit| hit.payload == "s0/0/reset").unwrap();
            let target = if width == 390.0 { 44.0 } else { 20.0 };
            assert_eq!((reset.rect.w, reset.rect.h), (target, target));
        }
    }

    #[test]
    fn five_and_six_choice_segments_are_reachable_and_fit_or_use_a_menu() {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        for count in [5, 6] {
            let options: Vec<_> = (1..=count).map(|i| json!({"label":format!("Mode {i}"),"value":i.to_string()})).collect();
            let view: PluginView = serde_json::from_value(json!({"id":"mode","title":"Mode","spec":{"sections":[
                {"kind":"section","lead":{"kind":"choice","options":options,"value":"$local.mode",
                    "on_change":{"kind":"set_local","key":"mode","value":"$local.value"}}}
            ]}})).unwrap();
            let wide = draw_at_width(&mut app, view.clone(), false, 800.0);
            let segments: Vec<_> = wide.hit_regions.iter().filter(|hit| hit.payload.starts_with("s0/lead/")).collect();
            assert_eq!(segments.len(), count);
            app.handle_hit_action("view:button", &segments.last().unwrap().payload, &mut Vec::new());
            assert_eq!(app.state.local_states["studio/mode/"]["mode"], count.to_string());
            let wide = draw_at_width(&mut app, view.clone(), false, 800.0);
            let last = segments.last().unwrap().rect;
            assert!(wide.all_commands().any(|draw| matches!(draw, DrawCommand::StrokeRect { rect, .. }
                if (rect.x - last.x).abs() <= 0.5 && (rect.w - last.w).abs() <= 0.5)));
            assert!(draw_at_width(&mut app, view, false, 240.0).hit_regions.iter()
                .any(|hit| hit.action == "view:menu" && hit.payload == "s0/lead"));
        }
    }

    #[test]
    fn short_single_choice_exposes_options_and_keeps_the_unselected_placeholder() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let view: PluginView = serde_json::from_value(json!({
            "id":"mode","title":"Mode","spec":{"sections":[{"kind":"section","children":[
                {"kind":"field","label":"Mix","indent":"1","control":{"kind":"choice","value":"$local.mode",
                    "placeholder":"Choose a mix","options":[{"label":"Mono","value":"mono"},
                        {"label":"Stereo","value":"stereo","badge":"default"}],
                    "footer_actions":[
                        {"kind":"button","label":"New item…","action":{"kind":"set_local","key":"adding","value":"true"}},
                        {"kind":"button","label":"Edit selected item…","action":{"kind":"set_local","key":"editing","value":"true"}}],
                    "on_change":{"kind":"set_local","key":"mode"}}}
            ]}]}
        })).unwrap();
        let unset = draw(&mut app, view.clone(), false);
        assert!(unset.commands.iter().any(|c| matches!(c, DrawCommand::Text { text, .. } if text == "Choose a mix")));
        assert!(!unset.hit_regions.iter().any(|hit| hit.payload == "s0/0/0"));
        app.state.set_local_value("studio/mode/", "mode", json!("stereo"));
        let selected = draw(&mut app, view.clone(), false);
        assert!(selected.hit_regions.iter().any(|hit| hit.action == "view:button" && hit.payload == "s0/0/0"));
        let trigger = selected.hit_regions.iter().find(|hit| hit.action == "view:menu").unwrap();
        assert_eq!(trigger.rect.w, 44.0);
        app.handle_hit_action("view:menu", &trigger.payload, &mut Vec::new());
        let open = draw(&mut app, view, false);
        assert!(open.overlay.iter().any(|c| matches!(c, DrawCommand::Text { text, .. } if text == "default")));
        assert!(open.hit_regions.iter().any(|hit| hit.action == "view:button" && hit.payload == "s0/0/footer/0"));
        let edit = "Edit selected item…";
        let edit_width = CachedTextMeasurer::new().measure_width(edit, TypeRole::Ui.metrics().size, false, FontWeight::Regular);
        assert!(open.overlay.iter().any(|c| matches!(c, DrawCommand::Text { text, max_width: Some(width), .. }
            if text == edit && *width >= edit_width)));
    }

    #[test]
    fn short_multiselect_keeps_inline_pills_and_footer_actions() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.local_states.insert("studio/channels/".into(), json!({"channels":["l"]}));
        let view: PluginView = serde_json::from_value(json!({
            "id":"channels","title":"Channels","spec":{"sections":[{"kind":"section","children":[
                {"kind":"field","label":"Stereo","control":{"kind":"choice","multiple":true,"value":"$local.channels",
                    "options":[{"label":"L","value":"l","badge":"default"},{"label":"R","value":"r"}],
                    "footer_actions":[{"kind":"button","label":"Add channel","action":{"kind":"set_local","key":"adding","value":"true"}}],
                    "on_change":{"kind":"set_local","key":"channels"}}}
            ]}]}
        })).unwrap();
        let frame = draw(&mut app, view.clone(), false);
        assert!(frame.hit_regions.iter().any(|hit| hit.action == "view:button" && hit.payload == "s0/0/0"));
        assert!(frame.hit_regions.iter().any(|hit| hit.action == "view:menu" && hit.payload == "s0/0"));
        app.page_interaction.menu = Some("s0/0".into());
        let frame = draw(&mut app, view.clone(), false);
        assert!(frame.hit_regions.iter().any(|hit| hit.action == "view:button" && hit.payload == "s0/0/footer/0"));
        app.handle_hit_action("view:button", "s0/0/option/1", &mut Vec::new());
        assert_eq!(app.page_interaction.menu.as_deref(), Some("s0/0"));
        assert_eq!(app.state.local_states["studio/channels/"]["channels"], json!(["l","r"]));
        draw(&mut app, view, false);
        app.handle_hit_action("view:button", "s0/0/footer/0", &mut Vec::new());
        assert!(app.page_interaction.menu.is_none());
        app.page_interaction.menu = Some("s0/0".into());
        app.close_transient_menus("global:settings");
        assert!(app.page_interaction.menu.is_none());
    }

    #[test]
    fn flat_rows_skip_hidden_nodes_and_bind_actions_to_each_record() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.plugin_view_data.insert("studio".into(), json!({"live_state":{"tracks":[
            {"id":"hidden","kind":"hidden"},
            {"id":"rhythm","kind":"field","name":"Rhythm","depth":3,"value":true},
            {"id":"notice","kind":"notice"},
            {"id":"voice","kind":"field","name":"Voice","depth":0,"value":false}
        ]}}));
        let view: PluginView = serde_json::from_value(json!({
            "id":"tracks","title":"Tracks","data":{"tracks":"state.tracks"},
            "spec":{"sections":[{"kind":"section","when":"false","children":[{"kind":"item","title":"Invisible"}]},
                {"kind":"section","children":[{"kind":"list","source":"$doc.tracks","key":"$item.id","templates":[
                    {"kind":"notice","when":"$item.kind == \"notice\"","tone":"warning","text":"Check the source",
                        "detail":"The room changed","actions":[{"kind":"button","label":"Resolve","action":{"kind":"set_local","key":"fixed"}}]},
                    {"kind":"field","when":"$item.kind == \"field\"","label":"{$item.name}","indent":"$item.depth",
                        "control":{"kind":"toggle","value":"$item.value",
                            "on_change":{"kind":"set_local","key":"selection","value":"$item.id"}}}
                ]}]}]}
        })).unwrap();
        let frame = draw(&mut app, view, false);
        let rhythm = app.page_frame.actions.iter().find(|a| a.item.as_ref().is_some_and(|v| v["id"] == "rhythm")).unwrap();
        let voice = app.page_frame.actions.iter().find(|a| a.item.as_ref().is_some_and(|v| v["id"] == "voice")).unwrap();
        let rect = |id: &str| frame.hit_regions.iter().find(|hit| hit.payload == id).unwrap().rect;
        assert_eq!(rect(&rhythm.id).x, rect(&voice.id).x);
        assert!(rect(&voice.id).y - rect(&rhythm.id).y > 90.0);
        assert!(!frame.commands.iter().any(|command| matches!(command, DrawCommand::Text { text, .. } if text == "Invisible")));
        let action = voice.clone();
        app.activate_view_action(action, &mut Vec::new());
        assert_eq!(app.state.local_states["studio/tracks/"]["selection"], "voice");
    }

    #[test]
    fn offline_invokes_are_inert_and_local_actions_still_run() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let click = |label: &str, action| json!({"kind":"button","label":label,"action":action});
        let view = serde_json::from_value(json!({"id":"gallery","title":"Gallery","spec":{"sections":[
            {"kind":"section","actions":[
                click("Run", json!({"kind":"invoke","tool":"generate"})),
                click("Keep", json!({"kind":"set_local","key":"filter","value":"true"})),
                click("Compose", json!({"kind":"compose","text":"Recipe"}))
            ], "children":[
                {"kind":"field","label":"Track","control":{"kind":"toggle","value":"true","on_change":{"kind":"invoke","tool":"track"}}},
                {"kind":"item","title":"More","action":{"kind":"open","target":{"kind":"url","href":"https://example.com/"}}}
            ]}
        ]}})).unwrap();
        let scene = draw(&mut app, view, true);
        let hits = |act, payload| scene.hit_regions.iter().any(|region| region.action == act && region.payload == payload);
        assert!(!hits("view:button", "s0/a0") && !hits("view:button", "s0/0"));
        assert!(hits("view:button", "s0/a1") && hits("view:button", "s0/a2") && hits("view:button", "s0/1"));
        let mut intents = Vec::new();
        for action in app.page_frame.actions.clone() {
            app.activate_view_action(action, &mut intents);
        }
        assert_eq!(app.state.local_states["studio/gallery/"]["filter"], true);
        assert!(intents.iter().any(|i| matches!(i, crate::state::ClientIntent::FocusComposerAtEnd)));
        assert!(intents.iter().any(|i| matches!(i, crate::state::ClientIntent::OpenTarget { .. })));
        assert_eq!(app.compute_next_timer_ms(), None);
    }

    #[test]
    fn disabled_input_dims_its_placeholder_like_a_filled_field() {
        use vf_gpui::scene::DrawCommand;
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let view: PluginView = serde_json::from_value(json!({
            "id":"recipes","title":"Recipes","spec":{"sections":[{"kind":"section","children":[
                {"kind":"input","value":"\"\"","placeholder":"Empty name","on_submit":{"kind":"invoke","tool":"save"}},
                {"kind":"input","value":"\"Filled name\"","on_submit":{"kind":"invoke","tool":"save"}}
            ]}]}
        })).unwrap();
        let online = draw(&mut app, view.clone(), false);
        let offline = draw(&mut app, view, true);
        let color = |frame: &vf_gpui::scene::SceneFrame, label: &str| {
            frame.commands.iter().find_map(|command| match command {
                DrawCommand::Text { text, color, .. } if text == label => Some(color.clone()),
                _ => None,
            }).unwrap()
        };
        assert_ne!(color(&online, "Empty name"), color(&offline, "Empty name"));
        assert_eq!(color(&offline, "Empty name"), color(&offline, "Filled name"));
        assert!(online.hit_regions.iter().any(|hit| hit.action == "view:edit"));
        assert!(!offline.hit_regions.iter().any(|hit| hit.action == "view:edit"));
    }

    #[test]
    fn keyed_list_actions_follow_records_when_groups_reorder() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let view: PluginView = serde_json::from_value(json!({
            "id":"devices","title":"Devices","data":{"rows":"records.rows"},
            "spec":{"sections":[{"kind":"section","children":[{
                "kind":"list","source":"$doc.rows","key":"$item.id","group_by":"$item.room","empty":"No devices",
                "template":{"kind":"item","title":"{$item.id}","action":{"kind":"compose","text":"{$item.id}"}}
            }]}]}
        })).unwrap();
        let first = json!({"id":"lamp/1","room":"Office"});
        let second = json!({"id":"fan","room":"Attic"});
        let mut keys = BTreeMap::new();
        for rows in [[first.clone(), second.clone()], [second, first]] {
            app.state.plugin_view_data.insert("studio".into(), json!({"recent_records":{"rows":rows}}));
            app.page_frame = PageFrame::default();
            draw(&mut app, view.clone(), false);
            assert_eq!(app.page_frame.actions.len(), 2);
            for action in &app.page_frame.actions {
                let record = action.item.as_ref().unwrap()["id"].as_str().unwrap();
                let prior = keys.insert(record.to_owned(), action.id.clone());
                assert!(prior.is_none_or(|prior| action.id == prior));
            }
        }
        assert_ne!(keys["lamp/1"], keys["fan"]);
    }

    #[test]
    fn blank_and_unknown_leading_icons_keep_list_titles_aligned() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.plugin_view_data.insert("studio".into(), json!({"recent_records":{"rows":[
            {"title":"Known","icon":"power"}, {"title":"Unknown","icon":"typo"}, {"title":"Blank","icon":""}
        ]}}));
        for status in [None, Some("busy")] {
            let template = json!({"kind":"item","title":"{$item.title}","leading":"{$item.icon}","status":status});
            let view = serde_json::from_value(json!({"id":"devices","title":"Devices","data":{"rows":"records.rows"},
                "spec":{"sections":[{"kind":"section","children":[
                    {"kind":"list","source":"$doc.rows","template":template}
                ]}]}
            })).unwrap();
            let scene = draw(&mut app, view, false);
            let titles: Vec<_> = scene.commands.iter().filter_map(|cmd| match cmd {
                DrawCommand::Text { x, text, .. } if matches!(text.as_str(), "Known" | "Unknown" | "Blank") => Some(*x),
                _ => None,
            }).collect();
            assert_eq!(titles, [if status.is_some() { 56.0 } else { 40.0 }; 3]);
            assert_eq!(scene.commands.iter().filter(|cmd| matches!(cmd, DrawCommand::Icon { id: IconId::Power, .. })).count(), 1);
        }
    }

    #[test]
    fn stopped_plugin_with_no_updates_has_a_clock_independent_notice() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.connection = crate::state::ConnectionStatus::Connected;
        let view = serde_json::from_value(json!({"id":"devices","title":"Devices","spec":{"sections":[
            {"kind":"section","children":[{"kind":"item","title":"Lamp"}]}
        ]}})).unwrap();
        app.state.register_plugin_entry(crate::state::PluginRegistration {
            plugin_id: "studio".into(), content_hash: "test".into(), views: vec![view],
            service_health: Some(ServiceHealthView::Stopped), ..Default::default()
        });
        app.right_stage = crate::inspector::RightStageMode::PluginPanel {
            plugin_id: "studio".into(), view_id: "devices".into(), param: None,
        };
        for clock in [60_000, 180_000] {
            app.local_clock_ms = clock;
            let frame = app.render_frame(1440.0, 900.0, 2.0);
            let notices: Vec<_> = frame.scene.commands.iter().filter_map(|cmd| match cmd {
                DrawCommand::Text { text, .. } if text.starts_with("Not ") => Some(text.as_str()),
                _ => None,
            }).collect();
            assert_eq!(notices, ["Not running"]);
        }
    }

    #[test]
    fn tile_cover_track_touch_and_canvas_anchor_share_the_real_components() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let hash = "ab".repeat(32);
        app.state.plugin_view_data.insert("studio".into(), json!({"recent_records":{"images":[{"title":"One","hash":hash}]}}));
        let view = serde_json::from_value(json!({
            "id":"gallery","title":"Gallery","data":{"images":"records.images"},"spec":{"sections":[
                {"kind":"section","children":[
                    {"kind":"field","label":"Guidance","control":{"kind":"number","value":"4","min":1,"max":10,
                        "on_change":{"kind":"set_local","key":"g"}}},
                    {"kind":"list","layout":"tiles","source":"$doc.images",
                        "template":{"kind":"item","title":"{$item.title}","image":"{$item.hash}"}}
                ]}
            ]}
        })).unwrap();
        let scene = draw(&mut app, view, false);
        assert!(scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::Image { rect, cover: true, .. } if rect.w == rect.h)));
        let slide = scene.hit_regions.iter().find(|r| r.action == "view:slide").unwrap();
        assert_eq!(slide.rect.h, 44.0);
        assert!(scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::FillRect { rect, .. } if rect.w == 1.5 && rect.h == 12.0)));

        app.state.session = Some(vf_harness_proto::tree::SessionMeta {
            uid: "session".into(), title: "Test".into(), workspace_root: "/workspace".into(),
            active_branch: "main".into(), created_ms: 0, archived: false,
        });
        let scene = draw(&mut app, PluginView {
            id: "canvas".into(), title: "Canvas".into(), kind: ViewKind::Canvas, param: None, data: Default::default(),
            spec: None, entrypoint: Some("surfaces/canvas.html".into()),
        }, false);
        assert!(scene.dom_anchors.iter().any(|a| a.visible && matches!(&a.kind,
            DomAnchorKind::SurfaceIframe { entrypoint, .. } if entrypoint == "/plugins/studio/surfaces/canvas.html")));
    }

    #[test]
    fn unlabelled_ghost_text_starts_on_the_label_edge_and_caption_chevron_centers_on_field_options() {
        let set = json!({"kind":"set_local","key":"value"});
        let view: PluginView = serde_json::from_value(json!({
            "id":"edges","title":"Edges","spec":{"sections":[{"kind":"section","children":[
                {"kind":"field","label":"Pick","control":{"kind":"choice","value":"null",
                    "options":[{"label":"X","value":"x","badge":"Hint"},{"label":"Y","value":"y"}],"on_change":set}},
                {"kind":"caption","label":"Outfit","value":"Winter coat","action":set},
                {"kind":"field","label":"","control":{"kind":"button","label":"+ New slot","variant":"ghost","action":set}}
            ]}]}
        })).unwrap();
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let measure = CachedTextMeasurer::new();
        let size = TypeRole::Ui.metrics().size;
        for (width, target_w) in [(960.0, 24.0), (390.0, 44.0)] {
            let scene = draw_page(&mut app, view.clone(), false, width, 800.0, false);
            let hit = |payload: &str, action: &str| scene.hit_regions.iter()
                .find(|hit| hit.payload == payload && hit.action == action).unwrap().rect;
            let text_x = |label: &str| scene.commands.iter().find_map(|cmd| match cmd {
                DrawCommand::Text { text, x, .. } if text == label => Some(*x),
                _ => None,
            }).unwrap();
            assert_eq!(text_x("Pick"), 16.0);
            let slot_left = text_x("+ New slot") - measure.measure_width("+ New slot", size, false, FontWeight::Regular) * 0.5;
            // Labels snap to device pixels, so the text edge lands within half a device pixel.
            assert!((slot_left - 16.0).abs() <= 0.25, "{width}: {slot_left}");
            assert!(hit("s0/2", "view:button").w >= target_w);
            let options = hit("s0/0", "view:menu");
            let chevron = scene.commands.iter().find_map(|cmd| match cmd {
                DrawCommand::Icon { id: IconId::ChevRight, rect, .. } => Some(*rect),
                _ => None,
            }).unwrap();
            assert_eq!(chevron.x + chevron.w * 0.5, options.x + options.w * 0.5, "{width}");
        }
    }

    #[test]
    fn split_and_form_width_follow_the_page_width_not_the_window() {
        let view: PluginView = serde_json::from_value(json!({
            "id":"create","title":"Create","spec":{
                "sections":[{"kind":"section","children":[{"kind":"caption","label":"Result","value":"None"}]}],
                "sidebar":[{"kind":"section","children":[{"kind":"caption","label":"Prompt","value":"Rain"}]}]
            }
        })).unwrap();
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let mut form_at = |window: f32, page: f32| {
            let _ = draw_page_in(&mut app, &view, false, window, Rect::new(window - page, 44.0, page, 800.0), true,
                &CachedTextMeasurer::new());
            app.page_frame.sidebar_scroll.map(|(form, _)| form.w)
        };
        // Pages beside a docked rail in 800, 900, 960 and 1100 windows, the 800 window with the rail closed,
        // the edges of both form widths and a 1440 window.
        for (page, form) in [
            (568.0_f32, None), (659.0, None), (660.0, Some(360.0)), (668.0, Some(360.0)), (728.0, Some(360.0)),
            (800.0, Some(360.0)), (839.0, Some(360.0)), (840.0, Some(420.0)), (868.0, Some(420.0)), (1208.0, Some(420.0)),
        ] {
            let narrow_window = form_at(page.max(800.0), page);
            assert_eq!(narrow_window, form, "page {page}");
            assert_eq!(form_at(1440.0, page), narrow_window, "page {page} lays out the same in any window");
            let results_min = if form == Some(420.0) { 420.0 } else { RESULTS_MIN_W };
            if let Some(form) = form {
                assert!(page - form >= results_min, "page {page}: results keep {results_min}");
            }
        }
    }

    #[test]
    fn dimension_pair_keeps_both_inputs_and_reset_on_one_row() {
        let reset = json!({"kind":"set_local","key":"width","value":"1000"});
        let view: PluginView = serde_json::from_value(json!({
            "id":"size","title":"Size","spec":{"sections":[{"kind":"section","children":[
                {"kind":"field","label":"","modified":"true","on_reset":reset,
                 "control":{"kind":"number","value":"1000","on_change":{"kind":"set_local","key":"width"}}},
                {"kind":"field","label":"×","modified":"true","on_reset":{"kind":"set_local","key":"height","value":"1400"},
                 "control":{"kind":"number","value":"1400","unit":"px","on_change":{"kind":"set_local","key":"height"}}}
            ]}]}
        })).unwrap();
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        for viewport in [390.0, 1024.0, 1440.0] {
            let scene = draw_at_width(&mut app, view.clone(), false, viewport);
            let hit = |id| scene.hit_regions.iter().find(|hit| hit.payload == id && !hit.action.is_empty()).unwrap().rect;
            let (wide, high) = (hit("s0/0"), hit("s0/1"));
            let (reset_w, reset_h) = (hit("s0/0/reset"), hit("s0/1/reset"));
            assert_eq!((wide.w, high.w, high.x - wide.right(), wide.y), (64.0, 64.0, 20.0, high.y));
            assert!(high.right() < reset_w.x && reset_w.right() <= reset_h.x && reset_h.right() <= viewport);
            if viewport == 390.0 {
                assert_eq!((wide.h, high.h, reset_w.h, reset_h.h), (44.0, 44.0, 44.0, 44.0));
            }
            let count = |label| scene.commands.iter()
                .filter(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text == label)).count();
            for label in ["×", "1000", "1400", "px"] { assert_eq!(count(label), 1, "{label}"); }
            assert_eq!(count("1400 px"), 0);
        }
    }

    #[test]
    fn menu_search_matches_label_value_and_badge_without_case() {
        let mut options = vec![
            json!({"label":"R12 style","value":"other"}),
            json!({"label":"Harbor","value":"r12-style.safetensors"}),
            json!({"label":"Vivid","value":"vivid","badge":"Bundle R12"}),
        ];
        options.extend((0..6).map(|i| json!({"label":format!("File {i}"),"value":format!("file{i}")})));
        let view = serde_json::from_value(json!({
            "id":"options","title":"Options","spec":{"sections":[{"kind":"section","children":[
                {"kind":"field","label":"Adapter","control":{"kind":"choice","value":"null","options":options,
                 "on_change":{"kind":"set_local","key":"adapter"}}}
            ]}]}
        })).unwrap();
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.page_interaction.menu = Some("s0/0".into());
        app.page_interaction.menu_query = "r12".into();
        let scene = draw(&mut app, view, false);
        let options: Vec<_> = scene.hit_regions.iter().filter(|hit| hit.payload.starts_with("s0/0/option/"))
            .map(|hit| hit.payload.as_str()).collect();
        assert_eq!(options, ["s0/0/option/0", "s0/0/option/1", "s0/0/option/2"]);
    }

    #[test]
    fn hero_tiles_expand_the_latest_group_and_keep_history_compact() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let view: PluginView = serde_json::from_value(json!({
            "id":"tiles","title":"Tiles","data":{"images":"records.images"},
            "spec":{"sections":[{"kind":"section","children":[
                {"kind":"list","layout":"hero_tiles","source":"$doc.images","group_by":"$item.group",
                 "template":{"kind":"item","title":"{$item.title}","image":"{$item.hash}"}}
            ]}]}
        })).unwrap();
        assert!(has_tiles(&view));
        for (width, count, expected_cols, expected_w) in [
            (788.0, 1, 1, 579.6), (788.0, 2, 2, 364.0), (788.0, 4, 2, 364.0),
            (788.0, 5, 4, 176.0), (248.0, 2, 1, 200.0), (1640.0, 5, 5, 308.8),
        ] {
            let history = usize::from(count <= 2 || width == 1640.0);
            let images: Vec<_> = (0..count + history).map(|i| json!({
                "title":format!("#{i}"),"hash":format!("{i:064x}"),"width":1024,"height":1024,
                "group":if i < count { "Latest" } else { "History" },
            })).collect();
            app.state.plugin_view_data.insert("studio".into(), json!({"recent_records":{"images":images}}));
            let scene = draw_page(&mut app, view.clone(), false, width, 828.0, true);
            let tiles: Vec<_> = scene.commands.iter().filter_map(|command| match command {
                DrawCommand::Image { rect, .. } => Some(*rect), _ => None,
            }).collect();
            assert_eq!(tiles.len(), count + history);
            assert_eq!(tiles.iter().take_while(|r| r.y == tiles[0].y).count(), expected_cols);
            for tile in &tiles[..count] {
                assert!((tile.w - expected_w).abs() <= 0.5 && (tile.h - tile.w).abs() <= 0.5);
            }
            if let Some(tile) = tiles.get(count) {
                assert_eq!(tile.w, (width - 48.0_f32).min(280.0));
            }
        }
        // Older groups share one tile width that never outgrows the latest group's tiles.
        for (width, older, latest_w, history_w) in [
            (432.0, vec![1], 186.0, 186.0), (788.0, vec![1], 176.0, 176.0), (1640.0, vec![1, 2, 4], 308.8, 280.0),
            (788.0, vec![1, 2, 4], 176.0, 176.0),
        ] {
            let latest = if width == 432.0 { 4 } else { 5 };
            let groups: Vec<usize> = std::iter::once(latest).chain(older.iter().copied()).collect();
            let images: Vec<_> = groups.iter().enumerate().flat_map(|(g, &n)| (0..n).map(move |i| json!({
                "title":format!("#{g}-{i}"),"hash":format!("{:064x}", g * 16 + i),"width":1024,"height":1024,
                "group":format!("Run {g}"),
            }))).collect();
            app.state.plugin_view_data.insert("studio".into(), json!({"recent_records":{"images":images}}));
            let scene = draw_page(&mut app, view.clone(), false, width, 3000.0, true);
            let widths: Vec<f32> = scene.commands.iter().filter_map(|command| match command {
                DrawCommand::Image { rect, .. } => Some(rect.w), _ => None,
            }).collect();
            assert_eq!(widths.len(), groups.iter().sum::<usize>());
            assert!(widths[..latest].iter().all(|w| (w - latest_w).abs() <= 0.5), "{width}: {widths:?}");
            assert!(widths[latest..].iter().all(|w| (w - history_w).abs() <= 0.5 && *w <= widths[0]), "{width}: {widths:?}");
        }
    }

    #[test]
    fn trailing_ghost_section_action_ends_its_text_on_the_section_edge() {
        let set = json!({"kind":"set_local","key":"compare"});
        let view: PluginView = serde_json::from_value(json!({
            "id":"results","title":"Results","spec":{"sections":[
                {"kind":"section","title":"Results","actions":[
                    {"kind":"button","label":"Compare","variant":"ghost","action":set}],
                 "children":[{"kind":"image","src":"ab".repeat(32),"aspect":"1:1"}]},
                {"kind":"section","title":"Saved","actions":[{"kind":"button","label":"Compare","action":set}],
                 "children":[{"kind":"image","src":"cd".repeat(32),"aspect":"1:1"}]}
            ]}
        })).unwrap();
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let measure = CachedTextMeasurer::new();
        let text_w = measure.measure_width("Compare", TypeRole::Ui.metrics().size, false, FontWeight::Regular);
        for width in [390.0, 1024.0, 1440.0] {
            let scene = draw_page(&mut app, view.clone(), false, width, 1600.0, true);
            let hit = |payload: &str| scene.hit_regions.iter()
                .find(|hit| hit.payload == payload && hit.action == "view:button").unwrap().rect;
            // The plain button's face ends on the section edge.
            let edge = hit("s1/a0").right();
            let ghost = scene.commands.iter().find_map(|cmd| match cmd {
                DrawCommand::Text { text, x, .. } if text == "Compare" => Some(*x),
                _ => None,
            }).unwrap();
            // Labels snap to device pixels, so the text edge lands within half a device pixel.
            assert!((ghost + text_w * 0.5 - edge).abs() <= 0.25, "{width}: text ends at {} not {edge}", ghost + text_w * 0.5);
            let target = hit("s0/a0");
            assert!(target.right() <= width, "{width}: {target:?}");
            if width == 390.0 { assert!(target.w >= 44.0 && target.h >= 44.0, "{target:?}"); }
        }
    }

    #[test]
    fn object_group_keys_split_runs_with_the_same_title() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let images: Vec<_> = [17, 23, 17].into_iter().enumerate().map(|(i, run)| json!({
            "run":run,"recipe":"Portrait","hash":format!("{i:064x}"),
        })).collect();
        app.state.plugin_view_data.insert("studio".into(), json!({"recent_records":{"images":images}}));
        for (group_by, titles, counts, order) in [
            (r#"object("key", $item.run, "title", $item.recipe)"#, 2, vec!["2 images", "1 image"], [0, 2, 1]),
            ("$item.recipe", 1, vec!["3 images"], [0, 1, 2]),
        ] {
            let view = serde_json::from_value(json!({
                "id":"images","title":"Images","data":{"images":"records.images"},"spec":{"sections":[
                    {"kind":"list","layout":"hero_tiles","source":"$doc.images","group_by":group_by,
                     "template":{"kind":"item","title":"","image":"{$item.hash}"}}
                ]}
            })).unwrap();
            let scene = draw_page(&mut app, view, false, 788.0, 1200.0, true);
            let labels: Vec<_> = scene.commands.iter().filter_map(|cmd| match cmd {
                DrawCommand::Text { text, .. } => Some(text.as_str()), _ => None,
            }).collect();
            assert_eq!(labels.iter().filter(|&&text| text == "Portrait").count(), titles);
            assert_eq!(labels.into_iter().filter(|s| s.ends_with("image") || s.ends_with("images")).collect::<Vec<_>>(), counts);
            let hashes: Vec<_> = scene.commands.iter().filter_map(|cmd| match cmd {
                DrawCommand::Image { hash, .. } => Some(hash.clone()), _ => None,
            }).collect();
            assert_eq!(hashes, order.map(|i| format!("{i:064x}")));
        }
    }

    #[test]
    fn declared_touch_section_actions_reserve_height_before_becoming_visible() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let view: PluginView = serde_json::from_value(json!({
            "id":"results","title":"Results","data":{"ready":"state.ready"},"spec":{"sections":[
                {"kind":"section","title":"Results","actions":[
                    {"kind":"button","label":"Compare","when":"$doc.ready == true","action":{"kind":"set_local","key":"compare"}}],
                 "children":[{"kind":"image","src":"ab".repeat(32),"aspect":"1:1"}]}
            ]}
        })).unwrap();
        let mut image_rects = Vec::new();
        for ready in [false, true] {
            app.state.plugin_view_data.insert("studio".into(), json!({"live_state":{"ready":ready}}));
            let scene = draw_page(&mut app, view.clone(), false, 390.0, 844.0, false);
            assert_eq!(scene.hit_regions.iter().any(|hit| hit.payload == "s0/a0" && hit.action == "view:button"), ready);
            image_rects.push(scene.commands.iter().find_map(|cmd| match cmd {
                DrawCommand::Image { rect, .. } => Some(*rect), _ => None,
            }).unwrap());
        }
        assert_eq!(image_rects[0], image_rects[1]);
    }

    #[test]
    fn duplicate_item_subtitle_uses_single_line_height_and_center() {
        let change = json!({"kind":"set_local","key":"adapter"});
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let view: PluginView = serde_json::from_value(json!({
            "id":"adapters","title":"Adapters","spec":{"sections":[
                {"kind":"section","children":[
                    {"kind":"item","title":"Grain","subtitle":"Grain","action":change},
                    {"kind":"item","title":"Tint","subtitle":"Blue tint","action":change}]}
            ]}
        })).unwrap();
        for (width, single, double) in [(1440.0, 32.0, 44.0), (390.0, 44.0, 52.0)] {
            let scene = draw_at_width(&mut app, view.clone(), false, width);
            let row = |id| scene.hit_regions.iter().find(|hit| hit.payload == id && hit.action == "view:button").unwrap().rect;
            let grain = row("s0/0");
            assert_eq!(grain.h, single);
            assert_eq!(row("s0/1").h, double);
            let labels = |label: &str| scene.commands.iter().filter_map(|cmd| match cmd {
                DrawCommand::Text { text, y, .. } if text == label => Some(*y), _ => None,
            }).collect::<Vec<_>>();
            assert_eq!(labels("Grain"), [grain.y + (single - TypeRole::Ui.metrics().line_height) * 0.5]);
            assert_eq!(labels("Blue tint").len(), 1);
        }
    }

    #[test]
    fn tile_caption_omits_duplicate_text_and_starts_subtitle_at_empty_title_edge() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        for (title, subtitle, label) in [("Grain", "Grain", "Grain"), ("", "Blue tint", "Blue tint")] {
            let view = serde_json::from_value(json!({
                "id":"tiles","title":"Tiles","spec":{"sections":[
                    {"kind":"list","layout":"tiles","source":"$doc.rows","template":
                        {"kind":"item","title":title,"subtitle":subtitle,"image":"ab".repeat(32)}}
                ]},"data":{"rows":"state.rows"}
            })).unwrap();
            app.state.plugin_view_data.insert("studio".into(), json!({"live_state":{"rows":[{}]}}));
            let scene = draw_page(&mut app, view, false, 788.0, 800.0, true);
            let image_x = scene.commands.iter().find_map(|cmd| match cmd {
                DrawCommand::Image { rect, .. } => Some(rect.x), _ => None,
            }).unwrap();
            let caption_x: Vec<_> = scene.commands.iter().filter_map(|cmd| match cmd {
                DrawCommand::Text { text, x, .. } if text == label => Some(*x), _ => None,
            }).collect();
            assert_eq!(caption_x, [image_x]);
        }
    }

    #[test]
    fn standalone_canvas_image_is_vertically_centered_on_desktop() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let view: PluginView = serde_json::from_value(json!({
            "id":"image","title":"Image","spec":{"sections":[{"kind":"section","children":[
                {"kind":"image","src":"ab".repeat(32),"aspect":"1:1"}
            ]}]}
        })).unwrap();
        for (width, top) in [(788.0, 44.0 + 44.0), (390.0, 44.0 + 24.0)] {
            let scene = draw_page(&mut app, view.clone(), false, width, 828.0, true);
            let image = scene.commands.iter().find_map(|command| match command {
                DrawCommand::Image { rect, .. } => Some(*rect), _ => None,
            }).unwrap();
            assert_eq!(image.y, top);
            if width == 788.0 { assert_eq!(image.y - 44.0, 44.0 + 828.0 - image.bottom()); }
        }
    }

    #[test]
    fn group_header_shows_only_meta_that_every_row_shares() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.plugin_view_data.insert("studio".into(), json!({"live_state":{"rows":[
            {"group":"Same","title":"a1","meta":"model-a"}, {"group":"Same","title":"a2","meta":"model-a"},
            {"group":"Mixed","title":"b1","meta":"2×"}, {"group":"Mixed","title":"b2"},
            {"group":"Seeds","title":"c1","meta":["2 values","seed 1"]}, {"group":"Seeds","title":"c2","meta":["2 values","seed 2"]},
            {"group":"Repeated","title":"d1","meta":["1 image","same seed"]}, {"group":"Repeated","title":"d2","meta":["1 image","same seed"]},
            {"group":"Edited","title":"e1","meta":["3 values","seed 3"]}
        ]}}));
        let view = serde_json::from_value(json!({
            "id":"groups","title":"Groups","data":{"rows":"state.rows"},"spec":{"sections":[
                {"kind":"section","children":[{"kind":"list","source":"$doc.rows","group_by":"$item.group",
                    "group_meta":"$item.meta","template":{"kind":"item","title":"{$item.title}"}}]}
            ]}
        })).unwrap();
        let scene = draw_at_width(&mut app, view, false, 1440.0);
        let count = |label: &str| scene.commands.iter()
            .filter(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text == label)).count();
        assert_eq!(count("model-a"), 1);
        assert_eq!(count("2×"), 0);
        assert_eq!(count("2 images"), 3);
        assert_eq!(count("1 image"), 1);
        assert_eq!(count("3 values"), 0);
        assert_eq!(count("same seed"), 1);
        assert_eq!(count("2 values"), 1);
        assert_eq!((count("seed 1"), count("seed 2")), (0, 0));
    }

    #[test]
    fn consecutive_sidebar_caption_sections_share_one_value_axis() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.plugin_view_data.insert("studio".into(), json!({"live_state":{"picks":[
            {"label":"Character","value":"Mira","depth":0}, {"label":"Hat","value":"Beret","depth":1},
            {"label":"Outfit","value":"Winter coat","depth":0,"note":"Winter coat changed"}
        ]}}));
        let set = json!({"kind":"set_local","key":"value"});
        let view = serde_json::from_value(json!({
            "id":"image","title":"Image","data":{"picks":"state.picks"},"spec":{
                "sections":[{"kind":"section","children":[{"kind":"caption","label":"Main","value":"Body"}]}],
                "sidebar":[
                    {"kind":"section","title":"Selections","children":[{"kind":"list","source":"$doc.picks","templates":[
                        {"kind":"notice","text":"{$item.note}","tone":"warning","when":"$item.note != null"},
                        {"kind":"caption","label":"{$item.label}","value":"{$item.value}","indent":"$item.depth"}]}]},
                    {"kind":"section","title":"Frozen settings","children":[
                        {"kind":"caption","label":"Model","value":"model-x"}, {"kind":"caption","label":"Seed","value":"8208"}]},
                    {"kind":"section","title":"Edit","children":[
                        {"kind":"field","label":"Name","control":{"kind":"input","value":"null","on_submit":set}},
                        {"kind":"caption","label":"Note","value":"Kept"}]}
                ]
            }
        })).unwrap();
        let scene = draw_at_width(&mut app, view, false, 1440.0);
        let text_x = |label: &str| scene.commands.iter().find_map(|cmd| match cmd {
            DrawCommand::Text { text, x, .. } if text == label => Some(*x),
            _ => None,
        }).unwrap();
        let measure = CachedTextMeasurer::new();
        let size = TypeRole::Ui.metrics().size;
        let widest = ["Character", "Model", "Seed"].map(|label| measure.measure_width(label, size, false, FontWeight::Regular).ceil())
            .into_iter().chain([14.0 + measure.measure_width("Hat", size, false, FontWeight::Regular).ceil()]).fold(0.0, f32::max);
        let axis = 16.0 + widest + 12.0;
        for value in ["Mira", "Beret"] {
            assert_eq!(text_x(value), axis, "{value}");
        }
        for value in ["model-x", "8208", "Kept"] {
            assert_eq!(text_x(value), 16.0 + 112.0, "{value}");
        }
    }

    #[test]
    fn item_value_uses_monospace_only_for_readings() {
        for (value, mono) in [
            ("02:18", true), ("3/5", true), ("60%", true), ("1.5", true),
            ("3 slots", false), ("pinned", false), ("10", false), ("2 items", false), ("", false), ("v1.2", false),
        ] {
            assert_eq!(item_value_metrics(value).mono, mono, "{value}");
        }
    }

    #[test]
    fn page_paint_cache_invalidates_on_direct_data_mutation_and_starting_spinner() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.plugin_view_data.insert("studio".into(), json!({"live_state":{"label":"Before"}}));
        let view: PluginView = serde_json::from_value(json!({
            "id":"gallery","title":"Gallery","data":{"label":"state.label"},
            "spec":{"sections":[{"kind":"section","children":[{"kind":"caption","label":"State","value":"{$doc.label}"}]}]}
        })).unwrap();
        let pal = Palette2026::for_mode(app.mode);
        let measure = CachedTextMeasurer::new();
        let body = Rect::new(0.0, 0.0, 640.0, 480.0);
        let render_one = |app: &VfWebApp, service: Option<ServiceHealthView>, now_ms: u64, scroll: f32, cached: bool| {
            let mut scene = SceneBuilder::new(640.0, 480.0, 2.0);
            let mut plates = ui::surface::Plates::default();
            let mut frame = PageFrame::default();
            let page = Page {
                global: false, invokes_available: true, compose_new_session: false,
                state: &app.state, interaction: &app.page_interaction, plugin: "studio", view: &view,
                param: None, offline: false, offline_since_ms: None, local_ms: 0, service, stage: true,
                anchor: None, busy_action: None, run_action: None, stop_target: None, obscured: false, coarse: false, now_ms,
            };
            let max = if cached {
                page.render_cached(&mut scene, &pal, &measure, body, scroll, &mut plates, &mut frame, app)
            } else {
                page.render(&mut scene, &pal, &measure, body, scroll, &mut plates, &mut frame)
            };
            (scene.finish(), max)
        };
        let has_text = |frame: &SceneFrame, needle: &str| frame.commands.iter().any(|c| matches!(c, DrawCommand::Text { text, .. } if text == needle));

        let (first, _) = render_one(&app, None, 0, 0.0, true);
        assert!(has_text(&first, "Before"));
        let doc_before = Arc::clone(&app.page_paint.borrow().as_ref().unwrap().doc.doc);

        // Steady-state hit and scroll-miss (penetrating PagePaint while reusing Arc<Value> doc) match uncached render.
        let (steady, steady_max) = render_one(&app, None, 0, 0.0, true);
        let (ref_steady, ref_steady_max) = render_one(&app, None, 0, 0.0, false);
        assert_eq!(steady.commands, ref_steady.commands);
        assert_eq!(steady.hit_regions, ref_steady.hit_regions);
        assert_eq!(steady_max, ref_steady_max);

        let (scrolled, scroll_max) = render_one(&app, None, 0, 12.0, true);
        let (ref_scrolled, ref_scroll_max) = render_one(&app, None, 0, 12.0, false);
        assert!(Arc::ptr_eq(&doc_before, &app.page_paint.borrow().as_ref().unwrap().doc.doc));
        assert_eq!(scrolled.commands, ref_scrolled.commands);
        assert_eq!(scroll_max, ref_scroll_max);

        // Direct in-place mutation of plugin_view_data invalidates both doc cache and PagePaint immediately.
        app.state.plugin_view_data.get_mut("studio").unwrap()["live_state"]["label"] = json!("After");
        let (mutated, _) = render_one(&app, None, 0, 12.0, true);
        assert!(has_text(&mutated, "After"));
        assert!(!has_text(&mutated, "Before"));

        // ServiceHealthView::Starting with advancing now_ms bypasses static PagePaint cache.
        let (spin_a, _) = render_one(&app, Some(ServiceHealthView::Starting), 100, 0.0, true);
        let (spin_b, _) = render_one(&app, Some(ServiceHealthView::Starting), 400, 0.0, true);
        assert_ne!(spin_a.commands, spin_b.commands);
        assert!(app.page_paint.borrow().as_ref().unwrap().paint.is_none());
    }

    #[test]
    fn is_view_hit_matches_quarantined_plugin_retry_action() {
        assert!(is_view_hit("view:action:0"));
        assert!(is_view_hit("plugin:row:1"));
        assert!(is_view_hit("ring0:retry_plugin"));
        assert!(is_view_hit("ring0:retry_plugin:studio"));
        assert!(!is_view_hit("ring0:menu"));
    }

    #[test]
    fn canvas_page_keeps_bg0_and_padding_with_visible_notices() {
        let tile_view: PluginView = serde_json::from_value(json!({
            "id": "gallery",
            "title": "Gallery",
            "data": {
                "show_notice": "state.show_notice",
                "failures": "state.failures",
                "tiles": "state.tiles"
            },
            "spec": {
                "sections": [
                    {
                        "kind": "section",
                        "when": "$doc.show_notice",
                        "children": [
                            { "kind": "notice", "tone": "warning", "text": "One job failed" },
                            {
                                "kind": "list",
                                "source": "$doc.failures",
                                "key": "$item.id",
                                "templates": [
                                    { "kind": "notice", "tone": "error", "text": "{$item.msg}" }
                                ]
                            }
                        ]
                    },
                    {
                        "kind": "section",
                        "children": [
                            {
                                "kind": "list",
                                "source": "$doc.tiles",
                                "key": "$item.id",
                                "layout": "tiles",
                                "template": {
                                    "kind": "item",
                                    "title": "{$item.title}",
                                    "aspect": "1:1"
                                }
                            }
                        ]
                    }
                ]
            }
        })).unwrap();
        let notice_only_view: PluginView = serde_json::from_value(json!({
            "id": "alerts",
            "title": "Alerts",
            "data": {
                "failures": "state.failures"
            },
            "spec": {
                "sections": [
                    {
                        "kind": "section",
                        "children": [
                            { "kind": "notice", "tone": "error", "text": "Only a notice" },
                            {
                                "kind": "list",
                                "source": "$doc.failures",
                                "key": "$item.id",
                                "templates": [
                                    { "kind": "notice", "tone": "error", "text": "{$item.msg}" }
                                ]
                            }
                        ]
                    }
                ]
            }
        })).unwrap();

        let render_view = |view: &PluginView, show_notice: bool| {
            let mut app = VfWebApp::new(ThemeMode::Light, false);
            app.state.plugin_view_data.insert("studio".into(), json!({
                "live_state": {
                    "show_notice": show_notice,
                    "failures": [{ "id": "f1", "msg": "Out of memory" }],
                    "tiles": [{ "id": "t1", "title": "#1" }]
                }
            }));
            let pal = Palette2026::for_mode(app.mode);
            let measure = CachedTextMeasurer::new();
            let body = Rect::new(0.0, 0.0, 640.0, 480.0);
            let mut scene = SceneBuilder::new(640.0, 480.0, 2.0);
            let mut plates = ui::surface::Plates::default();
            let mut frame = PageFrame::default();
            let page = Page {
                global: true, invokes_available: true, compose_new_session: false,
                state: &app.state, interaction: &app.page_interaction, plugin: "studio", view,
                param: None, offline: false, offline_since_ms: None, local_ms: 0, service: None, stage: true,
                anchor: None, busy_action: None, run_action: None, stop_target: None, obscured: false, coarse: false, now_ms: 0,
            };
            page.render(&mut scene, &pal, &measure, body, 0.0, &mut plates, &mut frame);
            (scene.finish(), pal)
        };
        let has_canvas_bg = |frame: &SceneFrame, pal: &Palette2026| frame.commands.iter().any(|cmd| {
            matches!(cmd, DrawCommand::FillRect { rect, color, .. }
                if rect.x == 0.0 && rect.y == 0.0 && rect.w == 640.0 && rect.h == 480.0 && *color == pal.bg0.to_css())
        });
        let text_x = |frame: &SceneFrame, needle: &str| frame.commands.iter().find_map(|cmd| {
            matches!(cmd, DrawCommand::Text { text, .. } if text == needle).then(|| match cmd {
                DrawCommand::Text { x, .. } => *x,
                _ => unreachable!(),
            })
        });

        let (plain, pal) = render_view(&tile_view, false);
        let (with_notice, _) = render_view(&tile_view, true);
        assert!(has_canvas_bg(&plain, &pal), "plain tile canvas should paint bg0");
        assert!(has_canvas_bg(&with_notice, &pal), "tile canvas with visible notices must keep bg0");
        assert_eq!(text_x(&plain, "#1"), Some(24.0), "plain tile canvas uses 24px left padding");
        assert_eq!(text_x(&with_notice, "#1"), text_x(&plain, "#1"), "visible notices must not shift tile x");

        let (notice_only, _) = render_view(&notice_only_view, true);
        assert!(!has_canvas_bg(&notice_only, &pal), "notice-only page without tiles or images must not be a canvas");

        let filter_view: PluginView = serde_json::from_value(json!({
            "id": "gallery",
            "title": "Gallery",
            "data": { "tiles": "state.tiles" },
            "spec": {
                "sections": [
                    {
                        "kind": "section",
                        "lead": {
                            "kind": "choice",
                            "value": "\"all\"",
                            "on_change": { "kind": "set_local", "key": "kept" },
                            "options": [{ "value": "all", "label": "All" }]
                        },
                        "children": [
                            {
                                "kind": "input",
                                "value": "\"\"",
                                "placeholder": "Search prompts",
                                "on_submit": { "kind": "set_local", "key": "q" }
                            }
                        ]
                    },
                    {
                        "kind": "section",
                        "children": [
                            {
                                "kind": "list",
                                "source": "$doc.tiles",
                                "key": "$item.id",
                                "layout": "tiles",
                                "template": { "kind": "item", "title": "{$item.title}", "aspect": "1:1" }
                            }
                        ]
                    }
                ]
            }
        })).unwrap();
        let (with_filter, _) = render_view(&filter_view, false);
        assert!(has_canvas_bg(&with_filter, &pal), "canvas with filter input must keep bg0");
        let divider_y = with_filter.commands.iter().find_map(|cmd| match cmd {
            DrawCommand::Line { y1, y2, .. } if (y1 - y2).abs() < 0.01 => Some(*y1),
            _ => None,
        }).expect("lead divider line");
        let input_y = with_filter.commands.iter().find_map(|cmd| match cmd {
            DrawCommand::Text { text, y, .. } if text == "Search prompts" => Some(*y),
            _ => None,
        }).expect("filter placeholder text");
        assert!(input_y - divider_y >= 8.0, "canvas filter input must sit at least 8px below lead divider: input_y={input_y}, divider_y={divider_y}");
    }

    #[test]
    fn notice_wraps_long_text_inlines_short_actions_and_uses_neutral_dismiss_ink() {
        let act = json!({"kind": "set_local", "key": "done"});
        let long_text = "Discuss in chat and Compare work with up to 4 images. Upscale works with up to 16 images. Kept images cannot be deleted. Unkeep them first.";
        let btns = json!([
            {"kind": "button", "label": "Retry", "variant": "ghost", "action": act},
            {"kind": "button", "label": "Dismiss", "variant": "ghost", "action": act}
        ]);
        let view: PluginView = serde_json::from_value(json!({
            "id": "notices", "title": "Notices",
            "spec": { "sections": [{ "kind": "section", "children": [
                { "kind": "notice", "tone": "info", "text": long_text },
                { "kind": "notice", "tone": "error", "text": "Generation failed", "actions": btns },
                { "kind": "notice", "tone": "warning",
                  "text": "2 of 4 finished because the worker ran out of memory while decoding the last batch",
                  "actions": btns }
            ]}] }
        })).unwrap();
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let frame = draw_at_width(&mut app, view.clone(), false, 500.0);
        let pal = Palette2026::light();

        let info_lines: Vec<&str> = frame.all_commands().filter_map(|cmd| match cmd {
            DrawCommand::Text { text, .. }
                if text.contains("Discuss") || text.contains("Upscale") || text.contains("Unkeep") || text.contains("them first.") =>
            {
                Some(text.as_str())
            }
            _ => None,
        }).collect();
        assert!(info_lines.len() >= 2, "long notice should wrap: {info_lines:?}");
        assert!(info_lines.join(" ").contains("Unkeep them first."), "final sentence must remain intact: {info_lines:?}");

        let (err_x, err_y) = frame.all_commands().find_map(|cmd| match cmd {
            DrawCommand::Text { x, y, text, .. } if text == "Generation failed" => Some((*x, *y)),
            _ => None,
        }).expect("error notice text");
        let hit = |id: &str| frame.hit_regions.iter().find(|h| h.payload == id).expect(id).rect;
        let (retry, dismiss) = (hit("s0/1/action/0"), hit("s0/1/action/1"));
        let text_cy = err_y + TypeRole::Ui.metrics().line_height * 0.5;
        assert!((retry.y + retry.h * 0.5 - text_cy).abs() <= 2.0 && (dismiss.y + dismiss.h * 0.5 - text_cy).abs() <= 2.0);
        assert!(retry.x > err_x + 80.0 && dismiss.x >= retry.right() + 4.0);
        let ink = |label: &str, near_y: f32| frame.all_commands().find_map(|cmd| match cmd {
            DrawCommand::Text { text, y, color, .. } if text == label && (*y - near_y).abs() < 20.0 => Some(color.as_str()),
            _ => None,
        });
        assert_eq!(ink("Retry", retry.y), Some(pal.link.to_css().as_str()));
        assert_eq!(ink("Dismiss", dismiss.y), Some(pal.fg2.to_css().as_str()));

        let warn_bottom = frame.all_commands().filter_map(|cmd| match cmd {
            DrawCommand::Text { y, text, .. } if text.contains("2 of 4") || text.contains("last batch") => Some(*y + TypeRole::Ui.metrics().line_height),
            _ => None,
        }).fold(0.0_f32, f32::max);
        let (s_retry, s_dismiss) = (hit("s0/2/action/0"), hit("s0/2/action/1"));
        assert!(s_retry.y >= warn_bottom + 4.0 && s_dismiss.x >= s_retry.right() + 4.0);

        let narrow = draw_at_width(&mut app, view, false, 390.0);
        let narrow_lines: Vec<&str> = narrow.all_commands().filter_map(|cmd| match cmd {
            DrawCommand::Text { text, .. }
                if text.contains("Discuss") || text.contains("Compare") || text.contains("Upscale")
                    || text.contains("Kept") || text.contains("deleted") || text.contains("Unkeep") || text.contains("first.") =>
            {
                Some(text.as_str())
            }
            _ => None,
        }).collect();
        assert!((3..=6).contains(&narrow_lines.len()), "390px notice should wrap cleanly within 6 lines: {narrow_lines:?}");
        assert!(narrow_lines.join(" ").contains("Unkeep them first."), "390px notice must keep final sentence: {narrow_lines:?}");
        assert!(!narrow_lines.iter().any(|l| l.contains('…')), "390px notice must not ellipsize: {narrow_lines:?}");
    }

    fn section_view(children: Value) -> PluginView {
        serde_json::from_value(json!({"id":"layers","title":"Layers","data":{"list":"state.list"},
            "spec":{"sections":[{"kind":"section","children":children}]}})).unwrap()
    }

    /// An app whose page reads `list` as `$doc.list`.
    fn list_app(list: Value) -> VfWebApp {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.state.plugin_view_data.insert("studio".into(), json!({"live_state":{"list":list}}));
        app
    }

    fn payload_rect(scene: &SceneFrame, action: &str, payload: &str) -> Rect {
        scene.hit_regions.iter().find(|hit| hit.action == action && hit.payload == payload)
            .unwrap_or_else(|| panic!("no {action} {payload}")).rect
    }

    fn shows(scene: &SceneFrame, label: &str) -> bool {
        scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text == label))
    }

    #[test]
    fn item_controls_take_a_second_row_on_touch_or_beside_a_narrow_title() {
        let act = json!({"kind":"set_local","key":"done"});
        let layer = json!({"kind":"item","title":"Paper grain texture","origin":"from Matte preset","action":act,
            "modified":"true","on_reset":act,"menu_actions":[{"label":"Duplicate","action":act}],"actions":[
                {"kind":"toggle","value":"true","on_change":act},
                {"kind":"number","value":"0.7","min":0.0,"max":1.5,"step":0.05,"on_change":act,
                    "marks":"$doc.list"},
                {"kind":"button","label":"Remove","icon":"x","action":act}]});
        let view = section_view(json!([layer, {"kind":"item","title":"Next","action":act}]));
        for (scene_w, body_w, stacked, touch) in [(390.0, 390.0, true, true), (590.0, 590.0, true, true), (640.0, 320.0, true, false), (720.0, 720.0, false, false)] {
            let mut app = list_app(json!([{"value":1.0,"label":"Suggested"}]));
            let scene = draw_page_in(&mut app, &view, false, scene_w, Rect::new(0.0, 44.0, body_w, 800.0), false, &CachedTextMeasurer::new());
            let row = payload_rect(&scene, "view:button", "s0/0");
            let toggle = payload_rect(&scene, "view:button", "s0/0/control/0");
            let slider = scene.hit_regions.iter().find(|hit| hit.id == "view:slide:s0/0/control/1").unwrap().rect;
            let readout = payload_rect(&scene, "view:edit", "s0/0/control/1");
            let remove = payload_rect(&scene, "view:button", "s0/0/control/2");
            let menu = payload_rect(&scene, "view:menu", "s0/0/more");
            let reset = payload_rect(&scene, "view:button", "s0/0/reset");
            assert!(shows(&scene, "Paper grain texture") && shows(&scene, "0.70"), "{body_w}");
            let height = payload_rect(&scene, "view:button", "s0/1").y - row.y;
            assert_eq!(height, if touch { 88.0 } else if stacked { 64.0 } else { 32.0 });
            assert_eq!(toggle.y >= row.bottom() - 6.0, stacked, "{toggle:?} {row:?}");
            assert_eq!(slider.y >= remove.bottom() - 6.0, stacked);
            assert!(remove.right() <= menu.x && slider.right() <= readout.x && toggle.right() <= slider.x);
            assert!(readout.w >= 40.0 && readout.w < 56.0);
            if stacked { assert!(slider.w + readout.w > (body_w - 32.0) * 0.7 && readout.right() <= body_w - 16.0); }
            else { assert!(row.right() <= toggle.x, "the row target ends before its controls"); }
            assert_eq!(scene.hit_regions.iter().any(|hit| hit.id.starts_with("view:mark:")), !touch);
            let ink = scene.all_commands().find_map(|cmd| match cmd {
                DrawCommand::Text { text, color, .. } if text == "0.70" => Some(color.clone()), _ => None });
            assert_eq!(ink, Some(Palette2026::light().fg2.to_css()));
            if touch {
                let targets = [row, toggle, slider, readout, remove, menu, reset];
                for (i, a) in targets.iter().enumerate() {
                    assert!(a.w >= 44.0 && a.h >= 44.0, "{i} {a:?}");
                    assert!(targets[i + 1..].iter().all(|b| { let both = a.intersect(*b); both.w <= 0.0 || both.h <= 0.0 }), "{i} {targets:?}");
                }
            }
        }
    }

    #[test]
    fn a_reset_target_stays_inside_its_row_and_clear_of_the_link_icon() {
        let act = json!({"kind":"set_local","key":"done"});
        let row = |title: &str, value: &str| json!({"kind":"item","title":title,"subtitle":"Two sheets","value":value,"modified":"true","on_reset":act,
            "action":{"kind":"open","target":{"kind":"url","href":"https://example.com"}}});
        for (width, value) in [(390.0, "4"), (390.0, ""), (720.0, "4")] {
            for title in ["A", "Paper", "Paper grain texture for the matte cover sheets of the autumn catalog, second edition with notes"] {
                let view = section_view(json!([{"kind":"item","title":"Above","action":act}, row(title, value), {"kind":"item","title":"Below","action":act}]));
                let scene = draw_at_width(&mut list_app(json!([])), view, false, width);
                let reset = payload_rect(&scene, "view:button", "s0/1/reset");
                let (above, below) = (payload_rect(&scene, "view:button", "s0/0"), payload_rect(&scene, "view:button", "s0/2"));
                assert!(reset.y >= above.bottom() && reset.bottom() <= below.y, "{above:?} {reset:?} {below:?}");
                let marker = Palette2026::light().marker.to_css();
                let dot = scene.all_commands().find_map(|cmd| match cmd {
                    DrawCommand::Dot { cx, cy, radius: r, color, .. } if *color == marker => Some(Rect::new(cx - r, cy - r, r * 2.0, r * 2.0)), _ => None }).unwrap();
                let icon = scene.all_commands().find_map(|cmd| match cmd {
                    DrawCommand::Icon { id: IconId::External, rect, .. } => Some(*rect), _ => None }).unwrap();
                assert!(reset.x > icon.right(), "{reset:?} {icon:?}");
                assert_eq!(dot.y + dot.h * 0.5, icon.y + icon.h * 0.5, "the dot stays on the title line");
                for (face, payload) in [(icon, "s0/1"), (reset, "s0/1/reset")] {
                    let (x, y) = (face.x + face.w * 0.5, face.y + face.h * 0.5);
                    let hit = scene.hit_regions.iter().rev().find(|hit| hit.rect.contains(x, y)).unwrap();
                    assert_eq!(hit.payload, payload, "{width} {title}");
                }
            }
        }
    }

    #[test]
    fn a_modified_tile_shows_its_reset_dot() {
        let view = section_view(json!([{"kind":"list","layout":"tiles","source":"$doc.list","template":{"kind":"item","title":"{$item.title}",
            "image":"{$item.hash}","modified":"$item.changed","on_reset":{"kind":"set_local","key":"done"}}}]));
        let scene = draw_at_width(&mut list_app(json!([{"title":"Cover","hash":"ab","changed":true}, {"title":"Cover","hash":"cd","changed":false}])), view, false, 720.0);
        assert!(scene.hit_regions.iter().filter(|hit| hit.payload.ends_with("/reset")).map(|hit| hit.payload.as_str()).eq(["s0/0/0/reset"]));
    }

    #[test]
    fn an_origin_without_room_for_a_word_moves_to_the_title_tooltip() {
        let measure = CachedTextMeasurer::new();
        let whole = measure.measure_width("from Matte preset", TypeRole::Meta.metrics().size, false, FontWeight::Regular);
        for (origin, width, fits) in [("from Matte preset", whole, true), ("from Matte preset", 40.0, true),
            ("from Matte preset", 35.0, false), ("workspace default", 40.0, false), ("v2", 20.0, true), ("", 100.0, false)] {
            assert_eq!(ui::row::origin_fits(&measure, origin, width), fits, "{origin} in {width}");
        }
        let act = json!({"kind":"set_local","key":"done"});
        let title = "Paper grain texture for the matte cover sheets";
        let view = section_view(json!([{"kind":"item","title":title,"origin":"from Matte preset","action":act},
            {"kind":"field","label":"Finish","origin":"workspace default","control":{"kind":"input","value":"1","on_submit":act}}]));
        let scene = draw_at_width(&mut VfWebApp::new(ThemeMode::Light, false), view, false, 340.0);
        let tips: Vec<_> = scene.tooltips.values().map(|tip| tip.label.as_str()).collect();
        assert!(tips.contains(&"Paper grain texture for the matte cover sheets  from Matte preset"), "{tips:?}");
        assert!(tips.contains(&"Finish  workspace default"), "{tips:?}");
        assert!(!scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. }
            if text.starts_with("from") || text.starts_with("work"))));
    }

    #[test]
    fn step_text_keeps_the_step_decimals_and_the_digits_between_steps() {
        for (n, step, text) in [(0.7, 0.05, "0.70"), (0.35, 0.05, "0.35"), (0.1 + 0.2, 0.1, "0.3"), (4.0, 1.0, "4"),
            (40.25, 1.0, "40.25"), (-0.0, 0.5, "0.0")] {
            assert_eq!(step_text(n, step), text);
        }
    }

    #[test]
    fn a_menu_button_is_one_target_and_section_overflow_hides_plain_buttons_first() {
        let act = json!({"kind":"set_local","key":"done"});
        let entries = |when: &str| json!([{"label":"Mute all","action":act,"when":when}]);
        let view = |actions: Value| -> PluginView { serde_json::from_value(json!({"id":"layers","title":"Layers","spec":{"sections":[
            {"kind":"section","title":"Layers","actions":actions}]}})).unwrap() };
        for (button, hits) in [
            (json!({"kind":"button","label":"More","icon":"more","menu_actions":entries("true")}), vec!["view:menu"]),
            (json!({"kind":"button","label":"More","icon":"more","action":act,"menu_actions":entries("true")}), vec!["view:menu"]),
            (json!({"kind":"button","label":"More","menu_actions":entries("true")}), vec!["view:menu"]),
            (json!({"kind":"button","label":"More","menu_actions":entries("false")}), vec![]),
            (json!({"kind":"button","label":"More","icon":"more","action":act,"menu_actions":entries("false")}), vec!["view:button"]),
        ] {
            let mut app = VfWebApp::new(ThemeMode::Light, false);
            let scene = draw(&mut app, view(json!([button])), false);
            let shown: Vec<_> = scene.hit_regions.iter().filter(|hit| hit.payload.starts_with("s0/a0")).collect();
            assert_eq!(shown.iter().map(|hit| hit.action.as_str()).collect::<Vec<_>>(), hits);
            if hits != ["view:menu"] { continue; }
            assert!(shown[0].rect.w >= 44.0 && shown[0].rect.h >= 44.0);
            assert!(!scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Icon { id: IconId::ChevDown, .. })));
            app.handle_hit_action("view:menu", &shown[0].payload, &mut Vec::new());
            let open = draw(&mut app, view(json!([button])), false);
            assert!(shows(&open, "Mute all") && open.hit_regions.iter().any(|hit| hit.payload == "s0/a0/menu/0"));
        }
        let narrow = draw_at_width(&mut VfWebApp::new(ThemeMode::Light, false), view(json!([
            {"kind":"button","label":"Reset","action":act}, {"kind":"button","label":"Restore","action":act},
            {"kind":"button","label":"Save","action":act,"menu_actions":entries("true")}])), false, 250.0);
        assert!(shows(&narrow, "Save") && !shows(&narrow, "Reset") && !shows(&narrow, "Restore"));
    }

    #[test]
    fn a_menu_in_the_fixed_inspector_header_shows_every_entry() {
        let act = json!({"kind":"set_local","key":"done"});
        let entries = json!(["Edit","Copy","Remove"].map(|label| json!({"label":label,"action":act})));
        let view: PluginView = serde_json::from_value(json!({"id":"layers","title":"Layers","spec":{
            "layout":{"kind":"stage_right_inspector"},"sections":[{"kind":"section","title":"Stage"}],
            "sidebar":[{"kind":"section","actions":[{"kind":"button","label":"Save","action":act,"menu_actions":entries},
                {"kind":"button","label":"More","icon":"more","menu_actions":entries}]}, {"kind":"section","title":"Fields"}]}})).unwrap();
        for width in [390.0, 1200.0] {
            let mut app = VfWebApp::new(ThemeMode::Light, false);
            let ids: Vec<_> = draw_at_width(&mut app, view.clone(), false, width).hit_regions.iter()
                .filter(|hit| hit.action == "view:menu").map(|hit| hit.payload.clone()).collect();
            assert_eq!(ids.len(), 2, "{ids:?}");
            for id in ids {
                app.handle_hit_action("view:menu", &id, &mut Vec::new());
                let open = draw_at_width(&mut app, view.clone(), false, width);
                let rows: Vec<_> = (0..3).map(|i| payload_rect(&open, "view:button", &format!("{id}/{i}"))).collect();
                assert!(rows.windows(2).all(|pair| pair[1].y >= pair[0].bottom()), "{rows:?}");
                assert!(rows.iter().all(|row| row.h >= if width < 600.0 { 44.0 } else { 28.0 }), "{rows:?}");
                assert!(["Edit", "Copy", "Remove"].iter().all(|label| shows(&open, label)));
                app.handle_hit_action("view:menu", &id, &mut Vec::new());
            }
        }
    }

    #[test]
    fn two_footer_buttons_keep_their_labels_when_each_needs_its_own_row() {
        let button = |label| json!({"kind":"button","label":label,"action":{"kind":"set_local","key":"picked"}});
        let labels = ["Apply my saved settings", "Apply these current settings"];
        let view = serde_json::from_value(json!({"id":"example","title":"Example","spec":{"footer":{
            "summary":"Settings","primary":button(labels[0]),"secondary":[button(labels[1])]},
            "sections":[{"kind":"section","title":"Example"}]}})).unwrap();
        let scene = draw_at_width(&mut VfWebApp::new(ThemeMode::Light, false), view, false, 300.0);
        let first = payload_rect(&scene, "view:button", "footer/primary");
        let second = payload_rect(&scene, "view:button", "footer/secondary/0");
        assert!(first.bottom() <= second.y && first.h >= 44.0 && second.h >= 44.0);
        assert!(labels.iter().all(|label| shows(&scene, label)));
    }

    #[test]
    fn tag_group_shows_its_group_label_and_aligns_wrapped_tags() {
        let act = json!({"kind":"set_local","key":"done"});
        let view = section_view(json!([{"kind":"tag_group","mode":"toggle","value":"null","options_source":"$doc.list",
            "on_change":act,"group_action":{"label":"Words","action":act}}]));
        for (widest, aligned) in [("embossed", true), ("a very long finish name that needs the whole row", false)] {
            let names = ["matte","deckle edge","warm white","archival","cotton rag",widest];
            let mut app = list_app(json!(names.map(|name| json!({"value":name,"label":name}))));
            let scene = draw(&mut app, view.clone(), false);
            let words = payload_rect(&scene, "view:button", "s0/0/group");
            let need = ui::button::ButtonSpec::new(ButtonKind::Ghost.style(), "Words").width(&CachedTextMeasurer::new());
            assert!(shows(&scene, "Words") && words.w >= need);
            let tags: Vec<_> = (0..6).map(|i| payload_rect(&scene, "view:button", &format!("s0/0/tag/{i}"))).collect();
            let wrapped: Vec<_> = tags.windows(2).filter(|pair| pair[1].y > pair[0].y).map(|pair| pair[1].x).collect();
            assert!(!wrapped.is_empty() && tags[0].x > words.right());
            assert!(wrapped.iter().all(|x| *x == if aligned { tags[0].x } else { words.x }), "{wrapped:?}");
        }
    }

    #[test]
    fn a_notice_close_icon_stays_beside_the_first_line_and_field_notices_use_the_row() {
        let act = json!({"kind":"set_local","key":"done"});
        let text = "Two layers use inks that this paper cannot hold at full strength, so the proof looks darker than the screen.";
        let close = json!({"kind":"button","label":"Dismiss","icon":"x","action":act});
        for width in [390.0, 640.0] {
            let h = if width < 600.0 { 44.0 } else { 28.0 };
            let view = section_view(json!([{"kind":"notice","tone":"warning","text":text,"actions":[close]},
                {"kind":"notice","tone":"warning","text":text,"actions":[close, {"kind":"button","label":"Review","action":act}]},
                {"kind":"field","label":"Ink","menu_actions":[{"label":"Copy","action":act}],"notice":{"tone":"error","text":"Out of range"},
                    "control":{"kind":"input","value":"1","on_submit":act}}]));
            let scene = draw_at_width(&mut VfWebApp::new(ThemeMode::Light, false), view, false, width);
            let pal = Palette2026::light();
            let cards = |ink: vf_gpui::theme::Color| scene.all_commands().filter_map(|cmd| match cmd {
                DrawCommand::FillRect { rect, color, radius } if *color == ink.to_css() && *radius == crate::tokens::R_CARD => Some(*rect),
                _ => None }).collect::<Vec<_>>();
            let first_line = |card: Rect| scene.all_commands().find_map(|cmd| match cmd {
                DrawCommand::Text { text, y, .. } if text.starts_with("Two layers") && *y > card.y && *y < card.bottom() => Some(*y), _ => None }).unwrap();
            let warnings = cards(pal.amber_bg);
            for (i, card) in warnings.iter().enumerate() {
                let hit = payload_rect(&scene, "view:button", &format!("s0/{i}/action/0"));
                assert_eq!((hit.w, hit.h, hit.right()), (h, h, card.right() - 4.0));
                let line = TypeRole::Ui.metrics().line_height;
                assert!((hit.y + h * 0.5 - first_line(*card) - line * 0.5).abs() < 0.6 && hit.y >= card.y - 0.6);
                if i == 0 {
                    let lines = scene.all_commands().filter(|cmd| matches!(cmd, DrawCommand::Text { y, .. } if *y > card.y && *y < card.bottom())).count();
                    let pad = ((h - line) * 0.5).max(10.0);
                    assert_eq!(card.h, 2.0 * pad + lines as f32 * line, "the close icon adds no row");
                }
            }
            assert!(payload_rect(&scene, "view:button", "s0/1/action/1").y > payload_rect(&scene, "view:button", "s0/1/action/0").y);
            assert_eq!(cards(pal.red_bg)[0].w, warnings[0].w, "a field notice spans the row beside its menu");
        }
    }

    #[test]
    fn a_picker_button_keeps_its_text_width_on_the_label_edge() {
        let picker = |trigger: &str| section_view(json!([{"kind":"picker","trigger":trigger,"selected_label":"+ Add layer",
            "query":{"tool":"lookup"},"on_select":{"kind":"set_local","key":"pick"}}]));
        let label = |scene: &SceneFrame| scene.all_commands().find_map(|cmd| match cmd {
            DrawCommand::Text { text, x, .. } if text == "+ Add layer" => Some(*x), _ => None }).unwrap();
        // The button centers its text.
        let half = CachedTextMeasurer::new().measure_width("+ Add layer", TypeRole::Ui.metrics().size, false, FontWeight::Regular) * 0.5;
        for width in [390.0, 640.0] {
            let mut app = VfWebApp::new(ThemeMode::Light, false);
            let scene = draw_at_width(&mut app, picker("button"), false, width);
            let hits: Vec<_> = scene.hit_regions.iter().filter(|hit| hit.action == "view:picker").collect();
            assert!(matches!(hits.as_slice(), [hit] if hit.payload == "s0/0" && hit.rect.w < 140.0), "{hits:?}");
            assert!((label(&scene) - half - 16.0).abs() <= 1.0, "{}", label(&scene));
            assert!(!scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Icon { id: IconId::ChevDown, .. })));
            // A label narrower than a touch target widens it past the left edge of a flush column.
            let narrow = section_view(json!([{"kind":"picker","trigger":"button","selected_label":"+","query":{"tool":"lookup"},
                "on_select":{"kind":"set_local","key":"pick"}}]));
            let flush = draw_page_in(&mut app, &narrow, false, width, Rect::new(0.0, 0.0, 200.0, 400.0), false, &CachedTextMeasurer::new());
            let hit = payload_rect(&flush, "view:picker", "s0/0");
            assert!(hit.x >= 0.0 && (width > 600.0 || hit.w >= 44.0), "{hit:?}");
            let dropdown = draw_at_width(&mut app, picker("dropdown"), false, width);
            assert_eq!(payload_rect(&dropdown, "view:picker", "s0/0").w, width - 32.0);
            let field = section_view(json!([{"kind":"field","label":"Layers","control":{"kind":"picker","trigger":"button",
                "selected_label":"+ Add layer","query":{"tool":"lookup"},"on_select":{"kind":"set_local","key":"pick"}}}]));
            let scene = draw_at_width(&mut app, field, false, width);
            assert!(scene.hit_regions.iter().any(|hit| hit.action == "view:picker" && hit.rect.w < 140.0));
        }
    }

    #[test]
    fn open_sections_show_summary_segments_and_touch_fields_keep_a_gap() {
        let act = json!({"kind":"set_local","key":"done"});
        let field = |label: &str| json!({"kind":"field","label":label,"control":{"kind":"input","value":"1","on_submit":act}});
        for (width, gap) in [(390.0, 8.0), (640.0, 0.0)] {
            for open in [true, false] {
                let view = serde_json::from_value(json!({"id":"layers","title":"Layers","data":{"list":"state.list"},"spec":{"sections":[{"kind":"section","title":"Paper",
                    "collapsible":true,"open":open,"summary_segments":"$doc.list","children":[field("Name"), field("Copies"),
                        {"kind":"list","source":"$doc.list","template":field("Row")}]}]}})).unwrap();
                let scene = draw_at_width(&mut list_app(json!([{"text":"Matte"}, {"text":"White"}])), view, false, width);
                assert!(shows(&scene, "Matte"), "open={open}");
                if !open { continue; }
                let edit = |id: &str| payload_rect(&scene, "view:edit", id);
                let row = if gap > 0.0 { 44.0 } else { 32.0 };
                assert_eq!(edit("s0/1").y - edit("s0/0").y, row + gap);
                assert_eq!(edit("s0/2/1").y - edit("s0/2/0").y, row + gap);
            }
        }
    }

    #[test]
    fn a_blank_footer_detail_does_not_hide_the_ones_after_it() {
        let go = json!({"kind":"scroll_to","target":"name"});
        let view = serde_json::from_value(json!({"id":"export","title":"Export","spec":{"sections":[{"kind":"section"}],
            "footer":{"summary":"Ready","primary":{"kind":"button","label":"Export","action":go},
                "detail_items":[{"text":"{$doc.missing}","action":go},{"text":" ","action":go},{"text":"2x","action":go}]}}})).unwrap();
        let scene = draw(&mut VfWebApp::new(ThemeMode::Light, false), view, false);
        assert!(shows(&scene, "2x"));
        let details: Vec<_> = scene.hit_regions.iter().filter(|hit| hit.payload.starts_with("footer/detail/")).map(|hit| hit.payload.as_str()).collect();
        assert_eq!(details, ["footer/detail/2"]);
    }

    #[test]
    fn a_global_menu_run_stops_with_a_menu_row() {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        let view = serde_json::from_value(json!({"id":"image","title":"Image","spec":{"sections":[{"kind":"section"}],
            "footer":{"summary":"","primary":{"kind":"button","label":"More","menu_actions":[
                {"label":"Replay","action":{"kind":"run","tool":"replay","summary":"Replay","args":{}}}]}}}})).unwrap();
        app.page_interaction.menu = Some("footer/primary/menu".into());
        let (mut scene, mut frame) = (SceneBuilder::new(640.0, 400.0, 2.0), PageFrame::default());
        Page {
            global: true, invokes_available: true, compose_new_session: false, state: &app.state, interaction: &app.page_interaction,
            plugin: "studio", view: &view, param: None, offline: false, offline_since_ms: None, obscured: false, coarse: false,
            now_ms: 0, local_ms: 0, service: None, stage: false, anchor: None, busy_action: None,
            run_action: Some(("footer/primary/menu/0", PageRunPhase::Running)), stop_target: Some("op-replay"),
        }.render(&mut scene, &Palette2026::light(), &CachedTextMeasurer::new(), Rect::new(0.0, 0.0, 640.0, 400.0), 0.0,
            &mut ui::surface::Plates::default(), &mut frame);
        let scene = scene.finish();
        let row = payload_rect(&scene, "view:stop", r#"["studio/image/","op-replay"]"#);
        assert!(scene.overlay.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, x, .. }
            if text == "Stop" && (*x - row.x - 8.0).abs() <= 0.5)));
    }

    #[test]
    fn a_global_run_leaves_other_run_buttons_enabled() {
        let run = |label: &str| json!({"kind":"button","label":label,"action":{"kind":"run","tool":"studio.export","summary":"Export","args":{}}});
        let mut queue = run("Queue");
        queue["primary"] = json!(true);
        for (global, footer, running, enabled) in [
            (true, true, PRIMARY_ACTION, vec!["s0/a0", "s0/a1"]),
            (true, false, PRIMARY_ACTION, vec!["s0/a1"]),
            (false, true, PRIMARY_ACTION, vec![]),
        ] {
            let mut spec = json!({"sections":[{"kind":"section","actions":[if global { queue.clone() } else { run("Queue") }, run("Print")]}]});
            if footer { spec["footer"] = json!({"summary":"Ready","primary":run("Export")}); }
            let view = serde_json::from_value(json!({"id":"export","title":"Export","spec":spec})).unwrap();
            let app = VfWebApp::new(ThemeMode::Light, false);
            let (mut scene, mut frame) = (SceneBuilder::new(640.0, 400.0, 2.0), PageFrame::default());
            Page {
                global, invokes_available: true, compose_new_session: false, state: &app.state, interaction: &app.page_interaction,
                plugin: "studio", view: &view, param: None, offline: false, offline_since_ms: None, obscured: false, coarse: false,
                now_ms: 0, local_ms: 0, service: None, stage: false, anchor: None, busy_action: None,
                run_action: Some((running, PageRunPhase::Running)), stop_target: None,
            }.render(&mut scene, &Palette2026::light(), &CachedTextMeasurer::new(), Rect::new(0.0, 0.0, 640.0, 400.0), 0.0,
                &mut ui::surface::Plates::default(), &mut frame);
            assert_eq!(frame.actions.iter().map(|action| action.id.as_str()).collect::<BTreeSet<_>>(), enabled.into_iter().collect(), "{global} {running}");
            let scene = scene.finish();
            assert_eq!(scene.hit_regions.iter().filter(|hit| hit.action == "view:stop").count(), 1, "{global} {running}");
        }
    }
}
