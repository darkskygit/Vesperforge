//! `stage.main` layout templates (design system section 14): template catalog and eligibility,
//! the pane solver with narrow folding, the gallery, the preview strip and the layout chip.

use std::collections::BTreeMap;

use vf_gpui::layout::{Rect, layout_split_panes};
use vf_gpui::scene::{FontWeight, HOST_SAFE_BOTTOM, SceneBuilder};
use vf_gpui::text::{TextMeasurer, TypeStep, type_metrics};
use vf_gpui::theme::{ThemeMode, ThemeTokenStore};
use vf_harness_proto::layout::{
    BuiltinStageLayout, StageLayoutIneligibleReason, StageLayoutRef, StageLayoutTemplate,
};
use vf_harness_proto::view::{
    HostWidget, SplitDirection, ViewNode, ViewSlot, ViewSpec, validate_stage_layout,
};

use crate::state::ClientState;
use crate::ui::{ButtonKind, block_hits, button, button_width, focus_ring, hit, label, mono_label};

pub const STAGE_TRANSITION_MS: u64 = 200;
pub const COMPOSER_PANE_MIN: f32 = 480.0;
pub const PANE_MIN: f32 = 280.0;
pub const TREE_PANE_W: f32 = 280.0;
pub const INSPECTOR_PANE_W: f32 = 400.0;
pub const DRAG_PANE_MIN: f32 = 160.0;
pub const NARROW_VIEWPORT: f32 = 640.0;
pub const CHAT_TAB: &str = "chat";
const CARD_W: f32 = 208.0;
const THUMB_H: f32 = 120.0;

/// Gallery order: the first row of the design shows Default, Split compare and Workbench.
pub const BUILTIN_ORDER: [BuiltinStageLayout; 4] = [
    BuiltinStageLayout::Default,
    BuiltinStageLayout::SplitCompare,
    BuiltinStageLayout::Workbench,
    BuiltinStageLayout::Focused,
];

/// Host widget instances that a stage layout moves. There is one of each per window.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HostSlot {
    Transcript,
    Composer,
    TreeNav,
    Compare,
    Inspector,
}

pub fn host_slot(widget: HostWidget) -> Option<HostSlot> {
    match widget {
        HostWidget::Transcript => Some(HostSlot::Transcript),
        HostWidget::Composer => Some(HostSlot::Composer),
        HostWidget::TreeNav => Some(HostSlot::TreeNav),
        HostWidget::CompareTranscript => Some(HostSlot::Compare),
        HostWidget::ToolCardDefault => Some(HostSlot::Inspector),
        HostWidget::ToolCardRawOutput => None,
    }
}

pub fn builtin_title(id: BuiltinStageLayout) -> &'static str {
    match id {
        BuiltinStageLayout::Default => "Default",
        BuiltinStageLayout::Focused => "Focused transcript",
        BuiltinStageLayout::SplitCompare => "Split compare",
        BuiltinStageLayout::Workbench => "Workbench",
    }
}

fn host_node(widget: HostWidget) -> ViewNode {
    ViewNode::Host { widget, when: None }
}

fn chat_column() -> ViewNode {
    ViewNode::Col {
        children: vec![
            host_node(HostWidget::Transcript),
            host_node(HostWidget::Composer),
        ],
        gap: Some(0),
        align: None,
        when: None,
    }
}

/// The `ViewSpec` of a built in template (section 14.1).
pub fn builtin_spec(id: BuiltinStageLayout) -> ViewSpec {
    let root = match id {
        BuiltinStageLayout::Default | BuiltinStageLayout::Focused => chat_column(),
        BuiltinStageLayout::SplitCompare => ViewNode::Split {
            direction: SplitDirection::Horizontal,
            ratio: Some(0.5),
            first: Box::new(chat_column()),
            second: Box::new(host_node(HostWidget::CompareTranscript)),
            when: None,
        },
        BuiltinStageLayout::Workbench => ViewNode::Row {
            children: vec![
                host_node(HostWidget::TreeNav),
                chat_column(),
                host_node(HostWidget::ToolCardDefault),
            ],
            gap: Some(0),
            align: None,
            when: None,
        },
    };
    ViewSpec {
        version: 1,
        slot: ViewSlot::StageMain,
        local: BTreeMap::new(),
        root,
    }
}

/// Plugin that contributed a template.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemplateOwner {
    pub plugin_id: String,
    pub content_hash: String,
    pub view_id: String,
}

/// A template with its eligibility, as the gallery, `SetStageLayout` and the renderer see it.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedTemplate {
    pub layout: StageLayoutRef,
    pub title: String,
    pub spec: ViewSpec,
    pub owner: Option<TemplateOwner>,
    pub eligible: bool,
    pub reason: Option<StageLayoutIneligibleReason>,
    /// The plugin waits for workspace trust. The kernel refuses such a layout, and the wire
    /// reason is `plugin_isolated`, but the card names the real cause.
    pub needs_trust: bool,
}

impl ResolvedTemplate {
    pub fn builtin(id: BuiltinStageLayout) -> Self {
        Self {
            layout: StageLayoutRef::Builtin { template_id: id },
            title: builtin_title(id).to_owned(),
            spec: builtin_spec(id),
            owner: None,
            eligible: true,
            reason: None,
            needs_trust: false,
        }
    }

    pub fn builtin_id(&self) -> Option<BuiltinStageLayout> {
        match &self.layout {
            StageLayoutRef::Builtin { template_id } => Some(*template_id),
            StageLayoutRef::Plugin { .. } => None,
        }
    }

    /// Wire form of section 14.9.
    pub fn to_wire(&self) -> StageLayoutTemplate {
        StageLayoutTemplate {
            layout: self.layout.clone(),
            title: self.title.clone(),
            eligible: self.eligible,
            ineligible_reason: self.reason,
        }
    }
}

/// Every template the gallery lists, built in first. Safe mode hides plugin templates.
pub fn gallery_templates(state: &ClientState) -> Vec<ResolvedTemplate> {
    let mut out: Vec<ResolvedTemplate> = BUILTIN_ORDER
        .iter()
        .map(|id| ResolvedTemplate::builtin(*id))
        .collect();
    if state.safe_mode {
        return out;
    }
    let mut plugins: Vec<ResolvedTemplate> = state
        .plugin_views
        .get("stage.main")
        .map(|entries| {
            entries
                .iter()
                .map(|reg| {
                    let check = validate_stage_layout(&reg.spec);
                    let blocked = state.boundary.is_blocked(&reg.plugin_id, &reg.content_hash);
                    let needs_trust = state
                        .boundary
                        .record(&reg.plugin_id, &reg.content_hash)
                        .is_some_and(|r| r.needs_trust);
                    let reason = match check {
                        Err(reason) => Some(reason),
                        Ok(()) if blocked || needs_trust => {
                            Some(StageLayoutIneligibleReason::PluginIsolated)
                        }
                        Ok(()) => None,
                    };
                    ResolvedTemplate {
                        layout: StageLayoutRef::Plugin {
                            template_id: reg.view_id.clone(),
                            plugin_id: reg.plugin_id.clone(),
                            content_hash: reg.content_hash.clone(),
                        },
                        title: reg.title.clone(),
                        spec: reg.spec.clone(),
                        owner: Some(TemplateOwner {
                            plugin_id: reg.plugin_id.clone(),
                            content_hash: reg.content_hash.clone(),
                            view_id: reg.view_id.clone(),
                        }),
                        eligible: reason.is_none(),
                        reason,
                        needs_trust,
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    plugins.sort_by(|a, b| {
        let ka = a
            .owner
            .as_ref()
            .map(|o| (o.plugin_id.clone(), o.view_id.clone()));
        let kb = b
            .owner
            .as_ref()
            .map(|o| (o.plugin_id.clone(), o.view_id.clone()));
        ka.cmp(&kb)
    });
    out.extend(plugins);
    out
}

/// Finds the template a reference names. A plugin reference binds to its exact content hash.
pub fn find_template(state: &ClientState, layout: &StageLayoutRef) -> Option<ResolvedTemplate> {
    match layout {
        StageLayoutRef::Builtin { template_id } => Some(ResolvedTemplate::builtin(*template_id)),
        StageLayoutRef::Plugin { .. } => gallery_templates(state)
            .into_iter()
            .find(|t| &t.layout == layout),
    }
}

/// Interface text of an ineligible reason (section 14.3).
pub fn reason_text(reason: StageLayoutIneligibleReason) -> &'static str {
    match reason {
        StageLayoutIneligibleReason::MissingTranscript => "Needs a transcript",
        StageLayoutIneligibleReason::MissingComposer => "Needs a composer",
        StageLayoutIneligibleReason::HostHidden => "Can hide the chat",
        StageLayoutIneligibleReason::PluginIsolated => "Plugin is isolated",
        StageLayoutIneligibleReason::DuplicateHost | StageLayoutIneligibleReason::InvalidView => {
            "Layout is invalid"
        }
    }
}

/// Wire code of an ineligible reason.
pub fn reason_code(reason: StageLayoutIneligibleReason) -> &'static str {
    match reason {
        StageLayoutIneligibleReason::MissingTranscript => "missing_transcript",
        StageLayoutIneligibleReason::MissingComposer => "missing_composer",
        StageLayoutIneligibleReason::HostHidden => "host_hidden",
        StageLayoutIneligibleReason::DuplicateHost => "duplicate_host",
        StageLayoutIneligibleReason::PluginIsolated => "plugin_isolated",
        StageLayoutIneligibleReason::InvalidView => "invalid_view",
    }
}

/// Why a saved plugin template is not on the stage right now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageFallback {
    pub plugin_id: String,
    pub content_hash: String,
    pub title: String,
    pub code: String,
    pub pointer: Option<String>,
}

/// Resolves what the stage shows for `desired`. A plugin template that is unknown, ineligible or
/// isolated falls back to `default` for this window and reports why. Safe mode shows the built in
/// default without a fallback because the host hides plugin templates there on purpose.
pub fn resolve_effective(
    state: &ClientState,
    desired: &StageLayoutRef,
) -> (ResolvedTemplate, Option<StageFallback>) {
    let default = ResolvedTemplate::builtin(BuiltinStageLayout::Default);
    match find_template(state, desired) {
        Some(t) if t.eligible => (t, None),
        Some(t) => {
            let fallback = t.owner.as_ref().map(|o| StageFallback {
                plugin_id: o.plugin_id.clone(),
                content_hash: o.content_hash.clone(),
                title: t.title.clone(),
                code: t.reason.map_or("invalid_view", reason_code).to_owned(),
                pointer: None,
            });
            (default, fallback)
        }
        None => {
            let fallback = match desired {
                StageLayoutRef::Plugin {
                    template_id,
                    plugin_id,
                    content_hash,
                } if !state.safe_mode => Some(StageFallback {
                    plugin_id: plugin_id.clone(),
                    content_hash: content_hash.clone(),
                    title: template_id.clone(),
                    code: "layout_unknown".to_owned(),
                    pointer: None,
                }),
                _ => None,
            };
            (default, fallback)
        }
    }
}

/// One top level region of a template in document order (section 14.7).
#[derive(Clone, Debug, PartialEq)]
pub struct StagePane {
    pub name: String,
    pub title: String,
    pub node: ViewNode,
    /// JSON pointer of the pane node in the template, a stable key for its plugin state.
    pub path: String,
    pub holds_composer: bool,
    pub fixed_w: Option<f32>,
}

impl StagePane {
    pub fn min_w(&self) -> f32 {
        if self.holds_composer {
            COMPOSER_PANE_MIN
        } else {
            PANE_MIN
        }
    }
}

/// Whether `node` reaches a host widget through `row`, `col` and `split` containers only.
pub fn reaches_host(node: &ViewNode) -> bool {
    match node {
        ViewNode::Host { widget, .. } => host_slot(*widget).is_some(),
        ViewNode::Row { children, .. } | ViewNode::Col { children, .. } => {
            children.iter().any(reaches_host)
        }
        ViewNode::Split { first, second, .. } => reaches_host(first) || reaches_host(second),
        _ => false,
    }
}

fn reaches_widget(node: &ViewNode, target: HostWidget) -> bool {
    match node {
        ViewNode::Host { widget, .. } => *widget == target,
        ViewNode::Row { children, .. } | ViewNode::Col { children, .. } => {
            children.iter().any(|c| reaches_widget(c, target))
        }
        ViewNode::Split { first, second, .. } => {
            reaches_widget(first, target) || reaches_widget(second, target)
        }
        _ => false,
    }
}

/// Splits a template into panes. Returns the split ratio when the root is a horizontal split.
pub fn stage_panes(template: &ResolvedTemplate) -> (Vec<StagePane>, Option<f32>) {
    let root = &template.spec.root;
    let (nodes, ratio): (Vec<(ViewNode, String)>, Option<f32>) = match root {
        ViewNode::Row { children, .. } if reaches_host(root) => (
            children
                .iter()
                .enumerate()
                .map(|(i, c)| (c.clone(), format!("/root/children/{i}")))
                .collect(),
            None,
        ),
        ViewNode::Split {
            direction: SplitDirection::Horizontal,
            ratio,
            first,
            second,
            ..
        } => (
            vec![
                (first.as_ref().clone(), "/root/first".to_owned()),
                (second.as_ref().clone(), "/root/second".to_owned()),
            ],
            Some(ratio.unwrap_or(0.5)),
        ),
        other => (vec![(other.clone(), "/root".to_owned())], None),
    };
    let plugin_base = template
        .owner
        .as_ref()
        .map_or_else(|| "plugin".to_owned(), |o| o.view_id.clone());
    let mut plugin_count = 0_usize;
    let mut panes = Vec::with_capacity(nodes.len());
    for (node, path) in nodes {
        let holds_composer = reaches_widget(&node, HostWidget::Composer);
        let (name, title, fixed_w) = match &node {
            _ if holds_composer => ("chat".to_owned(), "Chat".to_owned(), None),
            ViewNode::Host {
                widget: HostWidget::TreeNav,
                ..
            } => ("tree".to_owned(), "Tree".to_owned(), Some(TREE_PANE_W)),
            ViewNode::Host {
                widget: HostWidget::CompareTranscript,
                ..
            } => ("compare".to_owned(), "Compare".to_owned(), None),
            ViewNode::Host {
                widget: HostWidget::ToolCardDefault,
                ..
            } => (
                "inspector".to_owned(),
                "Inspector".to_owned(),
                Some(INSPECTOR_PANE_W),
            ),
            _ => {
                plugin_count += 1;
                let name = if plugin_count == 1 {
                    plugin_base.clone()
                } else {
                    format!("{plugin_base}:{plugin_count}")
                };
                (name, template.title.clone(), None)
            }
        };
        panes.push(StagePane {
            name,
            title,
            node,
            path,
            holds_composer,
            fixed_w,
        });
    }
    (panes, ratio)
}

/// Indices of the panes that fold into tabs, in fold order. The composer pane never folds.
pub fn fold_panes(panes: &[StagePane], stage_w: f32, viewport_w: f32) -> Vec<usize> {
    let force_single = viewport_w < NARROW_VIEWPORT;
    let mut visible: Vec<usize> = (0..panes.len()).collect();
    let mut folded = Vec::new();
    while visible.len() > 1 {
        let need: f32 = visible
            .iter()
            .filter_map(|&i| panes.get(i))
            .map(StagePane::min_w)
            .sum();
        if !force_single && need <= stage_w {
            break;
        }
        let Some(pos) = visible
            .iter()
            .rposition(|&i| panes.get(i).is_some_and(|p| !p.holds_composer))
        else {
            break;
        };
        folded.push(visible.remove(pos));
    }
    folded
}

/// Widths of the visible panes. Fixed panes keep their width or a dragged width, and give room
/// back down to 160 px when the flexible panes would drop under their minimum.
pub fn pane_widths(
    panes: &[&StagePane],
    stage_w: f32,
    ratio: Option<f32>,
    overrides: &BTreeMap<String, f32>,
) -> Vec<f32> {
    let n = panes.len();
    if n <= 1 {
        return vec![stage_w.max(0.0); n];
    }
    let usable = (stage_w - (n as f32 - 1.0)).max(0.0);
    if let Some(r) = ratio
        && n == 2
    {
        let r = overrides.get("split").copied().unwrap_or(r);
        let (a, _, b) =
            layout_split_panes(Rect::new(0.0, 0.0, stage_w, 1.0), true, r, DRAG_PANE_MIN);
        return vec![a.w, b.w];
    }
    let mut widths: Vec<Option<f32>> = panes
        .iter()
        .map(|p| {
            p.fixed_w.map(|w| {
                overrides
                    .get(&p.name)
                    .copied()
                    .unwrap_or(w)
                    .max(DRAG_PANE_MIN)
            })
        })
        .collect();
    let flex_min: f32 = panes
        .iter()
        .zip(widths.iter())
        .filter(|(_, w)| w.is_none())
        .map(|(p, _)| p.min_w())
        .sum();
    let flex_count = widths.iter().filter(|w| w.is_none()).count();
    let fixed_sum: f32 = widths.iter().flatten().sum();
    let mut remaining = usable - fixed_sum;
    if flex_count > 0 && remaining < flex_min {
        let slack: f32 = widths.iter().flatten().map(|w| w - DRAG_PANE_MIN).sum();
        let deficit = (flex_min - remaining).min(slack.max(0.0));
        if slack > 0.0 {
            for w in widths.iter_mut().flatten() {
                *w -= deficit * ((*w - DRAG_PANE_MIN) / slack);
            }
        }
        remaining = usable - widths.iter().flatten().sum::<f32>();
    }
    let flex_w = if flex_count > 0 {
        (remaining / flex_count as f32).max(0.0)
    } else {
        0.0
    };
    let mut out: Vec<f32> = widths.iter().map(|w| w.unwrap_or(flex_w)).collect();
    if flex_count == 0 {
        let total: f32 = out.iter().sum();
        if let Some(last) = out.last_mut() {
            *last = (*last + usable - total).max(0.0);
        }
    }
    out
}

/// Divider between two visible panes. Dragging it resizes the fixed pane or the split ratio.
#[derive(Clone, Debug, PartialEq)]
pub struct StageDivider {
    pub rect: Rect,
    pub left: String,
    pub right: String,
}

/// A plugin subtree of a stage template with its frame and its JSON pointer in the template.
#[derive(Clone, Debug, PartialEq)]
pub struct StageLeaf {
    pub node: ViewNode,
    pub rect: Rect,
    pub path: String,
}

/// Geometry of one stage layout pass.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StageSolve {
    pub hosts: BTreeMap<HostSlot, Rect>,
    pub plugin_leaves: Vec<StageLeaf>,
    /// Plugin subtrees of folded or hidden panes. They are not evaluated, but their surfaces stay
    /// mounted so the iframes do not reload.
    pub hidden_leaves: Vec<StageLeaf>,
    pub panes: Vec<(String, Rect)>,
    pub dividers: Vec<StageDivider>,
    pub folded: Vec<(String, String)>,
    pub tab_strip: Option<Rect>,
    pub active_tab: String,
    pub ratio_area: Option<Rect>,
}

impl StageSolve {
    pub fn folded_names(&self) -> Vec<String> {
        self.folded.iter().map(|(n, _)| n.clone()).collect()
    }

    pub fn host(&self, slot: HostSlot) -> Option<Rect> {
        self.hosts
            .get(&slot)
            .copied()
            .filter(|r| r.w >= 1.0 && r.h >= 1.0)
    }
}

/// Lays out `template` in `area`. `composer_h` is the natural height of the composer and its gap
/// to the stage bottom. The transcript runs the full height and the composer floats over its
/// bottom. Every other pane, the fold tabs and every plugin leaf start at `safe_top`.
pub fn solve_stage(
    template: &ResolvedTemplate,
    area: Rect,
    safe_top: f32,
    viewport_w: f32,
    composer_h: f32,
    active_tab: &str,
    overrides: &BTreeMap<String, f32>,
) -> StageSolve {
    let mut solve = solve_panes(
        template, area, safe_top, viewport_w, composer_h, active_tab, overrides,
    );
    let below = |rect: &mut Rect| {
        if rect.y < safe_top {
            rect.h = (rect.h - (safe_top - rect.y)).max(0.0);
            rect.y = safe_top;
        }
    };
    for (slot, rect) in &mut solve.hosts {
        if !matches!(slot, HostSlot::Transcript | HostSlot::Composer) {
            below(rect);
        }
    }
    for leaf in &mut solve.plugin_leaves {
        below(&mut leaf.rect);
    }
    for divider in &mut solve.dividers {
        below(&mut divider.rect);
    }
    solve
}

fn solve_panes(
    template: &ResolvedTemplate,
    area: Rect,
    safe_top: f32,
    viewport_w: f32,
    composer_h: f32,
    active_tab: &str,
    overrides: &BTreeMap<String, f32>,
) -> StageSolve {
    let (panes, ratio) = stage_panes(template);
    let folded_idx = fold_panes(&panes, area.w, viewport_w);
    let mut solve = StageSolve {
        folded: folded_idx
            .iter()
            .filter_map(|&i| panes.get(i))
            .map(|p| (p.name.clone(), p.title.clone()))
            .collect(),
        active_tab: CHAT_TAB.to_owned(),
        ..StageSolve::default()
    };
    let mut content = area;
    if !solve.folded.is_empty() {
        let strip_y = area.y.max(safe_top);
        solve.tab_strip = Some(Rect::new(area.x, strip_y, area.w, 32.0));
        content = Rect::new(
            area.x,
            strip_y + 32.0,
            area.w,
            (area.y + area.h - strip_y - 32.0).max(0.0),
        );
        if solve.folded.iter().any(|(n, _)| n == active_tab) {
            solve.active_tab = active_tab.to_owned();
        }
    }
    if solve.active_tab != CHAT_TAB {
        for pane in &panes {
            if pane.name == solve.active_tab {
                place_node(&pane.node, content, composer_h, &pane.path, &mut solve);
                solve.panes.push((pane.name.clone(), content));
            } else {
                hide_pane(pane, composer_h, &mut solve);
            }
        }
        return solve;
    }
    for i in &folded_idx {
        if let Some(pane) = panes.get(*i) {
            hide_pane(pane, composer_h, &mut solve);
        }
    }
    let visible: Vec<&StagePane> = panes
        .iter()
        .enumerate()
        .filter(|(i, _)| !folded_idx.contains(i))
        .map(|(_, p)| p)
        .collect();
    let split_ratio = ratio.filter(|_| visible.len() == 2);
    if split_ratio.is_some() {
        solve.ratio_area = Some(content);
    }
    let widths = pane_widths(&visible, content.w, split_ratio, overrides);
    let mut x = content.x;
    for (idx, (pane, w)) in visible.iter().zip(widths.iter()).enumerate() {
        if idx > 0
            && let Some(prev) = visible.get(idx - 1)
        {
            solve.dividers.push(StageDivider {
                rect: Rect::new(x, content.y, 1.0, content.h),
                left: prev.name.clone(),
                right: pane.name.clone(),
            });
            x += 1.0;
        }
        let rect = Rect::new(x, content.y, *w, content.h);
        place_node(&pane.node, rect, composer_h, &pane.path, &mut solve);
        solve.panes.push((pane.name.clone(), rect));
        x += *w;
    }
    solve
}

fn hide_pane(pane: &StagePane, composer_h: f32, solve: &mut StageSolve) {
    let mut scratch = StageSolve::default();
    place_node(
        &pane.node,
        Rect::default(),
        composer_h,
        &pane.path,
        &mut scratch,
    );
    solve.hidden_leaves.extend(scratch.plugin_leaves);
}

fn place_node(node: &ViewNode, rect: Rect, composer_h: f32, path: &str, solve: &mut StageSolve) {
    let leaf = || StageLeaf {
        node: node.clone(),
        rect,
        path: path.to_owned(),
    };
    match node {
        ViewNode::Host { widget, .. } => match host_slot(*widget) {
            Some(slot) => {
                solve.hosts.insert(slot, rect);
            }
            None => solve.plugin_leaves.push(leaf()),
        },
        ViewNode::Row { children, .. } | ViewNode::Col { children, .. }
            if reaches_host(node) && !children.is_empty() =>
        {
            let horizontal = matches!(node, ViewNode::Row { .. });
            let total = if horizontal { rect.w } else { rect.h };
            // A composer below the transcript in one column floats over the transcript's bottom.
            let floats = !horizontal
                && children
                    .iter()
                    .any(|child| reaches_widget(child, HostWidget::Transcript))
                && children.iter().any(|child| {
                    reaches_widget(child, HostWidget::Composer)
                        && !reaches_widget(child, HostWidget::Transcript)
                });
            let fixed: Vec<Option<f32>> = children
                .iter()
                .map(|child| {
                    if horizontal {
                        match child {
                            ViewNode::Host {
                                widget: HostWidget::TreeNav,
                                ..
                            } => Some(TREE_PANE_W),
                            ViewNode::Host {
                                widget: HostWidget::ToolCardDefault,
                                ..
                            } => Some(INSPECTOR_PANE_W),
                            _ => None,
                        }
                    } else if reaches_widget(child, HostWidget::Composer)
                        && !reaches_widget(child, HostWidget::Transcript)
                    {
                        Some(if floats { 0.0 } else { composer_h })
                    } else {
                        None
                    }
                })
                .collect();
            let fixed_sum: f32 = fixed.iter().flatten().sum();
            let flex_count = fixed.iter().filter(|f| f.is_none()).count();
            let scale = if fixed_sum > total && fixed_sum > 0.0 {
                total / fixed_sum
            } else {
                1.0
            };
            let flex_w = if flex_count > 0 {
                ((total - fixed_sum * scale) / flex_count as f32).max(0.0)
            } else {
                0.0
            };
            let mut cursor = if horizontal { rect.x } else { rect.y };
            for (i, (child, f)) in children.iter().zip(fixed.iter()).enumerate() {
                let len = f.map_or(flex_w, |v| v * scale);
                let child_rect = if horizontal {
                    Rect::new(cursor, rect.y, len, rect.h)
                } else {
                    Rect::new(rect.x, cursor, rect.w, len)
                };
                place_node(
                    child,
                    child_rect,
                    composer_h,
                    &format!("{path}/children/{i}"),
                    solve,
                );
                cursor += len;
            }
            if floats && let Some(composer) = solve.hosts.get_mut(&HostSlot::Composer) {
                let h = composer_h.min(rect.h);
                *composer = Rect::new(rect.x, rect.y + rect.h - h, rect.w, h);
            }
        }
        ViewNode::Split {
            direction,
            ratio,
            first,
            second,
            ..
        } if reaches_host(node) => {
            let horizontal = *direction == SplitDirection::Horizontal;
            let (a, _, b) =
                layout_split_panes(rect, horizontal, ratio.unwrap_or(0.5), DRAG_PANE_MIN);
            place_node(first, a, composer_h, &format!("{path}/first"), solve);
            place_node(second, b, composer_h, &format!("{path}/second"), solve);
        }
        _ => solve.plugin_leaves.push(leaf()),
    }
}

/// Applies a divider drag at pointer `x`. Returns whether a width changed.
pub fn drag_divider(
    divider: &StageDivider,
    x: f32,
    panes: &[(String, Rect)],
    ratio_area: Option<Rect>,
    fixed_names: &[&str],
    overrides: &mut BTreeMap<String, f32>,
) -> bool {
    if let Some(area) = ratio_area
        && area.w > 2.0 * DRAG_PANE_MIN
    {
        let r = ((x - area.x) / area.w).clamp(DRAG_PANE_MIN / area.w, 1.0 - DRAG_PANE_MIN / area.w);
        overrides.insert("split".to_owned(), r);
        return true;
    }
    let rect_of = |name: &str| panes.iter().find(|(n, _)| n == name).map(|(_, r)| *r);
    if fixed_names.contains(&divider.right.as_str())
        && let Some(r) = rect_of(&divider.right)
    {
        overrides.insert(divider.right.clone(), (r.x + r.w - x).max(DRAG_PANE_MIN));
        return true;
    }
    if fixed_names.contains(&divider.left.as_str())
        && let Some(r) = rect_of(&divider.left)
    {
        overrides.insert(divider.left.clone(), (x - r.x).max(DRAG_PANE_MIN));
        return true;
    }
    false
}

/// Keyboard focus inside the gallery.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GalleryFocus {
    Grid,
    Close,
    Preview,
    Apply,
}

/// Open gallery (section 14.3).
#[derive(Clone, Debug, PartialEq)]
pub struct GalleryState {
    pub selected: usize,
    pub focus: GalleryFocus,
    pub cols: usize,
    pub scroll_y: f32,
    pub max_scroll_y: f32,
    pub return_focus: Option<i64>,
}

impl GalleryState {
    /// Opens with the current card selected.
    pub fn open(
        templates: &[ResolvedTemplate],
        current: &StageLayoutRef,
        return_focus: Option<i64>,
    ) -> Self {
        Self {
            selected: templates
                .iter()
                .position(|t| &t.layout == current)
                .unwrap_or(0),
            focus: GalleryFocus::Grid,
            cols: 3,
            scroll_y: 0.0,
            max_scroll_y: 0.0,
            return_focus,
        }
    }

    /// Moves the grid selection with arrow keys. Built in and plugin groups share one grid order.
    pub fn move_selection(&mut self, key: &str, count: usize) {
        if count == 0 {
            return;
        }
        let cols = self.cols.max(1);
        let cur = self.selected.min(count - 1);
        self.selected = match key {
            "ArrowLeft" => cur.saturating_sub(1),
            "ArrowRight" => (cur + 1).min(count - 1),
            "ArrowUp" => cur.saturating_sub(cols),
            "ArrowDown" => (cur + cols).min(count - 1),
            _ => cur,
        };
    }
}

/// Whether Preview and Apply act on the selected card.
pub fn can_preview(
    templates: &[ResolvedTemplate],
    selected: usize,
    current: &StageLayoutRef,
) -> bool {
    templates
        .get(selected)
        .is_some_and(|t| t.eligible && &t.layout != current)
}

/// Keyboard focus inside the preview strip.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum StripFocus {
    None,
    Back,
    Cancel,
    Apply,
}

/// Client only preview of a template on the real stage (section 14.4).
#[derive(Clone, Debug, PartialEq)]
pub struct PreviewState {
    pub layout: StageLayoutRef,
    pub title: String,
    pub saving_op: Option<String>,
    pub failed: bool,
    pub focus: StripFocus,
    pub return_focus: Option<i64>,
    pub panels_before: Option<(bool, bool, bool)>,
}

impl PreviewState {
    pub fn is_saving(&self) -> bool {
        self.saving_op.is_some()
    }
}

/// A layout change that waits for the end of an IME composition (section 14.5).
#[derive(Clone, Debug, PartialEq)]
pub enum DeferredLayoutOp {
    Preview(StageLayoutRef),
    Apply(StageLayoutRef),
    Cancel,
    Reset,
}

#[allow(clippy::too_many_arguments)]
fn draw_schematic(
    scene: &mut SceneBuilder,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    node: &ViewNode,
    rect: Rect,
    alpha: f32,
    depth: usize,
) {
    if depth > 8 || rect.w < 2.0 || rect.h < 2.0 {
        return;
    }
    let geom = theme.geometry();
    let xs = type_metrics(geom.text_base, TypeStep::Xs);
    let block = |scene: &mut SceneBuilder, text: &str, host: bool| {
        if host {
            scene.fill_rect(
                rect,
                theme.color(mode, "bubble").faded(alpha),
                geom.concentric(geom.radius_block, 2.0 * geom.space_unit),
            );
            label(
                scene,
                rect.x + 3.0,
                rect.y + 2.0,
                text,
                theme.color(mode, "accent-ink").faded(alpha),
                xs,
                FontWeight::Medium,
                rect.w - 6.0,
            );
        } else {
            scene.fill_rect(
                rect,
                theme.color(mode, "card").faded(alpha),
                geom.concentric(geom.radius_block, 2.0 * geom.space_unit),
            );
            scene.stroke_rect(
                rect,
                theme.color(mode, "sep").faded(alpha),
                1.0,
                geom.concentric(geom.radius_block, 2.0 * geom.space_unit),
                false,
            );
            label(
                scene,
                rect.x + 3.0,
                rect.y + 2.0,
                text,
                theme.color(mode, "ink-3").faded(alpha),
                xs,
                FontWeight::Regular,
                rect.w - 6.0,
            );
        }
    };
    match node {
        ViewNode::Host { widget, .. } => {
            let text = match widget {
                HostWidget::Transcript => "Transcript",
                HostWidget::Composer => "Composer",
                HostWidget::TreeNav => "Tree",
                HostWidget::CompareTranscript => "Compare",
                HostWidget::ToolCardDefault => "Inspector",
                HostWidget::ToolCardRawOutput => "Raw output",
            };
            block(scene, text, true);
        }
        ViewNode::Surface { .. } => block(scene, "Canvas", false),
        ViewNode::Row { children, .. } | ViewNode::Col { children, .. }
            if has_structure(node) && !children.is_empty() =>
        {
            let horizontal = matches!(node, ViewNode::Row { .. });
            let gap = 2.0;
            let total = if horizontal { rect.w } else { rect.h };
            let weights: Vec<f32> = children
                .iter()
                .map(|c| match c {
                    ViewNode::Host {
                        widget: HostWidget::Composer,
                        ..
                    } if !horizontal => 0.45,
                    _ => 1.0,
                })
                .collect();
            let sum: f32 = weights.iter().sum::<f32>().max(0.01);
            let usable = (total - gap * (children.len() as f32 - 1.0)).max(0.0);
            let mut cursor = if horizontal { rect.x } else { rect.y };
            for (child, w) in children.iter().zip(weights.iter()) {
                let len = usable * w / sum;
                let r = if horizontal {
                    Rect::new(cursor, rect.y, len, rect.h)
                } else {
                    Rect::new(rect.x, cursor, rect.w, len)
                };
                draw_schematic(scene, theme, mode, child, r, alpha, depth + 1);
                cursor += len + gap;
            }
        }
        ViewNode::Split {
            direction,
            ratio,
            first,
            second,
            ..
        } => {
            let horizontal = *direction == SplitDirection::Horizontal;
            let r = ratio.unwrap_or(0.5).clamp(0.05, 0.95);
            let (a, b) = if horizontal {
                let w1 = (rect.w - 2.0) * r;
                (
                    Rect::new(rect.x, rect.y, w1, rect.h),
                    Rect::new(rect.x + w1 + 2.0, rect.y, rect.w - w1 - 2.0, rect.h),
                )
            } else {
                let h1 = (rect.h - 2.0) * r;
                (
                    Rect::new(rect.x, rect.y, rect.w, h1),
                    Rect::new(rect.x, rect.y + h1 + 2.0, rect.w, rect.h - h1 - 2.0),
                )
            };
            draw_schematic(scene, theme, mode, first, a, alpha, depth + 1);
            draw_schematic(scene, theme, mode, second, b, alpha, depth + 1);
        }
        ViewNode::Tabs { tabs, .. } if has_structure(node) => {
            if let Some(tab) = tabs.first() {
                draw_schematic(scene, theme, mode, &tab.content, rect, alpha, depth + 1);
            }
        }
        ViewNode::Scroll { child, .. } | ViewNode::Disclosure { child, .. }
            if has_structure(node) =>
        {
            draw_schematic(scene, theme, mode, child, rect, alpha, depth + 1);
        }
        ViewNode::List { item_template, .. } if has_structure(node) => {
            draw_schematic(scene, theme, mode, item_template, rect, alpha, depth + 1);
        }
        _ => block(scene, "Plugin view", false),
    }
}

/// Whether a subtree holds a host widget or a surface, so its schematic draws its structure.
fn has_structure(node: &ViewNode) -> bool {
    match node {
        ViewNode::Host { .. } | ViewNode::Surface { .. } => true,
        ViewNode::Row { children, .. } | ViewNode::Col { children, .. } => {
            children.iter().any(has_structure)
        }
        ViewNode::Split { first, second, .. } => has_structure(first) || has_structure(second),
        ViewNode::Tabs { tabs, .. } => tabs.iter().any(|t| has_structure(&t.content)),
        ViewNode::Scroll { child, .. } | ViewNode::Disclosure { child, .. } => has_structure(child),
        ViewNode::List {
            item_template,
            empty,
            ..
        } => has_structure(item_template) || empty.as_deref().is_some_and(has_structure),
        _ => false,
    }
}

/// Draws the schematic thumbnail of a template. Nothing from the plugin runs.
pub fn draw_thumbnail(
    scene: &mut SceneBuilder,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    spec: &ViewSpec,
    rect: Rect,
    disabled: bool,
) {
    let geom = theme.geometry();
    let alpha = if disabled { 0.5 } else { 1.0 };
    scene.fill_rect(
        rect,
        theme.color(mode, "well").faded(alpha),
        geom.radius_block,
    );
    scene.stroke_rect(
        rect,
        theme.color(mode, "sep").faded(alpha),
        1.0,
        geom.radius_block,
        false,
    );
    let inner = rect.inset(2.0 * geom.space_unit, 2.0 * geom.space_unit);
    draw_schematic(scene, theme, mode, &spec.root, inner, alpha, 0);
}

fn card_height(templates: &[ResolvedTemplate], u: f32, sm_lh: f32, xs_lh: f32) -> f32 {
    let reason = if templates.iter().any(|t| !t.eligible) {
        xs_lh
    } else {
        0.0
    };
    THUMB_H + 2.0 * u + sm_lh + xs_lh + reason
}

/// Renders the gallery dialog over an `overlay` scrim that starts below the Ring 0 bar.
#[allow(clippy::too_many_arguments)]
pub fn render_gallery(
    gallery: &mut GalleryState,
    templates: &[ResolvedTemplate],
    saved: &StageLayoutRef,
    viewport_w: f32,
    viewport_h: f32,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry().clone();
    let u = geom.space_unit;
    let safe_top = HOST_SAFE_BOTTOM;
    let pad = 6.0 * u;
    let lg = type_metrics(geom.text_base, TypeStep::Lg);
    let base = type_metrics(geom.text_base, TypeStep::Base);
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);

    let scrim = Rect::new(0.0, 0.0, viewport_w, viewport_h);
    scene.fill_rect(scrim, theme.scrim(mode), 0.0);
    hit(scene, scrim, "gallery:close", "");

    let dlg_w = 720.0_f32.min((viewport_w - 32.0).max(240.0));
    let inner_w = (dlg_w - 2.0 * pad).max(CARD_W);
    let gap = 3.0 * u;
    gallery.cols = (((inner_w + gap) / (CARD_W + gap)).floor() as usize).clamp(1, 3);
    let cols = gallery.cols;
    let card_h = card_height(templates, u, sm.line_height, xs.line_height);
    let builtin_n = templates.iter().filter(|t| t.owner.is_none()).count();
    let plugin_n = templates.len() - builtin_n;
    let rows_for = |n: usize| n.div_ceil(cols);
    let group_label_h = xs.line_height + 2.0 * u;
    let mut content_h = group_label_h + rows_for(builtin_n) as f32 * (card_h + gap);
    if plugin_n > 0 {
        content_h += group_label_h + rows_for(plugin_n) as f32 * (card_h + gap);
    }
    let title_h = lg.line_height + 4.0 * u;
    let footer_h = 32.0 + 6.0 * u;
    let max_h = (viewport_h - safe_top - 96.0).max(200.0);
    let dlg_h = (2.0 * pad + title_h + content_h + footer_h).min(max_h);
    let body_h = (dlg_h - 2.0 * pad - title_h - footer_h).max(40.0);
    gallery.max_scroll_y = (content_h - body_h).max(0.0);
    gallery.scroll_y = gallery.scroll_y.clamp(0.0, gallery.max_scroll_y);
    let dlg = Rect::new(
        ((viewport_w - dlg_w) * 0.5).max(8.0),
        safe_top + ((viewport_h - safe_top - dlg_h) * 0.5).max(16.0),
        dlg_w,
        dlg_h,
    );
    if mode == ThemeMode::Light {
        scene.fill_rect(
            Rect::new(dlg.x, dlg.y + 4.0, dlg.w, dlg.h),
            vf_gpui::theme::Color::rgba(11, 15, 19, 41),
            geom.radius_overlay,
        );
    }
    scene.fill_rect(dlg, theme.color(mode, "card-raised"), geom.radius_overlay);
    scene.stroke_rect(
        dlg,
        theme.color(mode, "sep"),
        1.0,
        geom.radius_overlay,
        false,
    );
    block_hits(scene, dlg, "gallery:noop");
    label(
        scene,
        dlg.x + pad,
        dlg.y + pad,
        "Stage layout",
        theme.color(mode, "ink"),
        lg,
        FontWeight::Semibold,
        inner_w,
    );

    let body = Rect::new(dlg.x + pad, dlg.y + pad + title_h, inner_w, body_h);
    scene.push_clip(body);
    let mut y = body.y - gallery.scroll_y;
    let draw_group =
        |scene: &mut SceneBuilder, y: &mut f32, group: &str, range: std::ops::Range<usize>| {
            label(
                scene,
                body.x,
                *y,
                group,
                theme.color(mode, "ink-3"),
                xs,
                FontWeight::Semibold,
                body.w,
            );
            *y += group_label_h;
            for (slot, idx) in range.clone().enumerate() {
                let Some(t) = templates.get(idx) else {
                    continue;
                };
                let col = slot % cols;
                let row = slot / cols;
                let cx = body.x + col as f32 * (CARD_W + gap);
                let cy = *y + row as f32 * (card_h + gap);
                let thumb = Rect::new(cx, cy, CARD_W, THUMB_H);
                draw_thumbnail(scene, theme, mode, &t.spec, thumb, !t.eligible);
                if gallery.selected == idx {
                    scene.stroke_rect(
                        Rect::new(thumb.x - 4.0, thumb.y - 4.0, thumb.w + 8.0, thumb.h + 8.0),
                        theme.color(mode, "accent"),
                        2.0,
                        geom.radius_block + 4.0,
                        false,
                    );
                }
                let ty = cy + THUMB_H + 2.0 * u;
                let current = &t.layout == saved;
                let title_w = measurer.measure_width(&t.title, sm.size, false).min(CARD_W);
                label(
                    scene,
                    cx,
                    ty,
                    t.title.clone(),
                    theme.color(mode, "ink"),
                    sm,
                    FontWeight::Medium,
                    CARD_W,
                );
                if current {
                    let bw = measurer.measure_width("Current", xs.size, false) + 3.0 * u;
                    let badge =
                        Rect::new((cx + title_w + 2.0 * u).min(cx + CARD_W - bw), ty, bw, 18.0);
                    scene.fill_rect(badge, theme.color(mode, "card"), 9.0);
                    scene.stroke_rect(badge, theme.color(mode, "accent"), 1.0, 9.0, false);
                    label(
                        scene,
                        badge.x + 1.5 * u,
                        badge.y + 1.0,
                        "Current",
                        theme.color(mode, "accent"),
                        xs,
                        FontWeight::Medium,
                        bw,
                    );
                }
                let sy = ty + sm.line_height;
                match &t.owner {
                    None => label(
                        scene,
                        cx,
                        sy,
                        "Built in",
                        theme.color(mode, "ink-3"),
                        xs,
                        FontWeight::Regular,
                        CARD_W,
                    ),
                    Some(o) => mono_label(
                        scene,
                        cx,
                        sy,
                        format!(
                            "{} {}",
                            o.plugin_id,
                            crate::ui::short_hash(&o.content_hash, 7)
                        ),
                        theme.color(mode, "ink-3"),
                        xs,
                        FontWeight::Regular,
                        CARD_W,
                    ),
                }
                if let Some(reason) = t.reason {
                    label(
                        scene,
                        cx,
                        sy + xs.line_height,
                        format!(
                            "(i) {}",
                            if t.needs_trust {
                                "Plugin needs trust"
                            } else {
                                reason_text(reason)
                            }
                        ),
                        theme.color(mode, "ink-3"),
                        xs,
                        FontWeight::Regular,
                        CARD_W,
                    );
                }
                hit(
                    scene,
                    Rect::new(cx, cy, CARD_W, card_h),
                    "gallery:select",
                    idx.to_string(),
                );
            }
            *y += rows_for(range.len()) as f32 * (card_h + gap);
        };
    draw_group(scene, &mut y, "BUILT IN", 0..builtin_n);
    if plugin_n > 0 {
        draw_group(scene, &mut y, "FROM PLUGINS", builtin_n..templates.len());
    }
    scene.pop_clip();

    let fy = dlg.y + dlg.h - pad - 32.0;
    let enabled = can_preview(templates, gallery.selected, saved);
    let hint = "Mod+Enter";
    let hint_w = measurer.measure_width(hint, xs.size, false) + 2.0 * u;
    let apply_w = button_width(measurer, "Apply", base, u) + hint_w;
    let apply = Rect::new(dlg.x + dlg.w - pad - apply_w, fy, apply_w, 32.0);
    let preview_w = button_width(measurer, "Preview", base, u);
    let preview = Rect::new(apply.x - 2.0 * u - preview_w, fy, preview_w, 32.0);
    let close_w = button_width(measurer, "Close", base, u);
    let close = Rect::new(preview.x - 2.0 * u - close_w, fy, close_w, 32.0);
    button(
        scene,
        theme,
        mode,
        close,
        "Close",
        base,
        ButtonKind::Secondary,
        gallery.focus == GalleryFocus::Close,
        false,
    );
    hit(scene, close, "gallery:close", "");
    button(
        scene,
        theme,
        mode,
        preview,
        "Preview",
        base,
        ButtonKind::Secondary,
        gallery.focus == GalleryFocus::Preview,
        !enabled,
    );
    button(
        scene,
        theme,
        mode,
        apply,
        "Apply",
        base,
        ButtonKind::Primary,
        gallery.focus == GalleryFocus::Apply,
        !enabled,
    );
    label(
        scene,
        apply.x + apply.w - hint_w,
        apply.y + (32.0 - xs.line_height) * 0.5,
        hint,
        theme
            .color(mode, "on-accent")
            .faded(if enabled { 0.7 } else { 0.35 }),
        xs,
        FontWeight::Regular,
        hint_w,
    );
    if enabled {
        hit(scene, preview, "gallery:preview", "");
        hit(scene, apply, "gallery:apply", "");
    }
}

/// Renders the 32 px preview strip.
#[allow(clippy::too_many_arguments)]
pub fn render_preview_strip(
    preview: &PreviewState,
    rect: Rect,
    now_ms: u64,
    reduced_motion: bool,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry().clone();
    let u = geom.space_unit;
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);
    let ty = rect.y + (rect.h - sm.line_height) * 0.5;
    let by = rect.y + 4.0;
    if preview.failed {
        scene.fill_rect(rect, theme.color(mode, "well"), 0.0);
        scene.fill_rect(
            Rect::new(rect.x, rect.y, 2.0, rect.h),
            theme.color(mode, "err"),
            0.0,
        );
        let cancel_w = button_width(measurer, "Cancel", sm, u);
        let retry_w = button_width(measurer, "Retry", sm, u);
        let retry = Rect::new(rect.x + rect.w - 3.0 * u - retry_w, by, retry_w, 24.0);
        let cancel = Rect::new(retry.x - 2.0 * u - cancel_w, by, cancel_w, 24.0);
        label(
            scene,
            rect.x + 3.0 * u,
            ty,
            "Could not save the layout. It is still previewed.",
            theme.color(mode, "err"),
            sm,
            FontWeight::Medium,
            cancel.x - rect.x - 5.0 * u,
        );
        button(
            scene,
            theme,
            mode,
            cancel,
            "Cancel",
            sm,
            ButtonKind::Ghost,
            preview.focus == StripFocus::Cancel,
            false,
        );
        button(
            scene,
            theme,
            mode,
            retry,
            "Retry",
            sm,
            ButtonKind::Secondary,
            preview.focus == StripFocus::Apply,
            false,
        );
        hit(scene, cancel, "preview:cancel", "");
        hit(scene, retry, "preview:apply", "");
    } else {
        scene.fill_rect(rect, theme.color(mode, "bubble"), 0.0);
        scene.fill_rect(
            Rect::new(rect.x, rect.y, 2.0, rect.h),
            theme.color(mode, "accent"),
            0.0,
        );
        let fg = theme.color(mode, "accent-ink");
        if preview.is_saving() {
            let phase = if reduced_motion {
                0.0
            } else {
                (now_ms % 1000) as f32 * 0.36
            };
            scene.spinner(
                rect.x + 3.0 * u + 6.0,
                rect.y + rect.h * 0.5,
                6.0,
                fg,
                phase,
            );
            label(
                scene,
                rect.x + 3.0 * u + 18.0,
                ty,
                "Saving",
                fg,
                sm,
                FontWeight::Medium,
                rect.w - 6.0 * u,
            );
        } else {
            let hint = "Mod+Enter";
            let hint_w = measurer.measure_width(hint, xs.size, false) + 2.0 * u;
            let apply_w = button_width(measurer, "Apply", sm, u) + hint_w;
            let apply = Rect::new(rect.x + rect.w - 3.0 * u - apply_w, by, apply_w, 24.0);
            let cancel_w = button_width(measurer, "Cancel", sm, u);
            let cancel = Rect::new(apply.x - 2.0 * u - cancel_w, by, cancel_w, 24.0);
            let back_w = button_width(measurer, "Back to gallery", sm, u);
            let back = Rect::new(cancel.x - 2.0 * u - back_w, by, back_w, 24.0);
            let lead = format!("[=] Previewing {}.", preview.title);
            let lead_w = measurer.measure_width(&lead, sm.size, false);
            let text_room = (back.x - rect.x - 5.0 * u).max(0.0);
            label(
                scene,
                rect.x + 3.0 * u,
                ty,
                lead,
                fg,
                sm,
                FontWeight::Medium,
                text_room,
            );
            if lead_w + 2.0 * u < text_room {
                label(
                    scene,
                    rect.x + 3.0 * u + lead_w + 2.0 * u,
                    ty,
                    "Not saved yet.",
                    fg,
                    sm,
                    FontWeight::Regular,
                    text_room - lead_w - 2.0 * u,
                );
            }
            button(
                scene,
                theme,
                mode,
                back,
                "Back to gallery",
                sm,
                ButtonKind::GhostOnAccent,
                preview.focus == StripFocus::Back,
                false,
            );
            button(
                scene,
                theme,
                mode,
                cancel,
                "Cancel",
                sm,
                ButtonKind::GhostOnAccent,
                preview.focus == StripFocus::Cancel,
                false,
            );
            button(
                scene,
                theme,
                mode,
                apply,
                "Apply",
                sm,
                ButtonKind::Primary,
                preview.focus == StripFocus::Apply,
                false,
            );
            label(
                scene,
                apply.x + apply.w - hint_w,
                apply.y + (24.0 - xs.line_height) * 0.5,
                hint,
                theme.color(mode, "on-accent").faded(0.7),
                xs,
                FontWeight::Regular,
                hint_w,
            );
            hit(scene, back, "preview:back", "");
            hit(scene, cancel, "preview:cancel", "");
            hit(scene, apply, "preview:apply", "");
        }
    }
    scene.line(
        rect.x,
        rect.y + rect.h - 0.5,
        rect.x + rect.w,
        rect.y + rect.h - 0.5,
        theme.color(mode, "sep"),
        1.0,
    );
}

/// Renders the 32 px tab strip of folded panes. "Chat" is always the first tab.
#[allow(clippy::too_many_arguments)]
pub fn render_fold_tabs(
    rect: Rect,
    folded: &[(String, String)],
    active: &str,
    focused: bool,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    scene.fill_rect(rect, theme.color(mode, "paper"), 0.0);
    scene.line(
        rect.x,
        rect.y + rect.h - 0.5,
        rect.x + rect.w,
        rect.y + rect.h - 0.5,
        theme.color(mode, "sep"),
        1.0,
    );
    let mut x = rect.x + 2.0 * u;
    let tabs =
        std::iter::once((CHAT_TAB.to_owned(), "Chat".to_owned())).chain(folded.iter().cloned());
    for (name, title) in tabs {
        let w = measurer.measure_width(&title, sm.size, false) + 6.0 * u;
        let tab = Rect::new(x, rect.y, w, rect.h);
        let is_active = name == active;
        label(
            scene,
            tab.x + 3.0 * u,
            tab.y + (rect.h - sm.line_height) * 0.5,
            title,
            theme.color(mode, if is_active { "ink" } else { "ink-3" }),
            sm,
            FontWeight::Medium,
            w,
        );
        if is_active {
            scene.fill_rect(
                Rect::new(tab.x, tab.y + tab.h - 2.0, tab.w, 2.0),
                theme.color(mode, "accent"),
                0.0,
            );
            if focused {
                focus_ring(scene, theme, mode, tab.inset(2.0, 4.0));
            }
        }
        hit(scene, tab, "stage:tab", name);
        x += w + u;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::PluginRegistration;
    use serde_json::json;
    use vf_harness_proto::ext::Origin;
    use vf_harness_proto::view::PluginView;

    fn must<T, E: std::fmt::Display>(res: Result<T, E>) -> T {
        match res {
            Ok(v) => v,
            Err(e) => panic!("{e}"),
        }
    }

    fn plugin_state(views: Vec<(&str, &str, serde_json::Value)>) -> ClientState {
        let mut st = ClientState::new(false);
        st.register_plugin_entry(PluginRegistration {
            plugin_id: "repo.layouts".to_owned(),
            content_hash: "3f9a1c2b7e40d1aa".to_owned(),
            origin: Origin::Project,
            views: views
                .into_iter()
                .map(|(id, title, root)| PluginView {
                    id: id.to_owned(),
                    title: title.to_owned(),
                    spec: must(serde_json::from_value(json!({
                        "slot": {"slot": "stage_main"},
                        "root": root
                    }))),
                })
                .collect(),
            ..PluginRegistration::default()
        });
        st
    }

    #[test]
    fn builtin_templates_are_eligible_and_plugin_templates_carry_reasons() {
        for id in BUILTIN_ORDER {
            assert_eq!(validate_stage_layout(&builtin_spec(id)), Ok(()), "{id:?}");
        }
        let st = plugin_state(vec![
            (
                "review",
                "Review",
                json!({"kind": "row", "children": [
                    {"kind": "col", "children": [
                        {"kind": "host", "widget": "transcript"},
                        {"kind": "host", "widget": "composer"}]},
                    {"kind": "text", "value": "Notes"}]}),
            ),
            (
                "board",
                "Board",
                json!({"kind": "col", "children": [{"kind": "host", "widget": "transcript"}]}),
            ),
            (
                "tabbed",
                "Tabbed",
                json!({"kind": "tabs", "bind_local": "t", "tabs": [
                    {"id": "a", "label": "A", "content": {"kind": "col", "children": [
                        {"kind": "host", "widget": "transcript"},
                        {"kind": "host", "widget": "composer"}]}}]}),
            ),
        ]);
        let templates = gallery_templates(&st);
        let titles: Vec<&str> = templates.iter().map(|t| t.title.as_str()).collect();
        assert_eq!(
            titles,
            vec![
                "Default",
                "Split compare",
                "Workbench",
                "Focused transcript",
                "Board",
                "Review",
                "Tabbed"
            ]
        );
        let board = templates.iter().find(|t| t.title == "Board");
        assert_eq!(
            board.and_then(|t| t.reason),
            Some(StageLayoutIneligibleReason::MissingComposer)
        );
        assert_eq!(
            templates
                .iter()
                .find(|t| t.title == "Tabbed")
                .and_then(|t| t.reason),
            Some(StageLayoutIneligibleReason::HostHidden)
        );
        let wire = must(serde_json::to_value(
            templates
                .iter()
                .find(|t| t.title == "Board")
                .map(ResolvedTemplate::to_wire),
        ));
        assert_eq!(
            wire.get("ineligible_reason"),
            Some(&json!("missing_composer"))
        );
        assert_eq!(wire.get("source"), Some(&json!("plugin")));

        let mut safe = st.clone();
        safe.safe_mode = true;
        assert_eq!(gallery_templates(&safe).len(), 4);
    }

    #[test]
    fn isolated_or_unknown_plugin_template_falls_back_to_default_with_reason() {
        let mut st = plugin_state(vec![(
            "review",
            "Review",
            json!({"kind": "col", "children": [
                {"kind": "host", "widget": "transcript"},
                {"kind": "host", "widget": "composer"}]}),
        )]);
        let saved = StageLayoutRef::Plugin {
            template_id: "review".to_owned(),
            plugin_id: "repo.layouts".to_owned(),
            content_hash: "3f9a1c2b7e40d1aa".to_owned(),
        };
        let (t, fb) = resolve_effective(&st, &saved);
        assert_eq!(t.layout, saved);
        assert!(fb.is_none());

        for _ in 0..3 {
            st.boundary.record_failure(
                "repo.layouts",
                "3f9a1c2b7e40d1aa",
                vf_gpui::boundary::SlotDiagnostic {
                    stage: "eval".to_owned(),
                    code: "eval_limit".to_owned(),
                    message: "limit".to_owned(),
                    pointer: None,
                },
            );
        }
        let (t, fb) = resolve_effective(&st, &saved);
        assert_eq!(t.builtin_id(), Some(BuiltinStageLayout::Default));
        assert_eq!(fb.map(|f| f.code), Some("plugin_isolated".to_owned()));

        let unknown = StageLayoutRef::Plugin {
            template_id: "review".to_owned(),
            plugin_id: "repo.layouts".to_owned(),
            content_hash: "0000".to_owned(),
        };
        let (t, fb) = resolve_effective(&st, &unknown);
        assert_eq!(t.builtin_id(), Some(BuiltinStageLayout::Default));
        assert_eq!(fb.map(|f| f.code), Some("layout_unknown".to_owned()));

        st.safe_mode = true;
        let (_, fb) = resolve_effective(&st, &unknown);
        assert!(fb.is_none());
    }

    #[test]
    fn workbench_and_split_compare_fold_in_spec_order_at_spec_widths() {
        let wb = ResolvedTemplate::builtin(BuiltinStageLayout::Workbench);
        let (panes, _) = stage_panes(&wb);
        let names: Vec<&str> = panes.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, vec!["tree", "chat", "inspector"]);
        let folded = |w: f32, vw: f32| -> Vec<String> {
            fold_panes(&panes, w, vw)
                .into_iter()
                .filter_map(|i| panes.get(i).map(|p| p.name.clone()))
                .collect()
        };
        assert!(folded(1040.0, 1600.0).is_empty());
        assert_eq!(folded(1039.0, 1600.0), vec!["inspector"]);
        assert_eq!(folded(760.0, 1600.0), vec!["inspector"]);
        assert_eq!(folded(759.0, 1600.0), vec!["inspector", "tree"]);
        assert_eq!(folded(2000.0, 600.0), vec!["inspector", "tree"]);

        let sc = ResolvedTemplate::builtin(BuiltinStageLayout::SplitCompare);
        let (panes, ratio) = stage_panes(&sc);
        assert_eq!(ratio, Some(0.5));
        assert!(fold_panes(&panes, 760.0, 1600.0).is_empty());
        assert_eq!(fold_panes(&panes, 759.0, 1600.0), vec![1]);
    }

    #[test]
    fn solver_places_each_host_once_and_keeps_composer_alive_on_folded_tabs() {
        let wb = ResolvedTemplate::builtin(BuiltinStageLayout::Workbench);
        let area = Rect::new(0.0, 60.0, 1400.0, 700.0);
        let no_drag = BTreeMap::new();
        let solve = solve_stage(&wb, area, 56.0, 1800.0, 120.0, CHAT_TAB, &no_drag);
        let tree = solve.host(HostSlot::TreeNav).unwrap_or_default();
        let inspector = solve.host(HostSlot::Inspector).unwrap_or_default();
        let transcript = solve.host(HostSlot::Transcript).unwrap_or_default();
        let composer = solve.host(HostSlot::Composer).unwrap_or_default();
        assert_eq!(tree.w, TREE_PANE_W);
        assert_eq!(inspector.w, INSPECTOR_PANE_W);
        assert_eq!(composer.h, 120.0);
        assert_eq!(transcript.h, 700.0);
        assert_eq!(composer.y + composer.h, transcript.y + transcript.h);
        assert_eq!(composer.x, transcript.x);
        assert_eq!(solve.dividers.len(), 2);
        assert!(solve.tab_strip.is_none());

        let narrow = solve_stage(
            &wb,
            Rect::new(0.0, 60.0, 900.0, 700.0),
            56.0,
            1200.0,
            120.0,
            CHAT_TAB,
            &no_drag,
        );
        assert_eq!(narrow.folded_names(), vec!["inspector".to_owned()]);
        assert!(narrow.tab_strip.is_some());
        assert!(narrow.host(HostSlot::Inspector).is_none());
        assert_eq!(
            narrow.host(HostSlot::Composer).map(|r| r.y + r.h),
            Some(760.0)
        );

        let on_tab = solve_stage(
            &wb,
            Rect::new(0.0, 60.0, 900.0, 700.0),
            56.0,
            1200.0,
            120.0,
            "inspector",
            &no_drag,
        );
        assert_eq!(on_tab.active_tab, "inspector");
        assert!(on_tab.host(HostSlot::Composer).is_none());
        assert_eq!(on_tab.host(HostSlot::Inspector).map(|r| r.w), Some(900.0));

        let mut drag = BTreeMap::new();
        let moved = solve.dividers.last().map(|d| {
            drag_divider(
                d,
                1000.0,
                &solve.panes,
                solve.ratio_area,
                &["tree", "inspector"],
                &mut drag,
            )
        });
        assert_eq!(moved, Some(true));
        assert_eq!(drag.get("inspector").copied(), Some(400.0));
        let resized = solve_stage(&wb, area, 56.0, 1800.0, 120.0, CHAT_TAB, &drag);
        assert_eq!(resized.host(HostSlot::Inspector).map(|r| r.w), Some(400.0));

        // From the top of the viewport only the transcript passes under the islands.
        let full = solve_stage(
            &wb,
            Rect::new(0.0, 0.0, 1400.0, 760.0),
            56.0,
            1800.0,
            120.0,
            CHAT_TAB,
            &no_drag,
        );
        assert_eq!(
            full.host(HostSlot::Transcript).map(|r| (r.y, r.h)),
            Some((0.0, 760.0))
        );
        assert_eq!(
            full.host(HostSlot::TreeNav).map(|r| (r.y, r.h)),
            Some((56.0, 704.0))
        );
        assert_eq!(full.host(HostSlot::Inspector).map(|r| r.y), Some(56.0));
        assert!(full.dividers.iter().all(|d| d.rect.y == 56.0));
    }

    #[test]
    fn gallery_keys_move_in_a_three_column_grid_and_skip_current_or_disabled() {
        let st = plugin_state(vec![(
            "board",
            "Board",
            json!({"kind": "col", "children": [{"kind": "host", "widget": "transcript"}]}),
        )]);
        let templates = gallery_templates(&st);
        let current = StageLayoutRef::default();
        let mut g = GalleryState::open(&templates, &current, None);
        assert_eq!(g.selected, 0);
        assert!(!can_preview(&templates, 0, &current));
        g.move_selection("ArrowRight", templates.len());
        assert_eq!(g.selected, 1);
        assert!(can_preview(&templates, 1, &current));
        g.move_selection("ArrowDown", templates.len());
        assert_eq!(g.selected, 4);
        assert!(!can_preview(&templates, 4, &current));
        g.move_selection("ArrowUp", templates.len());
        assert_eq!(g.selected, 1);
    }

    #[test]
    fn plugin_leaves_keep_template_paths_and_folded_panes_stay_listed() {
        let st = plugin_state(vec![(
            "review",
            "Review",
            json!({"kind": "row", "children": [
                {"kind": "col", "children": [
                    {"kind": "host", "widget": "transcript"},
                    {"kind": "host", "widget": "composer"}]},
                {"kind": "surface", "surface_id": "board", "entrypoint": "/plugins/repo.layouts/surfaces/b.html"}]}),
        )]);
        let template = gallery_templates(&st)
            .into_iter()
            .find(|t| t.title == "Review")
            .unwrap_or_else(|| ResolvedTemplate::builtin(BuiltinStageLayout::Default));
        let wide = solve_stage(
            &template,
            Rect::new(0.0, 0.0, 1400.0, 700.0),
            56.0,
            1600.0,
            120.0,
            CHAT_TAB,
            &BTreeMap::new(),
        );
        let paths: Vec<&str> = wide.plugin_leaves.iter().map(|l| l.path.as_str()).collect();
        assert_eq!(paths, vec!["/root/children/1"]);
        assert!(wide.hidden_leaves.is_empty());
        let narrow = solve_stage(
            &template,
            Rect::new(0.0, 0.0, 700.0, 700.0),
            56.0,
            900.0,
            120.0,
            CHAT_TAB,
            &BTreeMap::new(),
        );
        assert!(narrow.plugin_leaves.is_empty());
        let hidden: Vec<&str> = narrow
            .hidden_leaves
            .iter()
            .map(|l| l.path.as_str())
            .collect();
        assert_eq!(hidden, vec!["/root/children/1"]);
    }
}
