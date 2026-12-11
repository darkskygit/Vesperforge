use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::expr::{EvalBudget, EvalError, parse_expr, validate_template};
use crate::layout::StageLayoutIneligibleReason;

/// Maximum allowed nesting depth for a declarative `ViewSpec` tree.
pub const MAX_VIEW_DEPTH: usize = 16;

/// Maximum allowed total node count for a declarative `ViewSpec` tree.
pub const MAX_VIEW_NODES: usize = 2000;

/// UI slot target where a declarative view spec mounts.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "slot", rename_all = "snake_case")]
pub enum ViewSlot {
    SidebarLeft,
    SidebarRight,
    PanelBottom,
    ComposerDock,
    StatusbarItems,
    TopbarItems,
    StageMain,
    RenderNode { kind: String },
    RenderTool { name: String },
    ToolCardActions { name: String },
    RenderBlob { ext: String },
}

impl ViewSlot {
    fn is_inline_bar(&self) -> bool {
        matches!(
            self,
            Self::StatusbarItems | Self::TopbarItems | Self::ToolCardActions { .. }
        )
    }

    fn allows_surface(&self) -> bool {
        !self.is_inline_bar() && !matches!(self, Self::ComposerDock)
    }

    fn allows_tool_card_host(&self) -> bool {
        matches!(
            self,
            Self::StageMain
                | Self::RenderNode { .. }
                | Self::RenderTool { .. }
                | Self::RenderBlob { .. }
        )
    }
}

/// Host-managed stateful component handles embeddable inside `ViewSpec`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostWidget {
    Transcript,
    CompareTranscript,
    Composer,
    TreeNav,
    ToolCardDefault,
    ToolCardRawOutput,
}

/// Split container orientation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitDirection {
    Horizontal,
    Vertical,
}

/// Flex container cross-axis alignment.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Align {
    Start,
    Center,
    End,
    Stretch,
}

/// Semantic visual tone mapped to theme tokens by the host.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tone {
    Default,
    Muted,
    Accent,
    Success,
    Warning,
    Danger,
}

/// Target kind for client `Open` actions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenTarget {
    File,
    Node,
    Blob,
    Url,
}

/// Bounded action classes supported by declarative `ViewSpec` controls.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ViewAction {
    SetLocal {
        key: String,
        value_expr: String,
    },
    ToggleLocal {
        key: String,
    },
    Dispatch {
        action_id: String,
        #[serde(default)]
        input_expr: Option<String>,
    },
    Open {
        target_kind: OpenTarget,
        target_expr: String,
    },
    Copy {
        text_expr: String,
    },
}

/// Single tab definition inside a `Tabs` container.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TabItem {
    pub id: String,
    pub label: String,
    pub content: ViewNode,
}

/// Option entry for a `Select` control.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectOption {
    pub value: String,
    pub label: String,
}

/// Declarative UI primitive node evaluated on the client without plugin code execution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ViewNode {
    Row {
        #[serde(default)]
        children: Vec<ViewNode>,
        #[serde(default)]
        gap: Option<u16>,
        #[serde(default)]
        align: Option<Align>,
        #[serde(default)]
        when: Option<String>,
    },
    Col {
        #[serde(default)]
        children: Vec<ViewNode>,
        #[serde(default)]
        gap: Option<u16>,
        #[serde(default)]
        align: Option<Align>,
        #[serde(default)]
        when: Option<String>,
    },
    Split {
        direction: SplitDirection,
        #[serde(default)]
        ratio: Option<f32>,
        first: Box<ViewNode>,
        second: Box<ViewNode>,
        #[serde(default)]
        when: Option<String>,
    },
    Tabs {
        bind_local: String,
        tabs: Vec<TabItem>,
        #[serde(default)]
        when: Option<String>,
    },
    Scroll {
        child: Box<ViewNode>,
        #[serde(default)]
        max_height: Option<u32>,
        #[serde(default)]
        when: Option<String>,
    },
    List {
        items_expr: String,
        item_template: Box<ViewNode>,
        #[serde(default)]
        empty: Option<Box<ViewNode>>,
        #[serde(default)]
        when: Option<String>,
    },
    Disclosure {
        bind_local: String,
        title: String,
        #[serde(default)]
        default_open: bool,
        child: Box<ViewNode>,
        #[serde(default)]
        when: Option<String>,
    },
    Text {
        value: String,
        #[serde(default)]
        tone: Option<Tone>,
        #[serde(default)]
        when: Option<String>,
    },
    Badge {
        label: String,
        #[serde(default)]
        tone: Option<Tone>,
        #[serde(default)]
        when: Option<String>,
    },
    Icon {
        name: String,
        #[serde(default)]
        tone: Option<Tone>,
        #[serde(default)]
        when: Option<String>,
    },
    Button {
        label: String,
        action: ViewAction,
        #[serde(default)]
        disabled_expr: Option<String>,
        #[serde(default)]
        tone: Option<Tone>,
        #[serde(default)]
        when: Option<String>,
    },
    Toggle {
        label: String,
        bind_local: String,
        #[serde(default)]
        on_change: Option<ViewAction>,
        #[serde(default)]
        when: Option<String>,
    },
    Input {
        bind_local: String,
        #[serde(default)]
        placeholder: Option<String>,
        #[serde(default)]
        on_submit: Option<ViewAction>,
        #[serde(default)]
        when: Option<String>,
    },
    Select {
        bind_local: String,
        options: Vec<SelectOption>,
        #[serde(default)]
        on_change: Option<ViewAction>,
        #[serde(default)]
        when: Option<String>,
    },
    Progress {
        value_expr: String,
        #[serde(default)]
        max_expr: Option<String>,
        #[serde(default)]
        label: Option<String>,
        #[serde(default)]
        when: Option<String>,
    },
    Markdown {
        content: String,
        #[serde(default)]
        when: Option<String>,
    },
    Code {
        content: String,
        #[serde(default)]
        language: Option<String>,
        #[serde(default)]
        when: Option<String>,
    },
    Diff {
        before: String,
        after: String,
        #[serde(default)]
        path: Option<String>,
        #[serde(default)]
        when: Option<String>,
    },
    Image {
        asset_id: String,
        #[serde(default)]
        alt: Option<String>,
        #[serde(default)]
        max_width: Option<u32>,
        #[serde(default)]
        max_height: Option<u32>,
        #[serde(default)]
        when: Option<String>,
    },
    Host {
        widget: HostWidget,
        #[serde(default)]
        when: Option<String>,
    },
    Surface {
        surface_id: String,
        entrypoint: String,
        #[serde(default)]
        height: Option<u32>,
        #[serde(default)]
        when: Option<String>,
    },
}

/// Top-level declarative view contribution mounted into a named UI slot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViewSpec {
    #[serde(default = "default_view_version")]
    pub version: u32,
    pub slot: ViewSlot,
    #[serde(default)]
    pub local: BTreeMap<String, Value>,
    pub root: ViewNode,
}

/// Named plugin view declaration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PluginView {
    pub id: String,
    pub title: String,
    pub spec: ViewSpec,
}

/// Check whether a title would collide with a host label.
pub fn reserved_title(title: &str) -> bool {
    const RESERVED: [&str; 9] = [
        "sessions",
        "tree",
        "chat",
        "compare",
        "inspector",
        "default",
        "focused transcript",
        "split compare",
        "workbench",
    ];
    let title = title.trim();
    RESERVED.iter().any(|word| word.eq_ignore_ascii_case(title))
}

/// Validate a plugin view title and return its diagnostic code on failure.
pub fn validate_view_title(title: &str) -> Result<(), &'static str> {
    if title.trim().is_empty() {
        return Err("empty_title");
    }
    if reserved_title(title) {
        return Err("reserved_title");
    }
    Ok(())
}

fn default_view_version() -> u32 {
    1
}

/// Validation failure returned by `validate_view_spec`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ViewValidationError {
    DepthExceeded {
        depth: usize,
        max: usize,
    },
    NodeLimitExceeded {
        count: usize,
        max: usize,
    },
    InvalidSlot {
        message: String,
    },
    DisallowedInSlot {
        primitive: &'static str,
        slot: String,
    },
    DisallowedInList {
        primitive: &'static str,
    },
    DuplicateHostWidget {
        widget: HostWidget,
    },
    InvalidProperty {
        message: String,
    },
    InvalidExpression {
        field: &'static str,
        error: EvalError,
    },
}

impl fmt::Display for ViewValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DepthExceeded { depth, max } => {
                write!(f, "view tree depth {depth} exceeds limit {max}")
            }
            Self::NodeLimitExceeded { count, max } => {
                write!(f, "view tree node count {count} exceeds limit {max}")
            }
            Self::InvalidSlot { message } => write!(f, "invalid view slot: {message}"),
            Self::DisallowedInSlot { primitive, slot } => {
                write!(f, "primitive {primitive} is not allowed in slot {slot}")
            }
            Self::DisallowedInList { primitive } => {
                write!(
                    f,
                    "primitive {primitive} is not allowed inside a list template"
                )
            }
            Self::DuplicateHostWidget { widget } => {
                write!(f, "host widget {widget:?} may appear at most once")
            }
            Self::InvalidProperty { message } => write!(f, "invalid view property: {message}"),
            Self::InvalidExpression { field, error } => {
                write!(f, "invalid expression in {field}: {error}")
            }
        }
    }
}

impl std::error::Error for ViewValidationError {}

fn slot_label(slot: &ViewSlot) -> String {
    match slot {
        ViewSlot::SidebarLeft => "sidebar.left".to_owned(),
        ViewSlot::SidebarRight => "sidebar.right".to_owned(),
        ViewSlot::PanelBottom => "panel.bottom".to_owned(),
        ViewSlot::ComposerDock => "composer.dock".to_owned(),
        ViewSlot::StatusbarItems => "statusbar.items".to_owned(),
        ViewSlot::TopbarItems => "topbar.items".to_owned(),
        ViewSlot::StageMain => "stage.main".to_owned(),
        ViewSlot::RenderNode { kind } => format!("render.node:{kind}"),
        ViewSlot::RenderTool { name } => format!("render.tool:{name}"),
        ViewSlot::ToolCardActions { name } => format!("tool.card.actions:{name}"),
        ViewSlot::RenderBlob { ext } => format!("render.blob:{ext}"),
    }
}

fn check_expr(
    field: &'static str,
    src: &str,
    budget: &EvalBudget,
) -> Result<(), ViewValidationError> {
    parse_expr(src, budget)
        .map(|_| ())
        .map_err(|error| ViewValidationError::InvalidExpression { field, error })
}

fn check_opt_expr(
    field: &'static str,
    src: &Option<String>,
    budget: &EvalBudget,
) -> Result<(), ViewValidationError> {
    if let Some(expr) = src {
        check_expr(field, expr, budget)?;
    }
    Ok(())
}

fn check_template(
    field: &'static str,
    tmpl: &str,
    budget: &EvalBudget,
) -> Result<(), ViewValidationError> {
    validate_template(tmpl, budget)
        .map_err(|error| ViewValidationError::InvalidExpression { field, error })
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

/// Check that a stage template keeps both chat widgets present and visible.
pub fn validate_stage_layout(spec: &ViewSpec) -> Result<(), StageLayoutIneligibleReason> {
    use StageLayoutIneligibleReason as Reason;

    validate_view_spec(spec).map_err(|error| match error {
        ViewValidationError::DuplicateHostWidget { .. } => Reason::DuplicateHost,
        _ => Reason::InvalidView,
    })?;
    if spec.slot != ViewSlot::StageMain {
        return Err(Reason::InvalidView);
    }

    let mut transcript = false;
    let mut composer = false;
    let mut stack = vec![(&spec.root, false)];
    while let Some((node, hidden)) = stack.pop() {
        let hidden = hidden || node_when(node).is_some();
        match node {
            ViewNode::Row { children, .. } | ViewNode::Col { children, .. } => {
                stack.extend(children.iter().map(|child| (child, hidden)));
            }
            ViewNode::Split { first, second, .. } => {
                stack.push((first, hidden));
                stack.push((second, hidden));
            }
            ViewNode::Tabs { tabs, .. } => {
                stack.extend(tabs.iter().map(|tab| (&tab.content, true)));
            }
            ViewNode::Scroll { child, .. } | ViewNode::Disclosure { child, .. } => {
                stack.push((child, true));
            }
            ViewNode::List {
                item_template,
                empty,
                ..
            } => {
                stack.push((item_template, true));
                stack.extend(empty.as_deref().map(|child| (child, true)));
            }
            ViewNode::Host {
                widget: widget @ (HostWidget::Transcript | HostWidget::Composer),
                ..
            } => {
                if hidden {
                    return Err(Reason::HostHidden);
                }
                let seen = if *widget == HostWidget::Transcript {
                    &mut transcript
                } else {
                    &mut composer
                };
                *seen = true;
            }
            _ => {}
        }
    }
    if !transcript {
        return Err(Reason::MissingTranscript);
    }
    if !composer {
        return Err(Reason::MissingComposer);
    }
    Ok(())
}

fn validate_action(action: &ViewAction, budget: &EvalBudget) -> Result<(), ViewValidationError> {
    match action {
        ViewAction::SetLocal { key, value_expr } => {
            if key.trim().is_empty() || value_expr.trim().is_empty() {
                return Err(ViewValidationError::InvalidProperty {
                    message: "set_local requires non-empty key and value_expr".to_owned(),
                });
            }
            check_expr("action.value_expr", value_expr, budget)?;
        }
        ViewAction::ToggleLocal { key } => {
            if key.trim().is_empty() {
                return Err(ViewValidationError::InvalidProperty {
                    message: "toggle_local requires non-empty key".to_owned(),
                });
            }
        }
        ViewAction::Dispatch {
            action_id,
            input_expr,
        } => {
            if action_id.trim().is_empty() {
                return Err(ViewValidationError::InvalidProperty {
                    message: "dispatch requires non-empty action_id".to_owned(),
                });
            }
            check_opt_expr("action.input_expr", input_expr, budget)?;
        }
        ViewAction::Open { target_expr, .. } => {
            if target_expr.trim().is_empty() {
                return Err(ViewValidationError::InvalidProperty {
                    message: "open requires non-empty target_expr".to_owned(),
                });
            }
            check_expr("action.target_expr", target_expr, budget)?;
        }
        ViewAction::Copy { text_expr } => {
            if text_expr.trim().is_empty() {
                return Err(ViewValidationError::InvalidProperty {
                    message: "copy requires non-empty text_expr".to_owned(),
                });
            }
            check_expr("action.text_expr", text_expr, budget)?;
        }
    }
    Ok(())
}

/// Validates tree depth (`<= 16`), total node count (`<= 2000`), slot legality,
/// singleton host widgets, list nesting limits, and embedded expressions.
pub fn validate_view_spec(spec: &ViewSpec) -> Result<(), ViewValidationError> {
    if spec.version == 0 {
        return Err(ViewValidationError::InvalidProperty {
            message: "view version must be >= 1".to_owned(),
        });
    }
    match &spec.slot {
        ViewSlot::RenderNode { kind } if kind.trim().is_empty() => {
            return Err(ViewValidationError::InvalidSlot {
                message: "render.node requires a non-empty kind".to_owned(),
            });
        }
        ViewSlot::RenderTool { name } | ViewSlot::ToolCardActions { name }
            if name.trim().is_empty() =>
        {
            return Err(ViewValidationError::InvalidSlot {
                message: "tool slot requires a non-empty tool name".to_owned(),
            });
        }
        ViewSlot::RenderBlob { ext } if ext.trim().is_empty() => {
            return Err(ViewValidationError::InvalidSlot {
                message: "render.blob requires a non-empty extension".to_owned(),
            });
        }
        _ => {}
    }

    let expr_budget = EvalBudget::default();
    let slot_name = slot_label(&spec.slot);
    let mut stack: Vec<(&ViewNode, usize, bool)> = vec![(&spec.root, 1, false)];
    let mut node_count: usize = 0;
    let mut singleton_hosts = Vec::new();

    while let Some((node, depth, in_list)) = stack.pop() {
        if depth > MAX_VIEW_DEPTH {
            return Err(ViewValidationError::DepthExceeded {
                depth,
                max: MAX_VIEW_DEPTH,
            });
        }
        node_count = node_count.saturating_add(1);
        if node_count > MAX_VIEW_NODES {
            return Err(ViewValidationError::NodeLimitExceeded {
                count: node_count,
                max: MAX_VIEW_NODES,
            });
        }
        if let Some(when_expr) = node_when(node) {
            check_expr("when", when_expr, &expr_budget)?;
        }

        let inline_bar = spec.slot.is_inline_bar();
        match node {
            ViewNode::Row { children, .. } => {
                for child in children {
                    stack.push((child, depth + 1, in_list));
                }
            }
            ViewNode::Col { children, .. } => {
                if inline_bar {
                    return Err(ViewValidationError::DisallowedInSlot {
                        primitive: "col",
                        slot: slot_name,
                    });
                }
                for child in children {
                    stack.push((child, depth + 1, in_list));
                }
            }
            ViewNode::Split {
                ratio,
                first,
                second,
                ..
            } => {
                if inline_bar {
                    return Err(ViewValidationError::DisallowedInSlot {
                        primitive: "split",
                        slot: slot_name,
                    });
                }
                if let Some(r) = ratio
                    && (!r.is_finite() || *r <= 0.0 || *r >= 1.0)
                {
                    return Err(ViewValidationError::InvalidProperty {
                        message: "split ratio must be finite and strictly between 0 and 1"
                            .to_owned(),
                    });
                }
                stack.push((first, depth + 1, in_list));
                stack.push((second, depth + 1, in_list));
            }
            ViewNode::Tabs {
                bind_local, tabs, ..
            } => {
                if inline_bar {
                    return Err(ViewValidationError::DisallowedInSlot {
                        primitive: "tabs",
                        slot: slot_name,
                    });
                }
                if bind_local.trim().is_empty() || tabs.is_empty() {
                    return Err(ViewValidationError::InvalidProperty {
                        message: "tabs requires non-empty bind_local and at least one tab"
                            .to_owned(),
                    });
                }
                let mut seen = BTreeSet::new();
                for tab in tabs {
                    if tab.id.trim().is_empty() || !seen.insert(tab.id.as_str()) {
                        return Err(ViewValidationError::InvalidProperty {
                            message: "tab ids must be non-empty and unique".to_owned(),
                        });
                    }
                    check_template("tabs.label", &tab.label, &expr_budget)?;
                    stack.push((&tab.content, depth + 1, in_list));
                }
            }
            ViewNode::Scroll { child, .. } => {
                if inline_bar {
                    return Err(ViewValidationError::DisallowedInSlot {
                        primitive: "scroll",
                        slot: slot_name,
                    });
                }
                stack.push((child, depth + 1, in_list));
            }
            ViewNode::List {
                items_expr,
                item_template,
                empty,
                ..
            } => {
                if inline_bar {
                    return Err(ViewValidationError::DisallowedInSlot {
                        primitive: "list",
                        slot: slot_name,
                    });
                }
                if in_list {
                    return Err(ViewValidationError::DisallowedInList { primitive: "list" });
                }
                if items_expr.trim().is_empty() {
                    return Err(ViewValidationError::InvalidProperty {
                        message: "list requires non-empty items_expr".to_owned(),
                    });
                }
                check_expr("list.items_expr", items_expr, &expr_budget)?;
                stack.push((item_template, depth + 1, true));
                if let Some(empty_node) = empty {
                    stack.push((empty_node, depth + 1, true));
                }
            }
            ViewNode::Disclosure {
                bind_local,
                title,
                child,
                ..
            } => {
                if inline_bar {
                    return Err(ViewValidationError::DisallowedInSlot {
                        primitive: "disclosure",
                        slot: slot_name,
                    });
                }
                if bind_local.trim().is_empty() {
                    return Err(ViewValidationError::InvalidProperty {
                        message: "disclosure requires non-empty bind_local".to_owned(),
                    });
                }
                check_template("disclosure.title", title, &expr_budget)?;
                stack.push((child, depth + 1, in_list));
            }
            ViewNode::Text { value, .. } => {
                check_template("text.value", value, &expr_budget)?;
            }
            ViewNode::Badge { label, .. } => {
                check_template("badge.label", label, &expr_budget)?;
            }
            ViewNode::Icon { name, .. } => {
                if name.trim().is_empty() {
                    return Err(ViewValidationError::InvalidProperty {
                        message: "icon requires non-empty name".to_owned(),
                    });
                }
            }
            ViewNode::Button {
                label,
                action,
                disabled_expr,
                ..
            } => {
                check_template("button.label", label, &expr_budget)?;
                validate_action(action, &expr_budget)?;
                check_opt_expr("button.disabled_expr", disabled_expr, &expr_budget)?;
            }
            ViewNode::Toggle {
                label,
                bind_local,
                on_change,
                ..
            } => {
                if bind_local.trim().is_empty() {
                    return Err(ViewValidationError::InvalidProperty {
                        message: "toggle requires non-empty bind_local".to_owned(),
                    });
                }
                check_template("toggle.label", label, &expr_budget)?;
                if let Some(action) = on_change {
                    validate_action(action, &expr_budget)?;
                }
            }
            ViewNode::Input {
                bind_local,
                placeholder,
                on_submit,
                ..
            } => {
                if inline_bar {
                    return Err(ViewValidationError::DisallowedInSlot {
                        primitive: "input",
                        slot: slot_name,
                    });
                }
                if bind_local.trim().is_empty() {
                    return Err(ViewValidationError::InvalidProperty {
                        message: "input requires non-empty bind_local".to_owned(),
                    });
                }
                if let Some(ph) = placeholder {
                    check_template("input.placeholder", ph, &expr_budget)?;
                }
                if let Some(action) = on_submit {
                    validate_action(action, &expr_budget)?;
                }
            }
            ViewNode::Select {
                bind_local,
                options,
                on_change,
                ..
            } => {
                if inline_bar {
                    return Err(ViewValidationError::DisallowedInSlot {
                        primitive: "select",
                        slot: slot_name,
                    });
                }
                if bind_local.trim().is_empty() || options.is_empty() {
                    return Err(ViewValidationError::InvalidProperty {
                        message: "select requires non-empty bind_local and options".to_owned(),
                    });
                }
                for opt in options {
                    check_template("select.option.label", &opt.label, &expr_budget)?;
                }
                if let Some(action) = on_change {
                    validate_action(action, &expr_budget)?;
                }
            }
            ViewNode::Progress {
                value_expr,
                max_expr,
                label,
                ..
            } => {
                if value_expr.trim().is_empty() {
                    return Err(ViewValidationError::InvalidProperty {
                        message: "progress requires non-empty value_expr".to_owned(),
                    });
                }
                check_expr("progress.value_expr", value_expr, &expr_budget)?;
                check_opt_expr("progress.max_expr", max_expr, &expr_budget)?;
                if let Some(lbl) = label {
                    check_template("progress.label", lbl, &expr_budget)?;
                }
            }
            ViewNode::Markdown { .. } | ViewNode::Code { .. } | ViewNode::Diff { .. } => {
                if inline_bar {
                    let primitive = match node {
                        ViewNode::Markdown { .. } => "markdown",
                        ViewNode::Code { .. } => "code",
                        _ => "diff",
                    };
                    return Err(ViewValidationError::DisallowedInSlot {
                        primitive,
                        slot: slot_name,
                    });
                }
            }
            ViewNode::Image { asset_id, alt, .. } => {
                if inline_bar {
                    return Err(ViewValidationError::DisallowedInSlot {
                        primitive: "image",
                        slot: slot_name,
                    });
                }
                if asset_id.trim().is_empty() {
                    return Err(ViewValidationError::InvalidProperty {
                        message: "image requires non-empty asset_id".to_owned(),
                    });
                }
                if let Some(alt_text) = alt {
                    check_template("image.alt", alt_text, &expr_budget)?;
                }
            }
            ViewNode::Host { widget, .. } => match widget {
                HostWidget::Transcript
                | HostWidget::TreeNav
                | HostWidget::CompareTranscript
                | HostWidget::Composer => {
                    if in_list {
                        return Err(ViewValidationError::DisallowedInList { primitive: "host" });
                    }
                    if spec.slot != ViewSlot::StageMain {
                        return Err(ViewValidationError::DisallowedInSlot {
                            primitive: if *widget == HostWidget::Composer {
                                "host.composer"
                            } else {
                                "host"
                            },
                            slot: slot_name,
                        });
                    }
                    if singleton_hosts.contains(widget) {
                        return Err(ViewValidationError::DuplicateHostWidget { widget: *widget });
                    }
                    singleton_hosts.push(*widget);
                }
                HostWidget::ToolCardDefault if spec.slot == ViewSlot::StageMain => {
                    if in_list {
                        return Err(ViewValidationError::DisallowedInList { primitive: "host" });
                    }
                    if singleton_hosts.contains(widget) {
                        return Err(ViewValidationError::DuplicateHostWidget { widget: *widget });
                    }
                    singleton_hosts.push(*widget);
                }
                HostWidget::ToolCardDefault | HostWidget::ToolCardRawOutput => {
                    if !spec.slot.allows_tool_card_host() {
                        return Err(ViewValidationError::DisallowedInSlot {
                            primitive: "host.tool_card",
                            slot: slot_name,
                        });
                    }
                }
            },
            ViewNode::Surface {
                surface_id,
                entrypoint,
                ..
            } => {
                if in_list {
                    return Err(ViewValidationError::DisallowedInList {
                        primitive: "surface",
                    });
                }
                if !spec.slot.allows_surface() {
                    return Err(ViewValidationError::DisallowedInSlot {
                        primitive: "surface",
                        slot: slot_name,
                    });
                }
                if surface_id.trim().is_empty() || entrypoint.trim().is_empty() {
                    return Err(ViewValidationError::InvalidProperty {
                        message: "surface requires non-empty surface_id and entrypoint".to_owned(),
                    });
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn must<T, E: fmt::Display>(res: Result<T, E>) -> T {
        match res {
            Ok(val) => val,
            Err(err) => panic!("unexpected error: {err}"),
        }
    }

    fn text(value: &str) -> ViewNode {
        ViewNode::Text {
            value: value.to_owned(),
            tone: None,
            when: None,
        }
    }

    #[test]
    fn plugin_view_titles_reject_reserved_labels_and_require_text() {
        for label in [
            "Sessions",
            "Tree",
            "Chat",
            "Compare",
            "Inspector",
            "Default",
            "Focused transcript",
            "Split compare",
            "Workbench",
        ] {
            for spelling in [
                label.to_owned(),
                label.to_ascii_uppercase(),
                label.to_ascii_lowercase(),
            ] {
                assert!(reserved_title(&spelling), "{spelling}");
                assert_eq!(validate_view_title(&spelling), Err("reserved_title"));
            }
        }
        assert_eq!(validate_view_title("  Chat  "), Err("reserved_title"));
        assert_eq!(validate_view_title("  "), Err("empty_title"));
        assert_eq!(validate_view_title("Review tree"), Ok(()));
        let spec = serde_json::json!({
            "slot": {"slot": "sidebar_right"},
            "root": {"kind": "text", "value": "Review"}
        });
        assert!(
            serde_json::from_value::<PluginView>(serde_json::json!({
                "id": "review",
                "spec": spec.clone()
            }))
            .is_err()
        );
        let wire = serde_json::json!({"id": "review", "title": "Review", "spec": spec});
        let view: PluginView = must(serde_json::from_value(wire));
        assert_eq!(view.title, "Review");
        assert_eq!(
            view,
            must(serde_json::from_value(must(serde_json::to_value(&view))))
        );
    }

    #[test]
    fn stage_layout_requires_one_visible_transcript_and_composer() {
        use StageLayoutIneligibleReason as Reason;
        use serde_json::json;

        for widget in ["transcript", "composer"] {
            let host = json!({"kind": "host", "widget": widget});
            let other = json!({
                "kind": "host",
                "widget": if widget == "composer" { "transcript" } else { "composer" }
            });
            let text = json!({"kind": "text", "value": "Review"});
            let cases = [
                (json!({"kind": "row", "children": [host.clone()]}), Ok(())),
                (
                    json!({"kind": "host", "widget": widget, "when": "true"}),
                    Err(Reason::HostHidden),
                ),
                (
                    json!({"kind": "col", "when": "true", "children": [host.clone()]}),
                    Err(Reason::HostHidden),
                ),
                (
                    json!({"kind": "split", "direction": "vertical", "when": "true", "first":
                    {"kind": "row", "children": [host.clone()]}, "second": text.clone()}),
                    Err(Reason::HostHidden),
                ),
                (
                    json!({"kind": "scroll", "child": host.clone()}),
                    Err(Reason::HostHidden),
                ),
                (
                    json!({"kind": "tabs", "bind_local": "tab",
                    "tabs": [{"id": "chat", "label": "Chat", "content":
                      {"kind": "row", "children": [host.clone()]}}]}),
                    Err(Reason::HostHidden),
                ),
                (
                    json!({"kind": "disclosure", "bind_local": "open", "title": "Chat",
                    "default_open": true, "child": host.clone()}),
                    Err(Reason::HostHidden),
                ),
                (
                    json!({"kind": "list", "items_expr": "$doc.items", "item_template": host.clone()}),
                    Err(Reason::InvalidView),
                ),
                (
                    json!({"kind": "list", "items_expr": "$doc.items", "item_template": text.clone(), "empty": host.clone()}),
                    Err(Reason::InvalidView),
                ),
                (
                    json!({"kind": "row", "children": [host.clone(), host]}),
                    Err(Reason::DuplicateHost),
                ),
                (
                    text,
                    Err(if widget == "composer" {
                        Reason::MissingComposer
                    } else {
                        Reason::MissingTranscript
                    }),
                ),
            ];

            for (pane, expected) in cases {
                let spec = must(serde_json::from_value::<ViewSpec>(json!({
                    "slot": {"slot": "stage_main"},
                    "root": {"kind": "col", "children": [other.clone(), pane]}
                })));
                assert_eq!(
                    validate_stage_layout(&spec),
                    expected,
                    "{widget}: {:?}",
                    spec.root
                );
            }
        }

        let spec = must(serde_json::from_value::<ViewSpec>(json!({
            "slot": {"slot": "stage_main"},
            "root": {"kind": "col", "when": "true", "children": [
                {"kind": "host", "widget": "transcript"},
                {"kind": "host", "widget": "composer"}]}
        })));
        assert_eq!(validate_view_spec(&spec), Ok(()));
        assert_eq!(validate_stage_layout(&spec), Err(Reason::HostHidden));
    }

    #[test]
    fn stage_layout_rejects_a_tree_that_exceeds_the_view_depth_limit() {
        use serde_json::json;

        let mut root = json!({"kind": "col", "children": [
            {"kind": "host", "widget": "transcript"},
            {"kind": "host", "widget": "composer"}
        ]});
        for _ in 0..MAX_VIEW_DEPTH {
            root = json!({"kind": "col", "children": [root]});
        }
        let spec = must(serde_json::from_value::<ViewSpec>(json!({
            "slot": {"slot": "stage_main"},
            "root": root
        })));
        assert_eq!(
            validate_stage_layout(&spec),
            Err(StageLayoutIneligibleReason::InvalidView)
        );
    }

    #[test]
    fn stage_inspector_and_compare_are_singletons_outside_lists() {
        use serde_json::json;

        for (wire, widget) in [
            ("tool_card_default", HostWidget::ToolCardDefault),
            ("compare_transcript", HostWidget::CompareTranscript),
        ] {
            let host = json!({"kind": "host", "widget": wire});
            let list =
                json!({"kind": "list", "items_expr": "$doc.items", "item_template": host.clone()});
            let cases = [
                (host.clone(), Ok(())),
                (
                    json!({"kind": "col", "children": [host.clone(), host]}),
                    Err(ViewValidationError::DuplicateHostWidget { widget }),
                ),
                (
                    list,
                    Err(ViewValidationError::DisallowedInList { primitive: "host" }),
                ),
            ];
            for (root, expected) in cases {
                let spec = must(serde_json::from_value::<ViewSpec>(json!({
                    "slot": {"slot": "stage_main"}, "root": root
                })));
                assert_eq!(validate_view_spec(&spec), expected);
            }
        }

        let compare_in_sidebar = must(serde_json::from_value::<ViewSpec>(json!({
            "slot": {"slot": "sidebar_left"},
            "root": {"kind": "host", "widget": "compare_transcript"}
        })));
        assert!(matches!(
            validate_view_spec(&compare_in_sidebar),
            Err(ViewValidationError::DisallowedInSlot { .. })
        ));

        let repeated_tool_card = must(serde_json::from_value::<ViewSpec>(json!({
            "slot": {"slot": "render_tool", "name": "read"},
            "root": {"kind": "list", "items_expr": "$doc.items",
                "item_template": {"kind": "host", "widget": "tool_card_default"},
                "empty": {"kind": "host", "widget": "tool_card_default"}}
        })));
        assert_eq!(validate_view_spec(&repeated_tool_card), Ok(()));
    }

    #[test]
    fn all_primitives_and_actions_validate_and_roundtrip() {
        let mut local = BTreeMap::new();
        local.insert("tab".to_owned(), json!("summary"));
        local.insert("open".to_owned(), json!(true));
        local.insert("only_failed".to_owned(), json!(false));
        local.insert("query".to_owned(), json!(""));
        local.insert("sort".to_owned(), json!("asc"));

        let spec = ViewSpec {
            version: 1,
            slot: ViewSlot::StageMain,
            local,
            root: ViewNode::Split {
                direction: SplitDirection::Horizontal,
                ratio: Some(0.65),
                first: Box::new(ViewNode::Col {
                    gap: Some(8),
                    align: Some(Align::Stretch),
                    when: None,
                    children: vec![
                        ViewNode::Host {
                            widget: HostWidget::Transcript,
                            when: None,
                        },
                        ViewNode::Host {
                            widget: HostWidget::Composer,
                            when: None,
                        },
                    ],
                }),
                second: Box::new(ViewNode::Tabs {
                    bind_local: "tab".to_owned(),
                    when: None,
                    tabs: vec![
                        TabItem {
                            id: "summary".to_owned(),
                            label: "Summary".to_owned(),
                            content: ViewNode::Scroll {
                                max_height: Some(600),
                                when: None,
                                child: Box::new(ViewNode::Col {
                                    gap: Some(6),
                                    align: None,
                                    when: None,
                                    children: vec![
                                        ViewNode::Row {
                                            gap: Some(4),
                                            align: Some(Align::Center),
                                            when: None,
                                            children: vec![
                                                ViewNode::Icon {
                                                    name: "check".to_owned(),
                                                    tone: Some(Tone::Success),
                                                    when: None,
                                                },
                                                ViewNode::Badge {
                                                    label: "PASS".to_owned(),
                                                    tone: Some(Tone::Success),
                                                    when: None,
                                                },
                                                ViewNode::Progress {
                                                    value_expr: "$doc.passed".to_owned(),
                                                    max_expr: Some("$doc.total".to_owned()),
                                                    label: Some("Suite".to_owned()),
                                                    when: None,
                                                },
                                            ],
                                        },
                                        ViewNode::Row {
                                            gap: Some(4),
                                            align: None,
                                            when: None,
                                            children: vec![
                                                ViewNode::Toggle {
                                                    label: "Failed only".to_owned(),
                                                    bind_local: "only_failed".to_owned(),
                                                    on_change: Some(ViewAction::ToggleLocal {
                                                        key: "only_failed".to_owned(),
                                                    }),
                                                    when: None,
                                                },
                                                ViewNode::Input {
                                                    bind_local: "query".to_owned(),
                                                    placeholder: Some("Filter".to_owned()),
                                                    on_submit: Some(ViewAction::SetLocal {
                                                        key: "tab".to_owned(),
                                                        value_expr: "\"cases\"".to_owned(),
                                                    }),
                                                    when: None,
                                                },
                                                ViewNode::Select {
                                                    bind_local: "sort".to_owned(),
                                                    options: vec![
                                                        SelectOption {
                                                            value: "asc".to_owned(),
                                                            label: "Asc".to_owned(),
                                                        },
                                                        SelectOption {
                                                            value: "desc".to_owned(),
                                                            label: "Desc".to_owned(),
                                                        },
                                                    ],
                                                    on_change: None,
                                                    when: None,
                                                },
                                                ViewNode::Button {
                                                    label: "Rerun".to_owned(),
                                                    action: ViewAction::Dispatch {
                                                        action_id: "rerun".to_owned(),
                                                        input_expr: None,
                                                    },
                                                    disabled_expr: None,
                                                    tone: Some(Tone::Accent),
                                                    when: None,
                                                },
                                                ViewNode::Button {
                                                    label: "Open log".to_owned(),
                                                    action: ViewAction::Open {
                                                        target_kind: OpenTarget::File,
                                                        target_expr: "$doc.log_path".to_owned(),
                                                    },
                                                    disabled_expr: None,
                                                    tone: None,
                                                    when: None,
                                                },
                                                ViewNode::Button {
                                                    label: "Copy".to_owned(),
                                                    action: ViewAction::Copy {
                                                        text_expr: "$doc.summary".to_owned(),
                                                    },
                                                    disabled_expr: None,
                                                    tone: None,
                                                    when: None,
                                                },
                                            ],
                                        },
                                        ViewNode::Disclosure {
                                            bind_local: "open".to_owned(),
                                            title: "Details".to_owned(),
                                            default_open: true,
                                            when: None,
                                            child: Box::new(ViewNode::List {
                                                items_expr: "$doc.cases".to_owned(),
                                                item_template: Box::new(text("${$item.name}")),
                                                empty: Some(Box::new(text("No cases"))),
                                                when: None,
                                            }),
                                        },
                                        ViewNode::Markdown {
                                            content: "**ok**".to_owned(),
                                            when: None,
                                        },
                                        ViewNode::Code {
                                            content: "fn main() {}".to_owned(),
                                            language: Some("rust".to_owned()),
                                            when: None,
                                        },
                                        ViewNode::Diff {
                                            before: "a\n".to_owned(),
                                            after: "b\n".to_owned(),
                                            path: Some("src/lib.rs".to_owned()),
                                            when: None,
                                        },
                                        ViewNode::Image {
                                            asset_id: "blob-1".to_owned(),
                                            alt: Some("shot".to_owned()),
                                            max_width: Some(320),
                                            max_height: Some(240),
                                            when: None,
                                        },
                                        ViewNode::Host {
                                            widget: HostWidget::ToolCardDefault,
                                            when: None,
                                        },
                                    ],
                                }),
                            },
                        },
                        TabItem {
                            id: "canvas".to_owned(),
                            label: "Canvas".to_owned(),
                            content: ViewNode::Surface {
                                surface_id: "openpencil".to_owned(),
                                entrypoint: "index.html".to_owned(),
                                height: Some(480),
                                when: None,
                            },
                        },
                    ],
                }),
                when: None,
            },
        };

        must(validate_view_spec(&spec));
        let json = must(serde_json::to_string(&spec));
        let back: ViewSpec = must(serde_json::from_str(&json));
        assert_eq!(spec, back);
    }

    #[test]
    fn rejects_excessive_depth_and_node_count() {
        let mut node = text("leaf");
        for _ in 1..MAX_VIEW_DEPTH {
            node = ViewNode::Scroll {
                child: Box::new(node),
                max_height: None,
                when: None,
            };
        }
        let at_limit = ViewSpec {
            version: 1,
            slot: ViewSlot::SidebarRight,
            local: BTreeMap::new(),
            root: node.clone(),
        };
        assert_eq!(validate_view_spec(&at_limit), Ok(()));

        let too_deep = ViewSpec {
            version: 1,
            slot: ViewSlot::SidebarRight,
            local: BTreeMap::new(),
            root: ViewNode::Scroll {
                child: Box::new(node),
                max_height: None,
                when: None,
            },
        };
        assert_eq!(
            validate_view_spec(&too_deep),
            Err(ViewValidationError::DepthExceeded {
                depth: MAX_VIEW_DEPTH + 1,
                max: MAX_VIEW_DEPTH,
            })
        );

        let exact_children = vec![text("x"); MAX_VIEW_NODES - 1];
        let at_node_limit = ViewSpec {
            version: 1,
            slot: ViewSlot::PanelBottom,
            local: BTreeMap::new(),
            root: ViewNode::Col {
                children: exact_children,
                gap: None,
                align: None,
                when: None,
            },
        };
        assert_eq!(validate_view_spec(&at_node_limit), Ok(()));

        let too_many_children = vec![text("x"); MAX_VIEW_NODES];
        let over_node_limit = ViewSpec {
            version: 1,
            slot: ViewSlot::PanelBottom,
            local: BTreeMap::new(),
            root: ViewNode::Col {
                children: too_many_children,
                gap: None,
                align: None,
                when: None,
            },
        };
        assert_eq!(
            validate_view_spec(&over_node_limit),
            Err(ViewValidationError::NodeLimitExceeded {
                count: MAX_VIEW_NODES + 1,
                max: MAX_VIEW_NODES,
            })
        );
    }

    #[test]
    fn enforces_slot_legality_and_single_composer() {
        let composer_in_sidebar = ViewSpec {
            version: 1,
            slot: ViewSlot::SidebarLeft,
            local: BTreeMap::new(),
            root: ViewNode::Host {
                widget: HostWidget::Composer,
                when: None,
            },
        };
        assert!(matches!(
            validate_view_spec(&composer_in_sidebar),
            Err(ViewValidationError::DisallowedInSlot { .. })
        ));

        let duplicate_composer = ViewSpec {
            version: 1,
            slot: ViewSlot::StageMain,
            local: BTreeMap::new(),
            root: ViewNode::Col {
                children: vec![
                    ViewNode::Host {
                        widget: HostWidget::Composer,
                        when: None,
                    },
                    ViewNode::Host {
                        widget: HostWidget::Composer,
                        when: None,
                    },
                ],
                gap: None,
                align: None,
                when: None,
            },
        };
        assert_eq!(
            validate_view_spec(&duplicate_composer),
            Err(ViewValidationError::DuplicateHostWidget {
                widget: HostWidget::Composer,
            })
        );

        let surface_in_statusbar = ViewSpec {
            version: 1,
            slot: ViewSlot::StatusbarItems,
            local: BTreeMap::new(),
            root: ViewNode::Surface {
                surface_id: "x".to_owned(),
                entrypoint: "x.html".to_owned(),
                height: None,
                when: None,
            },
        };
        assert!(matches!(
            validate_view_spec(&surface_in_statusbar),
            Err(ViewValidationError::DisallowedInSlot { .. })
        ));

        for singleton in [HostWidget::Transcript, HostWidget::TreeNav] {
            let dup = ViewSpec {
                version: 1,
                slot: ViewSlot::StageMain,
                local: BTreeMap::new(),
                root: ViewNode::Col {
                    children: vec![
                        ViewNode::Host {
                            widget: singleton,
                            when: None,
                        },
                        ViewNode::Host {
                            widget: singleton,
                            when: None,
                        },
                    ],
                    gap: None,
                    align: None,
                    when: None,
                },
            };
            assert_eq!(
                validate_view_spec(&dup),
                Err(ViewValidationError::DuplicateHostWidget { widget: singleton })
            );
        }
    }

    #[test]
    fn rejects_disallowed_list_children_and_invalid_expressions() {
        let nested_list = ViewSpec {
            version: 1,
            slot: ViewSlot::PanelBottom,
            local: BTreeMap::new(),
            root: ViewNode::List {
                items_expr: "$doc.items".to_owned(),
                item_template: Box::new(ViewNode::List {
                    items_expr: "$item.sub".to_owned(),
                    item_template: Box::new(text("x")),
                    empty: None,
                    when: None,
                }),
                empty: None,
                when: None,
            },
        };
        assert_eq!(
            validate_view_spec(&nested_list),
            Err(ViewValidationError::DisallowedInList { primitive: "list" })
        );

        let surface_in_list_empty = ViewSpec {
            version: 1,
            slot: ViewSlot::PanelBottom,
            local: BTreeMap::new(),
            root: ViewNode::List {
                items_expr: "$doc.items".to_owned(),
                item_template: Box::new(text("ok")),
                empty: Some(Box::new(ViewNode::Surface {
                    surface_id: "c".to_owned(),
                    entrypoint: "c.html".to_owned(),
                    height: None,
                    when: None,
                })),
                when: None,
            },
        };
        assert_eq!(
            validate_view_spec(&surface_in_list_empty),
            Err(ViewValidationError::DisallowedInList {
                primitive: "surface"
            })
        );

        let host_in_list = ViewSpec {
            version: 1,
            slot: ViewSlot::StageMain,
            local: BTreeMap::new(),
            root: ViewNode::List {
                items_expr: "$doc.items".to_owned(),
                item_template: Box::new(ViewNode::Host {
                    widget: HostWidget::Transcript,
                    when: None,
                }),
                empty: None,
                when: None,
            },
        };
        assert_eq!(
            validate_view_spec(&host_in_list),
            Err(ViewValidationError::DisallowedInList { primitive: "host" })
        );

        let bad_when = ViewSpec {
            version: 1,
            slot: ViewSlot::SidebarLeft,
            local: BTreeMap::new(),
            root: ViewNode::Text {
                value: "hi".to_owned(),
                tone: None,
                when: Some("$doc.ok ==".to_owned()),
            },
        };
        assert!(matches!(
            validate_view_spec(&bad_when),
            Err(ViewValidationError::InvalidExpression { field: "when", .. })
        ));

        let bad_template = ViewSpec {
            version: 1,
            slot: ViewSlot::SidebarLeft,
            local: BTreeMap::new(),
            root: text("hello ${$unknown.x}"),
        };
        assert!(matches!(
            validate_view_spec(&bad_template),
            Err(ViewValidationError::InvalidExpression {
                field: "text.value",
                ..
            })
        ));
    }
}
