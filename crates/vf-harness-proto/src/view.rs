//! The declarative page protocol. Manifests are checked before a page is published.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::expr::{EvalBudget, EvalContext, TemplateSegment, eval_parsed, parse_expr, parse_template};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewKind {
    #[default]
    Spec,
    Canvas,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PluginView {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub kind: ViewKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub param: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub data: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec: Option<ViewSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entrypoint: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewSpec {
    #[serde(default, skip_serializing_if = "ViewLayout::is_default")]
    pub layout: ViewLayout,
    pub sections: Vec<ViewNode>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sidebar: Vec<ViewNode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub footer: Option<ViewFooter>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ViewLayout {
    #[default]
    Default,
    StageRightInspector {
        #[serde(default = "fixed_u16::<400>")]
        default_width: u16,
        #[serde(default = "fixed_u16::<360>")]
        min_width: u16,
        #[serde(default = "fixed_u16::<480>")]
        max_width: u16,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stage_drawer: Option<Box<ViewNode>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stage_drawer_key: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stage_drawer_on_dismiss: Option<ViewAction>,
    },
    ThreePane {
        #[serde(default = "fixed_u16::<200>")]
        nav_width: u16,
        #[serde(default = "fixed_u16::<340>")]
        list_width: u16,
    },
}

fn fixed_u16<const N: u16>() -> u16 { N }

impl ViewLayout {
    fn is_default(&self) -> bool { matches!(self, Self::Default) }
}


#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CollectionQuerySpec {
    pub tool: String,
    pub args: Option<String>,
    #[serde(default = "fixed_u16::<50>")]
    pub limit: u16,
    #[serde(default)]
    pub row_height: CollectionRowHeight,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollectionRowHeight {
    Compact,
    #[default]
    Standard,
    Media,
}

impl CollectionRowHeight {
    pub fn pixels(self) -> f32 {
        match self { Self::Compact => 32.0, Self::Standard => 44.0, Self::Media => 64.0 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewFooter {
    pub summary: String,
    pub detail: Option<FooterDetail>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub detail_items: Vec<ViewFooterSegment>,
    pub issue_action: Option<Box<ViewNode>>,
    pub primary: Box<ViewNode>,
    #[serde(default)]
    pub secondary: Vec<ViewNode>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewFooterSegment {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<ViewAction>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tone: Option<NoticeTone>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FooterDetail {
    Text(String),
    Segments(Vec<String>),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SectionEmphasis {
    #[default]
    Group,
    Title,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceStyle {
    #[default]
    Plain,
    Card,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ButtonVariant {
    #[default]
    Secondary,
    Primary,
    Ghost,
}

/// How a closed picker looks: a dropdown that shows the choice, or a compact text button such as `+ Add`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PickerTrigger {
    #[default]
    Dropdown,
    Button,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoticeTone {
    Info,
    Warning,
    Error,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewNotice {
    pub tone: NoticeTone,
    pub text: String,
    pub detail: Option<String>,
    #[serde(default)]
    pub actions: Vec<ViewNode>,
    pub when: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItemStatus {
    Busy,
    Attention,
    Failed,
    Inactive,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(remote = "Self", tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ListLayout {
    #[default]
    Rows,
    Tiles,
    HeroTiles,
    HorizontalStrip { #[serde(default = "fixed_u16::<72>")] height_px: u16 },
    JustifiedRows { #[serde(default = "fixed_u16::<180>")] target_height_px: u16 },
}

impl Serialize for ListLayout {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Rows => serializer.serialize_str("rows"),
            Self::Tiles => serializer.serialize_str("tiles"),
            Self::HeroTiles => serializer.serialize_str("hero_tiles"),
            _ => Self::serialize(self, serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ListLayout {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = match Value::deserialize(deserializer)? {
            Value::String(kind) => serde_json::json!({"kind":kind}),
            value => value,
        };
        Self::deserialize(value).map_err(serde::de::Error::custom)
    }
}

impl ListLayout {
    pub fn is_tiles(self) -> bool { matches!(self, Self::Tiles | Self::HeroTiles) }
    pub fn is_media(self) -> bool { matches!(self, Self::HorizontalStrip { .. } | Self::JustifiedRows { .. }) }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageMode {
    #[default]
    Images,
    Samples,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AspectBoxSpec {
    pub width_expr: String,
    pub height_expr: String,
    pub boxes_expr: String,
    pub on_select: Option<ViewAction>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum OpenTarget {
    File { path: String },
    Node {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        branch: Option<String>,
    },
    Viewer {
        hashes: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        labels: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        index: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        compare: bool,
    },
    Blob { hash: String },
    Url { href: String },
    Page { id: String, param: Option<String> },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ViewAction {
    Invoke {
        tool: String,
        args: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        then_open: Option<OpenTarget>,
    },
    Run { tool: String, args: RunArgs, summary: String },
    SetLocal {
        key: String,
        value: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scroll_to: Option<String>,
    },
    Open { target: OpenTarget },
    ScrollTo { target: String },
    Compose {
        text: String,
        /// An expression for images from this page's receipts to attach to the draft.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        attachments: Option<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RunArgs {
    Object(serde_json::Map<String, Value>),
    Expression(String),
}

impl ViewAction {
    pub fn is_invoke(&self) -> bool {
        matches!(self, Self::Invoke { .. })
    }

    pub fn opens_url(&self) -> bool {
        matches!(self, Self::Open { target: OpenTarget::Url { .. } })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoiceOption {
    pub value: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub badge: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewActionItem {
    pub label: String,
    pub action: ViewAction,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disabled: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub when: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TagMode {
    Toggle,
    Removable,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewUndo {
    pub label: String,
    pub tool: String,
    pub args: serde_json::Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ViewNode {
    Section {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        anchor_id: Option<String>,
        title: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        summary: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary_segments: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        modified: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        when: Option<String>,
        #[serde(default)]
        collapsible: bool,
        #[serde(default = "section_open", skip_serializing_if = "is_true")]
        open: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lead: Option<Box<ViewNode>>,
        #[serde(default, skip_serializing_if = "is_default")]
        emphasis: SectionEmphasis,
        #[serde(default, skip_serializing_if = "is_default")]
        surface: SurfaceStyle,
        #[serde(default)]
        actions: Vec<ViewNode>,
        #[serde(default)]
        children: Vec<ViewNode>,
    },
    List {
        #[serde(default, skip_serializing_if = "String::is_empty")]
        source: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        query: Option<CollectionQuerySpec>,
        #[serde(default, skip_serializing_if = "is_default")]
        collapsible_groups: bool,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        selection_bar: Vec<ViewNode>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expanded_key: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        expanded_body: Vec<ViewNode>,
        #[serde(skip_serializing_if = "Option::is_none")]
        key: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        empty: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        group_by: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        group_meta: Option<String>,
        #[serde(default, skip_serializing_if = "is_default")]
        surface: SurfaceStyle,
        #[serde(default)]
        layout: ListLayout,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        selection_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        template: Option<Box<ViewNode>>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        templates: Vec<ViewNode>,
    },
    Item {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        anchor_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        muted: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        locked: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        origin: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        status_text: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        menu_actions: Vec<ViewActionItem>,
        #[serde(skip_serializing_if = "Option::is_none")]
        notice: Option<ViewNotice>,
        title: String,
        subtitle: Option<String>,
        image: Option<String>,
        status: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        leading: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        value: Option<String>,
        progress: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        progress_text: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        selected: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        aspect: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        modified: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        on_reset: Option<ViewAction>,
        action: Option<ViewAction>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        actions: Vec<ViewNode>,
        #[serde(skip_serializing_if = "Option::is_none")]
        when: Option<String>,
    },
    Field {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        anchor_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        muted: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        locked: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        origin: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        status_text: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        menu_actions: Vec<ViewActionItem>,
        label: String,
        control: Box<ViewNode>,
        #[serde(skip_serializing_if = "Option::is_none")]
        notice: Option<ViewNotice>,
        #[serde(skip_serializing_if = "Option::is_none")]
        modified: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        on_reset: Option<ViewAction>,
        #[serde(skip_serializing_if = "Option::is_none")]
        indent: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        when: Option<String>,
    },
    Notice(ViewNotice),
    Text {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_lines: Option<u16>,
        value: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        label: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        when: Option<String>,
    },
    SegmentedText {
        segments: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_lines: Option<u16>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        when: Option<String>,
    },
    Picker {
        selected_label: String,
        query: CollectionQuerySpec,
        on_select: ViewAction,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        selected_summary: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        master_groups: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        preview: Vec<ViewNode>,
        #[serde(default, skip_serializing_if = "is_default")]
        multiple: bool,
        #[serde(default, skip_serializing_if = "is_default")]
        trigger: PickerTrigger,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        when: Option<String>,
    },
    Stage {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        anchor_id: Option<String>,
        images_expr: String,
        selection_list: Option<String>,
        #[serde(default)]
        mode: StageMode,
        overlay: Option<AspectBoxSpec>,
        on_select: Option<ViewAction>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        on_prev: Option<ViewAction>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        on_next: Option<ViewAction>,
        when: Option<String>,
    },
    AspectBox {
        width_expr: String,
        height_expr: String,
        boxes_expr: String,
        on_select: Option<ViewAction>,
        when: Option<String>,
    },
    Caption {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        previous_value: Option<String>,
        label: String,
        value: String,
        badge: Option<String>,
        action: Option<ViewAction>,
        indent: Option<String>,
        when: Option<String>,
    },
    Image {
        src: String,
        aspect: Option<String>,
    },
    Toggle {
        value: String,
        on_change: ViewAction,
    },
    Choice {
        value: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        options: Vec<ChoiceOption>,
        #[serde(skip_serializing_if = "Option::is_none")]
        options_source: Option<String>,
        #[serde(default)]
        multiple: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        placeholder: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        clearable: bool,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        footer_actions: Vec<ViewNode>,
        on_change: ViewAction,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        when: Option<String>,
    },
    TagGroup {
        mode: TagMode,
        value: String,
        options_source: String,
        on_change: ViewAction,
        #[serde(skip_serializing_if = "Option::is_none")]
        group_action: Option<ViewActionItem>,
        #[serde(skip_serializing_if = "Option::is_none")]
        add_action: Option<ViewActionItem>,
        #[serde(skip_serializing_if = "Option::is_none")]
        when: Option<String>,
    },
    Number {
        #[serde(skip_serializing_if = "Option::is_none")]
        marks: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        inline: bool,
        value: String,
        min: Option<f64>,
        max: Option<f64>,
        step: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        unit: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        placeholder: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        clearable: bool,
        on_change: ViewAction,
    },
    Input {
        value: String,
        placeholder: Option<String>,
        #[serde(default)]
        multiline: bool,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        mono: bool,
        on_submit: ViewAction,
        #[serde(skip_serializing_if = "Option::is_none")]
        on_change: Option<ViewAction>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        when: Option<String>,
    },
    Button {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        menu_actions: Vec<ViewActionItem>,
        label: String,
        #[serde(default)]
        primary: bool,
        #[serde(default, skip_serializing_if = "is_default")]
        variant: ButtonVariant,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        icon: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        disabled: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        selected: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        action: Option<ViewAction>,
        #[serde(skip_serializing_if = "Option::is_none")]
        when: Option<String>,
    },
}

fn section_open() -> bool { true }
fn is_true(value: &bool) -> bool { *value }
fn is_default<T: Default + PartialEq>(value: &T) -> bool { *value == T::default() }

impl ViewNode {
    pub fn anchor_id(&self) -> Option<&str> {
        match self {
            Self::Section { anchor_id, .. } | Self::Field { anchor_id, .. } | Self::Item { anchor_id, .. }
            | Self::Stage { anchor_id, .. } => anchor_id.as_deref(),
            _ => None,
        }
    }

    pub fn when(&self) -> Option<&str> {
        match self {
            Self::Section { when, .. } | Self::Item { when, .. } | Self::Field { when, .. }
            | Self::Stage { when, .. } | Self::AspectBox { when, .. } | Self::Text { when, .. } | Self::SegmentedText { when, .. } | Self::Picker { when, .. } | Self::Caption { when, .. } | Self::Button { when, .. }
            | Self::Input { when, .. } | Self::Choice { when, .. } | Self::TagGroup { when, .. } => when.as_deref(),
            Self::Notice(notice) => notice.when.as_deref(),
            _ => None,
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            Self::Section { .. } => "section",
            Self::List { .. } => "list",
            Self::Item { .. } => "item",
            Self::Field { .. } => "field",
            Self::Notice(_) => "notice",
            Self::Text { .. } => "text",
            Self::SegmentedText { .. } => "segmented_text",
            Self::Picker { .. } => "picker",
            Self::Stage { .. } => "stage",
            Self::AspectBox { .. } => "aspect_box",
            Self::Caption { .. } => "caption",
            Self::Image { .. } => "image",
            Self::Toggle { .. } => "toggle",
            Self::Choice { .. } => "choice",
            Self::Number { .. } => "number",
            Self::TagGroup { .. } => "tag_group",
            Self::Input { .. } => "input",
            Self::Button { .. } => "button",
        }
    }
}

#[derive(Debug)]
pub struct ViewValidationError {
    pub pointer: String,
    message: String,
}

impl fmt::Display for ViewValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

type Check = Result<(), ViewValidationError>;

fn invalid(pointer: &str, message: impl ToString) -> ViewValidationError {
    ViewValidationError { pointer: pointer.to_owned(), message: message.to_string() }
}

pub fn validate_view_spec(spec: &ViewSpec) -> Check {
    check_view_tools(spec, |_| false, |_| true, |_| true)
}

pub fn check_view_tools(spec: &ViewSpec, costly: impl Fn(&str) -> bool,
    runnable: impl Fn(&str) -> bool, readable: impl Fn(&str) -> bool) -> Check {
    let tools = |name: &str| (costly(name), runnable(name), readable(name));
    if spec.sections.is_empty() {
        return Err(invalid("/sections", "expected at least one section"));
    }
    let mut counts = (0, false);
    if let ViewLayout::StageRightInspector { min_width, default_width, max_width, stage_drawer, stage_drawer_key, stage_drawer_on_dismiss } = &spec.layout {
        if !(360..=480).contains(min_width) || !(360..=480).contains(max_width)
            || !(*min_width..=*max_width).contains(default_width)
        {
            return Err(invalid("/layout", "expected ordered inspector widths between 360 and 480"));
        }
        if let Some(key) = stage_drawer_key {
            parse_expr(key, &EvalBudget::default()).map_err(|err| invalid("/layout/stage_drawer_key", err))?;
        }
        if let Some(action) = stage_drawer_on_dismiss {
            check_action(action, "/layout/stage_drawer_on_dismiss", &tools)?;
        }
        if let Some(drawer) = stage_drawer {
            if stage_drawer_on_dismiss.is_none() {
                return Err(invalid("/layout/stage_drawer_on_dismiss", "required with a stage drawer"));
            }
            check_node(drawer, "/layout/stage_drawer", &["section"], 1, &mut counts, &tools)?;
        }
    }
    for (i, section) in spec.sections.iter().enumerate() {
        check_node(section, &format!("/sections/{i}"), &["section"], 1, &mut counts, &tools)?;
    }
    for (i, node) in spec.sidebar.iter().enumerate() {
        check_node(node, &format!("/sidebar/{i}"),
            &["section", "list", "item", "field", "image", "stage", "aspect_box", "input", "picker", "notice", "text", "segmented_text", "caption", "tag_group"],
            1, &mut counts, &tools)?;
    }
    if let Some(footer) = &spec.footer {
        check_text(Some(&footer.summary), "/footer/summary")?;
        match &footer.detail {
            Some(FooterDetail::Text(text)) => check_text(Some(text), "/footer/detail")?,
            Some(FooterDetail::Segments(segments)) => {
                if !(1..=4).contains(&segments.len()) {
                    return Err(invalid("/footer/detail", "expected one to four detail segments"));
                }
                for (i, segment) in segments.iter().enumerate() {
                    check_text(Some(segment), &format!("/footer/detail/{i}"))?;
                }
            }
            None => {}
        }
        if footer.detail_items.len() > 6 {
            return Err(invalid("/footer/detail_items", "expected at most six detail segments"));
        }
        for (i, segment) in footer.detail_items.iter().enumerate() {
            let path = format!("/footer/detail_items/{i}");
            check_text(Some(&segment.text), &format!("{path}/text"))?;
            if let Some(action) = &segment.action {
                if matches!(action, ViewAction::Run { .. }) {
                    return Err(invalid(&format!("{path}/action"), "run requires an explicit button or item click"));
                }
                check_action(action, &format!("{path}/action"), &tools)?;
            }
        }
        for (field, control) in [("primary", Some(footer.primary.as_ref())),
            ("issue_action", footer.issue_action.as_deref())]
        {
            if let Some(control) = control {
                check_node(control, &format!("/footer/{field}"), &["button"], 1, &mut counts, &tools)?;
            }
        }
        check_controls(&footer.secondary, "/footer/secondary", &["button", "choice"], 1, &mut counts, &tools)?;
    }
    Ok(())
}

const MAX_VIEW_DEPTH: usize = 6;

fn check_text(value: Option<&str>, path: &str) -> Check {
    value.map_or(Ok(()), |s| compile_view_text(s).map(|_| ()).map_err(|e| invalid(path, e)))
}

fn check_binding(value: &str, path: &str) -> Check {
    parse_expr(value, &EvalBudget::default()).map(|_| ()).map_err(|err| invalid(path, err))
}

fn check_controls(controls: &[ViewNode], path: &str, allowed: &[&str], depth: usize,
    counts: &mut (usize, bool), tools: &impl Fn(&str) -> (bool, bool, bool)) -> Check {
    check_controls_limit(controls, 3, path, allowed, depth, counts, tools)
}

fn check_controls_limit(controls: &[ViewNode], max: usize, path: &str, allowed: &[&str], depth: usize,
    counts: &mut (usize, bool), tools: &impl Fn(&str) -> (bool, bool, bool)) -> Check {
    if controls.len() > max {
        return Err(invalid(path, format!("expected at most {max} actions")));
    }
    for (i, control) in controls.iter().enumerate() {
        check_node(control, &format!("{path}/{i}"), allowed, depth, counts, tools)?;
    }
    Ok(())
}

fn check_notice(notice: &ViewNotice, path: &str, depth: usize,
    counts: &mut (usize, bool), tools: &impl Fn(&str) -> (bool, bool, bool)) -> Check {
    check_text(Some(&notice.text), &format!("{path}/text"))?;
    check_text(notice.detail.as_deref(), &format!("{path}/detail"))?;
    if let Some(when) = &notice.when { check_binding(when, &format!("{path}/when"))?; }
    check_controls(&notice.actions, &format!("{path}/actions"), &["button"], depth + 1, counts, tools)
}

fn check_menu(items: &[ViewActionItem], path: &str, depth: usize,
    counts: &mut (usize, bool), tools: &impl Fn(&str) -> (bool, bool, bool)) -> Check {
    counts.0 += items.len();
    if items.len() > 6 || !items.is_empty() && (depth > MAX_VIEW_DEPTH || counts.0 > 2000) {
        return Err(invalid(path, "too many or too deeply nested actions"));
    }
    for (i, item) in items.iter().enumerate() {
        let path = format!("{path}/{i}");
        check_text(Some(&item.label), &format!("{path}/label"))?;
        for (expr, field) in [(&item.when, "when"), (&item.disabled, "disabled")] {
            if let Some(expr) = expr { check_binding(expr, &format!("{path}/{field}"))?; }
        }
        check_action(&item.action, &format!("{path}/action"), tools)?;
    }
    Ok(())
}

fn check_node(node: &ViewNode, path: &str, allowed: &[&str], depth: usize,
    counts: &mut (usize, bool), tools: &impl Fn(&str) -> (bool, bool, bool)) -> Check {
    counts.0 += 1;
    if depth > MAX_VIEW_DEPTH || counts.0 > 2000 || !allowed.contains(&node.kind()) {
        return Err(invalid(path, format!("{} is not allowed here", node.kind())));
    }
    let child = |node, suffix: &str, allowed: &[&str], counts: &mut (usize, bool)| {
        check_node(node, &format!("{path}/{suffix}"), allowed, depth + 1, counts, tools)
    };
    let action = |action: &ViewAction, field: &str| {
        let path = format!("{path}/{field}");
        if matches!(action, ViewAction::Run { .. })
            && !(field == "action" && matches!(node, ViewNode::Button { .. } | ViewNode::Item { .. }))
        {
            return Err(invalid(&path, "run requires an explicit button or item click"));
        }
        check_action(action, &path, tools)
    };
    let binding = |s: &str, field: &str| check_binding(s, &format!("{path}/{field}"));
    let text = |s: Option<&str>, field: &str| check_text(s, &format!("{path}/{field}"));
    if !matches!(node, ViewNode::Notice(_)) && let Some(when) = node.when() { binding(when, "when")?; }
    if node.anchor_id().is_some_and(|id| id.trim().is_empty()) {
        return Err(invalid(&format!("{path}/anchor_id"), "expected an anchor id"));
    }
    match node {
        ViewNode::Field { muted, locked, origin, status_text, menu_actions, notice, modified, on_reset, .. }
        | ViewNode::Item { muted, locked, origin, status_text, menu_actions, notice, modified, on_reset, .. } => {
            for (expr, field) in [(muted, "muted"), (locked, "locked"), (modified, "modified")] {
                if let Some(expr) = expr { binding(expr, field)?; }
            }
            if let Some(reset) = on_reset { action(reset, "on_reset")?; }
            text(origin.as_deref(), "origin")?;
            text(status_text.as_deref(), "status_text")?;
            check_menu(menu_actions, &format!("{path}/menu_actions"), depth + 1, counts, tools)?;
            if let Some(notice) = notice {
                counts.0 += 1;
                let notice_path = format!("{path}/notice");
                if depth == MAX_VIEW_DEPTH || counts.0 > 2000 {
                    return Err(invalid(&notice_path, "notice is not allowed here"));
                }
                check_notice(notice, &notice_path, depth + 1, counts, tools)?;
            }
        }
        _ => {}
    }
    match node {
        ViewNode::Section { title, summary, summary_segments, modified, collapsible, open, lead, emphasis, actions, children, .. } => {
            if !open && !collapsible {
                return Err(invalid(&format!("{path}/open"), "a closed section must be collapsible"));
            }
            if *collapsible && *emphasis == SectionEmphasis::Title {
                return Err(invalid(&format!("{path}/emphasis"), "a title section cannot be collapsible"));
            }
            if let Some(lead) = lead {
                if *collapsible {
                    return Err(invalid(&format!("{path}/lead"), "a collapsible section cannot have a lead control"));
                }
                child(lead, "lead", &["choice", "button", "picker"], counts)?;
            }
            text(title.as_deref(), "title")?;
            text(summary.as_deref(), "summary")?;
            if let Some(segments) = summary_segments { binding(segments, "summary_segments")?; }
            if let Some(modified) = modified { binding(modified, "modified")?; }
            check_controls_limit(actions, 4, &format!("{path}/actions"), &["button", "choice", "toggle", "input", "picker"],
                depth + 1, counts, tools)?;
            for (i, node) in children.iter().enumerate() {
                child(node, &format!("children/{i}"), &["list", "item", "field", "image", "stage", "aspect_box", "input", "picker", "notice", "text", "segmented_text", "caption", "tag_group"], counts)?;
            }
        }
        ViewNode::List { source, key, empty, group_by, group_meta, layout, template, templates,
            query, selection_bar, selection_id, expanded_key, expanded_body, .. } => {
            if selection_id.as_ref().is_some_and(|id| !layout.is_media() || id.trim().is_empty()) {
                return Err(invalid(path, "expected a nonempty selection ID on a media layout"));
            }
            if layout.is_media() && (query.is_none() || expanded_key.is_some() || !expanded_body.is_empty()) {
                return Err(invalid(path, "media layouts require a query and have no expanded row body"));
            }
            if matches!(layout, ListLayout::HorizontalStrip { height_px: 0 } | ListLayout::JustifiedRows { target_height_px: 0 }) {
                return Err(invalid(path, "expected a positive layout height"));
            }
            if let Some(query) = query {
                if query.tool.trim().is_empty() || !tools(&query.tool).2 {
                    return Err(invalid(&format!("{path}/query/tool"), "expected a read tool without confirmation"));
                }
                if layout.is_tiles() || !(1..=200).contains(&query.limit) {
                    return Err(invalid(&format!("{path}/query"), "expected rows and a limit between 1 and 200"));
                }
                if let Some(args) = &query.args { binding(args, "query/args")?; }
            } else {
                binding(source, "source")?;
            }
            text(expanded_key.as_deref(), "expanded_key")?;
            check_controls_limit(selection_bar, 4, &format!("{path}/selection_bar"), &["button", "choice", "toggle"],
                depth + 1, counts, tools)?;
            for (i, node) in expanded_body.iter().enumerate() {
                child(node, &format!("expanded_body/{i}"), &["field", "input", "notice", "text", "segmented_text", "caption", "tag_group"], counts)?;
            }
            for (expr, name) in [(key, "key"), (group_by, "group_by"), (group_meta, "group_meta")] {
                if let Some(expr) = expr { binding(expr, name)?; }
            }
            text(empty.as_deref(), "empty")?;
            if !layout.is_media() && template.is_none() && templates.is_empty() {
                return Err(invalid(&format!("{path}/templates"), "expected a row template"));
            }
            if let Some(template) = template {
                child(template, "template", &["item"], counts)?;
                if let ViewNode::Item { title, .. } = template.as_ref()
                    && !compile_view_text(title).is_ok_and(|p| p.iter().any(|s| matches!(s, TemplateSegment::Expr(_))))
                {
                    return Err(invalid(&format!("{path}/template/title"), "expected a data binding"));
                }
            }
            let kinds: &[_] = if layout.is_tiles() || layout.is_media() { &["item"] }
                else { &["field", "item", "notice", "text", "segmented_text", "caption", "tag_group"] };
            for (i, template) in templates.iter().enumerate() {
                child(template, &format!("templates/{i}"), kinds, counts)?;
            }
        }
        ViewNode::Item { title, subtitle, image, status, leading, value, progress, progress_text, selected, aspect, action: click, actions, .. } => {
            for (value, field) in [(Some(title.as_str()), "title"), (subtitle.as_deref(), "subtitle"),
                (image.as_deref(), "image"), (status.as_deref(), "status"), (leading.as_deref(), "leading"),
                (value.as_deref(), "value"), (progress_text.as_deref(), "progress_text")] {
                text(value, field)?;
            }
            if let Some(status) = status && !status.contains('{')
                && !matches!(status.as_str(), "busy" | "attention" | "failed" | "inactive")
            {
                return Err(invalid(&format!("{path}/status"), "unknown item status"));
            }
            if let Some(value) = progress { binding(value, "progress")?; }
            if let Some(selected) = selected { binding(selected, "selected")?; }
            check_aspect(aspect.as_deref(), path)?;
            if let Some(click) = click { action(click, "action")?; }
            check_controls(actions, &format!("{path}/actions"), &["toggle", "number", "button", "choice"],
                depth + 1, counts, tools)?;
        }
        ViewNode::Field { label, control, indent, .. } => {
            text(Some(label), "label")?;
            child(control, "control", &["toggle", "choice", "number", "input", "picker", "button", "tag_group"], counts)?;
            if let Some(indent) = indent { binding(indent, "indent")?; }
        }
        ViewNode::Notice(notice) => check_notice(notice, path, depth, counts, tools)?,
        ViewNode::Text { label, value, .. } => {
            text(label.as_deref(), "label")?;
            binding(value, "value")?;
        }
        ViewNode::SegmentedText { segments, .. } => binding(segments, "segments")?,
        ViewNode::Stage { images_expr, overlay, on_select, on_prev, on_next, .. } => {
            binding(images_expr, "images_expr")?;
            for (entry, field) in [(on_select, "on_select"), (on_prev, "on_prev"), (on_next, "on_next")] {
                if let Some(entry) = entry { action(entry, field)?; }
            }
            if let Some(boxes) = overlay {
                binding(&boxes.width_expr, "overlay/width_expr")?;
                binding(&boxes.height_expr, "overlay/height_expr")?;
                binding(&boxes.boxes_expr, "overlay/boxes_expr")?;
                if let Some(on_select) = &boxes.on_select { action(on_select, "overlay/on_select")?; }
            }
        }
        ViewNode::AspectBox { width_expr, height_expr, boxes_expr, on_select, .. } => {
            binding(width_expr, "width_expr")?;
            binding(height_expr, "height_expr")?;
            binding(boxes_expr, "boxes_expr")?;
            if let Some(on_select) = on_select { action(on_select, "on_select")?; }
        }
        ViewNode::Picker { selected_label, selected_summary, query, master_groups, preview, on_select, .. } => {
            if query.tool.trim().is_empty() || !tools(&query.tool).2 {
                return Err(invalid(&format!("{path}/query/tool"), "expected a read tool without confirmation"));
            }
            if let Some(args) = &query.args { binding(args, "query/args")?; }
            if let Some(groups) = master_groups { binding(groups, "master_groups")?; }
            text(Some(selected_label), "selected_label")?;
            text(selected_summary.as_deref(), "selected_summary")?;
            action(on_select, "on_select")?;
            for (i, node) in preview.iter().enumerate() {
                child(node, &format!("preview/{i}"), &["text", "segmented_text", "caption", "image", "notice", "item"], counts)?;
            }
        }
        ViewNode::Caption { label, value, previous_value, badge, action: click, indent, .. } => {
            text(previous_value.as_deref(), "previous_value")?;
            text(Some(label), "label")?;
            text(Some(value), "value")?;
            text(badge.as_deref(), "badge")?;
            if let Some(indent) = indent { binding(indent, "indent")?; }
            if let Some(click) = click { action(click, "action")?; }
        }
        ViewNode::Image { src, aspect } => {
            text(Some(src), "src")?;
            check_aspect(aspect.as_deref(), path)?;
        }
        ViewNode::Toggle { value, on_change } => {
            binding(value, "value")?;
            action(on_change, "on_change")?;
        }
        ViewNode::Choice { value, options, options_source, on_change, placeholder, footer_actions, .. } => {
            binding(value, "value")?;
            if let Some(source) = options_source {
                binding(source, "options_source")?;
            } else if options.is_empty() {
                return Err(invalid(&format!("{path}/options"), "expected at least one option"));
            }
            text(placeholder.as_deref(), "placeholder")?;
            check_controls(footer_actions, &format!("{path}/footer_actions"), &["button"], depth + 1, counts, tools)?;
            if let Some(i) = footer_actions.iter().position(|node|
                !matches!(node, ViewNode::Button { action: Some(_), menu_actions, .. } if menu_actions.is_empty())) {
                return Err(invalid(&format!("{path}/footer_actions/{i}"), "expected a button with an action and no menu"));
            }
            action(on_change, "on_change")?;
        }
        ViewNode::TagGroup { value, options_source, on_change, group_action, add_action, .. } => {
            binding(value, "value")?;
            binding(options_source, "options_source")?;
            action(on_change, "on_change")?;
            for (entry, field) in [(group_action, "group_action"), (add_action, "add_action")] {
                check_menu(entry.as_slice(), &format!("{path}/{field}"), depth + 1, counts, tools)?;
            }
        }
        ViewNode::Number { value, min, max, step, unit, on_change, placeholder, marks, .. } => {
            if let Some(marks) = marks { binding(marks, "marks")?; }
            binding(value, "value")?;
            for (bound, name) in [(min, "min"), (max, "max"), (step, "step")] {
                if bound.is_some_and(|n| !n.is_finite() || name == "step" && n <= 0.0) {
                    return Err(invalid(&format!("{path}/{name}"), "invalid numeric bound"));
                }
            }
            if min.zip(*max).is_some_and(|(lo, hi)| lo >= hi) {
                return Err(invalid(&format!("{path}/max"), "expected max greater than min"));
            }
            text(unit.as_deref(), "unit")?;
            text(placeholder.as_deref(), "placeholder")?;
            action(on_change, "on_change")?;
        }
        ViewNode::Input { value, placeholder, on_submit, on_change, .. } => {
            binding(value, "value")?;
            text(placeholder.as_deref(), "placeholder")?;
            action(on_submit, "on_submit")?;
            if let Some(change) = on_change { action(change, "on_change")?; }
        }
        ViewNode::Button { label, primary, variant, icon, disabled, selected, action: click, menu_actions, .. } => {
            check_menu(menu_actions, &format!("{path}/menu_actions"), depth + 1, counts, tools)?;
            text(Some(label), "label")?;
            if *primary && *variant == ButtonVariant::Ghost {
                return Err(invalid(&format!("{path}/variant"), "a primary button cannot use the ghost variant"));
            }
            if icon.as_deref().is_some_and(|name| !BUTTON_ICONS.contains(&name)) {
                return Err(invalid(&format!("{path}/icon"), "unknown button icon"));
            }
            if let Some(expr) = selected { binding(expr, "selected")?; }
            if let Some(expr) = disabled { binding(expr, "disabled")?; }
            if (*primary || *variant == ButtonVariant::Primary) && std::mem::replace(&mut counts.1, true) {
                return Err(invalid(&format!("{path}/primary"), "only one primary button is allowed"));
            }
            match click {
                Some(click) => action(click, "action")?,
                None if menu_actions.is_empty() => {
                    return Err(invalid(&format!("{path}/action"), "a button needs an action or menu actions"));
                }
                None => {}
            }
        }
    }
    Ok(())
}

fn check_aspect(aspect: Option<&str>, path: &str) -> Check {
    if aspect.is_some_and(|s| image_aspect(s).is_none()) {
        return Err(invalid(&format!("{path}/aspect"), "expected a positive width:height ratio"));
    }
    Ok(())
}

// Serialized names of vf_gpui::scene::IconId.
const BUTTON_ICONS: &[&str] = &[
    "sidebar", "inspector", "plus", "compose", "chev_down", "chev_right", "chev_left", "branch",
    "fork", "check", "check_circle", "x", "shield", "shield_check", "lifebuoy", "plugins",
    "arrow_down", "stop", "terminal", "file", "file_plus", "pencil", "eye", "undo",
    "copy", "more", "spark", "chip", "logout", "warning", "clock", "sliders",
    "image", "user", "globe", "box", "pause", "diff", "retry", "team",
    "chat", "star", "agent", "external", "reply", "maximize", "steps", "unload",
    "handoff", "arrow_up", "at", "folder", "checklist", "lock", "sun", "power",
];

fn check_action(action: &ViewAction, path: &str, tools: &impl Fn(&str) -> (bool, bool, bool)) -> Check {
    let expr = |value: &str, field: &str| parse_expr(value, &EvalBudget::default())
        .map(|_| ()).map_err(|e| invalid(&format!("{path}/{field}"), e));
    let text = |value: &str, field: &str| compile_view_text(value)
        .map(|_| ()).map_err(|e| invalid(&format!("{path}/{field}"), e));
    match action {
        ViewAction::Invoke { tool, args, then_open } => {
            if tool.is_empty() || tools(tool).0 {
                return Err(invalid(&format!("{path}/tool"), "expected a tool that can run from a page"));
            }
            args.as_deref().map_or(Ok(()), |s| expr(s, "args"))?;
            if let Some(target) = then_open {
                if !matches!(target, OpenTarget::Page { .. }) {
                    return Err(invalid(&format!("{path}/then_open"), "expected a page target"));
                }
                check_action(&ViewAction::Open { target: target.clone() }, &format!("{path}/then_open"), tools)?;
            }
            Ok(())
        }
        ViewAction::Run { tool, args, summary } => {
            if tool.trim().is_empty() || !tools(tool).1 {
                return Err(invalid(&format!("{path}/tool"), "expected a costly tool that allows a direct run"));
            }
            if let RunArgs::Expression(args) = args { expr(args, "args")?; }
            text(summary, "summary")
        }
        ViewAction::ScrollTo { target } => {
            if target.trim().is_empty() { return Err(invalid(&format!("{path}/target"), "expected an anchor id")); }
            text(target, "target")
        }
        ViewAction::SetLocal { key, value, scroll_to } => {
            if key.trim().is_empty() { return Err(invalid(&format!("{path}/key"), "expected a local key")); }
            if let Some(target) = scroll_to {
                if target.trim().is_empty() { return Err(invalid(&format!("{path}/scroll_to"), "expected an anchor id")); }
                text(target, "scroll_to")?;
            }
            value.as_deref().map_or(Ok(()), |s| expr(s, "value"))
        }
        ViewAction::Compose { text: value, attachments } => {
            text(value, "text")?;
            attachments.as_deref().map_or(Ok(()), |s| expr(s, "attachments"))
        }
        ViewAction::Open { target } => match target {
            OpenTarget::Url { href } => {
                text(href, "target/href")?;
                if !href.contains('{') && !web_url(href) {
                    return Err(invalid(&format!("{path}/target/href"), "expected an HTTP or HTTPS URL"));
                }
                Ok(())
            }
            OpenTarget::File { path } => text(path, "target/path"),
            OpenTarget::Node { id, session, branch } => {
                text(id, "target/id")?;
                if let Some(session) = session { text(session, "target/session")?; }
                if let Some(branch) = branch { text(branch, "target/branch")?; }
                Ok(())
            }
            OpenTarget::Viewer { hashes, labels, index, .. } => {
                expr(hashes, "target/hashes")?;
                if let Some(labels) = labels { expr(labels, "target/labels")?; }
                if let Some(index) = index { expr(index, "target/index")?; }
                Ok(())
            }
            OpenTarget::Blob { hash } => text(hash, "target/hash"),
            OpenTarget::Page { id, param } => {
                if id.trim().is_empty() {
                    return Err(invalid(&format!("{path}/target/id"), "expected a page id"));
                }
                param.as_deref().map_or(Ok(()), |s| text(s, "target/param"))
            }
        },
    }
}

pub fn valid_canvas_entry(entry: &str) -> bool {
    entry.strip_prefix("surfaces/").is_some_and(|path| {
        path.ends_with(".html") && !path.contains("..") && path.split('/').all(|part| {
            !matches!(part, "" | "." | "..") && part.bytes().all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
        })
    })
}

pub fn web_url(value: &str) -> bool {
    value.get(..7).is_some_and(|p| p.eq_ignore_ascii_case("http://"))
        || value.get(..8).is_some_and(|p| p.eq_ignore_ascii_case("https://"))
}

pub fn image_aspect(value: &str) -> Option<f32> {
    let (w, h) = value.split_once(':')?;
    let ratio = w.parse::<u32>().ok()? as f32 / h.parse::<u32>().ok()? as f32;
    (ratio.is_finite() && ratio > 0.0).then_some(ratio)
}

// The page syntax accepts {field} as shorthand for a document binding.
pub fn compile_view_text(s: &str) -> Result<Vec<TemplateSegment>, crate::expr::EvalError> {
    let template = s.replace("${", "{").replace('{', "${");
    let budget = EvalBudget::default();
    match parse_template(&template, &budget) {
        Ok(parsed) => Ok(parsed),
        Err(_) => {
            let mut rest = template.as_str();
            let mut qualified = String::new();
            while let Some((prefix, after)) = rest.split_once("${") {
                qualified.push_str(prefix);
                qualified.push_str("${");
                if after.trim_start().starts_with(|c: char| c.is_ascii_alphabetic()) {
                    qualified.push_str("$doc.");
                }
                rest = after;
            }
            qualified.push_str(rest);
            parse_template(&qualified, &budget)
        }
    }
}

pub fn eval_compiled_view_text(segments: &[TemplateSegment], ctx: &EvalContext<'_>) -> Option<String> {
    let budget = EvalBudget::default();
    let mut out = String::new();
    for part in segments {
        match part {
            TemplateSegment::Literal(text) => out.push_str(text),
            TemplateSegment::Expr(expr) => {
                let value = eval_parsed(expr, ctx, &budget).ok()?;
                match value {
                    Value::Null => return None,
                    Value::String(s) if s.trim().is_empty() => return None,
                    Value::String(s) => out.push_str(&s),
                    value => out.push_str(&value.to_string()),
                }
            }
        }
        if out.len() > budget.max_string_len { return None; }
    }
    Some(out)
}

pub fn view_text(s: &str, ctx: &EvalContext<'_>) -> Option<String> {
    let segments = compile_view_text(s).ok()?;
    eval_compiled_view_text(&segments, ctx)
}

pub fn validate_view_title(title: &str, parameterized: bool) -> Result<(), &'static str> {
    if title.trim().is_empty() { return Err("empty_title"); }
    if ["sessions", "tree", "chat", "compare", "inspector", "default", "focused transcript",
        "split compare", "workbench", "details", "changes"].iter().any(|word| word.eq_ignore_ascii_case(title.trim()))
    {
        return Err("reserved_title");
    }
    if title.contains(['{', '}']) && (!parameterized || compile_view_text(title).is_err()) {
        return Err("invalid_title_binding");
    }
    Ok(())
}

impl PluginView {
    pub fn has_resolved_param_title(&self, ctx: &EvalContext<'_>) -> bool {
        self.param.is_none() || !self.title.contains('{')
            || view_text(&self.title, ctx).is_some_and(|title| !title.trim().is_empty())
    }

    pub fn resolved_title<'a>(&'a self, ctx: &EvalContext<'_>) -> std::borrow::Cow<'a, str> {
        if self.param.is_none() { return self.title.as_str().into(); }
        if let Some(title) = view_text(&self.title, ctx).filter(|s| !s.trim().is_empty()) {
            return title.trim().to_owned().into();
        }
        let prefix: String = compile_view_text(&self.title).unwrap_or_default().into_iter().filter_map(|part| {
            match part { TemplateSegment::Literal(text) => Some(text), _ => None }
        }).collect();
        if prefix.trim().is_empty() { self.id.as_str().into() } else { prefix.trim().to_owned().into() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn run_requires_an_explicit_click_and_an_eligible_tool() {
        let run = json!({"kind":"run","tool":"analyze","args":{"mix":"studio"},"summary":"Analyze {name}"});
        let spec = |children: Value, actions: Value| -> ViewSpec {
            serde_json::from_value(json!({"sections":[{"kind":"section",
                "children":children, "actions":actions}]})).unwrap()
        };
        let button = json!({"kind":"button","label":"Analyze","action":run});
        let item = json!({"kind":"item","title":"Mix","action":run});
        let valid = spec(json!([item]), json!([button]));
        assert!(check_view_tools(&valid, |_| true, |name| name == "analyze", |_| false).is_ok());
        assert_eq!(check_view_tools(&valid, |_| true, |_| false, |_| false).unwrap_err().pointer,
            "/sections/0/actions/0/action/tool");
        let encoded = serde_json::to_value(&valid).unwrap();
        assert_eq!(encoded["sections"][0]["actions"][0]["action"], run);
        for (node, suffix) in [
            (json!({"kind":"input","value":"null","on_submit":run}), "on_submit"),
            (json!({"kind":"input","value":"null","on_change":run,
                "on_submit":{"kind":"set_local","key":"draft"}}), "on_change"),
            (json!({"kind":"field","label":"Mix","control":{"kind":"number","value":"0","on_change":run}}), "control/on_change"),
            (json!({"kind":"field","label":"Mix","on_reset":run,
                "control":{"kind":"toggle","value":"true","on_change":{"kind":"set_local","key":"draft"}}}), "on_reset"),
            (json!({"kind":"caption","label":"Mix","value":"Stereo","action":run}), "action"),
        ] {
            assert_eq!(validate_view_spec(&spec(json!([node]), json!([]))).unwrap_err().pointer,
                format!("/sections/0/children/0/{suffix}"));
        }
    }

    #[test]
    fn validates_workbench_nodes_and_nested_bindings() {
        let set = json!({"kind":"set_local","key":"selection"});
        let button = json!({"kind":"button","label":"Reset","when":"true","action":set});
        let mut wire = json!({
            "sections":[{"kind":"section","when":"true","summary":"{name}","modified":"$doc.changed","children":[]}],
            "sidebar":[{"kind":"list","source":"$doc.rows","templates":[
                {"kind":"caption","label":"Track","value":"{$item.name}","indent":"$item.depth","when":"$item.caption"},
                {"kind":"field","label":"Filter","indent":"$item.depth","modified":"true","on_reset":set,
                    "notice":{"tone":"warning","text":"Missing source","when":"true","actions":[button]},
                    "control":{"kind":"choice","value":"$item.selection","placeholder":"{$item.default}",
                        "clearable":true,"options":[{"value":"shared","label":"Shared","badge":"shared"}],
                        "footer_actions":[button],"on_change":set}},
                {"kind":"notice","tone":"info","text":"Review","detail":"Ready","when":"false"}
            ]}],
            "footer":{"summary":"2 tracks","detail":"1 minute","primary":button,"issue_action":button,
                "secondary":[button]}
        });
        let spec: ViewSpec = serde_json::from_value(wire.clone()).unwrap();
        assert!(validate_view_spec(&spec).is_ok());
        assert_eq!(serde_json::from_value::<ViewSpec>(serde_json::to_value(&spec).unwrap()).unwrap(), spec);
        for (pointer, bad) in [
            ("/sections/0/when", json!("(")),
            ("/sidebar/0/source", json!("(")),
            ("/sidebar/0/templates/0/indent", json!("(")),
            ("/sidebar/0/templates/1/notice/when", json!("(")),
            ("/sidebar/0/templates/1/control/placeholder", json!("{(")),
            ("/sidebar/0/templates/1/control/footer_actions", json!([{"kind":"section"}])),
            ("/sidebar/0/templates/1/control/footer_actions", json!([{"kind":"button","label":"More","menu_actions":[{"label":"Reset","action":set}]}])),
            ("/sidebar/0/templates/1/control/footer_actions", json!([{"kind":"button","label":"More","action":set,"menu_actions":[{"label":"Reset","action":set}]}])),
            ("/sections/0/children", json!([{"kind":"stage","images_expr":"$doc.rows","on_prev":set,"on_next":{"kind":"set_local","key":" "}}])),
            ("/footer/primary", json!({"kind":"section"})),
        ] {
            let slot = wire.pointer_mut(pointer).unwrap();
            let original = std::mem::replace(slot, bad);
            let spec: ViewSpec = serde_json::from_value(wire.clone()).unwrap();
            assert!(validate_view_spec(&spec).unwrap_err().pointer.starts_with(pointer), "{pointer}");
            *wire.pointer_mut(pointer).unwrap() = original;
        }
        let old_item = json!({"kind":"item","title":"Track","trailing":{"kind":"button","label":"Reset","action":set}});
        assert!(serde_json::from_value::<ViewNode>(old_item).is_err());
    }

    #[test]
    fn rejects_nodes_outside_the_page_matrix() {
        let button = json!({"kind":"button", "label":"Go", "primary":true,
            "action":{"kind":"compose","text":"Go"}});
        let toggle = json!({"kind":"toggle","value":"true","on_change":{"kind":"set_local","key":"show"}});
        let item = json!({"kind":"item","title":"{$item.name}"});
        let list = json!({"kind":"list","source":"$doc.items","template":item});
        for (section, pointer) in [
            (json!({"kind":"section","children":[{"kind":"section"}]}), "/sections/0/children/0"),
            (json!({"kind":"section","children":[button]}), "/sections/0/children/0"),
            (json!({"kind":"section","children":[toggle]}), "/sections/0/children/0"),
            (json!({"kind":"section","children":[{"kind":"list","source":"$doc.items","template":list}]}), "/sections/0/children/0/template"),
            (json!({"kind":"section","children":[{"kind":"list","source":"$doc.items","template":{"kind":"item","title":"Static"}}]}),
                "/sections/0/children/0/template/title"),
            (json!({"kind":"section","actions":[button,button,button,button,button]}), "/sections/0/actions"),
            (json!({"kind":"section","actions":[button,button]}), "/sections/0/actions/1/primary"),
        ] {
            let spec = serde_json::from_value(json!({"sections":[section]})).unwrap();
            assert_eq!(validate_view_spec(&spec).unwrap_err().pointer, pointer);
        }
    }

    #[test]
    fn compose_attachments_round_trip_and_reject_a_bad_expression() {
        let spec = |action: Value| -> ViewSpec {
            serde_json::from_value(json!({"sections":[{"kind":"section","actions":[
                {"kind":"button","label":"Discuss","action":action}
            ]}]})).unwrap()
        };
        let plain = json!({"kind":"compose","text":"Look"});
        let valid = spec(plain.clone());
        validate_view_spec(&valid).unwrap();
        assert_eq!(serde_json::to_value(&valid).unwrap()["sections"][0]["actions"][0]["action"], plain);
        let attached = json!({"kind":"compose","text":"","attachments":"$local.picked"});
        let valid = spec(attached.clone());
        validate_view_spec(&valid).unwrap();
        assert_eq!(serde_json::to_value(&valid).unwrap()["sections"][0]["actions"][0]["action"], attached);
        let invalid = spec(json!({"kind":"compose","text":"","attachments":"("}));
        assert_eq!(validate_view_spec(&invalid).unwrap_err().pointer, "/sections/0/actions/0/action/attachments");
    }

    #[test]
    fn hero_tiles_round_trip_and_require_item_templates() {
        let mut wire = json!({"sections":[{"kind":"section","children":[
            {"kind":"list","source":"$doc.items","layout":"hero_tiles","templates":[{"kind":"item","title":"{$item.name}"}]}
        ]}]});
        let spec: ViewSpec = serde_json::from_value(wire.clone()).unwrap();
        validate_view_spec(&spec).unwrap();
        assert_eq!(serde_json::to_value(spec).unwrap().pointer("/sections/0/children/0/layout"), Some(&json!("hero_tiles")));
        let path = "/sections/0/children/0/templates/0";
        *wire.pointer_mut(path).unwrap() = json!({"kind":"text","value":"$item.name"});
        let spec = serde_json::from_value(wire).unwrap();
        assert_eq!(validate_view_spec(&spec).unwrap_err().pointer, path);
    }

    #[test]
    fn validates_choice_sources_numeric_bounds_and_page_targets() {
        let validate_control = |control| {
            let spec = serde_json::from_value(json!({"sections":[{"kind":"section","children":[
                {"kind":"field","label":"Setting","control":control}
            ]}]})).unwrap();
            validate_view_spec(&spec).map_err(|error| error.pointer)
        };
        let local = json!({"kind":"set_local","key":"setting"});
        let mut choice = json!({"kind":"choice","value":"$local.setting","on_change":local});
        assert!(validate_control(choice.clone()).unwrap_err().ends_with("/options"));
        choice["options_source"] = json!("$doc.choices");
        assert!(validate_control(choice).is_ok());
        let mut number = json!({"kind":"number","value":"1","min":1,"max":1,"on_change":local});
        assert!(validate_control(number.clone()).unwrap_err().ends_with("/max"));
        number["max"] = json!(2);
        number["step"] = json!(0);
        assert!(validate_control(number).unwrap_err().ends_with("/step"));
        let button = json!({"kind":"button","label":"Open","action":{
            "kind":"open","target":{"kind":"page","id":" "}
        }});
        assert!(validate_control(button).unwrap_err().ends_with("/target/id"));
    }

    #[test]
    fn section_leads_and_action_items_share_the_view_budget() {
        let node: ViewNode = serde_json::from_value(json!({
            "kind":"section","lead":{"kind":"button","label":"Open","action":{"kind":"compose","text":"Open"},
                "menu_actions":[{"label":"Close","action":{"kind":"set_local","key":"open","value":"false"}}]}
        })).unwrap();
        let check = |depth, count| check_node(&node, "/section", &["section"], depth, &mut (count, false), &|_| (false, false, false));
        check(MAX_VIEW_DEPTH - 2, 1997).unwrap();
        assert_eq!(check(MAX_VIEW_DEPTH, 0).unwrap_err().pointer, "/section/lead");
        assert_eq!(check(MAX_VIEW_DEPTH - 1, 0).unwrap_err().pointer, "/section/lead/menu_actions");
        assert_eq!(check(MAX_VIEW_DEPTH - 2, 1998).unwrap_err().pointer, "/section/lead/menu_actions");
    }

    #[test]
    fn drilldown_titles_resolve_and_fall_back() {
        let mut view: PluginView = serde_json::from_value(json!({
            "id":"recipe", "title":"Recipe {recipe.name}", "param":"id"
        })).unwrap();
        let local = json!({});
        let doc = json!({"recipe":{"name":"Studio light"}});
        let ctx = EvalContext { doc: &doc, local: &local, item: None };
        let missing = EvalContext { doc: &Value::Null, ..ctx };
        assert_eq!(view.resolved_title(&ctx), "Recipe Studio light");
        assert_eq!(view.resolved_title(&missing), "Recipe");
        view.title = "{recipe.name}".into();
        assert_eq!(view.resolved_title(&missing), "recipe");
        assert!(validate_view_title(&view.title, false).is_err());
    }

    #[test]
    fn invoke_then_open_accepts_only_page_targets() {
        let ok_spec: ViewSpec = serde_json::from_value(json!({"sections":[{"kind":"section","actions":[
            {"kind":"button","label":"Go","action":{"kind":"invoke","tool":"studio.workbench",
                "then_open":{"kind":"page","id":"create"}}}
        ]}]})).unwrap();
        validate_view_spec(&ok_spec).unwrap();

        let bad_spec: ViewSpec = serde_json::from_value(json!({"sections":[{"kind":"section","actions":[
            {"kind":"button","label":"Go","action":{"kind":"invoke","tool":"studio.workbench",
                "then_open":{"kind":"url","href":"https://example.com"}}}
        ]}]})).unwrap();
        let err = validate_view_spec(&bad_spec).unwrap_err();
        assert_eq!(err.pointer, "/sections/0/actions/0/action/then_open");
        assert!(err.message.contains("page target"), "{}", err.message);
    }
}

#[test]
fn stage_drawer_requires_a_dismiss_action() {
    let mut wire = serde_json::json!({
        "layout":{"kind":"stage_right_inspector","stage_drawer":{"kind":"section"}},
        "sections":[{"kind":"section"}]
    });
    let error = validate_view_spec(&serde_json::from_value(wire.clone()).unwrap()).unwrap_err();
    assert_eq!(error.pointer, "/layout/stage_drawer_on_dismiss");
    wire["layout"]["stage_drawer_on_dismiss"] = serde_json::json!({"kind":"set_local","key":"drawer"});
    assert!(validate_view_spec(&serde_json::from_value(wire).unwrap()).is_ok());
}
