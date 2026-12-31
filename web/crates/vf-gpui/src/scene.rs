use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::anchor::{DomAnchor, DomAnchorKind};
use crate::input::{ControlMotion, CursorKind, HitRegion};
use crate::layout::Rect;
use crate::selection::{SpanBreak, TextSpanBox};
use crate::text::{INLINE_CODE_PADDING, TextRunLine};
use crate::theme::{Color, ThemeMode, ThemeTokenStore};

/// Font weight used by text draw commands.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FontWeight {
    Regular = 400,
    Medium = 500,
    Semibold = 600,
}

/// Built-in vector icon drawn on a 16 px grid with round caps and joins.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IconId {
    Sidebar,
    Inspector,
    Plus,
    Compose,
    ChevDown,
    ChevRight,
    ChevLeft,
    Branch,
    Fork,
    Check,
    CheckCircle,
    X,
    Shield,
    ShieldCheck,
    Lifebuoy,
    Plugins,
    ArrowDown,
    Stop,
    Terminal,
    File,
    FilePlus,
    Pencil,
    Eye,
    Undo,
    Copy,
    More,
    Spark,
    Chip,
    Logout,
    Warning,
    Clock,
    Sliders,
    Image,
    User,
    Globe,
    Box,
    Pause,
    Diff,
    Retry,
    Team,
    Chat,
    Star,
    Agent,
    External,
    Reply,
    Maximize,
    Steps,
    Unload,
    Handoff,
    ArrowUp,
    At,
    Folder,
    Checklist,
    Lock,
    Sun,
    Power,
}

impl IconId {
    /// Every built-in icon variant in declaration order.
    pub const ALL: &'static [IconId] = &[
        Self::Sidebar,
        Self::Inspector,
        Self::Plus,
        Self::Compose,
        Self::ChevDown,
        Self::ChevRight,
        Self::ChevLeft,
        Self::Branch,
        Self::Fork,
        Self::Check,
        Self::CheckCircle,
        Self::X,
        Self::Shield,
        Self::ShieldCheck,
        Self::Lifebuoy,
        Self::Plugins,
        Self::ArrowDown,
        Self::Stop,
        Self::Terminal,
        Self::File,
        Self::FilePlus,
        Self::Pencil,
        Self::Eye,
        Self::Undo,
        Self::Copy,
        Self::More,
        Self::Spark,
        Self::Chip,
        Self::Logout,
        Self::Warning,
        Self::Clock,
        Self::Sliders,
        Self::Image,
        Self::User,
        Self::Globe,
        Self::Box,
        Self::Pause,
        Self::Diff,
        Self::Retry,
        Self::Team,
        Self::Chat,
        Self::Star,
        Self::Agent,
        Self::External,
        Self::Reply,
        Self::Maximize,
        Self::Steps,
        Self::Unload,
        Self::Handoff,
        Self::ArrowUp,
        Self::At,
        Self::Folder,
        Self::Checklist,
        Self::Lock,
        Self::Sun,
        Self::Power,
    ];

    /// Serialized `snake_case` name used by the browser renderer.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sidebar => "sidebar",
            Self::Inspector => "inspector",
            Self::Plus => "plus",
            Self::Compose => "compose",
            Self::ChevDown => "chev_down",
            Self::ChevRight => "chev_right",
            Self::ChevLeft => "chev_left",
            Self::Branch => "branch",
            Self::Fork => "fork",
            Self::Check => "check",
            Self::CheckCircle => "check_circle",
            Self::X => "x",
            Self::Shield => "shield",
            Self::ShieldCheck => "shield_check",
            Self::Lifebuoy => "lifebuoy",
            Self::Plugins => "plugins",
            Self::ArrowDown => "arrow_down",
            Self::Stop => "stop",
            Self::Terminal => "terminal",
            Self::File => "file",
            Self::FilePlus => "file_plus",
            Self::Pencil => "pencil",
            Self::Eye => "eye",
            Self::Undo => "undo",
            Self::Copy => "copy",
            Self::More => "more",
            Self::Spark => "spark",
            Self::Chip => "chip",
            Self::Logout => "logout",
            Self::Warning => "warning",
            Self::Clock => "clock",
            Self::Sliders => "sliders",
            Self::Image => "image",
            Self::User => "user",
            Self::Globe => "globe",
            Self::Box => "box",
            Self::Pause => "pause",
            Self::Diff => "diff",
            Self::Retry => "retry",
            Self::Team => "team",
            Self::Chat => "chat",
            Self::Star => "star",
            Self::Agent => "agent",
            Self::External => "external",
            Self::Reply => "reply",
            Self::Maximize => "maximize",
            Self::Steps => "steps",
            Self::Unload => "unload",
            Self::Handoff => "handoff",
            Self::ArrowUp => "arrow_up",
            Self::At => "at",
            Self::Folder => "folder",
            Self::Checklist => "checklist",
            Self::Lock => "lock",
            Self::Sun => "sun",
            Self::Power => "power",
        }
    }
}

/// Optional fill geometry carried by a built-in 16 px icon.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum IconFill {
    None,
    Path(&'static str),
    Circle(f32, f32, f32),
}

/// Stroke and fill definition of one built-in 16 px icon.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct IconSpec {
    pub stroke: &'static str,
    pub fill: IconFill,
}

/// Returns the 16 px grid stroke and fill geometry for every `IconId`.
pub const fn icon_spec(id: IconId) -> IconSpec {
    const fn s(stroke: &'static str) -> IconSpec {
        IconSpec {
            stroke,
            fill: IconFill::None,
        }
    }
    match id {
        IconId::Sidebar => s(
            "M5 3h6a2.75 2.75 0 0 1 2.75 2.75v4.5a2.75 2.75 0 0 1-2.75 2.75h-6a2.75 2.75 0 0 1-2.75-2.75v-4.5a2.75 2.75 0 0 1 2.75-2.75zM6.25 3v10",
        ),
        IconId::Inspector => s(
            "M5 3h6a2.75 2.75 0 0 1 2.75 2.75v4.5a2.75 2.75 0 0 1-2.75 2.75h-6a2.75 2.75 0 0 1-2.75-2.75v-4.5a2.75 2.75 0 0 1 2.75-2.75zM9.75 3v10",
        ),
        IconId::Plus => s("M8 3.5v9M3.5 8h9"),
        IconId::Compose => s(
            "M13 8.75v2.5A1.75 1.75 0 0 1 11.25 13h-6.5A1.75 1.75 0 0 1 3 11.25v-6.5A1.75 1.75 0 0 1 4.75 3h2.5M10.9 2.6l2.5 2.5-4.9 4.9-2.8.3.3-2.8z",
        ),
        IconId::ChevDown => s("M4.5 6.25 8 9.75l3.5-3.5"),
        IconId::ChevRight => s("M6.25 4.5 9.75 8l-3.5 3.5"),
        IconId::ChevLeft => s("M9.75 4.5 6.25 8l3.5 3.5"),
        IconId::Branch => s(
            "M3.25 3.75a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM3.25 12.25a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM9.75 5.25a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM4.75 5.25v5.5M11.25 6.75c0 2.75-6.5 1.25-6.5 4",
        ),
        IconId::Fork => s(
            "M3 3.5a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM10 3.5a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM6.5 12.5a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM4.5 5v1c0 2 3.5 1.75 3.5 3.75V11M11.5 5v1c0 2-3.5 1.75-3.5 3.75",
        ),
        IconId::Check => s("M3.5 8.5l3 3 6-7"),
        IconId::CheckCircle => {
            s("M2.25 8a5.75 5.75 0 1 0 11.5 0a5.75 5.75 0 1 0-11.5 0zM5.5 8.25l1.75 1.75L10.6 6.2")
        }
        IconId::X => s("M4.25 4.25l7.5 7.5M11.75 4.25l-7.5 7.5"),
        IconId::Shield => {
            s("M8 2.25l4.75 1.75v3.75c0 2.9-2 4.9-4.75 6-2.75-1.1-4.75-3.1-4.75-6V4z")
        }
        IconId::ShieldCheck => s(
            "M8 2.25l4.75 1.75v3.75c0 2.9-2 4.9-4.75 6-2.75-1.1-4.75-3.1-4.75-6V4zM5.9 8l1.5 1.5 2.8-3",
        ),
        IconId::Lifebuoy => s(
            "M2.25 8a5.75 5.75 0 1 0 11.5 0a5.75 5.75 0 1 0-11.5 0zM5.75 8a2.25 2.25 0 1 0 4.5 0a2.25 2.25 0 1 0-4.5 0zM4 4l2.4 2.4M12 4 9.6 6.4M4 12l2.4-2.4M12 12 9.6 9.6",
        ),
        IconId::Plugins => s(
            "M3.75 2.5h2a1.25 1.25 0 0 1 1.25 1.25v2a1.25 1.25 0 0 1-1.25 1.25h-2a1.25 1.25 0 0 1-1.25-1.25v-2a1.25 1.25 0 0 1 1.25-1.25zM3.75 9h2a1.25 1.25 0 0 1 1.25 1.25v2a1.25 1.25 0 0 1-1.25 1.25h-2a1.25 1.25 0 0 1-1.25-1.25v-2a1.25 1.25 0 0 1 1.25-1.25zM10.25 9h2a1.25 1.25 0 0 1 1.25 1.25v2a1.25 1.25 0 0 1-1.25 1.25h-2a1.25 1.25 0 0 1-1.25-1.25v-2a1.25 1.25 0 0 1 1.25-1.25zM11.25 2.1l2.65 2.65-2.65 2.65L8.6 4.75z",
        ),
        IconId::ArrowDown => s("M8 3.25v9.5M4 8.75l4 4 4-4"),
        IconId::Stop => IconSpec {
            stroke: "",
            fill: IconFill::Path(
                "M6.25 4.5h3.5a1.75 1.75 0 0 1 1.75 1.75v3.5a1.75 1.75 0 0 1-1.75 1.75h-3.5a1.75 1.75 0 0 1-1.75-1.75v-3.5a1.75 1.75 0 0 1 1.75-1.75z",
            ),
        },
        IconId::Terminal => s(
            "M4.5 3h7a2.5 2.5 0 0 1 2.5 2.5v5a2.5 2.5 0 0 1-2.5 2.5h-7a2.5 2.5 0 0 1-2.5-2.5v-5a2.5 2.5 0 0 1 2.5-2.5zM5 6.5 7 8l-2 1.5M8.75 10h2.25",
        ),
        IconId::File => s(
            "M4 3.75A1.25 1.25 0 0 1 5.25 2.5H9l3 3v6.75a1.25 1.25 0 0 1-1.25 1.25h-5.5A1.25 1.25 0 0 1 4 12.25zM9 2.5v3h3",
        ),
        IconId::FilePlus => s(
            "M4 3.75A1.25 1.25 0 0 1 5.25 2.5H9l3 3v6.75a1.25 1.25 0 0 1-1.25 1.25h-5.5A1.25 1.25 0 0 1 4 12.25zM9 2.5v3h3M8 7.75v3.5M6.25 9.5h3.5",
        ),
        IconId::Pencil => s("M10.6 2.9l2.5 2.5-7.1 7.1-3 .5.5-3zM9.2 4.3l2.5 2.5"),
        IconId::Eye => s(
            "M1.75 8S4.1 3.75 8 3.75 14.25 8 14.25 8 11.9 12.25 8 12.25 1.75 8 1.75 8zM6.1 8a1.9 1.9 0 1 0 3.8 0a1.9 1.9 0 1 0-3.8 0z",
        ),
        IconId::Undo => s("M5.5 3.25 2.75 6l2.75 2.75M2.75 6h6.5a3.5 3.5 0 0 1 0 7h-3"),
        IconId::Copy => s(
            "M7.5 5.5h4a2 2 0 0 1 2 2v4a2 2 0 0 1-2 2h-4a2 2 0 0 1-2-2v-4a2 2 0 0 1 2-2zM3 10.25v-6A1.25 1.25 0 0 1 4.25 3h6",
        ),
        IconId::More => IconSpec {
            stroke: "",
            fill: IconFill::Path(
                "M2.4 8a1.1 1.1 0 1 0 2.2 0a1.1 1.1 0 1 0-2.2 0zM6.9 8a1.1 1.1 0 1 0 2.2 0a1.1 1.1 0 1 0-2.2 0zM11.4 8a1.1 1.1 0 1 0 2.2 0a1.1 1.1 0 1 0-2.2 0z",
            ),
        },
        IconId::Spark => s(
            "M7.25 2.5l1.3 3.45L12 7.25 8.55 8.55 7.25 12 5.95 8.55 2.5 7.25l3.45-1.3zM12.25 10.5v3M10.75 12h3",
        ),
        IconId::Chip => s(
            "M6 4h4a2 2 0 0 1 2 2v4a2 2 0 0 1-2 2h-4a2 2 0 0 1-2-2v-4a2 2 0 0 1 2-2zM6.25 1.75V4M9.75 1.75V4M6.25 12v2.25M9.75 12v2.25M1.75 6.25H4M1.75 9.75H4M12 6.25h2.25M12 9.75h2.25",
        ),
        IconId::Logout => s(
            "M6.5 13H4.25A1.25 1.25 0 0 1 3 11.75v-7.5A1.25 1.25 0 0 1 4.25 3H6.5M10 5l3 3-3 3M13 8H6.5",
        ),
        IconId::Warning => IconSpec {
            stroke: "M8 2.6 14 13H2zM8 6.5v3.25",
            fill: IconFill::Circle(8.0, 11.25, 0.6),
        },
        IconId::Clock => {
            s("M2.25 8a5.75 5.75 0 1 0 11.5 0a5.75 5.75 0 1 0-11.5 0zM8 4.75V8l2.1 1.5")
        }
        IconId::Sliders => s(
            "M2.5 5h4M9.5 5h4M2.5 11h2M7.5 11h6M6.5 5a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM4.5 11a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0z",
        ),
        IconId::Image => s(
            "M4.75 3h6.5a2.25 2.25 0 0 1 2.25 2.25v5.5a2.25 2.25 0 0 1-2.25 2.25h-6.5a2.25 2.25 0 0 1-2.25-2.25v-5.5a2.25 2.25 0 0 1 2.25-2.25zM5 6.5a1 1 0 1 0 2 0a1 1 0 1 0-2 0zM3 11.5l3.25-3 2.5 2 2-1.5 2.5 2.25",
        ),
        IconId::User => s(
            "M5.5 5.5a2.5 2.5 0 1 0 5 0a2.5 2.5 0 1 0-5 0zM3 13.25c.6-2.4 2.6-3.6 5-3.6s4.4 1.2 5 3.6",
        ),
        IconId::Globe => s(
            "M2.25 8a5.75 5.75 0 1 0 11.5 0a5.75 5.75 0 1 0-11.5 0zM2.25 8h11.5M8 2.25c2 2 2 9.5 0 11.5M8 2.25c-2 2-2 9.5 0 11.5",
        ),
        IconId::Box => {
            s("M8 2.25l5.25 2.9v5.7L8 13.75l-5.25-2.9v-5.7zM2.75 5.15 8 8l5.25-2.85M8 8v5.75")
        }
        IconId::Pause => s("M5.75 4v8M10.25 4v8"),
        IconId::Diff => s("M8 3v6M5 6h6M5 13h6"),
        IconId::Retry => s("M13 8a5 5 0 1 1-1.5-3.5M13 3v2.5h-2.5"),
        IconId::Team => s(
            "M3.75 5.25a2.25 2.25 0 1 0 4.5 0a2.25 2.25 0 1 0-4.5 0zM1.75 12.75c.5-2.15 2-3.5 4.25-3.5s3.75 1.35 4.25 3.5M10.5 3.25a2 2 0 0 1 0 4M11.25 9.5c1.55.35 2.6 1.5 3 3.25",
        ),
        IconId::Chat => s(
            "M3 4.5A1.5 1.5 0 0 1 4.5 3h7A1.5 1.5 0 0 1 13 4.5v5a1.5 1.5 0 0 1-1.5 1.5H7l-3 2.5V11h-.5A1.5 1.5 0 0 1 3 9.5z",
        ),
        IconId::Star => {
            s("M8 2.5l1.7 3.4 3.8.6-2.7 2.7.6 3.8L8 11.2 4.6 13l.6-3.8L2.5 6.5l3.8-.6z")
        }
        IconId::Agent => s(
            "M3.5 6A1.5 1.5 0 0 1 5 4.5h6A1.5 1.5 0 0 1 12.5 6v5.5A1.5 1.5 0 0 1 11 13H5a1.5 1.5 0 0 1-1.5-1.5zM8 4.5V2.5M6.25 8.5v1M9.75 8.5v1",
        ),
        IconId::External => s("M5.5 10.5l5-5M6.5 5.5h4v4"),
        IconId::Reply => s("M7 4.5L3.5 8 7 11.5M4 8h5a3.5 3.5 0 0 1 3.5 3.5v1"),
        IconId::Maximize => s("M9.5 2.5h4v4M6.5 13.5h-4v-4M13.5 2.5L9 7M2.5 13.5L7 9"),
        IconId::Steps => IconSpec {
            stroke: "M4 3.2V12.8M8 3.6h5.5M8 8h5.5M8 12.4h5.5",
            fill: IconFill::Path(
                "M2.7 3.6a1.3 1.3 0 1 0 2.6 0a1.3 1.3 0 1 0-2.6 0zM2.7 8a1.3 1.3 0 1 0 2.6 0a1.3 1.3 0 1 0-2.6 0zM2.7 12.4a1.3 1.3 0 1 0 2.6 0a1.3 1.3 0 1 0-2.6 0z",
            ),
        },
        IconId::Unload => s("M8 3.5l4.25 5H3.75zM3.5 11.75h9"),
        IconId::Handoff => s("M3 8h7.5M7.5 4.75L10.75 8 7.5 11.25M13 3.5v9"),
        IconId::ArrowUp => s("M8 12.75v-9.5M4 7.25l4-4 4 4"),
        IconId::At => s(
            "M10.25 8a2.25 2.25 0 1 1-4.5 0a2.25 2.25 0 1 1 4.5 0zM10.25 8v1.25a1.5 1.5 0 0 0 3 0V8a5.25 5.25 0 1 0-2.1 4.2",
        ),
        IconId::Folder => s(
            "M2.5 4.5A1.25 1.25 0 0 1 3.75 3.25h2.6l1.4 1.5h4.5A1.25 1.25 0 0 1 13.5 6v5.75A1.25 1.25 0 0 1 12.25 13h-8.5A1.25 1.25 0 0 1 2.5 11.75z",
        ),
        IconId::Checklist => s(
            "M2.75 4.75l1.25 1.25 2.25-2.25M8.5 5h4.75M2.75 10.75l1.25 1.25 2.25-2.25M8.5 11h4.75",
        ),
        IconId::Lock => s(
            "M4.5 6.75h7A1.5 1.5 0 0 1 13 8.25v4A1.5 1.5 0 0 1 11.5 13.75h-7A1.5 1.5 0 0 1 3 12.25v-4A1.5 1.5 0 0 1 4.5 6.75zM5.5 6.75V4.5a2.5 2.5 0 0 1 5 0v2.25M8 9.75v1",
        ),
        IconId::Sun => s(
            "M5.25 8a2.75 2.75 0 1 0 5.5 0a2.75 2.75 0 1 0-5.5 0zM8 1.75V3M8 13v1.25M1.75 8H3M13 8h1.25M3.6 3.6l.9.9m7 7 .9.9m0-8.8-.9.9m-7 7-.9.9",
        ),
        IconId::Power => s("M8 2v5.5M4.25 4.5a5.25 5.25 0 1 0 7.5 0"),
    }
}

/// Exports the shared icon geometry for the browser's startup cache.
pub fn icon_specs_json() -> serde_json::Result<String> {
    let specs: BTreeMap<_, _> = IconId::ALL
        .iter()
        .map(|&id| (id.as_str(), icon_spec(id)))
        .collect();
    serde_json::to_string(&specs)
}

/// Standard icon line width in grid units.
pub const ICON_STROKE: f32 = 1.5;

/// SVG path data in CSS pixels. The host replays it through `Path2D`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PathData(String);

impl PathData {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn move_to(mut self, x: f32, y: f32) -> Self {
        self.push('M', &[x, y]);
        self
    }

    pub fn line_to(mut self, x: f32, y: f32) -> Self {
        self.push('L', &[x, y]);
        self
    }

    pub fn cubic_to(mut self, c1x: f32, c1y: f32, c2x: f32, c2y: f32, x: f32, y: f32) -> Self {
        self.push('C', &[c1x, c1y, c2x, c2y, x, y]);
        self
    }

    /// Starts a new subpath with a circular arc. Angles are in degrees, 0 points right and positive
    /// sweeps run clockwise on screen. A sweep of a full turn or more draws the whole circle.
    pub fn arc(mut self, cx: f32, cy: f32, r: f32, start_deg: f32, sweep_deg: f32) -> Self {
        let sweep = sweep_deg.clamp(-360.0, 360.0);
        let point = |deg: f32| {
            let rad = deg.to_radians();
            (cx + r * rad.cos(), cy + r * rad.sin())
        };
        let (x, y) = point(start_deg);
        self.push('M', &[x, y]);
        let clockwise = if sweep >= 0.0 { 1.0 } else { 0.0 };
        // One SVG arc cannot end where it starts, so a full turn is two half turns.
        let halves = if sweep.abs() >= 360.0 { 2 } else { 1 };
        let step = sweep / halves as f32;
        for half in 1..=halves {
            let (x, y) = point(start_deg + step * half as f32);
            let large = if step.abs() > 180.0 { 1.0 } else { 0.0 };
            self.push('A', &[r, r, 0.0, large, clockwise, x, y]);
        }
        self
    }

    pub fn close(mut self) -> Self {
        self.0.push('Z');
        self
    }

    fn push(&mut self, op: char, values: &[f32]) {
        self.0.push(op);
        for (idx, value) in values.iter().enumerate() {
            if idx > 0 {
                self.0.push(' ');
            }
            // Hundredths of a CSS pixel stay below a device pixel at every supported ratio.
            let rounded = (value * 100.0).round() / 100.0;
            let rounded = if rounded == 0.0 { 0.0 } else { rounded };
            self.0.push_str(&rounded.to_string());
        }
    }
}

/// Backdrop for one fragment of an inline code run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TextRunBackground {
    pub rect: Rect,
    pub color: String,
}

/// Semantic surface tiers matching the design system token ladder.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SurfaceTier {
    Canvas,
    Paper,
    Card,
    CardRaised,
}

/// Top of the host islands.
pub const HOST_ISLAND_TOP: f32 = 12.0;

pub use crate::theme::HOST_SAFE_BOTTOM;

/// Areas only the host draws in: the two top islands, the line below which plugin surfaces may
/// start, and the dock that holds the composer. Layout, hit testing and DOM clipping share it.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HostGeometry {
    pub left: Rect,
    pub right: Rect,
    pub safe_bottom: f32,
    pub dock: Rect,
}

impl Default for HostGeometry {
    fn default() -> Self {
        Self {
            left: Rect::default(),
            right: Rect::default(),
            safe_bottom: HOST_SAFE_BOTTOM,
            dock: Rect::default(),
        }
    }
}

impl HostGeometry {
    /// Clips a plugin rectangle so it starts below the islands. A rectangle that lies under the
    /// dock, which only stage panes do, also ends at the dock's top edge where the two overlap.
    pub fn clip_plugin_rect(&self, rect: Rect, viewport: Rect, under_dock: bool) -> Rect {
        let top = rect.y.max(self.safe_bottom);
        let mut bottom = rect.y + rect.h;
        let dock = self.dock;
        let overlaps_dock = under_dock
            && dock.w > 0.0
            && dock.h > 0.0
            && rect.x < dock.x + dock.w
            && rect.x + rect.w > dock.x
            && rect.y < dock.y + dock.h
            && bottom > dock.y;
        if overlaps_dock {
            bottom = bottom.min(dock.y);
        }
        Rect::new(rect.x, top, rect.w, (bottom - top).max(0.0)).intersect(viewport)
    }
}

/// Canvas a draw command lands on. The host stacks one canvas per layer, so overlay content can
/// change without repainting the content below it.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerId {
    #[default]
    Content,
    Overlay,
}

impl LayerId {
    const fn index(self) -> usize {
        match self {
            Self::Content => 0,
            Self::Overlay => 1,
        }
    }
}

/// Horizontal anchor of a text command at its `x`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextAlign {
    #[default]
    Left,
    Center,
    Right,
}

impl TextAlign {
    fn is_left(&self) -> bool {
        *self == Self::Left
    }
}

/// One color stop of a linear gradient. `offset` runs from 0 at the start point to 1 at the end.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GradientStop {
    pub offset: f32,
    pub color: String,
}

/// Low-level retained draw command executed by the browser Canvas/WebGL2 backend.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum DrawCommand {
    FillRect {
        rect: Rect,
        color: String,
        radius: f32,
    },
    StrokeRect {
        rect: Rect,
        color: String,
        width: f32,
        radius: f32,
        dashed: bool,
    },
    Line {
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        color: String,
        width: f32,
    },
    Text {
        x: f32,
        y: f32,
        text: String,
        color: String,
        size: f32,
        line_height: f32,
        mono: bool,
        weight: u16,
        italic: bool,
        max_width: Option<f32>,
        #[serde(default, skip_serializing_if = "TextAlign::is_left")]
        align: TextAlign,
    },
    /// Styled text positioned on its line's alphabetic baseline.
    TextRun {
        x: f32,
        baseline: f32,
        text: String,
        color: String,
        size: f32,
        mono: bool,
        weight: u16,
        background: Option<TextRunBackground>,
    },
    /// Raster blob drawn inside a target rectangle. `cover` fills the rectangle and crops the
    /// overflow instead of fitting inside it, and `radius` rounds the drawn area.
    Image {
        hash: String,
        rect: Rect,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        cover: bool,
        #[serde(default, skip_serializing_if = "is_zero")]
        radius: f32,
    },
    Spinner {
        cx: f32,
        cy: f32,
        radius: f32,
        color: String,
        phase_deg: f32,
    },
    /// Shadow of a rounded rectangle, painted only outside its outline so a translucent shape
    /// keeps its own interior. `blur` follows the CSS `box-shadow` blur radius.
    Shadow {
        rect: Rect,
        radius: f32,
        offset_y: f32,
        blur: f32,
        color: String,
    },
    /// Rectangle filled with a vertical gradient from `top` to `bottom`.
    GradientFill {
        rect: Rect,
        top: String,
        bottom: String,
    },
    /// One pixel edge inside a rounded rectangle, shaded from `top` to `bottom`.
    GradientStroke {
        rect: Rect,
        radius: f32,
        top: String,
        bottom: String,
    },
    /// SVG path data in CSS pixels. `stroke` is a line width with round caps and joins, and
    /// `None` fills the path.
    Path {
        d: String,
        color: String,
        stroke: Option<f32>,
    },
    /// Rounded rectangle filled with a linear gradient from `(x0, y0)` to `(x1, y1)` in CSS
    /// pixels. Fade masks, the code edge fade and progress tracks use it.
    LinearGradient {
        rect: Rect,
        radius: f32,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        stops: Vec<GradientStop>,
    },
    /// Stroked circular arc with round caps. Angles are in degrees, 0 points right and positive
    /// sweeps run clockwise on screen.
    Arc {
        cx: f32,
        cy: f32,
        radius: f32,
        start_deg: f32,
        sweep_deg: f32,
        color: String,
        width: f32,
    },
    /// Open polyline with round caps and joins, such as a sparkline.
    Polyline {
        points: Vec<[f32; 2]>,
        color: String,
        width: f32,
    },
    /// Status dot: a ring whose left part is filled by `fill` in `[0, 1]`. 0 is hollow, 0.5 is
    /// half filled and 1 is solid.
    Dot {
        cx: f32,
        cy: f32,
        radius: f32,
        color: String,
        fill: f32,
        width: f32,
    },
    /// Built-in icon scaled from its 16 px grid to the largest square centered in `rect`.
    /// `stroke` is the line width in grid units.
    Icon {
        id: IconId,
        rect: Rect,
        color: String,
        stroke: f32,
    },
    PushClip {
        rect: Rect,
    },
    PopClip,
    PushLayer {
        alpha: f32,
        scale: f32,
        origin_x: f32,
        origin_y: f32,
        offset_x: f32,
        offset_y: f32,
    },
    PopLayer,
}

/// Hover tooltip metadata attached to a hit region id.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TooltipSpec {
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keycap: Option<String>,
}

/// Complete frame output returned to the browser shell or test assertions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneFrame {
    pub width: f32,
    pub height: f32,
    pub dpr: f32,
    /// Commands for the content canvas.
    pub commands: Vec<DrawCommand>,
    /// Commands for the overlay canvas, painted above the content canvas.
    pub overlay: Vec<DrawCommand>,
    pub hit_regions: Vec<HitRegion>,
    pub dom_anchors: Vec<DomAnchor>,
    pub cursor: CursorKind,
    pub host: HostGeometry,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tooltips: BTreeMap<String, TooltipSpec>,
    /// Passive areas a context menu reads. They take no clicks and never reach the browser.
    #[serde(skip)]
    pub context_regions: Vec<ContextRegion>,
}

/// A passive area whose content a context menu can act on, such as a reply, a code block or a
/// table. It stays out of `hit_regions`, so it never blocks a touch target or a text drag.
#[derive(Clone, Debug, PartialEq)]
pub struct ContextRegion {
    pub rect: Rect,
    pub kind: ContextKind,
    pub payload: String,
    /// The number of hit regions pushed before the area's content. A hit region at or above this
    /// index lies inside or over the area.
    pub z: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextKind {
    /// A reply block, with the payload `turn:block`.
    Message,
    /// A code block, with its source as the payload.
    Code,
    /// A table, with its Markdown as the payload.
    Table,
}

impl SceneFrame {
    /// Every command in paint order: the content canvas, then the overlay canvas.
    pub fn all_commands(&self) -> impl Iterator<Item = &DrawCommand> {
        self.commands.iter().chain(&self.overlay)
    }
}

/// A clip or layer that is open on the active canvas.
#[derive(Clone, Debug)]
enum Scope {
    /// `active` is the clip intersected with its parents, `rect` the rectangle as drawn.
    Clip { active: Rect, rect: Rect },
    Layer(DrawCommand),
}

/// Snapshot of `SceneBuilder` buffers for transactional slot rollback.
#[derive(Clone, Debug)]
pub struct SceneCheckpoint {
    queue_lens: [usize; 2],
    hit_regions_len: usize,
    context_regions_len: usize,
    dom_anchors_len: usize,
    layer: LayerId,
    scopes: Vec<Scope>,
    cursor: CursorKind,
}

/// How the scene paints hover and press on a pointer hit region that has no hover of its own.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum HitHoverStyle {
    /// Icon keys, chips, menu rows, list rows and outlined buttons: the palette `hover` fill, then
    /// the palette `sel` fill on press, at the control's own radius.
    Neutral { radius: f32 },
    /// Solid primary buttons: 10% white over the fill on hover and 10% black on press.
    Solid { radius: f32 },
    /// Controls that draw their own hover and use the palette fill on press.
    PressOnly { radius: f32 },
    /// Regions such as scrims, scroll areas and whole cards.
    None,
}

impl HitHoverStyle {
    /// The style of a pointer hit region that registers none.
    pub const DEFAULT: Self = Self::Neutral { radius: 6.0 };
}

const NO_HOVER: Color = Color::rgba(0, 0, 0, 0);
const SOLID_HOVER: Color = Color::rgba(255, 255, 255, 26);
const SOLID_PRESS: Color = Color::rgba(0, 0, 0, 26);

#[derive(Debug)]
struct SelectableText {
    clip_depth: usize,
    owner: (i64, u32),
    spans: Vec<TextSpanBox>,
}

/// Accumulates layered draw commands, interactive hit regions, and DOM overlay anchors.
#[derive(Debug)]
pub struct SceneBuilder {
    width: f32,
    height: f32,
    dpr: f32,
    host: HostGeometry,
    under_dock: bool,
    layer: LayerId,
    queues: [Vec<DrawCommand>; 2],
    hit_regions: Vec<HitRegion>,
    context_regions: Vec<ContextRegion>,
    dom_anchors: Vec<DomAnchor>,
    /// Clips and layers open on the active canvas. Only the active canvas has open scopes.
    scopes: Vec<Scope>,
    cursor: CursorKind,
    interaction: BTreeMap<String, ControlMotion>,
    hit_hover: BTreeMap<String, HitHoverStyle>,
    hover_fill: Color,
    press_fill: Color,
    inert_hit_depth: usize,
    tooltips: BTreeMap<String, TooltipSpec>,
    selectable: Option<SelectableText>,
}

impl SceneBuilder {
    /// Creates a new scene frame builder for a viewport of `(width, height)` at `dpr`.
    pub fn new(width: f32, height: f32, dpr: f32) -> Self {
        Self {
            width: width.max(0.0),
            height: height.max(0.0),
            dpr: if dpr.is_finite() && dpr > 0.0 {
                dpr
            } else {
                1.0
            },
            host: HostGeometry::default(),
            under_dock: false,
            layer: LayerId::Content,
            queues: [Vec::new(), Vec::new()],
            hit_regions: Vec::new(),
            context_regions: Vec::new(),
            dom_anchors: Vec::new(),
            scopes: Vec::new(),
            cursor: CursorKind::Default,
            interaction: BTreeMap::new(),
            hit_hover: BTreeMap::new(),
            hover_fill: Color::rgba(0, 0, 0, 0),
            press_fill: Color::rgba(0, 0, 0, 0),
            inert_hit_depth: 0,
            tooltips: BTreeMap::new(),
            selectable: None,
        }
    }

    /// Runs `f` with hit region and tooltip registration suppressed (for example during exit
    /// animations). Does not affect `push_anchor`.
    pub fn with_hits_inert<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        self.inert_hit_depth += 1;
        let out = f(self);
        self.inert_hit_depth -= 1;
        out
    }

    /// Registers tooltip metadata for `hit_id` unless hit registration is currently inert.
    pub fn tooltip(
        &mut self,
        hit_id: impl Into<String>,
        label: impl Into<String>,
        keycap: Option<&str>,
    ) {
        if self.inert_hit_depth != 0 {
            return;
        }
        self.tooltips.insert(
            hit_id.into(),
            TooltipSpec {
                label: label.into(),
                keycap: keycap.map(ToOwned::to_owned),
            },
        );
    }

    /// Attaches the current frame's interactive hover/press snapshot.
    pub fn set_interaction(&mut self, interaction: BTreeMap<String, ControlMotion>) {
        self.interaction = interaction;
    }

    /// Sets the palette fills that `HitHoverStyle::Neutral` paints on hover and on press.
    pub fn set_palette_hover(&mut self, hover: Color, active: Color) {
        self.hover_fill = hover;
        self.press_fill = active;
    }

    /// Returns the eased hover/press progress for `id`.
    pub fn motion(&self, id: &str) -> ControlMotion {
        self.interaction.get(id).copied().unwrap_or_default()
    }

    /// Sets how `push_hit` paints hover and press for the pointer hit region `id`.
    pub fn set_hit_hover(&mut self, id: &str, style: HitHoverStyle) {
        if self.inert_hit_depth == 0 {
            self.hit_hover.insert(id.to_owned(), style);
        }
    }

    /// Marks `id` as drawing its own hover with the default press feedback.
    pub fn mark_hit_styled(&mut self, id: &str) {
        self.mark_hit_styled_with_radius(id, 6.0);
    }

    /// Uses the control's own radius for its default press feedback.
    pub fn mark_hit_styled_with_radius(&mut self, id: &str, radius: f32) {
        self.set_hit_hover(id, HitHoverStyle::PressOnly { radius });
    }

    /// Paints a semantic surface according to the design system material ladder.
    pub fn surface(
        &mut self,
        rect: Rect,
        radius: f32,
        tier: SurfaceTier,
        theme: &ThemeTokenStore,
        mode: ThemeMode,
    ) {
        match tier {
            SurfaceTier::Canvas => self.fill_rect(rect, theme.color(mode, "canvas"), radius),
            SurfaceTier::Paper => self.fill_rect(rect, theme.color(mode, "paper"), radius),
            SurfaceTier::Card => {
                self.fill_rect(rect, theme.color(mode, "card"), radius);
                self.stroke_rect(rect, theme.color(mode, "sep"), 0.5, radius, false);
            }
            SurfaceTier::CardRaised => {
                let shadow = match mode {
                    ThemeMode::Light => Color::rgba(13, 23, 32, 26),
                    ThemeMode::Dark => Color::rgba(0, 0, 0, 102),
                };
                self.shadow(rect, radius, 0.5, 1.5, shadow);
                self.fill_rect(rect, theme.color(mode, "card-raised"), radius);
                self.stroke_rect(rect, theme.color(mode, "sep-strong"), 0.5, radius, false);
            }
        }
    }

    fn emit(&mut self, command: DrawCommand) {
        if let Some(queue) = self.queues.get_mut(self.layer.index()) {
            queue.push(command);
        }
    }

    /// Canvas that receives the commands drawn from now on.
    pub fn layer(&self) -> LayerId {
        self.layer
    }

    pub fn has_overlay(&self) -> bool {
        self.queues
            .get(LayerId::Overlay.index())
            .is_some_and(|queue| !queue.is_empty())
    }

    /// Moves drawing to `layer`. Open clips and layers move with it: they close on the canvas left
    /// behind and reopen on `layer`, so pops stay balanced on each canvas.
    pub fn set_layer(&mut self, layer: LayerId) {
        if layer == self.layer {
            return;
        }
        let scopes = std::mem::take(&mut self.scopes);
        for scope in scopes.iter().rev() {
            self.emit(match scope {
                Scope::Clip { .. } => DrawCommand::PopClip,
                Scope::Layer(_) => DrawCommand::PopLayer,
            });
        }
        self.layer = layer;
        for scope in &scopes {
            self.emit(match scope {
                Scope::Clip { rect, .. } => DrawCommand::PushClip { rect: *rect },
                Scope::Layer(push) => push.clone(),
            });
        }
        self.scopes = scopes;
    }

    fn active_clip(&self) -> Option<Rect> {
        self.scopes.iter().rev().find_map(|scope| match scope {
            Scope::Clip { active, .. } => Some(*active),
            Scope::Layer(_) => None,
        })
    }

    /// Starts a transformed / translucent drawing layer. Pair with `pop_layer`.
    pub fn push_layer(&mut self, alpha: f32, scale: f32, origin: (f32, f32), offset: (f32, f32)) {
        let push = DrawCommand::PushLayer {
            alpha: alpha.clamp(0.0, 1.0),
            scale: scale.clamp(0.5, 2.0),
            origin_x: origin.0,
            origin_y: origin.1,
            offset_x: offset.0,
            offset_y: offset.1,
        };
        self.scopes.push(Scope::Layer(push.clone()));
        self.emit(push);
    }

    pub fn pop_layer(&mut self) {
        if let Some(idx) = self
            .scopes
            .iter()
            .rposition(|scope| matches!(scope, Scope::Layer(_)))
        {
            self.scopes.remove(idx);
            self.emit(DrawCommand::PopLayer);
        }
    }

    /// Returns the visible viewport bounds of a rectangle drawn in the current scopes.
    pub fn visible_rect(&self, rect: Rect) -> Option<Rect> {
        let mut bounds = rect.snap(self.dpr);
        for scope in self.scopes.iter().rev() {
            match scope {
                Scope::Clip { rect, .. } => bounds = bounds.intersect(*rect),
                Scope::Layer(DrawCommand::PushLayer {
                    alpha, scale, origin_x, origin_y, offset_x, offset_y,
                }) => {
                    if *alpha == 0.0 {
                        return None;
                    }
                    bounds = Rect::new(
                        origin_x + (bounds.x - origin_x) * scale + offset_x,
                        origin_y + (bounds.y - origin_y) * scale + offset_y,
                        bounds.w * scale,
                        bounds.h * scale,
                    );
                }
                Scope::Layer(_) => unreachable!("layer scope stores PushLayer"),
            }
            if bounds.w <= 0.0 || bounds.h <= 0.0 {
                return None;
            }
        }
        bounds = bounds.intersect(Rect::new(0.0, 0.0, self.width, self.height));
        (bounds.w > 0.0 && bounds.h > 0.0).then_some(bounds)
    }

    pub fn viewport_width(&self) -> f32 {
        self.width
    }

    pub fn viewport_height(&self) -> f32 {
        self.height
    }

    pub fn dpr(&self) -> f32 {
        self.dpr
    }

    /// Sets the host areas that clip plugin surfaces. Call it before the first surface anchor.
    pub fn set_host_geometry(&mut self, host: HostGeometry) {
        self.host = host;
    }

    pub fn host_geometry(&self) -> HostGeometry {
        self.host
    }

    /// Marks the surfaces anchored from now on as lying under the dock, as stage panes do.
    /// Sidebars, drawers and the bottom panel are not.
    pub fn set_under_dock(&mut self, under_dock: bool) {
        self.under_dock = under_dock;
    }

    pub fn clip_depth(&self) -> usize {
        self.scopes
            .iter()
            .filter(|scope| matches!(scope, Scope::Clip { .. }))
            .count()
    }

    pub fn checkpoint(&self) -> SceneCheckpoint {
        SceneCheckpoint {
            queue_lens: [self.queues[0].len(), self.queues[1].len()],
            hit_regions_len: self.hit_regions.len(),
            context_regions_len: self.context_regions.len(),
            dom_anchors_len: self.dom_anchors.len(),
            layer: self.layer,
            scopes: self.scopes.clone(),
            cursor: self.cursor,
        }
    }

    /// Captures the balanced drawing commands added to the current layer since `start`.
    pub fn draw_snapshot(&self, start: &SceneCheckpoint) -> Vec<DrawCommand> {
        let layer = self.layer.index();
        self.queues[layer][start.queue_lens[layer]..].to_vec()
    }

    /// Replays a paint snapshot without restoring its hits, tooltips or DOM anchors.
    pub fn replay_draws(&mut self, commands: &[DrawCommand]) {
        self.queues[self.layer.index()].extend_from_slice(commands);
    }

    pub fn rollback(&mut self, cp: SceneCheckpoint) {
        for (queue, len) in self.queues.iter_mut().zip(cp.queue_lens) {
            queue.truncate(len);
        }
        self.hit_regions.truncate(cp.hit_regions_len);
        self.context_regions.truncate(cp.context_regions_len);
        self.dom_anchors.truncate(cp.dom_anchors_len);
        self.layer = cp.layer;
        self.scopes = cp.scopes;
        self.cursor = cp.cursor;
    }

    pub fn fill_rect(&mut self, rect: Rect, color: Color, radius: f32) {
        if let Some(command) = self.fill_rect_command(rect, color, radius) {
            self.emit(command);
        }
    }

    /// Fills behind content painted since the checkpoint, in its original layer and clip.
    pub fn fill_rect_before(&mut self, start: &SceneCheckpoint, rect: Rect, color: Color, radius: f32) {
        if let Some(command) = self.fill_rect_command(rect, color, radius) {
            let layer = start.layer.index();
            self.queues[layer].insert(start.queue_lens[layer], command);
        }
    }

    fn fill_rect_command(&self, rect: Rect, color: Color, radius: f32) -> Option<DrawCommand> {
        if rect.w <= 0.0 || rect.h <= 0.0 || color.a == 0 {
            return None;
        }
        Some(DrawCommand::FillRect {
            rect: rect.snap(self.dpr),
            color: color.to_css(),
            radius: radius.max(0.0),
        })
    }

    fn stroke_width(&self, width: f32) -> (f32, f32) {
        let dev_px = (width * self.dpr).round().max(1.0);
        let half = if (dev_px as i32) % 2 == 1 { 0.5 } else { 0.0 };
        (dev_px / self.dpr, half)
    }

    pub fn stroke_rect(&mut self, rect: Rect, color: Color, width: f32, radius: f32, dashed: bool) {
        if rect.w <= 0.0 || rect.h <= 0.0 || color.a == 0 || width <= 0.0 {
            return;
        }
        let (width, half) = self.stroke_width(width);
        let inset = half / self.dpr;
        self.emit(DrawCommand::StrokeRect {
            rect: rect.snap(self.dpr).inset(inset, inset),
            color: color.to_css(),
            width,
            radius: (radius - inset).max(0.0),
            dashed,
        });
    }

    pub fn line(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, color: Color, width: f32) {
        if color.a == 0 || width <= 0.0 {
            return;
        }
        let (x1, y1, x2, y2, width) =
            if (y1 - y2).abs() < 1e-4 {
                let (width, half) = self.stroke_width(width);
                let y = ((y1 * self.dpr).floor() + half) / self.dpr;
                (x1, y, x2, y, width)
            } else if (x1 - x2).abs() < 1e-4 {
                let (width, half) = self.stroke_width(width);
                let x = ((x1 * self.dpr).floor() + half) / self.dpr;
                (x, y1, x, y2, width)
            } else {
                (x1, y1, x2, y2, width)
            };
        self.emit(DrawCommand::Line {
            x1,
            y1,
            x2,
            y2,
            color: color.to_css(),
            width,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn text(
        &mut self,
        x: f32,
        y: f32,
        text: impl Into<String>,
        color: Color,
        size: f32,
        line_height: f32,
        mono: bool,
        weight: FontWeight,
        italic: bool,
        max_width: Option<f32>,
    ) {
        if color.a == 0 {
            return;
        }
        self.emit(DrawCommand::Text {
            x,
            y,
            text: text.into(),
            color: color.to_css(),
            size,
            line_height,
            mono,
            weight: weight as u16,
            italic,
            max_width,
            align: TextAlign::Left,
        });
    }

    /// Capture selected text calls within the stream. Clips opened after this point apply to
    /// each fragment. The outer viewport clip stays separate so scrolling keeps offscreen text.
    pub fn begin_selectable_text(&mut self) {
        self.selectable = Some(SelectableText {
            clip_depth: self.scopes.len(),
            owner: (0, 0),
            spans: Vec::new(),
        });
    }

    pub fn set_selectable_owner(&mut self, turn: i64, block: u32) {
        if let Some(text) = &mut self.selectable {
            text.owner = (turn, block);
        }
    }

    pub fn take_selectable_text(&mut self) -> Vec<TextSpanBox> {
        self.selectable.take().map_or_else(Vec::new, |text| text.spans)
    }

    pub fn selectable_len(&self) -> usize {
        self.selectable.as_ref().map_or(0, |text| text.spans.len())
    }

    /// Set the separator after the last fragment painted since `start`.
    pub fn selectable_break(&mut self, start: usize, after: SpanBreak) {
        if let Some(text) = &mut self.selectable
            && text.spans.len() > start
            && let Some(last) = text.spans.last_mut()
        {
            last.break_after = after;
        }
    }

    pub fn record_selectable_text(
        &mut self,
        rect: Rect,
        text: &str,
        measurer: &dyn crate::text::TextMeasurer,
        metrics: crate::text::TypeMetrics,
        weight: FontWeight,
    ) {
        let Some(capture) = &mut self.selectable else {
            return;
        };
        let clip = self.scopes.iter().skip(capture.clip_depth).filter_map(|scope| match scope {
            Scope::Clip { rect, .. } => Some(*rect),
            Scope::Layer(_) => None,
        }).reduce(Rect::intersect);
        if clip.is_some_and(|clip| rect.y + rect.h <= clip.y || rect.y >= clip.y + clip.h) {
            return;
        }
        let mut span = TextSpanBox::measured(
            rect, text, measurer, metrics.size, metrics.mono, weight, SpanBreak::None,
        );
        span.clip = clip;
        span.owner = capture.owner;
        capture.spans.push(span);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn selectable_text(
        &mut self,
        rect: Rect,
        text: &str,
        color: Color,
        measurer: &dyn crate::text::TextMeasurer,
        metrics: crate::text::TypeMetrics,
        weight: FontWeight,
        italic: bool,
        max_width: Option<f32>,
    ) {
        self.text(
            rect.x, rect.y, text, color, metrics.size, rect.h, metrics.mono, weight, italic, max_width,
        );
        self.record_selectable_text(rect, text, measurer, metrics, weight);
    }

    /// Draws one line of text inside `rect`: vertically centered on its cap height, placed by
    /// `align` and ending in an ellipsis when it is wider than `rect`.
    #[allow(clippy::too_many_arguments)]
    pub fn label(
        &mut self,
        rect: Rect,
        text: impl Into<String>,
        color: Color,
        size: f32,
        mono: bool,
        weight: FontWeight,
        align: TextAlign,
    ) {
        let rect = rect.snap(self.dpr);
        if color.a == 0 || rect.w <= 0.0 || rect.h <= 0.0 {
            return;
        }
        let x = match align {
            TextAlign::Left => rect.x,
            TextAlign::Center => rect.x + rect.w * 0.5,
            TextAlign::Right => rect.x + rect.w,
        };
        self.emit(DrawCommand::Text {
            x,
            y: rect.y,
            text: text.into(),
            color: color.to_css(),
            size,
            line_height: rect.h,
            mono,
            weight: weight as u16,
            italic: false,
            max_width: Some(rect.w),
            align,
        });
    }

    pub fn spinner(&mut self, cx: f32, cy: f32, radius: f32, color: Color, phase_deg: f32) {
        if color.a == 0 || radius <= 0.0 {
            return;
        }
        self.emit(DrawCommand::Spinner {
            cx,
            cy,
            radius,
            color: color.to_css(),
            phase_deg,
        });
    }

    /// Places the fragments of a laid-out line at the same baseline.
    pub fn text_run_line(&mut self, mut x: f32, y: f32, line: &TextRunLine<'_>) {
        let baseline = y + line.baseline;
        for span in &line.runs {
            let run = span.run;
            let inset = if run.background.is_some() {
                INLINE_CODE_PADDING
            } else {
                0.0
            };
            let background = run.background.map(|color| TextRunBackground {
                rect: Rect::new(x, y, span.width, line.height),
                color: color.to_css(),
            });
            self.emit(DrawCommand::TextRun {
                x: x + inset,
                baseline,
                text: run.text.to_owned(),
                color: run.color.to_css(),
                size: run.metrics.size,
                mono: run.metrics.mono,
                weight: run.weight as u16,
                background,
            });
            x += span.width;
        }
    }

    /// Draws an attachment by its canonical SHA3-256 content handle.
    pub fn image(&mut self, hash: &str, rect: Rect) {
        self.image_with(hash, rect, false, 0.0);
    }

    /// Draws an attachment that fills `rect`, cropped to it with corners of `radius`.
    pub fn image_cover(&mut self, hash: &str, rect: Rect, radius: f32) {
        self.image_with(hash, rect, true, radius);
    }

    pub fn image_contain(&mut self, hash: &str, rect: Rect, radius: f32) {
        self.image_with(hash, rect, false, radius);
    }

    fn image_with(&mut self, hash: &str, rect: Rect, cover: bool, radius: f32) {
        if hash.len() != 64
            || !hash
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            || ![rect.x, rect.y, rect.w, rect.h]
                .into_iter()
                .all(f32::is_finite)
            || rect.w <= 0.0
            || rect.h <= 0.0
        {
            return;
        }
        self.emit(DrawCommand::Image {
            hash: hash.to_owned(),
            rect: rect.snap(self.dpr),
            cover,
            radius: if radius.is_finite() { radius.max(0.0) } else { 0.0 },
        });
    }

    /// Adds an outer shadow below the shape drawn after it. Draw one layer per call.
    pub fn shadow(&mut self, rect: Rect, radius: f32, offset_y: f32, blur: f32, color: Color) {
        let blur = blur.max(0.0);
        if rect.w <= 0.0 || rect.h <= 0.0 || color.a == 0 || (blur == 0.0 && offset_y == 0.0) {
            return;
        }
        self.emit(DrawCommand::Shadow {
            rect: rect.snap(self.dpr),
            radius: radius.max(0.0),
            offset_y,
            blur,
            color: color.to_css(),
        });
    }

    pub fn gradient_fill(&mut self, rect: Rect, top: Color, bottom: Color) {
        if rect.w <= 0.0 || rect.h <= 0.0 || (top.a == 0 && bottom.a == 0) {
            return;
        }
        self.emit(DrawCommand::GradientFill {
            rect: rect.snap(self.dpr),
            top: top.to_css(),
            bottom: bottom.to_css(),
        });
    }

    pub fn gradient_stroke(&mut self, rect: Rect, radius: f32, top: Color, bottom: Color) {
        if rect.w <= 0.0 || rect.h <= 0.0 || (top.a == 0 && bottom.a == 0) {
            return;
        }
        self.emit(DrawCommand::GradientStroke {
            rect: rect.snap(self.dpr),
            radius: radius.max(0.0),
            top: top.to_css(),
            bottom: bottom.to_css(),
        });
    }

    /// Fills `rect` with a linear gradient from `from` to `to`. Stops are `(offset, color)` pairs
    /// with offsets in `[0, 1]`.
    pub fn linear_gradient(
        &mut self,
        rect: Rect,
        radius: f32,
        from: (f32, f32),
        to: (f32, f32),
        stops: &[(f32, Color)],
    ) {
        if rect.w <= 0.0
            || rect.h <= 0.0
            || stops.len() < 2
            || stops.iter().all(|(_, color)| color.a == 0)
            || ![from.0, from.1, to.0, to.1].into_iter().all(f32::is_finite)
        {
            return;
        }
        let stops = stops
            .iter()
            .map(|(offset, color)| GradientStop {
                offset: offset.clamp(0.0, 1.0),
                color: color.to_css(),
            })
            .collect();
        self.emit(DrawCommand::LinearGradient {
            rect: rect.snap(self.dpr),
            radius: radius.max(0.0),
            x0: from.0,
            y0: from.1,
            x1: to.0,
            y1: to.1,
            stops,
        });
    }

    /// Strokes a circular arc. See `DrawCommand::Arc` for the angle convention.
    #[allow(clippy::too_many_arguments)]
    pub fn arc(
        &mut self,
        cx: f32,
        cy: f32,
        radius: f32,
        start_deg: f32,
        sweep_deg: f32,
        color: Color,
        width: f32,
    ) {
        if color.a == 0 || radius <= 0.0 || width <= 0.0 || sweep_deg == 0.0 {
            return;
        }
        self.emit(DrawCommand::Arc {
            cx,
            cy,
            radius,
            start_deg,
            sweep_deg: sweep_deg.clamp(-360.0, 360.0),
            color: color.to_css(),
            width,
        });
    }

    /// Strokes an open polyline through `points`.
    pub fn polyline(&mut self, points: &[(f32, f32)], color: Color, width: f32) {
        if points.len() < 2 || color.a == 0 || width <= 0.0 {
            return;
        }
        let points: Vec<[f32; 2]> = points
            .iter()
            .filter(|(x, y)| x.is_finite() && y.is_finite())
            .map(|&(x, y)| [round2(x), round2(y)])
            .collect();
        if points.len() < 2 {
            return;
        }
        self.emit(DrawCommand::Polyline {
            points,
            color: color.to_css(),
            width,
        });
    }

    /// Draws `values` as a sparkline across `rect`, oldest on the left. The lowest value touches
    /// the bottom edge and the highest the top edge, with half the line width kept inside.
    pub fn sparkline(&mut self, rect: Rect, values: &[f32], color: Color, width: f32) {
        let values: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
        if values.len() < 2 || rect.w <= 0.0 || rect.h <= 0.0 {
            return;
        }
        let lo = values.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let inner = rect.inset(0.0, width * 0.5);
        let step = rect.w / (values.len() - 1) as f32;
        let points: Vec<(f32, f32)> = values
            .iter()
            .enumerate()
            .map(|(idx, value)| {
                let t = if hi > lo { (value - lo) / (hi - lo) } else { 0.5 };
                (rect.x + step * idx as f32, inner.y + inner.h * (1.0 - t))
            })
            .collect();
        self.polyline(&points, color, width);
    }

    /// Draws a status dot. `fill` is the filled share from the left: 0 hollow, 0.5 half, 1 solid.
    pub fn dot(&mut self, cx: f32, cy: f32, radius: f32, color: Color, fill: f32, width: f32) {
        if color.a == 0 || radius <= 0.0 || !fill.is_finite() {
            return;
        }
        self.emit(DrawCommand::Dot {
            cx,
            cy,
            radius,
            color: color.to_css(),
            fill: fill.clamp(0.0, 1.0),
            width: width.max(0.0),
        });
    }

    pub fn path(&mut self, path: &PathData, color: Color, stroke: Option<f32>) {
        if path.is_empty() || color.a == 0 || stroke.is_some_and(|width| width <= 0.0) {
            return;
        }
        self.emit(DrawCommand::Path {
            d: path.as_str().to_owned(),
            color: color.to_css(),
            stroke,
        });
    }

    pub fn icon(&mut self, id: IconId, rect: Rect, color: Color, stroke: f32) {
        if rect.w <= 0.0 || rect.h <= 0.0 || color.a == 0 || stroke <= 0.0 {
            return;
        }
        self.emit(DrawCommand::Icon {
            id,
            rect: rect.snap(self.dpr),
            color: color.to_css(),
            stroke,
        });
    }

    pub fn push_clip(&mut self, rect: Rect) {
        let snapped = rect.snap(self.dpr);
        let active = match self.active_clip() {
            Some(parent) => parent.intersect(snapped),
            None => snapped,
        };
        self.scopes.push(Scope::Clip {
            active,
            rect: snapped,
        });
        self.emit(DrawCommand::PushClip { rect: snapped });
    }

    pub fn pop_clip(&mut self) {
        if let Some(idx) = self
            .scopes
            .iter()
            .rposition(|scope| matches!(scope, Scope::Clip { .. }))
        {
            self.scopes.remove(idx);
            self.emit(DrawCommand::PopClip);
        }
    }

    /// Registers a hit region clipped to the active clip, so a row scrolled out of its container
    /// cannot take a click meant for the chrome around it. A region clipped away is dropped.
    pub fn push_hit(&mut self, mut region: HitRegion) {
        if self.inert_hit_depth != 0 {
            return;
        }
        if let Some(clip) = self.active_clip() {
            region.rect = region.rect.intersect(clip);
            if region.rect.w <= 0.0 || region.rect.h <= 0.0 {
                return;
            }
        }
        let style = self
            .hit_hover
            .get(&region.id)
            .copied()
            .unwrap_or(HitHoverStyle::DEFAULT);
        let fills = match style {
            HitHoverStyle::Neutral { radius } => Some((self.hover_fill, self.press_fill, radius)),
            HitHoverStyle::Solid { radius } => Some((SOLID_HOVER, SOLID_PRESS, radius)),
            HitHoverStyle::PressOnly { radius } => Some((NO_HOVER, self.press_fill, radius)),
            HitHoverStyle::None => None,
        };
        if region.cursor == CursorKind::Pointer
            && let Some((hover, press, radius)) = fills
            && let Some(motion) = self.interaction.get(&region.id).copied()
        {
            // Press replaces hover instead of stacking on it.
            let hover_alpha = motion.hover * (1.0 - motion.press);
            if hover_alpha > 0.001 && hover.a != 0 {
                self.fill_rect(region.rect, hover.faded(hover_alpha), radius);
            }
            if motion.press > 0.001 {
                self.fill_rect(region.rect, press.faded(motion.press), radius);
            }
        }
        self.hit_regions.push(region);
    }

    /// Registers a passive context area clipped like a hit region. `z` is `hit_count()` from
    /// before the area's content was painted.
    pub fn push_context(&mut self, rect: Rect, kind: ContextKind, payload: impl Into<String>, z: usize) {
        if self.inert_hit_depth != 0 {
            return;
        }
        let rect = self.active_clip().map_or(rect, |clip| rect.intersect(clip));
        if rect.w > 0.0 && rect.h > 0.0 {
            self.context_regions.push(ContextRegion { rect, kind, payload: payload.into(), z });
        }
    }

    /// Number of hit regions pushed so far.
    pub fn hit_count(&self) -> usize {
        self.hit_regions.len()
    }

    /// Keeps or rewrites the hit regions pushed after `start`. A read only view uses it to drop
    /// every action it does not allow.
    pub fn retain_hits_from(&mut self, start: usize, mut keep: impl FnMut(&mut HitRegion) -> bool) {
        let mut idx = start;
        while idx < self.hit_regions.len() {
            let retained = self.hit_regions.get_mut(idx).is_some_and(&mut keep);
            if retained {
                idx += 1;
            } else {
                self.hit_regions.remove(idx);
                for region in self.context_regions.iter_mut().filter(|region| region.z > idx) {
                    region.z -= 1;
                }
            }
        }
    }

    /// Intersects `anchor.rect` with the active clip stack and the host areas: below the
    /// islands and above the dock.
    pub fn push_anchor(&mut self, mut anchor: DomAnchor) {
        let viewport = Rect::new(0.0, 0.0, self.width, self.height);
        let mut clipped = match anchor.kind {
            DomAnchorKind::ComposerTextarea | DomAnchorKind::EphemeralInput { .. } => {
                anchor.rect.intersect(viewport)
            }
            DomAnchorKind::SurfaceIframe { .. } => {
                self.host
                    .clip_plugin_rect(anchor.rect, viewport, self.under_dock)
            }
        };
        if let Some(active_clip) = self.active_clip() {
            clipped = clipped.intersect(active_clip);
        }
        anchor.rect = clipped;
        if clipped.w <= 0.0 || clipped.h < 16.0 {
            anchor.visible = false;
        }
        self.dom_anchors.push(anchor);
    }

    pub fn set_cursor(&mut self, cursor: CursorKind) {
        self.cursor = cursor;
    }

    pub fn finish(self) -> SceneFrame {
        debug_assert_eq!(self.inert_hit_depth, 0, "finish while hit registration is inert");
        let [commands, overlay] = self.queues;
        SceneFrame {
            width: self.width,
            height: self.height,
            dpr: self.dpr,
            commands,
            overlay,
            hit_regions: self.hit_regions,
            dom_anchors: self.dom_anchors,
            cursor: self.cursor,
            host: self.host,
            tooltips: self.tooltips,
            context_regions: self.context_regions,
        }
    }
}

// Serde's `skip_serializing_if` passes a reference.
#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_zero(value: &f32) -> bool {
    *value == 0.0
}

/// Rounds to hundredths of a CSS pixel, below a device pixel at every supported ratio.
fn round2(value: f32) -> f32 {
    let rounded = (value * 100.0).round() / 100.0;
    if rounded == 0.0 { 0.0 } else { rounded }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hairline_rectangles_and_axis_lines_cover_one_device_pixel() {
        let ink = Color::rgb(0, 0, 0);
        for (dpr, width, offset) in [(1.0, 1.0, 0.5), (2.0, 0.5, 0.25)] {
            let mut scene = SceneBuilder::new(120.0, 80.0, dpr);
            let outer = Rect::new(10.0, 12.0, 20.0, 24.0);
            scene.stroke_rect(outer, ink, 0.5, 4.0, false);
            scene.line(4.0, 12.0, 20.0, 12.0, ink, 0.5);
            scene.line(10.5, 4.0, 10.5, 24.0, ink, 0.5);
            scene.line(4.0, 4.0, 20.0, 20.0, ink, 0.5);
            let frame = scene.finish();
            assert!(matches!(&frame.commands[0], DrawCommand::StrokeRect {
                rect, width: w, radius, ..
            } if *rect == outer.inset(offset, offset) && *w == width && *radius == 4.0 - offset));
            assert!(matches!(&frame.commands[1], DrawCommand::Line { y1, y2, width: w, .. }
                if *y1 == 12.0 + offset && y1 == y2 && *w == width));
            let x = (10.5_f32 * dpr).floor() / dpr + offset;
            assert!(matches!(&frame.commands[2], DrawCommand::Line { x1, x2, width: w, .. }
                if *x1 == x && x1 == x2 && *w == width));
            assert!(matches!(&frame.commands[3], DrawCommand::Line { x1: 4.0, y1: 4.0, x2: 20.0, y2: 20.0, width: 0.5, .. }));
        }
    }

    #[test]
    fn label_shares_the_device_pixel_frame_of_fills_strokes_and_icons() {
        let ink = Color::rgb(0, 0, 0);
        for dpr in [1.0, 2.0] {
            for rect in [Rect::new(10.5, 50.5, 34.0, 22.0), Rect::new(7.25, 6.5, 40.0, 26.0)] {
                let mut scene = SceneBuilder::new(120.0, 120.0, dpr);
                scene.fill_rect(rect, ink, 6.0);
                scene.stroke_rect(rect, ink, 2.0, 6.0, false);
                scene.icon(IconId::ChevDown, rect, ink, 1.5);
                scene.label(rect, "60%", ink, 11.0, true, FontWeight::Regular, TextAlign::Center);
                scene.label(rect, "60%", ink, 11.0, true, FontWeight::Regular, TextAlign::Left);
                let frame = scene.finish();
                let snapped = rect.snap(dpr);
                let [DrawCommand::FillRect { rect: fill, .. }, DrawCommand::StrokeRect { rect: stroke, .. },
                    DrawCommand::Icon { rect: icon, .. },
                    DrawCommand::Text { x: center, y, line_height, max_width, .. },
                    DrawCommand::Text { x: left, .. }] = frame.commands.as_slice()
                else {
                    panic!("unexpected commands {:?}", frame.commands);
                };
                assert_eq!((*fill, *stroke, *icon), (snapped, snapped, snapped), "dpr {dpr}");
                assert_eq!((*left, *y, *line_height, *max_width), (snapped.x, snapped.y, snapped.h, Some(snapped.w)));
                assert_eq!(*center, snapped.x + snapped.w * 0.5);
            }
        }
        let mut scene = SceneBuilder::new(120.0, 120.0, 1.0);
        scene.label(Rect::new(4.0, 4.0, 0.4, 16.0), "x", ink, 11.0, false, FontWeight::Regular, TextAlign::Left);
        assert!(scene.finish().commands.is_empty());
    }

    #[test]
    fn even_device_widths_snap_to_pixel_edges() {
        let ink = Color::rgb(0, 0, 0);
        let mut scene = SceneBuilder::new(120.0, 80.0, 2.0);
        let rect = Rect::new(10.1, 12.2, 20.1, 20.1);
        scene.stroke_rect(rect, ink, 1.0, 0.0, true);
        scene.line(4.0, 12.7, 20.0, 12.7, ink, 1.0);
        let frame = scene.finish();
        assert!(matches!(&frame.commands[0], DrawCommand::StrokeRect { rect: r, width: 1.0, radius: 0.0, dashed: true, .. }
            if *r == rect.snap(2.0)));
        assert!(matches!(&frame.commands[1], DrawCommand::Line { y1: 12.5, y2: 12.5, width: 1.0, .. }));
    }

    #[test]
    fn context_regions_stay_out_of_hits_and_follow_clip_inert_and_rollback() {
        let mut scene = SceneBuilder::new(200.0, 100.0, 1.0);
        scene.push_clip(Rect::new(0.0, 0.0, 200.0, 50.0));
        let z = scene.hit_count();
        scene.push_context(Rect::new(0.0, 40.0, 100.0, 40.0), ContextKind::Code, "fn main() {}", z);
        scene.push_context(Rect::new(0.0, 60.0, 100.0, 10.0), ContextKind::Table, "| a |", z);
        scene.with_hits_inert(|scene| scene.push_context(Rect::new(0.0, 0.0, 10.0, 10.0), ContextKind::Message, "1:0", 0));
        let cp = scene.checkpoint();
        scene.push_context(Rect::new(0.0, 0.0, 10.0, 10.0), ContextKind::Message, "2:0", 0);
        scene.rollback(cp);
        scene.pop_clip();
        let frame = scene.finish();
        assert!(frame.hit_regions.is_empty(), "a context area takes no clicks");
        assert_eq!(frame.context_regions, vec![ContextRegion {
            rect: Rect::new(0.0, 40.0, 100.0, 10.0), kind: ContextKind::Code, payload: "fn main() {}".to_owned(), z: 0,
        }]);
        assert!(!serde_json::to_string(&frame).unwrap().contains("fn main"), "the browser never receives it");
    }

    #[test]
    fn hit_hover_styles_paint_by_class() {
        let hover = Color::rgba(0, 0, 0, 10);
        let sel = Color::rgba(0, 0, 0, 17);
        let rect = Rect::new(10.0, 10.0, 80.0, 28.0);
        let fills = |id: &str, cursor: CursorKind, style: Option<HitHoverStyle>, press: f32| {
            let mut scene = SceneBuilder::new(200.0, 100.0, 1.0);
            scene.set_palette_hover(hover, sel);
            scene.set_interaction(BTreeMap::from([(
                id.to_owned(),
                ControlMotion { hover: 1.0, press },
            )]));
            if let Some(style) = style {
                scene.set_hit_hover(id, style);
            }
            scene.push_hit(HitRegion {
                id: id.to_owned(),
                rect,
                cursor,
                action: id.to_owned(),
                payload: String::new(),
            });
            let frame = scene.finish();
            assert!(
                !frame.commands.iter().any(|c| matches!(c, DrawCommand::StrokeRect { .. })),
                "{id}: hover draws no outline"
            );
            frame
                .commands
                .into_iter()
                .filter_map(|c| match c {
                    DrawCommand::FillRect { color, radius, .. } => Some((color, radius)),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        type HoverCase<'a> = (&'a str, CursorKind, Option<HitHoverStyle>, f32, Vec<(String, f32)>);
        let cases: [HoverCase<'_>; 7] = [
            ("plain", CursorKind::Pointer, None, 0.0, vec![(hover.to_css(), 6.0)]),
            ("plain_down", CursorKind::Pointer, None, 1.0, vec![(sel.to_css(), 6.0)]),
            (
                "secondary",
                CursorKind::Pointer,
                Some(HitHoverStyle::Neutral { radius: 16.0 }),
                0.0,
                vec![(hover.to_css(), 16.0)],
            ),
            (
                "primary",
                CursorKind::Pointer,
                Some(HitHoverStyle::Solid { radius: 16.0 }),
                0.0,
                vec![(SOLID_HOVER.to_css(), 16.0)],
            ),
            (
                "primary_down",
                CursorKind::Pointer,
                Some(HitHoverStyle::Solid { radius: 16.0 }),
                1.0,
                vec![(SOLID_PRESS.to_css(), 16.0)],
            ),
            ("custom", CursorKind::Pointer, Some(HitHoverStyle::None), 1.0, vec![]),
            ("scrim", CursorKind::Default, None, 1.0, vec![]),
        ];
        for (id, cursor, style, press, want) in cases {
            assert_eq!(fills(id, cursor, style, press), want, "{id}");
        }
    }

    #[test]
    fn marked_hits_keep_custom_hover_and_gain_default_press() {
        let rect = Rect::new(10.0, 10.0, 80.0, 28.0);
        let press_fill = Color::rgba(0, 0, 0, 17);
        for (custom_radius, press) in [(None, 0.0), (None, 1.0), (Some(14.0), 1.0)] {
            let mut scene = SceneBuilder::new(200.0, 100.0, 1.0);
            scene.set_palette_hover(Color::rgba(0, 0, 0, 10), press_fill);
            scene.set_interaction(BTreeMap::from([(
                "button".to_owned(),
                ControlMotion { hover: 1.0, press },
            )]));
            if let Some(radius) = custom_radius {
                scene.mark_hit_styled_with_radius("button", radius);
            } else {
                scene.mark_hit_styled("button");
            }
            scene.push_hit(HitRegion {
                id: "button".to_owned(),
                rect,
                cursor: CursorKind::Pointer,
                action: "click".to_owned(),
                payload: String::new(),
            });
            let commands = scene.finish().commands;
            if press == 0.0 {
                assert!(commands.is_empty());
            } else {
                assert!(matches!(
                    commands.as_slice(),
                    [DrawCommand::FillRect { color, radius, .. }]
                        if *color == press_fill.to_css() && *radius == custom_radius.unwrap_or(6.0)
                ));
            }
        }
    }

    #[test]
    fn inert_hits_pass_through_nested_scopes_and_restore_registration() {
        let mut scene = SceneBuilder::new(100.0, 100.0, 1.0);
        let rect = Rect::new(0.0, 0.0, 100.0, 100.0);
        let add = |scene: &mut SceneBuilder, id: &str| {
            scene.push_hit(HitRegion {
                id: id.to_owned(),
                rect,
                cursor: CursorKind::Pointer,
                action: "click".to_owned(),
                payload: String::new(),
            });
            scene.tooltip(id, id, None);
        };
        add(&mut scene, "underlay");
        let count = scene.with_hits_inert(|scene| {
            add(scene, "exit");
            scene.with_hits_inert(|scene| {
                add(scene, "nested exit");
                scene.fill_rect(rect, Color::rgb(1, 2, 3), 0.0);
            });
            add(scene, "exit after nesting");
            scene.hit_count()
        });
        assert_eq!(count, 1);
        add(&mut scene, "live");
        let frame = scene.finish();
        assert_eq!(
            frame.hit_regions.iter().map(|hit| hit.id.as_str()).collect::<Vec<_>>(),
            vec!["underlay", "live"],
        );
        assert_eq!(frame.tooltips.keys().map(String::as_str).collect::<Vec<_>>(), vec!["live", "underlay"]);
        assert_eq!(frame.commands.len(), 1);
    }

    #[test]
    fn anchor_is_clipped_below_host_islands_and_above_the_dock() {
        let surface = |rect| {
            DomAnchor::surface(
                "s1",
                "surf",
                "/plugins/demo/surfaces/index.html",
                rect,
                false,
            )
        };
        let mut scene = SceneBuilder::new(800.0, 700.0, 1.0);
        scene.set_host_geometry(HostGeometry {
            left: Rect::new(16.0, HOST_ISLAND_TOP, 200.0, 36.0),
            right: Rect::new(600.0, HOST_ISLAND_TOP, 184.0, 36.0),
            safe_bottom: HOST_SAFE_BOTTOM,
            dock: Rect::new(100.0, 480.0, 600.0, 104.0),
        });
        // Stage panes lie under the dock.
        scene.set_under_dock(true);
        scene.push_clip(Rect::new(0.0, 10.0, 800.0, 60.0));
        scene.push_anchor(surface(Rect::new(10.0, 5.0, 300.0, 120.0)));
        scene.pop_clip();
        // A pane beside the dock keeps its full height, one under the dock ends at its top.
        scene.push_anchor(surface(Rect::new(0.0, 0.0, 90.0, 700.0)));
        scene.push_anchor(surface(Rect::new(0.0, 0.0, 400.0, 700.0)));
        scene.push_anchor(DomAnchor::composer(
            "composer",
            Rect::new(110.0, 500.0, 580.0, 60.0),
            true,
        ));
        // A drawer sits above the dock and the bottom panel below it, so the dock cuts neither.
        scene.set_under_dock(false);
        scene.push_anchor(surface(Rect::new(500.0, 56.0, 300.0, 636.0)));
        scene.push_anchor(surface(Rect::new(0.0, 600.0, 800.0, 100.0)));
        let rects: Vec<(Rect, bool)> = scene
            .finish()
            .dom_anchors
            .into_iter()
            .map(|a| (a.rect, a.visible))
            .collect();
        assert_eq!(
            rects,
            vec![
                (Rect::new(10.0, 56.0, 300.0, 14.0), false),
                (Rect::new(0.0, 56.0, 90.0, 644.0), true),
                (Rect::new(0.0, 56.0, 400.0, 424.0), true),
                (Rect::new(110.0, 500.0, 580.0, 60.0), true),
                (Rect::new(500.0, 56.0, 300.0, 636.0), true),
                (Rect::new(0.0, 600.0, 800.0, 100.0), true),
            ]
        );
    }

    #[test]
    fn hit_regions_are_clipped_and_dropped_outside_the_active_clip() {
        let region = |y: f32| HitRegion {
            id: format!("row:{y}"),
            rect: Rect::new(0.0, y, 100.0, 20.0),
            cursor: CursorKind::Pointer,
            action: "row".to_owned(),
            payload: String::new(),
        };
        let mut scene = SceneBuilder::new(800.0, 600.0, 1.0);
        scene.push_clip(Rect::new(0.0, 100.0, 800.0, 100.0));
        scene.push_hit(region(40.0));
        scene.push_hit(region(190.0));
        scene.pop_clip();
        scene.push_hit(region(40.0));
        let frame = scene.finish();
        let rects: Vec<Rect> = frame.hit_regions.iter().map(|r| r.rect).collect();
        assert_eq!(
            rects,
            vec![
                Rect::new(0.0, 190.0, 100.0, 10.0),
                Rect::new(0.0, 40.0, 100.0, 20.0)
            ]
        );
    }

    #[test]
    fn checkpoint_rollback_restores_buffers_and_clip_stack() {
        let mut scene = SceneBuilder::new(800.0, 600.0, 1.0);
        scene.fill_rect(
            Rect::new(0.0, 0.0, 100.0, 100.0),
            Color::rgb(10, 20, 30),
            0.0,
        );
        let cp = scene.checkpoint();
        scene.push_clip(Rect::new(0.0, 30.0, 200.0, 200.0));
        scene.fill_rect(
            Rect::new(10.0, 40.0, 50.0, 50.0),
            Color::rgb(255, 0, 0),
            0.0,
        );
        assert_eq!(scene.clip_depth(), 1);
        scene.rollback(cp);
        assert_eq!(scene.clip_depth(), 0);
        let frame = scene.finish();
        assert_eq!(frame.commands.len(), 1);
    }

    #[test]
    fn exported_icon_geometry_matches_the_original_renderers() -> serde_json::Result<()> {
        let expected: serde_json::Value =
            serde_json::from_str(include_str!("../../../fixtures/icon-geometry.json"))?;
        let actual: serde_json::Value = serde_json::from_str(&icon_specs_json()?)?;
        assert_eq!(IconId::ALL.len(), 56);
        for &id in IconId::ALL {
            assert_eq!(serde_json::to_value(id)?, id.as_str());
        }
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn layer_switch_moves_open_clips_and_layers_across_canvases() {
        let mut scene = SceneBuilder::new(400.0, 300.0, 1.0);
        let list = Rect::new(0.0, 40.0, 400.0, 200.0);
        scene.push_layer(0.5, 1.0, (0.0, 0.0), (0.0, 4.0));
        scene.push_clip(list);
        scene.fill_rect(Rect::new(0.0, 0.0, 400.0, 400.0), Color::rgb(1, 2, 3), 0.0);
        scene.set_layer(LayerId::Overlay);
        // The sticky header keeps the list clip on the overlay canvas, for drawing and hits.
        scene.fill_rect(Rect::new(0.0, 20.0, 400.0, 36.0), Color::rgb(4, 5, 6), 0.0);
        scene.push_hit(HitRegion {
            id: "sticky".to_owned(),
            rect: Rect::new(0.0, 20.0, 400.0, 36.0),
            cursor: CursorKind::Default,
            action: "sticky".to_owned(),
            payload: String::new(),
        });
        scene.set_layer(LayerId::Content);
        scene.pop_clip();
        scene.pop_layer();
        assert_eq!(scene.clip_depth(), 0);
        let frame = scene.finish();
        let ops = |cmds: &[DrawCommand]| -> Vec<&'static str> {
            cmds.iter()
                .map(|cmd| match cmd {
                    DrawCommand::PushLayer { .. } => "push_layer",
                    DrawCommand::PopLayer => "pop_layer",
                    DrawCommand::PushClip { .. } => "push_clip",
                    DrawCommand::PopClip => "pop_clip",
                    DrawCommand::FillRect { .. } => "fill_rect",
                    _ => "other",
                })
                .collect()
        };
        assert_eq!(
            ops(&frame.commands),
            [
                "push_layer",
                "push_clip",
                "fill_rect",
                "pop_clip",
                "pop_layer",
                "push_layer",
                "push_clip",
                "pop_clip",
                "pop_layer"
            ]
        );
        assert_eq!(
            ops(&frame.overlay),
            [
                "push_layer",
                "push_clip",
                "fill_rect",
                "pop_clip",
                "pop_layer"
            ]
        );
        assert_eq!(
            frame.hit_regions.first().map(|hit| hit.rect),
            Some(Rect::new(0.0, 40.0, 400.0, 16.0))
        );
    }

    #[test]
    fn checkpoint_rollback_restores_both_layers() {
        let mut scene = SceneBuilder::new(200.0, 200.0, 1.0);
        scene.fill_rect(Rect::new(0.0, 0.0, 10.0, 10.0), Color::rgb(1, 1, 1), 0.0);
        let cp = scene.checkpoint();
        scene.set_layer(LayerId::Overlay);
        scene.fill_rect(Rect::new(0.0, 0.0, 10.0, 10.0), Color::rgb(2, 2, 2), 0.0);
        scene.rollback(cp);
        assert_eq!(scene.layer(), LayerId::Content);
        let frame = scene.finish();
        assert_eq!((frame.commands.len(), frame.overlay.len()), (1, 0));
    }

    #[test]
    fn new_primitives_serialize_for_the_host() -> Result<(), serde_json::Error> {
        let ink = Color::rgb(36, 99, 235);
        let clear = Color::rgba(255, 255, 255, 0);
        let mut scene = SceneBuilder::new(400.0, 300.0, 2.0);
        scene.linear_gradient(Rect::new(300.0, 10.0, 40.0, 20.0), 0.0, (300.0, 20.0), (340.0, 20.0), &[(0.0, clear), (1.0, Color::rgb(250, 250, 248))]);
        scene.linear_gradient(Rect::new(0.0, 100.0, 400.0, 150.0), 0.0, (200.0, 100.0), (200.0, 250.0), &[(0.0, clear), (1.0, Color::rgb(255, 255, 255))]);
        scene.linear_gradient(Rect::new(0.0, 0.0, 10.0, 10.0), 0.0, (0.0, 0.0), (1.0, 0.0), &[(0.0, ink)]);
        scene.arc(20.0, 20.0, 7.0, -90.0, 540.0, ink, 2.0);
        scene.arc(20.0, 20.0, 7.0, -90.0, 0.0, ink, 2.0);
        scene.sparkline(Rect::new(0.0, 0.0, 30.0, 10.0), &[1.0, 3.0, 2.0, f32::NAN], ink, 2.0);
        scene.sparkline(Rect::new(0.0, 0.0, 30.0, 10.0), &[5.0, 5.0], ink, 2.0);
        scene.polyline(&[(0.0, 0.0)], ink, 1.0);
        scene.dot(50.0, 50.0, 4.0, ink, 0.5, 1.25);
        scene.dot(50.0, 50.0, 4.0, ink, 7.0, 1.25);
        scene.label(
            Rect::new(10.0, 10.0, 80.0, 28.0),
            "Send",
            ink,
            13.0,
            false,
            FontWeight::Medium,
            TextAlign::Center,
        );
        let wire = serde_json::to_value(scene.finish().commands)?;
        assert_eq!(
            wire,
            serde_json::json!([
                {"op": "linear_gradient", "rect": {"x": 300.0, "y": 10.0, "w": 40.0, "h": 20.0},
                  "radius": 0.0, "x0": 300.0, "y0": 20.0, "x1": 340.0, "y1": 20.0,
                  "stops": [{"offset": 0.0, "color": "rgba(255, 255, 255, 0.00)"},
                            {"offset": 1.0, "color": "#FAFAF8"}]},
                {"op": "linear_gradient", "rect": {"x": 0.0, "y": 100.0, "w": 400.0, "h": 150.0},
                  "radius": 0.0, "x0": 200.0, "y0": 100.0, "x1": 200.0, "y1": 250.0,
                  "stops": [{"offset": 0.0, "color": "rgba(255, 255, 255, 0.00)"},
                            {"offset": 1.0, "color": "#FFFFFF"}]},
                {"op": "arc", "cx": 20.0, "cy": 20.0, "radius": 7.0, "start_deg": -90.0,
                  "sweep_deg": 360.0, "color": "#2463EB", "width": 2.0},
                {"op": "polyline", "points": [[0.0, 9.0], [15.0, 1.0], [30.0, 5.0]],
                  "color": "#2463EB", "width": 2.0},
                {"op": "polyline", "points": [[0.0, 5.0], [30.0, 5.0]],
                  "color": "#2463EB", "width": 2.0},
                {"op": "dot", "cx": 50.0, "cy": 50.0, "radius": 4.0, "color": "#2463EB",
                  "fill": 0.5, "width": 1.25},
                {"op": "dot", "cx": 50.0, "cy": 50.0, "radius": 4.0, "color": "#2463EB",
                  "fill": 1.0, "width": 1.25},
                {"op": "text", "x": 50.0, "y": 10.0, "text": "Send", "color": "#2463EB",
                  "size": 13.0, "line_height": 28.0, "mono": false, "weight": 500,
                  "italic": false, "max_width": 80.0, "align": "center"},
            ])
        );
        Ok(())
    }

    #[test]
    fn image_command_has_hash_only() -> Result<(), serde_json::Error> {
        let mut scene = SceneBuilder::new(320.0, 240.0, 2.0);
        let rect = Rect::new(12.0, 24.0, 160.0, 90.0);
        let hash = "0123456789abcdef".repeat(4);
        scene.image("https://example.invalid/image.png", rect);
        scene.image(&format!("/blob/{hash}"), rect);
        scene.image(&hash.to_uppercase(), rect);
        scene.image(&hash, Rect::new(12.0, 24.0, 0.0, 90.0));
        scene.image(&hash, rect);
        scene.image_cover(&hash, rect, 6.0);
        let commands = scene.finish().commands;
        let wire = serde_json::to_value(&commands)?;
        assert_eq!(
            wire,
            serde_json::json!([{
                "op": "image",
                "hash": hash,
                "rect": {"x": 12.0, "y": 24.0, "w": 160.0, "h": 90.0}
            }, {
                "op": "image",
                "hash": hash,
                "rect": {"x": 12.0, "y": 24.0, "w": 160.0, "h": 90.0},
                "cover": true,
                "radius": 6.0
            }])
        );
        assert_eq!(serde_json::from_value::<Vec<DrawCommand>>(wire)?, commands);
        Ok(())
    }

    #[test]
    fn scene_paths_shadow_clip() {
        let ring = PathData::new().arc(20.0, 20.0, 8.0, -90.0, 90.0);
        assert_eq!(ring.as_str(), "M20 12A8 8 0 0 1 28 20");
        let circle = PathData::new().arc(10.0, 10.0, 5.0, 0.0, 400.0);
        assert_eq!(circle.as_str(), "M15 10A5 5 0 0 1 5 10A5 5 0 0 1 15 10");
        let back = PathData::new().arc(10.0, 10.0, 5.0, 0.0, -270.0);
        assert_eq!(back.as_str(), "M15 10A5 5 0 1 0 10 15");
        let rail = PathData::new()
            .move_to(4.0, 0.0)
            .line_to(4.0, 10.5)
            .cubic_to(4.0, 16.0, 12.0, 12.0, 12.0, 20.125)
            .close();
        assert_eq!(rail.as_str(), "M4 0L4 10.5C4 16 12 12 12 20.13Z");

        let shape = Rect::new(10.25, 10.0, 80.0, 40.0);
        let shade = Color::rgba(0, 0, 0, 102);
        let white = |a: u8| Color::rgba(255, 255, 255, a);
        let ink = Color::rgb(21, 26, 31);
        let mut scene = SceneBuilder::new(200.0, 100.0, 2.0);
        scene.push_clip(Rect::new(0.0, 0.0, 100.0, 60.0));
        scene.shadow(shape, 24.0, 4.0, 14.0, shade);
        // Nothing of an unblurred, unshifted shadow is left outside the outline.
        scene.shadow(shape, 24.0, 0.0, 0.0, shade);
        scene.shadow(shape, 24.0, 4.0, 14.0, white(0));
        scene.gradient_stroke(shape, 24.0, white(242), white(77));
        scene.gradient_stroke(shape, 24.0, white(0), white(0));
        scene.path(&ring, ink, Some(2.0));
        scene.path(&rail, ink, None);
        scene.path(&PathData::new(), ink, None);
        scene.path(&ring, ink, Some(0.0));
        scene.icon(
            IconId::ChevDown,
            Rect::new(2.2, 2.0, 18.0, 18.0),
            ink,
            ICON_STROKE,
        );
        scene.icon(
            IconId::Plus,
            Rect::new(0.0, 0.0, 0.0, 18.0),
            ink,
            ICON_STROKE,
        );
        scene.pop_clip();
        let frame = scene.finish();
        let wire = match serde_json::to_value(&frame.commands) {
            Ok(wire) => wire,
            Err(err) => panic!("scene commands must serialize: {err}"),
        };
        let snapped = serde_json::json!({"x": 10.5, "y": 10.0, "w": 80.0, "h": 40.0});
        assert_eq!(
            wire,
            serde_json::json!([
                {"op": "push_clip", "rect": {"x": 0.0, "y": 0.0, "w": 100.0, "h": 60.0}},
                {"op": "shadow", "rect": snapped, "radius": 24.0, "offset_y": 4.0, "blur": 14.0,
                  "color": "rgba(0, 0, 0, 0.40)"},
                {"op": "gradient_stroke", "rect": snapped, "radius": 24.0,
                  "top": "rgba(255, 255, 255, 0.95)", "bottom": "rgba(255, 255, 255, 0.30)"},
                {"op": "path", "d": "M20 12A8 8 0 0 1 28 20", "color": "#151A1F", "stroke": 2.0},
                {"op": "path", "d": "M4 0L4 10.5C4 16 12 12 12 20.13Z", "color": "#151A1F", "stroke": null},
                {"op": "icon", "id": "chev_down", "rect": {"x": 2.0, "y": 2.0, "w": 18.0, "h": 18.0},
                  "color": "#151A1F", "stroke": 1.5},
                {"op": "pop_clip"},
            ])
        );
    }
}
