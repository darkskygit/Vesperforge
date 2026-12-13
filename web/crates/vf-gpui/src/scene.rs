use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::anchor::{DomAnchor, DomAnchorKind};
use crate::input::{ControlMotion, CursorKind, HitRegion};
use crate::layout::Rect;
use crate::text::{INLINE_CODE_PADDING, TextRunLine};
use crate::theme::{Color, ThemeMode, ThemeTokenStore};

/// Font weight used by text draw commands.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FontWeight {
    Regular = 400,
    Medium = 500,
    Semibold = 600,
}

/// Built-in vector icon. Each id names an entry of `ICON_PATHS` in `web/boot.js`, drawn on a
/// 16 px grid with round caps and joins.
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

/// Material thickness for a floating surface.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlassTier {
    Thin,
    Regular,
    Thick,
}

/// Semantic surface tiers matching the design system token ladder.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SurfaceTier {
    Canvas,
    Paper,
    Card,
    CardRaised,
    Well,
    GlassThin,
    GlassRegular,
    GlassThick,
}

/// Content within this many CSS pixels around a glass surface shows through its blur.
pub const GLASS_SAMPLE_PAD: f32 = 22.0;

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
    /// Raster blob drawn inside a target rectangle.
    Image {
        hash: String,
        rect: Rect,
    },
    /// The host samples the content before the first glass command. `backdrop` hashes the
    /// content commands that reach the sampled area, so an unchanged key reuses the sample.
    Glass {
        rect: Rect,
        radius: f32,
        tier: GlassTier,
        backdrop: String,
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

/// Complete frame output returned to the browser shell or test assertions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneFrame {
    pub width: f32,
    pub height: f32,
    pub dpr: f32,
    pub commands: Vec<DrawCommand>,
    pub hit_regions: Vec<HitRegion>,
    pub dom_anchors: Vec<DomAnchor>,
    pub cursor: CursorKind,
    pub host: HostGeometry,
}

/// Snapshot of `SceneBuilder` buffers for transactional slot rollback.
#[derive(Clone, Debug)]
pub struct SceneCheckpoint {
    commands_len: usize,
    hit_regions_len: usize,
    dom_anchors_len: usize,
    clip_stack: Vec<Rect>,
    cursor: CursorKind,
}

/// Accumulates layered draw commands, interactive hit regions, and DOM overlay anchors.
#[derive(Debug)]
pub struct SceneBuilder {
    width: f32,
    height: f32,
    dpr: f32,
    host: HostGeometry,
    under_dock: bool,
    commands: Vec<DrawCommand>,
    hit_regions: Vec<HitRegion>,
    dom_anchors: Vec<DomAnchor>,
    clip_stack: Vec<Rect>,
    cursor: CursorKind,
    interaction: BTreeMap<String, ControlMotion>,
    overlays: BTreeMap<String, f32>,
    styled_hits: BTreeSet<String>,
    hover_tint: Option<Color>,
    press_tint: Option<Color>,
    hover_border: Option<Color>,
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
            commands: Vec::new(),
            hit_regions: Vec::new(),
            dom_anchors: Vec::new(),
            clip_stack: Vec::new(),
            cursor: CursorKind::Default,
            interaction: BTreeMap::new(),
            overlays: BTreeMap::new(),
            styled_hits: BTreeSet::new(),
            hover_tint: None,
            press_tint: None,
            hover_border: None,
        }
    }

    /// Attaches the current frame's interactive hover/press snapshot and theme-derived overlay colors.
    pub fn set_interaction(
        &mut self,
        interaction: BTreeMap<String, ControlMotion>,
        mode: ThemeMode,
    ) {
        self.interaction = interaction;
        match mode {
            ThemeMode::Light => {
                self.hover_tint = Some(Color::rgba(21, 26, 31, 20));
                self.press_tint = Some(Color::rgba(21, 26, 31, 34));
                self.hover_border = Some(Color::rgba(21, 26, 31, 28));
            }
            ThemeMode::Dark => {
                self.hover_tint = Some(Color::rgba(255, 255, 255, 22));
                self.press_tint = Some(Color::rgba(255, 255, 255, 38));
                self.hover_border = Some(Color::rgba(255, 255, 255, 32));
            }
        }
    }

    /// Returns the eased hover/press progress for `id`.
    pub fn motion(&self, id: &str) -> ControlMotion {
        self.interaction.get(id).copied().unwrap_or_default()
    }

    /// Marks `id` as having custom hover/press styling so `push_hit` skips the automatic overlay.
    pub fn mark_hit_styled(&mut self, id: &str) {
        self.styled_hits.insert(id.to_owned());
    }

    /// Attaches the current frame's eased overlay entrance progress (`0.0..=1.0`) per key.
    pub fn set_overlays(&mut self, overlays: BTreeMap<String, f32>) {
        self.overlays = overlays;
    }

    /// Pushes a smooth ease-out entrance layer (alpha + subtle scale + vertical slide) for an overlay.
    /// Returns `true` if a layer was pushed and must be closed with `pop_layer()`.
    pub fn begin_overlay(&mut self, key: &str, rect: Rect, slide_y: f32) -> bool {
        let progress = self.overlays.get(key).copied().unwrap_or(1.0);
        if progress >= 0.999 {
            return false;
        }
        let alpha = (0.15 + 0.85 * progress).clamp(0.0, 1.0);
        let scale = 0.97 + 0.03 * progress;
        let offset_y = slide_y * (1.0 - progress);
        let origin = (rect.x + rect.w * 0.5, rect.y + rect.h * 0.5);
        self.push_layer(alpha, scale, origin, (0.0, offset_y));
        true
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
            SurfaceTier::Well => self.fill_rect(rect, theme.color(mode, "well"), radius),
            SurfaceTier::GlassThin => self.glass(rect, radius, GlassTier::Thin),
            SurfaceTier::GlassRegular => self.glass(rect, radius, GlassTier::Regular),
            SurfaceTier::GlassThick => self.glass(rect, radius, GlassTier::Thick),
        }
    }

    /// Starts a transformed / translucent drawing layer. Pair with `pop_layer`.
    pub fn push_layer(&mut self, alpha: f32, scale: f32, origin: (f32, f32), offset: (f32, f32)) {
        self.commands.push(DrawCommand::PushLayer {
            alpha: alpha.clamp(0.0, 1.0),
            scale: scale.clamp(0.5, 2.0),
            origin_x: origin.0,
            origin_y: origin.1,
            offset_x: offset.0,
            offset_y: offset.1,
        });
    }

    pub fn pop_layer(&mut self) {
        self.commands.push(DrawCommand::PopLayer);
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
        self.clip_stack.len()
    }

    pub fn checkpoint(&self) -> SceneCheckpoint {
        SceneCheckpoint {
            commands_len: self.commands.len(),
            hit_regions_len: self.hit_regions.len(),
            dom_anchors_len: self.dom_anchors.len(),
            clip_stack: self.clip_stack.clone(),
            cursor: self.cursor,
        }
    }

    pub fn rollback(&mut self, cp: SceneCheckpoint) {
        self.commands.truncate(cp.commands_len);
        self.hit_regions.truncate(cp.hit_regions_len);
        self.dom_anchors.truncate(cp.dom_anchors_len);
        self.clip_stack = cp.clip_stack;
        self.cursor = cp.cursor;
    }

    pub fn fill_rect(&mut self, rect: Rect, color: Color, radius: f32) {
        if rect.w <= 0.0 || rect.h <= 0.0 || color.a == 0 {
            return;
        }
        self.commands.push(DrawCommand::FillRect {
            rect: rect.snap(self.dpr),
            color: color.to_css(),
            radius: radius.max(0.0),
        });
    }

    pub fn stroke_rect(&mut self, rect: Rect, color: Color, width: f32, radius: f32, dashed: bool) {
        if rect.w <= 0.0 || rect.h <= 0.0 || color.a == 0 || width <= 0.0 {
            return;
        }
        self.commands.push(DrawCommand::StrokeRect {
            rect: rect.snap(self.dpr),
            color: color.to_css(),
            width,
            radius: radius.max(0.0),
            dashed,
        });
    }

    pub fn line(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, color: Color, width: f32) {
        if color.a == 0 || width <= 0.0 {
            return;
        }
        self.commands.push(DrawCommand::Line {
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
        self.commands.push(DrawCommand::Text {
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
        });
    }

    pub fn spinner(&mut self, cx: f32, cy: f32, radius: f32, color: Color, phase_deg: f32) {
        if color.a == 0 || radius <= 0.0 {
            return;
        }
        self.commands.push(DrawCommand::Spinner {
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
            self.commands.push(DrawCommand::TextRun {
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
        self.commands.push(DrawCommand::Image {
            hash: hash.to_owned(),
            rect: rect.snap(self.dpr),
        });
    }

    /// Adds a floating surface. Draw all backdrop content before the first surface.
    /// Draw each surface's children just after its glass command.
    pub fn glass(&mut self, rect: Rect, radius: f32, tier: GlassTier) {
        if ![rect.x, rect.y, rect.w, rect.h, radius]
            .into_iter()
            .all(f32::is_finite)
            || rect.w <= 0.0
            || rect.h <= 0.0
        {
            return;
        }
        self.commands.push(DrawCommand::Glass {
            rect: rect.snap(self.dpr),
            radius: radius.max(0.0),
            tier,
            backdrop: String::new(),
        });
    }

    /// Adds an outer shadow below the shape drawn after it. Draw one layer per call.
    pub fn shadow(&mut self, rect: Rect, radius: f32, offset_y: f32, blur: f32, color: Color) {
        let blur = blur.max(0.0);
        if rect.w <= 0.0 || rect.h <= 0.0 || color.a == 0 || (blur == 0.0 && offset_y == 0.0) {
            return;
        }
        self.commands.push(DrawCommand::Shadow {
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
        self.commands.push(DrawCommand::GradientFill {
            rect: rect.snap(self.dpr),
            top: top.to_css(),
            bottom: bottom.to_css(),
        });
    }

    pub fn gradient_stroke(&mut self, rect: Rect, radius: f32, top: Color, bottom: Color) {
        if rect.w <= 0.0 || rect.h <= 0.0 || (top.a == 0 && bottom.a == 0) {
            return;
        }
        self.commands.push(DrawCommand::GradientStroke {
            rect: rect.snap(self.dpr),
            radius: radius.max(0.0),
            top: top.to_css(),
            bottom: bottom.to_css(),
        });
    }

    pub fn path(&mut self, path: &PathData, color: Color, stroke: Option<f32>) {
        if path.is_empty() || color.a == 0 || stroke.is_some_and(|width| width <= 0.0) {
            return;
        }
        self.commands.push(DrawCommand::Path {
            d: path.as_str().to_owned(),
            color: color.to_css(),
            stroke,
        });
    }

    pub fn icon(&mut self, id: IconId, rect: Rect, color: Color, stroke: f32) {
        if rect.w <= 0.0 || rect.h <= 0.0 || color.a == 0 || stroke <= 0.0 {
            return;
        }
        self.commands.push(DrawCommand::Icon {
            id,
            rect: rect.snap(self.dpr),
            color: color.to_css(),
            stroke,
        });
    }

    pub fn push_clip(&mut self, rect: Rect) {
        let snapped = rect.snap(self.dpr);
        let clipped = match self.clip_stack.last().copied() {
            Some(parent) => parent.intersect(snapped),
            None => snapped,
        };
        self.clip_stack.push(clipped);
        self.commands.push(DrawCommand::PushClip { rect: snapped });
    }

    pub fn pop_clip(&mut self) {
        if self.clip_stack.pop().is_some() {
            self.commands.push(DrawCommand::PopClip);
        }
    }

    /// Registers a hit region clipped to the active clip, so a row scrolled out of its container
    /// cannot take a click meant for the chrome around it. A region clipped away is dropped.
    pub fn push_hit(&mut self, mut region: HitRegion) {
        if let Some(clip) = self.clip_stack.last().copied() {
            region.rect = region.rect.intersect(clip);
            if region.rect.w <= 0.0 || region.rect.h <= 0.0 {
                return;
            }
        }
        if region.cursor == CursorKind::Pointer
            && !self.styled_hits.contains(&region.id)
            && let Some(motion) = self.interaction.get(&region.id).copied()
            && (motion.hover > 0.001 || motion.press > 0.001)
        {
            let radius = (region.rect.h * 0.5).min(14.0);
            if motion.hover > 0.001
                && let Some(tint) = self.hover_tint
            {
                self.fill_rect(region.rect, tint.faded(motion.hover), radius);
            }
            if motion.press > 0.001
                && let Some(tint) = self.press_tint
            {
                self.fill_rect(region.rect, tint.faded(motion.press), radius);
            }
            if motion.hover > 0.001
                && let Some(border) = self.hover_border
            {
                self.stroke_rect(
                    region.rect,
                    border.faded(motion.hover.max(motion.press)),
                    0.75,
                    radius,
                    false,
                );
            }
        }
        self.hit_regions.push(region);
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
            }
        }
    }

    /// Intersects `anchor.rect` with the active clip stack and the host areas: below the
    /// islands and above the dock.
    pub fn push_anchor(&mut self, mut anchor: DomAnchor) {
        let viewport = Rect::new(0.0, 0.0, self.width, self.height);
        let mut clipped = match anchor.kind {
            DomAnchorKind::ComposerTextarea => anchor.rect.intersect(viewport),
            DomAnchorKind::SurfaceIframe { .. } => {
                self.host
                    .clip_plugin_rect(anchor.rect, viewport, self.under_dock)
            }
        };
        if let Some(active_clip) = self.clip_stack.last().copied() {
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

    pub fn finish(mut self) -> SceneFrame {
        key_glass_backdrops(&mut self.commands);
        SceneFrame {
            width: self.width,
            height: self.height,
            dpr: self.dpr,
            commands: self.commands,
            hit_regions: self.hit_regions,
            dom_anchors: self.dom_anchors,
            cursor: self.cursor,
            host: self.host,
        }
    }
}

/// Area a content command can paint, or `None` when it has no bounded area.
fn paint_bounds(command: &DrawCommand) -> Option<Rect> {
    let open_right = |x: f32, y: f32, h: f32| Some(Rect::new(x, y, f32::MAX, h));
    match command {
        DrawCommand::FillRect { rect, .. }
        | DrawCommand::Image { rect, .. }
        | DrawCommand::GradientFill { rect, .. }
        | DrawCommand::GradientStroke { rect, .. }
        | DrawCommand::Icon { rect, .. }
        | DrawCommand::PushClip { rect }
        | DrawCommand::Glass { rect, .. } => Some(*rect),
        DrawCommand::StrokeRect { rect, width, .. } => Some(Rect::new(
            rect.x - width,
            rect.y - width,
            rect.w + 2.0 * width,
            rect.h + 2.0 * width,
        )),
        DrawCommand::Line {
            x1,
            y1,
            x2,
            y2,
            width,
            ..
        } => Some(Rect::new(
            x1.min(*x2) - width,
            y1.min(*y2) - width,
            (x1 - x2).abs() + 2.0 * width,
            (y1 - y2).abs() + 2.0 * width,
        )),
        DrawCommand::Text {
            x,
            y,
            line_height,
            max_width,
            ..
        } => match max_width {
            Some(w) => Some(Rect::new(*x, *y, *w, *line_height)),
            None => open_right(*x, *y, *line_height),
        },
        DrawCommand::TextRun {
            x,
            baseline,
            size,
            background,
            ..
        } => {
            let top = baseline - 1.5 * size;
            let text = Rect::new(*x, top, f32::MAX, 2.0 * size);
            Some(background.as_ref().map_or(text, |bg| {
                let y = top.min(bg.rect.y);
                let bottom = (top + 2.0 * size).max(bg.rect.y + bg.rect.h);
                Rect::new(x.min(bg.rect.x), y, f32::MAX, bottom - y)
            }))
        }
        DrawCommand::Spinner { cx, cy, radius, .. } => Some(Rect::new(
            cx - radius - 2.0,
            cy - radius - 2.0,
            2.0 * radius + 4.0,
            2.0 * radius + 4.0,
        )),
        DrawCommand::Shadow {
            rect,
            offset_y,
            blur,
            ..
        } => {
            let spread = blur + offset_y.abs();
            Some(Rect::new(
                rect.x - spread,
                rect.y - spread,
                rect.w + 2.0 * spread,
                rect.h + 2.0 * spread,
            ))
        }
        DrawCommand::Path { .. }
        | DrawCommand::PopClip
        | DrawCommand::PushLayer { .. }
        | DrawCommand::PopLayer => None,
    }
}

fn overlaps(a: Rect, b: Rect) -> bool {
    a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h
}

/// 64 bit FNV-1a over everything written to it.
struct BackdropHasher(u64);

impl std::io::Write for BackdropHasher {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Keys every glass surface by the content its sample can see. A command counts when its paint
/// area reaches the surface plus the sample margin. A command without a bounded area always
/// counts, so the key never misses a change.
fn key_glass_backdrops(commands: &mut [DrawCommand]) {
    let Some(mut first) = commands
        .iter()
        .position(|cmd| matches!(cmd, DrawCommand::Glass { .. }))
    else {
        return;
    };
    while first > 0
        && matches!(
            commands[first - 1],
            DrawCommand::PushLayer { .. } | DrawCommand::PushClip { .. }
        )
    {
        first -= 1;
    }
    let (content, overlay) = commands.split_at_mut(first);
    let bounds: Vec<Option<Rect>> = content.iter().map(paint_bounds).collect();
    for cmd in overlay {
        let DrawCommand::Glass { rect, backdrop, .. } = cmd else {
            continue;
        };
        let area = Rect::new(
            rect.x - GLASS_SAMPLE_PAD,
            rect.y - GLASS_SAMPLE_PAD,
            rect.w + 2.0 * GLASS_SAMPLE_PAD,
            rect.h + 2.0 * GLASS_SAMPLE_PAD,
        );
        let mut hasher = BackdropHasher(0xcbf2_9ce4_8422_2325);
        for (item, reach) in content.iter().zip(&bounds) {
            if reach.is_none_or(|r| overlaps(r, area)) {
                // Writing to the hasher cannot fail.
                let _ = serde_json::to_writer(&mut hasher, item);
            }
        }
        *backdrop = format!("{:016x}", hasher.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    const ALL_ICONS: [IconId; 37] = [
        IconId::Sidebar,
        IconId::Inspector,
        IconId::Plus,
        IconId::Compose,
        IconId::ChevDown,
        IconId::ChevRight,
        IconId::ChevLeft,
        IconId::Branch,
        IconId::Fork,
        IconId::Check,
        IconId::CheckCircle,
        IconId::X,
        IconId::Shield,
        IconId::ShieldCheck,
        IconId::Lifebuoy,
        IconId::Plugins,
        IconId::ArrowDown,
        IconId::Stop,
        IconId::Terminal,
        IconId::File,
        IconId::FilePlus,
        IconId::Pencil,
        IconId::Eye,
        IconId::Undo,
        IconId::Copy,
        IconId::More,
        IconId::Spark,
        IconId::Chip,
        IconId::Logout,
        IconId::Warning,
        IconId::Clock,
        IconId::Sliders,
        IconId::Image,
        IconId::User,
        IconId::Globe,
        IconId::Box,
        IconId::Pause,
    ];

    #[test]
    fn glass_backdrop_key_follows_only_content_the_sample_sees() {
        let frame_key = |near: &str, far: &str, path: &str| {
            let mut scene = SceneBuilder::new(400.0, 600.0, 2.0);
            scene.fill_rect(
                Rect::new(0.0, 0.0, 400.0, 600.0),
                Color::rgb(252, 253, 254),
                0.0,
            );
            let row = |scene: &mut SceneBuilder, y: f32, text: &str| {
                scene.text(
                    10.0,
                    y,
                    text,
                    Color::rgb(21, 26, 31),
                    14.0,
                    22.0,
                    false,
                    FontWeight::Regular,
                    false,
                    Some(300.0),
                );
            };
            // The bottom of this row is 10 px from the surface, inside the sample margin.
            row(&mut scene, 60.0, near);
            row(&mut scene, 400.0, far);
            if !path.is_empty() {
                let d = PathData::default()
                    .move_to(300.0, 500.0)
                    .line_to(310.0, 510.0);
                scene.path(&d, Color::rgb(38, 102, 162), Some(1.5));
            }
            scene.glass(Rect::new(16.0, 92.0, 200.0, 36.0), 18.0, GlassTier::Regular);
            scene.fill_rect(
                Rect::new(20.0, 96.0, 28.0, 28.0),
                Color::rgb(21, 26, 31),
                14.0,
            );
            scene
                .finish()
                .commands
                .into_iter()
                .find_map(|cmd| match cmd {
                    DrawCommand::Glass { backdrop, .. } => Some(backdrop),
                    _ => None,
                })
        };
        let base = frame_key("near", "far", "");
        assert!(base.is_some());
        assert_eq!(
            frame_key("near", "streamed far text", ""),
            base,
            "far rows keep the sample"
        );
        assert_ne!(
            frame_key("near edit", "far", ""),
            base,
            "rows in the margin resample"
        );
        assert_ne!(
            frame_key("near", "far", "path"),
            base,
            "unbounded commands always count"
        );
    }

    #[test]
    fn glass_orders_content_before_overlay() -> Result<(), serde_json::Error> {
        let mut scene = SceneBuilder::new(320.0, 200.0, 2.0);
        let content = Rect::new(0.0, 0.0, 320.0, 200.0);
        let floating = Rect::new(16.2, 12.0, 128.0, 36.0);
        let child = Rect::new(20.0, 16.0, 28.0, 28.0);
        scene.fill_rect(content, Color::rgb(225, 231, 237), 0.0);
        scene.glass(floating, 18.0, GlassTier::Regular);
        scene.fill_rect(child, Color::rgb(21, 26, 31), 14.0);
        scene.glass(floating, 20.0, GlassTier::Thick);
        let commands = scene.finish().commands;
        let wire = serde_json::to_value(&commands)?;
        let key = commands.iter().find_map(|cmd| match cmd {
            DrawCommand::Glass { backdrop, .. } => Some(backdrop.clone()),
            _ => None,
        });
        let key = key.unwrap_or_default();
        assert_eq!(key.len(), 16);
        assert_eq!(
            wire,
            serde_json::json!([
                {"op": "fill_rect", "rect": content, "color": "#E1E7ED", "radius": 0.0},
                {"op": "glass", "rect": {"x": 16.0, "y": 12.0, "w": 128.0, "h": 36.0},
                  "radius": 18.0, "tier": "regular", "backdrop": key},
                {"op": "fill_rect", "rect": child, "color": "#151A1F", "radius": 14.0},
                {"op": "glass", "rect": {"x": 16.0, "y": 12.0, "w": 128.0, "h": 36.0},
                  "radius": 20.0, "tier": "thick", "backdrop": key}
            ])
        );
        assert_eq!(serde_json::from_value::<Vec<DrawCommand>>(wire)?, commands);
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
        let commands = scene.finish().commands;
        let wire = serde_json::to_value(&commands)?;
        assert_eq!(
            wire,
            serde_json::json!([{
                "op": "image",
                "hash": hash,
                "rect": {"x": 12.0, "y": 24.0, "w": 160.0, "h": 90.0}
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

        // The host keeps one path table. Every id has an entry there, in the same order.
        let boot = include_str!("../../../boot.js");
        let table = boot
            .split_once("const ICON_PATHS = {\n")
            .and_then(|(_, rest)| rest.split_once("\n};"))
            .map(|(table, _)| table)
            .unwrap_or_default();
        let entries: Vec<(&str, &str)> = table
            .lines()
            .filter_map(|line| line.trim().split_once(": "))
            .collect();
        let ids: Vec<String> = ALL_ICONS
            .iter()
            .map(|id| {
                serde_json::to_value(id)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_owned))
            })
            .map(Option::unwrap_or_default)
            .collect();
        let names: Vec<&str> = entries.iter().map(|(name, _)| *name).collect();
        assert_eq!(names, ids);
        for (name, paths) in entries {
            assert!(
                paths.starts_with("[\"M") || paths.starts_with("[\"\", \"M"),
                "{name} has no path"
            );
        }
    }
}
