use std::collections::{BTreeMap, BTreeSet};

use crate::ext::Origin;
use crate::view::Tone;
use serde::{Deserialize, Serialize};
use serde_json::Value;

const EMBEDDED_TOKENS_JSON: &str = include_str!("../../../web/assets/theme-tokens.json");

/// Active color scheme.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemeMode {
    Light,
    Dark,
}

impl ThemeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Light => "light",
            Self::Dark => "dark",
        }
    }
}

/// RGBA color in 8-bit sRGB channels.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Color {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Color {
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    /// Multiplies the alpha channel by `factor` in `[0.0, 1.0]`, so a translucent token stays translucent.
    pub fn faded(self, factor: f32) -> Self {
        let a = (f32::from(self.a) * factor.clamp(0.0, 1.0)).round() as u8;
        Self { a, ..self }
    }

    pub fn to_hex(self) -> String {
        format!("#{:02X}{:02X}{:02X}", self.r, self.g, self.b)
    }

    pub fn to_css(self) -> String {
        if self.a == 255 {
            self.to_hex()
        } else {
            let alpha = f64::from(self.a) / 255.0;
            format!("rgba({}, {}, {}, {:.2})", self.r, self.g, self.b, alpha)
        }
    }

    /// Blends `self` over `dst` by `alpha` in `[0.0, 1.0]` in sRGB space.
    pub fn mix(self, dst: Self, t: f32) -> Self {
        let w = t.clamp(0.0, 1.0);
        let inv = 1.0 - w;
        let r = (f32::from(self.r) * w + f32::from(dst.r) * inv).round() as u8;
        let g = (f32::from(self.g) * w + f32::from(dst.g) * inv).round() as u8;
        let b = (f32::from(self.b) * w + f32::from(dst.b) * inv).round() as u8;
        Self::rgb(r, g, b)
    }

    /// Computes WCAG 2.1 relative luminance for opaque sRGB.
    pub fn relative_luminance(self) -> f64 {
        let r = srgb_u8_to_linear(self.r);
        let g = srgb_u8_to_linear(self.g);
        let b = srgb_u8_to_linear(self.b);
        0.2126 * r + 0.7152 * g + 0.0722 * b
    }

    /// Computes WCAG 2.1 contrast ratio against `other`.
    pub fn contrast_ratio(self, other: Self) -> f64 {
        let l1 = self.relative_luminance();
        let l2 = other.relative_luminance();
        let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
        (hi + 0.05) / (lo + 0.05)
    }

    /// Converts sRGB to OKLCH `(L, C, H_deg)`.
    pub fn to_oklch(self) -> Oklch {
        let r = srgb_u8_to_linear(self.r);
        let g = srgb_u8_to_linear(self.g);
        let b = srgb_u8_to_linear(self.b);
        let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
        let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
        let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();

        let big_l = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s;
        let a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s;
        let b_ok = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s;

        let c = (a * a + b_ok * b_ok).sqrt();
        let h = if c < 1e-6 {
            0.0
        } else {
            b_ok.atan2(a).to_degrees().rem_euclid(360.0)
        };
        Oklch { l: big_l, c, h }
    }
}

/// Perceptually uniform OKLCH color coordinate.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Oklch {
    pub l: f64,
    pub c: f64,
    pub h: f64,
}

impl Oklch {
    /// Maps into the sRGB gamut by reducing chroma at fixed lightness and hue.
    pub fn to_srgb_gamut(self) -> Color {
        let l = self.l.clamp(0.0, 1.0);
        let c = self.c.max(0.0);
        let h = self.h.rem_euclid(360.0);

        if let Some(rgb) = oklch_to_linear_srgb_unchecked(l, c, h)
            && in_srgb_gamut(rgb)
        {
            return linear_to_srgb_u8(rgb);
        }

        let mut lo = 0.0_f64;
        let mut hi = c;
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            if let Some(rgb) = oklch_to_linear_srgb_unchecked(l, mid, h)
                && in_srgb_gamut(rgb)
            {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let rgb = oklch_to_linear_srgb_unchecked(l, lo, h).unwrap_or([l, l, l]);
        linear_to_srgb_u8([
            rgb[0].clamp(0.0, 1.0),
            rgb[1].clamp(0.0, 1.0),
            rgb[2].clamp(0.0, 1.0),
        ])
    }
}

/// Plugin surfaces, drawers, dialogs and the bottom panel stay at or below this line, under the
/// host islands.
pub const HOST_SAFE_BOTTOM: f32 = 56.0;

/// Bounds of `ThemeTokenStore::set_font_scale`. The scale only enlarges text.
pub const FONT_SCALE_RANGE: std::ops::RangeInclusive<f32> = 1.0..=1.5;

/// Geometry token bundle resolved and clamped for the active frame.
#[derive(Clone, Debug, PartialEq)]
pub struct GeometryTokens {
    /// Dialogs, decision cards, drawers and the composer island.
    pub radius_overlay: f32,
    /// Cards and menus.
    pub radius_card: f32,
    /// Code blocks, diffs and tiles inside a card.
    pub radius_block: f32,
    pub space_unit: f32,
    pub font_sans: String,
    pub font_mono: String,
    pub text_base: f32,
    /// Height of the two host islands. Locked for every origin.
    pub host_island_height: f32,
    pub sidebar_left_width: f32,
    pub sidebar_right_width: f32,
    pub panel_bottom_height: f32,
}

impl GeometryTokens {
    /// Corner radius of a control `height` px tall. Controls are capsules.
    pub fn capsule(&self, height: f32) -> f32 {
        (height * 0.5).max(0.0)
    }

    /// Radius of a shape `inset` px inside a container with radius `outer`, so both corners share one center.
    pub fn concentric(&self, outer: f32, inset: f32) -> f32 {
        (outer - inset).max(0.0)
    }

    pub fn u(&self, units: f32) -> f32 {
        self.space_unit * units
    }
}

/// Structured theme override diagnostic.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThemeDiagnostic {
    pub code: String,
    pub token: String,
    pub theme: String,
    pub requested: String,
    pub applied: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratio_before: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratio_after: Option<f64>,
    pub plugin_id: String,
}

/// Override payload submitted by a plugin or user theme.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ThemeOverrideRequest {
    pub plugin_id: String,
    #[serde(default)]
    pub colors: BTreeMap<String, String>,
    #[serde(default)]
    pub geometry: BTreeMap<String, f32>,
}

/// A diagnostic safe to publish without including the requested or applied value.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ThemeDiagnosticSummary {
    pub code: String,
    pub token: String,
    pub theme: ThemeMode,
}

/// Checks one project theme against the built-in light and dark themes at a 900 px reference height.
pub fn project_theme_diagnostics(request: &ThemeOverrideRequest) -> Vec<ThemeDiagnosticSummary> {
    const REFERENCE_HEIGHT_PX: f32 = 900.0;
    const MAX_PER_MODE: usize = 32;
    const MAX_TOKEN_CHARS: usize = 128;

    let defaults = ThemeTokenStore::from_embedded();
    let mut summaries = Vec::new();
    for theme in [ThemeMode::Light, ThemeMode::Dark] {
        let mut store = defaults.clone();
        store.apply_overrides_inner(Origin::Project, theme, REFERENCE_HEIGHT_PX, request);
        let mut seen = BTreeSet::new();
        summaries.extend(
            store
                .diagnostics
                .iter()
                .filter(|diag| seen.insert((diag.code.as_str(), diag.token.as_str())))
                .take(MAX_PER_MODE)
                .map(|diag| ThemeDiagnosticSummary {
                    code: diag.code.clone(),
                    token: diag.token.chars().take(MAX_TOKEN_CHARS).collect(),
                    theme,
                }),
        );
    }
    summaries
}

/// Semantic color and geometry token store initialized from embedded `theme-tokens.json`.
#[derive(Clone, Debug)]
pub struct ThemeTokenStore {
    semantic_order: Vec<String>,
    defaults_light: BTreeMap<String, Color>,
    defaults_dark: BTreeMap<String, Color>,
    active_light: BTreeMap<String, Color>,
    active_dark: BTreeMap<String, Color>,
    syntax_light: BTreeMap<String, Color>,
    syntax_dark: BTreeMap<String, Color>,
    scrim_light: Color,
    scrim_dark: Color,
    tone_map: BTreeMap<String, String>,
    default_geometry: GeometryTokens,
    active_geometry: GeometryTokens,
    /// `active_geometry` with `text_base` multiplied by `font_scale`. Frames lay out with it.
    frame_geometry: GeometryTokens,
    font_scale: f32,
    geometry_count: usize,
    geometry_bounds: BTreeMap<String, (f32, Option<f32>)>,
    locked_all: BTreeSet<String>,
    locked_project_session: BTreeSet<String>,
    user_global_hue_band_deg: f64,
    alpha_min: BTreeMap<String, f32>,
    constraints: BTreeMap<String, Vec<ContrastConstraint>>,
    cached_overrides: Vec<(Origin, f32, ThemeOverrideRequest)>,
    pub diagnostics: Vec<ThemeDiagnostic>,
}

#[derive(Clone, Debug)]
struct ContrastConstraint {
    against: String,
    min: f64,
}

impl Default for ThemeTokenStore {
    fn default() -> Self {
        Self::from_embedded()
    }
}

impl ThemeTokenStore {
    /// Parses the embedded `theme-tokens.json` design system source of truth.
    pub fn from_embedded() -> Self {
        match Self::from_json_str(EMBEDDED_TOKENS_JSON) {
            Ok(store) => store,
            Err(_) => Self::minimal_fallback(),
        }
    }

    /// Parses a `theme-tokens.json` document into a validated token store.
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let doc: RawThemeFile =
            serde_json::from_str(raw).map_err(|err| format!("invalid theme json: {err}"))?;

        let mut defaults_light = BTreeMap::new();
        for (k, entry) in &doc.themes.light {
            let color = parse_raw_color_entry(entry, token_allows_alpha(k))?;
            defaults_light.insert(k.clone(), color);
        }

        let mut defaults_dark = BTreeMap::new();
        for (k, entry) in &doc.themes.dark {
            let color = parse_raw_color_entry(entry, token_allows_alpha(k))?;
            defaults_dark.insert(k.clone(), color);
        }

        let mut syntax_light = BTreeMap::new();
        for (k, entry) in &doc.syntax.light {
            syntax_light.insert(k.clone(), parse_raw_color_entry(entry, false)?);
        }

        let mut syntax_dark = BTreeMap::new();
        for (k, entry) in &doc.syntax.dark {
            syntax_dark.insert(k.clone(), parse_raw_color_entry(entry, false)?);
        }

        let scrim_light = parse_raw_color_entry(&doc.materials.scrim.light, true)?;
        let scrim_dark = parse_raw_color_entry(&doc.materials.scrim.dark, true)?;

        let mut geometry_bounds = BTreeMap::new();
        for (k, g) in &doc.geometry {
            if let Some(min_v) = g.min {
                geometry_bounds.insert(k.clone(), (min_v, g.max));
            }
        }

        let geom_num = |name: &str, fallback: f32| -> f32 {
            doc.geometry
                .get(name)
                .and_then(|g| g.default.as_f64())
                .map_or(fallback, |v| v as f32)
        };
        let geom_str = |name: &str, fallback: &str| -> String {
            doc.geometry
                .get(name)
                .and_then(|g| g.default.as_str())
                .map_or_else(|| fallback.to_owned(), ToOwned::to_owned)
        };

        let default_geometry = GeometryTokens {
            radius_overlay: geom_num("radius-overlay", 14.0),
            radius_card: geom_num("radius-card", 10.0),
            radius_block: geom_num("radius-block", 6.0),
            space_unit: geom_num("space-unit", 4.0),
            font_sans: geom_str("font-sans", "system-ui, -apple-system, sans-serif"),
            font_mono: geom_str("font-mono", "ui-monospace, monospace"),
            text_base: geom_num("text-base", 13.0),
            host_island_height: geom_num("host-island-height", 40.0),
            sidebar_left_width: geom_num("sidebar-left-width", 232.0),
            sidebar_right_width: geom_num("sidebar-right-width", 420.0),
            panel_bottom_height: geom_num("panel-bottom-height", 220.0),
        };

        let mut constraints = BTreeMap::new();
        for (fg, list) in doc.override_clamp.color.constraints {
            let mapped = list
                .into_iter()
                .map(|c| ContrastConstraint {
                    against: c.against,
                    min: c.min,
                })
                .collect();
            constraints.insert(fg, mapped);
        }

        Ok(Self {
            semantic_order: doc.semantic_order,
            active_light: defaults_light.clone(),
            active_dark: defaults_dark.clone(),
            defaults_light,
            defaults_dark,
            syntax_light,
            syntax_dark,
            scrim_light,
            scrim_dark,
            tone_map: doc.tone_map,
            active_geometry: default_geometry.clone(),
            frame_geometry: default_geometry.clone(),
            font_scale: 1.0,
            default_geometry,
            geometry_count: doc.geometry.len(),
            geometry_bounds,
            locked_all: doc.override_clamp.locked.all_origins.into_iter().collect(),
            locked_project_session: doc
                .override_clamp
                .locked
                .project_and_session_origins
                .into_iter()
                .collect(),
            user_global_hue_band_deg: doc.override_clamp.locked.user_global_hue_band_deg,
            alpha_min: doc.override_clamp.color.alpha_min,
            constraints,
            cached_overrides: Vec::new(),
            diagnostics: Vec::new(),
        })
    }

    pub fn semantic_token_names(&self) -> &[String] {
        &self.semantic_order
    }

    pub fn total_token_count(&self) -> usize {
        self.semantic_order.len() + self.geometry_count
    }

    /// Geometry for layout, with the font scale applied to `text_base`.
    pub fn geometry(&self) -> &GeometryTokens {
        &self.frame_geometry
    }

    /// Multiplies `text_base` after the override clamp, so a larger reading size reaches every
    /// layout without lifting the cap on theme overrides. The scale is clamped to
    /// `FONT_SCALE_RANGE` and survives override changes. Returns the scale in effect.
    pub fn set_font_scale(&mut self, scale: f32) -> f32 {
        self.font_scale = if scale.is_finite() {
            scale.clamp(*FONT_SCALE_RANGE.start(), *FONT_SCALE_RANGE.end())
        } else {
            1.0
        };
        self.sync_frame_geometry();
        self.font_scale
    }

    fn sync_frame_geometry(&mut self) {
        self.frame_geometry = self.active_geometry.clone();
        self.frame_geometry.text_base *= self.font_scale;
    }

    pub fn color(&self, mode: ThemeMode, token: &str) -> Color {
        let map = match mode {
            ThemeMode::Light => &self.active_light,
            ThemeMode::Dark => &self.active_dark,
        };
        map.get(token)
            .copied()
            .unwrap_or_else(|| Color::rgb(128, 128, 128))
    }

    pub fn syntax_color(&self, mode: ThemeMode, role: &str) -> Color {
        let map = match mode {
            ThemeMode::Light => &self.syntax_light,
            ThemeMode::Dark => &self.syntax_dark,
        };
        map.get(role)
            .copied()
            .unwrap_or_else(|| self.color(mode, "ink"))
    }

    /// Translucent fill that dims the stage under a modal. Host only, so overrides never reach it.
    pub fn scrim(&self, mode: ThemeMode) -> Color {
        match mode {
            ThemeMode::Light => self.scrim_light,
            ThemeMode::Dark => self.scrim_dark,
        }
    }

    /// Maps a `ViewSpec` `Tone` to the host semantic color token.
    pub fn tone_color(&self, mode: ThemeMode, tone: Option<Tone>) -> Color {
        let key = match tone.unwrap_or(Tone::Default) {
            Tone::Default => "default",
            Tone::Muted => "muted",
            Tone::Accent => "accent",
            Tone::Success => "success",
            Tone::Warning => "warning",
            Tone::Danger => "danger",
        };
        let token = self.tone_map.get(key).map_or("ink", String::as_str);
        self.color(mode, token)
    }

    /// Resets active tokens back to the built-in Light and Dark defaults.
    pub fn reset_overrides(&mut self) {
        self.active_light = self.defaults_light.clone();
        self.active_dark = self.defaults_dark.clone();
        self.active_geometry = self.default_geometry.clone();
        self.sync_frame_geometry();
        self.cached_overrides.clear();
        self.diagnostics.clear();
    }

    /// Replaces the project declarations while keeping host and user preferences.
    pub fn replace_project_overrides(
        &mut self,
        mode: ThemeMode,
        viewport_height: f32,
        requests: impl IntoIterator<Item = ThemeOverrideRequest>,
    ) {
        self.cached_overrides
            .retain(|(origin, _, _)| *origin != Origin::Project);
        self.cached_overrides.extend(
            requests
                .into_iter()
                .map(|req| (Origin::Project, viewport_height, req)),
        );
        self.cached_overrides.sort_by_key(|(origin, _, _)| *origin);
        self.replay_overrides_for_mode(mode);
    }

    /// Replays cached overrides onto `mode` after switching Light or Dark theme.
    pub fn replay_overrides_for_mode(&mut self, mode: ThemeMode) {
        self.diagnostics.clear();
        match mode {
            ThemeMode::Light => self.active_light = self.defaults_light.clone(),
            ThemeMode::Dark => self.active_dark = self.defaults_dark.clone(),
        }
        self.active_geometry = self.default_geometry.clone();
        let cached = self.cached_overrides.clone();
        for (origin, viewport_h, req) in &cached {
            self.apply_overrides_inner(*origin, mode, *viewport_h, req);
        }
        self.sync_frame_geometry();
    }

    /// Applies color and geometry overrides in one deterministic clamping pass.
    pub fn apply_overrides(
        &mut self,
        origin: Origin,
        mode: ThemeMode,
        viewport_height: f32,
        req: &ThemeOverrideRequest,
    ) {
        self.cached_overrides
            .push((origin, viewport_height, req.clone()));
        self.apply_overrides_inner(origin, mode, viewport_height, req);
        self.sync_frame_geometry();
    }

    fn apply_overrides_inner(
        &mut self,
        origin: Origin,
        mode: ThemeMode,
        viewport_height: f32,
        req: &ThemeOverrideRequest,
    ) {
        let mut requested_tokens = BTreeSet::new();
        for (token, raw_val) in &req.colors {
            if !self.defaults_light.contains_key(token) && !self.defaults_dark.contains_key(token) {
                self.record_unknown_token(mode, req, token, raw_val.clone());
                continue;
            }
            if self.is_token_locked(origin, token) {
                self.diagnostics.push(ThemeDiagnostic {
                    code: "token_locked".to_owned(),
                    token: token.clone(),
                    theme: mode.as_str().to_owned(),
                    requested: raw_val.clone(),
                    applied: self.color(mode, token).to_css(),
                    pair: None,
                    ratio_before: None,
                    ratio_after: None,
                    plugin_id: req.plugin_id.clone(),
                });
                continue;
            }
            let parsed = match parse_override_color(raw_val, token_allows_alpha(token)) {
                Ok(c) => self.clamp_alpha(mode, req, token, raw_val, c),
                Err(code) => {
                    self.diagnostics.push(ThemeDiagnostic {
                        code: code.to_owned(),
                        token: token.clone(),
                        theme: mode.as_str().to_owned(),
                        requested: raw_val.clone(),
                        applied: self.color(mode, token).to_css(),
                        pair: None,
                        ratio_before: None,
                        ratio_after: None,
                        plugin_id: req.plugin_id.clone(),
                    });
                    continue;
                }
            };

            if origin == Origin::UserGlobal && self.locked_project_session.contains(token) {
                let default_color = self.default_color(mode, token);
                let parsed_ok = parsed.to_oklch();
                let hue_diff = angular_diff_deg(parsed_ok.h, default_color.to_oklch().h);
                if parsed_ok.c < 0.02 || hue_diff > self.user_global_hue_band_deg {
                    self.diagnostics.push(ThemeDiagnostic {
                        code: "token_locked".to_owned(),
                        token: token.clone(),
                        theme: mode.as_str().to_owned(),
                        requested: raw_val.clone(),
                        applied: default_color.to_css(),
                        pair: None,
                        ratio_before: None,
                        ratio_after: None,
                        plugin_id: req.plugin_id.clone(),
                    });
                    continue;
                }
            }

            if self.set_active_color(mode, token, parsed) {
                requested_tokens.insert(token.clone());
            }
        }

        self.clamp_contrast_for_overrides(mode, &req.plugin_id, &requested_tokens, &req.colors);

        for (token, &raw_num) in &req.geometry {
            if self.geometry_current_value(token).is_none() {
                self.record_unknown_token(mode, req, token, raw_num.to_string());
                continue;
            }
            if self.is_token_locked(origin, token) {
                let current_val = self
                    .geometry_current_value(token)
                    .map_or_else(|| "locked".to_owned(), |v| format!("{v}"));
                self.diagnostics.push(ThemeDiagnostic {
                    code: "token_locked".to_owned(),
                    token: token.clone(),
                    theme: mode.as_str().to_owned(),
                    requested: format!("{raw_num}"),
                    applied: current_val,
                    pair: None,
                    ratio_before: None,
                    ratio_after: None,
                    plugin_id: req.plugin_id.clone(),
                });
                continue;
            }
            if !raw_num.is_finite() {
                self.diagnostics.push(ThemeDiagnostic {
                    code: "invalid_value".to_owned(),
                    token: token.clone(),
                    theme: mode.as_str().to_owned(),
                    requested: format!("{raw_num}"),
                    applied: "default".to_owned(),
                    pair: None,
                    ratio_before: None,
                    ratio_after: None,
                    plugin_id: req.plugin_id.clone(),
                });
                continue;
            }
            let (min_v, max_v) = if token == "panel-bottom-height" {
                let max_panel = (0.6 * (viewport_height - HOST_SAFE_BOTTOM)).max(120.0);
                (120.0, max_panel)
            } else if let Some(&(lo, Some(hi))) = self.geometry_bounds.get(token) {
                (lo, hi)
            } else {
                continue;
            };
            let clamped = raw_num.clamp(min_v, max_v);
            if (clamped - raw_num).abs() > f32::EPSILON {
                self.diagnostics.push(ThemeDiagnostic {
                    code: "geometry_clamped".to_owned(),
                    token: token.clone(),
                    theme: mode.as_str().to_owned(),
                    requested: format!("{raw_num}"),
                    applied: format!("{clamped}"),
                    pair: None,
                    ratio_before: None,
                    ratio_after: None,
                    plugin_id: req.plugin_id.clone(),
                });
            }
            match token.as_str() {
                "radius-overlay" => self.active_geometry.radius_overlay = clamped,
                "radius-card" => self.active_geometry.radius_card = clamped,
                "radius-block" => self.active_geometry.radius_block = clamped,
                "space-unit" => self.active_geometry.space_unit = clamped,
                "text-base" => self.active_geometry.text_base = clamped,
                "sidebar-left-width" => self.active_geometry.sidebar_left_width = clamped,
                "sidebar-right-width" => self.active_geometry.sidebar_right_width = clamped,
                "panel-bottom-height" => self.active_geometry.panel_bottom_height = clamped,
                _ => {}
            }
        }
    }

    fn is_token_locked(&self, origin: Origin, token: &str) -> bool {
        if self.locked_all.contains(token) {
            return true;
        }
        if origin >= Origin::Project && self.locked_project_session.contains(token) {
            return true;
        }
        false
    }

    fn record_unknown_token(
        &mut self,
        mode: ThemeMode,
        req: &ThemeOverrideRequest,
        token: &str,
        requested: String,
    ) {
        self.diagnostics.push(ThemeDiagnostic {
            code: "unknown_token".to_owned(),
            token: token.to_owned(),
            theme: mode.as_str().to_owned(),
            requested,
            applied: String::new(),
            pair: None,
            ratio_before: None,
            ratio_after: None,
            plugin_id: req.plugin_id.clone(),
        });
    }

    /// Raises the alpha of a translucent override to the token's floor and records `alpha_clamped`.
    fn clamp_alpha(
        &mut self,
        mode: ThemeMode,
        req: &ThemeOverrideRequest,
        token: &str,
        raw_val: &str,
        color: Color,
    ) -> Color {
        let Some(&min) = self.alpha_min.get(token) else {
            return color;
        };
        let floor = (min.clamp(0.0, 1.0) * 255.0).round() as u8;
        if color.a >= floor {
            return color;
        }
        let applied = Color { a: floor, ..color };
        self.diagnostics.push(ThemeDiagnostic {
            code: "alpha_clamped".to_owned(),
            token: token.to_owned(),
            theme: mode.as_str().to_owned(),
            requested: raw_val.to_owned(),
            applied: applied.to_css(),
            pair: None,
            ratio_before: None,
            ratio_after: None,
            plugin_id: req.plugin_id.clone(),
        });
        applied
    }

    /// Built-in value of `token` in `mode`. Overrides never reach it, so the host islands read it.
    pub fn default_color(&self, mode: ThemeMode, token: &str) -> Color {
        let map = match mode {
            ThemeMode::Light => &self.defaults_light,
            ThemeMode::Dark => &self.defaults_dark,
        };
        map.get(token)
            .copied()
            .unwrap_or_else(|| Color::rgb(128, 128, 128))
    }

    fn set_active_color(&mut self, mode: ThemeMode, token: &str, color: Color) -> bool {
        let map = match mode {
            ThemeMode::Light => &mut self.active_light,
            ThemeMode::Dark => &mut self.active_dark,
        };
        if let Some(slot) = map.get_mut(token) {
            *slot = color;
            true
        } else {
            false
        }
    }

    fn geometry_current_value(&self, token: &str) -> Option<f32> {
        match token {
            "radius-overlay" => Some(self.active_geometry.radius_overlay),
            "radius-card" => Some(self.active_geometry.radius_card),
            "radius-block" => Some(self.active_geometry.radius_block),
            "space-unit" => Some(self.active_geometry.space_unit),
            "text-base" => Some(self.active_geometry.text_base),
            "host-island-height" => Some(self.active_geometry.host_island_height),
            "sidebar-left-width" => Some(self.active_geometry.sidebar_left_width),
            "sidebar-right-width" => Some(self.active_geometry.sidebar_right_width),
            "panel-bottom-height" => Some(self.active_geometry.panel_bottom_height),
            _ => None,
        }
    }

    fn clamp_contrast_for_overrides(
        &mut self,
        mode: ThemeMode,
        plugin_id: &str,
        overridden: &BTreeSet<String>,
        requested_raw: &BTreeMap<String, String>,
    ) {
        let pairs: Vec<(String, String, f64)> = self
            .constraints
            .iter()
            .flat_map(|(fg, items)| {
                items
                    .iter()
                    .map(|c| (fg.clone(), c.against.clone(), c.min))
                    .collect::<Vec<_>>()
            })
            .collect();

        let mut active_overridden = overridden.clone();
        for pass in 0..3 {
            let mut changed = false;
            for (fg_tok, bg_tok, min_ratio) in &pairs {
                let fg_overridden = active_overridden.contains(fg_tok);
                let bg_overridden = active_overridden.contains(bg_tok);
                if !fg_overridden && !bg_overridden {
                    continue;
                }
                let fg = self.color(mode, fg_tok);
                let bg = self.color(mode, bg_tok);
                let ratio_before = fg.contrast_ratio(bg);
                if ratio_before >= *min_ratio {
                    continue;
                }

                let target_ratio = *min_ratio + 0.05;
                if pass == 0 && !fg_overridden && bg_overridden {
                    let adjusted_bg = adjust_lightness_for_contrast(bg, fg, target_ratio);
                    self.set_active_color(mode, bg_tok, adjusted_bg);
                    active_overridden.insert(bg_tok.clone());
                    changed = true;
                    let ratio_after = fg.contrast_ratio(adjusted_bg);
                    self.diagnostics.push(ThemeDiagnostic {
                        code: "contrast_clamped".to_owned(),
                        token: bg_tok.clone(),
                        theme: mode.as_str().to_owned(),
                        requested: requested_raw
                            .get(bg_tok)
                            .cloned()
                            .unwrap_or_else(|| bg.to_hex()),
                        applied: adjusted_bg.to_hex(),
                        pair: Some(format!("{fg_tok} on {bg_tok}")),
                        ratio_before: Some(round2(ratio_before)),
                        ratio_after: Some(round2(ratio_after)),
                        plugin_id: plugin_id.to_owned(),
                    });
                } else {
                    let adjusted_fg = adjust_lightness_for_contrast(fg, bg, target_ratio);
                    self.set_active_color(mode, fg_tok, adjusted_fg);
                    active_overridden.insert(fg_tok.clone());
                    changed = true;
                    let ratio_after = adjusted_fg.contrast_ratio(bg);
                    self.diagnostics.push(ThemeDiagnostic {
                        code: "contrast_clamped".to_owned(),
                        token: fg_tok.clone(),
                        theme: mode.as_str().to_owned(),
                        requested: requested_raw
                            .get(fg_tok)
                            .cloned()
                            .unwrap_or_else(|| fg.to_hex()),
                        applied: adjusted_fg.to_hex(),
                        pair: Some(format!("{fg_tok} on {bg_tok}")),
                        ratio_before: Some(round2(ratio_before)),
                        ratio_after: Some(round2(ratio_after)),
                        plugin_id: plugin_id.to_owned(),
                    });
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn minimal_fallback() -> Self {
        let mut light = BTreeMap::new();
        light.insert("paper".to_owned(), Color::rgb(0xFF, 0xFF, 0xFF));
        light.insert("ink".to_owned(), Color::rgb(0x1B, 0x1B, 0x1A));
        let mut dark = BTreeMap::new();
        dark.insert("paper".to_owned(), Color::rgb(0x15, 0x16, 0x18));
        dark.insert("ink".to_owned(), Color::rgb(0xEC, 0xEC, 0xEA));
        dark.insert("card-raised".to_owned(), Color::rgb(0x23, 0x25, 0x28));
        dark.insert("accent".to_owned(), Color::rgb(0x6B, 0x9D, 0xFF));
        let geometry = GeometryTokens {
            radius_overlay: 14.0,
            radius_card: 10.0,
            radius_block: 6.0,
            space_unit: 4.0,
            font_sans: "system-ui, sans-serif".to_owned(),
            font_mono: "ui-monospace, monospace".to_owned(),
            text_base: 13.0,
            host_island_height: 40.0,
            sidebar_left_width: 232.0,
            sidebar_right_width: 420.0,
            panel_bottom_height: 220.0,
        };
        Self {
            semantic_order: Vec::new(),
            defaults_light: light.clone(),
            defaults_dark: dark.clone(),
            active_light: light,
            active_dark: dark,
            syntax_light: BTreeMap::new(),
            syntax_dark: BTreeMap::new(),
            scrim_light: Color::rgba(0, 0, 0, 18),
            scrim_dark: Color::rgba(0, 0, 0, 82),
            tone_map: BTreeMap::new(),
            default_geometry: geometry.clone(),
            frame_geometry: geometry.clone(),
            font_scale: 1.0,
            active_geometry: geometry,
            geometry_count: 0,
            geometry_bounds: BTreeMap::new(),
            locked_all: BTreeSet::new(),
            locked_project_session: BTreeSet::new(),
            user_global_hue_band_deg: 20.0,
            alpha_min: BTreeMap::new(),
            constraints: BTreeMap::new(),
            cached_overrides: Vec::new(),
            diagnostics: Vec::new(),
        }
    }
}

fn adjust_lightness_for_contrast(moving: Color, fixed: Color, target_ratio: f64) -> Color {
    let base_ok = moving.to_oklch();
    let fixed_lum = fixed.relative_luminance();
    let preferred_dir = if fixed_lum > 0.179 { -1.0 } else { 1.0 };

    if let Some(found) = walk_lightness(base_ok, fixed, target_ratio, preferred_dir) {
        return found;
    }
    if let Some(found) = walk_lightness(base_ok, fixed, target_ratio, -preferred_dir) {
        return found;
    }

    let black = Color::rgb(0, 0, 0);
    let white = Color::rgb(255, 255, 255);
    if black.contrast_ratio(fixed) >= white.contrast_ratio(fixed) {
        black
    } else {
        white
    }
}

fn walk_lightness(base: Oklch, fixed: Color, target_ratio: f64, dir: f64) -> Option<Color> {
    let mut l = base.l;
    for _ in 0..=220 {
        let candidate = Oklch {
            l: l.clamp(0.0, 1.0),
            c: base.c,
            h: base.h,
        }
        .to_srgb_gamut();
        if candidate.contrast_ratio(fixed) >= target_ratio {
            return Some(candidate);
        }
        let next = l + dir * 0.005;
        if !(0.0..=1.0).contains(&next) {
            let edge = Oklch {
                l: if dir > 0.0 { 1.0 } else { 0.0 },
                c: 0.0,
                h: base.h,
            }
            .to_srgb_gamut();
            if edge.contrast_ratio(fixed) >= target_ratio {
                return Some(edge);
            }
            return None;
        }
        l = next;
    }
    None
}

fn angular_diff_deg(a: f64, b: f64) -> f64 {
    let diff = (a - b).rem_euclid(360.0);
    if diff > 180.0 { 360.0 - diff } else { diff }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn srgb_u8_to_linear(v: u8) -> f64 {
    let c = f64::from(v) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_u8(rgb: [f64; 3]) -> Color {
    let conv = |c: f64| -> u8 {
        let clamped = c.clamp(0.0, 1.0);
        let s = if clamped <= 0.0031308 {
            12.92 * clamped
        } else {
            1.055 * clamped.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round().clamp(0.0, 255.0) as u8
    };
    Color::rgb(conv(rgb[0]), conv(rgb[1]), conv(rgb[2]))
}

fn oklch_to_linear_srgb_unchecked(big_l: f64, c: f64, h_deg: f64) -> Option<[f64; 3]> {
    if !big_l.is_finite() || !c.is_finite() || !h_deg.is_finite() {
        return None;
    }
    let rad = h_deg.to_radians();
    let a = c * rad.cos();
    let b_ok = c * rad.sin();
    let l_ = big_l + 0.3963377774 * a + 0.2158037573 * b_ok;
    let m_ = big_l - 0.1055613458 * a - 0.0638541728 * b_ok;
    let s_ = big_l - 0.0894841775 * a - 1.2914855480 * b_ok;
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    Some([
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ])
}

fn in_srgb_gamut(rgb: [f64; 3]) -> bool {
    const EPS: f64 = 1e-6;
    rgb.iter().all(|&v| (-EPS..=1.0 + EPS).contains(&v))
}

fn parse_raw_color_entry(entry: &RawColorEntry, allow_alpha: bool) -> Result<Color, String> {
    if let Some(hex) = &entry.hex {
        parse_hex(hex, allow_alpha).map_err(ToOwned::to_owned)
    } else if let Some(rgba) = &entry.rgba {
        parse_rgba(rgba, allow_alpha).map_err(ToOwned::to_owned)
    } else if let Some(oklch) = &entry.oklch {
        parse_oklch(oklch, allow_alpha).map_err(ToOwned::to_owned)
    } else {
        Err("missing color field".to_owned())
    }
}

/// Only glass, separator and state layer tokens may carry alpha. Every other token is opaque.
fn token_allows_alpha(token: &str) -> bool {
    token.starts_with("glass-")
        || token == "sep"
        || token.starts_with("sep-")
        || matches!(token, "hover" | "selected")
}

fn parse_override_color(raw: &str, allow_alpha: bool) -> Result<Color, &'static str> {
    let trimmed = raw.trim();
    if trimmed.starts_with('#') {
        parse_hex(trimmed, allow_alpha)
    } else if trimmed.starts_with("oklch(") {
        parse_oklch(trimmed, allow_alpha)
    } else {
        Err("invalid_color")
    }
}

fn parse_hex(raw: &str, allow_alpha: bool) -> Result<Color, &'static str> {
    let hex = raw.trim().strip_prefix('#').ok_or("invalid_color")?;
    match hex.len() {
        6 => {
            let r = u8::from_str_radix(hex.get(0..2).ok_or("invalid_color")?, 16)
                .map_err(|_| "invalid_color")?;
            let g = u8::from_str_radix(hex.get(2..4).ok_or("invalid_color")?, 16)
                .map_err(|_| "invalid_color")?;
            let b = u8::from_str_radix(hex.get(4..6).ok_or("invalid_color")?, 16)
                .map_err(|_| "invalid_color")?;
            Ok(Color::rgb(r, g, b))
        }
        8 => {
            let r = u8::from_str_radix(hex.get(0..2).ok_or("invalid_color")?, 16)
                .map_err(|_| "invalid_color")?;
            let g = u8::from_str_radix(hex.get(2..4).ok_or("invalid_color")?, 16)
                .map_err(|_| "invalid_color")?;
            let b = u8::from_str_radix(hex.get(4..6).ok_or("invalid_color")?, 16)
                .map_err(|_| "invalid_color")?;
            let a = u8::from_str_radix(hex.get(6..8).ok_or("invalid_color")?, 16)
                .map_err(|_| "invalid_color")?;
            if !allow_alpha && a < 255 {
                return Err("invalid_color");
            }
            Ok(Color::rgba(r, g, b, a))
        }
        _ => Err("invalid_color"),
    }
}

fn parse_rgba(raw: &str, allow_alpha: bool) -> Result<Color, &'static str> {
    let inner = raw
        .trim()
        .strip_prefix("rgba(")
        .and_then(|s| s.strip_suffix(')'))
        .ok_or("invalid_color")?;
    let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
    if parts.len() != 4 {
        return Err("invalid_color");
    }
    let r: u8 = parts
        .first()
        .and_then(|s| s.parse().ok())
        .ok_or("invalid_color")?;
    let g: u8 = parts
        .get(1)
        .and_then(|s| s.parse().ok())
        .ok_or("invalid_color")?;
    let b: u8 = parts
        .get(2)
        .and_then(|s| s.parse().ok())
        .ok_or("invalid_color")?;
    let alpha: f32 = parts
        .get(3)
        .and_then(|s| s.parse().ok())
        .ok_or("invalid_color")?;
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) || (!allow_alpha && alpha < 1.0) {
        return Err("invalid_color");
    }
    Ok(Color::rgb(r, g, b).faded(alpha))
}

fn parse_oklch(raw: &str, allow_alpha: bool) -> Result<Color, &'static str> {
    let inner = raw
        .trim()
        .strip_prefix("oklch(")
        .and_then(|s| s.strip_suffix(')'))
        .ok_or("invalid_color")?;
    let (coords_str, alpha) = if let Some((left, right)) = inner.split_once('/') {
        let a: f64 = right.trim().parse().map_err(|_| "invalid_color")?;
        if !a.is_finite() || !(0.0..=1.0).contains(&a) || (!allow_alpha && a < 1.0) {
            return Err("invalid_color");
        }
        (left.trim(), a)
    } else {
        (inner.trim(), 1.0)
    };
    let coords: Vec<&str> = coords_str.split_whitespace().collect();
    if coords.len() != 3 {
        return Err("invalid_color");
    }
    let l_str = coords.first().copied().ok_or("invalid_color")?;
    let l: f64 = if let Some(pct) = l_str.strip_suffix('%') {
        pct.parse::<f64>().map_err(|_| "invalid_color")? / 100.0
    } else {
        l_str.parse().map_err(|_| "invalid_color")?
    };
    let c: f64 = coords
        .get(1)
        .and_then(|s| s.parse().ok())
        .ok_or("invalid_color")?;
    let h: f64 = coords
        .get(2)
        .and_then(|s| s.parse().ok())
        .ok_or("invalid_color")?;
    if !l.is_finite() || !c.is_finite() || !h.is_finite() || c < 0.0 {
        return Err("invalid_color");
    }
    let color = Oklch { l, c, h }.to_srgb_gamut();
    Ok(color.faded(alpha as f32))
}

#[derive(Deserialize)]
struct RawThemeFile {
    semantic_order: Vec<String>,
    themes: RawThemes,
    materials: RawMaterials,
    tone_map: BTreeMap<String, String>,
    syntax: RawThemes,
    geometry: BTreeMap<String, RawGeometryEntry>,
    override_clamp: RawOverrideClamp,
}

#[derive(Deserialize)]
struct RawThemes {
    light: BTreeMap<String, RawColorEntry>,
    dark: BTreeMap<String, RawColorEntry>,
}

#[derive(Deserialize)]
struct RawColorEntry {
    hex: Option<String>,
    oklch: Option<String>,
    rgba: Option<String>,
}

#[derive(Deserialize)]
struct RawMaterials {
    scrim: RawModeColor,
}

#[derive(Deserialize)]
struct RawModeColor {
    light: RawColorEntry,
    dark: RawColorEntry,
}

#[derive(Deserialize)]
struct RawGeometryEntry {
    default: Value,
    min: Option<f32>,
    max: Option<f32>,
}

#[derive(Deserialize)]
struct RawOverrideClamp {
    locked: RawLocked,
    color: RawColorClamp,
}

#[derive(Deserialize)]
struct RawLocked {
    all_origins: Vec<String>,
    project_and_session_origins: Vec<String>,
    user_global_hue_band_deg: f64,
}

#[derive(Deserialize)]
struct RawColorClamp {
    alpha_min: BTreeMap<String, f32>,
    constraints: BTreeMap<String, Vec<RawConstraint>>,
}

#[derive(Deserialize)]
struct RawConstraint {
    against: String,
    min: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(
        plugin_id: &str,
        colors: &[(&str, &str)],
        geometry: &[(&str, f32)],
    ) -> ThemeOverrideRequest {
        ThemeOverrideRequest {
            plugin_id: plugin_id.to_owned(),
            colors: colors
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
            geometry: geometry
                .iter()
                .map(|(k, v)| ((*k).to_owned(), *v))
                .collect(),
        }
    }

    fn has_diag(store: &ThemeTokenStore, code: &str, token: &str) -> bool {
        store
            .diagnostics
            .iter()
            .any(|d| d.code == code && d.token == token)
    }

    #[test]
    fn font_scale_multiplies_text_base_after_the_override_clamp() {
        let mut store = ThemeTokenStore::from_embedded();
        let defaults = store.geometry().clone();
        assert_eq!(store.set_font_scale(1.0), 1.0);
        assert_eq!(store.geometry(), &defaults);
        assert_eq!(store.set_font_scale(3.0), *FONT_SCALE_RANGE.end());
        assert_eq!(store.set_font_scale(0.5), *FONT_SCALE_RANGE.start());
        assert_eq!(store.set_font_scale(f32::INFINITY), 1.0);

        store.set_font_scale(1.3);
        assert!((store.geometry().text_base - 16.9).abs() < 1e-4);
        assert_eq!(store.geometry().space_unit, defaults.space_unit);
        // An override stays under its own cap and the scale applies on top of it.
        let big = request("example.theme", &[], &[("text-base", 40.0)]);
        store.apply_overrides(Origin::Project, ThemeMode::Light, 900.0, &big);
        assert!(has_diag(&store, "geometry_clamped", "text-base"));
        assert!((store.geometry().text_base - 16.0 * 1.3).abs() < 1e-4);
        store.replay_overrides_for_mode(ThemeMode::Dark);
        assert!((store.geometry().text_base - 16.0 * 1.3).abs() < 1e-4);
        store.reset_overrides();
        assert!((store.geometry().text_base - 16.9).abs() < 1e-4);
        store.set_font_scale(1.0);
        assert_eq!(store.geometry(), &defaults);
    }

    #[test]
    fn loads_semantic_tokens_radius_ladder_and_workbench_palette() {
        let store = ThemeTokenStore::from_embedded();
        assert_eq!(store.semantic_token_names().len(), 29);
        assert_eq!(store.total_token_count(), 40);
        let cases = [
            (ThemeMode::Light, "canvas", "#F3F3F1"),
            (ThemeMode::Light, "paper", "#FFFFFF"),
            (ThemeMode::Light, "bubble", "#F4F4F2"),
            (ThemeMode::Light, "ink-3", "#9A9A94"),
            (ThemeMode::Light, "accent", "#2463EB"),
            (ThemeMode::Light, "warn-dot", "#D97706"),
            (ThemeMode::Dark, "canvas", "#0E0F11"),
            (ThemeMode::Dark, "paper", "#151618"),
            (ThemeMode::Dark, "card-raised", "#232528"),
            (ThemeMode::Dark, "accent", "#6B9DFF"),
            (ThemeMode::Dark, "accent-fill", "#3A74F2"),
            (ThemeMode::Dark, "err", "#F47067"),
        ];
        for (mode, token, hex) in cases {
            assert_eq!(store.color(mode, token).to_hex(), hex, "{} {token}", mode.as_str());
        }
        let hover = store.color(ThemeMode::Light, "hover");
        assert_eq!((hover.to_hex().as_str(), hover.a), ("#000000", 0x0A));
        let syntax = [
            "comment", "function", "keyword", "number", "operator", "plain", "string", "type",
        ];
        for map in [&store.syntax_light, &store.syntax_dark] {
            assert!(map.keys().map(String::as_str).eq(syntax));
        }
        assert_eq!(store.syntax_color(ThemeMode::Light, "keyword").to_hex(), "#7A3FC4");
        assert_eq!(store.syntax_color(ThemeMode::Dark, "type").to_hex(), "#5EC4B6");
        let geom = store.geometry();
        assert_eq!(
            (geom.radius_overlay, geom.radius_card, geom.radius_block),
            (14.0, 10.0, 6.0)
        );
        assert_eq!(geom.capsule(28.0), 14.0);
        assert_eq!(geom.concentric(geom.radius_overlay, 6.0), 8.0);
        assert_eq!(geom.host_island_height, 40.0);
        assert_eq!(
            (geom.sidebar_left_width, geom.sidebar_right_width),
            (232.0, 420.0)
        );
        for mode in [ThemeMode::Light, ThemeMode::Dark] {
            for name in store.semantic_token_names() {
                let translucent = token_allows_alpha(name);
                assert_eq!(store.color(mode, name).a < 255, translucent, "{name}");
            }
            assert!(store.scrim(mode).a < 255);
        }
    }

    #[test]
    fn all_default_contrast_constraints_pass_in_both_themes() {
        let store = ThemeTokenStore::from_embedded();
        assert!(!store.constraints.is_empty());
        for mode in [ThemeMode::Light, ThemeMode::Dark] {
            for (fg_tok, list) in &store.constraints {
                let fg = store.color(mode, fg_tok);
                for c in list {
                    let bg = store.color(mode, &c.against);
                    assert!(fg.a == 255 && bg.a == 255, "{fg_tok} on {}", c.against);
                    let ratio = fg.contrast_ratio(bg);
                    assert!(
                        ratio >= c.min,
                        "{} pair {fg_tok} on {} got {ratio:.2} < {}",
                        mode.as_str(),
                        c.against,
                        c.min
                    );
                }
            }
        }
    }

    #[test]
    fn theme_semantic_tokens_clamp_both_modes() {
        for mode in [ThemeMode::Light, ThemeMode::Dark] {
            let mut store = ThemeTokenStore::from_embedded();
            let host_ink = store.default_color(mode, "ink");
            let faint = match mode {
                ThemeMode::Light => "#E4E4E0",
                ThemeMode::Dark => "#26272A",
            };
            store.apply_overrides(
                Origin::Project,
                mode,
                900.0,
                &request(
                    "example.theme",
                    &[
                        ("ink", "#7F7F7F"),
                        ("ink-3", faint),
                        ("err", "#00FF00"),
                        ("paper", "#FCFDFE80"),
                        ("glass-thick", "oklch(0.5 0.01 250 / 0.3)"),
                        ("sep", "#11223340"),
                        ("background", "#FFFFFF"),
                    ],
                    &[
                        ("host-island-height", 64.0),
                        ("radius-overlay", 4.0),
                        ("radius-card", 40.0),
                        ("radius-block", 8.0),
                        ("sidebar-left-width", 999.0),
                    ],
                ),
            );
            let m = mode.as_str();
            for bg in ["canvas", "paper", "card", "card-raised", "well"] {
                for (fg, min) in [("ink", 4.5), ("ink-3", 2.5)] {
                    let ratio = store.color(mode, fg).contrast_ratio(store.color(mode, bg));
                    assert!(ratio >= min, "{m} {fg} on {bg} got {ratio:.2}");
                }
            }
            assert!(has_diag(&store, "contrast_clamped", "ink"), "{m}");
            assert!(has_diag(&store, "contrast_clamped", "ink-3"), "{m}");
            assert!(has_diag(&store, "token_locked", "err"), "{m}");
            assert!(has_diag(&store, "invalid_color", "paper"), "{m}");
            assert!(has_diag(&store, "alpha_clamped", "glass-thick"), "{m}");
            assert!(has_diag(&store, "unknown_token", "background"), "{m}");
            assert!(
                has_diag(&store, "token_locked", "host-island-height"),
                "{m}"
            );
            assert_eq!(store.color(mode, "err"), store.default_color(mode, "err"));
            assert_eq!(
                store.color(mode, "paper"),
                store.default_color(mode, "paper")
            );
            assert_eq!(store.color(mode, "glass-thick").a, 204, "{m}");
            assert_eq!(
                store.color(mode, "sep"),
                Color::rgba(0x11, 0x22, 0x33, 0x40)
            );
            assert_eq!(store.default_color(mode, "ink"), host_ink);
            let geom = store.geometry();
            assert_eq!(
                (
                    geom.radius_overlay,
                    geom.radius_card,
                    geom.radius_block,
                    geom.host_island_height,
                    geom.sidebar_left_width
                ),
                (12.0, 12.0, 8.0, 40.0, 420.0),
                "{m}"
            );
        }
    }

    #[test]
    fn user_global_rejects_achromatic_status_override_and_replays_on_mode_switch() {
        let mut store = ThemeTokenStore::from_embedded();
        store.apply_overrides(
            Origin::UserGlobal,
            ThemeMode::Light,
            800.0,
            &request(
                "user.custom",
                &[("err", "#808080"), ("accent", "#1A4A76")],
                &[],
            ),
        );
        assert_eq!(store.color(ThemeMode::Light, "err").to_hex(), "#C62828");
        assert!(has_diag(&store, "token_locked", "err"));
        assert_eq!(store.color(ThemeMode::Light, "accent").to_hex(), "#1A4A76");

        store.replay_overrides_for_mode(ThemeMode::Dark);
        let dark_accent = store.color(ThemeMode::Dark, "accent");
        let dark_paper = store.color(ThemeMode::Dark, "paper");
        assert!(dark_accent.contrast_ratio(dark_paper) >= 4.5);
    }

    #[test]
    fn background_contrast_adjustment_rechecks_other_foregrounds_on_same_bg() {
        let mut store = ThemeTokenStore::from_embedded();
        store.apply_overrides(
            Origin::Project,
            ThemeMode::Light,
            800.0,
            &request("bg.theme", &[("card", "#7A7E85")], &[]),
        );
        let card = store.color(ThemeMode::Light, "card");
        for (fg, min) in [("ink", 4.5), ("ink-2", 4.5), ("ink-3", 2.5), ("accent-ink", 4.5)] {
            assert!(
                store.color(ThemeMode::Light, fg).contrast_ratio(card) >= min,
                "{fg}"
            );
        }
    }

    #[test]
    fn faded_scales_existing_alpha() {
        assert_eq!(Color::rgb(1, 2, 3).faded(0.5).a, 128);
        assert_eq!(Color::rgba(1, 2, 3, 100).faded(0.5).a, 50);
        assert_eq!(Color::rgba(1, 2, 3, 100).faded(2.0).a, 100);
    }
}
