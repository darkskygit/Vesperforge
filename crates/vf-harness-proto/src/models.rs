//! Runtime facts an inference server reports for the models of a launch catalog.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Lifecycle state of a model on the inference server.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelState {
    Cold,
    Loading,
    Loaded,
    /// Loaded, and finishing its requests before it unloads.
    Draining,
    Evicting,
    Failed,
}

impl ModelState {
    /// Reads a server state name. A failed unload is reported as `Failed`.
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "cold" => Self::Cold,
            "loading" => Self::Loading,
            "loaded" => Self::Loaded,
            "draining" => Self::Draining,
            "evicting" => Self::Evicting,
            "failed" | "failed_transient" | "failed_permanent" | "unload_failed" => Self::Failed,
            _ => return None,
        })
    }

    /// Whether the weights sit in memory and serve requests.
    pub fn is_resident(self) -> bool {
        matches!(self, Self::Loaded | Self::Draining)
    }
}

/// What the server reported for one model. Every field is `None` when the server did not
/// report it, so a server without a model lifecycle leaves the whole value empty.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct ModelStatus {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<ModelState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residency_tier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resident_wired_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_wired_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_lanes: Option<u64>,
    /// Load progress in percent, only while the server reports one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_progress_pct: Option<f32>,
    /// Input kinds the model reads, such as `text` and `image`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_modalities: Option<Vec<String>>,
}

impl ModelStatus {
    /// Whether the model reads images. `None` when the server did not say.
    pub fn reads_images(&self) -> Option<bool> {
        self.input_modalities
            .as_ref()
            .map(|kinds| kinds.iter().any(|kind| kind == "image"))
    }

    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// The status of every catalog model and the server's wired memory limit.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct ModelCatalogStatus {
    #[serde(default)]
    pub models: BTreeMap<String, ModelStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wired_limit_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_path: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_names_map_to_states() {
        let table = [
            ("cold", Some(ModelState::Cold)),
            ("loading", Some(ModelState::Loading)),
            ("loaded", Some(ModelState::Loaded)),
            ("draining", Some(ModelState::Draining)),
            ("evicting", Some(ModelState::Evicting)),
            ("unload_failed", Some(ModelState::Failed)),
            ("failed_transient", Some(ModelState::Failed)),
            ("failed_permanent", Some(ModelState::Failed)),
            ("warm", None),
        ];
        for (name, state) in table {
            assert_eq!(ModelState::parse(name), state, "{name}");
        }
        assert!(ModelState::Draining.is_resident());
        assert!(!ModelState::Loading.is_resident());
    }

    #[test]
    fn empty_status_serializes_to_nothing_and_reads_images_from_modalities() {
        let empty = ModelStatus::default();
        assert!(empty.is_empty());
        assert_eq!(serde_json::to_value(&empty).ok(), Some(serde_json::json!({})));
        assert_eq!(empty.reads_images(), None);
        let vision = ModelStatus {
            input_modalities: Some(vec!["text".to_owned(), "image".to_owned()]),
            ..ModelStatus::default()
        };
        assert_eq!(vision.reads_images(), Some(true));
    }
}

/// A reasoning setting the backend can encode without translating it to a budget.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    #[default]
    Auto,
    None,
    Off,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl<'de> Deserialize<'de> for Effort {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(Self::Auto);
        }
        Self::parse(&trimmed.to_ascii_lowercase()).ok_or_else(|| {
            serde::de::Error::custom(format!(
                "unknown effort `{raw}`, expected one of: auto, none, off, minimal, low, medium, high, xhigh, max"
            ))
        })
    }
}

impl Effort {
    pub const NAMED: [Self; 8] = [
        Self::None,
        Self::Off,
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::Xhigh,
        Self::Max,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::None => "none",
            Self::Off => "off",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        std::iter::once(Self::Auto)
            .chain(Self::NAMED)
            .find(|effort| effort.as_str() == name)
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ModelSelection {
    pub model: String,
    #[serde(default)]
    pub effort: Effort,
}
