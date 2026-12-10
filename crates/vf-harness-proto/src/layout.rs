use serde::{Deserialize, Serialize};

/// Identifier of a built in stage template.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuiltinStageLayout {
    #[default]
    Default,
    Focused,
    SplitCompare,
    Workbench,
}

/// Saved or previewed stage template. A plugin reference binds to a loaded hash.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum StageLayoutRef {
    Builtin {
        template_id: BuiltinStageLayout,
    },
    Plugin {
        template_id: String,
        plugin_id: String,
        content_hash: String,
    },
}

impl Default for StageLayoutRef {
    fn default() -> Self {
        Self::Builtin {
            template_id: BuiltinStageLayout::Default,
        }
    }
}

/// Reason the gallery will not apply a template.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageLayoutIneligibleReason {
    MissingTranscript,
    MissingComposer,
    HostHidden,
    DuplicateHost,
    PluginIsolated,
    InvalidView,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageLayoutTemplate {
    #[serde(flatten)]
    pub layout: StageLayoutRef,
    pub title: String,
    pub eligible: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ineligible_reason: Option<StageLayoutIneligibleReason>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageLayoutFallback {
    pub plugin_id: String,
    pub content_hash: String,
    pub code: String,
    pub pointer: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EffectiveStageLayout {
    #[serde(flatten)]
    pub layout: StageLayoutRef,
    pub folded_panes: Vec<String>,
    pub fallback: Option<StageLayoutFallback>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageLayoutState {
    pub saved: StageLayoutRef,
    pub effective: EffectiveStageLayout,
    pub preview: Option<StageLayoutRef>,
    pub templates: Vec<StageLayoutTemplate>,
}
