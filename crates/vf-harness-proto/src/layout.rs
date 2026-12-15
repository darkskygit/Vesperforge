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

/// Saved stage template.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum StageLayoutRef {
    Builtin {
        template_id: BuiltinStageLayout,
    },
}

impl Default for StageLayoutRef {
    fn default() -> Self {
        Self::Builtin {
            template_id: BuiltinStageLayout::Default,
        }
    }
}
