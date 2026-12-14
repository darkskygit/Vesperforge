//! Approval modes, the branch plan and the structured question a run asks a person.

use serde::{Deserialize, Serialize};

/// Session approval and confinement mode. Wire and stored names: `"plan"`, `"ask"`,
/// `"sandbox-auto"`, `"full-access"`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PermissionMode {
    /// Read-only exploration and planning. File writes, edits, mutating tools, plugins, external
    /// tool servers and team spawning are denied, and the shell runs under a read-only sandbox.
    Plan,
    /// Reads run. Every side effect asks a human or matches an in-memory session rule.
    Ask,
    /// Core calls the OS sandbox confines run without asking, in a workspace write boundary
    /// without network. A write under a control directory, a path outside the workspace and
    /// every tool outside the core ask a human. A host without an OS sandbox runs it as `Ask`.
    SandboxAuto,
    /// Side effects run within the workspace sandbox ceiling without asking.
    FullAccess,
}

impl PermissionMode {
    /// The stored and wire name of the mode.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Plan => "plan",
            Self::Ask => "ask",
            Self::SandboxAuto => "sandbox-auto",
            Self::FullAccess => "full-access",
        }
    }

    /// Parses a stored mode name.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "plan" => Some(Self::Plan),
            "ask" => Some(Self::Ask),
            "sandbox-auto" => Some(Self::SandboxAuto),
            "full-access" => Some(Self::FullAccess),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanStatus {
    Pending,
    InProgress,
    Completed,
    Skipped,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanItem {
    pub id: String,
    pub title: String,
    pub status: PlanStatus,
}

/// Branch plan read from the latest committed `update_plan` receipt on the path.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanSnapshot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    pub items: Vec<PlanItem>,
    /// The branch whose run committed this revision. A branch forked from an older turn reads
    /// another branch here.
    pub branch_id: String,
    /// The `ToolResult` node that committed this revision of the plan.
    pub updated_node_id: i64,
    /// Set when the agent marks the plan ready for a person to review.
    #[serde(default)]
    pub ready_to_implement: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskUserOption {
    pub id: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(default)]
    pub recommended: bool,
}

/// The one question an `ask_user` call asks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskUserQuestion {
    pub question: String,
    /// Two to four choices.
    pub options: Vec<AskUserOption>,
    #[serde(default)]
    pub multiple: bool,
    /// Whether the person may answer with own text instead of or beside the choices.
    #[serde(default)]
    pub allow_custom: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
}

/// A question that waits on an interactive branch run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskUserRequest {
    pub call_node_id: i64,
    pub fingerprint: String,
    pub run_id: i64,
    #[serde(flatten)]
    pub question: AskUserQuestion,
}

/// A person's answer to one question.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskUserAnswer {
    /// Chosen `AskUserOption.id` values, at most one when the question is not `multiple`.
    #[serde(default)]
    pub selected: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_text: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permission_modes_round_trip_their_wire_names() {
        for (mode, name) in [
            (PermissionMode::Plan, "plan"),
            (PermissionMode::Ask, "ask"),
            (PermissionMode::SandboxAuto, "sandbox-auto"),
            (PermissionMode::FullAccess, "full-access"),
        ] {
            assert_eq!(mode.as_str(), name);
            assert_eq!(PermissionMode::parse(name), Some(mode));
            assert_eq!(
                serde_json::to_value(mode).ok(),
                Some(serde_json::Value::from(name))
            );
        }
        assert_eq!(PermissionMode::parse("read-only"), None);
    }
}
