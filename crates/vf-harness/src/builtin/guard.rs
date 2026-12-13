use serde::{Deserialize, Serialize};
use vf_harness_proto::ext::SandboxMode;
use vf_harness_proto::tree::ExecClass;

use crate::ext::{GuardInput, ToolDecision, ToolGuard};

/// Approval mode of a fine-grained session. The launch flag sets the default. A person can switch
/// one session through the host API. A model or tool payload never can.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PermissionMode {
    /// Reads run, every side effect asks a human.
    Ask,
    /// Side effects run without asking. Other guards can still deny or ask.
    FullAccess,
}

/// Core vote on every call. It never relaxes another guard because votes merge strictest first.
///
/// A fine-grained session votes by its own approval mode, or the launch `mode` when a person never
/// switched it. A team run votes by its preset instead:
/// the run never waits for a person, so every call its sandbox can confine runs, and a file
/// write in a read-only preset is denied as its sandbox would refuse it.
pub struct CoreGuard {
    pub mode: PermissionMode,
}

impl ToolGuard for CoreGuard {
    fn decide(&self, input: &GuardInput<'_>) -> Result<ToolDecision, String> {
        Ok(match (input.class, input.preset, input.approval.unwrap_or(self.mode)) {
            (ExecClass::Read, ..) => ToolDecision::Allow,
            (ExecClass::FsWrite, Some(preset), _) if preset.access == SandboxMode::ReadOnly => {
                ToolDecision::Deny
            }
            (_, Some(_), _) | (_, None, PermissionMode::FullAccess) => ToolDecision::Allow,
            (_, None, PermissionMode::Ask) => ToolDecision::AskHuman,
        })
    }
}

impl PermissionMode {
    /// The stored and wire name of the mode.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ask => "ask",
            Self::FullAccess => "full-access",
        }
    }

    /// Parses a stored mode name.
    pub fn parse(name: &str) -> Option<Self> {
        [Self::Ask, Self::FullAccess]
            .into_iter()
            .find(|mode| mode.as_str() == name)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::ext::Principal;

    #[test]
    fn a_session_mode_overrides_the_launch_mode_for_side_effects_only() {
        let principal = Principal::root(1);
        let args = json!({});
        let vote = |launch, approval, class| {
            CoreGuard { mode: launch }
                .decide(&GuardInput {
                    principal: &principal,
                    tool: "bash",
                    class,
                    args: &args,
                    preset: None,
                    approval,
                })
                .unwrap()
        };
        use PermissionMode::{Ask, FullAccess};
        let cases = [
            (Ask, None, ExecClass::Shell, ToolDecision::AskHuman),
            (Ask, Some(FullAccess), ExecClass::Shell, ToolDecision::Allow),
            (FullAccess, None, ExecClass::FsWrite, ToolDecision::Allow),
            (FullAccess, Some(Ask), ExecClass::FsWrite, ToolDecision::AskHuman),
            (Ask, Some(Ask), ExecClass::Read, ToolDecision::Allow),
        ];
        for (launch, approval, class, expected) in cases {
            assert_eq!(vote(launch, approval, class), expected, "{launch:?} {approval:?} {class:?}");
        }
        for mode in [Ask, FullAccess] {
            assert_eq!(PermissionMode::parse(mode.as_str()), Some(mode));
        }
    }
}
