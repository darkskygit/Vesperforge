use serde::{Deserialize, Serialize};
use vf_harness_proto::ext::SandboxMode;
use vf_harness_proto::tree::ExecClass;

use crate::ext::{GuardInput, ToolDecision, ToolGuard};

/// Launch time permission mode. Only a launch flag can relax it. A request payload never can.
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
/// A fine-grained session votes by the launch `mode`. A team run votes by its preset instead:
/// the run never waits for a person, so every call its sandbox can confine runs, and a file
/// write in a read-only preset is denied as its sandbox would refuse it.
pub struct CoreGuard {
    pub mode: PermissionMode,
}

impl ToolGuard for CoreGuard {
    fn decide(&self, input: &GuardInput<'_>) -> Result<ToolDecision, String> {
        Ok(match (input.class, input.preset, self.mode) {
            (ExecClass::Read, ..) => ToolDecision::Allow,
            (ExecClass::FsWrite, Some(preset), _) if preset.access == SandboxMode::ReadOnly => {
                ToolDecision::Deny
            }
            (_, Some(_), _) | (_, None, PermissionMode::FullAccess) => ToolDecision::Allow,
            (_, None, PermissionMode::Ask) => ToolDecision::AskHuman,
        })
    }
}
