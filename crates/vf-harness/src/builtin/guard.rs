use vf_harness_proto::tree::ExecClass;

use crate::ext::{GuardInput, ToolDecision, ToolGuard};

/// Launch time permission mode. Only a launch flag can relax it. A request payload never can.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PermissionMode {
    /// Reads run, every side effect asks a human.
    Ask,
    /// Side effects run without asking. Other guards can still deny or ask.
    FullAccess,
}

/// Core vote on every call. It never relaxes another guard because votes merge strictest first.
pub struct CoreGuard {
    pub mode: PermissionMode,
}

impl ToolGuard for CoreGuard {
    fn decide(&self, input: &GuardInput<'_>) -> Result<ToolDecision, String> {
        Ok(match (input.class, self.mode) {
            (ExecClass::Read, _) | (_, PermissionMode::FullAccess) => ToolDecision::Allow,
            _ => ToolDecision::AskHuman,
        })
    }
}
