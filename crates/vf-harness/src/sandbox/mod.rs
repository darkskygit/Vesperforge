//! Core OS sandbox seam. The kernel owns the policy and a backend confines one command under it.

pub use vf_harness_proto::ext::{SandboxMode, SandboxPolicy};

/// A command rewritten to run inside the sandbox.
pub struct ConfinedArgv {
    pub argv: Vec<String>,
    pub env_clear: bool,
}

/// Confines child processes. A backend failure is an error, never a silent unconfined run.
pub trait SandboxBackend: Send + Sync {
    fn confine(&self, argv: &[String], policy: &SandboxPolicy) -> Result<ConfinedArgv, String>;
}
