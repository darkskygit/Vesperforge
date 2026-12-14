use std::path::{Component, Path, PathBuf};

use super::{
    ProviderBinding, SandboxBackend, SandboxError, SandboxKind, SandboxPolicy, SandboxedCommand,
    canonical_path, checked_path, with_default_denials,
};

/// A runner uses this exit code for startup, confinement, or transport failures.
pub const PROVIDER_RUNNER_FAILURE_CODE: i32 = 125;

/// The command and core policy in the host workspace's path namespace.
pub struct ProviderRequest<'a> {
    pub program: &'a Path,
    pub args: &'a [String],
    pub cwd: &'a Path,
    pub policy: &'a SandboxPolicy,
}

/// Launches a trusted driver and binds the given policy to that invocation.
pub struct ProviderLaunch {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub policy: SandboxPolicy,
}

/// A container, SSH or VM driver installed by the trusted host.
///
/// `prepare` must validate that the mapped execution can enforce all policy restrictions
/// before returning a launch. It must leave startup to Core. The runner forwards the
/// command streams and exit status, reserving code 125 for runner failures. It must stop
/// guest work when Core closes or kills the local invocation. Before it exits, the runner
/// must ensure that all helper processes it spawns have exited and reap them.
/// If the driver cannot meet all of these requirements, `prepare` must reject the request.
pub trait SandboxProvider: Send + Sync {
    fn prepare(&self, request: ProviderRequest<'_>) -> Result<ProviderLaunch, SandboxError>;
}

pub struct ProviderBackend {
    kind: SandboxKind,
    provider: Box<dyn SandboxProvider>,
}

impl ProviderBackend {
    pub fn new(
        kind: SandboxKind,
        provider: impl SandboxProvider + 'static,
    ) -> Result<Self, SandboxError> {
        if !kind.is_provider() {
            return Err(SandboxError::PolicyInvalid(
                "external runners require a container, SSH or VM backend".into(),
            ));
        }
        Ok(Self {
            kind,
            provider: Box::new(provider),
        })
    }
}

impl SandboxBackend for ProviderBackend {
    fn kind(&self) -> SandboxKind {
        self.kind
    }

    /// A configured runner confines each command it launches.
    fn is_available(&self) -> bool {
        true
    }

    fn prepare(
        &self,
        program: &Path,
        args: &[String],
        cwd: &Path,
        env_clear_keys: &[&str],
        policy: &SandboxPolicy,
    ) -> Result<SandboxedCommand, SandboxError> {
        checked_path(program)?;
        let cwd = std::path::absolute(cwd)
            .map_err(|err| SandboxError::PolicyInvalid(format!("workspace: {err}")))?;
        let cwd = canonical_path(&cwd)?;
        let policy = with_default_denials(policy)?;
        for raw in policy
            .workspace_root
            .iter()
            .chain(&policy.additional_writable_roots)
            .chain(&policy.denied_read_paths)
        {
            let path = Path::new(raw);
            checked_path(path)?;
            if path.components().any(|part| part == Component::ParentDir) {
                return Err(SandboxError::PolicyInvalid(
                    "sandbox paths must not contain parent traversal".into(),
                ));
            }
        }
        let launch = self.provider.prepare(ProviderRequest {
            program,
            args,
            cwd: &cwd,
            policy: &policy,
        })?;
        if launch.policy != policy {
            return Err(SandboxError::PolicyInvalid(
                "sandbox runner did not bind the requested policy".into(),
            ));
        }
        checked_path(&launch.program)?;
        let runner = launch
            .program
            .canonicalize()
            .map_err(|err| SandboxError::Unavailable(format!("resolve sandbox runner: {err}")))?;
        checked_path(&runner)?;
        if !runner.is_file() {
            return Err(SandboxError::Unavailable(
                "sandbox runner must be a file".into(),
            ));
        }
        if runner == program || program.canonicalize().is_ok_and(|target| runner == target) {
            return Err(SandboxError::PolicyInvalid(
                "sandbox runner must be separate from the requested command".into(),
            ));
        }
        if launch.args.iter().any(|arg| arg.contains('\0')) {
            return Err(SandboxError::PolicyInvalid(
                "sandbox runner arguments contain NUL".into(),
            ));
        }
        let mut command = SandboxedCommand::new(&runner, &launch.args, &cwd, env_clear_keys);
        command.provider = Some(ProviderBinding {
            kind: self.kind,
            policy,
        });
        Ok(command)
    }
}
