//! User-installed, read-only data services. Each lease owns a separate stdio peer.

use std::io;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::time::{Instant, timeout_at};
use vf_harness_proto::ext::{PluginRunner, RpcId, RpcRequest};

use super::RegistrySnapshot;
use super::manifest::{Diagnostic, Manifest};
use super::proc::{MAX_FRAME, ProcessGroup, StagedEntry};
use super::reload::{PluginGate, PublishedPlugin};
use super::trust::TrustStore;
use crate::sandbox::{
    PROVIDER_RUNNER_FAILURE_CODE, SandboxBackend, SandboxPolicy, prepare_command,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Installation {
    sha256: String,
    grant: Vec<Grant>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Grant {
    workspace: PathBuf,
    plugin_id: String,
    content_hash: String,
}

pub(crate) struct Service {
    name: String,
    trust: Arc<TrustStore>,
    policy: SandboxPolicy,
    timeout: Duration,
    backend: Arc<dyn SandboxBackend>,
    digest: [u8; 32],
    staged: StagedEntry,
}

impl Service {
    pub(crate) fn resolve(
        manifest: &Manifest,
        trust: &Arc<TrustStore>,
        policy: &SandboxPolicy,
        timeout: Duration,
        backend: Arc<dyn SandboxBackend>,
        gate: &PluginGate,
    ) -> Result<Option<Self>, Diagnostic> {
        let PluginRunner::ServiceRef { uses } = &manifest.runner else {
            return Ok(None);
        };
        let (digest, _, bytes) = installed(trust, uses, gate).map_err(|_| {
            Diagnostic::new(
                "/capabilities/uses_services",
                "service installation or grant is missing or invalid",
            )
        })?;
        let mut ceiling = SandboxPolicy::read_only();
        for path in [
            trust
                .service_root()
                .map_err(|err| Diagnostic::new("", err))?,
            &gate.workspace,
        ] {
            let path = path
                .to_str()
                .ok_or_else(|| Diagnostic::new("", "service paths must be UTF-8"))?;
            ceiling.denied_read_paths.push(path.to_owned());
        }
        Ok(Some(Self {
            name: uses.clone(),
            trust: trust.clone(),
            policy: policy.tighten(&ceiling),
            timeout,
            backend,
            digest,
            staged: StagedEntry::new(&bytes, "daemon", 0o500)
                .map_err(|err| Diagnostic::new("/capabilities/uses_services", err))?,
        }))
    }
}

fn installed(
    trust: &TrustStore,
    name: &str,
    gate: &PluginGate,
) -> io::Result<([u8; 32], [u8; 32], Vec<u8>)> {
    let files = trust.service_files(name, &gate.workspace)?;
    let config: Installation =
        toml::from_str(std::str::from_utf8(&files.manifest).map_err(io::Error::other)?)
            .map_err(io::Error::other)?;
    let digest = Sha256::digest(&files.daemon);
    if config.sha256 != format!("{digest:x}")
        || !config.grant.iter().any(|grant| {
            grant.workspace == gate.workspace
                && grant.plugin_id == gate.plugin_id
                && grant.content_hash == gate.hash
        })
    {
        return Err(io::Error::other("no matching service grant"));
    }
    // Replacing a revoked grant with the same contents must not revive a ticket.
    let mut generation = Sha256::new();
    generation.update(files.manifest);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        generation.update(files.metadata.dev().to_be_bytes());
        generation.update(files.metadata.ino().to_be_bytes());
        generation.update(files.metadata.ctime().to_be_bytes());
        generation.update(files.metadata.ctime_nsec().to_be_bytes());
    }
    Ok((digest.into(), generation.finalize().into(), files.daemon))
}

pub(crate) struct ServiceGrant {
    plugin: Arc<PublishedPlugin>,
    installation: [u8; 32],
    project: Option<String>,
}

impl RegistrySnapshot {
    /// The caller pins the current session policy again before and after each exchange.
    pub(crate) fn service_grant(&self, id: &str) -> Option<ServiceGrant> {
        let plugin = self.plugins.iter().find(|p| p.manifest.id == id)?;
        let service = plugin.service.as_ref()?;
        let gate = &plugin.gate;
        let (digest, installation, _) = installed(&service.trust, &service.name, gate).ok()?;
        let project = service
            .trust
            .grant_generation(&gate.workspace, id, &gate.hash)
            .ok()?;
        if digest != service.digest || !gate.active() {
            return None;
        }
        Some(ServiceGrant {
            plugin: plugin.clone(),
            installation,
            project,
        })
    }
}

impl ServiceGrant {
    pub(crate) fn matches(&self, current: &Self) -> bool {
        Arc::ptr_eq(&self.plugin, &current.plugin)
            && self.installation == current.installation
            && self.project == current.project
    }

    /// Preparing a sandbox can block. The caller must still authorize the actual launch.
    pub(crate) fn prepare(&self) -> io::Result<Prepared> {
        let service = self.plugin.service.as_ref().expect("service grant");
        let staged = &service.staged;
        let mut command = prepare_command(
            service.backend.as_ref(),
            &staged.path,
            &[],
            staged.path.parent().expect("staged directory"),
            &[],
            &service.policy,
        )
        .and_then(|prepared| prepared.into_command())
        .map_err(io::Error::other)?;
        command
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        Ok(Prepared {
            command,
            provider: service.backend.kind().is_provider(),
            timeout: service.timeout,
            gate: self.plugin.gate.clone(),
        })
    }
}

pub(crate) struct Prepared {
    command: Command,
    provider: bool,
    timeout: Duration,
    gate: Arc<PluginGate>,
}

impl Prepared {
    pub(crate) fn spawn(mut self) -> io::Result<Daemon> {
        let mut child = self.command.spawn()?;
        let group = ProcessGroup(child.id());
        Ok(Daemon {
            group,
            input: child.stdin.take().expect("piped stdin"),
            output: BufReader::new(child.stdout.take().expect("piped stdout")),
            child,
            provider: self.provider,
            timeout: self.timeout,
            seq: 0,
            gate: self.gate,
        })
    }
}

pub(crate) struct Daemon {
    group: ProcessGroup,
    child: Child,
    provider: bool,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    timeout: Duration,
    seq: u64,
    gate: Arc<PluginGate>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reply {
    jsonrpc: String,
    id: RpcId,
    result: Value,
}

impl Daemon {
    pub(crate) async fn stop(mut self) -> io::Result<()> {
        drop(self.group);
        self.child.wait().await.map(|_| ())
    }

    /// Any failed exchange ends this stream. Never replay a request on another peer.
    pub(crate) async fn get(&mut self, path: &str) -> io::Result<Value> {
        let deadline = Instant::now() + self.timeout;
        let result = timeout_at(deadline, self.exchange(path))
            .await
            .map_err(io::Error::other)
            .and_then(|value| value);
        // Pipe closure can precede the runner's exit status. Share the original deadline
        // and never wait for a live peer that returned a malformed frame.
        if self.provider
            && let Err(err) = &result
            && matches!(
                err.kind(),
                io::ErrorKind::BrokenPipe | io::ErrorKind::UnexpectedEof
            )
            && let Ok(Ok(status)) = timeout_at(deadline, self.child.wait()).await
        {
            self.group.0 = None;
            if matches!(status.code(), Some(PROVIDER_RUNNER_FAILURE_CODE) | None) {
                return result;
            }
        }
        self.gate.record(result.is_ok());
        result
    }

    async fn exchange(&mut self, path: &str) -> io::Result<Value> {
        self.seq += 1;
        let id = RpcId::Num(self.seq.into());
        let mut frame = serde_json::to_vec(&RpcRequest::new(
            id.clone(),
            "data.get",
            json!({"path":path}),
        ))?;
        frame.push(b'\n');
        if frame.len() > MAX_FRAME {
            return Err(io::Error::other("service request exceeds the frame limit"));
        }
        self.input.write_all(&frame).await?;
        frame.clear();
        (&mut self.output)
            .take((MAX_FRAME + 1) as u64)
            .read_until(b'\n', &mut frame)
            .await?;
        if frame.len() > MAX_FRAME || !self.output.buffer().is_empty() {
            return Err(io::Error::other("expected one bounded service response"));
        }
        if frame.pop() != Some(b'\n') {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let reply: Reply = serde_json::from_slice(&frame)?;
        if reply.jsonrpc != "2.0" || reply.id != id {
            return Err(io::Error::other("unexpected service response"));
        }
        Ok(reply.result)
    }
}
