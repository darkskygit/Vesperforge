use std::path::{Path, PathBuf};

use futures_util::future::join_all;

use super::*;
use crate::ext::{Registry, WorkspaceItems};
use crate::kernel::home::{expand_tilde, resolve_vesperforge_home};

pub(super) const STDIO_DISCOVERY: Duration = Duration::from_secs(15);

type Servers = BTreeMap<String, Value>;

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Scope {
    #[serde(default)]
    mcp_servers: Servers,
}

/// The user configuration for a harness process.
#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpConfig {
    #[serde(default)]
    mcp_servers: Servers,
    #[serde(default)]
    workspaces: BTreeMap<PathBuf, Scope>,
    #[serde(skip)]
    path: Option<PathBuf>,
}

impl McpConfig {
    /// Loads the explicit file or the private configuration under the harness home.
    pub fn load(explicit: Option<&Path>) -> Result<Self, String> {
        let path = explicit
            .map(expand_tilde)
            .transpose()?
            .or_else(|| resolve_vesperforge_home().map(|home| home.join("mcp.json")));
        let Some(path) = path else {
            return Ok(Self::default());
        };
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(err) if explicit.is_none() && err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self { path: Some(path), ..Self::default() });
            }
            Err(err) => {
                return Err(format!("cannot read MCP configuration {}: {err}", path.display()));
            }
        };
        let mut config: Self = serde_json::from_slice(&bytes).map_err(|err| {
            format!(
                "invalid MCP configuration at line {} column {}",
                err.line(),
                err.column()
            )
        })?;
        for (path, scope) in std::mem::take(&mut config.workspaces) {
            let root = expand_tilde(&path)
                .and_then(|root| root.canonicalize().map_err(|err| err.to_string()))
                .and_then(|root| root.is_dir().then_some(root).ok_or_else(|| "not a directory".into()));
            match root {
                Ok(root) => {
                    let workspace = config.workspaces.entry(root).or_default();
                    workspace.mcp_servers.extend(scope.mcp_servers);
                }
                Err(err) => eprintln!("vesperforge-harness: mcp workspace {} unavailable: {err}", path.display()),
            }
        }
        config.path = Some(path);
        Ok(config)
    }

    /// Discovers trusted servers and creates the scoped registry for this process.
    pub async fn install(self, mut global: Vec<Contribution>) -> (Registry, McpHandle) {
        let (owner, lifetime) = watch::channel(());
        let mut servers = Vec::new();
        let mut status = Vec::new();
        let mut workspaces = WorkspaceItems::new();
        let scopes = std::iter::once((None, self.mcp_servers)).chain(
            self.workspaces
                .into_iter()
                .map(|(path, scope)| (Some(path), scope.mcp_servers)),
        );
        for (root, scope) in scopes {
            if let Some(root) = &root {
                workspaces
                    .entry(root.clone())
                    .or_default()
                    .0
                    .extend(scope.keys().map(|name| format!("mcp.{name}")));
            }
            for (name, raw) in scope {
                let kind = transport(&raw).filter(|kind| matches!(*kind, "stdio" | "http"));
                let disabled = raw["disabled"] == true;
                let entry = root.is_none().then(|| json!({
                    "name": if valid_name(&name) { name.as_str() } else { "<invalid>" },
                    "transport": kind, "tool_count": 0,
                    "health": if disabled { "disabled" } else { "unavailable" },
                }));
                if disabled {
                    status.extend(entry);
                } else {
                    servers.push(load_server(root.clone(), name, raw, lifetime.clone(), entry));
                }
            }
        }
        let mut stdio = Vec::new();
        for (root, tools, client, entry) in join_all(servers).await {
            status.extend(entry);
            match root {
                Some(root) => workspaces.entry(root).or_default().1.extend(tools),
                None => global.extend(tools),
            }
            stdio.extend(client);
        }
        (
            Registry::with_workspace_items(global, workspaces),
            McpHandle { owner, stdio, status, path: self.path },
        )
    }
}

async fn load_server(
    root: Option<PathBuf>,
    name: String,
    raw: Value,
    owner: watch::Receiver<()>,
    mut entry: Option<Value>,
) -> (Option<PathBuf>, Vec<Contribution>, Option<Arc<stdio::StdioClient>>, Option<Value>) {
    let mut stdio = None;
    let discover = async {
        if !valid_name(&name) {
            return Err("invalid MCP server name".into());
        }
        let tools = match transport(&raw) {
            Some("http") => {
                tokio::time::timeout(
                    HANDSHAKE_TIMEOUT,
                    discover_http(&name, HttpConfig::parse(raw)?, Origin::UserGlobal, owner),
                )
                .await
            }
            Some("stdio") => {
                let config = serde_json::from_value(raw).map_err(|_| "invalid stdio MCP server configuration")?;
                let client = Arc::new(stdio::StdioClient::new(config, owner));
                stdio = Some(client.clone());
                tokio::time::timeout(
                    STDIO_DISCOVERY,
                    super::discover(&name, Origin::UserGlobal, RemoteClient::Stdio(client)),
                )
                .await
            }
            _ => return Err("invalid MCP transport type".into()),
        };
        tools
            .map_err(|_| Cow::Borrowed("MCP discovery timed out"))?
            .map_err(|err| match err {
                DiscoveryError::Invalid(reason) | DiscoveryError::Failed(reason) => reason,
                DiscoveryError::Unsupported(_) => "invalid MCP transport type".into(),
            })
    };
    let tools = match discover.await {
        Ok(tools) => {
            if let Some(entry) = &mut entry {
                entry["health"] = json!("connected");
                entry["tool_count"] = json!(tools.len());
            }
            tools
        },
        Err(reason) => {
            let name = if valid_name(&name) { name.as_str() } else { "<invalid>" };
            eprintln!("vesperforge-harness: mcp server {name} unavailable: {reason}");
            if let Some(client) = stdio.take() {
                client.shutdown().await;
            }
            Vec::new()
        }
    };
    (root, tools, stdio, entry)
}

/// Owns the lifetime of the user-configured MCP servers.
pub struct McpHandle {
    owner: watch::Sender<()>,
    stdio: Vec<Arc<stdio::StdioClient>>,
    status: Vec<Value>,
    path: Option<PathBuf>,
}

impl McpHandle {
    pub(crate) fn status(&self) -> (&[Value], Option<&Path>) {
        (&self.status, self.path.as_deref())
    }

    /// Closes the host's clients and waits for its stdio processes to be reaped.
    pub async fn shutdown(self) {
        drop(self.owner);
        join_all(self.stdio.iter().map(|client| client.shutdown())).await;
    }
}
