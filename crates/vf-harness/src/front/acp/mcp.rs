//! Streamable HTTP client for MCP servers supplied by an ACP session.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use reqwest::header::{ACCEPT, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use reqwest::{Client, Response, Url};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::watch;
use vf_harness_proto::ext::RpcError;
use vf_harness_proto::tree::ExecClass;

use super::protocol::invalid;
use super::transport::{INVALID_PARAMS, MAX_FRAME_BYTES, SERVER_ERROR, rpc_error};
use crate::ext::{BoxFuture, Contribution, Item, Origin, Tool, ToolCtx, ToolOutput, ToolSpec};
use crate::kernel::Secret;

const PROTOCOL_VERSION: &str = "2025-11-25";
const PROTOCOL_HEADER: &str = "mcp-protocol-version";
const SESSION_HEADER: &str = "mcp-session-id";
const MAX_TOOL_PAGES: usize = 128;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const DISCOVERY_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Deserialize)]
struct Header {
    name: String,
    value: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Headers {
    List(Vec<Header>),
    Map(BTreeMap<String, String>),
}

#[derive(Deserialize)]
struct HttpServer {
    name: String,
    url: String,
    headers: Option<Headers>,
}

struct Server {
    name: String,
    url: Url,
    headers: Vec<(HeaderName, Secret)>,
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

impl Server {
    fn parse(raw: Value) -> Result<Self, RpcError> {
        let transport = match raw.get("type") {
            Some(Value::String(transport)) => transport,
            None if raw.get("command").is_some() => "stdio",
            _ => return Err(invalid("MCP server type must be a string")),
        };
        if transport != "http" {
            return Err(rpc_error(
                INVALID_PARAMS,
                format!("unsupported MCP transport type {transport}"),
                Some(json!({ "transport": transport, "reason": "unsupported" })),
            ));
        }
        // A deserializer error can quote an invalid header value.
        let HttpServer { name, url, headers } = serde_json::from_value(raw)
            .map_err(|_| invalid("invalid HTTP MCP server configuration"))?;
        if !valid_name(&name) {
            return Err(invalid("invalid MCP server name"));
        }
        let url = Url::parse(&url)
            .ok()
            .filter(|url| {
                matches!(url.scheme(), "http" | "https")
                    && url.host().is_some()
                    && url.username().is_empty()
                    && url.password().is_none()
                    && url.fragment().is_none()
            })
            .ok_or_else(|| invalid("invalid HTTP MCP server URL"))?;
        let headers: Vec<_> = match headers {
            Some(Headers::List(headers)) => headers
                .into_iter()
                .map(|Header { name, value }| (name, value))
                .collect(),
            Some(Headers::Map(headers)) => headers.into_iter().collect(),
            None => Vec::new(),
        };
        let headers = headers
            .into_iter()
            .map(|(name, value)| {
                let name = HeaderName::from_bytes(name.as_bytes())
                    .map_err(|_| invalid("invalid MCP header name"))?;
                let secret = Secret::new(value);
                HeaderValue::from_str(secret.expose())
                    .map_err(|_| invalid("invalid MCP header value"))?;
                if matches!(
                    name.as_str(),
                    "accept"
                        | "content-type"
                        | "content-length"
                        | "transfer-encoding"
                        | "host"
                        | PROTOCOL_HEADER
                        | SESSION_HEADER
                ) {
                    return Err(invalid("MCP headers may not replace transport headers"));
                }
                Ok((name, secret))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { name, url, headers })
    }
}

pub(super) async fn discover(
    raw: Vec<Value>,
    owner: watch::Receiver<()>,
    mut input_closed: watch::Receiver<()>,
) -> Result<Vec<Contribution>, RpcError> {
    if raw.is_empty() {
        return Ok(Vec::new());
    }
    let mut names = HashSet::new();
    let servers = raw
        .into_iter()
        .map(|raw| {
            let server = Server::parse(raw)?;
            if !names.insert(server.name.clone()) {
                return Err(invalid("duplicate MCP server name"));
            }
            Ok(server)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let http = Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(REQUEST_TIMEOUT)
        .build()
        .map_err(|_| rpc_error(SERVER_ERROR, "could not create the MCP HTTP client", None))?;
    let setup = async move {
        let mut tools = Vec::new();
        let mut tool_names = HashSet::new();
        for server in servers {
            let name = server.name.clone();
            let mut client = McpClient {
                server,
                http: http.clone(),
                owner: owner.clone(),
                next_id: AtomicU64::new(1),
                protocol: None,
                session_id: None,
            };
            client
                .initialize()
                .await
                .map_err(|message| mcp_error(&name, "initialize", message))?;
            let listed = client
                .list_tools()
                .await
                .map_err(|message| mcp_error(&name, "tools/list", message))?;
            let client = Arc::new(client);
            for tool in listed {
                let public_name = format!("mcp__{name}__{}", tool.name);
                if !valid_name(&tool.name) || !tool_names.insert(public_name.clone()) {
                    return Err(invalid("invalid or duplicate MCP tool name"));
                }
                tools.push(Contribution {
                    origin: Origin::Session,
                    plugin_id: format!("mcp.{name}"),
                    order: 0,
                    item: Item::Tool(Arc::new(RemoteTool {
                        spec: ToolSpec {
                            name: public_name,
                            description: tool.description.unwrap_or_default(),
                            parameters: tool.input_schema,
                            class: ExecClass::Mcp,
                        },
                        name: tool.name,
                        client: client.clone(),
                    })),
                });
            }
        }
        Ok(tools)
    };
    tokio::select! {
        biased;
        _ = input_closed.changed() => Err(rpc_error(SERVER_ERROR, "the client disconnected", None)),
        result = tokio::time::timeout(DISCOVERY_TIMEOUT, setup) => {
            result.unwrap_or_else(|_| Err(rpc_error(SERVER_ERROR, "MCP discovery timed out", None)))
        }
    }
}

fn mcp_error(server: &str, method: &str, message: &'static str) -> RpcError {
    rpc_error(
        SERVER_ERROR,
        format!("MCP server {server} failed {method}: {message}"),
        None,
    )
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RemoteSpec {
    name: String,
    description: Option<String>,
    input_schema: Value,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ToolList {
    tools: Vec<RemoteSpec>,
    next_cursor: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CallResult {
    content: Vec<Value>,
    #[serde(default)]
    is_error: bool,
}

type McpResult<T> = Result<T, &'static str>;

struct McpClient {
    server: Server,
    http: Client,
    owner: watch::Receiver<()>,
    next_id: AtomicU64,
    protocol: Option<HeaderValue>,
    session_id: Option<HeaderValue>,
}

impl McpClient {
    async fn initialize(&mut self) -> McpResult<()> {
        let (result, headers) = self
            .request(
                "initialize",
                json!({
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {
                        "name": "vesperforge-harness",
                        "version": env!("CARGO_PKG_VERSION"),
                    },
                }),
            )
            .await?;
        let protocol = headers
            .get(PROTOCOL_HEADER)
            .and_then(|value| value.to_str().ok())
            .or_else(|| result.get("protocolVersion").and_then(Value::as_str))
            .ok_or("missing protocol version")?;
        if !matches!(protocol, PROTOCOL_VERSION | "2025-06-18" | "2025-03-26") {
            return Err("unsupported protocol version");
        }
        self.protocol =
            Some(HeaderValue::from_str(protocol).map_err(|_| "invalid protocol version")?);
        self.session_id = headers.get(SESSION_HEADER).cloned().map(|mut value| {
            value.set_sensitive(true);
            value
        });
        let _ = self
            .post(
                json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
                Duration::from_secs(5),
            )
            .await;
        Ok(())
    }

    async fn list_tools(&self) -> McpResult<Vec<RemoteSpec>> {
        let mut tools = Vec::new();
        let mut cursors = HashSet::new();
        let mut params = json!({});
        for _ in 0..MAX_TOOL_PAGES {
            let (result, _) = self.request("tools/list", params).await?;
            let page: ToolList = serde_json::from_value(result).map_err(|_| "invalid tool list")?;
            tools.extend(page.tools);
            let Some(cursor) = page.next_cursor else {
                return Ok(tools);
            };
            if !cursors.insert(cursor.clone()) {
                return Err("repeated tool list cursor");
            }
            params = json!({ "cursor": cursor });
        }
        Err("too many tool list pages")
    }

    async fn call(&self, name: &str, args: Value) -> McpResult<ToolOutput> {
        let (result, _) = self
            .request("tools/call", json!({ "name": name, "arguments": args }))
            .await?;
        let result: CallResult =
            serde_json::from_value(result).map_err(|_| "invalid tool result")?;
        let content = result
            .content
            .iter()
            .map(|block| {
                if block["type"] == "text"
                    && let Some(text) = block["text"].as_str()
                {
                    return text.to_owned();
                }
                block.to_string()
            })
            .collect::<Vec<_>>()
            .join("\n");
        let content = self.redact(content);
        Ok(if result.is_error {
            ToolOutput::error(content)
        } else {
            ToolOutput::ok(content)
        })
    }

    fn redact(&self, mut text: String) -> String {
        // An endpoint can accidentally echo a credential in its tool output.
        for (name, secret) in &self.server.headers {
            let value = secret.expose();
            if name.as_str() != "authorization" || value.is_empty() {
                continue;
            }
            text = text.replace(value, "[redacted]");
            if let Some((_, credential)) = value.split_once(' ')
                && !credential.is_empty()
            {
                text = text.replace(credential, "[redacted]");
            }
        }
        if let Some(session) = self.session_id.as_ref().and_then(|id| id.to_str().ok())
            && !session.is_empty()
            && text.contains(session)
        {
            text = text.replace(session, "[redacted]");
        }
        text
    }

    async fn post(&self, body: Value, timeout: Duration) -> McpResult<Response> {
        let mut headers = HeaderMap::new();
        for (name, secret) in &self.server.headers {
            let mut value =
                HeaderValue::from_str(secret.expose()).map_err(|_| "invalid header value")?;
            value.set_sensitive(true);
            headers.append(name.clone(), value);
        }
        headers.insert(
            ACCEPT,
            HeaderValue::from_static("application/json, text/event-stream"),
        );
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        if let Some(protocol) = &self.protocol {
            headers.insert(PROTOCOL_HEADER, protocol.clone());
        }
        if let Some(session_id) = &self.session_id {
            headers.insert(SESSION_HEADER, session_id.clone());
        }
        let response = self
            .http
            .post(self.server.url.clone())
            .headers(headers)
            .timeout(timeout)
            .body(body.to_string())
            .send()
            .await
            .map_err(|_| "HTTP request failed")?;
        if !response.status().is_success() {
            return Err("HTTP server returned an error status");
        }
        Ok(response)
    }

    async fn request(&self, method: &str, params: Value) -> McpResult<(Value, HeaderMap)> {
        let mut owner = self.owner.clone();
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        tokio::select! {
            biased;
            _ = owner.changed() => Err("MCP session closed"),
            result = async {
                let response = self
                    .post(json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }), REQUEST_TIMEOUT)
                    .await?;
                let headers = response.headers().clone();
                let result = read_result(response, id).await?;
                Ok((result, headers))
            } => result,
        }
    }
}

struct RemoteTool {
    spec: ToolSpec,
    name: String,
    client: Arc<McpClient>,
}

impl Tool for RemoteTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, args: Value, _ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            self.client
                .call(&self.name, args)
                .await
                .unwrap_or_else(ToolOutput::error)
        })
    }
}

fn rpc_result(mut message: Value, id: u64) -> Option<McpResult<Value>> {
    if message["id"].as_u64() != Some(id) || message.get("method").is_some() {
        return None;
    }
    Some(if message["jsonrpc"] != "2.0" {
        Err("invalid JSON-RPC version")
    } else if message.get("error").is_some() {
        Err("MCP server returned a JSON-RPC error")
    } else {
        message
            .as_object_mut()
            .and_then(|message| message.remove("result"))
            .ok_or("missing JSON-RPC result")
    })
}

async fn read_result(mut response: Response, id: u64) -> McpResult<Value> {
    let media_type = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .map(str::trim)
        .ok_or("missing MCP response content type")?;
    let stream = media_type.eq_ignore_ascii_case("text/event-stream");
    if !stream && !media_type.eq_ignore_ascii_case("application/json") {
        return Err("unsupported MCP response content type");
    }
    let mut pending = Vec::new();
    let mut event: Vec<u8> = Vec::new();
    let mut received = 0;
    while let Some(chunk) = response.chunk().await.map_err(|_| "HTTP response failed")? {
        received += chunk.len();
        if received > MAX_FRAME_BYTES {
            return Err("MCP response exceeds the size limit");
        }
        pending.extend_from_slice(&chunk);
        if !stream {
            continue;
        }
        let mut consumed = 0;
        for line in pending.split_inclusive(|b| *b == b'\n') {
            let Some(line) = line.strip_suffix(b"\n") else {
                break;
            };
            consumed += line.len() + 1;
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            if line.is_empty() {
                if event.iter().any(|b| !b.is_ascii_whitespace()) {
                    let message =
                        serde_json::from_slice(&event).map_err(|_| "invalid MCP event data")?;
                    if let Some(result) = rpc_result(message, id) {
                        return result;
                    }
                }
                event.clear();
            } else if let Some(data) = line.strip_prefix(b"data:") {
                event.extend_from_slice(data.strip_prefix(b" ").unwrap_or(data));
                event.push(b'\n');
            }
        }
        pending.drain(..consumed);
    }
    if stream {
        return Err("MCP stream closed before the response");
    }
    let message = serde_json::from_slice(&pending).map_err(|_| "invalid MCP response")?;
    rpc_result(message, id).ok_or("unexpected JSON-RPC response id")?
}
