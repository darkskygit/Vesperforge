//! MCP discovery and tool calls over Streamable HTTP or a managed stdio process.

mod config;
mod stdio;

pub use config::{McpConfig, McpHandle};

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use reqwest::header::{ACCEPT, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use reqwest::{Client, Request, Response, Url};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::watch;
use vf_harness_proto::tree::ExecClass;

use crate::ext::{BoxFuture, Contribution, Item, Origin, Tool, ToolCtx, ToolOutput, ToolSpec};
use crate::kernel::Secret;

const PROTOCOL_VERSION: &str = "2025-11-25";
const PROTOCOL_HEADER: &str = "mcp-protocol-version";
const SESSION_HEADER: &str = "mcp-session-id";
const MAX_TOOL_PAGES: usize = 128;
use crate::jsonrpc_stdio::MAX_STDIO_RPC_FRAME_BYTES as MAX_FRAME_BYTES;

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);
const TOOL_CALL_TIMEOUT: Duration = Duration::from_secs(900);
const MAX_ERROR_CHARS: usize = 256;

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
    url: String,
    headers: Option<Headers>,
}

struct HttpConfig {
    url: Url,
    headers: Vec<(HeaderName, Secret)>,
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

impl HttpConfig {
    fn parse(raw: Value) -> McpResult<Self> {
        // A deserializer error can quote an invalid header value.
        let HttpServer { url, headers } =
            serde_json::from_value(raw).map_err(|_| "invalid HTTP MCP server configuration")?;
        let url = Url::parse(&url)
            .ok()
            .filter(|url| {
                matches!(url.scheme(), "http" | "https")
                    && url.host().is_some()
                    && url.username().is_empty()
                    && url.password().is_none()
                    && url.fragment().is_none()
            })
            .ok_or("invalid HTTP MCP server URL")?;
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
                let name = HeaderName::from_bytes(name.as_bytes()).map_err(|_| "invalid MCP header name")?;
                let secret = Secret::new(value);
                HeaderValue::from_str(secret.expose()).map_err(|_| "invalid MCP header value")?;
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
                    return Err("MCP headers may not replace transport headers");
                }
                Ok((name, secret))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { url, headers })
    }
}

fn transport(raw: &Value) -> Option<&str> {
    match raw.get("type") {
        Some(Value::String(transport)) => Some(transport),
        None if raw.get("command").is_some() => Some("stdio"),
        _ => None,
    }
}

pub(crate) enum DiscoveryError {
    Invalid(Cow<'static, str>),
    Unsupported(String),
    Failed(Cow<'static, str>),
}

pub(crate) async fn discover_session(
    raw: Vec<Value>,
    owner: watch::Receiver<()>,
) -> Result<Vec<Contribution>, DiscoveryError> {
    use DiscoveryError::{Failed, Invalid, Unsupported};
    let mut names = HashSet::new();
    let servers = raw
        .into_iter()
        .map(|raw| {
            let kind = transport(&raw).ok_or(Invalid("MCP server type must be a string".into()))?;
            if kind != "http" {
                return Err(Unsupported(kind.to_owned()));
            }
            let name = raw["name"]
                .as_str()
                .filter(|name| valid_name(name))
                .ok_or(Invalid("invalid MCP server name".into()))?
                .to_owned();
            if !names.insert(name.clone()) {
                return Err(Invalid("duplicate MCP server name".into()));
            }
            Ok((name, HttpConfig::parse(raw).map_err(Invalid)?))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut tools = Vec::new();
    names.clear();
    for (name, server) in servers {
        let listed = discover_http(&name, server, Origin::Session, owner.clone())
            .await
            .map_err(|err| match err {
                Failed(reason) => Failed(format!("MCP server {name} {reason}").into()),
                other => other,
            })?;
        for tool in listed {
            if let Item::Tool(t) = &tool.item
                && !names.insert(t.spec().name.clone())
            {
                return Err(Invalid("invalid or duplicate MCP tool name".into()));
            }
            tools.push(tool);
        }
    }
    Ok(tools)
}

async fn discover_http(
    name: &str,
    config: HttpConfig,
    origin: Origin,
    owner: watch::Receiver<()>,
) -> Result<Vec<Contribution>, DiscoveryError> {
    let http = Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(HANDSHAKE_TIMEOUT)
        .build()
        .map_err(|_| DiscoveryError::Failed("could not create the MCP HTTP client".into()))?;
    let mut client = HttpClient {
        server: config,
        http,
        owner,
        next_id: AtomicU64::new(1),
        protocol: None,
        session_id: None,
    };
    client
        .initialize()
        .await
        .map_err(|reason| DiscoveryError::Failed(format!("failed initialize: {reason}").into()))?;
    discover(name, origin, RemoteClient::Http(client)).await
}

async fn discover(name: &str, origin: Origin, client: RemoteClient) -> Result<Vec<Contribution>, DiscoveryError> {
    let mut listed = client
        .list_tools()
        .await
        .map_err(|reason| DiscoveryError::Failed(format!("failed tools/list: {reason}").into()))?;
    listed.sort_by(|a, b| a.name.cmp(&b.name));
    let client = Arc::new(client);
    let mut names = HashSet::new();
    listed
        .into_iter()
        .map(|tool| {
            if !valid_name(&tool.name) || !names.insert(tool.name.clone()) {
                return Err(DiscoveryError::Invalid("invalid or duplicate MCP tool name".into()));
            }
            Ok(Contribution {
                origin,
                plugin_id: format!("mcp.{name}"),
                order: 0,
                item: Item::Tool(Arc::new(RemoteTool {
                    spec: ToolSpec {
                        name: format!("mcp__{name}__{}", tool.name),
                        description: tool.description.unwrap_or_default(),
                        parameters: crate::ext::canonicalize_json_keys(tool.input_schema),
                        class: ExecClass::Mcp,
                    },
                    name: tool.name,
                    client: client.clone(),
                })),
            })
        })
        .collect()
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

type McpResult<T> = Result<T, Cow<'static, str>>;

struct HttpClient {
    server: HttpConfig,
    http: Client,
    owner: watch::Receiver<()>,
    next_id: AtomicU64,
    protocol: Option<HeaderValue>,
    session_id: Option<HeaderValue>,
}

impl HttpClient {
    async fn initialize(&mut self) -> McpResult<()> {
        let (result, headers) = self.request("initialize", initialize_params()).await?;
        let protocol = protocol_version(&result, &headers)?;
        self.protocol = Some(HeaderValue::from_str(protocol).map_err(|_| "invalid protocol version")?);
        self.session_id = headers.get(SESSION_HEADER).cloned().map(|mut value| {
            value.set_sensitive(true);
            value
        });
        let _ = self.post("notifications/initialized", json!({})).await;
        Ok(())
    }

    fn secrets<'a>(&'a self, response_headers: &'a HeaderMap) -> Vec<Cow<'a, str>> {
        let mut secrets = query_secrets(&self.server.url);
        for (name, secret) in &self.server.headers {
            let value = secret.expose().trim_ascii();
            secrets.push(Cow::Borrowed(value));
            if name.as_str() == "authorization"
                && let Some((_, credential)) = value.split_once(|c: char| c.is_ascii_whitespace())
            {
                secrets.push(Cow::Borrowed(credential.trim_ascii()));
            }
        }
        secrets.extend(
            self.session_id
                .iter()
                .chain(response_headers.get_all(SESSION_HEADER))
                .filter_map(|id| id.to_str().ok())
                .map(Cow::Borrowed),
        );
        escaped_secrets(secrets)
    }

    fn diagnostic(&self, error: &Value, headers: &HeaderMap) -> Cow<'static, str> {
        let Some(code) = error["code"].as_i64() else {
            return Cow::Borrowed("MCP server returned an invalid JSON-RPC error");
        };
        let label = format!("MCP JSON-RPC error {code}");
        let Some(message) = error["message"].as_str().map(str::trim).filter(|s| !s.is_empty()) else {
            return Cow::Owned(label);
        };
        // Only forward prose. A server can put a transport dump inside the message field.
        let lower = message.to_ascii_lowercase();
        let header_names = self.server.headers.iter().map(|(name, _)| name.as_str()).chain([
            "authorization",
            "proxy-authorization",
            "cookie",
            "set-cookie",
            "accept",
            "content-type",
            "content-length",
            "host",
            "origin",
            PROTOCOL_HEADER,
            SESSION_HEADER,
        ]);
        if message.chars().any(char::is_control)
            || message.contains(['{', '['])
            || message.contains("//")
            || (self.server.url.path() != "/" && message.contains(self.server.url.path()))
            || header_names.into_iter().any(|name| {
                lower.match_indices(name).any(|(offset, name)| {
                    !lower[..offset].chars().next_back().is_some_and(in_word)
                        && lower[offset + name.len()..].trim_ascii_start().starts_with([':', '='])
                })
            })
        {
            return Cow::Owned(label);
        }
        let secrets = self.secrets(headers);
        let message = redact(message, &secrets);
        let mut chars = message.chars();
        let mut bounded: String = chars.by_ref().take(MAX_ERROR_CHARS).collect();
        if chars.next().is_some() {
            bounded.push_str("...");
        }
        Cow::Owned(format!("{label}: {bounded}"))
    }

    fn http_request(&self, method: &'static str, mut body: Value) -> McpResult<Request> {
        let mut headers = HeaderMap::new();
        for (name, secret) in &self.server.headers {
            let mut value = HeaderValue::from_str(secret.expose()).map_err(|_| "invalid header value")?;
            value.set_sensitive(true);
            headers.append(name.clone(), value);
        }
        headers.insert(ACCEPT, HeaderValue::from_static("application/json, text/event-stream"));
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        if let Some(protocol) = &self.protocol {
            headers.insert(PROTOCOL_HEADER, protocol.clone());
        }
        if let Some(session_id) = &self.session_id {
            headers.insert(SESSION_HEADER, session_id.clone());
        }
        body["jsonrpc"] = json!("2.0");
        body["method"] = json!(method);
        self.http
            .post(self.server.url.clone())
            .headers(headers)
            .timeout(match method {
                "notifications/initialized" => Duration::from_secs(5),
                "tools/call" => TOOL_CALL_TIMEOUT,
                _ => HANDSHAKE_TIMEOUT,
            })
            .body(body.to_string())
            .build()
            .map_err(|_| "could not build the MCP request".into())
    }

    async fn post(&self, method: &'static str, body: Value) -> McpResult<Response> {
        let response = self
            .http
            .execute(self.http_request(method, body)?)
            .await
            .map_err(|err| http_error(err, "HTTP request failed"))?;
        if !response.status().is_success() {
            return Err("HTTP server returned an error status".into());
        }
        Ok(response)
    }

    async fn request(&self, method: &'static str, params: Value) -> McpResult<(Value, HeaderMap)> {
        let mut owner = self.owner.clone();
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        tokio::select! {
            biased;
            _ = owner.changed() => Err("MCP session closed".into()),
            result = async {
                let response = self.post(method, json!({ "id": id, "params": params })).await?;
                let headers = response.headers().clone();
                let result = read_result(response, id, |error| self.diagnostic(error, &headers)).await?;
                Ok((result, headers))
            } => result,
        }
    }
}

fn initialize_params() -> Value {
    json!({
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": {},
        "clientInfo": {
            "name": "vesperforge-harness",
            "version": env!("CARGO_PKG_VERSION"),
        },
    })
}

fn protocol_version<'a>(result: &'a Value, headers: &'a HeaderMap) -> McpResult<&'a str> {
    let protocol = headers
        .get(PROTOCOL_HEADER)
        .and_then(|value| value.to_str().ok())
        .or_else(|| result.get("protocolVersion").and_then(Value::as_str))
        .ok_or("missing protocol version")?;
    if !matches!(protocol, PROTOCOL_VERSION | "2025-06-18" | "2025-03-26") {
        return Err("unsupported protocol version".into());
    }
    Ok(protocol)
}

enum RemoteClient {
    Http(HttpClient),
    Stdio(Arc<stdio::StdioClient>),
}

impl RemoteClient {
    async fn request(&self, method: &'static str, params: Value) -> McpResult<(Value, HeaderMap)> {
        match self {
            Self::Http(client) => client.request(method, params).await,
            Self::Stdio(client) => Ok((client.request(method, params).await?, HeaderMap::new())),
        }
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
                return Err("repeated tool list cursor".into());
            }
            params = json!({ "cursor": cursor });
        }
        Err("too many tool list pages".into())
    }

    async fn call(&self, name: &str, args: Value) -> McpResult<ToolOutput> {
        let (result, headers) = self
            .request("tools/call", json!({ "name": name, "arguments": args }))
            .await?;
        let result: CallResult = serde_json::from_value(result).map_err(|_| "invalid tool result")?;
        let secrets = match self {
            Self::Http(client) => client.secrets(&headers),
            Self::Stdio(client) => client.secrets(),
        };
        let scrub = |text: &str| redact(text, &secrets).into_owned();
        let content = result
            .content
            .iter()
            .map(|block| {
                if block["type"] == "text"
                    && let Some(text) = block["text"].as_str()
                {
                    return scrub(text);
                }
                scrub(&block.to_string())
            })
            .collect::<Vec<_>>()
            .join("\n");
        Ok(if result.is_error {
            ToolOutput::error(content)
        } else {
            ToolOutput::ok(content)
        })
    }
}

fn escaped_secrets(mut secrets: Vec<Cow<'_, str>>) -> Vec<Cow<'_, str>> {
    secrets.retain(|value| !value.is_empty());
    let escaped: Vec<_> = secrets
        .iter()
        .filter_map(|secret| {
            if !secret.bytes().any(|b| matches!(b, b'"' | b'\\' | 0..=31)) {
                return None;
            }
            let json = serde_json::to_string(secret).expect("a string always serializes");
            Some(Cow::Owned(json[1..json.len() - 1].to_owned()))
        })
        .collect();
    secrets.extend(escaped);
    secrets
}

fn http_error(err: reqwest::Error, fallback: &'static str) -> Cow<'static, str> {
    Cow::Borrowed(if err.is_timeout() {
        "MCP request timed out"
    } else {
        fallback
    })
}

fn query_secrets(url: &Url) -> Vec<Cow<'_, str>> {
    let Some((base, query)) = url.as_str().split_once('?').filter(|(_, query)| !query.is_empty()) else {
        return Vec::new();
    };
    // Suppress an echoed query even when a service uses its own credential parameter name.
    let mut secrets = vec![Cow::Borrowed(&url.as_str()[base.len()..])];
    let raw_pairs = query.split('&').filter(|part| !part.is_empty());
    for (raw, (name, value)) in raw_pairs.zip(url.query_pairs()) {
        if is_credential(&name, &value) {
            // Protect credential values echoed outside the URL, in either form.
            if let Some((_, encoded)) = raw.split_once('=')
                && encoded != value.as_ref()
            {
                secrets.push(Cow::Borrowed(encoded));
            }
            secrets.push(value);
        }
    }
    secrets
}

fn is_credential_name(name: &str) -> bool {
    let name = name.to_ascii_lowercase().replace(['-', '_'], "");
    let suffixes = [
        "key", "token", "secret", "password", "passwd", "signature", "credential", "auth",
    ];
    matches!(name.as_str(), "authorization" | "credentials" | "cookie" | "session" | "sessionid" | "sig")
        || suffixes.into_iter().any(|suffix| name.ends_with(suffix))
}

fn is_credential(name: &str, value: &str) -> bool {
    let prefixes = [
        "Bearer ", "Basic ", "sk-", "ghp_", "gho_", "github_pat_", "xox", "glpat-",
    ];
    is_credential_name(name) || prefixes.into_iter().any(|prefix| value.starts_with(prefix))
}

fn in_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn redact<'a>(text: &'a str, secrets: &[Cow<'_, str>]) -> Cow<'a, str> {
    if secrets.is_empty() {
        return Cow::Borrowed(text);
    }
    let mut redacted = String::new();
    let mut copied = 0;
    for (start, _) in text.char_indices() {
        if start < copied {
            continue;
        }
        let longest = secrets
            .iter()
            .map(Cow::as_ref)
            .filter(|value| {
                text[start..].starts_with(value)
                    && (value.len() >= 8
                        || ((!value.starts_with(in_word)
                            || !text[..start].chars().next_back().is_some_and(in_word))
                            && (!value.ends_with(in_word)
                                || !text[start + value.len()..].chars().next().is_some_and(in_word))))
            })
            .map(str::len)
            .max();
        if let Some(len) = longest {
            // Short credentials still match as whole values without changing ordinary words.
            redacted.push_str(&text[copied..start]);
            redacted.push_str("[redacted]");
            copied = start + len;
        }
    }
    if copied == 0 {
        return Cow::Borrowed(text);
    }
    redacted.push_str(&text[copied..]);
    Cow::Owned(redacted)
}

struct RemoteTool {
    spec: ToolSpec,
    name: String,
    client: Arc<RemoteClient>,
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

fn rpc_result(
    mut message: Value,
    id: u64,
    diagnostic: &impl Fn(&Value) -> Cow<'static, str>,
) -> Option<McpResult<Value>> {
    if message["id"].as_u64() != Some(id) || message.get("method").is_some() {
        return None;
    }
    Some(if message["jsonrpc"] != "2.0" {
        Err("invalid JSON-RPC version".into())
    } else if let Some(error) = message.get("error") {
        Err(diagnostic(error))
    } else {
        message
            .as_object_mut()
            .and_then(|message| message.remove("result"))
            .ok_or_else(|| "missing JSON-RPC result".into())
    })
}

async fn read_result(
    mut response: Response,
    id: u64,
    diagnostic: impl Fn(&Value) -> Cow<'static, str>,
) -> McpResult<Value> {
    let media_type = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .map(str::trim)
        .ok_or("missing MCP response content type")?;
    let stream = media_type.eq_ignore_ascii_case("text/event-stream");
    if !stream && !media_type.eq_ignore_ascii_case("application/json") {
        return Err("unsupported MCP response content type".into());
    }
    let mut pending = Vec::new();
    let mut data = Vec::new();
    let mut message_event = true;
    let mut received = 0;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|err| http_error(err, "HTTP response failed"))?
    {
        received += chunk.len();
        if received > MAX_FRAME_BYTES {
            return Err("MCP response exceeds the size limit".into());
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
                if message_event && data.iter().any(|b: &u8| !b.is_ascii_whitespace()) {
                    let message = serde_json::from_slice(&data).map_err(|_| "invalid MCP event data")?;
                    if let Some(result) = rpc_result(message, id, &diagnostic) {
                        return result;
                    }
                }
                data.clear();
                message_event = true;
            } else if let Some(value) = line.strip_prefix(b"event:") {
                let value = value.strip_prefix(b" ").unwrap_or(value);
                message_event = value.is_empty() || value == b"message";
            } else if line == b"event" {
                message_event = true;
            } else if let Some(value) = line.strip_prefix(b"data:") {
                data.extend_from_slice(value.strip_prefix(b" ").unwrap_or(value));
                data.push(b'\n');
            } else if line == b"data" {
                data.push(b'\n');
            }
        }
        pending.drain(..consumed);
    }
    if stream {
        return Err("MCP stream closed before the response".into());
    }
    let message = serde_json::from_slice(&pending).map_err(|_| "invalid MCP response")?;
    rpc_result(message, id, &diagnostic).ok_or("unexpected JSON-RPC response id")?
}

#[cfg(test)]
mod tests {
    use super::*;

    fn client() -> HttpClient {
        let server = HttpConfig::parse(json!({
            "type": "http",
            "name": "example",
            "url": "https://example.invalid/fixture-endpoint?lang=en&api%5Fkey=fixture%22query&auth=st",
            "headers": {
                "Authorization": "Bearer \t  synthetic-auth-1234",
                "X-Example-Key": "synthetic-custom-key",
            },
        }))
        .unwrap_or_else(|_| panic!("invalid synthetic configuration"));
        HttpClient {
            server,
            http: Client::new(),
            owner: watch::channel(()).1,
            next_id: AtomicU64::new(1),
            protocol: None,
            session_id: Some(HeaderValue::from_static("ck")),
        }
    }

    #[test]
    fn request_timeout_covers_the_response_with_a_larger_tool_budget() {
        let client = client();
        for (method, seconds) in [
            ("initialize", 30),
            ("notifications/initialized", 5),
            ("tools/list", 30),
            ("tools/call", 900),
        ] {
            let request = client.http_request(method, json!({})).unwrap();
            assert_eq!(request.timeout(), Some(&Duration::from_secs(seconds)), "{}", method);
        }
    }

    #[test]
    fn diagnostic_redacts_credentials_and_omits_transport_dumps() {
        let client = client();
        let mut headers = HeaderMap::new();
        headers.insert(SESSION_HEADER, HeaderValue::from_static("synthetic-response-id"));
        let safe = |message: &str| {
            client.diagnostic(
                &json!({ "code": -32602, "message": message, "data": "omitted" }),
                &headers,
            )
        };
        assert_eq!(
            safe("Unknown checkpoint: ck, synthetic-auth-1234, synthetic-custom-key, synthetic-response-id"),
            "MCP JSON-RPC error -32602: Unknown checkpoint: [redacted], [redacted], [redacted], [redacted]",
        );
        assert_eq!(
            safe(
                r#"connect localhost:5432 failed, en is supported, key fixture"query, fixture%22query, fixture\"query, st"#
            ),
            "MCP JSON-RPC error -32602: connect localhost:5432 failed, en is supported, key [redacted], [redacted], [redacted], [redacted]",
        );
        for message in [
            "Bad header Host: localhost:5432",
            "Bad URL https://example.invalid/private",
            "Bad target /fixture-endpoint?token=private",
            "Bad header x-Example-Key : synthetic-custom-key",
            "Bad header Authorization: Bearer synthetic-auth-1234",
            "Bad header Mcp-Session-Id=ck",
            r#"Raw body: {"internal": true}"#,
            "Bad request\r\nAccept: text/event-stream",
        ] {
            assert_eq!(safe(message), "MCP JSON-RPC error -32602");
        }
        let long = "界".repeat(MAX_ERROR_CHARS + 1);
        assert_eq!(
            safe(&long),
            format!("MCP JSON-RPC error -32602: {}...", "界".repeat(MAX_ERROR_CHARS)),
        );
    }

    #[test]
    fn tool_redaction_covers_query_echoes_in_text_and_json() {
        let client = client();
        let headers = HeaderMap::new();
        let secrets = client.secrets(&headers);
        assert_eq!(
            redact(
                r#"en is supported, st, fixture"query, fixture%22query, https://example.invalid/fixture-endpoint?lang=en&api%5Fkey=fixture%22query&auth=st"#,
                &secrets,
            ),
            "en is supported, [redacted], [redacted], [redacted], https://example.invalid/fixture-endpoint[redacted]",
        );
        let short_query = Url::parse("https://example.invalid/path?k=x").unwrap();
        assert_eq!(
            redact("https://example.invalid/path?k=x and x", &query_secrets(&short_query)),
            "https://example.invalid/path[redacted] and x",
        );
        let block = json!({ "type": "resource", "text": r#"en, fixture"query"# });
        assert_eq!(
            redact(&block.to_string(), &secrets),
            json!({ "type": "resource", "text": "en, [redacted]" }).to_string(),
        );
    }
}
