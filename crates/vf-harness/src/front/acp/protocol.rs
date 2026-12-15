//! Pure mapping between Agent Client Protocol values and kernel values.

use std::collections::{BTreeSet, HashMap, HashSet};

use serde::Deserialize;
use serde_json::{Value, json};
use vf_harness_proto::events::{ApprovalDecision, ContentPart, RunPhase, ServerEvent};
use vf_harness_proto::ext::RpcError;
use vf_harness_proto::tree::{ExecStatus, Node, NodeKind, SessionAddr};

use super::transport::{INTERNAL_ERROR, INVALID_PARAMS, NOT_FOUND, SERVER_ERROR, rpc_error};
use crate::kernel::KernelError;
use crate::kernel::model::{Effort, ModelCatalog, ModelSelection, Usage};

pub(super) fn config_options(
    catalog: Option<&ModelCatalog>,
    selection: Option<&ModelSelection>,
) -> Vec<Value> {
    let (Some(catalog), Some(selected)) = (catalog, selection) else {
        return Vec::new();
    };
    let models = catalog.options();
    let Some(current) = models.iter().find(|option| option.id == selected.model) else {
        return Vec::new();
    };
    let options: Vec<_> = models
        .iter()
        .map(|option| json!({ "value": option.id, "name": option.id }))
        .collect();
    let mut result = vec![json!({
        "id": "model",
        "name": "Model",
        "category": "model",
        "type": "select",
        "currentValue": selected.model,
        "options": options,
    })];
    if !current.efforts.is_empty() {
        let options: Vec<_> = std::iter::once(Effort::Auto)
            .chain(current.efforts.iter().copied())
            .map(|effort| {
                let value = effort.as_str();
                let name = match effort {
                    Effort::Auto => "Auto",
                    Effort::None => "None",
                    Effort::Off => "Off",
                    Effort::Minimal => "Minimal",
                    Effort::Low => "Low",
                    Effort::Medium => "Medium",
                    Effort::High => "High",
                    Effort::Xhigh => "Extra high",
                    Effort::Max => "Max",
                };
                json!({ "value": value, "name": name })
            })
            .collect();
        result.push(json!({
            "id": "thought_level",
            "name": "Reasoning effort",
            "category": "thought_level",
            "type": "select",
            "currentValue": selected.effort.as_str(),
            "options": options,
        }));
    }
    result
}

/// The protocol version this agent speaks.
pub const PROTOCOL_VERSION: u64 = 1;
/// Longest tool output that `session/load` replays, in characters.
pub const REPLAY_OUTPUT_CHARS: usize = 20_000;
pub const ALLOW_ONCE: &str = "allow_once";
pub const REJECT_ONCE: &str = "reject_once";

/// What the client said it can do for the agent in `initialize`.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClientCaps {
    #[serde(default)]
    pub fs: FsCaps,
    #[serde(default)]
    pub terminal: bool,
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FsCaps {
    #[serde(default)]
    pub read_text_file: bool,
    #[serde(default)]
    pub write_text_file: bool,
}

/// `systemPrompt` of `session/new`, `session/load` and `session/resume`.
#[derive(Debug, Deserialize)]
pub struct SystemPrompt {
    pub mode: String,
    pub content: Vec<Value>,
}

/// Decodes a request's params into `T`, or answers `-32602`.
pub fn params<T: for<'de> Deserialize<'de>>(value: Value) -> Result<T, RpcError> {
    serde_json::from_value(value)
        .map_err(|err| rpc_error(INVALID_PARAMS, format!("invalid params: {err}"), None))
}

pub fn invalid(message: impl Into<String>) -> RpcError {
    rpc_error(INVALID_PARAMS, message, None)
}

/// Wire error of a kernel failure. `data.kind` carries the stable kernel code.
pub fn kernel_error(err: &KernelError) -> RpcError {
    let code = match err {
        KernelError::Invalid(_) => INVALID_PARAMS,
        KernelError::NotFound(_) => NOT_FOUND,
        KernelError::Db(_) | KernelError::Io(_) | KernelError::Blob(_) => INTERNAL_ERROR,
        _ => SERVER_ERROR,
    };
    rpc_error(code, err.to_string(), Some(json!({ "kind": err.code() })))
}

/// `sessionId` of a branch: the session uid for `main`, `<uid>_<branch>` for any other branch.
pub fn session_id(addr: &SessionAddr) -> String {
    if addr.branch == "main" {
        addr.session.clone()
    } else {
        format!("{}_{}", addr.session, addr.branch)
    }
}

/// Inverse of `session_id`. `None` for a string no branch could have.
pub fn addr_of(id: &str) -> Option<SessionAddr> {
    let (session, branch) = id.split_once('_').unwrap_or((id, "main"));
    let session_ok = !session.is_empty()
        && session
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-');
    let branch_ok = !branch.is_empty()
        && branch
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit());
    (session_ok && branch_ok).then(|| SessionAddr {
        session: session.to_owned(),
        branch: branch.to_owned(),
    })
}

/// Host system prompt text. Only `append` with text blocks is accepted.
pub fn system_prompt(prompt: Option<SystemPrompt>) -> Result<Option<String>, RpcError> {
    let Some(prompt) = prompt else {
        return Ok(None);
    };
    if prompt.mode != "append" {
        return Err(invalid(format!(
            "systemPrompt mode {} is not supported, use append",
            prompt.mode
        )));
    }
    if prompt.content.is_empty() {
        return Err(invalid("systemPrompt content is empty"));
    }
    let mut parts = Vec::new();
    for block in &prompt.content {
        match (block_type(block), block.get("text").and_then(Value::as_str)) {
            ("text", Some(text)) => parts.push(text),
            (kind, _) => return Err(invalid(format!("systemPrompt block {kind} is not text"))),
        }
    }
    Ok(Some(parts.join("\n\n")))
}

fn block_type(block: &Value) -> &str {
    block.get("type").and_then(Value::as_str).unwrap_or("")
}

fn text_field<'a>(value: &'a Value, key: &str) -> &'a str {
    value.get(key).and_then(Value::as_str).unwrap_or("")
}

/// Image types a prompt may carry, the same set the web client shows inline.
const PROMPT_IMAGE_TYPES: [&str; 4] = ["image/png", "image/jpeg", "image/webp", "image/gif"];

/// Maps ACP prompt content blocks to kernel content. Text, resource links, embedded text
/// resources and images are taken. `store` keeps an image's bytes and returns their content
/// hash. Audio and binary resources are refused because `promptCapabilities` does not offer
/// them.
pub fn prompt_content(
    blocks: &[Value],
    store: &dyn Fn(&[u8], &str) -> Result<String, RpcError>,
) -> Result<Vec<ContentPart>, RpcError> {
    if blocks.is_empty() {
        return Err(invalid("prompt is empty"));
    }
    let mut out = Vec::new();
    for block in blocks {
        let text = match block_type(block) {
            "text" => block
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid("text block has no text"))?
                .to_owned(),
            "resource_link" => {
                let uri = text_field(block, "uri");
                let name = text_field(block, "name");
                if name.is_empty() {
                    uri.to_owned()
                } else {
                    format!("[{name}]({uri})")
                }
            }
            "resource" => {
                let resource = block.get("resource").unwrap_or(&Value::Null);
                let body = resource
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid("only text resources are supported"))?;
                format!("{}\n\n{body}", text_field(resource, "uri"))
            }
            "image" => {
                let mime = text_field(block, "mimeType");
                if !PROMPT_IMAGE_TYPES.contains(&mime) {
                    return Err(invalid(format!("image type {mime} is not supported")));
                }
                let bytes = decode_base64(text_field(block, "data"))
                    .filter(|bytes| !bytes.is_empty())
                    .ok_or_else(|| invalid("image data is not base64"))?;
                let hash = store(&bytes, mime)?;
                out.push(ContentPart::Blob {
                    hash,
                    mime: mime.to_owned(),
                });
                continue;
            }
            other => return Err(invalid(format!("content block {other} is not supported"))),
        };
        out.push(ContentPart::Text { text });
    }
    Ok(out)
}

/// Decodes standard padded base64. `None` for any other input.
fn decode_base64(text: &str) -> Option<Vec<u8>> {
    fn value(byte: u8) -> Option<u32> {
        Some(u32::from(match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        }))
    }
    let bytes = text.as_bytes();
    if bytes.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    let chunks = bytes.chunks(4);
    let last = chunks.len().saturating_sub(1);
    for (i, chunk) in chunks.enumerate() {
        let pad = chunk.iter().rev().take_while(|&&b| b == b'=').count();
        if pad > 2 || (pad > 0 && i != last) {
            return None;
        }
        let mut word = 0u32;
        for &byte in chunk.iter().take(4 - pad) {
            word = (word << 6) | value(byte)?;
        }
        word <<= 6 * pad as u32;
        out.extend(word.to_be_bytes().into_iter().skip(1).take(3 - pad));
    }
    Some(out)
}

/// ACP tool kind of a canonical tool name.
pub fn tool_kind(tool: &str) -> &'static str {
    match tool {
        "read" | "client_read_text_file" | "memory_read" => "read",
        "glob" | "grep" => "search",
        "edit" | "write" | "client_write_text_file" | "memory_write" => "edit",
        "bash" | "client_terminal" => "execute",
        _ => "other",
    }
}

fn locations(args: &Value) -> Value {
    let path = ["path", "file_path"]
        .iter()
        .find_map(|key| args.get(*key).and_then(Value::as_str));
    match path {
        Some(path) => json!([{ "path": path }]),
        None => json!([]),
    }
}

fn update(session: &str, update: Value) -> Value {
    json!({ "sessionId": session, "update": update })
}

fn chunk(session: &str, kind: &str, text: &str) -> Value {
    update(
        session,
        json!({ "sessionUpdate": kind, "content": { "type": "text", "text": text } }),
    )
}

/// The `toolCall` object of a pending call, shared by `tool_call` and `request_permission`.
pub fn tool_call(call_node_id: i64, tool: &str, args: &Value) -> Value {
    json!({
        "toolCallId": call_node_id.to_string(),
        "title": tool,
        "kind": tool_kind(tool),
        "status": "pending",
        "rawInput": args,
        "locations": locations(args),
    })
}

fn tool_call_update(session: &str, call_node_id: i64, status: &str, output: Option<&str>) -> Value {
    let mut body = json!({
        "sessionUpdate": "tool_call_update",
        "toolCallId": call_node_id.to_string(),
        "status": status,
    });
    if let Some(text) = output {
        body["content"] =
            json!([{ "type": "content", "content": { "type": "text", "text": text } }]);
    }
    update(session, body)
}

fn call_args(node: &Node) -> Value {
    node.meta
        .as_ref()
        .and_then(|m| m.get("args"))
        .cloned()
        .unwrap_or(Value::Null)
}

fn meta_text<'a>(node: &'a Node, key: &str) -> &'a str {
    node.meta
        .as_ref()
        .and_then(|m| m.get(key))
        .and_then(Value::as_str)
        .unwrap_or("")
}

fn is_error(node: &Node) -> bool {
    node.kind == NodeKind::SkippedToolResult
        || node
            .meta
            .as_ref()
            .and_then(|m| m.get("is_error"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
}

/// ACP status of a durable exec state. `None` for states the client does not see.
fn exec_status(status: ExecStatus) -> Option<&'static str> {
    match status {
        ExecStatus::Awaiting | ExecStatus::Approved => None,
        ExecStatus::Intent => Some("in_progress"),
        ExecStatus::Done => Some("completed"),
        ExecStatus::Failed | ExecStatus::Unknown | ExecStatus::Denied => Some("failed"),
    }
}

/// Text left to send once a node commits: the part of `body` its deltas did not carry.
fn rest_of(streamed: &mut String, body: &str) -> Option<String> {
    let rest = body.strip_prefix(streamed.as_str()).map(str::to_owned);
    streamed.clear();
    rest.filter(|r| !r.is_empty())
}

fn retry_chunks(session: &str, kind: &str, text: &str, split: &mut bool) -> Vec<Value> {
    if !text.is_empty() && std::mem::take(split) {
        return vec![chunk(session, kind, "\n\n"), chunk(session, kind, text)];
    }
    vec![chunk(session, kind, text)]
}

/// Translation state of one prompt turn.
#[derive(Default)]
pub struct Turn {
    session: String,
    epoch: u64, // The opening Running event supplies the epoch.
    text: String,
    reasoning: String,
    split_text: bool,
    split_reasoning: bool,
    outputs: HashMap<i64, String>,
    /// Calls the client saw start but not end.
    open: BTreeSet<i64>,
    used: Option<u64>,
    usage: Option<[u64; 4]>,
    error: Option<(String, String)>,
}

impl Turn {
    pub fn new(session: String) -> Self {
        Self { session, ..Self::default() }
    }

    /// `session/update` params for one kernel event of this turn's run.
    ///
    /// Deltas stream as chunks. A committed message sends only what its deltas missed, so a
    /// dropped delta or a model that does not stream still reaches the client once.
    pub fn updates(&mut self, ev: &ServerEvent) -> Vec<Value> {
        let s = self.session.as_str();
        match ev {
            ServerEvent::RunState { phase: RunPhase::Running, epoch, .. } if *epoch > self.epoch => {
                self.epoch = *epoch;
                self.split_text |= !self.text.is_empty();
                self.split_reasoning |= !self.reasoning.is_empty();
                self.text.clear();
                self.reasoning.clear();
                Vec::new()
            }
            ServerEvent::TokenDelta { epoch, delta, .. } if *epoch >= self.epoch => {
                self.text.push_str(delta);
                retry_chunks(s, "agent_message_chunk", delta, &mut self.split_text)
            }
            ServerEvent::ReasoningDelta { epoch, delta, .. } if *epoch >= self.epoch => {
                self.reasoning.push_str(delta);
                retry_chunks(s, "agent_thought_chunk", delta, &mut self.split_reasoning)
            }
            ServerEvent::NodeCommitted { node, .. } => match node.kind {
                NodeKind::Assistant => rest_of(&mut self.text, &node.body)
                    .map(|rest| retry_chunks(s, "agent_message_chunk", &rest, &mut self.split_text))
                    .unwrap_or_default(),
                NodeKind::Reasoning => rest_of(&mut self.reasoning, &node.body)
                    .map(|rest| retry_chunks(s, "agent_thought_chunk", &rest, &mut self.split_reasoning))
                    .unwrap_or_default(),
                NodeKind::ToolCall => {
                    self.text.clear();
                    self.reasoning.clear();
                    self.start_call(node.id, meta_text(node, "tool"), &call_args(node))
                }
                NodeKind::ToolResult | NodeKind::SkippedToolResult => {
                    if let Some(call) = node.call_node_id {
                        self.outputs.insert(call, node.body.clone());
                    }
                    Vec::new()
                }
                _ => Vec::new(),
            },
            // A forwarded child approval arrives without the child's tool call node.
            ServerEvent::ApprovalRequested {
                approval,
                tool,
                args,
                ..
            } => self.start_call(approval.call_node_id, tool, args),
            ServerEvent::ToolCallUpdated {
                call_node_id,
                status,
                ..
            } if self.open.contains(call_node_id) => match exec_status(*status) {
                Some(acp) => {
                    let output = match status {
                        ExecStatus::Intent => None,
                        _ => {
                            self.open.remove(call_node_id);
                            self.outputs.remove(call_node_id)
                        }
                    };
                    vec![tool_call_update(s, *call_node_id, acp, output.as_deref())]
                }
                None => Vec::new(),
            },
            ServerEvent::UsageUpdated {
                used,
                size,
                input_tokens,
                output_tokens,
                cache_read_tokens,
                cache_write_tokens,
                ..
            } => {
                self.add_usage(Usage {
                    input: *input_tokens,
                    output: *output_tokens,
                    cache_read: *cache_read_tokens,
                    cache_write: *cache_write_tokens,
                    reasoning: None,
                    ..Usage::default()
                });
                self.used = Some(*used);
                match size {
                    Some(size) => vec![update(
                        &self.session,
                        json!({ "sessionUpdate": "usage_update", "used": used, "size": size }),
                    )],
                    None => Vec::new(),
                }
            }
            ServerEvent::Error { code, message, .. } => {
                self.error = Some((code.clone(), message.clone()));
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    fn start_call(&mut self, call_node_id: i64, tool: &str, args: &Value) -> Vec<Value> {
        if !self.open.insert(call_node_id) {
            return Vec::new();
        }
        let mut call = tool_call(call_node_id, tool, args);
        call["sessionUpdate"] = json!("tool_call");
        vec![update(&self.session, call)]
    }

    /// Add generation counts without changing the branch's context usage.
    pub(super) fn add_usage(&mut self, usage: Usage) {
        let counts = [
            usage.input,
            usage.output,
            usage.cache_read,
            usage.cache_write,
        ];
        if counts.iter().any(Option::is_some) {
            let total = self.usage.get_or_insert([0; 4]);
            for (sum, count) in total.iter_mut().zip(counts) {
                *sum = sum.saturating_add(count.unwrap_or(0));
            }
        }
    }

    /// `failed` updates for calls a stopped run left open, so no client shows them running.
    pub fn close_open(&mut self) -> Vec<Value> {
        let s = self.session.as_str();
        std::mem::take(&mut self.open)
            .into_iter()
            .map(|call| tool_call_update(s, call, "failed", None))
            .collect()
    }

    /// The `session/prompt` result for a turn that ended with `stop`.
    pub fn result(&self, stop: &str) -> Value {
        let mut out = json!({ "stopReason": stop });
        if let Some(used) = self.used {
            out["_meta"] = json!({ "vesperforge.dev/usage": { "used": used } });
        }
        if let Some([input, output, cache_read, cache_write]) = self.usage {
            out["usage"] = json!({
                "inputTokens": input,
                "outputTokens": output,
                "cachedReadTokens": cache_read,
                "cachedWriteTokens": cache_write,
                "totalTokens": input.saturating_add(output).saturating_add(cache_read).saturating_add(cache_write),
            });
        }
        out
    }

    /// The error of a failed turn. A model failure keeps its stable kind, such as `rate_limit`.
    pub fn failure(&self) -> RpcError {
        let (code, message) = self
            .error
            .clone()
            .unwrap_or_else(|| ("failed".to_owned(), "the turn failed".to_owned()));
        let kind = if code == "model" {
            message
                .strip_prefix("model ")
                .and_then(|rest| rest.split_once(':'))
                .map_or("model", |(kind, _)| kind)
                .to_owned()
        } else {
            code
        };
        rpc_error(
            SERVER_ERROR,
            message,
            Some(json!({ "kind": kind, "usage": self.used })),
        )
    }
}

fn truncate(text: &str, limit: usize) -> &str {
    match text.char_indices().nth(limit) {
        Some((end, _)) => &text[..end],
        None => text,
    }
}

/// `session/update` params that replay the committed path for `session/load`. Tools are not run
/// again and each tool output is cut to `REPLAY_OUTPUT_CHARS`. A call without a result on the
/// path, left by a cancel or a crash, is shown as failed and interrupted.
pub fn history(session: &str, nodes: &[Node]) -> Vec<Value> {
    let answered: HashSet<i64> = nodes
        .iter()
        .filter(|n| matches!(n.kind, NodeKind::ToolResult | NodeKind::SkippedToolResult))
        .filter_map(|n| n.call_node_id)
        .collect();
    let mut out = Vec::new();
    for node in nodes {
        match node.kind {
            NodeKind::User => out.push(chunk(session, "user_message_chunk", &node.body)),
            NodeKind::Assistant => out.push(chunk(session, "agent_message_chunk", &node.body)),
            NodeKind::Reasoning => out.push(chunk(session, "agent_thought_chunk", &node.body)),
            NodeKind::ToolCall => {
                let mut call = tool_call(node.id, meta_text(node, "tool"), &call_args(node));
                call["sessionUpdate"] = json!("tool_call");
                out.push(update(session, call));
                if !answered.contains(&node.id) {
                    out.push(tool_call_update(
                        session,
                        node.id,
                        "failed",
                        Some("interrupted"),
                    ));
                }
            }
            NodeKind::ToolResult | NodeKind::SkippedToolResult => {
                let Some(call) = node.call_node_id else {
                    continue;
                };
                let status = if is_error(node) {
                    "failed"
                } else {
                    "completed"
                };
                out.push(tool_call_update(
                    session,
                    call,
                    status,
                    Some(truncate(&node.body, REPLAY_OUTPUT_CHARS)),
                ));
            }
            _ => {}
        }
    }
    out
}

/// Decision of a `session/request_permission` result. Anything but `allow_once` denies.
pub fn permission_decision(result: &Value) -> ApprovalDecision {
    let outcome = result.get("outcome").unwrap_or(&Value::Null);
    let selected = outcome.get("outcome").and_then(Value::as_str) == Some("selected")
        && outcome.get("optionId").and_then(Value::as_str) == Some(ALLOW_ONCE);
    if selected {
        ApprovalDecision::Allow
    } else {
        ApprovalDecision::Deny
    }
}

/// Options offered on every permission request.
pub fn permission_options() -> Value {
    json!([
        { "optionId": ALLOW_ONCE, "name": "Allow once", "kind": "allow_once" },
        { "optionId": REJECT_ONCE, "name": "Reject", "kind": "reject_once" },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_ids_roundtrip_and_reject_foreign_shapes() {
        let main = SessionAddr {
            session: "0190a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b".to_owned(),
            branch: "main".to_owned(),
        };
        let fork = SessionAddr {
            session: main.session.clone(),
            branch: "b1a2b3c4d5e".to_owned(),
        };
        for addr in [&main, &fork] {
            assert_eq!(addr_of(&session_id(addr)).as_ref(), Some(addr));
        }
        assert_eq!(session_id(&main), main.session);
        for bad in ["", "_b1", "a b", "uid_Main", "uid_", "uid/../x"] {
            assert_eq!(addr_of(bad), None, "{bad}");
        }
    }

    #[test]
    fn committed_text_sends_only_what_deltas_missed() {
        let mut streamed = "hel".to_owned();
        assert_eq!(rest_of(&mut streamed, "hello"), Some("lo".to_owned()));
        assert!(streamed.is_empty());
        assert_eq!(rest_of(&mut streamed, "hello"), Some("hello".to_owned()));
        let mut full = "hello".to_owned();
        assert_eq!(rest_of(&mut full, "hello"), None);
        assert_eq!(truncate("añb", 2), "añ");
        assert_eq!(truncate("ab", 5), "ab");
    }

    #[test]
    fn higher_epoch_recovers_text_and_thought_with_independent_separators() {
        let running = |epoch| ServerEvent::RunState {
            session_uid: "s".to_owned(),
            branch_id: "main".to_owned(),
            run_id: 10,
            epoch,
            phase: RunPhase::Running,
            resume_turn_key: None,
        };
        let token = |epoch, text: &str| ServerEvent::TokenDelta {
            session_uid: "s".to_owned(),
            branch_id: "main".to_owned(),
            run_id: 10,
            epoch,
            delta: text.to_owned(),
        };
        let thought = |epoch, text: &str| ServerEvent::ReasoningDelta {
            session_uid: "s".to_owned(),
            branch_id: "main".to_owned(),
            run_id: 10,
            epoch,
            delta: text.to_owned(),
        };
        let commit = |kind, text| {
            serde_json::from_value::<ServerEvent>(json!({
                "type": "node_committed", "session_uid": "s", "branch_id": "main",
                "node": { "id": 3, "session_uid": "s", "kind": kind, "body": text, "created_ms": 1 }
            }))
            .unwrap()
        };
        let (message, reasoning) = ("agent_message_chunk", "agent_thought_chunk");
        for (old_text, old_thought) in [(true, true), (true, false), (false, true), (false, false)]
        {
            let mut turn = Turn::new("s".to_owned());
            assert!(turn.updates(&running(1)).is_empty());
            if old_text {
                assert_eq!(
                    turn.updates(&token(1, "Half a reply")),
                    [chunk("s", message, "Half a reply")]
                );
            }
            if old_thought {
                assert_eq!(
                    turn.updates(&thought(1, "Half a thought")),
                    [chunk("s", reasoning, "Half a thought")]
                );
            }
            assert!(turn.updates(&running(2)).is_empty());
            assert!(turn.updates(&token(1, "late reply")).is_empty());
            assert!(turn.updates(&thought(1, "late thought")).is_empty());
            for (split, update, node, text) in [
                (old_thought, reasoning, NodeKind::Reasoning, "New thought"),
                (old_text, message, NodeKind::Assistant, "New reply"),
            ] {
                let mut expected = Vec::new();
                if split {
                    expected.push(chunk("s", update, "\n\n"));
                }
                expected.push(chunk("s", update, text));
                assert_eq!(turn.updates(&commit(node, text)), expected);
            }
            assert_eq!(
                turn.updates(&token(2, "More")),
                [chunk("s", message, "More")]
            );
            assert!(
                turn.updates(&commit(NodeKind::Assistant, "More"))
                    .is_empty()
            );
        }
    }

    #[test]
    fn model_failure_keeps_its_kind() {
        let mut turn = Turn::new("s".to_owned());
        turn.updates(&ServerEvent::Error {
            code: "model".to_owned(),
            message: "model rate_limit: slow down".to_owned(),
            pointer: None,
        });
        let err = turn.failure();
        assert_eq!(err.code, SERVER_ERROR);
        assert_eq!(err.data.unwrap()["kind"], "rate_limit");
    }

    #[test]
    fn image_blocks_store_their_bytes_and_become_blob_parts() {
        let table: [(&str, Option<&[u8]>); 6] = [
            ("", Some(b"")),
            ("AA==", Some(&[0])),
            ("AAE=", Some(&[0, 1])),
            ("/+8A", Some(&[0xff, 0xef, 0])),
            ("AA=A", None),
            ("A===", None),
        ];
        for (text, bytes) in table {
            assert_eq!(decode_base64(text).as_deref(), bytes, "{text}");
        }
        let stored = std::cell::RefCell::new(Vec::new());
        let store = |bytes: &[u8], mime: &str| {
            stored.borrow_mut().push((bytes.to_vec(), mime.to_owned()));
            Ok("ab".repeat(32))
        };
        let parts = prompt_content(
            &[
                json!({ "type": "text", "text": "look" }),
                json!({ "type": "image", "data": "iVBO", "mimeType": "image/png" }),
            ],
            &store,
        )
        .unwrap();
        assert_eq!(
            parts,
            vec![
                ContentPart::Text { text: "look".to_owned() },
                ContentPart::Blob { hash: "ab".repeat(32), mime: "image/png".to_owned() },
            ]
        );
        assert_eq!(stored.borrow().as_slice(), [(vec![0x89, 0x50, 0x4e], "image/png".to_owned())]);
        for bad in [
            json!({ "type": "image", "data": "", "mimeType": "image/png" }),
            json!({ "type": "image", "data": "AA==", "mimeType": "image/svg+xml" }),
        ] {
            assert!(prompt_content(&[bad], &store).is_err());
        }
    }
}
