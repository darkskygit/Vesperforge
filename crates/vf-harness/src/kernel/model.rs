//! Transport independent model contract and the pure context projector.

use std::collections::HashMap;

use serde_json::Value;
use vf_harness_proto::tree::{Node, NodeKind};

use crate::ext::{BoxFuture, ToolSpec};

/// One projected conversation message.
#[derive(Clone, Debug, PartialEq)]
pub enum Message {
    System {
        text: String,
    },
    User {
        text: String,
        steered: bool,
    },
    Assistant {
        reasoning: String,
        opaque: Option<Vec<u8>>,
        text: String,
        tool_calls: Vec<ToolCallReq>,
    },
    ToolResult {
        call_id: String,
        content: String,
        is_error: bool,
    },
}

/// A tool call the model asked for.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCallReq {
    pub call_id: String,
    pub name: String,
    pub args: Value,
    /// Provider thought signature carried by the call itself. It must go back verbatim.
    pub thought: Option<String>,
}

/// One model request.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelRequest {
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
}

/// Volatile streaming output. It never touches the tree.
#[derive(Clone, Debug, PartialEq)]
pub enum Delta {
    Text(String),
    Reasoning(String),
}

/// Token accounting of one model call. Unknown counts stay `None`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Usage {
    pub input: Option<u64>,
    pub output: Option<u64>,
    pub cache_read: Option<u64>,
    pub cache_write: Option<u64>,
}

/// Final output of one model call.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelTurn {
    pub provider: String,
    pub protocol: String,
    pub model: String,
    pub response_id: Option<String>,
    pub reasoning: String,
    /// Provider continuation state for the reasoning block, replayed only to the same family.
    pub opaque: Option<Vec<u8>>,
    pub text: String,
    pub tool_calls: Vec<ToolCallReq>,
    pub usage: Usage,
}

/// Structured model failure. `kind` is stable: `auth`, `rate_limit`, `network`, `model`, `config`.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelError {
    pub kind: String,
    pub message: String,
}

/// A model backend. It owns its transport. The kernel only sees requests, deltas and turns.
pub trait Model: Send + Sync {
    /// Provider family whose opaque continuation state this backend accepts.
    fn family(&self) -> &str;
    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>>;
}

/// Tail text sent for a tool call that has no result on the path.
pub const SKIPPED_TEXT: &str = "[Skipped: user branched before execution]";
/// Tail text sent for a tool call whose process died while it ran. It is never run again.
pub const UNKNOWN_TEXT: &str =
    "[Unknown: the process stopped while this tool ran. It was not run again]";

/// Per-node facts the projector needs from storage.
pub struct ProjectionInput<'a> {
    pub path: &'a [Node],
    /// Opaque continuation blobs of reasoning nodes for the target family.
    pub opaque: &'a HashMap<i64, Vec<u8>>,
    /// Generations whose every node is on this path. Only they replay opaque state.
    pub intact_gens: &'a [i64],
    pub sections: &'a [(String, String)],
}

/// Builds model messages from a root to head path. Pure: same input, same output.
pub fn project(input: &ProjectionInput<'_>) -> Vec<Message> {
    let mut out: Vec<Message> = input
        .sections
        .iter()
        .map(|(_, text)| Message::System { text: text.clone() })
        .collect();
    let overrides: HashMap<i64, &Node> = input
        .path
        .iter()
        .filter(|n| n.kind == NodeKind::Override)
        .filter_map(|n| n.meta.as_ref()?.get("target")?.as_i64().map(|t| (t, n)))
        .collect();
    let mut open_gen: Option<i64> = None;
    for node in input.path {
        let same_gen = node.gen_id == open_gen;
        match node.kind {
            NodeKind::Reasoning | NodeKind::Assistant | NodeKind::ToolCall => {
                if !same_gen || !matches!(out.last(), Some(Message::Assistant { .. })) {
                    out.push(Message::Assistant {
                        reasoning: String::new(),
                        opaque: None,
                        text: String::new(),
                        tool_calls: Vec::new(),
                    });
                    open_gen = node.gen_id;
                }
                let Some(Message::Assistant {
                    reasoning,
                    opaque,
                    text,
                    tool_calls,
                }) = out.last_mut()
                else {
                    continue;
                };
                match node.kind {
                    NodeKind::Reasoning => {
                        reasoning.push_str(&node.body);
                        let intact = node.gen_id.is_some_and(|g| input.intact_gens.contains(&g));
                        if intact {
                            *opaque = input.opaque.get(&node.id).cloned();
                        }
                    }
                    NodeKind::Assistant => text.push_str(&node.body),
                    _ => tool_calls.push(ToolCallReq {
                        call_id: node.call_id.clone().unwrap_or_default(),
                        name: meta_str(node, "tool"),
                        args: node
                            .meta
                            .as_ref()
                            .and_then(|m| m.get("args"))
                            .cloned()
                            .unwrap_or(Value::Null),
                        thought: node
                            .meta
                            .as_ref()
                            .and_then(|m| m.get("thought"))
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                    }),
                }
            }
            NodeKind::ToolResult | NodeKind::SkippedToolResult => {
                open_gen = None;
                let shown = overrides.get(&node.id).copied().unwrap_or(node);
                out.push(Message::ToolResult {
                    call_id: node.call_id.clone().unwrap_or_default(),
                    content: shown.body.clone(),
                    is_error: shown
                        .meta
                        .as_ref()
                        .and_then(|m| m.get("is_error"))
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                });
            }
            NodeKind::User | NodeKind::Inject | NodeKind::Summary | NodeKind::Compaction => {
                open_gen = None;
                let steered = node
                    .meta
                    .as_ref()
                    .and_then(|m| m.get("steered"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                out.push(Message::User {
                    text: node.body.clone(),
                    steered,
                });
            }
            NodeKind::System => {
                open_gen = None;
                out.push(Message::System {
                    text: node.body.clone(),
                });
            }
            NodeKind::Config | NodeKind::Override | NodeKind::PluginStatePatch => {}
        }
    }
    out
}

pub(crate) fn meta_str(node: &Node, key: &str) -> String {
    node.meta
        .as_ref()
        .and_then(|m| m.get(key))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn node(
        id: i64,
        gen_id: Option<i64>,
        kind: NodeKind,
        call_id: Option<&str>,
        body: &str,
        meta: Option<Value>,
    ) -> Node {
        Node {
            id,
            session_uid: "s".to_owned(),
            parent_id: if id > 1 { Some(id - 1) } else { None },
            gen_id,
            kind,
            call_node_id: None,
            call_id: call_id.map(str::to_owned),
            body: body.to_owned(),
            meta,
            blobs: Vec::new(),
            created_ms: 0,
        }
    }

    #[test]
    fn projector_groups_generation_and_drops_opaque_of_truncated_generation() {
        let path = vec![
            node(1, None, NodeKind::User, None, "hi", None),
            node(2, Some(1), NodeKind::Reasoning, None, "think", None),
            node(
                3,
                Some(1),
                NodeKind::ToolCall,
                Some("c1"),
                "",
                Some(json!({ "tool": "read", "args": { "path": "a" }, "thought": "sig-call" })),
            ),
            node(
                4,
                None,
                NodeKind::ToolResult,
                Some("c1"),
                "A",
                Some(json!({ "is_error": false })),
            ),
            node(
                5,
                None,
                NodeKind::Override,
                None,
                "A edited",
                Some(json!({ "target": 4 })),
            ),
        ];
        let mut opaque = HashMap::new();
        opaque.insert(2, b"sig".to_vec());
        let sections = vec![("core".to_owned(), "be brief".to_owned())];
        let intact = project(&ProjectionInput {
            path: &path,
            opaque: &opaque,
            intact_gens: &[1],
            sections: &sections,
        });
        assert_eq!(
            intact,
            vec![
                Message::System {
                    text: "be brief".to_owned()
                },
                Message::User {
                    text: "hi".to_owned(),
                    steered: false
                },
                Message::Assistant {
                    reasoning: "think".to_owned(),
                    opaque: Some(b"sig".to_vec()),
                    text: String::new(),
                    tool_calls: vec![ToolCallReq {
                        call_id: "c1".to_owned(),
                        name: "read".to_owned(),
                        args: json!({ "path": "a" }),
                        thought: Some("sig-call".to_owned()),
                    }],
                },
                Message::ToolResult {
                    call_id: "c1".to_owned(),
                    content: "A edited".to_owned(),
                    is_error: false
                },
            ]
        );
        let truncated = project(&ProjectionInput {
            path: &path,
            opaque: &opaque,
            intact_gens: &[],
            sections: &[],
        });
        assert!(matches!(
            &truncated[1],
            Message::Assistant { opaque: None, .. }
        ));
    }
}
