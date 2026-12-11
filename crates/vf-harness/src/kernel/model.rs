//! Transport independent model contract and the pure context projector.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;
use vf_harness_proto::tree::{BlobRef, Node, NodeKind};

use super::SessionKernel;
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
        /// Images attached to this message, in attachment order.
        images: Vec<ImagePart>,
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

/// One image a user attached, with the bytes read from the blob store.
#[derive(Clone, Debug, PartialEq)]
pub struct ImagePart {
    pub mime: String,
    pub data: Arc<[u8]>,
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
    /// Stable per session key that routes requests sharing a prefix to one provider cache.
    pub cache_key: Option<String>,
}

/// Volatile streaming output. It never touches the tree.
#[derive(Clone, Debug, PartialEq)]
pub enum Delta {
    Text(String),
    Reasoning(String),
}

/// Token accounting of one model call. Unknown counts stay `None`. The prompt size is
/// `input + cache_read + cache_write`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Usage {
    /// Prompt tokens neither read from nor written to the provider prompt cache.
    pub input: Option<u64>,
    pub output: Option<u64>,
    pub cache_read: Option<u64>,
    pub cache_write: Option<u64>,
    /// Reasoning tokens the provider reported, a part of the output it bills.
    pub reasoning: Option<u64>,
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

    /// Configured model identifier, when the backend has one before the first request.
    fn configured_model(&self) -> Option<&str> {
        None
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>>;
}

impl SessionKernel {
    pub(crate) fn configured_model(&self) -> Option<&str> {
        self.inner.model.configured_model()
    }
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
    /// Image bytes by content hash. A user image is sent only when its bytes are here.
    pub images: &'a HashMap<String, Arc<[u8]>>,
}

/// Index of the first path node after the last compaction node, or 0 without one. Images
/// before it stay out of requests, so the prefix cache keeps hitting.
fn compaction_start(path: &[Node]) -> usize {
    path.iter()
        .rposition(|n| n.kind == NodeKind::Compaction)
        .map_or(0, |i| i + 1)
}

fn is_image(blob: &BlobRef) -> bool {
    blob.mime.to_ascii_lowercase().starts_with("image/")
}

/// Image blobs a request must send: those on user nodes after the last compaction node.
pub fn live_images(path: &[Node]) -> impl Iterator<Item = &BlobRef> {
    path.get(compaction_start(path)..)
        .unwrap_or_default()
        .iter()
        .filter(|n| n.kind == NodeKind::User)
        .flat_map(|n| &n.blobs)
        .filter(|b| is_image(b))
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
    let latest_results: HashMap<i64, i64> = input
        .path
        .iter()
        .filter(|node| {
            matches!(
                node.kind,
                NodeKind::ToolResult | NodeKind::SkippedToolResult
            )
        })
        .filter_map(|node| Some((node.call_node_id?, node.id)))
        .collect();
    let live_start = compaction_start(input.path);
    let mut open_gen: Option<i64> = None;
    for (index, node) in input.path.iter().enumerate() {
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
                if node
                    .call_node_id
                    .is_some_and(|call| latest_results.get(&call) != Some(&node.id))
                {
                    continue;
                }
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
            NodeKind::User
            | NodeKind::Inject
            | NodeKind::Summary
            | NodeKind::Compaction
            | NodeKind::FileRollback => {
                open_gen = None;
                let steered = node
                    .meta
                    .as_ref()
                    .and_then(|m| m.get("steered"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let live = index >= live_start && node.kind == NodeKind::User;
                let images = node
                    .blobs
                    .iter()
                    .filter(|b| live && is_image(b))
                    .filter_map(|b| {
                        Some(ImagePart {
                            mime: b.mime.clone(),
                            data: input.images.get(&b.content_hash)?.clone(),
                        })
                    })
                    .collect();
                out.push(Message::User {
                    text: node.body.clone(),
                    steered,
                    images,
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
            images: &HashMap::new(),
        });
        assert_eq!(
            intact,
            vec![
                Message::System {
                    text: "be brief".to_owned()
                },
                Message::User {
                    text: "hi".to_owned(),
                    steered: false,
                    images: Vec::new(),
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
            images: &HashMap::new(),
        });
        assert!(matches!(
            &truncated[1],
            Message::Assistant { opaque: None, .. }
        ));
    }

    fn blob(hash: &str, mime: &str) -> BlobRef {
        BlobRef {
            slot: "attachment:0".to_owned(),
            recipe_hash: String::new(),
            content_hash: hash.to_owned(),
            mime: mime.to_owned(),
            byte_len: 1,
        }
    }

    #[test]
    fn images_ride_on_their_user_node_only_after_the_last_compaction() {
        // The same image before and after the compaction: only the later node carries it.
        let mut old = node(1, None, NodeKind::User, None, "old", None);
        old.blobs = vec![blob("a", "image/png")];
        let compaction = node(2, None, NodeKind::Compaction, None, "summary", None);
        let mut new = node(3, None, NodeKind::User, None, "new", None);
        new.blobs = vec![
            blob("a", "IMAGE/PNG"),
            blob("b", "image/jpeg"),
            blob("c", "application/pdf"),
        ];
        let path = vec![old, compaction, new];
        let live: Vec<&str> = live_images(&path)
            .map(|b| b.content_hash.as_str())
            .collect();
        assert_eq!(live, vec!["a", "b"]);
        let all: Vec<&str> = live_images(&path[..1])
            .map(|b| b.content_hash.as_str())
            .collect();
        assert_eq!(all, vec!["a"]);

        let png: Arc<[u8]> = Arc::from(b"png".as_slice());
        let jpg: Arc<[u8]> = Arc::from(b"jpg".as_slice());
        let images = HashMap::from([("a".to_owned(), png.clone()), ("b".to_owned(), jpg.clone())]);
        let messages = project(&ProjectionInput {
            path: &path,
            opaque: &HashMap::new(),
            intact_gens: &[],
            sections: &[],
            images: &images,
        });
        let user = |text: &str, images: Vec<ImagePart>| Message::User {
            text: text.to_owned(),
            steered: false,
            images,
        };
        assert_eq!(
            messages,
            vec![
                user("old", Vec::new()),
                user("summary", Vec::new()),
                user(
                    "new",
                    vec![
                        ImagePart {
                            mime: "IMAGE/PNG".to_owned(),
                            data: png,
                        },
                        ImagePart {
                            mime: "image/jpeg".to_owned(),
                            data: jpg,
                        },
                    ]
                ),
            ]
        );
    }
}
