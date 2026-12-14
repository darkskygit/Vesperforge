//! Cross-session search request and results.

use serde::{Deserialize, Serialize};

use crate::tree::NodeKind;

/// Query string of `GET /v1/search`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchQuery {
    #[serde(default)]
    pub q: String,
    /// 1..=50, default 20.
    #[serde(default)]
    pub limit: Option<usize>,
    /// Only hits of this session uid.
    #[serde(default)]
    pub session: Option<String>,
    /// Default true.
    #[serde(default)]
    pub include_archived: Option<bool>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchHitKind {
    SessionTitle,
    Node,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchHitView {
    pub kind: SearchHitKind,
    pub session_uid: String,
    pub session_title: String,
    pub workspace: String,
    pub archived: bool,
    /// Branch to open: the active branch for a title hit, a branch whose path holds the node for
    /// a node hit.
    pub branch_id: String,
    pub branch_name: String,
    /// The node of a `SearchHitKind::Node` hit, so a client can scroll to it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_kind: Option<NodeKind>,
    pub updated_ms: i64,
    pub score: f32,
    /// One line excerpt of at most 160 characters.
    pub snippet: String,
    /// Sorted, disjoint UTF-8 `[start_byte, end_byte]` spans inside `snippet`.
    pub highlights: Vec<[u32; 2]>,
    /// Up to three lines around the first match, with their line breaks, of at most 280
    /// characters.
    pub preview: String,
    /// Sorted, disjoint UTF-8 `[start_byte, end_byte]` spans inside `preview`.
    pub preview_highlights: Vec<[u32; 2]>,
}

/// Whether the index holds every committed row.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchIndexStatus {
    #[default]
    Ready,
    /// The index is being rebuilt. Hits come from the rows indexed so far.
    Indexing,
    /// The index could not read new rows. Hits may miss recent text.
    Unavailable,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SearchResponse {
    pub status: SearchIndexStatus,
    pub total: usize,
    pub hits: Vec<SearchHitView>,
}
