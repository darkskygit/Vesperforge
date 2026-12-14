//! Clean-context review of a branch's workspace changes. A review reads only the diff, the rule
//! files and the workspace, never the conversation, and never writes the branch.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Lifecycle of one review.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewStatus {
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl ReviewStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "running" => Some(Self::Running),
            "completed" => Some(Self::Completed),
            "failed" => Some(Self::Failed),
            "cancelled" => Some(Self::Cancelled),
            _ => None,
        }
    }
}

/// How much a finding matters. An issue is a defect to fix. A suggestion is optional.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewSeverity {
    Issue,
    Suggestion,
}

impl ReviewSeverity {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Issue => "issue",
            Self::Suggestion => "suggestion",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "issue" => Some(Self::Issue),
            "suggestion" => Some(Self::Suggestion),
            _ => None,
        }
    }
}

/// What a person did with a finding. A dismissed finding can open again.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewFindingStatus {
    Open,
    Steered,
    Dismissed,
}

impl ReviewFindingStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Steered => "steered",
            Self::Dismissed => "dismissed",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "open" => Some(Self::Open),
            "steered" => Some(Self::Steered),
            "dismissed" => Some(Self::Dismissed),
            _ => None,
        }
    }
}

/// One finding of a review. `path` is relative to the workspace root, and a finding without
/// one is about the change as a whole. `file_diff_hash` is the hash of the file's diff the
/// review read, so a client drops the finding once `GitDiffView::file_hashes` holds another
/// hash for that path.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewFinding {
    pub id: String,
    pub severity: ReviewSeverity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_line: Option<u32>,
    pub body: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_diff_hash: Option<String>,
    pub status: ReviewFindingStatus,
}

/// The latest review of a branch with its findings in report order. `file_hashes` holds the
/// hash of each changed file's diff when the review started. `diff_truncated` says the review
/// read only part of some file's diff, so no findings is not a full pass.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewView {
    pub review_id: String,
    pub status: ReviewStatus,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub started_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_ms: Option<i64>,
    pub findings: Vec<ReviewFinding>,
    #[serde(default)]
    pub file_hashes: BTreeMap<String, String>,
    #[serde(default)]
    pub diff_truncated: bool,
}

/// Starts a review of the session's workspace changes against its base, the diff the session
/// shows. `focus` is an optional note on what to look at.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReviewRequest {
    #[serde(default)]
    pub focus: Option<String>,
}

/// Answer to a review start. With no changes no review runs: `empty_diff` is true and
/// `review_id` and `review` are absent.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewStarted {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_id: Option<String>,
    pub status: ReviewStatus,
    pub empty_diff: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review: Option<ReviewView>,
}

/// Sets the status of one finding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReviewFindingUpdate {
    pub status: ReviewFindingStatus,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn review_names_round_trip_through_their_wire_text() {
        for status in [
            ReviewStatus::Running,
            ReviewStatus::Completed,
            ReviewStatus::Failed,
            ReviewStatus::Cancelled,
        ] {
            assert_eq!(ReviewStatus::parse(status.as_str()), Some(status));
            assert_eq!(
                serde_json::to_value(status).ok(),
                Some(serde_json::json!(status.as_str()))
            );
        }
        for severity in [ReviewSeverity::Issue, ReviewSeverity::Suggestion] {
            assert_eq!(ReviewSeverity::parse(severity.as_str()), Some(severity));
        }
        for status in [
            ReviewFindingStatus::Open,
            ReviewFindingStatus::Steered,
            ReviewFindingStatus::Dismissed,
        ] {
            assert_eq!(ReviewFindingStatus::parse(status.as_str()), Some(status));
        }
        assert_eq!(ReviewSeverity::parse("p0"), None);
    }

    #[test]
    fn review_requests_reject_unknown_fields() {
        assert!(serde_json::from_str::<ReviewRequest>(r#"{"base":"HEAD"}"#).is_err());
        assert!(serde_json::from_str::<ReviewFindingUpdate>(r#"{"status":"open","x":1}"#).is_err());
        assert_eq!(
            serde_json::from_str::<ReviewRequest>("{}").ok(),
            Some(ReviewRequest::default())
        );
    }
}
