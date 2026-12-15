//! Managed background job types shared by the kernel and its clients.

use serde::{Deserialize, Serialize};

/// Lifecycle state of a managed background job.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum JobStatus {
    Running,
    Exited {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_code: Option<i32>,
    },
    Stopped,
    Lost,
}

impl JobStatus {
    /// Returns the stored status name for SQLite.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Exited { .. } => "exited",
            Self::Stopped => "stopped",
            Self::Lost => "lost",
        }
    }

    /// Returns the recorded process exit code when the job exited on its own.
    pub const fn exit_code(self) -> Option<i32> {
        match self {
            Self::Exited { exit_code } => exit_code,
            Self::Running | Self::Stopped | Self::Lost => None,
        }
    }

    /// Reconstructs a status from SQLite columns.
    pub fn from_stored(status: &str, exit_code: Option<i32>) -> Option<Self> {
        match status {
            "running" => Some(Self::Running),
            "exited" => Some(Self::Exited { exit_code }),
            "stopped" => Some(Self::Stopped),
            "lost" => Some(Self::Lost),
            _ => None,
        }
    }
}

/// Snapshot view of a managed background job.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobView {
    pub job_id: String,
    pub branch_id: String,
    pub call_node_id: i64,
    pub command: String,
    pub status: JobStatus,
    pub started_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_ms: Option<i64>,
    #[serde(default)]
    pub tail_lines: Vec<String>,
}

/// Metadata attached to a user node created when a background job exits on its own.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobWakeMeta {
    pub job_id: String,
    pub call_node_id: i64,
    pub command: String,
    pub reason: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_types_roundtrip_json() -> Result<(), serde_json::Error> {
        let view = JobView {
            job_id: "job_1".to_owned(),
            branch_id: "main".to_owned(),
            call_node_id: 42,
            command: "cargo watch".to_owned(),
            status: JobStatus::Exited { exit_code: Some(1) },
            started_ms: 1000,
            ended_ms: Some(2000),
            tail_lines: vec!["line 1".to_owned(), "line 2".to_owned()],
        };
        let wire = serde_json::to_string(&view)?;
        let back: JobView = serde_json::from_str(&wire)?;
        assert_eq!(back, view);

        for status in [
            JobStatus::Running,
            JobStatus::Exited { exit_code: Some(0) },
            JobStatus::Exited { exit_code: None },
            JobStatus::Stopped,
            JobStatus::Lost,
        ] {
            assert_eq!(
                JobStatus::from_stored(status.as_str(), status.exit_code()),
                Some(status)
            );
        }

        let wake = JobWakeMeta {
            job_id: "job_1".to_owned(),
            call_node_id: 42,
            command: "cargo watch".to_owned(),
            reason: "exited 1".to_owned(),
        };
        let wake_back: JobWakeMeta = serde_json::from_str(&serde_json::to_string(&wake)?)?;
        assert_eq!(wake_back, wake);
        Ok(())
    }
}

/// Work a plugin delegates to a configured host service.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "service", rename_all = "snake_case", deny_unknown_fields)]
pub enum BackendTaskSpec {
    #[serde(rename = "vf.image")]
    VfImage {
        idempotency_key: String,
        endpoint_path: String,
        request: serde_json::Value,
    },
}

pub const IMAGE_JOBS_PATH: &str = "/vf/v1/image-jobs";

impl BackendTaskSpec {
    pub fn valid(&self) -> bool {
        let Self::VfImage { idempotency_key, endpoint_path, request } = self;
        endpoint_path == IMAGE_JOBS_PATH && request.is_object() &&
            (1..=128).contains(&idempotency_key.len()) &&
            idempotency_key.bytes().all(|byte| byte.is_ascii_graphic() || byte == b' ')
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendProgress {
    pub stage: String,
    pub step: Option<u64>,
    pub total_steps: Option<u64>,
    pub queue_position: Option<u64>,
}
