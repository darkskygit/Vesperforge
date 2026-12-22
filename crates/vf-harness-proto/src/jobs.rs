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

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VfImageItem {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub request: serde_json::Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_blob: Option<String>,
    #[serde(default)]
    pub provenance: serde_json::Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display: Option<serde_json::Value>,
}

pub const MAX_IMAGE_DISPLAY_BYTES: usize = 1024;
/// Checked before submission, so a finished image always fits its stored metadata.
pub const MAX_IMAGE_PROVENANCE_BYTES: usize = 256 * 1024;
pub const MAX_IMAGE_RESULT_BYTES: usize = 256 * 1024;
/// Limits the serialized items of one task, with their JSON escapes. A service frame holds a full batch.
pub const MAX_IMAGE_BATCH_BYTES: usize = 4 * 1024 * 1024;

impl VfImageItem {
    /// Checks that optional pending display metadata is a JSON object within 1 KiB.
    pub fn display_valid(&self) -> bool {
        self.display.as_ref().is_none_or(|value| {
            value.is_object() && value.to_string().len() <= MAX_IMAGE_DISPLAY_BYTES
        })
    }
}

/// Work a plugin delegates to a configured host service.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "service")]
pub enum BackendTaskSpec {
    #[serde(rename = "vf.image")]
    VfImage {
        idempotency_key: String,
        endpoint_path: String,
        items: Vec<VfImageItem>,
        #[serde(skip_serializing_if = "Option::is_none")]
        summary_header: Option<String>,
    },
}

pub const IMAGE_JOBS_PATH: &str = "/vf/v1/image-jobs";

impl<'de> Deserialize<'de> for BackendTaskSpec {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(tag = "service", deny_unknown_fields)]
        enum Wire {
            #[serde(rename = "vf.image")]
            Image {
                idempotency_key: String,
                endpoint_path: String,
                items: Option<Vec<VfImageItem>>,
                request: Option<serde_json::Value>,
                summary_header: Option<String>,
            },
        }

        let Wire::Image { idempotency_key, endpoint_path, items, request, summary_header } =
            Wire::deserialize(deserializer)?;
        let items = match (items, request) {
            (Some(items), None) => items,
            // Installed workers and persisted jobs can still carry a single request.
            (None, Some(request)) => vec![VfImageItem {
                label: None, request, input_blob: None, provenance: serde_json::Value::Null, display: None,
            }],
            _ => return Err(serde::de::Error::custom("provide image items or a single request")),
        };
        Ok(Self::VfImage { idempotency_key, endpoint_path, items, summary_header })
    }
}

impl BackendTaskSpec {
    pub fn valid(&self) -> bool {
        let Self::VfImage { idempotency_key, endpoint_path, items, .. } = self;
        endpoint_path == IMAGE_JOBS_PATH
            && (1..=16).contains(&items.len())
            && items.iter().all(|item| item.request.is_object() && item.display_valid())
            && (1..=128).contains(&idempotency_key.len())
            && idempotency_key.bytes().all(|byte| byte.is_ascii_graphic() || byte == b' ')
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendProgress {
    pub stage: String,
    pub step: Option<u64>,
    pub total_steps: Option<u64>,
    pub queue_position: Option<u64>,
}


#[cfg(test)]
mod image_task_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn image_task_normalizes_legacy_work_and_checks_batch_size() {
        let mut wire = json!({
            "service": "vf.image", "endpoint_path": IMAGE_JOBS_PATH, "idempotency_key": "fixture",
            "request": {"prompt": "fixture"},
        });
        let old: BackendTaskSpec = serde_json::from_value(wire.clone()).unwrap();
        assert!(old.valid());
        assert_eq!(serde_json::to_value(&old).unwrap()["items"][0]["request"], wire["request"]);
        let item = json!({"label":"Cell","request":wire["request"],"provenance":{"cell":1}});
        wire.as_object_mut().unwrap().remove("request");
        for (count, valid) in [(0, false), (1, true), (16, true), (17, false)] {
            wire["items"] = json!(vec![item.clone(); count]);
            assert_eq!(serde_json::from_value::<BackendTaskSpec>(wire.clone()).unwrap().valid(), valid);
        }
        for (display, valid) in [
            (json!({"title": "Batch", "subtitle": "A"}), true),
            (json!([1, 2, 3]), false),
            (json!("plain"), false),
            (json!({"pad": "x".repeat(MAX_IMAGE_DISPLAY_BYTES)}), false),
        ] {
            wire["items"] = json!([{"request": {"prompt": "fixture"}, "display": display}]);
            assert_eq!(serde_json::from_value::<BackendTaskSpec>(wire.clone()).unwrap().valid(), valid);
        }
    }
}
