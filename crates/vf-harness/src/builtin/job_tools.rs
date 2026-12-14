//! Built-in managed background job tools (`job_start`, `job_wait`, `job_stop`).

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vf_harness_proto::tree::ExecClass;

use crate::ext::{BoxFuture, Tool, ToolCtx, ToolOutput, ToolSpec};

pub const JOB_TOOLS: &str = "core.jobs";
pub const JOB_START: &str = "job_start";
pub const JOB_WAIT: &str = "job_wait";
pub const JOB_STOP: &str = "job_stop";

/// Maximum byte length of a `job_start` shell command.
pub const MAX_JOB_COMMAND_BYTES: usize = 32 * 1024;
/// Default `job_wait` timeout when omitted.
pub const DEFAULT_WAIT_TIMEOUT_MS: u64 = 30_000;
/// Lower bound of `job_wait` timeout.
pub const MIN_WAIT_TIMEOUT_MS: u64 = 1;
/// Upper bound of `job_wait` timeout.
pub const MAX_WAIT_TIMEOUT_MS: u64 = 120_000;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobStartArgs {
    pub command: String,
}

impl JobStartArgs {
    pub fn parse(args: &Value) -> Result<Self, String> {
        let parsed: Self =
            serde_json::from_value(args.clone()).map_err(|err| format!("invalid job_start args: {err}"))?;
        if parsed.command.trim().is_empty() {
            return Err("command must not be empty".to_owned());
        }
        if parsed.command.len() > MAX_JOB_COMMAND_BYTES {
            return Err(format!(
                "command exceeds {MAX_JOB_COMMAND_BYTES} byte limit"
            ));
        }
        Ok(parsed)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobWaitArgs {
    pub job_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub until_output: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

impl JobWaitArgs {
    pub fn parse(args: &Value) -> Result<Self, String> {
        let mut parsed: Self =
            serde_json::from_value(args.clone()).map_err(|err| format!("invalid job_wait args: {err}"))?;
        if parsed.job_id.trim().is_empty() {
            return Err("job_id must not be empty".to_owned());
        }
        parsed.job_id = parsed.job_id.trim().to_owned();
        if let Some(pattern) = &parsed.until_output
            && pattern.is_empty()
        {
            parsed.until_output = None;
        }
        Ok(parsed)
    }

    pub fn effective_timeout_ms(&self) -> u64 {
        self.timeout_ms
            .unwrap_or(DEFAULT_WAIT_TIMEOUT_MS)
            .clamp(MIN_WAIT_TIMEOUT_MS, MAX_WAIT_TIMEOUT_MS)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobStopArgs {
    pub job_id: String,
}

impl JobStopArgs {
    pub fn parse(args: &Value) -> Result<Self, String> {
        let mut parsed: Self =
            serde_json::from_value(args.clone()).map_err(|err| format!("invalid job_stop args: {err}"))?;
        if parsed.job_id.trim().is_empty() {
            return Err("job_id must not be empty".to_owned());
        }
        parsed.job_id = parsed.job_id.trim().to_owned();
        Ok(parsed)
    }
}

pub(crate) const JOB_LIST: &str = "job_list";

pub(crate) struct JobList(ToolSpec);

impl JobList {
    pub(crate) fn new() -> Self {
        Self(ToolSpec {
            name: JOB_LIST.to_owned(),
            description: "List managed background jobs from this session.".to_owned(),
            parameters: json!({"type": "object", "properties": {}, "additionalProperties": false}),
            class: ExecClass::Read,
        })
    }
}

impl Tool for JobList {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn freeze_args(&self, args: Value) -> Result<Value, String> {
        if args.as_object().is_some_and(serde_json::Map::is_empty) {
            Ok(args)
        } else {
            Err("job_list takes no arguments".to_owned())
        }
    }

    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::error("job_list runs through the session kernel") })
    }
}

pub(crate) struct JobStart(ToolSpec);
pub(crate) struct JobWait(ToolSpec);
pub(crate) struct JobStop(ToolSpec);

impl JobStart {
    pub(crate) fn new() -> Self {
        Self(ToolSpec {
            name: JOB_START.to_owned(),
            description: "Start a managed background shell command in the session workspace and return its job_id immediately.".to_owned(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "Shell command to run in the background." }
                },
                "required": ["command"],
                "additionalProperties": false
            }),
            class: ExecClass::Shell,
        })
    }
}

impl JobWait {
    pub(crate) fn new() -> Self {
        Self(ToolSpec {
            name: JOB_WAIT.to_owned(),
            description: "Wait for a managed background job to emit matching output, exit, or reach timeout_ms.".to_owned(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "job_id": { "type": "string", "description": "Identifier returned by job_start." },
                    "until_output": { "type": "string", "description": "Optional substring to wait for in job output." },
                    "timeout_ms": { "type": "integer", "description": "Wait timeout in milliseconds (clamped to 1..=120000, default 30000)." }
                },
                "required": ["job_id"],
                "additionalProperties": false
            }),
            class: ExecClass::Shell,
        })
    }
}

impl JobStop {
    pub(crate) fn new() -> Self {
        Self(ToolSpec {
            name: JOB_STOP.to_owned(),
            description: "Stop a managed background job and its process group.".to_owned(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "job_id": { "type": "string", "description": "Identifier returned by job_start." }
                },
                "required": ["job_id"],
                "additionalProperties": false
            }),
            class: ExecClass::Shell,
        })
    }
}

impl Tool for JobStart {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn freeze_args(&self, args: Value) -> Result<Value, String> {
        let parsed = JobStartArgs::parse(&args)?;
        serde_json::to_value(parsed).map_err(|err| err.to_string())
    }

    fn call<'a>(&'a self, _args: Value, _ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::error("job_start runs through the session kernel") })
    }
}

impl Tool for JobWait {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn freeze_args(&self, args: Value) -> Result<Value, String> {
        let parsed = JobWaitArgs::parse(&args)?;
        serde_json::to_value(parsed).map_err(|err| err.to_string())
    }

    fn call<'a>(&'a self, _args: Value, _ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::error("job_wait runs through the session kernel") })
    }
}

impl Tool for JobStop {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn freeze_args(&self, args: Value) -> Result<Value, String> {
        let parsed = JobStopArgs::parse(&args)?;
        serde_json::to_value(parsed).map_err(|err| err.to_string())
    }

    fn call<'a>(&'a self, _args: Value, _ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::error("job_stop runs through the session kernel") })
    }
}
