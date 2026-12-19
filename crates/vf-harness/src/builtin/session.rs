//! Session tools. The kernel commits them in the transaction of their receipt.

use serde_json::{Value, json};
use vf_harness_proto::tree::ExecClass;

use crate::ext::{BoxFuture, Tool, ToolCtx, ToolOutput, ToolSpec};

/// Plugin id of the session tools.
pub(crate) const SESSION_TOOLS: &str = "core.session";

/// Name of the tool that names the calling session.
pub(crate) const SET_TITLE: &str = "set_title";
/// Name of the tool that lists chat sessions.
pub(crate) const SESSION_LIST: &str = "session_list";
/// Name of the tool that reads recent turns or team posts from another session.
pub(crate) const SESSION_READ: &str = "session_read";

/// `set_title(title)`: the name the session shows in the list.
pub(crate) struct SetTitle(ToolSpec);

impl SetTitle {
    pub(crate) fn new() -> Self {
        Self(ToolSpec {
            name: SET_TITLE.to_owned(),
            description: "Name this session in the session list with a short title. A title the \
                person set stays."
                .to_owned(),
            parameters: json!({
                "type": "object",
                "properties": { "title": { "type": "string" } },
                "required": ["title"],
                "additionalProperties": false
            }),
            // It reads and writes nothing outside the session's own name, so it never asks.
            class: ExecClass::Read,
        })
    }
}

/// The title of one `set_title` call.
pub(crate) fn parse_title(args: &Value) -> Result<String, String> {
    match args.as_object() {
        Some(fields) if fields.len() == 1 => fields
            .get("title")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| "`title` must be a string".to_owned()),
        _ => Err("set_title takes only `title`".to_owned()),
    }
}

impl Tool for SetTitle {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn freeze_args(&self, args: Value) -> Result<Value, String> {
        Ok(json!({ "title": parse_title(&args)? }))
    }

    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::error("set_title is committed by the kernel") })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum SessionListStatus {
    #[default]
    Active,
    Archived,
    All,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SessionListArgs {
    pub status: SessionListStatus,
    pub workspace: Option<String>,
    pub limit: usize,
    pub after: Option<String>,
}

impl SessionListArgs {
    pub(crate) fn parse(args: &Value) -> Result<Self, String> {
        let Some(fields) = args.as_object() else {
            return Err("session_list expects an object".to_owned());
        };
        for key in fields.keys() {
            if !matches!(key.as_str(), "status" | "workspace" | "limit" | "after") {
                return Err(format!("unknown session_list field `{key}`"));
            }
        }
        let status = match fields.get("status") {
            None | Some(Value::Null) => SessionListStatus::Active,
            Some(value) => match value.as_str() {
                Some("active") => SessionListStatus::Active,
                Some("archived") => SessionListStatus::Archived,
                Some("all") => SessionListStatus::All,
                _ => return Err("`status` must be \"active\", \"archived\", or \"all\"".to_owned()),
            },
        };
        let workspace = match fields.get("workspace") {
            None | Some(Value::Null) => None,
            Some(value) => {
                let raw = value
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "`workspace` must be a non-empty string".to_owned())?;
                Some(raw.to_owned())
            }
        };
        let limit = match fields.get("limit") {
            None | Some(Value::Null) => 50,
            Some(value) => {
                let n = value
                    .as_u64()
                    .ok_or_else(|| "`limit` must be an integer between 1 and 100".to_owned())?;
                if !(1..=100).contains(&n) {
                    return Err("`limit` must be between 1 and 100".to_owned());
                }
                n as usize
            }
        };
        let after = match fields.get("after") {
            None | Some(Value::Null) => None,
            Some(value) => {
                let raw = value
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "`after` must be a non-empty string".to_owned())?;
                Some(raw.to_owned())
            }
        };
        Ok(Self {
            status,
            workspace,
            limit,
            after,
        })
    }
}

pub(crate) struct SessionList(ToolSpec);

impl SessionList {
    pub(crate) fn new() -> Self {
        Self(ToolSpec {
            name: SESSION_LIST.to_owned(),
            description: "List chats (single-agent and team sessions) with their total count, status, title, workspace and activity. Use this when asked how many chats exist or to find a chat.".to_owned(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "status": { "type": "string", "enum": ["active", "archived", "all"] },
                    "workspace": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100 },
                    "after": { "type": "string" }
                },
                "additionalProperties": false
            }),
            class: ExecClass::Read,
        })
    }
}

impl Tool for SessionList {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn freeze_args(&self, args: Value) -> Result<Value, String> {
        let parsed = SessionListArgs::parse(&args)?;
        let status = match parsed.status {
            SessionListStatus::Active => "active",
            SessionListStatus::Archived => "archived",
            SessionListStatus::All => "all",
        };
        let mut out = serde_json::Map::new();
        out.insert("status".to_owned(), json!(status));
        out.insert("limit".to_owned(), json!(parsed.limit));
        if let Some(workspace) = parsed.workspace {
            out.insert("workspace".to_owned(), json!(workspace));
        }
        if let Some(after) = parsed.after {
            out.insert("after".to_owned(), json!(after));
        }
        Ok(Value::Object(out))
    }

    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::error("session_list is handled by the kernel") })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SessionReadArgs {
    pub session: String,
    pub limit: usize,
    pub include_tools: bool,
}

impl SessionReadArgs {
    pub(crate) fn parse(args: &Value) -> Result<Self, String> {
        let Some(fields) = args.as_object() else {
            return Err("session_read expects an object".to_owned());
        };
        for key in fields.keys() {
            if !matches!(key.as_str(), "session" | "limit" | "include_tools") {
                return Err(format!("unknown session_read field `{key}`"));
            }
        }
        let session = fields
            .get("session")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "`session` must be a non-empty string".to_owned())?
            .to_owned();
        let limit = match fields.get("limit") {
            None | Some(Value::Null) => 10,
            Some(value) => {
                let n = value
                    .as_u64()
                    .ok_or_else(|| "`limit` must be an integer between 1 and 30".to_owned())?;
                if !(1..=30).contains(&n) {
                    return Err("`limit` must be between 1 and 30".to_owned());
                }
                n as usize
            }
        };
        let include_tools = match fields.get("include_tools") {
            None | Some(Value::Null) => false,
            Some(value) => value
                .as_bool()
                .ok_or_else(|| "`include_tools` must be a boolean".to_owned())?,
        };
        Ok(Self {
            session,
            limit,
            include_tools,
        })
    }
}

pub(crate) struct SessionRead(ToolSpec);

impl SessionRead {
    pub(crate) fn new() -> Self {
        Self(ToolSpec {
            name: SESSION_READ.to_owned(),
            description: "Read recent turns or team posts from another chat session by its session uid.".to_owned(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "session": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 30 },
                    "include_tools": { "type": "boolean" }
                },
                "required": ["session"],
                "additionalProperties": false
            }),
            class: ExecClass::Read,
        })
    }
}

impl Tool for SessionRead {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn freeze_args(&self, args: Value) -> Result<Value, String> {
        let parsed = SessionReadArgs::parse(&args)?;
        Ok(json!({
            "session": parsed.session,
            "limit": parsed.limit,
            "include_tools": parsed.include_tools,
        }))
    }

    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::error("session_read is handled by the kernel") })
    }
}
