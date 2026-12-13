//! Team tools. The kernel commits them in the transaction of their receipt, so a tool body never
//! runs: the tool only states its arguments.

use serde_json::{Value, json};
use vf_harness_proto::tree::ExecClass;

use crate::ext::{BoxFuture, Tool, ToolCtx, ToolOutput, ToolSpec};

/// Plugin id of the team tools. The kernel commits a call of a tool it registers.
pub(crate) const TEAM_TOOLS: &str = "core.team";

/// Name of the tool a member sends a post with.
pub(crate) const SEND: &str = "send";

/// `send(to, body, reply_to?, needs_reply?)`: one post from a member of a team.
pub(crate) struct Send(ToolSpec);

impl Send {
    pub(crate) fn new() -> Self {
        Self(ToolSpec {
            name: SEND.to_owned(),
            description: "Send a message. `to` is `user` for the person, `everyone` for every \
                other member of your team, `lead`, the session id of one member, or the session \
                id of the lead of another team. Members only see what is sent to them."
                .to_owned(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "to": { "type": "string" },
                    "body": { "type": "string" },
                    "reply_to": { "type": "integer" },
                    "needs_reply": { "type": "boolean" }
                },
                "required": ["to", "body"],
                "additionalProperties": false
            }),
            class: ExecClass::Plugin,
        })
    }
}

/// The arguments of one `send` call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SendArgs {
    pub to: String,
    pub body: String,
    pub reply_to: Option<i64>,
    pub needs_reply: bool,
}

impl SendArgs {
    pub(crate) fn parse(args: &Value) -> Result<Self, String> {
        let text = |field: &str| {
            args.get(field)
                .and_then(Value::as_str)
                .filter(|text| !text.trim().is_empty())
                .map(str::to_owned)
                .ok_or_else(|| format!("`{field}` must be a non-empty string"))
        };
        if args.as_object().is_none_or(|fields| {
            fields
                .keys()
                .any(|key| !matches!(key.as_str(), "to" | "body" | "reply_to" | "needs_reply"))
        }) {
            return Err("send takes only `to`, `body`, `reply_to` and `needs_reply`".to_owned());
        }
        let reply_to = match args.get("reply_to") {
            None | Some(Value::Null) => None,
            Some(value) => Some(
                value
                    .as_i64()
                    .ok_or_else(|| "`reply_to` must be a message id".to_owned())?,
            ),
        };
        let needs_reply = match args.get("needs_reply") {
            None | Some(Value::Null) => false,
            Some(value) => value
                .as_bool()
                .ok_or_else(|| "`needs_reply` must be a boolean".to_owned())?,
        };
        Ok(Self {
            to: text("to")?,
            body: text("body")?,
            reply_to,
            needs_reply,
        })
    }
}

impl Tool for Send {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn freeze_args(&self, args: Value) -> Result<Value, String> {
        let args = SendArgs::parse(&args)?;
        Ok(json!({
            "to": args.to,
            "body": args.body,
            "reply_to": args.reply_to,
            "needs_reply": args.needs_reply,
        }))
    }

    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::error("send is committed by the kernel") })
    }
}

/// Name of the tool the lead starts a member with.
pub(crate) const START_MEMBER: &str = "start_member";

/// `start_member(name, brief, copy?)`: a new member of the lead's team, with its first post.
pub(crate) struct StartMember(ToolSpec);

impl StartMember {
    pub(crate) fn new() -> Self {
        Self(ToolSpec {
            name: START_MEMBER.to_owned(),
            description: "Start a new member of your team. `name` names it in the team and \
                `brief` is the first message it gets: it starts with nothing else, so say what to \
                do and how to report. Set `copy` to true to give the member its own copy of the \
                shared workspace. The result holds the member's session id for `send`."
                .to_owned(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "brief": { "type": "string" },
                    "copy": { "type": "boolean" }
                },
                "required": ["name", "brief"],
                "additionalProperties": false
            }),
            class: ExecClass::Plugin,
        })
    }
}

/// The arguments of one `start_member` call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StartArgs {
    pub name: String,
    pub brief: String,
    pub copy: bool,
}

impl StartArgs {
    pub(crate) fn parse(args: &Value) -> Result<Self, String> {
        let text = |field: &str| {
            args.get(field)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| format!("`{field}` must be a non-empty string"))
        };
        if args.as_object().is_none_or(|fields| {
            fields
                .keys()
                .any(|key| !matches!(key.as_str(), "name" | "brief" | "copy"))
        }) {
            return Err("start_member takes only `name`, `brief` and `copy`".to_owned());
        }
        let copy = match args.get("copy") {
            None | Some(Value::Null) => false,
            Some(value) => value
                .as_bool()
                .ok_or_else(|| "`copy` must be a boolean".to_owned())?,
        };
        Ok(Self {
            name: text("name")?,
            brief: text("brief")?,
            copy,
        })
    }
}

impl Tool for StartMember {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn freeze_args(&self, args: Value) -> Result<Value, String> {
        let args = StartArgs::parse(&args)?;
        Ok(json!({ "name": args.name, "brief": args.brief, "copy": args.copy }))
    }

    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::error("start_member is committed by the kernel") })
    }
}

/// Name of the tool a member ends its turn with until a reply comes.
pub(crate) const WAIT_FOR: &str = "wait_for";

/// `wait_for(message)`: end this turn until a reply to one of your own messages arrives.
pub(crate) struct WaitFor(ToolSpec);

impl WaitFor {
    pub(crate) fn new() -> Self {
        Self(ToolSpec {
            name: WAIT_FOR.to_owned(),
            description: "End your turn until a reply comes to `message`, a message you sent \
                with `needs_reply`. Your next turn starts when a message reaches you."
                .to_owned(),
            parameters: json!({
                "type": "object",
                "properties": { "message": { "type": "integer" } },
                "required": ["message"],
                "additionalProperties": false
            }),
            class: ExecClass::Plugin,
        })
    }
}

/// The message one `wait_for` call waits on.
pub(crate) fn parse_wait(args: &Value) -> Result<i64, String> {
    match args.as_object() {
        Some(fields) if fields.len() == 1 => fields
            .get("message")
            .and_then(Value::as_i64)
            .ok_or_else(|| "`message` must be a message id".to_owned()),
        _ => Err("wait_for takes only `message`".to_owned()),
    }
}

impl Tool for WaitFor {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn freeze_args(&self, args: Value) -> Result<Value, String> {
        Ok(json!({ "message": parse_wait(&args)? }))
    }

    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::error("wait_for is committed by the kernel") })
    }
}
