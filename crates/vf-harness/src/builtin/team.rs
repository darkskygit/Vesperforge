//! Team tools declare their arguments and the kernel handles their execution.

use std::num::NonZeroUsize;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vf_harness_proto::models::ModelSelection;
use vf_harness_proto::team::TeamQuestionOption;
use vf_harness_proto::tree::ExecClass;

use crate::ext::{BoxFuture, Tool, ToolCtx, ToolOutput, ToolSpec};

/// Plugin id of the team tools handled by the kernel.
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
                other member of your team, `lead`, the name or session id of one member, or the session \
                id of the lead of another team. Members only see what is sent to them. Sending to an \
                idle member starts its next turn on its existing history and workspace."
                .to_owned(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "to": { "type": "string" },
                    "body": { "type": "string" },
                    "reply_to": { "type": "integer" },
                    "needs_reply": { "type": "boolean" },
                    "options": { "type": "array", "items": {
                        "type": "object",
                        "properties": { "id": { "type": "string" }, "label": { "type": "string" }, "detail": { "type": "string" } },
                        "required": ["id", "label"], "additionalProperties": false
                    } },
                    "multiple": { "type": "boolean" },
                    "allow_custom": { "type": "boolean" }
                },
                "required": ["to", "body"],
                "additionalProperties": false
            }),
            class: ExecClass::Plugin,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PostDetails {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<TeamQuestionOption>,
    #[serde(default)]
    pub multiple: bool,
    #[serde(default)]
    pub allow_custom: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub selected_ids: Vec<String>,
}

/// The arguments of one `send` call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SendArgs {
    pub to: String,
    pub body: String,
    pub reply_to: Option<i64>,
    pub needs_reply: bool,
    pub details: PostDetails,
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
            fields.keys().any(|key| {
                !matches!(
                    key.as_str(),
                    "to" | "body"
                        | "reply_to"
                        | "needs_reply"
                        | "options"
                        | "multiple"
                        | "allow_custom"
                )
            })
        }) {
            return Err(
                "send takes only `to`, `body`, `reply_to` `needs_reply` and `options`".to_owned(),
            );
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
        let details: PostDetails = serde_json::from_value(args.clone())
            .map_err(|err| format!("invalid question options: {err}"))?;
        let to = text("to")?;
        let to = match to.to_ascii_lowercase().as_str() {
            "user" => "user".to_owned(),
            "lead" => "lead".to_owned(),
            "everyone" => "everyone".to_owned(),
            _ => to,
        };
        let mut ids = std::collections::HashSet::new();
        if (details.multiple || details.allow_custom) && details.options.is_empty() {
            return Err("multiple or allow_custom requires question options".into());
        }
        if !details.options.is_empty()
            && (to != "user"
                || !needs_reply
                || details.options.iter().any(|option| {
                    option.label.trim().is_empty()
                        || option.id.trim().is_empty()
                        || !ids.insert(&option.id)
                }))
        {
            return Err(
                "options require unique ids, non-empty labels and a question to the user".into(),
            );
        }
        Ok(Self {
            to,
            body: text("body")?,
            reply_to,
            needs_reply,
            details,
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
            "options": args.details.options,
            "multiple": args.details.multiple,
            "allow_custom": args.details.allow_custom,
        }))
    }

    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::error("send is committed by the kernel") })
    }
}

/// Name of the tool the lead starts a member with.
pub(crate) const START_MEMBER: &str = "start_member";

/// Starts one or several members with independent roles, briefs and workspace copies.
pub(crate) struct StartMember(ToolSpec);

impl StartMember {
    pub(crate) fn new() -> Self {
        let member = json!({
            "type": "object",
            "properties": {
                "name": { "type": "string" },
                "brief": { "type": "string" },
                "copy": { "type": "boolean" },
                "role": { "type": "string" },
                "selection": {
                    "type": "object",
                    "properties": {
                        "model": { "type": "string" },
                        "effort": { "type": "string" }
                    },
                    "required": ["model"],
                    "additionalProperties": false
                }
            },
            "required": ["name", "brief"],
            "additionalProperties": false
        });
        Self(ToolSpec {
            name: START_MEMBER.to_owned(),
            description: "Start one member or a batch in `members`. Each starts with its own                 brief. Set `role` to its responsibilities and `copy` to true for an isolated                 workspace. Members inherit your model and effort unless `selection` is set."
                .to_owned(),
            parameters: json!({
                "type": "object",
                "oneOf": [member, {
                    "type": "object",
                    "properties": { "members": { "type": "array", "items": member, "minItems": 1 } },
                    "required": ["members"],
                    "additionalProperties": false
                }]
            }),
            class: ExecClass::Plugin,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StartArgs {
    pub name: String,
    pub brief: String,
    #[serde(default)]
    pub copy: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<ModelSelection>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StartBatch {
    pub members: Vec<StartArgs>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub(crate) enum StartRequest {
    Single(StartArgs),
    Batch(StartBatch),
}

impl StartRequest {
    pub(crate) fn members(&self) -> &[StartArgs] {
        match self {
            Self::Single(args) => std::slice::from_ref(args),
            Self::Batch(batch) => &batch.members,
        }
    }

    pub(crate) fn parse(args: &Value) -> Result<Self, String> {
        let mut request: Self = serde_json::from_value(args.clone())
            .map_err(|err| format!("invalid member arguments: {err}"))?;
        let members = match &mut request {
            Self::Single(args) => std::slice::from_mut(args),
            Self::Batch(batch) => batch.members.as_mut_slice(),
        };
        if members.is_empty() {
            return Err("members must contain at least one member".into());
        }
        for member in members {
            member.name = member
                .name
                .split_whitespace()
                .collect::<Vec<_>>()
                .join("-")
                .to_ascii_lowercase();
            if member.name.is_empty()
                || !member
                    .name
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"-_".contains(&c))
                || matches!(member.name.as_str(), "lead" | "user" | "everyone")
                || uuid::Uuid::parse_str(&member.name).is_ok()
            {
                return Err("member name must be a unique name made of letters, digits, dashes or underscores".into());
            }
            member.brief = member.brief.trim().to_owned();
            if member.brief.is_empty() {
                return Err("member brief must not be empty".into());
            }
            member.role = member
                .role
                .take()
                .map(|role| role.trim().to_owned())
                .filter(|role| !role.is_empty());
        }
        Ok(request)
    }
}

impl Tool for StartMember {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn freeze_args(&self, args: Value) -> Result<Value, String> {
        let args = StartRequest::parse(&args)?;
        serde_json::to_value(args).map_err(|err| err.to_string())
    }

    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::error("start_member is committed by the kernel") })
    }
}

pub(crate) const RETIRE_MEMBER: &str = "retire_member";

pub(crate) struct RetireMember(ToolSpec);

impl RetireMember {
    pub(crate) fn new() -> Self {
        Self(ToolSpec {
            name: RETIRE_MEMBER.to_owned(),
            description: "Retire a member by name or session id. With apply_first its patch is applied first and \
                a member that still works is not stopped. Without apply_first its run stops and its work \
                is discarded. Its history stays available."
                .to_owned(),
            parameters: json!({
                "type": "object",
                "properties": { "member": { "type": "string" }, "apply_first": {
                        "type": "boolean",
                        "description": "Set to true to apply the member's patch before retiring, or false to discard it"
                } },
                "required": ["member"],
                "additionalProperties": false
            }),
            class: ExecClass::Plugin,
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RetireArgs {
    pub member: String,
    #[serde(default)]
    pub apply_first: bool,
}

pub(crate) fn parse_retire(args: &Value) -> Result<RetireArgs, String> {
    let mut parsed: RetireArgs =
        serde_json::from_value(args.clone()).map_err(|err| err.to_string())?;
    parsed.member = parsed.member.trim().to_owned();
    if parsed.member.is_empty() {
        return Err("retire_member requires a member name or session id".to_owned());
    }
    Ok(parsed)
}

impl Tool for RetireMember {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn freeze_args(&self, args: Value) -> Result<Value, String> {
        serde_json::to_value(parse_retire(&args)?).map_err(|err| err.to_string())
    }

    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::error("retire_member is committed by the kernel") })
    }
}

pub(crate) const MEMBER_DIFF: &str = "member_diff";

pub(crate) struct MemberDiff(ToolSpec);

impl MemberDiff {
    pub(crate) fn new() -> Self {
        Self(ToolSpec {
            name: MEMBER_DIFF.into(),
            description: "Review a member's patch and check whether it can be merged.".into(),
            parameters: json!({
                "type": "object", "required": ["member"], "additionalProperties": false,
                "properties": {
                    "member": { "type": "string", "description": "Member name or session id" },
                    "path": { "type": "string", "description": "Workspace-relative file or directory" },
                    "offset": { "type": "integer", "minimum": 1 },
                    "limit": { "type": "integer", "minimum": 1 }
                }
            }),
            class: ExecClass::Read,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MemberDiffArgs {
    pub member: String,
    pub path: Option<std::path::PathBuf>,
    pub offset: Option<NonZeroUsize>,
    pub limit: Option<NonZeroUsize>,
}

impl Tool for MemberDiff {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::error("member_diff is handled by the kernel") })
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
                with `needs_reply` or the brief `start_member` returned. Your next turn starts when \
                a message reaches you."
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

pub(crate) const HANDOFF_MEMBER: &str = "handoff_member";
pub(crate) struct HandoffMember(ToolSpec);

impl HandoffMember {
    pub(crate) fn new() -> Self {
        Self(ToolSpec {
            name: HANDOFF_MEMBER.to_owned(),
            description: "Hand off an idle member that is not retired without losing its session or workspace copy. Optionally switch its model with `selection`, pass `note` to preserve key facts in the handoff checkpoint, and pass `prompt` to wake and continue the member immediately.".to_owned(),
            parameters: json!({
                "type": "object", "required": ["member"], "additionalProperties": false,
                "properties": {
                    "member": { "type": "string", "description": "Name or session id of an idle member that is not retired" },
                    "prompt": { "type": "string", "description": "Optional follow-up instruction to wake and continue the member after handoff" },
                    "selection": { "type": "object", "required": ["model"], "additionalProperties": false,
                        "properties": { "model": { "type": "string" }, "effort": { "type": "string" } } },
                    "note": { "type": "string", "description": "Optional lead guidance or facts to preserve in the handoff checkpoint" },
                    "needs_reply": { "type": "boolean", "description": "Whether the follow-up prompt expects a reply (defaults to true when prompt is set)" }
                }
            }),
            class: ExecClass::Plugin,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct HandoffMemberArgs {
    pub member: String,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub selection: Option<ModelSelection>,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub needs_reply: Option<bool>,
}

pub(crate) fn parse_handoff_member(args: &Value) -> Result<HandoffMemberArgs, String> {
    let mut p: HandoffMemberArgs = serde_json::from_value(args.clone()).map_err(|e| e.to_string())?;
    p.member = p.member.trim().to_owned();
    if p.member.is_empty() { return Err("handoff_member requires a member name or session id".into()); }
    p.prompt = p.prompt.take().map(|s| s.trim().to_owned()).filter(|s| !s.is_empty());
    p.note = p.note.take().map(|s| s.trim().to_owned()).filter(|s| !s.is_empty());
    Ok(p)
}

impl Tool for HandoffMember {
    fn spec(&self) -> &ToolSpec { &self.0 }
    fn freeze_args(&self, args: Value) -> Result<Value, String> { serde_json::to_value(parse_handoff_member(&args)?).map_err(|e| e.to_string()) }
    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> { Box::pin(async { ToolOutput::error("handoff_member is handled by the kernel") }) }
}
