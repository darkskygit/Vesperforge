//! Session tools. The kernel commits them in the transaction of their receipt.

use serde_json::{Value, json};
use vf_harness_proto::tree::ExecClass;

use crate::ext::{BoxFuture, Tool, ToolCtx, ToolOutput, ToolSpec};

/// Plugin id of the session tools.
pub(crate) const SESSION_TOOLS: &str = "core.session";

/// Name of the tool that names the calling session.
pub(crate) const SET_TITLE: &str = "set_title";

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
