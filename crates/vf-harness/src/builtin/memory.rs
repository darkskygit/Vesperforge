//! Built-in `memory_read` and `memory_write` tools for project-scoped memory.

use serde_json::{Value, json};
use vf_harness_proto::tree::ExecClass;

use crate::ext::{BoxFuture, Tool, ToolCtx, ToolOutput, ToolSpec};
use crate::kernel::memory::{MEMORY_READ, MEMORY_WRITE, validate_file_name};

pub(crate) struct MemoryRead(ToolSpec);
pub(crate) struct MemoryWrite(ToolSpec);

impl MemoryRead {
    pub(crate) fn new() -> Self {
        Self(ToolSpec {
            name: MEMORY_READ.to_owned(),
            description: "Read a project memory file. Defaults to MEMORY.md and also lists all topic files with sizes. Pass `file` to read a specific <topic>.md file.".to_owned(),
            parameters: json!({ "type": "object", "properties": { "file": { "type": "string", "description": "MEMORY.md or lowercase <topic>.md" } }, "additionalProperties": false }),
            class: ExecClass::Read,
        })
    }
}

impl Tool for MemoryRead {
    fn spec(&self) -> &ToolSpec { &self.0 }
    fn freeze_args(&self, args: Value) -> Result<Value, String> { Ok(json!({ "file": validate_file_name(args.get("file").and_then(Value::as_str))? })) }
    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> { Box::pin(async { ToolOutput::error("memory_read is handled by the kernel") }) }
}

impl MemoryWrite {
    pub(crate) fn new() -> Self {
        Self(ToolSpec {
            name: MEMORY_WRITE.to_owned(),
            description: "Create, update or delete a project memory file. Defaults to MEMORY.md. Pass `content`, `old_text` and `new_text`, or `delete: true`.".to_owned(),
            parameters: json!({ "type": "object", "properties": { "file": { "type": "string", "description": "MEMORY.md or lowercase <topic>.md" }, "content": { "type": "string" }, "old_text": { "type": "string" }, "new_text": { "type": "string" }, "delete": { "type": "boolean" } }, "additionalProperties": false }),
            class: ExecClass::FsWrite,
        })
    }
}

impl Tool for MemoryWrite {
    fn spec(&self) -> &ToolSpec { &self.0 }
    fn freeze_args(&self, mut args: Value) -> Result<Value, String> {
        let obj = args.as_object_mut().ok_or_else(|| "memory_write arguments must be an object".to_owned())?;
        obj.insert("file".to_owned(), Value::String(validate_file_name(obj.get("file").and_then(Value::as_str))?));
        Ok(args)
    }
    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> { Box::pin(async { ToolOutput::error("memory_write is handled by the kernel") }) }
}
