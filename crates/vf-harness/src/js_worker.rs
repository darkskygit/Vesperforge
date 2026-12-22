//! Run classic JavaScript plugins through the supervisor's bounded stdio protocol.

use std::cell::RefCell;
use std::ffi::CString;
use std::io::{self, BufRead, Read, Write};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use rquickjs::context::intrinsic::{
    Date, Eval, Json, MapSet, Promise, RegExp, RegExpCompiler, TypedArrays,
};
use rquickjs::function::{Func, Rest, This};
use rquickjs::{
    Array, Coerced, Context, Ctx, Error, Function, Object, Persistent, Runtime, Value as JsValue, qjs,
};
use serde_json::Value;
use vf_harness_proto::ext::{RpcError, RpcId, RpcRequest, RpcResponse};

use vf_harness_proto::limits::MAX_SERVICE_RPC_FRAME_BYTES;
use crate::ext::{hooks::HookPoint, proc::MAX_FRAME, trust::ENTRY_LIMIT};

/// Limits what a service writes while it handles one frame.
const MAX_SERVICE_OUTPUT_BYTES: usize = 4 * MAX_SERVICE_RPC_FRAME_BYTES;
const JS_MEMORY_LIMIT_BYTES: usize = 64 * 1024 * 1024;
const JS_STACK_LIMIT_BYTES: usize = 1024 * 1024;
pub const DEFAULT_MAX_INTERRUPT_POLLS: u64 = 250_000;
const LOG_LIMIT: usize = 8 * 1024;
const ERROR_CHARS: usize = 1024;
const BOOTSTRAP: &[u8] = b"const module = { exports: {} }; const exports = module.exports; module;";
const ENTRY_FRAME_PREFIX: &[u8] = b"/*#vf-entry:";

pub(crate) fn interrupt_budget(timeout: Duration) -> Duration {
    // Reserve time for spawn and response delivery without exceeding short host budgets.
    timeout
        .saturating_sub((timeout / 4).min(Duration::from_millis(100)))
        .max(Duration::from_millis(1))
}

/// Host-side outer timeout for a JS worker RPC, leaving room for startup and response flush.
pub(crate) fn host_rpc_timeout(inner: Duration) -> Duration {
    inner + (inner / 2).max(Duration::from_millis(1000))
}

pub(crate) fn sandbox_summary(timeout: Duration, network: &str) -> String {
    format!(
        "Runs in a JS worker inside the OS sandbox. Read only. {network} {} MiB memory, {} MiB stack, {} s per call.",
        JS_MEMORY_LIMIT_BYTES / (1024 * 1024),
        JS_STACK_LIMIT_BYTES / (1024 * 1024),
        timeout.as_secs_f64(),
    )
}

/// Read and reply to bounded JSON-RPC requests with a fresh VM for each frame.
pub fn run(
    mut reader: impl BufRead,
    mut writer: impl Write,
    mut stderr: impl Write,
    source: io::Result<impl Read>,
    timeout: Duration,
    max_interrupt_polls: u64,
) -> io::Result<()> {
    let max_interrupt_polls = max_interrupt_polls.max(1);
    let source = source.and_then(|file| {
        let mut bytes = Vec::new();
        file.take(ENTRY_LIMIT + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > ENTRY_LIMIT {
            return Err(io::Error::other("JavaScript entry exceeds its size limit"));
        }
        std::str::from_utf8(&bytes).map_err(io::Error::other)?;
        Ok(bytes)
    });
    let mut frame = Vec::new();
    let mut service = None;
    loop {
        frame.clear();
        let limit = if service.is_some() { MAX_SERVICE_RPC_FRAME_BYTES } else { MAX_FRAME };
        if (&mut reader)
            .take((limit + 1) as u64)
            .read_until(b'\n', &mut frame)?
            == 0
        {
            return Ok(());
        }
        let oversized = frame.len() > limit;
        let logs = Rc::new(RefCell::new(Vec::new()));
        if !oversized && frame.ends_with(b"\n") {
            let request = serde_json::from_slice::<Value>(&frame).ok();
            if service.is_none() && request.as_ref().is_some_and(|value| value["method"] == "service.init") {
                let source = source.as_ref().map_err(|err| io::Error::other(err.to_string()))?;
                service = Some(ServiceVm::new(source, timeout, max_interrupt_polls).map_err(io::Error::other)?);
            }
            if let Some(service) = &service {
                let request = request.ok_or_else(|| io::Error::other("invalid service frame"))?;
                service.frame(request, &mut writer, &mut stderr, timeout, max_interrupt_polls)?;
                continue;
            }
        }
        let response = if oversized {
            error(None, -32600, "JavaScript request exceeds its frame limit")
        } else if !frame.ends_with(b"\n") {
            error(None, -32700, "JavaScript request must end in a newline")
        } else {
            respond(&frame, &source, timeout, max_interrupt_polls, &logs)
        };
        let mut reply = serde_json::to_vec(&response)?;
        if reply.len() >= MAX_FRAME {
            reply = serde_json::to_vec(&error(
                response.id,
                -32000,
                "JavaScript response exceeds its frame limit",
            ))?;
            if reply.len() >= MAX_FRAME {
                reply = serde_json::to_vec(&error(
                    None,
                    -32000,
                    "JavaScript response exceeds its frame limit",
                ))?;
            }
        }
        writer.write_all(&reply)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
        // Logging is best effort and never changes the RPC outcome.
        let _ = stderr.write_all(&logs.borrow());
        if oversized {
            return Ok(());
        }
    }
}

fn error(id: Option<RpcId>, code: i64, message: &str) -> RpcResponse {
    let message = message
        .chars()
        .take(ERROR_CHARS)
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect();
    RpcResponse::err(
        id,
        RpcError {
            code,
            message,
            data: None,
        },
    )
}

fn respond(
    frame: &[u8],
    source: &io::Result<Vec<u8>>,
    timeout: Duration,
    max_interrupt_polls: u64,
    logs: &Rc<RefCell<Vec<u8>>>,
) -> RpcResponse {
    let Ok(value) = serde_json::from_slice::<Value>(frame) else {
        return error(None, -32700, "invalid JSON");
    };
    let Ok(request) = serde_json::from_value::<RpcRequest>(value) else {
        return error(None, -32600, "invalid JSON-RPC request");
    };
    if request.jsonrpc != "2.0" || request.id.is_none() {
        return error(None, -32600, "expected a JSON-RPC 2.0 request with an id");
    }
    let id = request.id;
    let state = request.params.get("state");
    let call = match request.method.as_str() {
        "initialize" => Call::Initialize,
        "tool.invoke" => {
            let (Some(name), Some(input)) = (
                request.params.get("name").and_then(Value::as_str),
                request.params.get("input"),
            ) else {
                return error(id, -32602, "tool.invoke needs a name and input");
            };
            if state.is_some_and(|state| !state.is_object()) {
                return error(id, -32602, "tool.invoke state must be an object");
            }
            Call::Invoke(name, input, state)
        }
        "guard.decide" if request.params.is_object() => Call::Guard(&request.params),
        "guard.decide" => return error(id, -32602, "guard.decide needs an input object"),
        "hook.invoke" => {
            let (Some(point), Some(input)) = (
                request
                    .params
                    .get("point")
                    .and_then(Value::as_str)
                    .and_then(HookPoint::parse),
                request
                    .params
                    .get("input")
                    .filter(|input| input.is_object()),
            ) else {
                return error(
                    id,
                    -32602,
                    "hook.invoke needs a known point and input object",
                );
            };
            if state.is_some_and(|state| !state.is_object()) {
                return error(id, -32602, "hook.invoke state must be an object");
            }
            Call::Hook(point, input, state)
        }
        "driver.next" if request.params.is_object() => Call::Driver(&request.params),
        "driver.next" => return error(id, -32602, "driver.next needs an input object"),
        _ => return error(id, -32601, "unknown JavaScript worker method"),
    };
    let result = source
        .as_ref()
        .map_err(|err| format!("cannot read JavaScript entry: {err}"))
        .and_then(|source| execute(source, call, timeout, max_interrupt_polls, logs));
    match result {
        Ok(result) => RpcResponse::ok(id, result),
        Err(message) => error(id, -32000, &message),
    }
}

enum Call<'a> {
    Initialize,
    Invoke(&'a str, &'a Value, Option<&'a Value>),
    Guard(&'a Value),
    Hook(HookPoint, &'a Value, Option<&'a Value>),
    Driver(&'a Value),
}

fn execute(
    source: &[u8],
    call: Call<'_>,
    timeout: Duration,
    max_interrupt_polls: u64,
    logs: &Rc<RefCell<Vec<u8>>>,
) -> Result<Value, String> {
    let (runtime, context) = vm()?;
    let (deadline, interrupted) = interrupt(&runtime, timeout, max_interrupt_polls);
    let compiler = Context::custom::<(Eval, RegExpCompiler)>(&runtime).map_err(|err| err.to_string())?;
    let result = context.with(|ctx| {
        install_globals(&ctx, logs)
            .map_err(|err| js_error(&ctx, err, deadline, &interrupted, false))?;
        let module = run_script(&compiler, &ctx, "bootstrap.js", BOOTSTRAP, deadline, &interrupted)?
            .into_object()
            .ok_or("cannot initialize the JavaScript module")?;
        run_entry(&compiler, &ctx, source, deadline, &interrupted)?;
        module
            .get("exports")
            .and_then(|exports| dispatch(&ctx, exports, call))
            .map_err(|err| js_error(&ctx, err, deadline, &interrupted, false))
    });
    if interrupted.load(Ordering::Relaxed) || Instant::now() >= deadline {
        return Err("JavaScript request timed out".into());
    }
    let json = result?;
    if json.len() >= MAX_FRAME {
        return Err("JavaScript response exceeds its frame limit".into());
    }
    serde_json::from_str(&json).map_err(|err| err.to_string())
}

fn vm() -> Result<(Runtime, Context), String> {
    let runtime = Runtime::new().map_err(|err| err.to_string())?;
    runtime.set_memory_limit(JS_MEMORY_LIMIT_BYTES);
    runtime.set_max_stack_size(JS_STACK_LIMIT_BYTES);
    let context = Context::custom::<(
        Date, RegExpCompiler, RegExp, Json, MapSet, TypedArrays, Promise,
    )>(&runtime).map_err(|err| err.to_string())?;
    Ok((runtime, context))
}

fn interrupt(runtime: &Runtime, timeout: Duration, max_interrupt_polls: u64) -> (Instant, Arc<AtomicBool>) {
    let deadline = Instant::now() + timeout;
    let interrupted = Arc::new(AtomicBool::new(false));
    // QuickJS calls the handler at its own VM polling interval. Stop on either a deterministic
    // poll budget or the wall-clock deadline (for slow native RegExp or JSON work).
    let handler_interrupted = interrupted.clone();
    let polls = AtomicU64::new(0);
    runtime.set_interrupt_handler(Some(Box::new(move || {
        let count = polls.fetch_add(1, Ordering::Relaxed).saturating_add(1);
        let hit = count >= max_interrupt_polls || Instant::now() >= deadline;
        if hit {
            handler_interrupted.store(true, Ordering::Relaxed);
        }
        hit
    })));
    (deadline, interrupted)
}

struct ServiceVm {
    handler: Persistent<Function<'static>>,
    context: Context,
    runtime: Runtime,
    output: Rc<RefCell<String>>,
    logs: Rc<RefCell<Vec<u8>>>,
}

impl ServiceVm {
    fn new(source: &[u8], timeout: Duration, polls: u64) -> Result<Self, String> {
        let (runtime, context) = vm()?;
        let (deadline, interrupted) = interrupt(&runtime, timeout, polls);
        let compiler = Context::custom::<(Eval, RegExpCompiler)>(&runtime).map_err(|err| err.to_string())?;
        let output = Rc::new(RefCell::new(String::new()));
        let logs = Rc::new(RefCell::new(Vec::new()));
        let handler = context.with(|ctx| {
            let convert = |err| js_error(&ctx, err, deadline, &interrupted, false);
            install_globals(&ctx, &logs).map_err(convert)?;
            let host = Object::new(ctx.clone()).map_err(convert)?;
            let out = output.clone();
            host.set("send", Func::from(move |mut frame: String| {
                let mut out = out.borrow_mut();
                if frame.len() >= MAX_SERVICE_RPC_FRAME_BYTES
                    && let Ok(RpcResponse { id: Some(id), result, error: failure, .. }) = serde_json::from_str(&frame)
                    && (result.is_some() || failure.is_some())
                {
                    // An oversized reply fails its own call and keeps the service.
                    let reply = error(Some(id), -32000, "service reply exceeds its frame limit");
                    frame = serde_json::to_string(&reply).expect("an error reply is JSON");
                }
                if frame.len() >= MAX_SERVICE_RPC_FRAME_BYTES || out.len() + frame.len() >= MAX_SERVICE_OUTPUT_BYTES || frame.contains('\n') {
                    return Err(Error::new_from_js("service output", "bounded JSON line"));
                }
                out.push_str(&frame);
                out.push('\n');
                Ok(())
            })).map_err(convert)?;
            ctx.globals().set("host", host).map_err(convert)?;
            let module = run_script(&compiler, &ctx, "bootstrap.js", BOOTSTRAP, deadline, &interrupted)?
                .into_object().ok_or("cannot initialize the service module")?;
            run_entry(&compiler, &ctx, source, deadline, &interrupted)?;
            let exports: Object = module.get("exports").map_err(convert)?;
            let handler: Function = exports.get("service").map_err(convert)?;
            Ok::<_, String>(Persistent::save(&ctx, handler))
        })?;
        Ok(Self { handler, context, runtime, output, logs })
    }

    fn frame(
        &self, input: Value, output: &mut impl Write, stderr: &mut impl Write, timeout: Duration, polls: u64,
    ) -> io::Result<()> {
        let (deadline, interrupted) = interrupt(&self.runtime, timeout, polls);
        let result = self.context.with(|ctx| {
            let call = || {
                let handler = self.handler.clone().restore(&ctx)?;
                handler.call::<_, ()>((ctx.json_parse(input.to_string())?,))
            };
            call().map_err(|err| js_error(&ctx, err, deadline, &interrupted, false))
        });
        let frames = self.output.take();
        let logs = self.logs.take();
        let _ = stderr.write_all(&logs);
        result.map_err(io::Error::other)?;
        output.write_all(frames.as_bytes())?;
        output.flush()
    }
}

fn install_globals(ctx: &Ctx<'_>, logs: &Rc<RefCell<Vec<u8>>>) -> rquickjs::Result<()> {
    let globals = ctx.globals();
    globals.remove("eval")?;
    globals.remove("Function")?;
    let console = Object::new(ctx.clone())?;
    for name in ["log", "info", "warn", "error", "debug"] {
        let logs = logs.clone();
        console.set(
            name,
            Func::from(move |Rest(args): Rest<JsValue<'_>>| {
                for arg in args {
                    if logs.borrow().len() >= LOG_LIMIT - 1 {
                        break;
                    }
                    // Coercion can run JavaScript, including another call to this log function.
                    let Coerced(text) = arg.get::<Coerced<String>>()?;
                    let mut logs = logs.borrow_mut();
                    let remaining = LOG_LIMIT.saturating_sub(logs.len() + 1);
                    let end = text.floor_char_boundary(remaining.min(text.len()));
                    logs.extend_from_slice(&text.as_bytes()[..end]);
                    if logs.len() < LOG_LIMIT - 1 {
                        logs.push(b' ');
                    }
                }
                let mut logs = logs.borrow_mut();
                if logs.len() < LOG_LIMIT {
                    if logs.last() == Some(&b' ') {
                        logs.pop();
                    }
                    logs.push(b'\n');
                }
                Ok::<(), Error>(())
            }),
        )?;
    }
    globals.set("console", console)
}

fn parse_framed_entries(source: &[u8]) -> Result<Option<Vec<(&str, &[u8])>>, String> {
    fn parse_one(chunk: &[u8]) -> Option<(&str, &[u8], &[u8])> {
        let after_prefix = chunk.strip_prefix(ENTRY_FRAME_PREFIX)?;
        let end_header = after_prefix.windows(3).position(|window| window == b"*/\n")?;
        let header = std::str::from_utf8(&after_prefix[..end_header]).ok()?;
        let (len_str, path) = header.split_once(':')?;
        let byte_len: usize = len_str.parse().ok()?;
        if path.is_empty() || path.contains('\0') {
            return None;
        }
        let body_start = end_header + 3;
        if after_prefix.len() - body_start < byte_len {
            return None;
        }
        let body = &after_prefix[body_start..body_start + byte_len];
        let next = &after_prefix[body_start + byte_len..];
        Some((path, body, next))
    }
    if !source.starts_with(ENTRY_FRAME_PREFIX) {
        return Ok(None);
    }
    let mut entries = Vec::new();
    let mut rest = source;
    while !rest.is_empty() {
        let Some((path, body, next)) = parse_one(rest) else {
            if entries.is_empty() {
                return Ok(None);
            }
            return Err("corrupted framed entry".to_owned());
        };
        entries.push((path, body));
        rest = next;
    }
    Ok(if entries.is_empty() { None } else { Some(entries) })
}

fn run_entry<'js>(
    compiler: &Context,
    ctx: &Ctx<'js>,
    source: &[u8],
    deadline: Instant,
    interrupted: &AtomicBool,
) -> Result<(), String> {
    if let Some(entries) = parse_framed_entries(source)? {
        for (path, body) in entries {
            run_script(compiler, ctx, path, body, deadline, interrupted)?;
        }
    } else {
        run_script(compiler, ctx, "entry.js", source, deadline, interrupted)?;
    }
    Ok(())
}

fn run_script<'js>(
    compiler: &Context,
    ctx: &Ctx<'js>,
    filename: &str,
    source: &[u8],
    deadline: Instant,
    interrupted: &AtomicBool,
) -> Result<JsValue<'js>, String> {
    let filename = CString::new(filename).map_err(|_| "invalid JavaScript filename".to_owned())?;
    let mut source = source.to_vec();
    source.push(0);
    let target = ctx.as_raw().as_ptr();
    // SAFETY: The target holds the shared runtime lock and the source is NUL-terminated.
    // Only bytecode produced below enters JS_ReadObject. Reading it in the target
    // binds all its functions to the context that has no Eval intrinsic.
    unsafe {
        let origin = Ctx::from_raw(compiler.as_raw());
        let raw = origin.as_raw().as_ptr();
        let compiled = qjs::JS_Eval(
            raw,
            source.as_ptr().cast(),
            (source.len() - 1) as _,
            filename.as_ptr(),
            (qjs::JS_EVAL_TYPE_GLOBAL | qjs::JS_EVAL_FLAG_COMPILE_ONLY | qjs::JS_EVAL_FLAG_STRICT)
                as _,
        );
        if qjs::JS_IsException(compiled) {
            return Err(js_error(&origin, Error::Exception, deadline, interrupted, true));
        }
        let mut len = 0;
        let buffer = qjs::JS_WriteObject(raw, &mut len, compiled, qjs::JS_WRITE_OBJ_BYTECODE as _);
        qjs::JS_FreeValue(raw, compiled);
        if buffer.is_null() {
            return Err(js_error(&origin, Error::Exception, deadline, interrupted, true));
        }
        let program = qjs::JS_ReadObject(target, buffer, len, qjs::JS_READ_OBJ_BYTECODE as _);
        qjs::js_free(raw, buffer.cast());
        if qjs::JS_IsException(program) {
            return Err(js_error(ctx, Error::Exception, deadline, interrupted, true));
        }
        // JS_EvalFunction consumes program even when execution throws.
        let result = qjs::JS_EvalFunction(target, program);
        if qjs::JS_IsException(result) {
            return Err(js_error(ctx, Error::Exception, deadline, interrupted, true));
        }
        Ok(JsValue::from_raw(ctx.clone(), result))
    }
}

fn dispatch<'js>(ctx: &Ctx<'js>, exports: Object<'js>, call: Call<'_>) -> rquickjs::Result<String> {
    let result = match call {
        Call::Initialize => {
            let description = Object::new(ctx.clone())?;
            let capabilities: JsValue<'_> = exports.get("capabilities")?;
            if let Some(capabilities) = capabilities.as_object()
                && let Some(points) = capabilities.get::<_, Option<Array<'_>>>("points")?
            {
                let mut hook = false;
                let mut driver = false;
                for point in points.iter::<String>() {
                    let point = point?;
                    hook |= HookPoint::parse(&point).is_some();
                    driver |= point == "driver";
                }
                if hook {
                    exports.get::<_, Function<'_>>("hook")?;
                }
                if driver {
                    exports.get::<_, Function<'_>>("driver")?;
                }
            }
            description.set("capabilities", capabilities)?;
            description.set("tools", exports.get::<_, JsValue<'_>>("tools")?)?;
            description.into_value()
        }
        Call::Invoke(name, input, state) => call_named(ctx, exports, "invoke", name, input, state)?,
        Call::Guard(input) => {
            let guard: Function<'_> = exports.get("guard")?;
            guard.call((This(exports), ctx.json_parse(input.to_string())?))?
        }
        Call::Hook(point, input, state) => {
            call_named(ctx, exports, "hook", point.as_str(), input, state)?
        }
        Call::Driver(input) => {
            let driver: Function<'_> = exports.get("driver")?;
            driver.call((This(exports), ctx.json_parse(input.to_string())?))?
        }
    };
    if !result.is_object() || result.is_array() || result.is_promise() {
        return Err(Error::new_from_js(
            "plugin result",
            "synchronous JSON object",
        ));
    }
    let Some(json) = ctx.json_stringify(result)? else {
        return Err(Error::new_from_js("plugin result", "JSON"));
    };
    json.to_string()
}

fn call_named<'js>(
    ctx: &Ctx<'js>,
    exports: Object<'js>,
    export: &str,
    name: &str,
    input: &Value,
    state: Option<&Value>,
) -> rquickjs::Result<JsValue<'js>> {
    let function: Function<'_> = exports.get(export)?;
    let input = ctx.json_parse(input.to_string())?;
    if let Some(state) = state {
        function.call((
            This(exports),
            name,
            input,
            ctx.json_parse(state.to_string())?,
        ))
    } else {
        function.call((This(exports), name, input))
    }
}

fn js_error(
    ctx: &Ctx<'_>,
    err: Error,
    deadline: Instant,
    interrupted: &AtomicBool,
    include_frame: bool,
) -> String {
    if interrupted.load(Ordering::Relaxed) || Instant::now() >= deadline {
        return "JavaScript request timed out".into();
    }
    if matches!(err, Error::Exception) {
        let thrown = ctx.catch();
        if let Some(exc) = thrown.as_exception() {
            let message = exc.get::<_, String>("message").ok();
            let stack = if include_frame { exc.get::<_, String>("stack").ok() } else { None };
            if let Some(message) = message {
                if let Some(frame) = stack
                    .as_deref()
                    .and_then(|text| text.lines().find(|line| !line.trim().is_empty()))
                {
                    return format!("{message} ({})", frame.trim());
                }
                return message;
            }
        }
        return thrown
            .as_string()
            .and_then(|message| message.to_string().ok())
            .unwrap_or_else(|| "JavaScript exception".into());
    }
    err.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn exchange(source: &str, frames: &[u8]) -> (Vec<Value>, String) {
        exchange_with(source, frames, Duration::from_secs(2), DEFAULT_MAX_INTERRUPT_POLLS)
    }

    fn exchange_with(
        source: &str,
        frames: &[u8],
        timeout: Duration,
        max_interrupt_polls: u64,
    ) -> (Vec<Value>, String) {
        let mut output = Vec::new();
        let mut logs = Vec::new();
        run(
            frames,
            &mut output,
            &mut logs,
            Ok(source.as_bytes()),
            timeout,
            max_interrupt_polls,
        )
        .unwrap();
        let responses = output
            .split_inclusive(|byte| *byte == b'\n')
            .map(|line| {
                assert!(line.len() <= MAX_FRAME);
                serde_json::from_slice(line).unwrap()
            })
            .collect();
        (responses, String::from_utf8(logs).unwrap())
    }

    const INIT: &[u8] = b"{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"initialize\"}\n";

    #[test]
    fn replies_preserve_types_and_each_frame_has_fresh_globals() {
        let invoke = json!({
            "jsonrpc": "2.0", "id": "4", "method": "tool.invoke",
            "params": {"name": "fixture.echo", "input": {"value": "\n雪"}}
        });
        let mut frames = INIT.to_vec();
        writeln!(frames, "{invoke}").unwrap();
        writeln!(frames, "{invoke}").unwrap();
        let (replies, logs) = exchange(
            r#"
            let calls = 0;
            console.log("ready", 5);
            exports.capabilities = {tools: ["fixture.echo"]};
            exports.tools = [{name: "fixture.echo", description: "Echo", parameters: {type:"object"}}];
            exports.invoke = (name, input) => ({content: (++calls) + ":" + name + ":" + input.value});
            "#,
            &frames,
        );
        assert_eq!(replies[0]["id"], 4);
        assert_eq!(replies[0]["result"]["tools"][0]["name"], "fixture.echo");
        assert_eq!(replies[1]["id"], "4");
        assert_eq!(replies[1]["result"]["content"], "1:fixture.echo:\n雪");
        assert_eq!(replies[1], replies[2]);
        assert_eq!(logs, "ready 5\nready 5\nready 5\n");
    }

    #[test]
    fn disables_dynamic_code_and_host_modules() {
        let (replies, _) = exchange(
            r#"
            const blocked = f => { try { f(); return false; } catch { return true; } };
            exports.capabilities = {
                globals: [typeof os, typeof std, typeof require],
                eval: blocked(() => eval("1")),
                function: blocked(() => new Function("return 1")),
                indirect: blocked(() => (() => {}).constructor("return 1")),
                regexp: /ok/.test("ok"),
                typedArrays: new Uint8Array([7])[0],
                map: new Map([["a", 1]]).get("a"),
                set: new Set(["a"]).has("a")
            };
            exports.tools = [];
            "#,
            INIT,
        );
        assert_eq!(
            replies[0]["result"]["capabilities"],
            json!({
                "globals": ["undefined", "undefined", "undefined"],
                "eval": true, "function": true, "indirect": true, "regexp": true, "typedArrays": 7,
                "map": 1, "set": true
            })
        );
        for source in [r#"import "os";"#, r#"exports.invoke = () => import("os");"#] {
            let frame = if source.starts_with("import") {
                INIT
            } else {
                b"{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tool.invoke\",\"params\":{\"name\":\"x\",\"input\":{}}}\n"
            };
            let (replies, _) = exchange(source, frame);
            assert_eq!(replies[0]["error"]["code"], -32000, "{replies:?}");
        }
    }

    #[test]
    fn syntax_exceptions_and_oversized_results_are_structured_errors() {
        for source in [
            "let =",
            r#"throw new Error("line\r\nbreak" + "雪".repeat(3000));"#,
            r#"exports.capabilities = {}; exports.tools = ["x".repeat(2200000)];"#,
        ] {
            let (replies, _) = exchange(source, INIT);
            let reply = &replies[0];
            assert_eq!(reply["id"], 4);
            assert_eq!(reply["error"]["code"], -32000);
            let message = reply["error"]["message"].as_str().unwrap();
            assert!(!message.contains(['\r', '\n']));
            assert!(message.chars().count() <= ERROR_CHARS);
        }
        let (replies, _) = exchange("", &vec![b' '; MAX_FRAME + 1]);
        assert_eq!(replies[0]["error"]["code"], -32600);
    }

    #[test]
    fn an_oversized_service_reply_fails_its_call_and_keeps_the_service() {
        let mut frames = Vec::new();
        let limit = MAX_SERVICE_RPC_FRAME_BYTES;
        // Each call sends its notes first. Together they can pass the limit of one frame.
        for (id, size, failed, notes) in [
            (0, 0, false, vec![]), (1, limit, false, vec![]), (2, limit, true, vec![]), (3, 4, false, vec![limit / 4 - 100; 5]),
        ] {
            let method = if id == 0 { "service.init" } else { "tool.call" };
            writeln!(frames, "{}", json!({"jsonrpc":"2.0","id":id,"method":method,
                "params":{"size":size,"failed":failed,"notes":notes}})).unwrap();
        }
        let (replies, _) = exchange(r#"
            exports.service = ({id, params}) => {
                for (const size of params.notes) host.send(JSON.stringify({jsonrpc: "2.0", method: "note", params: "x".repeat(size)}));
                const text = "x".repeat(params.size);
                host.send(JSON.stringify({jsonrpc: "2.0", id, ...(params.failed
                    ? {error: {code: -32001, message: "failed", data: text}} : {result: {content: text}})}));
            };
        "#, &frames);
        assert_eq!(replies.len(), 9);
        for id in [1, 2] {
            assert_eq!(replies[id]["id"], id);
            assert_eq!(replies[id]["error"], json!({"code":-32000,"message":"service reply exceeds its frame limit"}));
        }
        assert!(replies[3..8].iter().all(|note| note["method"] == "note"));
        assert_eq!(replies[8]["result"]["content"], "xxxx");
    }

    #[test]
    fn interrupt_poll_budget_stops_infinite_loop_deterministically() {
        let (replies, _) = exchange_with(
            "while (true) {}",
            INIT,
            Duration::from_secs(10),
            500,
        );
        assert_eq!(replies[0]["error"]["code"], -32000);
        assert_eq!(replies[0]["error"]["message"], "JavaScript request timed out");
        assert!(host_rpc_timeout(Duration::from_millis(1900)) >= Duration::from_millis(2900));
        assert!(host_rpc_timeout(Duration::from_millis(4000)) >= Duration::from_millis(6000));
    }

    #[test]
    fn framed_entries_share_context_and_report_exact_file_and_line() {
        let core = "const sharedPrefix = 'ok:';\nfunction helper(v) { return sharedPrefix + v; }\n";
        let compose = "function failHere() {\n  throw new Error('boom');\n}\nexports.capabilities = { tools: ['demo.run'] };\nexports.tools = [{ name: 'demo.run', description: 'Run', parameters: { type: 'object' } }];\nexports.invoke = (name, input) => input.fail ? failHere() : { content: helper(input.v) };\n";
        let framed = format!(
            "/*#vf-entry:{}:src/01_core.js*/\n{core}/*#vf-entry:{}:src/02_compose.js*/\n{compose}",
            core.len(),
            compose.len(),
        );
        let ok_call = json!({
            "jsonrpc": "2.0", "id": 1, "method": "tool.invoke",
            "params": { "name": "demo.run", "input": { "v": "hi" } }
        });
        let err_call = json!({
            "jsonrpc": "2.0", "id": 2, "method": "tool.invoke",
            "params": { "name": "demo.run", "input": { "fail": true } }
        });
        let mut frames = Vec::new();
        writeln!(frames, "{ok_call}").unwrap();
        writeln!(frames, "{err_call}").unwrap();
        let (replies, _) = exchange(&framed, &frames);
        assert_eq!(replies[0]["result"]["content"], "ok:hi");
        assert_eq!(replies[1]["error"]["code"], -32000);
        // Tool call errors keep the original message without leaking stack frames.
        assert_eq!(replies[1]["error"]["message"], "boom");

        // Load-time exceptions carry exact filename and line number from the framed entry.
        let bad_compose = "const x = 1;\nthrow new Error('load boom');\n";
        let bad_framed = format!(
            "/*#vf-entry:{}:src/01_core.js*/\n{core}/*#vf-entry:{}:src/02_compose.js*/\n{bad_compose}",
            core.len(),
            bad_compose.len(),
        );
        let (bad_replies, _) = exchange(&bad_framed, INIT);
        let msg = bad_replies[0]["error"]["message"].as_str().unwrap();
        assert!(msg.contains("load boom"), "missing error message: {msg}");
        assert!(
            msg.contains("src/02_compose.js:2"),
            "missing exact file and line in stack: {msg}"
        );

        // A single-file plugin whose comment begins with the frame marker falls back cleanly.
        let single_with_prefix = "/*#vf-entry: not a frame */\nexports.capabilities = { tools: ['demo.run'] };\nexports.tools = [{ name: 'demo.run', description: 'Run', parameters: { type: 'object' } }];\nexports.invoke = () => ({ content: 'single' });\n";
        let mut single_frames = Vec::new();
        writeln!(single_frames, "{ok_call}").unwrap();
        let (single_replies, _) = exchange(single_with_prefix, &single_frames);
        assert_eq!(single_replies[0]["result"]["content"], "single");
    }
}
