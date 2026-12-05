use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::extract::{State, rejection::JsonRejection};
use axum::response::{
    IntoResponse, Response, Sse,
    sse::{Event, KeepAlive},
};
use futures_util::{Stream, StreamExt, pin_mut};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::{
    App,
    backend::{ContextScope, Fault, Result, TextRequest, TextRun, TextStep, Turn},
    coordinator::{CancelOnDrop, Work},
    governor::WorkClass,
    protocol::{OutputContract, SamplingSpec, SemanticEvent, StopReason},
    store::{StoredTurn, history_limit, now},
};

#[derive(Deserialize)]
pub(crate) struct Create {
    model: String,
    #[serde(default = "empty_input")]
    input: Value,
    instructions: Option<String>,
    previous_response_id: Option<String>,
    #[serde(default = "yes")]
    store: bool,
    #[serde(default)]
    pub stream: bool,
    #[serde(default = "yes")]
    generate: bool,
    #[serde(default)]
    tools: Vec<Value>,
    #[serde(default = "auto")]
    tool_choice: Value,
    #[serde(default = "yes")]
    parallel_tool_calls: bool,
    #[serde(default)]
    text: Value,
    max_output_tokens: Option<u64>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u64>,
    #[serde(default)]
    reasoning: Value,
}

fn empty_input() -> Value {
    json!([])
}
fn yes() -> bool {
    true
}
fn auto() -> Value {
    json!("auto")
}

pub(crate) fn invalid(message: impl Into<String>) -> Fault {
    Fault::new("invalid_request", message)
}

fn contract(format: &Value) -> Result<OutputContract> {
    match format["type"].as_str() {
        None if format.is_null() => Ok(OutputContract::Unconstrained),
        Some("text") => Ok(OutputContract::Unconstrained),
        Some("json_object") => Ok(OutputContract::JsonObject),
        Some("json_schema") => {
            let name = format["name"]
                .as_str()
                .filter(|name| !name.is_empty())
                .ok_or_else(|| invalid("JSON Schema requires a name"))?;
            if !format["schema"].is_object() {
                return Err(invalid("JSON Schema requires a schema object"));
            }
            Ok(OutputContract::JsonSchema {
                name: name.into(),
                canonical_schema_json: format["schema"].to_string(),
            })
        }
        _ => Err(invalid("Unsupported text.format")),
    }
}

type Credited = (SemanticEvent, OwnedSemaphorePermit);
struct TextWork {
    start: Option<Box<dyn FnOnce() -> Result<Box<dyn TextRun>> + Send>>,
    run: Option<Box<dyn TextRun>>,
    class: WorkClass,
    cancel: CancellationToken,
    events: mpsc::Sender<Credited>,
    terminal: Option<oneshot::Sender<SemanticEvent>>,
    bytes: Arc<Semaphore>,
    max_bytes: usize,
    pending: VecDeque<(SemanticEvent, u32)>,
    pending_terminal: Option<SemanticEvent>,
    finished: bool,
    output_bytes: usize,
    output_cap: usize,
    _scope: Option<Arc<crate::EphemeralScope>>,
}

impl TextWork {
    fn finish(&mut self, event: SemanticEvent) -> bool {
        if let Some(tx) = self.terminal.take() {
            let _ = tx.send(event);
        }
        true
    }

    fn finish_pending(&mut self, mut terminal: SemanticEvent) -> bool {
        let run = self.run.as_mut().unwrap();
        if self.cancel.is_cancelled() || self.events.is_closed() {
            terminal = run.interrupt();
        } else if matches!(terminal, SemanticEvent::Completed { .. }) {
            if let Err(fault) = run.commit() {
                run.interrupt();
                terminal = failed(fault);
            }
        }
        self.finish(terminal)
    }

    fn flush(&mut self) {
        while let Some((_, size)) = self.pending.front() {
            let Ok(slot) = self.events.try_reserve() else {
                break;
            };
            let Ok(credit) = self.bytes.clone().try_acquire_many_owned(*size) else {
                break;
            };
            let (event, _) = self.pending.pop_front().unwrap();
            slot.send((event, credit));
        }
    }
}

impl Work for TextWork {
    fn class(&self) -> WorkClass {
        self.class
    }

    fn cancelled(&self) -> bool {
        self.cancel.is_cancelled() || self.events.is_closed()
    }

    fn runnable(&self) -> bool {
        self.cancel.is_cancelled()
            || self.events.is_closed()
            || self.pending.front().is_none_or(|(_, size)| {
                self.events.capacity() > 0 && self.bytes.available_permits() >= *size as usize
            })
    }

    fn advance(&mut self) -> bool {
        if self.cancel.is_cancelled() || self.events.is_closed() {
            let terminal = self.run.as_mut().map(|run| run.interrupt()).unwrap_or(
                SemanticEvent::Interrupted {
                    output_tokens: 0,
                    rolled_back_to_turn_start: true,
                },
            );
            return self.finish(terminal);
        }
        self.flush();
        if !self.pending.is_empty() {
            return false;
        }
        if let Some(terminal) = self.pending_terminal.take() {
            return self.finish_pending(terminal);
        }
        let outcome = (|| {
            if let Some(start) = self.start.take() {
                self.run = Some(start()?);
            }
            self.run.as_mut().unwrap().advance()
        })();
        let events = match outcome {
            Ok(TextStep::Prefill) => return false,
            Ok(TextStep::Decode(events)) => {
                self.class = WorkClass::TextDecodeTick;
                events
            }
            Ok(TextStep::Finished { events, terminal }) => {
                self.pending_terminal = Some(terminal);
                self.finished = true;
                events
            }
            Err(fault) => {
                if let Some(run) = &mut self.run {
                    run.interrupt();
                }
                return self.finish(failed(fault));
            }
        };
        let sizes: Vec<_> = events.iter().map(event_bytes).collect();
        if events.len() > self.events.max_capacity()
            || sizes
                .iter()
                .try_fold(0_usize, |sum, size| sum.checked_add(*size))
                .is_none_or(|sum| sum > self.max_bytes)
        {
            if let Some(run) = &mut self.run {
                run.interrupt();
            }
            return self.finish(failed(Fault::new(
                "event_credit_exceeded",
                "An engine event batch exceeded the configured credit",
            )));
        }
        let batch_bytes = events
            .iter()
            .map(|event| match event {
                SemanticEvent::OutputTextDelta { text, .. }
                | SemanticEvent::ReasoningDelta { text, .. } => text.len(),
                SemanticEvent::ToolCallArgsDelta { delta, .. } => delta.len(),
                SemanticEvent::ToolCallAdded { .. } | SemanticEvent::ToolCallDone { .. } => {
                    event_bytes(event)
                }
                _ => 0,
            })
            .sum::<usize>();
        self.output_bytes = self.output_bytes.saturating_add(batch_bytes);
        if self.output_bytes > self.output_cap {
            if let Some(run) = &mut self.run {
                run.interrupt();
            }
            return self.finish(failed(history_limit()));
        }
        self.pending
            .extend(events.into_iter().zip(sizes.into_iter().map(|n| n as u32)));
        self.flush();
        if self.finished && self.pending.is_empty() {
            let terminal = self.pending_terminal.take().unwrap();
            return self.finish_pending(terminal);
        }
        false
    }
}

fn event_bytes(event: &SemanticEvent) -> usize {
    let bytes = match event {
        SemanticEvent::ResponseStarted { response_id, .. } => response_id.capacity(),
        SemanticEvent::ReasoningDelta { text, .. }
        | SemanticEvent::OutputTextDelta { text, .. } => text.capacity(),
        SemanticEvent::ToolCallAdded { call_id, name, .. } => {
            call_id.capacity().saturating_add(name.capacity())
        }
        SemanticEvent::ToolCallArgsDelta { call_id, delta, .. } => {
            call_id.capacity().saturating_add(delta.capacity())
        }
        SemanticEvent::ToolCallDone {
            call_id,
            name,
            arguments_json,
            ..
        } => call_id
            .capacity()
            .saturating_add(name.capacity())
            .saturating_add(arguments_json.capacity()),
        SemanticEvent::SentinelRewind { reason, .. } => reason.capacity(),
        // Terminal events use the dedicated slot, never the delta queue.
        _ => usize::MAX,
    };
    bytes.saturating_add(std::mem::size_of::<SemanticEvent>())
}

fn append_text(value: &mut Value, delta: &str) {
    let Value::String(mut text) = value.take() else {
        return;
    };
    text.push_str(delta);
    *value = Value::String(text);
}

fn failed(fault: Fault) -> SemanticEvent {
    SemanticEvent::Failed {
        code: fault.code.into(),
        message: fault.message,
    }
}

pub(crate) struct Ephemeral {
    pub id: String,
    model: String,
    stored_parent: Option<String>,
    turns: Vec<Turn>,
    bytes: usize,
}

pub(crate) struct Execution {
    app: Arc<App>,
    request: Create,
    pub id: String,
    input: Value,
    events: mpsc::Receiver<Credited>,
    terminal: oneshot::Receiver<SemanticEvent>,
    cancel: CancelOnDrop,
    previous_ephemeral: Option<Arc<Ephemeral>>,
    history_bytes: usize,
    scope: Option<Arc<crate::EphemeralScope>>,
}

pub(crate) async fn start(
    app: Arc<App>,
    request: Create,
    last: Option<Arc<Ephemeral>>,
    token: CancellationToken,
    socket_scope: Option<Arc<crate::EphemeralScope>>,
) -> Result<Execution> {
    let guard = CancelOnDrop(token.clone());
    let admission = app
        .preparations
        .clone()
        .try_acquire_owned()
        .map_err(|_| Fault::new("lane_limit", "The preparation queue is full"))?;
    let Some(model) = app
        .text
        .models()
        .into_iter()
        .find(|m| m.id == request.model)
    else {
        return Err(Fault::new(
            "model_not_found",
            "The text model is unavailable",
        ));
    };
    if !request.input.is_string() && !request.input.is_array() {
        return Err(invalid("input must be text or a list of items"));
    }
    if request
        .max_output_tokens
        .is_some_and(|n| n == 0 || n > model.max_position_embeddings)
    {
        return Err(invalid(
            "max_output_tokens must be within the model context window",
        ));
    }
    let sampling = SamplingSpec {
        temperature: request.temperature.unwrap_or(0.0),
        top_p: request.top_p.unwrap_or(1.0),
        max_output_tokens: request.max_output_tokens,
        seed: request.seed.unwrap_or(42),
        contract: contract(&request.text["format"])?,
        ..SamplingSpec::default()
    };
    if !(0.0..=2.0).contains(&sampling.temperature)
        || !(0.0 < sampling.top_p && sampling.top_p <= 1.0)
    {
        return Err(invalid("temperature or top_p is outside its valid range"));
    }
    let previous_ephemeral =
        last.filter(|e| request.previous_response_id.as_deref() == Some(&e.id));
    let durable_parent = match &previous_ephemeral {
        Some(e) => {
            if e.model != model.id {
                return Err(invalid("The parent uses a different model"));
            }
            if request.store {
                return Err(invalid("A temporary parent requires store:false"));
            }
            e.stored_parent.clone()
        }
        None => request.previous_response_id.clone(),
    };
    let capacity = app.config.max_history_bytes;
    let already = previous_ephemeral.as_ref().map_or(0, |e| e.bytes);
    let input = request.input.clone();
    let input_bytes = serde_json::to_vec(&input)
        .map_err(|_| Fault::internal())?
        .len();
    let available = capacity
        .checked_sub(already)
        .and_then(|n| n.checked_sub(input_bytes))
        .ok_or_else(history_limit)?;
    let mut history = if let Some(parent) = durable_parent {
        app.store.chain(parent, model.id.clone(), available).await?
    } else {
        Vec::new()
    };
    if let Some(last) = &previous_ephemeral {
        history.extend(last.turns.iter().cloned());
    }
    let history_bytes = serde_json::to_vec(&history)
        .map_err(|_| Fault::internal())?
        .len();
    if history_bytes.saturating_add(input_bytes) > capacity {
        return Err(history_limit());
    }
    let id = crate::id("resp");
    let scope = (!request.store)
        .then(|| socket_scope.unwrap_or_else(|| Arc::new(crate::EphemeralScope::new(&app))));
    let core_request = TextRequest {
        scope: scope
            .as_ref()
            .map_or(ContextScope::Durable, |scope| scope.1.clone()),
        context_store: app.context_store.clone(),
        id: id.clone(),
        model,
        input: input.clone(),
        history,
        sampling,
        instructions: request.instructions.clone(),
        reasoning: request.reasoning.clone(),
        tools: request.tools.clone(),
        tool_choice: request.tool_choice.clone(),
        parallel_tool_calls: request.parallel_tool_calls,
        generate: request.generate,
    };
    let backend = app.text.clone();
    let prepared = tokio::task::spawn_blocking(move || {
        let _admission = admission;
        backend.prepare(core_request)
    })
    .await
    .map_err(|_| Fault::internal())??;
    if token.is_cancelled() {
        return Err(Fault::new("request_cancelled", "The request was cancelled"));
    }
    let budget = app.config.event_credit();
    let (event_tx, events) = mpsc::channel(budget.max_events);
    let (term_tx, terminal) = oneshot::channel();
    let work_scope = scope.clone();
    let output_cap = app.config.max_history_bytes;
    app.device.submit(prepared.memory, move || {
        Box::new(TextWork {
            start: Some(prepared.start),
            run: None,
            class: WorkClass::TextPrefillSlice,
            cancel: token,
            events: event_tx,
            terminal: Some(term_tx),
            bytes: Arc::new(Semaphore::new(budget.max_bytes)),
            max_bytes: budget.max_bytes,
            pending: VecDeque::new(),
            pending_terminal: None,
            finished: false,
            output_bytes: 0,
            output_cap,
            _scope: work_scope,
        })
    })?;
    Ok(Execution {
        app,
        id,
        request,
        input,
        events,
        terminal,
        cancel: guard,
        previous_ephemeral,
        history_bytes,
        scope,
    })
}

pub(crate) struct Frame {
    pub wire: Value,
    pub ephemeral: Option<Arc<Ephemeral>>,
}

impl Execution {
    pub(crate) fn frames(self, keep_ephemeral: bool) -> impl Stream<Item = Frame> + Send {
        async_stream::stream! {
            let Self {app, request, input, mut events, terminal, id, cancel, previous_ephemeral, history_bytes, scope: _scope} = self;
            let mut output = Projection::new(id.clone(), &request);
            for kind in ["response.created", "response.in_progress"] {
                let response = output.response.clone();
                yield Frame { wire: output.event(kind, json!({"response":response})), ephemeral: None };
            }
            while let Some((event, credit)) = events.recv().await {
                if !cancel.0.is_cancelled() {
                    for wire in output.apply(event) {
                        yield Frame { wire, ephemeral: None };
                    }
                }
                drop(credit);
            }
            let mut terminal = terminal.await.unwrap_or_else(|_| failed(Fault::internal()));
            let mut ephemeral = None;
            if let SemanticEvent::Completed { replay_segments, tip_block_key, .. } = &mut terminal {
                let turn = Turn {
                    input, output: output.completed_items(), replay: std::mem::take(replay_segments),
                    tip: *tip_block_key,
                };
                let turn_bytes = serde_json::to_vec(&turn).map_or(usize::MAX, |bytes| bytes.len());
                let result = if cancel.0.is_cancelled() {
                    Err(Fault::new("request_cancelled", "The request was cancelled"))
                } else if turn_bytes.saturating_add(history_bytes) > app.config.max_history_bytes {
                    Err(history_limit())
                } else if request.store {
                    app.store.put_turn(id.clone(), StoredTurn {
                        model: request.model.clone(), parent: request.previous_response_id.clone(), turn,
                    }, app.config.response_ttl()).await
                } else {
                    if keep_ephemeral {
                        let (stored_parent, mut turns, bytes) = previous_ephemeral.as_ref().map_or_else(
                            || (request.previous_response_id.clone(), Vec::new(), 0),
                            |previous| (previous.stored_parent.clone(), previous.turns.clone(), previous.bytes),
                        );
                        turns.push(turn);
                        ephemeral = Some(Arc::new(Ephemeral {
                            id: id.clone(), model: request.model.clone(), stored_parent, turns, bytes: bytes + turn_bytes,
                        }));
                    }
                    Ok(())
                };
                if let Err(error) = result { terminal = failed(error); }
            }
            for wire in output.finish(terminal) {
                let is_terminal = wire.get("response").is_some();
                yield Frame { wire, ephemeral: if is_terminal { ephemeral.take() } else { None } };
            }
        }
    }
}

struct Item {
    value: Value,
    closed: bool,
    content_started: bool,
}

struct Projection {
    id: String,
    response: Value,
    sequence: u64,
    items: std::collections::BTreeMap<u32, Item>,
    summary: bool,
    input_tokens: u64,
    cached_tokens: u64,
}

impl Projection {
    fn new(id: String, request: &Create) -> Self {
        let response = json!({
            "id":id,"object":"response","created_at":now(),"status":"in_progress",
            "model":request.model,"output":[],"error":null,"incomplete_details":null,
            "usage":null,"parallel_tool_calls":request.parallel_tool_calls,
            "tools":request.tools,"previous_response_id":request.previous_response_id,
            "store":request.store,"instructions":request.instructions,"tool_choice":request.tool_choice,
            "max_output_tokens":request.max_output_tokens,"temperature":request.temperature.unwrap_or(0.0),
            "top_p":request.top_p.unwrap_or(1.0),"reasoning":request.reasoning,
            "text":if request.text.is_null() { json!({"format":{"type":"text"}}) } else { request.text.clone() }
        });
        Self {
            id,
            response,
            sequence: 0,
            items: Default::default(),
            input_tokens: 0,
            cached_tokens: 0,
            summary: request.reasoning["summary"].is_string(),
        }
    }

    fn event(&mut self, kind: &str, mut payload: Value) -> Value {
        payload["type"] = json!(kind);
        payload["sequence_number"] = json!(self.sequence);
        self.sequence += 1;
        payload
    }

    fn add(&mut self, index: u32, value: Value, frames: &mut Vec<Value>) {
        if self.items.contains_key(&index) {
            return;
        }
        self.items.insert(
            index,
            Item {
                value: value.clone(),
                closed: false,
                content_started: false,
            },
        );
        frames.push(self.event(
            "response.output_item.added",
            json!({"output_index":index,"item":value}),
        ));
    }

    fn item_id(&self, index: u32) -> String {
        format!("{}_{}", self.id, index)
    }

    fn apply(&mut self, event: SemanticEvent) -> Vec<Value> {
        let mut frames = Vec::new();
        match event {
            SemanticEvent::ResponseStarted {
                input_tokens,
                cached_tokens,
                ..
            } => {
                self.input_tokens = input_tokens;
                self.cached_tokens = cached_tokens;
            }
            SemanticEvent::ReasoningDelta { item_index, text } => {
                self.delta(item_index, text, true, &mut frames);
            }
            SemanticEvent::OutputTextDelta { item_index, text } => {
                self.delta(item_index, text, false, &mut frames);
            }
            SemanticEvent::ToolCallAdded {
                item_index,
                call_id,
                name,
            } => {
                self.add(
                    item_index,
                    json!({
                        "id":self.item_id(item_index),"type":"function_call","status":"in_progress",
                        "call_id":call_id,"name":name,"arguments":""
                    }),
                    &mut frames,
                );
            }
            SemanticEvent::ToolCallArgsDelta {
                item_index, delta, ..
            } => {
                if let Some(item) = self.items.get_mut(&item_index).filter(|item| !item.closed) {
                    append_text(&mut item.value["arguments"], &delta);
                    let id = item.value["id"].clone();
                    frames.push(self.event(
                        "response.function_call_arguments.delta",
                        json!({"item_id":id,"output_index":item_index,"delta":delta}),
                    ));
                }
            }
            SemanticEvent::ToolCallDone {
                item_index,
                call_id,
                name,
                arguments_json,
            } => {
                if !self.items.contains_key(&item_index) {
                    frames.extend(self.apply(SemanticEvent::ToolCallAdded {
                        item_index,
                        call_id,
                        name,
                    }));
                }
                self.items.get_mut(&item_index).unwrap().value["arguments"] = json!(arguments_json);
                self.close(item_index, "completed", &mut frames);
            }
            _ => {}
        }
        frames
    }

    fn delta(&mut self, index: u32, text: String, reasoning: bool, frames: &mut Vec<Value>) {
        let id = self.item_id(index);
        let (key, part, added, delta, index_key) = if reasoning && self.summary {
            (
                "summary",
                "summary_text",
                Some("response.reasoning_summary_part.added"),
                "response.reasoning_summary_text.delta",
                "summary_index",
            )
        } else if reasoning {
            (
                "content",
                "reasoning_text",
                None,
                "response.reasoning_text.delta",
                "content_index",
            )
        } else {
            (
                "content",
                "output_text",
                Some("response.content_part.added"),
                "response.output_text.delta",
                "content_index",
            )
        };
        let value = if reasoning {
            json!({"id":id,"type":"reasoning","status":"in_progress","summary":[],"content":[]})
        } else {
            json!({"id":id,"type":"message","status":"in_progress","role":"assistant","content":[]})
        };
        self.add(index, value, frames);
        let item = self.items.get_mut(&index).unwrap();
        if item.closed {
            return;
        }
        let first = !item.content_started;
        if first {
            let mut part = json!({"type":part,"text":""});
            if !reasoning {
                part["annotations"] = json!([]);
            }
            item.value[key] = json!([part]);
            item.content_started = true;
        }
        let part = if first {
            item.value[key][0].clone()
        } else {
            Value::Null
        };
        append_text(&mut item.value[key][0]["text"], &text);
        if first && let Some(added) = added {
            frames.push(self.event(
                added,
                json!({"item_id":id,"output_index":index,index_key:0,"part":part}),
            ));
        }
        frames.push(self.event(
            delta,
            json!({"item_id":id,"output_index":index,index_key:0,"delta":text}),
        ));
    }

    fn close(&mut self, index: u32, status: &str, frames: &mut Vec<Value>) {
        let item = self.items.get_mut(&index).unwrap();
        if item.closed {
            return;
        }
        item.closed = true;
        item.value["status"] = json!(status);
        let value = item.value.clone();
        let id = &value["id"];
        match value["type"].as_str() {
            Some("function_call") => frames.push(self.event("response.function_call_arguments.done",
                json!({"item_id":id,"output_index":index,"arguments":value["arguments"],"name":value["name"]}))),
            Some(kind @ ("message" | "reasoning")) if item.content_started => {
                let (part, text_done, part_done, key) = if kind == "message" {
                    (&value["content"][0],"response.output_text.done",Some("response.content_part.done"),"content_index")
                } else if self.summary {
                    (&value["summary"][0],"response.reasoning_summary_text.done",Some("response.reasoning_summary_part.done"),"summary_index")
                } else {
                    (&value["content"][0],"response.reasoning_text.done",None,"content_index")
                };
                frames.push(self.event(text_done, json!({"item_id":id,"output_index":index,key:0,"text":part["text"]})));
                if let Some(part_done) = part_done {
                    frames.push(self.event(part_done, json!({"item_id":id,"output_index":index,key:0,"part":part})));
                }
            }
            _ => {}
        }
        frames.push(self.event(
            "response.output_item.done",
            json!({"output_index":index,"item":value}),
        ));
    }

    fn completed_items(&self) -> Vec<Value> {
        self.items
            .values()
            .map(|item| {
                let mut value = item.value.clone();
                value["status"] = json!("completed");
                value
            })
            .collect()
    }

    fn finish(&mut self, terminal: SemanticEvent) -> Vec<Value> {
        let mut frames = Vec::new();
        let (status, item_status, output, discard) = match terminal {
            SemanticEvent::Completed {
                output_tokens,
                stop_reason: StopReason::MaxOutputTokens,
                ..
            } => {
                self.response["incomplete_details"] = json!({"reason":"max_output_tokens"});
                ("incomplete", "incomplete", output_tokens, false)
            }
            SemanticEvent::Completed { output_tokens, .. } => {
                ("completed", "completed", output_tokens, false)
            }
            SemanticEvent::Interrupted {
                output_tokens,
                rolled_back_to_turn_start: true,
            } => {
                self.response["incomplete_details"] = json!({"reason":"cancelled"});
                ("incomplete", "incomplete", output_tokens, true)
            }
            SemanticEvent::Failed { code, message } => {
                self.response["error"] = json!({"code":code,"message":message});
                ("failed", "incomplete", 0, true)
            }
            _ => {
                self.response["error"] = json!({"code":"engine_contract","message":"The engine did not confirm rollback or completion"});
                ("failed", "incomplete", 0, true)
            }
        };
        if discard {
            self.items.clear();
        }
        for index in self.items.keys().copied().collect::<Vec<_>>() {
            self.close(index, item_status, &mut frames);
        }
        self.response["output"] = json!(
            self.items
                .values()
                .map(|item| &item.value)
                .collect::<Vec<_>>()
        );
        self.response["status"] = json!(status);
        self.response["usage"] = json!({
            "input_tokens":self.input_tokens,"input_tokens_details":{"cached_tokens":self.cached_tokens},
            "output_tokens":output,"output_tokens_details":{"reasoning_tokens":0},
            "total_tokens":self.input_tokens.saturating_add(output)
        });
        let response = self.response.clone();
        frames.push(self.event(&format!("response.{status}"), json!({"response":response})));
        frames
    }
}

pub(crate) async fn responses(
    State(app): State<Arc<App>>,
    request: std::result::Result<Json<Create>, JsonRejection>,
) -> Result<Response> {
    let Json(request) = request.map_err(crate::json_rejection)?;
    if !request.generate {
        return Err(invalid("generate:false requires WebSocket transport"));
    }
    let streaming = request.stream;
    let execution = start(app.clone(), request, None, app.shutdown.child_token(), None).await?;
    if streaming {
        let stream = execution.frames(false).map(|frame| {
            Ok::<_, std::convert::Infallible>(
                Event::default()
                    .event(frame.wire["type"].as_str().unwrap())
                    .data(frame.wire.to_string()),
            )
        });
        return Ok(Sse::new(stream)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(10)))
            .into_response());
    }
    let stream = execution.frames(false);
    pin_mut!(stream);
    stream
        .fold(None, |_, frame| std::future::ready(Some(frame)))
        .await
        .map(|f| Json(f.wire["response"].clone()).into_response())
        .ok_or_else(Fault::internal)
}

#[derive(Deserialize)]
pub(crate) struct Chat {
    model: String,
    messages: Vec<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Value,
    #[serde(default)]
    tools: Vec<Value>,
    #[serde(default = "auto")]
    tool_choice: Value,
    #[serde(default = "yes")]
    parallel_tool_calls: bool,
    response_format: Option<Value>,
    max_completion_tokens: Option<u64>,
    max_tokens: Option<u64>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u64>,
}

pub(crate) async fn chat(
    State(app): State<Arc<App>>,
    request: std::result::Result<Json<Chat>, JsonRejection>,
) -> Result<Response> {
    let Json(chat) = request.map_err(crate::json_rejection)?;
    if chat.messages.is_empty() {
        return Err(invalid("messages must not be empty"));
    }
    let mut tools = Vec::with_capacity(chat.tools.len());
    for tool in chat.tools {
        if tool["type"] != "function" || !tool["function"].is_object() {
            return Err(invalid("Only function tools are supported"));
        }
        let mut function = tool["function"].clone();
        function["type"] = json!("function");
        tools.push(function);
    }
    let mut tool_choice = chat.tool_choice;
    if tool_choice.is_object() && tool_choice["function"]["name"].is_string() {
        tool_choice = json!({"type":"function","name":tool_choice["function"]["name"]});
    }
    let format = chat.response_format.map(|format| {
        if format["type"] == "json_schema" && format["json_schema"].is_object() {
            let mut schema = format["json_schema"].clone();
            schema["type"] = json!("json_schema");
            schema
        } else {
            format
        }
    });
    let mut messages = Vec::new();
    for mut msg in chat.messages {
        let role = msg["role"]
            .as_str()
            .ok_or_else(|| invalid("A message is missing its role"))?;
        match role {
            "tool" => {
                messages.push(json!({"type":"function_call_output","call_id":msg["tool_call_id"],"output":msg["content"]}));
            }
            "system" | "developer" | "user" | "assistant" => {
                if let Some(parts) = msg["content"].as_array_mut() {
                    for part in parts {
                        match part["type"].as_str() {
                            Some("text") => part["type"] = json!("input_text"),
                            Some("image_url") => {
                                *part = json!({"type":"input_image","image_url":part["image_url"]["url"]})
                            }
                            _ => return Err(invalid("Unsupported message content part")),
                        }
                    }
                }
                let calls = msg.get_mut("tool_calls").map(Value::take);
                if !msg["content"].is_null() {
                    messages.push(msg);
                }
                if let Some(Value::Array(calls)) = calls {
                    for call in calls {
                        messages.push(json!({"type":"function_call","call_id":call["id"],
                            "name":call["function"]["name"],"arguments":call["function"]["arguments"]}));
                    }
                }
            }
            _ => return Err(invalid("Unsupported message role")),
        }
    }
    let request = Create {
        model: chat.model,
        input: json!(messages),
        instructions: None,
        previous_response_id: None,
        store: false,
        stream: chat.stream,
        generate: true,
        tools,
        tool_choice,
        parallel_tool_calls: chat.parallel_tool_calls,
        text: json!({"format":format}),
        max_output_tokens: chat.max_completion_tokens.or(chat.max_tokens),
        temperature: chat.temperature,
        top_p: chat.top_p,
        seed: chat.seed,
        reasoning: Value::Null,
    };
    let model = request.model.clone();
    let execution = start(app.clone(), request, None, app.shutdown.child_token(), None).await?;
    let id = execution.id.replacen("resp_", "chatcmpl-", 1);
    let created = now();
    let frames = execution.frames(false);
    if chat.stream {
        let include_usage = chat.stream_options["include_usage"] == true;
        let stream = async_stream::stream! {
            pin_mut!(frames);
            let mut tools = std::collections::BTreeMap::new();
            let mut has_tools = false;
            while let Some(Frame { wire, .. }) = frames.next().await {
                let kind = wire["type"].as_str().unwrap_or_default();
                let oi = wire["output_index"].as_u64().unwrap_or_default();
                let delta = match kind {
                    "response.created" => json!({"role":"assistant","content":""}),
                    "response.output_text.delta" => json!({"content":wire["delta"]}),
                    "response.reasoning_text.delta" | "response.reasoning_summary_text.delta" =>
                        json!({"reasoning_content":wire["delta"]}),
                    "response.output_item.added" if wire["item"]["type"] == "function_call" => {
                        has_tools = true;
                        let index = tools.len();
                        tools.insert(oi, (index, false));
                        json!({"tool_calls":[{"index":index,"id":wire["item"]["call_id"],"type":"function",
                            "function":{"name":wire["item"]["name"],"arguments":""}}]})
                    }
                    "response.function_call_arguments.delta" | "response.function_call_arguments.done" => {
                        let Some((index, seen)) = tools.get_mut(&oi) else { continue; };
                        if kind.ends_with(".done") && *seen { continue; }
                        *seen = true;
                        let args = if kind.ends_with(".done") { &wire["arguments"] } else { &wire["delta"] };
                        json!({"tool_calls":[{"index":index,"function":{"arguments":args}}]})
                    }
                    "response.failed" => {
                        yield Ok(Event::default().data(json!({"error":wire["response"]["error"]}).to_string()));
                        break;
                    }
                    "response.completed" | "response.incomplete" => {
                        let reason = chat_reason(&wire["response"], has_tools);
                        let frame = chat_chunk(&id, &model, created, json!({}), Some(reason));
                        yield Ok(Event::default().data(frame.to_string()));
                        if include_usage {
                            let usage = chat_usage(&wire["response"]["usage"]);
                            yield Ok(Event::default().data(json!({"id":id,"model":model,"created":created,
                                "object":"chat.completion.chunk","choices":[],"usage":usage}).to_string()));
                        }
                        break;
                    }
                    _ => continue,
                };
                yield Ok::<_,std::convert::Infallible>(Event::default()
                    .data(chat_chunk(&id, &model, created, delta, None).to_string()));
            }
            yield Ok(Event::default().data("[DONE]"));
        };
        return Ok(Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response());
    }
    pin_mut!(frames);
    let final_frame = frames
        .fold(None, |_, frame| std::future::ready(Some(frame)))
        .await
        .ok_or_else(Fault::internal)?;
    let response = &final_frame.wire["response"];
    if response["status"] == "failed" {
        return Ok((
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error":response["error"]})),
        )
            .into_response());
    }
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tools = Vec::new();
    for item in response["output"].as_array().into_iter().flatten() {
        match item["type"].as_str() {
            Some("message") => {
                text.push_str(item["content"][0]["text"].as_str().unwrap_or_default())
            }
            Some("reasoning") => {
                reasoning.push_str(item["content"][0]["text"].as_str().unwrap_or_default())
            }
            Some("function_call") => tools.push(json!({"id":item["call_id"],"type":"function",
                "function":{"name":item["name"],"arguments":item["arguments"]}})),
            _ => {}
        }
    }
    let reason = chat_reason(response, !tools.is_empty());
    let mut message = json!({"role":"assistant","content":if text.is_empty() && !tools.is_empty() {
        Value::Null
    } else { json!(text) }});
    if !tools.is_empty() {
        message["tool_calls"] = json!(tools);
    }
    if !reasoning.is_empty() {
        message["reasoning_content"] = json!(reasoning);
    }
    Ok(Json(
        json!({"id":id,"object":"chat.completion","created":created,"model":model,
        "choices":[{"index":0,"message":message,"finish_reason":reason}],
        "usage":chat_usage(&response["usage"])}),
    )
    .into_response())
}

fn chat_reason(response: &Value, tools: bool) -> &'static str {
    if response["incomplete_details"]["reason"] == "max_output_tokens" {
        "length"
    } else if tools {
        "tool_calls"
    } else {
        "stop"
    }
}

fn chat_usage(usage: &Value) -> Value {
    json!({"prompt_tokens":usage["input_tokens"],"completion_tokens":usage["output_tokens"],
        "total_tokens":usage["total_tokens"],"prompt_tokens_details":usage["input_tokens_details"],
        "completion_tokens_details":usage["output_tokens_details"]})
}

fn chat_chunk(id: &str, model: &str, created: i64, delta: Value, reason: Option<&str>) -> Value {
    json!({"id":id,"object":"chat.completion.chunk","created":created,"model":model,
        "choices":[{"index":0,"delta":delta,"finish_reason":reason}]})
}
