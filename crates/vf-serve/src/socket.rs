use std::{collections::VecDeque, sync::Arc, time::Duration};

use axum::extract::{
    State, WebSocketUpgrade,
    ws::{Message, WebSocket},
};
use axum::response::{IntoResponse, Response};
use futures_util::{Stream, StreamExt};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::{
    App,
    backend::{Fault, FaultStage, Result},
    text_api::{self, Create, Ephemeral, Frame},
};

pub(crate) async fn upgrade(
    State(app): State<Arc<App>>,
    ws: std::result::Result<
        WebSocketUpgrade,
        axum::extract::ws::rejection::WebSocketUpgradeRejection,
    >,
) -> Result<Response> {
    if !app.config.websocket {
        return Err(Fault::new("websocket_disabled", "Use POST /v1/responses"));
    }
    let ws = ws.map_err(|_| Fault::new("upgrade_required", "WebSocket upgrade required"))?;
    let size = app.config.max_request_bytes;
    let slot = app
        .sockets
        .clone()
        .try_acquire_owned()
        .map_err(|_| Fault::new("lane_limit", "The connection limit has been reached"))?;
    let tracked = app.tasks.token();
    Ok(ws
        .max_message_size(size)
        .max_frame_size(size)
        .on_upgrade(move |socket| async move {
            let _slot = slot;
            let _tracked = tracked;
            connection(app, socket).await;
        })
        .into_response())
}

async fn send(socket: &mut WebSocket, value: Value) -> bool {
    tokio::time::timeout(
        Duration::from_secs(5),
        socket.send(Message::Text(value.to_string().into())),
    )
    .await
    .is_ok_and(|result| result.is_ok())
}

fn error(fault: Fault) -> Value {
    let status = fault.status();
    let (error, _) = crate::fault_error_object(
        fault.code,
        &fault.message,
        &fault.pointer,
        status,
        fault.retryable,
        fault.retry_after_seconds,
        fault.stage,
    );
    json!({"type":"error","status":status.as_u16(),"error":error})
}

enum Input {
    Create(Create),
    Interrupt(String),
    Fault(Fault),
    Ignore,
    Close,
}

fn parse(message: Option<std::result::Result<Message, axum::Error>>) -> Input {
    let payload = match message {
        Some(Ok(Message::Text(payload))) => payload,
        Some(Ok(Message::Binary(_))) => {
            return Input::Fault(text_api::invalid("Use JSON text frames"));
        }
        Some(Ok(Message::Ping(_) | Message::Pong(_))) => return Input::Ignore,
        _ => return Input::Close,
    };
    let Ok(value) = serde_json::from_str::<Value>(&payload) else {
        return Input::Fault(text_api::invalid("Invalid JSON message"));
    };
    if value.get("stream_id").is_some_and(|value| !value.is_null()) {
        return Input::Fault(Fault::new(
            "unsupported_named_stream",
            "Use the default response stream",
        ));
    }
    match value["type"].as_str() {
        Some("response.create") => {
            if value["background"].as_bool() == Some(true) {
                return Input::Fault(Fault::new(
                    "unsupported_background",
                    "Use an active response stream",
                ));
            }
            match serde_json::from_value::<Create>(value) {
                Ok(create) => match text_api::parse_text_precision(&create.precision) {
                    Ok(_) => Input::Create(create),
                    Err(fault) => Input::Fault(fault),
                },
                Err(_) => Input::Fault(text_api::invalid("Invalid response.create payload")),
            }
        }
        Some("response.interrupt" | "response.cancel") => {
            if !value["mode"].is_null() && value["mode"] != "discard_partial_items" {
                return Input::Fault(Fault::new(
                    "unsupported_interrupt_mode",
                    "Use discard_partial_items",
                ));
            }
            value["response_id"]
                .as_str()
                .map(|id| Input::Interrupt(id.into()))
                .unwrap_or_else(|| Input::Fault(text_api::invalid("response_id is required")))
        }
        Some("response.steer") => {
            Input::Fault(Fault::new("unsupported_steer", "Steering is unavailable"))
        }
        _ => Input::Fault(Fault::new(
            "unsupported_event",
            "Unsupported WebSocket event",
        )),
    }
}

type Frames = std::pin::Pin<Box<dyn Stream<Item = Frame> + Send>>;

fn execute(
    app: Arc<App>,
    request: Create,
    last: Option<Arc<Ephemeral>>,
    token: CancellationToken,
    scope: Arc<crate::EphemeralScope>,
) -> impl Stream<Item = Frame> + Send {
    async_stream::stream! {
        match text_api::start(app, request, last, token, Some(scope)).await {
            Ok(execution) => {
                let frames = execution.frames(true);
                futures_util::pin_mut!(frames);
                while let Some(frame) = frames.next().await { yield frame; }
            }
            Err(fault) => yield Frame { wire: error(fault), ephemeral: None, stop_reason: None },
        }
    }
}

async fn connection(app: Arc<App>, mut socket: WebSocket) {
    let scope = Arc::new(crate::EphemeralScope::new(&app));
    let mut last = None;
    let mut last_interrupted = None;
    let mut queue = VecDeque::with_capacity(4);
    let mut active: Option<Frames> = None;
    let mut active_id = None;
    let mut interrupt_requested = false;
    let mut token = app.abort_inflight.child_token();
    let _cancel_connection = crate::coordinator::CancelOnDrop(token.clone());
    loop {
        if active.is_none() && app.draining.is_cancelled() {
            while queue.pop_front().is_some() {
                if !send(
                    &mut socket,
                    error(
                        Fault::new("device_unavailable", "The server is draining").with_retry(
                            true,
                            Some(5),
                            FaultStage::ServerDraining,
                        ),
                    ),
                )
                .await
                {
                    return;
                }
            }
            let _ = tokio::time::timeout(Duration::from_secs(5), socket.send(Message::Close(None))).await;
            break;
        }
        if active.is_none()
            && let Some(request) = queue.pop_front()
        {
            token = _cancel_connection.0.child_token();
            active = Some(Box::pin(execute(
                app.clone(),
                request,
                last.clone(),
                token.clone(),
                scope.clone(),
            )));
            active_id = None;
            interrupt_requested = false;
        }
        tokio::select! {
            _ = app.abort_inflight.cancelled() => break,
            _ = app.draining.cancelled(), if active.is_none() => continue,
            message = socket.recv() => {
                match parse(message) {
                    Input::Create(_) if app.draining.is_cancelled() => {
                        if !send(
                            &mut socket,
                            error(
                                Fault::new("device_unavailable", "The server is draining")
                                    .with_retry(true, Some(5), FaultStage::ServerDraining),
                            ),
                        )
                        .await
                        {
                            break;
                        }
                    }
                    Input::Create(request) if queue.len() < 4 => queue.push_back(request),
                    Input::Create(_) => {
                        if !send(&mut socket, error(Fault::new("queue_full", "The waiting queue is full"))).await { break; }
                    }
                    Input::Interrupt(id) => {
                        let matches = active_id.as_ref() == Some(&id);
                        if matches {
                            // Acknowledge rollback after the engine confirms it.
                            token.cancel();
                            interrupt_requested = true;
                        } else {
                            let replay = last_interrupted.as_ref() == Some(&id);
                            let mut ack = json!({"type":if replay {"response.interrupt.accepted"}
                                else {"response.interrupt.failed"}, "response_id":id});
                            if !replay { ack["error"] = json!({"code":"response_not_active","message":"No matching active response"}); }
                            if !send(&mut socket, ack).await { break; }
                        }
                    }
                    Input::Fault(fault) => if !send(&mut socket, error(fault)).await { break; },
                    Input::Ignore => {}
                    Input::Close => break,
                }
            }
            frame = async { active.as_mut().unwrap().next().await }, if active.is_some() => {
                let Some(frame) = frame else { active = None; active_id = None; continue; };
                let kind = frame.wire["type"].as_str().unwrap_or_default();
                if kind == "response.created" {
                    active_id = frame.wire["response"]["id"].as_str().map(str::to_owned);
                }
                let terminal = matches!(kind, "response.completed" | "response.incomplete" | "response.failed" | "error");
                if terminal {
                    if interrupt_requested {
                        let rolled_back = frame.wire["response"]["incomplete_details"]["reason"] == "cancelled";
                        let mut ack = json!({
                            "type": if rolled_back { "response.interrupt.accepted" } else { "response.interrupt.failed" },
                            "response_id": active_id
                        });
                        if rolled_back { last_interrupted = active_id.clone(); }
                        else { ack["error"] = json!({"code":"interrupt_not_committed","message":"Rollback was not confirmed"}); }
                        if !send(&mut socket, ack).await { break; }
                    }
                    if let Some(ephemeral) = frame.ephemeral {
                        last = Some(ephemeral);
                    } else if kind == "response.completed" {
                        last = None;
                    }
                    active = None;
                    active_id = None;
                }
                if !send(&mut socket, frame.wire).await { break; }
            }
        }
    }
}
