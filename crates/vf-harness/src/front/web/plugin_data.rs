//! Short-lived data tickets. The host authenticates all routes, including reads.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::extract::{OriginalUri, Path, State};
use axum::http::{Method, StatusCode, header};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot, watch};
use uuid::Uuid;
use vf_harness_proto::events::ServerEvent;
use vf_harness_proto::tree::SessionAddr;

use super::AppState;
use crate::ext::services::{Daemon, Prepared, ServiceGrant};
use crate::kernel::{Cursor, SessionKernel};

const MAX_TICKETS: usize = 32;
const LIFETIME: Duration = Duration::from_secs(300);
const FORBIDDEN: StatusCode = StatusCode::FORBIDDEN;
type Result<T> = std::result::Result<T, StatusCode>;
pub(super) type Tickets = Arc<Mutex<HashMap<String, Ticket>>>;

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route(
            "/v1/sessions/{session}/branches/{branch}/plugins/{id}/data-token",
            post(issue),
        )
        .route("/plugin-data/{token}/{*path}", get(read))
        .route("/plugin-data/{token}", delete(revoke))
        .layer(axum::middleware::map_response(
            |mut response: axum::response::Response| async move {
                let headers = response.headers_mut();
                headers.insert(header::CACHE_CONTROL, "no-store".parse().unwrap());
                headers.insert(header::REFERRER_POLICY, "no-referrer".parse().unwrap());
                headers.insert(header::X_CONTENT_TYPE_OPTIONS, "nosniff".parse().unwrap());
                headers.insert(
                    header::CONTENT_SECURITY_POLICY,
                    "default-src 'none'; sandbox".parse().unwrap(),
                );
                response
            },
        ))
}

struct Request {
    path: String,
    reply: oneshot::Sender<Result<Value>>,
}

pub(super) struct Ticket {
    requests: mpsc::Sender<Request>,
    stop: watch::Sender<bool>,
    ended: watch::Receiver<bool>,
}

struct Scope {
    kernel: SessionKernel,
    addr: SessionAddr,
    id: String,
    revision: u64,
    grant: ServiceGrant,
}

impl Scope {
    fn new(kernel: SessionKernel, addr: SessionAddr, id: String) -> Result<Self> {
        let revision = kernel
            .plugin_grant_revision(&addr, &id)
            .map_err(|_| FORBIDDEN)?;
        let grant = kernel
            .pin_workspace(&addr)
            .map_err(|_| FORBIDDEN)?
            .service_grant(&id)
            .ok_or(FORBIDDEN)?;
        Ok(Self {
            kernel,
            addr,
            id,
            revision,
            grant,
        })
    }

    async fn check(self: &Arc<Self>, prepare: bool) -> Result<Option<Prepared>> {
        let scope = self.clone();
        tokio::task::spawn_blocking(move || {
            let command = prepare
                .then(|| scope.grant.prepare())
                .transpose()
                .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
            let current = Self::new(scope.kernel.clone(), scope.addr.clone(), scope.id.clone())?;
            if scope.revision != current.revision || !scope.grant.matches(&current.grant) {
                return Err(FORBIDDEN);
            }
            Ok(command)
        })
        .await
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?
    }

    // The main branch receives session-wide disable events even for a freshly forked branch.
    // Stop an idle peer as well as refusing the next read.
    async fn revoked(self: &Arc<Self>) {
        let main = SessionAddr {
            session: self.addr.session.clone(),
            branch: "main".into(),
        };
        let Ok(mut events) = self.kernel.subscribe(&main, Cursor::Live) else {
            return;
        };
        while let Some(event) = events.next().await {
            if matches!(event.ev, ServerEvent::DocPatch {scope, plugin_id, ..}
                if scope == "plugin_trust" && plugin_id == self.id)
                && self.check(false).await.is_err()
            {
                return;
            }
        }
    }

    async fn serve(
        self: Arc<Self>,
        mut requests: mpsc::Receiver<Request>,
        stop: watch::Receiver<bool>,
        daemon: &mut Option<Daemon>,
    ) {
        while let Some(request) = requests.recv().await {
            if request.reply.is_closed() {
                continue;
            }
            let result = async {
                if let Some(command) = self.check(daemon.is_none()).await? {
                    // DELETE takes the write side. Nothing in the blocking job can spawn.
                    let revoked = stop.borrow();
                    if *revoked {
                        return Err(FORBIDDEN);
                    }
                    *daemon = Some(
                        command
                            .spawn()
                            .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?,
                    );
                }
                let data = daemon
                    .as_mut()
                    .expect("authorized peer")
                    .get(&request.path)
                    .await
                    .map_err(|_| StatusCode::BAD_GATEWAY)?;
                self.check(false).await?;
                Ok(data)
            }
            .await;
            let failed = result.is_err();
            let _ = request.reply.send(result);
            if failed {
                break;
            }
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Empty {}

async fn issue(
    State(state): State<AppState>,
    Path((session, branch, id)): Path<(String, String, String)>,
    Json(_): Json<Empty>,
) -> Result<Json<Value>> {
    let scope = tokio::task::spawn_blocking(move || {
        Scope::new(state.kernel, SessionAddr { session, branch }, id)
    })
    .await
    .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)??;
    let weak = Arc::downgrade(&state.data_tickets);
    let mut tickets = state
        .data_tickets
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if tickets.len() >= MAX_TICKETS {
        return Err(StatusCode::TOO_MANY_REQUESTS);
    }
    let token = Uuid::new_v4().simple().to_string();
    let key = token.clone();
    let (requests, receiver) = mpsc::channel(8);
    let (stop, mut stopped) = watch::channel(false);
    let (confirm, ended) = watch::channel(false);
    tokio::spawn(async move {
        let scope = Arc::new(scope);
        let mut daemon = None;
        let launch_gate = stopped.clone();
        tokio::select! {
            _ = stopped.changed() => {}
            _ = tokio::time::sleep(LIFETIME) => {}
            _ = scope.revoked() => {}
            _ = scope.clone().serve(receiver, launch_gate, &mut daemon) => {}
        }
        let result = match daemon {
            Some(peer) => peer.stop().await,
            None => Ok(()),
        };
        if let Err(err) = &result {
            eprintln!("could not reap a service: {err}");
        }
        confirm.send_replace(result.is_ok());
        if let Some(tickets) = weak.upgrade() {
            tickets
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .remove(&key);
        }
    });
    tickets.insert(
        token.clone(),
        Ticket {
            requests,
            stop,
            ended,
        },
    );
    Ok(Json(json!({"token": token})))
}

async fn revoke(State(state): State<AppState>, Path(token): Path<String>) -> StatusCode {
    let ticket = state
        .data_tickets
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&token)
        .map(|ticket| (ticket.stop.clone(), ticket.ended.clone()));
    if let Some((stop, mut ended)) = ticket {
        stop.send_replace(true);
        if ended.changed().await.is_err() || !*ended.borrow() {
            return StatusCode::SERVICE_UNAVAILABLE;
        }
    }
    StatusCode::NO_CONTENT
}

async fn read(
    State(state): State<AppState>,
    method: Method,
    OriginalUri(uri): OriginalUri,
    Path((token, path)): Path<(String, String)>,
) -> Result<Json<Value>> {
    if method != Method::GET
        || uri.query().is_some()
        || path.len() > 1024
        || uri.path() != format!("/plugin-data/{token}/{path}")
        || path.split('/').any(|part| {
            matches!(part, "" | "." | "..")
                || !part
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"._-~".contains(&byte))
        })
    {
        return Err(StatusCode::BAD_REQUEST);
    }
    let (reply, response) = oneshot::channel();
    state
        .data_tickets
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&token)
        .filter(|ticket| !*ticket.stop.borrow())
        .ok_or(FORBIDDEN)?
        .requests
        .try_send(Request { path, reply })
        .map_err(|err| match err {
            mpsc::error::TrySendError::Full(_) => StatusCode::TOO_MANY_REQUESTS,
            mpsc::error::TrySendError::Closed(_) => FORBIDDEN,
        })?;
    let data = response.await.map_err(|_| FORBIDDEN)??;
    if state
        .data_tickets
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&token)
        .is_none_or(|ticket| *ticket.stop.borrow())
    {
        return Err(FORBIDDEN);
    }
    Ok(Json(data))
}
