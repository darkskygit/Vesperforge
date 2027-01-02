use crate::http_sse::SseStreamExit;
use crate::image_io;
use serde_json::Value;
use std::time::{Duration, Instant};
use vf_harness_proto::events::{BtwFrame, Envelope};
use vf_web::app::{UiEvent, VfWebApp};
use vf_web::composer::AttachmentUploadState;
use vf_web::state::{ClientIntent, ConnectionStatus};

use super::fetch::{
    extract_error_message, push_danger_toast, set_connection_connected, wall_now_ms,
};
use super::{
    EVENT_NEEDS_RENDER, EVENT_REFRESH_DIFF, HostEffect, HttpOutcome, LiveTransport, StreamSlot,
    TEAM_EVENT_NEEDS_SNAPSHOT, TransportEvent, TransportEventInner,
};

impl LiveTransport {
    /// Handles one `TransportEvent` on the main UI thread. Returns `true` when the UI should redraw.
    pub fn handle_event(&mut self, app: &mut VfWebApp, event: TransportEvent) -> bool {
        let redraw = match event.0 {
            TransportEventInner::BtwFrame { req, frame } => {
                if matches!(frame, BtwFrame::Done { .. } | BtwFrame::Error { .. }) {
                    self.btw_streams.remove(&req);
                }
                self.dispatch_and_execute(app, UiEvent::BtwFrame { req, frame });
                true
            }
            TransportEventInner::BtwFailed { req, message } => {
                self.btw_streams.remove(&req);
                self.dispatch_and_execute(app, UiEvent::BtwFailed { req, message });
                true
            }
            TransportEventInner::SseOpened { g, slot, stream_id }
                if self.is_current_stream(g, slot, stream_id) =>
            {
                if matches!(
                    slot,
                    StreamSlot::MainBranch | StreamSlot::MainTeam | StreamSlot::MainGlobal
                ) {
                    self.failed_images.clear();
                    set_connection_connected(app);
                }
                if matches!(slot, StreamSlot::MainBranch | StreamSlot::MainGlobal) {
                    self.dispatch_and_execute(app, UiEvent::EventStreamOpened);
                }
                true
            }
            TransportEventInner::SseActivity { g, slot, stream_id }
                if self.is_current_stream(g, slot, stream_id) =>
            {
                matches!(
                    slot,
                    StreamSlot::MainBranch | StreamSlot::MainTeam | StreamSlot::MainGlobal
                ) && set_connection_connected(app)
            }
            TransportEventInner::SseReconnecting {
                g,
                slot,
                stream_id,
                retry_in_s,
            } if self.is_current_stream(g, slot, stream_id) => {
                if !matches!(
                    slot,
                    StreamSlot::MainBranch | StreamSlot::MainTeam | StreamSlot::MainGlobal
                ) {
                    return false;
                }
                if matches!(app.state.connection, ConnectionStatus::Connected)
                    || app.plugin_offline_since_ms.is_none()
                {
                    app.plugin_offline_since_ms = Some(wall_now_ms());
                }
                app.snap_surface_motion();
                app.state.connection = ConnectionStatus::Reconnecting { retry_in_s };
                true
            }
            TransportEventInner::SseEvent {
                g,
                slot,
                stream_id,
                session_uid,
                data,
            } if self.is_current_stream(g, slot, stream_id) => match slot {
                StreamSlot::MainBranch | StreamSlot::TeamLead => {
                    let Ok(env) = serde_json::from_str::<Envelope>(&data) else {
                        return false;
                    };
                    if slot == StreamSlot::TeamLead
                        && app.team.as_ref().is_some_and(|t| {
                            env.addr.session != t.snapshot.lead || env.addr.branch != "main"
                        })
                    {
                        return false;
                    }
                    let flags = app.ingest_wire_event(env);
                    if (flags & vf_web::app::EVENT_RESYNC_BRANCH) != 0 {
                        if slot == StreamSlot::TeamLead {
                            if let Some(tid) = app.active_team_id() {
                                self.load_team_snapshot(app, tid, false);
                            }
                        } else if !session_uid.is_empty() {
                            let b = app.state.active_branch_id().unwrap_or("main").to_owned();
                            self.load_branch_snapshot(
                                app,
                                &session_uid,
                                &b,
                                super::fetch::AfterLoad::Nothing,
                            );
                        }
                    }
                    if slot == StreamSlot::MainBranch
                        && (flags & EVENT_REFRESH_DIFF) != 0
                        && !session_uid.is_empty()
                    {
                        self.fetch_session_diff_and_worktree(g, &session_uid, true);
                    }
                    (flags & EVENT_NEEDS_RENDER) != 0
                }
                StreamSlot::MainTeam => {
                    let Ok(ev) = serde_json::from_str::<vf_web::app::team::TeamEvent>(&data) else {
                        return false;
                    };
                    let flags = app.ingest_team_event(ev);
                    if (flags & TEAM_EVENT_NEEDS_SNAPSHOT) != 0
                        && let Some(tid) = app.active_team_id()
                    {
                        self.load_team_snapshot(app, tid, true);
                    }
                    if (flags & EVENT_NEEDS_RENDER) != 0
                        && let Some(puid) = app.active_member_peek().map(str::to_owned)
                        && self
                            .last_peek_refresh
                            .is_none_or(|t| t.elapsed() >= Duration::from_secs(1))
                    {
                        self.last_peek_refresh = Some(Instant::now());
                        self.execute_one(
                            app,
                            ClientIntent::LoadMemberPeek { session_uid: puid },
                            g,
                        );
                    }
                    (flags & EVENT_NEEDS_RENDER) != 0
                }
                StreamSlot::MainGlobal => {
                    serde_json::from_str::<vf_harness_proto::events::PluginViewPatch>(&data)
                        .is_ok_and(|patch| app.ingest_global_plugin_patch(patch))
                }
                StreamSlot::MemberPeek => {
                    serde_json::from_str::<Envelope>(&data).is_ok_and(|env| {
                        let f = app.ingest_peek_event(&session_uid, env);
                        if (f & vf_web::app::EVENT_RESYNC_BRANCH) != 0 {
                            self.execute_one(app, ClientIntent::LoadMemberPeek { session_uid }, g);
                        }
                        f != 0
                    })
                }
            },
            TransportEventInner::SseClosed {
                g,
                slot,
                stream_id,
                exit,
            } if self.is_current_stream(g, slot, stream_id) => match exit {
                Ok(SseStreamExit::HttpError { status: 401, .. }) => {
                    self.require_sign_in(app, g);
                    true
                }
                Ok(SseStreamExit::HttpError { status, body })
                    if matches!(
                        slot,
                        StreamSlot::MainBranch
                            | StreamSlot::MainTeam
                            | StreamSlot::MainGlobal
                            | StreamSlot::TeamLead
                    ) =>
                {
                    self.show_connection_error(
                        app,
                        g,
                        status,
                        extract_error_message(&body, status),
                    );
                    true
                }
                _ => false,
            },
            TransportEventInner::HttpDone {
                g,
                scope,
                bypass_fence,
                settle_on_401,
                on_stale,
                settle,
                response,
            } => {
                let out = match response {
                    Ok(r) => HttpOutcome {
                        ok: r.ok(),
                        status: r.status,
                        text: r.text(),
                    },
                    Err(e) => HttpOutcome {
                        ok: false,
                        status: 0,
                        text: e,
                    },
                };
                if !bypass_fence && !self.check_fence(app, g, &scope) {
                    return on_stale.is_some_and(|f| f(self, app, out));
                }
                let unauth = out.status == 401;
                let mut changed = (!unauth || settle_on_401) && settle(self, app, out);
                if unauth {
                    self.require_sign_in(app, g);
                    changed = true;
                }
                changed
            }
            TransportEventInner::BlobUploadProgress { id, progress_pct } => {
                let Some(u) = self.pending_uploads.get(&id) else {
                    return false;
                };
                if !app
                    .composer
                    .has_attachment(&u.session_uid, &u.branch_id, &id)
                {
                    self.pending_uploads.remove(&id);
                    return false;
                }
                app.composer.update_attachment_state(
                    &u.session_uid,
                    &u.branch_id,
                    &id,
                    AttachmentUploadState::Uploading { progress_pct },
                );
                true
            }
            TransportEventInner::BlobUploadDone {
                id,
                generation,
                response,
            } => {
                let Some((sid, bid)) = self
                    .pending_uploads
                    .get(&id)
                    .map(|u| (u.session_uid.clone(), u.branch_id.clone()))
                else {
                    return false;
                };
                if !app.composer.has_attachment(&sid, &bid, &id) {
                    self.pending_uploads.remove(&id);
                    return false;
                }
                match response {
                    Ok(resp) if resp.ok() => {
                        let hash = serde_json::from_str::<Value>(&resp.text())
                            .ok()
                            .and_then(|v| {
                                v.get("hash").and_then(Value::as_str).map(ToOwned::to_owned)
                            })
                            .unwrap_or_default();
                        if image_io::is_valid_blob_hash(&hash) {
                            self.pending_uploads.remove(&id);
                            app.composer.update_attachment_state(
                                &sid,
                                &bid,
                                &id,
                                AttachmentUploadState::Ready { recipe_hash: hash },
                            );
                        } else {
                            app.composer.update_attachment_state(
                                &sid,
                                &bid,
                                &id,
                                AttachmentUploadState::Failed {
                                    message: "Invalid blob upload response".to_owned(),
                                },
                            );
                        }
                    }
                    Ok(resp) => {
                        let msg = extract_error_message(&resp.text(), resp.status);
                        app.composer.update_attachment_state(
                            &sid,
                            &bid,
                            &id,
                            AttachmentUploadState::Failed { message: msg },
                        );
                        if resp.status == 401 {
                            self.require_sign_in(app, generation);
                        }
                    }
                    Err(err) => {
                        app.composer.update_attachment_state(
                            &sid,
                            &bid,
                            &id,
                            AttachmentUploadState::Failed { message: err },
                        );
                    }
                }
                true
            }
            TransportEventInner::ImageDecoded {
                hash,
                full,
                width,
                height,
                bgra,
            } => {
                self.in_flight_images.remove(&(hash.clone(), full));
                self.loaded_images.insert((hash.clone(), full));
                self.pending_effects.push(HostEffect::SetImageBgra {
                    hash,
                    width,
                    height,
                    bgra,
                });
                true
            }
            TransportEventInner::ImageFetchFailed {
                hash,
                full,
                generation,
                unauthorized,
            } => {
                self.in_flight_images.remove(&(hash.clone(), full));
                if unauthorized {
                    self.require_sign_in(app, generation);
                    true
                } else {
                    self.failed_images.insert(hash);
                    false
                }
            }
            TransportEventInner::CopyImageDone {
                generation,
                unauthorized,
                result,
            } => match result {
                Ok(png_bytes) => {
                    self.pending_effects
                        .push(HostEffect::CopyImagePng { png_bytes });
                    false
                }
                Err(msg) => {
                    push_danger_toast(app, &msg);
                    if unauthorized {
                        self.require_sign_in(app, generation);
                    }
                    true
                }
            },
            TransportEventInner::DownloadBlobDone {
                generation,
                unauthorized,
                file_name,
                result,
            } => match result {
                Ok(bytes) => {
                    self.pending_effects
                        .push(HostEffect::SaveFile { file_name, bytes });
                    false
                }
                Err(msg) => {
                    push_danger_toast(app, &msg);
                    if unauthorized {
                        self.require_sign_in(app, generation);
                    }
                    true
                }
            },
            _ => false,
        };
        self.sync_member_peek(app);
        redraw
    }
}
