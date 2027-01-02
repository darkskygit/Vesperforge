use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::Duration;

use serde_json::{Value, json};
use vf_gpui::theme::ThemeMode;
use vf_harness_proto::events::{ApprovalDecision, ApprovalId, Envelope, ServerEvent};
use vf_harness_proto::tree::{Node, NodeKind, SessionAddr};
use vf_web::app::VfWebApp;
use vf_web::composer::{AttachmentUploadState, SendTarget};
use vf_web::state::{
    ClientIntent, ConnectionStatus, PluginRegistration, SandboxDecisionState, SubmitKind,
};

use super::{FenceScope, HostEffect, LiveTransport, PendingUploadFile, TransportEvent};

struct LoopbackHarness {
    seq: u64,
    next_node_id: i64,
    nodes: Vec<Node>,
    subscribers: Vec<TcpStream>,
    history: Vec<(u64, String)>,
    commands: Vec<Value>,
    sse_connects: usize,
    tree_previews: usize,
    last_event_ids: Vec<String>,
    drop_first_sse: bool,
    quiet_sse: bool,
    blobs: HashMap<String, (Vec<u8>, String)>,
    fail_next_blob_posts: usize,
    empty_hash_next_blob_posts: usize,
    blob_gets: usize,
    required_token: Option<String>,
    logout_auth_headers: Vec<Option<String>>,
    request_auth_headers: Vec<(String, Option<String>)>,
    plugin_posts: Vec<(String, Value)>,
}

fn sse_chunk(payload: &str) -> String {
    format!("{:x}\r\n{payload}\r\n", payload.len())
}

fn parse_after_query(path: &str) -> u64 {
    path.split_once('?')
        .into_iter()
        .flat_map(|(_, q)| q.split('&'))
        .find_map(|pair| pair.strip_prefix("after="))
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0)
}

impl LoopbackHarness {
    fn new(drop_first_sse: bool) -> Self {
        Self {
            seq: 1,
            next_node_id: 10,
            nodes: Vec::new(),
            subscribers: Vec::new(),
            history: Vec::new(),
            commands: Vec::new(),
            sse_connects: 0,
            tree_previews: 0,
            last_event_ids: Vec::new(),
            drop_first_sse,
            quiet_sse: false,
            blobs: HashMap::new(),
            fail_next_blob_posts: 0,
            empty_hash_next_blob_posts: 0,
            blob_gets: 0,
            required_token: None,
            logout_auth_headers: Vec::new(),
            request_auth_headers: Vec::new(),
            plugin_posts: Vec::new(),
        }
    }

    fn path_snapshot_json(&self, sid: &str, bid: &str) -> String {
        json!({
            "addr": { "session": sid, "branch": bid },
            "title": "Sync Test",
            "head": self.nodes.last().map(|n| n.id),
            "rev": 1,
            "last_seq": self.seq,
            "nodes": self.nodes,
            "run": null,
        })
        .to_string()
    }

    fn team_snapshot_json(&self) -> String {
        json!({
            "team": 7,
            "lead": "sess-1",
            "last_seq": 1,
            "members": [
                {
                    "session": "sess-1",
                    "name": "Lead",
                    "lead": true,
                    "status": "active",
                    "context_used": 40000,
                    "context_effective": 120000,
                    "context_window": 200000,
                    "context_ratio": 60
                },
                {
                    "session": "sess-worker-reject",
                    "name": "Scout",
                    "status": "active",
                    "context_used": 60000,
                    "context_effective": 120000,
                    "context_window": 200000,
                    "context_ratio": 60
                }
            ]
        })
        .to_string()
    }

    fn broadcast(&mut self, ev: ServerEvent) -> u64 {
        self.seq += 1;
        let seq = self.seq;
        let env = Envelope {
            addr: SessionAddr {
                session: "sess-1".to_owned(),
                branch: "main".to_owned(),
            },
            run: None,
            seq: Some(seq),
            ev,
        };
        let Ok(payload) = serde_json::to_string(&env) else {
            return seq;
        };
        let frame = format!("id: {seq}\ndata: {payload}\n\n");
        let chunk = sse_chunk(&frame);
        self.history.push((seq, chunk.clone()));
        self.subscribers
            .retain_mut(|s| s.write_all(chunk.as_bytes()).is_ok() && s.flush().is_ok());
        seq
    }
}

fn spawn_loopback_harness(drop_first_sse: bool) -> (String, Arc<Mutex<LoopbackHarness>>) {
    let Ok(listener) = TcpListener::bind("127.0.0.1:0") else {
        panic!("bind loopback")
    };
    let Ok(addr) = listener.local_addr() else {
        panic!("local addr")
    };
    let state = Arc::new(Mutex::new(LoopbackHarness::new(drop_first_sse)));
    let st_c = Arc::clone(&state);
    thread::spawn(move || {
        for incoming in listener.incoming() {
            let Ok(stream) = incoming else { break };
            let st = Arc::clone(&st_c);
            thread::spawn(move || handle_conn(stream, st));
        }
    });
    (format!("http://{addr}"), state)
}

fn handle_conn(stream: TcpStream, state: Arc<Mutex<LoopbackHarness>>) {
    let mut reader = BufReader::new(stream);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let mut parts = req_line.split_whitespace();
    let (method, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    let (mut content_len, mut last_event_id, mut content_type, mut auth_header) = (
        0usize,
        None::<String>,
        "application/octet-stream".to_owned(),
        None::<String>,
    );
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
            if k.eq_ignore_ascii_case("last-event-id") {
                last_event_id = Some(v.trim().to_owned());
            }
            if k.eq_ignore_ascii_case("content-type") {
                content_type = v.trim().to_owned();
            }
            if k.eq_ignore_ascii_case("authorization") {
                auth_header = Some(v.trim().to_owned());
            }
        }
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 && reader.read_exact(&mut body).is_err() {
        return;
    }
    let mut sock = reader.into_inner();
    if method == "POST" && path == "/auth/logout?app=true" {
        if let Ok(mut g) = state.lock() {
            g.logout_auth_headers.push(auth_header);
        }
        let _ = sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
        return;
    }
    if let Ok(mut g) = state.lock() {
        g.request_auth_headers
            .push((path.to_owned(), auth_header.clone()));
        if method == "POST" && path.starts_with("/v1/plugins/") {
            let body = serde_json::from_slice(&body).unwrap_or_default();
            g.plugin_posts.push((path.to_owned(), body));
        }
    }
    let unauthorized = state.lock().ok().is_some_and(|s| {
        s.required_token
            .as_deref()
            .is_some_and(|tok| auth_header.as_deref() != Some(format!("Bearer {tok}").as_str()))
    });
    if unauthorized {
        let _ = sock.write_all(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n");
        return;
    }
    let send_json = |s: &mut TcpStream, j: &str| {
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{j}",
            j.len()
        );
        let _ = s.write_all(resp.as_bytes());
    };

    if method == "GET" && path == "/v1/sessions/sess-1/branches/main" {
        let j = state
            .lock()
            .map(|s| s.path_snapshot_json("sess-1", "main"))
            .unwrap_or_default();
        send_json(&mut sock, &j);
        return;
    }
    if method == "GET" && path == "/v1/sessions/sess-2/branches/main" {
        let j = state
            .lock()
            .map(|s| s.path_snapshot_json("sess-2", "main"))
            .unwrap_or_default();
        send_json(&mut sock, &j);
        return;
    }
    if method == "GET" && path == "/v1/teams/7" {
        let j = state
            .lock()
            .map(|s| s.team_snapshot_json())
            .unwrap_or_default();
        send_json(&mut sock, &j);
        return;
    }
    if method == "GET" && path.starts_with("/v1/sessions/sess-1/tree?branch=") {
        let nodes = state.lock().map(|s| s.nodes.clone()).unwrap_or_default();
        let head = nodes.last().map(|n| n.id);
        let tree_nodes: Vec<vf_harness_proto::tree::TreeTurnNode> = nodes
            .iter()
            .map(|n| vf_harness_proto::tree::TreeTurnNode {
                kind: n.kind,
                turn_node_id: n.id,
                tip_node_id: n.id,
                parent_node_id: n.parent_id,
                user_parent_node_id: None,
                depth: 0,
                branch_ids: vec!["main".to_owned()],
                is_detached_tip: false,
                on_active_path: true,
                bookmark_label: None,
                prompt_preview: n.body.clone(),
                last_reply_node_id: None,
                reply_preview: String::new(),
                tool_names: Vec::new(),
                changed_files: Vec::new(),
                steps: 0,
                tokens_out: 0,
                duration_ms: 0,
                has_compaction: false,
                has_file_checkpoint: false,
                created_ms: n.created_ms,
                items: Vec::new(),
            })
            .collect();
        let view = vf_harness_proto::tree::SessionTreeView {
            session_uid: "sess-1".to_owned(),
            active_branch: "main".to_owned(),
            active_head_node_id: head,
            tree_rev: 1,
            branches: vec![vf_harness_proto::tree::Branch {
                id: "main".to_owned(),
                session_uid: "sess-1".to_owned(),
                name: "main".to_owned(),
                head_node_id: head,
                rev: 1,
                updated_ms: 1000,
            }],
            total_nodes: tree_nodes.len() as u64,
            nodes: tree_nodes,
            truncated: false,
        };
        let j = serde_json::to_string(&view).unwrap_or_default();
        send_json(&mut sock, &j);
        return;
    }
    if method == "GET" && path.starts_with("/v1/sessions/sess-1/tree/preview") {
        if let Ok(mut g) = state.lock() {
            g.tree_previews += 1;
        }
        let preview = vf_harness_proto::tree::TreeNavigatePreview {
            target_node_id: 10,
            effective_head_node_id: Some(10),
            lca_node_id: Some(10),
            leaves_turns: 0,
            leaves_has_reply: false,
            joins_other_line: false,
            restore_files: 0,
            conflicted_files: 0,
            other_line_modified_files: false,
            running_jobs: 0,
        };
        let j = serde_json::to_string(&preview).unwrap_or_default();
        send_json(&mut sock, &j);
        return;
    }
    if method == "POST" && path.starts_with("/v1/sessions/sess-1/tree/navigate") {
        let snap: Value = state
            .lock()
            .ok()
            .and_then(|s| serde_json::from_str(&s.path_snapshot_json("sess-1", "fork-1")).ok())
            .unwrap_or(Value::Null);
        let j = json!({ "branch_id": "fork-1", "head_node_id": 10, "abandoned_turns": 0, "snapshot": snap }).to_string();
        send_json(&mut sock, &j);
        return;
    }
    if method == "GET" && path == "/v1/plugins/events" {
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
        let opened = if let Ok(mut g) = state.lock() {
            g.sse_connects += 1;
            let pushed = match sock.try_clone() {
                Ok(clone) => {
                    g.subscribers.push(clone);
                    true
                }
                Err(_) => false,
            };
            if sock.write_all(head.as_bytes()).is_err() || sock.flush().is_err() {
                if pushed {
                    g.subscribers.pop();
                }
                g.sse_connects = g.sse_connects.saturating_sub(1);
                false
            } else {
                true
            }
        } else {
            false
        };
        if opened {
            let mut buf = [0u8; 64];
            let _ = sock.read(&mut buf);
        }
        return;
    }
    if method == "GET"
        && (path.starts_with("/v1/sessions/sess-1/branches/main/events")
            || path.starts_with("/v1/sessions/sess-2/branches/main/events")
            || path.starts_with("/v1/sessions/sess-1/branches/fork-1/events")
            || path.starts_with("/v1/teams/7/events"))
    {
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
        let is_session_stream = path.starts_with("/v1/sessions/");
        let after = parse_after_query(path).max(
            last_event_id
                .as_deref()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0),
        );
        if let Ok(mut g) = state.lock() {
            g.sse_connects += 1;
            if let Some(id) = last_event_id {
                g.last_event_ids.push(id);
            }
            if g.drop_first_sse && g.sse_connects == 1 {
                let mut buf = String::from(head);
                buf.push_str(&sse_chunk("id: 5\n: ping\n\n"));
                buf.push_str("0\r\n\r\n");
                let _ = sock.write_all(buf.as_bytes());
                let _ = sock.flush();
                return;
            }
            if g.quiet_sse {
                let tail = if g.sse_connects == 1 { "0\r\n\r\n" } else { "" };
                if sock.write_all(format!("{head}{tail}").as_bytes()).is_ok() && !tail.is_empty() {
                    return;
                }
                if let Ok(clone) = sock.try_clone() {
                    g.subscribers.push(clone);
                }
                return;
            }
            let mut buf = String::from(head);
            buf.push_str(&sse_chunk(": connected\n\n"));
            if is_session_stream {
                for (seq, chunk) in &g.history {
                    if *seq > after {
                        buf.push_str(chunk);
                    }
                }
            }
            let pushed = if is_session_stream {
                match sock.try_clone() {
                    Ok(clone) => {
                        g.subscribers.push(clone);
                        true
                    }
                    Err(_) => false,
                }
            } else {
                false
            };
            if sock.write_all(buf.as_bytes()).is_err() || sock.flush().is_err() {
                if pushed {
                    g.subscribers.pop();
                }
                g.sse_connects = g.sse_connects.saturating_sub(1);
            }
        }
        return;
    }
    if method == "POST" && path == "/v1/commands" {
        let cmd: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        let ty = cmd.get("type").and_then(Value::as_str).unwrap_or("");
        let reply = if let Ok(mut g) = state.lock() {
            g.commands.push(cmd.clone());
            if ty == "prompt" {
                let nid = g.next_node_id;
                g.next_node_id += 1;
                let text = cmd
                    .get("content")
                    .and_then(Value::as_array)
                    .and_then(|a| a.first())
                    .and_then(|p| p.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let node = Node {
                    id: nid,
                    session_uid: "sess-1".to_owned(),
                    parent_id: g.nodes.last().map(|n| n.id),
                    gen_id: None,
                    kind: NodeKind::User,
                    call_node_id: None,
                    call_id: None,
                    body: text,
                    body_bytes: None,
                    body_truncated: false,
                    meta: None,
                    blobs: Vec::new(),
                    created_ms: 2000,
                };
                g.nodes.push(node.clone());
                let seq = g.broadcast(ServerEvent::NodeCommitted {
                    session_uid: "sess-1".to_owned(),
                    branch_id: "main".to_owned(),
                    node,
                });
                json!({ "status": "accepted", "run": 1, "seq": seq }).to_string()
            } else if cmd.pointer("/addr/session").and_then(Value::as_str) == Some("sandbox-1") {
                json!({ "status": "rejected", "code": "denied", "message": "No" }).to_string()
            } else if (ty == "set_context_config" || ty == "compact" || ty == "select_model")
                && cmd.pointer("/addr/session").and_then(Value::as_str)
                    == Some("sess-worker-reject")
            {
                if ty == "compact" {
                    json!({ "code": "invalid_state", "message": "member busy" }).to_string()
                } else {
                    json!({ "status": "rejected", "reason": "member_busy" }).to_string()
                }
            } else {
                json!({ "status": "accepted" }).to_string()
            }
        } else {
            json!({ "status": "rejected" }).to_string()
        };
        send_json(&mut sock, &reply);
        return;
    }
    if method == "POST" && path == "/blob" {
        let mut fail = false;
        let mut hash = String::new();
        if let Ok(mut g) = state.lock() {
            if g.fail_next_blob_posts > 0 {
                g.fail_next_blob_posts -= 1;
                fail = true;
            } else if g.empty_hash_next_blob_posts > 0 {
                g.empty_hash_next_blob_posts -= 1;
            } else {
                hash = format!("{:064x}", g.blobs.len() + 1);
                g.blobs.insert(hash.clone(), (body, content_type));
            }
        }
        if fail {
            let err = r#"{"message":"transient blob error"}"#;
            let resp = format!(
                "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{err}",
                err.len()
            );
            let _ = sock.write_all(resp.as_bytes());
        } else {
            let j = json!({ "hash": hash }).to_string();
            send_json(&mut sock, &j);
        }
        return;
    }
    if method == "GET"
        && let Some(hash) = path.strip_prefix("/blob/")
    {
        let hash = hash.split('?').next().unwrap_or(hash);
        let found = state.lock().ok().and_then(|mut g| {
            g.blob_gets += 1;
            g.blobs.get(hash).cloned()
        });
        if let Some((bytes, mime)) = found {
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nContent-Length: {}\r\n\r\n",
                bytes.len()
            );
            let _ = sock.write_all(head.as_bytes());
            let _ = sock.write_all(&bytes);
        } else {
            let err = r#"{"message":"not found"}"#;
            let resp = format!(
                "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{err}",
                err.len()
            );
            let _ = sock.write_all(resp.as_bytes());
        }
        return;
    }
    if method == "POST" && path == "/v1/sessions" {
        let parsed: Option<Value> = serde_json::from_slice(&body).ok();
        let req_cwd = parsed
            .as_ref()
            .and_then(|v| v.get("cwd"))
            .and_then(Value::as_str)
            .unwrap_or(".");
        if req_cwd == "/nonexistent/bad" {
            let err = r#"{"message":"Directory does not exist"}"#;
            let resp = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{err}",
                err.len()
            );
            let _ = sock.write_all(resp.as_bytes());
        } else {
            send_json(&mut sock, r#"{"session":"sess-1","branch":"main"}"#);
        }
        return;
    }
    send_json(&mut sock, "{}");
}

fn pump_until<F>(
    rx: &mpsc::Receiver<TransportEvent>,
    transport: &mut LiveTransport,
    app: &mut VfWebApp,
    mut done: F,
) where
    F: FnMut(&VfWebApp, &LiveTransport) -> bool,
{
    for _ in 0..96 {
        if done(app, transport) {
            return;
        }
        let Ok(ev) = rx.recv_timeout(Duration::from_secs(5)) else {
            panic!("timed out waiting for transport event")
        };
        transport.handle_event(app, ev);
    }
    assert!(
        done(app, transport),
        "condition not met after pumping events"
    );
}

#[test]
fn dual_clients_sync_prompt_and_approval_bidirectional_over_http_sse() {
    let (base_url, harness) = spawn_loopback_harness(false);
    let ((tx_a, rx_a), (tx_b, rx_b)) = (mpsc::channel(), mpsc::channel());
    let mut client_a = LiveTransport::new(
        base_url.clone(),
        None,
        None,
        Arc::new(move |ev| {
            let _ = tx_a.send(ev);
        }),
    );
    let mut client_b = LiveTransport::new(
        base_url,
        None,
        None,
        Arc::new(move |ev| {
            let _ = tx_b.send(ev);
        }),
    );
    let (mut app_a, mut app_b) = (
        VfWebApp::new(ThemeMode::Light, false),
        VfWebApp::new(ThemeMode::Light, false),
    );

    client_a.open_branch(&mut app_a, "sess-1", "main");
    pump_until(&rx_a, &mut client_a, &mut app_a, |a, _| {
        matches!(a.state.connection, ConnectionStatus::Connected)
            && harness.lock().is_ok_and(|g| g.subscribers.len() >= 1)
    });
    client_b.open_branch(&mut app_b, "sess-1", "main");
    pump_until(&rx_b, &mut client_b, &mut app_b, |a, _| {
        matches!(a.state.connection, ConnectionStatus::Connected)
            && harness.lock().is_ok_and(|g| g.subscribers.len() >= 2)
    });

    client_a.execute_intents(
        &mut app_a,
        vec![ClientIntent::Submit {
            session_uid: "sess-1".to_owned(),
            branch_id: "main".to_owned(),
            submit: SubmitKind::Prompt,
            turn_key: "turn-a".to_owned(),
            head_node_id: None,
            text: "hello from A".to_owned(),
            attachment_blobs: Vec::new(),
            op_id: "op-a-1".to_owned(),
        }],
    );
    pump_until(&rx_a, &mut client_a, &mut app_a, |a, _| {
        a.state.last_seq >= 2 && a.state.nodes.contains_key(&10)
    });
    pump_until(&rx_b, &mut client_b, &mut app_b, |a, _| {
        a.state.last_seq >= 2 && a.state.nodes.contains_key(&10)
    });
    assert_eq!(app_a.state.last_seq, app_b.state.last_seq);

    client_b.execute_intents(
        &mut app_b,
        vec![
            ClientIntent::Submit {
                session_uid: "sess-1".to_owned(),
                branch_id: "main".to_owned(),
                submit: SubmitKind::Prompt,
                turn_key: "turn-b".to_owned(),
                head_node_id: Some(10),
                text: "reply from B".to_owned(),
                attachment_blobs: Vec::new(),
                op_id: "op-b-1".to_owned(),
            },
            ClientIntent::ResolveApproval {
                approval: ApprovalId {
                    call_node_id: 10,
                    fingerprint: "fp-1".to_owned(),
                },
                decision: ApprovalDecision::Allow,
            },
            ClientIntent::TeamPost {
                op_id: "op-team-1".to_owned(),
                team_id: 7,
                targets: vec!["lead".to_owned()],
                body: "sync check".to_owned(),
                reply_to: None,
                needs_reply: false,
                selected_ids: Vec::new(),
                attachments: Vec::new(),
            },
        ],
    );
    pump_until(&rx_b, &mut client_b, &mut app_b, |a, _| {
        let n = harness.lock().map_or(0, |g| g.commands.len());
        a.state.last_seq >= 3 && a.state.nodes.contains_key(&11) && n >= 4
    });
    pump_until(&rx_a, &mut client_a, &mut app_a, |a, _| {
        a.state.last_seq >= 3 && a.state.nodes.contains_key(&11)
    });
    assert_eq!(app_a.state.last_seq, app_b.state.last_seq);
    assert!(harness.lock().is_ok_and(|g| {
        g.commands
            .iter()
            .any(|c| c.get("type").and_then(Value::as_str) == Some("resolve"))
    }));
    assert!(harness.lock().is_ok_and(|g| {
        g.commands
            .iter()
            .any(|c| c.get("type").and_then(Value::as_str) == Some("post"))
    }));

    let g = client_a.address_generation();
    assert!(client_a.check_fence(&app_a, g, &FenceScope::Generation));
    assert!(!client_a.check_fence(&app_a, g.saturating_sub(1), &FenceScope::Generation));
    assert!(client_a.check_fence(
        &app_a,
        g,
        &FenceScope::Branch {
            session_uid: "sess-1".to_owned(),
            branch_id: "main".to_owned()
        }
    ));
    assert!(!client_a.check_fence(
        &app_a,
        g,
        &FenceScope::Branch {
            session_uid: "sess-1".to_owned(),
            branch_id: "other".to_owned()
        }
    ));
    client_a.shutdown();
    client_b.shutdown();
}

#[test]
fn open_team_keeps_team_state_after_lead_snapshot_loads() {
    let (base_url, _) = spawn_loopback_harness(false);
    let (tx, rx) = mpsc::channel();
    let mut client = LiveTransport::new(
        base_url,
        None,
        None,
        Arc::new(move |ev| {
            let _ = tx.send(ev);
        }),
    );
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    client.open_team(&mut app, 7);
    pump_until(&rx, &mut client, &mut app, |a, t| {
        !t.is_address_loading() && a.active_team_id() == Some(7)
    });
    assert!(app.team.is_some());
    assert_eq!(
        app.state.session.as_ref().map(|s| s.uid.as_str()),
        Some("sess-1")
    );
    client.shutdown();
}

#[test]
fn global_tasks_post_their_exact_requests_and_bring_the_reply_back() {
    let (base_url, harness) = spawn_loopback_harness(false);
    let (tx, rx) = mpsc::channel();
    let mut client = LiveTransport::new(
        base_url,
        None,
        None,
        Arc::new(move |ev| {
            let _ = tx.send(ev);
        }),
    );
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    client.open_branch(&mut app, "sess-1", "main");
    pump_until(&rx, &mut client, &mut app, |a, t| {
        !t.is_address_loading() && a.state.session.is_some()
    });
    app.state.register_plugin_entry(PluginRegistration {
        plugin_id: "studio".into(),
        ..Default::default()
    });
    let intents = json!([
        {"kind": "submit_global_plugin_task", "plugin_id": "studio", "op_id": "op-1", "tool": "studio.generate", "args": {"count": 2}},
        {"kind": "cancel_global_plugin_task", "plugin_id": "studio", "task_id": "task/1", "slot_id": null},
        {"kind": "cancel_global_plugin_task", "plugin_id": "studio", "task_id": "task/1", "slot_id": "slot-01"},
    ]);
    for intent in serde_json::from_value::<Vec<ClientIntent>>(intents).unwrap_or_default() {
        app.state.toast = None;
        client.execute_intents(&mut app, vec![intent]);
        // A switch to another address does not drop the reply.
        client.address_generation += 1;
        // The harness has no such route, so its error reaches the page.
        pump_until(&rx, &mut client, &mut app, |a, _| a.state.toast.is_some());
    }
    let sent = harness.lock().ok().map(|h| json!(h.plugin_posts));
    let expected = json!([
        ["/v1/plugins/studio/tasks", {"op_id": "op-1", "tool": "studio.generate", "args": {"count": 2}}],
        ["/v1/plugins/studio/tasks/task%2F1/cancel", {}],
        ["/v1/plugins/studio/tasks/task%2F1/cancel", {"slot_id": "slot-01"}],
    ]);
    assert_eq!(sent, Some(expected));
    client.shutdown();
}

#[test]
fn sse_reconnects_with_last_event_id_after_eof() {
    let (base_url, harness) = spawn_loopback_harness(true);
    let (tx, rx) = mpsc::channel();
    let mut client = LiveTransport::new(
        base_url,
        None,
        None,
        Arc::new(move |ev| {
            let _ = tx.send(ev);
        }),
    );
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    client.open_branch(&mut app, "sess-1", "main");
    pump_until(&rx, &mut client, &mut app, |_, _| {
        harness
            .lock()
            .is_ok_and(|g| g.sse_connects >= 2 && g.last_event_ids.iter().any(|id| id == "5"))
    });
    client.shutdown();
}

#[test]
fn sse_reopen_after_an_empty_stream_marks_connected_before_any_frame() {
    let (base_url, harness) = spawn_loopback_harness(false);
    harness.lock().unwrap().quiet_sse = true;
    let (tx, rx) = mpsc::channel();
    let mut client = LiveTransport::new(
        base_url,
        None,
        None,
        Arc::new(move |ev| {
            let _ = tx.send(ev);
        }),
    );
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    client.open_branch(&mut app, "sess-1", "main");
    let mut saw_reconnecting = false;
    pump_until(&rx, &mut client, &mut app, |a, _| {
        saw_reconnecting |= matches!(a.state.connection, ConnectionStatus::Reconnecting { .. });
        saw_reconnecting && matches!(a.state.connection, ConnectionStatus::Connected)
    });
    assert_eq!(app.plugin_offline_since_ms, None);
    assert_eq!(harness.lock().unwrap().sse_connects, 2);
    client.shutdown();
}

#[test]
fn session_tree_navigation_updates_generation_and_resubscribes_sse() {
    let (base_url, harness) = spawn_loopback_harness(false);
    if let Ok(mut g) = harness.lock() {
        g.nodes.push(Node {
            id: 10,
            session_uid: "sess-1".to_owned(),
            parent_id: None,
            gen_id: None,
            kind: NodeKind::User,
            call_node_id: None,
            call_id: None,
            body: "initial turn".to_owned(),
            body_bytes: None,
            body_truncated: false,
            meta: None,
            blobs: Vec::new(),
            created_ms: 1000,
        });
    }
    let (tx, rx) = mpsc::channel();
    let mut client = LiveTransport::new(
        base_url,
        None,
        None,
        Arc::new(move |ev| {
            let _ = tx.send(ev);
        }),
    );
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    client.open_branch(&mut app, "sess-1", "main");
    pump_until(&rx, &mut client, &mut app, |a, _| {
        matches!(a.state.connection, ConnectionStatus::Connected)
            && harness.lock().is_ok_and(|g| g.sse_connects >= 1)
    });
    let gen_before = client.address_generation();
    let connects_before = harness.lock().map_or(0, |g| g.sse_connects);

    let (_, open_intents) = app.route_key_down_with_repeat(
        true,
        false,
        false,
        true,
        "t".to_owned(),
        false,
        "sess-1",
        "main",
    );
    assert!(
        open_intents
            .iter()
            .any(|i| matches!(i, ClientIntent::SessionTree { .. }))
    );
    client.execute_intents(&mut app, open_intents);
    pump_until(&rx, &mut client, &mut app, |_, _| {
        harness.lock().is_ok_and(|g| g.tree_previews >= 1)
    });

    let (_, commit_intents) = app.route_key_down_with_repeat(
        false,
        false,
        false,
        false,
        "Enter".to_owned(),
        false,
        "sess-1",
        "main",
    );
    client.execute_intents(&mut app, commit_intents);
    pump_until(&rx, &mut client, &mut app, |a, t| {
        t.address_generation() > gen_before
            && a.state.active_branch_id() == Some("fork-1")
            && harness
                .lock()
                .is_ok_and(|g| g.sse_connects > connects_before)
    });
    client.shutdown();
}

#[cfg(unix)]
#[test]
fn real_harness_daemon_dual_clients_sync_over_http_sse() {
    use std::os::unix::fs::MetadataExt;
    use std::sync::atomic::{AtomicU64, Ordering};

    let Some(bin) = std::env::var_os("VESPERFORGE_HARNESS_BIN")
        .map(std::path::PathBuf::from)
        .filter(|p| p.is_file())
    else {
        return;
    };
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let root_dir = std::env::temp_dir().join(format!(
        "vf-real-daemon-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let data_dir = root_dir.join("data");
    let ws_dir = root_dir.join("ws");
    let _ = std::fs::create_dir_all(&data_dir);
    let _ = std::fs::create_dir_all(&ws_dir);
    let ws_str = ws_dir.to_string_lossy().into_owned();
    let cfg = crate::endpoint::EndpointConfig {
        connect: None,
        data_dir: Some(data_dir.clone()),
        token_env: crate::endpoint::DEFAULT_TOKEN_ENV.to_owned(),
    };
    assert!(bin.is_file());
    let Ok(resolved) = crate::endpoint::resolve_or_spawn_endpoint(&cfg) else {
        panic!("failed to spawn real harness daemon")
    };
    let Ok(Some(info)) = crate::endpoint::discover_active_serve(&data_dir) else {
        panic!("expected active serve.json")
    };
    assert_eq!(
        info.write_lock_protocol,
        crate::endpoint::WRITE_LOCK_PROTOCOL
    );
    if let Ok(meta) = std::fs::metadata(data_dir.join("locks").join("serve.json")) {
        assert_eq!(meta.mode() & 0o777, 0o600);
    }

    struct DaemonGuard {
        pid: u32,
        dir: std::path::PathBuf,
    }
    impl Drop for DaemonGuard {
        fn drop(&mut self) {
            if self.pid > 1 {
                unsafe {
                    libc::kill(self.pid as libc::pid_t, libc::SIGTERM);
                }
            }
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
    let _guard = DaemonGuard {
        pid: info.pid,
        dir: root_dir,
    };

    let ((tx_a, rx_a), (tx_b, rx_b)) = (mpsc::channel(), mpsc::channel());
    let mut client_a = LiveTransport::new(
        resolved.base_url.clone(),
        resolved.bearer_token.clone(),
        None,
        Arc::new(move |ev| {
            let _ = tx_a.send(ev);
        }),
    );
    let mut client_b = LiveTransport::new(
        resolved.base_url,
        resolved.bearer_token,
        None,
        Arc::new(move |ev| {
            let _ = tx_b.send(ev);
        }),
    );
    let (mut app_a, mut app_b) = (
        VfWebApp::new(ThemeMode::Light, false),
        VfWebApp::new(ThemeMode::Light, false),
    );

    client_a.boot(&mut app_a, Some(&ws_str));
    pump_until(&rx_a, &mut client_a, &mut app_a, |a, _| {
        a.state.session.is_some() && matches!(a.state.connection, ConnectionStatus::Connected)
    });
    let sid = app_a
        .state
        .session
        .as_ref()
        .map(|s| s.uid.clone())
        .unwrap_or_default();
    assert!(!sid.is_empty());

    client_b.open_branch(&mut app_b, &sid, "main");
    pump_until(&rx_b, &mut client_b, &mut app_b, |a, _| {
        a.state.session.as_ref().is_some_and(|s| s.uid == sid)
            && matches!(a.state.connection, ConnectionStatus::Connected)
    });
    let seq_before = app_b.state.last_seq;

    client_a.execute_intents(
        &mut app_a,
        vec![ClientIntent::SetContextConfig {
            session_uid: sid.clone(),
            branch_id: "main".to_owned(),
            limits: vf_web::state::PathContextLimits::default(),
            op_id: "op-real-sync-1".to_owned(),
        }],
    );
    pump_until(&rx_b, &mut client_b, &mut app_b, |a, _| {
        a.state.last_seq > seq_before
    });
    pump_until(&rx_a, &mut client_a, &mut app_a, |a, _| {
        a.state.last_seq >= app_b.state.last_seq
    });
    assert_eq!(app_a.state.last_seq, app_b.state.last_seq);

    client_a.shutdown();
    client_b.shutdown();
}

#[test]
fn blob_upload_fetch_and_image_decode_roundtrip() {
    let (base_url, harness) = spawn_loopback_harness(false);
    let (tx, rx) = mpsc::channel();
    let mut client = LiveTransport::new(
        base_url,
        None,
        None,
        Arc::new(move |ev| {
            let _ = tx.send(ev);
        }),
    );
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    client.open_branch(&mut app, "sess-1", "main");
    pump_until(&rx, &mut client, &mut app, |a, _| {
        matches!(a.state.connection, ConnectionStatus::Connected)
    });

    #[cfg(target_os = "macos")]
    let payload = {
        let bgra: Vec<u8> = vec![
            0, 0, 255, 255, 0, 255, 0, 255, 255, 0, 0, 255, 255, 255, 255, 255,
        ];
        crate::image_io::encode_bgra_as(2, 2, &bgra, "public.png")
            .unwrap_or_else(|e| panic!("encode test png: {e}"))
    };
    #[cfg(not(target_os = "macos"))]
    let payload = {
        let mut v = b"\x89PNG\r\n\x1a\n".to_vec();
        v.extend(std::iter::repeat_n(0x42u8, 40 * 1024));
        v
    };

    client.attach_files(
        &mut app,
        vec![PendingUploadFile {
            name: "screenshot.png".to_owned(),
            mime: "image/png".to_owned(),
            bytes: payload.clone(),
        }],
        true,
    );
    let _ = client.take_host_effects();

    pump_until(&rx, &mut client, &mut app, |a, _| {
        a.composer
            .draft_for("sess-1", "main")
            .attachments
            .first()
            .is_some_and(|att| matches!(att.state, AttachmentUploadState::Ready { .. }))
    });
    let hash = app
        .composer
        .draft_for("sess-1", "main")
        .attachments
        .first()
        .and_then(|att| match &att.state {
            AttachmentUploadState::Ready { recipe_hash } => Some(recipe_hash.clone()),
            _ => None,
        })
        .unwrap_or_default();
    assert_eq!(hash.len(), 64);

    client.execute_intents(
        &mut app,
        vec![ClientIntent::DownloadBlob {
            hash: hash.clone(),
            file_name: "saved.png".to_owned(),
        }],
    );
    let mut downloaded = None;
    for _ in 0..32 {
        for eff in client.take_host_effects() {
            if let HostEffect::SaveFile { file_name, bytes } = eff {
                downloaded = Some((file_name, bytes));
            }
        }
        if downloaded.is_some() {
            break;
        }
        let Ok(ev) = rx.recv_timeout(Duration::from_secs(5)) else {
            panic!("timed out waiting for blob download");
        };
        client.handle_event(&mut app, ev);
    }
    assert_eq!(downloaded, Some(("saved.png".to_owned(), payload)));

    #[cfg(target_os = "macos")]
    {
        client.request_scene_images(&[(hash.clone(), false)]);
        pump_until(&rx, &mut client, &mut app, |_, t| {
            t.has_loaded_image(&hash, false)
        });
        let mut decoded_effect = None;
        for eff in client.take_host_effects() {
            if let HostEffect::SetImageBgra {
                hash: h,
                width,
                height,
                bgra,
            } = eff
            {
                if h == hash {
                    decoded_effect = Some((width, height, bgra));
                }
            }
        }
        let Some((w, h, bgra)) = decoded_effect else {
            panic!("expected SetImageBgra effect after GET /blob/{hash}");
        };
        assert_eq!((w, h), (2, 2));
        let gets_after_first = harness.lock().map_or(0, |g| g.blob_gets);
        client.request_scene_images(&[(hash.clone(), false)]);
        assert_eq!(harness.lock().map_or(0, |g| g.blob_gets), gets_after_first);

        if let Ok(mut renderer) = crate::renderer::MetalRenderer::new() {
            let up = renderer.set_image_bgra(&hash, w, h, &bgra);
            assert!(up.is_ok());
            assert!(renderer.has_image(&hash));
        } else if std::env::var_os("VF_REQUIRE_METAL").is_some() {
            panic!("VF_REQUIRE_METAL=1 set but MetalRenderer::new failed");
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = harness;
    }
    client.shutdown();
}

#[test]
fn retry_attachment_recovers_after_failed_blob_upload() {
    let (base_url, harness) = spawn_loopback_harness(false);
    if let Ok(mut g) = harness.lock() {
        g.fail_next_blob_posts = 1;
    }
    let (tx, rx) = mpsc::channel();
    let mut client = LiveTransport::new(
        base_url,
        None,
        None,
        Arc::new(move |ev| {
            let _ = tx.send(ev);
        }),
    );
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    client.open_branch(&mut app, "sess-1", "main");
    pump_until(&rx, &mut client, &mut app, |a, _| {
        matches!(a.state.connection, ConnectionStatus::Connected)
    });

    client.attach_files(
        &mut app,
        vec![PendingUploadFile {
            name: "notes.txt".to_owned(),
            mime: "text/plain".to_owned(),
            bytes: b"retry payload".to_vec(),
        }],
        false,
    );
    pump_until(&rx, &mut client, &mut app, |a, _| {
        a.composer
            .draft_for("sess-1", "main")
            .attachments
            .first()
            .is_some_and(|att| matches!(att.state, AttachmentUploadState::Failed { .. }))
    });
    let att_id = app
        .composer
        .draft_for("sess-1", "main")
        .attachments
        .first()
        .map(|att| att.id.clone())
        .unwrap_or_default();
    assert!(!att_id.is_empty());

    client.execute_intents(&mut app, vec![ClientIntent::RetryAttachment { id: att_id }]);
    pump_until(&rx, &mut client, &mut app, |a, _| {
        a.composer
            .draft_for("sess-1", "main")
            .attachments
            .first()
            .is_some_and(|att| matches!(att.state, AttachmentUploadState::Ready { .. }))
    });
    client.shutdown();
}

#[test]
fn blob_upload_tracks_origin_session_prunes_removed_and_rejects_empty_hash() {
    let (base_url, harness) = spawn_loopback_harness(false);
    if let Ok(mut g) = harness.lock() {
        g.empty_hash_next_blob_posts = 1;
    }
    let (tx, rx) = mpsc::channel();
    let mut client = LiveTransport::new(
        base_url,
        None,
        None,
        Arc::new(move |ev| {
            let _ = tx.send(ev);
        }),
    );
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    client.open_branch(&mut app, "sess-1", "main");
    pump_until(&rx, &mut client, &mut app, |a, _| {
        matches!(a.state.connection, ConnectionStatus::Connected)
    });

    // 1. HTTP 200 with empty hash must fail and stay retryable.
    client.attach_files(
        &mut app,
        vec![PendingUploadFile {
            name: "empty-hash.txt".to_owned(),
            mime: "text/plain".to_owned(),
            bytes: b"empty hash test".to_vec(),
        }],
        false,
    );
    pump_until(&rx, &mut client, &mut app, |a, _| {
        a.composer
            .draft_for("sess-1", "main")
            .attachments
            .first()
            .is_some_and(|att| matches!(att.state, AttachmentUploadState::Failed { .. }))
    });
    let att_id = app
        .composer
        .draft_for("sess-1", "main")
        .attachments
        .first()
        .map(|att| att.id.clone())
        .unwrap_or_default();
    assert!(client.pending_uploads.contains_key(&att_id));

    // 2. Switch to sess-2 while retrying sess-1 upload so sess-1 draft still settles cleanly.
    client.execute_intents(
        &mut app,
        vec![ClientIntent::RetryAttachment { id: att_id.clone() }],
    );
    client.open_branch(&mut app, "sess-2", "main");
    pump_until(&rx, &mut client, &mut app, |a, _| {
        a.state.session.as_ref().is_some_and(|s| s.uid == "sess-2")
            && a.composer
                .draft_for("sess-1", "main")
                .attachments
                .first()
                .is_some_and(|att| matches!(att.state, AttachmentUploadState::Ready { .. }))
    });
    assert!(
        app.composer
            .draft_for("sess-2", "main")
            .attachments
            .is_empty()
    );

    // 3. Removing a failed attachment from composer and flushing prunes pending_uploads.
    if let Ok(mut g) = harness.lock() {
        g.fail_next_blob_posts = 1;
    }
    client.attach_files(
        &mut app,
        vec![PendingUploadFile {
            name: "remove-me.txt".to_owned(),
            mime: "text/plain".to_owned(),
            bytes: b"drop me".to_vec(),
        }],
        false,
    );
    pump_until(&rx, &mut client, &mut app, |a, _| {
        a.composer
            .draft_for("sess-2", "main")
            .attachments
            .first()
            .is_some_and(|att| matches!(att.state, AttachmentUploadState::Failed { .. }))
    });
    let remove_id = app
        .composer
        .draft_for("sess-2", "main")
        .attachments
        .first()
        .map(|att| att.id.clone())
        .unwrap_or_default();
    assert!(client.pending_uploads.contains_key(&remove_id));
    app.composer.remove_attachment("sess-2", "main", &remove_id);
    client.flush_drafts(&mut app, false);
    assert!(!client.pending_uploads.contains_key(&remove_id));

    // 4. LRU eviction sync clears both thumbnail and full entries from loaded_images.
    let sample_hash = "ab".repeat(32);
    client.loaded_images.insert((sample_hash.clone(), false));
    client.loaded_images.insert((sample_hash.clone(), true));
    assert!(client.has_loaded_image(&sample_hash, true));
    client.evict_loaded_image(&sample_hash);
    assert!(!client.has_loaded_image(&sample_hash, false));
    assert!(!client.has_loaded_image(&sample_hash, true));

    client.shutdown();
}

#[test]
fn classify_navigate_url_routes_safe_mode_recovery_and_external() {
    assert_eq!(
        super::classify_navigate_url("/?safe=1", false),
        super::NavigateAction::SetSafeMode(true)
    );
    assert_eq!(
        super::classify_navigate_url("/?foo=1&safe=1", false),
        super::NavigateAction::SetSafeMode(true)
    );
    assert_eq!(
        super::classify_navigate_url("/", false),
        super::NavigateAction::SetSafeMode(false)
    );
    assert_eq!(
        super::classify_navigate_url("/?foo=bar", false),
        super::NavigateAction::SetSafeMode(false)
    );
    assert_eq!(
        super::classify_navigate_url("/recovery", true),
        super::NavigateAction::PromptSignIn
    );
    assert_eq!(
        super::classify_navigate_url("/recovery", false),
        super::NavigateAction::OpenRecoveryInBrowser
    );
    assert_eq!(
        super::classify_navigate_url("https://example.com/docs", false),
        super::NavigateAction::OpenExternalUrl("https://example.com/docs".to_owned())
    );
    assert_eq!(
        super::classify_navigate_url("javascript:alert(1)", false),
        super::NavigateAction::Ignore
    );
    assert_eq!(
        super::classify_navigate_url("/?safe=1#top", false),
        super::NavigateAction::SetSafeMode(true)
    );
    assert_eq!(
        super::classify_navigate_url("/recovery#login", true),
        super::NavigateAction::PromptSignIn
    );
    assert_eq!(
        super::classify_navigate_url("/recovery#login", false),
        super::NavigateAction::OpenRecoveryInBrowser
    );
    assert_eq!(
        super::classify_navigate_url("   ", false),
        super::NavigateAction::Ignore
    );
}

#[test]
fn sign_out_sends_bearer_logout_clears_keychain_and_drops_token() {
    let (base_url, harness) = spawn_loopback_harness(false);
    if let Ok(mut g) = harness.lock() {
        g.required_token = Some("secret-token".to_owned());
    }
    let (tx, rx) = mpsc::channel();
    let mut client = LiveTransport::new(
        base_url.clone(),
        Some("secret-token".to_owned()),
        None,
        Arc::new(move |ev| {
            let _ = tx.send(ev);
        }),
    );
    let mut app = VfWebApp::new(ThemeMode::Light, false);

    client.open_branch(&mut app, "sess-1", "main");
    pump_until(&rx, &mut client, &mut app, |a, _| {
        matches!(a.state.connection, ConnectionStatus::Connected)
    });

    client.execute_intents(&mut app, vec![ClientIntent::SignOut]);
    assert!(matches!(
        app.state.connection,
        ConnectionStatus::AuthRequired
    ));
    let effects = client.take_host_effects();
    assert!(effects.iter().any(|eff| matches!(
        eff,
        HostEffect::ClearBearerToken { base_url: url } if url == &base_url
    )));

    // Wait until the logout POST reaches the harness with the prior Bearer header.
    pump_until(&rx, &mut client, &mut app, |_, _| {
        harness
            .lock()
            .ok()
            .is_some_and(|g| !g.logout_auth_headers.is_empty())
    });
    let logout_headers = harness
        .lock()
        .map(|g| g.logout_auth_headers.clone())
        .unwrap_or_default();
    assert_eq!(logout_headers, vec![Some("Bearer secret-token".to_owned())]);

    // Subsequent requests after SignOut on a distinct session must not carry the old token.
    client.open_branch(&mut app, "sess-2", "main");
    pump_until(&rx, &mut client, &mut app, |a, _| {
        matches!(a.state.connection, ConnectionStatus::AuthRequired)
            && harness.lock().ok().is_some_and(|g| {
                g.request_auth_headers
                    .iter()
                    .any(|(p, _)| p.starts_with("/v1/sessions/sess-2/"))
            })
    });
    let follow_headers: Vec<Option<String>> = harness
        .lock()
        .map(|g| {
            g.request_auth_headers
                .iter()
                .filter(|(p, _)| p.starts_with("/v1/sessions/sess-2/"))
                .map(|(_, h)| h.clone())
                .collect()
        })
        .unwrap_or_default();
    assert!(!follow_headers.is_empty());
    assert!(follow_headers.iter().all(Option::is_none));

    client.shutdown();
}

#[test]
fn auth_401_then_set_bearer_token_recovers_to_200_and_clears_failed_images() {
    let (base_url, harness) = spawn_loopback_harness(false);
    if let Ok(mut g) = harness.lock() {
        g.required_token = Some("secret-token".to_owned());
    }
    let (tx, rx) = mpsc::channel();
    let mut client = LiveTransport::new(
        base_url.clone(),
        None,
        None,
        Arc::new(move |ev| {
            let _ = tx.send(ev);
        }),
    );
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    client.failed_images.insert("deadbeef".repeat(8));

    client.open_branch(&mut app, "sess-1", "main");
    pump_until(&rx, &mut client, &mut app, |a, _| {
        matches!(a.state.connection, ConnectionStatus::AuthRequired)
    });

    client.execute_intents(
        &mut app,
        vec![ClientIntent::NavigateUrl {
            url: "/recovery".to_owned(),
        }],
    );
    let effects = client.take_host_effects();
    assert!(effects.iter().any(|eff| matches!(
        eff,
        HostEffect::PromptSignIn { base_url: url } if url == &base_url
    )));

    client.set_bearer_token(&mut app, Some("secret-token".to_owned()));
    assert!(client.failed_images.is_empty());
    pump_until(&rx, &mut client, &mut app, |a, _| {
        matches!(a.state.connection, ConnectionStatus::Connected)
    });

    // Safe mode toggle updates app.state.safe_mode and reconnects cleanly.
    client.execute_intents(
        &mut app,
        vec![ClientIntent::NavigateUrl {
            url: "/?safe=1".to_owned(),
        }],
    );
    assert!(app.state.safe_mode);
    pump_until(&rx, &mut client, &mut app, |a, _| {
        matches!(a.state.connection, ConnectionStatus::Connected)
    });
    client.execute_intents(
        &mut app,
        vec![ClientIntent::NavigateUrl {
            url: "/".to_owned(),
        }],
    );
    assert!(!app.state.safe_mode);
    pump_until(&rx, &mut client, &mut app, |a, _| {
        matches!(a.state.connection, ConnectionStatus::Connected)
    });

    client.shutdown();
}

#[cfg(unix)]
#[test]
fn real_harness_daemon_auth_401_token_recovery_coexistence_and_persistence() {
    use std::os::unix::fs::MetadataExt;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    use crate::http_sse::HttpRequest;

    let Some(bin) = std::env::var_os("VESPERFORGE_HARNESS_BIN")
        .map(std::path::PathBuf::from)
        .filter(|p| p.is_file())
    else {
        return;
    };
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let root_dir = std::env::temp_dir().join(format!(
        "vf-real-auth-daemon-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let data_dir = root_dir.join("data");
    let ws_dir = root_dir.join("ws");
    let _ = std::fs::create_dir_all(&data_dir);
    let _ = std::fs::create_dir_all(&ws_dir);
    let ws_str = ws_dir.to_string_lossy().into_owned();
    let secret = "vf-test-bearer-token-m2";
    let info = match crate::endpoint::spawn_and_wait_service_daemon(
        &bin,
        &data_dir,
        Some("127.0.0.1:0"),
        &[("VF_HARNESS_TOKEN", secret)],
        Some(secret),
    ) {
        Ok(info) => info,
        Err(err) => panic!("failed to spawn authenticated real harness daemon: {err}"),
    };
    assert!(info.auth_required);
    assert_eq!(
        info.write_lock_protocol,
        crate::endpoint::WRITE_LOCK_PROTOCOL
    );
    if let Ok(meta) = std::fs::metadata(data_dir.join("locks").join("serve.json")) {
        assert_eq!(meta.mode() & 0o777, 0o600);
    }

    struct DaemonGuard {
        pid: u32,
        dir: std::path::PathBuf,
    }
    impl Drop for DaemonGuard {
        fn drop(&mut self) {
            if self.pid > 1 {
                unsafe {
                    libc::kill(self.pid as libc::pid_t, libc::SIGTERM);
                }
            }
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
    let _guard = DaemonGuard {
        pid: info.pid,
        dir: root_dir,
    };

    let base_url = info.listen_url.clone();
    let (tx, rx) = mpsc::channel();
    let mut desktop = LiveTransport::new(
        base_url.clone(),
        None,
        None,
        Arc::new(move |ev| {
            let _ = tx.send(ev);
        }),
    );
    let mut app = VfWebApp::new(ThemeMode::Light, false);

    // Unauthenticated desktop boot receives 401 and transitions to AuthRequired.
    desktop.boot(&mut app, Some(&ws_str));
    pump_until(&rx, &mut desktop, &mut app, |a, _| {
        matches!(a.state.connection, ConnectionStatus::AuthRequired)
    });
    desktop.execute_intents(
        &mut app,
        vec![ClientIntent::NavigateUrl {
            url: "/recovery".to_owned(),
        }],
    );
    assert!(
        desktop
            .take_host_effects()
            .iter()
            .any(|eff| matches!(eff, HostEffect::PromptSignIn { .. }))
    );

    // Injecting the bearer token recovers to 200 Connected and preserves default_cwd.
    desktop.set_bearer_token(&mut app, Some(secret.to_owned()));
    assert_eq!(desktop.default_cwd.as_deref(), Some(ws_str.as_str()));
    pump_until(&rx, &mut desktop, &mut app, |a, _| {
        a.state.session.is_some() && matches!(a.state.connection, ConnectionStatus::Connected)
    });
    let sid = app
        .state
        .session
        .as_ref()
        .map(|s| s.uid.clone())
        .unwrap_or_default();
    assert!(!sid.is_empty());

    // Simulated Web HTTP client coexists on the same authenticated serve.json endpoint.
    let auth_hdr = ("Authorization".to_owned(), format!("Bearer {secret}"));
    let unauth_resp = crate::http_sse::http_request(&HttpRequest {
        method: "GET".to_owned(),
        url: format!("{base_url}/v1/sessions/{sid}/branches/main"),
        headers: Vec::new(),
        body: None,
        timeout: Some(Duration::from_secs(5)),
        max_bytes: None,
    });
    assert!(unauth_resp.as_ref().is_ok_and(|r| r.status == 401));

    let web_branch = crate::http_sse::http_request(&HttpRequest {
        method: "GET".to_owned(),
        url: format!("{base_url}/v1/sessions/{sid}/branches/main"),
        headers: vec![auth_hdr.clone()],
        body: None,
        timeout: Some(Duration::from_secs(5)),
        max_bytes: None,
    });
    assert!(web_branch.as_ref().is_ok_and(|r| r.status == 200));

    // Blob upload from Web client is readable by Desktop over the same authenticated server.
    let blob_bytes = b"desktop-web-coexistence-blob".to_vec();
    let blob_post = crate::http_sse::http_request(&HttpRequest {
        method: "POST".to_owned(),
        url: format!("{base_url}/blob"),
        headers: vec![
            auth_hdr.clone(),
            (
                "Content-Type".to_owned(),
                "application/octet-stream".to_owned(),
            ),
        ],
        body: Some(blob_bytes.clone()),
        timeout: Some(Duration::from_secs(5)),
        max_bytes: None,
    });
    let Ok(blob_resp) = blob_post else {
        panic!("POST /blob failed");
    };
    assert_eq!(blob_resp.status, 200);
    let blob_json: Value = serde_json::from_slice(&blob_resp.body).unwrap_or(Value::Null);
    let blob_hash = blob_json
        .get("hash")
        .and_then(Value::as_str)
        .unwrap_or_default();
    assert!(!blob_hash.is_empty());

    let blob_get = crate::http_sse::http_request(&HttpRequest {
        method: "GET".to_owned(),
        url: format!("{base_url}/blob/{blob_hash}"),
        headers: vec![auth_hdr.clone()],
        body: None,
        timeout: Some(Duration::from_secs(5)),
        max_bytes: None,
    });
    assert!(
        blob_get
            .as_ref()
            .is_ok_and(|r| r.status == 200 && r.body == blob_bytes)
    );

    // Command submitted by Desktop updates state visible to the Web HTTP client.
    let seq_before = app.state.last_seq;
    desktop.execute_intents(
        &mut app,
        vec![ClientIntent::SetContextConfig {
            session_uid: sid.clone(),
            branch_id: "main".to_owned(),
            limits: vf_web::state::PathContextLimits::default(),
            op_id: "op-coexist-1".to_owned(),
        }],
    );
    pump_until(&rx, &mut desktop, &mut app, |a, _| {
        a.state.last_seq > seq_before
    });
    let web_after = crate::http_sse::http_request(&HttpRequest {
        method: "GET".to_owned(),
        url: format!("{base_url}/v1/sessions/{sid}/branches/main"),
        headers: vec![auth_hdr],
        body: None,
        timeout: Some(Duration::from_secs(5)),
        max_bytes: None,
    });
    let Ok(web_after_resp) = web_after else {
        panic!("GET branch after command failed");
    };
    assert_eq!(web_after_resp.status, 200);
    let web_snap: Value = serde_json::from_slice(&web_after_resp.body).unwrap_or(Value::Null);
    let web_seq = web_snap
        .get("last_seq")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    assert!(web_seq >= app.state.last_seq);

    // Shutting down the Desktop client leaves the background serve daemon alive.
    desktop.shutdown();
    let alive = unsafe { libc::kill(info.pid as libc::pid_t, 0) };
    assert_eq!(alive, 0);
}

#[test]
fn dual_window_live_transports_sync_sse_survive_secondary_close_and_broadcast_sign_out() {
    let (base_url, harness) = spawn_loopback_harness(false);
    if let Ok(mut g) = harness.lock() {
        g.required_token = Some("shared-window-token".to_owned());
    }

    let (tx1, rx1) = mpsc::channel();
    let (tx2, rx2) = mpsc::channel();
    let mut win1 = LiveTransport::new(
        base_url.clone(),
        Some("shared-window-token".to_owned()),
        None,
        Arc::new(move |ev| {
            let _ = tx1.send(ev);
        }),
    );
    let mut win2 = LiveTransport::new(
        base_url.clone(),
        Some("shared-window-token".to_owned()),
        None,
        Arc::new(move |ev| {
            let _ = tx2.send(ev);
        }),
    );
    let mut app1 = VfWebApp::new(ThemeMode::Light, false);
    let mut app2 = VfWebApp::new(ThemeMode::Light, false);

    // Both windows connect to the same endpoint with distinct targets or shared session.
    win1.boot_with_target(
        &mut app1,
        None,
        Some(super::BootTarget::Branch {
            session: "sess-1".to_owned(),
            branch: "main".to_owned(),
        }),
    );
    win2.boot_with_target(
        &mut app2,
        None,
        Some(super::BootTarget::Branch {
            session: "sess-1".to_owned(),
            branch: "main".to_owned(),
        }),
    );
    pump_until(&rx1, &mut win1, &mut app1, |a, _| {
        matches!(a.state.connection, ConnectionStatus::Connected)
    });
    pump_until(&rx2, &mut win2, &mut app2, |a, _| {
        matches!(a.state.connection, ConnectionStatus::Connected)
    });

    // A live SSE broadcast reaches both windows concurrently.
    let seq1 = if let Ok(mut g) = harness.lock() {
        let nid = g.next_node_id;
        g.next_node_id += 1;
        let node = Node {
            id: nid,
            session_uid: "sess-1".to_owned(),
            parent_id: g.nodes.last().map(|n| n.id),
            gen_id: None,
            kind: NodeKind::User,
            call_node_id: None,
            call_id: None,
            body: "dual-window-sync-1".to_owned(),
            body_bytes: None,
            body_truncated: false,
            meta: None,
            blobs: Vec::new(),
            created_ms: 2100,
        };
        g.nodes.push(node.clone());
        g.broadcast(ServerEvent::NodeCommitted {
            session_uid: "sess-1".to_owned(),
            branch_id: "main".to_owned(),
            node,
        })
    } else {
        0
    };
    pump_until(&rx1, &mut win1, &mut app1, |a, _| a.state.last_seq >= seq1);
    pump_until(&rx2, &mut win2, &mut app2, |a, _| a.state.last_seq >= seq1);
    assert!(
        app1.state
            .nodes
            .values()
            .any(|n| n.body == "dual-window-sync-1")
    );
    assert!(
        app2.state
            .nodes
            .values()
            .any(|n| n.body == "dual-window-sync-1")
    );

    // Signing out in window 1 and syncing window 2 strips the cached token from both windows.
    win1.execute_intents(&mut app1, vec![ClientIntent::SignOut]);
    let effects = win1.take_host_effects();
    assert!(effects.iter().any(|eff| matches!(
        eff,
        HostEffect::ClearBearerToken { base_url: url } if url == &base_url
    )));
    win2.clear_bearer_token_and_require_sign_in(&mut app2);
    assert!(matches!(
        app1.state.connection,
        ConnectionStatus::AuthRequired
    ));
    assert!(matches!(
        app2.state.connection,
        ConnectionStatus::AuthRequired
    ));

    win2.open_branch(&mut app2, "sess-2", "main");
    pump_until(&rx2, &mut win2, &mut app2, |a, _| {
        matches!(a.state.connection, ConnectionStatus::AuthRequired)
            && harness.lock().ok().is_some_and(|g| {
                g.request_auth_headers
                    .iter()
                    .any(|(p, _)| p.starts_with("/v1/sessions/sess-2/"))
            })
    });
    let win2_headers: Vec<Option<String>> = harness
        .lock()
        .map(|g| {
            g.request_auth_headers
                .iter()
                .filter(|(p, _)| p.starts_with("/v1/sessions/sess-2/"))
                .map(|(_, h)| h.clone())
                .collect()
        })
        .unwrap_or_default();
    assert!(!win2_headers.is_empty());
    assert!(win2_headers.iter().all(Option::is_none));

    // Broadcasting a fresh bearer token reconnects both windows.
    win1.set_bearer_token(&mut app1, Some("shared-window-token".to_owned()));
    win2.set_bearer_token(&mut app2, Some("shared-window-token".to_owned()));
    pump_until(&rx1, &mut win1, &mut app1, |a, _| {
        matches!(a.state.connection, ConnectionStatus::Connected)
    });
    pump_until(&rx2, &mut win2, &mut app2, |a, _| {
        matches!(a.state.connection, ConnectionStatus::Connected)
    });

    // Closing window 2 leaves window 1 SSE stream alive for subsequent events.
    win2.shutdown();
    let seq2 = if let Ok(mut g) = harness.lock() {
        let nid = g.next_node_id;
        g.next_node_id += 1;
        let node = Node {
            id: nid,
            session_uid: "sess-1".to_owned(),
            parent_id: g.nodes.last().map(|n| n.id),
            gen_id: None,
            kind: NodeKind::User,
            call_node_id: None,
            call_id: None,
            body: "window-1-still-alive".to_owned(),
            body_bytes: None,
            body_truncated: false,
            meta: None,
            blobs: Vec::new(),
            created_ms: 2200,
        };
        g.nodes.push(node.clone());
        g.broadcast(ServerEvent::NodeCommitted {
            session_uid: "sess-1".to_owned(),
            branch_id: "main".to_owned(),
            node,
        })
    } else {
        0
    };
    pump_until(&rx1, &mut win1, &mut app1, |a, _| a.state.last_seq >= seq2);
    assert!(
        app1.state
            .nodes
            .values()
            .any(|n| n.body == "window-1-still-alive")
    );

    win1.shutdown();
}

#[cfg(unix)]
#[test]
fn real_harness_daemon_dual_window_live_sync_and_secondary_close() {
    use std::sync::atomic::{AtomicU64, Ordering};

    let Some(bin) = std::env::var_os("VESPERFORGE_HARNESS_BIN")
        .map(std::path::PathBuf::from)
        .filter(|p| p.is_file())
    else {
        return;
    };
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let root_dir = std::env::temp_dir().join(format!(
        "vf-real-dual-window-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let data_dir = root_dir.join("data");
    let ws_dir = root_dir.join("ws");
    let _ = std::fs::create_dir_all(&data_dir);
    let _ = std::fs::create_dir_all(&ws_dir);
    let ws_str = ws_dir.to_string_lossy().into_owned();
    let secret = "vf-test-dual-window-token";
    let info = match crate::endpoint::spawn_and_wait_service_daemon(
        &bin,
        &data_dir,
        Some("127.0.0.1:0"),
        &[("VF_HARNESS_TOKEN", secret)],
        Some(secret),
    ) {
        Ok(info) => info,
        Err(err) => panic!("failed to spawn real harness daemon for dual-window test: {err}"),
    };

    struct DaemonGuard {
        pid: u32,
        dir: std::path::PathBuf,
    }
    impl Drop for DaemonGuard {
        fn drop(&mut self) {
            if self.pid > 1 {
                unsafe {
                    libc::kill(self.pid as libc::pid_t, libc::SIGTERM);
                }
            }
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
    let _guard = DaemonGuard {
        pid: info.pid,
        dir: root_dir,
    };

    let base_url = info.listen_url.clone();
    let (tx1, rx1) = mpsc::channel();
    let (tx2, rx2) = mpsc::channel();
    let mut win1 = LiveTransport::new(
        base_url.clone(),
        Some(secret.to_owned()),
        None,
        Arc::new(move |ev| {
            let _ = tx1.send(ev);
        }),
    );
    let mut win2 = LiveTransport::new(
        base_url,
        Some(secret.to_owned()),
        None,
        Arc::new(move |ev| {
            let _ = tx2.send(ev);
        }),
    );
    let mut app1 = VfWebApp::new(ThemeMode::Light, false);
    let mut app2 = VfWebApp::new(ThemeMode::Light, false);

    win1.boot(&mut app1, Some(&ws_str));
    pump_until(&rx1, &mut win1, &mut app1, |a, _| {
        a.state.session.is_some() && matches!(a.state.connection, ConnectionStatus::Connected)
    });
    let sid = app1
        .state
        .session
        .as_ref()
        .map(|s| s.uid.clone())
        .unwrap_or_default();
    assert!(!sid.is_empty());

    win2.boot_with_target(
        &mut app2,
        Some(&ws_str),
        Some(super::BootTarget::Branch {
            session: sid.clone(),
            branch: "main".to_owned(),
        }),
    );
    pump_until(&rx2, &mut win2, &mut app2, |a, _| {
        a.state.session.as_ref().map(|s| s.uid.as_str()) == Some(sid.as_str())
            && matches!(a.state.connection, ConnectionStatus::Connected)
    });

    // A command from window 2 streams over SSE to window 1.
    let seq1_before = app1.state.last_seq;
    win2.execute_intents(
        &mut app2,
        vec![ClientIntent::SetContextConfig {
            session_uid: sid.clone(),
            branch_id: "main".to_owned(),
            limits: vf_web::state::PathContextLimits::default(),
            op_id: "op-dual-win2".to_owned(),
        }],
    );
    pump_until(&rx1, &mut win1, &mut app1, |a, _| {
        a.state.last_seq > seq1_before
    });

    // Closing window 2 keeps window 1 live and responsive to further updates.
    win2.shutdown();
    let seq1_after_close = app1.state.last_seq;
    win1.execute_intents(
        &mut app1,
        vec![ClientIntent::SetContextConfig {
            session_uid: sid,
            branch_id: "main".to_owned(),
            limits: vf_web::state::PathContextLimits::default(),
            op_id: "op-dual-win1-after-close".to_owned(),
        }],
    );
    pump_until(&rx1, &mut win1, &mut app1, |a, _| {
        a.state.last_seq > seq1_after_close
    });

    win1.shutdown();
}

#[test]
fn shared_ui_state_preserves_drafts_and_preferences_across_windows() {
    use std::sync::atomic::{AtomicU64, Ordering};

    use vf_web::app::UiEvent;

    use crate::storage::{SharedUiState, load_ui_state};

    static SEQ: AtomicU64 = AtomicU64::new(1);
    let root = std::env::temp_dir().join(format!(
        "vf-shared-ui-state-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let path = root.join("ui-state.json");
    let shared = SharedUiState::from_path(Some(path.clone()));

    let (base_url, _harness) = spawn_loopback_harness(false);
    let (tx1, rx1) = mpsc::channel();
    let (tx2, rx2) = mpsc::channel();
    let mut win1 = LiveTransport::with_shared_ui_state(
        base_url.clone(),
        None,
        shared.clone(),
        Arc::new(move |ev| {
            let _ = tx1.send(ev);
        }),
    );
    let mut win2 = LiveTransport::with_shared_ui_state(
        base_url,
        None,
        shared,
        Arc::new(move |ev| {
            let _ = tx2.send(ev);
        }),
    );
    let mut app1 = VfWebApp::new(ThemeMode::Light, false);
    let mut app2 = VfWebApp::new(ThemeMode::Light, false);
    app1.set_now_ms(1000);
    app1.set_local_clock_ms(1_735_689_600_000);
    app2.set_now_ms(1000);
    app2.set_local_clock_ms(1_735_689_600_000);

    win1.boot_with_target(
        &mut app1,
        None,
        Some(super::BootTarget::Branch {
            session: "sess-1".to_owned(),
            branch: "main".to_owned(),
        }),
    );
    win2.boot_with_target(
        &mut app2,
        None,
        Some(super::BootTarget::Branch {
            session: "sess-2".to_owned(),
            branch: "main".to_owned(),
        }),
    );
    pump_until(&rx1, &mut win1, &mut app1, |a, _| {
        matches!(a.state.connection, ConnectionStatus::Connected)
    });
    pump_until(&rx2, &mut win2, &mut app2, |a, _| {
        matches!(a.state.connection, ConnectionStatus::Connected)
    });

    let _ = app1.dispatch_ui_event(UiEvent::ComposerInput {
        text: "window one draft".to_owned(),
    });
    win1.flush_drafts(&mut app1, true);
    win1.save_font_scale(1.2);

    let _ = app2.dispatch_ui_event(UiEvent::ComposerInput {
        text: "window two draft".to_owned(),
    });
    win2.flush_drafts(&mut app2, true);
    win2.save_window_size(1280, 800);
    win2.shutdown();

    let persisted = load_ui_state(&path);
    assert_eq!(persisted.font_scale, Some(1.2));
    assert_eq!(persisted.window_size, Some((1280, 800)));
    assert_eq!(
        persisted
            .drafts
            .get("vf.draft:sess-1:main")
            .map(|d| d.t.as_str()),
        Some("window one draft")
    );
    assert_eq!(
        persisted
            .drafts
            .get("vf.draft:sess-2:main")
            .map(|d| d.t.as_str()),
        Some("window two draft")
    );

    win1.shutdown();
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn new_session_failure_without_active_session_falls_back_to_default_session_with_toast() {
    let (base_url, _harness) = spawn_loopback_harness(false);
    let (tx, rx) = mpsc::channel();
    let mut transport = LiveTransport::new(
        base_url,
        None,
        None,
        Arc::new(move |ev| {
            let _ = tx.send(ev);
        }),
    );
    transport.default_cwd = Some("/Users/dev/default-ws".to_owned());
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.set_now_ms(1000);
    app.set_local_clock_ms(1_735_689_600_000);

    transport.execute_intents(
        &mut app,
        vec![ClientIntent::NewSession {
            cwd: "/nonexistent/bad".to_owned(),
        }],
    );

    pump_until(&rx, &mut transport, &mut app, |a, _| {
        matches!(a.state.connection, ConnectionStatus::Connected)
            && a.state.session.as_ref().is_some_and(|s| s.uid == "sess-1")
    });

    let toast = app
        .state
        .toast
        .as_ref()
        .expect("error toast should remain visible after fallback boot");
    assert_eq!(toast.tone, vf_web::state::ToastTone::Danger);
    assert!(
        toast.text.contains("Directory does not exist"),
        "unexpected toast text: {}",
        toast.text
    );
    transport.shutdown();
}

#[test]
fn rejected_worker_context_commands_reload_team_snapshot_to_rollback_optimistic_preset() {
    let (base_url, harness) = spawn_loopback_harness(false);
    let (tx, rx) = mpsc::channel();
    let mut transport = LiveTransport::new(
        base_url,
        None,
        None,
        Arc::new(move |ev| {
            let _ = tx.send(ev);
        }),
    );
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.set_now_ms(1000);
    app.set_local_clock_ms(1_735_689_600_000);

    transport.execute_intents(&mut app, vec![ClientIntent::OpenTeam { team_id: 7 }]);
    pump_until(&rx, &mut transport, &mut app, |a, _| {
        a.active_team_id() == Some(7)
            && a.team
                .as_ref()
                .is_some_and(|t| t.snapshot.members.len() == 2)
    });

    for (op_id, intent) in [
        (
            "op-worker-reject-cfg",
            ClientIntent::SetContextConfig {
                session_uid: "sess-worker-reject".to_owned(),
                branch_id: "main".to_owned(),
                limits: vf_web::state::PathContextLimits {
                    ratio: Some(80),
                    ..Default::default()
                },
                op_id: "op-worker-reject-cfg".to_owned(),
            },
        ),
        (
            "op-worker-reject-compact",
            ClientIntent::Compact {
                session_uid: "sess-worker-reject".to_owned(),
                branch_id: "main".to_owned(),
                op_id: "op-worker-reject-compact".to_owned(),
            },
        ),
        (
            "op-worker-reject-model",
            ClientIntent::SelectModel {
                session_uid: "sess-worker-reject".to_owned(),
                branch_id: "main".to_owned(),
                expected_head: None,
                model: "qwen3.8-27b".to_owned(),
                effort: None,
                op_id: "op-worker-reject-model".to_owned(),
            },
        ),
    ] {
        if let Some(team) = app.team.as_mut()
            && let Some(member) = team
                .snapshot
                .members
                .iter_mut()
                .find(|m| m.session == "sess-worker-reject")
        {
            member.context_pending_ratio = Some(80);
        }
        let cmds_before = harness.lock().map(|g| g.commands.len()).unwrap_or(0);
        transport.execute_intents(&mut app, vec![intent]);
        pump_until(&rx, &mut transport, &mut app, |a, _| {
            let sent = harness
                .lock()
                .map(|g| g.commands.len() > cmds_before)
                .unwrap_or(false);
            let rolled_back = a.team.as_ref().is_some_and(|t| {
                t.snapshot
                    .members
                    .iter()
                    .find(|m| m.session == "sess-worker-reject")
                    .is_some_and(|m| {
                        m.context_pending_ratio.is_none() && m.context_ratio == Some(60)
                    })
            });
            sent && rolled_back
        });
        assert!(
            app.state.toast.is_none(),
            "{op_id}: worker rejection should not overwrite Lead toast"
        );
    }

    transport.shutdown();
}

#[test]
fn a_failed_sandbox_answer_settles_only_its_own_operation() {
    let (base_url, harness) = spawn_loopback_harness(false);
    let (tx, rx) = mpsc::channel();
    let mut transport = LiveTransport::new(
        base_url,
        None,
        None,
        Arc::new(move |ev| {
            let _ = tx.send(ev);
        }),
    );
    let fixture: Value =
        serde_json::from_str(include_str!("../../../../fixtures/sandbox-protocol.json"))
            .expect("fixture");
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.load_path_snapshot(serde_json::from_value(fixture["waiting"].clone()).expect("snapshot"));
    let keep = |app: &mut VfWebApp| {
        app.state.toast = None;
        app.state
            .pending_sandbox_ops
            .insert("op-keep".to_owned(), 2);
        app.state.execs.get_mut(&2).expect("call").sandbox_decision =
            SandboxDecisionState::KeptDenied;
        vec![ClientIntent::SandboxKeepDenied {
            session_uid: "sandbox-1".to_owned(),
            branch_id: "main".to_owned(),
            call_node_id: 2,
            op_id: "op-keep".to_owned(),
        }]
    };
    let waits = |app: &VfWebApp| {
        let decided = app.state.execs[&2].sandbox_decision != SandboxDecisionState::None;
        assert_eq!(
            app.state.pending_sandbox_ops.contains_key("op-keep"),
            decided
        );
        decided
    };
    let settle = |transport: &mut LiveTransport, app: &mut VfWebApp| {
        let reply = rx.recv_timeout(Duration::from_secs(5)).expect("reply");
        transport.handle_event(app, reply);
    };

    // Another command fails at the same address.
    let answer = keep(&mut app);
    for other in [
        ClientIntent::TogglePluginDisabled {
            plugin_id: "p".to_owned(),
            disabled: true,
        },
        ClientIntent::ForkBranch {
            session_uid: "sandbox-1".to_owned(),
            branch_id: "main".to_owned(),
            node_id: 1,
            new_branch_name: "side".to_owned(),
            op_id: "op-fork".to_owned(),
        },
    ] {
        app.state.toast = None;
        transport.execute_intents(&mut app, vec![other]);
        settle(&mut transport, &mut app);
        assert!(app.state.toast.is_some() && waits(&app));
    }

    // The answer itself fails.
    app.state.toast = None;
    transport.execute_intents(&mut app, answer);
    settle(&mut transport, &mut app);
    assert!(app.state.toast.is_some() && !waits(&app));

    // The address moves on before the reply, then before the request.
    let answer = keep(&mut app);
    transport.execute_intents(&mut app, answer);
    transport.address_generation += 1;
    settle(&mut transport, &mut app);
    assert!(app.state.toast.is_none() && !waits(&app));

    let sent = harness.lock().expect("harness").commands.len();
    let answer = keep(&mut app);
    transport.address_loading = true;
    transport.execute_intents(&mut app, answer);
    assert!(app.state.toast.is_none() && !waits(&app));

    // A message in the same batch as a fork still goes out.
    transport.address_loading = false;
    transport.execute_intents(
        &mut app,
        vec![
            ClientIntent::ForkBranch {
                session_uid: "sandbox-1".to_owned(),
                branch_id: "main".to_owned(),
                node_id: 1,
                new_branch_name: "side".to_owned(),
                op_id: "op-fork".to_owned(),
            },
            ClientIntent::Submit {
                session_uid: "sandbox-1".to_owned(),
                branch_id: "main".to_owned(),
                submit: SubmitKind::Prompt,
                turn_key: "turn".to_owned(),
                head_node_id: None,
                text: "hello".to_owned(),
                attachment_blobs: Vec::new(),
                op_id: "op-send".to_owned(),
            },
        ],
    );
    settle(&mut transport, &mut app);
    settle(&mut transport, &mut app);
    transport.shutdown();
    assert_eq!(
        harness.lock().expect("harness").commands.len(),
        sent + 2,
        "only the answer was withheld"
    );
}

#[test]
fn a_message_reply_settles_its_send_after_the_address_moves_on() {
    const KEY: &str = "vf.draft:sandbox-1:main";
    let (base_url, _harness) = spawn_loopback_harness(false);
    let (tx, rx) = mpsc::channel();
    let mut transport = LiveTransport::new(
        base_url,
        None,
        None,
        Arc::new(move |ev| {
            let _ = tx.send(ev);
        }),
    );
    // The loopback harness accepts every prompt and rejects a steer of this session.
    for (kind, kept) in [(SubmitKind::Prompt, ""), (SubmitKind::Steer, "hello")] {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.load_drafts(vec![(
            KEY.to_owned(),
            json!({ "t": "hello", "at": 0 }).to_string(),
        )]);
        let draft = app.composer.draft_for("sandbox-1", "main");
        transport.ui_state.mutate_and_save(|state| {
            let stored = vf_web::draft_store::Stored {
                t: "hello".to_owned(),
                at: 0,
            };
            state.drafts.insert(KEY.to_owned(), stored);
            true
        });
        let target = SendTarget {
            kind,
            turn_key: "turn".to_owned(),
            head_node_id: None,
            op_id: "op-send".to_owned(),
        };
        app.composer
            .begin_pending_send("sandbox-1", "main", target, draft);
        transport.execute_intents(
            &mut app,
            vec![ClientIntent::Submit {
                session_uid: "sandbox-1".to_owned(),
                branch_id: "main".to_owned(),
                submit: kind,
                turn_key: "turn".to_owned(),
                head_node_id: None,
                text: "hello".to_owned(),
                attachment_blobs: Vec::new(),
                op_id: "op-send".to_owned(),
            }],
        );
        // Each frame looks at the drafts, and a send in flight keeps its stored text.
        transport.flush_drafts(&mut app, false);
        assert!(transport.ui_state().drafts.contains_key(KEY));
        transport.address_generation += 1;
        let reply = rx.recv_timeout(Duration::from_secs(5)).expect("reply");
        transport.handle_event(&mut app, reply);

        assert!(app.composer.pending_sends.is_empty(), "{kind:?}");
        assert_eq!(app.composer.draft_for("sandbox-1", "main").text, kept);
        assert_eq!(app.state.toast.is_some(), kind == SubmitKind::Steer);
        assert_eq!(
            transport.ui_state().drafts.contains_key(KEY),
            kind == SubmitKind::Steer,
            "an accepted message leaves no stored draft"
        );
    }
    transport.shutdown();
}

#[test]
fn plugin_undo_reply_preserves_inverse_arguments() {
    let payload = r#"{"undo":{"label":"Updated","tool":"level.set","args":{"level":1}}}"#;
    assert!(matches!(
        super::fetch::build_plugin_reply(
            "ui_call", "home".into(), "write".into(), 200, payload.into()
        ),
        Some(vf_web::app::UiEvent::PluginReply { payload: body, .. }) if body == payload
    ));
}

#[test]
fn plugin_query_intent_reaches_the_transport() {
    let (url, harness) = spawn_loopback_harness(false);
    let (tx, rx) = mpsc::channel();
    let mut transport = LiveTransport::new(
        url,
        None,
        None,
        Arc::new(move |event| {
            let _ = tx.send(event);
        }),
    );
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    transport.execute_intents(
        &mut app,
        vec![ClientIntent::PluginQuery {
            session_uid: String::new(),
            plugin_id: "catalog".into(),
            request: "q1".into(),
            tool: "lookup".into(),
            args: json!({"cursor":"next"}),
        }],
    );
    pump_until(&rx, &mut transport, &mut app, |_, _| {
        harness
            .lock()
            .unwrap()
            .request_auth_headers
            .iter()
            .any(|(path, _)| path == "/v1/plugins/catalog/ui-call")
    });
    transport.shutdown();
}

#[test]
fn global_plugins_stream_connects_delivers_patches_reconnects_and_closes_on_session_open() {
    let (url, harness) = spawn_loopback_harness(false);
    let (tx, rx) = mpsc::channel();
    let mut transport = LiveTransport::new(
        url,
        None,
        None,
        Arc::new(move |event| {
            let _ = tx.send(event);
        }),
    );
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.state.register_plugin_entry(PluginRegistration {
        plugin_id: "image-studio".into(),
        content_hash: "hash".into(),
        origin: vf_harness_proto::ext::Origin::UserGlobal,
        ..Default::default()
    });

    // ClearSessionAddress opens /v1/plugins/events.
    transport.execute_intents(&mut app, vec![ClientIntent::ClearSessionAddress]);
    pump_until(&rx, &mut transport, &mut app, |app, _| {
        app.state.connection == ConnectionStatus::Connected
            && harness
                .lock()
                .unwrap()
                .request_auth_headers
                .iter()
                .any(|(path, _)| path == "/v1/plugins/events")
    });

    // Global PluginViewPatch arrives and updates vf-web state.
    assert!(!harness.lock().unwrap().subscribers.is_empty());
    let patch = serde_json::to_string(&vf_harness_proto::events::PluginViewPatch {
        plugin_id: "image-studio".into(),
        live_state_seq: Some(2),
        live_state: std::collections::BTreeMap::from([("status".into(), json!("ready"))]),
        ..Default::default()
    })
    .unwrap();
    let chunk = sse_chunk(&format!("data: {patch}\n\n"));
    for mut sub in harness
        .lock()
        .unwrap()
        .subscribers
        .iter()
        .filter_map(|s| s.try_clone().ok())
    {
        let _ = sub.write_all(chunk.as_bytes());
        let _ = sub.flush();
    }
    pump_until(&rx, &mut transport, &mut app, |app, _| {
        app.state
            .plugin_view_data
            .get("image-studio")
            .is_some_and(|v| v["live_state"]["status"] == "ready")
    });

    // ReconnectStream reconnects /v1/plugins/events without opening a session.
    let connects_before = harness.lock().unwrap().sse_connects;
    transport.execute_intents(&mut app, vec![ClientIntent::ReconnectStream]);
    pump_until(&rx, &mut transport, &mut app, |app, _| {
        harness.lock().unwrap().sse_connects > connects_before
            && app.state.connection == ConnectionStatus::Connected
    });
    assert!(
        !harness
            .lock()
            .unwrap()
            .request_auth_headers
            .iter()
            .any(|(path, _)| path == "/v1/sessions")
    );

    // Opening a session replaces slot 0 (no dual stream).
    transport.execute_intents(
        &mut app,
        vec![ClientIntent::CheckoutBranch {
            session_uid: "sess-1".into(),
            branch_id: "main".into(),
        }],
    );
    pump_until(&rx, &mut transport, &mut app, |_, _| {
        harness
            .lock()
            .unwrap()
            .request_auth_headers
            .iter()
            .any(|(path, _)| path.starts_with("/v1/sessions/sess-1/branches/main/events"))
    });
    assert!(matches!(
        transport.connection_target,
        Some(super::ConnectionTarget::Branch { .. })
    ));
    transport.shutdown();
}

#[test]
fn branch_gap_event_reloads_main_branch_and_team_lead_snapshots() {
    let (base_url, harness) = spawn_loopback_harness(false);
    harness.lock().unwrap().nodes.push(
        serde_json::from_value(json!({
            "id": 1, "session_uid": "sess-1", "kind": "user", "body": "seed", "created_ms": 1
        }))
        .expect("seed node"),
    );
    let (tx, rx) = mpsc::channel();
    let mut transport = LiveTransport::new(
        base_url,
        None,
        None,
        Arc::new(move |ev| {
            let _ = tx.send(ev);
        }),
    );
    let mut app = VfWebApp::new(ThemeMode::Light, false);

    // 1. MainBranch: parent gap NodeCommitted triggers branch snapshot reload.
    transport.load_branch_snapshot(&mut app, "sess-1", "main", super::fetch::AfterLoad::Nothing);
    pump_until(&rx, &mut transport, &mut app, |app, _| {
        app.state
            .session
            .as_ref()
            .is_some_and(|s| s.uid == "sess-1")
            && app.state.connection == ConnectionStatus::Connected
            && harness.lock().unwrap().sse_connects >= 1
    });
    let main_gets_before = harness
        .lock()
        .unwrap()
        .request_auth_headers
        .iter()
        .filter(|(p, _)| p == "/v1/sessions/sess-1/branches/main")
        .count();
    let main_gap = serde_json::to_string(&Envelope {
        seq: Some(99),
        run: None,
        addr: vf_harness_proto::tree::SessionAddr {
            session: "sess-1".to_owned(),
            branch: "main".to_owned(),
        },
        ev: vf_harness_proto::events::ServerEvent::NodeCommitted {
            session_uid: "sess-1".to_owned(),
            branch_id: "main".to_owned(),
            node: serde_json::from_value(json!({
                "id": 500, "session_uid": "sess-1", "parent_id": 499,
                "kind": "assistant", "body": "after gap", "created_ms": 500
            }))
            .expect("gap node"),
        },
    })
    .expect("main gap json");
    let chunk = sse_chunk(&format!("id: 99\ndata: {main_gap}\n\n"));
    for mut sub in harness
        .lock()
        .unwrap()
        .subscribers
        .iter()
        .filter_map(|s| s.try_clone().ok())
    {
        let _ = sub.write_all(chunk.as_bytes());
        let _ = sub.flush();
    }
    pump_until(&rx, &mut transport, &mut app, |_, _| {
        harness
            .lock()
            .unwrap()
            .request_auth_headers
            .iter()
            .filter(|(p, _)| p == "/v1/sessions/sess-1/branches/main")
            .count()
            > main_gets_before
    });

    // 2. TeamLead: parent gap NodeCommitted triggers team + lead snapshot reload.
    let sse_before_team = harness.lock().unwrap().sse_connects;
    transport.load_team_snapshot(&mut app, 7, false);
    pump_until(&rx, &mut transport, &mut app, |app, _| {
        app.active_team_id() == Some(7)
            && harness.lock().unwrap().sse_connects >= sse_before_team + 2
    });
    let lead_uid = app.team.as_ref().expect("team").snapshot.lead.clone();
    let lead_path = format!("/v1/sessions/{lead_uid}/branches/main");
    let lead_gets_before = harness
        .lock()
        .unwrap()
        .request_auth_headers
        .iter()
        .filter(|(p, _)| p == &lead_path)
        .count();
    let team_gap = serde_json::to_string(&Envelope {
        seq: Some(100),
        run: None,
        addr: vf_harness_proto::tree::SessionAddr {
            session: lead_uid.clone(),
            branch: "main".to_owned(),
        },
        ev: vf_harness_proto::events::ServerEvent::NodeCommitted {
            session_uid: lead_uid.clone(),
            branch_id: "main".to_owned(),
            node: serde_json::from_value(json!({
                "id": 600, "session_uid": lead_uid, "parent_id": 599,
                "kind": "assistant", "body": "lead after gap", "created_ms": 600
            }))
            .expect("lead gap node"),
        },
    })
    .expect("team gap json");
    let lead_chunk = sse_chunk(&format!("id: 100\ndata: {team_gap}\n\n"));
    for mut sub in harness
        .lock()
        .unwrap()
        .subscribers
        .iter()
        .filter_map(|s| s.try_clone().ok())
    {
        let _ = sub.write_all(lead_chunk.as_bytes());
        let _ = sub.flush();
    }
    pump_until(&rx, &mut transport, &mut app, |_, _| {
        harness
            .lock()
            .unwrap()
            .request_auth_headers
            .iter()
            .filter(|(p, _)| p == &lead_path)
            .count()
            > lead_gets_before
    });
    transport.shutdown();
}
