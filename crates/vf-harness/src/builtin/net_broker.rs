//! Resolve, authorize and connect a service's network requests.

use std::collections::{HashMap, HashSet};
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::{Engine, engine::general_purpose::STANDARD};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::net::TcpStream;
use tokio::sync::{Semaphore, mpsc};
use tokio::task::JoinSet;
use tokio_tungstenite::tungstenite::{Message, protocol::WebSocketConfig};
use url::{Host, Url};
use vf_harness_proto::ext::{NetworkSpec, RpcRequest};

use crate::ext::BoxFuture;
use crate::ext::manifest::{EndpointHost, blocked_ip, endpoint};
use crate::ext::services::{
    NetError, NetHttpRequest, NetHttpResponse, NetworkConnector, NetworkSession, WsFrame, WsOpenRequest,
};

const INLINE_LIMIT: usize = 256 * 1024;
const TIMEOUT: Duration = Duration::from_secs(15);

pub trait DnsResolver: Send + Sync {
    fn resolve<'a>(&'a self, host: &'a str, port: u16) -> BoxFuture<'a, io::Result<Vec<SocketAddr>>>;
}

struct SystemDns;

impl DnsResolver for SystemDns {
    fn resolve<'a>(&'a self, host: &'a str, port: u16) -> BoxFuture<'a, io::Result<Vec<SocketAddr>>> {
        Box::pin(async move { Ok(tokio::net::lookup_host((host, port)).await?.collect()) })
    }
}

#[derive(Clone)]
pub struct ReqwestWsNetworkConnector {
    dns: Arc<dyn DnsResolver>,
    protected: Arc<Mutex<HashSet<(String, u16)>>>,
}

impl Default for ReqwestWsNetworkConnector {
    fn default() -> Self {
        Self::new(Arc::new(SystemDns), [])
    }
}

impl ReqwestWsNetworkConnector {
    pub fn new(dns: Arc<dyn DnsResolver>, ports: impl IntoIterator<Item = u16>) -> Self {
        Self { dns, protected: Arc::new(Mutex::new(ports.into_iter().map(|port| (String::new(), port)).collect())) }
    }

    pub fn protect_listener(&self, addr: SocketAddr) {
        let ip = addr.ip().to_canonical();
        let host = if ip.is_unspecified() { String::new() } else { ip.to_string() };
        self.protected.lock().unwrap().insert((host, addr.port()));
    }

    pub async fn protect_model(&self, url: &Url) {
        let Some((host, port)) = url.host_str().zip(url.port_or_known_default()) else { return };
        let host = host.trim_start_matches('[').trim_end_matches(']');
        self.protected.lock().unwrap().insert((host.to_owned(), port));
        match tokio::time::timeout(Duration::from_secs(2), self.dns.resolve(host, port)).await {
            Ok(Ok(addresses)) if !addresses.is_empty() => {
                for addr in addresses {
                    self.protect_listener(addr);
                }
            }
            _ => {
                self.protected.lock().unwrap().insert((String::new(), port));
            }
        }
    }

    fn is_protected(&self, host: &str, port: u16) -> bool {
        let protected = self.protected.lock().unwrap();
        protected.contains(&(String::new(), port)) || protected.contains(&(host.to_owned(), port))
    }

    async fn verified(
        &self, spec: &NetworkSpec, raw: &str, websocket: bool,
    ) -> Result<(Url, Vec<SocketAddr>), NetError> {
        let url = Url::parse(raw).map_err(NetError::transport)?;
        let secure = if websocket { "wss" } else { "https" };
        let clear = if websocket { "ws" } else { "http" };
        if !(url.scheme() == clear || (spec.tls && url.scheme() == secure))
            || !url.username().is_empty() || url.password().is_some()
            || url.fragment().is_some()
        {
            return Err(NetError::EndpointDenied);
        }

        let port = url.port_or_known_default().ok_or(NetError::EndpointDenied)?;
        if self.is_protected(url.host_str().unwrap_or_default(), port) {
            return Err(NetError::HostEndpointProtected);
        }
        let host = url.host().ok_or(NetError::EndpointDenied)?;
        let literal = match host {
            Host::Ipv4(ip) => Some(IpAddr::V4(ip)),
            Host::Ipv6(ip) => Some(IpAddr::V6(ip).to_canonical()),
            Host::Domain(_) => None,
        };
        let name = url.host_str().ok_or(NetError::EndpointDenied)?;
        let rules: Vec<_> = spec.endpoints.iter().filter_map(|s| endpoint(s))
            .filter(|(rule, p)| port == *p && match rule {
                EndpointHost::Ip(net) => literal.is_some_and(|ip| net.contains(&ip)),
                EndpointHost::Domain(domain) => literal.is_none() && domain == name,
                EndpointHost::Wildcard(domain) => literal.is_none()
                    && name.strip_suffix(domain).is_some_and(|prefix| prefix.ends_with('.')),
            })
            .map(|(rule, _)| rule)
            .collect();
        if rules.is_empty() {
            return Err(NetError::EndpointDenied);
        }
        let mut addresses = if let Some(ip) = literal {
            vec![SocketAddr::new(ip, port)]
        } else {
            tokio::time::timeout(TIMEOUT, self.dns.resolve(name, port)).await
                .map_err(NetError::transport)?.map_err(NetError::transport)?
        };
        if addresses.is_empty() {
            return Err(NetError::Transport("no addresses found".into()));
        }
        for address in &mut addresses {
            let ip = address.ip().to_canonical();
            if self.is_protected(&ip.to_string(), address.port()) {
                return Err(NetError::HostEndpointProtected);
            }
            let private = match ip {
                IpAddr::V4(ip) => ip.is_private(),
                IpAddr::V6(ip) => ip.is_unique_local(),
            };
            let explicit_loopback = name == "localhost" || literal.is_some_and(|ip| ip.is_loopback());
            let explicit_private = literal.is_some() || name.ends_with(".local");
            if address.port() != port || blocked_ip(ip)
                || (ip.is_loopback() && !explicit_loopback)
                || (name == "localhost" && !ip.is_loopback())
                || (private && !explicit_private)
            {
                return Err(NetError::DnsRebindingBlocked);
            }
            if address.ip() != ip {
                *address = SocketAddr::new(ip, port);
            }
        }
        Ok((url, addresses))
    }
}

struct BrokerSession {
    connector: ReqwestWsNetworkConnector,
    network: NetworkSpec,
    events: mpsc::Sender<RpcRequest>,
    http_slots: Arc<Semaphore>,
    ws_slots: Arc<Semaphore>,
    sockets: Mutex<(HashMap<String, mpsc::Sender<Message>>, JoinSet<()>)>,
}

impl NetworkConnector for ReqwestWsNetworkConnector {
    fn session(&self, spec: &NetworkSpec, events: mpsc::Sender<RpcRequest>) -> Box<dyn NetworkSession> {
        Box::new(BrokerSession {
            connector: self.clone(),
            network: spec.clone(),
            events,
            http_slots: Arc::new(Semaphore::new(8)),
            ws_slots: Arc::new(Semaphore::new(4)),
            sockets: Mutex::default(),
        })
    }
}

impl NetworkSession for BrokerSession {
    fn http(&self, request: NetHttpRequest) -> BoxFuture<'_, Result<NetHttpResponse, NetError>> {
        Box::pin(async move {
            let permit = self.http_slots.clone().try_acquire_owned().map_err(|_| NetError::Busy)?;
            let body = STANDARD.decode(&request.body_base64).map_err(NetError::transport)?;
            if body.len() > INLINE_LIMIT {
                return Err(NetError::SizeLimit);
            }
            let (url, addresses) = self.connector.verified(&self.network, &request.url, false).await?;
            let mut client = reqwest::Client::builder()
                .no_proxy().redirect(reqwest::redirect::Policy::none()).timeout(TIMEOUT);
            if let Some(Host::Domain(host)) = url.host() {
                client = client.resolve_to_addrs(host, &addresses);
            }
            let method = reqwest::Method::from_bytes(request.method.as_bytes()).map_err(NetError::transport)?;
            if matches!(method, reqwest::Method::CONNECT | reqwest::Method::TRACE) {
                return Err(NetError::EndpointDenied);
            }
            let mut send = client.build().map_err(NetError::transport)?.request(method, url).body(body);
            for (name, value) in &request.headers {
                if ["host", "connection", "upgrade", "content-length", "transfer-encoding", "proxy-authorization"]
                    .iter().any(|header| name.eq_ignore_ascii_case(header))
                {
                    return Err(NetError::EndpointDenied);
                }
                send = send.header(name, value);
            }
            let response = send.send().await.map_err(NetError::transport)?;
            let status = response.status().as_u16();
            let headers = response.headers().iter()
                .map(|(name, value)| (name.to_string(), String::from_utf8_lossy(value.as_bytes()).into_owned()))
                .collect();
            let limit = if request.response_to_blob { 16 * 1024 * 1024 } else { INLINE_LIMIT };
            let body = futures_util::stream::try_unfold((response, limit, permit), |(mut response, left, permit)| async move {
                let Some(chunk) = response.chunk().await.map_err(NetError::transport)? else {
                    return Ok(None);
                };
                let left = left.checked_sub(chunk.len()).ok_or(NetError::SizeLimit)?;
                Ok(Some((chunk.to_vec(), (response, left, permit))))
            });
            Ok(NetHttpResponse { status, headers, body: Box::pin(body) })
        })
    }

    fn ws_open(&self, request: WsOpenRequest) -> BoxFuture<'_, Result<String, NetError>> {
        Box::pin(async move {
            let permit = self.ws_slots.clone().try_acquire_owned().map_err(|_| NetError::Busy)?;
            let (url, addresses) = self.connector.verified(&self.network, &request.url, true).await?;
            let channel = tokio::time::timeout(TIMEOUT, async {
                let tcp = TcpStream::connect(addresses.as_slice()).await.map_err(NetError::transport)?;
                let config = WebSocketConfig::default()
                    .max_message_size(Some(INLINE_LIMIT / 2)).max_frame_size(Some(INLINE_LIMIT / 2));
                let roots = rustls::RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
                let tls = rustls::ClientConfig::builder().with_root_certificates(roots).with_no_client_auth();
                let connector = tokio_tungstenite::Connector::Rustls(Arc::new(tls));
                tokio_tungstenite::client_async_tls_with_config(url.as_str(), tcp, Some(config), Some(connector))
                    .await.map(|(socket, _)| socket).map_err(NetError::transport)
            }).await.map_err(NetError::transport)??;
            let id = uuid::Uuid::new_v4().to_string();
            let event_id = id.clone();
            let events = self.events.clone();
            let (send, mut receive) = mpsc::channel(8);
            let mut sockets = self.sockets.lock().unwrap();
            sockets.0.retain(|_, send| !send.is_closed());
            sockets.0.insert(id.clone(), send);
            while sockets.1.try_join_next().is_some() {}
            sockets.1.spawn(async move {
                let _permit = permit;
                let (mut writer, mut reader) = channel.split();
                let write = async {
                    while let Some(message) = receive.recv().await {
                        let close = message.is_close();
                        tokio::time::timeout(TIMEOUT, writer.send(message)).await
                            .map_err(NetError::transport)?.map_err(NetError::transport)?;
                        if close {
                            break;
                        }
                    }
                    Ok::<_, NetError>(())
                };
                let read = async {
                    while let Some(message) = reader.next().await {
                        let event = match message.map_err(NetError::transport)? {
                            Message::Text(text) => json!({"event":"message","text":text.as_str()}),
                            Message::Binary(bytes) => json!({"event":"message","binary_base64":STANDARD.encode(bytes)}),
                            Message::Close(frame) => return Ok(frame),
                            _ => continue,
                        };
                        if events.send(ws_event(&event_id, event)).await.is_err() {
                            return Ok(None);
                        }
                    }
                    Ok(None)
                };
                let mut result = std::pin::pin!(read);
                let outcome = tokio::select! {
                    outcome = &mut result => outcome,
                    sent = write => match sent {
                        Ok(()) => tokio::time::timeout(TIMEOUT, result).await.unwrap_or(Ok(None)),
                        Err(error) => Err(error),
                    }
                };
                let event = match outcome {
                    Ok(Some(frame)) => json!({"event":"closed","code":u16::from(frame.code),"reason":frame.reason.as_str()}),
                    Ok(None) => json!({"event":"closed"}),
                    Err(error) => json!({"event":"error","reason":error.to_string()}),
                };
                let _ = events.send(ws_event(&event_id, event)).await;
            });
            Ok(id)
        })
    }

    fn ws_send(&self, id: &str, frame: WsFrame) -> Result<(), NetError> {
        let message = match frame {
            WsFrame::Text { text } => Message::Text(text.into()),
            WsFrame::Binary { binary_base64 } => Message::Binary(
                STANDARD.decode(binary_base64).map_err(NetError::transport)?.into()
            ),
        };
        self.send(id, message)
    }

    fn ws_close(&self, id: &str) -> Result<(), NetError> {
        self.send(id, Message::Close(None))
    }
}

impl BrokerSession {
    fn send(&self, id: &str, message: Message) -> Result<(), NetError> {
        if message.len() > INLINE_LIMIT / 2 {
            return Err(NetError::SizeLimit);
        }
        self.sockets.lock().unwrap().0.get(id).ok_or(NetError::EndpointDenied)?
            .try_send(message).map_err(NetError::transport)
    }
}

fn ws_event(id: &str, mut params: Value) -> RpcRequest {
    params["ws_id"] = json!(id);
    RpcRequest::notification("net.ws_event", params)
}
