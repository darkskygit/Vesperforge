//! Zero-dependency HTTP/1.1 client, chunked reader, WHATWG SSE parser, and macOS HTTPS delegate.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

const SSE_READ_TIMEOUT: Duration = Duration::from_secs(45);
const DEFAULT_HTTP_TIMEOUT: Duration = Duration::from_secs(30);
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_HEADER_COUNT: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    Http,
    Https,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedUrl {
    pub scheme: Scheme,
    pub host: String,
    pub port: u16,
    pub host_header: String,
    pub path_and_query: String,
}

impl ParsedUrl {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let (scheme, rest, default_port) = if let Some(rest) = raw.strip_prefix("http://") {
            (Scheme::Http, rest, 80u16)
        } else if let Some(rest) = raw.strip_prefix("https://") {
            (Scheme::Https, rest, 443u16)
        } else {
            return Err(format!("unsupported URL scheme: {raw}"));
        };
        let (authority, path_and_query) = match rest.find('/') {
            Some(idx) => (
                rest.get(..idx).unwrap_or(""),
                rest.get(idx..).unwrap_or("/").to_owned(),
            ),
            None => (rest, "/".to_owned()),
        };
        if authority.is_empty() {
            return Err(format!("URL is missing host: {raw}"));
        }
        let (host, port, explicit_port) = if let Some(after) = authority.strip_prefix('[') {
            let Some(end) = after.find(']') else {
                return Err(format!("unclosed IPv6 host in URL: {raw}"));
            };
            let host = after.get(..end).unwrap_or("").to_owned();
            let tail = after.get(end + 1..).unwrap_or("");
            if tail.is_empty() {
                (host, default_port, false)
            } else if let Some(port_str) = tail.strip_prefix(':') {
                let port: u16 = port_str
                    .parse()
                    .map_err(|_| format!("invalid port in URL: {raw}"))?;
                (host, port, true)
            } else {
                return Err(format!("invalid authority in URL: {raw}"));
            }
        } else if let Some((h, port_str)) = authority.rsplit_once(':') {
            let port: u16 = port_str
                .parse()
                .map_err(|_| format!("invalid port in URL: {raw}"))?;
            (h.to_owned(), port, true)
        } else {
            (authority.to_owned(), default_port, false)
        };
        if host.is_empty() {
            return Err(format!("URL is missing host: {raw}"));
        }
        let host_header = if host.contains(':') {
            if explicit_port && port != default_port {
                format!("[{host}]:{port}")
            } else {
                format!("[{host}]")
            }
        } else if explicit_port && port != default_port {
            format!("{host}:{port}")
        } else {
            host.clone()
        };
        Ok(Self {
            scheme,
            host,
            port,
            host_header,
            path_and_query,
        })
    }
}

#[derive(Clone, Debug)]
pub struct HttpRequest {
    pub method: String,
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Option<Vec<u8>>,
    pub timeout: Option<Duration>,
    pub max_bytes: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn ok(&self) -> bool {
        (200..300).contains(&self.status)
    }

    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        header_value(&self.headers, name)
    }
}

#[cfg(target_os = "macos")]
struct SendObjTask(objc2::rc::Retained<objc2::runtime::AnyObject>);

#[cfg(target_os = "macos")]
unsafe impl Send for SendObjTask {}

/// Thread-safe cancellation handle supporting instant socket shutdown, NSURLSession task cancel,
/// and zero-sleep condvar backoff waits.
#[derive(Clone, Default)]
pub struct CancelHandle {
    inner: Arc<CancelState>,
}

#[derive(Default)]
struct CancelState {
    cancelled: Mutex<bool>,
    cv: Condvar,
    stream: Mutex<Option<TcpStream>>,
    #[cfg(target_os = "macos")]
    ns_task: Mutex<Option<SendObjTask>>,
}

impl CancelHandle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_cancelled(&self) -> bool {
        self.inner.cancelled.lock().map_or(true, |g| *g)
    }

    /// Waits up to `dur` for cancellation. Returns `true` if cancelled before the deadline.
    pub fn wait_cancel_timeout(&self, dur: Duration) -> bool {
        let Ok(guard) = self.inner.cancelled.lock() else {
            return true;
        };
        if *guard {
            return true;
        }
        let Ok((after, _)) = self
            .inner
            .cv
            .wait_timeout_while(guard, dur, |cancelled| !*cancelled)
        else {
            return true;
        };
        *after
    }

    pub fn cancel(&self) {
        if let Ok(mut guard) = self.inner.cancelled.lock() {
            *guard = true;
            self.inner.cv.notify_all();
        }
        if let Ok(mut guard) = self.inner.stream.lock()
            && let Some(stream) = guard.take()
        {
            let _ = stream.shutdown(Shutdown::Both);
        }
        #[cfg(target_os = "macos")]
        if let Ok(mut guard) = self.inner.ns_task.lock()
            && let Some(task) = guard.take()
        {
            unsafe {
                let _: () = objc2::msg_send![&*task.0, cancel];
            }
        }
    }

    fn bind_stream(&self, stream: &TcpStream) -> bool {
        if self.is_cancelled() {
            let _ = stream.shutdown(Shutdown::Both);
            return false;
        }
        if let Ok(cloned) = stream.try_clone()
            && let Ok(mut guard) = self.inner.stream.lock()
        {
            *guard = Some(cloned);
        }
        if self.is_cancelled() {
            self.cancel();
            return false;
        }
        true
    }

    fn clear_stream(&self) {
        if let Ok(mut guard) = self.inner.stream.lock() {
            *guard = None;
        }
    }

    #[cfg(target_os = "macos")]
    fn bind_ns_task(&self, task: objc2::rc::Retained<objc2::runtime::AnyObject>) -> bool {
        if self.is_cancelled() {
            unsafe {
                let _: () = objc2::msg_send![&*task, cancel];
            }
            return false;
        }
        if let Ok(mut guard) = self.inner.ns_task.lock() {
            *guard = Some(SendObjTask(task));
        }
        if self.is_cancelled() {
            self.cancel();
            return false;
        }
        true
    }

    #[cfg(target_os = "macos")]
    fn clear_ns_task(&self) {
        if let Ok(mut guard) = self.inner.ns_task.lock() {
            *guard = None;
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SseStreamExit {
    Cancelled,
    Ended { received_activity: bool },
    HttpError { status: u16, body: String },
}

/// Incremental WHATWG Server-Sent Events line parser.
#[derive(Clone, Debug)]
pub struct SseParser {
    line: String,
    pending_cr: bool,
    data: Vec<String>,
    event_type: String,
    pending_id: String,
    committed_id: String,
    received_activity: bool,
}

impl SseParser {
    pub fn new(initial_id: String) -> Self {
        Self {
            line: String::new(),
            pending_cr: false,
            data: Vec::new(),
            event_type: String::new(),
            pending_id: initial_id.clone(),
            committed_id: initial_id,
            received_activity: false,
        }
    }

    pub fn cursor(&self) -> &str {
        &self.committed_id
    }

    pub fn received_activity(&self) -> bool {
        self.received_activity
    }

    pub fn feed(
        &mut self,
        chunk: &str,
        on_activity: &mut dyn FnMut(),
        on_event: &mut dyn FnMut(&str, &str),
    ) {
        let mut start = 0usize;
        for (idx, ch) in chunk.char_indices() {
            if self.pending_cr {
                self.pending_cr = false;
                if ch == '\n' {
                    start = idx + 1;
                    continue;
                }
            }
            if ch != '\r' && ch != '\n' {
                continue;
            }
            if let Some(part) = chunk.get(start..idx) {
                self.line.push_str(part);
            }
            start = idx + ch.len_utf8();
            self.pending_cr = ch == '\r';
            let field_line = std::mem::take(&mut self.line);
            self.process_line(&field_line, on_activity, on_event);
        }
        if let Some(tail) = chunk.get(start..) {
            self.line.push_str(tail);
        }
        if self.line.starts_with(": ") && !self.received_activity {
            self.received_activity = true;
            on_activity();
        }
    }

    pub fn finish(&mut self, on_activity: &mut dyn FnMut(), on_event: &mut dyn FnMut(&str, &str)) {
        if !self.line.is_empty() {
            let field_line = std::mem::take(&mut self.line);
            self.process_line(&field_line, on_activity, on_event);
        }
    }

    fn process_line(
        &mut self,
        field_line: &str,
        on_activity: &mut dyn FnMut(),
        on_event: &mut dyn FnMut(&str, &str),
    ) {
        if field_line.is_empty() {
            self.committed_id = self.pending_id.clone();
            if !self.data.is_empty() {
                if !self.received_activity {
                    self.received_activity = true;
                    on_activity();
                }
                let payload = self.data.join("\n");
                let ev_type = std::mem::take(&mut self.event_type);
                self.data.clear();
                let kind = if ev_type.is_empty() {
                    "message"
                } else {
                    &ev_type
                };
                on_event(kind, &payload);
            } else {
                self.event_type.clear();
            }
            return;
        }
        if field_line.starts_with(':') {
            if !self.received_activity {
                self.received_activity = true;
                on_activity();
            }
            return;
        }
        let (field, raw_value) = match field_line.find(':') {
            Some(pos) => (
                field_line.get(..pos).unwrap_or(""),
                field_line.get(pos + 1..).unwrap_or(""),
            ),
            None => (field_line, ""),
        };
        let value = raw_value.strip_prefix(' ').unwrap_or(raw_value);
        match field {
            "data" => self.data.push(value.to_owned()),
            "event" => self.event_type = value.to_owned(),
            "id" if !value.contains('\0') => self.pending_id = value.to_owned(),
            _ => {}
        }
    }
}

/// Streaming HTTP/1.1 `Transfer-Encoding: chunked` decoder implementing `Read`.
pub struct ChunkedReader<R> {
    inner: R,
    remaining: usize,
    need_crlf: bool,
    done: bool,
}

impl<R: BufRead> ChunkedReader<R> {
    pub fn new(inner: R) -> Self {
        Self {
            inner,
            remaining: 0,
            need_crlf: false,
            done: false,
        }
    }

    fn read_next_chunk_header(&mut self) -> io::Result<bool> {
        if self.need_crlf {
            let mut crlf = [0u8; 2];
            self.inner.read_exact(&mut crlf)?;
            self.need_crlf = false;
        }
        loop {
            let mut size_line = String::new();
            let n = self.inner.read_line(&mut size_line)?;
            if n == 0 {
                self.done = true;
                return Ok(false);
            }
            let size_hex = size_line
                .trim_end_matches(['\r', '\n'])
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            if size_hex.is_empty() {
                continue;
            }
            let size = usize::from_str_radix(size_hex, 16)
                .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
            if size == 0 {
                loop {
                    let mut trailer = String::new();
                    if self.inner.read_line(&mut trailer)? == 0 {
                        break;
                    }
                    if trailer.trim_end_matches(['\r', '\n']).is_empty() {
                        break;
                    }
                }
                self.done = true;
                return Ok(false);
            }
            self.remaining = size;
            self.need_crlf = true;
            return Ok(true);
        }
    }
}

impl<R: BufRead> Read for ChunkedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.done || buf.is_empty() {
            return Ok(0);
        }
        if self.remaining == 0 && !self.read_next_chunk_header()? {
            return Ok(0);
        }
        let want = self.remaining.min(buf.len());
        let Some(slice) = buf.get_mut(..want) else {
            return Ok(0);
        };
        let n = self.inner.read(slice)?;
        if n == 0 {
            self.done = true;
            return Ok(0);
        }
        self.remaining = self.remaining.saturating_sub(n);
        Ok(n)
    }
}

/// Executes one HTTP/1.1 request over plain TCP or native macOS `NSURLSession` for HTTPS.
pub fn http_request(req: &HttpRequest) -> Result<HttpResponse, String> {
    let parsed = ParsedUrl::parse(&req.url)?;
    match parsed.scheme {
        Scheme::Http => http_request_plain(&parsed, req, None),
        Scheme::Https => https_request_native(req),
    }
}

/// Executes one HTTP/1.1 request while reporting upload progress in steps of at least 2 percent.
pub fn http_request_with_progress(
    req: &HttpRequest,
    on_progress: &mut dyn FnMut(u8),
) -> Result<HttpResponse, String> {
    let parsed = ParsedUrl::parse(&req.url)?;
    match parsed.scheme {
        Scheme::Http => http_request_plain(&parsed, req, Some(on_progress)),
        Scheme::Https => https_request_native(req),
    }
}

fn connect_tcp(parsed: &ParsedUrl, timeout: Duration) -> Result<TcpStream, String> {
    let addr = (parsed.host.as_str(), parsed.port)
        .to_socket_addrs()
        .map_err(|err| format!("resolve {}:{}: {err}", parsed.host, parsed.port))?
        .next()
        .ok_or_else(|| format!("no address resolved for {}:{}", parsed.host, parsed.port))?;
    let stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|err| format!("connect {addr}: {err}"))?;
    let _ = stream.set_nodelay(true);
    Ok(stream)
}

fn write_http_request(
    stream: &mut TcpStream,
    parsed: &ParsedUrl,
    method: &str,
    headers: &[(String, String)],
    body: Option<&[u8]>,
    mut on_progress: Option<&mut dyn FnMut(u8)>,
) -> io::Result<()> {
    let mut head = format!(
        "{method} {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n",
        parsed.path_and_query, parsed.host_header
    );
    let mut has_content_length = false;
    for (name, value) in headers {
        if name.eq_ignore_ascii_case("origin") || name.eq_ignore_ascii_case("sec-fetch-site") {
            continue;
        }
        if name.eq_ignore_ascii_case("content-length") {
            has_content_length = true;
        }
        head.push_str(name);
        head.push_str(": ");
        head.push_str(value);
        head.push_str("\r\n");
    }
    if let Some(payload) = body
        && !has_content_length
    {
        head.push_str(&format!("Content-Length: {}\r\n", payload.len()));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes())?;
    if let Some(payload) = body {
        if let Some(cb) = on_progress.as_deref_mut()
            && !payload.is_empty()
        {
            let total = payload.len();
            let mut sent = 0usize;
            let mut shown = 0u8;
            for chunk in payload.chunks(16 * 1024) {
                stream.write_all(chunk)?;
                sent = sent.saturating_add(chunk.len());
                let pct = ((sent as u128 * 100) / (total as u128)).min(99) as u8;
                if pct >= shown.saturating_add(2) {
                    shown = pct;
                    cb(pct);
                }
            }
        } else {
            stream.write_all(payload)?;
        }
    }
    stream.flush()
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    total_bytes: &mut usize,
    max_bytes: usize,
) -> Result<Option<String>, String> {
    let remaining = max_bytes.saturating_sub(*total_bytes);
    let mut line = String::new();
    let n = reader
        .take((remaining as u64).saturating_add(1))
        .read_line(&mut line)
        .map_err(|err| format!("read header line: {err}"))?;
    if n == 0 {
        return Ok(None);
    }
    *total_bytes = total_bytes.saturating_add(n);
    if *total_bytes > max_bytes {
        return Err(format!("response headers exceeded {max_bytes} byte limit"));
    }
    Ok(Some(line))
}

fn read_response_head<R: BufRead>(reader: &mut R) -> Result<(u16, Vec<(String, String)>), String> {
    let mut total_bytes = 0usize;
    let Some(status_line) = read_bounded_line(reader, &mut total_bytes, MAX_HEADER_BYTES)? else {
        return Err("connection closed before HTTP status line".to_owned());
    };
    let mut parts = status_line
        .trim_end_matches(['\r', '\n'])
        .split_whitespace();
    let _version = parts
        .next()
        .ok_or_else(|| format!("malformed HTTP status line: {status_line}"))?;
    let status: u16 = parts
        .next()
        .ok_or_else(|| format!("missing HTTP status code: {status_line}"))?
        .parse()
        .map_err(|_| format!("invalid HTTP status code: {status_line}"))?;

    let mut headers = Vec::new();
    while let Some(line) = read_bounded_line(reader, &mut total_bytes, MAX_HEADER_BYTES)? {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, value)) = trimmed.split_once(':') {
            if headers.len() >= MAX_HEADER_COUNT {
                return Err(format!(
                    "response headers exceeded {MAX_HEADER_COUNT} header limit"
                ));
            }
            headers.push((name.trim().to_owned(), value.trim().to_owned()));
        }
    }
    Ok((status, headers))
}

fn parse_content_length(headers: &[(String, String)]) -> Result<Option<usize>, String> {
    let mut parsed: Option<usize> = None;
    for (name, raw) in headers {
        if !name.eq_ignore_ascii_case("content-length") {
            continue;
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("invalid Content-Length: {raw}"));
        }
        let len: usize = trimmed
            .parse()
            .map_err(|_| format!("invalid Content-Length: {raw}"))?;
        if let Some(prev) = parsed
            && prev != len
        {
            return Err("conflicting Content-Length headers".to_owned());
        }
        parsed = Some(len);
    }
    Ok(parsed)
}

fn header_value<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

fn is_chunked(headers: &[(String, String)]) -> bool {
    header_value(headers, "transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
}

fn read_bounded<R: Read>(reader: &mut R, limit: Option<usize>) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    match limit {
        Some(max) => {
            let cap = (max as u64).saturating_add(1);
            reader.take(cap).read_to_end(&mut out)?;
            if out.len() > max {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("response body exceeded {max} byte limit"),
                ));
            }
        }
        None => {
            reader.read_to_end(&mut out)?;
        }
    }
    Ok(out)
}

#[cfg(any(target_os = "macos", test))]
fn append_bounded_chunk(
    body: &mut Vec<u8>,
    chunk: &[u8],
    max_bytes: Option<usize>,
) -> Result<(), String> {
    if let Some(max) = max_bytes
        && body.len().saturating_add(chunk.len()) > max
    {
        return Err(format!("response body exceeded {max} byte limit"));
    }
    body.extend_from_slice(chunk);
    Ok(())
}

fn http_request_plain(
    parsed: &ParsedUrl,
    req: &HttpRequest,
    on_progress: Option<&mut dyn FnMut(u8)>,
) -> Result<HttpResponse, String> {
    let timeout = req.timeout.unwrap_or(DEFAULT_HTTP_TIMEOUT);
    let mut stream = connect_tcp(parsed, timeout)?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    write_http_request(
        &mut stream,
        parsed,
        &req.method,
        &req.headers,
        req.body.as_deref(),
        on_progress,
    )
    .map_err(|err| format!("write HTTP request: {err}"))?;

    let mut reader = BufReader::new(stream);
    let (status, headers) = read_response_head(&mut reader)?;
    let limit = req.max_bytes.unwrap_or(DEFAULT_MAX_RESPONSE_BYTES);
    let body = if req.method.eq_ignore_ascii_case("HEAD") || status == 204 || status == 304 {
        Vec::new()
    } else if is_chunked(&headers) {
        let mut chunked = ChunkedReader::new(&mut reader);
        read_bounded(&mut chunked, Some(limit))
            .map_err(|err| format!("read chunked body: {err}"))?
    } else if let Some(len) = parse_content_length(&headers)? {
        if len > limit {
            return Err(format!("response body exceeded {limit} byte limit"));
        }
        let mut buf = Vec::with_capacity(len.min(64 * 1024));
        (&mut reader)
            .take(len as u64)
            .read_to_end(&mut buf)
            .map_err(|err| format!("read response body: {err}"))?;
        if buf.len() != len {
            return Err(format!(
                "unexpected EOF reading response body: got {} of {len} bytes",
                buf.len()
            ));
        }
        buf
    } else {
        read_bounded(&mut reader, Some(limit))
            .map_err(|err| format!("read response body: {err}"))?
    };
    Ok(HttpResponse {
        status,
        headers,
        body,
    })
}

/// Opens a streaming HTTP/1.1 or macOS HTTPS SSE connection and dispatches events until EOF or cancel.
#[allow(clippy::too_many_arguments)]
pub fn stream_sse(
    url: &str,
    method: &str,
    headers: &[(String, String)],
    body: Option<&[u8]>,
    last_event_id: &mut String,
    cancel: &CancelHandle,
    on_open: &mut dyn FnMut(),
    on_activity: &mut dyn FnMut(),
    on_event: &mut dyn FnMut(&str, &str),
) -> Result<SseStreamExit, String> {
    if cancel.is_cancelled() {
        return Ok(SseStreamExit::Cancelled);
    }
    let parsed = ParsedUrl::parse(url)?;
    let mut req_headers = headers.to_vec();
    if !req_headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("accept"))
    {
        req_headers.push(("Accept".to_owned(), "text/event-stream".to_owned()));
    }
    if !last_event_id.is_empty()
        && last_event_id.bytes().all(|b| b.is_ascii_digit())
        && last_event_id != "0"
    {
        req_headers.push(("Last-Event-ID".to_owned(), last_event_id.clone()));
    }
    if parsed.scheme == Scheme::Https {
        return stream_sse_https(
            url,
            method,
            &req_headers,
            body,
            last_event_id,
            cancel,
            on_open,
            on_activity,
            on_event,
        );
    }

    let mut stream = connect_tcp(&parsed, DEFAULT_HTTP_TIMEOUT)?;
    if !cancel.bind_stream(&stream) {
        return Ok(SseStreamExit::Cancelled);
    }
    let _ = stream.set_read_timeout(Some(SSE_READ_TIMEOUT));
    let _ = stream.set_write_timeout(Some(DEFAULT_HTTP_TIMEOUT));

    if let Err(err) = write_http_request(&mut stream, &parsed, method, &req_headers, body, None) {
        cancel.clear_stream();
        return if cancel.is_cancelled() {
            Ok(SseStreamExit::Cancelled)
        } else {
            Err(format!("write SSE request: {err}"))
        };
    }

    let mut reader = BufReader::new(stream);
    let (status, resp_headers) = match read_response_head(&mut reader) {
        Ok(pair) => pair,
        Err(err) => {
            cancel.clear_stream();
            return if cancel.is_cancelled() {
                Ok(SseStreamExit::Cancelled)
            } else {
                Err(err)
            };
        }
    };
    if !(200..300).contains(&status) {
        let err_body = if is_chunked(&resp_headers) {
            let mut chunked = ChunkedReader::new(&mut reader);
            read_bounded(&mut chunked, Some(64 * 1024)).unwrap_or_default()
        } else {
            read_bounded(&mut reader, Some(64 * 1024)).unwrap_or_default()
        };
        cancel.clear_stream();
        return Ok(SseStreamExit::HttpError {
            status,
            body: String::from_utf8_lossy(&err_body).into_owned(),
        });
    }
    let content_type = header_value(&resp_headers, "content-type").unwrap_or("");
    if !content_type
        .to_ascii_lowercase()
        .starts_with("text/event-stream")
    {
        cancel.clear_stream();
        return Err(format!("expected text/event-stream, got {content_type}"));
    }

    on_open();
    let mut parser = SseParser::new(last_event_id.clone());
    let mut utf8_carry = Vec::<u8>::new();
    let stream_res = if is_chunked(&resp_headers) {
        let mut chunked = ChunkedReader::new(&mut reader);
        read_sse_loop(
            &mut chunked,
            cancel,
            &mut parser,
            &mut utf8_carry,
            on_activity,
            on_event,
        )
    } else {
        read_sse_loop(
            &mut reader,
            cancel,
            &mut parser,
            &mut utf8_carry,
            on_activity,
            on_event,
        )
    };
    cancel.clear_stream();
    *last_event_id = parser.cursor().to_owned();
    if cancel.is_cancelled() {
        return Ok(SseStreamExit::Cancelled);
    }
    stream_res?;
    if !utf8_carry.is_empty() {
        let tail = String::from_utf8_lossy(&utf8_carry).into_owned();
        parser.feed(&tail, on_activity, on_event);
    }
    parser.finish(on_activity, on_event);
    *last_event_id = parser.cursor().to_owned();
    Ok(SseStreamExit::Ended {
        received_activity: parser.received_activity(),
    })
}

fn feed_utf8_bytes(
    bytes: &[u8],
    carry: &mut Vec<u8>,
    parser: &mut SseParser,
    on_activity: &mut dyn FnMut(),
    on_event: &mut dyn FnMut(&str, &str),
) {
    carry.extend_from_slice(bytes);
    loop {
        match std::str::from_utf8(carry) {
            Ok(valid) => {
                parser.feed(valid, on_activity, on_event);
                carry.clear();
                break;
            }
            Err(err) => {
                let valid_up_to = err.valid_up_to();
                if valid_up_to > 0
                    && let Some(valid_bytes) = carry.get(..valid_up_to)
                    && let Ok(valid) = std::str::from_utf8(valid_bytes)
                {
                    parser.feed(valid, on_activity, on_event);
                }
                if let Some(error_len) = err.error_len() {
                    parser.feed("\u{FFFD}", on_activity, on_event);
                    carry.drain(..valid_up_to + error_len);
                } else {
                    carry.drain(..valid_up_to);
                    break;
                }
            }
        }
    }
}

fn read_sse_loop<R: Read>(
    reader: &mut R,
    cancel: &CancelHandle,
    parser: &mut SseParser,
    carry: &mut Vec<u8>,
    on_activity: &mut dyn FnMut(),
    on_event: &mut dyn FnMut(&str, &str),
) -> Result<(), String> {
    let mut buf = [0u8; 4096];
    loop {
        if cancel.is_cancelled() {
            return Ok(());
        }
        match reader.read(&mut buf) {
            Ok(0) => return Ok(()),
            Ok(n) => {
                if let Some(slice) = buf.get(..n) {
                    feed_utf8_bytes(slice, carry, parser, on_activity, on_event);
                }
            }
            Err(err) => {
                if cancel.is_cancelled() {
                    return Ok(());
                }
                return Err(format!("read SSE stream: {err}"));
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod macos_https {
    use std::ffi::{c_int, c_void};
    use std::sync::{Mutex, mpsc};
    use std::time::Duration;

    use objc2::rc::Retained;
    use objc2::runtime::{AnyClass, AnyObject, NSObject, ProtocolObject};
    use objc2::{AnyThread, DeclaredClass, define_class, msg_send};
    use objc2_foundation::{
        NSData, NSError, NSHTTPURLResponse, NSMutableURLRequest, NSObjectProtocol,
        NSOperationQueue, NSString, NSURL, NSURLResponse, NSURLSession, NSURLSessionConfiguration,
        NSURLSessionDataDelegate, NSURLSessionDataTask, NSURLSessionDelegate, NSURLSessionTask,
        NSURLSessionTaskDelegate,
    };

    use super::{
        CancelHandle, DEFAULT_MAX_RESPONSE_BYTES, HttpRequest, HttpResponse, SSE_READ_TIMEOUT,
        SseParser, SseStreamExit, append_bounded_chunk, feed_utf8_bytes, header_value,
        parse_content_length,
    };

    #[repr(C)]
    struct ObjCBlockLiteral {
        isa: *const c_void,
        flags: c_int,
        reserved: c_int,
        invoke: unsafe extern "C" fn(*const c_void, isize),
    }

    pub enum NativeChunk {
        Head {
            status: u16,
            headers: Vec<(String, String)>,
        },
        Data(Vec<u8>),
        Done(Option<String>),
    }

    struct DelegateIvars {
        tx: Mutex<Option<mpsc::Sender<NativeChunk>>>,
    }

    define_class!(
        #[unsafe(super(NSObject))]
        #[name = "VfUrlSessionDelegate"]
        #[ivars = DelegateIvars]
        struct VfUrlSessionDelegate;

        unsafe impl NSObjectProtocol for VfUrlSessionDelegate {}

        unsafe impl NSURLSessionDelegate for VfUrlSessionDelegate {}

        unsafe impl NSURLSessionTaskDelegate for VfUrlSessionDelegate {
            #[unsafe(method(URLSession:task:didCompleteWithError:))]
            fn task_did_complete(
                &self,
                _session: &NSURLSession,
                _task: &NSURLSessionTask,
                error: Option<&NSError>,
            ) {
                let err_msg = error.map(|e| e.localizedDescription().to_string());
                if let Ok(mut guard) = self.ivars().tx.lock()
                    && let Some(tx) = guard.take()
                {
                    let _ = tx.send(NativeChunk::Done(err_msg));
                }
            }
        }

        unsafe impl NSURLSessionDataDelegate for VfUrlSessionDelegate {
            #[unsafe(method(URLSession:dataTask:didReceiveResponse:completionHandler:))]
            fn data_task_did_receive_response(
                &self,
                _session: &NSURLSession,
                _task: &NSURLSessionDataTask,
                response: &NSURLResponse,
                completion_handler: *const c_void,
            ) {
                let (status, headers) = extract_http_response(response);
                if let Ok(guard) = self.ivars().tx.lock()
                    && let Some(tx) = guard.as_ref()
                {
                    let _ = tx.send(NativeChunk::Head { status, headers });
                }
                if !completion_handler.is_null() {
                    // NSURLSessionResponseAllow = 1
                    unsafe {
                        let block = &*(completion_handler.cast::<ObjCBlockLiteral>());
                        (block.invoke)(completion_handler, 1);
                    }
                }
            }

            #[unsafe(method(URLSession:dataTask:didReceiveData:))]
            fn data_task_did_receive_data(
                &self,
                _session: &NSURLSession,
                _task: &NSURLSessionDataTask,
                data: &NSData,
            ) {
                let bytes = data.to_vec();
                if !bytes.is_empty()
                    && let Ok(guard) = self.ivars().tx.lock()
                    && let Some(tx) = guard.as_ref()
                {
                    let _ = tx.send(NativeChunk::Data(bytes));
                }
            }
        }
    );

    impl VfUrlSessionDelegate {
        fn new(tx: mpsc::Sender<NativeChunk>) -> Retained<Self> {
            let this = Self::alloc().set_ivars(DelegateIvars {
                tx: Mutex::new(Some(tx)),
            });
            unsafe { msg_send![super(this), init] }
        }
    }

    fn extract_http_response(response: &NSURLResponse) -> (u16, Vec<(String, String)>) {
        let resp_ptr: *const NSURLResponse = response;
        let obj_ptr: *const AnyObject = resp_ptr.cast();
        let Some(http_cls) = AnyClass::get(c"NSHTTPURLResponse") else {
            return (200, Vec::new());
        };
        let is_http: bool = unsafe { msg_send![obj_ptr, isKindOfClass: http_cls] };
        if !is_http {
            return (200, Vec::new());
        }
        let http_resp = unsafe { &*(resp_ptr.cast::<NSHTTPURLResponse>()) };
        let status = http_resp.statusCode().clamp(0, u16::MAX as isize) as u16;
        let mut headers = Vec::new();
        let fields = http_resp.allHeaderFields();
        let keys: Retained<AnyObject> = unsafe { msg_send![&*fields, allKeys] };
        let count: usize = unsafe { msg_send![&*keys, count] };
        for idx in 0..count {
            let key: Retained<AnyObject> = unsafe { msg_send![&*keys, objectAtIndex: idx] };
            let val: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*fields, objectForKey: &*key] };
            if let Some(val) = val {
                let k_str: Retained<NSString> = unsafe { msg_send![&*key, description] };
                let v_str: Retained<NSString> = unsafe { msg_send![&*val, description] };
                headers.push((k_str.to_string(), v_str.to_string()));
            }
        }
        (status, headers)
    }

    fn start_task(
        url: &str,
        method: &str,
        headers: &[(String, String)],
        body: Option<&[u8]>,
        timeout: Duration,
        cancel: Option<&CancelHandle>,
    ) -> Result<
        (
            Retained<NSURLSession>,
            Retained<NSURLSessionDataTask>,
            mpsc::Receiver<NativeChunk>,
        ),
        String,
    > {
        let url_str = NSString::from_str(url);
        let ns_url =
            NSURL::URLWithString(&url_str).ok_or_else(|| format!("invalid HTTPS URL: {url}"))?;
        let mutable = NSMutableURLRequest::requestWithURL(&ns_url);
        let method_ns = NSString::from_str(method);
        mutable.setHTTPMethod(&method_ns);
        let secs = timeout.as_secs_f64();
        unsafe {
            let _: () = msg_send![&*mutable, setTimeoutInterval: secs];
        }
        for (name, value) in headers {
            if name.eq_ignore_ascii_case("origin") || name.eq_ignore_ascii_case("sec-fetch-site") {
                continue;
            }
            let k = NSString::from_str(name);
            let v = NSString::from_str(value);
            mutable.setValue_forHTTPHeaderField(Some(&v), &k);
        }
        if let Some(payload) = body {
            let data = NSData::with_bytes(payload);
            mutable.setHTTPBody(Some(&data));
        }

        let (tx, rx) = mpsc::channel();
        let delegate = VfUrlSessionDelegate::new(tx);
        let config = NSURLSessionConfiguration::ephemeralSessionConfiguration();
        let queue = NSOperationQueue::new();
        let proto_delegate = ProtocolObject::from_ref(&*delegate);
        let session = unsafe {
            NSURLSession::sessionWithConfiguration_delegate_delegateQueue(
                &config,
                Some(proto_delegate),
                Some(&queue),
            )
        };
        let task = session.dataTaskWithRequest(&mutable);
        if let Some(handle) = cancel {
            let obj: Retained<AnyObject> =
                Retained::into_super(Retained::into_super(task.clone())).into();
            if !handle.bind_ns_task(obj) {
                session.invalidateAndCancel();
                return Err("cancelled".to_owned());
            }
        }
        task.resume();
        Ok((session, task, rx))
    }

    pub fn https_request_native(req: &HttpRequest) -> Result<HttpResponse, String> {
        let timeout = req.timeout.unwrap_or(super::DEFAULT_HTTP_TIMEOUT);
        let (session, data_task, rx) = start_task(
            &req.url,
            &req.method,
            &req.headers,
            req.body.as_deref(),
            timeout,
            None,
        )?;
        let mut status = 0u16;
        let mut headers = Vec::new();
        let mut body = Vec::new();
        let mut overflowed = false;
        let limit = req.max_bytes.unwrap_or(DEFAULT_MAX_RESPONSE_BYTES);
        let res = loop {
            match rx.recv_timeout(timeout) {
                Ok(NativeChunk::Head {
                    status: s,
                    headers: h,
                }) => {
                    status = s;
                    headers = h;
                    match parse_content_length(&headers) {
                        Ok(Some(len)) if len > limit => {
                            overflowed = true;
                            unsafe {
                                let _: () = msg_send![&*data_task, cancel];
                            }
                            break Err(format!("response body exceeded {limit} byte limit"));
                        }
                        Ok(_) => {}
                        Err(err) => {
                            overflowed = true;
                            unsafe {
                                let _: () = msg_send![&*data_task, cancel];
                            }
                            break Err(err);
                        }
                    }
                }
                Ok(NativeChunk::Data(chunk)) => {
                    if let Err(err) = append_bounded_chunk(&mut body, &chunk, Some(limit)) {
                        overflowed = true;
                        unsafe {
                            let _: () = msg_send![&*data_task, cancel];
                        }
                        break Err(err);
                    }
                }
                Ok(NativeChunk::Done(None)) => break Ok(()),
                Ok(NativeChunk::Done(Some(err))) => break Err(err),
                Err(_) => break Err("HTTPS request timed out".to_owned()),
            }
        };
        if overflowed {
            unsafe {
                let _: () = msg_send![&*data_task, cancel];
            }
        }
        session.invalidateAndCancel();
        res?;
        Ok(HttpResponse {
            status,
            headers,
            body,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stream_sse_https(
        url: &str,
        method: &str,
        headers: &[(String, String)],
        body: Option<&[u8]>,
        last_event_id: &mut String,
        cancel: &CancelHandle,
        on_open: &mut dyn FnMut(),
        on_activity: &mut dyn FnMut(),
        on_event: &mut dyn FnMut(&str, &str),
    ) -> Result<SseStreamExit, String> {
        let (session, _task, rx) =
            match start_task(url, method, headers, body, SSE_READ_TIMEOUT, Some(cancel)) {
                Ok(triple) => triple,
                Err(_) if cancel.is_cancelled() => return Ok(SseStreamExit::Cancelled),
                Err(err) => return Err(err),
            };
        let mut parser = SseParser::new(last_event_id.clone());
        let mut carry = Vec::<u8>::new();
        let mut opened = false;
        let mut http_err_status: Option<u16> = None;
        let mut http_err_body = Vec::<u8>::new();

        let exit = loop {
            if cancel.is_cancelled() {
                break Ok(SseStreamExit::Cancelled);
            }
            match rx.recv_timeout(SSE_READ_TIMEOUT) {
                Ok(NativeChunk::Head { status, headers }) => {
                    if !(200..300).contains(&status) {
                        http_err_status = Some(status);
                        continue;
                    }
                    let ct = header_value(&headers, "content-type").unwrap_or("");
                    if !ct.to_ascii_lowercase().starts_with("text/event-stream") {
                        break Err(format!("expected text/event-stream, got {ct}"));
                    }
                    opened = true;
                    on_open();
                }
                Ok(NativeChunk::Data(chunk)) => {
                    if http_err_status.is_some() {
                        if http_err_body.len() < 64 * 1024 {
                            http_err_body.extend_from_slice(&chunk);
                        }
                    } else if opened {
                        feed_utf8_bytes(&chunk, &mut carry, &mut parser, on_activity, on_event);
                    }
                }
                Ok(NativeChunk::Done(err)) => {
                    if let Some(status) = http_err_status {
                        break Ok(SseStreamExit::HttpError {
                            status,
                            body: String::from_utf8_lossy(&http_err_body).into_owned(),
                        });
                    }
                    if cancel.is_cancelled() {
                        break Ok(SseStreamExit::Cancelled);
                    }
                    if let Some(msg) = err {
                        break Err(msg);
                    }
                    if !carry.is_empty() {
                        let tail = String::from_utf8_lossy(&carry).into_owned();
                        parser.feed(&tail, on_activity, on_event);
                    }
                    parser.finish(on_activity, on_event);
                    break Ok(SseStreamExit::Ended {
                        received_activity: parser.received_activity(),
                    });
                }
                Err(_) => {
                    if cancel.is_cancelled() {
                        break Ok(SseStreamExit::Cancelled);
                    }
                    break Err("HTTPS SSE stream timed out".to_owned());
                }
            }
        };
        cancel.clear_ns_task();
        session.invalidateAndCancel();
        *last_event_id = parser.cursor().to_owned();
        exit
    }
}

#[cfg(target_os = "macos")]
use macos_https::{https_request_native, stream_sse_https};

#[cfg(not(target_os = "macos"))]
fn https_request_native(_req: &HttpRequest) -> Result<HttpResponse, String> {
    Err("HTTPS transport is only available on macOS".to_owned())
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
fn stream_sse_https(
    _url: &str,
    _method: &str,
    _headers: &[(String, String)],
    _body: Option<&[u8]>,
    _last_event_id: &mut String,
    _cancel: &CancelHandle,
    _on_open: &mut dyn FnMut(),
    _on_activity: &mut dyn FnMut(),
    _on_event: &mut dyn FnMut(&str, &str),
) -> Result<SseStreamExit, String> {
    Err("HTTPS streaming is only available on macOS".to_owned())
}

#[cfg(test)]
mod tests {
    use std::io::{BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    use super::{
        CancelHandle, ChunkedReader, HttpRequest, ParsedUrl, Scheme, SseParser, SseStreamExit,
        append_bounded_chunk, http_request, read_bounded, stream_sse,
    };

    #[test]
    fn parse_url_handles_ipv4_ipv6_and_default_ports() {
        let Ok(v4) = ParsedUrl::parse("http://127.0.0.1:7878/v1/models?a=1") else {
            panic!("parse ipv4");
        };
        assert_eq!(v4.scheme, Scheme::Http);
        assert_eq!(v4.host, "127.0.0.1");
        assert_eq!(v4.port, 7878);
        assert_eq!(v4.host_header, "127.0.0.1:7878");
        assert_eq!(v4.path_and_query, "/v1/models?a=1");

        let Ok(v6) = ParsedUrl::parse("http://[::1]:9000/events") else {
            panic!("parse ipv6");
        };
        assert_eq!(v6.host, "::1");
        assert_eq!(v6.port, 9000);
        assert_eq!(v6.host_header, "[::1]:9000");

        let Ok(https) = ParsedUrl::parse("https://example.com") else {
            panic!("parse https");
        };
        assert_eq!(https.scheme, Scheme::Https);
        assert_eq!(https.port, 443);
        assert_eq!(https.path_and_query, "/");
    }

    #[test]
    fn chunked_reader_reassembles_chunks_with_extensions() {
        let raw = b"5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\nX-Trailer: ok\r\n\r\n";
        let mut reader = ChunkedReader::new(BufReader::new(&raw[..]));
        let mut decoded = Vec::new();
        assert!(reader.read_to_end(&mut decoded).is_ok());
        assert_eq!(decoded, b"hello world");
    }

    #[test]
    fn sse_parser_handles_multiline_data_crlf_and_id_commit_boundaries() {
        let mut parser = SseParser::new("0".to_owned());
        let mut activities = 0usize;
        let mut events: Vec<(String, String)> = Vec::new();
        let chunks = [
            ": keepalive\r",
            "\nid: 41\r\ndata: line one\rdata: line two\r\n\r\n",
            "id: 42\n\n",
            "id: 43\ndata: uncommitted",
        ];
        for chunk in chunks {
            parser.feed(chunk, &mut || activities += 1, &mut |ty, data| {
                events.push((ty.to_owned(), data.to_owned()))
            });
        }
        assert_eq!(activities, 1);
        assert_eq!(
            events,
            vec![("message".to_owned(), "line one\nline two".to_owned())]
        );
        assert_eq!(parser.cursor(), "42");
    }

    #[test]
    fn http_request_reads_chunked_response_and_omits_browser_origin_headers() {
        let Ok(listener) = TcpListener::bind("127.0.0.1:0") else {
            panic!("bind loopback");
        };
        let Ok(addr) = listener.local_addr() else {
            panic!("local addr");
        };
        let server = thread::spawn(move || {
            let Ok((mut sock, _)) = listener.accept() else {
                return String::new();
            };
            let mut buf = [0u8; 1024];
            let n = sock.read(&mut buf).unwrap_or(0);
            let req_text = String::from_utf8_lossy(buf.get(..n).unwrap_or(&[])).into_owned();
            let resp = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\n\
                        b\r\n{\"ok\":true}\r\n0\r\n\r\n";
            let _ = sock.write_all(resp.as_bytes());
            req_text
        });

        let req = HttpRequest {
            method: "GET".to_owned(),
            url: format!("http://{addr}/v1/models"),
            headers: vec![
                ("Authorization".to_owned(), "Bearer secret".to_owned()),
                ("Origin".to_owned(), "http://evil.example".to_owned()),
            ],
            body: None,
            timeout: None,
            max_bytes: None,
        };
        let Ok(resp) = http_request(&req) else {
            panic!("http_request failed");
        };
        assert_eq!(resp.status, 200);
        assert_eq!(resp.text(), "{\"ok\":true}");
        let Ok(seen) = server.join() else {
            panic!("server thread panicked");
        };
        assert!(seen.contains("Authorization: Bearer secret"));
        assert!(!seen.contains("Origin:"));
    }

    #[test]
    fn sse_stream_resumes_with_last_event_id_and_cancels_immediately() {
        let Ok(listener) = TcpListener::bind("127.0.0.1:0") else {
            panic!("bind loopback");
        };
        let Ok(addr) = listener.local_addr() else {
            panic!("local addr");
        };
        let (opened_tx, opened_rx) = mpsc::channel::<()>();
        let (release_tx, release_rx) = mpsc::channel::<()>();

        let server = thread::spawn(move || {
            let Ok((mut sock, _)) = listener.accept() else {
                return String::new();
            };
            let mut buf = [0u8; 1024];
            let n = sock.read(&mut buf).unwrap_or(0);
            let req_text = String::from_utf8_lossy(buf.get(..n).unwrap_or(&[])).into_owned();
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
            let frame = "id: 10\ndata: {\"seq\":10}\n\n";
            let chunk = format!("{:x}\r\n{frame}\r\n", frame.len());
            let _ = sock.write_all(head.as_bytes());
            let _ = sock.write_all(chunk.as_bytes());
            let _ = sock.flush();
            let _ = release_rx.recv();
            req_text
        });

        let cancel = CancelHandle::new();
        let cancel_clone = cancel.clone();
        let (event_tx, event_rx) = mpsc::channel::<String>();
        let client = thread::spawn(move || {
            let mut cursor = "9".to_owned();
            let res = stream_sse(
                &format!("http://{addr}/events"),
                "GET",
                &[],
                None,
                &mut cursor,
                &cancel_clone,
                &mut || {
                    let _ = opened_tx.send(());
                },
                &mut || {},
                &mut |_ty, data| {
                    let _ = event_tx.send(data.to_owned());
                },
            );
            (res, cursor)
        });

        assert!(opened_rx.recv().is_ok());
        assert_eq!(event_rx.recv().ok(), Some("{\"seq\":10}".to_owned()));
        cancel.cancel();
        let _ = release_tx.send(());

        let Ok((res, cursor)) = client.join() else {
            panic!("client thread panicked");
        };
        assert_eq!(res, Ok(SseStreamExit::Cancelled));
        assert_eq!(cursor, "10");
        let Ok(seen) = server.join() else {
            panic!("server thread panicked");
        };
        assert!(seen.contains("Last-Event-ID: 9"));
    }

    #[test]
    fn cancel_handle_condvar_wakes_immediately_on_cancel() {
        let cancel = CancelHandle::new();
        let c2 = cancel.clone();
        let (started_tx, started_rx) = mpsc::channel();
        let waiter = thread::spawn(move || {
            let _ = started_tx.send(());
            c2.wait_cancel_timeout(Duration::from_secs(30))
        });
        assert!(started_rx.recv().is_ok());
        cancel.cancel();
        assert_eq!(waiter.join().ok(), Some(true));
    }

    #[test]
    fn read_bounded_and_append_chunk_reject_overflow_without_truncation() {
        let exact = b"12345";
        let mut cursor_exact = &exact[..];
        let Ok(ok_bytes) = read_bounded(&mut cursor_exact, Some(5)) else {
            panic!("exact limit should succeed");
        };
        assert_eq!(ok_bytes, b"12345");

        let over = b"123456";
        let mut cursor_over = &over[..];
        let err = read_bounded(&mut cursor_over, Some(5));
        assert!(err.is_err());

        let mut buf = Vec::new();
        assert!(append_bounded_chunk(&mut buf, b"123", Some(5)).is_ok());
        assert!(append_bounded_chunk(&mut buf, b"45", Some(5)).is_ok());
        assert_eq!(buf, b"12345");
        assert!(append_bounded_chunk(&mut buf, b"6", Some(5)).is_err());
    }

    #[test]
    fn http_request_rejects_content_length_and_chunked_bodies_exceeding_max_bytes() {
        let Ok(listener) = TcpListener::bind("127.0.0.1:0") else {
            panic!("bind loopback");
        };
        let Ok(addr) = listener.local_addr() else {
            panic!("local addr");
        };
        let server = thread::spawn(move || {
            let responses = [
                "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello",
                "HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\nhello!",
                "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n",
                "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n6\r\nhello!\r\n0\r\n\r\n",
            ];
            for resp in responses {
                let Ok((mut sock, _)) = listener.accept() else {
                    return;
                };
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf);
                let _ = sock.write_all(resp.as_bytes());
                let _ = sock.flush();
            }
        });

        let make_req = || HttpRequest {
            method: "GET".to_owned(),
            url: format!("http://{addr}/blob"),
            headers: Vec::new(),
            body: None,
            timeout: Some(Duration::from_secs(5)),
            max_bytes: Some(5),
        };

        let Ok(r1) = http_request(&make_req()) else {
            panic!("exact content-length should succeed");
        };
        assert_eq!(r1.body, b"hello");

        let r2 = http_request(&make_req());
        assert!(r2.is_err());

        let Ok(r3) = http_request(&make_req()) else {
            panic!("exact chunked body should succeed");
        };
        assert_eq!(r3.body, b"hello");

        let r4 = http_request(&make_req());
        assert!(r4.is_err());

        assert!(server.join().is_ok());
    }

    #[test]
    fn http_request_rejects_oversized_invalid_and_conflicting_content_length_without_oom() {
        let Ok(listener) = TcpListener::bind("127.0.0.1:0") else {
            panic!("bind loopback");
        };
        let Ok(addr) = listener.local_addr() else {
            panic!("local addr");
        };
        let server = thread::spawn(move || {
            let responses = [
                "HTTP/1.1 200 OK\r\nContent-Length: 999999999999\r\n\r\n",
                "HTTP/1.1 200 OK\r\nContent-Length: +5\r\n\r\nhello",
                "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\nhello",
            ];
            for resp in responses {
                let Ok((mut sock, _)) = listener.accept() else {
                    return;
                };
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf);
                let _ = sock.write_all(resp.as_bytes());
                let _ = sock.flush();
            }
        });

        let make_req = || HttpRequest {
            method: "GET".to_owned(),
            url: format!("http://{addr}/blob"),
            headers: Vec::new(),
            body: None,
            timeout: Some(Duration::from_secs(5)),
            max_bytes: None,
        };

        let r_huge = http_request(&make_req());
        let Err(huge_err) = r_huge else {
            panic!("huge Content-Length must fail without allocating");
        };
        assert!(
            huge_err.contains("exceeded"),
            "expected exceeded error, got {huge_err}"
        );

        let r_plus = http_request(&make_req());
        assert!(r_plus.is_err(), "signed Content-Length must be rejected");

        let r_conflict = http_request(&make_req());
        assert!(
            r_conflict.is_err(),
            "conflicting Content-Length headers must be rejected"
        );

        assert!(server.join().is_ok());
    }
}
