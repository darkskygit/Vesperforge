#[cfg(not(target_os = "macos"))]
use super::{CancelHandle, HttpRequest, HttpResponse, SseStreamExit};

#[cfg(target_os = "macos")]
mod imp {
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

    use super::super::{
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
        let timeout = req.timeout.unwrap_or(super::super::DEFAULT_HTTP_TIMEOUT);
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
pub(super) use imp::{https_request_native, stream_sse_https};

#[cfg(not(target_os = "macos"))]
pub(super) fn https_request_native(_req: &HttpRequest) -> Result<HttpResponse, String> {
    Err("HTTPS transport is only available on macOS".to_owned())
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn stream_sse_https(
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
