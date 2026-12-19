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
