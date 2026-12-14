//! Cross-session search: what enters the index, how hits read back, and how the checkpoint heals.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use rusqlite::params;
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
use vf_harness::kernel::sessions::SessionUpdate;
use vf_harness::kernel::{HostInjection, KernelConfig, SessionKernel, db};
use vf_harness_proto::events::KernelCommand;
use vf_harness_proto::search::{
    SearchHitKind, SearchHitView, SearchIndexStatus, SearchQuery, SearchResponse,
};
use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};

struct UnusedModel;

impl Model for UnusedModel {
    fn family(&self) -> &str {
        "test"
    }

    fn complete<'a>(
        &'a self,
        _: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        panic!("search tests do not run a model")
    }
}

fn start(dir: &Path) -> SessionKernel {
    SessionKernel::start(KernelConfig {
        data_dir: dir.join("data"),
        registry: Arc::new(Registry::new(Vec::new())),
        model: Arc::new(UnusedModel),
        streams: None,
        log_poll: None,
    })
    .unwrap()
}

/// Appends one node under the branch head and moves the head to it, as a committed step does.
fn append(dir: &Path, addr: &SessionAddr, kind: NodeKind, body: &str, call: Option<i64>) -> i64 {
    let mut conn = db::open(&dir.join("data/harness.sqlite")).unwrap();
    db::write_tx(&mut conn, |tx| {
        let (session, head): (i64, Option<i64>) = tx.query_row(
            "SELECT s.id, b.head_node_id FROM session s JOIN branch b ON b.session_id = s.id
             WHERE s.uid = ?1 AND b.id = ?2",
            params![addr.session, addr.branch],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        tx.execute(
            "INSERT INTO node (session_id, parent_id, kind, call_node_id, call_id, body, created_ms)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                session,
                head,
                kind.as_str(),
                call,
                call.map(|id| format!("call_{id}")),
                body,
                db::now_ms()
            ],
        )?;
        let id = tx.last_insert_rowid();
        tx.execute(
            "UPDATE branch SET head_node_id = ?1, rev = rev + 1 WHERE session_id = ?2 AND id = ?3",
            params![id, session, addr.branch],
        )?;
        Ok(id)
    })
    .unwrap()
}

fn search(kernel: &SessionKernel, q: &str) -> SearchResponse {
    kernel
        .search(&SearchQuery {
            q: q.to_owned(),
            ..SearchQuery::default()
        })
        .unwrap()
}

fn highlighted(hit: &SearchHitView) -> Vec<&str> {
    hit.highlights
        .iter()
        .map(|[start, end]| &hit.snippet[*start as usize..*end as usize])
        .collect()
}

fn node_hit(response: &SearchResponse, node: i64) -> Option<&SearchHitView> {
    response.hits.iter().find(|hit| hit.node_id == Some(node))
}

async fn session(kernel: &SessionKernel, dir: &Path) -> SessionAddr {
    let workspace = dir.join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    kernel
        .open(workspace, HostInjection::default())
        .await
        .unwrap()
}

#[tokio::test]
async fn search_recalls_people_text_and_titles_and_never_tool_or_reasoning_text() {
    let dir = tempfile::tempdir().unwrap();
    let kernel = start(dir.path());
    let addr = session(&kernel, dir.path()).await;
    let user = append(
        dir.path(),
        &addr,
        NodeKind::User,
        "请把 configuration 文件移动到 alphastore 目录",
        None,
    );
    append(
        dir.path(),
        &addr,
        NodeKind::Reasoning,
        "zebrathought 推理",
        None,
    );
    let call = append(
        dir.path(),
        &addr,
        NodeKind::ToolCall,
        r#"{"path": "quokkacall"}"#,
        None,
    );
    append(
        dir.path(),
        &addr,
        NodeKind::ToolResult,
        "narwhalresult output",
        Some(call),
    );
    append(
        dir.path(),
        &addr,
        NodeKind::System,
        "ocelotsystem rules",
        None,
    );
    let assistant = append(
        dir.path(),
        &addr,
        NodeKind::Assistant,
        "已经移动完成, betaanswer ready",
        None,
    );
    kernel
        .update_session(
            &addr.session,
            SessionUpdate {
                expected_meta_rev: 0,
                title: Some("移动端 gammatitle".to_owned()),
                archived: None,
                force: false,
                cwd: None,
            },
        )
        .unwrap();

    for word in [
        "zebrathought",
        "quokkacall",
        "narwhalresult",
        "ocelotsystem",
    ] {
        let response = search(&kernel, word);
        assert_eq!(response.status, SearchIndexStatus::Ready);
        assert!(
            response.hits.is_empty(),
            "{word} was found: {:?}",
            response.hits
        );
    }

    let response = search(&kernel, "移动");
    assert_eq!(response.status, SearchIndexStatus::Ready);
    let title = response
        .hits
        .iter()
        .find(|hit| hit.kind == SearchHitKind::SessionTitle)
        .expect("title hit");
    assert_eq!(title.session_uid, addr.session);
    assert_eq!(title.branch_id, "main");
    assert_eq!(title.branch_name, "main");
    assert_eq!(title.session_title, "移动端 gammatitle");
    assert_eq!(highlighted(title), ["移动"]);
    for node in [user, assistant] {
        let hit = node_hit(&response, node).unwrap_or_else(|| panic!("node {node} missing"));
        assert_eq!(hit.kind, SearchHitKind::Node);
        assert_eq!(hit.branch_id, "main");
        assert_eq!(hit.session_title, "移动端 gammatitle");
        assert_eq!(highlighted(hit), ["移动"], "{hit:?}");
        let [start, end] = hit.preview_highlights[0];
        assert_eq!(&hit.preview[start as usize..end as usize], "移动");
    }
    assert_eq!(
        node_hit(&response, user).unwrap().node_kind,
        Some(NodeKind::User)
    );
    assert_eq!(
        node_hit(&response, assistant).unwrap().node_kind,
        Some(NodeKind::Assistant)
    );

    // Pinyin in full and by initials, a prefix and a misspelling all find the user message.
    for query in ["yidong", "yd", "alphast", "confguration"] {
        let response = search(&kernel, query);
        let hit = node_hit(&response, user)
            .unwrap_or_else(|| panic!("{query} missed the user message: {:?}", response.hits));
        assert!(!hit.highlights.is_empty(), "{query} has no highlight");
        for [start, end] in &hit.highlights {
            assert!(hit.snippet.is_char_boundary(*start as usize));
            assert!(hit.snippet.is_char_boundary(*end as usize));
        }
    }
    let english = search(&kernel, "betaanswer");
    assert_eq!(
        highlighted(node_hit(&english, assistant).unwrap()),
        ["betaanswer"]
    );

    let only_other = kernel
        .search(&SearchQuery {
            q: "移动".to_owned(),
            session: Some("another-session".to_owned()),
            ..SearchQuery::default()
        })
        .unwrap();
    assert!(only_other.hits.is_empty());
    assert_eq!(search(&kernel, "   ").hits.len(), 0);
}

#[tokio::test]
async fn search_drops_archived_sessions_only_when_asked() {
    let dir = tempfile::tempdir().unwrap();
    let kernel = start(dir.path());
    let addr = session(&kernel, dir.path()).await;
    append(dir.path(), &addr, NodeKind::User, "archivedword here", None);
    kernel
        .update_session(
            &addr.session,
            SessionUpdate {
                expected_meta_rev: 0,
                title: None,
                archived: Some(true),
                force: false,
                cwd: None,
            },
        )
        .unwrap();
    let all = search(&kernel, "archivedword");
    assert_eq!(all.hits.len(), 1);
    assert!(all.hits[0].archived);
    let active = kernel
        .search(&SearchQuery {
            q: "archivedword".to_owned(),
            include_archived: Some(false),
            ..SearchQuery::default()
        })
        .unwrap();
    assert!(active.hits.is_empty());
}

#[tokio::test]
async fn search_skips_nodes_a_moved_head_left_and_names_the_branch_that_keeps_one() {
    let dir = tempfile::tempdir().unwrap();
    let kernel = start(dir.path());
    let addr = session(&kernel, dir.path()).await;
    let kept = append(
        dir.path(),
        &addr,
        NodeKind::User,
        "keptword first turn",
        None,
    );
    append(
        dir.path(),
        &addr,
        NodeKind::Assistant,
        "keptword answer",
        None,
    );
    let left = append(
        dir.path(),
        &addr,
        NodeKind::User,
        "orphanword second turn",
        None,
    );
    assert!(node_hit(&search(&kernel, "orphanword"), left).is_some());

    let rev = kernel.snapshot(&addr).unwrap().rev;
    kernel
        .dispatch(KernelCommand::MoveHead {
            addr: addr.clone(),
            op: OpId("back".to_owned()),
            to: kept,
            expected_rev: rev,
        })
        .await
        .unwrap();
    let response = search(&kernel, "orphanword");
    assert!(response.hits.is_empty(), "{:?}", response.hits);
    assert!(node_hit(&search(&kernel, "keptword"), kept).is_some());

    let fork = kernel
        .dispatch(KernelCommand::Fork {
            addr: addr.clone(),
            op: OpId("again".to_owned()),
            at: left,
            name: "second try".to_owned(),
        })
        .await
        .unwrap();
    let response = search(&kernel, "orphanword");
    let hit = node_hit(&response, left).expect("forked node found again");
    assert_eq!(Some(hit.branch_id.clone()), fork.branch);
    assert_eq!(hit.branch_name, "second try");
}

fn corrupt(dir: &Path, how: &str) {
    let index = dir.join("search.idx");
    match how {
        "garbage" => std::fs::write(&index, b"not a checkpoint").unwrap(),
        "truncated" => {
            let bytes = std::fs::read(&index).unwrap();
            std::fs::write(&index, &bytes[..bytes.len() / 2]).unwrap();
        }
        "missing watermark" => std::fs::remove_file(dir.join("search.watermark.json")).unwrap(),
        "watermark ahead" => std::fs::write(
            dir.join("search.watermark.json"),
            br#"{"max_node_id": 999999, "max_change_seq": 999999}"#,
        )
        .unwrap(),
        "missing index" => std::fs::remove_file(&index).unwrap(),
        other => panic!("unknown damage {other}"),
    }
}

#[tokio::test]
async fn damaged_or_foreign_checkpoints_rebuild_the_index_on_start() {
    for how in [
        "garbage",
        "truncated",
        "missing watermark",
        "watermark ahead",
        "missing index",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let (addr, node) = {
            let kernel = start(dir.path());
            let addr = session(&kernel, dir.path()).await;
            let node = append(dir.path(), &addr, NodeKind::User, "healword 自愈", None);
            kernel.persist_search_index().unwrap();
            (addr, node)
        };
        assert!(dir.path().join("data/search.idx").exists());
        corrupt(&dir.path().join("data"), how);
        {
            let kernel = start(dir.path());
            // Waits for the rebuild the start began in the background.
            kernel.persist_search_index().unwrap();
            let response = search(&kernel, "healword");
            assert_eq!(response.status, SearchIndexStatus::Ready, "{how}");
            assert!(
                node_hit(&response, node).is_some(),
                "{how}: {:?}",
                response.hits
            );
            append(dir.path(), &addr, NodeKind::Assistant, "laterword", None);
        }
        // The rebuilt checkpoint loads, and the rows after it are caught up on start.
        let kernel = start(dir.path());
        assert_eq!(search(&kernel, "healword").hits.len(), 1, "{how}");
        assert_eq!(search(&kernel, "laterword").hits.len(), 1, "{how}");
    }
}

#[tokio::test]
async fn keep_btw_nodes_are_searchable_on_their_branch() {
    let dir = tempfile::tempdir().unwrap();
    let kernel = start(dir.path());
    let addr = session(&kernel, dir.path()).await;
    let anchor = append(dir.path(), &addr, NodeKind::User, "main question", None);
    let ack = kernel
        .dispatch(KernelCommand::KeepBtw {
            addr: addr.clone(),
            op: OpId("keep".to_owned()),
            anchor_head: Some(anchor),
            name: None,
            question: "sidequestion here".to_owned(),
            answer: "sideanswer there".to_owned(),
        })
        .await
        .unwrap();
    let response = search(&kernel, "sideanswer");
    let hit = response.hits.first().expect("kept answer found");
    assert_eq!(hit.node_id, ack.node);
    assert_eq!(Some(hit.branch_id.clone()), ack.branch);
    assert!(hit.branch_name.starts_with("btw-"));
}

/// Builds the index over 5,000 mixed Chinese and English messages and times queries. Run with
/// `--ignored --nocapture` to read the numbers.
#[tokio::test]
#[ignore]
async fn index_build_and_query_timings_for_five_thousand_messages() {
    let dir = tempfile::tempdir().unwrap();
    let addr = {
        let kernel = start(dir.path());
        session(&kernel, dir.path()).await
    };
    let words = [
        "移动",
        "配置",
        "部署",
        "测试",
        "缓存",
        "索引",
        "分支",
        "模型",
        "上下文",
        "工具",
        "build",
        "deploy",
        "cache",
        "branch",
        "search",
        "context",
        "kernel",
        "window",
        "token",
        "stream",
    ];
    {
        let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
        db::write_tx(&mut conn, |tx| {
            let session: i64 =
                tx.query_row("SELECT id FROM session WHERE uid = ?1", [&addr.session], |r| r.get(0))?;
            let mut parent: Option<i64> = None;
            for i in 0..5_000usize {
                let mut body = String::new();
                for j in 0..24 {
                    body.push_str(words[(i * 7 + j * 13) % words.len()]);
                    body.push(if j % 3 == 0 { '，' } else { ' ' });
                }
                body.push_str(&format!("message {i}"));
                let kind = if i % 2 == 0 { "user" } else { "assistant" };
                tx.execute(
                    "INSERT INTO node (session_id, parent_id, kind, body, created_ms) VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![session, parent, kind, body, i as i64],
                )?;
                parent = Some(tx.last_insert_rowid());
            }
            tx.execute(
                "UPDATE branch SET head_node_id = ?1 WHERE session_id = ?2 AND id = 'main'",
                params![parent, session],
            )?;
            Ok(())
        })
        .unwrap();
    }
    std::fs::remove_file(dir.path().join("data/search.idx")).ok();
    std::fs::remove_file(dir.path().join("data/search.watermark.json")).ok();
    let started = Instant::now();
    let kernel = start(dir.path());
    let start_ms = started.elapsed().as_secs_f64() * 1e3;
    kernel.persist_search_index().unwrap();
    let rebuild_ms = started.elapsed().as_secs_f64() * 1e3;
    let index_bytes = std::fs::metadata(dir.path().join("data/search.idx"))
        .unwrap()
        .len();
    eprintln!(
        "5000 messages: start {start_ms:.1} ms, rebuild and checkpoint {rebuild_ms:.1} ms, search.idx {:.1} KiB",
        index_bytes as f64 / 1024.0
    );
    drop(kernel);
    let started = Instant::now();
    let kernel = start(dir.path());
    eprintln!(
        "warm start from checkpoint: {:.1} ms",
        started.elapsed().as_secs_f64() * 1e3
    );
    for query in [
        "移动",
        "yidong",
        "pz",
        "deploy",
        "cach",
        "contxet",
        "部署 cache",
    ] {
        search(&kernel, query);
        let runs = 20;
        let started = Instant::now();
        let mut total = 0;
        for _ in 0..runs {
            total = search(&kernel, query).total;
        }
        eprintln!(
            "query {query:?}: {:.2} ms per search, {total} hits after filtering",
            started.elapsed().as_secs_f64() * 1e3 / f64::from(runs)
        );
    }

    // The same corpus in a bare index, to separate the index from SQLite and snippets.
    use memory_indexer::{
        Document, FieldOptions, MemoryIndex, PositionEncoding, Query, Schema, SearchMode,
        SearchOptions, Sort, SortOrder, TextOptions,
    };
    let mut builder = Schema::builder().position_encoding(PositionEncoding::Bytes);
    let kind = builder.keyword("doc_kind", FieldOptions::new().indexed().stored());
    let updated = builder.i64("updated_ms", FieldOptions::new().sortable().stored());
    let text = builder.text(
        "text",
        TextOptions::multilingual()
            .with_pinyin()
            .with_prefix()
            .with_fuzzy()
            .with_positions(),
        FieldOptions::new().indexed(),
    );
    let schema = builder.build().unwrap();
    let bodies: Vec<String> = (0..5_000usize)
        .map(|i| {
            let mut body = String::new();
            for j in 0..24 {
                body.push_str(words[(i * 7 + j * 13) % words.len()]);
                body.push(if j % 3 == 0 { '，' } else { ' ' });
            }
            body.push_str(&format!("message {i}"));
            body
        })
        .collect();
    let started = Instant::now();
    let mut index = MemoryIndex::new(schema);
    for (i, body) in bodies.iter().enumerate() {
        let mut doc = Document::new(format!("n:{i}"));
        doc.add(kind, "node")
            .add(updated, i as i64)
            .add(text, body.as_str());
        index.upsert(doc).unwrap();
    }
    eprintln!(
        "bare index build of 5000 messages: {:.1} ms, {:.1} MiB in memory",
        started.elapsed().as_secs_f64() * 1e3,
        index.memory_usage_bytes() as f64 / 1048576.0
    );
    for q in [
        "移动",
        "yidong",
        "pz",
        "deploy",
        "cach",
        "contxet",
        "部署 cache",
    ] {
        let query = Query::text(text, q, SearchMode::Hybrid);
        let runs = 20;
        let started = Instant::now();
        let mut hits = Vec::new();
        for _ in 0..runs {
            let mut options = SearchOptions::new(60);
            options.sort = vec![
                Sort::ScoreDesc,
                Sort::Field {
                    field: updated,
                    order: SortOrder::Desc,
                },
            ];
            hits = index.search(&query, options).unwrap().hits;
        }
        let search_ms = started.elapsed().as_secs_f64() * 1e3 / f64::from(runs);
        let ids: Vec<(String, usize)> = hits
            .iter()
            .take(20)
            .map(|hit| (hit.id.clone(), hit.id[2..].parse().unwrap()))
            .collect();
        let started = Instant::now();
        for _ in 0..runs {
            for (id, at) in &ids {
                index
                    .highlight_values(&query, id, text, &[bodies[*at].as_str()])
                    .unwrap();
            }
        }
        let each_ms = started.elapsed().as_secs_f64() * 1e3 / f64::from(runs);
        let started = Instant::now();
        for _ in 0..runs {
            let highlighter = index.highlighter(&query, &[text]).unwrap();
            for (id, at) in &ids {
                highlighter
                    .highlight_values(id, text, &[bodies[*at].as_str()])
                    .unwrap();
            }
        }
        eprintln!(
            "bare query {q:?}: search {search_ms:.2} ms, 20 highlights {each_ms:.2} ms one by one, {:.2} ms with one highlighter",
            started.elapsed().as_secs_f64() * 1e3 / f64::from(runs)
        );
    }
}
